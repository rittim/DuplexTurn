"""DuplexTurn-Ultra (EchoJEPA-Voxtral-4B, Apache-2.0): 50 Hz Full-Duplex & Echo-Proof Turn-Taking Model.

Architecture:
  - Base backbone: `mistralai/Voxtral-Mini-4B-Realtime-2602` (Apache-2.0) + merged `isseninc/issen-eot` v1.2
    50 Hz stereo & mono architecture (Apache-2.0) with upgraded `SemanticTimingBranch50Hz` trained on the
    DuplexTurn 100k 4-teacher Apache-2.0 super-ensemble.
  - Echo-Proof World Model (`EchoJEPA50HzWorldModel`, 7.55M params):
    1. `CausalEchoPhysics50Hz`: 12 strictly causal 50 Hz echo-coherence / sub-band / ERLE features (0.000e+00 lookahead).
    2. 480 ms Action-Conditioned Echo-JEPA + Conversational Predictive JEPA world model.
    3. Self-calibrating echo-coherence gate (`g_echo` near 0 on clean stereo, high on speakerphone echo).
    4. Dedicated 3-class barge-in head `[ECHO_OR_SILENCE, BACKCHANNEL, INTERRUPT]` + 4-horizon 256-state VAP.

Compatible with `StreamingTurnDetector`, `DuplexTurnPipecatProcessor`, and `DuplexTurnLiveKitDetector`,
as well as direct 50 Hz stereo (`predict_stereo`) and mono (`score_turn_50hz`) inference.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ultra_backbone import (
    BOS_TOKEN_ID,
    DEFAULT_BASE_MODEL_ID,
    MAX_AUDIO_SAMPLES,
    TARGET_SR,
    IssenVoxtralV12Model,
    RMSNorm,
    SymmetricCrossStereoBlock,
    SymmetricVAPHead,
    _causal_swa_mask,
    _logit_np,
    _rope_cache,
    _sigmoid_np,
    _vap_logits_to_probs,
    format_agent_prefix,
)

SR = TARGET_SR
HOP50 = 320
FORMAT_ULTRA_V2 = "duplexturn-ultra-v2"


def compute_causal_echo_physics_50hz(w0: torch.Tensor, w1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal 50 Hz 12-dim echo-physics feature vector for (ch0 as mic, ch1 as ref) and (ch1, ch0).

    Exact 0.000e+00 future lookahead: frame t only reads samples [0 .. (t+1)*320).
    Returns `(phys_01 [B, T50, 12], phys_10 [B, T50, 12])`.
    """
    B, N = w0.shape
    T50 = N // HOP50
    N_use = T50 * HOP50
    x0 = w0[:, :N_use].float()
    x1 = w1[:, :N_use].float()

    f0 = x0.view(B, T50, HOP50)
    f1 = x1.view(B, T50, HOP50)

    e0 = torch.sqrt((f0 * f0).mean(dim=-1) + 1e-8)
    e1 = torch.sqrt((f1 * f1).mean(dim=-1) + 1e-8)
    le0 = torch.log10(e0 + 1e-5)
    le1 = torch.log10(e1 + 1e-5)

    def _causal_mean(v: torch.Tensor, win: int = 20) -> torch.Tensor:
        vp = F.pad(v.unsqueeze(1), (win - 1, 0))
        return F.avg_pool1d(vp, kernel_size=win, stride=1).squeeze(1)

    m0 = _causal_mean(e0, 20)
    m1 = _causal_mean(e1, 20)
    d0 = e0 - m0
    d1 = e1 - m1
    v0 = torch.sqrt(_causal_mean(d0 * d0, 20) + 1e-8)
    v1 = torch.sqrt(_causal_mean(d1 * d1, 20) + 1e-8)

    lags_01, lags_10 = [], []
    for lag in (0, 1, 2, 3, 5, 8):
        if lag == 0:
            c01 = _causal_mean(d0 * d1, 20) / (v0 * v1 + 1e-6)
            lags_01.append(c01)
            lags_10.append(c01)
        else:
            d1_s = F.pad(d1[:, :-lag], (lag, 0))
            v1_s = F.pad(v1[:, :-lag], (lag, 0))
            lags_01.append(_causal_mean(d0 * d1_s, 20) / (v0 * v1_s + 1e-6))
            d0_s = F.pad(d0[:, :-lag], (lag, 0))
            v0_s = F.pad(v0[:, :-lag], (lag, 0))
            lags_10.append(_causal_mean(d1 * d0_s, 20) / (v1 * v0_s + 1e-6))

    env_corr_01 = torch.stack(lags_01, dim=-1).clamp(-1.0, 1.0)
    env_corr_10 = torch.stack(lags_10, dim=-1).clamp(-1.0, 1.0)
    max_env_01 = env_corr_01.max(dim=-1, keepdim=True).values
    max_env_10 = env_corr_10.max(dim=-1, keepdim=True).values

    S0 = torch.fft.rfft(f0, dim=-1).abs()
    S1 = torch.fft.rfft(f1, dim=-1).abs()
    b01_list, b10_list = [], []
    for lo, hi in ((1, 20), (20, 60), (60, 161)):
        b0 = torch.log1p(S0[:, :, lo:hi].mean(dim=-1))
        b1 = torch.log1p(S1[:, :, lo:hi].mean(dim=-1))
        bm0, bm1 = _causal_mean(b0, 20), _causal_mean(b1, 20)
        bd0, bd1 = b0 - bm0, b1 - bm1
        bv0 = torch.sqrt(_causal_mean(bd0 * bd0, 20) + 1e-8)
        bv1 = torch.sqrt(_causal_mean(bd1 * bd1, 20) + 1e-8)
        c01 = torch.stack([
            _causal_mean(bd0 * (bd1 if lg == 0 else F.pad(bd1[:, :-lg], (lg, 0))), 20)
            / (bv0 * (bv1 if lg == 0 else F.pad(bv1[:, :-lg], (lg, 0))) + 1e-6)
            for lg in (0, 1, 2, 4)
        ], dim=-1).max(dim=-1).values.clamp(-1.0, 1.0)
        c10 = torch.stack([
            _causal_mean(bd1 * (bd0 if lg == 0 else F.pad(bd0[:, :-lg], (lg, 0))), 20)
            / (bv1 * (bv0 if lg == 0 else F.pad(bv0[:, :-lg], (lg, 0))) + 1e-6)
            for lg in (0, 1, 2, 4)
        ], dim=-1).max(dim=-1).values.clamp(-1.0, 1.0)
        b01_list.append(c01)
        b10_list.append(c10)

    erle_01 = ((le0 - le1) / 3.0).clamp(-2.0, 2.0)
    erle_10 = ((le1 - le0) / 3.0).clamp(-2.0, 2.0)
    ref_act_01 = torch.sigmoid((le1 + 2.5) * 4.0)
    ref_act_10 = torch.sigmoid((le0 + 2.5) * 4.0)

    phys_01 = torch.cat([
        env_corr_01, max_env_01,
        torch.stack(b01_list, dim=-1),
        erle_01.unsqueeze(-1), ref_act_01.unsqueeze(-1),
    ], dim=-1)
    phys_10 = torch.cat([
        env_corr_10, max_env_10,
        torch.stack(b10_list, dim=-1),
        erle_10.unsqueeze(-1), ref_act_10.unsqueeze(-1),
    ], dim=-1)
    return phys_01, phys_10


class CausalDilatedConv1D(nn.Module):
    def __init__(self, d: int, k: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(d, d, k, dilation=dilation, groups=d)
        self.pw = nn.Linear(d, d)
        self.norm = RMSNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x.transpose(1, 2), (self.pad, 0))
        h = self.conv(h).transpose(1, 2)
        return x + self.pw(F.gelu(self.norm(h)))


class EchoJEPA50HzWorldModel(nn.Module):
    """480 ms Action-Conditioned Echo-JEPA + Conversational Predictive JEPA + Self-Calibrating Refiner (50 Hz)."""

    def __init__(self, d: int = 384, d_jepa: int = 192, n_heads: int = 6, window_50: int = 800):
        super().__init__()
        self.d = d
        self.d_jepa = d_jepa
        self.window_50 = window_50

        self.enc_jepa = nn.Sequential(RMSNorm(d), nn.Linear(d, d_jepa))
        self.phys_proj = nn.Sequential(RMSNorm(12), nn.Linear(12, 64), nn.GELU(), nn.Linear(64, 64))

        self.echo_in = nn.Linear(d_jepa + 64, d_jepa)
        self.echo_stack = nn.ModuleList([
            CausalDilatedConv1D(d_jepa, k=3, dilation=1),
            CausalDilatedConv1D(d_jepa, k=3, dilation=2),
            CausalDilatedConv1D(d_jepa, k=3, dilation=4),
            CausalDilatedConv1D(d_jepa, k=3, dilation=8),
        ])
        self.echo_pred_now = nn.Linear(d_jepa, d_jepa)
        self.echo_pred_240 = nn.Linear(d_jepa, d_jepa)
        self.echo_pred_480 = nn.Linear(d_jepa, d_jepa)

        self.conv_pred = nn.Sequential(
            RMSNorm(d_jepa * 2), nn.Linear(d_jepa * 2, d_jepa), nn.GELU(), nn.Linear(d_jepa, d_jepa * 2)
        )

        self.echo_gate_net = nn.Sequential(nn.Linear(64 + 2, 64), nn.GELU(), nn.Linear(64, 1))
        self.echo_res_proj = nn.Sequential(
            RMSNorm(d_jepa * 2 + 64), nn.Linear(d_jepa * 2 + 64, d), nn.GELU(), nn.Linear(d, d)
        )
        self.echo_res_gate = nn.Parameter(torch.zeros(d))

        self.refine_v3 = nn.ModuleList([
            SymmetricCrossStereoBlock(d, n_heads, window=window_50) for _ in range(2)
        ])
        self.clean_res_gate = nn.Parameter(torch.zeros(d))

        self.d_vap_xs = SymmetricVAPHead(d)
        self.d_vap_s = SymmetricVAPHead(d)
        self.d_vap_l = SymmetricVAPHead(d)
        self.vap_20_head = SymmetricVAPHead(d)
        self.d_int_dir = nn.Sequential(RMSNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.d_eot_dir = nn.Sequential(RMSNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.d_vad = nn.Sequential(RMSNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.bargein_head = nn.Sequential(
            RMSNorm(d + d_jepa + 64), nn.Linear(d + d_jepa + 64, 256), nn.GELU(), nn.Linear(256, 3)
        )

    def _echo_branch_one(self, u_self: torch.Tensor, u_other: torch.Tensor, phys: torch.Tensor):
        z_self = self.enc_jepa(u_self)
        z_other = self.enc_jepa(u_other)
        pf = self.phys_proj(phys.to(u_self.dtype))

        h = self.echo_in(torch.cat([z_other, pf], dim=-1))
        for blk in self.echo_stack:
            h = blk(h)
        z_hat_now = self.echo_pred_now(h)
        z_hat_240 = self.echo_pred_240(h)
        z_hat_480 = self.echo_pred_480(h)

        r_echo = z_self - z_hat_now.detach()
        cos_sim = F.cosine_similarity(
            z_self.float(), z_hat_now.detach().float(), dim=-1, eps=1e-6
        ).unsqueeze(-1).to(u_self.dtype)
        rel_res = (
            r_echo.float().norm(dim=-1, keepdim=True) / (z_self.float().norm(dim=-1, keepdim=True) + 1e-4)
        ).to(u_self.dtype)

        g_echo = torch.sigmoid(self.echo_gate_net(torch.cat([pf, cos_sim, rel_res], dim=-1)))
        delta_echo = (
            g_echo
            * torch.tanh(self.echo_res_gate).to(u_self.dtype)
            * self.echo_res_proj(torch.cat([r_echo, z_hat_now.detach(), pf], dim=-1))
        )
        return u_self + delta_echo, z_self, z_other, z_hat_now, z_hat_240, z_hat_480, r_echo, pf, g_echo

    def forward(
        self,
        u0: torch.Tensor,
        u1: torch.Tensor,
        base_out: dict[str, torch.Tensor],
        w0: torch.Tensor,
        w1: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        _, T50, _ = u0.shape
        device, dtype = u0.device, u0.dtype
        phys_01, phys_10 = compute_causal_echo_physics_50hz(w0, w1)

        u0_e, z0, _, zh0_now, zh0_240, zh0_480, r0, pf0, g0 = self._echo_branch_one(u0, u1, phys_01)
        u1_e, z1, _, _, _, _, r1, pf1, g1 = self._echo_branch_one(u1, u0, phys_10)

        cp0 = self.conv_pred(torch.cat([z0, z1], dim=-1))
        cp1 = self.conv_pred(torch.cat([z1, z0], dim=-1))

        h0, h1 = u0_e, u1_e
        cos50, sin50 = _rope_cache(T50, self.refine_v3[0].self_attn.head_dim, device, dtype, base=40000.0)
        mask50 = _causal_swa_mask(T50, T50, self.window_50, device)
        for blk in self.refine_v3:
            h0, h1 = blk(h0, h1, cos50, sin50, mask50)

        gc = torch.tanh(self.clean_res_gate).to(dtype)
        u0_f = u0_e + gc * (h0 - u0_e)
        u1_f = u1_e + gc * (h1 - u1_e)

        vap_xs = base_out["vap_xs_50"].to(dtype) + self.d_vap_xs(u0_f, u1_f)
        vap_s = base_out["vap_s_50"].to(dtype) + self.d_vap_s(u0_f, u1_f)
        vap_l = base_out["vap_l_50"].to(dtype) + self.d_vap_l(u0_f, u1_f)
        vap_20 = self.vap_20_head(u0_f, u1_f)
        int_dir = base_out["int_dir_50"].to(dtype) + torch.cat([self.d_int_dir(u0_f), self.d_int_dir(u1_f)], dim=-1)
        eot_dir = base_out["eot_dir_50"].to(dtype) + torch.cat([self.d_eot_dir(u0_f), self.d_eot_dir(u1_f)], dim=-1)
        vad = base_out["vad_50"].to(dtype) + torch.cat([self.d_vad(u0_f), self.d_vad(u1_f)], dim=-1)
        bg0 = self.bargein_head(torch.cat([u0_f, r0, pf0], dim=-1))
        bg1 = self.bargein_head(torch.cat([u1_f, r1, pf1], dim=-1))

        return {
            "vap_xs_50": vap_xs,
            "vap_s_50": vap_s,
            "vap_l_50": vap_l,
            "vap_20_50": vap_20,
            "int_dir_50": int_dir,
            "eot_dir_50": eot_dir,
            "vad_50": vad,
            "bargein_0": bg0,
            "bargein_1": bg1,
            "z0": z0,
            "z1": z1,
            "zh0_now": zh0_now,
            "zh0_240": zh0_240,
            "zh0_480": zh0_480,
            "cp0": cp0,
            "cp1": cp1,
            "g_echo_0": g0.squeeze(-1),
            "g_echo_1": g1.squeeze(-1),
        }


class DuplexTurnUltraModel(nn.Module):
    """Unified 50 Hz full-duplex & mono turn-taking model (`DuplexTurn-Ultra`, Apache-2.0).

    Exposes both the standard DuplexTurn SDK interface (`predict`, `predict_duplex`, compatible with
    `StreamingTurnDetector`, Pipecat, and LiveKit) and full 50 Hz sequence outputs (`predict_stereo`,
    `score_turn_50hz`).
    """

    def __init__(
        self,
        base_model: IssenVoxtralV12Model,
        echo_jepa: EchoJEPA50HzWorldModel,
        tokenizer: Any,
        device: torch.device,
        dtype: torch.dtype,
        metadata: dict[str, str] | None = None,
    ):
        super().__init__()
        self.base_model = base_model
        self.echo_jepa = echo_jepa
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.fmt = FORMAT_ULTRA_V2
        self.metadata = metadata or {}
        self.win_s = 15.0
        self.duplex_win_s = 6.0
        self.tick_ms = 80.0
        self.tick_samples = 1280
        self.default_interrupt_thr = float(self.metadata.get("default_interrupt_thr", 0.75))
        self.prefer_unpadded_duplex = True

    def _encode_prefix(self, txt: str) -> list[int]:
        if not txt:
            return []
        return [BOS_TOKEN_ID] + self.tokenizer.encode(txt, bos=False, eos=False)[-127:]

    @torch.inference_mode()
    def _forward_base_stereo_with_hidden(self, w0: torch.Tensor, w1: torch.Tensor):
        captured: dict[str, torch.Tensor] = {}

        def _hook(_m, inp):
            captured["u0"] = inp[0]
            captured["u1"] = inp[1]

        h = self.base_model.vap_xs_50.register_forward_pre_hook(_hook)
        try:
            base_out = self.base_model.forward_stereo(w0, w1)
        finally:
            h.remove()
        return captured["u0"].detach(), captured["u1"].detach(), {k: v.detach() for k, v in base_out.items()}

    @torch.inference_mode()
    def predict_stereo(
        self,
        wav_ch0: np.ndarray,
        wav_ch1: np.ndarray,
        sr: int = SR,
        win_s: float = 40.0,
        stride_s: float = 10.0,
    ) -> dict[str, np.ndarray]:
        """Run strictly causal 50 Hz full-duplex stereo prediction over arbitrary-length 2-channel audio."""
        a0 = np.asarray(wav_ch0, dtype=np.float32)
        a1 = np.asarray(wav_ch1, dtype=np.float32)
        if a0.ndim > 1:
            a0 = a0[:, 0]
        if a1.ndim > 1:
            a1 = a1[:, 0]
        if int(sr) != SR:
            from scipy.signal import resample_poly

            g = math.gcd(SR, int(sr))
            a0 = resample_poly(a0, SR // g, int(sr) // g).astype(np.float32)
            a1 = resample_poly(a1, SR // g, int(sr) // g).astype(np.float32)

        n_raw = min(len(a0), len(a1))
        a0, a1 = a0[:n_raw], a1[:n_raw]
        n_pad = ((max(2560, n_raw) + 1279) // 1280) * 1280
        if n_pad > n_raw:
            a0 = np.pad(a0, (0, n_pad - n_raw))
            a1 = np.pad(a1, (0, n_pad - n_raw))

        t50_tot = n_pad // HOP50
        win_n = int(round(win_s * SR)) // 1280 * 1280
        stride_n = int(round(stride_s * SR)) // 1280 * 1280
        eot_out = np.zeros((t50_tot, 2), dtype=np.float32)
        int_dir_out = np.zeros((t50_tot, 2), dtype=np.float32)
        int_mix_out = np.zeros((t50_tot, 2), dtype=np.float32)
        bg_out = np.zeros((t50_tot, 3), dtype=np.float32)
        vap20_out = np.zeros((t50_tot, 256), dtype=np.float32)
        g_echo_out = np.zeros((t50_tot, 2), dtype=np.float32)

        starts = [0] if n_pad <= win_n else list(range(0, n_pad - win_n + 1, stride_n))
        if starts[-1] + win_n < n_pad:
            starts.append(n_pad - win_n)

        written = 0
        for st in starts:
            ed = min(n_pad, st + win_n)
            w0_t = torch.from_numpy(np.ascontiguousarray(a0[st:ed])).unsqueeze(0).to(self.device)
            w1_t = torch.from_numpy(np.ascontiguousarray(a1[st:ed])).unsqueeze(0).to(self.device)
            with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
                u0, u1, bout = self._forward_base_stereo_with_hidden(w0_t, w1_t)
                o = self.echo_jepa(u0, u1, bout, w0_t, w1_t)

            pfut_xs, _, _ = _vap_logits_to_probs(o["vap_xs_50"][0].float().cpu().numpy())
            _, _, pbins_24 = _vap_logits_to_probs(o["vap_s_50"][0].float().cpu().numpy())
            id_p = torch.sigmoid(o["int_dir_50"][0].float()).cpu().numpy()
            bg_p = F.softmax(o["bargein_0"][0].float(), dim=-1).cpu().numpy()
            v20_lg = o["vap_20_50"][0].float().cpu().numpy()
            ge0 = o["g_echo_0"][0].float().cpu().numpy()
            ge1 = o["g_echo_1"][0].float().cpu().numpy()

            eot_chunk = np.stack([pfut_xs[:, 1], pfut_xs[:, 0]], axis=-1)
            int_mix_chunk = _sigmoid_np(0.70 * _logit_np(id_p) + 0.30 * _logit_np(pbins_24))

            f0, f1 = st // HOP50, ed // HOP50
            take = max(0, written - f0)
            eot_out[f0 + take : f1] = eot_chunk[take:]
            int_dir_out[f0 + take : f1] = id_p[take:]
            int_mix_out[f0 + take : f1] = int_mix_chunk[take:]
            bg_out[f0 + take : f1] = bg_p[take:]
            vap20_out[f0 + take : f1] = v20_lg[take:]
            g_echo_out[f0 + take : f1, 0] = ge0[take:]
            g_echo_out[f0 + take : f1, 1] = ge1[take:]
            written = f1

        t_keep = max(1, n_raw // HOP50)
        return {
            "eot_prob": eot_out[:t_keep],
            "int_prob": int_mix_out[:t_keep],
            "int_dir_prob": int_dir_out[:t_keep],
            "bargein_prob": bg_out[:t_keep],
            "vap20_logits": vap20_out[:t_keep],
            "g_echo": g_echo_out[:t_keep],
            "fps": np.array(50.0, dtype=np.float32),
        }

    @torch.inference_mode()
    def score_turn_50hz(
        self,
        wav: np.ndarray,
        assistant_prompt: str = "",
        history: Optional[list[dict[str, str]]] = None,
        sr: int = SR,
    ) -> np.ndarray:
        """Return strictly causal 50 Hz mono end-of-turn probability curve `P(COMPLETE)`."""
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(-1)
        if int(sr) != SR:
            from scipy.signal import resample_poly

            g = math.gcd(SR, int(sr))
            arr = resample_poly(arr, SR // g, int(sr) // g).astype(np.float32)

        n_raw = len(arr)
        win_n = (MAX_AUDIO_SAMPLES // 1280) * 1280
        stride_n = ((5 * SR) // 1280) * 1280
        n_pad = ((max(2560, n_raw) + 1279) // 1280) * 1280
        if n_pad > n_raw:
            arr = np.pad(arr, (0, n_pad - n_raw))

        probs = np.zeros(n_pad // HOP50, dtype=np.float32)
        ptoks = self._encode_prefix(format_agent_prefix(assistant_prompt, history or []))
        pt_t = torch.tensor([ptoks], dtype=torch.long, device=self.device) if ptoks else None
        pm_t = torch.ones_like(pt_t) if pt_t is not None else None

        starts = [0] if n_pad <= win_n else list(range(0, n_pad - win_n + 1, stride_n))
        if starts[-1] + win_n < n_pad:
            starts.append(n_pad - win_n)

        written = 0
        for st in starts:
            ed = min(n_pad, st + win_n)
            wt = torch.from_numpy(np.ascontiguousarray(arr[st:ed])).unsqueeze(0).to(self.device)
            with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
                o = self.base_model.forward_mono(wt, prefix_ids=pt_t, prefix_mask=pm_t)
            pc = torch.sigmoid(o["sem_eot_50"][0, :, 0].float()).cpu().numpy()
            f0 = st // HOP50
            f1 = f0 + len(pc)
            take = max(0, written - f0)
            probs[f0 + take : f1] = pc[take:]
            written = f1
        return probs[: max(1, n_raw // HOP50)]

    @torch.inference_mode()
    def predict_duplex(self, user_audio: np.ndarray, agent_audio: np.ndarray) -> dict[str, np.ndarray]:
        """Fast 2-channel 50 Hz Echo-JEPA barge-in + 2.0 s VAP pass for `agent_speaking=True`."""
        max_n = int(round(self.duplex_win_s * SR))
        u = np.asarray(user_audio, dtype=np.float32).reshape(-1)[-max_n:]
        a = np.asarray(agent_audio, dtype=np.float32).reshape(-1)[-max_n:]
        out = self.predict_stereo(u, a, sr=SR)
        vap_lg = out["vap20_logits"][-1]
        vap_lg = vap_lg - float(np.max(vap_lg))
        vap_p = np.exp(vap_lg)
        vap_p = (vap_p / np.sum(vap_p)).astype(np.float32)
        return {
            "eou": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "bargein": out["bargein_prob"][-1].astype(np.float32),
            "vap": vap_p,
        }

    @torch.inference_mode()
    def predict(
        self,
        user_audio: np.ndarray,
        agent_audio: np.ndarray | None = None,
        agent_context: str = "",
    ) -> dict[str, np.ndarray | None]:
        """Single-tick SDK prediction compatible with `StreamingTurnDetector`."""
        p_comp = float(self.score_turn_50hz(user_audio, assistant_prompt=agent_context)[-1])
        eou = np.array([p_comp, max(0.0, 1.0 - p_comp), 0.0], dtype=np.float32)
        bargein = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        vap = None
        if agent_audio is not None:
            d = self.predict_duplex(user_audio, agent_audio)
            bargein = d["bargein"]
            vap = d["vap"]
        return {"eou": eou, "bargein": bargein, "vap": vap}


def _resolve_ultra_adapter_path(path_or_repo: str | Path, revision: str | None = None, cache_dir: str | None = None) -> Path:
    p = Path(os.path.expanduser(str(path_or_repo)))
    if p.is_file():
        return p
    if p.is_dir():
        for cand in (
            p / "adapter.safetensors",
            p / "weights" / "duplexturn-ultra-v2" / "adapter.safetensors",
        ):
            if cand.exists():
                return cand
        raise FileNotFoundError(f"No DuplexTurn-Ultra adapter.safetensors found under {p}")

    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            str(path_or_repo),
            "weights/duplexturn-ultra-v2/adapter.safetensors",
            revision=revision,
            cache_dir=cache_dir,
        )
    )


def load_ultra_model(
    path_or_repo: str | Path = "neilonix88/DuplexTurn",
    device: str = "cuda:0",
    revision: str | None = None,
    base_model_id: str = DEFAULT_BASE_MODEL_ID,
    dtype: str = "auto",
    cache_dir: str | None = None,
) -> DuplexTurnUltraModel:
    """Load `DuplexTurn-Ultra` (`EchoJEPA-Voxtral-4B`, Apache-2.0) from a local `.safetensors` or HF repo."""
    from huggingface_hub import hf_hub_download
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import VoxtralRealtimeForConditionalGeneration

    adapter_path = _resolve_ultra_adapter_path(path_or_repo, revision=revision, cache_dir=cache_dir)
    with safe_open(str(adapter_path), framework="pt") as sf_handle:
        meta = dict(sf_handle.metadata() or {})

    dev = torch.device(device)
    p_dt = dtype.strip().lower()
    if p_dt in ("bf16", "bfloat16"):
        tdtype = torch.bfloat16
    elif p_dt in ("fp16", "float16"):
        tdtype = torch.float16
    elif p_dt in ("fp32", "float32"):
        tdtype = torch.float32
    elif dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        tdtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        tdtype = torch.float32

    model_id = str(meta.get("base_model", base_model_id))
    base_vox = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        model_id, cache_dir=cache_dir, torch_dtype=tdtype, attn_implementation="sdpa"
    )
    tekken_path = hf_hub_download(model_id, "tekken.json", cache_dir=cache_dir)
    tokenizer = Tekkenizer.from_file(tekken_path)

    base_model = IssenVoxtralV12Model(
        base_vox,
        lora_r=32,
        enc_lora_r=16,
        delay_frames=1,
        window_12=40 * 12 + 40 // 2,
        window_50=800,
        d_raw=192,
    )
    del base_vox

    sd = load_file(str(adapter_path), device="cpu")
    base_sd = {k: v for k, v in sd.items() if not k.startswith("echo_jepa.")}
    ej_sd = {k[len("echo_jepa.") :]: v for k, v in sd.items() if k.startswith("echo_jepa.")}

    missing, unexpected = base_model.load_state_dict(base_sd, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in Ultra adapter base weights: {unexpected[:8]} (total {len(unexpected)})")
    # Every non-frozen-backbone weight (LoRA, stereo cross-attn, projector, stereo heads, sem_branch, raw_wave, taps) MUST be present in base_sd.
    frozen_prefixes = ("audio_tower.", "language_model.", "mel_frontend.")
    frozen_buffers = {"emb_bos", "emb_pad", "t_cond_base"}
    bad_missing = [
        k for k in missing
        if k not in frozen_buffers
        and not (k.startswith(frozen_prefixes) and ".lora_" not in k and ".cross." not in k)
    ]
    if bad_missing:
        raise RuntimeError(f"Missing required Ultra adapter keys: {bad_missing[:8]} (total {len(bad_missing)})")
    base_model.merge_all_lora_()
    base_model = base_model.to(device=dev, dtype=tdtype).eval()
    base_model.mel_frontend.mel_filters_t = base_model.mel_frontend.mel_filters_t.float()
    base_model.mel_frontend.hann_window = base_model.mel_frontend.hann_window.float()

    echo_jepa = EchoJEPA50HzWorldModel(d=384, d_jepa=192, n_heads=6, window_50=800)
    echo_jepa.load_state_dict(ej_sd, strict=True)
    echo_jepa = echo_jepa.to(device=dev, dtype=tdtype).eval()

    return DuplexTurnUltraModel(
        base_model=base_model,
        echo_jepa=echo_jepa,
        tokenizer=tokenizer,
        device=dev,
        dtype=tdtype,
        metadata=meta,
    )
