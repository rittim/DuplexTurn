"""
Vendored Apache-2.0 Voxtral-Mini-4B-Realtime-2602 + ISSEN-EOT v1.2 base architecture.

Upstream copyright & license:
  - ISSEN-EOT v1.2 (isseninc/issen-eot): Apache License 2.0
  - Voxtral-Mini-4B-Realtime-2602 (mistralai/Voxtral-Mini-4B-Realtime-2602): Apache License 2.0
See THIRD_PARTY_NOTICES.md and LICENSE for full notices.

ISSEN-EOT v1.2  -  Standalone Pure Apache-2.0 Strictly-Causal Multilingual & Full-Duplex Turn-Taking Detector.

Base model: mistralai/Voxtral-Mini-4B-Realtime-2602 (Apache 2.0).
License: Apache 2.0.
Version: 1.2

Single unified checkpoint supporting:
  1. Single-channel voice-agent EOT with optional agent text context (`predict`, `predict_details`, `predict_batch_*`)
      -  100% backwards-compatible API with ISSEN-EOT v1.0 / v1.1.
  2. True O(1) constant-time incremental KV-cache streaming (`create_stream` -> `StreamingTurnDetector.push_chunk_80ms`).
  3. 50 Hz strictly-causal two-channel stereo full-duplex EOT + Interruption + VAD (`predict_stereo`)
      -  exact 0.000e+00 future lookahead and exact 0.000e+00 stereo swap equivariance.

Quickstart:
    import soundfile as sf
    from issen_eot import IssenEotPredictor

    predictor = IssenEotPredictor("isseninc/issen-eot", device="cuda:0")
    wav, sr = sf.read("utterance_16k.wav", dtype="float32")
    prob = predictor.predict(wav, sr=sr, assistant_prompt="How can I help you today?")
    print(f"EOT probability: {prob:.4f}")

    # Full-duplex 50 Hz stereo EOT + Interruption:
    stereo = predictor.predict_stereo(ch0, ch1, sr=16000)
    print(stereo["eot_prob"].shape, stereo["int_prob"].shape)  # [T50, 2]
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_SR = 16000
MAX_AUDIO_SAMPLES = 15 * TARGET_SR
HOP_MEL = 160
N_FFT = 400
LEFT_PAD = 240
GLOBAL_LOG_MEL_MAX = 1.5
BOS_TOKEN_ID = 1
STREAMING_PAD_ID = 32
DEFAULT_BASE_MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"

# Exact 256-state VAP bitmasks for 50 Hz full-duplex EOT & Interruption decoding
_BITS_NP = np.array([[(c >> b) & 1 for b in range(8)] for c in range(256)], dtype=np.float32)
_S0_FAR = _BITS_NP[:, 2] + _BITS_NP[:, 3]
_S1_FAR = _BITS_NP[:, 6] + _BITS_NP[:, 7]
_S0_NEAR = _BITS_NP[:, 0] + _BITS_NP[:, 1]
_S1_NEAR = _BITS_NP[:, 4] + _BITS_NP[:, 5]
_MASK_PFUT_S0 = (_S0_FAR > _S1_FAR).astype(np.float32)
_MASK_PFUT_S1 = (_S1_FAR > _S0_FAR).astype(np.float32)
_MASK_PFUT_EXCL_S0 = ((_S0_FAR > 0) & (_S1_FAR == 0)).astype(np.float32)
_MASK_PFUT_EXCL_S1 = ((_S1_FAR > 0) & (_S0_FAR == 0)).astype(np.float32)
_MASK_BINS_S0 = 0.5 * (_BITS_NP[:, 2] + _BITS_NP[:, 3])
_MASK_BINS_S1 = 0.5 * (_BITS_NP[:, 6] + _BITS_NP[:, 7])


def _resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if orig_sr == target_sr or len(arr) == 0:
        return arr
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(orig_sr), int(target_sr))
        return resample_poly(arr, int(target_sr) // g, int(orig_sr) // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(len(arr) * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False, dtype=np.float64)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def format_agent_prefix(
    assistant_prompt: str = "",
    history: Optional[list[dict[str, str]]] = None,
) -> str:
    """Format preceding agent/user dialogue context for the Voxtral LM prefix."""
    parts: list[str] = []
    for h in (history or [])[-3:]:
        t_txt = str(h.get("tutor") or h.get("assistant") or "").strip()[:180]
        u_txt = str(h.get("user") or "").strip()[:140]
        if t_txt:
            parts.append(f"Agent: {t_txt}")
        if u_txt:
            parts.append(f"User: {u_txt}")
    tp = str(assistant_prompt or "").strip()[:320]
    if tp:
        parts.append(f"Agent: {tp}")
    return ("\n".join(parts) + "\nUser: ") if parts else ""


def _make_bit_swap_perm() -> torch.Tensor:
    return torch.tensor([((c & 0x0F) << 4) | ((c >> 4) & 0x0F) for c in range(256)], dtype=torch.long)


def _vap_logits_to_probs(vap_logits_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode [T, 256] VAP logits into (pfut [T, 2], pfut_excl [T, 2], pbins [T, 2])."""
    m = vap_logits_np.max(axis=-1, keepdims=True)
    e = np.exp(vap_logits_np - m)
    p = e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)
    p0 = p @ _MASK_PFUT_S0
    p1 = p @ _MASK_PFUT_S1
    pfut = np.stack([p0 / np.maximum(p0 + p1, 1e-7), p1 / np.maximum(p0 + p1, 1e-7)], axis=-1)
    pe0 = p @ _MASK_PFUT_EXCL_S0
    pe1 = p @ _MASK_PFUT_EXCL_S1
    pfut_excl = np.stack([pe0 / np.maximum(pe0 + pe1, 1e-7), pe1 / np.maximum(pe0 + pe1, 1e-7)], axis=-1)
    b0 = p @ _MASK_BINS_S0
    b1 = p @ _MASK_BINS_S1
    pbins = np.stack([b0 / np.maximum(b0 + b1, 1e-7), b1 / np.maximum(b0 + b1, 1e-7)], axis=-1)
    return pfut.astype(np.float32), pfut_excl.astype(np.float32), pbins.astype(np.float32)


def _logit_np(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)


class CausalVoxtralMelFrontend(nn.Module):
    """Exact 0.00 ms lookahead 128-bin log-mel frontend matching Voxtral-Mini-4B-Realtime-2602."""

    def __init__(self) -> None:
        super().__init__()
        from transformers.audio_utils import mel_filter_bank

        mel_fb = mel_filter_bank(
            num_frequency_bins=1 + N_FFT // 2,
            num_mel_filters=128,
            min_frequency=0.0,
            max_frequency=8000.0,
            sampling_rate=TARGET_SR,
            norm="slaney",
            mel_scale="slaney",
        )
        self.register_buffer("mel_filters_t", torch.from_numpy(mel_fb.T.astype(np.float32)), persistent=False)
        self.register_buffer("hann_window", torch.hann_window(N_FFT, dtype=torch.float32), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = F.pad(wav.float(), (LEFT_PAD, 0))
        stft = torch.stft(
            x, n_fft=N_FFT, hop_length=HOP_MEL, win_length=N_FFT,
            window=self.hann_window.float(), center=False, return_complex=True,
        )
        mag2 = stft.real.square() + stft.imag.square()
        mel = torch.matmul(self.mel_filters_t.float(), mag2)
        log_mel = torch.clamp(mel, min=1e-10).log10()
        log_mel = torch.clamp(log_mel, min=GLOBAL_LOG_MEL_MAX - 8.0)
        return (log_mel + 4.0) * 0.25


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class _CausalConvNeXt1D(nn.Module):
    def __init__(self, d: int, k: int = 7, mult: int = 2) -> None:
        super().__init__()
        self.k = k
        self.dw = nn.Conv1d(d, d, kernel_size=k, groups=d)
        self.norm = RMSNorm(d)
        self.pw1 = nn.Linear(d, d * mult, bias=False)
        self.pw2 = nn.Linear(d * mult, d, bias=False)
        self.scale = nn.Parameter(torch.full((d,), 0.2))

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        y = self.dw(F.pad(x_btd.transpose(1, 2), (self.k - 1, 0))).transpose(1, 2)
        y = self.pw2(F.gelu(self.pw1(self.norm(y))))
        return x_btd + self.scale.to(x_btd.dtype) * y


class CausalRawWave50Hz(nn.Module):
    """Pure Apache-2.0 strictly-causal raw-waveform 50 Hz prosody encoder (0.000e+00 lookahead)."""

    def __init__(self, d_raw: int = 192) -> None:
        super().__init__()
        self.d_raw = d_raw
        self.specs = ((1, 48, 9, 4), (48, 96, 11, 5), (96, 144, 9, 4), (144, d_raw, 9, 4))
        self.convs = nn.ModuleList([nn.Conv1d(ic, oc, kernel_size=k, stride=s) for ic, oc, k, s in self.specs])
        self.norms = nn.ModuleList([RMSNorm(oc) for _, oc, _, _ in self.specs])
        self.blocks = nn.ModuleList([_CausalConvNeXt1D(d_raw, k=7, mult=2) for _ in range(2)])
        self.out_norm = RMSNorm(d_raw)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = wav.float().unsqueeze(1).to(self.convs[0].weight.dtype)
        for (_, _, k, s), conv, norm in zip(self.specs, self.convs, self.norms):
            x = conv(F.pad(x, (k - s, 0)))
            x = F.gelu(norm(x.transpose(1, 2))).transpose(1, 2)
        h = x.transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        raw_50 = self.out_norm(h)
        B, T50, D = raw_50.shape
        T12 = T50 // 4
        raw_12 = raw_50[:, : T12 * 4, :].view(B, T12, 4, D).mean(dim=2)
        return raw_50, raw_12


def _causal_ma_1d(x: torch.Tensor, k: int) -> torch.Tensor:
    xp = F.pad(x.unsqueeze(1), (k - 1, 0), mode="replicate")
    return F.avg_pool1d(xp, kernel_size=k, stride=1).squeeze(1)


def _causal_window_mean_3d(x: torch.Tensor, w: int) -> torch.Tensor:
    T = x.shape[1]
    cs = x.float().cumsum(dim=1)
    if T > w:
        ws = cs.clone()
        ws[:, w:, :] = cs[:, w:, :] - cs[:, :-w, :]
        denom = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).clamp(max=float(w)).view(1, T, 1)
    else:
        ws = cs
        denom = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
    return (ws / denom).to(x.dtype)


def _channel_dsp_extras_50hz(wav: torch.Tensor, n_log: torch.Tensor) -> torch.Tensor:
    B, N = wav.shape
    T50 = N // 320
    frames = wav[:, : T50 * 320].float().view(B, T50, 320)
    zcr = (frames[:, :, 1:] * frames[:, :, :-1] < 0).float().mean(dim=-1)
    zcr_diff = zcr - _causal_ma_1d(zcr, 40)
    e_tot = frames.square().mean(dim=-1) + 1e-8
    e_hf = (frames[:, :, 1:] - frames[:, :, :-1]).square().mean(dim=-1) + 1e-8
    hf_ratio = (torch.log10(e_hf) - torch.log10(e_tot)).clamp(-2.0, 1.0)
    fc = frames - frames.mean(dim=-1, keepdim=True)
    e0 = fc.square().sum(dim=-1, keepdim=True) + 1e-7
    spec = torch.fft.rfft(fc, n=640, dim=-1)
    ac = torch.fft.irfft(spec.real.square() + spec.imag.square(), n=640, dim=-1)
    max_r, best_off = (ac[:, :, 40:220] / e0).max(dim=-1)
    voicing = max_r.clamp(0.0, 1.0)
    f0_hz = 16000.0 / (best_off.float() + 40.0)
    voiced_mask = (voicing > 0.30) & (e_tot > 1e-5)
    f0_norm = torch.where(voiced_mask, torch.log2(f0_hz / 150.0).clamp(-1.5, 1.5), torch.zeros_like(voicing))
    f0_slope = f0_norm - _causal_ma_1d(f0_norm, 15)
    xp_pk = F.pad(n_log.unsqueeze(1), (149, 0), mode="replicate")
    peak_n = F.max_pool1d(xp_pk, kernel_size=150, stride=1).squeeze(1)
    thr_n = torch.clamp(peak_n - 0.35, min=-0.65)
    is_act = (n_log >= thr_n).long()
    idx = torch.arange(1, T50 + 1, device=wav.device, dtype=torch.long).view(1, T50)
    last_act = torch.cummax(is_act * idx, dim=1).values
    sil_dur_log = torch.log1p(((idx - last_act).float() * 0.02).clamp(0.0, 5.0))
    return torch.stack([zcr, zcr_diff, hf_ratio, voicing, f0_norm, f0_slope, sil_dur_log], dim=-1)


def compute_causal_dsp_50hz(
    w0: torch.Tensor, w1: Optional[torch.Tensor]
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    B, N = w0.shape
    T50 = N // 320
    e0 = torch.log10(w0[:, : T50 * 320].float().view(B, T50, 320).square().mean(dim=-1) + 1e-8)
    n0 = (e0 + 4.0) * 0.25
    d0_1 = n0 - F.pad(n0[:, :-1], (1, 0), mode="replicate")
    m0_5 = n0 - _causal_ma_1d(n0, 5)
    m0_15 = n0 - _causal_ma_1d(n0, 15)
    m0_40 = n0 - _causal_ma_1d(n0, 40)
    ex0 = _channel_dsp_extras_50hz(w0, n0)
    if w1 is None:
        n1 = torch.full_like(n0, -1.0)
        z = torch.zeros_like(n0)
        c0 = torch.stack([n0, n1, n0 - n1, d0_1, z, m0_5, z, m0_15, m0_40], dim=-1)
        return c0, None, ex0, None
    e1 = torch.log10(w1[:, : T50 * 320].float().view(B, T50, 320).square().mean(dim=-1) + 1e-8)
    n1 = (e1 + 4.0) * 0.25
    d1_1 = n1 - F.pad(n1[:, :-1], (1, 0), mode="replicate")
    m1_5 = n1 - _causal_ma_1d(n1, 5)
    m1_15 = n1 - _causal_ma_1d(n1, 15)
    m1_40 = n1 - _causal_ma_1d(n1, 40)
    ex1 = _channel_dsp_extras_50hz(w1, n1)
    c0 = torch.stack([n0, n1, n0 - n1, d0_1, d1_1, m0_5, m1_5, m0_15, m0_40], dim=-1)
    c1 = torch.stack([n1, n0, n1 - n0, d1_1, d0_1, m1_5, m0_5, m1_15, m1_40], dim=-1)
    return c0, c1, ex0, ex1


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _rope_cache(
    T: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0, pos_offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(pos_offset, pos_offset + T, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    return freqs.cos().to(dtype)[None, None, :, :], freqs.sin().to(dtype)[None, None, :, :]


def _causal_swa_mask(T_q: int, T_k: int, window: int, device: torch.device, q_offset: int = 0) -> Optional[torch.Tensor]:
    if q_offset == 0 and T_q == T_k and T_q <= window:
        return None
    qi = torch.arange(q_offset, q_offset + T_q, device=device)[:, None]
    kj = torch.arange(T_k, device=device)[None, :]
    diff = qi - kj
    return ((diff >= 0) & (diff < window))[None, None, :, :]


class CausalSWARoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: int = 600, drop: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, q_in: torch.Tensor, kv_in: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, T, D = q_in.shape
        q = _apply_rope(self.q_proj(q_in).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_proj(kv_in).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(kv_in).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, mult: float = 2.6667, drop: float = 0.0) -> None:
        super().__init__()
        h = int(round(d_model * mult / 64.0)) * 64
        self.w12 = nn.Linear(d_model, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d_model, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CausalSelfBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: int = 600, drop: float = 0.0) -> None:
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = CausalSWARoPEAttention(d_model, n_heads, window=window, drop=drop)
        self.n2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, drop=drop)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        s = self.n1(x)
        x = x + self.drop(self.attn(s, s, cos, sin, mask))
        x = x + self.drop(self.ffn(self.n2(x)))
        return x


class SymmetricCrossStereoBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: int = 600, drop: float = 0.0) -> None:
        super().__init__()
        self.ns = RMSNorm(d_model)
        self.self_attn = CausalSWARoPEAttention(d_model, n_heads, window=window, drop=drop)
        self.nc_q = RMSNorm(d_model)
        self.nc_kv = RMSNorm(d_model)
        self.cross_attn = CausalSWARoPEAttention(d_model, n_heads, window=window, drop=drop)
        self.nf = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, drop=drop)
        self.drop = nn.Dropout(drop)

    def forward(
        self, h0: torch.Tensor, h1: Optional[torch.Tensor], cos: torch.Tensor, sin: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if h1 is None:
            s0 = self.ns(h0)
            h0 = h0 + self.drop(self.self_attn(s0, s0, cos, sin, mask))
            h0 = h0 + self.drop(self.ffn(self.nf(h0)))
            return h0, None
        s0, s1 = self.ns(h0), self.ns(h1)
        h0 = h0 + self.drop(self.self_attn(s0, s0, cos, sin, mask))
        h1 = h1 + self.drop(self.self_attn(s1, s1, cos, sin, mask))
        q0, q1 = self.nc_q(h0), self.nc_q(h1)
        k0, k1 = self.nc_kv(h0), self.nc_kv(h1)
        h0 = h0 + self.drop(self.cross_attn(q0, k1, cos, sin, mask))
        h1 = h1 + self.drop(self.cross_attn(q1, k0, cos, sin, mask))
        h0 = h0 + self.drop(self.ffn(self.nf(h0)))
        h1 = h1 + self.drop(self.ffn(self.nf(h1)))
        return h0, h1


class ZeroInitStereoCrossAdapter(nn.Module):
    def __init__(self, d_lm: int = 3072, d_bot: int = 512, n_heads: int = 8, window_12: int = 600) -> None:
        super().__init__()
        self.d_bot = d_bot
        self.n_heads = n_heads
        self.head_dim = d_bot // n_heads
        self.window = window_12
        self.norm_q = RMSNorm(d_lm)
        self.norm_kv = RMSNorm(d_lm)
        self.q_proj = nn.Linear(d_lm, d_bot, bias=False)
        self.k_proj = nn.Linear(d_lm, d_bot, bias=False)
        self.v_proj = nn.Linear(d_lm, d_bot, bias=False)
        self.o_proj = nn.Linear(d_bot, d_lm, bias=False)
        self.gate = nn.Parameter(torch.zeros(d_lm))

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h0.shape
        cos, sin = _rope_cache(T, self.head_dim, h0.device, h0.dtype, base=10000.0)
        mask = _causal_swa_mask(T, T, self.window, h0.device)
        q0 = _apply_rope(self.q_proj(self.norm_q(h0)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        q1 = _apply_rope(self.q_proj(self.norm_q(h1)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        kv0, kv1 = self.norm_kv(h0), self.norm_kv(h1)
        k0 = _apply_rope(self.k_proj(kv0).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k1 = _apply_rope(self.k_proj(kv1).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v0 = self.v_proj(kv0).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v1 = self.v_proj(kv1).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if mask is None:
            c0 = F.scaled_dot_product_attention(q0, k1, v1, is_causal=True)
            c1 = F.scaled_dot_product_attention(q1, k0, v0, is_causal=True)
        else:
            c0 = F.scaled_dot_product_attention(q0, k1, v1, attn_mask=mask, is_causal=False)
            c1 = F.scaled_dot_product_attention(q1, k0, v0, attn_mask=mask, is_causal=False)
        g = torch.tanh(self.gate).to(h0.dtype)
        return (
            h0 + g * self.o_proj(c0.transpose(1, 2).contiguous().view(B, T, self.d_bot)),
            h1 + g * self.o_proj(c1.transpose(1, 2).contiguous().view(B, T, self.d_bot)),
        )


class ZeroInitPartnerInputFusion(nn.Module):
    def __init__(self, d_lm: int = 3072, d_bot: int = 512) -> None:
        super().__init__()
        self.norm = RMSNorm(d_lm)
        self.down = nn.Linear(d_lm, d_bot, bias=False)
        self.up = nn.Linear(d_bot, d_lm, bias=False)
        self.gate = nn.Parameter(torch.zeros(d_lm))

    def forward(self, a0: torch.Tensor, a1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.tanh(self.gate).to(a0.dtype)
        return a0 + g * self.up(F.gelu(self.down(self.norm(a1)))), a1 + g * self.up(F.gelu(self.down(self.norm(a0))))


class StereoCrossLayerWrapper(nn.Module):
    def __init__(self, orig_layer: nn.Module, cross_adapter: ZeroInitStereoCrossAdapter) -> None:
        super().__init__()
        self.layer = orig_layer
        self.cross = cross_adapter
        self.stereo_mode = False

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.layer(*args, **kwargs)
        if not self.stereo_mode:
            return out
        h = out[0] if isinstance(out, tuple) else out
        B = h.shape[0] // 2
        h0, h1 = self.cross(h[:B], h[B:])
        h_new = torch.cat([h0, h1], dim=0)
        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new


class SymmetricVAPHead(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(0.0), nn.Linear(d_model, 256))
        self.register_buffer("swap_perm", _make_bit_swap_perm(), persistent=False)

    def forward(self, h0: torch.Tensor, h1: Optional[torch.Tensor]) -> torch.Tensor:
        u0 = self.norm(h0)
        u1 = torch.zeros_like(u0) if h1 is None else self.norm(h1)
        l01 = self.proj(torch.cat([u0, u1], dim=-1))
        l10 = self.proj(torch.cat([u1, u0], dim=-1))[..., self.swap_perm]
        return 0.5 * (l01 + l10)


class LinearLoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / float(r)
        self.lora_a = nn.Linear(base.in_features, r, bias=False)
        self.lora_b = nn.Linear(r, base.out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x.to(self.lora_a.weight.dtype))).to(x.dtype) * self.scale

    def merge_into_base_(self) -> None:
        with torch.no_grad():
            delta = (self.lora_b.weight.float() @ self.lora_a.weight.float()) * self.scale
            self.base.weight.data.add_(delta.to(self.base.weight.dtype))


def _inject_lora_on_layers(
    layers: nn.ModuleList,
    start_idx: int,
    r: int,
    alpha: float,
    attn_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    mlp_targets: tuple[str, ...] = (),
) -> None:
    for li in range(start_idx, len(layers)):
        layer = layers[li].layer if isinstance(layers[li], StereoCrossLayerWrapper) else layers[li]
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for t in attn_targets:
                orig = getattr(attn, t, None)
                if isinstance(orig, nn.Linear):
                    setattr(attn, t, LinearLoRA(orig, r=r, alpha=alpha))
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and mlp_targets:
            for t in mlp_targets:
                orig = getattr(mlp, t, None)
                if isinstance(orig, nn.Linear):
                    setattr(mlp, t, LinearLoRA(orig, r=r, alpha=alpha))
        elif mlp_targets:
            for t in mlp_targets:
                orig = getattr(layer, t, None)
                if isinstance(orig, nn.Linear):
                    setattr(layer, t, LinearLoRA(orig, r=r, alpha=alpha))


class MidLayerAcousticTap(nn.Module):
    def __init__(self, d_enc: int = 1280, tap_indices: tuple[int, ...] = (8, 16, 24, 31)) -> None:
        super().__init__()
        self.tap_indices = tap_indices
        self.norms = nn.ModuleList([RMSNorm(d_enc) for _ in tap_indices])
        self.projs = nn.ModuleList([nn.Linear(d_enc, d_enc // 4, bias=False) for _ in tap_indices])
        self.out = nn.Linear((d_enc // 4) * len(tap_indices), d_enc, bias=False)
        self.gate = nn.Parameter(torch.zeros(d_enc))

    def forward(self, enc_hs: tuple[torch.Tensor, ...], T_use: int, dtype: torch.dtype) -> torch.Tensor:
        parts = [p(n(enc_hs[idx][:, :T_use, :].to(dtype))) for idx, n, p in zip(self.tap_indices, self.norms, self.projs)]
        return torch.tanh(self.gate).to(dtype) * self.out(F.gelu(torch.cat(parts, dim=-1)))


class SemanticTimingBranch50Hz(nn.Module):
    """Decoupled 3072-dim Multilingual Semantic & Timing Branch (Branch B)."""

    def __init__(
        self,
        d_dec: int = 3072,
        d_enc: int = 1280,
        d_raw: int = 192,
        d_sem12: int = 512,
        d_sem50: int = 384,
        lm_taps: tuple[int, ...] = (6, 13, 20, 26),
        window_12: int = 200,
        window_50: int = 400,
    ) -> None:
        super().__init__()
        self.lm_taps = lm_taps
        self.window_12 = window_12
        self.window_50 = window_50
        self.w_body_50 = 120

        self.lm_norms = nn.ModuleList([RMSNorm(d_dec) for _ in lm_taps])
        self.lm_projs = nn.ModuleList([nn.Linear(d_dec, 256, bias=False) for _ in lm_taps])
        self.norm_e12 = RMSNorm(d_enc)
        self.proj_e12 = nn.Linear(d_enc, 192, bias=False)
        self.norm_r12 = RMSNorm(d_raw)
        self.proj_r12 = nn.Linear(d_raw, 128, bias=False)
        self.fuse_12 = nn.Sequential(nn.Linear(256 * len(lm_taps) + 192 + 128, d_sem12), RMSNorm(d_sem12), nn.GELU(), nn.Dropout(0.0))
        self.utt_blocks_12 = nn.ModuleList([CausalSelfBlock(d_sem12, 8, window=window_12) for _ in range(2)])
        self.norm_s12_out = RMSNorm(d_sem12)

        self.norm_e50 = RMSNorm(d_enc)
        self.proj_e50_cur = nn.Linear(d_enc, 128, bias=False)
        self.proj_e50_diff = nn.Linear(d_enc, 128, bias=False)
        self.norm_r50 = RMSNorm(d_raw)
        self.proj_r50_cur = nn.Linear(d_raw, 64, bias=False)
        self.proj_r50_diff = nn.Linear(d_raw, 64, bias=False)
        self.proj_dsp = nn.Sequential(RMSNorm(16), nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64))
        self.phase_emb = nn.Embedding(5, 32)
        self.fuse_50 = nn.Sequential(nn.Linear(d_sem12 + 256 + 128 + 64 + 32, d_sem50), RMSNorm(d_sem50), nn.GELU(), nn.Dropout(0.0))
        self.ref_blocks_50 = nn.ModuleList([CausalSelfBlock(d_sem50, 6, window=window_50) for _ in range(2)])

        self.sem_eot_head = nn.Sequential(RMSNorm(d_sem50), nn.Linear(d_sem50, d_sem50 // 2), nn.GELU(), nn.Dropout(0.0), nn.Linear(d_sem50 // 2, 1))
        self.resump_4h_head = nn.Sequential(RMSNorm(d_sem50), nn.Linear(d_sem50, d_sem50 // 2), nn.GELU(), nn.Linear(d_sem50 // 2, 4))
        self.onset_log_head = nn.Sequential(RMSNorm(d_sem50), nn.Linear(d_sem50, d_sem50 // 2), nn.GELU(), nn.Linear(d_sem50 // 2, 1))

    def forward(
        self,
        lm_tapped: list[torch.Tensor],
        e12: torch.Tensor,
        e50: torch.Tensor,
        raw_12: torch.Tensor,
        raw_50: torch.Tensor,
        dsp16: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, T12, _ = e12.shape
        T50 = e50.shape[1]
        device, dtype = e12.device, e12.dtype

        lm_cat = torch.cat([p(n(h.to(dtype))) for h, n, p in zip(lm_tapped, self.lm_norms, self.lm_projs)], dim=-1)
        s12 = self.fuse_12(torch.cat([lm_cat, self.proj_e12(self.norm_e12(e12)), self.proj_r12(self.norm_r12(raw_12.to(dtype)))], dim=-1))
        cos12, sin12 = _rope_cache(T12, self.utt_blocks_12[0].attn.head_dim, device, dtype, base=10000.0)
        mask12 = _causal_swa_mask(T12, T12, self.window_12, device)
        for blk in self.utt_blocks_12:
            s12 = blk(s12, cos12, sin12, mask12)
        s12_n = self.norm_s12_out(s12)

        z3 = torch.zeros((B, 3, s12_n.shape[-1]), device=device, dtype=dtype)
        s50 = torch.cat([z3, s12_n.repeat_interleave(4, dim=1)[:, : T50 - 3, :]], dim=1)

        en = self.norm_e50(e50)
        e_body = _causal_window_mean_3d(en, self.w_body_50)
        e_feat = torch.cat([self.proj_e50_cur(en), self.proj_e50_diff(en - e_body)], dim=-1)

        rn = self.norm_r50(raw_50.to(dtype))
        r_body = _causal_window_mean_3d(rn, self.w_body_50)
        r_feat = torch.cat([self.proj_r50_cur(rn), self.proj_r50_diff(rn - r_body)], dim=-1)

        d_feat = self.proj_dsp(dsp16.to(dtype))
        k_idx = torch.arange(T50, device=device)
        phase_id = torch.where(k_idx < 3, torch.full_like(k_idx, 4), (k_idx - 3) % 4)
        ph_emb = self.phase_emb(phase_id).to(dtype).unsqueeze(0).expand(B, -1, -1)

        u = self.fuse_50(torch.cat([s50, e_feat, r_feat, d_feat, ph_emb], dim=-1))
        cos50, sin50 = _rope_cache(T50, self.ref_blocks_50[0].attn.head_dim, device, dtype, base=40000.0)
        mask50 = _causal_swa_mask(T50, T50, self.window_50, device)
        for blk in self.ref_blocks_50:
            u = blk(u, cos50, sin50, mask50)

        return {
            "sem_eot_50": self.sem_eot_head(u),
            "resump_4h_50": self.resump_4h_head(u),
            "onset_log_50": self.onset_log_head(u),
        }


class IssenVoxtralV12Model(nn.Module):
    """Unified Pure Apache-2.0 ISSEN-EOT v1.2 Model (Decoupled Full-Duplex Stereo + Multilingual Mono)."""

    def __init__(
        self,
        voxtral_model: nn.Module,
        lora_r: int = 32,
        enc_lora_r: int = 16,
        delay_frames: int = 1,
        window_12: int = 500,
        window_50: int = 800,
        d_raw: int = 192,
    ) -> None:
        super().__init__()
        self.mel_frontend = CausalVoxtralMelFrontend()
        self.raw_wave = CausalRawWave50Hz(d_raw=d_raw)
        self.window_12 = window_12
        self.window_50 = window_50

        base = voxtral_model.model if hasattr(voxtral_model, "model") else voxtral_model
        self.audio_tower = base.audio_tower
        self.multi_modal_projector = base.multi_modal_projector
        self.language_model = base.language_model
        n_lm = len(self.language_model.layers)
        n_enc = len(self.audio_tower.layers)

        with torch.no_grad():
            emb_tbl = self.language_model.get_input_embeddings()
            ebos = emb_tbl(torch.tensor([BOS_TOKEN_ID], dtype=torch.long)).squeeze(0).detach().clone()
            epad = emb_tbl(torch.tensor([STREAMING_PAD_ID], dtype=torch.long)).squeeze(0).detach().clone()
            t_cond_init = base.time_embedding(torch.full((1,), int(delay_frames), dtype=ebos.dtype)).detach().clone()
        self.register_buffer("emb_bos", ebos, persistent=True)
        self.register_buffer("emb_pad", epad, persistent=True)
        self.register_buffer("t_cond_base", t_cond_init, persistent=True)
        self.t_cond_delta = nn.Parameter(torch.zeros_like(t_cond_init, dtype=torch.float32))
        self.keep_embed_tokens = True

        if enc_lora_r > 0:
            _inject_lora_on_layers(self.audio_tower.layers, 0, r=enc_lora_r, alpha=float(enc_lora_r * 2))
            _inject_lora_on_layers(
                self.audio_tower.layers, max(0, n_enc - 8), r=enc_lora_r, alpha=float(enc_lora_r * 2),
                attn_targets=(), mlp_targets=("fc1", "fc2", "gate_proj", "up_proj", "down_proj"),
            )

        d_enc = int(base.config.audio_config.hidden_size)
        d_dec = int(base.config.text_config.hidden_size)
        self.downsample_factor = int(base.config.downsample_factor)
        tap_e = tuple(sorted(set([min(n_enc, x) for x in (8, 16, 24, n_enc)])))
        self.mid_enc_tap = MidLayerAcousticTap(d_enc=d_enc, tap_indices=tap_e)

        self.partner_in_fusion = ZeroInitPartnerInputFusion(d_lm=d_dec, d_bot=512)
        self.cross_wrappers: list[StereoCrossLayerWrapper] = []
        for li in sorted(set(li for li in (2, 5, 8, 10, 13, 15, 18, 20, 24) if li < n_lm)):
            wrp = StereoCrossLayerWrapper(self.language_model.layers[li], ZeroInitStereoCrossAdapter(d_lm=d_dec, d_bot=512, n_heads=8, window_12=window_12))
            self.language_model.layers[li] = wrp
            self.cross_wrappers.append(wrp)

        if lora_r > 0:
            _inject_lora_on_layers(self.language_model.layers, 0, r=lora_r, alpha=float(lora_r * 2))
            _inject_lora_on_layers(
                self.language_model.layers, n_lm // 2, r=max(8, lora_r // 2), alpha=float(max(8, lora_r // 2) * 2),
                attn_targets=(), mlp_targets=("gate_proj", "up_proj", "down_proj"),
            )

        self.n_enc_states = n_enc + 1
        self.n_dec_states = n_lm + 1
        self.lm_taps = tuple(sorted(set([min(n_lm, x) for x in (6, 13, 20, n_lm)])))
        self.enc_mix_50 = nn.Parameter(torch.linspace(-1.0, 1.0, self.n_enc_states))
        self.enc_mix_12 = nn.Parameter(torch.linspace(-1.0, 1.0, self.n_enc_states))
        self.dec_mix_12 = nn.Parameter(torch.linspace(-0.5, 1.0, self.n_dec_states))

        d_12, d_50 = 512, 384
        self.norm_dec_12 = RMSNorm(d_dec)
        self.norm_enc_12 = RMSNorm(d_enc)
        self.proj_dec_12 = nn.Linear(d_dec, d_12, bias=False)
        self.proj_enc_12 = nn.Linear(d_enc, d_12, bias=False)
        self.proj_raw_12 = nn.Linear(d_raw, d_12, bias=False)
        self.raw_12_gate = nn.Parameter(torch.zeros(d_12))
        self.in_drop_12 = nn.Dropout(0.0)
        self.self_blocks_12 = nn.ModuleList([CausalSelfBlock(d_12, 8, window=window_12) for _ in range(2)])
        self.cross_blocks_12 = nn.ModuleList([SymmetricCrossStereoBlock(d_12, 8, window=window_12) for _ in range(6)])
        self.vap_s_12 = SymmetricVAPHead(d_12)
        self.vap_l_12 = SymmetricVAPHead(d_12)
        self.vad_head_12 = nn.Linear(d_12, 1)

        self.norm_enc_50 = RMSNorm(d_enc)
        self.norm_ctx_12 = RMSNorm(d_12)
        self.proj_enc_self_50 = nn.Linear(d_enc, 192, bias=False)
        self.proj_enc_other_50 = nn.Linear(d_enc, 96, bias=False)
        self.proj_ctx_self_50 = nn.Linear(d_12, 192, bias=False)
        self.proj_ctx_other_50 = nn.Linear(d_12, 96, bias=False)
        self.proj_cue_50 = nn.Sequential(nn.Linear(9, 64), nn.GELU(), nn.Linear(64, 64))
        self.proj_raw_self_50 = nn.Linear(d_raw, 64, bias=False)
        self.proj_raw_other_50 = nn.Linear(d_raw, 32, bias=False)
        self.proj_dsp_ex_50 = nn.Sequential(RMSNorm(14), nn.Linear(14, 32), nn.GELU())
        self.stereo_extra_proj = nn.Linear(128, d_50, bias=False)
        self.stereo_extra_gate = nn.Parameter(torch.zeros(d_50))
        self.phase_emb_50 = nn.Embedding(5, 32)
        self.fuse_in_50 = nn.Sequential(nn.Linear(672, d_50), RMSNorm(d_50), nn.GELU(), nn.Dropout(0.0))
        self.refine_blocks_50 = nn.ModuleList([SymmetricCrossStereoBlock(d_50, 6, window=window_50) for _ in range(4)])

        self.vap_xs_50 = SymmetricVAPHead(d_50)
        self.vap_s_50 = SymmetricVAPHead(d_50)
        self.vap_l_50 = SymmetricVAPHead(d_50)
        self.vad_head_50 = nn.Linear(d_50, 1)
        self.eot_dir_50 = nn.Sequential(RMSNorm(d_50), nn.Linear(d_50, d_50 // 2), nn.GELU(), nn.Linear(d_50 // 2, 1))
        self.int_dir_50 = nn.Sequential(RMSNorm(d_50), nn.Linear(d_50, d_50 // 2), nn.GELU(), nn.Linear(d_50 // 2, 1))

        self.sem_branch = SemanticTimingBranch50Hz(
            d_dec=d_dec, d_enc=d_enc, d_raw=d_raw, d_sem12=512, d_sem50=384, lm_taps=self.lm_taps, window_12=200, window_50=400,
        )

    def _set_stereo_mode(self, enabled: bool) -> None:
        for w in self.cross_wrappers:
            w.stereo_mode = enabled

    def merge_all_lora_(self) -> None:
        def _unwrap(parent: nn.Module) -> None:
            for name, child in list(parent.named_children()):
                if isinstance(child, LinearLoRA):
                    child.merge_into_base_()
                    setattr(parent, name, child.base)
                else:
                    _unwrap(child)

        _unwrap(self)

    def unwrap_stereo_for_mono_serving_(self) -> None:
        """Optional: unwrap StereoCrossLayerWrapper & free stereo-only Branch A params when serving mono only."""
        for li in range(len(self.language_model.layers)):
            if isinstance(self.language_model.layers[li], StereoCrossLayerWrapper):
                self.language_model.layers[li] = self.language_model.layers[li].layer
        self.cross_wrappers.clear()
        for attr in (
            "partner_in_fusion", "norm_dec_12", "norm_enc_12", "proj_dec_12", "proj_enc_12", "proj_raw_12",
            "self_blocks_12", "cross_blocks_12", "vap_s_12", "vap_l_12", "vad_head_12",
            "norm_enc_50", "norm_ctx_12", "proj_enc_self_50", "proj_enc_other_50", "proj_ctx_self_50",
            "proj_ctx_other_50", "proj_cue_50", "proj_raw_self_50", "proj_raw_other_50", "proj_dsp_ex_50",
            "stereo_extra_proj", "phase_emb_50", "fuse_in_50", "refine_blocks_50",
            "vap_xs_50", "vap_s_50", "vap_l_50", "vad_head_50", "eot_dir_50", "int_dir_50",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def _get_t_cond(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return (self.t_cond_base.float() + self.t_cond_delta.float()).to(device=device, dtype=dtype)[None, ...]

    def _encode_audio(self, wav_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N_ch = wav_batch.shape[0]
        mel = self.mel_frontend(wav_batch)
        enc_dtype = next(self.audio_tower.parameters()).dtype
        a_out = self.audio_tower(input_features=mel.to(enc_dtype), output_hidden_states=True, return_dict=True, use_cache=False)
        enc_hs = a_out.hidden_states
        last_enc = a_out.last_hidden_state
        T50 = last_enc.shape[1]
        T12 = T50 // self.downsample_factor
        T50_use = T12 * 4
        audio_embeds = self.multi_modal_projector(last_enc[:, :T50_use, :].reshape(N_ch, T12, -1))
        w50 = F.softmax(self.enc_mix_50.float(), dim=0)
        w12 = F.softmax(self.enc_mix_12.float(), dim=0)
        tap = self.mid_enc_tap(enc_hs, T50_use, audio_embeds.dtype)
        e50 = sum(w50[i] * enc_hs[i][:, :T50_use, :].float() for i in range(self.n_enc_states)).to(audio_embeds.dtype) + tap
        e12 = (sum(w12[i] * enc_hs[i][:, :T50_use, :].float() for i in range(self.n_enc_states)).to(audio_embeds.dtype) + tap).view(N_ch, T12, 4, -1).mean(dim=2)
        raw_50, raw_12 = self.raw_wave(wav_batch[:, : T12 * 1280])
        return e50, e12, audio_embeds, raw_50.to(audio_embeds.dtype), raw_12.to(audio_embeds.dtype)

    def forward_mono(
        self,
        w0: torch.Tensor,
        prefix_ids: Optional[torch.Tensor] = None,
        prefix_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        B, N = w0.shape
        N_use = (N // 1280) * 1280
        T12 = N_use // 1280
        w0_use = w0[:, :N_use]
        e50, e12, audio_embeds, r50, r12 = self._encode_audio(w0_use)
        lm_dtype = audio_embeds.dtype
        bos_v = self.emb_bos.to(device=audio_embeds.device, dtype=lm_dtype).view(1, 1, -1)
        pad_v = self.emb_pad.to(device=audio_embeds.device, dtype=lm_dtype).view(1, 1, -1)

        L_pre = 0
        attn_mask_lm = None
        pos_ids_lm = None
        if prefix_ids is not None and prefix_ids.shape[1] > 0:
            L_pre = prefix_ids.shape[1]
            pre_emb = self.language_model.embed_tokens(prefix_ids).to(lm_dtype)
            if prefix_mask is not None:
                has_pre = (prefix_mask.sum(dim=1) > 0).view(B, 1, 1)
                tok0 = torch.where(has_pre, pad_v.expand(B, 1, -1), bos_v.expand(B, 1, -1))
                aud_m = torch.ones((B, T12), device=w0.device, dtype=prefix_mask.dtype)
                attn_mask_lm = torch.cat([prefix_mask, aud_m], dim=1)
                pos_ids_lm = (attn_mask_lm.cumsum(dim=1) - 1).clamp(min=0)
            else:
                tok0 = pad_v.expand(B, 1, -1)
            txt_embeds = torch.cat([tok0, pad_v.expand(B, max(0, T12 - 1), -1)], dim=1) if T12 > 1 else tok0
            inputs_embeds = torch.cat([pre_emb, audio_embeds + txt_embeds], dim=1)
        else:
            txt_embeds = torch.cat([bos_v.expand(B, 1, -1), pad_v.expand(B, max(0, T12 - 1), -1)], dim=1) if T12 > 1 else bos_v.expand(B, 1, -1)
            inputs_embeds = audio_embeds + txt_embeds

        self._set_stereo_mode(False)
        lm_kwargs: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "t_cond": self._get_t_cond(audio_embeds.device, lm_dtype),
            "output_hidden_states": True,
            "return_dict": True,
            "use_cache": False,
        }
        if attn_mask_lm is not None:
            lm_kwargs["attention_mask"] = attn_mask_lm
            lm_kwargs["position_ids"] = pos_ids_lm
        lm_out = self.language_model(**lm_kwargs)
        cue0, _, ex0, _ = compute_causal_dsp_50hz(w0_use, None)
        tapped = [lm_out.hidden_states[li][:, L_pre:, :] for li in self.lm_taps]
        return self.sem_branch(tapped, e12, e50, r12, r50, torch.cat([cue0, ex0], dim=-1))

    def forward_stereo(self, w0: torch.Tensor, w1: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.partner_in_fusion is None:
            raise RuntimeError("Stereo heads were unloaded because mono_only=True was passed to IssenEotPredictor.")
        B, N = w0.shape
        N_use = (N // 1280) * 1280
        T12 = N_use // 1280
        T50 = T12 * 4
        e50, e12, audio_embeds, r50, r12 = self._encode_audio(torch.cat([w0[:, :N_use], w1[:, :N_use]], dim=0))
        lm_dtype = audio_embeds.dtype
        ae0, ae1 = self.partner_in_fusion(audio_embeds[:B], audio_embeds[B:])
        ae_fused = torch.cat([ae0, ae1], dim=0)
        bos = self.emb_bos.to(device=audio_embeds.device, dtype=lm_dtype).view(1, 1, -1).expand(2 * B, 1, -1)
        pad = self.emb_pad.to(device=audio_embeds.device, dtype=lm_dtype).view(1, 1, -1).expand(2 * B, max(0, T12 - 1), -1)
        txt_embeds = torch.cat([bos, pad], dim=1) if T12 > 1 else bos

        self._set_stereo_mode(True)
        try:
            lm_out = self.language_model(
                inputs_embeds=ae_fused + txt_embeds,
                t_cond=self._get_t_cond(audio_embeds.device, lm_dtype),
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )
        finally:
            self._set_stereo_mode(False)

        wd = F.softmax(self.dec_mix_12.float(), dim=0)
        d12 = sum(wd[i] * lm_out.hidden_states[i].float() for i in range(self.n_dec_states)).to(lm_dtype)
        cue0, cue1, ex0, ex1 = compute_causal_dsp_50hz(w0[:, :N_use], w1[:, :N_use])
        assert cue1 is not None and ex1 is not None

        device = d12.device
        cos12, sin12 = _rope_cache(T12, self.self_blocks_12[0].attn.head_dim, device, lm_dtype, base=10000.0)
        mask12 = _causal_swa_mask(T12, T12, self.window_12, device)
        g_r12 = torch.tanh(self.raw_12_gate).to(lm_dtype)
        x12 = self.proj_dec_12(self.norm_dec_12(d12)) + self.proj_enc_12(self.norm_enc_12(e12)) + g_r12 * self.proj_raw_12(r12)
        for blk in self.self_blocks_12:
            x12 = blk(x12, cos12, sin12, mask12)
        h0_12, h1_12 = x12[:B], x12[B:]
        for blk in self.cross_blocks_12:
            h0_12, h1_12 = blk(h0_12, h1_12, cos12, sin12, mask12)

        z3 = torch.zeros((B, 3, h0_12.shape[-1]), device=device, dtype=lm_dtype)
        c0_50 = torch.cat([z3, self.norm_ctx_12(h0_12).repeat_interleave(4, dim=1)[:, : T50 - 3, :]], dim=1)
        c1_50 = torch.cat([z3, self.norm_ctx_12(h1_12).repeat_interleave(4, dim=1)[:, : T50 - 3, :]], dim=1)
        k_idx = torch.arange(T50, device=device)
        phase_id = torch.where(k_idx < 3, torch.full_like(k_idx, 4), (k_idx - 3) % 4)
        ph_emb = self.phase_emb_50(phase_id).to(lm_dtype).unsqueeze(0).expand(B, -1, -1)

        e0_n, e1_n = self.norm_enc_50(e50[:B]), self.norm_enc_50(e50[B:])
        cue0_f, cue1_f = self.proj_cue_50(cue0.to(lm_dtype)), self.proj_cue_50(cue1.to(lm_dtype))
        g_ex = torch.tanh(self.stereo_extra_gate).to(lm_dtype)
        u0 = self.fuse_in_50(torch.cat([self.proj_enc_self_50(e0_n), self.proj_enc_other_50(e1_n), self.proj_ctx_self_50(c0_50), self.proj_ctx_other_50(c1_50), cue0_f, ph_emb], dim=-1))
        u1 = self.fuse_in_50(torch.cat([self.proj_enc_self_50(e1_n), self.proj_enc_other_50(e0_n), self.proj_ctx_self_50(c1_50), self.proj_ctx_other_50(c0_50), cue1_f, ph_emb], dim=-1))
        u0 = u0 + g_ex * self.stereo_extra_proj(torch.cat([self.proj_raw_self_50(r50[:B]), self.proj_raw_other_50(r50[B:]), self.proj_dsp_ex_50(torch.cat([ex0.to(lm_dtype), ex1.to(lm_dtype)], dim=-1))], dim=-1))
        u1 = u1 + g_ex * self.stereo_extra_proj(torch.cat([self.proj_raw_self_50(r50[B:]), self.proj_raw_other_50(r50[:B]), self.proj_dsp_ex_50(torch.cat([ex1.to(lm_dtype), ex0.to(lm_dtype)], dim=-1))], dim=-1))
        cos50, sin50 = _rope_cache(T50, self.refine_blocks_50[0].self_attn.head_dim, device, lm_dtype, base=40000.0)
        mask50 = _causal_swa_mask(T50, T50, self.window_50, device)
        for blk in self.refine_blocks_50:
            u0, u1 = blk(u0, u1, cos50, sin50, mask50)
        return {
            "vap_xs_50": self.vap_xs_50(u0, u1),
            "vap_s_50": self.vap_s_50(u0, u1),
            "vap_l_50": self.vap_l_50(u0, u1),
            "vad_50": torch.cat([self.vad_head_50(u0), self.vad_head_50(u1)], dim=-1),
            "eot_dir_50": torch.cat([self.eot_dir_50(u0), self.eot_dir_50(u1)], dim=-1),
            "int_dir_50": torch.cat([self.int_dir_50(u0), self.int_dir_50(u1)], dim=-1),
        }


class StreamingTurnDetector:
    """True O(1) constant-time incremental KV-cache streaming detector (80 ms chunks, flat latency at any turn length)."""

    def __init__(self, predictor: "IssenEotPredictor") -> None:
        self._predictor = predictor
        self.model = predictor.model
        self.device = predictor.device
        self.dtype = predictor.dtype
        self.reset()

    @torch.inference_mode()
    def reset(self, assistant_prompt: str = "", history: Optional[list[dict[str, str]]] = None) -> None:
        from transformers.cache_utils import DynamicCache

        m = self.model
        self.step_12 = 0
        self.step_50 = 0
        self.has_prefix = False
        self.wav_tail_240 = torch.zeros((1, 240), device=self.device, dtype=torch.float32)

        w_dtype = m.raw_wave.convs[0].weight.dtype
        self._rw_conv_tails = [torch.zeros((1, ic, k - s), device=self.device, dtype=w_dtype) for ic, _, k, s in m.raw_wave.specs]
        self._rw_blk_tails = [torch.zeros((1, m.raw_wave.d_raw, blk.k - 1), device=self.device, dtype=w_dtype) for blk in m.raw_wave.blocks]

        self._n0_hist = torch.zeros((1, 0), device=self.device, dtype=torch.float32)
        self._zcr_hist = torch.zeros((1, 0), device=self.device, dtype=torch.float32)
        self._f0_hist = torch.zeros((1, 0), device=self.device, dtype=torch.float32)
        self._last_act_idx = torch.zeros((1,), device=self.device, dtype=torch.long)

        sb = m.sem_branch
        self._utt12_kv: list[Optional[tuple[torch.Tensor, torch.Tensor]]] = [None] * len(sb.utt_blocks_12)
        self._ref50_kv: list[Optional[tuple[torch.Tensor, torch.Tensor]]] = [None] * len(sb.ref_blocks_50)
        self._s12_prev = torch.zeros((1, 1, sb.utt_blocks_12[0].attn.o_proj.out_features), device=self.device, dtype=self.dtype)
        self._en_hist = torch.zeros((1, 0, sb.norm_e50.weight.shape[0]), device=self.device, dtype=self.dtype)
        self._rn_hist = torch.zeros((1, 0, sb.norm_r50.weight.shape[0]), device=self.device, dtype=self.dtype)

        self.enc_cache = DynamicCache(config=m.audio_tower.config)
        self.enc_pad_cache = None
        self.lm_cache = DynamicCache(config=m.language_model.config)
        self.lm_seq_len = 0

        prefix_str = format_agent_prefix(assistant_prompt, history)
        tids = self._predictor._encode_prefix(prefix_str)
        m._set_stereo_mode(False)
        if tids:
            self.has_prefix = True
            p_t = torch.tensor([tids], device=self.device, dtype=torch.long)
            pre_emb = m.language_model.embed_tokens(p_t).to(self.dtype)
            with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
                out = m.language_model(
                    inputs_embeds=pre_emb,
                    t_cond=m._get_t_cond(self.device, self.dtype),
                    cache=self.lm_cache,
                    use_cache=True,
                    return_dict=True,
                )
            self.lm_cache = out.cache if getattr(out, "cache", None) is not None else out.past_key_values
            self.lm_seq_len = len(tids)

    @staticmethod
    def _cma_tail4(hist: torch.Tensor, k: int) -> torch.Tensor:
        return F.avg_pool1d(F.pad(hist.unsqueeze(1), (k - 1, 0), mode="replicate"), kernel_size=k, stride=1).squeeze(1)[:, -4:]

    def _attn_step(
        self, attn: CausalSWARoPEAttention, x: torch.Tensor, kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]], pos_offset: int, base: float
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        cos, sin = _rope_cache(T, attn.head_dim, x.device, x.dtype, base=base, pos_offset=pos_offset)
        q = _apply_rope(attn.q_proj(x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope(attn.k_proj(x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2), cos, sin)
        v = attn.v_proj(x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
        if kv_cache is not None:
            keep_k = attn.window + T - 1
            k = torch.cat([kv_cache[0], k], dim=2)[:, :, -keep_k:, :]
            v = torch.cat([kv_cache[1], v], dim=2)[:, :, -keep_k:, :]
        if T == 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            T_k = k.shape[2]
            qi = torch.arange(T_k - T, T_k, device=x.device)[:, None]
            kj = torch.arange(T_k, device=x.device)[None, :]
            diff = qi - kj
            mask = ((diff >= 0) & (diff < attn.window))[None, None, :, :]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        return attn.o_proj(out.transpose(1, 2).contiguous().view(B, T, D)), (k[:, :, -attn.window :, :], v[:, :, -attn.window :, :])

    @torch.inference_mode()
    def push_chunk_80ms(self, chunk_1280: np.ndarray | torch.Tensor) -> dict[str, float]:
        """Process one new 80 ms (1,280 samples @ 16 kHz) audio chunk in O(1) time and return latest EOT details."""
        m = self.model
        if isinstance(chunk_1280, np.ndarray):
            arr = np.ascontiguousarray(chunk_1280, dtype=np.float32).reshape(-1)
            if arr.size < 1280:
                arr = np.pad(arr, (0, 1280 - arr.size), mode="constant")
            elif arr.size > 1280:
                raise ValueError(f"push_chunk_80ms expects <= 1280 samples (80 ms @ 16 kHz), got {arr.size}")
            chunk = torch.from_numpy(arr).to(self.device).view(1, 1280)
        else:
            t = chunk_1280.to(self.device, dtype=torch.float32).reshape(-1)
            if t.numel() < 1280:
                t = F.pad(t, (0, 1280 - t.numel()))
            elif t.numel() > 1280:
                raise ValueError(f"push_chunk_80ms expects <= 1280 samples (80 ms @ 16 kHz), got {t.numel()}")
            chunk = t.view(1, 1280)

        x_stft = torch.cat([self.wav_tail_240, chunk], dim=1)
        self.wav_tail_240 = chunk[:, -240:].clone()
        mf = m.mel_frontend
        stft = torch.stft(x_stft, n_fft=N_FFT, hop_length=HOP_MEL, win_length=N_FFT, window=mf.hann_window.float(), center=False, return_complex=True)
        mel_8 = (torch.clamp(torch.clamp(torch.matmul(mf.mel_filters_t.float(), stft.real.square() + stft.imag.square()), min=1e-10).log10(), min=GLOBAL_LOG_MEL_MAX - 8.0) + 4.0) * 0.25

        # Incremental 16-dim causal DSP
        frames = chunk.view(1, 4, 320)
        e_tot = frames.square().mean(dim=-1) + 1e-8
        n0_new = (torch.log10(e_tot) + 4.0) * 0.25
        self._n0_hist = torch.cat([self._n0_hist, n0_new], dim=1)[:, -160:]
        nh = self._n0_hist
        d0_1 = (nh - F.pad(nh[:, :-1], (1, 0), mode="replicate"))[:, -4:]
        m0_5 = n0_new - self._cma_tail4(nh, 5)
        m0_15 = n0_new - self._cma_tail4(nh, 15)
        m0_40 = n0_new - self._cma_tail4(nh, 40)
        n1, z0 = torch.full_like(n0_new, -1.0), torch.zeros_like(n0_new)
        cue9 = torch.stack([n0_new, n1, n0_new - n1, d0_1, z0, m0_5, z0, m0_15, m0_40], dim=-1)
        zcr_new = (frames[:, :, 1:] * frames[:, :, :-1] < 0).float().mean(dim=-1)
        self._zcr_hist = torch.cat([self._zcr_hist, zcr_new], dim=1)[:, -48:]
        zcr_diff = zcr_new - self._cma_tail4(self._zcr_hist, 40)
        e_hf = (frames[:, :, 1:] - frames[:, :, :-1]).square().mean(dim=-1) + 1e-8
        hf_ratio = (torch.log10(e_hf) - torch.log10(e_tot)).clamp(-2.0, 1.0)
        fc = frames - frames.mean(dim=-1, keepdim=True)
        e_ac0 = fc.square().sum(dim=-1, keepdim=True) + 1e-7
        spec = torch.fft.rfft(fc, n=640, dim=-1)
        ac = torch.fft.irfft(spec.real.square() + spec.imag.square(), n=640, dim=-1)
        max_r, best_off = (ac[:, :, 40:220] / e_ac0).max(dim=-1)
        voicing = max_r.clamp(0.0, 1.0)
        f0_new = torch.where((voicing > 0.30) & (e_tot > 1e-5), torch.log2((16000.0 / (best_off.float() + 40.0)) / 150.0).clamp(-1.5, 1.5), torch.zeros_like(voicing))
        self._f0_hist = torch.cat([self._f0_hist, f0_new], dim=1)[:, -24:]
        f0_slope = f0_new - self._cma_tail4(self._f0_hist, 15)
        peak_n = F.max_pool1d(F.pad(nh.unsqueeze(1), (149, 0), mode="replicate"), kernel_size=150, stride=1).squeeze(1)[:, -4:]
        is_act = (n0_new >= torch.clamp(peak_n - 0.35, min=-0.65)).long()
        idx = torch.arange(self.step_50 + 1, self.step_50 + 5, device=self.device, dtype=torch.long).view(1, 4)
        last_act = torch.cummax(torch.cat([self._last_act_idx.view(1, 1), is_act * idx], dim=1), dim=1).values[:, 1:]
        self._last_act_idx = last_act[:, -1].clone()
        sil_dur_log = torch.log1p(((idx - last_act).float() * 0.02).clamp(0.0, 5.0))
        dsp16_new = torch.cat([cue9, torch.stack([zcr_new, zcr_diff, hf_ratio, voicing, f0_new, f0_slope, sil_dur_log], dim=-1)], dim=-1)

        with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
            # Incremental raw-wave 50 Hz
            rw = m.raw_wave
            x_rw = chunk.view(1, 1, 1280).to(rw.convs[0].weight.dtype)
            for i, ((_, _, k, s), conv, norm) in enumerate(zip(rw.specs, rw.convs, rw.norms)):
                p = k - s
                xc = torch.cat([self._rw_conv_tails[i], x_rw], dim=2)
                self._rw_conv_tails[i] = xc[:, :, -p:].clone()
                x_rw = F.gelu(norm(conv(xc).transpose(1, 2))).transpose(1, 2)
            h_rw = x_rw.transpose(1, 2)
            for i, blk in enumerate(rw.blocks):
                p = blk.k - 1
                ht = torch.cat([self._rw_blk_tails[i], h_rw.transpose(1, 2)], dim=2)
                self._rw_blk_tails[i] = ht[:, :, -p:].clone()
                h_rw = h_rw + blk.scale.to(h_rw.dtype) * blk.pw2(F.gelu(blk.pw1(blk.norm(blk.dw(ht).transpose(1, 2)))))
            r50_new = rw.out_norm(h_rw).to(self.dtype)
            r12_new = r50_new.mean(dim=1, keepdim=True)

            # Incremental audio_tower (4 new 50 Hz frames)
            a_out = m.audio_tower(
                input_features=mel_8.to(self.dtype),
                cache=self.enc_cache,
                padding_cache=self.enc_pad_cache,
                use_cache=True,
                use_padding_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            self.enc_cache = a_out.cache
            self.enc_pad_cache = a_out.padding_cache
            enc_hs = a_out.hidden_states
            ae_new = m.multi_modal_projector(a_out.last_hidden_state.reshape(1, 1, -1))
            w50 = F.softmax(m.enc_mix_50.float(), dim=0)
            w12 = F.softmax(m.enc_mix_12.float(), dim=0)
            tap_delta = m.mid_enc_tap(enc_hs, 4, self.dtype)
            e50_new = sum(w50[i] * enc_hs[i].float() for i in range(m.n_enc_states)).to(self.dtype) + tap_delta
            e12_new = (sum(w12[i] * enc_hs[i].float() for i in range(m.n_enc_states)).to(self.dtype) + tap_delta).mean(dim=1, keepdim=True)

            # Incremental LM (1 new 12.5 Hz token)
            use_bos = (self.step_12 == 0) and (not self.has_prefix)
            txt_tok = (m.emb_bos if use_bos else m.emb_pad).to(device=self.device, dtype=self.dtype).view(1, 1, -1)
            cache_pos = torch.tensor([self.lm_seq_len], device=self.device, dtype=torch.long)
            m._set_stereo_mode(False)
            lm_out = m.language_model(
                inputs_embeds=ae_new + txt_tok,
                t_cond=m._get_t_cond(self.device, self.dtype),
                cache=self.lm_cache,
                cache_position=cache_pos,
                output_hidden_states=True,
                use_cache=True,
                return_dict=True,
            )
            self.lm_cache = lm_out.cache if getattr(lm_out, "cache", None) is not None else lm_out.past_key_values
            self.lm_seq_len += 1

            # Incremental Branch B
            sb = m.sem_branch
            tapped = [lm_out.hidden_states[li] for li in m.lm_taps]
            lm_cat = torch.cat([p(n(h.to(self.dtype))) for h, n, p in zip(tapped, sb.lm_norms, sb.lm_projs)], dim=-1)
            s12 = sb.fuse_12(torch.cat([lm_cat, sb.proj_e12(sb.norm_e12(e12_new)), sb.proj_r12(sb.norm_r12(r12_new))], dim=-1))
            for bi, blk in enumerate(sb.utt_blocks_12):
                ao, self._utt12_kv[bi] = self._attn_step(blk.attn, blk.n1(s12), self._utt12_kv[bi], self.step_12, 10000.0)
                s12 = s12 + ao
                s12 = s12 + blk.ffn(blk.n2(s12))
            s12_cur = sb.norm_s12_out(s12)
            s50 = torch.cat([torch.zeros((1, 3, s12_cur.shape[-1]), device=self.device, dtype=self.dtype), s12_cur], dim=1) if self.step_12 == 0 else torch.cat([self._s12_prev.expand(1, 3, -1), s12_cur], dim=1)
            self._s12_prev = s12_cur

            en_cur, rn_cur = sb.norm_e50(e50_new), sb.norm_r50(r50_new)
            keep_w = sb.w_body_50 + 4
            self._en_hist = torch.cat([self._en_hist, en_cur], dim=1)[:, -keep_w:, :]
            self._rn_hist = torch.cat([self._rn_hist, rn_cur], dim=1)[:, -keep_w:, :]
            e_body = _causal_window_mean_3d(self._en_hist, sb.w_body_50)[:, -4:, :]
            r_body = _causal_window_mean_3d(self._rn_hist, sb.w_body_50)[:, -4:, :]
            e_feat = torch.cat([sb.proj_e50_cur(en_cur), sb.proj_e50_diff(en_cur - e_body)], dim=-1)
            r_feat = torch.cat([sb.proj_r50_cur(rn_cur), sb.proj_r50_diff(rn_cur - r_body)], dim=-1)
            d_feat = sb.proj_dsp(dsp16_new.to(self.dtype))
            k_idx = torch.arange(self.step_50, self.step_50 + 4, device=self.device)
            phase_id = torch.where(k_idx < 3, torch.full_like(k_idx, 4), (k_idx - 3) % 4)
            ph_emb = sb.phase_emb(phase_id).to(self.dtype).unsqueeze(0)
            u = sb.fuse_50(torch.cat([s50, e_feat, r_feat, d_feat, ph_emb], dim=-1))
            for bi, blk in enumerate(sb.ref_blocks_50):
                ao, self._ref50_kv[bi] = self._attn_step(blk.attn, blk.n1(u), self._ref50_kv[bi], self.step_50, 40000.0)
                u = u + ao
                u = u + blk.ffn(blk.n2(u))
            z = float(sb.sem_eot_head(u)[0, -1, 0].float().item())
            vp = torch.sigmoid(sb.resump_4h_head(u)[0, -1].float()).cpu().tolist()
            ons = float(torch.expm1(sb.onset_log_head(u)[0, -1, 0].float()).clamp(min=0.0).item())

        self.step_12 += 1
        self.step_50 += 4
        p_eot = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))))
        return {
            "p_eot": p_eot,
            "logit": z,
            "p_resume_200ms": float(vp[0]),
            "p_resume_500ms": float(vp[1]),
            "p_resume_1000ms": float(vp[2]),
            "p_resume_2000ms": float(vp[3]),
            "expected_onset_s": ons,
        }


class IssenEotPredictor:
    """ISSEN-EOT v1.2 Predictor  -  100% backwards-compatible with v1.0/v1.1 + full-duplex stereo & O(1) streaming."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        device: str = "cuda:0",
        compile_layers: bool = False,
        cache_dir: Optional[str] = None,
        dtype: str = "auto",
        mono_only: bool = False,
    ) -> None:
        from huggingface_hub import hf_hub_download, snapshot_download
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer
        from transformers import VoxtralRealtimeForConditionalGeneration

        ckpt_path = Path(checkpoint_dir)
        if not ckpt_path.exists():
            ckpt_path = Path(snapshot_download(str(checkpoint_dir), cache_dir=cache_dir))

        meta = json.loads((ckpt_path / "meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.model_id = str(meta.get("model_id", DEFAULT_BASE_MODEL_ID))
        self.device = torch.device(device)
        self.dtype = self._resolve_dtype(dtype)

        base_vox = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            self.model_id, cache_dir=cache_dir, torch_dtype=self.dtype, attn_implementation="sdpa",
        )
        tekken_path = hf_hub_download(self.model_id, "tekken.json", cache_dir=cache_dir)
        self.tokenizer = Tekkenizer.from_file(tekken_path)

        win_sec = int(meta.get("win_sec", 40))
        self.model = IssenVoxtralV12Model(
            base_vox,
            lora_r=int(meta.get("lora_r", 32)),
            enc_lora_r=int(meta.get("enc_lora_r", 16)),
            delay_frames=int(meta.get("delay_frames", 1)),
            window_12=win_sec * 12 + win_sec // 2,
            window_50=800,
            d_raw=int(meta.get("d_raw", 192)),
        )
        del base_vox

        sd = self._load_adapter_weights(ckpt_path, meta)
        self.model.load_state_dict(sd, strict=False)
        self.model.merge_all_lora_()
        if mono_only:
            self.model.unwrap_stereo_for_mono_serving_()
        self.model = self.model.to(device=self.device, dtype=self.dtype).eval()
        # Keep STFT mel buffers in FP32 for exact numerical parity
        self.model.mel_frontend.mel_filters_t = self.model.mel_frontend.mel_filters_t.float()
        self.model.mel_frontend.hann_window = self.model.mel_frontend.hann_window.float()

        if compile_layers and self.device.type == "cuda":
            if hasattr(torch, "compiler") and not hasattr(torch.compiler, "is_exporting"):
                torch.compiler.is_exporting = lambda: False  # PyTorch 2.6 compat for transformers>=5.27
            self.model.audio_tower = torch.compile(self.model.audio_tower, mode="default", dynamic=True)
            self.model.language_model = torch.compile(self.model.language_model, mode="default", dynamic=True)

    def _resolve_dtype(self, pref: str) -> torch.dtype:
        p = pref.strip().lower()
        if p in ("bf16", "bfloat16"):
            return torch.bfloat16
        if p in ("fp16", "float16"):
            return torch.float16
        if p in ("fp32", "float32"):
            return torch.float32
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32

    @staticmethod
    def _load_adapter_weights(ckpt_path: Path, meta: dict[str, Any]) -> dict[str, torch.Tensor]:
        wf = meta.get("weights_file")
        if wf and (ckpt_path / wf).exists():
            p = ckpt_path / wf
        elif (ckpt_path / "issen_eot_v1.2_weights.safetensors").exists():
            p = ckpt_path / "issen_eot_v1.2_weights.safetensors"
        else:
            p = ckpt_path / "issen_eot_v1.2_weights.pt"
        if p.suffix == ".safetensors":
            from safetensors.torch import load_file

            return load_file(str(p), device="cpu")
        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        return raw["state_dict_trainable"] if isinstance(raw, dict) and "state_dict_trainable" in raw else raw

    def _encode_prefix(self, txt: str) -> list[int]:
        if not txt:
            return []
        return [BOS_TOKEN_ID] + self.tokenizer.encode(txt, bos=False, eos=False)[-127:]

    def create_stream(self, assistant_prompt: str = "", history: Optional[list[dict[str, str]]] = None) -> StreamingTurnDetector:
        """Create an O(1) incremental KV-cache streaming detector for a live voice turn."""
        det = StreamingTurnDetector(self)
        if assistant_prompt or history:
            det.reset(assistant_prompt=assistant_prompt, history=history)
        return det

    @torch.inference_mode()
    def _forward_batch_heads(
        self,
        wavs: list[np.ndarray],
        srs: list[int],
        assistant_prompts: list[str],
        histories: list[list[dict[str, str]]],
        turn_durs_s: list[Optional[float]],
        silences_s: list[Optional[float]],
        meta_tags: list[str],
        partial_transcripts: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        del turn_durs_s, silences_s, meta_tags, partial_transcripts
        norm_wavs: list[np.ndarray] = []
        ends: list[int] = []
        ptoks: list[list[int]] = []
        max_n = 2560
        for w, sr, ap, hist in zip(wavs, srs, assistant_prompts, histories):
            arr = np.asarray(w, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            if sr != TARGET_SR:
                arr = _resample_audio(arr, sr, TARGET_SR)
            if len(arr) > MAX_AUDIO_SAMPLES:
                arr = arr[-MAX_AUDIO_SAMPLES:]
            if len(arr) < 2560:
                arr = np.pad(arr, (2560 - len(arr), 0), mode="constant")
            rem = (1280 - (len(arr) % 1280)) % 1280
            if rem > 0:
                arr = np.pad(arr, (rem, 0), mode="constant")
            norm_wavs.append(arr)
            max_n = max(max_n, len(arr))
            ends.append((len(arr) // 320) - 1)
            ptoks.append(self._encode_prefix(format_agent_prefix(ap, hist)))

        bs = len(norm_wavs)
        max_n = ((max_n + 1279) // 1280) * 1280
        w0_b = np.zeros((bs, max_n), dtype=np.float32)
        for i, arr in enumerate(norm_wavs):
            w0_b[i, : len(arr)] = arr

        max_p = max((len(t) for t in ptoks), default=0)
        if max_p > 0:
            pids = np.full((bs, max_p), STREAMING_PAD_ID, dtype=np.int64)
            pmask = np.zeros((bs, max_p), dtype=np.int64)
            for i, tids in enumerate(ptoks):
                if tids:
                    pids[i, max_p - len(tids) :] = tids
                    pmask[i, max_p - len(tids) :] = 1
            pt_t = torch.from_numpy(pids).to(self.device)
            pm_t = torch.from_numpy(pmask).to(self.device)
        else:
            pt_t, pm_t = None, None

        w0_t = torch.from_numpy(w0_b).to(self.device)
        with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
            out = self.model.forward_mono(w0_t, prefix_ids=pt_t, prefix_mask=pm_t)

        se = out["sem_eot_50"].float().cpu().numpy()
        r4 = torch.sigmoid(out["resump_4h_50"].float()).cpu().numpy()
        ol = torch.expm1(out["onset_log_50"].float()).clamp(min=0.0).cpu().numpy()

        eot_logits = np.empty((bs,), dtype=np.float64)
        vap_probs = np.empty((bs, 4), dtype=np.float64)
        onset_s = np.empty((bs,), dtype=np.float64)
        for i, kf in enumerate(ends):
            idx_f = min(se.shape[1] - 1, kf)
            eot_logits[i] = float(se[i, idx_f, 0])
            vap_probs[i] = r4[i, idx_f]
            onset_s[i] = float(ol[i, idx_f, 0])
        return eot_logits, vap_probs, onset_s

    @torch.inference_mode()
    def predict_batch_logits(
        self,
        wavs: list[np.ndarray],
        srs: list[int],
        assistant_prompts: list[str],
        histories: list[list[dict[str, str]]],
        turn_durs_s: list[Optional[float]],
        silences_s: list[Optional[float]],
        meta_tags: list[str],
        partial_transcripts: list[str],
    ) -> np.ndarray:
        logits, _, _ = self._forward_batch_heads(
            wavs, srs, assistant_prompts, histories, turn_durs_s, silences_s, meta_tags, partial_transcripts
        )
        return logits

    @torch.inference_mode()
    def predict_batch_details(
        self,
        wavs: list[np.ndarray],
        srs: list[int],
        assistant_prompts: list[str],
        histories: list[list[dict[str, str]]],
        turn_durs_s: list[Optional[float]],
        silences_s: list[Optional[float]],
        meta_tags: list[str],
        partial_transcripts: list[str],
    ) -> list[dict[str, float]]:
        eot_logits, vap_probs, onset_s = self._forward_batch_heads(
            wavs, srs, assistant_prompts, histories, turn_durs_s, silences_s, meta_tags, partial_transcripts
        )
        out: list[dict[str, float]] = []
        for z, vp, ons in zip(eot_logits, vap_probs, onset_s):
            p_eot = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(z))))))
            out.append({
                "p_eot": p_eot,
                "logit": float(z),
                "p_resume_200ms": float(vp[0]),
                "p_resume_500ms": float(vp[1]),
                "p_resume_1000ms": float(vp[2]),
                "p_resume_2000ms": float(vp[3]),
                "expected_onset_s": float(ons),
            })
        return out

    @torch.inference_mode()
    def predict_details(
        self,
        wav: np.ndarray,
        sr: int = TARGET_SR,
        assistant_prompt: str = "",
        history: Optional[list[dict[str, str]]] = None,
        turn_dur_s: Optional[float] = None,
        silence_s: Optional[float] = 0.3,
        meta_tag: str = "",
        partial_transcript: str = "",
    ) -> dict[str, float]:
        dur = turn_dur_s if turn_dur_s is not None else round(len(wav) / float(max(1, sr)), 1)
        return self.predict_batch_details(
            [wav], [sr], [assistant_prompt], [history or []], [dur], [silence_s], [meta_tag], [partial_transcript]
        )[0]

    @torch.inference_mode()
    def predict(
        self,
        wav: np.ndarray,
        sr: int = TARGET_SR,
        assistant_prompt: str = "",
        history: Optional[list[dict[str, str]]] = None,
        turn_dur_s: Optional[float] = None,
        silence_s: Optional[float] = 0.3,
        meta_tag: str = "",
        partial_transcript: str = "",
    ) -> float:
        dur = turn_dur_s if turn_dur_s is not None else round(len(wav) / float(max(1, sr)), 1)
        z = self.predict_batch_logits(
            [wav], [sr], [assistant_prompt], [history or []], [dur], [silence_s], [meta_tag], [partial_transcript]
        )[0]
        return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(z))))))

    @torch.inference_mode()
    def predict_stereo(
        self,
        wav_ch0: np.ndarray,
        wav_ch1: np.ndarray,
        sr: int = TARGET_SR,
        win_s: float = 40.0,
        stride_s: float = 10.0,
    ) -> dict[str, np.ndarray]:
        """Strictly causal 50 Hz two-channel full-duplex EOT, Interruption, and VAD prediction.

        Returns a dict of float32 arrays shaped `[T50, 2]` (channel 0 and channel 1):
          - `eot_prob`: probability that speaker c has finished their turn (6.0 s VAP pfut_other)
          - `int_prob`: probability that speaker c will take the floor / interrupt (int_dir + 2.4 s VAP blend)
          - `int_dir_prob`: direct interruption head probability
          - `vad_prob`: 50 Hz voice activity probability per channel
        """
        a0 = np.asarray(wav_ch0, dtype=np.float32)
        a1 = np.asarray(wav_ch1, dtype=np.float32)
        if a0.ndim > 1:
            a0 = a0[:, 0]
        if a1.ndim > 1:
            a1 = a1[:, 0]
        if sr != TARGET_SR:
            a0 = _resample_audio(a0, sr, TARGET_SR)
            a1 = _resample_audio(a1, sr, TARGET_SR)
        n_raw = min(len(a0), len(a1))
        a0, a1 = a0[:n_raw], a1[:n_raw]
        n_pad = ((max(2560, n_raw) + 1279) // 1280) * 1280
        if n_pad > n_raw:
            a0 = np.pad(a0, (0, n_pad - n_raw))
            a1 = np.pad(a1, (0, n_pad - n_raw))

        T50_tot = n_pad // 320
        win_n = int(round(win_s * TARGET_SR)) // 1280 * 1280
        stride_n = int(round(stride_s * TARGET_SR)) // 1280 * 1280
        eot_out = np.zeros((T50_tot, 2), dtype=np.float32)
        int_dir_out = np.zeros((T50_tot, 2), dtype=np.float32)
        int_mix_out = np.zeros((T50_tot, 2), dtype=np.float32)
        vad_out = np.zeros((T50_tot, 2), dtype=np.float32)

        starts = [0] if n_pad <= win_n else list(range(0, n_pad - win_n + 1, stride_n))
        if starts[-1] + win_n < n_pad:
            starts.append(n_pad - win_n)

        written_f = 0
        for st in starts:
            ed = min(n_pad, st + win_n)
            w0_t = torch.from_numpy(np.ascontiguousarray(a0[st:ed])).unsqueeze(0).to(self.device)
            w1_t = torch.from_numpy(np.ascontiguousarray(a1[st:ed])).unsqueeze(0).to(self.device)
            with torch.amp.autocast(self.device.type, dtype=self.dtype, enabled=(self.device.type == "cuda")):
                o = self.model.forward_stereo(w0_t, w1_t)
            pfut_xs, _, _ = _vap_logits_to_probs(o["vap_xs_50"][0].float().cpu().numpy())
            _, _, pbins_24 = _vap_logits_to_probs(o["vap_s_50"][0].float().cpu().numpy())
            id_p = torch.sigmoid(o["int_dir_50"][0].float()).cpu().numpy()
            vd_p = torch.sigmoid(o["vad_50"][0].float()).cpu().numpy()
            # EOT for speaker 0 is other-speaker (ch1) future takeover prob pfut_xs[:, 1], and vice versa
            eot_chunk = np.stack([pfut_xs[:, 1], pfut_xs[:, 0]], axis=-1)
            int_mix_chunk = _sigmoid_np(0.70 * _logit_np(id_p) + 0.30 * _logit_np(pbins_24))

            f0 = st // 320
            f1 = ed // 320
            take_from = max(0, written_f - f0)
            eot_out[f0 + take_from : f1] = eot_chunk[take_from:]
            int_dir_out[f0 + take_from : f1] = id_p[take_from:]
            int_mix_out[f0 + take_from : f1] = int_mix_chunk[take_from:]
            vad_out[f0 + take_from : f1] = vd_p[take_from:]
            written_f = f1

        t_keep = max(1, n_raw // 320)
        return {
            "eot_prob": eot_out[:t_keep],
            "int_prob": int_mix_out[:t_keep],
            "int_dir_prob": int_dir_out[:t_keep],
            "vad_prob": vad_out[:t_keep],
            "fps": np.array(50.0, dtype=np.float32),
        }


# Backwards-compatible alias
IssenTurnPredictor = IssenEotPredictor
