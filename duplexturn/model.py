"""DuplexTurn: Single-file Apache-2.0 14-language Turn-Taking Model (`duplexturn-gpu-v2.1`, `push5-onefile-v1`, `push4-onefile-v1`).

Loads ONE self-contained `model.safetensors` (`DuplexTurn-Large` 1.7B or `DuplexTurn-Small` 0.6B):
  1. Semantic EoU (3-class):        COMPLETE / INCOMPLETE_HOLD / FILLER_HESITATION (8 s / 4 kHz Stage-1 Qwen3-ASR)
  2. Barge-In / Backchannel (3-cl): NO_USER / BACKCHANNEL / TRUE_INTERRUPT
  3. VAP Future Activity (256-cl):  Joint 2^8 states over 4 bins (0-200, 200-600, 600-1200, 1200-2000ms) x 2 speakers
  4. TwoStageTrigger (rule-based):  PREFILL / COMMIT / CANCEL_PREFILL / BARGE_IN / BACKCHANNEL

In `duplexturn-gpu-v2.1` (DuplexTurn-Large v2.1 & DuplexTurn-Small v2.1), the Stage-1 Qwen3-ASR backbone
and `eou_head` are byte-identical to v1.0 (max |Delta p_eou| == 0.0), while the Stage-2 duplex adapter uses
a 480 ms causal Action-Conditioned Echo-JEPA adapter (`EchoJEPADuplexAdapterLarge`, ~9.9M params) fused with
the frozen Qwen3-ASR `audio_tower` over unpadded full-band growing windows `min(t, 6 s)`.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import (
    BARGEIN_CLASSES,
    EOU_CLASSES,
    FUTURE_BINS,
    SR,
    VAP_BIT_TABLE,
    VAP_HOLD_200_MASK,
    VAP_OVERLAP_200_MASK,
    VAP_SHIFT_200_MASK,
    WIN,
    WINDOW_S,
    TurnPrediction,
    TwoStageTrigger,
    decode_vap,
    norm_line,
)
from .nano import WHISPER_HOP, WHISPER_N_FFT, _WHISPER_FB, _WHISPER_HANN

MIN_CLIP = 1600
QUESTION = "Has the speaker finished their turn?"
TWO_CHANNELS = "Audio 1 is the speaker. Audio 2 is the other person."
HEADS = {"eou": slice(0, 3), "bargein": slice(3, 6), "vap": slice(6, 262)}
N_OUT = 262
FORMAT_V21 = "duplexturn-gpu-v2.1"
FORMAT_V2 = "push5-onefile-v1"
FORMAT_V1 = "push4-onefile-v1"
SUPPORTED_FORMATS = (FORMAT_V21, FORMAT_V2, FORMAT_V1)
_SOS: dict[int, np.ndarray] = {}


def lowpass(x: np.ndarray, hz: int) -> np.ndarray:
    if not hz:
        return x.astype(np.float32)
    from scipy.signal import butter, sosfilt
    if hz not in _SOS:
        _SOS[hz] = butter(8, hz / (SR / 2), "low", output="sos")
    return sosfilt(_SOS[hz], x).astype(np.float32)


def pad8(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)[-WIN:]
    return np.pad(x, (WIN - len(x), 0)) if len(x) < WIN else x


def system_prompt(context: str, two: bool) -> str:
    lines = [f'The other person just said: "{context}"'] if context else []
    return "\n".join(lines + ([TWO_CHANNELS] if two else []) + [QUESTION])


def chat_text(system: str, n_audio: list[int]) -> str:
    audio = "".join("<|audio_start|>" + "<|audio_pad|>" * n + "<|audio_end|>" for n in n_audio)
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{audio}<|im_end|>\n<|im_start|>assistant\n"


def batch_causal_peak_mel_torch(
    clips: list[np.ndarray], win_s: float = 6.0, device: str | torch.device = "cuda"
) -> torch.Tensor:
    """Bit-exact PyTorch 6.0 s sliding causal peak-normalized 100 Hz log-mel matching Echo-JEPA training."""
    n_samples = int(round(win_s * SR))
    n_frames = n_samples // WHISPER_HOP
    pad_left = WHISPER_N_FFT - WHISPER_HOP
    arr = np.zeros((len(clips), n_samples + pad_left), dtype=np.float32)
    for i, c in enumerate(clips):
        if c is None:
            continue
        x = np.asarray(c, dtype=np.float32).reshape(-1)
        if len(x) >= n_samples:
            arr[i, pad_left:] = x[-n_samples:]
        elif len(x) > 0:
            arr[i, pad_left + n_samples - len(x) :] = x
    t = torch.from_numpy(arr).to(device)
    frames = t.unfold(1, WHISPER_N_FFT, WHISPER_HOP)[:, :n_frames, :]
    win = torch.from_numpy(_WHISPER_HANN).to(device)
    spec = torch.fft.rfft(frames * win, dim=-1)
    mag2 = spec.real ** 2 + spec.imag ** 2
    fb = torch.from_numpy(_WHISPER_FB).to(device)
    mel = torch.matmul(mag2, fb.T).transpose(1, 2)
    log_spec = torch.clamp(mel, min=1e-10).log10()
    fmax = log_spec.amax(dim=1, keepdim=True)
    mx = F.max_pool1d(F.pad(fmax, (599, 0), value=-10.0), kernel_size=600, stride=1)
    mx = torch.clamp(mx, min=-2.0)
    return (torch.maximum(log_spec, mx - 8.0) + 4.0) * 0.25


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class CausalWhisperBlock(nn.Module):
    """Pre-LN causal RoPE Transformer block used by `EchoJEPADuplexAdapterLarge`."""

    def __init__(self, d: int = 384, heads: int = 6, ffn: int = 1536):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.self_attn_layer_norm = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=True)
        self.final_layer_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ffn, bias=True)
        self.fc2 = nn.Linear(ffn, d, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.self_attn_layer_norm(x)
        q = _apply_rope(self.q_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2), cos, sin)
        v = self.v_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None))
        x = x + self.out_proj(attn.transpose(1, 2).reshape(B, T, D))
        h2 = self.final_layer_norm(x)
        return x + self.fc2(F.gelu(self.fc1(h2)))


class EchoJEPADuplexAdapterLarge(nn.Module):
    """Stage-2 v2.1 480 ms Action-Conditioned Echo-JEPA duplex adapter fused with frozen Qwen3-ASR `audio_tower`."""

    def __init__(self, d_audio_tower: int = 1024, d: int = 384, heads: int = 6, layers: int = 3, win_25hz: int = 80):
        super().__init__()
        self.d_audio_tower = d_audio_tower
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.layers = layers
        self.win_25hz = win_25hz

        self.agent_conv1 = nn.Conv1d(80, d, kernel_size=3, stride=2)
        self.agent_conv2 = nn.Conv1d(d, d, kernel_size=3, stride=2)
        self.mic_conv1 = nn.Conv1d(80, d, kernel_size=3, stride=2)
        self.mic_conv2 = nn.Conv1d(d, d, kernel_size=3, stride=2)

        self.echo_c1 = nn.Conv1d(d, d, kernel_size=5, dilation=1)
        self.echo_c2 = nn.Conv1d(d, d, kernel_size=5, dilation=2)
        self.echo_c3 = nn.Conv1d(d, d, kernel_size=1)

        self.fuse = nn.Linear(4 * d, d)
        self.blocks = nn.ModuleList([CausalWhisperBlock(d, heads, 4 * d) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

        self.causal_bargein_head = nn.Linear(d, 3)
        self.causal_vap_head = nn.Linear(d, 256)

        self.at_pool_attn = nn.Sequential(nn.Linear(d_audio_tower, 256), nn.Tanh(), nn.Linear(256, 1))
        self.at_proj = nn.Sequential(nn.LayerNorm(d_audio_tower), nn.Linear(d_audio_tower, d), nn.GELU())
        self.refine = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.refine_gate = nn.Parameter(torch.tensor(0.2))
        self.bargein_head = nn.Linear(d, 3)
        self.vap_head = nn.Linear(d, 256)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward_causal_seq(self, u_mel: torch.Tensor, a_mel: torch.Tensor):
        a1 = F.gelu(self.agent_conv1(F.pad(a_mel, (1, 0))))
        a_t = F.gelu(self.agent_conv2(F.pad(a1, (1, 0))))
        u1 = F.gelu(self.mic_conv1(F.pad(u_mel, (1, 0))))
        u_t = F.gelu(self.mic_conv2(F.pad(u1, (1, 0))))

        e1 = F.gelu(self.echo_c1(F.pad(a_t, (4, 0))))
        e2 = F.gelu(self.echo_c2(F.pad(e1, (8, 0))))
        z_hat = self.echo_c3(e2)
        r_t = u_t - z_hat

        u_seq = u_t.transpose(1, 2)
        a_seq = a_t.transpose(1, 2)
        r_seq = r_t.transpose(1, 2)
        x = self.fuse(torch.cat([u_seq, a_seq, r_seq, r_seq.abs()], dim=-1))

        T = x.shape[1]
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        ang = torch.outer(pos, self.inv_freq)[None, None, :, :]
        cos, sin = ang.cos(), ang.sin()
        mask = None
        if T > self.win_25hz:
            idx = torch.arange(T, device=x.device)
            diff = idx[:, None] - idx[None, :]
            allow = (diff >= 0) & (diff <= self.win_25hz)
            mask = torch.zeros((1, 1, T, T), device=x.device, dtype=x.dtype)
            mask.masked_fill_(~allow[None, None], float("-inf"))
        for blk in self.blocks:
            x = blk(x, cos, sin, attn_mask=mask)
        h = self.norm(x)
        return h, self.causal_bargein_head(h), self.causal_vap_head(h)

    def pool_audio_tower(self, at_seq: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.at_pool_attn(at_seq), dim=1)
        pooled = (w * at_seq).sum(dim=1)
        return self.at_proj(pooled)

    def forward_end(self, u_mel: torch.Tensor, a_mel: torch.Tensor, at_seq: torch.Tensor | None = None):
        h, bi_seq, vap_seq = self.forward_causal_seq(u_mel, a_mel)
        h_last = h[:, -1, :]
        if at_seq is not None:
            h_at = self.pool_audio_tower(at_seq)
            h_fused = h_last + torch.tanh(self.refine_gate) * self.refine(torch.cat([h_last, h_at], dim=-1))
            return self.bargein_head(h_fused), self.vap_head(h_fused)
        return bi_seq[:, -1, :], vap_seq[:, -1, :]


class DuplexAdapter(nn.Module):
    """Legacy Push-5 2-layer learned-query cross-attention adapter over frozen Qwen3-ASR hidden states."""

    def __init__(self, d_in: int, d_mid: int = 512, n_queries: int = 4, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_in = d_in
        self.d_mid = d_mid
        self.n_queries = n_queries
        self.in_proj = nn.Linear(d_in, d_mid)
        self.in_norm = nn.LayerNorm(d_mid)
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_mid) * 0.02)

        self.q_norm1 = nn.LayerNorm(d_mid)
        self.attn1 = nn.MultiheadAttention(d_mid, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm1 = nn.LayerNorm(d_mid)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_mid, d_mid * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_mid * 2, d_mid)
        )

        self.q_norm2 = nn.LayerNorm(d_mid)
        self.attn2 = nn.MultiheadAttention(d_mid, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm2 = nn.LayerNorm(d_mid)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_mid, d_mid * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_mid * 2, d_mid)
        )

        fuse_dim = d_in + n_queries * d_mid
        self.fuse = nn.Sequential(
            nn.LayerNorm(fuse_dim),
            nn.Linear(fuse_dim, d_mid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bargein_head = nn.Linear(d_mid, 3)
        self.vap_head = nn.Linear(d_mid, 256)

    def forward(self, hidden_seq: torch.Tensor, attn_mask: torch.Tensor, h_last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = hidden_seq.shape[0]
        kv = self.in_norm(self.in_proj(hidden_seq.float()))
        kpm = ~attn_mask.bool()
        q = self.queries.expand(bsz, -1, -1)

        a1, _ = self.attn1(self.q_norm1(q), kv, kv, key_padding_mask=kpm, need_weights=False)
        q = q + a1
        q = q + self.ffn1(self.ffn_norm1(q))

        a2, _ = self.attn2(self.q_norm2(q), kv, kv, key_padding_mask=kpm, need_weights=False)
        q = q + a2
        q = q + self.ffn2(self.ffn_norm2(q))

        fused = self.fuse(torch.cat([h_last.float(), q.reshape(bsz, -1)], dim=-1))
        return self.bargein_head(fused), self.vap_head(fused)


class DuplexTurnModel(nn.Module):
    def __init__(self, cfg: dict, asr, processor, fmt: str = FORMAT_V21):
        super().__init__()
        self.cfg = cfg
        self.fmt = fmt
        self.asr = asr
        self.processor = processor
        self.tok = processor.tokenizer
        self.tok.padding_side = "left"
        self.win_s = WINDOW_S
        self.duplex_win_s = 6.0
        self.tick_ms = 80.0
        self.prefer_unpadded_duplex = fmt == FORMAT_V21

        hidden = asr.model.language_model.config.hidden_size
        if fmt == FORMAT_V21:
            d_at = int(asr.config.audio_config.d_model)
            self.eou_head = nn.Linear(hidden, 3)
            self.echo_jepa_adapter = EchoJEPADuplexAdapterLarge(d_audio_tower=d_at, d=384, heads=6, layers=3, win_25hz=80)
            self.duplex_adapter = None
            self.heads = None
        elif fmt == FORMAT_V2:
            self.eou_head = nn.Linear(hidden, 3)
            self.duplex_adapter = DuplexAdapter(hidden, d_mid=512, n_queries=4, n_heads=8, dropout=0.1)
            self.echo_jepa_adapter = None
            self.heads = None
        else:
            self.heads = nn.Linear(hidden, N_OUT)
            self.eou_head = None
            self.duplex_adapter = None
            self.echo_jepa_adapter = None
        self._ntok: dict[int, int] = {}

    def _device(self) -> torch.device:
        return self.eou_head.weight.device if self.eou_head is not None else self.heads.weight.device

    def _n_audio_tokens(self, n_samples: int) -> int:
        if n_samples not in self._ntok:
            fe = self.processor.feature_extractor(
                [np.zeros(n_samples, np.float32)], sampling_rate=SR, return_attention_mask=True,
                padding=True, truncation=False, return_tensors="pt"
            )
            self._ntok[n_samples] = int(self.processor._get_audio_token_length(fe["attention_mask"].sum(-1))[0])
        return self._ntok[n_samples]

    def inputs(self, selfs: list[np.ndarray], others: list | None = None, contexts: list[str] | None = None) -> dict:
        b = len(selfs)
        others = others or [None] * b
        contexts = contexts or [""] * b
        hz = self.cfg.get("lowpass_hz", 4000)
        flat, texts = [], []
        n = self._n_audio_tokens(WIN)
        for s, o, c in zip(selfs, others, contexts):
            flat.append(lowpass(pad8(s), hz))
            if o is not None:
                flat.append(lowpass(pad8(o), hz))
            ctx40 = " ".join(norm_line(c).split()[-40:])
            texts.append(chat_text(system_prompt(ctx40, o is not None), [n] * (1 + (o is not None))))
        fe = self.processor.feature_extractor(
            flat, sampling_rate=SR, return_attention_mask=True, padding=True, truncation=False, return_tensors="pt"
        )
        tk = self.tok(texts, return_tensors="pt", padding=True, padding_side="left")
        mask = tk["attention_mask"]
        feat_dtype = torch.bfloat16 if self._device().type == "cuda" else torch.float32
        return {
            "input_ids": tk["input_ids"],
            "attention_mask": mask,
            "position_ids": (mask.long().cumsum(1) - 1).clamp(min=0),
            "input_features": fe["input_features"].to(feat_dtype),
            "input_features_mask": fe["attention_mask"],
        }

    @torch.no_grad()
    def _extract_audio_tower(self, wavs: list[np.ndarray]) -> torch.Tensor:
        dev = self._device()
        feat_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        fe = self.processor.feature_extractor(
            wavs, sampling_rate=SR, return_attention_mask=True, padding=True, truncation=False, return_tensors="pt"
        )
        x = fe["input_features"].to(dev, dtype=feat_dtype)
        am = fe["attention_mask"].to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h = self.asr.model.audio_tower(input_features=x, input_features_mask=am).last_hidden_state
        return h.view(len(wavs), -1, h.shape[-1])

    @torch.no_grad()
    def forward_duplex_v21(self, selfs: list[np.ndarray], others: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full-band Echo-JEPA + frozen audio_tower duplex pass over equal-length (or cropped) windows."""
        assert self.echo_jepa_adapter is not None, "Echo-JEPA adapter is only available on duplexturn-gpu-v2.1 models."
        dev = self._device()
        max_n = int(round(self.duplex_win_s * SR))
        lens = [max(1280, min(len(u), len(a), max_n)) for u, a in zip(selfs, others)]
        target_n = max(lens)
        dur_s = target_n / float(SR)
        ub = [np.pad(np.asarray(u, np.float32)[-target_n:], (max(0, target_n - len(u)), 0)) for u in selfs]
        ab = [np.pad(np.asarray(a, np.float32)[-target_n:], (max(0, target_n - len(a)), 0)) for a in others]
        um = batch_causal_peak_mel_torch(ub, win_s=dur_s, device=dev)
        am = batch_causal_peak_mel_torch(ab, win_s=dur_s, device=dev)
        at_seq = self._extract_audio_tower(ub)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            bi_lg, vap_lg = self.echo_jepa_adapter.forward_end(um, am, at_seq=at_seq)
        return bi_lg.float(), vap_lg.float()

    @torch.no_grad()
    def predict_duplex(self, user_audio: np.ndarray, agent_audio: np.ndarray) -> dict[str, np.ndarray]:
        """Fast duplex-only pass for `agent_speaking=True` (~8.9-9.4 ms Large / ~7.0-7.1 ms Small on RTX 5090)."""
        if self.fmt == FORMAT_V21:
            bi_lg, vap_lg = self.forward_duplex_v21([user_audio], [agent_audio])
            return {
                "eou": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                "bargein": F.softmax(bi_lg[0], dim=-1).cpu().numpy(),
                "vap": F.softmax(vap_lg[0], dim=-1).cpu().numpy(),
            }
        return self.predict(user_audio, agent_audio, "")

    @torch.no_grad()
    def forward_logits(self, selfs, others=None, contexts=None) -> torch.Tensor:
        dev = self._device()
        if self.fmt == FORMAT_V21:
            # Stage-1 EoU ALWAYS runs 1-channel 8 s / 4 kHz (byte-identical to v1.0!)
            inp = {k: v.to(dev) for k, v in self.inputs(selfs, None, contexts).items()}
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                h_last = self.asr.model(**inp).last_hidden_state[:, -1]
                eou = self.eou_head(h_last.float())
            if others is not None and any(o is not None for o in others):
                oth_clean = [o if o is not None else np.zeros_like(u) for u, o in zip(selfs, others)]
                barge, vap = self.forward_duplex_v21(selfs, oth_clean)
            else:
                bsz = len(selfs)
                barge = torch.tensor([[10.0, -10.0, -10.0]], device=dev).expand(bsz, -1)
                vap = torch.zeros((bsz, 256), device=dev)
            return torch.cat([eou, barge, vap], dim=-1)

        inp = {k: v.to(dev) for k, v in self.inputs(selfs, others, contexts).items()}
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            H = self.asr.model(**inp).last_hidden_state
            h_last = H[:, -1]
            if self.fmt == FORMAT_V2:
                eou = self.eou_head(h_last.float())
                barge, vap = self.duplex_adapter(H, inp["attention_mask"], h_last)
                return torch.cat([eou, barge, vap], dim=-1)
            return self.heads(h_last.float())

    @torch.no_grad()
    def predict(
        self, user_audio: np.ndarray, agent_audio: np.ndarray | None = None, agent_context: str = ""
    ) -> dict[str, np.ndarray | None]:
        lg = self.forward_logits([user_audio], [agent_audio], [agent_context])[0]
        has_duplex = agent_audio is not None or self.fmt != FORMAT_V21
        return {
            "eou": F.softmax(lg[HEADS["eou"]].float(), dim=-1).cpu().numpy(),
            "bargein": F.softmax(lg[HEADS["bargein"]].float(), dim=-1).cpu().numpy()
            if has_duplex
            else np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "vap": F.softmax(lg[HEADS["vap"]].float(), dim=-1).cpu().numpy() if has_duplex else None,
        }


def _resolve_model_file(
    path_or_repo: str,
    filename: str | None = None,
    *,
    tier: str = "large",
    revision: str | None = None,
) -> str:
    expanded = os.path.expanduser(path_or_repo)
    candidates = (
        [filename]
        if filename is not None
        else [
            f"weights/duplexturn-{tier}-v2.1/model.safetensors",
            f"weights/duplexturn-{tier}/model.safetensors",
        ]
    )
    if os.path.isfile(expanded):
        return expanded
    if os.path.isdir(expanded):
        for rel in candidates:
            cand = os.path.join(expanded, rel)
            if os.path.isfile(cand):
                return cand
        cand2 = os.path.join(expanded, "model.safetensors")
        if os.path.isfile(cand2):
            return cand2
        raise FileNotFoundError(f"Could not find {candidates!r} or 'model.safetensors' in {expanded}")
    if path_or_repo.count("/") == 1 and not path_or_repo.startswith((".", "/", "~")):
        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
        except ImportError as exc:
            raise ImportError(
                "Passing a Hugging Face repo ID requires `huggingface_hub` (`pip install huggingface-hub`)."
            ) from exc
        last_err: Exception | None = None
        for rel in candidates:
            try:
                return hf_hub_download(repo_id=path_or_repo, filename=rel, revision=revision)
            except (EntryNotFoundError, LocalEntryNotFoundError, FileNotFoundError) as exc:
                last_err = exc
        raise last_err or FileNotFoundError(f"Could not find {candidates!r} in {path_or_repo}")
    raise FileNotFoundError(f"Model file not found: {expanded}")


def load_model(
    path: str,
    device: str = "cuda",
    compile_lm: bool = False,
    *,
    tier: str = "large",
    filename: str | None = None,
    revision: str | None = None,
) -> DuplexTurnModel:
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

    path = _resolve_model_file(path, filename=filename, tier=tier, revision=revision)
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    fmt = meta.get("format", "")
    assert fmt in SUPPORTED_FORMATS, f"Expected one of {SUPPORTED_FORMATS}, got {fmt!r}"
    cfg = json.loads(meta["config"])
    conf = Qwen3ASRConfig.from_dict(json.loads(meta["asr_config"]))
    sd = load_file(path, device="cpu")

    if fmt == FORMAT_V21:
        eou_sd = {k[len("push5_eou."):] : sd.pop(k) for k in list(sd) if k.startswith("push5_eou.")}
        ad_sd = {k[len("echo_jepa_duplex."):] : sd.pop(k) for k in list(sd) if k.startswith("echo_jepa_duplex.")}
    elif fmt == FORMAT_V2:
        eou_sd = {k[len("push5_eou."):] : sd.pop(k) for k in list(sd) if k.startswith("push5_eou.")}
        dup_sd = {k[len("push5_duplex."):] : sd.pop(k) for k in list(sd) if k.startswith("push5_duplex.")}
    else:
        heads_sd = {k[len("push4_heads."):] : sd.pop(k) for k in list(sd) if k.startswith("push4_heads.")}

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    asr = Qwen3ASRForConditionalGeneration(conf).to(dtype=dtype)
    res = asr.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys and set(res.missing_keys) <= {"lm_head.weight"}, res
    asr.tie_weights()
    proc = AutoProcessor.from_pretrained(cfg["backbone"], revision=cfg["revision"])
    m = DuplexTurnModel(cfg, asr=asr, processor=proc, fmt=fmt)
    if fmt == FORMAT_V21:
        m.eou_head.load_state_dict(eou_sd)
        m.echo_jepa_adapter.load_state_dict(ad_sd, strict=True)
    elif fmt == FORMAT_V2:
        m.eou_head.load_state_dict(eou_sd)
        if dup_sd:
            m.duplex_adapter.load_state_dict(dup_sd)
    else:
        m.heads.load_state_dict(heads_sd)
    m = m.to(device).eval()
    if compile_lm and device.startswith("cuda"):
        m.asr.model.language_model = torch.compile(m.asr.model.language_model, mode="reduce-overhead")
    return m
