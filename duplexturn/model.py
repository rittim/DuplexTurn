"""DuplexTurn: Single-file Apache-2.0 14-language Turn-Taking Model (push5-onefile-v1 & push4-onefile-v1).

Loads ONE self-contained `model.safetensors` (`DuplexTurn-Large` 1.7B or `DuplexTurn-Small` 0.6B, plus
backwards-compatible `push4-onefile-v1`) with three learned output heads (262 logits) from a single
forward pass over an 8 s audio window, plus a rule-based `TwoStageTrigger`:
  1. Semantic EoU (3-class):       COMPLETE / INCOMPLETE_HOLD / FILLER_HESITATION
  2. Barge-In / Backchannel (3-cl): NO_USER / BACKCHANNEL / TRUE_INTERRUPT
  3. VAP Future Activity (256-cl):  Joint 2^8 states over 4 bins (0-200, 200-600, 600-1200, 1200-2000ms) x 2 speakers
  4. TwoStageTrigger (rule-based):  PREFILL / COMMIT / CANCEL_PREFILL / BARGE_IN / BACKCHANNEL

In `push5-onefile-v1` (DuplexTurn Large / Small), the Stage-1 Qwen3-ASR backbone and `eou_head` are trained
exclusively for 3-class Semantic EoU and then frozen 100% while a lightweight 2-layer cross-attention
`DuplexAdapter` (7.50M (Large) / 6.45M (Small) params, packed into the same single safetensors file) is trained for Barge-In,
real hardware echo rejection, and 256-class VAP, guaranteeing zero EoU interference (max |Δp| == 0.0).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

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

MIN_CLIP = 1600
QUESTION = "Has the speaker finished their turn?"
TWO_CHANNELS = "Audio 1 is the speaker. Audio 2 is the other person."
HEADS = {"eou": slice(0, 3), "bargein": slice(3, 6), "vap": slice(6, 262)}
N_OUT = 262
FORMAT_V2 = "push5-onefile-v1"
FORMAT_V1 = "push4-onefile-v1"
SUPPORTED_FORMATS = (FORMAT_V2, FORMAT_V1)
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


class DuplexAdapter(nn.Module):
    """Lightweight 2-layer learned-query cross-attention adapter over frozen Qwen3-ASR hidden states."""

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
    def __init__(self, cfg: dict, asr, processor, fmt: str = FORMAT_V2):
        super().__init__()
        self.cfg = cfg
        self.fmt = fmt
        self.asr = asr
        self.processor = processor
        self.tok = processor.tokenizer
        self.tok.padding_side = "left"
        hidden = asr.model.language_model.config.hidden_size
        if fmt == FORMAT_V2:
            self.eou_head = nn.Linear(hidden, 3)
            self.duplex_adapter = DuplexAdapter(hidden, d_mid=512, n_queries=4, n_heads=8, dropout=0.1)
            self.heads = None
        else:
            self.heads = nn.Linear(hidden, N_OUT)
            self.eou_head = None
            self.duplex_adapter = None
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
    def forward_logits(self, selfs, others=None, contexts=None) -> torch.Tensor:
        dev = self._device()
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
    def predict(self, user_audio: np.ndarray, agent_audio: np.ndarray | None = None, agent_context: str = "") -> dict[str, np.ndarray]:
        lg = self.forward_logits([user_audio], [agent_audio], [agent_context])[0]
        return {
            "eou": F.softmax(lg[HEADS["eou"]].float(), dim=-1).cpu().numpy(),
            "bargein": F.softmax(lg[HEADS["bargein"]].float(), dim=-1).cpu().numpy(),
            "vap": F.softmax(lg[HEADS["vap"]].float(), dim=-1).cpu().numpy(),
        }


def _resolve_model_file(path_or_repo: str, filename: str, revision: str | None = None) -> str:
    expanded = os.path.expanduser(path_or_repo)
    if os.path.isfile(expanded):
        return expanded
    if os.path.isdir(expanded):
        cand = os.path.join(expanded, filename)
        if os.path.isfile(cand):
            return cand
        cand2 = os.path.join(expanded, "model.safetensors")
        if os.path.isfile(cand2):
            return cand2
        raise FileNotFoundError(f"Could not find {filename!r} or 'model.safetensors' in {expanded}")
    if path_or_repo.count("/") == 1 and not path_or_repo.startswith((".", "/", "~")):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "Passing a Hugging Face repo ID requires `huggingface_hub` (`pip install huggingface-hub`)."
            ) from exc
        return hf_hub_download(repo_id=path_or_repo, filename=filename, revision=revision)
    raise FileNotFoundError(f"Model file not found: {expanded}")


def load_model(
    path: str,
    device: str = "cuda",
    compile_lm: bool = False,
    *,
    filename: str = "weights/duplexturn-large/model.safetensors",
    revision: str | None = None,
) -> DuplexTurnModel:
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

    path = _resolve_model_file(path, filename=filename, revision=revision)
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    fmt = meta.get("format", "")
    assert fmt in SUPPORTED_FORMATS, f"Expected one of {SUPPORTED_FORMATS}, got {fmt!r}"
    cfg = json.loads(meta["config"])
    conf = Qwen3ASRConfig.from_dict(json.loads(meta["asr_config"]))
    sd = load_file(path, device="cpu")

    if fmt == FORMAT_V2:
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
    if fmt == FORMAT_V2:
        m.eou_head.load_state_dict(eou_sd)
        if dup_sd:
            m.duplex_adapter.load_state_dict(dup_sd)
    else:
        m.heads.load_state_dict(heads_sd)
    m = m.to(device).eval()
    if compile_lm and device.startswith("cuda"):
        m.asr.model.language_model = torch.compile(m.asr.model.language_model, mode="reduce-overhead")
    return m
