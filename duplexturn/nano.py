"""Standalone CPU-Native ONNX Runtime for DuplexTurn-Nano (v2.1 40 ms, v2.0 80 ms, and v1.0).

Zero PyTorch or `transformers` dependency required at runtime: only `numpy` and `onnxruntime`.
Auto-detects the graph generation from ONNX input tensor names and maps inputs/outputs by name:
  - DuplexTurn-Nano v2.1 (40 ms strictly-causal 4-Causal + 2-Bidi KV-cached graph + 25 Hz
    Action-Conditioned Echo-JEPA; `slot_ring` input; ~1.30 ms EoU / ~1.57 ms Duplex per 40 ms tick
    isolated at 4t, ~1.43 / ~1.73 ms in a dual-graph process).
  - DuplexTurn-Nano v2.0 (80 ms Hybrid KV-cached graph; `chunk_ring` input).
  - Legacy DuplexTurn-Nano v1.0 ONNX graphs (rolling 6 s mel window).

Works standalone via `load_nano_onnx(...)`, with `StreamingTurnDetector` (true O(1) KV-cached
streaming), and with `DuplexTurnNanoTurnAnalyzer` (Pipecat) and `DuplexTurnLiveKitDetector`.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import onnxruntime as ort

SR = 16_000
WHISPER_N_FFT = 400
WHISPER_HOP = 160
WHISPER_MELS = 80

# v2.1 (40 ms) and v2.0 (80 ms) streaming tick constants
V2_LOOKBEHIND = WHISPER_N_FFT - WHISPER_HOP  # 240 samples required for exact causal STFT

V21_TICK_SAMPLES = 640   # 40 ms @ 16 kHz = 4 mel frames = 2 Whisper 50 Hz tokens = 1 duplex 25 Hz frame
V21_TICK_MEL = 4
V21_TICK_TOK = 2
V21_DUP_TOK = 1
V21_RING_LEN = 149

V2_TICK_SAMPLES = 1280   # 80 ms @ 16 kHz = 8 mel frames = 4 Whisper 50 Hz tokens = 2 duplex 25 Hz frames
V2_TICK_MEL = 8
V2_TICK_TOK = 4
V2_DUP_TOK = 2
V2_RING_LEN = 74


def _whisper_mel_filters(sr: int = SR, n_fft: int = WHISPER_N_FFT, n_mels: int = WHISPER_MELS) -> np.ndarray:
    f_min, f_max = 0.0, sr / 2.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz):
        hz = np.asarray(hz, dtype=np.float64)
        mel = (hz - f_min) / f_sp
        return np.where(hz >= min_log_hz, min_log_mel + np.log(np.maximum(hz, 1e-10) / min_log_hz) / logstep, mel)

    def mel_to_hz(mel):
        mel = np.asarray(mel, dtype=np.float64)
        hz = f_min + f_sp * mel
        return np.where(mel >= min_log_mel, min_log_hz * np.exp(logstep * (mel - min_log_mel)), hz)

    mels = np.linspace(float(hz_to_mel(f_min)), float(hz_to_mel(f_max)), n_mels + 2)
    freqs = mel_to_hz(mels)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fdiff = np.diff(freqs)
    ramps = freqs[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (freqs[2 : n_mels + 2] - freqs[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


_WHISPER_FB = _whisper_mel_filters()
_WHISPER_HANN = np.hanning(WHISPER_N_FFT + 1)[:-1].astype(np.float32)


def whisper_log_mel(audio: np.ndarray | None, win_s: float = 6.0) -> np.ndarray:
    """Compute (80, int(win_s*100)) Whisper log-mel for 16 kHz float32 audio (left-padded, v1 format)."""
    n_samples = int(round(win_s * SR))
    n_frames = n_samples // WHISPER_HOP
    if audio is None:
        x = np.zeros(n_samples, dtype=np.float32)
    else:
        raw = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(raw) >= n_samples:
            x = raw[-n_samples:]
        else:
            x = np.zeros(n_samples, dtype=np.float32)
            if len(raw) > 0:
                x[n_samples - len(raw) :] = raw
    pad = WHISPER_N_FFT // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(xp, WHISPER_N_FFT)[::WHISPER_HOP][:n_frames]
    spec = np.fft.rfft(frames * _WHISPER_HANN[None, :], axis=1)
    mag2 = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = np.einsum("mf,tf->mt", _WHISPER_FB, mag2)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


def causal_peak_mel_chunk(
    audio_seg: np.ndarray, fmax_ring: np.ndarray, n_frames: int = V2_TICK_MEL
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal 6.0 s sliding peak-normalized Whisper log-mel for one tick.

    Args:
        audio_seg: `240 + n_frames * 160` float32 PCM samples (880 for 40 ms v2.1; 1,520 for 80 ms v2.0).
        fmax_ring: 600-element float32 ring of past per-frame log10 maxima (initialized to -10.0).
        n_frames: Number of 10 ms mel frames (4 for v2.1 40 ms; 8 for v2.0 80 ms).

    Returns:
        (norm_mel (80, n_frames) float32, updated fmax_ring (600,) float32).
    """
    frames = np.lib.stride_tricks.sliding_window_view(audio_seg, WHISPER_N_FFT)[::WHISPER_HOP][:n_frames]
    spec = np.fft.rfft(frames * _WHISPER_HANN[None, :], axis=1)
    mag2 = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = np.einsum("mf,tf->mt", _WHISPER_FB, mag2)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    fmax_new = log_spec.max(axis=0)  # (n_frames,)
    ring = np.concatenate([fmax_ring, fmax_new])
    mx = np.empty(n_frames, dtype=np.float32)
    for k in range(n_frames):
        mx[k] = max(float(ring[k + 1 : k + 601].max()), -2.0)
    norm = (np.maximum(log_spec, mx[None, :] - 8.0) + 4.0) * 0.25
    return norm.astype(np.float32), ring[n_frames:].astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


@dataclass
class NanoStreamState:
    """Mutable per-session KV-cache and causal mel state for DuplexTurn-Nano v2.1 (40 ms) or v2.0 (80 ms)."""

    ring_len: int = V21_RING_LEN

    u_tail: np.ndarray = field(default_factory=lambda: np.zeros(V2_LOOKBEHIND, dtype=np.float32))
    a_tail: np.ndarray = field(default_factory=lambda: np.zeros(V2_LOOKBEHIND, dtype=np.float32))
    u_pending: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    a_pending: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))

    fmax_u: np.ndarray = field(default_factory=lambda: np.full(600, -10.0, dtype=np.float32))
    fmax_a: np.ndarray = field(default_factory=lambda: np.full(600, -10.0, dtype=np.float32))
    up2: np.ndarray = field(default_factory=lambda: np.zeros((1, WHISPER_MELS, 2), dtype=np.float32))
    ap1: np.ndarray = field(default_factory=lambda: np.zeros((1, WHISPER_MELS, 1), dtype=np.float32))

    # Stage-1 Hybrid 4-Causal + 2-Bidi state (ring_len=149 for v2.1 slot_ring; 74 for v2.0 chunk_ring)
    c1_hist: np.ndarray = field(default_factory=lambda: np.zeros((1, 512, 1), dtype=np.float32))
    chunk_ring: np.ndarray = field(init=False)
    k_cache: np.ndarray = field(default_factory=lambda: np.zeros((4, 1, 8, 300, 64), dtype=np.float32))
    v_cache: np.ndarray = field(default_factory=lambda: np.zeros((4, 1, 8, 300, 64), dtype=np.float32))
    pos_eou: int = 0

    # Stage-2 480 ms Action-Conditioned Echo-JEPA state
    u_c1_hist: np.ndarray = field(default_factory=lambda: np.zeros((1, 256, 1), dtype=np.float32))
    a_c1_hist: np.ndarray = field(default_factory=lambda: np.zeros((1, 256, 1), dtype=np.float32))
    a_hist_4: np.ndarray = field(default_factory=lambda: np.zeros((1, 256, 4), dtype=np.float32))
    e1_hist_8: np.ndarray = field(default_factory=lambda: np.zeros((1, 256, 8), dtype=np.float32))
    dk_cache: np.ndarray = field(default_factory=lambda: np.zeros((2, 1, 4, 40, 64), dtype=np.float32))
    dv_cache: np.ndarray = field(default_factory=lambda: np.zeros((2, 1, 4, 40, 64), dtype=np.float32))
    pos_dup: int = 0

    last_out: dict[str, np.ndarray | None] = field(
        default_factory=lambda: {
            "eou": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "bargein": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "vap": None,
        }
    )

    def __post_init__(self) -> None:
        self.chunk_ring = np.zeros((1, int(self.ring_len), 512), dtype=np.float32)

    @property
    def slot_ring(self) -> np.ndarray:
        return self.chunk_ring

    @slot_ring.setter
    def slot_ring(self, val: np.ndarray) -> None:
        self.chunk_ring = val

    def reset(self) -> None:
        self.u_tail.fill(0.0)
        self.a_tail.fill(0.0)
        self.u_pending = np.zeros(0, dtype=np.float32)
        self.a_pending = np.zeros(0, dtype=np.float32)
        self.fmax_u.fill(-10.0)
        self.fmax_a.fill(-10.0)
        self.up2.fill(0.0)
        self.ap1.fill(0.0)
        self.c1_hist.fill(0.0)
        self.chunk_ring.fill(0.0)
        self.k_cache.fill(0.0)
        self.v_cache.fill(0.0)
        self.pos_eou = 0
        self.u_c1_hist.fill(0.0)
        self.a_c1_hist.fill(0.0)
        self.a_hist_4.fill(0.0)
        self.e1_hist_8.fill(0.0)
        self.dk_cache.fill(0.0)
        self.dv_cache.fill(0.0)
        self.pos_dup = 0
        self.last_out = {
            "eou": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "bargein": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "vap": None,
        }


class DuplexTurnNanoONNX:
    """Pure CPU ONNX Runtime wrapper for DuplexTurn-Nano (auto-detects v2.1 40 ms, v2.0 80 ms, or v1.0 graphs)."""

    def __init__(
        self,
        eou_onnx_path: str,
        duplex_onnx_path: str | None = None,
        win_s: float = 6.0,
        num_threads: int = 4,
    ):
        self.win_s = float(win_s)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(num_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.eou_sess = ort.InferenceSession(eou_onnx_path, opts, providers=["CPUExecutionProvider"])
        self.duplex_sess = (
            ort.InferenceSession(duplex_onnx_path, opts, providers=["CPUExecutionProvider"])
            if duplex_onnx_path
            else None
        )

        eou_inputs = {i.name for i in self.eou_sess.get_inputs()}
        self._eou_out_names = [o.name for o in self.eou_sess.get_outputs()]
        self._dup_out_names = [o.name for o in self.duplex_sess.get_outputs()] if self.duplex_sess is not None else []

        if "mel_ctx" in eou_inputs and "slot_ring" in eou_inputs:
            self.stream_version = "v2.1"
            self.tick_samples = V21_TICK_SAMPLES
            self.tick_mel = V21_TICK_MEL
            self.tick_tok = V21_TICK_TOK
            self.dup_tok = V21_DUP_TOK
            self.ring_len = V21_RING_LEN
            self.ring_in_name = "slot_ring"
            self.ring_out_name = "nsr"
            self.u_mel_in_name = "u_mel_5"
            self.a_mel_in_name = "a_mel_5"
            self.tick_ms = 40.0
        elif "mel_ctx" in eou_inputs and "chunk_ring" in eou_inputs:
            self.stream_version = "v2.0"
            self.tick_samples = V2_TICK_SAMPLES
            self.tick_mel = V2_TICK_MEL
            self.tick_tok = V2_TICK_TOK
            self.dup_tok = V2_DUP_TOK
            self.ring_len = V2_RING_LEN
            self.ring_in_name = "chunk_ring"
            self.ring_out_name = "ncr"
            self.u_mel_in_name = "u_mel_9"
            self.a_mel_in_name = "a_mel_9"
            self.tick_ms = 80.0
        else:
            self.stream_version = "v1.0"
            self.tick_samples = V2_TICK_SAMPLES
            self.tick_mel = V2_TICK_MEL
            self.tick_tok = V2_TICK_TOK
            self.dup_tok = V2_DUP_TOK
            self.ring_len = 0
            self.ring_in_name = ""
            self.ring_out_name = ""
            self.u_mel_in_name = ""
            self.a_mel_in_name = ""
            self.tick_ms = 80.0

        self.is_streaming_v2 = self.stream_version in ("v2.0", "v2.1")

        def _resolve(names: list[str], *candidates: str) -> str:
            for c in candidates:
                if c in names:
                    return c
            raise KeyError(f"None of {candidates!r} found in ONNX outputs {names!r}")

        if self.is_streaming_v2:
            self._eou_out_map = {
                "eou": _resolve(self._eou_out_names, "eou", "eou_logits"),
                "c1": _resolve(self._eou_out_names, "nc1", "new_c1_hist"),
                "ring": _resolve(self._eou_out_names, "nsr", "new_slot_ring", "new_chunk_ring", "ncr"),
                "kc": _resolve(self._eou_out_names, "nkc", "new_k_cache"),
                "vc": _resolve(self._eou_out_names, "nvc", "new_v_cache"),
            }
        else:
            self._eou_out_map = {}

        # Validate duplex graph compatibility when provided
        if self.is_streaming_v2 and self.duplex_sess is not None:
            dup_inputs = {i.name for i in self.duplex_sess.get_inputs()}
            if self.ring_in_name not in dup_inputs or self.u_mel_in_name not in dup_inputs:
                raise ValueError(
                    f"Mismatched EoU ({self.stream_version}) and duplex ONNX graphs: "
                    f"expected inputs {self.ring_in_name!r} and {self.u_mel_in_name!r}, got {sorted(dup_inputs)}"
                )
            self._dup_out_map = {
                "eou": _resolve(self._dup_out_names, "eou", "eou_logits"),
                "bargein": _resolve(self._dup_out_names, "bargein", "bargein_logits"),
                "vap": _resolve(self._dup_out_names, "vap", "vap_logits"),
                "c1": _resolve(self._dup_out_names, "nc1", "new_c1_hist"),
                "ring": _resolve(self._dup_out_names, "nsr", "new_slot_ring", "new_chunk_ring", "ncr"),
                "kc": _resolve(self._dup_out_names, "nkc", "new_k_cache"),
                "vc": _resolve(self._dup_out_names, "nvc", "new_v_cache"),
                "uc1": _resolve(self._dup_out_names, "nuc1", "new_u_c1"),
                "ac1": _resolve(self._dup_out_names, "nac1", "new_a_c1"),
                "ah4": _resolve(self._dup_out_names, "nah4", "new_a_hist_4"),
                "e1h8": _resolve(self._dup_out_names, "ne1h8", "new_e1_hist_8"),
                "dkc": _resolve(self._dup_out_names, "ndkc", "new_dk_cache"),
                "dvc": _resolve(self._dup_out_names, "ndvc", "new_dv_cache"),
            }
        else:
            self._dup_out_map = {}

    def create_stream_state(self) -> NanoStreamState:
        """Create a fresh per-session KV-cache state matching the loaded graph generation."""
        return NanoStreamState(ring_len=self.ring_len or V21_RING_LEN)

    def _run_stream_tick_eou(self, state: NanoStreamState, u_chunk: np.ndarray) -> dict[str, np.ndarray | None]:
        seg_u = np.concatenate([state.u_tail, u_chunk])
        state.u_tail = u_chunk[-V2_LOOKBEHIND:].copy()
        mu, state.fmax_u = causal_peak_mel_chunk(seg_u, state.fmax_u, n_frames=self.tick_mel)
        mc = np.concatenate([state.up2, mu[None]], axis=2)
        state.up2 = mu[None, :, -2:].copy()

        raw_out = self.eou_sess.run(
            self._eou_out_names,
            {
                "mel_ctx": mc,
                "c1_hist": state.c1_hist,
                self.ring_in_name: state.chunk_ring,
                "k_cache": state.k_cache,
                "v_cache": state.v_cache,
                "pos": np.array([state.pos_eou], dtype=np.int64),
            },
        )
        out = dict(zip(self._eou_out_names, raw_out))
        m = self._eou_out_map
        state.c1_hist = out[m["c1"]]
        state.chunk_ring = out[m["ring"]]
        state.k_cache = out[m["kc"]]
        state.v_cache = out[m["vc"]]
        state.pos_eou += self.tick_tok
        state.last_out = {
            "eou": _softmax(out[m["eou"]][0]),
            "bargein": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "vap": None,
        }
        return state.last_out

    def _run_stream_tick_duplex(
        self, state: NanoStreamState, u_chunk: np.ndarray, a_chunk: np.ndarray
    ) -> dict[str, np.ndarray | None]:
        seg_u = np.concatenate([state.u_tail, u_chunk])
        seg_a = np.concatenate([state.a_tail, a_chunk])
        state.u_tail = u_chunk[-V2_LOOKBEHIND:].copy()
        state.a_tail = a_chunk[-V2_LOOKBEHIND:].copy()

        mu, state.fmax_u = causal_peak_mel_chunk(seg_u, state.fmax_u, n_frames=self.tick_mel)
        ma, state.fmax_a = causal_peak_mel_chunk(seg_a, state.fmax_a, n_frames=self.tick_mel)
        mc = np.concatenate([state.up2, mu[None]], axis=2)
        dup_w = self.tick_mel + 1  # 5 for v2.1 (40 ms), 9 for v2.0 (80 ms)
        u_dup = mc[:, :, -dup_w:]
        a_dup = np.concatenate([state.ap1, ma[None]], axis=2)
        state.up2 = mu[None, :, -2:].copy()
        state.ap1 = ma[None, :, -1:].copy()

        raw_out = self.duplex_sess.run(
            self._dup_out_names,
            {
                "mel_ctx": mc,
                "c1_hist": state.c1_hist,
                self.ring_in_name: state.chunk_ring,
                "k_cache": state.k_cache,
                "v_cache": state.v_cache,
                "pos_eou": np.array([state.pos_eou], dtype=np.int64),
                self.u_mel_in_name: u_dup,
                self.a_mel_in_name: a_dup,
                "u_c1_hist": state.u_c1_hist,
                "a_c1_hist": state.a_c1_hist,
                "a_hist_4": state.a_hist_4,
                "e1_hist_8": state.e1_hist_8,
                "dk_cache": state.dk_cache,
                "dv_cache": state.dv_cache,
                "pos_dup": np.array([state.pos_dup], dtype=np.int64),
            },
        )
        out = dict(zip(self._dup_out_names, raw_out))
        m = self._dup_out_map
        state.c1_hist = out[m["c1"]]
        state.chunk_ring = out[m["ring"]]
        state.k_cache = out[m["kc"]]
        state.v_cache = out[m["vc"]]
        state.u_c1_hist = out[m["uc1"]]
        state.a_c1_hist = out[m["ac1"]]
        state.a_hist_4 = out[m["ah4"]]
        state.e1_hist_8 = out[m["e1h8"]]
        state.dk_cache = out[m["dkc"]]
        state.dv_cache = out[m["dvc"]]
        state.pos_eou += self.tick_tok
        state.pos_dup += self.dup_tok

        b_lg = out[m["bargein"]]
        v_lg = out[m["vap"]]
        b_vec = b_lg[0, -1] if b_lg.ndim == 3 else b_lg[0]
        v_vec = v_lg[0, -1] if v_lg.ndim == 3 else v_lg[0]
        state.last_out = {
            "eou": _softmax(out[m["eou"]][0]),
            "bargein": _softmax(b_vec),
            "vap": _softmax(v_vec),
        }
        return state.last_out

    def step_stream_ticks(
        self,
        state: NanoStreamState,
        user_chunk: np.ndarray | None = None,
        agent_chunk: np.ndarray | None = None,
        *,
        use_duplex: bool | None = None,
    ) -> list[dict[str, np.ndarray | None]]:
        """Advance KV-cached stream by any new audio chunk(s) and return every produced tick output."""
        if not self.is_streaming_v2:
            raise RuntimeError("step_stream_ticks() requires a DuplexTurn-Nano v2.0/v2.1 KV-cached ONNX model.")
        if user_chunk is not None:
            u = np.asarray(user_chunk, dtype=np.float32).reshape(-1)
            if len(u) > 0:
                state.u_pending = np.concatenate([state.u_pending, u]) if len(state.u_pending) else u.copy()
        if agent_chunk is not None:
            a = np.asarray(agent_chunk, dtype=np.float32).reshape(-1)
            if len(a) > 0:
                state.a_pending = np.concatenate([state.a_pending, a]) if len(state.a_pending) else a.copy()

        ts = self.tick_samples
        two = (use_duplex if use_duplex is not None else (agent_chunk is not None)) and (self.duplex_sess is not None)
        outputs: list[dict[str, np.ndarray | None]] = []

        if two:
            n_avail = min(len(state.u_pending), len(state.a_pending))
            n_ticks = n_avail // ts
            for t in range(n_ticks):
                s = t * ts
                outputs.append(
                    self._run_stream_tick_duplex(
                        state,
                        state.u_pending[s : s + ts],
                        state.a_pending[s : s + ts],
                    )
                )
            if n_ticks > 0:
                cut = n_ticks * ts
                state.u_pending = state.u_pending[cut:]
                state.a_pending = state.a_pending[cut:]
        else:
            n_ticks = len(state.u_pending) // ts
            for t in range(n_ticks):
                s = t * ts
                outputs.append(self._run_stream_tick_eou(state, state.u_pending[s : s + ts]))
            if n_ticks > 0:
                cut = n_ticks * ts
                state.u_pending = state.u_pending[cut:]
                if len(state.a_pending) >= cut:
                    state.a_pending = state.a_pending[cut:]
                else:
                    state.a_pending = np.zeros(0, dtype=np.float32)
        return outputs

    def step_stream(
        self,
        state: NanoStreamState,
        user_chunk: np.ndarray | None = None,
        agent_chunk: np.ndarray | None = None,
        *,
        use_duplex: bool | None = None,
    ) -> dict[str, np.ndarray | None]:
        """Advance KV-cached stream by any new audio chunk(s), returning the latest tick output."""
        self.step_stream_ticks(state, user_chunk, agent_chunk, use_duplex=use_duplex)
        return state.last_out

    def predict(
        self,
        user_wav: np.ndarray,
        agent_wav: np.ndarray | None = None,
        agent_context: str = "",
    ) -> dict[str, np.ndarray | None]:
        """Run stateless inference on a clip (1-ch EoU when agent_wav is None; 2-ch duplex when provided).

        For lowest latency in live voice loops (~1.30 ms EoU / ~1.57 ms Duplex isolated at 4t, or
        ~1.43 / ~1.73 ms in a dual-graph process per 40 ms tick on v2.1), use `StreamingTurnDetector`
        or `step_stream(state, chunk)` instead of stateless `predict()`.
        """
        if not self.is_streaming_v2:
            u_mel = whisper_log_mel(user_wav, self.win_s)[None, :, :]
            if agent_wav is not None and self.duplex_sess is not None:
                a_mel = whisper_log_mel(agent_wav, self.win_s)[None, :, :]
                raw = self.duplex_sess.run(self._dup_out_names, {"u_mel": u_mel, "a_mel": a_mel})
                out = dict(zip(self._dup_out_names, raw))
                e_lg = out.get("eou_logits", raw[0])
                b_lg = out.get("bargein_logits", raw[1])
                v_lg = out.get("vap_logits", raw[2])
                return {
                    "eou": _softmax(e_lg[0]),
                    "bargein": _softmax(b_lg[0]),
                    "vap": _softmax(v_lg[0]),
                }
            e_lg = self.eou_sess.run(None, {"mel": u_mel})[0]
            return {
                "eou": _softmax(e_lg[0]),
                "bargein": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                "vap": None,
            }

        # Stateless full-clip fallback: stream through a fresh KV state over the trailing win_s window
        ts = self.tick_samples
        n_max = int(round(self.win_s * SR))
        u = np.asarray(user_wav, dtype=np.float32).reshape(-1)
        state = self.create_stream_state()
        two = agent_wav is not None and self.duplex_sess is not None

        if two:
            a = np.asarray(agent_wav, dtype=np.float32).reshape(-1)
            L = min(len(u), len(a), n_max)
            u_seg = u[-L:] if L > 0 else np.zeros(ts, dtype=np.float32)
            a_seg = a[-L:] if L > 0 else np.zeros(ts, dtype=np.float32)
            rem = (-len(u_seg)) % ts
            if rem:
                u_seg = np.pad(u_seg, (rem, 0))
                a_seg = np.pad(a_seg, (rem, 0))
            return self.step_stream(state, u_seg, a_seg, use_duplex=True)

        u_seg = u[-n_max:] if len(u) > n_max else u
        # Trim leading pure digital zero-padding (keeping 160 ms of leading context) so left-padded clips run fast
        nz = np.flatnonzero(np.abs(u_seg) > 1e-6)
        if len(nz) > 0:
            s0 = max(0, int(nz[0]) - 2560)
            u_seg = u_seg[s0:]
        if len(u_seg) == 0:
            u_seg = np.zeros(ts, dtype=np.float32)
        rem = (-len(u_seg)) % ts
        if rem:
            u_seg = np.pad(u_seg, (rem, 0))
        return self.step_stream(state, u_seg, None, use_duplex=False)


def _hf_download_nano(
    repo_id: str,
    eou_candidates: list[str],
    dup_candidates: list[str],
    subdir: str = "weights/duplexturn-nano/onnx",
    revision: str | None = None,
    load_duplex: bool = True,
) -> tuple[str, str | None]:
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    except ImportError as exc:
        raise ImportError(
            "Loading DuplexTurn-Nano from a Hugging Face repo ID requires `huggingface_hub` "
            "(`pip install huggingface-hub`), or pass a local ONNX directory/file path."
        ) from exc

    prefixes = [f"{subdir.strip('/')}/", ""] if subdir else [""]
    eou_p: str | None = None
    matched_prefix = ""
    matched_idx = 0
    last_err: Exception | None = None
    for idx, name in enumerate(eou_candidates):
        for pfx in prefixes:
            try:
                eou_p = hf_hub_download(repo_id=repo_id, filename=f"{pfx}{name}", revision=revision)
                matched_prefix = pfx
                matched_idx = idx
                break
            except (EntryNotFoundError, LocalEntryNotFoundError, FileNotFoundError) as exc:
                last_err = exc
        if eou_p is not None:
            break
    if eou_p is None:
        raise last_err or FileNotFoundError(f"Could not find {eou_candidates} in {repo_id}")

    dup_p: str | None = None
    if load_duplex and matched_idx < len(dup_candidates):
        try:
            dup_p = hf_hub_download(
                repo_id=repo_id,
                filename=f"{matched_prefix}{dup_candidates[matched_idx]}",
                revision=revision,
            )
        except (EntryNotFoundError, LocalEntryNotFoundError, FileNotFoundError):
            dup_p = None
    return eou_p, dup_p


def load_nano_onnx(
    model_dir_or_file: str,
    quantized: bool = True,
    win_s: float = 6.0,
    num_threads: int = 4,
    *,
    load_duplex: bool = True,
    subdir: str = "weights/duplexturn-nano/onnx",
    revision: str | None = None,
) -> DuplexTurnNanoONNX:
    """Load DuplexTurn-Nano ONNX from a local directory, a single `.onnx` file, or a Hugging Face repo ID (`owner/repo`).

    Prefers versioned v2.1 filenames (`duplexturn_nano_v21_*`) and falls back to `duplexturn_nano_*` for v2.0/v1.0.
    Always pass `revision=<commit-sha>` when loading from Hugging Face in production to pin exact weights.
    """
    p = os.path.expanduser(model_dir_or_file)
    suf = "int8" if quantized else "fp32"
    eou_candidates = [f"duplexturn_nano_v21_eou_{suf}.onnx", f"duplexturn_nano_eou_{suf}.onnx"]
    dup_candidates = [f"duplexturn_nano_v21_duplex_{suf}.onnx", f"duplexturn_nano_duplex_{suf}.onnx"]

    if os.path.isdir(p):
        search_dirs = [p, os.path.join(p, subdir)] if subdir else [p]
        for d in search_dirs:
            # Guard against silently mixing v2.0/v1.0 FP32 graphs when v2.1 INT8 graphs exist in the same folder
            has_v21_any = os.path.isfile(os.path.join(d, "duplexturn_nano_v21_eou_int8.onnx")) or os.path.isfile(
                os.path.join(d, "duplexturn_nano_v21_eou_fp32.onnx")
            )
            pairs = (
                [(eou_candidates[0], dup_candidates[0])]
                if (has_v21_any and not quantized)
                else list(zip(eou_candidates, dup_candidates))
            )
            for e_name, d_name in pairs:
                eou_p = os.path.join(d, e_name)
                if os.path.isfile(eou_p):
                    dup_p = os.path.join(d, d_name) if load_duplex else None
                    return DuplexTurnNanoONNX(
                        eou_p,
                        dup_p if (dup_p and os.path.exists(dup_p)) else None,
                        win_s=win_s,
                        num_threads=num_threads,
                    )
            if has_v21_any and not quantized:
                raise FileNotFoundError(
                    f"v2.1 INT8 graphs are present in {d}, but v2.1 FP32 graph 'duplexturn_nano_v21_eou_fp32.onnx' "
                    f"was not found (refusing to fall back silently to older unversioned FP32 graphs). "
                    f"Pass quantized=True or download the v2.1 FP32 ONNX files."
                )
        raise FileNotFoundError(f"Could not find {eou_candidates} in {p}")

    if os.path.isfile(p):
        return DuplexTurnNanoONNX(p, None, win_s=win_s, num_threads=num_threads)

    if model_dir_or_file.count("/") == 1 and not model_dir_or_file.startswith((".", "/", "~")):
        eou_p, dup_p = _hf_download_nano(
            model_dir_or_file,
            eou_candidates=eou_candidates,
            dup_candidates=dup_candidates,
            subdir=subdir,
            revision=revision,
            load_duplex=load_duplex,
        )
        return DuplexTurnNanoONNX(eou_p, dup_p, win_s=win_s, num_threads=num_threads)

    raise FileNotFoundError(f"DuplexTurn-Nano ONNX path not found: {p}")
