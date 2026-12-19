"""Standalone CPU-Native ONNX Runtime for DuplexTurn-Nano v2.0 (~21-24 MB INT8 ONNX).

Zero PyTorch or `transformers` dependency required at runtime: only `numpy` and `onnxruntime`.
Supports both:
  - DuplexTurn-Nano v2.0 (KV-cached Hybrid 4-Causal + 2-Bidirectional streaming graph + 480 ms
    Action-Conditioned Echo-JEPA: ~1.35 ms EoU / ~1.66 ms Duplex per 80 ms tick on 4 CPU threads).
  - Legacy DuplexTurn-Nano v1.0 ONNX graphs (auto-detected by input tensor name).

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

# v2.0 native 80 ms streaming tick constants
V2_TICK_SAMPLES = 1280          # 80 ms @ 16 kHz = 8 mel frames = 4 Whisper 50 Hz tokens
V2_LOOKBEHIND = WHISPER_N_FFT - WHISPER_HOP  # 240 samples required for exact causal STFT
V2_TICK_MEL = 8
V2_TICK_TOK = 4
V2_DUP_TOK = 2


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


def causal_peak_mel_chunk(audio_1520: np.ndarray, fmax_ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal 6.0 s sliding peak-normalized Whisper log-mel for one 80 ms tick.

    Args:
        audio_1520: 1,520 float32 PCM samples (240 lookbehind + 1,280 new 80 ms samples @ 16 kHz).
        fmax_ring: 600-element float32 ring of past per-frame log10 maxima (initialized to -10.0).

    Returns:
        (norm_mel (80, 8) float32, updated fmax_ring (600,) float32).
    """
    frames = np.lib.stride_tricks.sliding_window_view(audio_1520, WHISPER_N_FFT)[::WHISPER_HOP][:V2_TICK_MEL]
    spec = np.fft.rfft(frames * _WHISPER_HANN[None, :], axis=1)
    mag2 = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = np.einsum("mf,tf->mt", _WHISPER_FB, mag2)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    fmax_new = log_spec.max(axis=0)  # (8,)
    ring = np.concatenate([fmax_ring, fmax_new])
    mx = np.empty(V2_TICK_MEL, dtype=np.float32)
    for k in range(V2_TICK_MEL):
        mx[k] = max(float(ring[k + 1 : k + 601].max()), -2.0)
    norm = (np.maximum(log_spec, mx[None, :] - 8.0) + 4.0) * 0.25
    return norm.astype(np.float32), ring[V2_TICK_MEL:].astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


@dataclass
class NanoStreamState:
    """Mutable per-session KV-cache and causal mel state for DuplexTurn-Nano v2.0."""

    u_tail: np.ndarray = field(default_factory=lambda: np.zeros(V2_LOOKBEHIND, dtype=np.float32))
    a_tail: np.ndarray = field(default_factory=lambda: np.zeros(V2_LOOKBEHIND, dtype=np.float32))
    u_pending: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    a_pending: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))

    fmax_u: np.ndarray = field(default_factory=lambda: np.full(600, -10.0, dtype=np.float32))
    fmax_a: np.ndarray = field(default_factory=lambda: np.full(600, -10.0, dtype=np.float32))
    up2: np.ndarray = field(default_factory=lambda: np.zeros((1, WHISPER_MELS, 2), dtype=np.float32))
    ap1: np.ndarray = field(default_factory=lambda: np.zeros((1, WHISPER_MELS, 1), dtype=np.float32))

    # Stage-1 Hybrid 4-Causal + 2-Bidi (75-chunk) state
    c1_hist: np.ndarray = field(default_factory=lambda: np.zeros((1, 512, 1), dtype=np.float32))
    chunk_ring: np.ndarray = field(default_factory=lambda: np.zeros((1, 74, 512), dtype=np.float32))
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
    """Pure CPU ONNX Runtime wrapper for DuplexTurn-Nano (auto-detects v2.0 KV-cached or v1.0 graphs)."""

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
        self.is_streaming_v2 = "mel_ctx" in eou_inputs and "chunk_ring" in eou_inputs

    def create_stream_state(self) -> NanoStreamState:
        """Create a fresh per-session KV-cache state for v2.0 streaming inference."""
        return NanoStreamState()

    def _run_v2_tick_eou(self, state: NanoStreamState, u_1280: np.ndarray) -> dict[str, np.ndarray | None]:
        seg_u = np.concatenate([state.u_tail, u_1280])
        state.u_tail = u_1280[-V2_LOOKBEHIND:].copy()
        mu, state.fmax_u = causal_peak_mel_chunk(seg_u, state.fmax_u)
        mc = np.concatenate([state.up2, mu[None]], axis=2)
        state.up2 = mu[None, :, -2:].copy()
        e_lg, _, state.c1_hist, state.chunk_ring, state.k_cache, state.v_cache = self.eou_sess.run(
            None,
            {
                "mel_ctx": mc,
                "c1_hist": state.c1_hist,
                "chunk_ring": state.chunk_ring,
                "k_cache": state.k_cache,
                "v_cache": state.v_cache,
                "pos": np.array([state.pos_eou], dtype=np.int64),
            },
        )
        state.pos_eou += V2_TICK_TOK
        state.last_out = {
            "eou": _softmax(e_lg[0]),
            "bargein": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "vap": None,
        }
        return state.last_out

    def _run_v2_tick_duplex(
        self, state: NanoStreamState, u_1280: np.ndarray, a_1280: np.ndarray
    ) -> dict[str, np.ndarray | None]:
        seg_u = np.concatenate([state.u_tail, u_1280])
        seg_a = np.concatenate([state.a_tail, a_1280])
        state.u_tail = u_1280[-V2_LOOKBEHIND:].copy()
        state.a_tail = a_1280[-V2_LOOKBEHIND:].copy()

        mu, state.fmax_u = causal_peak_mel_chunk(seg_u, state.fmax_u)
        ma, state.fmax_a = causal_peak_mel_chunk(seg_a, state.fmax_a)
        mc = np.concatenate([state.up2, mu[None]], axis=2)
        u9 = mc[:, :, -9:]
        a9 = np.concatenate([state.ap1, ma[None]], axis=2)
        state.up2 = mu[None, :, -2:].copy()
        state.ap1 = ma[None, :, -1:].copy()

        out = self.duplex_sess.run(
            None,
            {
                "mel_ctx": mc,
                "c1_hist": state.c1_hist,
                "chunk_ring": state.chunk_ring,
                "k_cache": state.k_cache,
                "v_cache": state.v_cache,
                "pos_eou": np.array([state.pos_eou], dtype=np.int64),
                "u_mel_9": u9,
                "a_mel_9": a9,
                "u_c1_hist": state.u_c1_hist,
                "a_c1_hist": state.a_c1_hist,
                "a_hist_4": state.a_hist_4,
                "e1_hist_8": state.e1_hist_8,
                "dk_cache": state.dk_cache,
                "dv_cache": state.dv_cache,
                "pos_dup": np.array([state.pos_dup], dtype=np.int64),
            },
        )
        e_lg, b_lg, v_lg = out[0], out[1], out[2]
        (
            state.c1_hist,
            state.chunk_ring,
            state.k_cache,
            state.v_cache,
            state.u_c1_hist,
            state.a_c1_hist,
            state.a_hist_4,
            state.e1_hist_8,
            state.dk_cache,
            state.dv_cache,
        ) = out[3:]
        state.pos_eou += V2_TICK_TOK
        state.pos_dup += V2_DUP_TOK
        # Exported v2.0 duplex graph outputs (1, 3) and (1, 256) for the latest 40 ms frame (also supports (1, 2, C)).
        b_vec = b_lg[0, -1] if b_lg.ndim == 3 else b_lg[0]
        v_vec = v_lg[0, -1] if v_lg.ndim == 3 else v_lg[0]
        state.last_out = {
            "eou": _softmax(e_lg[0]),
            "bargein": _softmax(b_vec),
            "vap": _softmax(v_vec),
        }
        return state.last_out

    def step_stream(
        self,
        state: NanoStreamState,
        user_chunk: np.ndarray | None = None,
        agent_chunk: np.ndarray | None = None,
        *,
        use_duplex: bool | None = None,
    ) -> dict[str, np.ndarray | None]:
        """Advance v2.0 KV-cached stream by any new audio chunk(s), consuming exact 80 ms ticks."""
        if not self.is_streaming_v2:
            raise RuntimeError("step_stream() requires a DuplexTurn-Nano v2.0 KV-cached ONNX model.")
        if user_chunk is not None:
            u = np.asarray(user_chunk, dtype=np.float32).reshape(-1)
            if len(u) > 0:
                state.u_pending = np.concatenate([state.u_pending, u]) if len(state.u_pending) else u.copy()
        if agent_chunk is not None:
            a = np.asarray(agent_chunk, dtype=np.float32).reshape(-1)
            if len(a) > 0:
                state.a_pending = np.concatenate([state.a_pending, a]) if len(state.a_pending) else a.copy()

        two = (use_duplex if use_duplex is not None else (agent_chunk is not None)) and (self.duplex_sess is not None)
        if two:
            n_avail = min(len(state.u_pending), len(state.a_pending))
            n_ticks = n_avail // V2_TICK_SAMPLES
            for t in range(n_ticks):
                s = t * V2_TICK_SAMPLES
                self._run_v2_tick_duplex(
                    state,
                    state.u_pending[s : s + V2_TICK_SAMPLES],
                    state.a_pending[s : s + V2_TICK_SAMPLES],
                )
            if n_ticks > 0:
                cut = n_ticks * V2_TICK_SAMPLES
                state.u_pending = state.u_pending[cut:]
                state.a_pending = state.a_pending[cut:]
        else:
            n_ticks = len(state.u_pending) // V2_TICK_SAMPLES
            for t in range(n_ticks):
                s = t * V2_TICK_SAMPLES
                self._run_v2_tick_eou(state, state.u_pending[s : s + V2_TICK_SAMPLES])
            if n_ticks > 0:
                cut = n_ticks * V2_TICK_SAMPLES
                state.u_pending = state.u_pending[cut:]
                if len(state.a_pending) >= cut:
                    state.a_pending = state.a_pending[cut:]
                else:
                    state.a_pending = np.zeros(0, dtype=np.float32)
        return state.last_out

    def predict(
        self,
        user_wav: np.ndarray,
        agent_wav: np.ndarray | None = None,
        agent_context: str = "",
    ) -> dict[str, np.ndarray | None]:
        """Run stateless inference on a clip (1-ch EoU when agent_wav is None; 2-ch duplex when provided).

        For lowest latency in live voice loops (~1.35 ms EoU / ~1.66 ms Duplex per 80 ms tick),
        use `StreamingTurnDetector` or `step_stream(state, chunk)` instead of stateless `predict()`.
        """
        if not self.is_streaming_v2:
            u_mel = whisper_log_mel(user_wav, self.win_s)[None, :, :]
            if agent_wav is not None and self.duplex_sess is not None:
                a_mel = whisper_log_mel(agent_wav, self.win_s)[None, :, :]
                e_lg, b_lg, v_lg = self.duplex_sess.run(None, {"u_mel": u_mel, "a_mel": a_mel})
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

        # v2.0 stateless full-clip fallback: stream through a fresh KV state over the trailing win_s window
        n_max = int(round(self.win_s * SR))
        u = np.asarray(user_wav, dtype=np.float32).reshape(-1)
        state = self.create_stream_state()
        two = agent_wav is not None and self.duplex_sess is not None

        if two:
            a = np.asarray(agent_wav, dtype=np.float32).reshape(-1)
            L = min(len(u), len(a), n_max)
            u_seg = u[-L:] if L > 0 else np.zeros(V2_TICK_SAMPLES, dtype=np.float32)
            a_seg = a[-L:] if L > 0 else np.zeros(V2_TICK_SAMPLES, dtype=np.float32)
            rem = (-len(u_seg)) % V2_TICK_SAMPLES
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
            u_seg = np.zeros(V2_TICK_SAMPLES, dtype=np.float32)
        rem = (-len(u_seg)) % V2_TICK_SAMPLES
        if rem:
            u_seg = np.pad(u_seg, (rem, 0))
        return self.step_stream(state, u_seg, None, use_duplex=False)


def _hf_download_nano(
    repo_id: str,
    eou_name: str,
    dup_name: str,
    subdir: str = "weights/duplexturn-nano/onnx",
    revision: str | None = None,
    load_duplex: bool = True,
) -> tuple[str, str | None]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Loading DuplexTurn-Nano from a Hugging Face repo ID requires `huggingface_hub` "
            "(`pip install huggingface-hub`), or pass a local ONNX directory/file path."
        ) from exc

    prefix = f"{subdir.strip('/')}/" if subdir else ""
    try:
        eou_p = hf_hub_download(repo_id=repo_id, filename=f"{prefix}{eou_name}", revision=revision)
    except Exception:
        if prefix:
            eou_p = hf_hub_download(repo_id=repo_id, filename=eou_name, revision=revision)
            prefix = ""
        else:
            raise

    dup_p: str | None = None
    if load_duplex:
        try:
            dup_p = hf_hub_download(repo_id=repo_id, filename=f"{prefix}{dup_name}", revision=revision)
        except Exception:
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
    """Load DuplexTurn-Nano ONNX from a local directory, a single `.onnx` file, or a Hugging Face repo ID (`owner/repo`)."""
    p = os.path.expanduser(model_dir_or_file)
    suf = "int8" if quantized else "fp32"
    eou_name = f"duplexturn_nano_eou_{suf}.onnx"
    dup_name = f"duplexturn_nano_duplex_{suf}.onnx"

    if os.path.isdir(p):
        eou_p = os.path.join(p, eou_name)
        if not os.path.isfile(eou_p):
            nested = os.path.join(p, subdir, eou_name)
            if os.path.isfile(nested):
                p = os.path.join(p, subdir)
                eou_p = nested
        dup_p = os.path.join(p, dup_name) if load_duplex else None
        return DuplexTurnNanoONNX(
            eou_p,
            dup_p if (dup_p and os.path.exists(dup_p)) else None,
            win_s=win_s,
            num_threads=num_threads,
        )

    if os.path.isfile(p):
        return DuplexTurnNanoONNX(p, None, win_s=win_s, num_threads=num_threads)

    if model_dir_or_file.count("/") == 1 and not model_dir_or_file.startswith((".", "/", "~")):
        eou_p, dup_p = _hf_download_nano(
            model_dir_or_file,
            eou_name=eou_name,
            dup_name=dup_name,
            subdir=subdir,
            revision=revision,
            load_duplex=load_duplex,
        )
        return DuplexTurnNanoONNX(eou_p, dup_p, win_s=win_s, num_threads=num_threads)

    raise FileNotFoundError(f"DuplexTurn-Nano ONNX path not found: {p}")
