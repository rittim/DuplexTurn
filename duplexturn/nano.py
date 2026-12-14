"""Standalone CPU-Native ONNX Runtime for DuplexTurn-Nano (~22.9M, ~21-24 MB INT8 ONNX).

Zero PyTorch or `transformers` dependency required at runtime — only `numpy` and `onnxruntime`.
Works standalone via `load_nano_onnx(...)`, with `StreamingTurnDetector` (pure CPU), and with the
zero-PyTorch Pipecat drop-in analyzer `duplexturn.plugins.pipecat_nano.DuplexTurnNanoTurnAnalyzer`.
Also works directly with `DuplexTurnPipecatProcessor` and `DuplexTurnLiveKitDetector` on pure CPU
(zero PyTorch required when passing a Nano ONNX path or `DuplexTurnNanoONNX` instance).
"""
from __future__ import annotations

import math, os
import numpy as np
import onnxruntime as ort

SR = 16_000
WHISPER_N_FFT = 400
WHISPER_HOP = 160
WHISPER_MELS = 80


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
    """Compute (80, int(win_s*100)) Whisper log-mel for 16 kHz float32 audio (left-padded)."""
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


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


class DuplexTurnNanoONNX:
    """Pure CPU ONNX Runtime wrapper for DuplexTurn-Nano (EoU-only or full 2-channel Echo-Proof Duplex + VAP)."""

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

    def predict(
        self,
        user_wav: np.ndarray,
        agent_wav: np.ndarray | None = None,
        agent_context: str = "",
    ) -> dict[str, np.ndarray]:
        """Run one forward pass (1-ch EoU fast path when agent_wav is None; 2-ch duplex when agent_wav is provided)."""
        u_mel = whisper_log_mel(user_wav, self.win_s)[None, :, :]
        if agent_wav is not None and self.duplex_sess is not None:
            a_mel = whisper_log_mel(agent_wav, self.win_s)[None, :, :]
            e_lg, b_lg, v_lg = self.duplex_sess.run(None, {"u_mel": u_mel, "a_mel": a_mel})
            return {
                "eou": _softmax(e_lg[0]),
                "bargein": _softmax(b_lg[0]),
                "vap": _softmax(v_lg[0]),
            }
        # Fast 1-channel EoU path (~10.3 ms INT8 on 4 ORT CPU threads)
        e_lg = self.eou_sess.run(None, {"mel": u_mel})[0]
        return {
            "eou": _softmax(e_lg[0]),
            "bargein": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "vap": None,
        }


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
