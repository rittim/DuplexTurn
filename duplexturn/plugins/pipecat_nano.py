"""Zero-PyTorch Pipecat Drop-In Turn Analyzer for DuplexTurn-Nano (14 Languages, CPU ONNX).

Subclasses Pipecat's `BaseSmartTurn` (the exact same base class as `LocalSmartTurnAnalyzerV3`),
so switching an existing Pipecat pipeline from Smart Turn v3 to DuplexTurn-Nano is a 1-line swap:

    from duplexturn.plugins.pipecat_nano import DuplexTurnNanoTurnAnalyzer

    turn_analyzer = DuplexTurnNanoTurnAnalyzer(
        "neilonix88/DuplexTurn",
        revision="bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8",
        cpu_count=4,
    )
    # Or pass a local ONNX directory directly:
    # turn_analyzer = DuplexTurnNanoTurnAnalyzer("weights/duplexturn-nano/onnx", cpu_count=4)

Requires ONLY `pipecat-ai`, `numpy`, and `onnxruntime` (zero PyTorch or `transformers`).
On Nano v2.1/v2.0 KV-cached graphs, `_predict_endpoint` maintains incremental KV state across repeated
calls within the first 6.0 s of a turn (streaming only the newly arrived audio delta via `step_stream`);
once a turn exceeds 6.0 s and `BaseSmartTurn`'s rolling window slides, it replays the 6.0 s window cleanly.
`step_bargein(...)` provides incremental O(1) 2-channel barge-in.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn, SmartTurnParams

from duplexturn.nano import DuplexTurnNanoONNX, NanoStreamState, load_nano_onnx

try:
    from pipecat_resampler import Resampler as _PipecatResampler
except ImportError:
    _PipecatResampler = None

_MODEL_SAMPLE_RATE = 16000


class DuplexTurnNanoTurnAnalyzer(BaseSmartTurn):
    """Drop-in CPU ONNX replacement for Pipecat's `LocalSmartTurnAnalyzerV3` using DuplexTurn-Nano.

    Notes:
      - Input audio at 16 kHz or higher is recommended (8 kHz telephony audio is out of domain).
      - Uses incremental KV-cached `step_stream()` while the turn buffer is growing within the first
        6.0 s, avoiding repeated full-buffer replay; once a turn exceeds 6.0 s and the window slides,
        it replays the 6.0 s window cleanly.
      - Default `threshold=0.35` was calibrated on v1.0 dev data for Smart Turn-matched responsiveness;
        raise toward 0.50 for fewer cut-offs.
    """

    def __init__(
        self,
        model_path: str,
        *,
        quantized: bool = True,
        cpu_count: int = 4,
        threshold: float = 0.35,
        load_duplex: bool = True,
        subdir: str = "weights/duplexturn-nano/onnx",
        revision: str | None = None,
        params: SmartTurnParams | None = None,
        **kwargs: Any,
    ):
        if params is None:
            params = SmartTurnParams(max_duration_secs=6.0)
        super().__init__(params=params, **kwargs)
        self._threshold = float(threshold)
        self._resampler: Any = None
        self._nano: DuplexTurnNanoONNX = load_nano_onnx(
            model_path,
            quantized=quantized,
            win_s=6.0,
            num_threads=cpu_count,
            load_duplex=load_duplex,
            subdir=subdir,
            revision=revision,
        )
        self._eou_state: NanoStreamState | None = (
            self._nano.create_stream_state() if self._nano.is_streaming_v2 else None
        )
        self._duplex_state: NanoStreamState | None = (
            self._nano.create_stream_state() if self._nano.is_streaming_v2 else None
        )
        self._streamed_len: int = 0
        self._streamed_prefix: np.ndarray = np.zeros(0, dtype=np.float32)

    @property
    def nano(self) -> DuplexTurnNanoONNX:
        """Underlying pure-CPU `DuplexTurnNanoONNX` runtime."""
        return self._nano

    def _clear(self, *args: Any, **kwargs: Any) -> None:
        """Reset turn audio buffer and incremental KV caches (called by BaseSmartTurn on turn end)."""
        super_clear = getattr(super(), "_clear", None)
        if callable(super_clear):
            super_clear(*args, **kwargs)
        self.reset_stream_state()

    def clear(self) -> None:
        """Reset turn audio buffer and incremental KV caches."""
        super_clear = getattr(super(), "clear", None)
        if callable(super_clear):
            super_clear()
        self.reset_stream_state()

    def reset_stream_state(self) -> None:
        if self._eou_state is not None:
            self._eou_state.reset()
        if self._duplex_state is not None:
            self._duplex_state.reset()
        self._streamed_len = 0
        self._streamed_prefix = np.zeros(0, dtype=np.float32)

    def _resample_to_model_rate(self, audio_array: np.ndarray) -> np.ndarray:
        actual_rate = self._sample_rate or _MODEL_SAMPLE_RATE
        if actual_rate == _MODEL_SAMPLE_RATE:
            return np.asarray(audio_array, dtype=np.float32)

        if _PipecatResampler is not None:
            if self._resampler is None or self._resampler.in_rate != actual_rate:
                self._resampler = _PipecatResampler(actual_rate, _MODEL_SAMPLE_RATE)
            audio_int16 = np.clip(np.rint(audio_array * 32768.0), -32768, 32767).astype(np.int16)
            resampled = np.frombuffer(self._resampler.resample(audio_int16), dtype=np.int16)
            return resampled.astype(np.float32) / 32768.0

        n_out = max(1, int(round(len(audio_array) * (_MODEL_SAMPLE_RATE / float(actual_rate)))))
        x_old = np.linspace(0.0, 1.0, len(audio_array), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, audio_array).astype(np.float32)

    def _predict_endpoint(self, audio_array: np.ndarray) -> dict[str, Any]:
        """Predict end-of-turn probability incrementally via KV-cached `step_stream()` when available."""
        audio_16k = self._resample_to_model_rate(audio_array).reshape(-1)
        if not self._nano.is_streaming_v2 or self._eou_state is None:
            out = self._nano.predict(audio_16k, None)
        else:
            ts = self._nano.tick_samples
            n_max = int(round(self._nano.win_s * _MODEL_SAMPLE_RATE))
            # Trim leading pure digital zero-padding once at turn start
            nz = np.flatnonzero(np.abs(audio_16k) > 1e-6)
            u_clean = audio_16k[max(0, int(nz[0]) - 2560) :] if len(nz) > 0 else audio_16k
            # Only resume incrementally while BaseSmartTurn's rolling window is still strictly growing (< n_max)
            # AND the entire previously streamed prefix matches bit-exactly (immune to digital silence / window slide).
            window_growing = len(audio_16k) < n_max
            can_resume = (
                window_growing
                and self._streamed_len > 0
                and len(u_clean) > self._streamed_len
                and len(self._streamed_prefix) == self._streamed_len
                and np.array_equal(u_clean[: self._streamed_len], self._streamed_prefix)
            )
            if can_resume:
                delta = u_clean[self._streamed_len :]
                n_full = (len(delta) // ts) * ts
                if n_full > 0:
                    out = self._nano.step_stream(self._eou_state, delta[:n_full], None, use_duplex=False)
                    self._streamed_len += n_full
                    self._streamed_prefix = u_clean[: self._streamed_len].copy()
                else:
                    out = self._eou_state.last_out
            else:
                self._eou_state.reset()
                if not window_growing:
                    self._streamed_len = 0
                    self._streamed_prefix = np.zeros(0, dtype=np.float32)
                    out = self._nano.predict(audio_16k, None)
                else:
                    n_full = (len(u_clean) // ts) * ts
                    if n_full == 0:
                        u_pad = np.pad(u_clean, (ts - len(u_clean), 0))
                        out = self._nano.step_stream(self._eou_state, u_pad, None, use_duplex=False)
                        self._streamed_len = 0
                        self._streamed_prefix = np.zeros(0, dtype=np.float32)
                    else:
                        out = self._nano.step_stream(self._eou_state, u_clean[:n_full], None, use_duplex=False)
                        self._streamed_len = n_full
                        self._streamed_prefix = u_clean[:n_full].copy()

        probability = float(out["eou"][0])
        prediction = 1 if probability >= self._threshold else 0
        return {
            "prediction": prediction,
            "probability": probability,
        }

    def step_bargein(
        self,
        user_chunk_16k: np.ndarray,
        agent_chunk_16k: np.ndarray,
    ) -> dict[str, np.ndarray | None]:
        """Incremental O(1) 2-channel echo-proof barge-in + VAP step on 16 kHz audio chunks."""
        if not self._nano.is_streaming_v2 or self._duplex_state is None:
            return self._nano.predict(user_chunk_16k, agent_chunk_16k)
        return self._nano.step_stream(self._duplex_state, user_chunk_16k, agent_chunk_16k, use_duplex=True)

    def predict_bargein(
        self,
        user_audio_16k: np.ndarray,
        agent_audio_16k: np.ndarray,
    ) -> dict[str, np.ndarray | None]:
        """Stateless 2-channel echo-proof barge-in + 256-class VAP on aligned 16 kHz user & agent audio."""
        return self._nano.predict(user_audio_16k, agent_audio_16k)
