"""Zero-PyTorch Pipecat Drop-In Turn Analyzer for DuplexTurn-Nano (14 Languages, CPU ONNX).

Subclasses Pipecat's `BaseSmartTurn` (the exact same base class as `LocalSmartTurnAnalyzerV3`),
so switching an existing Pipecat pipeline from Smart Turn v3 to DuplexTurn-Nano is a 1-line swap:

    from duplexturn.plugins.pipecat_nano import DuplexTurnNanoTurnAnalyzer

    turn_analyzer = DuplexTurnNanoTurnAnalyzer("weights/duplexturn-nano/onnx", cpu_count=4)
    # Or auto-download from Hugging Face Hub:
    # turn_analyzer = DuplexTurnNanoTurnAnalyzer("<org>/<repo>", cpu_count=4)

Requires ONLY `pipecat-ai`, `numpy`, and `onnxruntime` (zero PyTorch or `transformers`).
When `load_duplex=True` (default when the duplex ONNX graph is present), `predict_bargein(...)`
also exposes DuplexTurn-Nano's 2-channel echo-proof barge-in + 256-class VAP on the same instance.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn, SmartTurnParams

from duplexturn.nano import DuplexTurnNanoONNX, load_nano_onnx

try:
    from pipecat_resampler import Resampler as _PipecatResampler
except ImportError:
    _PipecatResampler = None

_MODEL_SAMPLE_RATE = 16000


class DuplexTurnNanoTurnAnalyzer(BaseSmartTurn):
    """Drop-in CPU ONNX replacement for Pipecat's `LocalSmartTurnAnalyzerV3` using DuplexTurn-Nano.

    Notes:
      - Input audio at 16 kHz or higher is recommended (8 kHz telephony audio is out of domain).
      - Pipecat calls `analyze_end_of_turn` once at VAD stop (~0.2 s silence) with the full buffered
        turn audio and waits up to `stop_secs` (3 s) on INCOMPLETE. On Nano v2.0, stateless
        `_predict_endpoint` replays the clip in 80 ms ticks (up to ~100 ms on a full 6 s clip at 4t);
        for 1.33 ms per-tick incremental streaming use `DuplexTurnPipecatProcessor` or
        `StreamingTurnDetector`. Default `threshold=0.35` was calibrated on v1.0 dev data for Smart
        Turn-matched responsiveness; raise toward 0.50 for fewer cut-offs.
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

    @property
    def nano(self) -> DuplexTurnNanoONNX:
        """Underlying pure-CPU `DuplexTurnNanoONNX` runtime."""
        return self._nano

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

        # Pure-NumPy fallback if pipecat_resampler is unavailable
        n_out = max(1, int(round(len(audio_array) * (_MODEL_SAMPLE_RATE / float(actual_rate)))))
        x_old = np.linspace(0.0, 1.0, len(audio_array), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, audio_array).astype(np.float32)

    def _predict_endpoint(self, audio_array: np.ndarray) -> dict[str, Any]:
        """Predict end-of-turn probability using DuplexTurn-Nano 1-ch ONNX (6 s window, 16 kHz)."""
        audio_16k = self._resample_to_model_rate(audio_array)
        out = self._nano.predict(audio_16k, None)
        probability = float(out["eou"][0])
        prediction = 1 if probability >= self._threshold else 0
        return {
            "prediction": prediction,
            "probability": probability,
        }

    def predict_bargein(
        self,
        user_audio_16k: np.ndarray,
        agent_audio_16k: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Run 2-channel echo-proof barge-in + 256-class VAP on aligned 16 kHz user & agent audio."""
        return self._nano.predict(user_audio_16k, agent_audio_16k)
