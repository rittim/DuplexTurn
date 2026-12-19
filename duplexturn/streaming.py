"""DuplexTurn Streaming Runtime: KV-cached streaming (Nano v2.0) + rolling ring fallback + TwoStageTrigger.

Pure-NumPy / zero-PyTorch runtime that works with all three DuplexTurn tiers:
  - `DuplexTurn-Nano v2.0` (`DuplexTurnNanoONNX`, O(1) KV-cached Hybrid streaming on CPU, ~1.35 ms EoU / ~1.66 ms Duplex)
  - `DuplexTurn-Nano v1.0` (legacy rolling-window ONNX, auto-detected)
  - `DuplexTurn-Large` / `DuplexTurn-Small` (`DuplexTurnModel`, 8 s rolling window on GPU)
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from .core import (
    SR,
    WINDOW_S,
    TurnPrediction,
    TwoStageTrigger,
    norm_line,
)


class StreamingTurnDetector:
    def __init__(
        self,
        model: Any,
        trigger: TwoStageTrigger | None = None,
        min_speech_rms: float = 1e-3,
    ):
        self.model = model
        self.trigger = trigger or TwoStageTrigger()
        self.min_speech_rms = float(min_speech_rms)
        self.win_s = float(getattr(model, "win_s", WINDOW_S))
        self.win_samples = int(round(self.win_s * SR))
        self.user_ring = np.zeros(self.win_samples, dtype=np.float32)
        self.agent_ring = np.zeros(self.win_samples, dtype=np.float32)
        self.agent_context = ""
        self.agent_speaking = False
        self._has_agent_audio = False
        self._turn_has_speech = False
        self._is_v2 = bool(getattr(model, "is_streaming_v2", False))
        self._stream_state = model.create_stream_state() if self._is_v2 else None

    def reset_turn(self, agent_context: str = "", agent_speaking: bool = False) -> None:
        self.user_ring.fill(0.0)
        self.agent_ring.fill(0.0)
        self.agent_context = norm_line(agent_context)
        self.agent_speaking = agent_speaking
        self._has_agent_audio = False
        self._turn_has_speech = False
        self.trigger.reset()
        if self._stream_state is not None:
            self._stream_state.reset()

    def set_agent_context(self, text: str) -> None:
        self.agent_context = norm_line(text)

    def set_agent_speaking(self, speaking: bool) -> None:
        was_speaking = self.agent_speaking
        self.agent_speaking = bool(speaking)
        if self.agent_speaking and not was_speaking:
            # Clear stale user speech from the finished turn so it does not appear as
            # uncancelled user voice alongside a zero-padded agent stream during barge-in.
            self.user_ring.fill(0.0)
            self.agent_ring.fill(0.0)
            self._has_agent_audio = False
            self.trigger.reset()
            if self._stream_state is not None:
                self._stream_state.reset()

    def push_audio(self, user_chunk: np.ndarray, agent_chunk: np.ndarray | None = None) -> None:
        """Append new 16 kHz float32 PCM samples (e.g., 80 ms = 1,280 or 100 ms = 1,600 samples)."""
        w = self.win_samples
        u = np.asarray(user_chunk, dtype=np.float32).reshape(-1)
        n = len(u)
        if n > 0:
            if float(np.sqrt(np.mean(u * u))) >= self.min_speech_rms:
                self._turn_has_speech = True
            if n >= w:
                self.user_ring[:] = u[-w:]
            else:
                self.user_ring[:-n] = self.user_ring[n:]
                self.user_ring[-n:] = u
            if self._stream_state is not None:
                p = self._stream_state.u_pending
                self._stream_state.u_pending = np.concatenate([p, u]) if len(p) else u.copy()
        if agent_chunk is not None:
            a = np.asarray(agent_chunk, dtype=np.float32).reshape(-1)
            m = len(a)
            if m > 0:
                self._has_agent_audio = True
                if m >= w:
                    self.agent_ring[:] = a[-w:]
                else:
                    self.agent_ring[:-m] = self.agent_ring[m:]
                    self.agent_ring[-m:] = a
                if self._stream_state is not None:
                    pa = self._stream_state.a_pending
                    self._stream_state.a_pending = np.concatenate([pa, a]) if len(pa) else a.copy()

    def tick(self) -> TurnPrediction:
        """Advance the detector by newly pushed audio (KV-cached for Nano v2.0; rolling window for v1/GPU)."""
        t0 = time.perf_counter()
        use_two = bool(self.agent_speaking and self._has_agent_audio)
        if self._stream_state is not None:
            out = self.model.step_stream(self._stream_state, None, None, use_duplex=use_two)
        else:
            oth = self.agent_ring if use_two else None
            out = self.model.predict(self.user_ring, oth, self.agent_context)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return self.trigger.step(
            out["eou"],
            out["bargein"],
            out["vap"],
            agent_speaking=self.agent_speaking,
            has_user_speech=self._turn_has_speech,
            latency_ms=dt_ms,
        )
