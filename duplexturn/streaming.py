"""DuplexTurn Streaming Runtime: KV-cached streaming (Nano v2) + unpadded GPU windows + TwoStageTrigger.

Pure-NumPy / zero-PyTorch runtime that works with all four DuplexTurn tiers:
  - `DuplexTurn-Nano v2` (`DuplexTurnNanoONNX`, 40 ms O(1) KV-cached Hybrid streaming on CPU, ~1.30 ms EoU / ~1.57 ms Duplex isolated at 4t; ~1.43 / ~1.73 ms dual-graph)
  - `DuplexTurn-Nano v2.0` / `v1.0` (auto-detected)
  - `DuplexTurn-Large v2` / `DuplexTurn-Small v2` (`DuplexTurnModel`, 40 ms unpadded growing min(t, 6 s) Echo-JEPA duplex + 8 s EoU)
  - `DuplexTurn-Ultra` (`DuplexTurnUltraModel`, 80 ms real-time streaming over 50 Hz EchoJEPA-Voxtral-4B)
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

_ACTION_PRIORITY = {
    "BARGE_IN": 5,
    "COMMIT": 4,
    "PREFILL": 3,
    "CANCEL_PREFILL": 2,
    "BACKCHANNEL": 1,
    "WAIT": 0,
}


class StreamingTurnDetector:
    def __init__(
        self,
        model: Any,
        trigger: TwoStageTrigger | None = None,
        min_speech_rms: float = 1e-3,
    ):
        self.model = model
        self._is_v2 = bool(getattr(model, "is_streaming_v2", False))
        default_tick_ms = float(getattr(model, "tick_ms", 80.0))
        default_int_thr = float(getattr(model, "default_interrupt_thr", 0.75))
        self.trigger = trigger or TwoStageTrigger(interrupt_thr=default_int_thr, tick_ms=default_tick_ms)
        self.min_speech_rms = float(min_speech_rms)
        self.win_s = float(getattr(model, "win_s", WINDOW_S))
        self.win_samples = int(round(self.win_s * SR))
        self.duplex_win_samples = int(round(float(getattr(model, "duplex_win_s", 6.0)) * SR))
        self._prefer_unpadded_duplex = bool(getattr(model, "prefer_unpadded_duplex", False))
        self.user_ring = np.zeros(self.win_samples, dtype=np.float32)
        self.agent_ring = np.zeros(self.win_samples, dtype=np.float32)
        self._user_len = 0
        self._agent_len = 0
        self._samples_since_tick = 0
        self.agent_context = ""
        self.agent_speaking = False
        self._has_agent_audio = False
        self._turn_has_speech = False
        self._stream_state = model.create_stream_state() if self._is_v2 else None

    def reset_turn(self, agent_context: str = "", agent_speaking: bool = False) -> None:
        self.user_ring.fill(0.0)
        self.agent_ring.fill(0.0)
        self._user_len = 0
        self._agent_len = 0
        self._samples_since_tick = 0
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
            # uncancelled user voice alongside a fresh agent stream during barge-in.
            self.user_ring.fill(0.0)
            self.agent_ring.fill(0.0)
            self._user_len = 0
            self._agent_len = 0
            self._samples_since_tick = 0
            self._has_agent_audio = False
            self.trigger.reset()
            if self._stream_state is not None:
                self._stream_state.reset()

    def push_audio(self, user_chunk: np.ndarray, agent_chunk: np.ndarray | None = None) -> None:
        """Append new 16 kHz float32 PCM samples (e.g., 40 ms = 640, 80 ms = 1,280, or 100 ms = 1,600 samples)."""
        w = self.win_samples
        u = np.asarray(user_chunk, dtype=np.float32).reshape(-1)
        n = len(u)
        if n > 0:
            if float(np.sqrt(np.mean(u * u))) >= self.min_speech_rms:
                self._turn_has_speech = True
            self._user_len = min(w, self._user_len + n)
            self._samples_since_tick += n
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
                self._agent_len = min(w, self._agent_len + m)
                if m >= w:
                    self.agent_ring[:] = a[-w:]
                else:
                    self.agent_ring[:-m] = self.agent_ring[m:]
                    self.agent_ring[-m:] = a
                if self._stream_state is not None:
                    pa = self._stream_state.a_pending
                    self._stream_state.a_pending = np.concatenate([pa, a]) if len(pa) else a.copy()

    def tick(self) -> TurnPrediction:
        """Advance the detector by newly pushed audio.

        For KV-cached Nano v2.1/v2.0, evaluates every complete 40 ms / 80 ms tick produced since the last
        call so pushing larger chunks (e.g. 80 ms or 100 ms) never drops intermediate ticks.
        For GPU v2.1 models, feeds unpadded growing windows `min(t, 6 s)` during `agent_speaking=True`.
        """
        t0 = time.perf_counter()
        use_two = bool(self.agent_speaking and self._has_agent_audio)
        pushed_ms = (self._samples_since_tick * 1000.0 / SR) if self._samples_since_tick > 0 else self.trigger.tick_ms
        self._samples_since_tick = 0

        if self._stream_state is not None:
            tick_ms = float(getattr(self.model, "tick_ms", 40.0))
            if hasattr(self.model, "step_stream_ticks"):
                outs = self.model.step_stream_ticks(self._stream_state, None, None, use_duplex=use_two)
            else:
                outs = [self.model.step_stream(self._stream_state, None, None, use_duplex=use_two)]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not outs:
                # Not enough audio for a full tick yet; return neutral WAIT without advancing trigger counters.
                last = self._stream_state.last_out
                return TurnPrediction(
                    action="WAIT",
                    p_complete=float(last["eou"][0]),
                    p_incomplete_hold=float(last["eou"][1]),
                    p_filler_hesitation=float(last["eou"][2]),
                    p_no_user=float(last["bargein"][0]),
                    p_backchannel=float(last["bargein"][1]),
                    p_true_interrupt=float(last["bargein"][2]),
                    p_shift_200ms=None,
                    p_overlap_200ms=None,
                    p_self_bins=[],
                    p_other_bins=[],
                    latency_ms=round(dt_ms, 2),
                )
            per_tick_ms = dt_ms / len(outs)
            best_pred: TurnPrediction | None = None
            for out in outs:
                pred = self.trigger.step(
                    out["eou"],
                    out["bargein"],
                    out["vap"],
                    agent_speaking=self.agent_speaking,
                    has_user_speech=self._turn_has_speech,
                    latency_ms=per_tick_ms,
                    tick_ms=tick_ms,
                )
                if best_pred is None or _ACTION_PRIORITY[pred.action] >= _ACTION_PRIORITY[best_pred.action]:
                    best_pred = pred
            assert best_pred is not None
            return best_pred

        # GPU or v1 rolling-window models
        if use_two and self._prefer_unpadded_duplex:
            L = min(self._user_len, self._agent_len, self.duplex_win_samples)
            if L < 1280:
                out = {
                    "eou": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                    "bargein": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    "vap": None,
                }
            else:
                u_win = self.user_ring[-L:]
                a_win = self.agent_ring[-L:]
                if hasattr(self.model, "predict_duplex"):
                    out = self.model.predict_duplex(u_win, a_win)
                else:
                    out = self.model.predict(u_win, a_win, self.agent_context)
        else:
            u_in = self.user_ring[-self._user_len :] if (self._prefer_unpadded_duplex and self._user_len > 0) else self.user_ring
            oth = self.agent_ring if use_two else None
            out = self.model.predict(u_in, oth, self.agent_context)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return self.trigger.step(
            out["eou"],
            out["bargein"],
            out["vap"],
            agent_speaking=self.agent_speaking,
            has_user_speech=self._turn_has_speech,
            latency_ms=dt_ms,
            tick_ms=pushed_ms,
        )
