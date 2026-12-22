"""Pipecat FrameProcessor for DuplexTurn (tested live against pipecat-ai 1.18.0).

Routes `InputAudioRawFrame` (user audio) and `OutputAudioRawFrame` / `TTSAudioRawFrame` (agent
audio) separately, resamples non-16 kHz / multi-channel frames to 16 kHz mono, and slices both
buffers in native model ticks (40 ms / 640 samples on Nano v2.1; 80 ms / 1,280 samples on v2.0/GPU).

State lifecycle:
- `OutputAudioRawFrame` / `TTSAudioRawFrame`: appends agent audio to `_agent_buf` (FIFO) and sets
  `agent_speaking=True`. (Note: `TTSAudioRawFrame` typically arrives faster than real-time
  playback, so for playback-aligned 2-channel barge-in, prefer transport-paced
  `OutputAudioRawFrame` or call `feed_agent_pcm16(...)` from your playback sink.)
- `TTSTextFrame`: accumulates the agent's spoken text for `agent_context`.
- `BotStoppedSpeakingFrame`: clears `agent_speaking=False`, flushes `_agent_buf`, and calls
  `reset_turn(last_assistant_text)` so end-of-turn detection starts fresh for the user's reply.
- `BARGE_IN`: clears `agent_speaking=False`, flushes `_agent_buf`, and pushes
  `InterruptionWorkerFrame()` UPSTREAM so Pipecat's `PipelineTask` broadcasts `InterruptionFrame()`
  downstream to LLM, TTS, AND downstream output transport.
- `CANCEL_PREFILL`: pushes `UserTurnResponseCancelFrame()` downstream (when available in Pipecat).
"""
from __future__ import annotations

from math import gcd
from typing import Any, Callable
import numpy as np
import os
try:
    from scipy.signal import resample_poly
except ImportError:
    resample_poly = None

try:
    from pipecat_resampler import Resampler as _PipecatResampler
except ImportError:
    _PipecatResampler = None

_RESAMPLERS: dict[int, Any] = {}

from ..core import SR, TurnPrediction, TwoStageTrigger
from ..streaming import StreamingTurnDetector

try:
    from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
    from pipecat.frames.frames import (
        InputAudioRawFrame,
        OutputAudioRawFrame,
    )
    try:
        from pipecat.frames.frames import InterruptionWorkerFrame as _InterruptPushFrame
    except ImportError:
        try:
            from pipecat.frames.frames import InterruptionTaskFrame as _InterruptPushFrame  # type: ignore
        except ImportError:
            from pipecat.frames.frames import StartInterruptionFrame as _InterruptPushFrame  # type: ignore
    try:
        from pipecat.frames.frames import UserTurnResponseCancelFrame
    except ImportError:
        UserTurnResponseCancelFrame = None  # type: ignore
    try:
        from pipecat.frames.frames import TTSAudioRawFrame
    except ImportError:
        TTSAudioRawFrame = OutputAudioRawFrame  # type: ignore
    try:
        from pipecat.frames.frames import BotStoppedSpeakingFrame
    except ImportError:
        BotStoppedSpeakingFrame = ()  # type: ignore
    try:
        from pipecat.frames.frames import TTSTextFrame
    except ImportError:
        TTSTextFrame = ()  # type: ignore
    HAS_PIPECAT = True
except ImportError:
    FrameProcessor = object  # type: ignore
    FrameDirection = object  # type: ignore
    InputAudioRawFrame = ()  # type: ignore
    OutputAudioRawFrame = ()  # type: ignore
    TTSAudioRawFrame = ()  # type: ignore
    BotStoppedSpeakingFrame = ()  # type: ignore
    TTSTextFrame = ()  # type: ignore
    _InterruptPushFrame = None  # type: ignore
    UserTurnResponseCancelFrame = None  # type: ignore
    HAS_PIPECAT = False


def _pcm16_to_16k_mono(pcm16_bytes: bytes, sample_rate: int = SR, num_channels: int = 1) -> np.ndarray:
    x = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if num_channels > 1 and len(x) >= num_channels:
        n = (len(x) // num_channels) * num_channels
        x = x[:n].reshape(-1, num_channels).mean(axis=1)
    if sample_rate != SR and len(x) > 0:
        sr_in = int(sample_rate)
        if _PipecatResampler is not None:
            rs = _RESAMPLERS.get(sr_in)
            if rs is None:
                rs = _RESAMPLERS[sr_in] = _PipecatResampler(sr_in, int(SR))
            pcm_i16 = np.clip(np.rint(x * 32768.0), -32768, 32767).astype(np.int16)
            x = np.frombuffer(rs.resample(pcm_i16), dtype=np.int16).astype(np.float32) / 32768.0
        elif resample_poly is not None:
            g = gcd(int(SR), sr_in)
            x = resample_poly(x, int(SR) // g, sr_in // g).astype(np.float32)
        else:
            n_out = max(1, int(round(len(x) * (float(SR) / float(sr_in)))))
            x = np.interp(
                np.linspace(0.0, 1.0, n_out, endpoint=False),
                np.linspace(0.0, 1.0, len(x), endpoint=False),
                x,
            ).astype(np.float32)
    return x


class DuplexTurnPipecatProcessor(FrameProcessor):  # type: ignore
    """Streaming Pipecat FrameProcessor running DuplexTurn at the model's native tick (40 ms Nano v2.1, 80 ms GPU/v2.0)."""

    TICK_SAMPLES = int(0.08 * SR)  # fallback default; overridden per instance from model.tick_samples

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        compile_lm: bool = False,
        model: Any = None,
        nano: bool = False,
        tier: str = "large",
        revision: str | None = None,
        on_prefill: Callable[[TurnPrediction], None] | None = None,
        on_commit: Callable[[TurnPrediction], None] | None = None,
        on_cancel_prefill: Callable[[TurnPrediction], None] | None = None,
        on_barge_in: Callable[[TurnPrediction], None] | None = None,
        on_prediction: Callable[[TurnPrediction], None] | None = None,
        **trigger_kwargs,
    ):
        if HAS_PIPECAT:
            super().__init__()
        if model is not None:
            self.model = model
        elif model_path is not None:
            mp = os.path.expanduser(model_path)
            if nano or mp.endswith(".onnx") or (os.path.isdir(mp) and any(f.endswith(".onnx") for f in os.listdir(mp))):
                from ..nano import load_nano_onnx
                self.model = load_nano_onnx(model_path, revision=revision)
            elif str(tier).lower() == "ultra" or mp.endswith("adapter.safetensors"):
                from ..ultra import load_ultra_model
                self.model = load_ultra_model(model_path, device=device, revision=revision)
            else:
                from ..model import load_model
                self.model = load_model(model_path, device=device, compile_lm=compile_lm, tier=tier, revision=revision)
        else:
            raise ValueError("Provide either model_path or a loaded model instance")
        self.TICK_SAMPLES = int(getattr(self.model, "tick_samples", int(0.08 * SR)))
        trigger_kwargs.setdefault("tick_ms", float(getattr(self.model, "tick_ms", 80.0)))
        trigger_kwargs.setdefault("interrupt_thr", float(getattr(self.model, "default_interrupt_thr", 0.75)))
        self.streamer = StreamingTurnDetector(self.model, trigger=TwoStageTrigger(**trigger_kwargs))
        self.on_prefill = on_prefill
        self.on_commit = on_commit
        self.on_cancel_prefill = on_cancel_prefill
        self.on_barge_in = on_barge_in
        self.on_prediction = on_prediction
        self._user_buf = np.zeros(0, dtype=np.float32)
        self._agent_buf = np.zeros(0, dtype=np.float32)
        self._last_assistant_text = ""
        self._assistant_turn_closed = True

    def set_agent_context(self, text: str) -> None:
        self._last_assistant_text = text
        self.streamer.set_agent_context(text)

    def clear_agent_speaking(self, reset_user_turn: bool = True) -> None:
        """Clear agent-speaking state, flush queued agent audio, and optionally reset for the next user turn."""
        self._agent_buf = np.zeros(0, dtype=np.float32)
        self.streamer.set_agent_speaking(False)
        self._assistant_turn_closed = True
        if reset_user_turn:
            self._user_buf = np.zeros(0, dtype=np.float32)
            self.streamer.reset_turn(agent_context=self._last_assistant_text, agent_speaking=False)

    def feed_agent_pcm16(
        self, agent_pcm16: bytes, sample_rate: int = SR, num_channels: int = 1
    ) -> None:
        a = _pcm16_to_16k_mono(agent_pcm16, sample_rate=sample_rate, num_channels=num_channels)
        if len(a) > 0:
            self._agent_buf = np.concatenate([self._agent_buf, a])

    def feed_pcm16(
        self,
        pcm16_bytes: bytes,
        agent_pcm16: bytes | None = None,
        agent_speaking: bool = False,
        sample_rate: int = SR,
        agent_sample_rate: int = SR,
        num_channels: int = 1,
        agent_num_channels: int = 1,
    ) -> list[TurnPrediction]:
        u = _pcm16_to_16k_mono(pcm16_bytes, sample_rate=sample_rate, num_channels=num_channels)
        if agent_pcm16:
            self.feed_agent_pcm16(
                agent_pcm16, sample_rate=agent_sample_rate, num_channels=agent_num_channels
            )
        self.streamer.set_agent_speaking(agent_speaking)
        self._user_buf = np.concatenate([self._user_buf, u])
        preds: list[TurnPrediction] = []
        while len(self._user_buf) >= self.TICK_SAMPLES:
            chunk = self._user_buf[: self.TICK_SAMPLES]
            self._user_buf = self._user_buf[self.TICK_SAMPLES :]
            a_chunk = None
            if self.streamer.agent_speaking:
                if len(self._agent_buf) >= self.TICK_SAMPLES:
                    a_chunk = self._agent_buf[: self.TICK_SAMPLES]
                    self._agent_buf = self._agent_buf[self.TICK_SAMPLES :]
                else:
                    a_chunk = np.zeros(self.TICK_SAMPLES, dtype=np.float32)
            self.streamer.push_audio(chunk, a_chunk)
            pred = self.streamer.tick()
            preds.append(pred)
            if self.on_prediction:
                self.on_prediction(pred)
            if pred.action == "PREFILL" and self.on_prefill:
                self.on_prefill(pred)
            elif pred.action == "COMMIT" and self.on_commit:
                self.on_commit(pred)
            elif pred.action == "CANCEL_PREFILL" and self.on_cancel_prefill:
                self.on_cancel_prefill(pred)
            elif pred.action == "BARGE_IN":
                self._agent_buf = np.zeros(0, dtype=np.float32)
                self.streamer.set_agent_speaking(False)
                self._assistant_turn_closed = True
                if self.on_barge_in:
                    self.on_barge_in(pred)
        return preds

    async def process_frame(self, frame, direction):
        if HAS_PIPECAT:
            await super().process_frame(frame, direction)
            sr = int(getattr(frame, "sample_rate", SR) or SR)
            ch = int(getattr(frame, "num_channels", 1) or 1)
            if TTSTextFrame and isinstance(frame, TTSTextFrame):
                txt = getattr(frame, "text", "")
                if txt:
                    if self._assistant_turn_closed:
                        self._last_assistant_text = txt.strip()
                        self._assistant_turn_closed = False
                    else:
                        self._last_assistant_text = (self._last_assistant_text + " " + txt).strip()
                    self.streamer.set_agent_context(self._last_assistant_text)
            elif BotStoppedSpeakingFrame and isinstance(frame, BotStoppedSpeakingFrame):
                self.clear_agent_speaking(reset_user_turn=True)
            elif isinstance(frame, (OutputAudioRawFrame, TTSAudioRawFrame)):
                self.feed_agent_pcm16(frame.audio, sample_rate=sr, num_channels=ch)
                self.streamer.set_agent_speaking(True)
            elif isinstance(frame, InputAudioRawFrame):
                preds = self.feed_pcm16(
                    frame.audio,
                    agent_speaking=self.streamer.agent_speaking,
                    sample_rate=sr,
                    num_channels=ch,
                )
                for p in preds:
                    if p.action == "BARGE_IN" and _InterruptPushFrame is not None:
                        await self.push_frame(_InterruptPushFrame(), FrameDirection.UPSTREAM)
                    elif p.action == "CANCEL_PREFILL" and UserTurnResponseCancelFrame is not None:
                        await self.push_frame(UserTurnResponseCancelFrame(), FrameDirection.DOWNSTREAM)
            await self.push_frame(frame, direction)
