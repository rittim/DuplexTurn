"""Frame-flow test (stub model) plus real-weights smoke test inside Pipecat 1.18.0 Pipeline + PipelineTask for DuplexTurnPipecatProcessor.

Supports two modes:
  1. Default (no --model): Deterministic stub model verifying every frame & state transition inside
     a real Pipecat 1.18.0 Pipeline + PipelineTask (upstream InterruptionWorkerFrame -> downstream
     InterruptionFrame delivery, BotStoppedSpeakingFrame turn reset, PREFILL -> COMMIT).
  2. Real weights (--model weights/duplexturn-large/model.safetensors): Runs actual DuplexTurn GPU
     inference inside a real Pipecat 1.18.0 Pipeline on 24 kHz TTS + 48 kHz stereo user audio frames.
"""
from __future__ import annotations

import argparse, asyncio, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TTSTextFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
)
from duplexturn.plugins.pipecat_plugin import DuplexTurnPipecatProcessor


class DummyModel:
    """Deterministic stub model for fast CPU verification of all Pipecat state transitions."""

    def __init__(self):
        self.mode = "barge_in"
        self.calls = []

    def predict(self, user_audio, agent_audio=None, agent_context=""):
        self.calls.append((agent_audio is not None, agent_context))
        vap = np.full(256, 1.0 / 256.0, dtype=np.float32)
        if self.mode == "barge_in":
            return {"eou": np.array([0.1, 0.8, 0.1], np.float32), "bargein": np.array([0.05, 0.05, 0.90], np.float32), "vap": vap}
        elif self.mode == "prefill":
            return {"eou": np.array([0.75, 0.20, 0.05], np.float32), "bargein": np.array([0.9, 0.05, 0.05], np.float32), "vap": vap}
        else:
            return {"eou": np.array([0.95, 0.03, 0.02], np.float32), "bargein": np.array([0.9, 0.05, 0.05], np.float32), "vap": vap}


class SinkCollector(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.downstream_interruptions = 0

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self.downstream_interruptions += 1
        await self.push_frame(frame, direction)


async def run_stub_test():
    dummy = DummyModel()
    events = []
    proc = DuplexTurnPipecatProcessor(model=dummy, on_prediction=lambda p: events.append(p.action))
    sink = SinkCollector()
    pipeline = Pipeline([proc, sink])
    task = PipelineTask(pipeline)
    runner = PipelineRunner(handle_sigint=False)

    async def driver():
        try:
            await asyncio.sleep(0.05)
            tts_pcm = (np.ones(1920, dtype=np.int16) * 2000).tobytes()
            await task.queue_frames([
                TTSTextFrame(aggregated_by="sentence", text="Your appointment is confirmed for Tuesday."),
                OutputAudioRawFrame(audio=tts_pcm, sample_rate=24000, num_channels=1),
            ])
            await asyncio.sleep(0.05)
            user_pcm = (np.ones(3840 * 2, dtype=np.int16) * 3000).tobytes()
            await task.queue_frames([InputAudioRawFrame(audio=user_pcm, sample_rate=48000, num_channels=2)])
            await asyncio.sleep(0.10)
            assert "BARGE_IN" in events, f"Expected BARGE_IN, got {events}"
            assert sink.downstream_interruptions >= 1, "Downstream InterruptionFrame not delivered!"
            assert dummy.calls[0][0] is True, "Barge-in did not pass 2-channel agent audio!"

            await task.queue_frames([BotStoppedSpeakingFrame()])
            await asyncio.sleep(0.05)
            dummy.mode = "prefill"
            await task.queue_frames([InputAudioRawFrame(audio=user_pcm, sample_rate=48000, num_channels=2)])
            await asyncio.sleep(0.05)
            dummy.mode = "commit"
            await task.queue_frames([InputAudioRawFrame(audio=user_pcm, sample_rate=48000, num_channels=2)])
            await asyncio.sleep(0.05)
            assert "PREFILL" in events and "COMMIT" in events, f"Expected PREFILL+COMMIT, got {events}"
            assert dummy.calls[-1][0] is False, "EoU should run 1-channel after BotStoppedSpeakingFrame!"
            assert "appointment" in dummy.calls[-1][1], f"Context lost: {dummy.calls[-1][1]!r}"
        finally:
            await task.queue_frames([EndFrame()])

    await asyncio.gather(runner.run(task), driver())
    print(f"PIPECAT 1.18.0 STUB STATE-MACHINE TEST: PASS | events={events} downstream_interruption={sink.downstream_interruptions>=1}")


async def run_real_model_test(model_path: str, device: str):
    from duplexturn.model import load_model
    model = load_model(model_path, device=device)
    preds = []
    proc = DuplexTurnPipecatProcessor(model=model, on_prediction=lambda p: preds.append(p))
    sink = SinkCollector()
    pipeline = Pipeline([proc, sink])
    task = PipelineTask(pipeline)
    runner = PipelineRunner(handle_sigint=False)

    async def driver():
        try:
            await asyncio.sleep(0.05)
            rng = np.random.default_rng(0)
            tts_pcm = (rng.standard_normal(1920) * 3000).clip(-32767, 32767).astype(np.int16).tobytes()
            user_pcm = (rng.standard_normal(3840 * 2) * 3000).clip(-32767, 32767).astype(np.int16).tobytes()
            await task.queue_frames([
                TTSTextFrame(aggregated_by="sentence", text="Could you confirm your zip code please?"),
                OutputAudioRawFrame(audio=tts_pcm, sample_rate=24000, num_channels=1),
            ])
            await asyncio.sleep(0.05)
            await task.queue_frames([InputAudioRawFrame(audio=user_pcm, sample_rate=48000, num_channels=2)])
            await asyncio.sleep(0.15)
            await task.queue_frames([BotStoppedSpeakingFrame()])
            await asyncio.sleep(0.05)
            await task.queue_frames([InputAudioRawFrame(audio=user_pcm, sample_rate=48000, num_channels=2)])
            await asyncio.sleep(0.15)
            assert len(preds) >= 2, f"Expected >=2 real predictions, got {len(preds)}"
        finally:
            await task.queue_frames([EndFrame()])

    await asyncio.gather(runner.run(task), driver())
    print(f"PIPECAT 1.18.0 REAL-MODEL SMOKE TEST: PASS | n_ticks={len(preds)} actions={[p.action for p in preds]} lats_ms={[p.latency_ms for p in preds]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="Optional path to real model.safetensors for GPU smoke test")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    asyncio.run(run_stub_test())
    if a.model:
        asyncio.run(run_real_model_test(a.model, a.device))


if __name__ == "__main__":
    main()
