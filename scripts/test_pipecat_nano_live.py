"""Live end-to-end test of DuplexTurnNanoTurnAnalyzer inside real Pipecat 1.18.0 (ZERO PyTorch!).

Verifies:
  1. `torch` and `transformers` are explicitly blocked (`sys.modules[...] = None`)
  2. `DuplexTurnNanoTurnAnalyzer` subclasses Pipecat's `BaseSmartTurn` (same base as `LocalSmartTurnAnalyzerV3`)
  3. Works at both 16 kHz and 48 kHz via `append_audio(...)` + `await analyze_end_of_turn()`
  4. Slots cleanly into Pipecat's `TurnAnalyzerUserTurnStopStrategy`
  5. `StreamingTurnDetector(load_nano_onnx(...))` runs end-to-end on pure CPU (6 s window, zero PyTorch)
  6. `predict_bargein(...)` runs 2-channel echo-proof duplex + 256-class VAP on CPU
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Hard-block PyTorch & transformers to guarantee pure-CPU execution
sys.modules["torch"] = None  # type: ignore
sys.modules["transformers"] = None  # type: ignore
sys.modules["scipy"] = None  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (
    TurnAnalyzerUserTurnStopStrategy,
)

from duplexturn import StreamingTurnDetector, load_nano_onnx
from duplexturn.plugins.pipecat_nano import DuplexTurnNanoTurnAnalyzer


async def main() -> None:
    onnx_dir = str(ROOT / "weights/duplexturn-nano/onnx")
    analyzer = DuplexTurnNanoTurnAnalyzer(onnx_dir, quantized=True, cpu_count=4)
    assert isinstance(analyzer, BaseSmartTurn)

    # 1. Verify drop-in compatibility with Pipecat's TurnAnalyzerUserTurnStopStrategy
    strategy = TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)
    assert strategy._turn_analyzer is analyzer

    # 2. Drive real append_audio + analyze_end_of_turn at 16 kHz and 48 kHz
    rng = np.random.default_rng(42)
    for sr in (16000, 48000):
        analyzer.clear()
        analyzer.set_sample_rate(sr)
        chunk_len = int(sr * 0.02)  # 20 ms chunks
        # Feed 0.6 s of speech-like audio + 0.3 s of silence
        for i in range(30):
            pcm = (rng.normal(0, 0.08, chunk_len).clip(-1, 1) * 32767).astype(np.int16).tobytes()
            analyzer.append_audio(pcm, is_speech=True)
        for i in range(15):
            pcm = np.zeros(chunk_len, dtype=np.int16).tobytes()
            analyzer.append_audio(pcm, is_speech=False)
        state, metrics = await analyzer.analyze_end_of_turn()
        assert state in (EndOfTurnState.COMPLETE, EndOfTurnState.INCOMPLETE)
        assert metrics is not None and 0.0 <= metrics.probability <= 1.0
        print(
            f"[PASS] Pipecat {sr} Hz: state={state.name}, p={metrics.probability:.4f}, "
            f"e2e={metrics.e2e_processing_time_ms:.2f} ms"
        )

    # 3. Verify 2-ch echo-proof barge-in + 256-class VAP helper
    u = rng.normal(0, 0.05, 96000).astype(np.float32)
    a = rng.normal(0, 0.05, 96000).astype(np.float32)
    bout = analyzer.predict_bargein(u, a)
    assert bout["bargein"].shape == (3,) and abs(float(bout["bargein"].sum()) - 1.0) < 1e-4
    assert bout["vap"].shape == (256,) and abs(float(bout["vap"].sum()) - 1.0) < 1e-4
    print(f"[PASS] Duplex barge-in + VAP helper: p_int={bout['bargein'][2]:.4f}")

    # 4. Verify StreamingTurnDetector works with DuplexTurn-Nano on pure CPU (zero PyTorch)
    nano = load_nano_onnx(onnx_dir, quantized=True, num_threads=4)
    det = StreamingTurnDetector(nano)
    assert det.win_samples == 96000
    det.reset_turn()
    assert det.tick().action == "WAIT"  # empty buffer stays WAIT
    det.push_audio(rng.normal(0, 0.05, 16000).astype(np.float32))
    pred = det.tick()
    assert 0.0 <= pred.p_complete <= 1.0 and pred.latency_ms > 0
    print(f"[PASS] Pure-CPU StreamingTurnDetector(Nano): action={pred.action}, p_comp={pred.p_complete:.4f}, {pred.latency_ms:.2f} ms")

    await analyzer.cleanup()
    await test_full_duplex_plugins_zero_torch()
    print("ALL ZERO-PYTORCH PIPECAT NANO TESTS PASSED")



async def test_full_duplex_plugins_zero_torch() -> None:
    """Verify DuplexTurnPipecatProcessor (real Pipeline) and DuplexTurnLiveKitDetector run Nano with ZERO PyTorch or SciPy."""
    from pipecat.frames.frames import BotStoppedSpeakingFrame, EndFrame, InputAudioRawFrame, TTSAudioRawFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineTask

    from duplexturn.plugins.livekit_plugin import DuplexTurnLiveKitDetector
    from duplexturn.plugins.pipecat_plugin import DuplexTurnPipecatProcessor

    onnx_dir = str(ROOT / "weights/duplexturn-nano/onnx")
    preds = []
    proc = DuplexTurnPipecatProcessor(model_path=onnx_dir, on_prediction=preds.append)
    assert proc.streamer.win_samples == 96000
    task = PipelineTask(Pipeline([proc]))
    runner = PipelineRunner(handle_sigint=False)

    rng = np.random.default_rng(123)
    tts_pcm = (rng.normal(0, 0.05, 4800).clip(-1, 1) * 32767).astype(np.int16).tobytes()
    mic_pcm = (rng.normal(0, 0.05, 9600).clip(-1, 1) * 32767).astype(np.int16).tobytes()  # 48k stereo

    async def drive():
        await task.queue_frames([
            TTSAudioRawFrame(audio=tts_pcm, sample_rate=24000, num_channels=1),
            InputAudioRawFrame(audio=mic_pcm, sample_rate=48000, num_channels=2),
            BotStoppedSpeakingFrame(),
            InputAudioRawFrame(audio=mic_pcm, sample_rate=48000, num_channels=2),
            EndFrame(),
        ])

    await asyncio.gather(runner.run(task), drive())
    assert len(preds) >= 2
    print(f"[PASS] DuplexTurnPipecatProcessor(Nano, zero PyTorch!): {len(preds)} live Pipeline ticks")

    lk = DuplexTurnLiveKitDetector(model_path=onnx_dir)
    p_eou = lk.predict_end_of_turn(rng.normal(0, 0.05, 16000).astype(np.float32))
    step_pred = lk.step(rng.normal(0, 0.05, 1280).astype(np.float32), rng.normal(0, 0.05, 1280).astype(np.float32), agent_speaking=True)
    assert 0.0 <= p_eou <= 1.0 and step_pred.action in ("WAIT", "BACKCHANNEL", "BARGE_IN")
    print(f"[PASS] DuplexTurnLiveKitDetector(Nano, zero PyTorch!): p_eou={p_eou:.4f}, duplex_action={step_pred.action}")


if __name__ == "__main__":
    asyncio.run(main())
