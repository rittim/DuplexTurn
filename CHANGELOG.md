# Changelog

All notable changes to `duplexturn` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-19

### Added
- **DuplexTurn-Nano v2.0 (`NanoHybridBidiJEPA` + LeJEPA + 480 ms Action-Conditioned Echo-JEPA):**
  - **7.6x faster CPU EoU / 7.7x faster CPU Duplex:** Hybrid 4-layer KV-cached chunk-causal 50 Hz ALiBi Whisper encoder + 4:1 temporal bridge to 75 chunk tokens (12.5 Hz, full 6.0 s window) + 2 full bidirectional Whisper layers. Runs in **`1.35 ms` p50** (1-ch EoU) and **`1.66 ms` p50** (2-ch Duplex + 256-class VAP) per 80 ms tick on 4 CPU threads (Ryzen 7 9800X3D, ORT 1.31.1), and `3.48 ms` / `3.88 ms` on a single CPU thread (`5.0x` faster than Smart Turn v3.2's `6.70 ms`).
  - **Stronger real-speech & multilingual accuracy:** As-shipped INT8 ONNX streaming reaches **`19.33%` `c300` / `7.38%` `c600`** across 14 `eot-bench v1.1` configs (beating v1.0 Nano's `19.45%` and cutting Smart Turn v3.2's `35.93%` nearly in half), **`23.96% / 10.52%`** across all 2,288 English v1.1 turns (down from `24.79% / 10.66%`), **`33.64% / 14.71%`** on `en_short` (beating both v1.0 Nano `36.03% / 17.28%` and VoxTurn v1 `35.66% / 21.14%`), and **`0.9477` 14L / `0.8822` unseen-9L / `0.9220` 23L AUC** on `smart-turn-v3.2-test` (`+1.06` INT8 AUC points over v1.0 Nano; PyTorch `0.9503 / 0.8853 / 0.9249`).
  - **2.1x faster real-echo barge-in + harsh OOD echo immunity:** Stage-2 480 ms Action-Conditioned Echo-JEPA (frozen Stage-1 backbone, `max |Δp_eou| == 0.0`) achieves `0.9960` AUC on `AEC-Challenge blind_test_set` (`8/400` false alarms, `387/400` doubletalk caught at `0.65`), **`0.9724` AUC** on unseen harsh multi-tap + nonlinear-clipping OOD echo (`+5.7` points over v1.0 Nano's `0.9153`), and **`760 ms` median real-echo barge-in latency** across 80 unseen rooms (vs `1,600 ms` for v1.0 Nano).
- **O(1) KV-cached streaming API (`NanoStreamState`, `causal_peak_mel_chunk`, `DuplexTurnNanoONNX.step_stream`):** `StreamingTurnDetector` automatically detects v2.0 KV-cached ONNX graphs and streams arbitrary audio chunk sizes incrementally while staying 100% backward-compatible with v1.0 ONNX files.
- **Updated browser WASM demo (`demo/browser.html`):** Auto-detects v2.0 KV-cached ONNX graphs for ~5x faster live in-browser inference.

## [1.0.0] - 2026-12-14

### Added
- **DuplexTurn-Nano (22.9M):** Standalone CPU-native INT8 ONNX exports (`21.0 MB` 1-ch EoU, `23.8 MB` 2-ch Echo-Proof Barge-In + 256-class VAP) running in ~10.3 ms (1-ch) / ~12.8 ms (2-ch) on 4 CPU threads with zero PyTorch dependency (`numpy` + `onnxruntime` only).
- **DuplexTurn-Small (0.6B) & DuplexTurn-Large (1.7B):** Apache-2.0 GPU models (`Qwen3-ASR` backbones + frozen-backbone `DuplexAdapter`) with zero EoU interference (`max |Δp_eou| == 0.0`).
- **Pipecat integrations** (tested with `pipecat-ai 1.18.0`):
  - `DuplexTurnNanoTurnAnalyzer`: zero-PyTorch drop-in subclass of `BaseSmartTurn` replacing `LocalSmartTurnAnalyzerV3`, with optional 2-channel `predict_bargein(...)`.
  - `DuplexTurnPipecatProcessor`: streaming 80 ms full-duplex `FrameProcessor` supporting all three tiers with multi-tick barge-in confirmation (`bargein_confirm_ticks`, `require_int_gt_bc`).
  - Single-file foundational bot example (`examples/pipecat_bot.py`) and live integration test (`scripts/test_pipecat_nano_live.py`).
- **LiveKit Agents integration** (tested with `livekit-agents 1.8.10`): `DuplexTurnLiveKitDetector`.
- **Browser WASM & FastAPI demos:** Zero-server `demo/browser.html` (`onnxruntime-web`) and pure-CPU `demo/server.py --nano`.
- **PyPI package (`duplexturn==1.0.0`):** Published via GitHub Actions Trusted Publishing; weights hosted at `https://huggingface.co/neilonix88/DuplexTurn`.
