# Changelog

All notable changes to `duplexturn` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.1] - 2026-12-19

### Fixed (Post-Audit Corrections)
- **Safer streaming barge-in defaults (`TwoStageTrigger`):** Changed defaults from `bargein_confirm_ticks=1, require_int_gt_bc=False` to `bargein_confirm_ticks=3, require_int_gt_bc=True` so default streaming calls absorb single-tick echo spikes and avoid false barge-ins on short backchannels (`mmhm.wav`).
- **Streaming CPU benchmark script (`scripts/benchmark_nano_cpu.py`):** Updated to time steady-state 80 ms KV-cached `step_stream` ticks (past the 75-tick cache fill) on Nano v2.0 rather than 75-tick stateless `predict()`.
- **Audit documentation & disclosure fixes (`MODEL_CARD.md`, `README.md`, `CHANGELOG.md`):** Disclosed strictly causal (`20.23% / 7.60%`) vs containing-tick (`19.33% / 7.38%`) `eot-bench` scoring, statistical tie with v1.0 Nano on `eot-bench`, 3 Push 7 blind looks, 23-language Smart Turn v3.1 training overlap, same-harness streaming echo/VAP/backchannel regressions vs v1.0, and current Hugging Face v1.0 status.

## [2.0.0] - 2026-12-19

### Added
- **DuplexTurn-Nano v2.0 (`NanoHybridBidiJEPA` + LeJEPA + 480 ms Action-Conditioned Echo-JEPA):**
  - **7.6x faster CPU EoU / 7.7x faster CPU Duplex per streaming tick:** Hybrid 4-layer KV-cached chunk-causal 50 Hz ALiBi Whisper encoder + 4:1 temporal bridge to 75 chunk tokens (12.5 Hz, full 6.0 s window) + 2 full bidirectional Whisper layers. Runs in **`1.33 ms` p50** (1-ch EoU) and **`1.64 ms` p50** (2-ch Duplex + 256-class VAP) per 80 ms tick on 4 CPU threads (Ryzen 7 9800X3D, ORT 1.31.1 & 1.32.0), and `3.44 ms` / `3.84 ms` on a single CPU thread.
  - **Real-speech `eot-bench v1.1` accuracy (tied with v1.0 Nano):** `20.23%` `c300` / `7.60%` `c600` strictly causal (`19.33% / 7.38%` under containing-tick alignment, where 3 of 4 samples see `20–60 ms` of future audio), cutting Smart Turn v3.2 (`35.93% / 12.82%`) by `15.7–16.6` pts. On `smart-turn-v3.2-test` (with all 23 Smart Turn v3.1 languages included in Nano v2.0 Stage-1 training), INT8 streaming reaches `0.9477` 14-core / `0.8822` 9-additional / `0.9220` 23L AUC.
  - **480 ms Action-Conditioned Echo-JEPA (frozen Stage-1 backbone, `max |Δp_eou| == 0.0`):** In a same-harness 80 ms streaming SDK comparison vs v1.0 Nano, improves synthetic multi-tap + clipping OOD echo (`0.9694` vs `0.8729` AUC) and real-echo median barge-in latency (`960 ms` vs `2,120 ms` at 3-tick + `INT>BC`), while trading off higher real blind AEC streaming false alarms (`15/400` vs v1.0's `8/400`), VAP (`2.51` vs `2.16` nats on HV-dev), and real human backchannel recognition (`0.5%` vs `86.3%`, as real human overlaps were disabled during v2.0 Stage-2 training).
- **O(1) KV-cached streaming API (`NanoStreamState`, `causal_peak_mel_chunk`, `DuplexTurnNanoONNX.step_stream`):** `StreamingTurnDetector` automatically detects v2.0 KV-cached ONNX graphs and streams arbitrary audio chunk sizes incrementally while staying 100% backward-compatible with v1.0 ONNX files.
- **Updated browser WASM demo (`demo/browser.html`):** Auto-detects v2.0 KV-cached ONNX graphs for live in-browser streaming inference.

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
