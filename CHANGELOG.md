# Changelog

All notable changes to `duplexturn` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
