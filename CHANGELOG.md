# Changelog

All notable changes to `duplexturn` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.1.0] - 2026-12-20

### Added
- **DuplexTurn v2.1 across all three tiers (`Large v2.1`, `Small v2.1`, `Nano v2.1`):**
  - **`DuplexTurn-Nano v2.1` (40 ms strictly causal KV-cached INT8/FP32 ONNX, `21.05 MB` EoU / `24.44 MB` Duplex INT8):** Moves native streaming step from 80 ms (`chunk_ring`) to 40 ms (`slot_ring`, 25 Hz), eliminating containing-tick future audio lookahead (`19.89% / 7.70%` strictly causal on 14-config `eot-bench v1.1`; `1.30 / 1.57 ms` isolated or `1.43 / 1.73 ms` dual-graph per 40 ms tick on 4 CPU threads). Re-trained Stage-2 Echo-JEPA with frame-aligned real human overlaps + 256-class VAP (`HarperValleyBank` + `otoSpeech`), reaching `6/400` (`8 s` crop) / `7/400` (raw full recordings) AEC echo FA at `0.75` (`396-397/400` DT) and `0/250` streaming backchannel false barge-ins (`84/101` INT caught) on session-disjoint `otoSpeech` shards `35..39`.
  - **`DuplexTurn-Large v2.1` (`4.12 GB`) & `DuplexTurn-Small v2.1` (`1.60 GB`, `format="duplexturn-gpu-v2.1"`):** Preserves v1.0 Stage-1 EoU weights byte-identical (`Δ = 0.0`) and adds `EchoJEPADuplexAdapterLarge` (`9.91M` / `9.83M` params) + `model.predict_duplex()` with unpadded growing `min(t, 6 s)` windows in `StreamingTurnDetector` (`7.10 / 9.36 ms` duplex-only eager; `22.31 / 26.46 ms` both passes on RTX 5090). Cuts session-disjoint `otoSpeech` streaming backchannel false barge-ins 3.1-3.2x vs v1.0 (`7/250` Small, `13/250` Large) with `9/400` (`14/400` raw) Small and `16/400` (`16/400` raw) Large AEC echo FA at `0.75`.
- **Start-of-reply warm-up gate (`bargein_warmup_ms=320.0`) & tick-exact streaming (`step_stream_ticks`):** `TwoStageTrigger` suppresses both `BACKCHANNEL` and `BARGE_IN` during the first 320 ms of an agent turn (`0/400` echo-onset `BACKCHANNEL` bursts across all three tiers), and `StreamingTurnDetector` steps `TwoStageTrigger` on every 40 ms tick when callers push larger chunks.
- **Loader & plugin updates:** `load_model(..., tier="large"|"small", revision=...)` resolves versioned `weights/duplexturn-{tier}-v2.1/model.safetensors` first; `load_nano_onnx(..., quantized=False)` refuses silent fallback to older unversioned FP32 files when v2.1 INT8 is present; `DuplexTurnPipecatProcessor`, `DuplexTurnNanoTurnAnalyzer`, and `DuplexTurnLiveKitDetector` all pass `revision=`; `demo/browser.html` updated for v2.1 40 ms + v2.0 + v1.0; `pyproject.toml` pins `onnxruntime>=1.31.1,<1.33` (ORT `1.31.1` and `1.32.0` verified bit-identical on identical mel inputs across 30,643 ticks).

### Changed
- **Default `interrupt_thr` raised from `0.65` to `0.75`** in `TwoStageTrigger`, `DuplexTurnLiveKitDetector`, `DuplexTurnPipecatProcessor`, and `engine.js` to match recommended production streaming settings.
- **Warm-up gate applies to v2.0 and v1.0 graphs as well and re-arms on fired `BARGE_IN`:** A fired `BARGE_IN` resets the trigger and re-arms the 320 ms warm-up gate (so repeat `BARGE_IN` events without resetting are spaced by 480 ms on 80 ms graphs instead of 240 ms; set `bargein_warmup_ms=0.0` to restore legacy behavior).
- **Fixed `DuplexTurnNanoTurnAnalyzer` (Pipecat):** Overrides `_clear()` so turn resets clear KV state, validates exact growing prefix `< 6.0 s` before resuming incrementally (preventing stale outputs on digital silence past 6 s), and replays cleanly once the 6 s window slides.

### Known Trade-Offs (Disclosed)
- **Nano v2.1 EoU & CPU budget:** Statistically tied with v2.0 causal and v1.0 on 14-config `eot-bench` (`19.89% / 7.70%`), resolved worse than v1.0 on 13L (`+0.82`), and ~2x v2.0's per-second CPU cost (`40 ms` vs `80 ms` ticks).
- **HarperValleyBank VAP:** `0.18-0.26` nats worse than v1.0 on 1,740 independent HV-dev moments at 3.2 s (`2.43-2.44` vs `2.18-2.25`).
- **80-room synthetic OOD reaction:** Slower (`1,360-1,440 ms`, `51-61/80` @ `0.65`; `1,640-2,000 ms`, `49-57/80` @ `0.75`) than v2.0 (`880-960 ms`, `67-69/80`).
- **TurnBench dev INT recall & GPU streaming INT:** TurnBench 1-tick `INT` recall dropped to `49.0%` (`Large`) / `64.0%` (`Small`) from v1.0's `83.6%` / `78.1%`; on session-disjoint `otoSpeech`, Small ties (`78 vs 78`) and Large trails slightly (`81 vs 83`) on streaming interruptions caught; Large emits 5 `BACKCHANNEL` ticks on the site's pure-echo clip.
- **Raw full-recording AEC (at `0.65` gate):** `13/400` Nano, `15/400` Small, `20/400` Large (`7 / 14 / 16` at default `0.75`).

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
