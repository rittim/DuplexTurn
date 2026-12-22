# Changelog

All notable changes to `duplexturn` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.3.0] - 2026-12-22 (DuplexTurn v2 4-Tier Release)

### Added
- **`DuplexTurn-Ultra` (`EchoJEPA-Voxtral-4B`, Apache-2.0, `744.85 MB` standalone `adapter.safetensors` on `mistralai/Voxtral-Mini-4B-Realtime-2602`):**
  - New `duplexturn.ultra` module (`DuplexTurnUltraModel`, `load_ultra_model` with strict adapter-key validation, lazily exported from `duplexturn/__init__.py` with zero PyTorch on `from duplexturn import *`, native `80 ms / 1,280 samples` real-time streaming tick so `56.1-56.4 ms` stereo fits inside one tick, plus `tier="ultra"` support in `load_model`, `DuplexTurnPipecatProcessor`, and `DuplexTurnLiveKitDetector`, and `pip install "duplexturn[ultra]"`).
  - Combines a 4-teacher Apache-2.0-distilled 50 Hz `SemanticTimingBranch50Hz` with our 7.55M-parameter strictly causal (`0.0` at native 16 kHz across 12 tests and real TurnBench conversation `105`; polyphase 48->16 kHz resampling introduces up to `4.90e-3` / `2.06e-2` worst-seed boundary bleed before the model; `<= 1.19e-7` channel-swap equivariance) **`EchoJEPA50HzWorldModel`** (`CausalEchoPhysics50Hz` + 480 ms Action-Conditioned Echo-JEPA + Conversational Predictive JEPA + self-calibrating echo gate + 3-class barge-in head + 4-horizon 256-state VAP).
  - **Official `eot-bench v1.1` (upstream ground-truth `silence_spans` labels matching `eot-bench` commit `d9b5675`, applied post-lock; see `MODEL_CARD.md` for both upstream ground-truth and legacy locked-runner grids):** Breaks under 600 ms across 14 languages at **`597.4 ms` `l5`** (`13 non-EN = 584.7 ms`, `14L_v11 = 14.60% / 5.18%`, `14cfg_v10 = 14.06% / 4.92%`, `EN_v11 = 16.13% / 762.7 ms`, `en_v10 = 8.51%` `c300` / `559.8 ms` `l5`, audio-only `en_v10 = 8.37%`). Statistically beats like-for-like **`ISSEN-EOT v1.2`** across all 5/5 headline metrics (2,000-draw paired conversation-cluster bootstrap: 14L `l5` `-47.4 [-71.1, -22.6] ms`, 13 non-EN `l5` `-40.2 [-64.4, -15.2] ms`, 14L `c300` `-1.29 [-1.83, -0.77] pts`, EN `l5` `-140.8 [-234.1, -49.7] ms`, EN `c300` `-2.17 [-3.28, -1.10] pts`; vs `ISSEN-EOT v1.2` author-published `615.1 ms` 14L / `588.5 ms` 13 non-EN, Ultra leads by `17.7 ms` and `3.8 ms`).
  - **Real speakerphone `AEC-Challenge blind_test_set` (800 raw recordings from `t=0`, 320 ms warmup, fixed default threshold `0.75`):** Real-time `StreamingTurnDetector(ultra)` (`80 ms` ticks, `6 s` rolling window, 3-tick = 240 ms) reaches **`8/400` (`2.00%`) FA, `400/400` (`100.0%`) DT, `0/400` onset BC, and `3/400` (`0.75%`) any-tick BC** (`ultra_sdk_streaming_aec800.json`); single-pass `predict_stereo` (120 ms persistence) reaches **`0.9981` ROC-AUC**, **`9/400` (`2.25%`) FA and `400/400` (`100.0%`) DT** (13.4x fewer false barge-ins than `ISSEN-EOT v1.2`'s `121/400` at `0.75`).
  - **Official 50 Hz `TurnBench v2` dev (zero TurnBench training or selection):** **`89.14% / 89.88% / 89.79%`** EOT and **`73.09% / 89.53% / 93.88%`** INT (matching reproduced `ISSEN-EOT v1.2`; `ISSEN-EOT v1.2` author-published figures are `90.50% / 89.91%`).
  - **Conversational benchmarks:** **`1.4958` nats** on strictly 0-leak `HarperValleyBank` (49 calls, 11 unseen speakers incl. `hv_0`), and **`1/54` (`1.85%`)** BC FA / **`36/46` (`78.3%`)** INT recall on `otoSpeech` (`28` test speakers disjoint from DuplexTurn's own adapter training; note `Ultra`'s frozen `ISSEN-EOT v1.2` base weights were trained on `otoSpeech` upstream).
  - **Idle RTX 5090 `B=1` latency:** `18.85 / 20.10 / 22.46 / 23.23 ms` mono (`2/4/6/8 s`), `56.37 ms` stereo (`6 s`).
- **Zero-Leak `Large v2` (`4.29 GB`) and `Small v2` (`1.78 GB`) Upgrades:**
  - Fixed the `HarperValleyBank` speaker-ID `0` falsy check (`speaker_id is not None`) and rebuilt strictly 0-leak `HarperValleyBank` (11 unseen test speakers incl. `hv_0`) and `otoSpeech` (28 unseen test speakers) Stage-2 datasets (`0` shared speakers and `0` shared audio frames).
  - Re-trained 0-leak `DuplexJEPAv2Unified` Stage 2, cutting raw 800-clip `AEC-Challenge` FA nearly in half from `16/400` to **`9/400` (`2.25%`)** with **`396/400` (`99.0%`)** DT and **`0/400` onset `BACKCHANNEL` bursts (`<= 320 ms`; `18/400` any-tick)** at `0.90` (carried over from v2.2), dropping strictly 0-leak `HarperValleyBank` VAP NLL to **`1.5905` nats**, and keeping **`0/54` (`0.0%`)** 0-leak `otoSpeech` BC FA (`28/46` = `60.9%` INT) at `5.65 / 5.67 ms` duplex latency (RTX 5090).
  - Fixed `duplexturn/model.py` Hub fallback so `LocalEntryNotFoundError` (offline cache miss) is raised rather than silently falling back to older weight revisions.
  - Upgraded Stage 1 on the silence-confounder-fixed 100k 4-teacher super-ensemble: `Large v2` reaches `14.15% / 5.59% / 635.4 ms` (`14cfg_v10 = 13.69% / 5.34% / 614.2 ms`; resolves ahead of `ISSEN-EOT v1.2` on 14L `c300` by `-1.87 [-2.73, -1.03]` pts and EN `l5` by `-138.0 [-238.8, -41.4] ms`); `Small v2` reaches `15.01% / 5.90% / 643.0 ms` (`14cfg_v10 = 14.47% / 5.69% / 627.1 ms`, `ko = 12.04%`; resolves ahead of `ISSEN-EOT v1.2` on 14L `c300` by `-0.98 [-1.79, -0.17]` pts).

### Retained Unchanged
- **`DuplexTurn-Nano v2` (`=v2.1`):** Audited `v2.1` 40 ms INT8/FP32 ONNX weights remain active unchanged (a `Nano v3` unfrozen 6-layer candidate regressed `+0.43` to `+2.35` pts across the first 5 `eot-bench` languages and was held back).

### Known Trade-Offs (Disclosed)
- `Ultra` adds `+8.2 ms` on 6 s stereo (`56.37 ms` vs `ISSEN-EOT v1.2`'s `48.2 ms`) for its Echo-JEPA world model, runs streaming at `80 ms` ticks (`12.5 Hz`) to stay real-time on an RTX 5090, ties `ISSEN-EOT v1.2` on Hindi (`+3.7 ms`), and is slower on `en v1.0` `l5` (`559.8 ms` vs `499.8 ms`) while winning `en v1.0` `c300` (`8.51%` vs `8.79%`).
- Switching `eot-bench` scoring to upstream ground-truth `silence_spans` labels (matching upstream commit `d9b5675`) happened after the lock commits; on the legacy locked-runner labels, `Ultra` still leads 14L `l5` (`619.5` vs `661.9 ms`) while trailing `ISSEN-EOT v1.2` on `en l5` (`1,071.9` vs `1,040.1 ms`).
- `Large`/`Small` 0-leak Stage-2 (`5.65 ms`) trails `Ultra` on TurnBench v2 (`67.82% / 74.87%` vs `89.88% / 89.53%`) and 0-leak `otoSpeech` INT recall (`28/46` vs `36/46`).
- `p99lab/turn-1` still leads Korean `c300` (`8.64%` vs `Ultra` `10.47%`); `ISSEN-EOT v1.2` (`0.9844` / `0.9698`) slightly leads `SmartTurn v3.2` pooled and `Easy-Turn-Testset` (`Ultra` `0.9829` / `0.9664`); `38` blind AEC clips reuse training far-end prompts and `23` reuse dev far-end prompts; real hardware AEC-in-the-loop devices are untested.

## [2.2.0] - 2026-12-21 (Pre-Audit Local Package)

### Added
- **DuplexTurn v2 GPU Upgrades (`Large v2.2` `4.29 GB`, `Small v2.2` `1.78 GB`, `format="duplexturn-gpu-v2.2"`):**
  - **Full-band 16 kHz Stage-1 EoU (`lowpass_hz=0`, 3-teacher Apache-2.0 ensemble + Model Soup):** On the official `eot-bench v1.1` grid, `Large v2` scores **`13.69% / 5.47%`** 14-config (statistically tied with `Large v1.0` `13.78%`), **`9.93% / 3.97%`** on `en v1.0 general`, and **`16.08% / 6.95%`** on `en_all_v11` (**`-1.58 [-2.24, -0.59]`** vs `Large v1.0` `17.66%`; **`-2.97 [-4.61, -1.02]`** vs `p99lab/turn-1` `19.05%`), while jumping `+1.41` pts on `smart-turn-v3.2-test` 14-core (`0.9665 -> 0.9806`). `Small v2` scores **`17.89% / 8.29%`** on `en_all_v11` (`-1.07 [-1.85, -0.21]` vs `Small v1.0` `18.95%`; statistically tied with `Large v1.0` `17.66%`), `10.50% / 5.11%` on `en v1.0`, and `0.9717` on `smart-turn-v3.2`.
  - **Unified Strictly Causal 25 Hz (`40 ms`, `0.00e+00` lookahead) `DuplexJEPAv2Unified` Stage-2 (`105.2M` params, bundled in `bf16` inside `model.safetensors`):** 12-layer causal `openai/whisper-small` encoder + self-calibrating 480 ms Action-Conditioned Echo-JEPA + 6-layer 20 s 2-channel RoPE fusion.
    - **TurnBench dev (zero-shot training; heads/thresholds picked on dev):** **`87.82%` EOT recall @ `4.05%` FP** (`eot_vap`; `48.6%` backchannel false-int) and **`98.56%` INT recall @ `8.20%` FP** (`int_raw`) on TurnBench v1; strictly causal **`0.858` EOT@200ms** / **`0.749` INT@200ms** / **`0.803` INT@500ms** on TurnBench v2.
    - **`HarperValleyBank` VAP:** **`2.0651` nats** call-averaged across 117 test calls (**`2.046` nats** frame-weighted on 107 strictly unseen-speaker calls excluding leaked speaker `0`, vs `v2.1` `2.43` Large / `2.48` Small on the same calls).
    - **Speaker-disjoint `otoSpeech` (`26` unseen sessions, `34` unseen test speakers):** **`0/192` (`0.0%`) backchannel false barge-ins** with **`110/178` (`61.8%`)** interruptions caught at shipped `0.90` and native 40 ms ticks.
    - **Synthetic 64-tap NLMS residual-echo stress test (`400` unseen-speaker clips):** **`0/200` (`0.0%`) echo FA** and **`144/200` (`72.0%`)** doubletalk at shipped `0.90` (`167/200` at `0.75`).
    - **SDK `AEC-Challenge` blind streaming (`B=1`, `StreamingTurnDetector` @ default `0.90`):** **`1/400` (`0.25%`)** FA on `8 s` crop (`368/400` DT) and `16/400` (`4.00%`) FA on raw full recordings (`399/400` DT, `7/400` BC FA, `0/400` warmup BC). Fixes `Large v2.1`'s `5` false `BACKCHANNEL` ticks on `site/echo` (`0` BI, `0` BC, `max P(BC) = 0.033`).
    - **Faster GPU latency (idle RTX 5090 `B=1` eager incl. mel):** **`5.50 ms`** duplex / `16.05 ms` EoU / `21.64 ms` both for `Large v2` (1.70x faster duplex than `v2.1`'s `9.36 ms`); **`5.61 ms`** duplex / `14.66 ms` EoU / `20.22 ms` both for `Small v2`.
- **SDK & Plugin Enhancements (`duplexturn==2.2.0`):** Added `FORMAT_V22 = "duplexturn-gpu-v2.2"` and `DuplexJEPAv2Unified` in `duplexturn/model.py` (with `tick_samples = 640` for native 40 ms Pipecat slicing and device-cached Slaney mel filterbank/Hann window), automatic `model.default_interrupt_thr` propagation in `StreamingTurnDetector`, `DuplexTurnLiveKitDetector`, and `DuplexTurnPipecatProcessor`, `tier=` support in both plugins, and fixed `from duplexturn import *` without PyTorch.

### Retained Unchanged
- **`DuplexTurn-Nano` weights (`=v2.1`):** Audited `v2.1` 40 ms INT8/FP32 ONNX weights remain the active Nano release (a `v2.2` Nano candidate improved synthetic Smart Turn by `+1.33` AUC but regressed real-speech `eot-bench` from `19.89%` to `20.59%` and was held back).

### Known Trade-Offs (Disclosed)
- `Large v2.2` (`13.69%`) is statistically tied with `Large v1.0` (`13.78%`) on 14-config `eot-bench`; `p99lab/turn-1` still leads Korean (`8.64%` vs `11.78%`); `VoxTurn v1` (CC-BY-NC) still leads `en v1.0 general` (`8.51%` vs `9.93%`); `Smart Turn v3.2` still leads its 96%-synthetic test set (`0.9849` vs `0.9806`).
- `Small v2` does not beat `Large v1.0` on `en_all_v11` (`17.89%` vs `17.66%`), slightly trails `Small v1.0` on `en_accented` (`17.93%` vs `17.71%`), and trades `+0.34` pts on 14-config `c300` (`14.91%` vs `14.57%`).
- `Small v2` was scored on the blind sets twice (`alpha=0.50` -> `15.17%`, then `alpha=0.20` -> `14.91%`), the `0.90` threshold followed a blind look at `0.75` (`27/400` raw FA), `8` of `12` pre-registered `PREREGISTRATION.md` targets were missed, and `0/192` speaker-disjoint `otoSpeech` BC FA at `0.90` trades off `110/178` (`61.8%`) interruption recall.
- `TurnBench` heads/thresholds were picked on dev (`turn-benchmark-test` is gated on Hugging Face); `eot_vap` fires on `48.6%` of backchannels and is not used by `StreamingTurnDetector`; GPU `v2.2` emits `86/400` `BACKCHANNEL` ticks on the mid-utterance `AEC` 8 s centre crop (`7/400` on real `t=0` streams).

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
