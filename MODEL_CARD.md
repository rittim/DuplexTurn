---
license: apache-2.0
language:
- ar
- de
- en
- es
- fr
- hi
- id
- it
- ja
- ko
- nl
- pt
- tr
- zh
pipeline_tag: audio-classification
tags:
- turn-taking
- end-of-turn
- voice-activity-projection
- barge-in
- acoustic-echo-cancellation
- voice-agents
- multilingual
- voxtral
- qwen3-asr
- whisper
- onnx
---

> **Naming & release status note:** Pre-registration logs and early benchmark JSON artifacts were recorded under the working name `OpenTurn` prior to the public release rename to `DuplexTurn`. `DuplexTurn v2` (SDK `2.3.0`) introduces **`DuplexTurn-Ultra`** (`EchoJEPA-Voxtral-4B`, `744.85 MB` standalone adapter on Apache-2.0 `mistralai/Voxtral-Mini-4B-Realtime-2602`) and upgrades **`Large v2`** (`4.29 GB`) and **`Small v2`** (`1.78 GB`) with our strictly 0-leak Stage-2 module (`0` shared speakers across both `HarperValleyBank` including `hv_0` and `otoSpeech`), while keeping audited **`Nano v2` (`=v2.1`)** CPU/WASM weights unchanged. All four `DuplexTurn v2` (`2.3.0`) tiers are live on Hugging Face (`neilonix88/DuplexTurn`, pinned weights commit `revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732"`).

# DuplexTurn v2: Apache-2.0 14-Language Audio Turn-Taking Family (`Ultra` / `Large` / `Small` / `Nano`)

**DuplexTurn v2** (`2.3.0`) is a 4-tier, Apache-2.0, audio-native real-time turn-taking and full-duplex barge-in model family trained with 100% commercially permissive models and distillation teachers (zero `CC-BY-NC` or `NonCommercial` models or datasets such as `VoxTurn` or `TurnBench` in training, distillation, or checkpoint selection; see `THIRD_PARTY_NOTICES.md` for Open Yap 1K DUA and Smart Turn v3.1 Google Chirp 3 HD §17 compliance notices):
- **`DuplexTurn-Ultra` (`EchoJEPA-Voxtral-4B`, `744.85 MB` adapter, `duplexturn-ultra-v2`, GPU):** Built on Apache-2.0 `mistralai/Voxtral-Mini-4B-Realtime-2602` + merged Apache-2.0 `isseninc/issen-eot` v1.2, upgrading the mono `SemanticTimingBranch50Hz` on our silence-confounder-fixed 100k 4-teacher Apache-2.0 super-ensemble (`DuplexTurn-Large v2.2` + `ISSEN-EOT v1.2` + `ISSEN-EOT v1.1` + `p99lab/turn-1`) and adding the 7.55M-parameter strictly causal 50 Hz **`EchoJEPA50HzWorldModel`** (`CausalEchoPhysics50Hz` + 480 ms Action-Conditioned Echo-JEPA + Conversational Predictive JEPA + self-calibrating echo gate + 3-class barge-in head + 4-horizon 256-state VAP).
- **`DuplexTurn-Large v2` (`2.14B`, `4.29 GB`, `duplexturn-gpu-v2.2`, GPU)** and **`DuplexTurn-Small v2` (`0.89B`, `1.78 GB`, `duplexturn-gpu-v2.2`, GPU):** Full-band 16 kHz `Qwen3-ASR` Stage-1 EoU backbones trained on the same 100k 4-teacher super-ensemble + Model Soup (`alpha=0.15` Large, `alpha=0.30` Small), paired with our strictly 0-leak, strictly causal (`0.00e+00` lookahead) 25 Hz (`40 ms`) **`DuplexJEPAv2Unified`** Stage-2 module (`12L` causal `openai/whisper-small` + 480 ms Echo-JEPA + 20 s 2-channel RoPE, `105.2M` params).
- **`DuplexTurn-Nano v2` (`23.9M`, `21.05 MB` EoU / `24.44 MB` Duplex INT8 ONNX, CPU & Browser WASM):** Retains the audited `v2.1` 40 ms strictly causal KV-cached Hybrid 4-Causal + 2-Bidirectional Whisper-base + Causal LeJEPA + 480 ms Action-Conditioned Echo-JEPA weights unchanged (both `Nano v2.2` and `Nano v3` candidates regressed on real-speech `eot-bench` and were held back).

| Tier | Backbone | Release Artifact | End-to-End Runtime (`B=1 p50`, incl. mel) | `eot-bench v1.1` 14L `l5` / `c300 / c600` (official grid, ↓) | `en_all_v11` `l5` / `c300` (`en_v10`, ↓) | Official TurnBench v2 (`EOT@200` / `INT@200` / `INT@500`, ↑) | Real `AEC` 800 Raw (`FA / DT`, 3-tick, 320 ms warmup) |
|---|---|---|---|---|---|---|---|
| **`DuplexTurn-Ultra`** | `Voxtral-Mini-4B-Realtime` + `EchoJEPA50HzWorldModel` | `744.85 MB` `adapter.safetensors` | RTX 5090: `18.85-23.23 ms` mono (`2-8 s`), `56.37 ms` stereo (`6 s`, `80 ms` tick) | **`597.4 ms`** · **`14.60% / 5.18%`** *(14cfg `14.06% / 4.92%`)* | **`762.7 ms`** · **`16.13%`** *(v10 `8.51%`; audio `8.37%`)* | **`89.88%`** / **`89.53%`** / **`93.88%`** | **`8/400`** (`2.00%`) / **`400/400`** (`100%`) SDK 80 ms *(9/400 single-pass, AUC `0.9981`)* |
| **`DuplexTurn-Large v2`** | `Qwen3-ASR-1.7B` (16 kHz) + 0-leak `DuplexJEPAv2Unified` | `4.29 GB` `model.safetensors` | RTX 5090: **`5.65 ms`** duplex (`6 s`), `16.15 ms` EoU (`6 s`) | `635.4 ms` · **`14.15% / 5.59%`** *(14cfg `13.69% / 5.34%`)* | `794.4 ms` · `17.33%` *(v10 `10.92%`)* | `67.82%` / `74.87%` / `79.30%` *(25 Hz 0-leak S2)* | **`9/400`** (`2.25%`) / **`396/400`** (`99.0%`) @ `0.90` |
| **`DuplexTurn-Small v2`** | `Qwen3-ASR-0.6B` (16 kHz) + 0-leak `DuplexJEPAv2Unified` | `1.78 GB` `model.safetensors` | RTX 5090: **`5.67 ms`** duplex (`6 s`), `14.58 ms` EoU (`6 s`) | `643.0 ms` · `15.01% / 5.90%` *(14cfg `14.47% / 5.69%`)* | `842.8 ms` · `18.30%` *(v10 `10.78%`)* | `67.82%` / `74.87%` / `79.30%` *(25 Hz 0-leak S2)* | **`9/400`** (`2.25%`) / **`396/400`** (`99.0%`) @ `0.90` |
| **`DuplexTurn-Nano v2`** (`=v2.1`) | `openai/whisper-base` 4C+2B 40 ms + LeJEPA + Echo-JEPA | **`21.05 MB`** EoU / **`24.44 MB`** Duplex INT8 ONNX | CPU 4t: **`1.30 / 1.57 ms`** isolated (`1.43 / 1.73 ms` dual) | `760 ms` · `20.44% / 7.97%` *(14cfg `19.89% / 7.70%`)* | `23.49%` *(v10 `15.74%`)* | n/a | **`7/400`** (`1.75%`) / **`397/400`** (`99.25%`) @ `0.75` |

**Pre-registration, post-lock label disclosure, missed targets, and split verification (transparent record):**
- **Local git lock commits (in `~/push8-v2` on `neil`, no remote, strictly before blind scoring):**
  - `b7969d3` (`2026-12-22T05:02:50Z`): Locked `export_v3/duplexturn-ultra-v2/adapter.safetensors` (`sha256 14be3f138d3874ca...`, fixed default `interrupt_thr = 0.75`) strictly before running `Ultra` blind evaluations (`blind_v3_locked/ultra_tb_*.json`, `eot_ultra_*`).
  - `cdb6901` (`2026-12-22T05:34:52Z`): Locked repacked `export_v3/duplexturn-large-v2/model.safetensors` (`sha256 aedf3a2fde4be9e6...`, carried-over `0.90`), `export_v3/duplexturn-small-v2/model.safetensors` (`sha256 8ae22f50b14ca79c...`, carried-over `0.90`), and `export_v3/duplexturn-nano-v2/` (later held back) strictly before running `Large`, `Small`, and `Nano` blind evaluations.
- **Post-lock `eot-bench` label correction (disclosed):** The locked runner (`run_v3_preregistered_blind.py`) scored with the older harness positional labels (`iter_transformed_row`, which overwrote `4,887` `short`-cohort hold labels to `"eot"`). After Ultra's outputs were saved, scoring was switched to ground-truth `silence_spans` labels matching current upstream `eot-bench` commit `d9b5675`. Both grids are reported in Section 2 below: on the upstream ground-truth grid, Ultra reaches `597.4 ms` 14L `l5` / `762.7 ms` EN `l5` (vs `ISSEN-EOT v1.2` `653.2 / 918.2 ms`); on the legacy locked-runner labels, Ultra scores `619.5 ms` 14L `l5` (still ahead of `ISSEN-EOT v1.2`'s `661.9 ms`) and `1,071.9 ms` EN `l5` (behind `ISSEN-EOT v1.2`'s `1,040.1 ms`).
- **Threshold provenance (disclosed):** Neither threshold was chosen via a formal held-out dev calibration sweep: `Large`/`Small`'s `0.90` was hard-coded in `pack_all_v3.py` (carried over from v2.2, where `0.90` followed an initial blind look at `0.75`), and `Ultra`'s `0.75` was the fixed starting default in `train_s2_v3_echovox.py` (where the selected checkpoint had `4/120` dev FA vs the script's `<= 2` target).
- **Missed pre-registered targets (disclosed):** `Ultra` `TurnBench v2 INT@200` (`0.8953` vs `> 0.8958`), `Large` `en_all_v11 c300` (`17.33%` vs `< 16.5%`), and `Large`/`Small` 14L `v1.1 c300` as named (`14.15%` vs `13.76%`; `15.01%` vs `14.91%`, though both pass on the 14-config `v1.0` grid at `13.69%` and `14.47%`).
- **Strictly 0-leak conversational splits (`src/build_s2_v3_clean.py`, `data/s2_duplex_v3/splits_manifest_v3.json`):**
  - Fixed the earlier `v2.2` falsy-0 bug (`if speaker_id` -> `if speaker_id is not None`) so `HarperValleyBank` speaker `hv_0` is strictly inside the held-out test set: `922` train calls (`43` speakers), `49` test calls (`11` unseen speakers including `hv_0`), **`0` shared speakers and `0` shared audio frames**.
  - `otoSpeech`: `540` train sessions (`266` speakers), `22` dev sessions (`26` speakers), `26` test sessions (`28` unseen speakers), **`0` shared speakers and `0` shared audio frames** for DuplexTurn's own Stage-2 training (`Large`/`Small` Stage-2 and `Ultra`'s `EchoJEPA50HzWorldModel` adapter). **Important `Ultra` caveat:** `Ultra`'s frozen upstream `ISSEN-EOT v1.2` base weights were trained on `otoSpeech`, so `otoSpeech` speaker-disjointness applies only to DuplexTurn's own adapter training on `Ultra` (not the frozen base).
  - `AEC-Challenge`: `0/200` blind sessions or microphone recordings overlap training or dev (`real/shard_0000..0001` train, `shard_0002` dev/selection, `blind_test_set/shard_0000` blind test; note `38` blind files reuse far-end playback prompts from training and `23` reuse far-end prompts from dev).
- **Selection sets & held-back candidate:** `eot-bench v1.1` was previously viewed during earlier DuplexTurn development (Push 3 through v2.2), so it is not a first-look dataset; `v3` (`Ultra`, `Large`, `Small`) checkpoints were selected strictly on `mlturns-dev`, `MINDS-14`, `st31-dev`, 0-leak `otoSpeech` dev, and `AEC` dev (`real/shard_0002`), with ZERO `TurnBench` training, distillation, or checkpoint selection. `Nano v3` (unfrozen 6-layer candidate) regressed on the first 5 `eot-bench` languages (`ar` `19.59%` vs `18.73%`, `de` `20.97%` vs `18.89%`, `en_v10` `16.17%` vs `15.74%`, `es` `25.22%` vs `22.87%`, `fr` `14.16%` vs `12.19%`) and was held back (`export_v3/duplexturn-nano-v2` must NOT be uploaded); `DuplexTurn-Nano v2` retains the audited `v2.1` weights unchanged.

---

## 1. Architecture & Locked Artifacts

- **`DuplexTurn-Ultra` (`duplexturn-ultra-v2`, `duplexturn.load_ultra_model`):**
  - Standalone `744.85 MB` `adapter.safetensors` containing all `1,118` tensors (merged `Voxtral-Mini-4B-Realtime-2602` LoRA + 50 Hz stereo heads + upgraded 4-teacher `sem_branch.*` + 7.55M-param `echo_jepa.*`). Requires only `mistralai/Voxtral-Mini-4B-Realtime-2602` (Apache-2.0) and `adapter.safetensors`.
  - **`EchoJEPA50HzWorldModel`:** Computes 12 strictly causal 50 Hz echo-coherence features (`CausalEchoPhysics50Hz`: 6 multi-lag causal envelope correlations `0..160 ms`, peak envelope correlation, 3 sub-band causal spectral correlations `0-1 / 1-3 / 3-8 kHz`, causal ERLE, active reference gate), runs a 480 ms causal dilated-conv Action-Conditioned Echo-JEPA predictor (`L1 + SIGReg`) + Conversational Predictive JEPA (`200 ms / 480 ms`) + self-calibrating echo gate (`g_echo` ~ `0.25` on clean stereo, `0.67-0.81` on speakerphone echo) + zero-init 2-layer `SymmetricCrossStereoBlock` refiner + dedicated 3-class `bargein_head` `[ECHO/SILENCE, BACKCHANNEL, INTERRUPT]` + 2.0 s 256-class `vap_20_head`.
  - Verified strict causality & equivariance: at native 16 kHz, **`DuplexTurn-Ultra` is exact `0.0` causal** (`max |Δ| = 0.0` across 12 independent tests and across `eot`, `int`, and `bargein` on real TurnBench conversation `"105"`); channel-swap equivariance `max |Δ| = 1.19e-7` (`eot`) / `5.96e-8` (`int`). Note: feeding 48 kHz audio directly into `predict_stereo` passes through `scipy.signal.resample_poly`, whose polyphase filter introduces up to `4.90e-3` (`2.06e-2` worst-seed) boundary bleed before the model (an earlier internal script also looked up `"conv-105"` instead of `"105"`, falling back to conversation `20` and printing `8.08e-6`).
  - Streaming cadence: `StreamingTurnDetector(ultra)` runs at `tick_ms = 80.0` (`tick_samples = 1,280`, 12.5 Hz) so both `56.45 ms` p50 (`61.60 ms` max) 6 s duplex ticks and `67.65 ms` p50 (`67.77 ms` max) full 15 s agent-silent ticks stay strictly real-time on an RTX 5090.
- **`DuplexTurn-Large v2` & `Small v2` (`duplexturn-gpu-v2.2`, `duplexturn.load_model`):**
  - Stage 1: Merged full-band 16 kHz `Qwen3-ASR-1.7B` / `0.6B` backbones trained on `100,000` silence-confounder-fixed slices (`50k` 14L YODAS2 Silero + `22k` 0-leak `conv_v3` + `18k` 23L Smart Turn v3.1 + `10k` Apache-2.0 `Easy-Turn-Trainset`) distilled from the 4-teacher Apache-2.0 super-ensemble (`DuplexTurn-Large v2.2` + `ISSEN-EOT v1.2` + `ISSEN-EOT v1.1` + `p99lab/turn-1`) + dev-selected Model Soup (`alpha=0.15` Large, `alpha=0.30` Small).
  - Stage 2 (`DuplexJEPAv2Unified`, `105.2M` params in `bf16`): Strictly causal (`0.00e+00` lookahead) 12-layer ALiBi `openai/whisper-small` (`973afd24`) + 480 ms Echo-JEPA + 6-layer 20 s 2-channel RoPE fusion, trained from scratch on our fixed 0-leak stereo splits + real `AEC-Challenge` + synthetic nonlinear RIR/NLMS echo. Zero interference with Stage 1 (`max |Δp_eou| == 0.0`).
- **`DuplexTurn-Nano v2` (`=v2.1`, `duplexturn.load_nano_onnx`):**
  - Hybrid 4-Causal + 2-Bidirectional 50 Hz ALiBi `openai/whisper-base` (`40 ms` / 2-token step, `slot_ring` `[1, 149, 512]` = 6.0 s) + Causal LeJEPA + 480 ms Echo-JEPA (`3.28M` S2 params), zero PyTorch, ORT `1.31.1 == 1.32.0` bit-identical across 30,643 ticks, WASM parity `max |Δp| = 2.51e-2` with `0` sequence mismatches across 402 playground ticks.

| Artifact (HF Repo Path) | Backbone | File Size (bytes) | MD5 | SHA-256 |
|---|---|---|---|---|
| **`DuplexTurn-Ultra`** (`weights/duplexturn-ultra-v2/adapter.safetensors`) | `Voxtral-Mini-4B-Realtime` + `EchoJEPA50HzWorldModel` | `744,846,540` (`744.85 MB`) | `a2dba3669544e1d1644d18a42b93666a` | `14be3f138d3874ca7afb9777c46fb2eab3f2bffe40a3002e380c34f184195124` |
| **`DuplexTurn-Large v2`** (`weights/duplexturn-large-v2/model.safetensors`) | `Qwen3-ASR-1.7B` (16 kHz) + 0-leak `Whisper-Small 12L` | `4,286,666,488` (`4.29 GB`) | `5f8db22d0f1965abbd97e7723ed885c1` | `aedf3a2fde4be9e6146888097062cf6fe6b3b1e91f056afaec62c0973e807117` |
| **`DuplexTurn-Small v2`** (`weights/duplexturn-small-v2/model.safetensors`) | `Qwen3-ASR-0.6B` (16 kHz) + 0-leak `Whisper-Small 12L` | `1,775,389,384` (`1.78 GB`) | `4408a538e2b32f6e648202de26abdaef` | `8ae22f50b14ca79c9237df74613b88f96e40496c8ee72348df96d180c759f7f8` |
| **`DuplexTurn-Nano v2` (`=v2.1`) EoU INT8 ONNX** (`weights/duplexturn-nano/onnx/duplexturn_nano_v21_eou_int8.onnx`) | `openai/whisper-base` 40 ms Hybrid | `21,047,374` (`21.05 MB`) | `d5dafd5cc755bf8a7f106862bad925d7` | `c0d57d7ed227ec49...` *(live on HF at `6a27d9c27e9a`)* |
| **`DuplexTurn-Nano v2` (`=v2.1`) Duplex INT8 ONNX** (`weights/duplexturn-nano/onnx/duplexturn_nano_v21_duplex_int8.onnx`) | `openai/whisper-base` 40 ms Hybrid | `24,442,457` (`24.44 MB`) | `bdce9c3bf3abc4464a652bfdcbd3c412` | `ab9b882beb4b1fce...` *(live on HF at `6a27d9c27e9a`)* |

---

## 2. Primary Real-Speech Benchmark: `livekit/eot-bench-data` rev `ae834af9e9` (v1.1)

**Exact Official Ground-Truth Grid (Upstream Commit `d9b5675`) & Legacy Locked-Runner Comparison:** All `Ultra`, `Large v2`, `Small v2`, and like-for-like `ISSEN-EOT v1.2` runs below were evaluated on LiveKit's official `eot_harness.io.iter_transformed_row` pause-anchored grid (`inference_interval=0.1, transcript_lag=0.0, min_silence_span=0.1`) with ground-truth `silence_spans` labels applied (matching current upstream `eot-bench` commit `d9b5675`, applied post-lock) and scored with `bootstrap_lang.operating_point`. On the legacy locked-runner labels (before the `short`-cohort fix), `Ultra` scores `619.5 ms` 14L `l5` / `1,071.9 ms` EN `l5` vs `ISSEN-EOT v1.2` `661.9 ms` / `1,040.1 ms`. Lower `l5` and lower `c300 / c600` are better.

| Model (Evaluation Mode) | 14L `l5` (ms, ↓) | 13 non-EN `l5` (ms, ↓) | 14L `c300 / c600` (`en_all_v11`, ↓) | 14-Config `c300 / c600` (`en_v10`, ↓) | `en_all_v11` `l5` / `c300 / c600` | `en_v10` / `en_acc` / `en_short` (`c300`) |
|---|---|---|---|---|---|---|
| **`DuplexTurn-Ultra`** *(with msgs)* | **`597.4 ms`** | **`584.7 ms`** | `14.60% /` **`5.18%`** | `14.06% /` **`4.92%`** | **`762.7 ms`** · **`16.13% / 7.41%`** | **`8.51%`** / **`15.18%`** / `26.47%` |
| **`DuplexTurn-Ultra`** *(audio-only)* | `629.5 ms` | `616.0 ms` | `15.59% / 5.54%` | `15.04% / 5.30%` | `805.9 ms` · **`16.03% / 7.41%`** | **`8.37%`** / **`15.07%`** / `27.21%` |
| **`DuplexTurn-Large v2`** *(with msgs)* | `635.4 ms` | `623.1 ms` | **`14.15%`** `/ 5.59%` | **`13.69%`** `/ 5.34%` | `794.4 ms` · `17.33% / 7.46%` | `10.92%` / `17.60%` / **`25.37%`** |
| **`DuplexTurn-Large v2`** *(audio-only)* | `641.4 ms` | `623.5 ms` | `14.71% / 5.88%` | `14.14% / 5.61%` | `873.6 ms` · `19.00% / 8.20%` | `11.06%` / `19.58%` / `26.65%` |
| **`DuplexTurn-Small v2`** *(with msgs)* | `643.0 ms` | `627.6 ms` | `15.01% / 5.90%` | `14.47% / 5.69%` | `842.8 ms` · `18.30% / 8.02%` | `10.78%` / `18.15%` / `26.47%` |
| **`DuplexTurn-Small v2`** *(audio-only)* | `657.1 ms` | `641.9 ms` | `15.53% / 6.00%` | `15.00% / 5.83%` | `854.5 ms` · `18.49% / 8.16%` | `11.06%` / `18.48%` / `27.57%` |
| **`DuplexTurn-Nano v2`** *(=v2.1, INT8 40 ms)* | `760 ms` | n/a | `20.44% / 7.97%` | `19.89% / 7.70%` | `23.49% / 10.15%` | `15.74%` / `24.20%` / `33.27%` |
| `ISSEN-EOT v1.2` *(with msgs, like-for-like)* | `653.2 ms` | `632.8 ms` | `16.02% / 5.82%` | `15.32% / 5.50%` | `918.2 ms` · `18.49% / 8.43%` | `8.79%` / `17.60%` / `29.04%` |
| `ISSEN-EOT v1.2` *(audio-only, like-for-like)* | `669.6 ms` | `641.3 ms` | `17.83% / 6.01%` | `17.15% / 5.60%` | `1,038.0 ms` · `21.87% / 10.52%` | `12.34%` / `20.13%` / `33.09%` |
| *Ref: `ISSEN-EOT v1.2` (author self-reported)* | `615.1 ms` | `588.5 ms` | n/a | n/a | n/a | n/a |
| *Ref: `ISSEN-EOT v1.1` (author self-reported)* | `606.1 ms` | `587.1 ms` | n/a | n/a | `853 ms` *(author)* | n/a |
| *Ref: `p99lab/turn-1` (2.3B, Apache-2.0)* | n/a | n/a | `15.33% / 6.31%` | `14.73% / 6.01%` | `19.05% / 8.76%` | `10.64%` / `19.14%` / `27.94%` |
| *Ref: `VoxTurn v1` (~0.8B, CC-BY-NC)* | n/a | n/a | `19.46% / 7.51%` | `19.27% / 6.98%` | `21.13% / 11.72%` | `8.51%` / `21.56%` / `35.66%` |
| *Ref: `Smart Turn v3.2` (8M, BSD-2)* | n/a | n/a | `36.77% / 13.34%` | `35.93% / 12.82%` | `44.58% / 21.50%` | `32.77%` / `48.95%` / `52.76%` |

- **2,000-Draw Paired Conversation-Cluster Bootstrap 95% CIs (`exact_matrix_boot.py`, verified to `2.24e-7` vs `bootstrap_lang.operating_point`):**
  - **`DuplexTurn-Ultra` vs `ISSEN-EOT v1.2` (`with_msgs`, resolved on all 5/5 metrics):**
    - 14L `l5`: **`-47.4 [-71.1, -22.6] ms`** (resolved) | 13 non-EN `l5`: **`-40.2 [-64.4, -15.2] ms`** (resolved) | 14L `c300`: **`-1.29 [-1.83, -0.77] pts`** (resolved) | `en_all_v11` `l5`: **`-140.8 [-234.1, -49.7] ms`** (resolved) | `en_all_v11` `c300`: **`-2.17 [-3.28, -1.10] pts`** (resolved). Note: on single-split `en_v10`, `Ultra` wins `c300` (`8.51%` vs `8.79%`) but is slower on `en_v10 l5` (`559.8 ms` vs `499.8 ms`). Against `ISSEN-EOT v1.2`'s author-published `615.1 ms` 14L / `588.5 ms` 13 non-EN, Ultra leads by `17.7 ms` and `3.8 ms`.
  - **`DuplexTurn-Ultra` vs `ISSEN-EOT v1.2` (`audio_only`, resolved on 4/5 metrics):**
    - 14L `l5`: **`-37.2 [-63.4, -9.4] ms`** (resolved) | 14L `c300`: **`-2.29 [-2.98, -1.61] pts`** (resolved) | `en_all_v11` `l5`: **`-216.2 [-300.9, -132.5] ms`** (resolved) | `en_all_v11` `c300`: **`-5.89 [-7.48, -4.36] pts`** (resolved) | 13 non-EN `l5`: `-23.4 [-50.3, +5.8] ms` (not resolved).
  - **`DuplexTurn-Large v2` vs `ISSEN-EOT v1.2` (`with_msgs`):** 14L `c300` **`-1.87 [-2.73, -1.03] pts`** (resolved), `en_all_v11` `l5` **`-138.0 [-238.8, -41.4] ms`** (resolved), 14L `l5` `-21.2 [-49.5, +7.4] ms` (not resolved).
  - **`DuplexTurn-Small v2` vs `ISSEN-EOT v1.2` (`with_msgs`):** 14L `c300` **`-0.98 [-1.79, -0.17] pts`** (resolved), 14L `l5` `-8.5 [-36.9, +19.9] ms` (not resolved).
- **Per-Language `DuplexTurn-Ultra` vs `ISSEN-EOT v1.2` (`with_msgs`, `c300` / `l5 ms`; Ultra beats ISSEN on 13 of 14 languages on `l5`):**
  `ar` `14.09% / 571.1` vs `14.60% / 660.3` (`-89.3 ms`) | `de` `10.40% / 642.7` vs `10.75% / 662.3` (`-19.6 ms`) | `en` `16.13% / 762.7` vs `18.49% / 918.2` (`-155.5 ms`) | `es` `13.05% / 549.4` vs `14.22% / 634.6` (`-85.2 ms`) | `fr` `7.17% / 403.7` vs `8.78% / 444.4` (`-40.7 ms`) | `hi` `16.12% / 483.5` vs `13.95% / 479.8` (`+3.7 ms`) | `id` `23.10% / 816.2` vs `23.63% / 872.3` (`-56.1 ms`) | `it` `17.55% / 658.8` vs `18.71% / 717.0` (`-58.2 ms`) | `ja` `4.90% / 296.6` vs `6.34% / 334.1` (`-37.5 ms`) | `ko` `10.47% / 466.8` vs `12.83% / 497.1` (`-30.3 ms`) | `nl` `10.96% / 598.5` vs `12.75% / 623.6` (`-25.1 ms`) | `pt` `14.53% / 553.9` vs `14.53% / 644.8` (`-90.9 ms`) | `tr` `20.94% / 854.7` vs `23.42% / 879.7` (`-24.9 ms`) | `zh` `25.00% / 705.2` vs `31.25% / 776.1` (`-70.8 ms`).

---

## 3. Real Speakerphone Echo (`AEC-Challenge blind_test_set`), Strictly 0-Leak VAP & Backchannels, and Official `TurnBench v2`

| Model (Default Thr, 3-Tick Persistence: 120 ms @ 40 ms or 240 ms @ 80 ms, 320 ms Warmup) | Real `AEC` 800 Raw Echo FA (↓) | Real `AEC` 800 Raw DT Caught (↑) | `AEC` ROC-AUC (↑) | Strictly 0-Leak `HV` VAP NLL (49 calls, 11 spks incl. `hv_0`, ↓) | `otoSpeech` Test (28 test spks: 0-leak on Large/Small, adapter-disjoint on Ultra) | Official `TurnBench v2` Dev (`EOT +0/+200/+500` · `INT +0/+200/+500`, ↑) |
|---|---|---|---|---|---|---|
| **`DuplexTurn-Ultra`** (`0.75`, SDK `80 ms` / single-pass 50 Hz) | **`8/400`** (`2.00%`) SDK · `9/400` (`2.25%`) single-pass | **`400/400`** (`100.0%`) both | **`0.9981`** *(single-pass)* | **`1.4958` nats** | **`1/54`** (`1.85%`) / **`36/46`** (`78.3%`) *(adapter-disjoint)* | **`89.14% / 89.88% / 89.79%`** · **`73.09% / 89.53% / 93.88%`** |
| **`DuplexTurn-Large / Small v2`** (`0.90`, 40 ms 0-leak S2) | **`9/400`** (`2.25%`) | **`396/400`** (`99.0%`) | n/a (SDK) | **`1.5905` nats** | **`0/54`** (`0.0%`) / `28/46` (`60.9%`) | `55.19% / 67.82% / 57.35%` · `55.26% / 74.87% / 79.30%` |
| **`DuplexTurn-Nano v2`** (`=v2.1`, `0.75`, 40 ms INT8) | **`7/400`** (`1.75%`) | **`397/400`** (`99.25%`) | n/a (SDK) | `2.441` *(v2.1 HV-dev)* | `0/250` / `84/101` *(sess-disj shards 35..39)* | n/a |
| `ISSEN-EOT v1.2` *(like-for-like repro)* | `121/400` @ `0.75` · `48/400` @ `0.90` · `17/400` @ `0.95` | `399/400` @ `0.75` · `379/400` @ `0.90` · `317/400` @ `0.95` | `0.9705` | n/a | n/a | `89.14% / 89.88% / 89.79%` · `73.38% / 89.58% / 93.97%` *(author pub: `90.50% / 89.91%`)* |
| *Ref: `PatientDeskAI/kuroko` (EN-only)* | `355/400` *(single-win)* | n/a | n/a | n/a | n/a | `~87.1%` *(Kuroko-2 lit.)* |

- **`Ultra` AEC streaming (`StreamingTurnDetector`, `80 ms` tick, `6 s` rolling window, `@ 0.75`, 3-tick = 240 ms, 320 ms warmup):** Across all 800 raw recordings (`ultra_sdk_streaming_aec800.json`), achieves **`8/400` (`2.00%`) FA, `400/400` (`100.0%`) DT, `0/400` onset `BACKCHANNEL` (`<= 320 ms`), and `3/400` (`0.75%`) any-tick `BACKCHANNEL`**. Single-pass `predict_stereo` (120 ms persistence): `bg_075` = `9/400` FA & `400/400` DT (`0.9981` AUC); `bg_085` = `8/400` FA & `400/400` DT; `int_dir @ 0.90` = `5/400` FA & `391/400` DT.
- **`Large / Small v2` onset backchannel verification:** Streamed through `StreamingTurnDetector` (40 ms, `0.90`), `0/400` echo-only clips emit `BACKCHANNEL` during the first `320 ms` warmup (note: the 320 ms gate blocks every earlier tick, so `0/400` verifies the boundary tick at 320 ms; stopping at first `BARGE_IN` matching Ultra's rule gives `15/400` any-tick `BACKCHANNEL`, or `18/400` continuing past a `BARGE_IN`).
- **Same-corpus & `Ultra` `otoSpeech` caveats:** Training echo clips come from other sessions of `AEC-Challenge` (`0/200` session/mic overlap; `38` blind clips reuse training far-end prompts and `23` reuse dev far-end prompts); real hardware AEC-in-the-loop devices remain untested. On `otoSpeech`, `Ultra`'s frozen `ISSEN-EOT v1.2` base weights were trained on `otoSpeech` upstream, so the `28`-speaker split is strictly disjoint only for DuplexTurn's own Stage-2 training (`Large`/`Small` Stage-2 and `Ultra`'s adapter).

---

## 4. Secondary Benchmarks: `SmartTurn v3.2 Test` (31,527 Clips) & `Easy-Turn-Testset` (600 Clips)

| Model | `SmartTurn v3.2` Pooled AUC (↑) | `SmartTurn v3.2` 14-Core Mean AUC (↑) | `Easy-Turn-Testset` All AUC (600 clips, ↑) | `Easy-Turn-Testset` Real Speech AUC (300 clips, ↑) |
|---|---|---|---|---|
| **`DuplexTurn-Ultra`** | `0.9829` | **`0.9886`** | `0.9664` | **`0.9864`** |
| **`DuplexTurn-Large v2`** | `0.9616` | `0.9655` | `0.9625` | `0.9710` |
| **`DuplexTurn-Small v2`** | `0.9630` | `0.9674` | `0.9444` | `0.9659` |
| **`DuplexTurn-Nano v2`** (`=v2.1`) | n/a | `0.9486` | n/a | n/a |
| `ISSEN-EOT v1.2` *(like-for-like)* | **`0.9844`** | **`0.9898`** | **`0.9698`** | **`0.9894`** |
| `Smart Turn v3.2` *(8M, BSD-2)* | n/a | `0.9849` | n/a | n/a |

*Overlap disclosure:* All four DuplexTurn tiers included 23-language `Smart Turn v3.1` (`0` exact PCM duplicates vs `v3.2-test`), and `Ultra`/`Large`/`Small` included `ASLP-lab/Easy-Turn-Trainset` (strictly disjoint from `Easy-Turn-Testset`).

---

## 5. Measured End-to-End Streaming Latency (`B=1`, Raw NumPy In to Probs Out, Including Mel)

### Single-Stream GPU Latency (Idle RTX 5090, `B=1` Eager, BF16, End-to-End)
| Model | Mono / EoU (`p50`, `p95`) | Duplex / Stereo (`p50`, `p95`) |
|---|---|---|
| **`DuplexTurn-Ultra`** (`4B`, `745 MB` adapter) | `2s`: `18.85 ms` (`18.98`) · `4s`: `20.10 ms` (`20.13`) · `6s`: `22.46 ms` (`22.49`) · `8s`: `23.23 ms` (`23.27`) · full `15s` streaming tick: `67.65 ms` (`67.72`) | `6s` stereo + 480 ms Echo-JEPA: **`56.37 ms`** (`58.16`; detector tick `56.45 ms` p50 / `61.60 ms` max) |
| **`DuplexTurn-Large v2`** (`2.14B`, `4.29 GB`) | `6s` EoU: **`16.15 ms`** (`16.26`) | `6s` duplex-only: **`5.65 ms`** (`5.68`) |
| **`DuplexTurn-Small v2`** (`0.89B`, `1.78 GB`) | `6s` EoU: **`14.58 ms`** (`15.16`) | `6s` duplex-only: **`5.67 ms`** (`5.70`) |
| *Ref: `ISSEN-EOT v1.2` (like-for-like)* | `2s/4s/6s/8s`: `18.9 / 20.3 / 22.6 / 23.4 ms` | `6s` stereo: `48.2 ms` *(no Echo-JEPA)* |

### CPU ONNX Latency (`DuplexTurn-Nano v2` `=v2.1`, Zero PyTorch)
Measured on an idle AMD Ryzen 7 9800X3D (ORT `1.31.1`, warmed 160 ticks past the 6.0 s wrap):
- **1-ch EoU (`21.05 MB` INT8):** `1 / 4 / 8` threads = `3.36 /` **`1.30`** `/ 1.02 ms` isolated (`1.43 ms` dual-graph at 4t).
- **2-ch Duplex + VAP (`24.44 MB` INT8):** `1 / 4 / 8` threads = `3.71 /` **`1.57`** `/ 1.28 ms` isolated (`1.73 ms` dual-graph at 4t).

---

## 6. Licensing, Attribution & Limitations

- **License:** Apache-2.0 (`LICENSE`). All base models and distillation teachers are Apache-2.0 (`Voxtral-Mini-4B-Realtime-2602`, `isseninc/issen-eot` v1.1/v1.2, `Qwen3-ASR-1.7B/0.6B`, `p99lab/turn-1`, `openai/whisper-small` / `whisper-base` HF Apache-2.0 / MIT upstream). Zero non-commercial datasets or models (`VoxTurn`, `TurnBench`) were used in training, distillation, or checkpoint selection. See `THIRD_PARTY_NOTICES.md` for full attributions, Open Yap 1K DUA, and Smart Turn v3.1 Google Chirp 3 HD §17 notices.
- **Basis §7 Attribution:** *Developed using Basis Conversations 1500, published by Basis* (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`).
- **Known Limitations:**
  - `DuplexTurn-Ultra` adds `+8.2 ms` on 6 s stereo (`56.37 ms` vs `ISSEN-EOT v1.2`'s `48.2 ms`) for its Echo-JEPA world model, runs streaming at `80 ms` ticks (`12.5 Hz`) to stay real-time on RTX 5090, requires a GPU with >= 10 GB VRAM, ties `ISSEN-EOT v1.2` on Hindi (`+3.7 ms`), and is slower on `en v1.0 l5` (`559.8 ms` vs `499.8 ms`) while beating it on 13 of 14 languages.
  - `Large v2` and `Small v2` 0-leak Stage-2 (`5.65 ms`, `9/400` raw AEC FA, `1.5905` nats HV VAP, `0/54` BC FA) trail `Ultra` on TurnBench v2 (`67.82% / 74.87%` vs `89.88% / 89.53%`) and on 0-leak `otoSpeech` interruption recall (`28/46` = `60.9%` vs `Ultra` `36/46` = `78.3%`).
  - `p99lab/turn-1` still leads Korean `c300` (`8.64%` vs `Ultra` `10.47%`).
  - On `smart-turn-v3.2-test`, `Ultra` (`0.9886`) beats `Smart Turn v3.2` (`0.9849`) on the 14 core languages; `Smart Turn v3.2` (`8.3 MB`, 23 languages) leads on its 9 extra languages (`0.9781` 23-lang mean) and `ISSEN-EOT v1.2` (`0.9844` pooled / `0.9898` 14-core / `0.9698` Easy-Turn) slightly edges `Ultra` (`0.9829` / `0.9886` / `0.9664`).
  - `LiveKit v1.1` (proprietary) and `LiveKit v1.1-mini` (LiveKit license) report strong closed/non-Apache scores (`13.4%` EN; `744 ms` 14L `l5` mini).
  - `Nano` retains audited `v2.1` weights (`Nano v3` regressed on `eot-bench` and was held back).
  - `AEC-Challenge` is same-corpus held-out (`38` blind files reuse training far-end prompts and `23` reuse dev far-end prompts), and real hardware AEC-in-the-loop devices are untested.
