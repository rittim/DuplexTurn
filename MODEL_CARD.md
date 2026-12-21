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
- qwen3-asr
- whisper
- onnx
---

> **Naming & release status note:** Pre-registration logs and early benchmark JSON artifacts were recorded under the working name `OpenTurn` prior to the public release rename to `DuplexTurn`. All seven `DuplexTurn v2.1` weight artifacts (`Large v2.1`, `Small v2.1`, `Nano v2.1`) are live on Hugging Face (`neilonix88/DuplexTurn`, immutable weights revision `bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8`), with existing `v1.0` paths preserved untouched for older SDKs (`<= 2.0.1`). Always pin `revision="bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8"` in production.

# DuplexTurn v2.1: Apache-2.0 14-Language Audio Turn-Taking Family (`Large` / `Small` / `Nano`)

**DuplexTurn v2.1** is a 3-tier, Apache-2.0, audio-native real-time turn-taking model family built with a **zero-interference 2-stage architecture** across all three tiers (`max |Δp_eou| == 0.0` between Stage 1 and Stage 2):
- **`DuplexTurn-Large v2.1` (`2.05B`, GPU)** and **`DuplexTurn-Small v2.1` (`0.79B`, GPU):** Preserve Stage-1 `Qwen3-ASR` EoU weights **byte-identical to v1.0** (`Δ = 0.0` across all `709` / `613` shared tensors), paired with Stage-2 **`EchoJEPADuplexAdapterLarge`** (`9.91M` / `9.83M` params, causal 480 ms Echo-JEPA + attention-pooled full-band `audio_tower` gated MLP fusion) trained on real room echo (`AEC-Challenge`) plus frame-aligned real human overlaps and 256-class VAP (`HarperValleyBank` + `otoSpeech`).
- **`DuplexTurn-Nano v2.1` (`23.9M`, CPU / Browser WASM INT8 ONNX):** Standalone **40 ms (25 Hz) strictly causal KV-cached Hybrid 4-Causal + 2-Bidirectional Whisper-base encoder + Causal LeJEPA + 480 ms Action-Conditioned Echo-JEPA** (`21.05 MB` EoU / `24.44 MB` Duplex INT8 ONNX, zero PyTorch dependency).

| Tier | Backbone | Params | Release Artifact | End-to-End Runtime (`B=1 p50`, incl. mel) | 14-Config `eot-bench` (`c300 / c600`, strictly causal) | SDK `AEC` Streaming @ Default `0.75` (`8 s` crop / raw full rec) | Session-Disjoint `otoSpeech` Shards 35..39 @ `0.75` (BC FA / INT Caught) |
|---|---|---|---|---|---|---|---|
| **`DuplexTurn-Large v2.1`** | `Qwen/Qwen3-ASR-1.7B-hf` (`bcd2b5b7`) + Echo-JEPA | `2.05B` (`9.91M` duplex) | `4.12 GB` `.safetensors` | RTX 5090 eager: `9.36 ms` duplex (6 s), `17.27 ms` EoU (8 s), `26.46 ms` both | **`13.78% / 5.43%`** *(byte-identical to v1.0)* | `16/400` / `16/400` FA · **`400/400`** DT | `13/250` (vs v1 `42/250`) / `81/101` (vs v1 `83/101`) |
| **`DuplexTurn-Small v2.1`** | `Qwen/Qwen3-ASR-0.6B-hf` (`7f1569a4`) + Echo-JEPA | `0.79B` (`9.83M` duplex) | `1.60 GB` `.safetensors` | RTX 5090 eager: `7.10 ms` duplex (6 s), `15.23 ms` EoU (8 s), `22.31 ms` both | `14.57% / 6.01%` *(byte-identical to v1.0)* | `9/400` / `14/400` FA · `400` / `399` DT | `7/250` (vs v1 `22/250`) / `78/101` (vs v1 `78/101`) |
| **`DuplexTurn-Nano v2.1`** | `openai/whisper-base` 4C+2B 40 ms + LeJEPA + Echo-JEPA | `23.9M` (`3.28M` duplex) | **`21.05 MB`** EoU / **`24.44 MB`** Duplex INT8 ONNX | CPU 4t: **`1.30 / 1.57 ms`** isolated (`1.43 / 1.73 ms` dual-graph) per 40 ms tick | **`19.89% / 7.70%`** *(strictly causal; tied w/ v2.0 & v1 14-cfg; +0.82 worse than v1 on 13L)* | **`6/400`** / **`7/400`** FA · `396` / `397` DT | **`0/250`** (vs v1 `19/250`) / **`84/101`** (vs v1 `66/101`) |

**Key capabilities and honest trade-offs:**
- **Backchannel rejection on session-disjoint `otoSpeech` shards 35..39 (`37` sessions, `250` BC / `101` INT / `518` VAP `3.2 s` heuristic-labeled clips; 48/68 speakers also appear in train/dev shards):** At default `interrupt_thr=0.75` in live `StreamingTurnDetector` execution, every v2.1 tier cuts backchannel false barge-ins dramatically relative to v1.0 (`Nano 0/250` vs `19/250`; `Small 7/250` vs `22/250`; `Large 13/250` vs `42/250`, all McNemar `p <= 0.0007`). For streaming interruption capture, **Nano improves significantly (`84/101` vs `66/101`, `p = 0.0005`), Small ties v1.0 (`78/101` vs `78/101`), and Large trails v1.0 slightly (`81/101` vs `83/101`, `p = 0.83`)**. Note that this split is session-disjoint for v2.1 Stage-2 adapters and Nano Stage-1, while v1-era Stage-1 / teacher training used ~1,120 of 1,125 `otoSpeech` conversations with no surviving session manifest, so frozen Stage-1 exposure cannot be ruled out.
- **VAP trade-offs:** On `1,740` independent moments sampled from `145` call-disjoint (not speaker-disjoint) HarperValleyBank selection-split calls at equal `3.2 s` context, all three v2.1 tiers are `0.18-0.26` nats worse than v1.0 (`Large 2.427 vs 2.183`, `Small 2.430 vs 2.246`, `Nano 2.441 vs 2.183` nats; `0.25-0.29` nats gap at 6 s). On session-disjoint `otoSpeech` (`518` clips, where all models are ~1 nat worse than on HV), Large and Small v2.1 improve over v1.0 (`3.435 vs 3.750`, `3.507 vs 3.684` nats), while Nano v2.1 is `0.025` nats lower (`3.443 vs 3.468`, no CI) with slightly lower shift AUC (`0.9723 vs 0.9756`).
- **Nano v2.1 strictly causal 40 ms EoU & CPU cost:** Moving to 40 ms native ticks eliminates v2.0's containing-tick future audio lookahead, yielding **`19.89% / 7.70%`** on 14-config `eot-bench v1.1` (`19.44% / 7.61%` on 13L). This ties v2.0 strictly causal (`-0.17 [-0.67, +0.32]`) and v1.0 on 14-config (`+0.51 [-0.20, +1.21]` audit / `+0.52 [-0.18, +1.23]` stored), is **resolved worse than v1.0 on 13L (`+0.82 [+0.09, +1.56]`, `es +2.83`)**, and beats `Smart Turn v3.2` (`35.93% / 12.82%`) by `16.04` pts across all 14 languages. Because ticks fire at 25 Hz (40 ms) instead of 12.5 Hz (80 ms), per-second CPU usage is **~2x v2.0** (`32.5-35.8 ms/s` EoU, `39.3-43.3 ms/s` Duplex at 4 threads).
- **AEC streaming (`8 s` centre crop vs raw full recordings) & 320 ms warm-up gate:** `StreamingTurnDetector` with SDK default `interrupt_thr=0.75`, `bargein_confirm_ticks=3`, `bargein_warmup_ms=320.0`, `require_int_gt_bc=True`, and unpadded growing `min(t, 6 s)` windows on GPU eliminates start-of-stream echo `BACKCHANNEL` bursts (`0/400` in the first 320 ms). On the `8 s` centre crop (`load_blind_pairs`), echo false barge-ins at default `0.75` (`0.65` gate) are `6/400` (`7`) Nano, `9/400` (`14`) Small, and `16/400` (`18`) Large; on **raw full recordings from `t = 0`** (`6.76-20.56 s`, mean `11.34 s`), they are **`7/400` (`13`) Nano, `14/400` (`15`) Small, and `16/400` (`20`) Large** with `397 / 399 / 400` DT caught.
- **Pre-registration outcomes (disclosed transparently):** Pre-registered bars (`da2dde7` / `7e584fd`) had mixed results: **Bar 5** (Nano EoT improves on v2.0 to `<= 19.5%`) **missed** at `19.89%`; **Bar 4** (HV VAP `<= 2.28` nats) passed only on the selection sampler (`2.17-2.27`), not on independent HV moments (`2.43-2.44`); **Bar 1** (AEC FA `<= 10/400` Nano, `<= 16/400` GPU at `0.65`) passed on the 6 s / padded crop, while the shipped unpadded SDK gives Large `18/400` on the 8 s crop and `13/400` (Nano) / `20/400` (Large) on raw full recordings at `0.65`.

---

## 1. Architecture & Artifacts

- **Stage 1 (Semantic EoU Backbone + Head):**
  - `DuplexTurn-Large v2.1` / `DuplexTurn-Small v2.1`: Identical to v1.0 (`Qwen3-ASR` LoRA `r=256, α=512` merged into base weights; 8 s window, 4 kHz low-pass for EoU, 14 languages; `709` / `613` shared tensors verified `Δ = 0.0`).
  - `DuplexTurn-Nano v2.1`: Hybrid **4-layer KV-cached chunk-causal 50 Hz ALiBi `openai/whisper-base` encoder (40 ms / 2-token native step, `slot_ring` `[1, 149, 512]` = 150 slots = 6.0 s) + 2 full bidirectional Whisper layers** + attention-pooled 3-class EoU head, trained with Causal LeJEPA + SIGReg and ensemble distillation from frozen `DuplexTurn-Large` (1.7B) + v1 Nano across real two-party English (`HarperValleyBank` + `otoSpeech`), 14-language `YODAS` + 11 non-English `YODAS2`, and 23-language `Smart Turn v3.1`.
  - `FILLER_HESITATION` uses a keyword heuristic on pause holds.
- **Stage 2 (Frozen-Backbone 480 ms Action-Conditioned Echo-JEPA):**
  - 100% of Stage-1 weights are frozen (`max |Δp_eou| == 0.0` across all three tiers).
  - `Large v2.1` & `Small v2.1` (`EchoJEPADuplexAdapterLarge`, `9.91M` / `9.83M` params, `format="duplexturn-gpu-v2.1"`): Causal 25 Hz 480 ms Echo-JEPA stem (`d=384, 6 heads, 3 RoPE blocks`) fused via attention pooling and a gated MLP (`refine_gate * refine([h_last, h_at])`) with the frozen full-band `Qwen3-ASR` `audio_tower`, trained on real `AEC-Challenge` room echo + frame-aligned `HarperValleyBank` (call-disjoint 90% train) & `otoSpeech` (`shards 00..31` train) overlaps and 256-class VAP.
  - `Nano v2.1` (`3.28M` duplex params, 40 ms native tick): Causal 25 Hz 480 ms Echo-JEPA adapter fused with frozen layer-4 50 Hz user states on the same Stage-2 training mix.
- **Two-Stage Action Trigger (`duplexturn.core.TwoStageTrigger`, rule-based):**
  - Listening (`agent_speaking=False`): `PREFILL` at `p_complete >= 0.65` (or VAP shift `>= 0.65`), `COMMIT` at `>= 0.88` (`0.95` when `p_filler >= 0.45`), `CANCEL_PREFILL` at `<= 0.35`. RMS energy gate (`1e-3`, about `-60 dBFS`) holds silence at `WAIT`.
  - Speaking (`agent_speaking=True`): Default `bargein_warmup_ms=320.0` suppresses both `BACKCHANNEL` and `BARGE_IN` during the first 320 ms of playback (and re-arms after each fired `BARGE_IN`), followed by `BARGE_IN` (SDK default `interrupt_thr=0.75`, `bargein_confirm_ticks=3`, `require_int_gt_bc=True`; pre-registered AEC gate used `0.65`) and `BACKCHANNEL` (`p_backchannel >= 0.50`).

| Artifact (HF Path, rev `bbbeb0155a2c`) | Backbone (Pinned HF Revision) | Duplex Params | File Size (bytes) | Tensors | MD5 | SHA-256 (prefix) | Stage-1 EoU Parity |
|---|---|---|---|---|---|---|---|
| **`DuplexTurn-Large v2.1`** (`weights/duplexturn-large-v2.1/model.safetensors`) | `Qwen/Qwen3-ASR-1.7B-hf` (`bcd2b5b7`) | `9,909,384` (`9.91M`) | `4,115,867,836` | `795` | `d60a213d5aadcbdfce27d7430817dbeb` | `1ed6a8ea2111c378` | Byte-identical to v1 (`Δ = 0.0`) |
| **`DuplexTurn-Small v2.1`** (`weights/duplexturn-small-v2.1/model.safetensors`) | `Qwen/Qwen3-ASR-0.6B-hf` (`7f1569a4`) | `9,827,208` (`9.83M`) | `1,604,261,868` | `699` | `3655e814e57b9f8839af23bab274e16c` | `698581a3fe415fc7` | Byte-identical to v1 (`Δ = 0.0`) |
| **`DuplexTurn-Nano v2.1` `.safetensors`** (`weights/duplexturn-nano/model_v21.safetensors`) | `openai/whisper-base` (`e37978b9`, Apache-2.0 / MIT) | `3,278,595` (`3.28M`) | `95,737,820` | `173` | `8180a82d184481a62e1404c7f75f61ec` | `ab46b3000602b443` | Batched vs streaming `<= 7.2e-6` up to 37.3 s |
| **`DuplexTurn-Nano v2.1` EoU INT8 ONNX** (`weights/duplexturn-nano/onnx/duplexturn_nano_v21_eou_int8.onnx`) | `openai/whisper-base` 40 ms Hybrid (`e37978b9`) | n/a (1-ch EoU) | `21,047,374` | ONNX | `d5dafd5cc755bf8a7f106862bad925d7` | `c0d57d7ed227ec49` | FP32 ONNX vs PT `<= 2.0e-5` |
| **`DuplexTurn-Nano v2.1` Duplex INT8 ONNX** (`weights/duplexturn-nano/onnx/duplexturn_nano_v21_duplex_int8.onnx`) | `openai/whisper-base` 40 ms Hybrid (`e37978b9`) | `3,278,595` (`3.28M`) | `24,442,457` | ONNX | `bdce9c3bf3abc4464a652bfdcbd3c412` | `ab9b882beb4b1fce` | EoU-graph vs Duplex-graph EoU `Δ = 0.0` |
| **`DuplexTurn-Nano v2.1` EoU FP32 ONNX** (`weights/duplexturn-nano/onnx/duplexturn_nano_v21_eou_fp32.onnx`) | `openai/whisper-base` 40 ms Hybrid (`e37978b9`) | n/a (1-ch EoU) | `82,686,719` | ONNX | `0a261c9dc0d691139e39cedf1c2b5fc1` | `91f7bbd926372a7d` | PT vs FP32 ONNX `<= 2.4e-7` |
| **`DuplexTurn-Nano v2.1` Duplex FP32 ONNX** (`weights/duplexturn-nano/onnx/duplexturn_nano_v21_duplex_fp32.onnx`) | `openai/whisper-base` 40 ms Hybrid (`e37978b9`) | `3,278,595` (`3.28M`) | `95,847,774` | ONNX | `31b09ade76175d8d03656e74bbb18249` | `baeef83a92a736d6` | EoU-graph vs Duplex-graph EoU `Δ = 0.0` |

*Loader resolution:* `load_model("neilonix88/DuplexTurn", tier="large"|"small", revision=...)` resolves `weights/duplexturn-{tier}-v2.1/model.safetensors` first (leaving v1.0 `weights/duplexturn-{tier}/model.safetensors` untouched for unpinned SDK `<= 2.0.1` users). `load_nano_onnx(..., quantized=False)` refuses to silently fall back to older unversioned FP32 files when v2.1 INT8 files are present in the same directory.

**ONNX Runtime, NumPy & Browser WASM Parity:**
- **ORT `1.31.1` vs `1.32.0`:** Across 197 clips (`30,643` EoU ticks, `26,163` duplex ticks) with identical mel inputs, ORT `1.31.1` and `1.32.0` are **bit-identical (`max |Δ| = 0.0`)** on both INT8 graphs (`pyproject.toml` pins `onnxruntime>=1.31.1,<1.33`). When separate NumPy versions compute the mel (`1.26.4` vs `2.5.5`, NumPy unpinned `>=1.24`), INT8 amplification introduces `max |Δp| = 0.019` EoU / `0.044` barge-in (`0/174` barge-in decision flips; `3/23` one-channel EoU 1-tick shifts; on the 6 site clips, `<= 0.017` EoU / `<= 0.0068` barge-in).
- **Browser WASM (`onnxruntime-web 1.21.0`) & native ORT `1.21.0`:** JS causal mel matches Python NumPy to `3.3e-6` to `6.1e-6` across the six site clips. Against the validated Python ORT `1.32.0` reference (`402` ticks), `onnxruntime-web 1.21.0` WASM reaches **`max |Δp| = 2.51e-2`** with `0` flips on `um`, `done`, `echo`, `mmhm`, and `cutin`, and one single-tick (`100 ms`) boundary shift on `pause` (PREFILL 4.4 vs 4.5 s; `0` sequence mismatches). Note that native arm64 ORT `1.21.0` has a single-tick outlier (`0.356` vs ORT `1.32.0`, `0.343` vs WASM `1.21.0` on `cutin` `6.2 s`, changing no action); `DuplexTurnSite/tools/parity.mjs` therefore tests `onnxruntime-web 1.21.0` WASM directly against the ORT `1.32.0` reference.

---

## 2. Primary Real-Speech Benchmark: `livekit/eot-bench-data` rev `ae834af9e9` (v1.1)

**Pre-Registration & Reuse Disclosure:** `Large v2.1` and `Small v2.1` reuse v1.0 Stage-1 EoU weights untouched (`Δ = 0.0`, originally pre-registered in `1d5d67c`). `Nano v2.1` weights and eval plan were committed to git (`da2dde7` / `7e584fd`) prior to scoring; however, `eot-bench v1.1` was previously viewed during Push 3/4/5/6/7 development (including three Push 7 v2.0 candidates), so Nano v2.1 is not a first-look benchmark. All Nano v2.1 scores below are **strictly causal** (40 ms ticks ending `<= t`, zero future audio, verified bit-identical from raw audio through shipped INT8 ONNX). Lower cut-off rate (%) is better.

| Benchmark Slice (`c300 / c600`) | `DuplexTurn-Large v2.1` *(1.7B, =v1)* | `DuplexTurn-Small v2.1` *(0.6B, =v1)* | `DuplexTurn-Nano v2.1` *(INT8 40 ms strictly causal)* | `p99lab/turn-1` *(2.3B)* | `VoxTurn v1` *(CC-BY-NC)* | `Smart Turn v3.2` *(8M BSD)* | Legacy Pair |
|---|---|---|---|---|---|---|---|
| **14-Config Mean** (13 v1.0 + zh) | **`13.78% / 5.43%`** | `14.57% / 6.01%` | **`19.89% / 7.70%`** | `14.73% / 6.01%` | `19.27% / 6.98%` | `35.93% / 12.82%` | `15.54% / 5.93%` |
| **13L v1.0 Mean** | **`13.35% / 5.24%`** | `13.99% / 5.83%` | `19.44% / 7.61%` | `14.08% / 5.80%` | `19.14% / 6.92%` | `35.60% / 12.88%` | `15.30% / 5.84%` |
| `en v1.0 general` (400) | `10.64% / 3.83%` | `11.35% / 5.39%` | `15.74% / 6.38%` | `10.64% / 4.54%` | **`8.51%`** `/ 4.26%` | `32.77% / 14.18%` | `10.07% / 3.97%` |
| `en_accented` (800, dataset labels) | **`17.27% / 7.26%`** | `17.71% / 8.14%` | `24.20% / 9.24%` | `19.14% / 8.14%` | `21.56% / 10.01%` | `48.95% / 21.23%` | `18.48% / 8.58%` |
| `en_short` (1,088, dataset labels) | **`25.37% / 11.40%`** | `28.68% / 12.32%` | `33.27% / 14.89%` | `27.94% / 13.24%` | `35.66% / 21.14%` | `52.76% / 26.47%` | `26.84% / 13.42%` |
| **`en_new_rows`** (1,888, dataset labels) | **`20.92% / 9.08%`** | `22.23% / 10.25%` | `28.22% / 11.15%` | `22.71% / 10.87%` | `26.84% / 13.97%` | `50.52% / 24.85%` | `21.40% / 10.81%` |
| **`en_all_v11`** (2,288, dataset labels) | **`17.66% / 7.28%`** | `18.95% / 8.48%` | `23.49% / 10.15%` | `19.05% / 8.76%` | `21.13% / 11.72%` | `44.58% / 21.50%` | `18.16% / 8.48%` |

- **Paired Cluster Bootstrap Contrasts & Weak Spots:**
  - **`DuplexTurn-Large` vs `turn-1`:** **`-0.95 / -0.58`** on 14-config mean (resolved all 5 seeds; `ko` trails `12.04%` vs `8.64%`, `en` tied at `10.64%`); `en_new_rows`: `-1.79` (n.s. at c300) / **`-1.79`** (resolved at c600).
  - **`DuplexTurn-Small` vs `turn-1` & Legacy:** Statistically ties `turn-1` on 14-config mean (`-0.16` c300, identical `6.01%` c600), and is resolved worse than `turn-1` on `ko` (`12.04%` vs `8.64%`, `+3.40`) and than Legacy on `zh` (`+3.29`) and `tr` (`+3.31` BC).
  - **`DuplexTurn-Nano v2.1` vs `Nano v2.0` (strictly causal) & `Nano v1.0`:** Statistically tied with v2.0 causal (`-0.17 [-0.67, +0.32]` on 14-config c300) and with v1.0 on 14-config (`+0.52 [-0.18, +1.23]` stored / `+0.51 [-0.20, +1.21]` audit c300; `+0.29 [-0.07, +0.65]` stored c600), and **resolved worse than v1.0 on 13L (`+0.82 [+0.09, +1.56]` c300; `es +2.83`)**. Trails `VoxTurn v1` on 7 of 13 non-English languages plus `en v1.0`. Beats `Smart Turn v3.2` by **`-16.04 / -5.12` pts** across all 14/14 languages.
- **Per-Language `c300` (`Large` / `Small` / `Nano v2.1 INT8 strictly causal` vs `turn-1` / `Smart Turn v3.2`):** `ar` `14.95 / 15.29 / 18.73` vs `15.98 / 36.43` | `de` `11.96 / 12.82 / 18.89` vs `12.48 / 31.89` | `en` `10.64 / 11.35 / 15.74` vs `10.64 / 32.77` | `es` `14.66 / 14.08 / 22.87` vs `16.13 / 37.10` | `fr` `8.78 / 7.71 / 12.19` vs `10.04 / 31.36` | `hi` `13.41 / 15.76 / 21.74` vs `15.04 / 36.59` | `id` `18.56 / 21.23 / 28.57` vs `19.09 / 39.52` | `it` `17.55 / 17.55 / 23.09` vs `18.71 / 39.03` | `ja` `4.47 / 4.61 / 7.35` vs `5.33 / 32.85` | `ko` `12.04 / 12.04 / 14.40` vs `8.64 / 27.49` | `nl` `12.08 / 12.08 / 18.12` vs `12.98 / 38.26` | `pt` `16.85 / 18.39 / 23.80` vs `18.70 / 37.40` | `tr` `17.63 / 19.01 / 27.27` vs `19.28 / 42.15` | `zh` `19.41 / 22.04 / 25.66` vs `23.19 / 40.13`.

---

## 3. Held-Out Real Hardware Acoustic Echo (`AEC-Challenge blind_test_set`, `B=1` SDK Streaming)

**Protocol:** Evaluated **directly through `duplexturn.StreamingTurnDetector` at `B=1`** across all **800 clips from 200 recording sessions** (`400` echo-only `farend_singletalk` + `400` `doubletalk`, `0/200` session overlap with training), using `TwoStageTrigger(bargein_confirm_ticks=3, bargein_warmup_ms=320.0, require_int_gt_bc=True)`. `Large v2.1` and `Small v2.1` run unpadded growing windows `min(t, 6 s)` at 80 ms hops via `predict_duplex`; `Nano v2.1` INT8 runs 40 ms KV-cached streaming ticks. We report **both** the `8 s` centre crop (`load_blind_pairs`, which keeps the middle 8.0 s) **and** the **raw full recordings streamed from `t = 0`** (`6.76-20.56 s`, mean `11.34 s`, where 99.5% of recordings exceed 8 s). Same-corpus caveat: training clips come from other sessions of `AEC-Challenge`; real hardware AEC-in-the-loop devices are untested.

| Tier (`StreamingTurnDetector`, `B=1`, 3-tick + `INT>BC` + 320 ms warmup) | Eval Span | Echo `BARGE_IN` FA @ `0.75` (SDK Default) | Echo `BARGE_IN` FA @ `0.65` (Gate) | Doubletalk Caught (`0.75` / `0.65`) | Echo `BACKCHANNEL` First 320 ms | Echo `BACKCHANNEL` Any Tick | `site_clips` (`echo` / `mmhm` / `cutin` @ `0.75`) |
|---|---|---|---|---|---|---|---|
| **`DuplexTurn-Nano v2.1` INT8** *(40 ms KV)* | `8 s` centre crop | **`6/400` (`1.50%`)** | **`7/400` (`1.75%`)** | `396/400` / `396/400` | **`0/400`** | `26/400` | `0` BI & `0` BC / `0` BI & `58` BC / **`2.92 s`** |
| **`DuplexTurn-Nano v2.1` INT8** *(40 ms KV)* | Raw full rec (`t = 0`) | **`7/400` (`1.75%`)** | `13/400` (`3.25%`) | `397/400` / `397/400` | **`0/400`** | `49/400` | *(same clips)* |
| **`DuplexTurn-Small v2.1`** *(80 ms unpadded)* | `8 s` centre crop | **`9/400` (`2.25%`)** | `14/400` (`3.50%`) | **`400/400`** / **`400/400`** | **`0/400`** | `22/400` | `0` BI & `0` BC / `0` BI & `4` BC / **`2.64 s`** |
| **`DuplexTurn-Small v2.1`** *(80 ms unpadded)* | Raw full rec (`t = 0`) | `14/400` (`3.50%`) | `15/400` (`3.75%`) | `399/400` / `399/400` | **`0/400`** | `61/400` | *(same clips)* |
| **`DuplexTurn-Large v2.1`** *(80 ms unpadded)* | `8 s` centre crop | `16/400` (`4.00%`) | `18/400` (`4.50%`) | **`400/400`** / **`400/400`** | **`0/400`** | `10/400` | `0` BI & **`5` BC** / `0` BI & `22` BC / **`2.88 s`** |
| **`DuplexTurn-Large v2.1`** *(80 ms unpadded)* | Raw full rec (`t = 0`) | `16/400` (`4.00%`) | `20/400` (`5.00%`) | **`400/400`** / **`400/400`** | **`0/400`** | `16/400` | *(same clips)* |

- **v1.0 & baseline references:** In earlier v2.0 audit 80 ms streaming (6 s crop, 3-tick + `INT>BC` @ `0.65`, no warm-up gate), v1.0 fired `16/400` (`Large`), `19/400` (`Small`), and `8/400` (`Nano`, `400/400` DT). `PatientDeskAI/kuroko` (not echo-trained) scores `0.8540` single-window AUC (`355/400` echo FPR).
- **80-Room Synthetic OOD Echo Reaction (`StreamingTurnDetector`, `B=1`, seed `777`):**
  - `Nano v2.1`: `1,400 ms` median (`61/80` detected, `3/80` pre-onset FA) at `0.65`; `1,740 ms` (`57/80`, `2/80` pre-onset FA) at `0.75`.
  - `Small v2.1`: `1,360 ms` (`51/80`, `3/80` pre-onset FA) at `0.65`; `1,640 ms` (`49/80`, `2/80` pre-onset FA) at `0.75`.
  - `Large v2.1`: `1,440 ms` (`53/80`, **`0/80`** pre-onset FA) at `0.65`; `2,000 ms` (`49/80`, **`0/80`** pre-onset FA) at `0.75`.
  - *Trade-off vs v2.0:* v2.1 is slower and detects fewer synthetic rooms than v2.0 (`Nano v2.0`: `960 ms`, `67/80`; `Large v2.0`: `880 ms`, `69/80` at `0.65`) in exchange for lower real-echo false alarms and strong real human backchannel rejection.

---

## 4. Session-Disjoint `otoSpeech` Shards 35..39 (Head-to-Head v2.1 vs v1.0)

**Protocol & Scope Disclosure:** Built from `otoSpeech` shards `000035..000039` (`37` sessions, `0` session or exact-audio overlap with Stage-2 train `00..31` or dev `32..34`): **`250` backchannels**, **`101` interruptions**, and **`518` 256-class VAP clips** (`3.2 s` clips, labels extracted by the same heuristic Silero-VAD extractor used for training). **Important caveats:** (a) **Not speaker-disjoint:** `48` of `68` speakers also appear in train/dev shards (all 37 sessions contain at least one seen speaker). (b) **Stage-1 exposure unverified:** v1-era Stage-1 and judge training used ~1,120 of 1,125 `otoSpeech` conversations with no dev split and no surviving session manifest, so disjointness is guaranteed only for v2.1 Stage-2 adapters and Nano Stage-1. Evaluated directly through the shipped SDK (`B=1`, `StreamingTurnDetector` with 3-tick, 320 ms warmup).

| Model | Clip BC Acc | Clip INT Acc | INT vs BC AUC | Stream BC False Barge (`0.75` / `0.65`, ↓) | Stream INT Caught (`0.75` / `0.65`, ↑) | `otoSpeech` VAP NLL (↓) | VAP Top-1 | VAP Shift AUC |
|---|---|---|---|---|---|---|---|---|
| **`DuplexTurn-Nano v2.1` INT8** | **`99.20%`** | **`96.04%`** | **`0.9917`** | **`0/250` (`0.0%`)** / **`0/250`** | **`84/101` (`83.2%`)** / `86/101` | `3.4431` nats *(no CI)* | **`23.75%`** | `0.9723` |
| *Ref: `Nano v1.0` INT8* | `92.00%` | `52.48%` | `0.8978` | `19/250` (`7.6%`) / `33/250` | `66/101` (`65.4%`) / `81/101` | `3.4679` nats | `17.76%` | `0.9756` |
| **`DuplexTurn-Small v2.1`** | **`96.40%`** | **`84.16%`** | **`0.9785`** | **`7/250` (`2.8%`)** / `9/250` | `78/101` (`77.2%`) / `80/101` | **`3.5067` nats** | **`20.08%`** | **`0.9800`** |
| *Ref: `Small v1.0`* | `95.60%` | `68.32%` | `0.9453` | `22/250` (`8.8%`) / `28/250` | `78/101` (`77.2%`) / `80/101` | `3.6844` nats | `17.37%` | `0.9725` |
| **`DuplexTurn-Large v2.1`** | **`98.40%`** | **`89.11%`** | **`0.9851`** | **`13/250` (`5.2%`)** / `20/250` | `81/101` (`80.2%`) / `83/101` | **`3.4348` nats** | **`20.66%`** | **`0.9790`** |
| *Ref: `Large v1.0`* | `94.80%` | `65.35%` | `0.9416` | `42/250` (`16.8%`) / `49/250` | `83/101` (`82.2%`) / `86/101` | `3.7503` nats | `18.34%` | `0.9678` |

**HarperValleyBank VAP disclosure (independent moments, 145 selection-split calls, 1,740 moments at equal 3.2 s context):** An independent audit on `1,740` moments from `145` call-disjoint (not speaker-disjoint) HarperValleyBank selection-split calls measured v2.1 VAP at `2.427` (`Large`), `2.430` (`Small`), and `2.441` (`Nano`) nats vs v1.0's `2.183` (`Large`), `2.246` (`Small`), and `2.183` (`Nano`) nats (`+0.18` to `+0.26` nats worse on HV at 3.2 s; `+0.25` to `+0.29` at 6 s; vs unigram `2.974` and persistence `2.907`).

---

## 5. Benchmark: `pipecat-ai/smart-turn-data-v3.2-test` (23 Languages, 96% Synthetic)

**Composition & Overlap Disclosure:** Evaluated on all `31,527` rows for `Nano v2.1` (`11,500` 500/lang sample for GPU tiers & baselines, `rev dfc179241f`). `96.0%` are synthetic TTS (21/23 languages are 100% Google Chirp 3 HD; only `458` of `11,500` sample rows are real speech: `329 eng` + `129 spa`). `Large`/`Small` Stage 1 used Smart Turn v3.1 in English only (`28.1 h`). **`Nano v2.1` Stage 1 trained on Smart Turn v3.1 across all 23 languages**, so the 9 non-core languages are NOT unseen/zero-shot for Nano v2.1 (0 exact PCM duplicates were found against `v3.2-test`). `Smart Turn v3.2` and `VoxTurn v1` lead all DuplexTurn tiers on this synthetic test set.

| Subset | `DuplexTurn-Large v2.1` | `DuplexTurn-Small v2.1` | `DuplexTurn-Nano v2.1` *(INT8 40 ms, 31,527 rows)* | `p99lab/turn-1` | `Smart Turn v3.2` *(8M BSD)* | `VoxTurn v1` *(CC-BY-NC)* |
|---|---|---|---|---|---|---|
| **14 Core Langs: ROC-AUC / Acc@0.5** | `0.9665` / `86.90%` | `0.9610` / `85.94%` | `0.9486` / `82.79%` *(oracle-thr best acc `89.35%`)* | `0.8929` / `75.64%` | `0.9849` / `94.89%` | **`0.9855`** `/ 94.96%` |
| **9 Additional Langs (seen in v3.1 for Nano): ROC-AUC** | `0.9197` | `0.9063` | `0.8866` *(oracle-thr best acc `82.24%`)* | `0.8192` | **`0.9674`** | `0.9538` |
| **All 23 Languages (96% synth): ROC-AUC** | `0.9482` | `0.9396` | `0.9243` | `0.8640` | **`0.9781`** | `0.9731` |

---

## 6. Official `TurnBench` Dev (`mundo-ai/turn-benchmark-dev`, NonCommercial Eval-Only)

`PatientDeskAI/kuroko` (2-channel English, dev settings in-sample) wins TurnBench dev across all DuplexTurn tiers (`INT` `100.0%` @ `7.29%` FP, `EOT` `98.69%` @ `7.90%` FP). Because `Large v2.1` and `Small v2.1` reuse v1.0 Stage-1 EoU weights unchanged, their underlying EoT capability is unchanged from v1.0 (`20.22%` @ `1.32%` FP / `14.50%` @ `0.56%` FP at conservative `hv-en` thresholds `0.784 / 0.838`; lower thresholds raise EoT recall to `73%` only by raising FP to `18-20%` against the `7.5%` target). On TurnBench `INT` (scored 1-tick), v2.1 Stage-2 adapters drop to `49.0%` (`Large`, `3.1%` FP) and `64.0%` (`Small`, `5.1%` FP) vs v1.0's `83.57%` (`6.11%` FP) and `78.10%` (`4.77%` FP). `Nano v2.1` has not been evaluated on TurnBench dev. `Large` and `Small` also failed the pre-registered OpenYap EN 12k hard gate (`0.8569` / `0.8491` vs `judge-v9` `0.8568`, lower bound below `-0.002`; nominated under explicit exception).

---

## 7. Measured End-to-End Streaming Latency (`B=1`, Raw NumPy In to Probs Out, Including Mel)

### CPU ONNX Latency (`DuplexTurn-Nano v2.1`, Zero PyTorch)
Measured on an idle **AMD Ryzen 7 9800X3D** (ORT `1.31.1`, warmed 160 ticks past the 6.0 s wrap). We report both **isolated single-graph** subprocess runs (`scripts/benchmark_nano_cpu.py`, `OMP_NUM_THREADS=1`, `scripts/latency_benchmark_nano_cpu.json`) and a **dual-graph process** holding both graphs with default BLAS threads (`sdk_verify_v21.json`, closer to a live voice agent). Stateless `predict()` on a full 6 s window replays 150 ticks (`196 ms` at 4t). Because v2.1 runs at 40 ms (25 ticks/s) rather than 80 ms (12.5 ticks/s), per-second CPU usage is ~2x v2.0 (`39-43 ms/s` duplex at 4t vs ~20 ms/s in v2.0).

| Model & Process Mode (INT8 ONNX, CPU-Only) | Size | ORT Threads | `p50` | `p95` | `p99` | CPU Budget / Audio Sec |
|---|---|---|---|---|---|---|
| **`Nano v2.1` 1-ch EoU** (isolated single-graph, `OMP=1`) | `21.05 MB` | `1 / 4 / 8` | `3.36 /` **`1.30`** `/ 1.02 ms` | `3.41 / 1.36 / 1.11 ms` | `3.45 / 1.40 / 1.19 ms` | `84.0 / 32.5 / 25.5 ms/s` |
| **`Nano v2.1` 2-ch Duplex + VAP** (isolated single-graph, `OMP=1`) | `24.44 MB` | `1 / 4 / 8` | `3.71 /` **`1.57`** `/ 1.28 ms` | `3.74 / 1.58 / 1.36 ms` | `3.84 / 1.60 / 1.37 ms` | `92.8 / 39.3 / 32.0 ms/s` |
| **`Nano v2.1` 1-ch EoU / 2-ch Duplex** (dual-graph process, default BLAS) | `45.5 MB` | `1 / 4` | `3.65-3.70 / 1.43 ms` (EoU) · `4.00-4.09 / 1.73 ms` (Dup) | `3.88 / 1.47` · `4.26 / 1.82` | n/a | `35.8 / 43.3 ms/s` (4t) |
| *Ref: `DuplexTurn-Nano v1.0` INT8* (6 s full window, earlier JSON) | `21.0 / 23.8 MB` | `4` | `10.29 / 12.77 ms` | `10.37 / 12.89 ms` | `10.70 / 13.05 ms` | `128.6 / 159.6 ms/s` (12.5 Hz) |
| *Ref: `Smart Turn v3.2` INT8* (8 s full window; earlier harness) | `8.3 MB` | `1 / 4 / 8` | `19.53 / 6.70 / 4.60 ms` | `19.66 / 6.85 / 5.09 ms` | `19.70 / 6.89 / 5.32 ms` | Called once per VAD pause |

### Single-Stream GPU Latency (`DuplexTurn-Large v2.1` & `DuplexTurn-Small v2.1`, RTX 5090, `B=1` Eager, End-to-End via SDK)
Measured directly through `duplexturn.load_model` (`sdk_verify_v21.json`, bf16 eager, raw NumPy in including mel extraction; independent audit reproduced within 0.8 ms). `StreamingTurnDetector` invokes only `predict_duplex` (`6 s`) while the agent speaks and EoU-only `predict(u, None)` (`8 s`) while the user speaks; calling `predict(u, a)` runs both passes.

| Model | `predict_duplex` (6 s, `agent_speaking=True`) | `predict(u, None)` (8 s EoU only) | `predict(u, a)` (Both Passes: 8 s EoU + 6 s Duplex) |
|---|---|---|---|
| **`DuplexTurn-Small v2.1`** (`0.79B`, `1.60 GB`) | **`7.10 ms`** (`p95 7.59`) | `15.23 ms` (`p95 15.36`) | `22.31 ms` (`p95 22.65`) |
| **`DuplexTurn-Large v2.1`** (`2.05B`, `4.12 GB`) | **`9.36 ms`** (`p95 9.55`) | `17.27 ms` (`p95 17.70`) | `26.46 ms` (`p95 26.80`) |

---

## 8. Licensing, Attribution & Limitations

- **License:** Apache-2.0 (`LICENSE`). See `THIRD_PARTY_NOTICES.md` for dataset IDs, revisions, attributions, and compliance notices (including `Qwen3-ASR` Apache-2.0, `openai/whisper-base` rev `e37978b90c` Apache-2.0 / MIT, `espnet/yodas`, `espnet/yodas2`, Microsoft `AEC-Challenge`, `HarperValleyBank`, `otoearth/otoSpeech-full-duplex-280h`, `Smart Turn v3.1` Google Chirp 3 HD / Rime TTS / Google Cloud Service Terms §17 notice, `Chatterbox` Perth watermark, `Silero VAD` MIT, `TurnBench` NonCommercial eval-only, `VoxTurn v1` CC-BY-NC-4.0 eval-only, `Smart Turn v3.2` BSD-2-Clause eval-only, `PatientDeskAI/kuroko` Apache-2.0 eval-only, and the Basis §7 attribution).
- **Basis §7 Attribution:** *Developed using Basis Conversations 1500, published by Basis* (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`).
- **Known Limitations:**
  - `Nano v2.1` ties `Nano v2.0` (causal) and `Nano v1.0` on 14-config `eot-bench` (`19.89% / 7.70%`), is resolved worse than `Nano v1.0` on 13L (`+0.82`, `es +2.83`), trails `VoxTurn v1` on 7 of 13 non-English languages plus `en v1.0`, and uses ~2x the per-second CPU budget of `Nano v2.0` (`40 ms` vs `80 ms` ticks).
  - On `HarperValleyBank` (`1,740` independent moments from `145` call-disjoint, non-speaker-disjoint selection-split calls), v2.1 VAP is `0.18-0.26` nats worse than v1.0 at 3.2 s (`2.43-2.44` vs `2.18-2.25`; `0.25-0.29` nats at 6 s). On session-disjoint `otoSpeech` (`518` clips), Large and Small improve over v1.0, while Nano's `0.025`-nat difference has no CI and slightly lower shift AUC (`0.9723` vs `0.9756`).
  - On `AEC-Challenge` raw full recordings (`6.76-20.56 s`), echo false alarms are higher than on the 8 s centre crop (`7/400` Nano, `14/400` Small, `16/400` Large at default `0.75`; `13 / 15 / 20` of 400 at `0.65`), and `Large v2.1` emits `5` `BACKCHANNEL` ticks on the site's pure-echo clip (`P(BC) 0.80`).
  - On `TurnBench dev`, `Kuroko` wins both tasks, and v2.1 Stage-2 `INT` recall dropped to `49.0%` (`Large`) / `64.0%` (`Small`) vs v1.0's `83.6%` / `78.1%` (`Nano v2.1` is untested on TurnBench).
  - On synthetic 80-room OOD reaction, v2.1 is slower and detects fewer rooms (`1,360-1,440 ms`, `51-61/80` @ `0.65`; `1,640-2,000 ms`, `49-57/80` @ `0.75`) than v2.0 (`880-960 ms`, `67-69/80`).
  - On session-disjoint `otoSpeech`, streaming interruption capture ties v1.0 for Small (`78 vs 78`) and trails slightly for Large (`81 vs 83`).
  - `Large` and `Small` failed the pre-registered OpenYap EN 12k internal hard gate, trail `turn-1` on `ko` (`Small` also trails Legacy on `zh`/`tr`), and require a GPU (`22.3-26.5 ms` if running both EoU and duplex passes).
  - `Smart Turn v3.2` (`8.3 MB`, 23 native languages) and `VoxTurn v1` (CC-BY-NC) win `smart-turn-v3.2-test` (`96%` synthetic); `AEC-Challenge` is same-corpus held-out (real hardware AEC-in-the-loop devices are untested).
  - INT8 outputs are bit-identical between ORT `1.31.1` and `1.32.0` on identical mel inputs, but can vary by up to `0.019` EoU / `0.044` barge-in across NumPy versions (`1.26.4` vs `2.5.5`), and native arm64 ORT `1.21.0` shows a `0.356` single-tick outlier (`cutin 6.2 s`).
