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

> **Naming note:** Pre-registration logs and raw benchmark JSON artifacts from development were recorded under the working name `OpenTurn` prior to the public release rename to `DuplexTurn`; all weight tensors and MD5 hashes are byte-identical.

# DuplexTurn: Apache-2.0 14-Language Audio Turn-Taking Family (`Large` / `Small` / `Nano`)

**DuplexTurn** is a 3-tier, Apache-2.0, audio-native real-time turn-taking model family built with a **zero-interference 2-stage architecture** (`push5-onefile-v1` for GPU `Large`/`Small`; **`v2.0` KV-cached Hybrid 4-Causal + 2-Bidirectional + Causal LeJEPA + 480 ms Action-Conditioned Echo-JEPA** standalone **CPU-native INT8 ONNX** for `Nano`): three learned output heads (262 logits: 3-class Semantic EoU, 3-class Echo-Proof Barge-In, and 256-class VAP) from one forward pass, plus a rule-based two-stage action trigger.

| Tier (Directory) | Backbone | Params | Release Artifact | Primary Runtime (`p50`) | 14-Config `eot-bench` (`c300 / c600`) | Same-Corpus Blind `AEC` (`AUC` / Trigger `>=0.65` FPR & DT Rec) |
|---|---|---|---|---|---|---|
| **`DuplexTurn-Large`** (`weights/duplexturn-large/`) | `Qwen/Qwen3-ASR-1.7B-hf` (`bcd2b5b7`) | `~1.7B` (`7.50M` duplex) | `4.11 GB` `.safetensors` | RTX 5090 `14.16 / 17.82 ms` (`4.24 GB`) | **`13.78% / 5.43%`** *(beats `turn-1`, `VoxTurn`, `Smart Turn`)* | **`0.9985`** / **`0.00%` (`0/400`)** & `97.50%` |
| **`DuplexTurn-Small`** (`weights/duplexturn-small/`) | `Qwen/Qwen3-ASR-0.6B-hf` (`7f1569a4`) | `~0.6B` (`6.45M` duplex) | `1.59 GB` `.safetensors` | RTX 5090 `10.41 / 12.86 ms` (`1.69 GB`) | **`14.57% / 6.01%`** *(ties `turn-1` mean; beats `VoxTurn` by `−4.70`)* | **`0.9979`** / `0.75%` (`3/400`) & `96.00%` |
| **`DuplexTurn-Nano v2.0`** (`weights/duplexturn-nano/`) | `openai/whisper-base` Hybrid 4C+2B + LeJEPA + Echo-JEPA | `23.9M` (`3.28M` duplex) | **`21.05 MB`** EoU / **`24.46 MB`** Duplex INT8 ONNX (`95.7 MB` `.safetensors`) | **CPU (4 ORT threads, zero PyTorch): `1.33 / 1.64 ms`** (`3.44 / 3.84 ms` on 1t) | **`20.23% / 7.60%`** strictly causal (`19.33% / 7.38%` containing-tick; tied with v1 Nano; see §2) | **`0.9960`** p90 agg / `15/400` streaming 3-tick FPR (`399/400` DT); **`0.9694` vs `0.8729`** synth OOD |

**Key capabilities and honest trade-offs:**
- **CPU-native `DuplexTurn-Nano v2.0` (`21.05 MB` EoU / `24.46 MB` Duplex INT8 ONNX, zero PyTorch dependency):** Uses a **KV-cached 4-layer chunk-causal 50 Hz ALiBi Whisper encoder + 4:1 temporal bridge to 75 chunk tokens (12.5 Hz, full 6.0 s window) + 2 full bidirectional Whisper layers**, trained with **Causal LeJEPA + SIGReg** and ensemble distillation from frozen `DuplexTurn-Large` (1.7B) + v1 Nano. Runs end-to-end (including strictly causal peak-normalized NumPy log-mel extraction) in **`1.33 ms`** (1-ch EoU) and **`1.64 ms`** (2-ch Echo-JEPA Duplex + 256-class VAP) per 80 ms tick on 4 ORT CPU threads (Ryzen 7 9800X3D, ORT 1.31.1 & 1.32.0; **`3.44 / 3.84 ms`** on 1 thread): **`7.6x` faster per tick than Nano v1.0 (`10.31 / 12.74 ms`)**. On `eot-bench v1.1`, Nano v2.0 is **statistically tied with Nano v1.0** (`20.23% / 7.60%` under strictly causal tick alignment; `19.33% / 7.38%` under containing-tick alignment where 3 of 4 samples see `20–60 ms` of future audio; see §2) while cutting `Smart Turn v3.2` (`35.93% / 12.82%`) by `~15.7–16.6` pts. In a same-harness 80 ms streaming SDK comparison against v1.0 Nano, v2.0 improves synthetic multi-tap + clipping OOD echo (`0.9694` vs `0.8729` AUC) and real-echo barge-in reaction latency (`960 ms` vs `2,120 ms` at 3-tick + `INT > BC`), while regressing on real same-corpus blind AEC streaming false alarms (`15/400` vs v1's `8/400`), 256-class VAP (`2.51` vs v1's `2.16` nats on HV-dev), and genuine human backchannel labeling (`0.5%` vs v1's `86.3%`, because real human overlaps were disabled during v2.0 Stage-2 training).
- **Echo-proof barge-in (same-corpus held-out test):** On held-out real physical-room echo (`AEC-Challenge blind_test_set`, 800 clips from 200 recording sessions; same recording corpus as training, 0/200 session overlap), training Stage 2 on real room echo drops single-window false barge-in rate at threshold `0.5` from `5.75%` (synthetic-echo-only ablation) to **`0.25%`** (`DuplexTurn-Large`, `AUC 0.9841 → 0.9985`), and at `>= 0.65`, `DuplexTurn-Large` fires **`0 / 400` (`0.00%`) single-window false barge-ins with `97.50%` doubletalk recall** (note: in continuous 80 ms any-tick streaming across all 400 echo clips, false alarms are higher: `16/400` for `Large` at 3-tick + `INT > BC`, `15/400` for `Nano v2.0`, `8/400` for `Nano v1.0`; see §3).
- **`DuplexTurn-Large` (`4.11 GB`) & `DuplexTurn-Small` (`1.59 GB`, 3.5× smaller than `turn-1`):** `Large` reaches `13.78% / 5.43%` on 14-config `eot-bench v1.1` (beating `turn-1` by `−0.95 / −0.58`), while `Small` reaches `14.57% / 6.01%` to tie `p99lab/turn-1` on the 14-config mean (resolved worse than `turn-1` on `ko`, `+3.40`, and than Legacy on `zh`, `+3.29`, and `tr`, `+3.31` BC), while beating `VoxTurn v1` (same 0.6B backbone) by `−4.70` pts and `Pipecat Smart Turn v3.2` (8M CPU model) by `−21.36` pts. Both `Large` and `Small` failed the pre-registered OpenYap EN 12k hard gate (see §6).
- **Zero-interference Stage-2 modularity (`max |Δp_eou| == 0.0` across all 3 tiers)** and **256-class VAP** (`Large`/`Small`: `3.357 / 3.358` nats on 2,000 dev overlap moments vs unigram prior `4.44` and persistence mix `4.75`; on 145 held-out HarperValleyBank dev calls, `Large v1` `2.163`, `Small v1` `2.197`, `Nano v1` `2.165`, `Nano v2.0` `2.509` nats vs unigram `2.974` and persistence `2.907`).

## 1. Architecture & Artifacts

- **Stage 1 (Pure Semantic EoU Backbone + Head):**
  - `DuplexTurn-Large` / `DuplexTurn-Small`: LoRA `r=256, α=512` on `Qwen3-ASR` trained exclusively for 3-class Semantic End-of-Utterance (`COMPLETE`, `INCOMPLETE_HOLD`, `FILLER_HESITATION`) on 14 languages (8 s window) and merged into the base weights.
  - `DuplexTurn-Nano v2.0`: Hybrid **4-layer KV-cached chunk-causal 50 Hz ALiBi `openai/whisper-base` encoder + learned 4:1 temporal bridge (`12.5 Hz`, `75` chunks = full `6.0 s` window) + 2 full bidirectional `whisper-base` layers** + attention-pooled 3-class EoU head, trained with **Causal LeJEPA multi-horizon prediction + SIGReg**, 75-chunk bidirectional feature distillation, 512-d `AttnPool` feature alignment, and ensemble KL distillation from frozen `DuplexTurn-Large` (1.7B) + v1 Nano across real two-party English (`HarperValleyBank` + `otoSpeech-full-duplex-280h`), 14-language YODAS2 streams, and 23-language Smart Turn v3.1 turns.
  - `FILLER_HESITATION` is trained from a keyword heuristic (a hold whose last transcribed word is in a fixed multilingual list such as `um`, `uh`, `so`, `well`, `like`, `actually`).
- **Stage 2 (Frozen-Backbone `DuplexAdapter` / 480 ms Action-Conditioned `EchoJEPADuplexAdapterV2`):** 100% of Stage-1 backbone + `eou_head` weights are **frozen** (mathematically preserving Stage-1 EoU predictions bit-exactly: verified `max |Δp_eou| == 0.0` across all 3 tiers), while a dedicated adapter is trained for:
  - **Barge-In / Backchannel / Real Hardware Echo (3-class, 2-channel):** On `Large`/`Small`, `NO_USER` (real room echo from `Microsoft AEC-Challenge` via `richiejp/aec-challenge-16k` `real/` + synthetic fallback), `BACKCHANNEL`, and `TRUE_INTERRUPT` (real 2-channel overlaps + real AEC doubletalk). On `Nano v2.0`, `EchoJEPADuplexAdapterV2` (`3.28M` params) adds a causal 480 ms action-conditioned latent echo predictor (predicting expected mic latent from agent playback history + SIGReg) fused with frozen layer-4 50 Hz user states; note that real human 2-channel overlap injection was disabled (`if False:`) during Nano v2.0 Stage-2 training, so Nano v2.0's `BACKCHANNEL` class was trained only on 200–520 ms Hann-windowed AEC near-end read-speech bursts over echo (see §6 for the resulting regression on genuine human backchannels).
  - **VAP Future Activity Projection (256-class, 0–2 s):** Joint $2^8$ future voice activity distribution over 4 bins (`0–200`, `200–600`, `600–1200`, `1200–2000 ms`) × 2 speakers.
- **Two-Stage Action Trigger (rule-based, not learned):** `PREFILL` when $P(\text{COMPLETE}) \ge 0.65$ or normalized VAP shift score $\ge 0.65$; `COMMIT` when $P(\text{COMPLETE}) \ge 0.88$ ($0.95$ while $P(\text{FILLER}) \ge 0.45$); `CANCEL_PREFILL` when both fall to $\le 0.35$; `BARGE_IN` (`P(TRUE_INTERRUPT) >= 0.65`, default `bargein_confirm_ticks=3` and `require_int_gt_bc=True` as of `duplexturn 2.0.1`) / `BACKCHANNEL` (`P(BACKCHANNEL) >= 0.50`) gated when `agent_speaking=True`. An RMS energy gate (`min_speech_rms=1e-3`, ≈ −60 dBFS, energy not speech detection) keeps an empty buffer after `reset_turn()` at `WAIT`.
- **Packaging:** `Large` & `Small` use `push5-onefile-v1` (single `model.safetensors`, zero local paths, re-encoding 8 s per tick, no KV cache, loaded via `duplexturn.load_model` with optional `[gpu]` dependencies). `Nano v2.0` ships as standalone KV-cached streaming FP32 & INT8 ONNX graphs (`duplexturn_nano_eou_{fp32,int8}.onnx`, `duplexturn_nano_duplex_{fp32,int8}.onnx`, pure-CPU via `duplexturn.nano` with `numpy` + `onnxruntime` only) plus the PyTorch archive `weights/duplexturn-nano/model.safetensors` (`172` float32 tensors, `23,930,155` params; loading that `.safetensors` directly requires `NanoHybridBidiJEPA` from the training repository, which is not packaged in `duplexturn`).

| Artifact | Backbone (Pinned HF Revision) | `DuplexAdapter` Params | File Size (bytes) | Tensors | MD5 | Stage-2 EoU Invariance | Parity Check |
|---|---|---|---|---|---|---|---|
| **`DuplexTurn-Large`** (`weights/duplexturn-large/model.safetensors`) | `Qwen/Qwen3-ASR-1.7B-hf` (`bcd2b5b7`) | `7,496,451` (`7.50M`) | `4,106,210,400` | `746` | `bfce16bfc6671656ea3323dd8e2f7f54` | **`0.0`** | Merge `0.003677`; SDK bit-exact `0.00000000` |
| **`DuplexTurn-Small`** (`weights/duplexturn-small/model.safetensors`) | `Qwen/Qwen3-ASR-0.6B-hf` (`7f1569a4`) | `6,445,827` (`6.45M`) | `1,590,730,648` | `650` | `b63ea6238e3e4a46e3c3e914085848b0` | **`0.0`** | Merge `0.002750`; SDK bit-exact `0.00000000` |
| **`DuplexTurn-Nano v2.0` `.safetensors`** (`weights/duplexturn-nano/model.safetensors`) | `openai/whisper-base` Hybrid 4C+2B (`e37978b9`, Apache-2.0 / MIT) | `3,278,595` (`3.28M`) | `95,737,716` | `172` | `51f1ec4c2d338de151573998982c0407` | **`0.0`** | Batched vs streaming PT `<= 8.1e-6` over 140 real ticks; FP32 ONNX `<= 1.4e-6` |
| **`DuplexTurn-Nano v2.0` EoU INT8 ONNX** (`weights/duplexturn-nano/onnx/duplexturn_nano_eou_int8.onnx`) | `openai/whisper-base` Hybrid 4C+2B (`e37978b9`, Apache-2.0 / MIT) | n/a *(1-ch EoU KV-cached)* | `21,050,385` | ONNX | `1c7ae93cae044587e3529cd9241a9a5d` | n/a | INT8 vs PT on real audio: mean `0.0016–0.0035` (`max 0.013–0.036`) |
| **`DuplexTurn-Nano v2.0` Duplex INT8 ONNX** (`weights/duplexturn-nano/onnx/duplexturn_nano_duplex_int8.onnx`) | `openai/whisper-base` Hybrid 4C+2B (`e37978b9`, Apache-2.0 / MIT) | `3,278,595` (`3.28M`) | `24,455,196` | ONNX | `93ebba9c2d2f7f59bbc72fc04353d5a3` | **`0.0`** *(FP32 & INT8)* | FP32 ONNX vs PT `<= 1.4e-6`; EoU identical to EoU graph (`Δ = 0.0`) |

**Input conventions:** The EoU head was trained on single-channel audio only (all `eot-bench` and `smart-turn-v3.2-test` numbers are single-channel); the `DuplexAdapter` barge-in head was trained on two-channel `(user, agent)` audio. For `Large` and `Small`, agent text context is normalized and truncated to its last 40 words in both evaluation and the SDK (`duplexturn/model.py`); `Nano` is strictly audio-only (no text input).

---

## 2. Primary Real-Speech Benchmark: `livekit/eot-bench-data` rev `ae834af9e9` (v1.1)

**Blind Scope & Re-Use Disclosure:** `v1.1` is byte-identical to `v1.0` for 13 configs (`ar, de, es, fr, hi, id, it, ja, ko, nl, pt, tr, zh`; `zh` has 344 rows) and adds 1,888 English rows (`800` `accented`, `1,088` `short_turns`). The 13 `v1.0` languages + `zh` informed earlier Push 3/4 development recipes, and the 1,888 new English rows were seen once in Push 4 (`Large`/`Small` pre-registered in `research/eot-bench-runs.md` commit `1d5d67c` before scoring). For **`DuplexTurn-Nano v2.0`**, three Push 7 architecture candidates were scored on `eot-bench v1.1` and `smart-turn-v3.2-test` within ~3 hours (`v2_full` strictly causal: `45.89% / 14.71%`; `v2_0` ALiBi: `32.19% / 11.38%`; Hybrid 4C+2B shipped as v2.0: `19.33% / 7.38%` containing-tick / `20.23% / 7.60%` strictly causal). `PREREGISTRATION_HYBRID.json` is an export-time hash lock written 53 s before scoring, not a prior committed pre-registration. All English cohorts use the dataset's per-span `silence_spans[].label` field (fixing pinned `eot-harness b1cc6ab`, which mislabeled 544 `short_turns` hold spans as `eot`). Lower cut-off rate (%) is better; negative differences mean DuplexTurn is better.

**Baseline Fairness & Causality Notes:**
- `DuplexTurn-Large` and `DuplexTurn-Small`: pause-only 100 ms steps, batch 1, agent line truncated to last 40 words.
- `DuplexTurn-Nano v2.0`: evaluated in tick-by-tick 80 ms KV-cached streaming mode with causal peak-normalized log-mel (audio-only, no agent text, ONNX Runtime `1.31.1`; note ORT `1.32.0` differs by up to `0.015` in probability on INT8 graphs, and the evaluator's `einsum(optimize=True)` mel differs from the SDK's by `~6e-8`, shifting `<= 0.02` pts on the 14-config mean). **Causality disclosure:** `eval_shipped_int8_fast.py` maps each 100 ms timestamp `t` to the 80 ms tick *containing* `t` (`(round(50*t)-1)//4`), which ends `0, 20, 40, or 60 ms` after `t` (so 3 of 4 samples see `20–60 ms` of future audio), whereas competitors (`Nano v1.0`, `Smart Turn`, `VoxTurn`, `turn-1`) are scored on audio ending at `t`. Both the **strictly causal** mapping (last 80 ms tick ending `<= t`: **`20.23% / 7.60%`**) and the **containing-tick** mapping (`19.33% / 7.38%`) are reported below.
- `p99lab/turn-1` (`rev a263dcbe`, Apache-2.0, two-backbone 1.7B + 0.6B-LoRA stack declaring `language: en`): pause-only 100 ms steps, batches of 64 windows (its card's protocol), full agent line.
- `VoxTurn v1` (`AustinXiao/voxturn`, CC-BY-NC-4.0, non-commercial, `Qwen3-ASR-0.6B-hf` + LoRA): trained on 23-language Smart Turn data plus Chinese and English conversation corpora; run audio-only with its English prompt on the same pause-only 100 ms clock (`19.27%` vs self-reported `19.9%`). `DuplexTurn-Large` and `Small` received the agent's last 40 words; `VoxTurn` and `DuplexTurn-Nano` did not.
- `Smart Turn v3.2` (`pipecat-ai/smart-turn-v3`, rev `f766f81d3c`, BSD-2-Clause, `smart-turn-v3.2-gpu.onnx` unquantized fp32, 8M Whisper-tiny CPU-friendly model, audio-only, no agent text): re-scored identically on the same pause-only 100 ms streaming clock (`scripts/push5/eval_smart_turn_v3_all.py`). Note size/compute class: Smart Turn v3.2 has ~200× fewer parameters than `Large`, ~75× fewer than `Small`, and ~3.0× fewer parameters than `Nano v2.0` (`8M` vs `23.9M`).
- Legacy pair (`TurnNet + judge-v9`): 80 ms steps, no agent line (`TURN_CONTEXT=0`).
- LiveKit `turn-detector-v1` (upstream eot-bench README): cloud audio model, possibly on an older dataset revision.

| Benchmark Slice (`c300 / c600`) | `DuplexTurn-Large` *(1.7B)* | `DuplexTurn-Small` *(0.6B)* | `DuplexTurn-Nano v2.0` *(INT8 strictly causal)* | `DuplexTurn-Nano v2.0` *(INT8 containing-tick)* | `p99lab/turn-1` *(2.3B)* | `VoxTurn v1` *(CC-BY-NC)* | `Smart Turn v3.2` *(8M BSD)* | Legacy Pair |
|---|---|---|---|---|---|---|---|---|
| **14-Config Mean** (13 v1.0 + zh) | **`13.78% / 5.43%`** | `14.57% / 6.01%` | **`20.23% / 7.60%`** | `19.33% / 7.38%` | `14.73% / 6.01%` | `19.27% / 6.98%` | `35.93% / 12.82%` | `15.54% / 5.93%` |
| **13L v1.0 Mean** | **`13.35% / 5.24%`** | `13.99% / 5.83%` | **`19.63% / 7.52%`** | `18.80% / 7.28%` | `14.08% / 5.80%` | `19.14% / 6.92%` | `35.60% / 12.88%` | `15.30% / 5.84%` |
| `en v1.0 general` (400) | `10.64% / 3.83%` | `11.35% / 5.39%` | `16.03% / 6.95%` | `15.18% / 7.09%` | `10.64% / 4.54%` | **`8.51%`** `/ 4.26%` | `32.77% / 14.18%` | `10.07% / 3.97%` |
| `en_accented` (800, dataset labels) | **`17.27% / 7.26%`** | `17.71% / 8.14%` | `24.19% / 9.79%` *(est.)* | `23.10% / 9.46%` | `19.14% / 8.14%` | `21.56% / 10.01%` | `48.95% / 21.23%` | `18.48% / 8.58%` |
| `en_short` (1,088, dataset labels) | **`25.37% / 11.40%`** | `28.68% / 12.32%` | `33.82% / 15.07%` | `33.64% / 14.71%` | `27.94% / 13.24%` | `35.66% / 21.14%` | `52.76% / 26.47%` | `26.84% / 13.42%` |
| **`en_new_rows`** (1,888, dataset labels) | **`20.92% / 9.08%`** | `22.23% / 10.25%` | `28.42% / 11.91%` | `27.19% / 11.56%` | `22.71% / 10.87%` | `26.84% / 13.97%` | `50.52% / 24.85%` | `21.40% / 10.81%` |
| **`en_all_v11`** (2,288, dataset labels) | **`17.66% / 7.28%`** | `18.95% / 8.48%` | `24.99% / 10.65%` *(est.)* | `23.96% / 10.52%` | `19.05% / 8.76%` | `21.13% / 11.72%` | `44.58% / 21.50%` | `18.16% / 8.48%` |

- **Key Paired Bootstrap Contrasts:**
  - **`DuplexTurn-Large − turn-1` (5-seed paired bootstrap, 2,000 resamples each):** **`−0.95 / −0.58`** on 14-config (**resolved all 5 seeds both**); `13L v1.0`: `−0.73` (pct all-5; BC `[-1.41, +0.02]` borderline) / **`−0.56`** (both all-5); `en_new_rows`: `−1.79` (n.s.) / **`−1.79`** (c600 both all-5); `en_all_v11`: `−1.39` (n.s.) / **`−1.48`** (c600 both all-5).
  - **`DuplexTurn-Large` & `Small` − `VoxTurn v1`** *(note VoxTurn run audio-only without agent text)*: `Large` **`−5.48 / −1.55`** (14-config), **`−5.92 / −4.89`** (`en_new_rows`); `Small` **`−4.70 / −0.97`** (14-config), **`−4.61 / −3.72`** (`en_new_rows`), all resolved across all 5 seeds both. On `en v1.0 general`, `VoxTurn` leads at c300 (`8.51%` vs `10.64%`).
  - **`DuplexTurn-Nano v2.0` vs `Nano v1.0` (1,000-iteration paired cluster bootstrap, audit):** Statistically tied on `eot-bench` (`−0.15 [−0.85, +0.51]` c300 / `+0.06 [−0.32, +0.42]` c600 under containing-tick; `+0.67 [−0.08, +1.39]` c300 / `+0.29 [−0.12, +0.69]` c600 strictly causal). Strictly causal vs containing-tick difference is `+0.82 [+0.43, +1.20]` c300 / `+0.24 [+0.02, +0.46]` c600 (resolved).
  - **`DuplexTurn-Nano v2.0` vs `Smart Turn v3.2` and `VoxTurn v1` (point contrasts on 14-config mean):** `−15.70 / −5.22` (strictly causal) or `−16.60 / −5.44` (containing-tick) vs `Smart Turn v3.2` (beats Smart Turn on 14/14 languages); `+0.96 / +0.62` (strictly causal) or `+0.06 / +0.40` (containing-tick) vs `VoxTurn v1`. Per language at c300 (containing-tick), Nano v2.0 INT8 is worse than VoxTurn on **7 of 13 non-English languages** (`de`, `es`, `id`, `it`, `nl`, `tr`, `zh`) and on `en v1.0` (`15.18%` vs `8.51%`); its 13 non-English mean edge (`19.65%` vs `20.10%` c300; worse at c600 `7.41%` vs `7.19%`) rests on Hindi (`21.38%` vs `38.22%`).
  - **`DuplexTurn-Large` & `Small` − `Smart Turn v3.2`:** `Large` **`−22.14 / −7.39`** (14-config), **`−29.59 / −15.76`** (`en_new_rows`); `Small` **`−21.36 / −6.81`** (14-config), **`−28.29 / −14.59`** (`en_new_rows`), all resolved all 5 seeds both.
- **Weak Spots:** `DuplexTurn-Large` beats or ties `turn-1` on **13/14 languages** at c300 with zero `>+2.0` pt resolved regressions vs Legacy (`ko` trails `turn-1`: `12.04%` vs `8.64%`; `tr` `+1.93` vs Legacy). `DuplexTurn-Small` is resolved worse than `turn-1` on `ko` (`12.04%` vs `8.64%`, `+3.40`) and than Legacy on `zh` (`22.04%` vs `18.75%`, `+3.29`) and `tr` (`19.01%` vs `15.70%`, `+3.31` BC). `DuplexTurn-Nano v2.0` trails GPU models `turn-1`, Legacy, `Small`, and `Large` as expected for a 21 MB CPU model, is statistically tied with `Nano v1.0` on `eot-bench`, and trails `VoxTurn v1` on 7 of 13 non-English languages plus `en v1.0`.
- **Per-Language `c300` (`Large` / `Small` / `Nano v2.0 INT8 containing-tick` vs `turn-1` / `Smart Turn v3.2`):** `ar` `14.95 / 15.29 / 18.73` vs `15.98 / 36.43` | `de` `11.96 / 12.82 / 19.58` vs `12.48 / 31.89` | `en` `10.64 / 11.35 / 15.18` vs `10.64 / 32.77` | `es` `14.66 / 14.08 / 21.41` vs `16.13 / 37.10` | `fr` `8.78 / 7.71 / 12.19` vs `10.04 / 31.36` | `hi` `13.41 / 15.76 / 21.38` vs `15.04 / 36.59` | `id` `18.56 / 21.23 / 26.57` vs `19.09 / 39.52` | `it` `17.55 / 17.55 / 22.86` vs `18.71 / 39.03` | `ja` `4.47 / 4.61 / 7.06` vs `5.33 / 32.85` | `ko` `12.04 / 12.04 / 13.09` vs `8.64 / 27.49` | `nl` `12.08 / 12.08 / 18.12` vs `12.98 / 38.26` | `pt` `16.85 / 18.39 / 22.57` vs `18.70 / 37.40` | `tr` `17.63 / 19.01 / 25.62` vs `19.28 / 42.15` | `zh` `19.41 / 22.04 / 26.32` vs `23.19 / 40.13`.
- **13L Digital-Silence-Filled Robustness (`DuplexTurn-Large`, `scripts/push5/eval_noisefill_5seed.py`):** Replacing every exact digital-zero sample (`|x| <= 1e-6`) with white Gaussian noise at `0.5×` per-clip p15 non-zero RMS clipped to `[-66, -46]` dBFS leaves `DuplexTurn-Large` at **`13.86% / 5.45%`** (`+0.51 / +0.21` vs raw) vs `turn-1` **`14.61% / 6.00%`** (`+0.53 / +0.20` vs raw): **`−0.750` c300 / `−0.547` c600**, resolved across all 5 seeds under BC at both budgets (pct seed 0 `[-1.413, +0.045]` / `[-0.848, -0.005]`).

---

## 3. First-Look Blind Benchmark: Real Hardware Acoustic Echo (`AEC-Challenge blind_test_set`)

**Protocol:** Strictly 1-shot blind evaluation on all **800 clips from 200 unique recording sessions** (`400` `farend_singletalk` = `NO_USER` + `400` `doubletalk` = user speaking over playback) from Microsoft's AEC-Challenge `blind_test_set/shard_0000.tar` (`richiejp/aec-challenge-16k`, rev `af84a26b20`, `scripts/push5/eval_aec_blind.py`, `scripts/push5/eval_aec_v1_vs_v2_trigger.py` → `~/push5/blind_locked/aec_v1_vs_v2_trigger.json` at `batch=16` for GPU models, where `batch=1` bf16 SDK runs can shift 1–2 borderline clips; `scripts/push6/eval_nano_shipped_b1.py` → `~/push6/blind_locked/p6_nano_final/shipped_b1/aec_blind_b1.json` for `Nano`). Dynamic INT8 shares one activation scale per batch; all INT8 numbers are **batch 1, as shipped**.
**Same-Corpus Caveat:** This is a same-corpus held-out test: our `NO_USER` and double-talk training clips come from other sessions of the same AEC Challenge corpus. Performance on other devices and with a real echo canceller in the loop is untested.
*Reference notes:* `PatientDeskAI/kuroko` (`rev d60fe92c33`) was never trained to reject uncancelled speaker-to-mic acoustic echo; the untrained Stage-1 adapters predict `P(user) >= 0.5` on 100% of clips (reported for completeness, not as a difficulty proof).

| System | ROC-AUC (↑) | `P(user) >= 0.5` Echo FPR (↓) | `P(user) >= 0.5` DT Recall (↑) | Shipped Trigger (`>= 0.65`) Echo FPR (↓) | Shipped Trigger (`>= 0.65`) DT Recall (↑) |
|---|---|---|---|---|---|
| **`DuplexTurn-Large`** (`1.7B`, GPU) | `0.9985` | **`0.25%`** (`1/400`) | `98.25%` (`393/400`) | **`0.00%` (`0/400`)** | `97.50%` (`390/400`) |
| **`DuplexTurn-Small`** (`0.6B`, GPU) | `0.9979` | `1.75%` (`7/400`) | `97.75%` (`391/400`) | `0.75%` (`3/400`) | `96.00%` (`384/400`) |
| **`DuplexTurn-Nano v2.0` (PyTorch, Echo-JEPA)** | `0.9958` | `3.75%` (`15/400`) | **`99.75%`** (`399/400`) | `2.25%` (`9/400`) | `96.50%` (`386/400`) |
| **`DuplexTurn-Nano v2.0` (INT8 ONNX, `24.5 MB` CPU, p90 agg)** | **`0.9960`** | `3.25%` (`13/400`) | **`99.75%`** (`399/400`) | `2.00%` (`8/400`) | `96.75%` (`387/400`) |
| *Same-Harness 80 ms Streaming (`Nano v2.0` vs `Nano v1.0`, SDK)* | `0.9972` vs `0.9999` *(max-score)* | *3-tick + `INT>BC`:* `15/400` vs **`8/400`** | *1-tick:* `26/400` vs `18/400` | *3-tick DT:* `399/400` vs `400/400` | *(v2 worse on real blind echo)* |
| *Synthetic OOD Echo & Reaction (`Nano v2.0` vs `Nano v1.0`, same-harness 80 ms SDK)* | **`0.9694`** vs `0.8729` | *3-tick OOD:* `8/120` vs `6/120` FPR; `105` vs `82` caught | *80-room reaction (3-tick):* **`960 ms`** vs `2,120 ms` (`2.5%` pre-onset) | *(dev-selection set; PyTorch p90 selection scores were `0.9724` / `7.5%` FPR / `760 ms`)* | |
| `1.7B synthetic-echo ablation` *(internal, no real AEC)* | `0.9841` | `5.75%` (`23/400`) | `91.00%` (`364/400`) | `0.25%` (`1/400`) | `52.00%` (`208/400`) |
| `PatientDeskAI/kuroko` (`claim`, not echo-trained) | `0.8540` | `88.75%` (`355/400`) | `100.00%` | n/a | n/a |
| `PatientDeskAI/kuroko` (`voice`, not echo-trained) | `0.8278` | `87.75%` (`351/400`) | `100.00%` | n/a | n/a |
| Untrained Stage-1 Control (`Large` / `Small`, blind set) | `0.4021` / `0.6055` | `100.00%` | `100.00%` | n/a | n/a |

**Streaming vs single-window note:** All single-window / p90 aggregate figures above understate continuous 80 ms streaming any-tick false alarms. In the same 80 ms streaming harness across all 400 blind echo-only clips (3-tick + `INT > BC` / 1-tick): `Large` fires `16 / 83` of 400 (`398–400` DT caught), `Small` `19 / 76`, `Nano v1.0` `8 / 18`, and `Nano v2.0` `15 / 26` (`399` DT caught).

---

## 4. Benchmark: `pipecat-ai/smart-turn-data-v3.2-test` (23 Languages, 96% Synthetic)

**Important Composition & Overlap Disclosure:** Of the 11,500 rows evaluated (a random 500 per language from 31,527, seed `20261211`, `rev dfc179241f`, CC-BY-4.0), **96.0% (`11,042 / 11,500`) are synthetic TTS speech**, and **21 of the 23 languages are 100% synthetic (Google Chirp 3 HD voices)**. Only **458 rows (`4.0%`: `329 eng` + `129 spa`) are real human speech**. For `Large` and `Small`, Stage 1 included `smart-turn-data-v3.1-train` in English only (`28.1 h`, 4.7% weight). **For `Nano v2.0`, Stage 1 trained on `smart-turn-data-v3.1-train` across all 23 languages** (0 exact audio/PCM duplicates found against all 31,527 `v3.2-test` rows, but the 9 non-core languages are NOT unseen/zero-shot for Nano v2.0, and both splits share the Chirp 3 HD generator). Both `Smart Turn v3.2` and `VoxTurn v1` (CC-BY-NC-4.0) outperform all three DuplexTurn tiers on this test set, while all three DuplexTurn tiers outperform `Smart Turn v3.2` by `15.7–22.1` pts on real streaming human-to-agent `eot-bench v1.1`.

| Subset | `DuplexTurn-Large` | `DuplexTurn-Small` | `DuplexTurn-Nano v2.0` *(INT8 stream / PT)* | `p99lab/turn-1` | `Smart Turn v3.2` *(8M BSD)* | `VoxTurn v1` *(CC-BY-NC)* |
|---|---|---|---|---|---|---|
| **Real-Human Only (`458` rows: `329 eng` + `129 spa`): Pooled AUC / Acc@0.5** | `0.9707` / `87.34%` | `0.9682` / `87.12%` | `0.9183` / `79.26%` *(PT `0.9220` / `80.13%`)* | `0.8457` / `72.05%` | `0.9906` / `95.41%` | **`0.9912`** `/ 95.41%` |
| **14 Core Langs (93.5% synth): ROC-AUC / Acc@0.5** | `0.9665` / `86.90%` | `0.9610` / `85.94%` | `0.9477` / `82.01%` *(PT `0.9503` / `82.10%`)* | `0.8929` / `75.64%` | `0.9849` / `94.89%` | **`0.9855`** / `94.96%` |
| **9 Additional Langs (100% Chirp 3 synth; unseen for Large/Small, seen in Smart Turn v3.1 for Nano v2.0): ROC-AUC** | `0.9197` (`82.11%`) | `0.9063` (`81.71%`) | `0.8822` *(PT `0.8853`)* | `0.8192` (`73.29%`) | **`0.9674`** (`91.31%`) | `0.9538` (`89.42%`) |
| **All 23 Languages (96% synth): ROC-AUC** | `0.9482` (`85.03%`) | `0.9396` (`84.29%`) | `0.9220` *(PT `0.9249`)* | `0.8640` (`74.72%`) | **`0.9781`** (`93.49%`) | `0.9731` (`92.79%`) |

*(5-seed paired bootstrap vs `turn-1` for `Large`: `+0.0736` 14L / `+0.1005` 9-lang / `+0.0841` 23L, resolved across all 5 seeds BC & pct; `Large` `endfiller`/`midfiller` Acc@0.50: `94.27%`/`86.01%` vs `turn-1` `93.55%`/`75.49%`.)*

---

## 5. Blind Benchmark: Official `TurnBench` Dev (`mundo-ai/turn-benchmark-dev`, Eval-Only)

Scored via `turnbench.score.score_submission` alongside `PatientDeskAI/kuroko`'s `predictions-dev.json` (highest recall of 27 entries on both TurnBench test tasks as of 2026-11-17, per its README; 2-channel English; trained on 786 h of Open Yap plus 240 h of its own recordings). Its decision settings were chosen on this dev split, so its dev scores below are in-sample. We disclose all DuplexTurn runs transparently:
1. **Causal 100 ms Streaming Runs (`Large`/`Small` via `scripts/push5/eval_turnbench_causal.py`, pre-registered in `ffd848f`; `Nano` via `scripts/push6/eval_nano_all_blind.py`, pre-registered in `8b68e82`):**
   - For `Large`/`Small`, model input ends at each tick; the VAD state at a tick includes the current 32 ms frame, which can end up to 32 ms after the tick. Their `int_thr` hit the `0.90` cap and could not reach the `7.5%` target on `hv-en` dev (dev backchannel FP: `38%` for `Large`, `32%` for `Small`).
   - For `Nano`, we used strictly causal frame index `f = int(t / 0.032) - 1` (zero future audio beyond tick `t`), and both thresholds reached the `7.5%` target on `hv-en` dev (`eot=0.882` dev FP `7.67%`; `int=0.919` dev FP `7.88%`).
2. **Initial Offline-VAD Runs (`Large`/`Small`, `scripts/push5/eval_turnbench_dev.py`, fixed `0.70 / 0.55`):** Used offline Silero VAD over full recordings with a 0.55 s probe cap; latencies from those runs are **not comparable** to live streaming.

| System & Protocol | `INT` Recall | `INT` FP Rate | `INT` p50 Latency (`p10 / p90`) | `EOT` Recall | `EOT` FP Rate | `EOT` p50 Latency (`p10 / p90`) |
|---|---|---|---|---|---|---|
| **`DuplexTurn-Large` (Causal 100 ms)** (`hv-en` `0.784 / 0.900`) | `83.57%` (`290/347`) | `6.11%` | `267.0 ms` (`94 / 1050`) | `20.22%` (`385/1904`) | `1.32%` (`14/1063`) | `225.0 ms` (`9 / 825`) |
| **`DuplexTurn-Small` (Causal 100 ms)** (`hv-en` `0.838 / 0.900`) | `78.10%` (`271/347`) | `4.77%` | `311.0 ms` (`133 / 1131`) | `14.50%` (`276/1904`) | `0.56%` (`6/1063`) | `292.5 ms` (`64 / 993`) |
| **`DuplexTurn-Nano v1.0` (reference, PyTorch, Strictly Causal 100 ms)** (`hv-en` `0.882 / 0.919`, `f-1`) | `52.74%` (`183/347`) | `0.67%` (`25/3733`) | `500.0 ms` (`197 / 1565`) | `12.66%` (`241/1904`) | `0.47%` (`5/1063`) | `1071.0 ms` (`230 / 2364`) |
*(Note: `Nano v2.0` has not been evaluated on TurnBench dev yet.)*
| `DuplexTurn-Large` (Initial Offline VAD, `0.70 / 0.55`, non-causal) | `97.69%` (`339/347`) | `11.76%` | *n/a (non-causal)* | `29.36%` (`559/1904`) | `3.01%` | *n/a (non-causal)* |
| `DuplexTurn-Small` (Initial Offline VAD, `0.70 / 0.55`, non-causal) | `97.98%` (`340/347`) | `10.34%` | *n/a (non-causal)* | `28.83%` (`549/1904`) | `3.76%` | *n/a (non-causal)* |
| **`PatientDeskAI/kuroko`** (2-ch EN, dev settings in-sample) | **`100.00%`** (`347/347`) | `7.29%` | `544.6 ms` (`366 / 1229`) | **`98.69%`** (`1879/1904`) | `7.90%` | `630.0 ms` (`230 / 1396`) |

**Honest takeaway:** Kuroko wins TurnBench dev on both tasks across all three DuplexTurn tiers: EOT recall `98.7%` vs `20.2%` (`Large`) / `12.7%` (`Nano`); INT recall `100%` vs `83.6%` (`Large`) / `52.7%` (`Nano`). At our operating points DuplexTurn's INT false-positive rate is lower (`6.1%` / `0.7%` vs `7.3%`) and `Large`'s median detection latency shorter (`267` vs `545 ms`), but these are not comparable at unequal recall, and Kuroko's settings were tuned on this split while ours come from `hv-en`. Our EOT thresholds land at `0.5%–1.3%` FP, far more conservative than intended on human-human calls without agent text. TurnBench dev is strictly NonCommercial eval-only and we did not sweep or retune thresholds on it.

---

## 6. Stage-2 `DuplexAdapter`, `TwoStageTrigger`, and Selection/Guard Metrics (Dev Sets)

- **OpenYap EN 12k Hard Gate (`Large` & `Small`), FAILED BY BOTH MODELS (Rule Exception Disclosed):** Push 5 rules §2 required Push 5 nominees to pass `ci95_lo >= −0.002` vs `judge-v9` on 12,000 held-out moments (339 conversations) before nomination. **Both models failed this hard gate** (`guard_pass_lo_ge_neg002: false`) and were nominated under an explicit exception:
  - `DuplexTurn-Large`: `0.8569` vs `judge-v9` `0.8568` (`diff = +0.0001`, CI95 `[-0.0028, +0.0032]`: **FAIL**, statistically tied by point estimate, lower bound `0.0008` below `-0.002`).
  - `DuplexTurn-Small`: `0.8491` vs `judge-v9` `0.8568` (`diff = −0.0076`, CI95 `[-0.0100, -0.0052]`: **FAIL**, clearly behind `judge-v9`).
- **256-Class VAP:**
  - `Large` / `Small` (`eval_stage2_dev`, 2,000 real 2-ch dev overlap moments): `3.3571` / `3.3582` nats vs Unigram Train Prior `4.44` / Persistence Baseline `4.75` / Untrained Control `5.55–5.58`; `vap_shift_vs_hold_auc = 0.9027` / `0.8957`.
  - Independent audit on 1,740 moments from 145 held-out HarperValleyBank dev calls (future 0–2 s Silero VAD): `Large` `2.163` nats (`shift/hold AUC 0.993`), `Small` `2.197` (`0.987`), `Nano v1.0` INT8 `2.165` (`0.997`), **`Nano v2.0` INT8 `2.509` nats (`0.980`)** vs in-sample unigram `2.974` and persistence mix `2.907` (a `+0.34` nat regression on Nano v2.0 relative to v1.0).
- **Barge-In vs Backchannel:**
  - `Large` / `Small` (`2,000` real 2-ch dev overlaps): `AUC 0.7825` / `0.7776` (control `0.5850` / `0.6163`).
  - Independent audit on 2,400 genuine human overlaps (`1,200` BC + `1,200` INT from HarperValleyBank + otoSpeech): `Large` labels `84.7%` of backchannels as `BACKCHANNEL` (`5.1%` -> `BARGE_IN`, AUC `0.940`); `Small` `86.4%` (`4.3%` -> `BARGE_IN`, AUC `0.945`); `Nano v1.0` INT8 `86.3%` (`3.7%` -> `BARGE_IN`, AUC `0.908`); **`Nano v2.0` INT8 labels only `0.5%` as `BACKCHANNEL`** (`AUC 0.885`; in 80 ms streaming, `18.7%` of genuine backchannels trigger `BARGE_IN` with 3-tick + `INT > BC`, or `37.0%` at 1-tick), because genuine human overlaps were disabled during Nano v2.0 Stage-2 training.
- **`TwoStageTrigger` Dev Evaluation (`scripts/push5/eval_trigger_dev.py`, `hv-en` dev: 200 true turns + 200 mid-turn holds, 80 ms ticks, `prefill=0.65, commit=0.88, cancel=0.35`):**
  - `DuplexTurn-Large`: mean / median / p75 `PREFILL → COMMIT` lead time **`196.6 / 160.0 / 240.0 ms`**; true-turn commit rate `75.5%`, prefill hit rate `64.9%`, early pre-boundary commit rate `27.5%`; mid-turn hold false-commit rate **`6.5%`**, prefill cancel rate on resumed holds `45.8%`.
  - `DuplexTurn-Small`: mean / median / p75 lead time **`193.8 / 160.0 / 240.0 ms`**; commit rate `67.5%`, prefill hit rate `59.4%`, mid-turn hold false-commit rate **`6.5%`**.
- **Stage-1 Model-Selection Sets (`Large`):**
  - `MINDS-14` (`de, it, ko, pt`, selection set): `Large` **`21.97% / 11.40%`** vs `turn-1` `34.45% / 16.77%` and Legacy `24.29% / 10.94%`.
  - `Basis Conversations 1500` (`hi, ko, pt, ja, de, ar, it`, selection set): `Large` **`57.35% / 29.50%`** vs `turn-1` `66.99% / 31.22%` (`−9.63 / −1.72`, c600 vs `turn-1` not resolved) and Legacy `56.89% / 30.32%`. *Developed using Basis Conversations 1500, published by Basis (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`).*
  - `MLTurns-EN` dev: `Large` **`62.74% / 28.38%`** vs Legacy `77.03% / 37.64%` (`−14.29 / −9.27`).

---

## 7. Measured Streaming Latency, CPU ONNX Speed, Batched GPU Throughput & Peak VRAM

### End-to-End CPU ONNX Latency (`DuplexTurn-Nano v2.0`, Zero PyTorch)
Measured in isolated subprocesses on an idle **AMD Ryzen 7 9800X3D** (`OMP_NUM_THREADS=1`, **ONNX Runtime `1.31.1` & `1.32.0`**, pure NumPy causal log-mel extraction + ONNX Runtime INT8 per 80 ms streaming tick via `DuplexTurnNanoONNX.step_stream`, warmed past the 75-tick / 6.0 s KV cache fill; see `scripts/benchmark_nano_cpu.py`). Note: Smart Turn v3.2's reference timing (`6.70 ms` at 4t, 8 s full-window mel) was measured earlier in a separate isolated run and is normally called once per VAD pause rather than every 80 ms; stateless `predict()` on Nano v2.0 replays up to 75 ticks (`~101 ms` on a full 6 s clip at 4t), so `1.33 ms` applies specifically to incremental streaming (`StreamingTurnDetector` / `step_stream`), not stateless `DuplexTurnNanoTurnAnalyzer._predict_endpoint`.

| Model (INT8 ONNX, CPU-Only) | Size | Mode | ORT Intra-Op Threads (`OMP=1`) | `p50` | `p95` | `p99` |
|---|---|---|---|---|---|---|
| **`DuplexTurn-Nano v2.0` INT8** | `21.1 MB` | 1-ch EoU (KV-cached 80 ms tick, incl. NumPy mel) | `1` | **`3.44 ms`** | `3.52 ms` | n/a |
| **`DuplexTurn-Nano v2.0` INT8** | `21.1 MB` | 1-ch EoU (KV-cached 80 ms tick, incl. NumPy mel) | `4` | **`1.33 ms`** | `1.41 ms` | n/a |
| **`DuplexTurn-Nano v2.0` INT8** | `24.5 MB` | 2-ch Echo-JEPA Duplex + VAP (KV-cached 80 ms tick, incl. dual mel) | `1` | **`3.84 ms`** | `3.93 ms` | n/a |
| **`DuplexTurn-Nano v2.0` INT8** | `24.5 MB` | 2-ch Echo-JEPA Duplex + VAP (KV-cached 80 ms tick, incl. dual mel) | `4` | **`1.64 ms`** | `1.76 ms` | n/a |
| *Ref: `DuplexTurn-Nano v1.0` INT8* | `21.0 / 23.8 MB` | 1-ch / 2-ch full 6 s window (no KV cache) | `4` | `10.31 / 12.74 ms` | `10.37 / 12.89 ms` | `10.70 / 13.05 ms` |
| *Ref: `Smart Turn v3.2` INT8* | `8.3 MB` | 1-ch EoU only (8 s full window, incl. NumPy mel; earlier harness) | `1 / 4 / 8` | `19.53 / 6.70 / 4.60 ms` | `19.66 / 6.85 / 5.09 ms` | `19.70 / 6.89 / 5.32 ms` |

### Single-Stream GPU Latency (`DuplexTurn-Large` & `DuplexTurn-Small`, Isolated Subprocesses)
Measured via `scripts/benchmark_latency.py` with each configuration in its own fresh subprocess on an idle machine (re-encoding the full 8 s rolling audio window every tick, no KV cache):

| Model | Device | Mode | Channels | `p50` | `p95` | `p99` | Peak Alloc / Res VRAM |
|---|---|---|---|---|---|---|---|
| **`DuplexTurn-Large`** (`1.7B`) | RTX 5090 (bf16) | Eager (200 ticks) | 1-ch / 2-ch | `17.97 / 21.72 ms` | `18.05 / 21.78 ms` | `18.15 / 21.96 ms` | `4.21 / 4.27 GB` (alloc) |
| **`DuplexTurn-Large`** (`1.7B`) | RTX 5090 (bf16) | `torch.compile` (200 ticks) | 1-ch / 2-ch | **`14.16 / 17.82 ms`** | `14.23 / 18.35 ms` | `14.34 / 18.43 ms` | `4.24 / 4.41 GB` (1-ch) |
| **`DuplexTurn-Small`** (`0.6B`) | RTX 5090 (bf16) | Eager (200 ticks) | 1-ch / 2-ch | `15.93 / 17.63 ms` | `16.36 / 17.98 ms` | `16.55 / 18.24 ms` | `1.69 / 1.76 GB` (alloc) |
| **`DuplexTurn-Small`** (`0.6B`) | RTX 5090 (bf16) | `torch.compile` (200 ticks) | 1-ch / 2-ch | **`10.41 / 12.86 ms`** | `10.81 / 13.14 ms` | `10.88 / 13.23 ms` | `1.69 / 1.81 GB` (1-ch) |
| **`DuplexTurn-Small`** (`0.6B`) | Ryzen 7 9800X3D CPU (fp32) | Eager (15 ticks) | 1-ch | `255.75 ms` | `258.71 ms` | `258.92 ms` | CPU RAM |

### Batched Concurrent-Call GPU Throughput (`Large` & `Small`, Single RTX 5090, `torch.compile`, bf16)
Measured via `scripts/benchmark_throughput.py` (`scripts/throughput_benchmark_v2_5090.json`, 100 timed iterations per batch size, re-encoding the full 8 s audio window per stream every tick, including feature extraction). `Est. 80 ms Streams` is an estimate, `floor(B × 80 / batch_p50)`, extrapolated linearly from one batch size; concurrent streams were not measured directly (batches with `batch_p50 > 80 ms` are marked `n/a` for an 80 ms tick deadline, though `B=16` 1-ch `Large` at `86.01 ms` and `B=8` 2-ch `Large` at `82.53 ms` fit a 100 ms tick cadence).

| Model | Mode | Batch `B` | Batch `p50` | Batch `p95` | `ms / Stream` | Throughput (`ticks/s`) | Est. 80 ms Streams (Linear) | Peak Alloc / Res VRAM |
|---|---|---|---|---|---|---|---|---|
| **`DuplexTurn-Large`** (`1.7B`) | 1-ch | `1 / 4 / 8 / 16` | `14.73 / 24.79 / 47.85 / 86.01 ms` | `41.80 / 25.40 / 49.45 / 91.71 ms` | `14.73 / 6.20 / 5.98 /` **`5.38 ms`** | `67.9 / 161.4 / 167.2 /` **`186.0`** | `5 / 12 /` **`13`** `/ n/a` | `4.21–5.14 / 4.33–6.41 GB` |
| **`DuplexTurn-Large`** (`1.7B`) | 2-ch | `1 / 4 / 8` | `17.96 / 47.70 / 82.53 ms` | `18.82 / 49.42 / 88.53 ms` | `17.96 / 11.92 /` **`10.32 ms`** | `55.7 / 83.9 /` **`96.9`** | `4 /` **`6`** `/ n/a` | `4.27–5.14 / 4.45–6.37 GB` |
| **`DuplexTurn-Small`** (`0.6B`) | 1-ch | `1 / 4 / 8 / 16 / 32` | `10.41 / 18.15 / 33.30 / 57.15 / 111.15 ms` | `10.55 / 18.60 / 34.96 / 60.02 / 115.42 ms` | `10.41 / 4.54 / 4.16 /` **`3.57`** `/ 3.47 ms` | `96.0 / 220.4 / 240.3 /` **`280.0`** `/ 287.9` | `7 / 17 / 19 /` **`22`** `/ n/a` | `1.69–3.62 / 1.81–5.79 GB` |
| **`DuplexTurn-Small`** (`0.6B`) | 2-ch | `1 / 4 / 8` | `13.53 / 34.55 / 55.64 ms` | `13.77 / 35.92 / 63.10 ms` | `13.53 / 8.64 /` **`6.96 ms`** | `73.9 / 115.8 /` **`143.8`** | `5 / 9 /` **`11`** | `1.76–2.63 / 1.93–3.73 GB` |

---

## 8. Licensing, Attribution & Limitations

- **License:** Apache-2.0 (`LICENSE`). See `THIRD_PARTY_NOTICES.md` for complete attributions and provenance notes (including `Qwen3-ASR` Apache-2.0, `openai/whisper-base` rev `e37978b90c` Apache-2.0 per HF card / original OpenAI Whisper MIT with full MIT notice in `THIRD_PARTY_NOTICES.md`, `espnet/yodas`, `espnet/yodas2` rev `1b8ee74178` CC-BY-4.0 / underlying CC-BY-3.0, Microsoft `AEC-Challenge` CC-BY-4.0, `Smart Turn v3.1` Google Chirp 3 HD / Rime TTS / Google Cloud Service Terms §17 notice, `Chatterbox` Perth watermark notice, `Silero VAD` MIT notice, `MINDS-14`, `TurnBench` Mundo AI Dataset Public License v1.0 NonCommercial eval-only notice, `VoxTurn v1` CC-BY-NC-4.0 eval-only notice, `Smart Turn v3.2` BSD-2-Clause eval-only notice, `PatientDeskAI/kuroko` Apache-2.0 eval-only notice, and the Basis §7 attribution).
- **Basis §7 Attribution:** *Developed using Basis Conversations 1500, published by Basis* (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`).
- **Known Limitations:** `Large` and `Small` failed the pre-registered OpenYap EN 12k hard gate (`Large` statistically tied by point estimate, missing the `-0.002` lower-bound bar by `0.0008`; `Small` clearly behind); `ko` trails `turn-1` on `eot-bench` (`12.04%` vs `8.64%`), and `Small` trails Legacy on `zh` (`+3.29`) and `tr` (`+3.31` BC); `Nano v2.0` is statistically tied with `Nano v1.0` on `eot-bench` (`20.23% / 7.60%` strictly causal; `19.33% / 7.38%` containing-tick), trails GPU models (`turn-1`, Legacy, `Small`, `Large`), and trails `VoxTurn v1` on 7 of 13 non-English languages plus `en v1.0`; `Smart Turn v3.2` is smaller on disk (`8.3 MB` vs `21.1 MB`), covers 23 languages natively, and wins on its own 96%-synthetic test set (and Nano v2.0 Stage 1 trained on Smart Turn v3.1 across all 23 languages, so the 9 non-core languages are not zero-shot for Nano v2.0); `Nano v2.0` regressed relative to `Nano v1.0` on real same-corpus blind AEC streaming false alarms (`15/400` vs `8/400` at 3-tick + `INT>BC`), 256-class VAP (`2.51` vs `2.16` nats on HV-dev), and genuine human backchannel labeling (`0.5%` vs `86.3%`, as real human overlaps were disabled during v2.0 Stage-2 training); Kuroko outperforms DuplexTurn on TurnBench dev on both tasks; the main AEC echo test is same-corpus held-out (real AEC-in-the-loop hardware setups are untested), and continuous 80 ms streaming raises more echo false alarms than single-window aggregates; INT8 probabilities vary by up to `0.015` across ONNX Runtime versions (`1.31.1` vs `1.32.0`); `Large` and `Small` re-encode the full 8 s rolling window every tick (no KV cache yet); `FILLER_HESITATION` uses a keyword heuristic; `Large` and `Small` require a GPU for 80–100 ms ticks. For uploading to Hugging Face, use `git` (which honours `.gitignore`) or pass explicit `--exclude` / `ignore_patterns`, since `huggingface_hub` does not read `.hfignore`.
