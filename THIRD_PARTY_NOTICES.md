# Third-Party Notices and Data Provenance (DuplexTurn v2: Ultra / Large / Small / Nano)

DuplexTurn weights, adapters, ONNX exports, and code are released under the **Apache License 2.0** (`LICENSE`). All base models, training datasets, distillation teachers, tools, and evaluation/selection datasets are listed below with their licenses, provenance notes, and pinned revisions where available.

## Base Models & Upstream Architectures
- **Mistral Voxtral-Mini-4B-Realtime-2602** (`mistralai/Voxtral-Mini-4B-Realtime-2602`): Apache-2.0 (`DuplexTurn-Ultra` 4B backbone).
- **ISSEN-EOT v1.2 & v1.1** (`isseninc/issen-eot`, Apache-2.0): `DuplexTurn-Ultra` initializes its 50 Hz Voxtral adapter and vendored `_ultra_backbone.py` architecture from Apache-2.0 `isseninc/issen-eot` (`v1.2`), then replaces the mono `SemanticTimingBranch50Hz` via 100k 4-teacher Apache-2.0 distillation and adds the 7.55M-parameter `EchoJEPA50HzWorldModel` (`CausalEchoPhysics50Hz` + 480 ms Action-Conditioned Echo-JEPA + Conversational Predictive JEPA + self-calibrating echo gate + 3-class barge-in head + 2.0 s VAP head). `ISSEN-EOT v1.2` and `v1.1` were also used as Apache-2.0 distillation teachers in the 4-teacher Stage-1 super-ensemble.
- **Qwen3-ASR-1.7B-hf** (`Qwen/Qwen3-ASR-1.7B-hf`, rev `bcd2b5b7f32b480ab5790554cfa8347f246a14f3`): Apache-2.0 (`DuplexTurn-Large` Stage 1).
- **Qwen3-ASR-0.6B-hf** (`Qwen/Qwen3-ASR-0.6B-hf`, rev `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`): Apache-2.0 (`DuplexTurn-Small` Stage 1).
- **OpenAI Whisper Small** (`openai/whisper-small`, rev `973afd24965f72e36ca33b3055d56a652f456b4d`, encoder only): Apache-2.0 per the Hugging Face model card at this revision; original OpenAI Whisper release MIT (Copyright (c) 2022 OpenAI; MIT permission notice included below) (`DuplexTurn-Large` and `DuplexTurn-Small` Stage-2 `DuplexJEPAv2Unified`).
- **OpenAI Whisper Base** (`openai/whisper-base`, rev `e37978b90ca9030d5170a5c07aadb050351a65bb`, encoder only): Apache-2.0 per the Hugging Face model card at this revision; original OpenAI Whisper release MIT (Copyright (c) 2022 OpenAI; MIT permission notice included below) (`DuplexTurn-Nano`).

## Training Datasets & Preprocessing Tools
- **YODAS** (`espnet/yodas`, rev `83736300c8c8`, 14 languages: `ar, de, en, es, fr, hi, id, it, ja, ko, nl, pt, tr, zh`): CC-BY-3.0 (ESPnet / CMU; per-video Creative Commons attributions are maintained in upstream metadata at `https://huggingface.co/datasets/espnet/yodas`).
- **YODAS2** (`espnet/yodas2`, rev `1b8ee74178`): Dataset card CC-BY-4.0 / underlying Creative Commons YouTube audio licensed CC-BY-3.0 (ESPnet / CMU; per-video attributions maintained upstream at `https://huggingface.co/datasets/espnet/yodas2`). Used across **all 14 languages** (`ar, de, en, es, fr, hi, id, it, ja, ko, nl, pt, tr, zh`) with Silero-VAD natural pause segmentation and `yodas-v2` dev video-ID exclusion.
- **ASLP-lab Easy-Turn-Trainset** (`ASLP-lab/Easy-Turn-Trainset`, `https://huggingface.co/datasets/ASLP-lab/Easy-Turn-Trainset`): Apache-2.0. Used in the 100k Stage-1 super-ensemble (`10,000` real-speech turns; strictly disjoint from `ASLP-lab/Easy-Turn-Testset`).
- **Microsoft AEC-Challenge 16 kHz**: Original source: Microsoft Acoustic Echo Cancellation Challenge (`https://github.com/microsoft/AEC-Challenge`, CC-BY-4.0); downloaded via Hugging Face repackaging `richiejp/aec-challenge-16k` (`https://huggingface.co/datasets/richiejp/aec-challenge-16k`, rev `af84a26b20`, CC-BY-4.0). `real/shard_0000..0001.tar` were used for Stage-2 real hardware echo training, `real/shard_0002.tar` for dev/selection, and `blind_test_set/shard_0000.tar` was evaluation-only (`0/200` recording sessions or microphone recordings overlap training or dev; note 38 blind files reuse far-end playback prompts that appear in training and 23 reuse far-end prompts that appear in dev).
- **HarperValleyBank** (`https://github.com/gridspace/HarperValleyBank` / `https://huggingface.co/datasets/kyutai/harper-valley-bank` or Gridspace release): CC-BY-4.0 (Gridspace / Stanford).
  - *v2 (`v3` 0-leak) Stage-2 split (`Ultra`, `Large`, `Small`):* Strictly speaker-disjoint with explicit `speaker_id is not None` handling (fixing the earlier `v2.2` falsy-0 bug): `922` train calls (`43` speakers), `49` test calls (`11` unseen speakers including `hv_0`), **`0` shared speakers and `0` shared audio frames**.
  - *Nano (`=v2.1`) split:* Call-disjoint (first 90% of calls train, last 145 calls dev/selection; speakers shared across calls).
- **OtoSpeech** (`otoearth/otoSpeech-full-duplex-280h`, `https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h`): CC-BY-4.0 (otoearth).
  - *v2 (`v3` 0-leak) Stage-2 & `conv_v3` split (`Large`, `Small`, and `Ultra` adapter):* Strictly speaker-disjoint for DuplexTurn's own training: `540` train sessions (`266` speakers), `22` dev sessions (`26` speakers), `26` test sessions (`28` unseen speakers), **`0` shared speakers and `0` shared audio frames**. Note: `Ultra`'s frozen upstream `ISSEN-EOT v1.2` base weights were trained on `otoSpeech`, so `otoSpeech` speaker-disjointness applies only to DuplexTurn's own Stage-2 adapter training on `Ultra` (while `Large`/`Small`'s `Whisper-Small` Stage-2 is completely clean of `otoSpeech` test speakers).
  - *Nano (`=v2.1`) split:* Shards `00..31` train, `32..34` dev, `35..39` session-disjoint test (`37` sessions, `48/68` speakers also in train/dev). Note: v1-era Stage-1 and judge training used ~1,120 of 1,125 conversations with no surviving session manifest, so frozen Stage-1 exposure on shards `35..39` cannot be ruled out.
- **Smart Turn v3.1 (`pipecat-ai/smart-turn-data-v3.1-train`)**: CC-BY-4.0 (Pipecat, with Liva AI, Midcentury, and MundoAI). **Synthetic TTS notice:** Upstream Smart Turn v3.1 contains synthetic speech generated using **Google Chirp 3 HD** and **Rime TTS** (upstream Google Cloud Service Terms §17 regarding model training on Google TTS outputs is a noted compliance consideration for downstream commercial users). **Scope by tier:** All four tiers (`Ultra`, `Large`, `Small`, and `Nano`) included Smart Turn v3.1 across **all 23 languages**, so the Google TTS §17 notice applies to all four tiers and the 9 non-core languages are not zero-shot (`0` exact PCM duplicates against `smart-turn-data-v3.2-test`).
- **Open Yap 1K** (`TheAgenticDataCompany/open-yap-1k`, `https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k`, `https://theagenticdatacompany.com/open-yap-1k`): Published by **The Agentic Data Company** (CC-BY-4.0 / Data Use Agreement). Used in Stage-1 (v1 lineage) and Stage-2 training under the dataset's model-weights release terms; raw audio and conversation IDs are never redistributed. Downstream commercial users should review the upstream Open Yap 1K Data Use Agreement alongside Apache-2.0.
- **MLTurns (EN + TR + KO + DE + IT)**: Synthetic voice-agent turns generated with `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` (Apache-2.0), `Chatterbox Multilingual v2` (MIT; audio outputs carry Chatterbox's Perth audio watermark), and `Common Voice 17` reference speakers (CC0). Used for development/selection in `Ultra`/`Large`/`Small`.
- **Silero VAD**: MIT License (Silero Team). Used to build YODAS2 and stereo Stage-2 labels.

## Offline Distillation Teachers (100% Apache-2.0)
- **isseninc/issen-eot v1.2 & v1.1**: Apache-2.0 (4-teacher Stage-1 super-ensemble).
- **p99lab/turn-1** (rev `a263dcbe`): Apache-2.0 (v1 lineage and 4-teacher Stage-1 super-ensemble).
- **DuplexTurn-Large v2.2** (`Qwen3-ASR-1.7B` Apache-2.0 lineage, warm-started from internal Qwen3-ASR judges trained on OpenYap, OtoSpeech, HarperValleyBank, Smart Turn v3.1 English, and Apache-2.0 Kokoro TTS): Apache-2.0 (4-teacher Stage-1 super-ensemble).

## Evaluation & Model-Selection Datasets and Reference Baselines (Never Trained On)
- **Basis Conversations 1500:** *Developed using Basis Conversations 1500, published by Basis* (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`). Model-selection set (used during Stage-1 selection; never trained on or redistributed).
- **MINDS-14** (`PolyAI/minds14`): CC-BY-4.0 (PolyAI). Model-selection set (never trained on).
- **livekit/eot-bench-data** (rev `ae834af9e9`, v1.1): CC-BY-4.0 (LiveKit). Strictly evaluation only; never trained on.
- **pipecat-ai/smart-turn-data-v3.2-test** (rev `dfc179241f`, 23 languages): CC-BY-4.0 (Pipecat). Strictly evaluation only; never trained on.
- **ASLP-lab/Easy-Turn-Testset** (`https://huggingface.co/datasets/ASLP-lab/Easy-Turn-Testset`, 600 clips: 300 real + 300 synthetic): Apache-2.0. Strictly evaluation only; never trained on.
- **pipecat-ai/smart-turn-v3 (`Smart Turn v3.2`)** (`https://huggingface.co/pipecat-ai/smart-turn-v3`, rev `f766f81d3cfdf7737ac64aad813d91bbfd56bf93`, `smart-turn-v3.2-gpu.onnx`, sha256 `ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be`): BSD-2-Clause (Pipecat / Daily). Strictly evaluation baseline only.
- **mundo-ai/turn-benchmark-dev** (`TurnBench`, snapshot `8fa18a24be51528a45397b35cbcaecd84202062b`) & **SesameAILabs/turnbench** (official v2 scorer, Apache-2.0): Dataset licensed under Mundo AI Inc.'s **Dataset Public License v1.0** (**NonCommercial** use only, with Voice Cloning Restrictions). **Never used in training, distillation, or checkpoint selection** for any `v3` (`Ultra`, `Large`, `Small`) artifact (evaluation only).
- **AustinXiao/voxturn (`VoxTurn v1`)**: CC-BY-NC-4.0 (NonCommercial). Strictly evaluation baseline only; never used in training, distillation, or model selection.
- **PatientDeskAI/kuroko** (rev `d60fe92c33`): Apache-2.0. Open evaluation baseline compared on `TurnBench dev` and `AEC-Challenge blind_test_set`.
- **Excluded completely (neither trained on nor used for selection):** `SpokenWOZ`, `Seamless Interaction`.

## OpenAI Whisper MIT License Notice (Original Upstream Release)

MIT License

Copyright (c) 2022 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
