# Third-Party Notices and Data Provenance (DuplexTurn: Large / Small / Nano)

DuplexTurn weights, ONNX exports, and code are released under the **Apache License 2.0** (`LICENSE`). All base models, training datasets, distillation teachers, tools, and evaluation/selection datasets are listed below with their licenses, provenance notes, and pinned revisions where available.

## Base Models
- **Qwen3-ASR-1.7B-hf** (`Qwen/Qwen3-ASR-1.7B-hf`, rev `bcd2b5b7f32b480ab5790554cfa8347f246a14f3`): Apache-2.0 (`DuplexTurn-Large`).
- **Qwen3-ASR-0.6B-hf** (`Qwen/Qwen3-ASR-0.6B-hf`, rev `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`): Apache-2.0 (`DuplexTurn-Small`).
- **OpenAI Whisper Base** (`openai/whisper-base`, rev `e37978b90ca9030d5170a5c07aadb050351a65bb`, encoder only): Apache-2.0 per the Hugging Face model card at this revision; original OpenAI Whisper release MIT (Copyright (c) 2022 OpenAI; MIT permission notice included below) (`DuplexTurn-Nano`).

## Training Datasets & Preprocessing Tools
- **YODAS** (`espnet/yodas`, rev `83736300c8c8`, 14 languages: `ar, de, en, es, fr, hi, id, it, ja, ko, nl, pt, tr, zh`): CC-BY-3.0 (ESPnet / CMU; per-video Creative Commons attributions are maintained in upstream metadata at `https://huggingface.co/datasets/espnet/yodas`).
- **YODAS2** (`espnet/yodas2`, rev `1b8ee74178`, 11 non-English languages: `ar, de, hi, id, it, ja, ko, nl, pt, tr, zh`, shards `>= 12/20` strictly video-ID disjoint from dev): Dataset card CC-BY-4.0 / underlying Creative Commons YouTube audio licensed CC-BY-3.0 (ESPnet / CMU; per-video attributions maintained upstream at `https://huggingface.co/datasets/espnet/yodas2`).
- **Microsoft AEC-Challenge 16 kHz**: Original source: Microsoft Acoustic Echo Cancellation Challenge (`https://github.com/microsoft/AEC-Challenge`, CC-BY-4.0); downloaded via Hugging Face repackaging `richiejp/aec-challenge-16k` (`https://huggingface.co/datasets/richiejp/aec-challenge-16k`, rev `af84a26b20`, CC-BY-4.0). `real/shard_0000..0001.tar` were used for Stage-2 `DuplexAdapter` / `EchoJEPADuplexAdapter` real hardware echo training, `real/shard_0002.tar` for dev/selection, and `blind_test_set/shard_0000.tar` was strictly evaluation-only (0/200 sessions overlap training).
- **HarperValleyBank** (`https://github.com/gridspace/HarperValleyBank` / `https://huggingface.co/datasets/kyutai/harper-valley-bank` or Gridspace release): CC-BY-4.0 (Gridspace / Stanford). In v2.1 Stage-2 training, splits are call-disjoint (first 90% of calls train, last 145 calls dev/selection; actors/speakers are shared across calls, so splits are not speaker-disjoint).
- **OtoSpeech** (`otoearth/otoSpeech-full-duplex-280h`, `https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h`): CC-BY-4.0 (otoearth). In v2.1 Stage-2 training and Nano v2.1 Stage-1 data building, shards `00..31` were used for train, shards `32..34` for dev selection, and shards `35..39` (`37` sessions, `0` session/audio overlap with Stage-2 train/dev, `48/68` speakers also in train/dev) were held out as a session-disjoint Stage-2 test set. Note: v1-era Stage-1 and judge training used ~1,120 of 1,125 `otoSpeech` conversations with no surviving session manifest, so frozen Stage-1 exposure on shards `35..39` cannot be ruled out.
- **Smart Turn v3.1 (`pipecat-ai/smart-turn-data-v3.1-train`)**: CC-BY-4.0 (Pipecat, with Liva AI, Midcentury, and MundoAI). **Synthetic TTS notice:** Upstream Smart Turn v3.1 contains synthetic speech generated using **Google Chirp 3 HD** and **Rime TTS** (upstream Google Cloud Service Terms §17 regarding model training on Google TTS outputs is a noted compliance consideration for downstream commercial users). **Scope by tier:** `DuplexTurn-Large` and `DuplexTurn-Small` Stage 1 used only the English portion of Smart Turn v3.1 (`28.1 h`, 4.7% weight). `DuplexTurn-Nano v2.0` and `v2.1` Stage 1 trained on Smart Turn v3.1 across **all 23 languages** (0 exact PCM duplicates against `smart-turn-data-v3.2-test`, but the 9 non-core languages are not unseen/zero-shot for Nano v2.x).
- **Open Yap 1K** (`TheAgenticDataCompany/open-yap-1k`, `https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k`, `https://theagenticdatacompany.com/open-yap-1k`): Published by **The Agentic Data Company** (CC-BY-4.0 / Data Use Agreement). Used for training under the dataset's commercial model-weights release terms; raw audio and conversation IDs are never redistributed.
- **MLTurns (EN + TR)**: Synthetic voice-agent turns generated with `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` (Apache-2.0), `Chatterbox Multilingual v2` (MIT; audio outputs carry Chatterbox's Perth audio watermark), and `Common Voice 17` reference speakers (CC0).
- **Silero VAD**: MIT License (Silero Team). Used to build YODAS2 training labels and in TurnBench evaluation.

## Offline Distillation Teachers
- **p99lab/turn-1** (rev `a263dcbe`): Apache-2.0.
- **Internal Qwen3-ASR judges (`judge-v9`, `judge-v5L`; `judge-v3b` is in `judge-v9`'s lineage)**: Trained, per project records, on OpenYap, OtoSpeech, HarperValleyBank, and Smart Turn v3.1 English data (which included Google Chirp 3 HD and Rime TTS speech) plus Apache-2.0 Kokoro TTS synthetic dictation/task turns.

## Evaluation & Model-Selection Datasets and Reference Baselines (Never Trained On)
- **Basis Conversations 1500:** *Developed using Basis Conversations 1500, published by Basis* (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`). Model-selection set (used during Stage-1 selection; never trained on or redistributed).
- **MINDS-14** (`PolyAI/minds14`): CC-BY-4.0 (PolyAI). Model-selection set (used during Stage-1 selection; never trained on).
- **livekit/eot-bench-data** (rev `ae834af9e9`, v1.1): CC-BY-4.0 (LiveKit). Strictly evaluation only; never trained on.
- **pipecat-ai/smart-turn-data-v3.2-test** (rev `dfc179241f`, 23 languages): CC-BY-4.0 (Pipecat). Strictly evaluation only (never trained on; scored across v1.0, three v2.0 candidates, and v2.1).
- **pipecat-ai/smart-turn-v3 (`Smart Turn v3.2`)** (`https://huggingface.co/pipecat-ai/smart-turn-v3`, rev `f766f81d3cfdf7737ac64aad813d91bbfd56bf93`, `smart-turn-v3.2-gpu.onnx`, sha256 `ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be`): BSD-2-Clause (Pipecat / Daily). Strictly evaluation baseline only; NEVER used in training, distillation, or model selection.
- **mundo-ai/turn-benchmark-dev** (`TurnBench`, rev `c29aa4e642`): Licensed under Mundo AI Inc.'s **Dataset Public License v1.0** (**NonCommercial** use only, with Voice Cloning Restrictions; see `LICENSE` in the dataset repo). Strictly eval-only via the official `SesameAILabs/turnbench` harness; NEVER used in training, distillation, or model selection.
- **AustinXiao/voxturn (`VoxTurn v1`)**: CC-BY-NC-4.0 (NonCommercial). Strictly evaluation baseline only; NEVER used in training, distillation, or model selection.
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
