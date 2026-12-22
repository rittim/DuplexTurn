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

# DuplexTurn v2: Full-Duplex Turn-Taking & Echo-Proof Barge-In (`Ultra` / `Large` / `Small` / `Nano`)

**Website & Live Browser Demo:** [duplexturn.ai](https://duplexturn.ai) | **Weights (Hugging Face):** [neilonix88/DuplexTurn](https://huggingface.co/neilonix88/DuplexTurn) | **Code (GitHub):** [rittim/DuplexTurn](https://github.com/rittim/DuplexTurn) | **iOS App:** [rittim/DuplexTurn-iOS](https://github.com/rittim/DuplexTurn-iOS)

> **Release status:** `DuplexTurn v2` (SDK `2.3.0`, all four Apache-2.0 tiers: **`Ultra`**, **`Large v2`**, **`Small v2`**, and audited **`Nano v2` `=v2.1`**) is live on Hugging Face (`neilonix88/DuplexTurn`). Pin `revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732"` in production (`Nano` weights are unchanged from `v2.1` and live at the same commit).

**DuplexTurn v2** is an Apache-2.0, 14-language, audio-native turn-taking and echo-proof barge-in model family built with 100% commercially permissive models and distillation teachers (zero `CC-BY-NC` or `NonCommercial` models/datasets such as `VoxTurn` or `TurnBench` in training, distillation, or checkpoint selection; see `THIRD_PARTY_NOTICES.md` for Open Yap 1K DUA and Smart Turn Google TTS §17 notices):
- **`DuplexTurn-Ultra` (`EchoJEPA-Voxtral-4B`, `744.85 MB` adapter on Apache-2.0 `mistralai/Voxtral-Mini-4B-Realtime-2602`, GPU):** Unifies a 4-teacher-distilled 50 Hz `SemanticTimingBranch50Hz` with our strictly causal (`0.0` at native 16 kHz across 9-12 tests on real TurnBench conversation `105`; polyphase 48->16 kHz resampling introduces up to `2.06e-2` worst-seed / `4.90e-3` single-seed boundary bleed before the model; `<= 1.19e-7` channel-swap equivariance) 7.55M-param **`EchoJEPA50HzWorldModel`** (`CausalEchoPhysics50Hz` + 480 ms Action-Conditioned Echo-JEPA + Conversational Predictive JEPA + self-calibrating echo gate + 3-class barge-in head + 4-horizon 256-state VAP). On LiveKit's official `eot-bench v1.1` upstream ground-truth `silence_spans` grid (`with_msgs`, matching upstream commit `d9b5675`, applied post-lock; see `MODEL_CARD.md` for both upstream and legacy grids), **Ultra breaks under 600 ms across 14 languages** at **`597.4 ms` `l5`** (`14L_v11 c300 = 14.60% / 5.18%`, `14cfg_v10 = 14.06% / 4.92%`, `13 non-EN l5 = 584.7 ms`, `EN_v11 = 16.13% / 762.7 ms`, `en_v10 = 8.51%` `c300` / `559.8 ms` `l5`; audio-only `en_v10 = 8.37%`), statistically beating like-for-like **`ISSEN-EOT v1.2`** across all 5 headline metrics (`-47.4 [-71.1, -22.6] ms` 14L `l5`, `-1.29 [-1.83, -0.77]` 14L `c300`, `-140.8 [-234.1, -49.7] ms` EN `l5`, 2,000-draw cluster bootstrap; vs `ISSEN-EOT v1.2` author-published `615.1 ms` 14L / `588.5 ms` 13 non-EN, Ultra leads by `17.7 ms` and `3.8 ms`). On real speakerphone **`AEC-Challenge blind_test_set`** (800 raw recordings from `t=0`, 320 ms warmup, fixed default threshold `0.75`), **`StreamingTurnDetector(ultra)`** (real-time `80 ms` ticks, `6 s` rolling window, 3-tick = 240 ms) achieves **`8/400` (`2.00%`) FA, `400/400` (`100.0%`) DT, `0/400` onset BC, and `3/400` (`0.75%`) any-tick BC**, while single-pass `predict_stereo` (120 ms persistence) achieves **`0.9981` ROC-AUC** with **`9/400` (`2.25%`) FA and `400/400` (`100.0%`) DT** (13.4x fewer false barge-ins than `ISSEN-EOT v1.2`'s `121/400` at `0.75`), matches reproduced `ISSEN-EOT v1.2` on official 50 Hz **`TurnBench v2`** (`89.88%` EOT@200ms / `89.53%` INT@200ms / `93.88%` INT@500ms; `ISSEN-EOT v1.2` author-published: `90.50% / 89.91%`), and reaches **`1.4958` nats** on strictly 0-leak `HarperValleyBank` VAP (`11` unseen speakers incl. `hv_0`) and **`1/54` (`1.85%`)** BC FA (`36/46` = `78.3%` INT) on `otoSpeech` (`28` test speakers disjoint from DuplexTurn's own adapter training; note `Ultra`'s frozen `ISSEN-EOT v1.2` base weights were trained on `otoSpeech` upstream).
- **`DuplexTurn-Large v2` (`2.14B`, `4.29 GB`, `duplexturn-gpu-v2.2`, GPU):** Fast full-band 16 kHz `Qwen3-ASR-1.7B` Stage 1 (`14L_v11 = 14.15% / 5.59% / 635.4 ms`, `14cfg_v10 = 13.69% / 5.34% / 614.2 ms`, `EN_v11 = 17.33% / 794.4 ms`; statistically beats `ISSEN-EOT v1.2` on 14L `c300` by `-1.87 [-2.73, -1.03]` pts and EN `l5` by `-138.0 [-238.8, -41.4] ms`) paired with our strictly 0-leak 25 Hz (`40 ms`) **`DuplexJEPAv2Unified`** Stage 2 (`5.65 ms` duplex / `16.15 ms` EoU on RTX 5090; **`9/400` FA, `396/400` DT, `0/400` onset BC** on 800 raw AEC at `0.90`; **`1.5905` nats** 0-leak HV VAP; **`0/54` (`0.0%`)** 0-leak `otoSpeech` BC FA, `28/46` INT).
- **`DuplexTurn-Small v2` (`0.89B`, `1.78 GB`, `duplexturn-gpu-v2.2`, GPU):** Compact full-band 16 kHz `Qwen3-ASR-0.6B` Stage 1 (`14L_v11 = 15.01% / 5.90% / 643.0 ms`, `14cfg_v10 = 14.47% / 5.69% / 627.1 ms`, `ko = 12.04%`; statistically beats `ISSEN-EOT v1.2` on 14L `c300` by `-0.98 [-1.79, -0.17]` pts) paired with the same 0-leak Stage-2 module (`5.67 ms` duplex / `14.58 ms` EoU; `9/400` raw AEC FA, `396/400` DT, `0/400` onset BC; `1.5905` nats 0-leak HV VAP; `0/54` 0-leak BC FA).
- **`DuplexTurn-Nano v2` (`23.9M`, `21.05 MB` EoU / `24.44 MB` Duplex INT8 ONNX, CPU & Browser WASM, zero PyTorch):** Retains audited `v2.1` 40 ms KV-cached Hybrid Whisper-base + Causal LeJEPA + 480 ms Echo-JEPA weights unchanged (`1.30 / 1.57 ms` isolated or `1.43 / 1.73 ms` dual-graph per 40 ms tick on 4 CPU threads; `19.89% / 7.70%` strictly causal on 14-config `eot-bench v1.1`, `23.49%` EN v1.1, `760 ms` 14L `l5`; `6/400` crop / `7/400` raw AEC FA; `0/250` session-disjoint BC FA with `84/101` INT caught).

| Model | License | Runtime (`B=1 p50`, incl. mel) | `eot-bench v1.1` 14L `l5` / `c300 / c600` (official grid, ↓) | `en_all_v11` `l5` / `c300` (`en_v10`, ↓) | Official TurnBench v2 (`EOT@200` / `INT@200` / `INT@500`, ↑) | Real Speakerphone `AEC` 800 Raw (`FA / DT`, 3-tick, 320 ms warmup) |
|---|---|---|---|---|---|---|
| **`DuplexTurn-Ultra`** *(4B, `745 MB` adapter)* | **Apache-2.0** | RTX 5090 `18.85-23.23 ms` mono / `56.37 ms` stereo (6 s, `80 ms` tick) | **`597.4 ms`** · **`14.60% / 5.18%`** *(14cfg `14.06% / 4.92%`)* | **`762.7 ms`** · **`16.13%`** *(v10 `8.51%`; audio `8.37%`)* | **`89.88%`** / **`89.53%`** / **`93.88%`** | **`8/400`** (`2.00%`) / **`400/400`** (`100%`) SDK 80 ms *(9/400 single-pass, AUC `0.9981`)* |
| **`DuplexTurn-Large v2`** *(2.14B, `4.29 GB`)* | **Apache-2.0** | RTX 5090 **`5.65 ms`** duplex / `16.15 ms` EoU (6 s) | `635.4 ms` · **`14.15% / 5.59%`** *(14cfg `13.69% / 5.34%`)* | `794.4 ms` · `17.33%` *(v10 `10.92%`)* | `67.82%` / `74.87%` / `79.30%` *(25 Hz 0-leak S2)* | **`9/400`** (`2.25%`) / **`396/400`** (`99.0%`) @ `0.90` |
| **`DuplexTurn-Small v2`** *(0.89B, `1.78 GB`)* | **Apache-2.0** | RTX 5090 **`5.67 ms`** duplex / `14.58 ms` EoU (6 s) | `643.0 ms` · `15.01% / 5.90%` *(14cfg `14.47% / 5.69%`)* | `842.8 ms` · `18.30%` *(v10 `10.78%`)* | `67.82%` / `74.87%` / `79.30%` *(25 Hz 0-leak S2)* | **`9/400`** (`2.25%`) / **`396/400`** (`99.0%`) @ `0.90` |
| **`DuplexTurn-Nano v2`** *(21-24.4 MB INT8, `=v2.1`)* | **Apache-2.0** | **CPU 4t: `1.30 / 1.57 ms` isolated (`1.43 / 1.73 ms` dual) · WASM** | `760 ms` · `20.44% / 7.97%` *(14cfg `19.89% / 7.70%`)* | `23.49%` *(v10 `15.74%`)* | n/a | **`7/400`** (`1.75%`) / **`397/400`** (`99.25%`) @ `0.75` |
| `ISSEN-EOT v1.2` *(4B, like-for-like repro)* | Apache-2.0 | RTX 5090 `18.9-23.4 ms` mono / `48.2 ms` stereo (6 s) | `653.2 ms` · `16.02% / 5.82%` *(14cfg `15.32% / 5.50%`)* | `918.2 ms` · `18.49%` *(v10 `8.79%`; audio `12.34%`)* | `89.88%` / `89.58%` / `93.97%` | `121/400` @ `0.75` · `48/400` (`379` DT) @ `0.90` *(AUC `0.9705`)* |
| `p99lab/turn-1` *(2.3B)* | Apache-2.0 | GPU | `15.33% / 6.31%` *(14cfg `14.73% / 6.01%`)* | `19.05%` *(v10 `10.64%`)* | EoU only | EoU only |
| `VoxTurn v1` *(~0.8B)* | CC-BY-NC-4.0 | GPU | `19.46% / 7.51%` *(14cfg `19.27% / 6.98%`)* | `21.13%` *(v10 `8.51%`)* | n/a | n/a |
| `Pipecat Smart Turn v3.2` *(8M, 8.3 MB INT8)* | BSD-2-Clause | CPU `6.70 ms` (4t, 8 s window) | `36.77% / 13.34%` *(14cfg `35.93% / 12.82%`)* | `44.58%` *(v10 `32.77%`)* | n/a | EoU only |
| `PatientDeskAI/kuroko` *(EN-only)* | Apache-2.0 | GPU | EN-only | EN-only | `~87.1%` *(lit.)* | Fails (`355/400` single-win FPR) |

*Honest caveats up front:* `DuplexTurn-Ultra` beats like-for-like `ISSEN-EOT v1.2` across 13 of 14 languages on `l5` (`hi` is tied at `+3.7 ms`; vs `ISSEN-EOT v1.2` author-published `615.1 ms` 14L / `588.5 ms` 13 non-EN, Ultra leads by `17.7 ms` and `3.8 ms`), is slower than `ISSEN-EOT v1.2` on `en v1.0` `l5` (`559.8 ms` vs `499.8 ms`) while winning `en v1.0` `c300` (`8.51%` vs `8.79%`), adds `+8.2 ms` on 6 s stereo (`56.37 ms` vs `48.2 ms`) for its Echo-JEPA world model while matching mono speed (`18.85-23.23 ms`), and streams at `80 ms` ticks (`1,280` samples) so `56.1-56.4 ms` stereo stays real-time on RTX 5090. Switching `eot-bench` scoring to upstream ground-truth `silence_spans` labels (matching upstream commit `d9b5675`) happened post-lock; on the legacy locked-runner labels, Ultra still leads 14L `l5` (`619.5` vs `661.9 ms`) while trailing `ISSEN-EOT v1.2` on `en l5` (`1,071.9` vs `1,040.1 ms`). On `TurnBench v2` dev, `Ultra` matches reproduced `ISSEN-EOT v1.2` (`89.88%` EOT / `89.53%` INT vs `89.88%` / `89.58%`; `ISSEN-EOT v1.2` author-published is `90.50% / 89.91%`), whereas `Large`/`Small`'s 25 Hz 0-leak Stage-2 module (`67.82%` EOT / `74.87%` INT) is optimized for fast `5.65 ms` speakerphone barge-in + `1.5905`-nat VAP. `p99lab/turn-1` still leads Korean `c300` (`8.64%` vs `Ultra` `10.47%`, `Small v2` `12.04%`). On `smart-turn-v3.2-test`, `Ultra` (`0.9886`) beats `Smart Turn v3.2` (`0.9849`) on the 14 core languages, while `Smart Turn v3.2` (`8.3 MB`, 23 native languages) leads across its 9 extra languages (`0.9781` 23-lang mean) and `ISSEN-EOT v1.2` slightly edges `Ultra` (`0.9844` vs `0.9829` pooled; all four tiers trained on 23-language Smart Turn v3.1). `LiveKit v1.1` (proprietary license) reports lower closed-model `eot-bench` error (`13.4%` EN), and `LiveKit v1.1-mini` (LiveKit license) reports slightly faster 14L `l5` (`744 ms` vs `Nano` `760 ms`, while `Nano` leads EN `23.49%` vs `25.6%`). `Nano` keeps audited `v2.1` weights unchanged (a `Nano v3` candidate regressed `+0.43` to `+2.35` pts across the first 5 `eot-bench` languages and was held back). `AEC-Challenge` is same-corpus held-out (`38` blind clips reuse training far-end prompts and `23` reuse dev far-end prompts; real hardware AEC-in-the-loop devices are untested). See `MODEL_CARD.md` for full disclosures.

---

## Try DuplexTurn-Nano in 30 Seconds (Zero PyTorch)

### 1. One-Line Pipecat Drop-In (CPU, Zero PyTorch)
`DuplexTurnNanoTurnAnalyzer` subclasses Pipecat's `BaseSmartTurn` (the same base class as `LocalSmartTurnAnalyzerV3`), with incremental KV-cached `step_stream` state during the first 6.0 s of a turn and clean sliding-window replay past 6.0 s (tested on `pipecat-ai 1.19.0`, zero PyTorch):

```bash
pip install "duplexturn[hub]" "pipecat-ai>=1.18.0"
```
```python
from duplexturn.plugins.pipecat_nano import DuplexTurnNanoTurnAnalyzer

# Swap out LocalSmartTurnAnalyzerV3() in one line (downloads audited Nano ONNX from Hugging Face):
turn_analyzer = DuplexTurnNanoTurnAnalyzer(
    "neilonix88/DuplexTurn",
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
    cpu_count=4,
)
```

### 2. Instant Browser Mic Demo (Zero Server, ONNX Runtime Web WASM)
`demo/browser.html` auto-detects `duplexturn_nano_v21_eou_int8.onnx` (`21.05 MB`, 40 ms `slot_ring`), v2.0 (80 ms `chunk_ring`), and v1.0 in `onnxruntime-web 1.21.0` WASM (against Python ORT `1.32.0` across 402 playground ticks, WASM reaches `max |Δp| = 2.51e-2` with `0` sequence mismatches):

```bash
python3 -m http.server 8000
# Open http://127.0.0.1:8000/demo/browser.html and click "Load Model" -> "Start Microphone"
```

### 3. Pure-CPU Python API (5 Lines, Zero PyTorch)
```bash
pip install duplexturn            # pure CPU: numpy + onnxruntime>=1.31.1,<1.33 only
# pip install "duplexturn[hub]"   # optional: auto-download from Hugging Face ("neilonix88/DuplexTurn")
# pip install "duplexturn[gpu]"   # optional: PyTorch + transformers for Large / Small
# pip install "duplexturn[ultra]" # optional: PyTorch + transformers + mistral-common for Ultra (4B)
```
```python
import numpy as np
from duplexturn import load_nano_onnx, StreamingTurnDetector

model = load_nano_onnx(
    "neilonix88/DuplexTurn",
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
    quantized=True,
    num_threads=4,
)
detector = StreamingTurnDetector(model)  # auto-uses default interrupt_thr (0.75 Nano), 3-tick, 320 ms warmup
detector.reset_turn()
assert detector.tick().action == "WAIT"

chunk_u = np.zeros(640, dtype=np.float32)      # 40 ms @ 16 kHz mono float32
chunk_a = np.zeros(640, dtype=np.float32)      # optional speaker loopback for echo-proof barge-in
detector.push_audio(chunk_u, chunk_a)
pred = detector.tick()                         # WAIT, PREFILL, COMMIT, BARGE_IN, BACKCHANNEL
print("P(COMPLETE):", pred.p_complete, "P(TRUE_INTERRUPT):", pred.p_true_interrupt)
```

---

## GPU Quick Start (`Ultra` 4B / `Large v2` / `Small v2`)

### DuplexTurn-Ultra (`EchoJEPA-Voxtral-4B`, 50 Hz Full-Duplex + Mono)
```python
import numpy as np
from duplexturn import load_ultra_model, StreamingTurnDetector

# Loads self-contained 745 MB adapter.safetensors on top of Apache-2.0 mistralai/Voxtral-Mini-4B-Realtime-2602:
ultra = load_ultra_model(
    "neilonix88/DuplexTurn",
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
    device="cuda:0",
)

# 1. Full 50 Hz stereo full-duplex EOT + interruption + Echo-JEPA barge-in + 2.0 s VAP:
stereo = ultra.predict_stereo(user_wav_16k, agent_wav_16k, sr=16000)
print(stereo["eot_prob"].shape, stereo["int_prob"].shape, stereo["bargein_prob"].shape)

# 2. Or plug straight into StreamingTurnDetector / Pipecat / LiveKit (auto-uses interrupt_thr=0.75, 80 ms / 1,280 samples):
detector = StreamingTurnDetector(ultra)
detector.reset_turn(agent_context="Could you please confirm your full name and zip code?")
detector.push_audio(np.zeros(1280, dtype=np.float32))
pred = detector.tick()
```

### DuplexTurn-Large v2 & Small v2 (`5.65 ms` Fast GPU Duplex)
```python
import numpy as np
from duplexturn import load_model, StreamingTurnDetector

model = load_model(
    "neilonix88/DuplexTurn",
    tier="large",  # "ultra" | "large" | "small"
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
    device="cuda",
)
detector = StreamingTurnDetector(model)  # auto-uses interrupt_thr=0.90 for Large/Small v2 (0.75 for Ultra/Nano)
detector.reset_turn(agent_context="Could you please confirm your full name and zip code?")
detector.push_audio(user_chunk=np.zeros(640, dtype=np.float32))
pred = detector.tick()
print(pred.action, pred.p_complete, pred.p_true_interrupt, pred.p_shift_200ms)
```

- **Pipecat (`Nano`, `Small`, `Large`, or `Ultra`):** `DuplexTurnNanoTurnAnalyzer` (drop-in `BaseSmartTurn` subclass) and `DuplexTurnPipecatProcessor` (full-duplex `FrameProcessor` with `tier="ultra"|"large"|"small"`, `revision=`, automatic `default_interrupt_thr`, native tick slicing at `40 ms / 640 samples` for Nano/Small/Large or `80 ms / 1,280 samples` for Ultra, 320 ms warm-up gate, and 3-tick confirmation).
- **LiveKit Agents (all 4 tiers):** `DuplexTurnLiveKitDetector` (supports `tier="ultra"|"large"|"small"`, `nano=True`, `revision=`, and auto-syncs `interrupt_thr` and `tick_ms`).
- **Companion iOS App:** [**DuplexTurn-iOS**](https://github.com/rittim/DuplexTurn-iOS) (native SwiftUI iOS 18+ full-duplex client with sample-accurate playback tagging + OpenAI-compatible 40 ms streaming voice server).

## License & Attribution

Released under **Apache-2.0** (`LICENSE`). See `THIRD_PARTY_NOTICES.md` for complete attributions and provenance notes (including Mistral `Voxtral-Mini-4B-Realtime-2602`, `isseninc/issen-eot` Apache-2.0, `ASLP-lab/Easy-Turn-Trainset` Apache-2.0, OpenAI Whisper MIT notices, Open Yap 1K DUA, and Smart Turn v3.1 Google Chirp 3 HD §17 notices).
*Developed using Basis Conversations 1500, published by Basis* (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`).
