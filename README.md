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

# DuplexTurn: DuplexTurn-Nano (21 MB CPU ONNX) + Small & Large

**Website & Live Browser Demo:** [duplexturn.ai](https://duplexturn.ai) | **Weights (Hugging Face):** [neilonix88/DuplexTurn](https://huggingface.co/neilonix88/DuplexTurn) | **Code (GitHub):** [rittim/DuplexTurn](https://github.com/rittim/DuplexTurn) | **iOS App:** [rittim/DuplexTurn-iOS](https://github.com/rittim/DuplexTurn-iOS)

**DuplexTurn-Nano** is a **21 MB, Apache-2.0, 14-language audio turn-taking model** that runs in **~10 ms on CPU** (4 ORT threads, zero PyTorch) and **cuts Smart Turn v3.2's real-call cut-off rate nearly in half** (`19.45%` vs `35.93%` across 14 languages; `24.79%` vs `44.58%` across all 2,288 English rows). It also ships a **23.8 MB echo-proof barge-in + 256-class VAP** model (`398/400` doubletalk caught, `2/400` false alarms on held-out AEC-Challenge echo sessions), a **1-line Pipecat drop-in**, and a **zero-server in-browser WASM mic demo**.

| Model | License | Runtime | `eot-bench v1.1` 14-Lang (`c300 / c600`, ↓) | English All v1.1 (`2,288`, ↓) | Echo-Proof Barge-In (`AEC`, ↑ / ↓) |
|---|---|---|---|---|---|
| **`DuplexTurn-Nano`** *(22.9M, 21–24 MB INT8)* | **Apache-2.0** | **CPU `10.3 ms` (4t) · Browser WASM** | **`19.45% / 7.37%`** | **`24.79% / 10.66%`** | **`0.9991` AUC (`2/400` FPR, `398/400` DT)** |
| `Pipecat Smart Turn v3.2` *(8M, 8.3 MB INT8)* | BSD-2-Clause | CPU `6.7 ms` (4t) | `35.93% / 12.82%` | `44.58% / 21.50%` | EoU only |
| `VoxTurn v1` *(~0.8B, 35× bigger)* | CC-BY-NC-4.0 | GPU | `19.27% / 6.98%` | `21.13% / 11.72%` | n/a |
| **`DuplexTurn-Large`** *(1.7B, GPU flagship)* | **Apache-2.0** | RTX 5090 `14.2 ms` | **`13.78% / 5.43%`** | **`17.66% / 7.28%`** | **`0.9985` AUC (`0/400` FPR, `390/400` DT)** |

*Headline caveats up front:* Nano's tie with VoxTurn holds on the **14-config mean only** (per language at `c300`, Nano is worse than VoxTurn on `en v1.0` `+6.38` / `en_all_v11` `+3.66`, `zh` `+8.39`, `tr` `+4.96`, and `de` `+3.64`, and better on `hi` `−15.76`; it is also worse than GPU `turn-1` `+4.72` and Legacy `+3.91`). Smart Turn v3.2 runs ~1.5× faster on CPU (`6.70` vs `10.29 ms` at 4t), covers 23 languages, and wins on its own 96%-synthetic test set. The AEC echo test is same-corpus held-out (other devices / real AEC-in-the-loop untested).

---

## Try DuplexTurn-Nano in 30 Seconds

### 1. One-Line Pipecat Drop-In (Zero PyTorch)
`DuplexTurnNanoTurnAnalyzer` subclasses Pipecat's `BaseSmartTurn` (the same base class as `LocalSmartTurnAnalyzerV3`), live-tested against `pipecat-ai 1.18.0` with no PyTorch installed (`scripts/test_pipecat_nano_live.py`):

```bash
pip install "duplexturn[hub]" "pipecat-ai>=1.18.0"
```
```python
from duplexturn.plugins.pipecat_nano import DuplexTurnNanoTurnAnalyzer

# Swap out LocalSmartTurnAnalyzerV3() in one line (HF repo ID or local ONNX folder):
# Note: Pipecat checks once at VAD stop (~0.2 s silence) and waits up to stop_secs (3 s) on INCOMPLETE.
# Default threshold=0.35 (dev-calibrated on MINDS-14 + HarperValley-EN) matches Smart Turn's
# fast-answer rate with <half the mid-turn cut-offs; raise toward 0.50 for fewer cut-offs. 16 kHz+ recommended.
turn_analyzer = DuplexTurnNanoTurnAnalyzer("neilonix88/DuplexTurn", cpu_count=4)
```

### 2. Instant Browser Mic Demo (Zero Server, ONNX Runtime Web WASM)
Both `duplexturn_nano_eou_int8.onnx` and `duplexturn_nano_duplex_int8.onnx` run directly in the browser via `onnxruntime-web` WASM (JS mel matches NumPy to `< 1e-5`; on `onnxruntime-node` the engine matches Python ORT with `0` action flips across 402 test ticks, while the browser's WASM backend can differ slightly in raw INT8 probabilities; note that plain `python3 -m http.server` lacks COOP/COEP headers so WASM runs single-threaded at ~340 ms/update in Chromium; serve with COOP/COEP headers for multi-threaded WASM):

```bash
python3 -m http.server 8000
# Open http://127.0.0.1:8000/demo/browser.html and click "Load Model" -> "Start Microphone"
```

Or run the FastAPI WebSocket mic demo on CPU with zero PyTorch (`pip install "duplexturn[demo,hub]"`):
```bash
python demo/server.py --nano --port 8765
```

### 3. Pure-CPU Python API (5 Lines, Zero PyTorch)
```bash
pip install duplexturn            # pure CPU: numpy + onnxruntime only
# pip install "duplexturn[hub]"   # optional: auto-download from Hugging Face ("neilonix88/DuplexTurn")
# pip install "duplexturn[gpu]"   # optional: PyTorch + transformers for Large / Small
```
```python
import numpy as np
from duplexturn import load_nano_onnx, StreamingTurnDetector

# Accepts a Hugging Face repo ID ("neilonix88/DuplexTurn"), a local ONNX directory, or a single .onnx file
model = load_nano_onnx("neilonix88/DuplexTurn", quantized=True, num_threads=4)

user_6s = np.zeros(96000, dtype=np.float32)    # 16 kHz mono float32
agent_6s = np.zeros(96000, dtype=np.float32)   # optional speaker loopback for echo-proof barge-in
out = model.predict(user_6s, agent_6s)         # ~10.3 ms (1-ch) / ~12.8 ms (2-ch) on 4 ORT CPU threads
print("P(COMPLETE):", out["eou"][0], "P(TRUE_INTERRUPT):", out["bargein"][2])

# Or stream 80 ms chunks with the rule-based TwoStageTrigger (PREFILL -> COMMIT) on pure CPU:
detector = StreamingTurnDetector(model)
detector.reset_turn()
assert detector.tick().action == "WAIT"        # RMS energy gate at -60 dBFS
```

---

## The Full 3-Tier Family (`Nano` / `Small` / `Large`)

All three tiers share the same **zero-interference 2-stage architecture** (`max |Δp_eou| == 0.0` between Stage 1 and Stage 2): Stage-1 3-class Semantic EoU (`COMPLETE` / `INCOMPLETE_HOLD` / `FILLER_HESITATION`) across 14 languages (`ar, de, en, es, fr, hi, id, it, ja, ko, nl, pt, tr, zh`), plus a frozen-backbone Stage-2 `DuplexAdapter` for 2-channel Echo-Proof Barge-In / Backchannel and 256-class 0–2 s VAP, plus the rule-based `TwoStageTrigger`.

| Model | Size | Runtime (`p50`) | `eot-bench v1.1` 14-Config (`c300 / c600`) | Blind `AEC` Echo (`AUC` / Trigger `>=0.65` FPR & DT Rec) | Best For |
|---|---|---|---|---|---|
| **`DuplexTurn-Nano`** (`22.9M`) | **`21.0 MB`** EoU / **`23.8 MB`** Duplex INT8 ONNX | **CPU (4 ORT threads, zero PyTorch): `10.29 / 12.77 ms`** (`6.48 / 8.69 ms` on 8t) | **`19.45% / 7.37%`** *(shipped batch-1 INT8; **`−16.48` vs `Smart Turn v3.2`**; ties `VoxTurn` on 14-config mean only)* | **`0.9991`** *(batch-1 INT8)* / **`0.50%` (`2/400`)** & **`99.50%` (`398/400`)** | **CPU alternative to Smart Turn for 14 languages + echo-proof barge-in** |
| **`DuplexTurn-Small`** (`0.6B`) | `1.59 GB` | RTX 5090 `10.41 / 12.86 ms` (`22 / 11` est. 80 ms streams) | `14.57% / 6.01%` *(ties `turn-1` mean; trails `ko` `+3.40`, Legacy `zh`/`tr`)* | **`0.9979`** / `0.75%` (`3/400`) & `96.00%` | High-density GPU serving |
| **`DuplexTurn-Large`** (`1.7B`) | `4.11 GB` | RTX 5090 `14.16 / 17.82 ms` (`13 / 6` est. 80 ms streams) | **`13.78% / 5.43%`** *(beats `turn-1`, `VoxTurn`, `Smart Turn`)* | **`0.9985`** / **`0.00%` (`0/400`)** & `97.50%` | Highest multilingual accuracy on GPU |

## Full Verified Benchmarks

All blind runs were pre-registered in `research/eot-bench-runs.md` (`1d5d67c` for `Large`/`Small`, `ffd848f` for causal TurnBench, `8b68e82` for `Nano`) before scoring. All `eot-bench` and `smart-turn-v3.2-test` intervals use genuine 5-seed paired bootstrap (`seeds 0..4`, 2,000 resamples/seed), and all `Nano INT8` numbers are evaluated strictly at **batch 1, as shipped**. See `MODEL_CARD.md` for complete tables, caveats (including `Large`/`Small` failing the pre-registered OpenYap EN 12k hard gate), and per-language breakdowns.

| Benchmark | `DuplexTurn-Large` | `DuplexTurn-Small` | `DuplexTurn-Nano` *(INT8 CPU, b1)* | Reference Baselines |
|---|---|---|---|---|
| **`eot-bench v1.1`: 14-Config (`c300 / c600`)** *(↓)* | **`13.78% / 5.43%`** | `14.57% / 6.01%` | **`19.45% / 7.37%`** *(PT `19.74% / 7.39%`)* | `turn-1`: `14.73% / 6.01%` \| `VoxTurn v1` *(CC-BY-NC)*: `19.27% / 6.98%` \| `Smart Turn v3.2` *(8M BSD)*: `35.93% / 12.82%` |
| **`eot-bench v1.1`: `en_new_rows` (1,888)** *(↓)* | **`20.92% / 9.08%`** | `22.23% / 10.25%` | `28.29% / 12.59%` *(PT `27.74% / 11.77%`)* | `turn-1`: `22.71% / 10.87%` \| `VoxTurn v1`: `26.84% / 13.97%` \| `Smart Turn v3.2`: `50.52% / 24.85%` |
| **`AEC-Challenge blind_test_set` (800 clips / 200 sessions, same-corpus held-out)** | `0.9985` AUC (`0/400` @ `0.65`, `97.50%` DT rec) | `0.9979` AUC (`3/400` @ `0.65`, `96.00%` DT rec) | **`0.9991` AUC** (`2/400` @ `0.65`, **`99.50%`** DT rec) | `1.7B synth-echo ablation`: `0.9841` (`5.75%` FPR@0.5; `52.00%` DT rec @ `0.65`) \| `Kuroko` *(not echo-trained)*: `0.8540` *(other devices / AEC-in-loop untested)* |
| **`smart-turn-v3.2-test`: 458 Real-Human (`eng`+`spa`)** | `0.9707` (`87.3%`) | `0.9682` (`87.1%`) | `0.9286` (`81.7%`) | `turn-1`: `0.8457` (`72.1%`) \| `Smart Turn v3.2`: `0.9906` (`95.4%`) \| `VoxTurn v1`: **`0.9912`** (`95.4%`) |
| **`smart-turn-v3.2-test`: 14L / 9 Unseen (96% Chirp 3 synth)** | `0.9665` / `0.9197` | `0.9610` / `0.9063` | `0.9371` / `0.8719` | `turn-1`: `0.8929` / `0.8192` \| `Smart Turn v3.2`: `0.9849` / **`0.9674`** \| `VoxTurn v1`: **`0.9855`** / `0.9538` |
| **`TurnBench dev`: Causal 100 ms (`hv-en` `INT` / `EOT`)** | `INT`: `83.6%` (`6.11%` FP, `267 ms`) \| `EOT`: `20.2%` (`1.32%` FP) | `INT`: `78.1%` (`4.77%` FP, `311 ms`) \| `EOT`: `14.5%` (`0.56%` FP) | *(PyTorch)* `INT`: `52.7%` (`0.67%` FP, `500 ms`) \| `EOT`: `12.7%` (`0.47%` FP) | `Kuroko` *(wins TurnBench; dev settings in-sample)*: `INT` `100%` (`7.29%` FP, `545 ms`) \| `EOT` `98.7%` (`7.90%` FP, `630 ms`) *(not comparable at unequal recall)* |
| **256-Class VAP Dev CE (2,000 overlap moments only) / Shift AUC** | `3.357` / `0.903` | `3.358` / `0.896` | `3.217` / `0.992` *(dev-only; raw 10 ms dual mel, no energy baseline)* | Unigram prior `4.35–4.44` / Persistence mix `4.68–4.75` |

*(Notes: `LiveKit turn-detector-v1` is a cloud audio model, possibly on an older dataset revision; `p99lab/turn-1` is a two-backbone 1.7B + 0.6B-LoRA stack declaring `language: en`; `VoxTurn v1` is CC-BY-NC-4.0, run audio-only here without agent text context (reproducing its published `19.9%` 14L mean), and leads on `en v1.0 general` `8.51%` vs `10.64%` and `smart-turn-v3.2-test`; `Smart Turn v3.2` is an 8M Whisper-tiny BSD-2-Clause CPU-class model that beats DuplexTurn on its own `smart-turn-v3.2-test` set and runs ~1.5× faster on CPU (6.70 vs 10.29 ms at 4t), while trailing `Nano` by `16.5` pts and `Large` by `22.1` pts on real-speech `eot-bench v1.1`.)*

## GPU Quick Start & Integrations (`Large` / `Small`)

```python
import numpy as np
from duplexturn import load_model, StreamingTurnDetector

model = load_model("weights/duplexturn-large/model.safetensors", device="cuda", compile_lm=True)
detector = StreamingTurnDetector(model)
detector.reset_turn(agent_context="Could you please confirm your full name and zip code?")
assert detector.tick().action == "WAIT"

detector.push_audio(user_chunk=np.zeros(1280, dtype=np.float32))
pred = detector.tick()
print(pred.action, pred.p_complete, pred.p_true_interrupt, pred.p_shift_200ms)
```

- **Pipecat (`pipecat-ai 1.18.0`, CPU `Nano`):** `duplexturn.plugins.pipecat_nano.DuplexTurnNanoTurnAnalyzer` (single-file bot example in `examples/pipecat_bot.py`, live test in `scripts/test_pipecat_nano_live.py`, zero PyTorch; subclasses `BaseSmartTurn` as a drop-in for `LocalSmartTurnAnalyzerV3`, plus `predict_bargein(...)` for 2-channel echo-proof barge-in). See `CHANGELOG.md` for release history.
- **Pipecat Full Duplex Processor (`pipecat-ai 1.18.0`, all 3 tiers: CPU `Nano` or GPU `Large`/`Small`):** `duplexturn.plugins.pipecat_plugin.DuplexTurnPipecatProcessor` (`scripts/test_pipecat_live.py`, `scripts/test_pipecat_nano_live.py`): frame-flow tested with a stub model, real-weights CPU `Nano` (zero PyTorch), and a 2-tick GPU `Large` smoke test; pass `nano=True` (or `model=load_nano_onnx(...)`) when using a Hugging Face repo ID for Nano. Pushes Pipecat interruption frames on `BARGE_IN`; note that continuous 80 ms streaming raises more echo false alarms per clip than the single-window AEC benchmark (an independent audit measured 7/150 echo-only false alarms with 150/150 doubletalk caught, dropping to 3/150 with two consecutive ticks >= 0.65). Pass `bargein_confirm_ticks=2` or `3` and `require_int_gt_bc=True` to `TwoStageTrigger` / `DuplexTurnPipecatProcessor` for stricter streaming echo and backchannel rejection. Agent TTS audio is buffered FIFO without real-time playback pacing (documented in `pipecat_plugin.py`).
- **Live 2-Channel Echo-Proof Barge-In Notes:**
  1. **Clear rolling audio buffers when the agent starts speaking:** `StreamingTurnDetector.set_agent_speaking(True)` clears `user_ring` and `agent_ring` automatically on `False -> True` transitions. If you call `model.predict(user_wav, agent_wav)` directly, do not leave the user's finished prior turn in `user_wav` while `agent_wav` is silent for that span; the duplex head will treat that unmatched user audio as an active interruption.
  2. **Align `agent_wav` to actual playback (`−20 ms` to `+80 ms`):** `DuplexTurn-Nano`'s 2-channel head handles heavy speakerphone EQ and clipping when aligned, but echo rejection degrades if `agent_wav` leads or lags the acoustic echo by `> 100 ms` (e.g., unpaced TTS buffers or uncompensated speaker latency). Use playback timestamps or a lightweight envelope cross-correlation delay estimate to keep channels aligned.
  3. **Multi-tick confirmation in streaming:** use `TwoStageTrigger(interrupt_thr=0.75, bargein_confirm_ticks=3, require_int_gt_bc=True)` in continuous 80 ms streaming to absorb single-tick echo spikes and ignore short backchannels (`"mm-hm"`, `"yeah"`).
- **LiveKit Agents (`livekit-agents 1.8.10`, all 3 tiers: CPU `Nano` or GPU `Large`/`Small`):** `duplexturn.plugins.livekit_plugin.DuplexTurnLiveKitDetector` (pass `nano=True` or `model=load_nano_onnx(...)` for HF repo IDs) (`scripts/test_livekit_live.py`, unit-tested with real `DuplexTurn-Large` weights + `ChatContext`, no live room). Because LiveKit's built-in `_TurnDetector` passes only text `chat_ctx`, audio-native DuplexTurn requires tapping the room's 16 kHz user audio stream and calling `step(user_chunk_16k, ..., chat_ctx=ctx)`.
- **Demos & Companion iOS App:** `demo/browser.html` (zero-server WASM for `Nano`), `python demo/server.py --nano --port 8765` (CPU FastAPI), `python demo/server.py --model weights/duplexturn-large/model.safetensors --port 8765` (GPU FastAPI), and the companion [**DuplexTurn-iOS**](https://github.com/rittim/DuplexTurn-iOS) app (native SwiftUI iOS 18+ full-duplex client with sample-accurate playback tagging + generic OpenAI-compatible voice server).

## License & Attribution

Released under **Apache-2.0** (`LICENSE`). See `THIRD_PARTY_NOTICES.md` for complete attributions and provenance notes (including the full MIT permission notice for original OpenAI Whisper).
*Developed using Basis Conversations 1500, published by Basis* (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`).
