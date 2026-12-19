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

# DuplexTurn v2.0: DuplexTurn-Nano (21 MB, 1.33 ms CPU ONNX) + Small & Large

**Website & Live Browser Demo:** [duplexturn.ai](https://duplexturn.ai) | **Weights (Hugging Face):** [neilonix88/DuplexTurn](https://huggingface.co/neilonix88/DuplexTurn) | **Code (GitHub):** [rittim/DuplexTurn](https://github.com/rittim/DuplexTurn) | **iOS App:** [rittim/DuplexTurn-iOS](https://github.com/rittim/DuplexTurn-iOS)

> **Hugging Face weights notice:** `neilonix88/DuplexTurn` currently serves Nano v1.0 weights while Nano v2.0 Stage-2 (backchannel + VAP) is being updated for upload; `duplexturn>=2.0.0` auto-detects and runs both v1.0 and v2.0 ONNX graphs. The v2.0 INT8 ONNX graphs are live at [duplexturn.ai/models/](https://duplexturn.ai/models/duplexturn_nano_eou_int8.onnx).

**DuplexTurn-Nano v2.0** is a **21.1 MB, Apache-2.0, 14-language audio turn-taking model** powered by a **KV-cached Hybrid 4-Causal + 2-Bidirectional Whisper architecture**, **Causal LeJEPA**, and **480 ms Action-Conditioned Echo-JEPA**. It runs in **1.33 ms per 80 ms streaming tick on CPU** (4 ORT threads, `3.44 ms` on 1 thread, zero PyTorch: **7.6x faster per tick than Nano v1.0**), stays statistically tied with Nano v1.0 on `eot-bench v1.1` (**`20.23% / 7.60%` strictly causal**; `19.33% / 7.38%` containing-tick vs `Smart Turn v3.2` `35.93% / 12.82%`), and ships a **24.5 MB echo-proof barge-in + 256-class VAP** model (same-harness 80 ms streaming vs v1.0: synthetic OOD echo `0.9694` vs `0.8729` AUC, real-echo reaction `960 ms` vs `2,120 ms` at 3-tick + `INT > BC`), a **1-line Pipecat drop-in**, and a **zero-server in-browser WASM mic demo**.

| Model | License | Runtime | `eot-bench v1.1` 14-Lang (`c300 / c600`, ↓) | English All v1.1 (`2,288`, ↓) | Echo-Proof Barge-In (`AEC` streaming 3-tick / Synth OOD) |
|---|---|---|---|---|---|
| **`DuplexTurn-Nano v2.0`** *(21.1–24.5 MB INT8)* | **Apache-2.0** | **CPU `1.33 ms` EoU / `1.64 ms` Duplex (4t tick) · Browser WASM** | **`20.23% / 7.60%`** *(strictly causal; `19.33% / 7.38%` containing-tick)* | `23.96% / 10.52%` *(containing-tick)* | `0.9960` p90 agg (`15/400` 3-tick FPR, `399/400` DT) · **`0.9694` synth OOD** |
| `Pipecat Smart Turn v3.2` *(8M, 8.3 MB INT8)* | BSD-2-Clause | CPU `6.70 ms` (4t, 8 s full window; earlier harness) | `35.93% / 12.82%` | `44.58% / 21.50%` | EoU only |
| `VoxTurn v1` *(~0.8B)* | CC-BY-NC-4.0 | GPU | `19.27% / 6.98%` | `21.13% / 11.72%` | n/a |
| **`DuplexTurn-Large`** *(1.7B, GPU flagship)* | **Apache-2.0** | RTX 5090 `14.2 ms` | **`13.78% / 5.43%`** | **`17.66% / 7.28%`** | **`0.9985` AUC (`0/400` single-win / `16/400` 3-tick streaming)** |

*Headline caveats up front:* On `eot-bench v1.1`, Nano v2.0 is statistically tied with Nano v1.0 (`20.23% / 7.60%` strictly causal; `19.33% / 7.38%` under containing-tick alignment where 3 of 4 samples see `20–60 ms` of future audio) and trails `VoxTurn v1` on 7 of 13 non-English languages plus `en v1.0` (and trails GPU `turn-1` `14.73%`). Three Push 7 candidates were scored on `eot-bench` before choosing Hybrid 4C+2B. On same-corpus blind AEC streaming, Nano v2.0 has more echo false alarms than v1.0 (`15 vs 8 / 400` at 3-tick + `INT>BC`), and its VAP (`2.51 vs 2.16` nats on HV-dev) and real human backchannel labeling (`0.5% vs 86%`) regressed because real human overlaps were disabled during v2.0 Stage-2 training. Smart Turn v3.2 is smaller on disk (`8.3 MB` vs `21.1 MB`), covers 23 languages natively, and wins on its own 96%-synthetic test set (Nano v2.0 Stage 1 trained on Smart Turn v3.1 across all 23 languages, so the 9 non-core languages are not unseen for Nano v2.0). The main AEC echo test is same-corpus held-out (real AEC-in-the-loop devices are untested).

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
Both `duplexturn_nano_eou_int8.onnx` and `duplexturn_nano_duplex_int8.onnx` run directly in the browser via `onnxruntime-web` WASM using KV-cached 80 ms streaming ticks (JS causal mel matches NumPy to `< 1e-5`; across 402 test ticks on `onnxruntime-node` vs Python ORT 1.21.0, `max |Δp| = 1.69e-2` with 0 flips on 5 of 6 clips and one 100 ms boundary shift on `um` at `0.8827` vs `0.8798`; serve with COOP/COEP headers for multi-threaded WASM):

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

# Recommended: O(1) KV-cached streaming via StreamingTurnDetector (~1.35 ms EoU / ~1.66 ms Duplex per 80 ms tick):
detector = StreamingTurnDetector(model)
detector.reset_turn()
assert detector.tick().action == "WAIT"        # RMS energy gate at -60 dBFS

chunk_u = np.zeros(1280, dtype=np.float32)     # 80 ms @ 16 kHz mono float32
chunk_a = np.zeros(1280, dtype=np.float32)     # optional speaker loopback for echo-proof barge-in
detector.push_audio(chunk_u, chunk_a)
pred = detector.tick()                         # WAIT, PREFILL, COMMIT, BARGE_IN, BACKCHANNEL
print("P(COMPLETE):", pred.p_complete, "P(TRUE_INTERRUPT):", pred.p_true_interrupt)
```

---

## The Full 3-Tier Family (`Nano` / `Small` / `Large`)

All three tiers share the same **zero-interference 2-stage architecture** (`max |Δp_eou| == 0.0` between Stage 1 and Stage 2): Stage-1 3-class Semantic EoU (`COMPLETE` / `INCOMPLETE_HOLD` / `FILLER_HESITATION`) across 14 languages (`ar, de, en, es, fr, hi, id, it, ja, ko, nl, pt, tr, zh`), plus a frozen-backbone Stage-2 `DuplexAdapter` for 2-channel Echo-Proof Barge-In / Backchannel and 256-class 0–2 s VAP, plus the rule-based `TwoStageTrigger`.

| Model | Size | Runtime (`p50`) | `eot-bench v1.1` 14-Config (`c300 / c600`) | Blind `AEC` Echo (`AUC` / Trigger `>=0.65` FPR & DT Rec) | Best For |
|---|---|---|---|---|---|
| **`DuplexTurn-Nano v2.0`** *(KV-cached Hybrid)* | **`21.1 MB`** EoU / **`24.5 MB`** Duplex INT8 ONNX | **CPU (4 ORT threads, zero PyTorch): `1.33 / 1.64 ms` per 80 ms tick** (`3.44 / 3.84 ms` on 1t) | **`20.23% / 7.60%`** strictly causal (`19.33% / 7.38%` containing-tick; tied with v1 Nano) | `0.9960` p90 agg / `15/400` 3-tick streaming (`399/400` DT); **`0.9694` synth OOD** (`960 ms` reaction) | **Fastest CPU/edge/browser streaming model for 14 languages** |
| **`DuplexTurn-Small`** (`0.6B`) | `1.59 GB` | RTX 5090 `10.41 / 12.86 ms` (`22 / 11` est. 80 ms streams) | `14.57% / 6.01%` *(ties `turn-1` mean; trails `ko` `+3.40`, Legacy `zh`/`tr`)* | **`0.9979`** / `0.75%` (`3/400` single-win; `19/400` 3-tick streaming) & `96.00%` | High-density GPU serving |
| **`DuplexTurn-Large`** (`1.7B`) | `4.11 GB` | RTX 5090 `14.16 / 17.82 ms` (`13 / 6` est. 80 ms streams) | **`13.78% / 5.43%`** *(beats `turn-1`, `VoxTurn`, `Smart Turn`)* | **`0.9985`** / **`0.00%` (`0/400` single-win; `16/400` 3-tick streaming)** & `97.50%` | Highest multilingual accuracy on GPU |

## Full Verified Benchmarks

`Large` and `Small` blind runs were pre-registered in `research/eot-bench-runs.md` (`1d5d67c` for `Large`/`Small`, `ffd848f` for causal TurnBench) before scoring. For `Nano v2.0`, three Push 7 candidates were scored on `eot-bench v1.1` before shipping Hybrid 4C+2B (`PREREGISTRATION_HYBRID.json` is an export-time hash lock, not a formal pre-registration). See `MODEL_CARD.md` for complete tables, caveats (including `Large`/`Small` failing the pre-registered OpenYap EN 12k hard gate and Nano v2.0's Stage-2 VAP/backchannel/real-echo regressions), and per-language breakdowns.

| Benchmark | `DuplexTurn-Large` | `DuplexTurn-Small` | `DuplexTurn-Nano v2.0` *(INT8 CPU)* | Reference Baselines |
|---|---|---|---|---|
| **`eot-bench v1.1`: 14-Config (`c300 / c600`)** *(↓)* | **`13.78% / 5.43%`** | `14.57% / 6.01%` | **`20.23% / 7.60%`** strictly causal (`19.33% / 7.38%` containing-tick) | `turn-1`: `14.73% / 6.01%` \| `VoxTurn v1` *(CC-BY-NC)*: `19.27% / 6.98%` \| `Smart Turn v3.2` *(8M BSD)*: `35.93% / 12.82%` |
| **`eot-bench v1.1`: `en_new_rows` (1,888)** *(↓)* | **`20.92% / 9.08%`** | `22.23% / 10.25%` | `28.42% / 11.91%` strictly causal (`27.19% / 11.56%` containing-tick) | `turn-1`: `22.71% / 10.87%` \| `VoxTurn v1`: `26.84% / 13.97%` \| `Smart Turn v3.2`: `50.52% / 24.85%` |
| **`AEC-Challenge blind_test_set` (800 clips / 200 sessions, same-corpus held-out)** | `0.9985` AUC (`0/400` single-win / `16/400` 3-tick streaming) | `0.9979` AUC (`3/400` single-win / `19/400` 3-tick streaming) | `0.9960` p90 agg (`15/400` 3-tick streaming, `399/400` DT; **`0.9694` synth OOD**, **`960 ms`** reaction) | `Nano v1.0`: `8/400` 3-tick streaming (`0.8729` OOD, `2,120 ms` reaction) \| `Kuroko` *(not echo-trained)*: `0.8540` *(real AEC-in-loop untested)* |
| **`smart-turn-v3.2-test`: 458 Real-Human (`eng`+`spa`)** | `0.9707` (`87.3%`) | `0.9682` (`87.1%`) | `0.9183` (`79.3%`) *(PT `0.9220`)* | `turn-1`: `0.8457` (`72.1%`) \| `Smart Turn v3.2`: `0.9906` (`95.4%`) \| `VoxTurn v1`: **`0.9912`** (`95.4%`) |
| **`smart-turn-v3.2-test`: 14 Core / 9 Additional Langs (96% Chirp 3 synth)** | `0.9665` / `0.9197` | `0.9610` / `0.9063` | `0.9477` / `0.8822` *(all 23 langs seen in Smart Turn v3.1 for Nano v2.0)* | `turn-1`: `0.8929` / `0.8192` \| `Smart Turn v3.2`: `0.9849` / **`0.9674`** \| `VoxTurn v1`: **`0.9855`** / `0.9538` |
| **`TurnBench dev`: Causal 100 ms (`hv-en` `INT` / `EOT`)** | `INT`: `83.6%` (`6.11%` FP, `267 ms`) \| `EOT`: `20.2%` (`1.32%` FP) | `INT`: `78.1%` (`4.77%` FP, `311 ms`) \| `EOT`: `14.5%` (`0.56%` FP) | *(Nano v2.0 not yet evaluated on TurnBench; Nano v1.0 was `52.7%` INT / `12.7%` EOT)* | `Kuroko` *(wins TurnBench; dev settings in-sample)*: `INT` `100%` (`7.29%` FP, `545 ms`) \| `EOT` `98.7%` (`7.90%` FP, `630 ms`) *(not comparable at unequal recall)* |
| **256-Class VAP (145 HV-dev calls, 1,740 moments)** | `2.163` nats (`shift AUC 0.993`) | `2.197` nats (`0.987`) | `2.509` nats (`0.980`; regressed vs v1.0 `2.165`) | Unigram `2.974` / Persistence mix `2.907` |

*(Notes: `LiveKit turn-detector-v1` is a cloud audio model, possibly on an older dataset revision; `p99lab/turn-1` is a two-backbone 1.7B + 0.6B-LoRA stack declaring `language: en`; `VoxTurn v1` is CC-BY-NC-4.0, run audio-only here without agent text context, and leads on `en v1.0 general` `8.51%` vs `10.64%` and `smart-turn-v3.2-test`; `Smart Turn v3.2` is an 8M Whisper-tiny BSD-2-Clause CPU-class model that beats DuplexTurn on its own `smart-turn-v3.2-test` set, while `DuplexTurn-Nano v2.0` runs in `1.33 ms` per 80 ms streaming tick and cuts Smart Turn's real-speech `eot-bench v1.1` cut-off rate by `15.7–16.6` pts.)*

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
