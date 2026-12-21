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

# DuplexTurn v2.1: Full-Duplex Turn-Taking & Echo-Proof Barge-In (`Nano` / `Small` / `Large`)

**Website & Live Browser Demo:** [duplexturn.ai](https://duplexturn.ai) | **Weights (Hugging Face):** [neilonix88/DuplexTurn](https://huggingface.co/neilonix88/DuplexTurn) | **Code (GitHub):** [rittim/DuplexTurn](https://github.com/rittim/DuplexTurn) | **iOS App:** [rittim/DuplexTurn-iOS](https://github.com/rittim/DuplexTurn-iOS)

> **Release status:** `DuplexTurn v2.1` (`Large v2.1`, `Small v2.1`, `Nano v2.1`) is live on Hugging Face (`neilonix88/DuplexTurn`, weights revision `bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8`; existing `v1.0` paths remain untouched for older SDKs). Always pin `revision="bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8"` in production.

**DuplexTurn v2.1** is an Apache-2.0, 14-language, audio-native turn-taking and echo-proof barge-in model family with a **zero-interference 2-stage architecture** (`max |Δp_eou| == 0.0` across all three tiers):
- **`DuplexTurn-Nano v2.1` (`21.05 MB` EoU / `24.44 MB` Duplex INT8 ONNX, CPU & Browser WASM, zero PyTorch):** 40 ms (25 Hz) strictly causal KV-cached Hybrid 4-Causal + 2-Bidirectional Whisper-base encoder + Causal LeJEPA + 480 ms Action-Conditioned Echo-JEPA. Runs in **`1.30 / 1.57 ms` isolated (`1.43 / 1.73 ms` dual-graph) per 40 ms tick** on 4 CPU threads (`3.36 / 3.71 ms` isolated on 1 thread), scores **`19.89% / 7.70%` strictly causal** on 14-config `eot-bench v1.1` (vs `Smart Turn v3.2` `35.93% / 12.82%`), achieves **`6/400` (`8 s` crop) / `7/400` (raw full recordings) AEC echo false alarms** at default `0.75` (`396-397/400` DT caught) directly through `StreamingTurnDetector`, and fires **`0/250` (`0.0%`) false barge-ins on session-disjoint `otoSpeech` human backchannels** (vs `19/250` in v1.0) while raising interruption capture (`84/101` vs `66/101`).
- **`DuplexTurn-Small v2.1` (`1.60 GB`, `0.79B`) & `DuplexTurn-Large v2.1` (`4.12 GB`, `2.05B`, GPU):** Byte-identical Stage-1 `Qwen3-ASR` EoU weights to v1.0 (`Small 14.57% / 6.01%` ties `p99lab/turn-1` `14.73% / 6.01%` mean; `Large 13.78% / 5.43%` beats `turn-1` mean), upgraded with the 480 ms `EchoJEPADuplexAdapterLarge` (`7.10 / 9.36 ms` duplex-only at 6 s; `22.31 / 26.46 ms` if running both EoU + duplex passes on RTX 5090). Cuts session-disjoint `otoSpeech` streaming backchannel false barge-ins 3.1-3.2x vs v1.0 (`7/250` vs `22/250` Small; `13/250` vs `42/250` Large), while streaming interruption capture ties v1.0 for Small (`78 vs 78`) and trails slightly for Large (`81 vs 83`).

| Model | License | Runtime (`B=1 p50`, incl. mel) | `eot-bench v1.1` 14-Config (`c300 / c600`, ↓) | SDK `AEC` Streaming @ Default `0.75` (`8 s` crop / raw full rec) | Session-Disjoint `otoSpeech` Shards 35..39 @ `0.75` (BC FA / INT Caught, v2.1 vs v1.0) |
|---|---|---|---|---|---|
| **`DuplexTurn-Nano v2.1`** *(21.0-24.4 MB INT8)* | **Apache-2.0** | **CPU 4t: `1.30 / 1.57 ms` isolated (`1.43 / 1.73 ms` dual-graph) per 40 ms tick · Browser WASM** | **`19.89% / 7.70%`** *(strictly causal)* | **`6/400`** / **`7/400`** FA · `396` / `397` DT | **`0/250`** vs `19/250` / **`84/101`** vs `66/101` |
| **`DuplexTurn-Small v2.1`** *(0.79B, `1.60 GB`)* | **Apache-2.0** | RTX 5090 `7.10 ms` duplex / `15.23 ms` EoU / `22.31 ms` both | `14.57% / 6.01%` | **`9/400`** / `14/400` FA · `400` / `399` DT | **`7/250`** vs `22/250` / `78/101` vs `78/101` |
| **`DuplexTurn-Large v2.1`** *(2.05B, `4.12 GB`)* | **Apache-2.0** | RTX 5090 `9.36 ms` duplex / `17.27 ms` EoU / `26.46 ms` both | **`13.78% / 5.43%`** | `16/400` / `16/400` FA · **`400/400`** DT | **`13/250`** vs `42/250` / `81/101` vs `83/101` |
| `p99lab/turn-1` *(2.3B)* | Apache-2.0 | GPU | `14.73% / 6.01%` | EoU only | EoU only |
| `VoxTurn v1` *(~0.8B)* | CC-BY-NC-4.0 | GPU | `19.27% / 6.98%` | n/a | n/a |
| `Pipecat Smart Turn v3.2` *(8M, 8.3 MB INT8)* | BSD-2-Clause | CPU `6.70 ms` (4t, 8 s window; earlier harness) | `35.93% / 12.82%` | EoU only | EoU only |

*Honest caveats up front:* On `eot-bench v1.1`, `Nano v2.1` (`19.89% / 7.70%` strictly causal) ties `Nano v2.0` causal and `Nano v1.0` on 14-config and is resolved worse than `Nano v1.0` on 13L (`+0.82`), while using ~2x the per-second CPU budget of v2.0 (`40 ms` vs `80 ms` ticks). On HarperValleyBank (`1,740` independent moments from `145` call-disjoint calls), v2.1 VAP is `0.18-0.26` nats worse than v1.0 (`2.43-2.44` vs `2.18-2.25`); on session-disjoint `otoSpeech` (`37` sessions, `48/68` seen speakers, heuristic labels, v1 Stage-1 exposure unverified), Large/Small improve VAP while Nano's `0.025`-nat difference has no CI. On `AEC-Challenge` raw full recordings (`6.76-20.56 s`), echo FA at `0.65` are `13 / 15 / 20` of 400 (`7 / 14 / 16` at default `0.75`), and `Large v2.1` emits 5 `BACKCHANNEL` ticks on the site's pure-echo clip. On 80-room synthetic OOD reaction, v2.1 is slower (`1.36-1.44 s`, `51-61/80` @ `0.65`; `1.64-2.00 s`, `49-57/80` @ `0.75`) than v2.0 (`0.88-0.96 s`, `67-69/80`). On `TurnBench dev`, `Kuroko` wins both tasks and v2.1 GPU `INT` recall dropped to `49% / 64%` from v1's `83.6% / 78.1%`. `Smart Turn v3.2` is smaller (`8.3 MB`), covers 23 languages natively, and wins on its own 96%-synthetic test set (Nano v2.1 Stage 1 trained on Smart Turn v3.1 across all 23 languages); `VoxTurn v1` (CC-BY-NC) leads `en v1.0`; `Large` and `Small` failed the pre-registered OpenYap EN 12k hard gate; real AEC-in-the-loop hardware is untested. See `MODEL_CARD.md` for full tables.

---

## Try DuplexTurn-Nano in 30 Seconds

### 1. One-Line Pipecat Drop-In (Zero PyTorch)
`DuplexTurnNanoTurnAnalyzer` subclasses Pipecat's `BaseSmartTurn` (the same base class as `LocalSmartTurnAnalyzerV3`), with incremental KV-cached `step_stream` state during the first 6.0 s of a turn and clean sliding-window replay past 6.0 s (tested on `pipecat-ai 1.19.0`, zero PyTorch):

```bash
pip install "duplexturn[hub]" "pipecat-ai>=1.18.0"
```
```python
from duplexturn.plugins.pipecat_nano import DuplexTurnNanoTurnAnalyzer

# Swap out LocalSmartTurnAnalyzerV3() in one line (downloads Nano v2.1 INT8 ONNX from Hugging Face):
turn_analyzer = DuplexTurnNanoTurnAnalyzer(
    "neilonix88/DuplexTurn",
    revision="bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8",
    cpu_count=4,
)
```

### 2. Instant Browser Mic Demo (Zero Server, ONNX Runtime Web WASM)
`demo/browser.html` auto-detects `duplexturn_nano_v21_eou_int8.onnx` (`21.05 MB`, 40 ms `slot_ring`), v2.0 (80 ms `chunk_ring`), and v1.0 in `onnxruntime-web 1.21.0` WASM (JS causal mel matches Python NumPy to `3.3e-6` to `6.1e-6`; against Python ORT `1.32.0` across 402 playground ticks, WASM reaches `max |Δp| = 2.51e-2` with `0` flips on `um`, `done`, `echo`, `mmhm`, `cutin` and one single-tick `100 ms` boundary shift on `pause`):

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
pip install duplexturn            # pure CPU: numpy + onnxruntime>=1.31.1,<1.33 only
# pip install "duplexturn[hub]"   # optional: auto-download from Hugging Face ("neilonix88/DuplexTurn")
# pip install "duplexturn[gpu]"   # optional: PyTorch + transformers for Large / Small
```
```python
import numpy as np
from duplexturn import load_nano_onnx, StreamingTurnDetector, TwoStageTrigger

# Auto-download Nano v2.1 from Hugging Face (pinned revision), or pass a local ONNX directory / .onnx file:
model = load_nano_onnx(
    "neilonix88/DuplexTurn",
    revision="bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8",
    quantized=True,
    num_threads=4,
)

# O(1) KV-cached 40 ms streaming (~1.30 / 1.57 ms isolated, ~1.43 / 1.73 ms dual-graph at 4t):
trigger = TwoStageTrigger(interrupt_thr=0.75, bargein_confirm_ticks=3, bargein_warmup_ms=320.0, require_int_gt_bc=True)
detector = StreamingTurnDetector(model, trigger=trigger)
detector.reset_turn()
assert detector.tick().action == "WAIT"        # RMS energy gate at -60 dBFS

chunk_u = np.zeros(640, dtype=np.float32)      # 40 ms @ 16 kHz mono float32 (any chunk size works)
chunk_a = np.zeros(640, dtype=np.float32)      # optional speaker loopback for echo-proof barge-in
detector.push_audio(chunk_u, chunk_a)
pred = detector.tick()                         # WAIT, PREFILL, COMMIT, BARGE_IN, BACKCHANNEL
print("P(COMPLETE):", pred.p_complete, "P(TRUE_INTERRUPT):", pred.p_true_interrupt)
```

---

## GPU Quick Start & Integrations (`Large v2.1` / `Small v2.1`)

```python
import numpy as np
from duplexturn import load_model, StreamingTurnDetector, TwoStageTrigger

# Auto-download Large v2.1 or Small v2.1 from Hugging Face (or pass a local .safetensors path):
model = load_model(
    "neilonix88/DuplexTurn",
    tier="large",  # or tier="small"
    device="cuda",
    revision="bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8",
)

detector = StreamingTurnDetector(model, trigger=TwoStageTrigger())  # defaults: thr=0.75, 3 ticks, 320 ms warmup
detector.reset_turn(agent_context="Could you please confirm your full name and zip code?")
assert detector.tick().action == "WAIT"

# During agent_speaking=True, StreamingTurnDetector feeds unpadded growing windows min(t, 6 s)
# directly into model.predict_duplex() (~7.1 ms Small / ~9.4 ms Large on RTX 5090).
detector.push_audio(user_chunk=np.zeros(1280, dtype=np.float32))
pred = detector.tick()
print(pred.action, pred.p_complete, pred.p_true_interrupt, pred.p_shift_200ms)
```

- **Pipecat (`CPU Nano` or `GPU Large`/`Small`):** `DuplexTurnNanoTurnAnalyzer` (drop-in `BaseSmartTurn` subclass) and `DuplexTurnPipecatProcessor` (full-duplex `FrameProcessor` with `revision=`, native tick slicing, 320 ms warm-up gate, and 3-tick confirmation).
- **LiveKit Agents (all 3 tiers):** `DuplexTurnLiveKitDetector` (supports `revision=`, defaults to `interrupt_thr=0.75`, and auto-syncs `tick_ms` to the loaded model).
- **Live 2-Channel Echo-Proof Barge-In Notes:**
  1. **Clear audio buffers when the agent starts speaking:** `StreamingTurnDetector.set_agent_speaking(True)` resets rings, KV state, and the 320 ms warm-up timer automatically on `False -> True`. In multi-threaded servers, replace `NanoStreamState` atomically instead of calling `.reset()` in place while a worker tick is in flight.
  2. **Align `agent_wav` to actual playback without zero-filling:** Slice the delayed agent reference from a history buffer at least `0.5 s` longer than the model window (see `DuplexTurn-iOS/server/voice_assistant_server.py`), clamp negative lag estimates to `0 ms` for streaming hops, and do not reset KV state on lag jumps.
  3. **Use the SDK default trigger (`interrupt_thr=0.75, bargein_confirm_ticks=3, bargein_warmup_ms=320.0, require_int_gt_bc=True`):** eliminates start-of-stream echo backchannel bursts (`0/400` in the first 320 ms) and holds session-disjoint `otoSpeech` human backchannel false barge-ins to `0.0%` (`Nano`), `2.8%` (`Small`), and `5.2%` (`Large`).
- **Companion iOS App:** [**DuplexTurn-iOS**](https://github.com/rittim/DuplexTurn-iOS) (native SwiftUI iOS 18+ full-duplex client with sample-accurate playback tagging + OpenAI-compatible 40 ms streaming voice server).

## License & Attribution

Released under **Apache-2.0** (`LICENSE`). See `THIRD_PARTY_NOTICES.md` for complete attributions and provenance notes (including the full MIT permission notice for original OpenAI Whisper).
*Developed using Basis Conversations 1500, published by Basis* (`https://huggingface.co/datasets/basis-ai/basis-conversations-1500`, revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`).
