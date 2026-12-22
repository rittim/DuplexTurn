---
license: apache-2.0
language: [ar, de, en, es, fr, hi, id, it, ja, ko, nl, pt, tr, zh]
pipeline_tag: audio-classification
tags:
- turn-taking
- turn-detection
- end-of-turn
- barge-in
- voice-activity-projection
- acoustic-echo-cancellation
- jepa
- world-model
- voice-agents
- full-duplex
- pipecat
- livekit
- multilingual
- voxtral
- qwen3-asr
- whisper
- onnx
---

<p align="center">
  <a href="https://duplexturn.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/banner-dark.webp">
      <img src="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/banner-light.webp" width="820" alt="Two treehouses in one oak, a blue one and an orange one, joined by a string of tin cans. The blue character says: a table for, um. The orange one says: take your time.">
    </picture>
  </a>
</p>

<h1 align="center">The strongest open turn-taking family we've tested</h1>

<p align="center">
  DuplexTurn can tell a pause from the end of a sentence,<br>so your voice agent waits its turn.
</p>

<p align="center">
  <a href="https://duplexturn.ai"><b>Try it in your browser</b></a> &nbsp;·&nbsp;
  <a href="#get-started">Get started</a> &nbsp;·&nbsp;
  <a href="#pick-a-model">Pick a model</a> &nbsp;·&nbsp;
  <a href="#how-it-ignores-the-echo">How it works</a> &nbsp;·&nbsp;
  <a href="#how-it-compares">Benchmarks</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/duplexturn/"><img src="https://img.shields.io/pypi/v/duplexturn?label=pypi&labelColor=172246&color=3360FF" alt="PyPI version"></a>
  <a href="https://huggingface.co/neilonix88/DuplexTurn"><img src="https://img.shields.io/badge/weights-hugging%20face-F58142?labelColor=172246" alt="Weights on Hugging Face"></a>
  <a href="https://github.com/rittim/DuplexTurn/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-apache--2.0-2FA36B?labelColor=172246" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/languages-14-EC6A9C?labelColor=172246" alt="14 languages">
</p>

You know the feeling. You stop to think, and the voice agent jumps in. You say "mm-hm", and it goes quiet. You try to interrupt, and it talks over you. On speakerphone, it even interrupts itself.

DuplexTurn is a family of four open models built to fix that. It listens to **the person** and **the agent** at the same time, and tells your agent when to talk, when to wait and when to stop. It works on sound, not transcripts, and plugs into Pipecat, LiveKit or your own code.

| When this happens | DuplexTurn says | So your agent |
|---|---|---|
| They pause to think | `WAIT` | stays quiet |
| They sound like they're wrapping up | `PREFILL` | starts drafting a reply |
| They carry on after all | `CANCEL_PREFILL` | drops the draft |
| They're done | `COMMIT` | replies |
| They say "mm-hm" while the agent talks | `BACKCHANNEL` | keeps talking |
| They really cut in | `BARGE_IN` | stops |

## Get started

**Just curious?** [duplexturn.ai](https://duplexturn.ai) runs the smallest model right in your browser. Say something, pause halfway, and watch it wait. Your voice never leaves your device.

**Using Pipecat?** It's a one-line swap. This runs on a CPU, with no PyTorch.

```bash
pip install "duplexturn[hub]" "pipecat-ai>=1.18.0"
```
```python
from duplexturn.plugins.pipecat_nano import DuplexTurnNanoTurnAnalyzer

# use this in place of LocalSmartTurnAnalyzerV3()
turn_analyzer = DuplexTurnNanoTurnAnalyzer(
    "neilonix88/DuplexTurn",
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
    cpu_count=4,
)
```

**Writing your own loop?** Feed it 40 ms of sound at a time and act on what it says.

```bash
pip install "duplexturn[hub]"
```
```python
from duplexturn import load_nano_onnx, StreamingTurnDetector

model = load_nano_onnx(
    "neilonix88/DuplexTurn",
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
    num_threads=4,
)
detector = StreamingTurnDetector(model)

# every 40 ms: 16 kHz mono float32 from the mic, and what the agent just played
detector.push_audio(user_chunk, agent_chunk)
prediction = detector.tick()
print(prediction.action)  # WAIT, PREFILL, COMMIT, BARGE_IN, ...

# tell it whenever your agent starts or stops talking, so it knows to listen for interruptions
detector.set_agent_speaking(True)
detector.set_agent_speaking(False)
```

**Working with Claude, Cursor or Codex?** Paste this in and let it do the wiring:

```text
Read https://duplexturn.ai/docs/AGENTS.md, then add DuplexTurn
turn detection and barge-in to my voice agent.
```

<details>
<summary><b>LiveKit</b></summary>

```python
from duplexturn.plugins.livekit_plugin import DuplexTurnLiveKitDetector

detector = DuplexTurnLiveKitDetector(
    "neilonix88/DuplexTurn",
    nano=True,  # or tier="small", "large" or "ultra" on a GPU
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
)

# for each 16 kHz chunk of the room's user audio
prediction = detector.step(
    user_chunk_16k, agent_chunk_16k,
    agent_speaking=agent_is_talking, chat_ctx=chat_ctx,
)
if prediction.action == "BARGE_IN":
    ...  # stop speaking
```
</details>

<details>
<summary><b>Small and Large, on a GPU</b></summary>

```bash
pip install "duplexturn[gpu]"
```
```python
from duplexturn import load_model, StreamingTurnDetector

model = load_model(
    "neilonix88/DuplexTurn",
    tier="large",  # or "small"
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
    device="cuda",
)
detector = StreamingTurnDetector(model)

# tell it what the agent said last
detector.reset_turn(agent_context="Could you please confirm your full name and zip code?")
detector.push_audio(user_chunk)  # 640 samples, 40 ms
prediction = detector.tick()
print(prediction.action, prediction.p_complete, prediction.p_true_interrupt)
```

For Pipecat, `DuplexTurnPipecatProcessor` runs Small, Large or Ultra as a full-duplex `FrameProcessor`.
</details>

<details>
<summary><b>Ultra, on a GPU with 10 GB or more</b></summary>

```bash
pip install "duplexturn[ultra]"
```
```python
from duplexturn import load_ultra_model, StreamingTurnDetector

# a 745 MB adapter that loads on top of mistralai/Voxtral-Mini-4B-Realtime-2602
ultra = load_ultra_model(
    "neilonix88/DuplexTurn",
    revision="6a27d9c27e9a06edd3d9828b8773257bd5d91732",
    device="cuda:0",
)

# live, 80 ms (1,280 samples) at a time
detector = StreamingTurnDetector(ultra)
detector.reset_turn(agent_context="Could you please confirm your full name and zip code?")
detector.push_audio(user_chunk, agent_chunk)
prediction = detector.tick()  # use set_agent_speaking here too

# or a whole two-sided recording at once
result = ultra.predict_stereo(user_wav_16k, agent_wav_16k, sr=16000)
print(result["eot_prob"].shape, result["int_prob"].shape, result["bargein_prob"].shape)
```
</details>

<details>
<summary><b>In the browser, on your own machine</b></summary>

`demo/browser.html` runs Nano in WebAssembly with `onnxruntime-web`. There's no server to set up beyond this one:

```bash
python3 -m http.server 8000
```

Open `http://127.0.0.1:8000/demo/browser.html`, then click "Load Model" and "Start Microphone".
</details>

## Pick a model

Start with **Nano**. It runs on a CPU or in a browser. Got a GPU to spare? **Ultra** waits the least, and caught every interruption in our speakerphone test.

<table>
  <tr>
    <th></th>
    <th align="center"><img src="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/model-nano.png" width="96" alt=""><br>Nano</th>
    <th align="center"><img src="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/model-small.png" width="96" alt=""><br>Small</th>
    <th align="center"><img src="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/model-large.png" width="96" alt=""><br>Large</th>
    <th align="center"><img src="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/model-ultra.png" width="96" alt=""><br>Ultra</th>
  </tr>
  <tr><td>runs on</td><td align="center">CPU or browser</td><td align="center">GPU</td><td align="center">GPU</td><td align="center">10 GB+ GPU</td></tr>
  <tr><td>size</td><td align="center"><b>21.0 MB</b></td><td align="center">1.78 GB</td><td align="center">4.29 GB</td><td align="center">745 MB adapter</td></tr>
  <tr><td>time per check</td><td align="center"><b>1.30 ms</b></td><td align="center">14.58 ms</td><td align="center">16.15 ms</td><td align="center">22.46 ms</td></tr>
  <tr><td>wait before replying</td><td align="center">760 ms</td><td align="center">643.0 ms</td><td align="center">635.4 ms</td><td align="center"><b>597.4 ms</b></td></tr>
  <tr><td>cuts people off</td><td align="center">19.89%</td><td align="center">14.47%</td><td align="center"><b>13.69%</b></td><td align="center">14.06%</td></tr>
  <tr><td>interruptions caught</td><td align="center">397/400</td><td align="center">396/400</td><td align="center">396/400</td><td align="center"><b>400/400</b></td></tr>
  <tr><td>fooled by echo</td><td align="center"><b>7/400</b></td><td align="center">9/400</td><td align="center">9/400</td><td align="center">8/400</td></tr>
</table>

<sub>A check covers 6 seconds of sound on an RTX 5090, except Nano, which checks every 40 ms on 4 CPU threads. The wait is how long it takes to reply when it may cut off no more than 5% of pauses, across 14 languages. Nano is 24.4 MB with interruptions included. Interruptions and echo are from 800 real speakerphone recordings.</sub>

**Languages:** Arabic, Chinese, Dutch, English, French, German, Hindi, Indonesian, Italian, Japanese, Korean, Portuguese, Spanish and Turkish.

## What's in this repo

| Model | File | Size |
|---|---|---|
| Nano, turn ends | `weights/duplexturn-nano/onnx/duplexturn_nano_v21_eou_int8.onnx` | 21.0 MB |
| Nano, turn ends and interruptions | `weights/duplexturn-nano/onnx/duplexturn_nano_v21_duplex_int8.onnx` | 24.4 MB |
| Small | `weights/duplexturn-small-v2/model.safetensors` | 1.78 GB |
| Large | `weights/duplexturn-large-v2/model.safetensors` | 4.29 GB |
| Ultra | `weights/duplexturn-ultra-v2/adapter.safetensors` | 745 MB |

The code above downloads the right one for you. The other folders in `weights/` hold earlier versions. Checksums are in the [model card](https://duplexturn.ai/model-card/).

## How it ignores the echo

When an agent talks through a speaker, its own voice comes straight back into the mic. To a simple detector, that sounds like someone interrupting.

DuplexTurn learns to **expect** it. It hears what the agent is playing, predicts what the echo will do to the mic, and looks for whatever doesn't fit. That's the person.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/echo-jepa-dark.webp">
    <img src="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/echo-jepa-light.webp" width="820" alt="Three sound waves drawn as a sum. What I hear, minus the echo I expect, leaves what doesn't fit: you, cutting in.">
  </picture>
</p>

<sub>A simplified picture, drawn from one of our test clips. The model does this with its own internal features, not with the raw sound.</sub>

This is a **JEPA** (joint-embedding predictive architecture), an idea from Yann LeCun: learn to predict what something means, not every detail of it. People have built JEPAs for images, video and robots. Ours is called **Echo-JEPA**. It's *action-conditioned*, which means it's told what the agent is doing (the audio it's playing) and predicts what happens next (the echo).

**As far as we know, these are the first open turn-taking models to use a JEPA**, and the first to use one to tell a person from a speaker's echo. We looked for earlier work in December 2026 and didn't find any. If you know of some, please [open an issue](https://github.com/rittim/DuplexTurn/issues) and we'll put it right.

<details>
<summary><b>The details, for researchers</b></summary>

All four models learn in two stages.

1. **Hear when someone's done.** An end-of-turn model is trained first, then frozen. Nothing learned later can change its answers (`max |Δp| = 0.0`).
2. **Expect the echo.** A second, two-channel module takes in the user's and the agent's audio. A causal predictor looks across a 480 ms window and estimates, in latent space, what the agent's echo contributes to the mic. The gap between that estimate and what was heard feeds a three-way decision: echo or silence, a "mm-hm", or a real interruption.

| | Backbone | Second stage | Rate |
|---|---|---|---|
| Nano | Whisper base, 4 causal and 2 bidirectional layers | Causal LeJEPA and Echo-JEPA, 3.28M parameters | 25 Hz |
| Small, Large | Qwen3-ASR 0.6B, 1.7B | [`DuplexJEPAv2Unified`](https://github.com/rittim/DuplexTurn/blob/main/duplexturn/model.py), 105.2M parameters | 25 Hz |
| Ultra | Voxtral Mini 4B Realtime with ISSEN-EOT v1.2 | [`EchoJEPA50HzWorldModel`](https://github.com/rittim/DuplexTurn/blob/main/duplexturn/ultra.py), 7.55M parameters | 50 Hz |

- Ultra's predictor is trained with `L1 + SIGReg`. It adds a second JEPA that predicts the conversation 200 ms and 480 ms ahead, 12 causal echo features, and a gate that turns the correction down when there's no echo.
- At 16 kHz, Ultra never uses future audio. We changed what came next in a real call and its answers stayed exactly the same (`0.0` difference).
- A [June 2026 survey of full-duplex dialogue systems](https://arxiv.org/abs/2606.19453) lists JEPA-style prediction across two audio streams as a direction for future work.
- Echo-JEPA isn't related to [EchoJEPA](https://arxiv.org/abs/2602.02603), a model that reads heart ultrasounds.

The [model card](https://duplexturn.ai/model-card/) has the full architecture, training data and every test.
</details>

## How it compares

We ran eight models on [eot-bench](https://github.com/livekit/eot-bench) v1.1, LiveKit's test on real speech, in 14 languages. The three that cut people off least are all ours. On a CPU, Nano does it 45% less often than Smart Turn v3.2.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/cut-offs-dark.webp">
    <img src="https://raw.githubusercontent.com/rittim/DuplexTurn/main/assets/cut-offs-light.webp" width="820" alt="How often each model cuts people off mid-sentence. DuplexTurn Large 13.69%, DuplexTurn Ultra 14.06%, DuplexTurn Small 14.47%, turn-1 14.73%, ISSEN-EOT v1.2 15.32%, VoxTurn v1 19.27%, DuplexTurn Nano 19.89%, Smart Turn v3.2 35.93%.">
  </picture>
</p>

<sub>Mid-sentence cut-offs, shorter is better. Every model is set to reply 300 ms after you finish, on average, so none of them can win by waiting longer.</sub>

- **Ultra replies sooner than ISSEN-EOT v1.2 in 13 of 14 languages**, and beats it on all five headline eot-bench measures by more than the margin of error.
- **Nano cuts people off less than Smart Turn v3.2 in all 14 languages.** In 250 real "mm-hm" moments, it never once stopped by mistake.
- **Echo fools Ultra 13.4 times less often than ISSEN-EOT v1.2**: 9 times in 400 to 121, in a single pass at the same setting.

These are our own runs, and others do win sometimes:

- **Smart Turn v3.2** is smaller (8.3 MB to 21.0 MB) and covers 23 languages to our 14.
- **ISSEN-EOT v1.2** is level with Ultra on TurnBench v2, edges it on two other accuracy tests, and waits less in one English set (499.8 ms to 559.8 ms).
- **turn-1** cuts people off least in Korean (8.64% to Ultra's 10.47%).
- **LiveKit v1.1** reports fewer cut-offs in English (13.4% to Ultra's 16.13%) and a shorter average wait, but it's proprietary.

Every number, with confidence intervals and disclosures, is in the [model card](https://duplexturn.ai/model-card/).

## Before you ship

- **Send 16 kHz mono.** To catch interruptions, also send the audio your agent is playing, lined up with the mic to within -20 to +80 ms.
- **Say when the agent starts and stops talking**, with `set_agent_speaking`. Without it, you'll never get a `BARGE_IN`. The first 320 ms is a warm-up, and it waits for 3 checks in a row before it says `BARGE_IN`: 120 ms, or 240 ms on Ultra.
- **Pin the revision**, as in the examples above, so your weights never change under you.
- **Test on your real hardware.** We haven't tested devices that cancel echo themselves. Our speakerphone recordings weren't used in training, but they come from a collection that was (AEC-Challenge), and some share a far-end voice prompt with it.

The [barge-in guide](https://duplexturn.ai/barge-in/) walks through all of this. On an iPhone, start from [DuplexTurn-iOS](https://github.com/rittim/DuplexTurn-iOS), an open-source SwiftUI app with a reference server.

## License and thanks

The code and all four models are [Apache-2.0](https://github.com/rittim/DuplexTurn/blob/main/LICENSE), so you can use them commercially. No non-commercial models or datasets went into training them, teaching them or choosing between them. Two training sets come with their own terms, Open Yap 1K and some synthetic voices in Smart Turn v3.1, so [read the notices](https://duplexturn.ai/notices/) first.

DuplexTurn builds on work by Mistral, ISSEN, Qwen, OpenAI, p99lab and many others. *Developed using [Basis Conversations 1500](https://huggingface.co/datasets/basis-ai/basis-conversations-1500), published by Basis* (revision `05a19e06b5eed44d701a8860b7e2336a44f762dd`).
