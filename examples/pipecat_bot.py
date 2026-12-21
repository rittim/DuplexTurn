"""Minimal single-file Pipecat voice bot using DuplexTurn-Nano on CPU (zero PyTorch).

Swaps Pipecat's default LocalSmartTurnAnalyzerV3 for DuplexTurnNanoTurnAnalyzer
(21 MB Apache-2.0 INT8 ONNX, 1.30 ms per 40 ms streaming tick on 4 CPU threads, 14 languages).

Install:
    pip install "duplexturn[hub]" "pipecat-ai[silero,deepgram,openai,cartesia,daily]>=1.18.0"

Run (with Daily room + API keys set in environment):
    export DAILY_ROOM_URL=https://your-domain.daily.co/your-room
    export DEEPGRAM_API_KEY=...
    export OPENAI_API_KEY=...
    export CARTESIA_API_KEY=...
    python examples/pipecat_bot.py
"""
from __future__ import annotations

import asyncio
import os

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from duplexturn.plugins.pipecat_nano import DuplexTurnNanoTurnAnalyzer


async def main() -> None:
    room_url = os.environ["DAILY_ROOM_URL"]
    token = os.environ.get("DAILY_TOKEN")
    model_id = os.environ.get("DUPLEXTURN_MODEL", "neilonix88/DuplexTurn")
    revision = os.environ.get("DUPLEXTURN_REVISION", "bbbeb0155a2c80a75b7bb04d4cf3fde1d84166f8")

    # One-line drop-in replacement for LocalSmartTurnAnalyzerV3 (pure CPU ONNX, zero PyTorch).
    # threshold=0.35 was calibrated on v1.0 dev data; raise toward 0.50 for fewer mid-turn cut-offs.
    turn_analyzer = DuplexTurnNanoTurnAnalyzer(
        model_id,
        revision=revision,
        cpu_count=4,
        threshold=0.35,
    )

    transport = DailyTransport(
        room_url,
        token,
        "DuplexTurn Bot",
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
        ),
    )

    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])
    llm = OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"], model="gpt-4o-mini")
    tts = CartesiaTTSService(
        api_key=os.environ["CARTESIA_API_KEY"],
        voice_id=os.environ.get("CARTESIA_VOICE_ID", "71a7ad14-091c-4e8e-a314-022ece01c121"),
    )

    context = LLMContext(
        [
            {
                "role": "system",
                "content": "You are a concise, natural-sounding voice assistant. Keep replies brief and conversational.",
            }
        ]
    )
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=turn_analyzer)]
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, allow_interruptions=True),
    )

    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(_transport, _participant):
        context.add_message({"role": "system", "content": "Greet the user briefly."})
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_participant_left")
    async def on_participant_left(_transport, _participant, _reason):
        await task.cancel()

    runner = PipelineRunner()
    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
