"""LiveKit Agents audio turn-taking helper for DuplexTurn (not a direct drop-in `_TurnDetector`).

Note: `livekit-agents` `_TurnDetector.predict_end_of_turn(chat_ctx, *, timeout)` is async and
passes only text `chat_ctx` without audio. DuplexTurn is audio-native and requires 16 kHz mono user
audio, so integrating it into LiveKit Agents requires glue code that buffers user audio frames
and calls `predict_end_of_turn(user_pcm_16k, chat_ctx)` or `step(...)`.
"""
from __future__ import annotations

from typing import Any
import numpy as np

import os

from ..core import TurnPrediction, TwoStageTrigger
from ..streaming import StreamingTurnDetector


def _extract_last_assistant_message(chat_ctx: Any) -> str:
    if not chat_ctx:
        return ""
    items = getattr(chat_ctx, "items", None) or getattr(chat_ctx, "messages", None) or chat_ctx
    for m in reversed(list(items)):
        role = getattr(m, "role", None) if not isinstance(m, dict) else m.get("role")
        if str(role) == "assistant":
            content = getattr(m, "text_content", None) or (
                m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "")
            )
            if isinstance(content, list):
                content = " ".join(str(x) for x in content)
            return str(content or "")
    return ""


class DuplexTurnLiveKitDetector:
    """Audio-native turn-taking helper for LiveKit Agents pipelines (requires passing user audio)."""

    SUPPORTED_LANGUAGES = ("ar", "de", "en", "es", "fr", "hi", "id", "it", "ja", "ko", "nl", "pt", "tr", "zh")

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        compile_lm: bool = False,
        unlikely_threshold: float = 0.50,
        prefill_thr: float = 0.65,
        commit_thr: float = 0.88,
        interrupt_thr: float | None = None,
        model: Any = None,
        nano: bool = False,
        tier: str = "large",
        revision: str | None = None,
    ):
        if model is not None:
            self.model = model
        elif model_path is not None:
            mp = os.path.expanduser(model_path)
            if nano or mp.endswith(".onnx") or (os.path.isdir(mp) and any(f.endswith(".onnx") for f in os.listdir(mp))):
                from ..nano import load_nano_onnx
                self.model = load_nano_onnx(model_path, revision=revision)
            elif str(tier).lower() == "ultra" or mp.endswith("adapter.safetensors"):
                from ..ultra import load_ultra_model
                self.model = load_ultra_model(model_path, device=device, revision=revision)
            else:
                from ..model import load_model
                self.model = load_model(model_path, device=device, compile_lm=compile_lm, tier=tier, revision=revision)
        else:
            raise ValueError("Provide either model_path or a loaded model instance")
        self.unlikely_threshold_val = unlikely_threshold
        eff_int_thr = float(getattr(self.model, "default_interrupt_thr", 0.75)) if interrupt_thr is None else float(interrupt_thr)
        self.streamer = StreamingTurnDetector(
            self.model,
            trigger=TwoStageTrigger(
                prefill_thr=prefill_thr,
                commit_thr=commit_thr,
                interrupt_thr=eff_int_thr,
                tick_ms=float(getattr(self.model, "tick_ms", 80.0)),
            ),
        )

    def supports_language(self, language: str | None) -> bool:
        if not language:
            return True
        return language.lower().split("-")[0] in self.SUPPORTED_LANGUAGES

    def unlikely_threshold(self, language: str | None = None) -> float:
        return self.unlikely_threshold_val

    def predict_end_of_turn(self, user_audio_16k: np.ndarray, chat_ctx: Any = None) -> float:
        """Return P(COMPLETE) in [0, 1] for the user's current rolling audio window (6 s for Nano, 8 s for Large/Small) (single-channel)."""
        ctx = _extract_last_assistant_message(chat_ctx)
        return float(self.model.predict(user_audio_16k, None, ctx)["eou"][0])

    def step(
        self,
        user_chunk_16k: np.ndarray,
        agent_chunk_16k: np.ndarray | None = None,
        agent_speaking: bool = False,
        chat_ctx: Any = None,
    ) -> TurnPrediction:
        if chat_ctx is not None:
            self.streamer.set_agent_context(_extract_last_assistant_message(chat_ctx))
        self.streamer.set_agent_speaking(agent_speaking)
        self.streamer.push_audio(user_chunk_16k, agent_chunk_16k)
        return self.streamer.tick()
