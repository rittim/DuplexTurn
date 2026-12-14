"""Live integration test of DuplexTurnLiveKitDetector against real livekit-agents ChatContext & AudioFrame."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import livekit.agents as lka
from livekit.agents.llm import ChatContext
from duplexturn.plugins.livekit_plugin import DuplexTurnLiveKitDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    print(f"Testing against livekit-agents {lka.__version__}")
    det = DuplexTurnLiveKitDetector(a.model, device=a.device)
    assert det.supports_language("en-US") and det.supports_language("ko") and det.supports_language("zh-CN")

    ctx = ChatContext()
    ctx.add_message(role="assistant", content="Could you please confirm your full name and zip code?")
    ctx.add_message(role="user", content="Sure, my name is Alex")

    rng = np.random.default_rng(7)
    speech_chunk = (rng.standard_normal(1280) * 0.05).astype(np.float32)
    silence_chunk = np.zeros(1280, dtype=np.float32)

    p_eou = det.predict_end_of_turn(np.concatenate([speech_chunk] * 10), chat_ctx=ctx)
    assert 0.0 <= p_eou <= 1.0, f"Invalid p_eou: {p_eou}"

    pred1 = det.step(speech_chunk, agent_speaking=False, chat_ctx=ctx)
    assert pred1.action in ("WAIT", "PREFILL", "COMMIT", "CANCEL_PREFILL")

    pred2 = det.step(silence_chunk, agent_chunk_16k=speech_chunk, agent_speaking=True, chat_ctx=ctx)
    assert pred2.action in ("WAIT", "BACKCHANNEL", "BARGE_IN")

    print(
        f"LIVEKIT LIVE TEST PASSED: livekit-agents={lka.__version__} "
        f"p_eou={p_eou:.4f} step1={pred1.action}({pred1.latency_ms:.1f}ms) step2={pred2.action}({pred2.latency_ms:.1f}ms)"
    )


if __name__ == "__main__":
    main()
