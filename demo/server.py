"""DuplexTurn Real-Time Browser Mic Demo Server (FastAPI + WebSocket).

CPU-only (DuplexTurn-Nano, zero PyTorch, works on any laptop):
    python demo/server.py --nano --port 8765

GPU (DuplexTurn-Large / DuplexTurn-Small):
    python demo/server.py --model weights/duplexturn-large/model.safetensors --port 8765

Open http://127.0.0.1:8765 in Chrome/Safari to see all three learned heads + rule-based trigger live.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from duplexturn.core import TwoStageTrigger
from duplexturn.streaming import StreamingTurnDetector

app = FastAPI(title="DuplexTurn Live Demo")
MODEL = None
MODE = "gpu"
HTML_PATH = Path(__file__).parent / "index.html"


@app.get("/")
async def root():
    return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"))


@app.get("/info")
async def info():
    win_s = float(getattr(MODEL, "win_s", 8.0)) if MODEL is not None else 8.0
    return {"mode": MODE, "win_s": win_s}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    det = StreamingTurnDetector(MODEL, trigger=TwoStageTrigger())
    await ws.send_text(json.dumps({"type": "info", "mode": MODE, "win_s": det.win_s}))
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" in msg and msg["text"]:
                cfg = json.loads(msg["text"])
                if cfg.get("type") == "reset":
                    det.reset_turn(cfg.get("agent_context", ""), bool(cfg.get("agent_speaking", False)))
                elif cfg.get("type") == "state":
                    if "agent_context" in cfg:
                        det.set_agent_context(cfg["agent_context"])
                    if "agent_speaking" in cfg:
                        det.set_agent_speaking(bool(cfg["agent_speaking"]))
            elif "bytes" in msg and msg["bytes"]:
                pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                det.push_audio(pcm)
                pred = det.tick()
                await ws.send_text(json.dumps(pred.to_dict()))
    except WebSocketDisconnect:
        pass


def main():
    global MODEL, MODE
    ap = argparse.ArgumentParser(description="DuplexTurn Live Browser Mic Demo")
    ap.add_argument(
        "--nano",
        action="store_true",
        help="Run DuplexTurn-Nano INT8 ONNX on CPU (zero PyTorch required; defaults to weights/duplexturn-nano/onnx)",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Path (or HF repo ID) to model.safetensors (GPU) or ONNX dir/file (with --nano)",
    )
    ap.add_argument("--threads", type=int, default=4, help="ORT intra-op CPU threads for --nano (default: 4)")
    ap.add_argument("--fp32", action="store_true", help="Use FP32 ONNX instead of INT8 with --nano")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    if a.nano:
        from duplexturn.nano import load_nano_onnx

        MODE = "nano"
        nano_path = a.model or str(ROOT / "weights/duplexturn-nano/onnx")
        MODEL = load_nano_onnx(nano_path, quantized=not a.fp32, num_threads=a.threads)
    else:
        if not a.model:
            ap.error("Pass --nano for CPU DuplexTurn-Nano or --model <path> for GPU Large/Small.")
        from duplexturn.model import load_model

        MODE = "gpu"
        MODEL = load_model(a.model, device=a.device, compile_lm=a.compile)

    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
