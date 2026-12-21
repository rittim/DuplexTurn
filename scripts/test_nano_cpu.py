"""Standalone pure-CPU ONNX smoke test for DuplexTurn-Nano v2.1 (runs with ZERO PyTorch import!)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Prove DuplexTurn-Nano ONNX runtime has ZERO PyTorch / transformers dependency
sys.modules["torch"] = None  # type: ignore
sys.modules["transformers"] = None  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from duplexturn import StreamingTurnDetector, TwoStageTrigger, load_nano_onnx


def main():
    ap = argparse.ArgumentParser(description="Pure-CPU zero-PyTorch smoke test for DuplexTurn-Nano ONNX")
    ap.add_argument("--model", default=str(ROOT / "weights/duplexturn-nano/onnx"), help="Path to ONNX dir/file or HF repo ID")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    m = load_nano_onnx(args.model, quantized=True, num_threads=args.threads)
    rng = np.random.default_rng(0)

    if m.is_streaming_v2:
        ts_n = m.tick_samples
        chunk_u = rng.normal(0, 0.05, ts_n).astype(np.float32)
        chunk_a = rng.normal(0, 0.05, ts_n).astype(np.float32)
        st1 = m.create_stream_state()
        st2 = m.create_stream_state()
        for _ in range(10):
            out1 = m.step_stream(st1, chunk_u, None, use_duplex=False)
            out2 = m.step_stream(st2, chunk_u, chunk_a, use_duplex=True)
        t1, t2 = [], []
        for _ in range(100):
            s = time.perf_counter()
            out1 = m.step_stream(st1, chunk_u, None, use_duplex=False)
            t1.append((time.perf_counter() - s) * 1000.0)
            s = time.perf_counter()
            out2 = m.step_stream(st2, chunk_u, chunk_a, use_duplex=True)
            t2.append((time.perf_counter() - s) * 1000.0)
        # Verify StreamingTurnDetector + warm-up gate + per-tick multi-chunk push + stateless predict
        det = StreamingTurnDetector(m, TwoStageTrigger(bargein_confirm_ticks=3, bargein_warmup_ms=320.0, require_int_gt_bc=True, tick_ms=m.tick_ms))
        det.push_audio(chunk_u)
        pred = det.tick()
        assert pred.action in ("WAIT", "PREFILL", "COMMIT", "CANCEL_PREFILL")
        det.set_agent_speaking(True)
        det.push_audio(chunk_u, chunk_a)
        pred2 = det.tick()
        assert pred2.action == "WAIT", f"Expected warm-up gate WAIT on first tick, got {pred2.action}"
        assert pred2.p_true_interrupt >= 0.0
        # Pushing 2x tick_samples in one call must produce 2 ticks without dropping one
        st_multi = m.create_stream_state()
        ticks2 = m.step_stream_ticks(st_multi, np.concatenate([chunk_u, chunk_u]), None, use_duplex=False)
        assert len(ticks2) == 2
        cold = m.predict(rng.normal(0, 0.05, 16000).astype(np.float32), None)
        assert cold["eou"].shape == (3,)
        mode = f"{m.stream_version} KV-cached {int(m.tick_ms)}ms tick"
    else:
        u = rng.normal(0, 0.05, 96000).astype(np.float32)
        a = rng.normal(0, 0.05, 96000).astype(np.float32)
        for _ in range(5):
            out1 = m.predict(u, None)
            out2 = m.predict(u, a)
        t1, t2 = [], []
        for _ in range(30):
            s = time.perf_counter()
            out1 = m.predict(u, None)
            t1.append((time.perf_counter() - s) * 1000.0)
            s = time.perf_counter()
            out2 = m.predict(u, a)
            t2.append((time.perf_counter() - s) * 1000.0)
        mode = "v1.0 full-window"

    assert out1["eou"].shape == (3,) and abs(out1["eou"].sum() - 1.0) < 1e-4
    assert out2["bargein"].shape == (3,) and abs(out2["bargein"].sum() - 1.0) < 1e-4
    assert out2["vap"].shape == (256,) and abs(out2["vap"].sum() - 1.0) < 1e-4
    print(f"PASS ({mode}, zero torch/transformers!): 1-ch EoU p50={np.median(t1):.2f} ms | 2-ch Duplex+VAP p50={np.median(t2):.2f} ms")


if __name__ == "__main__":
    main()
