"""Standalone pure-CPU ONNX smoke test for DuplexTurn-Nano (runs with ZERO PyTorch import!)."""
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

from duplexturn.nano import load_nano_onnx


def main():
    ap = argparse.ArgumentParser(description="Pure-CPU zero-PyTorch smoke test for DuplexTurn-Nano ONNX")
    ap.add_argument("--model", default=str(ROOT / "weights/duplexturn-nano/onnx"), help="Path to ONNX dir/file or HF repo ID")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    m = load_nano_onnx(args.model, quantized=True, num_threads=args.threads)
    rng = np.random.default_rng(0)
    u = rng.normal(0, 0.05, 96000).astype(np.float32)
    a = rng.normal(0, 0.05, 96000).astype(np.float32)

    # Warmup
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

    assert out1["eou"].shape == (3,) and abs(out1["eou"].sum() - 1.0) < 1e-4
    assert out2["bargein"].shape == (3,) and abs(out2["bargein"].sum() - 1.0) < 1e-4
    assert out2["vap"].shape == (256,) and abs(out2["vap"].sum() - 1.0) < 1e-4
    print(f"PASS (zero torch/transformers!): 1-ch EoU end-to-end p50={np.median(t1):.2f} ms | 2-ch Duplex+VAP end-to-end p50={np.median(t2):.2f} ms")


if __name__ == "__main__":
    main()
