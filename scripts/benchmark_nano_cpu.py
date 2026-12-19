"""Isolated subprocess end-to-end CPU benchmark for DuplexTurn-Nano INT8 ONNX (pure NumPy + ORT, zero PyTorch)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "scripts/latency_benchmark_nano_cpu.json"

WORKER = """
import json, os, sys, time
sys.modules["torch"] = None
sys.modules["transformers"] = None
root_dir, onnx_dir, thr, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, root_dir)
import numpy as np
from duplexturn.nano import DuplexTurnNanoONNX

m = DuplexTurnNanoONNX(
    os.path.join(onnx_dir, "duplexturn_nano_eou_int8.onnx"),
    os.path.join(onnx_dir, "duplexturn_nano_duplex_int8.onnx") if mode == "duplex" else None,
    win_s=6.0,
    num_threads=thr,
)
rng = np.random.default_rng(0)
if m.is_streaming_v2:
    chunk_u = rng.normal(0, 0.05, 1280).astype(np.float32)
    chunk_a = rng.normal(0, 0.05, 1280).astype(np.float32) if mode == "duplex" else None
    st = m.create_stream_state()
    # Warm up past the 75-tick (6.0 s) KV cache fill so steady-state latency is measured.
    for _ in range(85):
        m.step_stream(st, chunk_u, chunk_a, use_duplex=(mode == "duplex"))
    ts = []
    for _ in range(200):
        t0 = time.perf_counter()
        m.step_stream(st, chunk_u, chunk_a, use_duplex=(mode == "duplex"))
        ts.append((time.perf_counter() - t0) * 1000.0)
    kind = "streaming_80ms_tick"
else:
    u = rng.normal(0, 0.05, 96000).astype(np.float32)
    a = rng.normal(0, 0.05, 96000).astype(np.float32) if mode == "duplex" else None
    for _ in range(15):
        m.predict(u, a)
    ts = []
    for _ in range(80):
        t0 = time.perf_counter()
        m.predict(u, a)
        ts.append((time.perf_counter() - t0) * 1000.0)
    kind = "full_window_6s"
print(json.dumps({
    "model": "duplexturn-nano-v2-int8" if m.is_streaming_v2 else "duplexturn-nano-v1-int8",
    "mode": mode,
    "protocol": kind,
    "threads": thr,
    "win_s": 6.0,
    "iters": len(ts),
    "p50_ms": round(float(np.median(ts)), 2),
    "p95_ms": round(float(np.percentile(ts, 95)), 2),
    "p99_ms": round(float(np.percentile(ts, 99)), 2),
}))
"""


def main():
    ap = argparse.ArgumentParser(description="Isolated CPU latency benchmark for DuplexTurn-Nano INT8 ONNX")
    ap.add_argument("--onnx-dir", default=str(ROOT / "weights/duplexturn-nano/onnx"))
    ap.add_argument("--out", default=None, help="Optional path to write JSON results")
    args = ap.parse_args()

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rows = []
    for thr in (1, 4, 8):
        for mode in ("eou", "duplex"):
            p = subprocess.run(
                [sys.executable, "-c", WORKER, str(ROOT), args.onnx_dir, str(thr), mode],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            r = json.loads(p.stdout.strip().splitlines()[-1])
            rows.append(r)
            print(r, flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
        print("Wrote", args.out)


if __name__ == "__main__":
    main()
