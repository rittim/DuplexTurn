"""Isolated subprocess end-to-end CPU benchmark for reference Smart Turn v3.2 INT8 ONNX (8 s window)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "scripts/latency_benchmark_smart_turn_cpu.json"

WORKER = """
import json, sys, time
root_dir, model_path, thr = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, root_dir)
import numpy as np, onnxruntime as ort
from duplexturn.nano import whisper_log_mel

opts = ort.SessionOptions()
opts.intra_op_num_threads = thr
opts.inter_op_num_threads = 1
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
u = np.random.default_rng(0).normal(0, 0.05, 128000).astype(np.float32)
for _ in range(15):
    sess.run(None, {"input_features": whisper_log_mel(u, 8.0)[None, :, :]})
ts = []
for _ in range(80):
    t0 = time.perf_counter()
    sess.run(None, {"input_features": whisper_log_mel(u, 8.0)[None, :, :]})
    ts.append((time.perf_counter() - t0) * 1000.0)
print(json.dumps({
    "model": "smart-turn-v3.2-cpu-int8",
    "threads": thr,
    "win_s": 8.0,
    "iters": 80,
    "p50_ms": round(float(np.median(ts)), 2),
    "p95_ms": round(float(np.percentile(ts, 95)), 2),
    "p99_ms": round(float(np.percentile(ts, 99)), 2),
}))
"""


def _default_smart_turn_path() -> str | None:
    try:
        from importlib import resources
        p = resources.files("pipecat.audio.turn.smart_turn.data").joinpath("smart-turn-v3.2-cpu.onnx")
        if os.path.isfile(str(p)):
            return str(p)
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser(description="Isolated CPU latency benchmark for Smart Turn v3.2 INT8 ONNX")
    ap.add_argument(
        "--model",
        default=_default_smart_turn_path(),
        help="Path to smart-turn-v3.2-cpu.onnx (auto-detected from pipecat-ai if installed)",
    )
    ap.add_argument("--out", default=None, help="Optional path to write JSON results")
    args = ap.parse_args()
    if not args.model or not os.path.isfile(os.path.expanduser(args.model)):
        ap.error("Provide --model /path/to/smart-turn-v3.2-cpu.onnx (or install pipecat-ai).")
    model_path = os.path.expanduser(args.model)

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rows = []
    for thr in (1, 4, 8):
        p = subprocess.run(
            [sys.executable, "-c", WORKER, str(ROOT), model_path, str(thr)],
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
