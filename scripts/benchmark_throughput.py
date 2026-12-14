"""Measure batched concurrent-call GPU throughput & peak VRAM for DuplexTurn on RTX 5090.

Each (model, batch_size, two_channel, compile) configuration runs in its own fresh subprocess so
peak CUDA memory has zero carryover. Reports batch p50/p95 ms, amortized ms/stream, peak VRAM,
and max concurrent streams sustainable within an 80 ms native tick budget (`batch_p50 <= 80 ms`).
"""
from __future__ import annotations

import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duplexturn.model import WIN, load_model


def bench_one(model_path: str, batch_size: int, two_channel: bool, compile_lm: bool, n_warmup: int = 10, n_iters: int = 100) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = load_model(model_path, device="cuda", compile_lm=compile_lm)
    rng = np.random.default_rng(0)
    selfs = [(rng.standard_normal(WIN) * 0.05).astype(np.float32) for _ in range(batch_size)]
    others = [(rng.standard_normal(WIN) * 0.05).astype(np.float32) for _ in range(batch_size)] if two_channel else [None] * batch_size
    ctxs = ["Could you please confirm your full name and zip code?"] * batch_size

    # Pre-warm
    for _ in range(n_warmup):
        m.forward_logits(selfs, others, ctxs)
    torch.cuda.synchronize()

    lats = []
    for _ in range(n_iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        m.forward_logits(selfs, others, ctxs)
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(lats)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    return {
        "model": Path(model_path).parent.name,
        "batch_size": batch_size,
        "two_channel": two_channel,
        "compile": compile_lm,
        "n_iters": n_iters,
        "batch_p50_ms": round(p50, 2),
        "batch_p95_ms": round(p95, 2),
        "ms_per_stream": round(p50 / batch_size, 2),
        "streams_per_sec": round(batch_size / (p50 / 1000.0), 1),
        "max_concurrent_at_80ms_tick": int(batch_size * (80.0 / p50)) if p50 <= 80.0 else 0,
        "fits_80ms_budget": p50 <= 80.0,
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", default="")
    ap.add_argument("--single", nargs=3, default=None, help="<batch> <two_ch 0|1> <compile 0|1>")
    a = ap.parse_args()

    if a.single:
        b, two, comp = int(a.single[0]), a.single[1] == "1", a.single[2] == "1"
        r = bench_one(a.models[0], b, two, comp, n_iters=a.iters)
        print(json.dumps(r), flush=True)
        return

    rows = []
    for mp in a.models:
        for two in ("0", "1"):
            for b in a.batches:
                cmd = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--models", mp, "--iters", str(a.iters),
                    "--single", str(b), two, "1",
                ]
                try:
                    out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
                    r = json.loads(out)
                    rows.append(r)
                    print(json.dumps(r), flush=True)
                except subprocess.CalledProcessError as e:
                    print(json.dumps({"model": Path(mp).parent.name, "batch_size": b, "two_channel": two == "1", "error": str(e)}), flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
