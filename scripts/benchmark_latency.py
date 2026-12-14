"""Benchmark single-stream tick latency (p50 / p95 / p99 ms) and peak VRAM/RAM on GPU or CPU.

Each (model, device, compile, two_channel) configuration is executed in its own fresh Python
subprocess so peak allocated/reserved memory has zero carryover between configurations.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duplexturn.model import WIN, load_model
from duplexturn.streaming import StreamingTurnDetector


def bench_one(model_path: str, device: str, compile_lm: bool, two_channel: bool, n_warmup: int = 10, n_iters: int = 200) -> dict:
    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    m = load_model(model_path, device=device, compile_lm=(compile_lm and is_cuda))
    det = StreamingTurnDetector(m)
    rng = np.random.default_rng(0)
    u = (rng.standard_normal(WIN) * 0.05).astype(np.float32)
    a = (rng.standard_normal(WIN) * 0.05).astype(np.float32) if two_channel else None
    det.set_agent_context("Could you please confirm your full name and zip code?")
    det.set_agent_speaking(two_channel)
    det.push_audio(u, a)

    for _ in range(n_warmup):
        det.tick()
    if is_cuda:
        torch.cuda.synchronize()

    lats = []
    chunk = (rng.standard_normal(1280) * 0.05).astype(np.float32)
    for _ in range(n_iters):
        det.push_audio(chunk, chunk if two_channel else None)
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        det.tick()
        if is_cuda:
            torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(lats)
    out = {
        "model": Path(model_path).parent.name,
        "device": device,
        "compile": compile_lm and is_cuda,
        "two_channel": two_channel,
        "n_iters": n_iters,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }
    if is_cuda:
        out["peak_vram_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        out["peak_vram_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="")
    ap.add_argument("--single-compile", choices=["0", "1"], default=None)
    ap.add_argument("--single-two", choices=["0", "1"], default=None)
    a = ap.parse_args()

    if a.single_compile is not None and a.single_two is not None:
        r = bench_one(a.models[0], a.device, a.single_compile == "1", a.single_two == "1", n_warmup=a.warmup, n_iters=a.iters)
        print(json.dumps(r), flush=True)
        return

    rows = []
    comps = ("0", "1") if a.device == "cuda" else ("0",)
    twos = ("0", "1") if a.device == "cuda" else ("0",)
    for mp in a.models:
        for comp in comps:
            for two in twos:
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--models", mp,
                    "--device", a.device,
                    "--iters", str(a.iters),
                    "--warmup", str(a.warmup),
                    "--single-compile", comp,
                    "--single-two", two,
                ]
                out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
                r = json.loads(out)
                rows.append(r)
                print(json.dumps(r), flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
