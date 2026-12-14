"""Digital-silence robustness check on eot-bench: replaces every sample with |x| <= 1e-6
with white Gaussian noise at 0.5x each clip's 15th-percentile non-zero frame RMS,
clipped to [0.0005, 0.005] ([-66, -46] dBFS), leaving non-zero samples untouched.
"""
from __future__ import annotations

import argparse, glob, io, json, os, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, soundfile as sf


def fill_digital_zeros(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Replace every sample with |x| <= 1e-6 with white Gaussian noise at 0.5x p15 non-zero RMS, clipped to [0.0005, 0.005]."""
    wav = wav.astype(np.float32).copy()
    nz = np.abs(wav) > 1e-6
    if nz.sum() < 320:
        return wav
    # Estimate 15th-percentile non-zero frame RMS as natural room floor
    frames = wav[: (len(wav) // 320) * 320].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    nz_rms = rms[rms > 1e-5]
    floor = float(np.clip(np.quantile(nz_rms, 0.15) * 0.5, 0.0005, 0.005)) if len(nz_rms) else 0.001
    zero_mask = np.abs(wav) <= 1e-6
    wav[zero_mask] = (rng.standard_normal(int(zero_mask.sum())) * floor).astype(np.float32)
    return np.clip(wav, -1.0, 1.0)


def build_noisefilled_copy(src_dir: str, dst_dir: str, langs: list[str]) -> None:
    rng = np.random.default_rng(0)
    for l in langs:
        os.makedirs(f"{dst_dir}/data/{l}", exist_ok=True)
        for p in sorted(glob.glob(f"{src_dir}/data/{l}/*.parquet")):
            out_p = f"{dst_dir}/data/{l}/{os.path.basename(p)}"
            if os.path.exists(out_p):
                continue
            tbl = pq.read_table(p)
            rows = tbl.to_pylist()
            for r in rows:
                wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
                wav = fill_digital_zeros(wav.mean(1), rng)
                buf = io.BytesIO()
                sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
                r["audio"]["bytes"] = buf.getvalue()
            pq.write_table(pa.Table.from_pylist(rows, schema=tbl.schema), out_p)
    readme_src = os.path.join(src_dir, "README.md")
    if os.path.exists(readme_src):
        open(os.path.join(dst_dir, "README.md"), "w").write(open(readme_src).read())
    print(f"Built noise-filled eot-bench copy at {dst_dir} for {langs}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to eot-bench-data directory")
    ap.add_argument("--dst", required=True, help="Output directory for noise-filled copy")
    ap.add_argument("--langs", default="ar,de,en,es,fr,hi,id,it,ja,ko,nl,pt,tr")
    a = ap.parse_args()
    build_noisefilled_copy(os.path.expanduser(a.src), os.path.expanduser(a.dst), a.langs.split(","))
