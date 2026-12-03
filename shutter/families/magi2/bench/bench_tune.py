"""Scheduling bench for this Mac: same seed and text, several cache/residency settings back to back.

The text encoder runs once; every setting then re-runs the denoise. None of these settings touch the maths,
so the final latents hash must be equal for every setting (it is printed per run); the timing and stream
stats show what the setting is worth. Use a small --steps (the first step warms the kernel cache).

python -m shutter.families.magi2.bench.bench_tune MODEL_DIR --prompt-file p.json [--steps 8] \
    [--configs default,cache8,window3,resident8]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from shutter.families.magi2.pipeline import Magi2Pipeline, Settings

# cache_limit_gb is an adapter option in production; window/resident map to Settings directly.
CONFIGS = {
    "default": dict(cache_gb=2.0, window=0, resident=0),    # what the engine does today on this Mac
    "cache2": dict(cache_gb=2.0, window=0, resident=0),
    "cache4": dict(cache_gb=4.0, window=0, resident=0),
    "cache8": dict(cache_gb=8.0, window=0, resident=0),
    "window3": dict(cache_gb=8.0, window=3, resident=0),
    "resident8": dict(cache_gb=8.0, window=0, resident=8),  # layers 0..7 resident, the rest streamed
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 scheduling bench (bit-identical settings only)")
    ap.add_argument("model_dir")
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    a = ap.parse_args(argv)

    prompt = Path(a.prompt_file).read_text().strip()
    base = Settings(prompt=prompt, width=a.width, height=a.height, steps=a.steps, seed=a.seed, chunk=8192)
    mx.set_cache_limit(int(2 * 2**30))
    pipe = Magi2Pipeline(Path(a.model_dir))
    ctx = pipe.encode_text(base)
    print(f"text: {pipe.timings}", flush=True)

    out = {}
    ref = None
    for name in a.configs.split(","):
        cfg = CONFIGS[name]
        mx.set_cache_limit(int(cfg["cache_gb"] * 2**30))
        mx.clear_cache()
        s = dataclasses.replace(base, resident_layers=cfg["resident"], window=cfg["window"])
        t0 = time.time()
        latent, audio = pipe.denoise(s, ctx[0], ctx[1])
        h = hashlib.sha256(np.asarray(latent).tobytes() + np.asarray(audio).tobytes()).hexdigest()[:16]
        row = dict(cfg)
        row.update(step_s=pipe.timings["step_s"], denoise_s=pipe.timings["denoise_s"],
                   peak_gb=pipe.peaks["denoise_gb"], wall_s=round(time.time() - t0, 1), latents_sha=h)
        out[name] = row
        print(f"{name}: {json.dumps(row)} identical={ref is None or h == ref}", flush=True)
        ref = ref or h
    print(json.dumps({"results": out, "all_identical": all(r["latents_sha"] == ref for r in out.values())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
