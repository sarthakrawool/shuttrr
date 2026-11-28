"""Time MAGI-2 MoE / layer pieces on synthetic weights and compare two model.py versions.

python -m shutter.families.magi2.bench.bench_moe [--base path/to/old_model.py] [--chunk 8192] [--layer 0]

Prints ms per chunk for moe_forward, mlp_forward and (with --layer L) a whole layer_forward on L
tokens, plus the relative difference of each output vs the --base model.py on the same inputs.
"""

from __future__ import annotations

import argparse
import importlib.util
import time

import mlx.core as mx
import numpy as np

from shutter.families.magi2 import model as cur
from shutter.families.magi2.bench.synth import dense_weights, moe_weights, stream_input


def load_mod(path):
    spec = importlib.util.spec_from_file_location("magi2_base_model", path)
    m = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["magi2_base_model"] = m
    spec.loader.exec_module(m)
    return m


def timeit(fn, reps=5, warm=2):
    for _ in range(warm):
        mx.eval(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t0)
    return 1000 * float(np.median(ts))


def rel(a, b):
    a = np.array(a.astype(mx.float32)).ravel()
    b = np.array(b.astype(mx.float32)).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30)), float(np.max(np.abs(a - b)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--layer", type=int, default=0, help="also time layer_forward on this many tokens")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--only", default="moe,mlp")
    ap.add_argument("--dense", action="store_true", help="multimodal dense layer instead of MoE")
    a = ap.parse_args(argv)
    mx.set_cache_limit(1 << 30)
    t0 = time.time()
    w = dense_weights(0) if a.dense else moe_weights(0)
    print(f"weights {time.time() - t0:.1f}s, active {mx.get_active_memory() / 2**30:.2f} GB", flush=True)
    mods = [("cur", cur)]
    if a.base:
        mods.insert(0, ("base", load_mod(a.base)))
    C = a.chunk
    x = (mx.random.normal((C, 3072), key=mx.random.key(5))).astype(mx.bfloat16)
    mx.eval(x)
    only = set(a.only.split(","))
    outs = {}
    for name, m in mods:
        cfg = m.MoEConfig()
        seg = m.Segments((C - 600, 400, 200))
        pieces = seg.in_chunk(0, C)
        spec = m.LayerSpec(0, True, False) if a.dense else m.LayerSpec(5, False, True)
        res = {}
        if "moe" in only and not a.dense:
            mi = x  # moe input stands in for split_linear output
            res["moe"] = timeit(lambda: m.moe_forward(w, mi, cfg), a.reps)
            outs.setdefault("moe", {})[name] = m.moe_forward(w, mi, cfg)
        if "mlp" in only:
            res["mlp"] = timeit(lambda: m.mlp_forward(w, spec, x, pieces, cfg), a.reps)
            outs.setdefault("mlp", {})[name] = m.mlp_forward(w, spec, x, pieces, cfg)
        if a.layer:
            L = a.layer
            s = stream_input(L)
            seg2 = m.Segments((L - 600, 400, 200))
            cos = mx.ones((L, 48), mx.float32) * 0.7
            sin = mx.ones((L, 48), mx.float32) * 0.7
            def run():
                sq = m.SeqState(s, seg2, cos, sin)
                return m.layer_forward(w, spec, sq, cfg, C)
            res["layer"] = timeit(run, max(2, a.reps // 2), warm=1)
            outs.setdefault("layer", {})[name] = run()
        mx.eval([v[name] for v in outs.values()])
        print(name, {k: round(v, 1) for k, v in res.items()},
              f"peak {mx.get_peak_memory() / 2**30:.2f} GB", flush=True)
        mx.reset_peak_memory()
    if a.base:
        for k, v in outs.items():
            r, mxd = rel(v["cur"], v["base"])
            print(f"{k}: rel diff cur vs base {r:.2e} max {mxd:.2e}")


if __name__ == "__main__":
    main()
