"""Small synthetic stack (dense, MoE, MoE, dense) through Magi2Preview.forward, two sequences:
time per layer and output difference vs a --base model.py.

python -m shutter.families.magi2.bench.bench_stack --base old_model.py --tokens 6000 --chunk 4096
"""

from __future__ import annotations

import argparse
import time
from contextlib import contextmanager

import mlx.core as mx
import numpy as np

from shutter.families.magi2 import model as cur
from shutter.families.magi2.bench.bench_moe import load_mod, rel
from shutter.families.magi2.bench.synth import dense_weights, moe_weights, stream_input


def run(m, wd, wm, tokens, chunk, nseq=2):
    arch = {"num_layers": 4, "mm_layers": [0, 3], "moe_layers": [1, 2],
            "moe": dict(num_heads=12, num_experts=256, top_k=6, d_head=256, d_expert=1280, route_scale=4.9)}

    class Src(m.LayerSource):
        @contextmanager
        def layer(self, i):
            yield wd if i in (0, 3) else wm

    model = m.Magi2Preview(arch, {}, Src(), chunk=chunk)
    seqs = []
    for j in range(nseq):
        seg = m.Segments((tokens - 300, 200, 100))
        cos = mx.cos(mx.arange(tokens * 48, dtype=mx.float32).reshape(tokens, 48) * 0.01)
        sin = mx.sin(mx.arange(tokens * 48, dtype=mx.float32).reshape(tokens, 48) * 0.01)
        seqs.append(m.SeqState(stream_input(tokens, seed=10 + j), seg, cos, sin))
    mx.eval([s.s for s in seqs])
    t0 = time.perf_counter()
    outs = model.forward(seqs)
    mx.eval(outs)
    return outs, time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--tokens", type=int, default=6000)
    ap.add_argument("--chunk", type=int, default=4096)
    a = ap.parse_args(argv)
    mx.set_cache_limit(1 << 30)
    wd, wm = dense_weights(0), moe_weights(1)
    mods = [("cur", cur)] + ([("base", load_mod(a.base))] if a.base else [])
    res = {}
    for name, m in mods:
        run(m, wd, wm, a.tokens, a.chunk)  # warm-up
        res[name] = run(m, wd, wm, a.tokens, a.chunk)
        print(f"{name}: {res[name][1] * 1000 / 4:.0f} ms per layer (2 seqs x {a.tokens} tokens)", flush=True)
    if a.base:
        for i, (x, y) in enumerate(zip(res["cur"][0], res["base"][0])):
            r, mxd = rel(x, y)
            print(f"seq {i}: rel diff cur vs base {r:.2e} max {mxd:.2e}")


if __name__ == "__main__":
    main()
