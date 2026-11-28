"""Dev check: one MAGI-2 forward with the real weights on random latents.

python -m shutter.families.magi2.smoke MODEL_DIR --thw 32,56,32 --audio 250 --text 300 [--resident N] [--cap-gb G]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .model import Magi2Preview, SeqState, Segments, build_rope, pre_adapter, post_adapter
from .weights import MixedLayers, StreamedLayers, layer_files, load_adapters


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--thw", default="2,4,4")
    ap.add_argument("--audio", type=int, default=8)
    ap.add_argument("--text", type=int, default=16)
    ap.add_argument("--seqs", type=int, default=1)
    ap.add_argument("--layers", type=int, default=0, help="only the first N layers (0 = all)")
    ap.add_argument("--resident", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--attn-chunk", type=int, default=0)
    ap.add_argument("--cap-gb", type=float, default=0)
    a = ap.parse_args(argv)
    if a.cap_gb:
        mx.set_memory_limit(int(a.cap_gb * 2**30))
    mx.set_cache_limit(2 * 2**30)
    md = Path(a.model_dir)
    arch = json.loads((md / "shuttrr.json").read_text())["arch"]
    if a.layers:
        arch = dict(arch, num_layers=a.layers)
    files = layer_files(md)[: arch["num_layers"]]
    aw = load_adapters(md)
    src = MixedLayers(files, a.resident) if a.resident else StreamedLayers(files)
    model = Magi2Preview(arch, aw, src, chunk=a.chunk, attn_chunk=a.attn_chunk)
    t, h, w = (int(x) for x in a.thw.split(","))
    rng = np.random.default_rng(0)
    seqs = []
    for _ in range(a.seqs):
        vt = mx.array(rng.standard_normal((t * h * w, 48)).astype(np.float32))
        at = mx.array(rng.standard_normal((a.audio, 64)).astype(np.float32))
        tt = mx.array((rng.standard_normal((a.text, 5120)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        seg = Segments((t * h * w, a.audio, a.text))
        cos, sin = build_rope((t, h, w), a.audio, a.text, np.array(aw["pre_adapter.rope.bands"]))
        s = pre_adapter(aw, vt, at, tt, 0.999, 0.999)
        mx.eval(s)
        seqs.append(SeqState(s, seg, cos, sin))
    mx.reset_peak_memory()
    times = []
    t0 = time.time()

    def on_layer(i):
        times.append(time.time())
        if i % 5 == 0 or i == arch["num_layers"] - 1:
            print(f"layer {i}: {times[-1] - t0:.1f}s peak {mx.get_peak_memory() / 2**30:.2f} GB", flush=True)

    outs = model.forward(seqs, on_layer=on_layer)
    v, au = post_adapter(aw, outs[0], seqs[0].seg)
    mx.eval(v, au)
    dt = time.time() - t0
    vn = np.array(v)
    res = {"tokens": seqs[0].seg.total, "seqs": a.seqs, "seconds": round(dt, 2),
           "per_layer_s": round(dt / arch["num_layers"], 3), "peak_gb": round(mx.get_peak_memory() / 2**30, 2),
           "finite": bool(np.isfinite(vn).all()), "v_std": float(vn.std()), "a_std": float(np.array(au).std())}
    if isinstance(src, StreamedLayers):
        res["stream"] = {k: round(v, 2) for k, v in src.stats().items()}
    print(json.dumps(res))
    src.close()


if __name__ == "__main__":
    main()
