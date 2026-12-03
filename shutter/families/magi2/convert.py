"""Convert Sand AI's MAGI-2 preview transformer (NVFP4 expert build) to Shuttrr's MLX layout.

Source: ``colinb83/MAGI-2-preview-NVFP4`` ``preview/`` (39 shards). Every non-expert tensor is
copied byte for byte. The expert banks are already NVFP4 (E2M1 codes, one E4M3 scale per 16
weights, one fp32 scale per expert); MLX has the same format (``mode="nvfp4"``), so the
conversion is lossless and only re-orders bits:

* codes: the source stores element 2i in the HIGH nibble of byte i, MLX in the LOW nibble ->
  swap nibbles, view as uint32 (8 codes per word);
* block scales: the source is in cuBLAS's tiled order -> untile to row major [E, out, in/16];
* per-expert scale: MLX's ``global_scale`` is the tensor amax (it divides by 448*6 itself), so
  ``global_scale = weight_scale_2 * 2688``.

Output (one file per transformer layer so a layer can be streamed from SSD on small Macs):

    transformer/adapters.safetensors     pre/post adapters (fp32)
    transformer/layer_00.safetensors     block.layers.0.* without the prefix
    ...
    transformer/layer_39.safetensors
    shuttrr.json                          format + arch description

Run: ``python -m shutter.families.magi2.convert SRC_PREVIEW_DIR OUT_DIR [--check]``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from shutter.core.stream import SafetensorsIndex
from .stfile import write_aligned

NVFP4_GLOBAL = 448.0 * 6.0
EXPERT_NAMES = ("W_gate", "W_up", "W_down")
EXPERT_OUT = {"W_gate": "w_gate", "W_up": "w_up", "W_down": "w_down"}

ARCH = {
    "num_layers": 40,
    "hidden_size": 3072,
    "head_dim": 128,
    "num_heads": 24,
    "num_kv_heads": 24,
    "video_in_channels": 48,
    "audio_in_channels": 64,
    "text_in_channels": 5120,
    "mm_layers": [0, 1, 38, 39],
    "moe_layers": list(range(2, 38)),
    "mhc_streams": 4,
    "dense_intermediate": 8192,
    "moe": {"num_heads": 12, "num_experts": 256, "top_k": 6, "d_head": 256, "d_expert": 1280,
            "route_scale": 4.9, "shared_intermediate": 1280, "modality_intermediate": 1280},
    "time_channel_dim": 64,
    "rope_bands": 16,
}


def unswizzle(b: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """cuBLAS tiled block scales [E, pr, pc] -> row major [E, rows, cols]."""
    e, pr, pc = b.shape
    assert pr == -(-rows // 128) * 128 and pc == -(-cols // 4) * 4, (b.shape, rows, cols)
    t = b.reshape(e, pr // 128, pc // 4, 32, 4, 4)
    return np.ascontiguousarray(t.transpose(0, 1, 4, 3, 2, 5).reshape(e, pr, pc)[:, :rows, :cols])


def convert_expert(idx: SafetensorsIndex, key: str):
    w = idx.read(key + ".weight")  # [E, N, K/2] uint8, element 2i high nibble
    e, n, half = w.shape
    k = half * 2
    w = ((w << 4) | (w >> 4)).astype(np.uint8)  # element 2i -> low nibble
    codes = np.ascontiguousarray(w).view(np.uint32).reshape(e, n, k // 8)
    scales = unswizzle(idx.read(key + ".weight_scale"), n, k // 16)
    gscale = (idx.read(key + ".weight_scale_2").astype(np.float64) * NVFP4_GLOBAL).astype(np.float32)
    return codes, scales, gscale


def _raw(arr: np.ndarray, dtype: str):
    """numpy array as read by SafetensorsIndex -> (safetensors dtype, shape, bytes) for stfile.write_aligned."""
    a = np.ascontiguousarray(arr)
    return dtype, a.shape, memoryview(a.reshape(-1).view(np.uint8))


_ST_OF_MX = {"float32": "F32", "bfloat16": "BF16", "float16": "F16", "uint8": "U8", "uint32": "U32", "int32": "I32"}


def _raw_mx(arr):
    import mlx.core as mx

    dt = _ST_OF_MX[str(arr.dtype).split(".")[-1]]
    a = np.array(arr.view(mx.uint16)) if arr.dtype in (mx.bfloat16, mx.float16) else np.array(arr)
    return dt, tuple(arr.shape), memoryview(np.ascontiguousarray(a).reshape(-1).view(np.uint8))


def _mx(arr: np.ndarray, dtype: str):
    import mlx.core as mx

    if dtype == "BF16":
        return mx.array(arr).view(mx.bfloat16)
    return mx.array(arr)


def _check_expert(idx: SafetensorsIndex, key: str, codes, scales, gscale, n_check: int = 4) -> float:
    """Dequantise a few experts both ways (MLX nvfp4 vs the source's own rule); max rel error."""
    import mlx.core as mx

    lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    w = idx.read(key + ".weight")[:n_check]
    c = np.stack([w >> 4, w & 15], -1).reshape(w.shape[0], w.shape[1], -1)
    bs = unswizzle(idx.read(key + ".weight_scale")[:n_check], c.shape[1], c.shape[2] // 16).astype(np.int32)
    ex, m = (bs >> 3) & 15, bs & 7
    e4 = np.where(ex == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (ex - 7.0)).astype(np.float32)
    s2 = idx.read(key + ".weight_scale_2")[:n_check].astype(np.float32)
    ref = lut[c] * np.repeat(e4, 16, -1) * s2[:, None, None]
    worst = 0.0
    for i in range(n_check):
        eye = mx.eye(c.shape[2], dtype=mx.float32)
        got = mx.gather_qmm(eye[:, None, :], mx.array(codes[i:i + 1]), mx.array(scales[i:i + 1]),
                            rhs_indices=mx.zeros((eye.shape[0],), mx.uint32), transpose=True,
                            mode="nvfp4", global_scale=mx.array(gscale[i:i + 1]))
        got = np.array(got.reshape(eye.shape[0], -1)).T  # [N, K]
        worst = max(worst, float(np.abs(got - ref[i]).max() / (np.abs(ref[i]).max() + 1e-30)))
    return worst


def convert(src: Path, out: Path, check: bool = False, layers=None) -> dict:
    import mlx.core as mx

    files = sorted(str(p) for p in Path(src).glob("model-*.safetensors"))
    if not files:
        raise SystemExit(f"no model-*.safetensors in {src}")
    idx = SafetensorsIndex(files)
    tdir = out / "transformer"
    tdir.mkdir(parents=True, exist_ok=True)
    report = {"layers": {}, "started": time.time()}

    # adapters
    path = tdir / "adapters.safetensors"
    if not path.exists():
        names = [n for n in idx.names() if not n.startswith("block.")]
        write_aligned(str(path), {n: _raw(idx.read(n), idx.entries[n].dtype) for n in names})
    want = range(ARCH["num_layers"]) if layers is None else layers
    for li in want:
        path = tdir / f"layer_{li:02d}.safetensors"
        if path.exists() and not check:
            continue
        t0 = time.time()
        prefix = f"block.layers.{li}."
        names = [n for n in idx.names() if n.startswith(prefix)]
        tensors = {}
        done_experts = set()
        errs = {}
        for n in names:
            short = n[len(prefix):]
            ex = next((e for e in EXPERT_NAMES if short.startswith(f"mlp.moe_mlp.{e}.")), None)
            if ex is not None:
                if ex in done_experts:
                    continue
                done_experts.add(ex)
                key = prefix + f"mlp.moe_mlp.{ex}"
                codes, scales, gscale = convert_expert(idx, key)
                base = f"mlp.moe.{EXPERT_OUT[ex]}"
                tensors[base + ".weight"] = mx.array(codes)
                tensors[base + ".scales"] = mx.array(scales)
                tensors[base + ".global_scale"] = mx.array(gscale)
                if check:
                    errs[ex] = _check_expert(idx, key, codes, scales, gscale)
                continue
            if short.endswith("expert_bias_ema"):
                continue  # training statistic, unused at inference
            tensors[short] = _mx(idx.read(n), idx.entries[n].dtype)
        if not path.exists():
            # aligned layout (stfile): header padded to 64 bytes, largest tensors first, so StreamedLayers can read the
            # whole file at offset 0 into a page-aligned slab with F_NOCACHE (no stfile.realign pass needed)
            write_aligned(str(path), {k: _raw_mx(v) for k, v in tensors.items()})
        del tensors
        mx.clear_cache()
        report["layers"][li] = {"seconds": round(time.time() - t0, 2), "check_rel_err": errs,
                                "bytes": path.stat().st_size}
        print(f"layer {li:02d}: {report['layers'][li]}", flush=True)

    meta = {"format": "shuttrr-magi2-preview", "format_version": 1,
            "source": "colinb83/MAGI-2-preview-NVFP4 preview/ (sand-ai/MAGI-2-preview rev 2dea51b6)",
            "expert_quant": "nvfp4 (lossless repack of the source codes)", "arch": ARCH}
    (out / "shuttrr.json").write_text(json.dumps(meta, indent=2))
    idx.close()
    report["seconds"] = round(time.time() - report["started"], 1)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--check", action="store_true", help="verify expert dequantisation per layer")
    ap.add_argument("--layers", default="", help="comma list, default all")
    a = ap.parse_args(argv)
    layers = [int(x) for x in a.layers.split(",") if x] or None
    rep = convert(Path(a.src), Path(a.out), check=a.check, layers=layers)
    print(json.dumps({"seconds": rep["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
