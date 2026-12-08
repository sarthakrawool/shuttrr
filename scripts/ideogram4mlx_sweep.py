#!/usr/bin/env python3
"""The final validation and timing sweep for Ideogram 4.6 on MLX.

This is the one run that turns the `[CHECK]` figures in `docs/IDEOGRAM4MLX.md` into measurements.
It does not tune anything: it measures the merged implementation as it stands and checks it against
the bf16 torch goldens captured by `scripts/ideogram4mlx_capture.py`.

Run it with the MLX environment that has the engine's dependencies, from the repo root::

    /path/to/venv/bin/python scripts/ideogram4mlx_sweep.py

What it measures
----------------
* the text tower, the VAE reference encode and the 8-bit DiT resident load, each with
  `mx.get_peak_memory()`;
* per-step denoise time at 3520 tokens (704x1280) and 5952 tokens (992x1536);
* total wall time for the golden case, split into text / references / denoise / decode;
* the decoded image and every sampler step against the bf16 torch goldens;
* a resident-vs-streamed (window 2) byte-identical gate;
* every §8 rung through the shipped `Pipeline.run` path, end to end.

The script writes a JSON report and PNGs next to it. Nothing is published.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_BUILD = Path(os.environ.get(
    "IDEOGRAM4MLX_BUILD", str(Path.home() / ".shutter" / "models" / "Ideogram-4.6-MLX-8bit")))
DEFAULT_GOLDENS = REPO / "tests" / "ideogram4mlx" / "goldens" / "ref2_704x1280_seed1234"

#: image tokens -> (width, height). 3520 is the golden case; 5952 = 62 * 96 at 16 px per token.
CASES = {3520: (704, 1280), 5952: (992, 1536)}
RUNG_IDS = ("resident", "split", "staged", "stream_wide", "stream_tight")

GIB = 1 << 30


# --------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def gib(n: Optional[int]) -> Optional[float]:
    return None if n is None else round(float(n) / GIB, 3)


def mb(n: Optional[int]) -> Optional[float]:
    return None if n is None else round(float(n) / (1 << 20), 1)


def _mx():
    import mlx.core as mx

    return mx


def active_bytes() -> int:
    mx = _mx()
    fn = getattr(mx, "get_active_memory", None)
    return int(fn()) if fn is not None else 0


def peak_bytes() -> int:
    return int(_mx().get_peak_memory())


def reset_peak() -> None:
    _mx().reset_peak_memory()


def to_numpy(a: Any) -> np.ndarray:
    """NumPy view of an array; bf16 goes through float32 (NumPy has no bf16)."""
    mx = _mx()
    if isinstance(a, mx.array):
        if a.dtype == mx.bfloat16:
            a = a.astype(mx.float32)
        a = np.array(a)
    return np.asarray(a)


def array_hash(a: Any) -> dict[str, Any]:
    """Shape, dtype and sha256 of an evaluated array (byte-identity checks)."""
    if isinstance(a, np.ndarray):
        a = np.ascontiguousarray(a)
        return {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        }

    mx = _mx()
    if isinstance(a, mx.array):
        # view as bytes so bf16 (which NumPy cannot hold) still hashes exactly
        raw = np.ascontiguousarray(np.array(a.view(mx.uint8)))
        return {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        }
    a = np.ascontiguousarray(a)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
    }


def byte_identical(a: Any, b: Any) -> bool:
    """True only when shape, dtype, and the contiguous tensor payload bytes all match."""
    left, right = array_hash(a), array_hash(b)
    return (left["shape"] == right["shape"] and left["dtype"] == right["dtype"]
            and left["sha256"] == right["sha256"])


def delta(a: Any, b: Any) -> dict[str, Any]:
    """Numeric difference between two same-shape arrays. Small arrays only."""
    a = to_numpy(a)
    b = to_numpy(b)
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "shape_mismatch": True}
    exact = bool(np.array_equal(a, b))
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    diff = x - y
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    mean_abs = float(np.mean(np.abs(diff))) if diff.size else 0.0
    rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    na, nb = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    cosine = float(np.dot(x, y) / (na * nb)) if na and nb else 1.0
    return {
        "shape": list(a.shape),
        "exact": exact,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rms": rms,
        "cosine": cosine,
    }


def image_delta(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compare two uint8 RGB images with PSNR and Gaussian-window SSIM."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "shape_mismatch": True}
    exact = bool(np.array_equal(a, b))
    d = a.astype(np.int16) - b.astype(np.int16)
    mse = float(np.mean(d.astype(np.float64) ** 2))
    psnr = float("inf") if mse == 0 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    ad = np.abs(d)
    return {
        "shape": list(a.shape),
        "exact": exact,
        "psnr_db": psnr,
        "ssim": _image_ssim(a, b),
        "max_abs": int(ad.max()) if ad.size else 0,
        "mean_abs": float(ad.mean()) if ad.size else 0.0,
        "exact_fraction": float(np.mean(ad == 0)),
        "within_1_fraction": float(np.mean(ad <= 1)),
        "within_2_fraction": float(np.mean(ad <= 2)),
    }


def _image_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean RGB SSIM using an 11x11, sigma-1.5 Gaussian window and reflect padding."""
    if a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError(f"expected HxWx3 RGB images, got {a.shape}")

    radius = 5
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-(axis * axis) / (2.0 * 1.5 * 1.5))
    weights /= weights.sum()

    def blur(image: np.ndarray) -> np.ndarray:
        for dim in (0, 1):
            padding = [(0, 0)] * image.ndim
            padding[dim] = (radius, radius)
            padded = np.pad(image, padding, mode="reflect")
            windows = np.lib.stride_tricks.sliding_window_view(
                padded, weights.size, axis=dim)
            image = np.einsum("...k,k->...", windows, weights, optimize=False)
        return image

    x = a.astype(np.float64)
    y = b.astype(np.float64)
    mu_x = blur(x)
    mu_y = blur(y)
    var_x = np.maximum(blur(x * x) - mu_x * mu_x, 0.0)
    var_y = np.maximum(blur(y * y) - mu_y * mu_y, 0.0)
    cov_xy = blur(x * y) - mu_x * mu_y
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    return float(np.mean(numerator / denominator))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _require(path: Path, what: str) -> None:
    if not path.exists():
        raise SystemExit(f"missing {what}: {path}")


def _core_ready() -> tuple[bool, list[str]]:
    names = ("model", "blocks", "conditioning", "sampler", "pipeline", "weights", "text_encoder", "vae")
    missing = []
    for n in names:
        if importlib.util.find_spec(f"shutter.families.ideogram4mlx.{n}") is None:
            missing.append(n)
    return (not missing, missing)


# --------------------------------------------------------------------------------------------------
# model loading
# --------------------------------------------------------------------------------------------------


def _load_shell_into(model, component, shell_names: Sequence[str], *, W, block_local_name):
    """Quantize and load the non-block tensors of the DiT into `model`."""
    from mlx.utils import tree_flatten, tree_unflatten

    raw = component.load(list(shell_names), nocache=True)
    W.quantize_module(model, raw)
    params = dict(tree_flatten(model.parameters()))
    pairs = []
    skipped = []
    for name in shell_names:
        local = block_local_name(name)
        if local not in params:
            skipped.append(name)
            continue
        if tuple(params[local].shape) != tuple(raw[name].shape):
            raise ValueError(
                f"shell tensor {name!r}: stored {tuple(raw[name].shape)}, model {tuple(params[local].shape)}")
        pairs.append((local, raw[name]))
    missing = sorted(k for k in set(params) - {name for name, _ in pairs}
                     if not k.startswith("layers.") and k not in {"rotary_emb.inv_freq"})
    if missing:
        raise ValueError(f"shell: model parameters with no stored tensor: {missing[:8]}")
    model.update(tree_unflatten(pairs), strict=False)
    _mx().eval(model.parameters())
    if skipped:
        print(f"  shell: ignored {len(skipped)} stored tensors the model does not use: {skipped[:4]}",
              flush=True)
    return model


def _block_cfg() -> dict[str, Any]:
    from shutter.families.ideogram4mlx.model import DEFAULT_CONFIG

    return dict(DEFAULT_CONFIG)


def load_resident(build, log: Callable[[str], None]):
    """Build the quantized DiT the same way the shipped pipeline does: one hook, one load."""
    mx = _mx()
    from shutter.families.ideogram4mlx.model import Transformer

    comp = build.transformer
    if comp is None:
        raise SystemExit("the build has no transformer component")
    bits = int(getattr(build, "bits", None) or 8)
    group = int(getattr(build, "group_size", None) or 64)

    def quantize_hook(module, local_names):
        from mlx import nn

        bases = {n[: -len(".scales")] for n in local_names if n.endswith(".scales")}
        if bases:
            nn.quantize(module, group_size=group, bits=bits,
                        class_predicate=lambda path, _m: path in bases)

    t0 = time.perf_counter()
    model = Transformer.from_component(comp, quantize=quantize_hook)
    mx.eval(model.parameters())
    seconds = time.perf_counter() - t0
    log(f"load: resident DiT in {seconds:.2f} s")
    groups, shell = build.block_groups()
    return model, {"seconds": seconds, "blocks": len(groups), "shell_tensors": len(shell),
                   "bits": bits, "group_size": group}


def load_streamed(build, window: int, log: Callable[[str], None]):
    """Build the shell-only DiT plus a block runner that reads blocks from the SSD."""
    mx = _mx()
    from shutter.core.stream import BlockStreamer, StreamedStack
    from shutter.families.ideogram4mlx import weights as W
    from shutter.families.ideogram4mlx.blocks import Block, block_local_name
    from shutter.families.ideogram4mlx.model import Transformer

    comp = build.transformer
    if comp is None:
        raise SystemExit("the build has no transformer component")
    groups, shell = build.block_groups()
    cfg = _block_cfg()

    t0 = time.perf_counter()
    model = Transformer(build_layers=False)
    model = _load_shell_into(model, comp, shell, W=W, block_local_name=block_local_name)
    log(f"stream: shell {time.perf_counter() - t0:.2f} s")

    sample = comp.load(list(groups[0]), nocache=True)
    sample_local = {block_local_name(n): sample[n] for n in groups[0]}
    shells = []
    for _ in range(2 if window > 1 else 1):
        block = Block(cfg["emb_dim"], cfg["intermediate_size"], cfg["num_heads"], cfg["adaln_dim"])
        # structure only: StreamedStack loads each block's tensors into the shell
        W.quantize_module(block, sample_local)
        shells.append(block)
    del sample, sample_local

    index = comp.tensor_index()
    streamer = BlockStreamer(index, groups, window=window, readahead=max(1, window - 1),
                             cyclic=True, nocache=True, to_device=True)
    stack = StreamedStack(shells, streamer, strip_prefix_fn=block_local_name)

    def blocks(h, cos, sin, mask, adaln_input):
        return stack.run(h, apply=lambda shell, x, i: shell(x, mask, cos, sin, adaln_input))

    meta = {"seconds": time.perf_counter() - t0, "window": window, "shells": len(shells),
            "groups": len(groups)}

    def close():
        try:
            streamer.close()
        finally:
            index.close()

    return model, blocks, close, streamer, meta


# --------------------------------------------------------------------------------------------------
# conditioning
# --------------------------------------------------------------------------------------------------


def load_prompt_and_refs(goldens: Path) -> tuple[str, list[np.ndarray], dict[str, Any]]:
    from PIL import Image, ImageOps

    manifest = _load_json(goldens / "manifest.json")
    prompt = str(manifest["prompt"])
    images = []
    for entry in manifest["references"]:
        path = Path(entry["path"])
        _require(path, "reference image")
        with Image.open(path) as im:
            upright = ImageOps.exif_transpose(im)
            images.append(np.asarray(upright.convert("RGB"), dtype=np.uint8))
    return prompt, images, manifest


def encode_text(build, prompt: str, has_references: bool, log: Callable[[str], None]):
    mx = _mx()
    from shutter.families.ideogram4mlx.text_encoder import Ideogram46TextEncoder

    t0 = time.perf_counter()
    enc = Ideogram46TextEncoder(build.text_encoder.folder, tokenizer_dir=build.tokenizer)
    features = enc.encode(prompt, has_reference_images=has_references)
    mx.eval(features)
    seconds = time.perf_counter() - t0
    stats = enc.stats()
    log(f"text: {tuple(features.shape)} in {seconds:.2f} s")
    return features[0], {"seconds": seconds, "tokens": int(features.shape[1]),
                         "peak_bytes": int(stats.get("last_peak_bytes") or 0)}


def encode_references(build, images: Sequence[np.ndarray], start_position: int,
                      log: Callable[[str], None]):
    mx = _mx()
    from shutter.families.ideogram4mlx.conditioning import preprocess_references
    from shutter.families.ideogram4mlx.vae import load_vae, vae_encode

    t0 = time.perf_counter()
    arrays = build.vae.load(build.vae.names(), nocache=True)
    vae = load_vae(arrays, encoder=True, decoder=False, dtype=mx.float32)
    del arrays
    mx.eval(vae.parameters())

    def encode_nchw(x):
        # preprocess_references hands (1, 3, H, W) in [-1, 1]; vae_encode wants NHWC.
        return mx.transpose(vae_encode(vae, mx.transpose(x, (0, 2, 3, 1))), (0, 3, 1, 2))

    refs = preprocess_references(images, start_position=int(start_position), vae_encode=encode_nchw)
    if refs is not None:
        mx.eval(refs.tokens)
    seconds = time.perf_counter() - t0
    log(f"references: {0 if refs is None else refs.num_tokens} tokens in {seconds:.2f} s")
    return refs, {"seconds": seconds,
                  "tokens": 0 if refs is None else int(refs.num_tokens),
                  "grids": None if refs is None else [list(g) for g in refs.grids],
                  "snapped_sizes": None if refs is None else [list(s) for s in refs.snapped_sizes]}


def load_decoder(build):
    mx = _mx()
    from shutter.families.ideogram4mlx.vae import load_vae

    arrays = build.vae.load(build.vae.names(), nocache=True)
    vae = load_vae(arrays, encoder=False, decoder=True, dtype=mx.float32)
    del arrays
    mx.eval(vae.parameters())
    return vae


# --------------------------------------------------------------------------------------------------
# denoise and decode
# --------------------------------------------------------------------------------------------------


def schedule(height: int, width: int, steps: int) -> np.ndarray:
    from shutter.families.ideogram4mlx.sampler import timesteps

    return np.asarray(timesteps(height, width, steps=steps), dtype=np.float32)


def run_denoise(model, cond, z0, ts: np.ndarray, steps: int, *, blocks=None,
                on_step: Optional[Callable[[int, Any], None]] = None):
    mx = _mx()
    from shutter.families.ideogram4mlx.sampler import denoise_step

    t_prepare = time.perf_counter()
    cos, sin, mask = model.prepare(cond.position_ids, cond.segment_ids)
    mx.eval(cos, sin, mask)
    prepare_seconds = time.perf_counter() - t_prepare

    z = z0
    rows = []
    t_all = time.perf_counter()
    # The reference runs `i` from `steps-1` down to 0 with t=ts[i+1], s=ts[i]:
    # the schedule array is stored clean->noise, so the first forward uses ts[-1].
    for i in range(steps - 1, -1, -1):
        t = float(ts[i + 1])
        s = float(ts[i])
        t0 = time.perf_counter()
        z = denoise_step(model, z, t, s, cond, cos=cos, sin=sin, mask=mask, blocks=blocks)
        seconds = time.perf_counter() - t0
        row = {"step": steps - 1 - i, "index": i, "t": t, "s": s, "seconds": seconds,
               "z_hash": array_hash(z)}
        rows.append(row)
        if on_step is not None:
            on_step(steps - 1 - i, z)
    total = time.perf_counter() - t_all
    return z, rows, {"prepare_seconds": prepare_seconds, "denoise_seconds": total}


def decode(vae, z, grid_h: int, grid_w: int):
    mx = _mx()
    from shutter.families.ideogram4mlx.vae import decode_float

    t0 = time.perf_counter()
    latents = z[None] if z.ndim == 2 else z
    image = decode_float(vae, latents, grid_h, grid_w)
    rgb = ((image + 1.0) * 127.5).round().astype(mx.uint8)
    mx.eval(rgb)
    float_image = np.array(image)
    uint8_image = np.array(rgb)
    return float_image, uint8_image, time.perf_counter() - t0


def save_png(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


# --------------------------------------------------------------------------------------------------
# the sweep
# --------------------------------------------------------------------------------------------------


def _phase(name: str, fn: Callable[[], Any], results: dict[str, Any]) -> Any:
    mx = _mx()
    reset_peak()
    active = active_bytes()
    t0 = time.perf_counter()
    out = fn()
    seconds = time.perf_counter() - t0
    results.setdefault("phases", {})[name] = {
        "seconds": seconds,
        "peak_bytes": peak_bytes(),
        "peak_gib": gib(peak_bytes()),
        "active_before_bytes": active,
    }
    print(f"  {name}: {seconds:.2f} s, peak {gib(peak_bytes()):.2f} GiB", flush=True)
    return out


def run(args) -> dict[str, Any]:
    mx = _mx()
    build_path = Path(args.build).expanduser().resolve()
    goldens = Path(args.goldens).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _require(build_path, "MLX build")
    _require(goldens / "manifest.json", "goldens")
    _require(goldens / "arrays" / "z0.npy", "golden z0")

    from shutter.families.ideogram4mlx.weights import open_build

    build = open_build(build_path)
    prompt, images, manifest = load_prompt_and_refs(goldens)
    arrays = goldens / "arrays"
    golden = {
        "text_features": np.load(arrays / "text_features.npy"),
        "text_llm_projected": np.load(arrays / "text_llm_projected.npy"),
        "ref_tokens": np.load(arrays / "ref_tokens.npy"),
        "ref_position_ids": np.load(arrays / "ref_position_ids.npy"),
        "packed_position_ids": np.load(arrays / "packed_position_ids.npy"),
        "packed_segment_ids": np.load(arrays / "packed_segment_ids.npy"),
        "packed_indicator": np.load(arrays / "packed_indicator.npy"),
        "z0": np.load(arrays / "z0.npy"),
        "z_final": np.load(arrays / "z_final.npy"),
        "schedule": np.load(arrays / "schedule.npy"),
        "output": np.load(arrays / "output.npy"),
        "decoder_out": np.load(arrays / "decoder_out.npy") if (arrays / "decoder_out.npy").exists() else None,
    }
    steps = int(args.steps)
    height, width = int(manifest["height"]), int(manifest["width"])
    grid_h, grid_w = height // 16, width // 16

    report: dict[str, Any] = {
        "format": "ideogram4mlx-sweep-1",
        "created_utc": now(),
        "build": str(build_path),
        "build_bits": int(getattr(build, "bits", 0) or 0),
        "build_group_size": int(getattr(build, "group_size", 0) or 0),
        "precision": {
            "text_encoder": "bf16 weights/hidden-state compute; float32 conditioning output",
            "vae": "fp32",
        },
        "goldens": str(goldens),
        "prompt": prompt,
        "height": height,
        "width": width,
        "steps": steps,
        "seed": 1234,
        "case_5952": {
            "width": 1536,
            "height": 992,
            "tokens": 5952,
            "references": len(images),
            "golden_available": False,
            "seed": 1234,
        },
        "validation_level": "final" if steps == len(golden["schedule"]) - 1 else "smoke",
        "execution_path": "shipped shutter.families.ideogram4mlx.pipeline.Pipeline.run",
        "references": [{"path": e["path"], "size": e["size"]} for e in manifest["references"]],
        "mlx": {"version": getattr(mx, "__version__", None), "device": _device_info()},
        "phases": {},
    }

    t_start = time.perf_counter()

    # ---- text and references ---------------------------------------------------------------
    features, text_meta = _phase("text_encode", lambda: encode_text(build, prompt, True, _log),
                                 report)
    report["text"] = {**text_meta,
                      "vs_golden": delta(features, golden["text_features"])}

    refs, ref_meta = _phase("reference_encode",
                            lambda: encode_references(build, images, int(features.shape[0]), _log),
                            report)
    report["references_encoded"] = {**ref_meta}
    if refs is not None:
        report["references_encoded"]["tokens_vs_golden"] = delta(refs.tokens, golden["ref_tokens"])
        report["references_encoded"]["positions_vs_golden"] = delta(
            np.asarray(refs.position_ids), golden["ref_position_ids"])
    gc.collect()
    mx.clear_cache()

    # ---- resident load ----------------------------------------------------------------------
    model, load_meta = _phase("resident_load", lambda: load_resident(build, _log), report)
    report["resident_load"] = load_meta

    # ---- projected text and conditioning ----------------------------------------------------
    from shutter.families.ideogram4mlx.conditioning import (
        ReferenceConditioning,
        pack_conditioning,
        project_llm,
    )
    from shutter.families.ideogram4mlx.sampler import denoise_step

    t0 = time.perf_counter()
    projected = project_llm(features, model)
    projected_seconds = time.perf_counter() - t0
    report["text"]["projected_seconds"] = projected_seconds
    report["text"]["projected_vs_golden"] = delta(projected, golden["text_llm_projected"])

    cond = pack_conditioning(projected, refs, height, width)
    report["conditioning"] = {
        "cond_len": int(cond.cond_len),
        "grid": [int(cond.grid_h), int(cond.grid_w)],
        "seq_len": int(cond.cond_len + cond.num_image_tokens),
        "vs_golden": {
            "position_ids": delta(to_numpy(cond.position_ids)[0], golden["packed_position_ids"]),
            "segment_ids": delta(to_numpy(cond.segment_ids)[0], golden["packed_segment_ids"]),
            "indicator": delta(to_numpy(cond.indicator)[0], golden["packed_indicator"]),
            "llm_rows": delta(to_numpy(cond.llm_features)[0, :golden["text_llm_projected"].shape[0]],
                              golden["text_llm_projected"]),
            "ref_rows": delta(to_numpy(cond.ref_latents)[0, int(cond.cond_len) - refs.num_tokens:
                                                           int(cond.cond_len)],
                              golden["ref_tokens"]),
        },
    }

    ts = schedule(height, width, steps)
    if steps < len(golden["schedule"]) - 1:
        # A smoke run: take the tail of the captured 12-step schedule, so a one-step
        # run is exactly golden step 0 rather than one giant 1.0 -> 0.0 step.
        ts = np.asarray(golden["schedule"][-(steps + 1):], dtype=np.float32)
    report["schedule"] = {"values": [float(v) for v in ts],
                          "vs_golden": delta(ts, golden["schedule"])}

    # ---- one isolated step with the golden conditioning -------------------------------------
    gold_refs = ReferenceConditioning(
        tokens=mx.array(golden["ref_tokens"]),
        grids=tuple(tuple(int(v) for v in e["token_grid"]) for e in manifest["references"]),
        position_ids=golden["ref_position_ids"],
        snapped_sizes=tuple((int(s[0]), int(s[1])) for s in
                            (manifest["references"][0]["snapped_size"],
                             manifest["references"][1]["snapped_size"])),
        num_tokens=int(golden["ref_tokens"].shape[0]),
    )
    golden_cond = pack_conditioning(mx.array(golden["text_llm_projected"]), gold_refs, height, width)
    z0 = mx.array(golden["z0"])[None]
    mx.eval(z0)

    def isolate():
        gcos, gsin, gmask = model.prepare(golden_cond.position_ids, golden_cond.segment_ids)
        mx.eval(gcos, gsin, gmask)
        # Exactly golden step 0: the first forward of the 12-step schedule.
        t0 = float(ts[-1])
        s0 = float(ts[-2])
        start = time.perf_counter()
        z = denoise_step(model, z0, t0, s0, golden_cond, cos=gcos, sin=gsin, mask=gmask)
        return z, time.perf_counter() - start

    z_iso, iso_seconds = _phase("isolation_step_0", isolate, report)
    report["isolation"] = {
        "seconds": iso_seconds,
        "t": float(ts[-1]),
        "s": float(ts[-2]),
        "latent_vs_golden": delta(z_iso[0], np.load(arrays / "step_00_z_out.npy")),
    }

    # ---- 3520: resident --------------------------------------------------------------------
    resident_3520: dict[str, Any] = {}

    def resident_3520_run():
        step_cmp = {}

        def on_step(i, z):
            step_cmp[i] = delta(z[0], np.load(arrays / f"step_{i:02d}_z_out.npy"))

        reset_peak()
        z, rows, meta = run_denoise(model, cond, z0, ts, steps, on_step=on_step)
        peak = peak_bytes()
        return z, rows, meta, step_cmp, peak

    z_res, rows_res, meta_res, cmp_res, peak_res = _phase(
        "denoise_3520_resident", resident_3520_run, report)
    resident_3520.update({
        "per_step_seconds": [r["seconds"] for r in rows_res],
        "per_step_median_seconds": float(np.median([r["seconds"] for r in (rows_res[1:] or rows_res)])),
        "per_step_mean_seconds": float(np.mean([r["seconds"] for r in rows_res])),
        "denoise_seconds": meta_res["denoise_seconds"],
        "prepare_seconds": meta_res["prepare_seconds"],
        "peak_bytes": peak_res,
        "peak_gib": gib(peak_res),
        "final_z_vs_golden": (delta(z_res[0], golden["z_final"])
                              if steps == len(golden["schedule"]) - 1 else None),
        "steps_vs_golden": {str(k): v for k, v in cmp_res.items()},
    })
    report["case_3520"] = {"width": width, "height": height, "tokens": grid_h * grid_w,
                           "seq_len": int(cond.cond_len + cond.num_image_tokens),
                           "resident": resident_3520}

    # ---- 5952: resident --------------------------------------------------------------------
    w2, h2 = CASES[5952]
    g2h, g2w = h2 // 16, w2 // 16
    cond2 = pack_conditioning(projected, refs, h2, w2)
    rng = np.random.default_rng(1234)
    z0b = mx.array(rng.standard_normal((1, g2h * g2w, 128), dtype=np.float32))
    mx.eval(z0b)
    ts2 = schedule(h2, w2, steps)

    def resident_5952_run():
        reset_peak()
        z, rows, meta = run_denoise(model, cond2, z0b, ts2, steps)
        return z, rows, meta, peak_bytes()

    z2, rows2, meta2, peak2 = _phase("denoise_5952_resident", resident_5952_run, report)
    report["case_5952"] = {
        "width": w2, "height": h2, "tokens": g2h * g2w,
        "seq_len": int(cond2.cond_len + cond2.num_image_tokens),
        "per_step_seconds": [r["seconds"] for r in rows2],
        "per_step_median_seconds": float(np.median([r["seconds"] for r in (rows2[1:] or rows2)])),
        "per_step_mean_seconds": float(np.mean([r["seconds"] for r in rows2])),
        "denoise_seconds": meta2["denoise_seconds"],
        "prepare_seconds": meta2["prepare_seconds"],
        "peak_bytes": peak2,
        "peak_gib": gib(peak2),
    }

    # ---- decode 3520 and 5952 (resident still loaded) ---------------------------------------
    decoder = _phase("decoder_load", lambda: load_decoder(build), report)

    def decode_3520():
        mx.clear_cache()
        reset_peak()
        t0 = time.perf_counter()
        flt, u8, _ = decode(decoder, z_res, grid_h, grid_w)
        seconds = time.perf_counter() - t0
        return flt, u8, seconds, peak_bytes()

    flt_res, u8_res, decode_seconds, decode_peak = _phase("decode_3520", decode_3520, report)
    resident_3520.update({
        "decode_seconds": decode_seconds,
        "decode_peak_bytes": decode_peak,
        "decode_peak_gib": gib(decode_peak),
        "image_vs_golden": image_delta(u8_res[0], golden["output"]),
        "decoder_float_vs_golden": None if golden["decoder_out"] is None else
        delta(np.transpose(flt_res[0], (2, 0, 1)), golden["decoder_out"]),
    })
    save_png(u8_res[0], out_dir / "3520_resident.png")

    def decode_5952():
        mx.clear_cache()
        reset_peak()
        t0 = time.perf_counter()
        flt, u8, _ = decode(decoder, z2, g2h, g2w)
        return u8, time.perf_counter() - t0, peak_bytes()

    u8_2, decode2_seconds, decode2_peak = _phase("decode_5952", decode_5952, report)
    report["case_5952"].update({"decode_seconds": decode2_seconds, "decode_peak_bytes": decode2_peak,
                                "decode_peak_gib": gib(decode2_peak)})
    save_png(u8_2[0], out_dir / "5952_resident.png")

    # ---- streamed 3520 byte gate ------------------------------------------------------------
    del model
    gc.collect()
    mx.clear_cache()
    del decoder
    gc.collect()
    mx.clear_cache()

    window = int(args.stream_window)
    stream_model, stream_blocks, close_stream, streamer, stream_load_meta = _phase(
        "stream_load", lambda: load_streamed(build, window, _log), report)

    def streamed_run():
        reset_peak()
        z, rows, meta = run_denoise(stream_model, cond, z0, ts, steps, blocks=stream_blocks,
                                    on_step=None)
        peak = peak_bytes()
        return z, rows, meta, peak

    z_str, rows_str, meta_str, peak_str = _phase(
        "denoise_3520_streamed", streamed_run, report)
    resident_hashes = {int(row["step"]): row["z_hash"] for row in rows_res}
    streamed_hashes = {int(row["step"]): row["z_hash"] for row in rows_str}
    step_identity = {
        str(step): resident_hashes.get(step) == streamed_hashes.get(step)
        for step in sorted(set(resident_hashes) | set(streamed_hashes))
    }
    report["case_3520"]["stream_tight"] = {
        "window": window,
        "load": stream_load_meta,
        "per_step_seconds": [r["seconds"] for r in rows_str],
        "per_step_median_seconds": float(np.median([r["seconds"] for r in (rows_str[1:] or rows_str)])),
        "per_step_mean_seconds": float(np.mean([r["seconds"] for r in rows_str])),
        "denoise_seconds": meta_str["denoise_seconds"],
        "prepare_seconds": meta_str["prepare_seconds"],
        "peak_bytes": peak_str,
        "peak_gib": gib(peak_str),
        "stream_stats": streamer.stats(),
        "final_z_vs_resident": delta(z_str, z_res),
        "byte_identical_to_resident": byte_identical(z_str, z_res),
        "steps_byte_identical_to_resident": step_identity,
        "all_steps_byte_identical_to_resident": bool(
            len(step_identity) == steps and all(step_identity.values())),
    }

    # free the streamed DiT before decoding, as the rung declares
    close_stream()
    del stream_model
    gc.collect()
    mx.clear_cache()

    decoder2 = _phase("decoder_load_stream", lambda: load_decoder(build), report)

    def decode_streamed():
        mx.clear_cache()
        reset_peak()
        flt, u8, _ = decode(decoder2, z_str, grid_h, grid_w)
        return u8, peak_bytes()

    u8_str, decode_str_peak = _phase("decode_3520_streamed", decode_streamed, report)
    save_png(u8_str[0], out_dir / "3520_stream_tight.png")
    report["case_3520"]["stream_tight"].update({
        "decode_peak_bytes": decode_str_peak,
        "decode_peak_gib": gib(decode_str_peak),
        "image_byte_identical_to_resident": byte_identical(u8_str[0], u8_res[0]),
        "image_vs_resident": image_delta(u8_str[0], u8_res[0]),
        "image_vs_golden": image_delta(u8_str[0], golden["output"]),
    })
    del decoder2
    gc.collect()
    mx.clear_cache()

    # ---- the shipped pipeline, if present ---------------------------------------------------
    report["pipeline"] = _run_pipeline(build, prompt, images, golden["z0"], height, width, steps,
                                       golden, out_dir, report, rungs=RUNG_IDS)
    report["pipeline_5952"] = _run_pipeline_5952(build, prompt, images, 1536, 992, steps, out_dir)

    pipeline_identity = report["pipeline"].get("identity") or {}
    component_peaks = [p["peak_bytes"] for p in report["phases"].values()]
    pipe_rows = [p for p in list(report["pipeline"].values()) + [report["pipeline_5952"]]
                 if p.get("ran")]
    pipe_peaks = [p["peak_bytes"] for p in pipe_rows]
    pipe_3520 = report["pipeline"].get("resident", {})
    report["totals"] = {
        "wall_seconds": time.perf_counter() - t_start,
        "render_3520_seconds": (pipe_3520.get("seconds") or
                                (text_meta["seconds"] + ref_meta["seconds"] +
                                 resident_3520["denoise_seconds"] + resident_3520["decode_seconds"])),
        "render_3520_with_load_seconds": (pipe_3520.get("seconds") or
                                          (text_meta["seconds"] + ref_meta["seconds"] +
                                           load_meta["seconds"] + resident_3520["denoise_seconds"] +
                                           resident_3520["decode_seconds"])),
        "render_5952_seconds": report["pipeline_5952"].get("seconds"),
        "peak_bytes": max(pipe_peaks) if pipe_peaks else max(component_peaks),
        "peak_gib": gib(max(pipe_peaks) if pipe_peaks else max(component_peaks)),
        "component_peak_bytes": max(component_peaks),
        "component_peak_gib": gib(max(component_peaks)),
        "identical_bytes": bool(pipeline_identity.get("all_identical_to_resident", False)),
    }
    return report


def _device_info() -> dict[str, Any]:
    mx = _mx()
    info = getattr(mx, "device_info", None)
    try:
        return dict(info()) if info is not None else {}
    except Exception:
        return {}


def _run_pipeline_5952(build, prompt, images, height, width, steps, out_dir):
    """One real end-to-end render at the 5952-token timing point (no golden exists)."""
    if importlib.util.find_spec("shutter.families.ideogram4mlx.pipeline") is None:
        return {"ran": False, "reason": "pipeline.py is not present"}
    try:
        pipeline = importlib.import_module("shutter.families.ideogram4mlx.pipeline")
    except Exception as exc:  # noqa: BLE001
        return {"ran": False, "reason": f"import failed: {exc}"}
    if not hasattr(pipeline, "Pipeline"):
        return {"ran": False, "reason": "pipeline has no Pipeline class"}
    params = inspect.signature(pipeline.Pipeline.run).parameters
    if "height" not in params or "width" not in params:
        return {"ran": False, "reason": "Pipeline.run does not take height/width"}
    print("  pipeline.run 5952 resident ...", flush=True)
    reset_peak()
    t0 = time.perf_counter()
    pipe = None
    try:
        pipe = pipeline.Pipeline(build=build, rung="resident")
        kwargs: dict[str, Any] = {"height": height, "width": width, "steps": steps}
        if "references" in params:
            kwargs["references"] = images
        if "seed" in params:
            kwargs["seed"] = 1234
        if "rung" in params:
            kwargs["rung"] = "resident"
        images_out = pipe.run(prompt, **kwargs)
        if isinstance(images_out, dict):
            images_out = images_out.get("images")
        images_out = [np.asarray(x) for x in images_out]
        seconds = time.perf_counter() - t0
        peak = peak_bytes()
        row: dict[str, Any] = {
            "ran": True, "seconds": seconds, "peak_bytes": peak, "peak_gib": gib(peak),
            "denoise_peak_bytes": int(getattr(pipe, "last_peak_bytes", 0) or 0),
            "stage_seconds": dict(getattr(pipe, "stage_seconds", {}) or {}),
            "images": len(images_out),
            "image_shape": None if not images_out else list(images_out[0].shape),
        }
        if images_out:
            save_png(images_out[0], out_dir / "pipeline_5952_resident.png")
        return row
    except Exception as exc:  # noqa: BLE001
        return {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        if pipe is not None:
            try:
                pipe.close()
            except Exception:  # noqa: BLE001
                pass


def _run_pipeline_5952_rungs(build, prompt, images, height, width, steps, out_dir,
                             rungs: Sequence[str] = RUNG_IDS):
    """Run every Pipeline rung at 5952 tokens and compare image payloads to resident."""
    if importlib.util.find_spec("shutter.families.ideogram4mlx.pipeline") is None:
        return {"ran": False, "reason": "pipeline.py is not present"}
    try:
        pipeline = importlib.import_module("shutter.families.ideogram4mlx.pipeline")
    except Exception as exc:  # noqa: BLE001
        return {"ran": False, "reason": f"import failed: {exc}"}
    if not hasattr(pipeline, "Pipeline"):
        return {"ran": False, "reason": "pipeline has no Pipeline class"}
    params = inspect.signature(pipeline.Pipeline.run).parameters
    if "height" not in params or "width" not in params:
        return {"ran": False, "reason": "Pipeline.run does not take height/width"}

    out: dict[str, Any] = {}
    got: dict[str, np.ndarray] = {}
    for rung in rungs:
        print(f"  pipeline.run 5952 {rung} ...", flush=True)
        reset_peak()
        t0 = time.perf_counter()
        pipe = None
        try:
            pipe = pipeline.Pipeline(build=build, rung=rung)
            kwargs: dict[str, Any] = {"height": height, "width": width, "steps": steps}
            if "references" in params:
                kwargs["references"] = images
            if "seed" in params:
                kwargs["seed"] = 1234
            if "rung" in params:
                kwargs["rung"] = rung
            images_out = pipe.run(prompt, **kwargs)
            if isinstance(images_out, dict):
                images_out = images_out.get("images")
            images_out = [np.asarray(x) for x in images_out]
            seconds = time.perf_counter() - t0
            peak = peak_bytes()
            row: dict[str, Any] = {
                "ran": True,
                "seconds": seconds,
                "peak_bytes": peak,
                "peak_gib": gib(peak),
                "denoise_peak_bytes": int(getattr(pipe, "last_peak_bytes", 0) or 0),
                "stage_seconds": dict(getattr(pipe, "stage_seconds", {}) or {}),
                "images": len(images_out),
                "image_shape": None if not images_out else list(images_out[0].shape),
                "golden_comparison_applicable": False,
            }
            if images_out:
                got[rung] = images_out[0]
                save_png(images_out[0], out_dir / f"pipeline_5952_{rung}.png")
            out[rung] = row
        except Exception as exc:  # noqa: BLE001
            out[rung] = {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
        finally:
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001
                    pass

    resident = got.get("resident")
    expected_shape = (height, width, 3)
    checks: dict[str, bool] = {}
    for rung in rungs:
        row = out.setdefault(rung, {"ran": False, "reason": "not executed"})
        image = got.get(rung)
        matches = resident is not None and image is not None and byte_identical(resident, image)
        valid_image = (image is not None and image.dtype == np.uint8 and image.ndim == 3
                       and tuple(image.shape) == expected_shape)
        checks[rung] = bool(matches and valid_image)
        row["byte_identical_to_resident"] = bool(matches)
        row["valid_uint8_image"] = bool(valid_image)
        row["pass"] = bool(row.get("ran") and valid_image and matches)
        row["pass_scope"] = "uint8 image byte-identity with resident; no 5952-token golden is available"
        if rung != "resident" and resident is not None and image is not None:
            row["image_vs_resident"] = image_delta(resident, image)
    out["identity"] = {
        "rungs": list(rungs),
        "checks": checks,
        "all_identical_to_resident": bool(resident is not None and all(checks.get(r) for r in rungs)),
        "pass_basis": "all rungs ran, returned HWC uint8 images, and matched resident payload bytes",
    }
    return out


def run_pipeline_only(args) -> dict[str, Any]:
    """Resume only end-to-end rung checks after a partial component sweep."""
    mx = _mx()
    build_path = Path(args.build).expanduser().resolve()
    goldens = Path(args.goldens).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _require(build_path, "MLX build")
    _require(goldens / "manifest.json", "goldens")
    _require(goldens / "arrays" / "z0.npy", "golden z0")
    _require(goldens / "arrays" / "output.npy", "golden output")

    from shutter.families.ideogram4mlx.weights import open_build

    build = open_build(build_path)
    prompt, images, manifest = load_prompt_and_refs(goldens)
    arrays = goldens / "arrays"
    golden = {
        "schedule": np.load(arrays / "schedule.npy"),
        "output": np.load(arrays / "output.npy"),
    }
    z0 = np.load(arrays / "z0.npy")
    steps = int(args.steps)
    height, width = int(manifest["height"]), int(manifest["width"])
    precomputed: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
    gate_path = out_dir.parent / "step3-gate.json"
    gate_image_path = out_dir.parent / "step3_pipeline_resident.png"
    partial_resident_path = out_dir / "pipeline_resident.png"
    if gate_path.is_file() and gate_image_path.is_file():
        gate = json.loads(gate_path.read_text())
        if gate.get("pass") and gate.get("build") == str(build_path):
            from PIL import Image

            gate_image = np.asarray(Image.open(gate_image_path).convert("RGB"), dtype=np.uint8)
            partial_matches = True
            if partial_resident_path.is_file():
                partial_image = np.asarray(
                    Image.open(partial_resident_path).convert("RGB"), dtype=np.uint8)
                partial_matches = byte_identical(gate_image, partial_image)
            if partial_matches and tuple(gate_image.shape) == tuple(golden["output"].shape):
                peak = int(gate["peak_bytes"])
                resident_row = {
                    "ran": True,
                    "seconds": float(gate["wall_seconds_including_pipeline_run_and_text_encoding"]),
                    "peak_bytes": peak,
                    "peak_gib": gate.get("peak_gib", gib(peak)),
                    "denoise_peak_bytes": int(gate.get("denoise_peak_bytes", 0)),
                    "stage_seconds": dict(gate.get("stage_seconds", {})),
                    "images": 1,
                    "latents0": True,
                    "image_shape": list(gate_image.shape),
                    "image_vs_golden": gate.get("golden_comparison"),
                    "golden_comparison_applicable": True,
                    "measurement_source": str(gate_path),
                }
                precomputed["resident"] = (resident_row, gate_image)
    report: dict[str, Any] = {
        "format": "ideogram4mlx-sweep-1",
        "created_utc": now(),
        "report_scope": "pipeline-only continuation; earlier component phases are not repeated",
        "reused_measurements": {
            "resident_3520": next(
                (row["measurement_source"] for row, _ in precomputed.values()
                 if row.get("measurement_source")), None
            ),
            "reason": "Reuse the completed step-3 resident measurement when its saved image matches.",
        },
        "build": str(build_path),
        "build_bits": int(getattr(build, "bits", 0) or 0),
        "build_group_size": int(getattr(build, "group_size", 0) or 0),
        "precision": {
            "text_encoder": "bf16 weights/hidden-state compute; float32 conditioning output",
            "vae": "fp32",
        },
        "goldens": str(goldens),
        "prompt": prompt,
        "height": height,
        "width": width,
        "steps": steps,
        "seed": 1234,
        "case_5952": {
            "width": 1536,
            "height": 992,
            "tokens": 5952,
            "references": len(images),
            "golden_available": False,
            "seed": 1234,
        },
        "validation_level": "final" if steps == len(golden["schedule"]) - 1 else "smoke",
        "execution_path": "shipped shutter.families.ideogram4mlx.pipeline.Pipeline.run",
        "references": [{"path": e["path"], "size": e["size"]} for e in manifest["references"]],
        "mlx": {"version": getattr(mx, "__version__", None), "device": _device_info()},
    }
    t0 = time.perf_counter()
    report["pipeline"] = _run_pipeline(
        build, prompt, images, z0, height, width, steps, golden, out_dir, report,
        rungs=RUNG_IDS, precomputed=precomputed,
    )
    report["pipeline_5952"] = _run_pipeline_5952_rungs(
        build, prompt, images, 992, 1536, steps, out_dir, rungs=RUNG_IDS,
    )
    report["totals"] = {
        "wall_seconds": time.perf_counter() - t0,
        "case_3520_seconds_by_rung": {
            rung: report["pipeline"].get(rung, {}).get("seconds") for rung in RUNG_IDS
        },
        "case_5952_seconds_by_rung": {
            rung: report["pipeline_5952"].get(rung, {}).get("seconds") for rung in RUNG_IDS
        },
        "peak_bytes": max(
            [row.get("peak_bytes", 0) for rows in
             (report["pipeline"], report["pipeline_5952"]) for row in rows.values()
             if isinstance(row, dict) and row.get("ran")] or [0]
        ),
        "pipeline_3520_all_identical_to_resident": (
            report["pipeline"].get("identity", {}).get("all_identical_to_resident", False)
        ),
        "pipeline_5952_all_identical_to_resident": (
            report["pipeline_5952"].get("identity", {}).get("all_identical_to_resident", False)
        ),
    }
    report["totals"]["peak_gib"] = gib(report["totals"]["peak_bytes"])
    return report


def _run_pipeline(build, prompt, images, z0, height, width, steps, golden, out_dir, report,
                  rungs: Sequence[str] = RUNG_IDS,
                  precomputed: Optional[dict[str, tuple[dict[str, Any], np.ndarray]]] = None):
    """Run every requested rung through the shipped pipeline and compare output bytes."""
    if importlib.util.find_spec("shutter.families.ideogram4mlx.pipeline") is None:
        return {"ran": False, "reason": "pipeline.py is not present"}
    try:
        pipeline = importlib.import_module("shutter.families.ideogram4mlx.pipeline")
    except Exception as exc:  # noqa: BLE001 - the report is more useful than a traceback
        return {"ran": False, "reason": f"import failed: {exc}"}
    if not hasattr(pipeline, "Pipeline"):
        return {"ran": False, "reason": "pipeline has no Pipeline class"}
    params = inspect.signature(pipeline.Pipeline.run).parameters
    out: dict[str, Any] = {}
    got: dict[str, np.ndarray] = {}
    precomputed = precomputed or {}
    for rung in rungs:
        if rung in precomputed:
            row, image = precomputed[rung]
            out[rung] = dict(row)
            got[rung] = np.asarray(image)
            print(f"  pipeline.run {rung}: reusing validated step-3 render", flush=True)
            continue
        print(f"  pipeline.run {rung} ...", flush=True)
        reset_peak()
        t0 = time.perf_counter()
        pipe = None
        try:
            pipe = pipeline.Pipeline(build=build, rung=rung)
            kwargs: dict[str, Any] = {}
            for key in ("height", "width"):
                if key in params:
                    kwargs[key] = height if key == "height" else width
            if "references" in params:
                kwargs["references"] = images
            if "seed" in params:
                kwargs["seed"] = 1234
            if "steps" in params:
                kwargs["steps"] = steps
            passed_z0 = False
            for key in ("latents0", "z0", "initial_latents"):
                if key in params:
                    kwargs[key] = _mx().array(z0)[None]
                    passed_z0 = True
                    break
            if "rung" in params:
                kwargs["rung"] = rung
            images_out = pipe.run(prompt, **kwargs)
            if isinstance(images_out, dict):
                images_out = images_out.get("images")
            images_out = [np.asarray(x) for x in images_out]
            seconds = time.perf_counter() - t0
            peak = peak_bytes()
            row: dict[str, Any] = {
                "ran": True, "seconds": seconds, "peak_bytes": peak, "peak_gib": gib(peak),
                "denoise_peak_bytes": int(getattr(pipe, "last_peak_bytes", 0) or 0),
                "stage_seconds": dict(getattr(pipe, "stage_seconds", {}) or {}),
                "images": len(images_out), "latents0": passed_z0,
                "image_shape": None if not images_out else list(images_out[0].shape),
            }
            if images_out:
                got[rung] = images_out[0]
                save_png(images_out[0], out_dir / f"pipeline_{rung}.png")
                if (steps == len(golden["schedule"]) - 1 and passed_z0
                        and tuple(images_out[0].shape) == tuple(golden["output"].shape)):
                    row["image_vs_golden"] = image_delta(images_out[0], golden["output"])
                    row["golden_comparison_applicable"] = True
                else:
                    row["golden_comparison_applicable"] = False
            out[rung] = row
        except Exception as exc:  # noqa: BLE001
            out[rung] = {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
        finally:
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001
                    pass
    resident = got.get("resident")
    checks: dict[str, bool] = {}
    expected_shape = tuple(golden["output"].shape)
    for rung in rungs:
        row = out.setdefault(rung, {"ran": False, "reason": "not executed"})
        image = got.get(rung)
        matches = resident is not None and image is not None and byte_identical(resident, image)
        valid_image = (image is not None and image.dtype == np.uint8 and image.ndim == 3
                       and tuple(image.shape) == expected_shape)
        checks[rung] = bool(matches and valid_image)
        row["byte_identical_to_resident"] = bool(matches)
        row["valid_uint8_image"] = bool(valid_image)
        row["pass"] = bool(row.get("ran") and valid_image and matches)
        row["pass_scope"] = "uint8 image byte-identity with resident; golden similarity is reported separately"
        if rung != "resident" and resident is not None and image is not None:
            row["image_vs_resident"] = image_delta(resident, image)
    out["identity"] = {
        "rungs": list(rungs),
        "checks": checks,
        "all_identical_to_resident": bool(resident is not None and all(checks.get(r) for r in rungs)),
        "pass_basis": "all rungs ran, returned the golden HWC uint8 shape, and matched resident payload bytes",
    }
    return out


def _log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", default=str(DEFAULT_BUILD), help=f"installed MLX build (default {DEFAULT_BUILD})")
    p.add_argument("--goldens", default=str(DEFAULT_GOLDENS), help="golden capture folder")
    p.add_argument("--out", default=str(REPO / "work" / "ideogram4mlx-sweep" / "sweep.json"),
                   help="JSON report path (default under the ignored work/ folder)")
    p.add_argument("--out-dir", default=str(REPO / "work" / "ideogram4mlx-sweep" / "images"),
                   help="PNG output folder")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--stream-window", type=int, default=2, help="blocks held by the streaming rung")
    p.add_argument("--pipeline-only", action="store_true",
                   help="resume only end-to-end rung checks; skip completed component phases")
    p.add_argument("--dry-run", action="store_true", help="check paths and imports; load nothing")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    build = Path(args.build).expanduser()
    goldens = Path(args.goldens).expanduser()

    ready, missing = _core_ready()
    print(f"build:   {build}")
    print(f"goldens: {goldens}")
    print(f"core:    {'ready' if ready else 'missing ' + ', '.join(missing)}")
    if args.dry_run:
        return 0 if ready else 2
    if not ready:
        print("core modules are not merged yet; refusing to run the final sweep", file=sys.stderr)
        return 2

    report = run_pipeline_only(args) if args.pipeline_only else run(args)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nreport: {out}")
    _print_summary(report)
    return 0


def _print_summary(report: dict[str, Any]) -> None:
    if report.get("report_scope") == "pipeline-only continuation; earlier component phases are not repeated":
        print("\nend-to-end Pipeline.run (seconds / peak GiB / pass)")
        for case, label in (("pipeline", "3520 tokens (704x1280)"),
                            ("pipeline_5952", "5952 tokens (1536x992)")):
            rows = report.get(case) or {}
            print(f"  {label}:")
            for rung in RUNG_IDS:
                row = rows.get(rung) or {}
                if row:
                    print(f"    {rung}: {row.get('seconds')} s / {row.get('peak_gib')} GiB / "
                          f"{row.get('pass')}")
        totals = report.get("totals") or {}
        print(f"\nwall {totals.get('wall_seconds', 0):.1f} s, "
              f"max peak {totals.get('peak_gib')} GiB")
        for case in ("pipeline", "pipeline_5952"):
            identity = (report.get(case) or {}).get("identity") or {}
            print(f"{case} rungs byte-identical to resident: "
                  f"{identity.get('all_identical_to_resident', False)}")
        return
    print("\nper-step denoise (seconds)")
    for key in ("case_3520", "case_5952"):
        case = report.get(key) or {}
        res = case.get("resident") or {}
        rows = res.get("per_step_seconds") or case.get("per_step_seconds") or []
        if rows:
            print(f"  {key}: " + " ".join(f"{v:.3f}" for v in rows) +
                  f"  median {np.median(rows):.3f}  total {sum(rows):.2f}")
    res3520 = (report.get("case_3520") or {}).get("resident") or {}
    if res3520:
        print(f"\n3520 resident peak {res3520.get('peak_gib')} GiB, "
              f"decode {res3520.get('decode_seconds', 0):.2f} s, "
              f"image PSNR {res3520.get('image_vs_golden', {}).get('psnr_db')}")
        print(f"  final z vs golden: {res3520.get('final_z_vs_golden')}")
    stream = (report.get("case_3520") or {}).get("stream_tight") or {}
    if stream:
        print(f"stream_tight: peak {stream.get('peak_gib')} GiB, "
              f"byte-identical {stream.get('byte_identical_to_resident')}")
    totals = report.get("totals") or {}
    print(f"\nwall {totals.get('wall_seconds', 0):.1f} s, "
          f"render 3520 {totals.get('render_3520_seconds', 0):.1f} s, "
          f"peak {totals.get('peak_gib')} GiB")
    pipe = report.get("pipeline") or {}
    for rung in RUNG_IDS:
        row = pipe.get(rung) or {}
        if row:
            print(f"pipeline {rung}: ran {row.get('ran')} "
                  f"{row.get('seconds', 0):.1f} s, peak {row.get('peak_gib')} GiB, "
                  f"pass {row.get('pass')}"
                  + (f" ({row.get('reason')})" if row.get("reason") else ""))
    print(f"pipeline rungs byte-identical to resident: "
          f"{(pipe.get('identity') or {}).get('all_identical_to_resident', False)}")


if __name__ == "__main__":
    raise SystemExit(main())
