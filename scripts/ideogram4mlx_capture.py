#!/usr/bin/env python3
"""Capture the torch reference goldens for the Ideogram 4.6 MLX port.

Run this with the torch reference environment, not the repo's `.venv`:

    gpu.sh /Users/sarthakrawool/Models/ideogram4-venv/bin/python \
        scripts/ideogram4mlx_capture.py

One reference run: fixed prompt, two reference images, 704x1280, seed 1234,
magic prompt off, snapback off. It writes the initial noise, the text taps, the
reference latents, the packed inputs, selected DiT block tensors (first, middle,
last) plus per-block summaries for every block and step, the velocity and latent
after every sampler step, the decoder input/output, and the final image under
``tests/ideogram4mlx/goldens/ref2_704x1280_seed1234``.

Tensors are saved as float32 ``.npy`` (bf16 has no numpy dtype; fp32 keeps the
comparison exact). The DiT block tensors are ``(1, L, 4608)`` and dominate the
size, ~730 MB of the ~1 GB total.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
VENDOR = REPO / "shutter" / "families" / "ideogram" / "vendor"
# The vendored copy is the source of truth; the venv also has an editable install
# of the same package that must not win the import.
sys.path.insert(0, str(VENDOR))

from ideogram4 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig  # noqa: E402
from ideogram4.constants import (  # noqa: E402
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    QWEN3_VL_ACTIVATION_LAYERS,
)
from ideogram4.scheduler import (  # noqa: E402
    get_schedule_for_resolution,
    make_step_intervals,
)
import ideogram4.pipeline_ideogram4_6 as pl  # noqa: E402

# ---- the fixed capture case -------------------------------------------------

PROMPT = (
    "A woman with curly hair in a blue jacket stands on a sunlit porch holding a "
    "baby wrapped in a white blanket, photographed on 50mm film, soft window "
    "light, fine grain."
)
REF_PATHS = [
    Path(
        "/Users/sarthakrawool/Documents/Agency/products/restorebunny/reels/"
        "2026-12-08-the-last-print-fl2va/refs/mara_sheet.png"
    ),
    Path(
        "/Users/sarthakrawool/Documents/Agency/products/restorebunny/reels/"
        "2026-12-08-the-last-print-fl2va/refs/prop_restored.png"
    ),
]
WEIGHTS = Path("/Users/sarthakrawool/Models/ideogram-4.6-dev")
DEFAULT_OUT = REPO / "tests" / "ideogram4mlx" / "goldens" / "ref2_704x1280_seed1234"
SEED = 1234
HEIGHT, WIDTH = 1280, 704
STEPS = 12
BLOCK_DUMPS = (0, 16, 33)
MAX_TEXT_TOKENS = 2048


# ---- helpers ----------------------------------------------------------------


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def tensor_bytes(path: Path, sha: bool = True) -> dict[str, Any]:
    h = hashlib.sha256()
    n = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            n += len(chunk)
            if sha:
                h.update(chunk)
    return {"bytes": n, "sha256": h.hexdigest() if sha else None}


def save_array(path: Path, name: str, array: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(array)
    np.save(path / name, arr, allow_pickle=False)
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "bytes": int(arr.nbytes),
        "file": name,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


class MemoryPoller:
    """Sample the MPS driver footprint so intra-stage peaks are visible."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.peak = 0
        self.phase = "idle"
        self.peaks: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                value = torch.mps.driver_allocated_memory()
            except Exception:
                return
            self.peak = max(self.peak, value)
            self.peaks[self.phase] = max(self.peaks.get(self.phase, 0), value)
            self._stop.wait(0.02)

    def start(self) -> None:
        if not self.enabled:
            return
        torch.mps.synchronize()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2)
            self._thread = None
        if self.enabled:
            torch.mps.synchronize()
            value = torch.mps.driver_allocated_memory()
            self.peak = max(self.peak, value)
            self.peaks[self.phase] = max(self.peaks.get(self.phase, 0), value)


def mps_mark() -> dict[str, int]:
    if not torch.backends.mps.is_available():
        return {}
    torch.mps.synchronize()
    return {
        "driver_allocated": int(torch.mps.driver_allocated_memory()),
        "current_allocated": int(torch.mps.current_allocated_memory()),
        "recommended_max": int(torch.mps.recommended_max_memory()),
    }


def block_summary(t: torch.Tensor, cond_len: int) -> dict[str, Any]:
    """Small deterministic summary of a block's image-token rows."""
    x = t.detach()[:, cond_len:, :].float()
    flat = x.reshape(-1)
    head = x[:2].cpu().numpy().tobytes()
    sample = flat[:: max(1, flat.numel() // 8)][:8]
    return {
        "shape": list(x.shape),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "max": float(x.max()),
        "absmax": float(x.abs().max()),
        "l2": float(torch.linalg.vector_norm(x)),
        "sum": float(x.sum()),
        "sumsq": float((x * x).sum()),
        "sample": [float(v) for v in sample.cpu().tolist()],
        "checksum": hashlib.sha256(head).hexdigest()[:16],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    # The transformer hooks receive a positional-args tuple named ``args`` too, so
    # keep the sampler length under a name of its own.
    steps_total = args.steps

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("arrays", "images"):
        (out / sub).mkdir(exist_ok=True)

    device = torch.device(args.device)
    if device.type != "mps":
        raise SystemExit("this capture expects --device mps (the torch reference target)")

    dtype = torch.bfloat16
    timings: dict[str, float] = {}
    memory: dict[str, Any] = {"stage_marks": {}, "notes": []}
    files: dict[str, dict[str, Any]] = {}
    state: dict[str, Any] = {"cond_len": None, "step": -1, "text_tokens": None}

    # Reconstruct the schedule the pipeline will use, for step bookkeeping.
    schedule = get_schedule_for_resolution(
        (args.height, args.width), known_mean=1.25, std=2.25, alpha=0.25
    )
    intervals = make_step_intervals(args.steps)
    schedule_values = [
        float(schedule(intervals[i].unsqueeze(0)).item())
        for i in range(args.steps + 1)
    ]
    files["arrays/schedule.npy"] = save_array(
        out / "arrays", "schedule.npy", np.asarray(schedule_values, dtype=np.float32)
    )

    # ---- loading, timed per component ---------------------------------------

    poller = MemoryPoller(enabled=torch.backends.mps.is_available())
    poller.set_phase("load")
    poller.start()

    load_times: dict[str, float] = {}

    def timed(name: str, fn):
        def wrapper(*a, **kw):
            t0 = time.perf_counter()
            result = fn(*a, **kw)
            torch.mps.synchronize()
            load_times[name] = time.perf_counter() - t0
            memory["stage_marks"][f"load_{name}"] = mps_mark()
            gc.collect()
            torch.mps.empty_cache()
            return result

        return wrapper

    orig_build = pl._build_transformer
    orig_text = pl._load_qwen3_vl
    orig_vae = pl._load_autoencoder
    pl._build_transformer = timed("transformer", orig_build)
    pl._load_qwen3_vl = timed("text_encoder", orig_text)
    pl._load_autoencoder = timed("vae", orig_vae)

    print(f"[{now()}] loading pipeline from {args.weights}", file=sys.stderr, flush=True)
    t_load = time.perf_counter()
    pipe = Ideogram4_6Pipeline.from_pretrained(
        config=Ideogram4_6PipelineConfig(weights_repo=str(args.weights)),
        device=device,
        dtype=dtype,
    )
    torch.mps.synchronize()
    timings["load_total"] = time.perf_counter() - t_load
    timings.update({f"load_{k}": v for k, v in load_times.items()})
    memory["stage_marks"]["loaded"] = mps_mark()
    poller.set_phase("idle")
    print(f"[{now()}] loaded in {timings['load_total']:.1f}s {load_times}", file=sys.stderr, flush=True)

    refs = [Image.open(p).convert("RGB") for p in REF_PATHS]
    for i, (path, image) in enumerate(zip(REF_PATHS, refs)):
        image.save(out / "images" / f"ref_{i:02d}.png")

    # Token ids exactly as the pipeline builds them (images present -> no
    # assistant generation prompt).
    token_ids, num_text = pipe._tokenize(PROMPT, add_generation_prompt=False)
    assert num_text <= MAX_TEXT_TOKENS
    state["text_tokens"] = num_text
    token_ids_np = token_ids.cpu().numpy().astype(np.int32)
    files["arrays/text_token_ids.npy"] = save_array(
        out / "arrays", "text_token_ids.npy", token_ids_np
    )
    print(
        f"[{now()}] prompt tokens {num_text}, refs {[im.size for im in refs]}",
        file=sys.stderr,
        flush=True,
    )

    # ---- capture state ------------------------------------------------------

    cap: dict[str, Any] = {
        "text_features": None,
        "text_normed": None,
        "text_projected": None,
        "ref_tokens": None,
        "ref_grids": None,
        "ref_moments": [],
        "packed": None,
        "rope": None,
        "t_embedding": None,
        "adaln_input": None,
        "adaln_mod": None,
        "block_in": {},
        "block_out": {},
        "block_summaries": [],
        "steps": [],
        "decoder_in": None,
        "decoder_out": None,
        "decode_z": None,
    }
    hooks: list[Any] = []
    step_clock: dict[str, float] = {}

    def hook(module, fn):
        handle = module.register_forward_hook(fn)
        hooks.append(handle)
        return handle

    def pre_hook(module, fn):
        handle = module.register_forward_pre_hook(fn, with_kwargs=True)
        hooks.append(handle)
        return handle

    # Text tower output: keep only the real text rows.
    orig_encode_text = pipe._encode_text

    def encode_text(token_ids, text_position_ids, indicator):
        t0 = time.perf_counter()
        poller.set_phase("text_encode")
        result = orig_encode_text(token_ids, text_position_ids, indicator)
        torch.mps.synchronize()
        timings["text_encode"] = time.perf_counter() - t0
        memory["stage_marks"]["text_encoded"] = mps_mark()
        poller.set_phase("idle")
        text = result[0, :num_text].float().cpu().numpy()
        cap["text_features"] = text
        return result

    pipe._encode_text = encode_text  # type: ignore[method-assign]

    # Reference tokens, grids, and per-image encoder moments.
    orig_encode_refs = pipe._encode_reference_images

    def encode_refs(images):
        t0 = time.perf_counter()
        poller.set_phase("ref_encode")
        tokens, grids = orig_encode_refs(images)
        torch.mps.synchronize()
        timings["ref_encode"] = time.perf_counter() - t0
        memory["stage_marks"]["refs_encoded"] = mps_mark()
        poller.set_phase("idle")
        cap["ref_tokens"] = to_np(tokens)
        cap["ref_grids"] = [list(map(int, g)) for g in grids]
        return tokens, grids

    pipe._encode_reference_images = encode_refs  # type: ignore[method-assign]

    def encoder_hook(module, inp, output):
        cap["ref_moments"].append(to_np(output[0]))

    hook(pipe.autoencoder.encoder, encoder_hook)

    # Packed sequence metadata.
    orig_build_inputs = pipe._build_inputs

    def build_inputs(prompts, reference_images, height, width):
        result = orig_build_inputs(prompts, reference_images, height, width)
        cond_len = int(result["cond_len"])
        state["cond_len"] = cond_len
        num_ref = int(result["indicator"].eq(INPUT_IMAGE_LATENT_INDICATOR).sum())
        cap["packed"] = {
            "token_ids": result["token_ids"][0].cpu().numpy().astype(np.int32),
            "position_ids": result["position_ids"][0].cpu().numpy().astype(np.int32),
            "text_position_ids": result["text_position_ids"][0].cpu().numpy().astype(np.int32),
            "segment_ids": result["segment_ids"][0].cpu().numpy().astype(np.int32),
            "indicator": result["indicator"][0].cpu().numpy().astype(np.int32),
            "ref_latents": to_np(
                result["ref_latents"][0, cond_len - num_ref : cond_len]
            ),
            "cond_len": cond_len,
            "grid_h": int(result["grid_h"]),
            "grid_w": int(result["grid_w"]),
            "num_image_tokens": int(result["num_image_tokens"]),
        }
        return result

    pipe._build_inputs = build_inputs  # type: ignore[method-assign]

    transformer = pipe.conditional_transformer

    # Norm/proj of the LLM features: once is enough (identical every step).
    def norm_hook(module, inp, output):
        if state["step"] == 0 and cap["text_normed"] is None:
            cap["text_normed"] = to_np(output[0, :num_text])

    def proj_hook(module, inp, output):
        if state["step"] == 0 and cap["text_projected"] is None:
            cap["text_projected"] = to_np(output[0, :num_text])

    hook(transformer.llm_cond_norm, norm_hook)
    hook(transformer.llm_cond_proj, proj_hook)

    # MRoPE cos/sin once.
    def rope_hook(module, inp, output):
        if state["step"] == 0 and cap["rope"] is None:
            cos, sin = output
            cap["rope"] = (to_np(cos[0]), to_np(sin[0]))

    hook(transformer.rotary_emb, rope_hook)

    # Time embedding and per-block adaln inputs.
    def t_hook(module, inp, output):
        if state["step"] == 0 and cap["t_embedding"] is None:
            cap["t_embedding"] = to_np(output[0])

    hook(transformer.t_embedding, t_hook)

    def block0_pre(module, args, kwargs):
        if state["step"] == 0 and cap["adaln_input"] is None:
            cap["adaln_input"] = to_np(kwargs["adaln_input"][0])

    def block0_mod(module, inp, output):
        if state["step"] == 0 and cap["adaln_mod"] is None:
            cap["adaln_mod"] = to_np(output[0])

    pre_hook(transformer.layers[0], block0_pre)
    hook(transformer.layers[0].adaln_modulation, block0_mod)

    # One pre/post pair per block for all steps; full tensors only for
    # BLOCK_DUMPS at step 0.
    for idx, block in enumerate(transformer.layers):

        def make_pre(i):
            def fn(module, args, kwargs):
                x = args[0]
                cond_len = state["cond_len"]
                assert cond_len is not None
                entry = {"block": i, "step": state["step"]}
                entry["in"] = block_summary(x, cond_len)
                cap["block_summaries"].append(entry)
                if state["step"] == 0 and i in BLOCK_DUMPS:
                    cap["block_in"][i] = to_np(x)
            return fn

        def make_post(i):
            def fn(module, args, output):
                cond_len = state["cond_len"]
                assert cond_len is not None
                for entry in reversed(cap["block_summaries"]):
                    if entry["block"] == i and entry["step"] == state["step"]:
                        entry["out"] = block_summary(output, cond_len)
                        break
                if state["step"] == 0 and i in BLOCK_DUMPS:
                    cap["block_out"][i] = to_np(output)
            return fn

        pre_hook(block, make_pre(idx))
        hook(block, make_post(idx))

    # Transformer call: step index, input z, t, output velocity, timing.
    def tf_pre(module, args, kwargs):
        state["step"] += 1
        idx = state["step"]
        poller.set_phase("sampling")
        cond_len = state["cond_len"]
        assert cond_len is not None
        z = kwargs["x"][:, cond_len:]
        step = {
            "index": idx,
            "t": float(kwargs["t"][0].item()),
            "z_in": to_np(z[0]),
        }
        cap["steps"].append(step)
        step_clock["t0"] = time.perf_counter()

    def tf_post(module, args, output):
        idx = state["step"]
        cond_len = state["cond_len"]
        assert cond_len is not None
        v = output[:, cond_len:]
        torch.mps.synchronize()
        elapsed = time.perf_counter() - step_clock["t0"]
        step = cap["steps"][idx]
        step["seconds"] = elapsed
        step["v"] = to_np(v[0])
        # The loop runs i = steps-1 .. 0: t = schedule[i+1], s = schedule[i].
        step["s"] = float(schedule_values[steps_total - 1 - idx])
        step["z_out"] = (
            step["z_in"] + step["v"] * np.float32(step["s"] - step["t"])
        ).astype(np.float32)
        memory["stage_marks"][f"step_{idx:02d}"] = mps_mark()

    pre_hook(transformer, tf_pre)
    hook(transformer, tf_post)

    # Decoder input and output.
    def decoder_pre(module, args, kwargs):
        cap["decoder_in"] = to_np(args[0][0])

    def decoder_out(module, inp, output):
        cap["decoder_out"] = to_np(output[0])

    pre_hook(pipe.autoencoder.decoder, decoder_pre)
    hook(pipe.autoencoder.decoder, decoder_out)

    # Final normalised latent handed to the decoder.
    orig_decode = pipe._decode

    def decode(z, *, grid_h, grid_w):
        cap["decode_z"] = to_np(z[0])
        t0 = time.perf_counter()
        poller.set_phase("decode")
        images = orig_decode(z, grid_h=grid_h, grid_w=grid_w)
        torch.mps.synchronize()
        timings["decode"] = time.perf_counter() - t0
        memory["stage_marks"]["decoded"] = mps_mark()
        poller.set_phase("idle")
        return images

    pipe._decode = decode  # type: ignore[method-assign]

    # ---- the reference run --------------------------------------------------

    t_run = time.perf_counter()
    print(f"[{now()}] generating", file=sys.stderr, flush=True)
    images = pipe(
        PROMPT,
        reference_images=[refs],
        height=args.height,
        width=args.width,
        num_steps=args.steps,
        mu=1.25,
        std=2.25,
        alpha=0.25,
        seed=args.seed,
        snapback=False,
        free_text_encoder=True,
        release_sampling_modules=True,
        on_progress=lambda stage, done, total: print(
            f"[{now()}] {stage} {done}/{total}", file=sys.stderr, flush=True
        ),
    )
    torch.mps.synchronize()
    timings["run_total"] = time.perf_counter() - t_run
    poller.stop()
    memory["peak_driver_allocated"] = int(poller.peak)
    memory["peak_driver_by_phase"] = {
        k: int(v) for k, v in sorted(poller.peaks.items())
    }
    memory["stage_marks"]["finished"] = mps_mark()
    assert len(images) == 1
    images[0].save(out / "images" / "output.png")
    for h in hooks:
        h.remove()

    timings["total"] = timings["load_total"] + timings["run_total"]
    print(
        f"[{now()}] done: {timings['run_total']:.1f}s run, "
        f"peak {poller.peak / 1024**3:.2f} GiB",
        file=sys.stderr,
        flush=True,
    )

    # ---- write arrays -------------------------------------------------------

    def put(name: str, array: np.ndarray) -> None:
        files[f"arrays/{name}"] = save_array(out / "arrays", name, array)

    assert cap["text_features"] is not None
    assert cap["ref_tokens"] is not None
    assert cap["packed"] is not None

    put("text_features.npy", cap["text_features"])
    if cap["text_normed"] is not None:
        put("text_llm_normed.npy", cap["text_normed"])
    if cap["text_projected"] is not None:
        put("text_llm_projected.npy", cap["text_projected"])

    for i, moments in enumerate(cap["ref_moments"]):
        put(f"ref_{i:02d}_moments.npy", moments)
    put("ref_tokens.npy", cap["ref_tokens"])
    grids = cap["ref_grids"]
    (out / "arrays" / "ref_grids.json").write_text(json.dumps(grids))
    files["arrays/ref_grids.json"] = {
        "bytes": (out / "arrays" / "ref_grids.json").stat().st_size,
        "sha256": sha256_file(out / "arrays" / "ref_grids.json"),
    }

    packed = cap["packed"]
    put("packed_token_ids.npy", packed["token_ids"])
    put("packed_position_ids.npy", packed["position_ids"])
    put("packed_segment_ids.npy", packed["segment_ids"])
    put("packed_indicator.npy", packed["indicator"])
    put("packed_ref_latents.npy", packed["ref_latents"])
    ref_mask = packed["indicator"] == INPUT_IMAGE_LATENT_INDICATOR
    put("ref_position_ids.npy", packed["position_ids"][ref_mask])

    if cap["rope"] is not None:
        put("rope_cos.npy", cap["rope"][0])
        put("rope_sin.npy", cap["rope"][1])
    if cap["t_embedding"] is not None:
        put("t_embedding.npy", cap["t_embedding"])
    if cap["adaln_input"] is not None:
        put("adaln_input.npy", cap["adaln_input"])
    if cap["adaln_mod"] is not None:
        put("adaln_mod.npy", cap["adaln_mod"])

    for i in BLOCK_DUMPS:
        if i in cap["block_in"]:
            put(f"block_{i:02d}_in.npy", cap["block_in"][i])
            put(f"block_{i:02d}_out.npy", cap["block_out"][i])

    put("z0.npy", cap["steps"][0]["z_in"])
    for step in cap["steps"]:
        idx = step["index"]
        put(f"step_{idx:02d}_z_in.npy", step["z_in"])
        put(f"step_{idx:02d}_v.npy", step["v"])
        put(f"step_{idx:02d}_z_out.npy", step["z_out"])
    put("z_final.npy", cap["steps"][-1]["z_out"])

    if cap["decoder_in"] is not None:
        put("decoder_in.npy", cap["decoder_in"])
    if cap["decoder_out"] is not None:
        put("decoder_out.npy", cap["decoder_out"])
    if cap["decode_z"] is not None:
        put("predecode_z.npy", cap["decode_z"])
    put("output.npy", np.asarray(images[0]))

    block_summaries = {
        "note": (
            "Stats and checksums are over the output-image token rows "
            "(x[:, cond_len:, :]) of each block, for every step. checksum is the "
            "first 16 hex chars of sha256 over the fp32 bytes of those image-token "
            "rows (the hook tensor is batched, so x[:2] keeps the whole batch)."
        ),
        "entries": cap["block_summaries"],
    }
    summary_path = out / "arrays" / "block_summaries.json"
    summary_path.write_text(json.dumps(block_summaries, separators=(",", ":")))
    files["arrays/block_summaries.json"] = {
        "bytes": summary_path.stat().st_size,
        "sha256": sha256_file(summary_path),
    }

    step_meta = [
        {
            "index": s["index"],
            "t": s["t"],
            "s": s["s"],
            "seconds": s["seconds"],
        }
        for s in cap["steps"]
    ]
    files["arrays/step_meta.json"] = {
        "bytes": 0,
        "sha256": None,
    }
    (out / "arrays" / "step_meta.json").write_text(json.dumps(step_meta, indent=1))
    files["arrays/step_meta.json"] = {
        "bytes": (out / "arrays" / "step_meta.json").stat().st_size,
        "sha256": sha256_file(out / "arrays" / "step_meta.json"),
    }

    # ---- manifest -----------------------------------------------------------

    for path in sorted(out.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        rel = path.relative_to(out).as_posix()
        if rel in files:
            files[rel].update(tensor_bytes(path))
        else:
            files[rel] = tensor_bytes(path)

    ref_pixels_per_token = int(pipe._reference_pixels_per_side)

    manifest = {
        "format": "ideogram4mlx-goldens-1",
        "created_utc": now(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "numpy": np.__version__,
        "device": str(device),
        "dtype": "bfloat16",
        "weights": str(args.weights),
        "prompt": PROMPT,
        "chat_template": "<|im_start|>user\\n{prompt}<|im_end|>\\n",
        "add_generation_prompt": False,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "num_steps": args.steps,
        "sampler": {"preset": "V4_6_TURBO_12", "mu": 1.25, "std": 2.25, "alpha": 0.25},
        "schedule": [float(v) for v in schedule_values],
        "step_meta": step_meta,
        "references": [
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "size": list(image.size),
                "snapped_size": [
                    int(grids[i][1] * ref_pixels_per_token),
                    int(grids[i][0] * ref_pixels_per_token),
                ],
                "token_grid": [int(grids[i][0]), int(grids[i][1])],
            }
            for i, (path, image) in enumerate(zip(REF_PATHS, refs))
        ],
        "counts": {
            "text_tokens": int(num_text),
            "ref_tokens": int(cap["ref_tokens"].shape[0]),
            "image_tokens": int(packed["num_image_tokens"]),
            "cond_len": int(packed["cond_len"]),
            "seq_len": int(packed["token_ids"].shape[0]),
            "grid_h": int(packed["grid_h"]),
            "grid_w": int(packed["grid_w"]),
            "block_dumps": list(BLOCK_DUMPS),
        },
        "taps": list(QWEN3_VL_ACTIVATION_LAYERS),
        "indicators": {
            "padding": -1,
            "output_image": OUTPUT_IMAGE_INDICATOR,
            "llm_token": LLM_TOKEN_INDICATOR,
            "reference_latent": INPUT_IMAGE_LATENT_INDICATOR,
            "image_position_offset": IMAGE_POSITION_OFFSET,
        },
        "timings": timings,
        "memory": memory,
        "files": files,
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "notes": [
            "Tensors are float32 numpy; the model ran bfloat16.",
            "z0 was sampled by torch on MPS and is saved verbatim; MLX must load it "
            "instead of reproducing torch's generator.",
            "The reference runs the text encoder over the whole packed sequence "
            "(L rows) with an attention mask of LLM positions; text rows are "
            "identical to a causal run over the text prefix alone.",
        ],
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(
        f"[{now()}] wrote {manifest['total_bytes'] / 1024**3:.2f} GiB to {out}",
        file=sys.stderr,
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
