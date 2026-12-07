#!/usr/bin/env python3
"""Ideogram 4.6 worker: one request in, JSON progress lines and PNGs out.

This file runs in the *model* venv (the one with torch), never in Shuttrr's
venv. It is started by bridge.run_worker with:

    /path/to/ideogram4-venv/bin/python worker.py  < request.json

It writes one JSON object per line to stdout:

    {"event": "probe", ...}                 torch/MPS facts, before any weights load
    {"event": "stage", "stage": "loading", "done": 0, "total": 1}
    {"event": "stage", "stage": "sampling", "done": 4, "total": 12}
    {"event": "stage", "stage": "decoding", "done": 1, "total": 1}
    {"event": "result", "outputs": [...], ...}
    {"event": "error", "kind": "mps_oom", "message": "...", "hint": "..."}

stderr is for diagnostics only; the parent keeps its tail for failures.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

# worker.py -> ideogram -> families -> shutter -> repo root; vendor -> import ideogram4
REPO_ROOT = Path(__file__).resolve().parents[3]
VENDOR = Path(__file__).resolve().parent / "vendor"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(VENDOR))

from shutter.families.ideogram import protocol as P  # noqa: E402  (stdlib only)

# Also when this file is run by hand: the checkpoint is local, so never reach for the Hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def emit(data: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(data, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _error(message: str, *, kind: str = "error", hint: str = "", code: int = 1) -> int:
    payload = {"event": "error", "kind": kind, "message": message}
    if hint:
        payload["hint"] = hint
    emit(payload)
    return code


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _open_references(paths: list[str]) -> list[Any]:
    from PIL import Image, ImageOps

    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(ImageOps.exif_transpose(image).convert("RGB"))
    return images


def _probe(torch) -> dict[str, Any]:
    info: dict[str, Any] = {
        "event": "probe",
        "torch": getattr(torch, "__version__", ""),
        "python": sys.version.split()[0],
        "mps_built": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built()),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
    }
    try:
        import transformers
        info["transformers"] = getattr(transformers, "__version__", "")
    except Exception:
        pass
    for key, fn in (("recommended_max_memory", getattr(torch.mps, "recommended_max_memory", None)),
                    ("driver_allocated_memory", getattr(torch.mps, "driver_allocated_memory", None)),
                    ("current_allocated_memory", getattr(torch.mps, "current_allocated_memory", None))):
        if callable(fn):
            try:
                info[key] = int(fn())
            except Exception:
                pass
    return info


def main() -> int:
    try:
        request = json.load(sys.stdin)
    except Exception as e:
        return _error(f"could not read the worker request: {e}")

    action = str(request.get("action") or "generate")
    try:
        import torch
    except Exception as e:
        return _error(
            f"this Python cannot import torch ({type(e).__name__}: {e})",
            hint="Point the model's `python` option or SHUTTER_IDEOGRAM_PYTHON at the "
                 "Ideogram venv, e.g. ~/Models/ideogram4-venv/bin/python.",
        )

    probe = _probe(torch)
    emit(probe)
    if action == "probe":
        emit({"event": "result", "mps": probe.get("mps_available"),
              "recommended_max_memory": probe.get("recommended_max_memory")})
        return 0

    if not probe.get("mps_available"):
        return _error(
            "MPS is not available in this Python (Ideogram 4.6 runs on an Apple-silicon GPU)",
            hint="Use the arm64 venv on the Mac that will render; CPU/float64 would be unusably slow.",
        )

    magic = request.get("magic_prompt")
    if magic is None:
        magic = False
    if _truthy(magic):
        return _error(
            "magic-prompt expansion is not wired into this Shuttrr port",
            hint="Send magic_prompt=false (the default) or use the CLI's --no-magic-prompt. "
                 "The reference --no-magic-prompt path needs no API key and is what the "
                 "verified runs used.",
            code=2,
        )

    prompt = str(request.get("prompt") or "").strip()
    if not prompt:
        return _error("prompt is empty", code=2)

    weights = Path(str(request.get("weights") or "")).expanduser()
    if not weights.is_dir():
        return _error(
            f"Ideogram weights folder not found: {weights}",
            hint="Set the model's `dir` to the local diffusers-layout checkpoint "
                 "(transformer/, text_encoder/, vae/, tokenizer/). Shuttrr never downloads "
                 "weights for this adapter.",
            code=2,
        )

    outputs = [Path(str(p)).expanduser() for p in (request.get("outputs") or [])]
    if not outputs:
        return _error("no output paths were given", code=2)
    seeds = [int(s) for s in (request.get("seeds") or [])]
    if len(seeds) != len(outputs):
        return _error("seeds and outputs must have the same length", code=2)
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    reference_paths = [str(p) for p in (request.get("references") or [])]
    try:
        references = _open_references(reference_paths)
    except Exception as e:
        return _error(f"could not read a reference picture: {e}", code=2)

    chunk = request.get("attention_chunk")
    chunk = P.DEFAULT_ATTENTION_CHUNK if chunk is None else int(chunk)
    os.environ["SHUTTER_IDEOGRAM_ATTENTION_CHUNK"] = str(chunk)
    # The vendored package reads the env var at import, so import it only after this.
    from ideogram4 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig, check_sizes

    width = request.get("width")
    height = request.get("height")
    width = int(width) if width is not None else None
    height = int(height) if height is not None else None
    # An edit with no explicit size is generated at the reference's snapped size
    # and returned at the reference's exact size. Passing no size lets the
    # pipeline do that final resize (and makes its snapback size check work).
    if bool(request.get("size_from_reference", False)):
        width = height = None
    try:
        check_size = check_sizes(
            [references] if references else None,
            height=height,
            width=width,
            config=Ideogram4_6PipelineConfig(weights_repo=str(weights)),
        )
        # Keep the model's own (width, height) for the result; pipeline snaps the same way.
        out_w, out_h = check_size
    except Exception as e:
        return _error(f"invalid size: {e}", code=2)

    steps = int(request.get("steps") or P.DEFAULT_STEPS)
    mu = float(request.get("mu", P.DEFAULT_MU))
    std = float(request.get("std", P.DEFAULT_STD))
    alpha = float(request.get("alpha", P.DEFAULT_ALPHA))
    snapback = bool(request.get("snapback", True))
    free_text_encoder = bool(request.get("free_text_encoder", True))
    count = len(outputs)

    peak = 0
    current = 0

    def sample_peak() -> None:
        nonlocal peak, current
        try:
            current = int(torch.mps.driver_allocated_memory())
            peak = max(peak, current)
        except Exception:
            pass

    emit({"event": "stage", "stage": "loading", "done": 0, "total": 1})
    t_load = time.monotonic()
    try:
        pipe = Ideogram4_6Pipeline.from_pretrained(
            config=Ideogram4_6PipelineConfig(weights_repo=str(weights)),
            device=str(request.get("device") or "mps"),
            dtype=torch.bfloat16,
        )
    except Exception as e:
        detail = traceback.format_exc()
        print(detail, file=sys.stderr)
        low = str(e).lower()
        if "out of memory" in low or "mps backend out of memory" in low:
            return _error(
                f"MPS ran out of memory while loading Ideogram 4.6: {e}",
                kind="mps_oom",
                hint="Another model is probably resident. Wait for it to finish, close "
                     "other GPU apps, or run a smaller output size.",
                code=3,
            )
        return _error(
            f"could not load Ideogram 4.6 from {weights}: {type(e).__name__}: {e}",
            hint="Check that the folder is the full diffusers-layout 4.6 dev checkpoint "
                 "(all transformer shards, text_encoder, vae and tokenizer present).",
        )
    load_s = time.monotonic() - t_load
    sample_peak()
    emit({"event": "stage", "stage": "loading", "done": 1, "total": 1})
    emit({"event": "loaded", "seconds": round(load_s, 1), "mps_bytes": current})

    t_generate = time.monotonic()
    sample_start = t_generate
    decode_start: Optional[float] = None
    last_image = -1

    def on_progress(stage: str, done: int, total: int) -> None:
        nonlocal decode_start, last_image
        if stage == "decoding" and decode_start is None and done >= 0:
            decode_start = time.monotonic()
        image_index = 0
        if stage == "sampling" and total > 0:
            image_index = min(count, int(done * count / total)) if done < total else count
        emit({"event": "stage", "stage": stage, "done": int(done), "total": int(total),
              "image": min(count, image_index)})
        sample_peak()

    try:
        images = pipe(
            prompt,
            reference_images=[references] if references else None,
            height=height,
            width=width,
            num_steps=steps,
            mu=mu,
            std=std,
            alpha=alpha,
            seed=seeds[0] if seeds else None,
            num_images=count,
            raise_on_caption_issues=bool(request.get("raise_on_caption_issues", True)),
            snapback=snapback,
            free_text_encoder=free_text_encoder,
            on_progress=on_progress,
        )
    except Exception as e:
        detail = traceback.format_exc()
        print(detail, file=sys.stderr)
        low = str(e).lower()
        oom = "out of memory" in low or "mps backend out of memory" in low
        if oom:
            sample_peak()
            return _error(
                f"MPS ran out of memory during Ideogram 4.6 at {out_w}x{out_h}: {e}",
                kind="mps_oom",
                hint=(
                    "The decoder is the peak stage. Lower the output size (for example "
                    "1024x1536), keep SHUTTER_IDEOGRAM_ATTENTION_CHUNK at 1024 or lower it, "
                    "or wait until the other render has finished. The child process is "
                    "stopped; Shuttrr itself keeps running."
                ),
                code=3,
            )
        return _error(f"Ideogram 4.6 failed: {type(e).__name__}: {e}")

    generate_s = time.monotonic() - t_generate
    decode_s = (time.monotonic() - decode_start) if decode_start else 0.0
    sampling_s = max(0.0, generate_s - decode_s)
    sample_peak()

    if len(images) != count:
        return _error(f"the model returned {len(images)} image(s) for {count} output(s)")

    saved = []
    t_save = time.monotonic()
    for i, (image, path) in enumerate(zip(images, outputs)):
        emit({"event": "stage", "stage": "saving", "done": i, "total": count})
        image.convert("RGB").save(path, format="PNG")
        saved.append({"path": str(path), "width": int(image.width), "height": int(image.height),
                      "seed": seeds[i], "bytes": path.stat().st_size})
    emit({"event": "stage", "stage": "saving", "done": count, "total": count})
    save_s = time.monotonic() - t_save
    total_s = load_s + generate_s + save_s
    sample_peak()

    emit({
        "event": "result",
        "outputs": [row["path"] for row in saved],
        "images": saved,
        "width": saved[0]["width"] if saved else out_w,
        "height": saved[0]["height"] if saved else out_h,
        "steps": steps,
        "seeds": seeds,
        "count": count,
        "snapback": snapback,
        "magic_prompt": False,
        "references": len(references),
        "attention_chunk": chunk,
        "free_text_encoder": free_text_encoder,
        "seconds": round(total_s, 1),
        "load_seconds": round(load_s, 1),
        "sampling_seconds": round(sampling_s, 1),
        "decode_seconds": round(decode_s, 1),
        "save_seconds": round(save_s, 1),
        "mps_peak_bytes": int(peak),
        "mps_current_bytes": int(current),
        "mps_recommended_max_memory": probe.get("recommended_max_memory"),
        "torch": probe.get("torch"),
        "device": str(request.get("device") or "mps"),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
