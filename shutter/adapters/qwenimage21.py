"""Qwen-Image-2.1 (text to image and reference editing) through mflux, on MLX.

Configure a model with the folder of the mflux-community Q4 conversion
(``mflux-community/qwen-image-2-1-mflux-q4``, the catalog's ``qwen-image-2.1-q4``):

    "models": {"qwen-image-2.1-q4": {
        "adapter": "qwen-image-21",
        "dir": "~/.shutter/models/Qwen-Image-2.1-mflux-q4"}}

The bundle is MLX affine 4-bit across the text encoder (Qwen3-VL), the DiT and the VAE, and runs
with stock mflux 0.24.0. Shuttrr runs it as two mflux commands, one per mode:

* text to image: ``mflux-generate-qwen-2.1``
* reference editing: ``mflux-generate-qwen-2.1-edit`` (``--image-paths``: the first picture is
  the edit target, the rest are ordered references; up to 10)

Install the tool once with ``uv tool install --upgrade mflux``. The adapter looks for the two
commands on PATH, in ``~/.local/bin`` and next to the engine's Python; options ``t2i_bin`` /
``edit_bin`` (or env ``MFLUX_QWEN21_T2I`` / ``MFLUX_QWEN21_EDIT``) point at them explicitly.

Request fields: prompt, negative_prompt (used only with guidance > 1), width / height (multiples
of 32), steps (default 40), guidance (default 1: Qwen-Image-2.1 is CFG-free at guidance 1),
seed. Params:

  images          extra references, in addition to inputs.image, inputs.image_2, ... (max 10 total)
  count           pictures in this request (1..4), seeds seed, seed + 1, ...; one model load
  low_ram         true (default): mflux --low-ram, which frees the text encoder after the prompt
                  is read and tiles the VAE decode; false keeps everything resident
  vae_tiling      tiled VAE decode (default: follows low_ram)
  output_resolution  edit mode's pixel budget for the references and automatic output size
                  (default 1024)
  use_kv_cache    reuse the text/reference prefix attention across steps (default true)
  mask_image      inpaint mask over the first reference (white = repaint)
  strength        edit strength in (0, 1] (default 1.0)
  cache_limit_gb  MLX buffer cache cap passed through as --mlx-cache-limit-gb

Output: an 8-bit RGBA PNG per picture (transparent output is kept when the model makes it).

Licence: the original Qwen-Image-2.1 weights and this conversion are under the Qwen Research
License (non-commercial research/evaluation only; commercial use needs a separate Qwen licence).
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.types import GB, Cancelled, Job, JobRequest, MemoryEstimate

MAX_COUNT = 4
MAX_REFERENCES = 10
#: sides are a multiple of this: mflux's Qwen-Image-2.1 patch grid
SIDE_MULTIPLE = 32
#: build bytes of mflux-community/qwen-image-2-1-mflux-q4 (10.6 GB decimal), used before the folder is here
DEFAULT_WEIGHTS = 10_638_928_735
DEFAULT_SIZE = 1024
#: measured MLX peak of the q4 bundle at 1024x1024 with --low-ram (64 GB M5 Max; an edit with one reference,
#: text to image peaked at 6.1 GB). See docs/QWENIMAGE21.md.
DEFAULT_PEAK_1024 = int(10.1 * GB)
_STEP = re.compile(r"(\d+)\s*/\s*(\d+)")
_PEAK = re.compile(r"Peak MLX memory:\s*([0-9.]+)\s*GB")


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on") if not isinstance(v, bool) else v


def _p(request: JobRequest, key: str, default: Any = None) -> Any:
    return (request.params or {}).get(key, default)


def _reference_paths(request: JobRequest) -> list[str]:
    """inputs.image, inputs.image_2 ... in order, then params.images."""
    ins = request.inputs or {}
    paths = [ins[k] for k in sorted((k for k in ins if k == "image" or re.fullmatch(r"image_\d+", k)),
                                    key=lambda k: 1 if k == "image" else int(k.split("_")[1]))]
    paths += [str(x) for x in (_p(request, "images", None) or [])]
    return [str(Path(p).expanduser()) for p in paths if p]


def _image_size(path: str) -> tuple[int, int]:
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as image:
            upright = ImageOps.exif_transpose(image)
            return int(upright.width), int(upright.height)
    except Exception as e:  # noqa: BLE001 - a readable error is the point
        raise ValueError(f"could not read reference picture {path}: {e}") from None


def _align(value: int, multiple: int = SIDE_MULTIPLE) -> int:
    return max(multiple, int(value) // multiple * multiple)


def _binary_candidates(name: str) -> list[str]:
    home = Path.home()
    return [str(Path(sys.executable).with_name(name)), str(home / ".local" / "bin" / name),
            str(home / ".shutter" / "bin" / name)]


def _find_binary(name: str, override: Optional[str] = None) -> Optional[str]:
    if override:
        p = Path(str(override)).expanduser()
        return str(p) if p.exists() else None
    found = shutil.which(name)
    if found:
        return found
    for c in _binary_candidates(name):
        if Path(c).exists():
            return c
    return None


class QwenImage21Adapter(Adapter):
    family = "qwen-image-21"
    kind = "image"
    task = "image-edit"

    def __init__(self, model_id: str, model_dir: Path, options: Optional[dict[str, Any]] = None):
        super().__init__(model_id, model_dir, options)
        self._weights: Optional[int] = None

    def _opt(self, key, default):
        return self.options.get(key, default)

    # ---- build
    def problems(self) -> list[str]:
        out = []
        for sub in ("transformer", "text_encoder", "vae"):
            if not (self.model_dir / sub).is_dir():
                out.append(f"no {sub}/ folder")
        if not (self.model_dir / "model_index.json").exists():
            out.append("no model_index.json")
        if not (self.model_dir / "processor" / "tokenizer.json").exists():
            out.append("no processor/tokenizer.json")
        if not (self.model_dir / "transformer" / "config.json").exists():
            out.append("no transformer/config.json")
        return out

    def binaries(self) -> tuple[Optional[str], Optional[str]]:
        t2i = _find_binary("mflux-generate-qwen-2.1",
                           os.environ.get("MFLUX_QWEN21_T2I") or self._opt("t2i_bin", None))
        edit = _find_binary("mflux-generate-qwen-2.1-edit",
                            os.environ.get("MFLUX_QWEN21_EDIT") or self._opt("edit_bin", None))
        return t2i, edit

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        if p:
            return False, "This folder is not a Qwen-Image-2.1 mflux build: " + ", ".join(p) + "."
        t2i, edit = self.binaries()
        if not t2i or not edit:
            return False, ("mflux 0.24 is not installed: run `uv tool install --upgrade mflux` "
                           "(needs mflux-generate-qwen-2.1 and mflux-generate-qwen-2.1-edit on PATH)")
        return True, ""

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="Qwen-Image-2.1 (q4)", variant="qwen-image-2.1-q4", task=self.task)
        return d

    def weights_bytes(self) -> int:
        if self._weights is None:
            total = 0
            try:
                for sub in ("transformer", "text_encoder", "vae"):
                    for f in (self.model_dir / sub).rglob("*.safetensors"):
                        total += f.stat().st_size
            except OSError:
                total = 0
            self._weights = total or int(self._opt("weights_bytes", DEFAULT_WEIGHTS))
        return self._weights

    # ---- request
    def size_for(self, request: JobRequest) -> tuple[int, int]:
        refs = _reference_paths(request)
        w = request.width or _p(request, "width")
        h = request.height or _p(request, "height")
        if w and h:
            return int(w), int(h)
        if _p(request, "size"):
            sh, sw = str(_p(request, "size")).lower().split("x", 1)
            return int(sw), int(sh)
        if refs:
            rw, rh = _image_size(refs[-1])
            budget = int(_p(request, "output_resolution", 1024))
            scale = (budget * budget / max(1, rw * rh)) ** 0.5
            return _align(round(rw * scale)), _align(round(rh * scale))
        return DEFAULT_SIZE, DEFAULT_SIZE

    def steps_for(self, request: JobRequest) -> int:
        return int(request.steps or _p(request, "steps") or self._opt("default_steps", 40))

    def guidance_for(self, request: JobRequest) -> float:
        g = request.guidance if request.guidance is not None else _p(request, "guidance")
        return 1.0 if g is None else float(g)

    def count_for(self, request: JobRequest) -> int:
        raw = _p(request, "count", None)
        n = 1 if raw in (None, "") else int(raw)
        if not 1 <= n <= MAX_COUNT:
            raise ValueError(f"count must be between 1 and {MAX_COUNT}")
        return n

    def command_for(self, request: JobRequest, out: Path) -> tuple[list[str], dict[str, Any]]:
        """The mflux command for this request (no run): (argv, context for the result)."""
        refs = _reference_paths(request)
        if len(refs) > MAX_REFERENCES:
            raise ValueError(f"Qwen-Image-2.1 takes at most {MAX_REFERENCES} reference pictures")
        for p in refs:
            if not Path(p).exists():
                raise ValueError(f"reference picture not found: {p}")
        for p in [request.inputs.get("mask") or _p(request, "mask_image")]:
            if p and not Path(p).exists():
                raise ValueError(f"mask picture not found: {p}")
        t2i_bin, edit_bin = self.binaries()
        exe = edit_bin if refs else t2i_bin
        if not exe:
            raise RuntimeError("mflux is not installed: run `uv tool install --upgrade mflux`")
        w, h = self.size_for(request)
        if w % SIDE_MULTIPLE or h % SIDE_MULTIPLE:
            raise ValueError(f"Qwen-Image-2.1 needs sizes that are multiples of {SIDE_MULTIPLE}: "
                             f"{w}x{h} is not")
        steps = self.steps_for(request)
        if steps < 2:
            raise ValueError("Qwen-Image-2.1 needs at least 2 steps")
        guidance = self.guidance_for(request)
        count = self.count_for(request)
        seeds = [int(request.seed) + i for i in range(count)]
        low_ram = _truthy(_p(request, "low_ram", self._opt("low_ram", True)))
        vae_tiling = _truthy(_p(request, "vae_tiling", self._opt("vae_tiling", low_ram)))
        cmd = [str(exe), "--model", str(self.model_dir), "--base-model", "qwen-image-2.1",
               "--prompt", request.prompt or "", "--width", str(w), "--height", str(h),
               "--steps", str(steps), "--guidance", f"{guidance:g}", "--seed", *map(str, seeds)]
        if request.negative_prompt and guidance > 1:
            cmd += ["--negative-prompt", request.negative_prompt]
        cmd += ["--output", str(out)]
        if low_ram:
            cmd += ["--low-ram"]
        if vae_tiling and not low_ram:
            cmd += ["--vae-tiling"]
        lim = _p(request, "cache_limit_gb", self._opt("cache_limit_gb", None))
        if lim is not None:
            cmd += ["--mlx-cache-limit-gb", str(float(lim))]
        if refs:
            cmd += ["--image-paths", *refs]
            cmd += ["--output-resolution", str(int(_p(request, "output_resolution", 1024)))]
            if not _truthy(_p(request, "use_kv_cache", True)):
                cmd += ["--no-use-kv-cache"]
            mask = request.inputs.get("mask") or _p(request, "mask_image")
            if mask:
                cmd += ["--mask-image", str(Path(str(mask)).expanduser())]
            strength = float(_p(request, "strength", 1.0))
            if strength != 1.0:
                if not 0 < strength <= 1:
                    raise ValueError("edit strength must be in (0, 1]")
                cmd += ["--strength", f"{strength:g}"]
        ctx = {"width": w, "height": h, "steps": steps, "guidance": guidance, "seeds": seeds,
               "role": "edit" if refs else "t2i", "references": refs}
        return cmd, ctx

    # ---- memory
    def estimate(self, request: JobRequest) -> MemoryEstimate:
        w, h = self.size_for(request)
        refs = len(_reference_paths(request))
        weights = self.weights_bytes()
        low_ram = _truthy(_p(request, "low_ram", self._opt("low_ram", True)))
        text = 0
        try:
            for f in (self.model_dir / "text_encoder").rglob("*.safetensors"):
                text += f.stat().st_size
        except OSError:
            text = int(weights * 0.55)
        pixels = (w * h) / float(DEFAULT_SIZE * DEFAULT_SIZE)
        denoise = int(1.1 * GB * pixels + 0.45 * GB * refs)
        decode = int(0.7 * GB * pixels)
        if low_ram:
            # the text encoder is freed after the prompt is read; the VAE decode follows the denoise
            peak = max(weights - text, int(weights * 0.60)) + max(denoise, decode)
        else:
            peak = weights + max(denoise, decode)
        note = (f"qwen-image-2.1 q4: {'low-ram' if low_ram else 'resident'} "
                f"~{peak / GB:.1f} GB at {w}x{h}" + (f", {refs} reference(s)" if refs else ""))
        return MemoryEstimate(peak=peak, steady=int(weights * (0.6 if low_ram else 1.0)),
                              disk_scratch=int(0.2 * GB), note=note)

    # ---- run
    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.setdefault("HF_HUB_OFFLINE", "1")       # local weights only; never download at render time
        env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        return env

    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        req = job.request
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not out_path.suffix:
            out_path = out_path.with_suffix(".png")
        cmd, info = self.command_for(req, out_path)
        t0 = time.time()
        ctx.report(0.01, "loading model")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=self._env(),
                                text=True, bufsize=1)
        lines: list[str] = []
        lines_lock = threading.Lock()
        q: "queue.Queue[str]" = queue.Queue()

        def pump() -> None:
            assert proc.stdout is not None
            for raw in proc.stdout:
                for line in raw.replace("\r", "\n").split("\n"):
                    if line.strip():
                        q.put(line)
            q.put("")

        threading.Thread(target=pump, daemon=True).start()
        steps = info["steps"]
        while True:
            try:
                line = q.get(timeout=0.25)
            except queue.Empty:
                if proc.poll() is not None:
                    break
                try:
                    ctx.check_cancelled()
                except Cancelled:
                    proc.kill()
                    proc.wait(timeout=10)
                    raise
                continue
            if line == "":
                break
            with lines_lock:
                lines.append(line)
                del lines[:-200]
            m = _STEP.search(line)
            if m and int(m.group(2)) == steps:
                done = min(int(m.group(1)), steps)
                ctx.report(0.03 + 0.92 * (done / steps), f"denoise {done}/{steps}")
            elif "Decod" in line or "VAE" in line:
                ctx.report(0.96, "decoding")
        rc = proc.wait()
        with lines_lock:
            tail = "\n".join(lines[-40:])
        if rc != 0:
            if rc < 0:
                raise RuntimeError(f"mflux was stopped (signal {-rc})\n{tail}")
            raise RuntimeError(f"mflux exited with code {rc}\n{tail}")
        if len(info["seeds"]) == 1:
            outs = [str(out_path)]
        else:
            # mflux appends _seed_<n> to the output name when it is given several seeds
            outs = [str(out_path.with_name(f"{out_path.stem}_seed_{seed}{out_path.suffix}"))
                    for seed in info["seeds"]]
        missing = [p for p in outs if not Path(p).exists()]
        if missing:
            raise RuntimeError(f"mflux finished but wrote no picture at {', '.join(missing)}\n{tail}")
        peak = None
        for line in lines:
            m = _PEAK.search(line)
            if m:
                peak = int(float(m.group(1)) * 1e9)
        seconds = time.time() - t0
        ctx.report(1.0, "done")
        result: dict[str, Any] = {
            "output": outs[0], "outputs": outs, "kind": "image",
            "width": info["width"], "height": info["height"], "steps": info["steps"],
            "guidance": info["guidance"], "seeds": info["seeds"], "count": len(outs),
            "seconds": round(seconds, 1), "mode": "low_ram" if "--low-ram" in cmd else "resident",
            "variant": "qwen-image-2.1-q4", "task": info["role"],
            "estimate_peak_bytes": self.estimate(req).peak,
        }
        if info["references"]:
            result["references"] = info["references"]
        if peak:
            result["peak_memory_bytes"] = peak
            result["peak_bytes"] = peak
            result["mlx_peak_gb"] = round(peak / 1e9, 2)
        if info["steps"]:
            result["seconds_per_step"] = round(seconds / info["steps"], 2)
        return result
