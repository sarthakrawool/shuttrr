"""Ideogram 4.6 dev (text to image and reference/identity edits) on Shuttrr.

This is a code-only port: the Apache-2.0 inference code is vendored under
`shutter/families/ideogram/vendor/`, and the ~35 GB dev weights stay outside the
repository. Configure a model with a local diffusers-layout checkpoint:

    "models": {"ideogram-4.6-dev": {
        "adapter": "ideogram",
        "dir": "/Users/me/Models/ideogram-4.6-dev",
        "options": {"python": "~/Models/ideogram4-venv/bin/python"}}}

The weights are under Ideogram's separate Non-Commercial agreement; see
docs/IDEOGRAM.md before using an output commercially or publishing a quantisation.

Request fields: prompt, width / height (multiples of 16; or omit both with a
reference picture to edit at its size), seed. Params:

  images        extra pictures, in addition to inputs.image, inputs.image_2, ... (max 8)
  count         pictures in this request (1..8), seeds seed, seed + 1, ...; one model load
  magic_prompt  false (default): the prompt is fed verbatim. true is not wired here and
                raises; the reference CLI's --no-magic-prompt is the supported path.
  snapback      true (default): for an edit the size of its first reference, put untouched
                pixels back from that reference
  steps         12 (V4_6_TURBO_12); mu / std / alpha 1.25 / 2.25 / 0.25
  attention_chunk  VAE attention queries per block (default 1024, 0 = original unchunked
                path). Lower it if the decoder still runs out of memory.
  ignore_memory true: skip the vm_stat preflight (not recommended; for a known-good test)
  size_floor_gb   override the preflight requirement in GB (testing/diagnostics)

Output: one 8-bit RGB PNG per picture, in Shuttrr's normal output folder.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.core import modes as M
from shutter.core import parts as P
from shutter.families.ideogram import protocol
from shutter.types import GB, Job, JobRequest, MemoryEstimate

MAX_COUNT = protocol.MAX_COUNT
DEFAULT_SIZE = (1536, 2048)  # (width, height): the 3:4 poster size this port was asked for


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    prompt: str
    width: Optional[int]
    height: Optional[int]
    references: list[str] = field(default_factory=list)
    steps: int = protocol.DEFAULT_STEPS
    mu: float = protocol.DEFAULT_MU
    std: float = protocol.DEFAULT_STD
    alpha: float = protocol.DEFAULT_ALPHA
    seed: int = 0
    count: int = 1
    snapback: bool = True
    magic_prompt: bool = False
    attention_chunk: int = protocol.DEFAULT_ATTENTION_CHUNK
    size_from_reference: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def size_label(self) -> str:
        return f"{self.width}x{self.height}" if self.width and self.height else "reference size"


class IdeogramAdapter(Adapter):
    family = "ideogram"
    kind = "image"
    task = "t2i"
    extension = "png"

    def __init__(self, model_id: str, model_dir: Path, options: Optional[dict[str, Any]] = None):
        super().__init__(model_id, model_dir, options)
        self._weights_bytes: Optional[int] = None

    def _opt(self, key: str, default: Any) -> Any:
        return self.options.get(key, default)

    # ---- build
    def problems(self) -> list[str]:
        from shutter.families.ideogram.bridge import missing_files
        return missing_files(self.model_dir)

    def can_load(self) -> tuple[bool, str]:
        return False, ("Ideogram 4.6 loads inside a separate process for each request "
                       "(about a minute for the 35 GB checkpoint); it cannot be preloaded.")

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="Ideogram 4.6 dev", variant="ideogram-4.6-dev", task=self.task)
        return d

    def weights_bytes(self) -> int:
        if self._weights_bytes is None:
            from shutter.families.ideogram.bridge import weights_bytes
            self._weights_bytes = weights_bytes(self.model_dir)
        return self._weights_bytes

    # ---- request -> settings
    def settings_for(self, request: JobRequest) -> Settings:
        p = dict(request.params or {})
        notes: list[str] = []

        refs = protocol.reference_inputs(request.inputs, p)
        refs = protocol.validate_references(refs)

        if _truthy(p.get("magic_prompt", self._opt("magic_prompt", False))):
            raise ValueError("magic_prompt is not wired into this port; send magic_prompt=false "
                             "(the default) or use --no-magic-prompt")

        count = int(p.get("count", 1) or 1)
        if not 1 <= count <= MAX_COUNT:
            raise ValueError(f"count must be between 1 and {MAX_COUNT}")

        width = request.width if request.width is not None else p.get("width")
        height = request.height if request.height is not None else p.get("height")
        size_from_reference = False
        if (width is None) != (height is None):
            raise ValueError("give width and height together")
        if width is not None and height is not None:
            width, height = protocol.align_size(int(width), int(height))
            protocol.check_size(width, height)
        elif refs:
            # The pipeline generates at the first reference's size snapped to its
            # 32 px grid, then returns the picture at the reference's exact size
            # (which is what snapback compares against). Keep the snapped size
            # for the estimate; the worker passes no size so the pipeline can do
            # the final resize itself.
            width, height = self._reference_size(refs[0])
            width, height = protocol.snap_reference_size(width, height)
            protocol.check_size(width, height)
            size_from_reference = True
        else:
            dh, dw = self._opt("default_size", None) or (DEFAULT_SIZE[1], DEFAULT_SIZE[0])
            width, height = protocol.align_size(int(dw), int(dh))
            protocol.check_size(width, height)

        steps = int(request.steps or p.get("steps") or self._opt("default_steps", protocol.DEFAULT_STEPS))
        if not 1 <= steps <= 50:
            raise ValueError("steps must be between 1 and 50")

        chunk = int(p.get("attention_chunk", self._opt("attention_chunk",
                                                       protocol.DEFAULT_ATTENTION_CHUNK)))
        if chunk < 0:
            raise ValueError("attention_chunk must be 0 (off) or a positive token count")
        if refs:
            notes.append(f"{len(refs)} reference picture(s); the first sets the edit's size and snapback")
        if _truthy(p.get("snapback", True)) and refs:
            notes.append("snapback restores pixels the edit did not change")
        if chunk != protocol.DEFAULT_ATTENTION_CHUNK:
            notes.append(f"VAE attention chunk {chunk or 'off'} tokens")

        return Settings(
            prompt=str(request.prompt or "").strip(),
            width=width, height=height, references=refs,
            steps=steps,
            mu=float(p.get("mu", self._opt("mu", protocol.DEFAULT_MU))),
            std=float(p.get("std", self._opt("std", protocol.DEFAULT_STD))),
            alpha=float(p.get("alpha", self._opt("alpha", protocol.DEFAULT_ALPHA))),
            seed=int(request.seed if request.seed is not None else p.get("seed", 0)),
            count=count,
            snapback=_truthy(p.get("snapback", True)),
            magic_prompt=False,
            attention_chunk=chunk,
            size_from_reference=size_from_reference,
            notes=notes,
        )

    @staticmethod
    def _reference_size(path: str) -> tuple[int, int]:
        try:
            from PIL import Image, ImageOps
            with Image.open(path) as image:
                upright = ImageOps.exif_transpose(image)
                return int(upright.width), int(upright.height)
        except Exception as e:
            raise ValueError(f"could not read reference picture {path}: {e}") from None

    # ---- memory
    def part_sizes(self) -> list[P.PartSize]:
        wb = self.weights_bytes()
        transformer = int(wb * 0.52)
        text = int(wb * 0.43)
        vae = max(1, wb - transformer - text)
        return [P.PartSize("transformer", "denoiser", transformer),
                P.PartSize("text_encoder", "text_encoder", text),
                P.PartSize("vae", "decoder", vae)]

    def peak_bytes(self, settings: Settings) -> int:
        return protocol.estimate_peak_bytes(self.weights_bytes(), settings.width or DEFAULT_SIZE[0],
                                            settings.height or DEFAULT_SIZE[1])

    def rung_estimates(self, request: JobRequest, s: Optional[Settings] = None) -> dict[str, MemoryEstimate]:
        s = s or self.settings_for(request)
        peak = self.peak_bytes(s)
        note = (f"ideogram: child process, ~{self.weights_bytes() / GB:.1f} GB weights + decode at "
                f"{s.size_label}")
        return {rid: MemoryEstimate(peak=peak, steady=0, disk_scratch=int(64 * 1024 * 1024),
                                    note=f"{note} ({rid})")
                for rid in M.RUNG_IDS}

    def mode_defaults(self, ctx: Optional[RunContext] = None) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for src in (self.options, (ctx.settings if ctx is not None else None) or {}):
            if src.get("default_mode"):
                d["mode"] = src["default_mode"]
            if src.get("default_efficiency") is not None:
                d["efficiency"] = src["default_efficiency"]
        return d

    def budget_for(self, request: JobRequest, ctx: Optional[RunContext] = None) -> Optional[int]:
        p = request.params or {}
        if p.get("budget_bytes") is not None:
            return int(p["budget_bytes"])
        try:
            if ctx is not None:
                smp = ctx.memory_sample()
                if isinstance(smp, dict) and smp.get("available"):
                    return int(smp["available"]) - int((ctx.settings or {}).get("headroom_bytes") or 0)
                return None
            from shutter.core.memory import default_probe
            smp = default_probe().sample().to_dict()
            return int(smp["available"])
        except Exception:
            return None

    def choose_rung(self, request: JobRequest, ctx: Optional[RunContext] = None,
                    s: Optional[Settings] = None) -> dict[str, Any]:
        choice = M.resolve_mode(request.params, self.mode_defaults(ctx))
        ests = self.rung_estimates(request, s)
        budget = self.budget_for(request, ctx)
        # Ideogram has no memory-step ladder: the child process is the isolation,
        # and the decoder's attention is bounded by attention_chunk instead.
        rid = choice.rung
        ignore = _truthy((request.params or {}).get("ignore_memory", False))
        return {"choice": choice, "rung": rid, "estimates": ests, "budget": budget,
                "stepped_down_from": None, "why": "no memory steps; child process",
                "fits": ignore or budget is None or ests[rid].peak <= budget}

    def pool_keys(self, request: JobRequest) -> list[str]:
        return []

    def estimate(self, request: JobRequest) -> MemoryEstimate:
        s = self.settings_for(request)
        pick = self.choose_rung(request, None, s)
        est = pick["estimates"][pick["rung"]]
        est.note += (f"; mode {pick['choice'].mode}, step {pick['rung']}; one child process loads "
                     f"~{self.weights_bytes() / GB:.1f} GB for this request")
        return est

    # ---- POST /v1/models/<id>/load
    def warm(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        """Check memory and probe torch/MPS; never loads the 35 GB checkpoint.

        Keeping the pipeline resident between requests would hold the three
        towers and the VAE against the poster render, so a request always uses a
        one-shot child. `can_load` is false, which keeps this out of the UI's
        Load button, but the engine and tests can call it as a health check.
        """
        from shutter.families.ideogram import bridge

        s = self.settings_for(job.request)
        ctx.report(0.05, "checking memory")
        pre = bridge.preflight(self.peak_bytes(s), what="Ideogram 4.6")
        python = bridge.find_python(self.options)
        ctx.report(0.2, "probing torch and MPS")
        info = bridge.probe(python, self.options)
        ctx.report(1.0, "checked")
        return {"residency": "none", "rung": "resident", "preflight": pre, "probe": info,
                "loaded_keys": [], "loaded_bytes": 0,
                "note": "Checked the model environment and memory; the checkpoint stays on disk until a "
                        "request needs it."}

    # ---- run
    @staticmethod
    def image_path(output: Path, seeds: list[int], i: int) -> Path:
        return protocol.output_paths(output, seeds)[i]

    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        from shutter.families.ideogram import bridge

        req = job.request
        p = dict(req.params or {})
        t0 = time.time()
        s = self.settings_for(req)
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not s.prompt:
            raise ValueError("Ideogram needs a prompt")
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(
                f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory",
                retry=True,
            )

        ctx.report(0.01, "preflight")
        peak = self.peak_bytes(s)
        if p.get("size_floor_gb") is not None:
            peak = int(float(p["size_floor_gb"]) * GB)
        # Fresh vm_stat reading, not memory_pressure alone: the poster job that
        # triggered the original decoder OOM left plenty of "free" pressure but
        # only ~34 GB genuinely available.
        pre = bridge.preflight(
            peak,
            allow_low_memory=_truthy(p.get("ignore_memory", False)),
            what="Ideogram 4.6",
        )
        python = bridge.find_python(self.options)

        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        seeds = protocol.seeds_for(s.seed, s.count)
        outputs = protocol.output_paths(out_path, seeds)

        payload = {
            "action": "generate",
            "weights": str(self.model_dir),
            "prompt": s.prompt,
            "width": s.width,
            "height": s.height,
            "size_from_reference": s.size_from_reference,
            "references": s.references,
            "outputs": [str(x) for x in outputs],
            "seeds": seeds,
            "steps": s.steps,
            "mu": s.mu,
            "std": s.std,
            "alpha": s.alpha,
            "snapback": s.snapback,
            "magic_prompt": False,
            "attention_chunk": s.attention_chunk,
            "free_text_encoder": _truthy(p.get("free_text_encoder", True)),
            "raise_on_caption_issues": _truthy(p.get("raise_on_caption_issues", True)),
        }

        def on_progress(stage: str, done: int, total: int) -> None:
            frac = protocol.progress_fraction(stage, done, total)
            label = f"{stage} {done}/{total}" if total else stage
            ctx.report(frac, label)

        try:
            result = bridge.run_worker(
                payload, python=python, options=self.options,
                on_progress=on_progress, check_cancelled=ctx.check_cancelled,
            )
        except bridge.WorkerOutOfMemory as e:
            msg = str(e)
            if e.hint:
                msg += f" {e.hint}"
            raise RuntimeError(msg) from None

        missing = [str(path) for path in outputs if not Path(path).is_file()]
        if missing:
            raise RuntimeError("Ideogram finished but did not write: " + ", ".join(missing))

        ctx.report(0.995, "done")
        wall = round(time.time() - t0, 1)
        notes = list(s.notes)
        notes.append("magic prompt off: the prompt was fed verbatim")
        notes.append("loaded in a child process; closed when this request finished")
        fn = getattr(ctx, "on_step", None)
        if callable(fn):
            try:
                fn({"rung": rid, "residency": "child"})
            except Exception:
                pass

        return {
            "output": str(outputs[0]),
            "outputs": [str(x) for x in outputs],
            "images": result.get("images") or [],
            "kind": "image",
            "width": int(result.get("width") or s.width or 0),
            "height": int(result.get("height") or s.height or 0),
            "steps": int(result.get("steps") or s.steps),
            "seeds": seeds,
            "count": len(outputs),
            "seconds": wall,
            "worker_seconds": result.get("seconds"),
            "load_seconds": result.get("load_seconds"),
            "sampling_seconds": result.get("sampling_seconds"),
            "decode_seconds": result.get("decode_seconds"),
            "save_seconds": result.get("save_seconds"),
            "peak_bytes": int(result.get("mps_peak_bytes") or 0),
            "peak_memory_bytes": int(result.get("mps_peak_bytes") or 0),
            "estimate_peak_bytes": pick["estimates"][rid].peak,
            "budget_bytes": pick["budget"],
            "mps_recommended_max_memory": result.get("mps_recommended_max_memory"),
            "preflight": pre,
            "attention_chunk": s.attention_chunk,
            "references": len(s.references),
            "reference_paths": s.references,
            "snapback": s.snapback,
            "magic_prompt": False,
            "mode": pick["choice"].mode,
            "efficiency": pick["choice"].efficiency,
            "rung": rid,
            "size_key": M.size_key(s.height or 0, s.width or 0),
            "variant": "ideogram-4.6-dev",
            "model_dir": str(self.model_dir),
            "python": python,
            "notes": notes,
            **({"stepped_down_from": pick["stepped_down_from"]} if pick["stepped_down_from"] else {}),
        }
