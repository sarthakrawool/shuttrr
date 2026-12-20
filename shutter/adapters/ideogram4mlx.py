"""Ideogram 4.6 dev (text to image and reference/identity edits) on MLX.

Configure a model with the folder of an ``ideogram4mlx.json`` build (the shipped one is
``Ideogram-4.6-MLX-8bit``):

    "models": {"ideogram-4.6-8bit": {
        "adapter": "ideogram4mlx",
        "dir": "/Users/me/.shutter/models/Ideogram-4.6-MLX-8bit"}}

The build is the one 8-bit g64 transformer plus the released bf16 Qwen3-VL text tower and
Flux2 VAE; see ``docs/IDEOGRAM4MLX.md`` for the layout and ``NOTICE.md`` for the licence.
Nothing is downloaded by this adapter: the weights stay outside the repository.

Request fields: prompt, width / height (multiples of 16; or omit both with a reference
picture to edit at its size), steps (default 12, the CFG-free ``V4_6_TURBO_12`` preset),
seed. Params:

  images        extra pictures, in addition to inputs.image, inputs.image_2, ... (max 8)
  count         pictures in this request (1..8), seeds seed, seed + 1, ...; one model load
  magic_prompt  false (default). The port has no prompt rewriter: true is refused.
  mode, efficiency, rung    memory steps (docs/MODES.md)

Memory steps: ``resident`` keeps the whole 8-bit transformer in memory between requests.
The streaming steps read its 34 blocks from the SSD; only steps proven byte-identical by the
final MLX sweep are enabled (``ENABLED_RUNGS``), the rest are declared here but not shipped
as working paths. The text tower always runs one block at a time and the VAE loads for its
stage only.

Output: an 8-bit RGB PNG per image.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.core import modes as M
from shutter.core import parts as P
from shutter.types import GB, Job, JobRequest, MemoryEstimate

MAX_COUNT = 8
MAX_REFERENCES = 8
#: Macs under this much memory start Fast mode at the lowest enabled memory step
SMALL_MAC_BYTES = 24 * GB
#: Fast mode picks a step only if its peak plus this margin fits
FAST_MARGIN_BYTES = int(1.5 * GB)
#: MLX buffer cache kept during a request on Macs under SMALL_MAC_BYTES (GB); 1 GB elsewhere
SMALL_CACHE_GB = 0.25
#: (width, height): the 3:4 poster size the old Ideogram port was asked for
DEFAULT_SIZE = (1536, 2048)
#: the only shipped build's part sizes (bytes on disk), from ideogram4mlx.json + docs 2.4
DEFAULT_PARTS = {
    "dit": 9_863_165_630, "dit_blocks": 34, "dit_block": 280_834_263, "dit_embed": 314_800_692,
    "te": 15_136_811_008, "te_blocks": 36, "te_block": 385_892_864, "te_embed": 1_244_659_712,
    "vae_enc": 68_851_712, "vae_dec": 99_240_518,
}
# The build manifest's VAE part rows count the main modules, while each stage also loads
# its corresponding quantization convolution.
VAE_ENCODE_EXTRA_BYTES = 8_320
VAE_DECODE_EXTRA_BYTES = 2_112

#: Memory steps this adapter can actually run. The final MLX sweep has to show a streaming
#: step gives the same output as resident before it is added here; the others stay declared
#: in the ladder but are not enabled, and a request that pins one is refused.
ENABLED_RUNGS: tuple[str, ...] = ("resident",)


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on") if not isinstance(v, bool) else v


def image_tokens(h: int, w: int) -> int:
    return (h // 16) * (w // 16)


def stage_needs(width: int, height: int, prompt: str, reference_tokens: int = 0) -> P.StageNeeds:
    """Working memory per stage (bytes), from the derived table in docs/IDEOGRAM4MLX.md §8.

    The §8 numbers are for the capture's packed sequence (L=6620: 44 text + 3056 reference
    + 3520 output tokens at 704x1280). The denoise workspace is scaled by the packed length
    (mostly linear, attention quadratic), the decoder by output pixels. These are formulas,
    not measurements; the final sweep records the measured peaks.
    """
    text_tokens = max(1, min(2048, len(prompt) // 3 + 16))
    l = text_tokens + int(reference_tokens) + image_tokens(height, width)
    ratio = l / 6620.0
    denoise = int((2.4 * GB) * ratio + (2.1 * GB) * ratio * ratio)
    decode = int((1.5 * GB) * (height * width) / (704 * 1280))
    image = int(2.0 * GB) if reference_tokens else 0
    return P.StageNeeds(encode=int(0.75 * GB), image=image, denoise=denoise, decode=decode,
                        carried=96 * 1024 * 1024)


def _crop_to_request(image, size):
    width, height = size
    w, h = _image_width_height(image)
    if w < width or h < height:
        raise ValueError("Ideogram returned a smaller canvas than requested")
    x, y = (w - width) // 2, (h - height) // 2
    return image[y:y + height, x:x + width]


def _check_output_size(width: int, height: int, *, aligned: bool = True) -> None:
    if aligned and (width % 16 or height % 16):
        raise ValueError(f"Ideogram 4.6 draws on a 16 px grid: {width}x{height} is not a multiple of 16")
    for side in (width, height):
        if not 256 <= side <= 8192:
            raise ValueError(f"Ideogram 4.6 supports sides from 256 to 8192 px, got {width}x{height}")
    if width * height > 4096 * 4096:
        raise ValueError(f"Ideogram 4.6 draws at most 16 MP, got {width}x{height}")
    if max(width, height) > 6 * min(width, height):
        raise ValueError(f"Ideogram 4.6 supports an aspect ratio of at most 6:1, got {width}x{height}")


def _reference_size(path: str) -> tuple[int, int]:
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as image:
            upright = ImageOps.exif_transpose(image)
            return int(upright.width), int(upright.height)
    except Exception as e:  # noqa: BLE001 - a readable error is the point
        raise ValueError(f"could not read reference picture {path}: {e}") from None


def _load_references(paths: list[str]) -> list[Any]:
    """The reference pictures as HxWx3 uint8 RGB, in the same order the pipeline expects."""
    if not paths:
        return []
    import numpy as np
    from PIL import Image, ImageOps
    out = []
    for path in paths:
        try:
            with Image.open(path) as image:
                upright = ImageOps.exif_transpose(image)
                out.append(np.asarray(upright.convert("RGB"), dtype=np.uint8))
        except Exception as e:  # noqa: BLE001 - a readable error is the point
            raise ValueError(f"could not read reference picture {path}: {e}") from None
    return out


def _image_width_height(image: Any) -> tuple[int, int]:
    shape = getattr(image, "shape", ())
    if len(shape) != 3:
        raise ValueError(f"pipeline returned an image of shape {shape}, expected HxWx3")
    return int(shape[1]), int(shape[0])


def reference_paths(request: JobRequest) -> list[str]:
    """Reference pictures in order: inputs.image, inputs.image_2, ... then params.images."""
    inputs = request.inputs or {}
    params = request.params or {}
    numbered = []
    for key, value in inputs.items():
        m = re.fullmatch(r"image(?:_(\d+))?", str(key))
        if m and value:
            numbered.append((1 if m.group(1) is None else int(m.group(1)), str(value)))
    paths = [p for _, p in sorted(numbered, key=lambda row: row[0])]
    paths += [str(x) for x in (params.get("images") or [])]
    out: list[str] = []
    seen: set[str] = set()
    for path in paths:
        path = str(Path(path).expanduser())
        if path not in seen:
            seen.add(path)
            out.append(path)
    if len(out) > MAX_REFERENCES:
        raise ValueError(f"Ideogram 4.6 takes at most {MAX_REFERENCES} reference pictures (got {len(out)})")
    for path in out:
        if not Path(path).is_file():
            raise ValueError(f"reference picture not found: {path}")
    return out


def _reference_tokens(paths: list[str]) -> int:
    """Tokens the reference pictures add to the packed sequence (headers only)."""
    if not paths:
        return 0
    try:
        from shutter.families.ideogram4mlx.conditioning import snap_reference_size
    except Exception:  # noqa: BLE001 - before the family lands, estimates use the default
        return 0
    total = 0
    for path in paths:
        w, h = _reference_size(path)
        w, h = snap_reference_size(w, h)
        total += (w // 32) * (h // 32)
    return total


@dataclass
class Settings:
    prompt: str
    width: int
    height: int
    references: list[str] = field(default_factory=list)
    steps: int = 12
    mu: float = 1.25
    std: float = 2.25
    alpha: float = 0.25
    seed: int = 0
    count: int = 1
    size_from_reference: bool = False
    original_size: Optional[tuple[int, int]] = None   # (width, height) to resize back to
    notes: list[str] = field(default_factory=list)

    @property
    def seeds(self) -> list[int]:
        return [self.seed + i for i in range(self.count)]

    @property
    def size_label(self) -> str:
        return f"{self.width}x{self.height}"


class Ideogram4MLXAdapter(Adapter):
    family = "ideogram4mlx"
    kind = "image"
    task = "t2i"
    extension = "png"

    def __init__(self, model_id: str, model_dir: Path, options: Optional[dict[str, Any]] = None):
        super().__init__(model_id, model_dir, options)
        self._parts: Optional[dict[str, int]] = None

    def _opt(self, key, default):
        return self.options.get(key, default)

    # ---- build
    def problems(self) -> list[str]:
        out = []
        for sub in ("transformer", "text_encoder", "vae", "tokenizer"):
            if not (self.model_dir / sub).is_dir():
                out.append(f"no {sub}/ folder")
        if not (self.model_dir / "tokenizer" / "tokenizer.json").exists():
            out.append("no tokenizer/tokenizer.json")
        if not (self.model_dir / "ideogram4mlx.json").exists():
            out.append("no ideogram4mlx.json manifest")
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not an Ideogram 4.6 MLX build: " + ", ".join(p) + ".") if p else (True, "")

    def parts(self) -> dict[str, int]:
        if self._parts is None:
            out = dict(DEFAULT_PARTS)
            try:
                from shutter.families.ideogram4mlx.weights import Build
                man = Build(self.model_dir).parts()
                t = man.get("transformer") or {}
                te = man.get("text_encoder") or {}
                enc = man.get("vae_encoder") or {}
                dec = man.get("vae") or {}
                if t.get("total"):
                    out["dit"] = int(t["total"])
                    out["dit_blocks"] = int(t.get("n_blocks") or out["dit_blocks"])
                    out["dit_block"] = int(t.get("block") or out["dit_block"])
                    out["dit_embed"] = int(t.get("embed") or out["dit_embed"])
                if te.get("total"):
                    out["te"] = int(te["total"])
                    out["te_blocks"] = int(te.get("n_blocks") or out["te_blocks"])
                    out["te_block"] = int(te.get("block") or out["te_block"])
                    out["te_embed"] = int(te.get("embed") or out["te_embed"])
                if enc.get("total"):
                    out["vae_enc"] = int(enc["total"]) + VAE_ENCODE_EXTRA_BYTES
                if dec.get("total"):
                    out["vae_dec"] = int(dec["total"]) + VAE_DECODE_EXTRA_BYTES
            except Exception:  # noqa: BLE001 - the folder may be missing here (tests, estimates)
                pass
            self._parts = out
        return self._parts

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="Ideogram 4.6 (MLX)", variant="ideogram-4.6", task=self.task)
        return d

    # ---- request -> settings
    def settings_for(self, request: JobRequest) -> Settings:
        p = request.params or {}
        notes: list[str] = []
        negative_prompt = request.negative_prompt or p.get("negative_prompt")
        if str(negative_prompt or "").strip():
            raise ValueError("negative_prompt is not supported; Ideogram 4.6 runs without classifier-free guidance")
        guidance = request.guidance if request.guidance is not None else p.get("guidance")
        if guidance is not None and float(guidance) != 0.0:
            raise ValueError("guidance is not supported; Ideogram 4.6 runs without classifier-free guidance")
        if _truthy(p.get("magic_prompt", self._opt("magic_prompt", False))):
            raise ValueError("magic_prompt is not wired into this port; leave it false (the default)")
        refs = reference_paths(request)
        count = int(p.get("count", 1) or 1)
        if not 1 <= count <= MAX_COUNT:
            raise ValueError(f"count must be between 1 and {MAX_COUNT}")
        width = request.width if request.width is not None else p.get("width")
        height = request.height if request.height is not None else p.get("height")
        if (width is None) != (height is None):
            raise ValueError("give width and height together")
        size_from_reference = False
        original: Optional[tuple[int, int]] = None
        if width is not None and height is not None:
            width, height = int(width), int(height)
            _check_output_size(width, height, aligned=False)
            if width % 16 or height % 16:
                # Pad the generation canvas and crop at most 15 pixels per axis, never stretch.
                original = (width, height)
                width, height = (width + 15) // 16 * 16, (height + 15) // 16 * 16
                notes.append(f"Ideogram canvas {width}x{height}, center cropped to {original[0]}x{original[1]}")
            _check_output_size(width, height)
        elif refs:
            original = _reference_size(refs[0])
            try:
                from shutter.families.ideogram4mlx.conditioning import snap_reference_size
                width, height = snap_reference_size(*original)
            except Exception:  # noqa: BLE001 - the pipeline snaps it; the estimate needs a number
                width = max(32, int(original[0]) // 32 * 32)
                height = max(32, int(original[1]) // 32 * 32)
            _check_output_size(width, height)
            size_from_reference = True
            notes.append(f"{len(refs)} reference picture(s); the first sets the edit's size")
        else:
            dh, dw = self._opt("default_size", None) or (DEFAULT_SIZE[1], DEFAULT_SIZE[0])
            width, height = int(dw), int(dh)
            _check_output_size(width, height)
        steps = int(request.steps or p.get("steps") or self._opt("default_steps", 12))
        if not 1 <= steps <= 50:
            raise ValueError("steps must be between 1 and 50")
        seed = int(request.seed if request.seed is not None else p.get("seed", 0))
        if count > 1:
            notes.append(f"{count} images from one model load, seeds {seed}..{seed + count - 1}")
        return Settings(prompt=str(request.prompt or "").strip(), width=width, height=height, references=refs,
                        steps=steps, mu=float(p.get("mu", self._opt("mu", 1.25))),
                        std=float(p.get("std", self._opt("std", 2.25))),
                        alpha=float(p.get("alpha", self._opt("alpha", 0.25))), seed=seed, count=count,
                        size_from_reference=size_from_reference, original_size=original, notes=notes)

    # ---- memory
    def part_sizes(self) -> list[P.PartSize]:
        ps = self.parts()
        return [
            P.PartSize("dit", "denoiser", ps["dit"], n_blocks=ps["dit_blocks"], block=ps["dit_block"]),
            P.PartSize("text_encoder", "text_encoder", ps["te"], n_blocks=ps["te_blocks"],
                       block=ps["te_block"], embed=ps["te_embed"]),
            P.PartSize("vae_encoder", "image_encoder", ps["vae_enc"]),
            P.PartSize("vae_decoder", "decoder", ps["vae_dec"]),
        ]

    def _needs(self, s: Settings) -> P.StageNeeds:
        return stage_needs(s.width, s.height, s.prompt, _reference_tokens(s.references))

    def rung_estimates(self, request: JobRequest, s: Optional[Settings] = None) -> dict[str, MemoryEstimate]:
        s = s or self.settings_for(request)
        needs = self._needs(s)
        ps = self.part_sizes()
        data = M.load_measured(self._opt("measured_path", None))
        size = M.size_key(s.height, s.width)
        out = {}
        for rid in M.RUNG_IDS:
            e = P.estimate(ps, needs, rid)
            peak = int(e["peak"])
            note = f"ideogram4mlx {rid}: worst stage {e['worst']} ~{peak / GB:.1f} GB"
            m = M.measured_for(self.model_id, size, rid, data) or self._checked(size, rid)
            if m:
                peak = int(m["peak_bytes"])
                note = f"ideogram4mlx {rid}: measured {peak / GB:.1f} GB at {size}"
            if rid not in ENABLED_RUNGS:
                note += " (not enabled in this build)"
            out[rid] = MemoryEstimate(peak=peak, steady=int(e["steady"]), disk_scratch=int(64 * 1024 * 1024),
                                      note=note)
        prev = None
        for rid in M.RUNG_IDS:      # a lower memory step never needs more than the one above it
            if prev is not None and out[rid].peak > out[prev].peak:
                out[rid].peak = out[prev].peak
                out[rid].note += f" (capped at {prev})"
            prev = rid
        return out

    def _checked(self, size: str, rid: str) -> Optional[dict[str, Any]]:
        try:
            from shutter.core.catalog import CATALOG
            for c in (CATALOG.get(self.model_id) or {}).get("checked_on") or []:
                g = (c.get("peaks_gb") or {}).get(rid)
                if c.get("size") == size and g is not None:
                    return {"peak_bytes": int(float(g) * GB)}
        except Exception:  # noqa: BLE001
            pass
        return None

    def measured_ladder(self) -> Optional[dict[str, Any]]:
        """The enabled steps with their peaks, for GET /v1/settings when measured.json is empty.

        Steps that are not enabled are deliberately absent: there is no number to show for a
        path this build does not ship.
        """
        try:
            s = self.settings_for(JobRequest(model=self.model_id, prompt="x"))
            size = M.size_key(s.height, s.width)
            ests = self.rung_estimates(JobRequest(model=self.model_id, prompt="x"), s)
            data = M.load_measured(self._opt("measured_path", None))
            rungs = {}
            for rid in ENABLED_RUNGS:
                row: dict[str, Any] = {"peak_bytes": int(ests[rid].peak), "identical": True}
                m = M.measured_for(self.model_id, size, rid, data)
                if m:
                    row["peak_bytes"] = int(m["peak_bytes"])
                    if "seconds" in m:
                        row["seconds"] = float(m["seconds"])
                rungs[rid] = row
            return {"size": size, "rungs": rungs}
        except Exception:  # noqa: BLE001
            return None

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
            from shutter.core.config import Config
            from shutter.core.memory import default_probe
            smp = default_probe().sample().to_dict()
            return int(smp["available"]) - int(Config.load().headroom_for(int(smp.get("total") or 0)))
        except Exception:  # noqa: BLE001
            return None

    def _own_pool_bytes(self, ctx: RunContext) -> int:
        prefix = f"ideogram4mlx/{self.model_id}/"
        try:
            return int(sum(e["size_bytes"] for e in ctx.models.stats()["entries"]
                           if str(e["key"]).startswith(prefix)))
        except Exception:  # noqa: BLE001
            return 0

    def total_bytes(self, request: JobRequest, ctx: Optional[RunContext] = None) -> int:
        p = request.params or {}
        if p.get("total_bytes") is not None:          # tests stand in another Mac
            return int(p["total_bytes"])
        try:
            if ctx is not None:
                smp = ctx.memory_sample()
                if isinstance(smp, dict) and smp.get("total"):
                    return int(smp["total"])
            from shutter.core.memory import default_probe
            return int(default_probe().sample().total)
        except Exception:  # noqa: BLE001
            return 0

    @staticmethod
    def _enabled_at_or_below(rid: str) -> str:
        """The first enabled step from `rid` down the ladder (never steps up)."""
        for r in M.RUNG_IDS[M.RUNG_IDS.index(rid):]:
            if r in ENABLED_RUNGS:
                return r
        return ENABLED_RUNGS[-1]

    def choose_rung(self, request: JobRequest, ctx: Optional[RunContext] = None,
                    s: Optional[Settings] = None) -> dict[str, Any]:
        """The memory step for this request; only steps in :data:`ENABLED_RUNGS` are picked.

        Fast starts at resident and may step down to fit. Low memory starts at the slider's
        step and maps a step this build does not ship to the first enabled one below it. A
        pinned `rung` must be enabled: a request never silently runs an untested path.
        """
        choice = M.resolve_mode(request.params, self.mode_defaults(ctx))
        ests = self.rung_estimates(request, s)
        budget = self.budget_for(request, ctx)
        if budget is not None and ctx is not None and (request.params or {}).get("budget_bytes") is None:
            budget += self._own_pool_bytes(ctx)
        start = choice.rung
        why = ""
        if choice.explicit_rung and start not in ENABLED_RUNGS:
            raise ValueError(f"memory step {start!r} is not enabled for Ideogram 4.6 MLX yet "
                             f"(enabled: {', '.join(ENABLED_RUNGS)})")
        if start not in ENABLED_RUNGS:
            mapped = self._enabled_at_or_below(start)
            if mapped != start:
                why = f"{start} not enabled; using {mapped}"
                start = mapped
        smallest = ENABLED_RUNGS[-1]
        if choice.mode == "fast":
            rid = M.fit_to_budget({r: ests[r] for r in ENABLED_RUNGS},
                                  None if budget is None else budget - FAST_MARGIN_BYTES, start)
        else:
            rid = M.fit_to_budget({r: ests[r] for r in ENABLED_RUNGS}, budget, start)
        if rid not in ENABLED_RUNGS:      # no estimate fit; the guard below refuses the smallest step
            rid = smallest
        return {"choice": choice, "rung": rid, "estimates": ests, "budget": budget,
                "stepped_down_from": choice.rung if rid != start else None, "why": why,
                "fits": budget is None or ests[rid].peak <= budget}

    def pool_keys(self, request: JobRequest) -> list[str]:
        return [f"ideogram4mlx/{self.model_id}/dit"]

    def estimate(self, request: JobRequest) -> MemoryEstimate:
        s = self.settings_for(request)
        pick = self.choose_rung(request, None, s)
        est = pick["estimates"][pick["rung"]]
        est.note += f"; mode {pick['choice'].mode}, step {pick['rung']}"
        if pick["stepped_down_from"]:
            est.note += f" (stepped down from {pick['stepped_down_from']})"
        return est

    # ---- run
    @staticmethod
    def image_path(output: Path, seeds: list[int], i: int) -> Path:
        return output if i == 0 else output.with_name(f"{output.stem}.s{seeds[i]}{output.suffix or '.png'}")

    def _pool_key(self) -> str:
        return f"ideogram4mlx/{self.model_id}/dit"

    def _new_pipeline(self, ctx: RunContext, rid: str):
        from shutter.families.ideogram4mlx.pipeline import Pipeline
        return Pipeline(self.model_dir, rung=rid, report=ctx.report, check_cancelled=ctx.check_cancelled)

    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.adapters.dummy import png_bytes
        req = job.request
        t0 = time.time()
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        small = 0 < self.total_bytes(req, ctx) < SMALL_MAC_BYTES
        lim = self._opt("cache_limit_gb", SMALL_CACHE_GB if small else 1.0)
        if lim is not None and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(float(lim) * GB))
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        if pick["why"]:
            s.notes.append(pick["why"])
        elif pick["stepped_down_from"]:
            s.notes.append(f"stepped down from {pick['stepped_down_from']} to {rid} to fit memory")
        _step_used(ctx, rid)

        images = _load_references(s.references)
        key = self._pool_key()
        keep = rid == "resident" and _truthy(self._opt("keep_warm", True))
        if not keep:
            # a streamed step must not run on top of a warm resident transformer
            try:
                if key in ctx.models:
                    ctx.models.release(key)
            except Exception:  # noqa: BLE001 - the pool is optional in tests
                pass
        size = int(pick["estimates"]["resident"].steady or self.parts()["dit"])
        if keep:
            pipe = ctx.models.get(key, lambda: self._new_pipeline(ctx, "resident"), size,
                                  residency="resident")
        else:
            pipe = self._new_pipeline(ctx, rid)
        pipe.report = ctx.report
        pipe.check = ctx.check_cancelled
        pipe.rung = rid
        try:
            width = None if s.size_from_reference else s.width
            height = None if s.size_from_reference else s.height
            images_out = pipe.run(s.prompt, width=width, height=height, references=images,
                                  seed=s.seed, steps=s.steps, mu=s.mu, std=s.std, alpha=s.alpha,
                                  count=s.count, rung=rid)
        finally:
            if not keep:
                pipe.close()
        ctx.report(1.0, "done")
        seeds = s.seeds
        outputs: list[str] = []
        if s.original_size and not s.size_from_reference:
            images_out = [_crop_to_request(im, s.original_size) for im in images_out]
        for i, image in enumerate(images_out):
            p = self.image_path(out_path, seeds, i)
            p.write_bytes(png_bytes(image))
            outputs.append(str(p))
        width, height = _image_width_height(images_out[0])
        peak = int(pipe.last_peak_bytes or mx.get_peak_memory())
        result = {"output": outputs[0], "outputs": outputs, "kind": "image", "width": width,
                  "height": height, "steps": s.steps, "seeds": seeds, "count": len(seeds),
                  "seconds": round(time.time() - t0, 1), "peak_memory_bytes": peak,
                  "peak_bytes": peak, "mode": pick["choice"].mode,
                  "efficiency": pick["choice"].efficiency, "rung": rid, "identical": True,
                  "estimate_peak_bytes": pick["estimates"][rid].peak, "budget_bytes": pick["budget"],
                  "stages": pipe.stage_seconds, "size_key": M.size_key(height, width),
                  "variant": "ideogram-4.6", "notes": s.notes}
        if getattr(pipe, "stream_stats", None):
            result["stream"] = pipe.stream_stats
        if pick["stepped_down_from"]:
            result["stepped_down_from"] = pick["stepped_down_from"]
        return result

    # ---- POST /v1/models/<id>/load
    def warm(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        """Load the transformer through the pool key a request reuses."""
        from shutter.families.ideogram4mlx.pipeline import RUNGS
        req = job.request
        s = self.settings_for(req)
        ctx.report(0.0, "preparing")
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        _step_used(ctx, rid)
        if RUNGS[rid]["window"]:
            ctx.report(1.0, "loaded")
            return {"rung": rid, "residency": "streamed",
                    "note": "A streamed step keeps no part of the image model in memory between requests."}
        ctx.report(0.1, "loading model")
        size = int(pick["estimates"]["resident"].steady or self.parts()["dit"])

        def load():
            pipe = self._new_pipeline(ctx, "resident")
            pipe._load_resident()
            return pipe

        pipe = ctx.models.get(self._pool_key(), load, size, residency="resident")
        pipe.report = ctx.report
        pipe.check = ctx.check_cancelled
        ctx.report(1.0, "loaded")
        return {"rung": rid, "residency": "resident", "note": "The image model is in memory."}


def _step_used(ctx: RunContext, rung: str) -> None:
    fn = getattr(ctx, "on_step", None)
    if callable(fn):
        try:
            fn({"rung": rung, "residency": "streamed" if rung.startswith("stream") else "resident"})
        except Exception:  # noqa: BLE001
            pass
