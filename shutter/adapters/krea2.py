"""Krea 2 Turbo (text to image) on Shuttrr.

Configure a model with the folder of an 8-bit build made by `shutter.families.krea2.convert`:

    "models": {"krea2-turbo-8bit": {"adapter": "krea2", "dir": "~/.shutter/models/Krea-2-Turbo-8bit"}}

The folder holds transformer/ (single-stream MMDiT, shell + 28 blocks, MLX affine int8 group 64), text_encoder/
(Qwen3-VL-4B language model, 35 layers + quantized embedding, read one layer at a time), vae/ (Qwen-Image VAE
decoder, loaded through the engine's QwenVAE), tokenizer/ (Qwen3-VL tokenizer.json) and krea2.json.

Request fields: prompt, negative_prompt (used only with guidance > 0: the negative prompt is inert at the
default guidance 0), width / height (multiples of 16, rounded down), steps (default 8), guidance (default 0:
Turbo is guidance distilled), seed. Params:

  count         images in this request (1..8), seeds seed, seed + 1, ...; they share one prompt encoding and one
                loaded model. The first image is `output`, the others sit next to it as <name>.s<seed>.png
  style         a look preset that adds words around the prompt ("3d-animated"; request_options.IMAGE_STYLES)
  loras         [{"path": file, "strength": 1.0}] or a list of paths: LoRAs applied at run time on the 8-bit
                weights (diffusers / PEFT / kohya / ComfyUI names; shutter/families/krea2/lora.py)
  guard         false skips the adapter's default_prompt_suffix (default true)
  raw_prompt    truthy skips the adapter's default_prompt_suffix; the styled prompt is used as written
  mu            flow-shift mu of the timestep schedule (Turbo: 1.15; null = resolution-aware)
  keep_warm     keep the DiT in memory between requests (default true)

Model options (config.json `options`):

  default_loras          LoRA list (same shape as params.loras) used when the request does not pass params.loras;
                         an explicit empty params.loras list means "no LoRA" and wins over the default
  default_prompt_suffix  text appended after styled_prompt(...); skipped when the request prompt contains an
                         explicit opt-out word (nude, nudity, naked, nsfw, explicit, topless, porn, sex), when
                         params.guard is false, or when params.raw_prompt is truthy
  default_negative_prompt  negative prompt used when request.negative_prompt is empty (an explicit one wins, no
                         merging); inert at guidance <= 0 (the negative prompt only applies with guidance > 0)

Memory: the DiT stays in the pool while the request decodes, so the peak is the DiT (~14.25 GB on disk / ~14.8 GB
resident) plus the f32 VAE decoder's working memory (about 13 GB at 864x1536: measured 27.7 GB peak); the prompt
encoder never holds more than the embedding and one layer (0.42 GB measured).

Output: an 8-bit RGB PNG per image.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.types import GB, Job, JobRequest, MemoryEstimate

MAX_COUNT = 8
#: working memory (bytes) on top of the weights: prompt encoder (embedding + one layer + activations), VAE
#: decoder (f32, attention over the latent grid), MLX buffer cache and the image being decoded
TE_WORK_BYTES = int(1.6 * GB)
#: measured at 864x1536: the decode stage peaks at 27.7 GB with the resident DiT (~14.8 GB), i.e. the f32
#: QwenVAE decoder's full-resolution attention needs about 13 GB of working memory
DECODE_WORK_BYTES = int(13.0 * GB)
MARGIN_BYTES = int(1.0 * GB)
#: build part sizes (bytes on disk) of Krea-2-Turbo-8bit, used when the folder is not here
DEFAULT_PARTS = {"te_embed": 413_265_920, "te_layer": 107_244_032, "te_layers": 35, "dit": 14_245_509_272,
                 "dit_block": 461_366_272, "dit_blocks": 28, "vae": 286_098_380}


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on") if not isinstance(v, bool) else v


#: explicit opt-out keywords that switch off default_prompt_suffix (case-insensitive, whole words)
_GUARD_OPTOUT = re.compile(r"\b(?:nude|nudity|naked|nsfw|explicit|topless|porn|sex)\b", re.IGNORECASE)


class Krea2Adapter(Adapter):
    family = "krea2"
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
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a Krea 2 build: " + ", ".join(p) + ".") if p else (True, "")

    def parts(self) -> dict[str, int]:
        if self._parts is None:
            try:
                from shutter.families.krea2.pipeline import Krea2Pipeline
                self._parts = Krea2Pipeline(self.model_dir, self.model_id).part_sizes()
            except Exception:
                # converted Krea 2 Turbo int8 build (bytes on disk): measured after conversion
                self._parts = dict(DEFAULT_PARTS)
        return self._parts

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="Krea 2 Turbo", variant="krea-2-turbo", task=self.task)
        return d

    # ---- request -> settings
    def settings_for(self, request: JobRequest):
        from shutter.families.krea2.pipeline import Settings, align
        p = request.params or {}
        dh, dw = self._opt("default_size", None) or (1024, 1024)
        h = int(request.height or p.get("height") or dh)
        w = int(request.width or p.get("width") or dw)
        gs = request.guidance if request.guidance is not None else p.get("guidance", self._opt("default_guidance", 0.0))
        count = int(p.get("count", 1) or 1)
        if not 1 <= count <= MAX_COUNT:
            raise ValueError(f"count must be between 1 and {MAX_COUNT}")
        from shutter.core.request_options import IMAGE_STYLES, styled_prompt
        style = p.get("style") or None
        if style and style not in IMAGE_STYLES:
            raise ValueError(f"unknown style {style!r} (known: {', '.join(IMAGE_STYLES)})")
        mu = p.get("mu", self._opt("default_mu", 1.15))
        if mu is not None and str(mu).strip() != "":
            mu = float(mu)
        else:
            mu = None
        prompt = styled_prompt(request.prompt or "", style)
        suffix = str(self._opt("default_prompt_suffix", "") or "").strip()
        if suffix and _truthy(True if p.get("guard") is None else p.get("guard")) \
                and not _truthy(p.get("raw_prompt", False)) \
                and not _GUARD_OPTOUT.search(request.prompt or ""):
            prompt = f"{prompt}, {suffix}" if prompt.strip() else suffix
        loras = p.get("loras")
        if loras is None:
            loras = self._opt("default_loras", [])
        loras = [dict(x) if isinstance(x, dict) else x for x in (loras or [])]
        neg = request.negative_prompt if (request.negative_prompt or "").strip() else self._opt(
            "default_negative_prompt", "")
        neg = str(neg or "")
        s = Settings(prompt=prompt, negative_prompt=neg, width=w, height=h,
                     steps=int(request.steps or p.get("steps") or self._opt("default_steps", 8)),
                     guidance=float(gs or 0.0), seed=int(request.seed), count=count,
                     loras=loras, mu=mu)
        s = align(s)
        if neg.strip() and float(s.guidance) <= 0:
            s.notes.append("negative prompt not used: Krea 2 Turbo runs without guidance (set guidance above 0 to "
                           "use it)")
        return s

    # ---- memory
    def pool_keys(self, request: JobRequest) -> list[str]:
        return [f"krea2/{self.model_id}/dit"]

    def estimate(self, request: JobRequest) -> MemoryEstimate:
        s = self.settings_for(request)
        ps = self.parts()
        dit = int(ps["dit"])
        te = int(ps["te_embed"]) + int(ps["te_layer"])
        vae = int(ps["vae"])
        # the prompt encoder runs before (or alongside a warm DiT) and is freed before the decode, so the worst
        # stage is the DiT kept for the decode plus the decoder's working memory
        peak = max(dit + max(TE_WORK_BYTES, DECODE_WORK_BYTES), te + TE_WORK_BYTES) + vae + MARGIN_BYTES
        steady = dit if _truthy(self._opt("keep_warm", True)) else 0
        return MemoryEstimate(peak=int(peak), steady=int(steady), disk_scratch=int(0.1 * GB),
                              note=f"krea2: DiT {dit / GB:.1f} GB + decode working memory, {s.width}x{s.height}, "
                                   f"{s.steps} steps")

    # ---- run
    @staticmethod
    def image_path(output: Path, seeds: list[int], i: int) -> Path:
        return output if i == 0 else output.with_name(f"{output.stem}.s{seeds[i]}{output.suffix or '.png'}")

    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.adapters.dummy import png_bytes
        from shutter.families.krea2.pipeline import Krea2Pipeline, Meter
        req = job.request
        t0 = time.time()
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lim = self._opt("cache_limit_gb", 1.5)
        if lim is not None and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(float(lim) * GB))
        meter = Meter()
        keep = _truthy(self._opt("keep_warm", True))
        pipe = Krea2Pipeline(self.model_dir, self.model_id, pool=ctx.models if keep else None,
                             report=ctx.report, check_cancelled=ctx.check_cancelled, meter=meter)
        seeds = s.seeds
        outputs: list[str] = []

        def save(i: int, seed: int, img) -> None:
            p = self.image_path(out_path, seeds, i)
            p.write_bytes(png_bytes(img))
            outputs.append(str(p))

        pipe.generate(s, on_image=save)
        summ = meter.summary()
        ctx.report(1.0, "done")
        result = {"output": outputs[0], "outputs": outputs, "kind": "image", "width": s.width, "height": s.height,
                  "steps": s.steps, "guidance": s.guidance, "seeds": seeds, "count": len(seeds),
                  "seconds": round(time.time() - t0, 1), "peak_memory_bytes": summ["peak_bytes"],
                  "peak_bytes": summ["peak_bytes"], "identical": True, "stages": meter.records, **summ,
                  "variant": "krea-2-turbo", "notes": s.notes}
        if pipe.lora_info:
            result["loras"] = pipe.lora_info
        return result

    # ---- POST /v1/models/<id>/load
    def warm(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        """Load the DiT into the pool, where later requests reuse it."""
        from shutter.families.krea2.pipeline import Krea2Pipeline
        ctx.report(0.1, "loading model")
        pipe = Krea2Pipeline(self.model_dir, self.model_id, pool=ctx.models, check_cancelled=ctx.check_cancelled)
        pipe.dit()
        ctx.report(1.0, "loaded")
        return {"residency": "resident", "note": "The image model is in memory."}
