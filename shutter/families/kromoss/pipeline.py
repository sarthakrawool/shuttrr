"""Text to image with Kromoss (MOSS-Image family) on a small Mac.

Stages and what is in memory during each:

    encode   the Qwen3.5-9B prompt encoder (language model only), one layer at a time: the token embedding + one
             bf16 layer, never the whole 18 GB encoder. Its output is [1, S, 4096] bf16 (last hidden state, final
             norm included) per prompt; the encoder is gone.
    denoise  the DiT (MLX affine int8 group 64 blocks + bf16 shell, ~6 GB): the whole model, loaded shard by shard
             (shell + 42 blocks) so the file is never held twice in memory. 42 joint image+text blocks run Euler
             steps: latents stay fp32, the DiT computes in bf16.
    decode   the FLUX.2 VAE decoder (f32, ~1 GB), through the engine's `shutter.families.ideogram4mlx.vae`
             decoder layout (klein-4B: ch 96, ch_mult (1,2,4,4), z 32), with the stored BatchNorm running stats.

Every step gives the same image, bit for bit (same bytes, same ops). Several images in one request (`count`) share
one prompt encoding and one loaded DiT; image i uses seed + i.

The schedule is the reference one (`MOSSImageScheduler`): `steps` flow-shift-5 values snapped to the nearest point
of the reversed training grid (shift 1 over 1000 steps), unique-consecutive, trailing 0; Euler integration of the
flow ODE. With `guidance` > 1 classifier-free guidance runs two forwards per step and the unconditional branch
skips block 22 (`uncond_skip_layers=(22,)`); with `guidance` <= 1 only the conditional forward runs. Latents are
randn fp32 [1, 128, H/16, W/16]. Sizes are multiples of 16 (rounded down, at least 256).
"""

from __future__ import annotations

import gc
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from shutter.families.zimage import weights as W

GB = 1024**3

SIZE_MULTIPLE = 16
LATENT_CHANNELS = 128
LATENT_DOWN = 16            # VAE compression (latent side = pixels / 16; 2x2 patch pack of an 8x VAE)
TE_LAYERS = 32
UNCOND_SKIP_LAYERS = (22,)

_BLOCK = re.compile(r"^layers\.(\d+)\.")


@dataclass
class Settings:
    prompt: str
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 8
    guidance: float = 0.0
    seed: int = 42
    count: int = 1
    loras: list = field(default_factory=list)   # [{"path", "strength"}] or paths (shutter.families.kromoss.lora)
    notes: list[str] = field(default_factory=list)

    @property
    def seeds(self) -> list[int]:
        return [int(self.seed) + i for i in range(max(1, int(self.count)))]


def align(s: Settings) -> Settings:
    """Sizes to multiples of 16 (rounded down), at least 256; steps at least 1."""
    for k in ("width", "height"):
        v = int(getattr(s, k))
        a = max(256, SIZE_MULTIPLE * (v // SIZE_MULTIPLE))
        if a != v:
            s.notes.append(f"{k} {v} is not a multiple of {SIZE_MULTIPLE}: used {a}")
        setattr(s, k, a)
    s.steps = max(1, int(s.steps))
    return s


def scheduler_sigmas(steps: int, shift: float = 5.0, training_shift: float = 1.0, total: int = 1000) -> np.ndarray:
    """The reference MOSSImageScheduler.set_timesteps sigmas (flow-shift grid snapped to the reversed training
    grid, unique-consecutive) plus the trailing terminal 0. fp32, length <= steps + 1."""
    steps = int(steps)
    if steps < 1 or shift <= 0 or training_shift <= 0:
        raise ValueError("Steps and shifts must be positive.")

    def grid(count: int, s: float) -> np.ndarray:
        lower = np.float32(float(s) / (total + float(s) - 1.0))
        values = np.linspace(np.float32(1.0), lower, count, dtype=np.float32)
        s32 = np.float32(s)
        return (s32 * values / (np.float32(1.0) + (s32 - np.float32(1.0)) * values)).astype(np.float32)

    sigmas = grid(steps, shift)
    training = grid(total, training_shift)[::-1].copy()
    upper = np.clip(np.searchsorted(training, sigmas, side="left"), 0, total - 1).astype(np.int64)
    lower = np.clip(upper - 1, 0, None)
    nearest = np.where(np.abs(sigmas - training[lower]) <= np.abs(training[upper] - sigmas), lower, upper)
    picked = training[nearest]
    keep = np.ones(picked.shape, dtype=bool)
    keep[1:] = picked[1:] != picked[:-1]
    picked = picked[keep]
    return np.concatenate([picked, np.zeros((1,), dtype=np.float32)])


class Meter:
    """Seconds and MLX peak per stage."""

    def __init__(self):
        self.records: list[dict[str, Any]] = []
        self._name: Optional[str] = None
        self._t = 0.0

    def mark(self, name: str) -> None:
        import mlx.core as mx
        self.close()
        try:
            mx.reset_peak_memory()
        except Exception:
            pass
        self._name, self._t = name, time.perf_counter()

    def close(self) -> None:
        import mlx.core as mx
        if self._name is None:
            return
        try:
            peak = int(mx.get_peak_memory())
        except Exception:
            peak = 0
        self.records.append({"stage": self._name, "seconds": round(time.perf_counter() - self._t, 3),
                             "peak_bytes": peak})
        self._name = None

    def summary(self) -> dict[str, Any]:
        secs: dict[str, float] = {}
        peaks: dict[str, int] = {}
        for r in self.records:
            k = r["stage"].split(":")[0]
            secs[k] = round(secs.get(k, 0.0) + r["seconds"], 3)
            peaks[k] = max(peaks.get(k, 0), r["peak_bytes"])
        return {"stage_seconds": secs, "stage_peak_bytes": peaks,
                "peak_bytes": max(peaks.values(), default=0)}


class KromossPipeline:
    """One build folder: transformer/ (shell + layers), text_encoder/ (embed + 32 layers + norm), vae/ (decoder +
    bn), tokenizer/, and kromoss.json. `pool` (shutter.core.pool.ModelPool or None) keeps the DiT warm."""

    def __init__(self, model_dir: Path, model_id: str = "kromoss", *, pool=None,
                 report: Optional[Callable[[float, str], None]] = None,
                 check_cancelled: Optional[Callable[[], None]] = None, meter: Optional[Meter] = None):
        import json
        self.dir = Path(model_dir)
        self.model_id = model_id
        self.pool = pool
        self.report = report or (lambda p, s: None)
        self.check = check_cancelled or (lambda: None)
        self.meter = meter or Meter()
        self.te = W.Component(self.dir / "text_encoder")
        self.dit_c = W.Component(self.dir / "transformer")
        self.vae_c = W.Component(self.dir / "vae")
        cfg_file = self.dir / "kromoss.json"
        over = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        from shutter.families.kromoss.model import DIT_CONFIG
        self.dit_cfg = {**DIT_CONFIG, **(over.get("dit") or {})}
        text_config = ((over.get("config") or {}).get("text_config") or {})
        if not text_config:
            raise ValueError(f"{self.dir.name}/kromoss.json has no config.text_config (text encoder config)")
        self.text_config = dict(text_config)
        self.lora_info: list[dict[str, Any]] = []

    # ---- sizes (for estimates)
    def part_sizes(self) -> dict[str, int]:
        # text encoder shards reuse local module names in every layer-XX file (StreamedLayers reads them one
        # at a time), so their sizes come from the files, not from a global tensor index
        te_dir = self.te.folder
        te_embed = (te_dir / "embed.safetensors").stat().st_size
        te_layer = (te_dir / "layer-00.safetensors").stat().st_size
        n_te = sum(1 for p in te_dir.glob("layer-*.safetensors"))
        dit_total = W.part_bytes(self.dit_c, lambda n: True)
        dit_block = W.part_bytes(self.dit_c, lambda n: n.startswith("layers.0."))
        n_blocks = len({m.group(1) for n in self.dit_c.weight_map if (m := _BLOCK.match(n)) is not None})
        vae = W.part_bytes(self.vae_c, lambda n: True)
        return {"te_embed": te_embed, "te_layer": te_layer, "te_layers": n_te, "dit": dit_total,
                "dit_block": dit_block, "dit_blocks": n_blocks, "vae": vae}

    # ---- prompt encoder, one layer at a time
    def encode(self, prompt: str):
        """(context [1, S, 4096] bf16, truncated) for one prompt."""
        from shutter.families.kromoss.text_encoder import KromossTextEncoder
        enc = KromossTextEncoder(self.dir, self.text_config)
        return enc.encode(prompt, check=self.check)

    # ---- DiT
    def _dit_key(self) -> str:
        return f"kromoss/{self.model_id}/dit"

    def _build_dit_structure(self):
        """The 8-bit structure from the stored names: bf16 params (rope.bands f32), then affine int8 group 64 on
        every stored `.scales` Linear base."""
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_unflatten
        from shutter.families.kromoss.model import MOSSImageTransformer
        dit = MOSSImageTransformer(**self.dit_cfg)
        base = dict(tree_flatten(dit.parameters()))
        cast = {n: (v if n == "rope.bands" else v.astype(mx.bfloat16)) for n, v in base.items()}
        dit.update(tree_unflatten(list(cast.items())), strict=False)
        mx.eval(dit.parameters())
        qset = {n[:-len(".scales")] for n in self.dit_c.weight_map if n.endswith(".scales")}
        nn.quantize(dit, class_predicate=lambda p, m: {"bits": 8, "group_size": 64} if p in qset else False)
        return dit

    def _load_dit(self):
        """Build the 8-bit structure from the stored names and load shard by shard (shell + 42 blocks)."""
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten
        dit = self._build_dit_structure()
        params = dict(tree_flatten(dit.parameters()))
        extra = sorted(set(self.dit_c.weight_map) - set(params))
        if extra:
            raise ValueError(f"transformer: unexpected tensors {extra[:5]}{' ...' if len(extra) > 5 else ''}")
        missing = sorted(set(params) - set(self.dit_c.weight_map))
        if missing:
            raise ValueError(f"transformer: missing tensors {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        shards: dict[str, list[str]] = {}
        for n, f in self.dit_c.weight_map.items():
            shards.setdefault(f, []).append(n)
        for f in sorted(shards):
            names = shards[f]
            part = self.dit_c.load(names, nocache=True)
            for n, v in part.items():
                if tuple(v.shape) != tuple(params[n].shape):
                    raise ValueError(f"transformer {n}: stored shape {tuple(v.shape)}, model expects "
                                     f"{tuple(params[n].shape)}")
                if v.dtype != params[n].dtype:
                    part[n] = v.astype(params[n].dtype)
            dit.update(tree_unflatten(list(part.items())), strict=False)
            mx.eval(list(part.values()))
            del part
            mx.clear_cache()
        return dit

    def dit(self, loras: Optional[dict] = None):
        """The DiT with `loras` (read by lora.load_loras) set on it; none clears any adapters a warm model had."""
        from shutter.families.kromoss import lora as L
        loras = loras or {}
        if self.pool is not None:
            dit = self.pool.get(self._dit_key(), self._load_dit, self.dit_c.total_bytes())
        else:
            dit = self._load_dit()
        L.apply_resident(dit, loras)
        return dit

    # ---- VAE
    def _vae_file(self) -> Path:
        for n, f in self.vae_c.weight_map.items():
            if n.startswith(("decoder.", "post_quant_conv.")):
                return self.vae_c.folder / f
        raise FileNotFoundError(f"no decoder weights in {self.vae_c.folder}")

    def _load_vae(self):
        """(vae, mean [1,128,1,1] f32, std = sqrt(var + 1e-4) [1,128,1,1] f32)."""
        import mlx.core as mx
        from shutter.families.ideogram4mlx.vae import load_vae
        vae = load_vae(self._vae_file(), encoder=False, decoder=True, dtype=mx.float32, ch=96,
                       ch_mult=(1, 2, 4, 4), num_res_blocks=2, z_channels=32)
        bn_path = self.vae_c.folder / "bn.safetensors"
        if not bn_path.exists():
            raise FileNotFoundError(f"missing {bn_path} (FLUX.2 VAE BatchNorm running stats)")
        bn = mx.load(str(bn_path))
        mean = bn["bn.running_mean"].astype(mx.float32).reshape(1, -1, 1, 1)
        var = bn["bn.running_var"].astype(mx.float32).reshape(1, -1, 1, 1)
        std = mx.sqrt(var + mx.array(1e-4, dtype=mx.float32))
        mx.eval(mean, std)
        return vae, mean, std

    @staticmethod
    def _decode(vae, mean, std, z):
        """Latent [1, 128, h, w] fp32 -> NHWC image fp32 [1, 2h*8, 2w*8, 3] in [-1, 1] (clipped)."""
        import mlx.core as mx
        z = z.astype(mx.float32) * std + mean
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        z = z.transpose(0, 2, 3, 1)                                    # NHWC
        z = vae.post_quant_conv(z)
        img = vae.decoder(z)
        return mx.clip(img.astype(mx.float32), -1.0, 1.0)

    # ---- the whole request
    def generate(self, s: Settings, on_image: Optional[Callable[[int, int, np.ndarray], None]] = None) -> list[np.ndarray]:
        """uint8 RGB images [h, w, 3], one per seed. `on_image(i, seed, image)` is called as each is decoded."""
        import mlx.core as mx
        from shutter.families.kromoss import lora as L
        s = align(s)
        seeds = s.seeds
        cfg = float(s.guidance) > 1.0
        self.meter.mark("encode")
        self.report(0.0, "reading the prompt")
        ctx, truncated = self.encode(s.prompt)
        if truncated:
            s.notes.append("the prompt is longer than 4096 tokens: the end was cut off")
        neg_ctx = None
        if cfg:
            neg_ctx, _ = self.encode(s.negative_prompt)
        elif s.negative_prompt.strip():
            note = "negative prompt not used: Kromoss runs without guidance unless guidance is above 1 (CFG)"
            if note not in s.notes:
                s.notes.append(note)
        self.check()
        self.meter.mark("load")
        self.report(0.04, "loading the image model")
        loras, self.lora_info = L.load_loras(s.loras)
        dit = self.dit(loras)
        h_lat, w_lat = s.height // LATENT_DOWN, s.width // LATENT_DOWN
        sigmas = scheduler_sigmas(s.steps)
        n_steps = len(sigmas) - 1
        latents_out: list[Any] = []
        total = len(seeds) * n_steps
        done = 0
        pooled = self.pool is not None
        try:
            for seed in seeds:
                noise = mx.random.normal(shape=[1, LATENT_CHANNELS, h_lat, w_lat], dtype=mx.float32,
                                         key=mx.random.key(seed))
                mx.eval(noise)
                img = noise
                for i in range(n_steps):
                    self.check()
                    self.meter.mark(f"denoise:{seed}:{i}")
                    tcurr = float(np.float32(sigmas[i] * np.float32(1000.0)))
                    dt = float(sigmas[i + 1] - sigmas[i])
                    cond = dit(img, tcurr, ctx).astype(mx.float32)
                    if cfg:
                        uncond = dit(img, tcurr, neg_ctx, skip_layers=UNCOND_SKIP_LAYERS).astype(mx.float32)
                        pred = uncond + float(s.guidance) * (cond - uncond)
                    else:
                        pred = cond
                    img = img + pred * dt
                    mx.eval(img)
                    done += 1
                    self.report(0.06 + 0.86 * done / total,
                                f"step {done} of {total}" if len(seeds) == 1 else
                                f"image {seeds.index(seed) + 1} of {len(seeds)}, step {done % n_steps or n_steps} of "
                                f"{n_steps}")
                latents_out.append(img)
                del img, noise
        finally:
            if pooled:
                L.apply_resident(dit, {})       # a warm model keeps no adapters from this request
        del dit
        gc.collect()
        mx.clear_cache()
        del ctx, neg_ctx
        self.meter.mark("decode")
        self.report(0.93, "decoding")
        vae, mean, std = self._load_vae()
        images = []
        for i, (seed, lat) in enumerate(zip(seeds, latents_out)):
            self.check()
            out = self._decode(vae, mean, std, lat)                    # [1, H, W, 3] fp32, clipped [-1, 1]
            arr = np.clip(np.array(out)[0].astype(np.float32) / 2.0 + 0.5, 0.0, 1.0)
            arr8 = (arr * 255.0).round().astype(np.uint8)
            images.append(arr8)
            if on_image:
                on_image(i, seed, arr8)
            del out, arr
        del vae, mean, std, latents_out
        gc.collect()
        mx.clear_cache()
        self.meter.close()
        return images
