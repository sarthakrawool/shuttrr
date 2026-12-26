"""Text to image with Krea 2 Turbo on a small Mac.

Stages and what is in memory during each:

    encode   the Qwen3-VL-4B prompt encoder (language model only), one layer at a time: the token embedding (~0.4 GB
             at 8-bit) + one layer (~0.12 GB at 8-bit), never the whole 4.3 GB encoder. Its output is the stack of 12
             selected hidden states [1, 512, 12, 2560] (bf16, ~31 MB) per prompt; the encoder is gone.
    denoise  the DiT (8-bit, ~13.4 GB): the whole model, loaded shard by shard (shell + 28 blocks) so the file is
             never held twice in memory. The 12-layer text-fusion stack mixes the 12 prompt hidden states into one
             [1, 512, 6144] context, then 28 single-stream blocks run Euler steps in bf16.
    decode   the Qwen-Image VAE decoder (f32, ~0.3 GB), through the engine's `shutter.families.qwenimage.vae` QwenVAE.

Every step gives the same image, bit for bit (same bytes, same ops). Several images in one request (`count`) share
one prompt encoding and one loaded DiT; image i uses seed + i.

The schedule is the reference one (`sampling.py`): `steps` timesteps from the resolution-aware flow shift (or a
pinned mu; Krea 2 Turbo was distilled at mu = 1.15), Euler integration of the flow ODE, optional classifier-free
guidance when `guidance` > 0 (Turbo runs with guidance 0). Sizes are multiples of 16 (padded down, unlike the
reference's round-up padding; requests that are already multiples of 16 are unaffected).
"""

from __future__ import annotations

import gc
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from shutter.families.zimage import weights as W

GB = 1024**3

SIZE_MULTIPLE = 16
PATCH = 2
LATENT_CHANNELS = 16
LATENT_DOWN = 8            # VAE compression (latent side = pixels / 8)
TXT_PREFIX_LEN = 34
TXT_SUFFIX_LEN = 5
MAX_PROMPT_TOKENS = 541    # 512 + 34 - 5: the prompt window the DiT reads (512 tokens after the prefix is dropped)

PROMPT_PREFIX = ("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
                 "text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n")
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

_BLOCK = re.compile(r"^blocks\.(\d+)\.")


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
    loras: list = field(default_factory=list)   # [{"path", "strength"}] or paths (shutter.families.krea2.lora)
    mu: Optional[float] = 1.15                   # pinned flow-shift mu (Turbo: 1.15); None = resolution-aware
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


def timesteps(seq_len: int, steps: int, x1: int = 256, x2: int = 6400, y1: float = 0.5, y2: float = 1.15,
              sigma: float = 1.0, mu: Optional[float] = 1.15) -> list[float]:
    """Resolution-aware flow-matching timestep schedule (t: 1 -> 0), as the reference `timesteps`.

    `mu` is interpolated linearly in image-sequence length (tokens) between (x1, y1) and (x2, y2), then shifts the
    uniform 1 -> 0 grid. Pass an explicit `mu` to pin a constant shift (Krea 2 Turbo was trained at mu = 1.15).
    """
    if mu is None:
        slope = (y2 - y1) / (x2 - x1)
        mu = slope * seq_len + (y1 - slope * x1)
    ts = np.linspace(1.0, 0.0, int(steps) + 1, dtype=np.float32)
    e = np.float32(math.exp(float(mu)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        shifted = e / (e + (np.float32(1.0) / ts - np.float32(1.0)) ** np.float32(sigma))
    shifted = np.where(ts == 0, np.float32(0.0), shifted)
    return [float(v) for v in shifted]


def prepare(img, txtlen: int, patch: int, txtmask):
    """Patchify the latent and build the combined text+image position / attention mask tensors.

    img [B, 16, h, w] -> tokens [B, nimg, 16 * patch * patch]; pos [B, txtlen + nimg, 3] float32;
    mask [B, txtlen + nimg] bool (text tokens from `txtmask`, image tokens all True).
    Returns (img_tokens, pos, mask).
    """
    import mlx.core as mx
    b, _, h, w = img.shape
    h_, w_ = h // patch, w // patch
    imgids = mx.zeros((h_, w_, 3), dtype=mx.float32)
    row = mx.arange(h_, dtype=mx.float32)[:, None] + mx.zeros((1, w_), dtype=mx.float32)
    col = mx.arange(w_, dtype=mx.float32)[None, :] + mx.zeros((h_, 1), dtype=mx.float32)
    imgids = mx.stack([mx.zeros_like(row), row, col], axis=-1)            # [h_, w_, 3]: (0, row, col)
    nimg = h_ * w_
    imgpos = imgids.reshape(1, nimg, 3)
    imgmask = mx.ones((b, nimg), dtype=mx.bool_)
    # b c (h ph) (w pw) -> b (h w) (c ph pw)
    tokens = img.reshape(b, LATENT_CHANNELS, h_, patch, w_, patch)
    tokens = mx.transpose(tokens, (0, 2, 4, 1, 3, 5)).reshape(b, nimg, LATENT_CHANNELS * patch * patch)
    txtpos = mx.zeros((b, txtlen, 3), dtype=mx.float32)
    mask = mx.concatenate([txtmask.astype(mx.bool_), imgmask], axis=1)
    pos = mx.concatenate([txtpos, imgpos], axis=1)
    return tokens, pos, mask


def unpatchify(tokens, h: int, w: int, patch: int = PATCH, channels: int = LATENT_CHANNELS):
    """Tokens [B, (h/patch)*(w/patch), channels * patch * patch] -> latent [B, channels, h, w]."""
    import mlx.core as mx
    h_, w_ = h // patch, w // patch
    b = tokens.shape[0]
    x = tokens.reshape(b, h_, w_, channels, patch, patch)
    return mx.transpose(x, (0, 3, 1, 4, 2, 5)).reshape(b, channels, h, w)


class Tokenizer:
    """The Qwen3-VL tokenizer with Krea 2's prompt template: prefix (34 ids) + prompt, truncated to 541 tokens and
    padded with <|endoftext|> (151643), then the 5-id answer suffix (always attended)."""

    def __init__(self, folder: Path):
        from tokenizers import Tokenizer as HFTokenizer
        self.tok = HFTokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.prefix_ids = self.tok.encode(PROMPT_PREFIX, add_special_tokens=False).ids
        if len(self.prefix_ids) != TXT_PREFIX_LEN:
            raise ValueError(f"tokenizer: prompt prefix is {len(self.prefix_ids)} tokens, expected {TXT_PREFIX_LEN}")
        self.suffix_ids = self.tok.encode(PROMPT_SUFFIX, add_special_tokens=False).ids
        if len(self.suffix_ids) != TXT_SUFFIX_LEN:
            raise ValueError(f"tokenizer: prompt suffix is {len(self.suffix_ids)} tokens, expected {TXT_SUFFIX_LEN}")
        self.pad_id = self.tok.token_to_id("<|endoftext|>")
        if self.pad_id is None:
            self.pad_id = 151643

    def __call__(self, prompt: str) -> tuple[np.ndarray, np.ndarray, bool]:
        body = self.tok.encode(PROMPT_PREFIX + (prompt or ""), add_special_tokens=False).ids
        truncated = len(body) > MAX_PROMPT_TOKENS
        body = body[:MAX_PROMPT_TOKENS]
        n = len(body)
        ids = body + [self.pad_id] * (MAX_PROMPT_TOKENS - n) + list(self.suffix_ids)
        mask = [1] * n + [0] * (MAX_PROMPT_TOKENS - n) + [1] * TXT_SUFFIX_LEN
        return np.array([ids], dtype=np.int32), np.array([mask], dtype=np.int32), truncated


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


class Krea2Pipeline:
    """One build folder: transformer/ (shell + blocks), text_encoder/ (embed + layers), vae/ (QwenVAE), tokenizer/,
    and krea2.json. `pool` (shutter.core.pool.ModelPool or None) keeps the DiT warm between requests."""

    def __init__(self, model_dir: Path, model_id: str = "krea2", *, pool=None,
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
        cfg_file = self.dir / "krea2.json"
        over = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        from shutter.families.krea2.model import DIT_CONFIG, SELECT_LAYERS, TE_CONFIG
        self.dit_cfg = {**DIT_CONFIG, **(over.get("dit") or {})}
        self.te_cfg = {**TE_CONFIG, **(over.get("te") or {})}
        select = tuple(int(i) for i in (over.get("select_layers") or SELECT_LAYERS))
        self.capture_after = tuple(i - 1 for i in select)
        self.te_layers_used = max(self.capture_after) + 1
        self.lora_info: list[dict[str, Any]] = []

    # ---- sizes (for estimates)
    def part_sizes(self) -> dict[str, int]:
        te_embed = W.part_bytes(self.te, lambda n: n.startswith("embed_tokens."))
        te_layer = W.part_bytes(self.te, lambda n: n.startswith("layers.0."))
        dit_total = W.part_bytes(self.dit_c, lambda n: True)
        dit_block = W.part_bytes(self.dit_c, lambda n: n.startswith("blocks.0."))
        n_blocks = len({m.group(1) for n in self.dit_c.weight_map if (m := _BLOCK.match(n)) is not None})
        vae = W.part_bytes(self.vae_c, lambda n: True)
        return {"te_embed": te_embed, "te_layer": te_layer, "te_layers": self.te_layers_used, "dit": dit_total,
                "dit_block": dit_block, "dit_blocks": n_blocks, "vae": vae}

    # ---- prompt encoder, one layer at a time
    def encode(self, prompt: str):
        """(hiddens [1, 512, 12, 2560] bf16, context_mask [1, 512] bool, truncated) for one prompt."""
        import mlx.core as mx
        from shutter.families.krea2.model import EncoderLayer, TextEncoder
        tok = Tokenizer(self.dir / "tokenizer")
        ids, mask, truncated = tok(prompt)
        te = TextEncoder(build_layers=False, **self.te_cfg)
        W.load_into(te, self.te.load(self.te.names("embed_tokens."), nocache=True))
        h, cmask, pos = te.embed(mx.array(ids), mx.array(mask))
        mx.eval(h, cmask, *pos)
        del te
        captured = []
        for i in range(self.te_layers_used):
            self.check()
            layer = EncoderLayer(**self.te_cfg)
            W.load_into(layer, W.strip(self.te.load(self.te.names(f"layers.{i}."), nocache=True), f"layers.{i}."))
            h = layer(h, attention_mask=cmask, position_embeddings=pos)
            mx.eval(h)
            if i in self.capture_after:
                captured.append(h)
            del layer
        stacked = mx.stack(captured, axis=2)[:, TXT_PREFIX_LEN:]            # [1, 512, 12, 2560]
        ctx_mask = mx.array(mask[:, TXT_PREFIX_LEN:] != 0, dtype=mx.bool_)
        mx.eval(stacked, ctx_mask)
        del h, captured
        gc.collect()
        mx.clear_cache()
        return stacked, ctx_mask, truncated

    # ---- DiT
    def _dit_key(self) -> str:
        return f"krea2/{self.model_id}/dit"

    def _load_dit(self):
        """Build the 8-bit structure from the stored names and load shard by shard (shell + 28 blocks)."""
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_unflatten
        from shutter.families.krea2.model import SingleStreamDiT
        dit = SingleStreamDiT(**self.dit_cfg)
        qset = {n[:-len(".scales")] for n in self.dit_c.weight_map if n.endswith(".scales")}
        nn.quantize(dit, class_predicate=lambda p, m: {"bits": 8, "group_size": 64} if p in qset else False)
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
            dit.update(tree_unflatten(list(part.items())), strict=False)
            mx.eval(list(part.values()))
            del part
            mx.clear_cache()
        return dit

    def dit(self, loras: Optional[dict] = None):
        """The DiT with `loras` (read by lora.load_loras) set on it; none clears any adapters a warm model had."""
        from shutter.families.krea2 import lora as L
        loras = loras or {}
        if self.pool is not None:
            dit = self.pool.get(self._dit_key(), self._load_dit, self.dit_c.total_bytes())
        else:
            dit = self._load_dit()
        L.apply_resident(dit, loras)
        return dit

    # ---- VAE
    def _load_vae(self):
        from shutter.families.qwenimage import vae as qvae
        weights = self.vae_c.load(self.vae_c.names(), nocache=True)
        return qvae.build(weights, encoder=False)

    # ---- the whole request
    def generate(self, s: Settings, on_image: Optional[Callable[[int, int, np.ndarray], None]] = None) -> list[np.ndarray]:
        """uint8 RGB images [h, w, 3], one per seed. `on_image(i, seed, image)` is called as each is decoded."""
        import mlx.core as mx
        from shutter.families.krea2 import lora as L
        from shutter.families.krea2.model import PRECISION
        s = align(s)
        seeds = s.seeds
        cfg = float(s.guidance) > 0
        self.meter.mark("encode")
        self.report(0.0, "reading the prompt")
        cap, capmask, truncated = self.encode(s.prompt)
        if truncated:
            s.notes.append(f"the prompt is longer than {MAX_PROMPT_TOKENS} tokens: the end was cut off")
        neg = negmask = None
        if cfg:
            neg, negmask, _ = self.encode(s.negative_prompt if s.negative_prompt.strip() else " ")
        elif s.negative_prompt.strip():
            note = "negative prompt not used: Krea 2 Turbo runs without guidance (set guidance above 0 to use it)"
            if note not in s.notes:
                s.notes.append(note)
        self.check()
        self.meter.mark("load")
        self.report(0.04, "loading the image model")
        loras, self.lora_info = L.load_loras(s.loras)
        dit = self.dit(loras)
        h_lat, w_lat = s.height // LATENT_DOWN, s.width // LATENT_DOWN
        latents_out: list[Any] = []
        total = len(seeds) * s.steps
        done = 0
        pooled = self.pool is not None
        try:
            for seed in seeds:
                noise = mx.random.normal(shape=[1, LATENT_CHANNELS, h_lat, w_lat], key=mx.random.key(seed))
                noise = noise.astype(PRECISION)
                x, pos, mask = prepare(noise, int(cap.shape[1]), PATCH, capmask)
                if cfg:
                    _, unpos, unmask = prepare(noise, int(neg.shape[1]), PATCH, negmask)
                ts = timesteps(int(x.shape[1]), s.steps, mu=s.mu)
                img = x
                for tcurr, tprev in zip(ts[:-1], ts[1:]):
                    self.check()
                    self.meter.mark(f"denoise:{seed}:{done % s.steps}")
                    t = mx.full((1,), tcurr, dtype=PRECISION)
                    cond = dit(img=img, context=cap, t=t, pos=pos, mask=mask)
                    if cfg:
                        uncond = dit(img=img, context=neg, t=t, pos=unpos, mask=unmask)
                        v = cond + float(s.guidance) * (cond - uncond)
                    else:
                        v = cond
                    img = img + v * mx.array(tprev - tcurr, dtype=PRECISION)
                    mx.eval(img)
                    done += 1
                    self.report(0.06 + 0.86 * done / total,
                                f"step {done} of {total}" if len(seeds) == 1 else
                                f"image {seeds.index(seed) + 1} of {len(seeds)}, step {done % s.steps or s.steps} of "
                                f"{s.steps}")
                latents_out.append(unpatchify(img, h_lat, w_lat, PATCH))
                del img, x, noise, pos, mask
                if cfg:
                    del unpos, unmask
        finally:
            if pooled:
                L.apply_resident(dit, {})       # a warm model keeps no adapters from this request
        del dit
        gc.collect()
        mx.clear_cache()
        del cap, neg
        self.meter.mark("decode")
        self.report(0.93, "decoding")
        vae = self._load_vae()
        images = []
        for i, (seed, lat) in enumerate(zip(seeds, latents_out)):
            self.check()
            out = vae.decode(lat[:, :, None].astype(mx.float32))            # [1, 3, 1, h, w], not clipped
            out = mx.clip(out, -1.0, 1.0) * 0.5 + 0.5
            out = mx.squeeze(out, axis=2)                                    # [1, 3, h, w]
            arr = np.array(mx.transpose(out, (0, 2, 3, 1)).astype(mx.float32))[0]
            arr8 = (arr * 255.0).astype(np.uint8)                            # truncation, as reference `.byte()`
            images.append(arr8)
            if on_image:
                on_image(i, seed, arr8)
            del out, arr
        del vae, latents_out
        gc.collect()
        mx.clear_cache()
        self.meter.close()
        return images
