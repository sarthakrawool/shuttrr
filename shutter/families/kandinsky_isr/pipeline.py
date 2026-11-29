"""Kandinsky ImageSR 2.0 on MLX: one flow step per 1024-pixel output tile, tiles blended with Hanning windows.

The arithmetic is the reference pipeline's (kandinsky-image-sr `KandinskyImageSRPipeline.__call__`, MIT):

    lq tile (input pixels, replicate-padded up to one tile)  --bicubic x f (torch's kernel, A=-0.75)-->  1024 px tile
    VAE encode (posterior mean) * 0.3611  ->  lq latent [128, 128, 16]
    velocity = DiT(lq latent, strength t)           (one call, text free, tables indexed by t)
    corrected = lq - t * velocity ;  VAE decode(corrected / 0.3611) -> (clamp(-1, 1) + 1) / 2
    accumulate tile * boundary-aware Hann window ;  divide by the summed windows ;  crop to input * f

What Shuttrr changes is the order of the work, not the work. The tiles go through each stage together
("block-major"): every tile is encoded, then every DiT block runs over every tile before the next block, then every
tile is decoded. Each tile still goes through the same ops in calls of the same size (`tile_batch`), so the picture
is the same bit for bit on every memory step; but the DiT's weights are needed one block at a time for the whole
picture, so a streamed step reads the 7.9 GB of blocks from the SSD once per picture (per `group` of tiles) instead
of once per tile, and the VAE encoder, the DiT and the VAE decoder are never in memory together.

Memory steps (RUNGS): resident keeps the DiT warm between requests; staged loads it for the request and frees it
before the decode; stream_wide / stream_tight read its 50 blocks from the SSD with 8 / 2 in memory.
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from shutter.families.kandinsky_isr import weights as W

GB = 1024**3

RUNGS: dict[str, dict[str, Any]] = {
    "resident": {"window": 0, "keep_dit": True},
    "split": {"window": 0, "keep_dit": True},
    "staged": {"window": 0, "keep_dit": False},
    "stream_wide": {"window": 8, "keep_dit": False},
    "stream_tight": {"window": 2, "keep_dit": False},
}

CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
LEGACY_X1_CREATIVITY_TIMESTEPS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10)
#: tiles carried through the DiT together (the hidden states of a group: n x 4096 x 2560 bf16 = 21 MB per tile)
DEFAULT_GROUP = 32


# ---------------------------------------------------------------------------------------------------------------------
# tiling helpers (numpy; the reference's torch ops, same arithmetic)
# ---------------------------------------------------------------------------------------------------------------------

def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(img: np.ndarray, tile: int) -> tuple[np.ndarray, int, int]:
    """img [H, W, 3] -> replicate-padded bottom/right up to `tile` (F.pad mode='replicate')."""
    h, w = img.shape[:2]
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph == 0 and pw == 0:
        return img, h, w
    return np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge"), h, w


def boundary_aware_window(h: int, w: int, *, top: bool, bottom: bool, left: bool, right: bool) -> np.ndarray:
    wy = (0.5 - 0.5 * np.cos(2 * math.pi * np.arange(h, dtype=np.float32) / h)).astype(np.float32)
    wx = (0.5 - 0.5 * np.cos(2 * math.pi * np.arange(w, dtype=np.float32) / w)).astype(np.float32)
    if top:
        wy[: h // 2] = 1.0
    if bottom:
        wy[h // 2:] = 1.0
    if left:
        wx[: w // 2] = 1.0
    if right:
        wx[w // 2:] = 1.0
    return wy[:, None] * wx[None, :]


def _cubic(x: np.ndarray, a: float = -0.75) -> np.ndarray:
    x = np.abs(x)
    return np.where(x <= 1, ((a + 2) * x - (a + 3)) * x * x + 1,
                    np.where(x < 2, ((a * x - 5 * a) * x + 8 * a) * x - 4 * a, 0.0))


def bicubic_matrix(n_in: int, n_out: int) -> np.ndarray:
    """[n_out, n_in] float32 weights of torch's upsample_bicubic2d (align_corners=False, A=-0.75, edge indices
    clamped), so resizing is M_y @ img @ M_x.T."""
    scale = n_in / n_out
    src = (np.arange(n_out, dtype=np.float64) + 0.5) * scale - 0.5
    i0 = np.floor(src).astype(np.int64)
    t = src - i0
    m = np.zeros((n_out, n_in), dtype=np.float64)
    for k in range(-1, 3):
        idx = np.clip(i0 + k, 0, n_in - 1)
        np.add.at(m, (np.arange(n_out), idx), _cubic(t - k))
    return m.astype(np.float32)


def bicubic(tile: np.ndarray, size: int) -> np.ndarray:
    """tile [h, w, 3] float32 -> [size, size, 3] (F.interpolate(mode='bicubic', align_corners=False))."""
    h, w = tile.shape[:2]
    my, mx_ = bicubic_matrix(h, size), bicubic_matrix(w, size)
    return np.einsum("oh,hwc,pw->opc", my, tile, mx_, optimize=True).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# input pictures
# ---------------------------------------------------------------------------------------------------------------------

def load_rgb(path_or_image) -> np.ndarray:
    """A picture -> [H, W, 3] float32 in [0, 1]: EXIF orientation applied and an embedded ICC profile converted to
    sRGB (kandinsky-image-sr image_processor.to_srgb), 16-bit and alpha inputs flattened to 8-bit RGB as Pillow does."""
    import io
    from PIL import Image, ImageCms, ImageOps
    img = Image.open(path_or_image) if isinstance(path_or_image, (str, Path)) else path_or_image
    img = ImageOps.exif_transpose(img)
    prof = img.info.get("icc_profile")
    if prof:
        img.load()
        try:
            src = ImageCms.getOpenProfile(io.BytesIO(prof))
            if ImageCms.getProfileDescription(src).strip().lower().startswith("srgb"):
                img = img.convert("RGB")
            else:
                if img.mode in ("L", "LA"):
                    img = img.convert("L")
                elif img.mode not in ("RGB", "CMYK"):
                    img = img.convert("RGB")
                img = ImageCms.profileToProfile(img, src, ImageCms.createProfile("sRGB"),
                                                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                                outputMode="RGB")
        except ImageCms.PyCMSError:
            img = img.convert("RGB")
    else:
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def to_uint8(x: np.ndarray) -> np.ndarray:
    """[H, W, 3] float in [0, 1] -> uint8 the way the reference does it (x*255, clamp, truncate)."""
    return np.clip(x * 255.0, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Settings:
    upscale_factor: int = 2
    timestep: float = 0.15
    overlap: float = 0.25
    tile_batch: int = 1
    group: int = DEFAULT_GROUP
    notes: list[str] = field(default_factory=list)


def resolve_timestep(factor: int, one_step_t: Optional[float], creativity: Optional[int],
                     defaults: dict[str, float], baked: list[float]) -> float:
    if one_step_t is not None and creativity is not None:
        raise ValueError("one_step_t and creativity both set the strength: use one of them, not both")
    if creativity is not None:
        if type(creativity) is not int or not 0 <= creativity <= 8:
            raise ValueError(f"creativity must be a whole number from 0 to 8, got {creativity!r}")
        values = CREATIVITY_TIMESTEPS[factor]
        if factor == 1 and abs(float(defaults.get("1", 0)) - LEGACY_X1_CREATIVITY_TIMESTEPS[4]) < 1e-9:
            values = LEGACY_X1_CREATIVITY_TIMESTEPS
        t = float(values[creativity])
    elif one_step_t is None:
        t = float(defaults.get(str(factor), CREATIVITY_TIMESTEPS[factor][4]))
    else:
        t = float(one_step_t)
    if not 0.0 < t < 1.0:
        raise ValueError(f"one_step_t must be a strength between 0 and 1, got {t:g}")
    if baked and not any(abs(t - b) <= 1e-6 for b in baked):
        raise ValueError(f"{t:g} is not one of the strengths this Kandinsky ImageSR model is baked to. Leave "
                         f"one_step_t out for the calibrated strength of x{factor}, use creativity (0 to 8), or "
                         f"pick one of: {', '.join(f'{b:g}' for b in baked)}.")
    return t


def tile_grid(h: int, w: int, factor: int, tile: int, overlap: float) -> dict[str, Any]:
    """The reference's tile layout for an input of h x w: positions in input pixels."""
    lq_tile = tile // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    ph, pw = max(h, lq_tile), max(w, lq_tile)
    tops = tile_positions(ph, lq_tile, stride)
    lefts = tile_positions(pw, lq_tile, stride)
    return {"lq_tile": lq_tile, "stride": stride, "tops": tops, "lefts": lefts, "padded": (ph, pw),
            "cells": [(r, c) for r in range(len(tops)) for c in range(len(lefts))]}


class Meter:
    """Seconds and MLX peak per stage."""

    def __init__(self):
        self.records: list[dict[str, Any]] = []
        self._name: Optional[str] = None
        self._t0 = 0.0

    def mark(self, name: str) -> None:
        import mlx.core as mx
        self.close()
        self._name, self._t0 = name, time.time()
        try:
            mx.reset_peak_memory()
        except Exception:
            pass

    def close(self) -> None:
        import mlx.core as mx
        if self._name is None:
            return
        try:
            peak = int(mx.get_peak_memory())
        except Exception:
            peak = 0
        self.records.append({"stage": self._name, "seconds": round(time.time() - self._t0, 3), "peak_bytes": peak})
        self._name = None

    def summary(self) -> dict[str, Any]:
        self.close()
        peak = max((r["peak_bytes"] for r in self.records), default=0)
        by = {}
        for r in self.records:
            k = r["stage"].split(":")[0]
            by[k] = round(by.get(k, 0.0) + r["seconds"], 3)
        return {"peak_bytes": peak, "stage_seconds": by}


# ---------------------------------------------------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------------------------------------------------

class ISRPipeline:
    def __init__(self, model_dir: Path, model_id: str = "kandinsky-imagesr", *, pool=None,
                 report: Optional[Callable[[float, str], None]] = None,
                 check_cancelled: Optional[Callable[[], None]] = None, meter: Optional[Meter] = None,
                 bits: Optional[int] = None, dtype: str = "bfloat16", encoder_dtype: Optional[str] = None):
        self.f = W.Folder(Path(model_dir))
        #: compute dtype: bfloat16 (default, as the reference pipeline) or float32 (parity tests; TF32 matmuls on GPU)
        self.dtype = dtype
        #: the VAE encoder's dtype: float32 by default. Measured on a 1024 tile (M5 Max): the bf16 encoder is 0.19
        #: off a float32 encode (13 % of the latent's scale), float32 (TF32 matmuls) 0.010; its convs run in row
        #: strips, so float32 costs ~0.15 s per tile and no extra peak worth noting
        import os
        self.encoder_dtype = ("float32" if dtype == "float32" else
                              encoder_dtype or os.environ.get("SHUTTER_KISR_ENCODER", "float32"))
        self.model_id = model_id
        self.pool = pool
        self.report = report or (lambda p, s: None)
        self.check = check_cancelled or (lambda: None)
        self.meter = meter or Meter()
        #: 8 = quantize the block linears to 8-bit as they load (a lossy, labelled option); None = as stored
        self.bits = bits if bits and self.f.bits == 16 else None
        self.kw = self.f.model_kwargs()
        self.stream_stats: dict[str, Any] = {}

    # ---- facts
    @property
    def tile_size(self) -> int:
        return int(self.kw["baked_latent_size"]) * 8

    @property
    def factors(self) -> list[int]:
        return [int(v) for v in self.f.index.get("upscale_factors") or [2, 4]]

    def timestep_index(self, t: float) -> int:
        for i, b in enumerate(self.f.baked_timesteps):
            if abs(t - b) <= 1e-6:
                return i
        raise ValueError(f"strength {t:g} is not baked into this model")

    def part_sizes(self) -> dict[str, int]:
        q = 0.53 if (self.bits == 8 or self.f.bits == 8) and self.f.bits != 8 else 1.0
        block = int(self.f.block_bytes() * q)
        n = self.f.n_blocks()
        return {"dit": int(self.f.dit_bytes(lambda x: W.block_of(x) is None)) + n * block, "dit_block": block,
                "dit_blocks": n, "vae": self.f.vae_bytes()}

    # ---- DiT
    def _dit_key(self) -> str:
        return f"kisr/{self.model_id}/dit{'/q8' if self.bits == 8 else ''}"

    def _quantize(self, module) -> None:
        if self.bits != 8:
            return
        import mlx.nn as nn
        nn.quantize(module, group_size=64, bits=8,
                    class_predicate=lambda p, m: isinstance(m, nn.Linear) and p.endswith(W.QUANT_TARGETS))

    def _cast(self, module) -> None:
        """float32 runs: every float parameter float32 except the baked bf16 modulation table (as stored)."""
        if self.dtype != "float32":
            return
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten
        new = [(k, v.astype(mx.float32)) for k, v in tree_flatten(module.parameters())
               if v.dtype in (mx.bfloat16, mx.float16) and not k.endswith("visual_modulation_table")]
        module.update(tree_unflatten(new), strict=False)

    def _load_dit(self, build_blocks: bool):
        import mlx.core as mx
        from shutter.families.kandinsky_isr.model import Transformer
        dit = Transformer(build_blocks=False, **self.kw)
        W.load_module(dit, self.f.read_dit(self.f.dit_names(lambda n: W.block_of(n) is None)))
        self._cast(dit)
        if build_blocks:
            blocks = []
            for i in range(self.kw["num_visual_blocks"]):
                self.check()
                b = dit.new_block()
                W.load_module(b, W.strip(self.f.read_dit(self.f.dit_names(lambda n, i=i: W.block_of(n) == i)),
                                         f"visual_transformer_blocks.{i}."))
                self._quantize(b)
                self._cast(b)
                mx.eval(b.parameters())
                blocks.append(b)
            dit.visual_transformer_blocks = blocks
        mx.eval(dit.parameters())
        return dit

    def dit(self, rung: str):
        """(transformer, block runner, release()). The runner is `run(x, t_index, cos, sin) -> x` over all blocks."""
        r = RUNGS[rung]
        key = self._dit_key()
        if self.pool is not None and key in self.pool:
            dit = self.pool.get(key, lambda: self._load_dit(True), self.part_sizes()["dit"])
            return dit, self._resident_runner(dit), (lambda: None)
        if r["window"]:
            dit = self._load_dit(False)
            runner = self._streamed_runner(dit, r["window"])
            return dit, runner, runner.close
        if self.pool is not None and r["keep_dit"]:
            dit = self.pool.get(key, lambda: self._load_dit(True), self.part_sizes()["dit"])
        else:
            dit = self._load_dit(True)
        return dit, self._resident_runner(dit), (lambda: None)

    @staticmethod
    def _resident_runner(dit):
        class Run:
            def blocks(self, apply):
                for i, b in enumerate(dit.visual_transformer_blocks):
                    apply(b, i)

            def close(self):
                pass
        return Run()

    def _streamed_runner(self, dit, window: int):
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten
        from shutter.core.stream import BlockStreamer, group_names_by_block
        ix = self.f.dit_index
        groups, _ = group_names_by_block(ix.names(), pattern=r"^(visual_transformer_blocks)\.(\d+)\.")
        streamer = BlockStreamer(ix, groups, window=window, readahead=max(1, window - 1), cyclic=True, nocache=True)
        pipe = self
        n_shells = 2 if window > 1 else 1
        shells = [dit.new_block() for _ in range(n_shells)]
        sample = W.strip(self.f.read_dit(groups[0]), "visual_transformer_blocks.0.")
        for sh in shells:
            W.load_module(sh, dict(sample))
            self._quantize(sh)
        del sample
        placeholder = mx.zeros((0,), dtype=mx.float32)
        prefix_len = len("visual_transformer_blocks.")

        class Run:
            def blocks(self, apply):
                for i in range(len(groups)):
                    sh = shells[i % n_shells]
                    with streamer.block(i) as tensors:
                        local = {n[prefix_len:].split(".", 1)[1]: a for n, a in tensors.items()}
                        if pipe.bits == 8:
                            fresh = dit.new_block()
                            W.load_module(fresh, local)
                            pipe._quantize(fresh)
                            local = dict(tree_flatten(fresh.parameters()))
                            del fresh
                        sh.update(tree_unflatten(list(local.items())), strict=False)
                        apply(sh, i)
                        sh.update(tree_unflatten([(k, placeholder) for k in local]), strict=False)
                        local = tensors = None

            def close(self):
                pipe.stream_stats = streamer.stats()
                streamer.close()
        return Run()

    # ---- VAE
    def _load_vae(self, encoder: bool, decoder: bool):
        import mlx.core as mx
        from shutter.families.kandinsky_isr.model import VAE
        vae = VAE(with_encoder=encoder, with_decoder=decoder)
        W.load_module(vae, self.f.read_vae(encoder=encoder, decoder=decoder))
        # the decoder runs in bf16 like the reference's bf16 pipeline; the encoder in self.encoder_dtype
        vae.set_dtype(mx.float32 if self.dtype == "float32" else mx.bfloat16)
        if encoder and self.encoder_dtype == "float32":
            vae.encoder.set_dtype(mx.float32)
        mx.eval(vae.parameters())
        return vae

    def encode(self, vae, tiles: np.ndarray):
        """tiles [B, 1024, 1024, 3] in [0, 1] -> lq latents [B, 128, 128, 16] float32, scaled."""
        import mlx.core as mx
        x = mx.array(tiles * 2.0 - 1.0).astype(mx.float32 if self.encoder_dtype == "float32" else mx.bfloat16)
        lat = vae.encoder.mean(x).astype(mx.float32) * float(vae.scaling_factor)
        mx.eval(lat)
        return lat

    def decode(self, vae, latents) -> np.ndarray:
        """corrected latents [B, 128, 128, 16] float32 -> pixels [B, 1024, 1024, 3] float32 in [0, 1]."""
        import mlx.core as mx
        from shutter.families.zimage.vae_decode import VAEBlockDecoder

        class _Plain:      # the reference divides by the scale only (no shift) before vae.decode
            scaling_factor, shift_factor = 1.0, 0.0
        _Plain.decoder = vae.decoder
        outs = []
        for b in range(latents.shape[0]):
            f32 = self.dtype == "float32"
            z = (latents[b:b + 1] / float(vae.scaling_factor)).astype(mx.float32 if f32 else mx.bfloat16)
            img = VAEBlockDecoder.decode(_Plain, mx.transpose(z, (0, 3, 1, 2)), strips=not f32, resnet_norm_fp32=f32)
            img = (mx.clip(img.astype(mx.float32), -1.0, 1.0) + 1.0) * 0.5
            outs.append(np.array(mx.transpose(img, (0, 2, 3, 1)))[0])
            del img
        return np.stack(outs)

    # ---- the request
    def upscale(self, image: np.ndarray, s: Settings, rung: str = "staged",
                progress: Optional[Callable[[float, str], None]] = None) -> np.ndarray:
        """image [H, W, 3] float32 in [0, 1] -> [H*f, W*f, 3] float32 in [0, 1]."""
        import mlx.core as mx
        rep = progress or self.report
        f = int(s.upscale_factor)
        tile = self.tile_size
        t_index = self.timestep_index(s.timestep)
        g = tile_grid(image.shape[0], image.shape[1], f, tile, s.overlap)
        padded, oh, ow = pad_to_min_tile(image, g["lq_tile"])
        cells = g["cells"]
        n = len(cells)
        tb = max(1, int(s.tile_batch))
        group = max(tb, int(s.group) // tb * tb)
        out_h, out_w = padded.shape[0] * f, padded.shape[1] * f
        acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        wsum = np.zeros((out_h, out_w, 1), dtype=np.float32)
        lt = g["lq_tile"]

        def lq(cell):
            r, c = cell
            t0, l0 = g["tops"][r], g["lefts"][c]
            x = padded[t0:t0 + lt, l0:l0 + lt]
            return np.clip(bicubic(x, tile) if f != 1 else x, 0.0, 1.0)

        done = [0]
        total = 3 * n

        def tick(label):
            done[0] += 1
            rep(0.05 + 0.9 * done[0] / total, label)

        for g0 in range(0, n, group):
            part = cells[g0:g0 + group]
            # 1) encode
            self.meter.mark("encode")
            vae = self._load_vae(encoder=True, decoder=False)
            lqs = []
            for i in range(0, len(part), tb):
                self.check()
                lqs.append(self.encode(vae, np.stack([lq(c) for c in part[i:i + tb]])))
                for _ in part[i:i + tb]:
                    tick(f"reading tile {g0 + len(lqs) * tb} of {n}" if False else f"encoding tiles ({n} in all)")
            del vae
            gc.collect()
            mx.clear_cache()
            # 2) the DiT, block-major
            self.meter.mark("load")
            dit, runner, release = self.dit(rung)
            self.meter.mark("denoise")
            try:
                xs, grid = [], None
                for z in lqs:
                    x, grid = dit.embed(z)
                    mx.eval(x)
                    xs.append(x)
                cos, sin = dit.rope(grid)
                mx.eval(cos, sin)
                nb = len(dit.visual_transformer_blocks) or self.kw["num_visual_blocks"]

                def apply(block, bi):
                    self.check()
                    for j in range(len(xs)):
                        xs[j] = block(xs[j], t_index, cos, sin)
                        mx.eval(xs[j])
                    rep(0.05 + 0.9 * (done[0] + len(part) * (bi + 1) / nb) / total,
                        f"upscaling: block {bi + 1} of {nb}" + (f", tiles {g0 + 1}-{g0 + len(part)} of {n}"
                                                               if n > len(part) else ""))
                runner.blocks(apply)
                corrected = []
                for x, z in zip(xs, lqs):
                    v = dit.head(x, t_index, grid)
                    c = z - s.timestep * v
                    mx.eval(c)
                    corrected.append(c)
                done[0] += len(part)
                del xs
            finally:
                release()
            del dit, runner
            gc.collect()
            mx.clear_cache()
            # 3) decode + blend
            self.meter.mark("decode")
            vae = self._load_vae(encoder=False, decoder=True)
            k = 0
            for c in corrected:
                pix = self.decode(vae, c)
                for b in range(pix.shape[0]):
                    self.check()
                    r, col = part[k]
                    k += 1
                    win = boundary_aware_window(tile, tile, top=r == 0, bottom=r == len(g["tops"]) - 1,
                                                left=col == 0, right=col == len(g["lefts"]) - 1)[..., None]
                    top_hr, left_hr = g["tops"][r] * f, g["lefts"][col] * f
                    acc[top_hr:top_hr + tile, left_hr:left_hr + tile] += pix[b] * win
                    wsum[top_hr:top_hr + tile, left_hr:left_hr + tile] += win
                    tick(f"decoding tile {g0 + k} of {n}")
            del vae, corrected, lqs
            gc.collect()
            mx.clear_cache()
        self.meter.close()
        return (acc / np.maximum(wsum, 1e-6))[: oh * f, : ow * f]

    def close(self) -> None:
        self.f.close()
