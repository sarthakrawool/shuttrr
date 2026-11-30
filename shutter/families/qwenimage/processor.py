"""Everything around the networks for Qwen-Image-Edit-2511 (diffusers 0.43 QwenImageEditPlusPipeline): picture sizes,
the prompt template, the Qwen2-VL picture processor, the flow-match schedule, latent packing.

Host-side only (numpy / PIL / tokenizers); no MLX import at module level so the adapter can size requests cheaply.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

CONDITION_IMAGE_SIZE = 384 * 384      # what the picture reader sees (by area)
VAE_IMAGE_SIZE = 1024 * 1024          # what each reference picture is encoded at (by area)
SIZE_MULTIPLE = 16                    # VAE 8x * patch 2
DROP_IDX = 64                         # tokens of the system prompt dropped from the encoder output
PROMPT_TEMPLATE = (
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, "
    "background), then explain how the user's text instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency with the original input where appropriate."
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
IMG_PROMPT = "Picture {}: <|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PAD = "<|image_pad|>"

#: Qwen2-VL picture processor (processor/preprocessor_config.json)
PATCH, MERGE, TEMPORAL = 14, 2, 2
MIN_PIXELS, MAX_PIXELS = 3136, 12845056
IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def calculate_dimensions(target_area: int, ratio: float) -> tuple[int, int]:
    """(width, height) of about `target_area` pixels at `ratio`, multiples of 32 (diffusers)."""
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return int(round(width / 32) * 32), int(round(height / 32) * 32)


def output_size(first_ref_wh: tuple[int, int], width: Optional[int], height: Optional[int]) -> tuple[int, int]:
    """diffusers: default 1 MP at the aspect of the last reference picture; always multiples of 16."""
    cw, ch = calculate_dimensions(1024 * 1024, first_ref_wh[0] / first_ref_wh[1])
    w, h = int(width or cw), int(height or ch)
    return w // SIZE_MULTIPLE * SIZE_MULTIPLE, h // SIZE_MULTIPLE * SIZE_MULTIPLE


def load_rgb(path) -> "PIL.Image.Image":
    from PIL import Image, ImageOps
    im = Image.open(str(Path(path).expanduser()))
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def resize(im, w: int, h: int):
    """diffusers VaeImageProcessor.resize: PIL, Lanczos."""
    from PIL import Image
    return im.resize((int(w), int(h)), resample=Image.LANCZOS)


def vae_input(im, size: Optional[tuple[int, int]] = None) -> tuple[np.ndarray, tuple[int, int]]:
    """A reference picture for the VAE encoder: 1 MP by area, multiples of 32 (diffusers), or `size` (w, h) (mflux
    encodes it at the output size), Lanczos, [-1, 1], [1, 3, 1, H, W] float32."""
    w, h = size or calculate_dimensions(VAE_IMAGE_SIZE, im.size[0] / im.size[1])
    a = np.asarray(resize(im, w, h), dtype=np.float32) / 255.0
    a = a * 2.0 - 1.0
    return a.transpose(2, 0, 1)[None, :, None], (w, h)


def smart_resize(h: int, w: int, factor: int = PATCH * MERGE, min_pixels: int = MIN_PIXELS,
                 max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """transformers Qwen2-VL smart_resize."""
    hb = max(factor, round(h / factor) * factor)
    wb = max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def vl_input(im, first_resample: str = "lanczos") -> tuple[np.ndarray, tuple[int, int, int]]:
    """A reference picture for the picture reader: ~384x384 by area (Lanczos, diffusers), then the Qwen2-VL processor
    (smart resize to multiples of 28, bicubic; rescale, CLIP normalize; 2 identical frames; 14x14 patches in 2x2
    merge order). Returns (patches [N, 3*2*14*14] float32, grid (t, h, w) in patches)."""
    from PIL import Image
    cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, im.size[0] / im.size[1])
    if first_resample == "bicubic":           # mflux's tokenizer
        im = im.resize((cw, ch), resample=Image.BICUBIC)
    else:                                     # diffusers' VaeImageProcessor.resize
        im = resize(im, cw, ch)
    rh, rw = smart_resize(im.size[1], im.size[0])
    if (rw, rh) != im.size:
        im = im.resize((rw, rh), resample=Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - IMAGE_MEAN) / IMAGE_STD
    a = a.transpose(2, 0, 1)[None]                              # [1, C, H, W]
    a = np.concatenate([a] * TEMPORAL, axis=0)                  # [2, C, H, W]
    gt, gh, gw = 1, rh // PATCH, rw // PATCH
    c = a.shape[1]
    p = a.reshape(gt, TEMPORAL, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    p = p.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return p.reshape(gt * gh * gw, c * TEMPORAL * PATCH * PATCH).astype(np.float32), (gt, gh, gw)


class Tokenizer:
    """Qwen2 tokenizer from the build's tokenizer/tokenizer.json (the special tokens are added tokens)."""

    def __init__(self, folder: Path):
        from tokenizers import Tokenizer as HF
        self.tok = HF.from_file(str(Path(folder) / "tokenizer.json"))

    def prompt_ids(self, prompt: str, grids: Sequence[tuple[int, int, int]], picture_prefix: bool = True) -> list[int]:
        """The edit prompt with one "Picture i:" per reference picture (diffusers EditPlus; mflux 0.24's edit tokenizer
        leaves the prefix out), each image pad expanded to its token count."""
        tmpl = IMG_PROMPT if picture_prefix else "<|vision_start|><|image_pad|><|vision_end|>"
        pics = "".join(tmpl.format(i + 1) for i in range(len(grids)))
        text = PROMPT_TEMPLATE.format(pics + prompt)
        for t, h, w in grids:
            text = text.replace(IMAGE_PAD, "<|placeholder|>" * (t * h * w // (MERGE * MERGE)), 1)
        text = text.replace("<|placeholder|>", IMAGE_PAD)
        return self.tok.encode(text, add_special_tokens=False).ids


# ---- schedule (diffusers FlowMatchEulerDiscreteScheduler with the pipeline's sigmas and mu)

@dataclass
class Schedule:
    base_shift: float = 0.5
    max_shift: float = 0.9
    base_seq: int = 256
    max_seq: int = 8192
    shift_terminal: Optional[float] = 0.02

    @classmethod
    def official(cls) -> "Schedule":
        """scheduler/scheduler_config.json of Qwen-Image-Edit-2511."""
        return cls()

    @classmethod
    def lightning(cls) -> "Schedule":
        """Qwen-Image-Lightning's scheduler: a fixed shift of 3 (base = max shift = log 3), no terminal stretch."""
        return cls(base_shift=math.log(3), max_shift=math.log(3), shift_terminal=None)

    def mu(self, seq_len: int) -> float:
        m = (self.max_shift - self.base_shift) / (self.max_seq - self.base_seq)
        b = self.base_shift - m * self.base_seq
        return seq_len * m + b

    def sigmas(self, steps: int, seq_len: int) -> np.ndarray:
        """steps + 1 float32 sigmas (the last is 0)."""
        s = np.linspace(1.0, 1.0 / steps, steps).astype(np.float32)
        mu = np.float32(self.mu(seq_len))
        s = (np.exp(mu) / (np.exp(mu) + (1.0 / s - 1.0) ** 1.0)).astype(np.float32)
        if self.shift_terminal:
            one_minus = (1.0 - s).astype(np.float32)
            scale = one_minus[-1] / np.float32(1.0 - self.shift_terminal)
            s = (1.0 - one_minus / scale).astype(np.float32)
        return np.concatenate([s, np.zeros(1, dtype=np.float32)]).astype(np.float32)


# ---- latent packing (diffusers _pack_latents / _unpack_latents), numpy-free shapes for MLX arrays

def pack(lat, h_lat: int, w_lat: int):
    """[1, 16, 1, h, w] -> [1, (h/2)(w/2), 64]."""
    b, c = lat.shape[0], lat.shape[1]
    x = lat.reshape(b, c, h_lat // 2, 2, w_lat // 2, 2)
    x = x.transpose(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h_lat // 2) * (w_lat // 2), c * 4)


def unpack(x, height: int, width: int):
    """[1, (h/2)(w/2), 64] -> [1, 16, 1, h, w] (h, w latent = pixels / 8)."""
    b, _, ch = x.shape
    h, w = 2 * (height // 16), 2 * (width // 16)
    x = x.reshape(b, h // 2, w // 2, ch // 4, 2, 2)
    x = x.transpose(0, 3, 1, 4, 2, 5)
    return x.reshape(b, ch // 4, 1, h, w)
