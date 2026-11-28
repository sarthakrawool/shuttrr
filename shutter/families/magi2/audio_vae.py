"""Stable Audio Open VAE decoder (Oobleck) in MLX, for MAGI-2's audio track.

Architecture from stable-audio-tools via Sand AI's ``inference/model/sa_audio_vae.py`` (Apache-2.0).
Weight norm is folded into plain weights at conversion time. MAGI-2 decodes 25 latents per second
(x2048 samples = 51.2 kHz) and resamples by 441/512 to 44.1 kHz.

Convert: ``python -m shutter.families.magi2.audio_vae convert SRC_DIR OUT_DIR``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

STRIDES = [2, 4, 4, 8, 8]
C_MULTS = [1, 2, 4, 8, 16]
CHANNELS = 128
LATENT = 64


def convert(src: Path, out: Path) -> dict:
    from shutter.core.stream import SafetensorsIndex
    from .stfile import write_aligned

    idx = SafetensorsIndex([str(Path(src) / "model.safetensors")], nocache=True)
    pre = "pretransform.model.decoder."
    names = [n for n in idx.names() if n.startswith(pre)]
    tensors = {}
    for n in names:
        k = n[len(pre):]
        if k.endswith("weight_v"):
            base = k[: -len("weight_v")]
            v = idx.read(n).astype(np.float32)
            g = idx.read(pre + base + "weight_g").astype(np.float32)
            norm = np.sqrt((v.astype(np.float64) ** 2).sum(axis=tuple(range(1, v.ndim)), keepdims=True))
            w = (g * v / norm).astype(np.float32)
            tensors[base + "weight"] = w
        elif k.endswith("weight_g"):
            continue
        else:
            tensors[k] = idx.read(n).astype(np.float32)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_aligned(str(out / "decoder.safetensors"),
                  {k: ("F32", v.shape, memoryview(np.ascontiguousarray(v).reshape(-1).view(np.uint8))) for k, v in tensors.items()})
    (out / "shuttrr.json").write_text(json.dumps({"format": "shuttrr-sa-audio-vae-decoder", "format_version": 1,
                                                  "sample_rate": 44100, "downsampling_ratio": 2048}, indent=2))
    idx.close()
    return {"tensors": len(tensors)}


def _snake(x, alpha, beta):
    import mlx.core as mx

    a = mx.exp(alpha)
    b = mx.exp(beta)
    return x + (1.0 / (b + 1e-9)) * mx.power(mx.sin(x * a), 2)


class OobleckDecoder:
    """Channels-last ([1, L, C]) decoder; weights from ``decoder.safetensors``."""

    def __init__(self, model_dir: Path):
        import mlx.core as mx

        from .stfile import load_nocache

        # page aligned F_NOCACHE read (mx.load would leave the 312 MB in the page cache)
        self.w = load_nocache(str(Path(model_dir) / "decoder.safetensors"))
        self._snake = mx.compile(_snake)

    def _conv(self, x, key: str, pad: int, dil: int = 1, bias: bool = True):
        import mlx.core as mx

        w = self.w[key + "weight"]  # torch [out, in, k] -> mlx [out, k, in]
        y = mx.conv1d(x, w.transpose(0, 2, 1), stride=1, padding=pad, dilation=dil)
        if bias and (key + "bias") in self.w:
            y = y + self.w[key + "bias"]
        return y

    def _convT(self, x, key: str, stride: int):
        import mlx.core as mx

        w = self.w[key + "weight"]  # torch [in, out, k] -> mlx [out, k, in]
        pad = math.ceil(stride / 2)
        y = mx.conv_transpose1d(x, w.transpose(1, 2, 0), stride=stride, padding=pad)
        return y + self.w[key + "bias"]

    def _res(self, x, key: str, dil: int):
        y = self._snake(x, self.w[key + "layers.0.alpha"], self.w[key + "layers.0.beta"])
        y = self._conv(y, key + "layers.1.", pad=3 * dil, dil=dil)
        y = self._snake(y, self.w[key + "layers.2.alpha"], self.w[key + "layers.2.beta"])
        y = self._conv(y, key + "layers.3.", pad=0)
        return x + y

    def __call__(self, z):
        """z: [L, 64] latents -> [samples, 2] waveform (at 2048 x latent rate)."""
        import mlx.core as mx

        x = z.astype(mx.float32)[None]
        x = self._conv(x, "layers.0.", pad=3)
        n = len(STRIDES)
        for bi in range(n):
            stride = STRIDES[n - 1 - bi]
            k = f"layers.{bi + 1}.layers."
            x = self._snake(x, self.w[k + "0.alpha"], self.w[k + "0.beta"])
            x = self._convT(x, k + "1.", stride)
            for j, d in enumerate((1, 3, 9)):
                x = self._res(x, f"{k}{2 + j}.", d)
            mx.eval(x)
        k = f"layers.{n + 1}."
        x = self._snake(x, self.w[k + "alpha"], self.w[k + "beta"])
        x = self._conv(x, f"layers.{n + 2}.", pad=3, bias=False)
        return x[0]


def resample_fft(audio: np.ndarray, factor: float) -> np.ndarray:
    """scipy.signal.resample (FFT) along axis 0, numpy only."""
    n = audio.shape[0]
    m = int(n * factor)
    spec = np.fft.rfft(audio, axis=0)
    keep = m // 2 + 1
    out = np.zeros((keep,) + spec.shape[1:], dtype=spec.dtype)
    k = min(keep, spec.shape[0])
    out[:k] = spec[:k]
    y = np.fft.irfft(out, n=m, axis=0) * (m / n)
    return y.astype(np.float32)


HALO = 24  # latents of context per side; the decoder's receptive field is ~10 latents (see decode_audio)
SAMPLES_PER_LATENT = 2048


def decode_audio(model_dir: Path, latents, chunk: int = 0, halo: int = HALO) -> tuple:
    """latents [L, 64] (25/s) -> (waveform [N, 2] float32 at 44.1 kHz, 44100).

    chunk > 0 decodes ``chunk`` latents at a time with ``halo`` latents of context on each side and keeps only the
    middle (peak memory scales with chunk + 2 * halo instead of L). Receptive field per side, in latents: first
    conv 3, then per upsampling block one input sample + 39 output samples of dilated convs (1 + 3 + 9) * 3,
    i.e. 3 + (1 + 39/8) + (1/8 + 39/64) + ... ~= 9.9, so 24 leaves a wide margin. All windows have the same length
    (chunk + 2 * halo); with chunk 64 the result was bit-identical to the whole-clip decode in tests (MLX switches
    conv kernels for short inputs, which is why windows never shrink at the edges)."""
    import mlx.core as mx

    dec = OobleckDecoder(model_dir)
    L = int(latents.shape[0])
    if not chunk or chunk >= L:
        wav = dec(latents)
        mx.eval(wav)
        a = np.array(wav)
    else:
        parts = []
        win = min(L, chunk + 2 * halo)
        for s0 in range(0, L, chunk):
            s1 = min(L, s0 + chunk)
            # every window has the same length (edge windows slide inward): MLX picks its conv kernels by size,
            # and short edge windows (< ~88 latents) came out with different rounding
            a0 = min(max(0, s0 - halo), L - win)
            a1 = a0 + win
            y = dec(latents[a0:a1])
            y = y[(s0 - a0) * SAMPLES_PER_LATENT:(s1 - a0) * SAMPLES_PER_LATENT]
            mx.eval(y)
            parts.append(np.array(y))
            del y
        a = np.concatenate(parts, 0)
    del dec
    return resample_fft(a, 441 / 512), 44100


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a and a[0] == "convert":
        print(convert(Path(a[1]), Path(a[2])))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
