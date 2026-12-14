"""Ideogram 4.6 VAE in MLX: the Flux2-style `AutoencoderKLFlux2` (32 latent channels, 8x downsample).

Architecture (the reference is `shutter/families/ideogram/vendor/ideogram4/autoencoder.py`, the tensor names are
the diffusers `AutoencoderKLFlux2` names in `<weights>/vae/diffusion_pytorch_model.safetensors`):

    decoder  conv_in 32->512 3x3
             mid_block: ResnetBlock(512), attention(512, single head), ResnetBlock(512)
             up_blocks.0 3x512 resnets + nearest-2x + 3x3 conv        (latent resolution)
             up_blocks.1 3x512 resnets + nearest-2x + 3x3 conv        (2x latent)
             up_blocks.2 512->256, 3x256 resnets + nearest-2x + conv  (4x latent)
             up_blocks.3 256->128, 3x128 resnets (no upsample)        (8x = pixel resolution)
             GroupNorm(32, 128, eps 1e-6), SiLU, conv_out 128->3
    encoder  mirror image: conv_in 3->128, four down levels (128, 256, 512, 512), mid block, GroupNorm + SiLU,
             conv_out 512->64 (mean and log-variance); only the mean half is used by the edit path
    GroupNorm num_groups 32, eps 1e-6; attention only in the mid block; no attention in the down/up levels.

Everything here is channels-last (NHWC) and the parameter names match the stored diffusers file, so a state dict maps
1:1 after `mlx_weight()` transposes each conv weight OIHW -> OHWI. The stored `bn.*` tensors are dead weights in the
reference (its encoder never calls the BatchNorm); they are ignored.

Latents: the DiT works on packed 2x2 patches, `(B, grid_h*grid_w, 128)`; the 128 slots are
`(patch row, patch col, channel)` fastest-last. `vae_decode` applies the per-slot shift/scale, unpatchifies to
`(B, 32, 2*grid_h, 2*grid_w)`, decodes, and returns `uint8 (B, H, W, 3)` with H = 16*grid_h, W = 16*grid_w
(one packed token spans 2x2 latent pixels, and each latent pixel is 8 image pixels).

Precision: the default is fp32 (the stored bf16 weights are upcast, then all convs and norms run in fp32).
`dtype=mx.bfloat16` runs the reference's own bf16 compute. `quantize=8` stores every conv weight (and the attention
linears) as 8-bit affine, group 64 or 32 (the reduction must divide the group; the 3x3x3 RGB input conv stays bf16),
and runs them through `mx.quantized_matmul`; the activations stay bf16. MLX has no quantized convolution, so the 3x3
convs are done as an im2col matmul in row strips. The 8-bit path is a weight-memory option, not a speed-up: on this
machine the im2col conv is slower than MLX's native conv (0.57 s vs 0.45 s for a 704x1280 fp32 decode).

Memory: every block is evaluated before the next one starts, and the mid-block attention is computed in query chunks
(the reference's `SHUTTER_IDEOGRAM_ATTENTION_CHUNK`, 1024 tokens by default), so the decoder's peak is one block of
activations, not the whole graph. Measured peaks are in the worker report.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

NUM_GROUPS = 32
NORM_EPS = 1e-6
LATENT_CHANNELS = 32
PATCH = 2
SPATIAL_SCALE = 8
#: queries per attention block, the same knob (and default) as the reference
ATTENTION_CHUNK = int(os.environ.get("SHUTTER_IDEOGRAM_ATTENTION_CHUNK", "1024") or 0)
#: unfolded im2col activation bytes above which the 8-bit path runs in row strips (im2col is k*k the input)
_QUANT_STRIP_ROWS = 64
_QUANT_STRIP_BYTES = 256 * 2**20

#: the 128 per-slot latent shift and scale, packed as (patch row, patch col, channel); copied from the reference
#: `vendor/ideogram4/latent_norm.py` (that module imports torch, so it cannot be imported at MLX runtime)
LATENT_SHIFT: tuple[float, ...] = (
    0.01984364, 0.10149707, 0.29689495, 0.27188619,
    -0.21445648, -0.15979549, 0.05021099, -0.15083604,
    -0.15360136, -0.20131799, 0.01922352, 0.0622626,
    0.10140969, -0.06739428, 0.3758261, -0.233712,
    0.35164491, -0.02590912, -0.0271935, -0.10833897,
    -0.1476848, -0.01130957, -0.2298372, 0.23526423,
    -0.10893522, 0.11957631, 0.04047799, 0.3134589,
    -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857, 0.10190072, 0.28402294, 0.26952152,
    -0.21634675, -0.17938656, 0.04358909, -0.15007621,
    -0.1548502, -0.18971131, 0.02710861, 0.05609494,
    0.10697846, -0.06854968, 0.38167698, -0.24269937,
    0.35705471, -0.03063305, -0.02946109, -0.11244286,
    -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044, 0.02563311, 0.31356594,
    -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137, 0.07652984, 0.2995608, 0.2628057,
    -0.22011674, -0.12715361, 0.04879879, -0.14075719,
    -0.15935895, -0.2123584, 0.01974813, 0.05523547,
    0.10011992, -0.06428964, 0.37781868, -0.21491644,
    0.34254215, -0.03153528, -0.0310082, -0.10761415,
    -0.14730405, -0.02475182, -0.2285588, 0.2515081,
    -0.10445128, 0.12446, 0.07062869, 0.30880162,
    -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168, 0.07993659, 0.28642181, 0.26038408,
    -0.22459419, -0.14820155, 0.04059549, -0.14043529,
    -0.16111187, -0.2020305, 0.02602069, 0.04852717,
    0.10432153, -0.06309942, 0.38402443, -0.22397003,
    0.34814481, -0.03774432, -0.03381438, -0.11245691,
    -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687, 0.05620835, 0.309178,
    -0.18065738, -0.19401479, -0.34495114, -0.01760592,
)
LATENT_SCALE: tuple[float, ...] = (
    1.63933691, 1.70204478, 1.73642566, 1.90004803,
    1.6675316, 1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993,
    1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492,
    1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657,
    1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663,
    1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869,
    1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949,
    1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531, 1.68610394, 1.67772755,
    1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786,
    1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375, 1.57438785, 1.61711053,
    1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621, 1.65932006, 1.60816188, 1.75682671,
    1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281,
    1.80317197, 1.6767314, 1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348,
    1.67893609, 1.70635117, 1.5730906, 1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394,
    1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572,
    1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185,
    1.80029087, 1.67591476, 1.65655173, 1.68533454,
)


def _gn(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=NUM_GROUPS, dims=channels, eps=NORM_EPS, affine=True,
                        pytorch_compatible=True)


def _norm(norm: nn.GroupNorm, x: mx.array) -> mx.array:
    """GroupNorm with fp32 statistics (torch accumulates GroupNorm in fp32), back in the activation dtype."""
    if x.dtype == mx.float32:
        return norm(x)
    return norm(x.astype(mx.float32)).astype(x.dtype)


class Conv2d(nn.Module):
    """An NHWC conv with the diffusers weight layout OHWI, optionally stored and run as 8-bit affine weights.

    `weight` is [out, kh, kw, in] (the safetensors OIHW tensor transposed). `quantize()` replaces it with MLX's
    8-bit `(codes, scales, biases)` triple; `__call__` then uses `mx.quantized_matmul` on an im2col/unfolded input.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1,
                 padding: Optional[int] = None):
        super().__init__()
        self.weight = mx.zeros((out_channels, kernel_size, kernel_size, in_channels))
        self.bias = mx.zeros((out_channels,))
        self.kernel_size = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = kernel_size // 2 if padding is None else padding
        self.bits = 0
        self.group_size = 0

    def quantize(self, bits: int = 8) -> None:
        if self.bits:
            return
        k = self.kernel_size * self.kernel_size * self.in_channels
        # MLX only supports group sizes 32/64/128; the 3x3x3 RGB input conv (k=27) cannot be quantized and stays
        # in the module dtype (bf16), which costs ~3.5k weights
        group_size = 64 if k % 64 == 0 else 32 if k % 32 == 0 else 0
        if not group_size:
            return
        self.weight, self.scales, self.biases = mx.quantize(
            self.weight.reshape(self.out_channels, k), group_size=group_size, bits=bits)
        self.bits = bits
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        if not self.bits:
            return mx.conv2d(x, self.weight, stride=self.stride, padding=self.padding) + self.bias
        return self._quantized(x)

    def _quantized(self, x: mx.array) -> mx.array:
        height, width = x.shape[1], x.shape[2]
        if self.kernel_size == 1:
            y = mx.quantized_matmul(x, self.weight, self.scales, self.biases, transpose=True,
                                    group_size=self.group_size, bits=self.bits)
            return y + self.bias

        out_h = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_w = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        unfold_bytes = height * width * self.kernel_size * self.kernel_size * self.in_channels * x.itemsize
        if self.stride == 1 and unfold_bytes > _QUANT_STRIP_BYTES:
            parts = [self._rows(x, r0, min(r0 + _QUANT_STRIP_ROWS, out_h)) for r0 in range(0, out_h,
                                                                                         _QUANT_STRIP_ROWS)]
            return mx.concatenate(parts, axis=1)

        cols = self._im2col(x, out_h, out_w, self.padding)
        y = mx.quantized_matmul(cols, self.weight, self.scales, self.biases, transpose=True,
                                group_size=self.group_size, bits=self.bits)
        return y + self.bias

    def _im2col(self, x: mx.array, out_h: int, out_w: int, padding: int) -> mx.array:
        if padding:
            x = mx.pad(x, ((0, 0), (padding, padding), (padding, padding), (0, 0)))
        k = self.kernel_size
        stride = self.stride
        cols = [x[:, ky:ky + stride * (out_h - 1) + 1:stride, kx:kx + stride * (out_w - 1) + 1:stride, :]
                for ky in range(k) for kx in range(k)]
        return mx.concatenate(cols, axis=-1)

    def _rows(self, x: mx.array, row0: int, row1: int) -> mx.array:
        """A kxk stride-1 conv for output rows [row0, row1): the halo rows from the input, zero padding only at
        the image edges."""
        height, width = x.shape[1], x.shape[2]
        k, pad = self.kernel_size, self.padding
        start, end = max(row0 - pad, 0), min(row1 + pad, height)
        source = mx.pad(x[:, start:end, :, :],
                        ((0, 0), (1 if row0 == 0 else 0, 1 if row1 >= height else 0), (pad, pad), (0, 0)))
        cols = [source[:, ky:ky + (row1 - row0), kx:kx + width, :] for ky in range(k) for kx in range(k)]
        unfolded = mx.concatenate(cols, axis=-1)
        y = mx.quantized_matmul(unfolded, self.weight, self.scales, self.biases, transpose=True,
                                group_size=self.group_size, bits=self.bits)
        return y + self.bias


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: Optional[int] = None):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        self.norm1 = _gn(in_channels)
        self.conv1 = Conv2d(in_channels, out_channels)
        self.norm2 = _gn(out_channels)
        self.conv2 = Conv2d(out_channels, out_channels)
        if in_channels != out_channels:
            self.conv_shortcut = Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
        else:
            self.conv_shortcut = None

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv1(nn.silu(_norm(self.norm1, x)))
        h = self.conv2(nn.silu(_norm(self.norm2, h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


def _attention(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    scale = 1.0 / math.sqrt(q.shape[-1])
    tokens = q.shape[2]
    if ATTENTION_CHUNK and tokens > ATTENTION_CHUNK:
        parts = [mx.fast.scaled_dot_product_attention(q[:, :, a:a + ATTENTION_CHUNK], k, v, scale=scale)
                 for a in range(0, tokens, ATTENTION_CHUNK)]
        return mx.concatenate(parts, axis=2)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)


class AttentionBlock(nn.Module):
    """The diffusers mid-block attention: a full-resolution channel attention, one head, 1x1 projections."""

    def __init__(self, channels: int):
        super().__init__()
        self.group_norm = _gn(channels)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = [nn.Linear(channels, channels)]

    def __call__(self, x: mx.array) -> mx.array:
        batch, height, width, channels = x.shape
        h = _norm(self.group_norm, x)
        q = self.to_q(h).reshape(batch, 1, height * width, channels)
        k = self.to_k(h).reshape(batch, 1, height * width, channels)
        v = self.to_v(h).reshape(batch, 1, height * width, channels)
        h = _attention(q, k, v).reshape(batch, height, width, channels)
        return x + self.to_out[0](h)


class MidBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.resnets = [ResnetBlock(channels), ResnetBlock(channels)]
        self.attentions = [AttentionBlock(channels)]

    def __call__(self, x: mx.array) -> mx.array:
        x = self.resnets[0](x)
        for attention in self.attentions:
            x = attention(x)
        for resnet in self.resnets[1:]:
            x = resnet(x)
        return x


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = Conv2d(channels, channels)

    def __call__(self, x: mx.array) -> mx.array:
        x = mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)   # torch interpolate mode="nearest"
        return self.conv(x)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = Conv2d(channels, channels, stride=2, padding=0)

    def __call__(self, x: mx.array) -> mx.array:
        x = mx.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0)))   # torch pads right/bottom, then a valid 3x3 stride 2
        return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, layers: int = 3, upsample: bool = True):
        super().__init__()
        self.resnets = [ResnetBlock(in_channels if i == 0 else out_channels, out_channels) for i in range(layers)]
        self.upsamplers = [Upsample(out_channels)] if upsample else None

    def __call__(self, x: mx.array) -> mx.array:
        for resnet in self.resnets:
            x = resnet(x)
            mx.eval(x)
        if self.upsamplers:
            for upsampler in self.upsamplers:
                x = upsampler(x)
                mx.eval(x)
        return x


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, layers: int = 2, downsample: bool = True):
        super().__init__()
        self.resnets = [ResnetBlock(in_channels if i == 0 else out_channels, out_channels) for i in range(layers)]
        self.downsamplers = [Downsample(out_channels)] if downsample else None

    def __call__(self, x: mx.array) -> mx.array:
        for resnet in self.resnets:
            x = resnet(x)
            mx.eval(x)
        if self.downsamplers:
            for downsampler in self.downsamplers:
                x = downsampler(x)
                mx.eval(x)
        return x


class Decoder(nn.Module):
    def __init__(self, ch: int = 128, ch_mult: tuple[int, ...] = (1, 2, 4, 4), num_res_blocks: int = 2,
                 z_channels: int = 32, out_channels: int = 3):
        super().__init__()
        levels = len(ch_mult)
        block_in = ch * ch_mult[-1]
        self.conv_in = Conv2d(z_channels, block_in)
        self.mid_block = MidBlock(block_in)
        up_blocks = []
        for level in reversed(range(levels)):
            block_out = ch * ch_mult[level]
            up_blocks.append(UpBlock(block_in, block_out, num_res_blocks + 1, upsample=level != 0))
            block_in = block_out
        self.up_blocks = up_blocks
        self.conv_norm_out = _gn(block_in)
        self.conv_out = Conv2d(block_in, out_channels)

    def __call__(self, z: mx.array) -> mx.array:
        h = self.conv_in(z)
        mx.eval(h)
        h = self.mid_block.resnets[0](h)
        mx.eval(h)
        for attention in self.mid_block.attentions:
            h = attention(h)
            mx.eval(h)
        for resnet in self.mid_block.resnets[1:]:
            h = resnet(h)
            mx.eval(h)
        for up_block in self.up_blocks:
            h = up_block(h)
        h = self.conv_out(nn.silu(_norm(self.conv_norm_out, h)))
        mx.eval(h)
        return h


class Encoder(nn.Module):
    def __init__(self, ch: int = 128, ch_mult: tuple[int, ...] = (1, 2, 4, 4), num_res_blocks: int = 2,
                 z_channels: int = 32, in_channels: int = 3):
        super().__init__()
        levels = len(ch_mult)
        self.conv_in = Conv2d(in_channels, ch)
        down_blocks = []
        block_in = ch
        for level in range(levels):
            block_out = ch * ch_mult[level]
            down_blocks.append(DownBlock(block_in, block_out, num_res_blocks, downsample=level != levels - 1))
            block_in = block_out
        self.down_blocks = down_blocks
        self.mid_block = MidBlock(block_in)
        self.conv_norm_out = _gn(block_in)
        self.conv_out = Conv2d(block_in, 2 * z_channels)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv_in(x)
        mx.eval(h)
        for down_block in self.down_blocks:
            h = down_block(h)
        h = self.mid_block.resnets[0](h)
        mx.eval(h)
        for attention in self.mid_block.attentions:
            h = attention(h)
            mx.eval(h)
        for resnet in self.mid_block.resnets[1:]:
            h = resnet(h)
            mx.eval(h)
        h = self.conv_out(nn.silu(_norm(self.conv_norm_out, h)))
        mx.eval(h)
        return h


class VAE(nn.Module):
    """The autoencoder. `quant_conv` / `post_quant_conv` are the 1x1 convs from the stored file; `bn` is dead in
    the reference and is not built."""

    latent_channels = LATENT_CHANNELS
    spatial_scale = SPATIAL_SCALE

    def __init__(self, encoder: bool = True, decoder: bool = True, ch: int = 128,
                 ch_mult: tuple[int, ...] = (1, 2, 4, 4), num_res_blocks: int = 2, z_channels: int = 32):
        super().__init__()
        if encoder:
            self.encoder = Encoder(ch, ch_mult, num_res_blocks, z_channels)
            self.quant_conv = Conv2d(2 * z_channels, 2 * z_channels, kernel_size=1, padding=0)
        if decoder:
            self.decoder = Decoder(ch, ch_mult, num_res_blocks, z_channels)
            self.post_quant_conv = Conv2d(z_channels, z_channels, kernel_size=1, padding=0)
        self.decode_dtype = mx.float32

    # -- the pipeline contract ------------------------------------------------------------------------------------
    def decode(self, latents, grid_h: int, grid_w: int, *, dtype: Optional[mx.Dtype] = None) -> np.ndarray:
        """Packed DiT latents (B, grid_h*grid_w, 128) -> uint8 RGB (B, 16*grid_h, 16*grid_w, 3)."""
        return vae_decode(self, latents, grid_h, grid_w, dtype=dtype)

    def encode(self, images, *, dtype: Optional[mx.Dtype] = None, normalize: bool = True) -> mx.array:
        """uint8 RGB (B, H, W, 3) -> normalised mean latents (B, H/8, W/8, 32) float32."""
        return vae_encode(self, images, dtype=dtype, normalize=normalize)


# ---------------------------------------------------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------------------------------------------------

def mlx_weight(name: str, array: mx.array) -> mx.array:
    """One safetensors tensor -> the tensor this module expects: conv weights OIHW -> OHWI; the attention's 1x1
    conv-style weights (older checkpoints store [C, C, 1, 1]) become linear weights; everything else is unchanged."""
    if array.ndim == 4:
        if ".attentions." in name:
            return array.reshape(array.shape[0], array.shape[1])
        return mx.transpose(array, (0, 2, 3, 1))
    return array


def _wanted(name: str, encoder: bool, decoder: bool) -> bool:
    if name.startswith("bn."):
        return False
    if name.startswith("encoder."):
        return encoder
    if name.startswith("decoder."):
        return decoder
    if name.startswith("quant_conv."):
        return encoder
    if name.startswith("post_quant_conv."):
        return decoder
    return False


def _cast(module: nn.Module, dtype: mx.Dtype) -> None:
    from mlx.utils import tree_flatten, tree_unflatten
    changed = [(k, v.astype(dtype)) for k, v in tree_flatten(module.parameters()) if v.dtype != dtype]
    if changed:
        module.update(tree_unflatten(changed), strict=False)


def quantize_vae(vae: VAE, bits: int = 8) -> VAE:
    """8-bit affine weights: every `Linear` (the mid-block attention) and every conv whose reduction divides 32/64
    (all of them except the 3x3x3 RGB input conv), group 64 (32 for the smaller reductions). Activations stay bf16;
    the convs run as an im2col `mx.quantized_matmul`."""
    nn.quantize(vae, group_size=64, bits=bits, class_predicate=lambda _, m: isinstance(m, nn.Linear))
    for _, module in vae.named_modules():
        if isinstance(module, Conv2d):
            module.quantize(bits)
    mx.eval(vae.parameters())
    return vae


def load_vae(source: Union[str, Path, dict], *, encoder: bool = False, decoder: bool = True,
             dtype: mx.Dtype = mx.float32, quantize: int = 0, **config) -> VAE:
    """Build the VAE and load it from a safetensors path or a `{stored name: array}` mapping.

    The decoder is loaded by default (that is all the image path needs); the edit path passes `encoder=True`,
    which also loads the encoder and `quant_conv`. `dtype` is the compute dtype (fp32 by default; bf16 reproduces
    the reference's own decode). `quantize=8` stores the weights 8-bit and runs the 8-bit path (activations bf16).
    `config` overrides `ch`, `ch_mult`, `num_res_blocks`, `z_channels` for tests.
    """
    vae = VAE(encoder=encoder, decoder=decoder, **config)
    if isinstance(source, dict):
        arrays = source
    else:
        arrays = mx.load(str(source))
    weights = {name: mlx_weight(name, a) for name, a in arrays.items() if _wanted(name, encoder, decoder)}
    vae.load_weights(list(weights.items()))
    if quantize:
        _cast(vae, mx.bfloat16)
        quantize_vae(vae, int(quantize))
        dtype = mx.bfloat16
    else:
        _cast(vae, dtype)
    vae.decode_dtype = dtype
    mx.eval(vae.parameters())
    return vae


# ---------------------------------------------------------------------------------------------------------------------
# Latent packing, decode and encode
# ---------------------------------------------------------------------------------------------------------------------

def _as_array(x) -> mx.array:
    return x if isinstance(x, mx.array) else mx.array(x)


def unpack_latents(latents, grid_h: int, grid_w: int, *, shift=None, scale=None) -> mx.array:
    """Packed (B, grid_h*grid_w, 128) raw DiT latents -> NHWC (B, 2*grid_h, 2*grid_w, 32) float32."""
    z = _as_array(latents).astype(mx.float32)
    if z.ndim != 3 or z.shape[-1] != PATCH * PATCH * LATENT_CHANNELS:
        raise ValueError(f"packed latents must be (B, grid_h*grid_w, {PATCH * PATCH * LATENT_CHANNELS}); "
                         f"got {z.shape}")
    if z.shape[1] != grid_h * grid_w:
        raise ValueError(f"grid {grid_h}x{grid_w} does not match {z.shape[1]} latent tokens")
    shift = mx.array(LATENT_SHIFT, dtype=mx.float32) if shift is None else _as_array(shift).astype(mx.float32)
    scale = mx.array(LATENT_SCALE, dtype=mx.float32) if scale is None else _as_array(scale).astype(mx.float32)
    z = z * scale + shift
    batch = z.shape[0]
    z = z.reshape(batch, grid_h, grid_w, PATCH, PATCH, LATENT_CHANNELS)
    z = mx.transpose(z, (0, 5, 1, 3, 2, 4))          # B, C, gh, py, gw, px
    z = z.reshape(batch, LATENT_CHANNELS, grid_h * PATCH, grid_w * PATCH)
    return mx.transpose(z, (0, 2, 3, 1))


def decode_float(vae: VAE, latents, grid_h: int, grid_w: int, *, dtype: Optional[mx.Dtype] = None) -> mx.array:
    """Packed latents -> NHWC image in [-1, 1], float32 (B, 16*grid_h, 16*grid_w, 3)."""
    if not hasattr(vae, "decoder"):
        raise ValueError("this VAE was loaded without the decoder")
    dtype = dtype or getattr(vae, "decode_dtype", None) or mx.float32
    z = unpack_latents(latents, grid_h, grid_w).astype(dtype)
    z = vae.post_quant_conv(z)
    mx.eval(z)
    image = vae.decoder(z)
    image = mx.clip(image.astype(mx.float32), -1.0, 1.0)
    mx.eval(image)
    return image


def vae_decode(vae: VAE, latents, grid_h: int, grid_w: int, *, dtype: Optional[mx.Dtype] = None) -> np.ndarray:
    """The pipeline call: packed latents (B, grid_h*grid_w, 128) -> uint8 RGB (B, 16*grid_h, 16*grid_w, 3)."""
    image = decode_float(vae, latents, grid_h, grid_w, dtype=dtype)
    image = ((image + 1.0) * 127.5).round().astype(mx.uint8)
    mx.eval(image)
    return np.array(image)


def _tiled_norm(z: mx.array) -> mx.array:
    """The reference's per-(patch row, patch col, channel) encoder normalisation, tiled over the latent grid."""
    height, width = z.shape[1], z.shape[2]
    if height % PATCH or width % PATCH:
        raise ValueError(f"the latent grid must be even for the per-patch statistics; got {height}x{width}")
    shift = mx.array(LATENT_SHIFT, dtype=mx.float32).reshape(PATCH, PATCH, LATENT_CHANNELS)
    scale = mx.array(LATENT_SCALE, dtype=mx.float32).reshape(PATCH, PATCH, LATENT_CHANNELS)
    shift = mx.tile(shift, (height // PATCH, width // PATCH, 1))
    scale = mx.tile(scale, (height // PATCH, width // PATCH, 1))
    return (z - shift) / scale


def vae_encode(vae: VAE, images, *, dtype: Optional[mx.Dtype] = None, normalize: bool = True) -> mx.array:
    """uint8 RGB NHWC (B, H, W, 3) -> the encoder's mean latents (B, H/8, W/8, 32) float32.

    `normalize=True` (the edit path's contract) applies the per-patch shift/scale so the result can be packed into
    4x4 reference patches directly; `normalize=False` returns the raw mean.
    """
    if not hasattr(vae, "encoder"):
        raise ValueError("this VAE was loaded without the encoder")
    dtype = dtype or getattr(vae, "decode_dtype", None) or mx.float32
    x = _as_array(images)
    if x.dtype == mx.uint8:
        x = x.astype(mx.float32) / 127.5 - 1.0
    else:
        x = x.astype(mx.float32)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError(f"images must be (B, H, W, 3); got {x.shape}")
    # the reference also runs its quant_conv here: `moments = autoencoder.encoder(x)` includes it
    moments = vae.quant_conv(vae.encoder(x.astype(dtype)))
    mean = moments[..., :LATENT_CHANNELS].astype(mx.float32)
    mx.eval(mean)
    return _tiled_norm(mean) if normalize else mean


def pack_latents(z, patch: int = PATCH) -> mx.array:
    """NHWC latents (B, H, W, C) -> packed (B, (H/patch)*(W/patch), patch*patch*C).

    The token order is (patch row, patch col, channel), the same as the DiT's packed image tokens (patch 2) and
    the reference-image tokens (patch 4).
    """
    z = _as_array(z)
    batch, height, width, channels = z.shape
    if height % patch or width % patch:
        raise ValueError(f"latent grid {height}x{width} is not divisible by patch {patch}")
    z = z.reshape(batch, height // patch, patch, width // patch, patch, channels)
    z = mx.transpose(z, (0, 1, 3, 2, 4, 5))
    return z.reshape(batch, (height // patch) * (width // patch), patch * patch * channels)
