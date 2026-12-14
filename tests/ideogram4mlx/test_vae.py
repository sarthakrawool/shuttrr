"""Ideogram 4.6 VAE on MLX: the packed-latent layout, the decode/encode contract, the attention chunking and the
8-bit path, plus (when the gated weights and torch are installed) a 1:1 weight-load check and an absolute parity
check against the vendored PyTorch reference.

The measured parity of this port (M5 Max, fp32): 58.3 dB PSNR / SSIM 0.9998 against the torch fp32 decode of a
704x1280 image, 53.2 dB for bf16 and 56.0 dB for the 8-bit weights. The small-latent regression numbers below were
produced by the same implementation that scored 77.3 dB against torch on that case, so they pin the absolute
result, not just self-consistency.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="the MLX extra is not installed")
from mlx.utils import tree_flatten  # noqa: E402

from shutter.families.ideogram4mlx import vae as V  # noqa: E402

WEIGHTS = Path(
    os.environ.get(
        "IDEOGRAM4_VAE_WEIGHTS",
        "/Users/sarthakrawool/Models/ideogram-4.6-dev/vae/diffusion_pytorch_model.safetensors",
    )
)
needs_weights = pytest.mark.skipif(not WEIGHTS.exists(), reason="the Ideogram 4.6 VAE weights are not installed")

#: a decoder/encoder small enough for a unit test: 4 levels (the real 8x spatial scale), 3 resnets per up block,
#: 32/64 channels, 32 groups
TINY = dict(ch=32, ch_mult=(1, 2, 2, 2), num_res_blocks=1)


def _tiny_state_dict(seed: int = 0) -> dict:
    """Random weights in the *stored* layout (conv OIHW, attention linears 2-D), so `load_vae` exercises the same
    transposes as the real checkpoint."""
    template = V.VAE(encoder=True, decoder=True, **TINY)
    rng = np.random.default_rng(seed)
    stored = {}
    for name, tensor in tree_flatten(template.parameters()):
        value = mx.array(rng.standard_normal(tensor.shape, dtype=np.float32) * 0.2)
        stored[name] = mx.transpose(value, (0, 3, 1, 2)) if (tensor.ndim == 4 and ".attentions." not in name) else value
    return stored


_TINY_WEIGHTS = _tiny_state_dict()


def _tiny_vae(**kwargs) -> V.VAE:
    return V.load_vae(_TINY_WEIGHTS, encoder=True, decoder=True, **TINY, **kwargs)


def _psnr(a, b) -> float:
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(4.0 / mse)   # the signals are in [-1, 1]: peak 2


# ------------------------------------------------------------------------- layout


def test_unpack_places_each_patch_slot_at_its_pixel():
    """Token = (patch row, patch col), slot = (patch row, patch col, channel) fastest-last; the 2x2 patch lands
    at (2*i + pi, 2*j + pj) after the per-slot shift/scale."""
    grid_h, grid_w = 2, 2
    z = np.arange(1, grid_h * grid_w * 128 + 1, dtype=np.float32).reshape(1, grid_h * grid_w, 128)
    shift = np.array(V.LATENT_SHIFT, np.float32).reshape(2, 2, 32)
    scale = np.array(V.LATENT_SCALE, np.float32).reshape(2, 2, 32)
    h = np.array(V.unpack_latents(z, grid_h, grid_w))
    assert h.shape == (1, 4, 4, 32)
    for i in range(grid_h):
        for j in range(grid_w):
            for pi in range(2):
                for pj in range(2):
                    slot = z[0, i * grid_w + j].reshape(2, 2, 32)[pi, pj]
                    expected = slot * scale[pi, pj] + shift[pi, pj]
                    np.testing.assert_allclose(h[0, 2 * i + pi, 2 * j + pj], expected, rtol=1e-6)


def test_pack_unpack_round_trip_and_token_order():
    rng = np.random.default_rng(3)
    mean = rng.standard_normal((2, 8, 12, 32), dtype=np.float32).astype(np.float32)
    raw = V._tiled_norm(mx.array(mean))                      # the edit path's normalise step
    packed = V.pack_latents(raw)
    assert packed.shape == (2, 4 * 6, 128)
    back = np.array(V.unpack_latents(packed, 4, 6))
    np.testing.assert_allclose(back, mean, atol=2e-6)
    # the token order is (patch row, patch col, patch channel)
    slot = np.array(packed[0, 1])
    np.testing.assert_allclose(slot, np.array(raw[0, 0:2, 2:4]).reshape(-1), atol=1e-6)


def test_pack_latents_rejects_odd_grids():
    with pytest.raises(ValueError):
        V.pack_latents(mx.zeros((1, 7, 8, 32), mx.float32), patch=2)


# ------------------------------------------------------------------------- decode / encode contract


def test_decode_contract():
    vae = _tiny_vae()
    z = np.random.default_rng(4).standard_normal((2, 4 * 6, 128), dtype=np.float32)

    image = V.vae_decode(vae, z, 4, 6)
    assert image.shape == (2, 64, 96, 3) and image.dtype == np.uint8

    image_f = V.decode_float(vae, z, 4, 6)
    assert image_f.shape == (2, 64, 96, 3) and image_f.dtype == mx.float32
    assert float(image_f.min()) >= -1.0 and float(image_f.max()) <= 1.0

    decoded = vae.decode(z, 4, 6)                            # the pipeline's call on the module
    np.testing.assert_array_equal(decoded, image)
    np.testing.assert_allclose(np.asarray(image_f) * 127.5 + 127.5, image.astype(np.float32), atol=1.0)


def test_decode_checks_the_grid():
    vae = _tiny_vae()
    with pytest.raises(ValueError, match="does not match"):
        V.vae_decode(vae, np.zeros((1, 24, 128), np.float32), 4, 7)
    with pytest.raises(ValueError, match="packed latents"):
        V.vae_decode(vae, np.zeros((1, 24, 127), np.float32), 4, 6)


def test_encoder_and_decoder_must_be_loaded_for_their_direction():
    decoder = V.load_vae(_TINY_WEIGHTS, **TINY)
    with pytest.raises(ValueError, match="without the encoder"):
        V.vae_encode(decoder, np.zeros((1, 32, 48, 3), np.uint8))
    encoder = V.load_vae(_TINY_WEIGHTS, encoder=True, decoder=False, **TINY)
    with pytest.raises(ValueError, match="without the decoder"):
        V.vae_decode(encoder, np.zeros((1, 24, 128), np.float32), 4, 6)


def test_encode_contract_and_round_trip():
    vae = _tiny_vae()
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, size=(1, 32, 48, 3), dtype=np.uint8)

    z = np.array(vae.encode(image))
    assert z.shape == (1, 4, 6, 32) and z.dtype == np.float32
    mean = V.vae_encode(vae, image, normalize=False)
    packed = V.pack_latents(z)
    assert packed.shape == (1, 2 * 3, 128)
    np.testing.assert_allclose(np.array(V.unpack_latents(packed, 2, 3)), np.array(mean), atol=2e-6)

    back = V.vae_decode(vae, packed, 2, 3)
    assert back.shape == (1, 32, 48, 3) and back.dtype == np.uint8


# ------------------------------------------------------------------------- attention and 8-bit


def test_attention_query_chunking_is_exact(monkeypatch):
    rng = np.random.default_rng(6)
    tokens, channels = 130, 32
    q = mx.array(rng.standard_normal((1, 1, tokens, channels), dtype=np.float32))
    k = mx.array(rng.standard_normal((1, 1, tokens, channels), dtype=np.float32))
    v = mx.array(rng.standard_normal((1, 1, tokens, channels), dtype=np.float32))

    monkeypatch.setattr(V, "ATTENTION_CHUNK", 0)
    full = V._attention(q, k, v)
    monkeypatch.setattr(V, "ATTENTION_CHUNK", 32)
    chunked = V._attention(q, k, v)
    assert float(mx.abs(full - chunked).max()) < 1e-5


def test_quantized_conv_matches_fp32():
    rng = np.random.default_rng(7)
    conv = V.Conv2d(32, 16)
    conv.weight = mx.array(rng.standard_normal((16, 3, 3, 32), dtype=np.float32) * 0.1)
    conv.bias = mx.array(rng.standard_normal((16,), dtype=np.float32) * 0.1)
    x = mx.array(rng.standard_normal((1, 8, 12, 32), dtype=np.float32))

    reference = conv(x)
    conv.quantize(8)
    assert conv.bits == 8 and conv.group_size == 32      # 3x3x32 = 288 is not a multiple of 64
    quantized = conv(x)
    rel = float(mx.abs(reference - quantized).max()) / float(mx.abs(reference).max())
    assert rel < 0.03


def test_quantize_skips_the_rgb_input_conv_but_quantizes_the_rest():
    vae = _tiny_vae(quantize=8)
    assert vae.encoder.conv_in.bits == 0                       # 3x3x3 = 27 cannot take a 32/64 group
    assert vae.decoder.conv_in.bits == 8
    assert vae.decoder.conv_out.bits == 8
    assert vae.decoder.mid_block.resnets[0].conv1.bits == 8


def test_quantized_decode_is_close_to_fp32():
    z = np.random.default_rng(8).standard_normal((1, 4 * 6, 128), dtype=np.float32)
    reference = np.array(V.decode_float(_tiny_vae(), z, 4, 6))
    quantized = np.array(V.decode_float(_tiny_vae(quantize=8), z, 4, 6))
    assert _psnr(reference, quantized) > 40.0


# ------------------------------------------------------------------------- real weights


@needs_weights
def test_real_decoder_weights_load_one_to_one():
    """Every decoder/post-quant tensor is consumed under its own name with only the OIHW -> OHWI transpose: no
    renames, no missing or extra parameters."""
    stored = mx.load(str(WEIGHTS))
    vae = V.load_vae(WEIGHTS)
    flat = dict(tree_flatten(vae.parameters()))
    wanted = [name for name in stored if name.startswith(("decoder.", "post_quant_conv."))]
    assert len(flat) == len(wanted) == 140

    for name in wanted:
        expected = stored[name].astype(mx.float32)
        if expected.ndim == 4 and ".attentions." not in name:
            expected = mx.transpose(expected, (0, 2, 3, 1))
        np.testing.assert_array_equal(np.array(flat[name]), np.array(expected), err_msg=name)
    assert all(tensor.dtype == mx.float32 for tensor in flat.values())


@needs_weights
def test_real_encoder_weights_load_one_to_one():
    stored = mx.load(str(WEIGHTS))
    vae = V.load_vae(WEIGHTS, encoder=True)
    flat = dict(tree_flatten(vae.parameters()))
    wanted = [name for name in stored if name.startswith(("encoder.", "quant_conv.", "decoder.", "post_quant_conv."))]
    assert len(flat) == len(wanted) == 248
    assert "quant_conv.weight" in flat and "post_quant_conv.weight" in flat


@needs_weights
def test_real_fp32_decode_regression():
    """A seeded 4x6-grid decode fixed by the run that scored 77.3 dB PSNR against the torch fp32 reference."""
    z = np.random.default_rng(0).standard_normal((1, 4 * 6, 128), dtype=np.float32)
    out = np.array(V.decode_float(V.load_vae(WEIGHTS), z, 4, 6))
    assert out.shape == (1, 64, 96, 3)

    assert out.min() == pytest.approx(-0.579391, abs=2e-3)
    assert out.max() == pytest.approx(0.941227, abs=2e-3)
    assert out.mean() == pytest.approx(0.194261, abs=2e-3)
    assert out.std() == pytest.approx(0.279496, abs=2e-3)
    for (y, x, c), expected in zip(
        ((0, 0, 0), (17, 23, 1), (31, 47, 2), (63, 95, 0), (40, 10, 1)),
        (0.296714, 0.181814, 0.347503, 0.650127, 0.229669),
    ):
        assert out[0, y, x, c] == pytest.approx(expected, abs=2e-2)


@needs_weights
def test_real_bf16_decode_is_close_to_fp32():
    z = np.random.default_rng(0).standard_normal((1, 4 * 6, 128), dtype=np.float32)
    reference = V.decode_float(V.load_vae(WEIGHTS), z, 4, 6)
    bf16 = V.decode_float(V.load_vae(WEIGHTS, dtype=mx.bfloat16), z, 4, 6)
    assert _psnr(reference, bf16) > 45.0


@needs_weights
def test_real_weights_match_the_vendored_torch_reference():
    """The absolute check: build the vendored `AutoEncoder` in torch fp32 on the CPU, decode the same latent, and
    require the same image (the port measured 77.3 dB on this case). Skipped when torch/einops are not installed."""
    pytest.importorskip("torch")
    pytest.importorskip("einops")
    pytest.importorskip("safetensors")
    vendor = Path(__file__).resolve().parents[2] / "shutter/families/ideogram/vendor/ideogram4"
    sys.path.insert(0, str(vendor))
    try:
        import torch
        from autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict
        from safetensors.torch import load_file
    finally:
        sys.path.remove(str(vendor))

    z = np.random.default_rng(0).standard_normal((1, 4 * 6, 128), dtype=np.float32)
    shift = torch.tensor(V.LATENT_SHIFT, dtype=torch.float32)
    scale = torch.tensor(V.LATENT_SCALE, dtype=torch.float32)
    with torch.no_grad():
        reference = AutoEncoder(AutoEncoderParams())
        reference.load_state_dict(convert_diffusers_state_dict(load_file(str(WEIGHTS))))
        reference = reference.float().eval()
        h = torch.from_numpy(z) * scale + shift
        h = h.view(1, 4, 6, 2, 2, 32).permute(0, 5, 1, 3, 2, 4).contiguous().view(1, 32, 8, 12)
        image = reference.decoder(h).clamp(-1.0, 1.0).permute(0, 2, 3, 1).numpy()

    out = np.array(V.decode_float(V.load_vae(WEIGHTS), z, 4, 6))
    assert _psnr(image, out) > 60.0
