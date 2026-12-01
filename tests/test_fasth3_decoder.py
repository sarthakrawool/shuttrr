"""FastH3 video decoder: the layer-by-layer decode (16 GB profile) gives the batch-1 clip-by-clip frames bit for bit."""

import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx.utils import tree_flatten, tree_map, tree_unflatten  # noqa: E402

from shutter.families.fasth3 import vae_video as V  # noqa: E402

CFG = dict(latent_channels=4, out_channels=3, layers=3, heads=2, head_dim=16, ffn_mult=4, register_tokens=4,
           spatial_ratio=16, temporal_ratio=4, clip_length=17, token_drop=3, tile=32, tile_overlap=16,
           latents_mean=(0.1, -0.2, 0.0, 0.3), latents_std=(1.0, 0.9, 1.1, 0.8))


def _model(seed=0):
    mx.random.seed(seed)
    m = V.VideoDecoder(V.DecoderConfig(**CFG), batch=1)
    m.update(tree_map(lambda a: 0.2 * mx.random.normal(a.shape), m.parameters()))
    mx.eval(m.parameters())
    return m


def _latents(frames=7, h=3, w=5, seed=1):
    mx.random.seed(seed)
    return mx.random.normal((1, 4, frames, h, w))


def test_layerwise_equals_chunked_batch1():
    m = _model()
    lat = _latents()
    ref = m.frames_chunked(lat)
    got = m.frames_layerwise(lat)
    assert got.shape == ref.shape and got.dtype == np.uint8
    assert np.array_equal(got, ref)


def test_layerwise_streams_blocks_from_the_file(tmp_path):
    m = _model(3)
    flat = dict(tree_flatten(m.parameters()))
    w = flat.pop("post_quant.weight")
    flat["post_quant_conv.weight"] = w.reshape(w.shape[0], w.shape[-1], 1, 1, 1)
    flat["post_quant_conv.bias"] = flat.pop("post_quant.bias")
    src = tmp_path / "video_vae" / "source"
    src.mkdir(parents=True)
    mx.save_safetensors(str(src / "model.safetensors"), flat)
    (tmp_path / "video_vae" / "config.json").write_text(json.dumps(
        {"vae_clip_length": 17, "vae_token_drop": 3, "vae_tile_size": 32, "vae_tile_overlap_min": 16,
         "latents_mean": list(CFG["latents_mean"]), "latents_std": list(CFG["latents_std"])}))
    (src / "config.json").write_text(json.dumps(
        {"z_channels": 4, "out_ch": 3, "space_down": [2, 2, 2, 2], "time_down": [2, 2],
         "vit_decoder_kwargs": {"num_layers": 3, "heads": 2, "dim_head": 16, "rope_theta": 100.0,
                                "rope_dim_ratio": 0.75}}))
    lat = _latents()
    ref = V.load_video_decoder(tmp_path, batch=1).frames_chunked(lat)
    dec = V.load_video_decoder(tmp_path, batch=1, stream_layers=True)
    assert dec.streams_layers
    got = dec.frames_layerwise(lat)
    assert np.array_equal(got, ref)
    # every block's weights were dropped after use
    assert all(v.size == 0 for k, v in tree_flatten(dec.parameters()) if k.startswith("decoder.transformer_blocks."))


def test_layerwise_default_follows_mac_size(monkeypatch):
    from shutter.adapters import fasth3 as A
    monkeypatch.setenv("SHUTTER_TEST_TOTAL_GB", "16")
    assert A._layerwise_default()
    monkeypatch.setenv("SHUTTER_TEST_TOTAL_GB", "64")
    assert not A._layerwise_default()
