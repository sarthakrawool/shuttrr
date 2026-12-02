"""FastH3 Omni speed work: the tensor-unit kernel, reference K/V reuse, the reference latent cache."""

from __future__ import annotations

import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from shutter.families.fasth3 import model as M  # noqa: E402
from shutter.families.fasth3 import packing as PK  # noqa: E402
from shutter.families.fasth3 import ref2va as R2  # noqa: E402
from shutter.families.fasth3 import refkv  # noqa: E402
from shutter.families.fasth3.vendor import fastvideo_vsa_omni as V  # noqa: E402
from shutter.families.fasth3.vendor.fastvideo_vsa_omni_nax import nax_available  # noqa: E402

HEADS, DIM = 2, 128
GRID = (8, 24, 14)                                        # latent f, h, w
REFS = [PK.Reference("image", latent_height=32, latent_width=24), PK.Reference("image", latent_height=24, latent_width=32)]
VIDEO_REF = REFS + [PK.Reference("video", latent_height=16, latent_width=16, latent_frames=7, audio_latents=10)]


def _layout(refs=REFS):
    return PK.reference_layout([1] * 37, refs, *GRID, 20, (1, 2, 2))


def _router(packed, impl, sparsity=0.9):
    r = R2.RefRouter(sparsity, 128, 0.1, impl)
    r.prepare(packed, *GRID)
    return r


class _Attn:
    heads, head_dim = HEADS, DIM

    def __init__(self):
        mx.random.seed(3)
        self.to_gate_compress = types.SimpleNamespace(weight=mx.random.normal((HEADS * DIM, 64)).astype(mx.bfloat16) * .1)
        self.dense = types.MethodType(M.Attention.dense, self)


def _qkv(rows, seed=0):
    mx.random.seed(seed)
    q, k, v = (mx.random.normal((1, HEADS, rows, DIM)).astype(mx.bfloat16) * 0.5 for _ in range(3))
    return q, k, v, mx.random.normal((1, rows, 64)).astype(mx.bfloat16)


@pytest.fixture(autouse=True)
def _lin(monkeypatch):
    monkeypatch.setattr(M, "lin", lambda layer, x: x @ layer.weight.T)


@pytest.mark.skipif(not nax_available(), reason="needs an M5 with the MLX tensor-unit headers")
@pytest.mark.parametrize("refs", [REFS, VIDEO_REF])
def test_nax_matches_the_reference_path(refs):
    packed = _layout(refs)
    q, k, v, x = _qkv(int(packed.rows))
    a = _router(packed, "nax")(_Attn(), x, q, k, v)
    b = _router(packed, "reference")(_Attn(), x, q, k, v)
    assert float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max()) < 2e-3


def test_auto_picks_nax_only_when_it_works():
    assert _router(_layout(), "auto").used == ("nax" if nax_available() else "auto")
    assert _router(_layout(), "simd").used == "simd"


@pytest.mark.parametrize("refs", [REFS, VIDEO_REF])
@pytest.mark.parametrize("impl", [None, "reference", "nax"])
def test_target_rows_match_the_full_path_on_the_same_kv(impl, refs):
    if impl == "nax" and not nax_available():
        pytest.skip("no tensor units")
    packed = _layout(refs)
    router = _router(packed, impl) if impl else None
    kv = refkv.RefKV(router, packed, 1, "bf16")
    q, k, v, x = _qkv(int(packed.rows))
    attn = _Attn()
    assert kv.begin(0) is False
    full = kv(attn, x, q, k, v)
    kv.end()
    assert kv.begin(1) is True
    f = kv.frozen
    got = kv(attn, x[:, f:], q[:, :, f:], k[:, :, f:], v[:, :, f:])
    kv.end()
    d = float(mx.abs(got.astype(mx.float32) - full[:, f:].astype(mx.float32)).max())
    assert d < 4e-3


def test_int8_storage_is_close_and_small():
    packed = _layout()
    kv8, kv16 = refkv.RefKV(None, packed, 1, "int8"), refkv.RefKV(None, packed, 1, "bf16")
    q, k, v, x = _qkv(int(packed.rows))
    for kv in (kv8, kv16):
        kv.begin(0)
        kv(_Attn(), x, q, k, v)
    a, b = kv8._get(kv8.store[0][0], mx.bfloat16), kv16._get(kv16.store[0][0], mx.bfloat16)
    assert float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max()) < 0.02
    assert kv8.nbytes < 0.52 * kv16.nbytes
    want = refkv.cache_bytes(kv8.frozen, "int8", 1, HEADS * DIM)
    assert abs(kv8.nbytes - want) < 0.02 * want


def test_refresh_steps_and_block_count():
    kv = refkv.RefKV(None, _layout(), 3, "int8", every=4)
    assert [kv.begin(k) for k in range(8)] == [False, True, True, True, False, True, True, True]
    with pytest.raises(RuntimeError):
        kv.end()


def test_forward_target_matches_forward(monkeypatch):
    """The whole transformer: a step on the target rows with fresh K/V gives the full step's target velocity."""
    monkeypatch.undo()
    import dataclasses
    fields = {f.name for f in dataclasses.fields(M.Config)}
    kw = dict(hidden_size=64, num_layers=2, num_attention_heads=HEADS, attention_head_dim=DIM, ffn_dim=128, text_dim=32,
              in_channels=24, audio_in_channels=32, time_embed_dim=32, time_embed_hidden_dim=32, freq_dim=32,
              num_refiner_layers=1, rope_freq_dim=8)
    cfg = M.Config(**{k: v for k, v in kw.items() if k in fields})
    packed = _layout()
    mx.random.seed(1)
    dit = M.FastH3DiT(cfg)
    rope = M.rotary_tables(cfg, packed.position_ids)
    nv, na = int(packed.video_rows.shape[0]), int(packed.audio_rows.shape[0])
    patch = cfg.in_channels * 4
    video, audio = mx.random.normal((nv, patch)), mx.random.normal((na, cfg.audio_in_channels))
    text = mx.random.normal((1, 37, cfg.hidden_size)).astype(mx.bfloat16)
    temb = dit.temb(mx.array([0.2, 0.999]))
    f = refkv.frozen_rows(packed)
    plan = np.array([1] * f + [0] * (int(packed.rows) - f))
    kv = refkv.RefKV(_router(packed, "reference"), packed, 2, "bf16")
    kv.begin(0)
    va, aa = dit.forward(video, audio, text, temb, plan, packed, rope, kv)
    kv.end()
    kv.begin(1)
    hv, ha = packed.condition_video_rows, packed.condition_audio_rows
    vb, ab = dit.forward_target(video[hv:], audio[ha:], temb, plan, packed, rope, kv)
    kv.end()
    assert vb.shape == va[hv:].shape and ab.shape == aa[ha:].shape
    assert float(mx.abs(vb - va[hv:]).max()) < 0.05 and float(mx.abs(ab - aa[ha:]).max()) < 0.05
    assert float(mx.abs(va[hv:]).mean()) > 0.05


def test_reference_latents_cache_roundtrip(tmp_path):
    from PIL import Image
    im = Image.new("RGB", (64, 32), (10, 20, 30))
    (tmp_path / "m" / "video_vae").mkdir(parents=True)
    key = R2._image_key(tmp_path / "c", tmp_path / "m", im)
    assert R2._read_latents(key) is None
    lat = mx.random.normal((1, 4, 1, 2, 2))
    R2._write_latents(key, lat)
    assert np.array_equal(R2._read_latents(key), np.array(lat))
    assert R2._image_key(tmp_path / "c", tmp_path / "m", Image.new("RGB", (64, 32), (10, 20, 31))) != key
    assert R2._image_key(None, tmp_path, im) is None
