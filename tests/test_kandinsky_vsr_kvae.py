"""Kandinsky 6.0 video VAE (KVAE-3D-2.0) MLX port: parity vs diffusers, chunk equivalence, real-key coverage.

Parity tests need torch + diffusers (run them with the side-by-side interpreter
shutter-ref/sync/kandinsky-sr/parpy); they skip cleanly in the plain Shuttrr venv, where the pure-MLX tests run.
Everything is tiny (random weights, small widths), well under 1 GB.
"""

from __future__ import annotations

import json
import os
import struct
import urllib.request

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from shutter.families.kandinsky_vsr.kvae import KVAE, REAL_CONFIG, KVAEConfig  # noqa: E402
from shutter.families.kandinsky_vsr.kvae_weights import (  # noqa: E402
    KVAEWeightError,
    load_state_dict,
    plan,
)
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

SMALL = dict(
    in_channels=3,
    out_channels=3,
    latent_channels=8,
    encoder_block_out_channels=(4, 8, 16, 16, 32),
    decoder_block_out_channels=(4, 16, 16, 32, 32),
    layers_per_block=2,
    temporal_compression_ratio=4,
    temporal_compression_start_level=1,
)

REPO_VAE = (
    "https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/"
    "vae/diffusion_pytorch_model.safetensors"
)


def _random_mlx(cfg, seed=0, dtype=mx.float32):
    m = KVAE(cfg, dtype=dtype)
    rng = np.random.default_rng(seed)
    params = []
    for k, v in tree_flatten(m.parameters()):
        if k.endswith("gamma"):
            a = 1.0 + 0.1 * rng.standard_normal(v.shape)
        else:
            fan_in = int(np.prod(v.shape[1:])) if v.ndim > 1 else 1
            a = rng.standard_normal(v.shape) / np.sqrt(max(fan_in, 1)) * (1.0 if v.ndim > 1 else 0.1)
        params.append((k, mx.array(a.astype(np.float32)).astype(dtype)))
    m.update(tree_unflatten(params))
    mx.eval(m.parameters())
    return m


def _err(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    return float(d.max()), float(d.mean()), float(np.abs(b).max())


# ------------------------------------------------------------------------------------------------ pure MLX tests


def test_config_from_real_json():
    c = KVAEConfig.from_dict(REAL_CONFIG)
    assert c.encoder_block_out_channels == (16, 128, 256, 512, 1024)
    assert c.decoder_block_out_channels == (16, 256, 512, 1024, 2048)
    assert c.latent_channels == 64 and c.layers_per_block == 2


def test_shapes_small():
    m = _random_mlx(SMALL)
    x = mx.array(np.random.default_rng(1).uniform(-1, 1, (1, 3, 9, 32, 48)).astype(np.float32))
    z = m.encode(x, chunk_frames=None)
    assert z.shape == (1, 8, 3, 2, 3)
    y = m.decode(z, chunk_frames=None)
    assert y.shape == (1, 3, 9, 32, 48)


@pytest.mark.parametrize("chunk", [1, 2, 3])
def test_chunk_equivalence_mlx(chunk):
    m = _random_mlx(SMALL, seed=3)
    rng = np.random.default_rng(4)
    x = mx.array(rng.uniform(-1, 1, (1, 3, 25, 32, 32)).astype(np.float32))  # 7 latent frames
    full = m.encode(x, chunk_frames=None)
    part = m.encode(x, chunk_frames=chunk)
    mx_, mean_, scale = _err(part, full)
    assert mx_ <= 1e-5 * max(scale, 1), (mx_, mean_, scale)

    z = mx.array(rng.standard_normal((1, 8, 7, 2, 2)).astype(np.float32))
    full = m.decode(z, chunk_frames=None)
    part = m.decode(z, chunk_frames=chunk)
    mx_, mean_, scale = _err(part, full)
    assert mx_ <= 1e-5 * max(scale, 1), (mx_, mean_, scale)


def test_streaming_head_tail_exact():
    m = _random_mlx(SMALL, seed=12)
    rng = np.random.default_rng(13)
    x = mx.array(rng.uniform(-1, 1, (1, 3, 13, 32, 32)).astype(np.float32))
    ref = m.encode(x, chunk_frames=None, head_frames=None)
    for hf in (1, 2, 5):
        e = _err(m.encode(x, chunk_frames=2, head_frames=hf), ref)
        assert e[0] <= 1e-5 * max(e[2], 1), (hf, e)
    z = mx.array(rng.standard_normal((1, 8, 4, 2, 2)).astype(np.float32))
    ref = m.decode(z, chunk_frames=None, tail_frames=None)
    for tf in (1, 3, 4):
        e = _err(m.decode(z, chunk_frames=2, tail_frames=tf), ref)
        assert e[0] <= 1e-5 * max(e[2], 1), (tf, e)


@pytest.mark.parametrize("budget", [1, 3000, 20000])
def test_conv_budget_split_exact(monkeypatch, budget):
    """Row-strip / frame-group conv splitting gives the same output (budget 1 = one output row per call)."""
    import shutter.families.kandinsky_vsr.kvae as K

    m = _random_mlx(SMALL, seed=14)
    rng = np.random.default_rng(15)
    x = mx.array(rng.uniform(-1, 1, (1, 3, 5, 32, 32)).astype(np.float32))
    z = mx.array(rng.standard_normal((1, 8, 3, 2, 2)).astype(np.float32))
    with mx.stream(mx.cpu):
        monkeypatch.setattr(K, "CONV_BUDGET", None)
        e_ref, d_ref = m.encode(x), m.decode(z)
        monkeypatch.setattr(K, "CONV_BUDGET", budget)
        e1, d1 = _err(m.encode(x), e_ref), _err(m.decode(z), d_ref)
    assert e1[0] <= 1e-5 * max(e1[2], 1) and d1[0] <= 1e-5 * max(d1[2], 1), (e1, d1)


def test_bf16_close_to_fp32():
    m32 = _random_mlx(SMALL, seed=5)
    m16 = KVAE(SMALL, dtype=mx.bfloat16)
    m16.update(tree_unflatten([(k, v.astype(mx.bfloat16)) for k, v in tree_flatten(m32.parameters())]))
    z = mx.array(np.random.default_rng(6).standard_normal((1, 8, 3, 2, 2)).astype(np.float32))
    a = m32.decode(z, chunk_frames=1)
    b = m16.decode(z, chunk_frames=1).astype(mx.float32)
    mx_, mean_, scale = _err(b, a)
    assert mean_ <= 0.03 * scale, (mx_, mean_, scale)


def test_tiled_decode_runs_and_is_close():
    m = _random_mlx(SMALL, seed=7)
    z = mx.array(np.random.default_rng(8).standard_normal((1, 8, 2, 4, 6)).astype(np.float32))
    full = m.decode(z, chunk_frames=None)
    tiled = m.decode(z, chunk_frames=None, tile=(4, 4), tile_overlap=2)
    assert tiled.shape == full.shape
    # lossy by design: only a sanity bound
    assert float(mx.abs(tiled - full).mean()) < float(mx.abs(full).mean())


def test_weight_mismatch_raises():
    m = KVAE(SMALL, dtype=mx.float32)
    shapes = {k: v.shape for k, v in tree_flatten(m.parameters())}
    # diffusers layout for the shapes
    src = {}
    for k, s in shapes.items():
        src[k] = s
    with pytest.raises(KVAEWeightError):
        plan(m, {k: v for k, v in list(src.items())[1:]})


def _real_header():
    path = os.environ.get("KVAE_HEADER_JSON")
    if path and os.path.exists(path):
        h = json.load(open(path))
    else:
        try:
            r = urllib.request.urlopen(urllib.request.Request(REPO_VAE, headers={"Range": "bytes=0-7"}), timeout=20)
            (n,) = struct.unpack("<Q", r.read())
            r = urllib.request.urlopen(
                urllib.request.Request(REPO_VAE, headers={"Range": f"bytes=8-{7 + n}"}), timeout=60
            )
            h = json.loads(r.read())
        except Exception as e:  # offline
            pytest.skip(f"real header not reachable: {e}")
    h.pop("__metadata__", None)
    return h


def test_real_header_key_coverage():
    """Every tensor of the real 6.96 GB vae file maps onto the full-size MLX module (names + shapes), header only."""
    h = _real_header()
    m = KVAE(REAL_CONFIG, dtype=mx.bfloat16)  # lazy zeros: nothing allocated
    convs = plan(m, {k: v["shape"] for k, v in h.items()})
    assert len(convs) == len(h) == len(tree_flatten(m.parameters()))
    # decoder-only build takes just the decoder tensors
    d = KVAE(REAL_CONFIG, dtype=mx.bfloat16, parts=("decoder",))
    assert len(plan(d, {k: v["shape"] for k, v in h.items()})) == sum(k.startswith("decoder.") for k in h)


# ----------------------------------------------------------------------------------------- parity vs diffusers


def _diffusers():
    torch = pytest.importorskip("torch")
    mod = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kandinsky6_sr")
    return torch, mod


def _pair(seed=0):
    torch, mod = _diffusers()
    torch.manual_seed(seed)
    ref = mod.Kandinsky6SRVAE(**SMALL).eval()
    with torch.no_grad():  # non-trivial gammas
        for n, p in ref.named_parameters():
            if n.endswith("gamma"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif n.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
    from shutter.families.kandinsky_vsr.kvae_weights import torch_state_dict_to_mx

    m = KVAE(SMALL, dtype=mx.float32)
    load_state_dict(m, torch_state_dict_to_mx(ref.state_dict()))
    return torch, mod, ref, m


# MLX's GPU float32 matmuls run in TF32 by default (MLX_ENABLE_TF32=1; ~7e-4 relative error on this Mac), so the
# exact parity checks run on the CPU stream; the GPU variant uses a TF32-sized tolerance.
DEVICES = [("cpu", 1e-4), ("gpu", 2e-2)]


@pytest.mark.parametrize("device,tol", DEVICES)
@pytest.mark.parametrize("frames,size", [(9, (64, 64)), (21, (32, 48)), (1, (32, 32))])
def test_parity_encode_decode(frames, size, device, tol):
    with mx.stream(getattr(mx, device)):
        _parity_encode_decode(frames, size, tol)


def _parity_encode_decode(frames, size, tol):
    torch, mod, ref, m = _pair(seed=frames)
    rng = np.random.default_rng(frames)
    x = rng.uniform(-1, 1, (1, 3, frames, *size)).astype(np.float32)
    with torch.no_grad():
        post = ref.encode(torch.from_numpy(x)).latent_dist
        mean_ref = post.mode().numpy()
    for chunk in (None, 1, 4):
        mean = np.array(m.encode(mx.array(x), chunk_frames=chunk))
        e = _err(mean, mean_ref)
        print(f"encode T={frames} {size} chunk={chunk}: max {e[0]:.2e} mean {e[1]:.2e} scale {e[2]:.2f}")
        assert e[0] <= tol * max(e[2], 1), e

    z = rng.standard_normal(mean_ref.shape).astype(np.float32)
    with torch.no_grad():
        dec_ref = ref.decode(torch.from_numpy(z)).sample.numpy()
    for chunk in (None, 1, 4):
        dec = np.array(m.decode(mx.array(z), chunk_frames=chunk))
        assert dec.shape == dec_ref.shape
        e = _err(dec, dec_ref)
        print(f"decode T={frames} {size} chunk={chunk}: max {e[0]:.2e} mean {e[1]:.2e} scale {e[2]:.2f}")
        assert e[0] <= tol * max(e[2], 1), e


def test_parity_short_reference_segments(monkeypatch):
    """diffusers with 4-frame segments (many cache hand-offs, incl. stride-2 convs) vs MLX single pass."""
    torch, mod, ref, m = _pair(seed=11)
    monkeypatch.setattr(mod, "SEGMENT_FRAMES", 4)
    rng = np.random.default_rng(11)
    x = rng.uniform(-1, 1, (1, 3, 17, 32, 32)).astype(np.float32)
    with torch.no_grad():
        mean_ref = ref.encode(torch.from_numpy(x)).latent_dist.mode().numpy()
        z = rng.standard_normal(mean_ref.shape).astype(np.float32)
        dec_ref = ref.decode(torch.from_numpy(z)).sample.numpy()
    with mx.stream(mx.cpu):
        e1 = _err(np.array(m.encode(mx.array(x), chunk_frames=None)), mean_ref)
        e2 = _err(np.array(m.decode(mx.array(z), chunk_frames=None)), dec_ref)
    print("short-seg encode", e1, "decode", e2)
    assert e1[0] <= 1e-4 * max(e1[2], 1) and e2[0] <= 1e-4 * max(e2[2], 1)


def test_load_safetensors_file(tmp_path):
    """diffusers-saved safetensors -> lazy loader (decoder-only build reads only decoder tensors), bf16 cast."""
    torch, mod, ref, m = _pair(seed=21)
    from safetensors.torch import save_file

    from shutter.families.kandinsky_vsr.kvae_weights import load_safetensors

    path = tmp_path / "vae.safetensors"
    save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, str(path))
    d = KVAE(SMALL, dtype=mx.float32, parts=("decoder",))
    load_safetensors(d, path)
    z = mx.array(np.random.default_rng(21).standard_normal((1, 8, 2, 2, 2)).astype(np.float32))
    with mx.stream(mx.cpu):
        e = _err(d.decode(z), m.decode(z))
    assert e[0] == 0.0, e
    b = KVAE(SMALL, dtype=mx.bfloat16)
    load_safetensors(b, path)
    assert all(v.dtype == mx.bfloat16 for _, v in tree_flatten(b.parameters()))


def test_load_safetensors_subset_for_split_decode(tmp_path):
    """The split decode loads only the decoder parts it uses (modules set to None first): same low / high output
    as a full load, and the pruned parts are never read."""
    torch, mod, ref, m = _pair(seed=22)
    from safetensors.torch import save_file

    from shutter.families.kandinsky_vsr.kvae_weights import load_safetensors

    path = tmp_path / "vae.safetensors"
    save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, str(path))
    full = KVAE(SMALL, dtype=mx.float32, parts=("decoder",))
    load_safetensors(full, path)
    z = mx.array(np.random.default_rng(22).standard_normal((1, 2, 4, 4, 8)).astype(np.float32))
    with mx.stream(mx.cpu):
        want_low = mx.concatenate([y for _, y in full.decode_low(z, 1)], axis=1)
        want_high = np.concatenate([np.array(y) for _, y in full.decode_high(z, lambda s, n: want_low[:, s:s + n], 1)],
                                   axis=1)
    low = KVAE(SMALL, dtype=mx.float32, parts=("decoder",))
    top = len(low.decoder.up) - 1
    for i in range(top):
        low.decoder.up[i] = None
    low.decoder.up[top].upsample = None
    low.decoder.norm_out = low.decoder.conv_out = None
    load_safetensors(low, path, subset=True)
    hi = KVAE(SMALL, dtype=mx.float32, parts=("decoder",))
    hi.decoder.mid = None
    for i in range(len(hi.decoder.up[top].block)):
        hi.decoder.up[top].block[i] = None
    hi.decoder.conv_in = None
    load_safetensors(hi, path, subset=True)
    n_full = len(tree_flatten(full.parameters()))
    assert len(tree_flatten(low.parameters())) < n_full and len(tree_flatten(hi.parameters())) < n_full
    with mx.stream(mx.cpu):
        got_low = mx.concatenate([y for _, y in low.decode_low(z, 1)], axis=1)
        got_high = np.concatenate([np.array(y) for _, y in hi.decode_high(z, lambda s, n: got_low[:, s:s + n], 1)],
                                  axis=1)
    assert np.array_equal(np.array(got_low), np.array(want_low))
    assert np.array_equal(got_high, want_high)


# ---------------------------------------------------------------- split decode (low part once, high part in pieces)


def _cpu():
    return mx.stream(mx.cpu)


def test_split_decode_low_then_high_equals_full():
    with _cpu():
        m = _random_mlx(SMALL, seed=3)
        z = mx.array(np.random.default_rng(1).standard_normal((1, 4, 12, 10, 8)).astype(np.float32))
        full = np.array(m.decode(z.transpose(0, 4, 1, 2, 3), chunk_frames=1)).transpose(0, 2, 3, 4, 1)
        low = mx.concatenate([y for _, y in m.decode_low(z, 1)], axis=1)
        high = mx.concatenate([y for _, y in m.decode_high(z, lambda s, n: low[:, s:s + n], 1)], axis=1)
        assert np.array_equal(np.array(high), full)


def test_split_decode_pieces_with_halo_equal_whole_canvas():
    """Every op is a 3x3 conv, a per-pixel norm or a nearest upsample, so pieces cut with the receptive-field halo
    give the whole-canvas result (tiny model on the CPU: equal to float32 rounding of a different conv size)."""
    from shutter.families.kandinsky_vsr.run import HIGH_HALO, LOW_HALO, plan_pieces
    with _cpu():
        m = _random_mlx(SMALL, seed=4)
        T, h, w = 3, 30, 26
        z = mx.array(np.random.default_rng(2).standard_normal((1, T, h, w, 8)).astype(np.float32))
        low = mx.concatenate([y for _, y in m.decode_low(z, 1)], axis=1)
        whole = np.concatenate([np.array(y) for _, y in m.decode_high(z, lambda s, n: low[:, s:s + n], 1)], axis=1)
        for halo, part in ((HIGH_HALO, "high"), (LOW_HALO, "low")):
            pieces, _ = plan_pieces(h, w, 420 if part == "high" else 650, halo)
            assert len(pieces) > 2
            out = np.zeros_like(whole) if part == "high" else np.zeros(low.shape, np.float32)
            for (y0, y1, x0, x1, p0, p1, q0, q1) in pieces:
                if part == "high":
                    y = np.concatenate([np.array(a) for _, a in m.decode_high(
                        z[:, :, p0:p1, q0:q1], lambda s, n: low[:, s:s + n, p0:p1, q0:q1], 1)], axis=1)
                    out[:, :, y0 * 16:y1 * 16, x0 * 16:x1 * 16] = \
                        y[:, :, (y0 - p0) * 16:(y1 - p0) * 16, (x0 - q0) * 16:(x1 - q0) * 16]
                else:
                    y = np.concatenate([np.array(a) for _, a in m.decode_low(z[:, :, p0:p1, q0:q1], 1)], axis=1)
                    out[:, :, y0:y1, x0:x1] = y[:, :, y0 - p0:y1 - p0, x0 - q0:x1 - q0]
            ref = whole if part == "high" else np.array(low)
            assert np.abs(out - ref).max() <= 1e-4 * np.abs(ref).max(), part


def test_plan_pieces_covers_canvas_and_respects_area():
    from shutter.families.kandinsky_vsr.run import plan_pieces
    for h, w, area in ((96, 64, 2048), (64, 96, 2600), (32, 48, 100000), (135, 240, 4000)):
        pieces, total = plan_pieces(h, w, area, 6)
        cover = np.zeros((h, w), int)
        for (y0, y1, x0, x1, p0, p1, q0, q1) in pieces:
            cover[y0:y1, x0:x1] += 1
            assert (p1 - p0) * (q1 - q0) <= area
            assert p0 <= y0 and p1 >= y1 and q0 <= x0 and q1 >= x1
        assert (cover == 1).all()
