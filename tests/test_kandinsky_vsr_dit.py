"""Kandinsky 6.0 VSR 2.0 denoiser side in MLX: transformer, latent upscalers, PiFlow scheduler, tiling pipeline.

The pure-MLX tests run in Shuttrr's own venv (no torch). The parity tests compare against diffusers 0.43 at tiny
configs and skip where torch/diffusers are missing (run them with shutter-ref/sync/kandinsky-sr/parpy). The real
safetensors header test reads only the file headers from Hugging Face (Range requests) and skips offline.
"""

from __future__ import annotations

import json
import math
import struct
import urllib.request

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from shutter.families.kandinsky_vsr import pipeline as kpipe
from shutter.families.kandinsky_vsr import transformer as ktr
from shutter.families.kandinsky_vsr import weights as kw
from shutter.families.kandinsky_vsr.scheduler import PiflowScheduler
from shutter.families.kandinsky_vsr.upscaler import Kandinsky6SRLatentUpscalerBank, LatentUpscaler

REPO = "https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main"

# the released transformer/config.json (upstream format, as shipped in the Diffusers repo)
RELEASED_TR_CONFIG = {
    "attention_params": {
        "1024": {"causal": False, "chunk": False, "glob": False, "local": False, "type": "flash", "window": 3},
        "512": {"P": 0.8, "P_warmup_start": 0.95, "P_warmup_steps": 0, "add_sta": True, "causal": False,
                "chunk": False, "glob": False, "local": False, "method": "topcdf", "type": "nabla", "wH": 7,
                "wT": 11, "wW": 7, "window": 3}},
    "attribute_overrides": {}, "axes_dims": [16, 24, 24], "ff_dim": 7168, "in_text_dim": 3584,
    "in_text_dim2": 768, "in_visual_dim": 64, "instruct_type": "hybrid_anchor", "model_dim": 1792,
    "num_text_blocks": 2, "num_visual_blocks": 32, "out_visual_dim": 640, "patch_size": [1, 1, 1],
    "sr_params": {"cap_noise_timestep": False, "fps": 24, "lq_channel_noise_scale": 0.0, "lq_noise_scale": 0.7,
                  "lq_noise_type": "ddpm", "scale_factor": {"512": [1.0, 2.0, 2.0]}, "scheduler_scale": 5.0,
                  "visual_size": [512]},
    "time_dim": 512, "use_text": False, "visual_cond": True}

_UP_MODEL = {"architecture": "multi_scale", "bare_stem": True, "bottleneck_channels": None, "depthwise": False,
             "dims": 3, "expand_ratio": 1, "grn": False, "hidden_channels": 2048, "in_channels": 64,
             "input_skip": False, "kernel_size": 3, "modulated_norm": True, "modulated_output_proj": True,
             "num_mid_blocks": 3, "num_post_blocks": 3, "num_pre_blocks": 5, "stage_channels": [2048, 1024, 512],
             "temporal_mix": False, "temporal_padding": "replicate", "upsample_mode": "pxs_v2",
             "upsample_padding_mode": "zeros", "upscale_factor": 4}
RELEASED_UP_CONFIG = {
    "models": [{"model": dict(_UP_MODEL, enable_x2_entry=False), "target_scale": "4x"},
               {"model": dict(_UP_MODEL, enable_x2_entry=True, x2_adapter_blocks=2, x2_adapter_sources=[0, 4],
                              x2_finisher="pxs_residual", x2_tail_mode="private_full"), "target_scale": "2x"}],
    "scaling_factor": 0.910344004631042}

SMALL = dict(in_visual_dim=4, out_visual_dim=40, time_dim=32, patch_size=(1, 1, 1), model_dim=64, ff_dim=128,
             num_visual_blocks=2, axes_dims=(8, 12, 12), scale_factor=(1.0, 2.0, 2.0), nabla_threshold=0.8,
             nabla_window=(3, 3, 3))
SMALL_UP = dict(in_channels=4, stage_channels=(16, 8, 8), num_pre_blocks=2, num_mid_blocks=2, num_post_blocks=1,
                num_x2_adapter_blocks=2, scales=(2, 4))


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


# ------------------------------------------------------------------------------------------------- pure MLX

def test_config_from_released_json():
    c = ktr.Kandinsky6SRConfig.from_dict(RELEASED_TR_CONFIG)
    assert c.attention_type == "nabla" and c.nabla_threshold == 0.8 and c.nabla_window == (11, 7, 7)
    assert c.scale_factor == (1.0, 2.0, 2.0) and c.head_dim == 64 and c.num_heads == 28
    assert c.visual_in_channels == 129 and c.out_visual_dim == 640


def test_upscaler_config_from_released_json():
    c = kw.parse_upscaler_config(RELEASED_UP_CONFIG)
    assert c["scales"] == (2, 4) and c["stage_channels"] == (2048, 1024, 512)
    assert c["num_x2_adapter_blocks"] == 2 and abs(c["scaling_factor"] - 0.910344004631042) < 1e-12


def test_local_patch_roundtrip_and_order():
    grid = (2, 16, 24)
    x = mx.arange(2 * 16 * 24).reshape(1, 2, 16, 24, 1)
    p = ktr.local_patch(x, grid, 1)
    assert p.shape == (1, 2 * 2 * 3, 64, 1)
    # block 1 = frame 0, block row 0, block col 1: first token is (0, 0, 8)
    assert int(p[0, 1, 0, 0]) == 8 and int(p[0, 1, 9, 0]) == 24 + 9
    back = ktr.local_merge(p, grid, 1)
    assert mx.array_equal(back, x)


def test_sliding_tile_mask():
    m = ktr.sliding_tile_mask(4, 2, 3, (3, 3, 3))
    assert m.shape == (24, 24) and m.diagonal().all() and (m == m.T).all()
    # block (t=0,h=0,w=0) sees t<=1, w<=1, every h
    assert m[0].sum() == 2 * 2 * 2


def test_nabla_gather_equals_masked():
    mx.random.seed(0)
    B, h, S, D = 1, 2, 18 * 64, 16
    q, k, v = (mx.random.normal((B, h, S, D)) for _ in range(3))
    sta = mx.array(ktr.sliding_tile_mask(2, 3, 3, (3, 3, 3)))
    bm = ktr.nabla_block_mask(q, k, sta, 0.8)
    a = ktr.nabla_attention_masked(q, k, v, bm, 0.25)
    b = ktr.nabla_attention_gather(q, k, v, bm, 0.25, chunk_blocks=5)
    assert float(mx.abs(a - b).max()) < 1e-5
    for n in (1, 4, 7):
        c = ktr.nabla_attention_union(q, k, v, bm, 0.25, chunk_blocks=n)
        assert float(mx.abs(a - c).max()) < 1e-5


def test_small_transformer_runs_all_modes():
    cfg = ktr.Kandinsky6SRConfig(**SMALL)
    x = mx.random.normal((1, 2, 16, 16, 9))
    t = mx.array([714.0])
    outs = {}
    for mode in ktr.ATTENTION_MODES:
        m = ktr.Kandinsky6SRTransformer3DModel(cfg, dtype=mx.float32, attention=mode)
        if outs:
            m.load_weights(first)
        else:
            from mlx.utils import tree_flatten
            first = tree_flatten(m.parameters())
        outs[mode] = m(x, t)
        assert outs[mode].shape == (1, 2, 16, 16, 40)
    assert float(mx.abs(outs["nabla_gather"] - outs["nabla_mask"]).max()) < 1e-4
    assert float(mx.abs(outs["nabla_union"] - outs["nabla_mask"]).max()) < 1e-4


def test_upscaler_shapes():
    bank = Kandinsky6SRLatentUpscalerBank(SMALL_UP, scales=(2, 4))
    z = mx.random.normal((1, 3, 4, 6, 4))
    assert bank(z, 4).shape == (1, 3, 16, 24, 4)
    assert bank(z, 2).shape == (1, 3, 8, 12, 4)


def test_scheduler_schedule():
    s = PiflowScheduler(shift=5.0, n_grid=10)
    ts = s.set_timesteps(2)
    assert np.allclose(ts, [1000.0, 1000 * 5 * (1 / 3) / (1 + 4 / 3)], atol=1e-3)
    plan0, plan1 = s._substep_plan(0), s._substep_plan(1)
    assert len(plan0) == 85 and len(plan1) == 43
    assert abs(plan1[-1][4]) < 1e-4  # ends at sigma(eps) ~ 5e-6


def test_tile_positions_and_window():
    assert kpipe.tile_positions(100, 200, 0.2, 16) == [0]
    pos = kpipe.tile_positions(1080, 256, 0.2, 16)
    assert pos[0] == 0 and pos[-1] == (1080 - 256) // 16 * 16
    assert all(b - a <= 256 * 0.8 for a, b in zip(pos, pos[1:]))
    w = kpipe.hann_window_2d(4, 6)
    # torch.hann_window is periodic by default, so the [1:-1] window is not symmetric (kept as in diffusers)
    assert w.min() > 0 and w.shape == (4, 6)
    plan = kpipe.plan_tiles(720, 1280, 2, snap=16)
    assert plan["base"] == (512, 768) and plan["tile"] == (256, 384)


def test_pipeline_runs_with_stubs():
    C = 4
    sched = PiflowScheduler()
    def tr(inp, t):
        return mx.concatenate([inp[..., :C] * 0.1 * (g + 1) for g in range(10)], axis=-1)
    enc, dec = _mlx_stubs(C)
    pipe = kpipe.Kandinsky6SRVideoPipeline(tr, sched, enc, dec, {2: _mk_up(2), 4: _mk_up(4)}, 0.91,
                                           tile_sizes=((128, 128), (128, 192), (192, 128)), dtype=mx.float32)
    video = np.random.default_rng(0).uniform(-1, 1, (1, 5, 96, 160, 3)).astype(np.float32)
    out = pipe(video, resolution_scale=2, num_inference_steps=2)
    assert out.shape == (1, 5, 192, 320, 3) and np.isfinite(out).all()


# ----------------------------------------------------------------------------------- shared stubs (both sides)

_M = np.array([[1.0, 0.5, -0.3, 0.2], [0.1, -1.0, 0.4, 0.3], [0.2, 0.3, 1.0, -0.5]], np.float32)  # 3 -> 4


def _mlx_stubs(C):
    M = mx.array(_M[:, :C])

    def enc(v):  # (B,F,H,W,3) -> (B,T,H/16,W/16,C)
        v = v[:, ::4]
        B, T, H, W, _ = v.shape
        v = v.reshape(B, T, H // 16, 16, W // 16, 16, 3).mean(axis=(3, 5))
        return v @ M

    def dec(z):  # (B,T,h,w,C) -> (B,F,16h,16w,3)
        p = mx.tanh(z[..., :3])
        p = mx.repeat(mx.repeat(p, 16, axis=2), 16, axis=3)
        frames = [p[:, :1]] + [mx.repeat(p[:, i:i + 1], 4, axis=1) for i in range(1, p.shape[1])]
        return mx.concatenate(frames, axis=1)

    return enc, dec


def _mk_up(s):
    return lambda z: mx.tanh(mx.repeat(mx.repeat(z, s, axis=2), s, axis=3)) * 1.5


# ---------------------------------------------------------------------------------------------- parity (torch)

def _torch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    torch.manual_seed(0)
    return torch


@pytest.fixture
def mlx_cpu():
    """Parity runs on MLX's CPU device: on M5 GPUs MLX runs float32 matmuls/convs through TF32 by default
    (MLX_ENABLE_TF32), ~1e-3 relative error, which would hide real porting bugs."""
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


def _sparse_flex(monkeypatch, dt, torch):
    """diffusers builds NABLA as `BlockMask.from_kv_blocks(..., mask_mod=None)` with every selected block "full".
    The compiled flex kernel (what the model runs with on CUDA) honours that sparsity, but PyTorch's *eager* flex
    fallback evaluates only mask_mod (a no-op here) over the whole score matrix, i.e. runs full dense attention.
    To compare against the trained semantics, rebuild the same block mask with an explicit mask_mod so eager flex
    applies it."""
    from torch.nn.attention.flex_attention import create_block_mask
    orig = dt.nabla_block_mask

    def sparse(q, k, sta, thr=0.9, block_size=64):
        dense = orig(q, k, sta, thr=thr, block_size=block_size).to_dense().bool()
        B, h, S, _ = q.shape
        return create_block_mask(lambda b, hh, qi, ki: dense[b, hh, qi // block_size, ki // block_size],
                                 B, h, S, S, device="cpu", BLOCK_SIZE=block_size)
    monkeypatch.setattr(dt, "nabla_block_mask", sparse)


def _randomize(torch, module, scale=0.1):
    """Re-randomise every parameter that diffusers zero-/one-initialises so the test exercises it."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in module.named_parameters():
            if n.endswith("pooled_bias") or "norm" in n or n.endswith("gamma"):
                p.copy_(1.0 + scale * torch.randn(p.shape, generator=g) if not n.endswith("pooled_bias")
                        else torch.randn(p.shape, generator=g))
            elif n.endswith("bias"):
                p.copy_(scale * torch.randn(p.shape, generator=g))


def test_transformer_parity(mlx_cpu, monkeypatch):
    torch = _torch()
    from diffusers import Kandinsky6SRTransformer3DModel as TModel
    from diffusers.models.transformers import transformer_kandinsky6_sr as dt
    _sparse_flex(monkeypatch, dt, torch)
    ref = TModel(**SMALL, tile_sizes=((128, 128),)).eval()
    _randomize(torch, ref)
    x = torch.randn(1, 3, 16, 24, 9)
    t = torch.tensor([714.2857])
    with torch.no_grad():
        want = ref(x, t, return_dict=False)[0].numpy()

    cfg = ktr.Kandinsky6SRConfig(**SMALL)
    for mode in ("nabla_mask", "nabla_gather"):
        m = ktr.Kandinsky6SRTransformer3DModel(cfg, dtype=mx.float32, attention=mode)
        m.load_weights(kw.convert_transformer(ref.state_dict(), m), strict=True)
        got = np.array(m(mx.array(x.numpy()), mx.array(t.numpy())))
        err = _rel(got, want)
        print(f"transformer parity [{mode}] rel max err {err:.2e}")
        assert err < 1e-4

    # the NABLA block mask itself, on the same q/k
    monkeypatch.undo()
    q = torch.randn(1, 2, 18 * 64, 32)
    k = torch.randn(1, 2, 18 * 64, 32)
    sta = dt.sliding_tile_mask(3, 2, 3, (3, 3, 3), torch.device("cpu"))
    bm = dt.nabla_block_mask(q, k, sta, thr=0.8)
    want_mask = bm.to_dense().numpy().astype(bool)
    got_mask = np.array(ktr.nabla_block_mask(mx.array(q.numpy()), mx.array(k.numpy()),
                                             mx.array(ktr.sliding_tile_mask(3, 2, 3, (3, 3, 3))), 0.8))
    assert (want_mask == got_mask).all()
    assert (ktr.sliding_tile_mask(3, 2, 3, (3, 3, 3)) == sta.numpy()).all()


def test_nabla_mask_bf16_differs_only_at_ties(mlx_cpu):
    """In bfloat16 the block mask matches diffusers' except where tied softmax values straddle the top-cdf cut
    (sort tie order is implementation-defined; torch CPU and CUDA differ there too)."""
    torch = _torch()
    from diffusers.models.transformers import transformer_kandinsky6_sr as dt
    q = (torch.randn(1, 2, 24 * 64, 64) * 2).bfloat16()
    k = (torch.randn(1, 2, 24 * 64, 64) * 2).bfloat16()
    sta = dt.sliding_tile_mask(2, 3, 4, (3, 3, 3), torch.device("cpu"))
    want = dt.nabla_block_mask(q, k, sta, thr=0.8).to_dense().bool().numpy()
    got = np.array(ktr.nabla_block_mask(mx.array(q.float().numpy()).astype(mx.bfloat16),
                                        mx.array(k.float().numpy()).astype(mx.bfloat16),
                                        mx.array(sta.numpy()), 0.8))
    qa = q.reshape(1, 2, 24, 64, 64).mean(-2)
    ka = k.reshape(1, 2, 24, 64, 64).mean(-2).transpose(-2, -1)
    am = torch.softmax((qa @ ka) / 8.0, -1).float().numpy()
    bad = np.argwhere(want != got)
    print(f"bf16 NABLA mask: {len(bad)} of {want.size} entries differ")
    assert len(bad) < 0.05 * want.size
    for b, h, i, j in bad:
        assert (am[b, h, i] == am[b, h, i, j]).sum() > 1


def test_transformer_eager_reference_is_dense(mlx_cpu):
    """Unpatched diffusers on CPU (eager flex, mask ignored, see _sparse_flex) equals our "dense" mode."""
    torch = _torch()
    from diffusers import Kandinsky6SRTransformer3DModel as TModel
    ref = TModel(**SMALL, tile_sizes=((128, 128),)).eval()
    _randomize(torch, ref)
    x = torch.randn(1, 2, 16, 24, 9)
    t = torch.tensor([714.2857])
    with torch.no_grad():
        want = ref(x, t, return_dict=False)[0].numpy()
    m = ktr.Kandinsky6SRTransformer3DModel(ktr.Kandinsky6SRConfig(**SMALL), dtype=mx.float32, attention="dense")
    m.load_weights(kw.convert_transformer(ref.state_dict(), m), strict=True)
    err = _rel(np.array(m(mx.array(x.numpy()), mx.array(t.numpy()))), want)
    print(f"transformer [dense] vs eager diffusers rel max err {err:.2e}")
    assert err < 1e-4


def test_transformer_bf16_close(monkeypatch):
    """bf16 compute (float32 islands kept) stays close to the float32 reference."""
    torch = _torch()
    from diffusers import Kandinsky6SRTransformer3DModel as TModel
    from diffusers.models.transformers import transformer_kandinsky6_sr as dt
    _sparse_flex(monkeypatch, dt, torch)
    ref = TModel(**SMALL, tile_sizes=((128, 128),)).eval()
    _randomize(torch, ref)
    x = torch.randn(1, 2, 16, 16, 9)
    t = torch.tensor([1000.0])
    with torch.no_grad():
        want = ref(x, t, return_dict=False)[0].numpy()
    m = ktr.Kandinsky6SRTransformer3DModel(ktr.Kandinsky6SRConfig(**SMALL), dtype=mx.bfloat16)
    m.load_weights(kw.convert_transformer(ref.state_dict(), m), strict=True)
    got = np.array(m(mx.array(x.numpy()), mx.array(t.numpy())).astype(mx.float32))
    err = _rel(got, want)
    print(f"transformer bf16 vs fp32 reference rel max err {err:.2e}")
    assert err < 5e-2


@pytest.mark.parametrize("scale", [4, 2])
def test_upscaler_parity(scale, mlx_cpu):
    torch = _torch()
    from diffusers import Kandinsky6SRLatentUpscalerBank as TBank
    ref = TBank(**SMALL_UP).eval()
    _randomize(torch, ref)
    z = torch.randn(1, 4, 3, 4, 6)
    with torch.no_grad():
        want = ref(z, scale=scale, return_dict=False)[0].permute(0, 2, 3, 4, 1).numpy()
    bank = Kandinsky6SRLatentUpscalerBank(SMALL_UP, scales=())
    for with_unused in (False, True):
        m = bank.build(scale, with_unused)
        weights, skipped = kw.convert_upscaler(ref.state_dict(), m, SMALL_UP["scales"].index(scale), mx.float32)
        m.load_weights(weights, strict=True)
        assert bool(skipped) == (not with_unused)
        got = np.array(m(mx.array(z.permute(0, 2, 3, 4, 1).numpy())))
        err = _rel(got, want)
        print(f"upscaler x{scale} parity (with_unused={with_unused}) rel max err {err:.2e}")
        assert err < 1e-4


def test_tiling_helpers_parity():
    torch = _torch()
    import torch.nn.functional as F
    from diffusers.pipelines.kandinsky6 import pipeline_kandinsky6_sr as dp
    for args in [(1080, 256, 0.2, 16), (720, 384, 0.2, 16), (1920, 384, 0.35, 16), (200, 256, 0.2, 16)]:
        assert kpipe.tile_positions(*args) == dp._tile_positions(*args)
    for h, w in [(512, 768), (512, 512), (7, 5)]:
        assert np.abs(kpipe.hann_window_2d(h, w) - dp._hann_window_2d(h, w, torch.device("cpu")).numpy()).max() < 1e-6
    x = torch.randn(2, 3, 96, 160)
    for size in [(112, 176), (192, 320), (50, 70)]:
        want = F.interpolate(x, size=size, mode="bilinear", align_corners=False).permute(0, 2, 3, 1).numpy()
        got = np.array(kpipe.bilinear_resize(mx.array(x.permute(0, 2, 3, 1).numpy()), size))
        assert np.abs(got - want).max() < 1e-5


def test_scheduler_parity(mlx_cpu):
    torch = _torch()
    from diffusers import PiflowScheduler as TSched
    cfg = {"eps": 1e-06, "final_step_size_scale": 0.5, "n_grid": 10, "num_policy_substeps": 128,
           "num_train_timesteps": 1000, "shift": 5.0}
    ref = TSched(**cfg)
    ref.set_timesteps(2)
    mine = PiflowScheduler(**cfg)
    ts = mine.set_timesteps(2)
    assert np.array_equal(ts, ref.timesteps.numpy()) and np.array_equal(mine.sigmas, ref.sigmas.numpy())
    g = torch.Generator().manual_seed(3)
    sample = torch.randn(2, 3, 4, 6, 4, generator=g)
    x_ref, x_mine = sample.clone(), mx.array(sample.numpy())
    for i, t in enumerate(ref.timesteps):
        out = torch.randn(2, 3, 4, 6, 40, generator=g)
        x_ref = ref.step(out, t, x_ref, return_dict=False)[0]
        x_mine = mine.step(mx.array(out.numpy()), i, x_mine)
        err = float(np.abs(np.array(x_mine) - x_ref.numpy()).max())
        print(f"scheduler step {i} max abs err {err:.2e} (output scale {float(x_ref.abs().max()):.2f})")
        assert err < 1e-5


@pytest.mark.parametrize("resolution_scale", [2, 2.25, 4])
def test_pipeline_parity(resolution_scale, monkeypatch, mlx_cpu):
    torch = _torch()
    import contextlib
    import types
    from diffusers import Kandinsky6SRPipeline, PiflowScheduler as TSched
    from diffusers.pipelines.kandinsky6 import pipeline_kandinsky6_sr as dp

    C, NG = 4, 10
    tiles = ((128, 128), (128, 192), (192, 128))
    M = torch.tensor(_M[:, :C])
    noises = []

    def fake_randn(shape, generator=None, device=None, dtype=None):
        n = torch.randn(shape, generator=torch.Generator().manual_seed(100 + len(noises)))
        noises.append(n.numpy())
        return n

    monkeypatch.setattr(dp, "randn_tensor", fake_randn)

    class Dist:
        def __init__(self, z):
            self.z = z

        def mode(self):
            return self.z

    class VAE:
        dtype = torch.float32
        config = types.SimpleNamespace(scaling_factor=0.91)

        def encode(self, v, return_dict=False):  # (B,3,F,H,W)
            v = v[:, :, ::4].permute(0, 2, 3, 4, 1)
            B, T, H, W, _ = v.shape
            v = v.reshape(B, T, H // 16, 16, W // 16, 16, 3).mean(dim=(3, 5)) @ M
            return (Dist(v.permute(0, 4, 1, 2, 3)),)

        def decode(self, z, return_dict=False):  # (B,C,T,h,w)
            p = torch.tanh(z[:, :3]).repeat_interleave(16, 3).repeat_interleave(16, 4)
            frames = [p[:, :, :1]] + [p[:, :, i:i + 1].repeat_interleave(4, 2) for i in range(1, p.shape[2])]
            return (torch.cat(frames, 2),)

    class TR:
        dtype = torch.float32
        config = types.SimpleNamespace(tile_sizes=tiles)

        def __call__(self, hidden_states, timestep, return_dict=False):
            x = hidden_states[..., :C]
            tt = timestep.reshape(-1, 1, 1, 1, 1) / 1000
            return (torch.cat([x * 0.1 * (g + 1) + tt * 0.01 * (g % 3) for g in range(NG)], -1),)

    class UP:
        config = types.SimpleNamespace(scales=(2, 4))

        def __call__(self, z, scale, return_dict=False):
            return (torch.tanh(z.repeat_interleave(scale, 3).repeat_interleave(scale, 4)) * 1.5,)

    class Pipe(Kandinsky6SRPipeline):
        _execution_device = property(lambda self: torch.device("cpu"))

        def progress_bar(self, total=None):
            return contextlib.nullcontext(types.SimpleNamespace(update=lambda: None))

        def maybe_free_model_hooks(self):
            pass

    pipe = object.__new__(Pipe)
    for k, v in dict(transformer=TR(), vae=VAE(), latent_upscaler=UP(), vae_scale_factor_spatial=16,
                     vae_scale_factor_temporal=4, transformer_tile_sizes=tiles,
                     scheduler=TSched(n_grid=NG),
                     video_processor=types.SimpleNamespace(preprocess_video=lambda v: v,
                                                           postprocess_video=lambda v, output_type: v)).items():
        object.__setattr__(pipe, k, v)

    video = np.random.default_rng(5).uniform(-1, 1, (1, 5, 96, 160, 3)).astype(np.float32)
    want = pipe(torch.tensor(video).permute(0, 4, 1, 2, 3), resolution_scale=resolution_scale,
                num_inference_steps=2, return_dict=False)[0].permute(0, 2, 3, 4, 1).numpy()

    enc, dec = _mlx_stubs(C)
    mk_up = _mk_up

    def tr(inp, t):
        x = inp[..., :C]
        tt = (t / 1000).reshape(-1, 1, 1, 1, 1)
        return mx.concatenate([x * 0.1 * (g + 1) + tt * 0.01 * (g % 3) for g in range(NG)], axis=-1)

    used = iter(noises)
    mine = kpipe.Kandinsky6SRVideoPipeline(tr, PiflowScheduler(n_grid=NG), enc, dec, {2: mk_up(2), 4: mk_up(4)},
                                           0.91, tile_sizes=tiles, dtype=mx.float32)
    got = mine(video, resolution_scale=resolution_scale, num_inference_steps=2,
               noise_fn=lambda shape, b, start: next(used))
    assert got.shape == want.shape
    err = float(np.abs(got - want).max())
    print(f"pipeline parity x{resolution_scale}: out {got.shape}, {len(noises)} tiles, max abs err {err:.2e}")
    assert err < 1e-4


# ------------------------------------------------------------------------------------- real checkpoint headers

def _header(url):
    def get(rng):
        req = urllib.request.Request(url, headers={"Range": f"bytes={rng}", "User-Agent": "shuttrr-tests"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read()
    n = struct.unpack("<Q", get("0-7")[:8])[0]
    return json.loads(get(f"8-{7 + n}"))


@pytest.fixture(scope="module")
def real_headers():
    try:
        return (_header(f"{REPO}/transformer/diffusion_pytorch_model.safetensors"),
                _header(f"{REPO}/latent_upscaler/diffusion_pytorch_model.safetensors"))
    except Exception as e:  # offline / HF down
        pytest.skip(f"Hugging Face not reachable: {e}")


def test_real_header_key_coverage(real_headers):
    tr_h, up_h = real_headers
    r = kw.compare_header(tr_h, kw.expected_transformer_tensors(ktr.Kandinsky6SRConfig.from_dict(RELEASED_TR_CONFIG)))
    assert not (r["missing"] or r["extra"] or r["shape_mismatch"]), r
    assert r["tensors"] == 459 and r["params"] == 1_414_263_936
    r = kw.compare_header(up_h, kw.expected_upscaler_tensors(RELEASED_UP_CONFIG))
    assert not (r["missing"] or r["extra"] or r["shape_mismatch"]), r
    assert r["tensors"] == 489 and r["params"] == 3_654_021_952


def test_dense_per_head_and_compiled_block_bit_identical():
    """Per-head SDPA calls and the compiled elementwise helpers give exactly the eager / one-call result."""
    import mlx.core as mx
    from shutter.families.kandinsky_vsr import transformer as TR
    rng = np.random.default_rng(0)
    q, k, v = (mx.array(rng.standard_normal((1, 6, 256, 64)).astype(np.float32)).astype(mx.bfloat16)
               for _ in range(3))
    one = TR.dense_attention(q, k, v, 0.125, heads_per_call=0)
    for hpc in (1, 2, 4):
        assert mx.array_equal(TR.dense_attention(q, k, v, 0.125, heads_per_call=hpc), one).item()
    x = mx.array(rng.standard_normal((1, 64, 32)).astype(np.float32)).astype(mx.bfloat16)
    sc, sh = mx.array(rng.standard_normal((1, 32)).astype(np.float32)), mx.array(rng.standard_normal((1, 32)).astype(np.float32))
    assert mx.array_equal(TR.norm_scale_shift(x, sc, sh), TR.scale_shift(TR.layer_norm_f32(x), x.dtype, sc, sh)).item()
    assert mx.array_equal(TR.gate_sum_c(x, x * 2, sc), TR.gate_sum(x, x * 2, sc)).item()
    t = mx.array(rng.standard_normal((1, 64, 2, 16)).astype(np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((16,)).astype(np.float32))
    cos, sin = mx.cos(mx.arange(64 * 8).reshape(64, 8) * 0.1), mx.sin(mx.arange(64 * 8).reshape(64, 8) * 0.1)
    eager = TR.apply_rotary(mx.fast.rms_norm(t.astype(mx.float32), w, TR.F32_EPS).astype(t.dtype), cos, sin)
    assert mx.array_equal(TR.qk_norm_rope(t, w, cos, sin), eager).item()


def test_nabla_flash_kernel_matches_masked_attention():
    import mlx.core as mx
    from shutter.families.kandinsky_vsr import transformer as TR
    from shutter.kernels import nabla_flash as NF
    if not mx.metal.is_available():
        pytest.skip("needs a Metal GPU")
    rng = np.random.default_rng(1)
    B, H, nb, D = 1, 3, 12, 64
    q, k, v = (mx.array(rng.standard_normal((B, H, nb * 64, D)).astype(np.float32)).astype(mx.bfloat16)
               for _ in range(3))
    m = mx.array(rng.random((B, H, nb, nb)) < 0.4) | mx.eye(nb, dtype=mx.bool_)[None, None]
    ref = TR.nabla_attention_masked(q, k, v, m, 0.125).astype(mx.float32)
    for impl in ("auto", "steel"):
        o = NF.nabla_flash(q, k, v, m, 0.125, impl=impl).astype(mx.float32)
        assert mx.abs(o - ref).max().item() <= 0.02 * mx.abs(ref).max().item(), impl
