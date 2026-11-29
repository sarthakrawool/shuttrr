"""Kandinsky ImageSR 2.0 on MLX: tiling arithmetic, strength rules, adapter estimates, and (with torch + diffusers
installed) parity of the MLX DiT with the upstream PyTorch model."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from shutter.families.kandinsky_isr import pipeline as P

UPSTREAM_SRC = Path("/Users/sarthakrawool/Documents/Agency/shutter-ref/sync/kandinsky-sr/src/kandinsky-image-sr/src")


def test_tile_positions_cover_and_end_flush():
    assert P.tile_positions(500, 512, 384) == [0]
    pos = P.tile_positions(2000, 512, 384)
    assert pos[0] == 0 and pos[-1] == 2000 - 512
    assert all(b - a <= 384 for a, b in zip(pos, pos[1:]))


def test_window_edges_are_flat():
    w = P.boundary_aware_window(16, 16, top=True, bottom=False, left=False, right=True)
    assert np.allclose(w[:8, 8:], np.outer(np.ones(8), np.ones(8)))
    assert w[15, 0] < 1.0


def test_resolve_timestep_rules():
    baked = [0.05, 0.07, 0.15, 0.17, 0.244, 0.38]
    d = {"1": 0.05, "2": 0.15, "4": 0.244}
    assert P.resolve_timestep(2, None, None, d, baked) == 0.15
    assert P.resolve_timestep(4, None, 0, d, baked) == 0.17
    with pytest.raises(ValueError):
        P.resolve_timestep(2, 0.15, 3, d, baked)
    with pytest.raises(ValueError):
        P.resolve_timestep(2, 0.123, None, d, baked)
    with pytest.raises(ValueError):
        P.resolve_timestep(2, None, 9, d, baked)


def test_tile_grid_counts():
    g = P.tile_grid(1000, 1500, 2, 1024, 0.25)
    assert g["lq_tile"] == 512 and g["stride"] == 384
    assert len(g["cells"]) == len(g["tops"]) * len(g["lefts"])


def test_bicubic_matches_torch():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    rng = np.random.default_rng(0)
    x = rng.random((37, 53, 3)).astype(np.float32)
    for size in (64, 128, 256):
        ref = F.interpolate(torch.from_numpy(x).permute(2, 0, 1)[None], size=(size, size), mode="bicubic",
                            align_corners=False)[0].permute(1, 2, 0).numpy()
        assert np.abs(P.bicubic(x, size) - ref).max() < 2e-6


def test_window_matches_upstream_torch():
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(UPSTREAM_SRC))
    tiling = pytest.importorskip("kandinsky_image_sr.tiling")
    for flags in ((True, False, True, False), (False, True, False, True), (False, False, False, False)):
        t, b, l, r = flags
        ref = tiling.boundary_aware_window(64, 64, top=t, bottom=b, left=l, right=r, device="cpu").numpy()
        assert np.abs(P.boundary_aware_window(64, 64, top=t, bottom=b, left=l, right=r) - ref).max() < 1e-6


def test_small_dit_matches_upstream_torch():
    """Random weights at a small config: the MLX transformer on the CPU stream equals upstream's in float32 (the
    M5 GPU's float32 matmul is not bit-faithful, ~1e-3 relative, so parity runs on the CPU)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    sys.path.insert(0, str(UPSTREAM_SRC))
    bt = pytest.importorskip("kandinsky_image_sr.baked_transformer")
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from diffusers.models.transformers.transformer_kandinsky import fractal_flatten, fractal_unflatten
    from shutter.families.kandinsky_isr import model as M
    torch.manual_seed(0)
    cfg = dict(in_visual_dim=16, out_visual_dim=16, time_dim=64, patch_size=(1, 2, 2), model_dim=256, ff_dim=512,
               num_visual_blocks=2, axes_dims=(32, 48, 48), baked_timesteps=[0.1, 0.15, 0.244], baked_latent_size=32,
               baked_visual_modulation=True)
    ref = bt.KandinskyImageSRBakedTransformer3DModel(**cfg).eval()
    with torch.no_grad():
        for n, p in ref.named_parameters():
            p.normal_(0, 0.15 if "self_attention" in n else 0.05)
        for n, b in ref.named_buffers():
            if b is not None and "table" in n:
                b.normal_(0, 0.05)
    m = M.Transformer(in_visual_dim=16, out_visual_dim=16, time_dim=64, patch_size=(1, 2, 2), model_dim=256,
                      ff_dim=512, num_visual_blocks=2, axes_dims=(32, 48, 48), baked_latent_size=32, n_timesteps=3)
    m.update(tree_unflatten([(k, mx.array(v.detach().float().numpy())) for k, v in ref.state_dict().items()]))
    m.set_dtype(mx.float32)
    for b in m.visual_transformer_blocks:
        b.visual_modulation_table = b.visual_modulation_table.astype(mx.bfloat16)
    lat = torch.randn(1, 1, 32, 32, 16)
    ti = torch.tensor([1])
    with torch.no_grad():
        te = ref.time_embed_table.index_select(0, ti)
        ve = ref.visual_embeddings(lat)
        shp = ve.shape[:-1]
        rope = ref.visual_rope_embeddings(shp, (torch.arange(1), torch.arange(16), torch.arange(16)), (1., 1., 1.))
        ve, rope = fractal_flatten(ve, rope, shp)
        for blk in ref.visual_transformer_blocks:
            ve = blk(ve, te, rope, None, ti)
        out_ref = ref.out_layer(fractal_unflatten(ve, shp), None, te)[0, 0].numpy()
    with mx.stream(mx.cpu):
        out = np.array(m(mx.array(lat[:, 0].numpy()), 1))[0]
    assert np.abs(out_ref - out).max() < 1e-4


def test_adapter_estimate_without_folder(tmp_path):
    from shutter.adapters.kandinsky_isr import KandinskyISRAdapter
    from shutter.types import GB, JobRequest
    a = KandinskyISRAdapter("kandinsky-imagesr-2.0", tmp_path / "missing", {})
    req = JobRequest(model="kandinsky-imagesr-2.0", params={"input_size": "1000x1500", "upscale_factor": 2,
                                                             "total_bytes": 64 * GB, "budget_bytes": 40 * GB})
    ests = a.rung_estimates(req)
    assert ests["resident"].peak > ests["stream_tight"].peak
    assert ests["stream_tight"].peak < 6 * GB
    pick = a.choose_rung(req)
    assert pick["rung"] == "resident"
    small = JobRequest(model="kandinsky-imagesr-2.0", params={"input_size": "1000x1500", "total_bytes": 16 * GB,
                                                               "budget_bytes": 9 * GB})
    assert a.choose_rung(small)["rung"] == "stream_tight"


def test_adapter_rejects_bad_params(tmp_path):
    from shutter.adapters.kandinsky_isr import KandinskyISRAdapter
    from shutter.types import JobRequest
    a = KandinskyISRAdapter("k", tmp_path, {})
    with pytest.raises(ValueError):
        a.settings_for(JobRequest(model="k", params={"upscale_factor": 3}))
    with pytest.raises(ValueError):
        a.settings_for(JobRequest(model="k", params={"tile_batch": 99}))
    with pytest.raises(ValueError):
        a.settings_for(JobRequest(model="k", params={"creativity": 4, "one_step_t": 0.15}))
