"""The fast routed-attention kernel gives FastVideo's reference VSA output (gather + SDPA)."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

from shutter.families.fasth3 import vsa_fast as F  # noqa: E402
from shutter.families.fasth3.vendor import fastvideo_vsa as V  # noqa: E402


def _case(seed=0, heads=4, segs=(40, 30), shape=(5, 7, 9)):
    g = V.build_h3_tile_geometry(segs, shape, 64)
    rows = g.total_seq_length
    mx.random.seed(seed)
    q, k, v = [mx.random.normal((1, heads, rows, 128)).astype(mx.bfloat16) for _ in range(3)]
    gate = mx.random.normal((rows, heads, 128)).astype(mx.bfloat16)
    return g, q, k, v, gate


def _ref(g, q, k, v, gate, sparsity):
    t = lambda x: x[0].transpose(1, 0, 2)  # noqa: E731
    out = V.h3_vsa_attention(t(q), t(k), t(v), g, sparsity=sparsity, exempt=True, gate_compress=gate, impl="reference")
    return np.array(out.reshape(1, q.shape[2], -1).astype(mx.float32))


@pytest.mark.parametrize("impl", ["auto", "classic"])
@pytest.mark.parametrize("sparsity", [0.5, 0.8])
def test_hmajor_matches_reference(impl, sparsity):
    g, q, k, v, gate = _case()
    ref = _ref(g, q, k, v, gate, sparsity)
    out = np.array(F.h3_vsa_attention_hmajor(q, k, v, gate, g, sparsity=sparsity, impl=impl).astype(mx.float32))
    assert out.shape == ref.shape
    assert np.abs(out - ref).max() <= 8e-3          # one bf16 step; bit-equal to the gather path with NAX
    assert np.abs(out - ref).mean() <= 1e-4
