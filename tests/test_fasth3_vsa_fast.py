"""The fast routed-attention kernel gives FastVideo's reference VSA output (gather + SDPA)."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

from shutter.families.fasth3 import vsa_fast as F  # noqa: E402
from shutter.families.fasth3.vendor import fastvideo_vsa as V  # noqa: E402


@pytest.fixture(autouse=True)
def _gpu():
    """Other test modules leave MLX on the CPU (mx.set_default_device(mx.cpu)); these kernels and their reference
    are GPU paths."""
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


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
    import contextlib
    try:   # real fp32 for the pooled tile scores: under TF32 a near-tie can pick another key tile in either path
        from shutter.core.tf32 import fp32_exact
    except ImportError:
        fp32_exact = contextlib.nullcontext
    g, q, k, v, gate = _case()
    with fp32_exact():
        ref = _ref(g, q, k, v, gate, sparsity)
        out = np.array(F.h3_vsa_attention_hmajor(q, k, v, gate, g, sparsity=sparsity, impl=impl).astype(mx.float32))
    assert out.shape == ref.shape
    assert np.abs(out - ref).max() <= 8e-3          # one bf16 step; bit-equal to the gather path with NAX
    assert np.abs(out - ref).mean() <= 1e-4


def test_text_cache_roundtrip(tmp_path, monkeypatch):
    from shutter.families.fasth3 import pipeline as P
    calls = []

    class FakeText:
        def __init__(self, *a):
            pass

        def encode(self, prompt, images=None):
            calls.append(prompt)
            return mx.arange(12, dtype=mx.float32).reshape(1, 3, 4).astype(mx.bfloat16) / 7, False, [1, 1, 0]

    monkeypatch.setattr(P, "_TextSide", FakeText)
    pipe = P.FastH3Pipeline.__new__(P.FastH3Pipeline)
    pipe.dir, pipe.check, pipe.report, pipe.timings = tmp_path, (lambda: None), (lambda *a: None), {}
    pipe.text_cache_dir = tmp_path / "cache"
    a = pipe._encode_cached("hello", [])
    b = pipe._encode_cached("hello", [])
    assert calls == ["hello"] and pipe.timings["text_cache"] == "hit"
    assert a[0].dtype == b[0].dtype == mx.bfloat16 and mx.array_equal(a[0], b[0]).item() and b[2] == [1, 1, 0]
    pipe._encode_cached("other", [])
    assert calls == ["hello", "other"]
