"""Experimental W8A8 linear for FastH3: int8 weights (per output channel) x int8 activations (per row) on the M5's
int8 tensor units (MetalPerformancePrimitives matmul2d), int32 sums, bf16 out.

On an M5 the int8 product runs ~1.7x MLX's bf16 matmul at FastH3's shapes. It is a quality change (activations are
rounded to 8 bits per row): off unless a request asks for it (`params.w8a8`), to be judged on real clips.
"""

from __future__ import annotations

from functools import lru_cache

_HDR = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
"""

# one threadgroup = 64 rows x 128 output channels, 4 SIMD-groups, K in steps of 64; scales applied in the epilogue
_SRC = """
  using namespace mpp::tensor_ops;
  constexpr int BM = 64, BN = 128, BK = 64;
  const int M = P[0], N = P[1], K = P[2];
  const uint3 tg = threadgroup_position_in_grid;
  const int m0 = int(tg.y) * BM, n0 = int(tg.x) * BN;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> A((device int8_t*)xq, dextents<int32_t, 2>(K, M));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> B((device int8_t*)wq, dextents<int32_t, 2>(K, N));
  constexpr auto d = matmul2d_descriptor(BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroups<4>> op;
  auto a0 = A.slice<BK, BM>(0, m0);
  auto b0 = B.slice<BK, BN>(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();
  for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] = 0;
  for (int k = 0; k < K; k += BK) {
    auto as = A.slice<BK, BM>(k, m0);
    auto bs = B.slice<BK, BN>(k, n0);
    op.run(as, bs, acc);
  }
  for (ushort i = 0; i < acc.get_capacity(); i++) {
    auto ids = acc.get_multidimensional_index(i);
    const int c = n0 + ids[0], r = m0 + ids[1];
    if (r < M && c < N) out[long(r) * N + c] = bfloat(float(acc[i]) * sx[r] * sw[c]);
  }
"""


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx
    return mx.fast.metal_kernel(name="fasth3_w8a8", input_names=["xq", "wq", "sx", "sw", "P"], output_names=["out"],
                                source=_SRC, header=_HDR)


def quantize_weight(w):
    """bf16 / float [N, K] -> (int8 [N, K], float32 [N]) symmetric per output channel."""
    import mlx.core as mx
    w = w.astype(mx.float32)
    s = mx.maximum(mx.max(mx.abs(w), axis=1), 1e-8) / 127.0
    return mx.clip(mx.round(w / s[:, None]), -127, 127).astype(mx.int8), s


_QSRC = """
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const int K = P[0];
  const device T* xr = x + long(row) * K;
  float m = 0.0f;
  for (int i = int(t); i < K; i += 256) m = max(m, fabs(float(xr[i])));
  m = simd_max(m);
  threadgroup float part[8];
  if (lane == 0) part[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) { float v = lane < 8 ? part[lane] : 0.0f; v = simd_max(v); if (lane == 0) part[0] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float s = max(part[0], 1e-8f) / 127.0f;
  const float inv = 1.0f / s;
  device int8_t* qr = xq + long(row) * K;
  for (int i = int(t); i < K; i += 256) qr[i] = int8_t(clamp(rint(float(xr[i]) * inv), -127.0f, 127.0f));
  if (t == 0) sx[row] = s;
"""


@lru_cache(maxsize=1)
def _qkernel():
    import mlx.core as mx
    return mx.fast.metal_kernel(name="fasth3_rowq", input_names=["x", "P"], output_names=["xq", "sx"], source=_QSRC)


def quantize_rows(x):
    """[M, K] -> (int8 [M, K], float32 [M]) symmetric per row (one fused pass)."""
    import mlx.core as mx
    m, k = x.shape
    try:
        q, s = _qkernel()(inputs=[x, mx.array([k], dtype=mx.int32)], template=[("T", x.dtype)], grid=(256, m, 1),
                          threadgroup=(256, 1, 1), output_shapes=[(m, k), (m,)], output_dtypes=[mx.int8, mx.float32])
        return q, s
    except Exception:
        return quantize_rows_ref(x)


def quantize_rows_ref(x):
    """[M, K] -> (int8 [M, K], float32 [M]) symmetric per row (plain MLX ops)."""
    import mlx.core as mx
    xf = x.astype(mx.float32)
    s = mx.maximum(mx.max(mx.abs(xf), axis=1), 1e-8) / 127.0
    return mx.clip(mx.round(xf / s[:, None]), -127, 127).astype(mx.int8), s


def linear(x, wq, sw):
    """x [..., K] bf16, wq int8 [N, K] (K a multiple of 64), sw float32 [N] -> [..., N] bf16."""
    import mlx.core as mx
    shape = x.shape
    k = shape[-1]
    x2 = x.reshape(-1, k)
    m, n = x2.shape[0], wq.shape[0]
    xq, sx = quantize_rows(x2)
    p = mx.array([m, n, k], dtype=mx.int32)
    out = _kernel()(inputs=[xq, wq, sx, sw, p], grid=(128 * ((n + 127) // 128), (m + 63) // 64, 1),
                    threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.bfloat16])[0]
    return out.reshape(*shape[:-1], n)
