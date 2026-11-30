"""Fast routed (block-sparse) attention for FastH3's VSA: one flash-attention kernel that walks each query tile's own
list of key tiles.

The vendored FastVideo SIMD kernel (``vendor/fastvideo_vsa_simd.py``) reads 8 keys at a time with a serial softmax on
8 lanes and round-trips every rescale through threadgroup memory: on an M5 it takes 3x longer for the 23% of keys it
keeps than MLX's dense attention takes for all of them. This kernel is MLX's own tiled attention loop (steel
attention: BQ 32, BK 16, D 128, 4 SIMD-groups, online softmax in registers; MLX is MIT-licensed, its headers ship in the
MLX wheel and are inlined here) with the key-block loop replaced by the tile list: per (head, query tile) the selected
key tiles, each 64 keys read as 4 blocks of 16, keys past the tile's valid length masked.

Inputs and output are the same as ``simd_block_sparse`` (tiled ``[S_pad, H, D]``); padded query rows come out as zeros.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any

import numpy as np

_INC = re.compile(r'^\s*#\s*include\s+"(mlx/[^"]+)"\s*$', re.M)


def _mlx_include_dir() -> str:
    import mlx.core as mx
    return os.path.join(os.path.dirname(os.path.dirname(mx.__file__)), "mlx", "include")


def _inline(path: str, root: str, seen: set) -> str:
    """The header at `root/path` with its quoted MLX includes inlined (each once); system includes kept."""
    if path in seen:
        return ""
    seen.add(path)
    with open(os.path.join(root, path)) as f:
        text = f.read()
    text = text.replace("#pragma once", "")
    return _INC.sub(lambda m: _inline(m.group(1), root, seen), text)


@lru_cache(maxsize=1)
def _header() -> str:
    root = _mlx_include_dir()
    body = _inline("mlx/backend/metal/kernels/steel/attn/attn.h", root, set())
    return body + """
using namespace mlx::steel;
struct VsaMaxOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); } };
struct VsaSumOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x + y; } };
struct VsaMulOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x * y; } };
struct VsaExpSubOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); } };
struct VsaDivOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x / y; } };
"""


# grid x = 2 query blocks of 32 per video query tile, y = head; 128 threads (4 SIMD-groups x 8 query rows each)
_SOURCE = """
    constexpr short BQ = 32, BK = 16, BD = 128, TILE = 64;
    constexpr short pad = 8;
    constexpr short LDQ = BD + pad, LDK = BK + pad, LDV = BD + pad;
    constexpr short KV_MEM = (BK + pad) * BD > BK * LDV ? (BK + pad) * BD : BK * LDV;
    threadgroup T Qs[BQ * LDQ];
    threadgroup T KVs[KV_MEM];

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint3 tg = threadgroup_position_in_grid;
    const short tidx = short(sg * 32 + lane);

    const int Sp = meta_i[0];
    const int k_max = meta_i[1];
    const int n_prefix = meta_i[2];
    const int n_video = meta_i[3];
    const float scale = meta_f[0] * M_LOG2E_F;

    const int qtile = int(tg.x) >> 1;
    const int qhalf = int(tg.x) & 1;
    const int head = int(tg.y);
    const int qt = n_prefix + qtile;
    const long q_off = ((long)head * Sp + (long)qt * TILE + qhalf * BQ) * BD;
    const device T* Qp = q + q_off;
    device T* Op = out + q_off;
    const device T* Kh = k + (long)head * Sp * BD;
    const device T* Vh = v + (long)head * Sp * BD;
    const int nsel = block_num[head * n_video + qtile];
    const device int* sel = block_idx + (long)(head * n_video + qtile) * k_max;

    // Q block (32 x 128) -> threadgroup memory: 512 x 16-byte vectors, 4 per thread
    for (short i = tidx; i < BQ * 16; i += 128) {
        short r = i >> 4, c = (i & 15) * 8;
        *((threadgroup uint4*)(&Qs[r * LDQ + c])) = *((const device uint4*)(&Qp[r * BD + c]));
    }

    using Frag = BaseMMAFrag<float, 8, 8>;
    MMATile<float, 1, 1, Frag> Qtile;
    MMATile<float, 1, 2, Frag> Ktile;
    MMATile<float, 1, 2, Frag> Stile;
    MMATile<float, 1, 1, Frag> Vtile;
    MMATile<float, 1, 16, Frag> Otile;
    Otile.clear();

    const short2 coord = Frag::get_coord(ushort(lane));
    const short sm = coord.y, sn = coord.x;
    const short tm = 8 * short(sg);
    const short Qs_off = (tm + sm) * LDQ + sn;
    const short Ks_off = sm * LDK + sn;
    const short Vs_off = sm * LDV + sn;

    constexpr short kRows = decltype(Stile)::kRowsPerThread;
    float max_score[kRows];
    float sum_score[kRows] = {0};
    for (short i = 0; i < kRows; ++i) max_score[i] = Limits<float>::finite_min;

    for (int s = 0; s < nsel; s++) {
        const int kt = sel[s];
        const int kvalid = vbs[kt];
        for (short sub = 0; sub < TILE / BK; sub++) {
            const short kbase = sub * BK;
            if (kbase >= kvalid) break;                     // the rest of this tile is padding
            const device T* Kp = Kh + ((long)kt * TILE + kbase) * BD;
            const device T* Vp = Vh + ((long)kt * TILE + kbase) * BD;

            // K block (16 keys x 128), stored transposed: Ks[d * LDK + key]
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short i = tidx; i < BK * 16; i += 128) {
                short r = i >> 4, c = (i & 15) * 8;
                vec<T, 8> val = *((const device vec<T, 8>*)(&Kp[r * BD + c]));
                for (short j = 0; j < 8; j++) KVs[(c + j) * LDK + r] = val[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            Stile.clear();
            for (short dd = 0; dd < BD / 8; dd++) {
                simdgroup_barrier(mem_flags::mem_none);
                Qtile.template load<T, 1, 1, LDQ, 1>(&Qs[Qs_off + dd * 8]);
                Ktile.template load<T, 1, 1, LDK, 1>(&KVs[Ks_off + dd * 8 * LDK]);
                simdgroup_barrier(mem_flags::mem_none);
                tile_matmad(Stile, Qtile, Ktile, Stile);
            }
            for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) Stile.elems()[ii] *= scale;
            const short krem = short(min(int(BK), kvalid - kbase));
            if (krem < BK) {
                for (short j = 0; j < 2; j++) {
                    for (short jj = 0; jj < 2; jj++) {
                        if (sn + j * 8 + jj >= krem) Stile.frag_at(0, j)[jj] = Limits<float>::finite_min;
                    }
                }
            }

            // V block (16 keys x 128) row-major
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short i = tidx; i < BK * 16; i += 128) {
                short r = i >> 4, c = (i & 15) * 8;
                *((threadgroup uint4*)(&KVs[r * LDV + c])) = *((const device uint4*)(&Vp[r * BD + c]));
            }

            float new_max[kRows];
            float factor[kRows];
            for (short i = 0; i < kRows; ++i) new_max[i] = max_score[i];
            Stile.template row_reduce<VsaMaxOp>(new_max);
            Stile.template row_bin_op<VsaExpSubOp>(new_max);
            for (short i = 0; i < kRows; ++i) {
                factor[i] = fast::exp2(max_score[i] - new_max[i]);
                max_score[i] = new_max[i];
            }
            float tmp_sum[kRows] = {0};
            Stile.template row_reduce<VsaSumOp>(tmp_sum);
            for (short i = 0; i < kRows; ++i) sum_score[i] = sum_score[i] * factor[i] + tmp_sum[i];
            Otile.template row_bin_op<VsaMulOp>(factor);

            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short id = 0; id < BD / 8; id++) {
                for (short ik = 0; ik < 2; ik++) {
                    simdgroup_barrier(mem_flags::mem_none);
                    Vtile.template load<T, 1, 1, LDV, 1>(&KVs[Vs_off + ik * 8 * LDV + id * 8]);
                    simdgroup_barrier(mem_flags::mem_none);
                    Frag::mma(Otile.frag_at(0, id), Stile.frag_at(0, ik), Vtile.frag_at(0, 0), Otile.frag_at(0, id));
                }
            }
        }
    }

    Otile.template row_bin_op<VsaDivOp>(sum_score);
    Otile.template store<T, 1, 1>(Op + (tm + sm) * BD + sn, BD);
"""


@lru_cache(maxsize=1)
def _nax_header() -> str:
    root = _mlx_include_dir()
    seen: set = set()
    body = _inline("mlx/backend/metal/kernels/steel/attn/nax.h", root, seen)
    body += _inline("mlx/backend/metal/kernels/steel/attn/transforms.h", root, seen)
    body += _inline("mlx/backend/metal/kernels/steel/utils.h", root, seen)
    return body + """
using namespace mlx::steel;
struct VsaMaxOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); } };
struct VsaSumOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x + y; } };
struct VsaMulOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x * y; } };
struct VsaExpSubOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); } };
"""


# NAX (M5 neural accelerators, MLX's attention_nax loop): one threadgroup = one (head, 64-row query tile), 4 SIMD-groups
# x 16 rows, 32 keys per step, fragments loaded straight from device memory
_NAX_SOURCE = """
    constexpr short TILE = 64, BK = 32, BD = 128, kU = 16, TD = BD / kU, TV = BD / kU, TK = BK / kU;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint3 tg = threadgroup_position_in_grid;
    const int Sp = meta_i[0];
    const int k_max = meta_i[1];
    const int n_prefix = meta_i[2];
    const int n_video = meta_i[3];
    const float scale2 = meta_f[0] * 1.44269504089f;
    const int qtile = int(tg.x);
    const int head = int(tg.y);
    const int qt = n_prefix + qtile;
    const short tm = kU * short(sg);
    const long q_off = ((long)head * Sp + (long)qt * TILE + tm) * BD;
    const device T* Qp = q + q_off;
    device T* Op = out + q_off;
    const device T* Kh = k + (long)head * Sp * BD;
    const device T* Vh = v + (long)head * Sp * BD;
    const int nsel = block_num[head * n_video + qtile];
    const device int* sel = block_idx + (long)(head * n_video + qtile) * k_max;

    using otile_t = NAXTile<float, 1, TV>;
    otile_t Otile;
    Otile.clear();
    const short2 coord = otile_t::NAXFrag_t::get_coord();
    const short sn = coord.x;
    constexpr short kRowsPT = otile_t::kRowsPerThread;
    metal::vec<float, kRowsPT> max_score;
    metal::vec<float, kRowsPT> sum_score{0};
    for (short i = 0; i < kRowsPT; ++i) max_score[i] = Limits<float>::finite_min;

    for (int s = 0; s < nsel; s++) {
        const int kt = sel[s];
        const int kvalid = vbs[kt];
        for (short sub = 0; sub < TILE / BK; sub++) {
            const short kbase = sub * BK;
            if (kbase >= kvalid) break;
            const device T* Kp = Kh + ((long)kt * TILE + kbase) * BD;
            const device T* Vp = Vh + ((long)kt * TILE + kbase) * BD;
            using stile_t = NAXTile<float, 1, TK>;
            stile_t Stile;
            Stile.clear();
            for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
                for (short id = 0; id < TD; id++) {
                    NAXTile<T, 1, 1> Qtile;
                    NAXTile<T, 2, 1> Ktile;
                    Qtile.load(Qp + id * kU, BD);
                    Ktile.load(Kp + ik * kU * BD + id * kU, BD);
                    stile_t::NAXFrag_t::mma(Stile.frag_at(0, ik), Stile.frag_at(0, ik + 1), Qtile.frag_at(0, 0),
                                            metal::false_type{}, Ktile.frag_at(0, 0), Ktile.frag_at(1, 0),
                                            metal::true_type{});
                }
            }
            for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) Stile.elems()[ii] *= scale2;
            const short krem = short(min(int(BK), kvalid - kbase));
            if (krem < BK) {
                for (short ik = 0; ik < TK; ik++) {
                    const short col_pos = ik * kU + sn;
                    thread auto& fg = Stile.frag_at(0, ik);
                    for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
                        for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
                            const auto loc = ii * stile_t::kFragThrCols + jj;
                            fg[loc] = ((col_pos + jj) < krem) ? fg[loc] : Limits<float>::finite_min;
                        }
                    }
                }
            }
            metal::vec<float, kRowsPT> new_max;
            metal::vec<float, kRowsPT> factor;
            for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
            Stile.template row_reduce<VsaMaxOp>(new_max);
            Stile.template row_bin_op<VsaExpSubOp>(new_max);
            for (short i = 0; i < kRowsPT; ++i) {
                factor[i] = fast::exp2(max_score[i] - new_max[i]);
                max_score[i] = new_max[i];
                sum_score[i] = sum_score[i] * factor[i];
            }
            Stile.template row_reduce<VsaSumOp>(sum_score);
            Otile.template row_bin_op<VsaMulOp>(factor);
            simdgroup_barrier(mem_flags::mem_none);
            for (short id = 0; id < TV; id += 2) {
                for (short ik = 0; ik < TK; ik++) {
                    NAXTile<T, 1, 2> Vtile;
                    Vtile.load(Vp + ik * kU * BD + id * kU, BD);
                    otile_t::NAXFrag_t::mma(Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Stile.frag_at(0, ik),
                                            metal::false_type{}, Vtile.frag_at(0, 0), Vtile.frag_at(0, 1),
                                            metal::false_type{});
                }
            }
        }
    }
    metal::vec<float, kRowsPT> rcp;
    for (short i = 0; i < kRowsPT; ++i) rcp[i] = 1.f / sum_score[i];
    Otile.template row_bin_op<VsaMulOp>(rcp);
    Otile.store(Op, BD);
"""


@lru_cache(maxsize=1)
def _nax_kernel():
    """The NAX kernel, or None when this Mac / MLX build cannot run it (compiled and checked once)."""
    import mlx.core as mx
    try:
        kern = mx.fast.metal_kernel(name="fasth3_vsa_flash_nax", input_names=["q", "k", "v", "block_idx", "block_num",
                                                                             "vbs", "meta_i", "meta_f"],
                                    output_names=["out"], source=_NAX_SOURCE, header=_nax_header())
        return kern
    except Exception:
        return None


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx
    return mx.fast.metal_kernel(name="fasth3_vsa_flash", input_names=["q", "k", "v", "block_idx", "block_num", "vbs",
                                                                      "meta_i", "meta_f"],
                                output_names=["out"], source=_SOURCE, header=_header())


_NAX_STATE = {"ok": None}


def flash_block_sparse(q_tiled, k_tiled, v_tiled, block_idx, block_num, geometry, scale: float, impl: str = "auto"):
    """Drop-in for ``fastvideo_vsa_simd.simd_block_sparse``: tiled [S_pad, H, D] in, [S_pad, H, D] out (prefix
    query tiles and padded rows zero; the caller replaces the prefix rows)."""
    import mlx.core as mx
    if geometry.tile_elems != 64 or q_tiled.shape[2] != 128:
        raise ValueError("flash VSA needs tile 64 and head dim 128")
    heads = q_tiled.shape[1]
    q = mx.contiguous(q_tiled.transpose(1, 0, 2))
    k = mx.contiguous(k_tiled.transpose(1, 0, 2))
    v = mx.contiguous(v_tiled.transpose(1, 0, 2))
    meta_i = mx.array([geometry.padded_length, int(block_idx.shape[-1]), geometry.num_prefix_tiles,
                       geometry.num_video_tiles], dtype=mx.int32)
    meta_f = mx.array([scale], dtype=mx.float32)
    ins = [q, k, v, mx.contiguous(block_idx.astype(mx.int32)), mx.contiguous(block_num.astype(mx.int32)),
           mx.array(geometry.variable_block_sizes.astype(np.int32)), meta_i, meta_f]
    if impl in ("auto", "nax") and _NAX_STATE["ok"] is not False and _nax_kernel() is not None:
        try:
            out = _nax_kernel()(inputs=ins, template=[("T", q.dtype)], grid=(128 * geometry.num_video_tiles, heads, 1),
                                threadgroup=(128, 1, 1), output_shapes=[q.shape], output_dtypes=[q.dtype],
                                init_value=0)[0]
            if _NAX_STATE["ok"] is None:
                mx.eval(out)
                _NAX_STATE["ok"] = True
            return out.transpose(1, 0, 2)
        except Exception:
            _NAX_STATE["ok"] = False
            if impl == "nax":
                raise
    out = _kernel()(inputs=[q, k, v, mx.contiguous(block_idx.astype(mx.int32)),
                            mx.contiguous(block_num.astype(mx.int32)),
                            mx.array(geometry.variable_block_sizes.astype(np.int32)), meta_i, meta_f],
                    template=[("T", q.dtype)], grid=(128 * 2 * geometry.num_video_tiles, heads, 1),
                    threadgroup=(128, 1, 1), output_shapes=[q.shape], output_dtypes=[q.dtype], init_value=0)[0]
    return out.transpose(1, 0, 2)


def h3_vsa_attention_flash(query, key, value, geometry, *, sparsity: float, gate_compress=None, impl: str = "auto"):
    """FastVideo's ``h3_vsa_attention`` (exempt prefix, routed video tiles, gate-compress branch) with the block-sparse
    part on :func:`flash_block_sparse`. Same tile choice, same prefix rows (fused SDPA) and same compressed branch as the
    vendored function; the sparse part matches its reference gather + SDPA path bit for bit on M5 (NAX)."""
    import mlx.core as mx
    from shutter.families.fasth3.vendor import fastvideo_vsa as V

    _, heads, dim = query.shape
    scale = dim ** -0.5
    q_tiled = V._tile_hidden(query, geometry)
    k_tiled = V._tile_hidden(key, geometry)
    v_tiled = V._tile_hidden(value, geometry)
    q_pooled = V._pool_tiles(q_tiled, geometry.variable_block_sizes, geometry.tile_elems)
    k_pooled = V._pool_tiles(k_tiled, geometry.variable_block_sizes, geometry.tile_elems)
    scores = (q_pooled @ k_pooled.transpose(0, 2, 1)) / (dim ** 0.5)
    block_idx, block_num = V._block_indices_from_scores(scores, geometry.num_prefix_tiles, geometry.num_video_tiles,
                                                        sparsity, True)
    prefix_out = (V._dense_sdpa(query[:geometry.prefix_length], key, value, scale)
                  if geometry.prefix_length else query[:0])
    n_prefix_pad = geometry.num_prefix_tiles * geometry.tile_elems
    video_tiled = flash_block_sparse(q_tiled, k_tiled, v_tiled, block_idx, block_num, geometry, scale,
                                     impl=impl)[n_prefix_pad:].astype(query.dtype)
    prefix_tiled = mx.concatenate([prefix_out, mx.zeros((1, heads, dim), dtype=query.dtype)])[geometry.prefix_gather_index]
    out_tiled = mx.concatenate([prefix_tiled, video_tiled], axis=0)
    if gate_compress is not None:
        gate_tiled = V._tile_hidden(gate_compress, geometry)
        out_tiled = out_tiled + V._gate_compress_output(scores, v_tiled, gate_tiled, geometry).astype(out_tiled.dtype)
    return V._untile_hidden(out_tiled, geometry)


def _launch(qh, kh, vh, block_idx, block_num, geometry, scale: float, impl: str = "auto"):
    """flash_block_sparse on head-major [H, S_pad, D] tiles (no transposes); returns [H, S_pad, D]."""
    import mlx.core as mx
    heads = qh.shape[0]
    meta_i = mx.array([geometry.padded_length, int(block_idx.shape[-1]), geometry.num_prefix_tiles,
                       geometry.num_video_tiles], dtype=mx.int32)
    meta_f = mx.array([scale], dtype=mx.float32)
    ins = [qh, kh, vh, block_idx.astype(mx.int32), block_num.astype(mx.int32),
           _vbs(geometry), meta_i, meta_f]
    if impl in ("auto", "nax") and _NAX_STATE["ok"] is not False and _nax_kernel() is not None:
        try:
            out = _nax_kernel()(inputs=ins, template=[("T", qh.dtype)], grid=(128 * geometry.num_video_tiles, heads, 1),
                                threadgroup=(128, 1, 1), output_shapes=[qh.shape], output_dtypes=[qh.dtype],
                                init_value=0)[0]
            if _NAX_STATE["ok"] is None:
                mx.eval(out)
                _NAX_STATE["ok"] = True
            return out
        except Exception:
            _NAX_STATE["ok"] = False
            if impl == "nax":
                raise
    return _kernel()(inputs=ins, template=[("T", qh.dtype)], grid=(128 * 2 * geometry.num_video_tiles, heads, 1),
                     threadgroup=(128, 1, 1), output_shapes=[qh.shape], output_dtypes=[qh.dtype], init_value=0)[0]


_VBS: dict = {}


def _vbs(geometry):
    import mlx.core as mx
    key = id(geometry)
    if key not in _VBS:
        _VBS.clear()
        _VBS[key] = (geometry, mx.array(geometry.variable_block_sizes.astype(np.int32)),
                     mx.array(geometry.variable_block_sizes.astype(np.float32)))
    return _VBS[key][1]


def h3_vsa_attention_hmajor(q, k, v, gate, geometry, *, sparsity: float, impl: str = "auto"):
    """Routed attention on the layout the block already has: q, k, v ``[1, H, S, D]`` (after the QK norms and rope),
    ``gate`` the gate-compress projection ``[S, H, D]``. Returns ``[1, S, H * D]``.

    Same maths as :func:`h3_vsa_attention_flash`, without the row-major round trips: one head-major gather per tensor
    into tiles, pooling and the compressed branch on head-major tiles, prefix queries through fused SDPA on the
    original layout. Tile pooling sums in another memory order than FastVideo's, so scores can differ in the last float
    bit (the selected tiles almost never change)."""
    import mlx.core as mx
    from shutter.families.fasth3.vendor import fastvideo_vsa as V

    _, heads, rows, dim = q.shape
    scale = dim ** -0.5
    g = geometry
    gi = g.tile_gather_index                      # rows of the zero-padded sequence; index `rows` = the zero row
    zero = mx.zeros((heads, 1, dim), dtype=q.dtype)

    def tiles(x):                                 # [H, S, D] -> [H, S_pad, D]
        return mx.concatenate([x, zero], axis=1)[:, gi]

    qh, kh, vh = tiles(q[0]), tiles(k[0]), tiles(v[0])
    nt, te = g.num_tiles, g.tile_elems
    _vbs(g)
    sizes = _VBS[id(g)][2][None, :, None]

    def pool(x):                                  # [H, S_pad, D] -> [H, n_tiles, D] fp32 means
        return x.astype(mx.float32).reshape(heads, nt, te, dim).sum(axis=2) / sizes

    qp, kp, vp = pool(qh), pool(kh), pool(vh)
    scores = (qp @ kp.transpose(0, 2, 1)) / (dim ** 0.5)
    block_idx, block_num = V._block_indices_from_scores(scores, g.num_prefix_tiles, g.num_video_tiles, sparsity, True)
    out = _launch(qh, kh, vh, block_idx, block_num, g, scale, impl=impl)          # [H, S_pad, D], prefix tiles zero
    if g.prefix_length:
        pre = mx.fast.scaled_dot_product_attention(q[:, :, :g.prefix_length], k, v, scale=scale)[0]   # [H, P, D]
        pre_t = mx.concatenate([pre, zero], axis=1)[:, g.prefix_gather_index]
        out = mx.concatenate([pre_t, out[:, g.num_prefix_tiles * te:]], axis=1)
    if gate is not None:
        comp = (mx.softmax(scores, axis=-1) @ vp)                                 # [H, n_tiles, D]
        gt = mx.concatenate([gate.transpose(1, 0, 2), zero.astype(gate.dtype)], axis=1)[:, gi]
        out = out + (comp[:, :, None, :] * gt.reshape(heads, nt, te, dim)).reshape(heads, nt * te, dim).astype(out.dtype)
    out = out[:, g.untile_index]                                                   # [H, S, D]
    return out.transpose(1, 0, 2).reshape(1, rows, heads * dim)


# ------------------------------------------------------------------------------------------------ TensorFold port
# The routed-attention kernel of TensorFold's MiniMax H3 / FastH3 Metal engine (Apache-2.0, TensorFold commit 9af0a64,
# zig/kernels/metal/h3/h3_attention.metal), as an MLX custom kernel. Changes: the head count and slot count are runtime
# values (TensorFold compiles them in), names of the buffers follow mx.fast.metal_kernel. One threadgroup of 256 threads
# = one (head, 64-row query tile); both products on the tensor units through MetalPerformancePrimitives' matmul2d over
# 8 SIMD-groups, 64 keys per step, fp32 sums, online softmax; rows are written straight to their packed position.

_TF_HEADER = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define H3_UNROLL _Pragma("clang loop unroll(full)")
"""

_TF_SOURCE = """
  using namespace mpp::tensor_ops;
  constexpr int D = 128, TQ = 64, KEYS = 64;
  constexpr int TPR = 256 / TQ;
  constexpr int C1 = TQ * KEYS / 256, C2 = TQ * D / 256;
  const uint tid = thread_index_in_threadgroup;
  const uint3 tg = threadgroup_position_in_grid;
  const int NQ = P[0], KSEL = P[1], H = P[4], TS = P[5];
  const int head = int(tg.y), r0 = (P[2] + int(tg.x)) * TQ;
  const long hb = long(head) * TS;
  const device int32_t* list = IDX + (long(head) * NQ + tg.x) * KSEL;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> q((device bfloat*)Q + hb * D, dextents<int32_t, 2>(D, TS));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> k((device bfloat*)K + hb * D, dextents<int32_t, 2>(D, TS));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> v((device bfloat*)V + hb * D, dextents<int32_t, 2>(D, TS));
  threadgroup float st[TQ * KEYS];
  threadgroup bfloat pt[TQ * KEYS];
  threadgroup float tops[256];
  threadgroup float fac[TQ];
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> p((threadgroup bfloat*)pt, dextents<int32_t, 2>(KEYS, TQ));
  constexpr auto d1 = matmul2d_descriptor(TQ, KEYS, D, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d2 = matmul2d_descriptor(TQ, D, KEYS, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<8>> op1;
  matmul2d<d2, execution_simdgroups<8>> op2;
  auto a = q.slice<D, TQ>(0, r0);
  auto b0 = k.slice<D, KEYS>(0, 0);
  auto v0 = v.slice<D, KEYS>(0, 0);
  auto acc = op1.template get_destination_cooperative_tensor<decltype(a), decltype(b0), float>();
  auto out = op2.template get_destination_cooperative_tensor<decltype(p), decltype(v0), float>();
  short srow[C1], scol[C1], orow[C2], ocol[C2];
  H3_UNROLL
  for (ushort i = 0; i < C1; i++) {
    auto ids = acc.get_multidimensional_index(i);
    scol[i] = ids[0];
    srow[i] = ids[1];
  }
  H3_UNROLL
  for (ushort i = 0; i < C2; i++) {
    auto ids = out.get_multidimensional_index(i);
    ocol[i] = ids[0];
    orow[i] = ids[1];
    out[i] = 0.0f;
  }
  const float scale = SC[0];
  const int row = int(tid) / TPR, first = (int(tid) % TPR) * C1;
  const int mine = row * KEYS + first;
  float top = -INFINITY, total = 0.0f;
  float s[C1];
  for (int sel = 0; sel < KSEL; sel++) {
    const int tile = list[sel];
    const int k0 = tile * KEYS, size = SIZES[tile];
    H3_UNROLL
    for (ushort i = 0; i < C1; i++) acc[i] = 0.0f;
    auto b = k.slice<D, KEYS>(0, k0);
    op1.run(a, b, acc);
    H3_UNROLL
    for (ushort i = 0; i < C1; i++) st[srow[i] * KEYS + scol[i]] = scol[i] < size ? acc[i] * scale : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local = -INFINITY;
    H3_UNROLL
    for (ushort j = 0; j < C1; j++) {
      s[j] = st[mine + j];
      local = max(local, s[j]);
    }
    tops[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float next = top;
    H3_UNROLL
    for (ushort j = 0; j < TPR; j++) next = max(next, tops[row * TPR + j]);
    const float shrink = next == -INFINITY ? 1.0f : exp(top - next);
    if (tid % TPR == 0) fac[row] = shrink;
    total *= shrink;
    top = next;
    H3_UNROLL
    for (ushort j = 0; j < C1; j++) {
      const float weight = next == -INFINITY ? 0.0f : exp(s[j] - next);
      total += weight;
      pt[mine + j] = bfloat(weight);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    H3_UNROLL
    for (ushort i = 0; i < C2; i++) out[i] *= fac[orow[i]];
    auto vb = v.slice<D, KEYS>(0, k0);
    op2.run(p, vb, out);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  tops[tid] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid % TPR == 0) {
    float sum = 0.0f;
    H3_UNROLL
    for (ushort j = 0; j < TPR; j++) sum += tops[tid + j];
    fac[row] = 1.0f / sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  H3_UNROLL
  for (ushort i = 0; i < C2; i++) {
    const int to = ROWOF[r0 + orow[i]];
    if (to >= 0) Y[(long(to) * H + head) * D + ocol[i]] = bfloat(out[i] * fac[orow[i]]);
  }
"""


@lru_cache(maxsize=1)
def _tf_kernel():
    import mlx.core as mx
    try:
        return mx.fast.metal_kernel(name="fasth3_vsa_tf", input_names=["Q", "K", "V", "IDX", "SIZES", "ROWOF", "P", "SC"],
                                    output_names=["Y"], source=_TF_SOURCE, header=_TF_HEADER)
    except Exception:
        return None


_ROWOF: dict = {}


def _rowof(g):
    """Tiled slot -> packed row (-1 for padding), cached per geometry."""
    import mlx.core as mx
    if _ROWOF.get("g") is not g:
        r = np.full(g.padded_length, -1, dtype=np.int32)
        r[np.asarray(g.untile_combined_index)] = np.arange(g.total_seq_length, dtype=np.int32)
        _ROWOF.clear()
        _ROWOF.update(g=g, rowof=mx.array(r),
                      tile_of_row=mx.array((np.asarray(g.untile_combined_index) // g.tile_elems).astype(np.int32)))
    return _ROWOF


def h3_vsa_attention_tf(q, k, v, gate, geometry, *, sparsity: float):
    """Routed attention with TensorFold's kernel: q, k, v ``[1, H, S, D]`` (after QK norms and rope), gate
    ``[S, H, D]``; returns ``[1, S, H * D]``. Same tile choice as FastVideo (pooled scores, exempt prefix, top-k);
    prefix queries through fused SDPA; the compressed branch added per row."""
    import mlx.core as mx
    from shutter.families.fasth3.vendor import fastvideo_vsa as V

    _, heads, rows, dim = q.shape
    g = geometry
    cache = _rowof(g)
    gi = g.tile_gather_index
    zero = mx.zeros((heads, 1, dim), dtype=q.dtype)

    def tiles(x):
        return mx.concatenate([x, zero], axis=1)[:, gi]

    qh, kh, vh = tiles(q[0]), tiles(k[0]), tiles(v[0])
    nt, te = g.num_tiles, g.tile_elems
    _vbs(g)
    sizes_f = _VBS[id(g)][2][None, :, None]

    def pool(x):
        return x.astype(mx.float32).reshape(heads, nt, te, dim).sum(axis=2) / sizes_f

    qp, kp, vp = pool(qh), pool(kh), pool(vh)
    scores = (qp @ kp.transpose(0, 2, 1)) / (dim ** 0.5)
    block_idx, _ = V._block_indices_from_scores(scores, g.num_prefix_tiles, g.num_video_tiles, sparsity, True)
    nq, ksel = g.num_video_tiles, int(block_idx.shape[-1])
    P = mx.array([nq, ksel, g.num_prefix_tiles, 1, heads, g.padded_length], dtype=mx.int32)
    y = _tf_kernel()(inputs=[qh, kh, vh, block_idx.astype(mx.int32), _vbs(g), cache["rowof"], P,
                             mx.array([dim ** -0.5], dtype=mx.float32)],
                     grid=(256 * nq, heads, 1), threadgroup=(256, 1, 1), output_shapes=[(rows, heads, dim)],
                     output_dtypes=[q.dtype], init_value=0)[0]                       # video rows; prefix rows zero
    if g.prefix_length:
        # the prefix segments (text, keyframes, audio) are the first prefix_length packed rows
        pre = mx.fast.scaled_dot_product_attention(q[:, :, :g.prefix_length], k, v, scale=dim ** -0.5)[0]
        y = mx.concatenate([pre.transpose(1, 0, 2), y[g.prefix_length:]], axis=0)
    if gate is not None:
        comp = (mx.softmax(scores, axis=-1) @ vp).transpose(1, 0, 2)                 # [n_tiles, H, D]
        y = y + (comp[cache["tile_of_row"]] * gate).astype(y.dtype)
    return y.reshape(1, rows, heads * dim)
