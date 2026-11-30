"""Block-sparse flash attention for Kandinsky VSR's NABLA mask (exact NABLA, fast on Apple GPUs).

NABLA picks, per (head, 64-token query block), a set of 64-token key blocks (top-cdf mass + the sliding-tile window).
This kernel walks exactly that list for each query block with MLX's own tiled attention loop (online softmax, float32
accumulators): on M5-class GPUs the NAX loop (MLX `steel_attention_nax`, neural accelerators), elsewhere the steel
loop (simdgroup matrices). The loops come from Shuttrr's FastH3 VSA kernels (shutter/families/fasth3/vsa_fast.py),
generalised to head dim 64, no prefix and full tiles. MLX is MIT-licensed; its attention headers ship in the MLX wheel
and are inlined here.

Result = softmax over the selected keys only, i.e. the NABLA-masked attention the released CUDA kernel computes. Not
bit-identical to a masked SDPA call (key blocks are summed in list order with an online softmax), bf16-level close.

Layout: q, k, v [H, S, D] head-major in NABLA's fractal token order (S = 64 * NB), D = 64 (or any multiple of 16).
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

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
def _steel_header() -> str:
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




def _src(text: str, head_dim: int) -> str:
    return text.replace("HEAD_DIM", str(int(head_dim)))


_STEEL_SOURCE = """
    constexpr short BQ = 32, BK = 16, BD = HEAD_DIM, TILE = 64;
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
        const int n_video = meta_i[2];
    const float scale = meta_f[0] * M_LOG2E_F;

    const int qtile = int(tg.x) >> 1;
    const int qhalf = int(tg.x) & 1;
    const int head = int(tg.y);
    const int qt = qtile;
    const long q_off = ((long)head * Sp + (long)qt * TILE + qhalf * BQ) * BD;
    const device T* Qp = q + q_off;
    device T* Op = out + q_off;
    const device T* Kh = k + (long)head * Sp * BD;
    const device T* Vh = v + (long)head * Sp * BD;
    const int nsel = block_num[head * n_video + qtile];
    const device int* sel = block_idx + (long)(head * n_video + qtile) * k_max;

    // Q block (32 x 128) -> threadgroup memory: 512 x 16-byte vectors, 4 per thread
    for (short i = tidx; i < BQ * (BD / 8); i += 128) {
        short r = i / (BD / 8), c = (i % (BD / 8)) * 8;
        *((threadgroup uint4*)(&Qs[r * LDQ + c])) = *((const device uint4*)(&Qp[r * BD + c]));
    }

    using Frag = BaseMMAFrag<float, 8, 8>;
    MMATile<float, 1, 1, Frag> Qtile;
    MMATile<float, 1, 2, Frag> Ktile;
    MMATile<float, 1, 2, Frag> Stile;
    MMATile<float, 1, 1, Frag> Vtile;
    MMATile<float, 1, BD / 8, Frag> Otile;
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
        const int kvalid = TILE;
        for (short sub = 0; sub < TILE / BK; sub++) {
            const short kbase = sub * BK;
            if (kbase >= kvalid) break;                     // the rest of this tile is padding
            const device T* Kp = Kh + ((long)kt * TILE + kbase) * BD;
            const device T* Vp = Vh + ((long)kt * TILE + kbase) * BD;

            // K block (16 keys x 128), stored transposed: Ks[d * LDK + key]
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short i = tidx; i < BK * (BD / 8); i += 128) {
                short r = i / (BD / 8), c = (i % (BD / 8)) * 8;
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
            for (short i = tidx; i < BK * (BD / 8); i += 128) {
                short r = i / (BD / 8), c = (i % (BD / 8)) * 8;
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

_NAX_SOURCE = """
    constexpr short TILE = 64, BK = 32, BD = HEAD_DIM, kU = 16, TD = BD / kU, TV = BD / kU, TK = BK / kU;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint3 tg = threadgroup_position_in_grid;
    const int Sp = meta_i[0];
    const int k_max = meta_i[1];
        const int n_video = meta_i[2];
    const float scale2 = meta_f[0] * 1.44269504089f;
    const int qtile = int(tg.x);
    const int head = int(tg.y);
    const int qt = qtile;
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
        const int kvalid = TILE;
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

_NAMES = ["q", "k", "v", "block_idx", "block_num", "meta_i", "meta_f"]


@lru_cache(maxsize=4)
def _kernel(kind: str, head_dim: int):
    import mlx.core as mx
    if kind == "nax":
        return mx.fast.metal_kernel(name=f"kvsr_nabla_nax_d{head_dim}", input_names=_NAMES, output_names=["out"],
                                    source=_src(_NAX_SOURCE, head_dim), header=_nax_header())
    return mx.fast.metal_kernel(name=f"kvsr_nabla_steel_d{head_dim}", input_names=_NAMES, output_names=["out"],
                                source=_src(_STEEL_SOURCE, head_dim), header=_steel_header())


_STATE = {"nax": None}


def block_lists(block_mask):
    """bool (B, H, NB, NB) -> (block_idx int32 (B*H*NB, k_max) selected key blocks ascending, block_num int32
    (B*H*NB,), k_max). Padding entries are never read (the kernel stops at block_num)."""
    import mlx.core as mx
    B, H, nb, _ = block_mask.shape
    cnt = block_mask.sum(axis=-1).astype(mx.int32)
    k_max = int(cnt.max().item())
    order = mx.argsort(mx.logical_not(block_mask).astype(mx.int32), axis=-1)[..., :k_max].astype(mx.int32)
    return mx.contiguous(order.reshape(B * H * nb, k_max)), mx.contiguous(cnt.reshape(-1)), k_max


def nabla_flash(q, k, v, block_mask, scale: float, impl: str = "auto"):
    """q, k, v (B, H, S, D) bf16 in fractal order, block_mask (B, H, NB, NB) bool -> (B, H, S, D)."""
    import mlx.core as mx
    B, H, S, D = q.shape
    nb = S // 64
    if S % 64 or D % 16:
        raise ValueError(f"nabla_flash needs S = 64k and D = 16k, got S={S}, D={D}")
    idx, num, k_max = block_lists(block_mask)
    qh, kh, vh = (mx.contiguous(t.reshape(B * H, S, D)) for t in (q, k, v))
    meta_i = mx.array([S, k_max, nb], dtype=mx.int32)
    meta_f = mx.array([scale], dtype=mx.float32)
    ins = [qh, kh, vh, idx, num, meta_i, meta_f]
    if impl in ("auto", "nax") and _STATE["nax"] is not False:
        try:
            out = _kernel("nax", D)(inputs=ins, template=[("T", q.dtype)], grid=(128 * nb, B * H, 1),
                                    threadgroup=(128, 1, 1), output_shapes=[qh.shape], output_dtypes=[q.dtype])[0]
            if _STATE["nax"] is None:
                mx.eval(out)
                _STATE["nax"] = True
            return out.reshape(B, H, S, D)
        except Exception:
            _STATE["nax"] = False
            if impl == "nax":
                raise
    out = _kernel("steel", D)(inputs=ins, template=[("T", q.dtype)], grid=(128 * 2 * nb, B * H, 1),
                              threadgroup=(128, 1, 1), output_shapes=[qh.shape], output_dtypes=[q.dtype])[0]
    return out.reshape(B, H, S, D)
