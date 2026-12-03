"""Synthetic MAGI-2 layer weights with the real shapes and dtypes (for speed benchmarks only).

Experts are random NVFP4 (made with ``mx.quantize(mode="nvfp4")`` so the block scales look like
real ones) with a different global scale per expert, as in the released checkpoint.
"""

from __future__ import annotations

import mlx.core as mx

BF16, F32 = mx.bfloat16, mx.float32
HID = 3072
H, E, D, DE = 12, 256, 256, 1280


def _bf(shape, std, key):
    return (mx.random.normal(shape, key=key) * std).astype(BF16)


def _experts(out_dim: int, in_dim: int, std: float, key, n: int = H * E):
    ws, ss = [], []
    keys = mx.random.split(key, n // 64)
    for i in range(n // 64):
        w = mx.random.normal((64, out_dim, in_dim), key=keys[i]) * std
        q, s = mx.quantize(w.astype(BF16), mode="nvfp4")
        mx.eval(q, s)
        ws.append(q), ss.append(s)
    q = mx.concatenate(ws, 0)
    s = mx.concatenate(ss, 0)
    g = 2688.0 * mx.random.uniform(0.5, 2.0, (n,), key=keys[0]).astype(F32)
    # quantised values were made for global_scale 2688; divide them back so the effective
    # weight keeps the same std whatever the per-expert scale is (the scales just differ)
    mx.eval(q, s, g)
    return q, s, g


def attn_weights(key, nm: int = 1) -> dict:
    k = mx.random.split(key, 12)
    w = {
        "mhc_norm.weight": _bf((nm * 4 * HID,), 0.1, k[0]),
        "attention.pre_norm.weight": _bf((nm * HID,), 0.1, k[1]),
        "attention.linear_g.weight": _bf((nm * 24, HID), 0.02, k[2]),
        "attention.linear_qkv.weight": _bf((nm * 3 * HID, HID), 0.02, k[3]),
        "attention.q_norm.weight": _bf((nm * 128,), 0.1, k[4]),
        "attention.k_norm.weight": _bf((nm * 128,), 0.1, k[5]),
        "attention.linear_proj.weight": _bf((nm * HID, HID), 0.02, k[6]),
        "attention.sinks": mx.random.normal((24,), key=k[7]).astype(F32),
    }
    for which, kk in (("attn", k[8]), ("mlp", k[9])):
        kk = mx.random.split(kk, 4)
        w[f"mhc_phi_fused_{which}"] = (mx.random.normal((4 * HID, 24), key=kk[0]) * 0.02).astype(F32)
        w[f"mhc_alpha_pre_{which}"] = mx.array(1.0, F32)
        w[f"mhc_alpha_post_{which}"] = mx.array(1.0, F32)
        w[f"mhc_alpha_res_{which}"] = mx.array(1.0, F32)
        w[f"mhc_bias_pre_{which}"] = mx.random.normal((4,), key=kk[1]).astype(F32)
        w[f"mhc_bias_post_{which}"] = mx.random.normal((4,), key=kk[2]).astype(F32)
        w[f"mhc_bias_res_{which}"] = (mx.random.normal((4, 4), key=kk[3]) + 2 * mx.eye(4)).astype(F32)
    return w


def moe_weights(seed: int = 0) -> dict:
    key = mx.random.key(seed)
    k = mx.random.split(key, 16)
    w = attn_weights(k[0])
    w.update({
        "mlp.pre_norm.weight": _bf((3 * HID,), 0.1, k[1]),
        "mlp.split_linear.weight": _bf((HID, HID), 0.02, k[2]),
        "mlp.merge_linear.weight": _bf((HID, HID), 0.02, k[3]),
        "mlp.moe_mlp.gate": (mx.random.normal((H * E, D), key=k[4]) * 0.06).astype(F32),
        "mlp.moe_mlp.router.expert_bias": (mx.random.normal((H * E,), key=k[5]) * 0.05).astype(F32),
        "mlp.shared_expert_fc1.weight": _bf((2 * DE, HID), 0.02, k[6]),
        "mlp.modality_specific_shared_expert_fc1.weight": _bf((3 * 2 * DE, HID), 0.02, k[7]),
        "mlp.shared_expert_fc2.weight": _bf((HID, DE), 0.02, k[8]),
        "mlp.modality_specific_shared_expert_fc2.weight": _bf((3 * HID, DE), 0.02, k[9]),
    })
    for name, (o, i, std, kk) in {"w_gate": (DE, D, 0.06, k[10]), "w_up": (DE, D, 0.06, k[11]),
                                  "w_down": (D, DE, 0.03, k[12])}.items():
        q, s, g = _experts(o, i, std, kk)
        w[f"mlp.moe.{name}.weight"], w[f"mlp.moe.{name}.scales"], w[f"mlp.moe.{name}.global_scale"] = q, s, g
    mx.eval(list(w.values()))
    return w


def stream_input(L: int, seed: int = 1) -> mx.array:
    return (mx.random.normal((L, 4, HID), key=mx.random.key(seed))).astype(BF16)


def dense_weights(seed: int = 0) -> dict:
    """Multimodal dense layer (0, 1, 38, 39): per-modality attention, norms and SwiGLU7 MLP."""
    k = mx.random.split(mx.random.key(seed), 4)
    w = attn_weights(k[0], nm=3)
    w.update({
        "mlp.pre_norm.weight": _bf((3 * HID,), 0.1, k[1]),
        "mlp.up_gate_proj.weight": _bf((3 * 2 * 8192, HID), 0.02, k[2]),
        "mlp.down_proj.weight": _bf((3 * HID, 8192), 0.02, k[3]),
    })
    mx.eval(list(w.values()))
    return w
