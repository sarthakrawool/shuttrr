"""LoRA loader and in-place dense weight merger for MAGI-2 MLX (e.g. DMD2 6-step distillation LoRAs)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import mlx.core as mx
import numpy as np


def _pt_to_mx(t) -> mx.array:
    import torch

    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.uint16).numpy()).view(mx.bfloat16)
    return mx.array(t.numpy())


def merge_lora_into_dense_weights(
    dense_weights: list[tuple[str, mx.array]],
    lora_path: str | Path,
    strength: float = 1.0,
) -> tuple[list[tuple[str, mx.array]], int]:
    """Merge a safetensors LoRA (``*.lora_A`` / ``*.lora_B``) into dense BF16 weights before quantization.

    Returns ``(updated_dense_weights, merged_tensor_count)``.
    """
    from safetensors import safe_open

    path = Path(lora_path)
    if not path.is_file():
        raise FileNotFoundError(f"LoRA file not found: {path}")

    pairs: Dict[str, Dict[str, mx.array]] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        default_rank = float(meta.get("lora_rank", 0) or 0)
        default_alpha = float(meta.get("lora_alpha", 0) or 0)
        for key in f.keys():
            if key.endswith(".lora_A") or key.endswith(".lora_A.weight"):
                base = key.rsplit(".lora_A", 1)[0] + ".weight"
                pairs.setdefault(base, {})["A"] = _pt_to_mx(f.get_tensor(key))
            elif key.endswith(".lora_B") or key.endswith(".lora_B.weight"):
                base = key.rsplit(".lora_B", 1)[0] + ".weight"
                pairs.setdefault(base, {})["B"] = _pt_to_mx(f.get_tensor(key))
            elif key.endswith(".alpha"):
                base = key.rsplit(".alpha", 1)[0] + ".weight"
                pairs.setdefault(base, {})["alpha"] = _pt_to_mx(f.get_tensor(key))

    weight_map: Dict[str, int] = {k: i for i, (k, _) in enumerate(dense_weights)}
    merged = 0
    for target_key, parts in pairs.items():
        if "A" not in parts or "B" not in parts:
            continue
        idx = weight_map.get(target_key)
        if idx is None:
            continue
        A_raw, B_raw = parts["A"], parts["B"]
        # MoELayer's modality_* GroupedLinears hold one matrix per modality: A [M, r, in], B [M, out, r].
        # Shuttrr patch: merge these per modality (the published lora.py only handled 2-D A/B).
        grouped = A_raw.ndim == 3 or B_raw.ndim == 3
        if grouped:
            if A_raw.ndim != 3 or B_raw.ndim != 3 or B_raw.shape[0] != A_raw.shape[0] or B_raw.shape[2] != A_raw.shape[1]:
                raise ValueError(
                    f"LoRA shape mismatch for {target_key}: A {A_raw.shape} vs B {B_raw.shape} "
                    "(grouped LoRA needs A [M, r, in] and B [M, out, r])"
                )
            rank = float(A_raw.shape[1]) if A_raw.shape[1] > 0 else default_rank
        else:
            rank = float(A_raw.shape[0]) if A_raw.shape[0] > 0 else default_rank
        if "alpha" in parts:
            alpha = float(np.asarray(parts["alpha"]).reshape(-1)[0])
        elif default_alpha > 0:
            alpha = default_alpha
        else:
            alpha = rank
        scale = float(strength) * (alpha / rank) if rank > 0 else float(strength)
        orig_k, w = dense_weights[idx]
        if grouped:
            m, out_dim, in_dim = B_raw.shape[0], B_raw.shape[1], A_raw.shape[2]
            if w.shape != (m * out_dim, in_dim):
                raise ValueError(
                    f"LoRA shape mismatch for {target_key}: weight {w.shape} vs grouped B@A ({m * out_dim}, {in_dim})"
                )
            w_g = w.reshape(m, out_dim, in_dim)
            updated_parts = []
            for g in range(m):
                A_g = A_raw[g].astype(mx.float32)  # [r, in]
                B_g = B_raw[g].astype(mx.float32)  # [out, r]
                updated_parts.append((w_g[g].astype(mx.float32) + scale * (B_g @ A_g)).astype(w.dtype))
            updated = mx.concatenate(updated_parts, axis=0)
        else:
            A = A_raw.astype(mx.float32)  # [r, in]
            B = B_raw.astype(mx.float32)  # [out, r]
            if w.shape != (B.shape[0], A.shape[1]):
                raise ValueError(
                    f"LoRA shape mismatch for {target_key}: weight {w.shape} vs B@A ({B.shape[0]}, {A.shape[1]})"
                )
            updated = (w.astype(mx.float32) + scale * (B @ A)).astype(w.dtype)
        mx.eval(updated)
        dense_weights[idx] = (orig_k, updated)
        merged += 1

    print(
        f"[magi2-mlx] merged LoRA {path.name} (strength={strength:g}): {merged}/{len(pairs)} dense tensors updated",
        flush=True,
    )
    return dense_weights, merged
