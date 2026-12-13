# Copyright © 2025 Apple Inc.
"""The one activation block the Gemma-4 text stack imports from mlx-lm.

mlx-lm's ``layers/common.py`` also carries BitNet quantization, which needs
its own native kernel module; the LTX-2.5 port never uses it, so this is the
``SwiGLU`` gate only. ``swiglu`` matches mlx-lm's definition exactly.
"""

from functools import partial

import mlx.core as mx
import mlx.nn as nn

__all__ = ["SwiGLU", "swiglu"]


@partial(mx.compile, shapeless=True)
def swiglu(gate, x):
    return nn.silu(gate) * x


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()

    def __call__(self, x, gate):
        return swiglu(gate, x)
