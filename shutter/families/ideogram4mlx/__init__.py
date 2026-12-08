"""Ideogram 4.6 in MLX: the flow-matching transformer, Qwen3-VL text tower, Flux2 VAE,
and Shuttrr memory steps that read the transformer from disk block by block.

The model code follows the vendored ``ideogram4`` reference; memory steps only change how
the 34-block denoiser is held, never its arithmetic. The weights are not part of this
repository. See ``docs/IDEOGRAM4MLX.md`` for the build layout, ``docs/IDEOGRAM4MLX-API.md``
for the module contract, and ``NOTICE.md`` for the licence.

Both the core pipeline API and the integration-side ``text_encoder``, ``vae``, ``weights``,
and ``convert`` modules are exported lazily. Importing the package alone does not require MLX.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_MODULE_EXPORTS = frozenset({
    "blocks",
    "conditioning",
    "convert",
    "model",
    "pipeline",
    "sampler",
    "text_encoder",
    "vae",
    "weights",
})

_SYMBOL_EXPORTS = {
    "Block": ("blocks", "Block"),
    "DEFAULT_RUNG": ("pipeline", "DEFAULT_RUNG"),
    "PackedConditioning": ("conditioning", "PackedConditioning"),
    "Pipeline": ("pipeline", "Pipeline"),
    "ReferenceConditioning": ("conditioning", "ReferenceConditioning"),
    "RUNGS": ("pipeline", "RUNGS"),
    "Transformer": ("model", "Transformer"),
    "denoise_step": ("sampler", "denoise_step"),
    "pack_conditioning": ("conditioning", "pack_conditioning"),
    "preprocess_references": ("conditioning", "preprocess_references"),
    "run": ("pipeline", "run"),
    "timesteps": ("sampler", "timesteps"),
}

__all__ = [
    "Block",
    "DEFAULT_RUNG",
    "PackedConditioning",
    "Pipeline",
    "ReferenceConditioning",
    "RUNGS",
    "Transformer",
    "blocks",
    "conditioning",
    "convert",
    "denoise_step",
    "model",
    "pack_conditioning",
    "pipeline",
    "preprocess_references",
    "run",
    "sampler",
    "text_encoder",
    "timesteps",
    "vae",
    "weights",
]


def __getattr__(name: str) -> Any:
    if name in _MODULE_EXPORTS:
        value = import_module(f".{name}", __name__)
    elif name in _SYMBOL_EXPORTS:
        module, symbol = _SYMBOL_EXPORTS[name]
        value = getattr(import_module(f".{module}", __name__), symbol)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _MODULE_EXPORTS | _SYMBOL_EXPORTS.keys())
