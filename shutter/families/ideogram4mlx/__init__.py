"""Ideogram 4.6 dev (unofficial port): the DiT, the flow-matching sampler and the pipeline in MLX.

The model code follows the vendored ``ideogram4`` reference; the memory steps (see
``shutter.core.parts``) only change how the 34-block denoiser is held, never its arithmetic.
``run`` is the one entry point; ``text_encoder.py`` / ``vae.py`` / ``weights.py`` are the
other workers' modules and are imported lazily, so this package imports without them.
"""

from .blocks import Block
from .conditioning import PackedConditioning, ReferenceConditioning, pack_conditioning, preprocess_references
from .model import Transformer
from .pipeline import DEFAULT_RUNG, RUNGS, Pipeline, run
from .sampler import denoise_step, timesteps

__all__ = [
  "Block",
  "DEFAULT_RUNG",
  "PackedConditioning",
  "Pipeline",
  "ReferenceConditioning",
  "RUNGS",
  "Transformer",
  "denoise_step",
  "pack_conditioning",
  "preprocess_references",
  "run",
  "timesteps",
]
