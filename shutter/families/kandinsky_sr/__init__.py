"""Kandinsky ImageSR 2.0 super-resolution (PyTorch/diffusers), vendored from kandinskylab/kandinsky-image-sr.

The code here is the upstream package (MIT licence, see LICENSE and NOTICE.md); the weights are downloaded from
Hugging Face by Shuttrr and never ship with it. Used by shutter/adapters/kandinsky_sr.py, which imports this
package lazily (it needs torch and diffusers, which Shuttrr's install does not carry).

Importing it also registers the library the way `kandinsky_image_sr`'s own `__init__` does. A downloaded model
folder's model_index.json names `kandinsky_image_sr` as the transformer's library; before loading anything,
diffusers rejects component libraries missing from LOADABLE_CLASSES and then resolves the class by importing that
name. The two lines at the bottom answer both checks with this vendored copy, so the standalone
kandinsky-image-sr package never needs to be installed.
"""

from __future__ import annotations

import sys

from diffusers import ModelMixin
from diffusers.pipelines.pipeline_loading_utils import LOADABLE_CLASSES

from shutter.families.kandinsky_sr.baked_transformer import KandinskyImageSRBakedTransformer3DModel
from shutter.families.kandinsky_sr.pipeline import KandinskyImageSROutput, KandinskyImageSRPipeline

LOADABLE_CLASSES.setdefault("kandinsky_image_sr", {"ModelMixin": ["save_pretrained", "from_pretrained"]})
# diffusers imports the library name through sys.modules; aliasing it to this package makes that import land here.
sys.modules.setdefault("kandinsky_image_sr", sys.modules[__name__])

__all__ = [
    "KandinskyImageSRBakedTransformer3DModel",
    "KandinskyImageSROutput",
    "KandinskyImageSRPipeline",
    "ModelMixin",
]
