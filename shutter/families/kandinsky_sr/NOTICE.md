# Third-party code in this folder

`pipeline.py`, `tiling.py`, `image_processor.py`, `attention.py` and `baked_transformer.py` are vendored from
**kandinsky-image-sr** 1.0.0 (https://github.com/kandinskylab/kandinsky-image-sr, files under
`src/kandinsky_image_sr/`). It is licensed under the MIT License (`LICENSE` next to these files,
Copyright (c) 2026 kandinskylab).

Changes made for Shuttrr: the two intra-package imports in `pipeline.py` were renamed to
`shutter.families.kandinsky_sr`, a provenance line was added to each docstring, and `__init__.py` registers the
library under its original name `kandinsky_image_sr` (the name a model folder's `model_index.json` uses) and
re-exports `ModelMixin`, exactly as upstream's `__init__.py` does, so diffusers resolves the transformer to this
vendored copy. The arithmetic is unchanged.

## The model

Kandinsky ImageSR 2.0 is by Kandinsky Lab, released under the MIT License
(https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). Shuttrr downloads the ~10.5 GB weights on request;
they are never shipped with the app or this repository.
