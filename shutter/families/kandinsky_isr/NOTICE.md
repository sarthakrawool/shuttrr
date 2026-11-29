# Third-party code in this folder

`model.py` and `pipeline.py` are an MLX port of **kandinsky-image-sr** (https://github.com/kandinskylab/kandinsky-image-sr,
`src/kandinsky_image_sr/baked_transformer.py`, `pipeline.py`, `tiling.py`, `image_processor.py`, upstream commit
968896e of 2026-11-28), MIT License (`LICENSE` next to these files, Copyright (c) 2026 kandinskylab), and of the
Kandinsky 5 building blocks in diffusers (`diffusers/models/transformers/transformer_kandinsky.py`, Apache-2.0,
Copyright The Kandinsky Team and The HuggingFace Team). The arithmetic follows those files; the code is new (MLX).

The VAE decoder is the mflux FLUX VAE decoder already vendored in `shutter/families/zimage` (MIT, see its NOTICE.md).

## The model

Kandinsky ImageSR 2.0 by Kandinsky Lab, MIT License (https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0); its
VAE is from black-forest-labs/FLUX.1-schnell (Apache-2.0). Shuttrr downloads the weights on request; they are never
shipped with the app or this repository.
