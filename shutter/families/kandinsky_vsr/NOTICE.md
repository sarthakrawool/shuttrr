# Third-party code in this folder

An MLX port of Kandinsky 6.0 Video Super-Resolution as implemented in diffusers 0.43
(`models/transformers/transformer_kandinsky6_sr.py`, `models/autoencoders/autoencoder_kandinsky6_sr.py`,
`models/latent_upscaler/latent_upscaler_kandinsky6_sr.py`, `schedulers/scheduling_piflow.py`,
`pipelines/kandinsky6/pipeline_kandinsky6_sr.py`; Apache-2.0, Copyright The Kandinsky Team and The HuggingFace Team)
and of the upstream code at https://github.com/kandinskylab/kandinsky-video-sr / kandinsky-6-sr (MIT, `LICENSE` next
to these files, Copyright (c) 2026 kandinskylab). The arithmetic follows those files; the code is new (MLX).

The weights (kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers, MIT) are downloaded on request, never
shipped with the app or this repository.
