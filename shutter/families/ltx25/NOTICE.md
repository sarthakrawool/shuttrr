# Third-party code in `shutter/families/ltx25`

The vendored code is MIT (the LTX MLX port, mlx-lm) and Apache 2.0 (the mlx-arsenal subset); the
model weights are under the LTX-2.x Community License Agreement. Each vendored tree carries its
upstream `LICENSE` file.

## Code

| Path | From | Changes |
|---|---|---|
| `vendor/ltx_core_mlx/`, `vendor/ltx_pipelines_mlx/` | [xocialize/ltx-2-mlx](https://github.com/xocialize/ltx-2-mlx), branch `ltx-2.5`, commit `c952c8f601e4fc5371d91b609ef5e0d85ba23751` (2026-08-16) — MIT, Copyright (c) 2025 dgrauet | absolute imports rewritten to `shutter.families.ltx25.vendor.*`; `mlx_lm` / `mlx_arsenal` calls resolve to the vendored copies below. One behavioural edit: `text_encoders/gemma/encoders/gemma4_encoder.py` finds `embed_tokens` by walking down the mlx-lm wrapper until it appears, instead of a fixed two-attribute path — the vendored mlx-lm keeps the text stack at `model.model.language_model`, which the published two-step walk (`language_model`, then `model`) missed, so prompt encoding raised "Cannot find embed_tokens". The rest of the pipeline, transformer, VAEs, connectors, loader and streaming code are upstream as published. |
| `vendor/mlx_arsenal/` | [mlx-arsenal 0.20.0](https://github.com/dgrauet/mlx-arsenal) — Apache 2.0 | reduced to the modules the LTX samplers use: `diffusion/timestep.py`, `diffusion/samplers.py`, `diffusion/schedulers.py`, `diffusion/teacache.py`, `diffusion/_typing.py`, `diffusion/_cache_common.py`, plus a slim `__init__.py` re-exporting them (the rest of the package — image pipelines, extra samplers — is not vendored). |
| `vendor/mlx_lm/` | [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) — MIT, Copyright © Apple Inc. | subset: `models/gemma4/`, `models/gemma4_text/`, `models/{base,cache,checkpoint}.py`, `layers/{attention,rope,moe}.py`, `kernels/sparse_attention.py`, and a slim `layers/common.py` (only `SwiGLU`). `vendor/mlx_lm/__init__.py` is ours: `load()` reads the sharded `config.json`, builds `gemma4.Model`, sanitizes the checkpoint keys, quantizes with the checkpoint's own settings (int8 affine, group 64) and loads; `Tokenizer` wraps `tokenizer.json`. Sampling and generation are not vendored. |

`shutter/families/ltx25/pipeline.py` and `shutter/adapters/ltx25.py` are Shuttrr's own: they
drive the vendored `DistilledPipeline`, report progress, free components between stages and write
the `.mp4` + `.wav`.

## Weights

`mlx-community/ltx-2.5-mlx-q8` (Gemma-4 12B LTX text encoder, connector, video + audio VAEs,
vocoders, spatial upscaler) plus `transformer-distilled.safetensors` (the q8 distilled DiT) from
`mlx-community/ltx-2.5-mlx-ditq8`; both live in one folder. Neither is part of this repository:
they are downloaded into `~/.shutter/models/` and are covered by
the **LTX-2.x Community License Agreement** (Lightricks Ltd., 11 August 2026) together with the
LTX Acceptable Use Policy. Show "LTX-2.5" on the UI; the licence and the policy snapshot ship in
the model folder (`LICENSE.md`, `ltx-acceptable-use-policy-snapshot-2026-08-12.pdf`).
