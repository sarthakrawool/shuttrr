# Third-party code and weights in this folder

## MAGI-2 preview inference code (Apache License 2.0)

`model.py`, `pipeline.py`, `prompt.py` and `audio_vae.py` port Sand AI's MAGI-2 preview inference code
(https://huggingface.co/sand-ai/MAGI-2-preview, `inference/model/magi2_preview.py`,
`inference/model/qwen35.py`, `inference/model/sa_audio_vae.py`, Apache License 2.0). Changes:
rewritten for MLX on one Apple silicon GPU (NVFP4 experts through `mx.gather_qmm`, one layer resident at a time
with SSD streaming, per-stage memory staging, Shuttrr's job/ETA plumbing); shapes and the sampler follow Sand AI's engine.

## stable-audio-tools (Apache License 2.0)

`audio_vae.py` implements the Oobleck decoder of Stable Audio Open 1.0 following stable-audio-tools
(https://github.com/Stability-AI/stable-audio-tools, Apache License 2.0) via Sand AI's
`sa_audio_vae.py`. The weights themselves are Stable Audio Open 1.0
(https://huggingface.co/stabilityai/stable-audio-open-1.0) under the **Stability AI Community
License** (https://stability.ai/license), not Apache: commercial use requires under USD 1M annual
revenue. Weight norm is folded into plain weights at conversion time.

## mlx-lm models (MIT License)

`text_encoder.py` reuses the Qwen3.5 text model of `shutter/families/drama3/mlx_lm_models/qwen3_5.py`
(from Apple's mlx-lm model zoo, MIT License). Only the embedding and decoder layers 0..61 of the
Qwen3.5-27B copy Sand AI ships are used (`hidden_states[-3]`).

## Wan2.2 video VAE (Apache License 2.0)

`vae/` of a build holds the Wan2.2 VAE decoder (Wan-AI / Alibaba, Apache License 2.0, see
`docs/WAN.md`); the weights are not modified.

## Weights

A build is converted from https://huggingface.co/colinb83/MAGI-2-preview-NVFP4 (Apache License 2.0,
an NVFP4 quantization of sand-ai/MAGI-2-preview at revision 2dea51b6); `convert.py` only re-orders
bits (lossless; every non-expert tensor is byte-identical). See the repository `THIRD_PARTY_NOTICES.md`
and the published model repo's NOTICE.
