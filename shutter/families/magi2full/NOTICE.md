# Third-party code and weights in `shutter/families/magi2full`

## Vendored engine: `engine/` (AbusedCookies/MAGI-2-MLX-mxfp4)

The pure-MLX MAGI-2 transformer, SSD expert streamer and companion wrappers in `engine/` are copied from
[`AbusedCookies/MAGI-2-MLX-mxfp4`](https://huggingface.co/AbusedCookies/MAGI-2-MLX-mxfp4),
`code/magi2_mlx/` (revision `0e241045d022488b2a9d4de71c6aecd1c95398bd`). The upstream `LICENSE` (MAGI Model
Community License Agreement v1.0, Copyright © 2026 SANDAI PTE. LIMITED) and `NOTICE` are kept in `engine/`.

| File | From | Changes |
|---|---|---|
| `engine/config.py`, `engine/compat.py`, `engine/pipeline.py`, `engine/sequence.py`, `engine/ssd_store.py` | `code/magi2_mlx/` | upstream as published (relative imports unchanged); `engine/__init__.py` is Shuttrr's |
| `engine/model.py` | `code/magi2_mlx/model.py` | Shuttrr patch: invert the sorting permutation in the grouped MoE scatter path with one write per slot for batches of 4600+ elements (`inv_order[order] = arange`) instead of a second `mx.argsort`; identical indices, slightly faster. |
| `engine/text_encoder.py` | `code/magi2_mlx/text_encoder.py` | Shuttrr patch: accept processors whose `visual.size` is absent (fall back to `min_pixels` / `max_pixels`), and support the MLX-video processor path (pass images/videos through `processor(...)` instead of `apply_chat_template(... tokenize=True)`). |
| `engine/vaes.py` | `code/magi2_mlx/vaes.py` | Shuttrr patch: construct `Wan2_2_VAE` directly (avoiding the upstream factory's CUDA construction), use eager forwards on CPU, build the VAE lazily in `get_vae()`, route reference image/video encoding through the CPU latent cache, and fit reference frames under 848x480 (images 640x480, videos 512x288). |
| `engine/ref_cache.py` | Shuttrr's own | Local exact cache for deterministic CPU reference encoding: 32 entries as `.npz` under `~/Library/Caches/Shuttrr/magi2-reference-v1`, keyed by fingerprint, shape, dtype and frame bytes; opt out with `MAGI2FULL_REF_CACHE=0`; corrupt entries are ignored and rewritten, writes are atomic. |
| `engine/lora.py` | `code/magi2_mlx/lora.py` | Shuttrr patch: merges per-modality (3-D) LoRA tensors `A [M, r, in]` / `B [M, out, r]` into the `M` matrices of a GroupedLinear weight, and reads the rank from `A.shape[-2]`. The published file only handled 2-D A/B (rank `A.shape[0]`, weight shape `(B.shape[0], A.shape[1])`), so on the DMD2 6-step LoRA's `modality_gate_up_proj` / `modality_down_proj` tensors it raised "LoRA shape mismatch". |

Not vendored: `cli.py` and `quantize.py` (download / quantization tooling).

`pipeline.py` (in the parent folder) is Shuttrr's own: it drives the vendored engine with explicit
width/height, memory phasing, per-step progress and cancellation, stage timings and telemetry.

## Upstream reference code: `companions/upstream` (not vendored)

The engine imports `inference.pipeline.references` (reference parsing, frame/audio loading),
`inference.model.turbo_vaed`, `inference.model.vae2_2` and `inference.model.ear_vae` from the upstream
[`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) repository, which the model folder carries under
`companions/upstream/` and the adapter adds to `sys.path` at run time. `engine/compat.py` installs fallback shims
for missing `flash_attn`, `einops`, `diffusers` and `imageio_ffmpeg`.

## Weights and companions

None of the weights are in this repository. The model folder `~/.shutter/models/MAGI-2-MLX-mxfp4` holds:

- `AbusedCookies/MAGI-2-MLX-mxfp4` transformer: mxfp4 experts (246.4 GB) + BF16/FP32 dense (37.4 GB),
  derivative of [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) under the MAGI Model Community License
  Agreement v1.0 (LICENSE and NOTICE at the model folder root).
- `companions/text_encoder/`: `mlx-community/Qwen3.5-27B-4bit` (Qwen3.5-27B, Alibaba Cloud, Apache 2.0).
- `companions/turbo_vae/`: `sand-ai/MAGI-2-TurboVAED` (MAGI Model Community License; its README and LICENSE are
  in its folder).
- `companions/vae/Wan2.2_VAE.pth`: `Wan-AI/Wan2.2-TI2V-5B` (Alibaba Wan Team, Apache 2.0).
- `companions/ear_vae/`: `earlab/EAR_VAE` (Apache 2.0, per the model's NOTICE).
- `companions/loras/`: community DMD2 6-step LoRAs (e.g. `Alissonerdx/MAGI-2-ComfyUI`); under the MAGI licence
  their status is a Derivative Model — check before distributing.

Licence: MAGI Model Community License Agreement v1.0 — free for non-commercial use; any commercial or hosted use
needs a separate written licence from Sand AI (opensource@sand.ai); do not use the model or outputs to train or
distill other models. Shuttrr does not redistribute this build.
