# Third-party code in `shutter/families/fasth3`

Apache License 2.0 unless noted; the licence texts ship with the sources named here.

| File | From | Changes |
|---|---|---|
| `vendor/fastvideo_vsa.py`, `vendor/fastvideo_vsa_simd.py` | FastVideo (hao-ai-lab/FastVideo, revision 33d8173), `fastvideo/mlx_runtime/minimax_h3_vsa*.py`, as vendored by TensorFold 0.6.5 | none (TensorFold's header kept) |
| `vendor/fastvideo_vsa_omni_nax.py` | FastVideo (Apache-2.0, with MLX code under MIT), `fastvideo/mlx_runtime/minimax_h3_vsa_nax.py` | accepts the MLX 0.32.5 `integral_constant.h`; `nax_available` check added |
| `refkv.py` | after FastVideo `minimax_h3_prefix_kv*.py`, `minimax_h3_vsa_target.py` (Apache-2.0) | rewritten on Shuttrr's routers and streamed blocks |
| `packing.py`, `schedule.py` | TensorFold 0.6.5 `tensorfold/families/h3/` (itself adapted from minimax-h3-mlx, revision 7919020) | none |
| `vae_video.py` | TensorFold 0.6.5 `tensorfold/families/h3/vae_video.py` | build folder as root, no int8 kernels |
| `vsa_fast.py` (`_TF_SOURCE`, `h3_vsa_attention_tf`) | TensorFold (Copyright 2026 TensorFold contributors, https://github.com/ashhart/TensorFold, Apache-2.0 since 0.6.0), commit 9af0a64, `zig/kernels/metal/h3/h3_attention.metal` | head and slot counts made runtime values; buffer names; wrapped as an MLX custom kernel |
| `vsa_fast.py` (`_header`, `_nax_header`, steel/NAX attention loops) | MLX (Copyright Apple Inc., MIT), `mlx/backend/metal/kernels/steel/attn/` headers from the MLX wheel, inlined at run time | key-block loop replaced by a per-query-tile list of key tiles, partial-tile masking |
| `video_vae.py`, `audio_vae.py` | minimax-h3-mlx (mrbizarro, revision 7919020) | none |
| `model.py`, `pipeline.py` (loaders, keyframe encode, audio gain) | adapted from TensorFold `dit.py`, `fasth3.py`, `sampler.py`, `h3_generate.py` and minimax-h3-mlx `load.py`, `pipeline.py` | diffusers names, streamed blocks, per-block AdaLN, run-by-run modulation |

The model weights (FastH3-8-Step-V2, MiniMax H3 text encoder and VAEs) are under the MiniMax H3 Community License
Agreement ("Powered by MiniMax H3"); the Qwen3-VL encoder architecture under Apache-2.0. Not part of this code.
