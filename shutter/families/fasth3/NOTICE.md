# Third-party code in `shutter/families/fasth3`

All of it is Apache License 2.0; the licence texts ship with the sources named here.

| File | From | Changes |
|---|---|---|
| `vendor/fastvideo_vsa.py`, `vendor/fastvideo_vsa_simd.py` | FastVideo (hao-ai-lab/FastVideo, revision 33d8173), `fastvideo/mlx_runtime/minimax_h3_vsa*.py`, as vendored by TensorFold 0.6.5 | none (TensorFold's header kept) |
| `packing.py`, `schedule.py` | TensorFold 0.6.5 `tensorfold/families/h3/` (itself adapted from minimax-h3-mlx, revision 7919020) | none |
| `vae_video.py` | TensorFold 0.6.5 `tensorfold/families/h3/vae_video.py` | build folder as root, no int8 kernels |
| `video_vae.py`, `audio_vae.py` | minimax-h3-mlx (mrbizarro, revision 7919020) | none |
| `model.py`, `pipeline.py` (loaders, keyframe encode, audio gain) | adapted from TensorFold `dit.py`, `fasth3.py`, `sampler.py`, `h3_generate.py` and minimax-h3-mlx `load.py`, `pipeline.py` | diffusers names, streamed blocks, per-block AdaLN, run-by-run modulation |

The model weights (FastH3-8-Step-V2, MiniMax H3 text encoder and VAEs) are under the MiniMax H3 Community License
Agreement ("Powered by MiniMax H3"); the Qwen3-VL encoder architecture under Apache-2.0. Not part of this code.
