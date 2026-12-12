# LTX-2.5 (text, or a first frame, to video with sound)

Model: [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), under the **LTX-2.x Community License
Agreement**. Shuttrr runs the 8-bit MLX conversion
([mlx-community/ltx-2.5-mlx-q8](https://huggingface.co/mlx-community/ltx-2.5-mlx-q8) plus that conversion's q8
distilled denoiser). The code is the MIT MLX port [xocialize/ltx-2-mlx](https://github.com/xocialize/ltx-2-mlx),
branch `ltx-2.5`, commit `c952c8f601e4fc5371d91b609ef5e0d85ba23751`, vendored in
`shutter/families/ltx25/vendor/` with its imports rewritten and nothing else changed (`NOTICE.md` next to it lists
every vendored tree and licence). Adapter: `shutter/adapters/ltx25.py`; pipeline:
`shutter/families/ltx25/pipeline.py`.

## Weights

One folder (`~/.shutter/models/LTX-2.5-MLX-8bit/` in this build). `shutter/families/ltx25/__init__.py` lists what
`missing_parts()` requires:

| File | Size | What it is |
|---|---|---|
| `transformer-distilled.safetensors` | 20.6 GB | the 48-block joint audio+video DiT, int8 group 64 (7355 tensors) |
| `connector.safetensors` | 6.3 GB | the video and audio embedding connectors (4096-d) |
| `gemma4-12b-ltx-v1/` (3 shards + tokenizer) | 13.6 GB | Gemma-4 12B text encoder, int8, 1024-token left-padded |
| `spatial_upscaler_x2_v1_1.safetensors` | 1.0 GB | the 2x spatial upscaler between the two stages |
| `vae_decoder.safetensors` | 814 MB | the streaming video VAE decoder |
| `vae_encoder.safetensors` | 638 MB | the video VAE encoder (first-frame conditioning) |
| `audio_vae.safetensors` | 107 MB | the audio VAE decoder |
| `vocoder.safetensors` | 258 MB | the BigVGAN vocoder + bandwidth extension, upcast to float32 at load |

Optional, used when asked for: `vae_diffusion_decoder.safetensors` (834 MB, the DiffVAE quality decoder). The
release also carries `temporal_upscaler_x2_v1_0`, `vae_decoder_pruna` and `duration_head`; Shuttrr does not load any
of them yet (see "Not wired" below). The folder holds ~42 GB.

## Request

`POST /v1/jobs` with `model` `ltx-2.5-8bit`, `prompt`, `width` / `height`, `frames`, `seed`, `steps`, and
`inputs["image"]` (or `first_frame`) for image-to-video.

- Sizes are multiples of **64** (stage 1 runs at half resolution and the VAE encodes in 32 px blocks), 128..1280.
  `align()` floors and says so in `notes`.
- Frames are **8n+1**, 9..241 (241 = 10 s at 24 fps); the default 97 is 4.0 s. `fps` defaults to 24 and is honoured,
  but the checkpoint is trained at 24 fps, so another rate moves motion and sound speed together.
- `steps` is the number of stage-1 forwards, 1..8, plus 3 fixed stage-2 refine steps (`stage2_steps` 0..3). The
  distilled schedules have 8 + 3 sigma values, so 11 forwards is the maximum and the default.
- No guidance, no negative prompt: the model is distilled and runs with none. A negative prompt or guidance > 1
  is reported in `notes` as not used.
- `vae_decoder`: `"conv"` (default, the streaming decoder) or `"diffusion"` (the DiffVAE quality tier).

Output: H.264 `.mp4` with AAC 48 kHz stereo, plus the uncompressed 48 kHz `.wav` beside it, returned as `audio`.
The result also reports `rows` (video + audio tokens the transformer attends over), `stage_steps`, `denoise_s` and
per-stage seconds and MLX peaks. The clip in `result.frames` is what the VAE actually decodes
(`8 * (ceil(frames / 8) - 1) + 1` pixel frames).

## Memory steps

One denoiser, so `split` is `resident`. `resident` / `split` hold the whole 8-bit transformer plus the VAE encoder
and upscaler in memory and keep them for the next request (through the engine's `ModelPool`, so the engine can evict
them like any other component); `staged` frees the transformer before the decoders; `stream_wide` / `stream_tight`
read the block stack from the SSD one block at a time (the vendored `BlockStreamer` binds a single block, so the
window is 1), differing only in the MLX buffer cache kept beside it (1.5 GB vs none). `adaptive` has no in-run
stepping in this family and runs as `stream_tight`.

The Gemma-4 encoder and its connector (~20 GB together) load whole for the prompt and are freed before the
transformer loads, on every step, which is why the streamed steps estimate ~20.2 GiB at any size: the text encoder,
not the clip, is the floor. Estimates for 704x448x97: resident/split 23.9, staged 22.2, streamed 20.2 GiB; the
estimates are `None` in seconds until a measured run exists (`~/.shutter/measured.json`).

## Not wired

- **Audio conditioning** (audio-to-video, retake, audio-video continuation): the vendored pipeline has the code
  (`audio_conditioning`), the adapter does not accept an input track.
- **Multiple keyframes** (`images` / `generated_keyframes` / prompt relay): the vendored `generate_two_stage` takes
  them, the adapter only passes the single first frame.
- **Temporal upscaler, pruna/diffusion VAE decoders other than the DiffVAE opt-in, LoRAs**: not exposed.
- **Not measured end to end.** The port loads and its estimates are computed from the released file sizes, but no
  device run of the full pipeline has been recorded yet, so there is no measured time or peak for this model. Treat
  any duration you see before that as an estimate.

## Licence

LTX-2.x Community License Agreement, Copyright © 2026 Lightricks Ltd. Free to use, including commercially, subject
to the LTX Acceptable Use Policy; an entity with annual revenue of at least USD 10,000,000 needs a paid commercial
licence from Lightricks for any non-Non-Commercial use; outputs may not be used to train a competing model or in a
directly competing product without a separate licence. The licence text ships in the weights folder
(`LICENSE.md`). Shuttrr repacks the MLX conversion; it is not made or endorsed by Lightricks.
