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

The Gemma-4 encoder and its connector (~18.6 GiB together, int8) load whole for the prompt, on every step. On the
streamed steps the transformer is not loaded yet, so they alone set the floor at ~20.3 GiB whatever the clip size;
on `resident` / `split` the kept-warm transformer is already in memory while the next prompt encodes, so that stage
costs ~39.5 GiB. The decode then grows with pixels x frames and overtakes the text encoder from roughly 50 frames
at 704x448.

### Measured (M5 Max 64 GB, the engine's own `Meter`, `stream_tight` unless noted)

| clip | denoise stage (incl. prompt encode) | video decode | audio decode | wall |
|---|---|---|---|---|
| 704x448x9 | 20.3 GiB | 6.4 | 0.9 | 15.9 s |
| 704x448x25 | 20.3 | 7.6 | 1.9 | 17.5 s |
| 352x224x97 | 20.3 | 8.3 | 3.1 | 16.5 s |
| 704x448x97 | 20.3 | 22.3 | 3.4 | 40.0 s (33.3 denoise, 11 forwards) |
| 704x448x97 `resident` | 39.5 | 41.5 | 22.1 | 37.3 s, then 35.2 s warm |
| 704x448x193 | 20.3 | 43.5 | 3.1 | 62.9 s |

So the shipped default (704x448x97) needs a ~24.6 GiB peak on a streamed step and ~43.8 GiB on `resident`, and a
10-second 704x448 clip (193 frames) needs ~44 GiB / ~63.5 GiB: on 64 GB, `resident` is only for short clips. The
estimates in `GET /v1/settings` use these fits (`stage_needs`), so the fit check now agrees with the device to
within ~2-3 GiB; where a measured run exists in `~/.shutter/measured.json` that number wins. Times are `None`
`seconds` in the API until such a run is recorded (see `scripts/chain_job.py`, which records them).

The decode is the awkward term: the VAE decoder keeps a full-resolution fp32 activation for every latent frame it
decodes in one pass, which is why 97 frames at 704x448 needs 22 GiB while the same clip at 352x224 needs 8. Upstream
lets `LTX2_VAE_DECODE_BUDGET_GB` (default 8.0) trigger temporal tiling, but its peak estimate assumes ~19 MB per
latent frame against the ~1.4 GiB this measures, so at these sizes it never tiles and the budget does nothing.
Lowering it to 0.5 GB _does_ tile 704x448x97: decode peak 22.3 -> (see below), at the cost of extra decode time.


## Not wired

- **Audio conditioning** (audio-to-video, retake, audio-video continuation): the vendored pipeline has the code
  (`audio_conditioning`), the adapter does not accept an input track.
- **Multiple keyframes** (`images` / `generated_keyframes` / prompt relay): the vendored `generate_two_stage` takes
  them, the adapter only passes the single first frame.
- **Temporal upscaler, pruna/diffusion VAE decoders other than the DiffVAE opt-in, LoRAs**: not exposed.
- **Not measured:** the DiffVAE decoder tier, image-to-video (first frame), frame rates other than 24, sizes above
  960x544 or clips longer than 193 frames, and the engine's own `/v1/jobs` path end to end (the device runs above
  drove `Ltx25Pipeline` directly) — the adapter's `problems()` / `can_load()` checks and the catalogue and request
  option tests cover the wiring, but the first real job through `shutter serve` is still to be run.

## Licence

LTX-2.x Community License Agreement, Copyright © 2026 Lightricks Ltd. Free to use, including commercially, subject
to the LTX Acceptable Use Policy; an entity with annual revenue of at least USD 10,000,000 needs a paid commercial
licence from Lightricks for any non-Non-Commercial use; outputs may not be used to train a competing model or in a
directly competing product without a separate licence. The licence text ships in the weights folder
(`LICENSE.md`). Shuttrr repacks the MLX conversion; it is not made or endorsed by Lightricks.
