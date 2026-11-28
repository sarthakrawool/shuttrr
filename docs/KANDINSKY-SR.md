# Kandinsky ImageSR 2.0 (photo upscaling)

Model: [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0),
[kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr): a one-step
(zero-text, pre-baked) Kandinsky 5 diffusion transformer with a FLUX VAE. It takes a picture and returns it
bigger and sharper — x2 or x4 — in a single flow step at a fixed strength. MIT licence, weights and code alike.

Code: `shutter/adapters/kandinsky_sr.py` (adapter, registry id `kandinsky-sr`), `shutter/families/kandinsky_sr/`
(the upstream pipeline, tiling and baked transformer, vendored unchanged apart from imports; see its NOTICE.md).
It is the only PyTorch/MPS model in Shuttrr: everything else runs on MLX.

## Download

`shutter download kandinsky-imagesr-2.0` fetches the official repo (about 10.5 GB) into
`~/.shutter/models/Kandinsky-ImageSR-2.0` and registers it. The adapter loads that folder directly
(`from_pretrained(str(folder))`, `model_index.json` inside); Hugging Face's cache layout is never the source of
truth. Registering a copy you already have works too:

    "models": {"kandinsky-imagesr-2.0": {"adapter": "kandinsky-sr",
                                         "dir": "~/.shutter/models/Kandinsky-ImageSR-2.0"}}

Like the mflux builds this is a plain folder: a `snapshot_download(repo_id, local_dir=...)` copy lays out
exactly what the adapter expects.

## PyTorch, not MLX

torch, diffusers and accelerate are **not** installed by `scripts/bootstrap.sh` (that would ship ~2 GB to every
Mac, and only this model needs them). Without them a request fails with the sentence

    Install what it needs with: <Shuttrr's python> -m pip install torch diffusers accelerate

They are deliberately absent from the catalog entry's `needs` for the same reason.

There are no memory steps (docs/MODES.md) and no warm model: the whole ~5.2 GB model (16-bit) is loaded per
job, works over the picture in 1024-pixel output tiles one at a time, and is freed when the job ends, including
after a failure or a cancel.

## Request

`POST /v1/jobs` with the picture in `inputs.image` (a path or a `POST /v1/files` upload id):

    curl -s localhost:8484/v1/jobs -d '{
      "model": "kandinsky-imagesr-2.0",
      "inputs": {"image": "/Users/you/Pictures/IMG_0143.jpg"},
      "params": {"upscale_factor": 2}
    }'

Params: `upscale_factor` (2 or 4, default 2), and the strength as either `one_step_t` (one of the strengths the
released model is baked to; leave it out for the calibrated value 0.15 at x2 / 0.244 at x4) or `creativity`
(0..8, the model's calibrated ladder: 0 keeps the picture most faithful, 8 invents the most detail). The two
are mutually exclusive. Three fine knobs go through to the pipeline, all optional, all checked before the
load: `tile_size` (pixels per output tile, a multiple of 16 from 256 to 2048, default 1024 — the released
weights are baked to 1024-pixel tiles, so the model folder's own bake is the last word), `overlap` (the share
two neighbouring tiles blend over, a fraction from 0 up to 1, default 0.25) and `tile_batch_size` (tiles
worked on at once, 1 to 4, default 1 — the measured 9.70 GiB peak below is at 1, every extra tile adds its
own share of activations). `prompt`, `steps`, `guidance` and `negative_prompt` are not used. Output: one
8-bit RGB PNG.

## Measured (MacBook Pro M5, 16 GB, torch 2.15, 2026-11-28)

| What | fp16 (default on mps) | bf16 |
| --- | --- | --- |
| model load | 54 s | similar |
| per 1024 px output tile | **84 s** | 292 s (the non-fused RMSNorm path) |
| x2 of a 2000x1337 photo | 17 to 20 min | — |
| peak process memory | 9.70 GiB | ~same |

The Metal budget on a 16 GB Mac is about 10.7 GiB: fp16 fits with roughly 1 GiB to spare, so other heavy apps
should be closed while it runs. Below 16 GB of total memory the estimate refuses outright (catalog
`min_total_gb: 16`). fp16 is the default on mps for the speed; `SHUTTER_KANDINSKY_DEVICE` (e.g. `cpu`) and
`SHUTTER_KANDINSKY_DTYPE` (`float16` / `bfloat16` / `float32`) override for testing.

## Not done yet

- a strength control in the dashboard (the New Request form has the factor and strength pickers, and the API
  takes `creativity` now)
- a ComfyUI node for it (the Shuttrr node pack covers the MLX models)
- keeping the model warm between jobs (each job pays the 54 s load; the pool can only evict MLX)
- pinned downloads: the catalog entry tracks the repo head, not a pinned revision with checksums
