# Kandinsky SR 2.0: picture and clip upscaling (MLX)

Two MIT-licensed upscalers from Kandinsky Lab, both ported to MLX (no PyTorch at run time):

| Catalog id | Adapter | Task | Model |
|---|---|---|---|
| `kandinsky-imagesr-2.0` | `kandinsky-isr` (old id `kandinsky-sr` maps here too) | `image-upscale` | [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0), 8.1 GB |
| `kandinsky-vsr-2.0` | `kandinsky-vsr` | `video-upscale` | [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers), 17.5 GB |

Both are listed in Download a Model. The official Diffusers folders are read as downloaded (no conversion step),
pinned to one revision and checked file by file (the repos' `assets/` folders are not downloaded).

## Pictures (`kandinsky-isr`)

One flow step per 1024-pixel output tile of a 3.9 B-parameter Kandinsky 5 DiT whose text, time and cross-attention
parts are baked into per-strength tables; FLUX VAE. Code: `shutter/families/kandinsky_isr/`.

    curl -s localhost:8484/v1/jobs -d '{"model": "kandinsky-imagesr-2.0",
      "inputs": {"image": "/Users/you/Pictures/IMG_0143.jpg"}, "params": {"upscale_factor": 2, "creativity": 4}}'

Params: `upscale_factor` 1 / 2 / 4; `creativity` 0..8 or `one_step_t` (a baked strength); `overlap` (0.25);
`tile_batch` 1..8; `encoder_precision` exact (float32 VAE encoder, default) / fast (bf16); `bits` 8 (lossy, on-load
8-bit transformer); `mode` / `efficiency` / `rung` (memory steps).

Memory steps all give the same picture bit for bit. Tiles go through each stage together ("block-major"): every
tile is encoded, then each of the 50 blocks runs over every tile, then every tile is decoded, so the streamed steps
read the 7.9 GB of blocks once per picture and the VAE and DiT are never in memory together. Measured on an M5 Max:
x2 of a 750x1000 photo in 17 s at a 2.6 GB peak (stream_tight); the DiT costs ~3.8 s per tile on a 16 GB M5 MacBook.

## Clips (`kandinsky-vsr`)

KVAE-3D-2.0 encode of the whole clip -> latent upscaler (x2 / x4) per tile -> K6 SR DiT, 2 Piflow steps per tile ->
canvas decode (the tiles are blended in latent space and the frame decoded once: the decoder's low part over the
canvas, its high part in pieces with an exact halo). The four models run one after another
(`shutter/families/kandinsky_vsr/run.py`), so the peak is one model plus its working memory, never their sum.

    curl -s localhost:8484/v1/jobs -d '{"model": "kandinsky-vsr-2.0",
      "inputs": {"video": "/Users/you/Movies/clip.mp4"}, "params": {"upscale_factor": 2}}'

Params: `upscale_factor` 2 / 2.25 / 4; `attention` dense / nabla (the sparse attention of the released CUDA model,
computed exactly; slower on Apple GPUs); `overlap`; `tiles_batch`; `encode_chunk` / `decode_chunk` (K-VAE chunk
sizes, same clip for any value); `decode` canvas / tiles (diffusers' pixel blend, about 1.7x slower); `memory`
auto / full / lean / tight; `precision` bf16 / 8bit / 4bit; `seed`. The clip is cut to 1 + 4k frames (at most 361)
and padded to /16; audio is copied.

**Memory plans.** `memory: auto` (default) picks the fastest plan whose peak, plus a 1 GB margin, fits what macOS can
give right now (free and reclaimable memory as the engine reads it; nothing else is asked). When none does, it takes
`tight` and the request waits in the queue with the engine's usual "not enough free memory" message until it does.
A clip that does not fit this Mac even with `tight` is refused at once with a sentence that names the longest clip
that would fit; it never runs into swap.

| Plan | Upscaler model | Decoder pieces (latent px, high / low part) | 5 s 512x768 clip x2, M5 Max 64 GB |
|---|---|---|---|
| full (Fastest) | bf16 | one tile / 16384 | 490 s, MLX peak 6.3 GB |
| lean (Less memory) | 8-bit (52 dB vs bf16) | one tile / 16384 | same speed, ~5.4 GB (estimate from stage peaks) |
| tight (Least memory) | 8-bit | 1024 / 2048 (decode ~1.6x slower) | 663 s, MLX peak 5.1 GB |

Measured with MLX capped at 17 / 9 / 7 GB (how much a 24-32 / 16 GB Mac could give): no run went over its cap and
swap did not grow (16 / 24 / 32 GB are emulated this way; only the 64 GB Mac is real). A 1 s clip peaks at 5.3 GB
(full) / 3.6 GB (tight). Lean and tight differ from full only by the 8-bit model (near identical). The app shows the plan, the time and the
peak for the chosen clip in New request, and the expert choices (plan, decode order, attention, precision) under
Advanced.

## Upscale after (any image or video request)

`params.upscale: "2x"` (or `"4x"`) on a Z-Image, H3-Image, Wan, FastH3 ... request queues a second request for the
installed upscaler with the first one's output once it is done (`result.upscale_job`, the second request's
`params.upscale_of`). `upscale_model`, `upscale_creativity` and `upscale_params` (passed through) tune it. The app
shows it as **Upscale after** in New request > Advanced.

## Licence

MIT (Kandinsky Lab), code and weights; ImageSR's VAE is FLUX.1-schnell's (Apache-2.0). See the NOTICE.md files in
both family folders. Weights are downloaded, never shipped.
