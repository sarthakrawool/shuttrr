# Qwen-Image-2.1 (text to image, and editing with reference pictures)

Model: [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1). Shuttrr downloads the mflux-community
4-bit MLX conversion ([mflux-community/qwen-image-2-1-mflux-q4](https://huggingface.co/mflux-community/qwen-image-2-1-mflux-q4),
10.6 GB, pinned to revision `b6c0fc76350650482d13aea89b316c28cd487f7f`, every one of its 21 files checked by size
and SHA-256). Catalog id `qwen-image-2.1-q4`.

The conversion is MLX affine 4-bit across the Qwen3-VL text encoder, the DiT and the VAE. Shuttrr runs it with
**stock mflux 0.24.0** as a subprocess; no model code is vendored.

Code: `shutter/adapters/qwenimage21.py` (adapter), `shutter/core/pinned_files.py` (`QWEN_IMG21_Q4`),
`shutter/core/catalog.py` (catalog entry), `shutter/core/request_options.py` (sizes and limits).

## Licence

The weights, the conversion and the pictures they make are under the **Qwen Research License Agreement**
([LICENSE](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)): **non-commercial research and evaluation
only**. Commercial use (for example Shuttrr output sold through RestoreBunny) needs a separate licence from Qwen
(model-business@notice.qwencloud.com). Sharing the weights or derivatives requires passing on the licence, marking
changed files and keeping Qwen's attribution. The catalog entry carries this as `licence` plus a `licence_note`, so
the download asks for it first.

## Install

1. Download the model from **Download a Model** (the catalog row above), or with
   `huggingface-cli download mflux-community/qwen-image-2-1-mflux-q4 --revision b6c0fc76350650482d13aea89b316c28cd487f7f
   --local-dir ~/.shutter/models/Qwen-Image-2.1-mflux-q4`. Verify: 21 files, 10,638,928,735 bytes in total.
2. Install the CLI once: `uv tool install --upgrade mflux==0.24.0` (or `uv tool install --upgrade mflux` once 0.24
   or newer is current). The adapter finds `mflux-generate-qwen-2.1` and `mflux-generate-qwen-2.1-edit` on `PATH`,
   in `~/.local/bin`, or next to the engine's Python. Options `t2i_bin` / `edit_bin` (or env
   `MFLUX_QWEN21_T2I` / `MFLUX_QWEN21_EDIT`) point at them explicitly.
3. In `config.json`:

```json
{"models": {"qwen-image-2.1-q4": {
  "adapter": "qwen-image-21",
  "dir": "~/.shutter/models/Qwen-Image-2.1-mflux-q4"}}}
```

## Request

`POST /v1/jobs` with `model`, `prompt`, `width` / `height` (multiples of **32**; 256..2048, default 1024x1024),
`steps` (default 40), `guidance` (default 1: Qwen-Image-2.1 is CFG-free at guidance 1, and above 1 runs twice per
step), `seed`, and either no picture (text to image) or reference pictures. The adapter maps the two modes to mflux:

| Request | mflux command |
| --- | --- |
| text to image | `mflux-generate-qwen-2.1` |
| one or more reference pictures | `mflux-generate-qwen-2.1-edit --image-paths ...` |

Give reference pictures as `inputs.image`, `inputs.image_2`, ... in order, or as `params.images`. **`image_1` (that
is, `inputs.image`) is the edit target**; the rest are ordered references for a person's face, a product or a
style. Up to 10 pictures. Output is kept at the shape of the last reference unless `width` / `height` are given.
Output PNGs are 8-bit RGBA (transparent output is kept when the model makes it).

Params:

| Param | Default | What it does |
| --- | --- | --- |
| `images` | | extra references after `inputs.image`, `inputs.image_2`, ... |
| `count` | 1 | pictures per request (1..4), seeds seed, seed + 1, ...; one model load |
| `low_ram` | `true` | mflux `--low-ram`: free the text encoder after the prompt is read, tile the VAE decode |
| `vae_tiling` | follows `low_ram` | `--vae-tiling` when `low_ram` is off |
| `output_resolution` | 1024 | edit mode's pixel budget for the references and the automatic output size |
| `use_kv_cache` | `true` | reuse the text/reference prefix attention across steps (`--no-use-kv-cache` to turn off) |
| `mask_image` | | inpaint mask over the first reference (white = repaint) |
| `strength` | 1.0 | edit strength in `(0, 1]` |
| `cache_limit_gb` | | MLX buffer cache cap, passed as `--mlx-cache-limit-gb` |

`negative_prompt` is used only with `guidance > 1`. More pictures sit next to the output as `_seed_<n>` files, all
listed in `result.outputs`. `GET /v1/models/qwen-image-2.1-q4/request-options` gives the sizes, limits, references
and an estimate (kind `"image"`).

## Measured runs

Mac Studio M5 Max (Mac17,14; 40 GPU cores, 64 GB, macOS 27.2, MLX 0.32.5), mflux 0.24.0, through the Shuttrr engine
with `--low-ram`, 40 steps, guidance 1:

| Request | Size | Wall time | Seconds/step | MLX peak |
| --- | --- | --- | --- | --- |
| Text to image, “a red fox sitting in fresh snow at sunrise, soft light”, seed 42 | 1024x1024 | 57.4 s | 1.44 | 6.1 GB |
| Edit of that picture, “put a small knitted blue scarf around the fox's neck; keep its face and fur exactly”, seed 7 | 1024x1024 | 78.4 s | 1.96 | 10.1 GB |

Both runs completed without swap growth or memory-pressure events (the engine's watchdog recorded
`max_pressure: normal`, `swap_growth_max_bytes: 0`). The whole-process footprint was not recorded, so the catalog
entry carries the measured MLX peak only and its fit classification stays an estimate; the time estimate (about
57 s at 1024x1024) is from the text-to-image run, and an edit is roughly 20 s more.

Test pictures in this repository: `docs/assets/qwen-image-2.1-t2i-1024.png` and
`docs/assets/qwen-image-2.1-edit-1024.png` (the edit keeps the fox's face and fur and adds the scarf).

### Notes

- **Sizes are multiples of 32**, not 16: mflux's Qwen-Image-2.1 patch grid rejects anything else. The request
  options list only 32-divisible sides.
- **Guidance 1 is the fast path.** Qwen-Image-2.1 is CFG-free there; a guidance above 1 doubles the work per step
  and makes `negative_prompt` take effect.
- **Low RAM is the default.** `low_ram: false` keeps the text encoder resident (faster prompt reading, more
  memory); the measured peaks above are all with `--low-ram`.
- **One model load per request.** `count` seeds run in one mflux call, so extra pictures in a request are nearly
  free compared with separate requests.
