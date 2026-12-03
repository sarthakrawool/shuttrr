# MiniMax-H3-Image (text to image)

Model: [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image): a 20B diffusion transformer
(the "pruned" layout: the 13B AdaLN timestep path replaced by a sampled curve), conditioned on 50 layers of a
Qwen3-VL-32B text encoder, with a ViT image VAE. Six steps, no guidance.

**Licence: MiniMax-H3-Image Community License Agreement.** Not Apache/MIT. It does not cover the US, the EU, the UK
or South Korea (§I.5); commercial use is allowed below USD 1M annual revenue and not for hosted services without a
separate licence (§IV.1); a commercial UI must show "MiniMax-H3-Image" (§IV.2); outputs may not be used to improve
other models (§V.3). Redistributed weights need the licence text, a NOTICE file and a "modified" note (§III).
**Not in the catalog**: offering it to Shuttrr users is a decision for the project owner.

Code: `shutter/adapters/h3image.py` (adapter, registry id `h3-image`), `shutter/families/h3image/` (model code
adapted from minimax-h3-mlx, Apache-2.0, checked against stable-diffusion.cpp; converter; pipeline). See its
NOTICE.md.

## Build the model folder (no download)

From the files stable-diffusion.cpp uses (ComfyUI / leejet GGUFs):

    python -m shutter.families.h3image.convert \
        --dit minimax_h3_image_pruned-Q8_0.gguf \
        --te qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
        --vae minimax_h3_image_vae_fp16.safetensors --tokenizer <Qwen tokenizer folder> \
        --out ~/.shutter/models/MiniMax-H3-Image-Shuttrr

`--dit -` / `--te -` read a GGUF from stdin (`ssh host cat file.gguf | python -m ...`), so the source never has to
be on this disk. Mappings (exact up to the scales rounded to bfloat16):

| Source | Shuttrr build |
| --- | --- |
| Q8_0 (DiT) | MLX 8-bit group 32: value q -> q + 128, scale d, bias -128 d |
| BF16 matrices the release kept at 16 bits | BF16 |
| Q4_K (text encoder) | MLX 4-bit group 32: scale d * sc, bias -dmin * m (each Q4_K 32-group is affine) |
| Q6_K (text encoder v_proj / down_proj) | MLX 8-bit group 32 (re-quantized; Q6_K groups are 16 wide) |
| token embedding BF16 | BF16, only the prompt's rows are read |

The original bf16 text encoder (MiniMax-H3's `text_encoder/`, HF safetensors) also works: `--te <folder>`
(`--te-bits 4|8`). Writes use F_NOCACHE so a 40 GB conversion does not push other apps to swap.

Register it:

    "models": {"minimax-h3-image": {"adapter": "h3-image", "dir": "~/.shutter/models/MiniMax-H3-Image-Shuttrr",
                                    "name": "MiniMax-H3-Image"}}

## Request

`POST /v1/jobs` with `model`, `prompt`, `width` / `height` (multiples of 32, 256..4096 (16 MP), default 2048x2048 (4 MP)), `seed`.
Params: `count` (1..8), `style` (`"3d-animated"`), `mode` / `efficiency` / `rung`. `steps`, `guidance` and
`negative_prompt` are not used (the model runs its own 6 steps, CFG 1); a note in the result says so. The seed gives
the same starting noise as `sd-cli --rng cpu` (PyTorch's CPU generator).

## Cleaner texture (on by default for text to image)

Plain text to image often settles early on grainy, crusty fine texture (skin, fur, stone). `texture_fix` (default on;
`false` = the plain six Euler steps, same as `sd-cli`) runs two fixes ported from ComfyUI-H3-Image-EasyFix
(`shutter/families/h3image/easyfix.py`, Apache-2.0): steering on step 0 (the image rows' mean after blocks 25-44 moved
the way an empty picture in the prompt would move it, `texture_steer` 0.7) and re-noise steps (`texture_plan`
`"SSRRRS"`: steps 2-4 re-noise their prediction of the finished image with fresh noise, `texture_noise` 0.95; S steps
use `texture_sampler` `"euler_ancestral"`). Still six forwards: same time and memory. Edits with reference pictures
are not changed. The result has `texture_fix` (settings used) and `steer_check` (the measured projection before each
shift vs the table's value; blocks 25-26 match within 0.5 % on the 8-bit build).

## Picture decoder: Smooth VAE (default) or the original

New installs fetch **Ostris's decoder fine-tune** (huggingface.co/ostris/ostris_h3_image_vae, same MiniMax-H3-Image
licence) instead of MiniMax's `vae/`: calmer fine detail, cleaner small text and faces. The encoder is unchanged, so
latents and reference pictures are the same; only the decode differs. Shuttrr reads just the decoder's byte ranges
(0.81 of the 1.17 GB file) from Ostris's page at a pinned revision, checks each against a pinned sha256 and converts it
into `vae_smooth/` (`shutter/families/h3image/smoothvae.py`; `--from-file` converts a local copy). Nothing is
re-hosted.

* Setting: the model's Defaults sheet, "Picture decoder (VAE)", or `PUT /v1/models/<id>/vae {"vae": "smooth" |
  "original"}`. Saved as the model option `vae`; it is not one of the request defaults, so "Reset to this Mac's
  defaults" leaves it. A decoder that is not on disk is downloaded then (only that part: 0.81 GB either way); both
  stay once fetched, switching between them fetches nothing.
* Per request: param `vae`. Without it the option decides; if that decoder is not on disk the other one is used and
  a note says so. Results carry `vae` and `latents_sha256` (same seed and prompt = same latents with either decoder).
* Installs from before 0.3.8 have `vae/`: the Models list offers "New: the Smooth VAE (0.8 GB)" with a Download
  button; until it is fetched, pictures keep using the original.
* The 256 px tiled decode (64 px overlap) applies to both decoders (same `VAE.decode`).

## Memory steps (all give the same image, bit for bit)

| Step | What is in memory while it denoises |
| --- | --- |
| resident, split | the whole DiT (~22 GB at 8-bit), kept warm between requests |
| staged | the whole DiT, freed before the decode |
| stream_wide / stream_tight | the 50-block stack read from the SSD, 8 / 2 blocks (0.43 GB each) at a time, plus ~1 GB |

The prompt encoder always runs one layer at a time (~0.37 GB); the VAE decoder (0.8 GB float16) runs in float32.
On Macs under 24 GB Fast mode uses stream_tight. Measured numbers: `shutter-ref/sync/h3-image/REPORT.md` in the
workspace.

### Big pictures (up to 4096x4096, 16 MP)

The decoder works one 256 px tile at a time, so its memory barely grows with the size; the denoiser's activations do
(~0.4 MB a token up to 8192 tokens, ~0.26 MB after; 4096x4096 = 16384 image tokens). Engine estimates at 4096x4096:
resident ~27.5 GiB, stream_wide ~10.6 GiB, stream_tight ~8.2 GiB. Measured on a 64 GB Mac Studio (2026-11-29,
resident): 28.59 GB (26.6 GiB) peak, 6 steps x ~25 s, 165-181 s a picture, no swap growth. A Mac that cannot give the
lowest step's memory waits with "it needs X GB, but macOS can give only Y GB right now" instead of starting (and
swapping); the request sheet's estimate says the same before it is sent. On a 16 GB Mac 4096 runs only at stream_tight
with almost every other app closed.

## Not done yet

- reference pictures (`<Picture N>` editing): needs the Qwen3-VL vision tower and the VAE encoder
- LoRAs
- a catalog entry / Hugging Face build (licence decision first)
