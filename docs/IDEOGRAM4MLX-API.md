# Ideogram 4.6 MLX — module API

The contract the MLX family implements against. Shapes are the reference's, not a
convenience layer: when this document and the vendored torch disagree, the torch wins and
this file is wrong. Architecture background (why these tensors exist) is in
[`IDEOGRAM4MLX.md`](IDEOGRAM4MLX.md).

Modules, one owner each:

| module | owns |
|---|---|
| `shutter/families/ideogram4mlx/text_encoder.py` | `text_encode` |
| `shutter/families/ideogram4mlx/vae.py` | `vae_encode`, `vae_decode`, latent shift/scale |
| `shutter/families/ideogram4mlx/conditioning.py` | `preprocess_references`, `pack_conditioning` |
| `shutter/families/ideogram4mlx/model.py`, `blocks.py` | `Transformer.forward` |
| `shutter/families/ideogram4mlx/sampler.py` | `timesteps`, `denoise_step` |
| `shutter/families/ideogram4mlx/pipeline.py` | `run` |
| `shutter/families/ideogram4mlx/weights.py` | loading (worker B) |

Axes: `B` batch, `L` packed sequence, `T` text tokens, `R` reference tokens, `N` output
image tokens, `D=4608` DiT width, `C=128` DiT channels, `Cr=512` reference channels,
`F=53248` text feature width, `H=18` heads, `Dh=256` head dim.

The one build is 8-bit only in the DiT: its Linear weights are MLX affine 8-bit (group 64)
with bf16 scales/biases, while the norms and the two image-indicator tables stay bf16. The
text tower (including its token embedding) and the whole VAE are the released bf16 tensors.
DiT activations are bf16, its output fp32. Sampler latents are fp32 throughout. Text
features are fp32. VAE runs bf16 except its latent normalisation, which is fp32. MLX has no
float64: anything the reference does in float64 (the noise schedule) is computed once on the
CPU in numpy float64 and cast to fp32 before it reaches MLX.

## text_encode

```python
@dataclass(frozen=True)
class TextConditioning:
    token_ids: np.ndarray   # (T,) int32
    features: mx.array      # (T, F=53248) float32

def text_encode(prompt: str, *, token_ids: Optional[np.ndarray] = None) -> TextConditioning
```

* Tokenizer: `tokenizer/tokenizer.json` from the weights repo (Qwen2 BPE). Tokenise the
  string `"<|im_start|>user\n{prompt}<|im_end|>\n"`, adding `"<|im_start|>assistant\n"` **only
  when there are no reference images** (the reference passes
  `add_generation_prompt=not images`). No BOS/EOS beyond those literal tokens;
  `add_special_tokens=False`. Reject `T > 2048`.
* Encoder: Qwen3-VL text tower only — 36 layers, hidden 4096, 32 q / 8 kv heads, head_dim
  128, MLP 12288 SwiGLU, RMSNorm eps 1e-6, q/k per-head RMSNorm, RoPE theta 5e6, vocab
  151936, **causal**. No visual tower, no lm_head.
* Taps: hidden state **after** layers `(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)`
  (13 taps), each `(T, 4096)` bf16. Stack on a new **last** axis and flatten:
  `mx.stack(taps, axis=-1).reshape(T, 53248)`, then cast fp32. The layout is therefore
  **hidden-major, tap-minor**: `features[t, h*13 + k]` is tap `k` of hidden unit `h`. This
  ordering feeds `llm_cond_norm` (RMSNorm over 53248), so it is not cosmetic.
* One prompt per call. The reference left-pads a batch before the encoder; do not: with one
  sample the text prefix is causally independent of the later reference slots.
* `mx.eval(features)` before returning, and again nothing else — the caller may free the
  tower immediately after.

## vae_encode / vae_decode

```python
def vae_encode(pixels: mx.array) -> mx.array   # (B,3,H,W) float32 in [-1,1] -> (B,32,H/8,W/8) fp32
def vae_decode(latents: mx.array) -> np.ndarray  # (B,32,H/8,W/8) fp32 -> (B,H,W,3) uint8 RGB
```

* Flux2 KL VAE, 8× down/up, 32 latent channels. The encoder emits 64 channels
  (mean ‖ logvar); keep the first 32 (mean). Weights bf16.
* Both functions speak **normalised** latents: `vae_encode` subtracts and divides by the
  per-2×2-patch `LATENT_SHIFT`/`LATENT_SCALE` (128 values, fp32, `latent_norm.py`), treating
  channels as `view(2,2,32)` permuted to `(32,2,2)` and tiled over the grid;
  `vae_decode` is its exact inverse (`z * scale + shift`) before the decoder. This is the
  silent colour-shift trap: fix the convention here once.
* Input `pixels` is the already-resized image, `uint8/127.5 - 1` in the reference; do the
  same conversion, but as an `mx.array` so the first conv does not round twice.
* Decode ends with `clamp(-1,1)`, `(x+1)*127.5`, `round`, uint8, HWC. No spatial tiling;
  the only chunking is the decoder mid-block attention (1024 queries).
* `mx.eval` the encoder moments before slicing; `mx.eval` the final uint8 image (after
  `.astype(mx.uint8)`) before converting with `np.array`.

## preprocess_references

```python
@dataclass(frozen=True)
class ReferenceConditioning:
    tokens: mx.array                    # (R, 512) fp32, all images concatenated in order
    grids: tuple[tuple[int, int], ...]  # per image (grid_h, grid_w) of 4x4 latent patches
    position_ids: np.ndarray            # (R, 3) int32, already anchored on the text run
    snapped_sizes: tuple[tuple[int, int], ...]  # per image (width, height) after snapping
    num_tokens: int

def preprocess_references(
    images: Sequence[np.ndarray],       # HxWx3 uint8 RGB, in caller order
    *,
    start_position: int,                # = T, the first position after the text tokens
) -> ReferenceConditioning
```

Rules, all from `pipeline_ideogram4_6.py` / `protocol.py`; no other module may re-do them:

1. Convert each image to RGB.
2. Snap each side to a multiple of **32 px** (`ae_scale_factor 8 × reference_patch_size 4`):
   `scale = min(1, sqrt(4096² / (w*h)))`, `new = max(32, int(side*scale)//32*32)`. Resize with
   bicubic if it changed. A side under 256 px or over 8192 px, more than 4096² pixels, an
   aspect over 6:1, or more than **20 480 reference tokens in total** is an error, not a
   resize-down.
3. `vae_encode` the snapped image, giving `(1,32,h,w)` normalised. Latents are 4×4-patchified
   to `(grid_h*grid_w, 512)`: `view(1,32,gh,4,gw,4).transpose(0,2,4,3,5,1).reshape(...)`,
   i.e. (patch row, patch col, channel) fastest-last.
4. Concatenate images in caller order. Image 0 is first.
5. Positions, exactly like `_reference_position_ids`: for each image, `offset` starts at 1
   for the first image and advances by `max(grid_h, grid_w) + 1` per image (the extra slot is
   the vision-start token); positions are `(0, h, w) + offset` over the grid; finally
   subtract the global minimum (1) and add `start_position`. So the first reference token
   sits at `(T, T, T)`. The text runs `(i, i, i)` from 0.
6. `mx.eval(tokens)`. Extra references cost exactly `(w/32)*(h/32)` tokens each (2048 and
   1008 for the two capture pictures), all appended to the one quadratic self-attention
   sequence.

## project_llm / pack_conditioning

```python
def project_llm(features: mx.array) -> mx.array   # (T,53248) fp32 -> (T,4608) bf16

@dataclass(frozen=True)
class PackedConditioning:
    llm_features: mx.array   # (1, L, 4608) bf16, non-zero only at LLM token slots
    ref_latents: mx.array    # (1, L, 512)  bf16, non-zero only at reference slots
    position_ids: mx.array   # (1, L, 3) int32
    segment_ids: mx.array    # (1, L) int32, 1 for real tokens, -1 for padding
    indicator: mx.array      # (1, L) int32; 3 LLM, 5 reference, 2 output image, -1 pad
    cond_len: int            # T + R
    grid_h: int              # output image token grid
    grid_w: int

def pack_conditioning(
    llm_features: mx.array,             # (T, 4608) bf16, from project_llm
    refs: Optional[ReferenceConditioning],
    height: int,
    width: int,
) -> PackedConditioning
```

`project_llm` runs the DiT's top-level `llm_cond_norm` (RMSNorm, eps 1e-6, over 53248) and
`llm_cond_proj` (53248→4608) once per prompt, in bf16, exactly as the reference's forward
does. Projecting before packing is exact — the ops are per token and zero rows stay zero —
and it shrinks the dense conditioning from 705 MB to 61 MB at 6620 tokens. Do **not** carry
the raw `(1,L,53248)` tensor into the step loop. `mx.eval` the projection.

Layout `[text][references][image tokens]`, no left padding for one sample. `L = cond_len + N`.
Text positions `(i,i,i)`; reference positions as above; image positions `(0,h,w) + 65536`
(`IMAGE_POSITION_OFFSET`). `llm_features` is the projected text features scattered at the
text slots and zero elsewhere; `ref_latents` is `refs.tokens` at the reference slots and zero
elsewhere. Output token grid: `grid_h = height // 16`, `grid_w = width // 16`; reject a side
that is not a multiple of 16, or outside 256..8192 px / 4096² px / 6:1. `mx.eval` all six
arrays.

## timesteps

```python
def timesteps(height: int, width: int, steps: int = 12,
              mu: float = 1.25, std: float = 2.25, alpha: float = 0.25) -> np.ndarray
# (steps+1,) float32
```

CPU, numpy float64: take `x = np.linspace(0, 1, steps+1, dtype=np.float32)` (the reference
builds the intervals in fp32, then widens), `mean = mu + alpha*log((h*w)/512²)`,
`t = 1 - expit(mean + std*ndtri(x))`, clamped to `[1/(1+exp(9)), 1/(1+exp(-7.5))]` (the
reference's logsnr −15/18 limits), cast fp32. `ndtri` is the inverse normal CDF
(`statistics.NormalDist().inv_cdf`); compare against the golden step values. This is the
`V4_6_TURBO_12` preset; default 12 steps, CFG-free. Keep the returned array on the CPU; each
step takes Python floats. `ts` descends from ~1 (clean end) to ~1e-4 (noise end). Step `i`
(11 down to 0) uses `t = ts[i+1]`, `s = ts[i]` (`t < s`), so the first call is at the noisy
end and the last lands at the clean end.

## denoise_step

```python
def denoise_step(
    model,                          # Transformer (weights resident or streamed)
    z: mx.array,                    # (1, N, 128) fp32
    t: float, s: float,             # schedule values, t < s (t noise end, s clean end)
    cond: PackedConditioning,
) -> mx.array                        # (1, N, 128) fp32, z + v*(s-t)
```

One transformer pass, no loop and no guidance (the model is guidance-distilled; there is no
negative prompt and no CFG batching). Build the packed input as
`x = concatenate([zeros(1, cond_len, 128), z], axis=1)` **every step** — the conditioning
prefix is recreated, never carried. Call `model(llm_features=cond.llm_features, x,
ref_latents=cond.ref_latents, t, position_ids=..., segment_ids=..., indicator=...)` and keep
`out[:, cond_len:]`. `t` is a scalar broadcast to `(1,)`. The transformer returns fp32; the
update is fp32.

`mx.eval(z_new)` at the end of every step: without it the lazy graph grows across all 12
steps and holds every intermediate. If streaming, the block loader evicts after the last
block's eval.

## pipeline.run

```python
def run(
    prompt: str,
    *,
    height: Optional[int] = None,
    width: Optional[int] = None,
    references: Sequence[np.ndarray] = (),   # HxWx3 uint8 RGB
    seed: int = 0,
    steps: int = 12,
    mu: float = 1.25, std: float = 2.25, alpha: float = 0.25,
    latents0: Optional[mx.array] = None,     # parity: inject z0 instead of sampling it
    count: int = 1,
) -> list[np.ndarray]                        # count × (H,W,3) uint8 RGB
```

Order: validate sizes (`check_sizes` rules), `text_encode`, free the text tower, encode
references (VAE encoder then free it), sample, `mx.eval` final latent, free the DiT, decode,
optional snapback/resize. With no explicit size and references, the output size is the first
reference's **original** size snapped to 32 px, and each result is resized back to that
original size. `seed + i` per image. MLX noise will not reproduce torch's `z0`; the golden
manifest stores the exact `z0` and a parity run passes it via `latents0`.

`mx.eval` points in `run`, and nowhere else:

| point | why |
|---|---|
| after `text_encode` | drop the 14.1 GiB text tower before the DiT loads |
| after reference tokens | drop the VAE encoder before sampling |
| after each `denoise_step` | bound the lazy graph to one step |
| after the final latent | before freeing the DiT and starting decode |
| after decode | before `np.array`, free the decoder |

Call `mx.clear_cache()` after freeing each tower; on a 64 GB machine the load order is
text → references → DiT so no two big towers overlap.
