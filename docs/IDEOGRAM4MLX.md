# Ideogram 4.6 MLX — architecture, sizes, and measured reference

This document is the architecture inventory behind the MLX port. The module contract is
[`IDEOGRAM4MLX-API.md`](IDEOGRAM4MLX-API.md); when this file and the vendored torch
disagree, the torch code in `shutter/families/ideogram/vendor/ideogram4/` wins. Everything
here comes from those sources and the safetensors headers, plus the measured torch reference and MLX
runs in §9.

The model is a 9.3B-parameter (9.28B) flow-matching diffusion transformer with an 8.14B
Qwen3-VL text checkpoint (7.57B language model executed) and a Flux2 convolutional VAE.
The port ships one build, `Ideogram-4.6-MLX-8bit`: the DiT is affine 8-bit (group 64), the
text encoder and VAE are bf16 pass-through. §1 gives the bf16 source sizes and §2.5 gives
the build's part sizes. Inference is CFG-free: one transformer call per step, 12 steps, no
negative prompt, no guidance batch.

```
prompt ──tokenizer──► 44 ids ──Qwen3-VL LM──► 13 taps ──concat──► (T, 53248)
                                                          │
                              project_llm (norm + 53248→4608)
                                                          ▼
refs ──snap 32──► VAE enc ──norm + 4×4 patchify──► (R, 512)   (T, 4608)
                                                          │
                 pack [text][refs][noise] ──► (1, L=T+R+N, 128)
                                                          │
                         34 DiT blocks, 12 Euler steps ────┤
                                                          ▼
                                            z (1, N, 128) ──VAE dec──► RGB
```

## 1. What is on disk

Weights live outside the repository at `/Users/sarthakrawool/Models/ideogram-4.6-dev`, in
diffusers layout. Sizes below are tensor payload bytes from the safetensors headers; file
sizes include the JSON header and padding. These are the bf16 source weights as downloaded;
§2.5 gives the parts of the one build the port actually loads.

| part | file(s) | tensor bytes | GiB | notes |
|---|---|---:|---:|---|
| DiT | `transformer/diffusion_pytorch_model-0000{1,2}-of-00002.safetensors` | 18,563,323,136 | 17.29 | 529 tensors |
| text encoder | `text_encoder/model.safetensors` | 16,289,587,680 | 15.17 | 749 tensors; 1.07 GiB is an unused visual tower |
| VAE | `vae/diffusion_pytorch_model.safetensors` | 168,093,262 | 0.157 | 251 tensors |
| magic prompt LoRA | `magic_prompt_lora/adapter_model.safetensors` + `lm_head.safetensors` | 2,924,462,080 | 2.72 | optional, not used by this port |
| **total** | | **37,945,466,158** | **35.34** | ~35 GiB, exactly as the existing torch port describes |

Only `language_model.*` tensors are executed from the text file: that subset is
**15,136,811,008 B (14.10 GiB)**, 398 tensors. The `visual.*` tower (1,152,776,672 B:
27 blocks 822,933,216; deepstack 240,755,712; merger 80,238,080; pos_embed 5,308,416;
patch_embed 3,541,248) is never run — this model uses the text tower only and pre-encodes
reference images through the VAE, not through Qwen's vision encoder.

## 2. Component inventory

### 2.1 DiT

`transformer/config.json`:

| field | value |
|---|---|
| `in_channels` / output channels | 128 |
| `ref_in_channels` | 512 |
| `llm_features_dim` | 53248 = 4096 × 13 taps |
| width `emb_dim` (implicit, `attention_head_dim × heads`) | 4608 |
| `num_attention_heads` × `attention_head_dim` | 18 × 256 |
| `num_layers` | 34 |
| `intermediate_size` | 12288 |
| `adaln_dim` | 512 |
| `norm_eps` (block RMSNorm) | 1e-5 |
| `rope_theta` | 5,000,000 |
| `mrope_section` | (24, 20, 20) |

Top-level tensors, 592,383,232 B total:

| tensor | shape | bytes |
|---|---|---:|
| `llm_cond_proj.weight/bias` | 4608×53248 + 4608 | 490,742,784 |
| `t_embedding.mlp_in.*` | 4608×4608 + 4608 | 42,476,544 |
| `t_embedding.mlp_out.*` | 4608×4608 + 4608 | 42,476,544 |
| `final_layer.linear.*` | 128×4608 + 128 | 1,179,904 |
| `final_layer.adaln_modulation.*` | 4608×512 + 4608 | 4,727,808 |
| `adaln_proj.*` | 512×4608 + 512 | 4,719,616 |
| `ref_latent_proj.*` | 4608×512 + 4608 | 4,727,808 |
| `input_proj.*` | 4608×128 + 4608 | 1,188,864 |
| `llm_cond_norm.weight` | 53248 | 106,496 |
| `embed_image_indicator.weight` | 2×4608 | 18,432 |
| `reference_latent_indicator.weight` | 2×4608 | 18,432 |
| `t_embedding` subtotal | | 84,953,088 |
| `final_layer` subtotal (norm has no weights) | | 5,907,712 |

One block is **528,557,056 B**; 34 blocks are 17,970,939,904 B.

| block tensor | shape | bytes |
|---|---|---:|
| `attention.qkv` | 13824×4608 (q,k,v fused) | 127,401,984 |
| `attention.o` | 4608×4608 | 42,467,328 |
| `feed_forward.w1` | 12288×4608 | 113,246,208 |
| `feed_forward.w3` | 12288×4608 | 113,246,208 |
| `feed_forward.w2` | 4608×12288 | 113,246,208 |
| `adaln_modulation` | 18432×512 + 18432 | 18,911,232 |
| `attention_norm1/2`, `ffn_norm1/2` | 4608 each | 9,216 × 4 = 36,864 |
| `attention.norm_q`, `attention.norm_k` | 256 each | 512 × 2 = 1,024 |
| **total** | | **528,557,056** |

### 2.2 Text encoder

`text_encoder/config.json` is Qwen3-VL-8B. Only the text config is used:

| field | value |
|---|---|
| hidden size | 4096 |
| layers | 36 |
| attention | 32 q heads / 8 kv heads, head_dim 128 |
| MLP | 12288, SwiGLU |
| vocab | 151936 |
| RMSNorm eps | 1e-6 |
| RoPE theta | 5,000,000 |
| max positions | 262144 (the pipeline caps prompts at 2048 tokens) |

Per-block payload is **385,892,864 B**:

| block tensor | shape | bytes |
|---|---|---:|
| `self_attn.q_proj` | 4096×4096 | 33,554,432 |
| `self_attn.k_proj` | 1024×4096 | 8,388,608 |
| `self_attn.v_proj` | 1024×4096 | 8,388,608 |
| `self_attn.o_proj` | 4096×4096 | 33,554,432 |
| `self_attn.q_norm`, `k_norm` | 128 each | 256 + 256 |
| `mlp.gate_proj`, `up_proj` | 12288×4096 each | 100,663,296 each |
| `mlp.down_proj` | 4096×12288 | 100,663,296 |
| `input_layernorm`, `post_attention_layernorm` | 4096 each | 8,192 each |

Totals: embedding 1,244,659,712 B, 36 × 385,892,864 = 13,892,143,104 B, final norm 8,192 B,
**15,136,811,008 B**. There is no LM head in the checkpoint: the last hidden states are not
projected to vocabulary, so the 151936×4096 output projection is absent (the file's tensor
set is embed + layers + norm). `tie_word_embeddings` is false.

### 2.3 VAE

Flux2 KL VAE, 8× spatial compression, 32 latent channels, 64 encoder output channels
(mean ‖ logvar). `vae/config.json`: base channels 128, channel multipliers
(1, 2, 4, 4), two ResNet blocks per level, one mid attention block, 32 groups, SiLU.

| group | bytes |
|---|---:|
| `encoder` | 68,843,392 |
| — `down_blocks` | 47,254,272 |
| — `mid_block` | 20,989,952 |
| — `conv_in` / `conv_out` / `norm_out` | 7,168 / 589,952 / 2,048 |
| `quant_conv` | 8,320 |
| `decoder` | 99,238,406 |
| — `up_blocks` | 77,945,088 (33,049,600 + 33,049,600 + 9,710,592 + 2,135,296) |
| — `mid_block` | 20,989,952 |
| — `conv_in` / `conv_out` / `norm_out` | 295,936 / 6,918 / 512 |
| `post_quant_conv` | 2,112 |
| `bn` running stats | 1,032 |
| **total** | **168,093,262** |

For `PartSize`, the encode side is encoder + `quant_conv` = **68,851,712 B**, the decode
side is decoder + `post_quant_conv` = **99,240,518 B**.

The file uses diffusers key names (`encoder.down_blocks.0.resnets.1.conv1`,
`decoder.up_blocks.3...`, `mid_block.attentions.0.to_q`, ...). `autoencoder.py` rewrites
them to the reference module's names (`encoder.down.0.block.1...`, `decoder.up.0...` with
the up-block index reversed, `mid.attn_1.q`, `nin_shortcut`, `norm_out`). The MLX loader
must apply the same mapping; only `decoder.up_blocks` is index-reversed.

### 2.4 Optional extras

- **Magic prompt** is a Qwen3-VL-8B LoRA text-side prompt rewriter (r=128, alpha=32, F32
  adapter, plus a separate 151936×4096 BF16 `lm_head`). It is optional and the reference
  run uses `--no-magic-prompt`; the MLX port does not need it. Its 2.72 GiB is not in any
  memory estimate below.
- **Snapback** is post-processing with **no weights**: `diff_snapback` compares the decoded
  edit with the first reference, keeps pixels below a difference threshold (15), and
  feathers the changed regions (blur 8, feather 60). It runs after decode and resize. The
  capture uses `--no-snapback`; the port may add it later without touching the model.

### 2.5 The build's part sizes

The one build is `Ideogram-4.6-MLX-8bit`. Only the denoiser is quantized: MLX affine
8-bit, group 64. The text encoder and VAE are the released bf16 tensors, hard-linked; there
is no 4-bit build. Every `nn.Linear` weight in the DiT is an int8-packed U32 matrix plus
bf16 scales and biases (280 matrices: 8 per block × 34 blocks, plus 8 shell linears). The
1-D norms/biases and the two 2×4608 image-indicator tables stay bf16, as does the text
tower's own token embedding. One quantized matrix costs `N + 4·ceil(N/64)` payload bytes;
one DiT block is 280,830,976 B and the 34 blocks are 9,548,253,184 B.

| part | dtype | build bytes | GiB | composition |
|---|---|---:|---:|---|
| DiT | 8-bit g64 | 9,863,165,630 | 9.19 | 34 blocks 9,548,364,938 + shell 314,800,692 (file bytes; payload 9,863,050,496) |
| text encoder LM | bf16 | 15,136,811,008 | 14.10 | embedding 1,244,659,712 + 36 blocks × 385,892,864 + final norm 8,192 |
| vision tower | bf16, never loaded | 1,152,776,672 | 1.07 | 27 blocks + deepstack + merger + position/patch embeddings |
| VAE encode side | bf16 | 68,851,712 | 0.064 | `encoder.*` 68,843,392 + `quant_conv` 8,320 |
| VAE decode side | bf16 | 99,240,518 | 0.092 | `decoder.*` 99,238,406 + `post_quant_conv` 2,112 |
| **four loaded parts** | | **25,168,068,868** | **23.44** | encoder and decoder never coexist |

The values come from the `parts` table in the build manifest (`ideogram4mlx.json`, format
`shutter-ideogram4mlx-1`), which is what `PartSize` should consume; the VAE rows add the
quant conv that each stage loads (`bn`'s 1,032 B is shared and omitted). The transformer
bytes are safetensors file sizes; the 115,134 B of headers is not loaded, so the payload is
9,863,050,496 (9.186 GiB). The text values are tensor payloads. The checkpoint holds
8,144,793,840 parameters (16,289,587,680 B bf16) including a 0.58B visual tower; the build's
text part is the 7,568,405,504-parameter language model, and the visual tower is never
loaded.

## 3. DiT forward

The model's public call takes four packed tensors and three integer tensors:

```python
out = model(llm_features=..., x=..., ref_latents=..., t=...,
            position_ids=..., segment_ids=..., indicator=...)
```

All three token streams have sequence length `L`. Masks come from `indicator`:

| indicator | meaning |
|---:|---|
| `-1` | sequence padding; masked out of attention by `segment_ids` |
| `2` | output image (noise) token |
| `3` | LLM text token |
| `5` | reference latent token |

### 3.1 Packing and input projections

`llm_features` is `(B,L,53248)` and non-zero only at indicator-3 slots; `x` is
`(B,L,128)` and non-zero only at indicator-2 slots; `ref_latents` is `(B,L,512)` and
non-zero only at indicator-5 slots. Each stream is masked, projected, and summed:

```
x_h   = input_proj(x * mask_img) * mask_img                 # 128 → 4608
r_h   = ref_latent_proj(ref_latents * mask_ref) * mask_ref  # 512 → 4608
t_h   = llm_cond_proj(llm_cond_norm(llm_features * mask_llm)) * mask_llm
h     = x_h + r_h + t_h
h    += embed_image_indicator(mask_img)          # Embedding(2, 4608), index 0/1
h    += reference_latent_indicator(mask_ref)     # Embedding(2, 4608)
```

`llm_cond_norm` is RMSNorm over 53248 with eps 1e-6 and a learned 53248 weight. The
projection is per token, which is why `project_llm` can be hoisted out of the step loop
(see the API doc). At 44 text tokens the raw feature tensor is only 9.4 MB; at a full
2048-token prompt it is 436 MB, so the hoist matters mostly for long prompts.

### 3.2 Time conditioning

`t` is a scalar (or per-token) flow time in `[0,1]`. `t_embedding` computes

```
scaled = 1e4 * (t - 0) / (1 - 0)
half   = 2304
freq   = exp(arange(half) * -(log(1e4) / (half - 1)))
emb    = cat(sin(scaled * freq), cos(scaled * freq))        # 4608, fp32
emb    = silu(mlp_in(cast(emb, bf16)))                      # 4608
c      = mlp_out(emb)                                       # 4608
adaln  = silu(adaln_proj(c))                                # 512, shape (B,1,512)
```

`adaln` stays `(B,1,512)`; every block projects it to its own modulation vector. There is
no per-token time embedding in this model.

### 3.3 Block

For each of 34 blocks, with `x` of shape `(B,L,4608)`:

```
mod = adaln_modulation(adaln)                  # (B,1,18432)
scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, -1)
gate_msa = tanh(gate_msa)
gate_mlp = tanh(gate_mlp)
scale_msa = 1 + scale_msa
scale_mlp = 1 + scale_mlp

attn = attention(attention_norm1(x) * scale_msa)
x = x + gate_msa * attention_norm2(attn)

ff = feed_forward(ffn_norm1(x) * scale_mlp)
x = x + gate_mlp * ffn_norm2(ff)
```

The four 4608-wide norms are RMSNorm with eps 1e-5 and learned weight. The FFN is
`w2(silu(w1(x)) * w3(x))` with no bias and 12288 hidden.

### 3.4 Attention

```
qkv = qkv(x)                                  # 4608 → 13824, no bias
q, k, v = qkv.view(B, L, 3, 18, 256).unbind(2)
q = norm_q(q); k = norm_k(k)                  # RMSNorm over 256, eps 1e-5
q, k = mrope(q, k, cos, sin)                  # (B,18,L,256)
mask = (segment_ids[:,:,None] == segment_ids[:,None,:])[:,None]   # (B,1,L,L) bool
out = sdpa(q, k, v, mask)                     # True = attend
out = out.transpose(1,2).reshape(B,L,4608)
return o(out)
```

For a single sample every real token has `segment_id = 1`, so the mask is all `True`.
Padding (`segment_id = -1`) is excluded. MLX's bool mask follows the same convention;
the additive form is also accepted, with `0` for attend and `-inf` for masked. SDPA's
`scale` argument is required as a keyword and should be `1/sqrt(256) = 1/16`.

### 3.5 MRoPE

`position_ids` is `(B,L,3)` of `(t,h,w)` integers. The rotary embedding uses 128
frequencies:

```
inv_freq[i] = 1 / 5e6 ** (2i / 256),  i = 0..127
freqs[a]    = position_ids[..., a, None] * inv_freq[None,None,:]   # a = t,h,w
freqs_t     = freqs[t].clone()
freqs_t[..., 1::3 up to 24*3] = freqs[h][..., 1::3 up to 24*3]
freqs_t[..., 2::3 up to 20*3] = freqs[w][..., 2::3 up to 20*3]
emb = cat(freqs_t, freqs_t, dim=-1)           # 256
cos, sin = cos(emb), sin(emb)
```

Concretely, H overwrites frequency indices `1, 4, 7, ..., 70` (24 values) and W overwrites
`2, 5, 8, ..., 59` (20 values); the rest keep the temporal position. Because the second
half is a duplicate of the first, `cos[..., :128] == cos[..., 128:]` and likewise for
`sin`; the goldens check this. `rotate_half` splits the head dimension into two halves
(`[-x2, x1]`), not interleaved pairs, so the duplicate half is the rotated half.

Positions:

- text token `i`: `(i, i, i)`
- reference tokens: each image's grid starts one position past the previous block; see §5
- output image token `(h,w)` in an `gh × gw` grid: `(0, h, w) + 65536`
  (`IMAGE_POSITION_OFFSET`)

### 3.6 Final layer

```
x = LayerNorm(x, eps=1e-6, no affine)
scale = 1 + final_layer.adaln_modulation(silu(c))     # 4608
out = final_layer.linear(x * scale)                    # 4608 → 128
return out.float()
```

Only the output-image rows are meaningful; the reference returns the whole sequence in
float32 and the sampler slices `[:, cond_len:]`.

## 4. Text path

### 4.1 Tokenization

The reference builds the chat string by hand, with no tokenizer chat template:

```python
text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
if add_generation_prompt:                  # add_generation_prompt = not reference_images
  text += "<|im_start|>assistant\n"
encoded = self.text_tokenizer(text, return_tensors="pt", add_special_tokens=False)
```

So `<|im_start|>assistant\n` is appended **only when there are no reference images**. It
calls the Qwen tokenizer with `add_special_tokens=False`, then rejects more than
`max_text_tokens = 2048` tokens. For a single sample there is no left padding: the text
prefix is first in the packed sequence, and the model is causal, so the reference's batch
padding does not change the text rows.

### 4.2 Taps and layout

Run the 36-layer text tower and capture the hidden state **after** layers

```
(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
```

Each is `(B,L,4096)`. The reference is `torch.stack(selected, dim=0)` →
`(13,B,L,4096)`, then `permute(1,2,3,0)` → `(B,L,4096,13)`, then
`reshape(B,L,53248)`. So the layout is
**hidden-major, tap-minor**: feature index `h*13 + k` is tap `k` of hidden unit `h`.
`llm_cond_norm` sees all 53248 values together, so this order is part of the weights'
contract and cannot be changed. The pipeline casts the concatenation to float32 and masks
non-text positions to zero.

The capture's text_features golden has shape `(44, 53248)` in this layout; the projected
golden is `(44, 4608)`.

## 5. Reference path

### 5.1 Sizes

Reference images are resized to multiples of **32 px** (`ae_scale_factor 8 ×
reference_patch_size 4`), not 16. The rule is in `_snap_reference_size`:

```
scale = min(1, sqrt(4096² / (w*h)))
new_w = max(32, int(w*scale) // 32 * 32)
new_h = max(32, int(h*scale) // 32 * 32)
```

`max_reference_pixels = 4096² = 16,777,216`. Resize is bicubic when the size changed. Each
snapped reference must then satisfy: both sides in 256..8192, at most 16 MP, aspect at
most 6:1, and the whole prompt's references at most **20,480 tokens**. The Shuttrr
protocol caps a request at **8 references**. These are errors, not silent downscales.

If the request gives no output size but has references, the output size is the first
reference's **original** size snapped to 32 px; the decoded image is resized back to the
first reference's exact original size afterwards, so snapback lines up.

### 5.2 Encode, normalise, patchify

For each snapped image:

1. RGB uint8 → float32 `x/127.5 - 1`, `(1,3,H,W)`.
2. VAE encoder → 64 channels; keep the first 32 (mean). Still unnormalised, `(1,32,h,w)`
   with `h=H/8`, `w=W/8`.
3. Normalise with the 128 latent-stat values. `LATENT_SHIFT`/`LATENT_SCALE` are stored as
   `(2,2,32)`; reshape to `(32,2,2)` and repeat over the latent grid:
   `z = (z - shift.repeat(tiles)) / scale.repeat(tiles)`.
4. Patchify with `reference_patch_size = 4`:
   `z.view(1,32,gh,4,gw,4).permute(0,2,4,3,5,1).reshape(gh*gw, 512)`.
   One token covers 4×4 latent pixels = **32×32 image pixels**, and its 512 values are
   `(patch row, patch col, channel)` with channel fastest.

`grid_h = h // 4`, `grid_w = w // 4`.

The capture used two references from
`.../2026-12-08-the-last-print-fl2va/refs/`:

| image | original | snapped | grid | tokens |
|---|---|---|---|---|
| `mara_sheet.png` | 2048×1024 | 2048×1024 | 32×64 | 2048 |
| `prop_restored.png` | 896×1152 | 896×1152 | 36×28 | 1008 |

Total reference tokens `R = 3056`.

### 5.3 Positions

`_reference_position_ids` reproduces Qwen-VL mRoPE over a
`[vision_start, image tokens] * num_images` run:

```
next_start = 0
for each (gh, gw):
    offset = next_start + 1
    positions = (0, h, w) + offset for h in 0..gh-1, w in 0..gw-1
    next_start = offset + max(gh, gw)
positions = positions - min(positions) + start_position
```

The first reference token therefore lands at `(T, T, T)` after the text run, and each
later reference starts one position past the previous block (the extra slot is the
vision-start token). With `T=44`, the second image's first token starts at
`44 + max(32,64) + 1 = 109` in the shifted frame, and the global translation makes the
first token exactly 44.

### 5.4 Packed layout

For one sample, with no left padding:

```
[left pad = 0][text T][reference R][image N]
L = T + R + N = cond_len + N
```

`segment_ids` is 1 for all real tokens and `-1` for padding. `indicator` is 3, 5, 2 for
the three blocks. The capture's counts at 704×1280:

| quantity | value |
|---|---:|
| text tokens `T` | 44 |
| reference tokens `R` | 3056 |
| image tokens `N = 80×44` | 3520 |
| `cond_len` | 3100 |
| `L` | 6620 |

The packed tensor is `(1,6620,128)`; the LLM conditioning is `(1,6620,53248)` before
projection (705 MB bf16) and `(1,6620,4608)` after (61 MB bf16). That difference is why
the API projects once per prompt and scatters the result, rather than carrying raw
features through 12 steps.

## 6. Sampling

`V4_6_TURBO_12` is the only preset: 12 steps, `mu=1.25`, `std=2.25`, `alpha=0.25`,
CFG-free.

### 6.1 Schedule

The reference computes this on the CPU in float64 because MPS has no float64:

```
x     = linspace(0, 1, steps+1, dtype=float32).double()
mean  = mu + alpha * log((height*width) / (512*512))
y     = mean + std * ndtri(x)
t_    = 1 - expit(y)
t_min = 1/(1+exp(0.5 * 18))       # logsnr_max 18
t_max = 1/(1+exp(0.5 * -15))      # logsnr_min -15
ts    = clamp(t_, t_min, t_max)
```

The clamp is `[1/(1+e^9), 1/(1+e^-7.5)] = [0.00012339458, 0.9994472265]`. `ts` descends
from `t_max` to `t_min`; `t=0` is the noise end and `t=1` the clean end. The capture's
observed 13-value schedule is in the golden manifest; at 704×1280 it is:

```
0.9994472265, 0.8253539205, 0.6497663856, 0.4897303879,
0.3567381799, 0.2525190115, 0.1738352627, 0.1158685014,
0.0739306062, 0.0440960154, 0.0233077779, 0.0092813531,
0.00012339458
```

### 6.2 Euler step

Each latent is fp32 `(1,N,128)`. For step `i` from 11 down to 0:

```
t = ts[i+1]        # smaller: noisier end of the interval
s = ts[i]          # larger: cleaner end
v = model(..., t)  # velocity, fp32
z = z + v * (s - t)
```

The first call uses `t=0.0001234, s=0.009281`; the last uses `t=0.82535,
s=0.9994472`. The model therefore integrates from the noise end (`t≈0`) to the clean
end (`t≈1`).
The update is applied to all output-image rows; `z` is never renormalised. There is no
CFG, no per-step noise, and no scheduler state beyond the 13-value vector.

`z0` is sampled once with `torch.randn` on MPS using a `torch.Generator` seeded with
`seed`; its exact bytes are device-specific. The golden keeps `z0` in
`arrays/z0.npy` and a parity run injects it through `latents0` rather than expecting MLX to
reproduce torch's RNG.

## 7. VAE decode

The sampler's `z` is in **normalised** latent space. Decode is the exact inverse of the
reference encode normalisation, followed by unpatchify:

```
z = z * LATENT_SCALE + LATENT_SHIFT              # (N,128) → (gh,gw,2,2,32)
z = z.view(B, gh, gw, 2, 2, 32)
z = z.permute(0, 5, 1, 3, 2, 4)                  # (B,32,2gh,2gw)
z = z.reshape(B, 32, 2*gh, 2*gw)
z = decoder(z.to(bf16))
x = clamp(z.float(), -1, 1)
x = round((x + 1) * 127.5).to(uint8)
x = x.permute(0,2,3,1)                           # HWC
```

`LATENT_SCALE`/`LATENT_SHIFT` are the same 128 values as the encode side, reshaped
`(2,2,32) → (32,2,2)` and tiled over the grid; `scale` multiplies, `shift` adds. Do not
feed the pre-scale tensor to the decoder: the golden's `decoder_in` is
`z*scale+shift`, while `predecode_z` is the sampler output. At 704×1280 the decoder input
is `(32,160,88)` and the output is `(3,1280,704)` before the HWC/uint8 conversion.

The decoder is convolutional with two ResNet blocks per level, SiLU, GroupNorm(32), and a
mid-block self-attention. Its attention is quadratic in latent pixels; the reference
chunks queries at 1024 tokens by default (`SHUTTER_IDEOGRAM_ATTENTION_CHUNK`, `0` disables)
so the score workspace stays bounded. Chunking is mathematically the same softmax but can
change the last bits; the MLX implementation should use the same chunk size when comparing
against the decoder goldens, or accept a slightly larger tolerance.

## 8. Memory model

`shutter/core/parts.py` describes a run as stages (`encode`, `image`, `denoise`, `decode`)
with a rung that decides which weights stay resident and how many denoiser blocks are
streamed. The numbers below use the build's part sizes in §2.5 and the format:

```python
parts = [
    PartSize("dit",     "denoiser",     9_863_165_630, n_blocks=34, block=280_834_263),
    PartSize("text",    "text_encoder", 15_136_811_008, n_blocks=36, block=385_892_864,
             embed=1_244_659_712),
    PartSize("vae_enc", "image_encoder",   68_851_712),
    PartSize("vae_dec", "decoder",         99_240_518),
]
```

`dit` and `text` are the manifest's `parts` values; the VAE entries are the stage sizes
from §2.4 (`encoder` + `quant_conv`, `decoder` + `post_quant_conv`). `estimate()` always
adds `BASE_BYTES = 1.2 GiB` for Python, MLX and small buffers. The text encoder is costed
as `embed + one block` (1.52 GiB) because it streams one block at a time; the decoder is
only counted in the decode stage; resident/split keep the denoiser through decode,
staged/streamed free it. Working-memory needs used here are **derived, not measured**:

```python
StageNeeds(
    encode = int(0.75 * GiB),   # text activations, one block at a time
    image  = int(2.0  * GiB),   # VAE encoder activations
    denoise= int(4.5  * GiB),   # 6620×4608 bf16 + attention workspace, one step
    decode = int(1.5  * GiB),   # VAE decoder at 704×1280
    carried= 96 * MiB,          # latents + projected text; measured payload 66.5 MiB
)
```

Estimated process peaks, GiB:

| rung | encode | image | denoise | decode | peak | kept warm after |
|---|---:|---:|---:|---:|---:|---:|
| `resident` | 12.65 | 12.54 | **14.98** | 12.07 | 14.98 | 9.19 |
| `split` | 3.47 | 3.36 | **14.98** | 12.07 | 14.98 | 9.19 |
| `staged` | 3.47 | 3.36 | **14.98** | 2.89 | 14.98 | 0 |
| `stream_wide` (8 blocks) | 3.47 | 3.36 | **8.18** | 2.89 | 8.18 | 0 |
| `stream_tight` (2 blocks) | 3.47 | 3.36 | **6.61** | 2.89 | 6.61 | 0 |

Fit, comparing the peak with ~87.5% of physical RAM as MLX's recommended working set on
this machine (measured 56 GiB at 64 GB total). These peaks are derived from the part sizes
and the `StageNeeds` above. The measured `resident` MLX peak at 704×1280 with two
references is **18.418 GiB** (`mx.get_peak_memory()`, §9.2), ~3.4 GiB above the derived
14.98 GiB, so treat the table as a lower-bound model rather than a measurement:

| rung | 64 GB (~56 GiB) | 32 GB (~28 GiB) | 24 GB (~21 GiB) |
|---|---|---|---|
| resident / split / staged | yes, ~41 GiB headroom derived | yes, ~13 GiB headroom derived | yes, ~6 GiB headroom derived — verify |
| stream_wide | yes | yes | yes, ~13 GiB headroom |
| stream_tight | yes | yes | yes, ~14 GiB headroom |

The 64 GB row is the target machine. By this formula every rung fits 24 GB, but the
resident peak leaves only ~6 GiB there, so treat 24 GB as streaming-first until measured.
`resident`'s derived 14.98 GiB is dominated by the 9.19 GiB of DiT weights and the 4.5 GiB
one-step workspace; the measured 18.418 GiB shows the one-step workspace is larger than
the 4.5 GiB guess. The streaming rung's 8.18/6.61 GiB assumes the loader can evict a block
before loading the next; that policy belongs to `weights.py` (worker B), not to this
document.

## 9. Measured reference run

The torch reference was run once, under the GPU lock, with:

- prompt: `A woman with curly hair in a blue jacket stands on a sunlit porch holding a
  baby wrapped in a white blanket, photographed on 50mm film, soft window light, fine
  grain.`
- references: `mara_sheet.png` and `prop_restored.png` (the two images in §5.2)
- 704×1280, seed 1234, 12 steps, `--no-magic-prompt --no-snapback`
- torch 2.15.0, transformers 5.26.0, Python 3.12.16, MPS, bf16

The successful run took **118.9 s** total:

| phase | seconds |
|---|---:|
| load all three models | 25.9 (transformer 14.0, text 6.1, VAE 5.5) |
| reference encode | 4.72 |
| text encode | 9.02 |
| 12 sampler steps | 78.40 (min 6.34, max 6.76, ≈6.53 each) |
| VAE decode | 0.289 |
| other / setup | ~0.6 |

The script's sampling-only wall clock was 93.0 s. MPS driver-allocated peaks, sampled by
a background poller:

| phase | peak GiB |
|---|---:|
| load | 33.22 |
| text encode | **41.82** |
| sampling | 21.85 |
| decode | 23.67 |

**These are not MLX estimates.** The torch pipeline loaded text, DiT and VAE together
(31.54 GiB of used weights) and ran the text encoder over the full packed sequence
`L=6620` (left-padded to the conditioning length), which is why text encoding peaks at
41.82 GiB. The MLX design encodes only the 44 real text rows, loads text → references →
DiT in order, and frees each stage; its peak should be much closer to the §8 table. The
41.82 GiB number is useful as a ceiling on what the reference process did, not as a
target.

`driver_allocated_memory()` is the torch allocator's driver reservation, not
`phys_footprint`; use `mx.get_peak_memory()` for MLX and report the API name.

### 9.1 Goldens

`tests/ideogram4mlx/goldens/ref2_704x1280_seed1234/` is a capture of **73 files, 881,165,581 B
(840 MiB)**, recorded in full by `manifest.json` (format `ideogram4mlx-goldens-1`): prompt,
seed, schedule, counts, references, per-file shapes/dtypes/bytes and SHA-256.

In git since 0.4.5 it is **68 tracked files: 67 data files (149,045,773 B, ~142 MiB) plus
`manifest.json` (23,365 B)**. The six full DiT block dumps `block_00_{in,out}.npy`,
`block_16_{in,out}.npy` and `block_33_{in,out}.npy` are 122,019,968 B each
(732,119,808 B in total, ~698 MiB) — over GitHub's 100 MiB per-file limit and too large for
a repo without LFS — so they were removed from git tracking before the 0.4.5 merge commit.
They remain in the local working tree on the machine with the capture; the whole
`tests/ideogram4mlx/goldens/` directory is now in `.gitignore`. Each removed file's size
and SHA-256 is listed in [`../tests/ideogram4mlx/REMOVED_GOLDENS.md`](../tests/ideogram4mlx/REMOVED_GOLDENS.md).

The arrays are float32 `.npy` (bf16 has no numpy dtype; fp32 keeps the comparison exact):

| group | contents |
|---|---|
| noise / steps | `z0`, `step_XX_z_in`, `step_XX_v`, `step_XX_z_out` for all 12 steps, `z_final` |
| time / adaln | `t_embedding`, `adaln_mod`, `adaln_input` |
| text | `text_token_ids` (44,), `text_features` (44,53248), `text_llm_normed`, `text_llm_projected` (44,4608) |
| references | `ref_00_moments` (64,128,256), `ref_01_moments` (64,144,112), `ref_tokens` (3056,512), `ref_grids.json`, `ref_position_ids` (3056,3) |
| packed | `packed_token_ids`, `packed_position_ids`, `packed_segment_ids`, `packed_indicator`, `packed_ref_latents` |
| RoPE | `rope_cos`, `rope_sin` |
| DiT dumps | `block_00_in/out`, `block_16_in/out`, `block_33_in/out`, each `(1,6620,4608)` — the six removed from git (still in `manifest.json`) |
| summaries | `block_summaries.json`, 408 entries (12 steps × 34 blocks), stats + SHA-256 prefixes over the image-token rows |
| decode | `predecode_z` (3520,128), `decoder_in` (32,160,88), `decoder_out` (3,1280,704), `output` (1280,704,3) uint8 |

The six full block dumps dominate the size: each is 1×6620×4608 fp32 = 122 MB, so
732 MB in total, with the step latents, text features and ref moments making up most of
the rest. Every block and step still has a compact summary, so a mismatch can be localised
without storing all 34×12 activations.

### Restoring the six removed arrays

The six arrays are published alongside the weights in the build repository
<https://huggingface.co/SarthakRawool/Ideogram-4.6-MLX-8bit> under
`goldens/ref2_704x1280_seed1234/arrays/` (the upload of that folder is handled separately
from the weights upload; the weights themselves are not needed to download the goldens).
Restore them into the local ignored golden directory:

```sh
huggingface-cli download SarthakRawool/Ideogram-4.6-MLX-8bit \
  goldens/ref2_704x1280_seed1234/arrays/block_00_in.npy \
  goldens/ref2_704x1280_seed1234/arrays/block_00_out.npy \
  goldens/ref2_704x1280_seed1234/arrays/block_16_in.npy \
  goldens/ref2_704x1280_seed1234/arrays/block_16_out.npy \
  goldens/ref2_704x1280_seed1234/arrays/block_33_in.npy \
  goldens/ref2_704x1280_seed1234/arrays/block_33_out.npy \
  --local-dir /tmp/ideogram-goldens
cp /tmp/ideogram-goldens/goldens/ref2_704x1280_seed1234/arrays/block_*.npy \
  tests/ideogram4mlx/goldens/ref2_704x1280_seed1234/arrays/
```

Check each restored file against the size and SHA-256 in
`tests/ideogram4mlx/REMOVED_GOLDENS.md` (or the matching entry in `manifest.json`). The
tests look in `tests/ideogram4mlx/goldens/ref2_704x1280_seed1234` by default; set
`IDEOGRAM4MLX_GOLDENS` to use a copy elsewhere. Without `block_00_out.npy`,
`tests/ideogram4mlx/test_model.py::test_block_zero_matches_torch_golden` skips with a
clear reason; the sampler goldens (`step_XX_*`, `schedule.npy`, `step_meta.json`) and
block summaries remain tracked, so those tests run without restoring the six arrays.

`scripts/ideogram4mlx_sweep.py` is the end-to-end parity/timing sweep against the full
capture; it needs the restored block arrays for its block parity check. For a single
tensor, save the MLX result as `.npy` and compare it with the matching golden;
`manifest.json` gives every name, shape and SHA-256. One line, with `step_00_v.npy`
(3520×128 fp32) as the example:

```sh
.venv/bin/python -c 'import numpy as np,sys; r=np.load(sys.argv[1]); a=np.load(sys.argv[2]); assert a.shape==r.shape; print(np.abs(a.astype("float32")-r).max())' \
  tests/ideogram4mlx/goldens/ref2_704x1280_seed1234/arrays/step_00_v.npy OUR_STEP_00_V.npy
```

Start by reporting the max absolute error; bf16 MLX kernels will not be bit-identical to
torch. `block_summaries.json` localises a bad block: each of its 408 entries has the step,
block, stats and a SHA-256 prefix over the image-token rows.

Verified properties of the goldens (all checked when the capture was written):

- `z0 == step_00_z_in`, each `step_XX_z_out == step_(XX+1)_z_in`, `z_final ==
  step_11_z_out`, and each `z_out = z_in + velocity*(s-t)` exactly.
- `decoder_out` -> uint8 conversion is exact; `output` is HWC.
- RoPE duplicate halves are bit-identical and unit-norm; MRoPE indices follow §3.5.
- Packed indicators are exactly `{2:3520, 3:44, 5:3056}`, all segment ids are 1.
- Reference tokens reconstruct bit-exactly from `ref_XX_moments[:32]` with the
  `shift/scale` reshape and the 4×4 patchify above (max diff 0.0), and the packed
  reference latents/positions match.
- `decoder_in` reconstructs exactly from `predecode_z` via `z*scale+shift` and the
  unpatchify, including the bf16 rounding.

### 9.2 MLX run

The shipped `Ideogram-4.6-MLX-8bit` build was run at the same golden prompt, references,
704×1280, seed 1234 and 12 steps, through the resident memory step (`resident` keeps the
whole 8-bit transformer in memory):

| build | size | timing | MLX peak |
|---|---|---|---:|
| `Ideogram-4.6-MLX-8bit`, 704×1280 with two reference pictures | same prompt as §9 | **55.34 s** resident | **18.418 GiB** (`mx.get_peak_memory()`) |

The streaming rungs were also compared with the resident path at **1536×992**: all rungs
produced **byte-identical** outputs. Per-rung timing and peak memory at that size, and
torch-vs-MLX elementwise errors, are what `scripts/ideogram4mlx_sweep.py` records when run
with the restored block goldens; the numbers above are the measured points recorded for
this release.

## 10. Open items

Everything below is unverified or belongs to another worker; do not treat the derived
numbers as measured:

- **[CHECK] streaming-rung memory and speed.** The resident path is measured (§9.2: 55.34 s,
  18.418 GiB peak at 704×1280 with references); the streamed rungs are byte-identical at
  1536×992 but their per-rung time and peak are not recorded here. The §8 streaming peaks
  remain `estimate()` formulas with derived `StageNeeds`. The adapter currently enables
  only `resident` (`ENABLED_RUNGS`), so the other rungs stay declared until measured.
- **[CHECK] numerical tolerances.** bf16 SDPA, RMSNorm and the fused projections can
  differ from torch in the last bits. The goldens are fp32 copies of bf16 tensors; start
  with an elementwise tolerance and tighten after the first parity run. The VAE's chunked
  attention may need a larger decode tolerance than the DiT. The block-0 test uses
  `max |delta| <= 0.07` and `mean |delta| <= 1e-4`.
- **[CHECK] MLX noise.** MLX's RNG will not reproduce torch's `z0`. The pipeline accepts
  `latents0`; a parity run must inject the golden. End-to-end MLX images will differ
  from torch for the same seed unless the sampler is fed the same noise.
- **[CHECK] tokenizer.** The port reads `tokenizer/tokenizer.json` directly (no
  `tokenizers` dependency) and builds the chat template in `text_encoder.py`. The
  token-id golden (44 ids) is checked by the opt-in `test_text_encoder.py` test; confirm
  it on the build machine with `IDEOGRAM46_GOLDENS` set.
- **[CHECK] 32 GB and 24 GB claims.** The fit table assumes MLX's recommended working set
  scales to 87.5% of RAM and ignores other apps and the OS. Verify on the target machines.
- **Streaming policy.** `weights.py` must decide block eviction, prefetch and the
  `mx.eval` boundary that lets a block be freed. The §8 stream rows assume 8 or 2 blocks
  resident plus the non-block DiT tensors (315 MB), but do not prescribe the loader.
- **Magic prompt and snapback** are out of scope for the first port. Magic prompt would
  add the 2.72 GiB adapter + LM head and a second text pass; snapback is weightless image
  post-processing and can be added after decode parity.
