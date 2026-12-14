# Third-party notices for `shutter/families/ideogram4mlx`

## The model weights are not Shuttrr's

The Ideogram 4.6 dev checkpoint and every conversion of it in this family are governed by the
**Ideogram Non-Commercial Model Agreement** (last updated December 9, 2026), shipped with the
release as `model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL` and published at
<https://huggingface.co/ideogram-ai/Ideogram-4.6-dev>.

In short, as the agreement and the release README state: non-commercial use is allowed;
commercial use is allowed only for you and your affiliates together under US$1M annual revenue;
offering the model to others as an API or hosting service needs a separate agreement with
Ideogram; the agreement also covers what you may do with generated images. Read the agreement
before using a build. The weights are gated and private; Shuttrr does not redistribute them.
The converter in this folder writes local builds only.

The release's **code** (the reference implementation this converter's tensor names and
architecture were read from) is Apache-2.0, see
`shutter/families/ideogram/vendor/IDEOGRAM4-LICENSE.md` and
<https://github.com/ideogram-oss/ideogram4.6>.

The release bundles a stock **Qwen3-VL-8B-Instruct** text encoder and an
**AutoencoderKLFlux2** VAE. They are stored and copied here unmodified, as shipped in the
Ideogram release; consult their own model cards and the Ideogram agreement for their terms.

## Shuttrr code in this folder

`weights.py`, `convert.py`, `NOTICE.md`,
`scripts/convert_ideogram4mlx.py` and `tests/ideogram4mlx/test_convert.py` are Shuttrr code,
MIT-licensed like the rest of this repository.

## Delivered build

The artifact produced for this work is only **`Ideogram-4.6-MLX-8bit`**: attention and FFN
weights at 8-bit affine group 64, per-block and final modulation plus the shell embedders and
input/output projections also 8-bit, and norms, biases and the two indicator embeddings bf16.
The converter still has `--precision 4bit` and `--precision bf16` code paths for experiments,
but no 4-bit or bf16 build is shipped: the final instruction is one 8-bit build, checked
against the released bf16 tensors instead of against a second bf16 copy in this layout.

## What the converter changes

| Change | Detail |
|---|---|
| Format | PyTorch/diffusers bf16 safetensors -> MLX safetensors. Tensor values are not reordered or transposed; a bf16 build is bit-for-bit the release. |
| Names | Kept exactly as stored, including diffusers' separate `attention.to_q`/`to_k`/`to_v`/`to_out.0` and the `layers.N.` block prefix. No renaming, no fused QKV. |
| Sharding | One file per transformer block (`block-000.safetensors` … `block-033.safetensors`) plus `shell.safetensors`, with one `model.safetensors.index.json`. The block pattern is declared as `^(?:layers)\.(\d+)\.`. |
| Quantisation | Attention and FFN `Linear` weights are 8-bit affine group 64 in the default build and 4-bit affine group 64 in the 4-bit build. Per-block and final modulation, the shell embedders and input/output projections stay 8-bit; norms, biases and the two indicator embeddings stay bf16. |
| Pass-through | Text encoder and VAE are hard-linked bf16 copies of the release. Only the denoiser is quantised. |
| Magic-prompt LoRA | **Not merged.** It is a PEFT adapter on the text encoder used only to rewrite prompts when magic prompt is on; the reference inference path used here runs `--no-magic-prompt`, and the image model's weights are unaffected. |
| Metadata | `ideogram4mlx.json` records parts, block count, per-block bytes, dtypes, quantisation, source, licence and measured round-trip/checks. `roundtrip.json` and `checks.json` hold the full per-tensor results. |
