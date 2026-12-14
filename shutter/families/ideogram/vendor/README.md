# Vendored Ideogram 4.6 inference code

Source: `ideogram-ai/Ideogram-4.6-dev-code` (Apache-2.0, see `IDEOGRAM4-LICENSE.md`),
commit `fc2bfce479b662ba3e314f35d54929fec4289ce1`.

`ideogram4/` is a copy of the upstream `src/ideogram4/` package. Changes for Shuttrr, all
inference-path only (no weights are stored here):

- `autoencoder.py`: exact query-chunked self-attention in the VAE decoder's `AttnBlock`
  (`ATTENTION_CHUNK_TOKENS`, default 1024; `SHUTTER_IDEOGRAM_ATTENTION_CHUNK` overrides;
  0 restores the original path). This bounds the decoder's quadratic score matrix, which
  caused the 1536x2048 MPS OOM.
- `pipeline_ideogram4_6.py`: `free_text_encoder`, `release_sampling_modules`, `num_images`
  and `on_progress`; releases the text tower after prompt encoding and the sampling
  modules before decoding, samples several images from one load, and reports stages.
- `scheduler.py` already contains the required MPS fix (the schedule is computed in
  float64 on CPU).

The model weights are a separate, gated, Non-Commercial download and are not part of this
repository. See `docs/IDEOGRAM.md` in the Shuttrr checkout.
