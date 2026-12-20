# MiniMax H3 Singularity V2 Ref2VA

This is a local conversion of the pruned WAS MiniMax H3 Singularity V2 checkpoint,
installed and usable on the 64 GB Mac Studio M5 Max. It is catalogued as `local_only`
and `coming_soon` because no public downloadable package exists; this worktree does not
publish a package or alter a running engine's configuration.

## Four-step setup

Install the [LightX2V Ref2VA v0.1 adapter](https://huggingface.co/lightx2v/Minimax-h3-Turbo/blob/main/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors)
as `loras/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors` inside the converted model directory.
SHA-256 is `9e642fc8749c74f8da5e2382877ab5c7aa37b9a73b7fd0d6d457bd1b3cb1ae99`.
The pruned checkpoint needs this separate adapter for the four-step preset.
Omitting `loras` loads it at strength 1. An explicit list replaces the default, including
an empty list for a baseline. Look for 312 modules in job notes. Other step counts do
not auto-load this adapter. Legacy builds use the corrected grid in memory.

## Inference contract

The final contract is
[`examples/singularity-v2-ref2va.contract.json`](../examples/singularity-v2-ref2va.contract.json).
It specifies ordered-reference, target-only Ref2VA conditioning, dense attention, video
and audio scheduler shifts of 12 and 3, and four DMD nodes `[1000, 750, 500, 250]`.
The checkpoint is pruned and lacks `attn.to_gate_compress.weight`, so the sparse VSA
path is not valid for this build. The converter rejects a contract that selects sparse
attention or changes the final four-forward schedule.

## Local conversion

The converter takes the WAS ConvRot safetensors checkpoint and an existing FastH3 build
for shared text encoder, tokenizer, vision, VAE and license assets. It unrotates each
source matrix and repacks the transformer as MLX affine int8, group size 64. Conversion
is offline and does not edit Shuttrr configuration, but it does use MLX/GPU resources.

Example (paths are local to the machine; this command has not been run as part of static
integration):

```sh
python -m shutter.families.fasth3.convert_singularity \
  --src ~/.shutter/models/MiniMax-H3-Singularity-V2-Ref2VA-Convrot-Int8/Minimax-h3_Singularity_ref2va_v2_pruned_int8_convrot_r2.safetensors \
  --base ~/.shutter/models/FastH3-8-Step-V2-MLX-8bit \
  --contract examples/singularity-v2-ref2va.contract.json \
  --out ~/models/MiniMax-H3-Singularity-V2-Ref2VA-MLX-8bit
```

To register an already-converted build in another local config, copy
[`examples/singularity-v2-ref2va.config.json`](../examples/singularity-v2-ref2va.config.json)
and change its absolute model directory. The catalog entry deliberately has no files and
cannot be downloaded; the installed local copy is not a public package.

## Validation status

The corrected grid and adapter ran in job `758ecb247cc3` at 576×1024, 124 frames,
seed 318, with the 2× decoder. Job notes reported 312 modules at strength 1.

The following measurements predate the schedule correction (job
`9f85cf86f973`) at 320×320, 22 frames, seed 1941: 24.3 s and a peak MLX allocation of
23,846,458,814 bytes (about 22.2 GiB). It uses ordered-reference, target-only Ref2VA,
dense attention and joint audio. Sparse VSA is invalid for this pruned checkpoint
because it has no `attn.to_gate_compress` weights.

The before/after contract benchmark was generated in an isolated engine; its
measurements, output paths, and clip validation are recorded in
[`examples/singularity-v2-ref2va.contract.md`](../examples/singularity-v2-ref2va.contract.md).
The warm rerun was faster in this single comparison, but peak MLX memory was
unchanged, so no memory reduction is established.
