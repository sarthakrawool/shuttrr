# MiniMax H3 Singularity V2 Ref2VA

This is a local conversion of the pruned WAS MiniMax H3 Singularity V2 checkpoint,
installed and usable on the 64 GB Mac Studio M5 Max. It is catalogued as `local_only`
and `coming_soon` because no public downloadable package exists; this worktree does not
publish a package or alter a running engine's configuration.

## Inference contract

The final contract is
[`examples/singularity-v2-ref2va.contract.json`](../examples/singularity-v2-ref2va.contract.json).
It specifies ordered-reference, target-only Ref2VA conditioning, dense attention, video
and audio scheduler shifts of 12 and 3, and four DMD nodes `[1000, 700, 400, 150]`.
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

The final contract has also been live-verified on the installed build (job
`9f85cf86f973`) at 320×320, 22 frames, seed 1941: 24.3 s and a peak MLX allocation of
23,846,458,814 bytes (about 22.2 GiB). It uses ordered-reference, target-only Ref2VA,
dense attention and joint audio. Sparse VSA is invalid for this pruned checkpoint
because it has no `attn.to_gate_compress` weights.

The before/after contract benchmark was generated in an isolated engine; its
measurements, output paths, and clip validation are recorded in
[`examples/singularity-v2-ref2va.contract.md`](../examples/singularity-v2-ref2va.contract.md).
The warm rerun was faster in this single comparison, but peak MLX memory was
unchanged, so no memory reduction is established.
