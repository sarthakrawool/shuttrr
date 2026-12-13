# Singularity V2 Ref2VA inference contract — final

This is the DMD contract for the ordinary single-head checkpoint (one native video
head and one native audio head). It uses the established Ref2VA ordered-reference
conditioning and dense attention; it does **not** reuse the Omni PDD head schedule
or its VSA settings.

The four inference nodes `[1.0, 0.7, 0.4, 0.15]` are taken from the LightX2V H3
Turbo adapter metadata/documentation; the sampler appends the terminal zero. The
converted checkpoint is pruned and has no `attn.to_gate_compress` weights, which
the sparse Ref2VA router requires. Sparse attention therefore fails on the first
denoise forward; this contract selects dense attention explicitly and removes the
VSA-only sparsity, tile, reference-policy, and keep-rate fields.

An earlier short dense-fallback run required a runtime attention override while the
converted checkpoint still carried its sparse contract. It does **not** validate
this final contract. Final-contract generation has since completed without an
attention override. This contract is registered in the worktree as local-only /
coming-soon: it lists the model but cannot download unpublished weights.

## Validation and benchmark

The before run was job `314f29f49b28`; the after run used the same prompt, reference
image, seed (`1941`), 320×320 resolution, 22 frames, four steps, dense attention,
and rank-128 LoRA at strength 1.0. Both used low-memory mode at efficiency 0.5.
The benchmark ran on an isolated engine with a separate `SHUTTER_HOME`; the live
engine and its jobs were not used.

| Measurement | Before | After, warm reference cache |
|---|---:|---:|
| Generation time | 24.3 s | 21.3 s |
| Peak MLX bytes | 23,846,458,814 | 23,846,458,814 |
| Reference-cache hits | 1 | 1 |
| Process `ru_maxrss` | not recorded | 12,310,511,616 B for the isolated-engine session |

The warm after run was 12.3% faster in this single comparison; peak MLX memory was
unchanged, so no memory reduction is established. A cold first after run took 27.3 s
with zero reference-cache hits. The before `ru_maxrss` was not captured, so that
metric cannot be compared.

The before clip is
[`../outputs/singularity-v2-ref2va-rank128-4step-dense-contract.mp4`](../outputs/singularity-v2-ref2va-rank128-4step-dense-contract.mp4);
the warm after clip is
[`../outputs/singularity-v2-ref2va-rank128-4step-dense-benchmark-after-warm.mp4`](../outputs/singularity-v2-ref2va-rank128-4step-dense-benchmark-after-warm.mp4).
Both probe as 320×320 H.264, 22 frames at 24 fps, with AAC audio. Decoded video
frames and audio samples match byte-for-byte. The warm after output also has a WAV
sidecar.
