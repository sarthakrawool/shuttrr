# MAGI-2 preview (text to video with sound)

Model: [sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview) (40-layer MoE DiT, 30B parameters,
Apache 2.0). Shuttrr runs the NVFP4 repack
([colinb83/MAGI-2-preview-NVFP4](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4), Apache 2.0): the MoE experts
are NVFP4, everything else bf16, so the Shuttrr build changes nothing numerically
(`shutter/families/magi2/convert.py` only re-orders bits; the bf16 tensors are byte-identical). The public build is
https://huggingface.co/SarthakRawool/MAGI-2-preview-MLX-LowMem at revision
`30ac98b02cedeb971a6e5e7bc942f6d9e5efee06`. The catalog entry is downloadable, pinned to that revision, and checked
file by file with `check_remote: True`. A build made with `convert.py` can still be used through config.

The upload came from `sarthakstudio:~/hf-stage/MAGI-2-preview-MLX-LowMem` (hardlinks to
`~/models/MAGI-2-preview-Shuttrr`, plus README / LICENSE (Apache-2.0) / NOTICE / samples): 117 files, 116.16 GiB.
The 116 download files (the sample clip is excluded) are listed in `pinned_files.MAGI2_PREVIEW` with the exact sizes;
107 of them carry sha256 from `shutter-ref/hf/magi2/shas_20261202.txt`. The 9 small text files keep `sha256: None`:
Hugging Face reports no sha256 for non-LFS siblings, including `text_encoder/merges.txt` and `vocab.json`, so pinning
a local hash there would make `remote_ready()` fail. Verified after upload: 118 remote siblings (116 pinned,
`.gitattributes`, one sample), no missing files, no size mismatches, 107 sha matches, no sha mismatches.
`shutter/families/magi2/NOTICE.md` keeps the per-component licences; `audio_vae` is under the Stability AI
Community License, not Apache.

Code: `shutter/adapters/magi2.py` (adapter), `shutter/families/magi2/` (model, weights streaming, pipeline).

## Request

`POST /v1/jobs` with `model` `magi2-preview`, `prompt` (Sand AI's structured JSON prompt; a plain sentence also
works), `width` / `height` (multiples of 16, 128..1088, default 448x256 portrait), `steps` (default 50), `seed`.
The clip is always 10 s at 12.5 fps (125 frames) with 44.1 kHz stereo audio, made together with the video.
Output: MP4 (h264 + AAC).

Recommended settings in Shuttrr: 448x256, 50 steps, stream residency, chunk 2048 under 24 GB / 4096 under 64 GB /
8192 at 64 GB+ (the adapter picks this from this Mac's memory), cache limit 2 GB, shift 7.0, video guidance 5.0,
audio guidance 7.0. Do not recommend 30 steps: the sample at 30 steps looked rough. 50 steps is an estimate of about
20.3 min at 448x256 on an M5 Max (50 x 23.78 s measured step + 7.5 s text + 19.8 s decode), not a measured 50-step run.
The full 896x512 size is not a recommended default: it has only a 3 s / 50 step clip measured, at 28 s/step.
Params: `residency` (`"stream"` default:
every transformer layer is read from the SSD as it is needed, ~1.9 GB at a time; `"resident"` keeps all 40 layers in
memory, which needs ~72 GB and does not fit a 64 GB Mac; a number like `"8"` pins that many first layers and streams
the rest). `cache_limit_gb` bounds the MLX allocator cache (default 2).

## Memory

The 67 GB transformer never sits in memory at once. In stream residency each step reads the 40 layer files once
(1.7 GB/layer, F_NOCACHE so the page cache does not fill up) on a background thread while the GPU computes, two
slots at a time on a 64 GB Mac, one on a 16 GB Mac. The text encoder (Qwen3.5-27B, 52 GB) streams the same way,
one or two layers at a time.

Measured on Sarthak's Mac Studio (M5 Max, 64 GB, Inkling loaded in oMLX at the same time), 256x448, 30 steps,
seed 42, stream residency: 10 s clip in 12.4 min total (746.8 s: text 7.5 s, denoise 719.2 s at 23.78 s/step,
decode 19.8 s). MLX peaks by stage: text 2.18 GB, denoise 7.35 GB, video VAE 5.94 GB, audio VAE 3.41 GB
(process ~12 GB with the streamed layer slots). The SSD path is fully hidden: 2 000.17 GB read in 161.0 s, 0.065 s
of waiting over the whole run, swap flat (1.78 GB slots). Source: `sarthakstudio:~/magi2/shutter/base.log` final
result line, benchmark DB row 305 (`benchmarks/benchmarks.db`, project `shuttrr`). Step times swing 17.8-23.9 s
with GPU co-tenancy, so use the median, not a single step. This was a 30-step benchmark; the shipped default is 50
steps for quality, and its time above is an estimate.

The same job on the 128 GB fleet Studio (Nov 28, under that box's memory contention) ran 24.4 s/step
(`shutter-ref/sync/magi2/t2.log`), so step time is compute, not the SSD or the machine.

## What is not ported

- the 1080p refiner: Sand AI ships 4.3 B refiner weights; `convert.py` and the pipeline do not touch them, so a
  Shuttrr build runs the base model only (up to 1088 px on the long side);
- image-to-video: the source model can condition on a first picture; the adapter is text to video only;
- the audio barks of a clip are decoded through the Stable Audio Open autoencoder in chunks on small Macs
  (`audio_chunk`); no separate music or lipsync path.

## Bench

`shutter/families/magi2/bench/bench_tune.py` re-runs the denoise with several cache/residency settings on one
machine and checks the latents stay bit-identical. On the 64 GB Studio (seed 42, 256x448) none of the settings
changes the speed: cache limit 2 vs 8 GB (back-to-back runs in one process: 23.2 vs 22.7 s/step), window 3
(+1.8 GB peak, same speed), 8 resident layers (+12 GB peak, same speed). All runs gave bit-identical latents.
Step time on that box swings 17.8 to 23.9 s/step purely from GPU co-tenancy with oMLX (the chat model shares the
GPU), so never read a single run as a result: run settings back to back, or in fresh processes with oMLX idle.
The defaults in `shutter/adapters/magi2.py` (cache limit 2 GB, stream everything) are what a measured run settles
on anyway. `bench_moe.py` times the MoE block alone.

A second pass (2026-12-02) found no further speed lever short of lossy step caching: denoise is >95 % of the wall
time (719 s of 747 s), settings are proven no-ops above, and the remaining candidates (MoE kernel work, TeaCache-style
step skipping) need A/B benches and a quality gate, so they are follow-up work, not this build. Known estimate gap:
`seconds_per_step` predicts 32.3 s/step at 256x448 where the measured median is 23.8 - the fit overestimates small
sizes (it anchors at ~58 k tokens, never measured at full clip length on this machine). Left conservative on purpose;
refit only after a clean 512x896 full-clip reference run on an M5 Max.

## Still open (owner decisions, not code defects)

- The public HF upload was approved by the owner and completed on 2026-12-03 at revision
  `30ac98b02cedeb971a6e5e7bc942f6d9e5efee06`. The pinned revision and download wiring are done. Nothing has been
  committed, pushed, merged, tagged or released as a Shuttrr version. The two small tokenizer files reported
  `sha256: None` on HF, so their pinned hashes were cleared before wiring the catalog.
- The branch is based on 0.3.6 (11 local commits, 160 behind `main`). Current `main` has variant groups and
  `recommend` rules this branch does not have, so a merge/rebase needs an owner decision; no merge was attempted.
- No 16 GB Mac run, no run through the released app/engine, and no 1080p refiner or image-to-video port. The catalog
  still says `min_memory_gb: 16` from the estimator (chunk 2048, 5.51 GB peak on the 64 GB Studio); the user rule is
  to claim 24 GB+ for Macs never measured. Change that only with an owner decision.
- End-to-end bit-identity of the low-memory denoise (window 2/1) against the original run was set up
  (`~/magi2/mem/chain.sh`) but its comparison result is not recorded: [CHECK].
- Audio content of the sample was verified as stereo AAC, but the bark content was not listened to: [CHECK].
