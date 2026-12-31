# MAGI-2 full (text or first frame to video with sound)

Model: [AbusedCookies/MAGI-2-MLX-mxfp4](https://huggingface.co/AbusedCookies/MAGI-2-MLX-mxfp4), a pure-MLX
port and mxfp4 quantisation of [Sand AI's full MAGI-2](https://huggingface.co/sand-ai/MAGI-2) (482B MoE DiT:
40 layers, 256 experts top-8, 36 MoE layers, dense weights). The MoE experts are mxfp4 and streamed from the
internal SSD; the dense weights (37.4 GB, quantised in memory to ~20 GB at 8-bit) stay in RAM. With the
companions (Qwen3.5-27B 4-bit text encoder, TurboVAED and Wan2.2 video VAEs, EAR-VAE audio decoder, upstream
reference code, LoRAs) the folder is about 305 GB. Minimum Mac memory: 64 GB.

The engine is vendored from `AbusedCookies/MAGI-2-MLX-mxfp4` revision
`0e241045d022488b2a9d4de71c6aecd1c95398bd`; see `shutter/families/magi2full/NOTICE.md` for the per-file patch
list and `THIRD_PARTY_NOTICES.md` for the licences.

## Licence

MAGI Model Community License Agreement v1.0 (Copyright © 2026 SANDAI PTE. LIMITED). Free for non-commercial
use; commercial use, including hosted or API services, needs a separate written licence from Sand AI
(opensource@sand.ai); there is no revenue threshold. Do not use the model, code or outputs to train, improve or
distill another model. Keep `LICENSE` and `NOTICE` with copies of the model. AbusedCookies' engine and
quantisation are an unofficial derivative, not made or endorsed by Sand AI. Shuttrr does not redistribute this
build: there is no download package, it is local only, and you assemble the folder yourself and accept the
licence before using it. The Qwen3.5-27B and Wan2.2 VAE components are Apache 2.0; the EAR-VAE audio decoder
is Apache 2.0 per the model's NOTICE; community DMD2 LoRAs are under the MAGI licence as derivative models,
so check before distributing them.

## Install

The catalog lists `magi2-mxfp4` as local-only (`coming_soon`, `min_memory_gb: 64`, ~305 GB approximate). Put
the model folder at `~/.shutter/models/MAGI-2-MLX-mxfp4` and register it in `~/.shutter/config.json`:

```json
{"models": {"magi2-mxfp4": {"adapter": "magi2full", "dir": "~/.shutter/models/MAGI-2-MLX-mxfp4"}}}
```

Folder layout:

- root: `manifest.json`, `adapters.safetensors`, `audio_latent_stats.safetensors`,
  `layer_XX_dense.safetensors`, `layer_XX_experts.safetensors`, `base_mxfp4/` if using the CLI layout;
- `companions/text_encoder/`: Qwen3.5-27B 4-bit;
- `companions/turbo_vae/`: TurboVAED decoder;
- `companions/vae/Wan2.2_VAE.pth`: Wan2.2 VAE (reference encoding and optional `decoder: "wan"`);
- `companions/ear_vae/pretrained_weight/ear_vae_44k.pyt`: EAR-VAE audio decoder;
- `companions/upstream/inference/`: SandAI-org/MAGI-2 reference code;
- `companions/loras/`: optional LoRA safetensors files.

Code: `shutter/adapters/magi2full.py` (adapter), `shutter/families/magi2full/` (`__init__.py` metadata and
memory estimate, `pipeline.py`, `progress.py`, vendored `engine/`, `NOTICE.md`).

## Request

`POST /v1/jobs` with `model` `magi2-mxfp4`, `prompt`, and:

- `width` / `height`: multiples of 16 between 128 and 1472; default 640x352 (360p 16:9). `params.resolution`
  (`360p`, `540p`, `720p`) and `params.aspect_ratio` (`16:9`, `9:16`, `4:3`, `3:4`, `1:1`, `21:9`) choose an
  engine size key when width and height are not given.
- Length: 0.25 to 15 s. Default 5.0 s, which the 4-frame latent grid turns into 65 frames at 12.5 fps
  (5.2 s). `duration_s` or `params.seconds` set seconds; `frames` is snapped to the grid. `fps` (or
  `params.fps`) is 12.5 (default) or 25. At 12.5 fps frames must be 4n+1 between 5 and 185.
- `steps`: 1 to 100, default 16. `seed`: default 42. No CFG: `negative_prompt` and `guidance` above 1.0 are
  accepted but not used, and the result's `notes` says so.
- Inputs: `inputs.image` (or `first_frame`) conditions on a first frame; `inputs.ref_image_N`,
  `ref_video_N`, `ref_audio_N` (or `params.references` as `{kind, path}` items or upstream groups) add
  reference conditioning.
- Output: MP4, H.264 video + 44.1 kHz stereo AAC, made together with the video.

Optional params: `resident_layers` 0..36 (MoE layers pinned in RAM; `"stream"` = 0, `"resident"` = 36; default
by memory: 0 under 96 GB, 4 on 96-191 GB, 8 above); `dense_bits` 4, 8 (default) or 16; `moe_token_chunk` /
`mhc_token_chunk` (default 4096/4096 under 96 GB, 8192/8192 on 96-191 GB, 16384/8192 above); `decoder`
`"turbo"` (default) or `"wan"`; `use_nocache_io` (default false) or `allow_os_cache` (default true) to read
experts through the OS page cache, measured 4.1-4.5 GB/s on the 64 GB Studio vs 1.5-2.0 GB/s direct;
`lora` (path, bare name in `companions/loras/`, or `"auto"`/`"dmd2"` for the first file there) and
`lora_strength` (default 1.0, -5..5). `vae_tile` is not used by this adapter. The request-options endpoint
(`GET /v1/models/magi2-mxfp4/request-options`) offers editable width/height/frames/steps, `audio: true`,
`memory_step: false`, and the 640x352/65/12.5/16 defaults; see [REQUEST_OPTIONS.md](REQUEST_OPTIONS.md).

The safe defaults are 640x352, 65 frames, 12.5 fps, 16 steps, no CFG, no LoRA. The WIP DMD2 LoRAs are an
optional request parameter only, never loaded by default; a 6-step DMD2 LoRA run is much faster than the
default 16 steps. Configurations whose estimated peak exceeds what the Mac can give (4 GB left for apps) are
rejected with advice before loading anything.

## Memory guard

Full MAGI-2 legitimately swaps while streaming ~300 GB of experts: measured runs grew swap by 10.9-21.1 GiB.
The model-aware watchdog therefore gives `magi2-mxfp4` a 24 GiB swap-growth allowance (`model_swap_growth_mb`
default `{"magi2-mxfp4": 24576.0}` MB) while every other model keeps the global 256 MB `swap_growth_mb`. The
watchdog relieves caches at the allowance, stops at 3x it (72 GiB for MAGI-2), and still stops on sustained
critical memory pressure. Before this allowance a 480x848 job was stopped at "swap grew by 1.2 GB ... limit
0.8 GB". The allowance is per-model and configurable in `~/.shutter/config.json`; the Python engine
(`shutter serve`) picks it up by model id (`MemoryGuard.begin_run(model)`), and the Python worker passes the
same map to its guard. The Rust daemon (`shutterd`) still uses the global `swap_growth_mb` for every job.

## Measured results

All on the 64 GB M5 Max Mac Studio (MLX 0.32.5, 2026-12-31) through the Shuttrr pipeline. "MLX peak" is the
process peak; system peaks and swap are whole-Mac. `dense4` = `dense_bits=4`, `dense8` = `dense_bits=8`;
all use `resident_layers=0` and `decoder=turbo`.

| Run | Size / clip / steps | Settings | Time | MLX peak | Swap / notes |
| --- | --- | --- | --- | --- | --- |
| Phase 2 benchmark (`5s_6step_lora_v3`) | 640x352, 5 s, 65 frames, 6 steps, DMD2 v3 LoRA | dense8, chunks 4096/4096, F_NOCACHE | 1605 s (step median 257 s) | 40.47 GiB | 21.1 GiB swap, system peak 56.75 GiB, pressure critical, SSD 2.689 GB/s |
| Phase 3 live job `72592e2c0438` | 640x352, 2.5 s, 33 frames, 4 steps, DMD2 v3 LoRA | dense4, chunks 1024/1024, OS cache | 321.8 s (steps 73-77 s) | 38.12 GB | swap flat (1.98 GB before/after), frame md5 identical to benchmark |
| Phase 4 live job `ec026ea844e7` | 1280x720, 5 s, 65 frames, 6 steps, DMD2 v3 LoRA | dense4, chunks 1024/1024, OS cache | 2123.55 s (median step 349.3 s) | 44.20 GB | system peak 52.25 GB, swap growth 13.75 MiB, pressure normal, SSD 3.624 GB/s |
| Phase 4 4-step attempt `d51fc2fb2590` | 1280x720, 5 s, 65 frames, 4 steps, DMD2 v3 LoRA | same | 1407.2 s | 44.47 GB | clean frames but duplicate-subject ghosting; 6 steps recommended for coherence |
| Phase 5 live job `aa11d77182c1` | 848x480, 5 s at 25 fps, 126 frames, 6 steps, DMD2 v3 LoRA | dense4, chunks 1024/1024, OS cache | 2263.5 s (denoise 2194.85 s, media 37.93 s) | 44.72 GB | disk 3.02 GB/s, no end-to-end rerun after phase 5 changes |

Phase 4/5 parity and tuning notes:

- 360p 2.5 s 1-step output was bit-identical to the pre-phase-4 path (33/33 frames); 720p 1-step PSNR 44.27 dB
  vs baseline, visually matching. Route chunk 2048 vs 16384 was bit-identical (65/65 frames).
- Phase 4 added compiled/fused norms and mHC ops, chunked MoE routing and query-chunked attention
  (`MAGI2FULL_ATTN_CHUNK`, default 8192; `MAGI2FULL_ROUTE_CHUNK`, default 16384), and fp16 TurboVAED decode
  with per-window CPU offload. 720p 1-step dropped from 551 s (pre) to 444 s and decode from 46.7 s to 10.4 s.
- Phase 5 added a 32-entry CPU VAE reference cache (`~/Library/Caches/Shuttrr/magi2-reference-v1`, opt out
  `MAGI2FULL_REF_CACHE=0`; cold starts still encode), an inverse-permutation MoE scatter for batches of 4600+
  elements (8192 elements: 1.5875 ms -> 0.9194 ms, identical indices), and MLX-video / processor path support
  in the text encoder. Attention chunk defaults were left unchanged: synthetic 63039-token extrapolation over
  40 layers was ~101.21 / 100.06 / 98.86 s per step for unchunked / 8192 / 16384 with overlapping variation.
  The phase 5 changes have no recorded end-to-end rerun; the phase 5 job predates them.

The 6-step 720p run is ~35 min on this 64 GB M5 Max with ~55.6 GiB system peak and up to ~11.5 GiB swap (one
transient critical-pressure sample). The phase 4 catalog rows record the measured 640x352 results (6 steps
with DMD2 v4: 1592 s, MLX 40.8 GiB, system 58.0 GiB, swap 20.9 GiB; 2.5 s 4-step fast path: 278 s). The estimate
endpoint scales from the dense weights, streaming rate and step count and always labels itself "(estimate)".

## Open items and limits

- No 1080p refiner: Sand AI's 4.3B refiner weights are not vendored or run; long side is capped at 1472 px.
- 5 s 720p needs 6 steps with the WIP DMD2 LoRA for clean output (4 steps ghosted); the default 16 steps
  without a LoRA is much slower and no DMD2 LoRA is loaded by default.
- No end-to-end rerun after phase 5's reference cache, scatter and processor changes.
- The WIP community DMD2 LoRAs are derivative models under the MAGI licence; check their terms before
  distributing them. Shuttrr never bundles them.
- No 16 GB or 32 GB fit: minimum is 64 GB, and 720p is tight even there.
