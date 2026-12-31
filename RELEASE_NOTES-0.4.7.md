Shuttrr 0.4.7

Shuttrr 0.4.7 adds beta support for the local-only full MAGI-2 (482B MoE video model with sound),
its measured streaming and memory work, and a model-aware swap allowance so it can finish on a
64 GB Mac. It also documents the model, its request options and its licence.

NEW MODEL (BETA, LOCAL ONLY)

MAGI-2 full (`magi2-mxfp4`) — video with sound, from text or a first frame

- Native adapter `shutter/adapters/magi2full.py` and family `shutter/families/magi2full/` with SSD
  expert streaming: dense weights stay in RAM (8-bit in memory by default), the 36 mxfp4 MoE layers
  stream from the internal SSD. Safe defaults are 640x352, 65 frames (5.2 s at 12.5 fps), 16 steps,
  no CFG and no LoRA; the WIP DMD2 LoRAs are an optional request parameter only.
- Local only: there is no download package (`coming_soon`, `local_only` in the catalog, 64 GB minimum,
  about 305 GB on disk). Put a build in `~/.shutter/models/MAGI-2-MLX-mxfp4` and register it as
  `{"adapter": "magi2full", "dir": "~/.shutter/models/MAGI-2-MLX-mxfp4"}`.
- Request options: editable width/height/frames/steps with 640x352 / 65 / 12.5 fps / 16 step
  defaults, `audio: true`, `memory_step: false`, saved defaults keep only width, height, frames and
  steps, and the estimate is scaled from the dense weights, streaming rate and step count. The
  adapter accepts a first frame and reference images/video/audio through the API.
- Licence: MAGI Model Community License v1.0 (non-commercial; commercial use needs a written
  licence from Sand AI; no training/distilling). `THIRD_PARTY_NOTICES.md` records the model terms,
  the companions, the WIP DMD2 LoRAs and the vendored patched engine files (`NOTICE.md` per file).

PERFORMANCE AND MEMORY

- Phase 2-5 streaming and speed work: measured catalog data and profiler, OS-cache/direct-read
  options, fused norms and mHC ops, chunked MoE routing and query-chunked attention, fp16 TurboVAED
  decode with per-window CPU offload, a 32-entry CPU VAE reference cache, and an inverse-permutation
  MoE scatter for large batches. Measured 1280x720 5 s 6-step DMD2 run: 2124 s, MLX 44.2 GB, ~13.8 MiB
  swap growth. No end-to-end rerun has been recorded after the phase 5 changes.
- Model-aware memory guard: the Python engine and worker give `magi2-mxfp4` a 24 GiB swap-growth
  allowance (`model_swap_growth_mb`, soft; hard stop at 3x) because it legitimately swaps while
  streaming ~300 GB of experts from the SSD. Every other model keeps the existing 256 MB soft /
  768 MB hard global `swap_growth_mb`. The Rust daemon (`shutterd`) still uses the global value.

DOCUMENTATION

- New `docs/MAGI2FULL.md` (install, request fields, measured results, memory guard, licence and
  limits) and a MAGI-2 full section in `docs/REQUEST_OPTIONS.md`.
- README Models row and doc link, `THIRD_PARTY_NOTICES.md` entry for the model, companion and
  vendored-engine licences, and memory-guard wording in `docs/ARCHITECTURE.md`,
  `docs/WORKER_PROTOCOL.md`, `docs/DEVELOPING.md` and `docs/IDEOGRAM.md`.
- Mac app source comments now distinguish MAGI-2 preview (fixed 10 s, sound guidance) from full
  MAGI-2 (editable frames, no sound guidance field, tiled decode toggle ignored by the adapter),
  and `Magi2Tests.swift` covers the full-MAGI-2 request options and draft.

NOTES

- Version metadata bumped to 0.4.7. Branch `sarthakrawool/magi2-full` is local only; nothing is
  pushed, tagged, published or built into an app here.
- Full test and release-readiness details are in `047-READINESS.md`.
- Open items: no 1080p refiner, 4-step 720p DMD2 output ghosts (6 steps recommended), the default
  16 steps without a LoRA is much slower than a 6-step DMD2 run, the Rust daemon watchdog is not yet
  model-aware for this model, and there is no end-to-end rerun after phase 5.
