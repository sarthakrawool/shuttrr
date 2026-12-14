Shuttrr 0.4.5

Shuttrr 0.4.5 adds Ideogram 4.6 on MLX (8-bit) and a live local-peers view that shows jobs running on
other Shuttrr servers on the same Mac. Qwen-Image-2.1 remains available for text-to-image and reference
edits.

NEW MODELS

Ideogram 4.6 MLX 8-bit — pictures from text and reference edits

- One build, `Ideogram-4.6-MLX-8bit`: the DiT is MLX affine 8-bit (group 64), the Qwen3-VL text encoder
  and Flux2 VAE are bf16 pass-through. Four loaded parts total 25,168,068,868 B (23.44 GiB, ~25.2 GB);
  the model folder is configured locally in `~/.shutter/config.json`.
- 12 CFG-free steps (the `V4_6_TURBO_12` preset), text to image or 1–8 reference pictures for identity
  and reference edits; sizes are multiples of 16.
- Measured on MLX: 704x1280 with references in 55.34 s on the resident memory step, with an 18.418 GiB
  peak (`mx.get_peak_memory()`). All memory rungs produced byte-identical output at 1536x992.
- Build repo: https://huggingface.co/SarthakRawool/Ideogram-4.6-MLX-8bit (the weights stay outside this
  repository).
- Licence: Ideogram Non-Commercial Model Agreement (last updated December 9, 2026) — non-commercial use
  is allowed; commercial use is allowed only while you and your affiliates together have under US$1M
  annual revenue, and offering the model as a commercial API or hosting service needs a separate written
  agreement with Ideogram. The agreement has no excluded-territory list; it requires compliance with
  applicable laws including trade compliance and the Ideogram Acceptable Use Policy. See
  `THIRD_PARTY_NOTICES.md` and `shutter/families/ideogram4mlx/NOTICE.md`.
- Docs: `docs/IDEOGRAM4MLX.md` (architecture, sizes, measured run, goldens) and
  `docs/IDEOGRAM4MLX-API.md`; the reference code-only port is in `docs/IDEOGRAM.md`.

Qwen-Image-2.1 (4-bit, MLX) — pictures from text, and reference edits

- Text to image at 1024x1024 in 40 steps, and reference edits with up to 10 pictures, the first being the
  edit target (`inputs.image`); extra references come from `inputs.image_2`, ... or `params.images`.
- Runs through mflux 0.24; the 10.6 GB model downloads in one click. Catalog id `qwen-image-2.1-q4`.
- Measured on this Mac: text to image at 1024x1024 took 57.4 s with a 6.1 GB MLX peak; a one-reference
  edit of that picture took 78.4 s at 10.1 GB.
- Licence: Qwen Research License, non-commercial research and evaluation only; commercial use needs a
  separate licence from Qwen. Shuttrr asks you to accept it before the first run.
- Docs: `docs/QWENIMAGE21.md`

LOCAL PEERS

- Every local render, in one list. Other Shuttrr servers on this Mac (for example an isolated
  `SHUTTER_HOME` on another port used by an agent) register in a same-user file, and `GET /v1/jobs`
  merges their jobs after this server's own. Peer rows carry `server` and `server_home`.
- `?peers=0` lists only this server's jobs. `GET /v1/jobs/{id}` and `DELETE /v1/jobs/{id}` fall back to
  peers, so reading or cancelling works wherever the render runs.
- Peer rows are display-only: they never enter this server's queue or counts, a duplicate id is won by
  the local job, and a dead or unreachable peer contributes nothing.
- The dashboard shows the merged list with live progress bars, refreshing peer rows every 3 s alongside
  server-sent events for this server's own jobs.
- Docs: `docs/API.md` ("Local peers").

GOLDENS

- Six 122,019,968 B torch reference block dumps (`block_00_{in,out}.npy`, `block_16_{in,out}.npy`,
  `block_33_{in,out}.npy` under `tests/ideogram4mlx/goldens/ref2_704x1280_seed1234/arrays/`) were
  removed from git tracking because each exceeds GitHub's 100 MiB file limit and the repo uses no LFS.
  They stay in the local working tree; `tests/ideogram4mlx/goldens/` is now in `.gitignore`.
- The remaining 67 tracked data files total 149,045,773 B (~142 MiB), plus `manifest.json` (which still
  records all 73 files). Each removed file's size and SHA-256 is listed in
  `tests/ideogram4mlx/REMOVED_GOLDENS.md`.
- Golden-dependent tests skip with a clear reason when a golden is absent; `GOLDENS` defaults now point
  at the repo path and honour `IDEOGRAM4MLX_GOLDENS`. To restore the six arrays from the Hugging Face
  build repo and verify their SHA-256, follow `docs/IDEOGRAM4MLX.md` §9.1. Uploading them to the build
  repo is handled separately.

KNOWN ISSUES

- `tests/test_upscale.py::test_measure_zoom_on_known_push` fails on a machine with ffmpeg 9.1, which
  removed `-vsync` (the test still passes it). This is pre-existing, unrelated to any change here, and
  affects no shipped code path.
- The Ideogram 4.6 MLX adapter enables only the `resident` memory step for now; the streaming rungs
  produced byte-identical output at 1536x992 but stay declared until their memory and timing are
  recorded.
