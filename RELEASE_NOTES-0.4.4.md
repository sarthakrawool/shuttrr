Shuttrr 0.4.4

Shuttrr 0.4.4 adds three models and fixes the macOS app's rough edges. It is the first release that
includes Qwen-Image-2.1, and the first that can run LTX-2.5 and Singularity V2 Ref2VA.

NEW MODELS

Qwen-Image-2.1 (4-bit, MLX) — pictures from text, and reference edits

- Text to a picture at 1024x1024 in 40 steps, and edits of a picture you give it: up to 10 references,
  the first being the edit target. It keeps a person or a style from a reference well.
- Runs through mflux (`uv tool install --upgrade mflux`); the model downloads in one click.
- Measured on this Mac (M5 Max, 64 GB): 57 s for a 1024x1024 render at 40 steps (1.44 s/step) with a
  6.1 GB MLX peak; a one-reference edit of the same picture took 78 s (1.96 s/step) at 10.1 GB.
- Licence: Qwen Research License, non-commercial research and evaluation only; commercial use needs a
  separate licence from Qwen. Shuttrr asks you to accept it before the first run.
- Docs: `docs/QWENIMAGE21.md`

LTX-2.5 (8-bit, MLX) — 4-second video with sound

- A text prompt, or a first frame, to a 4-second 704x448 clip with a 48 kHz stereo track, in 11 distilled
  steps (8 at half resolution, a 2x spatial upscale, then 3 refine steps).
- Local-only: there is no download package. Shuttrr lists LTX-2.5 but cannot fetch it for you; it runs
  a build you already have on this Mac (the mlx-community q8 tree with its q8 distilled transformer, repacked
  into one Shuttrr folder — 42 GB on disk here).
- Measured on this Mac (M5 Max, 64 GB): 40.0 s / 22.3 GiB at 704x448x97 on a streamed step
  (`stream_tight`, 33.3 s of which is denoise); the full 4-second run kept warm on `resident` is
  41.5 GiB peak, 37.3 s cold and 35.2 s warm. A 10-second clip (193 frames) needs ~44 GiB / 63 s.
  The 20.3 GiB text encoder is the floor at every streamed size, so a 32 GB Mac is the minimum.
- Licence: LTX-2.x Community License — free including commercial use, but entities with at least USD 10M
  yearly revenue need a paid licence from Lightricks.
- Docs: `docs/LTX25.md`

MiniMax H3 Singularity V2 Ref2VA (local converted build) — dense 4-step video with joint audio

- A dense four-step Ref2VA contract producing video with joint audio. The pruned checkpoint has no VSA
  gate-compression weights, so this build runs dense attention rather than the sparse path.
- Local-only: there is no download package. The catalogue entry is an installed local conversion; it has
  no files to fetch and no public repository. Everything runs from the build on this Mac.
- Measured on this Mac (M5 Max, 64 GB): 22.2 GiB / 24.3 s at 320x320, 22 frames, 4 steps — a live
  verified engine job, dense attention, joint audio.
- Licence: MiniMax H3 terms, as already documented for FastH3.
- Docs: `docs/SINGULARITY-V2.md`

MACOS APP

- Cancel asks first, from every path. Cancelling a running job now shows a confirmation, whether you
  cancel from the job row, the toolbar, the menu or a keyboard shortcut. Cancelling is final, so it should
  take one deliberate click.
- Video preview no longer crashes. The preview used SwiftUI's `VideoPlayer`, which crashed while reading
  video metadata; it now uses `AVPlayerView`, so finished clips play instead of taking the app down.
- Connection health tells the truth. The app now judges `/v1/system` and `/v1/jobs` separately, so a slow
  or wedged endpoint shows as one unhealthy check rather than "disconnected", and a server that is up but
  busy stays connected.
- Setup failures end as failures. A setup request that raises during model preparation now finishes the
  job as `failed` with the reason, instead of leaving it spinning.
- Builds also work from a plain CommandLineTools install (build aliases), for people without full Xcode.

KNOWN ISSUES

- `tests/test_upscale.py::test_measure_zoom_on_known_push` fails on a machine with ffmpeg 9.1, which
  removed `-vsync` (the test still passes it). This is pre-existing, unrelated to any change here, and
  affects no shipped code path.
- According to the engine's API, LTX-2.5's and Singularity V2's time estimate is still reported as unmeasured
  even though their cards carry the measured numbers above; a measured run recorded by the engine wins over
  the card.
- Singularity V2 Ref2VA has no request-options surface yet, so the app cannot pick its size, steps or frame
  count — it runs its defaults (320x320, 22 frames, 4 steps).

NOT IN THIS RELEASE

- Ideogram 4.6 is deferred to a later release. Its integration branch carries six committed golden arrays
  of 122,019,968 B each (over GitHub's 100 MB limit, ~841 MiB of goldens in total) with no LFS configured,
  the root `THIRD_PARTY_NOTICES.md` is not updated for it, and its licence caps commercial use at USD 1M
  annual revenue — the strictest term in the catalogue. See
  `notes/ideogram-4.6-deferred-from-0.4.4.md`.
- No model was uploaded anywhere for this release: LTX-2.5 and Singularity V2 stay local-only, and nothing
  new is published for Qwen-Image-2.1.
