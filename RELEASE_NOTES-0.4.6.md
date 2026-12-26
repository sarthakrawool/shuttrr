Shuttrr 0.4.6

Shuttrr 0.4.6 adds Krea 2 Turbo and Kromoss, lets you delete finished requests and their output
files from history, and carries a batch of accuracy, memory and FFmpeg fixes.

NEW MODELS

Krea 2 Turbo and Kromoss — pictures from text

- Native adapters and model families for Krea 2 Turbo and Kromoss, bringing the repository up to
  the engine installed on this Mac.
- Recommended realism toggle: an image Advanced option for Krea 2 Turbo and Kromoss that turns
  the model's default realism LoRA on or off. Reset to recommended follows the model default, and
  a chosen Style LoRA takes precedence over both.
- Docs: `docs/API.md` (request options) and the family code under `shutter/families/krea2` and
  `shutter/families/kromoss`.

HISTORY

Delete finished requests and their generated outputs

- Clear all or selected finished requests from the API and the Mac app. Deleting a request removes
  its history entry and its generated output files, while leaving live requests, model files,
  inputs and files outside the output folder alone.
- Hardened behaviour: bad requests, unknown or already-deleted ids, running ids, missing outputs
  and unsafe paths now report clearly; the Mac app shows the server's actual error; concurrent
  clears/deletes and a delete racing a finishing render stay consistent; large histories clear
  promptly.
- Docs: `docs/API.md`, `docs/AGENTS.md` and the OpenAPI reference.

FIXES

- Singularity V2 Ref2VA Turbo: load the model correctly and fix its scheduling, scaling and cached
  refiner handling.
- Report accurate H3 precision.
- Correct Ideogram 4.6 framing.
- Plan memory more safely.
- Prefer the native 4-bit Omni stack when a BF16 stack is also installed.
- Reclaim idle audio weights before large FastH3 renders.
- Measure video zoom with `fps_mode` on newer FFmpeg.

UPDATES

- macOS auto-update (Sparkle) for 0.4.6 follows as a small patch release while the signing key is
  restored. This release does not include an appcast feed or a signed Sparkle update; install
  this version from the download attached to this release.

NOTES

- Full test and release-readiness details are in `046-READINESS.md`.
- `tests/test_upscale.py::test_measure_zoom_on_known_push`, which failed on newer FFmpeg in 0.4.5,
  is fixed here.
