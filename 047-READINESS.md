# 047 - Shuttrr 0.4.7 readiness

**Date:** 31 Dec 2026
**Workspace:** `/Users/sarthakrawool/orca/workspaces/shuttrr/magi2-full`
**Base:** `origin/main` = `4feb9af` (v0.4.6)
**Prepared branch:** `sarthakrawool/magi2-full` (local only; **nothing pushed, tagged, published or built**)
**Tested code revision:** `c560d43`
**Verdict:** The branch is ready for owner review: the full local Python suite is green on the final
code tree, the 0.4.7 version metadata and release notes agree, and the documentation and licence
notices cover the new model. Swift changes are source-only (no app build, no Swift test run) and the
Rust daemon watchdog is unchanged.

## 0.4.7 changelog (owner-readable)

- **Full MAGI-2 (Beta, local only):** add the `magi2-mxfp4` adapter and family with SSD expert
  streaming, safe defaults (640x352, 65 frames at 12.5 fps, 16 steps, no CFG, no LoRA), optional
  first-frame/reference inputs, request-options support, catalog entry (`local_only`,
  `coming_soon`, 64 GB minimum, ~305 GB) and licence notices. WIP DMD2 LoRAs remain an optional
  request parameter only.
- **Performance and memory work:** phase 2 measured catalog data/profiler and streaming/IO options,
  phase 3 parity, phase 4 fused norms/mHC, chunked routing/attention and fp16 TurboVAED decode,
  phase 5 CPU VAE reference cache, inverse-permutation MoE scatter and text-encoder processor paths.
- **Model-aware memory guard:** `magi2-mxfp4` gets a 24 GiB swap-growth allowance (`model_swap_growth_mb`,
  3x hard stop) in the Python engine and worker; every other model keeps 256 MB soft / 768 MB hard.
  The Rust daemon (`shutterd`) still applies the global `swap_growth_mb` to all jobs.
- **Documentation:** new `docs/MAGI2FULL.md`; MAGI-2 full section in `docs/REQUEST_OPTIONS.md`;
  README row/link and watchdog wording; MAGI-2 full and companion/licence terms in
  `THIRD_PARTY_NOTICES.md`; memory-guard notes in `docs/ARCHITECTURE.md`,
  `docs/WORKER_PROTOCOL.md`, `docs/DEVELOPING.md` and `docs/IDEOGRAM.md`.
- **Mac app source coverage:** comments distinguish MAGI-2 preview from full MAGI-2, and
  `Magi2Tests.testFullOptionsEditableFrames` covers the full-MAGI-2 request options and draft.
- **Release metadata:** `pyproject.toml` and `shutter/__init__.py` bumped to `0.4.7`;
  `RELEASE_NOTES-0.4.7.md` added.

## Commits on the branch (oldest first)

| Commit | Summary |
| --- | --- |
| `a2af451` | Add full MAGI-2 (`magi2-mxfp4`) adapter with SSD expert streaming |
| `765fe1e` | Add synthetic MAGI-2 DiT test and phase 2 smoke/bench runner |
| `7a5a52d` | Phase 2 measurements: streaming/IO optimizations, profiler, measured catalog data |
| `5440f3f` | Fix catalog `checked_on` size order for MAGI-2 full (height x width) |
| `89fb6ac` | Phase 4: faster/lower-memory MAGI-2 full 720p (fused norms/mHC, chunked attention, fp16 TurboVAED decode) |
| `188dee1` | Port phase 5 MAGI-2 full engine changes: CPU reference cache, scatter inverse, processor paths |
| `bb28642` | Model-aware memory guard: 24 GiB swap allowance for `magi2-mxfp4`, global default unchanged |
| `c560d43` | Release MAGI-2 full (0.4.7): docs, licence notices, Swift sheet coverage, version bump |
| (this report) | Document 0.4.7 readiness, test counts and branch state |

## Test counts

Full Python suite on the 64 GB M5 Max workspace with the local Python 3.12 environment:

| Run | Revision | Collected | Passed | Skipped | Failed | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `origin/main` base (collect-only) | `4feb9af` | 1438 | - | - | - | - |
| Final branch full suite | `c560d43` | 1485 | 1427 | 59 | 0 | 201.68s |

- Command: `PYTHONPATH=$HOME/.shutter/venv/lib/python3.12/site-packages:$PWD $HOME/.shutter/venv/bin/python -m pytest tests -q`
  (pytest also reports `46 subtests passed`).
- New coverage: `tests/test_magi2full_adapter.py` (24 test functions), `tests/test_magi2full_synthetic.py`
  (7), `tests/test_magi2full_ref_cache.py` (8), plus 3 new memory-guard tests in
  `tests/test_memory.py` (2) and `tests/test_engine.py` (1); `tests/test_api.py` gained an assertion.
- The full suite also passed on the working tree before commit (`1427 passed, 59 skipped, 46 subtests
  passed in 190.17s`); the clean `c560d43` rerun (`201.68s`) is recorded above.

## Release check

`scripts/release.sh 0.4.7 --notes RELEASE_NOTES-0.4.7.md --check` (check-only; nothing built or
published):

- `shutter/__init__.py` says `0.4.7`: ok
- `pyproject.toml` says `0.4.7` and parses: ok
- `RELEASE_NOTES-0.4.7.md` mentions `0.4.7`: ok
- Sparkle signing key found in Keychain: present (not exercised)
- Sparkle `sign_update` missing: the check exits 1 asking to run `swift package resolve` in
  `app/Shutter` or set `SPARKLE_SIGN_UPDATE`. This is the only missing release input; no release was
  built.

## Swift verification note

- Verified by source inspection only, as requested: no Mac app build/install and no Swift test run.
- `Magi2Tests.testFullOptionsEditableFrames` was added and checked against the top-level fields of
  the `request-options` JSON produced by `shutter/core/request_options.py` (fixture omits `estimate`;
  `magi2-mxfp4` defaults 640x352/65/12.5/16/1.0, no `fixed_frames`/`clip_seconds`, `audio: true`,
  `memory_step: false`). The sheet still shows the
  tiled-decode toggle for full MAGI-2; its adapter ignores `vae_tile` and there is no tiled decode.
- Compile/run `Magi2Tests` with a full Xcode toolchain before shipping the app build.

## Branch and repository state

- Branch `sarthakrawool/magi2-full` is 9 commits ahead of `origin/main` (`4feb9af`, v0.4.6); the
  worktree is clean after this report commit.
- No push, tag, merge, app install, `shutter serve`, engine/model-folder write or GPU/model render
  was performed. `~/.shutter/engine` was not modified. Phase 6 candidate patch was not applied.

## Open items and limits

- **Rust daemon watchdog:** `shutterd` (`daemon/src/config.rs`, `daemon/src/engine.rs`) still uses the
  global `swap_growth_mb` (256 MB) for every job and does not parse `model_swap_growth_mb`; the
  model-aware 24 GiB allowance applies to the Python engine (`shutter serve`) and Python worker.
- **No end-to-end rerun after phase 5:** the phase 5 reference cache, scatter inverse and processor
  path changes have unit/synthetic coverage only; the live phase 5 job predates them.
- **MAGI-2 full limits:** 64 GB minimum, ~305 GB local folder, no 1080p refiner (long side capped at
  1472 px), 4-step DMD2 720p output ghosts (6 steps recommended), default 16 steps without a LoRA is
  much slower, WIP DMD2 LoRAs are optional and never loaded by default, and 720p is tight even on
  64 GB.
- **Local-only model:** no download package exists; the user supplies
  `~/.shutter/models/MAGI-2-MLX-mxfp4` and accepts the non-commercial MAGI Community License.
