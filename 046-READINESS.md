# 046 - Shuttrr 0.4.6 readiness

**Date:** 27 Dec 2026
**Workspace:** `/Users/sarthakrawool/orca/workspaces/shuttrr/shuttrr-engine-ui`
**Base:** `origin/main` = `22a8b6c` (tag `v0.4.5`)
**Prepared branch:** `prep/0.4.6` (local only; **nothing pushed**)
**Tested code revision:** `dc3b096`
**Verdict:** The three feature sets apply cleanly, the full local Python suite is green, and the Mac app builds. Before cutting a public 0.4.6, bump the version metadata and run the Swift unit tests with a full Xcode toolchain.

## 0.4.6 changelog (owner-readable)

- **Delete finished requests from history:** Clear all or selected finished requests from the API and Mac app, removing their history entries and generated output files while leaving live requests, model files, inputs, and files outside the output folder alone.
- **History delete hardened:** Bad requests, unknown or already-deleted ids, running ids, missing outputs, and unsafe paths now behave clearly; the Mac app shows the server's actual error; concurrent clears/deletes and a delete racing a finishing render stay consistent; large histories clear promptly.
- **Krea 2 Turbo and Kromoss support:** Add native adapters and model families for Krea 2 Turbo and Kromoss, bringing the repo up to the engine installed on this Mac.
- **Recommended realism toggle:** Add an image Advanced option for Krea 2 Turbo and Kromoss to turn the model's default realism LoRA on or off; Reset to recommended follows the model default, and a chosen Style LoRA takes precedence.
- **Singularity V2 Ref2VA Turbo fixes:** Load Ref2VA Turbo correctly and fix its scheduling, scaling, and cached refiner handling.
- **Other fixes carried into 0.4.6:** Report accurate H3 precision, correct Ideogram 4.6 framing, plan memory more safely, prefer the native 4-bit Omni stack when a BF16 stack is also installed, reclaim idle audio weights before large FastH3 renders, and measure video zoom with `fps_mode` on newer FFmpeg.
- **History-delete API reference:** Update OpenAPI, `docs/API.md`, and `docs/AGENTS.md` to match the hardened behavior.

> Version note: package metadata still says `0.4.5.1`; see Risks and gaps before release.

## Hardening delivered on top of the merged features

Committed locally as `dc3b096` (7 files, +361/-53):

- **Error paths:** clear 400 validation messages and 500 `server_error` messages for malformed delete bodies and unexpected engine failures, `skipped` reasons for unknown/not-found ids and live/not-finished ids, graceful reporting for missing outputs, and protection for files outside the configured output base (including symlinks resolving outside it).
- **Concurrency and finish races:** history deletion is serialized with job finishes; concurrent clears/selected deletes cannot claim the same row twice; finish/fail follow-up hooks cannot resurrect a deleted row or leave a dangling log/worker error.
- **Large histories:** new tests cover clearing 1,200 finished rows with output files and deleting 900 selected ids across SQLite chunks, with both operations completing under the test budget.
- **Mac app error handling:** `EngineStore.sendHistoryDelete` now surfaces the server's HTTP error message instead of a generic failure.
- **Tests added:** 10 new Python tests in `tests/test_history_delete.py` (24 -> 34 collected). Swift tests for history delete and Krea/Kromoss options remain in the app test target; see the Swift verification note below.

## Test counts before and after

All Python runs used the same local Python 3.12 environment and full `pytest -q`. Baseline revisions were exported with `git archive` to avoid workspace noise.

| Run | Revision | Collected | Passed | Skipped | Failed | Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `origin/main` baseline | `22a8b6c` | 1198 | 1135 | 60 | 3 | 155.08s |
| `prep/0.4.6` before hardening | `c397c2d` | 1239 | 1179 | 60 | 0 | 161.13s |
| `prep/0.4.6` final tested code | `dc3b096` | 1249 | 1190 | 59 | 0 | 157.22s |

- **After hardening:** **1190 passed, 59 skipped, 0 failed** (1249 collected).
- **Before hardening on prep:** 1179 passed, 60 skipped, 0 failed (1239 collected).
- **Related targeted suites:** 153 passed in 7.04s across `test_history_delete`, `test_engine`, `test_api`, `test_agent_api`, `test_upscale_chain`, `test_krea_kromoss_realism`, `test_render_regressions`, `test_fasth3_omni`, and `test_fasth3_singularity_contract`.
- **Collection delta:** +10 history-delete tests; one previously skipped test passed in the final run.

The three failures on the `origin/main` baseline are pre-existing local-environment failures and are green on the prep candidate:

1. `tests/test_api.py::test_licensed_model_needs_acceptance_before_download` - other local Shuttrr homes changed the download state; isolated in `655ee30`.
2. `tests/test_drama3_catalog.py::test_fish_downloads_only_once_every_pinned_file_is_on_hugging_face` - same other-homes pollution; isolated in `655ee30`.
3. `tests/test_upscale.py::test_measure_zoom_on_known_push` - newer FFmpeg rejected `select`/`vsync` usage; fixed with `fps_mode` in `9e14a1a`.

### Swift verification

- `swift build` in `app/Shutter` succeeds, compiling the Mac app including `EngineStore.swift` (full build succeeded; cached rebuild 0.18s).
- `swift test --filter HistoryDeleteTests` could not run because the active CommandLineTools-only toolchain cannot resolve `XCTest` (`unable to resolve module dependency: 'XCTest'`). The Swift test target is therefore **not verified locally**; run `HistoryDeleteTests` and `KreaKromossOptionsTests` with a full Xcode toolchain or CI before release.

## Branch and merge state

| Branch / ref | Tip | Merge base vs `origin/main` | Ahead / behind `origin/main` | State and where merged |
| --- | --- | --- | --- | --- |
| `origin/main` | `22a8b6c` (tag `v0.4.5`) | - | 0 / 0 | Unchanged remote base. Only remote ref; nothing pushed. |
| `prep/0.4.6` | `dc3b096` + docs-only report commit | `22a8b6c` | 12 ahead (11 code + 1 report) / 0 behind | Local integration branch containing all three feature sets. Clean worktree. Not pushed. |
| `sarthakrawool/shuttrr-engine-ui` | `d6e42f9` | `3276e79` | 1 ahead / 36 behind | Owner's 15-file history-delete work was committed here first (`d6e42f9`, +1339/-26), then cherry-picked to `prep/0.4.6` as `4f234b9` (same 15-file change shape). Not merged directly. Stale; do not merge again. |
| `fix/singularity-ref2va-turbo` | `5db8193` | `22a8b6c` | 5 ahead / 0 behind | Merged into `prep/0.4.6` by merge commit `47727cf` (5 commits: `2c60c60`, `9e14a1a`, `655ee30`, `05e7ae2`, `5db8193`). Clean, no conflicts. Branch pointer unchanged. |
| `sarthakrawool/shuttrr-local-deploy` | `5db8193` | `22a8b6c` | 5 ahead / 0 behind | Same commit as `fix/singularity-ref2va-turbo`; content merged via `47727cf`. Branch pointer unchanged. |
| `sarthakrawool/krea-kromoss-realism-toggle` | `3de6957` | `22a8b6c` | 2 ahead / 0 behind | Merged into `prep/0.4.6` by merge commit `c397c2d` (2 commits: `63c469d`, `3de6957`). Clean; `63c469d` carried overlapping history-delete hunks that merged without duplication. Branch pointer unchanged. |
| `sarthakrawool/ideogram-snaptoon-stills` | `ef770d2` | `f2490d6` | 10 ahead / 30 behind | **Do not merge.** Stale duplicate lineage of the Ideogram 4.6 MLX work already shipped in v0.4.5; diff vs `origin/main` would remove/rewrite 225 files (mostly tests). |
| `sarthakrawool/ideogram4mlx-integration` | `ef770d2` | `f2490d6` | 10 ahead / 30 behind | Same stale tip as `ideogram-snaptoon-stills`; untouched, do not merge. |

### Merge order on `prep/0.4.6` (first-parent view)

1. `4f234b9` - cherry-pick of owner's history-delete work from `sarthakrawool/shuttrr-engine-ui`.
2. `47727cf` - merge of `fix/singularity-ref2va-turbo` (`5db8193`).
3. `c397c2d` - merge of `sarthakrawool/krea-kromoss-realism-toggle` (`3de6957`).
4. `dc3b096` - history-delete hardening and tests.
5. Docs-only commit adding this report.

### Other local branches (unchanged and outside 0.4.6)

- `main` = `549b712` (behind `origin/main` 41); `shuttrr-0.4.4-prep` = `01d7f38`; `shuttrr-0.4.5-prep` = `22a8b6c`.
- Ideogram pieces: `ideogram4mlx-contract` = `7502e1e`, `ideogram4mlx-core` = `f2490d6`, `ideogram4mlx-textenc` = `0fed53f`, `ideogram4mlx-vae` = `239f253`, `ideogram4mlx-weights` = `4f7ca16`, `sarthakrawool/ideogram-shuttrr-port` = `e5f5c98`.
- Avatar branches: `sarthakrawool/avatar-cuda-loader` = `d1ec300`, `sarthakrawool/avatar-windows-ui` = `11dbc44`, `sarthakrawool/avatar-windows-ui-tests` = `366cd0b`, `sarthakrawool/avatar-wsl-bootstrap` = `249e7c3`, `sarthakrawool/avatar-wsl-core` = `43d37ec`, `sarthakrawool/avatar-wsl-smoke` = `1ca67c0`.

No remote feature branches exist in this checkout; only `origin/main` is tracked remotely. No branch other than `prep/0.4.6` moved.

## Risks and gaps before public release

1. **Version still says `0.4.5.1`.** `pyproject.toml` and `shutter/__init__.py` both still report `0.4.5.1` (carried from the local 0.4.5.1 release commit). Bump to `0.4.6` before tagging or publishing; otherwise release metadata and app version will be wrong.
2. **Swift unit tests have not run locally.** `swift build` passes, but the active CommandLineTools-only toolchain lacks `XCTest`, so `HistoryDeleteTests` and `KreaKromossOptionsTests` were not compiled or executed. Run them with full Xcode/CI before release.
3. **No real model or GPU renders were run.** Per the task constraints, there were no model downloads, renders, or generation. Python tests validate contracts, option wiring, error paths, and concurrency with stubs; Krea/Kromoss and Ref2VA Turbo still need a real smoke render on the target Mac before shipping.
4. **History delete is serialized and DB-atomic, but not crash-atomic across SQLite and the filesystem.** SQLite row deletion is transactional and the in-process lock prevents delete/finish races. Log forgetting and output-file unlinking happen after the row transaction; an abrupt crash between those steps can leave an orphan file or log fragment. Files outside the output base, symlinks escaping it, inputs, model/work/cache/config files, and directories are intentionally skipped rather than deleted.
5. **Do not merge stale lineage branches.** `sarthakrawool/ideogram-snaptoon-stills` and `sarthakrawool/ideogram4mlx-integration` point at `ef770d2` and would regress already-shipped 0.4.5 work. `sarthakrawool/shuttrr-engine-ui` is 36 commits behind and its patch is already in prep via `4f234b9`; do not merge it again.
