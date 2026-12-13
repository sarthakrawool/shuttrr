# Shuttrr 0.4.4 prep report

Branch `shuttrr-0.4.4-prep`, worktree
`/private/var/folders/rz/pm0ccc7577q1cpmws2xxydkc0000gn/T/opencode/shuttrr-044-integration`,
started from `origin/main` = `715d27e` (clean tree verified before any change).
Nothing pushed, tagged, published, installed, restarted, uploaded or rendered. The live engine
`~/.shutter/engine`, `config.json`, the running `shutter serve` and the installed app were not touched.
The main checkout `/Users/sarthakrawool/Documents/Programming/shuttrr` still has exactly its 7
unrelated peers/local-registry paths and they were never opened.

## Commits

| Tree | Branch | SHA | What |
|---|---|---|---|
| singularity-v2-port | `sarthakrawool/singularity-v2-port` | `01f8315` | all 10 modified + 4 untracked paths: Singularity V2 Ref2VA |
| ltx25-port | `sarthakrawool/ltx25-port` | `afa95c2` | the two dirty files: measured LTX card + tests |
| integration | `shuttrr-0.4.4-prep` | see `git log` | merges + 0.4.4 prep |

Integration history (oldest first):

1. `715d27e` — base (`origin/main`, Qwen-Image-2.1)
2. merge **shuttrr-engine-ui** — clean, no conflicts
3. merge **ltx25-port** — clean, no conflicts (it already carried the Qwen base)
4. merge **singularity-v2-port** — 2 conflicts, resolved below
5. 0.4.4 prep commit — version bump, release notes, README rows + docs links, Ideogram deferral
   note, build-check note

## Conflicts and how they were resolved

- `shutter/core/registry.py` — both branches added a line at the same anchor. Kept **both**:
  `"ltx25": "shutter.adapters.ltx25:Ltx25Adapter"` and
  `"singularity-v2-ref2va": "shutter.adapters.fasth3:FastH3Adapter"` (union, no line dropped).
- `shutter/core/catalog.py` — both appended an entry where the HTMX/FastH3 block ends. Kept **both**
  full entries: the LTX-2.5 card (with `LTX25_LICENCE`, `_LTX25_STUDIO`, `LTX25_CHECKED` and the
  measured `checked_on`) and the `singularity-v2-ref2va` card, each with its own closing brace. The
  `qwen-image-2.1-q4` card and `QWEN_IMG21_Q4` pin from the base are untouched below them. The live
  engine's `catalog.py` was **not** copied in wholesale.
- `tests/test_catalog.py` and `README.md` merged automatically with both branches' blocks intact;
  verified by test names (`test_singularity_v2_*`, `test_ltx25_row_uses_the_measured_device_runs`)
  and by the README diff.
- `shutter/core/request_options.py` had **no conflict**: the engine-ui branch never touches it, the
  singularity branch never touches it, so only the LTX branch's block is present. Nothing to union.
  Consequence recorded as a known gap: `singularity-v2-ref2va` still has **no request-options
  surface** (`editable: false`, empty sizes/limits), so the app cannot pick its size, steps or frames.

## Tests (this integration worktree, no ML inference, no render)

Focused:
`PYTHONPATH=/Users/sarthakrawool/.cache/uv/archive-v0/PtQkuhT3EyVlzHUZ/lib/python3.12/site-packages:<worktree> ~/.shutter/venv/bin/python -m pytest tests/test_catalog.py tests/test_request_options.py -q`
→ **49 passed** in 1.07 s (47 after ltx, 49 after singularity)

Full: `… -m pytest tests -q` → **1 failed, 1002 passed, 51 skipped** in 147.28 s.
The only failure is the pre-existing `tests/test_upscale.py::test_measure_zoom_on_known_push`:
`/opt/homebrew/bin/ffmpeg` **9.1** rejects `-vsync 0` ("Unrecognized option 'vsync'"), exit 8 —
reproduced standalone here, so ffmpeg 9.1 is the cause; no branch changed it.

## Ideogram 4.6

Deferred. Blockers documented in `notes/ideogram-4.6-deferred-from-0.4.4.md`: six committed
`122,019,968 B` golden `.npy` files (74 goldens, 881 MB total) over GitHub's 100 MB hard limit with
no `git-lfs`/`git-filter-repo` installed, root `THIRD_PARTY_NOTICES.md` never updated for it, and
the Ideogram Non-Commercial Model Agreement capping commercial use at US$1M revenue. No history
rewritten, nothing installed. `ideogram-snaptoon-stills` is the same commit plus a throwaway
`.looktest-pass1-2026-12-08/` folder.

## Build check

`scripts/release.sh` read only. It refuses today because
`app/Shutter/.build/artifacts/sparkle/Sparkle/bin/sign_update` is missing (there is no
`app/Shutter/.build`); `swift package resolve` in `app/Shutter` fetches Sparkle 2.6.0 over the
network and produces it, and signing then needs the login Keychain (account `shuttrr`). Not a
purely local build, so nothing was built or installed. Details and the exact remaining commands:
`notes/build-check-0.4.4.md`.
