# Shuttrr 0.4.4 — release preflight

Date: 2026-12-14. Branch `shuttrr-0.4.4-prep` (base `715d27e`, `origin/main`, with Qwen-Image-2.1), worktree
`/private/var/folders/rz/pm0ccc7577q1cpmws2xxydkc0000gn/T/opencode/shuttrr-044-integration`.

Nothing was tagged, pushed, published, installed or restarted in preparing this branch. The live engine
(`~/.shutter/engine`, `config.json`, the running `shutter serve` and the installed app) was not touched, and no
render or queue entry was touched. The main checkout's unrelated peers/local-registry work was never opened.

## Version consistency (verified, not assumed)

| Where | Value | How it was checked |
|---|---|---|
| `pyproject.toml` | 0.4.4 | `sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml` |
| `shutter/__init__.py` | 0.4.4 | `__version__` |
| built `Shuttrr.app` `Info.plist` | 0.4.4 | `CFBundleShortVersionString` **and** `CFBundleVersion` from a real build of this tree |
| `RELEASE_NOTES-0.4.4.md` | 0.4.4 | `scripts/release.sh … --check` looks for the version string |

`app/scripts/build_app.sh` used to hard-code a fallback of `0.4.3` for `CFBundleShortVersionString`/`CFBundleVersion`
when `SHUTTER_VERSION` was not exported — a hand build could ship a 0.4.4 engine labelled 0.4.3. It now reads the
version from `shutter/__init__.py`, refuses to build if `pyproject.toml` disagrees, and a build both with and without
`SHUTTER_VERSION=0.4.4` was checked to produce `0.4.4` in the bundle.

Versioned separately on purpose (not the release version, not release blockers):
`integrations/comfyui/pyproject.toml` + `PACK_VERSION` = 0.4.3 (the ComfyUI pack is published from its own repo and
reports itself as `comfyui-shutter/0.4.3`), and `daemon/Cargo.toml` = 0.4.3 (`shutterd`, `publish = false`).
Bump them in their own change if you want them to track the engine; changing the pack version means updating
`tests/test_comfyui_pack.py`.

## What was fixed for this release

1. **`scripts/release.sh` can run.** Its Sparkle tool was missing because `app/Shutter/.build` had never been
   resolved. `swift package resolve` in `app/Shutter` now fetches Sparkle 2.10.1 and
   `app/Shutter/.build/artifacts/sparkle/Sparkle/bin/sign_update` exists (universal binary, `--help` and signing
   both checked). The script now:
   - resolves Sparkle itself when `sign_update` is absent (network: github.com), or uses a copy from an official
     Sparkle release via `SPARKLE_SIGN_UPDATE=/path/to/sign_update`;
   - replaces the old check-after-build order, so a missing tool or key fails **before** a 30-second app build;
   - accepts the Keychain key (account `shuttrr`) or an exported key as `SPARKLE_ED_KEY_FILE` /
     `SPARKLE_ED_KEY_SECRET` (Sparkle's `--ed-key-file`), and **stops** when neither exists: no signature is faked,
     no placeholder or zero-length enclosures are ever written;
   - verifies the signature twice: `sign_update --verify` against the signing key, then independently against the
     app bundle's own `SUPublicEDKey` (`scripts/sparkle_ed25519.py`, RFC 8032, standard library only). A signature
     made with the wrong key would be accepted by `--verify` but refused by every installed copy; it now stops the
     release instead of publishing a dead feed;
   - checks the key **before building** by signing a throwaway probe file and verifying that signature against the
     public key in `app/scripts/build_app.sh` — so a Keychain key, exported key or secret that is not the app's
     signing key fails in seconds, not after a build and the DMG step;
   - has `--check`: versions, `pyproject.toml` parse, notes file, `sign_update`, signing key and a real probe
     signature against `SUPublicEDKey`; it builds no app and writes no release artifact.
2. **`app/scripts/build_app.sh`** derives the bundle version (see above) instead of defaulting to 0.4.3.
3. **`tests/test_longcat_adapter.py`** had a machine-dependent test: the load estimate's rung is chosen against this
   Mac's *currently free* memory (no run context in the test), so on a 64 GB Mac with ~36 GB free the "big Mac"
   plan stepped down to a rung smaller than the "small Mac" plan and `small.peak <= big.peak` failed. The test now
   pins the budget (`budget_for` → 48 GB) so the assertion measures the estimate, not what else is running. This
   was a latent flake in the branch, unrelated to these changes; it now passes deterministically.
4. **`tests/test_sparkle_ed25519.py`** pins the verifier to the three RFC 8032 section 7.1 vectors, a tamper case, a
   non-canonical-S case, the key-file formats, and — when Sparkle is resolved — a signature made by Sparkle's own
   `sign_update`.

The 0.4.4 blurb, README Models rows (LTX-2.5, Singularity V2, both explicitly **local only, no download package**)
and the Docs links to `docs/LTX25.md` / `docs/SINGULARITY-V2.md` were already in the prep commit and were left as
they are.

## What still needs a human

1. **The Sparkle EdDSA signing key is not on this Mac** (the one real blocker). `security find-generic-password -s
   https://sparkle-project.org -a shuttrr` finds no such item, and `sign_update --account shuttrr` reports "Signing
   key not found"; there was no `.build` tree at all before this run, so nothing here can sign an update that
   installed copies will accept. The app ships `SUPublicEDKey =
   cZ1DWyQsPXMgUcka1hXcDzXrynsRoj9cIzPzDmB2MOk=`; the private key must be the one whose public half is that value.
   - Restore it into the login Keychain (Sparkle's `generate_keys` writes there; import your backup/export of the
     existing key), **or** export it and run the release with
     `SPARKLE_ED_KEY_FILE=/path/to/base64-seed` (or `SPARKLE_ED_KEY_SECRET`). `scripts/release.sh 0.4.4 --check`
     prints whether the key it found matches `SUPublicEDKey` before anything is built.
   - **Do not generate a new key** unless you accept changing `SUPublicEDKey` too: every installed 0.4.3 copy trusts
     the old public key and would refuse a 0.4.4 update signed with a new one (they would need a manual reinstall).
     The guard in the script fails the release rather than let that happen silently.
2. **The DMG step needs the desktop.** `app/scripts/build_app.sh --dmg` mounts `/Volumes/Shuttrr` (must not already
   be mounted) and drives Finder through `osascript` to write the window layout, so the first run may show a macOS
   Automation permission prompt and briefly open a Finder window. This run built and ad-hoc-signed the app
   (`0.4.4`, `sign_update` found, signature chain tested) but deliberately did not run the DMG step: it takes over
   the desktop, and publishing was out of scope.
3. **GitHub access**: `gh auth status` must show an account that can write `sarthakrawool/shuttrr`, and the machine
   needs network access to github.com at publish time.

## Commands that finish the release (each of the last two needs your typed yes)

```sh
cd "/private/var/folders/rz/pm0ccc7577q1cpmws2xxydkc0000gn/T/opencode/shuttrr-044-integration"

# 0. read-only check: versions, notes, Sparkle tool, and a throwaway probe signature against the app's key
#    (builds nothing, writes no release artifact)
scripts/release.sh 0.4.4 --notes RELEASE_NOTES-0.4.4.md --check

# 1. build + DMG + zip + EdDSA signature + appcast, nothing published
#    (needs the key from item 1 above; prints the exact `gh release create` it would run)
swift package resolve            # only needed if app/Shutter/.build is gone; the script also does this itself
scripts/release.sh 0.4.4 --notes RELEASE_NOTES-0.4.4.md

# 2. TYPED YES — push the release commit to main (origin/main is what users install from)
git push origin shuttrr-0.4.4-prep:main

# 3. TYPED YES — tag v0.4.4 on the pushed commit and create the GitHub release as Latest,
#    uploading Shuttrr.dmg, Shuttrr.zip and appcast.xml
scripts/release.sh 0.4.4 --notes RELEASE_NOTES-0.4.4.md --publish
```

`--publish` refuses to run unless the tracked tree is clean and `HEAD` equals the freshly fetched `origin/main`, then
runs exactly:

```sh
gh release create v0.4.4 app/build/release/0.4.4/Shuttrr.dmg app/build/release/0.4.4/Shuttrr.zip \
    app/build/release/0.4.4/appcast.xml --repo sarthakrawool/shuttrr --target "$(git rev-parse HEAD)" \
    --title "Shuttrr 0.4.4" --latest --notes-file RELEASE_NOTES-0.4.4.md
```

That call creates the `v0.4.4` tag on GitHub at that commit (so no separate `git push origin v0.4.4` is needed), and
`--latest` makes `https://github.com/sarthakrawool/shuttrr/releases/latest/download/appcast.xml` — the feed baked
into the app — serve this update. If you prefer the tag pushed from the Mac first, do `git tag -a v0.4.4 -m "Shuttrr
0.4.4" && git push origin main v0.4.4` and then the same `gh release create`.

## Deliberately not in 0.4.4

- **Ideogram 4.6**: six committed golden arrays of 122,019,968 B each (GitHub's hard limit is 100 MB, there is no
  LFS), root `THIRD_PARTY_NOTICES.md` never updated for it, and its licence caps commercial use at USD 1M revenue.
  See `notes/ideogram-4.6-deferred-from-0.4.4.md`. Nothing from that branch is on this one.
- **No download packages / HF uploads**: LTX-2.5 and Singularity V2 stay local-only (`files: []`, no one-click
  wording in README or the notes). Qwen-Image-2.1 already publishes through mflux. Nothing to upload.

## After publishing (separate decision, not part of the release commands)

Installing 0.4.4 into `~/.shutter/engine` and restarting `shutter serve` / the app is a later step and is **not**
done here. Before that install, reconcile the live engine's catalog patch (measured LTX/Singularity cards, live only)
and the local main checkout's peers/local-registry work — otherwise the install overwrites them.

## What this run verified (evidence)

- `swift package resolve` in `app/Shutter` → Sparkle 2.10.1, `sign_update` at
  `app/Shutter/.build/artifacts/sparkle/Sparkle/bin/sign_update` (it was fetched from SwiftPM's cache; the network
  allowed it).
- `app/scripts/build_app.sh` built and ad-hoc-signed `Shuttrr.app` from this tree; `CFBundleShortVersionString` and
  `CFBundleVersion` are both 0.4.4 with and without `SHUTTER_VERSION` exported; the bundle's `SUPublicEDKey` is
  `cZ1DWyQsPXMgUcka1hXcDzXrynsRoj9cIzPzDmB2MOk=`.
- Signature chain on a real `ditto` zip of that app, using a throwaway key: `sign_update` signed it, `sign_update
  --verify` accepted it, `scripts/sparkle_ed25519.py` accepted it under the throwaway public key, and **rejected** it
  under the app's `SUPublicEDKey` — i.e. the new guard fires exactly where a wrong key would otherwise publish a
  feed that every install refuses.
- **End-to-end dry run of `scripts/release.sh 0.4.4 --notes RELEASE_NOTES-0.4.4.md`** on this tree, with a throwaway
  key whose public half temporarily replaced `ED_PUBLIC_KEY` (both files were restored byte-for-byte afterwards and
  the output deleted): it built the app (bundle version 0.4.4, `SUPublicEDKey` = the probe key), zipped it, signed
  it, verified the signature with Sparkle and against the bundle key, wrote `appcast.xml` (`sparkle:version` and
  `sparkle:shortVersionString` 0.4.4, enclosure length 6,365,674 = the zip's size, release notes inlined, signature
  verifies), printed the SHA-256s and the exact `gh release create` command, and did not publish. The DMG branch
  (`build_app.sh --dmg`, unchanged from earlier releases) was not exercised in the dry run because it mounts
  `/Volumes/Shuttrr` and drives Finder; that is item 2 under "What still needs a human".
- `scripts/release.sh 0.4.4 --notes RELEASE_NOTES-0.4.4.md --check` on this Mac: versions, notes and `sign_update` ok;
  the only `FAIL` is the missing signing key (item 1). With a throwaway key file or `SPARKLE_ED_KEY_SECRET` it
  additionally reports that the key is not the app's `SUPublicEDKey` instead of proceeding, and a malformed key file
  is reported as unable to sign. No build starts in any of those cases.
- `scripts/release.sh 0.4.4 --notes RELEASE_NOTES-0.4.4.md` with no key stops with the "no Sparkle EdDSA signing key"
  error before building anything.
- Full test suite (`PYTHONPATH=…/site-packages:$PWD ~/.shutter/venv/bin/python -m pytest tests -q`):
  **`1 failed, 1011 passed, 51 skipped in 160.80s`**. The only failure is the pre-existing
  `tests/test_upscale.py::test_measure_zoom_on_known_push` (this Mac has ffmpeg 9.1, which removed `-vsync 0`); it is
  unrelated to 0.4.4 and to the release scripts. The earlier run of this same suite also caught
  `tests/test_longcat_adapter.py::test_adapter_load_estimate_is_sized_for_480p_on_a_small_mac` failing on this
  machine because the adapter sizes its rung from live free memory (~35.6 GB here); the test now pins
  `ad.budget_for → 48 GB` and passes everywhere.
