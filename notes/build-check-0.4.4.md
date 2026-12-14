# 0.4.4 build check — what `scripts/release.sh` needs, and why nothing was built

> **Superseded for the current state (2026-12-14, later the same day):** `scripts/release.sh` was made runnable on
> branch `shuttrr-0.4.4-prep`. `swift package resolve` did fetch Sparkle 2.10.1, so
> `app/Shutter/.build/artifacts/sparkle/Sparkle/bin/sign_update` now exists (it is gitignored build output), and the
> script resolves it automatically, accepts an exported key via `SPARKLE_ED_KEY_FILE`/`SPARKLE_ED_KEY_SECRET`, and
> refuses to sign when no key is present. The one remaining human input is the Sparkle EdDSA private key itself: it
> is **not** in this Mac's login Keychain (`security find-generic-password -s https://sparkle-project.org -a
> shuttrr` finds nothing), so no update
> can be signed here. Current status, evidence and the exact publish commands: `RELEASE-PREFLIGHT.md` at the repo
> root. The text below records the original, read-only check.

Date: 2026-12-14. `scripts/release.sh` was **read only**. It was not run, with or without
`--publish`, nothing was signed, no app was built or installed. No dependency was installed.

## What the script does, in order

1. Parses `VERSION`, `[--notes FILE]`, `[--publish]`; refuses to run without a version.
2. **Version agreement check** (lines 45–49): `shutter/__init__.py`'s `__version__` and
   `pyproject.toml`'s first `version =` must both equal VERSION. Both are now `0.4.4`, so this passes.
3. **`pyproject.toml` parses** (`tomllib`, line 52) — it does, version 0.4.4.
4. `SHUTTER_VERSION="$VERSION" app/scripts/build_app.sh --dmg` — bundles the engine into
   `app/build/Shuttrr.app` and builds the DMG. `app/scripts/build_app.sh` runs
   `swift build -c release` in `app/Shutter` (line 35), then `--show-bin-path`.
5. **`sign_update` presence check** (line 58): needs
   `app/Shutter/.build/artifacts/sparkle/Sparkle/bin/sign_update`, and the script's own error says
   what to do: `run swift package resolve in app/Shutter`.
6. Reads `CFBundleShortVersionString` from the built app's `Info.plist` and requires it to equal
   VERSION (the plist value comes from `SHUTTER_VERSION` at build time, so no source file hard-codes it).
7. Checks the bundle's `Resources/engine/pyproject.toml` parses.
8. EdDSA-signs `Shuttrr.zip` with `sign_update --account shuttrr`, then verifies the signature.
   The private key lives only in this Mac's login Keychain (account `shuttrr`).
9. Renders `--notes` into the appcast description (`- ` lines become list items, other lines
   paragraphs) and writes `app/build/release/0.4.4/{Shuttrr.dmg,Shuttrr.zip,appcast.xml}`.
10. Prints the `gh release create v0.4.4 …` command; with `--publish` it first insists on a clean tree
    and `HEAD == origin/main`, then tags and publishes as Latest.

## The two blockers, as they stand here

- **`sign_update` is missing.** `app/Shutter/.build` does not exist at all in this worktree (and not in
  the main checkout either), so `SPARKLE_BIN/sign_update` is absent and step 5 would `die`.
- **`swift package resolve` is needed first.** `app/Shutter/Package.swift` declares
  `.package(url: "https://github.com/sparkle-project/Sparkle", from: "2.6.0")`; resolving it fetches
  Sparkle **over the network** and produces `.build/artifacts/sparkle/Sparkle/bin/sign_update`.
  The toolchain itself is present (`/usr/bin/swift`, `/usr/bin/xcodebuild`, `/usr/bin/swiftc`).

## Why no local build was attempted

- It is not a purely local build: `swift build` / `swift package resolve` downloads the Sparkle
  package from GitHub, which is a network **install**, out of scope for this prep step.
- Signing then needs the login Keychain (`--account shuttrr`), i.e. a keychain prompt.
- `build_app.sh --dmg` also writes a 24 MB app into `app/build/` and can touch the shell's environment;
  the owner's own build box (or a later explicit step) should do it.

## Commands still needed, once the owner gives a typed yes

```sh
cd <merged worktree>                      # e.g. the 0.4.4 checkout on main
swift package resolve                     # in app/Shutter — network fetch of Sparkle
scripts/release.sh 0.4.4 --notes RELEASE_NOTES-0.4.4.md          # build + sign + appcast, no publish
scripts/release.sh 0.4.4 --notes RELEASE_NOTES-0.4.4.md --publish # tag v0.4.4 + gh release create, Latest
git push origin main v0.4.4               # the script tags locally; origin is what users install from
```

The non-publish run prints the exact `gh release create` command it would use and refuses to continue
without a clean tree and `HEAD == origin/main`, so `--publish` must run on the pushed commit.
