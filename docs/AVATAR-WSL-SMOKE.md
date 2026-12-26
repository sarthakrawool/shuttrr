# Avatar deployment smoke test — Windows 11 + WSL2 Ubuntu + NVIDIA CUDA

`scripts/avatar_wsl_smoke.py` is a **no-generation** readiness check for the Shuttrr Avatar
deployment (LongCat-Video-Avatar 1.6, single-person image plus audio, model id
`longcat-avatar-cuda`). It answers one question before anyone spends GPU time or model weights:
is this Windows 11 + WSL2 Ubuntu + NVIDIA CUDA host ready to serve that model?

The script is read-only by design. It sends only `GET /v1/health` and `GET /v1/models`, and
runs only safe probe commands (`shutter --help`, `nvidia-smi --query-gpu=...`,
`ffmpeg -version`, `wsl.exe -l -v`, `test -e /dev/dxg`). It never uses a shell, never writes
files, and contains no code path to download or load a model, submit an inference job, or
cancel/kill an engine or render. A configured model is only looked up in the listing and is
never loaded.

## What is checked

| Check | PASS when | On failure |
|---|---|---|
| `env.wsl2` | Running inside WSL2, or a Windows host sees an Ubuntu WSL2 (VERSION 2) distro via `wsl.exe -l -v` | FAIL with PowerShell `wsl --install` / `wsl --set-version` hint (exit code `10`) |
| `env.cuda` | Inside WSL2, `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader` answers and `/dev/dxg` exists; on a Windows host the same probes are run inside the chosen WSL2 distro | FAIL with WSL NVIDIA driver / `wsl --update` / `/dev/dxg` hint (exit code `11`) |
| `env.ffmpeg` | `ffmpeg` is on PATH and `ffmpeg -version` succeeds (libx264 is reported when visible) | FAIL with `apt-get install -y ffmpeg` / `brew install ffmpeg` hint (exit code `12`) |
| `cli.help` | `shutter --help` exits 0 (found via `--shutter-bin`, `SHUTTER_BIN`, PATH, `~/.shutter/venv`, or inside WSL2 from a Windows host) | FAIL with install/`--shutter-bin` hint (exit code `13`) |
| `http.health` | `GET <url>/v1/health` returns JSON with `ok: true` | FAIL with start-engine / `--url` / `SHUTTER_URL` hint (exit code `13`) |
| `http.models` | `GET <url>/v1/models` returns a `models` list | FAIL with wait-for-engine hint (exit code `13`) |
| `model.longcat-avatar-cuda` | The configured model id appears in `GET /v1/models` without an adapter `error` | FAIL when listed with an adapter error (exit code `14`); absent -> SKIP by default, FAIL with `--require-model` (exit code `14`). `--model-id` checks a different configured id |

On macOS / native Linux (the MLX Mac path) the Windows/WSL2/CUDA checks are reported `SKIP`
and do not fail the run, so the same script stays useful and compatible on a Mac. A missing
`longcat-avatar-cuda` row on such a host is also a `SKIP` unless `--require-model` is passed.

Every check prints `PASS`, `SKIP` or `FAIL` with a detail line, and failures include an
actionable `hint:` line. The summary line and JSON `summary` carry `passed`, `skipped`,
`failed` and the resulting exit code.

## Modes

- `--mode auto` (default): uses `static` when `--fixture` is given, otherwise `live`.
- `--mode live`: probes this machine. On Windows 11 it delegates the WSL2, CUDA and CLI probes
  into the chosen WSL2 Ubuntu distro (`wsl.exe -d <distro> -- ...`); inside WSL2 Ubuntu it
  probes locally. Use `--wsl-distro NAME` to pick a distro, otherwise the first Ubuntu WSL2
  distro (falling back to the first WSL2 distro) is used. If `wsl.exe` is missing or WSL2 is
  absent, the run fails with exit code `10` and the PowerShell install hint.
- `--mode static` (alias `--mode local`): evaluates a JSON observation fixture offline. This is
  the CI / Mac path: it runs no process and opens no connection. Without `--fixture` the
  built-in healthy Windows 11 + WSL2 Ubuntu + RTX reference profile is used.

Common options: `--url` (default `SHUTTER_URL` or `http://127.0.0.1:8484`), `--api-key` (default
`SHUTTER_API_KEY`), `--shutter-bin` (default `SHUTTER_BIN`), `--model-id` (default
`longcat-avatar-cuda`), `--require-model`, `--timeout SECONDS` (per probe/request, default 8),
`--json` (one machine-readable JSON report including observations), and `--wsl-distro`.

## Usage

Inside WSL2 Ubuntu (or on a native Linux host with the engine running):

```sh
python scripts/avatar_wsl_smoke.py                      # live probe
python scripts/avatar_wsl_smoke.py --mode live --json   # machine-readable report
python scripts/avatar_wsl_smoke.py --require-model      # require longcat-avatar-cuda row
```

From Windows 11 PowerShell (probes WSL2, CUDA and CLI inside the Ubuntu distro):

```powershell
python scripts\avatar_wsl_smoke.py --mode live --wsl-distro Ubuntu-24.04
```

Static / offline CI or Mac (no engine, GPU or network required):

```sh
python scripts/avatar_wsl_smoke.py --mode static
python scripts/avatar_wsl_smoke.py --mode static --fixture path/to/captured-observations.json
python scripts/avatar_wsl_smoke.py --mode static --require-model
```

## Exit codes

| Exit code | Meaning |
|---|---|
| `0` | PASS — every mandatory check passed (`SKIP` allowed for optional items / non-target hosts) |
| `2` | Usage or fixture error (bad arguments, missing/unreadable/invalid fixture JSON) |
| `10` | WSL2 unavailable or WSL1 detected |
| `11` | NVIDIA CUDA unavailable in WSL2 (`nvidia-smi` failed, not found, or `/dev/dxg` missing) |
| `12` | ffmpeg unavailable or `ffmpeg -version` failed |
| `13` | CLI/HTTP readiness failure (`shutter --help`, `GET /v1/health`, `GET /v1/models`) |
| `14` | Required `longcat-avatar-cuda` model missing, or listed with an adapter error |

When multiple checks fail, all failures and hints are still printed, and the first failing
category in the order above decides the exit code (`env.wsl2`, `env.cuda`, `env.ffmpeg`,
`cli.help`, `http.health`, `http.models`, model).

## Static fixture format

A fixture is a JSON object with `schema: 1` and the keys `profile`, `platform`, `wsl2`, `cuda`,
`ffmpeg`, `cli`, `http` (see `REFERENCE_FIXTURE` in the script for a complete, passing
example). `platform.kind` must be one of `windows`, `wsl2`, `wsl1`, `other`. Invalid or
missing fixtures exit `2` with a message on stderr. The fixture is only data: evaluation is
pure and never acts on a model `state` (for example `not_loaded`), it only reports it.

## Manual one-beat acceptance test (separate authorization required)

The smoke test above **does not submit** any inference job. Acceptance of actual generation is
a separate, manual step and requires **separate owner authorization** before it is run. Nothing
in `avatar_wsl_smoke.py` executes the procedure below.

Procedure once separate owner authorization is granted:

1. Record the smoke test result first: `python scripts/avatar_wsl_smoke.py --mode live --json`
   must exit `0` with `model.longcat-avatar-cuda` PASS (use `--require-model` on the target
   host) and `GET /v1/health` showing idle (`engine_running: true`, `queued: 0`).
2. Prepare one authorized **one-beat** input set: a single-person portrait image and a short
   audio clip (one beat of speech), kept in a scratch folder outside the repo.
3. Submit exactly one request for `longcat-avatar-cuda` with that image and audio, using an
   idempotency key so a retry cannot queue a second render, and a request shape matching the
   documented single-person image + audio input. This submission is done by hand (or by an
   explicitly authorized separate tool), never by the smoke script.
4. Wait for that one request to reach `done` and inspect the single returned output clip:
   lip motion follows the audio beat, the picture is the supplied person, and no engine error
   or OOM is reported.
5. Leave the model/engine state as found (do not unload or restart on another user's behalf)
   and record the request id, smoke exit code, and clip path in the deployment notes.

Do not run the one-beat acceptance on shared or production hosts without the owner's
authorization, and do not turn it into an automated CI test: the CI path is `--mode static`.
