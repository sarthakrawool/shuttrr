# Windows 11 + WSL2 (NVIDIA CUDA)

This page covers the Windows launcher for **LongCat-Video-Avatar 1.6** (single-person image +
audio) using WSL2 Ubuntu and NVIDIA CUDA. It is self-contained under `scripts/windows/` and does
not change the existing macOS install or the engine's Python modules.

The Windows scripts only prepare software and register a configuration entry. They **never**
install the NVIDIA Windows host driver, a Linux GPU driver, the CUDA toolkit, or PyTorch/CUDA
packages, **never** stop or restart another process, and **never** submit a job. The bootstrap
never downloads model weights for Windows; weights and official PyTorch/CUDA pins are supplied
by you.

The engine revision installed into WSL must provide the `longcat-avatar-cuda` model
family/adapter (the coordinator integrates that registry contract). This launcher registers
that ID explicitly and never falls back to the Mac MLX model downloads.

## Prerequisites

- Windows 11 with WSL2 and a WSL2 Ubuntu distribution, **Ubuntu 22.04 or newer** (Ubuntu 24.04
  recommended), on x86_64. WSL1 and older Ubuntu releases are rejected with a clear message.
- An NVIDIA GPU with a current **NVIDIA Windows host driver** that includes WSL CUDA support.
  Inside WSL2 that appears as `/dev/dxg` plus `nvidia-smi` (for example under
  `/usr/lib/wsl/lib`). Update the driver yourself with the normal NVIDIA Windows installer;
  do not install Linux NVIDIA/CUDA drivers or CUDA packages inside WSL.
- Python 3.11 to 3.13 inside WSL, or internet access so the bootstrap can download `uv` and
  create a private Python 3.12. `ffmpeg` is used when present; otherwise the bootstrap installs
  the private `imageio-ffmpeg` package into the engine venv and links `~/.shutter/bin/ffmpeg`.
- A checkout of this repository on Windows (the launcher translates paths with `wslpath` for
  read-only source access). State, venvs and models must remain on the Linux filesystem
  (`~/.shutter` by default), not on `/mnt/<drive>`.

Set up Ubuntu in Windows PowerShell if needed (the scripts do not do this for you):

```powershell
wsl.exe --install -d Ubuntu-24.04
wsl.exe --set-default-version 2
wsl.exe -l -v
```

## Quick start from Windows PowerShell

Open PowerShell in the repository root. A path with spaces is safest in single quotes:

```powershell
cd 'C:\Users\you\src\shuttrr'
powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1
```

The first run checks the Windows host GPU, boots the selected Ubuntu distro, runs the WSL
bootstrap, registers `longcat-avatar-cuda`, and then runs the engine in the foreground on
`http://127.0.0.1:8484/` (it opens the dashboard in your browser after a few seconds). Press
Ctrl+C in that window to stop the foreground engine. There is no background daemon or
auto-submit.

Useful options:

```powershell
# Diagnose only; changes nothing and creates no state directory.
powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1 -Check

# Choose a named distro and port; paths with spaces stay in single quotes.
powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1 -Distro 'Ubuntu-24.04' -Port 8484

# Let the WSL bootstrap apt-install only python3-venv ffmpeg ca-certificates curl tar.
powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1 -InstallPrereqs

# Register manually provisioned weights (a WSL Linux path, not C:\).
powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1 `
  -WeightsDir '/home/you/.shutter/models/longcat-avatar-cuda'

# After you have reviewed official runtime pins and saved them in a requirements file:
powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1 `
  -RuntimeRequirements 'C:\Users\you\src\shuttrr\requirements-cuda.txt'

# Serve an existing install without running the bootstrap (useful for tests/diagnostics).
powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1 -SkipBootstrap -NoBrowser
```

PowerShell option notes:

- `-Distro NAME` selects a WSL distro. With no flag the launcher uses the default distro only
  if it is Ubuntu; otherwise it uses the only Ubuntu distro, and otherwise lists the installed
  distros and asks for `-Distro`.
- `-ShutterHome DIR` and `-WeightsDir DIR` are **absolute WSL Linux paths** such as
  `/home/you/.shutter`. Windows drive paths (`C:\...`), UNC paths, relative paths, `/`, and
  `/mnt/...` state paths are rejected. The defaults are `~/.shutter` and
  `~/.shutter/models/longcat-avatar-cuda`.
- `-RuntimeRequirements PATH` may be a WSL `/...` path or a Windows path (including a relative
  path); the launcher translates Windows paths with `wslpath -a -u --` before calling
  `bootstrap-wsl.sh`. Quote paths containing spaces with single quotes (or escape embedded
  single quotes by doubling them in PowerShell: `'it''s here'`). Windows paths are not accepted
  for state directories.
- `-Port N` defaults to `8484` and accepts `1` to `65535`.
- `-SkipGpuCheck` bypasses host/WSL GPU diagnostics for that run (diagnostics only; it installs
  nothing). `-NoBrowser` prevents automatic browser launch. `-Help` prints usage.
- `-Check` runs the Windows host GPU check plus `bootstrap-wsl.sh --check` and exits 0 only if
  both pass. `-SkipBootstrap` refuses to install/repair; it serves only when the engine is
  already installed and returns exit code 4 when it is missing.

## Alternative: run the Linux bootstrap inside WSL

From an Ubuntu WSL shell, run the script against the read-only repository (a `/mnt/c/...`
source path is fine; writable state is not):

```bash
bash /mnt/c/Users/you/src/shuttrr/scripts/windows/bootstrap-wsl.sh --check
bash /mnt/c/Users/you/src/shuttrr/scripts/windows/bootstrap-wsl.sh
bash /mnt/c/Users/you/src/shuttrr/scripts/windows/bootstrap-wsl.sh \
  --runtime-requirements /mnt/c/Users/you/src/shuttrr/requirements-cuda.txt
bash /mnt/c/Users/you/src/shuttrr/scripts/windows/bootstrap-wsl.sh --status
bash /mnt/c/Users/you/src/shuttrr/scripts/windows/bootstrap-wsl.sh --serve
```

Bootstrap options mirror the launcher: `--port N`, `--home DIR`, `--weights DIR`,
`--runtime-requirements FILE`, `--source DIR`, `--copy`, `--reinstall`, `--install-prereqs`,
`--skip-gpu-check`, and `--help`.

Environment variables are also supported for scripted setups:
`SHUTTER_HOME`, `SHUTTER_CUDA_RUNTIME_DIR`, `SHUTTER_CUDA_RUNTIME_VENV`,
`SHUTTER_RUNTIME_REQUIREMENTS`, and `SHUTTER_ENGINE_SOURCE`. Writable paths (home, engine venv,
runtime directory/venv, weights) reject `/mnt/...`; read-only inputs (engine source and the
requirements file) may live under `/mnt/...`. A relative path or a path containing backslashes
is rejected for all of them. `--copy` copies the engine source to `<home>/engine` (excluding
`.git`, `__pycache__`, `*.pyc`, and `*.egg-info`) and refuses a source/target nesting mistake.
Existing broken or old venvs/copies/private ffmpeg files are moved aside with `.broken-<time>`
or `.old-<time>` suffixes rather than deleted.

## What the bootstrap installs now vs. what is pending

| Piece | When | Details |
| --- | --- | --- |
| Engine venv | Now | `<home>/venv` with Python 3.11-3.13 (system Python preferred, 3.12/3.13/3.11 order, else `uv` private Python 3.12). Installs the engine editable (`pip install -e <source>`) **without** the `[mlx]` extra. Reuses a working install unless `--reinstall`. |
| `ffmpeg` | Now | Uses system `ffmpeg` when available; otherwise installs `imageio-ffmpeg` into the engine venv and links `<home>/bin/ffmpeg`. |
| Separate CUDA runtime venv | Now (empty) | `<home>/cuda-runtime/venv`, deliberately separate from the engine venv. Installs packages only when given `--runtime-requirements FILE` (or `SHUTTER_RUNTIME_REQUIREMENTS`). Without a file it stays empty and prints `PENDING`: the bootstrap never guesses or auto-installs PyTorch/CUDA pins. |
| Config registration | Now | Creates `config.json` with `shutter init` if missing, then merges `longcat-avatar-cuda` with `adapter: "longcat-avatar-cuda"` and a weights `dir` (default `models/longcat-avatar-cuda`). Existing top-level keys, other models, model `options`, unknown keys, and an existing `dir` are preserved unless `--weights` is given explicitly. An existing configured `dir` on `/mnt` or a Windows path is rejected. |
| Official PyTorch/CUDA runtime pin | **Pending / supplied by you** | Put the reviewed official LongCat-Video-Avatar 1.6 CUDA runtime requirements in a file you pass to `--runtime-requirements`. They are installed with the runtime venv Python only; the engine venv is not changed. Rerunning the bootstrap is idempotent and reinstalls that requirements file into the runtime venv. |
| LongCat-Video-Avatar 1.6 CUDA weights | **Pending / provision manually** | Bootstrap never downloads weights and never defaults to the Mac MLX catalog. It prints `Weights: present` or `Weights: missing - provision ... manually`. Place the official weights in the configured Linux directory yourself. |
| Optional `~/.local/bin/shutter` link | Now (default home only) | When the home is exactly the default `~/.shutter`, links `<home>/venv/bin/shutter` there. It refreshes an existing symlink but never overwrites a real file, and leaves other homes untouched. |

`--install-prereqs` runs only these Ubuntu packages through `sudo` (never GPU/CUDA drivers):

```bash
sudo apt-get update
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  python3-venv ffmpeg ca-certificates curl tar
```

## Provision the CUDA model weights manually

The bootstrap registers the model ID but does not fetch weights. After installing, create the
weights directory on the Linux filesystem and copy the official LongCat-Video-Avatar 1.6 CUDA
weights there from your own licensed download (for example with `rsync` or File Explorer/WSL):

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1 `
  -WeightsDir '/home/you/.shutter/models/longcat-avatar-cuda'
```

or inside WSL:

```bash
mkdir -p /home/you/.shutter/models/longcat-avatar-cuda
# Optionally pass --weights '/home/you/weights/longcat-avatar-cuda' on the next bootstrap run.
```

The generated `config.json` entry looks like this (other keys are preserved):

```json
"models": {
  "longcat-avatar-cuda": {
    "adapter": "longcat-avatar-cuda",
    "dir": "/home/you/.shutter/models/longcat-avatar-cuda"
  }
}
```

If the directory is absent the bootstrap reports `Weights: missing` and leaves the entry ready.
Do not place weights under `/mnt/c/...` or another Windows drive path; the bootstrap rejects
that for state and weights so the model stays on the fast Linux filesystem.

## Status, serving, and exit codes

In normal mode the launcher first probes the port from inside WSL with the bootstrap's
`--status` mode. That probe reads `api_key` from `<home>/config.json` if present and sends
`Authorization: Bearer <api_key>` to loopback `GET /v1/health` (must be HTTP 200 with JSON
`{"ok": true}`) and then `GET /v1/system` (must be HTTP 200 JSON). It is strictly read-only.

- An already healthy Shuttrr engine on the port opens the dashboard in the browser **without
  restarting** the engine and exits 0.
- Any other service or an unhealthy response on that port exits **2** and nothing is stopped,
  restarted, or changed.
- A free port runs the idempotent bootstrap (unless `-SkipBootstrap`) and then starts
  `<home>/venv/bin/shutter serve --host 127.0.0.1 --port <port>` in the foreground with
  `--serve`, which exports `SHUTTER_HOME`, `SHUTTER_CUDA_RUNTIME_DIR`,
  `SHUTTER_CUDA_RUNTIME_VENV`, `SHUTTER_CUDA_RUNTIME_PYTHON` and prepends
  `/usr/lib/wsl/lib` to `PATH` if needed. The engine listens only on loopback.
- The launcher never installs NVIDIA drivers or CUDA packages, never downloads weights, never
  submits jobs, and never stops another process.

Exit codes:

| Code | Meaning |
| --- | --- |
| `0` | Check passed, healthy engine opened, or serve ended normally. |
| `1` | Prerequisite, bootstrap, check, GPU diagnostic, or serve failure. |
| `2` | Port is occupied by a non-Shuttrr/unhealthy service; nothing was stopped. |
| `3` | (`--status` / `-SkipBootstrap`) Port is free and the engine is installed. |
| `4` | (`--status` / `-SkipBootstrap`) Port is free and the engine is missing. |
| `64` | Invalid launcher/bootstrap option or path. |

The PowerShell launcher validates paths/options before calling WSL and returns 64 for those
usage errors; PowerShell's own parameter binder reports malformed parameter names/syntax
separately.

## Verify on the real Windows 11 + NVIDIA machine

The repository's local tests are static or mocked (Linux bootstrap fixtures, loopback HTTP,
and PowerShell text checks); they cannot prove real WSL2/CUDA behavior on a Mac. On the real
Windows machine, verify in this order and report results before relying on it:

1. **WSL2 and Ubuntu** — in Windows PowerShell run `wsl.exe --status` and `wsl.exe -l -v`;
   the chosen Ubuntu must show `VERSION 2`. Inside WSL run `uname -r` and confirm it contains
   `WSL2`, and confirm Ubuntu is 22.04 or newer (`cat /etc/os-release`).
2. **Host NVIDIA driver passthrough** — inside WSL2 run `ls -l /dev/dxg` and
   `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`. If either fails, update
   the NVIDIA Windows host driver manually; never install a Linux NVIDIA driver inside WSL.
3. **Prerequisite check** — in Windows PowerShell from the repo root run
   `powershell.exe -ExecutionPolicy Bypass -File .\scripts\windows\shuttrr.ps1 -Check`.
   It should print `PASS` lines for platform/WSL2/Ubuntu/GPU/Python and end with exit code 0
   (runtime requirements and weights are expected warnings until supplied).
4. **Bootstrap and config** — run the launcher normally. Confirm the engine venv
   `~/.shutter/venv` and the separate empty `~/.shutter/cuda-runtime/venv` both exist, and
   inspect `~/.shutter/config.json` for `longcat-avatar-cuda` with
   `adapter: "longcat-avatar-cuda"` and your chosen weights `dir`.
5. **Runtime pins and weights** — after reviewing official LongCat-Video-Avatar 1.6 CUDA
   requirements, rerun with `-RuntimeRequirements` pointing to your file; verify PyTorch CUDA
   imports only from `~/.shutter/cuda-runtime/venv/bin/python` (and not from the engine venv),
   then provision the official weights manually and confirm the bootstrap prints
   `Weights: present`.
6. **Loopback engine and no-restart behavior** — start the launcher, confirm
   `http://127.0.0.1:8484/` opens and the model appears in the dashboard. Run the launcher a
   second time while it is healthy: it should open the browser and exit 0 without stopping or
   restarting the server. Check port 8484 is reachable only on `127.0.0.1`.
7. **Stop cleanly** — Ctrl+C in the launcher window stops the foreground engine; no other
   process is touched. Confirm the optional single-beat generation test is only run when the
   owner authorizes it; nothing in this bootstrap submits jobs automatically.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `WSL2 is required` / kernel lacks `WSL2` | Run `wsl.exe --set-default-version 2` and `wsl.exe --set-version <Distro> 2` in Windows PowerShell. |
| `/dev/dxg is missing` or `nvidia-smi` missing/fails | Update the NVIDIA Windows host driver manually; WSL CUDA comes from the Windows driver, not from packages installed in WSL. |
| `not Ubuntu` or `too old` | Install Ubuntu 22.04 or newer (for example `wsl.exe --install -d Ubuntu-24.04`), or select the right distro with `-Distro`. |
| `must be on the Linux filesystem, not /mnt` | Keep `-ShutterHome`/`-WeightsDir` and runtime paths under `/home/you/...`; only source/requirements may be read from `/mnt/...`. |
| Python missing / Python older than 3.11 | Use `-InstallPrereqs` or install Python 3.12; with `curl`+`tar` available the bootstrap downloads `uv` and creates a private Python 3.12 under `<home>/python`. |
| `PENDING: official PyTorch/CUDA runtime pins were not supplied` | Expected until you pass `--runtime-requirements`/`-RuntimeRequirements` with reviewed pins. The separate runtime venv stays empty; nothing is guessed. |
| `Weights: missing` | Provision the official weights manually in the configured Linux directory, or register an existing directory with `--weights`/`-WeightsDir`. |
| Port occupied / exit 2 | Another service, or an unhealthy Shuttrr, owns the port. Nothing was stopped; choose `-Port` or inspect that service yourself. |
| Broken venv/copy | Rerun the bootstrap; the invalid path is moved aside with a `.broken-<time>`/`.old-<time>` suffix and recreated. `--reinstall` forces engine/`--copy` refresh. |
| Browser opens before engine is ready | The launcher schedules the browser after a short delay; refresh `http://127.0.0.1:<port>/` once if needed, or use `-NoBrowser`. |

## Local validation (no generation)

```bash
bash -n scripts/windows/bootstrap-wsl.sh
python3 -m unittest discover -s tests -p 'test_windows_bootstrap.py' -v
```

These checks use mocks/fixtures and a loopback HTTP fixture only; no model weights are
downloaded, no ML libraries are loaded, and no generation jobs are submitted. Real Windows
hardware verification remains a manual step on the Windows 11 + NVIDIA machine as described
above.
