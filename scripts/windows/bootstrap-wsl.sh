#!/usr/bin/env bash
# Shuttrr bootstrap for Windows 11 + WSL2 Ubuntu + NVIDIA CUDA.
#
# Installs the engine into a Linux venv under ~/.shutter, keeps PyTorch/CUDA
# runtime requirements in a separate venv, and registers the manually
# provisioned LongCat-Video-Avatar 1.6 CUDA model as longcat-avatar-cuda.
#
#   bootstrap-wsl.sh [options]              install or repair (default mode)
#   bootstrap-wsl.sh --check [options]      diagnose prerequisites, change nothing
#   bootstrap-wsl.sh --status [options]     probe the local engine HTTP port
#   bootstrap-wsl.sh --serve [options]      run the engine on 127.0.0.1 in foreground
#
# Options:
#   --port N                     port for --serve/--status (default 8484)
#   --home DIR                   Linux state directory (default ~/.shutter or SHUTTER_HOME)
#   --weights DIR                Linux directory holding manually provisioned weights
#   --runtime-requirements FILE  requirements file for the separate CUDA runtime venv
#   --source DIR                 Shuttrr repo root (default: two levels above this script)
#   --copy                       copy the engine source into <home>/engine first
#   --reinstall                  reinstall the editable engine and refresh --copy
#   --install-prereqs            apt install python3-venv ffmpeg ca-certificates curl tar
#   --skip-gpu-check             skip /dev/dxg + nvidia-smi diagnostics for this run
#   -h, --help                   show this help
#
# Environment:
#   SHUTTER_HOME, SHUTTER_CUDA_RUNTIME_DIR, SHUTTER_CUDA_RUNTIME_VENV,
#   SHUTTER_RUNTIME_REQUIREMENTS
#
# This script never downloads model weights, never installs GPU drivers or CUDA
# packages, never submits jobs and never stops another process. Model weights
# are provisioned manually; see docs/WINDOWS.md.
#
# Exit codes: 0 success (or requested status), 1 install/check failure,
#   2 (--status) port occupied or not a healthy Shuttrr engine,
#   3 (--status) port free and engine installed,
#   4 (--status) port free and engine missing, 64 usage error.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DEFAULT_SOURCE="$(cd "$SCRIPT_DIR/../.." 2>/dev/null && pwd -P || true)"
DEFAULT_HOME="${HOME:-}/.shutter"
UV_URL="https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"
MODEL_ID="longcat-avatar-cuda"

usage() {
    awk 'NR == 1 { next } /^[^#]/ { exit } { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
}

die() {
    echo "error: $*" >&2
    exit 1
}

usage_error() {
    echo "error: $*" >&2
    echo "Try: $(basename "${BASH_SOURCE[0]}") --help" >&2
    exit 64
}

MODE="install"
PORT="8484"
PORT_SET=0
HOME_ARG=""
HOME_SET=0
WEIGHTS_ARG=""
WEIGHTS_SET=0
RUNTIME_REQ_ARG=""
RUNTIME_REQ_SET=0
SOURCE_ARG=""
SOURCE_SET=0
COPY=0
REINSTALL=0
INSTALL_PREREQS=0
SKIP_GPU_CHECK=0

need_arg() {
    # $1 = option name, $2 = remaining args count
    [ "$2" -ge 2 ] || usage_error "$1 needs a value"
}

while [ $# -gt 0 ]; do
    opt="$1"
    case "$opt" in
        -h|--help)
            usage
            exit 0
            ;;
        --port)
            need_arg "--port" $#; PORT="$2"; PORT_SET=1; shift 2 ;;
        --port=*)
            PORT="${opt#--port=}"; PORT_SET=1; shift ;;
        --home)
            need_arg "--home" $#; HOME_ARG="$2"; HOME_SET=1; shift 2 ;;
        --home=*)
            HOME_ARG="${opt#--home=}"; HOME_SET=1; shift ;;
        --weights)
            need_arg "--weights" $#; WEIGHTS_ARG="$2"; WEIGHTS_SET=1; shift 2 ;;
        --weights=*)
            WEIGHTS_ARG="${opt#--weights=}"; WEIGHTS_SET=1; shift ;;
        --runtime-requirements)
            need_arg "--runtime-requirements" $#; RUNTIME_REQ_ARG="$2"; RUNTIME_REQ_SET=1; shift 2 ;;
        --runtime-requirements=*)
            RUNTIME_REQ_ARG="${opt#--runtime-requirements=}"; RUNTIME_REQ_SET=1; shift ;;
        --source)
            need_arg "--source" $#; SOURCE_ARG="$2"; SOURCE_SET=1; shift 2 ;;
        --source=*)
            SOURCE_ARG="${opt#--source=}"; SOURCE_SET=1; shift ;;
        --check|--status|--serve)
            newmode="${opt#--}"
            if [ "$MODE" != "install" ] && [ "$MODE" != "$newmode" ]; then
                usage_error "choose only one of --check, --status, --serve"
            fi
            MODE="$newmode"
            shift
            ;;
        --copy)
            COPY=1; shift ;;
        --reinstall)
            REINSTALL=1; shift ;;
        --install-prereqs)
            INSTALL_PREREQS=1; shift ;;
        --skip-gpu-check)
            SKIP_GPU_CHECK=1; shift ;;
        --)
            shift
            [ $# -eq 0 ] || usage_error "unexpected argument: $1"
            ;;
        -*)
            usage_error "unknown option: $opt"
            ;;
        *)
            usage_error "unexpected argument: $opt"
            ;;
    esac
done

# ------------------------------------------------------------------ option values

if [ "$PORT_SET" = 1 ]; then
    case "$PORT" in
        ''|*[!0-9]*) usage_error "--port must be an integer from 1 to 65535" ;;
    esac
    port_trim="$PORT"
    while [ "${port_trim#0}" != "$port_trim" ]; do port_trim="${port_trim#0}"; done
    if [ -z "$port_trim" ] || [ "${#port_trim}" -gt 5 ]; then
        usage_error "--port must be an integer from 1 to 65535"
    fi
    PORT_NUM=$((10#$port_trim))
    if [ "$PORT_NUM" -lt 1 ] || [ "$PORT_NUM" -gt 65535 ]; then
        usage_error "--port must be an integer from 1 to 65535"
    fi
else
    PORT_NUM=8484
fi
PORT="$PORT_NUM"

expand_user_path() {
    p="$1"
    case "$p" in
        "~") printf '%s\n' "${HOME:-}" ;;
        "~/"*) printf '%s\n' "${HOME:-}/${p#~/}" ;;
        *) printf '%s\n' "$p" ;;
    esac
}

normalize_abs_path() {
    # Pure lexical normalization for an absolute POSIX path (no filesystem access).
    p="$1"
    case "$p" in
        /*) ;;
        *) return 1 ;;
    esac
    out=""
    rest="$p"
    while [ -n "$rest" ]; do
        rest="${rest#/}"
        if [ -z "$rest" ]; then break; fi
        comp="${rest%%/*}"
        case "$rest" in
            */*) rest="/${rest#*/}" ;;
            *) rest="" ;;
        esac
        case "$comp" in
            ''|.) ;;
            ..) out="${out%/*}" ;;
            *) out="$out/$comp" ;;
        esac
    done
    if [ -z "$out" ]; then out="/"; fi
    printf '%s\n' "$out"
}

validate_writable_path() {
    # Writable state (home, venv, runtime, models) must be on the Linux filesystem.
    label="$1"
    raw="$2"
    [ -n "$raw" ] || usage_error "$label must not be empty"
    case "$raw" in
        *\\*) usage_error "$label must be a Linux path, not a Windows path: $raw" ;;
        [A-Za-z]:*) usage_error "$label must be a Linux path, not a Windows path: $raw" ;;
    esac
    expanded="$(expand_user_path "$raw")"
    case "$expanded" in
        *\\*) usage_error "$label must be a Linux path, not a Windows path: $raw" ;;
        [A-Za-z]:*) usage_error "$label must be a Linux path, not a Windows path: $raw" ;;
        /*) ;;
        *) usage_error "$label must be an absolute Linux path: $raw" ;;
    esac
    norm="$(normalize_abs_path "$expanded")" || usage_error "$label must be an absolute Linux path: $raw"
    if [ "$norm" = "/" ]; then
        usage_error "$label cannot be /; use a dedicated directory under your Linux home"
    fi
    case "$norm" in
        /mnt|/mnt/*)
            usage_error "$label must be on the Linux filesystem, not under /mnt: $raw"
            ;;
    esac
    printf '%s\n' "$norm"
}

validate_readonly_input_path() {
    # Read-only inputs (engine source and requirements file) may live on /mnt/<drive>.
    label="$1"
    raw="$2"
    [ -n "$raw" ] || usage_error "$label must not be empty"
    case "$raw" in
        *\\*) usage_error "$label must be a Linux-visible path, not a Windows path: $raw" ;;
        [A-Za-z]:*) usage_error "$label must be a Linux-visible path, not a Windows path: $raw" ;;
    esac
    expanded="$(expand_user_path "$raw")"
    case "$expanded" in
        *\\*) usage_error "$label must be a Linux-visible path, not a Windows path: $raw" ;;
        [A-Za-z]:*) usage_error "$label must be a Linux-visible path, not a Windows path: $raw" ;;
        /*) ;;
        *) usage_error "$label must be an absolute path (use /mnt/<drive>/... for Windows files): $raw" ;;
    esac
    norm="$(normalize_abs_path "$expanded")" || usage_error "$label must be an absolute path: $raw"
    if [ "$norm" = "/" ]; then
        usage_error "$label cannot be /"
    fi
    printf '%s\n' "$norm"
}

# Resolve and validate all state paths, including environment overrides even when
# a command-line flag overrides them.
HOME_DIR=""
if [ "$HOME_SET" = 1 ]; then
    HOME_DIR="$(validate_writable_path "--home" "$HOME_ARG")"
fi
if [ -n "${SHUTTER_HOME:-}" ]; then
    ENV_HOME_DIR="$(validate_writable_path "SHUTTER_HOME" "$SHUTTER_HOME")"
    if [ "$HOME_SET" != 1 ]; then HOME_DIR="$ENV_HOME_DIR"; fi
fi
if [ -z "$HOME_DIR" ]; then
    [ -n "${HOME:-}" ] || die "HOME is not set and --home was not given"
    HOME_DIR="$(validate_writable_path "home" "$DEFAULT_HOME")"
fi
if [ -z "${HOME:-}" ]; then
    HOME_DIR="${HOME_DIR}"
fi
VENV="$HOME_DIR/venv"
ENGINE_COPY="$HOME_DIR/engine"
BIN_DIR="$HOME_DIR/bin"

RUNTIME_DIR=""
if [ -n "${SHUTTER_CUDA_RUNTIME_DIR:-}" ]; then
    RUNTIME_DIR="$(validate_writable_path "SHUTTER_CUDA_RUNTIME_DIR" "$SHUTTER_CUDA_RUNTIME_DIR")"
else
    RUNTIME_DIR="$HOME_DIR/cuda-runtime"
fi
RUNTIME_VENV=""
if [ -n "${SHUTTER_CUDA_RUNTIME_VENV:-}" ]; then
    RUNTIME_VENV="$(validate_writable_path "SHUTTER_CUDA_RUNTIME_VENV" "$SHUTTER_CUDA_RUNTIME_VENV")"
else
    RUNTIME_VENV="$RUNTIME_DIR/venv"
fi
if [ "$RUNTIME_VENV" = "$VENV" ]; then
    usage_error "the CUDA runtime venv must be separate from the engine venv ($VENV)"
fi
if [ "$RUNTIME_DIR" = "$HOME_DIR" ]; then
    usage_error "the CUDA runtime directory must not be the Shuttrr home itself"
fi
if [ "$RUNTIME_DIR" = "$VENV" ] || [ "$RUNTIME_VENV" = "$HOME_DIR" ]; then
    usage_error "the CUDA runtime paths must be separate from the engine venv"
fi

WEIGHTS_EXPLICIT=0
WEIGHTS_PATH=""
if [ "$WEIGHTS_SET" = 1 ]; then
    WEIGHTS_PATH="$(validate_writable_path "--weights" "$WEIGHTS_ARG")"
    WEIGHTS_EXPLICIT=1
fi

DEFAULT_RUNTIME_REQ_FILE="$SCRIPT_DIR/requirements-cuda.txt"
RUNTIME_REQ_FILE="$DEFAULT_RUNTIME_REQ_FILE"
if [ -n "${SHUTTER_RUNTIME_REQUIREMENTS:-}" ]; then
    RUNTIME_REQ_FILE="$(validate_readonly_input_path "SHUTTER_RUNTIME_REQUIREMENTS" "$SHUTTER_RUNTIME_REQUIREMENTS")"
fi
if [ "$RUNTIME_REQ_SET" = 1 ]; then
    RUNTIME_REQ_FILE="$(validate_readonly_input_path "--runtime-requirements" "$RUNTIME_REQ_ARG")"
fi
if [ -n "$RUNTIME_REQ_FILE" ]; then
    if [ ! -f "$RUNTIME_REQ_FILE" ]; then
        die "runtime requirements file not found: $RUNTIME_REQ_FILE"
    fi
    if [ ! -r "$RUNTIME_REQ_FILE" ]; then
        die "runtime requirements file is not readable: $RUNTIME_REQ_FILE"
    fi
fi

# ------------------------------------------------------------------ platform helpers

probe_platform() {
    PLATFORM_SYSTEM="$(uname -s 2>/dev/null || true)"
    PLATFORM_KERNEL="$(uname -r 2>/dev/null || true)"
    PLATFORM_ARCH="$(uname -m 2>/dev/null || true)"
}

OS_RELEASE_FILE="${SHUTTER_OS_RELEASE:-/etc/os-release}"
OS_ID=""
OS_VERSION_ID=""
OS_PRETTY_NAME=""
load_os_release() {
    OS_ID=""
    OS_VERSION_ID=""
    OS_PRETTY_NAME=""
    [ -r "$OS_RELEASE_FILE" ] || return 1
    local key value cr sq
    cr="$(printf '\r')"
    sq="'"
    while IFS='=' read -r key value || [ -n "${key:-}" ]; do
        key="${key%"$cr"}"
        value="${value%"$cr"}"
        case "$key" in
            ID|VERSION_ID|PRETTY_NAME)
                if [ "${value#\"}" != "$value" ] && [ "${value%\"}" != "$value" ]; then
                    value="${value#\"}"
                    value="${value%\"}"
                fi
                if [ "${value#\'}" != "$value" ] && [ "${value%\'}" != "$value" ]; then
                    value="${value#\'}"
                    value="${value%\'}"
                fi
                case "$key" in
                    ID) OS_ID="$value" ;;
                    VERSION_ID) OS_VERSION_ID="$value" ;;
                    PRETTY_NAME) OS_PRETTY_NAME="$value" ;;
                esac
                ;;
        esac
    done < "$OS_RELEASE_FILE"
    [ -n "$OS_ID" ] || return 1
    return 0
}

ubuntu_version_supported() {
    local v maj rest min maj_n min_n
    v="$1"
    case "$v" in
        *.*) ;;
        *) return 1 ;;
    esac
    maj="${v%%.*}"
    rest="${v#*.}"
    min="${rest%%.*}"
    case "$maj" in ''|*[!0-9]*) return 1 ;; esac
    case "$min" in ''|*[!0-9]*) return 1 ;; esac
    maj_n=$((10#$maj))
    min_n=$((10#$min))
    if [ "$maj_n" -gt 22 ]; then return 0; fi
    if [ "$maj_n" -eq 22 ] && [ "$min_n" -ge 4 ]; then return 0; fi
    return 1
}

GPU_STATE=""
GPU_DETAIL=""
probe_gpu() {
    GPU_STATE=""
    GPU_DETAIL=""
    if [ "$SKIP_GPU_CHECK" = 1 ]; then
        GPU_STATE="skip"
        GPU_DETAIL="skipped (--skip-gpu-check)"
        return 0
    fi
    local dev smi out first
    dev="${SHUTTER_GPU_DEVICE:-/dev/dxg}"
    if [ ! -e "$dev" ]; then
        GPU_STATE="fail"
        GPU_DETAIL="CUDA unavailable: $dev is missing. NVIDIA CUDA in WSL2 comes from the Windows NVIDIA host driver; update that driver and do not install Linux GPU drivers inside WSL."
        return 1
    fi
    smi="$(command -v nvidia-smi 2>/dev/null || true)"
    if [ -z "$smi" ] && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then smi="/usr/lib/wsl/lib/nvidia-smi"; fi
    if [ -z "$smi" ] && [ -x /usr/bin/nvidia-smi ]; then smi="/usr/bin/nvidia-smi"; fi
    if [ -z "$smi" ]; then
        GPU_STATE="fail"
        GPU_DETAIL="CUDA unavailable: nvidia-smi was not found (checked PATH, /usr/lib/wsl/lib/nvidia-smi and /usr/bin/nvidia-smi). Update the Windows NVIDIA host driver; bootstrap never installs GPU drivers or CUDA packages."
        return 1
    fi
    if ! out="$("$smi" --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"; then
        GPU_STATE="fail"
        GPU_DETAIL="CUDA unavailable: $smi failed. Update the Windows NVIDIA host driver with WSL CUDA support; bootstrap never installs GPU drivers or CUDA packages."
        return 1
    fi
    first="$(printf '%s\n' "$out" | head -n 1)"
    if [ -z "$first" ]; then
        GPU_STATE="fail"
        GPU_DETAIL="CUDA unavailable: $smi reported no GPU. Check the NVIDIA Windows host driver and WSL GPU passthrough."
        return 1
    fi
    GPU_STATE="ok"
    GPU_DETAIL="$first ($dev present)"
    return 0
}

py_ok() {
    local py="${1:-}" max_minor="${2:-13}"
    [ -n "$py" ] && [ -x "$py" ] || return 1
    "$py" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, int(sys.argv[1])) else 1)' "$max_minor" >/dev/null 2>&1
}

py_version() {
    "$1" -c 'import platform; print(platform.python_version())' 2>/dev/null || printf '%s' "unknown"
}

PY_FOUND=""
find_system_python() {
    PY_FOUND=""
    local cand path
    for cand in python3.12 python3.13 python3.11 python3; do
        path="$(command -v "$cand" 2>/dev/null || true)"
        if [ -n "$path" ] && py_ok "$path"; then
            PY_FOUND="$path"
            return 0
        fi
    done
    return 1
}

UV_FOUND=""
find_uv() {
    UV_FOUND=""
    if [ -x "$BIN_DIR/uv" ]; then
        UV_FOUND="$BIN_DIR/uv"
        return 0
    fi
    local path
    path="$(command -v uv 2>/dev/null || true)"
    if [ -n "$path" ] && [ -x "$path" ]; then
        UV_FOUND="$path"
        return 0
    fi
    return 1
}

is_engine_installed() {
    [ -x "$VENV/bin/python" ] && [ -x "$VENV/bin/shutter" ]
}

move_aside() {
    # Never delete user data: move an invalid/old path aside with a timestamp.
    local path="$1" label="${2:-old}" ts dest n
    ts="$(date +%Y%m%d-%H%M%S)"
    dest="${path}.${label}-${ts}"
    n=1
    while [ -e "$dest" ] || [ -L "$dest" ]; do
        dest="${path}.${label}-${ts}-${n}"
        n=$((n + 1))
    done
    echo "Moving existing $path aside to $dest"
    mv "$path" "$dest"
}

# ------------------------------------------------------------------ source and check mode

SOURCE_DIR=""
if [ "$MODE" = "install" ] || [ "$MODE" = "check" ]; then
    if [ "$SOURCE_SET" = 1 ]; then
        raw_source="$SOURCE_ARG"
    elif [ -n "${SHUTTER_ENGINE_SOURCE:-}" ]; then
        raw_source="$SHUTTER_ENGINE_SOURCE"
    else
        raw_source="${REPO_DEFAULT_SOURCE:-$SCRIPT_DIR/../..}"
    fi
    SOURCE_DIR="$(validate_readonly_input_path "source" "$raw_source")"
    if [ ! -d "$SOURCE_DIR" ]; then
        die "engine source directory not found: $SOURCE_DIR"
    fi
    if [ ! -f "$SOURCE_DIR/pyproject.toml" ] || [ ! -f "$SOURCE_DIR/shutter/__init__.py" ]; then
        die "engine source does not look like the Shuttrr repo (need pyproject.toml and shutter/__init__.py): $SOURCE_DIR"
    fi
fi

run_check() {
    local failures=0 warnings=0 passes=0
    pass() { passes=$((passes + 1)); printf 'PASS   %s\n' "$*"; }
    warn() { warnings=$((warnings + 1)); printf 'WARN   %s\n' "$*"; }
    fail() { failures=$((failures + 1)); printf 'FAIL   %s\n' "$*"; }
    info() { printf 'INFO   %s\n' "$*"; }

    probe_platform
    if [ "$PLATFORM_SYSTEM" = "Linux" ]; then
        pass "platform: Linux $PLATFORM_ARCH (kernel $PLATFORM_KERNEL)"
    else
        fail "platform: expected Linux inside WSL2, found '${PLATFORM_SYSTEM:-unknown}'"
    fi
    if [ "$PLATFORM_SYSTEM" = "Linux" ]; then
        case "$PLATFORM_KERNEL" in
            *WSL2*) pass "WSL2: kernel reports WSL2" ;;
            *) fail "WSL2: kernel '${PLATFORM_KERNEL:-unknown}' is not WSL2 (WSL1/native Linux is unsupported); run wsl.exe --set-default-version 2 and wsl.exe --set-version <Distro> 2" ;;
        esac
    else
        fail "WSL2: could not check because the host is not Linux"
    fi
    if [ "$PLATFORM_ARCH" = "x86_64" ]; then
        pass "architecture: x86_64"
    else
        fail "architecture: x86_64 is required for the CUDA runtime, found '${PLATFORM_ARCH:-unknown}'"
    fi
    if load_os_release; then
        if [ "$OS_ID" = "ubuntu" ]; then
            if ubuntu_version_supported "$OS_VERSION_ID"; then
                pass "distro: ${OS_PRETTY_NAME:-Ubuntu $OS_VERSION_ID} (Ubuntu >= 22.04)"
            else
                fail "distro: Ubuntu $OS_VERSION_ID is too old; Ubuntu 22.04 or newer is required"
            fi
        else
            fail "distro: ID='$OS_ID' is not Ubuntu; bootstrap supports Ubuntu 22.04 or newer (e.g. Ubuntu-24.04)"
        fi
    else
        fail "distro: could not read $OS_RELEASE_FILE (Ubuntu 22.04 or newer is required)"
    fi

    if probe_gpu; then
        if [ "$GPU_STATE" = "skip" ]; then
            printf 'SKIP   GPU: %s\n' "$GPU_DETAIL"
        else
            pass "GPU: $GPU_DETAIL"
        fi
    else
        fail "GPU: $GPU_DETAIL"
    fi

    if [ "$COPY" = 1 ]; then
        if command -v tar >/dev/null 2>&1; then
            pass "copy: tar available for copying engine source to $ENGINE_COPY"
        else
            fail "copy: --copy needs tar to copy the engine source"
        fi
    fi

    info "source: $SOURCE_DIR"
    info "home: $HOME_DIR"

    if find_system_python; then
        local pyv
        pyv="$(py_version "$PY_FOUND")"
        pass "python: $PY_FOUND (Python $pyv; 3.11-3.13 supported)"
    elif find_uv; then
        warn "python: no Python 3.11-3.13 on PATH; uv at $UV_FOUND will provide private Python 3.12"
    elif command -v curl >/dev/null 2>&1 && command -v tar >/dev/null 2>&1; then
        warn "python: no Python 3.11-3.13 or uv found; curl+tar are available so setup can download uv and private Python 3.12"
    else
        fail "python: no Python 3.11-3.13, uv, or curl+tar to obtain uv; install Python 3.12 or run with --install-prereqs"
    fi

    if command -v ffmpeg >/dev/null 2>&1 || [ -x "$BIN_DIR/ffmpeg" ]; then
        if command -v ffmpeg >/dev/null 2>&1; then
            pass "ffmpeg: $(command -v ffmpeg)"
        else
            pass "ffmpeg: $BIN_DIR/ffmpeg"
        fi
    else
        warn "ffmpeg: not found; setup will install private imageio-ffmpeg into the engine venv and link $BIN_DIR/ffmpeg"
    fi

    pass "runtime requirements: $RUNTIME_REQ_FILE (installed only into the separate runtime venv)"

    if [ "$WEIGHTS_EXPLICIT" = 1 ]; then
        info "weights: $WEIGHTS_PATH"
    fi

    if is_engine_installed; then
        pass "engine: $VENV/bin/shutter is installed"
    else
        info "engine: not installed yet in $VENV"
    fi
    if [ -f "$HOME_DIR/config.json" ]; then
        pass "config: $HOME_DIR/config.json exists"
    else
        info "config: $HOME_DIR/config.json will be created during setup"
    fi
    if py_ok "$RUNTIME_VENV/bin/python"; then
        pass "runtime venv: $RUNTIME_VENV is usable"
    else
        info "runtime venv: $RUNTIME_VENV will be created during setup"
    fi

    printf 'Summary: %d passed, %d warnings, %d failed\n' "$passes" "$warnings" "$failures"
    if [ "$failures" -ne 0 ]; then
        return 1
    fi
    return 0
}

if [ "$MODE" = "check" ]; then
    run_check || exit 1
    exit 0
fi

# ------------------------------------------------------------------ status mode

status_probe_python() {
    if [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c 'import sys' >/dev/null 2>&1; then
        printf '%s\n' "$VENV/bin/python"
        return 0
    fi
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return 0
    fi
    if [ -x /usr/bin/python3 ]; then
        printf '%s\n' "/usr/bin/python3"
        return 0
    fi
    return 1
}

run_status() {
    local probe_py rc="" out=""
    if probe_py="$(status_probe_python)"; then
        set +e
        out="$("$probe_py" - "$PORT" "$HOME_DIR/config.json" <<'PY'
import errno
import http.client
import json
import socket
import sys

port = int(sys.argv[1])
cfg_path = sys.argv[2]
api_key = None
try:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if isinstance(cfg, dict) and isinstance(cfg.get("api_key"), str) and cfg["api_key"]:
        api_key = cfg["api_key"]
except Exception:
    api_key = None


def get(path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    headers = {"Accept": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, body
    finally:
        conn.close()


def occupied(reason):
    print("occupied: 127.0.0.1:%d is not a healthy Shuttrr engine (%s)" % (port, reason))
    sys.exit(2)


try:
    status, body = get("/v1/health")
except ConnectionRefusedError:
    print("free: 127.0.0.1:%d is not listening" % port)
    sys.exit(3)
except socket.gaierror:
    print("free: 127.0.0.1:%d is not listening" % port)
    sys.exit(3)
except OSError as exc:
    if getattr(exc, "errno", None) == errno.ECONNREFUSED:
        print("free: 127.0.0.1:%d is not listening" % port)
        sys.exit(3)
    occupied("connection error: %s" % type(exc).__name__)
except Exception as exc:
    occupied("connection error: %s" % type(exc).__name__)

if status != 200:
    occupied("GET /v1/health returned HTTP %s" % status)
try:
    health = json.loads(body.decode("utf-8"))
except Exception:
    occupied("GET /v1/health did not return JSON")
if not isinstance(health, dict) or health.get("ok") is not True:
    occupied("GET /v1/health did not report ok=true")

try:
    status, body = get("/v1/system")
except Exception as exc:
    occupied("GET /v1/system failed: %s" % type(exc).__name__)
if status != 200:
    occupied("GET /v1/system returned HTTP %s" % status)
try:
    system = json.loads(body.decode("utf-8"))
except Exception:
    occupied("GET /v1/system did not return JSON")
if not isinstance(system, dict):
    occupied("GET /v1/system did not return a JSON object")
print("healthy: Shuttrr engine is running on 127.0.0.1:%d" % port)
sys.exit(0)
PY
)"
        rc=$?
        set -e
        if [ -n "$out" ]; then printf '%s\n' "$out"; fi
        case "$rc" in
            0) exit 0 ;;
            3)
                if is_engine_installed; then
                    echo "engine: installed at $VENV"
                    exit 3
                fi
                echo "engine: missing at $VENV"
                exit 4
                ;;
            *)
                exit 2
                ;;
        esac
    fi

    # No Python available yet (fresh distro): use a bash /dev/tcp connectivity
    # test so a listening port is never mistaken for free.
    set +e
    (exec 9<>/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null
    rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
        echo "occupied: 127.0.0.1:$PORT is listening (no Python available to check Shuttrr health)"
        exit 2
    fi
    if is_engine_installed; then
        echo "free: 127.0.0.1:$PORT is not listening"
        echo "engine: installed at $VENV"
        exit 3
    fi
    echo "free: 127.0.0.1:$PORT is not listening"
    echo "engine: missing at $VENV"
    exit 4
}

if [ "$MODE" = "status" ]; then
    run_status
fi

# ------------------------------------------------------------------ serve mode

run_serve() {
    if ! is_engine_installed; then
        die "engine is not installed at $VENV; run this script without --serve first"
    fi
    export SHUTTER_HOME="$HOME_DIR"
    export SHUTTER_CUDA_RUNTIME_DIR="$RUNTIME_DIR"
    export SHUTTER_CUDA_RUNTIME_VENV="$RUNTIME_VENV"
    export SHUTTER_CUDA_RUNTIME_PYTHON="$RUNTIME_VENV/bin/python"
    PATH="$BIN_DIR:/usr/lib/wsl/lib:$PATH"
    export PATH
    exec "$VENV/bin/shutter" serve --host 127.0.0.1 --port "$PORT"
}

if [ "$MODE" = "serve" ]; then
    run_serve
fi

# ------------------------------------------------------------------ install mode

install_guard_platform() {
    probe_platform
    if [ "$PLATFORM_SYSTEM" != "Linux" ]; then
        die "this bootstrap is for Linux inside WSL2; found '${PLATFORM_SYSTEM:-unknown}'. Run it through wsl.exe from Windows PowerShell."
    fi
    case "$PLATFORM_KERNEL" in
        *WSL2*) ;;
        *)
            die "WSL2 is required, but the kernel is '${PLATFORM_KERNEL:-unknown}' (WSL1 or native Linux). In Windows PowerShell run: wsl.exe --set-default-version 2; wsl.exe --set-version <Distro> 2"
            ;;
    esac
    if [ "$PLATFORM_ARCH" != "x86_64" ]; then
        die "x86_64 Ubuntu is required for the NVIDIA CUDA runtime; found '${PLATFORM_ARCH:-unknown}'"
    fi
    if ! load_os_release; then
        die "cannot read $OS_RELEASE_FILE; Ubuntu 22.04 or newer is required"
    fi
    if [ "$OS_ID" != "ubuntu" ]; then
        die "this bootstrap supports Ubuntu 22.04 or newer only; found ID='$OS_ID'. Install Ubuntu with: wsl.exe --install -d Ubuntu-24.04"
    fi
    if ! ubuntu_version_supported "$OS_VERSION_ID"; then
        die "Ubuntu $OS_VERSION_ID is too old; Ubuntu 22.04 or newer is required"
    fi
    if ! probe_gpu; then
        die "$GPU_DETAIL Update the NVIDIA Windows host driver, then retry. Use --skip-gpu-check only to bypass diagnostics; this script never installs GPU drivers or CUDA packages."
    fi
    if [ "$GPU_STATE" = "skip" ]; then
        echo "WARNING: GPU check skipped (--skip-gpu-check)"
    else
        echo "GPU: $GPU_DETAIL"
    fi
    echo "Platform: Ubuntu $OS_VERSION_ID ($PLATFORM_ARCH), kernel $PLATFORM_KERNEL"
}

install_guard_platform

if [ "$INSTALL_PREREQS" = 1 ]; then
    command -v sudo >/dev/null 2>&1 || die "--install-prereqs needs sudo"
    command -v apt-get >/dev/null 2>&1 || die "--install-prereqs needs apt-get (Ubuntu)"
    echo "Installing Ubuntu prerequisites: python3-venv ffmpeg ca-certificates curl tar"
    sudo apt-get update || die "apt-get update failed"
    sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        python3-venv ffmpeg ca-certificates curl tar \
        || die "apt-get install failed"
fi

export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_PROGRESS_BAR=off
export PYTHONDONTWRITEBYTECODE=1
export PIP_NO_INPUT=1

mkdir -p "$HOME_DIR" "$BIN_DIR" "$HOME_DIR/cache"
echo "Shuttrr home: $HOME_DIR"

# ---- engine source (read from source directory, or copy into ~/.shutter/engine)
prepare_engine_source() {
    if [ "$COPY" != 1 ]; then
        ENGINE="$SOURCE_DIR"
        echo "Engine source: $ENGINE (editable install directly from source)"
        return 0
    fi
    ENGINE="$ENGINE_COPY"
    if [ "$SOURCE_DIR" = "$ENGINE" ]; then
        echo "Engine source is already $ENGINE"
        return 0
    fi
    case "$ENGINE/" in
        "$SOURCE_DIR/"*)
            die "refusing to copy engine source into its own target: source=$SOURCE_DIR target=$ENGINE"
            ;;
    esac
    case "$SOURCE_DIR/" in
        "$ENGINE/"*)
            die "refusing to copy an engine source nested inside its target ($ENGINE): source=$SOURCE_DIR"
            ;;
    esac
    if [ -d "$ENGINE" ] && [ -f "$ENGINE/pyproject.toml" ] && [ -f "$ENGINE/shutter/__init__.py" ]; then
        if [ "$REINSTALL" = 1 ]; then
            move_aside "$ENGINE" old
        else
            echo "Reusing copied engine source at $ENGINE (use --reinstall to refresh it)"
            return 0
        fi
    elif [ -e "$ENGINE" ] || [ -L "$ENGINE" ]; then
        move_aside "$ENGINE" broken
    fi
    command -v tar >/dev/null 2>&1 || die "--copy needs tar to copy the engine source"
    echo "Copying engine source $SOURCE_DIR -> $ENGINE"
    STAGE="$(mktemp -d "$HOME_DIR/.engine-stage.XXXXXX")" || die "could not create a staging directory under $HOME_DIR"
    if ! (cd "$SOURCE_DIR" && tar --exclude='./.git' --exclude='__pycache__' --exclude='*.pyc' --exclude='*.egg-info' -cf - .) \
        | (cd "$STAGE" && tar -xf -); then
        die "could not copy engine source to $STAGE; existing data was left in place"
    fi
    if [ ! -f "$STAGE/pyproject.toml" ] || [ ! -f "$STAGE/shutter/__init__.py" ]; then
        die "copied engine source at $STAGE is incomplete; existing data was left in place"
    fi
    mv "$STAGE" "$ENGINE" || die "could not move copied engine into $ENGINE"
    echo "Copied engine source to $ENGINE"
}

prepare_engine_source

# ---- Python / engine venv
export UV_PYTHON_INSTALL_DIR="$HOME_DIR/python"
export UV_CACHE_DIR="$HOME_DIR/cache/uv"

get_uv() {
    if find_uv; then return 0; fi
    command -v curl >/dev/null 2>&1 || die "no Python 3.11-3.13 or uv found and curl is unavailable; run with --install-prereqs or install Python 3.12"
    command -v tar >/dev/null 2>&1 || die "no Python 3.11-3.13 or uv found and tar is unavailable; run with --install-prereqs or install Python 3.12"
    echo "No Python 3.11-3.13 or uv found; downloading uv (private Python 3.12 will live under $HOME_DIR/python)"
    mkdir -p "$HOME_DIR/tmp"
    UV_TMP="$(mktemp -d "$HOME_DIR/tmp/shuttrr-uv.XXXXXX")" || die "could not create a temporary directory for uv"
    if ! curl -fsSL --retry 3 -o "$UV_TMP/uv.tar.gz" "$UV_URL"; then
        die "could not download uv from $UV_URL; check the internet connection or install Python 3.12 with --install-prereqs"
    fi
    if ! tar -xzf "$UV_TMP/uv.tar.gz" -C "$UV_TMP"; then
        die "could not unpack uv from $UV_TMP/uv.tar.gz"
    fi
    UV_BIN="$(find "$UV_TMP" -type f -name uv -perm -u+x 2>/dev/null | head -n 1 || true)"
    if [ -z "$UV_BIN" ]; then
        die "could not find the uv executable in the downloaded archive"
    fi
    cp "$UV_BIN" "$BIN_DIR/uv"
    chmod +x "$BIN_DIR/uv"
    rm -f "$UV_TMP/uv.tar.gz"
    find "$UV_TMP" -mindepth 1 -delete 2>/dev/null || true
    rmdir "$UV_TMP" 2>/dev/null || true
    UV_FOUND="$BIN_DIR/uv"
    echo "Installed uv at $UV_FOUND"
}

make_uv_venv() {
    local target="$1"
    get_uv
    mkdir -p "$HOME_DIR/python" "$UV_CACHE_DIR"
    echo "Creating venv $target with uv (private Python 3.12)"
    "$UV_FOUND" venv --seed --python 3.12 "$target" \
        || die "uv could not create Python 3.12 venv at $target; check the internet connection"
}

BASE_PY=""
if py_ok "$VENV/bin/python"; then
    echo "Using existing Python environment at $VENV"
else
    if [ -e "$VENV" ] || [ -L "$VENV" ]; then
        move_aside "$VENV" broken
    fi
    mkdir -p "$(dirname "$VENV")"
    if find_system_python; then
        BASE_PY="$PY_FOUND"
        echo "Creating engine venv $VENV with $BASE_PY ($(py_version "$BASE_PY"))"
        if ! "$BASE_PY" -m venv "$VENV"; then
            echo "System Python could not create the venv (python3-venv may be missing); trying uv" >&2
            if [ -e "$VENV" ] || [ -L "$VENV" ]; then
                move_aside "$VENV" broken
            fi
            BASE_PY=""
            make_uv_venv "$VENV"
        fi
    else
        echo "No Python 3.11-3.13 found on PATH"
        make_uv_venv "$VENV"
    fi
    if ! py_ok "$VENV/bin/python"; then
        die "the new Python environment at $VENV is not Python 3.11-3.13"
    fi
fi
PYBIN="$VENV/bin/python"
"$PYBIN" -m pip --version >/dev/null 2>&1 || "$PYBIN" -m ensurepip --upgrade >/dev/null 2>&1 || die "pip is not available in $VENV"
echo "Engine venv: $VENV (Python $(py_version "$PYBIN"))"

# ---- editable engine install (idempotent unless --reinstall)
engine_points_at_source() {
    # -I keeps the check independent of the caller's working directory or
    # PYTHONPATH, so only the venv (and its editable .pth) can satisfy it.
    # -B prevents writing __pycache__ into a read-only or copied source tree.
    "$PYBIN" -I -B - "$ENGINE" <<'PY'
import os
import sys

want = os.path.realpath(os.path.join(sys.argv[1], "shutter", "__init__.py"))
try:
    import shutter
    got = os.path.realpath(getattr(shutter, "__file__", ""))
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if got == want else 1)
PY
}

if [ "$REINSTALL" != 1 ] && engine_points_at_source && [ -x "$VENV/bin/shutter" ] \
    && "$VENV/bin/shutter" --help >/dev/null 2>&1; then
    echo "Engine already installed in $VENV from $ENGINE"
else
    echo "Installing Shuttrr engine from $ENGINE into $VENV (editable, no [mlx] extra)"
    "$PYBIN" -m pip install -e "$ENGINE" \
        || die "pip could not install the Shuttrr engine from $ENGINE; check the internet connection"
    if ! engine_points_at_source; then
        die "shutter was installed but does not resolve to $ENGINE/shutter/__init__.py"
    fi
    if [ ! -x "$VENV/bin/shutter" ] || ! "$VENV/bin/shutter" --help >/dev/null 2>&1; then
        die "engine installed but '$VENV/bin/shutter --help' failed"
    fi
    echo "Installed Shuttrr engine from $ENGINE"
fi

# ---- ffmpeg: system copy if present, else private imageio-ffmpeg in the engine venv
ensure_ffmpeg() {
    local ff_private="$BIN_DIR/ffmpeg" system_ff exe
    if [ -x "$ff_private" ]; then
        echo "ffmpeg: using $ff_private"
        return 0
    fi
    system_ff="$(command -v ffmpeg 2>/dev/null || true)"
    if [ -n "$system_ff" ] && [ -x "$system_ff" ]; then
        echo "ffmpeg: using system $system_ff"
        return 0
    fi
    echo "ffmpeg not found on PATH; installing private imageio-ffmpeg into $VENV"
    if ! "$PYBIN" -c 'import imageio_ffmpeg' >/dev/null 2>&1; then
        "$PYBIN" -m pip install imageio-ffmpeg \
            || die "could not install imageio-ffmpeg; install system ffmpeg or check the internet connection"
    fi
    exe="$("$PYBIN" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" \
        || die "imageio-ffmpeg is installed but did not provide an ffmpeg binary"
    if [ -z "$exe" ] || [ ! -x "$exe" ]; then
        die "imageio-ffmpeg returned no executable ffmpeg binary"
    fi
    mkdir -p "$BIN_DIR"
    if [ -e "$ff_private" ] || [ -L "$ff_private" ]; then
        move_aside "$ff_private" old
    fi
    ln -sf "$exe" "$ff_private" || die "could not link $ff_private -> $exe"
    echo "ffmpeg: linked $ff_private -> $exe"
}

ensure_ffmpeg

# ---- separate CUDA/PyTorch runtime venv
RUNTIME_VENV_PY="$RUNTIME_VENV/bin/python"
RUNTIME_MAX_MINOR=13
if [ "$RUNTIME_REQ_FILE" = "$DEFAULT_RUNTIME_REQ_FILE" ]; then
    RUNTIME_MAX_MINOR=12
fi
if py_ok "$RUNTIME_VENV_PY" "$RUNTIME_MAX_MINOR"; then
    echo "Using existing CUDA runtime venv at $RUNTIME_VENV"
else
    if [ -e "$RUNTIME_VENV" ] || [ -L "$RUNTIME_VENV" ]; then
        move_aside "$RUNTIME_VENV" broken
    fi
    mkdir -p "$RUNTIME_DIR" "$(dirname "$RUNTIME_VENV")"
    local_created=0
    if [ -n "$BASE_PY" ] && py_ok "$BASE_PY" "$RUNTIME_MAX_MINOR"; then
        echo "Creating separate CUDA runtime venv $RUNTIME_VENV with $BASE_PY"
        if "$BASE_PY" -m venv "$RUNTIME_VENV"; then local_created=1; fi
    fi
    if [ "$local_created" != 1 ]; then
        if [ -e "$RUNTIME_VENV" ] || [ -L "$RUNTIME_VENV" ]; then
            move_aside "$RUNTIME_VENV" broken
        fi
        if py_ok "$PYBIN" "$RUNTIME_MAX_MINOR"; then
            echo "Creating separate CUDA runtime venv $RUNTIME_VENV with the engine Python"
            "$PYBIN" -m venv "$RUNTIME_VENV" \
                || die "could not create the separate CUDA runtime venv at $RUNTIME_VENV"
        else
            make_uv_venv "$RUNTIME_VENV"
        fi
    fi
    if ! py_ok "$RUNTIME_VENV_PY" "$RUNTIME_MAX_MINOR"; then
        die "the CUDA runtime venv at $RUNTIME_VENV does not contain Python 3.11-3.$RUNTIME_MAX_MINOR"
    fi
fi
"$RUNTIME_VENV_PY" -m pip --version >/dev/null 2>&1 || "$RUNTIME_VENV_PY" -m ensurepip --upgrade >/dev/null 2>&1 \
    || die "pip is not available in the CUDA runtime venv $RUNTIME_VENV"

echo "Installing runtime requirements from $RUNTIME_REQ_FILE into separate venv $RUNTIME_VENV"
"$RUNTIME_VENV_PY" -m pip install -r "$RUNTIME_REQ_FILE" \
    || die "runtime requirements install failed in $RUNTIME_VENV; engine venv was not changed"
if [ "$RUNTIME_REQ_FILE" = "$DEFAULT_RUNTIME_REQ_FILE" ]; then
    "$RUNTIME_VENV_PY" -m pip install --no-build-isolation flash-attn==2.7.4.post1 \
        || die "FlashAttention install failed in $RUNTIME_VENV; check for a compatible wheel or CUDA 12.4 toolkit, nvcc and a C++ compiler"
fi

# ---- config: create if absent, then merge longcat-avatar-cuda entry
if [ ! -f "$HOME_DIR/config.json" ]; then
    SHUTTER_HOME="$HOME_DIR" "$VENV/bin/shutter" init >/dev/null \
        || die "could not create $HOME_DIR/config.json with 'shutter init'"
    echo "Created $HOME_DIR/config.json"
fi

echo "Registering model $MODEL_ID in $HOME_DIR/config.json"
(
    cd "$ENGINE"
    SHUTTER_HOME="$HOME_DIR" "$PYBIN" - "$WEIGHTS_EXPLICIT" "$WEIGHTS_PATH" <<'PY'
import os
import sys

from shutter.core.config import Config

MODEL_ID = "longcat-avatar-cuda"
explicit = sys.argv[1] == "1"
weights = sys.argv[2] if explicit else ""

try:
    cfg = Config.load()
except Exception as exc:
    sys.stderr.write("error: could not read config.json: %s\n" % (exc,))
    raise SystemExit(1)

models = dict(cfg.models or {})
spec = dict(models.get(MODEL_ID) or {})
if explicit:
    spec["dir"] = weights
else:
    old_dir = spec.get("dir")
    if not old_dir:
        spec["dir"] = os.path.join("models", MODEL_ID)
    else:
        raw = str(old_dir)
        if "\\" in raw or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
            sys.stderr.write(
                "error: existing %s dir %r is a Windows path; pass --weights with a Linux path under ~/.shutter\n"
                % (MODEL_ID, raw)
            )
            raise SystemExit(1)
        resolved = os.path.expanduser(raw)
        if not os.path.isabs(resolved):
            resolved = os.path.join(cfg.home, resolved)
        resolved = os.path.normpath(resolved)
        if resolved == "/mnt" or resolved.startswith("/mnt/"):
            sys.stderr.write(
                "error: existing %s dir %r is on /mnt (Windows filesystem); pass --weights with a Linux path under ~/.shutter\n"
                % (MODEL_ID, raw)
            )
            raise SystemExit(1)
        spec["dir"] = raw

spec["adapter"] = MODEL_ID
models[MODEL_ID] = spec
cfg.models = models
try:
    cfg.save()
except Exception as exc:
    sys.stderr.write("error: could not save config.json: %s\n" % (exc,))
    raise SystemExit(1)

weights_dir = cfg.model_dir(MODEL_ID)
if not os.path.isabs(weights_dir):
    weights_dir = os.path.join(cfg.home, weights_dir)
weights_dir = os.path.normpath(weights_dir)
print("Config: " + cfg.path)
print("Model: %s (adapter=%s)" % (MODEL_ID, spec["adapter"]))
print("Weights directory: " + weights_dir)
if os.path.isdir(weights_dir):
    print("Weights: present")
else:
    print("Weights: missing - provision the official LongCat-Video-Avatar 1.6 CUDA weights there manually; bootstrap never downloads weights.")
PY
) || die "could not register $MODEL_ID in config.json"

# ---- optional ~/.local/bin/shutter link (default home only; never replace a file)
link_shutter_cli() {
    local default_norm=""
    if [ -n "${HOME:-}" ]; then
        default_norm="$(normalize_abs_path "${HOME%/}/.shutter")" || default_norm=""
    fi
    if [ -z "$default_norm" ] || [ "$HOME_DIR" != "$default_norm" ]; then
        echo "Home is not the default ~/.shutter; ~/.local/bin/shutter was left alone"
        return 0
    fi
    local bindir="$HOME/.local/bin" link="$HOME/.local/bin/shutter"
    mkdir -p "$bindir" || die "could not create $bindir"
    if [ -L "$link" ]; then
        ln -sf "$VENV/bin/shutter" "$link" || die "could not update symlink $link"
        echo "Linked $link -> $VENV/bin/shutter"
    elif [ -e "$link" ]; then
        echo "Left existing non-symlink $link untouched"
    else
        ln -s "$VENV/bin/shutter" "$link" || die "could not link $link"
        echo "Linked $link -> $VENV/bin/shutter"
    fi
}

link_shutter_cli

echo "Setup complete."
echo "Start the engine with: $VENV/bin/shutter serve --host 127.0.0.1 --port $PORT (or rerun with --serve)"
echo "This script never downloads model weights and never submits jobs."
