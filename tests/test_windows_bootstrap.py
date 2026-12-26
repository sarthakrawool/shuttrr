"""No-generation tests for the Windows 11 + WSL2 bootstrap and PowerShell launcher.

Everything here is static or mocked: no model weights, no ML imports, no GPU work,
no real Windows/WSL2 calls, no network beyond a loopback HTTP fixture, and never
any process stop/kill. Run with the standard library only:

    python3 -m unittest discover -s tests -p 'test_windows_bootstrap.py' -v

The tests target the Linux bootstrap directly (with fixture uname/os-release/GPU
commands and a fake pip module) and inspect the PowerShell launcher statically;
they also load docs/WINDOWS.md.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


REPO = Path(__file__).resolve().parents[1]
BOOTSTRAP = REPO / "scripts" / "windows" / "bootstrap-wsl.sh"
PS1 = REPO / "scripts" / "windows" / "shuttrr.ps1"
DOC = REPO / "docs" / "WINDOWS.md"
BASH = shutil.which("bash") or "/bin/bash"
MODEL_ID = "longcat-avatar-cuda"

TOOL_NAMES = [
    "awk", "basename", "cat", "chmod", "cp", "date", "dirname", "find",
    "head", "ln", "mkdir", "mktemp", "mv", "rm", "rmdir", "sed", "tar",
]


def find_supported_python() -> Optional[str]:
    candidates: List[str] = []
    for name in ("python3.12", "python3.11", "python3.13"):
        p = shutil.which(name)
        if p:
            candidates.append(p)
    candidates.append(sys.executable)
    p3 = shutil.which("python3")
    if p3:
        candidates.append(p3)
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            out = subprocess.check_output(
                [candidate, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                stderr=subprocess.DEVNULL, universal_newlines=True, timeout=10,
            ).strip()
        except Exception:
            continue
        try:
            major, minor = [int(x) for x in out.split(".")[:2]]
        except ValueError:
            continue
        if (3, 11) <= (major, minor) <= (3, 13):
            return candidate
    return None


def write_text(path: Path, text: str, executable: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def make_fixture_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    write_text(root / "pyproject.toml", textwrap.dedent("""\
        [build-system]
        requires = ["setuptools"]
        build-backend = "setuptools.build_meta"

        [project]
        name = "shuttrr"
        version = "0.0-test"
        requires-python = ">=3.11"
    """))
    write_text(root / "shutter" / "__init__.py", '__version__ = "0.0-test"\n')
    write_text(root / "shutter" / "core" / "__init__.py", "")
    # Real Config implementation (stdlib-only) so merge behavior is exercised, not mocked.
    for name in ("config.py", "host.py"):
        shutil.copyfile(REPO / "shutter" / "core" / name, root / "shutter" / "core" / name)
    # Files --copy must exclude.
    write_text(root / ".git" / "HEAD", "ref: refs/heads/test\n")
    write_text(root / "shutter" / "__pycache__" / "cached.pyc", "not code")
    write_text(root / "shutter" / "stale.pyc", "not code")
    write_text(root / "shuttrr_engine.egg-info" / "PKG-INFO", "Name: shuttrr\n")
    return root


FAKE_PIP_INIT = '__version__ = "0.0-test"\n'
FAKE_PIP_MAIN = r'''
import json
import os
import sys
import sysconfig

args = sys.argv[1:]
log_path = os.environ.get("MOCK_PIP_LOG")
kind = "other"
if args and args[0] in ("--version", "-V"):
    kind = "version"
elif args[:2] == ["install", "-e"]:
    kind = "editable"
elif args[:2] == ["install", "-r"]:
    kind = "requirements"
elif args[:1] == ["install"] and "imageio-ffmpeg" in args:
    kind = "imageio-ffmpeg"
if log_path:
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "kind": kind, "argv": args, "prefix": sys.prefix,
            "executable": sys.executable,
        }) + "\n")


def write_shim(path, body):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
    os.chmod(path, 0o755)


if kind == "version":
    print("pip 0.0-test (fake)")
    raise SystemExit(0)

if kind == "editable":
    engine = os.path.abspath(args[2])
    purelib = sysconfig.get_path("purelib")
    os.makedirs(purelib, exist_ok=True)
    with open(os.path.join(purelib, "shuttrr-test.pth"), "w", encoding="utf-8") as fh:
        fh.write(engine + "\n")
    bindir = os.path.join(sys.prefix, "bin")
    os.makedirs(bindir, exist_ok=True)
    shim = (
        "#!/bin/sh\n"
        "if [ \"${1:-}\" = \"--help\" ]; then echo fake-shutter; exit 0; fi\n"
        "if [ \"${1:-}\" = \"init\" ]; then\n"
        "  home=\"${SHUTTER_HOME:?}\"\n"
        "  if [ ! -f \"$home/config.json\" ]; then printf '{\"models\": {}}\\n' > \"$home/config.json\"; fi\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n"
    )
    write_shim(os.path.join(bindir, "shutter"), shim)
    raise SystemExit(0)

if kind == "imageio-ffmpeg":
    purelib = sysconfig.get_path("purelib")
    os.makedirs(purelib, exist_ok=True)
    exe = os.path.join(sys.prefix, "fake-imageio-ffmpeg")
    write_shim(exe, "#!/bin/sh\nexit 0\n")
    with open(os.path.join(purelib, "imageio_ffmpeg.py"), "w", encoding="utf-8") as fh:
        fh.write("_EXE = %r\n\ndef get_ffmpeg_exe():\n    return _EXE\n" % exe)
    raise SystemExit(0)

if kind == "requirements" or args == ["install", "--no-build-isolation", "flash-attn==2.7.4.post1"]:
    raise SystemExit(0)

sys.stderr.write("fake pip: unsupported arguments: %r\n" % (args,))
raise SystemExit(2)
'''


def start_loopback_server(
    routes: Dict[str, Tuple[int, Any]],
    api_key: Optional[str] = "secret",
    seen: Optional[List[Tuple[str, Optional[str]]]] = None,
) -> Tuple[http.server.ThreadingHTTPServer, int, threading.Thread]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802 - stdlib callback name
            auth = self.headers.get("Authorization")
            if seen is not None:
                seen.append((self.path, auth))
            if api_key is not None and auth != "Bearer " + api_key:
                body = b'{"ok": false, "error": "unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return
            status, payload = routes.get(self.path, (404, {"error": "not found"}))
            if isinstance(payload, bytes):
                body = payload
            elif isinstance(payload, str):
                body = payload.encode("utf-8")
            else:
                body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1], thread


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class WindowsBootstrapTest(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.python = find_supported_python()
        if not self.python:
            self.skipTest("no Python 3.11-3.13 available for venv fixtures")
        self.tmp = Path(tempfile.mkdtemp(prefix="shuttrr-win-fixture-"))
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        # A space in the Windows-side user home also gives the default home
        # (~/.shutter) a space, exercising quoting throughout the bootstrap.
        self.user_home = self.tmp / "user home"
        self.user_home.mkdir(parents=True)
        self.mockbin = self.tmp / "mockbin"
        self.mockbin.mkdir()
        self.toolbin = self.tmp / "toolbin"
        self.toolbin.mkdir()
        for name in TOOL_NAMES:
            found = shutil.which(name)
            if found:
                os.symlink(found, str(self.toolbin / name))
        self.add_python_symlink()
        self._write_mock_uname()
        self._write_mock_nvidia_smi()
        self._write_mock_sudo()
        self.os_release = self.tmp / "os-release"
        self._write_os_release("ubuntu", "24.04", "Ubuntu 24.04.1 LTS")
        self.gpu_dev = self.tmp / "dxg"
        self.gpu_dev.write_text("mock dxg\n", encoding="utf-8")
        self.source = make_fixture_repo(self.tmp / "fixture-repo")
        write_text(self.mockbin / "apt-get", "#!/bin/sh\nexit 0\n", executable=True)
        self.fake_pip_site = self.tmp / "fake-pip-site"
        write_text(self.fake_pip_site / "pip" / "__init__.py", FAKE_PIP_INIT)
        write_text(self.fake_pip_site / "pip" / "__main__.py", FAKE_PIP_MAIN)
        self.pip_log = self.tmp / "pip.log"
        self.sudo_log = self.tmp / "sudo.log"
        self.serve_log = self.tmp / "serve.log"

    # ------------------------------------------------------------ fixture helpers

    def add_python_symlink(self, name: str = "python3.12") -> None:
        assert self.python is not None
        link = self.mockbin / name
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(self.python, str(link))

    def remove_mock_python(self) -> None:
        link = self.mockbin / "python3.12"
        if link.exists() or link.is_symlink():
            link.unlink()

    def add_mock_ffmpeg(self) -> None:
        write_text(self.mockbin / "ffmpeg", "#!/bin/sh\nexit 0\n", executable=True)

    def add_mock_uv(self) -> None:
        write_text(self.mockbin / "uv", "#!/bin/sh\nexit 0\n", executable=True)

    def _write_os_release(self, os_id: str, version_id: str, pretty: str) -> None:
        write_text(self.os_release, textwrap.dedent(f"""\
            PRETTY_NAME="{pretty}"
            NAME="Fixture Linux"
            ID={os_id}
            ID_LIKE=debian
            VERSION_ID="{version_id}"
            VERSION="fixture"
            UBUNTU_CODENAME=fixture
        """))

    def _write_mock_uname(self) -> None:
        write_text(self.mockbin / "uname", textwrap.dedent("""\
            #!/bin/sh
            case "${1:-}" in
              -s) printf '%s\\n' "${MOCK_UNAME_S:-Linux}" ;;
              -r) printf '%s\\n' "${MOCK_UNAME_R:-6.6.87.2-microsoft-standard-WSL2}" ;;
              -m) printf '%s\\n' "${MOCK_UNAME_M:-x86_64}" ;;
              *) printf 'unsupported\\n' ;;
            esac
        """), executable=True)

    def _write_mock_nvidia_smi(self) -> None:
        write_text(self.mockbin / "nvidia-smi", textwrap.dedent("""\
            #!/bin/sh
            if [ "${MOCK_GPU_FAIL:-0}" = "1" ]; then
              echo "NVIDIA-SMI has failed" >&2
              exit 1
            fi
            if [ "${MOCK_GPU_EMPTY:-0}" = "1" ]; then
              exit 0
            fi
            printf '%s\\n' "${MOCK_GPU_LINE:-NVIDIA GeForce RTX 4090, 566.14}"
        """), executable=True)

    def _write_mock_sudo(self) -> None:
        write_text(self.mockbin / "sudo", textwrap.dedent("""\
            #!/bin/sh
            {
              printf 'cmd'
              for arg in "$@"; do printf ' [%s]' "$arg"; done
              printf '\\n'
            } >> "${MOCK_SUDO_LOG:?}"
            exit 0
        """), executable=True)

    def default_env(self) -> Dict[str, str]:
        path = os.pathsep.join([str(self.mockbin), str(self.toolbin)])
        return {
            "PATH": path,
            "HOME": str(self.user_home),
            "TMPDIR": str(self.tmp),
            "LANG": "C",
            "LC_ALL": "C",
            "PYTHONPATH": str(self.fake_pip_site),
            "MOCK_PIP_LOG": str(self.pip_log),
            "MOCK_SUDO_LOG": str(self.sudo_log),
            "MOCK_SERVE_LOG": str(self.serve_log),
            "MOCK_UNAME_S": "Linux",
            "MOCK_UNAME_R": "6.6.87.2-microsoft-standard-WSL2",
            "MOCK_UNAME_M": "x86_64",
            "SHUTTER_OS_RELEASE": str(self.os_release),
            "SHUTTER_GPU_DEVICE": str(self.gpu_dev),
        }

    def run_bootstrap(
        self,
        args: List[str],
        env: Optional[Dict[str, str]] = None,
        timeout: int = 120,
    ) -> subprocess.CompletedProcess:
        full_env = self.default_env()
        if env:
            full_env.update(env)
        return subprocess.run(
            [BASH, str(BOOTSTRAP)] + args,
            cwd=str(REPO), env=full_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True, timeout=timeout, check=False,
        )

    def pip_entries(self) -> List[Dict[str, Any]]:
        if not self.pip_log.exists():
            return []
        rows = []
        for line in self.pip_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def default_home(self) -> Path:
        return self.user_home / ".shutter"

    def write_config(self, payload: Dict[str, Any], home: Optional[Path] = None) -> Path:
        home = home or self.default_home()
        home.mkdir(parents=True, exist_ok=True)
        path = home / "config.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def install_args(self, *extra: str) -> List[str]:
        return ["--source", str(self.source)] + list(extra)

    # ------------------------------------------------------------ help / validation

    def test_help_and_usage_errors(self) -> None:
        res = self.run_bootstrap(["--help"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Shuttrr bootstrap for Windows 11 + WSL2 Ubuntu + NVIDIA CUDA", res.stdout)
        self.assertIn("4 (--status) port free and engine missing, 64 usage error.", res.stdout)
        self.assertNotIn("set -euo", res.stdout)

        bad_cases = [
            ["--port", "0"],
            ["--port", "65536"],
            ["--port", "abc"],
            ["--port", "08484x"],
            ["--port"],
            ["--unknown"],
            ["positional"],
            ["--check", "--status"],
            ["--home", "/mnt/c/Users/me/.shutter"],
            ["--home", "/mnt"],
            ["--home", "C:\\Users\\me\\.shutter"],
            ["--home", "C:/Users/me/.shutter"],
            ["--home", "relative/path"],
            ["--home", "/"],
            ["--home", "/tmp/../mnt/c/.shutter"],
            ["--weights", "/mnt/d/weights"],
            ["--weights", "D:\\weights"],
            ["--weights/"],
            ["--home="],
        ]
        for args in bad_cases:
            with self.subTest(args=args):
                res = self.run_bootstrap(args)
                self.assertEqual(res.returncode, 64, (args, res.stdout, res.stderr))

        env_cases = [
            {"SHUTTER_HOME": "/mnt/c/x"},
            {"SHUTTER_CUDA_RUNTIME_DIR": "/mnt/c/runtime"},
            {"SHUTTER_CUDA_RUNTIME_VENV": "/mnt/c/runtime/venv"},
            {"SHUTTER_CUDA_RUNTIME_DIR": str(self.default_home())},
            {"SHUTTER_CUDA_RUNTIME_VENV": str(self.default_home() / "venv")},
            {"SHUTTER_CUDA_RUNTIME_VENV": str(self.default_home())},
            {"SHUTTER_RUNTIME_REQUIREMENTS": "C:\\req.txt"},
        ]
        for env in env_cases:
            with self.subTest(env=env):
                res = self.run_bootstrap(["--check", "--source", str(self.source)], env=env)
                self.assertEqual(res.returncode, 64, (env, res.stdout, res.stderr))

        # /mnt is allowed for read-only inputs (source, requirements), then fails as missing file.
        res = self.run_bootstrap(
            ["--check"],
            env={"SHUTTER_ENGINE_SOURCE": "/mnt/c/nope"},
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("engine source directory not found", res.stderr)
        self.assertNotIn("Windows path", res.stderr)
        res = self.run_bootstrap(
            ["--check"],
            env={"SHUTTER_ENGINE_SOURCE": "/mnt/c/repo", "SHUTTER_OS_RELEASE": str(self.os_release)},
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("engine source directory not found", res.stderr)
        self.assertNotIn("Windows path", res.stderr)
        res = self.run_bootstrap(self.install_args("--runtime-requirements", "/mnt/c/does-not-exist.txt"))
        self.assertEqual(res.returncode, 1)
        self.assertIn("runtime requirements file not found", res.stderr)
        self.assertNotIn("Windows path", res.stderr)
        res = self.run_bootstrap(["--source", "/mnt/c/nope"])
        self.assertEqual(res.returncode, 1)
        self.assertIn("engine source directory not found", res.stderr)

    # ------------------------------------------------------------ check mode

    def test_check_healthy_does_not_create_home_or_change_files(self) -> None:
        res = self.run_bootstrap(["--check", "--source", str(self.source)])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("PASS   platform: Linux x86_64", res.stdout)
        self.assertIn("PASS   WSL2: kernel reports WSL2", res.stdout)
        self.assertIn("PASS   distro:", res.stdout)
        self.assertIn("PASS   GPU: NVIDIA GeForce RTX 4090, 566.14", res.stdout)
        self.assertIn("PASS   python:", res.stdout)
        self.assertIn("PASS   runtime requirements: " + str(BOOTSTRAP.with_name("requirements-cuda.txt")), res.stdout)
        self.assertIn("Summary: ", res.stdout)
        self.assertFalse(self.default_home().exists())
        self.assertFalse(self.user_home.joinpath(".local").exists())

    def test_check_failures_and_skip_gpu(self) -> None:
        cases = [
            ("wsl1", {"MOCK_UNAME_R": "5.15.153.1-microsoft-standard"}, "WSL2"),
            ("not-linux", {"MOCK_UNAME_S": "Darwin"}, "expected Linux"),
            ("not-x86", {"MOCK_UNAME_M": "aarch64"}, "x86_64"),
            ("missing-dxg", {"SHUTTER_GPU_DEVICE": str(self.tmp / "missing-dxg")}, "missing-dxg is missing"),
            ("smi-failed", {"MOCK_GPU_FAIL": "1"}, "nvidia-smi"),
            ("smi-empty", {"MOCK_GPU_EMPTY": "1"}, "reported no GPU"),
        ]
        for name, env, expected in cases:
            with self.subTest(case=name):
                res = self.run_bootstrap(["--check", "--source", str(self.source)], env=env)
                self.assertEqual(res.returncode, 1, (name, res.stdout, res.stderr))
                self.assertIn(expected, res.stdout + res.stderr)

        with self.subTest(case="missing-device-skipped"):
            res = self.run_bootstrap(
                ["--check", "--source", str(self.source), "--skip-gpu-check"],
                env={"SHUTTER_GPU_DEVICE": str(self.tmp / "missing-dxg")},
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("SKIP   GPU: skipped (--skip-gpu-check)", res.stdout)

        distro_cases = [
            ("ubuntu-20.04", "ubuntu", "20.04", "too old"),
            ("debian", "debian", "12", "not Ubuntu"),
            ("ubuntu-bad-version", "ubuntu", "24", "too old"),
        ]
        for name, os_id, version, expected in distro_cases:
            with self.subTest(case=name):
                other_os = self.tmp / (name + "-os-release")
                write_text(other_os, f'ID={os_id}\nVERSION_ID="{version}"\nPRETTY_NAME="Fixture {name}"\n')
                res = self.run_bootstrap(
                    ["--check", "--source", str(self.source)],
                    env={"SHUTTER_OS_RELEASE": str(other_os)},
                )
                self.assertEqual(res.returncode, 1, (name, res.stdout, res.stderr))
                self.assertIn(expected, res.stdout + res.stderr)

        with self.subTest(case="missing-source"):
            res = self.run_bootstrap(["--check", "--source", str(self.tmp / "missing-repo")])
            self.assertEqual(res.returncode, 1)
            self.assertIn("engine source directory not found", res.stderr)

        with self.subTest(case="missing-os-release"):
            res = self.run_bootstrap(
                ["--check", "--source", str(self.source)],
                env={"SHUTTER_OS_RELEASE": str(self.tmp / "missing-os-release")},
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("could not read", res.stdout + res.stderr)

    def test_check_python_uv_fallback_and_no_python_failure(self) -> None:
        self.remove_mock_python()
        res = self.run_bootstrap(["--check", "--source", str(self.source)])
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("FAIL   python: no Python 3.11-3.13, uv, or curl+tar", res.stdout)

        self.add_mock_uv()
        res = self.run_bootstrap(["--check", "--source", str(self.source)])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("WARN   python: no Python 3.11-3.13 on PATH; uv at", res.stdout)

    def test_check_runtime_requirements_file(self) -> None:
        req = write_text(self.tmp / "cuda-requirements.txt", "# fixture only\n")
        res = self.run_bootstrap(
            ["--check", "--source", str(self.source), "--runtime-requirements", str(req)]
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("PASS   runtime requirements: " + str(req), res.stdout)
        self.assertFalse(self.default_home().exists())

    # ------------------------------------------------------------ install mode

    def test_install_fresh_registers_model_and_installs_pinned_runtime(self) -> None:
        res = self.run_bootstrap(self.install_args("--install-prereqs", "--port", "9123"))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("Setup complete.", res.stdout)
        self.assertIn("Model: longcat-avatar-cuda (adapter=longcat-avatar-cuda)", res.stdout)
        self.assertIn("Weights: missing - provision the official LongCat-Video-Avatar 1.6 CUDA weights", res.stdout)
        self.assertIn("never downloads model weights", res.stdout)

        home = self.default_home()
        config = json.loads((home / "config.json").read_text(encoding="utf-8"))
        spec = config["models"][MODEL_ID]
        self.assertEqual(spec["adapter"], MODEL_ID)
        self.assertEqual(spec["dir"], "models/" + MODEL_ID)

        engine_venv = home / "venv"
        runtime_venv = home / "cuda-runtime" / "venv"
        self.assertTrue((engine_venv / "bin" / "python").exists())
        self.assertTrue((engine_venv / "bin" / "shutter").exists())
        self.assertTrue((runtime_venv / "bin" / "python").exists())
        self.assertNotEqual(engine_venv.resolve(), runtime_venv.resolve())

        entries = self.pip_entries()
        editable = [e for e in entries if e["kind"] == "editable"]
        self.assertEqual(len(editable), 1)
        self.assertEqual(Path(editable[0]["prefix"]).resolve(), engine_venv.resolve())
        self.assertEqual(editable[0]["argv"], ["install", "-e", str(self.source)])
        runtime_installs = [e for e in entries if Path(e["prefix"]).resolve() == runtime_venv.resolve()
                            and e["argv"][:1] == ["install"]]
        self.assertEqual([e["argv"] for e in runtime_installs], [
            ["install", "-r", str(BOOTSTRAP.with_name("requirements-cuda.txt"))],
            ["install", "--no-build-isolation", "flash-attn==2.7.4.post1"],
        ])
        imageio = [e for e in entries if e["kind"] == "imageio-ffmpeg"]
        self.assertEqual(len(imageio), 1)
        self.assertEqual(Path(imageio[0]["prefix"]).resolve(), engine_venv.resolve())
        self.assertNotIn("[mlx]", " ".join(editable[0]["argv"]))

        ffmpeg_link = home / "bin" / "ffmpeg"
        self.assertTrue(ffmpeg_link.is_symlink())
        self.assertTrue(os.access(str(ffmpeg_link.resolve()), os.X_OK))

        # Default home gets the CLI link; it points at the engine venv CLI.
        cli_link = self.user_home / ".local" / "bin" / "shutter"
        self.assertTrue(cli_link.is_symlink())
        self.assertEqual(Path(os.readlink(str(cli_link))), engine_venv / "bin" / "shutter")

        # --install-prereqs runs only the documented apt whitelist via sudo.
        sudo_lines = self.sudo_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(sudo_lines, [
            "cmd [apt-get] [update]",
            "cmd [env] [DEBIAN_FRONTEND=noninteractive] [apt-get] [install] [-y] "
            "[--no-install-recommends] [python3-venv] [ffmpeg] [ca-certificates] [curl] [tar]",
        ])

    def test_install_merge_preserves_keys_and_uses_separate_runtime_venv(self) -> None:
        home = self.default_home()
        req = write_text(self.tmp / "reviewed-cuda-requirements.txt", "# reviewed fixture pins\n")
        config_path = self.write_config({
            "port": 8585,
            "api_key": "keep-secret",
            "custom_top_level": {"keep": True, "n": 3},
            "models": {
                MODEL_ID: {
                    "dir": "models/my-existing-weights",
                    "adapter": "old-adapter",
                    "options": {"steps": 8, "resolution": "480p"},
                    "model_extra": "keep-me",
                },
                "other-model": {"dir": "models/other", "adapter": "other"},
            },
        })
        before = json.loads(config_path.read_text(encoding="utf-8"))

        res = self.run_bootstrap(self.install_args("--runtime-requirements", str(req)))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertFalse(any("flash-attn==2.7.4.post1" in e["argv"] for e in self.pip_entries()))
        self.assertNotIn("Weights: present", res.stdout)
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["port"], 8585)
        self.assertEqual(cfg["api_key"], "keep-secret")
        self.assertEqual(cfg["custom_top_level"], {"keep": True, "n": 3})
        self.assertEqual(cfg["models"]["other-model"], before["models"]["other-model"])
        spec = cfg["models"][MODEL_ID]
        self.assertEqual(spec["adapter"], MODEL_ID)
        self.assertEqual(spec["dir"], "models/my-existing-weights")
        self.assertEqual(spec["options"], {"steps": 8, "resolution": "480p"})
        self.assertEqual(spec["model_extra"], "keep-me")

        engine_venv = home / "venv"
        runtime_venv = home / "cuda-runtime" / "venv"
        entries = self.pip_entries()
        req_entries = [e for e in entries if e["kind"] == "requirements"]
        self.assertEqual(len(req_entries), 1)
        self.assertEqual(Path(req_entries[0]["prefix"]).resolve(), runtime_venv.resolve())
        self.assertEqual(req_entries[0]["argv"], ["install", "-r", str(req)])
        editable = [e for e in entries if e["kind"] == "editable"]
        self.assertEqual(len(editable), 1)
        self.assertEqual(Path(editable[0]["prefix"]).resolve(), engine_venv.resolve())

        # Explicit Linux weights directory updates only dir and reports present.
        # Passing the requirements file again reinstalls it only in the runtime venv.
        weights = self.tmp / "weights dir" / "longcat"
        weights.mkdir(parents=True)
        res = self.run_bootstrap(
            self.install_args("--weights", str(weights), "--runtime-requirements", str(req))
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("Weights: present", res.stdout)
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["models"][MODEL_ID]["dir"], str(weights))
        self.assertEqual(cfg["models"][MODEL_ID]["options"], {"steps": 8, "resolution": "480p"})
        self.assertEqual(cfg["models"][MODEL_ID]["adapter"], MODEL_ID)
        self.assertEqual(cfg["custom_top_level"], {"keep": True, "n": 3})
        # Existing engine/runtime venv were reused; only the requirements reinstall ran.
        entries2 = self.pip_entries()
        self.assertEqual(len([e for e in entries2 if e["kind"] == "editable"]), 1)
        self.assertEqual(len([e for e in entries2 if e["kind"] == "requirements"]), 2)
        self.assertTrue(all(Path(e["prefix"]).resolve() == runtime_venv.resolve()
                            for e in entries2 if e["kind"] == "requirements"))

        # Existing configured dir under /mnt (or a Windows path) is rejected before save.
        for bad_dir in ("/mnt/c/weights/longcat", "C:/weights/longcat", "C:\\weights\\longcat"):
            with self.subTest(bad_dir=bad_dir):
                bad_cfg = {
                    "custom_top_level": {"keep": True},
                    "models": {MODEL_ID: {"dir": bad_dir, "adapter": "old", "options": {"steps": 8}}},
                }
                config_path.write_text(json.dumps(bad_cfg, indent=2) + "\n", encoding="utf-8")
                raw_before = config_path.read_bytes()
                res = self.run_bootstrap(self.install_args())
                self.assertEqual(res.returncode, 1, (bad_dir, res.stdout, res.stderr))
                self.assertIn("error:", res.stderr)
                self.assertEqual(config_path.read_bytes(), raw_before)

    def test_install_idempotent_corruption_and_system_ffmpeg(self) -> None:
        self.add_mock_ffmpeg()
        res = self.run_bootstrap(self.install_args())
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("ffmpeg: using system", res.stdout)
        home = self.default_home()
        self.assertFalse((home / "bin" / "ffmpeg").exists())
        self.assertEqual([e for e in self.pip_entries() if e["kind"] == "imageio-ffmpeg"], [])
        self.assertEqual(len([e for e in self.pip_entries() if e["kind"] == "editable"]), 1)

        # Second run is idempotent.
        res = self.run_bootstrap(self.install_args())
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("Engine already installed", res.stdout)
        self.assertIn("Using existing Python environment", res.stdout)
        self.assertEqual(len([e for e in self.pip_entries() if e["kind"] == "editable"]), 1)
        self.assertEqual(list(home.glob("venv.broken-*")), [])

        # Corrupt runtime venv -> moved aside with contents intact, then recreated.
        runtime_venv = home / "cuda-runtime" / "venv"
        shutil.rmtree(str(runtime_venv))
        runtime_venv.write_text("broken runtime marker\n", encoding="utf-8")
        res = self.run_bootstrap(self.install_args())
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("Moving existing", res.stdout)
        broken_runtime = list((home / "cuda-runtime").glob("venv.broken-*"))
        self.assertEqual(len(broken_runtime), 1)
        self.assertEqual(broken_runtime[0].read_text(encoding="utf-8"), "broken runtime marker\n")
        self.assertTrue((runtime_venv / "bin" / "python").exists())
        self.assertEqual(len([e for e in self.pip_entries() if e["kind"] == "editable"]), 1)

        # Corrupt engine venv -> moved aside, engine reinstalled into a fresh venv.
        engine_venv = home / "venv"
        shutil.rmtree(str(engine_venv))
        engine_venv.write_text("broken engine marker\n", encoding="utf-8")
        res = self.run_bootstrap(self.install_args())
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        broken_engine = list(home.glob("venv.broken-*"))
        self.assertEqual(len(broken_engine), 1)
        self.assertEqual(broken_engine[0].read_text(encoding="utf-8"), "broken engine marker\n")
        self.assertTrue((engine_venv / "bin" / "shutter").exists())
        self.assertEqual(len([e for e in self.pip_entries() if e["kind"] == "editable"]), 2)

        # A non-symlink ~/.local/bin/shutter is left untouched.
        cli_link = self.user_home / ".local" / "bin" / "shutter"
        cli_link.unlink()
        cli_link.write_text("user file\n", encoding="utf-8")
        res = self.run_bootstrap(self.install_args())
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("Left existing non-symlink", res.stdout)
        self.assertEqual(cli_link.read_text(encoding="utf-8"), "user file\n")

    def test_install_copy_engine_and_reinstall(self) -> None:
        res = self.run_bootstrap(self.install_args("--copy"))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        home = self.default_home()
        copy_dir = home / "engine"
        self.assertTrue((copy_dir / "pyproject.toml").is_file())
        self.assertTrue((copy_dir / "shutter" / "__init__.py").is_file())
        self.assertFalse((copy_dir / ".git").exists())
        self.assertFalse((copy_dir / "shutter" / "__pycache__").exists())
        self.assertFalse((copy_dir / "shutter" / "stale.pyc").exists())
        self.assertFalse((copy_dir / "shuttrr_engine.egg-info").exists())
        self.assertEqual(list(home.glob(".engine-stage.*")), [])
        editable = [e for e in self.pip_entries() if e["kind"] == "editable"]
        self.assertEqual(len(editable), 1)
        self.assertEqual(Path(editable[0]["argv"][2]), copy_dir)

        # Reuse existing valid copy unless --reinstall.
        res = self.run_bootstrap(self.install_args("--copy"))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("Reusing copied engine source", res.stdout)
        self.assertEqual(len([e for e in self.pip_entries() if e["kind"] == "editable"]), 1)

        # --reinstall moves old copy aside and refreshes from source.
        (self.source / "NEW_MARKER.txt").write_text("fresh copy\n", encoding="utf-8")
        res = self.run_bootstrap(self.install_args("--copy", "--reinstall"))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertEqual(len([e for e in self.pip_entries() if e["kind"] == "editable"]), 2)
        old_copies = list(home.glob("engine.old-*"))
        self.assertEqual(len(old_copies), 1)
        self.assertFalse((old_copies[0] / "NEW_MARKER.txt").exists())
        self.assertEqual((copy_dir / "NEW_MARKER.txt").read_text(encoding="utf-8"), "fresh copy\n")
        self.assertTrue((copy_dir / "pyproject.toml").is_file())

    def test_install_refuses_copy_into_itself_or_nested_source(self) -> None:
        nested_root = self.default_home() / "engine"
        nested_source = make_fixture_repo(nested_root / "nested-repo")
        res = self.run_bootstrap(["--source", str(nested_source), "--copy"])
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("nested inside its target", res.stderr)
        self.assertTrue((nested_source / "pyproject.toml").is_file())

        outer = self.tmp / "outer source"
        outer_source = make_fixture_repo(outer)
        inner_home = outer / ".shutter"
        res = self.run_bootstrap(["--source", str(outer_source), "--copy", "--home", str(inner_home)])
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("own target", res.stderr)
        self.assertTrue((outer_source / "pyproject.toml").is_file())

    # ------------------------------------------------------------ status mode

    def make_installed_shutter(self, home: Path, body: Optional[str] = None) -> Path:
        venv = home / "venv"
        (venv / "bin").mkdir(parents=True, exist_ok=True)
        assert self.python is not None
        py = venv / "bin" / "python"
        if py.exists() or py.is_symlink():
            py.unlink()
        os.symlink(self.python, str(py))
        shutter = venv / "bin" / "shutter"
        write_text(shutter, body or "#!/bin/sh\nexit 0\n", executable=True)
        return shutter

    def test_status_exit_codes_and_bearer_probe(self) -> None:
        home = self.default_home()
        # No engine, free port -> 4; nothing should be created.
        port = free_loopback_port()
        res = self.run_bootstrap(["--status", "--port", str(port)])
        self.assertEqual(res.returncode, 4, res.stdout + res.stderr)
        self.assertIn("free: 127.0.0.1:%d" % port, res.stdout)
        self.assertIn("engine: missing", res.stdout)
        self.assertFalse(home.exists())

        # Engine installed, free port -> 3.
        self.make_installed_shutter(home)
        self.write_config({"api_key": "secret"})
        res = self.run_bootstrap(["--status", "--port", str(port)])
        self.assertEqual(res.returncode, 3, res.stdout + res.stderr)
        self.assertIn("engine: installed", res.stdout)

        # Healthy server requires the configured Bearer token and probes both endpoints.
        seen: List[Tuple[str, Optional[str]]] = []
        routes = {"/v1/health": (200, {"ok": True, "version": "test"}),
                  "/v1/system": (200, {"ok": True, "platform": "linux"})}
        server, port, _ = start_loopback_server(routes, api_key="secret", seen=seen)
        try:
            res = self.run_bootstrap(["--status", "--port", str(port)])
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("healthy: Shuttrr engine is running on 127.0.0.1:%d" % port, res.stdout)
        self.assertEqual([p for p, _ in seen], ["/v1/health", "/v1/system"])
        self.assertTrue(all(auth == "Bearer secret" for _, auth in seen))

        # Wrong key -> 401 -> occupied/unhealthy 2.
        self.write_config({"api_key": "wrong"})
        server, port, _ = start_loopback_server(routes, api_key="secret")
        try:
            res = self.run_bootstrap(["--status", "--port", str(port)])
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertIn("occupied:", res.stdout)

        # Different unhealthy responses all map to 2.
        unhealthy_routes = [
            ({"ok": False}, {"/v1/health": (200, {"ok": False}), "/v1/system": (200, {"ok": True})}),
            ({"bad-json"}, {"/v1/health": (200, "not json"), "/v1/system": (200, {"ok": True})}),
            ({"health-503"}, {"/v1/health": (503, {"ok": True}), "/v1/system": (200, {"ok": True})}),
            ({"system-500"}, {"/v1/health": (200, {"ok": True}), "/v1/system": (500, {"ok": True})}),
            ({"other-service"}, {"/": (200, {"hello": "world"})}),
        ]
        self.write_config({"api_key": "secret"})
        for name, bad_routes in unhealthy_routes:
            with self.subTest(case=name):
                server, port, _ = start_loopback_server(bad_routes, api_key="secret")
                try:
                    res = self.run_bootstrap(["--status", "--port", str(port)])
                finally:
                    server.shutdown()
                    server.server_close()
                self.assertEqual(res.returncode, 2, (name, res.stdout, res.stderr))
                self.assertIn("occupied:", res.stdout)

        # A non-HTTP listener is never mistaken for free.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        raw_port = int(sock.getsockname()[1])
        stop = threading.Event()

        def absorb() -> None:
            sock.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    conn.sendall(b"not http\r\n\r\n")
                except OSError:
                    pass
                conn.close()

        thread = threading.Thread(target=absorb, daemon=True)
        thread.start()
        try:
            res = self.run_bootstrap(["--status", "--port", str(raw_port)])
        finally:
            stop.set()
            sock.close()
            thread.join(timeout=2)
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)

    # ------------------------------------------------------------ serve mode

    def test_serve_exports_environment_and_execs_engine(self) -> None:
        home = self.tmp / "serve home" / ".shutter"
        runtime_dir = self.tmp / "serve runtime"
        runtime_venv = self.tmp / "other runtime venv"
        log = self.serve_log
        log.write_text("", encoding="utf-8")
        shim = textwrap.dedent(f"""\
            #!/bin/sh
            {{
              printf 'args=%s\\n' "$*"
              printf 'SHUTTER_HOME=%s\\n' "${{SHUTTER_HOME:-}}"
              printf 'SHUTTER_CUDA_RUNTIME_DIR=%s\\n' "${{SHUTTER_CUDA_RUNTIME_DIR:-}}"
              printf 'SHUTTER_CUDA_RUNTIME_VENV=%s\\n' "${{SHUTTER_CUDA_RUNTIME_VENV:-}}"
              printf 'SHUTTER_CUDA_RUNTIME_PYTHON=%s\\n' "${{SHUTTER_CUDA_RUNTIME_PYTHON:-}}"
              printf 'PATH=%s\\n' "$PATH"
            }} > "{log}"
            exit 7
        """)
        self.make_installed_shutter(home, shim)
        env = self.default_env()
        env["SHUTTER_CUDA_RUNTIME_DIR"] = str(runtime_dir)
        env["SHUTTER_CUDA_RUNTIME_VENV"] = str(runtime_venv)
        res = subprocess.run(
            [BASH, str(BOOTSTRAP), "--serve", "--home", str(home), "--port", "9191"],
            cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True, timeout=30, check=False,
        )
        self.assertEqual(res.returncode, 7, res.stdout + res.stderr)
        values = {}
        raw_path = ""
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.startswith("PATH="):
                raw_path = line[len("PATH="):]
            else:
                k, _, v = line.partition("=")
                values[k] = v
        self.assertEqual(values["args"], "serve --host 127.0.0.1 --port 9191")
        self.assertEqual(values["SHUTTER_HOME"], str(home))
        self.assertEqual(values["SHUTTER_CUDA_RUNTIME_DIR"], str(runtime_dir))
        self.assertEqual(values["SHUTTER_CUDA_RUNTIME_VENV"], str(runtime_venv))
        self.assertEqual(values["SHUTTER_CUDA_RUNTIME_PYTHON"], str(runtime_venv / "bin" / "python"))
        self.assertEqual(raw_path, os.pathsep.join((str(home / "bin"), "/usr/lib/wsl/lib", env["PATH"])))

    def test_serve_requires_installed_engine(self) -> None:
        res = self.run_bootstrap(["--serve"])
        self.assertEqual(res.returncode, 1)
        self.assertIn("engine is not installed", res.stderr)

    def test_serve_does_not_link_nondefault_home(self) -> None:
        home = self.tmp / "custom-home"
        self.make_installed_shutter(home)
        res = self.run_bootstrap(["--serve", "--home", str(home)])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertFalse((self.user_home / ".local" / "bin" / "shutter").exists())

    # ------------------------------------------------------------ static contracts

    def test_static_bootstrap_language_and_safety(self) -> None:
        text = BOOTSTRAP.read_text(encoding="utf-8")
        lower = text.lower()
        self.assertTrue(text.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("set -euo pipefail", text)
        self.assertIn("MODEL_ID=\"longcat-avatar-cuda\"", text)
        self.assertIn('exec "$VENV/bin/shutter" serve --host 127.0.0.1 --port "$PORT"', text)
        self.assertIn("SHUTTER_CUDA_RUNTIME_PYTHON", text)
        self.assertIn("/usr/lib/wsl/lib", text)
        self.assertIn("--runtime-requirements", text)
        self.assertIn("--skip-gpu-check", text)
        self.assertIn("--copy", text)
        self.assertIn("/dev/dxg", text)
        self.assertIn("nvidia-smi", text)
        self.assertIn("DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends", text)
        self.assertIn("python3-venv ffmpeg ca-certificates curl tar", text)

        # Bash 3.2 compatible: no Bash 4-only features.
        for forbidden in ("declare -A", "mapfile", "readarray", "|&", "&>>", "[["):
            self.assertNotIn(forbidden, text)

        # No destructive process/file commands, no driver/CUDA installs, no weight downloads or jobs.
        for pattern in (
            r"(?m)^\s*(?:sudo\s+)?(?:kill|pkill|killall)\b",
            r"(?m)^\s*rm\s+-rf\b",
            r"(?m)^\s*(?:sudo\s+)?(?:pip|python[0-9.]*\s+-m\s+pip)\s+install\b.*\b(?:torch|cuda|nvidia)\b",
            r"(?m)^\s*(?:sudo\s+)?apt(?:-get)?\s+install\b.*\b(?:nvidia|cuda|libcuda)\b",
            r"huggingface\.co",
            r"shutter\s+download\b",
            r"shutter\s+submit\b",
            r"/v1/jobs",
            r"wsl\.exe\s+--(?:terminate|shutdown)",
        ):
            self.assertIsNone(re.search(pattern, text, re.IGNORECASE), pattern)

        # The only apt install is the whitelisted prerequisites block (backslash-continued).
        lines = text.splitlines()
        install_blocks: List[str] = []
        idx = 0
        while idx < len(lines):
            block = lines[idx]
            while block.rstrip().endswith("\\") and idx + 1 < len(lines):
                idx += 1
                block += "\n" + lines[idx]
            if "apt-get install" in block:
                install_blocks.append(block)
            idx += 1
        self.assertEqual(len(install_blocks), 1, install_blocks)
        self.assertIn("python3-venv ffmpeg ca-certificates curl tar", install_blocks[0])
        self.assertNotIn("nvidia", install_blocks[0].lower())
        self.assertNotIn("cuda", install_blocks[0].lower())

        # The only network URL is the uv release download.
        urls = re.findall(r"https?://[^\s\"']+", text)
        self.assertEqual(urls, ["https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"])

        # No secrets / API tokens embedded and no third-party dependency installs beyond uv/ffmpeg.
        self.assertNotIn("HF_TOKEN", text)
        self.assertNotIn("huggingface", lower)
        self.assertNotIn("shutter apply", text)

    def test_static_powershell_safety_and_contract(self) -> None:
        raw = PS1.read_bytes()
        raw.decode("ascii")  # Windows PowerShell 5.1-safe ASCII only
        text = raw.decode("ascii")
        lower = text.lower()
        self.assertTrue(text.startswith("<#"))
        self.assertIn("#Requires -Version 5.1", text)
        self.assertLess(text.index("#Requires -Version 5.1"), text.index("param("))
        for token in (
            "[string]$Distro", "[string]$ShutterHome", "[string]$WeightsDir", "[string]$Port",
            "[string]$RuntimeRequirements", "[switch]$Check", "[switch]$SkipGpuCheck",
            "[switch]$SkipBootstrap", "[switch]$InstallPrereqs", "[switch]$NoBrowser", "[switch]$Help",
        ):
            self.assertIn(token, text)
        for func in (
            "function Show-Usage", "function Stop-WithUsage", "function Resolve-WslExe",
            "function Get-WslDistros", "function Select-WslDistro", "function Assert-Wsl2",
            "function Assert-WslLinuxDataPath", "function Resolve-RuntimeRequirementsPath",
            "function ConvertTo-WslPath", "function Find-HostNvidiaSmi", "function Test-HostGpu",
            "function Invoke-Bootstrap", "function Open-Dashboard", "function Schedule-DashboardOpen",
        ):
            self.assertIn(func, text)

        # Required WSL2 / distro / CUDA-host diagnostics and loopback serve wiring.
        self.assertIn("HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Lxss", text)
        self.assertIn("DefaultDistribution", text)
        self.assertIn("DistributionName", text)
        self.assertIn("--list', '--verbose'", text)
        self.assertIn("--list', '--quiet'", text)
        self.assertIn("uname', '-r'", text)
        self.assertIn("'WSL2'", text)
        self.assertIn("Program Files\\NVIDIA Corporation\\NVSMI", text)
        self.assertIn("nvidia-smi.exe", text)
        self.assertIn("--query-gpu=name,driver_version", text)
        self.assertIn("--format=csv,noheader", text)
        self.assertIn("wslpath", text)
        self.assertIn("'--exec', 'bash', $script:WslBootstrap", text)
        self.assertIn("'--source', $script:WslRepo", text)
        self.assertIn("'--port', [string]$Port", text)
        self.assertIn("--serve", text)
        self.assertIn("Start-Sleep -Seconds 3", text)
        self.assertIn("-EncodedCommand", text)
        self.assertIn("Start-Process -FilePath $Url", text)
        self.assertIn("127.0.0.1:$Port", text)
        self.assertIn("exit 64", text)
        self.assertIn("exit 2", text)
        self.assertIn("Stop-WithError", text)

        # Paths rejected for state, read-only inputs translated through wslpath.
        self.assertIn("-match '^/mnt(/|$)'", text)
        self.assertIn("must be an absolute WSL Linux path", text)
        self.assertIn("Windows path", text)
        self.assertIn("TryParse", text)
        self.assertIn("1 to 65535", text)

        # No destructive process commands or automatic installs/downloads/jobs.
        for pattern in (
            r"(?i)\b(?:Stop-Process|Remove-Item|taskkill|shutdown|Invoke-Expression|iex)\b",
            r"(?i)\b(?:winget|choco|scoop)\b",
            r"(?i)wsl\.exe[^\r\n]*(?:--terminate|--shutdown|--unregister)",
            r"(?i)\b(?:git\s+clean|rm\s+-rf)\b",
            r"(?i)huggingface|HF_TOKEN",
            r"(?i)shutter(?:\.exe)?\s+download\b",
            r"(?i)shutter(?:\.exe)?\s+submit\b",
            r"(?i)/v1/jobs",
            r"(?i)(?:pip|python)\s+install[^\r\n]*torch",
            r"(?i)apt-get[^\r\n]*nvidia",
        ):
            self.assertIsNone(re.search(pattern, text), pattern)

        # Every wsl.exe invocation goes through argument arrays; no string-built commands.
        self.assertNotIn("& $script:WslExe \"", text)
        self.assertNotIn("Invoke-Expression", text)
        self.assertIn("& $script:WslExe @", text)
        # Start-Process is used only for the browser URL or its delayed helper, never for wsl.exe.
        for match in re.finditer(r"Start-Process[^\r\n]*", text):
            line = match.group(0)
            self.assertNotIn("wsl", line.lower())

        # PowerShell 5.1 language guard: no PowerShell 7-only operators/parameters.
        for forbidden in ("??", "?.", "&&", "||", "-Parallel", "-AsHashtable"):
            # '&&'/'||' can only appear in strings if used as shell syntax; here none are needed.
            self.assertNotIn(forbidden, text, forbidden)
        # Raw delimiters should balance; formatting braces live in balanced pairs.
        self.assertEqual(text.count("{"), text.count("}"))
        self.assertEqual(text.count("("), text.count(")"))
        self.assertEqual(text.count("["), text.count("]"))

        # Optionally parse with pwsh if the host has it; local macOS test runners usually do not.
        pwsh = shutil.which("pwsh")
        if pwsh:
            parse_cmd = (
                "$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile("
                + repr(str(PS1)) + ",[ref]$null,[ref]$e); if($e.Count){$e|ForEach-Object{$_.Message}; exit 1}"
            )
            res = subprocess.run([pwsh, "-NoProfile", "-NonInteractive", "-Command", parse_cmd],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True, timeout=30, check=False)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_static_powershell_path_checks_and_modes(self) -> None:
        text = PS1.read_text(encoding="ascii")
        # Explicit rejection of Windows/UNC/relative state paths.
        self.assertIn("$Value.Contains('\\')", text)
        self.assertIn("-match '^[A-Za-z]:'", text)
        self.assertIn("$Value.StartsWith('//')", text)
        self.assertIn("-not $Value.StartsWith('/')", text)
        self.assertIn("$parts -contains '..'", text)
        self.assertIn("$parts -contains '.'", text)
        self.assertIn("$Value -eq '/'", text)
        # Probes: check -> status -> install only when needed -> status -> serve.
        main_marker = "# --------------------------------------------------------------------------- main"
        self.assertIn(main_marker, text)
        main = text[text.index(main_marker):]
        self.assertLess(main.index("-Mode 'status'"), main.index("-Mode 'install'"))
        self.assertLess(main.index("-Mode 'install'"), main.index("'--serve'"))
        self.assertIn("Health", text)  # documentation mentions, bootstrap does the actual HTTP probe
        self.assertNotIn("Invoke-WebRequest", text)
        self.assertNotIn("Invoke-RestMethod", text)

    def test_docs_windows_cover_deployment_and_blockers(self) -> None:
        self.assertTrue(DOC.is_file(), "docs/WINDOWS.md is missing")
        text = DOC.read_text(encoding="utf-8")
        required = [
            "Windows 11", "WSL2", "Ubuntu 24.04", "22.04", "NVIDIA",
            "scripts\\windows\\shuttrr.ps1", "bootstrap-wsl.sh", "-Check",
            "-ExecutionPolicy Bypass", "single quotes", "spaces",
            "~/.shutter", "/mnt", "Linux filesystem",
            "-InstallPrereqs", "python3-venv", "ffmpeg", "Python 3.11",
            "uv", "cuda-runtime", "SHUTTER_CUDA_RUNTIME_DIR",
            "--runtime-requirements", "torch==2.6.0+cu124", "longcat-avatar-cuda",
            "Weights: missing", "--weights", "manually",
            "never downloads model weights", "never installs",
            "exit code", "64", "127.0.0.1", "8484",
            "nvidia-smi", "/dev/dxg", "wsl.exe -l -v", "wslpath",
        ]
        missing = [item for item in required if item.lower() not in text.lower()]
        self.assertEqual(missing, [], "docs/WINDOWS.md missing: %r" % (missing,))
        # The doc must be honest that hardware verification remains a Windows-machine step.
        self.assertIn("real windows", text.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
