#!/usr/bin/env python3
"""Convert the Ideogram 4.6 bf16 checkpoint into MLX builds.

    python scripts/convert_ideogram4mlx.py all
    python scripts/convert_ideogram4mlx.py build --precision 8bit
    python scripts/convert_ideogram4mlx.py verify --build ~/.shutter/models/Ideogram-4.6-MLX-8bit
    python scripts/convert_ideogram4mlx.py sizes --build ~/.shutter/models/Ideogram-4.6-MLX-8bit

The build itself loads arrays, so run it under the shared GPU lock:

    /private/var/folders/rz/pm0ccc7577q1cpmws2xxydkc0000gn/T/opencode/ideogram4mlx/gpu.sh \\
        .venv/bin/python scripts/convert_ideogram4mlx.py build --precision 8bit

Builds are written to ``~/.shutter/models/Ideogram-4.6-MLX-{8bit,4bit,bf16}`` by default.
``verify`` and ``sizes`` read safetensors headers only and need no lock.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shutter.families.ideogram4mlx import convert as C  # noqa: E402
from shutter.families.ideogram4mlx import weights as W  # noqa: E402


def _sizes(path: Path) -> dict:
    build = W.Build(path)
    comps = build.sizes()
    return {
        "build": str(path),
        "precision": build.manifest.get("precision"),
        "bits": build.bits,
        "group_size": build.group_size,
        "block_pattern": build.block_pattern,
        "n_blocks": build.n_blocks,
        "components": comps,
        "logical_bytes": build.logical_bytes(),
        "unique_bytes": build.disk_bytes(),
        "block_bytes": build.block_bytes(),
        "parts": build.parts(),
        "roundtrip": (build.manifest.get("roundtrip") or {}).get("worst10", [])[:10],
        "checks": (build.manifest.get("checks") or {}).get("table", []),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build one precision")
    b.add_argument("--precision", choices=["8bit", "4bit", "bf16"], required=True)
    b.add_argument("--src", type=Path, default=C.DEFAULT_SRC)
    b.add_argument("--out", type=Path, help="build folder (default: ~/.shutter/models/<build name>)")
    b.add_argument("--force", action="store_true", help="rebuild the transformer shards")

    allp = sub.add_parser("all", help="build 8-bit, 4-bit and bf16, then verify each")
    allp.add_argument("--src", type=Path, default=C.DEFAULT_SRC)
    allp.add_argument("--root", type=Path, default=C.DEFAULT_ROOT)
    allp.add_argument("--force", action="store_true")

    v = sub.add_parser("verify", help="print the tensor-name/asymmetry table for a build")
    v.add_argument("--src", type=Path, default=C.DEFAULT_SRC)
    v.add_argument("--build", type=Path, required=True)

    s = sub.add_parser("sizes", help="print measured sizes, per-block bytes and manifest checks")
    s.add_argument("--build", type=Path, required=True)

    a = ap.parse_args(argv)
    if a.cmd == "build":
        bits = {"8bit": 8, "4bit": 4, "bf16": None}[a.precision]
        path = a.out or (C.DEFAULT_ROOT / C.BUILDS[bits])
        info = C.build(a.src, path, bits, force=a.force)
        C.verify_build(a.src, path)
        print(json.dumps(_sizes(path), indent=1))
        return 0
    if a.cmd == "all":
        result = C.build_all(a.src, a.root, a.force)
        print(json.dumps(result, indent=1))
        return 0
    if a.cmd == "verify":
        out = C.verify_build(a.src, a.build)
        print(json.dumps(out["table"], indent=1))
        return 0 if out["ok"] else 1
    print(json.dumps(_sizes(a.build), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
