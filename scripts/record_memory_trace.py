#!/usr/bin/env python3
"""Record a memory trace (JSONL of shutter.core.adaptive.Reading) for the adaptive simulator.

    python scripts/record_memory_trace.py out.jsonl --hz 2 --seconds 1800

Read-only: host_statistics64 + sysctl, ~4 microseconds a reading. Replay with
`python -m shutter.core.adaptive_sim out.jsonl`.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shutter.core.adaptive import default_fast_probe  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--hz", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=600.0)
    a = ap.parse_args()
    p = default_fast_probe()
    end = time.time() + a.seconds
    with open(a.out, "a") as f:
        while time.time() < end:
            f.write(json.dumps(p.sample().to_dict()) + "\n")
            f.flush()
            time.sleep(1.0 / a.hz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
