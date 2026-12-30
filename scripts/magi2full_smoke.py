#!/usr/bin/env python3
"""Phase 2 smoke / benchmark runner for full MAGI-2 (magi2-mxfp4) on the 64 GB Mac Studio.

Run with the Shuttrr venv once the model folder is complete (weights at the root of
``~/.shutter/models/MAGI-2-MLX-mxfp4``, companions under ``companions/``):

    ~/.shutter/venv/bin/python scripts/magi2full_smoke.py --plan          # cases + memory/time estimates (no weights)
    ~/.shutter/venv/bin/python scripts/magi2full_smoke.py --smoke         # minimal smoke: 640x352, 1 s, 1 step, resident 0
    ~/.shutter/venv/bin/python scripts/magi2full_smoke.py --bench         # realistic settings + tuning cases
    ~/.shutter/venv/bin/python scripts/magi2full_smoke.py --cases 5s_16step_r0_b8,5s_6step_lora

Each case runs through the same adapter request mapping and Shuttrr pipeline as a real job
(``Magi2FullAdapter.settings_for`` -> ``Magi2FullPipeline.generate``: Qwen3.5-27B text encoder,
TurboVAED/Wan2.2 + EAR-VAE decode, MP4 mux), in its own fresh child process so load time, peak MLX
memory, process peak RSS, swap and SSD streaming numbers are per case. Results are written as JSON
(one file per case plus ``summary.json``) under ``--out-dir`` (default ``~/magi2full-bench/<time>``).

Safety: refuses to start when a Dolly render (``bin/dolly.js render``) is running or the Shuttrr
engine (http://127.0.0.1:8484/v1/health) has a running request — one ML render at a time. Never
touches the model folder; writes only to ``--out-dir``.

When the adapter is installed in Shuttrr, the end-to-end job check is (wait in a loop until done):

    curl -s -X POST 'http://127.0.0.1:8484/v1/jobs?wait=600' -H 'Content-Type: application/json' \
      -d '{"model":"magi2-mxfp4","prompt":"A golden retriever running on a sunlit beach, ocean waves crashing",
           "width":640,"height":352,"duration_s":1.0,"steps":1,"seed":42,
           "params":{"resident_layers":0,"dense_bits":8,"decoder":"turbo"}}'
    curl -s 'http://127.0.0.1:8484/v1/jobs/<id>?wait=600'
    curl -s -o magi2full_smoke.mp4 'http://127.0.0.1:8484/v1/jobs/<id>/output'
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL_DIR = os.path.expanduser("~/.shutter/models/MAGI-2-MLX-mxfp4")
DEFAULT_PROMPT = ("A golden retriever running on a sunlit beach, ocean waves crashing, handheld camera, "
                  "natural light")
DEFAULT_OUT_BASE = os.path.expanduser("~/magi2full-bench")

BASE = {"width": 640, "height": 352, "fps": 12.5, "seconds": 5.0, "steps": 16, "seed": 42,
        "resident_layers": 0, "dense_bits": 8, "moe_token_chunk": 4096, "mhc_token_chunk": 4096,
        "decoder": "turbo", "allow_os_cache": False, "lora": None, "lora_strength": 1.0}

SMOKE_CASE = {**BASE, "name": "smoke_1s_1step", "seconds": 1.0, "steps": 1,
              "note": "minimal smoke: 360p, ~1 s, 1 step, resident 0, dense 8"}

V4_LORA = "magi2_dmd2_v4_4-6step_WIP_g0120.safetensors"
V3_LORA = "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"

BENCH_CASES = [
    # 1-step 5 s probes: per-step timing and memory per configuration without waiting for a full clip
    {**BASE, "name": "5s_1step_r0_b8", "seconds": 5.0, "steps": 1,
     "note": "5 s per-step timing baseline (resident 0, dense 8, chunks 4096)"},
    {**BASE, "name": "5s_1step_r0_b4", "seconds": 5.0, "steps": 1, "dense_bits": 4,
     "note": "5 s per-step with 4-bit dense linears (less RAM than dense 8)"},
    {**BASE, "name": "5s_1step_r1_b8", "seconds": 5.0, "steps": 1, "resident_layers": 1,
     "note": "5 s per-step with one pinned MoE layer (dense 8; rejected if unsafe)"},
    {**BASE, "name": "5s_1step_r1_b4", "seconds": 5.0, "steps": 1, "resident_layers": 1, "dense_bits": 4,
     "note": "5 s per-step with one pinned MoE layer and dense 4"},
    {**BASE, "name": "5s_1step_r0_b8_chunks8k", "seconds": 5.0, "steps": 1,
     "moe_token_chunk": 8192, "mhc_token_chunk": 8192,
     "note": "5 s per-step with larger token chunks (8192/8192)"},
    {**BASE, "name": "5s_1step_r0_b8_oscache", "seconds": 5.0, "steps": 1, "allow_os_cache": True,
     "note": "5 s per-step with OS page cache allowed instead of F_NOCACHE"},
    {**BASE, "name": "5s_1step_r0_b8_c1024_oscache", "seconds": 5.0, "steps": 1,
     "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "5 s 1-step dense 8 + OS page cache + chunks 1024/1024"},
    {**BASE, "name": "5s_1step_r0_b8_c8192_oscache", "seconds": 5.0, "steps": 1,
     "moe_token_chunk": 8192, "mhc_token_chunk": 8192, "allow_os_cache": True,
     "note": "5 s 1-step dense 8 + OS page cache + chunks 8192/8192"},
    {**BASE, "name": "2.5s_1step_r0_b8_wan", "seconds": 2.5, "steps": 1, "decoder": "wan",
     "note": "Wan2.2 VAE decoder instead of TurboVAED (decode time/memory)"},
    # full clip runs: LoRA 6-step distilled clips (and longer baselines where the budget allows)
    {**BASE, "name": "5s_6step_lora_v4", "seconds": 5.0, "steps": 6, "lora": V4_LORA,
     "note": "5 s clip, 6 steps with DMD2 v4 LoRA (g0120)"},
    {**BASE, "name": "5s_6step_lora_v3", "seconds": 5.0, "steps": 6, "lora": V3_LORA,
     "note": "5 s clip, 6 steps with DMD2 v3 LoRA (g0042)"},
    {**BASE, "name": "2.5s_6step_lora_v4", "seconds": 2.5, "steps": 6, "lora": V4_LORA,
     "note": "2.5 s clip, 6 steps with DMD2 v4 LoRA (fast quality check)"},
    {**BASE, "name": "5s_16step_r0_b8", "seconds": 5.0, "steps": 16,
     "note": "full default clip: 5 s, 16 steps, resident 0, dense 8 (long)"},
    {**BASE, "name": "5s_6step_lora", "seconds": 5.0, "steps": 6, "lora": "auto",
     "note": "6-step DMD2 LoRA, auto picks the first .safetensors"},
    # faster-config / memory experiments (phase 2 follow-up)
    {**BASE, "name": "5s_1step_r0_b8_c1024", "seconds": 5.0, "steps": 1,
     "moe_token_chunk": 1024, "mhc_token_chunk": 1024,
     "note": "5 s 1-step, chunks 1024/1024 (lower activation memory)"},
    {**BASE, "name": "2.5s_1step_r0_b8_c1024", "seconds": 2.5, "steps": 1,
     "moe_token_chunk": 1024, "mhc_token_chunk": 1024,
     "note": "2.5 s 1-step (8.3k tokens), chunks 1024/1024"},
    {**BASE, "name": "2.5s_1step_r0_b4_c1024", "seconds": 2.5, "steps": 1, "dense_bits": 4,
     "moe_token_chunk": 1024, "mhc_token_chunk": 1024,
     "note": "2.5 s 1-step dense 4, chunks 1024/1024 (dense-4 vs dense-8 at equal chunks)"},
    {**BASE, "name": "2.5s_1step_r0_b8_c1024_oscache", "seconds": 2.5, "steps": 1,
     "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "2.5 s 1-step, chunks 1024/1024, OS page cache allowed"},
    {**BASE, "name": "448x256_2.5s_1step_r0_b8_c1024", "width": 448, "height": 256, "seconds": 2.5,
     "steps": 1, "moe_token_chunk": 1024, "mhc_token_chunk": 1024,
     "note": "small custom 448x256 2.5 s 1-step (~4.4k tokens), chunks 1024/1024"},
    {**BASE, "name": "448x256_5s_1step_r0_b8_c1024", "width": 448, "height": 256, "seconds": 5.0,
     "steps": 1, "moe_token_chunk": 1024, "mhc_token_chunk": 1024,
     "note": "small custom 448x256 5 s 1-step (~8.1k tokens), chunks 1024/1024"},
    {**BASE, "name": "2.5s_1step_r0_b4_c1024_oscache", "seconds": 2.5, "steps": 1, "dense_bits": 4,
     "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "2.5 s 1-step dense 4 + OS page cache, chunks 1024/1024"},
    {**BASE, "name": "2.5s_4step_lora_v4", "seconds": 2.5, "steps": 4, "lora": V4_LORA,
     "note": "2.5 s clip, 4 steps with DMD2 v4 LoRA (4-step coherence check)"},
    {**BASE, "name": "2.5s_4step_lora_v3", "seconds": 2.5, "steps": 4, "lora": V3_LORA,
     "note": "2.5 s clip, 4 steps with DMD2 v3 LoRA (4-step coherence check)"},
    {**BASE, "name": "5s_1step_r0_b4_c1024_oscache", "seconds": 5.0, "steps": 1, "dense_bits": 4,
     "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "5 s 1-step dense 4 + OS page cache, chunks 1024/1024"},
    {**BASE, "name": "2.5s_4step_lora_v4_fast", "seconds": 2.5, "steps": 4, "lora": V4_LORA,
     "dense_bits": 4, "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "2.5 s, 4 steps, DMD2 v4 LoRA, dense 4 + OS page cache + chunks 1024 (fastest candidate)"},
    {**BASE, "name": "2.5s_4step_lora_v3_fast", "seconds": 2.5, "steps": 4, "lora": V3_LORA,
     "dense_bits": 4, "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "2.5 s, 4 steps, DMD2 v3 LoRA, dense 4 + OS page cache + chunks 1024"},
    {**BASE, "name": "2.5s_4step_lora_v4_b8_osc", "seconds": 2.5, "steps": 4, "lora": V4_LORA,
     "allow_os_cache": True,
     "note": "2.5 s, 4 steps, DMD2 v4 LoRA, dense 8 + OS page cache + chunks 4096"},
    # native 720p / 540p token-heavy probes
    {**BASE, "name": "720p_5s_1step_r0_b4_c1024_osc", "width": 1280, "height": 720, "seconds": 5.0,
     "steps": 1, "dense_bits": 4, "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "native 1280x720 5 s 1-step dense4 chunks 1024 oscache"},
    {**BASE, "name": "720p_5s_1step_r0_b4_c2048_osc", "width": 1280, "height": 720, "seconds": 5.0,
     "steps": 1, "dense_bits": 4, "moe_token_chunk": 2048, "mhc_token_chunk": 2048, "allow_os_cache": True,
     "note": "native 1280x720 5 s 1-step dense4 chunks 2048 oscache"},
    {**BASE, "name": "720p_5s_1step_r0_b4_c4096_osc", "width": 1280, "height": 720, "seconds": 5.0,
     "steps": 1, "dense_bits": 4, "moe_token_chunk": 4096, "mhc_token_chunk": 4096, "allow_os_cache": True,
     "note": "native 1280x720 5 s 1-step dense4 chunks 4096 oscache"},
    {**BASE, "name": "720p_5s_1step_r0_b8_c1024_osc", "width": 1280, "height": 720, "seconds": 5.0,
     "steps": 1, "dense_bits": 8, "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "native 1280x720 5 s 1-step dense8 chunks 1024 oscache"},
    {**BASE, "name": "540p_5s_1step_r0_b4_c1024_osc", "width": 896, "height": 512, "seconds": 5.0,
     "steps": 1, "dense_bits": 4, "moe_token_chunk": 1024, "mhc_token_chunk": 1024, "allow_os_cache": True,
     "note": "540p 896x512 5 s 1-step dense4 chunks 1024 oscache (iteration proxy)"},
    {**BASE, "name": "720p_5s_4step_lora_v3_fast", "width": 1280, "height": 720, "seconds": 5.0,
     "steps": 4, "lora": V3_LORA, "dense_bits": 4, "moe_token_chunk": 1024, "mhc_token_chunk": 1024,
     "allow_os_cache": True, "note": "native 1280x720 5 s 4 steps DMD2 v3 dense4 chunks1024 oscache"},
]


def all_cases() -> dict[str, dict]:
    return {c["name"]: c for c in [SMOKE_CASE, *BENCH_CASES]}


def _request(model_dir: str, case: dict, prompt: str, seed: int | None):
    from shutter.adapters.magi2full import Magi2FullAdapter
    from shutter.types import JobRequest
    params = {
        "resident_layers": int(case["resident_layers"]),
        "dense_bits": int(case["dense_bits"]),
        "moe_token_chunk": int(case["moe_token_chunk"]),
        "mhc_token_chunk": int(case["mhc_token_chunk"]),
        "decoder": str(case["decoder"]),
        "allow_os_cache": bool(case["allow_os_cache"]),
    }
    if case.get("lora"):
        params["lora"] = case["lora"]
        params["lora_strength"] = float(case.get("lora_strength", 1.0))
    req = JobRequest(
        model="magi2-mxfp4", prompt=prompt,
        width=int(case["width"]), height=int(case["height"]),
        duration_s=float(case["seconds"]), fps=float(case["fps"]),
        steps=int(case["steps"]), seed=int(case["seed"] if seed is None else seed),
        params=params,
    )
    adapter = Magi2FullAdapter("magi2-mxfp4", Path(model_dir), {})
    return adapter, req


def other_render_busy() -> str | None:
    """A Dolly render or a running Shuttrr request means wait (one ML render at a time)."""
    try:
        p = subprocess.run(["pgrep", "-fl", "bin/dolly.js render"], capture_output=True, text=True, timeout=5)
        if p.stdout.strip():
            return "Dolly render running: " + p.stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        pass
    try:
        with urllib.request.urlopen("http://127.0.0.1:8484/v1/health", timeout=2) as r:
            body = json.loads(r.read().decode("utf-8", "replace"))
        cur = body.get("current")
        if cur:
            return f"Shuttrr engine has a running request: {cur}"
    except Exception:  # noqa: BLE001 - engine not running is fine
        pass
    return None


def swap_used_bytes() -> int:
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
        # "total = 2048.00M  used = 123.45M  free = 1924.55M  (encrypted)"
        part = out.split("used = ", 1)[1].split()[0]
        mult = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}.get(part[-1].upper(), 1)
        return int(float(part[:-1]) * mult) if part[-1].isalpha() else int(float(part))
    except Exception:  # noqa: BLE001
        return 0


def process_maxrss_bytes() -> int:
    v = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return v if sys.platform == "darwin" else v * 1024


def system_sample() -> dict:
    """Whole-Mac memory sample from the Shuttrr probe (used, available, swap, pressure), or {}."""
    try:
        from shutter.core.memory import default_probe
        return default_probe().sample().to_dict()
    except Exception:  # noqa: BLE001
        return {}


def fmt_gb(b: int | float) -> str:
    return f"{float(b) / (1024 ** 3):.2f} GiB"


def print_plan(model_dir: str, cases: list[dict], prompt: str, seed: int | None = None) -> int:
    from shutter.families.magi2full import safe_budget_bytes
    from shutter.adapters.magi2full import machine_memory
    total = machine_memory()
    budget = safe_budget_bytes(total) if total else 0
    print(f"model folder: {model_dir}")
    print(f"machine memory: {fmt_gb(total) if total else 'unknown'}; safe request budget: "
          f"{fmt_gb(budget) if budget else 'unknown'}")
    for c in cases:
        try:
            adapter, req = _request(model_dir, c, prompt, seed)
            est = adapter.estimate(req)
            print(f"  {c['name']:32s} {c['width']}x{c['height']} {c['seconds']:g}s @{c['fps']:g}fps "
                  f"{c['steps']:2d} steps r{c['resident_layers']} dense{c['dense_bits']} "
                  f"chunks {c['moe_token_chunk']}/{c['mhc_token_chunk']} {c['decoder']}"
                  f"{' lora=' + str(c['lora']) if c.get('lora') else ''}")
            print(f"      estimate peak ~{fmt_gb(est.peak)} (would be allowed: "
                  f"{'yes' if not budget or est.peak <= budget else 'NO'}) | {est.note}")
        except ValueError as e:
            print(f"  {c['name']:32s} UNSAFE on this Mac: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"  {c['name']:32s} plan error: {type(e).__name__}: {e}")
    return 0


def run_one(spec_path: str, result_path: str, model_dir: str, out_dir: str) -> int:
    from shutter.families.magi2full import estimated_seconds
    from shutter.families.magi2full.pipeline import Magi2FullPipeline

    spec = json.loads(Path(spec_path).read_text())
    busy = other_render_busy()
    if busy:
        print(f"[skip {spec['name']}] {busy}", flush=True)
        return 3
    adapter, req = _request(model_dir, spec, spec.get("prompt", DEFAULT_PROMPT), spec.get("seed"))
    s = adapter.settings_for(req)
    est = adapter.estimate(req)
    out_mp4 = Path(out_dir) / f"{spec['name']}.mp4"
    print(f"[{spec['name']}] {s.width}x{s.height} {s.seconds:g}s @{s.fps:g} fps, {s.steps} steps, "
          f"resident {s.resident_layers}, dense {s.dense_bits}, chunks {s.moe_token_chunk}/{s.mhc_token_chunk}, "
          f"decoder {s.decoder}{', lora ' + Path(s.lora_path).name if s.lora_path else ''}", flush=True)
    print(f"[{spec['name']}] {est.note}; streaming floor estimate "
          f"{estimated_seconds(s.steps, s.resident_layers):.0f} s", flush=True)
    swap_before = swap_used_bytes()
    mem_before = system_sample()
    mem_peak = {"used": int(mem_before.get("used") or 0), "swap": int(mem_before.get("swap_used") or swap_before),
                "min_available": int(mem_before.get("available") or 0), "pressure": str(mem_before.get("pressure") or "")}
    stop_sampler = threading.Event()

    timeline: list[dict] = []
    started = time.monotonic()

    def sampler() -> None:
        last_log = -1e9
        while not stop_sampler.wait(0.5):
            d = system_sample()
            if not d:
                continue
            used = int(d.get("used") or 0)
            swp = int(d.get("swap_used") or 0)
            avail = int(d.get("available") or 0)
            press = str(d.get("pressure") or "normal")
            if used > mem_peak["used"]:
                mem_peak["used"] = used
                mem_peak["used_at_s"] = round(time.monotonic() - started, 1)
            if swp > mem_peak["swap"]:
                mem_peak["swap"] = swp
                mem_peak["swap_at_s"] = round(time.monotonic() - started, 1)
            if avail and (not mem_peak["min_available"] or avail < mem_peak["min_available"]):
                mem_peak["min_available"] = avail
            if press in ("warn", "critical") and mem_peak["pressure"] != "critical":
                mem_peak["pressure"] = press
                mem_peak["pressure_at_s"] = round(time.monotonic() - started, 1)
            now = time.monotonic() - started
            if now - last_log >= 2.0:
                last_log = now
                timeline.append({"t": round(now, 1), "used_gib": round(used / 1024**3, 1),
                                 "avail_gib": round(avail / 1024**3, 1),
                                 "swap_gib": round(swp / 1024**3, 2),
                                 "swap_total_gib": round(int(d.get("swap_total") or 0) / 1024**3, 1),
                                 "pressure": press})

    sampler_t = threading.Thread(target=sampler, name="magi2full-mem", daemon=True)
    sampler_t.start()
    t0 = time.perf_counter()
    progress: list[tuple[float, str]] = []
    logs: list[str] = []
    pipe = Magi2FullPipeline(model_dir, report=lambda p, stage: progress.append((round(p, 3), stage)),
                             check_cancelled=lambda: None, logs=logs)
    try:
        res = pipe.generate(s, out_mp4)
    finally:
        stop_sampler.set()
        sampler_t.join(timeout=2)
    mem_after = system_sample()
    wall_s = round(time.perf_counter() - t0, 2)
    result = {
        "name": spec["name"], "case": spec, "model_dir": model_dir,
        "prompt": spec.get("prompt", DEFAULT_PROMPT), "seed": s.seed,
        "output": res["output"], "mp4_bytes": out_mp4.stat().st_size if out_mp4.is_file() else 0,
        "width": res["width"], "height": res["height"], "frames": res["frames"], "fps": res["fps"],
        "seconds": res["seconds"], "steps": res["steps"], "tokens": res["tokens"], "grid": res["grid"],
        "resident_layers": s.resident_layers, "dense_bits": s.dense_bits, "decoder": s.decoder,
        "moe_token_chunk": s.moe_token_chunk, "mhc_token_chunk": s.mhc_token_chunk,
        "use_nocache_io": s.use_nocache_io,
        "lora": s.lora_path, "lora_strength": s.lora_strength if s.lora_path else None,
        "timings": res["timings"], "load_s": res["load_s"], "denoise_s": res["denoise_s"],
        "step_seconds": res["step_seconds"],
        "step_median_s": round(sorted(res["step_seconds"])[len(res["step_seconds"]) // 2], 2)
        if res["step_seconds"] else None,
        "stream": res["stream"], "mlx_peak_bytes": res["mlx_peak_bytes"],
        "mlx_peak_gib": round(res["mlx_peak_bytes"] / 1024**3, 2),
        "process_maxrss_bytes": process_maxrss_bytes(),
        "process_maxrss_gib": round(process_maxrss_bytes() / 1024**3, 2),
        "swap_before_bytes": swap_before, "swap_after_bytes": swap_used_bytes(),
        "swap_delta_bytes": swap_used_bytes() - swap_before,
        "system_mem_before": mem_before, "system_mem_after": mem_after,
        "system_peak_used_bytes": mem_peak["used"],
        "system_peak_used_gib": round(mem_peak["used"] / 1024**3, 2),
        "system_peak_swap_bytes": mem_peak["swap"],
        "system_peak_swap_gib": round(mem_peak["swap"] / 1024**3, 2),
        "system_min_available_bytes": mem_peak["min_available"],
        "system_min_available_gib": round(mem_peak["min_available"] / 1024**3, 2),
        "system_pressure_max": mem_peak["pressure"],
        "system_peak_used_at_s": mem_peak.get("used_at_s"),
        "system_peak_swap_at_s": mem_peak.get("swap_at_s"),
        "system_pressure_at_s": mem_peak.get("pressure_at_s"),
        "system_timeline": timeline,
        "estimate_peak_bytes": est.peak, "estimate_note": est.note,
        "wall_s": wall_s, "logs": logs, "stages": progress, "notes": s.notes,
    }
    rp = Path(result_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(result, indent=2))
    print(f"[{spec['name']}] done in {wall_s:.1f} s: load {res['load_s']:.1f} s, denoise "
          f"{res['denoise_s']:.1f} s, steps {res['step_seconds']}, mlx peak {result['mlx_peak_gib']:.2f} GiB, "
          f"sys peak {result['system_peak_used_gib']:.2f} GiB, avail min "
          f"{result['system_min_available_gib']:.1f} GiB, swap peak {result['system_peak_swap_gib']:.2f} GiB "
          f"(+{result['swap_delta_bytes'] / 1e6:.0f} MB), pressure {result['system_pressure_max']}, "
          f"ssd {res['stream'].get('disk_gb_per_sec', 0):.2f} GB/s wait {res['stream'].get('wait_s', 0):.1f} s",
          flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Full MAGI-2 (magi2-mxfp4) phase 2 smoke / benchmark runner")
    ap.add_argument("--model-dir", default=os.environ.get("MAGI2FULL_DIR", DEFAULT_MODEL_DIR))
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--seed", type=int, default=None, help="override the case seed")
    ap.add_argument("--out-dir", default=None, help="where mp4/JSON results go (default ~/magi2full-bench/<time>)")
    ap.add_argument("--smoke", action="store_true", help="run the minimal smoke case")
    ap.add_argument("--bench", action="store_true", help="run the benchmark suite")
    ap.add_argument("--cases", default="", help="comma-separated case names (see --list)")
    ap.add_argument("--list", action="store_true", help="list case names and exit")
    ap.add_argument("--plan", action="store_true", help="print cases and memory/time estimates without weights")
    ap.add_argument("--force", action="store_true", help="run even when the model folder is incomplete")
    ap.add_argument("--run-one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--result", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    cases_by_name = all_cases()
    if args.list:
        for c in cases_by_name.values():
            print(f"{c['name']:32s} {c.get('note', '')}")
        return 0
    if args.run_one:
        return run_one(args.run_one, args.result, args.model_dir, args.out_dir)

    if args.cases:
        names = [n.strip() for n in args.cases.split(",") if n.strip()]
        unknown = [n for n in names if n not in cases_by_name]
        if unknown:
            print(f"unknown case(s): {', '.join(unknown)} (use --list)", file=sys.stderr)
            return 2
        cases = [cases_by_name[n] for n in names]
    elif args.smoke and not args.bench:
        cases = [SMOKE_CASE]
    elif args.bench or args.smoke:
        cases = [SMOKE_CASE, *BENCH_CASES]
    else:
        cases = [SMOKE_CASE]

    if args.plan:
        return print_plan(args.model_dir, cases, args.prompt, args.seed)

    from shutter.families.magi2full import missing_parts
    missing = missing_parts(args.model_dir)
    if missing and not args.force:
        print(f"model folder is not complete yet: {args.model_dir}", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        print("re-run when the download and companions finish (or --plan to preview the cases).", file=sys.stderr)
        return 2
    busy = other_render_busy()
    if busy:
        print(f"refusing to start: {busy}", file=sys.stderr)
        return 3

    out_base = Path(args.out_dir).expanduser() if args.out_dir else (
        Path(DEFAULT_OUT_BASE).expanduser() / time.strftime("%Y%m%d-%H%M%S"))
    out_base.mkdir(parents=True, exist_ok=True)
    print(f"results: {out_base}")
    results: list[dict] = []
    for c in cases:
        busy = other_render_busy()
        if busy:
            print(f"[skip {c['name']}] {busy}", flush=True)
            continue
        spec = {**c, "prompt": args.prompt, "seed": args.seed if args.seed is not None else c["seed"]}
        spec_path = out_base / f"{c['name']}.spec.json"
        spec_path.write_text(json.dumps(spec, indent=2))
        result_path = out_base / f"{c['name']}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--run-one", str(spec_path),
               "--result", str(result_path), "--model-dir", args.model_dir, "--out-dir", str(out_base)]
        print(f"\n=== {c['name']} ===", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(f"[{c['name']}] did not finish (exit {rc})", flush=True)
            continue
        if result_path.is_file():
            results.append(json.loads(result_path.read_text()))
    summary = out_base / "summary.json"
    summary.write_text(json.dumps({"model_dir": args.model_dir, "completed": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   "cases": results}, indent=2))
    print(f"\nsummary ({len(results)}/{len(cases)} cases) -> {summary}")
    for r in results:
        print(f"  {r['name']:32s} wall {r['wall_s']:6.1f} s | load {r['load_s']:5.1f} s | "
              f"step median {str(r['step_median_s']):>6s} s | mlx {r['mlx_peak_gib']:6.2f} GiB | "
              f"sys peak {r.get('system_peak_used_gib', 0):6.2f} GiB | swap peak "
              f"{r.get('system_peak_swap_gib', 0):5.2f} GiB (+{r['swap_delta_bytes'] / 1e6:.0f} MB) | "
              f"avail min {r.get('system_min_available_gib', 0):5.1f} GiB | "
              f"wait {r['stream'].get('wait_s', 0):5.1f} s")
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
