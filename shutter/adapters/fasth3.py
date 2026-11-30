"""FastH3 (FastVideo's 8-step distilled MiniMax H3): text, or a first / last frame, to video with sound.

Configure a model with the folder `python -m shutter.families.fasth3.convert` built:

    "models": {"fasth3": {"adapter": "fasth3", "dir": "~/.shutter/models/FastH3-8-Step-V2-MLX-8bit"}}

Request (the Imagination Studio contract, shutter-ref/sync/imagination-studio/CONNECT.md §4):

  prompt        MiniMax H3's own grammar (`(S1) says: <d>...</d>` lines are spoken)
  width/height  the generation size, multiples of 32 (default 864x480); with x2 the clip comes out twice as large
  frames        17n+5 (22, 39, ... 124 = 5.2 s, ... 365); default 124
  seed
  steps         forwards (default 8, the trained count; 4 or 20 respread the rungs)
  inputs        "image" = first frame, "last_image" = last frame
  params        x2 (2x detail decoder), output_width / output_height (with x2), crop "WxH" (centre crop after the
                decode), mode / efficiency / rung (memory steps), dense (no routed attention, test switch)

Memory steps: resident / split keep the 8-bit transformer (~36 GB) warm, staged frees it before the decode;
stream_wide / stream_tight read the original bf16 50-block stack from the SSD with 4 / 2 blocks (1.37 GB each) in
memory when the build has `transformer-bf16/` (faster per step than 8-bit and the released precision), else the
8-bit stack with 8 / 2 blocks. The two precisions give near-identical clips, not bit-identical ones.
The prompt encoder always runs one layer at a time.

Output: an H.264 .mp4 with AAC stereo sound (32 kHz model audio) and the uncompressed .wav beside it (`audio`).

Licence: MiniMax H3 Community License Agreement (FastH3 is a FastVideo derivative). Show "MiniMax H3" on the UI.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import RunContext
from shutter.adapters.h3image import H3ImageAdapter
from shutter.adapters.zimage import SMALL_MAC_BYTES, _step_used, _truthy
from shutter.core import modes as M
from shutter.core import parts as P
from shutter.types import GB, Job, JobRequest, MemoryEstimate

DEFAULT_PARTS = {"te_layer": 372_000_000, "te_layers": 50, "dit": 37_500_000_000, "dit_block": 735_000_000,
                 "dit_blocks": 50, "dit_shell": 780_000_000, "stream_block": 1_370_000_000,
                 "stream_shell": 1_400_000_000, "vae": int(4.2 * GB), "x2": 4_900_000_000}
ALLOWED_STEPS = range(1, 41)


def stage_needs(width: int, height: int, frames: int, keyframes: int = 0, x2: bool = False) -> P.StageNeeds:
    """Working memory per stage (bytes): from the packed sequence length (measured constants, see REPORT.md)."""
    from shutter.families.fasth3.pipeline import sequence_rows
    rows = sequence_rows(width, height, frames, 300, keyframes)
    denoise = int(1.2 * GB + rows * 240_000)
    encode = int(1.0 * GB + (3.2 * GB if keyframes else 0))
    up = 2 if x2 else 1
    pixels = frames * height * width * up * up * 3
    decode = int(3.5 * GB + pixels * 4 * 2.5 + (0.9 * GB if x2 else 0))   # measured: 15.6-16.2 GB at 864x480x124 (stream_wide)
    return P.StageNeeds(encode=encode, denoise=denoise, decode=decode, carried=int(rows * 5376 * 2 * 3))


PROTECTED_NAMES = ("omlx-server", "omlx", "tensorfold-native", "Splash")


def _protected_running() -> bool:
    """Whether a protected service (oMLX, a TensorFold server, Splash) has a process: Adaptive then keeps more free."""
    import subprocess
    try:
        out = subprocess.run(["ps", "-axo", "comm="], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return False
    names = [l.strip().rsplit("/", 1)[-1] for l in out.splitlines()]
    return any(n.startswith(p) for n in names for p in PROTECTED_NAMES)


class _Lease:
    """`<shutter home>/leases/<family>.json` while a request of this family runs, from the start of `run` (loading)
    through the decode: {pid, job_id, rung, started_at, heartbeat_at}, rewritten atomically every 5 s by a thread.
    Deleted when the request ends (also on error or cancel, and at interpreter exit); after a crash the heartbeat stops,
    and readers count a lease whose heartbeat is older than 15 s as inactive. Other tools read it (the guard that
    keeps Inkling from loading while FastH3 runs); Shuttrr itself never blocks or unloads anything because of it."""

    HEARTBEAT_S = 5.0
    STALE_S = 15.0

    def __init__(self, family: str, job_id: str, rung: str = ""):
        import atexit
        import os
        import threading
        home = Path(os.environ.get("SHUTTER_HOME") or "~/.shutter").expanduser()
        self.path: Optional[Path] = home / "leases" / f"{family}.json"
        self.data = {"family": family, "pid": os.getpid(), "job_id": job_id, "rung": rung,
                     "started_at": time.time(), "heartbeat_at": time.time()}
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._write()
        self._t = threading.Thread(target=self._beat, name="shutter-lease", daemon=True)
        self._t.start()
        atexit.register(self.release)

    def _write(self) -> None:
        import json
        import os
        with self._lock:
            if self.path is None:
                return
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.data["heartbeat_at"] = time.time()
                tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(self.data))
                os.replace(tmp, self.path)
            except OSError:
                pass

    def set(self, **kw) -> None:
        self.data.update(kw)
        self._write()

    def _beat(self) -> None:
        while not self._stop.wait(self.HEARTBEAT_S):
            self._write()

    def release(self) -> None:
        self._stop.set()
        with self._lock:
            if self.path is not None:
                try:
                    self.path.unlink()
                except OSError:
                    pass
                self.path = None

    @classmethod
    def active(cls, family: str = "fasth3", home: Optional[str] = None) -> Optional[dict]:
        """The live lease, or None (no file, unreadable, or heartbeat older than STALE_S)."""
        import json
        import os
        p = Path(home or os.environ.get("SHUTTER_HOME") or "~/.shutter").expanduser() / "leases" / f"{family}.json"
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        return d if time.time() - float(d.get("heartbeat_at", 0)) <= cls.STALE_S else None


def _sbd_reachable(sbgrant, timeout: float = 0.3) -> bool:
    """Whether a Switchboard daemon answers a TCP connect within `timeout` (its address from sbgrant's own lookup)."""
    import socket
    from urllib.parse import urlparse
    try:
        u = urlparse(sbgrant._host())
        with socket.create_connection((u.hostname or "127.0.0.1", u.port or 80), timeout=timeout):
            return True
    except (OSError, ValueError):
        return False


def _hold_grant(want_bytes: int, min_bytes: int):
    """A Switchboard grant for an adaptive run, or None. Never waits and never blocks the request: without sbd the
    client grants everything at once (fails open); a refusal or a busy broker just means no pins beyond the base."""
    try:
        from shutter.core import sbgrant
    except Exception:
        return None
    if not _sbd_reachable(sbgrant):      # no Switchboard here (most Macs): fail open at once, never wait on a socket
        return sbgrant.Grant(None, offline=True, need_gb=round(want_bytes / GB, 1))
    try:
        g = sbgrant.hold("fasth3", app="shuttrr", need_gb=round(want_bytes / GB, 1), min_gb=round(min_bytes / GB, 1),
                         wait_s=0, note="adaptive")
    except Exception:
        return _NoGrowth(min_bytes)
    if not g.offline:
        g.__enter__()                     # heartbeat thread
    return g


class _NoGrowth:
    """Stands in for a grant the broker would not give now: Adaptive keeps to its base (no pins)."""

    def __init__(self, base_bytes: int):
        self.base = base_bytes / GB

    def resize(self, want_gb: float) -> float:
        return self.base

    def release(self) -> None:
        pass


class FastH3Adapter(H3ImageAdapter):
    family = "fasth3"
    kind = "video"
    extension = "mp4"

    def problems(self) -> list[str]:
        out = []
        for sub in ("transformer", "text_encoder", "tokenizer", "video_vae", "audio_vae"):
            if not (self.model_dir / sub).is_dir():
                out.append(f"no {sub}/ folder")
        for f in ("fasth3.json", "fastvideo_inference.json", "transformer/model.safetensors.index.json"):
            if not (self.model_dir / f).exists():
                out.append(f"no {f}")
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a FastH3 build: " + ", ".join(p) + ".") if p else (True, "")

    def parts(self) -> dict[str, int]:
        if self._parts is None:
            try:
                from shutter.families.fasth3.pipeline import FastH3Pipeline
                self._parts = FastH3Pipeline(self.model_dir, self.model_id).part_sizes()
            except Exception:
                self._parts = dict(DEFAULT_PARTS)
        return self._parts

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="FastH3 (MiniMax H3)", variant="fasth3-8-step-v2", task="t2av", references=0,
                 licence="MiniMax H3 Community License Agreement", kind="video")
        return d

    # ---- request -> settings
    def settings_for(self, request: JobRequest):
        from shutter.families.fasth3.pipeline import MAX_FRAMES, Settings, align
        p = request.params or {}
        ins = request.inputs or {}
        # default (no size asked): generate at 640x352 and let the 2x detail decoder draw 1280x704 when the build has
        # it (measured: 3.4x faster per step than 864x480 with a larger, sharp output); option `default_size` /
        # `default_x2` change it
        sized = bool(request.width or p.get("width") or request.height or p.get("height")
                     or p.get("output_width") or p.get("output_height"))
        has_x2 = (self.model_dir / "x2").is_dir() and any((self.model_dir / "x2").glob("*.safetensors"))
        lowres = not sized and "x2" not in p and has_x2 and _truthy(self._opt("default_x2", True))
        dw, dh = (self._opt("default_size", None) or ((352, 640) if lowres else (480, 864)))[::-1]
        w = int(request.width or p.get("width") or dw)
        h = int(request.height or p.get("height") or dh)
        frames = int(request.frames or p.get("frames") or self._opt("default_frames", 124))
        if frames % 17 != 5 or frames < 22:
            raise ValueError(f"frames must be 17n+5 (22, 39, 56, 73, 90, 107, 124, 141, ...), got {frames}")
        if frames > MAX_FRAMES:
            raise ValueError(f"FastH3 clips are at most {MAX_FRAMES - (MAX_FRAMES - 5) % 17} frames (15 s)")
        steps = int(request.steps or p.get("steps") or 8)
        if steps not in ALLOWED_STEPS:
            raise ValueError("steps must be between 1 and 40")
        first = ins.get("image") or ins.get("first_frame") or p.get("first_frame")
        last = ins.get("last_image") or ins.get("last_frame") or p.get("last_frame")
        for x in (first, last):
            if x and not Path(x).expanduser().is_file():
                raise ValueError(f"picture not found: {x}")
        if any(k.startswith("ref_") for k in ins):
            raise ValueError("FastH3 does not take reference pictures, videos or sounds (that is MiniMax H3 Ref2VA)")
        crop = None
        if p.get("crop"):
            try:
                cw, ch = (int(v) for v in str(p["crop"]).lower().split("x"))
                crop = (cw, ch)
            except ValueError:
                raise ValueError(f"crop must look like 2560x1440, got {p['crop']!r}")
        x2 = _truthy(p.get("x2", lowres))
        if x2 and p.get("output_width") and p.get("output_height") and not (request.width or p.get("width")):
            w, h = int(p["output_width"]) // 2, int(p["output_height"]) // 2
        loras = []
        for item in p.get("loras") or []:
            if isinstance(item, dict):
                rp = item.get("runner_path")
                path = rp if rp and Path(rp).expanduser().exists() else item.get("path")
                loras.append((str(Path(path).expanduser()), float(item.get("strength", 1.0))))
            elif isinstance(item, (list, tuple)):
                loras.append((str(Path(item[0]).expanduser()), float(item[1] if len(item) > 1 else 1.0)))
            elif item:
                loras.append((str(Path(str(item)).expanduser()), 1.0))
        s = Settings(prompt=request.prompt or "", width=w, height=h, frames=frames, seed=int(request.seed),
                     steps=steps, first_frame=str(Path(first).expanduser()) if first else None,
                     last_frame=str(Path(last).expanduser()) if last else None, x2=x2, crop=crop, loras=loras,
                     dense=_truthy(p.get("dense", False)), vsa_impl=str(p.get("vsa_impl") or self._opt("vsa_impl", None) or "flash"))
        gs = request.guidance if request.guidance is not None else p.get("guidance")
        if gs and float(gs) > 1.0:
            s.notes.append("FastH3 runs without guidance: guidance setting not used")
        if (request.negative_prompt or "").strip():
            s.notes.append("negative prompt not used: FastH3 runs without guidance")
        return align(s)

    # ---- memory
    def part_sizes(self) -> list[P.PartSize]:
        ps = self.parts()
        block = ps["dit_block"]
        return [P.PartSize("dit", "denoiser", ps["dit_shell"] + ps["dit_blocks"] * block,
                           n_blocks=ps["dit_blocks"], block=block),
                P.PartSize("text_encoder", "text_encoder", ps["te_layers"] * ps["te_layer"],
                           n_blocks=ps["te_layers"], block=ps["te_layer"], embed=0),
                P.PartSize("vae", "decoder", ps["vae"])]

    def rung_estimates(self, request: JobRequest, s=None) -> dict[str, MemoryEstimate]:
        s = s or self.settings_for(request)
        needs = stage_needs(s.width, s.height, s.frames, len(s.keyframes), s.x2)
        ps = self.part_sizes()
        if s.x2:
            ps[2] = P.PartSize("vae", "decoder", self.parts()["vae"] + int(self.parts().get("x2") or 0))
        data = M.load_measured(self._opt("measured_path", None))
        size = f"{s.height}x{s.width}x{s.frames}"
        out = {}
        from shutter.families.fasth3.pipeline import BF16_WINDOWS
        parts = self.parts()
        bf16 = bool(parts.get("stream_block")) and parts.get("stream_block") != parts.get("dit_block")
        for rid in M.RUNG_IDS:
            window = None
            use = ps
            if rid in BF16_WINDOWS and bf16:      # streaming reads the bf16 stack (see pipeline.stream_c)
                window = BF16_WINDOWS[rid]
                blk = parts["stream_block"]
                use = [P.PartSize("dit", "denoiser", parts["stream_shell"] + parts["dit_blocks"] * blk,
                                  n_blocks=parts["dit_blocks"], block=blk)] + ps[1:]
            e = P.estimate(use, needs, rid, window)
            peak = int(e["peak"])
            note = f"fasth3 {rid}: worst stage {e['worst']} ~{peak / GB:.1f} GB"
            m = M.measured_for(self.model_id, size, rid, data) or self._checked(size, rid)
            if m:
                peak = int(m["peak_bytes"])
                note = f"fasth3 {rid}: measured {peak / GB:.1f} GB at {size}"
            out[rid] = MemoryEstimate(peak=peak, steady=int(e["steady"]), disk_scratch=int(0.5 * GB), note=note)
        prev = None
        for rid in M.RUNG_IDS:
            if prev is not None and out[rid].peak > out[prev].peak:
                out[rid].peak = out[prev].peak
                out[rid].note += f" (capped at {prev})"
            prev = rid
        # adaptive starts like stream_tight and only grows into memory that is free while it runs
        t = out["stream_tight"]
        out["adaptive"] = MemoryEstimate(peak=t.peak, steady=t.steady, disk_scratch=t.disk_scratch,
                                         note=f"fasth3 adaptive: starts at ~{t.peak / GB:.1f} GB (stream_tight) and "
                                              "pins blocks while memory is free")
        return out

    def adaptive_default(self) -> bool:
        """Fast mode runs as Adaptive on this model (option `adaptive_default`, on when the build has the bf16
        stack: bf16 streaming is faster per step than the 8-bit resident stack, see REPORT.md)."""
        v = self._opt("adaptive_default", None)
        if v is not None:
            return _truthy(v)
        parts = self.parts()
        return bool(parts.get("stream_block")) and parts.get("stream_block") != parts.get("dit_block")

    def choose_rung(self, request: JobRequest, ctx: Optional[RunContext] = None, s=None) -> dict[str, Any]:
        pick = super().choose_rung(request, ctx, s)
        choice = pick["choice"]
        want = choice.mode == "adaptive" or (choice.mode == "fast" and not choice.explicit_rung
                                             and self.adaptive_default())
        if choice.explicit_rung and choice.rung == "adaptive":
            want = True
        if want:
            est = pick["estimates"]["adaptive"]
            budget = pick["budget"]
            pick.update(rung="adaptive", stepped_down_from=None,
                        fits=budget is None or est.peak <= budget)
        return pick

    def _own_pool_bytes(self, ctx: RunContext) -> int:
        prefix = f"fasth3/{self.model_id}/"
        try:
            return int(sum(e["size_bytes"] for e in ctx.models.stats()["entries"] if str(e["key"]).startswith(prefix)))
        except Exception:
            return 0

    def pool_keys(self, request: JobRequest) -> list[str]:
        return [f"fasth3/{self.model_id}/dit"]

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.families.fasth3.pipeline import FastH3Pipeline
        from shutter.families.zimage.pipeline import Meter
        req = job.request
        t0 = time.time()
        lease = _Lease("fasth3", job.id)
        try:
            return self._run(job, ctx, req, t0, lease)
        finally:
            lease.release()

    def _run(self, job: Job, ctx: RunContext, req, t0: float, lease: "_Lease") -> dict[str, Any]:
        import mlx.core as mx

        from shutter.families.fasth3.pipeline import FastH3Pipeline
        from shutter.families.zimage.pipeline import Meter
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.mp4"
        if out_path.suffix.lower() != ".mp4":
            out_path = out_path.with_suffix(".mp4")
        lim = self._opt("cache_limit_gb", 2.0)
        if lim is not None and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(float(lim) * GB))
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        if pick["stepped_down_from"]:
            s.notes.append(f"stepped down from {pick['stepped_down_from']} to {rid} to fit memory")
        _step_used(ctx, rid)
        meter = Meter()
        keep = _truthy(self._opt("keep_warm", True))
        pipe = FastH3Pipeline(self.model_dir, self.model_id, pool=ctx.models if keep else None, report=ctx.report,
                              check_cancelled=ctx.check_cancelled, meter=meter)
        p = req.params or {}
        prec = str(p.get("stream_precision") or self._opt("stream_precision", None) or "auto")
        if _truthy(p.get("w8a8", False)):
            prec = "w8a8"             # experimental: int8 weights x int8 rows on the tensor units (transformer-w8/)
        if prec == "auto":            # 4-bit streaming on Macs under 32 GB when the build has it (pipeline.has_q4)
            total = int(self.total_bytes(req, ctx) or 0)
            prec = "4-bit" if pipe.has_q4 and 0 < total < 32 * GB else ""
        if prec:
            pipe.use_stream_precision(prec)
        if _truthy(self._opt("text_cache", True)) and not _truthy(p.get("no_text_cache", False)):
            import os
            pipe.text_cache_dir = Path(os.environ.get("SHUTTER_HOME") or "~/.shutter").expanduser() / "cache" / "fasth3-text"
        if rid == "adaptive":
            from shutter.core import adaptive as A
            from shutter.core.memory import ProcessRssService
            opts = dict(self._opt("adaptive", None) or {})
            opts.update(p.get("adaptive") or {})
            pipe.adaptive_config = A.AdaptiveConfig.from_options(opts)
            pipe.adaptive_log = str(work / "adaptive.jsonl")
            if p.get("adaptive_pin") is not None:
                pipe.adaptive_fixed = int(p["adaptive_pin"])
            needs = stage_needs(s.width, s.height, s.frames, len(s.keyframes), s.x2)
            pipe.adaptive_pending = int(needs.denoise)
            pipe.adaptive_protected = _protected_running
            base = int(pick["estimates"]["adaptive"].peak)
            unit = int(self.parts().get("stream_block") or self.parts()["dit_block"])
            total = int(self.total_bytes(req, ctx) or 0)
            want = base + int(self.parts()["dit_blocks"]) * unit
            if total:
                want = min(want, int(total * 0.85))
            pipe.adaptive_base = base
            grant = _hold_grant(want, base)
            pipe.adaptive_grant = grant
            lease.set(need_gb=round(want / GB, 1), min_gb=round(base / GB, 1))
        sw = p.get("stream_window") or self._opt("stream_window", None)
        if sw:
            pipe.stream_window = max(1, min(16, int(sw)))
        if s.loras:
            from shutter.families.fasth3 import lora as FL
            pipe.lora_hook = FL.hook(s.loras, pipe.cfg)
            s.notes.extend(pipe.lora_hook.notes)
        lease.set(rung=rid)
        if rid != "adaptive":
            est = int(pick["estimates"][rid].peak)
            lease.set(need_gb=round(est / GB, 1), min_gb=round(int(pick["estimates"]["stream_tight"].peak) / GB, 1))
        try:
            res = pipe.generate(s, rid, out_path)
        finally:
            if pipe.adaptive_grant is not None:
                pipe.adaptive_grant.release()
        summ = meter.summary()
        ctx.report(1.0, "done")
        steps = res.get("step_s") or []
        result = {"output": res["output"], "outputs": [res["output"]], "audio": res["audio"], "kind": "video",
                  "width": res["width"], "height": res["height"], "frames": res["frames"], "fps": 24,
                  "steps": res["forwards"], "guidance": 0.0, "seed": s.seed,
                  "seconds": round(time.time() - t0, 1), "peak_memory_bytes": summ["peak_bytes"],
                  "peak_bytes": summ["peak_bytes"], "mode": pick["choice"].mode,
                  "efficiency": pick["choice"].efficiency, "rung": rid, "identical": True, "precision": pipe.stream_precision if rid.startswith("stream") or rid == "adaptive" else "8-bit",
                  "estimate_peak_bytes": pick["estimates"][rid].peak, "budget_bytes": pick["budget"],
                  "stages": meter.records, **summ, "size_key": f"{s.height}x{s.width}x{s.frames}",
                  "variant": "fasth3-8-step-v2", "notes": s.notes, "x2": s.x2,
                  "keyframes": s.keyframes, "rows": res["rows"], "sparsity": res["sparsity"],
                  "encode_s": res.get("encode_s"), "load_s": res.get("load_s"), "decode_s": res.get("decode_s"),
                  "step_s": steps, "per_step_s": round(sorted(steps)[len(steps) // 2], 2) if steps else None}
        if pipe.stream_stats:
            result["stream"] = pipe.stream_stats
        if rid == "adaptive":
            result["adaptive"] = pipe.adaptive_summary
            result["step_pinned"] = res.get("step_pinned")
            result["adaptive_log"] = pipe.adaptive_log
        if pick["stepped_down_from"]:
            result["stepped_down_from"] = pick["stepped_down_from"]
        return result

    def warm(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        from shutter.families.fasth3.pipeline import RUNGS, FastH3Pipeline
        req = job.request
        s = self.settings_for(req)
        ctx.report(0.0, "preparing")
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        _step_used(ctx, rid)
        ctx.report(0.1, "loading model")
        pipe = FastH3Pipeline(self.model_dir, self.model_id, pool=ctx.models, check_cancelled=ctx.check_cancelled)
        if RUNGS[rid]["window"] or rid == "staged":
            pipe.load_shell()
            ctx.report(1.0, "loaded")
            return {"rung": rid, "residency": "streamed",
                    "note": "The small always-loaded part of FastH3 is in memory; its 50 blocks stream from the SSD "
                            "during a request."}
        pipe.dit("resident")
        ctx.report(1.0, "loaded")
        return {"rung": rid, "residency": "resident", "note": "FastH3 is in memory."}
