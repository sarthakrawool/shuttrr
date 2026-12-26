"""LongCat-Video-Avatar 1.6 CUDA adapter + isolated runner tests.

Everything here is static/mocked: tiny fake checkpoint/base/upstream trees, a fake runner script that
speaks the JSON-lines protocol, and pure runner config tests. No weights are loaded and no real CUDA
generation runs (there is no CUDA GPU on this machine).
"""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
import textwrap
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from shutter.adapters import longcat_cuda as L
from shutter.adapters import longcat_cuda_runner as R
from shutter.adapters.base import RunContext
from shutter.core.registry import Registry
from shutter.types import GB, Cancelled, Job, JobRequest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "shutter" / "adapters" / "longcat_cuda_runner.py"


# ----------------------------------------------------------------------------- fixtures / helpers


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _weight_index(directory: Path, index_name: str, shard_name: str) -> None:
    _write(directory / shard_name, "fake-weights")
    _write(directory / index_name, json.dumps({"weight_map": {"layer.weight": shard_name}}))


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "models"
    ckpt = root / "LongCat-Video-Avatar-1.6"
    base = root / "LongCat-Video"
    upstream = tmp_path / "upstream-longcat"

    # Avatar 1.6 checkpoint
    _write(ckpt / "config.json", "{}")
    _write(ckpt / "scheduler" / "scheduler_config.json", "{}")
    bm = ckpt / "base_model"
    _write(bm / "config.json", "{}")
    _weight_index(bm, "diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model-00001.safetensors")
    bm8 = ckpt / "base_model_int8"
    _write(bm8 / "config.json", "{}")
    _weight_index(bm8, "quantized_model.safetensors.index.json", "quantized_model-00001.safetensors")
    _write(ckpt / "loraA" / "lora.safetensors", "lora-a")
    _write(ckpt / "loraB" / "lora.safetensors", "lora-b")
    wh = ckpt / "whisper-large-v3"
    _write(wh / "config.json", "{}")
    _weight_index(wh, "model.safetensors.index.json", "model-00001.safetensors")
    _write(ckpt / "vocal_separator" / "Kim_Vocal_2.onnx", "onnx")

    # Base LongCat-Video (tokenizer, text encoder, VAE)
    _write(base / "tokenizer" / "spiece.model", "tok")
    te = base / "text_encoder"
    _write(te / "config.json", "{}")
    _weight_index(te, "model.safetensors.index.json", "model-00001.safetensors")
    vae = base / "vae"
    _write(vae / "config.json", "{}")
    _weight_index(vae, "diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model-00001.safetensors")

    # Pinned upstream source tree (only the files the static preflight checks)
    for rel in L.UPSTREAM_REQUIRED:
        _write(upstream / rel, "# fake upstream module\n")
    _write(upstream / "longcat_video" / "__init__.py", "")

    image = _write(tmp_path / "inputs" / "portrait.png", "png")
    audio = tmp_path / "inputs" / "speech.wav"
    audio.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio), "wb") as wf:   # tiny real WAV (0.4 s) so ffprobe can read it
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 6400)
    return {
        "tmp": tmp_path, "ckpt": ckpt, "base": base, "upstream": upstream,
        "image": image, "audio": audio, "lora": ckpt / "loraB" / "lora.safetensors",
    }


def make_req(tree, **kw):
    fields = dict(
        model="longcat-avatar-cuda",
        prompt="a woman speaking calmly to the camera",
        inputs={"image": str(tree["image"]), "audio": str(tree["audio"])},
    )
    fields.update(kw)
    return JobRequest(**fields)


def make_adapter(tree, **opts):
    probe = opts.pop("duration_probe", None)
    options = {"upstream_dir": str(tree["upstream"]), "base_dir": str(tree["base"])}
    options.update(opts)
    if probe is not None:
        return L.LongCatAvatarCudaAdapter("longcat-avatar-cuda", tree["ckpt"], options, duration_probe=probe)
    return L.LongCatAvatarCudaAdapter("longcat-avatar-cuda", tree["ckpt"], options)


def valid_job(tree, tmp_path=None, duration_s=3.72, **render_updates):
    tmp_path = tmp_path or (tree["tmp"] / "jobdir")
    req = make_req(tree, duration_s=duration_s)
    ad = make_adapter(tree, runner=str(tree["tmp"] / "fake runner.py"))
    cfg = L.resolve_render(req, duration_probe=lambda p: duration_s)
    render = cfg.render_fields()
    render["lora_path"] = str(tree["ckpt"] / cfg.lora_path)
    render.update(render_updates)
    return {
        "schema": 1,
        "job_id": "job-1",
        "workspace": str(tmp_path / "ws-run"),
        "checkpoint_dir": str(tree["ckpt"]),
        "base_dir": str(tree["base"]),
        "upstream_dir": str(tree["upstream"]),
        "upstream_revision": L.UPSTREAM_REVISION,
        "inputs": {"image": str(tree["image"]), "audio": str(tree["audio"])},
        "prompt": "a woman speaking calmly to the camera",
        "negative_prompt": L.DEFAULT_NEGATIVE_PROMPT,
        "output": str(tmp_path / "out.mp4"),
        "render": render,
        "metadata": {"adapter": "longcat-avatar-cuda", "adapter_version": 1},
    }


FAKE_RUNNER = r'''
import json, os, pathlib, signal, sys, time

job_path = sys.argv[sys.argv.index("--job") + 1]
job = json.loads(pathlib.Path(job_path).read_text())
mode = os.environ.get("FAKE_MODE", "ok")
out = pathlib.Path(job["output"])
partial = out.with_name(out.stem + ".partial.mp4")
rec_path = os.environ.get("FAKE_RECORD")

def record(extra=None):
    if not rec_path:
        return
    rec = {
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "job": job,
        "env": {k: os.environ.get(k) for k in (
            "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "CUDA_VISIBLE_DEVICES",
            "PYTHONPATH", "PYTHONUNBUFFERED", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUSTOM_FLAG")},
        "partial_existed_before": partial.exists(),
    }
    if extra:
        rec.update(extra)
    pathlib.Path(rec_path).write_text(json.dumps(rec))

record()
print("library noise that is not a protocol line")
sys.stdout.flush()

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

if mode == "ok":
    emit({"type": "progress", "progress": 0.2, "stage": "segment 1/1 denoise 1/8"})
    print("more noise")
    emit({"type": "progress", "progress": 0.1, "stage": "stale lower progress"})
    emit({"type": "progress", "progress": 2.0, "stage": "clamped"})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"fake-mp4-bytes")
    res = {"output": str(out), "frames": job["render"]["total_frames"], "width": 832, "height": 480,
           "fps": 25, "segments": job["render"]["num_segments"], "seed": job["render"]["seed"],
           "resolution": job["render"]["resolution"], "peak_bytes": 5 * 1024**3, "seconds": 12.5,
           "warnings": ["fake-warning"]}
    if mode == "omit_peak":
        res.pop("peak_bytes")
    emit({"type": "result", "result": res})
elif mode == "omit_peak":
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"x")
    emit({"type": "result", "result": {"output": str(out), "frames": 93, "width": 832, "height": 480,
                                       "fps": 25, "segments": 1, "seed": 42, "resolution": "480p",
                                       "seconds": 1.0}})
elif mode == "omit_negative":
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"x")
    emit({"type": "result", "result": {"output": str(out), "frames": 93}})
elif mode == "oom":
    emit({"type": "error", "kind": "oom",
          "error": "CUDA out of memory. Tried to allocate 2.00 GiB", "traceback": "Traceback..."})
    sys.exit(1)
elif mode == "oom_stderr":
    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.00 GiB", file=sys.stderr)
    sys.exit(1)
elif mode == "oom_marker_stderr":
    print("RuntimeError: CUDA error: out of memory while decoding", file=sys.stderr)
    sys.exit(1)
elif mode == "error":
    emit({"type": "error", "kind": "runtime", "error": "boom: kernel exploded", "traceback": "Traceback (most recent call last): ..."})
    sys.exit(1)
elif mode == "config":
    emit({"type": "error", "kind": "config", "error": "bad render config"})
    sys.exit(2)
elif mode == "cancelled":
    emit({"type": "error", "kind": "cancelled", "error": "cancelled by signal 15"})
    sys.exit(143)
elif mode == "noresult":
    emit({"type": "progress", "progress": 0.5, "stage": "half"})
    sys.exit(0)
elif mode == "wrong_output":
    other = out.with_name("somewhere-else.mp4")
    other.write_bytes(b"x")
    emit({"type": "result", "result": {"output": str(other), "frames": 93}})
elif mode == "no_output":
    emit({"type": "result", "result": {"output": str(out), "frames": 93}})
elif mode == "empty":
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"")
    emit({"type": "result", "result": {"output": str(out), "frames": 93}})
elif mode in ("slow", "ignore_term"):
    if mode == "ignore_term":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(b"partial")
    ready = os.environ.get("FAKE_READY")
    if ready:
        pathlib.Path(ready).write_text(str(os.getpid()))
    while True:
        time.sleep(0.05)
else:
    emit({"type": "error", "kind": "runtime", "error": "unknown FAKE_MODE"})
    sys.exit(1)
'''


@pytest.fixture
def fake_runner(tmp_path):
    p = tmp_path / "fake runner.py"   # a space in the path: argv-list launch must preserve it
    p.write_text(textwrap.dedent(FAKE_RUNNER), encoding="utf-8")
    return p


class Ctx:
    """Minimal RunContext stand-in (records reports, raises when cancelled)."""

    def __init__(self, tmp_path, settings=None, cancel_when=None):
        self.work_dir = tmp_path / "work"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings or {}
        self.reports = []
        self.cancel_when = cancel_when
        self._cancelled = False
        self.models = None
        self.cache = None
        self.memory_sample = lambda: {}
        self.on_step = lambda info: None

    def report(self, progress, stage):
        self.reports.append((progress, stage))

    def cancel(self):
        self._cancelled = True

    def check_cancelled(self):
        if self._cancelled or (self.cancel_when is not None and self.cancel_when(self)):
            raise Cancelled("cancelled")


def run_with_fake(tree, fake_runner, tmp_path, mode="ok", *, request=None, ctx=None, env_extra=None, options=None):
    ad = make_adapter(tree, runner=str(fake_runner), env={"FAKE_MODE": mode, **(env_extra or {})},
                      **(options or {}))
    req = request or make_req(tree)
    ctx = ctx or Ctx(tmp_path)
    job = Job(request=req, id="job-abc")
    return ad, job, ctx


# ----------------------------------------------------------------------------- import hygiene / registry


def test_import_without_mlx_torch_or_model_code():
    code = (
        "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "sys.modules['torch'] = None; "
        "import shutter.adapters.longcat_cuda as L; "
        "import shutter.adapters.longcat_cuda_runner as R; "
        "assert 'longcat_video' not in sys.modules; "
        "assert sys.modules.get('torch') is None and sys.modules.get('mlx') is None; "
        "print('ok')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 0, r.stderr
    assert "ok" in r.stdout


def test_adapter_is_stdlib_only_at_import():
    import ast
    src = Path(L.__file__).read_text(encoding="utf-8")
    top_imports = set()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert "mlx" not in top_imports and "torch" not in top_imports
    assert "longcat_video" not in top_imports


def test_registry_maps_longcat_avatar_cuda(tree):
    cfg = SimpleNamespace(
        dummy_model=False,
        models={"longcat-avatar-cuda": {
            "adapter": "longcat-avatar-cuda",
            "options": {"upstream_dir": str(tree["upstream"]), "base_dir": str(tree["base"])},
        }},
        model_dir=lambda mid: str(tree["ckpt"]),
    )
    reg = Registry(cfg)
    cls = reg.adapter_class("longcat-avatar-cuda")
    assert cls is L.LongCatAvatarCudaAdapter
    ad = reg.adapter_for("longcat-avatar-cuda")
    assert isinstance(ad, L.LongCatAvatarCudaAdapter)
    rows = {r["id"]: r for r in reg.list()}
    assert rows["longcat-avatar-cuda"]["family"] == "longcat-avatar-cuda"
    assert rows["longcat-avatar-cuda"]["kind"] == "video"
    assert rows["longcat-avatar-cuda"]["task"] == "avatar"


# ----------------------------------------------------------------------------- constructor options


def test_option_validation(tree):
    with pytest.raises(ValueError, match="unsupported option"):
        make_adapter(tree, unknown_thing=1)
    with pytest.raises(ValueError, match="mapping"):
        L.LongCatAvatarCudaAdapter("m", tree["ckpt"], options=["x"])
    with pytest.raises(ValueError, match="must not disagree"):
        make_adapter(tree, code_dir=str(tree["tmp"] / "other"))
    # code_dir alias works
    assert make_adapter(tree, upstream_dir=None, code_dir=str(tree["upstream"])).upstream_dir is not None
    with pytest.raises(ValueError, match="launcher"):
        make_adapter(tree, launcher="wsl.exe -d Ubuntu --")
    with pytest.raises(ValueError, match="launcher"):
        make_adapter(tree, launcher=["wsl.exe", ""])
    with pytest.raises(ValueError, match="launcher"):
        make_adapter(tree, launcher=b"wsl")
    assert make_adapter(tree, launcher=["wsl.exe", "-d", "Ubuntu", "--"]).launcher == ("wsl.exe", "-d", "Ubuntu", "--")
    for bad in ("0,1", "-1", "cuda:0", "", True, 1.5):
        with pytest.raises(ValueError, match="CUDA"):
            make_adapter(tree, gpu=bad)
    with pytest.raises(ValueError, match="disagree"):
        make_adapter(tree, gpu="1", cuda_visible_devices="0")
    assert make_adapter(tree, gpu=1).cuda_visible_devices == "1"
    with pytest.raises(ValueError, match="env"):
        make_adapter(tree, env={"X": [1]})
    with pytest.raises(ValueError, match="env"):
        make_adapter(tree, env={"BAD=NAME": "1"})
    assert make_adapter(tree, env={"A": True, "B": 2, "C": 1.5}).env == {"A": "1", "B": "2", "C": "1.5"}
    with pytest.raises(ValueError, match="python"):
        make_adapter(tree, python="")
    with pytest.raises(ValueError, match="duration_probe"):
        L.LongCatAvatarCudaAdapter("m", tree["ckpt"], duration_probe=123)


def test_bootstrap_runtime_python_default_and_explicit_override(tree, monkeypatch):
    runtime_python = str(tree["tmp"] / "cuda-runtime" / "venv" / "bin" / "python")
    monkeypatch.setenv("SHUTTER_CUDA_RUNTIME_PYTHON", runtime_python)
    assert L.LongCatAvatarCudaAdapter("m", tree["ckpt"]).python == runtime_python
    assert L.LongCatAvatarCudaAdapter("m", tree["ckpt"], {"python": sys.executable}).python == sys.executable


# ----------------------------------------------------------------------------- resolve_render


def test_resolve_defaults(tree):
    cfg = L.resolve_render(make_req(tree))
    assert cfg.model_type == "avatar-v1.6" and cfg.stage_1 == "ai2v"
    assert cfg.steps == 8 and cfg.use_distill is True
    assert cfg.text_guidance_scale == 1.0 and cfg.audio_guidance_scale == 1.0
    assert cfg.mix_steps == 4 and cfg.mix_alpha == 1.0
    assert cfg.lora_path == "loraB/lora.safetensors" and cfg.lora_multiplier == 0.8
    assert cfg.resolution == "480p" and cfg.fps == 25 and cfg.save_fps == 25 and cfg.audio_stride == 1
    assert cfg.use_int8 is False and cfg.use_fp8 is False
    assert cfg.compile_dit is False and cfg.compile_vae is False
    assert cfg.ref_img_index == 10 and cfg.mask_frame_range == 0
    assert cfg.seed == 42 and cfg.segments == 1 and cfg.total_frames == 93
    assert cfg.generate_duration == pytest.approx(93 / 25)
    assert cfg.audio_process_duration == pytest.approx(93 / 25 + 1.0)
    assert cfg.timing_source == "default"
    assert cfg.negative_prompt == L.DEFAULT_NEGATIVE_PROMPT
    f = cfg.render_fields()
    assert f["avatar_type"] == "avatar-v1.5" and f["use_loudness_norm"] is False
    assert f["num_frames"] == 93 and f["num_cond_frames"] == 13 and f["total_frames"] == 93


def test_engine_injected_params_ignored_and_unknown_rejected(tree):
    cfg = L.resolve_render(make_req(tree, params={"mode": "fast", "efficiency": "x", "lease_s": 10,
                                                  "_action": "run"}))
    assert cfg.segments == 1
    with pytest.raises(ValueError, match="unsupported option"):
        L.resolve_render(make_req(tree, params={"bogus_param": 1}))
    for key, val in (("framing", "full"), ("crop_box", "832:480:0:0"), ("room_lock", True),
                     ("person_box", "1,2"), ("upscale_to", "1920x1080"), ("zoom_cancel", 0.1),
                     ("vae_tile", 64), ("low_memory", True), ("lora_swap", False), ("vae_bf16", True),
                     ("first_kv", 2), ("edit_size", "832x480")):
        with pytest.raises(ValueError, match="unsupported option"):
            L.resolve_render(make_req(tree, params={key: val}))
    bad_params = make_req(tree)
    bad_params.params = ["nope"]
    with pytest.raises(ValueError, match="mapping"):
        L.resolve_render(bad_params)


def test_model_stage_and_prompt_validation(tree):
    with pytest.raises(ValueError, match="model_type"):
        L.resolve_render(make_req(tree, params={"model_type": "avatar-v1.5"}))
    with pytest.raises(ValueError, match="at2v"):
        L.resolve_render(make_req(tree, params={"stage_1": "at2v"}))
    with pytest.raises(ValueError, match="stage_1"):
        L.resolve_render(make_req(tree, params={"stage_1": "t2v"}))
    with pytest.raises(ValueError, match="prompt"):
        L.resolve_render(make_req(tree, prompt=["not", "a", "string"]))
    cfg = L.resolve_render(make_req(tree, negative_prompt="custom negative"))
    assert cfg.negative_prompt == "custom negative"
    cfg = L.resolve_render(make_req(tree, params={"negative_prompt": "param negative"}, negative_prompt="req"))
    assert cfg.negative_prompt == "param negative"


def test_distill_and_guidance_rules(tree):
    with pytest.raises(ValueError, match="steps=8"):
        L.resolve_render(make_req(tree, steps=50))
    with pytest.raises(ValueError, match="steps=8"):
        L.resolve_render(make_req(tree, params={"steps": 4}))
    with pytest.raises(ValueError, match="guidance"):
        L.resolve_render(make_req(tree, guidance=4.0))
    with pytest.raises(ValueError, match="guidance"):
        L.resolve_render(make_req(tree, params={"text_guidance_scale": 2.0}))
    with pytest.raises(ValueError, match="guidance"):
        L.resolve_render(make_req(tree, params={"audio_guidance_scale": 1.5}))
    with pytest.raises(ValueError, match=">= 1"):
        L.resolve_render(make_req(tree, params={"guidance": 0.5}))

    nd = L.resolve_render(make_req(tree, params={"use_distill": False}))
    assert nd.steps == 50 and nd.text_guidance_scale == 4.0 and nd.audio_guidance_scale == 4.0
    assert nd.mix_steps == 0 and nd.use_distill is False
    nd2 = L.resolve_render(make_req(tree, params={"use_distill": False, "guidance": 3.5, "steps": 30}))
    assert nd2.steps == 30 and nd2.text_guidance_scale == 3.5 and nd2.audio_guidance_scale == 3.5
    nd3 = L.resolve_render(make_req(tree, params={"use_distill": False, "text_guidance_scale": 2.0,
                                                  "audio_guidance_scale": 3.0}))
    assert nd3.text_guidance_scale == 2.0 and nd3.audio_guidance_scale == 3.0
    with pytest.raises(ValueError, match="requires use_distill"):
        L.resolve_render(make_req(tree, params={"use_distill": False, "mix_steps": 2}))
    with pytest.raises(ValueError, match=">= 1"):
        L.resolve_render(make_req(tree, params={"use_distill": False, "guidance": 0.2}))


def test_mix_lora_precision_switches(tree):
    for bad in (-1, 9):
        with pytest.raises(ValueError, match="mix_steps"):
            L.resolve_render(make_req(tree, params={"mix_steps": bad}))
    with pytest.raises(ValueError, match="mix_alpha"):
        L.resolve_render(make_req(tree, params={"mix_alpha": 1.5}))
    with pytest.raises(ValueError, match="cannot be combined"):
        L.resolve_render(make_req(tree, params={"use_int8": True, "use_fp8": True}))
    with pytest.raises(ValueError, match="lora_path"):
        L.resolve_render(make_req(tree, params={"lora_path": "  "}))
    cfg = L.resolve_render(make_req(tree, params={"use_int8": True, "compile_dit": True,
                                                  "compile_vae": True, "mix_steps": 0,
                                                  "lora_path": "loraA/lora.safetensors", "lora_multiplier": 0.5}))
    assert cfg.use_int8 and cfg.compile_dit and cfg.compile_vae
    assert cfg.mix_steps == 0 and cfg.lora_path == "loraA/lora.safetensors" and cfg.lora_multiplier == 0.5
    with pytest.raises(ValueError, match="use_fp8"):
        L.resolve_render(make_req(tree, params={"use_fp8": "maybe"}))
    assert L.resolve_render(make_req(tree, params={"use_fp8": True})).use_fp8 is True


def test_fps_stride_seed_and_indices(tree):
    assert L.resolve_render(make_req(tree, fps=25)).fps == 25
    with pytest.raises(ValueError, match="25 fps"):
        L.resolve_render(make_req(tree, fps=30))
    with pytest.raises(ValueError, match="save_fps"):
        L.resolve_render(make_req(tree, params={"save_fps": 16}))
    with pytest.raises(ValueError, match="audio_stride"):
        L.resolve_render(make_req(tree, params={"audio_stride": 2}))
    assert L.resolve_render(make_req(tree, seed=7)).seed == 7
    assert L.resolve_render(make_req(tree, seed=7, params={"seed": 9})).seed == 9
    with pytest.raises(ValueError, match="seed"):
        L.resolve_render(make_req(tree, seed=-1))
    with pytest.raises(ValueError, match="seed"):
        L.resolve_render(make_req(tree, seed=True))
    with pytest.raises(ValueError, match="ref_img_index"):
        L.resolve_render(make_req(tree, params={"ref_img_index": -1}))
    with pytest.raises(ValueError, match="mask_frame_range"):
        L.resolve_render(make_req(tree, params={"mask_frame_range": -1}))


def test_resolution_buckets_and_size_warning(tree):
    c1 = L.resolve_render(make_req(tree, params={"size": "480x832"}))
    assert c1.resolution == "480p" and any("480p" in w for w in c1.warnings)
    c2 = L.resolve_render(make_req(tree, params={"size": "768x1280"}))
    assert c2.resolution == "720p"
    c3 = L.resolve_render(make_req(tree, width=1280, height=768))
    assert c3.resolution == "720p"
    c4 = L.resolve_render(make_req(tree, width=1280, height=768, params={"resolution": "480p"}))
    assert c4.resolution == "480p" and any("does not override" in w for w in c4.warnings)
    with pytest.raises(ValueError, match="resolution"):
        L.resolve_render(make_req(tree, params={"resolution": "1080p"}))
    with pytest.raises(ValueError, match="HxW"):
        L.resolve_render(make_req(tree, params={"size": "big"}))
    with pytest.raises(ValueError, match="width"):
        L.resolve_render(make_req(tree, width=0, height=480))


def test_timing_lattice_and_conflicts(tree):
    assert L.segment_count_for_duration(0.5) == 1
    assert L.segment_count_for_duration(93 / 25) == 1
    assert L.segment_count_for_duration(94 / 25) == 2
    assert L.duration_to_segments(10.0) == 3
    with pytest.raises(ValueError, match="maximum"):
        L.duration_to_segments(200.0)
    assert L.total_frames_for(3) == 253
    assert L.continuation_steps(50, False) == 35
    assert L.continuation_steps(8, True) == 8 and L.continuation_steps(50, True) == 8

    assert L.resolve_render(make_req(tree, frames=93)).segments == 1
    c2 = L.resolve_render(make_req(tree, frames=173))
    assert c2.segments == 2 and c2.total_frames == 173 and c2.generate_duration == pytest.approx(173 / 25)
    assert c2.audio_process_duration == pytest.approx(173 / 25 + 1.0)
    with pytest.raises(ValueError, match="lattice"):
        L.resolve_render(make_req(tree, frames=94))
    with pytest.raises(ValueError, match="lattice"):
        L.resolve_render(make_req(tree, frames=13))
    with pytest.raises(ValueError, match="num_segments"):
        L.resolve_render(make_req(tree, params={"num_segments": 17}))
    with pytest.raises(ValueError, match="num_segments"):
        L.resolve_render(make_req(tree, params={"num_segments": 0}))
    with pytest.raises(ValueError, match="conflicting timing"):
        L.resolve_render(make_req(tree, frames=173, params={"num_segments": 1}))
    with pytest.raises(ValueError, match="conflicting timing"):
        L.resolve_render(make_req(tree, duration_s=20.0, frames=93))
    # consistent redundancy is accepted
    same = L.resolve_render(make_req(tree, duration_s=173 / 25, frames=173))
    assert same.segments == 2 and "frames" in same.timing_source and "duration_s" in same.timing_source
    with pytest.raises(ValueError, match="duration_s"):
        L.resolve_render(make_req(tree, duration_s=0))


def test_audio_duration_probe(tree):
    calls = []

    def probe(path):
        calls.append(path)
        return 5.0   # -> 2 segments

    ad = make_adapter(tree, duration_probe=probe)
    shots = ad.plan(make_req(tree))
    assert len(calls) == 1 and calls[0] == str(tree["audio"])
    assert len(shots) == 2
    # explicit timing: no probe
    calls.clear()
    assert len(ad.plan(make_req(tree, params={"num_segments": 1}))) == 1
    assert calls == []
    # missing audio: no probe
    r = make_req(tree)
    r.inputs.pop("audio")
    assert len(ad.plan(r)) == 1 and calls == []
    # probe error ignored for estimate/plan, raised for run
    def bad_probe(path):
        raise RuntimeError("no ffprobe")
    ad_bad = make_adapter(tree, duration_probe=bad_probe)
    assert len(ad_bad.plan(make_req(tree))) == 1
    assert ad_bad.estimate(make_req(tree)).peak > 0
    with pytest.raises(ValueError, match="could not probe"):
        ad_bad.resolve(make_req(tree), probe_errors="raise")
    # invalid probed duration
    ad_zero = make_adapter(tree, duration_probe=lambda p: 0.0)
    assert len(ad_zero.plan(make_req(tree))) == 1
    with pytest.raises(ValueError, match="invalid"):
        ad_zero.resolve(make_req(tree), probe_errors="raise")


def test_plan_segments_and_seeds(tree):
    ad = make_adapter(tree)
    req = make_req(tree, duration_s=5.0, seed=100)
    shots = ad.plan(req)
    assert [s.index for s in shots] == [0, 1]
    assert [s.seed for s in shots] == [100, 100 + 7919]
    assert [round(s.start_s, 6) for s in shots] == [0.0, round(93 / 25, 6)]
    assert [round(s.duration_s, 6) for s in shots] == [round(93 / 25, 6), round(80 / 25, 6)]
    assert all(s.chain == 0 for s in shots)
    assert shots[0].params["new_frames"] == 93 and shots[1].params["new_frames"] == 80
    assert shots[0].params["first_frame"] == 0 and shots[1].params["first_frame"] == 93
    assert shots[1].params["segment_frames"] == 173 and shots[1].params["total_frames"] == 173
    assert shots[0].params["num_segments"] == 2 and shots[0].params["resolution"] == "480p"


def test_estimate_memory(tree):
    ad = make_adapter(tree)
    e = ad.estimate(make_req(tree))
    assert "estimated (not measured)" in e.note
    assert e.steady / GB == pytest.approx(31.7 + 22.7 + 3.1 + 0.51 + 3.0 + 5.0, abs=0.02)
    assert e.peak / GB == pytest.approx(70.01, abs=0.03)
    assert "mixed LoRA 4 steps" in e.note and "distilled 8-step" in e.note

    nd = L.estimate_memory(L.resolve_render(make_req(tree, params={"use_distill": False})))
    assert nd.steady / GB == pytest.approx(61.01, abs=0.02)
    assert nd.peak / GB == pytest.approx(61.01 + 7.2, abs=0.03)
    assert "static" not in nd.note or "static merge" not in nd.note

    i8 = L.estimate_memory(L.resolve_render(make_req(tree, params={"use_int8": True})))
    assert i8.peak / GB == pytest.approx(15.9 + 22.7 + 3.1 + 0.51 + 3.0 + 5.0 + 4.0, abs=0.03)

    hd = L.estimate_memory(L.resolve_render(make_req(tree, params={"size": "768x1280"})))
    assert hd.peak / GB == pytest.approx(66.01 + 10.0, abs=0.03)
    assert "720p" in hd.note

    static = L.estimate_memory(L.resolve_render(make_req(tree, params={"mix_steps": 0})))
    assert static.peak / GB == pytest.approx(61.01 + 4.0 + 2.6, abs=0.03)
    assert "statically" in static.note or "static LoRA merge" in static.note

    nseg = L.estimate_memory(L.resolve_render(make_req(tree, params={"num_segments": 2})))
    e1 = L.estimate_memory(L.resolve_render(make_req(tree, params={"num_segments": 1})))
    assert nseg.disk_scratch > e1.disk_scratch
    assert nseg.disk_scratch == int(0.5 * GB + 2 * 173 * 480 * 832 * 3)

    fp8 = L.estimate_memory(L.resolve_render(make_req(tree, params={"use_fp8": True})))
    assert "Transformer Engine" in fp8.note


def test_prepare_mirrors_fields_into_params(tree):
    ad = make_adapter(tree)
    req = ad.prepare(make_req(tree, width=1280, height=768, fps=25, steps=8, guidance=1.0,
                            negative_prompt="negs", frames=93))
    assert req.params["size"] == "768x1280"
    assert req.params["frames"] == 93 and req.params["steps"] == 8 and req.params["guidance"] == 1.0
    assert req.params["negative_prompt"] == "negs"
    assert ad.estimate(req).peak > 0


# ----------------------------------------------------------------------------- preflight


def test_preflight_accepts_valid_tree_and_returns_paths(tree):
    ad = make_adapter(tree)
    info = ad.preflight(make_req(tree))
    assert Path(info["image"]) == tree["image"].resolve()
    assert Path(info["audio"]) == tree["audio"].resolve()
    assert Path(info["checkpoint_dir"]) == tree["ckpt"].resolve()
    assert Path(info["base_dir"]) == tree["base"].resolve()
    assert Path(info["upstream_dir"]) == tree["upstream"].resolve()
    assert Path(info["lora_path"]) == tree["lora"].resolve()
    assert info["dit_subdir"] == "base_model"


def test_preflight_input_and_prompt_errors(tree):
    ad = make_adapter(tree)
    with pytest.raises(ValueError, match="prompt"):
        ad.preflight(make_req(tree, prompt="  "))
    with pytest.raises(ValueError, match="missing required input 'image'"):
        r = make_req(tree); r.inputs.pop("image"); ad.preflight(r)
    with pytest.raises(ValueError, match="missing required input 'audio'"):
        r = make_req(tree); r.inputs.pop("audio"); ad.preflight(r)
    with pytest.raises(ValueError, match="not found"):
        r = make_req(tree); r.inputs["image"] = str(tree["tmp"] / "nope.png"); ad.preflight(r)
    with pytest.raises(ValueError, match="unsupported input role"):
        r = make_req(tree); r.inputs["video"] = str(tree["image"]); ad.preflight(r)
    with pytest.raises(ValueError, match="upstream_dir"):
        L.LongCatAvatarCudaAdapter("m", tree["ckpt"], {"base_dir": str(tree["base"])}).preflight(make_req(tree))
    no_runner = make_adapter(tree, runner=str(tree["tmp"] / "missing-runner.py"))
    with pytest.raises(ValueError, match="runner script not found"):
        no_runner.preflight(make_req(tree))
    with pytest.raises(ValueError, match="python executable"):
        make_adapter(tree, python=str(tree["tmp"] / "no-python")).preflight(make_req(tree))
    with pytest.raises(ValueError, match="launcher executable"):
        make_adapter(tree, launcher=["definitely-not-a-real-launcher-binary", "--"]).preflight(make_req(tree))


def test_preflight_rejects_mlx_layouts_and_missing_checkpoint_parts(tree):
    ad = make_adapter(tree)
    # MLX/Shutter layout markers
    mlx = tree["tmp"] / "mlx-ckpt"
    _write(mlx / "code" / "x.py", "")
    with pytest.raises(ValueError, match="MLX"):
        L.LongCatAvatarCudaAdapter("m", mlx, {"upstream_dir": str(tree["upstream"]),
                                               "base_dir": str(tree["base"])}).preflight(make_req(tree))
    mlx2 = tree["tmp"] / "mlx-ckpt2"
    _write(mlx2 / "dit" / "config.json", "{}")
    with pytest.raises(ValueError, match="MLX"):
        L.LongCatAvatarCudaAdapter("m", mlx2, {"upstream_dir": str(tree["upstream"]),
                                               "base_dir": str(tree["base"])}).preflight(make_req(tree))
    mlx_base = tree["tmp"] / "mlx-base"
    _write(mlx_base / "components" / "x", "")
    with pytest.raises(ValueError, match="MLX"):
        make_adapter(tree, base_dir=str(mlx_base)).preflight(make_req(tree))
    with pytest.raises(ValueError, match="checkpoint_dir not found"):
        make_adapter(tree, upstream_dir=str(tree["upstream"])).__class__(
            "m", tree["tmp"] / "missing", {"upstream_dir": str(tree["upstream"])}).preflight(make_req(tree))
    # empty dir is not an official checkpoint
    empty = tree["tmp"] / "empty-ckpt"; empty.mkdir()
    with pytest.raises(ValueError, match="base_model"):
        L.LongCatAvatarCudaAdapter("m", empty, {"upstream_dir": str(tree["upstream"]),
                                                 "base_dir": str(tree["base"])}).preflight(make_req(tree))


def test_preflight_missing_shards_and_unsafe_index(tree):
    ad = make_adapter(tree)
    shard = tree["ckpt"] / "base_model" / "diffusion_pytorch_model-00001.safetensors"
    shard.unlink()
    with pytest.raises(ValueError, match="missing weight shard"):
        ad.preflight(make_req(tree))
    _weight_index(tree["ckpt"] / "base_model", "diffusion_pytorch_model.safetensors.index.json",
                  "diffusion_pytorch_model-00001.safetensors")
    _write(tree["ckpt"] / "base_model" / "diffusion_pytorch_model.safetensors.index.json",
           json.dumps({"weight_map": {"x": "../../outside.safetensors"}}))
    with pytest.raises(ValueError, match="unsafe shard path"):
        ad.preflight(make_req(tree))
    # bad json index
    _write(tree["ckpt"] / "base_model" / "diffusion_pytorch_model.safetensors.index.json", "not json")
    with pytest.raises(ValueError, match="cannot read weight index"):
        ad.preflight(make_req(tree))


def test_preflight_int8_lora_and_component_requirements(tree):
    ad = make_adapter(tree)
    assert ad.preflight(make_req(tree, params={"use_int8": True}))["dit_subdir"] == "base_model_int8"
    # int8 requires base_model_int8 weights
    for p in (tree["ckpt"] / "base_model_int8").iterdir():
        p.unlink()
    (tree["ckpt"] / "base_model_int8").rmdir()
    with pytest.raises(ValueError, match="base_model_int8/config.json"):
        ad.preflight(make_req(tree, params={"use_int8": True}))

    # static merge lora missing
    with pytest.raises(ValueError, match="distillation LoRA not found"):
        ad.preflight(make_req(tree, params={"mix_steps": 0, "lora_path": "loraA/missing.safetensors"}))
    # mixed mode requires loraA and loraB
    (tree["ckpt"] / "loraA" / "lora.safetensors").unlink()
    with pytest.raises(ValueError, match="loraA/lora.safetensors"):
        ad.preflight(make_req(tree))
    _write(tree["ckpt"] / "loraA" / "lora.safetensors", "lora-a")
    # whitespace / separator / whisper
    (tree["ckpt"] / "whisper-large-v3" / "config.json").unlink()
    with pytest.raises(ValueError, match="whisper-large-v3/config.json"):
        ad.preflight(make_req(tree))
    _write(tree["ckpt"] / "whisper-large-v3" / "config.json", "{}")
    (tree["ckpt"] / "vocal_separator" / "Kim_Vocal_2.onnx").unlink()
    with pytest.raises(ValueError, match="Kim_Vocal_2.onnx"):
        ad.preflight(make_req(tree))
    _write(tree["ckpt"] / "vocal_separator" / "Kim_Vocal_2.onnx", "onnx")
    # base components
    (tree["base"] / "tokenizer" / "spiece.model").unlink()
    with pytest.raises(ValueError, match="tokenizer"):
        ad.preflight(make_req(tree))
    _write(tree["base"] / "tokenizer" / "spiece.model", "tok")
    (tree["base"] / "vae" / "config.json").unlink()
    with pytest.raises(ValueError, match="vae/config.json"):
        ad.preflight(make_req(tree))
    # upstream missing module
    (tree["upstream"] / "longcat_video" / "audio_process" / "vocal_separator.py").unlink()
    with pytest.raises(ValueError, match="upstream_dir"):
        ad.preflight(make_req(tree))


# ----------------------------------------------------------------------------- adapter.run with fake runner


def test_run_success_contract(tree, fake_runner, tmp_path, monkeypatch):
    record_file = tmp_path / "record.json"
    ready = tmp_path / "never"
    ctx = Ctx(tmp_path)
    out = tmp_path / "final" / "video.mp4"
    stale = L.partial_output_path(out)
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"stale partial")
    req = make_req(tree, output=str(out), duration_s=3.72, width=832, height=480)
    ad = make_adapter(tree, runner=str(fake_runner),
                      env={"FAKE_MODE": "ok", "FAKE_RECORD": str(record_file), "CUSTOM_FLAG": "yes"})
    monkeypatch.setenv("PYTHONPATH", "/existing/path")
    job = Job(request=req, id="job-abc")
    res = ad.run(job, ctx)

    assert res["output"] == str(out)
    assert res["kind"] == "video"
    assert res["seconds"] == pytest.approx(12.5, abs=0.1)
    assert res["peak_bytes"] == 5 * 1024**3
    assert res["frames"] == 93 and res["fps"] == 25 and res["segments"] == 1
    assert res["seed"] == 42 and res["resolution"] == "480p"
    assert res["warnings"] and "fake-warning" in res["warnings"] and any("480p" in w for w in res["warnings"])
    assert "max_memory_allocated" in res["memory_note"]
    assert "library noise" in res["stderr_tail"]
    assert res["runner"]["returncode"] == 0
    assert res["runner"]["upstream_revision"] == L.UPSTREAM_REVISION
    ws = Path(res["workspace"])
    assert ws.parent == ctx.work_dir
    assert ws.name.startswith("run-") and len(ws.name) == 14
    assert out.read_bytes() == b"fake-mp4-bytes"
    assert not stale.exists()

    # protocol: noise ignored, progress clamped + monotonic
    progresses = [p for p, _ in ctx.reports]
    assert progresses == sorted(progresses)
    assert progresses[0] == pytest.approx(0.2)
    assert progresses[-1] == pytest.approx(1.0)
    assert any(stage == "segment 1/1 denoise 1/8" for _, stage in ctx.reports)

    rec = json.loads(record_file.read_text())
    assert rec["partial_existed_before"] is False
    assert rec["cwd"] == str(ws)
    assert Path(res["runner"]["argv"][0]) == Path(sys.executable)
    assert Path(res["runner"]["argv"][1]) == fake_runner.resolve()
    # argv: python, runner, "--job", <ws>/job.json ; path with a space stays intact
    assert Path(rec["argv"][0]) == fake_runner.resolve()
    assert rec["argv"][1:] == ["--job", str(ws / "job.json")]
    env = rec["env"]
    assert env["RANK"] == "0" and env["LOCAL_RANK"] == "0" and env["WORLD_SIZE"] == "1"
    assert env["MASTER_ADDR"] == "127.0.0.1" and env["MASTER_PORT"].isdigit()
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1" and env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["CUSTOM_FLAG"] == "yes"
    up = str(tree["upstream"].resolve())
    assert env["PYTHONPATH"].startswith(up + os.pathsep + "/existing/path")

    # job.json written atomically and compatible with the real runner's validation + preflight
    job_doc = json.loads((ws / "job.json").read_text())
    assert job_doc["schema"] == 1 and job_doc["job_id"] == "job-abc"
    assert job_doc["inputs"]["image"] == str(tree["image"].resolve())
    assert job_doc["render"]["model_type"] == "avatar-v1.6"
    assert job_doc["render"]["avatar_type"] == "avatar-v1.5"
    assert job_doc["render"]["use_loudness_norm"] is False
    assert job_doc["render"]["lora_path"] == str(tree["lora"].resolve())
    assert job_doc["metadata"]["upstream_revision"] == L.UPSTREAM_REVISION
    assert not list(ws.glob("job.json.tmp"))
    validated = R.validate_job_config(job_doc)
    assert validated["output"] == str(out)
    pre = R.preflight_job_config(job_doc)
    assert pre["output"] == str(out.resolve())


def test_run_output_defaults_and_settings(tree, fake_runner, tmp_path):
    record_file = tmp_path / "record.json"
    ad = make_adapter(tree, runner=str(fake_runner),
                      env={"FAKE_MODE": "ok", "FAKE_RECORD": str(record_file)})
    # default: output inside the unique workspace named <job id>.mp4
    job = Job(request=make_req(tree), id="job-default")
    res = ad.run(job, Ctx(tmp_path / "a"))
    assert res["output"] == str(Path(res["workspace"]) / "job-default.mp4")
    # ctx.settings["output"]
    out2 = tmp_path / "from-settings.mp4"
    res2 = ad.run(job, Ctx(tmp_path / "b", settings={"output": str(out2)}))
    assert res2["output"] == str(out2) and out2.is_file()
    # relative output resolves to an absolute path
    rel = os.path.relpath(tmp_path / "rel-out.mp4", os.getcwd())
    res3 = ad.run(Job(request=make_req(tree, output=rel), id="job-rel"), Ctx(tmp_path / "c"))
    assert Path(res3["output"]).is_absolute() and Path(res3["output"]).is_file()
    # unique workspace per run
    assert res["workspace"] != make_adapter(tree, runner=str(fake_runner),
                                           env={"FAKE_MODE": "ok"}).run(
        Job(request=make_req(tree), id="job-default"), Ctx(tmp_path / "a"))["workspace"]


def test_run_rejects_output_directory(tree, fake_runner, tmp_path):
    outdir = tmp_path / "outdir"; outdir.mkdir()
    ad = make_adapter(tree, runner=str(fake_runner), env={"FAKE_MODE": "ok"})
    with pytest.raises(ValueError, match="directory"):
        ad.run(Job(request=make_req(tree, output=str(outdir))), Ctx(tmp_path))


@pytest.mark.parametrize("mode,exc_type,match", [
    ("oom", RuntimeError, "CUDA out of memory"),
    ("oom_stderr", RuntimeError, "CUDA out of memory"),
    ("oom_marker_stderr", RuntimeError, "CUDA out of memory|out of memory"),
    ("error", RuntimeError, "kernel exploded"),
    ("config", ValueError, "bad render config"),
    ("cancelled", Cancelled, "cancelled"),
    ("noresult", RuntimeError, "without a result"),
    ("wrong_output", RuntimeError, "unexpected output path"),
    ("no_output", RuntimeError, "missing or empty"),
    ("empty", RuntimeError, "missing or empty"),
])
def test_run_failure_modes(tree, fake_runner, tmp_path, mode, exc_type, match):
    out = tmp_path / f"out-{mode}.mp4"
    stale = L.partial_output_path(out)
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"old")
    ad = make_adapter(tree, runner=str(fake_runner), env={"FAKE_MODE": mode})
    with pytest.raises(exc_type, match=match):
        ad.run(Job(request=make_req(tree, output=str(out))), Ctx(tmp_path))
    assert not stale.exists() or mode == "wrong_output"


def test_run_oom_message_is_always_cuda_out_of_memory(tree, fake_runner, tmp_path):
    ad = make_adapter(tree, runner=str(fake_runner), env={"FAKE_MODE": "oom_marker_stderr"})
    with pytest.raises(RuntimeError) as ei:
        ad.run(Job(request=make_req(tree, output=str(tmp_path / "x.mp4"))), Ctx(tmp_path))
    assert "CUDA out of memory" in str(ei.value)
    assert "out of memory" in str(ei.value)


def test_run_accepts_result_without_peak_or_extras(tree, fake_runner, tmp_path):
    ad = make_adapter(tree, runner=str(fake_runner), env={"FAKE_MODE": "omit_peak"})
    res = ad.run(Job(request=make_req(tree, output=str(tmp_path / "a.mp4"))), Ctx(tmp_path))
    assert res["peak_bytes"] == 0 and "did not report" in res["memory_note"]
    assert res["frames"] == 93 and res["seconds"] >= 0
    ad2 = make_adapter(tree, runner=str(fake_runner), env={"FAKE_MODE": "omit_negative"})
    res2 = ad2.run(Job(request=make_req(tree, output=str(tmp_path / "b.mp4"))), Ctx(tmp_path))
    assert res2["frames"] == 93 and res2["segments"] == 1 and res2["fps"] == 25
    assert res2["peak_bytes"] == 0


def test_run_launcher_argv_prefix(tree, fake_runner, tmp_path):
    record_file = tmp_path / "record.json"
    args_file = tmp_path / "launcher-args.txt"
    wrapper = tmp_path / "wrapper launcher.sh"
    wrapper.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > \"{args_file}\"\n"
        "shift\n"
        f"exec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    ad = make_adapter(tree, runner=str(fake_runner), launcher=[str(wrapper)],
                      python="/opt/custom/python-not-checked-when-launcher",
                      env={"FAKE_MODE": "ok", "FAKE_RECORD": str(record_file)})
    out = tmp_path / "launched.mp4"
    res = ad.run(Job(request=make_req(tree, output=str(out))), Ctx(tmp_path))
    assert out.read_bytes() == b"fake-mp4-bytes"
    assert res["runner"]["launcher"] == [str(wrapper)]
    assert res["runner"]["argv"][0] == str(wrapper)
    assert res["runner"]["argv"][1] == "/opt/custom/python-not-checked-when-launcher"
    # the wrapper did receive each argv element as its own argument (no shell interpolation)
    lines = args_file.read_text().splitlines()
    assert lines[0] == "/opt/custom/python-not-checked-when-launcher"
    assert lines[1] == str(fake_runner)
    assert lines[2] == "--job" and Path(lines[3]).name == "job.json"


def _wait_for(path: Path, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists() and path.read_text().strip():
            return True
        time.sleep(0.02)
    return False


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.parametrize("mode", ["slow", "ignore_term"])
def test_run_cancel_stops_only_own_child(tree, fake_runner, tmp_path, monkeypatch, mode):
    if mode == "ignore_term":
        monkeypatch.setattr(L, "CANCEL_GRACE_S", 0.3)
    ready = tmp_path / f"ready-{mode}"
    out = tmp_path / f"cancel-{mode}.mp4"
    partial = L.partial_output_path(out)
    ad = make_adapter(tree, runner=str(fake_runner),
                      env={"FAKE_MODE": mode, "FAKE_READY": str(ready)})
    ctx = Ctx(tmp_path)
    job = Job(request=make_req(tree, output=str(out)))
    result = {}

    def worker():
        try:
            ad.run(job, ctx)
            result["outcome"] = "returned"
        except BaseException as exc:   # noqa: BLE001
            result["outcome"] = exc

    decoy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        th = threading.Thread(target=worker, daemon=True)
        th.start()
        assert _wait_for(ready), "fake runner did not start"
        child_pid = int(ready.read_text())
        assert _process_alive(child_pid)
        assert partial.exists()
        assert decoy.poll() is None
        ctx.cancel()
        th.join(timeout=15.0)
        assert not th.is_alive()
        assert isinstance(result.get("outcome"), Cancelled)
        deadline = time.time() + 5.0
        while time.time() < deadline and _process_alive(child_pid):
            time.sleep(0.02)
        assert not _process_alive(child_pid), "own child was not terminated"
        assert decoy.poll() is None, "cancel must never touch unrelated processes"
        assert not partial.exists()
    finally:
        decoy.terminate()
        try:
            decoy.wait(timeout=5)
        except Exception:
            decoy.kill()
            decoy.wait(timeout=5)


def test_run_cancel_before_start_never_launches(tree, fake_runner, tmp_path):
    record_file = tmp_path / "record.json"
    ad = make_adapter(tree, runner=str(fake_runner),
                      env={"FAKE_MODE": "ok", "FAKE_RECORD": str(record_file)})
    ctx = Ctx(tmp_path)
    ctx.cancel()
    with pytest.raises(Cancelled):
        ad.run(Job(request=make_req(tree, output=str(tmp_path / "never.mp4"))), ctx)
    assert not record_file.exists()
    assert not list(ctx.work_dir.iterdir())


def test_run_cancel_after_launch_before_result(tree, fake_runner, tmp_path, monkeypatch):
    """Cancel raised on the polling loop (not only by the fake's ready marker)."""
    monkeypatch.setattr(L, "POLL_S", 0.02)
    ready = tmp_path / "ready"
    ad = make_adapter(tree, runner=str(fake_runner),
                      env={"FAKE_MODE": "slow", "FAKE_READY": str(ready)})
    ctx = Ctx(tmp_path, cancel_when=lambda c: ready.exists())
    with pytest.raises(Cancelled):
        ad.run(Job(request=make_req(tree, output=str(tmp_path / "c.mp4"))), ctx)
    pid = int(ready.read_text())
    deadline = time.time() + 5
    while time.time() < deadline and _process_alive(pid):
        time.sleep(0.02)
    assert not _process_alive(pid)


# ----------------------------------------------------------------------------- runner pure validation


def test_runner_module_has_stdlib_only_toplevel_imports():
    import ast
    src = RUNNER_PATH.read_text(encoding="utf-8")
    names = set()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    heavy = {"torch", "numpy", "PIL", "transformers", "diffusers", "longcat_video", "audio_separator"}
    assert not (names & heavy), names & heavy


def test_runner_validate_job_config_accepts_adapter_schema(tree):
    job = valid_job(tree)
    out = R.validate_job_config(job)
    assert out["render"]["model_type"] == "avatar-v1.6"
    assert out["negative_prompt"] == L.DEFAULT_NEGATIVE_PROMPT
    # blank negative prompt gets the upstream default
    job2 = valid_job(tree)
    job2["negative_prompt"] = ""
    assert R.validate_job_config(job2)["negative_prompt"] == R.DEFAULT_NEGATIVE_PROMPT
    # input config is not mutated
    assert job["negative_prompt"] == L.DEFAULT_NEGATIVE_PROMPT


@pytest.mark.parametrize("mutate,match", [
    (lambda j: j.pop("schema"), "schema"),
    (lambda j: j.__setitem__("schema", 2), "schema"),
    (lambda j: j.__setitem__("schema", True), "schema"),
    (lambda j: j.__setitem__("extra_field", 1), "unknown job config"),
    (lambda j: j["render"].__setitem__("extra_render", 1), "unknown render config"),
    (lambda j: j["render"].pop("seed"), "missing render config"),
    (lambda j: j.pop("prompt"), "prompt"),
    (lambda j: j["inputs"].pop("image"), "less than 2|non-empty"),
    (lambda j: j["inputs"].__setitem__("video", "x.mp4"), "unsupported job input"),
    (lambda j: j["render"].__setitem__("model_type", "avatar-v1.5"), "model_type"),
    (lambda j: j["render"].__setitem__("avatar_type", "avatar-v1.6"), "avatar_type"),
    (lambda j: j["render"].__setitem__("use_loudness_norm", True), "use_loudness_norm"),
    (lambda j: j["render"].__setitem__("stage_1", "at2v"), "at2v"),
    (lambda j: j["render"].__setitem__("stage_1", "t2v"), "stage_1"),
    (lambda j: j["render"].__setitem__("resolution", "1080p"), "resolution"),
    (lambda j: j["render"].__setitem__("num_frames", 91), "num_frames"),
    (lambda j: j["render"].__setitem__("num_cond_frames", 9), "num_cond_frames"),
    (lambda j: j["render"].__setitem__("num_segments", 0), "num_segments"),
    (lambda j: j["render"].__setitem__("num_segments", 17), "num_segments"),
    (lambda j: j["render"].__setitem__("total_frames", 173), "total_frames"),
    (lambda j: j["render"].__setitem__("generate_duration", 5.0), "generate_duration"),
    (lambda j: j["render"].__setitem__("audio_process_duration", 4.0), "audio_process_duration"),
    (lambda j: j["render"].__setitem__("fps", 30), "fps"),
    (lambda j: j["render"].__setitem__("save_fps", 16), "save_fps"),
    (lambda j: j["render"].__setitem__("audio_stride", 2), "audio_stride"),
    (lambda j: j["render"].__setitem__("num_inference_steps", 50), "8"),
    (lambda j: j["render"].__setitem__("text_guidance_scale", 2.0), "guidance"),
    (lambda j: j["render"].__setitem__("audio_guidance_scale", 2.0), "guidance"),
    (lambda j: j["render"].__setitem__("mix_steps", 9), "mix_steps"),
    (lambda j: j["render"].__setitem__("mix_alpha", 1.5), "mix_alpha"),
    (lambda j: j["render"].__setitem__("lora_path", ""), "lora_path"),
    (lambda j: j["render"].__setitem__("lora_multiplier", -0.5), "lora_multiplier"),
    (lambda j: j["render"].__setitem__("use_int8", True) or j["render"].__setitem__("use_fp8", True), "cannot be combined"),
    (lambda j: j["render"].__setitem__("seed", -1), "seed"),
    (lambda j: j["render"].__setitem__("ref_img_index", -1), "ref_img_index"),
    (lambda j: j["render"].__setitem__("mask_frame_range", -1), "mask_frame_range"),
    (lambda j: j["render"].__setitem__("compile_dit", "yes"), "compile_dit"),
    (lambda j: j["render"].__setitem__("use_distill", 1), "use_distill"),
    (lambda j: j.__setitem__("upstream_revision", "deadbeef"), "upstream_revision"),
    (lambda j: j.__setitem__("metadata", "nope"), "metadata"),
])
def test_runner_validate_job_config_rejections(tree, mutate, match):
    job = valid_job(tree)
    mutate(job)
    with pytest.raises(ValueError, match=match):
        R.validate_job_config(job)


def test_runner_validate_non_distill_and_multi_segment(tree):
    job = valid_job(tree, duration_s=5.0)
    assert job["render"]["num_segments"] == 2 and job["render"]["total_frames"] == 173
    R.validate_job_config(job)
    nd = valid_job(tree)
    nd["render"].update({"use_distill": False, "num_inference_steps": 50, "mix_steps": 0,
                         "text_guidance_scale": 4.0, "audio_guidance_scale": 4.0})
    R.validate_job_config(nd)
    bad = dict(nd)
    bad["render"] = dict(nd["render"], mix_steps=2)
    with pytest.raises(ValueError, match="requires render.use_distill"):
        R.validate_job_config(bad)
    not_obj = valid_job(tree)
    not_obj["inputs"] = ["a"]
    with pytest.raises(ValueError, match="inputs"):
        R.validate_job_config(not_obj)
    with pytest.raises(ValueError, match="JSON object"):
        R.validate_job_config([1, 2])


def test_runner_preflight_checks_filesystem(tree):
    job = valid_job(tree)
    out = R.preflight_job_config(job)
    assert out["output"] == str(Path(job["output"]).resolve())
    assert Path(out["workspace"]).is_dir()
    assert out["render"]["lora_path"] == str(tree["lora"].resolve())
    # static-merge mode resolves relative lora under checkpoint_dir
    j2 = valid_job(tree)
    j2["render"].update({"mix_steps": 0, "lora_path": "loraA/lora.safetensors"})
    out2 = R.preflight_job_config(j2)
    assert out2["render"]["lora_path"] == str((tree["ckpt"] / "loraA" / "lora.safetensors").resolve())

    bad = valid_job(tree)
    bad["inputs"]["image"] = str(tree["tmp"] / "missing.png")
    with pytest.raises(ValueError, match="image input not found"):
        R.preflight_job_config(bad)

    bad = valid_job(tree)
    bad["inputs"]["audio"] = str(tree["tmp"] / "missing.wav")
    with pytest.raises(ValueError, match="audio input not found"):
        R.preflight_job_config(bad)

    bad = valid_job(tree)
    outdir = tree["tmp"] / "a-directory"
    outdir.mkdir()
    bad["output"] = str(outdir)
    with pytest.raises(ValueError, match="directory"):
        R.preflight_job_config(bad)

    bad = valid_job(tree)
    bad["render"].update({"mix_steps": 0, "lora_path": "loraA/nope.safetensors"})
    with pytest.raises(FileNotFoundError, match="distillation LoRA"):
        R.preflight_job_config(bad)

    bad = valid_job(tree)
    bad["render"].update({"lora_path": "loraA/nope.safetensors"})   # mixed mode requires loraA/B files
    (tree["ckpt"] / "loraA" / "lora.safetensors").unlink()
    with pytest.raises(ValueError, match="loraA/lora.safetensors"):
        R.preflight_job_config(bad)
    _write(tree["ckpt"] / "loraA" / "lora.safetensors", "lora-a")

    bad = valid_job(tree)
    (tree["ckpt"] / "base_model" / "diffusion_pytorch_model-00001.safetensors").unlink()
    with pytest.raises(ValueError, match="missing weight shard"):
        R.preflight_job_config(bad)
    _write(tree["ckpt"] / "base_model" / "diffusion_pytorch_model-00001.safetensors", "fake-weights")

    bad = valid_job(tree)
    (tree["ckpt"] / "whisper-large-v3" / "config.json").unlink()
    with pytest.raises(ValueError, match="whisper-large-v3/config.json"):
        R.preflight_job_config(bad)
    _write(tree["ckpt"] / "whisper-large-v3" / "config.json", "{}")

    bad = valid_job(tree)
    (tree["base"] / "vae" / "config.json").unlink()
    with pytest.raises(ValueError, match="vae/config.json"):
        R.preflight_job_config(bad)

    bad = valid_job(tree)
    (tree["upstream"] / "longcat_video" / "pipeline_longcat_video_avatar.py").unlink()
    with pytest.raises(ValueError, match="upstream_dir"):
        R.preflight_job_config(bad)


def test_runner_preflight_rejects_mlx_checkpoint(tree):
    bad = valid_job(tree)
    (tree["ckpt"] / "code").mkdir()
    with pytest.raises(ValueError, match="MLX"):
        R.preflight_job_config(bad)


def test_is_oom_error_and_classify_error():
    assert R.is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert R.is_oom_error("CUDA error: out of memory")
    assert R.is_oom_error(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED"))
    assert R.is_oom_error(RuntimeError("failed to allocate 512 MiB"))

    class OutOfMemoryError(RuntimeError):
        pass

    assert R.is_oom_error(OutOfMemoryError(""))
    assert not R.is_oom_error(ValueError("bad config"))
    assert not R.is_oom_error(None)

    kind, msg = R.classify_error(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert kind == "oom" and "CUDA out of memory" in msg
    kind, msg = R.classify_error(RuntimeError("failed to allocate 512 MiB"))
    assert kind == "oom" and "CUDA out of memory" in msg and "out of memory" in msg
    kind, msg = R.classify_error(OutOfMemoryError(""))
    assert kind == "oom" and "CUDA out of memory" in msg
    assert R.classify_error(ValueError("bad value"))[0] == "config"
    assert R.classify_error(FileNotFoundError("missing"))[0] == "config"
    try:
        json.loads("{")
    except Exception as exc:
        assert R.classify_error(exc)[0] == "config"
    kind, msg = R.classify_error(KeyError("k"))
    assert kind == "runtime" and "KeyError" in msg
    kind, msg = R.classify_error(R._Cancelled("cancelled by signal 15"))
    assert kind == "cancelled" and "signal 15" in msg


# ----------------------------------------------------------------------------- runner subprocess protocol


def _run_runner(args, cwd=None, env=None):
    full_env = os.environ.copy()
    full_env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + full_env["PYTHONPATH"] if full_env.get("PYTHONPATH") else "")
    if env:
        full_env.update(env)
    return subprocess.run([sys.executable, str(RUNNER_PATH), *args], capture_output=True, text=True,
                          cwd=cwd or REPO_ROOT, env=full_env)


def test_runner_subprocess_invalid_job_json_lines(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    r = _run_runner(["--job", str(bad)])
    assert r.returncode == 2, r.stderr
    lines = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["type"] == "error" and lines[0]["kind"] == "config"
    assert "cannot read job config" in lines[0]["error"]
    assert "traceback" in lines[0]


def test_runner_subprocess_missing_job_file(tmp_path):
    r = _run_runner(["--job", str(tmp_path / "nope.json")])
    assert r.returncode == 2
    ev = json.loads(r.stdout.strip().splitlines()[-1])
    assert ev["type"] == "error" and ev["kind"] == "config"


def test_runner_subprocess_invalid_config_job(tree, tmp_path):
    job = valid_job(tree)
    job["render"]["stage_1"] = "at2v"
    jp = _write(tmp_path / "job.json", json.dumps(job))
    r = _run_runner(["--job", str(jp)])
    assert r.returncode == 2
    ev = json.loads(r.stdout.strip().splitlines()[-1])
    assert ev["type"] == "error" and ev["kind"] == "config" and "at2v" in ev["error"]
    assert "Traceback" in ev["traceback"]


def test_runner_subprocess_preflight_error_job(tree, tmp_path):
    job = valid_job(tree)
    job["inputs"]["image"] = str(tmp_path / "missing.png")
    jp = _write(tmp_path / "job.json", json.dumps(job))
    r = _run_runner(["--job", str(jp)])
    assert r.returncode == 2
    ev = json.loads(r.stdout.strip().splitlines()[-1])
    assert ev["type"] == "error" and ev["kind"] == "config" and "image input not found" in ev["error"]


def test_runner_subprocess_success_protocol_and_stdout_redirect(tree, tmp_path):
    job = valid_job(tree)
    jp = _write(tmp_path / "job.json", json.dumps(job))
    code = textwrap.dedent('''
        import sys
        from shutter.adapters import longcat_cuda_runner as R

        def fake_generation(cfg, protocol):
            print("noisy library print on stdout")
            sys.stdout.flush()
            protocol.progress(0.25, "segment 1/1 denoise 2/8")
            protocol.progress(0.5, "halfway")
            protocol.progress(2.0, "clamped")
            return {"output": cfg["output"], "frames": 93, "width": 832, "height": 480,
                    "fps": 25, "segments": 1, "seed": 42, "resolution": "480p",
                    "peak_bytes": 123456, "seconds": 1.25}

        R.run_generation = fake_generation
        sys.exit(R.main(["--job", sys.argv[1]]))
    ''')
    r = subprocess.run([sys.executable, "-c", code, str(jp)], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 0, r.stderr
    events = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
    assert events[0] == {"type": "progress", "progress": 0.25, "stage": "segment 1/1 denoise 2/8"}
    assert events[1]["progress"] == 0.5 and events[1]["stage"] == "halfway"
    assert events[2]["progress"] == 1.0 and events[2]["stage"] == "clamped"
    assert events[3]["type"] == "result"
    assert events[3]["result"]["output"] == job["output"] and events[3]["result"]["peak_bytes"] == 123456
    assert "noisy library print" not in r.stdout
    assert "noisy library print on stdout" in r.stderr


def test_runner_subprocess_oom_and_runtime_error_events(tree, tmp_path):
    job = valid_job(tree)
    jp = _write(tmp_path / "job.json", json.dumps(job))
    code = textwrap.dedent('''
        import sys
        from shutter.adapters import longcat_cuda_runner as R

        def boom(cfg, protocol):
            raise RuntimeError("CUDA out of memory. Tried to allocate 3.00 GiB")

        R.run_generation = boom
        sys.exit(R.main(["--job", sys.argv[1]]))
    ''')
    r = subprocess.run([sys.executable, "-c", code, str(jp)], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 1
    ev = json.loads(r.stdout.strip().splitlines()[-1])
    assert ev["type"] == "error" and ev["kind"] == "oom"
    assert "CUDA out of memory" in ev["error"] and "traceback" in ev

    code2 = code.replace('raise RuntimeError("CUDA out of memory. Tried to allocate 3.00 GiB")',
                         'raise KeyError("unexpected kernel failure")')
    r2 = subprocess.run([sys.executable, "-c", code2, str(jp)], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r2.returncode == 1
    ev2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert ev2["type"] == "error" and ev2["kind"] == "runtime" and "unexpected kernel failure" in ev2["error"]

    code3 = code.replace('raise RuntimeError("CUDA out of memory. Tried to allocate 3.00 GiB")',
                         'raise ValueError("bad render values")')
    r3 = subprocess.run([sys.executable, "-c", code3, str(jp)], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r3.returncode == 2
    ev3 = json.loads(r3.stdout.strip().splitlines()[-1])
    assert ev3["kind"] == "config" and "bad render values" in ev3["error"]


def test_runner_subprocess_sigterm_emits_cancelled(tree, tmp_path):
    job = valid_job(tree)
    jp = _write(tmp_path / "job.json", json.dumps(job))
    ready = tmp_path / "runner-ready"
    code = textwrap.dedent(f'''
        import pathlib, sys, time
        from shutter.adapters import longcat_cuda_runner as R

        def hang(cfg, protocol):
            pathlib.Path({str(ready)!r}).write_text(str(1))
            while True:
                time.sleep(0.05)

        R.run_generation = hang
        sys.exit(R.main(["--job", sys.argv[1]]))
    ''')
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.Popen([sys.executable, "-c", code, str(jp)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    try:
        assert _wait_for(ready, timeout=10.0)
        proc.terminate()
        out, err = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 143
    ev = json.loads(out.strip().splitlines()[-1])
    assert ev["type"] == "error" and ev["kind"] == "cancelled" and "signal" in ev["error"]


def test_runner_subprocess_bad_arguments_protocol(tmp_path):
    r = _run_runner([])
    assert r.returncode == 2
    ev = json.loads(r.stdout.strip().splitlines()[-1])
    assert ev["type"] == "error" and ev["kind"] == "config"
    assert "usage" in r.stderr.lower() or "required" in r.stderr.lower()


def test_real_runner_preflight_does_not_import_torch_for_config_errors(tree, tmp_path):
    """A config-level failure must be reported before any machine-learning import."""
    job = valid_job(tree)
    job["render"]["resolution"] = "1080p"
    jp = _write(tmp_path / "job.json", json.dumps(job))
    r = _run_runner(["--job", str(jp)])
    assert r.returncode == 2
    assert "ModuleNotFoundError" not in r.stderr and "ImportError" not in r.stderr
    ev = json.loads(r.stdout.strip().splitlines()[-1])
    assert ev["kind"] == "config"
