"""Ideogram 4.6 port without model weights: sizes, references, preflight, worker protocol, adapter and options."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from shutter.adapters.base import RunContext
from shutter.adapters.ideogram import IdeogramAdapter
from shutter.core import request_options as ro
from shutter.core.config import Config
from shutter.core.memory import PRESSURE_CRITICAL, MemorySample
from shutter.core.registry import BUILTIN_FAMILIES
from shutter.families.ideogram import bridge, protocol
from shutter.types import GB, Job, JobRequest, MemoryRefused

MODEL = "ideogram-4.6-dev"


# ---------------------------------------------------------------- protocol


def test_sizes_snap_to_the_16_px_grid_and_follow_the_model_limits():
    assert protocol.align_size(1000, 700) == (992, 704)
    assert protocol.align_size(1, 1) == (256, 256)
    assert protocol.size_problem(1536, 2048) is None
    assert protocol.size_problem(1024, 1024) is None
    assert protocol.size_problem(256, 1536) is None                 # 6:1 exactly is allowed
    assert "multiples of 16" in protocol.size_problem(1000, 1024)
    assert "short side" in protocol.size_problem(128, 1024)
    assert "aspect" in protocol.size_problem(256, 1600)
    assert "16 MP" in protocol.size_problem(8192, 8192)
    with pytest.raises(ValueError, match="cannot make that size"):
        protocol.check_size(1000, 1000)


def test_reference_size_snapping_matches_the_vendored_pipeline():
    assert protocol.snap_reference_size(1536, 2048) == (1536, 2048)
    assert protocol.snap_reference_size(1000, 750) == (992, 736)
    assert protocol.snap_reference_size(100, 100) == (96, 96)
    # above 4096**2 the whole picture is scaled down before the 32 px grid is applied
    assert protocol.snap_reference_size(8192, 8192) == (4096, 4096)


def test_peak_and_time_estimates_keep_the_verified_runs_as_a_floor():
    weights = protocol.DEFAULT_WEIGHTS_BYTES
    small = protocol.estimate_peak_bytes(weights, 1024, 1024)
    large = protocol.estimate_peak_bytes(weights, 1536, 2048)
    assert small > weights + 2 * GB
    assert large > small
    assert 35 * GB < large < 55 * GB
    assert protocol.estimate_seconds(1024, 1024) == pytest.approx(128.4, abs=0.01)
    assert protocol.estimate_seconds(1536, 2048) > protocol.estimate_seconds(1024, 1024)
    assert protocol.estimate_seconds(1024, 1024, count=2) > protocol.estimate_seconds(1024, 1024)


def test_output_names_and_seeds():
    assert protocol.seeds_for(7, 3) == [7, 8, 9]
    assert protocol.seeds_for(7, 0) == [7]                  # count is clamped to at least one
    out = Path("/tmp/job.png")
    assert protocol.output_paths(out, [10, 11, 12]) == [
        Path("/tmp/job.png"), Path("/tmp/job.s11.png"), Path("/tmp/job.s12.png")]


def test_reference_inputs_are_in_picture_order_image_image_2_then_params():
    inputs = {"image_10": "/r10.png", "image_2": "/r2.png", "image": "/r1.png",
              "mask": "/mask.png"}
    paths = protocol.reference_inputs(inputs, {"images": ["/r3.png", "/r1.png"]})
    assert paths == ["/r1.png", "/r2.png", "/r10.png", "/r3.png"]


def test_reference_validation_limits_and_missing_files(tmp_path):
    missing = tmp_path / "missing.png"
    with pytest.raises(ValueError, match="not found"):
        protocol.validate_references([str(missing)])
    paths = []
    for i in range(protocol.MAX_REFERENCES + 1):
        path = tmp_path / f"r{i}.png"
        path.write_bytes(b"x")
        paths.append(str(path))
    with pytest.raises(ValueError, match=f"at most {protocol.MAX_REFERENCES}"):
        protocol.validate_references(paths)
    assert protocol.validate_references(paths[:protocol.MAX_REFERENCES]) == paths[:protocol.MAX_REFERENCES]


def test_progress_stages_cover_the_bar():
    assert protocol.progress_fraction("loading", 0, 1) == pytest.approx(0.01)
    assert protocol.progress_fraction("sampling", 6, 12) == pytest.approx(0.63)
    assert protocol.progress_fraction("decoding", 1, 1) == pytest.approx(0.985)
    assert protocol.progress_fraction("sampling", 99, 12) == pytest.approx(0.92)
    assert protocol.progress_fraction("unknown", 0, 0) == 1.0


# ---------------------------------------------------------------- preflight


def test_preflight_refuses_on_vm_stat_available_not_on_pressure_alone():
    sample = MemorySample(total=64 * GB, available=30 * GB, swap_used=2 * GB, pressure="normal")
    with pytest.raises(MemoryRefused) as e:
        bridge.preflight(40 * GB, sample=sample)
    assert e.value.retry
    assert "vm_stat" in str(e.value)
    assert "30.0 GB" in str(e.value)


def test_preflight_override_reports_the_shortfall_but_lets_a_check_run():
    sample = MemorySample(total=64 * GB, available=30 * GB, swap_used=2 * GB, pressure="normal")
    info = bridge.preflight(40 * GB, sample=sample, allow_low_memory=True)
    assert info["ok"] and info["overridden"]
    assert info["short_by_bytes"] == 11 * GB
    assert info["pressure"] == "normal"
    assert "available 30.0 GB" in info["note"]


def test_preflight_refuses_critical_pressure_even_with_room():
    sample = MemorySample(total=64 * GB, available=60 * GB, swap_used=0, pressure=PRESSURE_CRITICAL)
    with pytest.raises(MemoryRefused, match="critical memory pressure"):
        bridge.preflight(10 * GB, sample=sample)


# ---------------------------------------------------------------- bridge


def test_find_python_uses_an_explicit_interpreter_and_fails_on_a_bad_one(tmp_path):
    assert bridge.find_python({"python": sys.executable}) == sys.executable
    bad = tmp_path / "nope" / "python"
    with pytest.raises(bridge.BridgeError, match="not executable"):
        bridge.find_python({"python": str(bad)})


def test_find_python_env_override_is_also_checked(monkeypatch, tmp_path):
    bad = tmp_path / "python"
    monkeypatch.setenv("SHUTTER_IDEOGRAM_PYTHON", str(bad))
    with pytest.raises(bridge.BridgeError, match="not executable"):
        bridge.find_python({})


def test_find_python_expands_home_in_a_configured_path(monkeypatch, tmp_path):
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    python = venv / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert bridge.find_python({"python": "~/venv/bin/python"}) == str(python)


def test_worker_env_forces_offline_and_passes_the_attention_chunk(monkeypatch):
    monkeypatch.delenv("SHUTTER_IDEOGRAM_ATTENTION_CHUNK", raising=False)
    env = bridge._env(512, {"SHUTTER_EXTRA": "1"})
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["SHUTTER_IDEOGRAM_ATTENTION_CHUNK"] == "512"
    assert env["SHUTTER_EXTRA"] == "1"
    assert "SHUTTER_IDEOGRAM_ATTENTION_CHUNK" not in bridge._env(None)


def test_weight_scan_and_missing_file_report(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert bridge.weights_bytes(empty) == protocol.DEFAULT_WEIGHTS_BYTES
    missing = bridge.missing_files(empty)
    assert "transformer/*.safetensors" in missing
    assert "tokenizer/tokenizer.json" in missing

    model = tmp_path / "model"
    for sub in ("transformer", "text_encoder", "vae", "tokenizer"):
        (model / sub).mkdir(parents=True)
    (model / "transformer" / "a.safetensors").write_bytes(b"x" * 10)
    (model / "text_encoder" / "b.safetensors").write_bytes(b"x" * 20)
    (model / "vae" / "c.safetensors").write_bytes(b"x" * 30)
    (model / "tokenizer" / "tokenizer.json").write_bytes(b"{}")
    assert bridge.missing_files(model) == []
    assert bridge.weights_bytes(model) == 10 + 20 + 30 + 2


def _stub_worker(tmp_path: Path, source: str, monkeypatch) -> Path:
    path = tmp_path / "stub_worker.py"
    path.write_text(source)
    monkeypatch.setattr(bridge, "WORKER", path)
    return path


def test_run_worker_serializes_the_request_and_forwards_progress(tmp_path, monkeypatch):
    _stub_worker(tmp_path, """
import json, sys
request = json.load(sys.stdin)
print(json.dumps({"event": "stage", "stage": "sampling", "done": 1, "total": 2}), flush=True)
print(json.dumps({"event": "result", "outputs": request["outputs"], "width": 64}), flush=True)
""", monkeypatch)
    progress = []
    result = bridge.run_worker(
        {"outputs": ["/tmp/out.png"], "attention_chunk": 256},
        python=sys.executable, options={"timeout_s": 30},
        on_progress=lambda stage, done, total: progress.append((stage, done, total)),
    )
    assert result["outputs"] == ["/tmp/out.png"]
    assert result["width"] == 64
    assert "event" not in result
    assert result["worker_seconds"] >= 0
    assert progress == [("sampling", 1, 2)]


def test_run_worker_turns_an_mps_oom_event_into_a_hint(tmp_path, monkeypatch):
    _stub_worker(tmp_path, """
import json, sys
print(json.dumps({"event": "error", "kind": "mps_oom", "message": "MPS backend out of memory"}), flush=True)
sys.exit(3)
""", monkeypatch)
    with pytest.raises(bridge.WorkerOutOfMemory) as e:
        bridge.run_worker({}, python=sys.executable, options={"timeout_s": 30})
    assert "lower attention_chunk" in e.value.hint
    assert "out of memory" in str(e.value)


def test_run_worker_turns_a_dead_child_with_an_oom_traceback_into_an_oom_error(tmp_path, monkeypatch):
    _stub_worker(tmp_path, """
import sys
sys.stderr.write("RuntimeError: MPS backend out of memory (MPS allocated: 1 GiB)\\n")
sys.exit(1)
""", monkeypatch)
    with pytest.raises(bridge.WorkerOutOfMemory) as e:
        bridge.run_worker({}, python=sys.executable, options={"timeout_s": 30})
    assert "lower attention_chunk" in e.value.hint
    assert "MPS backend out of memory" in e.value.detail


# ---------------------------------------------------------------- adapter


def _adapter(tmp_path: Path, **options) -> IdeogramAdapter:
    return IdeogramAdapter(MODEL, tmp_path / "weights", options)


def _ctx(tmp_path: Path, reports: list[tuple[float, str]] | None = None) -> RunContext:
    return RunContext(
        models=None, cache=None, work_dir=tmp_path,
        report=lambda frac, stage: (reports if reports is not None else []).append((frac, stage)),
        check_cancelled=lambda: None,
        memory_sample=lambda: {"available": 64 * GB},
    )


def test_adapter_identity_and_one_shot_child(tmp_path):
    adapter = _adapter(tmp_path)
    assert adapter.family == "ideogram"
    assert adapter.kind == "image"
    assert adapter.task == "t2i"
    assert adapter.extension == "png"
    assert adapter.can_load()[0] is False
    assert "separate process" in adapter.can_load()[1]


def test_default_request_is_the_3_4_poster_at_12_cfg_free_steps(tmp_path):
    s = _adapter(tmp_path).settings_for(JobRequest(MODEL, prompt="a poster"))
    assert (s.width, s.height) == (1536, 2048)
    assert s.steps == protocol.DEFAULT_STEPS == 12
    assert s.references == [] and s.count == 1 and s.snapback
    assert s.magic_prompt is False
    assert s.attention_chunk == protocol.DEFAULT_ATTENTION_CHUNK == 1024


def test_explicit_sizes_align_and_bad_ones_fail(tmp_path):
    adapter = _adapter(tmp_path)
    s = adapter.settings_for(JobRequest(MODEL, prompt="x", width=1024, height=1000))
    assert (s.width, s.height) == (1024, 992)
    with pytest.raises(ValueError, match="width and height together"):
        adapter.settings_for(JobRequest(MODEL, prompt="x", width=1024))
    with pytest.raises(ValueError, match="16 MP"):
        adapter.settings_for(JobRequest(MODEL, prompt="x", width=8192, height=8192))


def test_edit_without_a_size_uses_the_first_reference_size(tmp_path, monkeypatch):
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"x")
    monkeypatch.setattr(IdeogramAdapter, "_reference_size", staticmethod(lambda path: (1000, 750)))
    adapter = _adapter(tmp_path)
    s = adapter.settings_for(JobRequest(MODEL, prompt="edit", inputs={"image": str(ref)}))
    assert (s.width, s.height) == (992, 736)
    assert s.references == [str(ref)]
    # The pipeline must do the final resize and snapback itself: the worker sends
    # no size when the edit inherits the first reference's exact size.
    assert s.size_from_reference is True
    explicit = adapter.settings_for(JobRequest(MODEL, prompt="edit", width=1024, height=1024,
                                               inputs={"image": str(ref)}))
    assert explicit.size_from_reference is False
    assert (explicit.width, explicit.height) == (1024, 1024)


def test_reference_count_and_magic_prompt_are_validated(tmp_path):
    paths = []
    for i in range(protocol.MAX_REFERENCES + 1):
        p = tmp_path / f"r{i}.png"
        p.write_bytes(b"x")
        paths.append(str(p))
    adapter = _adapter(tmp_path)
    with pytest.raises(ValueError, match=f"at most {protocol.MAX_REFERENCES}"):
        adapter.settings_for(JobRequest(MODEL, prompt="x", inputs={f"image_{i + 1}": p
                                                                      for i, p in enumerate(paths)}))
    with pytest.raises(ValueError, match="magic_prompt is not wired"):
        adapter.settings_for(JobRequest(MODEL, prompt="x", params={"magic_prompt": True}))
    with pytest.raises(ValueError, match="attention_chunk"):
        adapter.settings_for(JobRequest(MODEL, prompt="x", params={"attention_chunk": -1}))
    with pytest.raises(ValueError, match="count"):
        adapter.settings_for(JobRequest(MODEL, prompt="x", params={"count": 9}))


def test_estimate_tracks_the_output_size(tmp_path):
    adapter = _adapter(tmp_path)
    small = adapter.estimate(JobRequest(MODEL, prompt="x", width=1024, height=1024,
                                        params={"ignore_memory": True}))
    large = adapter.estimate(JobRequest(MODEL, prompt="x", width=1536, height=2048,
                                        params={"ignore_memory": True}))
    assert large.peak > small.peak > 35 * GB
    assert "child process" in large.note


def test_run_builds_one_worker_request_and_names_every_output(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path)
    req = JobRequest(MODEL, prompt="a poster", width=1024, height=1024, steps=8, seed=10,
                     params={"count": 3, "attention_chunk": 512})
    req.output = str(tmp_path / "job.png")
    job = Job(req, id="job1")
    seen: dict = {}

    def fake_run_worker(payload, **kwargs):
        seen.update(payload)
        for path in payload["outputs"]:
            Path(path).write_bytes(b"png")
        kwargs["on_progress"]("sampling", 3, 8)
        kwargs["on_progress"]("decoding", 1, 1)
        return {"images": [], "width": payload["width"], "height": payload["height"],
                "steps": payload["steps"], "seconds": 3.0, "mps_peak_bytes": 40 * GB}

    monkeypatch.setattr(bridge, "run_worker", fake_run_worker)
    monkeypatch.setattr(bridge, "preflight", lambda *a, **k: {"ok": True, "note": "test"})
    monkeypatch.setattr(bridge, "find_python", lambda options=None: "/fake/python")
    reports: list[tuple[float, str]] = []
    out = adapter.run(job, _ctx(tmp_path, reports))

    assert seen["magic_prompt"] is False
    assert seen["width"] == 1024 and seen["height"] == 1024 and seen["steps"] == 8
    assert seen["seeds"] == [10, 11, 12]
    assert seen["attention_chunk"] == 512
    assert seen["references"] == []
    assert seen["size_from_reference"] is False
    assert seen["free_text_encoder"] is True
    assert [Path(p).name for p in seen["outputs"]] == ["job.png", "job.s11.png", "job.s12.png"]
    assert out["output"] == str(tmp_path / "job.png")
    assert out["count"] == 3 and out["seeds"] == [10, 11, 12]
    assert out["attention_chunk"] == 512 and out["references"] == 0
    assert any("magic prompt off" in note for note in out["notes"])
    assert reports and reports[-1][0] == pytest.approx(0.995)


def test_run_keeps_the_reference_size_decision_for_the_worker(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path)
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"x")
    monkeypatch.setattr(IdeogramAdapter, "_reference_size", staticmethod(lambda path: (1000, 750)))
    req = JobRequest(MODEL, prompt="edit", seed=3, inputs={"image": str(ref)})
    req.output = str(tmp_path / "job.png")
    seen: dict = {}

    def fake_run_worker(payload, **kwargs):
        seen.update(payload)
        for path in payload["outputs"]:
            Path(path).write_bytes(b"png")
        return {"images": [], "width": 1000, "height": 750, "steps": payload["steps"],
                "seconds": 1.0, "mps_peak_bytes": 1}

    monkeypatch.setattr(bridge, "run_worker", fake_run_worker)
    monkeypatch.setattr(bridge, "preflight", lambda *a, **k: {"ok": True, "note": "test"})
    monkeypatch.setattr(bridge, "find_python", lambda options=None: "/fake/python")
    out = adapter.run(Job(req, id="edit1"), _ctx(tmp_path))

    assert seen["size_from_reference"] is True
    assert (seen["width"], seen["height"]) == (992, 736)   # the snapped size the estimate used
    assert seen["references"] == [str(ref)]
    assert (out["width"], out["height"]) == (1000, 750)    # the picture comes back at the reference's size


def test_run_refuses_when_the_estimate_does_not_fit_the_budget(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path)
    req = JobRequest(MODEL, prompt="x", params={"budget_bytes": 1 * GB})
    req.output = str(tmp_path / "job.png")
    with pytest.raises(MemoryRefused):
        adapter.run(Job(req, id="job1"), _ctx(tmp_path))


def test_warm_only_checks_memory_and_the_environment(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path)
    monkeypatch.setattr(bridge, "preflight", lambda *a, **k: {"ok": True, "note": "test"})
    monkeypatch.setattr(bridge, "find_python", lambda options=None: "/fake/python")
    monkeypatch.setattr(bridge, "probe", lambda python, options=None: {"mps_available": True})
    info = adapter.warm(Job(JobRequest(MODEL, prompt="x")), _ctx(tmp_path))
    assert info["residency"] == "none"
    assert info["loaded_bytes"] == 0
    assert info["probe"]["mps_available"] is True


# ---------------------------------------------------------------- registry and request options


def test_registry_points_at_the_adapter():
    assert BUILTIN_FAMILIES["ideogram"] == "shutter.adapters.ideogram:IdeogramAdapter"


def _config(tmp_path: Path) -> Config:
    return Config(home=str(tmp_path), models={
        MODEL: {"adapter": "ideogram", "dir": str(tmp_path / "weights")},
    })


def test_request_options_offer_the_poster_size_and_8_references(tmp_path):
    opts = ro.request_options(_config(tmp_path), MODEL, total_bytes=64 * GB)
    assert opts["kind"] == "image"
    assert opts["defaults"] == {"width": 1536, "height": 2048, "steps": 12, "guidance": 0.0}
    assert opts["limits"] == ro.LIMITS_IDEOGRAM
    assert opts["limits"]["max_side"] == 8192 and opts["limits"]["max_area"] == 4096 * 4096
    assert opts["references"] == 8
    assert opts["styles"] == [] and opts["lora"] is False
    assert opts["sizes"][0]["width"] == 1536 and opts["sizes"][0]["height"] == 2048
    assert opts["estimate"]["peak_bytes"] > 35 * GB
    assert opts["estimate"]["seconds"] > 0
    assert any("Magic prompt is off" in w for w in opts["estimate"]["warnings"])


def test_estimate_reports_bad_sizes_and_count_with_fixes(tmp_path):
    cfg = _config(tmp_path)
    est = ro.estimate(cfg, MODEL, {"width": 1000, "height": 1000}, total_bytes=64 * GB)
    by_field = {issue["field"]: issue for issue in est["issues"]}
    assert by_field["width"]["fix"] == 992
    assert by_field["height"]["fix"] == 992
    assert est["peak_bytes"] > 35 * GB
    assert "verified MPS runs" in est["basis"]

    count = ro.estimate(cfg, MODEL, {"count": 9}, total_bytes=64 * GB)
    assert any(issue["field"] == "count" and issue["fix"] == 8 for issue in count["issues"])


def test_estimate_marks_a_16_mp_request_as_too_large_for_64_gb(tmp_path):
    cfg = _config(tmp_path)
    est = ro.estimate(cfg, MODEL, {"width": 8192, "height": 8192}, total_bytes=64 * GB)
    assert any("16 MP" in issue["message"] for issue in est["issues"])
    assert est["fit"]["level"] == "no_fit"


# ---------------------------------------------------------------- CLI


def test_cli_reference_is_a_shorthand_for_image_image_2_and_no_magic_prompt():
    from shutter import cli

    p = cli.build_parser()
    a = p.parse_args(["submit", "--model", "m", "--prompt", "hi",
                      "--reference", "/tmp/a.png", "--reference", "/tmp/b.png", "--no-magic-prompt"])
    body = cli.build_request(a)
    assert body["inputs"] == {"image": os.path.abspath("/tmp/a.png"),
                              "image_2": os.path.abspath("/tmp/b.png")}
    assert body["params"]["magic_prompt"] is False

    a = p.parse_args(["submit", "--model", "m", "--prompt", "hi", "--image", "/tmp/first.png",
                      "--reference", "/tmp/a.png", "--reference", "/tmp/b.png"])
    body = cli.build_request(a)
    assert list(body["inputs"]) == ["image", "image_2", "image_3"]
    assert body["inputs"]["image_2"] == os.path.abspath("/tmp/a.png")
    assert body["inputs"]["image_3"] == os.path.abspath("/tmp/b.png")
