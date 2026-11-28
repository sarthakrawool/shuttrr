"""Kandinsky ImageSR 2.0: the adapter's rules and honest estimate, the catalog entry, and a /v1/jobs
round-trip with the run monkeypatched. Nothing here needs torch, the 10.5 GB weights or the network; the tests
that import the vendored PyTorch pipeline skip when torch is not installed, and the two that drive the HTTP
server skip when starlette (Shuttrr's own dev dependency) is not installed — both hold the same assertions
wherever the dependency is there.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from shutter.adapters.kandinsky_sr import (CREATIVITY_TIMESTEPS, DEFAULT_TIMESTEPS, KandinskySRAdapter,
                                           resolve_tiles, resolve_timestep)
from shutter.core.memory import GB
from shutter.types import Job, JobRequest

MODEL_ID = "kandinsky-imagesr-2.0"


def _model_dir(root: Path) -> Path:
    """A folder that looks like the downloaded model (files present, weights empty)."""
    (root / "transformer").mkdir(parents=True)
    (root / "vae").mkdir()
    (root / "model_index.json").write_text(json.dumps({"_class_name": "KandinskyImageSRPipeline"}))
    (root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text("{}")
    (root / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"x")
    return root


def wait_state(client, job_id, want, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if client.get(f"/v1/jobs/{job_id}").json()["state"] == want:
            return
        time.sleep(0.005)
    raise AssertionError(f"job never reached {want}")


# ---- the request rules (no torch, no model)


def test_adapter_attrs_and_registry():
    from shutter.core.registry import BUILTIN_FAMILIES
    assert BUILTIN_FAMILIES["kandinsky-sr"] == "shutter.adapters.kandinsky_sr:KandinskySRAdapter"
    assert KandinskySRAdapter.family == "kandinsky-sr"
    assert KandinskySRAdapter.kind == "image"
    assert KandinskySRAdapter.extension == "png"
    assert KandinskySRAdapter.needs_model_dir is True


def test_factors_and_default_strengths():
    assert DEFAULT_TIMESTEPS == {2: 0.15, 4: 0.244}
    assert resolve_timestep(2) == 0.15 and resolve_timestep(4) == 0.244
    assert resolve_timestep(2, creativity=0) == 0.07 and resolve_timestep(4, creativity=8) == 0.38
    for factor, ladder in CREATIVITY_TIMESTEPS.items():     # every rung of both ladders is a baked strength
        for level in range(9):
            assert resolve_timestep(factor, creativity=level) == ladder[level]
    assert resolve_timestep(2, one_step_t=0.15) == 0.15


def test_rejects_unusable_requests():
    for bad in (1, 3, 8, "x"):
        with pytest.raises(ValueError, match="upscale_factor"):
            resolve_timestep(bad)
    for t in (0.05, 0.35, 0.5, 0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="strength"):
            resolve_timestep(2, one_step_t=t)
    assert resolve_timestep(2, one_step_t=0.3) == 0.3      # baked for both factors, even if x2's ladder skips it
    for c in (-1, 9, 3.5, "x"):
        with pytest.raises(ValueError, match="creativity"):
            resolve_timestep(2, creativity=c)
    with pytest.raises(ValueError, match="one_step_t and creativity"):
        resolve_timestep(2, one_step_t=0.15, creativity=4)


def test_settings_for_reads_params_like_the_api_sends_them():
    a = KandinskySRAdapter(MODEL_ID, Path("/nonexistent"), {})
    assert a.settings_for(JobRequest(model=MODEL_ID)) == (2, 0.15)          # the default is x2
    assert a.settings_for(JobRequest(model=MODEL_ID, params={"upscale_factor": 4})) == (4, 0.244)
    assert a.settings_for(JobRequest(model=MODEL_ID, params={"upscale_factor": "2", "creativity": 1})) == (2, 0.086)
    with pytest.raises(ValueError, match="upscale_factor"):
        a.settings_for(JobRequest(model=MODEL_ID, params={"upscale_factor": 3}))


# ---- the fine tile knobs (no torch, no model)


def test_resolve_tiles_returns_only_what_was_set():
    assert resolve_tiles() == {}                                   # unset knobs keep the pipeline's defaults
    assert resolve_tiles(tile_size=512) == {"tile_size": 512}
    assert resolve_tiles(overlap=0.4, tile_batch_size=2) == {"overlap": 0.4, "tile_batch_size": 2}


def test_resolve_tiles_refuses_beyond_the_pipeline_tile_logic():
    for bad in (0, 240, 2064, 4096):                               # the honest 256..2048 window, whole 16s
        with pytest.raises(ValueError, match="tile_size"):
            resolve_tiles(tile_size=bad)
    for bad in (260, 1032):
        with pytest.raises(ValueError, match="multiple of 16"):
            resolve_tiles(tile_size=bad)
    for ov in (-0.1, 1.0, 2.0, "x"):
        with pytest.raises(ValueError, match="overlap"):
            resolve_tiles(overlap=ov)
    for tb in (0, 5, 100, "x"):
        with pytest.raises(ValueError, match="tile_batch_size"):
            resolve_tiles(tile_batch_size=tb)


def test_a_baked_folder_only_runs_the_tile_size_it_baked(tmp_path):
    folder = _model_dir(tmp_path / "m")
    (folder / "transformer" / "config.json").write_text(json.dumps({"baked_latent_size": 128}))
    a = KandinskySRAdapter(MODEL_ID, folder, {})
    assert a.tile_settings(JobRequest(model=MODEL_ID, params={"tile_size": 1024})) == {"tile_size": 1024}
    assert a.tile_settings(JobRequest(model=MODEL_ID)) == {}        # unset: the pipeline's own default stands
    with pytest.raises(ValueError, match="baked to 1024-pixel tiles"):
        a.tile_settings(JobRequest(model=MODEL_ID, params={"tile_size": 512}))
    # a folder whose config says nothing (an unbaked checkpoint): the range rules apply instead, and string
    # values from the API are taken as numbers like everywhere else
    b = KandinskySRAdapter(MODEL_ID, _model_dir(tmp_path / "plain"), {})
    assert b.tile_settings(JobRequest(model=MODEL_ID, params={"tile_size": "512", "overlap": "0.4",
                                                              "tile_batch_size": "2"})) \
        == {"tile_size": 512, "overlap": 0.4, "tile_batch_size": 2}
    with pytest.raises(ValueError, match="tile_batch_size"):
        b.tile_settings(JobRequest(model=MODEL_ID, params={"tile_batch_size": 0}))


# ---- one honest estimate, no rung ladder


def test_estimate_refuses_under_16_gb_and_admits_over_it():
    a = KandinskySRAdapter(MODEL_ID, Path("/nonexistent"), {})
    with pytest.raises(ValueError, match="16 GB"):
        a.estimate(JobRequest(model=MODEL_ID, params={"total_bytes": 8 * GB}))
    est = a.estimate(JobRequest(model=MODEL_ID, params={"total_bytes": 16 * GB}))
    assert abs(est.peak - 9.70 * GB) < 0.01 * GB and "measured 9.7 GB" in est.note
    assert a.estimate(JobRequest(model=MODEL_ID, params={"total_bytes": 24 * GB})).peak == est.peak


def test_folder_checks(tmp_path):
    a = KandinskySRAdapter(MODEL_ID, tmp_path, {})
    p = a.problems()
    assert "no model_index.json" in p and "no transformer shards" in p and "no vae model file" in p
    ok, why = a.can_load()
    assert not ok and "not a Kandinsky ImageSR 2.0 model" in why
    b = KandinskySRAdapter(MODEL_ID, _model_dir(tmp_path / "Kandinsky-ImageSR-2.0"), {})
    assert b.problems() == [] and b.can_load() == (True, "")


# ---- the run itself without the model loaded


def _ctx(tmp_path):
    from shutter.adapters.base import RunContext
    return RunContext(models=None, cache=None, work_dir=tmp_path, report=lambda p, s: None,
                      check_cancelled=lambda: None, memory_sample=lambda: {})


def test_run_needs_a_picture_and_names_the_install_command(tmp_path, monkeypatch):
    a = KandinskySRAdapter(MODEL_ID, _model_dir(tmp_path / "m"), {})
    with pytest.raises(ValueError, match="inputs.image"):
        a.run(Job(request=JobRequest(model=MODEL_ID)), _ctx(tmp_path))
    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    req = JobRequest(model=MODEL_ID, inputs={"image": str(src)})
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)     # pretend torch is absent
    with pytest.raises(ValueError, match=r"pip install torch diffusers accelerate"):
        a.run(Job(request=req), _ctx(tmp_path))


def test_run_refuses_a_bad_strength_before_touching_torch(tmp_path):
    a = KandinskySRAdapter(MODEL_ID, _model_dir(tmp_path / "m"), {})
    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    req = JobRequest(model=MODEL_ID, inputs={"image": str(src)}, params={"upscale_factor": 3})
    with pytest.raises(ValueError, match="upscale_factor"):
        a.run(Job(request=req), _ctx(tmp_path))


def test_run_refuses_bad_tile_params_before_touching_torch(tmp_path, monkeypatch):
    a = KandinskySRAdapter(MODEL_ID, _model_dir(tmp_path / "m"), {})
    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)   # torch would change the message
    for bad in ({"tile_size": 260}, {"tile_size": 4096}, {"overlap": 1.0},
                {"tile_batch_size": 0}, {"tile_batch_size": 9}):
        req = JobRequest(model=MODEL_ID, inputs={"image": str(src)}, params=bad)
        with pytest.raises(ValueError, match=list(bad)[0]):
            a.run(Job(request=req), _ctx(tmp_path))


def test_run_passes_the_tile_knobs_to_the_pipeline(tmp_path, monkeypatch):
    """params.tile_size / overlap / tile_batch_size reach pipe(...) and come back in the result; knobs the
    request left out are not passed, so the pipeline's own defaults stand. torch and the pipeline family are
    stood in — the assertions are about what the adapter asks for, not about running the model."""
    import sys
    from contextlib import nullcontext
    from types import ModuleType, SimpleNamespace

    class FakeDtype:
        pass

    fake_torch = SimpleNamespace(dtype=FakeDtype, float32=FakeDtype(),
                                 device=lambda spec: SimpleNamespace(type="cpu"),
                                 backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
                                 inference_mode=nullcontext)
    monkeypatch.setattr("shutter.adapters.kandinsky_sr._require_torch_stack", lambda: fake_torch)
    seen = {}

    class FakeImage:
        size = (256, 128)

        def save(self, path):
            Path(path).write_bytes(b"\x89PNG\r\n\x1a\n")

    class FakePipe:
        @classmethod
        def from_pretrained(cls, path, dtype=None):
            return cls()

        def to(self, device):
            return self

        def __call__(self, image, **kw):
            seen.clear()
            seen.update(kw)
            return SimpleNamespace(images=[FakeImage()])

    fake_family = ModuleType("shutter.families.kandinsky_sr")    # run imports the family at call time
    fake_family.KandinskyImageSRPipeline = FakePipe
    monkeypatch.setitem(sys.modules, "shutter.families.kandinsky_sr", fake_family)

    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    a = KandinskySRAdapter(MODEL_ID, _model_dir(tmp_path / "m"), {})
    res = a.run(Job(request=JobRequest(model=MODEL_ID, inputs={"image": str(src)},
                                       params={"tile_size": 512, "overlap": 0.4, "tile_batch_size": 2})),
                _ctx(tmp_path))
    assert seen == {"upscale_factor": 2, "one_step_t": 0.15, "tile_size": 512, "overlap": 0.4,
                    "tile_batch_size": 2}
    assert res["tile_size"] == 512 and res["overlap"] == 0.4 and res["tile_batch_size"] == 2
    res2 = a.run(Job(request=JobRequest(model=MODEL_ID, inputs={"image": str(src)})), _ctx(tmp_path))
    assert seen == {"upscale_factor": 2, "one_step_t": 0.15}
    assert "tile_size" not in res2 and "overlap" not in res2 and "tile_batch_size" not in res2


# ---- the catalog entry


def test_catalog_entry():
    from shutter.core import catalog as C
    e = C.CATALOG[MODEL_ID]
    assert e["adapter"] == "kandinsky-sr" and e["family"] == "kandinsky-sr" and e["kind"] == "image"
    assert e["repo"] == "kandinskylab/Kandinsky-ImageSR-2.0"
    assert e["folder"] == "Kandinsky-ImageSR-2.0" and e["size_gb"] == 10.5
    assert e["min_total_gb"] == 16 and e["min_memory_gb"] == 16
    # the heavy ML stack must never reach bootstrap.sh's pip list
    assert not any(n.lower().split("=")[0].rstrip("<>~!") in ("torch", "diffusers", "accelerate")
                   for n in e["needs"])
    assert "model_index.json" in e["check_files"] and any(f.startswith("transformer/") for f in e["check_files"])
    assert any(f.startswith("vae/") for f in e["check_files"])
    assert C.default_request_any(MODEL_ID, 16 * GB) == (2674, 4000, 1)


def test_fit_is_honest_by_mac_size():
    from shutter.core import catalog as C
    f16 = C.classify_fit(MODEL_ID, 16 * GB, baseline=3 * GB)
    assert f16["level"] == "barely" and f16["measured"] and f16["at"] == "2674x4000 image"
    assert abs(f16["peak_bytes"] - 9.70 * GB) < 0.01 * GB
    assert C.classify_fit(MODEL_ID, 24 * GB, baseline=3 * GB)["level"] == "recommended"
    no_fit = C.classify_fit(MODEL_ID, 8 * GB, baseline=3 * GB)
    assert no_fit["level"] == "no_fit" and "16 GB" in no_fit["reason"]
    # the small-Mac image preset note talks about SSD-streaming steps, which this model does not have
    assert C.preset_for(MODEL_ID, 16 * GB)["notes"] == []


def test_registry_row_reports_the_upscale_task(engine):
    """/v1/images/generations must be able to tell an upscaler from a writer (shutter/server/openai_images.py)."""
    row = next(r for r in engine.registry.list() if r["id"] == MODEL_ID)
    assert row["kind"] == "image" and row["task"] == "image-upscale"


# ---- /v1/jobs round-trips with the heavy parts stood in


@pytest.fixture
def engine(tmp_path, monkeypatch):
    from shutter.core.config import Config
    from shutter.core.engine import Engine
    from shutter.core.memory import FakeProbe
    folder = _model_dir(tmp_path / "Kandinsky-ImageSR-2.0")
    cfg = Config(home=str(tmp_path / "home"), memory_poll_s=0.01, busy_process_pattern=None,
                 models={MODEL_ID: {"adapter": "kandinsky-sr", "dir": str(folder)}})
    eng = Engine(cfg, probe=FakeProbe(), protected=[], watch_interval_s=0, sample_interval_s=0.01)
    eng.start()
    yield eng
    eng.stop(timeout=5)


def test_jobs_roundtrip_with_a_stood_in_run(tmp_path, engine, monkeypatch):
    pytest.importorskip("starlette")                                   # the server stack is shutter's dev dep
    import numpy as np
    from starlette.testclient import TestClient

    from shutter.adapters.dummy import png_bytes
    from shutter.server.api import create_app

    def fake_run(self, job, ctx):
        out = Path(job.request.output or (Path(ctx.work_dir) / f"{job.id}.png"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png_bytes(np.full((8, 6, 3), 123, dtype=np.uint8)))
        return {"output": str(out), "kind": "image", "width": 12, "height": 8, "upscale_factor": 2}

    monkeypatch.setattr(KandinskySRAdapter, "run", fake_run)
    client = TestClient(create_app(engine))
    src = tmp_path / "photo.png"
    src.write_bytes(png_bytes(np.zeros((4, 4, 3), dtype=np.uint8)))
    r = client.post("/v1/jobs", json={"model": MODEL_ID, "inputs": {"image": str(src)},
                                      "params": {"upscale_factor": 2, "total_bytes": 32 * GB}})
    assert r.status_code == 201, r.text
    job = r.json()
    wait_state(client, job["id"], "done")
    j = client.get(f"/v1/jobs/{job['id']}").json()
    assert Path(j["result"]["output"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert j["result"]["kind"] == "image" and j["result"]["estimate_peak_bytes"] == int(9.70 * GB)


def test_jobs_roundtrip_reports_a_clear_failure(tmp_path, engine):
    """A bad upscale_factor fails the job with the adapter's sentence (no torch, no model needed): the error
    travels the normal failure path, plain for people."""
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from shutter.server.api import create_app
    client = TestClient(create_app(engine))
    src = tmp_path / "photo.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    r = client.post("/v1/jobs", json={"model": MODEL_ID, "inputs": {"image": str(src)},
                                      "params": {"upscale_factor": 3, "total_bytes": 32 * GB}})
    assert r.status_code == 201
    job = r.json()
    wait_state(client, job["id"], "failed")
    assert "upscale_factor must be one of" in client.get(f"/v1/jobs/{job['id']}").json()["message"]


# ---- the vendored PyTorch pipeline (skipped without torch)


def test_vendored_pipeline_imports_and_resolves_as_kandinsky_image_sr():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    import importlib
    import sys

    from diffusers.pipelines.pipeline_loading_utils import LOADABLE_CLASSES

    from shutter.families import kandinsky_sr as vendored
    from shutter.families.kandinsky_sr import pipeline as vp

    assert "kandinsky_image_sr" in LOADABLE_CLASSES
    # what a model folder's model_index.json names as the transformer's library resolves to the vendored copy
    assert importlib.import_module("kandinsky_image_sr") is vendored
    assert sys.modules["kandinsky_image_sr"] is vendored
    assert vendored.KandinskyImageSRBakedTransformer3DModel is not None
    # and the adapter's mirror tables are the pipeline's
    assert vp.DEFAULT_TIMESTEPS == DEFAULT_TIMESTEPS
    assert {k: tuple(v) for k, v in vp.CREATIVITY_TIMESTEPS.items()} == CREATIVITY_TIMESTEPS


def test_tiling_positions_match_the_pipeline_expectations():
    pytest.importorskip("torch")
    from shutter.families.kandinsky_sr.tiling import tile_positions
    assert tile_positions(10, 32, 16) == [0]
    assert tile_positions(100, 64, 32) == [0, 32, 36]      # the last window is pulled back to the edge


def test_a_mini_model_folder_loads_and_upscales_through_from_pretrained(tmp_path):
    """The load path a downloaded folder takes: model_index.json names `kandinsky_image_sr` as the
    transformer's library, and from_pretrained must resolve it to the vendored class. Proved with a one-block
    8-pixel model (the released one: 50 blocks at 128): load, then one x2 pass, tiles of 64 px."""
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL

    from shutter.families.kandinsky_sr import KandinskyImageSRPipeline
    from shutter.families.kandinsky_sr.baked_transformer import KandinskyImageSRBakedTransformer3DModel

    tf = KandinskyImageSRBakedTransformer3DModel(model_dim=64, ff_dim=128, num_visual_blocks=1,
                                                 baked_latent_size=8)
    vae = AutoencoderKL(down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                        block_out_channels=(32, 64, 64, 64), layers_per_block=1, latent_channels=16,
                        sample_size=8)
    folder = tmp_path / "Kandinsky-ImageSR-2.0-mini"
    KandinskyImageSRPipeline(tf, vae, tile_size=64).save_pretrained(folder)
    # save_pretrained records the vendored module path; a downloaded folder ships the upstream library name,
    # which is what the resolver must take
    mi = json.loads((folder / "model_index.json").read_text())
    mi["transformer"] = ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"]
    (folder / "model_index.json").write_text(json.dumps(mi))

    pipe = KandinskyImageSRPipeline.from_pretrained(str(folder), dtype=torch.float32)
    assert isinstance(pipe.transformer, KandinskyImageSRBakedTransformer3DModel)
    src = tmp_path / "in.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (40, 64, 3), dtype=np.uint8)).save(src)
    with torch.no_grad():
        out = pipe(str(src), upscale_factor=2, one_step_t=0.15).images[0]
    assert out.size == (128, 80) and out.mode == "RGB"
    assert np.asarray(out).min() >= 0 and np.asarray(out).max() <= 255
