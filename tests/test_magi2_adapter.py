"""MAGI-2 preview without weights: adapter settings and estimate, request options, catalog entry, registry."""

from pathlib import Path

import pytest

from shutter.adapters import magi2 as M2
from shutter.core import catalog as cat
from shutter.core import request_options as ro
from shutter.core.config import Config
from shutter.core.memory import GB
from shutter.types import JobRequest

MID = "magi2-preview"


def adapter(options=None, total=16 * GB, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(M2, "machine_memory", lambda: total)
    return M2.Magi2Adapter(MID, Path("/nonexistent/magi2"), options or {})


def req(**kw):
    return JobRequest(model=MID, prompt="a dog barks at a mailman", **kw)


def test_chunk_follows_this_macs_memory():
    assert M2.chunk_for(16 * GB) == 2048
    assert M2.chunk_for(32 * GB) == 4096 and M2.chunk_for(48 * GB) == 4096
    assert M2.chunk_for(64 * GB) == 8192 and M2.chunk_for(128 * GB) == 8192
    assert M2.chunk_for(0) == 8192


@pytest.mark.parametrize("total,chunk", [(16, 2048), (36, 4096), (128, 8192)])
def test_settings_defaults(monkeypatch, total, chunk):
    s = adapter(total=total * GB, monkeypatch=monkeypatch).settings_for(req())
    assert (s.height, s.width, s.steps) == (448, 256, 50)   # 30 steps is allowed but not recommended
    assert s.chunk == chunk and s.resident_layers == 0
    assert (s.video_guidance, s.audio_guidance, s.shift) == (5.0, 7.0, 7.0)


def test_settings_overrides(monkeypatch):
    a = adapter(total=16 * GB, monkeypatch=monkeypatch)
    s = a.settings_for(req(width=896, height=512, steps=20, guidance=4.0,
                           params={"audio_guidance": 6.5, "shift": 5.0, "chunk": 1024, "residency": "resident"}))
    assert (s.width, s.height, s.steps, s.chunk, s.resident_layers) == (896, 512, 20, 1024, 40)
    assert (s.video_guidance, s.audio_guidance, s.shift) == (4.0, 6.5, 5.0)
    assert a.settings_for(req(params={"residency": "8"})).resident_layers == 8
    # the model's options: chunk and saved defaults
    b = adapter({"chunk": 4096, "default_guidance": 3.0, "default_audio_guidance": 5.0, "default_shift": 6.0,
                 "default_size": [256, 448], "default_steps": 30}, monkeypatch=monkeypatch)
    s = b.settings_for(req())
    assert (s.chunk, s.video_guidance, s.audio_guidance, s.shift) == (4096, 3.0, 5.0, 6.0)
    assert (s.height, s.width, s.steps) == (256, 448, 30)


def test_settings_validation(monkeypatch):
    a = adapter(monkeypatch=monkeypatch)
    for bad in (dict(width=250), dict(height=1200), dict(width=96), dict(steps=500),
                dict(params={"shift": 0}), dict(params={"audio_guidance": 99}), dict(params={"chunk": 16})):
        with pytest.raises(ValueError):
            a.settings_for(req(**bad))
    s = a.settings_for(req(duration_s=5.0))
    assert any("10 second" in n for n in s.notes)


def test_estimate_uses_the_chunk(monkeypatch):
    small = adapter(total=16 * GB, monkeypatch=monkeypatch).estimate(req())
    big = adapter(total=128 * GB, monkeypatch=monkeypatch).estimate(req())
    assert 6 * GB < small.peak < big.peak < 16 * GB
    assert small.peak == M2.peak_bytes(448, 256, 2048) and big.peak == M2.peak_bytes(448, 256, 8192)
    assert "chunk 2048" in small.note
    full = adapter(total=16 * GB, monkeypatch=monkeypatch).estimate(req(width=512, height=896))
    assert full.peak > small.peak
    resident = adapter(total=128 * GB, monkeypatch=monkeypatch).estimate(req(params={"residency": "resident"}))
    assert resident.peak > 70 * GB


def test_describe_and_problems(tmp_path):
    a = M2.Magi2Adapter(MID, tmp_path, {})
    d = a.describe()
    assert d["audio"] is True and d["seconds"] == 10 and "Sand AI" in d["licence"]
    ok, why = a.can_load()
    assert not ok and "transformer" in why
    for sub in ("transformer", "text_encoder", "vae", "audio_vae"):
        (tmp_path / sub).mkdir()
    (tmp_path / "shuttrr.json").write_text("{}")
    assert a.can_load() == (True, "")


def test_registry_knows_magi2(tmp_path, monkeypatch):
    from shutter.core.registry import BUILTIN_FAMILIES, Registry
    assert BUILTIN_FAMILIES["magi2"].endswith(":Magi2Adapter")
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    c = Config.load()
    c.ensure_dirs()
    c.models[MID] = {"adapter": "magi2", "dir": str(tmp_path)}
    c.save()
    reg = Registry(Config.load())
    assert isinstance(reg.adapter_for(MID), M2.Magi2Adapter)
    row = next(r for r in reg.list() if r["id"] == MID)
    assert row["kind"] == "video" and row["audio"] is True and row["installed"]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    c = Config.load()
    c.ensure_dirs()
    c.models[MID] = {"adapter": "magi2", "dir": str(tmp_path / "magi2"), "options": {}}
    c.save()
    return c


def test_request_options_shape(cfg):
    o = ro.request_options(cfg, MID, 16 * GB)
    assert o["editable"] and o["kind"] == "video" and o["audio"] is True
    assert o["fixed_frames"] == 125 and o["clip_seconds"] == 10.0 and o["memory_step"] is False
    assert o["defaults"] == {"width": 256, "height": 448, "frames": 125, "fps": 12.5, "steps": 50, "guidance": 5.0,
                             "audio_guidance": 7.0, "shift": 7.0}
    assert [(s["width"], s["height"]) for s in o["sizes"]] == [(256, 448), (448, 256), (512, 896), (896, 512)]
    assert o["limits"]["frames_rule"] == "fixed" and o["limits"]["size_multiple"] == 16
    e = o["estimate"]
    assert e["peak_bytes"] == M2.peak_bytes(448, 256, 2048) and e["seconds"] > 0 and "(estimate)" in e["label"]
    assert not e["issues"] and any("10 seconds" in w for w in e["warnings"])


def test_estimate_issues_and_fit(cfg):
    e = ro.estimate(cfg, MID, {"width": 250, "height": 448, "frames": 81, "audio_guidance": 40, "steps": 0}, 16 * GB)
    fields = {i["field"]: i for i in e["issues"]}
    assert fields["width"]["fix"] == 240 and fields["audio_guidance"]["fix"] == 20.0 and fields["steps"]["fix"] == 1
    assert "frames" not in fields          # frames are fixed: never an issue
    big = ro.estimate(cfg, MID, {"width": 896, "height": 512}, 16 * GB)
    assert big["peak_bytes"] > e["peak_bytes"] and big["seconds"] > 0
    roomy = ro.estimate(cfg, MID, {}, 128 * GB)
    assert roomy["fit"]["level"] == "recommended"


def test_save_and_reset_defaults(cfg):
    ro.save_defaults(cfg, MID, {"steps": 30, "audio_guidance": 6.0, "frames": 49, "vae_tile": True})
    opts = Config.load().models[MID]["options"]
    assert opts["default_steps"] == 30 and opts["default_audio_guidance"] == 6.0
    assert "default_frames" not in opts and "vae_tile" not in opts
    o = ro.request_options(Config.load(), MID, 16 * GB)
    assert o["user_defaults"] == {"steps": 30, "audio_guidance": 6.0} and o["defaults"]["frames"] == 125
    # the adapter reads the saved default
    s = M2.Magi2Adapter(MID, Path("/x"), Config.load().models[MID]["options"]).settings_for(req())
    assert s.steps == 30 and s.audio_guidance == 6.0
    with pytest.raises(ro.OptionsError):
        ro.save_defaults(Config.load(), MID, {"frames": 49})
    ro.reset_defaults(Config.load(), MID, 16 * GB)
    assert ro.request_options(Config.load(), MID, 16 * GB)["user_defaults"] == {}


def test_catalog_entry_is_downloadable(cfg):
    e = cat.CATALOG[MID]
    assert e["adapter"] == "magi2" and e["min_memory_gb"] == 16 and not e.get("local_only")
    assert e["licence"]["name"].startswith("Apache License 2.0") and any("Sand AI" in p for p in e["licence"]["points"])
    assert any("Stability AI Community License" in p for p in e["licence"]["points"])
    assert e["repo"] == "SarthakRawool/MAGI-2-preview-MLX-LowMem" and e["check_remote"]
    assert e["revision"] == "30ac98b02cedeb971a6e5e7bc942f6d9e5efee06"
    assert len(e["files"]) == 116 and e["size_gb"] == 116.2
    assert cat.licence_accepted(cfg, MID)            # Apache: no click-through
    # the live HF API reports these exact sizes and sha256s; small non-LFS files have sha256 None
    have = [{"path": f["path"], "size": f["size"], "sha256": f["sha256"]} for f in e["files"]]
    cat._remote_cache.pop(MID, None)
    assert cat.remote_ready(MID, files_of=lambda repo: have)
    assert cat.default_request_any(MID, 16 * GB) == (448, 256, 125)
    f = cat.classify_fit(MID, 16 * GB, baseline=3 * GB)
    assert f["level"] == "barely" and not f["measured"]
    assert "10 s 256x448 clips with sound" in cat.makes_line(MID, 16 * GB)
    assert "estimate" in cat.memory_line(MID, 16 * GB)


def test_catalog_row(cfg, monkeypatch):
    monkeypatch.setattr(cat, "total_memory", lambda: 16 * GB)
    monkeypatch.setattr(cat, "remote_ready", lambda mid, *a, **k: True)
    c = Config.load()
    c.models.pop(MID)
    row = next(r for r in cat.catalog_rows(c) if r["id"] == MID)
    assert not row["installed"] and row["available"] and row["availability_note"] == ""
    assert row["source"] == "sand-ai/MAGI-2-preview" and row["audio"] is True and row["beta"]
    # a local build in config counts as installed
    d = Path(cfg.models[MID]["dir"])
    for sub in ("transformer", "text_encoder", "vae", "audio_vae"):
        (d / sub).mkdir(parents=True)
    (d / "shuttrr.json").write_text("{}")
    row = next(r for r in cat.catalog_rows(Config.load()) if r["id"] == MID)
    assert row["installed"] and row["available"] and row["availability_note"] == ""


def test_api_refuses_the_download(cfg, monkeypatch):
    from starlette.testclient import TestClient

    from shutter.core.engine import Engine
    from shutter.core.memory import FakeProbe
    from shutter.server.api import create_app
    monkeypatch.setattr(cat, "total_memory", lambda: 16 * GB)
    monkeypatch.setattr(cat, "remote_ready", lambda mid, *a, **k: False)   # never start a real 116 GB download
    eng = Engine(Config.load(), probe=FakeProbe(), protected=[], watch_interval_s=0, sample_interval_s=0.01)
    c = TestClient(create_app(eng))
    assert c.post(f"/v1/catalog/{MID}/download").status_code == 409
    r = c.get(f"/v1/models/{MID}/request-options")
    assert r.status_code == 200 and r.json()["fixed_frames"] == 125
    assert c.post(f"/v1/models/{MID}/estimate", json={"width": 448, "height": 256}).json()["seconds"] > 0
