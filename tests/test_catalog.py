import json
import os
from pathlib import Path

import pytest

from shutter.core import catalog as cat
from shutter.core.config import Config

GB = 1024**3
MID = "longcat-avatar-1.6-8bit"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    c = Config.load()
    c.ensure_dirs()
    c.save()
    return c


def fake_fetch(repo, dest):
    for f in cat.CATALOG[MID]["check_files"]:
        p = Path(dest) / f
        if "." in p.name:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        else:
            p.mkdir(parents=True, exist_ok=True)
            (p / "w.bin").write_bytes(b"0" * 10)


def test_download_registers_model_with_small_mac_preset(cfg, monkeypatch):
    monkeypatch.setattr(cat, "total_memory", lambda: 16 * GB)
    seen = []
    done = cat.download(MID, cfg, fetch=fake_fetch, total_of=lambda r: 31, on_progress=seen.append, poll_s=0.01)
    assert done["state"] == "done" and seen[0]["state"] == "downloading"
    fresh = Config.load()
    spec = fresh.models[MID]
    assert spec["adapter"] == "longcat-avatar" and spec["options"] == {"vae_bf16": True}
    assert (fresh.default_mode, fresh.default_efficiency) == ("low_memory", 1.0)
    row = {r["id"]: r for r in cat.catalog_rows(fresh)}[MID]
    assert row["installed"] and row["download"]["state"] == "done" and row["notes"]


def test_big_mac_gets_no_preset_and_user_options_survive(cfg, monkeypatch):
    monkeypatch.setattr(cat, "total_memory", lambda: 128 * GB)
    cfg.models[MID] = {"adapter": "longcat-avatar", "dir": "/nowhere", "options": {"vae_tile": 32}}
    cfg.save()
    cat.download(MID, cfg, fetch=fake_fetch, total_of=lambda r: 31, poll_s=0.01)
    fresh = Config.load()
    assert fresh.models[MID]["options"] == {"vae_tile": 32} and fresh.default_mode == "fast"
    assert fresh.models[MID]["dir"].endswith(cat.CATALOG[MID]["folder"])


def test_failure_is_recorded_in_plain_words(cfg):
    def boom(repo, dest):
        raise ConnectionError("Connection reset by peer")

    with pytest.raises(cat.DownloadError, match="connection dropped"):
        cat.download(MID, cfg, fetch=boom, total_of=lambda r: 31, poll_s=0.01)
    st = cat.read_state(cfg, MID)
    assert st["state"] == "failed" and "carry on" in st["error"]
    assert MID not in Config.load().models


def test_incomplete_download_is_not_registered(cfg):
    with pytest.raises(cat.DownloadError, match="files are missing"):
        cat.download(MID, cfg, fetch=lambda r, d: None, total_of=lambda r: 31, poll_s=0.01)
    assert not {r["id"]: r for r in cat.catalog_rows(cfg)}[MID]["installed"]


def test_not_enough_disk(cfg):
    with pytest.raises(cat.DownloadError, match="not enough free disk"):
        cat.download(MID, cfg, fetch=fake_fetch, total_of=lambda r: 10**18, poll_s=0.01)


def test_dead_download_reads_as_stopped(cfg):
    p = cat.state_path(cfg, MID)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"state": "downloading", "pid": 2**22 + 12345, "done_bytes": 5}))
    assert cat.read_state(cfg, MID)["state"] == "stopped"
    assert cat.cancel(MID, cfg) is False


def test_unknown_model(cfg):
    with pytest.raises(cat.DownloadError, match="unknown model"):
        cat.download("nope", cfg)


def test_doctor_rows(cfg):
    rows = cat.doctor(cfg)
    names = [r["check"] for r in rows]
    assert "Apple silicon Mac" in names and "LongCat Video Avatar 1.6" in names
    assert all(set(r) == {"check", "ok", "detail"} for r in rows)


def test_cli_catalog_and_doctor(cfg, capsys):
    from shutter import cli

    assert cli.main(["catalog"]) == 0
    assert "not downloaded" in capsys.readouterr().out
    cli.main(["--json", "doctor"])
    assert "checks" in json.loads(capsys.readouterr().out)


# ---- checks after a download, and the disk-space rule


def _listing(dest):
    import hashlib
    out = []
    for root, _d, files in os.walk(dest):
        for n in files:
            p = Path(root) / n
            rel = str(p.relative_to(dest))
            if rel.startswith(".cache"):
                continue
            out.append({"path": rel, "size": p.stat().st_size,
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.suffix == ".bin" else None})
    return out


def test_download_verifies_checksums(cfg, tmp_path):
    ref = tmp_path / "ref"
    fake_fetch(None, ref)
    done = cat.download(MID, cfg, fetch=fake_fetch, files_of=lambda r: _listing(ref), poll_s=0.01)
    assert done["verified"] == "sha256"


def test_download_of_a_model_already_there_fetches_nothing(cfg, tmp_path):
    ref = tmp_path / "ref"
    fake_fetch(None, ref)
    files = _listing(ref)
    first = cat.download(MID, cfg, fetch=fake_fetch, files_of=lambda r: files, poll_s=0.01)
    assert not first.get("already")
    calls = []

    def must_not_fetch(repo, dest):
        calls.append(repo)
        raise AssertionError("fetched a model that is already downloaded")
    again = cat.download(MID, cfg, fetch=must_not_fetch, files_of=lambda r: files, poll_s=0.01)
    assert again["state"] == "done" and again["already"] and calls == []
    assert "Already downloaded" in again["verified_detail"]
    assert MID in Config.load(cfg.path).models
    # a file cut short (a stopped download) is fetched again, only through the resume path
    dest = cat.models_home(cfg) / cat.CATALOG[MID]["folder"]
    big = max(files, key=lambda f: f["size"] or 0)
    (dest / big["path"]).write_bytes((dest / big["path"]).read_bytes()[:-1])
    assert not cat.already_downloaded(dest, cat.CATALOG[MID], files)
    resumed = cat.download(MID, cfg, fetch=fake_fetch, files_of=lambda r: files, poll_s=0.01)
    assert not resumed.get("already") and resumed["verified"] == "sha256"


def test_download_with_a_bad_file_fails_and_removes_it(cfg, tmp_path):
    ref = tmp_path / "ref"
    fake_fetch(None, ref)
    files = _listing(ref)
    bad = next(f for f in files if f["sha256"])
    bad["sha256"] = "0" * 64
    with pytest.raises(cat.DownloadError, match="did not match"):
        cat.download(MID, cfg, fetch=fake_fetch, files_of=lambda r: files, poll_s=0.01)
    dest = cat.models_home(cfg) / cat.CATALOG[MID]["folder"]
    assert not (dest / bad["path"]).exists()
    assert MID not in Config.load(cfg.path).models


def test_offline_download_says_how_it_was_checked(cfg):
    def offline(repo):
        raise OSError("offline")
    done = cat.download(MID, cfg, fetch=fake_fetch, files_of=offline, total_of=lambda r: 31, poll_s=0.01)
    assert done["verified"] == "files" and "could not be reached" in done["verified_detail"]


def test_disk_check_keeps_five_gb_spare(cfg, monkeypatch):
    import collections
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(cat.shutil, "disk_usage", lambda p: usage(0, 0, 4 * GB))
    with pytest.raises(cat.DownloadError, match="5 GB to spare"):
        cat.download(MID, cfg, fetch=fake_fetch, total_of=lambda r: 31, poll_s=0.01)


# ---------------------------------------------------------------- Wan: download the source, then convert

WAN = "wan2.1-t2v-1.3b"
STARTER = "wan2.1-t2v-1.3b-8bit"
A14B = "wan2.2-t2v-a14b"


def tiny_wan_repo(root: Path) -> Path:
    """A tiny Wan repo in the official layout, with every part in safetensors (so no PyTorch is needed)."""
    import numpy as np

    from tests import wan_fixtures as F
    F.save_st(root / "diffusion_pytorch_model.safetensors", F.official_dit_weights())
    F.save_st(root / "text_encoder" / "model.safetensors", F.t5_weights())
    F.write_tokenizer_stub(root / "google" / "umt5-xxl")
    F.save_st(root / "Wan2.1_VAE.safetensors", {"conv2.weight": np.zeros((16, 16, 1, 1, 1), np.float32),
                                                "decoder.conv1.weight": np.ones((8, 16, 3, 3, 3), np.float32)})
    return root


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """huggingface_hub replaced by a module whose snapshot_download copies a tiny local repo."""
    import shutil
    import sys
    import types

    pytest.importorskip("mlx.core")
    src = tiny_wan_repo(tmp_path / "hub-repo")
    class Calls(list):
        src: Path

    calls = Calls()

    def snapshot_download(repo_id, local_dir, **kw):
        calls.append(repo_id)
        shutil.copytree(src, local_dir, dirs_exist_ok=True)
        return local_dir

    class HfApi:
        def model_info(self, repo, files_metadata=True):
            raise ConnectionError("offline")

    mod = types.SimpleNamespace(snapshot_download=snapshot_download, HfApi=HfApi)
    monkeypatch.setitem(sys.modules, "huggingface_hub", mod)
    # the real Wan sizes are checked against free disk space: give these tests a roomy disk, whatever this Mac has
    import collections
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(cat.shutil, "disk_usage", lambda p: usage(4096 * GB, 0, 4096 * GB))
    calls.src = src
    return calls


def test_wan_rows(cfg, monkeypatch):
    monkeypatch.setattr(cat, "total_memory", lambda: 16 * GB)
    rows = {r["id"]: r for r in cat.catalog_rows(cfg)}
    assert rows[MID]["needs_conversion"] is False
    # on a 16 GB Mac the published Wan 1.3B build is the recommended starter, listed first
    assert list(rows)[0] == STARTER and rows[STARTER]["recommended"] and not rows[MID]["recommended"]
    assert WAN not in rows                                   # the convert-it-yourself 1.3B is hidden
    for mid, repo in (("wan2.2-t2v-a14b", "Wan-AI/Wan2.2-T2V-A14B"), ("wan2.2-i2v-a14b", "Wan-AI/Wan2.2-I2V-A14B")):
        r = rows[mid]
        e = cat.CATALOG[mid]
        assert r["kind"] == "video" and r["source"] == repo and e["source_repo"] == repo and e["adapter"] == "wan"
        assert r["needs_conversion"] and r["size_approximate"] and not r["installed"]
        assert not r["checked_on"]                           # the A14B models are not measured yet
        assert r["built_size_bytes"] < r["size_bytes"]
        assert r["dir"].endswith(f"{mid}-shuttrr-8bit")
    # the 5B is a published build: fetched as is from the pinned revision, no conversion
    r, e = rows["wan2.2-ti2v-5b"], cat.CATALOG["wan2.2-ti2v-5b"]
    assert r["source"] == "SarthakRawool/Wan2.2-TI2V-5B-MLX-8bit-LowMem" and e["source_repo"] == "Wan-AI/Wan2.2-TI2V-5B"
    assert not r["needs_conversion"] and not r["size_approximate"] and r["checked_on"] and not r["installed"]
    assert e["revision"] and e["files"] and r["dir"].endswith("Wan2.2-TI2V-5B-MLX-8bit-LowMem")
    assert abs(r["size_bytes"] - sum(f["size"] for f in e["files"])) < 0.1 * GB
    assert not any(f["path"].startswith("samples/") for f in e["files"])
    # the smallest Mac comes from the family memory check: one GB less fails it
    from shutter.families import family
    for mid in ("wan2.1-t2v-1.3b", "wan2.2-i2v-a14b"):
        ck = cat.wan_checkpoint(mid)
        need = cat.CATALOG[mid]["min_memory_gb"]
        assert not family("wan").check_memory(ck, need * GB)
        assert family("wan").check_memory(ck, (need - 1) * GB)
    # a 14B expert in 8-bit is ~15 GB: two of them plus the text encoder
    assert 35 < cat.CATALOG[A14B]["built_size_gb"] < 45


def test_wan_download_then_convert(cfg, monkeypatch, fake_hub):
    from shutter.families.wan import sources

    monkeypatch.setattr(cat, "total_memory", lambda: 64 * GB)
    monkeypatch.setattr(sources, "torch_available", lambda: True)
    seen = []
    done = cat.download(WAN, cfg, on_progress=seen.append, poll_s=0.01)
    assert fake_hub == ["Wan-AI/Wan2.1-T2V-1.3B"]
    states = [s["state"] for s in seen]
    assert states[0] == "downloading" and "converting" in states and states[-1] == "done"
    assert states.index("converting") > states.index("downloading")
    build = Path(done["dir"])
    assert build == cat.models_home(cfg) / f"{WAN}-shuttrr-8bit" and (build / "shuttrr.json").exists()
    assert (cat.models_home(cfg) / "sources" / "Wan2.1-T2V-1.3B" / "diffusion_pytorch_model.safetensors").exists()
    assert any("original download" in n for n in done["notes"])
    fresh = Config.load()
    assert fresh.models[WAN] == {"adapter": "wan", "dir": str(build), "options": {}}
    row = {r["id"]: r for r in cat.catalog_rows(fresh)}[WAN]
    assert row["installed"] and row["checked_on"] == [] and row["download"]["state"] == "done"
    # the checked-on list is read from the installed build
    man = json.loads((build / "shuttrr.json").read_text())
    man["checked_on"] = [{"mac": "M4 Max 128 GB", "date": "2026-11-01"}]
    (build / "shuttrr.json").write_text(json.dumps(man))
    row = {r["id"]: r for r in cat.catalog_rows(fresh)}[WAN]
    assert row["checked_on"][0]["mac"] == "M4 Max 128 GB"


def test_wan_download_refused_when_too_big_for_this_mac(cfg, monkeypatch, fake_hub):
    monkeypatch.setattr(cat, "total_memory", lambda: (cat.CATALOG[A14B]["min_memory_gb"] - 1) * GB)
    with pytest.raises(cat.DownloadError, match="cannot run on this Mac"):
        cat.download(A14B, cfg, poll_s=0.01)
    assert fake_hub == []                                     # nothing was fetched
    st = cat.read_state(cfg, A14B)
    assert st["state"] == "failed" and "Lowest memory" in st["error"]
    assert A14B not in Config.load().models


def test_wan_download_refused_without_pytorch_or_a_donor(cfg, monkeypatch, fake_hub):
    from shutter.families.wan import sources

    monkeypatch.setattr(cat, "total_memory", lambda: 64 * GB)
    monkeypatch.setattr(sources, "torch_available", lambda: False)
    with pytest.raises(cat.DownloadError, match="PyTorch"):
        cat.download(WAN, cfg, poll_s=0.01)
    assert fake_hub == []


def test_wan_download_borrows_parts_from_longcat(cfg, monkeypatch, fake_hub):
    """No PyTorch, but an installed LongCat-style model has a umT5 text encoder, tokenizer and a Wan 2.1 VAE."""
    import shutil

    from shutter.families.wan import sources

    monkeypatch.setattr(cat, "total_memory", lambda: 64 * GB)
    monkeypatch.setattr(sources, "torch_available", lambda: False)
    # the hub repo looks like the official one: text encoder and VAE as PyTorch files only
    repo = fake_hub.src
    shutil.rmtree(repo / "text_encoder")
    (repo / "Wan2.1_VAE.safetensors").unlink()
    (repo / "models_t5_umt5-xxl-enc-bf16.pth").write_bytes(b"pickle")
    (repo / "Wan2.1_VAE.pth").write_bytes(b"pickle")
    lc = cat.models_home(cfg) / "LongCat-Video-Avatar-1.6-MLX-8bit-LowMem"
    donor = tiny_wan_repo(Path(cfg.home) / "donor")
    shutil.copytree(donor / "text_encoder", lc / "components" / "text_encoder")
    shutil.copytree(donor / "google" / "umt5-xxl", lc / "components" / "tokenizer")
    (lc / "vae").mkdir(parents=True)
    shutil.copy(donor / "Wan2.1_VAE.safetensors", lc / "vae" / "model.safetensors")
    done = cat.download(WAN, cfg, poll_s=0.01)
    assert done["state"] == "done" and fake_hub == ["Wan-AI/Wan2.1-T2V-1.3B"]
    man = json.loads((Path(done["dir"]) / "shuttrr.json").read_text())
    assert set(man["parts"]) == {"dit", "text_encoder", "tokenizer", "vae"}


def test_converting_state_reads_as_stopped_when_the_process_died(cfg):
    p = cat.state_path(cfg, WAN)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"state": "converting", "pid": 2**22 + 12345, "done_bytes": 5}))
    assert cat.read_state(cfg, WAN)["state"] == "stopped"


def test_doctor_skips_wan_until_installed(cfg):
    rows = cat.doctor(cfg)
    wan = [r for r in rows if r["check"].startswith("Wan")]
    # only the published builds are offered; models that are converted on download are not worth a line
    assert [r["check"] for r in wan] == [cat.CATALOG[STARTER]["name"], cat.CATALOG["wan2.2-ti2v-5b"]["name"]]
    assert f"shutter download {STARTER}" in wan[0]["detail"]


@pytest.fixture(autouse=True)
def _fixed_macos_baseline(monkeypatch):
    monkeypatch.setattr(cat, "macos_baseline", lambda total: cat.MACOS_BASELINE)


def test_fit_classifier_on_16_gb():
    # Wan 1.3B: measured 6.2 GB at 320x512 x 33 on a 16 GB M5 -> recommended
    f = cat.classify_fit(STARTER, 16 * GB)
    assert f["level"] == "recommended" and f["label"] == "Recommended" and f["measured"]
    assert f["at"] == "320x512, 33 frames" and f["reason"] == "Runs at full speed on this Mac."
    # LongCat has an explicit minimum of 24 GB total memory: on 16 GB it doesn't fit, whatever the estimate
    lc = cat.classify_fit(MID, 16 * GB)
    assert lc["level"] == "no_fit" and lc["label"] == "Doesn't fit"
    assert lc["reason"] == "Needs a Mac with 24 GB or more. This Mac has 16 GB."
    assert lc["usable_bytes"] == 13 * GB
    # the user's example: a model that peaks at 12 GB on a 24 GB Mac is never "doesn't fit"
    assert cat.classify_fit(MID, 24 * GB)["level"] in ("barely", "recommended")
    # estimates are never recommended (the A14B models are only estimates); the 5B was measured on 16 GB
    assert cat.classify_fit("wan2.2-ti2v-5b", 16 * GB)["level"] == "recommended"
    assert cat.classify_fit("wan2.2-ti2v-5b", 16 * GB)["measured"]
    for big in ("wan2.2-t2v-a14b", "wan2.2-i2v-a14b"):
        assert cat.classify_fit(big, 16 * GB)["level"] == "no_fit"
    assert cat.classify_fit(STARTER, 8 * GB)["level"] == "no_fit"
    assert cat.classify_fit(STARTER, 0)["level"] == "unknown"
    assert cat.fit_for(STARTER, 16 * GB, 2 * GB) == cat.classify_fit(STARTER, 16 * GB)
    # small Macs never default to 480x832 x 81 frames
    assert cat.default_request(STARTER, 16 * GB) == (320, 512, 33)
    assert cat.default_request(STARTER, 32 * GB) == (480, 832, 81)


def test_fit_classifier_table_by_mac_size():
    level = lambda m, g: cat.classify_fit(m, g * GB)["level"]
    # LongCat: under 24 GB doesn't fit (explicit minimum); full speed (31.5 / 34.5 GB) plus 4 GB for apps fits
    # from 64 GB; at 24-32 GB only in a lower step
    assert [level(MID, g) for g in (16, 24, 32, 64, 128)] == ["no_fit", "barely", "barely", "recommended", "recommended"]
    assert cat.classify_fit(MID, 16 * GB)["reason"] == "Needs a Mac with 24 GB or more. This Mac has 16 GB."
    assert "lower memory step" in cat.classify_fit(MID, 24 * GB)["reason"]
    # Wan 1.3B is only measured at the small-Mac size: bigger Macs default to 480x832 x 81, an estimate
    assert [level(STARTER, g) for g in (16, 24, 32, 64, 128)] == ["recommended"] + ["barely"] * 4
    for m in cat.CATALOG:
        for g in (16, 24, 32, 64, 128):
            f = cat.classify_fit(m, g * GB)
            usable = g * GB - cat.MACOS_BASELINE
            if f["level"] == "recommended":
                assert f["measured"] and f["peak_bytes"] + cat.EVERYDAY_APPS <= usable
            if f["level"] == "barely":
                assert f["peak_bytes"] <= usable
            if f["level"] == "no_fit":
                assert (f["peak_bytes"] > usable or g * GB < cat.CATALOG[m]["min_memory_gb"] * GB
                        or g * GB < int(cat.CATALOG[m].get("min_total_gb") or 0) * GB)
            assert "low memory" not in f["reason"].lower().replace("lower memory", "")
    assert level("wan2.2-t2v-a14b", 24) == "no_fit" and level("wan2.2-t2v-a14b", 64) == "barely"


def test_catalog_rows_are_grouped_by_fit(cfg, monkeypatch):
    monkeypatch.setattr(cat, "total_memory", lambda: 16 * GB)
    rows = cat.catalog_rows(cfg)
    order = {"recommended": 0, "barely": 1, "no_fit": 2}
    levels = [order[r["fit"]["level"]] for r in rows]
    assert levels == sorted(levels) and rows[0]["id"] == STARTER and rows[0]["recommended"]
    by = {r["id"]: r for r in rows}
    assert by[MID]["fit"]["level"] == "no_fit" and not by[MID]["fits_this_mac"]
    assert by["wan2.2-t2v-a14b"]["fit"]["level"] == "no_fit" and not by["wan2.2-t2v-a14b"]["fits_this_mac"]
    assert by[STARTER]["makes"].startswith("Makes 2 s 320x512 clips, about ")


def test_disk_label():
    e = cat.CATALOG[STARTER]
    ok = cat.disk_for(e, 500 * GB)
    assert ok["ok"] and ok["label"] == ""
    short = cat.disk_for(e, 10 * GB)
    assert not short["ok"] and short["label"].startswith("Not enough free disk") and "10 GB free" in short["label"]
    assert cat.disk_for(e, 1 * GB, installed=True)["ok"]


def test_wan_starter_preset_and_sample(cfg, monkeypatch):
    p = cat.preset_for(STARTER, 16 * GB)
    assert p["options"] == {"default_size": [320, 512], "default_frames": 33, "default_steps": 20}
    assert any("24 GB" in n for n in p["notes"])
    assert cat.preset_for(STARTER, 64 * GB)["options"] == {}
    sm = cat.CATALOG[STARTER]["sample"]
    assert (sm["width"], sm["height"], sm["frames"], sm["steps"]) == (512, 320, 17, 12) and sm["prompt"]
    assert cat.CATALOG[STARTER]["repo"] == "SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem"
    assert not cat.CATALOG[STARTER].get("needs_conversion")
    monkeypatch.setattr(cat, "total_memory", lambda: 64 * GB)
    rows = {r["id"]: r for r in cat.catalog_rows(cfg)}
    assert not rows[STARTER]["recommended"]                  # 480x832 x 81 is not measured yet
    assert rows[STARTER]["sample"] == sm and rows[STARTER]["fit"]["level"] == "barely"


def test_wan22_5b_fit_and_small_mac_defaults():
    m = "wan2.2-ti2v-5b"
    fit = lambda g: cat.classify_fit(m, g * GB, baseline=3 * GB)
    # 16 GB: the model's own size with the tiled decode, measured on a 16 GB M5 at 704x1280 x 25 frames
    # (stream_tight, 5.44 GB, at most half of 16 GB) -> Recommended
    f16 = fit(16)
    assert f16["level"] == "recommended" and f16["measured"] and f16["at"] == "704x1280, 25 frames"
    assert abs(f16["peak_bytes"] / GB - 5.44) < 0.01
    # 24-64 GB default to 704x1280 x 121, measured only on a 128 GB Mac Studio: never Recommended from that
    for g in (24, 32, 64):
        assert fit(g)["level"] == "barely" and "Measured only on a 128 GB Mac" in fit(g)["reason"]
    assert fit(8)["level"] == "no_fit"
    assert cat.default_request(m, 16 * GB) == (704, 1280, 25)
    p = cat.preset_for(m, 16 * GB)
    assert p["options"] == {"default_size": [704, 1280], "default_frames": 25, "default_steps": 30, "vae_tile": True}
    assert "Wan 2.2 5B" in p["notes"][0]
    # the 1.3B keeps the family's small-Mac defaults
    assert cat.preset_for(STARTER, 16 * GB)["options"]["default_size"] == [320, 512]


def test_fast_peak_uses_quickest_measured_step_without_resident():
    c = {"peaks_gb": {"staged": 7, "stream_tight": 6}, "seconds": {"staged": 400, "stream_tight": 500}}
    peaks = {r: int(g * GB) for r, g in c["peaks_gb"].items()}
    assert cat._fast_peak(c, peaks) == 7 * GB
    assert cat._fast_peak(c, {**peaks, "resident": 9 * GB}) == 9 * GB


def test_variants_pick_by_mac_size():
    from shutter.core import catalog as C

    def rows_for(gb):
        rows = []
        for mid in ("fasth3-8step-4bit", "fasth3-8step-bf16"):
            e = C.CATALOG[mid]
            rows.append({"id": mid, "fit": C.classify_fit(mid, gb * C.GB, baseline=3 * C.GB),
                         "size_bytes": int(e["size_gb"] * C.GB)})
        C.resolve_variants(rows, gb * C.GB, chip={"tier": "max"})
        return {r["id"]: r for r in rows}

    for gb, want in ((16, "fasth3-8step-4bit"), (24, "fasth3-8step-4bit"), (32, "fasth3-8step-4bit"), (48, "fasth3-8step-4bit"),
                     (64, "fasth3-8step-bf16"), (128, "fasth3-8step-bf16")):
        r = rows_for(gb)
        assert r[want]["variant_pick"], (gb, want)
        assert sum(x["variant_pick"] for x in r.values()) == 1
        assert r[want]["variant_reason"].startswith(f"Best for your {gb} GB Mac")
        assert all(x["group"] == "fasth3" for x in r.values())
    r = rows_for(8)                       # nothing fits: no badge, each package says why
    assert not any(x["variant_pick"] for x in r.values())
    assert "16 GB" in r["fasth3-8step-4bit"]["variant_reason"]
    assert "48 GB" in r["fasth3-8step-bf16"]["variant_reason"]


def test_fasth3_16gb_profile_fit_and_time(monkeypatch):
    from shutter.core import catalog as C
    monkeypatch.setattr(C, "chip_info", lambda: {"name": "Apple M5 Max", "gpu_cores": 40, "tier": "max"})
    f16 = C.classify_fit("fasth3-8step-4bit", 16 * C.GB, baseline=3 * C.GB)
    # the 16 GB profile measurement: 4.2 GB generation peak, layer-by-layer decode 1.35 GB (0.4.0: 10.5 GB, barely)
    assert f16["level"] == "recommended" and f16["measured"]
    assert abs(f16["peak_bytes"] - 4.22 * C.GB) < 0.1 * C.GB
    assert C._default_tiled(C.CATALOG["fasth3-8step-4bit"], 16 * C.GB)
    assert not C._default_tiled(C.CATALOG["fasth3-8step-4bit"], 32 * C.GB)
    t = C.expected_time("fasth3-8step-4bit", 16 * C.GB)          # same chip, same request: the measured 100 s
    assert t["measured"] and t["seconds"] == 100
    monkeypatch.setattr(C, "chip_info", lambda: {"name": "Apple M5", "gpu_cores": 10, "tier": "base"})
    t = C.expected_time("fasth3-8step-4bit", 16 * C.GB)
    assert not t["measured"] and t["seconds"] == 400 and t["label"].endswith("(estimate)")


def test_single_models_are_their_own_group():
    from shutter.core import catalog as C
    rows = [{"id": "z-image-turbo-8bit", "fit": {"level": "recommended", "reason": ""}, "size_bytes": 1}]
    C.resolve_variants(rows, 16 * C.GB, chip={})
    assert rows[0]["group"] == "z-image-turbo-8bit" and not rows[0]["variant_pick"]


def test_fasth3_coming_soon_switch(monkeypatch):
    from shutter.core import catalog as C
    assert C.FASTH3_PUBLISHED is True               # 4-bit repo live
    assert not C.CATALOG["fasth3-8step-4bit"]["coming_soon"]
    assert C.CATALOG["fasth3-8step-bf16"]["coming_soon"]   # its repo is not uploaded
    asked = []
    assert C.remote_ready("fasth3-8step-bf16", files_of=lambda repo: asked.append(repo) or []) is False
    assert asked == []                    # the Hub is not even asked while a package is Coming soon


def test_singularity_v2_is_listed_local_only_and_uses_four_steps(cfg, monkeypatch):
    from shutter.core import catalog as C
    from shutter.core.registry import BUILTIN_FAMILIES

    mid = "singularity-v2-ref2va"
    entry = C.CATALOG[mid]
    assert entry["adapter"] == mid
    assert entry["local_only"] and entry["coming_soon"]
    assert BUILTIN_FAMILIES[mid].endswith(":FastH3Adapter")
    assert C.default_steps(mid, 64 * C.GB) == 4
    with pytest.raises(C.DownloadError, match="has no download yet"):
        C.download(mid, cfg, fetch=lambda *_: pytest.fail("local-only model must not fetch"))


def test_singularity_v2_catalog_uses_live_measured_memory_on_64gb(cfg, monkeypatch):
    from shutter.core import catalog as C

    mid = "singularity-v2-ref2va"
    peak_bytes = 23_846_458_814
    monkeypatch.setattr(C, "total_memory", lambda: 64 * C.GB)
    monkeypatch.setattr(C, "macos_baseline", lambda _total: 3 * C.GB)

    row = next(r for r in C.catalog_rows(cfg) if r["id"] == mid)
    assert row["name"] == "MiniMax H3 Singularity V2 Ref2VA"
    assert row["fit"]["level"] != "no_fit"
    assert row["fit"]["measured"]
    assert row["fit"]["peak_bytes"] == peak_bytes
    assert row["memory"] == "Uses about 22.2 GB of memory (measured on a 64 GB Mac Studio M5 Max)."


def test_remote_ready_small_files_without_hub_sha(monkeypatch):
    from shutter.core import catalog as C
    mid = "fasth3-8step-4bit"
    monkeypatch.setitem(C.CATALOG[mid], "coming_soon", False)
    C._remote_cache.pop(mid, None)
    hub = [{"path": f["path"], "size": f["size"],
            "sha256": f["sha256"] if f["size"] > 10 * 2**20 else None} for f in C.CATALOG[mid]["files"]]
    assert C.remote_ready(mid, files_of=lambda repo: hub)
    C._remote_cache.pop(mid, None)
    hub[0] = dict(hub[0], size=hub[0]["size"] + 1)
    assert not C.remote_ready(mid, files_of=lambda repo: hub)
    C._remote_cache.pop(mid, None)


def test_fasth3_makes_line_by_mac_size(monkeypatch):
    from shutter.core import catalog as C
    monkeypatch.setattr(C, "chip_info", lambda: {"name": "Apple M5", "gpu_cores": 10, "tier": "base"})
    # 16 GB profile: 640x352 without the 2x decoder; the 100 s Studio run scaled to a 10-core M5
    assert C.makes_line("fasth3-8step-4bit", 16 * C.GB) == \
        "Makes 5 s 640x352 clips with sound, about 7 min each on this Mac (estimate)"
    assert C.makes_line("fasth3-8step-4bit", 32 * C.GB).startswith("Makes 5 s 1280x704 clips with sound, about ")


# ---------------------------------------------------------------- LTX-2.5: the port's device runs are the fit


def test_ltx25_row_uses_the_measured_device_runs():
    mid = "ltx-2.5-8bit"
    e = cat.CATALOG[mid]
    # still listed as a local-only build: publishing a package is a separate decision
    assert e["local_only"] and e["coming_soon"]
    assert (e["min_memory_gb"], e["min_total_gb"]) == (32, 32)
    assert e["size_gb"] == 51.6 and e["size_approximate"]
    default = next(c for c in e["checked_on"] if c["size"] == "448x704" and c["frames"] == 97)
    assert (default["mac"], default["memory_gb"], default["chip"], default["gpu_cores"]) == \
        ("Mac Studio M5 Max (Mac17,14)", 64, "Apple M5 Max", 40)
    assert default["mlx"] == "0.32.5" and default["steps"] == 11 and default["identical"] is True
    assert default["peaks_gb"] == {"stream_tight": 22.3, "resident": 41.5}
    assert default["seconds"] == {"stream_tight": 40.0, "resident": 37.3}
    assert default["gen_peak_gb"] == 20.3 and "35.2 s warm" in default["note"]
    # the calibration clips (stream_tight): 9 and 25 frames sit on the 20.3 GB text-encoder floor, not on the decode
    runs = {(c["size"], c["frames"]): c for c in e["checked_on"]}
    for size, frames, peak, secs in (("448x704", 9, 20.3, 15.9), ("448x704", 25, 20.3, 17.5),
                                     ("224x352", 97, 20.3, 16.5), ("448x704", 193, 43.5, 62.9)):
        assert runs[(size, frames)]["peaks_gb"]["stream_tight"] == peak
        assert runs[(size, frames)]["seconds"]["stream_tight"] == secs
    # a 64 GB Mac: measured, full speed (resident 41.5 GB) with room for apps
    fit = cat.classify_fit(mid, 64 * GB)
    assert fit["measured"] and fit["level"] == "recommended" and fit["label"] == "Recommended"
    assert fit["at"] == "448x704, 97 frames" and fit["reason"] == "Runs at full speed on this Mac."
    assert abs(fit["peak_bytes"] - int(41.5 * GB)) < 0.05 * GB
    mem = cat.memory_line(mid, 64 * GB)
    assert mem == ("Uses about 41.5 GB of memory at full speed, 22.3 GB at its lowest step "
                   "(measured on a 64 GB Mac Studio M5 Max).")
    assert "not measured yet" not in mem.lower() and "not tested" not in fit["reason"].lower()
    assert cat.makes_line(mid, 64 * GB) == "Makes 4.0 s 704x448 clips with sound on this Mac"
    # 32 GB: the streamed step fits with room for apps; 24 GB and under are below the model's floor
    assert cat.classify_fit(mid, 32 * GB)["level"] == "barely"
    assert cat.classify_fit(mid, 32 * GB)["measured"]
    for g in (16, 24):
        f = cat.classify_fit(mid, g * GB)
        assert f["level"] == "no_fit" and f["reason"] == f"Needs a Mac with 32 GB or more. This Mac has {g} GB."


# ---------------------------------------------------------------- Ideogram 4.6 MLX: local build and licence


def test_ideogram_row_is_local_only_with_click_through_licence(cfg, monkeypatch):
    from shutter.core.registry import BUILTIN_FAMILIES

    # this Mac has a local build in ~/.shutter/models: keep the catalogue test independent of it
    monkeypatch.setattr(cat, "find_on_disk", lambda *a, **k: None)
    mid = "ideogram-4.6-8bit"
    e = cat.CATALOG[mid]
    assert e["adapter"] == "ideogram4mlx" and e["kind"] == "image" and e["task"] == "t2i"
    assert BUILTIN_FAMILIES["ideogram4mlx"].endswith(":Ideogram4MLXAdapter")
    assert e["local_only"] and e["coming_soon"] and e["no_rungs"]
    assert (e["min_memory_gb"], e["min_total_gb"]) == (24, 24)
    assert e["size_gb"] == 23.44
    assert e["repo"] == "SarthakRawool/Ideogram-4.6-MLX-8bit" and e["folder"] == "Ideogram-4.6-MLX-8bit"
    assert e["image_default_size"] == (2048, 1536) and e["image_default_steps"] == 12
    assert cat.default_request_any(mid, 64 * GB) == (2048, 1536, 1)
    assert cat.default_steps(mid, 64 * GB) == 12
    assert cat.preset_for(mid, 16 * GB)["notes"] == []      # only resident is enabled, so no streaming note
    assert e["licence"]["name"] == "Ideogram Non-Commercial Model Agreement"
    assert "click_through" not in e["licence"]             # asks for acceptance before the first run
    assert "non-commercial" in e["licence_note"]
    assert not cat.licence_accepted(cfg, mid)
    row = next(r for r in cat.catalog_rows(cfg) if r["id"] == mid)
    assert row["coming_soon"] and not row["installed"] and not row["available"]
    assert row["licence_accepted"] is False
    cat.accept_licence(cfg, mid)
    assert cat.licence_accepted(cfg, mid)
    assert next(r for r in cat.catalog_rows(cfg) if r["id"] == mid)["licence_accepted"] is True
    with pytest.raises(cat.DownloadError, match="has no download yet"):
        cat.download(mid, cfg, fetch=lambda *_: pytest.fail("local-only model must not fetch"))


def test_ideogram_measured_run_is_recorded_without_claiming_whole_process_peak(monkeypatch):
    mid = "ideogram-4.6-8bit"
    e = cat.CATALOG[mid]
    run = next(c for c in e["checked_on"] if c["size"] == "1280x704")
    assert (run["mac"], run["memory_gb"], run["chip"], run["gpu_cores"]) == \
        ("Mac Studio M5 Max (Mac17,14)", 64, "Apple M5 Max", 40)
    assert run["mlx"] == "0.32.5" and run["steps"] == 12 and run["frames"] == 1 and run["identical"] is True
    assert run["mlx_peaks_gb"] == {"resident": 18.418} and run["seconds"] == {"resident": 55.34}
    assert "peaks_gb" not in run
    monkeypatch.setattr(cat, "chip_info", lambda: {"name": "Apple M5 Max", "gpu_cores": 40, "tier": "max"})
    t = cat.expected_time(mid, 64 * GB, h=1280, w=704)
    assert t["measured"] is True and t["seconds"] == 55
    # fit stays an estimate at the default size: an MLX peak alone is not a whole-process peak
    fit = cat.classify_fit(mid, 64 * GB)
    assert fit["measured"] is False and fit["level"] == "barely"
    assert "estimate" in cat.memory_line(mid, 64 * GB)
    assert cat.makes_line(mid, 64 * GB) == "Makes 1536x2048 images, about 3 min each on this Mac (estimate)"


def test_ideogram_image_estimates_use_its_adapter():
    from shutter.adapters.ideogram4mlx import Ideogram4MLXAdapter
    from shutter.types import JobRequest

    mid = "ideogram-4.6-8bit"
    est = cat._image_estimates(mid, 2048, 1536)
    a = Ideogram4MLXAdapter(mid, Path("/nonexistent"), {})
    want = a.rung_estimates(JobRequest(model=mid, prompt="x", width=1536, height=2048))
    assert est == {r: int(v.peak) for r, v in want.items()}
    assert est["resident"] > est["stream_tight"]
    # 16 GB is below the model's floor; 24 GB passes the floor but the default portrait does not fit resident
    f16 = cat.classify_fit(mid, 16 * GB)
    assert f16["level"] == "no_fit" and f16["reason"] == "Needs a Mac with 24 GB or more. This Mac has 16 GB."
    assert cat.classify_fit(mid, 24 * GB)["level"] == "no_fit"
