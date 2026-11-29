"""MiniMax-H3-Image Smooth VAE (Ostris's decoder fine-tune): conversion from byte ranges, pinned checksums, resume,
the decoder choice in requests (explicit, default, fallback), the catalog's download / update / file lists, and the
saved setting."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("tokenizers")

from mlx.utils import tree_flatten  # noqa: E402

from shutter.core import catalog as C  # noqa: E402
from shutter.families.h3image import model as Mo  # noqa: E402
from shutter.families.h3image import smoothvae as SV  # noqa: E402

GB = 1024**3


# ---- a fake single-file release laid out like Ostris's: decoder, encoder, post_quant_conv, quant_conv
def _fake_release(seed: int = 3) -> tuple[bytes, dict]:
    vae = Mo.VAE(layers=1, dim=64)
    rng = np.random.default_rng(seed)
    dec = {}
    for k, v in tree_flatten(vae.parameters()):
        a = (rng.standard_normal(v.shape) * 0.05).astype(np.float16)
        if k in ("decoder.register_tokens", "decoder.mask_token"):
            a = a.reshape(-1, a.shape[-1])              # ComfyUI keeps them 2-D
        if k == "post_quant_conv.weight":
            a = a.reshape(*a.shape, 1, 1)               # a 1x1 conv in ComfyUI
        dec[k] = a
    order = ([k for k in sorted(dec) if k.startswith("decoder.")]
             + ["encoder.conv_in.weight", "encoder.conv_in.bias"]
             + [k for k in sorted(dec) if k.startswith("post_quant_conv.")]
             + ["quant_conv.weight"])
    arrays = dict(dec, **{"encoder.conv_in.weight": rng.standard_normal((8, 3, 3, 3)).astype(np.float16),
                          "encoder.conv_in.bias": rng.standard_normal(8).astype(np.float16),
                          "quant_conv.weight": rng.standard_normal((48, 48, 1, 1)).astype(np.float16)})
    header, off, blobs = {}, 0, []
    for k in order:
        b = np.ascontiguousarray(arrays[k]).tobytes()
        header[k] = {"dtype": "F16", "shape": list(arrays[k].shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    hdr = json.dumps(header).encode()
    data = struct.pack("<Q", len(hdr)) + hdr + b"".join(blobs)
    return data, {"header": header, "hdr": hdr, "arrays": arrays}


def _pin(monkeypatch, data: bytes, info: dict) -> None:
    """Point the module's pins at the fake release (what the real constants are for Ostris's file)."""
    h = info["header"]
    dec = [k for k in h if k.startswith("decoder.")]
    pqc = [k for k in h if k.startswith("post_quant_conv.")]
    ranges = []
    for names in (dec, pqc):
        s, e = min(h[k]["data_offsets"][0] for k in names), max(h[k]["data_offsets"][1] for k in names)
        body = data[8 + len(info["hdr"]):]
        ranges.append({"start": s, "end": e, "sha256": hashlib.sha256(body[s:e]).hexdigest()})
    monkeypatch.setattr(SV, "HEADER_LEN", len(info["hdr"]))
    monkeypatch.setattr(SV, "HEADER_SHA256", hashlib.sha256(info["hdr"]).hexdigest())
    monkeypatch.setattr(SV, "RANGES", ranges)
    monkeypatch.setattr(SV, "FILE_SIZE", len(data))
    monkeypatch.setattr(SV, "DOWNLOAD_BYTES", sum(r["end"] - r["start"] for r in ranges) + 8 + len(info["hdr"]))


class _Resp:
    def __init__(self, b: bytes):
        self.b, self.i = b, 0

    def read(self, n: int = -1) -> bytes:
        n = len(self.b) - self.i if n < 0 else n
        out = self.b[self.i:self.i + n]
        self.i += len(out)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _serve(monkeypatch, data: bytes, calls: list, fail_after: int = 0):
    def get(start, end, timeout=60.0):
        calls.append((start, end))
        if fail_after and len(calls) == fail_after:
            raise OSError("connection reset")
        return _Resp(data[start:end])
    monkeypatch.setattr(SV, "_get", get)


@pytest.fixture
def release(monkeypatch):
    data, info = _fake_release()
    _pin(monkeypatch, data, info)
    # the fake decoder has 1 block, so the "complete decoder" floor is lowered for it
    real = SV.decoder_tensors

    def dt(meta):
        out = {}
        for k, v in meta.items():
            if k.startswith(("decoder.", "post_quant_conv.")):
                out[k] = v
        assert out
        return out
    monkeypatch.setattr(SV, "decoder_tensors", dt)
    yield data, info
    SV.decoder_tensors = real


def _decoded(folder: Path) -> np.ndarray:
    from shutter.families.zimage import weights as W
    vae = Mo.VAE(layers=1, dim=64)
    comp = W.Component(folder)
    W.load_into(vae, comp.load(list(comp.weight_map)))
    z = mx.array(np.random.default_rng(0).standard_normal((24, 4, 4)).astype(np.float32))
    return np.array(vae.decode(z.astype(mx.float16)))


def test_fetch_reads_only_the_decoder_ranges_and_converts(release, monkeypatch, tmp_path):
    data, info = release
    calls: list = []
    _serve(monkeypatch, data, calls)
    seen = []
    out = SV.fetch(tmp_path, on_progress=lambda d, t: seen.append((d, t)))
    assert SV.is_complete(tmp_path) and Path(out["dir"]) == tmp_path / SV.FOLDER
    hl = 8 + len(info["hdr"])
    # header, then exactly the two pinned ranges: the encoder bytes are never asked for
    assert calls[0] == (8, hl)
    assert calls[1:] == [(hl + r["start"], hl + r["end"]) for r in SV.RANGES]
    enc = info["header"]["encoder.conv_in.weight"]["data_offsets"]
    assert all(not (s <= hl + enc[0] < e) for s, e in calls)
    idx = json.loads((tmp_path / SV.FOLDER / "model.safetensors.index.json").read_text())
    assert not any(k.startswith(("encoder.", "quant_conv.")) for k in idx["weight_map"])
    src = json.loads((tmp_path / SV.FOLDER / "SOURCE.json").read_text())
    assert src["repo"] == SV.REPO and "Ostris" in src["credit"]
    assert "MiniMax-H3-Image Community License" in (tmp_path / SV.FOLDER / "NOTICE").read_text()
    assert seen[-1][0] == seen[-1][1] == SV.DOWNLOAD_BYTES
    assert not (tmp_path / ".vae_smooth.download").exists()
    # same weights as the stock converter writes from the same tensors
    from shutter.families.h3image.convert import write_vae
    a = info["arrays"]
    write_vae(((k, mx.array(a[k])) for k in sorted(a)), tmp_path / "ref", log=lambda *x: None)
    assert np.array_equal(_decoded(tmp_path / SV.FOLDER), _decoded(tmp_path / "ref"))


def test_fetch_resumes_and_rejects_a_bad_range(release, monkeypatch, tmp_path):
    data, info = release
    hl = 8 + len(info["hdr"])
    r0 = SV.RANGES[0]
    work = tmp_path / ".vae_smooth.download"
    work.mkdir()
    (work / "range-0.part").write_bytes(data[hl:hl + 1000])      # a stopped download
    calls: list = []
    _serve(monkeypatch, data, calls)
    SV.fetch(tmp_path)
    assert (hl + r0["start"] + 1000, hl + r0["end"]) in calls     # carried on from byte 1000
    # corrupted bytes: removed, and the error says so
    import shutil
    shutil.rmtree(tmp_path / SV.FOLDER)
    bad = bytearray(data)
    bad[hl + 10] ^= 0xFF
    _serve(monkeypatch, bytes(bad), [])
    with pytest.raises(SV.SmoothVAEError, match="checksum"):
        SV.fetch(tmp_path)
    assert not SV.is_complete(tmp_path) and not (work / "range-0.part").exists()


def test_fetch_retries_a_dropped_connection(release, monkeypatch, tmp_path):
    data, _ = release
    calls: list = []
    _serve(monkeypatch, data, calls, fail_after=2)
    monkeypatch.setattr(SV.time, "sleep", lambda s: None)
    SV.fetch(tmp_path)
    assert SV.is_complete(tmp_path) and len(calls) == 4


def test_a_different_file_on_hugging_face_is_refused(release, monkeypatch, tmp_path):
    data, info = release
    monkeypatch.setattr(SV, "HEADER_SHA256", "0" * 64)
    _serve(monkeypatch, data, [])
    with pytest.raises(SV.SmoothVAEError, match="not the expected one"):
        SV.fetch(tmp_path)


def test_from_file_matches_fetch(release, monkeypatch, tmp_path):
    data, _ = release
    f = tmp_path / "ostris.safetensors"
    f.write_bytes(data)
    SV.from_file(f, tmp_path / "a")
    _serve(monkeypatch, data, [])
    SV.fetch(tmp_path / "b")
    for p in sorted((tmp_path / "a" / SV.FOLDER).glob("*.safetensors")):
        assert p.read_bytes() == (tmp_path / "b" / SV.FOLDER / p.name).read_bytes()


def test_real_pins_are_filled_in():
    assert len(SV.HEADER_SHA256) == 64 and int(SV.HEADER_SHA256, 16) >= 0
    assert all(len(r["sha256"]) == 64 for r in SV.RANGES)
    assert SV.RANGES[0]["end"] - SV.RANGES[0]["start"] == 807_781_888    # = the stock vae/ size
    assert SV.REVISION and len(SV.REVISION) == 40


# ---- the decoder choice in requests
import test_h3image as T  # noqa: E402
from test_h3image import tiny  # noqa: E402,F401  (the tiny random H3-Image build)


@pytest.fixture(scope="module")
def model_dir(tiny, tmp_path_factory):  # noqa: F811
    import shutil
    d = tmp_path_factory.mktemp("smooth") / "m"
    shutil.copytree(tiny, d)
    # a Smooth VAE that differs from the stock one
    vae = Mo.VAE(layers=1, dim=64)
    T._randomize(vae, 9, mx.float16)
    T._write(d / "vae_smooth", dict(tree_flatten(vae.parameters())))
    (d / "vae_smooth" / "SOURCE.json").write_text("{}")
    return d


def _adapter(d, options=None):
    from shutter.adapters.h3image import H3ImageAdapter
    return H3ImageAdapter("tiny", d, dict(options or {}))


def _run(d, tmp_path, options=None, **params):
    from shutter.adapters.base import RunContext
    from shutter.types import Job, JobRequest
    req = JobRequest(model="tiny", prompt="w1 w2", width=256, height=256, seed=3, output=str(tmp_path / "o.png"),
                     params={"budget_bytes": 100 * GB, "texture_fix": False, **params})
    ctx = RunContext(models=T.Pool(), cache=None, work_dir=tmp_path, report=lambda p, s: None,
                     check_cancelled=lambda: None, memory_sample=lambda: {})
    return _adapter(d, options).run(Job(request=req), ctx)


def test_requests_pick_the_decoder_and_only_the_decode_changes(model_dir, tmp_path):
    a = _run(model_dir, tmp_path / "a")
    b = _run(model_dir, tmp_path / "b", vae="original")
    c = _run(model_dir, tmp_path / "c", options={"vae": "original"})
    assert a["vae"] == "smooth" and b["vae"] == "original" and c["vae"] == "original"
    assert a["latents_sha256"] == b["latents_sha256"] == c["latents_sha256"]
    assert Path(a["output"]).read_bytes() != Path(b["output"]).read_bytes()
    assert Path(b["output"]).read_bytes() == Path(c["output"]).read_bytes()


def test_default_falls_back_when_the_smooth_vae_is_missing(model_dir, tmp_path):
    import shutil
    d = tmp_path / "m"
    shutil.copytree(model_dir, d)
    shutil.rmtree(d / "vae_smooth")
    notes: list = []
    assert _adapter(d).vae_for({}, notes) == "original" and "not downloaded" in notes[0]
    with pytest.raises(ValueError, match="Smooth VAE is not downloaded"):
        _adapter(d).vae_for({"vae": "smooth"}, [])
    with pytest.raises(ValueError, match="unknown vae"):
        _adapter(d).vae_for({"vae": "crisp"}, [])
    # a Smooth-only install (new installs skip vae/) loads and runs
    shutil.copytree(model_dir / "vae_smooth", d / "vae_smooth")
    shutil.rmtree(d / "vae")
    assert _adapter(d).problems() == []
    assert _adapter(d).vae_for({}, []) == "smooth"
    assert _run(d, tmp_path / "s")["vae"] == "smooth"


# ---- catalog: choice, file lists, update offer, download
def _entry(tmp_path):
    files = [{"path": "README.md", "size": 4, "sha256": None},
             {"path": "h3image.json", "size": 2, "sha256": None},
             {"path": "transformer/a.safetensors", "size": 5, "sha256": None},
             {"path": "vae/model-00001.safetensors", "size": 7, "sha256": None},
             {"path": "vae/model.safetensors.index.json", "size": 3, "sha256": None}]
    vc = json.loads(json.dumps(C.H3IMAGE_VAE))
    vc["choices"]["original"]["download_bytes"] = 10
    return {"name": "Fake H3", "repo": "x/y", "folder": "FakeH3", "files": files, "size_gb": 1, "kind": "image",
            "adapter": "h3-image", "check_files": ["h3image.json", "transformer", ("vae", "vae_smooth")],
            "vae_choices": vc, "min_memory_gb": 1}


def _put(folder: Path, files, skip=()):
    for f in files:
        if f["path"].split("/")[0] in skip:
            continue
        p = folder / f["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * f["size"])


def _smooth(folder: Path, **kw):
    d = Path(folder) / SV.FOLDER
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors.index.json").write_text("{}")
    (d / "SOURCE.json").write_text("{}")
    if kw.get("on_progress"):
        kw["on_progress"](SV.DOWNLOAD_BYTES, SV.DOWNLOAD_BYTES)


def test_choice_files_and_update_offer(tmp_path):
    e = _entry(tmp_path)
    assert C.vae_choice(e, {}) == "smooth" and C.vae_choice(e, {"vae": "original"}) == "original"
    assert C.vae_choice(e, {"vae": "nope"}) == "smooth" and C.vae_choice({}, {}) is None
    assert [f["path"] for f in C.files_for_vae(e, e["files"], "smooth")] == ["README.md", "h3image.json",
                                                                              "transformer/a.safetensors"]
    assert len(C.files_for_vae(e, e["files"], "original")) == 5
    old = tmp_path / "old"                     # an install from before the Smooth VAE
    _put(old, e["files"])
    u = C.update_for(old, e, {})
    assert u["label"] == "Smooth VAE" and u["bytes"] == SV.DOWNLOAD_BYTES and u["vae"] == "smooth"
    assert C.update_for(old, e, {"vae": "original"}) is None
    assert C.is_complete(old, e) and C.complete_copy(old, e)
    rows = C.vae_rows(old, e, {})
    assert rows["selected"] == "smooth" and {c["id"]: c["installed"] for c in rows["choices"]} == {
        "smooth": False, "original": True}
    new = tmp_path / "new"                     # a new install: Smooth VAE only
    _put(new, e["files"], skip=("vae",))
    _smooth(new)
    assert C.is_complete(new, e) and C.complete_copy(new, e) and C.update_for(new, e, {}) is None
    u = C.update_for(new, e, {"vae": "original"})
    assert u["label"] == "original VAE" and u["bytes"] == 10


def test_real_entry_defaults_to_the_smooth_vae():
    e = C.CATALOG["minimax-h3-image-8bit"]
    assert e["vae_choices"]["default"] == "smooth"
    assert ("vae", "vae_smooth") in [tuple(x) if isinstance(x, (tuple, list)) else x for x in e["check_files"]]
    assert any("Ostris" in p for p in e["licence"]["points"])
    orig = sum(f["size"] for f in e["files"] if f["path"].startswith("vae/"))
    assert e["vae_choices"]["choices"]["original"]["download_bytes"] == orig
    assert abs(SV.DOWNLOAD_BYTES - orig) < 50_000_000          # same decoder size


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    from shutter.core.config import Config
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    c = Config.load()
    c.ensure_dirs()
    c.save()
    return c


def test_new_install_fetches_the_smooth_vae_instead_of_vae(cfg, tmp_path, monkeypatch):
    e = _entry(tmp_path)
    monkeypatch.setitem(C.CATALOG, "fake-h3", e)
    asked = []

    def fetch(repo, dest):                    # what snapshot_download leaves with vae/* ignored
        asked.append(repo)
        _put(Path(dest), e["files"], skip=("vae",))
    done = C.download("fake-h3", cfg, fetch=fetch, files_of=lambda r: e["files"], smooth_fetch=_smooth, poll_s=0.01)
    dest = Path(done["dir"])
    assert done["state"] == "done" and done["vae"] == "smooth" and asked == ["x/y"]
    assert SV.is_complete(dest) and not (dest / "vae").exists()
    assert C.update_for(dest, e, {}) is None


def test_installed_model_gets_just_the_smooth_vae(cfg, tmp_path, monkeypatch):
    e = _entry(tmp_path)
    monkeypatch.setitem(C.CATALOG, "fake-h3", e)
    dest = C.models_home(cfg) / e["folder"]
    _put(dest, e["files"])                   # everything from before, vae/ included
    (dest / "README.md").write_text("an older readme")    # docs from another revision do not count
    C.register(cfg, "fake-h3", dest)

    def must_not_fetch(repo, d):
        raise AssertionError("the rest of the model is there")
    seen = []
    done = C.download("fake-h3", cfg, fetch=must_not_fetch, files_of=lambda r: e["files"], smooth_fetch=_smooth,
                      on_progress=seen.append, poll_s=0.01)
    assert done["state"] == "done" and SV.is_complete(dest) and (dest / "vae").is_dir()
    assert done["total_bytes"] == SV.DOWNLOAD_BYTES and "Smooth VAE" in done["verified_detail"]
    # choosing the original again: both are here, nothing to fetch
    from shutter.core import request_options as R
    rows = R.set_vae(cfg, "fake-h3", "original")
    assert rows["selected"] == "original" and all(c["installed"] for c in rows["choices"])
    again = C.download("fake-h3", cfg, fetch=must_not_fetch, files_of=lambda r: e["files"],
                       smooth_fetch=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no")), poll_s=0.01)
    assert again["already"]


def test_set_vae_is_saved_and_survives_reset(cfg, tmp_path, monkeypatch):
    from shutter.core import request_options as R
    from shutter.core.config import Config
    with pytest.raises(R.OptionsError, match="download the model first"):
        R.set_vae(cfg, "minimax-h3-image-8bit", "original")
    cfg.models["minimax-h3-image-8bit"] = {"adapter": "h3-image", "dir": str(tmp_path / "h3"), "options": {}}
    cfg.save()
    with pytest.raises(R.OptionsError, match="one of"):
        R.set_vae(cfg, "minimax-h3-image-8bit", "crisp")
    rows = R.set_vae(cfg, "minimax-h3-image-8bit", "original")
    assert rows["selected"] == "original"
    assert Config.load(cfg.path).models["minimax-h3-image-8bit"]["options"]["vae"] == "original"
    R.reset_defaults(cfg, "minimax-h3-image-8bit", total_bytes=16 * GB)
    assert Config.load(cfg.path).models["minimax-h3-image-8bit"]["options"]["vae"] == "original"
    o = R.request_options(Config.load(cfg.path), "minimax-h3-image-8bit", total_bytes=16 * GB)
    assert o["vae"]["selected"] == "original" and [c["id"] for c in o["vae"]["choices"]] == ["smooth", "original"]


def test_switching_to_the_original_fetches_only_vae(cfg, tmp_path, monkeypatch):
    e = _entry(tmp_path)
    monkeypatch.setitem(C.CATALOG, "fake-h3", e)
    dest = C.models_home(cfg) / e["folder"]
    _put(dest, e["files"], skip=("vae",))          # a new install: Smooth VAE only
    _smooth(dest)
    C.register(cfg, "fake-h3", dest)
    from shutter.core import request_options as R
    rows = R.set_vae(cfg, "fake-h3", "original")
    assert not next(c for c in rows["choices"] if c["id"] == "original")["installed"]
    seen = {}

    def fake_hf(repo, folder, revision=None, skip=(), only=None):
        seen.update(only=only, skip=list(skip))
        _put(Path(folder), [f for f in e["files"] if f["path"] in (only or [])])
    monkeypatch.setattr(C, "_hf_download", fake_hf)
    done = C.download("fake-h3", cfg, poll_s=0.01)
    assert sorted(seen["only"]) == ["vae/model-00001.safetensors", "vae/model.safetensors.index.json"]
    assert done["state"] == "done" and done["total_bytes"] == 10 and done["vae"] == "original"
    assert SV.is_complete(dest) and C.vae_installed(dest, e, "original")
