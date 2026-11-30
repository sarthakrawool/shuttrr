"""preserve_face helpers (shutter/families/qwenimage/face.py); the Vision helper itself is mocked."""
import numpy as np
import pytest

from shutter.families.qwenimage import face as F


def _pts(n=40, seed=0):
    r = np.random.default_rng(seed)
    return r.uniform(300, 500, size=(n, 2))


def test_similarity_recovers_transform():
    src = _pts()
    th, s, t = 0.2, 1.3, np.array([12.0, -7.0])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    dst = src @ (s * R).T + t
    A, err = F.similarity(src, dst)
    assert err < 1e-6
    assert np.allclose(A[:, :2], s * R) and np.allclose(A[:, 2], t)


def test_mask_soft_and_centred():
    pts = _pts()
    m = F.ellipse_mask(800, 800, pts)
    c = pts.mean(0).astype(int)
    assert m.max() <= 1.0 and m.min() >= 0.0
    assert m[c[1], c[0]] > 0.99 and m[0, 0] < 1e-3


@pytest.mark.parametrize("mode", ["full", "detail"])
def test_preserve_identity_when_same_picture(monkeypatch, mode):
    pytest.importorskip("PIL")
    yy, xx = np.mgrid[0:400, 0:300]
    img = np.stack([xx * 0.8, yy * 0.6, (xx + yy) * 0.35], -1).astype(np.uint8)  # smooth: detail adds ~nothing
    pts = _pts(76) * 0.5
    monkeypatch.setattr(F, "detect", lambda ims: [[{"box": [0, 0, 1, 1], "points": pts}]] * 2)
    out, note = F.preserve(img, img, mode)
    assert "aligned on 76 landmarks" in note
    diff = np.abs(out.astype(int) - img.astype(int))
    assert diff.mean() < 3.0       # same picture in, nearly the same out (resampling only)


def test_preserve_skips_without_face(monkeypatch):
    img = np.zeros((64, 64, 3), np.uint8)
    monkeypatch.setattr(F, "detect", lambda ims: [[], []])
    out, note = F.preserve(img, img, "full")
    assert out is img and "skipped" in note


def test_preserve_skips_when_pose_changed(monkeypatch):
    img = np.zeros((600, 600, 3), np.uint8)
    a = _pts(76)
    b = np.random.default_rng(9).uniform(300, 500, size=(76, 2))
    monkeypatch.setattr(F, "detect", lambda ims: [[{"box": [0, 0, 1, 1], "points": a}], [{"box": [0, 0, 1, 1], "points": b}]])
    out, note = F.preserve(img, img, "detail")
    assert out is img and "moved or turned" in note


def test_bad_mode():
    with pytest.raises(ValueError):
        F.preserve(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8), "nope")


# ---- adapter: preserve_face setting and the portrait preset
from pathlib import Path  # noqa: E402

from shutter.adapters.qwenimage import (PORTRAIT_SKIN_STRENGTH, SKIN_LORA_NAME, SKIN_TRIGGER,  # noqa: E402
                                        QwenImageEditAdapter)
from shutter.types import JobRequest  # noqa: E402


def _adapter(tmp_path, skin=True, options=None):
    d = tmp_path / "build"
    (d / "lora").mkdir(parents=True)
    if skin:
        (d / "lora" / SKIN_LORA_NAME).write_bytes(b"x")
    return QwenImageEditAdapter("qwen-test", d, options or {})


def _req(**params):
    import tempfile
    ref = Path(tempfile.gettempdir()) / "qwen_face_test_ref.png"
    ref.write_bytes(b"x")
    params.setdefault("images", [str(ref)])
    return JobRequest(model="qwen-test", prompt="Put her in a cafe.", seed=7, params=params)


def test_preserve_face_values(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    a = _adapter(tmp_path)
    assert a.face_mode({}) is None
    assert a.face_mode({"preserve_face": "off"}) is None
    assert a.face_mode({"preserve_face": True}) == "full"
    assert a.face_mode({"preserve_face": "detail"}) == "detail"
    assert a.face_mode({"preset": "portrait"}) == "full"
    assert a.face_mode({"preset": "portrait", "preserve_face": "off"}) is None
    with pytest.raises(ValueError):
        a.face_mode({"preserve_face": "blurry"})
    with pytest.raises(ValueError):
        a.settings_for(_req(preserve_face="blurry"))


def test_portrait_preset_adds_skin_lora_and_trigger(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    a = _adapter(tmp_path)
    s = a.settings_for(_req(preset="portrait", speed="full"))
    assert [Path(l["path"]).name for l in s.loras] == [SKIN_LORA_NAME]
    assert s.loras[0]["strength"] == PORTRAIT_SKIN_STRENGTH
    assert s.prompt.endswith(SKIN_TRIGGER)
    s = a.settings_for(_req(preset="portrait", speed="full", skin_strength=1.0))
    assert s.loras[0]["strength"] == 1.0
    s = a.settings_for(_req(preset="portrait", speed="full", skin_lora=False))
    assert s.loras == [] and s.prompt == "Put her in a cafe."


def test_no_skin_lora_outside_portrait(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    a = _adapter(tmp_path)
    s = a.settings_for(_req(speed="full"))
    assert s.loras == [] and SKIN_TRIGGER not in s.prompt


def test_portrait_without_skin_file_notes_it(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "expanduser", lambda self: self if not str(self).startswith("~") else tmp_path / "nohome")
    a = _adapter(tmp_path, skin=False)
    s = a.settings_for(_req(preset="portrait", speed="full"))
    assert s.loras == [] and any("not installed" in n for n in s.notes)
    assert a.face_mode({"preset": "portrait"}) == "full"


def test_bad_preset(tmp_path):
    with pytest.raises(ValueError):
        _adapter(tmp_path).settings_for(_req(preset="anime"))


def test_request_options_for_qwen_edit(tmp_path, monkeypatch):
    from shutter.core import request_options as RO
    from shutter.core.config import Config
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    a = _adapter(tmp_path)
    cfg = Config(home=str(tmp_path / "home"))
    cfg.models = {"qwen-test": {"adapter": "qwen-image-edit", "dir": str(a.model_dir), "options": {}}}
    o = RO.request_options(cfg, "qwen-test", total_bytes=64 * 1024**3)
    assert o["kind"] == "image" and o["editable"] is False and o["defaults"] == {}   # no size: keeps the shape
    assert o["references"] == 3 and o["references_required"] is True
    assert o["portrait"] is True and o["portrait_default"] is False
    assert [c["id"] for c in o["preserve_face_choices"]] == ["off", "full", "detail"]
    assert o["skin_strength_default"] == PORTRAIT_SKIN_STRENGTH and o["skin_lora_installed"] is True
    cfg.models["qwen-test"]["options"] = {"default_preset": "portrait", "skin_strength": 0.8}
    o = RO.request_options(cfg, "qwen-test", total_bytes=64 * 1024**3)
    assert o["portrait_default"] is True and o["skin_strength_default"] == 0.8
    assert RO.estimate(cfg, "qwen-test", {})["seconds"] is None
