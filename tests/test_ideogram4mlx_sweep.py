"""Pure host-side tests for the sweep's byte-identity gate."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from scripts import ideogram4mlx_sweep as sweep
from scripts.ideogram4mlx_sweep import byte_identical


def test_byte_identity_checks_shape_dtype_and_contiguous_payload():
    base = np.arange(24, dtype=np.uint8).reshape(4, 6)
    same = np.asfortranarray(base)

    assert byte_identical(base, same)
    assert not byte_identical(base, base.astype(np.int16))
    assert not byte_identical(base, base[:, :-1])
    changed = base.copy()
    changed[0, 0] += 1
    assert not byte_identical(base, changed)


def test_golden_reference_loading_applies_exif_orientation(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / "oriented.png"
    image = Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8))
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "prompt": "portrait",
        "references": [{"path": str(path)}],
    }))

    prompt, references, _ = sweep.load_prompt_and_refs(tmp_path)

    assert prompt == "portrait"
    assert references[0].shape == (3, 2, 3)
    assert references[0].dtype == np.uint8


def test_pipeline_rung_pass_is_uint8_byte_identity_to_resident(monkeypatch, tmp_path):
    module_name = "shutter.families.ideogram4mlx.pipeline"
    resident = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    changed = resident.copy()
    changed[0, 0, 0] += 1
    outputs = {
        rung: resident.copy()
        for rung in sweep.RUNG_IDS
    }
    outputs["split"] = resident.astype(np.float32)
    outputs["stream_tight"] = changed

    class FakePipeline:
        def __init__(self, *, build, rung):
            self.rung = rung

        def run(self, prompt, *, height=None, width=None, references=(), seed=0, steps=12, rung=None):
            return [outputs[rung]]

        def close(self):
            pass

    module = types.ModuleType(module_name)
    module.Pipeline = FakePipeline
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(sweep.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(sweep, "reset_peak", lambda: None)
    monkeypatch.setattr(sweep, "peak_bytes", lambda: 123)
    monkeypatch.setattr(sweep, "save_png", lambda image, path: None)

    report = sweep._run_pipeline(
        object(), "prompt", [], np.zeros((1, 2, 3), dtype=np.float32), 2, 3, 1,
        {"schedule": np.asarray([0.0, 1.0]), "output": resident},
        Path(tmp_path), {},
    )

    assert report["identity"]["all_identical_to_resident"] is False
    assert report["resident"]["pass"] is True
    assert report["split"]["valid_uint8_image"] is False
    assert report["split"]["pass"] is False
    assert report["stream_tight"]["byte_identical_to_resident"] is False
    assert report["stream_tight"]["pass"] is False
