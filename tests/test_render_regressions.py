import json
from types import SimpleNamespace

import numpy as np
import pytest

from shutter.types import JobRequest
from shutter.adapters.ideogram4mlx import Ideogram4MLXAdapter, _crop_to_request


@pytest.mark.parametrize("w,h", [(960, 540), (1600, 900), (900, 506), (960, 678), (640, 962)])
def test_grid_preserves_requested_frame(tmp_path, w, h):
    adapter = Ideogram4MLXAdapter("ideogram", tmp_path)
    s = adapter.settings_for(JobRequest("ideogram", width=w, height=h))
    assert s.width % 16 == s.height % 16 == 0
    assert w <= s.width < w + 16 and h <= s.height < h + 16
    image = np.zeros((s.height, s.width, 3), dtype=np.uint8)
    assert _crop_to_request(image, s.original_size).shape == (h, w, 3)


def test_no_relabeling_quantized_stack(tmp_path):
    from shutter.families.fasth3.pipeline import FastH3Pipeline
    p = FastH3Pipeline.__new__(FastH3Pipeline)
    p.dir = tmp_path
    (tmp_path / "transformer").mkdir()
    index = tmp_path / "transformer/model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {"quantization": {"bits": 4}}}))
    with pytest.raises(ValueError, match="4-bit"):
        p.use_stream_precision("8-bit")


def test_h3_warm_measurement_cannot_erase_cold_cost(tmp_path, monkeypatch):
    from shutter.adapters.h3image import H3ImageAdapter, M
    a = H3ImageAdapter("h3", tmp_path)
    monkeypatch.setattr(M, "measured_for", lambda *args: {"peak_bytes": 1})
    assert a.rung_estimates(JobRequest("h3", width=1024, height=1024))["resident"].peak > 20 * 2**30


def test_proactive_eviction_preserves_active_weights():
    from shutter.core.engine import Engine
    engine = Engine.__new__(Engine)
    entries = [dict(key=k, pinned=k=="pin", held=k=="held", in_use=k=="running")
               for k in ("active", "pin", "held", "running", "stale")]
    released = []
    engine.pool = SimpleNamespace(stats=lambda: {"entries": entries}, release=released.append)
    engine._free_unneeded(["active"], "model/", preserve_held=True)
    assert released == ["stale"]


def test_native_four_bit_overrides_optional_bf16(tmp_path):
    from shutter.families.fasth3.pipeline import FastH3Pipeline
    p = FastH3Pipeline.__new__(FastH3Pipeline)
    p.dir, p.has_q4, p.dit_c = tmp_path, False, object()
    p.stream_precision, p.stream_c = "bf16", object()
    (tmp_path / "transformer").mkdir()
    index = tmp_path / "transformer/model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {"quantization": {"bits": 4}}}))
    p.use_stream_precision("4-bit")
    assert p.stream_precision == "4-bit" and p.stream_c is p.dit_c
