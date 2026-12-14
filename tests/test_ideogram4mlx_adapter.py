"""Integration-side request handling for the native Ideogram 4.6 MLX adapter."""

from __future__ import annotations

import numpy as np
import pytest

from shutter.adapters.ideogram4mlx import (
    VAE_DECODE_EXTRA_BYTES,
    VAE_ENCODE_EXTRA_BYTES,
    Ideogram4MLXAdapter,
    _load_references,
    reference_paths,
)
from shutter.types import JobRequest


def _adapter(tmp_path):
    return Ideogram4MLXAdapter("ideogram-test", tmp_path / "build")


def test_cfg_free_requests_accept_zero_guidance_and_reject_cfg(tmp_path):
    adapter = _adapter(tmp_path)

    assert adapter.settings_for(JobRequest("ideogram-test", guidance=0.0)).steps == 12
    assert adapter.settings_for(
        JobRequest("ideogram-test", params={"guidance": "0"})
    ).steps == 12
    with pytest.raises(ValueError, match="without classifier-free guidance"):
        adapter.settings_for(JobRequest("ideogram-test", guidance=3.5))
    with pytest.raises(ValueError, match="negative_prompt is not supported"):
        adapter.settings_for(JobRequest("ideogram-test", negative_prompt="blur"))


def test_reference_paths_are_numerically_ordered_and_deduplicated(tmp_path):
    paths = [tmp_path / f"ref{i}.png" for i in range(1, 5)]
    for path in paths:
        path.touch()
    request = JobRequest(
        "ideogram-test",
        inputs={"image_10": str(paths[2]), "image_2": str(paths[1]), "image": str(paths[0])},
        params={"images": [str(paths[3]), str(paths[0])]},
    )

    assert reference_paths(request) == [str(path) for path in paths]


def test_reference_loading_applies_exif_orientation(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / "oriented.png"
    pixels = np.zeros((2, 3, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)

    loaded = _load_references([str(path)])

    assert loaded[0].shape == (3, 2, 3)
    assert loaded[0].dtype == np.uint8


def test_vae_memory_parts_include_quantization_convolutions(tmp_path, monkeypatch):
    from shutter.families.ideogram4mlx.weights import Build

    build = tmp_path / "build"
    build.mkdir()
    rows = {
        "vae_encoder": {"total": 68_851_712},
        "vae": {"total": 99_240_518},
    }
    monkeypatch.setattr(Build, "parts", lambda self: rows)

    parts = Ideogram4MLXAdapter("ideogram-test", build).parts()

    assert parts["vae_enc"] == rows["vae_encoder"]["total"] + VAE_ENCODE_EXTRA_BYTES
    assert parts["vae_dec"] == rows["vae"]["total"] + VAE_DECODE_EXTRA_BYTES
