"""Checks for the captured torch reference goldens.

The goldens are ~840 MiB and live outside the normal test path, so everything here is
skipped when the capture has not been run. They are checked against the manifest rather
than against weights: the test only needs numpy, no torch and no MLX.

Run with the repo venv:

    .venv/bin/python -m pytest tests/ideogram4mlx/test_goldens.py -q
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

RUN = Path(__file__).resolve().parent / "goldens" / "ref2_704x1280_seed1234"
MANIFEST_PATH = RUN / "manifest.json"
LATENT_NORM_PATH = (
    Path(__file__).resolve().parents[2]
    / "shutter"
    / "families"
    / "ideogram"
    / "vendor"
    / "ideogram4"
    / "latent_norm.py"
)

pytestmark = pytest.mark.skipif(
    not MANIFEST_PATH.is_file(),
    reason="torch reference goldens are not present",
)

TEXT_TOKENS = 44
REF_TOKENS = 3056
IMAGE_TOKENS = 3520
COND_LEN = TEXT_TOKENS + REF_TOKENS
SEQ_LEN = COND_LEN + IMAGE_TOKENS
GRID_H = 80
GRID_W = 44
IMAGE_POSITION_OFFSET = 65536


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text())


def load(name: str) -> np.ndarray:
    """Load an array from the run's ``arrays/`` folder."""
    return np.load(RUN / "arrays" / name)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    data = np.ascontiguousarray(array, dtype=np.float32).tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def as_bf16_bits(array: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (round-to-nearest-even) and widen back to float32."""
    bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32).copy()
    lower = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lower
    rounded &= np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def latent_norm() -> tuple[np.ndarray, np.ndarray]:
    """Read LATENT_SHIFT/LATENT_SCALE from the vendored source without importing torch."""
    tree = ast.parse(LATENT_NORM_PATH.read_text())
    values: dict[str, np.ndarray] = {}
    for node in tree.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        if node.target.id not in ("LATENT_SHIFT", "LATENT_SCALE"):
            continue
        raw = ast.literal_eval(node.value)
        values[node.target.id] = np.asarray(raw, dtype=np.float32)
    shift, scale = values["LATENT_SHIFT"], values["LATENT_SCALE"]
    assert shift.shape == (128,) and scale.shape == (128,)
    # The stored layout is (2, 2, 32); the math wants (32, 2, 2).
    return (
        shift.reshape(2, 2, 32).transpose(2, 0, 1),
        scale.reshape(2, 2, 32).transpose(2, 0, 1),
    )


# ---------------------------------------------------------------------------
# manifest and files
# ---------------------------------------------------------------------------


def test_manifest_metadata(manifest: dict[str, Any]) -> None:
    assert manifest["format"] == "ideogram4mlx-goldens-1"
    assert manifest["device"] == "mps"
    assert manifest["dtype"] == "bfloat16"
    assert manifest["prompt"].strip()
    assert manifest["width"] == 704 and manifest["height"] == 1280
    assert manifest["seed"] == 1234
    assert manifest["num_steps"] == 12
    assert manifest["sampler"] == {
        "preset": "V4_6_TURBO_12",
        "mu": 1.25,
        "std": 2.25,
        "alpha": 0.25,
    }
    assert manifest["taps"] == [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]
    assert len(manifest["taps"]) * 4096 == 53248
    assert manifest["indicators"] == {
        "padding": -1,
        "output_image": 2,
        "llm_token": 3,
        "reference_latent": 5,
        "image_position_offset": IMAGE_POSITION_OFFSET,
    }
    # Two references: the assistant generation prompt is not appended.
    assert manifest["add_generation_prompt"] is False
    assert len(manifest["references"]) == 2
    assert manifest["chat_template"] == "<|im_start|>user\\n{prompt}<|im_end|>\\n"


def test_manifest_counts(manifest: dict[str, Any]) -> None:
    counts = manifest["counts"]
    assert counts["text_tokens"] == TEXT_TOKENS
    assert counts["ref_tokens"] == REF_TOKENS
    assert counts["image_tokens"] == IMAGE_TOKENS
    assert counts["cond_len"] == COND_LEN
    assert counts["seq_len"] == SEQ_LEN
    assert counts["grid_h"] == GRID_H
    assert counts["grid_w"] == GRID_W
    assert counts["block_dumps"] == [0, 16, 33]
    assert GRID_H * GRID_W == IMAGE_TOKENS
    assert manifest["height"] // 16 == GRID_H
    assert manifest["width"] // 16 == GRID_W


def test_reference_metadata(manifest: dict[str, Any]) -> None:
    for ref in manifest["references"]:
        width, height = ref["snapped_size"]
        grid_h, grid_w = ref["token_grid"]
        assert width % 32 == 0 and height % 32 == 0
        assert grid_h * 32 == height
        assert grid_w * 32 == width
        assert ref["bytes"] > 0
        assert len(ref["sha256"]) == 64
    assert manifest["references"][0]["token_grid"] == [32, 64]
    assert manifest["references"][1]["token_grid"] == [36, 28]
    assert sum(
        ref["token_grid"][0] * ref["token_grid"][1]
        for ref in manifest["references"]
    ) == REF_TOKENS


def test_file_inventory_and_hashes(manifest: dict[str, Any]) -> None:
    files = manifest["files"]
    assert len(files) == 73
    assert manifest["total_bytes"] == sum(entry["bytes"] for entry in files.values())

    on_disk = {
        path.relative_to(RUN).as_posix()
        for path in RUN.rglob("*")
        if path.is_file() and path != MANIFEST_PATH
    }
    assert on_disk == set(files)

    for name, entry in files.items():
        path = RUN / name
        assert path.stat().st_size == entry["bytes"], name
        assert sha256_file(path) == entry["sha256"], name
        if name.endswith(".npy"):
            array = np.load(path, mmap_mode="r")
            assert list(array.shape) == entry["shape"], name
            assert array.dtype.name == entry["dtype"], name


# ---------------------------------------------------------------------------
# schedule and sampler
# ---------------------------------------------------------------------------


def test_schedule(manifest: dict[str, Any]) -> None:
    schedule = np.asarray(manifest["schedule"], dtype=np.float64)
    assert schedule.shape == (manifest["num_steps"] + 1,)
    assert np.all(np.diff(schedule) < 0)

    logsnr_min, logsnr_max = -15.0, 18.0
    assert schedule[0] == pytest.approx(1.0 / (1.0 + math.exp(0.5 * logsnr_min)))
    assert schedule[-1] == pytest.approx(1.0 / (1.0 + math.exp(0.5 * logsnr_max)))
    assert schedule[0] == pytest.approx(0.999447226524353)
    assert schedule[-1] == pytest.approx(0.00012339458044152707)

    mean = manifest["sampler"]["mu"] + manifest["sampler"]["alpha"] * math.log(
        (manifest["width"] * manifest["height"]) / (512 * 512)
    )
    x = np.linspace(0.0, 1.0, manifest["num_steps"] + 1, dtype=np.float32).astype(
        np.float64
    )
    from statistics import NormalDist

    z = np.empty_like(x)
    for index, value in enumerate(x):
        if value == 0.0:
            z[index] = -np.inf
        elif value == 1.0:
            z[index] = np.inf
        else:
            z[index] = NormalDist().inv_cdf(float(value))
    y = mean + manifest["sampler"]["std"] * z
    expected = 1.0 - 1.0 / (1.0 + np.exp(-y))
    expected = np.clip(
        expected, 1.0 / (1.0 + math.exp(9.0)), 1.0 / (1.0 + math.exp(-7.5))
    )
    np.testing.assert_allclose(schedule, expected, rtol=0, atol=1e-7)


def test_step_chain_and_euler(manifest: dict[str, Any]) -> None:
    schedule = np.asarray(manifest["schedule"], dtype=np.float64)
    steps = manifest["num_steps"]
    assert len(manifest["step_meta"]) == steps

    z0 = load("z0.npy")
    first = load("step_00_z_in.npy")
    np.testing.assert_array_equal(z0, first)
    assert z0.shape == (IMAGE_TOKENS, 128)
    assert z0.dtype == np.float32

    previous: np.ndarray | None = None
    for index, meta in enumerate(manifest["step_meta"]):
        assert meta["index"] == index
        assert meta["seconds"] > 0
        assert meta["t"] == schedule[steps - index]
        assert meta["s"] == schedule[steps - 1 - index]
        assert meta["s"] > meta["t"]

        z_in = load(f"step_{index:02d}_z_in.npy")
        velocity = load(f"step_{index:02d}_v.npy")
        z_out = load(f"step_{index:02d}_z_out.npy")
        assert z_in.shape == velocity.shape == z_out.shape == (IMAGE_TOKENS, 128)
        assert z_in.dtype == velocity.dtype == z_out.dtype == np.float32
        if previous is not None:
            np.testing.assert_array_equal(previous, z_in)

        updated = (
            z_in + velocity * np.float32(meta["s"] - meta["t"])
        ).astype(np.float32)
        np.testing.assert_array_equal(updated, z_out)
        previous = z_out

    np.testing.assert_array_equal(load("z_final.npy"), previous)


# ---------------------------------------------------------------------------
# shapes, packed layout and positions
# ---------------------------------------------------------------------------


def test_array_shapes(manifest: dict[str, Any]) -> None:
    expected: dict[str, tuple[tuple[int, ...], str]] = {
        "z0.npy": ((IMAGE_TOKENS, 128), "float32"),
        "z_final.npy": ((IMAGE_TOKENS, 128), "float32"),
        "text_token_ids.npy": ((TEXT_TOKENS,), "int32"),
        "text_features.npy": ((TEXT_TOKENS, 53248), "float32"),
        "text_llm_normed.npy": ((TEXT_TOKENS, 53248), "float32"),
        "text_llm_projected.npy": ((TEXT_TOKENS, 4608), "float32"),
        "ref_tokens.npy": ((REF_TOKENS, 512), "float32"),
        "packed_token_ids.npy": ((SEQ_LEN,), "int32"),
        "packed_position_ids.npy": ((SEQ_LEN, 3), "int32"),
        "packed_segment_ids.npy": ((SEQ_LEN,), "int32"),
        "packed_indicator.npy": ((SEQ_LEN,), "int32"),
        "packed_ref_latents.npy": ((REF_TOKENS, 512), "float32"),
        "ref_position_ids.npy": ((REF_TOKENS, 3), "int32"),
        "rope_cos.npy": ((SEQ_LEN, 256), "float32"),
        "rope_sin.npy": ((SEQ_LEN, 256), "float32"),
        "t_embedding.npy": ((4608,), "float32"),
        "adaln_mod.npy": ((1, 18432), "float32"),
        "adaln_input.npy": ((1, 512), "float32"),
        "predecode_z.npy": ((IMAGE_TOKENS, 128), "float32"),
        "decoder_in.npy": ((32, 160, 88), "float32"),
        "decoder_out.npy": ((3, 1280, 704), "float32"),
        "output.npy": ((1280, 704, 3), "uint8"),
    }
    for block in manifest["counts"]["block_dumps"]:
        for side in ("in", "out"):
            expected[f"block_{block:02d}_{side}.npy"] = (
                (1, SEQ_LEN, 4608),
                "float32",
            )
    for name, (shape, dtype) in expected.items():
        array = load(name)
        assert array.shape == shape, name
        assert array.dtype.name == dtype, name


def test_packed_layout() -> None:
    indicator = load("packed_indicator.npy")
    segment = load("packed_segment_ids.npy")
    positions = load("packed_position_ids.npy")
    tokens = load("packed_token_ids.npy")

    values, counts = np.unique(indicator, return_counts=True)
    assert dict(zip(values.tolist(), counts.tolist())) == {
        2: IMAGE_TOKENS,
        3: TEXT_TOKENS,
        5: REF_TOKENS,
    }
    assert np.all(segment == 1)

    np.testing.assert_array_equal(tokens[:TEXT_TOKENS], load("text_token_ids.npy"))
    assert np.all(tokens[TEXT_TOKENS:] == 0)

    # Text is (i, i, i).
    expected_text = np.repeat(np.arange(TEXT_TOKENS, dtype=np.int32)[:, None], 3, 1)
    np.testing.assert_array_equal(positions[:TEXT_TOKENS], expected_text)
    assert np.all(positions[TEXT_TOKENS:] >= TEXT_TOKENS)

    # The output image is (0, h, w) + 65536 in row-major order.
    image_positions = positions[COND_LEN:]
    expected_image = np.stack(
        [
            np.zeros(IMAGE_TOKENS, dtype=np.int32),
            np.repeat(np.arange(GRID_H, dtype=np.int32), GRID_W),
            np.tile(np.arange(GRID_W, dtype=np.int32), GRID_H),
        ],
        axis=1,
    )
    expected_image[:, 0] += IMAGE_POSITION_OFFSET
    expected_image[:, 1:] += IMAGE_POSITION_OFFSET
    np.testing.assert_array_equal(image_positions, expected_image)


def test_reference_positions() -> None:
    grids = json.loads((RUN / "arrays" / "ref_grids.json").read_text())
    assert grids == [[32, 64], [36, 28]]
    positions = load("ref_position_ids.npy")
    assert positions.min(axis=0).tolist() == [TEXT_TOKENS] * 3
    second_start = TEXT_TOKENS + 1 + max(32, 64)
    assert positions.max(axis=0).tolist() == [
        second_start,
        second_start + 36 - 1,
        second_start + 28 - 1,
    ]

    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        h_idx = np.repeat(np.arange(grid_h, dtype=np.int32), grid_w)
        w_idx = np.tile(np.arange(grid_w, dtype=np.int32), grid_h)
        block = np.stack([np.zeros_like(h_idx), h_idx, w_idx], axis=1) + offset
        blocks.append(block)
        next_start = offset + max(grid_h, grid_w)
    expected = np.concatenate(blocks) - int(np.min(np.concatenate(blocks))) + TEXT_TOKENS
    np.testing.assert_array_equal(positions, expected)
    assert expected[0].tolist() == [TEXT_TOKENS] * 3
    assert expected[32 * 64].tolist() == [TEXT_TOKENS + 65] * 3


def test_reference_tokens_match_packed() -> None:
    tokens = load("ref_tokens.npy")
    np.testing.assert_array_equal(load("packed_ref_latents.npy"), tokens)
    assert np.any(tokens != 0)


# ---------------------------------------------------------------------------
# text and RoPE
# ---------------------------------------------------------------------------


def test_text_tensors() -> None:
    features = load("text_features.npy")
    normed = load("text_llm_normed.npy")
    projected = load("text_llm_projected.npy")
    assert np.isfinite(features).all()
    assert np.isfinite(normed).all()
    assert np.isfinite(projected).all()
    # The norm and projection change the values; this catches a mixed-up dump.
    assert not np.array_equal(features, normed)
    assert not np.array_equal(normed, projected)
    assert np.abs(features).max() > 0
    assert np.abs(projected).max() > 0


def test_rope_duplicate_halves_and_norm() -> None:
    cos = load("rope_cos.npy")
    sin = load("rope_sin.npy")
    np.testing.assert_array_equal(cos[:, :128], cos[:, 128:])
    np.testing.assert_array_equal(sin[:, :128], sin[:, 128:])
    np.testing.assert_allclose(
        cos.astype(np.float64) ** 2 + sin.astype(np.float64) ** 2,
        1.0,
        rtol=0,
        atol=1e-6,
    )
    # Position (0, 0, 0) is cos 1, sin 0.
    np.testing.assert_array_equal(cos[0], np.ones(256, dtype=np.float32))
    np.testing.assert_array_equal(sin[0], np.zeros(256, dtype=np.float32))


# ---------------------------------------------------------------------------
# reference and decoder reconstruction
# ---------------------------------------------------------------------------


def test_reference_tokens_reconstruct_from_moments() -> None:
    grids = json.loads((RUN / "arrays" / "ref_grids.json").read_text())
    shift, scale = latent_norm()
    tokens = load("ref_tokens.npy")
    offset = 0
    for index, (grid_h, grid_w) in enumerate(grids):
        moments = load(f"ref_{index:02d}_moments.npy")
        latent_h, latent_w = grid_h * 4, grid_w * 4
        assert moments.shape == (64, latent_h, latent_w)

        moments = moments[:32].astype(np.float32)
        shift_tiled = np.tile(shift, (1, latent_h // 2, latent_w // 2))
        scale_tiled = np.tile(scale, (1, latent_h // 2, latent_w // 2))
        normalised = (moments - shift_tiled) / scale_tiled
        reconstructed = (
            normalised.reshape(32, grid_h, 4, grid_w, 4)
            .transpose(1, 3, 2, 4, 0)
            .reshape(grid_h * grid_w, 512)
        )
        count = grid_h * grid_w
        np.testing.assert_array_equal(
            reconstructed, tokens[offset : offset + count]
        )
        offset += count
    assert offset == REF_TOKENS


def test_decoder_mapping() -> None:
    shift, scale = latent_norm()
    z = load("predecode_z.npy")
    decoder_in = load("decoder_in.npy")
    assert z.shape == (IMAGE_TOKENS, 128)

    def tiles(stat: np.ndarray) -> np.ndarray:
        return (
            np.tile(stat.reshape(32, 2, 2), (1, GRID_H, GRID_W))
            .reshape(32, GRID_H, 2, GRID_W, 2)
            .transpose(1, 3, 2, 4, 0)
        )

    denormalised = z.reshape(GRID_H, GRID_W, 2, 2, 32) * tiles(scale) + tiles(shift)
    reconstructed = (
        denormalised.transpose(4, 0, 2, 1, 3)
        .reshape(32, GRID_H * 2, GRID_W * 2)
    )
    # decoder_in is the bf16 decoder input, widened to fp32 by the capture.
    np.testing.assert_array_equal(as_bf16_bits(reconstructed), decoder_in)


def test_output_uint8_conversion() -> None:
    decoded = load("decoder_out.npy")
    output = load("output.npy")
    assert np.isfinite(decoded).all()
    converted = (
        np.rint((np.clip(decoded, -1.0, 1.0) + 1.0) * 127.5)
        .astype(np.uint8)
        .transpose(1, 2, 0)
    )
    np.testing.assert_array_equal(converted, output)


# ---------------------------------------------------------------------------
# block dumps and summaries
# ---------------------------------------------------------------------------


def test_block_summaries(manifest: dict[str, Any]) -> None:
    summaries = json.loads((RUN / "arrays" / "block_summaries.json").read_text())
    entries = summaries["entries"]
    assert len(entries) == 408
    assert "output-image token rows" in summaries["note"]

    seen = set()
    for entry in entries:
        step, block = entry["step"], entry["block"]
        assert 0 <= step < manifest["num_steps"]
        assert 0 <= block < 34
        assert (step, block) not in seen
        seen.add((step, block))
        for side in ("in", "out"):
            stats = entry[side]
            assert stats["shape"] == [1, IMAGE_TOKENS, 4608]
            assert len(stats["checksum"]) == 16
            assert len(stats["sample"]) == 8
            assert np.isfinite(stats["sample"]).all()
            assert stats["absmax"] == max(abs(stats["min"]), abs(stats["max"]))
            count = float(np.prod(stats["shape"]))
            assert stats["l2"] == pytest.approx(
                math.sqrt(stats["sumsq"]), rel=1e-5, abs=1e-4
            )
            assert stats["sum"] == pytest.approx(
                stats["mean"] * count, rel=1e-5, abs=1e-2
            )
            assert stats["std"] == pytest.approx(
                math.sqrt(max(stats["sumsq"] / count - stats["mean"] ** 2, 0.0)),
                rel=1e-5,
                abs=1e-6,
            )
    assert seen == {(step, block) for step in range(12) for block in range(34)}


def test_block_dumps_match_summaries(manifest: dict[str, Any]) -> None:
    summaries = json.loads((RUN / "arrays" / "block_summaries.json").read_text())
    entries = {(entry["step"], entry["block"]): entry for entry in summaries["entries"]}
    # The capture dumps the first/middle/last block only at step 0; every other block
    # and step is covered by the compact summaries.
    for block in manifest["counts"]["block_dumps"]:
        entry = entries[(0, block)]
        for side in ("in", "out"):
            array = load(f"block_{block:02d}_{side}.npy")
            assert array.shape == (1, SEQ_LEN, 4608)
            image_rows = array[:, COND_LEN:, :]
            assert entry[side]["checksum"] == sha256_array(image_rows)

            flat = image_rows.reshape(-1)
            sample = flat[:: max(1, flat.size // 8)][:8]
            np.testing.assert_array_equal(
                sample, np.asarray(entry[side]["sample"], dtype=np.float32)
            )
