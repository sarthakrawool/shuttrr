"""Synthetic tests for the MAGI-2 full CPU reference-latent cache (no torch, no weights)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from shutter.families.magi2full.engine import ref_cache
from shutter.families.magi2full.engine.ref_cache import cached_encode


@pytest.fixture
def cache_home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.delenv("MAGI2FULL_REF_CACHE", raising=False)
    return tmp_path / "Library" / "Caches" / "Shuttrr" / "magi2-reference-v1"


def frames(seed=0, shape=(2, 4, 4, 3)):
    return np.random.default_rng(seed).integers(0, 255, size=shape, dtype=np.uint8)


def test_cached_encode_returns_identical_latent_and_reuses_it(cache_home):
    calls = []

    def encode():
        calls.append(1)
        return np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)

    data = frames()
    fp = ("weights-sha", "source-sha", "2.9", 4, "cpu")
    first = cached_encode(data, fp, encode)
    second = cached_encode(data.copy(), fp, encode)
    assert len(calls) == 1
    assert first.dtype == np.float32 and first.shape == (1, 2, 3, 4)
    assert np.array_equal(first, second)
    assert len(list(cache_home.glob("*.npz"))) == 1


def test_cached_encode_invalidates_on_fingerprint_shape_and_content(cache_home):
    calls = []

    def make(value):
        def encode():
            calls.append(value)
            return np.full((1, 2, 2, 3), value, dtype=np.float32)
        return encode

    a = cached_encode(frames(0), ("fp1",), make(1.0))
    b = cached_encode(frames(0), ("fp2",), make(2.0))
    c = cached_encode(frames(0, shape=(2, 5, 5, 3)), ("fp1",), make(3.0))
    d = cached_encode(frames(1), ("fp1",), make(4.0))
    assert len(calls) == 4
    assert a[0, 0, 0, 0] == 1.0 and b[0, 0, 0, 0] == 2.0
    assert c[0, 0, 0, 0] == 3.0 and d[0, 0, 0, 0] == 4.0


def test_cached_encode_corrupt_entry_falls_back_and_rewrites(cache_home):
    calls = []

    def encode():
        calls.append(1)
        return np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)

    data, fp = frames(3), ("fp",)
    good = cached_encode(data, fp, encode)
    (entry,) = cache_home.glob("*.npz")
    entry.write_bytes(b"not an npz")
    again = cached_encode(data, fp, encode)
    assert len(calls) == 2
    assert np.array_equal(good, again)
    # the rewritten entry is valid again
    third = cached_encode(data, fp, encode)
    assert len(calls) == 2 and np.array_equal(good, third)


def test_cached_encode_corrupt_latent_dtype_or_rank_falls_back(cache_home):
    calls = []

    def encode():
        calls.append(1)
        return np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)

    data, fp = frames(4), ("fp",)
    ref_cache.cached_encode(data, fp, encode)
    (entry,) = cache_home.glob("*.npz")
    np.savez(entry, latent=np.arange(12, dtype=np.int32).reshape(1, 1, 3, 4))
    result = cached_encode(data, fp, encode)
    assert len(calls) == 2 and result.dtype == np.float32 and result.shape == (1, 1, 3, 4)
    np.savez(entry, latent=np.arange(12, dtype=np.float32).reshape(3, 4))
    result = cached_encode(data, fp, encode)
    assert len(calls) == 3 and result.shape == (1, 1, 3, 4)


def test_cached_encode_opt_out_and_missing_fingerprint(cache_home, monkeypatch):
    calls = []

    def encode():
        calls.append(1)
        return np.zeros((1, 1, 2, 2), dtype=np.float32)

    data = frames()
    monkeypatch.setenv("MAGI2FULL_REF_CACHE", "0")
    cached_encode(data, ("fp",), encode)
    cached_encode(data, ("fp",), encode)
    assert len(calls) == 2
    assert not cache_home.exists()

    monkeypatch.delenv("MAGI2FULL_REF_CACHE")
    cached_encode(data, None, encode)
    cached_encode(data, None, encode)
    assert len(calls) == 4
    assert not cache_home.exists()


def test_cached_encode_skips_non_latent_outputs(cache_home):
    for value in (np.zeros((2, 2), dtype=np.float32), np.zeros((1, 1, 2, 2), dtype=np.float16)):
        result = cached_encode(frames(), ("fp",), lambda v=value: v)
        assert result is value
    assert not list(cache_home.glob("*.npz")) if cache_home.exists() else True


def test_cached_encode_evicts_oldest_beyond_32(cache_home):
    root = cache_home

    # Each distinct frame content makes one entry; 40 entries keep only the newest 32.
    for i in range(40):
        data = frames(shape=(1, 2, 2, 3))
        data[0, 0, 0, 0] = i
        before = set(root.glob("*.npz")) if root.exists() else set()
        cached_encode(data, ("fp",), lambda i=i: np.full((1, 1, 2, 2), float(i), dtype=np.float32))
        # give only the new entry a deterministic order (timestamps can collide)
        for path in set(root.glob("*.npz")) - before:
            os.utime(path, (i, i))
    entries = sorted(root.glob("*.npz"), key=lambda p: p.stat().st_mtime)
    assert len(entries) == 32
    # the 8 oldest (i = 0..7) were evicted; the newest (i = 39) is present and valid
    kept_calls = []
    data = frames(shape=(1, 2, 2, 3))
    data[0, 0, 0, 0] = 6
    cached_encode(data, ("fp",), lambda: (kept_calls.append(1), np.full((1, 1, 2, 2), 99.0, np.float32))[1])
    assert kept_calls == [1]  # entry 6 was evicted
    data[0, 0, 0, 0] = 39
    cached_encode(data, ("fp",), lambda: (kept_calls.append(2), np.full((1, 1, 2, 2), 100.0, np.float32))[1])
    assert kept_calls == [1]  # entry 39 is still cached


def test_cached_encode_tolerates_unwritable_cache_root(tmp_path, monkeypatch):
    blocker = tmp_path / "home"
    blocker.write_text("not a directory")
    monkeypatch.setattr(Path, "home", staticmethod(lambda: blocker))
    monkeypatch.delenv("MAGI2FULL_REF_CACHE", raising=False)
    value = np.full((1, 1, 2, 2), 7.0, dtype=np.float32)
    result = cached_encode(frames(), ("fp",), lambda: value)
    assert np.array_equal(result, value)
