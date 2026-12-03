"""Where MAGI-2's layer weights live while a request runs.

* :class:`ResidentLayers` loads every layer once (needs ~72 GB of free memory).
* :class:`StreamedLayers` keeps ``window`` reusable slots (one layer each, ~1.9 GB) and reads the
  next layer from SSD on a background thread while the current one computes (core.stream
  SlotStreamer, F_NOCACHE so the page cache does not fill up and push other apps out).
* :class:`MixedLayers` keeps the first ``n_resident`` layers loaded and streams the rest.

All of them yield ``{name: mx.array}`` for ``layer(i)``; names are those in ``layer_XX.safetensors``.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import mlx.core as mx

from shutter.core.stream import SafetensorsIndex
from .model import LayerSource


def layer_files(model_dir: Path) -> List[Path]:
    tdir = Path(model_dir) / "transformer"
    n = json.loads((Path(model_dir) / "shuttrr.json").read_text())["arch"]["num_layers"]
    files = [tdir / f"layer_{i:02d}.safetensors" for i in range(n)]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"MAGI-2 layer files missing: {missing[:3]}")
    return files


def load_adapters(model_dir: Path) -> Dict[str, mx.array]:
    """Pre/post adapters (fp32, 250 MB), read page aligned with F_NOCACHE (mx.load would fill the page cache)."""
    from .stfile import load_nocache

    return load_nocache(str(Path(model_dir) / "transformer" / "adapters.safetensors"))


class PrefixedIndex(SafetensorsIndex):
    """One header index over many files whose tensor names repeat: names become ``L<i>/<name>``."""

    def __init__(self, files: List[Path], nocache: bool = False):
        self._prefix_of = {str(f): f"L{i}/" for i, f in enumerate(files)}
        super().__init__([str(f) for f in files], nocache=nocache)

    def _parse(self, path: str) -> None:
        sub = SafetensorsIndex([path])
        pre = self._prefix_of[path]
        for n, e in sub.entries.items():
            self.entries[pre + n] = e
        sub.close()


class ResidentLayers(LayerSource):
    def __init__(self, files: List[Path]):
        self.files = files
        self._w: Dict[int, Dict[str, mx.array]] = {}

    def load_all(self):
        for i in range(len(self.files)):
            self._get(i)

    def _get(self, i: int):
        if i not in self._w:
            w = mx.load(str(self.files[i]))
            mx.eval(list(w.values()))
            self._w[i] = w
        return self._w[i]

    @contextmanager
    def layer(self, i: int) -> Iterator[Dict[str, mx.array]]:
        yield self._get(i)

    def nbytes(self) -> int:
        return sum(f.stat().st_size for f in self.files)

    def close(self):
        self._w.clear()


_MXDT = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "U8": "uint8", "I8": "int8", "U32": "uint32",
         "I32": "int32", "U16": "uint16", "I16": "int16", "I64": "int64", "U64": "uint64", "BOOL": "bool_"}


class StreamedLayers(LayerSource):
    """Whole layer files read into reusable page-aligned MLX slabs on a background thread.

    Each read covers the full file from offset 0 into slab offset 0 (both page aligned), so F_NOCACHE really keeps
    it out of the page cache. Files must be in the aligned layout (stfile.realign), so tensor views are aligned.
    """

    def __init__(self, files: List[Path], window: int = 2, first: int = 0):
        import threading

        import numpy as np

        from .stfile import F_NOCACHE, PAGE, read_header

        self.files = [str(f) for f in files]
        self.first = first
        self.window = max(1, window)
        self.headers = []
        for f in self.files:
            base, h = read_header(f)
            h.pop("__metadata__", None)
            if base % 64:
                raise ValueError(f"{f} is not in the aligned layout; run stfile.realign")
            self.headers.append((base, h))
        self.sizes = [os.path.getsize(f) for f in self.files]
        size = max(self.sizes[first:] or [1])
        size += (-size) % PAGE
        self._slabs, self._host = [], []
        for _ in range(self.window):
            slab = mx.zeros((size,), dtype=mx.uint8)
            mx.eval(slab)
            host = np.array(slab, copy=False)
            if host.ctypes.data % PAGE:
                raise RuntimeError("MLX slab is not page aligned")
            self._slabs.append(slab)
            self._host.append(host)
        self.slot_bytes = size
        self._cond = threading.Condition()
        self._loaded: Dict[int, int] = {}  # layer -> slot
        self._busy: set = set()           # slots in use by the caller
        self._want: Optional[int] = None
        self._err: Optional[BaseException] = None
        self._closed = False
        self.read_seconds = 0.0
        self.wait_seconds = 0.0
        self.bytes_read = 0
        self._F_NOCACHE = F_NOCACHE
        self._thread = threading.Thread(target=self._reader, daemon=True, name="magi2-stream")
        self._thread.start()

    # -- reader thread -------------------------------------------------------------------
    def _read_into(self, i: int, slot: int) -> None:
        import fcntl
        import time

        t0 = time.perf_counter()
        fd = os.open(self.files[i], os.O_RDONLY)
        try:
            fcntl.fcntl(fd, self._F_NOCACHE, 1)
            mv = memoryview(self._host[slot])
            size, done = self.sizes[i], 0
            while done < size:
                n = os.preadv(fd, [mv[done:min(size, done + (1 << 30))]], done)
                if n <= 0:
                    raise EOFError(self.files[i])
                done += n
        finally:
            os.close(fd)
        with self._cond:
            self.read_seconds += time.perf_counter() - t0
            self.bytes_read += self.sizes[i]

    def _next_of(self, i: int) -> int:
        j = i + 1
        return self.first if j >= len(self.files) else j

    def _reader(self) -> None:
        while True:
            with self._cond:
                while not self._closed:
                    target = self._want
                    if target is not None and target not in self._loaded:
                        free = [s for s in range(self.window) if s not in self._busy and s not in self._loaded.values()]
                        if not free:
                            # evict a loaded-but-unused layer that is not the target
                            for lay, s in list(self._loaded.items()):
                                if s not in self._busy and lay != target:
                                    del self._loaded[lay]
                                    free = [s]
                                    break
                        if free:
                            slot = free[0]
                            self._busy.add(slot)
                            break
                    self._cond.wait()
                if self._closed:
                    return
            try:
                self._read_into(target, slot)
                err = None
            except BaseException as e:  # noqa: BLE001
                err = e
            with self._cond:
                self._busy.discard(slot)
                if err is None:
                    self._loaded[target] = slot
                else:
                    self._err = err
                self._cond.notify_all()

    # -- caller ----------------------------------------------------------------------------
    @contextmanager
    def layer(self, i: int) -> Iterator[Dict[str, mx.array]]:
        import time

        t0 = time.perf_counter()
        with self._cond:
            self._want = i
            self._cond.notify_all()
            while i not in self._loaded:
                if self._err:
                    raise RuntimeError(f"MAGI-2 layer read failed: {self._err}")
                self._cond.wait(0.5)
            slot = self._loaded[i]
            self._busy.add(slot)
            # prefetch the next layer into another slot while this one computes
            self._want = self._next_of(i)
            self._cond.notify_all()
        self.wait_seconds += time.perf_counter() - t0
        base, header = self.headers[i]
        slab = self._slabs[slot]
        views = {}
        for k, v in header.items():
            a, b = v["data_offsets"]
            views[k] = slab[base + a: base + b].view(getattr(mx, _MXDT[v["dtype"]])).reshape(v["shape"])
        try:
            yield views
        finally:
            views = None
            with self._cond:
                self._busy.discard(slot)
                self._loaded.pop(i, None)
                self._cond.notify_all()

    @property
    def resident_bytes(self) -> int:
        return self.slot_bytes * self.window

    def stats(self) -> dict:
        return {"read_s": self.read_seconds, "wait_s": self.wait_seconds, "gb_read": self.bytes_read / 2**30,
                "slot_gb": self.slot_bytes / 2**30}

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join(timeout=10)
        self._slabs, self._host = [], []


class MixedLayers(LayerSource):
    """First ``n_resident`` layers stay loaded, the rest stream (``n_resident`` = 0 -> all streamed)."""

    def __init__(self, files: List[Path], n_resident: int, window: int = 2):
        self.n_resident = max(0, min(n_resident, len(files)))
        self.res = ResidentLayers(files[: self.n_resident])
        self.stream = StreamedLayers(files, window=window, first=self.n_resident) if self.n_resident < len(files) else None

    @contextmanager
    def layer(self, i: int):
        if i < self.n_resident:
            with self.res.layer(i) as w:
                yield w
        else:
            with self.stream.layer(i) as w:
                yield w

    def stats(self) -> dict:
        return self.stream.stats() if self.stream else {"read_s": 0.0, "wait_s": 0.0, "gb_read": 0.0, "slot_gb": 0.0}

    def close(self):
        self.res.close()
        if self.stream:
            self.stream.close()
