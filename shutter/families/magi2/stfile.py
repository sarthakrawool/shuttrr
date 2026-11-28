"""Page-friendly safetensors files for SSD streaming.

macOS only keeps a read out of the page cache (F_NOCACHE) when the file offset AND the
destination buffer are page aligned. Shuttrr streams a whole layer file into a page-aligned MLX
slab in one go, so the tensors inside must land on aligned addresses too. These files:

* pad the JSON header with spaces so the data starts at a multiple of 64 bytes;
* store tensors largest-first (all sizes here are multiples of 4, the big ones of 64), so every
  tensor is at least 4-byte aligned without holes (still a valid safetensors file);
* are written with F_NOCACHE from page-aligned buffers, so writing 70 GB does not fill the page
  cache and push other apps' memory into the compressor or swap.
"""

from __future__ import annotations

import fcntl
import json
import os
import struct
import sys
from typing import Dict, Tuple

import numpy as np

F_NOCACHE = 48
PAGE = 16384
ALIGN = 64
_DT_SIZE = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I8": 1, "U32": 4, "I32": 4, "U16": 2, "I16": 2,
            "I64": 8, "U64": 8, "F8_E4M3": 1, "BOOL": 1}


def _nocache(fd: int) -> None:
    if sys.platform == "darwin":
        try:
            fcntl.fcntl(fd, F_NOCACHE, 1)
        except OSError:
            pass


def read_header(path: str) -> Tuple[int, dict]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return 8 + n, json.loads(f.read(n))


def read_whole(path: str, out: np.ndarray = None) -> np.ndarray:
    """Whole file into a page-aligned buffer with F_NOCACHE (no page cache growth)."""
    size = os.path.getsize(path)
    if out is None:
        out = _aligned_empty(size)
    fd = os.open(path, os.O_RDONLY)
    try:
        _nocache(fd)
        done = 0
        mv = memoryview(out)
        while done < size:
            n = os.preadv(fd, [mv[done:min(size, done + (1 << 30))]], done)
            if n <= 0:
                raise EOFError(path)
            done += n
    finally:
        os.close(fd)
    return out[:size]


def _aligned_empty(n: int) -> np.ndarray:
    raw = np.empty(n + PAGE, np.uint8)
    off = (-raw.ctypes.data) % PAGE
    return raw[off:off + n]


def write_aligned(path: str, tensors: Dict[str, Tuple[str, tuple, memoryview]], metadata: dict = None) -> int:
    """tensors: name -> (safetensors dtype, shape, raw bytes). Returns the file size."""
    order = sorted(tensors, key=lambda k: (-(len(tensors[k][2]) % ALIGN == 0), -len(tensors[k][2]), k))
    header, off = {}, 0
    for k in order:
        dt, shape, raw = tensors[k]
        nb = len(raw)
        assert nb == _DT_SIZE[dt] * int(np.prod(shape, dtype=np.int64)), (k, dt, shape, nb)
        header[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nb]}
        off += nb
    if metadata:
        header["__metadata__"] = {str(a): str(b) for a, b in metadata.items()}
    hj = json.dumps(header, separators=(",", ":")).encode()
    hlen = len(hj)
    hlen += (-(8 + hlen)) % ALIGN
    hj = hj + b" " * (hlen - len(hj))
    total = 8 + hlen + off
    buf = _aligned_empty(total + (-total) % PAGE)
    buf[:8] = np.frombuffer(struct.pack("<Q", hlen), np.uint8)
    buf[8:8 + hlen] = np.frombuffer(hj, np.uint8)
    base = 8 + hlen
    for k in order:
        a, b = header[k]["data_offsets"]
        buf[base + a:base + b] = np.frombuffer(tensors[k][2], np.uint8)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        _nocache(fd)
        mv = memoryview(buf)
        done = 0
        while done < total:
            done += os.write(fd, mv[done:min(total, done + (1 << 30))])
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    return total


def realign(path: str) -> bool:
    """Rewrite an existing safetensors file in the aligned layout (no-op if already aligned)."""
    base, header = read_header(path)
    meta = header.pop("__metadata__", None)
    ok = base % ALIGN == 0 and all((base + v["data_offsets"][0]) % _DT_SIZE[v["dtype"]] == 0 for v in header.values())
    if ok:
        return False
    data = read_whole(path)
    tensors = {k: (v["dtype"], tuple(v["shape"]), memoryview(data[base + v["data_offsets"][0]: base + v["data_offsets"][1]]))
               for k, v in header.items()}
    write_aligned(path, tensors, meta)
    return True


_MXDT = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "U8": "uint8", "I8": "int8", "U32": "uint32",
         "I32": "int32", "U16": "uint16", "I16": "int16", "I64": "int64", "U64": "uint64", "BOOL": "bool_"}


def _read_span(fd: int, host: np.ndarray, pos: int, fs: int, n: int, need: int, path: str) -> None:
    """Read n bytes from file offset fs into host[pos:]; fs, pos page aligned. May stop at EOF once ``need``
    bytes are in (n is rounded up to whole pages, the file need not be)."""
    mv = memoryview(host)
    done = 0
    while done < n:
        got = os.preadv(fd, [mv[pos + done:pos + min(n, done + (1 << 30))]], fs + done)
        if got <= 0:
            break  # EOF inside the last (rounded up) page
        done += got
    if done < need:
        raise EOFError(f"{path}: short read at {fs + done}")


def _runs(entries, max_gap: int = 1 << 20, max_run: int = 0):
    """Group (name, a, b) sorted by offset into runs whose gaps are <= max_gap (read through small gaps)."""
    runs, cur = [], None
    for e in entries:
        if cur is not None and e[1] - cur[2] <= max_gap and (not max_run or e[2] - cur[1] <= max_run):
            cur[0].append(e)
            cur[2] = max(cur[2], e[2])
        else:
            cur = [[e], e[1], e[2]]
            runs.append(cur)
    return runs


_MAX_SLAB = 1536 << 20


def iter_nocache(path: str, keep=None, batch_bytes: int = 0):
    """Yield {name: mx.array} for the tensors ``keep(name)`` selects, read straight into page-aligned MLX slabs.

    Every read starts on a page boundary of the file and of the slab, so F_NOCACHE keeps it out of the page cache
    (an unaligned per-tensor read would go through it). Tensors are zero-copy views of the slab when their offset
    suits their dtype (any file whose data offsets are dtype aligned; stfile layout always is), else copies.
    Works for any safetensors file, aligned layout or not; tensors ``keep`` rejects are never read (gaps over 1 MB
    are skipped). The tensors come in dicts of about ``batch_bytes`` (default and maximum 1.5 GiB; each its own
    slab, since MLX slices with int32 offsets), so a caller can also convert/drop them batch by batch."""
    import mlx.core as mx

    # MLX indexes with int32: keep every slab under 2 GiB (the Wan VAE decoder alone is 2.1 GB)
    batch_bytes = min(batch_bytes or _MAX_SLAB, _MAX_SLAB)
    base, header = read_header(path)
    header.pop("__metadata__", None)
    ents = sorted(((k, base + v["data_offsets"][0], base + v["data_offsets"][1]) for k, v in header.items()
                   if keep is None or keep(k)), key=lambda e: e[1])
    if not ents:
        return
    runs = _runs(ents, max_run=batch_bytes)
    batches, cur, cur_b = [], [], 0
    for r in runs:
        nb = r[2] - r[1]
        if cur and batch_bytes and cur_b + nb > batch_bytes:
            batches.append(cur)
            cur, cur_b = [], 0
        cur.append(r)
        cur_b += nb
    batches.append(cur)
    fd = os.open(path, os.O_RDONLY)
    try:
        _nocache(fd)
        for runs in batches:
            spans, total = [], 0
            for r in runs:
                fs = r[1] - r[1] % PAGE
                fe = r[2] + (-r[2]) % PAGE
                if fe - fs >= 2**31:
                    raise ValueError(f"{path}: a tensor over 2 GiB cannot be one MLX slab view")
                spans.append((r, fs, total))
                total += fe - fs
            slab = mx.zeros((total,), dtype=mx.uint8)
            mx.eval(slab)
            host = np.array(slab, copy=False)
            if host.ctypes.data % PAGE:
                raise RuntimeError("MLX slab is not page aligned")
            out = {}
            for r, fs, pos in spans:
                _read_span(fd, host, pos, fs, (r[2] + (-r[2]) % PAGE) - fs, r[2] - fs, path)
                for k, a, b in r[0]:
                    v = header[k]
                    dt = getattr(mx, _MXDT[v["dtype"]])
                    off = pos + a - fs
                    if off % _DT_SIZE[v["dtype"]] == 0:
                        out[k] = slab[off:off + (b - a)].view(dt).reshape(v["shape"])
                    else:  # unaligned tensor: copy out
                        out[k] = mx.array(host[off:off + (b - a)].copy()).view(dt).reshape(v["shape"])
            del host, slab
            yield out
    finally:
        os.close(fd)


def load_nocache(path: str, keep=None) -> dict:
    """All selected tensors of a safetensors file (see iter_nocache), one slab, no page cache growth."""
    out = {}
    for part in iter_nocache(path, keep):
        out.update(part)
    return out


def read_rows_nocache(path: str, tensor: str, rows) -> np.ndarray:
    """Rows of a 2-D tensor (e.g. token embeddings) without filling the page cache: each row is read as the
    page-aligned span that covers it, into a page-aligned buffer, with F_NOCACHE. Returns raw bytes [n, row_bytes]."""
    base, header = read_header(path)
    info = header[tensor]
    row = int(np.prod(info["shape"][1:])) * _DT_SIZE[info["dtype"]]
    start = base + info["data_offsets"][0]
    span_max = row + 2 * PAGE
    buf = _aligned_empty(span_max + (-span_max) % PAGE)
    out = np.empty((len(rows), row), np.uint8)
    fd = os.open(path, os.O_RDONLY)
    try:
        _nocache(fd)
        for j, t in enumerate(rows):
            a = start + int(t) * row
            fs = a - a % PAGE
            e = a + row
            n = (e + (-e) % PAGE) - fs
            _read_span(fd, buf, 0, fs, n, e - fs, path)
            out[j] = buf[a - fs:a - fs + row]
    finally:
        os.close(fd)
    return out


if __name__ == "__main__":
    import glob
    import time

    for pat in sys.argv[1:]:
        for f in sorted(glob.glob(pat)):
            t = time.time()
            changed = realign(f)
            print(f, "realigned" if changed else "already aligned", round(time.time() - t, 2), flush=True)


def drop_cache(paths) -> int:
    """Evict these files' pages from the page cache (mmap + msync MS_INVALIDATE; no root needed). Returns bytes."""
    import ctypes
    import mmap as _mm

    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    done = 0
    for p in paths:
        size = os.path.getsize(p)
        if not size:
            continue
        fd = os.open(p, os.O_RDONLY)
        try:
            addr = libc.mmap(None, size, _mm.PROT_READ, _mm.MAP_SHARED, fd, 0)
            if addr and addr != ctypes.c_void_p(-1).value:
                if libc.msync(addr, size, 2) == 0:  # MS_INVALIDATE
                    done += size
                libc.munmap(addr, size)
        finally:
            os.close(fd)
    return done
