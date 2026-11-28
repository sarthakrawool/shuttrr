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
