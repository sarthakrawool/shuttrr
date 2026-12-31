"""Local exact cache for deterministic CPU reference encoding only."""
import hashlib
import os
from pathlib import Path
import tempfile
import numpy as np

def cached_encode(frames, fingerprint, encode):
    if not fingerprint or os.getenv("MAGI2FULL_REF_CACHE") == "0":
        return encode()
    root = Path.home() / "Library/Caches/Shuttrr/magi2-reference-v1"
    h = hashlib.sha256(repr((fingerprint, frames.shape, frames.dtype.str)).encode())
    h.update(memoryview(np.ascontiguousarray(frames)).cast('B'))
    path = root / (h.hexdigest() + '.npz')
    try:
        with np.load(path, allow_pickle=False) as entry:
            value = entry["latent"]
            if value.dtype == np.float32 and value.ndim == 4:
                return value
    except Exception:
        pass
    value = encode()
    if value.dtype != np.float32 or value.ndim != 4:
        return value
    tmp = None
    try:
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
            tmp = Path(f.name)
            np.savez(f, latent=value)
        os.replace(tmp, path)
        for old in sorted(root.glob("*.npz"), key=lambda x:x.stat().st_mtime)[:-32]:
            old.unlink(missing_ok=True)
    except OSError:
        if tmp:
            try: tmp.unlink(missing_ok=True)
            except OSError: pass
    return value
