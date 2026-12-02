"""Reference K/V reuse for FastH3 Omni (opt-in, changes the picture slightly).

The packed sequence is [text | references | target audio | target video]. Text and reference rows keep the same input
and timestep on every step; only their attention to the noisy target makes them drift. Reuse records every block's keys
and values of those "frozen" rows on one step and then runs the following steps on the target rows alone.
After FastVideo `minimax_h3_prefix_kv*.py` / `minimax_h3_vsa_target.py` (Apache-2.0), on Shuttrr's streamed blocks, with
the sparse part on the same kernel as the full path.

Give the same K/V, the target rows come out as in the full path (tests/test_fasth3_omni_speed.py).
"""

from __future__ import annotations


def cache_bytes(frozen_rows: int, storage: str = "int8", layers: int = 50, inner: int = 7168) -> int:
    per = 1.02 if storage == "int8" else 2.0            # int8 + one fp16 scale per head row
    return int(frozen_rows * inner * 2 * layers * per)


def frozen_rows(packed) -> int:
    """Rows before the target audio; checks that the tail really is [target audio | target video]."""
    import numpy as np
    na = int(packed.audio_rows.shape[0]) - int(packed.condition_audio_rows)
    nv = int(packed.video_rows.shape[0]) - int(packed.condition_video_rows)
    f = int(packed.rows) - na - nv
    a = np.array(packed.audio_rows)[int(packed.condition_audio_rows):]
    v = np.array(packed.video_rows)[int(packed.condition_video_rows):]
    if f <= 0 or not np.array_equal(a, np.arange(f, f + na)) or not np.array_equal(v, np.arange(f + na, packed.rows)):
        raise ValueError("reference reuse needs the target audio and video rows at the end of the sequence")
    return f


class RefKV:
    """Wraps a router (None = dense attention). Called by every block in order, so it counts blocks itself."""

    def __init__(self, router, packed, layers: int, storage: str = "int8", every: int = 0):
        if storage not in ("int8", "bf16"):
            raise ValueError("reuse_refs_storage must be int8 or bf16")
        self.router, self.layers, self.storage, self.every = router, int(layers), storage, int(every)
        self.frozen = frozen_rows(packed)
        self.audio = int(packed.audio_rows.shape[0]) - int(packed.condition_audio_rows)
        self.store: list = [None] * self.layers
        self.reuse = False
        self.i = 0

    def begin(self, step: int) -> bool:
        """Start a step; True when it runs on the target rows only."""
        self.reuse = step > 0 and not (self.every > 0 and step % self.every == 0)
        self.i = 0
        return self.reuse

    def end(self) -> None:
        if self.i != self.layers:
            raise RuntimeError(f"reference reuse saw {self.i} blocks instead of {self.layers}")

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for e in self.store if e for pair in e for a in pair if a is not None)

    def _put(self, x):
        import mlx.core as mx
        x = x[:, :, :self.frozen]
        if self.storage == "bf16":
            return x.astype(mx.bfloat16) * 1, None        # * 1: a fresh buffer, not a view of the whole K/V
        f = x.astype(mx.float32)
        sc = mx.maximum(mx.max(mx.abs(f), axis=-1, keepdims=True) / 127.0, 1e-8)
        return mx.clip(mx.round(f / sc), -127, 127).astype(mx.int8), sc.astype(mx.float16)

    @staticmethod
    def _get(e, dtype):
        import mlx.core as mx
        d, sc = e
        return d.astype(dtype) if sc is None else (d.astype(mx.float16) * sc).astype(dtype)

    def __call__(self, attn, x, q, k, v):
        import mlx.core as mx
        i = self.i
        self.i += 1
        if not self.reuse:
            e = (self._put(k), self._put(v))
            mx.eval([a for pair in e for a in pair if a is not None])
            self.store[i] = e
            return self.router(attn, x, q, k, v) if self.router is not None else attn.dense(q, k, v)
        e = self.store[i]
        if e is None:
            raise RuntimeError("reference reuse ran before its K/V were recorded")
        kk = mx.concatenate([self._get(e[0], k.dtype), k], axis=2)
        vv = mx.concatenate([self._get(e[1], v.dtype), v], axis=2)
        if self.router is None:
            return attn.dense(q, kk, vv)
        return self.router.target(attn, x, q, kk, vv, self.frozen, self.audio)
