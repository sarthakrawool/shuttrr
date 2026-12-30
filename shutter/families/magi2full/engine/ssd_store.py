"""Direct-IO (macOS F_NOCACHE) safetensors loader and double-buffered SSD expert streamer.

For MAGI-2 on Apple Silicon unified memory (128 GB), all 36 MoE layers in mxfp4 occupy ~246 GB on SSD
(~6.84 GB per layer). During a diffusion forward pass, every MoE layer executes once sequentially across
all video, audio, and text tokens.

This module:
1. Pins a configurable count of MoE layers permanently in unified RAM (e.g. 8 layers = ~55 GB).
2. Streams all remaining MoE layers from internal NVMe SSD one layer ahead on a background thread.
3. Uses macOS ``F_NOCACHE`` direct sequential ``pread`` into reusable staging buffers so streaming
   ~190 GB/step never pollutes the macOS Unified Buffer Cache or swaps out pinned layers.
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import json
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import mlx.core as mx
import numpy as np

# macOS F_NOCACHE constant (from <sys/fcntl.h>)
_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB direct-IO read chunks

_SAFETENSORS_DTYPE_TO_NP = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "U16": np.uint16,
    "I16": np.int16,
    "F16": np.float16,
    "BF16": np.uint16,  # loaded as raw uint16 then reinterpreted via mx.view(mx.bfloat16)
    "U32": np.uint32,
    "I32": np.int32,
    "F32": np.float32,
    "U64": np.uint64,
    "I64": np.int64,
    "F64": np.float64,
}


@dataclass
class ExpertBundle:
    """Quantized or unquantized MoE expert weights for one transformer layer."""

    layer_idx: int
    w_gate_up: mx.array
    w_gate_up_scales: Optional[mx.array]
    w_gate_up_biases: Optional[mx.array]
    w_down: mx.array
    w_down_scales: Optional[mx.array]
    w_down_biases: Optional[mx.array]
    nbytes: int = 0
    read_seconds: float = 0.0
    from_cache: bool = False


@dataclass
class StreamStats:
    """Telemetry for SSD streaming verification and benchmarking."""

    total_reads: int = 0
    cache_hits: int = 0
    disk_reads: int = 0
    disk_bytes: int = 0
    disk_read_seconds: float = 0.0
    wait_seconds: float = 0.0

    @property
    def disk_gb_per_sec(self) -> float:
        if self.disk_read_seconds <= 0:
            return 0.0
        return (self.disk_bytes / 1e9) / self.disk_read_seconds


def _pread_all(fd: int, buf: bytearray, offset: int, length: int) -> None:
    """Read exactly ``length`` bytes starting at ``offset`` into ``buf`` in large chunks."""
    view = memoryview(buf)
    pos = 0
    while pos < length:
        step = min(_CHUNK_BYTES, length - pos)
        data = os.pread(fd, step, offset + pos)
        if not data:
            raise EOFError(f"Unexpected EOF at offset {offset + pos} (expected {length} bytes)")
        n = len(data)
        view[pos : pos + n] = data
        pos += n


def load_safetensors_nocache(
    path: str | Path,
    use_nocache: bool = True,
    staging_buf: Optional[bytearray] = None,
) -> tuple[Dict[str, mx.array], int, float]:
    """Read all tensors from a safetensors file using macOS F_NOCACHE direct I/O.

    Pass a pre-allocated reusable ``staging_buf`` to avoid macOS zero-fill page faults on
    repeated multi-GB reads (~8.3 GB/s vs ~4.7 GB/s with fresh allocations).

    Returns ``(tensors, bytes_read, elapsed_seconds)``.
    """
    t0 = time.perf_counter()
    path = str(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        if use_nocache:
            try:
                fcntl.fcntl(fd, _F_NOCACHE, 1)
            except OSError:
                pass
        hdr_len_bytes = os.pread(fd, 8, 0)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr_raw = os.pread(fd, hdr_len, 8)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors header JSON in {path}")
        header = json.loads(hdr_raw.decode("utf-8"))
        data_base = 8 + hdr_len

        items = [(k, v) for k, v in header.items() if k != "__metadata__"]
        items.sort(key=lambda kv: kv[1]["data_offsets"][0])
        if not items:
            return {}, 8 + hdr_len, time.perf_counter() - t0

        min_off = items[0][1]["data_offsets"][0]
        max_off = max(v["data_offsets"][1] for _, v in items)
        payload_len = max_off - min_off

        if staging_buf is not None and len(staging_buf) >= payload_len:
            raw = staging_buf
        else:
            raw = bytearray(payload_len)
        _pread_all(fd, raw, data_base + min_off, payload_len)
        mv = memoryview(raw)

        tensors: Dict[str, mx.array] = {}
        for name, meta in items:
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            np_dtype = _SAFETENSORS_DTYPE_TO_NP.get(dtype_str)
            if np_dtype is None:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {name}")
            arr_np = np.frombuffer(mv[start - min_off : end - min_off], dtype=np_dtype).reshape(shape)
            arr_mx = mx.array(arr_np)
            if dtype_str == "BF16":
                arr_mx = arr_mx.view(mx.bfloat16)
            tensors[name] = arr_mx

        # Materialize Metal buffers before releasing or reusing the staging buffer.
        mx.eval(*tensors.values())
        elapsed = time.perf_counter() - t0
        return tensors, 8 + hdr_len + payload_len, elapsed
    finally:
        os.close(fd)


def _bundle_from_tensors(layer_idx: int, tensors: Dict[str, mx.array], nbytes: int, read_seconds: float, from_cache: bool) -> ExpertBundle:
    prefix = f"block.layers.{layer_idx}.mlp.moe_mlp."

    def get(key: str) -> Optional[mx.array]:
        return tensors.get(prefix + key) if (prefix + key) in tensors else tensors.get(key)

    w_gu = get("W_gate_up.weight")
    if w_gu is None:
        w_gu = get("W_gate_up")
    w_dn = get("W_down.weight")
    if w_dn is None:
        w_dn = get("W_down")
    if w_gu is None or w_dn is None:
        raise KeyError(f"Missing W_gate_up or W_down in layer {layer_idx} expert shard; keys={sorted(tensors.keys())}")

    return ExpertBundle(
        layer_idx=layer_idx,
        w_gate_up=w_gu,
        w_gate_up_scales=get("W_gate_up.scales"),
        w_gate_up_biases=get("W_gate_up.biases"),
        w_down=w_dn,
        w_down_scales=get("W_down.scales"),
        w_down_biases=get("W_down.biases"),
        nbytes=nbytes,
        read_seconds=read_seconds,
        from_cache=from_cache,
    )


class DoubleBufferedExpertStreamer:
    """Manages resident MoE layers in RAM and double-buffered SSD prefetch for streamed MoE layers."""

    def __init__(
        self,
        expert_paths: Dict[int, Path],
        resident_layers: int = 8,
        use_nocache: bool = True,
    ) -> None:
        self.expert_paths = {int(k): Path(v) for k, v in expert_paths.items()}
        self.moe_layer_order = sorted(self.expert_paths.keys())
        self.use_nocache = use_nocache
        self.resident: Dict[int, ExpertBundle] = {}
        self.stats = StreamStats()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi2-ssd")
        self._inflight: Dict[int, concurrent.futures.Future[ExpertBundle]] = {}
        self._resident_count = max(0, min(resident_layers, len(self.moe_layer_order)))
        self._staging_buf: Optional[bytearray] = None

    def _get_staging_buf(self, needed: int) -> bytearray:
        # Single-worker executor guarantees only one disk read uses _staging_buf at a time.
        if self._staging_buf is None or len(self._staging_buf) < needed:
            self._staging_buf = bytearray(needed)
        return self._staging_buf

    @property
    def resident_layer_indices(self) -> list[int]:
        return self.moe_layer_order[: self._resident_count]

    @property
    def streamed_layer_indices(self) -> list[int]:
        return self.moe_layer_order[self._resident_count :]

    def preload_resident(self) -> int:
        """Load pinned resident MoE layers into unified memory. Returns resident bytes."""
        total_bytes = 0
        for idx in self.resident_layer_indices:
            if idx in self.resident:
                total_bytes += self.resident[idx].nbytes
                continue
            bundle = self._load_from_disk(idx, mark_cache=True)
            self.resident[idx] = bundle
            total_bytes += bundle.nbytes
        return total_bytes

    def _load_from_disk(self, layer_idx: int, mark_cache: bool = False) -> ExpertBundle:
        path = self.expert_paths[layer_idx]
        buf = None if mark_cache else self._get_staging_buf(path.stat().st_size)
        tensors, nbytes, dt = load_safetensors_nocache(path, use_nocache=self.use_nocache, staging_buf=buf)
        return _bundle_from_tensors(layer_idx, tensors, nbytes, dt, from_cache=mark_cache)

    def prefetch(self, layer_idx: int) -> None:
        """Schedule background SSD read for ``layer_idx`` if it is not resident or already queued."""
        if layer_idx not in self.expert_paths:
            return
        if layer_idx in self.resident or layer_idx in self._inflight:
            return
        self._inflight[layer_idx] = self._executor.submit(self._load_from_disk, layer_idx, False)

    def acquire(self, layer_idx: int, next_layer_idx: Optional[int] = None) -> ExpertBundle:
        """Return expert weights for ``layer_idx`` and kick off async prefetch for ``next_layer_idx``."""
        self.stats.total_reads += 1

        if next_layer_idx is not None:
            self.prefetch(next_layer_idx)

        if layer_idx in self.resident:
            self.stats.cache_hits += 1
            return self.resident[layer_idx]

        t0 = time.perf_counter()
        fut = self._inflight.pop(layer_idx, None)
        if fut is not None:
            bundle = fut.result()
        else:
            bundle = self._load_from_disk(layer_idx, mark_cache=False)
        wait_dt = time.perf_counter() - t0

        self.stats.disk_reads += 1
        self.stats.disk_bytes += bundle.nbytes
        self.stats.disk_read_seconds += bundle.read_seconds
        self.stats.wait_seconds += wait_dt
        return bundle

    def release(self, bundle: ExpertBundle) -> None:
        """Drop references to a streamed layer and reclaim Metal cache if not pinned."""
        if bundle.from_cache:
            return
        bundle.w_gate_up = None  # type: ignore[assignment]
        bundle.w_gate_up_scales = None
        bundle.w_gate_up_biases = None
        bundle.w_down = None  # type: ignore[assignment]
        bundle.w_down_scales = None
        bundle.w_down_biases = None
        mx.clear_cache()

    def clear_all(self) -> None:
        """Release all pinned layers and cancel queued reads."""
        for fut in self._inflight.values():
            fut.cancel()
        self._inflight.clear()
        self.resident.clear()
        self._staging_buf = None
        mx.clear_cache()

    def close(self) -> None:
        self.clear_all()
        self._executor.shutdown(wait=False)
