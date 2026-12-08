"""Ideogram 4.6's prompt encoder in MLX: the Qwen3-VL text tower, streamed one layer at a time.

The transformer reads thirteen hidden states of Qwen3-VL (`QWEN3_VL_ACTIVATION_LAYERS` in the vendor
code) and concatenates them into one 53248-wide conditioning vector per token. Only the
``language_model.*`` tensors are used; the vision tower never runs for text-to-image, and reference
pictures never become text tokens (their latents go straight to the DiT), so a reference image only
changes the chat template (no assistant generation prompt).

What is reused from ``shutter.families.zimage``: ``EncoderLayer`` (attention with q/k RMSNorm, SwiGLU
MLP), ``te_rotary`` and ``te_causal_mask``. Z-Image's Qwen3 is the same architecture at a different
size; ``IDE_CONFIG`` sets this model's dimensions. One adaptation is needed and lives here as a
subclass: zimage's ``TEAttention`` builds its q/k RMSNorm with eps 1e-5 while Qwen3-VL uses 1e-6, so
``_EncoderLayer`` replaces those two norms (an upstream fix in ``zimage.model`` would remove it).

The output order is not tap-major. The reference stacks the taps and does
``stack(taps) -> permute(1, 2, 3, 0) -> reshape(B, L, -1)``, so feature ``j`` is hidden dim ``j // 13``
of tap ``j % 13``. ``assemble_taps`` reproduces exactly that layout.

The forward is causal over the text tokens (the reference's sdpa path uses a bool causal mask; padding
rows are masked out and their output is zeroed, which is equivalent to encoding only the real text
rows). No final norm is applied: the taps are layer outputs, as the DiT was trained to read them.

Weights are read block by block from the SSD with ``F_NOCACHE`` (the single 16.3 GB HF shard is never
mapped whole), the token embedding is read row by row, and only one layer plus the residual stream and
the tap stack are ever resident. Encodings are cached per chat-formatted prompt. Quantised builds read
the embedding's quantised rows (``q``/``scales``/``biases``) rather than the whole table.

Quantised builds: ``python -m shutter.families.ideogram4mlx.text_encoder quantize SRC OUT --bits 8``
writes ``language_model.*`` as per-layer shards and 8-bit (or 4-bit) weights in MLX's layout; the
encoder detects the folder's ``quantization`` metadata and loads each block quantised.

API for the pipeline::

    enc = Ideogram46TextEncoder(Path(model_dir) / "text_encoder",
                                tokenizer_dir=Path(model_dir) / "tokenizer")
    features = enc.encode(prompt, has_reference_images=bool(refs))   # (1, n, 53248) float32
    # then encode+free: `del enc; gc.collect(); mx.clear_cache()` before sampling.
"""

from __future__ import annotations

import gc
import json
import re
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

#: Qwen3-VL-8B text tower as Ideogram 4.6 ships it (text_encoder/config.json -> text_config)
IDE_CONFIG = dict(vocab_size=151936, hidden_size=4096, num_hidden_layers=36,
                  num_attention_heads=32, num_key_value_heads=8, intermediate_size=12288,
                  head_dim=128, rope_theta=5_000_000.0, rms_norm_eps=1e-6)

#: prompt limit in the reference pipeline (max_text_tokens); it raises above this, it does not truncate
MAX_TEXT_TOKENS = 2048

#: prefix of the language model inside the HF text-encoder folder
WEIGHT_PREFIX = "language_model."
INDEX = "model.safetensors.index.json"


def tap_layers(n_layers: int) -> tuple[int, ...]:
    """The layers whose outputs the DiT reads: every third layer, plus the last one (0,3,...,33,35)."""
    return tuple(sorted(set(range(0, int(n_layers), 3)) | {int(n_layers) - 1}))


def chat_text(prompt: str, has_reference_images: bool = False) -> str:
    """The reference ``_tokenize`` template, tokenised with ``add_special_tokens=False``."""
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if not has_reference_images:
        text += "<|im_start|>assistant\n"
    return text


class Tokenizer:
    """Qwen3-VL's tokenizer with Ideogram's chat wrapper (no padding, no truncation)."""

    def __init__(self, folder: Path):
        from tokenizers import Tokenizer as HFTokenizer
        self.folder = Path(folder)
        self.tok = HFTokenizer.from_file(str(self.folder / "tokenizer.json"))
        missing = [t for t in ("<|im_start|>", "<|im_end|>") if self.tok.token_to_id(t) is None]
        if missing:
            raise ValueError(f"{self.folder / 'tokenizer.json'} has no {missing}")

    def ids(self, prompt: str, has_reference_images: bool = False) -> np.ndarray:
        text = chat_text(prompt, has_reference_images)
        return np.asarray(self.tok.encode(text, add_special_tokens=False).ids, dtype=np.int32)


def _read_quantized_embedding_rows(comp, base: str, ids: np.ndarray, bits: int, group_size: int) -> Any:
    """Rows ``ids`` of a quantised embedding table: read only those rows of ``q``/``scales``/``biases``
    with ``F_NOCACHE`` (about ``hidden/2`` bytes per token), then dequantise them."""
    import mlx.core as mx
    from shutter.core.stream import SafetensorsIndex, _NP_DTYPES, _pread_into, to_mlx_array
    names = [base + ".weight", base + ".scales", base + ".biases"]
    paths = sorted({str(comp.folder / comp.weight_map[n]) for n in names})
    uniq, inv = np.unique(np.asarray(ids, dtype=np.int64), return_inverse=True)
    out = {}
    with SafetensorsIndex(paths, nocache=True) as ix:
        for n in names:
            e = ix.entries[n]
            row_bytes = e.nbytes // int(e.shape[0])
            buf = np.empty((len(uniq), row_bytes), dtype=np.uint8)
            fd = ix._fd(e.file)
            for j, r in enumerate(uniq):
                _pread_into(fd, memoryview(buf[j]), e.offset + int(r) * row_bytes, n)
            arr = buf.view(_NP_DTYPES[e.dtype]).reshape(len(uniq), -1)
            out[n] = to_mlx_array(np.ascontiguousarray(arr), e.dtype)
    inv = mx.array(np.asarray(inv, dtype=np.int64))
    rows = mx.dequantize(out[names[0]][inv], out[names[1]][inv], out[names[2]][inv],
                         group_size=int(group_size), bits=int(bits))
    return rows.astype(out[names[1]].dtype)


def phys_footprint() -> Optional[int]:
    """The calling process's ``phys_footprint`` in bytes (`task_vm_info`), or None off macOS.

    Unlike RSS this is what macOS's memory-pressure machinery counts: anonymous + wired + compressed.
    """
    if sys.platform != "darwin":
        return None
    import ctypes
    import ctypes.util
    import os
    lib = ctypes.CDLL(ctypes.util.find_library("proc"), use_errno=True)
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.proc_pid_rusage.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(1024)          # rusage_info_v2 is larger than its documented prefix
    if lib.proc_pid_rusage(os.getpid(), 2, buf) != 0:
        return None
    return int.from_bytes(buf.raw[72:80], "little")   # ri_phys_footprint


def assemble_taps(taps: list) -> Any:
    """(1, n, hidden*len(taps)) float32 in the reference's interleaved-by-hidden-dim order.

    ``stack(taps) -> permute(1,2,3,0) -> reshape``: feature j = hidden dim j//T of tap j%T.
    """
    import mlx.core as mx
    if not taps:
        raise ValueError("no taps")
    stacked = mx.stack(taps, axis=0)                 # (T, 1, n, H)
    stacked = mx.transpose(stacked, (1, 2, 3, 0))    # (1, n, H, T)
    b, n, h, t = stacked.shape
    return stacked.reshape(b, n, h * t).astype(mx.float32)


def _adapter_layer_class():
    """``zimage.EncoderLayer`` with Qwen3-VL's 1e-6 q/k-norm epsilon (zimage builds 1e-5)."""
    import mlx.nn as nn
    from shutter.families.zimage.model import EncoderLayer

    class EncoderLayerVL(EncoderLayer):
        def __init__(self, **cfg):
            super().__init__(**cfg)
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            dim = int(cfg.get("head_dim", 128))
            self.self_attn.q_norm = nn.RMSNorm(dim, eps=eps)
            self.self_attn.k_norm = nn.RMSNorm(dim, eps=eps)

    return EncoderLayerVL


class Ideogram46TextEncoder:
    """Qwen3-VL text tower, one layer at a time. ``encode`` returns (1, n, 53248) float32."""

    def __init__(self, weights: Path, *, tokenizer_dir: Optional[Path] = None,
                 cfg: Optional[dict] = None, cache_entries: int = 4,
                 max_text_tokens: int = MAX_TEXT_TOKENS):
        self.weights = Path(weights)
        self.cfg = {**IDE_CONFIG, **(cfg or {})}
        self.taps = tap_layers(self.cfg["num_hidden_layers"])
        self.feature_dim = self.cfg["hidden_size"] * len(self.taps)
        self.max_text_tokens = int(max_text_tokens)
        self.cache_entries = int(cache_entries)
        self.tokenizer = Tokenizer(tokenizer_dir) if tokenizer_dir is not None else None
        self._comp = None
        self._quant: Optional[dict[str, int]] = None
        self._quant_checked = False
        self._layer_cls = None
        self._cache: "OrderedDict[tuple[str, bool], Any]" = OrderedDict()
        #: seconds of the last (uncached) encode, and the process's MLX peak since the last
        #: ``mx.reset_peak_memory()`` (reset it before encoding to read the encode's own peak)
        self.last_seconds: Optional[float] = None
        self.last_peak_bytes: Optional[int] = None
        self.last_cached = False
        self.cache_hits = 0
        self.cache_misses = 0

    # ---- weights
    @property
    def component(self):
        if self._comp is None:
            from shutter.families.zimage import weights as W
            self._comp = W.Component(self.weights)
        return self._comp

    @property
    def quantization(self) -> Optional[dict[str, int]]:
        if not self._quant_checked:
            from shutter.core.text_encode import folder_quantization
            self._quant = folder_quantization(self.weights, INDEX)
            self._quant_checked = True
        return self._quant

    def _embed(self, ids: np.ndarray):
        import mlx.core as mx
        comp = self.component
        name = WEIGHT_PREFIX + "embed_tokens.weight"
        q = self.quantization
        base = name[:-len(".weight")]
        if q and base + ".scales" in comp.weight_map:
            return _read_quantized_embedding_rows(comp, base, ids, int(q["bits"]),
                                                  int(q["group_size"]))[None].astype(mx.bfloat16)
        from shutter.families.h3image.pipeline import read_rows
        rows = read_rows(comp, name, ids)
        return rows[None].astype(mx.bfloat16)

    def _layer(self, i: int):
        from shutter.families.zimage import weights as W
        if self._layer_cls is None:
            self._layer_cls = _adapter_layer_class()
        layer = self._layer_cls(**self.cfg)
        prefix = f"{WEIGHT_PREFIX}layers.{i}."
        W.load_into(layer, W.strip(self.component.load(self.component.names(prefix), nocache=True), prefix))
        return layer

    # ---- encode
    def encode_ids(self, ids, *, on_layer: Optional[Callable[[int, int], None]] = None):
        """(1, n, 53248) float32 for token ids; no tokenizer and no cache. Streams the 36 layers."""
        import mlx.core as mx
        from shutter.families.zimage.model import te_causal_mask, te_rotary

        ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        n = int(ids.size)
        if n == 0:
            raise ValueError("the prompt tokenised to zero tokens")
        if n > self.max_text_tokens:
            raise ValueError(f"prompt has {n} tokens, exceeds max_text_tokens={self.max_text_tokens}")

        t0 = time.perf_counter()
        h = self._embed(ids)
        pos = te_rotary(self.cfg["head_dim"], self.cfg["rope_theta"], n, mx.bfloat16)
        mask = te_causal_mask(None, 1, n, mx.bfloat16)
        mx.eval(h, *pos, mask)

        taps = []
        taps_set = set(self.taps)
        for i in range(self.cfg["num_hidden_layers"]):
            layer = self._layer(i)
            h = layer(h, attention_mask=mask, position_embeddings=pos)
            mx.eval(h)
            del layer
            if i in taps_set:
                taps.append(h)
            if on_layer is not None:
                on_layer(i + 1, self.cfg["num_hidden_layers"])
        out = assemble_taps(taps)
        mx.eval(out)
        self.last_seconds = time.perf_counter() - t0
        self.last_peak_bytes = int(mx.get_peak_memory())
        del taps, h, mask, pos
        gc.collect()
        mx.clear_cache()
        return out

    def encode(self, prompt: str, has_reference_images: bool = False, *,
               on_layer: Optional[Callable[[int, int], None]] = None):
        """(1, n, 53248) float32 for one prompt, cached by its chat-formatted text.

        ``has_reference_images`` only drops the ``<|im_start|>assistant`` trailer (the reference does
        not add a generation prompt when reference pictures are present); reference pixels never enter
        this encoder.
        """
        if self.tokenizer is None:
            raise ValueError("this encoder was built without tokenizer_dir; call encode_ids() instead")
        key = (prompt, bool(has_reference_images))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self.last_cached = True
            self.cache_hits += 1
            self.last_seconds = 0.0
            self.last_peak_bytes = 0
            return cached

        ids = self.tokenizer.ids(prompt, has_reference_images)
        t0 = time.perf_counter()
        out = self.encode_ids(ids, on_layer=on_layer)
        self.last_cached = False
        self.cache_misses += 1
        self.last_seconds = time.perf_counter() - t0
        self.last_peak_bytes = int(self.last_peak_bytes or 0)
        if self.cache_entries > 0:
            self._cache[key] = out
            while len(self._cache) > self.cache_entries:
                self._cache.popitem(last=False)
        return out

    def clear_cache(self) -> None:
        self._cache.clear()

    def stats(self) -> dict[str, Any]:
        return {"taps": list(self.taps), "feature_dim": self.feature_dim,
                "cache_entries": len(self._cache), "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses, "last_seconds": self.last_seconds,
                "last_peak_bytes": self.last_peak_bytes, "last_cached": self.last_cached}


# ---------------------------------------------------------------------------------------------------------------------
# quantised builds
# ---------------------------------------------------------------------------------------------------------------------

_LAYER_RE = re.compile(r"^language_model\.layers\.(\d+)\.")


def split_language_model(src: Path, dst: Path, *, report: Callable[[str], None] = print) -> dict[str, Any]:
    """Write the HF folder's ``language_model.*`` as ``rest.safetensors`` + one shard per layer, with an
    index. The vision tower and lm_head are dropped; the final norm stays in ``rest`` (unused). This is
    the input ``shutter.core.text_encode.quantize_folder`` expects."""
    import mlx.core as mx
    from shutter.core.stream import SafetensorsIndex

    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {src}")
    groups: dict[int, list[str]] = {}
    rest: list[str] = []
    with SafetensorsIndex([str(p) for p in files], nocache=True) as ix:
        names = [n for n in ix.names() if n.startswith(WEIGHT_PREFIX)]
        if not names:
            raise ValueError(f"{src}: no {WEIGHT_PREFIX}* tensors")
        for name in names:
            m = _LAYER_RE.match(name)
            if m:
                groups.setdefault(int(m.group(1)), []).append(name)
            else:
                rest.append(name)
        weight_map: dict[str, str] = {}

        def write(shard: str, keys: list[str]) -> None:
            tensors = {k: ix.to_mlx(k) for k in keys}
            mx.save_safetensors(str(dst / shard), tensors)
            weight_map.update({k: shard for k in keys})
            report(f"  {shard}: {len(keys)} tensors, {(dst / shard).stat().st_size / 1e9:.2f} GB")
            del tensors
            mx.clear_cache()

        if rest:
            write("rest.safetensors", rest)
        for i in sorted(groups):
            write(f"layer_{i:02d}.safetensors", groups[i])
    (dst / INDEX).write_text(json.dumps({"weight_map": weight_map}, indent=1, sort_keys=True))
    return {"files": len(groups) + bool(rest), "tensors": len(weight_map), "layers": len(groups)}


def quantize_encoder(src: Path, dst: Path, *, bits: int = 8, group_size: int = 64,
                     report: Callable[[str], None] = print, keep_split: bool = False) -> dict[str, Any]:
    """Write ``src`` (HF folder or an already split one) to ``dst`` with every large 2D weight quantised
    in MLX's layout (``bits`` = 8 or 4, ``group_size`` = 64). Returns quantize_folder's summary."""
    from shutter.core.text_encode import quantize_folder

    src, dst = Path(src), Path(dst)
    if keep_split:
        split_dir = dst.parent / (dst.name + ".bf16-split")
        split_language_model(src, split_dir, report=report)
        return quantize_folder(split_dir, dst, bits=bits, group_size=group_size, report=report)
    with tempfile.TemporaryDirectory(prefix="ideogram46-te-", dir=str(dst.parent)) as tmp:
        split_language_model(src, Path(tmp), report=report)
        return quantize_folder(Path(tmp), dst, bits=bits, group_size=group_size, report=report)


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "quantize":
        import argparse
        p = argparse.ArgumentParser(prog="text_encoder", description=__doc__)
        p.add_argument("src")
        p.add_argument("dst")
        p.add_argument("--bits", type=int, default=8, choices=(4, 8))
        p.add_argument("--group-size", type=int, default=64)
        p.add_argument("--keep-split", action="store_true")
        a = p.parse_args(argv[1:])
        print(json.dumps(quantize_encoder(Path(a.src), Path(a.dst), bits=a.bits,
                                          group_size=a.group_size, keep_split=a.keep_split), indent=1))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
