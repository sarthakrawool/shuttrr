"""Reading an Ideogram 4.6 MLX build.

A build is one folder per component (``transformer/``, ``text_encoder/``, ``vae/``) plus an
``ideogram4mlx.json`` manifest.  The transformer keeps the checkpoint's diffusers names
(``layers.N.attention.to_q.weight``) and is sharded one file per block plus
``shell.safetensors``; quantized Linears are stored as MLX's ``(weight, scales, biases)``
triple.  The text encoder and VAE are bf16 pass-throughs of the released files.

Nothing here reads tensor data up front: :class:`Component` only reads safetensors headers,
and :class:`Build` reads the manifest.  :meth:`Component.load` maps a component's shards
lazily through ``mx.load``; :meth:`Component.load_dequantized` turns a stored quantized
triple back into a bf16 weight when a caller wants plain arrays instead of a quantized
module.

The block pattern is declared by the build instead of assumed: the released checkpoint uses
``layers.N.`` (not ``blocks.N.``), so ``group_names_by_block(names, pattern=...)`` must be
given the pattern from :attr:`Build.block_pattern` (also available as
``manifest["block_pattern"]``).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

GB = 1024**3

INDEX = "model.safetensors.index.json"
MANIFEST = "ideogram4mlx.json"
#: the released checkpoint's block names; the last capture group is the block index
BLOCK_PATTERN = r"^(?:layers)\.(\d+)\."

_LAYER = re.compile(r"^layers\.(\d+)\.")


class Component:
    """One component folder: tensor name -> shard, and lazily opened shards.

    ``folder`` may have a ``model.safetensors.index.json``; without one every shard's header
    is read (still no tensor data) so the component still works.  Quantization metadata is
    read from the index's ``metadata["quantization"]`` when present.
    """

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"no component folder {self.folder}")
        idx = self.folder / INDEX
        self.weight_map: dict[str, str]
        self.metadata: dict[str, Any]
        if idx.exists():
            data = json.loads(idx.read_text())
            self.weight_map = dict(data["weight_map"])
            self.metadata = dict(data.get("metadata") or {})
        else:
            from shutter.core.stream import SafetensorsIndex

            self.weight_map = {}
            self.metadata = {}
            for f in sorted(self.folder.glob("*.safetensors")):
                with SafetensorsIndex([str(f)]) as ix:
                    for n in ix.names():
                        self.weight_map[n] = f.name
        if not self.weight_map:
            raise FileNotFoundError(f"no weights in {self.folder}")

    @property
    def quantization(self) -> Optional[dict[str, int]]:
        """``{"bits", "group_size"}`` when the folder is stored quantized, else None."""
        q = self.metadata.get("quantization")
        if isinstance(q, str):
            try:
                q = json.loads(q)
            except json.JSONDecodeError:
                return None
        if isinstance(q, dict) and q.get("bits") and q.get("group_size"):
            return {"bits": int(q["bits"]), "group_size": int(q["group_size"])}
        return None

    @property
    def files(self) -> list[Path]:
        return [self.folder / f for f in sorted(set(self.weight_map.values()))]

    def total_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.files if p.exists())

    def names(self, prefix: str = "") -> list[str]:
        return [n for n in self.weight_map if n.startswith(prefix)]

    def tensor_index(self):
        """A ``shutter.core.stream.SafetensorsIndex`` over this component's shards (header only)."""
        from shutter.core.stream import SafetensorsIndex

        return SafetensorsIndex([str(p) for p in self.files])

    def load(self, names: Optional[Iterable[str]] = None, nocache: bool = False) -> dict[str, Any]:
        """``{name: mx.array}`` for ``names`` (default: every tensor), read lazily.

        With ``nocache=True`` the tensors are read now through ``F_NOCACHE`` instead of being
        left to ``mx.load``'s lazy mmap.  Quantized tensors come back as their stored
        ``.weight`` / ``.scales`` / ``.biases`` entries.
        """
        names = list(self.weight_map) if names is None else list(names)
        missing = [n for n in names if n not in self.weight_map]
        if missing:
            raise KeyError(f"{self.folder}: no such tensors {missing[:3]}{' ...' if len(missing) > 3 else ''}")
        if nocache:
            from shutter.core.stream import SafetensorsIndex, to_mlx_array

            with SafetensorsIndex([str(p) for p in self.files], nocache=True) as ix:
                return {n: to_mlx_array(ix.read(n), ix.entries[n].dtype) for n in names}
        import mlx.core as mx

        by_file: dict[str, list[str]] = {}
        for n in names:
            by_file.setdefault(self.weight_map[n], []).append(n)
        out: dict[str, Any] = {}
        for f, ns in by_file.items():
            arrays = mx.load(str(self.folder / f))
            for n in ns:
                out[n] = arrays[n]
            del arrays
        return out

    def quantized_bases(self) -> list[str]:
        """Names of Linears stored as a quantized triple (``.weight .scales .biases``)."""
        return sorted(n[: -len(".scales")] for n in self.weight_map if n.endswith(".scales"))

    def stored_bits(self, base: str) -> Optional[dict[str, int]]:
        """The bits / group size of one stored quantized base, read from the header shapes."""
        return quant_from_shapes(self.weight_map, self.folder, base)

    def load_dequantized(self, names: Optional[Iterable[str]] = None, nocache: bool = False) -> dict[str, Any]:
        """Like :meth:`load`, but quantized triples become one bf16 ``<base>.weight``.

        This dequantizes the whole asked-for set at once; for a block-at-a-time caller ask
        for one block's names.  Unquantized tensors are returned unchanged.
        """
        import mlx.core as mx

        asked = set(self.weight_map) if names is None else set(names)
        bases = [b for b in self.quantized_bases()
                 if b + ".weight" in asked or b + ".scales" in asked]
        raw = self.load(sorted(asked | {b + s for b in bases for s in (".weight", ".scales", ".biases")}),
                        nocache=nocache)
        for base in bases:
            q, s, b = raw.pop(base + ".weight"), raw.pop(base + ".scales"), raw.pop(base + ".biases")
            info = _bits_group(q.shape, s.shape)
            if info is None:
                raise ValueError(f"{self.folder}: cannot read the quantization of {base}")
            args = {"group_size": info["group_size"], "bits": info["bits"]}
            raw[base + ".weight"] = mx.dequantize(q, s, b, **args).astype(mx.bfloat16)
        return {n: v for n, v in raw.items() if n in asked or n.rsplit(".", 1)[0] + ".weight" in asked}


def _bits_group(q_shape, s_shape) -> Optional[dict[str, int]]:
    for group in (64, 32, 128):
        in_dims = int(s_shape[-1]) * group
        if not in_dims:
            continue
        bits = int(q_shape[-1]) * 32 / in_dims
        if bits in (2, 3, 4, 5, 6, 8):
            return {"bits": int(bits), "group_size": group}
    return None


def quant_from_shapes(weight_map: dict[str, str], folder: Path, base: str) -> Optional[dict[str, int]]:
    """Header-only bits / group size of ``base``; None when it is not quantized."""
    if base + ".scales" not in weight_map or base + ".weight" not in weight_map:
        return None
    from shutter.core.stream import SafetensorsIndex

    with SafetensorsIndex([str(folder / f) for f in sorted(set(weight_map.values()))]) as ix:
        q = ix.entries[base + ".weight"]
        s = ix.entries[base + ".scales"]
        return _bits_group(q.shape, s.shape)


class Build:
    """An ``ideogram4mlx.json`` build: components, block pattern, quantization and sizes."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"no build folder {self.path}")
        man = self.path / MANIFEST
        self.manifest: dict[str, Any] = json.loads(man.read_text()) if man.exists() else {}
        self.transformer: Optional[Component] = self._component("transformer")
        self.transformer_bf16: Optional[Component] = self._component("transformer-bf16")
        self.text_encoder: Optional[Component] = self._component("text_encoder")
        self.vae: Optional[Component] = self._component("vae")
        self.tokenizer = self.path / "tokenizer"

    def _component(self, name: str) -> Optional[Component]:
        d = self.path / name
        return Component(d) if d.is_dir() else None

    @property
    def bits(self) -> Optional[int]:
        b = self.manifest.get("bits")
        if b is None and self.transformer is not None and self.transformer.quantization:
            b = self.transformer.quantization["bits"]
        return None if b is None else int(b)

    @property
    def group_size(self) -> int:
        g = self.manifest.get("group_size")
        if g is None and self.transformer is not None and self.transformer.quantization:
            g = self.transformer.quantization["group_size"]
        return int(g or 64)

    @property
    def block_pattern(self) -> str:
        return str(self.manifest.get("block_pattern") or BLOCK_PATTERN)

    @property
    def n_blocks(self) -> int:
        n = self.manifest.get("n_blocks")
        if n is not None:
            return int(n)
        if self.transformer is None:
            return 0
        from shutter.core.stream import group_names_by_block

        groups, _ = group_names_by_block(self.transformer.names(), self.block_pattern)
        return len(groups)

    def parts(self) -> dict[str, Any]:
        """``{part: {role, total, n_blocks, block, embed}}`` from the manifest, when present."""
        return dict(self.manifest.get("parts") or {})

    def block_groups(self) -> tuple[list[list[str]], list[str]]:
        """``(groups, shell)`` for the transformer using this build's declared pattern."""
        if self.transformer is None:
            return [], []
        from shutter.core.stream import group_names_by_block

        return group_names_by_block(self.transformer.names(), self.block_pattern)

    def block_bytes(self) -> list[int]:
        """Stored bytes per block, in block order."""
        if self.transformer is None:
            return []
        groups, _ = self.block_groups()
        with self.transformer.tensor_index() as ix:
            return [sum(ix.entries[n].nbytes for n in g) for g in groups]

    def shell_names(self) -> list[str]:
        return self.block_groups()[1]

    def strip_block_name(self, name: str) -> str:
        """``"layers.7.attention.to_q.weight"`` -> ``"attention.to_q.weight"``."""
        return strip_block_name(name, self.block_pattern)

    def logical_bytes(self) -> int:
        """Sum of this build's files, counting a hard link once per path it appears at."""
        return sum(p.stat().st_size for p in self.path.rglob("*") if p.is_file())

    def disk_bytes(self) -> int:
        """Bytes of the distinct inodes under the build (hard links to one file count once)."""
        seen: set[tuple[int, int]] = set()
        total = 0
        for p in self.path.rglob("*"):
            if not p.is_file():
                continue
            st = p.stat()
            key = (st.st_dev, st.st_ino)
            if key not in seen:
                seen.add(key)
                total += st.st_size
        return total

    def sizes(self) -> dict[str, int]:
        """Stored bytes per component folder (logical; a shared file appears in each)."""
        out: dict[str, int] = {}
        for name in ("transformer", "transformer-bf16", "text_encoder", "vae"):
            comp = getattr(self, name.replace("-", "_"))
            if comp is not None:
                out[name] = comp.total_bytes()
        return out


def open_build(path: Path) -> Build:
    return Build(path)


def strip_block_name(name: str, pattern: str = BLOCK_PATTERN) -> str:
    """Drop the ``layers.N.`` prefix a block tensor carries."""
    m = re.match(pattern, name)
    return name[m.end():] if m else name


def strip(weights: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}


def layer_of(name: str) -> Optional[int]:
    m = _LAYER.match(name)
    return int(m.group(1)) if m else None


def part_bytes(comp: Component, keep: Callable[[str], bool]) -> int:
    """Stored bytes of the tensors whose name passes ``keep`` (from the shard headers)."""
    with comp.tensor_index() as ix:
        return sum(ix.entries[n].nbytes for n in comp.weight_map if keep(n))


def stored_quant(weights: dict[str, Any], path: str, module) -> Any:
    """``nn.quantize`` class predicate result for ``module`` at ``path``: the stored bits /
    group size, or False when that module was stored unquantized.

    The caller passes the tensors that will be loaded into the module (one block's tensors
    while streaming, a whole component when loading it at once).
    """
    if not hasattr(module, "to_quantized"):
        return False
    scales = weights.get(f"{path}.scales")
    if scales is None:
        return False
    stored = weights.get(f"{path}.weight")
    mshape = getattr(getattr(module, "weight", None), "shape", None)
    if stored is None or not mshape:
        return True
    info = _bits_group(stored.shape, scales.shape)
    if info is None:
        raise ValueError(f"{path}: cannot read the stored quantization (weight {stored.shape}, "
                         f"scales {scales.shape})")
    return info


def quantize_module(module, weights: dict[str, Any]):
    """Put ``module`` into the quantized structure ``weights`` were stored with.

    Call this once per module (or once per streamed shell, before its block loop); the
    module's parameter names then match the stored ``.weight`` / ``.scales`` / ``.biases``
    triples.
    """
    import mlx.nn as nn

    return nn.quantize(module, class_predicate=lambda path, m: stored_quant(weights, path, m))


def load_into(module, weights: dict[str, Any], *, strict_missing: bool = True, quantize: bool = True) -> None:
    """Quantize ``module`` the way ``weights`` were stored (unless ``quantize=False``), then set them.

    Names in ``weights`` not in the module are an error; module parameters missing from
    ``weights`` are an error when ``strict_missing``.  With ``quantize=False`` the module must
    already have the stored quantized structure (a streamed shell quantized once).
    """
    import mlx.utils

    if quantize:
        quantize_module(module, weights)
    params = dict(mlx.utils.tree_flatten(module.parameters()))
    extra = sorted(set(weights) - set(params))
    if extra:
        raise ValueError(f"unexpected tensors (not in the model): {extra[:5]}{' ...' if len(extra) > 5 else ''}")
    if strict_missing:
        missing = sorted(set(params) - set(weights))
        if missing:
            raise ValueError(f"missing tensors: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    for k, v in weights.items():
        if tuple(params[k].shape) != tuple(v.shape):
            raise ValueError(f"{k}: stored shape {tuple(v.shape)}, model expects {tuple(params[k].shape)}")
    module.update(mlx.utils.tree_unflatten(list(weights.items())), strict=False)


def unique_component_bytes(comps: Iterable[Component]) -> int:
    """Distinct inodes across components (hard-linked shared pieces count once)."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for comp in comps:
        for p in comp.files:
            st = p.stat()
            key = (st.st_dev, st.st_ino)
            if key not in seen:
                seen.add(key)
                total += st.st_size
    return total


def file_bytes(path: Path) -> int:
    """Bytes of every distinct inode under ``path``."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for p in Path(path).rglob("*"):
        if not p.is_file():
            continue
        st = p.stat()
        key = (st.st_dev, st.st_ino)
        if key not in seen:
            seen.add(key)
            total += st.st_size
    return total


__all__ = [
    "GB",
    "INDEX",
    "MANIFEST",
    "BLOCK_PATTERN",
    "Component",
    "Build",
    "open_build",
    "strip_block_name",
    "strip",
    "layer_of",
    "part_bytes",
    "stored_quant",
    "quantize_module",
    "load_into",
    "quant_from_shapes",
    "unique_component_bytes",
    "file_bytes",
]
