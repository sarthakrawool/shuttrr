"""Build Ideogram 4.6 MLX folders from the released bf16 checkpoint.

    python scripts/convert_ideogram4mlx.py all
    python scripts/convert_ideogram4mlx.py build --precision 8bit
    python scripts/convert_ideogram4mlx.py verify --build ~/.shutter/models/Ideogram-4.6-MLX-8bit

What it writes (one folder per build, self-contained through hard links):

    OUT/transformer/       the denoiser, one shard per block plus shell.safetensors
    OUT/text_encoder/      the released Qwen3-VL encoder, bf16 pass-through (hard link)
    OUT/vae/               the released AutoencoderKLFlux2, bf16 pass-through (hard link)
    OUT/tokenizer/         tokenizer.json + config + chat template
    OUT/scheduler/         scheduler_config.json
    OUT/ideogram4mlx.json  the build manifest: parts, block bytes, quantisation, checks
    OUT/checks.json        tensor-name asymmetry and shape checks
    OUT/roundtrip.json     per-tensor bf16 -> stored -> dequantised error, worst ten

Three builds:

    Ideogram-4.6-MLX-8bit   default: attention + FFN matrices 8-bit affine g64; the block
                            modulation and the shell embedders / input-output projections
                            stay 8-bit too; norms, biases and the two 2-row indicator
                            embeddings stay bf16.
    Ideogram-4.6-MLX-4bit   attention + FFN matrices 4-bit g64; everything else as the 8-bit
                            build (modulation, embedders and input/output projections 8-bit).
    Ideogram-4.6-MLX-bf16    the same per-block layout at the released precision, bit for bit;
                            the comparison build.

The checkpoint keeps diffusers names and ``layers.N.``, not ``blocks.N.``.  Names are left
exactly as stored, and the family declares ``block_pattern = "^(?:layers)\\.(\\d+)\\."`` in
the index metadata and in the manifest.  Shards are written in block order so a streamed block
is one contiguous file.

The magic-prompt LoRA is not merged: it is a prompt rewriter used only when magic prompt is on,
and inference runs with ``--no-magic-prompt``.  The image model's own weights are unaffected.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from shutter.families.ideogram4mlx import weights as W

GB = 1024**3
GROUP = 64
QUANT_BITS = 8
BUILD_FORMAT = "shuttrr-ideogram4mlx-1"
SOURCE_INDEX = "diffusion_pytorch_model.safetensors.index.json"
INDEX = W.INDEX
BLOCK_PATTERN = W.BLOCK_PATTERN

#: attention and FFN matrices: 8-bit in the default build, 4-bit in the 4-bit build
ATTENTION = re.compile(r"^layers\.\d+\.attention\.(?:to_q|to_k|to_v|to_out\.0)\.weight$")
FFN = re.compile(r"^layers\.\d+\.feed_forward\.(?:w1|w2|w3)\.weight$")
#: the per-block modulation: small, and its error compounds over the denoise steps
BLOCK_MODULATION = re.compile(r"^layers\.\d+\.adaln_modulation\.weight$")
#: shell matrices kept 8-bit in every quantised build: embedders, modulation and input/output projections
SHELL_8BIT = frozenset({
    "adaln_proj.weight",
    "final_layer.adaln_modulation.weight",
    "final_layer.linear.weight",
    "input_proj.weight",
    "llm_cond_proj.weight",
    "ref_latent_proj.weight",
    "t_embedding.mlp_in.weight",
    "t_embedding.mlp_out.weight",
})
#: never quantised: norms, biases, and the two 2-row indicator embeddings (tiny and sensitive)
NEVER_QUANT = frozenset({
    "embed_image_indicator.weight",
    "reference_latent_indicator.weight",
})

#: tokenizer / scheduler / metadata copied unchanged from the release
COPY_FILES = ("model_index.json",)
COPY_DIRS = ("tokenizer", "scheduler")
LICENSE = "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------


def quant_bits(name: str, bits: Optional[int]) -> Optional[int]:
    """Bits stored for one source tensor, or None for bf16.

    ``bits`` is the build's attention/FFN width (8 or 4); None makes a bf16 build.
    """
    if bits is None or name.endswith(".bias") or name in NEVER_QUANT:
        return None
    if ATTENTION.match(name) or FFN.match(name):
        return int(bits)
    if BLOCK_MODULATION.match(name) or name in SHELL_8BIT:
        return 8
    return None


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _link(src: Path, dst: Path) -> None:
    """Hard-link a file or folder tree; copy when the volumes differ."""
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(src.iterdir()):
            _link(p, dst / p.name)
        return
    if dst.exists():
        st = dst.stat()
        if (st.st_dev, st.st_ino) == (src.stat().st_dev, src.stat().st_ino):
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _header_names(folder: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    """{name: (shape, dtype)} from headers only, over every .safetensors in ``folder``."""
    from shutter.core.stream import SafetensorsIndex

    files = sorted(str(p) for p in folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors in {folder}")
    with SafetensorsIndex(files) as ix:
        return {n: (tuple(e.shape), e.dtype) for n, e in ix.entries.items()}


def _source_index(src: Path) -> dict[str, str]:
    """tensor -> shard for the released transformer (diffusers index, else headers)."""
    idx = src / SOURCE_INDEX
    if idx.exists():
        return dict(json.loads(idx.read_text())["weight_map"])
    from shutter.core.stream import SafetensorsIndex

    out: dict[str, str] = {}
    for p in sorted(src.glob("*.safetensors")):
        with SafetensorsIndex([str(p)]) as ix:
            for n in ix.names():
                out[n] = p.name
    return out


def _blocks(names: Iterable[str]) -> tuple[dict[int, list[str]], list[str]]:
    """Split names into {layer index: [names]} and shell, using the family's declared pattern.

    Keyed by the real ``layers.N`` number, not by position, so a gap cannot shift every
    later block into the wrong shard.
    """
    rx = re.compile(BLOCK_PATTERN)
    blocks: dict[int, list[str]] = {}
    shell: list[str] = []
    for n in names:
        m = rx.search(n)
        if m is None:
            shell.append(n)
        else:
            blocks.setdefault(int(m.group(m.lastindex)), []).append(n)
    return dict(sorted(blocks.items())), shell


class _Source:
    """Reads one tensor at a time from the released shards.

    Deliberately not ``mx.load``: that leaves a whole 9 GB shard mapped per shard, while
    ``SafetensorsIndex.to_mlx`` preads exactly the requested tensor's bytes and returns a
    bit-exact MLX array.  One fd per current shard is kept open.
    """

    def __init__(self, folder: Path, weight_map: dict[str, str]):
        self.folder = folder
        self.weight_map = weight_map
        self._ix = None
        self._file: Optional[str] = None

    def get(self, names: Iterable[str]) -> dict[str, Any]:
        from shutter.core.stream import SafetensorsIndex

        per_file: dict[str, list[str]] = {}
        for n in names:
            per_file.setdefault(self.weight_map[n], []).append(n)
        out: dict[str, Any] = {}
        for f in sorted(per_file):
            if self._file != f:
                self.close()
                self._ix = SafetensorsIndex([str(self.folder / f)])
                self._file = f
            for n in per_file[f]:
                out[n] = self._ix.to_mlx(n)
        return out

    def close(self) -> None:
        if self._ix is not None:
            self._ix.close()
        self._ix = None
        self._file = None


# ---------------------------------------------------------------------------
# quantisation and round-trip statistics
# ---------------------------------------------------------------------------


def _stats(original, stored: dict[str, Any], bits: int, name: str) -> dict[str, Any]:
    """bf16 -> stored -> dequantised error for one quantised matrix."""
    import mlx.core as mx

    base = name[: -len(".weight")]
    q, s, b = stored[f"{base}.weight"], stored[f"{base}.scales"], stored[f"{base}.biases"]
    d = mx.dequantize(q, s, b, group_size=GROUP, bits=bits)
    src = original.astype(mx.float32)
    dst = d.astype(mx.float32)
    diff = mx.abs(dst - src)
    rms = mx.sqrt(mx.mean(src * src))
    # per-element relative error only where the source is not noise; below 1% of RMS the
    # ratio would measure rounding, not the quantiser, so clamp the denominator there
    floor = mx.maximum(rms * 0.01, mx.array(1e-8))
    max_abs = mx.max(diff)
    max_rel = mx.max(diff / mx.maximum(mx.abs(src), floor))
    rel_fro = mx.sqrt(mx.sum(diff * diff)) / mx.maximum(mx.sqrt(mx.sum(src * src)), mx.array(1e-20))
    mx.eval(max_abs, max_rel, rel_fro, rms)
    out = {
        "name": name,
        "bits": int(bits),
        "shape": list(original.shape),
        "max_abs": float(max_abs),
        "max_rel": float(max_rel),
        "rel_fro": float(rel_fro),
        "exact": False,
    }
    del src, dst, diff, rms, floor, max_abs, max_rel, rel_fro
    return out


def _write(out: Path, fname: str, tensors: dict[str, Any], weight_map: dict[str, str]) -> int:
    import mlx.core as mx

    mx.eval(*tensors.values())
    mx.save_safetensors(str(out / fname), tensors, metadata={"format": "mlx"})
    for k in tensors:
        weight_map[k] = fname
    return (out / fname).stat().st_size


# ---------------------------------------------------------------------------
# transformer
# ---------------------------------------------------------------------------


def _existing_transformer_info(out: Path) -> dict[str, Any]:
    """What an already-converted transformer folder holds, from its index and file sizes."""
    idx = json.loads((out / INDEX).read_text())
    meta = idx.get("metadata") or {}
    blocks = sorted(out.glob("block-*.safetensors"))
    names = idx.get("weight_map") or {}
    return {
        "skipped": True,
        "bits": (meta.get("quantization") or {}).get("bits"),
        "group_size": int(meta.get("group_size") or GROUP),
        "n_blocks": int(meta.get("n_blocks") or len(blocks)),
        "bytes": sum(p.stat().st_size for p in out.glob("*.safetensors")),
        "shell_bytes": (out / "shell.safetensors").stat().st_size,
        "block_bytes": [p.stat().st_size for p in blocks],
        "seconds": None,
        "tensors": len(names),
        "quantized": sum(1 for n in names if n.endswith(".scales")),
        "roundtrip": [],
        "bf16_exact": None,
    }


def convert_transformer(src: Path, out: Path, bits: Optional[int], log: Callable[[str], None] = print,
                        force: bool = False) -> dict[str, Any]:
    """Convert one transformer folder.  ``bits`` None writes bf16 pass-through shards.

    Streams one source tensor at a time (pread, never a whole shard) and writes one block
    shard at a time, so the working set is one block plus the quantisation temporaries.
    """
    import mlx.core as mx

    if (out / INDEX).exists() and not force:
        old = _existing_transformer_info(out)
        if old["bits"] != bits:
            raise ValueError(f"{out}: holds a {old['bits']}-bit build, asked for {bits}; use --force to rebuild")
        log(f"  transformer already converted ({out}); use --force to rebuild")
        return old
    if out.exists() and force:
        for p in out.glob("*.safetensors"):
            p.unlink()
        (out / INDEX).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    weight_map = _source_index(src)
    blocks, shell = _blocks(weight_map)
    assert blocks, f"{src}: no blocks matched {BLOCK_PATTERN}"
    assert sorted(blocks) == list(range(max(blocks) + 1)), f"{src}: non-contiguous block indices {sorted(blocks)[:5]}"
    cfg_file = src / "config.json"
    if cfg_file.exists():
        declared = json.loads(cfg_file.read_text()).get("num_layers")
        if declared is not None and int(declared) != len(blocks):
            raise ValueError(f"{src}: config.json says {declared} layers, headers hold {len(blocks)} blocks")
    source = _Source(src, weight_map)
    written: dict[str, str] = {}
    rt: list[dict[str, Any]] = []
    block_bytes: list[int] = []
    total = 0
    bf16_exact = True

    def emit(names: list[str]) -> dict[str, Any]:
        nonlocal bf16_exact
        raw = source.get(names)
        stored: dict[str, Any] = {}
        for n in sorted(names):
            t = raw[n]
            b = quant_bits(n, bits)
            if b is None:
                stored[n] = t
                rt.append({"name": n, "bits": None, "shape": list(t.shape),
                           "max_abs": 0.0, "max_rel": 0.0, "rel_fro": 0.0, "exact": True})
            else:
                q, s, sc = mx.quantize(t.astype(mx.bfloat16), group_size=GROUP, bits=b)
                base = n[: -len(".weight")]
                stored[f"{base}.weight"], stored[f"{base}.scales"], stored[f"{base}.biases"] = q, s, sc
                rt.append(_stats(t, stored, b, n))
        return stored

    def save(names: list[str], fname: str, check: bool = False) -> int:
        nonlocal total, bf16_exact
        tensors = emit(names)
        n = _write(out, fname, tensors, written)
        total += n
        if check:
            # bf16 comparison build: prove the written bytes are the released tensor
            back = mx.load(str(out / fname))
            for k, v in tensors.items():
                if not bool(mx.array_equal(back[k], v)):
                    bf16_exact = False
                    raise ValueError(f"{fname}: {k} is not bit-exact after the bf16 round trip")
            del back
        del tensors
        mx.clear_cache()
        return n

    t0 = time.time()
    mx.reset_peak_memory()
    try:
        n_shell = save(shell, "shell.safetensors", check=bits is None)
        log(f"  shell.safetensors ({n_shell / GB:.2f} GiB)")
        for i in sorted(blocks):
            b = save(blocks[i], f"block-{i:03d}.safetensors", check=bits is None)
            block_bytes.append(b)
            log(f"  block {i + 1}/{len(blocks)} ({b / 1024**2:.0f} MiB, {time.time() - t0:.0f} s)")
    finally:
        source.close()
    peak_gb = mx.get_peak_memory() / GB

    metadata = {
        "format": "mlx",
        "total_size": total,
        "block_pattern": BLOCK_PATTERN,
        "source": str(src),
        "bits": bits,
        "group_size": GROUP,
        "n_blocks": len(blocks),
    }
    if bits is not None:
        metadata["quantization"] = {"bits": int(bits), "group_size": GROUP}
    (out / INDEX).write_text(json.dumps({"metadata": metadata, "weight_map": written}, indent=1))
    if (src / "config.json").exists():
        shutil.copy2(src / "config.json", out / "config.json")

    return {
        "bits": bits,
        "group_size": GROUP,
        "n_blocks": len(blocks),
        "bytes": total,
        "shell_bytes": n_shell,
        "block_bytes": block_bytes,
        "seconds": round(time.time() - t0, 1),
        "peak_gb": round(peak_gb, 3),
        "tensors": len(written),
        "quantized": sum(1 for x in rt if x["bits"] is not None),
        "roundtrip": rt,
        "bf16_exact": bf16_exact if bits is None else None,
    }


# ---------------------------------------------------------------------------
# builds
# ---------------------------------------------------------------------------


def _write_roundtrip(out: Path, info: dict[str, Any]) -> dict[str, Any]:
    """Write roundtrip.json and return the summary carried in the manifest."""
    rt = info.get("roundtrip") or []
    quant = [x for x in rt if x["bits"] is not None]
    worst = sorted(quant, key=lambda x: x["rel_fro"], reverse=True)[:10]
    summary = {
        "tensors": len(rt),
        "quantized": len(quant),
        "exact": sum(1 for x in rt if x["exact"]),
        "max_abs": max((x["max_abs"] for x in quant), default=0.0),
        "max_rel_fro": max((x["rel_fro"] for x in quant), default=0.0),
        "worst10": [{k: x[k] for k in ("name", "bits", "shape", "max_abs", "max_rel", "rel_fro")} for x in worst],
    }
    (out / "roundtrip.json").write_text(json.dumps(
        {"precision": f"{info['bits']}-bit" if info.get("bits") else "bf16",
         "group_size": GROUP, "summary": summary, "tensors": rt}, indent=1))
    return summary


def _parts(info: dict[str, Any], out: Path) -> dict[str, Any]:
    """Part table for shutter.core.parts: the same shape as zimage's part_sizes()."""
    bb = info.get("block_bytes") or []
    block = int(round(sum(bb) / len(bb))) if bb else 0
    parts = {
        "transformer": {"role": "denoiser", "total": int(info["bytes"]), "n_blocks": int(info["n_blocks"]),
                        "block": block, "embed": int(info["shell_bytes"]),
                        "dtype": "bf16" if info.get("bits") is None else f"int{info['bits']}"},
    }
    te_dir = out / "text_encoder"
    if te_dir.is_dir():
        te = W.Component(te_dir)
        lm = lambda n: n.startswith("language_model.")
        layers = {n.split(".")[2] for n in te.weight_map if n.startswith("language_model.layers.")}
        parts["text_encoder"] = {
            "role": "text_encoder",
            "total": W.part_bytes(te, lm),
            "n_blocks": len(layers),
            "block": W.part_bytes(te, lambda n: n.startswith("language_model.layers.0.")),
            "embed": W.part_bytes(te, lambda n: n.startswith("language_model.embed_tokens.")),
            "dtype": "bf16",
        }
        vis = W.part_bytes(te, lambda n: n.startswith("visual."))
        if vis:
            parts["vision"] = {"role": "image_encoder", "total": vis, "n_blocks": 0, "block": 0,
                               "embed": 0, "dtype": "bf16"}
    vae_dir = out / "vae"
    if vae_dir.is_dir():
        vae = W.Component(vae_dir)
        dec = vae.names("decoder.")
        enc = vae.names("encoder.")
        if dec:
            parts["vae"] = {"role": "decoder", "total": W.part_bytes(vae, lambda n: n.startswith("decoder.")),
                            "n_blocks": 0, "block": 0, "embed": 0, "dtype": "bf16"}
        if enc:
            parts["vae_encoder"] = {"role": "image_encoder",
                                    "total": W.part_bytes(vae, lambda n: n.startswith("encoder.")),
                                    "n_blocks": 0, "block": 0, "embed": 0, "dtype": "bf16"}
    return parts


def _component_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def _passthrough_index(folder: Path) -> None:
    """Write one model.safetensors.index.json for a pass-through component (header only)."""
    from shutter.core.stream import SafetensorsIndex

    shards = sorted(folder.glob("*.safetensors"))
    weight_map: dict[str, str] = {}
    total = 0
    for p in shards:
        total += p.stat().st_size
        with SafetensorsIndex([str(p)]) as ix:
            for n in ix.names():
                weight_map[n] = p.name
    # never write through a hard link into the read-only source release
    (folder / INDEX).unlink(missing_ok=True)
    (folder / INDEX).write_text(json.dumps(
        {"metadata": {"format": "mlx", "total_size": total, "precision": "bf16"},
         "weight_map": weight_map}, indent=1))


def build(src: Path, out: Path, bits: Optional[int], log: Callable[[str], None] = print,
          force: bool = False) -> dict[str, Any]:
    """Write one self-contained build folder."""
    src, out = Path(src).expanduser(), Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    precision = "bf16" if bits is None else f"{bits}bit"
    info: dict[str, Any] = {
        "format": BUILD_FORMAT,
        "family": "ideogram4mlx",
        "variant": "ideogram-4.6-dev",
        "precision": precision,
        "bits": bits,
        "group_size": GROUP,
        "block_pattern": BLOCK_PATTERN,
        "source": str(src),
        "license": "Ideogram Non-Commercial Model Agreement (Ideogram 4.6)",
        "notes": [
            "Tensor names are the checkpoint's diffusers names with layers.N. block names.",
            "The family must stream with block_pattern " + BLOCK_PATTERN + " and strip the 'layers.N.' prefix.",
            "Text encoder and VAE are bf16 pass-through hard links; only the denoiser is quantised.",
            "Magic-prompt LoRA is not merged: it is a prompt rewriter used only with magic prompt on; "
            "the reference inference path runs --no-magic-prompt.",
            "8-bit g64 is near-lossless, bf16 is the only lossless build, 4-bit is not.",
        ],
        "sources": {
            "transformer": f"{src}/transformer -> MLX {precision} g{GROUP}",
            "text_encoder": f"hard link to {src}/text_encoder (Qwen3-VL, bf16 as released)",
            "vae": f"hard link to {src}/vae (AutoencoderKLFlux2, bf16 as released)",
        },
    }
    log(f"building {out.name} ({precision})")
    info["transformer"] = convert_transformer(src / "transformer", out / "transformer", bits, log, force=force)
    if info["transformer"].get("skipped") and (out / "roundtrip.json").exists():
        info["roundtrip"] = json.loads((out / "roundtrip.json").read_text()).get("summary") or {}
    else:
        info["roundtrip"] = _write_roundtrip(out, info["transformer"])

    comps: dict[str, Any] = {}
    for name in ("text_encoder", "vae"):
        folder = src / name
        if not folder.is_dir():
            continue
        _link(folder, out / name)
        _passthrough_index(out / name)
        comps[name] = {"bytes": _component_bytes(out / name), "precision": "bf16",
                       "layout": "released safetensors, hard-linked"}
    info.update(comps)
    for name in COPY_DIRS:
        if (src / name).is_dir():
            _link(src / name, out / name)
    for name in COPY_FILES:
        if (src / name).is_file():
            _link(src / name, out / name)
    if (src / LICENSE).exists():
        _link(src / LICENSE, out / "LICENSE")
    for f in ("README.md",):
        if (src / f).exists():
            _link(src / f, out / f)
    info["parts"] = _parts(info["transformer"], out)
    # file digests make a build identifiable without loading tensors
    info["files"] = {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                     for p in sorted((out / "transformer").glob("*.safetensors"))}
    info["files"][INDEX] = {"bytes": (out / "transformer" / INDEX).stat().st_size,
                            "sha256": _sha256(out / "transformer" / INDEX)}
    (out / W.MANIFEST).write_text(json.dumps(info, indent=1))
    info["size"] = {
        "logical_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
        "unique_bytes": W.file_bytes(out),
        "transformer_bytes": int(info["transformer"]["bytes"]),
    }
    (out / W.MANIFEST).write_text(json.dumps(info, indent=1))
    seconds = info["transformer"].get("seconds")
    log(f"  {out.name}: {info['transformer']['bytes'] / GB:.2f} GiB transformer, "
        f"{sum(info['transformer']['block_bytes']) / len(info['transformer']['block_bytes']) / 1024**2:.1f} MiB/block, "
        f"{'reused' if seconds is None else f'{seconds:.1f} s'}")
    return info


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------


def _expected(source: dict[str, tuple[tuple[int, ...], str]], bits: Optional[int]) -> dict[str, tuple[tuple[int, ...], str]]:
    """The build's tensor-name set, derived from the source and the quantisation policy."""
    out: dict[str, tuple[tuple[int, ...], str]] = {}
    for name, (shape, dtype) in source.items():
        b = quant_bits(name, bits)
        if b is None:
            out[name] = (shape, dtype)
            continue
        base = name[: -len(".weight")]
        out[f"{base}.weight"] = ((shape[0], shape[1] * b // 32), "U32")
        out[f"{base}.scales"] = ((shape[0], shape[1] // GROUP), "BF16")
        out[f"{base}.biases"] = ((shape[0], shape[1] // GROUP), "BF16")
    return out


def check_component(src: Path, build: Path, bits: Optional[int], name: str) -> dict[str, Any]:
    """Compare one source component's names/shapes with the build's (headers only)."""
    source = _header_names(src)
    actual = _header_names(build)
    expected = _expected(source, bits)
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    bad_shape = sorted(k for k in set(expected) & set(actual) if expected[k][0] != actual[k][0])
    quant_bases = [n for n in source if quant_bits(n, bits) is not None]
    renamed = sorted(n for n in source if n not in actual and not quant_bases)
    return {
        "component": name,
        "source_tensors": len(source),
        "build_tensors": len(actual),
        "quantized_bases": len(quant_bases),
        "missing": missing,
        "extra": extra,
        "shape_mismatch": bad_shape,
        "renamed": renamed,
        "ok": not (missing or extra or bad_shape or renamed),
    }


def verify_build(src: Path, build: Path, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Print the name-set table and return it; writes checks.json into the build."""
    src, build = Path(src).expanduser(), Path(build).expanduser()
    man = json.loads((build / W.MANIFEST).read_text())
    bits = man.get("bits")
    rows = [check_component(src / "transformer", build / "transformer", bits, "transformer")]
    for name in ("text_encoder", "vae"):
        if (src / name).is_dir() and (build / name).is_dir():
            rows.append(check_component(src / name, build / name, None, name))
    table = [{"component": r["component"], "source": r["source_tensors"], "build": r["build_tensors"],
              "quantized": r["quantized_bases"], "missing": len(r["missing"]), "extra": len(r["extra"]),
              "shape_mismatch": len(r["shape_mismatch"]), "renamed": len(r["renamed"]), "ok": r["ok"]}
             for r in rows]
    log(f"tensor-name check for {build.name} ({man.get('precision')})")
    log(f"  {'component':<14} {'source':>7} {'build':>7} {'quantised':>10} {'missing':>8} {'extra':>6} {'shape':>6} {'ok':>4}")
    for t in table:
        log(f"  {t['component']:<14} {t['source']:>7} {t['build']:>7} {t['quantized']:>10} "
            f"{t['missing']:>8} {t['extra']:>6} {t['shape_mismatch']:>6} {str(t['ok']):>4}")
    out = {"build": str(build), "precision": man.get("precision"), "table": table, "components": rows,
           "ok": all(r["ok"] for r in rows)}
    (build / "checks.json").write_text(json.dumps(out, indent=1))
    man["checks"] = {"ok": out["ok"], "table": table}
    (build / W.MANIFEST).write_text(json.dumps(man, indent=1))
    if not out["ok"]:
        for r in rows:
            for k in ("missing", "extra", "shape_mismatch", "renamed"):
                if r[k]:
                    log(f"  {r['component']} {k}: {r[k][:10]}")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DEFAULT_SRC = Path("/Users/sarthakrawool/Models/ideogram-4.6-dev")
DEFAULT_ROOT = Path("/Users/sarthakrawool/.shutter/models")
BUILDS = {8: "Ideogram-4.6-MLX-8bit", 4: "Ideogram-4.6-MLX-4bit", None: "Ideogram-4.6-MLX-bf16"}


def build_all(src: Path = DEFAULT_SRC, root: Path = DEFAULT_ROOT, force: bool = False,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bits in (8, 4, None):
        path = Path(root) / BUILDS[bits]
        info = build(src, path, bits, log, force=force)
        out[info["precision"]] = {"path": str(path), "bytes": info["transformer"]["bytes"],
                                  "seconds": info["transformer"]["seconds"]}
        verify_build(src, path, log)
    return out


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build one precision")
    b.add_argument("--precision", choices=["8bit", "4bit", "bf16"], required=True)
    b.add_argument("--src", type=Path, default=DEFAULT_SRC)
    b.add_argument("--out", type=Path, help="build folder (default: ~/.shutter/models/<build name>)")
    b.add_argument("--force", action="store_true")

    allp = sub.add_parser("all", help="build 8-bit, 4-bit and bf16, then verify each")
    allp.add_argument("--src", type=Path, default=DEFAULT_SRC)
    allp.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    allp.add_argument("--force", action="store_true")

    v = sub.add_parser("verify", help="print the tensor-name table for a build")
    v.add_argument("--src", type=Path, default=DEFAULT_SRC)
    v.add_argument("--build", type=Path, required=True)

    a = ap.parse_args(list(argv) if argv is not None else None)
    if a.cmd == "build":
        bits = {"8bit": 8, "4bit": 4, "bf16": None}[a.precision]
        path = a.out or (DEFAULT_ROOT / BUILDS[bits])
        info = build(a.src, path, bits, force=a.force)
        verify_build(a.src, path)
        print(json.dumps({k: v for k, v in info.items() if k not in ("roundtrip", "files")}, indent=1))
    elif a.cmd == "all":
        print(json.dumps(build_all(a.src, a.root, a.force), indent=1))
    else:
        out = verify_build(a.src, a.build)
        print(json.dumps(out["table"], indent=1))
        return 0 if out["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
