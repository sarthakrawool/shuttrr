"""The Smooth VAE for MiniMax-H3-Image: Ostris's fine-tune of the image VAE's decoder (ostris/ostris_h3_image_vae).

Ostris trained only the decoder (the encoder is unchanged, so latents and reference pictures are the same); it smooths
some over-sharp detail of the stock decoder and improves small text and faces. Licence: the MiniMax-H3-Image Community
License Agreement, the same as the model itself.

Nothing is re-hosted. Shuttrr reads Ostris's single-file fp16 release straight from Hugging Face at a pinned revision,
but only the byte ranges that hold the decoder (`decoder.*` + `post_quant_conv.*`, 0.81 of its 1.17 GB; the encoder
Shuttrr already has as `vae_encoder/`), checks every range against a pinned sha256, and writes them into the same MLX
folder layout as the stock `vae/` (shutter/families/h3image/convert.py `write_vae`) as `vae_smooth/`.

    python -m shutter.families.h3image.smoothvae <model folder>       # fetch + convert into <folder>/vae_smooth
    python -m shutter.families.h3image.smoothvae --from-file <ostris_h3_image_vae_fp16.safetensors> <model folder>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

FOLDER = "vae_smooth"
REPO = "ostris/ostris_h3_image_vae"
REVISION = "98d01c458011fb20f48c27a81ec260729daf4a3f"
FILE = "ostris_h3_image_vae_fp16.safetensors"
FILE_SIZE = 1_168_458_864
HEADER_LEN = 46_640
HEADER_SHA256 = "d00ec5275cb39b04cd360ac3aff1bc7277719c336775df645b00c500caa46d12"
#: [start, end) byte ranges of the tensor data (offsets after the header), each with its sha256: the decoder block and
#: post_quant_conv. Everything else in the file is the encoder.
RANGES = [
    {"start": 0, "end": 807_781_888, "sha256": "53cd672ca41aa6619cf943e9a48f09e8f6bbd1b2d7808e58582706d80fd4132f"},
    {"start": 1_168_452_960, "end": 1_168_454_160, "sha256": "163d564d04609e7563a8ab1e9ca0b36e2d968e3303700cd1dec6c7c11137fd48"},
]
DOWNLOAD_BYTES = sum(r["end"] - r["start"] for r in RANGES) + 8 + HEADER_LEN
LABEL = "Smooth VAE"
CREDIT = ("Smooth VAE: decoder fine-tune of the MiniMax-H3-Image VAE by Ostris "
          f"(https://huggingface.co/{REPO}, revision {REVISION[:8]}).")
NOTICE = ("MiniMax-H3-Image is licensed under the MiniMax-H3-Image Community License Agreement, Copyright © 2026 "
          "MiniMax. All Rights Reserved.\n\n"
          f"The weights in this folder are the decoder of Ostris's fine-tuned MiniMax-H3-Image VAE "
          f"(https://huggingface.co/{REPO}, revision {REVISION}, file {FILE}), licensed under the same agreement. "
          "Shuttrr modified them: only the decoder and post_quant_conv were read and converted to MLX's format "
          "(float16 as released, register and mask tokens reshaped, post_quant_conv flattened).\n"
          "Licence: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE\n")


class SmoothVAEError(RuntimeError):
    pass


def url() -> str:
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{base}/{REPO}/resolve/{REVISION}/{FILE}"


def is_complete(model_dir: Path) -> bool:
    d = Path(model_dir) / FOLDER
    return (d / "model.safetensors.index.json").is_file() and (d / "SOURCE.json").is_file()


def _get(start: int, end: int, timeout: float = 60.0):
    """A response streaming bytes [start, end) of Ostris's file (file offsets, end exclusive)."""
    req = urllib.request.Request(url(), headers={"Range": f"bytes={start}-{end - 1}",
                                                 "User-Agent": "Shuttrr (smooth-vae)"})
    r = urllib.request.urlopen(req, timeout=timeout)   # noqa: S310 (fixed https URL)
    if r.status != 206:
        r.close()
        raise SmoothVAEError(f"Hugging Face did not send part of the Smooth VAE file (HTTP {r.status})")
    return r


def _fetch_range(start: int, end: int, part: Path, sha256: str, on_bytes: Callable[[int], None],
                 check: Callable[[], None], retries: int = 5) -> None:
    """Bytes [start, end) of the file into `part`, resuming what is already there; checked against `sha256`."""
    want = end - start
    for attempt in range(retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > want:
            part.unlink()
            have = 0
        if have < want:
            try:
                with _get(start + have, end) as r, open(part, "ab") as f:
                    while True:
                        check()
                        chunk = r.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        on_bytes(len(chunk))
            except (OSError, SmoothVAEError) as ex:
                if attempt == retries:
                    raise SmoothVAEError(f"the Smooth VAE download stopped ({ex}). Start it again to carry on") from ex
                time.sleep(min(30, 2 ** attempt))
                continue
        if part.stat().st_size != want:
            continue
        if _sha256_file(part) != sha256:
            part.unlink()
            raise SmoothVAEError("a downloaded part of the Smooth VAE did not match its checksum and was removed. "
                                 "Start the download again")
        return
    raise SmoothVAEError("the Smooth VAE download did not finish. Start it again to carry on")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_header(header: bytes) -> dict[str, Any]:
    """Parse the safetensors header and check it is the pinned one (same tensors at the same offsets)."""
    if hashlib.sha256(header).hexdigest() != HEADER_SHA256:
        raise SmoothVAEError("the Smooth VAE file on Hugging Face is not the expected one (header checksum differs)")
    meta = json.loads(header)
    meta.pop("__metadata__", None)
    return meta


def decoder_tensors(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{name: entry} of the tensors the decoder needs; each lies inside one of RANGES."""
    out = {}
    for k, v in meta.items():
        if not k.startswith(("decoder.", "post_quant_conv.")):
            continue
        s, e = v["data_offsets"]
        if not any(r["start"] <= s and e <= r["end"] for r in RANGES):
            raise SmoothVAEError(f"Smooth VAE tensor {k} is outside the pinned byte ranges")
        if v["dtype"] != "F16":
            raise SmoothVAEError(f"Smooth VAE tensor {k} is {v['dtype']}, expected F16")
        out[k] = v
    if not any(k.startswith("post_quant_conv.") for k in out) or len(out) < 290:
        raise SmoothVAEError("the Smooth VAE file has no complete decoder")
    return out


def _arrays(meta: dict[str, Any], parts: list[tuple[dict[str, Any], Path]]):
    """(name, mx.array float16) for every decoder tensor, read from the downloaded range files (memory-mapped)."""
    import mlx.core as mx
    maps = [(r, np.memmap(p, dtype=np.uint8, mode="r")) for r, p in parts]
    for k, v in sorted(decoder_tensors(meta).items()):
        s, e = v["data_offsets"]
        r, mm = next((r, mm) for r, mm in maps if r["start"] <= s and e <= r["end"])
        raw = np.asarray(mm[s - r["start"]:e - r["start"]]).view(np.float16).reshape(v["shape"])
        yield k, mx.array(raw)


def _finish(model_dir: Path, tmp: Path, total: int) -> dict[str, Any]:
    src = {"repo": REPO, "revision": REVISION, "file": FILE, "ranges": RANGES, "header_sha256": HEADER_SHA256,
           "bytes": total, "credit": CREDIT, "licence": "MiniMax-H3-Image Community License Agreement",
           "made": time.strftime("%Y-%m-%d")}
    (tmp / "SOURCE.json").write_text(json.dumps(src, indent=1))
    (tmp / "NOTICE").write_text(NOTICE)
    dest = Path(model_dir) / FOLDER
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return {"dir": str(dest), "bytes": total}


def fetch(model_dir: Path, on_progress: Optional[Callable[[int, int], None]] = None,
          check: Optional[Callable[[], None]] = None, keep_parts: bool = False) -> dict[str, Any]:
    """Download Ostris's decoder byte ranges (resumable, each sha256-checked) and convert them into
    <model_dir>/vae_smooth. `on_progress(done_bytes, total_bytes)`."""
    from shutter.families.h3image.convert import write_vae
    model_dir = Path(model_dir)
    check = check or (lambda: None)
    work = model_dir / ".vae_smooth.download"
    work.mkdir(parents=True, exist_ok=True)
    done = [sum(p.stat().st_size for p in work.glob("range-*.part"))]

    def tick(n: int) -> None:
        done[0] += n
        if on_progress:
            on_progress(min(done[0], DOWNLOAD_BYTES), DOWNLOAD_BYTES)

    tick(0)
    try:
        with _get(8, 8 + HEADER_LEN) as r:
            header = r.read()
    except OSError as ex:
        raise SmoothVAEError(f"could not reach Hugging Face for the Smooth VAE ({ex})") from ex
    meta = check_header(header)
    tick(8 + HEADER_LEN)
    parts = []
    for i, rg in enumerate(RANGES):
        p = work / f"range-{i}.part"
        _fetch_range(8 + HEADER_LEN + rg["start"], 8 + HEADER_LEN + rg["end"], p, rg["sha256"], tick, check)
        parts.append((rg, p))
    tmp = model_dir / f".{FOLDER}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    total = write_vae(_arrays(meta, parts), tmp, log=lambda *a: None)["bytes"]
    out = _finish(model_dir, tmp, total)
    if not keep_parts:
        shutil.rmtree(work, ignore_errors=True)
    return out


def from_file(src: Path, model_dir: Path) -> dict[str, Any]:
    """Convert a local copy of Ostris's single-file release (checked against the same pinned checksums)."""
    from shutter.families.h3image.convert import write_vae
    src = Path(src)
    if src.stat().st_size != FILE_SIZE:
        raise SmoothVAEError(f"{src} is not {FILE} at revision {REVISION[:8]} (size differs)")
    with open(src, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        meta = check_header(f.read(n))
    model_dir = Path(model_dir)
    work = model_dir / ".vae_smooth.download"
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    with open(src, "rb") as f:
        for i, rg in enumerate(RANGES):
            p = work / f"range-{i}.part"
            f.seek(8 + HEADER_LEN + rg["start"])
            left = rg["end"] - rg["start"]
            with open(p, "wb") as o:
                while left:
                    b = f.read(min(left, 16 * 1024 * 1024))
                    o.write(b)
                    left -= len(b)
            if _sha256_file(p) != rg["sha256"]:
                raise SmoothVAEError(f"{src}: a decoder range does not match its pinned checksum")
            parts.append((rg, p))
    tmp = model_dir / f".{FOLDER}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    total = write_vae(_arrays(meta, parts), tmp, log=lambda *a: None)["bytes"]
    out = _finish(model_dir, tmp, total)
    shutil.rmtree(work, ignore_errors=True)
    return out


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir")
    ap.add_argument("--from-file", default="")
    a = ap.parse_args(argv)
    if a.from_file:
        print(json.dumps(from_file(Path(a.from_file), Path(a.model_dir))))
    else:
        print(json.dumps(fetch(Path(a.model_dir), on_progress=lambda d, t: print(f"\r{d / 1e6:.0f}/{t / 1e6:.0f} MB",
                                                                                   end="", flush=True))))


if __name__ == "__main__":
    main()
