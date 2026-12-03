"""Optional face preserve for Qwen-Image-Edit (adapter param `preserve_face`, off by default).

The edit model redraws the whole picture, so skin texture, freckles and small identity details drift. This puts the
reference picture's face back onto the edited picture:

1. find the face and its landmarks in both pictures (Apple Vision, through a tiny Swift helper built on first use);
2. align the reference face to the edited one with a similarity transform fitted on the landmarks (least squares);
3. blend it in under a feathered ellipse around the landmarks.

Modes:
  "full"   the reference face, its colours matched to the edited picture inside the mask (mean / std per channel),
           so the new lighting is kept but the skin is the original skin
  "detail" only the reference face's fine texture (picture minus a blur) is added to the edited face: the edit's
           colours and light stay, pores / freckles come back

`face_strength` (0..1, default 1) scales the mask. Nothing is changed when either picture has no face, or when the
landmarks do not fit a similarity transform well (the pose changed): a note says why.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("full", "detail")


def bundled_helper() -> Optional[Path]:
    """The face helper the app build ships pre-compiled (app/scripts/build_app.sh: <engine>/bin/shuttrr-facedetect),
    so Macs without Apple's command line tools (no swiftc) still get face tracking."""
    exe = HERE.parent.parent.parent / "bin" / "shuttrr-facedetect"
    if exe.is_file() and os.access(exe, os.X_OK):
        return exe
    return None


def helper_path() -> Optional[Path]:
    """The face helper: the app's pre-compiled one, else built with swiftc into <shutter home>/bin on first use (None
    if neither is possible)."""
    exe = bundled_helper()
    if exe is not None:
        return exe
    home = Path(os.environ.get("SHUTTER_HOME") or "~/.shutter").expanduser()
    src = HERE / "facedetect.swift"
    out = home / "bin" / "qwen-facedetect"
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    swiftc = shutil.which("swiftc") or ("/usr/bin/swiftc" if Path("/usr/bin/swiftc").exists() else None)
    if not swiftc:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    r = subprocess.run([swiftc, "-O", str(src), "-o", str(tmp)], capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not tmp.exists():
        return None
    tmp.replace(out)
    return out


def detect(images: list[np.ndarray]) -> list[list[dict]]:
    """Faces for each [h, w, 3] uint8 picture: [{"box": [x, y, w, h], "points": (N, 2) array}, ...], largest first."""
    from PIL import Image
    exe = helper_path()
    if exe is None:
        raise RuntimeError("no face detector (needs macOS with swiftc for Apple Vision)")
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, im in enumerate(images):
            p = Path(td) / f"{i}.png"
            Image.fromarray(im).save(p)
            paths.append(str(p))
        r = subprocess.run([str(exe)], input="\n".join(paths) + "\n", capture_output=True, text=True, timeout=120)
    out = []
    for line in r.stdout.splitlines():
        d = json.loads(line)
        out.append([{"box": f["box"], "points": np.asarray(f["points"], dtype=np.float64).reshape(-1, 2)}
                    for f in d["faces"]])
    if len(out) != len(images):
        raise RuntimeError(f"face helper failed: {r.stderr.strip()[:200]}")
    return out


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """2x3 matrix A with dst ~= A @ [src, 1] (rotation, uniform scale, shift; Umeyama), and the RMS error in pixels."""
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    cov = d0.T @ s0 / len(src)
    u, sv, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    D = np.diag([1.0, d])
    R = u @ D @ vt
    scale = (sv * np.diag(D)).sum() / max(1e-9, (s0 ** 2).sum() / len(src))
    t = md - scale * R @ ms
    A = np.hstack([scale * R, t[:, None]])
    err = float(np.sqrt((((src @ A[:, :2].T + A[:, 2]) - dst) ** 2).sum(1).mean()))
    return A, err


def _gauss1d(a: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    r = max(1, int(3 * sigma + 0.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    ap = np.pad(a, pad, mode="edge")
    out = np.zeros_like(a, dtype=np.float32)
    n = a.shape[axis]
    for i, kv in enumerate(k):
        out += kv * np.take(ap, np.arange(i, i + n), axis=axis)
    return out


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of a float array ([h, w] or [h, w, c])."""
    sigma = float(sigma)
    return _gauss1d(_gauss1d(a.astype(np.float32), sigma, 0), sigma, 1)


def ellipse_mask(h: int, w: int, pts: np.ndarray, grow: float = 1.25, feather: float = 0.12) -> np.ndarray:
    """A soft ellipse (0..1) around landmark points, grown and moved up a little to cover the forehead."""
    c = pts.mean(0)
    rx = (pts[:, 0].max() - pts[:, 0].min()) / 2 * grow
    ry = (pts[:, 1].max() - pts[:, 1].min()) / 2 * grow * 1.25
    c = c - np.array([0.0, ry * 0.18])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - c[0]) / max(rx, 1)) ** 2 + ((yy - c[1]) / max(ry, 1)) ** 2)
    hard = (r <= 1.0).astype(np.float32)
    return np.clip(_blur(hard, max(1.0, feather * 2 * rx)), 0.0, 1.0)


def warp(img: np.ndarray, A: np.ndarray, out_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """img warped by A (src -> dst pixels) onto an out_hw canvas, and the valid-pixel mask."""
    from PIL import Image
    M = np.vstack([A, [0, 0, 1]])
    inv = np.linalg.inv(M)[:2].ravel()              # PIL maps output pixels back to input pixels
    h, w = out_hw
    im = Image.fromarray(img).transform((w, h), Image.AFFINE, tuple(inv), resample=Image.BICUBIC)
    ok = Image.fromarray(np.full(img.shape[:2], 255, np.uint8)).transform((w, h), Image.AFFINE, tuple(inv),
                                                                          resample=Image.BILINEAR)
    return np.asarray(im), np.asarray(ok, dtype=np.float32) / 255.0


def preserve(ref: np.ndarray, out: np.ndarray, mode: str = "full", strength: float = 1.0,
             max_err_frac: float = 0.06) -> tuple[np.ndarray, str]:
    """Put the reference face back on the edited picture. Returns (picture, note)."""
    if mode not in MODES:
        raise ValueError(f"preserve_face must be one of {', '.join(MODES)} (or true = full)")
    try:
        fr, fo = detect([ref, out])
    except Exception as e:  # noqa: BLE001 - optional feature, never fails the request
        return out, f"preserve_face skipped: {e}"
    if not fr or not fo:
        return out, "preserve_face skipped: no face found in " + ("the reference" if not fr else "the edited picture")
    pr, po = fr[0]["points"], fo[0]["points"]
    if len(pr) < 10 or len(pr) != len(po):
        return out, "preserve_face skipped: face landmarks missing"
    A, err = similarity(pr, po)
    face_w = po[:, 0].max() - po[:, 0].min()
    if err > max_err_frac * face_w:
        return out, (f"preserve_face skipped: the face moved or turned too much to align "
                     f"(landmark error {err:.1f} px, limit {max_err_frac * face_w:.1f} px)")
    h, w = out.shape[:2]
    wr, ok = warp(ref, A, (h, w))
    m = ellipse_mask(h, w, po) * ok * float(np.clip(strength, 0.0, 1.0))
    o = out.astype(np.float32) / 255.0
    r = wr.astype(np.float32) / 255.0
    if mode == "detail":
        sig = max(2.0, face_w / 50.0)
        res = o + (r - _blur(r, sig)) * m[..., None]
    else:
        core = m > 0.5
        if core.sum() > 50:
            mu_r, sd_r = r[core].mean(0), r[core].std(0) + 1e-4
            mu_o, sd_o = o[core].mean(0), o[core].std(0) + 1e-4
            r = (r - mu_r) / sd_r * sd_o + mu_o
        res = o * (1 - m[..., None]) + r * m[..., None]
    res = np.clip(res * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return res, f"preserve_face {mode}: aligned on {len(po)} landmarks (error {err:.1f} px), strength {strength:g}"
