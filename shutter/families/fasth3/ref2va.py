"""FastH3 Omni references (MiniMax H3 Ref2VA): ordered pictures, videos and sounds that condition a clip.

A request names its references in order; the order is part of the request. Each one enters the model twice:

* through the prompt encoder, as MiniMax H3's presentation: per reference a label numbered per modality —
  `<Picture i>: ` plus a vision block, `<Audio j>: ` alone (a waveform never reaches the encoder), `<Video k>: ` plus one
  `<t seconds>` label and vision block per pair of frames read at 2 fps (a video with sound is labelled `<Audio j>: `
  first) — then the prompt verbatim. Vision rows carry the video tag; the tower's DeepStack rows are added after text
  layers 1-3.
* through the VAEs, as conditioning rows in the packed sequence ([text | one block per reference | audio | video],
  packing.reference_layout): a picture or video is VAE-encoded at its own size (posterior sampled under a fresh seed
  42, rounded through float16, normalized), noised to t = 0.999 and held there; a soundtrack or audio reference is
  the audio VAE's posterior mean, held clean at t = 1.0. Only the generated rows are ever stepped.

Sizes (the released checkpoint's): a picture at a 2048-pixel short edge, a video on the 768-short-edge canvas of its
own aspect ratio (at most 768 x 1344) at 24 fps, sound at 32 kHz stereo, each truncated to the clip's length.
Shuttrr caps pictures and videos at `reference_max_pixels` (default 1 MP, "full" = the trained sizes): every reference
row rides through all 50 blocks of all 8 steps, so this trades reference detail for speed and memory.

Recipes after diffusers `modular_pipelines/minimax_h3` (Apache-2.0) and FastVideo `mlx_runtime/minimax_h3_reference.py`
(Apache-2.0, revision cbe3358).
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

FPS = 24
MULTIPLE = 32
REFERENCE_IMAGE_SHORT_EDGE = 2048
CANVAS_SHORT_EDGE, CANVAS_MAX_PIXELS = 768, 768 * 1344
MIN_ASPECT, MAX_ASPECT = 0.25, 4.0
DEFAULT_REFERENCE_MAX_PIXELS = 1024 * 1024
QWEN_VIDEO_SAMPLE_FPS = 2.0
TEMPORAL_PATCH = 2
IMAGE_VISION_PIXELS = (65536, 16777216)          # MiniMax-H3 processor/preprocessor_config.json
VIDEO_VISION_PIXELS = (4096, 25165824)           # processor/video_preprocessor_config.json (over all frames)
AUDIO_RATE = 32000
ENCODE_SEED = 42
FRAMES_PER_CHUNK, LATENTS_PER_CHUNK = 17, 5
VIDEO_ENCODE_TILE, VIDEO_ENCODE_OVERLAP = 128, 32

LIMITS = {"image": 9, "video": 3, "audio": 3}
MAX_REFERENCES = 12
MIN_MEDIA_S, MAX_MEDIA_S, MAX_MEDIA_TOTAL_S = 2.0, 15.0, 15.0

#: request keys, in the Imagination Studio contract (CONNECT.md §4) and Shuttrr's own spelling
_KIND_KEYS = (("ref_picture", "image"), ("ref_image", "image"), ("ref_video", "video"), ("ref_audio", "audio"))


@dataclass
class Ref:
    kind: str                 # image | video | audio
    path: str
    name: str = ""            # the request key it came from (for messages)


@dataclass
class Prepared:
    kind: str
    image: Any = None                          # PIL picture at its encode size
    frames: Optional[np.ndarray] = None        # (T, H, W, 3) uint8 at 24 fps on its canvas
    audio: Optional[np.ndarray] = None         # (2, samples) float32 at 32 kHz
    seconds: float = 0.0

    @property
    def has_audio(self) -> bool:
        return self.audio is not None and self.audio.shape[-1] > 0


@dataclass
class Encoded:
    """What the transformer needs from the references: their geometry (packing.Reference), the visual conditioning
    latents in packed order (one (1, C, F, H, W) per picture / video) and the audio rows (one (2 L, 32) per
    sound-bearing reference)."""
    geometry: list = field(default_factory=list)
    visual: list = field(default_factory=list)
    audio: list = field(default_factory=list)


# ---------------------------------------------------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------------------------------------------------

def kind_of_key(key: str) -> Optional[str]:
    for prefix, kind in _KIND_KEYS:
        if key == prefix or key.startswith(prefix + "_"):
            return kind
    return None


def collect(inputs: Optional[dict], params: Optional[dict]) -> list[Ref]:
    """The references of a request, in order: `params.references` = [{"kind", "path"}, ...] when given, else the
    `ref_picture_N` / `ref_image_N` / `ref_video_N` / `ref_audio_N` inputs in the order the request lists them."""
    params = params or {}
    out: list[Ref] = []
    listed = params.get("references")
    if listed:
        for i, item in enumerate(listed):
            if isinstance(item, str):
                raise ValueError("each entry of `references` is {\"kind\": \"image|video|audio\", \"path\": ...}")
            kind = str(item.get("kind") or item.get("type") or "").lower()
            kind = {"picture": "image"}.get(kind, kind)
            if kind not in LIMITS:
                raise ValueError(f"reference {i + 1}: kind must be image, video or audio, got {kind!r}")
            out.append(Ref(kind, str(Path(str(item.get("path") or "")).expanduser()), f"references[{i}]"))
        return out
    for key, value in (inputs or {}).items():
        kind = kind_of_key(str(key))
        if kind and value:
            out.append(Ref(kind, str(Path(str(value)).expanduser()), str(key)))
    return out


def probe(path: str) -> dict:
    """{"duration", "width", "height", "rotation", "audio"} from ffmpeg's own report (Shuttrr ships ffmpeg, not
    ffprobe); missing fields are left out."""
    import re
    from shutter.families.fasth3.pipeline import ffmpeg_path
    try:
        err = subprocess.run([ffmpeg_path(), "-hide_banner", "-i", path], capture_output=True, text=True,
                             timeout=30).stderr
    except Exception:
        return {}
    out: dict = {"audio": bool(re.search(r"Stream #\S+.*Audio:", err))}
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if m:
        out["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = re.search(r"Stream #\S+.*Video:.*?,\s*(\d{2,5})x(\d{2,5})", err)
    if m:
        out["width"], out["height"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"rotation of (-?\d+(?:\.\d+)?) degrees", err)
    if m:
        out["rotation"] = float(m.group(1))
    return out


def probe_seconds(path: str) -> Optional[float]:
    return probe(path).get("duration")


def validate(refs: list[Ref], probe: bool = True) -> list[str]:
    """Raise on a request the released checkpoint does not take; returns notes."""
    notes: list[str] = []
    if not refs:
        raise ValueError("FastH3 Omni needs at least one reference picture or video")
    kinds = [r.kind for r in refs]
    for kind, limit in LIMITS.items():
        if kinds.count(kind) > limit:
            raise ValueError(f"FastH3 Omni takes at most {limit} {kind} references, got {kinds.count(kind)}")
    if len(refs) > MAX_REFERENCES:
        raise ValueError(f"FastH3 Omni takes at most {MAX_REFERENCES} references in all, got {len(refs)}")
    if set(kinds) == {"audio"}:
        raise ValueError("an audio reference needs at least one picture or video reference beside it")
    total = 0.0
    for r in refs:
        if not r.path or not Path(r.path).is_file():
            raise ValueError(f"reference not found ({r.name or r.kind}): {r.path}")
        if r.kind in ("video", "audio") and probe:
            secs = probe_seconds(r.path)
            if secs is None:
                notes.append(f"could not read the length of {Path(r.path).name}")
                continue
            if secs < MIN_MEDIA_S - 1e-3:
                raise ValueError(f"{r.kind} reference {Path(r.path).name} is {secs:.1f} s: references must run "
                                 f"{MIN_MEDIA_S:g}-{MAX_MEDIA_S:g} s")
            if secs > MAX_MEDIA_S + 0.05:
                notes.append(f"{Path(r.path).name} is {secs:.1f} s: only its first {MAX_MEDIA_S:g} s can be used")
            total += min(secs, MAX_MEDIA_S)
    if total > MAX_MEDIA_TOTAL_S + 0.05:
        raise ValueError(f"video and audio references add up to {total:.1f} s; at most {MAX_MEDIA_TOTAL_S:g} s in all")
    return notes


def max_pixels_of(value, width: int, height: int) -> Optional[int]:
    """`reference_max_pixels`: a number, "match" (the clip's own area) or "full" / None-like (the trained sizes)."""
    if value is None or value == "":
        return DEFAULT_REFERENCE_MAX_PIXELS
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("full", "trained", "none", "0"):
            return None
        if v == "match":
            return int(width) * int(height)
        value = int(float(v))
    value = int(value)
    if value <= 0:
        return None
    return max(MULTIPLE * MULTIPLE, value)


# ---------------------------------------------------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------------------------------------------------

def _cap(area: float, max_pixels: Optional[int]) -> float:
    return 1.0 if not max_pixels else min(1.0, (max_pixels / area) ** 0.5)


def image_size(width: int, height: int, max_pixels: Optional[int]) -> tuple[int, int]:
    """(height, width) a picture reference is encoded at: a 2048 short edge (upscaling included), capped (down only)."""
    if width > 4 * height or height > 4 * width:
        raise ValueError(f"a reference picture must be within 1:4 and 4:1, got {width}x{height}")
    scale = REFERENCE_IMAGE_SHORT_EDGE / min(width, height)
    scale *= _cap(width * scale * height * scale, max_pixels)
    return (max(MULTIPLE, round(height * scale / MULTIPLE) * MULTIPLE),
            max(MULTIPLE, round(width * scale / MULTIPLE) * MULTIPLE))


def canvas_size(width: float, height: float, max_pixels: Optional[int] = None) -> tuple[int, int]:
    """(height, width) of the 768-short-edge canvas of an aspect ratio (MiniMax H3's own rule), capped (down only)."""
    ratio = width / height
    if not MIN_ASPECT <= ratio <= MAX_ASPECT:
        raise ValueError(f"MiniMax H3 takes aspect ratios from 1:4 to 4:1, got {width}:{height}")
    w, h = (CANVAS_SHORT_EDGE * ratio, float(CANVAS_SHORT_EDGE)) if ratio >= 1 else \
        (float(CANVAS_SHORT_EDGE), CANVAS_SHORT_EDGE / ratio)
    if w * h > CANVAS_MAX_PIXELS:
        s = (CANVAS_MAX_PIXELS / (w * h)) ** 0.5
        w, h = w * s, h * s
    c = _cap(w * h, max_pixels)
    w, h = w * c, h * c
    return max(MULTIPLE, round(h / MULTIPLE) * MULTIPLE), max(MULTIPLE, round(w / MULTIPLE) * MULTIPLE)


def trim_frames(n: int) -> int:
    """Down to the VAE's complete 17n+5 chunk geometry."""
    return max(1, (n - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK) * FRAMES_PER_CHUNK + LATENTS_PER_CHUNK


def _video_size(path: str) -> tuple[int, int]:
    """Display (width, height) of a video (a quarter-turn rotation swaps the sides, as ffmpeg's autorotate does)."""
    info = probe(path)
    if "width" not in info:
        raise ValueError(f"could not read the video {Path(path).name}")
    w, h = info["width"], info["height"]
    return (h, w) if abs(round(info.get("rotation", 0) / 90)) % 2 == 1 else (w, h)


def read_frames(path: str, width: int, height: int, max_frames: int) -> np.ndarray:
    """A video's frames at 24 fps (ffmpeg's fps filter drops / repeats whole frames), LANCZOS-scaled to the canvas."""
    from shutter.families.fasth3.pipeline import ffmpeg_path
    cmd = [ffmpeg_path(), "-v", "error", "-i", path, "-an", "-vf",
           f"fps={FPS},scale={width}:{height}:flags=lanczos", "-frames:v", str(int(max_frames)),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, timeout=600)
    if raw.returncode != 0:
        raise RuntimeError(f"could not read the video {Path(path).name}: {raw.stderr.decode()[-300:]}")
    n = len(raw.stdout) // (width * height * 3)
    if n == 0:
        raise ValueError(f"no frames in {Path(path).name}")
    return np.frombuffer(raw.stdout[: n * width * height * 3], np.uint8).reshape(n, height, width, 3)


def read_audio(path: str, seconds: float) -> Optional[np.ndarray]:
    """A file's (first) sound as (2, samples) float32 at 32 kHz, at most `seconds` long; None without sound."""
    from shutter.families.fasth3.pipeline import ffmpeg_path
    cmd = [ffmpeg_path(), "-v", "error", "-i", path, "-vn", "-t", f"{seconds:.6f}", "-ac", "2",
           "-ar", str(AUDIO_RATE), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, timeout=600)
    if raw.returncode != 0 or not raw.stdout:
        return None
    a = np.frombuffer(raw.stdout, np.float32)
    a = a[: (a.size // 2) * 2].reshape(-1, 2).T
    return np.ascontiguousarray(a) if a.shape[1] else None


def prepare(refs: list[Ref], frames: int, max_pixels: Optional[int]) -> list[Prepared]:
    """Decode and size every reference, in order (`frames` = the clip's frame count)."""
    from shutter.families.h3image.refs import load_reference
    from PIL import Image
    seconds = frames / FPS
    out = []
    for r in refs:
        if r.kind == "image":
            img = load_reference(r.path)
            h, w = image_size(img.size[0], img.size[1], max_pixels)
            if img.size != (w, h):
                img = img.resize((w, h), Image.Resampling.LANCZOS)
            out.append(Prepared("image", image=img))
        elif r.kind == "video":
            sw, sh = _video_size(r.path)
            h, w = canvas_size(sw, sh, max_pixels)
            fr = read_frames(r.path, w, h, frames)
            snd = read_audio(r.path, seconds)
            out.append(Prepared("video", frames=fr, audio=snd, seconds=fr.shape[0] / FPS))
        else:
            snd = read_audio(r.path, seconds)
            if snd is None:
                raise ValueError(f"no sound in {Path(r.path).name}")
            out.append(Prepared("audio", audio=snd, seconds=snd.shape[1] / AUDIO_RATE))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Vision blocks (Qwen3-VL processor) and the presentation
# ---------------------------------------------------------------------------------------------------------------------

def smart_resize(height: int, width: int, lo: int, hi: int, frames: int = 1, factor: int = MULTIPLE) -> tuple[int, int]:
    """Qwen2-VL / Qwen3-VL smart resize (the video form counts the frames padded to the temporal patch)."""
    t = math.ceil(frames / TEMPORAL_PATCH) * TEMPORAL_PATCH if frames > 1 else 1
    hb, wb = max(factor, round(height / factor) * factor), max(factor, round(width / factor) * factor)
    if t * hb * wb > hi:
        beta = math.sqrt((frames * height * width) / hi)
        hb = max(factor, math.floor(height / beta / factor) * factor)
        wb = max(factor, math.floor(width / beta / factor) * factor)
    elif t * hb * wb < lo:
        beta = math.sqrt(lo / (frames * height * width))
        hb, wb = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return hb, wb


def patches_of(frames: list[np.ndarray]) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Two frames (a picture is doubled) to Qwen3-VL patches in merge-window order: ((N, 3*2*16*16), (1, gh, gw))."""
    from shutter.families.h3image.refs import VISION_CONFIG as c
    p, tp, m = c["patch_size"], c["temporal_patch_size"], c["spatial_merge_size"]
    if len(frames) == 1:
        frames = frames * tp
    x = np.stack([np.asarray(f, dtype=np.float32) / 255.0 for f in frames])           # (tp, H, W, 3)
    x = ((x - 0.5) / 0.5).transpose(0, 3, 1, 2)[None]                                 # (1, tp, C, H, W)
    H, W = x.shape[3], x.shape[4]
    gh, gw = H // p, W // p
    x = x.reshape(1, tp, 3, gh // m, m, p, gw // m, m, p).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(gh * gw, 3 * tp * p * p)), (1, gh, gw)


def sample_video(frames: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
    """The frames the encoder reads (2 fps, deduplicated) and one timestamp per merged pair (mean of the pair)."""
    stride = FPS / QWEN_VIDEO_SAMPLE_FPS
    idx, cur = [], 0.0
    while round(cur) < frames.shape[0]:
        if not idx or round(cur) > idx[-1]:
            idx.append(round(cur))
        cur += stride
    if len(idx) < TEMPORAL_PATCH:
        raise ValueError("a reference video must run at least 0.5 s")
    ts = [i / QWEN_VIDEO_SAMPLE_FPS for i in range(len(idx))]
    ts += [ts[-1]] * (-len(ts) % TEMPORAL_PATCH)
    picked = [frames[i] for i in idx]
    picked += [picked[-1]] * (-len(picked) % TEMPORAL_PATCH)
    stamps = [(ts[i] + ts[i + TEMPORAL_PATCH - 1]) / 2 for i in range(0, len(ts), TEMPORAL_PATCH)]
    return picked, stamps


def vision_inputs(prepared: list[Prepared]) -> list[dict]:
    """Per reference, in order: {"kind", "blocks": [(patches, grid)], "stamps": [...]} (audio has no blocks)."""
    from PIL import Image
    out = []
    for r in prepared:
        if r.kind == "image":
            w, h = r.image.size
            hb, wb = smart_resize(h, w, *IMAGE_VISION_PIXELS)
            img = r.image if (wb, hb) == (w, h) else r.image.resize((wb, hb), Image.Resampling.BICUBIC)
            out.append({"kind": "image", "blocks": [patches_of([np.asarray(img)])], "stamps": []})
        elif r.kind == "video":
            picked, stamps = sample_video(r.frames)
            h, w = picked[0].shape[:2]
            hb, wb = smart_resize(h, w, *VIDEO_VISION_PIXELS, frames=len(picked))
            if (hb, wb) != (h, w):
                picked = [np.asarray(Image.fromarray(f).resize((wb, hb), Image.Resampling.BICUBIC)) for f in picked]
            blocks = [patches_of(picked[i:i + TEMPORAL_PATCH]) for i in range(0, len(picked), TEMPORAL_PATCH)]
            out.append({"kind": "video", "blocks": blocks, "stamps": stamps, "audio": r.has_audio})
        else:
            out.append({"kind": "audio", "blocks": [], "stamps": []})
    return out


def presentation(tok, prompt_ids: list[int], items: list[dict], block_rows: list[int]) -> tuple[list[int], list[int],
                                                                                                   list[tuple]]:
    """Token ids, modality tags (1 text, 0 vision) and vision blocks [(first pad index, merged h, merged w)] of
    MiniMax H3's Ref2VA presentation. `block_rows` = merged rows of every vision block, in order."""
    from shutter.families.h3image import refs as R
    m = R.VISION_CONFIG["spatial_merge_size"]
    start, end = tok.special(R.VISION_START), tok.special(R.VISION_END)
    image_pad, video_pad = tok.special(R.IMAGE_PAD), tok.special("<|video_pad|>")
    ids: list[int] = []
    tags: list[int] = []
    blocks: list[tuple] = []
    counts = {"image": 0, "video": 0, "audio": 0}
    rows = iter(block_rows)

    def text(s: str):
        t = tok.ids(s)
        ids.extend(t)
        tags.extend([1] * len(t))

    def vision(pad: int, grid):
        _, gh, gw = grid
        k = (gh // m) * (gw // m)
        if next(rows) != k:
            raise RuntimeError("vision tower rows do not match the block")
        ids.append(start)
        blocks.append((len(ids), gh // m, gw // m))
        ids.extend([pad] * k + [end])
        tags.extend([0] * (k + 2))

    for it in items:
        if it["kind"] == "audio" or it.get("audio"):
            counts["audio"] += 1
            text(f"<Audio {counts['audio']}>: ")
        if it["kind"] == "image":
            counts["image"] += 1
            text(f"<Picture {counts['image']}>: ")
            vision(image_pad, it["blocks"][0][1])
        elif it["kind"] == "video":
            counts["video"] += 1
            text(f"<Video {counts['video']}>: ")
            for stamp, (_, grid) in zip(it["stamps"], it["blocks"]):
                text(f"<{stamp:.1f} seconds>")
                vision(video_pad, grid)
    ids.extend(int(i) for i in prompt_ids)
    tags.extend([1] * len(prompt_ids))
    return ids, tags, blocks


def encode_prompt(text_side, prompt: str, prepared: list[Prepared]):
    """The prompt encoder over the Ref2VA presentation: ((1, n, 5120) bfloat16, truncated, row tags)."""
    import mlx.core as mx
    from shutter.families.h3image import refs as R
    from shutter.families.h3image.pipeline import Tokenizer, read_rows
    from shutter.families.zimage import weights as W
    from shutter.families.zimage.model import EncoderLayer, te_causal_mask

    items = vision_inputs(prepared)
    feats, deeps, rows = [], [], []
    if any(it["blocks"] for it in items):
        comp = W.Component(text_side.dir / "vision")
        tower = R.VisionTower()
        raw = comp.load(list(comp.weight_map), nocache=True)
        tower.load_weights([R.VisionTower.remap(k, v) for k, v in raw.items()], strict=True)
        mx.eval(tower.parameters())
        del raw
        for it in items:
            for patches, grid in it["blocks"]:
                text_side.check()
                f, d = tower(mx.array(patches), grid)
                mx.eval(f, *d)
                feats.append(f)
                deeps.append(d)
                rows.append(int(f.shape[0]))
        del tower
        gc.collect()
        mx.clear_cache()
    tok = Tokenizer(text_side.dir / "tokenizer")
    pids, truncated = tok(prompt)
    ids, tags, blocks = presentation(tok, list(pids), items, rows)
    n = len(ids)
    h = read_rows(text_side.te, "embed_tokens.weight", np.array(ids, dtype=np.int32)).astype(mx.bfloat16)
    vis = np.concatenate([np.arange(b, b + gh * gw) for b, gh, gw in blocks]) if blocks else np.zeros(0, np.int64)
    vr = mx.array(vis.astype(np.int32))
    deep = None
    if blocks:
        h[vr] = mx.concatenate(feats, axis=0).astype(mx.bfloat16)
        deep = [mx.concatenate([d[j] for d in deeps], axis=0).astype(mx.bfloat16) for j in range(len(deeps[0]))]
    h = h[None]
    pos = R.mrope_cos_sin(R.mrope_positions(ids, blocks), text_side.te_cfg["head_dim"],
                          text_side.te_cfg["rope_theta"], mx.bfloat16)
    del feats, deeps
    mask = te_causal_mask(None, 1, n, mx.bfloat16)
    mx.eval(h, *pos, mask)
    for i in range(text_side.te_layers):
        text_side.check()
        layer = EncoderLayer(**text_side.te_cfg)
        W.load_into(layer, W.strip(text_side.te.load(text_side.te.names(f"layers.{i}."), nocache=True),
                                   f"layers.{i}."))
        h = layer(h, attention_mask=mask, position_embeddings=pos)
        if deep is not None and i < len(deep):
            h[:, vr] = h[:, vr] + deep[i][None]
        mx.eval(h)
        del layer
        text_side.report(0.04 * (i + 1) / text_side.te_layers, f"reading the prompt ({i + 1}/{text_side.te_layers})")
    gc.collect()
    mx.clear_cache()
    return h, truncated, tags


# ---------------------------------------------------------------------------------------------------------------------
# VAE conditioning
# ---------------------------------------------------------------------------------------------------------------------

def _image_key(cache_dir, model_dir: Path, image):
    """Cache file of one picture's latents (its exact pixels + the encoder it went through)."""
    import hashlib
    if cache_dir is None:
        return None
    h = hashlib.sha256(f"v1|{ENCODE_SEED}|{image.size}|{Path(model_dir).resolve()}|".encode())
    for f in sorted((Path(model_dir) / "video_vae").glob("*")):
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}|".encode())
    h.update(np.ascontiguousarray(np.asarray(image)).tobytes())
    return Path(cache_dir) / f"ref-{h.hexdigest()[:32]}.npy"


def _read_latents(key):
    try:
        return np.load(key) if key is not None and key.exists() else None
    except Exception:
        return None


def _write_latents(key, lat) -> None:
    import os
    if key is None:
        return
    try:
        key.parent.mkdir(parents=True, exist_ok=True)
        tmp = key.with_name(f"{key.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp, np.array(lat))
        os.replace(tmp, key)
    except Exception:
        pass


def encode_conditions(model_dir: Path, prepared: list[Prepared], patch=(1, 2, 2), check=None, cache_dir=None) -> Encoded:
    """Picture / video latents (video VAE) and sound rows (audio VAE), in packed order, plus their geometry."""
    import mlx.core as mx
    from shutter.families.fasth3 import packing as PK
    from shutter.families.fasth3.pipeline import PIXEL_MEAN, PIXEL_STD, load_audio_vae, load_video_vae
    check = check or (lambda: None)
    enc = Encoded()
    visual_needed = any(r.kind in ("image", "video") for r in prepared)
    sound_needed = any(r.has_audio for r in prepared)
    keys = [_image_key(cache_dir, model_dir, r.image) if r.kind == "image" else None for r in prepared]
    cached = [_read_latents(k) for k in keys]
    enc.cache_hits = sum(c is not None for c in cached)
    visual_needed = any(r.kind in ("image", "video") and c is None for r, c in zip(prepared, cached))
    vae = load_video_vae(Path(model_dir) / "video_vae") if visual_needed else None
    pmean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
    pstd = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    lat_by_ref: list = []
    for r, key, hit in zip(prepared, keys, cached):
        check()
        if r.kind == "audio":
            lat_by_ref.append(None)
            continue
        if hit is not None:
            lat_by_ref.append(mx.array(hit))
            continue
        cfg = vae.config
        lmean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        lstd = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        if r.kind == "image":
            px = np.asarray(r.image, dtype=np.float32).transpose(2, 0, 1)[None, :, None]
            px = (px / 255.0 - pmean) / pstd
            moments = vae._encode_clip(mx.array(px).transpose(0, 2, 3, 4, 1)).transpose(0, 4, 1, 2, 3)
        else:
            n = trim_frames(r.frames.shape[0])
            if n > r.frames.shape[0]:
                raise ValueError("a reference video must run at least 22 frames (0.9 s)")
            px = r.frames[:n].astype(np.float32).transpose(3, 0, 1, 2)[None]           # (1, 3, F, H, W)
            px = (px / 255.0 - pmean) / pstd
            # a 17-frame chunk through the causal encoder at 256-pixel tiles held ~25 GB of activations: video
            # references encode at 128-pixel tiles (overlap 32, latent-aligned), one tile and chunk at a time
            saved = (vae.tile_sample_min_height, vae.tile_sample_min_width, vae.tile_sample_min_overlap_height,
                     vae.tile_sample_min_overlap_width)
            vae.tile_sample_min_height = vae.tile_sample_min_width = VIDEO_ENCODE_TILE
            vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = VIDEO_ENCODE_OVERLAP
            try:
                moments = vae.encode(mx.array(px))
            finally:
                (vae.tile_sample_min_height, vae.tile_sample_min_width, vae.tile_sample_min_overlap_height,
                 vae.tile_sample_min_overlap_width) = saved
        c = cfg.latent_channels
        mean, logvar = moments[:, :c], mx.clip(moments[:, c:], -30.0, 20.0)
        mx.random.seed(ENCODE_SEED)                    # a fresh generator per condition, as the reference does
        lat = mean + mx.exp(0.5 * logvar) * mx.random.normal(mean.shape)
        lat = (lat.astype(mx.float16).astype(mx.float32) - lmean) / lstd
        mx.eval(lat)
        _write_latents(key, lat)
        lat_by_ref.append(lat)
        del moments, mean, logvar
        mx.clear_cache()
    del vae
    gc.collect()
    mx.clear_cache()
    avae = load_audio_vae(Path(model_dir) / "audio_vae") if sound_needed else None
    if avae is not None:
        am = mx.array(np.array(avae.config.latents_mean, np.float32)).reshape(1, 1, -1)
        asd = mx.array(np.array(avae.config.latents_std, np.float32)).reshape(1, 1, -1)
    for r, lat in zip(prepared, lat_by_ref):
        check()
        audio_latents = 0
        if r.has_audio:
            mean, _ = avae.encode(mx.array(r.audio[:, None, :]))                       # (2, 32, L)
            mean = mean.transpose(0, 2, 1)                                              # (2, L, 32)
            rows = ((mean.astype(mx.float32) - am) / asd).reshape(-1, mean.shape[-1])
            mx.eval(rows)
            enc.audio.append(rows)
            audio_latents = int(mean.shape[1])
        if r.kind == "audio":
            enc.geometry.append(PK.Reference("audio", audio_latents=audio_latents))
        else:
            _, _, f, h, w = lat.shape
            enc.visual.append(lat)
            enc.geometry.append(PK.Reference(r.kind, latent_height=int(h), latent_width=int(w), latent_frames=int(f),
                                             audio_latents=audio_latents if r.kind == "video" else 0))
    del avae
    gc.collect()
    mx.clear_cache()
    return enc


# ---------------------------------------------------------------------------------------------------------------------
# Routed attention over a reference-prefixed layout
# ---------------------------------------------------------------------------------------------------------------------

def vsa_segments(packed, latent_frames: int, latent_h: int, latent_w: int, patch=(1, 2, 2)) -> tuple:
    """[text | per reference block (a video is a token grid, the rest dense rows) | target audio | target grid]
    (FastVideo `ref2va_vsa_segments_from_layout`, the p2_multi_region policy)."""
    pt, ph, pw = patch
    segs: list = [int(packed.text_rows.shape[0])]
    for kind, rows, shape in packed.reference_segments:
        if kind == "video":
            segs.append((int(shape[0]) // pt, int(shape[1]) // ph, int(shape[2]) // pw))
        else:
            segs.append(int(rows))
    segs.append(int(packed.audio_rows.shape[0]) - int(packed.condition_audio_rows))
    segs.append((latent_frames // pt, latent_h // ph, latent_w // pw))
    return tuple(segs)


class RefRouter:
    """FastVideo's routed attention (FastH3 Omni's contract: tile 128, sparsity 0.9, every reference video its own
    sparse region keeping `ref_keep_rate` of its tiles, pictures / sounds / text dense and always attended)."""

    def __init__(self, sparsity: float, tile: int = 128, ref_keep_rate: Optional[float] = 0.1, impl: str = "auto"):
        self.sparsity, self.tile, self.keep = float(sparsity), int(tile), ref_keep_rate
        self.impl = impl if impl in ("auto", "reference", "simd", "sdpa", "nax") else "auto"
        self.geometry = None
        self.used = self.impl

    def _pick(self) -> str:
        """"auto" on an M5 = the tensor-unit kernel (same output as the reference path, ~5x the SIMD kernel's speed);
        anywhere it does not compile, or after an explicit choice, the vendored path."""
        if self.impl != "auto":
            return self.impl
        from shutter.families.fasth3.vendor.fastvideo_vsa_omni_nax import nax_available
        return "nax" if self.tile in (64, 128) and nax_available() else "auto"

    def prepare(self, packed, latent_frames: int, latent_h: int, latent_w: int, patch=(1, 2, 2)) -> None:
        import mlx.core as mx
        from shutter.families.fasth3.vendor import fastvideo_vsa_omni as vsa
        self.geometry = vsa.build_h3_segment_geometry(vsa_segments(packed, latent_frames, latent_h, latent_w, patch),
                                                      self.tile)
        mx.eval(self.geometry.tile_gather_index, self.geometry.untile_index)
        self.used = self._pick()

    def target(self, attn, x, q, k, v, frozen: int, audio: int):
        """Attention of the target rows [audio | video] (q, x) over the whole sequence (k, v), refkv.RefKV."""
        import mlx.core as mx
        from shutter.families.fasth3.model import lin
        from shutter.families.fasth3.vendor import fastvideo_vsa_omni as vsa
        g, rows, total = self.geometry, q.shape[2], k.shape[2]
        if g is None or g.total_seq_length != total or self.sparsity <= 0:
            return attn.dense(q, k, v)
        heads, dim = attn.heads, attn.head_dim
        gate = lin(attn.to_gate_compress, x[0]).astype(x.dtype).reshape(rows, heads, dim)
        keep = self.keep if len(g.video_tile_spans) > 1 else None
        pad = mx.zeros((frozen, heads, dim), dtype=q.dtype)
        out = vsa.h3_vsa_attention(mx.concatenate([pad, q[0].transpose(1, 0, 2)]), k[0].transpose(1, 0, 2),
                                   v[0].transpose(1, 0, 2), g, sparsity=self.sparsity, exempt=True,
                                   gate_compress=mx.concatenate([pad.astype(gate.dtype), gate]), impl=self.used,
                                   ref_keep_rate=keep, dense_query_rows=(frozen, frozen + audio))
        return out[frozen:].reshape(1, rows, heads * dim)

    def __call__(self, attn, x, q, k, v):
        from shutter.families.fasth3.model import lin
        from shutter.families.fasth3.vendor import fastvideo_vsa_omni as vsa
        g = self.geometry
        rows = q.shape[2]
        if g is None or g.total_seq_length != rows or self.sparsity <= 0:
            return attn.dense(q, k, v)
        heads, dim = attn.heads, attn.head_dim
        compress = lin(attn.to_gate_compress, x[0]).astype(x.dtype).reshape(rows, heads, dim)
        keep = self.keep if len(g.video_tile_spans) > 1 else None
        out = vsa.h3_vsa_attention(q[0].transpose(1, 0, 2), k[0].transpose(1, 0, 2), v[0].transpose(1, 0, 2), g,
                                   sparsity=self.sparsity, exempt=True, gate_compress=compress, impl=self.used,
                                   ref_keep_rate=keep)
        return out.reshape(1, rows, heads * dim)


def estimate_rows(refs: list[Ref], frames: int, max_pixels: Optional[int]) -> tuple[int, int]:
    """(transformer rows, prompt-encoder vision rows) the references add, from file headers only (memory estimates)."""
    dit = enc = 0
    seconds = frames / FPS
    for r in refs:
        try:
            if r.kind == "image":
                from PIL import Image
                with Image.open(r.path) as im:
                    w, h = im.size
                hh, ww = image_size(w, h, max_pixels)
                dit += (hh // 32) * (ww // 32)
                enc += (hh // 32) * (ww // 32)
            elif r.kind == "video":
                sw, sh = _video_size(r.path)
                hh, ww = canvas_size(sw, sh, max_pixels)
                secs = min(seconds, probe_seconds(r.path) or seconds)
                n = trim_frames(max(22, int(secs * FPS)))
                lf = (n - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2
                dit += lf * (hh // 32) * (ww // 32) + int(2 * 40 * secs)
                blocks = math.ceil(secs * QWEN_VIDEO_SAMPLE_FPS / TEMPORAL_PATCH)
                hb, wb = smart_resize(hh, ww, *VIDEO_VISION_PIXELS, frames=blocks * TEMPORAL_PATCH)
                enc += blocks * (hb // 32) * (wb // 32)
            else:
                secs = min(seconds, probe_seconds(r.path) or seconds)
                dit += int(2 * 40 * secs)
        except Exception:
            dit += 1024
    return dit, enc
