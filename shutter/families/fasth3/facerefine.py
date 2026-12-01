"""Face fix for FastH3: re-render the face of a finished clip at a bigger size and paste it back.

FastH3 draws small faces (a person in a medium shot, the face ~1/5 of the frame) with soft, garbled eyes and teeth.
This pass fixes them on the same take:

1. find the face on every frame (Apple Vision, the same small Swift helper as Qwen's preserve_face), smooth the
   centre over time and cut one square crop of 2.5x the face height;
2. resize the crop clip to a square canvas (512 or 768 px) and encode it with the video VAE, one 17-frame chunk and
   one tile at a time (memory stays small);
3. noise the crop latents to one of FastH3's own late rungs and denoise from there with the same prompt, the clip's
   own sound held fixed so the mouth keeps following the same speech: 1 step (default) or 2 ("stronger");
3 steps and more start to change who the person is, so they are not offered;
4. decode, match the colours inside the face and paste back under a feathered oval around the face only.

The method follows github.com/Carasibana/ComfyUI-H3-FaceRefine (MIT); this is a separate implementation for
Shuttrr's MLX FastH3 code (nothing copied).

Skipped cleanly (the clip is returned unchanged, a note says why) when no face is found on enough frames, the face is
already large enough for the canvas, the face detector cannot run, or there is not enough free memory.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

GB = 1 << 30

#: refine steps -> the schedule rung the crop is noised to (FastH3's 8 trained rungs; sigma 0.59 / 0.77)
STEP_RUNG = {1: 7, 2: 6}
STRENGTHS = {"off": 0, "on": 1, "strong": 2}
CANVASES = (768, 512)
CROP_SCALE = 2.5                 # crop side = 2.5 x the face height
MIN_FOUND = 0.25                 # skip unless a face is seen on at least this share of frames
MIN_UPSCALE = 1.15               # skip when the crop is already this close to the canvas size (the face is big)
HEADROOM = int(1.5 * GB)
ENCODE_TILE = 128         # kept free on top of the pass's measured peak

#: peak MLX memory of the whole pass by canvas (bytes), measured on the Studio (M5 Max) with 4-bit stream_tight,
#: bf16 encoder with 128 px tiles: 512 -> 4.53 GB (1 step; 4.74 GB 2 steps; encode 3.9, decode 2.2), 768 -> 8.07 GB
#: (shutter-ref/sync/fasth3/RESULTS-face-refine.md)
PASS_PEAK = {768: int(8.1 * GB), 512: int(4.8 * GB)}
#: the canvas used unless a request asks for another: 512 looked as good as 768 on a 130 px face (sharper eyes, the
#: 768 crop closed one eye at 4 s) for about half the time and memory
DEFAULT_CANVAS = 512


#: measured seconds for the whole pass at 512 on a 124-frame clip (Mac Studio M5 Max, 40 GPU cores): 1 step 79 s,
#: 2 steps 84 s
PASS_SECONDS = {1: 79.0, 2: 84.0}
PASS_CORES = 40


def expected_seconds(steps: int, gpu_cores: int) -> Optional[float]:
    """The pass's time on a Mac with this many GPU cores, scaled from the measured run (an upper-bound guess: part
    of the pass is the SSD and the CPU)."""
    if steps not in PASS_SECONDS or not gpu_cores:
        return None
    return PASS_SECONDS[steps] * PASS_CORES / float(gpu_cores)


def strength_of(value: Any) -> int:
    """Request param / option `face_fix` -> refine steps: off/false/0 -> 0, on/true/1 -> 1, strong/stronger/2 -> 2."""
    if value is None:
        return 1
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        n = int(value)
        if n not in (0, 1, 2):
            raise ValueError("face_fix steps must be 0, 1 or 2 (more starts to change who the person is)")
        return n
    v = str(value).strip().lower()
    if v in ("off", "false", "no", "0", "none", ""):
        return 0
    if v in ("on", "true", "yes", "1", "recommended", "normal"):
        return 1
    if v in ("strong", "stronger", "2"):
        return 2
    raise ValueError(f"face_fix must be off, on or strong, got {value!r}")


def pick_canvas(available: int, total: int, want: int = DEFAULT_CANVAS) -> Optional[int]:
    """The canvas to use: `want` (default 512) when its measured peak plus headroom fits what is free now, never
    counting more than 65% of the Mac (so a test that simulates a smaller Mac with SHUTTER_TEST_TOTAL_GB gets the small
    Mac's answer); a 768 request falls back to 512 when 768 does not fit. None = skip."""
    room = min(int(available), int(0.65 * total)) if total else int(available)
    for c in (want, 512) if want != 512 else (512,):
        if PASS_PEAK[c] + HEADROOM <= room:
            return c
    return None


def offered(total: int) -> bool:
    """Whether a Mac of this size gets the switch at all (recommended, on): the small canvas fits with headroom."""
    return total > 0 and PASS_PEAK[512] + HEADROOM <= int(0.65 * total)


def smooth_boxes(dets: list, width: int, height: int, scale: float = CROP_SCALE, sigma: float = 3.0):
    """Per-frame face boxes (cx, cy, w, h) or None -> one square crop per frame [(x0, y0, side)], the face height and
    width (medians) and how many frames had a face. Missing frames are filled in; the centre is smoothed over time
    and the side is the same on every frame (no breathing)."""
    n = len(dets)
    ok = [i for i, d in enumerate(dets) if d is not None]
    if not ok:
        return None, 0.0, 0.0, 0
    idx = np.arange(n)
    cx = np.interp(idx, ok, [dets[i][0] for i in ok])
    cy = np.interp(idx, ok, [dets[i][1] for i in ok])
    fh = float(np.median([dets[i][3] for i in ok]))
    fw = float(np.median([dets[i][2] for i in ok]))
    r = 9
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()

    def pad(a):
        return np.concatenate([np.full(r, a[0]), a, np.full(r, a[-1])])

    cx = np.convolve(pad(cx), k, "valid")
    cy = np.convolve(pad(cy), k, "valid")
    side = float(min(scale * fh, height, width))
    x0 = np.clip(cx - side / 2, 0, width - side)
    y0 = np.clip(cy - side / 2, 0, height - side)
    return [(float(a), float(b), side) for a, b in zip(x0, y0)], fh, fw, len(ok)


def detect_faces(frames: np.ndarray, max_side: int = 640) -> list:
    """(cx, cy, w, h) of the largest face per frame in full-frame pixels, or None. Frames are shrunk to `max_side`
    for the detector (faster; boxes scaled back)."""
    from PIL import Image

    from shutter.families.qwenimage.face import detect
    h, w = frames.shape[1:3]
    f = min(1.0, max_side / max(h, w))
    small = [np.asarray(Image.fromarray(fr).resize((max(1, round(w * f)), max(1, round(h * f))),
                                                   Image.Resampling.BILINEAR)) if f < 1 else fr for fr in frames]
    out = []
    for faces in detect(small):
        if not faces:
            out.append(None)
            continue
        x, y, bw, bh = (float(v) / f for v in faces[0]["box"])
        out.append((x + bw / 2, y + bh / 2, bw, bh))
    return out


def crop_frames(frames: np.ndarray, boxes: list, canvas: int) -> np.ndarray:
    from PIL import Image
    out = np.empty((len(frames), canvas, canvas, 3), np.uint8)
    for i, (fr, (x0, y0, s)) in enumerate(zip(frames, boxes)):
        out[i] = np.asarray(Image.fromarray(fr).transform((canvas, canvas), Image.Transform.EXTENT,
                                                          (x0, y0, x0 + s, y0 + s), Image.Resampling.BICUBIC))
    return out


def encode_crops(vae, crops: np.ndarray, check: Callable[[], None] = lambda: None):
    """Crop clip (F, c, c, 3) uint8 -> normalised latents (1, C, F', c/16, c/16) as the transformer sees them.

    One 17-frame chunk and one encoder tile at a time, each evaluated before the next: building the whole clip's
    graph at once (the prototype) peaked at 27 GB for a 768 crop."""
    import mlx.core as mx

    from shutter.families.fasth3.pipeline import KEYFRAME_ENCODE_SEED, PIXEL_MEAN, PIXEL_STD
    cfg = vae.config
    L = cfg.clip_length
    # 128 px encoder tiles: the encoder's working memory grows with the tile area (17 frames deep); measured on one
    # 17-frame chunk: 256 px tiles 14.7 GB, 128 px tiles 7.1 GB (any canvas)
    vae.tile_sample_min_height = vae.tile_sample_min_width = ENCODE_TILE
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = ENCODE_TILE // 4
    # bfloat16 encoder: about twice as fast and ~3 GB less than float32 at 128 px tiles; the refine step redraws
    # the detail anyway (the moments are cast back to float32 before sampling)
    from mlx.utils import tree_map
    vae.encoder.update(tree_map(lambda a: a.astype(mx.bfloat16), vae.encoder.parameters()))
    vae.quant_conv.update(tree_map(lambda a: a.astype(mx.bfloat16), vae.quant_conv.parameters()))
    pm, ps = np.array(PIXEL_MEAN, np.float32), np.array(PIXEL_STD, np.float32)
    ratio = cfg.spatial_compression_ratio
    F = crops.shape[0]
    moments = []
    for i in range(-(-F // L)):
        check()
        idx = np.minimum(np.arange(i * L, (i + 1) * L), F - 1)          # the last chunk repeats the last frame
        x = mx.array(((crops[idx].astype(np.float32) / 255.0 - pm) / ps)[None]).astype(mx.bfloat16)   # (1, L, H, W, 3)
        hh, ww = x.shape[2], x.shape[3]
        y_idx, y_len, y_ov = vae._split_tiles(hh, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
        x_idx, x_len, x_ov = vae._split_tiles(ww, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)
        rows = []
        for yp, yl in zip(y_idx, y_len):
            row = []
            for xp, xl in zip(x_idx, x_len):
                t = vae.quant_conv(vae.encoder(x[:, :, yp:yp + yl, xp:xp + xl, :])).astype(mx.float32)
                mx.eval(t)
                row.append(t)
                mx.clear_cache()
            rows.append(row)
        m = vae._stitch_tiles(rows, [o // ratio for o in y_ov], [o // ratio for o in x_ov], 2, 3)
        mx.eval(m)
        moments.append(m)
        del x, rows
        mx.clear_cache()
    m = mx.concatenate(moments, axis=1)
    if cfg.token_drop:
        m = m[:, :-cfg.token_drop]
    c = cfg.latent_channels
    mean, logvar = m[..., :c], mx.clip(m[..., c:], -30.0, 20.0)
    mx.random.seed(KEYFRAME_ENCODE_SEED)
    lat = mean + mx.exp(0.5 * logvar) * mx.random.normal(mean.shape)
    lat = lat.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)   # as the keyframe encode does
    lmean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
    lstd = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
    out = (lat - lmean) / lstd
    mx.eval(out)
    return out


def face_mask(side: int, fh: float, fw: float) -> np.ndarray:
    """Soft oval around the face at the crop centre, side x side float in [0, 1]."""
    from PIL import Image, ImageFilter
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32) + 0.5
    rx, ry = max(fw * 0.62, fh * 0.5), fh * 0.72
    cy = side / 2 - fh * 0.03                      # the box centre sits near the nose: lift a little
    m = ((((xx - side / 2) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0).astype(np.float32)
    img = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(4.0, 0.12 * fh)))
    return np.asarray(img, np.float32) / 255.0


def composite(frames: np.ndarray, refined: np.ndarray, boxes: list, fh: float, fw: float) -> np.ndarray:
    """Paste each refined crop back (colour matched inside the face). Returns new frames."""
    from PIL import Image
    out = frames.copy()
    side = int(round(boxes[0][2]))
    mask = face_mask(side, fh, fw)
    for i, (x0, y0, _) in enumerate(boxes):
        x0, y0 = int(round(x0)), int(round(y0))
        r = np.asarray(Image.fromarray(refined[i]).resize((side, side), Image.Resampling.LANCZOS), np.float32)
        region = out[i, y0:y0 + side, x0:x0 + side].astype(np.float32)
        hh, ww = region.shape[:2]
        r, m = r[:hh, :ww], mask[:hh, :ww]
        wsum = m.sum() + 1e-6
        for c in range(3):
            mu_r = (r[..., c] * m).sum() / wsum
            mu_b = (region[..., c] * m).sum() / wsum
            sd_r = np.sqrt(((r[..., c] - mu_r) ** 2 * m).sum() / wsum) + 1e-3
            sd_b = np.sqrt(((region[..., c] - mu_b) ** 2 * m).sum() / wsum) + 1e-3
            r[..., c] = (r[..., c] - mu_r) * (sd_b / sd_r) + mu_b
        mixed = region * (1 - m[..., None]) + np.clip(r, 0, 255) * m[..., None]
        out[i, y0:y0 + hh, x0:x0 + ww] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return out


@dataclass
class FaceFixResult:
    frames: np.ndarray
    applied: bool
    note: str
    info: dict[str, Any] = field(default_factory=dict)


def run(pipe, prompt: str, frames: np.ndarray, audio, rung: str, seed: int, steps: int = 1,
        canvas: Optional[int] = None, available: Optional[int] = None, total: Optional[int] = None,
        want: Optional[int] = None, detector: Callable[[np.ndarray], list] = detect_faces) -> FaceFixResult:
    """The face fix on decoded frames (F, H, W, 3) uint8. `audio` = the clip's final audio latents (held fixed)."""
    import mlx.core as mx
    t0 = time.time()
    info: dict[str, Any] = {"steps": steps}

    def skip(why: str) -> FaceFixResult:
        info["seconds"] = round(time.time() - t0, 1)
        return FaceFixResult(frames, False, f"face fix skipped: {why}", info)

    if steps not in STEP_RUNG:
        return skip("steps must be 1 or 2")
    if canvas is None:                   # (a given canvas skips the memory check: tests and benchmarks)
        if available is None or total is None:
            from shutter.core.catalog import total_memory
            from shutter.core.memory import default_probe
            total = total_memory() if total is None else total
            available = default_probe().sample().available if available is None else available
        canvas = pick_canvas(available, total, want or DEFAULT_CANVAS)
        info["available_gb"] = round(available / GB, 1)
        if canvas is None:
            return skip(f"not enough free memory ({available / GB:.1f} GB free, needs "
                        f"{(PASS_PEAK[512] + HEADROOM) / GB:.1f} GB)")
    info["canvas"] = canvas
    pipe.report(0.965, "face fix: finding the face")
    td = time.time()
    try:
        dets = detector(frames)
    except Exception as e:  # noqa: BLE001 - optional pass, never fails the request
        return skip(f"the face detector could not run ({str(e)[:120]})")
    H, W = frames.shape[1:3]
    boxes, fh, fw, found = smooth_boxes(dets, W, H)
    info.update(detect_s=round(time.time() - td, 1), faces_found=found, frames=len(frames))
    if boxes is None or found < MIN_FOUND * len(frames):
        return skip(f"no face on enough frames ({found} of {len(frames)})")
    side = boxes[0][2]
    info.update(face_h_px=round(fh, 1), crop_px=round(side, 1))
    if side * MIN_UPSCALE >= canvas:
        return skip(f"the face is already large ({fh:.0f} px tall): nothing to gain")
    pipe.check()

    # -- encode
    from shutter.families.fasth3.pipeline import load_video_vae
    pipe.meter.mark("face_encode")
    pipe.report(0.97, "face fix: reading the face")
    te = time.time()
    # (taking the crop from the clip's own latents instead, upsampled, was tried: it leaves a grid pattern on the face)
    crops = crop_frames(frames, boxes, canvas)
    vae = load_video_vae(pipe.dir / "video_vae")
    x0 = encode_crops(vae, crops, pipe.check)
    del vae, crops
    gc.collect()
    mx.clear_cache()
    info["encode_s"] = round(time.time() - te, 1)

    # -- refine from the late rung
    from shutter.families.fasth3 import packing as PK
    from shutter.families.fasth3.model import Router, rotary_tables
    from shutter.families.fasth3.pipeline import _clear_loras
    from shutter.families.fasth3.schedule import Schedule
    cfg = pipe.cfg
    _, C, lf, lh, lw = x0.shape
    al = audio.shape[0] // PK.AUDIO_CHANNELS
    text, _, tags = pipe._encode_cached(prompt, [])
    packed = PK.layout(tags, lf, lh, lw, al, cfg.patch_size, ())
    nodes = tuple(n / 1000.0 for n in pipe.contract["dmd_denoising_steps"])
    vs = Schedule(float(pipe.contract.get("video_scheduler_shift", 10.0)), 0, nodes=nodes)
    k0 = STEP_RUNG[steps]
    sig = float(vs.sigmas[k0])
    info["sigma"] = round(sig, 3)
    rows = PK.patchify(x0.astype(mx.float32), cfg.patch_size)
    del x0
    mx.random.seed(int(seed) + 1)
    video = sig * mx.random.normal(rows.shape).astype(mx.float32) + (1.0 - sig) * rows
    del rows
    table, plan = PK.timestep_plan(packed, vs.timesteps, [PK.AUDIO_CONDITION_TIMESTEP] * len(vs))
    plan_np = [np.asarray(p.tolist()) for p in plan]
    rope = rotary_tables(cfg, packed.position_ids)
    sparse = float(pipe.contract.get("vsa_sparsity", 0.0)) \
        if pipe.contract.get("attention_backend") == "VIDEO_SPARSE_ATTN_H3" else 0.0
    router = Router(sparse, int(pipe.contract.get("vsa_tile_size", 64)), "flash") if sparse > 0 else None
    if router is not None:
        router.prepare(packed, lf, lh, lw, cfg.patch_size)
    mx.eval(video, audio, *rope)
    tr = time.time()
    dit, blocks, release = pipe.dit(rung)
    if blocks is None:
        _clear_loras(dit)
    step_s = []
    try:
        text_rows = dit.refine_text(text)
        temb = dit.temb(table)
        mx.eval(text_rows, temb)
        for k in range(k0, len(vs)):
            pipe.check()
            pipe.meter.mark(f"face_refine:{k}")
            pipe.report(0.975, f"face fix: step {k - k0 + 1} of {len(vs) - k0}")
            ts = time.time()
            v_out, _ = dit.forward(video, audio, text_rows, temb, plan_np[k], packed, rope, router, blocks)
            video = vs.step(k, v_out, video)
            mx.eval(video)
            step_s.append(round(time.time() - ts, 1))
    finally:
        release()
    del dit, blocks, text_rows, temb
    gc.collect()
    mx.clear_cache()
    info.update(refine_s=round(time.time() - tr, 1), step_s=step_s)
    lat = PK.unpatchify(video, lf, lh, lw, C, cfg.patch_size)
    mx.eval(lat)

    # -- decode (the layer-by-layer decoder: one ViT block in memory at a time) and paste back
    from shutter.families.fasth3.vae_video import load_video_decoder
    pipe.meter.mark("face_decode")
    pipe.report(0.985, "face fix: drawing the face")
    tdec = time.time()
    dec = load_video_decoder(pipe.dir, batch=1, stream_layers=True)
    refined = dec.frames_layerwise(lat)
    del dec, lat
    gc.collect()
    mx.clear_cache()
    info["decode_s"] = round(time.time() - tdec, 1)
    out = composite(frames, refined[:len(frames)], boxes, fh, fw)
    info["seconds"] = round(time.time() - t0, 1)
    label = "stronger, 2 steps" if steps == 2 else "1 step"
    return FaceFixResult(out, True, f"face fix: face re-drawn at {canvas}x{canvas} ({label}, "
                                    f"face {fh:.0f} px tall, {info['seconds']:.0f} s)", info)
