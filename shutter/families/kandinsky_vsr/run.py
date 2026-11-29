"""Kandinsky 6.0 VSR 2.0 for one clip, staged so only one big model is in memory at a time.

Same arithmetic as pipeline.Kandinsky6SRVideoPipeline (the diffusers Kandinsky6SRPipeline.__call__), in this order:

    1. encode   the KVAE encoder (0.55 GB) over the whole clip, causal temporal chunks; then freed
    2. upscale  the latent upscaler for the factor (x2: 1.5 GB, x4: 2.9 GB) over each latent tile; then freed
    3. denoise  the SR transformer (3.2 GB): noise mix, 2 Piflow steps per tile; then freed
    4. decode   the KVAE decoder (2.9 GB), causal chunks per tile, blended into the output with Hann windows

Each tile's latents between stages are small (31 x 32 x 48 x 64 bf16 = 6 MB for a 121-frame 512x768 tile), so the
staging costs nothing but the loads. The per-tile noise comes from mx.random seeded per tile chunk, so a different
memory step never changes the clip.

Input frames: the clip is cut to 1 + 4k frames (the K-VAE stride; the dropped tail frames are reported) and its size
is padded bottom/right with mirrored pixels to a multiple of 16, the way upstream kandy-sr does, then the output is
cropped back to exactly source x scale.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

GB = 1024**3


class Stages:
    """Seconds and MLX peak per stage."""

    def __init__(self):
        self.records: list[dict[str, Any]] = []
        self._n, self._t = None, 0.0

    def mark(self, name):
        import mlx.core as mx
        self.close()
        self._n, self._t = name, time.time()
        mx.reset_peak_memory()

    def close(self):
        import mlx.core as mx
        if self._n is not None:
            self.records.append({"stage": self._n, "seconds": round(time.time() - self._t, 2),
                                 "peak_bytes": int(mx.get_peak_memory())})
        self._n = None

    def peak(self) -> int:
        self.close()
        return max((r["peak_bytes"] for r in self.records), default=0)


def _free():
    import mlx.core as mx
    gc.collect()
    mx.clear_cache()


def fit_frames(n: int) -> int:
    return 1 + 4 * ((n - 1) // 4) if n >= 1 else 0


def upscale_clip(model_dir: Path, frames_u8: np.ndarray, scale: float, *, seed: int = 0, steps: int = 2,
                 lq_noise_scale: float = 0.7, min_overlap: float = 0.2, tiles_batch: int = 1,
                 attention: Optional[str] = None, encode_chunk: int = 4, decode_chunk: int = 1,
                 report: Callable[[float, str], None] = lambda p, s: None, check: Callable[[], None] = lambda: None,
                 stages: Optional[Stages] = None, canvas_dir: Optional[Path] = None):
    """frames_u8 [F, H, W, 3] uint8 (F = 1 + 4k) -> (number of frames, (H*s, W*s), an iterator of uint8 frames).
    The blend canvas (F x H*s x W*s x 3 float32: 4.6 GB for 121 frames at 1536x2048) lives in a file in
    `canvas_dir` when given, so it is paged to the SSD as a file instead of growing the process (and swap)."""
    import mlx.core as mx
    from shutter.families.kandinsky_vsr import pipeline as VP
    from shutter.families.kandinsky_vsr.kvae import KVAE
    from shutter.families.kandinsky_vsr.kvae_weights import load_safetensors as load_kvae
    from shutter.families.kandinsky_vsr.scheduler import PiflowScheduler
    from shutter.families.kandinsky_vsr.weights import load_transformer, load_upscaler
    st = stages or Stages()
    d = Path(model_dir)
    vae_cfg = json.loads((d / "vae" / "config.json").read_text())
    vae_file = d / "vae" / "diffusion_pytorch_model.safetensors"
    sf = float(vae_cfg.get("scaling_factor", 0.910344004631042))
    F, H0, W0, _ = frames_u8.shape
    if (F - 1) % 4:
        raise ValueError(f"the clip needs 1 + 4k frames, got {F}")
    snap = 16
    video = frames_u8.astype(np.float32) / 127.5 - 1.0                       # [-1, 1]
    if scale == 2.25:
        th, tw = VP.pre_upscale_size(H0, W0, snap)
        video = np.array(VP.bilinear_resize(mx.array(video), (th, tw)))
        tiling, out_h, out_w = 2, th * 2, tw * 2
    else:
        tiling, out_h, out_w = int(scale), H0 * int(scale), W0 * int(scale)
    H, W = video.shape[1:3]
    ph, pw = (-H) % snap, (-W) % snap
    if ph or pw:
        video = np.pad(video, ((0, 0), (0, ph), (0, pw), (0, 0)), mode="reflect")
    H, W = video.shape[1:3]
    plan = VP.plan_tiles(H, W, tiling, VP.DEFAULT_TILE_SIZES, snap, min_overlap)
    s = plan["tiling_scale"]
    bh, bw = plan["base"]
    th_, tw_ = plan["tile"]
    grid = plan["grid"]
    n = len(grid)

    # 1. encode the whole clip (K-VAE convention: (v + 1) * 127.5/128 - 1)
    st.mark("encode")
    report(0.02, "reading the clip into the model's space")
    enc = KVAE(vae_cfg, dtype=mx.bfloat16, parts=("encoder",))
    load_kvae(enc, vae_file, dtype=mx.bfloat16)
    v = (mx.array(video) + 1) * (127.5 / 128) - 1
    lat = enc.encode(mx.transpose(v[None], (0, 4, 1, 2, 3)), chunk_frames=encode_chunk)   # (1, 64, Tl, h, w)
    lat = mx.transpose(lat, (0, 2, 3, 4, 1)) * sf                                        # (1, Tl, h, w, 64)
    mx.eval(lat)
    del enc, v
    _free()
    check()

    # 2. latent upscale per tile
    st.mark("upscale")
    report(0.08, "upscaling the latents")
    up = load_upscaler(d / "latent_upscaler", s, dtype=mx.bfloat16)
    lq = []
    for i, (top, left) in enumerate(grid):
        check()
        t = lat[:, :, top // snap:(top + th_) // snap, left // snap:(left + tw_) // snap, :]
        t = up(t)
        mx.eval(t)
        lq.append(t[0])
    del up, lat
    _free()

    # 3. denoise
    st.mark("load_transformer")
    report(0.14, "loading the upscaler model")
    dit = load_transformer(d / "transformer", dtype=mx.bfloat16, attention=attention)
    sched_cfg = json.loads((d / "scheduler" / "scheduler_config.json").read_text())
    sched = PiflowScheduler.from_config(sched_cfg)
    st.mark("denoise")
    a = math.sqrt(1 - lq_noise_scale ** 2)
    outs: list[Any] = [None] * n
    chunks = list(range(0, n, tiles_batch))
    total = len(chunks) * steps
    done = 0
    for c0 in chunks:
        idx = list(range(c0, min(c0 + tiles_batch, n)))
        z = mx.stack([lq[i] for i in idx]).astype(mx.bfloat16)
        noise = mx.random.normal(z.shape, key=mx.random.key(int(seed) * 100003 + c0)).astype(mx.bfloat16)
        x = a * z + lq_noise_scale * noise
        for k, t in enumerate(sched.set_timesteps(steps)):
            check()
            inp = mx.concatenate([x, mx.zeros_like(x), mx.zeros((*x.shape[:-1], 1), dtype=x.dtype)], axis=-1)
            pred = dit(inp, mx.full((x.shape[0],), float(t), dtype=mx.float32))
            x = sched.step(pred, k, x)
            mx.eval(x)
            done += 1
            report(0.14 + 0.56 * done / total, f"step {done} of {total}" + (f" ({n} tiles)" if n > 1 else ""))
        for j, i in enumerate(idx):
            outs[i] = x[j]
        mx.eval(*[outs[i] for i in idx])
    del dit, lq
    _free()

    # 4. decode + blend
    st.mark("decode")
    dec = KVAE(vae_cfg, dtype=mx.bfloat16, parts=("decoder",))
    load_kvae(dec, vae_file, dtype=mx.bfloat16)
    OH, OW = H * s, W * s
    if canvas_dir is not None:
        acc = np.lib.format.open_memmap(str(Path(canvas_dir) / "kvsr_canvas.npy"), mode="w+", dtype=np.float32,
                                        shape=(F, OH, OW, 3))
    else:
        acc = np.zeros((F, OH, OW, 3), dtype=np.float32)
    wacc = np.zeros((OH, OW), dtype=np.float32)
    win = VP.hann_window_2d(bh, bw)
    for i, (top, left) in enumerate(grid):
        check()
        report(0.70 + 0.28 * i / n, f"decoding tile {i + 1} of {n}")
        zt = mx.transpose(outs[i][None], (0, 4, 1, 2, 3)) / sf
        vid = dec.decode(zt, chunk_frames=decode_chunk)                     # (1, 3, F, bh, bw)
        vid = mx.clip((vid.astype(mx.float32) + 1) * (128 / 127.5) - 1, -1, 1)
        tile = np.array(mx.transpose(vid[0], (1, 2, 3, 0)))                # (F, bh, bw, 3)
        outs[i] = None
        T0, L0 = top * s, left * s
        acc[:, T0:T0 + bh, L0:L0 + bw] += tile * win[None, :, :, None]
        wacc[T0:T0 + bh, L0:L0 + bw] += win
        del vid, tile
    del dec
    _free()
    st.close()
    inv = (1.0 / wacc[:out_h, :out_w])[:, :, None]

    def frames():
        for f in range(F):
            x = acc[f, :out_h, :out_w] * inv
            yield np.clip((np.clip(x, -1, 1) + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)
    return F, (out_h, out_w), frames()
