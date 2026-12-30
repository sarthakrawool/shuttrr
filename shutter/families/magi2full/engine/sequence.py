"""Pure MLX/NumPy token sequence, 4-axis multimodal RoPE coordinates, and sinusoidal time features.

Matches ``SandAI-org/MAGI-2`` (``inference/pipeline/data_proxy.py``) exactly on a single device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx
import numpy as np

from .config import DataProxyConfig
from .model import AUDIO, TEXT, VIDEO, Magi2TransformerMLX

REFERENCE_VIDEO_FPS = 12.5


@dataclass
class References:
    """Reference latents in slot order per kind (all stored as float32 numpy or MLX arrays)."""

    audios: list[mx.array] = field(default_factory=list)  # [T, 64]
    images: list[mx.array] = field(default_factory=list)  # [C, 1, h, w]
    videos: list[mx.array] = field(default_factory=list)  # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)


def tokens(latent: mx.array) -> mx.array:
    """[C, T, H, W] -> [T * H * W, C]."""
    c = latent.shape[0]
    return mx.transpose(latent.reshape(c, -1), (1, 0))


def sinusoidal_embedding_1d(dim: int, position: mx.array) -> mx.array:
    pos = position.astype(mx.float32) * 1000.0
    half = dim // 2
    freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / float(half))
    args = pos[:, None] * freqs[None, :]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


def get_coords(shape: tuple[int, int, int], ref_shape: tuple[int, int, int], time_positions: Optional[np.ndarray] = None) -> np.ndarray:
    T, H, W = shape
    t = np.arange(T, dtype=np.float32) if time_positions is None else np.asarray(time_positions, dtype=np.float32)
    h = np.arange(H, dtype=np.float32)
    w = np.arange(W, dtype=np.float32)
    gt, gh, gw = np.meshgrid(t, h, w, indexing="ij")
    flat = np.stack([gt, gh, gw], axis=-1).reshape(-1, 3)
    meta = np.array([T, H, W, *ref_shape], dtype=np.float32)
    meta = np.broadcast_to(meta[None, :], (flat.shape[0], 6))
    return np.concatenate([flat, meta], axis=-1)


def to_4axis(coords: np.ndarray, text_pos: np.ndarray, zero_thw: bool = False) -> np.ndarray:
    thw = np.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return np.concatenate([text_pos[:, None].astype(np.float32), thw, coords[:, 3:]], axis=-1)


class _Clock:
    def __init__(self, cfg: DataProxyConfig, stride: int) -> None:
        self.cfg = cfg
        self.stride = stride

    def video_seconds(self, latent_t: int, fps: float) -> float:
        if latent_t <= 0:
            return 0.0
        return (1.0 + (latent_t - 1) * self.stride) / fps

    def audio_seconds(self, n: int) -> float:
        return n / self.cfg.audio_latent_fps if n > 0 else 0.0

    def video_positions(self, latent_t: int, fps: float, seconds: Optional[float] = None) -> np.ndarray:
        seconds = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = np.zeros((1,), dtype=np.float32)
        if latent_t == 1:
            return zero
        chunk = (seconds - 1.0 / fps) / (latent_t - 1)
        idx = np.arange(latent_t - 1, dtype=np.float32)
        return np.concatenate([zero, 1.0 / fps + chunk * (idx + 0.5)]) * self.cfg.time_pos_fps

    def audio_positions(self, n: int, start: float, seconds: Optional[float] = None) -> np.ndarray:
        idx = np.arange(n, dtype=np.float32)
        step = 1.0 / self.cfg.audio_latent_fps if seconds is None else seconds / n
        return start + (idx + 0.5) * step * self.cfg.time_pos_fps


def _build_coords(
    cfg: DataProxyConfig,
    grid: tuple[int, int, int],
    fps: float,
    stride: int,
    audio_len: int,
    text_len: int,
    refs: References,
) -> np.ndarray:
    clock = _Clock(cfg, stride)
    tpf = cfg.time_pos_fps
    ref_fps = REFERENCE_VIDEO_FPS
    T, H, W = grid
    seconds = max(clock.video_seconds(T, fps), clock.audio_seconds(audio_len))
    coords: list[np.ndarray] = []
    cursor = 0

    def add(value: np.ndarray, group: int, is_text: bool = False) -> None:
        n = value.shape[0]
        axis = np.arange(group, group + n, dtype=np.float32) if is_text else np.full((n,), group, dtype=np.float32)
        coords.append(to_4axis(value, axis, zero_thw=is_text))

    add(get_coords((T, H, W), (T, H, W), clock.video_positions(T, fps, seconds)), cursor)
    cursor += 1
    if audio_len:
        audio_t = clock.audio_positions(audio_len, 0.0, seconds)
        add(get_coords((audio_len, 1, 1), (audio_len, 1, 1), audio_t), cursor)
        cursor += 1
    if text_len:
        add(get_coords((text_len, 1, 1), (1, 1, 1)), cursor, is_text=True)
        cursor += text_len + 1

    paired = {p: k for k, p in enumerate(refs.audio_parents) if p != -1}
    slots = [
        (("audio", k), clock.audio_seconds(audio.shape[0]))
        for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents))
        if parent == -1
    ]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = clock.video_seconds(video.shape[1], ref_fps)
        if k in paired:
            span = max(span, clock.audio_seconds(refs.audios[paired[k]].shape[0]))
        slots.append((("video", k), span))

    where: dict[tuple[str, int], tuple[int, float]] = {}
    start = (seconds + 1.0) * tpf
    for key, span in slots:
        where[key] = (cursor, start)
        cursor += 1
        start += (span + 1.0) * tpf

    for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents)):
        group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
        n = audio.shape[0]
        add(get_coords((n, 1, 1), (n, 1, 1), clock.audio_positions(n, t0)), group)
    for k, image in enumerate(refs.images):
        group, t0 = where[("image", k)]
        h, w = image.shape[-2], image.shape[-1]
        add(get_coords((1, h, w), (1, h, w), np.array([t0], dtype=np.float32)), group)
    for k, video in enumerate(refs.videos):
        group, t0 = where[("video", k)]
        t, h, w = video.shape[1], video.shape[2], video.shape[3]
        add(get_coords((t, h, w), (t, h, w), t0 + clock.video_positions(t, ref_fps)), group)

    return np.concatenate(coords, axis=0)


class SequenceMLX:
    """Single-device MLX token sequence builder for MAGI-2 denoising."""

    def __init__(
        self,
        cfg: DataProxyConfig,
        *,
        grid: tuple[int, int, int],
        fps: float,
        stride: int,
        audio_len: int,
        text: mx.array,
        refs: References,
    ) -> None:
        self.cfg = cfg
        self.grid = grid
        self.V = math.prod(grid)
        self.A = audio_len
        L = text.shape[0]

        chunks: list[tuple[int, mx.array]] = [(AUDIO, a) for a in refs.audios]
        chunks += [(VIDEO, tokens(i)) for i in refs.images]
        chunks += [(VIDEO, tokens(v)) for v in refs.videos]

        sizes = [self.V, self.A, L] + [rows.shape[0] for _, rows in chunks]
        self.valid = sum(sizes)
        self.total = self.valid  # single device: no world_size padding required

        mod_kinds = [VIDEO, AUDIO, TEXT] + [m for m, _ in chunks]
        mod_np = np.repeat(np.array(mod_kinds, dtype=np.int32), np.array(sizes, dtype=np.int64))
        self.modality = mx.array(mod_np)
        self.coords = mx.array(_build_coords(cfg, grid, fps, stride, audio_len, L, refs))

        static_np = np.zeros((self.total, 64), dtype=np.float32)
        start = self.V + self.A + L
        for _, rows in chunks:
            r_np = np.asarray(rows.astype(mx.float32))
            static_np[start : start + r_np.shape[0], : r_np.shape[1]] = r_np
            start += r_np.shape[0]
        self.static_x = static_np
        self.text = text.astype(mx.bfloat16)

    def forward(
        self,
        model: Magi2TransformerMLX,
        video: mx.array,
        video_t: mx.array,
        audio: mx.array,
        audio_t: float,
    ) -> tuple[mx.array, mx.array]:
        x_np = self.static_x.copy()
        vid_tok = np.asarray(tokens(video).astype(mx.float32))
        x_np[: self.V, : video.shape[0]] = vid_tok

        raw_t_np = np.zeros((self.total,), dtype=np.float32)
        vt_np = np.asarray(video_t.astype(mx.float32))
        raw_t_np[: self.V] = np.repeat(vt_np, self.V // vt_np.size)
        if self.A:
            aud_np = np.asarray(audio.astype(mx.float32))
            x_np[self.V : self.V + self.A, : aud_np.shape[1]] = aud_np
            raw_t_np[self.V : self.V + self.A] = float(audio_t)

        time_features = sinusoidal_embedding_1d(self.cfg.time_channel_dim, mx.array(raw_t_np))
        out = model(mx.array(x_np), self.text, self.coords, self.modality, time_features, self.valid)
        T, H, W = self.grid
        video_v = mx.transpose(out[: self.V, : video.shape[0]].reshape(T, H, W, -1), (3, 0, 1, 2))
        audio_v = out[self.V : self.V + self.A]
        return video_v, audio_v
