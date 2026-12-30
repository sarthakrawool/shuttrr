"""End-to-end memory-phased MAGI-2 MLX pipeline with SSD expert streaming."""

from __future__ import annotations

import gc
import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx
import numpy as np

from .compat import install_ffmpeg_shim
from .config import Magi2MLXConfig
from .model import Magi2TransformerMLX
from .sequence import References, SequenceMLX
from .text_encoder import JointTextEncoderMLX
from .vaes import decode_audio_latent, decode_video_latent, encode_media_conditions, save_video_mp4

SIZES = {
    "360p": {
        "16:9": (640, 352),
        "9:16": (352, 640),
        "4:3": (576, 432),
        "3:4": (432, 576),
        "1:1": (480, 480),
        "21:9": (768, 320),
    },
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}
ASPECT_RATIOS = tuple(SIZES["720p"])
FRAME_RATES = (25.0, 12.5)


@dataclass
class Request:
    prompt: str
    image: Optional[str] = None
    reference_groups: list = field(default_factory=list)
    seconds: float = 5.0
    resolution: str = "540p"
    aspect_ratio: str = "16:9"
    fps: float = 12.5
    seed: int = 42
    steps: Optional[int] = None


def _snap(frames: float) -> float:
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float, stride: int) -> tuple[int, int]:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("duration must be positive and finite")
    tail = tail_frames(fps)
    video = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100 / 1024))


def sample_noise(shape: tuple[int, ...], *, seed: int, stream: str) -> mx.array:
    """Match upstream PyTorch CPU Generator noise stream deterministically."""
    import torch

    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    gen = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    arr = torch.randn(shape, generator=gen, dtype=torch.float32).numpy()
    return mx.array(arr)


def _shift(t: np.ndarray, shift: float) -> np.ndarray:
    return shift * t / (1.0 + (shift - 1.0) * t)


def denoise(
    model: Magi2TransformerMLX,
    seq: SequenceMLX,
    *,
    video: mx.array,
    audio: mx.array,
    first_frame: Optional[mx.array],
    steps: int,
    video_shift: float,
    audio_shift: float,
) -> tuple[mx.array, mx.array]:
    """Euler integration on the shifted schedule (no CFG)."""
    schedule = np.linspace(1.0, 0.0, steps + 1, dtype=np.float32)
    video_ts = _shift(schedule, video_shift)
    audio_ts = _shift(schedule, audio_shift)
    T = video.shape[1]

    def hold(x: mx.array) -> mx.array:
        if first_frame is None:
            return x
        return mx.concatenate([first_frame.astype(x.dtype), x[:, 1:]], axis=1)

    for i in range(steps):
        t0 = time.perf_counter()
        video = hold(video)
        vt = np.full((T,), video_ts[i], dtype=np.float32)
        if first_frame is not None:
            vt[0] = 0.0
        v_video, v_audio = seq.forward(model, video, mx.array(vt), audio, audio_t=float(audio_ts[i]))
        dv = float(video_ts[i] - video_ts[i + 1])
        da = float(audio_ts[i] - audio_ts[i + 1])
        video = hold(video - v_video * dv)
        audio = audio - v_audio * da
        mx.eval(video, audio)
        dt = time.perf_counter() - t0
        extra = ""
        if model.streamer is not None:
            st = model.streamer.stats
            extra = f" | ssd={st.disk_gb_per_sec:.2f} GB/s, wait={st.wait_seconds:.1f}s"
        print(f"[magi2-mlx] step {i + 1}/{steps} done in {dt:.1f}s{extra}", flush=True)
    return video, audio


class Magi2MLXPipeline:
    """Memory-phased MAGI-2 pipeline for 128 GB Apple Silicon Macs."""

    def __init__(self, config: Magi2MLXConfig) -> None:
        self.cfg = config.resolve_paths()

    def generate(self, request: Request) -> tuple[np.ndarray, np.ndarray]:
        if request.resolution not in SIZES:
            raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")

        install_ffmpeg_shim()
        from inference.pipeline.references import parse_groups, split_groups

        width, height = SIZES[request.resolution][request.aspect_ratio]
        T, A = latent_lengths(request.seconds, request.fps, self.cfg.vae_stride[0])
        steps = request.steps or self.cfg.num_inference_steps
        print(
            f"[magi2-mlx] request: {width}x{height} @ {request.fps:g} fps, {request.seconds:g}s "
            f"({T} video / {A} audio latents), {steps} steps, seed={request.seed}",
            flush=True,
        )

        groups = parse_groups(request.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        # Phase 1: Text encoding (loads Qwen3.5-27B 4-bit, encodes, unloads)
        assert self.cfg.text_encoder_dir is not None
        text_enc = JointTextEncoderMLX(self.cfg.text_encoder_dir)
        text_features = text_enc.encode(request.prompt, groups)
        print(f"[magi2-mlx] text features: {text_features.shape} {text_features.dtype}", flush=True)

        # Phase 2: Media encoding (I2V / R2V only, unloads VAEs immediately)
        assert self.cfg.wan_vae_path is not None and self.cfg.ear_vae_dir is not None and self.cfg.audio_latent_stats_path is not None
        cond = encode_media_conditions(
            wan_vae_path=self.cfg.wan_vae_path,
            ear_vae_dir=self.cfg.ear_vae_dir,
            audio_stats_path=self.cfg.audio_latent_stats_path,
            first_frame_path=request.image,
            width=width,
            height=height,
            images=images,
            videos=videos,
            audios=audios,
            parents=parents,
        )

        # Phase 3: DiT denoising with SSD expert streaming
        grid = (T, height // self.cfg.vae_stride[1], width // self.cfg.vae_stride[2])
        refs = References(
            audios=cond["ref_audios"],
            images=cond["ref_images"],
            videos=cond["ref_videos"],
            audio_parents=cond["audio_parents"],
        )
        seq = SequenceMLX(
            self.cfg.data_proxy,
            grid=grid,
            fps=request.fps,
            stride=self.cfg.vae_stride[0],
            audio_len=A,
            text=text_features,
            refs=refs,
        )
        print(f"[magi2-mlx] total sequence tokens: {seq.valid}", flush=True)

        assert self.cfg.base_dir is not None
        model = Magi2TransformerMLX.from_checkpoint(
            self.cfg.base_dir,
            resident_moe_layers=self.cfg.resident_moe_layers,
            use_nocache_io=self.cfg.use_nocache_io,
            moe_token_chunk=self.cfg.moe_token_chunk,
            mhc_token_chunk=self.cfg.mhc_token_chunk,
            lora_path=self.cfg.lora_path,
            lora_strength=self.cfg.lora_strength,
            dense_bits=self.cfg.dense_bits,
        )
        try:
            video_lat, audio_lat = denoise(
                model,
                seq,
                video=sample_noise((1, self.cfg.z_dim, *grid), seed=request.seed, stream="base_video")[0],
                audio=sample_noise((1, A, 64), seed=request.seed, stream="base_audio")[0],
                first_frame=cond["first_frame"],
                steps=steps,
                video_shift=self.cfg.shift,
                audio_shift=self.cfg.audio_shift,
            )
            video_np = np.asarray(video_lat.astype(mx.float32)).copy()
            audio_np = np.asarray(audio_lat.astype(mx.float32)).copy()
        finally:
            if model.streamer is not None:
                model.streamer.close()
            del model, seq, text_features
            gc.collect()
            mx.clear_cache()

        # Phase 4: Decode video and audio latents
        assert self.cfg.turbo_vae_dir is not None
        print("[magi2-mlx] decoding video and audio latents", flush=True)
        frames = decode_video_latent(
            mx.array(video_np),
            decoder_type=self.cfg.video_decoder,
            turbo_vae_dir=self.cfg.turbo_vae_dir,
            wan_vae_path=self.cfg.wan_vae_path,
            tail=tail_frames(request.fps),
        )
        waveform = decode_audio_latent(
            mx.array(audio_np),
            ear_vae_dir=self.cfg.ear_vae_dir,
            audio_stats_path=self.cfg.audio_latent_stats_path,
        )
        return frames, waveform

    def run(self, request: Request, output_path: str) -> None:
        frames, waveform = self.generate(request)
        save_video_mp4(output_path, frames, request.fps, waveform, sample_rate=44100)
        print(f"[magi2-mlx] saved {output_path}", flush=True)
