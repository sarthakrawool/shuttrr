"""Apple Silicon wrappers for MAGI-2 video and audio VAEs (TurboVAED, Wan2.2 VAE, EAR-VAE).

Each VAE loads on demand for its phase (encode or decode), prefers PyTorch MPS with automatic
CPU fallback for unsupported 3D ops, and unloads immediately to keep 128 GB unified RAM free.
"""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import tempfile
from types import MethodType
from typing import Optional

import mlx.core as mx
import numpy as np
from PIL import Image
from scipy.io import wavfile

from .compat import install_shims

_DECODE_CHUNK = 16


def _select_torch_device(prefer_mps: bool = True):
    import torch

    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cleanup_torch() -> None:
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def resizecrop(image: Image.Image, th: int, tw: int) -> Image.Image:
    w, h = image.size
    if w == tw and h == th:
        return image
    if h / w > th / tw:
        new_w, new_h = int(w), int(int(w) * th / tw)
    else:
        new_w, new_h = int(int(h) * tw / th), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def _fit_reference_frames(frames: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    """Bound latent reference tokens while preserving the frame sequence."""
    _, height, width, _ = frames.shape
    scale = min(1.0, max_width / width, max_height / height)
    if scale == 1.0:
        return frames
    size = (max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16))
    return np.stack([np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.LANCZOS))
                     for frame in frames])


def encode_media_conditions(
    *,
    wan_vae_path: str,
    ear_vae_dir: str,
    audio_stats_path: str,
    first_frame_path: Optional[str],
    width: int,
    height: int,
    images: list[str],
    videos: list[str],
    audios: list[str],
    parents: list[int],
) -> dict:
    """Encode first-frame image and any reference images, videos, and audios, then free VAEs."""
    install_shims()
    import torch
    from inference.pipeline.references import (
        load_image,
        load_reference_audio,
        prepare_reference_image,
        prepare_reference_video,
    )

    first_frame: Optional[mx.array] = None
    ref_images: list[mx.array] = []
    ref_videos: list[mx.array] = []
    ref_audios: list[mx.array] = []

    if first_frame_path is not None or images or videos:
        from inference.model.vae2_2 import Wan2_2_VAE

        dev = _select_torch_device(prefer_mps=False)  # Wan2.2 CausalConv3d is safest in fp32 CPU on macOS
        from .ref_cache import cached_encode
        import inspect
        import hashlib
        vae = None
        try:
            with open(wan_vae_path, 'rb') as weights:
                digest = hashlib.file_digest(weights, "sha256").hexdigest()
            with open(inspect.getfile(Wan2_2_VAE), 'rb') as source:
                code = hashlib.file_digest(source, "sha256").hexdigest()
            fingerprint = (digest, code, torch.__version__, torch.get_num_threads(), str(dev))
        except (OSError, TypeError, AttributeError):
            fingerprint = None

        def get_vae():
            nonlocal vae
            if vae is not None:
                return vae
            # The upstream factory constructs on CUDA before moving to its target device.
            vae = Wan2_2_VAE(vae_pth=wan_vae_path, device=dev, dtype=torch.float32)
            vae.to(dtype=torch.float32)
            if dev.type == "cpu":
                # Use eager forwards for the stateful causal-convolution cache on macOS.
                for module in vae.vae.modules():
                    eager_forward = getattr(module.forward, "_torchdynamo_orig_callable", None)
                    if eager_forward is not None:
                        module.forward = MethodType(eager_forward, module)
            return vae

        def reference(frames):
            def encode():
                val = torch.as_tensor(frames).to(dev).permute(3, 0, 1, 2).unsqueeze(0).float().div_(127.5).sub_(1.0)
                return get_vae().encode(val)[0].cpu().numpy()
            return mx.array(cached_encode(frames, fingerprint, encode))

        try:
            with torch.no_grad():
                if first_frame_path is not None:
                    img = resizecrop(load_image(first_frame_path), height, width).resize(
                        (width, height), Image.Resampling.LANCZOS
                    )
                    pix = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)
                    pix = (2.0 * pix - 1.0).to(dev, torch.float32)
                    lat = get_vae().encode(pix[None, :, None])[0].cpu().numpy()
                    first_frame = mx.array(lat)

                for p in images:
                    frames = prepare_reference_image(p)
                    if width * height <= 848 * 480:
                        frames = _fit_reference_frames(frames, 640, 480)
                    ref_images.append(reference(frames))

                for p in videos:
                    frames = prepare_reference_video(p)
                    if width * height <= 848 * 480:
                        frames = _fit_reference_frames(frames, 512, 288)
                    ref_videos.append(reference(frames))
        finally:
            del vae
            _cleanup_torch()

    if audios:
        from inference.model.ear_vae import AudioVAE

        dev = _select_torch_device(prefer_mps=True)
        audio_vae = AudioVAE(ear_vae_dir, audio_stats_path, dev)
        try:
            own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
            with torch.no_grad():
                for path, own in zip(audios, own_track):
                    wav = torch.from_numpy(load_reference_audio(path, own_track=own))
                    lat = audio_vae.encode(wav).cpu().numpy()
                    ref_audios.append(mx.array(lat))
        finally:
            del audio_vae
            _cleanup_torch()

    return {
        "first_frame": first_frame,
        "ref_images": ref_images,
        "ref_videos": ref_videos,
        "ref_audios": ref_audios,
        "audio_parents": parents,
    }


def _turbo_sliding_window_decode(vae, z):
    """Exact TurboVAED sliding-window decode, streaming each window's output to CPU.

    Upstream holds every decoded window on the MPS device until the final concatenate and never
    releases the PyTorch MPS cache between windows; at 720p that left ~63 GiB used and 37-40 GiB
    swap during decode. Offloading each window and clearing the MPS cache between windows keeps
    the full-precision-equivalent output while bounding peak memory to a single decoder window.
    """
    import gc
    import torch

    z_dtype = z.dtype
    scale = [t.to(z.device) for t in vae.scale]
    z = z / scale[1].view(1, vae.z_dim, 1, 1, 1) + scale[0].view(1, vae.z_dim, 1, 1, 1)
    z = z.to(z_dtype)

    first_chunk_size = vae.first_chunk_size
    step = vae.step_size
    overlap = 1 * vae.temporal_compression_ratio

    _, _, num_frames, _, _ = z.shape
    pad = 0
    if num_frames < first_chunk_size:
        pad = first_chunk_size - num_frames
    elif (num_frames - first_chunk_size) % step != 0:
        pad = step - (num_frames - first_chunk_size) % step
    if pad > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        num_frames += pad

    out_chunks = []

    def _emit(out):
        out_chunks.append(out.cpu())
        del out
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    if num_frames == first_chunk_size:
        _emit(vae.decoder(z, is_first_chunk=True))
    else:
        out = vae.decoder(z[:, :, 0 : first_chunk_size + 1, :, :], is_first_chunk=True)
        _emit(out[:, :, :-overlap])
        for i in range(first_chunk_size, num_frames, step):
            is_last_chunk = i + step == num_frames
            left = i - 1
            right = i + step + 1 if not is_last_chunk else i + step
            out = vae.decoder(z[:, :, left:right, :, :], is_first_chunk=False)
            if is_last_chunk:
                _emit(out[:, :, overlap:])
            else:
                _emit(out[:, :, overlap:-overlap])

    out = torch.cat(out_chunks, dim=2)
    del out_chunks
    if pad > 0:
        out = out[:, :, : -pad * vae.temporal_compression_ratio]
    return out


def decode_video_latent(
    latent: mx.array,
    *,
    decoder_type: str,
    turbo_vae_dir: str,
    wan_vae_path: str,
    tail: int,
) -> np.ndarray:
    """Decode [C, T, H, W] video latent to [T' + tail, H', W', 3] uint8 frames."""
    install_shims()
    import torch

    lat_np = np.asarray(latent.astype(mx.float32))
    lat_t = torch.from_numpy(lat_np)[None]

    if decoder_type == "turbo":
        from inference.model.turbo_vaed import get_turbo_vaed

        # MPS fp16 with per-window CPU offload is ~4.5x faster at 720p and halves the peak
        # activation footprint; uint8 output differs from fp32 MPS by at most 1 level (65+ dB).
        # Fall back to CPU fp32 if MPS rejects any 3D op.
        for dev, dtype in (
            (_select_torch_device(prefer_mps=True), torch.float16),
            (torch.device("cpu"), torch.float32),
        ):
            vae = None
            try:
                vae = get_turbo_vaed(turbo_vae_dir, dev, dtype)
                with torch.no_grad():
                    z = lat_t.to(dev, dtype)
                    if dev.type == "mps":
                        video = _turbo_sliding_window_decode(vae, z)[0]
                    else:
                        video = vae.decode(z)[0].cpu()
                break
            except (NotImplementedError, RuntimeError):
                if dev.type == "cpu":
                    raise
            finally:
                if vae is not None:
                    del vae
                _cleanup_torch()
    else:
        from inference.model.vae2_2 import get_vae2_2

        dev = torch.device("cpu")
        vae = get_vae2_2(wan_vae_path, dev, weight_dtype=torch.float32)
        try:
            with torch.no_grad():
                video = vae.decode(lat_t.to(dev, torch.float32))[0].cpu()
        finally:
            del vae
            _cleanup_torch()

    chunks = []
    for start in range(0, video.shape[1], _DECODE_CHUNK):
        chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
        chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8))
    return torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()


def decode_audio_latent(latent: mx.array, *, ear_vae_dir: str, audio_stats_path: str) -> np.ndarray:
    """Decode [A, 64] audio latent to [S, 2] float32 waveform at 44.1 kHz."""
    install_shims()
    import torch
    from inference.model.ear_vae import AudioVAE

    lat_t = torch.from_numpy(np.asarray(latent.astype(mx.float32)))
    for dev in (_select_torch_device(prefer_mps=True), torch.device("cpu")):
        audio_vae = None
        try:
            audio_vae = AudioVAE(ear_vae_dir, audio_stats_path, dev)
            with torch.no_grad():
                wav = audio_vae.decode(lat_t).T.float().cpu().numpy()
            return wav
        except (NotImplementedError, RuntimeError):
            if dev.type == "cpu":
                raise
        finally:
            if audio_vae is not None:
                del audio_vae
            _cleanup_torch()
    raise RuntimeError("Failed to decode audio latent")


def save_video_mp4(path: str, frames: np.ndarray, fps: float, audio: Optional[np.ndarray] = None, sample_rate: int = 44100) -> None:
    """Write [T, H, W, 3] uint8 frames and optional [S, 2] float32 audio to MP4 via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    T, H, W, _ = frames.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [ffmpeg, "-y", "-loglevel", "error"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:"]
        if audio is not None:
            wav_path = os.path.join(tmp, "audio.wav")
            pcm = np.clip(audio, -1.0, 1.0)
            wavfile.write(wav_path, sample_rate, (pcm * 32767.0).astype(np.int16))
            cmd += ["-i", wav_path]
        cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-bf", "0"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        staged = os.path.join(tmp, "video.mp4")
        subprocess.run(cmd + [staged], input=np.ascontiguousarray(frames).tobytes(), check=True)
        shutil.move(staged, path)
