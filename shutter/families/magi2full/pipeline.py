"""Full MAGI-2 generation pipeline for Shuttrr, built on the vendored ``engine`` package.

Same memory phases as the engine's ``Magi2MLXPipeline`` (text encoder loaded, encoded and freed;
optional media/reference encode; DiT dense weights + SSD-streamed MoE experts; model freed; video and
audio decoded and muxed to MP4), plus what Shuttrr needs: explicit width/height (not only the engine's
SIZES keys), per-step progress/ETA stages, cancellation checks between phases and steps, stage
timings and telemetry (SSD GB/s, wait seconds, peak MLX memory).
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from shutter.families.magi2full import (
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_SECONDS,
    DEFAULT_STEPS,
    DEFAULT_WIDTH,
    DEFAULT_SEED,
    GB,
    install_import_paths,
    latent_lengths,
    resolve_paths,
    tail_frames,
)
from shutter.families.magi2full.progress import PREFIX, format_step_line

#: engine Magi2MLXConfig schedule defaults (no CFG)
VIDEO_SHIFT = 7.0
AUDIO_SHIFT = 3.0
Z_DIM = 48
AUDIO_CHANNELS = 64


@dataclass
class Settings:
    prompt: str
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    seconds: float = DEFAULT_SECONDS
    fps: float = DEFAULT_FPS
    steps: int = DEFAULT_STEPS
    seed: int = DEFAULT_SEED
    image: Optional[str] = None              # first frame (i2v)
    reference_groups: list = field(default_factory=list)
    resident_layers: int = 0                 # MoE layers pinned in RAM; 0 on 64 GB
    dense_bits: int = 8                      # 4 / 8 / 16: in-memory quantization of dense linears
    moe_token_chunk: int = 4096
    mhc_token_chunk: int = 4096
    decoder: str = "turbo"                   # "turbo" (TurboVAED) or "wan" (Wan2.2 VAE decoder)
    use_nocache_io: bool = True              # F_NOCACHE direct reads for expert shards
    lora_path: Optional[str] = None
    lora_strength: float = 1.0
    negative_prompt: Optional[str] = None
    notes: list[str] = field(default_factory=list)


class Magi2FullPipeline:
    def __init__(self, model_dir: str | Path, *, report: Optional[Callable[[float, str], None]] = None,
                 check_cancelled: Optional[Callable[[], None]] = None,
                 memory_sample: Optional[Callable[[], dict[str, Any]]] = None,
                 logs: Optional[list[str]] = None) -> None:
        self.model_dir = Path(model_dir).expanduser()
        self.paths = resolve_paths(self.model_dir)
        self.report = report or (lambda p, stage="": None)
        self.check_cancelled = check_cancelled or (lambda: None)
        self.memory_sample = memory_sample
        self.logs: list[str] = logs if logs is not None else []

    def log(self, line: str) -> None:
        line = line if line.startswith(PREFIX) else f"{PREFIX} {line}"
        self.logs.append(line)
        print(line, flush=True)

    def _mem_used(self) -> int:
        if not callable(self.memory_sample):
            return 0
        try:
            d = self.memory_sample() or {}
            return int(d.get("used") or 0)
        except Exception:  # noqa: BLE001 - telemetry must never break a run
            return 0

    def _mx_peak(self, mx) -> int:
        try:
            fn = getattr(mx, "get_peak_memory", None)
            return int(fn()) if callable(fn) else 0
        except Exception:  # noqa: BLE001
            return 0

    def generate(self, s: Settings, output_path: str | Path) -> dict[str, Any]:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        install_import_paths(self.paths)

        import mlx.core as mx

        from .engine.model import Magi2TransformerMLX
        from .engine.pipeline import sample_noise
        from .engine.sequence import References, SequenceMLX
        from .engine.text_encoder import JointTextEncoderMLX
        from .engine.vaes import (
            decode_audio_latent,
            decode_video_latent,
            encode_media_conditions,
            save_video_mp4,
        )

        try:
            mx.reset_peak_memory()
        except Exception:  # noqa: BLE001
            pass
        mem_start = self._mem_used()
        t_start = time.perf_counter()
        timings: dict[str, float] = {}

        T, A = latent_lengths(s.seconds, s.fps)
        grid = (T, s.height // 16, s.width // 16)
        self.log(
            f"request: {s.width}x{s.height} @ {s.fps:g} fps, {s.seconds:g}s "
            f"({T} video / {A} audio latents), {s.steps} steps, seed={s.seed}, "
            f"resident_layers={s.resident_layers}, dense_bits={s.dense_bits}, decoder={s.decoder}"
        )

        # Reference groups are parsed by the upstream code (same as the engine CLI).
        from inference.pipeline.references import parse_groups, split_groups

        groups = parse_groups(s.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        # ---- Phase 1: text encoding (Qwen3.5-27B 4-bit), freed before the DiT loads -----------------
        self.check_cancelled()
        self.report(0.02, "Encoding prompt")
        t0 = time.perf_counter()
        self.log(f"loading Qwen3.5-27B text encoder from {self.paths['text_encoder_dir']}")
        text_enc = JointTextEncoderMLX(str(self.paths["text_encoder_dir"]))
        try:
            text_features = text_enc.encode(s.prompt, groups)
        finally:
            del text_enc
            gc.collect()
            try:
                mx.clear_cache()
            except Exception:  # noqa: BLE001
                pass
        timings["text_s"] = round(time.perf_counter() - t0, 2)
        self.log(f"text features: {tuple(text_features.shape)} {text_features.dtype} "
                 f"in {timings['text_s']:.1f}s")
        self.check_cancelled()

        # ---- Phase 2: media encoding (i2v / references only; VAEs freed immediately) ----------------
        t0 = time.perf_counter()
        if s.image or images or videos or audios:
            self.report(0.08, "Encoding references")
            self.log("encoding first frame / references")
            cond = encode_media_conditions(
                wan_vae_path=str(self.paths["wan_vae_path"]),
                ear_vae_dir=str(self.paths["ear_vae_dir"]),
                audio_stats_path=str(self.paths["audio_latent_stats_path"]),
                first_frame_path=s.image,
                width=s.width,
                height=s.height,
                images=images,
                videos=videos,
                audios=audios,
                parents=parents,
            )
        else:
            cond = {"first_frame": None, "ref_images": [], "ref_videos": [],
                    "ref_audios": [], "audio_parents": parents}
        timings["media_s"] = round(time.perf_counter() - t0, 2)
        if timings["media_s"] >= 0.05:
            self.log(f"media conditions ready in {timings['media_s']:.1f}s")

        refs = References(
            audios=cond["ref_audios"],
            images=cond["ref_images"],
            videos=cond["ref_videos"],
            audio_parents=cond["audio_parents"],
        )
        seq = SequenceMLX(
            self._data_proxy(),
            grid=grid,
            fps=s.fps,
            stride=4,
            audio_len=A,
            text=text_features,
            refs=refs,
        )
        seq_tokens = int(seq.valid)
        self.log(f"total sequence tokens: {seq_tokens}")
        self.check_cancelled()

        # ---- Phase 3: DiT denoising with SSD expert streaming --------------------------------------
        self.report(0.12, "Loading model")
        t0 = time.perf_counter()
        self.log(
            f"loading DiT from {self.paths['base_dir']}: pinned {s.resident_layers}/{36} MoE layers, "
            f"dense_bits={s.dense_bits}, moe_chunk={s.moe_token_chunk}, mhc_chunk={s.mhc_token_chunk}"
            + (f", lora={Path(s.lora_path).name} strength={s.lora_strength:g}" if s.lora_path else "")
        )
        model = Magi2TransformerMLX.from_checkpoint(
            self.paths["base_dir"],
            resident_moe_layers=int(s.resident_layers),
            use_nocache_io=bool(s.use_nocache_io),
            moe_token_chunk=int(s.moe_token_chunk),
            mhc_token_chunk=int(s.mhc_token_chunk),
            lora_path=s.lora_path,
            lora_strength=float(s.lora_strength),
            dense_bits=int(s.dense_bits),
        )
        timings["load_s"] = round(time.perf_counter() - t0, 2)
        streamer = getattr(model, "streamer", None)
        pinned = len(streamer.resident_layer_indices) if streamer is not None else 0
        streamed = len(streamer.streamed_layer_indices) if streamer is not None else 0
        self.log(f"loaded dense weights in {timings['load_s']:.1f}s; pinned {pinned}/{pinned + streamed} "
                 f"MoE layers; streaming {streamed} layers from SSD")
        self.check_cancelled()

        video = sample_noise((1, Z_DIM, *grid), seed=int(s.seed), stream="base_video")[0]
        audio = sample_noise((1, A, AUDIO_CHANNELS), seed=int(s.seed), stream="base_audio")[0]
        first_frame = cond["first_frame"]
        try:
            video, audio, step_seconds, stream_stats, denoise_s = self.denoise(
                model, seq, video=video, audio=audio, first_frame=first_frame, steps=int(s.steps))
            timings["denoise_s"] = denoise_s
            video_np = np.asarray(video.astype(mx.float32)).copy()
            audio_np = np.asarray(audio.astype(mx.float32)).copy()
            mlx_peak_denoise = self._mx_peak(mx)
        finally:
            if getattr(model, "streamer", None) is not None:
                try:
                    model.streamer.close()
                except Exception:  # noqa: BLE001
                    pass
            del model, seq, text_features
            gc.collect()
            try:
                mx.clear_cache()
            except Exception:  # noqa: BLE001
                pass
        self.check_cancelled()

        # ---- Phase 4: decode video + audio latents and mux the MP4 ---------------------------------
        self.report(0.92, "Decoding video")
        t0 = time.perf_counter()
        frames = decode_video_latent(
            mx.array(video_np),
            decoder_type=s.decoder,
            turbo_vae_dir=str(self.paths["turbo_vae_dir"]),
            wan_vae_path=str(self.paths["wan_vae_path"]),
            tail=tail_frames(s.fps),
        )
        timings["decode_video_s"] = round(time.perf_counter() - t0, 2)
        self.log(f"video decoded: {tuple(frames.shape)} in {timings['decode_video_s']:.1f}s")
        self.check_cancelled()
        self.report(0.97, "Decoding audio")
        t0 = time.perf_counter()
        waveform = decode_audio_latent(
            mx.array(audio_np),
            ear_vae_dir=str(self.paths["ear_vae_dir"]),
            audio_stats_path=str(self.paths["audio_latent_stats_path"]),
        )
        timings["decode_audio_s"] = round(time.perf_counter() - t0, 2)
        self.log(f"audio decoded: {tuple(waveform.shape)} in {timings['decode_audio_s']:.1f}s")
        self.check_cancelled()
        self.report(0.99, "Writing MP4")
        t0 = time.perf_counter()
        save_video_mp4(str(out), frames, s.fps, waveform, sample_rate=44100)
        timings["mux_s"] = round(time.perf_counter() - t0, 2)
        self.log(f"saved {out}")
        self.report(1.0, "done")

        mlx_peak = max(self._mx_peak(mx), mlx_peak_denoise)
        mem_end = self._mem_used()
        timings["total_s"] = round(time.perf_counter() - t_start, 2)
        frames_out = int(frames.shape[0])
        return {
            "output": str(out),
            "width": int(s.width), "height": int(s.height),
            "frames": frames_out, "fps": float(s.fps), "seconds": round(frames_out / s.fps, 2),
            "steps": int(s.steps), "seed": int(s.seed),
            "tokens": seq_tokens, "grid": list(grid), "audio_latents": int(A),
            "audio": True, "sample_rate": 44100,
            "timings": timings, "step_seconds": step_seconds,
            "load_s": timings["load_s"], "denoise_s": timings["denoise_s"],
            "stream": stream_stats,
            "mlx_peak_bytes": int(mlx_peak),
            "peak_memory_bytes": int(mlx_peak),
            "process_used_delta_bytes": int(max(0, mem_end - mem_start)),
            "logs": list(self.logs),
        }

    def denoise(self, model, seq, *, video, audio, first_frame, steps: int):
        """Euler integration on the shifted schedule (no CFG), identical to the engine's denoise loop.

        Returns ``(video, audio, step_seconds, stream_stats, denoise_s)``. Reports ``denoise i/N``
        stages and logs the engine's per-step line after every step; checks cancellation before each
        step and once after the last one. Shared with the synthetic-model tests.
        """
        import mlx.core as mx

        from .engine.pipeline import _shift

        schedule = np.linspace(1.0, 0.0, int(steps) + 1, dtype=np.float32)
        video_ts = _shift(schedule, VIDEO_SHIFT)
        audio_ts = _shift(schedule, AUDIO_SHIFT)
        T_v = video.shape[1]

        def hold(x):
            if first_frame is None:
                return x
            return mx.concatenate([first_frame.astype(x.dtype), x[:, 1:]], axis=1)

        step_seconds: list[float] = []
        stream_stats: dict[str, float] = {}
        self.report(0.13, "denoising")
        denoise_t0 = time.perf_counter()
        for i in range(int(steps)):
            self.check_cancelled()
            t0 = time.perf_counter()
            video = hold(video)
            vt = np.full((T_v,), video_ts[i], dtype=np.float32)
            if first_frame is not None:
                vt[0] = 0.0
            v_video, v_audio = seq.forward(model, video, mx.array(vt), audio,
                                           audio_t=float(audio_ts[i]))
            dv = float(video_ts[i] - video_ts[i + 1])
            da = float(audio_ts[i] - audio_ts[i + 1])
            video = hold(video - v_video * dv)
            audio = audio - v_audio * da
            mx.eval(video, audio)
            dt = time.perf_counter() - t0
            step_seconds.append(round(dt, 2))
            st = getattr(getattr(model, "streamer", None), "stats", None)
            self.log(format_step_line(
                i + 1, int(steps), dt,
                ssd_gbps=(st.disk_gb_per_sec if st is not None else None),
                wait_s=(st.wait_seconds if st is not None else None),
            ))
            self.report(0.14 + 0.76 * (i + 1) / int(steps), f"denoise {i + 1}/{int(steps)}")
        self.check_cancelled()
        st = getattr(getattr(model, "streamer", None), "stats", None)
        if st is not None:
            stream_stats = {
                "total_reads": int(st.total_reads), "cache_hits": int(st.cache_hits),
                "disk_reads": int(st.disk_reads), "disk_bytes": int(st.disk_bytes),
                "disk_read_s": round(float(st.disk_read_seconds), 2),
                "wait_s": round(float(st.wait_seconds), 2),
                "disk_gb_per_sec": round(float(st.disk_gb_per_sec), 3),
            }
        denoise_s = round(time.perf_counter() - denoise_t0, 2)
        return video, audio, step_seconds, stream_stats, denoise_s

    @staticmethod
    def _data_proxy():
        from .engine.config import DataProxyConfig
        return DataProxyConfig()
