"""MAGI-2 preview text-to-video (with sound) on one Mac.

Stages, each loading only what it needs:
1. text: prompt + negative prompt through Qwen3.5 (streamed layer by layer), then freed;
2. denoise: both CFG passes share every layer read (one layer resident at a time when streaming);
   video and audio each have their own flow UniPC scheduler and guidance scale;
3. decode: Wan2.2 VAE one latent frame at a time; Stable Audio VAE for the sound.

Shapes follow Sand AI's engine: 10 s clips, video latents at 3.125 fps (32 latent frames ->
125 frames at 12.5 fps), audio latents at 25 fps (250), spatial stride 16.
"""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np


@dataclass
class Settings:
    prompt: str
    negative_prompt: Optional[str] = None
    width: int = 512
    height: int = 896
    seconds: float = 10.0
    steps: int = 100
    shift: float = 7.0
    video_guidance: float = 5.0
    audio_guidance: float = 7.0
    seed: int = 42
    fps: float = 12.5
    audio_latent_fps: float = 25.0
    chunk: int = 8192
    attn_chunk: int = 0
    resident_layers: int = 0       # 0 = stream every layer from SSD; 40 = all resident
    window: int = 0                # streamed layer slots (0 = auto: 1 under 24 GB of memory, else 2)
    text_window: int = 0           # text encoder layer slots (0 = auto, same rule)
    adapter_chunk: int = 4096      # video tokens per pre/post adapter matmul (memory only, results identical)
    audio_chunk: int = 0           # audio latents per decode chunk (0 = auto: 64 under 24 GB, else whole clip)
    vae_bf16: bool = False         # VAE decoder weights in bf16: half the weight memory, NOT bit-identical
    output: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def latent_shape(s: Settings):
    lh, lw = s.height // 16, s.width // 16
    frames = int(round(s.seconds * s.fps * 2))
    lt = (frames - 1) // 8 + 1
    la = int(round(s.seconds * s.audio_latent_fps))
    return lt, lh, lw, la


def machine_memory() -> int:
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip())
    except (OSError, ValueError):
        return 0


def auto_window(requested: int) -> int:
    """Streamed layer slots: 1 slot (no read-ahead) keeps a 16 GB Mac safe; the read then waits on compute."""
    if requested and requested > 0:
        return requested
    mem = machine_memory()
    return 1 if mem and mem < 24 * 2**30 else 2


def auto_audio_chunk(requested: int) -> int:
    if requested and requested > 0:
        return requested
    mem = machine_memory()
    return 64 if mem and mem < 24 * 2**30 else 0


def load_vae_decoder(path: Path, bf16: bool = False):
    """Wan2.2 VAE decoder only: the encoder / quant conv tensors (570 MB) are never read, the decoder's 2.1 GB are
    read page aligned with F_NOCACHE straight into MLX memory (mx.load would also fill the page cache).
    bf16=True keeps the weights in bf16 (1.06 GB, converted batch by batch): smaller but NOT bit-identical."""
    import mlx.core as mx

    from shutter.families.wan.model.vae22 import Wan22VAEDecoder
    from .stfile import iter_nocache, load_nocache

    def keep(k):
        return not k.startswith(("encoder.", "conv1."))

    vae = Wan22VAEDecoder(z_dim=48)
    if bf16:
        w = {}
        for part in iter_nocache(str(path), keep, batch_bytes=256 << 20):
            conv = {k: (v.astype(mx.bfloat16) if v.dtype == mx.float32 else v) for k, v in part.items()}
            mx.eval(list(conv.values()))
            w.update(conv)
            del part
    else:
        w = load_nocache(str(path), keep)
    vae.load_weights(list(w.items()), strict=False)
    mx.eval(vae.parameters())
    return vae


def video_tokens(x):
    """[48, T, H, W] -> [T*H*W, 48]"""
    return x.transpose(1, 2, 3, 0).reshape(-1, x.shape[0])


def tokens_to_video(v, t: int, h: int, w: int):
    return v.reshape(t, h, w, -1).transpose(3, 0, 1, 2)


def _pre_text(aw, ctx):
    """Text rows of the stream input ([nt, 4, 3072] bf16); the same at every step."""
    import mlx.core as mx

    from .model import pre_adapter
    return pre_adapter(aw, ctx[:0, :48], ctx[:0, :64], ctx, 0.0, 0.0) if ctx.shape[0] else None


def _pre_adapter_chunked(aw, vt, at, text_rows, t_video: float, t_audio: float, chunk: int):
    """model.pre_adapter, video tokens in chunks and each piece evaluated at once (the whole-sequence fp32
    intermediates were ~2.4 GB per sequence at 256x448). Same per-row math, so identical values."""
    import mlx.core as mx

    from .model import pre_adapter
    parts = []
    for a in range(0, vt.shape[0], chunk):
        p = pre_adapter(aw, vt[a:a + chunk], at[:0], vt[:0, :0], t_video, t_audio)
        mx.eval(p)
        parts.append(p)
    if at.shape[0]:
        p = pre_adapter(aw, vt[:0], at, vt[:0, :0], t_video, t_audio)
        mx.eval(p)
        parts.append(p)
    if text_rows is not None:
        parts.append(text_rows)
    out = mx.concatenate(parts, 0) if len(parts) > 1 else parts[0]
    mx.eval(out)
    return out


def _post_adapter_chunked(aw, s, seg, chunk: int):
    """model.post_adapter with less memory: the fp32 cast + RMS norm run in row chunks (row-wise ops, identical),
    the final matmuls run once on the whole normed block (a row-chunked [n, 12288] matmul rounds differently,
    measured on the real weights), and nothing of both sequences is alive at once."""
    import mlx.core as mx

    from .model import F32, rms_norm
    nv, na, _ = seg.counts
    x = s.reshape(s.shape[0], -1)
    parts = []
    for a in range(0, nv, chunk):
        b = min(nv, a + chunk)
        n = rms_norm(x[a:b].astype(F32), aw["post_adapter.final_norm_video.weight"])
        mx.eval(n)
        parts.append(n)
    nrm = mx.concatenate(parts, 0) if len(parts) > 1 else parts[0]
    mx.eval(nrm)
    del parts
    v = nrm @ aw["post_adapter.final_linear_video.weight"].T
    mx.eval(v)
    del nrm
    au = rms_norm(x[nv:nv + na].astype(F32), aw["post_adapter.final_norm_audio.weight"]) @ aw["post_adapter.final_linear_audio.weight"].T
    mx.eval(au)
    return v, au


class Magi2Pipeline:
    def __init__(self, model_dir: Path, report: Callable[[float, str], None] = None,
                 check: Callable[[], None] = None, log: Callable[[str], None] = None):
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "shuttrr.json").read_text())
        self.report = report or (lambda p, s: None)
        self.check = check or (lambda: None)
        self.log = log or (lambda m: print(m, flush=True))
        self.timings: Dict[str, float] = {}
        self.peaks: Dict[str, float] = {}

    # -- stages ----------------------------------------------------------------------------
    def encode_text(self, s: Settings):
        import mlx.core as mx

        from .prompt import DEFAULT_NEGATIVE_PROMPT
        from .text_encoder import Qwen35Encoder

        t0 = time.time()
        mx.reset_peak_memory()
        enc = Qwen35Encoder(self.dir / "text_encoder", window=auto_window(s.text_window))
        n = enc.n
        out = []
        prompts = [s.prompt, s.negative_prompt if s.negative_prompt is not None else DEFAULT_NEGATIVE_PROMPT]
        for pi, p in enumerate(prompts):
            def on_layer(i, pi=pi):
                self.report(0.04 * (pi * n + i + 1) / (2 * n), "Reading the prompt")
            e = enc.encode(p, check=self.check, on_layer=on_layer)
            mx.eval(e)
            out.append(e)
        del enc
        gc.collect()
        mx.clear_cache()
        self.timings["text_s"] = round(time.time() - t0, 1)
        self.peaks["text_gb"] = round(mx.get_peak_memory() / 2**30, 2)
        return out

    def denoise(self, s: Settings, ctx, ctx_null):
        import mlx.core as mx

        from shutter.families.wan.model.scheduler import FlowUniPCScheduler
        from .model import Magi2Preview, SeqState, Segments, build_rope, post_adapter, pre_adapter
        from .weights import MixedLayers, StreamedLayers, layer_files, load_adapters

        t0 = time.time()
        mx.clear_cache()
        mx.reset_peak_memory()
        arch = self.meta["arch"]
        files = layer_files(self.dir)
        aw = load_adapters(self.dir)
        mx.eval(list(aw.values()))
        window = auto_window(s.window)
        lt, lh, lw, la = latent_shape(s)
        # The text rows of the stream input never change (text has t = 0): embed them once, then drop the 250 MB
        # text embedder.
        texts = [_pre_text(aw, c) for c in (ctx, ctx_null)]
        mx.eval(texts)
        aw = {k: v for k, v in aw.items() if not k.startswith("pre_adapter.text_embedder.")}
        gc.collect()
        mx.clear_cache()
        if s.resident_layers >= len(files):
            from .weights import ResidentLayers
            src = ResidentLayers(files)
        elif s.resident_layers > 0:
            src = MixedLayers(files, s.resident_layers, window=window)
        else:
            src = StreamedLayers(files, window=window)
        model = Magi2Preview(arch, aw, src, chunk=s.chunk, attn_chunk=s.attn_chunk)
        key = mx.random.key(s.seed)
        kv, ka = mx.random.split(key)
        latent = mx.random.normal((48, lt, lh, lw), key=kv)
        audio = mx.random.normal((la, 64), key=ka)
        vs, as_ = FlowUniPCScheduler(), FlowUniPCScheduler()
        vs.set_timesteps(s.steps, shift=s.shift)
        as_.set_timesteps(s.steps, shift=s.shift)
        bands = np.array(aw["pre_adapter.rope.bands"])
        ropes = []
        for c in (ctx, ctx_null):
            ropes.append(build_rope((lt, lh, lw), la, c.shape[0], bands))
        mx.eval(ropes)
        timesteps = np.array(vs.timesteps).tolist()
        step_times = []
        ac = max(256, int(s.adapter_chunk or 4096))
        for i, tstep in enumerate(timesteps):
            ts = time.time()
            tn = float(int(tstep)) / 1000.0
            vt, at = video_tokens(latent), audio
            seqs = []
            for c, txt, (cos, sin) in zip((ctx, ctx_null), texts, ropes):
                st = _pre_adapter_chunked(aw, vt, at, txt, tn, tn, ac)
                seqs.append(SeqState(st, Segments((vt.shape[0], la, c.shape[0])), cos, sin))
            base = 0.04 + 0.90 * i / len(timesteps)
            per = 0.90 / len(timesteps)

            def on_layer(li, base=base, per=per, i=i):
                self.report(base + per * (li + 1) / arch["num_layers"], f"Step {i + 1} of {len(timesteps)}")

            outs = model.forward(seqs, check=self.check, on_layer=on_layer)
            res = []
            for o, sq in zip(outs, seqs):
                res.append(_post_adapter_chunked(aw, o, sq.seg, ac))
                sq.s = None
            del outs
            (vc, ac_), (vu, au) = res
            v_cfg = vu + s.video_guidance * (vc - vu)
            a_cfg = au + s.audio_guidance * (ac_ - au)
            latent = vs.step(tokens_to_video(v_cfg, lt, lh, lw), tstep, latent)
            audio = as_.step(a_cfg, tstep, audio)
            mx.eval(latent, audio)
            del seqs, res, vc, ac_, vu, au, v_cfg, a_cfg
            step_times.append(time.time() - ts)
            self.log(f"step {i + 1}/{len(timesteps)} t={int(tstep)} {step_times[-1]:.1f}s "
                     f"peak {mx.get_peak_memory() / 2**30:.2f} GB")
        if hasattr(src, "stats"):
            self.log(f"stream: {json.dumps(src.stats())}")
        src.close()
        del model, aw, src, texts, ropes
        gc.collect()
        mx.clear_cache()
        self.timings["denoise_s"] = round(time.time() - t0, 1)
        self.timings["step_s"] = round(float(np.median(step_times)), 2) if step_times else 0
        self.peaks["denoise_gb"] = round(mx.get_peak_memory() / 2**30, 2)
        return latent, audio

    def decode(self, s: Settings, latent, audio):
        import mlx.core as mx

        from shutter.families.wan.model.vae22 import Wan22VAEDecoder, decode_stream, denormalize_latents
        from .audio_vae import decode_audio

        t0 = time.time()
        mx.reset_peak_memory()
        self.report(0.95, "Decoding video")
        vae = load_vae_decoder(self.dir / "vae" / "model.safetensors", bf16=s.vae_bf16)
        z = denormalize_latents(latent.transpose(1, 2, 3, 0)[None])
        mx.eval(z)
        frames = []

        def sink(fr):
            a = np.array(fr[0, 0])
            frames.append(np.clip((a + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8))

        decode_stream(vae, z, sink)
        del vae, z
        gc.collect()
        mx.clear_cache()
        self.peaks["vae_gb"] = round(mx.get_peak_memory() / 2**30, 2)
        mx.reset_peak_memory()
        self.report(0.98, "Decoding sound")
        wav, sr = decode_audio(self.dir / "audio_vae", audio, chunk=auto_audio_chunk(s.audio_chunk))
        gc.collect()
        mx.clear_cache()
        self.peaks["audio_gb"] = round(mx.get_peak_memory() / 2**30, 2)
        self.timings["decode_s"] = round(time.time() - t0, 1)
        self.peaks["decode_gb"] = max(self.peaks["vae_gb"], self.peaks["audio_gb"])
        return np.stack(frames), wav, sr

    def run(self, s: Settings) -> dict:
        t0 = time.time()
        ctx, ctx_null = self.encode_text(s)
        latent, audio = self.denoise(s, ctx, ctx_null)
        del ctx, ctx_null
        out = s.output or str(self.dir / "out.mp4")
        # save the latents before decoding: a decode / ffmpeg failure then never costs the whole run
        # (redo with `--from-latents <file>`)
        saved = save_latents(out + ".latents.npz", s, latent, audio)
        self.log(f"latents saved: {saved}")
        video, wav, sr = self.decode(s, latent, audio)
        write_mp4(out, video, s.fps, wav, sr)
        self.timings["total_s"] = round(time.time() - t0, 1)
        return {"output": out, "frames": int(video.shape[0]), "size": [int(video.shape[2]), int(video.shape[1])],
                "latents": saved, "timings": self.timings, "peaks_gb": self.peaks}

    def decode_saved(self, path: str, output: Optional[str] = None) -> dict:
        """Decode + write the mp4 from a ``save_latents`` file (no text encode / denoise)."""
        import mlx.core as mx

        z = np.load(path)
        s = Settings(**json.loads(str(z["settings"])))
        if output:
            s.output = output
        video, wav, sr = self.decode(s, mx.array(z["latent"]), mx.array(z["audio"]))
        out = s.output or path[: -len(".latents.npz")]
        write_mp4(out, video, s.fps, wav, sr)
        return {"output": out, "frames": int(video.shape[0]), "timings": self.timings, "peaks_gb": self.peaks}


def save_latents(path: str, s: Settings, latent, audio) -> str:
    """Final video + audio latents (fp32) and the settings, as one .npz."""
    from dataclasses import asdict

    meta = {k: v for k, v in asdict(s).items() if k != "notes"}
    tmp = path + ".tmp.npz"
    np.savez(tmp, latent=np.array(latent), audio=np.array(audio), settings=np.array(json.dumps(meta)))
    os.replace(tmp, path)
    return path


def write_mp4(path: str, frames: np.ndarray, fps: float, wav: Optional[np.ndarray], sr: int) -> None:
    import wave

    h, w = frames.shape[1:3]
    tmp_wav = None
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-"]
    if wav is not None:
        tmp_wav = path + ".wav"
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        with wave.open(tmp_wav, "wb") as f:
            f.setnchannels(pcm.shape[1] if pcm.ndim > 1 else 1)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes(pcm.tobytes())
        cmd += ["-i", tmp_wav, "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", path]
    p = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
    if tmp_wav:
        os.remove(tmp_wav)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.decode()[-400:]}")


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="MAGI-2 preview text-to-video")
    ap.add_argument("model_dir")
    ap.add_argument("prompt", nargs="?", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-latents", default="", help="decode a saved .latents.npz instead of generating")
    ap.add_argument("--window", type=int, default=0, help="streamed layer slots (0 = auto)")
    ap.add_argument("--audio-chunk", type=int, default=0)
    ap.add_argument("--vae-bf16", action="store_true", help="VAE weights in bf16 (smaller, not bit-identical)")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=896)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--resident", type=int, default=0)
    ap.add_argument("--cap-gb", type=float, default=0)
    a = ap.parse_args(argv)
    import mlx.core as mx

    if a.cap_gb:
        mx.set_memory_limit(int(a.cap_gb * 2**30))
    mx.set_cache_limit(2 * 2**30)
    if a.from_latents:
        res = Magi2Pipeline(Path(a.model_dir)).decode_saved(a.from_latents, a.out)
        print(json.dumps(res))
        return 0
    s = Settings(prompt=a.prompt, width=a.width, height=a.height, seconds=a.seconds, steps=a.steps, seed=a.seed,
                 chunk=a.chunk, resident_layers=a.resident, output=a.out, window=a.window,
                 audio_chunk=a.audio_chunk, vae_bf16=a.vae_bf16)
    res = Magi2Pipeline(Path(a.model_dir)).run(s)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
