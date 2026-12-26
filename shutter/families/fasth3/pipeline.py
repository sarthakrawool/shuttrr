"""FastH3 text (or first / last frame) to video with sound, on a Mac with the 8-bit transformer resident or streamed.

Stages and what is in memory during each (`RUNGS` is the memory step table):

    encode   MiniMax H3's Qwen3-VL-32B text layers (50), one layer at a time (~0.4 GB at a time); the vision tower
             (1.2 GB) for a first / last frame; the video VAE's encoder for the keyframe latents.
    denoise  the transformer: resident / staged = the whole 8-bit stack (~36 GB); stream_wide / stream_tight = the
             50-block stack read from the SSD as it runs, 8 or 2 blocks in memory (~0.73 GB each), the rest (~1.2 GB:
             embedders, token refiner, time MLP, heads) stays. The packed sequence is small (13 K rows at 864x480,
             124 frames), so activations are a few GB.
    decode   the video VAE's ViT decoder (or the 2x detail decoder) over 256-pixel tiles, then the audio VAE.

Sampling is the checkpoint's own (fastvideo_inference.json): 8 forwards on its DMD rungs, video shift 10, audio
shift 3, no guidance, routed attention (80 % of the video tiles skipped per query tile). Every memory step runs the
same ops on the same bytes in the same order, so it gives the same clip.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from shutter.families.zimage import weights as W
from shutter.families.zimage.pipeline import Meter

GB = 1024**3
FPS = 24
FRAMES_PER_CHUNK, LATENTS_PER_CHUNK = 17, 5
AUDIO_LATENTS_PER_SECOND = 40
VAE_SPATIAL = 16
SIZE_MULTIPLE = 32
MIN_SIDE, MAX_SIDE = 256, 2048
MAX_FRAMES = 15 * FPS + 5                       # 365 = 17 * 21 + 8 -> clipped to 17n+5 below
KEYFRAME_ENCODE_SEED = 42
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
AUDIO_PEAK = 0.89

RUNGS: dict[str, dict[str, Any]] = {
    "resident": {"window": 0, "keep_dit": True},
    "split": {"window": 0, "keep_dit": True},
    "staged": {"window": 0, "keep_dit": False},
    "stream_wide": {"window": 8, "keep_dit": False},
    "stream_tight": {"window": 2, "keep_dit": False},
    # streams the bf16 stack like stream_tight and keeps as many blocks pinned as the Mac can spare, changing it
    # between blocks (shutter.core.adaptive); same bytes and ops as stream_tight: the same clip
    "adaptive": {"window": 2, "keep_dit": False, "adaptive": True},
}
#: blocks held while streaming the bf16 stack (1.37 GB each): window 8 pushed swap beside Inkling (22 GB) on 64 GB
BF16_WINDOWS = {"stream_wide": 4, "stream_tight": 2}
_BLOCK = re.compile(r"^transformer_blocks\.(\d+)\.")


def latent_frames(frames: int) -> int:
    if frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK:
        raise ValueError(f"frames must be 17n+5 (22, 39, 56, 73, 90, 107, 124, 141, ...), got {frames}")
    return (frames - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2


def audio_latents(frames: int) -> int:
    return round(frames / FPS * AUDIO_LATENTS_PER_SECOND)


def sequence_rows(width: int, height: int, frames: int, text: int = 300, keyframes: int = 0,
                  extra: int = 0) -> int:
    """Rows of the packed sequence; `extra` = reference rows (FastH3 Omni) beyond the text estimate."""
    per = (height // 32) * (width // 32)
    return text + keyframes * per + 2 * audio_latents(frames) + latent_frames(frames) * per + int(extra)


@dataclass
class Settings:
    prompt: str
    width: int = 864
    height: int = 480
    frames: int = 124
    seed: int = 0
    steps: int = 8
    first_frame: Optional[str] = None
    last_frame: Optional[str] = None
    x2: bool = False
    crop: Optional[tuple[int, int]] = None
    loras: list = field(default_factory=list)            # [(path, strength)]
    dense: bool = False
    vsa_impl: str = "flash"
    face_fix: int = 0                                    # face fix refine steps: 0 off, 1 (default on), 2 stronger
    face_canvas: Optional[int] = None                    # 512 / 768; None = by free memory (facerefine.pick_canvas)
    notes: list[str] = field(default_factory=list)
    references: list = field(default_factory=list)       # ref2va.Ref, in order (FastH3 Omni)
    reference_max_pixels: Optional[int] = None           # ref2va.max_pixels_of; None = the trained sizes
    reuse_refs: bool = False                             # refkv: text + reference K/V recorded once (lossy, opt-in)
    reuse_refs_every: int = 0                            # record again every N steps (0 = only on step 1)
    reuse_refs_storage: str = "int8"

    @property
    def keyframes(self) -> list[str]:
        return [k for k, p in (("first", self.first_frame), ("last", self.last_frame)) if p]


def align(s: Settings) -> Settings:
    for k in ("width", "height"):
        v = int(getattr(s, k))
        a = min(MAX_SIDE, max(MIN_SIDE, int(round(v / SIZE_MULTIPLE)) * SIZE_MULTIPLE))
        if a != v:
            s.notes.append(f"{k} {v} is not a multiple of {SIZE_MULTIPLE}: used {a}")
        setattr(s, k, a)
    return s


class _TextSide:
    """The H3-Image pipeline's prompt encoder (same Qwen3-VL-32B text layers, read one at a time), with MiniMax H3
    video's picture label."""

    PICTURE_LABEL = "<Picture {i}>: "

    def __init__(self, folder: Path, check, report):
        from shutter.families.h3image.model import TE_CONFIG
        from shutter.families.h3image.pipeline import H3ImagePipeline
        self.dir = Path(folder)
        self.te = W.Component(self.dir / "text_encoder")
        self.te_cfg = dict(TE_CONFIG)
        self.te_layers = len({int(m.group(1)) for n in self.te.weight_map
                              for m in [re.match(r"^layers\.(\d+)\.", n)] if m})
        self.check, self.report = check, report
        self._encode = H3ImagePipeline.encode.__get__(self)
        self.vision = H3ImagePipeline.vision.__get__(self)

    def encode(self, prompt: str, images: Optional[list] = None):
        """((1, n, 5120) bfloat16 states, truncated, row tags: 1 text / 0 video)."""
        if images:
            return self._encode(prompt, images)
        h, truncated = self._encode(prompt)
        return h, truncated, [1] * int(h.shape[1])


def prepare_keyframe(path: str, width: int, height: int, stretch: bool):
    """minimax-h3-mlx `prepare_keyframe_image`: the first keyframe is stretched onto the canvas, a second one is
    cover-cropped."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if img.size == (width, height):
        return img
    if stretch:
        return img.resize((width, height), Image.Resampling.LANCZOS)
    scale = max(width / img.size[0], height / img.size[1])
    size = (max(width, round(img.size[0] * scale)), max(height, round(img.size[1] * scale)))
    left, top = max(0, (size[0] - width) // 2), max(0, (size[1] - height) // 2)
    return img.resize(size, Image.Resampling.LANCZOS).crop((left, top, left + width, top + height))


def load_video_vae(folder: Path):
    """minimax-h3-mlx `load_video_vae` (Apache-2.0): the whole video VAE (its encoder is used for keyframes)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from shutter.families.fasth3.video_vae import VideoVAE, VideoVAEConfig
    wrapper = json.loads((folder / "config.json").read_text())
    source = json.loads((folder / "source" / "config.json").read_text())
    ch = source["ch"]
    cfg = VideoVAEConfig(
        in_channels=source["in_channels"], out_channels=source["out_ch"], latent_channels=source["z_channels"],
        block_out_channels=tuple(ch * m for m in source["ch_mult"]), layers_per_block=source["num_res_blocks"],
        spatial_downsample_factors=tuple(source["space_down"]),
        temporal_downsample_factors=tuple(source["time_down"]),
        decoder_num_layers=source["vit_decoder_kwargs"]["num_layers"],
        decoder_num_attention_heads=source["vit_decoder_kwargs"]["heads"],
        decoder_attention_head_dim=source["vit_decoder_kwargs"]["dim_head"],
        decoder_rope_theta=source["vit_decoder_kwargs"]["rope_theta"],
        decoder_rope_dim_ratio=source["vit_decoder_kwargs"]["rope_dim_ratio"],
        clip_length=wrapper.get("vae_clip_length", 17), token_drop=wrapper.get("vae_token_drop", 3),
        latents_mean=tuple(wrapper.get("latents_mean", ())), latents_std=tuple(wrapper.get("latents_std", ())))
    model = VideoVAE(cfg)
    expected = {k for k, _ in tree_flatten(model.parameters())}
    weights = {}
    for key, t in mx.load(str(folder / "source" / "model.safetensors")).items():
        if key in ("decoder.mask_token", "latents_mean", "latents_std") or key not in expected:
            continue
        if not key.startswith("encoder.") and not key.startswith("quant_conv"):
            continue                                         # only the encoder half is needed here
        if t.ndim == 5:
            with mx.stream(mx.cpu):
                t = mx.contiguous(t.transpose(0, 2, 3, 4, 1))
                mx.eval(t)
        weights[key] = t
    model.update(tree_unflatten(list(weights.items())), strict=False)
    # only the encoder half is used: drop the decoder before anything evaluates its (random, 9 GB float32) init
    import mlx.nn as nn
    model.decoder = nn.Module()
    model.post_quant_conv = nn.Module()
    mx.eval(model.parameters())
    return model


def encode_keyframes(vae, images: list, height: int, width: int, patch=(1, 2, 2)):
    """minimax-h3-mlx `encode_keyframe_rows` (Apache-2.0): spatial encoder only, the posterior sampled under its own
    seed 42, the latent rounded through float16 before normalisation (the released model relies on it)."""
    import mlx.core as mx
    from shutter.families.fasth3.packing import patchify
    cfg = vae.config
    lmean = mx.array(np.array(cfg.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
    lstd = mx.array(np.array(cfg.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
    pmean = np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
    pstd = np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
    mx.random.seed(KEYFRAME_ENCODE_SEED)
    rows = []
    for img in images:
        px = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None, :, None]
        px = (px / 255.0 - pmean) / pstd
        moments = vae._encode_clip(mx.array(px).transpose(0, 2, 3, 4, 1))
        c = cfg.latent_channels
        mean, logvar = moments[..., :c], mx.clip(moments[..., c:], -30.0, 20.0)
        lat = mean + mx.exp(0.5 * logvar) * mx.random.normal(mean.shape)
        lat = lat.transpose(0, 4, 1, 2, 3).astype(mx.float16).astype(mx.float32)
        rows.append(patchify((lat - lmean) / lstd, patch))
    out = mx.concatenate(rows)
    mx.eval(out)
    return out


def load_audio_vae(folder: Path):
    """minimax-h3-mlx `load_audio_vae` (Apache-2.0): weight norm folded at load."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from shutter.families.fasth3.audio_vae import AudioVAE, AudioVAEConfig
    kw = json.loads((folder / "metadata.json").read_text())["metadata"]["kwargs"]
    wrapper = json.loads((folder / "config.json").read_text())
    cfg = AudioVAEConfig(encoder_dim=kw["encoder_dim"], encoder_rates=tuple(kw["encoder_rates"]),
                         latent_dim=kw["latent_dim"], latent_channels=kw["vae_latent_channels"],
                         decoder_dim=kw["decoder_dim"], decoder_rates=tuple(kw["decoder_rates"]),
                         sampling_rate=kw["sample_rate"], latents_mean=tuple(wrapper.get("latents_mean", ())),
                         latents_std=tuple(wrapper.get("latents_std", ())))
    model = AudioVAE(cfg)
    expected = {k for k, _ in tree_flatten(model.parameters())}
    raw = dict(mx.load(str(folder / "model.safetensors")))
    weights = {}
    for key, t in raw.items():
        if key.endswith(".filter") or key in ("latents_mean", "latents_std") or key.endswith(".weight_g"):
            continue
        if key.endswith(".weight_v"):
            base = key[: -len("_v")]
            g = raw[f"{base}_g"]
            norm = mx.sqrt(mx.sum(mx.square(t.reshape(t.shape[0], -1)), axis=1)).reshape(-1, 1, 1)
            t, key = g * t / norm, base
        if key not in expected:
            continue
        if key.endswith(".weight") and t.ndim == 3:
            t = t.transpose(1, 2, 0) if ".ups." in key else t.transpose(0, 2, 1)
        elif key.endswith(".alpha") and t.ndim == 3:
            t = t.transpose(0, 2, 1)
        weights[key] = t
    model.update(tree_unflatten(list(weights.items())), strict=False)
    mx.eval(model.parameters())
    return model


def write_wav(path: Path, wave_lr: np.ndarray, rate: int) -> None:
    pcm = (np.clip(wave_lr, -1.0, 1.0) * 32767.0).astype("<i2").T.copy()      # (samples, 2)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())


def ffmpeg_path() -> str:
    """ffmpeg on PATH, else Shuttrr's own (<home>/bin), else Homebrew's."""
    import os
    found = shutil.which("ffmpeg")
    if found:
        return found
    home = Path(os.environ.get("SHUTTER_HOME") or Path.home() / ".shutter")
    for c in (home / "bin" / "ffmpeg", Path("/opt/homebrew/bin/ffmpeg"), Path("/usr/local/bin/ffmpeg")):
        if c.exists():
            return str(c)
    raise RuntimeError("ffmpeg is needed to write the clip and was not found")


def write_mp4(path: Path, frames: np.ndarray, wav: Optional[Path], fps: int = FPS, crf: int = 16) -> None:
    h, w = frames.shape[1:3]
    cmd = [ffmpeg_path(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if wav:
        cmd += ["-i", str(wav), "-map", "0:v", "-map", "1:a", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if wav:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd.append(str(path))
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def _clear_loras(dit) -> None:
    from shutter.families.fasth3.lora import TARGETS, _get
    blocks = list(getattr(dit, "transformer_blocks", []))
    blocks.extend(getattr(getattr(dit, "token_refiner", None), "refiner_blocks", []))
    for blk in blocks:
        for t in TARGETS:
            try:
                m = _get(blk, t)
            except AttributeError:  # Refiner blocks have no AdaLN projection.
                continue
            if hasattr(m, "set_adapters"):
                m.set_adapters([])


def _load_contract(folder: Path) -> dict:
    contract = json.loads((folder / "fastvideo_inference.json").read_text())
    # Correct the original local conversion without changing user files or other variants.
    manifest = folder / "fasth3.json"
    if (contract.get("dmd_denoising_steps") == [1000, 700, 400, 150] and manifest.is_file()
            and json.loads(manifest.read_text()).get("variant") == "singularity-v2-ref2va"):
        contract["dmd_denoising_steps"] = [1000, 750, 500, 250]
    return contract


class FastH3Pipeline:
    def __init__(self, model_dir: Path, model_id: str = "fasth3", *, pool=None,
                 report: Optional[Callable[[float, str], None]] = None,
                 check_cancelled: Optional[Callable[[], None]] = None, meter: Optional[Meter] = None):
        from shutter.families.fasth3.model import Config
        self.dir = Path(model_dir)
        self.model_id = model_id
        self.pool = pool
        self.report = report or (lambda p, s: None)
        self.check = check_cancelled or (lambda: None)
        self.meter = meter or Meter()
        self.dit_c = W.Component(self.dir / "transformer")
        # streaming reads the original bf16 stack when the build has it (`transformer-bf16/`): faster per step than
        # the 8-bit one (no unpacking) and the released precision; the 8-bit stack is for fully loaded runs
        bf = self.dir / "transformer-bf16"
        self.stream_c = W.Component(bf) if (bf / "model.safetensors.index.json").exists() else self.dit_c
        self.stream_precision = "bf16" if self.stream_c is not self.dit_c else self._stack_precision(self.dir / "transformer")
        q4 = self.dir / "transformer-q4"
        self.has_q4 = (q4 / "model.safetensors.index.json").exists()
        self.has_w8 = (self.dir / "transformer-w8" / "model.safetensors.index.json").exists()
        self.contract = _load_contract(self.dir)
        self.cfg = Config.from_dict(json.loads((self.dir / "transformer" / "config.json").read_text()),
                                    attention_backend=self.contract.get("attention_backend",
                                                                       "VIDEO_SPARSE_ATTN_H3"))
        self.n_blocks = len({int(m.group(1)) for n in self.dit_c.weight_map for m in [_BLOCK.match(n)] if m})
        self.stream_stats: dict[str, Any] = {}
        self.stream_window: Optional[int] = None
        self.timings: dict[str, float] = {}
        self.adaptive_config = None           # shutter.core.adaptive.AdaptiveConfig (adapter sets it)
        self.adaptive_log: Optional[str] = None
        self.adaptive_fixed: Optional[int] = None   # pin exactly this many blocks (knee measurements)
        self.adaptive_protected = None        # callable -> bool: a protected service (oMLX, Inkling) runs
        self.adaptive_pending = 0             # denoise working memory not yet allocated when the stack starts
        self.adaptive_summary: dict[str, Any] = {}
        self.decode_batch: Optional[int] = None   # ViT tiles per batch in the video decode (default 4)
        self.chunked_decode: Optional[bool] = None  # None = default (clip by clip); False = the whole clip at once
        self.save_latents: Optional[str] = None   # .npz path: keep the denoised latents (decode tests)
        self.face_fix_before: Optional[str] = None  # .mp4 path: also write the clip as it was before the face fix
        self.decoder_bf16: bool = False           # load the video decoder in bfloat16 (4.5 GB instead of 9.0; 16 GB profile)
        # read the video decoder's 36 ViT blocks one at a time during the decode (vae_video.frames_layerwise): same
        # frames as a batch-1 decode, the decoder's 9 GB of float32 weights never in memory at once.
        # None = on whenever the decode runs one tile at a time (Macs under 40 GB); False = off
        self.layerwise_decode: Optional[bool] = None

    @staticmethod
    def _stack_precision(folder: Path) -> str:
        """"bf16" / "8-bit" / "4-bit" from a stack's index metadata (a published package keeps one stack as
        transformer/: the 4-bit or the released bf16 one)."""
        try:
            meta = json.loads((folder / "model.safetensors.index.json").read_text()).get("metadata") or {}
        except (OSError, ValueError):
            return "8-bit"
        bits = (meta.get("quantization") or {}).get("bits")
        return "bf16" if not bits else f"{int(bits)}-bit" if str(bits).isdigit() else "8-bit"

    def use_stream_precision(self, which: str) -> None:
        """Streaming reads "bf16" (released stack), "8-bit" (transformer/) or "4-bit" (transformer-q4/, low memory)."""
        if which == "w8a8" and self.has_w8:
            self.stream_c, self.stream_precision = W.Component(self.dir / "transformer-w8"), "w8a8"
        elif which == "4-bit" and self.has_q4:
            self.stream_c, self.stream_precision = W.Component(self.dir / "transformer-q4"), "4-bit"
        elif which in ("4-bit", "8-bit"):
            actual = self._stack_precision(self.dir / "transformer")
            if actual != which:
                raise ValueError(f"Requested {which} streaming but the installed stack is {actual}")
            self.stream_c, self.stream_precision = self.dit_c, actual
        elif which == "bf16" and (self.dir / "transformer-bf16" / "model.safetensors.index.json").exists():
            self.stream_c, self.stream_precision = W.Component(self.dir / "transformer-bf16"), "bf16"

    # ---- sizes
    def shell_bytes(self, comp=None) -> int:
        return W.part_bytes(comp or self.dit_c, lambda n: not _BLOCK.match(n))

    def part_sizes(self) -> dict[str, int]:
        te = W.Component(self.dir / "text_encoder")
        return {"te_layer": W.part_bytes(te, lambda n: n.startswith("layers.0.")), "te_layers": 50,
                "dit": W.part_bytes(self.dit_c, lambda n: True),
                "dit_block": W.part_bytes(self.dit_c, lambda n: n.startswith("transformer_blocks.0.")),
                "dit_blocks": self.n_blocks, "dit_shell": self.shell_bytes(),
                "stream_block": W.part_bytes(self.stream_c, lambda n: n.startswith("transformer_blocks.0.")),
                "stream_shell": self.shell_bytes(self.stream_c),
                "vae": int(4.2 * GB), "x2": self.x2_path().stat().st_size if self.x2_path() else 0}

    def x2_path(self) -> Optional[Path]:
        d = self.dir / "x2"
        files = sorted(d.glob("*.safetensors")) if d.is_dir() else []
        return files[0] if files else None

    # ---- transformer
    def _key(self) -> str:
        return f"fasth3/{self.model_id}/dit"

    def _shell_key(self) -> str:
        return f"fasth3/{self.model_id}/shell-{self.stream_precision}"

    def _load_dit(self, build_blocks: bool, comp=None):
        import mlx.core as mx
        from shutter.families.fasth3.model import FastH3DiT
        from mlx.utils import tree_unflatten
        from shutter.families.fasth3.convert import FLOAT32
        dit = FastH3DiT(self.cfg, build_blocks=False)
        comp = comp or self.dit_c
        shell = comp.load([n for n in comp.weight_map if not _BLOCK.match(n)], nocache=True)
        W.load_into(dit, {k: (v.astype(mx.float32) if k.startswith(FLOAT32) else v) for k, v in shell.items()})
        mx.eval(dit.parameters())
        del shell
        if build_blocks:
            # one block at a time: the read buffer of a block is freed before the next is read, so loading the
            # 35 GB stack never holds a second copy of it (reading it whole doubled the peak and pushed macOS to swap)
            from shutter.families.fasth3.model import Block
            blocks = []
            for i in range(self.n_blocks):
                self.check()
                pre = f"transformer_blocks.{i}."
                t = W.strip(self.dit_c.load(self.dit_c.names(pre), nocache=True), pre)
                b = Block(self.cfg)
                W.load_into(b, t)
                mx.eval(b.parameters())
                del t
                blocks.append(b)
                mx.clear_cache()
            dit.transformer_blocks = blocks
        return dit

    def load_shell(self):
        return self.pool.get(self._shell_key(), lambda: self._load_dit(False, self.stream_c),
                             self.shell_bytes(self.stream_c), residency="streamed")

    def dit(self, rung: str):
        """(transformer, blocks runner or None, release())."""
        r = RUNGS[rung]
        if self.pool is not None and self._key() in self.pool:
            return self.pool.get(self._key(), lambda: self._load_dit(True), self.dit_c.total_bytes()), None, \
                (lambda: None)
        shell_pooled = self.pool is not None and self._shell_key() in self.pool
        if r.get("adaptive"):
            dit = self.load_shell() if self.pool is not None else self._load_dit(False, self.stream_c)
            stack = self._adaptive_blocks()
            return dit, stack, stack.close
        window = (BF16_WINDOWS.get(rung) if self.stream_precision == "bf16" else None) or r["window"]
        if window:
            dit = self.load_shell() if self.pool is not None else self._load_dit(False, self.stream_c)
            stack = self._streamed_blocks(int(self.stream_window or window))
            return dit, stack, stack.close
        if shell_pooled:
            self.pool.release(self._shell_key())
        size = self.dit_c.total_bytes()
        if self.pool is not None and r["keep_dit"]:
            return self.pool.get(self._key(), lambda: self._load_dit(True), size), None, (lambda: None)
        return self._load_dit(True), None, (lambda: None)

    def _streamed_blocks(self, window: int):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_unflatten
        from shutter.core.stream import SlotStreamer, group_names_by_block
        from shutter.families.fasth3.model import Block, use_w8
        index = self.stream_c.tensor_index()
        groups, _ = group_names_by_block(index.names(), pattern=r"^(transformer_blocks)\.(\d+)\.")
        streamer = SlotStreamer(index, groups, window=window, readahead=max(1, window - 1), cyclic=True,
                                nocache=True)
        index.set_nocache(True)
        empty = mx.zeros((0,), dtype=mx.float32)
        pipe = self
        holder: dict[str, Any] = {}

        def shell_for(local):
            sh = holder.get("shell")
            if sh is None:
                sh = Block(pipe.cfg)
                nn.quantize(sh, class_predicate=lambda path, m: W.stored_quant(local, path, m))
                use_w8(sh, local)
                holder["shell"] = sh
                if pipe.lora_hook is not None:
                    pipe.lora_hook(sh, None)
            return sh

        class Blocks:
            def __call__(self, x, temb, segs, rope, route):
                for i in range(len(streamer)):
                    pipe.check()
                    with streamer.block(i) as tensors:
                        local = {_BLOCK.sub("", n, count=1): a for n, a in tensors.items()}
                        sh = shell_for(local)
                        if pipe.lora_hook is not None:
                            local = pipe.lora_hook(sh, i, local)
                        sh.update(tree_unflatten(list(local.items())), strict=False)
                        x = sh(x, temb, segs, rope, route)
                        mx.eval(x)
                        sh.update(tree_unflatten([(k, empty) for k, _ in tree_flatten(sh.parameters())
                                                  if not (".lora_" in k or k.endswith((".A", ".B")))]),
                                  strict=False)
                        tensors = local = None
                return x

            def close(self):
                pipe.stream_stats = streamer.stats()
                streamer.close()
                index.close()

        return Blocks()

    def _adaptive_blocks(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_unflatten
        from shutter.core import adaptive as A
        from shutter.core.stream import group_names_by_block
        from shutter.families.fasth3.model import Block, use_w8
        index = self.stream_c.tensor_index()
        groups, _ = group_names_by_block(index.names(), pattern=r"^(transformer_blocks)\.(\d+)\.")
        index.set_nocache(True)
        unit = max(index.nbytes(g) for g in groups)
        probe = A.default_fast_probe()
        cfg = self.adaptive_config or A.AdaptiveConfig()
        if not cfg.wired_limit_bytes:
            cfg.wired_limit_bytes = A.wired_limit_bytes(probe if isinstance(probe, A.FastMacProbe) else None)
        ctl = A.AdaptiveController(unit, unit, len(groups), config=cfg, probe=probe,
                                   pending_bytes=self.adaptive_pending, protected=self.adaptive_protected,
                                   log_path=self.adaptive_log)
        empty = mx.zeros((0,), dtype=mx.float32)
        pipe = self
        holder: dict[str, Any] = {}
        ctx: dict[str, Any] = {}

        def shell_for(local):
            sh = holder.get("shell")
            if sh is None:
                sh = Block(pipe.cfg)
                nn.quantize(sh, class_predicate=lambda path, m: W.stored_quant(local, path, m))
                use_w8(sh, local)
                holder["shell"] = sh
                if pipe.lora_hook is not None:
                    pipe.lora_hook(sh, None)
            return sh

        def run_block(i, tensors, x):
            local = {_BLOCK.sub("", n, count=1): a for n, a in tensors.items()}
            sh = shell_for(local)
            if pipe.lora_hook is not None:
                local = pipe.lora_hook(sh, i, local)
            sh.update(tree_unflatten(list(local.items())), strict=False)
            x = sh(x, ctx["temb"], ctx["segs"], ctx["rope"], ctx["route"])
            mx.eval(x)
            sh.update(tree_unflatten([(k, empty) for k, _ in tree_flatten(sh.parameters())
                                      if not (".lora_" in k or k.endswith((".A", ".B")))]), strict=False)
            return x

        stack = A.AdaptiveStack(index, groups, run_block, ctl, check=self.check, fixed_units=self.adaptive_fixed)

        class Blocks:
            controller = ctl

            def __call__(self, x, temb, segs, rope, route):
                ctx.update(temb=temb, segs=segs, rope=rope, route=route)
                return stack(x)

            def room(self) -> int:
                return ctl.room()

            @property
            def pinned(self) -> int:
                return len(stack.pins)

            def close(self):
                if stack.closed:
                    return
                info = stack.close()
                pipe.stream_stats = info.pop("stream", {})
                pipe.adaptive_summary = info
                ctx.clear()
                holder.clear()
                index.close()

        return Blocks()

    lora_hook = None          # set by the adapter: (shell, block index, local tensors) -> local tensors

    # ---- encode + layout + noise + schedule
    def _schedules(self, s: Settings, pdd_plan):
        from shutter.families.fasth3.schedule import Schedule
        if pdd_plan is not None:
            if s.steps and s.steps != pdd_plan.steps:
                s.notes.append(f"FastH3 Omni runs exactly {pdd_plan.steps} steps (one per trained block): "
                               f"{s.steps} not used")
            s.steps = pdd_plan.steps
            return Schedule.from_sigmas(pdd_plan.sigmas["video"]), Schedule.from_sigmas(pdd_plan.sigmas["audio"])
        nodes = tuple(n / 1000.0 for n in self.contract["dmd_denoising_steps"])
        if s.steps and s.steps != len(nodes):
            nodes = tuple(nodes[0] * (1 - i / s.steps) for i in range(s.steps))
            s.notes.append(f"FastH3 resampled to {s.steps} forwards (trained for {len(self.contract['dmd_denoising_steps'])})")
        return (Schedule(float(self.contract.get("video_scheduler_shift", 10.0)), 0, nodes=nodes),
                Schedule(float(self.contract.get("audio_scheduler_shift", 3.0)), 0, nodes=nodes))

    def _prepare_plain(self, s: Settings, lf: int, lh: int, lw: int, al: int, t0: float, pdd_plan=None):
        """Text (or first / last frame) to video: TensorFold's sampler order."""
        import mlx.core as mx
        from shutter.families.fasth3 import packing as PK
        kimgs = []
        if s.first_frame:
            kimgs.append(prepare_keyframe(s.first_frame, s.width, s.height, stretch=True))
        if s.last_frame:
            kimgs.append(prepare_keyframe(s.last_frame, s.width, s.height, stretch=not kimgs))
        self.report(0.0, "reading the prompt")
        if kimgs and not (self.dir / "vision").is_dir():
            raise RuntimeError("this FastH3 build has no vision/ folder: a first or last frame needs the picture "
                               "reader of the MiniMax-H3-Image build")
        text, truncated, tags = self._encode_cached(s.prompt, kimgs)
        if truncated:
            s.notes.append("the prompt was longer than 1024 tokens: the end was cut off")
        condition = None
        if kimgs:
            self.report(0.03, "reading the keyframes")
            vae = load_video_vae(self.dir / "video_vae")
            condition = encode_keyframes(vae, kimgs, s.height, s.width, self.cfg.patch_size)
            del vae
        gc.collect()
        mx.clear_cache()
        self.timings["encode_s"] = round(time.time() - t0, 1)
        self.check()
        packed = PK.layout(tags, lf, lh, lw, al, self.cfg.patch_size, tuple(s.keyframes))
        held = packed.condition_video_rows
        mx.random.seed(int(s.seed))
        if condition is not None:
            noise = mx.random.normal(condition.shape).astype(mx.float32)
            lvl = float(np.float32(PK.KEYFRAME_NOISE))
            condition = lvl * condition.astype(mx.float32) + float(np.float32(1.0) - np.float32(PK.KEYFRAME_NOISE)) \
                * noise
        video = mx.random.normal((1, self.cfg.in_channels, lf, lh, lw))
        audio = mx.random.normal((al * PK.AUDIO_CHANNELS, self.cfg.audio_in_channels)).astype(mx.float32)
        video = PK.patchify(video.astype(mx.float32), self.cfg.patch_size)
        vs, aus = self._schedules(s, pdd_plan)
        if pdd_plan is not None:
            video, audio = video * float(pdd_plan.sigmas["video"][0]), audio * float(pdd_plan.sigmas["audio"][0])
        if condition is not None:
            video = mx.concatenate([condition, video])
        return text, packed, video, audio, held, 0, vs, aus

    def _prepare_references(self, s: Settings, lf: int, lh: int, lw: int, al: int, t0: float, pdd_plan=None):
        """FastH3 Omni (Ref2VA): ordered references -> presentation, conditioning rows, the reference layout."""
        import mlx.core as mx
        from shutter.families.fasth3 import packing as PK
        from shutter.families.fasth3 import ref2va as R2
        if s.first_frame or s.last_frame:
            raise ValueError("FastH3 Omni takes references instead of a first or last frame: use one or the other")
        if not (self.dir / "vision").is_dir():
            raise RuntimeError("this FastH3 build has no vision/ folder: references need the picture reader")
        self.report(0.0, "reading the references")
        prepared = R2.prepare(s.references, s.frames, s.reference_max_pixels)
        self.timings["references"] = [
            {"kind": p.kind, **({"size": f"{p.image.size[0]}x{p.image.size[1]}"} if p.image is not None else {}),
             **({"frames": int(p.frames.shape[0]), "size": f"{p.frames.shape[2]}x{p.frames.shape[1]}"}
                if p.frames is not None else {}),
             **({"audio_s": round(p.audio.shape[1] / R2.AUDIO_RATE, 2)} if p.has_audio else {})} for p in prepared]
        self.check()
        text_side = _TextSide(self.dir, self.check, self.report)
        text, truncated, tags = R2.encode_prompt(text_side, s.prompt, prepared)
        del text_side
        if truncated:
            s.notes.append("the prompt was longer than 1024 tokens: the end was cut off")
        self.report(0.04, "encoding the references")
        enc = R2.encode_conditions(self.dir, prepared, self.cfg.patch_size, self.check, cache_dir=self.text_cache_dir)
        self.timings["reference_cache_hits"] = int(getattr(enc, "cache_hits", 0))
        del prepared
        gc.collect()
        mx.clear_cache()
        self.timings["encode_s"] = round(time.time() - t0, 1)
        self.check()
        packed = PK.reference_layout(tags, enc.geometry, lf, lh, lw, al, self.cfg.patch_size)
        held, held_audio = packed.condition_video_rows, packed.condition_audio_rows
        self.timings["reference_rows"] = {"video": int(held), "audio": int(held_audio), "text": len(tags),
                                          "total": int(packed.rows)}
        mx.random.seed(int(s.seed))
        lvl = float(np.float32(PK.KEYFRAME_NOISE))
        rest = float(np.float32(1.0) - np.float32(PK.KEYFRAME_NOISE))
        conds = []
        for lat in enc.visual:                       # one draw per condition, in packed order, before the target
            noise = mx.random.normal(lat.shape).astype(mx.float32)
            conds.append(PK.patchify(lvl * lat.astype(mx.float32) + rest * noise, self.cfg.patch_size))
        video = mx.random.normal((1, self.cfg.in_channels, lf, lh, lw))
        audio = mx.random.normal((al * PK.AUDIO_CHANNELS, self.cfg.audio_in_channels)).astype(mx.float32)
        video = PK.patchify(video.astype(mx.float32), self.cfg.patch_size)
        vs, aus = self._schedules(s, pdd_plan)
        if pdd_plan is not None:
            video, audio = video * float(pdd_plan.sigmas["video"][0]), audio * float(pdd_plan.sigmas["audio"][0])
        if conds:
            video = mx.concatenate([*conds, video])
        if enc.audio:
            audio = mx.concatenate([*[a.astype(mx.float32) for a in enc.audio], audio])
        if int(video.shape[0]) != int(packed.video_rows.shape[0]) or int(audio.shape[0]) != int(packed.audio_rows.shape[0]):
            raise RuntimeError(f"reference rows do not match the layout: video {video.shape[0]} vs "
                               f"{packed.video_rows.shape[0]}, audio {audio.shape[0]} vs {packed.audio_rows.shape[0]}")
        return text, packed, video, audio, held, held_audio, vs, aus

    def _pdd_heads(self, dit, plan, k: int):
        """The step's fused output projections of a PDD student (pdd.fuse_heads)."""
        import mlx.core as mx
        from shutter.families.fasth3.pdd import fuse_heads
        a, b = plan.block(k)
        grid = int(plan.indices[-1])
        wv, bv = fuse_heads(dit.proj_out.weight, dit.proj_out.bias, grid, a, b, plan.weights["video"])
        wa, ba = fuse_heads(dit.audio_proj_out.weight, dit.audio_proj_out.bias, grid, a, b, plan.weights["audio"])
        mx.eval(wv, bv, wa, ba)
        return (wv, bv), (wa, ba)

    # ---- the request
    def generate(self, s: Settings, rung: str, out_path: Path) -> dict[str, Any]:
        import mlx.core as mx
        from shutter.families.fasth3 import packing as PK
        from shutter.families.fasth3.model import Router, rotary_tables
        from shutter.families.fasth3.schedule import Schedule
        s = align(s)
        lf = latent_frames(s.frames)
        lh, lw = s.height // VAE_SPATIAL, s.width // VAE_SPATIAL
        al = audio_latents(s.frames)
        t0 = time.time()

        # -- encode
        self.meter.mark("encode")
        plan = None
        from shutter.families.fasth3 import pdd as PDD
        pdd_plan = PDD.plan_from_contract(self.contract)
        if s.references:
            text, packed, video, audio, held, held_audio, vs, aus = self._prepare_references(s, lf, lh, lw, al, t0,
                                                                                              pdd_plan)
        else:
            if self.contract.get("model_type") == "ref2va":
                raise ValueError("FastH3 Omni needs at least one reference picture or video")
            text, packed, video, audio, held, held_audio, vs, aus = self._prepare_plain(s, lf, lh, lw, al, t0, pdd_plan)
        table, plan = PK.timestep_plan(packed, vs.timesteps, aus.timesteps)
        plan_np = [np.asarray(p.tolist()) for p in plan]
        rope = rotary_tables(self.cfg, packed.position_ids)
        mx.eval(video, audio, *rope)
        sparse = 0.0 if s.dense or self.contract.get("attention_backend") != "VIDEO_SPARSE_ATTN_H3" else \
            float(self.contract.get("vsa_sparsity", 0.0))
        router = None
        if sparse > 0 and s.references:
            from shutter.families.fasth3.ref2va import RefRouter
            keep = self.contract.get("vsa_ref_keep_rate") if self.contract.get("vsa_ref_policy") else None
            router = RefRouter(sparse, int(self.contract.get("vsa_tile_size", 128)), keep,
                               s.vsa_impl if s.vsa_impl in ("reference", "simd", "sdpa", "nax") else "auto")
        elif sparse > 0:
            router = Router(sparse, int(self.contract.get("vsa_tile_size", 64)), s.vsa_impl)
        if router is not None:
            router.prepare(packed, lf, lh, lw, self.cfg.patch_size)
        kv = None
        if s.reuse_refs and s.references:
            from shutter.families.fasth3.refkv import RefKV
            kv = RefKV(router, packed, self.n_blocks, s.reuse_refs_storage, s.reuse_refs_every)
        self.timings["attention"] = getattr(router, "used", getattr(router, "impl", "")) if router is not None \
            else "dense"

        # -- denoise
        self.meter.mark("load")
        self.report(0.06, "loading FastH3")
        tl = time.time()
        dit, blocks, release = self.dit(rung)
        if self.lora_hook is not None:
            # Also installs token-refiner adapters when the transformer blocks are streamed.
            self.lora_hook(dit, -1)
        else:  # A cached shell can retain token-refiner adapters even in streaming mode.
            _clear_loras(dit)
        self.timings["load_s"] = round(time.time() - tl, 1)
        steps = len(vs)
        step_s = []
        try:
            text_rows = dit.refine_text(text)
            temb = dit.temb(table)
            mx.eval(text_rows, temb)
            del text
            for k in range(steps):
                self.check()
                self.meter.mark(f"denoise:{k}")
                ts = time.time()
                heads = self._pdd_heads(dit, pdd_plan, k) if pdd_plan is not None else None
                if kv is not None and kv.begin(k):
                    v_t, a_t = dit.forward_target(video[held:], audio[held_audio:], temb, plan_np[k], packed, rope, kv,
                                                  blocks, heads=heads)
                    kv.end()
                else:
                    v_out, a_out = dit.forward(video, audio, text_rows, temb, plan_np[k], packed, rope,
                                               kv if kv is not None else router, blocks, heads=heads)
                    if kv is not None:
                        kv.end()
                        self.timings["reference_kv_bytes"] = kv.nbytes
                    v_t, a_t = v_out[held:], a_out[held_audio:]
                stepped = vs.step(k, v_t, video[held:])
                video = mx.concatenate([video[:held], stepped]) if held else stepped
                astep = aus.step(k, a_t, audio[held_audio:])
                audio = mx.concatenate([audio[:held_audio], astep]) if held_audio else astep
                mx.eval(video, audio)
                step_s.append(time.time() - ts)
                if hasattr(blocks, "controller"):
                    self.timings.setdefault("step_pinned", []).append(blocks.pinned)
                self.report(0.08 + 0.8 * (k + 1) / steps, f"step {k + 1} of {steps}")
        finally:
            release()
        kv = None
        del dit, blocks
        gc.collect()
        mx.clear_cache()
        self.timings["step_s"] = [round(x, 2) for x in step_s]

        # -- decode
        self.meter.mark("decode")
        self.report(0.9, "decoding the video")
        td = time.time()
        from shutter.families.fasth3.vae_video import load_video_decoder
        x2 = self.x2_path() if s.x2 else None
        if s.x2 and x2 is None:
            raise RuntimeError("this FastH3 build has no 2x decoder (x2/ folder)")
        batch = self.decode_batch
        if not batch:   # by Mac size, not live memory, so a Mac always gives the same frames: batch 1 saves 1.1 GB
            try:        # (native) / 4.7 GB (x2) at 864x480x124 and differs from batch 4 by at most 1/255
                from shutter.core.catalog import total_memory   # follows SHUTTER_TEST_TOTAL_GB like the catalog
                ram = total_memory()
            except Exception:
                ram = 0
            batch = 1 if 0 < ram < 40 * GB else 4
        self.timings["decode_batch"] = batch
        self.timings["decoder_dtype"] = "bf16" if self.decoder_bf16 else "fp32"
        layerwise = self.layerwise_decode if self.layerwise_decode is not None else int(batch) == 1
        self.timings["decode_layerwise"] = bool(layerwise)
        dec = load_video_decoder(self.dir, upscale_decoder=x2, batch=int(batch),
                                 dtype=mx.bfloat16 if self.decoder_bf16 else None, stream_layers=bool(layerwise))
        lat = PK.unpatchify(video[held:], lf, lh, lw, self.cfg.in_channels, self.cfg.patch_size)
        if self.save_latents:
            mx.eval(lat, audio)
            np.savez(self.save_latents, video=np.array(lat.astype(mx.float32)),
                     audio=np.array(audio[held_audio:].astype(mx.float32)))
        self.check()
        # clip by clip (same frames, bit for bit): the decode never holds the whole clip's float32 pixels at once
        chunked = self.chunked_decode if self.chunked_decode is not None else True
        self.timings["decode_chunked"] = bool(chunked)
        if layerwise:
            frames = dec.frames_layerwise(lat)
        else:
            frames = dec.frames_chunked(lat) if chunked else dec.frames(lat)
        del dec
        gc.collect()
        mx.clear_cache()
        if s.crop:
            cw, ch = s.crop
            fh, fw = frames.shape[1:3]
            if cw <= fw and ch <= fh:
                top, left = (fh - ch) // 2, (fw - cw) // 2
                frames = np.ascontiguousarray(frames[:, top:top + ch, left:left + cw])
            else:
                s.notes.append(f"crop {cw}x{ch} is larger than the {fw}x{fh} frames: not cropped")
        if s.face_fix:
            from shutter.families.fasth3 import facerefine as FR
            before = frames
            fr_rung = rung if rung in ("resident", "split") else "stream_tight"
            ff = FR.run(self, s.prompt, frames, audio, fr_rung, s.seed, steps=int(s.face_fix), want=s.face_canvas)
            frames = ff.frames
            s.notes.append(ff.note)
            self.timings["face_fix"] = dict(ff.info, applied=ff.applied, rung=fr_rung)
            gc.collect()
            mx.clear_cache()
        self.report(0.99, "decoding the sound")
        avae = load_audio_vae(self.dir / "audio_vae")
        acfg = avae.config
        au = PK.unpack_audio(audio[held_audio:], al)
        amean = mx.array(np.array(acfg.latents_mean, np.float32)).reshape(1, -1, 1)
        astd = mx.array(np.array(acfg.latents_std, np.float32)).reshape(1, -1, 1)
        wave_lr = self._unclipped(avae, (au * astd + amean).astype(mx.float32))
        rate = acfg.sampling_rate
        del avae
        gc.collect()
        mx.clear_cache()
        self.timings["decode_s"] = round(time.time() - td, 1)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wav = out_path.with_suffix(".wav")
        write_wav(wav, wave_lr, rate)
        write_mp4(out_path, frames, wav)
        if s.face_fix and self.face_fix_before:
            write_mp4(Path(self.face_fix_before), before, wav)
        self.meter.close()
        return {"output": str(out_path), "audio": str(wav), "frames": int(frames.shape[0]),
                "width": int(frames.shape[2]), "height": int(frames.shape[1]), "rows": int(packed.rows),
                "forwards": steps, "sparsity": sparse, "seconds_total": round(time.time() - t0, 1),
                **self.timings}

    text_cache_dir: Optional[Path] = None      # set to cache prompt encodings (adapter: <home>/cache/fasth3-text)

    def _encode_cached(self, prompt: str, kimgs: list):
        """The prompt encoder's output, from the cache when the same prompt (and keyframes) was read before: the
        32B encoder takes ~3-10 s and ~0.4 GB per read and gives the same states every time."""
        import hashlib
        import mlx.core as mx
        key = None
        if self.text_cache_dir is not None:
            h = hashlib.sha256(prompt.encode())
            h.update(str(self.dir.resolve()).encode())
            for im in kimgs:
                h.update(np.ascontiguousarray(np.asarray(im)).tobytes())
            key = Path(self.text_cache_dir) / f"{h.hexdigest()[:32]}.npz"
            if key.exists():
                try:
                    z = np.load(key)
                    states = mx.array(z["states"]).astype(getattr(mx, str(z["dtype"])))
                    self.timings["text_cache"] = "hit"
                    return states, bool(z["truncated"]), [int(t) for t in z["tags"]]
                except Exception:
                    pass
        text_side = _TextSide(self.dir, self.check, self.report)
        text, truncated, tags = text_side.encode(prompt, kimgs or None)
        del text_side
        if key is not None:
            try:
                key.parent.mkdir(parents=True, exist_ok=True)
                tmp = key.with_suffix(".tmp.npz")
                mx.eval(text)
                np.savez(tmp, states=np.array(text.astype(mx.float32)), dtype=str(text.dtype).split(".")[-1],
                         truncated=truncated,
                         tags=np.asarray(tags if tags is not None else [], dtype=np.int32))
                os.replace(tmp, key)
                self.timings["text_cache"] = "miss"
            except Exception:
                pass
        return text, truncated, tags

    def _unclipped(self, avae, latents):
        """The audio decoder's waveform without its hard clip at +-1, scaled down whole when it overshoots
        (TensorFold h3_generate `unclipped_audio`)."""
        import mlx.core as mx
        import shutter.families.fasth3.audio_vae as module

        class _Pass:
            def __getattr__(self, name):
                return getattr(mx, name)

            @staticmethod
            def clip(x, *_):
                return x

        orig = module.mx
        module.mx = _Pass()
        try:
            w = np.array(avae.decode(latents))[:, 0, :].astype(np.float32)
        finally:
            module.mx = orig
        peak = float(np.abs(w).max())
        gain = min(1.0, AUDIO_PEAK / peak) if peak > 0 else 1.0
        return w * np.float32(gain)
