"""LTX-2.5 (Lightricks): text, or a first frame, to video with sound, on MLX.

The weights are the 8-bit MLX conversion (`mlx-community/ltx-2.5-mlx-q8` plus the q8 distilled
DiT): the 48-block audio+video transformer is int8 (group 64) with the block stack read from the
SSD one block at a time on the low-memory steps, and the Gemma-4 text encoder is int8 too.

Generation is the distilled two-stage path (`vendor/ltx_pipelines_mlx/distilled.py`): 8 ancestral
Euler steps at half resolution, a spatial 2x upscale, then 3 distilled steps at full resolution.
No guidance passes (the model is distilled), so `negative_prompt` is not used.

Audio comes out of the same run: the joint transformer denoises an audio latent beside the video
latent, the audio VAE decodes it, the BigVGAN vocoder plus a bandwidth-extension pass bring it to
48 kHz stereo, and the mp4 is muxed with it. The uncompressed .wav is written beside the mp4.

Sizes must be multiples of 64 (stage 1 runs at half resolution and the VAE encodes in 32 px
blocks); frames must be 8n+1. `align()` floors both to the nearest conforming value and says so.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from shutter.families.ltx25 import (
    FPS,
    FRAME_MULTIPLE,
    SIZE_MULTIPLE,
    STAGE1_STEPS,
    STAGE2_STEPS,
)
from shutter.types import GB

#: the two-stage grid: stage 1 is generated at half resolution, so the full size must be a
#: multiple of 2 * 32 px (see vendor ltx_core_mlx/components/patchifiers.snap_output_dimensions)
MIN_SIDE = 128
MAX_SIDE = 1280
MIN_FRAMES = FRAME_MULTIPLE + 1
MAX_FRAMES = 241                      # 10 s at 24 fps (8 * 30 + 1)

# ---- component sizes, bytes (the released 8-bit tree; see NOTICE.md) -----------------------------
DIT_BLOCKS = 48
DIT_BLOCK = 411_234_688               # one transformer block, int8
DIT_SHELL = 854_954_496               # adaln / embedders / cross-attn shells outside the blocks
DIT_TOTAL = DIT_SHELL + DIT_BLOCKS * DIT_BLOCK        # 20,594,219,520
TEXT_ENCODER = 13_596_170_286         # Gemma-4 12B, int8: three shards (5.32 + 5.32 + 2.96 GB)
CONNECTOR = 6_344_495_770             # dual video/audio embedding connectors, run with Gemma
VAE_DECODER = 814_349_515
VAE_ENCODER = 637_885_335             # loaded with the upscaler on the steps that keep the transformer
AUDIO_VAE = 106_509_020
VOCODER = 258_314_115                 # upcast to float32 at load: count it twice
UPSAMPLER = 995_745_061               # spatial 2x upscaler (between the two stages)
DECODERS = VAE_DECODER + AUDIO_VAE + 2 * VOCODER

DEFAULT_PARTS = {
    "dit": DIT_TOTAL, "dit_block": DIT_BLOCK, "dit_blocks": DIT_BLOCKS, "dit_shell": DIT_SHELL,
    "text_encoder": TEXT_ENCODER + CONNECTOR, "decoders": DECODERS, "upsampler": UPSAMPLER,
}

#: how each memory step loads the model. There is one denoiser (no high/low-noise pair), so `split`
#: does what `resident` does; `stream_*` read the block stack from the SSD one block at a time
#: (vendor loader/block_streaming.BlockStreamer binds a single block: the vendored streamer has no
#: wider window), the difference between them being the MLX buffer cache kept alongside it.
RUNGS: dict[str, dict[str, Any]] = {
    "resident": {"streaming": False, "keep_dit": True, "cache_gb": 2.0},
    "split": {"streaming": False, "keep_dit": True, "cache_gb": 2.0},
    "staged": {"streaming": False, "keep_dit": False, "cache_gb": 2.0},
    "stream_wide": {"streaming": True, "keep_dit": False, "cache_gb": 1.5},
    "stream_tight": {"streaming": True, "keep_dit": False, "cache_gb": 0.0},
    "adaptive": {"streaming": True, "keep_dit": False, "cache_gb": 0.0},
}

AUDIO_LATENTS_PER_SECOND = 25.0       # vendor ltx_core_mlx/utils/positions.py


@dataclass
class Settings:
    prompt: str
    width: int = 704
    height: int = 448                 # 480 would floor to 448 on the two-stage grid anyway
    frames: int = 97                  # 4.0 s at 24 fps
    fps: float = FPS
    seed: int = 0
    stage1_steps: int = STAGE1_STEPS
    stage2_steps: int = STAGE2_STEPS
    negative_prompt: str = ""
    image: Optional[str] = None       # first frame (I2V)
    vae_decoder: str = "conv"         # "conv" (default) or "diffusion" (the quality tier: 1-step whole-clip decode)
    notes: list = field(default_factory=list)


def latent_frames(frames: int) -> int:
    """Latent frames the VAE decodes: F = ceil(frames / 8), then 8 * (F - 1) + 1 pixel frames."""
    return -(-int(frames) // FRAME_MULTIPLE)


def sequence_rows(width: int, height: int, frames: int, fps: float = FPS) -> int:
    """Rows the joint transformer attends over: video tokens plus audio tokens."""
    f = latent_frames(frames)
    h, w = int(height) // 32, int(width) // 32
    audio = round(int(frames) / (fps or FPS) * AUDIO_LATENTS_PER_SECOND)
    return f * h * w + audio


def stage_needs(width: int, height: int, frames: int, image: bool = False, fps: float = FPS,
                vae_decoder: str = "conv") -> "StageNeeds":
    """Working memory per stage (bytes), beside the weights the step keeps resident.

    The transformer's activation is about one `rows x hidden` tensor per live buffer; a streamed block's own weights
    are counted in the parts. The decode walks the clip in latent-frame chunks, so its pixels are counted once rather
    than per frame; the optional DiffVAE decodes the whole clip in one 1-step pass, so it is counted at 1.5x. Numbers
    are estimates until a measured run exists (docs/MODES.md).
    """
    from shutter.core.parts import StageNeeds

    rows = sequence_rows(width, height, frames, fps)
    denoise = int(0.6 * GB + rows * 262_144)                 # ~1.6 GB at 704x448x97 (4105 rows)
    encode = int(0.45 * GB)                                  # one Gemma forward over <=1024 tokens
    image_enc = int(0.7 * GB + (height * width * 3) / 2) if image else 0
    # The decode is the biggest working set after the text encoder: the VAE decoder keeps a full-pixel-resolution
    # activation for every latent frame it decodes in one pass (fp32), so it scales with pixel-frames, not with
    # the chunk. Measured on this M5 Max with the engine Meter (stream_tight, decoder weights included):
    #   704x448x9 6.4 GiB, 704x448x25 7.6, 352x224x97 8.3, 704x448x97 22.3, 704x448x193 43.5
    # A line in (pixels x frames) with a floor fits all five and never under-predicts by more than ~2.3 GiB:
    # the fixed part is the decoder's 16-frame tile floor, the slope is the real per-frame activation
    # (~703 B per pixel-frame). The old formula (0.8 GB + frames*h*w*9) under-counted this by ~20x.
    decode = int(1.0 * GB + 700 * height * width * frames)
    if str(vae_decoder).lower() in ("diffusion", "diffvae"):
        decode = int(decode * 1.5)
    carried = int(0.2 * GB)                                  # latents + prompt embeddings across stages
    return StageNeeds(encode=encode, image=image_enc, denoise=denoise, decode=decode, carried=carried)


def align(s: Settings) -> Settings:
    """Floor size to the 64 px two-stage grid and frames to 8n+1, saying so."""
    for k in ("width", "height"):
        v = int(getattr(s, k))
        a = min(MAX_SIDE, max(MIN_SIDE, v - v % SIZE_MULTIPLE))
        if a != v:
            s.notes.append(f"{k} {v} floored to {a}: sizes are multiples of {SIZE_MULTIPLE} "
                           "(stage 1 runs at half resolution)")
        setattr(s, k, a)
    f = int(s.frames)
    a = min(MAX_FRAMES, max(MIN_FRAMES, (f - 1) // FRAME_MULTIPLE * FRAME_MULTIPLE + 1))
    if a != f:
        if f > MAX_FRAMES:
            s.notes.append(f"frames {f} capped at {a} ({a / (s.fps or FPS):.1f} s)")
        elif f < MIN_FRAMES:
            s.notes.append(f"frames {f} raised to {a}: the shortest clip is {MIN_FRAMES}")
        else:
            s.notes.append(f"frames {f} floored to {a}: frames are {FRAME_MULTIPLE}n+1")
    s.frames = a
    return s


@contextlib.contextmanager
def _step_counter(on_step: Callable[[int], None]):
    """Count denoise steps by standing in for the sampler's tqdm.

    `denoise_loop` (vendor utils/samplers.py) binds `tqdm` at import and wraps its (sigma, sigma_next)
    pairs in it; both distilled stages call it with the default `show_progress=True`, so replacing
    the module-level name is the one clean place to see every step of both stages.
    """
    from shutter.families.ltx25.vendor.ltx_pipelines_mlx.utils import samplers

    original = samplers.tqdm
    state = {"n": 0}

    class _Counted:
        def __init__(self, iterable, **_ignored):
            self._items = list(iterable)

        def __len__(self) -> int:
            return len(self._items)

        def __iter__(self):
            for item in self._items:
                state["n"] += 1
                on_step(state["n"])
                yield item

    samplers.tqdm = _Counted
    try:
        yield state
    finally:
        samplers.tqdm = original


#: what a resident request holds in memory (the transformer, the VAE encoder and the upscaler; the decoders load
#: only for the decode). The pool admits this much before the load and reports it in GET /v1/memory.
STEADY_BYTES = DIT_TOTAL + VAE_ENCODER + UPSAMPLER

#: fallback cache for a run without a ModelPool (tests, scripts): one entry per folder + streaming flag. Under the
#: engine the pipeline is kept in `ctx.models` instead, so it can be evicted like any other component.
_KEPT: dict[tuple[str, bool], Any] = {}


def _drop_kept() -> bool:
    """Drop the fallback cache; True when something was dropped."""
    had = bool(_KEPT)
    _KEPT.clear()
    return had


def _cleanup() -> None:
    try:
        from shutter.families.ltx25.vendor.ltx_core_mlx.utils.memory import aggressive_cleanup
        aggressive_cleanup()
    except Exception:
        pass


@contextlib.contextmanager
def _decoder_choice(choice: str):
    """Pick the video VAE decoder for this run.

    The vendored `VideoDecoder` reads `LTX2_VAE_DECODER` when it loads (`conv` = the stock streaming decoder,
    `diffusion` = the 1-step DiffVAE quality tier, ~0.8 GB of weights and a heavier whole-clip pass). The engine runs
    one ML job at a time, so setting it for the length of this run and restoring it is safe.
    """
    import os

    key = "LTX2_VAE_DECODER"
    had = key in os.environ
    before = os.environ.get(key)
    os.environ[key] = "diffusion" if str(choice).lower() in ("diffusion", "diffvae") else "conv"
    try:
        yield
    finally:
        if had:
            os.environ[key] = before or "conv"
        else:
            os.environ.pop(key, None)


class Ltx25Pipeline:
    """One request through the vendored distilled two-stage pipeline.

    `pool` (a shutter.core.pool.ModelPool or None) holds the vendored pipeline with the transformer loaded on the
    steps that keep it (resident / split), under `pool_key`; the engine may evict it when memory is needed. Without
    a pool the same thing is kept in a module-level dict for the length of the process (tests).
    """

    def __init__(self, model_dir, model_id: str = "", report: Optional[Callable] = None,
                 check_cancelled: Optional[Callable] = None, meter=None, pool=None,
                 pool_key: Optional[str] = None, keep_warm: bool = True):
        self.model_dir = Path(model_dir)
        self.model_id = model_id
        self.report = report or (lambda p, t: None)
        self.check_cancelled = check_cancelled or (lambda: None)
        self.meter = meter
        self.pool = pool
        self.pool_key = pool_key or f"ltx25/{model_id}/dit"
        self.keep_warm = bool(keep_warm)
        self.pipe: Any = None            # the vendored pipeline this request used (kept on resident / split)

    def part_sizes(self) -> dict[str, int]:
        return dict(DEFAULT_PARTS)

    # ---- the vendored pipeline, built once and kept where the step says so
    def _build(self, streaming: bool):
        from shutter.families.ltx25.vendor.ltx_pipelines_mlx.distilled import DistilledPipeline
        pipe = DistilledPipeline(str(self.model_dir), low_memory=True, low_ram_streaming=streaming)
        pipe.verbose = False              # phase markers go to stderr; the engine has its own progress
        pipe.video_decoder_block.verbose = False
        return pipe

    def _load_resident(self):
        """Build the pipeline and load the transformer (+ VAE encoder, upscaler) — what resident / split keep."""
        self.report(0.02, "loading LTX-2.5")
        pipe = self._build(False)
        pipe.load()
        return pipe

    def _drop_warm(self) -> None:
        """Drop the kept transformer before a run that must not leave it in memory."""
        dropped = _drop_kept()
        if self.pool is not None:
            try:
                if self.pool_key in self.pool:
                    self.pool.release(self.pool_key)
                    dropped = True
            except Exception:
                pass
        if dropped:
            _cleanup()

    def _open(self, rung: str):
        import mlx.core as mx

        flags = RUNGS[rung]
        if flags["keep_dit"] and self.keep_warm:
            if self.pool is not None:
                pipe = self.pool.get(self.pool_key, self._load_resident, int(STEADY_BYTES), residency="resident")
            else:
                key = (str(self.model_dir.resolve()), False)
                pipe = _KEPT.get(key)
                if pipe is None:
                    pipe = self._load_resident()
                    _KEPT.clear()          # one kept pipeline at a time
                    _KEPT[key] = pipe
        else:
            self._drop_warm()              # the transformer's ~19 GB must not sit under this run
            pipe = self._build(bool(flags["streaming"]))
        # the vendored streaming path zeroes the MLX buffer cache in __init__; stream_wide keeps a small one
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(float(flags.get("cache_gb", 0.0)) * GB))
        self.pipe = pipe
        return pipe, flags

    def preload(self, rung: str) -> str:
        """Load what this step keeps between requests: the whole transformer on resident / split. The streamed steps
        keep nothing (their blocks are read from the SSD during a request), so they warm as "streamed"."""
        _pipe, flags = self._open(rung)
        return "resident" if flags["keep_dit"] and self.keep_warm else "streamed"

    # ---- run
    def generate(self, s: Settings, rung: str, out_path: Path) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.families.ltx25.vendor.ltx_core_mlx.utils.memory import aggressive_cleanup
        from shutter.families.ltx25.vendor.ltx_pipelines_mlx.utils._orchestration import save_waveform

        out_path = Path(out_path)
        audio_path = out_path.with_suffix(".wav")
        pipe, flags = self._open(rung)
        # a kept pipeline comes back with its transformer loaded but the upscaler freed and `_loaded` true: let
        # `load()` bring the upscaler (and the VAE encoder, if it was freed) back while keeping the transformer
        if flags["keep_dit"] and pipe._loaded and pipe.upsampler is None:
            pipe._loaded = False
            pipe.upsampler = None
        total_steps = int(s.stage1_steps) + int(s.stage2_steps)
        t_start = time.perf_counter()

        def on_step(n: int) -> None:
            self._check()
            frac = min(1.0, n / max(1, total_steps))
            self.report(0.10 + 0.78 * frac, f"denoising {n}/{total_steps}")

        if self.meter is not None:
            self.meter.mark("denoise")
        with _step_counter(on_step):
            video_latent, audio_latent = pipe.generate_two_stage(
                prompt=s.prompt,
                height=s.height,
                width=s.width,
                num_frames=s.frames,
                frame_rate=s.fps,
                seed=s.seed,
                stage1_steps=s.stage1_steps,
                stage2_steps=s.stage2_steps,
                image=s.image,
            )
        denoise_s = time.perf_counter() - t_start
        self._check()

        # decoders need a couple of GB beside the transformer: on staged / streamed steps the 19 GB transformer goes
        # first (on resident / split it stays for the next request)
        if not flags["keep_dit"]:
            pipe.dit = None
            self.pipe = None
            aggressive_cleanup()

        # audio first, then video: the vocoder is small and the mp4 needs the .wav to mux
        self.report(0.90, "decoding audio")
        if self.meter is not None:
            self.meter.mark("decode_audio")
        waveform = pipe.audio_decoder_block(audio_latent)
        save_waveform(waveform, str(audio_path), sample_rate=48000)
        pipe.audio_decoder_block.free()
        mx.eval(video_latent)

        self._check()
        self.report(0.93, "decoding video")
        if self.meter is not None:
            self.meter.mark("decode_video")
        with _decoder_choice(s.vae_decoder):
            pipe.video_decoder_block.decode_and_stream(
                video_latent, str(out_path), frame_rate=s.fps, audio_path=str(audio_path)
            )
        pipe.video_decoder_block.free()
        if self.meter is not None:
            self.meter.close()

        self.report(0.99, "done")
        return {"output": str(out_path), "audio": str(audio_path),
                "width": int(s.width), "height": int(s.height),
                "frames": int(8 * (latent_frames(s.frames) - 1) + 1), "fps": s.fps,
                "forwards": total_steps, "denoise_s": round(denoise_s, 2),
                "rows": sequence_rows(s.width, s.height, s.frames, s.fps),
                "notes": list(s.notes)}

    def _check(self) -> None:
        self.check_cancelled()
