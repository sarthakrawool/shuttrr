"""LTX-2.5 on MLX: joint video + audio from a text prompt (or a first frame).

Family metadata and build checks for the LTX-2.5 port. The generation code lives in
:mod:`shutter.families.ltx25.pipeline`; the upstream MLX port is vendored under
:mod:`shutter.families.ltx25.vendor` (MIT, see NOTICE.md).

The weights are the `mlx-community/ltx-2.5-mlx-q8` tree (int8 Gemma-4 text encoder,
q8 connector, VAEs, upscalers) with `mlx-community/ltx-2.5-mlx-ditq8`'s
`transformer-distilled.safetensors` in the same folder.
"""

from __future__ import annotations

from pathlib import Path

#: config/version of the checkpoint this port was written against
MODEL_VERSION = "2.5.0"
#: the two-stage distilled schedule: 8 steps at half res, 3 refine steps at full res
STAGE1_STEPS = 8
STAGE2_STEPS = 3
#: native frame rate of the checkpoint (audio is generated per video frame)
FPS = 24.0
#: two-stage output must be a multiple of 64 (stage 1 runs at half resolution on a /32 grid)
SIZE_MULTIPLE = 64
#: the VAE decodes (frames - 1) // 8 + 1 latent frames: anything else wastes frames
FRAME_MULTIPLE = 8

#: files every complete build must have (checked by the adapter and the model catalogue)
REQUIRED_FILES = (
    "config.json",
    "embedded_config.json",
    "transformer-distilled.safetensors",
    "connector.safetensors",
    "vae_decoder.safetensors",
    "vae_encoder.safetensors",
    "audio_vae.safetensors",
    "vocoder.safetensors",
    "spatial_upscaler_x2_v1_1.safetensors",
)
REQUIRED_DIRS = ("gemma4-12b-ltx-v1",)

TEXT_ENCODER_DIR = "gemma4-12b-ltx-v1"


def missing_parts(model_dir: str | Path) -> list[str]:
    """Plain descriptions of what a folder is missing to be an LTX-2.5 build."""
    d = Path(model_dir)
    out: list[str] = []
    for name in REQUIRED_FILES:
        if not (d / name).is_file():
            out.append(f"no {name}")
    for name in REQUIRED_DIRS:
        if not (d / name).is_dir():
            out.append(f"no {name}/ folder")
    tok = d / TEXT_ENCODER_DIR / "tokenizer.json"
    if (d / TEXT_ENCODER_DIR).is_dir() and not tok.is_file():
        out.append(f"no {TEXT_ENCODER_DIR}/tokenizer.json")
    shards = list((d / TEXT_ENCODER_DIR).glob("*.safetensors"))
    if (d / TEXT_ENCODER_DIR).is_dir() and not shards:
        out.append(f"no text encoder shards in {TEXT_ENCODER_DIR}/")
    return out


def is_checkpoint(model_dir: str | Path) -> bool:
    """True when the folder looks like a complete LTX-2.5 build (no weight values are read)."""
    return not missing_parts(model_dir)
