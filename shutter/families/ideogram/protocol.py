"""Pure helpers shared by the Ideogram adapter, its subprocess bridge and the worker.

Nothing here imports torch or Shuttrr's engine, so the parent process (and the
no-model tests) can use it without the model venv.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional, Sequence

GB = 1024**3

#: The released sampler preset (`V4_6_TURBO_12`): 12 CFG-free steps.
DEFAULT_STEPS = 12
DEFAULT_MU = 1.25
DEFAULT_STD = 2.25
DEFAULT_ALPHA = 0.25

#: Output sizes are multiples of patch_size * ae_scale_factor (2 * 8).
SIZE_MULTIPLE = 16
MIN_SIDE = 256
MAX_SIDE = 8192
MAX_PIXELS = 4096 * 4096
MAX_ASPECT = 6.0

#: Reference pictures snap to ae_scale_factor * reference_patch_size (8 * 4).
REFERENCE_MULTIPLE = 32
MAX_REFERENCE_PIXELS = 4096 * 4096

#: The pipeline's default reference grid is 32 px and it accepts at most 20,480
#: reference tokens. Eight ordinary pictures stay under that; the pipeline still
#: validates each request, including large references.
MAX_REFERENCES = 8
MAX_COUNT = 8

#: Query block for the VAE decoder's quadratic attention (see the vendored
#: autoencoder). 1024 keeps the score workspace around 200 MB at 1536x2048;
#: 0 restores the original unchunked path.
DEFAULT_ATTENTION_CHUNK = 1024

#: Sizes offered by the client/UI. 1536x2048 is the 3:4 poster size this port
#: was asked for; all are multiples of 16 and inside the model's limits.
SIZE_PRESETS: tuple[tuple[int, int, str], ...] = (
    (1536, 2048, "1536x2048 (portrait, 3:4)"),
    (2048, 1536, "2048x1536 (landscape, 4:3)"),
    (1024, 1024, "1024x1024 (square, faster)"),
    (1024, 1536, "1024x1536 (portrait, 2:3)"),
    (1536, 1024, "1536x1024 (landscape, 3:2)"),
    (864, 1536, "864x1536 (tall, 9:16)"),
    (1536, 864, "1536x864 (wide, 16:9)"),
    (2048, 2048, "2048x2048 (square, 4 MP, needs lots of memory)"),
)

#: Sizes on disk from the published dev checkpoint, used when the folder is not
#: present (for example on a worker Mac before the weights are mounted).
DEFAULT_PARTS = {
    "transformer": 18_563_379_880,
    "text_encoder": 16_289_676_216,
    "vae": 168_121_390,
    "tokenizer": 11_428_636,
    "magic_prompt_lora": 2_700_000_000,
}
DEFAULT_WEIGHTS_BYTES = sum(DEFAULT_PARTS[k] for k in ("transformer", "text_encoder", "vae"))


def align_size(width: int, height: int) -> tuple[int, int]:
    """Round both sides to the model's 16 px grid and at least MIN_SIDE."""
    def one(v: int) -> int:
        v = int(round(int(v) / SIZE_MULTIPLE) * SIZE_MULTIPLE)
        return max(MIN_SIDE, v)

    return one(width), one(height)


def size_problem(width: int, height: int) -> Optional[str]:
    """Why the model would reject this output size, or None when it fits."""
    if width % SIZE_MULTIPLE or height % SIZE_MULTIPLE:
        return f"width and height must be multiples of {SIZE_MULTIPLE} (got {width}x{height})"
    if min(width, height) < MIN_SIDE:
        return f"the short side must be at least {MIN_SIDE} px (got {width}x{height})"
    if max(width, height) > MAX_SIDE:
        return f"the long side must be at most {MAX_SIDE} px (got {width}x{height})"
    if width * height > MAX_PIXELS:
        return f"the image must be at most {MAX_PIXELS // 1_000_000} MP (got {width}x{height})"
    if max(width, height) > MAX_ASPECT * min(width, height):
        return f"the aspect ratio must be at most {MAX_ASPECT:g}:1 (got {width}x{height})"
    return None


def check_size(width: int, height: int) -> tuple[int, int]:
    problem = size_problem(width, height)
    if problem:
        raise ValueError(f"Ideogram 4.6 cannot make that size: {problem}")
    return width, height


def snap_reference_size(width: int, height: int) -> tuple[int, int]:
    """The size the pipeline uses to encode a reference, matching `_snap_reference_size`.

    Both sides become multiples of 32 and, for pictures above 4096², the whole
    picture is scaled down first. This is also the generation size for an edit
    that gives no width/height, before the pipeline's own size checks.
    """
    width, height = int(width), int(height)
    scale = min(1.0, (MAX_REFERENCE_PIXELS / float(width * height)) ** 0.5) if width and height else 1.0
    def one(v: int) -> int:
        return max(REFERENCE_MULTIPLE, int(v * scale) // REFERENCE_MULTIPLE * REFERENCE_MULTIPLE)
    return one(width), one(height)


def estimate_peak_bytes(weights_bytes: int, width: int, height: int) -> int:
    """Whole-child peak, in bytes, for a request at this size.

    The child holds the three towers at once while loading (~35 GB of weights),
    then the transformer during sampling and the VAE during the decode. The
    decode's activation cost grows with output pixels; the 2,600 B/px term is a
    conservative figure that covers the decoder's widest activations plus the
    chunked mid-block attention at the default 1024-token query block. It is
    deliberately above the measured 1024x1024 run so the guard keeps a Mac with
    another model resident from admitting the job.
    """
    pixels = int(width) * int(height)
    return int(weights_bytes) + int(2.15 * GB) + int(pixels * 2600)


def estimate_seconds(width: int, height: int, steps: int = DEFAULT_STEPS, count: int = 1) -> float:
    """A wall-clock estimate including the one-time model load.

    Calibrated from the verified runs in the setup notes: 125.5 s for a
    1024x1024, 12-step text-to-image (including load) and 72.8 s for a
    608x1024 edit. Good to roughly +/-30%; the engine still learns the real
    per-step rate while a job runs.
    """
    load_s = 55.0
    megapixels = (int(width) * int(height)) / 1_000_000.0
    per_image = 70.0 * megapixels * (max(1, int(steps)) / DEFAULT_STEPS)
    return load_s + max(1, int(count)) * per_image


def output_paths(output: Path, seeds: Sequence[int]) -> list[Path]:
    """The first image is `output`; extra images sit beside it as name.s<seed>.png."""
    output = Path(output)
    suffix = output.suffix or ".png"
    return [output if i == 0 else output.with_name(f"{output.stem}.s{seeds[i]}{suffix}")
            for i in range(len(seeds))]


def seeds_for(seed: int, count: int) -> list[int]:
    return [int(seed) + i for i in range(max(1, int(count)))]


_REF_RE = re.compile(r"^image(?:_(\d+))?$")


def reference_inputs(inputs: dict[str, str] | None, params: dict | None = None) -> list[str]:
    """Reference picture paths in order: inputs.image, inputs.image_2, ... then params.images.

    The order is what the pipeline means by "the first reference image" for the
    default output size and snapback, so image_2 follows image, not lexicographic
    order.
    """
    inputs = inputs or {}
    paths: list[str] = []

    numbered = []
    for key, value in inputs.items():
        m = _REF_RE.match(str(key))
        if m and value:
            numbered.append((1 if m.group(1) is None else int(m.group(1)), str(value)))
    for _, value in sorted(numbered, key=lambda row: row[0]):
        paths.append(value)

    for value in (params or {}).get("images") or []:
        paths.append(str(value))

    seen: set[str] = set()
    unique = []
    for path in paths:
        path = str(Path(path).expanduser())
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def validate_references(paths: Iterable[str]) -> list[str]:
    paths = [str(Path(p).expanduser()) for p in paths]
    if len(paths) > MAX_REFERENCES:
        raise ValueError(f"Ideogram 4.6 takes at most {MAX_REFERENCES} reference pictures "
                         f"(got {len(paths)})")
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f"reference picture not found: {path}")
    return paths


def _stage_range(stage: str) -> tuple[float, float]:
    return {
        "loading": (0.01, 0.30),
        "encoding": (0.30, 0.34),
        "sampling": (0.34, 0.92),
        "decoding": (0.92, 0.985),
        "saving": (0.985, 0.995),
    }.get(stage, (0.0, 1.0))


def progress_fraction(stage: str, done: int, total: int) -> float:
    """Map a worker stage to 0..1 for Shuttrr's progress bar."""
    lo, hi = _stage_range(stage)
    if total <= 0:
        return hi
    ratio = max(0.0, min(1.0, max(0, int(done)) / int(total)))
    return max(0.0, min(1.0, lo + (hi - lo) * ratio))
