# Ideogram 4.6 dev (text to image and reference edits)

Model: `ideogram-ai/Ideogram-4.6-dev` — a 9.3B bf16 diffusion transformer with a Qwen3-VL text tower and a
convolutional VAE. 12 CFG-free steps (the `V4_6_TURBO_12` preset). It does text-to-image and reference/identity
edits (1–8 pictures).

**Code-only port.** This checkout vendors Ideogram's Apache-2.0 inference code but **no weights**. The checkpoint is
gated and is not in Shuttrr's catalog, so there is nothing to download from here. Configure a local
diffusers-layout folder in `~/.shutter/config.json`; the ~35 GB of bf16 weights stay outside the repository.
For the native MLX 8-bit port and its measured run, see [`IDEOGRAM4MLX.md`](IDEOGRAM4MLX.md).

## Licence caveat (read before publishing anything)

The **code** in `ideogram-ai/Ideogram-4.6-dev-code` is Apache-2.0 (the licence text is
`shutter/families/ideogram/vendor/IDEOGRAM4-LICENSE.md`). The **dev weights** are under a separate Ideogram
Non-Commercial agreement, not Apache-2.0:

- no use in advertising or promotion of revenue-generating products;
- no use that exploits the rights of publicity of real people;
- publishing a quantisation, a fine-tune, or weights derived from these dev weights needs a rights/legal check
  first.

This note is a record of the terms, not a decision that any publication is allowed. Do not put a quantisation in
the catalog or publish one elsewhere until that check is done. Outputs made locally for evaluation are fine.

## Setup

The reference runs used Python 3.12.16 and torch 2.15.0 with MPS on a 64 GB Mac. A venv with those (or newer) is
required because Shuttrr's own `~/.shutter/venv` has no torch:

```bash
python3.12 -m venv ~/Models/ideogram4-venv
~/Models/ideogram4-venv/bin/pip install torch transformers accelerate safetensors einops peft \
  opencv-python-headless bitsandbytes huggingface_hub pillow numpy requests
```

The weights are a private, gated download. Download them once, with your own authorised token, to a folder outside
this repository:

```bash
export HF_TOKEN="hf_..."   # your authorised token; never commit or print it
hf download ideogram-ai/Ideogram-4.6-dev --local-dir ~/Models/ideogram-4.6-dev
```

The folder must contain `transformer/*.safetensors` (the index plus two shards), `text_encoder/model.safetensors`,
`vae/`, and `tokenizer/`. `magic_prompt_lora/` is part of the checkpoint but this port does not use it.

Register the model. The engine does not need torch; the adapter starts the model venv as a child process:

```json
{
  "models": {
    "ideogram-4.6-dev": {
      "adapter": "ideogram",
      "dir": "~/Models/ideogram-4.6-dev",
      "options": {"python": "~/Models/ideogram4-venv/bin/python"}
    }
  }
}
```

`python` may also come from `SHUTTER_IDEOGRAM_PYTHON`. An explicitly configured path that is missing or not
executable is an error; Shuttrr will not silently run another venv with a different torch.

The child always gets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, so a mistyped model folder fails instead of
starting a 35 GB download. No API keys are needed: the supported path is the reference CLI's `--no-magic-prompt`
behaviour, with magic prompt off.

## Request

Text to image:

```bash
shutter submit --model ideogram-4.6-dev \
  --prompt "a red fox in fresh snow, photograph" \
  --width 1536 --height 2048 --no-magic-prompt --wait
```

Reference/identity edit (repeat `--reference` for 1–8 pictures; the first one sets the default output size):

```bash
shutter submit --model ideogram-4.6-dev \
  --prompt "the same person in a navy coat, studio light" \
  --reference ~/Pictures/person.jpg --no-magic-prompt --wait
```

`--reference` is shorthand for `inputs.image`, `inputs.image_2`, ... in the order given. The same request over HTTP
uses `"inputs": {"image": "...", "image_2": "..."}` or `"params": {"images": [...]}`. Up to eight references are
accepted.

Other request fields and params:

| Field | Meaning |
| --- | --- |
| `width` / `height` | Output size, both or neither, multiples of 16. Default 1536x2048 (3:4 poster). |
| `seed` | First seed; `count` pictures use seed, seed + 1, ... |
| `params.count` | 1–8 pictures, sampled and decoded one by one from one model load. Extras are named `<name>.s<seed>.png`. |
| `params.images` | Extra reference paths, after `inputs.image`. |
| `params.magic_prompt` | Must be `false` (the default). `true` is not wired here and raises; there is no API-key path. |
| `params.snapback` | Default `true`: on an edit, restore pixels the model did not change. |
| `params.steps` | Default 12. The sampler's `mu`/`std`/`alpha` defaults are 1.25/2.25/0.25. |
| `params.attention_chunk` | VAE attention queries per block, default 1024; `0` restores the original unchunked path. |
| `params.ignore_memory` | Skip the vm_stat preflight (not recommended; for a known-good diagnostic run). |

Sizes offered by request-options (all multiples of 16 and inside the model's limits):

| Size | Use |
| --- | --- |
| 1536x2048 | 3:4 poster (default) |
| 2048x1536 | 4:3 landscape |
| 1024x1024 | faster square check |
| 1024x1536, 1536x1024 | 2:3 portrait, 3:2 landscape |
| 864x1536, 1536x864 | 9:16 tall, 16:9 wide |
| 2048x2048 | 4 MP square; needs a lot of memory |

The model accepts sides from 256 to 8192 px, at most 16 MP and at most 6:1. An edit with no width/height uses the
first reference's size snapped to the model's 32 px reference grid (output sides are then checked against the 16 px
output grid). Sizes are checked before a child process is started.

Output is one 8-bit RGB PNG per picture in Shuttrr's normal output folder (`~/.shutter/outputs/<job>.<ext>`), and
`result.outputs` lists all of them.

## Memory: the decoder OOM and the chunked attention

At 1536x2048 the first port hit:

```
MPS backend out of memory (MPS allocated: 44.73 GiB, other allocations: 52.02 GiB,
max allowed: 95.20 GiB)
```

after 526 s, even though `memory_pressure` reported 63% free and Shuttrr could see only about 34.5 GB actually
available with LongCat resident. The failure is in the VAE decoder's mid-block self-attention: the 3:4 output has
49,152 latent tokens, and one unchunked fp32 score matrix is 49,152² × 4 bytes ≈ 9.7 GB per evaluation. The
attention is quadratic, so the decoder peaks well above the sampler even after the transformer is released.

The fix is **query chunking**, in `vendor/ideogram4/autoencoder.py`:

- the keys and values stay whole; only the query axis is split, so every query still gets a softmax over every key
  (same attention math, not an approximation);
- the default block is 1024 queries, about 200 MB of score workspace at 1536x2048;
- `params.attention_chunk=512` halves the workspace at some speed cost; `0` restores the original path;
- `SHUTTER_IDEOGRAM_ATTENTION_CHUNK` overrides the default for a direct worker run.

Chunking can change the last bits of the arithmetic because the SDPA kernel sees a different query shape, so do not
promise byte-identical files against the unchunked path. It does not change the sampling schedule or the resolution,
and the result is the same picture for practical purposes.

Two other changes reduce the peak without touching the pixels:

- `free_text_encoder` (default on) drops the ~16 GB text tower after prompt encoding, before sampling.
- `release_sampling_modules` (always on in the worker) drops the text tower and the ~18 GB transformer after
  sampling, before the first decode.

Even with those releases the process briefly holds all three towers while loading, so the preflight uses the whole
checkpoint plus the decode allowance, not just the sampler's footprint.

### Swap allowance while loading

The ~35 GB load is the one stage that can need more swap than Shuttrr's default watchdog allowance. The verified
1024x1024 smoke test used `swap_growth_mb=1536`: `vm_stat` available memory dropped to 20.5 GiB, MPS peaked at
36.3 GB, and the run succeeded with one transient pressure relief and no OOM. At the default 256 MB the load's swap
growth would look like trouble before sampling starts.

Set it at the top level of `~/.shutter/config.json` (or a smoke test's `SHUTTER_HOME` config):

```json
{"swap_growth_mb": 1536}
```

`swap_growth_mb` is the global default for models without their own override: `model_swap_growth_mb` in the Python
engine maps a model id to its own soft threshold (currently only `magi2-mxfp4` has a 24 GiB default), while every
other model, Ideogram included, uses `swap_growth_mb`. Raise the global value for Ideogram's load, keep the default
for smaller models, and put it back afterwards. The soft threshold only frees caches when crossed; the hard stop is
3x that value, critical pressure still triggers a relief and stops the run if it persists, and the preflight still
decides admission from `vm_stat` available memory.

### Decode cost vs. chunk

| `attention_chunk` | Score workspace at 1536x2048 | Effect |
| --- | --- | --- |
| 0 | ~9.7 GB per pass | original path; known to OOM with another render resident |
| 1024 (default) | ~0.2 GB | safe on this Mac; the recommended setting |
| 512 | ~0.1 GB | fallback if another process still leaves too little room |
| 256 | ~50 MB | last resort; slower |

The chunk only bounds the VAE attention workspace. It does not make a 16 MP request fit on a 64 GB Mac; lower the
output size for that.

### Preflight does not trust `memory_pressure`

`memory_pressure` can say "normal" while macOS is compressing and swapping. Before starting the child, the adapter
uses Shuttrr's `vm_stat`-derived `available` figure (free + inactive + purgeable + speculative + reclaimable file
pages), refuses outright on critical pressure, and reports swap for diagnosis. Historical swap use alone is not a
refusal, because macOS does not return it promptly after another render ends.

The check requires the estimated peak plus 1 GB of process overhead. `params.ignore_memory=true` lets a diagnostic
run proceed and records the shortfall in the result; it does not change the estimate. The engine's own budget check
runs first, so a normal request waits rather than starting a child that cannot fit.

## One-shot child process

Every request starts `/path/to/ideogram4-venv/bin/python worker.py`, writes one JSON request to stdin, and reads
JSON stage lines from stdout. The 35 GB checkpoint is loaded in that child and the OS reclaims it when the request
ends. Keeping it warm between jobs would hold the three towers and the VAE against the poster render, so `warm`
only probes torch/MPS and the environment; `can_load()` is false and the UI has no Load button for this adapter.

The cost is a model load per request (about a minute). `params.count` samples several pictures from that one load.
A future persistent worker would need its own memory budget and unload policy before it is safe here.

## Tests (no model, no weights)

The port's tests use only the parent-side code, stub children, and fake settings; they never import torch or load
the checkpoint:

```bash
cd /Users/sarthakrawool/orca/workspaces/shuttrr/ideogram-shuttrr-port
uv run --no-project --with pytest --with starlette --with uvicorn --with numpy \
  --with python-multipart --with httpx2 python -m pytest tests/test_ideogram.py -q
```

They cover size snapping and limits, reference ordering, output names and seeds, preflight refusal/override,
worker request serialization and OOM classification, the adapter's defaults/estimate/warm path,
registry/request-options, and the CLI's `--reference` / `--no-magic-prompt`.

## Smoke test plan (run only after the poster render has finished)

Do **not** run these while another worker is rendering a poster on this Mac, and do not start the child just to see
whether it loads. The sequence below uses a separate `SHUTTER_HOME` and port so it does not touch the running
Shuttrr server's config or queue.

**0. Confirm the Mac is idle.** The poster job must be gone and the engine must not be running a request:

```bash
pgrep -fl 'h3_generate.py|run_mps_avatar|sd-cli' || true
shutter system
```

**1. No-model checks (safe before the gate, but run them first).**

```bash
cd /Users/sarthakrawool/orca/workspaces/shuttrr/ideogram-shuttrr-port
uv run --no-project --with pytest --with starlette --with uvicorn --with numpy \
  --with python-multipart --with httpx2 python -m pytest tests/test_ideogram.py -q
```

Probe the model venv and MPS without loading the checkpoint:

```bash
cd /Users/sarthakrawool/orca/workspaces/shuttrr/ideogram-shuttrr-port
~/.shutter/venv/bin/python - <<'PY'
from shutter.families.ideogram import bridge
py = bridge.find_python()
print("python:", py)
print("torch:", bridge.python_line(py))
print("probe:", bridge.probe(py))
PY
```

Expect `mps_available: true` and a `recommended_max_memory` of roughly 56 GB on this 64 GB Mac. No weights are
read.

**2. Start a throwaway engine** (port 8499, its own output folder). Leave it running in its own terminal:

```bash
SMOKE="${TMPDIR:-/private/tmp}/shutter-ideogram-smoke"
rm -rf "$SMOKE"
mkdir -p "$SMOKE"
cat > "$SMOKE/config.json" <<'JSON'
{
  "port": 8499,
  "swap_growth_mb": 1536,
  "models": {
    "ideogram-4.6-dev": {
      "adapter": "ideogram",
      "dir": "~/Models/ideogram-4.6-dev",
      "options": {"python": "~/Models/ideogram4-venv/bin/python"}
    }
  }
}
JSON
cd /Users/sarthakrawool/orca/workspaces/shuttrr/ideogram-shuttrr-port
SHUTTER_HOME="$SMOKE" ~/.shutter/venv/bin/python -m shutter.cli serve --port 8499
```

In a second terminal:

```bash
export SMOKE="${TMPDIR:-/private/tmp}/shutter-ideogram-smoke"
export SHUTTER_URL="http://127.0.0.1:8499"
cd /Users/sarthakrawool/orca/workspaces/shuttrr/ideogram-shuttrr-port
~/.shutter/venv/bin/python -m shutter.cli models
curl -s "$SHUTTER_URL/v1/models/ideogram-4.6-dev/request-options" | python3 -m json.tool | head -60
```

Expect an `image` model with defaults 1536x2048, 12 steps, 8 references, no styles/LoRA, and an estimate around
42 GB (Shuttrr's GiB-based display; 45.5 GB decimal) at the poster size.

**3. Text to image, 1024x1024** (the verified fast check; about 2 minutes including the load):

```bash
~/.shutter/venv/bin/python -m shutter.cli submit --model ideogram-4.6-dev \
  --prompt "a red fox in fresh snow, photograph" \
  --width 1024 --height 1024 --seed 42 --no-magic-prompt --wait
```

**4. The regression case, 1536x2048** (the size that OOMed before; this is the important run):

```bash
~/.shutter/venv/bin/python -m shutter.cli --json submit --model ideogram-4.6-dev \
  --prompt "a red fox in fresh snow, photograph" \
  --width 1536 --height 2048 --seed 42 --no-magic-prompt --wait
```

It should finish without `MPS backend out of memory`. Check `peak_bytes`, `decode_seconds`, and the
`attention_chunk: 1024` field in the printed JSON. If it still OOMs, run the same request with
`--param attention_chunk=512` before lowering the output size.

**5. Reference/identity edit** (first reference sets the size; about 2 minutes):

```bash
~/.shutter/venv/bin/python -m shutter.cli --json submit --model ideogram-4.6-dev \
  --prompt "the same person in a navy coat, studio light" \
  --reference ~/Pictures/person.jpg --seed 7 --no-magic-prompt --wait
```

Expect `references: 1`, `snapback: true`, and an image at the reference's exact size (the model generates at the
reference's 32 px-snapped size, then resizes back so snapback lines up).

**6. Two pictures from one load** (checks seeds and output naming):

```bash
~/.shutter/venv/bin/python -m shutter.cli --json submit --model ideogram-4.6-dev \
  --prompt "a red fox in fresh snow, photograph" \
  --width 1024 --height 1024 --seed 100 --param count=2 --no-magic-prompt --wait
```

Expect `count: 2`, seeds `[100, 101]`, and two files: `<job>.png` and `<job>.s101.png`.

**7. Stop the throwaway engine** with Ctrl-C. Its outputs are under
`${TMPDIR:-/private/tmp}/shutter-ideogram-smoke/outputs/`; remove the folder when finished.

## Layout

```
shutter/adapters/ideogram.py              adapter: settings, estimate, preflight, one-shot run
shutter/families/ideogram/protocol.py     pure sizes, references, seeds, progress, estimates
shutter/families/ideogram/bridge.py       worker discovery, vm_stat preflight, JSON-lines subprocess
shutter/families/ideogram/worker.py       runs in the torch venv; loads, samples, decodes, saves PNGs
shutter/families/ideogram/vendor/         Ideogram 4.6 inference code (Apache-2.0) with the decode changes
shutter/core/request_options.py           Ideogram sizes, limits, defaults and estimate
shutter/cli.py                            --reference and --no-magic-prompt
tests/test_ideogram.py                    no-model tests
```
