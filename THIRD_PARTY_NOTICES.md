# Third-party notices

Shuttrr's own code is MIT licensed (see `LICENSE`). This file lists what ships inside this repository or the
Shuttrr app, and what the installer fetches on the user's Mac. Apart from the vendored model code listed below
(each with its notice and patch list next to the files), nothing from these projects is modified.

## Bundled in this repository and in Shuttrr.app

| What | Where | Licence |
|---|---|---|
| Fraunces (font) | `app/Shutter/Resources/Brand/`, `shutter/server/static/brand/` | SIL Open Font License 1.1 (`OFL.txt` next to the files) |
| DM Sans (font) | same folders | SIL Open Font License 1.1 |
| JetBrains Mono (font) | same folders | SIL Open Font License 1.1 |
| Inter (font) | `shutter/server/static/fonts/Inter-Variable.woff2` | SIL Open Font License 1.1 |
| Geist Mono (font) | `shutter/server/static/fonts/GeistMono-Variable.woff2` | SIL Open Font License 1.1 |
| [Sparkle](https://sparkle-project.org) 2 (update framework) | `Shuttrr.app/Contents/Frameworks/Sparkle.framework`, fetched by Swift Package Manager | MIT (`LICENSE.Sparkle` in the app's Resources) |

| [mlx-video](https://github.com/Blaizzy/mlx-video) Wan model code (vendored, adapted) | `shutter/families/wan/model/` | MIT, Copyright (c) 2025 Prince Canuma (`LICENSE.mlx-video` next to the files) |
| [mflux](https://github.com/filipstrand/mflux) 0.24.0 Z-Image model code and low-memory VAE decoder (vendored, trimmed) | `shutter/families/zimage/model.py`, `vae_decode.py` | MIT, Copyright (c) 2026 Filip Strand (`NOTICE.md` next to the files) |
| [kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr) 1.0.0 ImageSR pipeline, tiling and baked-transformer code (vendored) | `shutter/families/kandinsky_sr/` | MIT, Copyright (c) 2026 kandinskylab (`LICENSE` and `NOTICE.md` next to the files) |
| [mflux](https://github.com/filipstrand/mflux) 0.24.0 Qwen-Image VAE and transformer arithmetic (adapted) | `shutter/families/qwenimage/` | MIT, Copyright (c) 2026 Filip Strand (`NOTICE.md` next to the files) |
| [ltx-2-mlx](https://github.com/xocialize/ltx-2-mlx) LTX-2.5 MLX port (vendored, imports rewritten) | `shutter/families/ltx25/vendor/ltx_core_mlx/`, `vendor/ltx_pipelines_mlx/` | MIT, Copyright (c) 2025 dgrauet (`LICENSE` and `NOTICE.md` next to the files) |
| [mlx-lm](https://github.com/ml-explore/mlx-lm) Gemma-4 model code (vendored subset) | `shutter/families/ltx25/vendor/mlx_lm/` | MIT, Copyright © Apple Inc. (`LICENSE` next to the files) |
| [mlx-arsenal](https://github.com/dgrauet/mlx-arsenal) 0.20.0 diffusion primitives (vendored subset) | `shutter/families/ltx25/vendor/mlx_arsenal/` | Apache-2.0 (`LICENSE` next to the files) |
| [Ideogram 4.6](https://github.com/ideogram-oss/ideogram4.6) reference inference code (vendored) | `shutter/families/ideogram/vendor/` | Apache-2.0 (`IDEOGRAM4-LICENSE.md` next to the files) |
| [AbusedCookies/MAGI-2-MLX-mxfp4](https://huggingface.co/AbusedCookies/MAGI-2-MLX-mxfp4) pure-MLX MAGI-2 engine (vendored, patched; revision `0e241045d022488b2a9d4de71c6aecd1c95398bd`) | `shutter/families/magi2full/engine/` | MAGI Model Community License Agreement v1.0 (`LICENSE` and `NOTICE` next to the files; per-file Shuttrr patches in `shutter/families/magi2full/NOTICE.md`) |
| Shuttrr Ideogram 4.6 MLX port and 8-bit converter | `shutter/families/ideogram4mlx/` | MIT (Shuttrr's own code; the model weights are not bundled, see `NOTICE.md` and "Model weights" below) |

The Wan model code in `shutter/families/wan/model/` was adapted for Shuttrr (bounded-memory VAE decode, loader
changes) and keeps its MIT notice. The Z-Image code in `shutter/families/zimage/` is mflux's, trimmed to text to
image with the arithmetic unchanged, and keeps its MIT notice. The Metal kernels in
`shutter/kernels/` and the app's Swift code are Shuttrr's own.

## Installed on the user's Mac by `scripts/bootstrap.sh` (not shipped in the app)

| What | Why | Licence |
|---|---|---|
| [MLX](https://github.com/ml-explore/mlx) | runs the models on Apple silicon | MIT |
| [uv](https://github.com/astral-sh/uv) | makes a Python only when the Mac has no Python 3.11 to 3.13 | MIT or Apache-2.0 |
| ffmpeg, via [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | muxes video and audio; used only when the Mac has no ffmpeg | the ffmpeg build is LGPL-2.1+ / GPL depending on the build; imageio-ffmpeg is BSD-2-Clause |
| numpy, starlette, uvicorn, python-multipart | the engine and its HTTP server | BSD-3-Clause |
| huggingface_hub, transformers, safetensors | model download and the LongCat text encoder | Apache-2.0 |
| librosa, Pillow, imageio, ftfy, sentencepiece, pyloudnorm | audio, image and text handling for LongCat | ISC, MIT-CMU (HPND), BSD-2-Clause, Apache-2.0 (ftfy), Apache-2.0, MIT |

## Rust daemon (`daemon/`, not shipped in v0.1)

Built from crates.io dependencies listed in `daemon/Cargo.toml` (tokio, axum, serde_json, rusqlite with bundled
SQLite, libc, regex-lite): MIT or Apache-2.0; SQLite is public domain.

## Model weights

Shuttrr does not include model weights. LongCat-Video-Avatar weights (and the MLX port in the model repo's
`code/` folder) are downloaded from Hugging Face on request and are covered by their own licence on the model
card: https://huggingface.co/SarthakRawool/LongCat-Video-Avatar-1.6-MLX-8bit-LowMem and the upstream
LongCat-Video-Avatar model card from Meituan. Check those terms before commercial use.

Z-Image Turbo (Tongyi-MAI, Apache License 2.0, https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) is downloaded on
request as the mflux-community 8-bit build (https://huggingface.co/mflux-community/z-image-turbo-mflux-q8,
Apache License 2.0), pinned to one revision and checked file by file against its SHA-256.

Ideogram 4.6 dev (Ideogram, Inc.) is governed by the **Ideogram Non-Commercial Model Agreement**, last updated
December 9, 2026 (upstream model: https://huggingface.co/ideogram-ai/Ideogram-4.6-dev; the Shuttrr
`Ideogram-4.6-MLX-8bit` build is hosted at https://huggingface.co/SarthakRawool/Ideogram-4.6-MLX-8bit, which
carries a copy of the agreement as `LICENSE`; the release also ships the reference-code licence
`shutter/families/ideogram/vendor/IDEOGRAM4-LICENSE.md` for the Apache-2.0 code). The weights are not included in
Shuttrr.app or this repository; they are downloaded or converted locally on request. Key terms:

- **Non-commercial use** is permitted (including personal, research, testing/evaluation and non-production use by
  charities); generating output to advertise or promote revenue-generating products, or training/fine-tuning/
  distilling for commercial use, is not a non-commercial purpose.
- **Commercial use** is allowed only while your combined Annual Revenue with all affiliates over the last 12
  months is **under US$1,000,000**. If you use the model for an employer or client, their revenue counts too.
  The agreement requires a written officer certification of revenue below the cap on request and terminates the
  commercial grant 60 days after the month you exceed it unless a separate written agreement is signed.
- **No Model Service or hosting/API for commercial use** without a separate written agreement from Ideogram
  (offering the model or a derivative through an API, SDK, endpoint, hosting/marketplace, or white-label/resale).
  Selling outputs yourself is allowed if customers do not receive the model or programmatic access to it.
- **Redistribution** of the model or derivatives requires no-less-restrictive terms, a copy of the agreement, the
  Ideogram attribution notice, notices on modified files, warranty/liability disclaimers and no claim of
  endorsement; each recipient's commercial eligibility is based on their own revenue.
- **Use restrictions (§4):** comply with applicable laws and trade compliance laws and the Ideogram Acceptable Use
  Policy (https://ideogram.ai/legal/usage-policy); no military or surveillance use, no biometric processing, no
  violation of third-party rights including publicity rights, no unlawful content, no privacy/data-protection
  violations, and no high-risk automated decisions (finance, legal, employment, healthcare, housing, insurance,
  social welfare and similar). The agreement text contains **no list of excluded territories/countries**; it
  requires compliance with applicable laws including trade compliance. Read the full agreement before use, and
  note it also covers what you may do with generated images.

The release bundles a Qwen3-VL-8B-Instruct text encoder and Flux2 VAE as part of that model; consult their model
cards and the agreement for their terms.

Qwen-Image-2.1 (Alibaba Qwen, https://huggingface.co/Qwen/Qwen-Image-2.1) is downloaded on request as the
mflux-community 4-bit MLX conversion (https://huggingface.co/mflux-community/qwen-image-2-1-mflux-q4) and is under
the **Qwen Research License Agreement**, **non-commercial research and evaluation only**. Commercial use requires a
separate licence from Qwen (model-business@notice.qwencloud.com). Sharing the weights or derivatives requires
passing on the licence, marking changed files and keeping Qwen's attribution. Shuttrr asks the user to accept
these terms before the first run.

Qwen-Image-Edit-2511 (Alibaba Qwen, Apache License 2.0, https://huggingface.co/Qwen/Qwen-Image-Edit-2511) is
downloaded on request as the mflux-community 6-bit build
(https://huggingface.co/mflux-community/qwen-image-edit-2511-mflux-q6, Apache License 2.0) and converted on the Mac,
together with the Lightning 8-step LoRA by lightx2v (https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning,
Apache License 2.0) and the skin LoRA by tlennon-ie (https://huggingface.co/tlennon-ie/qwen-edit-skin, Apache
License 2.0) used by the Portrait preset. Each is pinned to one revision and checked file by file.

Kandinsky ImageSR 2.0 (MIT License, https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) is downloaded on
request from its official Hugging Face repo, about 10.5 GB; it is never shipped. Its PyTorch side (torch,
diffusers, accelerate) is not installed by Shuttrr's installer either: until the person installs it, the model
refuses to run and names the command that installs it.
MAGI-2 preview (Sand AI, Apache License 2.0, https://huggingface.co/sand-ai/MAGI-2-preview) is downloadable on
request from SarthakRawool/MAGI-2-preview-MLX-LowMem, pinned to one revision and checked file by file. A Shuttrr build
made with `shutter/families/magi2/convert.py` repacks
https://huggingface.co/colinb83/MAGI-2-preview-NVFP4 (Apache License 2.0, a quantised repack of Sand AI's model:
its MoE experts are NVFP4, everything else bf16) together with the Wan2.2 VAE (Apache-2.0, Wan-AI / Alibaba, see
`docs/WAN.md`) and the Stable Audio Open 1.0 (Stability AI Community License, https://huggingface.co/stabilityai/stable-audio-open-1.0). Check those terms
before commercial use.

MAGI-2 (full) (Sand AI, [MAGI Model Community License Agreement v1.0](https://huggingface.co/AbusedCookies/MAGI-2-MLX-mxfp4))
is **not** downloaded, packaged or redistributed by Shuttrr: it is local-only (`magi2-mxfp4` in the catalog with
`local_only`, `coming_soon`, about 305 GB, 64 GB minimum memory) and the person assembles the folder
`~/.shutter/models/MAGI-2-MLX-mxfp4` and accepts the licence themselves. The bundled engine code under
`shutter/families/magi2full/engine/` is vendored from AbusedCookies/MAGI-2-MLX-mxfp4 revision
`0e241045d022488b2a9d4de71c6aecd1c95398bd` under the same licence, with the upstream `LICENSE` and `NOTICE` kept in
`engine/` and the per-file Shuttrr patch list in `shutter/families/magi2full/NOTICE.md`. Key terms:

- **Non-commercial use is free** (personal learning and creative activities, non-profit teaching, academic research
  and non-profit open-source research). There is **no revenue threshold**: any commercial use, including hosted or
  API services, commercial deployment/operation/maintenance for third parties, and use by or for a for-profit
  organisation, needs a separate written licence from Sand AI (opensource@sand.ai). The full definition of
  Commercial Use is in `engine/LICENSE`.
- **No training or distilling:** do not use the model, code or outputs to train, improve or distill another model.
- **Keep notices** (`LICENSE` and `NOTICE`) with copies of the model or Derivative Models, including quantised
  repacks, format conversions and LoRAs. AbusedCookies' MLX engine and mxfp4 quantisation are an unofficial
  derivative and are not made or endorsed by Sand AI.
- **Companions** in the local folder keep their own terms: Qwen3.5-27B 4-bit (`mlx-community/Qwen3.5-27B-4bit`,
  Alibaba Cloud, Apache-2.0) and Wan2.2 VAE (`Wan-AI/Wan2.2-TI2V-5B`, Alibaba Wan Team, Apache-2.0) are Apache-2.0;
  Sand AI's TurboVAED is under the MAGI licence; EAR-VAE (`earlab/EAR_VAE`) is Apache-2.0 per the model's
  `NOTICE`. Community DMD2 LoRAs (for example `Alissonerdx/MAGI-2-ComfyUI`) are Derivative Models under the MAGI
  licence, so check before distributing them; Shuttrr never bundles them and they are only loaded when a request
  asks for a LoRA.
- Upstream reference code (`SandAI-org/MAGI-2`, `companions/upstream/`) is not vendored in this repository; the
  local model folder carries it and the adapter adds it to `sys.path` at run time.
