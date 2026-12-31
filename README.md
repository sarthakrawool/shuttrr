<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.png">
    <img src="docs/assets/banner-light.png" alt="Shuttrr. Big video models on the Mac you have." width="100%">
  </picture>
</p>

<p align="center">
  <b>A Mac-native engine for big video and image models.</b><br>
  Runs them in a fraction of the memory, gives you the same pixels, and never pushes your Mac into swap.
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#set-it-up-with-your-ai-agent">Set it up with your AI agent</a> ·
  <a href="#measured-results">Measured results</a> ·
  <a href="#models">Models</a> ·
  <a href="#use-it-from-other-apps">Use it from other apps</a> ·
  <a href="docs/INSTALL.md">Full guide</a>
</p>

---

## Why Shuttrr

Video diffusion models are huge. LongCat-Video-Avatar wants about 34 GB of memory at 720p, which rules out
most Macs and fights with everything else you have open.

Shuttrr runs the same model in about **14 GB** by reading the weights from your SSD a few blocks at a time,
and the video that comes out is **identical, bit for bit**. It costs about 5% more time.

- **Same output, less memory.** Every low-memory step that is on by default is checked to give the exact
  same frames as the full-memory run.
- **Never into swap, no wasted reserve.** A request starts when its peak fits in the memory macOS can give it
  right now (free plus memory it can reclaim, nothing held back). If it does not fit at the size you asked for,
  Fast mode picks a lower memory step that does fit and says so. While it runs, MLX is capped at what was free,
  and a watchdog checks memory every second: at the first sign of trouble (critical memory pressure, or swap
  growing by 256 MB) it frees caches; if swap keeps growing it stops the request (at once once swap has grown by
  768 MB), frees the memory and tells you. Full MAGI-2 (`magi2-mxfp4`) streams its experts from the SSD and gets
  a 24 GiB swap allowance instead (3x hard stop), while every other model keeps 256 MB / 768 MB:
  "Stopped to protect your Mac: it was running out of memory. Close other apps or pick a smaller size."
- **One app, no Terminal.** Download the app, open it, pick a model. It installs its own engine and
  downloads the weights for you.
- **Plays well with others.** A local HTTP API, an OpenAI-compatible images endpoint and [ComfyUI nodes](https://github.com/sarthakrawool/ComfyUI-Shuttrr).
  It reads from local LLM servers such as oMLX, but never unloads or changes them.

## Install

**One line (easiest).** Paste this into Terminal. It downloads the latest app into Applications and opens
it, with no security prompt:

```bash
curl -fsSL https://raw.githubusercontent.com/sarthakrawool/shuttrr/main/scripts/install-app.sh | bash
```

**The DMG.** Download `Shuttrr.dmg` from [Releases](../../releases), drag Shuttrr to Applications and open
it. The first-run window checks your Mac, installs the engine into `~/.shutter`, and offers the models. No
Python, Homebrew or Terminal needed.

**"Shuttrr Not Opened" the first time?** Shuttrr is free and open source and isn't signed with a paid Apple developer certificate, so macOS asks once.

1. Press **Done** (not Move to Bin).

   <img src="docs/assets/open-anyway-1-not-opened.png" width="300" alt="macOS box saying Shuttrr Not Opened, with Done and Move to Bin buttons">

2. Open **System Settings**, then **Privacy and Security**, scroll down to "Shuttrr was blocked to protect your Mac." and press **Open Anyway**, then confirm with your password.

   <img src="docs/assets/open-anyway-2-privacy-security.png" width="560" alt="System Settings, Privacy and Security, showing Shuttrr was blocked to protect your Mac with an Open Anyway button">

3. Shuttrr opens. You only do this once. The one-line installer above skips this step entirely.

**Updates.** Shuttrr tells you when an update is ready and asks before downloading (from 0.2.3; Shuttrr >
Check for Updates…, or the button in Settings and at the bottom of the sidebar). Updates are signed and
checked. The engine in `~/.shutter` follows along; your models and settings stay. Turn the automatic check
off in Settings.

If you prefer, build it yourself from source below.

**From source.**

```bash
git clone https://github.com/sarthakrawool/shuttrr && cd shuttrr
scripts/install.sh                         # engine in ~/.shutter/venv, Shuttrr.app in ~/Applications
shutter doctor                             # is this Mac ready?
shutter download wan2.1-t2v-1.3b-8bit      # starter model: text to video, runs on a 16 GB Mac
shutter download longcat-avatar-1.6-8bit   # talking video, 37.5 GB from Hugging Face
```

**Starter model.** On a Mac with under 24 GB of memory the app recommends
[Wan 2.1 T2V 1.3B, 8-bit low-memory](https://huggingface.co/SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem)
as the first model: one click in the app, no conversion. The model list has three sections for this Mac:
**Recommended** (measured here, and its full speed peak fits in this Mac's memory minus what macOS itself keeps,
with 4 GB to spare for your other apps), **Fits but barely** (its lowest memory step fits in this Mac's memory
minus what macOS keeps, or it is not tested on a Mac this size yet) and **Doesn't fit** (no Download button). What
macOS keeps is its wired memory, measured on your Mac (about 3 GB). Shuttrr
never offers a model on the promise that a low-memory step will squeeze it in. Models download only when you pick one (**Download a
Model** on the Models page); nothing is downloaded on its own.

### Requirements

| | |
| --- | --- |
| Mac | Apple silicon (M1 or newer), macOS 14 or newer |
| Memory | **24 GB or more** for LongCat. Wan 2.1 1.3B runs on 16 GB. |
| Disk | About 18 GB free for the Wan starter model, about 40 GB for LongCat |

## Set it up with your AI agent

Paste this into Claude Code, OpenCode, Claude Desktop or any agent that can run commands on your Mac. It installs
Shuttrr if needed, connects it to the agent as an MCP server and checks that it works. Use the copy button on the
block. More in [docs/AGENTS.md](docs/AGENTS.md).

```text
Set up Shuttrr on this Mac and connect it to yourself so you can generate images, video and voice with it.

1. If /Applications/Shuttrr.app is missing, install it:
   curl -fsSL https://raw.githubusercontent.com/sarthakrawool/shuttrr/main/scripts/install-app.sh | bash
   Then open Shuttrr and wait until http://127.0.0.1:8484/v1/system answers (the first run installs the engine into ~/.shutter).
2. Add Shuttrr as an MCP server in your own config. The command is ~/.shutter/venv/bin/shutter with the argument mcp (use the full path, with my home folder spelled out). For example:
   - Claude Code: claude mcp add shuttrr -- ~/.shutter/venv/bin/shutter mcp
   - OpenCode: in ~/.config/opencode/opencode.json add "mcp": {"shuttrr": {"type": "local", "command": ["<full path>/.shutter/venv/bin/shutter", "mcp"], "enabled": true}}
   - Claude Desktop: in ~/Library/Application Support/Claude/claude_desktop_config.json add "mcpServers": {"shuttrr": {"command": "<full path>/.shutter/venv/bin/shutter", "args": ["mcp"]}}
   If `~/.shutter/venv/bin/shutter mcp --help` fails, my Shuttrr is older: update it from the Shuttrr app and try again.
3. Check it works: call the shuttrr_status and list_models tools and tell me which models I have installed.
4. Rules: don't download models, change Shuttrr's settings or unload models unless I ask. Downloads are large; tell me the size first. For each render, submit once with submit_request, then keep calling wait_for_request until it is done; the file path is in result.output.

Full docs: https://github.com/sarthakrawool/shuttrr/blob/main/docs/AGENTS.md
```

## Make your first video

In the app, press **New request**, add a face image and a voice clip, and press Run. Or from Terminal:

```bash
shutter submit --model longcat-avatar-1.6-8bit \
  --image face.png --audio voice.wav \
  --prompt "a person talking to the camera" --wait
```

The video lands in `~/.shutter/outputs/`.

## Measured results

LongCat-Video-Avatar 1.6 (8-bit), 93 frames, 8 steps, on an M5 Max with 128 GB. Peak is the MLX memory peak
for the whole request. "Identical" means every frame of the video matched the full-memory run exactly.

**704×1312**

| Memory step | Peak memory | Time | Output |
| --- | --- | --- | --- |
| Full speed | 34.5 GB | 1,489 s | reference |
| Lowest memory | **13.8 GB** | 1,562 s (+4.9%) | identical, 93/93 frames |

**480p**

| Memory step | Peak memory | Time | Output |
| --- | --- | --- | --- |
| Full speed | 31.5 GB | 423 s | reference |
| Lower memory | 12.3 GB | 454 s (+7.3%) | identical, 93/93 frames |
| Lowest memory | 12.9 GB | 451 s (+6.5%) | identical, 93/93 frames |

**Wan 2.1 T2V 1.3B, 33 frames, on a 16 GB M5 MacBook**

320×512, 20 steps:

| Memory step | Peak memory | Time | Output |
| --- | --- | --- | --- |
| Full speed (resident) | 6.23 GB | 166 s | reference |
| Split | 6.23 GB | 153 s | identical |
| Staged | **4.61 GB** | 163 s | identical |
| Streamed (wide) | 4.67 GB | 169 s | identical |
| Streamed (tight) | 4.67 GB | 160 s | identical |

Streamed output equals full-memory output bit for bit. All five steps gave the same frames.

480×832, 30 steps: staged with tiled decode peaked at 6.93 GB and took 676 s. The other steps at 480×832 did
not fit beside normal apps on 16 GB and were not measured.

Results on other Macs are not measured yet. If you run Shuttrr on a different chip, please share your
numbers in an issue.

## How it saves memory

Shuttrr has two modes:

- **Fast** picks the fastest memory step that fits in your free memory right now. Most people never touch
  anything else.
- **Low memory** lets you choose the step yourself with a slider, from Full speed down to Lowest memory.

The low-memory steps split the work into stages, free each part of the model as soon as it is done, and on
the lowest steps stream the transformer blocks from the SSD while the GPU works. In the measured runs the
GPU waited less than 0.03 seconds in total for the SSD.

The one setting that changes the output is the half-size final decode (`vae_bf16`). It is off unless you
turn it on, and it matches the full decode at 46.6 dB.

## Models

| Model | Kind | Download | Status |
| --- | --- | --- | --- |
| [LongCat-Video-Avatar 1.6, 8-bit low-memory](https://huggingface.co/SarthakRawool/LongCat-Video-Avatar-1.6-MLX-8bit-LowMem) | talking video from image + audio | 37.5 GB | supported |
| [Wan 2.1 T2V 1.3B, 8-bit low-memory](https://huggingface.co/SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem) | text to video | 7.9 GB (7.3 GiB), one click (`shutter download wan2.1-t2v-1.3b-8bit`) | supported, starter model on 16 GB Macs |
| [Z-Image Turbo, 8-bit](https://huggingface.co/mflux-community/z-image-turbo-mflux-q8) (Tongyi-MAI, Apache 2.0) | pictures from text, LoRAs | 11.0 GB, one click (`shutter download z-image-turbo-8bit`) | supported; 1024x1024 in about 1 min on a 16 GB M5 |
| [Qwen-Image-2.1, 4-bit](https://huggingface.co/mflux-community/qwen-image-2-1-mflux-q4) (Qwen Research License, **non-commercial**) | pictures from text, reference editing (up to 10 pictures) | 10.6 GB, one click (`shutter download qwen-image-2.1-q4`) | supported through mflux 0.24 (`uv tool install --upgrade mflux`); 1024x1024 in 57 s / 6.1 GB, one-reference edit 78 s / 10.1 GB; see [docs/QWENIMAGE21.md](docs/QWENIMAGE21.md) |
| [Ideogram 4.6, 8-bit MLX](https://huggingface.co/SarthakRawool/Ideogram-4.6-MLX-8bit) (Ideogram Non-Commercial Model Agreement: non-commercial; commercial only under US$1M combined annual revenue, no API/hosting without a separate agreement) | pictures from text, and reference edits (1–8 pictures) | 25.2 GB (23.44 GiB), from Hugging Face; local build folder in `~/.shutter/config.json` | supported, 704x1280 with references in 55.34 s using 18.418 GiB MLX peak; all memory steps byte-identical at 1536x992; see [docs/IDEOGRAM4MLX.md](docs/IDEOGRAM4MLX.md) |
| LTX-2.5, 8-bit (Lightricks, LTX-2.x Community License) | 4-second video with sound, from text or a first frame | **local only, no download package**: put a build in `~/.shutter/models/LTX-2.5-MLX-8bit` and it is picked up | supported, 704x448 in 40 s using 22.3 GB on a 64 GB M5 Max; 32 GB minimum; see `docs/LTX25.md` |
| MiniMax H3 Singularity V2 Ref2VA, converted 8-bit (MiniMax licence) | video with joint audio, dense four steps | **local only, no download package**: an installed converted build in `~/.shutter/models/MiniMax-H3-Singularity-V2-Ref2VA-MLX-8bit` | supported, 320x320x22 frames in 24.3 s using 22.2 GB on a 64 GB M5 Max; see `docs/SINGULARITY-V2.md` |
| [MAGI-2 (full), mxfp4 SSD streaming](docs/MAGI2FULL.md) (Beta; Sand AI MAGI Model Community License v1.0: **non-commercial**; commercial use needs a written licence from Sand AI) | video with sound, from text or a first frame | **local only, no download package**: put a build in `~/.shutter/models/MAGI-2-MLX-mxfp4` | Beta; 64 GB minimum, about 305 GB on disk; measured 640x352 5 s 6-step DMD2 run in 1592 s (MLX 40.8 GiB) and 1280x720 5 s 6-step in 2124 s on a 64 GB M5 Max; see [docs/MAGI2FULL.md](docs/MAGI2FULL.md) |
| Wan 2.1 family (other 2.1 checkpoints and fine-tunes) | text to video | your own checkpoint, converted to 8-bit low-memory with `shutter convert` | early support |

Shuttrr accepts Wan 2.1 checkpoints in the official, diffusers and ComfyUI layouts, bare fine-tune files, and
LoRAs (official, PEFT and kohya names). `shutter inspect <path>` says what a checkpoint is and whether this Mac
can run it. A bare fine-tune file is only the video model: `shutter convert` takes the text encoder, tokenizer
and VAE from an installed Wan or LongCat model, or from folders you name.

Shuttrr refuses what it cannot run yet and says why: image-to-video models with a CLIP image branch, VACE,
Fun / control and camera models, speech-to-video and Animate models, fp8 and scaled-fp8 weights, and GGUF files.

## Use it from other apps

The engine listens on `http://127.0.0.1:8484` (local only by default).

- **Shuttrr API:** submit requests, watch progress, load and unload models. See [docs/API.md](docs/API.md).
- **AI agents (OpenCode, Claude Code, Claude Desktop, scripts):** `shutter mcp` gives an agent Shuttrr as tools
  (list and load models, submit and follow requests, read logs, manage the queue), and
  `GET /v1/openapi.json` describes every route. See [docs/AGENTS.md](docs/AGENTS.md).
- **OpenAI-compatible images:** `POST /v1/images/generations` and `/v1/images/edits`.
- **ComfyUI:** [ComfyUI-Shuttrr](https://github.com/sarthakrawool/ComfyUI-Shuttrr) adds Shuttrr Image and Shuttrr
  Video nodes. Clone it into `ComfyUI/custom_nodes`, keep the Shuttrr app open, and the results come back as normal
  ComfyUI images and video.
- **Dashboard:** open `http://127.0.0.1:8484` in a browser.

To expose it on your network, set an `api_key` in `~/.shutter/config.json`. Clients then send
`Authorization: Bearer <key>`.

## Known limits

- **16 GB Macs:** LongCat does not fit yet. The guard needs about 12 GB free at 480p, and a 16 GB Mac with a
  browser open had 3.4 to 5.9 GB free in our tests.
- **Wan:** 480p at 81 frames, the streamed steps at 480p and the 14B models are not measured yet. On a Mac with
  under 24 GB, Wan makes 320×512 clips of 33 frames by default; short 480×832 clips work with the tiled decode
  (`vae_tile`), and 81-frame 480×832 clips did not fit beside normal apps on 16 GB.
- **Other Macs:** LongCat is only measured on an M5 Max and Wan on a 16 GB M5 so far. Smaller chips will be slower, and the lowest steps read
  the model from the SSD on every step.
- **One request at a time.** Shuttrr runs heavy work one request at a time on purpose.

## Privacy

Everything runs on your Mac. Shuttrr only goes online to download models from Hugging Face and, at launch
and once a day, to check GitHub for a new version and download it (turn it off in Settings).

**Help The Dev Improve** is off unless you turn it on (in set-up, or in Settings > Privacy). When it is on,
Shuttrr sends, anonymously: which models you use (requests and finished requests per model, at most once a
week), and crashes or failed requests (error type, short message and where in Shuttrr's code it happened, with
file names, folder names and your user name removed), plus the Shuttrr and macOS version, chip family and
memory size. It never sends prompts, pictures, videos, audio, file or folder names, your Mac's name or serial,
or any ID: reports cannot be linked to each other or to you, and the receiving end does not store IP addresses.
Settings > Privacy > See What's Sent shows the last report exactly. Details: [docs/PRIVACY.md](docs/PRIVACY.md).

## Uninstall

Settings → **Uninstall Shuttrr…** in the app, or `shutter uninstall` (add `--keep-models` to keep the
downloaded models). Then drag Shuttrr.app to the Bin.

## Found a problem?

Press **Copy Diagnostics** on the app's Server tab and paste it into a
[new issue](../../issues/new/choose).

## Docs

[Install guide](docs/INSTALL.md) · [API](docs/API.md) · [Agents](docs/AGENTS.md) · [Modes](docs/MODES.md) ·
[Integrations](docs/INTEGRATIONS.md) · [Architecture](docs/ARCHITECTURE.md) · [Developing](docs/DEVELOPING.md) ·
[LTX-2.5](docs/LTX25.md) · [Singularity V2 Ref2VA](docs/SINGULARITY-V2.md) ·
[Qwen-Image-2.1](docs/QWENIMAGE21.md) · [Ideogram 4.6 MLX](docs/IDEOGRAM4MLX.md) ·
[MAGI-2 full](docs/MAGI2FULL.md)

## License

MIT. LongCat-Video-Avatar is by Meituan's LongCat team; see the model card for its license.
