# Request options, estimates and saved defaults (0.2.10)

Shuttrr is the engine: every setting of a request is the person's choice. The chip/RAM defaults are only starting
values. These endpoints (Python engine, `shutter/server/api.py`) give the app what it needs to show and edit them.
Sizes follow the Shuttrr convention: `width` and `height` in pixels (Wan 2.2 5B native: width 1280, height 704).

## GET /v1/models/{id}/request-options

```json
{
  "model": "wan2.2-ti2v-5b",
  "editable": true,
  "defaults":      {"width": 1280, "height": 704, "frames": 25, "steps": 30, "guidance": 5.0, "shift": 5.0,
                    "fps": 24, "vae_tile": true},
  "mac_defaults":  { same keys: this Mac's starting values (chip + memory), what "Reset to defaults" goes back to },
  "user_defaults": { only the keys the person saved for this model, e.g. {"frames": 49} },
  "sizes": [{"width": 1280, "height": 704, "label": "1280x704 (native)"},
            {"width": 704, "height": 1280, "label": "704x1280 (portrait)"},
            {"width": 832, "height": 480, "label": "832x480 (faster, softer)"}],
  "limits": {"size_multiple": 32, "min_side": 256, "max_area": 901120,
             "frames_min": 5, "frames_max": 241, "frames_rule": "4n+1",
             "steps_min": 1, "steps_max": 100, "guidance_min": 1.0, "guidance_max": 20.0,
             "shift_min": 0.5, "shift_max": 20.0},
  "estimate": { an estimate object (below) for "defaults" }
}
```

`defaults` = saved user defaults over this Mac's starting values over the model's own. `editable` is false for
models whose adapter has no editable size / steps (LongCat, the test model): the app then shows only seed and
memory step. 404 for an unknown model.

## POST /v1/models/{id}/estimate

Body: any of `width`, `height`, `frames`, `steps`, `vae_tile` (missing keys = `defaults`). Answer:

```json
{
  "seconds": 613, "label": "About 10 min on this Mac", "measured": true,
  "basis": "measured on a 16 GB MacBook Pro M5",
  "peak_bytes": 5841155522,
  "fit": {"level": "recommended" | "barely" | "no_fit", "reason": "..."},
  "warnings": ["Likely too big for this Mac's memory. ..."],
  "issues": [{"field": "frames", "message": "Frames must be 4n+1 (5, 9, ... 49).", "fix": 49}]
}
```

`label` says "(estimate)" when the time is scaled from another size or another Mac (by GPU cores). `warnings` never
block a request (the memory watchdog still protects the Mac). `issues` are values the engine would change: the app
shows them next to the field and can offer `fix`.

## PUT /v1/models/{id}/defaults, DELETE /v1/models/{id}/defaults

PUT body: any of `width`, `height`, `frames`, `steps`, `guidance`, `shift`, `vae_tile`. Saved in config.json under
the model's `options` (`default_size`, `default_frames`, `default_steps`, `default_guidance`, `default_shift`,
`vae_tile`) and listed in `options.user_keys`, so updates and re-downloads keep them. DELETE puts this Mac's
starting values back. Both answer with the new request-options. Takes effect for the next request.

## Requests

POST /v1/jobs already takes `width`, `height`, `frames` (or `duration_s`), `steps`, `guidance`, `seed`, `mode`;
`shift` and `vae_tile` go in `params`.

## Ideogram 4.6 dev

`kind: image`, editable width/height (multiples of 16, 256..8192, at most 16 MP and 6:1), steps (default 12) and
guidance (0: the sampler is CFG-free). Defaults are 1536x2048 at 12 steps. `references: 8`, `styles: []`,
`lora: false`. The estimate includes the one-shot ~35 GB load in a child process and the chunked VAE decode, and
warns that magic prompt is off. The model is code-only, not in the catalog: configure a local weights folder and a
torch venv as described in [IDEOGRAM.md](IDEOGRAM.md), which also records the dev-weights Non-Commercial terms.

## Qwen-Image-Edit

`kind: image`, `editable: false` (no size, steps or guidance fields: the edit keeps the first picture's shape at
1 MP and the speed preset sets the steps), `references: 3` with `references_required: true`, `lora: true`, and the
portrait controls: `portrait` (offer the Portrait switch), `portrait_default`, `preserve_face_choices`
(off / full / detail), `preserve_face_default` ("off"), `portrait_preserve_face` (what the switch picks, "full"),
`skin_strength_default` (0.6), `skin_strength_min` / `skin_strength_max`, `skin_lora_installed`. The app sends
`params.preset` ("portrait" / "none"), `params.preserve_face` and, with the preset on, `params.skin_strength`.
The Rust engine (shutterd) answers the same `GET /v1/models/<id>/request-options` for Qwen-Image-Edit models
(`daemon/src/qwen.rs`; other models 404 there) and checks these params and the picture count (at most 3) at submit.
## Qwen-Image-2.1

`kind: image`, editable width / height (multiples of 32), steps (default 40, 2 to 50, up to 4 pictures per request)
and guidance (minimum 1.0, the model's CFG-free default; above 1 doubles the work). `references: 10`: the first
picture (`inputs.image`) is the edit target and `inputs.image_2` ... `inputs.image_10` (or `params.images`) are
ordered references. Sizes are the 32-divisible subset (`1024x1024`, `768x768`, `896x1152`, `1152x896`, `1024x1280`,
`1280x1024`), and `styles` is empty (no LoRA support). The result's `task` is `t2i` or `edit`, with `references`
and `seconds_per_step` when available.

## MAGI-2 preview (video with sound)

`magi2` models (Sand AI's MAGI-2 preview, Beta) always make 10 second clips: 125 frames at 12.5 fps plus a 44.1 kHz
stereo track in the same mp4. Their request options say so, and the app shows "10 s, with sound" instead of the frames,
duration and tiled decode fields, and leaves out the memory step (the model always streams its layers from the SSD):

```json
{"kind": "video", "audio": true, "fixed_frames": 125, "clip_seconds": 10.0, "memory_step": false,
 "defaults": {"width": 256, "height": 448, "frames": 125, "fps": 12.5, "steps": 50, "guidance": 5.0,
              "audio_guidance": 7.0, "shift": 7.0},
 "sizes": [256x448, 448x256, 512x896, 896x512], "limits": {"frames_rule": "fixed", "size_multiple": 16, ...}}
```

- Editable: width / height (multiples of 16, 128 to 1088), steps, `guidance` (picture), `audio_guidance` (sound) and
  `shift`. A job sends `audio_guidance` and `shift` in `params`; frames, duration and `vae_tile` are ignored.
- Saved defaults keep only those fields (`default_audio_guidance` in the model's options); the adapter reads them when
  a request leaves a field out.
- The estimate uses the same peak as the adapter (`shutter.adapters.magi2.peak_bytes`) with the chunk this Mac's memory
  picks (`chunk_for`: under 24 GB 2048 tokens, under 64 GB 4096, else 8192; `params.chunk` or the model's `chunk`
  option override it). Times are scaled from forward passes measured on an M5 Max and always say "(estimate)".
- The catalog lists `magi2-preview` as a downloadable beta (public Shuttrr build, pinned revision). A build made on
  this Mac can still be used through config.json:
  `"models": {"magi2-preview": {"adapter": "magi2", "dir": "~/.shutter/models/MAGI-2-preview-Shuttrr"}}`.
- `GET /v1/models` rows carry `"audio": true` for it (the Models page says "Video + sound"); a finished job's result has
  `"audio": true`, and the Requests list plays the clip with its sound in a popover.
