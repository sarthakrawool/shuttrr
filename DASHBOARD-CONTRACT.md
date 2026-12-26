# Dashboard contract (Windows/Mac Avatar workflow)

Landed commit for the dashboard hooks described here: `fc37fbcd1bfd871efad19422e74d2ee38abe1e8f`
(`sarthakrawool/avatar-windows-ui`; previous full-workflow commit `fc508d01f9969cf0308352829654aa6658c6b0a5`).
Dashboard is served at `/`; static assets are unchanged under `/static/...` (no new server routes or
endpoints were added). The page is offline-safe (no external hosts, no `@import`).

Model ids are NOT hardcoded. Avatar detection is `isAvatar(m)`: any of `m.id`, `m.name`, `m.family`,
`m.adapter`, `m.kind`, `m.task`, `m.options.adapter` matching `/longcat|avatar/i`. In real
`GET /v1/models` rows the adapter id lives in `family` (and `options` is the config options object).

## 1. API routes the page calls

Existing routes only (all already in `shutter/server/api.py`):

| Method | Path | Used for |
| --- | --- | --- |
| GET | `/v1/system` | chrome, memory, queue counts |
| GET | `/v1/jobs?limit=100` | queue rows + selected detail (`{jobs: [Job...]}`) |
| GET | `/v1/events?recent=50` | SSE live updates (EventSource; falls back to polling) |
| GET | `/v1/models` | model picker (`{models: [...]}`) |
| GET | `/v1/settings` | engine settings/ladder |
| GET | `/v1/catalog` | model catalog panel |
| POST | `/v1/files` | upload chosen image / WAV (multipart field `"file"`) -> `201 {id, name, content_type, size, sha256, path}`; dashboard uses `id` |
| POST | `/v1/jobs` | submit request (body below) |
| GET | `/v1/models/{id}/request-options` | advanced options (`editable`, `defaults`, `limits`, `sizes`, ...) |
| POST | `/v1/models/{id}/estimate` | debounced estimate (body = option values) |
| GET | `/v1/jobs/{id}/output` | media preview / Open / Download (`<img>`, `<video>`, `<audio>` `src`) |
| POST | `/v1/jobs/{id}/retry` | Retry button; response is the new job (`id` selects it) |
| GET | `/v1/jobs/{id}/log` (`?since=<unix ts>`) | Show log polling: `{id, state, message, error_detail, lines, complete}` |

Non-avatar routes still called by the existing page: `DELETE /v1/jobs/{id}`,
`POST /v1/queue/pause|resume`, `POST /v1/models/{id}/load|unload`, `POST /v1/pool/release`,
`POST /v1/settings`, `GET/POST/DELETE /v1/catalog...`. There are no new endpoints to mock.

Auth: if `?key=` (or saved `localStorage.shutterKey`) is present, `api()` sends
`Authorization: Bearer <key>` and the upload `fetch` does the same; output media URLs add `?key=<key>`.
A fixture without `key` sees plain paths.

### POST `/v1/files` (unchanged)

- Request: `FormData` with field `"file"` and filename.
- Expected 201 JSON: `{"id": "<16 hex or any truthy id>", ...}`. A non-2xx `{error: "..."}` is shown in the
  input card's busy/error line; the submit is blocked until fixed.
- Dashboard puts the returned `id` into `inputs.image` / `inputs.audio` exactly like a path string.

### POST `/v1/jobs` body mapping

```json
{
  "model": "<#f-model value>",
  "seed": 42,
  "priority": 0,
  "client": "dashboard",
  "prompt": "optional, omitted if empty",
  "inputs": {"image": "<upload id or path>", "audio": "<upload id or path>"},
  "width": 0, "height": 0, "frames": 0, "steps": 0, "guidance": 0,
  "params": {"shift": 0, "vae_tile": false, "audio_guidance": 0, "mode": "fast|low_memory", "efficiency": 0.5, "framing": "auto|full|small"}
}
```

- `inputs`/`params` keys are present only when non-empty; top-level option keys
  (`width,height,frames,steps,guidance`) and `params` option keys (`shift,vae_tile,audio_guidance`) are
  sent only when request-options was editable and had those fields.
- MLX Avatar models send `params.framing` (`auto`, `full`, or `small`; default `auto`). The CUDA Avatar adapter selects an upstream resolution bucket and the dashboard omits the MLX framing field.
- `params.mode` is sent only when the user picks Fast or Low memory (`""` = "Use default" sends nothing);
  Low memory also sends `params.efficiency` from `#f-rung`.
- Response can be any 2xx JSON job object; the sheet closes, view switches to queue and the page
  refreshes `/v1/jobs` and `/v1/system`.

### Fallbacks (assertable)

- `GET /v1/models/{id}/request-options` returning HTTP 404/error, `editable:false`, or empty/null
  `defaults` is NOT an error state:
  - `#f-adv` stays hidden, `#f-adv-grid` empty;
  - `#f-opt-note` becomes visible with exact text
    `Options are unavailable for this model/adapter. Default settings will be used.`;
  - `#f-est` gets class `is-off` and `aria-disabled="true"`, `#f-est-big` text `–` (en dash),
    `#f-est-meta` empty;
  - submit still works with plain model/seed/priority/prompt/inputs and any supported framing setting.
- `POST /v1/models/{id}/estimate` error or `seconds:null` leaves `#f-est-big` as `–`; error path sets
  `#f-est-meta` to `Estimate unavailable for this model.`; it never blocks submit.
- Editable options: if any numeric field is blank/non-numeric the estimate panel shows
  `Check the numbers above.` and submit shows `#err` text
  `Check the advanced settings: enter a number for every field.` and opens `#f-adv`.

## 2. Selectors / DOM hooks

No `data-testid` attributes are required; the stable hooks are ids and data attributes below. All
existing ids used by the base page are unchanged.

### Sheet / submission

| Purpose | Selector |
| --- | --- |
| Open sheet | sidebar `button[data-act="new"]` ("New request"), or keyboard `n` / `N` |
| Sheet / form | `#sheet` (hidden attribute toggled), `form#newjob[role=dialog]`, `#sheet-title`, `#sheet-sub` |
| Model select | `select#f-model[name=model]`; Avatar optgroup is first: `#f-model optgroup[label="Avatar"]`, avatar options have `option[data-avatar="1"]` and text `<id> · Avatar`; other group `optgroup[label="Other models"]` |
| Framing (MLX Avatar) | `#f-framing-wrap`, `select#f-framing` values `auto`, `full`, `small` |
| Prompt | `textarea#f-prompt` |
| Image picker input | `input[type=file]#f-image-file[name=image]` (class `sh-file`, visually clipped; `setInputFiles` or `#pick-image` works); `accept="image/png,image/jpeg,image/webp,image/gif,image/bmp"` |
| Image drop card | `#image-drop` (classes `is-over` on drag, `is-bad` on error), `#pick-image[data-pick=image]`, `#clear-image[data-clear=image]`, `#image-name`, `#image-prev` (contains preview `<img alt="Selected image preview">`), `#image-or`, `#image-busy` |
| Image path alternative | `input#f-image[name=image]` inside `#image-drop` (placeholder `~/Pictures/start.png` on Mac, `C:\Users\you\Pictures\start.png` on Windows); hidden/disabled while a picked file is active |
| Audio picker input | `input[type=file]#f-audio-file[name=audio]`; `accept=".wav,audio/wav,audio/x-wav,audio/wave"` |
| Audio drop card | `#audio-drop`, `#pick-audio[data-pick=audio]`, `#clear-audio[data-clear=audio]`, `#audio-name`, `#audio-prev` (contains preview `<audio controls preload="metadata">`), `#audio-or`, `#audio-busy` |
| Audio path alternative | `input#f-audio[name=audio]` (placeholder `~/Music/voice.wav` on Mac, `C:\Users\you\Music\voice.wav` on Windows) |
| Required markers | `#req-image`, `#req-audio` (unhidden only for Avatar models) |
| Mode / memory / seed / priority | `#f-mode [data-jmode]`, `#f-rung`, `#f-seed`, `#f-priority` |
| Advanced options | `details#f-adv` with `summary`, fields in `#f-adv-grid` using `[data-opt="width|height|frames|steps|guidance|shift|vae_tile|audio_guidance"]`, size select `#f-opt-size` |
| Unavailable options note | `#f-opt-note` |
| Estimate | `#f-est` (`aria-live="polite"`), `#f-est-big`, `#f-est-meta`, `#f-est-warn`, `#f-est-issues`; issue fix buttons `button[data-fix-field][data-fix-val]` |
| Form error | `#err[role=alert]` |
| Submit / Cancel | `button#submitbtn[type=submit]` (label `Add to queue`), `button[data-act="close"]` |

### Queue / status / selection

| Purpose | Selector |
| --- | --- |
| Queue table | `#q-table table`; rows `tr[data-job="<id>"]` with `data-state="<queued|waiting_memory|running|done|failed|cancelled>"` and `data-progress="0..100"`; selected row has class `is-selected` |
| State label | inside row `.sh-status .mac-badge` (or `.sh-badge`) text is `Queued`, `Waiting`, `Running`, `Done`, `Failed`, or `Cancelled` |
| Progress | running/partial rows: `.sh-prog > i` width + `.sh-pct` text `NN%` |
| Cancel (live only) | `button[data-cancel="<id>"]` |
| Queue subtitle/counts | `#q-sub` (e.g. `1 running · 2 done`), `#q-mem`, `#q-banner` |
| Status bar | `#status` (selected job summary, or request count + live/polling state) |
| Empty state | `#q-table .sh-empty` with button `[data-act="new"]` |
| Views | `[data-panel="queue|models|memory|settings"]`, nav `.mac-nav[data-view]` |

### Selected request / output preview

Click a `tr[data-job]` (or `Enter` on focused row) to select; `#q-detail` holds it. Selected detail
re-renders when state/message/output/result changes.

| Purpose | Selector |
| --- | --- |
| Detail container | `#q-detail .sh-detail` ("Selected request") |
| Output preview media | `#q-detail [data-preview="output"]` — `<img data-preview="output" src="/v1/jobs/<id>/output">`, `<video data-preview="output" controls preload="metadata" src=...>`, or `<audio data-preview="output" controls preload="metadata" src=...>` by output extension (image png/jpg/jpeg/webp/gif/bmp, video mp4/m4v/mov/webm, audio wav/mp3/flac/m4a/ogg/aac) |
| Open / Download | links inside `#q-detail .sh-outprev__row` with text `Open` and `Download`, `href` = `/v1/jobs/<id>/output` (+ `?key=` if key set) |
| Copy path | `button[data-copypath="<raw output path>"]`; label becomes `Copied` briefly |
| Output path text | `#q-detail .sh-outprev__path` |
| Retry | `button[data-retry="<id>"]` shown for non-live states (`done`, `failed`, `cancelled`), hidden while queued/waiting_memory/running |
| Log toggle | `button[data-logtoggle="<id>"]` text `Show log` / `Hide log`, `aria-expanded` |
| Log panel | `#joblog` (outside `#q-detail`, sibling after it); lines `.sh-log__line`, timestamp `.sh-log__ts`; hidden when closed or when selection changes |

### Windows / Mac platform hooks

- `[data-mod]` elements show `⌘` on Mac and `Ctrl` on Windows (user agent `/Windows/i`).
- `#sheet-sub` text: Mac `Queued requests start when memory allows. Paths are files on this Mac.`;
  Windows `Queued requests start when memory allows. Pick files or enter paths on this PC; uploads are copied to the engine.`
- Input path placeholders swap to `C:\Users\you\Pictures\start.png` / `C:\Users\you\Music\voice.wav` on Windows.
- `base(p)` splits on both `/` and `\`.

## 3. Behaviour notes for tests

- **Model ordering / selection**: after `GET /v1/models`, `#f-model.innerHTML` is
  `<optgroup label="Avatar">...</optgroup><optgroup label="Other models">...</optgroup>` (each group only
  if non-empty), so Avatar entries come first regardless of API order. Options are disabled only when
  `m.error` is truthy; unavailable options show ` (unavailable)`, not-installed show ` (not installed)`.
  On open, if no explicit model was passed, the selected value is the preferred model: installed avatar
  (non-`dummy`) > installed non-dummy > any avatar > any non-dummy > first usable model. A fixture with
  `longcat-avatar-1.6-8bit` (installed) will therefore show it first in the Avatar group and selected.
  The same logic works for a fixture whose adapter/id is `longcat-avatar-cuda` (put `family` or `id`
  matching `/longcat|avatar/i`).
- **Avatar detection drives inputs**: selecting an Avatar model shows required markers
  `#req-image`/`#req-audio` and enables media checks. MLX Avatar also shows `#f-framing-wrap`.
- **Client validation** (`#err[role=alert]` text, synchronous before any network call):
  - missing model -> `Pick a model first.`
  - non-integer seed/priority -> `Seed and priority must be whole numbers.`
  - Avatar without image -> `Avatar needs a portrait image.`
  - Avatar without audio -> `Avatar needs a WAV audio clip.`
  - bad file type -> `Use a PNG, JPG, WebP, GIF or BMP image.` or `Use a WAV audio file (.wav).`
  - empty file -> `That file is empty.`
- **File selection / upload**: choosing or dropping a file validates it, shows `#<kind>-name`
  (`name · size`), shows `#<kind>-prev` preview, hides the path input and starts `POST /v1/files`
  immediately. `#<kind>-busy` reads `Uploading…` while in flight, then `Uploaded · ready to add` (or the
  error text with `.is-bad` on the card). `#clear-<kind>` clears the file and restores path entry.
  Typing a path clears any picked file. `#newjob` submit is prevented and handled by `submitJob()`;
  `#submitbtn` is disabled while submitting, and shows `Uploading…` while waiting on pending uploads.
  Submit waits for pending upload promises, then requires a non-empty upload id; failure stays in `#err`
  and re-enables the button.
- **Submit success**: prompt and framing reset, picked inputs/state cleared, sheet closes (`#sheet` hidden),
  view switches to queue, job selection clears, queue refreshes.
- **Options**: editable request-options render `#f-adv` with the fields listed above; `frames` is hidden
  when `fixed_frames != null` or `limits.frames_rule === "fixed"` or `limits.fixed_frames != null`. The
  size select `#f-opt-size` appears only when `sizes` is non-empty and both width+height are editable;
  choosing a size fills width/height. Estimate is requested on option load, on grid input (300 ms
  debounce), size/checkbox change (150 ms), and fix-button click (immediate).
- **Estimate rendering**: `#f-est-big` uses `label` when present else `dur(seconds)` (`NN s` under 90 s,
  else `N min`), or `–` when absent. `#f-est-meta` joins `Measured on this Mac` (if `measured`), `basis`,
  and `Peak memory about <size>` (if `peak_bytes > 0`). Warnings join `fit.reason` + `warnings`.
  Each `issues[]` renders `.sh-issue` with `message` and optional fix button labelled `Use <fix>`.
- **Output**: previews render only when the selected job's `state === "done"` and
  `result.output || request.output` is non-empty. `Open`/`Download` links always use
  `/v1/jobs/<id>/output` (not the raw path). Without a previewable extension, only the links and path
  show. Opening/Downloading is fixture-served by intercepting that route; no extra request is made for
  the path text.
- **Retry**: clicking `[data-retry]` disables the button (`Retrying…`), POSTs `/v1/jobs/<id>/retry`, selects
  the returned `id`, clears log state and refreshes; on error the button re-enables and `#status` shows
  the error message.
- **Log**: opening `[data-logtoggle]` unhides `#joblog` and immediately GETs `/v1/jobs/<id>/log` (no
  `since` first); subsequent polls every 2 s send `?since=<last line ts>` while the returned `state` is
  queued/waiting_memory/running. `lines` are appended (deduplicated by `ts > lastTs`), `error_detail`
  is shown with an `Error` label. Closing the panel stops polling and hides `#joblog`. Selecting another
  job resets the log.
- **Auto-refresh**: SSE `/v1/events` drives live updates; if EventSource fails, polling `GET /v1/jobs`
  every 3 s (plus a 15 s safety refresh). Fixtures should stub `/v1/events` (or let it fail and tolerate
  polling) so queue changes propagate.

## 4. Minimal fixture shapes the page reads

- `GET /v1/models` -> `{"models": [{"id": "longcat-avatar-1.6-8bit", "name": "...", "family": "longcat-avatar", "kind": "video", "task": "avatar", "installed": true, "error": null, "options": {}, "state": "not_loaded", ...}]}`
- `GET /v1/jobs?limit=100` -> `{"jobs": [Job...]}` where `Job` has `id`, `state`, `request`
  (`{model, prompt, priority, inputs, params, output, seed}`), `progress` (0..1), `stage`, `message`,
  `created_at`, `started_at`, `finished_at`, `eta_s`, `result` (`{output, peak_bytes, ...}`) — the shape
  from `Job.to_dict()`.
- `GET /v1/system` -> at least `version`, `memory` (`total`, `free`, ...), `pool` (`entries`), `queue`
  (`running`, `queued`, `waiting_memory`, `done`, `failed`, `paused`), `guard`, `gpu_lock` (see
  `tests/test_api.py::test_system_shape`).
- `GET /v1/settings` -> `{mode, efficiency, rung, ladder, measured_for}` (as served by `api.py`).

## 5. Relationship to the tests-worker proposal

Honored in commit `fc37fbc`:
- `#f-model` Avatar-first ordering + enabled options (only `error` options disabled);
- `input[type=file][name=image]` (`#f-image-file`) and `input[type=file][name=audio]` (`#f-audio-file`);
- submit button `#submitbtn`, errors in `#err[role=alert]`;
- rows `tr[data-job]` with state/progress (`data-state`, `data-progress`, `.sh-pct`);
- preview media `img`/`audio`/`video` with `data-preview="output"` from `GET /v1/jobs/{id}/output`.

Deviations from the proposal to align to:
- Image file input `accept` is the explicit list `image/png,image/jpeg,image/webp,image/gif,image/bmp`
  (not literal `image/*`); audio is `.wav,audio/wav,audio/x-wav,audio/wave`.
- Input path fields also use `name="image"` / `name="audio"`; select file inputs by
  `input[type=file][name=image]` or `#f-image-file` / `#f-audio-file`.
- Output preview media elements live inside `#q-detail .sh-outprev`; input previews use
  `#image-prev img` / `#audio-prev audio` (no `data-preview` attribute).
- Model ordering is represented by optgroups (`Avatar` first, then `Other models`) and the selected
  value, not by a single flat list; avatar options carry `data-avatar="1"`.
