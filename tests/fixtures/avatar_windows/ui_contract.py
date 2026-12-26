"""Published DOM contract for the Windows Shuttrr Avatar dashboard.

Selectors below are derived from the landed production dashboard in the UI worker's
worktree (``../avatar-windows-ui/shutter/server/dashboard.html``): commit
``fc508d01f9969cf0308352829654aa6658c6b0a5`` plus its follow-up fixture-hook commit
``fc37fbcd1bfd871efad19422e74d2ee38abe1e8f`` (only added file-input ``name`` attrs,
``data-avatar``, ``data-state``/``data-progress`` and ``data-preview="output"`` on top of
``fc508d0``). The worktree HEAD is the final authority; where a selector is a union it
also matches plain ``fc508d0``. Tests read selectors from CONTRACT only, never guess hooks.

Landed contract map (key -> complete CSS selector):

* ``new-request``    toolbar "New request" button (``button[data-act="new"]``)
* ``model-list``     the model ``<select id="f-model">``; its options are grouped into
                     ``<optgroup label="Avatar">`` first, then ``<optgroup label="Other models">``
* ``model-option``   options inside ``#f-model``; Avatar entries carry ``data-avatar="1"``
* ``image-input``    hidden ``<input type=file id="f-image-file" name="image">`` (the visible
                     path field is a second ``input[name="image"]``, ``#f-image``, so the
                     contract targets the file input by id to avoid ambiguity)
* ``audio-input``    hidden ``<input type=file id="f-audio-file" name="audio">``
* ``image-preview``  ``#image-prev`` drop-zone container; JS appends an ``<img>`` blob preview
* ``audio-preview``  ``#audio-prev`` drop-zone container; JS appends an ``<audio controls>``
* ``prompt-input``   ``<textarea id="f-prompt" name="prompt">``
* ``submit``         ``#submitbtn`` "Add to queue"
* ``error``          ``#err[role="alert"]`` (sheet-level validation and submit errors)
* ``image-status``   ``#image-busy`` inline upload status/error for the image picker
* ``audio-status``   ``#audio-busy`` inline upload status/error for the WAV picker
* ``queue-row``      ``tr[data-job]`` queue row (landed also sets data-state/data-progress)
* ``job-status``     the status badge (``.mac-badge``) inside a queue row
* ``output-preview`` ``[data-preview="output"]`` (fc37fbc hook) with a ``.sh-outprev`` media
                     fallback so the selector also matches plain fc508d0; media is
                     ``<img>/<video>/<audio>`` fed from ``GET /v1/jobs/{id}/output``
* ``failure-panel``  failed queue row (``tr[data-job][data-state="failed"]``; the
                     ``:has(.mac-badge--trash)`` fallback matches plain fc508d0). No dedicated
                     job failure panel landed: a failed job shows the Failed badge and its
                     message in the queue row (plus selected detail, status bar, job log).
                     ``.sh-fail`` in the page is only the Models view's model-load failure.
* ``model-options``  ``#f-adv`` advanced-settings ``<details>`` holding ``#f-adv-grid``
* ``options-note``   ``#f-opt-note`` fallback note shown when options are unavailable
* ``estimate``       ``#f-est`` estimate panel; when options are unavailable it gets
                     ``.is-off`` and ``aria-disabled="true"`` and ``#f-est-big`` stays "–"

Deviations from the earlier proposed hook set, aligned in the tests:

* ``#f-model``, ``#submitbtn``, ``#err[role=alert]``, ``[name=image]``/``[name=audio]`` file
  inputs, upload ids in ``inputs.image``/``inputs.audio`` and ``tr[data-job]`` rows did land.
  The file inputs are hidden ``.sh-file`` inputs with ids ``#f-image-file``/``#f-audio-file``
  and the previews live in ``#image-prev``/``#audio-prev`` (preview elements themselves are
  created by JS), so the contract uses those actual containers/ids.
* Upload failures do not go straight into ``#err``: the landed UI shows them inline in the
  drop zone (``#image-busy``/``#audio-busy`` with ``.is-bad`` on the drop) and surfaces the
  same message in ``#err[role=alert]`` when the sheet is submitted. The upload-failure test
  asserts both regions.
* Missing request-options render as a hidden ``#f-adv`` (not disabled option inputs), a
  visible ``#f-opt-note`` and an ``aria-disabled="true"`` ``#f-est``. The fallback test reads
  those landed states through ``model-options``, ``options-note`` and ``estimate``.
* Ordering: the landed UI sorts Avatar models first in the picker (regardless of API order)
  and the Avatar model is selectable/enabled; covered by the model-list test.
"""

from __future__ import annotations

# Key -> complete CSS selector, derived from the landed dashboard DOM (see module
# docstring). Run the gated tests against that dashboard with
# AVATAR_WINDOWS_DASHBOARD_HTML=../avatar-windows-ui/shutter/server/dashboard.html.
CONTRACT: dict[str, str] = {
    "new-request": 'button[data-act="new"]',
    "model-list": "#f-model",
    "model-option": "#f-model option",
    "image-input": "#f-image-file",
    "audio-input": "#f-audio-file",
    "image-preview": "#image-prev",
    "audio-preview": "#audio-prev",
    "prompt-input": "#f-prompt",
    "submit": "#submitbtn",
    "error": "#err",
    "image-status": "#image-busy",
    "audio-status": "#audio-busy",
    "queue-row": "tr[data-job]",
    "job-status": "tr[data-job] .mac-badge",
    "output-preview": '[data-preview="output"], .sh-outprev img, .sh-outprev audio, .sh-outprev video',
    "failure-panel": 'tr[data-job][data-state="failed"], tr[data-job]:has(.mac-badge--trash)',
    "model-options": "#f-adv",
    "options-note": "#f-opt-note",
    "estimate": "#f-est",
}


def from_testids(mapping: dict[str, str]) -> dict[str, str]:
    """Build CONTRACT selectors from a published key -> data-testid attribute mapping."""
    return {key: f'[data-testid="{value}"]' for key, value in mapping.items()}


def selector(key: str) -> str | None:
    """Return the published CSS selector for a contract key, or None if unpublished."""
    value = CONTRACT.get(key)
    return value or None
