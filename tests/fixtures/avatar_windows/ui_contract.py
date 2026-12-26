"""Published DOM contract for the Windows Shuttrr Avatar dashboard.

The Windows dashboard UI worker owns the production DOM and publishes its contract
(route, selectors, data-testid list, behaviour notes). Tests that cover new Windows-parity
flows read their selectors from CONTRACT only; nothing here guesses a hook. When the
contract is relayed, populate CONTRACT with complete CSS selectors (for a data-testid hook
use ``from_testids``) without changing the test bodies.
"""

from __future__ import annotations

# Key -> complete CSS selector. Pending publication by the avatar-windows-ui worker.
CONTRACT: dict[str, str] = {}

# Working hook set agreed with the coordinator, pending the UI worker's published list:
#   "model-list"       container/select listing models, Avatar model first and enabled
#   "model-option"     one selectable model entry (value or text is the model id)
#   "new-request"      control that opens the new request form
#   "image-input"      <input type=file> accepting an image
#   "audio-input"      <input type=file> accepting a WAV
#   "image-preview"    preview of the picked still (img or container holding an img)
#   "audio-preview"    preview of the picked WAV (audio or container holding an audio)
#   "prompt-input"     prompt field
#   "submit"           submit button
#   "error"            visible submission/upload failure region (role=alert)
#   "queue-row"        job row in the queue (e.g. tr[data-job])
#   "job-status"       status badge/text inside a queue row
#   "output-preview"   generated asset preview (img/audio/video) fed by GET /v1/jobs/{id}/output
#   "failure-panel"    failure UI for a failed job / failed upload
# Optional hooks (asserted only if the published contract provides them):
#   "model-options"    request-options controls (expect disabled/readonly when unavailable)
#   "estimate"         estimate readout (expect a disabled/blank state when unavailable)


def from_testids(mapping: dict[str, str]) -> dict[str, str]:
    """Build CONTRACT selectors from a published key -> data-testid attribute mapping."""
    return {key: f'[data-testid="{value}"]' for key, value in mapping.items()}


def selector(key: str) -> str | None:
    """Return the published CSS selector for a contract key, or None if unpublished."""
    value = CONTRACT.get(key)
    return value or None
