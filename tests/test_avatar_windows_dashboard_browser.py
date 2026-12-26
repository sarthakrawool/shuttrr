"""Fixture-only browser acceptance tests for the Shuttrr dashboard (Windows/Avatar parity).

Every test serves the production dashboard (``shutter/server/dashboard.html`` plus its
static assets) from an in-process fake engine on loopback. The fake engine implements the
``/v1`` HTTP surface from in-memory fixtures and records every upload and submission:

* no ``shutter.*`` imports, no model loads or downloads, no real jobs or renders;
* no network beyond the local dashboard under test (asserted on every page);
* base tests drive the existing DOM at ``3276e79``;
* Windows/Avatar parity checks are driven only by the published DOM contract in
  ``tests/fixtures/avatar_windows/ui_contract.py``, derived from the landed UI worker
  dashboard; set ``AVATAR_WINDOWS_DASHBOARD_HTML`` to point the suite at that dashboard
  without modifying the repo copy (static assets default to its sibling ``static/``).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest

playwright_api = pytest.importorskip(
    "playwright.sync_api",
    reason="Playwright for Python is needed for dashboard browser acceptance tests",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
# Test-only override so the same suite can drive the landed UI worker dashboard without
# editing the repo's dashboard. Static assets default to the dashboard's sibling static/.
DASHBOARD = Path(
    os.environ.get("AVATAR_WINDOWS_DASHBOARD_HTML", str(REPO_ROOT / "shutter" / "server" / "dashboard.html"))
).expanduser().resolve()
STATIC_DIR = Path(
    os.environ.get("AVATAR_WINDOWS_STATIC_DIR", str(DASHBOARD.parent / "static"))
).expanduser().resolve()
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "avatar_windows"

AVATAR_MODEL = "longcat-avatar-1.6-8bit"
IMAGE_MODEL = "z-image-turbo"
VIDEO_MODEL = "wan2.1-t2v-1.3b-8bit"
START_PNG = FIXTURE_DIR / "start.png"
VOICE_WAV = FIXTURE_DIR / "voice.wav"
PNG_BYTES = START_PNG.read_bytes()
WAV_BYTES = VOICE_WAV.read_bytes()

AVATAR_PROMPT = "Avatar test: smile at the camera"
IMAGE_PATH = "~/Pictures/start.png"
AUDIO_PATH = "~/Music/voice.wav"


def _load_fixture_module(name: str):
    """Load a test-only helper module from tests/fixtures/avatar_windows without packaging."""
    path = FIXTURE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"avatar_windows_browser_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_fake_engine = _load_fixture_module("fake_engine")
_ui_contract = _load_fixture_module("ui_contract")
FakeEngine = _fake_engine.FakeEngine
selector = _ui_contract.selector


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def wait_until(pred, *, timeout: float = 5.0, message: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if pred():
                return
        except Exception as exc:  # a locator may be mid-rerender; keep polling until timeout
            last_error = exc
        time.sleep(0.02)
    detail = f" (last error: {last_error})" if last_error else ""
    raise AssertionError(f"timed out after {timeout}s waiting for {message}{detail}")


def require_contract(*keys: str) -> list[str]:
    missing = [key for key in keys if selector(key) is None]
    if missing:
        pytest.skip("Waiting for the published Windows dashboard DOM contract: " + ", ".join(missing))
    return [selector(key) for key in keys]


def _is_local_url(url: str, engine: FakeEngine) -> bool:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}" == engine.base_url


def wait_dashboard_ready(page) -> None:
    page.wait_for_function(
        """() => {
            const e = document.querySelector('#engine');
            const s = document.querySelector('#status');
            return e && e.textContent.toLowerCase().includes('live')
                && s && s.textContent.includes('Updating live');
        }"""
    )
    page.wait_for_function("() => document.querySelectorAll('#f-model option').length >= 3")


def load_dashboard(page, engine: FakeEngine) -> None:
    page.goto(engine.base_url + "/", wait_until="domcontentloaded")
    wait_dashboard_ready(page)


def reload_dashboard(page, engine: FakeEngine) -> None:
    page.reload(wait_until="domcontentloaded")
    wait_dashboard_ready(page)


def open_new_request(page) -> None:
    page.locator('button[data-act="new"]').first.click()
    page.locator("#sheet").wait_for(state="visible")


def uses_file_inputs(page) -> bool:
    field = page.locator('input[type="file"][name="image"], #f-image-file').first
    return field.count() > 0


def fill_media_fields(page, engine: FakeEngine, *, image_path: str = IMAGE_PATH,
                      audio_path: str = AUDIO_PATH) -> dict:
    """Fill image/audio with paths on the base form, or upload fixtures on the landed UI."""
    if uses_file_inputs(page):
        # The landed UI has both a hidden file input and a path input sharing name="image";
        # target the file inputs by id to avoid Playwright strict-mode ambiguity.
        image_upload = upload_via_input(page, engine, "#f-image-file", START_PNG)
        audio_upload = upload_via_input(page, engine, "#f-audio-file", VOICE_WAV)
        return {"image": image_upload["id"], "audio": audio_upload["id"]}
    page.fill('input[name="image"]', image_path)
    page.fill('input[name="audio"]', audio_path)
    return {"image": image_path, "audio": audio_path}


def submit_base_form(page, engine: FakeEngine, *, model: str = AVATAR_MODEL, prompt: str = AVATAR_PROMPT,
                     image: str = IMAGE_PATH, audio: str = AUDIO_PATH, seed: str = "42",
                     priority: str = "0") -> str:
    open_new_request(page)
    page.select_option("#f-model", model)
    page.fill('textarea[name="prompt"]', prompt)
    fill_media_fields(page, engine, image_path=image, audio_path=audio)
    seed_field = page.locator('input[name="seed"]')
    if seed_field.count():
        seed_field.fill(seed)
    priority_field = page.locator('input[name="priority"]')
    if priority_field.count():
        priority_field.fill(priority)
    before = len(engine.submits)
    page.click("#submitbtn")
    wait_until(lambda: len(engine.submits) > before, message="POST /v1/jobs from the dashboard")
    page.locator("#sheet").wait_for(state="hidden")
    with engine.lock:
        job_id = engine.job_order[-1]
    page.locator(f'tr[data-job="{job_id}"]').wait_for(state="visible")
    return job_id


def open_contract_new_request(page) -> None:
    page.locator(selector("new-request")).first.click()


def choose_contract_model(page, model_id: str) -> None:
    list_sel = selector("model-list")
    root = page.locator(list_sel).first
    root.wait_for(state="visible")
    tag = root.evaluate("el => el.tagName.toLowerCase()")
    if tag == "select":
        page.select_option(list_sel, model_id)
    elif root.locator("select").count():
        page.select_option(f"{list_sel} select", model_id)
    else:
        option = page.locator(selector("model-option")).filter(has_text=model_id).first
        option.wait_for(state="visible")
        option.click()


def find_media(root, tag: str):
    root.wait_for(state="attached")
    if root.evaluate("el => el.tagName.toLowerCase()") == tag:
        return root
    inner = root.locator(tag).first
    inner.wait_for(state="attached")
    return inner


def media_src(locator) -> str:
    return locator.evaluate(
        """el => {
            if (el.currentSrc) return el.currentSrc;
            if (el.src) return el.src;
            const attr = el.getAttribute('src');
            if (attr) return attr;
            const source = el.querySelector('source');
            return source ? (source.src || source.getAttribute('src') || '') : '';
        }"""
    )


def upload_via_input(page, engine: FakeEngine, input_sel: str, fixture_path: Path) -> dict:
    before = len(engine.upload_order)
    page.set_input_files(input_sel, str(fixture_path))
    wait_until(lambda: len(engine.upload_order) > before, message=f"POST /v1/files for {fixture_path.name}")
    with engine.lock:
        upload_id = engine.upload_order[-1]
        item = engine.uploads[upload_id]
        return {"id": upload_id, "meta": dict(item["meta"]), "content": item["content"]}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def browser():
    with playwright_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True)
        except Exception as exc:  # browser binary missing or cannot start
            pytest.skip(f"Chromium for Playwright is unavailable: {exc}")
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def engine():
    fake = FakeEngine(DASHBOARD, STATIC_DIR, png_bytes=PNG_BYTES, wav_bytes=WAV_BYTES)
    try:
        yield fake
    finally:
        fake.close()


@pytest.fixture
def context(browser):
    ctx = browser.new_context(
        viewport={"width": 1440, "height": 900},
        reduced_motion="reduce",
    )
    try:
        yield ctx
    finally:
        ctx.close()


@pytest.fixture
def page(context, engine):
    requests: list[str] = []
    page_errors: list[str] = []
    context.on("request", lambda req: requests.append(req.url))
    pg = context.new_page()
    pg.set_default_timeout(5000)
    pg.on("pageerror", lambda err: page_errors.append(str(err)))
    try:
        load_dashboard(pg, engine)
        yield pg
    finally:
        external = [
            url for url in requests
            if url.startswith(("http://", "https://")) and not _is_local_url(url, engine)
        ]
        pg.close()
        assert not external, f"dashboard requested external hosts: {external}"
        assert not page_errors, f"dashboard raised uncaught page errors: {page_errors}"


# ---------------------------------------------------------------------------
# base dashboard acceptance (existing DOM at 3276e79)
# ---------------------------------------------------------------------------


def test_dashboard_loads_locally_and_streams_live(page, engine):
    assert page.title() == "Shuttrr · Queue"
    assert "Engine live" in page.locator("#engine").inner_text()
    assert "v0.4.3-test" in page.locator("#engine").inner_text()
    assert "Updating live" in page.locator("#status").inner_text()

    paths = {r["path"] for r in engine.requests}
    assert {"/", "/static/kit/tokens.css", "/static/shutter.css"} <= paths
    assert {"/v1/system", "/v1/models", "/v1/jobs", "/v1/settings", "/v1/catalog", "/v1/events"} <= paths
    assert engine.posted("/v1/jobs") == []
    assert {r["method"] for r in engine.requests} == {"GET"}


def test_avatar_model_selection_submits_expected_job_payload(page, engine):
    open_new_request(page)
    options = page.locator("#f-model option")
    assert options.count() == 3
    values = options.evaluate_all("els => els.map(e => e.value)")
    assert set(values) == {IMAGE_MODEL, VIDEO_MODEL, AVATAR_MODEL}

    avatar_option = page.locator(f'#f-model option[value="{AVATAR_MODEL}"]')
    assert avatar_option.count() == 1
    assert avatar_option.evaluate("el => el.disabled") is False
    page.select_option("#f-model", AVATAR_MODEL)
    assert page.locator("#f-model").input_value() == AVATAR_MODEL

    page.fill('textarea[name="prompt"]', f"  {AVATAR_PROMPT}  ")
    expected_inputs = fill_media_fields(page, engine)
    seed_field = page.locator('input[name="seed"]')
    priority_field = page.locator('input[name="priority"]')
    expected_seed, expected_priority = 42, 0
    if seed_field.count() and priority_field.count():
        seed_field.fill("7")
        priority_field.fill("2")
        expected_seed, expected_priority = 7, 2
    page.click("#submitbtn")

    wait_until(lambda: len(engine.submits) == 1, message="POST /v1/jobs")
    body = engine.last_submit()
    assert body["model"] == AVATAR_MODEL
    assert body["seed"] == expected_seed
    assert body["priority"] == expected_priority
    assert body["client"] == "dashboard"
    assert body["prompt"] == AVATAR_PROMPT
    assert body["inputs"] == expected_inputs
    posts = engine.posted("/v1/jobs")
    assert len(posts) == 1
    assert posts[0]["headers"].get("Content-Type", "").startswith("application/json")

    page.locator("#sheet").wait_for(state="hidden")
    with engine.lock:
        job_id = engine.job_order[-1]
    row = page.locator(f'tr[data-job="{job_id}"]')
    row.wait_for(state="visible")
    assert AVATAR_PROMPT in row.inner_text()
    assert AVATAR_MODEL in row.inner_text()
    assert row.locator(".mac-badge").inner_text().strip().lower() == "queued"


def test_queue_row_tracks_progress_to_done_and_names_the_output(page, engine):
    engine.add_job("job0001", state="queued", model=AVATAR_MODEL, prompt="Avatar shot")
    reload_dashboard(page, engine)

    row = page.locator('tr[data-job="job0001"]')
    row.wait_for(state="visible")
    assert row.locator(".mac-badge").inner_text().strip().lower() == "queued"

    engine.progress("job0001", 0.42, stage="Denoising", eta_s=18)
    wait_until(lambda: row.locator(".sh-pct").inner_text() == "42%", message="42% progress in the queue row")
    assert row.locator(".mac-badge").inner_text().strip().lower() == "running"
    assert "Denoising" in row.inner_text()
    assert row.locator("[data-cancel]").count() == 1

    engine.transition(
        "job0001",
        "done",
        result={"output": "/fake/work/outputs/avatar_result.png", "seconds": 3.2},
    )
    wait_until(lambda: row.locator(".mac-badge").inner_text().strip().lower() == "done",
               message="Done status in the queue row")
    assert "avatar_result.png" in row.inner_text()
    assert row.locator("[data-cancel]").count() == 0
    assert "1 done" in page.locator("#q-sub").inner_text()


def test_failed_job_shows_failure_message_and_sidebar_counter(page, engine):
    job_id = submit_base_form(page, engine)
    row = page.locator(f'tr[data-job="{job_id}"]')

    engine.progress(job_id, 0.10, stage="Encoding")
    wait_until(lambda: row.locator(".mac-badge").inner_text().strip().lower() == "running",
               message="Running status")
    assert row.locator(".sh-pct").inner_text() == "10%"

    failure = "Out of memory while decoding audio"
    engine.transition(job_id, "failed", message=failure)
    wait_until(lambda: row.locator(".mac-badge").inner_text().strip().lower() == "failed",
               message="Failed status")
    assert failure in row.inner_text()
    page.locator("#n-failed-wrap").wait_for(state="visible")
    assert page.locator("#n-failed").inner_text() == "1"
    assert "1 failed" in page.locator("#q-sub").inner_text()


def test_rejected_submission_shows_role_alert_and_recovers(page, engine):
    engine.submit_error = (
        400,
        {
            "error": "Avatar needs 18.0 GB, but only 8.0 GB are free right now",
            "detail": "Avatar needs 18.0 GB, but only 8.0 GB are free right now",
            "code": "insufficient_memory",
        },
    )
    open_new_request(page)
    page.select_option("#f-model", AVATAR_MODEL)
    page.fill('textarea[name="prompt"]', AVATAR_PROMPT)
    # The landed UI requires image + WAV for Avatar before it posts; fill them so the
    # server 400 from POST /v1/jobs is what surfaces in the role=alert hook.
    fill_media_fields(page, engine)
    page.click("#submitbtn")

    err = page.locator("#err")
    wait_until(lambda: "only 8.0 GB are free" in err.inner_text(), message="submission error text")
    assert err.get_attribute("role") == "alert"
    assert page.locator("#sheet").is_visible()
    assert page.locator("#submitbtn").is_enabled()
    assert engine.jobs == {}
    assert len(engine.posted("/v1/jobs")) == 1

    engine.submit_error = None
    before = len(engine.submits)
    page.click("#submitbtn")
    wait_until(lambda: len(engine.submits) > before, message="retry POST /v1/jobs")
    page.locator("#sheet").wait_for(state="hidden")
    with engine.lock:
        job_id = engine.job_order[-1]
    page.locator(f'tr[data-job="{job_id}"]').wait_for(state="visible")
    assert len(engine.submits) == 1
    assert engine.last_submit()["model"] == AVATAR_MODEL


def test_cuda_avatar_submits_media_without_mlx_framing(page, engine):
    model = "longcat-avatar-cuda"
    with engine.lock:
        engine.models = [
            dict(row, id=model, adapter=model, family=model)
            if row["id"] == AVATAR_MODEL else row for row in engine.models
        ]
    reload_dashboard(page, engine)
    open_new_request(page)
    page.select_option("#f-model", model)
    assert page.locator("#f-framing-wrap").is_hidden()
    page.fill('textarea[name="prompt"]', AVATAR_PROMPT)
    inputs = fill_media_fields(page, engine, image_path=IMAGE_PATH, audio_path=AUDIO_PATH)
    page.click("#submitbtn")
    wait_until(lambda: len(engine.submits) == 1, message="CUDA Avatar job payload")
    body = engine.last_submit()
    assert body["model"] == model
    assert body["inputs"] == inputs
    assert "framing" not in body.get("params", {})


def test_missing_model_request_options_and_estimate_do_not_break_the_dashboard(page, engine):
    # The fake engine answers 404 for GET /request-options and POST /estimate unless configured.
    engine.options_response = (404, {"error": "request options are not available"})
    engine.estimate_response = (503, {"error": "estimate is not available"})
    reload_dashboard(page, engine)

    job_id = submit_base_form(page, engine)
    assert engine.last_submit()["model"] == AVATAR_MODEL
    row = page.locator(f'tr[data-job="{job_id}"]')
    assert row.locator(".mac-badge").inner_text().strip().lower() == "queued"
    # The page stays responsive: queue refresh and live status still work.
    engine.transition(job_id, "running", stage="Starting")
    wait_until(lambda: row.locator(".mac-badge").inner_text().strip().lower() == "running",
               message="Running after fallback metadata")


# ---------------------------------------------------------------------------
# Windows/Avatar parity checks, driven only by the published DOM contract
# ---------------------------------------------------------------------------


def test_published_model_list_puts_avatar_first_and_enabled(page):
    require_contract("new-request", "model-list", "model-option")
    open_contract_new_request(page)

    options = page.locator(selector("model-option"))
    wait_until(lambda: options.count() >= 3, message="three model options in the published model list")
    first = options.first
    info = first.evaluate(
        """el => ({
            value: el.value || el.getAttribute('value') || '',
            text: (el.textContent || '').trim(),
            disabled: !!el.disabled || el.getAttribute('aria-disabled') === 'true',
        })"""
    )
    assert AVATAR_MODEL in f"{info['value']} {info['text']}"
    assert info["disabled"] is False
    all_text = " ".join(options.evaluate_all("els => els.map(e => (e.value || '') + ' ' + (e.textContent || ''))"))
    for model_id in (IMAGE_MODEL, VIDEO_MODEL, AVATAR_MODEL):
        assert model_id in all_text


def test_published_image_and_wav_pick_upload_previews_and_submit(page, engine):
    require_contract(
        "new-request", "model-list", "model-option", "image-input", "audio-input",
        "image-preview", "audio-preview", "prompt-input", "submit",
    )
    open_contract_new_request(page)
    choose_contract_model(page, AVATAR_MODEL)
    page.fill(selector("prompt-input"), AVATAR_PROMPT)

    image_upload = upload_via_input(page, engine, selector("image-input"), START_PNG)
    assert image_upload["meta"]["name"] == "start.png"
    assert image_upload["content"] == PNG_BYTES

    audio_upload = upload_via_input(page, engine, selector("audio-input"), VOICE_WAV)
    assert audio_upload["meta"]["name"] == "voice.wav"
    assert audio_upload["content"] == WAV_BYTES

    assert len(engine.posted("/v1/files")) == 2
    assert all(
        r["headers"].get("Content-Type", "").startswith(("multipart/form-data", "image/png", "audio/"))
        for r in engine.posted("/v1/files")
    )

    image_preview = page.locator(selector("image-preview")).first
    image_preview.wait_for(state="attached")
    img = find_media(image_preview, "img")
    wait_until(lambda: bool(media_src(img)), message="image preview src")
    wait_until(lambda: img.evaluate("el => el.complete && el.naturalWidth > 0"), message="decoded image preview")

    audio_preview = page.locator(selector("audio-preview")).first
    audio_preview.wait_for(state="attached")
    audio = find_media(audio_preview, "audio")
    wait_until(lambda: bool(media_src(audio)), message="audio preview src")

    before = len(engine.submits)
    page.locator(selector("submit")).first.click()
    wait_until(lambda: len(engine.submits) > before, message="POST /v1/jobs after uploads")
    body = engine.last_submit()
    assert body["model"] == AVATAR_MODEL
    assert body.get("prompt") == AVATAR_PROMPT
    assert body.get("client") == "dashboard"
    assert body["inputs"]["image"] == image_upload["id"]
    assert body["inputs"]["audio"] == audio_upload["id"]


def test_published_upload_failure_is_shown_in_the_error_hook(page, engine):
    require_contract(
        "new-request", "image-input", "audio-input", "image-status", "audio-status",
        "submit", "error",
    )
    message = "file is larger than max_upload_mb"
    engine.upload_error = (413, {"error": message, "detail": message})
    open_contract_new_request(page)
    page.set_input_files(selector("image-input"), str(START_PNG))

    # Landed UI shows upload failures inline inside the drop zone, with .is-bad on the drop.
    image_status = page.locator(selector("image-status")).first
    playwright_api.expect(image_status).to_be_visible()
    playwright_api.expect(image_status).to_contain_text("larger than max_upload_mb")
    assert page.locator("#image-drop").evaluate("el => el.classList.contains('is-bad')")

    page.set_input_files(selector("audio-input"), str(VOICE_WAV))
    audio_status = page.locator(selector("audio-status")).first
    playwright_api.expect(audio_status).to_be_visible()
    playwright_api.expect(audio_status).to_contain_text("larger than max_upload_mb")

    # Submitting surfaces the same upload error in the sheet-level role=alert hook and
    # posts neither an upload nor a job.
    page.locator(selector("submit")).first.click()
    err = page.locator(selector("error")).first
    playwright_api.expect(err).to_be_visible()
    playwright_api.expect(err).to_contain_text("larger than max_upload_mb")
    assert err.get_attribute("role") == "alert"
    assert engine.uploads == {}
    assert engine.posted("/v1/jobs") == []


def test_published_done_job_fetches_and_shows_output_preview(page, engine):
    require_contract("queue-row", "output-preview")
    engine.add_job(
        "job0001",
        state="done",
        model=AVATAR_MODEL,
        prompt="Finished avatar shot",
        result={"output": "/fake/work/outputs/avatar_result.png", "seconds": 4.2},
    )
    reload_dashboard(page, engine)

    row = page.locator(selector("queue-row")).filter(has_text="job0001").first
    if row.count() == 0:
        row = page.locator(selector("queue-row")).first
    row.wait_for(state="visible")

    preview = page.locator(selector("output-preview")).first
    try:
        preview.wait_for(state="visible", timeout=1500)
    except playwright_api.Error:
        row.click()
        preview.wait_for(state="visible")

    media = preview
    if preview.evaluate("el => el.tagName.toLowerCase()") not in ("img", "video", "audio"):
        media = preview.locator("img, video, audio").first
        media.wait_for(state="attached")
    src = media_src(media)
    assert "/v1/jobs/job0001/output" in src
    # Landed previews use loading="lazy", so bring the media into view before waiting for the GET.
    media.scroll_into_view_if_needed()
    wait_until(
        lambda: any(r["method"] == "GET" and r["path"] == "/v1/jobs/job0001/output" for r in engine.requests),
        message="GET /v1/jobs/job0001/output",
    )


def test_published_failed_job_shows_failure_panel(page, engine):
    require_contract("queue-row", "failure-panel")
    engine.add_job("job0001", state="running", model=AVATAR_MODEL, prompt="Avatar shot", progress=0.2, stage="Decoding")
    reload_dashboard(page, engine)

    row = page.locator(selector("queue-row")).filter(has_text="job0001").first
    if row.count() == 0:
        row = page.locator(selector("queue-row")).first
    row.wait_for(state="visible")

    failure = "Out of memory while decoding audio"
    engine.transition("job0001", "failed", message=failure)

    panel = page.locator(selector("failure-panel")).first
    try:
        panel.wait_for(state="visible", timeout=1500)
    except playwright_api.Error:
        row.click()
        panel.wait_for(state="visible")
    wait_until(
        lambda: "out of memory" in panel.inner_text().lower() or "failed" in panel.inner_text().lower(),
        message="failure text in the failed job panel",
    )
    text = panel.inner_text().lower()
    assert "out of memory" in text or "failed" in text


def test_published_ui_tolerates_missing_model_options_and_estimate(page, engine):
    require_contract(
        "new-request", "model-list", "model-option", "image-input", "audio-input",
        "prompt-input", "submit", "model-options", "options-note", "estimate",
    )
    engine.options_response = (404, {"error": "request options are not available"})
    engine.estimate_response = (503, {"error": "estimate is not available"})
    reload_dashboard(page, engine)

    open_contract_new_request(page)
    choose_contract_model(page, AVATAR_MODEL)
    page.fill(selector("prompt-input"), AVATAR_PROMPT)
    image_upload = upload_via_input(page, engine, selector("image-input"), START_PNG)
    audio_upload = upload_via_input(page, engine, selector("audio-input"), VOICE_WAV)

    # Landed UI hides #f-adv when request-options are unavailable; a generic UI may instead
    # disable its controls. Accept either unavailable state.
    controls = page.locator(selector("model-options")).first
    controls.wait_for(state="attached")
    unavailable = controls.evaluate(
        """el => {
            if (el.hidden || el.closest('[hidden]')) return true;
            const style = getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden') return true;
            if (el.disabled || el.getAttribute('aria-disabled') === 'true') return true;
            return !!el.querySelector(':disabled') || !!el.querySelector('[aria-disabled="true"]');
        }"""
    )
    assert unavailable, "request-options controls must be hidden or disabled when options are unavailable"

    note = page.locator(selector("options-note")).first
    note.wait_for(state="visible")
    assert "unavailable" in note.inner_text().lower()

    estimate = page.locator(selector("estimate")).first
    estimate.wait_for(state="attached")
    text = estimate.inner_text().strip()
    assert not any(ch.isdigit() for ch in text), f"estimate should be unavailable, got {text!r}"

    before = len(engine.submits)
    page.locator(selector("submit")).first.click()
    wait_until(lambda: len(engine.submits) > before, message="POST /v1/jobs with missing metadata")
    body = engine.last_submit()
    assert body["model"] == AVATAR_MODEL
    assert body["inputs"]["image"] == image_upload["id"]
    assert body["inputs"]["audio"] == audio_upload["id"]
