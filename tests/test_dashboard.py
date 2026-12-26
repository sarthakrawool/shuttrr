"""The dashboard page and its static assets: served, offline, and wired to real API routes."""

import hashlib
import os
import re

import pytest
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from shutter.core.config import Config
from shutter.core.engine import Engine
from shutter.core.memory import FakeProbe
from shutter.server.api import DASHBOARD, STATIC, create_app

PAGE = DASHBOARD.read_text(encoding="utf-8")
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
WAV = (b"RIFF" + (36).to_bytes(4, "little") + b"WAVE" + b"fmt " + (16).to_bytes(4, "little")
       + b"\x01\x00\x01\x00" + (8000).to_bytes(4, "little") + (8000).to_bytes(4, "little")
       + b"\x01\x00\x08\x00" + b"data" + (0).to_bytes(4, "little"))


@pytest.fixture
def app(tmp_path):
    cfg = Config(home=str(tmp_path / "home"), memory_poll_s=0.01, busy_process_pattern=None)
    eng = Engine(cfg, probe=FakeProbe(), protected=[], watch_interval_s=0, sample_interval_s=0.01)
    return create_app(eng)


@pytest.fixture
def client(app):
    return TestClient(app)


def linked_assets():
    return re.findall(r'(?:href|src)="(/static/[^"]+)"', PAGE)


def css_urls(css: str):
    return [u for u in re.findall(r'url\(\s*["\']?([^"\')]+)["\']?\s*\)', css) if not u.startswith("data:")]


def test_page_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "mac-sidebar" in r.text and "/v1/events" in r.text


def test_linked_stylesheets_served_as_css(client):
    assets = linked_assets()
    assert {"/static/kit/tokens.css", "/static/kit/base.css", "/static/kit/macui.css", "/static/shutter.css"} <= set(assets)
    for path in assets:
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers["content-type"].startswith("text/css"), path


def test_fonts_the_page_uses_are_served(client):
    for name in ("Inter-Variable.woff2", "GeistMono-Variable.woff2"):
        r = client.get(f"/static/fonts/{name}")
        assert r.status_code == 200
        assert r.headers["content-type"] == "font/woff2"
        assert r.content[:4] == b"wOF2"


def test_missing_static_file_is_404(client):
    assert client.get("/static/nope.css").status_code == 404


def test_static_needs_no_api_key_but_api_does(tmp_path):
    cfg = Config(home=str(tmp_path / "home"), memory_poll_s=0.01, busy_process_pattern=None)
    eng = Engine(cfg, probe=FakeProbe(), protected=[], watch_interval_s=0, sample_interval_s=0.01)
    c = TestClient(create_app(eng, api_key="s3cret"), client=("10.0.0.5", 5000))
    assert c.get("/static/shutter.css").status_code == 200
    assert c.get("/v1/system").status_code == 401


def test_no_external_hosts():
    texts = {"dashboard.html": PAGE}
    for p in STATIC.rglob("*.css"):
        texts[str(p.relative_to(STATIC))] = p.read_text(encoding="utf-8")
    for name, text in texts.items():
        # strip SVG namespace URIs inside data: icons; they are identifiers, never fetched
        cleaned = text.replace("http://www.w3.org/2000/svg", "")
        assert not re.search(r"(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}", cleaned, re.I), name
        assert "@import" not in cleaned, name


def test_css_urls_the_page_needs_resolve(client):
    # Every font face that the page can actually use must exist (tokens.css also declares unused faces).
    css = client.get("/static/kit/tokens.css").text
    used = [u for u in css_urls(css) if "Inter" in u or "GeistMono" in u]
    assert used
    for u in used:
        assert client.get("/static/kit/" + u).status_code == 200, u


def test_every_api_path_the_page_calls_exists(app):
    calls = set(re.findall(r'api\("(GET|POST|DELETE)",\s*"(/v1/[^"?]*)', PAGE))
    calls |= {("GET", m) for m in re.findall(r'EventSource\("(/v1/[^"?]+)', PAGE)}
    # the job cancel call builds its path: "/v1/jobs/" + id
    if re.search(r'api\("DELETE",\s*"/v1/jobs/"\s*\+', PAGE):
        calls.add(("DELETE", "/v1/jobs/{job_id}"))
    # pause/resume chooses the path with a ternary
    calls |= {("POST", p) for p in re.findall(r'"(/v1/queue/(?:pause|resume))"', PAGE)}
    # model Load / Unload build their path: "/v1/models/" + id + ("/load" or "/unload")
    if re.search(r'api\("POST",\s*"/v1/models/"\s*\+', PAGE):
        calls |= {("POST", "/v1/models/{model_id}/load"), ("POST", "/v1/models/{model_id}/unload")}
    calls = {(m, p.rstrip("/")) for m, p in calls
             if (p.rstrip("/") != "/v1/jobs" or m != "DELETE") and (p.rstrip("/") != "/v1/models" or m != "POST")}

    routes = {}
    for r in app.routes:
        if isinstance(r, Route):
            routes.setdefault(r.path, set()).update(r.methods or {"GET"})
    assert any(isinstance(r, Mount) and r.path == "/static" for r in app.routes)

    expected = {("GET", "/v1/system"), ("GET", "/v1/jobs"), ("POST", "/v1/jobs"), ("GET", "/v1/models"),
                ("DELETE", "/v1/jobs/{job_id}"), ("POST", "/v1/queue/pause"), ("POST", "/v1/queue/resume"),
                ("POST", "/v1/pool/release"), ("GET", "/v1/events"),
                ("GET", "/v1/settings"), ("POST", "/v1/settings"),
                ("POST", "/v1/models/{model_id}/load"), ("POST", "/v1/models/{model_id}/unload")}
    assert expected <= calls, expected - calls
    for method, path in calls:
        assert path in routes, path
        assert method in routes[path], (method, path)


def test_workflow_path_helpers_target_real_routes(app):
    helpers = [
        ('function uploadsPath() { return "/v1/files"; }', "POST", "/v1/files",
         'fetch(uploadsPath(), { method: "POST"'),
        ('function modelOptionsPath(id) { return "/v1/models/" + encodeURIComponent(id) + "/request-options"; }',
         "GET", "/v1/models/{model_id}/request-options", 'api("GET", modelOptionsPath(id))'),
        ('function modelEstimatePath(id) { return "/v1/models/" + encodeURIComponent(id) + "/estimate"; }',
         "POST", "/v1/models/{model_id}/estimate", 'api("POST", modelEstimatePath(id)'),
        ('function jobOutputPath(id) { return "/v1/jobs/" + encodeURIComponent(id) + "/output"; }',
         "GET", "/v1/jobs/{job_id}/output", 'withKey(jobOutputPath(j.id))'),
        ('function jobRetryPath(id) { return "/v1/jobs/" + encodeURIComponent(id) + "/retry"; }',
         "POST", "/v1/jobs/{job_id}/retry", 'api("POST", jobRetryPath(d.retry), {})'),
        ('function jobLogPath(id) { return "/v1/jobs/" + encodeURIComponent(id) + "/log"; }',
         "GET", "/v1/jobs/{job_id}/log", 'api("GET", jobLogPath(id) + q)'),
    ]
    routes = {r.path: r.methods or {"GET"} for r in app.routes if isinstance(r, Route)}
    for definition, method, route, call in helpers:
        assert definition in PAGE, definition
        assert call in PAGE, call
        assert route in routes, route
        assert method in routes[route], (method, route)


def test_avatar_and_windows_workflow_controls_are_present():
    # model picker: Avatar group first; detection follows the adapter/id without hardcoding one model id
    assert 'group("Avatar", av)' in PAGE and 'group("Other models", other)' in PAGE
    assert "function isAvatar(m)" in PAGE and "/longcat|avatar/i" in PAGE
    assert "options && m.options.adapter" in PAGE
    assert "modelOptionHtml" in PAGE and "modelOptionHtml(m)" in PAGE
    # image + WAV inputs: <input type=file>, drop zones, previews, upload to POST /v1/files and inputs ids
    for marker in (
        'id="image-drop"', 'id="audio-drop"', 'id="image-prev"', 'id="audio-prev"',
        'id="f-image-file"', 'id="f-audio-file"',
        'type="file" id="f-image-file" name="image"',
        'type="file" id="f-audio-file" name="audio"',
        'data-avatar="1"', 'data-state="', 'data-progress="',
        'accept="image/png,image/jpeg,image/webp,image/gif,image/bmp"',
        'accept=".wav,audio/wav,audio/x-wav,audio/wave"',
        'new FormData()', 'fd.append("file", st.file, st.name || st.file.name)',
        'fetch(uploadsPath(), { method: "POST", headers: h, body: fd })',
        'inputs[k] = v', 'body.inputs = inputs',
        'document.createElement("img")', 'document.createElement("audio")',
        'dragover', 'drop',
    ):
        assert marker in PAGE, marker
    # Avatar framing, required markers/errors, and the job body mapping
    for marker in (
        'id="f-framing-wrap"', 'name="framing"', 'id="f-framing"',
        '<option value="auto">Auto</option>', '<option value="full">Full</option>',
        '<option value="small">Small</option>', 'id="req-image"', 'id="req-audio"',
        'Avatar needs a portrait image.', 'Avatar needs a WAV audio clip.',
        'Seed and priority must be whole numbers.', 'params.framing = fr',
        'body[k] = vals[k]', 'params[k] = vals[k]',
    ):
        assert marker in PAGE, marker
    # request options, fallback note, estimate panel and fix buttons
    for marker in (
        'id="f-adv"', 'id="f-adv-grid"', 'id="f-opt-note"', 'id="f-est"', 'id="f-est-big"',
        'Options are unavailable for this model/adapter. Default settings will be used.',
        'Estimate unavailable for this model.', 'Check the numbers above.',
        'data-fix-field="', 'data-fix-val="', 'data-opt="', 'f-opt-size',
        'optState.editable = false', 'd.editable === false',
        'api("GET", modelOptionsPath(id))', 'api("POST", modelEstimatePath(id), parsed.values)',
        'scheduleEstimate(', 'syncSizeSelect()',
    ):
        assert marker in PAGE, marker
    # output preview/playback, open/download/copy path, retry and log polling
    for marker in (
        'data-copypath="', 'sh-outprev__path', 'sh-outprev__row',
        '<video data-preview="output" controls preload="metadata" src="',
        '<audio data-preview="output" controls preload="metadata" src="',
        '<img data-preview="output" src="', '>Open</a>', '>Download</a>', '>Copy path</button>',
        'data-retry="', 'data-logtoggle="', 'id="joblog"',
        'jobLogPath(id) + q', '?since=', 'error_detail', 'jobRetryPath(d.retry)',
        'jobOutputPath(j.id)', 'withKey(jobOutputPath(j.id))',
    ):
        assert marker in PAGE, marker
    # Windows-aware modifier key, paths/placeholders, sheet copy, Mac markup preserved
    assert 'var WIN = /Windows/i.test(navigator.userAgent || "");' in PAGE
    assert 'applyPlatform();' in PAGE and 'document.querySelectorAll("[data-mod]")' in PAGE
    assert 'data-mod' in PAGE and "⌘" in PAGE
    assert 'C:\\\\Users\\\\you\\\\Pictures\\\\start.png' in PAGE
    assert 'C:\\\\Users\\\\you\\\\Music\\\\voice.wav' in PAGE
    assert 'Pick files or enter paths on this PC; uploads are copied to the engine.' in PAGE
    assert 'Paths are files on this Mac.' in PAGE


@pytest.mark.parametrize("model_id,adapter", [
    ("longcat-avatar-1.6-8bit", None),
    ("longcat-avatar-cuda", "longcat-avatar-cuda"),
])
def test_avatar_request_options_and_estimate_fallback(tmp_path, model_id, adapter):
    # Avatar adapters (Mac MLX and Windows CUDA) may not implement request-options: serve an
    # editable:false shape and an empty estimate instead of failing, so the sheet uses defaults.
    cfg = Config(home=str(tmp_path / "home"), memory_poll_s=0.01, busy_process_pattern=None)
    if adapter:
        cfg.models[model_id] = {"adapter": adapter, "dir": str(tmp_path / "missing")}
    eng = Engine(cfg, probe=FakeProbe(), protected=[], watch_interval_s=0, sample_interval_s=0.01)
    c = TestClient(create_app(eng))
    r = c.get(f"/v1/models/{model_id}/request-options")
    assert r.status_code == 200
    d = r.json()
    assert d["editable"] is False
    assert d["defaults"] == {} and d["sizes"] == [] and d["limits"] == {}
    assert d["estimate"] is None
    e = c.post(f"/v1/models/{model_id}/estimate", json={})
    assert e.status_code == 200
    assert e.json()["seconds"] is None and e.json()["fit"]["level"] == "unknown"


@pytest.mark.parametrize("filename,mime,data", [
    ("portrait.png", "image/png", PNG),
    ("voice.wav", "audio/wav", WAV),
])
def test_upload_endpoint_stores_image_and_wav(client, tmp_path, filename, mime, data):
    # POST /v1/files (field name "file") returns the upload id the dashboard puts in inputs.image/audio.
    r = client.post("/v1/files", files={"file": (filename, data, mime)})
    assert r.status_code == 201, r.text
    info = r.json()
    assert re.fullmatch(r"[0-9a-f]{16}", info["id"])
    assert info["name"] == filename and info["content_type"] == mime
    assert info["size"] == len(data) and info["sha256"] == hashlib.sha256(data).hexdigest()
    assert os.path.isfile(info["path"])
    assert str(info["path"]).startswith(str(tmp_path))
    with open(info["path"], "rb") as f:
        assert f.read() == data


def test_mode_control_is_accessible_and_static():
    # the slider is a real ARIA slider that names the rung, and the segmented switch is a radiogroup
    assert 'role="slider"' in PAGE and "aria-valuetext" in PAGE and 'id="mode-seg" role="radiogroup"' in PAGE
    for key in ("ArrowRight", "ArrowLeft", "Home", "End"):
        assert key in PAGE, key
    # follows other clients, honours reduced motion, never invents numbers
    assert '"settings.changed"' in PAGE and "prefers-reduced-motion" in PAGE
    assert "est_peak_bytes" in PAGE and 'textContent = "–"' in PAGE
    # the per-job override starts at "Use default"
    assert 'data-jmode="" class="is-on" aria-checked="true">Use default' in PAGE
    css = (STATIC / "shutter.css").read_text(encoding="utf-8")
    assert "cubic-bezier(0.22, 1, 0.36, 1)" in css and "prefers-reduced-motion" in css
    assert "gradient" not in css and "blur(" not in css
