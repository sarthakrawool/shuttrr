# Vendored copy of Switchboard's client (Agency/switchboard/clients/sbgrant.py, stdlib only), unchanged. Shuttrr asks a
# running Switchboard daemon for memory before Adaptive grows; it fails open (no sbd = everything granted), so Shuttrr
# does not depend on Switchboard. Keep in sync with the original.
"""Ask Switchboard for memory before loading a model. Python 3.8+, standard library only.

    from sbgrant import hold

    with hold("fasth3", app="shuttrr", need_gb=40, min_gb=8, wait_s=3600) as g:
        print(g.granted_gb)          # adaptive: may be less than need_gb, never less than min_gb
        load_model(budget_gb=g.granted_gb)
        g.resize(20)                 # grow or shrink while running (growing gets what is free)
        ...                          # a background thread keeps the grant alive every 5 s

Fails open: when sbd is not running or not reachable (any Mac without Switchboard, e.g. a Shuttrr
user's laptop), `hold` grants `need_gb` at once and does nothing else. Refused (can never fit) raises
`Refused`; still waiting after `wait_s` raises `Busy`.

Where sbd is: env SB_HOST, else server.bind in ~/.config/switchboard/sbd.toml, else 127.0.0.1:7171.
Token: env SB_TOKEN, else SB_TOKEN_FILE, else ~/.config/switchboard/token.

Apps that cannot make HTTP calls can write a lease file instead (counted, but never refused):
~/.config/switchboard/leases/<name>.json = {"app","model","need_gb","min_gb","pid","heartbeat_at"},
rewritten every 5 s, deleted when done (stale after 15 s).
"""

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

__all__ = ["hold", "Grant", "Refused", "Busy"]


class Refused(RuntimeError):
    pass


class Busy(RuntimeError):
    pass


def _host():
    h = os.environ.get("SB_HOST")
    if h:
        return h.rstrip("/")
    try:
        with open(os.path.expanduser("~/.config/switchboard/sbd.toml")) as f:
            m = re.search(r'^\s*bind\s*=\s*"([^"]+)"', f.read(), re.M)
            if m:
                return "http://" + m.group(1)
    except OSError:
        pass
    return "http://127.0.0.1:7171"


def _token():
    t = os.environ.get("SB_TOKEN", "").strip()
    if t:
        return t
    p = os.environ.get("SB_TOKEN_FILE", "~/.config/switchboard/token")
    try:
        with open(os.path.expanduser(p)) as f:
            return f.read().strip()
    except OSError:
        return ""


def _call(method, path, body=None, timeout=30):
    req = urllib.request.Request(_host() + path, method=method)
    tok = _token()
    if tok:
        req.add_header("Authorization", "Bearer " + tok)
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data=data, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except ValueError:
            return e.code, None


class Grant:
    def __init__(self, data, offline=False, need_gb=0.0):
        self.offline = offline
        self.data = data or {}
        self._need = need_gb
        self._stop = threading.Event()
        self._t = None

    @property
    def id(self):
        return self.data.get("id")

    @property
    def granted_gb(self):
        if self.offline:
            return self._need
        return self.data.get("granted", 0) / 2**30

    @property
    def message(self):
        return self.data.get("message", "")

    def resize(self, want_gb):
        """Grow or shrink. Returns the new granted GB."""
        if self.offline:
            self._need = want_gb
            return want_gb
        code, v = _call("POST", "/v1/grants/%s/heartbeat" % self.id, {"want_gb": want_gb})
        if code < 300 and v:
            self.data = v
        return self.granted_gb

    def _beat(self):
        while not self._stop.wait(5):
            try:
                code, v = _call("POST", "/v1/grants/%s/heartbeat" % self.id, timeout=5)
                if code < 300 and v:
                    self.data = v
            except Exception:
                pass  # sbd restarting: the next beat retries

    def release(self):
        self._stop.set()
        if not self.offline and self.id:
            try:
                _call("DELETE", "/v1/grants/" + self.id, timeout=5)
            except Exception:
                pass

    def __enter__(self):
        if not self.offline:
            self._t = threading.Thread(target=self._beat, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


def hold(model, app, need_gb=None, min_gb=None, wait_s=600, priority="now", pid=None, note=""):
    body = {"app": app, "model": model, "priority": priority, "pid": pid or os.getpid(),
            "ttl_s": 30, "note": note}
    if need_gb is not None:
        body["need_gb"] = need_gb
    if min_gb is not None:
        body["min_gb"] = min_gb
    try:
        code, v = _call("POST", "/v1/grants?wait_s=%d" % min(25, max(0, wait_s)), body)
    except (urllib.error.URLError, OSError, ValueError):
        return Grant(None, offline=True, need_gb=need_gb or 0.0)
    if code == 400:
        raise ValueError((v or {}).get("error", "bad request"))
    if code == 401:
        raise PermissionError("Switchboard token missing or wrong")
    if code == 409:
        raise Refused((v or {}).get("message") or (v or {}).get("error") or "refused")
    g = Grant(v)
    deadline = time.time() + wait_s
    while (g.data.get("state") != "granted") and time.time() < deadline:
        left = max(1, min(25, int(deadline - time.time())))
        code, v = _call("GET", "/v1/grants/%s?wait_s=%d" % (g.id, left), timeout=left + 10)
        if code == 404:  # sbd restarted: ask again
            code, v = _call("POST", "/v1/grants", body)
        if code == 409:
            raise Refused((v or {}).get("message", "refused"))
        if v:
            g.data = v
    if g.data.get("state") != "granted":
        g.release()
        raise Busy(g.message or "no memory free yet")
    return g


if __name__ == "__main__":
    import sys
    m = sys.argv[1] if len(sys.argv) > 1 else "z-image"
    with hold(m, app="sbgrant-cli", wait_s=10) as g:
        print("granted %.1f GB%s: %s" % (g.granted_gb, " (offline)" if g.offline else "", g.message))
