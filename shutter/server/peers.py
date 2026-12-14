"""Peer Shuttrr servers on this Mac, and their jobs, seen from this server (0.4.5).

A second Shuttrr server (an isolated SHUTTER_HOME on another port -- agents use one so
their renders never wait behind the studio's) used to be invisible: its jobs only ever
showed on its own port. With the same-user local registry (core/local_registry) any local
server can now show every local render's progress:

- `GET /v1/jobs` merges the peers' jobs in after this server's own (the dashboard therefore
  shows them too). Peer rows carry `server` (host:port) and `server_home` so a person can
  tell where a request runs.
- Peer jobs are display-only: they never enter this server's queue or counts, so the
  primary queue is untouched.
- No duplicates: this server's own job always wins over a peer's row with the same id, and
  a peer is asked once per merge (a short TTL cache).
- No stale rows: peer servers come from the registry filtered for liveness, a fetch that
  fails contributes nothing, and the merge is rebuilt from live data on every pass.
- No loops: a fetch to a peer carries the `X-Shutter-Peers` header, and a server that
  receives it lists its own jobs only -- two servers cannot ask each other for their
  peers' jobs.

Cancelling (and GET of) a peer job is proxied to the server that owns it, so a Cancel
button in the dashboard works wherever the request runs.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterable, Optional

from shutter.core import local_registry

__all__ = ["PeerJobs"]

#: how long a merged peer listing is reused before the peers are asked again
TTL_S = 2.0
#: per-request timeout to a peer (a busy render must never make this server's API slow)
FETCH_TIMEOUT_S = 1.5
#: how often this server refreshes its own registry entry (a peer fetch does it for free)
SELF_REFRESH_S = 10.0
#: peers report at most this many jobs each (the dashboard asks for 100)
PEER_LIMIT = 200
#: header on a fetch from another local server: the receiver then lists its own jobs only,
#: so two servers cannot end up asking each other for their peers' jobs forever.
PEER_HEADER = "X-Shutter-Peers"


class PeerJobs:
    """Fetches jobs from the other local servers and merges them under this server's own."""

    def __init__(self, engine: Any, *, timeout_s: float = FETCH_TIMEOUT_S, ttl_s: float = TTL_S,
                 self_refresh_s: float = SELF_REFRESH_S, path: Any = None):
        self.engine = engine
        self.timeout_s = float(timeout_s)
        self.ttl_s = float(ttl_s)
        self.self_refresh_s = float(self_refresh_s)
        self._path = path                    # registry path override (tests)
        host = getattr(engine.config, "host", "") or "127.0.0.1"
        self.own_host = local_registry.public_host(host)
        self.own_port = int(getattr(engine.config, "port", 0) or 0)
        self._cache: tuple[list[dict[str, Any]], float] = ([], 0.0)
        self._last_self_refresh = 0.0
        self._owner: dict[str, str] = {}     # job id -> peer base url that had it

    def set_self(self, host: str, port: int) -> None:
        """The real bind (serve() knows the actual host/port; the config only has defaults)."""
        self.own_host = local_registry.public_host(host)
        self.own_port = int(port)

    # -- talking to a peer ----------------------------------------------------------------

    def _peers(self) -> list[dict[str, Any]]:
        return local_registry.live_servers(self.own_host, self.own_port, path=self._path)

    def _url(self, peer: dict[str, Any], path: str) -> str:
        return f"http://{peer['host']}:{peer['port']}{path}"

    def _request(self, peer: dict[str, Any], method: str, path: str) -> Any:
        req = urllib.request.Request(self._url(peer, path), method=method,
                                     headers={"X-Shutter-Client": "shutter-peers",
                                              PEER_HEADER: "1",
                                              "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            body = r.read()
        return json.loads(body) if body else {}

    # -- own registration (piggybacked on fetches so a busy server stays discoverable) ----

    def _touch_self(self, now: float) -> None:
        if now - self._last_self_refresh < self.self_refresh_s or self.own_port <= 0:
            return
        self._last_self_refresh = now
        try:
            from shutter.core.engine import version
            local_registry.register(self.engine.config, self.own_host, self.own_port,
                                    version=version(), path=self._path, now=now)
        except Exception:
            pass                            # a registry hiccup must never break /v1/jobs

    # -- fetching and merging --------------------------------------------------------------

    def fetch_jobs(self) -> list[dict[str, Any]]:
        """Jobs from every live peer, each annotated with which server runs it. Cached briefly."""
        now = time.time()
        self._touch_self(now)
        jobs, at = self._cache
        if now - at <= self.ttl_s:
            return jobs
        out: list[dict[str, Any]] = []
        for peer in self._peers():
            try:
                d = self._request(peer, "GET", f"/v1/jobs?limit={PEER_LIMIT}")
            except Exception:
                continue                     # gone, starting up or wedged: it shows nothing
            rows = d.get("jobs") if isinstance(d, dict) else None
            if not isinstance(rows, list):
                continue
            base = f"{peer['host']}:{peer['port']}"
            for j in rows:
                if not isinstance(j, dict) or not j.get("id"):
                    continue
                row = dict(j)
                row["server"] = base
                row["server_port"] = peer.get("port")
                row["server_home"] = peer.get("home") or None
                self._owner[str(j["id"])] = base
                out.append(row)
        self._cache = (out, now)
        return out

    def merge(self, own: list[dict[str, Any]], *, states: Optional[Iterable[str]] = None,
              limit: int = 1000) -> list[dict[str, Any]]:
        """This server's jobs first (they win), then peer jobs not already in the list.
        `states` filters the peer rows the same way the route filtered the own ones."""
        if self.own_port <= 0:
            return list(own)
        want = {str(s) for s in states} if states is not None else None
        out = list(own)
        seen = {j.get("id") for j in own}
        try:
            peer_rows = self.fetch_jobs()
        except Exception:
            peer_rows = []                     # a registry or transport hiccup never breaks the route
        for j in peer_rows:
            if len(out) >= max(1, int(limit)):
                break
            jid = j.get("id")
            if jid in seen or (want is not None and j.get("state") not in want):
                continue
            seen.add(jid)
            out.append(j)
        return out

    # -- proxying an action to the peer that owns the job ----------------------------------

    def _peer_by_base(self, base: str) -> Optional[dict[str, Any]]:
        for peer in self._peers():
            if f"{peer['host']}:{peer['port']}" == base:
                return peer
        return None

    def _proxy(self, job_id: str, method: str) -> Optional[dict[str, Any]]:
        base = self._owner.get(job_id)
        peers = self._peers()
        order = [p for p in peers if f"{p['host']}:{p['port']}" == base]
        order += [p for p in peers if p not in order]
        for peer in order:
            try:
                d = self._request(peer, method, f"/v1/jobs/{urllib.parse.quote(job_id)}")
            except urllib.error.HTTPError:
                continue                     # not on this peer: try the next one
            except Exception:
                continue
            if isinstance(d, dict) and d.get("id"):
                # say where the request runs, the same way a merged listing row does
                d.setdefault("server", f"{peer['host']}:{peer['port']}")
                d.setdefault("server_port", peer.get("port"))
                d.setdefault("server_home", peer.get("home") or None)
                return d
        return None

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        """A peer's job (GET /v1/jobs/{id} falls back here when the id is not ours)."""
        return self._proxy(job_id, "GET")

    def cancel(self, job_id: str) -> Optional[dict[str, Any]]:
        """Cancel on the peer that runs it (DELETE /v1/jobs/{id} falls back here)."""
        return self._proxy(job_id, "DELETE")
