"""Optional "Upscale" step after a picture or a clip: `params.upscale` = "off" | "2x" | "4x" on any image or video
request queues a second request for an upscaler model (Kandinsky ImageSR for pictures, Kandinsky VSR for clips) with
the first request's output as its input, once the first one is done.

Why a second request instead of running inside the first: the generator and the upscaler are both multi-GB models.
As two requests, each goes through the queue, the memory guard and the GPU lock on its own, the generator's warm
weights can be freed for the upscaler (and the other way round), and the app shows both with their own progress,
time and memory. The first request's result says which request upscales it (`upscale_job`), the second names its
source (`params.upscale_of`).

Params read from the first request (all optional except `upscale`):

  upscale             off | 2x | 4x  (also 2, 4, "x2", "x4"; default off)
  upscale_model       which installed upscaler model to use (default: the first one for the output's kind)
  upscale_creativity  pictures: the upscaler's creativity 0..8;  clips: unused
  upscale_params      a dict passed through as the upscaler's own params (anything its request takes)
"""

from __future__ import annotations

from typing import Any, Optional

TASK_FOR_KIND = {"image": "image-upscale", "video": "video-upscale"}


def parse_factor(v: Any) -> Optional[int]:
    """None for off; 2 or 4 otherwise. Raises ValueError with a sentence for people."""
    if v is None or v is False:
        return None
    s = str(v).strip().lower()
    if s in ("", "off", "none", "0", "1", "1x", "x1", "false", "no"):
        return None
    s = s.replace("x", "")
    if s in ("2", "4"):
        return int(s)
    if s == "2.25":
        return 2.25  # type: ignore[return-value]   (the video upscaler's 2.25x mode)
    raise ValueError(f"upscale must be off, 2x or 4x (got {v!r})")


def pick_upscaler(registry: Any, kind: str, wanted: Optional[str] = None) -> Optional[str]:
    """An installed upscaler model id for outputs of `kind` ("image" / "video"), `wanted` first if it fits."""
    task = TASK_FOR_KIND.get(kind)
    if not task:
        return None
    rows = [r for r in registry.list() if r.get("task") == task and not r.get("error")]
    if wanted:
        for r in rows:
            if r.get("id") == wanted:
                return wanted
        raise ValueError(f"{wanted} is not an installed {kind} upscaler")
    return rows[0]["id"] if rows else None


def follow_up(job: Any, adapter: Any, registry: Any) -> list[dict[str, Any]]:
    """The request dicts for the upscale step of a finished `job` (one per output picture or clip), or [] when it
    asked for none. Raises ValueError (shown on the first request) when it asked for one that cannot run."""
    req = job.request
    p = req.params or {}
    factor = parse_factor(p.get("upscale"))
    if factor is None or p.get("upscale_of"):
        return []
    if getattr(adapter, "task", "") in TASK_FOR_KIND.values():
        return []                             # an upscaler's own output is never chained again
    kind = getattr(adapter, "kind", "") or ""
    res = job.result or {}
    outs = [x for x in (res.get("outputs") or [res.get("output")]) if x]
    if not outs:
        return []
    model = pick_upscaler(registry, kind, p.get("upscale_model"))
    if model is None:
        raise ValueError(f"Upscale {factor}x needs an upscaler for {'pictures' if kind == 'image' else 'clips'}: "
                         f"download Kandinsky {'ImageSR' if kind == 'image' else 'VideoSR'} 2.0 from Download a Model")
    params: dict[str, Any] = dict(p.get("upscale_params") or {})
    params["upscale_factor"] = factor
    if kind == "image" and p.get("upscale_creativity") is not None:
        params.setdefault("creativity", int(p["upscale_creativity"]))
    for k in ("mode", "efficiency"):
        if k in p:
            params.setdefault(k, p[k])
    params["upscale_of"] = job.id
    reqs = []
    for out in outs:
        inputs = {"image": out} if kind == "image" else {"video": out}
        reqs.append({"model": model, "inputs": inputs, "params": dict(params),
                     "priority": int(getattr(req, "priority", 0) or 0), "seed": int(getattr(req, "seed", 0) or 0)})
    return reqs
