"""What a person can set on a request, this Mac's starting values, their own saved defaults, and a time and memory
estimate for any choice (docs/REQUEST_OPTIONS.md).

Shuttrr only starts from the chip / memory defaults (catalog.preset_for); every value can be changed per request
(POST /v1/jobs) or saved as the person's own default for a model (config.json `options`, keys listed in
`options.user_keys` so a re-download or an update keeps them).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from shutter.core import catalog as cat
from shutter.core.config import Config

GB = 1024**3

# request field -> config option key
OPTION_KEYS = {"frames": "default_frames", "steps": "default_steps", "guidance": "default_guidance",
               "shift": "default_shift", "vae_tile": "vae_tile", "audio_guidance": "default_audio_guidance"}
FIELDS = ("width", "height", "frames", "steps", "guidance", "shift", "vae_tile", "audio_guidance")
#: float fields (the others are whole numbers, vae_tile a switch)
FLOAT_FIELDS = ("guidance", "shift", "audio_guidance")

LIMITS_WAN = {"min_side": 256, "frames_min": 5, "frames_max": 241, "frames_rule": "4n+1",
              "steps_min": 1, "steps_max": 100, "guidance_min": 1.0, "guidance_max": 20.0,
              "shift_min": 0.5, "shift_max": 20.0}


LIMITS_IMAGE = {"min_side": 256, "max_side": 2048, "steps_min": 1, "steps_max": 50, "guidance_min": 0.0,
                "guidance_max": 20.0, "size_multiple": 16, "count_min": 1, "count_max": 8}
IMAGE_SIZES = [(1024, 1024, "1024x1024 (square)"), (768, 768, "768x768 (square, faster)"),
               (896, 1152, "896x1152 (portrait)"), (1152, 896, "1152x896 (landscape)"),
               (720, 1280, "720x1280 (tall, 9:16)"), (1280, 720, "1280x720 (wide, 16:9)")]
#: Qwen-Image-2.1 needs sides that are multiples of 32 (its patch grid), at least 2 steps, up to 4 pictures per
#: request, and runs CFG-free at guidance 1 minimum
LIMITS_QWEN21 = dict(LIMITS_IMAGE, size_multiple=32, guidance_min=1.0, steps_min=2, count_max=4)
QWEN21_SIZES = [(1024, 1024, "1024x1024 (square)"), (768, 768, "768x768 (square, faster)"),
                (896, 1152, "896x1152 (portrait)"), (1152, 896, "1152x896 (landscape)"),
                (1024, 1280, "1024x1280 (tall, 4:5)"), (1280, 1024, "1280x1024 (wide, 5:4)")]
#: H3-Image draws up to 4096 a side (16 MP): its limits and the extra big sizes it offers
LIMITS_H3IMAGE = dict(LIMITS_IMAGE, max_side=4096, size_multiple=32)
H3IMAGE_SIZES = [(512, 640, "512x640 (portrait, fastest)")] + IMAGE_SIZES[:4] + [
    (2048, 2048, "2048x2048 (4 MP)"), (4096, 4096, "4096x4096 (16 MP, needs lots of memory)")]
#: Ideogram 4.6: 16 px grid, 256..8192 a side, 16 MP, 6:1, 12 CFG-free steps by default
LIMITS_IDEOGRAM = dict(LIMITS_IMAGE, max_side=8192, size_multiple=16, max_area=4096 * 4096,
                       max_area_label="16 MP (4096x4096)", max_aspect=6.0)
IDEOGRAM_SIZES = [
    (1536, 2048, "1536x2048 (portrait, 3:4)"),
    (2048, 1536, "2048x1536 (landscape, 4:3)"),
    (1024, 1024, "1024x1024 (square, faster)"),
    (1024, 1536, "1024x1536 (portrait, 2:3)"),
    (1536, 1024, "1536x1024 (landscape, 3:2)"),
    (864, 1536, "864x1536 (tall, 9:16)"),
    (1536, 864, "1536x864 (wide, 16:9)"),
    (2048, 2048, "2048x2048 (square, 4 MP, needs lots of memory)"),
]


def image_limits(adapter: Optional[str]) -> dict[str, Any]:
    if adapter == "qwen-image-21":
        return LIMITS_QWEN21
    if adapter == "ideogram4mlx":
        return dict(LIMITS_IDEOGRAM, size_multiple=1)
    if adapter == "ideogram":
        return LIMITS_IDEOGRAM
    return LIMITS_H3IMAGE if adapter == "h3-image" else LIMITS_IMAGE
#: style presets for image models: words added around the prompt (named for the look, never a studio)
IMAGE_STYLES = {
    "3d-animated": {"label": "3D animated",
                    "prefix": "3D animated film still: ",
                    "suffix": ", big expressive eyes, soft subsurface skin, stylised proportions, warm cinematic "
                              "lighting, shallow depth of field"},
}


def styled_prompt(prompt: str, style: Optional[str]) -> str:
    st = IMAGE_STYLES.get(str(style or ""))
    return f"{st['prefix']}{prompt}{st['suffix']}" if st else prompt


class OptionsError(ValueError):
    pass


#: image adapters; H3-Image always runs its own 6 steps without guidance and has no LoRA support yet.
#: Ideogram 4.6 is a reference/identity editor too; its magic prompt stays off by default.
IMAGE_ADAPTERS = ("z-image", "krea2", "kromoss", "h3-image", "qwen-image-21", "ideogram", "ideogram4mlx")
FIXED_STEP_IMAGE = {"h3-image": 6}


def _is_image(spec: dict[str, Any]) -> bool:
    return spec.get("adapter") in IMAGE_ADAPTERS


def _image_mac(model_id: str, total: int, adapter: str = "z-image") -> dict[str, Any]:
    if adapter in ("ideogram", "ideogram4mlx"):
        # 3:4 poster at the size this port was asked for; 12 CFG-free steps (V4_6_TURBO_12).
        return {"width": 1536, "height": 2048, "steps": 12, "guidance": 0.0}
    if adapter in ("krea2", "kromoss"):
        # Krea 2 Turbo / Kromoss: 8-step guidance-distilled; sizes come from the model's own options.
        e = cat.CATALOG.get(model_id) or {}
        dh, dw = e.get("image_default_size") or (1024, 1024)
        return {"width": int(dw), "height": int(dh), "steps": int(e.get("image_default_steps", 8)), "guidance": 0.0}
    e = cat.CATALOG.get(model_id) or {}
    h, w = e.get("image_default_size") or (1024, 1024)
    if adapter == "qwen-image-21":
        # CFG-free: guidance 1 is the model's own default (above 1 doubles the work)
        return {"width": int(w), "height": int(h), "steps": int(e.get("image_default_steps", 40)), "guidance": 1.0}
    steps = FIXED_STEP_IMAGE.get(adapter) or int(e.get("image_default_steps", 9))
    return {"width": int(w), "height": int(h), "steps": steps, "guidance": 0.0}


def _truthy_opt(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "off", "no", "")
    return bool(v)


def _image_options(cfg: Config, model_id: str, spec: dict[str, Any], total: int) -> dict[str, Any]:
    mac = _image_mac(model_id, total, spec.get("adapter") or "z-image")
    if model_id in cat.CATALOG:
        mac.update({k: v for k, v in _from_options(cat.preset_for(model_id, total)["options"]).items()
                    if k in ("width", "height", "steps", "guidance")})
    opts = dict(spec.get("options") or {})
    user = {k: v for k, v in _from_options(opts, list(opts.get("user_keys") or [])).items()
            if k in ("width", "height", "steps", "guidance")}
    defaults = {**mac, **user}
    adapter = spec.get("adapter")
    ideogram_like = adapter in ("ideogram", "ideogram4mlx")
    sizes = (QWEN21_SIZES if adapter == "qwen-image-21" else IDEOGRAM_SIZES if ideogram_like
             else H3IMAGE_SIZES if adapter == "h3-image" else IMAGE_SIZES)
    return {"model": model_id, "kind": "image", "editable": True, "defaults": defaults, "mac_defaults": mac,
            "user_defaults": user,
            "sizes": [{"width": w, "height": h, "label": lab} for w, h, lab in sizes],
            "limits": image_limits(adapter),
            "styles": ([] if adapter == "qwen-image-21" or ideogram_like
                       else [{"id": k, "label": v["label"]} for k, v in IMAGE_STYLES.items()]),
            "lora": adapter in ("z-image", "krea2", "kromoss"),
            # reference pictures the model reads (<Picture 1>, ...): Ideogram edits 1-8; Qwen-Image-2.1 up to 10;
            # H3-Image composes up to 3; 0 = text to image only
            "references": (10 if adapter == "qwen-image-21" else 8 if ideogram_like
                           else 3 if adapter == "h3-image" else 0),
            "fixed_steps": FIXED_STEP_IMAGE.get(adapter or ""),
            # H3-Image: cleaner fine texture (steering + re-noise steps), a recommended switch, on unless the model's
            # options say texture_fix false; text to image only
            "texture_fix": spec.get("adapter") == "h3-image",
            "texture_fix_default": spec.get("adapter") == "h3-image" and _truthy_opt(opts.get("texture_fix", True)),
            # Krea 2 Turbo / Kromoss: the recommended realism LoRA switch. On = the sheet sends no loras and the
            # model's default_loras apply; off = the sheet sends params.loras [], which skips the defaults (an
            # explicit params.loras from the caller always wins). On unless the model's options say realism_lora
            # false or configure no default_loras at all.
            "realism_lora": adapter in ("krea2", "kromoss"),
            "realism_lora_default": adapter in ("krea2", "kromoss") and bool(opts.get("default_loras"))
                                    and _truthy_opt(opts.get("realism_lora", True)),
            # H3-Image: the picture decoder (Smooth VAE, recommended, or the original); PUT /v1/models/<id>/vae
            "vae": _vae_rows(cfg, model_id, opts),
            "estimate": estimate(cfg, model_id, defaults, total_bytes=total, _defaults=defaults)}


def _image_issues(v: dict[str, Any], lim: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    lim, out = lim or LIMITS_IMAGE, []
    m = lim["size_multiple"]
    for k in ("width", "height"):
        x = v[k]
        if x % m or not lim["min_side"] <= x <= lim["max_side"]:
            fix = min(lim["max_side"], max(lim["min_side"], int(x // m) * m))
            out.append({"field": k, "message": f"{k.capitalize()} must be a multiple of {m} between "
                        f"{lim['min_side']} and {lim['max_side']}; it would be made {fix}.", "fix": fix})
    if lim.get("max_area") and v["width"] * v["height"] > lim["max_area"]:
        area = lim.get("max_area_label") or f"{lim['max_area'] / 1_000_000:.0f} MP"
        out.append({"field": "width", "message": f"At most {area}; lower the size to fit.", "fix": None})
    aspect = (lim.get("max_aspect") or 0)
    if aspect and max(v["width"], v["height"]) > aspect * min(v["width"], v["height"]):
        out.append({"field": "height", "message": f"The aspect ratio must be at most {aspect:g}:1.",
                    "fix": None})
    for k in ("steps", "guidance"):
        lo, hi = lim[f"{k}_min"], lim[f"{k}_max"]
        if not lo <= v[k] <= hi:
            out.append({"field": k, "message": f"{k.capitalize()} should be between {lo:g} and {hi:g}.",
                        "fix": min(hi, max(lo, v[k]))})
    return out


def _image_estimate(cfg: Config, model_id: str, body: dict[str, Any], total: int,
                    defaults: Optional[dict[str, Any]]) -> dict[str, Any]:
    spec = _spec(cfg, model_id)
    defaults = defaults or _image_options(cfg, model_id, spec, total)["defaults"]
    v = {**defaults, **{k: x for k, x in _clean_values(body or {}).items() if k in ("width", "height", "steps",
                                                                                     "guidance")}}
    count = int((body or {}).get("count") or 1)
    issues = _image_issues(v, image_limits(spec.get("adapter")))
    h, w, steps = v["height"], v["width"], v["steps"]
    t = cat.expected_time(model_id, total, h=h, w=w, f=1, steps=steps) if model_id in cat.CATALOG \
        else {"seconds": None, "label": "", "measured": False, "basis": ""}
    if t.get("seconds") and float(v.get("guidance") or 0) > 1:
        t = dict(t, seconds=t["seconds"] * 2, measured=False)
    if t.get("seconds") and count > 1:
        t = dict(t, seconds=t["seconds"] * count)
    if t.get("seconds"):
        sec = t["seconds"]
        t["label"] = (f"About {cat._seconds(sec)} on this Mac" + (f" for {count} images" if count > 1 else "")
                      + ("" if t["measured"] else " (estimate)"))
    peak, fit = cat.request_peak(model_id, total, h, w, 1, False) if model_id in cat.CATALOG else (0, None)
    warnings = []
    if float(v.get("guidance") or 0) > 1:
        warnings.append("Guidance above 1 runs the model twice per step (about twice as long). "
                        + ("Kromoss is made to run without it." if spec.get("adapter") == "kromoss"
                           else "Krea 2 Turbo is made to run without it." if spec.get("adapter") == "krea2"
                           else "Z-Image Turbo is made to run without it."))
    return {"seconds": t["seconds"], "label": t["label"], "measured": t["measured"], "basis": t["basis"],
            "peak_bytes": int(peak or 0), "fit": fit or {"level": "unknown", "reason": ""},
            "warnings": warnings, "issues": issues}


def _ideogram_estimate(cfg: Config, model_id: str, body: dict[str, Any], total: int,
                       defaults: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Time, memory and fit for Ideogram 4.6 from the verified runs and the local weight size."""
    from shutter.families.ideogram import protocol

    spec = _spec(cfg, model_id)
    defaults = defaults or _image_options(cfg, model_id, spec, total)["defaults"]
    v = {**defaults, **{k: x for k, x in _clean_values(body or {}).items()
                        if k in ("width", "height", "steps", "guidance")}}
    count = int((body or {}).get("count") or 1)
    h, w, steps = int(v["height"]), int(v["width"]), int(v["steps"])
    issues = _image_issues(v, LIMITS_IDEOGRAM)
    if not 1 <= count <= 8:
        issues.append({"field": "count", "message": "Count should be between 1 and 8.",
                       "fix": min(8, max(1, count))})
    weights = protocol.DEFAULT_WEIGHTS_BYTES
    if spec.get("dir"):
        try:
            from shutter.families.ideogram.bridge import weights_bytes
            weights = weights_bytes(Path(str(spec["dir"])).expanduser())
        except Exception:  # noqa: BLE001 - the estimate still works without the folder
            pass
    peak = protocol.estimate_peak_bytes(weights, w, h)
    sec = protocol.estimate_seconds(w, h, steps, count)
    label = f"About {cat._seconds(sec)} on this Mac (estimate)" + (f" for {count} images" if count > 1 else "")
    usable = max(0, total - cat.macos_baseline(total)) if total else 0
    fit = {"level": "unknown", "reason": ""}
    warnings = [
        "The ~35 GB of weights load in a separate process for this request (about a minute) and are closed "
        "afterwards; they are not kept warm between jobs.",
        "Magic prompt is off: the prompt is used verbatim (the verified --no-magic-prompt path).",
    ]
    if count > 1:
        warnings.append(f"{count} images are sampled one after another, then decoded one by one, from one "
                        "model load.")
    if usable:
        if peak > usable:
            fit = {"level": "no_fit", "reason": f"Needs about {peak / GB:.1f} GB (an estimate); this Mac can give "
                   f"about {usable / GB:.0f} GB."}
            warnings.append(f"Likely too big for this Mac's memory (needs about {peak / GB:.1f} GB). Try "
                            "1024x1536 or 1024x1024, or wait for other renders to finish.")
        elif peak + cat.EVERYDAY_APPS > usable:
            fit = {"level": "barely", "reason": f"About {peak / GB:.1f} GB (an estimate): tight on this Mac."}
            warnings.append("Tight on this Mac's memory. Close other apps first; Shuttrr checks again before "
                            "starting the child process.")
        else:
            fit = {"level": "recommended", "reason": f"About {peak / GB:.1f} GB (an estimate)."}
    return {"seconds": sec, "label": label, "measured": False,
            "basis": "scaled from verified MPS runs (1024x1024 in 125.5 s, 608x1024 in 72.8 s); includes the "
                     "one-time model load",
            "peak_bytes": int(peak), "fit": fit, "warnings": warnings, "issues": issues}


def _ideogram4mlx_estimate(cfg: Config, model_id: str, body: dict[str, Any], total: int,
                           defaults: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Memory, fit and (once measured) time for the MLX Ideogram 4.6 build.

    Memory is the adapter's own rung formula until this Mac has a measured peak in
    ``measured.json``; time is reported only when the final MLX sweep recorded it.
    """
    from shutter.adapters.ideogram4mlx import MAX_COUNT, Ideogram4MLXAdapter
    from shutter.core import modes as M
    from shutter.types import JobRequest

    spec = _spec(cfg, model_id)
    defaults = defaults or _image_options(cfg, model_id, spec, total)["defaults"]
    v = {**defaults, **{k: x for k, x in _clean_values(body or {}).items()
                        if k in ("width", "height", "steps", "guidance")}}
    count = int((body or {}).get("count") or 1)
    h, w, steps = int(v["height"]), int(v["width"]), int(v["steps"])
    issues = _image_issues(v, image_limits("ideogram4mlx"))
    if not 1 <= count <= MAX_COUNT:
        issues.append({"field": "count", "message": f"Count should be between 1 and {MAX_COUNT}.",
                       "fix": min(MAX_COUNT, max(1, count))})
    model_dir = Path(str(spec.get("dir") or "")).expanduser()
    adapter = Ideogram4MLXAdapter(model_id, model_dir, spec.get("options") or {})
    usable = max(0, total - cat.macos_baseline(total)) if total else 0
    params: dict[str, Any] = {"count": count, "total_bytes": total}
    if usable:
        params["budget_bytes"] = usable
    req = JobRequest(model=model_id, prompt=str((body or {}).get("prompt") or ""), width=w, height=h,
                     steps=steps, params=params)
    try:
        s = adapter.settings_for(req)
        pick = adapter.choose_rung(req, None, s)
        peak = int(pick["estimates"][pick["rung"]].peak)
        rung = pick["rung"]
    except Exception:  # noqa: BLE001 - the estimate must not break on an incomplete folder
        peak, rung = 0, "resident"
    sec = None
    m = M.measured_for(model_id, f"{h}x{w}", rung)
    if m and m.get("seconds"):
        sec = float(m["seconds"])
        if count > 1:
            sec *= count
    label = (f"About {cat._seconds(sec)} on this Mac" + (f" for {count} images" if count > 1 else "")) if sec else ""
    fit = {"level": "unknown", "reason": ""}
    warnings = [
        "The 8-bit MLX transformer runs in this process; the Qwen3-VL text tower and the VAE are the released "
        "bf16 tensors and load for their stage.",
        "Magic prompt is off: the prompt is used verbatim.",
    ]
    if count > 1:
        warnings.append(f"{count} images are sampled from one model load, seeds seed..seed+{count - 1}.")
    if usable and peak:
        if peak > usable:
            fit = {"level": "no_fit", "reason": f"Needs about {peak / GB:.1f} GB (an estimate); this Mac can give "
                   f"about {usable / GB:.0f} GB."}
            warnings.append(f"Likely too big for this Mac's memory (needs about {peak / GB:.1f} GB). Try "
                            "1024x1536 or 1024x1024, or wait for other renders to finish.")
        elif peak + cat.EVERYDAY_APPS > usable:
            fit = {"level": "barely", "reason": f"About {peak / GB:.1f} GB (an estimate): tight on this Mac."}
            warnings.append("Tight on this Mac's memory. Close other apps first.")
        else:
            fit = {"level": "recommended", "reason": f"About {peak / GB:.1f} GB (an estimate)."}
    return {"seconds": sec, "label": label, "measured": bool(sec), "peak_bytes": int(peak), "fit": fit,
            "basis": ("measured by the MLX sweep" if sec else
                      "MLX memory formula from docs/IDEOGRAM4MLX.md §8; time has not been measured yet"),
            "warnings": warnings, "issues": issues}

def _spec(cfg: Config, model_id: str) -> dict[str, Any]:
    spec = (cfg.models or {}).get(model_id)
    if spec is None and model_id in cat.CATALOG:
        spec = {"adapter": cat.CATALOG[model_id]["adapter"], "options": {}}
    if spec is None:
        raise KeyError(model_id)
    return spec


def _wan_config(cfg: Config, model_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    """The Wan model's own config: from its build's shuttrr.json, else from the catalog shape."""
    try:
        d = Path(cfg.model_dir(model_id))
        return json.loads((d / "shuttrr.json").read_text())["config"]
    except Exception:
        pass
    if model_id in cat.CATALOG and cat.CATALOG[model_id].get("shape"):
        from shutter.families.wan.spec import WanShape
        e = cat.CATALOG[model_id]
        return WanShape(**e["shape"]).to_config(e.get("variant", model_id))
    raise KeyError(model_id)


def _own_defaults(wcfg: dict[str, Any]) -> dict[str, Any]:
    h, w = wcfg.get("default_size") or (480, 832)
    gs = wcfg.get("sample_guide_scale", 5.0)
    return {"width": int(w), "height": int(h), "frames": int(wcfg.get("frame_num", 81)),
            "steps": int(wcfg.get("sample_steps", 50)),
            "guidance": float(gs[0] if isinstance(gs, list) else gs), "shift": float(wcfg.get("sample_shift", 5.0)),
            "fps": float(wcfg.get("sample_fps", 16)), "vae_tile": False}


def _from_options(opts: dict[str, Any], keys: Optional[list[str]] = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    use = set(keys) if keys is not None else None
    if opts.get("default_size") and (use is None or "default_size" in use):
        h, w = opts["default_size"]
        out.update(width=int(w), height=int(h))
    for field, key in OPTION_KEYS.items():
        if key in opts and (use is None or key in use):
            v = opts[key]
            out[field] = bool(v) if field == "vae_tile" else (float(v) if field in FLOAT_FIELDS else int(v))
    return out


def _to_options(values: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "width" in values or "height" in values:
        out["default_size"] = [int(values["height"]), int(values["width"])]
    for field, key in OPTION_KEYS.items():
        if field in values:
            out[key] = values[field]
    return out


def _sizes(wcfg: dict[str, Any]) -> list[dict[str, Any]]:
    h, w = wcfg.get("default_size") or (480, 832)
    out = [{"width": w, "height": h, "label": f"{w}x{h} (native)"},
           {"width": h, "height": w, "label": f"{h}x{w} (portrait)"}]
    if (h, w) == (704, 1280):
        out.append({"width": 832, "height": 480, "label": "832x480 (faster, softer)"})
    elif (h, w) == (480, 832):
        out.append({"width": 512, "height": 320, "label": "512x320 (fastest)"})
    return out


def _limits(wcfg: dict[str, Any]) -> dict[str, Any]:
    st = wcfg.get("vae_stride") or [4, 8, 8]
    return {"size_multiple": 2 * int(st[1]), "max_area": int(wcfg.get("max_area") or 0), **LIMITS_WAN}


def _clean_values(body: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in FIELDS:
        if k in body and body[k] is not None:
            v = body[k]
            try:
                out[k] = (bool(v) if k == "vae_tile" else float(v) if k in FLOAT_FIELDS else int(v))
            except (TypeError, ValueError):
                raise OptionsError(f"{k} must be a number") from None
    if ("width" in out) != ("height" in out):
        raise OptionsError("give width and height together")
    return out


#: memory mode a family recommends (the app marks it and preselects it); FastH3: adaptive (shutter.core.adaptive)
RECOMMENDED_MODE = {"fasth3": "adaptive"}
# MAGI-2 preview: always 10 s (125 frames at 12.5 fps) with sound; width/height multiples of 16. Only size, steps,
# guidance (picture), audio guidance (sound) and shift can be set: frames are fixed, there is no tiled decode and no
# memory step (the model always streams its layers from the SSD; `chunk` follows this Mac's memory).
MAGI2_FIELDS = ("width", "height", "steps", "guidance", "audio_guidance", "shift")
MAGI2_DEFAULTS = {"width": 256, "height": 448, "frames": 125, "fps": 12.5,
                  "steps": 50,   # 30-step samples looked rough; 50 is the recommended default
                  "guidance": 5.0, "audio_guidance": 7.0, "shift": 7.0}
LIMITS_MAGI2 = {"min_side": 128, "max_side": 1088, "size_multiple": 16, "frames_min": 125, "frames_max": 125,
                "frames_rule": "fixed", "steps_min": 1, "steps_max": 200, "guidance_min": 1.0, "guidance_max": 20.0,
                "audio_guidance_min": 1.0, "audio_guidance_max": 20.0, "shift_min": 0.5, "shift_max": 20.0,
                "max_area": 0}
MAGI2_SIZES = [{"width": 256, "height": 448, "label": "256x448 (portrait, fastest)"},
               {"width": 448, "height": 256, "label": "448x256 (landscape, fastest)"},
               {"width": 512, "height": 896, "label": "512x896 (portrait, the model's own size, slow)"},
               {"width": 896, "height": 512, "label": "896x512 (landscape, slow)"}]

# LTX-2.5 (video with sound): sizes on the 64 px two-stage grid, frames 8n+1 (up to 10 s at 24 fps), 8 stage-1
# forwards plus its 3 fixed refine steps, and no guidance (the model is distilled). The memory step only chooses how
# the 19 GB transformer is read (whole, or a block at a time from the SSD): the estimate uses the lowest one.
LTX25_FIELDS = ("width", "height", "frames", "steps")
LTX25_DEFAULTS = {"width": 704, "height": 448, "frames": 97, "fps": 24.0, "steps": 8, "guidance": 1.0,
                  "vae_tile": False}
LIMITS_LTX25 = {"min_side": 128, "max_side": 1280, "size_multiple": 64, "frames_min": 9, "frames_max": 241,
                "frames_rule": "8n+1", "steps_min": 1, "steps_max": 8, "guidance_min": 1.0, "guidance_max": 1.0,
                "max_area": 0}
LTX25_SIZES = [{"width": 704, "height": 448, "label": "704x448 (landscape)"},
               {"width": 448, "height": 704, "label": "448x704 (portrait)"},
               {"width": 640, "height": 384, "label": "640x384 (faster)"},
               {"width": 960, "height": 544, "label": "960x544 (bigger, slower)"}]


# Full MAGI-2 (shutter/adapters/magi2full.py): 640x352 default at 12.5 fps, 16 steps, no CFG; frames follow the
# engine's 4-frame latent grid (4n+1 at 12.5 fps; 65 frames = 5.2 s). Other controls (fps, resident_layers,
# dense_bits, decoder, chunks, LoRA) are per-request params, not saved defaults.
MAGI2FULL_FIELDS = ("width", "height", "frames", "steps")
MAGI2FULL_DEFAULTS = {"width": 640, "height": 352, "frames": 65, "fps": 12.5, "steps": 16, "guidance": 1.0}
LIMITS_MAGI2FULL = {"min_side": 128, "max_side": 1472, "size_multiple": 16, "frames_min": 5, "frames_max": 185,
                    "frames_rule": "4n+1", "steps_min": 1, "steps_max": 100, "guidance_min": 1.0,
                    "guidance_max": 1.0, "max_area": 0}
MAGI2FULL_SIZES = [
    {"width": 640, "height": 352, "label": "640x352 (360p 16:9, default, fastest)"},
    {"width": 352, "height": 640, "label": "352x640 (360p 9:16)"},
    {"width": 576, "height": 432, "label": "576x432 (360p 4:3)"},
    {"width": 432, "height": 576, "label": "432x576 (360p 3:4)"},
    {"width": 480, "height": 480, "label": "480x480 (360p 1:1)"},
    {"width": 768, "height": 320, "label": "768x320 (360p 21:9)"},
    {"width": 896, "height": 512, "label": "896x512 (540p 16:9, slower)"},
    {"width": 512, "height": 896, "label": "512x896 (540p 9:16, slower)"},
    {"width": 1280, "height": 720, "label": "1280x720 (720p 16:9, too big for 64 GB Macs)"},
    {"width": 720, "height": 1280, "label": "720x1280 (720p 9:16, too big for 64 GB Macs)"},
]


def _magi2full_user(spec: dict[str, Any]) -> dict[str, Any]:
    opts = dict(spec.get("options") or {})
    return {k: v for k, v in _from_options(opts, list(opts.get("user_keys") or [])).items()
            if k in MAGI2FULL_FIELDS}


def _magi2full_options(model_id: str, spec: dict[str, Any], total: int) -> dict[str, Any]:
    from shutter.families.magi2full import (chunk_defaults, default_dense_bits, default_resident_layers)
    user = _magi2full_user(spec)
    defaults = {**MAGI2FULL_DEFAULTS, **user}
    moe_chunk, mhc_chunk = chunk_defaults(total)
    defaults = {**defaults, "resident_layers": default_resident_layers(total),
                "dense_bits": default_dense_bits(), "decoder": "turbo",
                "moe_token_chunk": moe_chunk, "mhc_token_chunk": mhc_chunk}
    return {"model": model_id, "kind": "video", "editable": True, "defaults": defaults,
            "mac_defaults": dict(MAGI2FULL_DEFAULTS), "user_defaults": user, "sizes": MAGI2FULL_SIZES,
            "limits": dict(LIMITS_MAGI2FULL), "audio": True, "memory_step": False,
            "estimate": _magi2full_estimate(model_id, defaults, total, _user=user)}


def _magi2full_estimate(model_id: str, body: dict[str, Any], total: int,
                        _user: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    from shutter.families.magi2full import (
        SSD_GB_PER_SEC, chunk_defaults, default_dense_bits, default_resident_layers, estimate_breakdown,
        estimated_seconds, safe_budget_bytes)
    v = {**MAGI2FULL_DEFAULTS, **(_user or {}),
         **{k: x for k, x in _clean_values(body or {}).items() if k in MAGI2FULL_FIELDS}}
    lim = LIMITS_MAGI2FULL
    issues = []
    for k in ("width", "height"):
        x = int(v[k])
        if x % 16 or not lim["min_side"] <= x <= lim["max_side"]:
            fix = min(lim["max_side"], max(lim["min_side"], int(x // 16) * 16))
            issues.append({"field": k, "message": f"{k.capitalize()} must be a multiple of 16 between "
                           f"{lim['min_side']} and {lim['max_side']}; it would be made {fix}.", "fix": fix})
    f = int(v["frames"])
    if (f - 1) % 4 or not lim["frames_min"] <= f <= lim["frames_max"]:
        fix = min(lim["frames_max"], max(lim["frames_min"], (f - 1) // 4 * 4 + 1))
        issues.append({"field": "frames", "message": f"Frames at 12.5 fps must be 4n+1 between "
                       f"{lim['frames_min']} and {lim['frames_max']} (for example 65 = 5.2 s); it would be made {fix}.",
                       "fix": fix})
    steps = int(v["steps"])
    if not lim["steps_min"] <= steps <= lim["steps_max"]:
        issues.append({"field": "steps", "message": "Steps should be between 1 and 100.",
                       "fix": min(lim["steps_max"], max(lim["steps_min"], steps))})
    h, w, f = int(v["height"]), int(v["width"]), int(v["frames"])
    fps = float(MAGI2FULL_DEFAULTS["fps"])
    resident = default_resident_layers(total)
    moe_chunk, mhc_chunk = chunk_defaults(total)
    br = estimate_breakdown(w, h, max(1, f) / fps, fps, steps=steps, resident_layers=resident,
                            dense_bits=default_dense_bits(), moe_token_chunk=moe_chunk,
                            mhc_token_chunk=mhc_chunk)
    peak = int(br["peak_bytes"])
    sec = estimated_seconds(steps, resident)
    lab = f"About {cat._seconds(sec)} on this Mac (estimate)" if sec else ""
    warnings = ["MAGI-2 (full) runs without CFG: negative prompts and guidance are not used."]
    fit = {"level": "unknown", "reason": ""}
    if total:
        usable = max(0, total - cat.macos_baseline(total))
        safe = safe_budget_bytes(total)
        if peak > safe:
            fit = {"level": "no_fit", "reason": f"Needs about {peak / GB:.1f} GB (an estimate); this Mac can give "
                   f"about {safe / GB:.0f} GB safely."}
            warnings.append(f"Likely too big for this Mac's memory (needs about {peak / GB:.1f} GB). Try a smaller "
                            "size, a shorter clip, resident_layers 0 or dense_bits 8.")
        elif peak > usable - 2 * cat.EVERYDAY_APPS:
            fit = {"level": "barely", "reason": f"About {peak / GB:.1f} GB (an estimate): tight on this Mac."}
            warnings.append("Tight on this Mac's memory. Close other apps first.")
        else:
            fit = {"level": "recommended", "reason": f"About {peak / GB:.1f} GB (an estimate)."}
    return {"seconds": sec, "label": lab, "measured": False,
            "basis": f"estimated from the 37 GB dense weights, 36 SSD-streamed mxfp4 expert layers and the engine's "
                     f"{SSD_GB_PER_SEC} GB/s streaming rate; not measured yet",
            "peak_bytes": peak, "fit": fit, "warnings": warnings, "issues": issues,
            "tokens": br["tokens"], "frames_out": br["frames"]}


def _ltx25_user(spec: dict[str, Any]) -> dict[str, Any]:
    opts = spec.get("options") or {}
    return {k: v for k, v in _from_options(opts, list(opts.get("user_keys") or [])).items() if k in LTX25_FIELDS}


def _ltx25_options(model_id: str, spec: dict[str, Any], total: int) -> dict[str, Any]:
    user = _ltx25_user(spec)
    defaults = {**LTX25_DEFAULTS, **user}
    return {"model": model_id, "kind": "video", "editable": True, "defaults": defaults,
            "mac_defaults": dict(LTX25_DEFAULTS), "user_defaults": user, "sizes": LTX25_SIZES,
            "limits": dict(LIMITS_LTX25), "audio": True, "memory_step": True,
            "estimate": _ltx25_estimate(model_id, defaults, total, _user=user)}


def _ltx25_estimate(model_id: str, body: dict[str, Any], total: int,
                    _user: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    v = {**LTX25_DEFAULTS, **(_user or {}),
         **{k: x for k, x in _clean_values(body or {}).items() if k in LTX25_FIELDS}}
    lim = LIMITS_LTX25
    issues = []
    for k in ("width", "height"):
        x = int(v[k])
        if x % 64 or not lim["min_side"] <= x <= lim["max_side"]:
            fix = min(lim["max_side"], max(lim["min_side"], x // 64 * 64))
            issues.append({"field": k, "message": f"{k.capitalize()} must be a multiple of 64 between "
                           f"{lim['min_side']} and {lim['max_side']}; it would be made {fix}.", "fix": fix})
    f = int(v["frames"])
    if (f - 1) % 8 or not lim["frames_min"] <= f <= lim["frames_max"]:
        fix = min(lim["frames_max"], max(lim["frames_min"], (f - 1) // 8 * 8 + 1))
        issues.append({"field": "frames", "message": f"Frames must be 8n+1 between {lim['frames_min']} and "
                       f"{lim['frames_max']} (for example 97 = 4 s); it would be made {fix}.", "fix": fix})
    steps = int(v["steps"])
    if not lim["steps_min"] <= steps <= lim["steps_max"]:
        issues.append({"field": "steps", "message": "Steps should be between 1 and 8: the distilled schedule has 8 "
                       "+ 3 values.", "fix": min(lim["steps_max"], max(lim["steps_min"], steps))})
    h, w, f = int(v["height"]), int(v["width"]), int(v["frames"])
    peak, fit = (cat.request_peak(model_id, total, h, w, f, False) if total and h > 0 and w > 0
                 else (0, {"level": "unknown", "reason": ""}))
    warnings = []
    usable = max(0, total - cat.macos_baseline(total)) if total else 0
    if peak and usable:
        if peak > usable:
            warnings.append(f"Likely too big for this Mac's memory (needs about {peak / GB:.1f} GB). It can still "
                            "be tried: the memory watchdog stops it before the Mac runs out.")
        elif peak + cat.EVERYDAY_APPS > usable:
            warnings.append("Tight on this Mac's memory. Close other apps first.")
    return {"seconds": None, "label": "", "measured": False, "basis": "",
            "peak_bytes": int(peak or 0), "fit": fit or {"level": "unknown", "reason": ""},
            "warnings": warnings, "issues": issues}


def _magi2_user(spec: dict[str, Any]) -> dict[str, Any]:
    opts = dict(spec.get("options") or {})
    return {k: v for k, v in _from_options(opts, list(opts.get("user_keys") or [])).items() if k in MAGI2_FIELDS}


def _magi2_options(cfg: Config, model_id: str, spec: dict[str, Any], total: int) -> dict[str, Any]:
    user = _magi2_user(spec)
    defaults = {**MAGI2_DEFAULTS, **user}
    return {"model": model_id, "kind": "video", "editable": True, "defaults": defaults, "mac_defaults": MAGI2_DEFAULTS,
            "user_defaults": user, "sizes": MAGI2_SIZES, "limits": LIMITS_MAGI2,
            # the app hides frames / duration / tiled decode / memory step and shows "10 s, with sound"
            "audio": True, "fixed_frames": 125, "clip_seconds": 10.0, "memory_step": False,
            "estimate": _magi2_estimate(model_id, defaults, total, _user=user)}


def _magi2_estimate(model_id: str, body: dict[str, Any], total: int,
                    _user: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    from shutter.adapters.magi2 import chunk_for, peak_bytes, seconds_per_step
    v = {**MAGI2_DEFAULTS, **(_user or {}),
         **{k: x for k, x in _clean_values(body or {}).items() if k in MAGI2_FIELDS}}
    lim = LIMITS_MAGI2
    issues = []
    for k in ("width", "height"):
        x = v[k]
        if x % 16 or not lim["min_side"] <= x <= lim["max_side"]:
            fix = min(lim["max_side"], max(lim["min_side"], int(x // 16) * 16))
            issues.append({"field": k, "message": f"{k.capitalize()} must be a multiple of 16 between "
                           f"{lim['min_side']} and {lim['max_side']}; it would be made {fix}.", "fix": fix})
    for k in ("steps", "guidance", "audio_guidance", "shift"):
        lo, hi = lim[f"{k}_min"], lim[f"{k}_max"]
        if not lo <= v[k] <= hi:
            name = "Audio guidance" if k == "audio_guidance" else k.capitalize()
            issues.append({"field": k, "message": f"{name} should be between {lo:g} and {hi:g}.",
                           "fix": min(hi, max(lo, v[k]))})
    h, w = int(v["height"]), int(v["width"])
    peak = peak_bytes(h, w, chunk_for(total)) if h > 0 and w > 0 else 0
    sec = round(seconds_per_step(h, w) * int(v["steps"])) if h > 0 and w > 0 else None
    lab = f"About {cat._seconds(sec)} on this Mac (estimate)" if sec else ""
    warnings = ["Clips are always 10 seconds, with sound."]
    fit = {"level": "unknown", "reason": ""}
    usable = max(0, total - cat.macos_baseline(total)) if total else 0
    if peak and usable:
        if peak > usable:
            fit = {"level": "no_fit", "reason": f"Needs about {peak / GB:.1f} GB (an estimate); this Mac can give "
                   f"about {usable / GB:.0f} GB."}
            warnings.append(f"Likely too big for this Mac's memory (needs about {peak / GB:.1f} GB). It can still "
                            "be tried: the memory watchdog stops it before the Mac runs out.")
        elif peak + cat.EVERYDAY_APPS > usable:
            fit = {"level": "barely", "reason": f"About {peak / GB:.1f} GB (an estimate): tight on this Mac."}
            warnings.append("Tight on this Mac's memory. Close other apps first.")
        else:
            fit = {"level": "recommended", "reason": f"About {peak / GB:.1f} GB (an estimate)."}
    return {"seconds": sec, "label": lab, "measured": False,
            "basis": "scaled from MAGI-2 forward passes measured on an M5 Max",
            "peak_bytes": int(peak), "fit": fit, "warnings": warnings, "issues": issues}


def request_options(cfg: Config, model_id: str, total_bytes: Optional[int] = None) -> dict[str, Any]:
    out = _request_options(cfg, model_id, total_bytes)
    rec = RECOMMENDED_MODE.get(str(_spec(cfg, model_id).get("adapter") or ""))
    if rec:
        out["recommended_mode"] = rec
    return out


def _qwen_edit_options(cfg: Config, model_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Qwen-Image-Edit: 1-3 pictures to edit (required), the portrait preset, preserve_face and the skin LoRA strength.
    Size, steps and guidance are not offered: the output keeps the first picture's shape (1 MP) and the speed preset
    sets the steps, so nothing is sent unless the person changes these controls."""
    from shutter.adapters.qwenimage import PORTRAIT_SKIN_STRENGTH, QwenImageEditAdapter
    opts = dict(spec.get("options") or {})
    skin = None
    try:
        skin = QwenImageEditAdapter(model_id, Path(str(spec.get("dir") or ".")).expanduser(), opts).skin_path({})
    except Exception:  # noqa: BLE001 - the controls still show; the run notes say what is missing
        pass
    return {"model": model_id, "kind": "image", "editable": False, "defaults": {}, "mac_defaults": {},
            "user_defaults": {}, "sizes": [], "limits": dict(LIMITS_IMAGE, count_max=4), "styles": [],
            "lora": True, "references": 3, "references_required": True, "texture_fix": False,
            "texture_fix_default": False, "realism_lora": False, "realism_lora_default": False, "vae": None,
            # portrait preset (adapter param preset): skin LoRA + preserve_face full; both can be changed
            "portrait": True,
            "portrait_default": str(opts.get("default_preset") or "none").lower() == "portrait",
            "preserve_face_choices": [{"id": "off", "label": "Off"}, {"id": "full", "label": "Full"},
                                      {"id": "detail", "label": "Detail"}],
            "preserve_face_default": "off", "portrait_preserve_face": "full",
            "skin_strength_default": float(opts.get("skin_strength", PORTRAIT_SKIN_STRENGTH)),
            "skin_strength_min": 0.0, "skin_strength_max": 1.5,
            "skin_lora_installed": bool(skin), "estimate": None}


def _vsr_options(cfg: Config, model_id: str, spec: dict[str, Any], total: int) -> dict[str, Any]:
    """Kandinsky VSR (clip upscaling): the clip, the factor and three expert choices (memory plan, decode order,
    attention, precision). Nothing is editable in the Wan sense; the estimate follows the clip (POST .../estimate with
    {video, upscale_factor, memory, decode, attention, precision})."""
    from shutter.adapters.kandinsky_vsr import PLAN_LABELS, PLAN_ORDER
    return {"model": model_id, "kind": "video", "editable": False, "defaults": {}, "mac_defaults": {},
            "user_defaults": {}, "sizes": [], "limits": {}, "video_upscale": True,
            "factors": [{"id": "2", "label": "x2"}, {"id": "2.25", "label": "x2.25 (480p to 1080p)"},
                        {"id": "4", "label": "x4"}],
            "memory_choices": [{"id": "auto", "label": "Automatic"}]
                              + [{"id": p, "label": PLAN_LABELS[p]} for p in PLAN_ORDER],
            "decode_choices": [{"id": "canvas", "label": "Fast"}, {"id": "tiles", "label": "Reference (slower)"}],
            "attention_choices": [{"id": "dense", "label": "Full"},
                                  {"id": "nabla", "label": "Sparse, as released (a little slower)"}],
            "precision_choices": [{"id": "auto", "label": "Automatic"}, {"id": "bf16", "label": "Full"},
                                  {"id": "8bit", "label": "8-bit (less memory, near identical)"},
                                  {"id": "4bit", "label": "4-bit (least memory, slightly softer)"}],
            "estimate": _vsr_estimate(cfg, model_id, {}, total)}


def _vsr_estimate(cfg: Config, model_id: str, body: dict[str, Any], total: int) -> dict[str, Any]:
    """Time, memory plan and fit for upscaling one clip (the clip given as `video`, or the 5 s 512x768 example)."""
    from shutter.adapters.kandinsky_vsr import PLAN_LABELS, KandinskyVSRAdapter
    from shutter.types import JobRequest
    spec = _spec(cfg, model_id)
    a = KandinskyVSRAdapter(model_id, Path(str(spec.get("dir") or "/nonexistent")).expanduser(),
                            dict(spec.get("options") or {}))
    params: dict[str, Any] = {}
    for k in ("upscale_factor", "memory", "decode", "attention", "precision"):
        v = (body or {}).get(k)
        if v not in (None, "", "auto") or (k == "memory" and v):
            params[k] = v
    inputs: dict[str, Any] = {}
    video = str((body or {}).get("video") or "").strip()
    clip_known = False
    if video and Path(video).expanduser().exists():
        inputs["video"] = str(Path(video).expanduser())
        clip_known = True
    elif not video:
        params.update(input_size="512x768", input_frames=121)
    if total:
        params.setdefault("total_bytes", total)
    req = JobRequest(model=model_id, params=params, inputs=inputs)
    empty = {"seconds": None, "label": "", "measured": False, "basis": "", "peak_bytes": 0,
             "fit": {"level": "unknown", "reason": ""}, "warnings": [], "issues": []}
    try:
        s = a.settings_for(req)
    except ValueError as ex:
        return {**empty, "issues": [{"field": "video", "message": str(ex), "fix": None}]}
    if video and not clip_known:
        return {**empty, "issues": [{"field": "video", "message": "Clip not found.", "fix": None}]}
    c = a.clip_facts(req)
    try:
        pick = a.choose_plan(req, s)
    except ValueError as ex:
        return {**empty, "fit": {"level": "no_fit", "reason": str(ex)}, "warnings": [str(ex)],
                "clip": _clip_dict(a, req, s, c, None)}
    plan = pick["plan"]
    t = a.seconds_for(req, plan, s)
    peak = pick["peaks"][plan]
    warnings = []
    if pick["why"] == "not enough free memory right now":
        warnings.append("Not enough free memory right now even for the lowest memory plan: it waits until other "
                        "apps free some, or close a big app.")
    elif pick["why"]:
        warnings.append(f"{PLAN_LABELS.get(s['memory'], s['memory'])} needs more memory than this Mac has: it runs "
                        "with the least memory plan.")
    if int(c.get("frames") or 0) > 121:
        warnings.append("The model was trained on 5 s clips; longer clips take longer and use more memory.")
    mins = max(1, round(t["seconds"] / 60))
    label = f"About {mins} min on this Mac (estimate)"
    fit = {"level": "recommended" if plan == "full" else "barely",
           "reason": f"Peak about {peak / GB:.1f} GB: {PLAN_LABELS[plan].lower()} plan."}
    return {"seconds": t["seconds"], "label": label, "measured": False,
            "basis": "scaled from runs on a 64 GB Mac Studio M5 Max", "peak_bytes": int(peak), "fit": fit,
            "warnings": warnings, "issues": [], "clip": _clip_dict(a, req, s, c, plan)}


def _clip_dict(a: Any, req: Any, s: dict[str, Any], c: dict[str, Any], plan: Optional[str]) -> dict[str, Any]:
    from shutter.adapters.kandinsky_vsr import MAX_FRAMES, PLAN_LABELS, fit_frames_count
    F = min(MAX_FRAMES, fit_frames_count(int(c.get("frames") or 0)))
    fps = float(c.get("fps") or 24.0)
    sc = s["scale"]
    h, w = int(c["height"]), int(c["width"])
    if sc == 2.25:
        oh, ow = round(h * 1.125 / 16) * 32, round(w * 1.125 / 16) * 32
    else:
        oh, ow = int(h * sc), int(w * sc)
    return {"width": w, "height": h, "frames": int(c.get("frames") or 0), "frames_used": F,
            "seconds": round(F / fps, 1) if fps else None, "fps": fps, "out_width": ow, "out_height": oh,
            "plan": plan or "", "plan_label": (PLAN_LABELS.get(plan or "", "")
                                               + (", model in 8-bit" if plan in ("lean", "tight") and not s["bits_given"]
                                                  else ""))}


def _request_options(cfg: Config, model_id: str, total_bytes: Optional[int] = None) -> dict[str, Any]:
    spec = _spec(cfg, model_id)
    if spec.get("adapter") == "kandinsky-vsr":
        return _vsr_options(cfg, model_id, spec, cat.total_memory() if total_bytes is None else total_bytes)
    if spec.get("adapter") == "qwen-image-edit":
        return _qwen_edit_options(cfg, model_id, spec)
    if spec.get("adapter") == "magi2":
        return _magi2_options(cfg, model_id, spec, cat.total_memory() if total_bytes is None else total_bytes)
    if spec.get("adapter") == "magi2full":
        return _magi2full_options(model_id, spec, cat.total_memory() if total_bytes is None else total_bytes)

    if spec.get("adapter") == "magi2":
        return _magi2_options(cfg, model_id, spec, cat.total_memory() if total_bytes is None else total_bytes)
    if spec.get("adapter") == "ltx25":
        return _ltx25_options(model_id, spec, cat.total_memory() if total_bytes is None else total_bytes)
    if _is_image(spec):
        return _image_options(cfg, model_id, spec, cat.total_memory() if total_bytes is None else total_bytes)
    if spec.get("adapter") == "fasth3" and model_id in cat.CATALOG:
        total = cat.total_memory() if total_bytes is None else total_bytes
        from shutter.families.fasth3 import facerefine as FR
        opts = dict(spec.get("options") or {})
        offer = FR.offered(total)
        default = "off" if not offer else ("on" if opts.get("face_fix") is None
                                           else ["off", "on", "strong"][FR.strength_of(opts["face_fix"])])
        return {"model": model_id, "editable": False, "defaults": {}, "mac_defaults": {}, "user_defaults": {},
                "sizes": [], "limits": {}, "estimate": _fasth3_estimate(model_id, {}, total),
                # face fix: re-draws a small face at a bigger size (1 step; "strong" = 2). Offered and on where the
                # pass's measured peak fits this Mac with headroom; the run itself checks free memory again
                "face_fix": offer, "face_fix_default": default,
                "face_fix_note": _face_fix_note(FR),
                "face_fix_choices": [{"id": "off", "label": "Off"}, {"id": "on", "label": "On"},
                                     {"id": "strong", "label": "Stronger"}] if offer else []}
    if spec.get("adapter") != "wan":
        return {"model": model_id, "editable": False, "defaults": {}, "mac_defaults": {}, "user_defaults": {},
                "sizes": [], "limits": {}, "estimate": None}
    total = cat.total_memory() if total_bytes is None else total_bytes
    wcfg = _wan_config(cfg, model_id, spec)
    mac = _own_defaults(wcfg)
    if model_id in cat.CATALOG:
        mac.update(_from_options(cat.preset_for(model_id, total)["options"]))
    opts = dict(spec.get("options") or {})
    user = _from_options(opts, list(opts.get("user_keys") or []))
    defaults = {**mac, **user}
    return {"model": model_id, "editable": True, "defaults": defaults, "mac_defaults": mac, "user_defaults": user,
            "sizes": _sizes(wcfg), "limits": _limits(wcfg),
            "estimate": estimate(cfg, model_id, defaults, total_bytes=total, _wcfg=wcfg, _defaults=defaults)}


def _issues(v: dict[str, Any], lim: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    m = lim.get("size_multiple") or 16
    for k in ("width", "height"):
        x = v[k]
        if x % m or x < lim["min_side"]:
            fix = max(lim["min_side"], int(round(x / m)) * m)
            out.append({"field": k, "message": f"{k.capitalize()} must be a multiple of {m} (at least "
                        f"{lim['min_side']}); it would be made {fix}.", "fix": fix})
    if lim.get("max_area") and v["width"] * v["height"] > lim["max_area"]:
        out.append({"field": "width", "message": "Bigger than this model's largest size; it would be scaled "
                    "down to fit.", "fix": None})
    f = v["frames"]
    if (f - 1) % 4 or not lim["frames_min"] <= f <= lim["frames_max"]:
        fix = min(lim["frames_max"], max(lim["frames_min"], (f - 1 + 2) // 4 * 4 + 1))
        out.append({"field": "frames", "message": f"Frames must be 4n+1 between {lim['frames_min']} and "
                    f"{lim['frames_max']} (for example 25, 49, 121).", "fix": fix})
    for k in ("steps", "guidance", "shift"):
        lo, hi = lim[f"{k}_min"], lim[f"{k}_max"]
        if not lo <= v[k] <= hi:
            out.append({"field": k, "message": f"{k.capitalize()} should be between {lo:g} and {hi:g}.",
                        "fix": min(hi, max(lo, v[k]))})
    return out


def estimate(cfg: Config, model_id: str, body: dict[str, Any], total_bytes: Optional[int] = None,
             _wcfg: Optional[dict[str, Any]] = None, _defaults: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    spec = _spec(cfg, model_id)
    if spec.get("adapter") == "magi2":
        return _magi2_estimate(model_id, body, cat.total_memory() if total_bytes is None else total_bytes,
                               _user=_magi2_user(spec))
    if spec.get("adapter") == "magi2full":
        return _magi2full_estimate(model_id, body or {}, cat.total_memory() if total_bytes is None else total_bytes,
                                   _user=_magi2full_user(spec))
    if spec.get("adapter") == "ltx25":
        return _ltx25_estimate(model_id, body, cat.total_memory() if total_bytes is None else total_bytes,
                               _user=_ltx25_user(spec))
    if spec.get("adapter") == "ideogram":
        return _ideogram_estimate(cfg, model_id, body or {},
                                  cat.total_memory() if total_bytes is None else total_bytes, _defaults)
    if spec.get("adapter") == "ideogram4mlx":
        return _ideogram4mlx_estimate(cfg, model_id, body or {},
                                      cat.total_memory() if total_bytes is None else total_bytes, _defaults)
    if _is_image(spec):
        return _image_estimate(cfg, model_id, body, cat.total_memory() if total_bytes is None else total_bytes,
                               _defaults)
    if spec.get("adapter") == "fasth3" and model_id in cat.CATALOG:
        return _fasth3_estimate(model_id, body or {}, cat.total_memory() if total_bytes is None else total_bytes)
    if spec.get("adapter") == "kandinsky-vsr":
        return _vsr_estimate(cfg, model_id, body or {}, cat.total_memory() if total_bytes is None else total_bytes)
    if spec.get("adapter") != "wan":
        return {"seconds": None, "label": "", "measured": False, "basis": "", "peak_bytes": 0,
                "fit": {"level": "unknown", "reason": ""}, "warnings": [], "issues": []}
    total = cat.total_memory() if total_bytes is None else total_bytes
    wcfg = _wcfg or _wan_config(cfg, model_id, spec)
    defaults = _defaults or request_options(cfg, model_id, total)["defaults"]
    v = {**defaults, **_clean_values(body or {})}
    lim = _limits(wcfg)
    issues = _issues(v, lim)
    h, w, f, steps, tiled = v["height"], v["width"], v["frames"], v["steps"], bool(v["vae_tile"])
    t = cat.expected_time(model_id, total, h=h, w=w, f=f, steps=steps, tiled=tiled) if model_id in cat.CATALOG \
        else {"seconds": None, "label": "", "measured": False, "basis": ""}
    peak, fit = cat.request_peak(model_id, total, h, w, f, tiled) if model_id in cat.CATALOG else (0, None)
    warnings = []
    usable = max(0, total - cat.macos_baseline(total)) if total else 0
    if peak and usable:
        if peak > usable:
            warnings.append(f"Likely too big for this Mac's memory (needs about {peak / GB:.1f} GB). It can still "
                            "be tried: the memory watchdog stops it before the Mac runs out.")
        elif peak + cat.EVERYDAY_APPS > usable:
            warnings.append("Tight on this Mac's memory. Close other apps first.")
    if not tiled and h * w >= 704 * 1280 and total and total < cat.SMALL_MAC_BYTES:
        warnings.append("Without the tiled decode a 704x1280 clip needs about 10 GB at the end. Turn on tiled "
                        "decode on this Mac.")
    return {"seconds": t["seconds"], "label": t["label"], "measured": t["measured"], "basis": t["basis"],
            "peak_bytes": int(peak or 0), "fit": fit or {"level": "unknown", "reason": ""},
            "warnings": warnings, "issues": issues}


def _face_fix_note(FR) -> str:
    """'Adds about 2 min on this Mac (estimate)' for the face fix, from the measured run scaled by GPU cores."""
    try:
        cores = int(cat.chip_info().get("gpu_cores") or 0)
    except Exception:
        cores = 0
    sec = FR.expected_seconds(1, cores)
    return f"Adds about {cat._seconds(sec)} on this Mac (estimate)." if sec else ""


def _fasth3_estimate(model_id: str, body: dict[str, Any], total: int) -> dict[str, Any]:
    """FastH3: time and memory for the request this Mac makes by default (or the size given), from the package's
    measured runs. Macs under 24 GB run the 16 GB profile (640x352, no 2x decoder)."""
    e = cat.CATALOG[model_id]
    h, w, f = cat.default_request_any(model_id, total) if total else (e.get("default_request") or (352, 640, 124))
    try:
        h, w = int(body.get("height") or h), int(body.get("width") or w)
        f = int(body.get("frames") or f)
    except (TypeError, ValueError):
        pass
    tiled = cat._default_tiled(e, total)
    t = cat.expected_time(model_id, total, h=h, w=w, f=f, tiled=tiled)
    peak, fit = cat.request_peak(model_id, total, h, w, f, tiled)
    warnings = []
    usable = max(0, total - cat.macos_baseline(total)) if total else 0
    if peak and usable:
        if peak > usable:
            warnings.append(f"Likely too big for this Mac's memory (needs about {peak / GB:.1f} GB). It can still "
                            "be tried: the memory watchdog stops it before the Mac runs out.")
        elif peak + cat.EVERYDAY_APPS > usable:
            warnings.append("Tight on this Mac's memory. Close other apps first.")
    if tiled:
        warnings.append("On this Mac FastH3 makes 640x352 clips (the 2x detail decoder needs more memory).")
    return {"seconds": t["seconds"], "label": t["label"], "measured": t["measured"], "basis": t["basis"],
            "peak_bytes": int(peak or 0), "fit": fit or {"level": "unknown", "reason": ""},
            "warnings": warnings, "issues": []}


def _vae_rows(cfg: Config, model_id: str, opts: dict[str, Any]) -> Optional[dict[str, Any]]:
    e = cat.CATALOG.get(model_id) or {}
    if not e.get("vae_choices"):
        return None
    try:
        folder: Optional[Path] = Path(cfg.model_dir(model_id))
    except Exception:
        folder = None
    return cat.vae_rows(folder, e, opts)


def set_vae(cfg: Config, model_id: str, choice: Any) -> dict[str, Any]:
    """Save the picture decoder for a model ("smooth" / "original"). It is a setting of its own, not one of the
    request defaults: "Reset to this Mac's defaults" leaves it. Returns the decoder rows (installed or not; the
    caller starts a download for one that is not)."""
    e = cat.CATALOG.get(model_id) or {}
    vc = e.get("vae_choices")
    if not vc:
        raise OptionsError("this model has no picture decoder choice")
    want = str(choice or "").strip().lower()
    if want not in vc["choices"]:
        raise OptionsError(f"vae must be one of: {', '.join(vc['choices'])}")
    cfg = Config.load(cfg.path)
    if model_id not in (cfg.models or {}):
        raise OptionsError("download the model first; its picture decoder can be changed after that")
    spec = dict(_spec(cfg, model_id))
    opts = dict(spec.get("options") or {})
    opts[vc["option"]] = want
    spec["options"] = opts
    cfg.models[model_id] = spec
    cfg.save()
    return _vae_rows(cfg, model_id, opts) or {}


def save_defaults(cfg: Config, model_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Save the person's own defaults for a model (merged with any saved before)."""
    values = _clean_values(body or {})
    if not values:
        raise OptionsError("nothing to save")
    cfg = Config.load(cfg.path)
    spec = dict(_spec(cfg, model_id))
    if spec.get("adapter") not in ("wan", "magi2", "magi2full", "ltx25") and not _is_image(spec):
        raise OptionsError("this model has no editable defaults")
    if spec.get("adapter") == "magi2":
        values = {k: v for k, v in values.items() if k in MAGI2_FIELDS}
        if not values:
            raise OptionsError("nothing to save")
    elif spec.get("adapter") == "magi2full":
        values = {k: v for k, v in values.items() if k in MAGI2FULL_FIELDS}
        if not values:
            raise OptionsError("nothing to save")
    elif spec.get("adapter") == "ltx25":
        values = {k: v for k, v in values.items() if k in LTX25_FIELDS}
        if not values:
            raise OptionsError("nothing to save")
    elif spec.get("adapter") == "wan":
        values.pop("audio_guidance", None)
        if not values:
            raise OptionsError("nothing to save")
    if _is_image(spec):
        values = {k: v for k, v in values.items() if k in ("width", "height", "steps", "guidance")}
        if not values:
            raise OptionsError("nothing to save")
    opts = dict(spec.get("options") or {})
    new = _to_options(values)
    opts.update(new)
    opts["user_keys"] = sorted(set(opts.get("user_keys") or []) | set(new))
    spec["options"] = opts
    cfg.models[model_id] = spec
    cfg.save()
    return opts


def reset_defaults(cfg: Config, model_id: str, total_bytes: Optional[int] = None) -> dict[str, Any]:
    """Drop the person's saved defaults: this Mac's starting values again."""
    cfg = Config.load(cfg.path)
    spec = dict(_spec(cfg, model_id))
    opts = dict(spec.get("options") or {})
    for k in opts.pop("user_keys", []) or []:
        opts.pop(k, None)
    if model_id in cat.CATALOG:
        total = cat.total_memory() if total_bytes is None else total_bytes
        opts.update(cat.preset_for(model_id, total)["options"])
    spec["options"] = opts
    cfg.models[model_id] = spec
    cfg.save()
    return opts
