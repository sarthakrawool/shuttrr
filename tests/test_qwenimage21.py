"""Qwen-Image-2.1 through mflux: reference ordering, sizes, the two commands, count/seeds, estimates, a fake mflux
run end to end, and the catalog / request-option wiring. No MLX or weights needed: the adapter is a subprocess."""

from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest

from shutter.adapters import qwenimage21 as A
from shutter.core import catalog as cat
from shutter.core.config import Config
from shutter.core import request_options as RO
from shutter.types import Job, JobRequest

GB = 1024**3
#: a tiny valid PNG (2x2, RGBA)
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d494844520000000200000002080600000072b60d240000001549444154789c633c2127f79f818181810944"
    "8030001f120207eb09e0fd0000000049454e44ae426082")


def _adapter(tmp_path: Path, **options) -> A.QwenImage21Adapter:
    d = tmp_path / "Qwen-Image-2.1-mflux-q4"
    for sub, name in (("transformer", "config.json"), ("text_encoder", "config.json"), ("vae", "config.json"),
                      ("processor", "tokenizer.json")):
        (d / sub).mkdir(parents=True, exist_ok=True)
        (d / sub / name).write_text("{}")
    (d / "model_index.json").write_text("{}")
    # small stands-in for the shards, so weights_bytes and the text-encoder share have real numbers
    for sub, size in (("transformer", 400), ("text_encoder", 1000), ("vae", 200)):
        (d / sub / "w.safetensors").write_bytes(b"0" * size)
    return A.QwenImage21Adapter("qwen-image-2.1-q4", d, options)


def _fake_mflux(tmp_path: Path) -> Path:
    """A stand-in for mflux-generate-qwen-2.1: writes the PNG(s) mflux would, prints a step bar and the peak."""
    script = tmp_path / "mflux-fake"
    script.write_text(f"""#!{sys.executable}
import argparse, pathlib
p = argparse.ArgumentParser()
p.add_argument("--output"); p.add_argument("--seed", type=int, nargs="+", default=[42])
p.add_argument("--steps", type=int, default=40)
args, _ = p.parse_known_args()
out = pathlib.Path(args.output)
for i in range(args.steps):
    print(f"  {{i + 1}}/{{args.steps}}", flush=True)
for seed in args.seed:
    dest = out if len(args.seed) == 1 else out.with_name(f"{{out.stem}}_seed_{{seed}}{{out.suffix}}")
    dest.write_bytes(bytes.fromhex("{PNG.hex()}"))
print("Peak MLX memory: 12.00 GB", flush=True)
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _ctx(tmp_path: Path):
    class Ctx:
        work_dir = tmp_path / "work"
        def report(self, *a): pass
        def check_cancelled(self): pass
    return Ctx()


# ---- references and sizes

def test_reference_paths_in_order(tmp_path):
    a, b, c = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"
    for p in (a, b, c):
        p.write_bytes(PNG)
    req = JobRequest("m", prompt="x", inputs={"image": str(a), "image_3": str(c), "image_2": str(b)})
    assert A._reference_paths(req) == [str(a), str(b), str(c)]
    req = JobRequest("m", prompt="x", inputs={"image": str(a)}, params={"images": [str(b)]})
    assert A._reference_paths(req) == [str(a), str(b)]


def test_size_defaults_and_size_string(tmp_path):
    a = _adapter(tmp_path)
    assert a.size_for(JobRequest("m", prompt="x")) == (1024, 1024)
    assert a.size_for(JobRequest("m", prompt="x", params={"size": "768x768"})) == (768, 768)
    assert a.size_for(JobRequest("m", prompt="x", width=1152, height=896)) == (1152, 896)


# ---- commands

def test_command_text_to_image(tmp_path):
    a = _adapter(tmp_path)
    fake = _fake_mflux(tmp_path)
    a.options.update(t2i_bin=str(fake), edit_bin=str(fake))
    req = JobRequest("m", prompt="a puffin", steps=40, seed=7)
    cmd, info = a.command_for(req, tmp_path / "out.png")
    assert cmd[0] == str(fake) and "--base-model" in cmd and "--low-ram" in cmd
    assert cmd[cmd.index("--model") + 1] == str(a.model_dir)
    assert cmd[cmd.index("--width") + 1] == "1024" and cmd[cmd.index("--height") + 1] == "1024"
    assert cmd[cmd.index("--steps") + 1] == "40" and cmd[cmd.index("--guidance") + 1] == "1"
    assert info["role"] == "t2i" and info["seeds"] == [7]


def test_command_edit_uses_references(tmp_path):
    a = _adapter(tmp_path)
    fake = _fake_mflux(tmp_path)
    a.options.update(t2i_bin=str(fake), edit_bin=str(fake))
    p = tmp_path / "ref.png"
    p.write_bytes(PNG)
    req = JobRequest("m", prompt="make it night", inputs={"image": str(p)}, params={"low_ram": False})
    cmd, info = a.command_for(req, tmp_path / "out.png")
    assert "--image-paths" in cmd and cmd[cmd.index("--image-paths") + 1] == str(p)
    assert cmd[cmd.index("--output-resolution") + 1] == "1024"
    assert "--low-ram" not in cmd and "--vae-tiling" not in cmd   # tiling follows low_ram by default
    assert info["role"] == "edit" and info["references"] == [str(p)]


def test_command_edit_can_tile_without_low_ram(tmp_path):
    a = _adapter(tmp_path)
    fake = _fake_mflux(tmp_path)
    a.options.update(t2i_bin=str(fake), edit_bin=str(fake))
    p = tmp_path / "ref.png"
    p.write_bytes(PNG)
    req = JobRequest("m", prompt="x", inputs={"image": str(p)}, params={"low_ram": False, "vae_tiling": True})
    cmd, _ = a.command_for(req, tmp_path / "out.png")
    assert "--low-ram" not in cmd and "--vae-tiling" in cmd


def test_count_gives_successive_seeds(tmp_path):
    a = _adapter(tmp_path)
    fake = _fake_mflux(tmp_path)
    a.options.update(t2i_bin=str(fake), edit_bin=str(fake))
    cmd, info = a.command_for(JobRequest("m", prompt="x", seed=10, params={"count": 3}), tmp_path / "o.png")
    seeds = cmd[cmd.index("--seed") + 1:cmd.index("--seed") + 4]
    assert seeds == ["10", "11", "12"] and info["seeds"] == [10, 11, 12]


@pytest.mark.parametrize("params", [{"count": 0}, {"count": 9}, {"count": "x"}])
def test_bad_count_refused(tmp_path, params):
    a = _adapter(tmp_path)
    with pytest.raises(ValueError):
        a.count_for(JobRequest("m", prompt="x", params=params))


def test_side_must_be_a_multiple_of_32(tmp_path):
    a = _adapter(tmp_path)
    fake = _fake_mflux(tmp_path)
    a.options.update(t2i_bin=str(fake), edit_bin=str(fake))
    with pytest.raises(ValueError, match="multiple"):
        a.command_for(JobRequest("m", prompt="x", width=720, height=1280), tmp_path / "o.png")


def test_too_many_references(tmp_path):
    a = _adapter(tmp_path)
    fake = _fake_mflux(tmp_path)
    a.options.update(t2i_bin=str(fake), edit_bin=str(fake))
    pics = {}
    for i in range(11):
        p = tmp_path / f"r{i}.png"
        p.write_bytes(PNG)
        pics["image" if i == 0 else f"image_{i + 1}"] = str(p)
    with pytest.raises(ValueError, match="at most 10"):
        a.command_for(JobRequest("m", prompt="x", inputs=pics), tmp_path / "o.png")


# ---- estimate and run

def test_estimate_low_ram_is_smaller(tmp_path):
    a = _adapter(tmp_path)
    low = a.estimate(JobRequest("m", prompt="x", params={"low_ram": True}))
    resident = a.estimate(JobRequest("m", prompt="x", params={"low_ram": False}))
    assert low.peak < resident.peak and "low-ram" in low.note and "resident" in resident.note


def test_run_text_to_image(tmp_path):
    a = _adapter(tmp_path)
    fake = _fake_mflux(tmp_path)
    a.options.update(t2i_bin=str(fake), edit_bin=str(fake))
    out = tmp_path / "picture.png"
    res = a.run(Job(JobRequest("m", prompt="a puffin", steps=4, seed=1, output=str(out))), _ctx(tmp_path))
    assert Path(res["output"]) == out and out.read_bytes() == PNG
    assert res["width"] == 1024 and res["height"] == 1024 and res["steps"] == 4
    assert res["seeds"] == [1] and res["count"] == 1 and res["task"] == "t2i"
    assert res["peak_memory_bytes"] == int(12.0e9) and res["seconds_per_step"] > 0


def test_run_count_writes_seed_named_files(tmp_path):
    a = _adapter(tmp_path)
    fake = _fake_mflux(tmp_path)
    a.options.update(t2i_bin=str(fake), edit_bin=str(fake))
    out = tmp_path / "story.png"
    req = JobRequest("m", prompt="a puffin", steps=2, seed=5, output=str(out), params={"count": 2})
    res = a.run(Job(req), _ctx(tmp_path))
    assert res["count"] == 2
    assert [Path(p).name for p in res["outputs"]] == ["story_seed_5.png", "story_seed_6.png"]
    assert all(Path(p).exists() for p in res["outputs"])


def test_run_reports_a_failure(tmp_path):
    a = _adapter(tmp_path)
    bad = tmp_path / "mflux-bad"
    bad.write_text(f"#!{sys.executable}\nprint('boom')\nraise SystemExit(3)\n")
    bad.chmod(bad.stat().st_mode | stat.S_IEXEC)
    a.options.update(t2i_bin=str(bad), edit_bin=str(bad))
    with pytest.raises(RuntimeError, match="code 3"):
        a.run(Job(JobRequest("m", prompt="x", steps=2)), _ctx(tmp_path))


# ---- wiring

def test_registry_has_family_and_catalog_entry():
    from shutter.core.registry import BUILTIN_FAMILIES
    assert BUILTIN_FAMILIES["qwen-image-21"].endswith(":QwenImage21Adapter")
    e = cat.CATALOG["qwen-image-2.1-q4"]
    assert e["adapter"] == "qwen-image-21" and e["kind"] == "image"
    assert e["repo"] == "mflux-community/qwen-image-2-1-mflux-q4"
    assert len(e["files"]) == 21 and e["revision"] == "b6c0fc76350650482d13aea89b316c28cd487f7f"
    assert e["licence"]["name"] == "Qwen Research License Agreement"
    assert "non-commercial" in e["licence_note"]
    assert e["image_default_steps"] == 40 and e["image_default_size"] == (1024, 1024)


def test_request_options_expose_references_and_32_grid(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(RO, "estimate", lambda *a, **k: {})
    monkeypatch.setattr(RO, "_vae_rows", lambda *a, **k: [])
    cfg = Config(models={"qwen-image-2.1-q4": {"adapter": "qwen-image-21", "options": {}}})
    spec = cfg.models["qwen-image-2.1-q4"]
    opts = RO._image_options(cfg, "qwen-image-2.1-q4", spec, 64 * GB)
    assert opts["references"] == 10
    assert opts["limits"]["size_multiple"] == 32 and opts["limits"]["guidance_min"] == 1.0
    assert opts["defaults"]["guidance"] == 1.0 and opts["defaults"]["steps"] == 40
    assert opts["styles"] == []
    assert all(s["width"] % 32 == 0 and s["height"] % 32 == 0 for s in opts["sizes"])
