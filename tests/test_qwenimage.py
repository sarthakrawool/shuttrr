"""Qwen-Image-Edit family (shutter/families/qwenimage): names, schedule, packing, RoPE index, LoRA parsing, and the
memory steps on a tiny random transformer (every step bit-identical, with and without LoRAs)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from shutter.families.qwenimage import convert as C  # noqa: E402
from shutter.families.qwenimage import lora as L  # noqa: E402
from shutter.families.qwenimage import model as M  # noqa: E402
from shutter.families.qwenimage import processor as PR  # noqa: E402

TINY = {"num_layers": 3, "attention_head_dim": 32, "num_attention_heads": 2, "joint_attention_dim": 64,
        "axes_dims_rope": [8, 12, 12]}


# ---- names

def test_dit_names_from_mflux():
    assert C.dit_name("transformer_blocks.3.img_ff.mlp_in.weight") == "transformer_blocks.3.img_mlp.net.0.proj.weight"
    assert C.dit_name("transformer_blocks.3.img_ff.mlp_in") == "transformer_blocks.3.img_mlp.net.0.proj"
    assert C.dit_name("transformer_blocks.0.attn.attn_to_out.0.scales") == "transformer_blocks.0.attn.to_out.0.scales"
    assert C.dit_name("transformer_blocks.9.txt_mod_linear.bias") == "transformer_blocks.9.txt_mod.1.bias"
    assert C.dit_name("img_in.weight") == "img_in.weight"


def test_te_names_from_mflux():
    assert C.te_name("encoder.layers.4.mlp.up_proj.weight") == ("text_encoder", "layers.4.mlp.up_proj.weight")
    assert C.te_name("encoder.visual.merger.mlp_1.bias") == ("vision", "merger.mlp.2.bias")
    assert C.te_name("encoder.layers.0.self_attn.rotary_emb.inv_freq") is None


def test_stored_bits():
    assert C.stored_bits((3072, 576), (3072, 48)) == (6, 64)     # q6, in 3072
    assert C.stored_bits((3072, 12), (3072, 1)) == (6, 64)       # img_in, in 64
    assert C.stored_bits((3072, 768), (3072, 48)) == (8, 64)
    assert C.stored_bits((3072, 384), (3072, 48)) == (4, 64)


def test_model_names_match_lora_targets():
    blk = M.TransformerBlock(64, 2, 32)
    names = {k for k, _ in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(blk.parameters())}
    for t in L.BLOCK_TARGETS:
        assert f"{t}.weight" in names, t


# ---- schedule

def test_official_sigmas_match_diffusers_formula():
    s = PR.Schedule.official().sigmas(8, 4096)
    mu = 4096 * (0.9 - 0.5) / (8192 - 256) + (0.5 - (0.9 - 0.5) / (8192 - 256) * 256)
    lin = np.linspace(1.0, 1 / 8, 8)
    t = np.exp(mu) / (np.exp(mu) + (1 / lin - 1))
    om = 1 - t
    t = 1 - om / (om[-1] / (1 - 0.02))
    np.testing.assert_allclose(s[:-1], t, rtol=1e-5, atol=1e-6)
    assert s[-1] == 0 and abs(s[-2] - 0.02) < 1e-6 and s[0] == 1.0


def test_lightning_sigmas_are_shift_3():
    s = PR.Schedule.lightning().sigmas(8, 1234)
    lin = np.linspace(1.0, 1 / 8, 8)
    np.testing.assert_allclose(s[:-1], 3 * lin / (1 + 2 * lin), rtol=1e-5)


def test_output_size_and_dimensions():
    assert PR.calculate_dimensions(1024 * 1024, 1.0) == (1024, 1024)
    w, h = PR.output_size((941, 1672), None, None)
    assert w % 16 == 0 and h % 16 == 0 and abs(w * h - 1024 * 1024) < 0.05 * 1024 * 1024
    assert PR.output_size((100, 100), 777, 513) == (768, 512)


def test_pack_unpack_roundtrip():
    x = mx.random.normal((1, 16, 1, 32, 48))
    p = PR.pack(x, 32, 48)
    assert p.shape == (1, 16 * 24, 64)
    y = PR.unpack(p, 32 * 8, 48 * 8)
    assert mx.array_equal(x, y).item()


def test_rope_index_pictures_take_row_column():
    ids = [1, 2, M.IMAGE_TOKEN_ID, M.IMAGE_TOKEN_ID, M.IMAGE_TOKEN_ID, M.IMAGE_TOKEN_ID, 5, 6]
    pos = M.rope_index(ids, [(1, 4, 4)])          # 2x2 merged tokens
    assert pos.shape == (3, 8)
    np.testing.assert_array_equal(pos[:, :2], [[0, 1]] * 3)
    np.testing.assert_array_equal(pos[0, 2:6], [2, 2, 2, 2])
    np.testing.assert_array_equal(pos[1, 2:6], [2, 2, 3, 3])
    np.testing.assert_array_equal(pos[2, 2:6], [2, 3, 2, 3])
    np.testing.assert_array_equal(pos[:, 6:], [[4, 5]] * 3)


def test_dit_rope_text_starts_after_largest_picture():
    (ic, _), (tc, _) = M.dit_rope([(1, 4, 6), (1, 10, 2)], 3, (8, 12, 12))
    assert ic.shape == (24 + 20, 16) and tc.shape == (3, 16)
    # text position 0 is max(h//2, w//2) = 5 on every axis
    ang = 5 * (1.0 / 10000 ** (np.arange(0, 8, 2) / 8))
    np.testing.assert_allclose(np.array(tc)[0, :4], np.cos(ang), rtol=1e-5)


# ---- LoRA names

@pytest.mark.parametrize("name,expect", [
    ("transformer_blocks.12.attn.to_q.lora_down.weight", (12, "attn.to_q", "down")),
    ("diffusion_model.transformer_blocks.0.img_mlp.net.2.lora_B.weight", (0, "img_mlp.net.2", "up")),
    ("transformer.transformer_blocks.5.attn.to_out.0.alpha", (5, "attn.to_out.0", "alpha")),
    ("lora_unet_transformer_blocks_7_txt_mlp_net_0_proj.lora_down.weight", (7, "txt_mlp.net.0.proj", "down")),
    ("transformer_blocks.0.norm1.lora_A.weight", None),
])
def test_lora_target(name, expect):
    assert L.target(name) == expect


# ---- memory steps on a tiny build

def _tiny_build(tmp_path, bits=8):
    from mlx.utils import tree_flatten
    mx.random.seed(3)
    dit = M.QwenImageTransformer(**TINY)
    nn.quantize(dit, group_size=64, bits=bits, class_predicate=lambda p, m: isinstance(m, nn.Linear)
                and m.weight.shape[-1] % 64 == 0)
    params = {k: v.astype(mx.bfloat16) if v.dtype == mx.float32 else v for k, v in tree_flatten(dit.parameters())}
    d = tmp_path / "build"
    (d / "transformer").mkdir(parents=True)
    rest = {k: v for k, v in params.items() if not k.startswith("transformer_blocks.")}
    blocks = {k: v for k, v in params.items() if k.startswith("transformer_blocks.")}
    mx.save_safetensors(str(d / "transformer" / "rest.safetensors"), rest)
    mx.save_safetensors(str(d / "transformer" / "blocks-000.safetensors"), blocks)
    wmap = {**{k: "rest.safetensors" for k in rest}, **{k: "blocks-000.safetensors" for k in blocks}}
    (d / "transformer" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    (d / "qwenimage.json").write_text(json.dumps({"config_overrides": {"dit": TINY}}))
    return d


def _tiny_lora(tmp_path):
    rng = np.random.default_rng(0)
    t = {}
    for b in (0, 2):
        for mod in ("attn.to_q", "img_mlp.net.2", "attn.to_add_out"):
            out_d, in_d = (64, 256) if mod == "img_mlp.net.2" else (64, 64)
            t[f"transformer_blocks.{b}.{mod}.lora_down.weight"] = mx.array(rng.normal(0, 0.1, (4, in_d)).astype(np.float32))
            t[f"transformer_blocks.{b}.{mod}.lora_up.weight"] = mx.array(rng.normal(0, 0.1, (out_d, 4)).astype(np.float32))
            t[f"transformer_blocks.{b}.{mod}.alpha"] = mx.array(np.float32(4.0))
    p = tmp_path / "lora.safetensors"
    mx.save_safetensors(str(p), t)
    return str(p)


def _run(pipe, rung, loras, dtype=mx.float32, cfg=False):
    dit, runner, release = pipe.dit(rung)
    try:
        k = mx.random.key(1)
        hid = mx.random.normal((1, 32, 64), key=k).astype(dtype)
        txt = mx.random.normal((1, 9, 64), key=mx.random.key(2)).astype(dtype)
        rope = M.dit_rope([(1, 4, 4), (1, 4, 4)], 9, TINY["axes_dims_rope"])
        ts = mx.array([0.75], dtype=mx.float32)
        streams = [{"hidden": hid, "txt": txt, "rope": rope}]
        if cfg:
            streams.append({"hidden": hid, "txt": txt[:, :5], "rope": M.dit_rope([(1, 4, 4), (1, 4, 4)], 5,
                                                                                  TINY["axes_dims_rope"])})
        out = pipe._run_model(dit, runner, streams, 16, ts, loras)
        mx.eval(out)
        return [np.array(o.astype(mx.float32)) for o in out]
    finally:
        release()


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_memory_steps_bit_identical(tmp_path, dtype):
    from shutter.families.qwenimage.pipeline import QwenEditPipeline
    d = _tiny_build(tmp_path)
    pipe = QwenEditPipeline(d, "tiny")
    lp = _tiny_lora(tmp_path)
    base = {r: _run(pipe, r, {}, dtype, cfg=True) for r in ("resident", "staged", "stream_wide", "stream_tight",
                                                             "adaptive")}
    loras, _ = L.load_loras([{"path": lp, "strength": 0.8}])
    with_lora = {r: _run(pipe, r, loras, dtype, cfg=True) for r in ("resident", "stream_wide", "stream_tight",
                                                                    "adaptive")}
    for r, o in base.items():
        for a, b in zip(o, base["resident"]):
            assert np.array_equal(a, b), f"{r} differs from resident"
    for r, o in with_lora.items():
        for a, b in zip(o, with_lora["resident"]):
            assert np.array_equal(a, b), f"{r} with LoRA differs from resident"
    assert not np.array_equal(with_lora["resident"][0], base["resident"][0])     # the LoRA does something
    zero, _ = L.load_loras([{"path": lp, "strength": 0.0}])
    assert np.array_equal(_run(pipe, "stream_tight", zero, dtype)[0], base["resident"][0])


def test_lora_on_resident_then_off_restores_base(tmp_path):
    from shutter.families.qwenimage.pipeline import QwenEditPipeline
    d = _tiny_build(tmp_path)
    pipe = QwenEditPipeline(d, "tiny")
    lp = _tiny_lora(tmp_path)
    dit, _, _ = pipe.dit("resident")
    loras, _ = L.load_loras(lp)
    hid = mx.random.normal((1, 32, 64), key=mx.random.key(1))
    txt = mx.random.normal((1, 9, 64), key=mx.random.key(2))
    rope = M.dit_rope([(1, 4, 4), (1, 4, 4)], 9, TINY["axes_dims_rope"])
    ts = mx.array([0.5])
    s = [{"hidden": hid, "txt": txt, "rope": rope}]
    b0 = np.array(pipe._run_model(dit, None, s, 16, ts, {})[0])
    pipe._run_model(dit, None, s, 16, ts, loras)
    b1 = np.array(pipe._run_model(dit, None, s, 16, ts, {})[0])
    assert np.array_equal(b0, b1)


def test_convert_repacks_q6_without_requantising(tmp_path):
    """An mflux-style q6 transformer is copied byte for byte (renamed); --bits 4 requantises."""
    from mlx.utils import tree_flatten
    blk = M.TransformerBlock(64, 2, 32)
    nn.quantize(blk, group_size=64, bits=6, class_predicate=lambda p, m: isinstance(m, nn.Linear))
    src = tmp_path / "src"
    (src / "transformer").mkdir(parents=True)
    flat = dict(tree_flatten(blk.parameters()))
    mflux = {}
    for k, v in flat.items():
        k2 = (k.replace("attn.to_out.0.", "attn.attn_to_out.0.").replace("img_mlp.net.0.proj.", "img_ff.mlp_in.")
              .replace("img_mlp.net.2.", "img_ff.mlp_out.").replace("txt_mlp.net.0.proj.", "txt_ff.mlp_in.")
              .replace("txt_mlp.net.2.", "txt_ff.mlp_out.").replace("img_mod.1.", "img_mod_linear.")
              .replace("txt_mod.1.", "txt_mod_linear."))
        mflux["transformer_blocks.0." + k2] = v.astype(mx.bfloat16) if v.dtype == mx.float32 else v
    mx.save_safetensors(str(src / "transformer" / "0.safetensors"), mflux)
    out = tmp_path / "out"
    info = C.convert_transformer(src, out, None, log=lambda *_: None)
    assert info["source_bits"] == [6] and not info["requantised"]
    got = mx.load(str(out / "transformer" / "blocks-000.safetensors"))
    for k, v in flat.items():
        name = "transformer_blocks.0." + k
        assert mx.array_equal(got[name], mflux[[m for m in mflux if C.dit_name(m) == name][0]]).item(), name
    out4 = tmp_path / "out4"
    info4 = C.convert_transformer(src, out4, 4, log=lambda *_: None)
    assert info4["requantised"] and info4["layers_by_bits"] == {4: 12, 6: 2}     # img_mod / txt_mod keep 6-bit


def test_catalog_download_checks_pins_converts_and_registers(tmp_path, monkeypatch):
    """The catalog install: fetch the pinned source files + the LoRA, refuse a mismatch, convert, register."""
    import hashlib
    from shutter.core import catalog as CAT
    from shutter.core.config import Config
    blobs = {"transformer/0.safetensors": b"t" * 100, "text_encoder/0.safetensors": b"e" * 50,
             "vae/0.safetensors": b"v" * 30, "tokenizer/tokenizer.json": b"{}"}
    lora = {"L.safetensors": b"l" * 20}
    skin = {"skin.safetensors": b"s" * 12}
    pin = lambda d: [{"path": k, "size": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in d.items()]
    e = dict(CAT.CATALOG["qwen-image-edit-2511"], source_files=pin(blobs), lora_files=pin(lora), built_size_gb=0.0,
             extra_loras=[{"repo": "skin/repo", "revision": "r1", "files": pin(skin)}])
    monkeypatch.setitem(CAT.CATALOG, "qwen-image-edit-2511", e)
    cfg = Config(home=str(tmp_path / "home"))
    cfg.ensure_dirs()
    calls = []

    def fetch(repo, folder, revision, only):
        calls.append((repo, revision))
        src = lora if repo == e["lora_repo"] else skin if repo == "skin/repo" else blobs
        for k in only:
            (folder / k).parent.mkdir(parents=True, exist_ok=True)
            (folder / k).write_bytes(src[k])

    def fake_convert(src, out, bits, te_bits, tok, log=print):
        assert te_bits == (8,) and tok.name == "tokenizer.json" and bits is None
        for d in ("transformer", "text_encoder", "vision", "vae", "tokenizer"):
            (out / d).mkdir(parents=True, exist_ok=True)
        (out / "tokenizer" / "tokenizer.json").write_text("{}")
        (out / "qwenimage.json").write_text("{}")
    monkeypatch.setattr("shutter.families.qwenimage.convert.convert", fake_convert)
    dest = tmp_path / "build"
    done = CAT._download_and_convert_qwen("qwen-image-edit-2511", cfg, e, dest, on_progress=None, fetch=fetch,
                                          poll_s=0.05)
    assert done["state"] == "done" and (dest / "lora" / "L.safetensors").read_bytes() == b"l" * 20
    assert calls == [(e["repo"], e["source_revision"]), (e["lora_repo"], e["lora_revision"]), ("skin/repo", "r1")]
    assert (dest / "lora" / "skin.safetensors").read_bytes() == b"s" * 12
    assert any("skin/repo" in n for n in done["notes"])
    assert Config.load(cfg.path).models["qwen-image-edit-2511"]["adapter"] == "qwen-image-edit"
    # run again: everything is there and checked, nothing is fetched
    calls.clear()
    CAT._download_and_convert_qwen("qwen-image-edit-2511", cfg, e, dest, on_progress=None, fetch=fetch, poll_s=0.05)
    assert calls == []
    # an existing build without the skin LoRA gets just that file; a bad one is a note, not a failure
    (dest / "lora" / "skin.safetensors").unlink()
    CAT._download_and_convert_qwen("qwen-image-edit-2511", cfg, e, dest, on_progress=None, fetch=fetch, poll_s=0.05)
    assert calls == [("skin/repo", "r1")] and (dest / "lora" / "skin.safetensors").exists()
    (dest / "lora" / "skin.safetensors").unlink()
    eb = dict(e, extra_loras=[{"repo": "skin/repo", "revision": "r1",
                               "files": [dict(pin(skin)[0], sha256="0" * 64)]}])
    shutil_rm = __import__("shutil").rmtree
    shutil_rm(CAT.models_home(cfg) / e["source_folder"] / "_lora", ignore_errors=True)
    d3 = CAT._download_and_convert_qwen("qwen-image-edit-2511", cfg, eb, dest, on_progress=None, fetch=fetch,
                                        poll_s=0.05)
    assert d3["state"] == "done" and any("preserve_face only" in n for n in d3["notes"])
    # a corrupted file is refused
    bad = dict(blobs, **{"vae/0.safetensors": b"x" * 30})
    e2 = dict(e, source_files=pin(blobs))

    def fetch_bad(repo, folder, revision, only):
        src = lora if repo == e["lora_repo"] else bad
        for k in only:
            (folder / k).parent.mkdir(parents=True, exist_ok=True)
            (folder / k).write_bytes(src[k])
    import shutil
    shutil.rmtree(dest)
    shutil.rmtree(CAT.models_home(cfg) / e["source_folder"])
    with pytest.raises(CAT.DownloadError, match="pinned files"):
        CAT._download_and_convert_qwen("qwen-image-edit-2511", cfg, e2, tmp_path / "b2", on_progress=None,
                                       fetch=fetch_bad, poll_s=0.05)
