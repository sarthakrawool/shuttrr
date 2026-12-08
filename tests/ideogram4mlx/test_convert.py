"""Ideogram 4.6 MLX conversion tests on a tiny synthetic checkpoint.

The real checkpoint is 35 GB and private; these fixtures use the same names, a two-layer
stack and shapes divisible by the group size, so the policy, sharding, index, quantisation
and verification code all run in a second.
"""

from __future__ import annotations

import json

import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn  # noqa: E402

from shutter.families.ideogram4mlx import convert as C  # noqa: E402
from shutter.families.ideogram4mlx import weights as W  # noqa: E402


# ---------------------------------------------------------------------------
# fixture: the released layout in miniature
# ---------------------------------------------------------------------------

def _write_source(root, layers=2):
    root.mkdir(parents=True, exist_ok=True)
    for name in ("transformer", "text_encoder", "vae", "tokenizer", "scheduler", "model_licenses"):
        (root / name).mkdir()
    (root / "model_index.json").write_text('{"_class_name": "Ideogram46Pipeline"}')
    (root / "tokenizer" / "tokenizer.json").write_text('{"model": "tiny"}')
    (root / "scheduler" / "scheduler_config.json").write_text('{"_class_name": "FlowMatchEulerDiscreteScheduler"}')
    (root / "model_licenses" / "LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL").write_text("non-commercial")
    (root / "transformer" / "config.json").write_text(json.dumps({"num_layers": layers, "in_channels": 128}))

    mx.random.seed(7)
    emb, inter, adaln = 64, 128, 64
    t = {}

    def rnd(*shape):
        return mx.random.normal(shape).astype(mx.bfloat16)

    for i in range(layers):
        p = f"layers.{i}."
        t[p + "attention.to_q.weight"] = rnd(emb, emb)
        t[p + "attention.to_k.weight"] = rnd(emb, emb)
        t[p + "attention.to_v.weight"] = rnd(emb, emb)
        t[p + "attention.to_out.0.weight"] = rnd(emb, emb)
        t[p + "attention.norm_q.weight"] = mx.ones((emb,), dtype=mx.bfloat16)
        t[p + "attention.norm_k.weight"] = mx.ones((emb,), dtype=mx.bfloat16)
        t[p + "feed_forward.w1.weight"] = rnd(inter, emb)
        t[p + "feed_forward.w2.weight"] = rnd(emb, inter)
        t[p + "feed_forward.w3.weight"] = rnd(inter, emb)
        t[p + "adaln_modulation.weight"] = rnd(4 * emb, adaln)
        t[p + "adaln_modulation.bias"] = mx.zeros((4 * emb,), dtype=mx.bfloat16)
        t[p + "attention_norm1.weight"] = mx.ones((emb,), dtype=mx.bfloat16)
        t[p + "attention_norm2.weight"] = mx.ones((emb,), dtype=mx.bfloat16)
        t[p + "ffn_norm1.weight"] = mx.ones((emb,), dtype=mx.bfloat16)
        t[p + "ffn_norm2.weight"] = mx.ones((emb,), dtype=mx.bfloat16)
        t[p + "scale_shift_table"] = mx.zeros((2, emb), dtype=mx.bfloat16)

    t["adaln_proj.weight"] = rnd(emb, adaln)
    t["adaln_proj.bias"] = mx.zeros((emb,), dtype=mx.bfloat16)
    t["adaln_norm.weight"] = mx.ones((adaln,), dtype=mx.bfloat16)
    t["llm_cond_proj.weight"] = rnd(emb, adaln)
    t["llm_cond_proj.bias"] = mx.zeros((emb,), dtype=mx.bfloat16)
    t["llm_cond_norm.weight"] = mx.ones((adaln,), dtype=mx.bfloat16)
    t["input_proj.weight"] = rnd(emb, 128)
    t["input_proj.bias"] = mx.zeros((emb,), dtype=mx.bfloat16)
    t["ref_latent_proj.weight"] = rnd(emb, 128)
    t["ref_latent_proj.bias"] = mx.zeros((emb,), dtype=mx.bfloat16)
    t["final_layer.adaln_modulation.weight"] = rnd(2 * emb, adaln)
    t["final_layer.adaln_modulation.bias"] = mx.zeros((2 * emb,), dtype=mx.bfloat16)
    t["final_layer.linear.weight"] = rnd(8, emb)
    t["final_layer.linear.bias"] = mx.zeros((8,), dtype=mx.bfloat16)
    t["t_embedding.mlp_in.weight"] = rnd(emb, emb)
    t["t_embedding.mlp_in.bias"] = mx.zeros((emb,), dtype=mx.bfloat16)
    t["t_embedding.mlp_out.weight"] = rnd(emb, emb)
    t["t_embedding.mlp_out.bias"] = mx.zeros((emb,), dtype=mx.bfloat16)
    t["embed_image_indicator.weight"] = rnd(2, emb)
    t["reference_latent_indicator.weight"] = rnd(2, emb)

    names = sorted(t)
    cut = len(names) // 3  # deliberately split a block across the two source shards
    shards = {
        "diffusion_pytorch_model-00001-of-00002.safetensors": names[:cut],
        "diffusion_pytorch_model-00002-of-00002.safetensors": names[cut:],
    }
    weight_map = {}
    for fname, chunk in shards.items():
        mx.save_safetensors(str(root / "transformer" / fname), {n: t[n] for n in chunk})
        weight_map.update({n: fname for n in chunk})
    (root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}))

    te = {
        "language_model.embed_tokens.weight": rnd(32, 16),
        "language_model.layers.0.self_attn.q_proj.weight": rnd(16, 16),
        "language_model.layers.1.self_attn.q_proj.weight": rnd(16, 16),
        "language_model.norm.weight": mx.ones((16,), dtype=mx.bfloat16),
        "visual.blocks.0.attn.qkv.weight": rnd(48, 16),
    }
    mx.save_safetensors(str(root / "text_encoder" / "model.safetensors"), te)
    vae = {
        "decoder.conv_in.weight": rnd(8, 4, 3, 3),
        "decoder.norm_out.weight": mx.ones((8,), dtype=mx.bfloat16),
        "encoder.conv_in.weight": rnd(8, 4, 3, 3),
    }
    mx.save_safetensors(str(root / "vae" / "diffusion_pytorch_model.safetensors"), vae)
    return root, t


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return _write_source(tmp_path_factory.mktemp("ideogram4mlx-src"))


@pytest.fixture(scope="module")
def builds(source, tmp_path_factory):
    src, _ = source
    root = tmp_path_factory.mktemp("ideogram4mlx-builds")
    out = {}
    for bits in (8, 4, None):
        path = root / C.BUILDS[bits]
        info = C.build(src, path, bits, log=lambda *_: None)
        check = C.verify_build(src, path, log=lambda *_: None)
        out[bits] = (path, info, check)
    return out


def header(folder):
    with W.Component(folder).tensor_index() as ix:
        return {n: (tuple(e.shape), e.dtype) for n, e in ix.entries.items()}


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------

def test_quant_bits_policy():
    assert C.quant_bits("layers.3.attention.to_q.weight", 8) == 8
    assert C.quant_bits("layers.3.attention.to_q.weight", 4) == 4
    assert C.quant_bits("layers.3.feed_forward.w2.weight", 4) == 4
    # modulation and the shell matrices stay 8-bit at any requested width
    for name in ("layers.3.adaln_modulation.weight", "adaln_proj.weight", "final_layer.linear.weight",
                 "llm_cond_proj.weight", "t_embedding.mlp_out.weight"):
        assert C.quant_bits(name, 4) == 8, name
    # never quantised
    for name in ("layers.3.attention.to_q.bias", "layers.3.attention_norm1.weight",
                 "embed_image_indicator.weight", "reference_latent_indicator.weight"):
        assert C.quant_bits(name, 8) is None, name
    # bf16 builds store everything unquantised
    assert C.quant_bits("layers.3.attention.to_q.weight", None) is None


# ---------------------------------------------------------------------------
# 8-bit / 4-bit builds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bits,width", [(8, 8), (4, 4)])
def test_quantised_build_layout(bits, width, builds):
    path, info, check = builds[bits]
    assert check["ok"]
    assert info["transformer"]["n_blocks"] == 2
    assert sorted(p.name for p in (path / "transformer").glob("block-*.safetensors")) == [
        "block-000.safetensors", "block-001.safetensors"]

    comp = W.Component(path / "transformer")
    assert comp.quantization == {"bits": bits, "group_size": 64}
    idx = json.loads((path / "transformer" / W.INDEX).read_text())
    assert idx["metadata"]["block_pattern"] == C.BLOCK_PATTERN == W.BLOCK_PATTERN
    assert idx["metadata"]["total_size"] == sum(p.stat().st_size for p in (path / "transformer").glob("*.safetensors"))
    assert len({idx["weight_map"][n] for n in comp.names("layers.0.")}) == 1

    # attention/FFN at the requested width, modulation and shell at 8
    assert comp.stored_bits("layers.0.attention.to_q") == {"bits": bits, "group_size": 64}
    assert comp.stored_bits("layers.1.feed_forward.w1") == {"bits": bits, "group_size": 64}
    assert comp.stored_bits("layers.0.adaln_modulation") == {"bits": 8, "group_size": 64}
    assert comp.stored_bits("llm_cond_proj") == {"bits": 8, "group_size": 64}
    assert comp.stored_bits("llm_cond_proj.bias") is None
    assert comp.stored_bits("embed_image_indicator") is None

    heads = header(path / "transformer")
    q_shape, q_dtype = heads["layers.0.attention.to_q.weight"]
    assert q_dtype == "U32"
    assert q_shape == (64, 64 * width // 32)
    assert heads["layers.0.attention.to_q.scales"] == ((64, 1), "BF16")
    # unused in the fixture but checked in the real one: biases survive unchanged
    assert heads["layers.0.adaln_modulation.bias"] == ((256,), "BF16")


def test_quantised_build_is_self_describing(builds):
    path, info, _ = builds[8]
    man = json.loads((path / W.MANIFEST).read_text())
    assert man["precision"] == "8bit"
    assert man["bits"] == 8
    assert man["group_size"] == 64
    assert man["block_pattern"] == W.BLOCK_PATTERN
    assert man["transformer"]["n_blocks"] == 2
    assert man["parts"]["transformer"]["n_blocks"] == 2
    assert man["parts"]["transformer"]["total"] == man["transformer"]["bytes"]
    blocks = man["transformer"]["block_bytes"]
    assert man["parts"]["transformer"]["block"] == round(sum(blocks) / len(blocks))
    assert man["parts"]["text_encoder"]["n_blocks"] == 2
    assert man["size"]["unique_bytes"] <= man["size"]["logical_bytes"]
    assert man["checks"]["ok"] is True
    assert (path / "LICENSE").read_text() == "non-commercial"
    assert (path / "tokenizer" / "tokenizer.json").exists()
    assert (path / "scheduler" / "scheduler_config.json").exists()
    assert man["roundtrip"]["quantized"] == 24
    assert len(man["roundtrip"]["worst10"]) == 10


def test_passthrough_indexes(source, builds):
    src, _ = source
    path, _, _ = builds[8]
    for name, fname in (("text_encoder", "model.safetensors"), ("vae", "diffusion_pytorch_model.safetensors")):
        comp = W.Component(path / name)
        assert comp.quantization is None
        assert set(comp.names()) == set(header(src / name))
        assert {p.name for p in comp.files} == {fname}
        # the hard link still points at the released file, and the index is ours
        assert (path / name / fname).stat().st_ino == (src / name / fname).stat().st_ino


# ---------------------------------------------------------------------------
# round trip and bf16 comparison build
# ---------------------------------------------------------------------------

def test_roundtrip_quality(builds):
    _, eight, _ = builds[8]
    _, four, _ = builds[4]
    s8, s4 = eight["roundtrip"], four["roundtrip"]
    assert s8["quantized"] == s4["quantized"] == 24
    assert s8["tensors"] == s8["quantized"] + s8["exact"]
    assert 0 < s8["max_rel_fro"] < 0.05
    assert 0 < s4["max_rel_fro"] < 0.5
    assert s8["max_rel_fro"] < s4["max_rel_fro"]
    for row in eight["roundtrip"]["worst10"]:
        assert row["name"].endswith(".weight")
        assert row["max_abs"] >= 0 and row["rel_fro"] >= 0
    # every non-quantised tensor is reported bit-exact
    rt8 = json.loads((builds[8][0] / "roundtrip.json").read_text())
    assert all(x["exact"] for x in rt8["tensors"] if x["bits"] is None)


def test_bf16_build_is_exact(source, builds):
    src, tensors = source
    path, info, check = builds[None]
    assert check["ok"]
    assert info["transformer"]["bf16_exact"] is True
    heads = header(path / "transformer")
    assert not any(n.endswith((".scales", ".biases")) for n in heads)
    assert set(heads) == set(tensors)
    # read the written shards and compare values, not just names
    comp = W.Component(path / "transformer")
    got = comp.load()
    for name, original in tensors.items():
        assert mx.array_equal(got[name], original), name
    rt = json.loads((path / "roundtrip.json").read_text())
    assert rt["summary"]["exact"] == rt["summary"]["tensors"] == len(tensors)
    man = json.loads((path / W.MANIFEST).read_text())
    assert man["bits"] is None and man["precision"] == "bf16"


# ---------------------------------------------------------------------------
# asymmetry check
# ---------------------------------------------------------------------------

def test_asymmetry_check_catches_a_renamed_tensor(source, builds, tmp_path):
    src, _ = source
    path = tmp_path / "broken"
    copy = C.build(src, path, 8, log=lambda *_: None)
    assert copy
    shard = path / "transformer" / "block-000.safetensors"
    arrays = mx.load(str(shard))
    renamed = "layers.0.attention.to_q_renamed.weight"
    arrays = {(renamed if k == "layers.0.attention.to_q.weight" else k): v for k, v in arrays.items()}
    mx.save_safetensors(str(shard), arrays)
    check = C.check_component(src / "transformer", path / "transformer", 8, "transformer")
    assert not check["ok"]
    assert "layers.0.attention.to_q.weight" in check["missing"]
    assert renamed in check["extra"]


# ---------------------------------------------------------------------------
# loader API
# ---------------------------------------------------------------------------

def test_loader_api(source, builds):
    src, tensors = source
    path, _, _ = builds[8]
    build = W.Build(path)
    assert build.n_blocks == 2
    assert build.bits == 8 and build.group_size == 64
    assert build.block_pattern == W.BLOCK_PATTERN
    assert build.strip_block_name("layers.1.feed_forward.w1.weight") == "feed_forward.w1.weight"
    groups, shell = build.block_groups()
    assert len(groups) == 2
    assert "llm_cond_proj.weight" in shell
    assert build.shell_names() == shell
    assert len(build.block_bytes()) == 2

    comp = build.transformer
    raw = comp.load(["layers.0.attention.to_q.weight", "layers.0.attention.to_q.scales",
                     "layers.0.attention.to_q.biases"])
    assert raw["layers.0.attention.to_q.weight"].dtype == mx.uint32
    assert comp.stored_bits("layers.0.attention.to_q") == {"bits": 8, "group_size": 64}
    deq = comp.load_dequantized(["layers.0.attention.to_q.weight"])["layers.0.attention.to_q.weight"]
    assert deq.dtype == mx.bfloat16
    assert mx.max(mx.abs(deq.astype(mx.float32) - tensors["layers.0.attention.to_q.weight"].astype(mx.float32))) < 0.1

    # put the stored triple into a quantized Linear, then read its structure back
    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = nn.Linear(64, 64)
            self.to_k = nn.Linear(64, 64)

    module = Holder()
    triple = W.strip(comp.load(["layers.0.attention.to_q.weight", "layers.0.attention.to_q.scales",
                                "layers.0.attention.to_q.biases"]), "layers.0.attention.")
    W.load_into(module, triple, strict_missing=False)
    assert module.to_q.weight.dtype == mx.uint32
    assert module.to_q.weight.shape == (64, 16)
    assert module.to_k.weight.shape == (64, 64)  # not in the triple: left alone


def test_quantize_module_predicate(source, builds):
    path, _, _ = builds[8]
    comp = W.Component(path / "transformer")
    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = nn.Linear(64, 64)

    module = Holder()
    weights = W.strip(comp.load(["layers.0.attention.to_q.weight", "layers.0.attention.to_q.scales",
                                 "layers.0.attention.to_q.biases"]), "layers.0.attention.")
    assert W.stored_quant(weights, "to_q", module.to_q) == {"bits": 8, "group_size": 64}
    W.quantize_module(module, weights)
    assert module.to_q.weight.dtype == mx.uint32
    assert W.stored_quant({}, "to_q", module.to_q) is False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_build_and_verify(source, tmp_path, capsys):
    src, _ = source
    out = tmp_path / "cli-build"
    assert C.main(["build", "--precision", "bf16", "--src", str(src), "--out", str(out)]) == 0
    assert (out / W.MANIFEST).exists()
    assert C.main(["verify", "--src", str(src), "--build", str(out)]) == 0
    printed = capsys.readouterr().out
    assert '"precision": "bf16"' in printed
    assert '"ok": true' in printed
