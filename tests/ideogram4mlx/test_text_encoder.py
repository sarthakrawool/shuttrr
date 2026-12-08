"""The Ideogram 4.6 text encoder: tap layout, chat template, per-prompt cache, and quantised builds.

The structural tests build a tiny random Qwen3-VL-style tower (same module code, small dimensions) so they run in a
second without the 16 GB weights. The checks against the torch reference are opt-in because they need the gated
weights and the captured goldens:

    IDEOGRAM46_TEXT_ENCODER=/path/to/text_encoder \
    IDEOGRAM46_GOLDENS=/path/to/c_torch_goldens.npz \
    pytest tests/ideogram4mlx/test_text_encoder.py -k golden
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

from shutter.families.ideogram4mlx import text_encoder as TE  # noqa: E402

TINY = dict(TE.IDE_CONFIG, vocab_size=512, hidden_size=512, num_hidden_layers=4,
            num_attention_heads=16, num_key_value_heads=8, intermediate_size=1024,
            head_dim=32, rope_theta=1_000_000.0)


def _tiny_source(folder: Path) -> None:
    """A bf16 HF-shaped folder: `language_model.*` plus a vision tensor that must be dropped."""
    mx.random.seed(0)
    cfg = TINY
    cls = TE._adapter_layer_class()
    w = {"language_model.embed_tokens.weight":
         (mx.random.normal((cfg["vocab_size"], cfg["hidden_size"])) * 0.2).astype(mx.bfloat16),
         "language_model.norm.weight": mx.ones((cfg["hidden_size"],), dtype=mx.bfloat16),
         "visual.blocks.0.weight": mx.zeros((4, 4), dtype=mx.bfloat16)}
    for i in range(cfg["num_hidden_layers"]):
        layer = cls(**cfg)
        weights = []
        for k, v in tree_flatten(layer.parameters()):
            value = mx.ones_like(v) if k.endswith("norm.weight") else mx.random.normal(v.shape) * 0.1
            weights.append((k, value.astype(mx.bfloat16)))
        layer.update(tree_unflatten(weights))
        w.update({f"language_model.layers.{i}.{k}": v for k, v in tree_flatten(layer.parameters())})
    folder.mkdir(parents=True)
    mx.save_safetensors(str(folder / "model.safetensors"), w)


def _cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """src (HF layout) -> split (per-layer shards) -> q8 / q4 folders, plus encoders."""
    root = tmp_path_factory.mktemp("ideogram46-te")
    src = root / "src"
    _tiny_source(src)
    split = root / "split"
    assert TE.split_language_model(src, split, report=lambda s: None) == {"files": 5, "tensors": 46, "layers": 4}
    assert not any("visual" in line for line in (split / TE.INDEX).read_text().splitlines())
    q8 = root / "q8"
    TE.quantize_encoder(split, q8, bits=8, report=lambda s: None)
    q4 = root / "q4"
    TE.quantize_encoder(src, q4, bits=4, report=lambda s: None)  # exercises the split-from-HF path
    return {"src": src, "split": split, "q8": q8, "q4": q4, "cfg": TINY}


class _StubTokenizer:
    """Deterministic ids so cache tests need no tokenizer files."""

    def ids(self, prompt: str, has_reference_images: bool = False) -> np.ndarray:
        n = 3 + len(prompt) % 4
        base = 100 if has_reference_images else 0
        return np.arange(n, dtype=np.int32) + base


def test_tap_layers_are_every_third_plus_last():
    assert TE.tap_layers(36) == (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
    assert TE.tap_layers(4) == (0, 3)
    assert TE.tap_layers(1) == (0,)
    assert 4096 * len(TE.tap_layers(36)) == 53248


def test_chat_template():
    assert TE.chat_text("hi") == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    # reference images: no assistant generation prompt (the image is not generated from text)
    assert TE.chat_text("hi", has_reference_images=True) == "<|im_start|>user\nhi<|im_end|>\n"


def test_assemble_taps_is_interleaved_by_hidden_dim():
    # distinct values catch a tap-major flatten: feature j = hidden dim j//T of tap j%T
    taps = [mx.arange(6, dtype=mx.float32).reshape(1, 2, 3) + 100 * i for i in range(2)]
    out = np.array(TE.assemble_taps(taps))
    expected = np.stack([np.array(t) for t in taps], axis=0).transpose(1, 2, 3, 0).reshape(1, 2, 6)
    assert out.dtype == np.float32
    assert np.array_equal(out, expected)
    # tap 0 supplies features 0, 2, 4; tap 1 supplies 1, 3, 5
    assert out[0, 0, 0] == 0 and out[0, 0, 1] == 100
    assert out[0, 1, 4] == 5 and out[0, 1, 5] == 105


def test_adapter_uses_hf_qk_norm_epsilon():
    from shutter.families.zimage.model import EncoderLayer
    layer = TE._adapter_layer_class()(**TINY)
    assert layer.self_attn.q_norm.eps == pytest.approx(1e-6)
    assert layer.self_attn.k_norm.eps == pytest.approx(1e-6)
    # if this fails, zimage's default changed and the adapter can be dropped
    upstream = EncoderLayer(hidden_size=64, num_attention_heads=2, num_key_value_heads=1, head_dim=32)
    assert upstream.self_attn.q_norm.eps == pytest.approx(1e-5)


def test_encode_shape_dtype_and_layers_loaded(tiny):
    enc = TE.Ideogram46TextEncoder(tiny["split"], cfg=tiny["cfg"])
    assert enc.taps == (0, 3)
    assert enc.feature_dim == tiny["cfg"]["hidden_size"] * 2
    out = enc.encode_ids(np.array([1, 2, 3, 4, 5]))
    assert out.shape == (1, 5, tiny["cfg"]["hidden_size"] * 2)
    assert out.dtype == mx.float32 and np.isfinite(np.array(out)).all()
    # every layer is rebuilt from the stored names; a missing tensor would have raised in load_into
    layer = enc._layer(3)
    assert layer.self_attn.q_norm.eps == pytest.approx(1e-6)


def test_zero_and_too_long_prompts_raise(tiny):
    enc = TE.Ideogram46TextEncoder(tiny["split"], cfg=tiny["cfg"], max_text_tokens=4)
    with pytest.raises(ValueError, match="zero tokens"):
        enc.encode_ids(np.array([], dtype=np.int32))
    with pytest.raises(ValueError, match="max_text_tokens=4"):
        enc.encode_ids(np.arange(5, dtype=np.int32))


def test_encode_cache_and_reference_flag(tiny):
    enc = TE.Ideogram46TextEncoder(tiny["split"], cfg=tiny["cfg"], cache_entries=2)
    enc.tokenizer = _StubTokenizer()
    a = enc.encode("a cat")
    b = enc.encode("a cat")
    assert a is b and enc.last_cached and enc.cache_hits == 1 and enc.cache_misses == 1
    assert enc.last_seconds == 0.0
    # a reference image drops the assistant trailer, so it is a different encoding
    c = enc.encode("a cat", has_reference_images=True)
    assert c is not a and enc.cache_misses == 2
    d = enc.encode("a dog")
    assert len(enc._cache) == 2                      # "a cat" evicted (cache_entries=2)
    enc.encode("a cat")
    assert enc.cache_misses == 4 and enc.cache_hits == 1
    enc.clear_cache()
    assert len(enc._cache) == 0 and enc.stats()["cache_entries"] == 0


def test_quantized_folders_and_encoders(tiny):
    split = tiny["split"]
    q8, q4 = tiny["q8"], tiny["q4"]
    for folder, bits in ((q8, 8), (q4, 4)):
        meta = json.loads((folder / TE.INDEX).read_text())["metadata"]["quantization"]
        assert meta == {"bits": bits, "group_size": 64}
        enc = TE.Ideogram46TextEncoder(folder, cfg=tiny["cfg"])
        assert enc.quantization == {"bits": bits, "group_size": 64}
        saved = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
        assert saved < sum(p.stat().st_size for p in split.glob("*.safetensors"))
    # the embedding is stored quantised, and the row reader reproduces a whole-table dequantisation
    enc8 = TE.Ideogram46TextEncoder(q8, cfg=tiny["cfg"])
    base = "language_model.embed_tokens"
    w = enc8.component.load([base + ".weight", base + ".scales", base + ".biases"])
    assert w[base + ".weight"].dtype == mx.uint32
    ids = np.array([0, 7, 7, 511, 100], dtype=np.int32)
    from shutter.core.text_encode import QuantizedRows
    ref = QuantizedRows(w[base + ".weight"], w[base + ".scales"], w[base + ".biases"], 8, 64, mx)[mx.array(ids)]
    # bfloat16 has no numpy buffer format: compare in float32 (the row reader feeds the same bf16 values)
    assert np.array_equal(np.array(ref.astype(mx.float32)), np.array(enc8._embed(ids)[0].astype(mx.float32)))

    ids = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    ref_out = np.array(TE.Ideogram46TextEncoder(split, cfg=tiny["cfg"]).encode_ids(ids))
    for folder in (q8, q4):
        enc = TE.Ideogram46TextEncoder(folder, cfg=tiny["cfg"])
        out = np.array(enc.encode_ids(ids))
        c = np.mean([_cos(out[0, i], ref_out[0, i]) for i in range(out.shape[1])])
        assert c > (0.98 if folder == q8 else 0.9), (folder.name, c)


# ---------------------------------------------------------------------------------------------------------------------
# opt-in: the torch reference goldens
# ---------------------------------------------------------------------------------------------------------------------

_GOLDENS = Path(os.environ.get("IDEOGRAM46_GOLDENS", ""))
_WEIGHTS = Path(os.environ.get("IDEOGRAM46_TEXT_ENCODER", ""))
golden = pytest.mark.skipif(not (_GOLDENS.is_file() and _WEIGHTS.is_dir()),
                            reason="set IDEOGRAM46_GOLDENS and IDEOGRAM46_TEXT_ENCODER to run")


@golden
def test_golden_llm_features_and_taps():
    """Every token and all thirteen taps vs the torch capture, at this folder's precision."""
    G = np.load(_GOLDENS)
    enc = TE.Ideogram46TextEncoder(_WEIGHTS)
    quant = enc.quantization
    bits = quant["bits"] if quant else None
    # bf16 accumulation noise leaves a few whitespace tokens below 1.0; q8 keeps them higher, q4 is visibly coarse
    cos_floor = {None: 0.99, 8: 0.98, 4: 0.9}[bits]
    min_floor = {None: 0.95, 8: 0.5, 4: 0.15}[bits]
    tap_floor = {None: 0.99, 8: 0.98, 4: 0.9}[bits]
    n_taps = len(enc.taps)
    hidden = enc.feature_dim // n_taps
    for case in ("t2i_short", "edit_instruction", "t2i_json"):
        ids = G[f"{case}/ids"]
        out = np.array(enc.encode_ids(ids))[0]
        gold = G[f"{case}/llm_features"]
        assert out.shape == gold.shape == (len(ids), enc.feature_dim)
        cos = (out * gold).sum(-1) / (np.linalg.norm(out, axis=-1) *
                                      np.linalg.norm(gold, axis=-1) + 1e-30)
        assert cos.mean() > cos_floor, (case, cos.mean())
        assert cos.min() > min_floor, (case, cos.min())
        taps = out.reshape(out.shape[0], hidden, n_taps).transpose(2, 0, 1)
        gt = G[f"{case}/taps"]
        assert gt.shape == (n_taps, len(ids), hidden)
        for j in range(n_taps):
            tap_cos = ((taps[j] * gt[j]).sum(-1) /
                       (np.linalg.norm(taps[j], axis=-1) * np.linalg.norm(gt[j], axis=-1) + 1e-30))
            assert tap_cos.mean() > tap_floor, (case, j, tap_cos.mean())


@golden
def test_golden_tokenizer_ids():
    """The chat template and tokenizer reproduce the reference ids exactly."""
    tok_dir = Path(os.environ.get("IDEOGRAM46_TOKENIZER", Path(_WEIGHTS).parent / "tokenizer"))
    if not (tok_dir / "tokenizer.json").is_file():
        pytest.skip("no tokenizer.json next to the weights")
    G = np.load(_GOLDENS)
    tok = TE.Tokenizer(tok_dir)
    prompts = {
        "t2i_short": ("a ginger cat wearing a tiny wizard hat reading a spellbook", False),
        "edit_instruction": ("Change the yellow cardigan to deep green. Keep her face, hair, glasses, pose "
                             "and the background exactly the same. Image 1 is the person; keep her identity.", True),
    }
    for case, (prompt, refs) in prompts.items():
        assert np.array_equal(tok.ids(prompt, refs), G[f"{case}/ids"]), case
