"""FastH3 family: shapes, quantized blocks, streamed-vs-resident equivalence, routed attention, LoRA wrapping."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from shutter.families.fasth3 import packing as PK
from shutter.families.fasth3.model import Block, Config, FastH3DiT, Router, rotary_tables
from shutter.families.fasth3.schedule import Schedule

CFG = Config(hidden_size=256, num_layers=3, num_refiner_layers=1, num_attention_heads=2, attention_head_dim=128,
             ffn_dim=512, text_dim=64, freq_dim=32, time_embed_hidden_dim=64, time_embed_dim=64)


def _inputs(frames=22, h=128, w=128, text=7, keyframes=()):
    lf = (frames - 5) // 17 * 5 + 2
    lh, lw = h // 16, w // 16
    al = round(frames / 24 * 40)
    tags = [1] * text
    packed = PK.layout(tags, lf, lh, lw, al, CFG.patch_size, keyframes)
    mx.random.seed(0)
    video = PK.patchify(mx.random.normal((1, 24, lf, lh, lw)), CFG.patch_size)
    audio = mx.random.normal((al * 2, 32))
    nodes = (0.999, 0.874, 0.749, 0.624, 0.5, 0.375, 0.25, 0.125)
    vs, aus = Schedule(10.0, 0, nodes=nodes), Schedule(3.0, 0, nodes=nodes)
    table, plan = PK.timestep_plan(packed, vs.timesteps, aus.timesteps)
    return packed, video, audio, table, [np.asarray(p.tolist()) for p in plan], (lf, lh, lw)


def _model():
    mx.random.seed(1)
    m = FastH3DiT(CFG)
    mx.eval(m.parameters())
    return m


def test_forward_shapes():
    m = _model()
    packed, video, audio, table, plan, _ = _inputs()
    text = m.refine_text(mx.random.normal((1, 7, 64)))
    rope = rotary_tables(CFG, packed.position_ids)
    v, a = m.forward(video, audio, text, m.temb(table), plan[0], packed, rope)
    assert v.shape == video.shape and a.shape == audio.shape


def test_dense_contract_does_not_build_sparse_router_gate():
    raw = {
        "hidden_size": 256, "num_layers": 1, "num_refiner_layers": 1,
        "num_attention_heads": 2, "attention_head_dim": 128, "ffn_dim": 512,
        "text_dim": 64, "freq_dim": 32, "time_embed_hidden_dim": 64, "time_embed_dim": 64,
    }
    dense = Block(Config.from_dict(raw, attention_backend="dense"))
    sparse = Block(Config.from_dict(raw, attention_backend="VIDEO_SPARSE_ATTN_H3"))
    assert not hasattr(dense.attn, "to_gate_compress")
    assert hasattr(sparse.attn, "to_gate_compress")


def test_streamed_equals_resident():
    m = _model()
    packed, video, audio, table, plan, _ = _inputs()
    text = m.refine_text(mx.random.normal((1, 7, 64)))
    rope = rotary_tables(CFG, packed.position_ids)
    temb = m.temb(table)
    v1, a1 = m.forward(video, audio, text, temb, plan[2], packed, rope)

    def blocks(x, temb, segs, rope, route):
        for b in m.transformer_blocks:
            x = b(x, temb, segs, rope, route)
        return x
    v2, a2 = m.forward(video, audio, text, temb, plan[2], packed, rope, blocks=blocks)
    assert float(mx.max(mx.abs(v1 - v2))) == 0.0 and float(mx.max(mx.abs(a1 - a2))) == 0.0


def test_quantized_and_routed_run():
    import mlx.nn as nn
    m = _model()
    nn.quantize(m, group_size=64, bits=8, class_predicate=lambda p, l: isinstance(l, nn.Linear)
                and l.weight.shape[-1] % 64 == 0 and not p.startswith(("proj_in", "audio_proj", "time_embedder",
                                                                        "proj_out")))
    packed, video, audio, table, plan, (lf, lh, lw) = _inputs(frames=39, h=256, w=256)
    text = m.refine_text(mx.random.normal((1, 7, 64)))
    rope = rotary_tables(CFG, packed.position_ids)
    r = Router(0.8, 64, "reference")
    r.prepare(packed, lf, lh, lw, CFG.patch_size)
    v, a = m.forward(video, audio, text, m.temb(table), plan[0], packed, rope, route=r)
    assert bool(mx.all(mx.isfinite(v))) and v.shape == video.shape


def test_lora_wrap_zero_adapter_is_identity():
    from shutter.families.fasth3.lora import Hook
    m = _model()
    packed, video, audio, table, plan, _ = _inputs()
    text = m.refine_text(mx.random.normal((1, 7, 64)))
    rope = rotary_tables(CFG, packed.position_ids)
    temb = m.temb(table)
    v1, _ = m.forward(video, audio, text, temb, plan[0], packed, rope)
    h = Hook([], CFG)
    a = mx.zeros((4, 256), dtype=mx.bfloat16)
    b = mx.zeros((256, 4), dtype=mx.bfloat16)
    h.adapters = {(0, "attn.to_q"): [(a, b, 1.0)], (1, "ff.net.2"): [(mx.zeros((4, 512), dtype=mx.bfloat16), b, 1.0)]}
    h.targets = ["attn.to_q", "ff.net.2"]
    h(m, -1)
    v2, _ = m.forward(video, audio, text, temb, plan[0], packed, rope)
    assert float(mx.max(mx.abs(v1 - v2))) == 0.0


def test_singularity_lora_block_diagonal_qkv_and_token_refiner(tmp_path):
    from shutter.families.fasth3.lora import Hook, read

    rank, inner = 2, CFG.inner_dim
    mx.random.seed(19)
    tensors = {}
    for prefix in ("diffusion_model.blocks.0", "diffusion_model.token_refiner.blocks.0"):
        stem = f"{prefix}.attn.qkv_proj"
        a = mx.random.normal((3 * rank, CFG.hidden_size)) * 0.1
        b = mx.zeros((3 * inner, 3 * rank), dtype=mx.float32)
        for i in range(3):
            b[i * inner:(i + 1) * inner, i * rank:(i + 1) * rank] = \
                mx.random.normal((inner, rank)) * 0.1
        tensors[f"{stem}.lora_A.weight"] = a
        tensors[f"{stem}.lora_B.weight"] = b
        tensors[f"{stem}.alpha"] = mx.array(6.0)
    path = tmp_path / "singularity-lora.safetensors"
    mx.save_safetensors(str(path), tensors, metadata={
        "qkv_fusion": "block diagonal B; concat A; alpha multiplied by 3",
        "training_rank": "2",
    })

    adapters, info = read(str(path), 1.0, CFG.num_attention_heads, CFG.attention_head_dim)
    assert info["layout"] == "block-diagonal"
    assert info["rank"] == [2]
    for block in (0, -1):
        for target in ("attn.to_q", "attn.to_k", "attn.to_v"):
            a, b, scale = adapters[(block, target)][0]
            assert a.shape == (rank, CFG.hidden_size)
            assert b.shape == (inner, rank)
            assert scale == 1.0

    model = _model()
    text = mx.random.normal((1, 5, CFG.text_dim))
    before = model.refine_text(text)
    hook = Hook([(str(path), 1.0)], CFG)
    hook(model, -1)
    after = model.refine_text(text)
    assert float(mx.max(mx.abs(before - after))) > 0


def test_singularity_lora_legacy_interleaved_qkv_layout(tmp_path):
    from shutter.families.fasth3.lora import read

    rank, inner = 2, CFG.inner_dim
    a = mx.arange(rank * CFG.hidden_size, dtype=mx.float32).reshape(rank, CFG.hidden_size)
    b = mx.arange(3 * inner * rank, dtype=mx.float32).reshape(3 * inner, rank)
    path = tmp_path / "legacy-lora.safetensors"
    mx.save_safetensors(str(path), {
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": a,
        "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": b,
    })
    adapters, info = read(str(path), 1.0, CFG.num_attention_heads, CFG.attention_head_dim)
    assert info["layout"] == "per-head"
    expected = b.reshape(CFG.num_attention_heads, 3, CFG.attention_head_dim, rank)
    for i, target in enumerate(("attn.to_q", "attn.to_k", "attn.to_v")):
        got_a, got_b, _ = adapters[(0, target)][0]
        assert float(mx.max(mx.abs(got_a.astype(mx.float32) - a.astype(mx.bfloat16).astype(mx.float32)))) == 0
        assert float(mx.max(mx.abs(got_b.astype(mx.float32) -
                                   expected[:, i].reshape(inner, rank).astype(mx.bfloat16).astype(mx.float32)))) == 0


def test_frames_rule():
    from shutter.families.fasth3.pipeline import latent_frames, sequence_rows
    assert latent_frames(124) == 37 and latent_frames(22) == 7
    with pytest.raises(ValueError):
        latent_frames(120)
    assert sequence_rows(864, 480, 124, 300) == 300 + 2 * 207 + 37 * 15 * 27


def test_curve_adaln_table_interpolation_and_clamping():
    cfg = Config(hidden_size=256, num_layers=1, num_refiner_layers=1, num_attention_heads=2,
                 attention_head_dim=128, ffn_dim=512, text_dim=64, freq_dim=32,
                 time_embed_hidden_dim=64, time_embed_dim=8, adaln_curve_grid=5)
    dit = FastH3DiT(cfg, build_blocks=False)
    dit.adaln_t_table = mx.arange(40, dtype=mx.float32).reshape(5, 8)
    got = dit.temb(mx.array([-0.25, 0.125, 0.5, 1.25], dtype=mx.float32))
    expected = mx.array([[0, 1, 2, 3, 4, 5, 6, 7],
                         [4, 5, 6, 7, 8, 9, 10, 11],
                         [16, 17, 18, 19, 20, 21, 22, 23],
                         [32, 33, 34, 35, 36, 37, 38, 39]], dtype=mx.float32)
    assert float(mx.max(mx.abs(got - expected))) < 1e-6


def test_singularity_source_key_and_swiglu_mapping():
    from shutter.families.fasth3.convert_singularity import _apply_transform, source_key_to_target
    import mlx.core as mx

    assert source_key_to_target("blocks.3.attn.qkv_proj.weight") == [
        ("transformer_blocks.3.attn.to_q.weight", "qkv-q"),
        ("transformer_blocks.3.attn.to_k.weight", "qkv-k"),
        ("transformer_blocks.3.attn.to_v.weight", "qkv-v"),
    ]
    assert source_key_to_target("token_refiner.blocks.0.mlp.fc2.weight") == [
        ("token_refiner.refiner_blocks.0.ff.net.2.weight", "identity")]
    assert source_key_to_target("token_refiner.final_norm.weight") == [
        ("token_refiner.final_norm.weight", "identity")]
    assert source_key_to_target("rope.inv_freq") == [("rope_inv_freq", "identity")]
    assert source_key_to_target("model.diffusion_model.final_layer.audio_out.bias") == [
        ("audio_proj_out.bias", "identity")]
    with pytest.raises(ValueError, match="unsupported Singularity source"):
        source_key_to_target("blocks.0.unrecognized.weight")
    source = mx.arange(8, dtype=mx.float32).reshape(4, 2)
    got = _apply_transform(source, "swiglu-up-gate")
    assert got.tolist() == [[4.0, 5.0], [6.0, 7.0], [0.0, 1.0], [2.0, 3.0]]


def test_convrot_unrotation_roundtrip():
    from shutter.families.fasth3.convert_singularity import _hadamard, unrotate_convrot

    mx.random.seed(23)
    original = mx.random.normal((3, 64), dtype=mx.float32)
    h = mx.array(_hadamard(16))
    rotated = mx.matmul(original.reshape(3, 4, 16), h.T).reshape(3, 64)
    scale = rotated.abs().max(axis=1, keepdims=True) / 127.0
    quantized = mx.clip(mx.round(rotated / scale), -127, 127).astype(mx.int8)
    restored = unrotate_convrot(quantized, scale, 16)
    assert float(mx.max(mx.abs(restored - original))) < 0.06
