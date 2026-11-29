"""FastH3 family: shapes, quantized blocks, streamed-vs-resident equivalence, routed attention, LoRA wrapping."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from shutter.families.fasth3 import packing as PK
from shutter.families.fasth3.model import Config, FastH3DiT, Router, rotary_tables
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


def test_frames_rule():
    from shutter.families.fasth3.pipeline import latent_frames, sequence_rows
    assert latent_frames(124) == 37 and latent_frames(22) == 7
    with pytest.raises(ValueError):
        latent_frames(120)
    assert sequence_rows(864, 480, 124, 300) == 300 + 2 * 207 + 37 * 15 * 27
