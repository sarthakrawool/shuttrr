"""FastH3 Omni (Ref2VA): PDD sampling, the reference layout, routed-attention segments and request validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from shutter.families.fasth3 import packing as PK  # noqa: E402
from shutter.families.fasth3 import pdd as PDD  # noqa: E402
from shutter.families.fasth3 import ref2va as R2  # noqa: E402

CONTRACT = {"model_type": "ref2va", "pdd_step_indices": [0, 4, 8, 12, 16, 20, 24, 28, 32], "pdd_steps": 32,
            "video_scheduler_shift": 12.0, "audio_scheduler_shift": 3.0, "grid_max_t": 0.999,
            "attention_backend": "VIDEO_SPARSE_ATTN_H3", "vsa_sparsity": 0.9, "vsa_tile_size": 128,
            "vsa_ref_policy": "p2_multi_region", "vsa_ref_keep_rate": 0.1, "transformer_forwards": 8}


# ---- PDD
def test_plan_ladder():
    plan = PDD.plan_from_contract(CONTRACT)
    assert plan.steps == 8
    for m in ("video", "audio"):
        s = plan.sigmas[m]
        assert s.shape == (9,) and s[-1] == 0.0 and np.all(np.diff(s) < 0)
        assert abs(float(s[0]) - 0.999) < 1e-6          # M is a fixed point of every shift
        # each block's integration weights add up to the Euler step between its two node sigmas
        for k in range(8):
            a, b = plan.block(k)
            assert abs(plan.weights[m][a:b].sum() - (float(s[k + 1]) - float(s[k]))) < 1e-5
    # the video shift crowds the ladder towards the noisy end more than the audio one
    assert plan.sigmas["video"][4] > plan.sigmas["audio"][4]
    assert PDD.plan_from_contract({"dmd_denoising_steps": [999, 500]}) is None


def test_plan_rejects_bad_indices():
    with pytest.raises(ValueError):
        PDD.plan([1, 4, 8], 12.0, 3.0)
    with pytest.raises(ValueError):
        PDD.plan([0, 4, 4, 8], 12.0, 3.0)


def test_fuse_heads_is_the_weighted_mean():
    grid, out, hidden = 8, 3, 5
    w = mx.array(np.repeat(np.arange(grid, dtype=np.float32), out * hidden).reshape(grid * out, hidden))
    b = mx.array(np.repeat(np.arange(grid, dtype=np.float32), out))
    weights = np.linspace(-0.1, -0.3, grid)
    fw, fb = PDD.fuse_heads(w, b, grid, 2, 6, weights)
    want = float((weights[2:6] * np.arange(2, 6)).sum() / weights[2:6].sum())
    assert fw.shape == (out, hidden) and fb.shape == (out,)
    assert np.allclose(np.array(fw), want, atol=1e-6) and np.allclose(np.array(fb), want, atol=1e-6)


def test_schedule_from_sigmas_steps_like_euler():
    from shutter.families.fasth3.schedule import Schedule
    plan = PDD.plan_from_contract(CONTRACT)
    vs = Schedule.from_sigmas(plan.sigmas["video"])
    assert len(vs) == 8
    x, v = mx.ones((4,)), mx.full((4,), 2.0)
    s0, s1 = float(vs.sigmas[0]), float(vs.sigmas[1])
    got = np.array(vs.step(0, v, x))
    assert np.allclose(got, 1.0 + (s0 - s1) * 2.0, atol=1e-5)
    assert np.allclose(vs.timesteps, 1.0 - plan.sigmas["video"][:-1])


# ---- layout
def _refs():
    return [PK.Reference("image", latent_height=64, latent_width=64),
            PK.Reference("video", latent_height=48, latent_width=84, latent_frames=7, audio_latents=40),
            PK.Reference("audio", audio_latents=60)]


def test_reference_layout_rows_and_segments():
    patch = (1, 2, 2)
    tags = [1] * 20 + [0] * 10 + [1] * 5
    lf, lh, lw, al = 32, 22, 40, 207
    lay = PK.reference_layout(tags, _refs(), lf, lh, lw, al, patch)
    img, vid = 32 * 32, 7 * 24 * 42
    assert lay.condition_video_rows == img + vid
    assert lay.condition_audio_rows == 2 * 40 + 2 * 60
    assert lay.rows == len(tags) + img + vid + 200 + 2 * al + lf * 11 * 20
    assert [k for k, _, _ in lay.reference_segments] == ["image", "audio", "video", "audio"]
    assert [r for _, r, _ in lay.reference_segments] == [img, 80, vid, 120]
    pos = np.array(lay.position_ids)
    text = len(tags)
    # the picture sits at one clock unit right after the text; the video's soundtrack precedes its frames, both from
    # the same origin
    assert np.all(pos[text:text + img, 0] == text)
    assert np.all(pos[text + img:text + img + 80, 0] == np.tile(text + 1 + np.arange(40), 2))
    assert pos[text + img + 80, 0] == text + 1
    # the generated rows start where the references leave the clock (a picture 1 unit, the video max(40, span),
    # the audio its 60 latents)
    span = sum(5 / 3 * (1, 4, 4, 4, 4)[i % 5] for i in range(7))
    start = text + 1 + max(40.0, span) + 60
    vrows = np.array(lay.video_rows)
    assert abs(pos[vrows[lay.condition_video_rows], 0] - start) < 1e-3
    tags_out = np.array(lay.tags)
    assert np.all(tags_out[np.array(lay.audio_rows)] == PK.TAG_AUDIO)
    assert np.all(tags_out[vrows] == PK.TAG_VIDEO)


def test_vsa_segments_make_videos_regions():
    patch = (1, 2, 2)
    lf, lh, lw, al = 32, 22, 40, 207
    lay = PK.reference_layout([1] * 35, _refs(), lf, lh, lw, al, patch)
    segs = R2.vsa_segments(lay, lf, lh, lw, patch)
    assert segs == (35, 32 * 32, 80, (7, 24, 42), 120, 2 * al, (32, 11, 20))
    from shutter.families.fasth3.vendor import fastvideo_vsa_omni as vsa
    g = vsa.build_h3_segment_geometry(segs, 128)
    assert g.total_seq_length == lay.rows
    assert len(g.video_tile_spans) == 2                       # the reference video and the clip
    assert vsa.region_sparsities(2, 0.9, 0.1) == (0.9, 0.9)   # keep 10 % of the reference video, 10 % of the clip


def test_timestep_plan_holds_references():
    lay = PK.reference_layout([1] * 10, _refs()[:1] + [PK.Reference("audio", audio_latents=10)], 7, 22, 40, 50,
                              (1, 2, 2))
    table, steps = PK.timestep_plan(lay, [0.001, 0.5], [0.001, 0.5])
    t = np.array(table)
    first = t[np.array(steps[0])]
    vrows, arows = np.array(lay.video_rows), np.array(lay.audio_rows)
    assert np.allclose(first[vrows[:lay.condition_video_rows]], 0.999)
    assert np.allclose(first[arows[:lay.condition_audio_rows]], 1.0)
    assert np.allclose(first[arows[lay.condition_audio_rows:]], 0.001)


# ---- presentation
class _Tok:
    SPECIAL = {"<|vision_start|>": 1, "<|vision_end|>": 2, "<|image_pad|>": 3, "<|video_pad|>": 4}

    def special(self, t):
        return self.SPECIAL[t]

    def ids(self, s):
        return [100 + ord(c) for c in s]


def test_presentation_order_and_labels():
    items = [{"kind": "video", "blocks": [(None, (1, 8, 8)), (None, (1, 8, 8))], "stamps": [0.25, 1.25],
              "audio": True},
             {"kind": "image", "blocks": [(None, (1, 4, 6))], "stamps": []},
             {"kind": "audio", "blocks": [], "stamps": []}]
    ids, tags, blocks = R2.presentation(_Tok(), [7, 8], items, [16, 16, 6])
    text = "".join(chr(i - 100) for i in ids if i >= 100)
    assert text == "<Audio 1>: <Video 1>: <0.2 seconds><1.2 seconds><Picture 1>: <Audio 2>: "
    assert ids[-2:] == [7, 8] and len(ids) == len(tags)
    assert [b[1:] for b in blocks] == [(4, 4), (4, 4), (2, 3)]
    assert sum(1 for i in ids if i == 4) == 32 and sum(1 for i in ids if i == 3) == 6
    assert all(tags[b] == 0 for b, _, _ in blocks)


def test_sample_video_two_fps_pairs():
    frames = np.zeros((124, 8, 8, 3), np.uint8)
    picked, stamps = R2.sample_video(frames)
    assert len(picked) == 12 and len(stamps) == 6               # 0, 12, ..., 120 -> 11 frames, padded to 12
    assert stamps[0] == 0.25


# ---- sizes
def test_sizes():
    assert R2.image_size(1000, 1000, None) == (2048, 2048)
    h, w = R2.image_size(1920, 1080, R2.DEFAULT_REFERENCE_MAX_PIXELS)
    assert h % 32 == 0 and w % 32 == 0 and abs(h * w - 1024 * 1024) < 0.1 * 1024 * 1024 and w > h
    assert R2.canvas_size(1920, 1080) == (768, 1344)
    assert R2.trim_frames(124) == 124 and R2.trim_frames(130) == 124
    with pytest.raises(ValueError):
        R2.image_size(5000, 1000, None)
    assert R2.max_pixels_of("full", 640, 352) is None
    assert R2.max_pixels_of("match", 640, 352) == 640 * 352
    assert R2.max_pixels_of(None, 640, 352) == R2.DEFAULT_REFERENCE_MAX_PIXELS


# ---- request validation
def test_collect_order_and_kinds(tmp_path):
    refs = R2.collect({"image": "x", "ref_audio_1": "a.wav", "ref_picture_1": "p.png", "ref_video_1": "v.mp4"}, {})
    assert [r.kind for r in refs] == ["audio", "image", "video"]
    refs = R2.collect({}, {"references": [{"kind": "picture", "path": "p.png"}, {"kind": "audio", "path": "a"}]})
    assert [r.kind for r in refs] == ["image", "audio"]


def test_validate_limits(tmp_path):
    from PIL import Image
    p = tmp_path / "p.png"
    Image.new("RGB", (64, 64)).save(p)
    a = tmp_path / "a.wav"
    a.write_bytes(b"RIFF")
    with pytest.raises(ValueError, match="at least one"):
        R2.validate([])
    with pytest.raises(ValueError, match="at most 9"):
        R2.validate([R2.Ref("image", str(p))] * 10)
    with pytest.raises(ValueError, match="picture or video reference beside"):
        R2.validate([R2.Ref("audio", str(a))], probe=False)
    with pytest.raises(ValueError, match="not found"):
        R2.validate([R2.Ref("image", str(tmp_path / "missing.png"))])
    with pytest.raises(ValueError, match="at most 12"):
        R2.validate([R2.Ref("image", str(p))] * 9 + [R2.Ref("audio", str(a))] * 3 + [R2.Ref("video", str(a))],
                    probe=False)
    assert R2.validate([R2.Ref("image", str(p)), R2.Ref("audio", str(a))], probe=False) == []


def _build(tmp_path: Path, omni: bool, name: str | None = None) -> Path:
    d = tmp_path / (name or ("omni" if omni else "v2"))
    for sub in ("transformer", "text_encoder", "tokenizer", "video_vae", "audio_vae", "vision"):
        (d / sub).mkdir(parents=True)
    (d / "transformer" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    (d / "fasth3.json").write_text(json.dumps({"variant": "fasth3-omni-8-step-v1" if omni else "fasth3-8-step-v2"}))
    (d / "fastvideo_inference.json").write_text(json.dumps(CONTRACT if omni else {"dmd_denoising_steps": [999]}))
    return d


def test_adapter_takes_references_only_on_omni(tmp_path):
    from PIL import Image

    from shutter.adapters.fasth3 import FastH3Adapter
    from shutter.types import JobRequest
    p = tmp_path / "p.png"
    Image.new("RGB", (800, 600)).save(p)
    omni = FastH3Adapter("fasth3-omni", _build(tmp_path, True))
    v2 = FastH3Adapter("fasth3", _build(tmp_path, False))
    assert omni.is_omni() and not v2.is_omni()
    assert omni.describe()["task"] == "ref2va"
    req = JobRequest("fasth3-omni", prompt="<Picture 1> waves", width=640, height=352, frames=124,
                     inputs={"ref_picture_1": str(p)})
    s = omni.settings_for(req)
    assert [r.kind for r in s.references] == ["image"] and s.reference_max_pixels == R2.DEFAULT_REFERENCE_MAX_PIXELS
    assert s.steps == 8
    singularity_dir = _build(tmp_path, True, name="singularity")
    (singularity_dir / "fasth3.json").write_text(json.dumps({"variant": "singularity-v2-ref2va"}))
    singularity = FastH3Adapter("singularity-v2-ref2va", singularity_dir)
    singularity_req = JobRequest("singularity-v2-ref2va", prompt="<Picture 1> waves", width=640, height=352,
                                 frames=22, inputs={"ref_picture_1": str(p)})
    with pytest.raises(ValueError, match="LightX2V"):
        singularity.settings_for(singularity_req)
    turbo = singularity_dir / "loras" / "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"
    turbo.parent.mkdir()
    turbo.touch()
    settings = singularity.settings_for(singularity_req)
    assert settings.steps == 4 and settings.loras == [(str(turbo), 1.0)]
    singularity_req.params = {"loras": []}
    assert not singularity.settings_for(singularity_req).loras
    singularity_req.params = {}
    singularity_req.steps = 8
    assert not singularity.settings_for(singularity_req).loras
    with pytest.raises(ValueError, match="FastH3 Omni"):
        v2.settings_for(req)
    with pytest.raises(ValueError, match="first or last frame"):
        omni.settings_for(JobRequest("fasth3-omni", prompt="x", inputs={"ref_picture_1": str(p), "image": str(p)}))
    with pytest.raises(ValueError, match="at least one"):
        omni.settings_for(JobRequest("fasth3-omni", prompt="x"))
    full = omni.settings_for(JobRequest("fasth3-omni", prompt="x", inputs={"ref_picture_1": str(p)},
                                        params={"reference_max_pixels": "full"}))
    assert full.reference_max_pixels is None
    rr, rt = R2.estimate_rows(s.references, 124, s.reference_max_pixels)
    assert rr > 900 and rt == rr
