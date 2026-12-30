"""Tiny synthetic MAGI-2 checkpoint: exercises the vendored DiT, SSD streamer, adapter mapping, LoRA patch and
small audio/video muxing without the 284 GB weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mlx.utils import tree_flatten  # noqa: E402
from shutter.adapters import magi2full as M  # noqa: E402
from shutter.families import magi2full as F  # noqa: E402
from shutter.families.magi2full.engine.config import DataProxyConfig, ModelConfig, QuantConfig  # noqa: E402
from shutter.families.magi2full.engine.model import Magi2TransformerMLX  # noqa: E402
from shutter.families.magi2full.engine.pipeline import sample_noise  # noqa: E402
from shutter.families.magi2full.engine.sequence import References, SequenceMLX  # noqa: E402
from shutter.families.magi2full.pipeline import Magi2FullPipeline  # noqa: E402
from shutter.families.magi2full.progress import parse_step_line  # noqa: E402
from shutter.types import GB, Cancelled, JobRequest  # noqa: E402

#: small enough to run in milliseconds, structurally the real model: 3 layers (2 dense, 1 MoE), 2 MoE heads,
#: 3 experts top-2, hidden 128, head_dim 96 (head_dim * 3/4 = hidden / num_heads_q, as in the real 6144/64/128),
#: mxfp4 quantized experts (group 32) and in-memory quantizable dense linears. Video/audio channel counts stay at
#: the real 48/64 because the sampler always denoises 48 video and 64 audio channels.
TINY_CONFIG = {
    "num_layers": 3, "hidden_size": 128, "head_dim": 96, "num_heads_q": 2, "num_heads_kv": 1,
    "video_in_channels": 48, "audio_in_channels": 64, "text_in_channels": 8,
    "intermediate_size": 64, "mm_layers": [0], "use_multimodal_rope": True,
    "mhc_config": {"num_stream": 2},
    "moe_config": {
        "num_experts": 3, "top_k": 2, "route_scale": 5.16, "num_heads": 2, "moe_layers": [2],
        "expert_intermediate_size": 32, "shared_expert_intermediate_size": 16,
        "modality_specific_expert_intermediate_size": 16, "split_merge_intermediate_size": 64,
    },
}


def build_tiny_model_dir(root: Path) -> Path:
    """Write a complete Shuttrr-shaped MAGI-2 folder with a tiny synthetic transformer (no companions needed)."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig.from_dict(TINY_CONFIG)
    quant = QuantConfig(mode="mxfp4", bits=4, group_size=32)
    template = Magi2TransformerMLX(cfg, quant)
    params = dict(tree_flatten(template.parameters()))
    mx.eval(*params.values())
    adapters = {k: v for k, v in params.items() if k.startswith(("pre_adapter.", "post_adapter."))}
    layers: dict[int, dict] = {}
    for k, v in params.items():
        if k.startswith("block.layers."):
            layers.setdefault(int(k.split(".")[2]), {})[k] = v
    mx.save_safetensors(str(root / "adapters.safetensors"), adapters)
    dense_shards = ["adapters.safetensors"]
    for i in range(int(TINY_CONFIG["num_layers"])):
        name = f"layer_{i:02d}_dense.safetensors"
        mx.save_safetensors(str(root / name), layers[i])
        dense_shards.append(name)
    del template, params, adapters, layers
    mx.clear_cache()

    # one mxfp4-quantized MoE expert shard (layer 2): W_gate_up [H*E, 2*f, d_head], W_down [H*E, d_head, f]
    rng = np.random.default_rng(1234)
    moe = TINY_CONFIG["moe_config"]
    h = int(moe["num_heads"])
    e = int(moe["num_experts"])
    f = int(moe["expert_intermediate_size"])
    d = int(moe["split_merge_intermediate_size"]) // h                  # 32: divisible by group_size 32
    w_gu = mx.array((rng.standard_normal((h * e, 2 * f, d)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    w_dn = mx.array((rng.standard_normal((h * e, d, f)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    q_gu = mx.quantize(w_gu, group_size=32, bits=4, mode="mxfp4")
    q_dn = mx.quantize(w_dn, group_size=32, bits=4, mode="mxfp4")
    experts = {
        "block.layers.2.mlp.moe_mlp.W_gate_up.weight": q_gu[0],
        "block.layers.2.mlp.moe_mlp.W_gate_up.scales": q_gu[1],
        "block.layers.2.mlp.moe_mlp.W_down.weight": q_dn[0],
        "block.layers.2.mlp.moe_mlp.W_down.scales": q_dn[1],
    }
    mx.eval(*experts.values())
    mx.save_safetensors(str(root / "layer_02_experts.safetensors"), experts)

    manifest = {
        "format": "magi2-mlx-v1", "source_repo": "synthetic-test",
        "model_config": TINY_CONFIG,
        "quant_config": {"mode": "mxfp4", "bits": 4, "group_size": 32, "quantize_dense_linear": False},
        "dense_shards": dense_shards,
        "expert_shards": {"2": "layer_02_experts.safetensors"},
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    # companion placeholders so the adapter's completeness check accepts this synthetic folder (never loaded here)
    comp = root / "companions"
    for sub in ("text_encoder", "turbo_vae", "ear_vae/pretrained_weight", "upstream/inference", "vae"):
        (comp / sub).mkdir(parents=True, exist_ok=True)
    (root / "audio_latent_stats.safetensors").write_bytes(b"x")
    (comp / "text_encoder" / "config.json").write_text("{}")
    (comp / "text_encoder" / "model-00001-of-00001.safetensors").write_bytes(b"x")
    (comp / "turbo_vae" / "model.safetensors").write_bytes(b"x")
    (comp / "ear_vae" / "pretrained_weight" / "ear_vae_44k.pyt").write_bytes(b"x")
    (comp / "vae" / "Wan2.2_VAE.pth").write_bytes(b"x")
    return root


def adapter_for(root: Path, monkeypatch, total: int = 64 * GB) -> M.Magi2FullAdapter:
    monkeypatch.setattr(M, "machine_memory", lambda: total)
    return M.Magi2FullAdapter("magi2-mxfp4", root, {})


def tiny_request(**kw) -> JobRequest:
    kw.setdefault("prompt", "a tiny synthetic clip")
    kw.setdefault("width", 128)
    kw.setdefault("height", 128)
    kw.setdefault("duration_s", 0.25)
    kw.setdefault("steps", 2)
    kw.setdefault("seed", 7)
    return JobRequest(model="magi2-mxfp4", **kw)


def load_tiny_model(root: Path, s):
    base = F.resolve_paths(root)["base_dir"]
    return Magi2TransformerMLX.from_checkpoint(
        base,
        resident_moe_layers=s.resident_layers,
        use_nocache_io=s.use_nocache_io,
        moe_token_chunk=s.moe_token_chunk,
        mhc_token_chunk=s.mhc_token_chunk,
        lora_path=s.lora_path,
        lora_strength=s.lora_strength,
        dense_bits=s.dense_bits,
    )


def tiny_sequence(s, text_tokens: int = 8) -> tuple[SequenceMLX, tuple[int, int, int], int]:
    T, A = F.latent_lengths(s.seconds, s.fps)
    grid = (T, s.height // 16, s.width // 16)
    rng = np.random.default_rng(7)
    text = mx.array(rng.standard_normal((text_tokens, 8)).astype(np.float32)).astype(mx.bfloat16)
    seq = SequenceMLX(DataProxyConfig(), grid=grid, fps=s.fps, stride=4, audio_len=A, text=text,
                      refs=References())
    return seq, grid, A


def tiny_noise(grid: tuple[int, int, int], A: int, seed: int):
    video = sample_noise((1, 48, *grid), seed=seed, stream="base_video")[0]
    audio = sample_noise((1, A, 64), seed=seed, stream="base_audio")[0]
    return video, audio


# ---------------------------------------------------------------- adapter mapping + synthetic checkpoint


def test_synthetic_folder_passes_adapter_checks_and_mapping(tmp_path, monkeypatch):
    root = build_tiny_model_dir(tmp_path / "MAGI-2-MLX-mxfp4")
    a = adapter_for(root, monkeypatch)
    assert a.problems() == [] and a.can_load() == (True, "")
    req = tiny_request(params={"resident_layers": 0, "dense_bits": 8, "moe_token_chunk": 4096,
                               "mhc_token_chunk": 4096, "decoder": "turbo"})
    s = a.settings_for(req)
    assert (s.width, s.height, s.seconds, s.fps, s.steps, s.seed) == (128, 128, 0.25, 12.5, 2, 7)
    assert (s.resident_layers, s.dense_bits, s.moe_token_chunk, s.mhc_token_chunk) == (0, 8, 4096, 4096)
    est = a.estimate(req)
    assert est.peak > 0 and "magi2full" in est.note
    # the request mapping and the engine's latent rule agree
    T, A = F.latent_lengths(s.seconds, s.fps)
    assert (T, A) == (2, 18)


# ---------------------------------------------------------------- tiny DiT forward through the Shuttrr loop


@pytest.mark.parametrize("dense_bits", [8, 4])
@pytest.mark.parametrize("resident_layers", [0, 1])
def test_synthetic_dit_forward_through_adapter_settings(tmp_path, monkeypatch, dense_bits, resident_layers):
    root = build_tiny_model_dir(tmp_path / f"tiny-{dense_bits}-{resident_layers}")
    a = adapter_for(root, monkeypatch)
    req = tiny_request(params={"resident_layers": resident_layers, "dense_bits": dense_bits,
                               "moe_token_chunk": 4096, "mhc_token_chunk": 4096})
    s = a.settings_for(req)
    model = load_tiny_model(root, s)
    try:
        # the tiny checkpoint has one MoE layer (layer 2): resident_layers 1 pins it, 0 streams it from SSD
        assert len(model.streamer.resident_layer_indices) == resident_layers
        assert len(model.streamer.streamed_layer_indices) == 1 - resident_layers
        seq, grid, A = tiny_sequence(s)
        video, audio = tiny_noise(grid, A, s.seed)
        stages: list[tuple[float, str]] = []
        logs: list[str] = []
        pipe = Magi2FullPipeline(root, report=lambda p, stage: stages.append((p, stage)),
                                 check_cancelled=lambda: None, logs=logs)
        out_v, out_a, step_seconds, stream, denoise_s = pipe.denoise(
            model, seq, video=video, audio=audio, first_frame=None, steps=s.steps)
        assert tuple(out_v.shape) == (48, grid[0], grid[1], grid[2])
        assert tuple(out_a.shape) == (A, 64)
        assert np.isfinite(np.asarray(out_v.astype(mx.float32))).all()
        assert np.isfinite(np.asarray(out_a.astype(mx.float32))).all()
        assert len(step_seconds) == s.steps and denoise_s >= 0
        assert [stage for _, stage in stages] == ["denoising", "denoise 1/2", "denoise 2/2"]
        assert len(logs) == s.steps
        parsed = [parse_step_line(line) for line in logs]
        assert [p["step"] for p in parsed] == [1, 2]
        assert all(p["steps"] == 2 and "ssd_gbps" in p and "wait_s" in p for p in parsed)
        # every forward reads the streamed layer (or hits the pinned one) once
        if resident_layers:
            assert stream["disk_reads"] == 0 and stream["cache_hits"] == 2
        else:
            assert stream["disk_reads"] == 2 and stream["cache_hits"] == 0
            assert stream["disk_bytes"] > 0 and stream["disk_gb_per_sec"] > 0
    finally:
        model.streamer.close()


def test_synthetic_chunked_long_sequence_and_first_frame(tmp_path, monkeypatch):
    root = build_tiny_model_dir(tmp_path / "tiny-long")
    a = adapter_for(root, monkeypatch)
    # 256x256, 1 s at 12.5 fps -> 4 latent video frames: 1077 tokens, more than the 256-token chunks
    req = tiny_request(width=256, height=256, duration_s=1.0, steps=1,
                       params={"resident_layers": 0, "dense_bits": 8,
                               "moe_token_chunk": 256, "mhc_token_chunk": 256})
    s = a.settings_for(req)
    model = load_tiny_model(root, s)
    try:
        seq, grid, A = tiny_sequence(s)
        assert seq.valid > 256
        video, audio = tiny_noise(grid, A, s.seed)
        first_frame = mx.random.normal((48, 1, grid[1], grid[2])).astype(mx.float32) * 0.1
        logs: list[str] = []
        pipe = Magi2FullPipeline(root, check_cancelled=lambda: None, logs=logs)
        out_v, out_a, steps, stream, _ = pipe.denoise(
            model, seq, video=video, audio=audio, first_frame=first_frame, steps=1)
        assert numpy_finite(out_v, out_a)
        assert tuple(out_v.shape) == (48, grid[0], grid[1], grid[2])
        assert len(steps) == 1 and stream["disk_reads"] == 1
    finally:
        model.streamer.close()


def numpy_finite(*arrays) -> bool:
    return all(bool(np.isfinite(np.asarray(a.astype(mx.float32))).all()) for a in arrays)


def test_synthetic_denoise_cancellation(tmp_path, monkeypatch):
    root = build_tiny_model_dir(tmp_path / "tiny-cancel")
    a = adapter_for(root, monkeypatch)
    s = a.settings_for(tiny_request(steps=3, params={"resident_layers": 0, "dense_bits": 8}))
    model = load_tiny_model(root, s)
    try:
        seq, grid, A = tiny_sequence(s)
        video, audio = tiny_noise(grid, A, s.seed)
        calls = {"n": 0}

        def check():
            calls["n"] += 1
            if calls["n"] >= 2:          # cancel before the second step
                raise Cancelled("cancelled")

        logs: list[str] = []
        pipe = Magi2FullPipeline(root, check_cancelled=check, logs=logs)
        with pytest.raises(Cancelled):
            pipe.denoise(model, seq, video=video, audio=audio, first_frame=None, steps=3)
        assert len(logs) == 1 and parse_step_line(logs[0])["step"] == 1
    finally:
        model.streamer.close()


# ---------------------------------------------------------------- patched LoRA merge on the tiny DiT


def test_synthetic_lora_merge_plain_and_grouped(tmp_path, monkeypatch, capsys):
    import torch
    from safetensors.torch import save_file

    root = build_tiny_model_dir(tmp_path / "tiny-lora")
    a = adapter_for(root, monkeypatch)
    torch.manual_seed(0)

    def t(*shape):
        return (torch.randn(*shape) * 0.01).to(torch.bfloat16)

    lora = root / "companions" / "loras" / "dmd2-tiny.safetensors"
    lora.parent.mkdir(parents=True, exist_ok=True)
    # plain 2-D pair on layer 1's linear_qkv (out 384, in 128) and two per-modality 3-D pairs on layer 2's MoE
    # modality projections (same key layout and grouped layout as the downloaded DMD2 6-step LoRA)
    save_file({
        "block.layers.1.attention.linear_qkv.lora_A": t(4, 128),
        "block.layers.1.attention.linear_qkv.lora_B": t(384, 4),
        "block.layers.2.mlp.modality_gate_up_proj.lora_A": t(3, 4, 128),
        "block.layers.2.mlp.modality_gate_up_proj.lora_B": t(3, 32, 4),
        "block.layers.2.mlp.modality_down_proj.lora_A": t(3, 4, 16),
        "block.layers.2.mlp.modality_down_proj.lora_B": t(3, 128, 4),
    }, str(lora), metadata={"lora_rank": "4", "lora_alpha": "8.0"})

    req = tiny_request(steps=1, params={"lora": "dmd2-tiny.safetensors", "lora_strength": 0.5,
                                        "resident_layers": 0, "dense_bits": 8})
    s = a.settings_for(req)
    assert s.lora_path == str(lora.resolve()) and s.lora_strength == 0.5
    assert any("dmd2-tiny.safetensors" in n and "per-modality" in n for n in s.notes)
    model = load_tiny_model(root, s)
    try:
        joined = "\n".join(capsys.readouterr().out.splitlines())
        assert "merged LoRA dmd2-tiny.safetensors (strength=0.5): 3/3 dense tensors updated" in joined
        seq, grid, A = tiny_sequence(s)
        video, audio = tiny_noise(grid, A, s.seed)
        pipe = Magi2FullPipeline(root, check_cancelled=lambda: None, logs=[])
        out_v, out_a, steps, _, _ = pipe.denoise(
            model, seq, video=video, audio=audio, first_frame=None, steps=1)
        assert numpy_finite(out_v, out_a) and len(steps) == 1
    finally:
        model.streamer.close()


# ---------------------------------------------------------------- MP4 mux (44.1 kHz stereo AAC)


def test_save_video_mp4_has_stereo_44k_audio(tmp_path):
    pytest.importorskip("torch")       # vaes.py imports torch inside its functions
    import subprocess
    import shutil

    from shutter.families.magi2full.engine.vaes import save_video_mp4
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not Path(ffmpeg).exists():
        pytest.skip("ffmpeg not installed")
    out = tmp_path / "clip.mp4"
    frames = np.zeros((5, 64, 64, 3), dtype=np.uint8)
    frames[..., 0] = 128
    t = np.arange(44100 // 2) / 44100.0
    wav = np.stack([0.1 * np.sin(2 * np.pi * 440 * t), 0.1 * np.sin(2 * np.pi * 660 * t)], axis=1).astype(np.float32)
    save_video_mp4(str(out), frames, 12.5, wav, sample_rate=44100)
    assert out.is_file() and out.stat().st_size > 1000
    info = subprocess.run([ffmpeg, "-hide_banner", "-i", str(out)], capture_output=True, text=True).stderr
    assert "Video: h264" in info and "Audio: aac" in info
    assert "44100 Hz, stereo" in info


# ---------------------------------------------------------------- phase 2 smoke/bench script (no weights needed to plan)


def test_phase2_script_list_plan_and_incomplete_guard(tmp_path):
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "magi2full_smoke.py"
    r = subprocess.run([sys.executable, str(script), "--list"], capture_output=True, text=True)
    assert r.returncode == 0
    assert "smoke_1s_1step" in r.stdout and "5s_16step_r0_b8" in r.stdout and "5s_6step_lora" in r.stdout
    missing = tmp_path / "no-weights-here"
    r = subprocess.run([sys.executable, str(script), "--plan", "--smoke", "--model-dir", str(missing)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "smoke_1s_1step" in r.stdout and "estimate peak" in r.stdout
    r = subprocess.run([sys.executable, str(script), "--bench", "--plan", "--model-dir", str(missing)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "5s_1step_r1_b8" in r.stdout and "5s_6step_lora_v4" in r.stdout
    r = subprocess.run([sys.executable, str(script), "--smoke", "--model-dir", str(missing)],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "not complete" in r.stderr
