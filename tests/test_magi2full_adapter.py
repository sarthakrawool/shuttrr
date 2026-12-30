"""Full MAGI-2 (magi2-mxfp4): adapter settings/estimate, paths, catalog, request options, progress, LoRA (no weights)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shutter.adapters import magi2full as M
from shutter.core import catalog as cat
from shutter.core import request_options as ro
from shutter.core.config import Config
from shutter.families import magi2full as F
from shutter.types import GB, JobRequest

MID = "magi2-mxfp4"


def adapter(options=None, total=64 * GB, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(M, "machine_memory", lambda: total)
    return M.Magi2FullAdapter(MID, Path("/nonexistent/MAGI-2-MLX-mxfp4"), options or {})


def req(**kw):
    kw.setdefault("prompt", "a golden retriever running on a sunlit beach")
    return JobRequest(model=MID, **kw)


def make_model_dir(root: Path, complete: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({
        "dense_shards": ["adapters.safetensors", "layer_00_dense.safetensors"],
        "expert_shards": {"2": "layer_02_experts.safetensors", "37": "layer_37_experts.safetensors"},
    }))
    if not complete:
        return root
    for f in ("adapters.safetensors", "layer_00_dense.safetensors", "layer_02_experts.safetensors",
              "layer_37_experts.safetensors", "audio_latent_stats.safetensors"):
        (root / f).write_bytes(b"x")
    comp = root / "companions"
    for sub in ("text_encoder", "turbo_vae", "ear_vae/pretrained_weight", "upstream/inference", "vae"):
        (comp / sub).mkdir(parents=True, exist_ok=True)
    (comp / "vae" / "Wan2.2_VAE.pth").write_bytes(b"x")
    (comp / "text_encoder" / "config.json").write_bytes(b"{}")
    (comp / "text_encoder" / "model-00001-of-00001.safetensors").write_bytes(b"x")
    (comp / "turbo_vae" / "model.safetensors").write_bytes(b"x")
    (comp / "ear_vae" / "pretrained_weight" / "ear_vae_44k.pyt").write_bytes(b"x")
    return root


def tiny_lora(path: Path, grouped: bool = False, metadata: dict | None = None) -> Path:
    from safetensors.numpy import save_file
    import numpy as np
    tensors = {
        "block.layers.2.attention.linear_proj.lora_A": np.zeros((4, 8), dtype="float32"),
        "block.layers.2.attention.linear_proj.lora_B": np.zeros((6, 4), dtype="float32"),
    }
    if grouped:
        tensors["block.layers.2.mlp.modality_gate_up_proj.lora_A"] = np.zeros((3, 4, 8), dtype="float32")
        tensors["block.layers.2.mlp.modality_gate_up_proj.lora_B"] = np.zeros((3, 10, 4), dtype="float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=metadata or {"lora_rank": "4", "lora_alpha": "8.0"})
    return path


# ---------------------------------------------------------------- imports, geometry, vendored engine


def test_vendored_engine_imports_and_matches_family():
    pytest.importorskip("mlx.core")
    import importlib
    engine = "shutter.families.magi2full.engine"
    for name in ("config", "compat", "lora", "model", "pipeline", "sequence", "ssd_store", "text_encoder", "vaes"):
        importlib.import_module(f"{engine}.{name}")
    pipeline = importlib.import_module(f"{engine}.pipeline")
    assert pipeline.SIZES == F.SIZES
    for seconds, fps, stride in ((5.0, 12.5, 4), (5.2, 12.5, 4), (1.0, 12.5, 4), (5.0, 25.0, 4), (2.5, 12.5, 4)):
        assert F.latent_lengths(seconds, fps, stride) == pipeline.latent_lengths(seconds, fps, stride)


def test_geometry_and_output_frames():
    assert F.latent_lengths(5.0, 12.5) == (17, 224)
    assert F.output_frames(5.0, 12.5) == 65
    assert F.output_frames(5.2, 12.5) == 65            # 65 frames at 12.5 fps = 5.2 s -> same latents
    assert F.output_frames(5.0, 25.0) == 126           # 25 fps appends the tail frame
    assert F.sequence_tokens(640, 352, 5.0, 12.5) == 17 * 22 * 40 + 224 + 256
    with pytest.raises(ValueError):
        F.latent_lengths(0, 12.5)


# ---------------------------------------------------------------- paths


def test_paths_resolve_root_with_companions(tmp_path):
    root = make_model_dir(tmp_path / "MAGI-2-MLX-mxfp4")
    paths = F.resolve_paths(root)
    assert paths["base_dir"] == str(root.resolve())
    assert paths["text_encoder_dir"] == str(root.resolve() / "companions" / "text_encoder")
    assert paths["turbo_vae_dir"] == str(root.resolve() / "companions" / "turbo_vae")
    assert paths["wan_vae_path"] == str(root.resolve() / "companions" / "vae" / "Wan2.2_VAE.pth")
    assert paths["ear_vae_dir"] == str(root.resolve() / "companions" / "ear_vae")
    assert paths["audio_latent_stats_path"] == str(root.resolve() / "audio_latent_stats.safetensors")
    assert paths["upstream_dir"] == str(root.resolve() / "companions" / "upstream")
    assert F.missing_parts(root) == [] and F.is_checkpoint(root)
    a = M.Magi2FullAdapter(MID, root, {})
    assert a.can_load() == (True, "")
    assert a.problems() == []


def test_paths_cli_layout_and_missing_parts(tmp_path):
    root = tmp_path / "cli-layout"
    base = root / "base_mxfp4"
    base.mkdir(parents=True)
    (base / "manifest.json").write_text(json.dumps({
        "dense_shards": ["adapters.safetensors"], "expert_shards": {"2": "layer_02_experts.safetensors"}}))
    assert F.resolve_paths(root)["base_dir"] == str(base.resolve())
    missing = F.missing_parts(root)
    assert any("weight shards not downloaded yet" in m and "layer_02_experts" in m for m in missing)
    assert any("companions/text_encoder" in m for m in missing)
    assert any("companions/turbo_vae" in m for m in missing)
    assert any("companions/vae/Wan2.2_VAE.pth" in m for m in missing)
    assert any("upstream" in m for m in missing)
    a = M.Magi2FullAdapter(MID, root, {})
    ok, why = a.can_load()
    assert not ok and "not a full MAGI-2 build" in why


def test_paths_absolute_and_upstream_detection(tmp_path):
    root = tmp_path / "m"
    (root / "upstream" / "inference").mkdir(parents=True)
    paths = F.resolve_paths(root)
    assert paths["upstream_dir"] == str((root / "upstream").resolve())
    paths = F.resolve_paths(str(root))  # accepts strings, expands to absolute
    assert Path(paths["base_dir"]).is_absolute()


# ---------------------------------------------------------------- defaults per machine memory


def test_memory_defaults_by_machine_size():
    assert F.default_resident_layers(64 * GB) == 0
    assert F.default_resident_layers(128 * GB) == 4
    assert F.default_resident_layers(256 * GB) == 8
    assert F.default_resident_layers(0) == 0
    assert F.default_resident_layers(32 * GB) == 0
    assert F.default_dense_bits() == 8
    assert F.chunk_defaults(64 * GB) == (4096, 4096)
    assert F.chunk_defaults(128 * GB) == (8192, 8192)
    assert F.chunk_defaults(256 * GB) == (16384, 8192)
    assert F.chunk_defaults(0) == (4096, 4096)


@pytest.mark.parametrize("total,resident,moe,mhc", [(64, 0, 4096, 4096), (128, 4, 8192, 8192),
                                                     (256, 8, 16384, 8192)])
def test_settings_defaults(monkeypatch, total, resident, moe, mhc):
    s = adapter(total=total * GB, monkeypatch=monkeypatch).settings_for(req())
    assert (s.width, s.height, s.fps, s.steps, s.seed) == (640, 352, 12.5, 16, 42)
    assert (s.resident_layers, s.dense_bits, s.moe_token_chunk, s.mhc_token_chunk) == (resident, 8, moe, mhc)
    assert (s.decoder, s.use_nocache_io) == ("turbo", False)
    assert F.output_frames(s.seconds, s.fps) == 65
    assert adapter(total=total * GB, monkeypatch=monkeypatch).settings_for(
        req(params={"use_nocache_io": True})).use_nocache_io is True


def test_settings_from_options(monkeypatch):
    a = adapter({"default_size": [352, 640], "default_steps": 6, "default_dense_bits": 4,
                 "default_resident_layers": 1, "default_decoder": "wan", "allow_os_cache": True},
                total=64 * GB, monkeypatch=monkeypatch)
    s = a.settings_for(req())
    assert (s.width, s.height, s.steps, s.dense_bits, s.resident_layers, s.decoder) == (640, 352, 6, 4, 1, "wan")
    assert s.use_nocache_io is False


# ---------------------------------------------------------------- request mapping / validation


def test_settings_overrides_and_mapping(monkeypatch, tmp_path):
    a = adapter(total=64 * GB, monkeypatch=monkeypatch)
    assert (a.settings_for(req(params={"resolution": "360p", "aspect_ratio": "9:16"})).width,
            a.settings_for(req(params={"resolution": "360p", "aspect_ratio": "9:16"})).height) == (352, 640)
    s = a.settings_for(req(params={"resolution": "540p", "aspect_ratio": "4:3"}))
    assert (s.width, s.height) == (832, 624)
    s = a.settings_for(req(params={"resolution": "720p", "aspect_ratio": "21:9"}))
    assert (s.width, s.height) == (1472, 640)
    # explicit width/height wins and says resolution/aspect was ignored
    s = a.settings_for(req(width=640, height=352, duration_s=2.5, fps=25, steps=6, seed=7, guidance=5.0,
                           negative_prompt="blurry",
                           params={"resolution": "540p", "aspect_ratio": "16:9", "decoder": "wan",
                                   "dense_bits": 4, "moe_token_chunk": 2048, "mhc_token_chunk": 2048,
                                   "resident_layers": "stream", "allow_os_cache": True}))
    assert (s.width, s.height, s.seconds, s.fps, s.steps, s.seed) == (640, 352, 2.5, 25.0, 6, 7)
    assert (s.decoder, s.dense_bits, s.moe_token_chunk, s.mhc_token_chunk, s.resident_layers) == ("wan", 4, 2048, 2048, 0)
    assert s.use_nocache_io is False
    assert any("resolution/aspect_ratio not used" in n for n in s.notes)
    assert any("negative prompt not used" in n for n in s.notes)
    assert any("guidance setting not used" in n for n in s.notes)
    # frames map to seconds through fps; a grid snap is noted
    s = a.settings_for(req(frames=65))
    assert s.seconds == pytest.approx(5.2) and not any("snapped" in n for n in s.notes)
    s = a.settings_for(req(frames=63))
    assert any("snapped from 63 to 65" in n for n in s.notes)
    # params residency aliases and params seconds ("resident" = all 36 layers is refused on 64 GB)
    with pytest.raises(ValueError, match="resident_layers from 36"):
        a.settings_for(req(params={"resident_layers": "resident"}))
    assert adapter(total=0, monkeypatch=monkeypatch).settings_for(
        req(params={"resident_layers": "resident"})).resident_layers == 36
    assert a.settings_for(req(params={"residency": "1", "seconds": 1.0})).resident_layers == 1
    assert a.settings_for(req(params={"seconds": 1.0})).seconds == 1.0


def test_settings_validation(monkeypatch):
    a = adapter(total=64 * GB, monkeypatch=monkeypatch)
    bad = [
        dict(width=250, height=352), dict(width=640, height=360), dict(width=640), dict(height=352),
        dict(width=100, height=100), dict(width=1600, height=900),
        dict(params={"resolution": "1080p"}), dict(params={"aspect_ratio": "2:1"}),
        dict(fps=24), dict(duration_s=0), dict(duration_s=16),
        dict(steps=0), dict(steps=500), dict(params={"dense_bits": 6}),
        dict(params={"resident_layers": 37}), dict(params={"resident_layers": "x"}),
        dict(params={"moe_token_chunk": 64}), dict(params={"mhc_token_chunk": 100000}),
        dict(params={"decoder": "hd"}), dict(params={"frames": -1}),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            a.settings_for(req(**kw))
    # a Mac under 64 GB is refused with a clear message
    small = adapter(total=32 * GB, monkeypatch=monkeypatch)
    with pytest.raises(ValueError, match="needs a Mac with 64 GB"):
        small.settings_for(req())


def test_memory_safety_advice(monkeypatch):
    a = adapter(total=64 * GB, monkeypatch=monkeypatch)
    # default 640x352, 5 s, resident 0, dense 8 fits 64 GB
    a.settings_for(req())
    # two pinned layers + dense 8 do not fit 64 GB, advice names a fitting resident count
    with pytest.raises(ValueError) as e:
        a.settings_for(req(params={"resident_layers": 2}))
    assert "resident_layers" in str(e.value) and "dense_bits" in str(e.value) or "resident" in str(e.value)
    # one pinned layer is allowed by the estimate
    assert a.settings_for(req(params={"resident_layers": 1})).resident_layers == 1
    # dense_bits 16 on 64 GB is rejected with the dense_bits=8 advice
    with pytest.raises(ValueError, match="dense_bits=8"):
        a.settings_for(req(params={"dense_bits": 16}))
    # 720p with dense 8 fits the estimate but is tight; resident 1 + 720p is rejected
    with pytest.raises(ValueError, match="smaller size"):
        a.settings_for(req(width=1280, height=720, params={"resident_layers": 1}))
    # 128 GB runs the 128 GB defaults (4 resident MoE layers, 8192 chunks)
    big = adapter(total=128 * GB, monkeypatch=monkeypatch)
    assert big.settings_for(req()).resident_layers == 4


def test_estimate_and_monotonic(monkeypatch):
    small = adapter(total=64 * GB, monkeypatch=monkeypatch).estimate(req())
    assert small.peak == F.peak_bytes(640, 352, 5.0, 12.5, resident_layers=0, dense_bits=8,
                                      moe_token_chunk=4096, mhc_token_chunk=4096)
    assert "36 streamed MoE layers" in small.note and "chunks 4096/4096" in small.note
    assert small.disk_scratch > 0
    big = adapter(total=128 * GB, monkeypatch=monkeypatch)
    est16 = big.estimate(req(params={"dense_bits": 16}))
    est8 = big.estimate(req())
    est4 = big.estimate(req(params={"dense_bits": 4}))
    assert est16.peak > est8.peak > est4.peak
    assert big.estimate(req(params={"resident_layers": 8})).peak > est8.peak
    assert big.estimate(req(params={"resolution": "360p", "aspect_ratio": "16:9"})).peak == est8.peak
    assert big.estimate(req(width=896, height=512)).peak > est8.peak
    assert big.estimate(req(duration_s=2.5)).peak < est8.peak
    assert big.estimate(req(params={"moe_token_chunk": 16384, "mhc_token_chunk": 16384})).peak > est8.peak


def test_first_frame_and_references(monkeypatch, tmp_path):
    a = adapter(total=64 * GB, monkeypatch=monkeypatch)
    img = tmp_path / "first.png"
    img.write_bytes(b"x")
    s = a.settings_for(req(inputs={"image": str(img)}))
    assert s.image == str(img.resolve())
    with pytest.raises(ValueError, match="first-frame picture not found"):
        a.settings_for(req(inputs={"image": str(tmp_path / "nope.png")}))
    ref_img = tmp_path / "ref.png"
    ref_vid = tmp_path / "ref.mp4"
    ref_aud = tmp_path / "ref.wav"
    for p in (ref_img, ref_vid, ref_aud):
        p.write_bytes(b"x")
    s = a.settings_for(req(inputs={"ref_image_1": str(ref_img), "ref_video_1": str(ref_vid),
                                   "ref_audio_1": str(ref_aud)}))
    assert [g for g in s.reference_groups] == [
        {"image_path": str(ref_img.resolve())}, {"video_path": str(ref_vid.resolve())},
        {"audio_path": str(ref_aud.resolve())}]
    s = a.settings_for(req(params={"references": [{"kind": "picture", "path": str(ref_img)}]}))
    assert s.reference_groups == [{"image_path": str(ref_img.resolve())}]
    s = a.settings_for(req(params={"references": [{"image_path": str(ref_img), "video_path": str(ref_vid)}]}))
    assert s.reference_groups[0]["image_path"] == str(ref_img.resolve())
    with pytest.raises(ValueError, match="reference file not found"):
        a.settings_for(req(inputs={"ref_image_1": str(tmp_path / "missing.png")}))
    with pytest.raises(ValueError, match="kind must be image, video or audio"):
        a.settings_for(req(params={"references": [{"kind": "doc", "path": str(ref_img)}]}))


# ---------------------------------------------------------------- LoRA paths and inspection


def test_lora_resolution_missing_and_auto(monkeypatch, tmp_path):
    root = tmp_path / "MAGI-2-MLX-mxfp4"
    a = M.Magi2FullAdapter(MID, root, {})
    monkeypatch.setattr(M, "machine_memory", lambda: 64 * GB)
    with pytest.raises(ValueError, match="LoRA file not found"):
        a.settings_for(req(params={"lora": str(tmp_path / "missing.safetensors")}))
    with pytest.raises(ValueError, match="lora_strength needs lora"):
        a.settings_for(req(params={"lora_strength": 0.5}))
    with pytest.raises(ValueError, match="LoRA file not found"):
        a.settings_for(req(params={"lora": "auto"}))       # no files in companions/loras yet
    lora = tiny_lora(root / "companions" / "loras" / "dmd2.safetensors")
    s = a.settings_for(req(params={"lora": "dmd2.safetensors", "lora_strength": 0.8}))
    assert s.lora_path == str(lora.resolve()) and s.lora_strength == 0.8
    assert any("LoRA dmd2.safetensors" in n for n in s.notes)
    s = a.settings_for(req(params={"lora": "auto"}))
    assert s.lora_path == str(lora.resolve()) and s.lora_strength == 1.0
    junk = root / "companions" / "loras" / "bad.safetensors"
    junk.write_text("not a safetensors file")
    with pytest.raises(ValueError, match="not readable safetensors"):
        a.settings_for(req(params={"lora": "bad.safetensors"}))


def test_lora_info_reads_grouped_tensors(tmp_path):
    lora = tiny_lora(tmp_path / "dmd2.safetensors", grouped=True)
    info = F.lora_info(lora)
    assert info["pairs"] == 2 and info["grouped_tensors"] == 2
    assert info["rank"] == 4 and info["alpha"] == 8.0
    assert info["metadata"]["lora_rank"] == "4"


def test_lora_merge_per_modality(tmp_path):
    """The vendored lora.py merges 3-D per-modality tensors (needs torch + mlx to read BF16/F32 safetensors)."""
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    from shutter.families.magi2full.engine.lora import merge_lora_into_dense_weights
    path = tmp_path / "grouped.safetensors"
    import numpy as np
    from safetensors.torch import save_file
    A = torch.tensor(np.ones((3, 2, 4), dtype="float32"))
    B = torch.tensor(np.ones((3, 5, 2), dtype="float32"))
    A2 = torch.tensor(np.ones((2, 8), dtype="float32"))
    B2 = torch.tensor(np.ones((6, 2), dtype="float32"))
    save_file({"block.layers.2.mlp.modality_gate_up_proj.lora_A": A,
               "block.layers.2.mlp.modality_gate_up_proj.lora_B": B,
               "block.layers.2.attention.linear_proj.lora_A": A2,
               "block.layers.2.attention.linear_proj.lora_B": B2}, str(path),
              metadata={"lora_rank": "2", "lora_alpha": "2.0"})
    w = mx.zeros((15, 4), dtype=mx.float32)
    w2 = mx.zeros((6, 8), dtype=mx.float32)
    out, merged = merge_lora_into_dense_weights(
        [("block.layers.2.mlp.modality_gate_up_proj.weight", w),
         ("block.layers.2.attention.linear_proj.weight", w2)], path, strength=1.0)
    assert merged == 2
    # scale = alpha/rank = 1, B@A = 2 (ones [5,2] @ [2,4]) for each of the 3 modalities; plain B@A = 2 too
    assert np.allclose(np.asarray(out[0][1]), 2.0)
    assert np.allclose(np.asarray(out[1][1]), 2.0)
    assert torch.__version__


# ---------------------------------------------------------------- progress / telemetry parsing


def test_progress_lines_format_and_parse():
    from shutter.families.magi2full.progress import (
        format_step_line, parse_loaded_line, parse_step_line)
    line = format_step_line(3, 16, 82.34, ssd_gbps=3.116, wait_s=1.24)
    assert line == "[magi2-mlx] step 3/16 done in 82.3s | ssd=3.12 GB/s, wait=1.2s"
    parsed = parse_step_line(line)
    assert parsed == {"step": 3, "steps": 16, "seconds": 82.3, "ssd_gbps": 3.12, "wait_s": 1.2}
    plain = format_step_line(1, 1, 5.0)
    assert plain == "[magi2-mlx] step 1/1 done in 5.0s"
    assert parse_step_line(plain) == {"step": 1, "steps": 1, "seconds": 5.0}
    assert parse_step_line("[magi2-mlx] loading Qwen3.5-27B text encoder") is None
    assert parse_step_line("random line") is None
    loaded = parse_loaded_line(
        "[magi2-mlx] loaded dense weights; quantized dense linears to 8-bit (saved 16.77 GB); "
        "pinned 0/36 MoE layers (0.00 GB); streaming 36 layers from SSD")
    assert loaded["dense_saved_gb"] == 16.77 and loaded["pinned_layers"] == 0 and loaded["streamed_layers"] == 36


# ---------------------------------------------------------------- catalog, registry, request options


def test_catalog_entry(cfg, monkeypatch):
    from shutter.core.registry import BUILTIN_FAMILIES
    assert BUILTIN_FAMILIES["magi2full"] == "shutter.adapters.magi2full:Magi2FullAdapter"
    e = cat.CATALOG[MID]
    assert e["adapter"] == "magi2full" and e["family"] == "magi2full" and e["variant"] == "magi2-mxfp4"
    assert e["kind"] == "video" and e["audio"] is True and e["beta"] is True
    assert e["name"] == "MAGI-2 (full) (Beta)" and e["variant_label"] == "mxfp4, SSD streaming"
    assert e["min_memory_gb"] == 64 and e["min_total_gb"] == 64
    assert e["folder"] == "MAGI-2-MLX-mxfp4" and e["repo"] == "AbusedCookies/MAGI-2-MLX-mxfp4"
    assert e["local_only"] and e["coming_soon"] and not e.get("check_remote")
    assert e["default_size"] == (352, 640) and e["default_steps"] == 16 and e["frames"] == 65 and e["fps"] == 12.5
    assert "manifest.json" in e["check_files"] and "companions/upstream" not in e["check_files"]
    assert ("companions/upstream/inference", "upstream/inference") in e["check_files"]
    lic = e["licence"]
    assert lic["name"] == "MAGI Model Community License Agreement v1.0"
    assert "sand-ai/MAGI-2" in lic["url"]
    assert "click_through" not in lic                  # asks for acceptance before the first run
    assert any("non-commercial" in p for p in lic["points"])
    assert any("written commercial licence" in p for p in lic["points"])
    assert any("distill" in p for p in lic["points"])
    assert not cat.licence_accepted(cfg, MID)
    cat.accept_licence(cfg, MID)
    assert cat.licence_accepted(cfg, MID)
    assert cat.default_request_any(MID, 64 * GB) == (352, 640, 65)
    assert cat.default_steps(MID, 64 * GB) == 16
    assert cat.classify_fit(MID, 64 * GB)["level"] == "barely"      # unmeasured: honest "not tested yet"
    assert cat.classify_fit(MID, 32 * GB)["level"] == "no_fit"
    assert "64 GB or more" in cat.classify_fit(MID, 32 * GB)["reason"]
    assert "about" in cat.makes_line(MID, 64 * GB) and "estimate" in cat.makes_line(MID, 64 * GB)
    assert "46" in cat.memory_line(MID, 64 * GB) or "GB" in cat.memory_line(MID, 64 * GB)
    t = cat.expected_time(MID, 64 * GB)
    assert t["seconds"] and t["measured"] is False
    est = cat._estimates_any(MID, 64 * GB, 352, 640, 65, False)
    assert est["streamed"] == F.peak_bytes(640, 352, 5.2, 12.5, resident_layers=0, dense_bits=8,
                                           moe_token_chunk=4096, mhc_token_chunk=4096)
    with pytest.raises(cat.DownloadError):
        cat.download(MID, cfg, fetch=lambda *_: pytest.fail("local-only model must not fetch"))


def test_catalog_row_installed_when_folder_complete(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(cat, "total_memory", lambda: 64 * GB)
    monkeypatch.setattr(cat, "find_on_disk", lambda *a, **k: None)
    root = make_model_dir(tmp_path / MID)
    cfg.models[MID] = {"adapter": "magi2full", "dir": str(root), "options": {}}
    cfg.save()
    row = next(r for r in cat.catalog_rows(Config.load()) if r["id"] == MID)
    assert row["installed"] and not row["coming_soon"] and row["audio"] is True
    assert row["licence"]["name"].startswith("MAGI Model Community License")
    # a folder still downloading (manifest but shards missing) is not installed
    partial = make_model_dir(tmp_path / "partial", complete=False)
    cfg.models[MID]["dir"] = str(partial)
    cfg.save()
    row = next(r for r in cat.catalog_rows(Config.load()) if r["id"] == MID)
    assert not row["installed"]


def test_registry_knows_magi2full(tmp_path, monkeypatch):
    from shutter.core.registry import Registry
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(M, "machine_memory", lambda: 64 * GB)
    root = make_model_dir(tmp_path / MID)
    c = Config.load()
    c.ensure_dirs()
    c.models[MID] = {"adapter": "magi2full", "dir": str(root)}
    c.save()
    reg = Registry(Config.load())
    assert isinstance(reg.adapter_for(MID), M.Magi2FullAdapter)
    row = next(r for r in reg.list() if r["id"] == MID)
    assert row["kind"] == "video" and row["audio"] is True and row["installed"]


def test_request_options_shape_and_estimate(cfg):
    o = ro.request_options(cfg, MID, 64 * GB)
    assert o["editable"] and o["kind"] == "video" and o["audio"] is True and o["memory_step"] is False
    d = o["defaults"]
    assert (d["width"], d["height"], d["frames"], d["fps"], d["steps"]) == (640, 352, 65, 12.5, 16)
    assert (d["resident_layers"], d["dense_bits"], d["decoder"]) == (0, 8, "turbo")
    assert (d["moe_token_chunk"], d["mhc_token_chunk"]) == (4096, 4096)
    e = o["estimate"]
    assert e["peak_bytes"] == F.peak_bytes(640, 352, 65 / 12.5, 12.5, resident_layers=0, dense_bits=8,
                                           moe_token_chunk=4096, mhc_token_chunk=4096)
    assert e["seconds"] > 0 and "(estimate)" in e["label"] and e["fit"]["level"] == "recommended"
    assert not e["issues"] and any("without CFG" in w for w in e["warnings"])
    # a Mac with 128 GB gets the bigger defaults
    o128 = ro.request_options(cfg, MID, 128 * GB)
    assert (o128["defaults"]["resident_layers"], o128["defaults"]["moe_token_chunk"]) == (4, 8192)


def test_request_options_issues_and_fit(cfg):
    e = ro.estimate(cfg, MID, {"width": 650, "height": 352, "frames": 64, "steps": 0}, 64 * GB)
    fields = {i["field"]: i for i in e["issues"]}
    assert fields["width"]["fix"] == 640 and fields["frames"]["fix"] == 61 and fields["steps"]["fix"] == 1
    big = ro.estimate(cfg, MID, {"width": 1280, "height": 720, "frames": 185}, 64 * GB)
    assert big["peak_bytes"] > e["peak_bytes"]
    assert big["fit"]["level"] in ("barely", "no_fit")
    tiny_mac = ro.estimate(cfg, MID, {}, 32 * GB)
    assert tiny_mac["fit"]["level"] == "no_fit"


def test_save_and_reset_defaults(cfg, monkeypatch):
    monkeypatch.setattr(M, "machine_memory", lambda: 64 * GB)
    ro.save_defaults(cfg, MID, {"steps": 6, "frames": 65, "width": 640, "height": 352})
    opts = Config.load().models[MID]["options"]
    assert opts["default_steps"] == 6 and opts["default_frames"] == 65 and opts["default_size"] == [352, 640]
    o = ro.request_options(Config.load(), MID, 64 * GB)
    assert o["user_defaults"] == {"width": 640, "height": 352, "frames": 65, "steps": 6}
    a = M.Magi2FullAdapter(MID, Path("/x"), Config.load().models[MID]["options"])
    s = a.settings_for(req())
    assert (s.width, s.height, s.steps) == (640, 352, 6)
    with pytest.raises(ro.OptionsError):
        ro.save_defaults(Config.load(), MID, {"guidance": 5.0, "vae_tile": True})
    ro.reset_defaults(Config.load(), MID, 64 * GB)
    assert ro.request_options(Config.load(), MID, 64 * GB)["user_defaults"] == {}


def test_run_refuses_incomplete_model(monkeypatch, tmp_path):
    pytest.importorskip("mlx.core")
    from shutter.adapters.base import RunContext
    root = make_model_dir(tmp_path / "partial", complete=False)
    a = M.Magi2FullAdapter(MID, root, {})
    monkeypatch.setattr(M, "machine_memory", lambda: 64 * GB)
    ctx = RunContext(models=None, cache=None, work_dir=tmp_path / "work",
                     report=lambda p, s="": None, check_cancelled=lambda: None, memory_sample=lambda: {})
    from shutter.types import Job
    with pytest.raises(FileNotFoundError, match="full MAGI-2 is not complete"):
        a.run(Job(request=req(), id="j1"), ctx)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    c = Config.load()
    c.ensure_dirs()
    c.models[MID] = {"adapter": "magi2full", "dir": str(tmp_path / "MAGI-2-MLX-mxfp4"), "options": {}}
    c.save()
    return c
