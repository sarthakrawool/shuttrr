import json
from pathlib import Path

import pytest

from shutter.families.fasth3.convert_singularity import validate_contract


CONTRACT = {
    "model_type": "ref2va",
    "conditioning": "fixed_ordered_references_target_only_flow",
    "attention_backend": "dense",
    "video_scheduler_shift": 12.0,
    "audio_scheduler_shift": 3.0,
    "grid_max_t": 0.999,
    "dmd_denoising_steps": [1000, 750, 500, 250],
    "num_inference_steps": 4,
    "transformer_forwards": 4,
    "guidance_scale": 1.0,
}


def test_final_dense_four_forward_contract_is_accepted():
    validate_contract(CONTRACT)


def test_checked_in_contract_matches_converter_requirements():
    path = Path(__file__).parents[1] / "examples" / "singularity-v2-ref2va.contract.json"
    validate_contract(json.loads(path.read_text()))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("attention_backend", "VIDEO_SPARSE_ATTN_H3"),
        ("dmd_denoising_steps", [1000, 600, 300, 100]),
        ("num_inference_steps", 8),
        ("transformer_forwards", 8),
    ],
)
def test_contract_rejects_nonfinal_inference_settings(key, value):
    with pytest.raises(ValueError, match=key):
        validate_contract({**CONTRACT, key: value})


def test_single_head_contract_rejects_pdd_schedule():
    with pytest.raises(ValueError, match="must not declare PDD"):
        validate_contract({**CONTRACT, "pdd_step_indices": [0, 1, 2, 3]})


def test_legacy_grid_only_migrates_singularity_in_memory(tmp_path):
    from shutter.families.fasth3.pipeline import _load_contract
    old = dict(CONTRACT, dmd_denoising_steps=[1000, 700, 400, 150])
    config = tmp_path / "fastvideo_inference.json"
    config.write_text(json.dumps(old))
    manifest = tmp_path / "fasth3.json"
    manifest.write_text(json.dumps({"variant": "fasth3-omni-8-step-v1"}))
    assert _load_contract(tmp_path) == old
    manifest.write_text(json.dumps({"variant": "singularity-v2-ref2va"}))
    assert _load_contract(tmp_path) == CONTRACT
    assert json.loads(config.read_text()) == old


@pytest.mark.parametrize("folded,scale", [("0", 0.0625), ("1", 1.0)])
def test_lightx2v_refiner_header_alpha(tmp_path, folded, scale):
    mx = pytest.importorskip("mlx.core")
    from shutter.families.fasth3.lora import read
    path = str(tmp_path / "adapter.safetensors")
    key = "token_refiner.refiner_blocks.0.attn.out_proj"
    mx.save_safetensors(path, {key + ".lora_A.weight": mx.ones((128, 4)),
                               key + ".lora_B.weight": mx.ones((4, 128))},
                        metadata={"alpha": "8", "peft_scale_folded_into_B": folded})
    adapters, info = read(path, 1, 1, 4)
    assert info["skipped_tensors"] == 0
    assert adapters[-1, "attn.to_out.0"][0][2] == scale


def test_clear_adapters_on_streamed_refiner_shell():
    from types import SimpleNamespace
    from shutter.families.fasth3.pipeline import _clear_loras
    calls = []
    layer = SimpleNamespace(set_adapters=calls.append)
    block = SimpleNamespace(attn=SimpleNamespace(to_out=[layer]))
    shell = SimpleNamespace(token_refiner=SimpleNamespace(refiner_blocks=[block]))
    _clear_loras(shell)
    assert calls == [[]]
