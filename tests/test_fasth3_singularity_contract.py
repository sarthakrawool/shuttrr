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
    "dmd_denoising_steps": [1000, 700, 400, 150],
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
