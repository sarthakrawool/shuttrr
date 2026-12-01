"""Kandinsky VSR adapter: request rules and the staged memory estimate (no weights needed)."""

import pytest

from shutter.adapters.kandinsky_vsr import KandinskyVSRAdapter, parse_scale
from shutter.families.kandinsky_vsr.run import fit_frames
from shutter.types import GB, JobRequest


def test_scales_and_frames():
    assert parse_scale("2x") == 2 and parse_scale(4) == 4 and parse_scale("2.25") == 2.25
    with pytest.raises(ValueError):
        parse_scale(3)
    assert fit_frames(121) == 121 and fit_frames(124) == 121 and fit_frames(4) == 1


def test_settings_rules(tmp_path):
    a = KandinskyVSRAdapter("v", tmp_path, {})
    s = a.settings_for(JobRequest(model="v", params={"upscale_factor": 4, "attention": "dense"}))
    assert s["scale"] == 4 and s["attention"] == "dense"
    assert a.settings_for(JobRequest(model="v"))["attention"] == "dense"
    assert a.settings_for(JobRequest(model="v", params={"attention": "nabla"}))["attention"] == "nabla_flash"
    for bad in ({"attention": "flash"}, {"tiles_batch": 9}, {"overlap": 1.5}, {"decode_chunk": 0}):
        with pytest.raises(ValueError):
            a.settings_for(JobRequest(model="v", params=bad))


def test_estimate_is_one_stage_not_the_sum(tmp_path):
    a = KandinskyVSRAdapter("v", tmp_path, {})
    e = a.estimate(JobRequest(model="v", params={"input_size": "512x768", "input_frames": 121}))
    assert 4 * GB < e.peak < 12 * GB          # largest stage, never all four models together (~10.6 GB)
    assert "decode" in e.note


def _req(frames=121, size="512x768", total=16, budget=None, **p):
    params = {"input_size": size, "input_frames": frames, "total_bytes": int(total * GB), **p}
    if budget is not None:
        params["budget_bytes"] = int(budget * GB)
    return JobRequest(model="v", params=params)


def test_memory_plans_get_smaller_and_auto_picks_the_fastest_that_fits(tmp_path):
    from shutter.adapters.kandinsky_vsr import PLAN_ORDER
    a = KandinskyVSRAdapter("v", tmp_path, {})
    peaks = [a.plan_peak(_req(), p) for p in PLAN_ORDER]
    assert peaks == sorted(peaks, reverse=True) and peaks[-1] < peaks[0]
    assert a.choose_plan(_req(total=64, budget=40))["plan"] == "full"
    assert a.choose_plan(_req(total=16, budget=peaks[1] / GB + 1.1))["plan"] in ("lean", "full")
    small = a.choose_plan(_req(total=16, budget=peaks[-1] / GB + 1.05))
    assert small["plan"] == "tight" and not small["why"]
    waits = a.choose_plan(_req(total=16, budget=2))         # not enough free now: tight, the engine waits
    assert waits["plan"] == "tight" and waits["why"]
    assert a.choose_plan(_req(total=64, budget=40, memory="lean"))["plan"] == "lean"


def test_tight_keeps_the_model_8bit_unless_precision_is_given(tmp_path):
    a = KandinskyVSRAdapter("v", tmp_path, {})
    t = a.stage_peaks(_req(), "tight")
    t16 = a.stage_peaks(_req(precision="bf16"), "tight")
    assert t["denoise"] < t16["denoise"]
    with pytest.raises(ValueError):
        a.settings_for(_req(precision="3bit"))
    with pytest.raises(ValueError):
        a.settings_for(_req(memory="huge"))


def test_a_clip_that_cannot_fit_is_refused_with_a_sentence(tmp_path):
    a = KandinskyVSRAdapter("v", tmp_path, {})
    with pytest.raises(ValueError) as ex:
        a.estimate(_req(frames=361, total=8, budget=4))
    msg = str(ex.value)
    assert "GB" in msg and "this Mac" in msg and "Traceback" not in msg
    # the same clip at 5 s fits a 16 GB Mac (tight plan at most)
    assert a.estimate(_req(frames=121, total=16, budget=12)).peak < 13 * GB


def test_refusal_names_the_longest_clip_that_fits(tmp_path):
    a = KandinskyVSRAdapter("v", tmp_path, {})
    usable = a.plan_peak(_req(frames=121), "tight") + int(0.1 * GB)
    assert 117 <= a.max_frames_for(_req(), usable) <= 121


def test_time_estimate_scales_with_frames(tmp_path):
    a = KandinskyVSRAdapter("v", tmp_path, {})
    t25, t121 = a.seconds_for(_req(frames=25), "full")["seconds"], a.seconds_for(_req(frames=121), "full")["seconds"]
    assert 2 < t121 / t25 < 10
