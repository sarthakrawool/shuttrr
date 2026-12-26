"""Krea 2 Turbo / Kromoss realism toggle: the request-options sheet offers it (recommended on when the model
configures default_loras), and the adapter applies those defaults only while the request carries no explicit
loras list (params.loras [] turns them off; an explicit list wins)."""

import pytest

from shutter.adapters.krea2 import Krea2Adapter
from shutter.adapters.kromoss import KromossAdapter
from shutter.core import request_options as ro
from shutter.core.config import Config
from shutter.core.memory import GB
from shutter.types import JobRequest

DEFAULT_LORAS = [{"path": "/models/Krea2_RealPics_v2.safetensors", "strength": 1.0}]
KREA2 = "krea2-turbo-8bit"
KROMOSS = "kromoss-8bit"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home"))
    c = Config.load()
    c.ensure_dirs()
    c.models[KREA2] = {"adapter": "krea2", "dir": str(tmp_path / "krea2"),
                       "options": {"default_loras": DEFAULT_LORAS, "default_prompt_suffix": "sharp focus",
                                   "default_negative_prompt": "blurry"}}
    c.models[KROMOSS] = {"adapter": "kromoss", "dir": str(tmp_path / "kromoss"),
                         "options": {"default_loras": DEFAULT_LORAS}}
    c.save()
    return c


def test_options_offered_and_default_on(cfg):
    for mid in (KREA2, KROMOSS):
        o = ro.request_options(cfg, mid, 16 * GB)
        assert o["realism_lora"] is True and o["realism_lora_default"] is True
    # and they survive a config reload (the endpoint reads the file, not live adapters)
    o = ro.request_options(Config.load(), KREA2, 16 * GB)
    assert o["realism_lora"] is True and o["realism_lora_default"] is True


def test_default_off_without_configured_loras(cfg):
    cfg.models[KREA2]["options"] = {}
    cfg.save()
    o = ro.request_options(Config.load(), KREA2, 16 * GB)
    assert o["realism_lora"] is True and o["realism_lora_default"] is False
    # the model's own options can switch the recommendation off
    cfg.models[KREA2]["options"] = {"default_loras": DEFAULT_LORAS, "realism_lora": False}
    cfg.save()
    o = ro.request_options(Config.load(), KREA2, 16 * GB)
    assert o["realism_lora"] is True and o["realism_lora_default"] is False


@pytest.mark.parametrize("adapter_cls", [Krea2Adapter, KromossAdapter])
def test_default_loras_apply_only_without_explicit_list(adapter_cls, tmp_path):
    ad = adapter_cls("m", tmp_path, {"default_loras": DEFAULT_LORAS})
    on = ad.settings_for(JobRequest(model="m", prompt="a cat"))
    assert on.loras == DEFAULT_LORAS                                  # toggle on: the sheet sends no loras
    off = ad.settings_for(JobRequest(model="m", prompt="a cat", params={"loras": []}))
    assert off.loras == []                                             # toggle off: [] wins over the defaults
    own = ad.settings_for(JobRequest(model="m", prompt="a cat",
                                     params={"loras": [{"path": "/models/own.safetensors", "strength": 0.5}]}))
    assert own.loras == [{"path": "/models/own.safetensors", "strength": 0.5}]
