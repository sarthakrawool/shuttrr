"""Cancel points inside Drama 3 (0.3.8): a cancel stops the model load (between layers), the decode (every frame)
and the codec (every window) instead of waiting for the whole load or chunk; a stopped load leaves nothing behind."""

from __future__ import annotations

import inspect
import sys
import textwrap
import time

import pytest

from shutter.families.drama3 import interrupt
from shutter.types import Cancelled

from tests.test_drama3_adapter import FAKE, Pool, adapter, ctx_for, fake_tf, job  # noqa: F401  (fixture)

SLOW = {
    "generate.py": FAKE["generate.py"].replace(
        "                self.codec = Codec(model_dir)",
        textwrap.indent(textwrap.dedent("""\
            self.codec = Codec(model_dir)
            from shutter.families.drama3 import interrupt
            import time
            for layer in range(LAYERS):        # the streamed load: one poll per backbone layer
                interrupt.poll()
                time.sleep(LAYER_S)
            LOADED.append(str(model_dir))"""), "                ")
    ).replace(
        "                CALLS.append({",
        textwrap.indent(textwrap.dedent("""\
            from shutter.families.drama3 import interrupt
            import time
            for frame in range(FRAMES):        # the decode: one poll per frame
                interrupt.poll()
                time.sleep(FRAME_S)
            CALLS.append({"""), "                ")
    ).replace("LOADS = []", "LOADS = []\n        LOADED = []\n        LAYERS, LAYER_S, FRAMES, FRAME_S = 0, 0.0, 0, 0.0"),
}


@pytest.fixture
def slow_tf(fake_tf):
    gen = fake_tf / "tensorfold" / "families" / "drama3" / "generate.py"
    gen.write_text(textwrap.dedent(SLOW["generate.py"]))
    return fake_tf


def timed_ctx(tmp_path, after_s, pool=None):
    """A RunContext whose check_cancelled raises once `after_s` seconds have passed."""
    c = ctx_for(tmp_path, pool=pool)
    t0 = time.monotonic()

    def check():
        if time.monotonic() - t0 >= after_s:
            raise Cancelled("cancelled")
    c.check_cancelled = check
    return c


def gen_module(a):
    a.tensorfold()
    return sys.modules["tensorfold.families.drama3.generate"]


def test_cancel_during_the_load_stops_between_layers_and_pools_nothing(tmp_path, slow_tf):
    a = adapter(tmp_path, slow_tf)
    g = gen_module(a)
    g.LAYERS, g.LAYER_S = 400, 0.05          # a 20 s load
    pool = Pool()
    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        a.run(job(tmp_path), timed_ctx(tmp_path, 0.5, pool))
    took = time.monotonic() - t0
    assert took < 2.0, f"cancel during the load took {took:.1f} s"
    assert g.LOADED == [] and pool.items == {}          # the half-loaded model is not kept
    assert interrupt.get_check() is None                # the check is not left behind on the thread


def test_cancel_during_the_decode_stops_within_frames(tmp_path, slow_tf):
    a = adapter(tmp_path, slow_tf)
    g = gen_module(a)
    g.FRAMES, g.FRAME_S = 2000, 0.01         # a 20 s decode
    pool = Pool()
    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        a.run(job(tmp_path), timed_ctx(tmp_path, 0.5, pool))
    took = time.monotonic() - t0
    assert took < 2.0, f"cancel during the decode took {took:.1f} s"
    assert g.CALLS == []                                # the take never finished
    assert list(pool.items) and interrupt.get_check() is None   # the loaded model stays warm for the next take


def test_a_take_that_is_not_cancelled_is_unchanged(tmp_path, slow_tf):
    a = adapter(tmp_path, slow_tf)
    g = gen_module(a)
    g.LAYERS, g.FRAMES = 30, 30
    out = a.run(job(tmp_path, seed=3), ctx_for(tmp_path))
    assert [c["seed"] for c in g.CALLS] == [3] and out["takes"][0]["frames"] == 22
    assert interrupt.get_check() is None


def test_the_real_runtime_polls_in_the_load_the_decode_and_the_codec():
    from shutter.families.drama3 import codec, generate, model
    assert "interrupt.poll()" in inspect.getsource(generate.Drama3Generator.iter_frames)
    assert inspect.getsource(generate.Drama3Generator.iter_frames).count("interrupt.poll()") >= 2  # prefill + frames
    assert inspect.getsource(model.Drama3.load).count("interrupt.poll()") >= 2      # weight files + layers
    assert "interrupt.poll()" in inspect.getsource(codec.Codec.decode)


def test_codec_decode_stops_between_windows():
    import mlx.core as mx

    from shutter.families.drama3.codec import Codec

    class Stub:
        class quantizer:
            @staticmethod
            def decode(codes):
                return mx.zeros((1, 8, 64))           # 64 latent steps

        @staticmethod
        def decoder(x):
            return mx.zeros((1, 1, int(x.shape[-1]) * 512))

    c = Codec.__new__(Codec)
    c.model = Stub()
    polls = []

    def check():
        polls.append(1)
        if len(polls) >= 3:
            raise Cancelled("cancelled")
    interrupt.set_check(check)
    try:
        with pytest.raises(Cancelled):
            c.decode([[0] * 16] * 10, window=8)       # 8 windows; stops at the 3rd
    finally:
        interrupt.set_check(None)
    assert len(polls) == 3
    interrupt.set_check(None)
    audio = c.decode([[0] * 16] * 10, window=8)       # no check: the whole clip
    assert int(audio.shape[0]) > 0
