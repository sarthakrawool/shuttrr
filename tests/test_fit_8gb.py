"""An 8 GB M1 stood in: what the fit classifier says for the small models. SMALL_MAC_BYTES (24 GB) only picks
small-Mac defaults (sizes, Fast-mode step); whether a model is offered comes from classify_fit. Reported, not
asserted to a level (no 8 GB hardware to check on): the test only checks the classifier answers for each."""

from shutter.core import catalog as cat
from shutter.core.memory import GB

MODELS = ("z-image-turbo-8bit", "minimax-h3-image-8bit", "wan2.1-t2v-1.3b-8bit")


def test_8gb_m1_fit(monkeypatch, capsys):
    monkeypatch.setattr(cat, "chip_info", lambda: {"name": "Apple M1", "tier": "base", "gpu_cores": 8})
    total = 8 * GB
    for mid in MODELS:
        r = cat.classify_fit(mid, total)
        assert r["level"] in ("recommended", "barely", "no_fit")
        print(f"8 GB M1  {mid}: {r['level']}  peak {r['peak_bytes'] / GB:.2f} GB  usable "
              f"{r['usable_bytes'] / GB:.2f} GB  at {r['at']}  measured={r['measured']}  ({r['reason']})")
    assert 0 < total < cat.SMALL_MAC_BYTES
