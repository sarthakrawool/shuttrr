

def test_imagesr_catalog_is_pinned_to_the_official_bundle_and_listed():
    from shutter.core import catalog as cat
    e = cat.CATALOG["kandinsky-imagesr-2.0"]
    assert e["repo"] == "kandinskylab/Kandinsky-ImageSR-2.0" and len(e["revision"]) == 40
    big = [f for f in e["files"] if f["size"] > 10_000_000]
    assert big and all(f["sha256"] and len(f["sha256"]) == 64 for f in big)
    assert not any(str(f["path"]).startswith("assets/") for f in e["files"]) and e["download_skip"] == ["assets"]
    assert not e.get("hidden") and cat.CATALOG["kandinsky-vsr-2.0"].get("hidden")
    assert 7.0 <= e["size_gb"] <= 8.2          # GiB, without the assets folder
