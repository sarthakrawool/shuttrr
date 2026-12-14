"""The release signature guard (scripts/sparkle_ed25519.py).

`scripts/release.sh` signs Shuttrr.zip with Sparkle's sign_update, then checks the signature against the app
bundle's SUPublicEDKey, because sign_update --verify only compares against whichever key it was handed. These tests
pin the verifier to RFC 8032 (external truth) and to a signature made by Sparkle's own sign_update where the tool is
available, so a regression here cannot quietly weaken the release check.
"""

import base64
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("sparkle_ed25519", ROOT / "scripts" / "sparkle_ed25519.py")
ed = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ed)

# RFC 8032, section 7.1: (seed, public key, message, signature), all hex.
RFC8032 = [
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e397"
        "01cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f361"
        "3d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
    (
        "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        "af82",
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f"
        "760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    ),
]


@pytest.mark.parametrize("seed_hex,public_hex,message_hex,signature_hex", RFC8032)
def test_rfc8032_vectors(seed_hex, public_hex, message_hex, signature_hex):
    seed = bytes.fromhex(seed_hex)
    message = bytes.fromhex(message_hex)
    assert ed.public_key(seed) == bytes.fromhex(public_hex)
    assert ed.sign(seed, message) == bytes.fromhex(signature_hex)
    assert ed.verify(bytes.fromhex(public_hex), message, bytes.fromhex(signature_hex))


def test_a_tampered_message_or_signature_does_not_verify():
    seed = bytes.fromhex(RFC8032[0][0])
    message = b"Shuttrr 0.4.4 Shuttrr.zip"
    signature = ed.sign(seed, message)
    key = ed.public_key(seed)
    assert ed.verify(key, message, signature)
    assert not ed.verify(key, message + b" ", signature)
    assert not ed.verify(key, message, signature[:-1] + bytes([signature[-1] ^ 1]))
    assert not ed.verify(ed.public_key(bytes(32)), message, signature)
    assert not ed.verify(key, message, b"short")


def test_a_non_canonical_s_is_rejected():
    # S + L is the same point for a malleable implementation; RFC 8032 requires S < L.
    seed = bytes.fromhex(RFC8032[1][0])
    message = bytes.fromhex(RFC8032[1][2])
    signature = bytearray(ed.sign(seed, message))
    s = int.from_bytes(signature[32:], "little") + ed.L
    signature[32:] = s.to_bytes(32, "little")
    assert not ed.verify(ed.public_key(seed), message, bytes(signature))


def test_key_file_is_a_base64_seed(tmp_path):
    seed = bytes(range(32))
    key_file = tmp_path / "sparkle_ed25519_key"
    key_file.write_text(base64.b64encode(seed).decode() + "\n", encoding="utf-8")
    assert ed.load_key_file(str(key_file)) == seed
    # A legacy 64-byte secret (seed plus public half) still yields the seed.
    legacy = tmp_path / "legacy"
    legacy.write_text(base64.b64encode(seed + ed.public_key(seed)).decode(), encoding="utf-8")
    assert ed.load_key_file(str(legacy)) == seed
    short = tmp_path / "short"
    short.write_text(base64.b64encode(b"nope").decode(), encoding="utf-8")
    with pytest.raises(SystemExit):
        ed.load_key_file(str(short))


def test_cli_exit_codes_are_what_release_sh_reads(tmp_path):
    """release.sh branches on the process status, so pin it: 0 for the app's key, 1 for any other."""
    script = ROOT / "scripts" / "sparkle_ed25519.py"
    seed = bytes.fromhex(RFC8032[0][0])
    archive = tmp_path / "Shuttrr.zip"
    archive.write_bytes(b"release zip bytes")
    good = base64.b64encode(ed.public_key(seed)).decode()
    bad = base64.b64encode(ed.public_key(bytes(32))).decode()
    signature = base64.b64encode(ed.sign(seed, archive.read_bytes())).decode()

    def run(public_key):
        return subprocess.run(
            [sys.executable, str(script), "verify", "--public-key", public_key, str(archive), signature],
            capture_output=True, text=True,
        )

    assert run(good).returncode == 0
    assert run(bad).returncode == 1


def test_cli_verify_without_a_file_explains_itself():
    script = ROOT / "scripts" / "sparkle_ed25519.py"
    result = subprocess.run(
        [sys.executable, str(script), "verify", "--public-key", "AAAA"], capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "usage:" in result.stderr


def _sign_update():
    tool = ROOT / "app/Shutter/.build/artifacts/sparkle/Sparkle/bin/sign_update"
    return tool if tool.is_file() else None


def test_sparkle_sign_update_output_verifies(tmp_path):
    """The verifier accepts a signature Sparkle itself made, and refuses it under another key."""
    tool = _sign_update()
    if tool is None:
        pytest.skip("Sparkle's sign_update is not resolved in this checkout (swift package resolve)")
    seed = bytes(range(32))
    key_file = tmp_path / "key"
    key_file.write_text(base64.b64encode(seed).decode(), encoding="utf-8")
    archive = tmp_path / "Shuttrr.zip"
    archive.write_bytes(b"pretend this is the release zip")
    out = subprocess.run(
        [str(tool), "--ed-key-file", str(key_file), str(archive)],
        check=True, capture_output=True, text=True,
    ).stdout
    signature = base64.b64decode(out.split('sparkle:edSignature="')[1].split('"')[0])
    assert ed.verify(ed.public_key(seed), archive.read_bytes(), signature)
    assert not ed.verify(ed.public_key(bytes(32)), archive.read_bytes(), signature)
