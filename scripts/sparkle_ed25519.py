#!/usr/bin/env python3
"""Ed25519 (RFC 8032) signing and verification, standard library only.

`scripts/release.sh` uses this to check that the Sparkle signature on the release zip verifies against the public
key the app itself carries (`SUPublicEDKey` in the built Info.plist). Sparkle's own `sign_update --verify` proves a
signature is well formed against the key it was handed; it cannot tell you that key is the update key this app
trusts. A signature from the wrong key would publish an appcast every installed copy rejects, so the release script
checks with the public key from the bundle.

Usage:
  python3 scripts/sparkle_ed25519.py verify --public-key BASE64 FILE SIGNATURE_B64
  python3 scripts/sparkle_ed25519.py sign (--seed-hex HEX | --key-file BASE64FILE) FILE   (tests; releases use sign_update)
  python3 scripts/sparkle_ed25519.py public-key (--seed-hex HEX | --key-file BASE64FILE)
"""

from __future__ import annotations

import base64
import hashlib
import sys

P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, P - 2, P) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)

# Extended homogeneous coordinates (X, Y, Z, T), with x = X/Z, y = Y/Z and T = XY/Z.
IDENTITY = (0, 1, 1, 0)


def _recover_x(y: int, sign: int) -> int | None:
    if y >= P:
        return None
    x2 = (y * y - 1) * pow(D * y * y + 1, P - 2, P) % P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P:
        x = x * SQRT_M1 % P
    if (x * x - x2) % P:
        return None
    if x & 1 != sign:
        x = P - x
    return x


def _decode(point: bytes) -> tuple[int, int, int, int] | None:
    if len(point) != 32:
        return None
    y = int.from_bytes(point, "little") & ((1 << 255) - 1)
    sign = point[31] >> 7
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % P)


def _encode(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = point
    zi = pow(z, P - 2, P)
    x, y = x * zi % P, y * zi % P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    a = (p[1] - p[0]) * (q[1] - q[0]) % P
    b = (p[1] + p[0]) * (q[1] + q[0]) % P
    c = 2 * p[3] * q[3] * D % P
    d = 2 * p[2] * q[2] % P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def _mul(point: tuple[int, int, int, int], scalar: int) -> tuple[int, int, int, int]:
    result = IDENTITY
    addend = point
    while scalar:
        if scalar & 1:
            result = _add(result, addend)
        addend = _add(addend, addend)
        scalar >>= 1
    return result


_BASE_Y = 4 * pow(5, P - 2, P) % P
BASE = (_recover_x(_BASE_Y, 0), _BASE_Y, 1, _recover_x(_BASE_Y, 0) * _BASE_Y % P)


def _clamped_scalar(digest: bytes) -> int:
    """RFC 8032 section 5.1.5: clear the low three bits and bit 255, set bit 254."""
    clamped = bytearray(digest[:32])
    clamped[0] &= 248
    clamped[31] &= 127
    clamped[31] |= 64
    return int.from_bytes(clamped, "little")


def public_key(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError("an Ed25519 seed is 32 bytes")
    digest = hashlib.sha512(seed).digest()
    return _encode(_mul(BASE, _clamped_scalar(digest)))


def sign(seed: bytes, message: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError("an Ed25519 seed is 32 bytes")
    digest = hashlib.sha512(seed).digest()
    scalar = _clamped_scalar(digest)
    prefix = digest[32:]
    key = _encode(_mul(BASE, scalar))
    nonce = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % L
    r = _encode(_mul(BASE, nonce))
    challenge = int.from_bytes(hashlib.sha512(r + key + message).digest(), "little") % L
    return r + ((nonce + challenge * scalar) % L).to_bytes(32, "little")


def verify(key: bytes, message: bytes, signature: bytes) -> bool:
    if len(key) != 32 or len(signature) != 64:
        return False
    a = _decode(key)
    if a is None:
        return False
    r_bytes, s_bytes = signature[:32], signature[32:]
    s = int.from_bytes(s_bytes, "little")
    # Reject a non-canonical S; RFC 8032 requires 0 <= S < L (malleability guard).
    if s >= L:
        return False
    r = _decode(r_bytes)
    if r is None:
        return False
    challenge = int.from_bytes(hashlib.sha512(r_bytes + key + message).digest(), "little") % L
    expected = _add(r, _mul(a, challenge))
    actual = _mul(BASE, s)
    # Compare in extended coordinates instead of encoding, so a valid but differently represented point passes.
    return (expected[0] * actual[2] - actual[0] * expected[2]) % P == 0 and (
        expected[1] * actual[2] - actual[1] * expected[2]
    ) % P == 0


def _b64decode(value: str, what: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except Exception as exc:  # noqa: BLE001 - report the option name, not a stack trace
        raise SystemExit(f"error: {what} is not valid base64: {exc}") from None


def load_key_file(path: str) -> bytes:
    """The 32-byte Ed25519 seed from a Sparkle key file (base64, as generate_keys and --ed-key-file use).

    A legacy 64-byte secret (seed + public half) is accepted; the seed is the first 32 bytes.
    """
    text = open(path, encoding="utf-8").read().strip()
    raw = _b64decode(text, f"key file {path}")
    if len(raw) not in (32, 64):
        raise SystemExit(f"error: key file {path} holds {len(raw)} bytes; Sparkle writes a base64 32-byte seed")
    return raw[:32]


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if len(argv) > 1 else 2
    command = argv[1]
    options: dict[str, str] = {}
    positional: list[str] = []
    args = argv[2:]
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ("--public-key", "--seed-hex", "--signature", "--key-file"):
            if index + 1 >= len(args):
                raise SystemExit(f"error: {arg} needs a value")
            options[arg.lstrip("-").replace("-", "_")] = args[index + 1]
            index += 2
            continue
        positional.append(arg)
        index += 1

    def seed_value() -> bytes:
        if "key_file" in options:
            return load_key_file(options["key_file"])
        hex_value = options.get("seed_hex", "")
        if not hex_value:
            raise SystemExit("error: give --seed-hex HEX or --key-file BASE64FILE")
        try:
            return bytes.fromhex(hex_value)
        except ValueError as exc:
            raise SystemExit(f"error: --seed-hex is not hex: {exc}") from None

    if command == "public-key":
        print(base64.b64encode(public_key(seed_value())).decode())
        return 0
    if command == "sign":
        if len(positional) != 1:
            raise SystemExit("usage: sparkle_ed25519.py sign --seed-hex HEX FILE")
        with open(positional[0], "rb") as handle:
            message = handle.read()
        print(base64.b64encode(sign(seed_value(), message)).decode())
        return 0
    if command == "verify":
        if not positional:
            raise SystemExit("usage: sparkle_ed25519.py verify --public-key B64 FILE SIGNATURE_B64")
        key = _b64decode(options.get("public_key", ""), "--public-key")
        signature = _b64decode(
            options.get("signature") or (positional[1] if len(positional) > 1 else ""), "signature"
        )
        with open(positional[0], "rb") as handle:
            message = handle.read()
        if not verify(key, message, signature):
            print("signature does NOT verify against the given public key", file=sys.stderr)
            return 1
        print("ok: signature verifies against the given public key")
        return 0
    raise SystemExit(f"error: unknown command {command!r} (try --help)")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
