#!/usr/bin/env bash
# Build a Shuttrr release: Shuttrr.dmg (first install), Shuttrr.zip (in-app updates) and appcast.xml (the feed
# Sparkle reads from https://github.com/sarthakrawool/shuttrr/releases/latest/download/appcast.xml).
#
#   scripts/release.sh VERSION [--notes FILE] [--check] [--publish]
#
# VERSION must match shutter/__init__.py and pyproject.toml. The zip is signed with this Mac's Sparkle EdDSA key
# (login Keychain, account "shuttrr", made once with Sparkle's generate_keys; the private key stays in the Keychain)
# or with an exported key named by SPARKLE_ED_KEY_FILE / SPARKLE_ED_KEY_SECRET. The signature is checked against the
# app bundle's own SUPublicEDKey, so a signature that installed copies would refuse stops the release instead of
# publishing a broken feed. Without --publish the script prints the `gh release create` command; with --publish it
# runs it (tag vVERSION on the current commit, marked Latest).
#
# --check validates everything that can be checked without building the app or signing a release file (versions,
# notes file, Sparkle's sign_update, and a throwaway probe signature against the app's SUPublicEDKey) and exits
# non-zero unless the release could be made. It writes no release artifact.
#
# If sign_update is missing the script runs `swift package resolve` in app/Shutter (a network fetch of Sparkle) to
# obtain it; SPARKLE_SIGN_UPDATE=/path/to/sign_update uses a copy from an official Sparkle release instead. If there
# is no Keychain key, sign with SPARKLE_ED_KEY_FILE=/path/to/ed25519-key or SPARKLE_ED_KEY_SECRET (Sparkle's
# --ed-key-file), which must be the key the app's SUPublicEDKey belongs to. No key means no release: no signature is
# ever faked or left blank.
#
# Output: app/build/release/VERSION/{Shuttrr.dmg,Shuttrr.zip,appcast.xml}
# Test-only environment overrides: RELEASE_DOWNLOAD_BASE (where the appcast says the zip lives),
# SHUTTER_BUNDLE_ID (passed to build_app.sh), RELEASE_OUT (output folder).
set -euo pipefail

OWNER="sarthakrawool"
REPO="shuttrr"
KEY_ACCOUNT="shuttrr"
MIN_MACOS="14.0"

VERSION=""
NOTES=""
PUBLISH=0
CHECK=0
while (( $# )); do
    case "$1" in
        --notes) [[ $# -ge 2 && -n "$2" ]] || { echo "error: --notes needs a file path" >&2; exit 2; }; NOTES="$2"; shift 2 ;;
        --check) CHECK=1; shift ;;
        --publish) PUBLISH=1; shift ;;
        -h|--help)
            sed -n '2,/^set -euo pipefail/{/^set -euo pipefail/d;p;}' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        -*) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
        *) VERSION="$1"; shift ;;
    esac
done
[[ -n "$VERSION" ]] || { echo "usage: scripts/release.sh VERSION [--notes FILE] [--check] [--publish]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TAG="v$VERSION"
OUT="${RELEASE_OUT:-$ROOT/app/build/release/$VERSION}"
BASE="${RELEASE_DOWNLOAD_BASE:-https://github.com/$OWNER/$REPO/releases/download/$TAG}"
SPARKLE_BIN="$ROOT/app/Shutter/.build/artifacts/sparkle/Sparkle/bin"

die() { echo "error: $*" >&2; exit 1; }

CHECKS_FAILED=0
check_ok() { echo "  ok    $*"; }
check_warn() { echo "  warn  $*"; }
check_fail() { echo "  FAIL  $*"; CHECKS_FAILED=$((CHECKS_FAILED + 1)); }

# The version is written in three places; they must agree. The third, the app's Info.plist, is written by
# app/scripts/build_app.sh at build time from this version (it falls back to shutter/__init__.py), so building
# without SHUTTER_VERSION cannot label a 0.4.4 app 0.4.3.
PYV="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' shutter/__init__.py)"
TOMLV="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"
[[ "$PYV" == "$VERSION" ]] || die "shutter/__init__.py says $PYV, not $VERSION"
[[ "$TOMLV" == "$VERSION" ]] || die "pyproject.toml says $TOMLV, not $VERSION"

# The app's engine upgrade reinstalls from the bundled pyproject.toml: it must parse.
python3 -c 'import sys, tomllib; tomllib.load(open(sys.argv[1], "rb"))' pyproject.toml \
    || die "pyproject.toml does not parse"

NOTES_OK=0
if [[ -n "$NOTES" ]]; then
    [[ -f "$NOTES" ]] || die "release notes file not found: $NOTES"
    if grep -q "$VERSION" "$NOTES"; then
        NOTES_OK=1
    else
        echo "warning: $NOTES never mentions $VERSION" >&2
    fi
fi

# Sparkle's sign_update signs Shuttrr.zip. It ships in the resolved Sparkle package artifact, not in this repo, so a
# fresh checkout has to fetch Sparkle first; a copy from an official Sparkle release works too (SPARKLE_SIGN_UPDATE).
SIGN_UPDATE=""
find_sign_update() {
    local candidate
    for candidate in "${SPARKLE_SIGN_UPDATE:-}" "$SPARKLE_BIN/sign_update"; do
        [[ -n "$candidate" && -x "$candidate" ]] && { SIGN_UPDATE="$candidate"; return 0; }
    done
    return 1
}
if ! find_sign_update && (( ! CHECK )); then
    echo "==> Sparkle's sign_update is missing; resolving the Swift package (network: github.com)"
    ( cd app/Shutter && swift package resolve ) || true
    find_sign_update || true
fi

# The signing key: the Sparkle EdDSA key in this Mac's login Keychain (service https://sparkle-project.org, account
# shuttrr), unless SPARKLE_ED_KEY_FILE or SPARKLE_ED_KEY_SECRET names the key another way (Sparkle's --ed-key-file).
# No key, no release: an unsigned or placeholder signature is never produced.
KEY_SOURCE=""
SIGN_ARGS=()
if security find-generic-password -s "https://sparkle-project.org" -a "$KEY_ACCOUNT" >/dev/null 2>&1; then
    KEY_SOURCE="Keychain (account $KEY_ACCOUNT)"
    SIGN_ARGS=(--account "$KEY_ACCOUNT")
elif [[ -n "${SPARKLE_ED_KEY_FILE:-}" ]]; then
    [[ -f "$SPARKLE_ED_KEY_FILE" ]] || die "SPARKLE_ED_KEY_FILE=$SPARKLE_ED_KEY_FILE does not exist"
    KEY_SOURCE="key file $SPARKLE_ED_KEY_FILE"
    SIGN_ARGS=(--ed-key-file "$SPARKLE_ED_KEY_FILE")
elif [[ -n "${SPARKLE_ED_KEY_SECRET:-}" ]]; then
    KEY_SOURCE="SPARKLE_ED_KEY_SECRET"
    SIGN_ARGS=(--ed-key-file -)
fi

sign_with_key() {   # FILE: sign it, print sign_update's appcast attributes
    if [[ "$KEY_SOURCE" == "SPARKLE_ED_KEY_SECRET" ]]; then
        printf '%s\n' "$SPARKLE_ED_KEY_SECRET" | "$SIGN_UPDATE" "${SIGN_ARGS[@]}" "$1"
    else
        "$SIGN_UPDATE" "${SIGN_ARGS[@]}" "$1"
    fi
}

verify_with_key() {  # FILE SIGNATURE: Sparkle's own verification, with the same key that signed
    if [[ "$KEY_SOURCE" == "SPARKLE_ED_KEY_SECRET" ]]; then
        printf '%s\n' "$SPARKLE_ED_KEY_SECRET" | "$SIGN_UPDATE" "${SIGN_ARGS[@]}" --verify "$1" "$2" >/dev/null
    else
        "$SIGN_UPDATE" "${SIGN_ARGS[@]}" --verify "$1" "$2" >/dev/null
    fi
}

# The app's SUPublicEDKey is what every installed copy trusts (Sparkle reads it from the bundle). An exported key can
# be checked before anything is built, and so can the Keychain key: sign a throwaway file, then verify that signature
# against the public key the bundle ships. A wrong key stops the release here instead of after a build (and the DMG
# step, which takes over the desktop) and instead of publishing a feed no install would accept.
APP_KEY_EXPECTED="$(sed -n 's/^ED_PUBLIC_KEY="\(.*\)"/\1/p' app/scripts/build_app.sh)"
KEY_PROBLEM=""
if [[ -n "$KEY_SOURCE" && -n "$SIGN_UPDATE" ]]; then
    PROBE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/shuttrr-release-probe.XXXXXX")"
    trap 'rm -rf "$PROBE_DIR"' EXIT
    printf 'Shuttrr %s signing key probe\n' "$VERSION" > "$PROBE_DIR/probe"
    if ! PROBE_ATTRS="$(sign_with_key "$PROBE_DIR/probe" 2>&1)"; then
        KEY_PROBLEM="$KEY_SOURCE could not sign (is it a Sparkle EdDSA key?): $(printf '%s' "$PROBE_ATTRS" | tail -2 | tr '\n' ' ')"
    else
        PROBE_SIG="$(printf '%s' "$PROBE_ATTRS" | sed -n 's/.*sparkle:edSignature="\([^"]*\)".*/\1/p')"
        if [[ -z "$PROBE_SIG" ]]; then
            KEY_PROBLEM="$KEY_SOURCE produced no signature"
        elif ! python3 scripts/sparkle_ed25519.py verify --public-key "$APP_KEY_EXPECTED" "$PROBE_DIR/probe" "$PROBE_SIG" >/dev/null 2>&1; then
            KEY_PROBLEM="$KEY_SOURCE is not the key whose public half is the app's SUPublicEDKey ($APP_KEY_EXPECTED), so every update it signed would be refused by installed copies"
        fi
    fi
fi

if (( CHECK )); then
    echo "==> checking the $VERSION release inputs (nothing is built or published)"
    check_ok "shutter/__init__.py says $VERSION"
    check_ok "pyproject.toml says $VERSION and parses"
    if [[ -n "$NOTES" ]]; then
        if (( NOTES_OK )); then
            check_ok "release notes $NOTES mention $VERSION"
        else
            check_fail "release notes $NOTES never mention $VERSION"
        fi
    else
        check_warn "no --notes file: the appcast will link the GitHub release page instead of inlining notes"
    fi
    if [[ -n "$SIGN_UPDATE" ]]; then
        check_ok "Sparkle sign_update: $SIGN_UPDATE"
    else
        check_fail "Sparkle sign_update is missing; run 'swift package resolve' in app/Shutter or set SPARKLE_SIGN_UPDATE"
    fi
    if [[ -n "$KEY_SOURCE" ]]; then
        if [[ -n "$KEY_PROBLEM" ]]; then
            check_fail "$KEY_PROBLEM"
        elif [[ -n "$SIGN_UPDATE" ]]; then
            check_ok "Sparkle signing key: $KEY_SOURCE (a probe signature verifies with the app's SUPublicEDKey)"
        else
            check_ok "Sparkle signing key: $KEY_SOURCE (not exercised: sign_update is missing)"
        fi
    else
        check_fail "no Sparkle signing key: add it to the Keychain (account $KEY_ACCOUNT) or set SPARKLE_ED_KEY_FILE"
    fi
    if (( CHECKS_FAILED )); then
        echo "==> $CHECKS_FAILED input(s) missing: this machine cannot make the $VERSION release yet" >&2
        exit 1
    fi
    echo "==> all inputs are in place; run: scripts/release.sh $VERSION${NOTES:+ --notes $NOTES} (then --publish on the pushed commit)"
    exit 0
fi

[[ -n "$SIGN_UPDATE" ]] || die "Sparkle's sign_update was not found: run 'swift package resolve' in app/Shutter (needs github.com), or take the tool from an official Sparkle release (https://github.com/sparkle-project/Sparkle/releases) and set SPARKLE_SIGN_UPDATE=/path/to/Sparkle/bin/sign_update. No signature is faked."
[[ -n "$KEY_SOURCE" ]] || die "no Sparkle EdDSA signing key on this Mac: add it to the login Keychain (Sparkle's generate_keys --account $KEY_ACCOUNT), or export the key and set SPARKLE_ED_KEY_FILE or SPARKLE_ED_KEY_SECRET. Refusing to publish an update the app cannot verify."
[[ -z "$KEY_PROBLEM" ]] || die "$KEY_PROBLEM. Nothing was built or published."

echo "==> building Shuttrr $VERSION"
SHUTTER_VERSION="$VERSION" app/scripts/build_app.sh --dmg
APP="$ROOT/app/build/Shuttrr.app"
python3 -c 'import sys, tomllib; tomllib.load(open(sys.argv[1], "rb"))' "$APP/Contents/Resources/engine/pyproject.toml" \
    || die "the bundled pyproject.toml does not parse"
BUILT="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")"
[[ "$BUILT" == "$VERSION" ]] || die "built app says $BUILT"
APP_PUBKEY="$(/usr/libexec/PlistBuddy -c 'Print :SUPublicEDKey' "$APP/Contents/Info.plist" 2>/dev/null || true)"
[[ -n "$APP_PUBKEY" ]] || die "the built app has no SUPublicEDKey, so no update signature could ever verify"

rm -rf "$OUT"
mkdir -p "$OUT"
cp "$ROOT/app/build/Shuttrr.dmg" "$OUT/Shuttrr.dmg"
echo "==> zipping"
ditto -c -k --sequesterRsrc --keepParent "$APP" "$OUT/Shuttrr.zip"

echo "==> signing the zip (EdDSA key from $KEY_SOURCE)"
SIG_ATTRS="$(sign_with_key "$OUT/Shuttrr.zip")"
SIG="$(printf '%s' "$SIG_ATTRS" | sed -n 's/.*sparkle:edSignature="\([^"]*\)".*/\1/p')"
LEN="$(printf '%s' "$SIG_ATTRS" | sed -n 's/.*length="\([0-9]*\)".*/\1/p')"
[[ -n "$SIG" && -n "$LEN" ]] || die "could not read the signature from sign_update"
verify_with_key "$OUT/Shuttrr.zip" "$SIG" || die "the signature does not verify with the signing key"
# sign_update --verify only proves the signature matches whatever key it was handed. Installed copies trust
# SUPublicEDKey from the bundle, so check the same thing they will: the signature against that public key
# (scripts/sparkle_ed25519.py, standard library only, RFC 8032 vectors in tests/test_sparkle_ed25519.py).
python3 "$ROOT/scripts/sparkle_ed25519.py" verify --public-key "$APP_PUBKEY" "$OUT/Shuttrr.zip" "$SIG" >/dev/null \
    || die "the zip signature does not verify against the app's SUPublicEDKey ($APP_PUBKEY): that is not the key Shuttrr updates trust, so every install would refuse this update. Nothing was published."

# Release notes inside the appcast, so Sparkle's update window shows them (a link would load the whole GitHub
# page). From --notes: "- " lines become a list, other lines paragraphs; an indented line (or any line right after
# another one, with no blank line between) continues the item or paragraph above. Without --notes: a link.
NOTES_XML="      <sparkle:releaseNotesLink>https://github.com/$OWNER/$REPO/releases/tag/$TAG</sparkle:releaseNotesLink>"
if [[ -n "$NOTES" ]]; then
    NOTES_HTML="$(python3 - "$NOTES" "$VERSION" <<'PY'
import html, sys
lines = [l.rstrip() for l in open(sys.argv[1], encoding="utf-8")]
out, items, para = [f"<h2>Shuttrr {html.escape(sys.argv[2])}</h2>"], [], []
def flush_p():
    if para: out.append(f"<p>{html.escape(' '.join(para))}</p>"); para.clear()
def flush():
    flush_p()
    if items: out.append("<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>"); items.clear()
for l in lines:
    if l.startswith(("- ", "* ")): flush_p(); items.append(l[2:].strip())
    elif not l.strip(): flush_p() if not items else flush()
    elif items: items[-1] += " " + l.strip()
    else: para.append(l.strip())
flush()
print("".join(out).replace("]]>", "]]&gt;"))
PY
)"
    NOTES_XML="      <description><![CDATA[$NOTES_HTML]]></description>"
fi

PUBDATE="$(LC_ALL=C date -u '+%a, %d %b %Y %H:%M:%S +0000')"
cat > "$OUT/appcast.xml" <<XML
<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0" xmlns:sparkle="http://www.andymatuschak.org/xml-namespaces/sparkle" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <channel>
    <title>Shuttrr</title>
    <link>https://github.com/$OWNER/$REPO</link>
    <description>Shuttrr updates</description>
    <language>en</language>
    <item>
      <title>Shuttrr $VERSION</title>
      <pubDate>$PUBDATE</pubDate>
      <sparkle:version>$VERSION</sparkle:version>
      <sparkle:shortVersionString>$VERSION</sparkle:shortVersionString>
      <sparkle:minimumSystemVersion>$MIN_MACOS</sparkle:minimumSystemVersion>
$NOTES_XML
      <enclosure url="$BASE/Shuttrr.zip" length="$LEN" type="application/octet-stream" sparkle:edSignature="$SIG"/>
    </item>
  </channel>
</rss>
XML
python3 - "$OUT/appcast.xml" <<'PY' || die "appcast.xml is not valid XML"
import sys, xml.etree.ElementTree as ET
ET.parse(sys.argv[1])
PY

echo "==> SHA-256"
(cd "$OUT" && shasum -a 256 Shuttrr.dmg Shuttrr.zip appcast.xml)

COMMIT="$(git rev-parse HEAD)"
CMD=(gh release create "$TAG" "$OUT/Shuttrr.dmg" "$OUT/Shuttrr.zip" "$OUT/appcast.xml"
     --repo "$OWNER/$REPO" --target "$COMMIT" --title "Shuttrr $VERSION" --latest)
if [[ -n "$NOTES" ]]; then CMD+=(--notes-file "$NOTES"); else CMD+=(--generate-notes); fi

if (( PUBLISH )); then
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "uncommitted changes: commit and push first"
    git fetch -q origin main
    [[ "$(git rev-parse origin/main)" == "$COMMIT" ]] || die "HEAD is not origin/main: push first"
    echo "==> publishing $TAG"
    "${CMD[@]}"
else
    echo
    echo "Release files are in $OUT. To publish:"
    printf ' %q' "${CMD[@]}"; echo
fi
