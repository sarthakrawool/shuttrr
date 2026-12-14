#!/usr/bin/env bash
# Build Shuttrr.app from the Swift package and ad-hoc sign it. The product is called Shuttrr; the executable,
# bundle id, Swift package and folders keep the old "shutter" spelling so settings and paths keep working.
# Usage: app/scripts/build_app.sh [--dmg]   (output: app/build/Shuttrr.app, with --dmg also app/build/Shuttrr.dmg)
# The engine sources (pyproject.toml, README.md, scripts/bootstrap.sh, the shutter package) are copied into
# Contents/Resources/engine, so the first-run window can install the engine with no repo checkout.
set -euo pipefail

MAKE_DMG=0
for arg in "$@"; do
    case "$arg" in
        --dmg) MAKE_DMG=1 ;;
        -h|--help) sed -n '2,6p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PKG_DIR="$APP_ROOT/Shutter"
REPO_ROOT="$(cd "$APP_ROOT/.." && pwd)"
BUILD_DIR="$APP_ROOT/build"
APP="$BUILD_DIR/Shuttrr.app"
# The version comes from the engine sources, so an app built by hand cannot drift from pyproject.toml and
# shutter/__init__.py; SHUTTER_VERSION (set by scripts/release.sh) overrides it.
VERSION="${SHUTTER_VERSION:-$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$REPO_ROOT/shutter/__init__.py")}"
[[ -n "$VERSION" ]] || { echo "error: could not read __version__ from shutter/__init__.py" >&2; exit 1; }
TOML_VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$REPO_ROOT/pyproject.toml" | head -1)"
[[ "$TOML_VERSION" == "$VERSION" ]] \
    || { echo "error: pyproject.toml says $TOML_VERSION, shutter/__init__.py says $VERSION" >&2; exit 1; }
# The bundle id stays com.shutter.app for releases. Test builds may set another one so they keep their own settings
# (and may then point Sparkle at a local feed, see Updater.swift).
BUNDLE_ID="${SHUTTER_BUNDLE_ID:-com.shutter.app}"
# Sparkle updates: the feed lives on the latest GitHub release; updates must be signed with this EdDSA key
# (the private half is in the release Mac's Keychain, see scripts/release.sh).
FEED_URL="${SHUTTER_FEED_URL:-https://github.com/sarthakrawool/shuttrr/releases/latest/download/appcast.xml}"
ED_PUBLIC_KEY="cZ1DWyQsPXMgUcka1hXcDzXrynsRoj9cIzPzDmB2MOk="

echo "==> swift build -c release"
cd "$PKG_DIR"
swift build -c release
BIN_DIR="$(swift build -c release --show-bin-path)"
BIN="$BIN_DIR/Shutter"
if [[ ! -x "$BIN" ]]; then
    echo "error: built binary not found at $BIN" >&2
    exit 1
fi

echo "==> assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$APP/Contents/Frameworks"
cp "$BIN" "$APP/Contents/MacOS/Shutter"
# Sparkle (MIT): the framework with its Autoupdate helper, Updater.app and XPC services. ditto keeps the symlinks.
if [[ ! -d "$BIN_DIR/Sparkle.framework" ]]; then
    echo "error: Sparkle.framework not found in $BIN_DIR" >&2
    exit 1
fi
ditto "$BIN_DIR/Sparkle.framework" "$APP/Contents/Frameworks/Sparkle.framework"
# Drop debug symbols: they hold absolute build paths (the build machine's user name).
strip -S -x "$APP/Contents/MacOS/Shutter"
# Brand fonts (Fraunces, DM Sans, JetBrains Mono; all OFL) and the paper texture.
cp -R "$PKG_DIR/Resources/Brand" "$APP/Contents/Resources/Brand"
# App icon (white aperture mark on black; drawn by scripts/make_icon.swift)
cp "$PKG_DIR/Resources/Icon/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>Shutter</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Shuttrr</string>
    <key>CFBundleDisplayName</key>
    <string>Shuttrr</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>SUFeedURL</key>
    <string>${FEED_URL}</string>
    <key>SUPublicEDKey</key>
    <string>${ED_PUBLIC_KEY}</string>
    <key>SUEnableAutomaticChecks</key>
    <true/>
    <key>SUAutomaticallyUpdate</key>
    <false/>
    <key>SUAllowsAutomaticUpdates</key>
    <false/>
    <key>SUScheduledCheckInterval</key>
    <integer>86400</integer>
    <key>SUEnableSystemProfiling</key>
    <false/>
    <key>SUVerifyUpdateBeforeExtraction</key>
    <true/>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
</dict>
</plist>
PLIST

printf 'APPL????' > "$APP/Contents/PkgInfo"
cp "$REPO_ROOT/LICENSE" "$REPO_ROOT/THIRD_PARTY_NOTICES.md" "$APP/Contents/Resources/"
SPARKLE_LICENSE="$PKG_DIR/.build/artifacts/sparkle/Sparkle/LICENSE"
[[ -f "$SPARKLE_LICENSE" ]] && cp "$SPARKLE_LICENSE" "$APP/Contents/Resources/LICENSE.Sparkle"

echo "==> bundling the engine sources"
ENGINE_DIR="$APP/Contents/Resources/engine"
mkdir -p "$ENGINE_DIR"
cp "$REPO_ROOT/pyproject.toml" "$REPO_ROOT/README.md" "$REPO_ROOT/scripts/bootstrap.sh" "$ENGINE_DIR/"
(cd "$REPO_ROOT" && tar --exclude '__pycache__' --exclude '*.pyc' -cf - shutter) | (cd "$ENGINE_DIR" && tar -xf -)
chmod +x "$ENGINE_DIR/bootstrap.sh"
# The Apple Vision face helper (FastH3 face fix, Qwen preserve_face), pre-compiled so Macs without Apple's command
# line tools get it too; the engine looks for <engine>/bin/shuttrr-facedetect first (qwenimage/face.py).
mkdir -p "$ENGINE_DIR/bin"
swiftc -O "$REPO_ROOT/shutter/families/qwenimage/facedetect.swift" -o "$ENGINE_DIR/bin/shuttrr-facedetect"
strip -S -x "$ENGINE_DIR/bin/shuttrr-facedetect"
codesign --force -s - "$ENGINE_DIR/bin/shuttrr-facedetect"

echo "==> ad-hoc codesign"
codesign --force --deep -s - "$APP"
codesign --verify --verbose=1 "$APP" || true

if (( MAKE_DMG )); then
    # Branded installer window; layout (bounds, icon spots) in app/Resources/dmg/README.md.
    DMG="$BUILD_DIR/Shuttrr.dmg"
    BG="$APP_ROOT/Resources/dmg/background.tiff"
    VOL="/Volumes/Shuttrr"
    [[ -f "$BG" ]] || { echo "error: missing $BG (see app/Resources/dmg/README.md)" >&2; exit 1; }
    [[ -e "$VOL" ]] && { echo "error: $VOL is already mounted; eject it first" >&2; exit 1; }
    echo "==> making $DMG"
    STAGE="$(mktemp -d "${TMPDIR:-/tmp}/shuttrr-dmg.XXXXXX")"
    RW="$STAGE.rw.dmg"
    cp -R "$APP" "$STAGE/Shuttrr.app"
    ln -s /Applications "$STAGE/Applications"
    mkdir "$STAGE/.background"
    cp "$BG" "$STAGE/.background/background.tiff"
    rm -f "$DMG" "$RW"
    hdiutil create -volname Shuttrr -srcfolder "$STAGE" -fs HFS+ -format UDRW -ov "$RW"
    hdiutil attach "$RW" -readwrite -noverify -noautoopen >/dev/null
    [[ -d "$VOL" ]] || { echo "error: image did not mount at $VOL" >&2; exit 1; }
    # Finder writes the window layout into the volume's .DS_Store (needs Automation permission for Finder).
    osascript <<'OSA'
tell application "Finder"
    tell disk "Shuttrr"
        open
        set current view of container window to icon view
        set toolbar visible of container window to false
        set statusbar visible of container window to false
        set the bounds of container window to {200, 120, 860, 572}
        set opts to the icon view options of container window
        set arrangement of opts to not arranged
        set icon size of opts to 128
        set text size of opts to 13
        set background picture of opts to file ".background:background.tiff"
        set position of item "Shuttrr.app" of container window to {170, 200}
        set position of item "Applications" of container window to {490, 200}
        update without registering applications
        delay 2
        close
    end tell
end tell
OSA
    # Finder writes .DS_Store a little after close; wait for the new window size before detaching.
    for _ in $(seq 1 30); do grep -aq '{660, 452}' "$VOL/.DS_Store" 2>/dev/null && break; sleep 0.5; done
    grep -aq '{660, 452}' "$VOL/.DS_Store" 2>/dev/null || echo "warning: Finder did not save the window layout" >&2
    sync
    hdiutil detach "$VOL" >/dev/null || hdiutil detach "$VOL" -force >/dev/null
    hdiutil convert "$RW" -format UDZO -imagekey zlib-level=9 -o "$DMG"
    rm -rf "$STAGE" "$RW"
fi

echo "==> done: $APP"
