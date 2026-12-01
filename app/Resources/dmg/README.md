# DMG installer window

`build_app.sh --dmg` uses `background.tiff` (1x + 2x) as the Finder window background of `Shuttrr.dmg`.

Layout (must match `bg.html` and the osascript in `app/scripts/build_app.sh`):

- Window content 660 x 420 pt. Finder bounds are 660 wide and 452 tall including the 32 pt title bar
  (`{200, 120, 860, 572}`).
- Toolbar and status bar hidden; icon view, not arranged.
- Icons 128 pt, label text 13 pt.
- `Shuttrr.app` centred at (170, 200), `Applications` at (490, 200): the two ends of the arrow.

## Re-render

`bg.html` loads Google Fonts (Fraunces, DM Sans, JetBrains Mono), so render with network access and check the
headline is the Fraunces serif before committing.

```bash
cd app/Resources/dmg
CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
P=$(mktemp -d); "$CH" --headless=new --disable-gpu --no-first-run --user-data-dir="$P" --hide-scrollbars --window-size=660,420 --force-device-scale-factor=1 --virtual-time-budget=8000 --screenshot="$PWD/background.png" "file://$PWD/bg.html"; rm -rf "$P"
P=$(mktemp -d); "$CH" --headless=new --disable-gpu --no-first-run --user-data-dir="$P" --hide-scrollbars --window-size=660,420 --force-device-scale-factor=2 --virtual-time-budget=8000 --screenshot="$PWD/background@2x.png" "file://$PWD/bg.html"; rm -rf "$P"
tiffutil -cathidpicheck background.png background@2x.png -out background.tiff
```
