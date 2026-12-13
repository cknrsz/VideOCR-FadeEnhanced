#!/bin/bash
set -eu

DATA_HOME="${XDG_DATA_HOME:-}"
[[ "$DATA_HOME" == /* ]] || DATA_HOME="$HOME/.local/share"
DESKTOP_DIR="$DATA_HOME/applications"
DESKTOP_FILE="$DESKTOP_DIR/VideOCR-FadeEnhanced.desktop"

APPDIR="$(cd "$(dirname "$0")" && pwd)"
EXEC="$APPDIR/VideOCR.bin"
ICON="$APPDIR/VideOCR.png"
PORTABLE_FLAG="$APPDIR/portable_mode.txt"
[[ -x "$EXEC" && -f "$ICON" ]] || exit 1
[[ ! -L "$DESKTOP_FILE" ]] || exit 1
# Make sure the applications directory exists
mkdir -p "$DESKTOP_DIR"

# Create the .desktop file
cat > "$DESKTOP_FILE" <<EOL
[Desktop Entry]
Name=VideOCR-FadeEnhanced
Comment=Extract hardcoded subtitles from video
Exec="$EXEC"
Icon=$ICON
Terminal=false
Type=Application
Categories=Video;Utility;
StartupNotify=true
EOL

chmod +x "$DESKTOP_FILE"
update-desktop-database "$DESKTOP_DIR" 2>/dev/null || true
if [[ -f "$PORTABLE_FLAG" ]]; then
    rm -- "$PORTABLE_FLAG"
fi
echo "Installed VideOCR-FadeEnhanced shortcut at $DESKTOP_FILE"
