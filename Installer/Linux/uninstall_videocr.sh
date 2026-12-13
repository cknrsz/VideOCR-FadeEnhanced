#!/bin/bash
set -eu

DATA_HOME="${XDG_DATA_HOME:-}"
[[ "$DATA_HOME" == /* ]] || DATA_HOME="$HOME/.local/share"
DESKTOP_DIR="$DATA_HOME/applications"
DESKTOP_FILE="$DESKTOP_DIR/VideOCR-FadeEnhanced.desktop"

rm -f -- "$DESKTOP_FILE"
update-desktop-database "$DESKTOP_DIR" 2>/dev/null || true
echo "Removed the VideOCR-FadeEnhanced shortcut. Application files, settings and logs were preserved."
