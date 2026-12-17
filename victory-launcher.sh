#!/usr/bin/env bash
set -euo pipefail

# Smart hardware-aware launcher wrapper for the native Vulkan backend.
# Supports interactive TUI (terminal), zenity GUI (desktop / --gui), and CLI (--preset, --quick, --dry-run, --doctor).

INVOKED_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REAL_SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
REPO_DIR="$(cd -- "$(dirname -- "$REAL_SELF")" && pwd)"

LAUNCHER_PY="$REPO_DIR/scripts/victory_launcher.py"
if [[ ! -f "$LAUNCHER_PY" ]]; then
    echo "ERROR: $LAUNCHER_PY not found." >&2
    exit 1
fi

export VICTORY_LAUNCHER_BASE_DIR="${VICTORY_LAUNCHER_BASE_DIR:-$INVOKED_DIR}"
exec python3 "$LAUNCHER_PY" "$@"
