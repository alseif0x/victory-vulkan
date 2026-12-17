#!/usr/bin/env bash
set -euo pipefail

# Smart hardware-aware launcher wrapper for the native Vulkan backend.
# Supports interactive TUI (terminal), zenity GUI (desktop / --gui),
# CLI (--preset, --quick, --dry-run, --doctor), and dependency checks/install (--check-deps, --install-deps).

INVOKED_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REAL_SELF="$(readlink -f -- "${BASH_SOURCE[0]}")"
REPO_DIR="$(cd -- "$(dirname -- "$REAL_SELF")" && pwd)"

LAUNCHER_PY="$REPO_DIR/scripts/victory_launcher.py"
if [[ ! -f "$LAUNCHER_PY" ]]; then
    echo "ERROR: $LAUNCHER_PY not found." >&2
    exit 1
fi

# Bootstrap python3 if missing on a fresh system.
if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 no esta instalado (requerido por victory-launcher)." >&2
    install_cmd=""
    if command -v apt-get >/dev/null 2>&1; then
        install_cmd="sudo apt-get update && sudo apt-get install -y python3"
    elif command -v pacman >/dev/null 2>&1; then
        install_cmd="sudo pacman -S --needed python"
    elif command -v dnf >/dev/null 2>&1; then
        install_cmd="sudo dnf install -y python3"
    elif command -v zypper >/dev/null 2>&1; then
        install_cmd="sudo zypper install -y python3"
    fi
    if [[ -n "$install_cmd" ]]; then
        echo "Comando sugerido: $install_cmd" >&2
        if [[ -t 0 ]]; then
            read -r -p "¿Instalar python3 ahora? [s/N]: " ans
            if [[ "$ans" =~ ^[sSyY]$ ]]; then
                bash -c "$install_cmd"
            else
                exit 1
            fi
        else
            exit 1
        fi
    else
        exit 1
    fi
fi

export VICTORY_LAUNCHER_BASE_DIR="${VICTORY_LAUNCHER_BASE_DIR:-$INVOKED_DIR}"
exec python3 "$LAUNCHER_PY" "$@"
