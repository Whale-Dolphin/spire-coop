#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "============================================================"
echo "  SpireCoop AI Installer for macOS (No System Python Needed)"
echo "============================================================"
echo ""

if [ -f "${SCRIPT_DIR}/install_mac.sh" ]; then
  SPIRECOOP_BUNDLE_DIR="${SCRIPT_DIR}" bash "${SCRIPT_DIR}/install_mac.sh" "$@"
else
  SPIRECOOP_BUNDLE_DIR="${SCRIPT_DIR}" curl -fsSL https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_mac.sh | bash -s -- "$@"
fi
