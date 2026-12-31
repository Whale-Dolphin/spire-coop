#!/usr/bin/env bash
set -euo pipefail
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APPDATA_ROOT="${HOME}/Library/Application Support/SpireCoop"

PY=""
for cand in \
    "${SCRIPT_DIR}/runtime/bin/python3" \
    "${SCRIPT_DIR}/runtime/bin/python" \
    "${APPDATA_ROOT}/runtime/bin/python3" \
    "${APPDATA_ROOT}/runtime/bin/python" \
    "${APPDATA_ROOT}/venv/bin/python3" \
    "${APPDATA_ROOT}/venv/bin/python"; do
    if [[ -x "${cand}" ]]; then
        PY="${cand}"
        break
    fi
done

if [[ -z "${PY}" ]]; then
    echo "[SpireCoop] Portable runtime not found. Running macOS one-line installer..."
    curl -fsSL "https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_mac.sh" | bash
    exit $?
fi

LAUNCHER=""
for cand in \
    "${APPDATA_ROOT}/app/spirecoop_launcher.py" \
    "${SCRIPT_DIR}/app/spirecoop_launcher.py" \
    "${SCRIPT_DIR}/spirecoop_launcher.py"; do
    if [[ -f "${cand}" ]]; then
        LAUNCHER="${cand}"
        break
    fi
done

if [[ -z "${LAUNCHER}" ]]; then
    echo "[SpireCoop] ERROR: spirecoop_launcher.py not found."
    read -r -p "Press Enter to close..."
    exit 1
fi

echo "[SpireCoop] Starting local multiplayer AI server (127.0.0.1:19042)..."
set +e
cd "$APPDATA_ROOT"
"${PY}" -u "${LAUNCHER}" --background "$@"
RC=$?
set -e
if [[ ${RC} -ne 0 ]]; then
    echo
    echo "[SpireCoop] Launcher exited with code ${RC}."
    read -r -p "Press Enter to close..."
fi
exit ${RC}
