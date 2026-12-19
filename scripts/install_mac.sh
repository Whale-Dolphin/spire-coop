#!/usr/bin/env bash
# SpireCoop macOS one-line installer & launcher (no system Python required).
#
# Usage in macOS Terminal:
#   curl -fsSL https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_mac.sh | bash
set -euo pipefail

MANIFEST_URL="${SPIRECOOP_MANIFEST_URL:-https://github.com/Whale-Dolphin/spire-coop/releases/latest/download/manifest.json}"
REPO_RAW_BASE="https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main"
APP_DATA="${HOME}/Library/Application Support/SpireCoop"
RUNTIME_DIR="${APP_DATA}/runtime"
VENV_DIR="${APP_DATA}/venv"
APP_DIR="${APP_DATA}/app"
TOOLS_DIR="${APP_DATA}/tools"

NO_SHORTCUT=0
NO_START=0
GAME_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-shortcut) NO_SHORTCUT=1; shift ;;
        --no-start) NO_START=1; shift ;;
        --game-dir) GAME_DIR="${2:-}"; shift 2 ;;
        --manifest-url) MANIFEST_URL="${2:-}"; shift 2 ;;
        *) shift ;;
    esac
done

mkdir -p "${APP_DATA}"

echo "=== SpireCoop macOS Installer (3-Layer Portable Runtime) ==="

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

MANIFEST_FILE="${TMP_DIR}/manifest.json"
if ! curl -fsSL --connect-timeout 15 "${MANIFEST_URL}" -o "${MANIFEST_FILE}"; then
    echo "[SpireCoop] Fetching manifest.json via GitHub Releases API..."
    API_JSON="${TMP_DIR}/release.json"
    curl -fsSL "https://api.github.com/repos/Whale-Dolphin/spire-coop/releases/latest" -o "${API_JSON}"
    M_URL="$(/usr/bin/python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(next((a["browser_download_url"] for a in d.get("assets",[]) if a["name"]=="manifest.json"), ""))' "${API_JSON}")"
    if [[ -z "${M_URL}" ]]; then
        echo "[SpireCoop] ERROR: No manifest.json found in latest release." >&2
        exit 1
    fi
    curl -fsSL "${M_URL}" -o "${MANIFEST_FILE}"
fi

read_manifest() {
    /usr/bin/python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get(sys.argv[2], ""))' "${MANIFEST_FILE}" "$1"
}

verify_sha256() {
    local file="$1"
    local expected="$2"
    if [[ -z "${expected}" ]]; then
        return 0
    fi
    local actual
    actual="$(shasum -a 256 "${file}" | awk '{print tolower($1)}')"
    if [[ "${actual}" != "$(echo "${expected}" | tr '[:upper:]' '[:lower:]')" ]]; then
        echo "[SpireCoop] ERROR: SHA-256 mismatch for ${file} (got ${actual}, expected ${expected})" >&2
        exit 1
    fi
}

VERSION="$(read_manifest version)"
echo "[SpireCoop] Latest release: v${VERSION}"

# 1. Layer 2: Portable Runtime (installed once)
PY=""
for cand in "${RUNTIME_DIR}/bin/python3" "${RUNTIME_DIR}/bin/python" "${VENV_DIR}/bin/python3" "${VENV_DIR}/bin/python"; do
    if [[ -x "${cand}" ]]; then
        PY="${cand}"
        break
    fi
done

ARCH="$(uname -m)"
if [[ -z "${PY}" && "${ARCH}" == "arm64" ]]; then
    RT_URL="$(read_manifest runtime_mac_arm64_url)"
    RT_SHA="$(read_manifest runtime_mac_arm64_sha256)"
    if [[ -n "${RT_URL}" && -n "${RT_SHA}" ]]; then
        echo "[SpireCoop] Downloading portable macOS arm64 runtime (~150 MB, one-time)..."
        RT_TAR="${TMP_DIR}/runtime-mac-arm64.tar.gz"
        curl -fsSL "${RT_URL}" -o "${RT_TAR}"
        verify_sha256 "${RT_TAR}" "${RT_SHA}"
        RT_STAGE="${TMP_DIR}/rt_stage"
        mkdir -p "${RT_STAGE}"
        tar -xzf "${RT_TAR}" -C "${RT_STAGE}"
        rm -rf "${RUNTIME_DIR}"
        if [[ -d "${RT_STAGE}/runtime" ]]; then
            mv "${RT_STAGE}/runtime" "${RUNTIME_DIR}"
        else
            mv "${RT_STAGE}" "${RUNTIME_DIR}"
        fi
        for cand in "${RUNTIME_DIR}/bin/python3" "${RUNTIME_DIR}/bin/python"; do
            if [[ -x "${cand}" ]]; then PY="${cand}"; break; fi
        done
    fi
fi

if [[ -z "${PY}" ]]; then
    UV="$(command -v uv || true)"
    if [[ -z "${UV}" ]]; then
        if [[ ! -x "${TOOLS_DIR}/uv" ]]; then
            echo "[SpireCoop] Installing standalone uv into ${TOOLS_DIR}..."
            mkdir -p "${TOOLS_DIR}"
            UV_INSTALL_DIR="${TOOLS_DIR}" INSTALLER_NO_MODIFY_PATH=1 curl -LsSf https://astral.sh/uv/install.sh | sh
        fi
        UV="${TOOLS_DIR}/uv"
    fi
    echo "[SpireCoop] Creating isolated Python 3.12 runtime in ${VENV_DIR} (one-time)..."
    "${UV}" venv "${VENV_DIR}" --python 3.12
    PY="${VENV_DIR}/bin/python"
    echo "[SpireCoop] Installing PyTorch (CPU fp32, ~22ms/step on Apple Silicon) + NumPy..."
    "${UV}" pip install --python "${PY}" torch "numpy>=1.26"
fi

# 2. Layer 3: Pure-Python App (~150 KB, auto-updates on launch)
APP_URL="$(read_manifest app_url)"
APP_SHA="$(read_manifest app_sha256)"
if [[ -z "${APP_URL}" ]]; then
    APP_URL="https://github.com/Whale-Dolphin/spire-coop/releases/latest/download/SpireCoop-Launcher.zip"
    APP_SHA=""
fi
APP_ZIP="${TMP_DIR}/spirecoop-app.zip"
echo "[SpireCoop] Downloading Launcher app code (~150 KB)..."
curl -fsSL "${APP_URL}" -o "${APP_ZIP}"
verify_sha256 "${APP_ZIP}" "${APP_SHA}"

APP_STAGE="${TMP_DIR}/app_stage"
mkdir -p "${APP_STAGE}"
unzip -q "${APP_ZIP}" -d "${APP_STAGE}"

APP_SRC="${APP_STAGE}"
if [[ ! -f "${APP_SRC}/spirecoop_launcher.py" ]]; then
    for d in "${APP_STAGE}"/*; do
        if [[ -d "${d}" && -f "${d}/spirecoop_launcher.py" ]]; then
            APP_SRC="${d}"
            break
        fi
    done
fi
if [[ ! -f "${APP_SRC}/spirecoop_launcher.py" ]]; then
    echo "[SpireCoop] ERROR: Downloaded app archive missing spirecoop_launcher.py" >&2
    exit 1
fi

rm -rf "${APP_DIR}"
mv "${APP_SRC}" "${APP_DIR}"
cp "${MANIFEST_FILE}" "${APP_DIR}/manifest.json"

# 3. Write double-click Start-SpireCoop.command & optional Desktop shortcut
START_CMD="${APP_DATA}/Start-SpireCoop.command"
if ! curl -fsSL --connect-timeout 10 "${REPO_RAW_BASE}/scripts/Start-SpireCoop.command" -o "${START_CMD}"; then
    cat > "${START_CMD}" <<'EOF'
#!/usr/bin/env bash
APPDATA_ROOT="${HOME}/Library/Application Support/SpireCoop"
PY="${APPDATA_ROOT}/runtime/bin/python3"
[[ -x "${PY}" ]] || PY="${APPDATA_ROOT}/venv/bin/python"
"${PY}" -u "${APPDATA_ROOT}/app/spirecoop_launcher.py" "$@"
EOF
fi
chmod +x "${START_CMD}"

if [[ ${NO_SHORTCUT} -eq 0 && -d "${HOME}/Desktop" ]]; then
    cp "${START_CMD}" "${HOME}/Desktop/Start-SpireCoop.command"
    chmod +x "${HOME}/Desktop/Start-SpireCoop.command"
    echo "[SpireCoop] Created Desktop launcher: ~/Desktop/Start-SpireCoop.command"
fi

echo "[SpireCoop] Install complete! Next time just double-click Start-SpireCoop.command."

if [[ ${NO_START} -eq 0 ]]; then
    EXTRA_ARGS=()
    if [[ -n "${GAME_DIR}" ]]; then
        EXTRA_ARGS+=(--game-dir "${GAME_DIR}")
    fi
    exec "${PY}" -u "${APP_DIR}/spirecoop_launcher.py" --install-mod --updated "${EXTRA_ARGS[@]}"
fi
