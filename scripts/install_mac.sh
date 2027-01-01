#!/usr/bin/env bash
# SpireCoop macOS one-line installer & launcher (no system Python required).
#
# Usage in macOS Terminal:
#   curl -fsSL https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_mac.sh | bash
set -euo pipefail
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1

MANIFEST_URL="${SPIRECOOP_MANIFEST_URL:-https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/configs/release.json}"
REPO_RAW_BASE="https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main"
APP_DATA="${HOME}/Library/Application Support/SpireCoop"
RUNTIME_DIR="${APP_DATA}/runtime"
VENV_DIR="${APP_DATA}/venv"
APP_DIR="${APP_DATA}/app"
MODELS_DIR="${APP_DATA}/models"
TOOLS_DIR="${APP_DATA}/tools"
BUNDLE_DIR="${SPIRECOOP_BUNDLE_DIR:-}"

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

mkdir -p "${APP_DATA}" "${MODELS_DIR}"

echo "=== SpireCoop macOS Installer (Portable Runtime + Auto-Wake) ==="

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

MANIFEST_FILE="${TMP_DIR}/manifest.json"
if [[ -n "$BUNDLE_DIR" ]]; then
    cp "$BUNDLE_DIR/app/manifest.json" "$MANIFEST_FILE"
else
    curl -fsSL --connect-timeout 15 "$MANIFEST_URL" -o "$MANIFEST_FILE"
fi

read_manifest() {
    /usr/bin/plutil -extract "$1" raw -o - "$MANIFEST_FILE" 2>/dev/null || true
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

if [[ -n "$BUNDLE_DIR" ]]; then
    [[ "$(uname -m)" == arm64 && "$(read_manifest platform)" == Mac-arm64 ]] || { echo "Use the Apple Silicon package on an arm64 Mac."; exit 1; }
    if pgrep -x SlayTheSpire2 >/dev/null; then echo "Exit the game before installing."; exit 1; fi
    echo "[1/5] Checking Apple Silicon runtime..."
    archive="$BUNDLE_DIR/runtime-mac-arm64.tar.gz"
    expected="$(read_manifest runtime_sha256)"
    [[ "$expected" =~ ^[0-9a-f]{64}$ ]] || { echo "Missing runtime checksum"; exit 1; }
    verify_sha256 "$archive" "$expected"
    echo "[2/5] Unpacking and testing the built-in runtime..."
    stage="$(mktemp -d "$APP_DATA/setup.XXXXXXXX")"
    trap 'rm -rf "$TMP_DIR"; if [[ ! -e "$stage/previous" ]]; then rm -rf "$stage"; fi' EXIT
    tar -xzf "$archive" -C "$stage"
    "$stage/runtime/bin/python3" -I -B -c 'import torch,numpy'
    [[ ! -L "$RUNTIME_DIR" ]] || { echo "Unexpected linked runtime folder"; exit 1; }
    if [[ -d "$RUNTIME_DIR" ]]; then mv "$RUNTIME_DIR" "$stage/previous"; fi
    PY="$RUNTIME_DIR/bin/python3"
    setup_args=(-B "$BUNDLE_DIR/app/bundle_setup.py")
    if [[ -n "$GAME_DIR" ]]; then setup_args+=(--game-dir "$GAME_DIR"); fi
    if ! mv "$stage/runtime" "$RUNTIME_DIR" || ! "$PY" "${setup_args[@]}"; then
        if [[ -d "$RUNTIME_DIR" ]]; then mv "$RUNTIME_DIR" "$stage/failed"; fi
        if [[ -d "$stage/previous" ]]; then mv "$stage/previous" "$RUNTIME_DIR"; fi
        exit 1
    fi
    rm -rf "$stage/previous"
    cp "$BUNDLE_DIR/Uninstall-SpireCoop.command" "$BUNDLE_DIR/Diagnose-SpireCoop.command" "$APP_DATA/"
    chmod +x "$APP_DATA/Uninstall-SpireCoop.command"
    chmod +x "$APP_DATA/Diagnose-SpireCoop.command"
else
# 1. Layer 2: Portable Runtime (from GitHub Full Bundle if present, else download once)
PY=""
for cand in "${RUNTIME_DIR}/bin/python3" "${RUNTIME_DIR}/bin/python" "${VENV_DIR}/bin/python3" "${VENV_DIR}/bin/python"; do
    if [[ -x "${cand}" ]]; then
        PY="${cand}"
        break
    fi
done

if [[ -z "${PY}" && -n "${BUNDLE_DIR}" && -x "${BUNDLE_DIR}/runtime/bin/python3" ]]; then
    echo "[SpireCoop] Installing bundled runtime from Full Bundle -> ${RUNTIME_DIR}..."
    rm -rf "${RUNTIME_DIR}"
    cp -a "${BUNDLE_DIR}/runtime" "${RUNTIME_DIR}"
    PY="${RUNTIME_DIR}/bin/python3"
fi

ARCH="$(uname -m)"
if [[ -z "$PY" && "$ARCH" == arm64 && -n "$BUNDLE_DIR" && -f "$BUNDLE_DIR/runtime-mac-arm64.tar.gz" ]]; then
    tar -xzf "$BUNDLE_DIR/runtime-mac-arm64.tar.gz" -C "$APP_DATA"
    PY="$RUNTIME_DIR/bin/python3"
fi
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
            curl -fsSL "$(read_manifest uv_mac_url)" -o "$TMP_DIR/uv.tar.gz"
            verify_sha256 "$TMP_DIR/uv.tar.gz" "$(read_manifest uv_mac_sha256)"
            tar -xzf "$TMP_DIR/uv.tar.gz" -C "$TOOLS_DIR" --strip-components 1
        fi
        UV="${TOOLS_DIR}/uv"
    fi
    echo "[SpireCoop] Creating isolated Python 3.12 runtime in ${VENV_DIR} (one-time)..."
    "${UV}" venv "${VENV_DIR}" --python 3.12
    PY="${VENV_DIR}/bin/python"
    echo "[SpireCoop] Installing PyTorch (CPU fp32, ~22ms/step on Apple Silicon) + NumPy..."
    "${UV}" pip install --python "${PY}" torch "numpy>=1.26"
fi

# Copy bundled model weights if running from GitHub Full Bundle
if [[ -n "${BUNDLE_DIR}" && -d "${BUNDLE_DIR}/models" ]]; then
    for pt in "${BUNDLE_DIR}/models"/*.pt; do
        if [[ -f "${pt}" && ! -f "${MODELS_DIR}/$(basename "${pt}")" ]]; then
            cp "${pt}" "${MODELS_DIR}/"
        fi
    done
fi

# 2. Layer 3: App and critic ( from Full Bundle or auto-downloaded)
if [[ -n "${BUNDLE_DIR}" && -f "${BUNDLE_DIR}/app/spirecoop_launcher.py" ]]; then
    echo "[SpireCoop] Installing bundled app code -> ${APP_DIR}..."
    rm -rf "${APP_DIR}"
    cp -a "${BUNDLE_DIR}/app" "${APP_DIR}"
    cp "${MANIFEST_FILE}" "${APP_DIR}/manifest.json"
else
    APP_URL="$(read_manifest mac_app_url)"
    APP_SHA="$(read_manifest mac_app_sha256)"
    if [[ -z "$APP_URL" || ! "$APP_SHA" =~ ^[0-9a-f]{64}$ ]]; then
        echo "[SpireCoop] Missing verified Mac installer. Download SpireCoop-Workshop-Mac-arm64.zip from Releases." >&2
        exit 1
    fi
    APP_ZIP="${TMP_DIR}/spirecoop-app.zip"
    echo "[SpireCoop] Downloading Launcher app bundle..."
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
fi

MODEL_SHA="$(read_manifest sha256)"
[[ "$MODEL_SHA" =~ ^[a-f0-9]{64}$ ]] || { echo "Missing model SHA-256" >&2; exit 1; }
MODEL_FILE="$MODELS_DIR/$MODEL_SHA.pt"
if [[ ! -f "$MODEL_FILE" ]]; then
    curl -fsSL "$(read_manifest url)" -o "$TMP_DIR/model.pt"
    verify_sha256 "$TMP_DIR/model.pt" "$MODEL_SHA"
    mv "$TMP_DIR/model.pt" "$MODEL_FILE"
fi
verify_sha256 "$MODEL_FILE" "$MODEL_SHA"
"$PY" -c "import torch,numpy"

fi

# 3. Write double-click Start-SpireCoop.command & register spirecoop:// URI handler app bundle
START_CMD="${APP_DATA}/Start-SpireCoop.command"
if [[ -n "$BUNDLE_DIR" ]]; then
    cp "${BUNDLE_DIR}/Start-SpireCoop.command" "${START_CMD}"
elif ! curl -fsSL --connect-timeout 10 "${REPO_RAW_BASE}/scripts/Start-SpireCoop.command" -o "${START_CMD}"; then
    cat > "${START_CMD}" <<'EOF'
#!/usr/bin/env bash
APPDATA_ROOT="${HOME}/Library/Application Support/SpireCoop"
PY="${APPDATA_ROOT}/runtime/bin/python3"
[[ -x "${PY}" ]] || PY="${APPDATA_ROOT}/venv/bin/python"
"${PY}" -u "${APPDATA_ROOT}/app/spirecoop_launcher.py" "$@"
EOF
fi
chmod +x "${START_CMD}"

PROTOCOL_OK="false"
HELPER_APP="${APP_DATA}/SpireCoopHelper.app"
mkdir -p "${HELPER_APP}/Contents/MacOS"
cat > "${HELPER_APP}/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key><string>io.github.whaledolphin.spirecoop.helper</string>
  <key>CFBundleName</key><string>SpireCoopHelper</string>
  <key>CFBundleExecutable</key><string>wake</string>
  <key>LSBackgroundOnly</key><true/>
  <key>CFBundleURLTypes</key>
  <array>
    <dict>
      <key>CFBundleURLName</key><string>SpireCoop Auto-Wake</string>
      <key>CFBundleURLSchemes</key>
      <array><string>spirecoop</string></array>
    </dict>
  </array>
</dict>
</plist>
PLIST
cat > "${HELPER_APP}/Contents/MacOS/wake" <<EOF
#!/usr/bin/env bash
cd "${APP_DATA}"
nohup "${START_CMD}" --auto-wake >>"${APP_DATA}/wake.log" 2>&1 &
EOF
chmod +x "${HELPER_APP}/Contents/MacOS/wake"
LSREG="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [[ -x "${LSREG}" ]]; then
    "${LSREG}" -f "${HELPER_APP}" >/dev/null 2>&1 && PROTOCOL_OK="true" || true
fi

if [[ "$PROTOCOL_OK" != "true" ]]; then
    echo "Warning: in-game launch registration unavailable. Use Start-SpireCoop.command."
fi
"$PY" - "${APP_DATA}/installed.json" "${VERSION}" "${PY}" "${APP_DIR}/spirecoop_launcher.py" "${PROTOCOL_OK}" <<'PY'
import json, sys, time
out, ver, py_exe, launcher, proto = sys.argv[1:6]
data = {
    "schema": 1,
    "version": ver or "0.1.7",
    "port": 19042,
    "device_hint": "auto",
    "protocol_registered": proto == "true",
    "python": py_exe,
    "launcher": launcher,
    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PY

if [[ ${NO_SHORTCUT} -eq 0 && -d "${HOME}/Desktop" ]]; then
    cp "${START_CMD}" "${HOME}/Desktop/Start-SpireCoop.command"
    chmod +x "${HOME}/Desktop/Start-SpireCoop.command"
    echo "[SpireCoop] Created Desktop launcher: ~/Desktop/Start-SpireCoop.command"
fi

echo "[SpireCoop] Workshop hosts: enable SpireCoop Host on next game start."

if [[ ${NO_START} -eq 0 ]]; then
    if [[ -n "$BUNDLE_DIR" ]]; then
        args=(--updated --offline --background)
        if [[ -n "$GAME_DIR" ]]; then args+=(--game-dir "$GAME_DIR"); fi
        "$PY" -u "$APP_DIR/spirecoop_launcher.py" "${args[@]}"
        exit 0
    fi
    EXTRA_ARGS=(--idle-exit-s 300 --install-host)
    if [[ -z "$BUNDLE_DIR" || -d "$BUNDLE_DIR/models" ]]; then EXTRA_ARGS+=(--install-mod); fi
    if [[ -n "${GAME_DIR}" ]]; then
        EXTRA_ARGS+=(--game-dir "${GAME_DIR}")
    fi
    exec "${PY}" -u "${APP_DIR}/spirecoop_launcher.py" --updated "${EXTRA_ARGS[@]}"
fi
