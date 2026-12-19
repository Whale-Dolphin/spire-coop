#!/usr/bin/env bash
# Parameterized Linux SpireHost launcher.
# Override SPIRE_ROOT (or SPIRE_HOST_DLL / SPIREHOST_GAME_DIR / DOTNET_ROOT) via env vars.
set -euo pipefail

SPIRE_ROOT="${SPIRE_ROOT:-${SPIRE_COOP_REMOTE_BASE:-/content/spire_coop}/spirenet}"
export SPIREHOST_GAME_DIR="${SPIREHOST_GAME_DIR:-${SPIRE_ROOT}/host/game}"
export SPIREHOST_LOCALIZATION="${SPIREHOST_LOCALIZATION:-${SPIREHOST_GAME_DIR}/fair-localization-eng.json}"
export LC_ALL=C.UTF-8
export DOTNET_TC_QuickJit=0
export DOTNET_GCConserveMemory=9
export DOTNET_EnableDiagnostics=0
export DOTNET_PROCESSOR_COUNT="${DOTNET_PROCESSOR_COUNT:-1}"
export DOTNET_ROOT="${DOTNET_ROOT:-$HOME/.dotnet}"

HOST_DLL="${SPIRE_HOST_DLL:-${SPIRE_ROOT}/host/release/SpireHost.dll}"
if [ ! -f "$HOST_DLL" ]; then
  HOST_DLL="${SPIRE_ROOT}/host/out/bin/SpireHost/release/SpireHost.dll"
fi

exec unshare -C "${DOTNET_ROOT}/dotnet" "${HOST_DLL}" --serve "$@"
