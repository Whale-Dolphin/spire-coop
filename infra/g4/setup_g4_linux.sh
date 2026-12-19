#!/usr/bin/env bash
# Bootstrap spire-coop + SpireHost Linux runtime on a remote Linux GPU host (e.g. Colab G4).
# Installs .NET 9 runtime if absent, builds spire._native C extension, installs spire & spire-coop
# in editable mode, and runs pre-flight import + CUDA checks.
set -euo pipefail

export WANDB_MODE=disabled
export WANDB_DISABLED=true

BASE="${SPIRE_COOP_REMOTE_BASE:-/content/spire_coop}"
SPIRE_DIR="${SPIRE_ROOT:-${BASE}/spirenet}"
REPO_DIR="${BASE}/spire_coop"
PY="${PYTHON_BIN:-$(which python3)}"

# 1. Ensure .NET 9 runtime is installed
export DOTNET_ROOT="${DOTNET_ROOT:-$HOME/.dotnet}"
if [ ! -x "${DOTNET_ROOT}/dotnet" ]; then
  echo "[setup] Installing .NET 9 runtime to ${DOTNET_ROOT}..."
  curl -fsSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh
  bash /tmp/dotnet-install.sh --channel 9.0 --runtime dotnet --install-dir "${DOTNET_ROOT}"
fi
chmod +x "${REPO_DIR}/infra/g4/run_spirehost_linux.sh"

# 2. Build spire._native C extension if Makefile/build script exists
if [ -d "${SPIRE_DIR}/py/native" ]; then
  echo "[setup] Building spire._native..."
  (cd "${SPIRE_DIR}/py" && "$PY" -m pip install -e . --no-build-isolation --no-deps || true)
  if [ -f "${SPIRE_DIR}/py/native/build.py" ]; then
    (cd "${SPIRE_DIR}/py" && "$PY" native/build.py)
  fi
fi

# 3. Install spire-coop in editable mode (zero extra network downloads when torch/numpy already present)
"$PY" -m pip install -e "${REPO_DIR}" --no-build-isolation --no-deps

# 4. Pre-flight verification
export SPIRE_ROOT="${SPIRE_DIR}"
export SPIRE_HOST_CMD="${REPO_DIR}/infra/g4/run_spirehost_linux.sh"
"$PY" -c '
import importlib, torch
from pathlib import Path
assert torch.cuda.is_available(), "CUDA not available!"
for mod in (
    "spire_coop.models.solo_student",
    "spire_coop.models.mp_student",
    "spire_coop.multiplayer.env.mp_env",
    "spire_coop.multiplayer.distill.trainer",
    "spire_coop.multiplayer.rl.trainer",
    "spire_coop.solo.rl.trainer",
    "spire_coop.evaluation.mp_batched",
    "spire_coop.inference.policy",
):
    importlib.import_module(mod)
print("[setup] ALL_OK | torch:", torch.__version__, "| gpu:", torch.cuda.get_device_name(0))
'
