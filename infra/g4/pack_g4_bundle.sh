#!/usr/bin/env bash
# Pack a self-contained code + SpireHost Linux bundle for remote GPU training (e.g. Colab G4).
# NEVER includes model weights (*.pt, *.e2ew, *.safetensors) or dataset shards.
#
# Required env vars:
#   SPIRE_ROOT   Path to your local clone of YuuLuo/spirenet with built host/out/bin/SpireHost/release,
#                host/game, host/vocab, py, and eval/panels.
# Optional env vars:
#   REPO_ROOT    Path to spire-coop checkout (defaults to repo root of this script).
#   OUT_TAR      Output tarball path (defaults to /tmp/spire_coop_g4_bundle.tar.gz).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
SPIRE_ROOT="${SPIRE_ROOT:?Set SPIRE_ROOT to your local YuuLuo/spirenet directory}"
OUT_TAR="${OUT_TAR:-/tmp/spire_coop_g4_bundle.tar.gz}"

STAGE="/tmp/spire_coop_g4_stage_$$"
rm -rf "$STAGE"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/spire_coop" "$STAGE/spirenet/host" "$STAGE/spirenet/eval"

# 1. Copy spire-coop Python package, configs, scripts, and Linux infra
cp "$REPO_ROOT/pyproject.toml" "$STAGE/spire_coop/"
cp -R "$REPO_ROOT/src" "$STAGE/spire_coop/src"
cp -R "$REPO_ROOT/configs" "$STAGE/spire_coop/configs"
cp -R "$REPO_ROOT/scripts" "$STAGE/spire_coop/scripts"
cp -R "$REPO_ROOT/infra" "$STAGE/spire_coop/infra"

# 2. Copy locally built SpireHost release, game dir, vocab/catalog, spire/py, and eval panels
if [ -d "$SPIRE_ROOT/host/out/bin/SpireHost/release" ]; then
  cp -R "$SPIRE_ROOT/host/out/bin/SpireHost/release" "$STAGE/spirenet/host/release"
elif [ -d "$SPIRE_ROOT/host/release" ]; then
  cp -R "$SPIRE_ROOT/host/release" "$STAGE/spirenet/host/release"
else
  echo "ERROR: SpireHost release directory not found under $SPIRE_ROOT/host" >&2
  exit 1
fi
cp -R "$SPIRE_ROOT/host/game" "$STAGE/spirenet/host/game"
cp -R "$SPIRE_ROOT/host/vocab" "$STAGE/spirenet/host/vocab"
cp -R "$SPIRE_ROOT/py" "$STAGE/spirenet/py"
cp -R "$SPIRE_ROOT/eval/panels" "$STAGE/spirenet/eval/panels"

# 3. Strip caches, macOS binaries, and any stray weights/datasets
find "$STAGE" -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" \( -name "*.pyc" -o -name "*darwin*.so" -o -name ".DS_Store" -o -name "*.pt" -o -name "*.e2ew" -o -name "*.pt.zst" -o -name "*.safetensors" \) -delete 2>/dev/null || true

tar -czf "$OUT_TAR" -C "$STAGE" .
ls -lh "$OUT_TAR"
