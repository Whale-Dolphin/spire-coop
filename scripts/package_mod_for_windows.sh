#!/usr/bin/env bash
# Package Sts2AiMp.Mod + Python inference service + vocab/catalog on Mac for copying to Windows.
#
# Security & policy guarantees:
#   - Outputs strictly OUTSIDE the git repository (default: "$HOME/sts2_mod_dist").
#   - NEVER copies model weights (.pt / .e2ew) or game binaries (sts2.dll / GodotSharp.dll / 0Harmony.dll).
#   - Enforces STS2 ModManager rule: Sts2AiMp/ contains ONLY ONE .json file (Sts2AiMp.json).
#     Config ships as Sts2AiMp.conf.template; vocab/ ships outside Sts2AiMp/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SPIREHOST_DIR=""
OUT_DIR="$HOME/sts2_mod_dist"
DOTNET_BIN="${DOTNET_BIN:-$HOME/.dotnet/dotnet}"
STS2_DATA_DIR=""
PUBLICIZED_STS2_DLL=""
VOCAB_DIR=""

usage() {
  cat <<'EOF'
Usage: package_mod_for_windows.sh --spirehost-dir <path/to/spirenet/host> [options]

Options:
  --spirehost-dir <dir>       Path to local spirenet/host checkout (required)
  --out-dir <dir>             Output directory outside git repo (default: $HOME/sts2_mod_dist)
  --dotnet <path>             Path to dotnet CLI (default: $HOME/.dotnet/dotnet or dotnet in PATH)
  --sts2-data-dir <dir>       Override STS2 data dir (default: <spirehost-dir>/game)
  --publicized-dll <file>     Override publicized sts2.dll (default: <spirehost-dir>/publicized/sts2.dll)
  --vocab-dir <dir>           Override vocab dir (default: <spirehost-dir>/vocab)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --spirehost-dir) SPIREHOST_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --dotnet) DOTNET_BIN="$2"; shift 2 ;;
    --sts2-data-dir) STS2_DATA_DIR="$2"; shift 2 ;;
    --publicized-dll) PUBLICIZED_STS2_DLL="$2"; shift 2 ;;
    --vocab-dir) VOCAB_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$SPIREHOST_DIR" ]]; then
  echo "ERROR: --spirehost-dir is required." >&2
  usage
  exit 2
fi

if [[ ! -x "$DOTNET_BIN" ]]; then
  DOTNET_BIN="$(command -v dotnet || true)"
fi
if [[ -z "$DOTNET_BIN" || ! -x "$DOTNET_BIN" ]]; then
  echo "ERROR: dotnet CLI not found. Set --dotnet or DOTNET_BIN." >&2
  exit 2
fi

SPIREHOST_DIR="$(cd "$SPIREHOST_DIR" && pwd)"
SPIRENET_PY_DIR="$(cd "$SPIREHOST_DIR/../py" && pwd)"
STS2_DATA_DIR="${STS2_DATA_DIR:-$SPIREHOST_DIR/game}"
PUBLICIZED_STS2_DLL="${PUBLICIZED_STS2_DLL:-$SPIREHOST_DIR/publicized/sts2.dll}"
VOCAB_DIR="${VOCAB_DIR:-$SPIREHOST_DIR/vocab}"

# Refuse to write inside the spire-coop git repository
OUT_PARENT="$(mkdir -p "$(dirname "$OUT_DIR")" && cd "$(dirname "$OUT_DIR")" && pwd)"
OUT_ABS="$OUT_PARENT/$(basename "$OUT_DIR")"
case "$OUT_ABS" in
  "$REPO_ROOT"|"$REPO_ROOT"/*)
    echo "ERROR: --out-dir ($OUT_ABS) must be OUTSIDE the spire-coop repository ($REPO_ROOT)." >&2
    exit 2
    ;;
esac

if [[ ! -f "$VOCAB_DIR/vocab.json" || ! -f "$VOCAB_DIR/catalog.json" ]]; then
  echo "ERROR: vocab.json and catalog.json must exist in $VOCAB_DIR" >&2
  exit 2
fi
if [[ ! -d "$SPIRENET_PY_DIR/spire" ]]; then
  echo "ERROR: spirenet/py/spire not found at $SPIRENET_PY_DIR" >&2
  exit 2
fi

echo "[1/4] Building Sts2AiMp.Mod (Release)..."
OMP_NUM_THREADS=1 DOTNET_PROCESSOR_COUNT=1 "$DOTNET_BIN" build \
  "$REPO_ROOT/mod/Sts2AiMp.Mod/Sts2AiMp.Mod.csproj" \
  -c Release \
  -p:SPIREHOST_DIR="$SPIREHOST_DIR" \
  -p:STS2_DATA_DIR="$STS2_DATA_DIR" \
  -p:PUBLICIZED_STS2_DLL="$PUBLICIZED_STS2_DLL" \
  --no-incremental

MOD_BIN="$REPO_ROOT/mod/Sts2AiMp.Mod/bin/Release/net9.0"

echo "[2/4] Assembling Windows bundle at $OUT_ABS..."
rm -rf "$OUT_ABS"
mkdir -p "$OUT_ABS/Sts2AiMp" "$OUT_ABS/vocab" "$OUT_ABS/spire-coop-py" "$OUT_ABS/spirenet-py"

# Mod DLLs + manifest + .conf template (ONLY Sts2AiMp.json may have .json extension here!)
cp "$MOD_BIN/Sts2AiMp.dll" "$OUT_ABS/Sts2AiMp/"
cp "$MOD_BIN/Sts2AiMp.Core.dll" "$OUT_ABS/Sts2AiMp/"
cp "$REPO_ROOT/mod/Sts2AiMp.Mod/Sts2AiMp.json" "$OUT_ABS/Sts2AiMp/"
cp "$REPO_ROOT/NOTICE" "$OUT_ABS/Sts2AiMp/NOTICE.txt"
cat > "$OUT_ABS/Sts2AiMp/Sts2AiMp.conf.template" <<'EOF'
{
  "server_port": 19042,
  "vocab_dir": "C:\\sts2_ai\\vocab",
  "comm_mode": true,
  "enable_wait": false,
  "reset_flags": 15131,
  "ai_partners_menu": true,
  "partner_characters": "",
  "frame_dump_dir": "",
  "l3_self_check": false,
  "inference_timeout_ms": 10000
}
EOF

# Vocab & catalog (placed outside Sts2AiMp/ so STS2 ModManager never scans them as manifests)
cp "$VOCAB_DIR/vocab.json" "$OUT_ABS/vocab/"
cp "$VOCAB_DIR/catalog.json" "$OUT_ABS/vocab/"

# Python inference server package (spire-coop)
# README.md is required by pyproject.toml (`readme = "README.md"`) during `pip install -e`.
cp "$REPO_ROOT/pyproject.toml" "$REPO_ROOT/README.md" "$REPO_ROOT/LICENSE" "$REPO_ROOT/NOTICE" "$OUT_ABS/spire-coop-py/"
rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='*.egg-info' \
  "$REPO_ROOT/src" "$OUT_ABS/spire-coop-py/"

# SpireNet Python package (spire.*)
cp "$SPIRENET_PY_DIR/pyproject.toml" "$OUT_ABS/spirenet-py/"
rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='*.egg-info' --exclude='tests' \
  "$SPIRENET_PY_DIR/spire" "$OUT_ABS/spirenet-py/"

echo "[3/4] Verifying packaging invariants..."
JSON_COUNT="$(find "$OUT_ABS/Sts2AiMp" -name '*.json' | wc -l | tr -d ' ')"
if [[ "$JSON_COUNT" != "1" ]]; then
  echo "ERROR: Expected exactly 1 .json inside $OUT_ABS/Sts2AiMp, found $JSON_COUNT." >&2
  exit 1
fi
BAD_FILES="$(find "$OUT_ABS" \( -name '*.pt' -o -name '*.pth' -o -name '*.e2ew' -o -name 'sts2.dll' -o -name 'GodotSharp.dll' -o -name '0Harmony.dll' \))"
if [[ -n "$BAD_FILES" ]]; then
  echo "ERROR: Forbidden weights or game DLLs found in bundle:" >&2
  echo "$BAD_FILES" >&2
  exit 1
fi

echo "[4/4] Bundle ready at $OUT_ABS (SHA-256 manifest):"
(
  cd "$OUT_ABS"
  find . -type f | LC_ALL=C sort | while IFS= read -r rel; do
    shasum -a 256 "${rel#./}"
  done
)
echo "Done. Copy $OUT_ABS to Windows C:\\sts2_ai\\ and copy your .pt checkpoint privately to C:\\sts2_ai\\ckpts\\."
