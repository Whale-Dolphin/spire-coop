#!/usr/bin/env bash
# Assemble a clean Steam Workshop staging directory for the STS2 co-op mod.
#
# Strict compliance & hygiene guarantees:
#   - Refuses to write inside the spire-coop git repository (default: "$HOME/sts2_workshop_dist").
#   - Packages ONLY: Mod .dll (+ optional extra helper DLL), manifest .json, .conf.template,
#     NOTICE, and LICENSE.
#   - Enforces STS2 ModManager rule: packaged mod directory contains EXACTLY ONE .json file.
#   - Actively blocks model weights (.pt/.pth/.ckpt/.e2ew/.safetensors/.onnx/.pkl),
#     game/third-party DLLs (sts2.dll/GodotSharp.dll/0Harmony.dll/BaseLib.dll/SpireHost*.dll),
#     game-derived data (vocab.json/catalog.json/fair-localization-*.json),
#     debug/runtime files (.pdb/.spob/.jsonl/.log), and personal filesystem paths
#     (/Users/<name>, /home/<name>/, C:\Users\<name>).
#   - NEVER uploads to Steam Workshop; produces a verified staging folder + SHA-256 manifest.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MOD_DLL=""
MANIFEST_JSON=""
CONF_TEMPLATE=""
OUT_DIR="${HOME}/sts2_workshop_dist"
MOD_DIR_NAME=""
LICENSE_FILE="${REPO_ROOT}/LICENSE"
NOTICE_FILE="${REPO_ROOT}/NOTICE"
EXTRA_DLLS=()
MAX_TOTAL_MB=50

usage() {
  cat <<'EOF'
Usage: package_workshop.sh --dll <path/to/Mod.dll> --manifest <path/to/Mod.json> [options]

Required:
  --dll <file>             Built mod assembly (.dll). Note: STS2 ModLoader resolves a single
                           mod assembly cleanly; prefer merging Core into the main mod DLL.
  --manifest <file>        Mod manifest (.json, e.g. SpireCoop.json). Must be valid JSON with
                           id, name, version, and BaseLib dependency.

Options:
  --conf-template <file>   Optional .conf.template file to include alongside the mod DLL.
                           If omitted, checks next to --manifest for <stem>.conf.template.
  --extra-dll <file>       Optional additional helper DLL (repeatable; blocked if game/BaseLib DLL).
  --mod-name <name>        Subfolder name inside content/ (default: stem of --manifest).
  --out-dir <dir>          Output directory strictly OUTSIDE this git repo
                           (default: $HOME/sts2_workshop_dist).
  --license <file>         Path to LICENSE file (default: <repo>/LICENSE).
  --notice <file>          Path to NOTICE file (default: <repo>/NOTICE).
  --max-mb <int>           Maximum allowed staged content size in MiB (default: 50).
  -h, --help               Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dll) MOD_DLL="$2"; shift 2 ;;
    --manifest) MANIFEST_JSON="$2"; shift 2 ;;
    --conf-template) CONF_TEMPLATE="$2"; shift 2 ;;
    --extra-dll) EXTRA_DLLS+=("$2"); shift 2 ;;
    --mod-name) MOD_DIR_NAME="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --license) LICENSE_FILE="$2"; shift 2 ;;
    --notice) NOTICE_FILE="$2"; shift 2 ;;
    --max-mb) MAX_TOTAL_MB="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$MOD_DLL" || -z "$MANIFEST_JSON" ]]; then
  echo "ERROR: Both --dll and --manifest are required." >&2
  usage
  exit 2
fi

for req in "$MOD_DLL" "$MANIFEST_JSON" "$LICENSE_FILE" "$NOTICE_FILE"; do
  if [[ ! -f "$req" ]]; then
    echo "ERROR: Required file not found: $req" >&2
    exit 2
  fi
done

if [[ "${MOD_DLL##*.}" != "dll" ]]; then
  echo "ERROR: --dll must point to a .dll file (got: $MOD_DLL)." >&2
  exit 2
fi
if [[ "${MANIFEST_JSON##*.}" != "json" ]]; then
  echo "ERROR: --manifest must point to a .json file (got: $MANIFEST_JSON)." >&2
  exit 2
fi

MANIFEST_DIR="$(cd "$(dirname "$MANIFEST_JSON")" && pwd)"
MANIFEST_BASE="$(basename "$MANIFEST_JSON")"
MANIFEST_STEM="${MANIFEST_BASE%.json}"

if [[ -z "$MOD_DIR_NAME" ]]; then
  MOD_DIR_NAME="$MANIFEST_STEM"
fi

if [[ -z "$CONF_TEMPLATE" ]]; then
  AUTO_CONF="${MANIFEST_DIR}/${MANIFEST_STEM}.conf.template"
  if [[ -f "$AUTO_CONF" ]]; then
    CONF_TEMPLATE="$AUTO_CONF"
  fi
elif [[ ! -f "$CONF_TEMPLATE" ]]; then
  echo "ERROR: --conf-template not found: $CONF_TEMPLATE" >&2
  exit 2
fi

# Refuse to write anywhere inside the spire-coop git repository.
OUT_PARENT="$(mkdir -p "$(dirname "$OUT_DIR")" && cd "$(dirname "$OUT_DIR")" && pwd)"
OUT_ABS="${OUT_PARENT}/$(basename "$OUT_DIR")"
case "$OUT_ABS" in
  "$REPO_ROOT"|"$REPO_ROOT"/*)
    echo "ERROR: --out-dir ($OUT_ABS) must be OUTSIDE the spire-coop repository ($REPO_ROOT)." >&2
    exit 2
    ;;
esac

# Validate manifest JSON fields using python3.
echo "[1/4] Validating manifest JSON (${MANIFEST_BASE})..."
"${PYTHON:-python3}" - "$MANIFEST_JSON" <<'PY'
import json, sys
from pathlib import Path

p = Path(sys.argv[1])
data = json.loads(p.read_text(encoding="utf-8"))
for key in ("id", "name", "version"):
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise SystemExit(f"ERROR: Manifest {p.name} missing required non-empty string field '{key}'.")
if data.get("has_dll") is False:
    raise SystemExit(f"ERROR: Manifest {p.name} sets has_dll=false, expected true.")
deps = data.get("dependencies") or []
has_baselib = any(isinstance(d, dict) and d.get("id") == "BaseLib" for d in deps)
print(
    f"  Manifest OK: id={data['id']!r}, name={data['name']!r}, "
    f"version={data['version']!r}, affects_gameplay={data.get('affects_gameplay')}, "
    f"has_BaseLib_dep={has_baselib}"
)
if not has_baselib:
    print("  WARNING: Manifest does not declare a BaseLib dependency (Workshop ID 3737335127).", file=sys.stderr)
PY

echo "[2/4] Staging Steam Workshop content into ${OUT_ABS}/content/${MOD_DIR_NAME}..."
mkdir "$OUT_ABS" || { echo "Choose a fresh output directory" >&2; exit 1; }
STAGE_MOD_DIR="${OUT_ABS}/content/${MOD_DIR_NAME}"
mkdir -p "$STAGE_MOD_DIR"

cp "$MOD_DLL" "${STAGE_MOD_DIR}/"
if [[ ${#EXTRA_DLLS[@]} -gt 0 ]]; then
  for extra in "${EXTRA_DLLS[@]}"; do
    if [[ ! -f "$extra" ]]; then
      echo "ERROR: --extra-dll not found: $extra" >&2
      exit 2
    fi
    cp "$extra" "${STAGE_MOD_DIR}/"
  done
fi
cp "$MANIFEST_JSON" "${STAGE_MOD_DIR}/"
if [[ -n "$CONF_TEMPLATE" ]]; then
  cp "$CONF_TEMPLATE" "${STAGE_MOD_DIR}/"
else
  echo "  NOTE: No .conf.template provided or auto-detected; continuing without one."
fi
cp "$NOTICE_FILE" "${STAGE_MOD_DIR}/NOTICE.txt"
cp "$LICENSE_FILE" "${STAGE_MOD_DIR}/LICENSE.txt"

echo "[3/4] Running strict Workshop compliance & hygiene checks..."
"${PYTHON:-python3}" - "$STAGE_MOD_DIR" "$MAX_TOTAL_MB" <<'PY'
import os
import re
import sys
from pathlib import Path

stage_dir = Path(sys.argv[1])
max_total_bytes = int(sys.argv[2]) * 1024 * 1024

FORBIDDEN_EXTS = {
    ".pt", ".pth", ".ckpt", ".e2ew", ".safetensors", ".onnx", ".pkl", ".pickle",
    ".bin", ".zst", ".pck", ".pdb", ".spob", ".jsonl", ".log", ".exe", ".so", ".dylib",
    ".tar", ".gz", ".tgz", ".zip", ".vdf",
}
FORBIDDEN_NAMES = {
    "sts2.dll", "godotsharp.dll", "0harmony.dll", "baselib.dll",
    "vocab.json", "catalog.json",
}
FORBIDDEN_PREFIXES = ("spirehost", "fair-localization-")
TEXT_EXTS = {".json", ".template", ".txt", ".md", ".conf", ".cfg", ".ini"}
PERSONAL_PATH_PATTERNS = (
    ("personal_mac_path", re.compile(r"/Users/[A-Za-z0-9_.-]+")),
    ("personal_linux_home", re.compile(r"/home/[A-Za-z0-9_.-]+/")),
    ("personal_windows_home", re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}[A-Za-z0-9_.-]+", re.I)),
)

files = sorted(p for p in stage_dir.rglob("*") if p.is_file())
violations = []
json_files = []
total_bytes = 0

for p in files:
    rel = p.relative_to(stage_dir).as_posix()
    low = p.name.lower()
    ext = p.suffix.lower()
    sz = p.stat().st_size
    total_bytes += sz

    if ext == ".json":
        json_files.append(rel)
    if ext in FORBIDDEN_EXTS:
        violations.append(f"[FORBIDDEN_EXT] {rel}")
    if low in FORBIDDEN_NAMES or any(low.startswith(pref) for pref in FORBIDDEN_PREFIXES):
        violations.append(f"[FORBIDDEN_FILE] {rel}")
    if ext in TEXT_EXTS or p.name in {"LICENSE", "NOTICE"}:
        content = p.read_text(encoding="utf-8", errors="ignore")
        for pat_name, pat in PERSONAL_PATH_PATTERNS:
            m = pat.search(content)
            if m:
                line_no = content.count("\n", 0, m.start()) + 1
                violations.append(f"[{pat_name}] {rel}:{line_no} matched {m.group(0)!r}")

if len(json_files) != 1:
    violations.append(f"[MANIFEST_COUNT] Expected exactly 1 .json file, found {len(json_files)}: {json_files}")
if total_bytes > max_total_bytes:
    violations.append(f"[SIZE_LIMIT] Total size {total_bytes / (1024*1024):.2f} MiB exceeds {max_total_bytes // (1024*1024)} MiB")

if violations:
    print("FAIL: Workshop package violated compliance rules:", file=sys.stderr)
    for v in violations:
        print(f"  - {v}", file=sys.stderr)
    raise SystemExit(1)

print(f"  Compliance OK: {len(files)} files, total {total_bytes:,} bytes ({total_bytes / 1024:.1f} KiB), 1 manifest JSON ({json_files[0]}).")
PY

echo "[4/4] Package ready (dry-run local staging only; NOT uploaded)."
echo "  Content root : ${OUT_ABS}/content"
echo "  Mod folder   : ${STAGE_MOD_DIR}"
echo "  File manifest & SHA-256:"
(
  cd "${OUT_ABS}/content"
  find . -type f | LC_ALL=C sort | while IFS= read -r rel; do
    clean="${rel#./}"
    bytes="$(wc -c < "$clean" | tr -d ' ')"
    sha="$("${PYTHON:-python3}" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$clean")"
    printf "    %-45s  %10s bytes  %s\n" "$clean" "$bytes" "$sha"
  done
)
echo "Next: inspect ${OUT_ABS}/content, prepare your VDF from configs/workshop_build_item.vdf.template (or Mega Crit sts2-mod-uploader), and upload only after final review."
