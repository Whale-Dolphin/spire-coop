#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON:-python3}" - "$root" "$@" <<'PY'
import argparse, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

root = Path(sys.argv[1])
parser = argparse.ArgumentParser()
for option in ("dll", "manifest", "conf-template", "out-dir", "checkpoint"):
    parser.add_argument("--"+option, type=Path, required=option!="checkpoint")
args = parser.parse_args(sys.argv[2:])
out = args.out_dir.resolve()
if out.is_relative_to(root) or (out.exists() and any(out.iterdir())):
    parser.error("Use a new or empty output directory outside the repository")
out.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(dir=out) as staging:
    stage = Path(staging)/"workshop"
    subprocess.run(["bash",root/"scripts/package_workshop.sh","--dll",args.dll,
        "--manifest",args.manifest,"--conf-template",args.conf_template,"--out-dir",stage],check=True)
    shutil.make_archive(str(out/"SpireCoop-v0.1.0"),"zip",stage/"content")
launcher = out/"SpireCoop-Launcher"
launcher.mkdir()
shutil.copy2(root/"scripts/spirecoop_launcher.py",launcher)
for name in ("LICENSE","NOTICE","README.md","pyproject.toml"):
    shutil.copy2(root/name,launcher)
for name in ("LICENSE","NOTICE"):
    shutil.copy2(root/name,out)
for path in (root/"src/spire_coop").rglob("*.py"):
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Unexpected source link")
    dest = launcher/path.relative_to(root)
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,dest)
manifest = {"version":"0.1.0"}
if args.checkpoint:
    from spire_coop.models.export_global_weights import export_checkpoint
    name = "global-b2-bf16.pt"
    digest = export_checkpoint(args.checkpoint,out/name)
    manifest.update(sha256=digest,url="https://github.com/Whale-Dolphin/spire-coop/releases/download/v0.1.0/"+name)
for folder in (out,launcher):
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
shutil.make_archive(str(out/"SpireCoop-Launcher"),"zip",out,launcher.name)
with (out/"SHA256SUMS").open("x") as sums:
    for path in sorted(out.rglob("*")):
        if path.is_file() and path != out/"SHA256SUMS":
            with path.open("rb") as stream:
                print(hashlib.file_digest(stream,"sha256").hexdigest(),path.relative_to(out).as_posix(),sep="  ",file=sums)
PY
