#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON:-python3}" - "$root" "$@" <<'PY'
import argparse, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

root = Path(sys.argv[1])
parser = argparse.ArgumentParser()
for option in ("dll", "manifest", "conf-template", "out-dir", "checkpoint", "vocab-json"):
    parser.add_argument("--" + option, type=Path, required=option not in ("checkpoint", "vocab-json"))
parser.add_argument("--version", default="0.1.7")
parser.add_argument("--min-mod-version", default="0.1.0")
args = parser.parse_args(sys.argv[2:])
ver = args.version
release_base = f"https://github.com/Whale-Dolphin/spire-coop/releases/download/v{ver}"
out = args.out_dir.resolve()
if out.is_relative_to(root) or (out.exists() and any(out.iterdir())):
    parser.error("Use a new or empty output directory outside the repository")
out.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


with tempfile.TemporaryDirectory(dir=out) as staging:
    stage = Path(staging) / "workshop"
    subprocess.run(
        [
            "bash",
            root / "scripts/package_workshop.sh",
            "--dll",
            args.dll,
            "--manifest",
            args.manifest,
            "--conf-template",
            args.conf_template,
            "--out-dir",
            stage,
        ],
        check=True,
    )
    mod_zip_name = f"SpireCoop-v{ver}.zip"
    shutil.make_archive(str(out / f"SpireCoop-v{ver}"), "zip", stage / "content")
    mod_zip = out / mod_zip_name

# Build Layer 3 lightweight pure-Python app archive (~150 KB for fast auto-updates)
app_stage = out / "_app_stage"
app_stage.mkdir()
shutil.copy2(root / "scripts/spirecoop_launcher.py", app_stage)
shutil.copy2(root / 'scripts/bundle_setup.py', app_stage)
for name in ("LICENSE", "NOTICE", "README.md", "README.zh-CN.md", "pyproject.toml"):
    if (root / name).is_file():
        shutil.copy2(root / name, app_stage)
for pkg in ("src/spire_coop", "src/spire"):
    for path in (root / pkg).rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix not in (".py", ".txt"):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Unexpected source link")
        dest = app_stage / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

app_zip_name = "spirecoop-app.zip"
shutil.make_archive(str(out / "spirecoop-app"), "zip", app_stage)
app_zip = out / app_zip_name

# Build full SpireCoop-Launcher folder & zip (includes double-click Start scripts + app code)
launcher = out / "SpireCoop-Launcher"
shutil.copytree(app_stage, launcher)
shutil.rmtree(app_stage)
for starter in ("scripts/Start-SpireCoop.bat", "scripts/Start-SpireCoop.command"):
    if (root / starter).is_file():
        shutil.copy2(root / starter, launcher)

manifest = {
    "version": ver,
    "min_mod_version": args.min_mod_version,
    "app_version": ver,
    "app_sha256": sha256_file(app_zip),
    "app_url": f"{release_base}/{app_zip_name}",
    "mod_version": ver,
    "mod_sha256": sha256_file(mod_zip),
    "mod_url": f"{release_base}/{mod_zip_name}",
}
if args.checkpoint:
    from spire_coop.models.export_global_weights import export_checkpoint

    name = "global-b2-bf16.pt"
    digest = export_checkpoint(args.checkpoint, out / name, vocab_json=args.vocab_json)
    manifest.update(
        sha256=digest,
        url=f"{release_base}/{name}",
    )
for folder in (out, launcher):
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
shutil.make_archive(str(out / "SpireCoop-Launcher"), "zip", out, launcher.name)
with (out / "SHA256SUMS").open("x") as sums:
    for path in sorted(out.rglob("*")):
        if path.is_file() and path != out / "SHA256SUMS":
            print(
                sha256_file(path),
                path.relative_to(out).as_posix(),
                sep="  ",
                file=sums,
            )
PY
