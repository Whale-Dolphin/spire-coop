"""Exercise the new installer on Apple Silicon using already public runtime and managed Mod fixtures.

Only the managed game DLLs are fixtures. The installer, Python app, models and runtime
match the release. The test runner does not have the game or its .NET references.
"""
from pathlib import Path
import hashlib
import json
import sys
from zipfile import ZipFile, ZIP_STORED

root = Path(__file__).resolve().parents[2]
source, target = map(Path, sys.argv[1:])
assert sys.platform == "darwin"
config = json.loads((root / "configs/release.json").read_bytes())
config["platform"] = "Mac-arm64"
with ZipFile(source) as old, ZipFile(target, "w", compression=ZIP_STORED) as new:
    for info in old.infolist():
        name = info.filename
        if name.startswith(("app/src/", "app/manifest.json")):
            continue
        if name.endswith((".command", ".sh")) or name == "app/spirecoop_launcher.py":
            data = (root / "scripts" / Path(name).name).read_bytes()
        elif name == "app/host/SpireCoopHost.json":
            data = (root / "mod/SpireCoopHost/SpireCoopHost.json").read_bytes()
        else:
            data = old.read(name)
        digest = hashlib.sha256(data).hexdigest()
        if name == "app/critic.pt":
            assert digest == config["critic_sha256"]
        if name.startswith("models/"):
            assert digest == config["sha256"]
        if name == "app/SpireCoop.zip":
            config["mod_sha256"] = digest
        if name.startswith("app/host/"):
            config["host_" + name.split(".")[-1] + "_sha256"] = digest
        if name.startswith("runtime-"):
            config["runtime_sha256"] = digest
        info.compress_type = ZIP_STORED
        new.writestr(info, data)
    for path in (root / "src").rglob("*"):
        if path.is_file() and path.suffix in (".py", ".txt"):
            new.write(path, "app/" + path.relative_to(root).as_posix())
    for name in ("bundle_setup.py","Diagnose-SpireCoop.command","Uninstall-SpireCoop.command"):
        new.write(root / "scripts" / name, "app/" + name if name.endswith(".py") else name)
    new.writestr("app/manifest.json", json.dumps(config))
    new.writestr("install-mode.txt", "workshop" if "-Workshop-" in target.name else "full")
