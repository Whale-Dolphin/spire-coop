#!/usr/bin/env bash
set -eu
root="$HOME/Library/Application Support/SpireCoop"
if [[ ! -f "$root/installed.json" ]]; then echo "No installed SpireCoop AI found."; exit 0; fi
echo "Remove SpireCoop AI, bundled models, runtime and matching Host add-on from $root?"
echo "Keeps your Mod, Steam subscriptions, saves, settings, vocabulary and community data."
read -r -p "Type Y to remove, or press Enter to cancel: " answer
[[ "$answer" == Y || "$answer" == y ]] || exit 0
if pgrep -x SlayTheSpire2 >/dev/null; then echo "Exit the game before uninstalling."; exit 1; fi
[[ ! -L "$root" && ! -L "$root/runtime" && ! -L "$root/app" && ! -L "$root/models" ]]
cd "$HOME"
exec "$root/runtime/bin/python3" -I -B - "$root" <<'PY'
import fcntl, hashlib, json, plistlib, shutil, subprocess, sys
from pathlib import Path
root = Path(sys.argv[1])
info = json.loads((root/"app/manifest.json").read_bytes())
marker = json.loads((root/"installed.json").read_bytes())
if (root != Path.home()/"Library/Application Support/SpireCoop"
        or marker["launcher"] != str(root/"app/spirecoop_launcher.py") or info["platform"] != "Mac-arm64"
        or len(info["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in info["sha256"])):
    sys.exit("Unrecognized AI installation")
locks = []
for path in root.glob("startup-*.lock"):
    locks.append(path.open("rb"))
    try:
        fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("The AI is still running. Wait for it to exit and retry.")
receipt = root/"host-install.json"
if receipt.is_file():
    mods = Path(json.loads(receipt.read_bytes())["mods_dir"])
    addon = mods/"SpireCoopHost"
    if not mods.is_absolute() or mods.name != "mods" or addon.resolve() != addon:
        sys.exit("Invalid Host location")
    for ext in ("dll", "json"):
        f = addon/("SpireCoopHost." + ext)
        if f.is_file() and not f.is_symlink() and hashlib.sha256(f.read_bytes()).hexdigest() == info["host_"+ext+"_sha256"]:
            f.unlink()
    if addon.is_dir() and not any(addon.iterdir()):
        addon.rmdir()
helper = root/"SpireCoopHelper.app"
plist = helper/"Contents/Info.plist"
if (not helper.is_symlink() and plist.is_file() and
        plistlib.loads(plist.read_bytes()).get("CFBundleIdentifier") == "io.github.whaledolphin.spirecoop.helper"):
    reg = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
    if Path(reg).exists():
        subprocess.run([reg, "-u", helper], check=False)
    shutil.rmtree(helper)
shortcut = Path.home()/"Desktop/Start-SpireCoop.command"
if shortcut.is_file() and shortcut.read_bytes() == (root/shortcut.name).read_bytes():
    shortcut.unlink()
for name in ("app", "runtime"):
    shutil.rmtree(root/name)
for f in (root/"models"/(info["sha256"]+".pt"), root/"Start-SpireCoop.command",
          root/"Diagnose-SpireCoop.command", root/"startup.txt", receipt,
          root/"installed.json", root/"Uninstall-SpireCoop.command"):
    f.unlink(missing_ok=True)
print("SpireCoop local AI removed. Your Mod and game saves were kept.")
PY
