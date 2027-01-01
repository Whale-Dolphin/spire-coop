"""After build_release.sh, package platform-specific player downloads. Keep generated binaries out of Git."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/release.json"
PLATFORMS = {
    "Windows-x64": ("win-x64", "python.exe", "app", ("Install-SpireCoop.bat", "install_win.ps1", "install_offline.ps1", "Start-SpireCoop.bat", "Diagnose-SpireCoop.bat", "Uninstall-SpireCoop.bat", "uninstall_win.ps1")),
    "Mac-arm64": ("mac-arm64", "bin/python3", "mac_app", ("Install-SpireCoop.command", "install_mac.sh", "Start-SpireCoop.command", "Diagnose-SpireCoop.command", "Uninstall-SpireCoop.command")),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(z, name, data):
    item = ZipInfo(name)
    item.create_system = 3
    item.external_attr = (0o100755 if name.endswith((".command", ".sh")) else 0o100644) << 16
    z.writestr(item, data, compress_type=ZIP_DEFLATED)


def workshop(out, config):
    version = config["version"]
    mod = out / f"SpireCoop-v{version}.zip"
    with ZipFile(mod) as archive:
        archive.getinfo("SpireCoop/SpireCoop.dll")
        if json.loads(archive.read("SpireCoop/SpireCoop.json"))["version"] != version:
            raise ValueError("Mod version mismatch")
    critic = out / "critic.pt"
    if digest(critic) != config["critic_sha256"]:
        raise ValueError("Wrong Step 112 critic")
    config.update(app_version=version, mod_version=version, mod_sha256=digest(mod))
    for platform, (_, _, key, _) in PLATFORMS.items():
        config.pop(key + "_sha256", None)
        config[key + "_url"] = f"https://github.com/Whale-Dolphin/spire-coop/releases/download/v{version}/SpireCoop-Workshop-{platform}.zip"
    # Only the GitHub downloads carry the optional local host add-on.
    host = ROOT / "mod/SpireCoopHost"
    addon = (host / "SpireCoopHost.json", host / "bin/Release/net9.0/SpireCoopHost.dll")
    for path in addon:
        config["host_" + path.suffix[1:] + "_sha256"] = digest(path)
    if digest(out / "model.pt") != config["sha256"]:
        raise ValueError("Wrong WC580 policy")
    hashes = {}
    for platform, (runtime, exe, key, scripts) in PLATFORMS.items():
        path = out / f"runtime-{runtime}.tar.gz"
        with tarfile.open(path) as rt:
            rt.getmember("runtime/" + exe)
            for entry in rt:
                if entry.name.split("/")[0] != "runtime" or ".." in entry.name.split("/"):
                    raise ValueError(f"Unexpected file: {entry.name}")
        target = out / f"SpireCoop-Workshop-{platform}.zip"
        local = dict(config, app_url=config[key + "_url"], runtime_sha256=digest(path),
                     platform=platform)
        with ZipFile(target, "w") as package:
            for name in scripts:
                data = (ROOT / "scripts" / name).read_bytes().replace(b"\r\n", b"\n")
                if name.endswith((".bat", ".ps1")):
                    data = data.replace(b"\n", b"\r\n")
                put(package, name, data)
            with ZipFile(out / "spirecoop-app.zip") as app:
                for name in sorted(app.namelist()):
                    if not name.endswith("/"):
                        put(package, "app/" + name, app.read(name).replace(b"\r\n", b"\n"))
            put(package, "app/SpireCoop.zip", mod.read_bytes())
            put(package, "app/critic.pt", critic.read_bytes())
            for asset in addon:
                put(package, "app/host/" + asset.name, asset.read_bytes())
            put(package, "app/manifest.json", json.dumps(local, indent=2).encode())
            package.write(out / "model.pt", f"models/{config['sha256']}.pt", compress_type=ZIP_STORED)
            package.write(path, path.name, compress_type=ZIP_STORED)
            put(package, "install-mode.txt", b"workshop")
        with ZipFile(target) as z:
            if z.getinfo(path.name).file_size != path.stat().st_size or z.testzip() is not None:
                raise ValueError("Workshop runtime or CRC failed")
        hashes[key + "_sha256"] = digest(target)
    config.update(hashes)
    CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def full(out, config):
    # Use exactly the validated offline payload. Full can install a local Mod
    # when unsubscribed, while Workshop requires an existing subscription.
    for platform, (_, _, key, _) in PLATFORMS.items():
        helper = out / f"SpireCoop-Workshop-{platform}.zip"
        if digest(helper) != config[key + "_sha256"]:
            raise ValueError(f"Wrong digest for {helper.name}")
        target = out / f"SpireCoop-Full-{platform}.zip"
        with ZipFile(helper) as small, ZipFile(target, "w") as big:
            for entry in small.infolist():
                if entry.filename != "install-mode.txt":
                    big.writestr(entry, small.read(entry))
            put(big, "install-mode.txt", b"full")
        with ZipFile(target) as z:
            if z.testzip() is not None:
                raise ValueError(f"{platform} package CRC check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("workshop", "full"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    (workshop if args.kind == "workshop" else full)(args.out, config)
