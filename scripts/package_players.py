"""After build_release.sh, package the two player downloads. Keep generated binaries out of Git."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/release.json"
WORKSHOP = "SpireCoop-Workshop.zip"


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
        if json.loads(archive.read("SpireCoop/SpireCoop.json"))["version"] != version:
            raise ValueError("Mod version mismatch")
    critic = out / "critic.pt"
    if digest(critic) != config["critic_sha256"]:
        raise ValueError("Wrong Step 112 critic")
    config.update(app_version=version, mod_version=version, mod_sha256=digest(mod))
    config.pop("app_sha256", None)
    config["app_url"] = f"https://github.com/Whale-Dolphin/spire-coop/releases/download/v{version}/{WORKSHOP}"
    with ZipFile(out / WORKSHOP, "w") as package:
        for name in ("Install-SpireCoop.bat", "Install-SpireCoop.command", "install_win.ps1", "install_mac.sh",
                     "Start-SpireCoop.command", "Start-SpireCoop.bat"):
            data = (ROOT / "scripts" / name).read_bytes().replace(b"\r\n", b"\n")
            if name.endswith((".bat", ".ps1")):
                data = data.replace(b"\n", b"\r\n")
            put(package, name, data)
        with ZipFile(out / "spirecoop-app.zip") as app:
            for name in sorted(app.namelist()):
                if not name.endswith("/"):
                    put(package, "app/" + name, app.read(name).replace(b"\r\n", b"\n"))
        # For manual installs and app updates. Workshop's Mod is always managed by Steam.
        put(package, "app/SpireCoop.zip", mod.read_bytes())
        # Include inside app/ so installers and in-place updates keep it together.
        package.write(critic, "app/critic.pt", compress_type=ZIP_DEFLATED, compresslevel=1)
        # Optional local host add-on. Never included in the Steam upload.
        host = ROOT / "mod/SpireCoopHost"
        for path in (host / "SpireCoopHost.json", host / "bin/Release/net9.0/SpireCoopHost.dll"):
            config["host_" + path.suffix[1:] + "_sha256"] = digest(path)
            put(package, "app/host/" + path.name, path.read_bytes())
        put(package, "app/manifest.json", json.dumps(config, indent=2).encode())
    config["app_sha256"] = digest(out / WORKSHOP)
    CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def full(out, config):
    for path, key in ((out / WORKSHOP, "app_sha256"), (out / "model.pt", "sha256")):
        if digest(path) != config[key]:
            raise ValueError(f"Wrong digest for {path.name}")
    with ZipFile(out / WORKSHOP) as small, ZipFile(out / "SpireCoop-Full.zip", "w") as big:
        for entry in small.infolist():
            big.writestr(entry, small.read(entry))
        big.write(out / "model.pt", f"models/{config['sha256']}.pt", compress_type=ZIP_STORED)
        for platform, exe in (("win-x64", "python.exe"), ("mac-arm64", "bin/python3")):
            path = out / f"runtime-{platform}.tar.gz"
            with tarfile.open(path) as rt:
                rt.getmember("runtime/" + exe)
                if any(not p.name.startswith("runtime/") and p.name != "runtime" for p in rt):
                    raise ValueError(f"Unexpected files in {path}")
            big.write(path, path.name, compress_type=ZIP_STORED)
    with ZipFile(out / "SpireCoop-Full.zip") as z:
        if z.testzip() is not None:
            raise ValueError("Full package CRC check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("workshop", "full"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    (workshop if args.kind == "workshop" else full)(args.out, config)
