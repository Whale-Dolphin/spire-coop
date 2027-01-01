"""Run an actual release ZIP against a disposable Steam library on its target OS."""
import hashlib
import json
import os
from pathlib import Path
import time
import platform
import subprocess
import sys
import zipfile

win = sys.platform == "win32"
assert win or (sys.platform == "darwin" and platform.machine() == "arm64")
archive = Path(sys.argv[1]).resolve()
workshop = "-Workshop-" in archive.name
test_failure = "--retry" in sys.argv
scratch = Path(sys.argv[2]).resolve()
scratch.mkdir(parents=True, exist_ok=False)
steam = scratch / "steamapps"
game = steam / "common/Slay the Spire 2"
game.mkdir(parents=True)
(game / "SlayTheSpire2.pck").touch()
items = steam / "workshop/content/2868840"
(items / "3737335127/BaseLib").mkdir(parents=True)
(items / "3737335127/BaseLib/BaseLib.json").write_text('{"id":"BaseLib","version":"3.4.7"}')
bundle = scratch / "解压 文件"
if win:
    with zipfile.ZipFile(archive) as z:
        z.extractall(bundle)
else:
    subprocess.run(["ditto", "-x", "-k", archive, bundle], check=True)
    assert os.access(bundle / "Install-SpireCoop.command", os.X_OK)
    assert os.access(bundle / "Diagnose-SpireCoop.command", os.X_OK)
info = json.loads((bundle / "app/manifest.json").read_text())
assert (bundle / "install-mode.txt").read_text() == ("workshop" if workshop else "full")
assert info["platform"] == ("Windows-x64" if win else "Mac-arm64")
assert len(list(bundle.glob("runtime-*.tar.gz"))) == 1
home = scratch / "玩家 A"
home.mkdir()
env = dict(os.environ, HOME=str(home), LOCALAPPDATA=str(home), PYTHONHOME="", PYTHONPATH="",
           PYTHONUTF8="1", STS2_GAME_DIR=str(game), SPIRE_VOCAB="",
           HTTPS_PROXY="http://127.0.0.1:1", HTTP_PROXY="http://127.0.0.1:1", NO_PROXY="localhost,127.0.0.1")
root = home / ("SpireCoop" if win else "Library/Application Support/SpireCoop")
if win:
    w = Path(env["SYSTEMROOT"])
    env["PATH"] = os.pathsep.join(str(x) for x in (w, w/"System32", w/"System32/WindowsPowerShell/v1.0"))
    cmd = [env['COMSPEC'], '/d', '/c', 'Install-SpireCoop.bat', '-NoProtocol','-NoShortcut','-NoStart','-GameDir',str(game)]
    python = root / 'runtime/python.exe'
else:
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    cmd = [str(bundle/'Install-SpireCoop.command'), '--no-shortcut', '--no-start', '--game-dir',str(game)]
    python = root / 'runtime/bin/python3'


def install(success=True):
    r = subprocess.run(cmd, cwd=bundle, env=env, input=b'\n', stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=360)
    print(r.stdout.decode(errors="replace")[-1900:],flush=True)
    assert (r.returncode == 0) == success, r.returncode
    if not success:
        assert b"Workshop Mod not found" in r.stdout
        assert not (root / "installed.json").exists()
        assert not list(root.glob("s-????????????"))
        assert not (game / 'mods/SpireCoopHost').exists()


if test_failure:
    assert workshop
    install(False)
    # Incomplete old installations should never be selected for a new install.
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"broken")
    old = root / ("venv/Scripts/python.exe" if win else "venv/bin/python")
    old.parent.mkdir(parents=True)
    old.write_bytes(b"broken")
    (root/"models").mkdir(exist_ok=True)
    (root/"models"/(info["sha256"]+".pt")).write_bytes(b"broken")
if workshop:
    sub = items / "3862771885/SpireCoop"
    sub.mkdir(parents=True)
    (sub / 'SpireCoop.json').write_text(json.dumps(dict(id='SpireCoop',version=info["version"])))
    (sub / 'SpireCoop.dll').write_bytes(b"steam managed")
    # The game ran before the host bundle was installed. BuildFresh inserted
    # THE_ENDING at 6, which must stay UNDERDOCKS for the trained policy.
    vocab = root / "vocab"
    vocab.mkdir(parents=True, exist_ok=True)
    old_vocab = {"categories":{"act":{"entries":[
        "<PAD>","<UNK>","DEPRECATED_ACT","GLORY","HIVE","OVERGROWTH","THE_ENDING","UNDERDOCKS"]}}}
    (vocab/"vocab.json").write_text(json.dumps(old_vocab))
    (vocab/"catalog.json").write_text('{"vocab_hash":475136166}')
    (vocab/"fair-localization-eng.json").write_text("{}")
install()
vocab = root / "vocab"
seed = json.loads((vocab/"vocab_seed.json").read_bytes())
assert seed["categories"]["act"]["entries"][6] == "UNDERDOCKS"
if workshop:
    backup, = vocab.glob("backup-*")
    assert sorted(f.name for f in backup.iterdir()) == ["catalog.json", "vocab.json"]
    assert json.loads((backup/"vocab.json").read_bytes()) == old_vocab
    assert (vocab/"fair-localization-eng.json").read_text() == "{}"
    assert not (vocab/"vocab.json").exists() and not (vocab/"catalog.json").exists()
    assert (sub / 'SpireCoop.dll').read_bytes() == b"steam managed"
    assert not (game / 'mods/SpireCoop').exists()
    assert (game / "mods/SpireCoopHost/SpireCoopHost.dll").read_bytes() == (bundle / "app/host/SpireCoopHost.dll").read_bytes()
else:
    assert (game / "mods/SpireCoop/SpireCoop.dll").stat().st_size > 100000
    assert not (game / "mods/SpireCoopHost").exists()
for file, key in [(root/"models"/(info["sha256"]+".pt"),"sha256"), (root/"app/critic.pt","critic_sha256")]:
    with file.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest() == info[key]
assert json.loads((root/"installed.json").read_text(encoding="utf-8-sig"))['version'] == info["version"]
diagnose = [env["COMSPEC"],"/d","/c","Diagnose-SpireCoop.bat","--no-pause"] if win else [str(bundle/"Diagnose-SpireCoop.command")]
subprocess.run(diagnose, cwd=bundle, env=env, check=True, timeout=90)
report = (root/"diagnostics.txt").read_text(encoding="utf-8")
assert "FAILED" not in report and "WC580: OK" in report and "Critic: OK" in report
assert str(home) not in report and "BaseLib=True" in report
bundle.rename(scratch/"installer-no-longer-used")
env["SPIRE_VOCAB"] = str(root/"vocab")
subprocess.run([python,"-u",root/"app/spirecoop_launcher.py","--background",
                "--port","0","--wait-vocab-s","6"],env=env,cwd=root,check=True,timeout=90)
assert (root/"vocab/vocab_seed.json").stat().st_size>1000
assert (root/"startup.txt").read_text()=="tables"
subprocess.run([python,"-u",root/"app/spirecoop_launcher.py","--background",
                "--port","0","--wait-vocab-s","6"],env=env,cwd=root,check=True,timeout=90)
# On Windows child handles can overwrite the second process's final line
# once the first process prints the timeout. Verify while it still owns the lock.
assert (root/"startup.txt").read_text()=="tables"
assert "Startup already in progress" in (root/"launcher.log").read_text(encoding="utf-8")
for _ in range(22):
    if (root/"startup.txt").read_text() == "failed":
        break
    time.sleep(.5)
assert (root/"startup.txt").read_text() == "failed"
assert (root/"launcher.log").read_text(encoding="utf-8").count("Waiting up to") == 1
print("PASS",archive.name,"mode, checksums, dependency repair, diagnostics, waiting/lock and timeout")

# Run the installed uninstaller even after the original ZIP has been moved.
time.sleep(2)
(root/"community-v1").mkdir(exist_ok=True)
preserve = [root/"community-v1/withdrawal.test",root/"SpireCoop.conf",root/"models/user.pt"]
for f in preserve:
    f.write_bytes(b"keep")
remove = ([env["COMSPEC"],"/d","/c","Uninstall-SpireCoop.bat"] if win else
          [str(root/"Uninstall-SpireCoop.command")])
subprocess.run(remove, cwd=root, env=env, input=b"n\n", check=True, timeout=60)
assert python.exists()
subprocess.run(remove, cwd=root, env=env, input=b"Y\n", check=True, timeout=120)
assert all(f.read_bytes() == b"keep" for f in preserve)
assert not list(root.glob("Uninstall-SpireCoop.*"))
assert all(not (root/d).exists() for d in ("runtime","app","installed.json","models/"+info["sha256"]+".pt"))
assert not (game/"mods/SpireCoopHost").exists()
if workshop:
    assert (sub/"SpireCoop.dll").read_bytes() == b"steam managed"
    assert (vocab/"fair-localization-eng.json").read_text() == "{}"
else:
    assert (game/"mods/SpireCoop/SpireCoop.dll").exists()
print("PASS", archive.name, "cancel, uninstall, Mod and personal file preservation")
