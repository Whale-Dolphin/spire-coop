"""Start the local SpireCoop multiplayer AI server independently of the game.

3-layer self-updating launcher:
  Layer 1 (Mod):     Steam Workshop users get automatic Steam updates (skipped locally to prevent
                     duplicates); non-Workshop users get SHA-256-verified auto-install/update.
  Layer 2 (Runtime): Portable Python + PyTorch (CPU or CUDA) + NumPy installed ONCE (~200 MB).
  Layer 3 (App):     Pure-Python `spire` + `spire_coop` + launcher, auto-updated in <1s
                     from GitHub Releases `manifest.json` (`spirecoop-app.zip`) on startup.
  Layer 4 (Weights): `global-b2-bf16.pt` cached by `<sha256>.pt`, auto-verified & old models pruned.

Features:
  - Writes `vocab_seed.json` (model token ID order from checkpoint) into the default SpireCoop
    vocab directory so the in-game `SpireCoop.dll` auto-exporter preserves exact ID alignment
    on Windows, macOS, and future game patches without needing `.NET 9 SDK` or `SpireHost`.
  - Automatically extracts `fair-localization-eng.json` from the user's installed `SlayTheSpire2.pck`
    so tactical text features never silently degrade to empty tables.
  - Probes CUDA, DirectML and CPU in that order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
from urllib.parse import urlparse
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
# Allow running directly from an unzipped SpireCoop-Launcher folder, <AppData>/SpireCoop/app, or repo checkout.
for _cand in (HERE / "src", HERE.parent / "src"):
    if (_cand / "spire_coop").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

MODEL = "global-b2-bf16.pt"
DEFAULT_MANIFEST_URL = "https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/configs/release.json"


def app_data_root() -> Path:
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return root / "SpireCoop"


def app_install_dir() -> Path:
    return app_data_root() / "app"


def model_cache() -> Path:
    return app_data_root() / "models"


def default_vocab_dir() -> Path:
    env = os.getenv("SPIRE_VOCAB")
    if env:
        p = Path(env).expanduser()
        return p.parent if p.name.lower() == "vocab.json" else p
    return app_data_root() / "vocab"


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def fetch(url: str, *, timeout: float = 60.0):
    parts = urlparse(url)
    if parts.scheme not in ("https", "file") and not (
        parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1")
    ):
        raise ValueError("Use HTTPS or local files")
    return urlopen(url, timeout=timeout)


def fetch_remote_manifest(
    manifest_url: str,
    *,
    timeout: float = 4.0,
    fetcher: Callable[..., Any] = fetch,
) -> dict[str, Any] | None:
    """Best-effort fetch of remote release `manifest.json` (never raises on network outages)."""
    if not manifest_url:
        return None
    try:
        with fetcher(manifest_url, timeout=timeout) as resp:
            data = json.load(resp)
        if not isinstance(data, dict):
            return None
        if sys.platform == "darwin" and "mac_app_url" in data:
            data.update(app_url=data["mac_app_url"], app_sha256=data["mac_app_sha256"])
        return data
    except Exception:
        return None


def _needs_app_update(local_manifest: dict[str, Any], remote_manifest: dict[str, Any]) -> bool:
    from spire_coop.mod_bridge.mod_installer import parse_semver

    app_url = str(remote_manifest.get("app_url") or "").strip()
    app_sha = str(remote_manifest.get("app_sha256") or "").strip().lower()
    if not app_url or not re.fullmatch(r"[a-f0-9]{64}", app_sha):
        return False

    local_sha = str(local_manifest.get("app_sha256") or "").strip().lower()
    if local_sha and local_sha == app_sha:
        return False

    rem_ver = parse_semver(str(remote_manifest.get("app_version") or remote_manifest.get("version") or ""))
    loc_ver = parse_semver(str(local_manifest.get("app_version") or local_manifest.get("version") or ""))
    if rem_ver is not None and loc_ver is not None:
        if rem_ver > loc_ver:
            return True
        if rem_ver < loc_ver:
            return False
        # Same version number: update only if local sha is recorded and differs
        return bool(local_sha and local_sha != app_sha)
    return bool(app_sha and app_sha != local_sha)


def update_app_layer(
    local_manifest: dict[str, Any],
    remote_manifest: dict[str, Any],
    target_app_dir: Path,
    *,
    fetcher: Callable[..., Any] = fetch,
) -> Path | None:
    """Download, SHA-256 verify, and atomically swap Layer 3 bundled `app/`.

    Returns the new `spirecoop_launcher.py` path if updated, else `None`.
    """
    from spire_coop.mod_bridge.mod_installer import download_and_verify_file, safe_extract_zip

    if not _needs_app_update(local_manifest, remote_manifest):
        return None

    app_url = str(remote_manifest["app_url"]).strip()
    app_sha = str(remote_manifest["app_sha256"]).strip().lower()
    target_app_dir = target_app_dir.resolve()
    target_app_dir.parent.mkdir(parents=True, exist_ok=True)

    ver_label = str(remote_manifest.get("app_version") or remote_manifest.get("version") or "latest")
    print(f"[SpireCoop] Updating Launcher app code to v{ver_label}...", flush=True)

    staging_root = Path(tempfile.mkdtemp(prefix="app_update_", dir=target_app_dir.parent))
    backup_dir = target_app_dir.parent / f"{target_app_dir.name}.bak"
    try:
        archive = download_and_verify_file(
            app_url,
            app_sha,
            staging_root / "spirecoop-app.zip",
            fetcher=lambda u: fetcher(u, timeout=30.0),
        )
        extracted = staging_root / "extracted"
        extracted.mkdir()
        safe_extract_zip(archive, extracted)

        # Support either files at root or wrapped in a single `app/` / `SpireCoop-Launcher/` folder.
        src_root = extracted
        if not (src_root / "spirecoop_launcher.py").is_file():
            for child in extracted.iterdir():
                if child.is_dir() and (child / "spirecoop_launcher.py").is_file():
                    src_root = child
                    break
        if not (src_root / "spirecoop_launcher.py").is_file():
            raise ValueError("spirecoop-app.zip missing spirecoop_launcher.py")

        # Persist the authoritative manifest alongside the updated app code.
        (src_root / "manifest.json").write_text(
            json.dumps(remote_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        if target_app_dir.exists():
            os.replace(target_app_dir, backup_dir)
        try:
            os.replace(src_root, target_app_dir)
        except Exception:
            if backup_dir.exists() and not target_app_dir.exists():
                os.replace(backup_dir, target_app_dir)
            raise
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        print(f"[SpireCoop] App updated to v{ver_label} -> {target_app_dir}", flush=True)
        return target_app_dir / "spirecoop_launcher.py"
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def resolve_model(manifest: dict, cache: Path, offline: bool = False) -> Path:
    digest = manifest["sha256"].lower()
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid SHA-256")
    target = cache / f"{digest}.pt"
    if target.is_file():
        verify(target, digest)
        return target
    if offline:
        raise FileNotFoundError("Offline cache miss. Supply --checkpoint.")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        tmp = Path(folder) / MODEL
        print(f"[SpireCoop] Downloading {MODEL} from {manifest['url']} ...", flush=True)
        with fetch(manifest["url"]) as response, tmp.open("xb") as stream:
            shutil.copyfileobj(response, stream)
        verify(tmp, digest)
        os.replace(tmp, target)
    return target


def prune_old_models(cache: Path, keep_digest: str, *, keep_extra: int = 1) -> list[Path]:
    """Delete stale cached `<sha256>.pt` checkpoints, keeping `keep_digest` plus `keep_extra` newest."""
    if not cache.is_dir():
        return []
    keep_name = f"{keep_digest.lower()}.pt"
    others: list[Path] = []
    for p in cache.iterdir():
        if not p.is_file() or p.suffix != ".pt" or p.name.lower() == keep_name:
            continue
        if re.fullmatch(r"[a-f0-9]{64}\.pt", p.name.lower()):
            others.append(p)
    others.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    removed: list[Path] = []
    for stale in others[max(0, int(keep_extra)) :]:
        try:
            stale.unlink()
            removed.append(stale)
        except OSError:
            pass
    return removed


def write_vocab_seed_from_checkpoint(model_path: Path, vocab_dir: Path) -> Path | None:
    """Write `vocab_seed.json` (model embedding token ID order) for `SpireCoop.dll` append-only export."""
    seed_path = vocab_dir / "vocab_seed.json"
    try:
        import torch

        state = torch.load(model_path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    from spire_coop.models.wc580 import with_training_registry
    registry = with_training_registry(state).get("vocab_registry")
    if not isinstance(registry, dict) or not registry:
        return None
    vocab_dir.mkdir(parents=True, exist_ok=True)
    cats = {
        str(cat): {"entries": [str(e) for e in entries], "retired": []}
        for cat, entries in sorted(registry.items())
    }
    seed_obj = {
        "schema": 1,
        "game_version": str(state.get("game_version") or "v0.115.0"),
        "sts2_sha256": "",
        "vocab_version": int(state.get("vocab_version") or 1),
        "categories": cats,
    }
    payload = json.dumps(seed_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    if not seed_path.is_file() or seed_path.read_bytes() != payload.encode("utf-8"):
        with tempfile.NamedTemporaryFile(dir=vocab_dir, delete=False) as tmp:
            tmp.write(payload.encode("utf-8"))
        os.replace(tmp.name, seed_path)
    return seed_path


def check_vocab_aligned_with_seed(vocab_dir: Path, seed_path: Path | None) -> tuple[bool, str]:
    """Verify `vocab.json` + `catalog.json` exist, match each other, and preserve `vocab_seed.json` ID order."""
    vocab_path = vocab_dir / "vocab.json"
    catalog_path = vocab_dir / "catalog.json"
    if not vocab_path.is_file() or not catalog_path.is_file():
        return False, "missing"
    try:
        vocab_obj = json.loads(vocab_path.read_text(encoding="utf-8"))
        catalog_obj = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return False, "unreadable game tables"
    if not isinstance(vocab_obj, dict) or not isinstance(catalog_obj, dict):
        return False, "invalid game tables"
    vocab_cats = vocab_obj.get("categories")
    if not isinstance(vocab_cats, dict) or not vocab_cats:
        return False, "vocab.json missing categories"

    if seed_path is not None:
        try:
            seed_obj = json.loads(seed_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return False, "missing or unreadable seed"
        cats = seed_obj.get("categories") if isinstance(seed_obj, dict) else None
        if not isinstance(cats, dict) or not cats:
            return False, "invalid seed"
        for name, sc in cats.items():
            entries = sc.get("entries") if isinstance(sc, dict) else None
            if not isinstance(entries, list) or not entries:
                return False, "invalid seed category"
            vc = vocab_cats.get(name)
            live = vc.get("entries") if isinstance(vc, dict) else None
            if not isinstance(live, list) or len(live) < len(entries):
                return False, f"category '{name}' missing or shorter than vocab_seed.json"
            for idx, expected in enumerate(entries):
                if live[idx] != expected:
                    return False, f"category '{name}' ID mismatch at index {idx}"

    cat_vhash = catalog_obj.get("vocab_hash")
    if type(cat_vhash) is not int:
        return False, "catalog.json missing valid vocab_hash"
    raw = json.dumps(vocab_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    live_vhash = int.from_bytes(hashlib.sha256(raw).digest()[:4], "little", signed=True)
    if cat_vhash != live_vhash:
        return False, f"catalog.json vocab_hash ({cat_vhash}) != vocab.json hash ({live_vhash})"
    return True, "ok"


def wait_for_aligned_vocab(
    vocab_dir: Path,
    seed_path: Path | None,
    timeout_s: float = 10.0,
    *,
    wait_when_missing: bool = False,
    on_waiting: Callable[[], None] | None = None,
) -> tuple[bool, str]:
    """Wait briefly when an already-running (or freshly started) game exports aligned `vocab.json`."""
    ok, reason = check_vocab_aligned_with_seed(vocab_dir, seed_path)
    if ok or timeout_s <= 0:
        return ok, reason
    if reason == "missing" and not wait_when_missing:
        return False, "missing"
    if on_waiting is not None:
        on_waiting()
    if reason == "missing":
        print(
            f"[SpireCoop] vocab_seed.json 已就绪，正在等待《杀戮尖塔2》启动到主菜单自动导出词表（无需关闭本窗口）...\n"
            f"[SpireCoop] Waiting up to {timeout_s:.0f}s for Slay the Spire 2 (main menu) to export vocab.json into {vocab_dir}...",
            flush=True,
        )
    else:
        print(
            f"[SpireCoop] Existing vocab.json needs ID alignment ({reason}).\n"
            f"[SpireCoop] Wrote vocab_seed.json; waiting up to {timeout_s:.0f}s for a running game on the main menu "
            f"to auto-re-export aligned vocab.json...",
            flush=True,
        )
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        time.sleep(0.5)
        ok, reason = check_vocab_aligned_with_seed(vocab_dir, seed_path)
        if ok:
            print("[SpireCoop] Aligned vocab.json & catalog.json detected!", flush=True)
            return True, "ok"
    return False, reason


def _is_port_listening(port: int, host: str = "127.0.0.1") -> bool:
    """A listening socket alone is not evidence that our inference server is up."""
    try:
        sock = socket.create_connection((host, int(port)), timeout=0.5)
    except OSError:
        return False
    with sock:
        import asyncio
        from spire_coop.mod_bridge.protocol import WireMessageType as M, encode_message, read_envelope

        async def ping():
            reader, writer = await asyncio.open_connection(sock=sock)
            try:
                ts = int(time.time() * 1000)
                writer.write(encode_message(M.PING, {"ts_ms": ts}))
                await writer.drain()
                reply = await read_envelope(reader)
                return reply and reply.msg_type == M.PONG and reply.meta.get("ts_ms") == ts
            finally:
                writer.close()
        try:
            if asyncio.run(asyncio.wait_for(ping(), 3)):
                return True
        except Exception as exc:
            raise RuntimeError(f"Port {port} in use, no AI response") from exc
        raise RuntimeError(f"Port {port} in use, invalid AI response")


def write_installed_marker(
    *,
    version: str,
    port: int,
    device_hint: str,
    protocol_registered: bool | None = None,
) -> Path:
    """Write `<AppData>/SpireCoop/installed.json` so `SpireCoop.dll` detects installation state."""
    root = app_data_root()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "installed.json"
    existing: dict[str, Any] = {}
    if marker.is_file():
        try:
            loaded = json.loads(marker.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, ValueError):
            pass
    if protocol_registered is None:
        protocol_registered = bool(existing.get("protocol_registered", False))
    payload = {
        "schema": 1,
        "version": version or str(existing.get("version") or "0.1.7"),
        "port": int(port),
        "device_hint": device_hint,
        "protocol_registered": bool(protocol_registered),
        "python": sys.executable,
        "launcher": str(Path(__file__).resolve()),
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, marker)
    return marker


def _warn_if_nvidia_cpu_torch() -> None:
    """Print a helpful tip if an NVIDIA GPU is present with CPU-only PyTorch installed."""
    try:
        import torch

        if torch.cuda.is_available():
            return
    except Exception:
        return
    try:
        from spire_coop.mod_bridge.dml_trunk import probe_directml

        if probe_directml()[0]:
            return
    except Exception:
        pass
    if shutil.which("nvidia-smi") is None:
        return
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        gpu_name = (out.stdout or "").strip().splitlines()[0] if out.stdout else ""
    except Exception:
        gpu_name = ""
    if gpu_name:
        print(
            f"[SpireCoop] Tip: NVIDIA {gpu_name} detected, currently running on CPU PyTorch.\n"
            f"[SpireCoop] To upgrade to the isolated CUDA 12.8 GPU runtime, run in PowerShell:\n"
            f"  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/Whale-Dolphin/spire-coop/main/scripts/install_win.ps1))) -Cuda",
            flush=True,
        )


def _load_local_manifest(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            # Windows PowerShell 5.1 writes UTF-8 with a BOM (Set-Content -Encoding UTF8).
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def _phase(value: str) -> None:
    # The game reads a short, fixed vocabulary, never a command or a log.
    path = app_data_root() / "startup.txt"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(value, encoding="ascii")
        os.replace(tmp, path)
    except OSError:
        pass


def _waiting() -> None:
    _phase("tables")
    _signal_startup()


def _listening() -> None:
    _phase("listening")
    _signal_startup()


def _claim_start(port: int):
    # The OS releases this lock on normal exit and crashes, even before bind().
    root = app_data_root()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / f"startup-{port}.lock").open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except OSError:
        lock.close()
        return None


def _signal_startup() -> None:
    """Release the installer once we are waiting for the game or accepting clients."""
    marker = os.environ.pop("SPIRECOOP_STARTUP_MARKER", "")
    if marker:
        try:
            Path(marker).touch(exist_ok=False)
        except OSError:
            pass  # The installer may already have closed.


def _start_background(argv: list[str]) -> int:
    root = app_data_root()
    root.mkdir(parents=True, exist_ok=True)
    log = root / "launcher.log"
    args = [arg for arg in argv if arg != "--background"]
    if "--auto-wake" not in args:
        args.append("--auto-wake")  # Single instance and five-minute idle exit.
    if log.is_file() and log.stat().st_size > 1024 * 1024:
        try:
            os.replace(log, log.with_suffix(".previous.log"))
        except OSError:
            pass
    with tempfile.TemporaryDirectory(dir=root) as startup:
        marker = Path(startup) / "ready"
        # Never inherit the extracted ZIP's working directory, console or streams.
        with log.open("ab") as output:
            child = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), *args],
                cwd=root,
                env={**os.environ, "SPIRECOOP_STARTUP_MARKER": str(marker)},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=sys.platform == "darwin",
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        deadline = time.monotonic() + 120
        while child.poll() is None:
            if marker.exists():
                return 0
            if time.monotonic() >= deadline:
                print(f"[SpireCoop] Startup still pending. Check {log}", flush=True)
                return 1
            time.sleep(0.1)
        if child.returncode:
            print(f"[SpireCoop] AI startup failed. Check {log}", flush=True)
        return child.returncode


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    parser.add_argument(
        "--manifest-url",
        default=os.environ.get("SPIRECOOP_MANIFEST_URL", DEFAULT_MANIFEST_URL),
        help="Remote release manifest.json URL for fast app/model/mod auto-updates",
    )
    parser.add_argument("--release-url", help="Release asset base URL or model URL with --sha256")
    parser.add_argument("--sha256")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--check-updates", action="store_true", help="Opt in to online update checks for this launch")
    parser.add_argument("--no-update", action="store_true", help="Skip automatic app/mod update check")
    parser.add_argument("--install-host", action="store_true", help="Install the optional local SpireCoop Host add-on for Workshop subscribers")
    parser.add_argument("--install-mod", action="store_true", help="Auto-install Mod into game folder if not on Workshop")
    parser.add_argument("--auto-wake", action="store_true", help="Launched via spirecoop://start (single-instance + idle VRAM release)")
    parser.add_argument("--background", action="store_true", help="Run the installed Windows AI server without a console")
    parser.add_argument("--idle-exit-s", type=float, default=None, help="Idle seconds before exiting when no game is connected")
    parser.add_argument("--updated", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--vocab-dir", type=Path, default=default_vocab_dir())
    parser.add_argument("--game-dir", type=Path, default=None, help="Slay the Spire 2 install dir (auto-detected)")
    parser.add_argument("--port", type=int, default=19042)
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "cuda-hybrid", "dml-hybrid", "mps", "mps-hybrid", "cpu"),
    )
    parser.add_argument("--sts2-sha256", default=None, help="Optional sts2.dll SHA-256 override")
    parser.add_argument(
        "--wait-vocab-s",
        type=float,
        default=300.0,
        help="Seconds to wait for Slay the Spire 2 (main menu) to auto-export aligned vocab.json",
    )
    args = parser.parse_args(raw_argv)

    if args.install_host:
        from spire_coop.mod_bridge.mod_installer import install_host_addon
        if not install_host_addon(HERE, _load_local_manifest(args.manifest), args.game_dir) and not args.install_mod:
            parser.error("Workshop Mod not found. Finish the Steam download and retry.")
        raw_argv.remove("--install-host")

    if args.auto_wake or args.background:
        try:
            if _is_port_listening(args.port):
                print(f"[SpireCoop] Local AI server responded on 127.0.0.1:{args.port}.", flush=True)
                return 0
        except RuntimeError as exc:
            _phase("failed")
            print(f"[SpireCoop] {exc}. Close the conflicting program and retry.", flush=True)
            return 1
    if args.background:
        if sys.platform not in ("win32", "darwin"):
            parser.error("--background requires Windows or macOS")
        return _start_background(raw_argv)

    local_manifest = _load_local_manifest(args.manifest)
    manifest: dict[str, Any] = dict(local_manifest)
    # Local desktop and game starts must work even when GitHub is unreachable.
    # Only an explicit update request should fetch a release during auto-wake.
    if not args.check_updates and not args.release_url and (args.auto_wake or local_manifest.get("runtime_sha256")):
        args.offline = True

    # 0. Layer 3 fast auto-update (~150 KB app code + manifest check, skipped on --offline / --no-update)
    if not args.offline and not args.no_update and not args.updated and not args.release_url:
        remote = fetch_remote_manifest(args.manifest_url, timeout=4.0)
        if remote is not None:
            from spire_coop.mod_bridge.mod_installer import parse_semver
            local_version = parse_semver(local_manifest.get("app_version") or local_manifest.get("version"))
            remote_version = parse_semver(remote.get("app_version") or remote.get("version"))
            if local_version and (not remote_version or remote_version < local_version):
                remote = None
        if remote is not None:
            try:
                new_launcher = update_app_layer(local_manifest, remote, app_install_dir())
                if new_launcher is not None and new_launcher.is_file():
                    reexec_argv = [a for a in raw_argv if a != "--updated"] + [
                        "--updated",
                        "--manifest",
                        str(new_launcher.parent / "manifest.json"),
                    ]
                    return subprocess.call([sys.executable, str(new_launcher), *reexec_argv])
            except Exception as exc:
                print(f"[SpireCoop] WARNING: App auto-update skipped ({exc})", flush=True)
            # Even when app code is unchanged, adopt remote model/mod metadata if present.
            if not _needs_app_update(local_manifest, remote):
                manifest.update(remote)

    if args.auto_wake:
        lock = _claim_start(args.port)
        if lock is None:
            print("[SpireCoop] Startup already in progress.", flush=True)
            return 0
        with lock:
            _phase("starting")
            try:
                result = _run_service(args, manifest, local_manifest)
            except BaseException:
                _phase("failed")
                raise
            _phase("stopped")
            return result
    return _run_service(args, manifest, local_manifest)


def _run_service(args, manifest, local_manifest):
    def usage_error(message):
        raise SystemExit(message)

    app_ver = str(manifest.get("app_version") or manifest.get("version") or "").strip()
    if app_ver:
        os.environ["SPIRECOOP_APP_VERSION"] = app_ver

    try:
        write_installed_marker(version=app_ver or "0.1.7", port=args.port, device_hint=args.device)
    except Exception:
        pass

    # 1. Layer 1 Mod check / non-Workshop auto-install or auto-update (never duplicates Steam Workshop)
    try:
        from spire_coop.mod_bridge.mod_installer import ensure_mod_installed_or_updated

        # A verified local archive lets Full install without a network connection.
        mod_manifest = dict(manifest)
        bundled_mod = HERE / "SpireCoop.zip"
        use_local = bundled_mod.is_file() and manifest.get("mod_sha256") == local_manifest.get("mod_sha256")
        if use_local:
            mod_manifest["mod_url"] = bundled_mod.as_uri()
        ensure_mod_installed_or_updated(
            mod_manifest,
            explicit_game_dir=args.game_dir,
            auto_install=args.install_mod,
            offline=(args.offline or args.no_update) and not use_local,
        )
    except Exception as exc:
        print(f"[SpireCoop] WARNING: Mod check skipped ({exc})", flush=True)

    # 2. Layer 4 Model weight download, SHA-256 verification, and old-model cleanup
    if args.checkpoint:
        model = args.checkpoint.expanduser()
        if not model.is_file():
            usage_error(f"Missing local checkpoint: {model}")
        if args.sha256:
            verify(model, args.sha256.lower())
    else:
        if args.release_url and args.sha256:
            manifest = dict(url=args.release_url, sha256=args.sha256)
        elif args.release_url and not args.offline:
            base = args.release_url.rstrip("/")
            with fetch(base + "/manifest.json") as stream:
                manifest = json.load(stream)
            manifest["url"] = base + "/" + MODEL
        if "sha256" not in manifest:
            usage_error("This build requires a local --checkpoint (or manifest.json with model sha256/url)")
        cache = model_cache()
        model = resolve_model(manifest, cache, args.offline)
        pruned = prune_old_models(cache, str(manifest["sha256"]), keep_extra=1)
        if pruned:
            print(f"[SpireCoop] Cleaned up {len(pruned)} old cached model weight(s).", flush=True)

    vocab_dir = args.vocab_dir.expanduser()
    vocab_dir.mkdir(parents=True, exist_ok=True)
    seed_path = write_vocab_seed_from_checkpoint(model, vocab_dir)
    if seed_path is None and manifest.get("runtime_sha256"):
        usage_error("Could not prepare the bundled model vocabulary. Run the offline installer again.")

    # 3. Auto-extract fair-localization-eng.json from the user's installed SlayTheSpire2.pck
    from spire_coop.mod_bridge.pck_localization import ensure_fair_localization

    try:
        loc_path = ensure_fair_localization(vocab_dir, game_dir=args.game_dir)
        if loc_path is not None:
            os.environ["SPIREHOST_LOCALIZATION"] = str(loc_path)
            os.environ["SPIREHOST_GAME_DIR"] = str(vocab_dir)
            print(f"[SpireCoop] Localization ready: {loc_path}", flush=True)
        else:
            print(
                "[SpireCoop] WARNING: Could not auto-locate SlayTheSpire2.pck for fair-localization-eng.json. "
                "Pass --game-dir \"<path to Slay the Spire 2>\" for full tactical text features.",
                flush=True,
            )
    except Exception as exc:
        print(f"[SpireCoop] WARNING: Localization extraction skipped ({exc})", flush=True)

    # 4. Verify vocab.json & catalog.json exist and are aligned with vocab_seed.json
    vocab_ok, vocab_reason = wait_for_aligned_vocab(
        vocab_dir,
        seed_path,
        timeout_s=args.wait_vocab_s,
        wait_when_missing=args.wait_vocab_s > 0,
        on_waiting=_waiting,
    )
    if not vocab_ok:
        if vocab_reason == "missing":
            usage_error(
                f"vocab_seed.json is ready in {vocab_dir}, waiting for vocab.json / catalog.json.\n"
                "Launch Slay the Spire 2 once with the SpireCoop mod enabled (to the main menu) — "
                "SpireCoop.dll will automatically export aligned vocab.json and catalog.json into that folder, "
                "then re-run this launcher."
            )
        usage_error(
            f"vocab.json in {vocab_dir} is not aligned with this checkpoint ({vocab_reason}).\n"
            "vocab_seed.json has been written — start (or restart) Slay the Spire 2 once to the main menu "
            "so SpireCoop.dll automatically re-exports aligned vocab.json and catalog.json, then re-run this launcher."
        )

    if args.auto_wake:
        _phase("model")
    _warn_if_nvidia_cpu_torch()

    from spire_coop.mod_bridge.server import main as serve

    serve_argv = [
        "--port",
        str(args.port),
        "--checkpoint",
        str(model),
        "--vocab-dir",
        str(vocab_dir),
        "--device",
        str(args.device),
        "--allow-compat-vocab",
    ]
    if args.sts2_sha256:
        serve_argv.extend(["--sts2-sha256", str(args.sts2_sha256)])
    idle_s = args.idle_exit_s if args.idle_exit_s is not None else (300.0 if args.auto_wake else 0.0)
    if idle_s > 0.0:
        serve_argv.extend(["--idle-exit-s", str(idle_s)])
        if args.auto_wake and sys.platform == "win32" and args.idle_exit_s is None:
            serve_argv.extend(["--disconnect-exit-s", "5"])
    return serve(serve_argv, on_listening=_listening)


if __name__ == "__main__":
    raise SystemExit(main())
