"""Cross-platform Steam game discovery, Workshop conflict checks, and safe Mod install/update.

Pure Python standard library (zero torch/external dependencies).
Used by `spirecoop_launcher.py` and the Windows/macOS one-line installers so:
  - Steam Workshop subscribers never get a duplicate local `mods/SpireCoop/` copy.
  - Non-Workshop users get automatic SHA-256-verified installation and in-place updates.
  - Missing BaseLib or conflicting legacy Spire Mentor installs are surfaced clearly.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Callable
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

from spire_coop.mod_bridge.pck_localization import (
    STS2_STEAM_APPID,
    _parse_library_folders,
    _windows_steam_roots,
    find_sts2_install_dir,
)

BASELIB_WORKSHOP_ID = "3737335127"
BASELIB_WORKSHOP_URL = f"https://steamcommunity.com/sharedfiles/filedetails/?id={BASELIB_WORKSHOP_ID}"


@dataclass(frozen=True)
class ModInstallStatus:
    game_root: Path | None
    mods_dir: Path | None
    steamapps_dir: Path | None
    spirecoop_workshop: Path | None
    spirecoop_local: Path | None
    spirecoop_local_version: str | None
    baselib_present: bool
    spire_mentor_conflict: Path | None


def parse_semver(version: str | None) -> tuple[int, int, int] | None:
    """Parse 'v0.1.2' / '0.1.1' into a comparable 3-tuple, or None if unparseable."""
    text = str(version or "").strip().lstrip("vV")
    if not text:
        return None
    parts = [p for p in text.split(".") if p]
    nums: list[int] = []
    for p in parts:
        m = re.match(r"(\d+)", p)
        if not m:
            return None
        nums.append(int(m.group(1)))
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def resolve_game_root_and_mods_dir(explicit: str | Path | None = None) -> tuple[Path | None, Path | None, Path | None]:
    """Return `(game_root, mods_dir, steamapps_dir)` for the user's Slay the Spire 2 install."""
    loc_dir = find_sts2_install_dir(explicit)
    if loc_dir is None:
        return None, None, None

    # On macOS, find_sts2_install_dir returns `.../SlayTheSpire2.app/Contents/Resources`.
    game_root = loc_dir
    if loc_dir.name == "Resources" and loc_dir.parent.name == "Contents" and loc_dir.parent.parent.suffix == ".app":
        app_bundle = loc_dir.parent.parent
        game_root = app_bundle.parent
        macos_dir = app_bundle / "Contents" / "MacOS"
        mods_dir = macos_dir / "mods" if macos_dir.is_dir() else game_root / "mods"
    else:
        mods_dir = game_root / "mods"

    steamapps_dir: Path | None = None
    if game_root.parent.name.lower() == "common" and game_root.parent.parent.name.lower() == "steamapps":
        steamapps_dir = game_root.parent.parent
    return game_root, mods_dir, steamapps_dir


def _read_mod_manifest(folder: Path, filename: str) -> dict[str, Any] | None:
    path = folder / filename
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _iter_workshop_item_dirs(steamapps_dir: Path | None) -> list[Path]:
    roots: list[Path] = []
    if steamapps_dir is not None:
        roots.append(steamapps_dir / "workshop" / "content" / STS2_STEAM_APPID)
    else:
        # Fallback scan of Steam libraries if game_root was passed outside steamapps
        steam_roots: list[Path] = []
        if sys.platform == "win32":
            steam_roots.extend(_windows_steam_roots())
        elif sys.platform == "darwin":
            steam_roots.append(Path.home() / "Library/Application Support/Steam")
        else:
            steam_roots.append(Path.home() / ".steam/steam")
            steam_roots.append(Path.home() / ".local/share/Steam")
        for sr in steam_roots:
            roots.append(sr / "steamapps" / "workshop" / "content" / STS2_STEAM_APPID)
            for lr in _parse_library_folders(sr / "steamapps" / "libraryfolders.vdf"):
                roots.append(lr / "steamapps" / "workshop" / "content" / STS2_STEAM_APPID)

    items: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        try:
            for child in sorted(r.iterdir()):
                if child.is_dir():
                    key = str(child.resolve()).lower()
                    if key not in seen:
                        seen.add(key)
                        items.append(child)
        except OSError:
            continue
    return items


def _find_manifest_in_dir(item_dir: Path, mod_id: str) -> tuple[Path, dict[str, Any]] | None:
    """Locate `<mod_id>.json` either directly in `item_dir` or one level down (Workshop layouts)."""
    target_lower = f"{mod_id.lower()}.json"
    candidates = [item_dir]
    try:
        candidates.extend(c for c in sorted(item_dir.iterdir()) if c.is_dir())
    except OSError:
        pass
    for cand in candidates:
        try:
            for f in cand.iterdir():
                if f.is_file() and f.name.lower() == target_lower:
                    data = _read_mod_manifest(cand, f.name)
                    if data is not None:
                        return cand, data
        except OSError:
            continue
    return None


def inspect_mod_install(explicit_game_dir: str | Path | None = None) -> ModInstallStatus:
    """Inspect Steam Workshop and local `mods/` for SpireCoop, BaseLib, and Spire Mentor."""
    game_root, mods_dir, steamapps_dir = resolve_game_root_and_mods_dir(explicit_game_dir)

    spirecoop_workshop: Path | None = None
    baselib_present = False
    spire_mentor_conflict: Path | None = None

    for item in _iter_workshop_item_dirs(steamapps_dir):
        if item.name == BASELIB_WORKSHOP_ID or _find_manifest_in_dir(item, "BaseLib") is not None:
            baselib_present = True
        if spirecoop_workshop is None and _find_manifest_in_dir(item, "SpireCoop") is not None:
            spirecoop_workshop = item
        if spire_mentor_conflict is None and _find_manifest_in_dir(item, "SpireMentor") is not None:
            spire_mentor_conflict = item

    spirecoop_local: Path | None = None
    spirecoop_local_version: str | None = None

    local_mod_roots: list[Path] = []
    if mods_dir is not None:
        local_mod_roots.append(mods_dir)
    if game_root is not None and (game_root / "mods") not in local_mod_roots:
        local_mod_roots.append(game_root / "mods")

    for mr in local_mod_roots:
        if not mr.is_dir():
            continue
        sc = _find_manifest_in_dir(mr, "SpireCoop")
        if sc is not None and spirecoop_local is None:
            spirecoop_local, meta = sc
            v = meta.get("version")
            spirecoop_local_version = str(v) if v else None
        if not baselib_present and _find_manifest_in_dir(mr, "BaseLib") is not None:
            baselib_present = True
        if spire_mentor_conflict is None:
            sm = _find_manifest_in_dir(mr, "SpireMentor")
            if sm is not None:
                spire_mentor_conflict = sm[0]

    return ModInstallStatus(
        game_root=game_root,
        mods_dir=mods_dir,
        steamapps_dir=steamapps_dir,
        spirecoop_workshop=spirecoop_workshop,
        spirecoop_local=spirecoop_local,
        spirecoop_local_version=spirecoop_local_version,
        baselib_present=baselib_present,
        spire_mentor_conflict=spire_mentor_conflict,
    )


def install_host_addon(app: Path, manifest: dict, game_dir: Path | None = None) -> bool:
    """Only the GitHub installer calls this. Never write into Steam's Workshop tree."""
    status = inspect_mod_install(game_dir)
    if status.spirecoop_workshop is None or status.mods_dir is None:
        return False
    if status.spirecoop_local is not None:
        raise RuntimeError("Duplicate SpireCoop detected. Keep only the Workshop copy before installing Host.")
    folder = status.mods_dir / "SpireCoopHost"
    if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
        raise RuntimeError("Unexpected link in SpireCoopHost install path")
    files = {}
    for suffix in ("dll", "json"):
        name = "SpireCoopHost." + suffix
        data = (app / "host" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest.get("host_" + suffix + "_sha256"):
            raise ValueError(f"Host patch checksum mismatch: {name}")
        files[name] = data
    info = json.loads(files["SpireCoopHost.json"])
    if info["id"] != "SpireCoopHost" or info["version"] != manifest["version"]:
        raise ValueError("Wrong Host patch version")
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        dest = folder / name
        if dest.is_file() and dest.read_bytes() == data:
            continue
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / name
            staged.write_bytes(data)
            os.replace(staged, dest)
    print("[SpireCoop] Host patch installed. Restart the game and enable SpireCoop Host.", flush=True)
    return True


def safe_extract_zip(archive_path: Path, dest_dir: Path) -> list[Path]:
    """Extract a zip safely into `dest_dir`, rejecting any ZipSlip path traversal or symlinks."""
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            # Reject symlinks (POSIX mode bits in external_attr >> 16)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Refusing symlink in archive: {info.filename}")
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe archive entry path: {info.filename}")
            target = (dest_resolved / rel).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Archive entry escapes destination: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(target)
    return extracted


def _default_fetch(url: str):
    parts = urlparse(url)
    if parts.scheme not in ("https", "file") and not (
        parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1")
    ):
        raise ValueError(f"Refusing non-HTTPS URL: {url}")
    return urlopen(url, timeout=60)


def download_and_verify_file(
    url: str,
    expected_sha256: str,
    dest_path: Path,
    *,
    fetcher: Callable[[str], Any] = _default_fetch,
) -> Path:
    digest = str(expected_sha256 or "").strip().lower()
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError(f"Invalid SHA-256 digest: {expected_sha256!r}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest_path.parent) as tmp_dir:
        tmp_file = Path(tmp_dir) / dest_path.name
        with fetcher(url) as resp, tmp_file.open("wb") as out:
            shutil.copyfileobj(resp, out)
        with tmp_file.open("rb") as fh:
            actual = hashlib.file_digest(fh, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"SHA-256 mismatch for {dest_path.name}: got {actual}, expected {digest}")
        os.replace(tmp_file, dest_path)
    return dest_path


def ensure_mod_installed_or_updated(
    manifest: dict[str, Any],
    *,
    explicit_game_dir: str | Path | None = None,
    auto_install: bool = False,
    offline: bool = False,
    fetcher: Callable[[str], Any] = _default_fetch,
    log: Callable[[str], None] = print,
) -> str:
    """Check Workshop/local Mod state and optionally install or update `mods/SpireCoop/`.

    Returns a short status code:
      - `"workshop"` (subscribed via Steam Workshop; skipped local copy)
      - `"installed"` (freshly installed into local `mods/SpireCoop/`)
      - `"updated"` (local `mods/SpireCoop/` updated to manifest version)
      - `"up_to_date"` (local `mods/SpireCoop/` already >= manifest version)
      - `"skipped_not_installed"` (`auto_install=False` and not installed yet)
      - `"locked"` (game is running and locking `SpireCoop.dll`)
      - `"no_game_dir"` (could not locate Slay the Spire 2)
      - `"no_manifest_asset"` (manifest has no `mod_url`/`mod_sha256`)
    """
    status = inspect_mod_install(explicit_game_dir)
    if status.game_root is None or status.mods_dir is None:
        if auto_install:
            log(
                "[SpireCoop] WARNING: Could not auto-detect Slay the Spire 2 install folder.\n"
                "  Pass --game-dir \"<path to Slay the Spire 2>\" to install the Mod automatically."
            )
        return "no_game_dir"

    if not status.baselib_present:
        log(
            "[SpireCoop] NOTE: Prerequisite mod 'BaseLib' was not detected.\n"
            f"  Please subscribe to BaseLib on Steam Workshop: {BASELIB_WORKSHOP_URL}"
        )
    if status.spire_mentor_conflict is not None:
        log(
            f"[SpireCoop] WARNING: Legacy 'Spire Mentor' detected at {status.spire_mentor_conflict}.\n"
            "  Disable Spire Mentor in-game when using SpireCoop to avoid hotkey/HUD conflicts."
        )

    if status.spirecoop_workshop is not None:
        if status.spirecoop_local is not None:
            log(
                f"[SpireCoop] WARNING: Both Steam Workshop ({status.spirecoop_workshop}) and local Mod "
                f"({status.spirecoop_local}) exist! Remove the local folder to avoid duplicate Mod loading."
            )
        else:
            log(f"[SpireCoop] Steam Workshop SpireCoop detected ({status.spirecoop_workshop}); managed by Steam.")
        return "workshop"

    remote_ver = str(manifest.get("mod_version") or manifest.get("version") or "").strip()
    mod_url = str(manifest.get("mod_url") or "").strip()
    mod_sha = str(manifest.get("mod_sha256") or "").strip()

    refresh_same_version = False
    if status.spirecoop_local is not None:
        cur_v = parse_semver(status.spirecoop_local_version)
        rem_v = parse_semver(remote_ver)
        # An explicit Full install may carry a rebuilt DLL under the same tag.
        # Normal launches never overwrite a same-version local build.
        if cur_v is not None and rem_v is not None and cur_v >= rem_v:
            if cur_v > rem_v or not auto_install or offline or not mod_sha or urlparse(mod_url).scheme != "file":
                return "up_to_date"
            refresh_same_version = True
        if offline or not mod_url or not mod_sha:
            return "no_manifest_asset"
        target_dir = status.spirecoop_local
        action = "updated"
    else:
        if not auto_install:
            return "skipped_not_installed"
        if offline or not mod_url or not mod_sha:
            return "no_manifest_asset"
        target_dir = status.mods_dir / "SpireCoop"
        action = "installed"

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            archive = download_and_verify_file(mod_url, mod_sha, tmp_root / "SpireCoop-mod.zip", fetcher=fetcher)
            stage = tmp_root / "stage"
            stage.mkdir()
            safe_extract_zip(archive, stage)
            # Support archives whose files sit either at root or inside a single `SpireCoop/` folder.
            source_root = stage / "SpireCoop" if (stage / "SpireCoop" / "SpireCoop.dll").is_file() else stage
            if refresh_same_version:
                current = target_dir / "SpireCoop.dll"
                if current.is_file() and current.read_bytes() == (source_root / "SpireCoop.dll").read_bytes():
                    return "up_to_date"
            target_dir.mkdir(parents=True, exist_ok=True)
            for item in source_root.iterdir():
                dst = target_dir / item.name
                if item.is_dir():
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(item, dst)
                else:
                    shutil.copy2(item, dst)
    except PermissionError:
        log(
            f"[SpireCoop] Local Mod update ({status.spirecoop_local_version} -> {remote_ver}) skipped: "
            "SpireCoop.dll is in use by Slay the Spire 2. Close the game and restart the Launcher to update."
        )
        return "locked"

    log(f"[SpireCoop] Mod {action} ({remote_ver or 'latest'}) -> {target_dir}")
    return action


__all__ = [
    "BASELIB_WORKSHOP_ID",
    "BASELIB_WORKSHOP_URL",
    "ModInstallStatus",
    "download_and_verify_file",
    "ensure_mod_installed_or_updated",
    "inspect_mod_install",
    "parse_semver",
    "resolve_game_root_and_mods_dir",
    "safe_extract_zip",
]
