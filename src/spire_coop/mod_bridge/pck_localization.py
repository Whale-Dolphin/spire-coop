"""Version-agnostic English localization extractor for Slay the Spire 2 `.pck` packs.

Reads `localization/eng/*.json` directly from the player's own legally installed
`SlayTheSpire2.pck` (Godot 4.5 pack format 3) using Python standard library only and writes
`fair-localization-eng.json` into the local SpireCoop vocab/cache directory so tactical
text-feature extraction (`spire.tactical_mech`) works on any game version (v0.114, v0.115,
v0.116+, Windows, macOS, Linux) without requiring `.NET 9 SDK` or upstream `SpireHost`.

Derived from SpireNet `prepare_game_dir.py` (MIT, YuuLuo), with hardcoded version/SHA locks
removed so game updates never break the player's local launcher.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any

PCK_CANDIDATES = ("SlayTheSpire2.pck", "Slay the Spire 2.pck")
BUNDLE_NAME = "fair-localization-eng.json"
PCK_HEADER = struct.Struct("<4sIIIIIQQ")
PCK_FORMAT = 3
PCK_REL_FILEBASE = 2
LOC_ENTRY = re.compile(r"localization/eng/([a-z0-9_]+)\.json")
STS2_STEAM_APPID = "2868840"


class PckLocalizationError(RuntimeError):
    """Raised when `SlayTheSpire2.pck` cannot be parsed."""


def _parse_library_folders(vdf_path: Path) -> list[Path]:
    """Extract Steam library roots from `libraryfolders.vdf` (preferring the one with STS2)."""
    if not vdf_path.is_file():
        return []
    try:
        text = vdf_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    paths = [Path(m.replace("\\\\", "\\")) for m in re.findall(r'"path"\s+"([^"]+)"', text)]
    # Prioritize blocks mentioning appid 2868840 if present
    preferred: list[Path] = []
    others: list[Path] = []
    blocks = re.split(r'"\d+"\s*\{', text)
    for blk in blocks:
        m = re.search(r'"path"\s+"([^"]+)"', blk)
        if not m:
            continue
        p = Path(m.group(1).replace("\\\\", "\\"))
        if f'"{STS2_STEAM_APPID}"' in blk:
            preferred.append(p)
        else:
            others.append(p)
    seen: set[str] = set()
    ordered: list[Path] = []
    for p in preferred + others + paths:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            ordered.append(p)
    return ordered


def _windows_steam_roots() -> list[Path]:
    roots: list[Path] = []
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
                val, _ = winreg.QueryValueEx(k, "SteamPath")
                if val:
                    roots.append(Path(val))
        except OSError:
            pass
    for drive in ("C:", "D:", "E:", "F:", "G:"):
        roots.append(Path(f"{drive}/Program Files (x86)/Steam"))
        roots.append(Path(f"{drive}/Program Files/Steam"))
        roots.append(Path(f"{drive}/Steam"))
        roots.append(Path(f"{drive}/Applications/Steam"))
        roots.append(Path(f"{drive}/SteamLibrary"))
    return roots


def find_sts2_install_dir(explicit: str | Path | None = None) -> Path | None:
    """Locate the user's Slay the Spire 2 install folder containing `SlayTheSpire2.pck`."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("STS2_GAME_DIR")
    if env_dir:
        candidates.append(Path(env_dir))

    steam_roots: list[Path] = []
    if sys.platform == "win32":
        steam_roots.extend(_windows_steam_roots())
    elif sys.platform == "darwin":
        steam_roots.append(Path.home() / "Library/Application Support/Steam")
    else:
        steam_roots.append(Path.home() / ".steam/steam")
        steam_roots.append(Path.home() / ".local/share/Steam")

    library_roots: list[Path] = []
    for sr in steam_roots:
        library_roots.append(sr)
        library_roots.extend(_parse_library_folders(sr / "steamapps/libraryfolders.vdf"))

    for lr in library_roots:
        game = lr / "steamapps/common/Slay the Spire 2"
        candidates.append(game)
        # macOS Steam wraps inside SlayTheSpire2.app/Contents/Resources
        candidates.append(game / "SlayTheSpire2.app/Contents/Resources")

    for cand in candidates:
        if not cand.is_dir():
            continue
        for pck_name in PCK_CANDIDATES:
            if (cand / pck_name).is_file():
                return cand
            nested = cand / "SlayTheSpire2.app/Contents/Resources"
            if (nested / pck_name).is_file():
                return nested
    return None


def find_pck(install_dir: Path) -> Path:
    for name in PCK_CANDIDATES:
        p = install_dir / name
        if p.is_file():
            return p
    raise PckLocalizationError(f"No Slay the Spire 2 .pck found in {install_dir}")


def read_eng_loc_entries(pck: Path) -> dict[str, bytes]:
    """Read and MD5-verify every `localization/eng/<table>.json` entry inside a Godot 4.5 .pck."""
    entries: dict[str, bytes] = {}
    with pck.open("rb") as f:
        hdr = f.read(PCK_HEADER.size)
        if len(hdr) < PCK_HEADER.size:
            raise PckLocalizationError(f"{pck}: truncated pack header")
        magic, fmt, major, minor, patch, flags, file_base, dir_offset = PCK_HEADER.unpack(hdr)
        if magic != b"GDPC" or fmt != PCK_FORMAT or flags != PCK_REL_FILEBASE:
            raise PckLocalizationError(
                f"{pck}: unsupported Godot pack header "
                f"(magic={magic!r}, fmt={fmt}, flags={flags}, engine={major}.{minor}.{patch})"
            )
        f.seek(dir_offset)
        (count,) = struct.unpack("<I", f.read(4))
        located: list[tuple[str, str, int, int, bytes]] = []
        for _ in range(count):
            (length,) = struct.unpack("<I", f.read(4))
            path = f.read(length).rstrip(b"\0").decode("utf-8")
            offset, size, md5, entry_flags = struct.unpack("<QQ16sI", f.read(36))
            m = LOC_ENTRY.fullmatch(path)
            if m:
                if entry_flags != 0:
                    raise PckLocalizationError(f"{pck}: {path} is encrypted or removed (flags={entry_flags})")
                located.append((m.group(1), path, file_base + offset, size, md5))
        for table, path, offset, size, md5 in located:
            f.seek(offset)
            data = f.read(size)
            if hashlib.md5(data).digest() != md5:
                raise PckLocalizationError(f"{pck}: {path} failed MD5 check")
            entries[table] = data
    if not entries:
        raise PckLocalizationError(f"{pck}: no localization/eng/*.json entries found")
    return entries


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d = dict(pairs)
    if len(d) != len(pairs):
        dups = sorted(k for k, n in Counter(k for k, _ in pairs).items() if n > 1)
        raise PckLocalizationError("duplicate localization keys: " + ", ".join(dups[:5]))
    return d


def build_localization_bundle(entries: dict[str, bytes], release_info: dict[str, Any]) -> bytes:
    tables: dict[str, dict[str, str]] = {}
    for table, data in entries.items():
        parsed = json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicates)
        bad = [k for k, v in parsed.items() if not isinstance(v, str)]
        if bad:
            raise PckLocalizationError(f"localization/eng/{table}.json: non-string values for {bad[:5]}")
        tables[table] = parsed
    bundle = {
        "commit": str(release_info.get("commit", "unknown")),
        "language": "eng",
        "tables": tables,
        "version": str(release_info.get("version", "unknown")),
    }
    return (json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _read_release_info(install_dir: Path) -> dict[str, Any]:
    for cand in (install_dir / "release_info.json", install_dir.parent.parent / "release_info.json"):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    return {"version": "unknown", "commit": "unknown"}


def ensure_fair_localization(
    out_dir: Path,
    *,
    game_dir: str | Path | None = None,
) -> Path | None:
    """Ensure `<out_dir>/fair-localization-eng.json` exists and matches the installed game commit.

    Returns the bundle path on success, or `None` if no game install could be located.
    """
    out_path = Path(out_dir) / BUNDLE_NAME
    install = find_sts2_install_dir(game_dir)
    if install is None:
        return out_path if out_path.is_file() else None

    rel = _read_release_info(install)
    want_commit = str(rel.get("commit", ""))
    if out_path.is_file() and want_commit:
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if existing.get("commit") == want_commit and isinstance(existing.get("tables"), dict) and existing["tables"]:
                return out_path
        except (OSError, ValueError):
            pass

    pck = find_pck(install)
    entries = read_eng_loc_entries(pck)
    payload = build_localization_bundle(entries, rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, out_path)
    return out_path
