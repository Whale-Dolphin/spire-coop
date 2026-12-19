"""Start the local SpireCoop multiplayer AI server independently of the game.

Self-contained launcher:
  1. Uses the bundled pure-Python `spire` + `spire_coop` packages (no external SpireNet clone needed).
  2. Automatically downloads & SHA-256-verifies `global-b2-bf16.pt` from GitHub Releases.
  3. Writes `vocab_seed.json` (model token ID order from checkpoint) into the default SpireCoop
     vocab directory so the in-game `SpireCoop.dll` auto-exporter preserves exact ID alignment
     on Windows, macOS, and future game patches without needing `.NET 9 SDK` or `SpireHost`.
  4. Automatically extracts `fair-localization-eng.json` from the user's installed `SlayTheSpire2.pck`
     so tactical text features never silently degrade to empty tables.
  5. Auto-selects CUDA (`bf16`/`fp16`) on NVIDIA GPUs and CPU (`fp32`) on macOS/CPU-only hosts,
     printing a clear hint if an NVIDIA GPU is present with CPU-only PyTorch installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlparse
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
# Allow running directly from an unzipped SpireCoop-Launcher folder or repo checkout without pip install.
for _cand in (HERE / "src", HERE.parent / "src"):
    if (_cand / "spire_coop").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

MODEL = "global-b2-bf16.pt"


def app_data_root() -> Path:
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return root / "SpireCoop"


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


def fetch(url: str):
    parts = urlparse(url)
    if parts.scheme not in ("https", "file") and not (
        parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1")
    ):
        raise ValueError("Use HTTPS or local files")
    return urlopen(url, timeout=60)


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


def write_vocab_seed_from_checkpoint(model_path: Path, vocab_dir: Path) -> Path | None:
    """Write `vocab_seed.json` (model embedding token ID order) for `SpireCoop.dll` append-only export."""
    seed_path = vocab_dir / "vocab_seed.json"
    try:
        import torch

        state = torch.load(model_path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    registry = state.get("vocab_registry")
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
    if not seed_path.is_file() or seed_path.read_text(encoding="utf-8") != payload:
        tmp = seed_path.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, seed_path)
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
    except (OSError, ValueError) as exc:
        return False, f"unreadable ({exc})"

    vocab_cats = vocab_obj.get("categories")
    if not isinstance(vocab_cats, dict):
        return False, "vocab.json missing categories"

    if seed_path is not None and seed_path.is_file():
        try:
            seed_obj = json.loads(seed_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            seed_obj = None
        if isinstance(seed_obj, dict) and isinstance(seed_obj.get("categories"), dict):
            for cat_name, sc in seed_obj["categories"].items():
                seed_entries = sc.get("entries") if isinstance(sc, dict) else None
                if not isinstance(seed_entries, list):
                    continue
                vc = vocab_cats.get(cat_name)
                live_entries = vc.get("entries") if isinstance(vc, dict) else None
                if not isinstance(live_entries, list) or len(live_entries) < len(seed_entries):
                    return False, f"category '{cat_name}' missing or shorter than vocab_seed.json"
                for idx, expected in enumerate(seed_entries):
                    if live_entries[idx] != expected:
                        return (
                            False,
                            f"category '{cat_name}' ID mismatch at index {idx} "
                            f"(seed={expected!r} != vocab={live_entries[idx]!r})",
                        )

    cat_vhash = catalog_obj.get("vocab_hash")
    if cat_vhash is not None:
        raw_canonical = json.dumps(vocab_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        live_vhash = int.from_bytes(hashlib.sha256(raw_canonical).digest()[:4], "little", signed=True)
        if int(cat_vhash) != live_vhash:
            return False, f"catalog.json vocab_hash ({cat_vhash}) != vocab.json hash ({live_vhash})"
    return True, "ok"


def wait_for_aligned_vocab(vocab_dir: Path, seed_path: Path | None, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Wait briefly when an already-running game can hot-re-export `vocab.json` after `vocab_seed.json` is written."""
    ok, reason = check_vocab_aligned_with_seed(vocab_dir, seed_path)
    if ok or reason == "missing" or timeout_s <= 0:
        return ok, reason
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


def _warn_if_nvidia_cpu_torch() -> None:
    """Print a helpful tip if an NVIDIA GPU is present but CPU-only PyTorch was installed."""
    try:
        import torch

        if torch.cuda.is_available():
            return
    except Exception:
        return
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
            f"[SpireCoop] NOTE: Detected NVIDIA GPU ({gpu_name}), but PyTorch has CUDA disabled "
            f"(falling back to CPU). For ~5x faster GPU inference (especially RTX 50-series), run:\n"
            f"    pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    parser.add_argument("--release-url", help="Release asset base URL or model URL with --sha256")
    parser.add_argument("--sha256")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--vocab-dir", type=Path, default=default_vocab_dir())
    parser.add_argument("--game-dir", type=Path, default=None, help="Slay the Spire 2 install dir (auto-detected)")
    parser.add_argument("--port", type=int, default=19042)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps", "mps-hybrid"))
    parser.add_argument("--sts2-sha256", default=None, help="Optional sts2.dll SHA-256 override")
    parser.add_argument(
        "--wait-vocab-s",
        type=float,
        default=10.0,
        help="Seconds to wait for a running game to auto-re-export aligned vocab.json after writing vocab_seed.json",
    )
    args = parser.parse_args(argv)

    # 1. Resolve & download/verify model weights first so we can drop vocab_seed.json immediately.
    if args.checkpoint:
        model = args.checkpoint.expanduser()
        if not model.is_file():
            parser.error(f"Missing local checkpoint: {model}")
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
        else:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if "sha256" not in manifest:
            parser.error("This build requires a local --checkpoint")
        model = resolve_model(manifest, model_cache(), args.offline)

    vocab_dir = args.vocab_dir.expanduser()
    vocab_dir.mkdir(parents=True, exist_ok=True)
    seed_path = write_vocab_seed_from_checkpoint(model, vocab_dir)

    # 2. Auto-extract fair-localization-eng.json from the user's installed SlayTheSpire2.pck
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

    # 3. Verify vocab.json & catalog.json exist and are aligned with vocab_seed.json
    vocab_ok, vocab_reason = wait_for_aligned_vocab(vocab_dir, seed_path, timeout_s=args.wait_vocab_s)
    if not vocab_ok:
        if vocab_reason == "missing":
            parser.error(
                f"vocab_seed.json is ready in {vocab_dir}, waiting for vocab.json / catalog.json.\n"
                "Launch Slay the Spire 2 once with the SpireCoop mod enabled (to the main menu) — "
                "SpireCoop.dll will automatically export aligned vocab.json and catalog.json into that folder, "
                "then re-run this launcher."
            )
        parser.error(
            f"vocab.json in {vocab_dir} is not aligned with this checkpoint ({vocab_reason}).\n"
            "vocab_seed.json has been written — start (or restart) Slay the Spire 2 once to the main menu "
            "so SpireCoop.dll automatically re-exports aligned vocab.json and catalog.json, then re-run this launcher."
        )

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
    return serve(serve_argv)


if __name__ == "__main__":
    raise SystemExit(main())
