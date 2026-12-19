"""Start the local SpireCoop server independently of the game."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
MODEL = "global-b2-bf16.pt"


def model_cache():
    if sys.platform == "win32":
        root = Path(os.environ["LOCALAPPDATA"])
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support"
    else:
        root = Path.home() / ".cache"
    return root / "SpireCoop/models"


def verify(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def fetch(url):
    parts = urlparse(url)
    if parts.scheme not in ("https", "file") and not (
        parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1")
    ):
        raise ValueError("Use HTTPS or local files")
    return urlopen(url, timeout=60)


def resolve_model(manifest, cache, offline=False):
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
        with fetch(manifest["url"]) as response, tmp.open("xb") as stream:
            shutil.copyfileobj(response, stream)
        verify(tmp, digest)
        os.replace(tmp, target)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    parser.add_argument("--release-url", help="Release asset base URL or model URL with --sha256")
    parser.add_argument("--sha256")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--vocab-dir", type=Path, default=Path(os.getenv("SPIRE_VOCAB", "vocab.json")).parent)
    args = parser.parse_args(argv)
    if not all((args.vocab_dir / name).is_file() for name in ("vocab.json", "catalog.json")):
        parser.error(
            "Generate vocab.json and catalog.json with SpireHost from your legal game copy and pass --vocab-dir."
        )
    if args.checkpoint:
        model = args.checkpoint
        if not model.is_file():
            parser.error("Missing local checkpoint")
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
    from spire_coop.mod_bridge.server import main as serve

    serve(["--checkpoint", str(model), "--vocab-dir", str(args.vocab_dir), "--device", "auto"])


if __name__ == "__main__":
    main()
