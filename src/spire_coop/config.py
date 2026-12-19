"""Centralized runtime path and environment configuration for `spire_coop`.

All paths resolve through environment variables or relative repository defaults
so no personal filesystem paths are ever hardcoded in source code.

Recognized environment variables:
  - ``SPIRE_ROOT``: Path to a local clone of ``https://github.com/YuuLuo/spirenet``.
  - ``SPIRE_HOST_CMD``: Executable/script used to launch ``SpireHost --serve``.
  - ``SPIRE_VOCAB``: Path to SpireHost ``vocab.json``.
  - ``SPIRE_CATALOG``: Path to SpireHost ``catalog.json`` (extracted locally from your own game).
  - ``SPIRE_TEACHER_DIR``: Directory containing local SpireNet teacher ``*.pt`` checkpoints.
  - ``SPIRE_EVAL_PANELS_DIR``: Directory containing SpireNet solo evaluation panels (e.g. ``blind1000``).
  - ``SPIRE_COOP_PANELS_DIR``: Directory containing ``spire-coop`` frozen seed panels.
  - ``SPIRE_OUTPUT_DIR``: Default root directory for training/evaluation outputs.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def repo_root() -> Path:
    """Return the root directory of the ``spire-coop`` repository (or cwd when installed wheel)."""
    here = Path(__file__).resolve()
    # src/spire_coop/config.py -> repo root is parents[2]
    candidate = here.parents[2]
    if (candidate / "pyproject.toml").is_file() or (candidate / "configs").is_dir():
        return candidate
    return Path.cwd()


def spire_root(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    """Resolve the upstream SpireNet checkout directory from explicit arg or ``SPIRE_ROOT``."""
    raw = str(explicit).strip() if explicit is not None else os.environ.get("SPIRE_ROOT", "").strip()
    if raw:
        return Path(raw).expanduser()
    # Fallback: derive from installed `spire` package (`<spirenet>/py/spire/__init__.py`)
    try:
        import spire  # type: ignore[import-not-found]

        pkg_file = getattr(spire, "__file__", None)
        if pkg_file:
            cand = Path(pkg_file).resolve().parents[2]
            if (cand / "host").is_dir() or (cand / "py" / "spire").is_dir():
                return cand
    except Exception:
        pass
    return None


def default_vocab_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("SPIRE_VOCAB", "").strip()
    if env:
        return Path(env).expanduser()
    sr = spire_root()
    if sr is not None:
        return sr / "host" / "vocab" / "vocab.json"
    return Path("spirenet/host/vocab/vocab.json")


def default_catalog_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("SPIRE_CATALOG", "").strip()
    if env:
        return Path(env).expanduser()
    sr = spire_root()
    if sr is not None:
        return sr / "host" / "vocab" / "catalog.json"
    return Path("spirenet/host/vocab/catalog.json")


def default_host_cmd(explicit: str | os.PathLike[str] | None = None) -> str:
    if explicit:
        return str(explicit)
    env = os.environ.get("SPIRE_HOST_CMD", "").strip()
    if env:
        return env
    return str(repo_root() / "infra" / "g4" / "run_spirehost_linux.sh")


def default_teacher_dir(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("SPIRE_TEACHER_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return repo_root() / "checkpoints"


def default_spirenet_panels_dir(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("SPIRE_EVAL_PANELS_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    sr = spire_root()
    if sr is not None:
        return sr / "eval" / "panels"
    return Path("spirenet/eval/panels")


def default_coop_panels_dir(explicit: str | os.PathLike[str] | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("SPIRE_COOP_PANELS_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return repo_root() / "configs" / "panels"


def default_output_dir(subpath: str = "") -> Path:
    base = Path(os.environ.get("SPIRE_OUTPUT_DIR", str(repo_root() / "outputs"))).expanduser()
    return base / subpath if subpath else base


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved runtime paths for SpireHost, vocab/catalog, panels, and outputs."""

    repo: Path
    spire: Path | None
    host_cmd: str
    vocab: Path
    catalog: Path
    teacher_dir: Path
    spirenet_panels_dir: Path
    coop_panels_dir: Path
    output_dir: Path

    @classmethod
    def from_env(cls) -> RuntimePaths:
        return cls(
            repo=repo_root(),
            spire=spire_root(),
            host_cmd=default_host_cmd(),
            vocab=default_vocab_path(),
            catalog=default_catalog_path(),
            teacher_dir=default_teacher_dir(),
            spirenet_panels_dir=default_spirenet_panels_dir(),
            coop_panels_dir=default_coop_panels_dir(),
            output_dir=default_output_dir(),
        )
