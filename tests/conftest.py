"""Shared pytest fixtures and optional real-host / real-weight skip logic for `spire_coop`."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from spire_coop.config import (
    default_catalog_path,
    default_host_cmd,
    default_vocab_path,
)


def _has_real_host() -> bool:
    cmd = os.environ.get("SPIRE_HOST_CMD", "").strip()
    if cmd:
        return Path(cmd.split()[0]).expanduser().exists()
    return False


def _has_vocab_and_catalog() -> bool:
    return default_vocab_path().is_file() and default_catalog_path().is_file()


@pytest.fixture(scope="session")
def spire_vocab_dir() -> Path:
    v = default_vocab_path()
    c = default_catalog_path()
    if not (v.is_file() and c.is_file()):
        pytest.skip("Set SPIRE_VOCAB and SPIRE_CATALOG (or SPIRE_ROOT) to run tests requiring vocab/catalog.")
    return v.parent


@pytest.fixture(scope="session")
def spire_host_cmd() -> str:
    if not _has_real_host():
        pytest.skip("Set SPIRE_HOST_CMD to run real SpireHost tests.")
    return default_host_cmd()


@pytest.fixture(scope="session")
def solo_ckpt_path() -> Path:
    raw = os.environ.get("SPIRE_SOLO_CKPT", "").strip()
    p = Path(raw).expanduser() if raw else Path("")
    if not (raw and p.is_file()):
        pytest.skip("Set SPIRE_SOLO_CKPT to a local solo student checkpoint.")
    return p


@pytest.fixture(scope="session")
def mp_ckpt_path() -> Path:
    raw = os.environ.get("SPIRE_MP_CKPT", "").strip()
    p = Path(raw).expanduser() if raw else Path("")
    if not (raw and p.is_file()):
        pytest.skip("Set SPIRE_MP_CKPT to a local multiplayer student checkpoint.")
    return p


@pytest.fixture(scope="session")
def vocab():
    from spire.vocab import Vocab

    vp = default_vocab_path()
    if not vp.is_file():
        pytest.skip("Set SPIRE_VOCAB (or SPIRE_ROOT) to run tests requiring SpireHost vocab.json.")
    return Vocab.load(str(vp))


@pytest.fixture(scope="session")
def catalog(vocab):
    from spire.vocab import Catalog

    cp = default_catalog_path()
    if not cp.is_file():
        pytest.skip("Set SPIRE_CATALOG (or SPIRE_ROOT) to run tests requiring local catalog.json.")
    return Catalog.load(str(cp), vocab)


@pytest.fixture(scope="session")
def tok(vocab):
    from spire.tokenize import Tokenizer
    from spire_coop.models.solo_student import make_student_tokenizer_config

    return Tokenizer(vocab, make_student_tokenizer_config())

