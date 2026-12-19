"""Regression tests for Windows/macOS self-contained launcher, cross-platform vocab & .pck extraction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import torch

from spire_coop.mod_bridge.global_backend import (
    GLOBAL_B2_FORMAT,
    _check_global_checkpoint,
    compute_vocab_content_hash,
)
from spire_coop.mod_bridge.pck_localization import (
    PCK_FORMAT,
    PCK_HEADER,
    PCK_REL_FILEBASE,
    build_localization_bundle,
    ensure_fair_localization,
    read_eng_loc_entries,
)
from spire_coop.models.export_global_weights import export_checkpoint


def _make_fake_pck(path: Path, files: dict[str, bytes]) -> None:
    """Build a valid Godot 4.5 format-3 `.pck` containing `files`."""
    # Directory starts right after header; file data starts after directory.
    dir_entries = bytearray()
    dir_entries.extend(struct.pack("<I", len(files)))
    data_blob = bytearray()
    for rel_path, content in files.items():
        pb = rel_path.encode("utf-8")
        md5 = hashlib.md5(content).digest()
        offset = len(data_blob)
        data_blob.extend(content)
        dir_entries.extend(struct.pack("<I", len(pb)))
        dir_entries.extend(pb)
        dir_entries.extend(struct.pack("<QQ16sI", offset, len(content), md5, 0))

    dir_offset = PCK_HEADER.size
    file_base = dir_offset + len(dir_entries)
    hdr = PCK_HEADER.pack(b"GDPC", PCK_FORMAT, 4, 5, 0, PCK_REL_FILEBASE, file_base, dir_offset)
    path.write_bytes(hdr + bytes(dir_entries) + bytes(data_blob))


def test_pck_localization_extractor_version_agnostic(tmp_path: Path) -> None:
    game_dir = tmp_path / "Slay the Spire 2"
    game_dir.mkdir()
    (game_dir / "release_info.json").write_text(
        json.dumps({"version": "v0.115.0", "commit": "5b7e59a8"}), encoding="utf-8"
    )
    _make_fake_pck(
        game_dir / "SlayTheSpire2.pck",
        {
            "localization/eng/powers.json": json.dumps({"WEAK.description": "Deal 25% less damage."}).encode("utf-8"),
            "localization/eng/cards.json": json.dumps({"STRIKE.description": "Deal {Damage} damage."}).encode("utf-8"),
            "localization/zhs/cards.json": json.dumps({"STRIKE.description": "造成伤害"}).encode("utf-8"),
        },
    )
    entries = read_eng_loc_entries(game_dir / "SlayTheSpire2.pck")
    assert set(entries.keys()) == {"powers", "cards"}
    bundle_bytes = build_localization_bundle(entries, {"version": "v0.115.0", "commit": "5b7e59a8"})
    parsed = json.loads(bundle_bytes.decode("utf-8"))
    assert parsed["version"] == "v0.115.0"
    assert parsed["tables"]["powers"]["WEAK.description"] == "Deal 25% less damage."

    out_dir = tmp_path / "vocab"
    out_path = ensure_fair_localization(out_dir, game_dir=game_dir)
    assert out_path == out_dir / "fair-localization-eng.json"
    assert out_path.is_file()


def _minimal_vocab_obj(sts2_sha: str, extra_cards: list[str] | None = None) -> dict:
    from spire.schema import VOCAB_CATEGORIES

    cats = {}
    for c in VOCAB_CATEGORIES:
        entries = ["<PAD>", "<UNK>", "A", "B"]
        if c == "card" and extra_cards:
            entries.extend(extra_cards)
        cats[c] = {"entries": entries, "retired": []}
    return {
        "schema": 1,
        "game_version": "v0.115.0",
        "sts2_sha256": sts2_sha,
        "vocab_version": 5,
        "categories": cats,
    }


def test_cross_platform_windows_vs_macos_vocab_content_hash_and_registry(tmp_path: Path) -> None:
    from spire.vocab import Vocab

    mac_obj = _minimal_vocab_obj("a3154283e1b89cdd0444fd04e208a99f3c9b57244105a71b4d7a4a39a6bfb7e2")
    win_obj = _minimal_vocab_obj("395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0")
    mac_vocab = Vocab(mac_obj)
    win_vocab = Vocab(win_obj)
    assert mac_vocab.hash != win_vocab.hash
    assert compute_vocab_content_hash(mac_obj) == compute_vocab_content_hash(win_obj)

    mac_vocab_path = tmp_path / "mac_vocab.json"
    mac_vocab_path.write_text(json.dumps(mac_obj), encoding="utf-8")
    raw_ckpt = tmp_path / "raw.pt"
    torch.save(
        {
            "format": GLOBAL_B2_FORMAT,
            "state_dict": {"team_features.w": torch.zeros(2)},
            "team_features": True,
            "vocab_hash": mac_vocab.hash,
        },
        raw_ckpt,
    )
    exported = tmp_path / "exported.pt"
    export_checkpoint(raw_ckpt, exported, vocab_json=mac_vocab_path)
    state = torch.load(exported, map_location="cpu", weights_only=True)
    assert "vocab_registry" in state
    assert state["vocab_content_hash"] == compute_vocab_content_hash(mac_obj)

    # 1. Windows v0.115.0 matches macOS v0.115.0 automatically even WITHOUT allow_compat_vocab!
    checked = _check_global_checkpoint(state, win_vocab.hash, allow_compat_vocab=False, live_vocab=win_vocab)
    assert checked["format"] == GLOBAL_B2_FORMAT

    # 2. Future append-only patch (new card appended at end) succeeds with allow_compat_vocab=True
    future_vocab = Vocab(_minimal_vocab_obj("deadbeef", extra_cards=["NEW_CARD_V0116"]))
    checked2 = _check_global_checkpoint(state, future_vocab.hash, allow_compat_vocab=True, live_vocab=future_vocab)
    assert checked2["format"] == GLOBAL_B2_FORMAT

    # 3. Shifted IDs (reordered entries) MUST be rejected even with allow_compat_vocab=True
    shifted_obj = _minimal_vocab_obj("deadbeef")
    shifted_obj["categories"]["card"]["entries"] = ["<PAD>", "<UNK>", "B", "A"]
    shifted_vocab = Vocab(shifted_obj)
    try:
        _check_global_checkpoint(state, shifted_vocab.hash, allow_compat_vocab=True, live_vocab=shifted_vocab)
        raise AssertionError("Expected ValueError for shifted vocab IDs")
    except ValueError as exc:
        assert "ID mismatch" in str(exc)


def test_vendored_spire_imports_without_external_spirenet() -> None:
    """Confirm `spire` and `spire_coop.mod_bridge.server` import purely from `spire-coop/src`."""
    import os

    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "src"
    clean_env = {"PYTHONPATH": str(src_dir), "PATH": ""}
    if sys.platform == "win32":
        for k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP"):
            if k in os.environ:
                clean_env[k] = os.environ[k]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import spire, spire.proto, spire.schema, spire.vocab, spire.tokenize, spire.tactical_mech, spire_coop.mod_bridge.server; "
            "print(spire.__file__)",
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert str(src_dir.resolve()) in str(Path(proc.stdout.strip()).resolve())


def test_remap_ids_weight_preserves_logits_when_baselib_grows_prompt_key() -> None:
    """Appending BaseLib prompt_key entries crosses the 64-row alignment boundary (+64 rows in ids.weight);
    region-aware remapping must load cleanly and keep every existing category's rows bit-identical."""
    import torch
    from spire.synth import make_synthetic_vocab
    from spire.tokenize import Tokenizer
    from spire.vocab import Vocab
    from spire_coop.mod_bridge.global_backend import remap_ids_weight_for_vocab_growth
    from spire_coop.models.solo_student import make_student_tokenizer_config

    base_obj = make_synthetic_vocab()
    # Grow prompt_key to 60 entries (embedding_rows=192), then add 7 BaseLib keys -> 67 (embedding_rows=256)
    pk = list(base_obj["categories"]["prompt_key"]["entries"])
    while len(pk) < 60:
        pk.append(f"prompt/P_{len(pk)}")
    base_obj["categories"]["prompt_key"]["entries"] = pk
    ck_vocab = Vocab(base_obj)

    live_obj = json.loads(json.dumps(base_obj))
    for i in range(7):
        live_obj["categories"]["prompt_key"]["entries"].append(f"card_selection/BASELIB-KEY_{i}")
    live_vocab = Vocab(live_obj)

    tok_cfg = make_student_tokenizer_config()
    ck_layout = Tokenizer(ck_vocab, tok_cfg).layout
    live_layout = Tokenizer(live_vocab, tok_cfg).layout
    assert live_layout.n_learned == ck_layout.n_learned + 64

    gen = torch.Generator().manual_seed(7)
    ck_w = torch.randn((ck_layout.n_learned, 16), generator=gen)
    ck_w[0].zero_()
    registry = {cat: list(c.entries) for cat, c in ck_vocab.categories.items()}

    remapped = remap_ids_weight_for_vocab_growth(
        {"ids.weight": ck_w},
        registry=registry,
        tok_cfg=tok_cfg,
        live_layout=live_layout,
    )["ids.weight"]
    assert remapped.shape == (live_layout.n_learned, 16)
    assert torch.equal(remapped[0], ck_w[0])
    for rkey, (ck_off, ck_rows) in ck_layout.regions.items():
        live_off, live_rows = live_layout.regions[rkey]
        assert torch.equal(remapped[live_off : live_off + ck_rows], ck_w[ck_off : ck_off + ck_rows])
        if live_rows > ck_rows:
            assert torch.equal(remapped[live_off + ck_rows], ck_w[ck_off + 1])
