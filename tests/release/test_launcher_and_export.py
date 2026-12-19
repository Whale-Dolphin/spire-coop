import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from scripts import spirecoop_launcher as launcher

from spire_coop.mod_bridge.global_backend import peek_checkpoint_format
from spire_coop.models.export_global_weights import export_checkpoint


def test_release(tmp_path):
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "train.pt"
    torch.save(
        dict(
            format="team_global_b2/1",
            vocab_hash=42,
            optimizer={},
            critic={},
            state_dict={"team_features.x": torch.ones(2), "counter": torch.tensor(1)},
        ),
        source,
    )
    model = tmp_path / "weights.pt"
    digest = export_checkpoint(source, model)
    assert digest == hashlib.sha256(model.read_bytes()).hexdigest()
    fmt, state = peek_checkpoint_format(model)
    assert fmt == "team_global_b2/1"
    assert set(state) == {
        "format",
        "state_dict",
        "student_config",
        "tokenizer_config",
        "team_features",
        "vocab_hash",
    }
    assert state["state_dict"]["team_features.x"].dtype == torch.bfloat16
    assert state["state_dict"]["counter"].dtype == torch.int64
    for name, data in [
        ("SpireCoop.dll", "fixture"),
        ("SpireCoop.conf.template", "enabled=false"),
        (
            "SpireCoop.json",
            json.dumps(
                dict(id="SpireCoop", name="SpireCoop", version="0.1.0", dependencies=[dict(id="BaseLib")])
            ),
        ),
    ]:
        (tmp_path / name).write_text(data)
    out = tmp_path / "release"
    import os

    subprocess.run(
        [
            "bash",
            root / "scripts/build_release.sh",
            "--dll",
            tmp_path / "SpireCoop.dll",
            "--manifest",
            tmp_path / "SpireCoop.json",
            "--conf-template",
            tmp_path / "SpireCoop.conf.template",
            "--out-dir",
            out,
            "--checkpoint",
            source,
        ],
        check=True,
        env=dict(os.environ, PYTHON=sys.executable),
    )
    with zipfile.ZipFile(out / "SpireCoop-v0.1.1.zip") as package:
        assert not any(p.endswith(".pt") for p in package.namelist())
    with zipfile.ZipFile(out / "SpireCoop-Launcher.zip") as lpkg:
        names = set(lpkg.namelist())
        assert "SpireCoop-Launcher/src/spire/proto.py" in names
        assert "SpireCoop-Launcher/src/spire_coop/mod_bridge/pck_localization.py" in names
    assert (
        json.loads((out / "manifest.json").read_text())["sha256"]
        == hashlib.sha256((out / launcher.MODEL).read_bytes()).hexdigest()
    )
    for line in (out / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha


def test_cache(tmp_path):
    source = tmp_path / "source.pt"
    source.write_bytes(b"weights")
    cache = tmp_path / "cache"
    manifest = dict(url=source.as_uri(), sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        launcher.resolve_model(manifest, cache)
    assert not list(cache.iterdir())
    manifest["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    path = launcher.resolve_model(manifest, cache)
    assert launcher.resolve_model(manifest, cache, offline=True) == path
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        launcher.resolve_model(manifest, cache, offline=True)


def test_http_download(tmp_path):
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    data = b"test model"
    (tmp_path / launcher.MODEL).write_bytes(data)
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    ) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/{launcher.MODEL}"
            model = launcher.resolve_model(
                dict(url=url, sha256=hashlib.sha256(data).hexdigest()), tmp_path / "cache"
            )
            assert model.read_bytes() == data
        finally:
            server.shutdown()
            worker.join()


def test_vocab_seed_alignment_and_hot_reexport_wait(tmp_path):
    from threading import Thread
    import time

    seed = {
        "schema": 1,
        "game_version": "v0.115.0",
        "sts2_sha256": "",
        "vocab_version": 5,
        "categories": {
            "card": {"entries": ["<PAD>", "<UNK>", "ZAP", "OPTIMISM"], "retired": []},
        },
    }
    seed_path = tmp_path / "vocab_seed.json"
    seed_path.write_text(json.dumps(seed), encoding="utf-8")

    # 1. Missing vocab/catalog
    ok, reason = launcher.check_vocab_aligned_with_seed(tmp_path, seed_path)
    assert not ok and reason == "missing"

    # 2. Unseeded BuildFresh alphabetical vocab -> detected as misaligned
    unseeded = {
        "schema": 1,
        "game_version": "v0.115.0",
        "sts2_sha256": "abc",
        "vocab_version": 1,
        "categories": {
            "card": {"entries": ["<PAD>", "<UNK>", "OPTIMISM", "ZAP"], "retired": []},
        },
    }
    (tmp_path / "vocab.json").write_text(json.dumps(unseeded), encoding="utf-8")
    (tmp_path / "catalog.json").write_text(json.dumps({"categories": {}}), encoding="utf-8")
    ok, reason = launcher.check_vocab_aligned_with_seed(tmp_path, seed_path)
    assert not ok and "ID mismatch" in reason

    # 3. Simulated running game hot-re-exporting aligned catalog.json + vocab.json
    aligned = {
        "schema": 1,
        "game_version": "v0.115.0",
        "sts2_sha256": "abc",
        "vocab_version": 6,
        "categories": {
            "card": {"entries": ["<PAD>", "<UNK>", "ZAP", "OPTIMISM", "NEW_CARD"], "retired": []},
        },
    }
    raw_c = json.dumps(aligned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    aligned_hash = int.from_bytes(hashlib.sha256(raw_c).digest()[:4], "little", signed=True)

    def _simulate_game_reexport():
        time.sleep(0.3)
        (tmp_path / "catalog.json").write_text(
            json.dumps({"vocab_hash": aligned_hash, "categories": {}}), encoding="utf-8"
        )
        (tmp_path / "vocab.json").write_text(json.dumps(aligned), encoding="utf-8")

    t = Thread(target=_simulate_game_reexport)
    t.start()
    try:
        ok, reason = launcher.wait_for_aligned_vocab(tmp_path, seed_path, timeout_s=3.0)
        assert ok and reason == "ok"
    finally:
        t.join()


def test_clean_mech_prefers_english_localization_over_chinese_catalog(tmp_path, monkeypatch):
    from spire.synth import make_synthetic_vocab
    from spire.tactical_mech import _LOC_CACHE
    from spire.tokenize import Tokenizer
    from spire.vocab import Catalog, Vocab, make_synthetic_catalog
    from spire_coop.models.clean_mech import (
        CleanGeneralMech,
        parse_clean_card_mech,
        parse_clean_relic_mech,
    )
    from spire_coop.models.solo_student import make_student_tokenizer_config

    vocab = Vocab(make_synthetic_vocab())
    base_cat_raw = make_synthetic_catalog(vocab)

    # Pick one real card and one real relic slot to verify Chinese catalog text vs English loc override
    card_id = 2
    card_name = vocab["card"].entries[card_id]
    relic_id = 2
    relic_name = vocab["relic"].entries[relic_id]
    en_card_txt = "Whenever you Exhaust a card, add a Shiv into your hand and apply Poison."
    zh_card_txt = "每当你消耗一张牌时，将一张小刀加入手牌并施加中毒。"
    en_relic_txt = "Block is not removed at the start of your turn. Every 3rd attack deals double damage."
    zh_relic_txt = "回合开始时格挡不再消失。每打出 3 张攻击牌造成双倍伤害。"

    en_cat_raw = json.loads(json.dumps(base_cat_raw))
    en_cat_raw["categories"]["card"][str(card_id)][0]["text"] = en_card_txt
    en_cat_raw["categories"]["relic"][str(relic_id)]["text"] = en_relic_txt

    zh_cat_raw = json.loads(json.dumps(base_cat_raw))
    zh_cat_raw["categories"]["card"][str(card_id)][0]["text"] = zh_card_txt
    zh_cat_raw["categories"]["relic"][str(relic_id)]["text"] = zh_relic_txt

    # Without English localization, Chinese catalog text loses the English keyword signals
    assert parse_clean_card_mech(en_cat_raw["categories"]["card"][str(card_id)][0]).sum() > (
        parse_clean_card_mech(zh_cat_raw["categories"]["card"][str(card_id)][0]).sum()
    )
    en_rv, en_rth = parse_clean_relic_mech(en_cat_raw["categories"]["relic"][str(relic_id)])
    zh_rv, zh_rth = parse_clean_relic_mech(zh_cat_raw["categories"]["relic"][str(relic_id)])
    assert en_rv.sum() > zh_rv.sum() and en_rth == 3 and zh_rth == 0

    # With fair-localization-eng.json present, CleanGeneralMech produces identical features for Chinese catalog.json
    loc_file = tmp_path / "fair-localization-eng.json"
    loc_file.write_text(
        json.dumps(
            {
                "version": "v0.115.0",
                "language": "eng",
                "tables": {
                    "cards": {f"{card_name}.description": en_card_txt},
                    "relics": {f"{relic_name}.description": en_relic_txt},
                },
            }
        ),
        encoding="utf-8",
    )
    _LOC_CACHE.clear()
    monkeypatch.setenv("SPIREHOST_LOCALIZATION", str(loc_file))
    tok = Tokenizer(vocab, make_student_tokenizer_config())
    mech_en = CleanGeneralMech(tok.layout, Catalog(en_cat_raw, vocab), d_model=64)
    mech_zh = CleanGeneralMech(tok.layout, Catalog(zh_cat_raw, vocab), d_model=64)
    assert torch.equal(mech_en.card_mech[card_id], mech_zh.card_mech[card_id])
    assert torch.equal(mech_en.relic_mech[relic_id], mech_zh.relic_mech[relic_id])
    assert int(mech_en.relic_thresh[relic_id]) == int(mech_zh.relic_thresh[relic_id]) == 3
    _LOC_CACHE.clear()
