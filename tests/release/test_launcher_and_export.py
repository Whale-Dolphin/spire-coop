import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import Mock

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
    with zipfile.ZipFile(out / "SpireCoop-v0.1.6.zip") as package:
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


def test_windows_powershell_manifest_and_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "app_data_root", lambda: tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sha256": "a" * 64}), encoding="utf-8-sig")
    assert launcher._load_local_manifest(manifest)["sha256"] == "a" * 64
    marker = tmp_path / "installed.json"
    marker.write_text('{"protocol_registered":true}', encoding="utf-8-sig")
    launcher.write_installed_marker(version="0.1.2", port=19042, device_hint="auto")
    assert json.loads(marker.read_text(encoding="utf-8"))["protocol_registered"] is True


def test_background_launcher_handoff(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "app_data_root", lambda: tmp_path)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

    def start(cmd, **opts):
        assert "--background" not in cmd
        assert cmd.count("--auto-wake") == 1
        assert "--install-mod" in cmd
        assert opts["cwd"] == tmp_path
        assert opts["stdin"] == subprocess.DEVNULL
        assert opts["stdout"].name == str(tmp_path / "launcher.log")
        assert opts["stderr"] == subprocess.STDOUT
        assert opts["creationflags"] == subprocess.CREATE_NO_WINDOW
        Path(opts["env"]["SPIRECOOP_STARTUP_MARKER"]).touch()
        return Mock(poll=Mock(return_value=None))

    monkeypatch.setattr(subprocess, "Popen", start)
    assert launcher._start_background(["--background", "--install-mod", "--auto-wake"]) == 0
    # A failed child must leave the batch error path active.
    failed = Mock(returncode=2, poll=Mock(return_value=2))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: failed)
    assert launcher._start_background(["--background"]) == 2


def test_waiting_for_game_releases_installer(tmp_path, monkeypatch):
    marker = tmp_path / "ready"
    monkeypatch.setenv("SPIRECOOP_STARTUP_MARKER", str(marker))
    monkeypatch.setattr(launcher.time, "sleep", lambda _: None)
    checks = iter([(False, "missing"), (True, "ok")])
    monkeypatch.setattr(launcher, "check_vocab_aligned_with_seed", lambda *a: next(checks))
    assert launcher.wait_for_aligned_vocab(
        tmp_path, None, wait_when_missing=True, on_waiting=launcher._signal_startup
    ) == (True, "ok")
    assert marker.exists()
    launcher._signal_startup()  # Listening after the installer has already exited.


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


def test_app_layer_auto_update_and_sha_verification(tmp_path):
    # Build a valid Layer 3 spirecoop-app.zip
    app_zip = tmp_path / "spirecoop-app.zip"
    with zipfile.ZipFile(app_zip, "w") as zf:
        zf.writestr("spirecoop_launcher.py", "# v0.1.2 launcher\n")
        zf.writestr("src/spire_coop/__init__.py", '__version__ = "0.1.2"\n')
    app_sha = hashlib.sha256(app_zip.read_bytes()).hexdigest()

    target_dir = tmp_path / "app"
    target_dir.mkdir()
    (target_dir / "spirecoop_launcher.py").write_text("# v0.1.1 launcher\n", encoding="utf-8")

    local_manifest = {"app_version": "0.1.1", "app_sha256": "1" * 64}
    remote_manifest = {
        "app_version": "0.1.2",
        "app_url": app_zip.as_uri(),
        "app_sha256": app_sha,
    }

    # 1. Tampered SHA-256 must fail and leave existing app untouched
    bad_manifest = dict(remote_manifest, app_sha256="f" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        launcher.update_app_layer(local_manifest, bad_manifest, target_dir)
    assert (target_dir / "spirecoop_launcher.py").read_text(encoding="utf-8") == "# v0.1.1 launcher\n"

    # 2. Valid SHA-256 performs atomic swap and writes manifest.json
    new_entry = launcher.update_app_layer(local_manifest, remote_manifest, target_dir)
    assert new_entry == target_dir / "spirecoop_launcher.py"
    assert new_entry.read_text(encoding="utf-8") == "# v0.1.2 launcher\n"
    assert (target_dir / "src/spire_coop/__init__.py").read_text(encoding="utf-8") == '__version__ = "0.1.2"\n'
    saved = json.loads((target_dir / "manifest.json").read_text(encoding="utf-8"))
    assert saved["app_sha256"] == app_sha

    # 3. Same SHA-256 on next run is a no-op
    assert launcher.update_app_layer(saved, remote_manifest, target_dir) is None


def test_prune_old_models(tmp_path):
    import os

    d_keep = "a" * 64
    d_recent = "b" * 64
    d_old = "c" * 64
    f_keep = tmp_path / f"{d_keep}.pt"
    f_recent = tmp_path / f"{d_recent}.pt"
    f_old = tmp_path / f"{d_old}.pt"
    f_other = tmp_path / "custom.pt"
    for f in (f_keep, f_recent, f_old, f_other):
        f.write_bytes(b"pt")
    os.utime(f_old, (1000, 1000))
    os.utime(f_recent, (2000, 2000))
    os.utime(f_keep, (3000, 3000))

    removed = launcher.prune_old_models(tmp_path, d_keep, keep_extra=1)
    assert removed == [f_old]
    assert f_keep.is_file() and f_recent.is_file() and f_other.is_file() and not f_old.exists()


def test_mod_installer_workshop_precedence_updates_and_zipslip(tmp_path):
    from spire_coop.mod_bridge import mod_installer as mi

    # ZipSlip & symlink rejection
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    with pytest.raises(ValueError, match="Unsafe archive"):
        mi.safe_extract_zip(bad_zip, tmp_path / "extract_bad")

    sym_zip = tmp_path / "sym.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("link.txt")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        mi.safe_extract_zip(sym_zip, tmp_path / "extract_sym")

    # Fake Steam layout with game + workshop
    steamapps = tmp_path / "steamapps"
    game_dir = steamapps / "common" / "Slay the Spire 2"
    game_dir.mkdir(parents=True)
    (game_dir / "SlayTheSpire2.pck").write_bytes(b"GDPC")
    ws_root = steamapps / "workshop" / "content" / "2868840"
    (ws_root / mi.BASELIB_WORKSHOP_ID).mkdir(parents=True)

    # Build a valid mod zip (v0.1.2)
    mod_zip = tmp_path / "SpireCoop-v0.1.2.zip"
    with zipfile.ZipFile(mod_zip, "w") as zf:
        zf.writestr("SpireCoop.dll", "dll-v0.1.2")
        zf.writestr("SpireCoop.json", json.dumps({"id": "SpireCoop", "version": "0.1.2"}))
    manifest = {
        "mod_version": "0.1.2",
        "mod_url": mod_zip.as_uri(),
        "mod_sha256": hashlib.sha256(mod_zip.read_bytes()).hexdigest(),
    }

    # 1. Not installed + auto_install=False -> skipped
    logs: list[str] = []
    assert (
        mi.ensure_mod_installed_or_updated(
            manifest, explicit_game_dir=game_dir, auto_install=False, log=logs.append
        )
        == "skipped_not_installed"
    )

    # 2. Not installed + auto_install=True -> installed locally
    assert (
        mi.ensure_mod_installed_or_updated(
            manifest, explicit_game_dir=game_dir, auto_install=True, log=logs.append
        )
        == "installed"
    )
    local_mod = game_dir / "mods" / "SpireCoop"
    assert (local_mod / "SpireCoop.dll").read_text(encoding="utf-8") == "dll-v0.1.2"

    # 3. Already at v0.1.2 -> up_to_date
    assert (
        mi.ensure_mod_installed_or_updated(
            manifest, explicit_game_dir=game_dir, auto_install=True, log=logs.append
        )
        == "up_to_date"
    )

    # Only an explicit reinstall from a verified bundle refreshes a same-version DLL.
    dll = local_mod / "SpireCoop.dll"
    dll.write_bytes(b"previous build")
    assert mi.ensure_mod_installed_or_updated(manifest, explicit_game_dir=game_dir) == "up_to_date"
    assert dll.read_bytes() == b"previous build"
    assert mi.ensure_mod_installed_or_updated(manifest, explicit_game_dir=game_dir, auto_install=True) == "updated"
    assert dll.read_bytes() == b"dll-v0.1.2"

    # 4. Downgrade local manifest to v0.1.1 -> auto-updated to v0.1.2
    (local_mod / "SpireCoop.json").write_text(json.dumps({"id": "SpireCoop", "version": "0.1.1"}), encoding="utf-8")
    (local_mod / "SpireCoop.dll").write_text("dll-v0.1.1", encoding="utf-8")
    assert (
        mi.ensure_mod_installed_or_updated(
            manifest, explicit_game_dir=game_dir, auto_install=False, log=logs.append
        )
        == "updated"
    )
    assert (local_mod / "SpireCoop.dll").read_text(encoding="utf-8") == "dll-v0.1.2"

    # 5. Steam Workshop subscription present -> always returns "workshop" & warns if local duplicate exists
    ws_sc = ws_root / "9999999999"
    ws_sc.mkdir(parents=True)
    (ws_sc / "SpireCoop.json").write_text(json.dumps({"id": "SpireCoop", "version": "0.1.1"}), encoding="utf-8")
    logs.clear()
    assert (
        mi.ensure_mod_installed_or_updated(
            manifest, explicit_game_dir=game_dir, auto_install=True, log=logs.append
        )
        == "workshop"
    )
    assert any("Both Steam Workshop" in line for line in logs)


@pytest.mark.parametrize("platform,expected", [("win32", "Windows-x64"), ("darwin", "Mac-arm64")])
def test_platform_update_url(monkeypatch, platform, expected):
    import io
    config = json.loads((Path(__file__).resolve().parents[2] / "configs/release.json").read_bytes())
    monkeypatch.setattr(sys, "platform", platform)
    remote = launcher.fetch_remote_manifest("manifest", fetcher=lambda *a, **kw: io.BytesIO(json.dumps(config).encode()))
    key = "mac_app" if platform == "darwin" else "app"
    assert remote["app_url"].endswith(f"/SpireCoop-Workshop-{expected}.zip")
    assert remote["app_sha256"] == config[key + "_sha256"]
    assert config["mac_app_sha256"] != config["app_sha256"]


def test_auto_wake_keeps_initial_grace_and_shortens_idle_after_handshake():
    from spire_coop.mod_bridge.server import MultiplayerInferenceServer
    server = object.__new__(MultiplayerInferenceServer)
    server._had_client = False
    assert server.idle_limit(300, 5) == 300
    server._had_client = True
    assert server.idle_limit(300, 5) == 5
    assert server.idle_limit(300, 0) == 300
    assert server.idle_limit(3, 5) == 3


@pytest.mark.parametrize("args,expected", [(["--auto-wake"], False), ([], False), (["--check-updates"], True)])
def test_bundled_start_needs_no_remote_manifest(tmp_path, monkeypatch, args, expected):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"version":"0.1.6","runtime_sha256":"verified"}')
    probe = Mock(return_value=None)
    monkeypatch.setattr(launcher, "app_data_root", lambda: tmp_path)
    monkeypatch.setattr(launcher, "_is_port_listening", lambda *a: False)
    monkeypatch.setattr(launcher, "fetch_remote_manifest", probe)
    run = Mock(return_value=0)
    monkeypatch.setattr(launcher, "_run_service", run)
    assert launcher.main(["--manifest", str(manifest), *args]) == 0
    assert probe.called is expected
    assert run.call_args.args[0].offline is not expected
