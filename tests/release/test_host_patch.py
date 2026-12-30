from types import SimpleNamespace
import hashlib
import json

import pytest

from spire_coop.mod_bridge import mod_installer as installer


def test_host_patch_is_local_and_idempotent(tmp_path, monkeypatch):
    app = tmp_path / "app"
    host = app / "host"
    host.mkdir(parents=True)
    manifest = {"version": "0.1.5"}
    for suffix, data in (("json", json.dumps({"id": "SpireCoopHost", "version": "0.1.5"}).encode()),
                         ("dll", b"host")):
        (host / f"SpireCoopHost.{suffix}").write_bytes(data)
        manifest[f"host_{suffix}_sha256"] = hashlib.sha256(data).hexdigest()
    status = SimpleNamespace(spirecoop_local=None, spirecoop_workshop=None, mods_dir=tmp_path / "mods")
    monkeypatch.setattr(installer, "inspect_mod_install", lambda path: status)
    assert not installer.install_host_addon(app, manifest)
    assert not status.mods_dir.exists()
    status.spirecoop_workshop = tmp_path / "workshop"
    status.spirecoop_workshop.mkdir()
    status.spirecoop_local = tmp_path / "local"
    with pytest.raises(RuntimeError, match="Duplicate"):
        installer.install_host_addon(app, manifest)
    status.spirecoop_local = None
    with pytest.raises(ValueError, match="checksum"):
        installer.install_host_addon(app, dict(manifest, host_json_sha256="bad"))
    assert not status.mods_dir.exists()
    assert installer.install_host_addon(app, manifest)
    target = status.mods_dir / "SpireCoopHost/SpireCoopHost.dll"
    assert target.read_bytes() == b"host"
    installed_time = target.stat().st_mtime_ns
    assert installer.install_host_addon(app, manifest)
    assert target.stat().st_mtime_ns == installed_time
    assert not list(status.spirecoop_workshop.iterdir())
    assert not (status.mods_dir / "SpireCoop").exists()



def test_wc580_bundled_registry_is_scoped():
    from spire_coop.models.wc580 import with_training_registry

    actor = dict(format="team_global_b2/1", vocab_hash=946162464, state_dict={"boss_features.weight": None})
    assert with_training_registry(actor)["vocab_registry"]
    for other in [dict(actor, vocab_hash=1), dict(actor, state_dict={}), dict(actor, vocab_registry={"a": 1})]:
        assert with_training_registry(other) is other
