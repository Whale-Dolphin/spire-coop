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
