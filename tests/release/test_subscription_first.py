"""Installation after Steam has already produced its unseeded export."""
import hashlib
import json
from pathlib import Path
import socket
import sys
from threading import Thread

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import bundle_setup as setup
import spirecoop_launcher as launcher
from spire_coop.mod_bridge.protocol import WireMessageType, encode_message


def test_subscription_first_backup_and_compatible_reinstall(tmp_path, monkeypatch):
    tables = tmp_path / "vocab"
    tables.mkdir()
    vocab = tables / "vocab.json"
    catalog = tables / "catalog.json"
    seed = tables / "vocab_seed.json"
    loc = tables / "fair-localization-eng.json"
    loc.write_bytes(b"original")
    entries = ["<PAD>", "<UNK>", "DEPRECATED_ACT", "GLORY", "HIVE", "OVERGROWTH", "UNDERDOCKS"]
    def write(path, acts):
        obj = dict(categories=dict(act={"entries": acts}))
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
        path.write_bytes(raw)
        return int.from_bytes(hashlib.sha256(raw).digest()[:4], "little", signed=True)
    write(seed, entries)
    monkeypatch.setattr(setup, "write_vocab_seed_from_checkpoint", lambda *_: seed)
    old = write(vocab, entries[:6] + ["THE_ENDING", "UNDERDOCKS"])
    catalog.write_text(json.dumps(dict(vocab_hash=old)))
    ok, reason = launcher.check_vocab_aligned_with_seed(tables, seed)
    assert not ok and "index 6" in reason
    setup.prepare_game_tables(tmp_path, None)
    backup, = tables.glob("backup-*")
    assert {p.name for p in backup.iterdir()} == {"vocab.json", "catalog.json"}
    assert not vocab.exists() and not catalog.exists()
    assert seed.exists() and loc.read_bytes() == b"original"
    new = write(vocab, entries + ["THE_ENDING"])
    catalog.write_text(json.dumps(dict(vocab_hash=new)))
    setup.prepare_game_tables(tmp_path, None)
    assert launcher.check_vocab_aligned_with_seed(tables, seed)[0]
    assert list(tables.glob("backup-*")) == [backup]
    for bad in ("[]", "{}", '{"vocab_hash":false}', '{"vocab_hash":475136166}'):
        catalog.write_text(bad)
        assert not launcher.check_vocab_aligned_with_seed(tables, seed)[0]
    catalog.write_text(json.dumps(dict(vocab_hash=new)))
    seed.write_bytes(b"broken")
    assert not launcher.check_vocab_aligned_with_seed(tables, seed)[0]


@pytest.mark.parametrize("valid", [False, True])
def test_service_checks_pong(valid):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        def respond():
            with listener.accept()[0] as conn:
                data = conn.makefile("rb")
                length = int.from_bytes(data.read(4), "little")
                ping = data.read(length)
                metadata = json.loads(ping[8:])
                conn.sendall(encode_message(WireMessageType.PONG, metadata) if valid else b"not AI")
        worker = Thread(target=respond, daemon=True)
        worker.start()
        if valid:
            assert launcher._is_port_listening(port)
        else:
            with pytest.raises(RuntimeError):
                launcher._is_port_listening(port)
        worker.join(3)
        assert not worker.is_alive()
