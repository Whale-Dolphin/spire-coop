import json
from types import SimpleNamespace

import numpy as np
import pytest

from spire_coop.evaluation import global_eval as ev


@pytest.mark.parametrize("threads", [1, 2])
def test_refill_preserves_slot_and_policy_replies(monkeypatch, tmp_path, threads):
    batches = []
    closed = []

    class Vocab(dict):
        game_version = "test"
        hash = 1

    class Policy:
        vocab = Vocab(rest_option=SimpleNamespace(index={}))

        def rank(self, frames):
            batches.append([frame.idx for frame in frames])
            return np.log([[0.25, 0.75]] * len(frames))

    def game(arm, ep, seats, policy, driver, *rest):
        for _ in range([1, 3, 0, 2][ep["idx"]]):
            probs = yield SimpleNamespace(idx=ep["idx"], sample=SimpleNamespace(n_actions=2))
            np.testing.assert_allclose(probs, [0.25, 0.75])
        return dict(ep, arm=arm, outcome="win", slot=driver)

    monkeypatch.setattr(ev, "GlobalPolicy", lambda *a, **kw: Policy())
    monkeypatch.setattr(ev, "Catalog", SimpleNamespace(load=lambda *a: Vocab()))
    for name in ("_load_mp_only_card_ids", "build_mp_coop_catalog", "load_card_target_types"):
        monkeypatch.setattr(ev, name, lambda *a: None)
    monkeypatch.setattr(
        ev, "HostProcess", lambda cfg: SimpleNamespace(name=cfg.name, close=lambda: closed.append(cfg.name))
    )
    monkeypatch.setattr(ev, "MultiplayerEnv", lambda host, *a, **kw: host.name)
    monkeypatch.setattr(ev, "JointCombatDriver", lambda name: name)
    monkeypatch.setattr(ev, "play", game)
    ck = tmp_path / "weights"
    ck.write_bytes(b"model")
    args = [
        "--host-threads",
        str(threads),
        "--ckpt",
        str(ck),
        "--games",
        "4",
        "--seats",
        "4",
        "--batch-size",
        "2",
        "--refill",
        "--out-dir",
    ]
    out = tmp_path / "first"
    ev.main([*args, str(out)])
    assert batches == [[0, 1], [3, 1], [3, 1]]
    assert len(closed) == 2
    rows = list(map(json.loads, (out / "games_s4.jsonl").read_text().splitlines()))
    assert [r["idx"] for r in rows] == [0, 1, 2, 3]
    assert rows[0]["slot"] == rows[2]["slot"] == rows[3]["slot"]
    with pytest.raises(ValueError, match="checkpoint"):
        ev.main([*args, str(tmp_path / "mixed"), "--resume-from", str(out), "--bf16"])
    lane = out / "lane-0.jsonl"
    lane.write_text(json.dumps(rows[1]) + "\n" + '{"idx":')
    batches.clear()
    resumed = tmp_path / "second"
    ev.main([*args, str(resumed), "--resume-from", str(out)])
    assert all(1 not in batch for batch in batches)
    assert json.loads((resumed / "summary_s4.json").read_text())["resumed"] == 1
    with lane.open("w") as f:
        for _ in range(2):
            print(json.dumps(rows[1]), file=f)
    with pytest.raises(ValueError, match="duplicate"):
        ev.main([*args, str(tmp_path / "duplicate"), "--resume-from", str(out)])
    ck.write_bytes(b"other")
    with pytest.raises(ValueError, match="checkpoint"):
        ev.main([*args, str(tmp_path / "third"), "--resume-from", str(out)])


def test_pipeline_overlaps_host_steps_and_drains_short_group():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    other_host_started = Event()
    first_forward_done = Event()
    batches = []

    def game(idx, turns):
        for i in range(turns):
            if idx == 2 and i == 0:
                other_host_started.set()
                assert first_forward_done.wait(timeout=5)
            reply = yield SimpleNamespace(idx=idx, sample=SimpleNamespace(n_actions=2))
            assert reply.argmax() == idx % 2
        return idx

    class Policy:
        def rank(self, frames):
            batches.append([frame.idx for frame in frames])
            assert other_host_started.wait(timeout=5)
            first_forward_done.set()
            return np.array([[0.0, -1.0] if f.idx % 2 == 0 else [-1.0, 0.0] for f in frames])

    with ThreadPoolExecutor(1) as pool:
        records = list(ev._roll(Policy(), [game(0, 1), game(1, 1), game(2, 3)], lambda _: None, pool, 2))
    assert batches == [[0, 1], [2], [2], [2]]
    assert records == [0, 1, 2]
