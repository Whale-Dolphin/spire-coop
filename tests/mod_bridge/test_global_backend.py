"""`team_global_b2/1` backend: seat filtering, team-order WAIT, logit cache, loading, server wiring.

Real-weight tests are opt-in (checkpoints never live in this repo):
  SPIRE_GLOBAL_B2_CKPTS  os.pathsep-separated `team_global_b2/1` .pt files (e.g. final.pt, ema_final.pt)
  SPIRE_TEAM_FRAMES      .npz of raw v0.115 multi-seat SPOB frames (uint8 arrays)
  SPIRE_VOCAB            v0.115 vocab.json (catalog.json next to it)
  SPIRE_MP_CKPT          M1 `mp_spire_student/1` checkpoint (zero-regression check)
"""
from __future__ import annotations

import asyncio
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.proto import parse_frame
from spire.schema import ActionCol, G, Kind, Verb
from spire.synth import FakeHost, make_synthetic_vocab
from spire.tokenize import Tokenizer
from spire.vocab import Vocab

from spire_coop.mod_bridge.device import InferenceDevice
from spire_coop.mod_bridge.global_backend import GlobalB2PolicyBackend, _check_global_checkpoint, frame_cache_key
from spire_coop.mod_bridge.perspective import filter_spob_actions_for_seat
from spire_coop.mod_bridge.protocol import WireMessageType, encode_message, read_envelope
from spire_coop.mod_bridge.server import HandshakeExpectation, MultiplayerInferenceServer
from spire_coop.models.solo_student import make_student_tokenizer_config

CPU = InferenceDevice("cpu", "fp32", 1)


class _StubNet:
    """Stands in for SpireToE2EStudent.policy: fixed per-row logits, -inf off act_mask."""

    def __init__(self) -> None:
        self.row_logits: np.ndarray = np.zeros(0)
        self.calls = 0

    def policy(self, batch, *, bf16=None):
        self.calls += 1
        mask = batch["act_mask"]
        z = torch.full(mask.shape, -1.0)
        n = min(len(self.row_logits), mask.shape[1])
        z[0, :n] = torch.from_numpy(self.row_logits[:n].astype(np.float32))
        return z.masked_fill(~mask, float("-inf"))


@pytest.fixture(scope="module")
def synth():
    vocab = Vocab(make_synthetic_vocab())
    tok = Tokenizer(vocab, make_student_tokenizer_config())
    host = FakeHost(vocab, seed=11)
    frame = host.reset(seed=601, characters=(1, 2, 1), ascension=0, flags=15131)
    rng = np.random.default_rng(5)
    for _ in range(200):
        if frame.is_obs and int(frame.kind) == int(Kind.COMBAT):
            seats = set(frame.actions[:, int(ActionCol.SEAT)].tolist())
            if {0, 1, 2} <= seats:
                break
        frame = host.step(int(rng.integers(0, frame.n_actions))) if frame.n_actions else host.reset(seed=602)
    assert {0, 1, 2} <= set(frame.actions[:, int(ActionCol.SEAT)].tolist())
    return vocab, tok, bytes(frame.payload)


def _backend(tok, vocab, **kw) -> tuple[GlobalB2PolicyBackend, _StubNet]:
    net = _StubNet()
    be = GlobalB2PolicyBackend(net, tok, device=CPU, vocab_hash=int(vocab.hash), catalog_hash=0,
                               team_features=True, **kw)
    return be, net


def _with_acting(spob: bytes, seat: int) -> bytes:
    buf = bytearray(spob)
    struct.pack_into("<i", buf, (16 + int(G.ACTING_SEAT)) * 4, seat)
    return bytes(buf)


def _rows(spob: bytes):
    f = parse_frame(spob)
    return f.actions[:, int(ActionCol.SEAT)].tolist(), f.actions[:, int(ActionCol.VERB)].tolist()


def _infer(be, spob, seat, **kw):
    args = dict(allow_wait=False, comm_mode=False, teammate_comm=[])
    args.update(kw)
    return be.infer(spob, seat=seat, **args)


def _logits_favoring(owners, verbs, seat, *, end_turn=False):
    z = np.zeros(len(owners))
    for i, (o, v) in enumerate(zip(owners, verbs)):
        if o == seat and (v == int(Verb.END_TURN)) == end_turn:
            z[i] = 5.0
            break
    else:
        raise AssertionError("no matching row")
    return z


def test_single_seat_frame_picks_own_rows(synth) -> None:
    vocab, tok, raw = synth
    be, net = _backend(tok, vocab)
    single, kept = filter_spob_actions_for_seat(raw, 2)
    net.row_logits = np.arange(len(kept), dtype=np.float64)
    out = _infer(be, single, 2, allow_wait=True)
    assert not out.is_wait and out.action_index == len(kept) - 1
    assert len(out.probs) == len(kept) + 1 and out.probs[-1] == 0.0
    assert np.isclose(sum(out.probs), 1.0, atol=1e-5)
    assert out.extras is None


def test_global_frame_waits_for_human_best_action(synth) -> None:
    vocab, tok, raw = synth
    be, net = _backend(tok, vocab)
    spob = _with_acting(raw, 2)
    owners, verbs = _rows(spob)
    net.row_logits = _logits_favoring(owners, verbs, 0)
    out = _infer(be, spob, 2, allow_wait=True, global_actions=True, human_seats=frozenset({0, 1}))
    assert out.is_wait and out.action_index == -1
    assert out.extras["wait_for"]["seat"] == 0 and out.extras["wait_for"]["is_human"] is True
    assert owners[out.extras["wait_for"]["action_index"]] == 0
    assert len(out.probs) == len(owners) + 1
    assert all(e["action_index"] == -1 or owners[e["action_index"]] == 2 for e in out.top_k)


def test_global_frame_wait_guards_fall_back_to_own_best(synth) -> None:
    vocab, tok, raw = synth
    spob = _with_acting(raw, 2)
    owners, verbs = _rows(spob)
    be, net = _backend(tok, vocab)
    net.row_logits = _logits_favoring(owners, verbs, 0)
    for kw in (
        dict(allow_wait=False),  # mod did not offer WAIT
        dict(allow_wait=True, wait_streak=64, max_wait_streak=64),  # deadlock guard
        dict(allow_wait=True, mode="advisor"),  # advisor never waits
    ):
        be.reset_episode()
        out = _infer(be, spob, 2, global_actions=True, human_seats=frozenset({0}), **kw)
        assert not out.is_wait and owners[out.action_index] == 2, kw
    # Best team action is the human's END_TURN -> no point waiting.
    be.reset_episode()
    net.row_logits = _logits_favoring(owners, verbs, 0, end_turn=True)
    out = _infer(be, spob, 2, allow_wait=True, global_actions=True, human_seats=frozenset({0}))
    assert not out.is_wait and owners[out.action_index] == 2
    # WAIT disabled on the backend (--no-global-wait).
    be2, net2 = _backend(tok, vocab, enable_wait=False)
    net2.row_logits = _logits_favoring(owners, verbs, 0)
    out2 = _infer(be2, spob, 2, allow_wait=True, global_actions=True, human_seats=frozenset({0}))
    assert not out2.is_wait and owners[out2.action_index] == 2


def test_global_frame_own_best_and_logit_cache_across_seats(synth) -> None:
    vocab, tok, raw = synth
    be, net = _backend(tok, vocab)
    owners, verbs = _rows(raw)
    net.row_logits = _logits_favoring(owners, verbs, 1)
    out1 = _infer(be, _with_acting(raw, 1), 1, allow_wait=True, global_actions=True)
    assert not out1.is_wait and owners[out1.action_index] == 1
    assert out1.extras["team_best"]["seat"] == 1
    # Same board, other AI seat: forward reused (frame signature ignores ACTING_SEAT / volatile header).
    out2 = _infer(be, _with_acting(raw, 2), 2, allow_wait=True, global_actions=True)
    assert net.calls == 1 and be.cache_hits == 1
    assert out2.is_wait and out2.extras["wait_for"]["seat"] == 1 and out2.extras["wait_for"]["is_human"] is False
    assert frame_cache_key(_with_acting(raw, 1)) == frame_cache_key(_with_acting(raw, 2))
    be.reset_episode()
    _infer(be, _with_acting(raw, 2), 2, global_actions=True)
    assert net.calls == 2


def test_rejects_ego_frames_and_bad_checkpoints(synth) -> None:
    vocab, tok, raw = synth
    be, _ = _backend(tok, vocab)
    single, _ = filter_spob_actions_for_seat(raw, 2)
    with pytest.raises(ValueError, match="absolute-seat"):
        _infer(be, single, 2, frame_is_ego=True)
    with pytest.raises(ValueError, match="team_global_b2"):
        _check_global_checkpoint({"format": "mp_spire_student/1", "state_dict": {}}, 1, allow_compat_vocab=False)
    with pytest.raises(ValueError, match="allow-compat-vocab"):
        _check_global_checkpoint({"format": "team_global_b2/1", "state_dict": {}, "vocab_hash": 2}, 1,
                                 allow_compat_vocab=False)
    with pytest.raises(ValueError, match="vocab_registry"):
        _check_global_checkpoint({"format": "team_global_b2/1", "state_dict": {}, "vocab_hash": 2}, 1,
                                 allow_compat_vocab=True)
    with pytest.raises(ValueError, match="team_features=True"):
        _check_global_checkpoint({"format": "team_global_b2/1", "state_dict": {"a": 1}, "team_features": True}, 1,
                                 allow_compat_vocab=False)


def test_directml_runtime_failure_retries_once_on_cpu(synth) -> None:
    vocab, tok, raw = synth
    be, net = _backend(tok, vocab)
    be.device = "dml-hybrid"
    net.external_trunk = object()
    cpu_policy = net.policy

    def policy(batch, *, bf16):
        if net.external_trunk is not None:
            raise RuntimeError("simulated device failure")
        return cpu_policy(batch, bf16=bf16)

    net.policy = policy
    result = _infer(be, raw, 0, global_actions=True)
    assert result.action_index >= 0 and be.device == "cpu" and net.calls == 1
    assert net.external_trunk is None


def test_optional_team_win(synth) -> None:
    from unittest.mock import Mock
    from spire_coop.mod_bridge.server import _TeamWinSession

    factory = Mock()
    factory.return_value.predict.return_value = 0.75
    win = _TeamWinSession(factory, print)

    class Writer:
        def __init__(self):
            self.reader = asyncio.StreamReader()

        def write(self, data):
            self.reader.feed_data(data)

        async def drain(self):
            pass

    async def go():
        writer = Writer()
        factory.assert_not_called()
        win.schedule(writer, 5, synth[2], 2)
        win.schedule(writer, 6, synth[2], 1)
        await win.task
        win.schedule(writer, 7, synth[2], 1)
        event = await read_envelope(writer.reader)
        assert event.msg_type == WireMessageType.STATE_EVENT
        assert event.meta == {"event": "team_win", "p_win": 0.75, "team_win_ticket": 5}
        factory.return_value.predict.assert_called_once_with(synth[2], 2)
        win.stop()
        assert win.predictor is None
        broken = _TeamWinSession(Mock(side_effect=OSError("missing critic")), print)
        broken.schedule(writer, 8, synth[2], 2)
        await broken.task
        assert (await read_envelope(writer.reader)).meta["p_win"] is None

    asyncio.run(go())


def test_server_negotiates_global_actions_and_relays_wait_for(synth) -> None:
    vocab, tok, raw = synth
    be, net = _backend(tok, vocab)
    spob = _with_acting(raw, 2)
    owners, verbs = _rows(spob)
    net.row_logits = _logits_favoring(owners, verbs, 0)
    server = MultiplayerInferenceServer(be, HandshakeExpectation(), port=0)
    from unittest.mock import Mock
    be.win_factory = Mock()
    hello = {"protocol_version": 1, "schema_version": 1, "global_actions": True}
    req = {"request_id": 5, "seat": 2, "n_seats": 3, "mode": "partner", "allow_wait": True, "comm_mode": False,
           "board_epoch": 3, "teammate_comm": [], "global_actions": True}
    single, kept = filter_spob_actions_for_seat(raw, 2)
    req_old = dict(req, request_id=6, global_actions=False, allow_wait=False)

    async def go():
        reader = asyncio.StreamReader()
        reader.feed_data(b"".join([
            encode_message(WireMessageType.STATE_EVENT, {"event": "noop"}) if False else b"",
            encode_message(WireMessageType.HELLO, hello),
            encode_message(WireMessageType.DECISION_REQUEST, {**req, "mode": "advisor", "request_id": 4,
                                                              "allow_wait": False}, spob),
            encode_message(WireMessageType.DECISION_REQUEST, req, spob),
            encode_message(WireMessageType.DECISION_REQUEST, req_old, single),
        ]))
        reader.feed_eof()

        class W:
            buf = bytearray()

            def write(self, d):
                self.buf.extend(d)

            async def drain(self):
                return None

            def close(self):
                return None

            async def wait_closed(self):
                return None

        w = W()
        await server._handle_client(reader, w)  # type: ignore[arg-type]
        out = asyncio.StreamReader()
        out.feed_data(bytes(w.buf))
        out.feed_eof()
        envs = []
        while (e := await read_envelope(out)) is not None:
            envs.append(e)
        return envs

    envs = asyncio.run(go())
    assert envs[0].meta["global_actions"] is True and envs[0].meta["model_format"] == "team_global_b2/1"
    adv = envs[1].meta
    assert adv["is_wait"] is False and owners[adv["action_index"]] == 2
    rep = envs[2].meta
    # Seat 0 never sent a partner request -> human; the partner waits for it.
    assert rep["is_wait"] is True and rep["wait_for"]["seat"] == 0 and rep["wait_for"]["is_human"] is True
    old = envs[3].meta  # old single-seat client keeps working
    be.win_factory.assert_not_called()
    assert old["is_wait"] is False and 0 <= old["action_index"] < len(kept)


# --------------------------------------------------------------------------- real weights (opt-in)


def _env_paths(name: str) -> list[Path]:
    raw = os.environ.get(name, "").strip()
    return [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()] if raw else []


@pytest.fixture(scope="module")
def real_assets():
    ckpts = [p for p in _env_paths("SPIRE_GLOBAL_B2_CKPTS") if p.is_file()]
    frames = _env_paths("SPIRE_TEAM_FRAMES")
    vocab = os.environ.get("SPIRE_VOCAB", "").strip()
    if not (ckpts and frames and frames[0].is_file() and vocab and Path(vocab).is_file()):
        pytest.skip("Set SPIRE_GLOBAL_B2_CKPTS, SPIRE_TEAM_FRAMES and SPIRE_VOCAB for real Global B2 tests.")
    data = np.load(frames[0])
    return ckpts, [bytes(data[k]) for k in data.files], Path(vocab).parent


def test_real_global_b2_checkpoints_end_to_end(real_assets) -> None:
    from spire_coop.mod_bridge.backend import load_policy_backend

    ckpts, frames, vdir = real_assets
    for ck in ckpts:
        be = load_policy_backend(ck, vdir, inference_device=CPU, allow_compat_vocab=True)
        assert isinstance(be, GlobalB2PolicyBackend) and be.team_features
        n_global = 0
        for raw in frames:
            f = parse_frame(raw)
            acting = int(f.gvals[G.ACTING_SEAT])
            seat = acting if acting >= 0 else int(f.actions[0, int(ActionCol.SEAT)])
            single, kept = filter_spob_actions_for_seat(raw, seat)
            out = _infer(be, single, seat)
            assert 0 <= out.action_index < len(kept) and np.isclose(sum(out.probs), 1.0, atol=1e-4)
            if acting < 0 and int(f.kind) == int(Kind.COMBAT):
                n_global += 1
                g = _infer(be, _with_acting(raw, seat), seat, allow_wait=True, global_actions=True,
                           human_seats=frozenset(s for s in range(4) if s != seat))
                owners = f.actions[:, int(ActionCol.SEAT)]
                assert g.is_wait or owners[g.action_index] == seat
                if g.is_wait:
                    assert owners[g.extras["wait_for"]["action_index"]] == g.extras["wait_for"]["seat"] != seat
            be.reset_episode()
        assert n_global > 0


def test_real_global_b2_base_ckpt_configs_match_builtin(real_assets) -> None:
    base = _env_paths("SPIRE_B2_BASE_CKPT")
    if not (base and base[0].is_file()):
        pytest.skip("Set SPIRE_B2_BASE_CKPT to cross-check --base-b2-ckpt configs.")
    import dataclasses

    from spire_coop.models.solo_student import StudentConfig

    st = torch.load(base[0], map_location="cpu", weights_only=False)
    assert StudentConfig.from_dict(st["student_config"]).to_dict() == StudentConfig().to_dict()
    tok_def = dataclasses.asdict(make_student_tokenizer_config())
    assert {k: (tuple(v) if isinstance(v, list) else v) for k, v in st["tokenizer_config"].items()} == tok_def
    from spire_coop.mod_bridge.backend import load_policy_backend

    ckpts, frames, vdir = real_assets
    a = load_policy_backend(ckpts[0], vdir, inference_device=CPU, allow_compat_vocab=True)
    b = load_policy_backend(ckpts[0], vdir, inference_device=CPU, allow_compat_vocab=True, base_b2_ckpt=base[0])
    single, _ = filter_spob_actions_for_seat(frames[0], int(parse_frame(frames[0]).actions[0, 1]))
    seat = int(parse_frame(single).actions[0, 1])
    assert np.allclose(_infer(a, single, seat).probs, _infer(b, single, seat).probs, atol=1e-6)


def test_real_m1_zero_regression_through_factory(real_assets, mp_ckpt_path) -> None:
    from spire_coop.mod_bridge.backend import CoopPolicyBackend, load_policy_backend

    _ckpts, frames, vdir = real_assets
    legacy = CoopPolicyBackend.from_checkpoint(mp_ckpt_path, vdir, device="cpu", allow_compat_vocab=True)
    new = load_policy_backend(mp_ckpt_path, vdir, inference_device=CPU, allow_compat_vocab=True)
    assert type(new) is CoopPolicyBackend and new.model_format == "mp_spire_student/1"
    for raw in frames[:40]:
        f = parse_frame(raw)
        acting = int(f.gvals[G.ACTING_SEAT])
        seat = acting if acting >= 0 else int(f.actions[0, int(ActionCol.SEAT)])
        single, _ = filter_spob_actions_for_seat(raw, seat)
        legacy.reset_episode()
        new.reset_episode()
        a, b = _infer(legacy, single, seat), _infer(new, single, seat)
        assert a.action_index == b.action_index and np.allclose(a.probs, b.probs, atol=1e-6)


def _assert_mps_hybrid_matches_cpu(ckpt: Path, vdir: Path, frames: list[bytes]) -> None:
    from spire_coop.mod_bridge.backend import load_policy_backend

    if not torch.backends.mps.is_available():
        pytest.skip("mps-hybrid needs Apple Silicon MPS.")
    cpu = load_policy_backend(ckpt, vdir, inference_device=CPU, allow_compat_vocab=True)
    hyb = load_policy_backend(
        ckpt, vdir, inference_device=InferenceDevice("mps-hybrid", "fp32", 1), allow_compat_vocab=True
    )
    assert hyb.device == "mps-hybrid"
    for raw in frames[:40]:
        f = parse_frame(raw)
        acting = int(f.gvals[G.ACTING_SEAT])
        seat = acting if acting >= 0 else int(f.actions[0, int(ActionCol.SEAT)])
        single, _ = filter_spob_actions_for_seat(raw, seat)
        cpu.reset_episode()
        hyb.reset_episode()
        a, b = _infer(cpu, single, seat), _infer(hyb, single, seat)
        assert a.action_index == b.action_index and np.allclose(a.probs, b.probs, atol=1e-5)


def test_real_global_b2_mps_hybrid_matches_cpu(real_assets) -> None:
    ckpts, frames, vdir = real_assets
    _assert_mps_hybrid_matches_cpu(ckpts[0], vdir, frames)


def test_real_m1_mps_hybrid_matches_cpu(real_assets, mp_ckpt_path) -> None:
    _ckpts, frames, vdir = real_assets
    _assert_mps_hybrid_matches_cpu(mp_ckpt_path, vdir, frames)
