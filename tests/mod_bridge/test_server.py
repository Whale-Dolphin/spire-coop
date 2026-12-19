"""Unit tests for MultiplayerInferenceServer, CoopPolicyBackend, and comm_bridge."""
from __future__ import annotations

import asyncio

import numpy as np
import pytest
import torch

from spire.schema import ActionCol, Kind, OptionCol, OptionKind, Table, Verb
from spire.synth import FakeHost, FrameBuilder, make_synthetic_vocab
from spire.tokenize import Tokenizer
from spire.vocab import Vocab

from spire_coop.inference import CoopPolicy, PolicyConfig
from spire_coop.mod_bridge.backend import CoopPolicyBackend, DummyPolicyBackend
from spire_coop.mod_bridge.comm_bridge import private_snapshots_to_wire_comm, wire_comm_to_comm_options
from spire_coop.mod_bridge.perspective import (
    KIND_COMBAT,
    build_synthetic_spob,
    filter_spob_actions_for_seat,
)
from spire_coop.mod_bridge.protocol import WireMessageType, encode_message, read_envelope
from spire_coop.mod_bridge.server import HandshakeExpectation, MultiplayerInferenceServer
from spire_coop.models.mp_student import MultiSeatConfig, MultiSeatSpireStudent
from spire_coop.models.solo_student import (
    SpireToE2EStudent,
    StudentConfig,
    make_student_tokenizer_config,
)
from spire_coop.multiplayer.env.env_adapter import _private_snapshots_to_comm_options
from spire_coop.multiplayer.env.mp_env import PrivateScreenSnapshot


class _InMemoryWriter:
    """Minimal asyncio.StreamWriter stand-in for sandbox-safe protocol server testing."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.buf.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None


def _hello(vocab_hash: int = 100, catalog_hash: int = 200, sha: str = "abc", flags: int = 15131) -> dict:
    return {
        "protocol_version": 1,
        "schema_version": 1,
        "vocab_hash": vocab_hash,
        "catalog_hash": catalog_hash,
        "sts2_sha256": sha,
        "game_version": "v0.114.0",
        "reset_flags": flags,
        "client_role": "host",
    }


async def _exchange(server: MultiplayerInferenceServer, inbound_bytes: bytes) -> list:
    reader = asyncio.StreamReader()
    reader.feed_data(inbound_bytes)
    reader.feed_eof()
    writer = _InMemoryWriter()
    await server._handle_client(reader, writer)  # type: ignore[arg-type]

    out_reader = asyncio.StreamReader()
    out_reader.feed_data(bytes(writer.buf))
    out_reader.feed_eof()
    envelopes = []
    while True:
        env = await read_envelope(out_reader)
        if env is None:
            break
        envelopes.append(env)
    return envelopes


def _make_dummy_server() -> MultiplayerInferenceServer:
    backend = DummyPolicyBackend(wait_logit_bias=10.0, preferred_action_index=1)
    expect = HandshakeExpectation(vocab_hash=100, catalog_hash=200, sts2_sha256="abc", reset_flags=15131)
    return MultiplayerInferenceServer(backend, expect, host="127.0.0.1", port=0)


def test_refuses_non_loopback_bind() -> None:
    with pytest.raises(ValueError, match="loopback"):
        MultiplayerInferenceServer(DummyPolicyBackend(), host="0.0.0.0", port=19042)


def test_fail_closed_handshake_mismatch() -> None:
    server = _make_dummy_server()
    replies = asyncio.run(_exchange(server, encode_message(WireMessageType.HELLO, _hello(vocab_hash=999))))
    assert len(replies) == 1
    assert replies[0].msg_type == WireMessageType.HELLO_ACK
    assert replies[0].meta["ok"] is False
    assert "vocab_hash" in replies[0].meta["error"]


def test_http_traffic_dropped_silently() -> None:
    server = _make_dummy_server()
    replies = asyncio.run(_exchange(server, b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n"))
    assert replies == []


def test_rejects_unknown_request_mode() -> None:
    server = _make_dummy_server()
    spob = build_synthetic_spob(
        kind=KIND_COMBAT,
        n_seats=2,
        acting_seat=0,
        actions=[[1, 0, -1, -1, -1, 0, 0]],
    )
    stream = b"".join(
        [
            encode_message(WireMessageType.HELLO, _hello()),
            encode_message(
                WireMessageType.DECISION_REQUEST,
                {
                    "request_id": 99,
                    "seat": 0,
                    "n_seats": 2,
                    "mode": "unknown_mode",
                    "allow_wait": False,
                    "comm_mode": False,
                    "board_epoch": 1,
                    "teammate_comm": [],
                },
                spob,
            ),
        ]
    )
    replies = asyncio.run(_exchange(server, stream))
    assert len(replies) == 2
    assert replies[0].msg_type == WireMessageType.HELLO_ACK and replies[0].meta["ok"] is True
    assert replies[1].msg_type == WireMessageType.ERROR
    assert replies[1].meta["request_id"] == 99
    assert replies[1].meta["code"] == "invalid_request"
    assert "mode" in replies[1].meta["message"]


def test_decision_wait_nowait_fairplay_and_state_events() -> None:
    backend = DummyPolicyBackend(wait_logit_bias=10.0, preferred_action_index=1)
    expect = HandshakeExpectation(vocab_hash=100, catalog_hash=200, sts2_sha256="abc", reset_flags=15131)
    server = MultiplayerInferenceServer(backend, expect, host="127.0.0.1", port=0)

    spob = build_synthetic_spob(
        kind=KIND_COMBAT,
        n_seats=2,
        acting_seat=1,
        actions=[[1, 1, -1, -1, -1, 0, 0], [3, 1, 1, 0, 1, 0, 0]],
    )
    stream = b"".join(
        [
            encode_message(WireMessageType.HELLO, _hello()),
            encode_message(WireMessageType.STATE_EVENT, {"event": "run_started", "seat": -1, "board_epoch": 1}),
            encode_message(
                WireMessageType.DECISION_REQUEST,
                {
                    "request_id": 1,
                    "seat": 1,
                    "n_seats": 2,
                    "mode": "partner",
                    "allow_wait": True,
                    "comm_mode": True,
                    "board_epoch": 5,
                    "teammate_comm": [],
                },
                spob,
            ),
            encode_message(
                WireMessageType.DECISION_REQUEST,
                {
                    "request_id": 2,
                    "seat": 1,
                    "n_seats": 2,
                    "mode": "partner",
                    "allow_wait": False,
                    "comm_mode": True,
                    "board_epoch": 6,
                    "teammate_comm": [],
                },
                spob,
            ),
            encode_message(
                WireMessageType.DECISION_REQUEST,
                {
                    "request_id": 3,
                    "seat": 1,
                    "n_seats": 2,
                    "mode": "partner",
                    "allow_wait": False,
                    "comm_mode": True,
                    "board_epoch": 6,
                    "teammate_comm": [
                        {
                            "seat": 0,
                            "screen": "card_reward",
                            "card_reward_opened": False,
                            "options": [{"kind": "card_reward", "id": "LEAK"}],
                        }
                    ],
                },
                spob,
            ),
            encode_message(WireMessageType.STATE_EVENT, {"event": "run_ended", "seat": -1, "board_epoch": 7}),
            encode_message(WireMessageType.PING, {"ts_ms": 42}),
            encode_message(WireMessageType.GOODBYE, {"reason": "done"}),
        ]
    )

    replies = asyncio.run(_exchange(server, stream))
    assert len(replies) == 5
    assert backend.episode_resets == 2

    # 0: HELLO_ACK
    assert replies[0].msg_type == WireMessageType.HELLO_ACK
    assert replies[0].meta["ok"] is True

    # 1: allow_wait=True -> chooses WAIT
    assert replies[1].msg_type == WireMessageType.DECISION_REPLY
    assert replies[1].meta["is_wait"] is True
    assert replies[1].meta["action_index"] == -1
    assert len(replies[1].meta["probs"]) == 3
    assert replies[1].meta["wait_prob"] > 0.9

    # 2: allow_wait=False -> WAIT masked out, chooses action 1
    assert replies[2].msg_type == WireMessageType.DECISION_REPLY
    assert replies[2].meta["is_wait"] is False
    assert replies[2].meta["action_index"] == 1
    assert len(replies[2].meta["probs"]) == 2
    assert replies[2].meta["wait_prob"] == 0.0

    # 3: Unopened CardReward leak -> ERROR
    assert replies[3].msg_type == WireMessageType.ERROR
    assert replies[3].meta["request_id"] == 3
    assert replies[3].meta["code"] == "invalid_request"

    # 4: PONG
    assert replies[4].msg_type == WireMessageType.PONG
    assert replies[4].meta["ts_ms"] == 42


def test_coop_policy_backend_multiseat_server_and_mend_remapping() -> None:
    """Verify CoopPolicyBackend through MultiplayerInferenceServer across 1-4 seats,
    comm_on/comm_off, enable_wait=False default, and MEND AUX seat rotation index remapping."""
    torch.manual_seed(7)
    vocab = Vocab(make_synthetic_vocab())
    tok = Tokenizer(vocab, make_student_tokenizer_config())
    stu_cfg = StudentConfig(dim=64, n_layers=1, n_heads=4, ffn=128, head_hidden=64, value_layers=1, d_id=64, d_static=32)
    solo = SpireToE2EStudent(tok.layout, None, stu_cfg)
    mp = MultiSeatSpireStudent.from_solo_student(solo, tok.layout, MultiSeatConfig(use_wait_action=False))
    policy = CoopPolicy.from_model(
        mp,
        tok,
        config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=False, temperature=0.0),
    )
    backend = CoopPolicyBackend(policy, enable_wait=False, comm_enabled=True, use_cycle_ban=True)
    server = MultiplayerInferenceServer(
        backend,
        HandshakeExpectation(vocab_hash=int(vocab.hash)),
        host="127.0.0.1",
        port=0,
    )

    # Synthesize a 4-seat combat frame and filter it for seat 2
    host = FakeHost(vocab, seed=31)
    frame = host.reset(seed=501, characters=(1, 2, 1, 2), ascension=10, flags=15131)
    rng = np.random.default_rng(31)
    for _ in range(64):
        if frame.is_obs and int(frame.kind) == int(Kind.COMBAT) and frame.n_actions >= 4:
            if any(int(s) == 2 for s in frame.actions[:, ActionCol.SEAT]):
                break
        frame = host.step(int(rng.integers(0, frame.n_actions))) if frame.n_actions else host.reset(seed=502, characters=(1, 2, 1, 2))
    assert int(frame.kind) == int(Kind.COMBAT)

    seat2_spob, kept_s2 = filter_spob_actions_for_seat(bytes(frame.payload), seat=2)
    assert len(kept_s2) >= 1

    stream = b"".join(
        [
            encode_message(
                WireMessageType.HELLO,
                _hello(vocab_hash=int(vocab.hash), catalog_hash=0, sha="", flags=15131),
            ),
            # Request with comm_mode=True and allow_wait=True (server has enable_wait=False -> wait_prob=0)
            encode_message(
                WireMessageType.DECISION_REQUEST,
                {
                    "request_id": 10,
                    "seat": 2,
                    "n_seats": 4,
                    "mode": "partner",
                    "allow_wait": True,
                    "comm_mode": True,
                    "board_epoch": 1,
                    "teammate_comm": [
                        {
                            "seat": 0,
                            "screen": "shop",
                            "card_reward_opened": False,
                            "options": [{"kind": "shop_card", "id": "STRIKE_IRONCLAD", "price": 75}],
                        }
                    ],
                },
                seat2_spob,
            ),
            # Request degraded to comm_mode=False
            encode_message(
                WireMessageType.DECISION_REQUEST,
                {
                    "request_id": 11,
                    "seat": 2,
                    "n_seats": 4,
                    "mode": "partner",
                    "allow_wait": False,
                    "comm_mode": False,
                    "board_epoch": 2,
                    "teammate_comm": [],
                },
                seat2_spob,
            ),
        ]
    )
    replies = asyncio.run(_exchange(server, stream))
    assert len(replies) == 3
    assert replies[0].meta["ok"] is True
    assert replies[0].meta["supports_wait"] is False
    assert replies[0].meta["supports_comm"] is True

    # Reply 10: allow_wait=True on server with enable_wait=False -> probs len n_actions+1, wait_prob==0, is_wait==False
    assert replies[1].msg_type == WireMessageType.DECISION_REPLY, replies[1].meta
    r10 = replies[1].meta
    assert r10["is_wait"] is False
    assert r10["wait_prob"] == 0.0
    assert 0 <= r10["action_index"] < len(kept_s2)
    assert len(r10["probs"]) == len(kept_s2) + 1
    assert np.isclose(sum(r10["probs"]), 1.0, atol=1e-4)

    # Reply 11: comm_mode=False, allow_wait=False
    r11 = replies[2].meta
    assert r11["is_wait"] is False
    assert len(r11["probs"]) == len(kept_s2)
    assert np.isclose(sum(r11["probs"]), 1.0, atol=1e-4)

    # Verify MEND action remapping when viewer_seat=2 rotates AUX targets [0, 1, 3] -> [2, 3, 1] and re-sorts
    from spire.proto import parse_frame
    from spire.schema import CALC_N_COLS, FORECAST_N_COLS, G

    mend_id = int(vocab.id("rest_option", "MEND")) if "MEND" in vocab["rest_option"].entries else 1
    fb = FrameBuilder()
    fb.vocab_hash = int(vocab.hash)
    fb.glob[G.KIND] = int(Kind.REST)
    fb.glob[G.N_SEATS] = 4
    fb.glob[G.ACTING_SEAT] = 2
    fb.forecast = np.zeros((0, FORECAST_N_COLS), dtype=np.int32)
    fb.calc = tuple(np.zeros((0, c), dtype=np.int32) for c in CALC_N_COLS)
    for s in range(4):
        fb.add(Table.SEATS, seat=s, character_id=1, alive=1, hp=50, max_hp=80)
    fb.add(Table.OPTIONS, seat=2, kind=int(OptionKind.REST_OPTION), key_id=mend_id, flags=1)
    # Actions in raw order: MEND seat 0, MEND seat 1, MEND seat 3
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=2, src_table=int(Table.OPTIONS), src_row=0, tgt_row=-1, aux=0, flags=0)
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=2, src_table=int(Table.OPTIONS), src_row=0, tgt_row=-1, aux=1, flags=0)
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=2, src_table=int(Table.OPTIONS), src_row=0, tgt_row=-1, aux=3, flags=0)
    mend_bytes = fb.build(hashes=True)
    mend_frame = parse_frame(mend_bytes)

    out = backend.infer(
        mend_bytes,
        seat=2,
        allow_wait=False,
        comm_mode=False,
        teammate_comm=[],
    )
    # Must match CoopPolicy's host_action_index (in raw order), NOT the rotated ego order!
    backend.reset_episode()
    ref_dec = policy.predict_frame(
        mend_frame,
        acting_seat=2,
        n_seats=4,
        comm_enabled=False,
        enable_wait=False,
        wait_legal=False,
        cycle_ban=policy.new_cycle_ban(),
    )
    assert out.action_index == ref_dec.host_action_index
    for ego_i, raw_i in enumerate(ref_dec.legal_host_actions):
        assert np.isclose(out.probs[raw_i], float(ref_dec.probs[ego_i]), atol=1e-6)


def test_comm_bridge_lossless_roundtrip_with_private_snapshot() -> None:
    """private_snapshots_to_wire_comm -> wire_comm_to_comm_options must match _private_snapshots_to_comm_options."""
    from spire.schema import N_COLS

    offer_cards = np.zeros((2, N_COLS[int(Table.CARDS)]), dtype=np.int32)
    offer_cards[0, 2] = 42  # CARD_ID
    offer_cards[0, 5] = 1   # UPGRADE_LEVEL
    offer_cards[1, 2] = 99
    opts = np.zeros((1, N_COLS[int(Table.OPTIONS)]), dtype=np.int32)
    opts[0, OptionCol.KIND] = int(OptionKind.SHOP_ENTRY)
    opts[0, OptionCol.PRICE] = 120
    opts[0, OptionCol.AMOUNT] = 1
    opts[0, OptionCol.FLAGS] = 3

    snap = PrivateScreenSnapshot(
        abs_seat=0,
        rel_seat=2,  # viewer_seat=2 in 4-seat run -> (0 - 2) % 4 = 2
        kind=int(Kind.SHOP),
        kind_sub=0,
        floor=3,
        act_index=0,
        room_type=0,
        step_id=10,
        event_id=0,
        event_page_key=0,
        options=opts,
        offer_cards=offer_cards,
        choice_cards=np.zeros((0, N_COLS[int(Table.CARDS)]), dtype=np.int32),
        offer_relics=np.zeros((0, N_COLS[int(Table.RELICS)]), dtype=np.int32),
        offer_potions=np.zeros((0, N_COLS[int(Table.POTIONS)]), dtype=np.int32),
        cells=np.zeros((0, N_COLS[int(Table.CELLS)]), dtype=np.int32),
        refs=np.zeros((0, N_COLS[int(Table.REFS)]), dtype=np.int32),
        vars=np.zeros((0, N_COLS[int(Table.VARS)]), dtype=np.int32),
    )

    wire = private_snapshots_to_wire_comm({2: snap}, acting_seat=2, n_seats=4)
    got = wire_comm_to_comm_options(wire, acting_seat=2, n_seats=4, vocab=None)
    expected = _private_snapshots_to_comm_options({2: snap}, use_rel_seat=True)
    assert got == expected


def test_advisor_queries_idempotent_and_isolated_from_partner_sequence() -> None:
    """Advisor queries must be idempotent across repeats, report comm_used accurately,
    and never alter partner actions/probs or pollute CycleBan / intention_cache."""
    torch.manual_seed(19)
    vocab = Vocab(make_synthetic_vocab())
    tok = Tokenizer(vocab, make_student_tokenizer_config())
    stu_cfg = StudentConfig(dim=64, n_layers=1, n_heads=4, ffn=128, head_hidden=64, value_layers=1, d_id=64, d_static=32)
    solo = SpireToE2EStudent(tok.layout, None, stu_cfg)
    mp = MultiSeatSpireStudent.from_solo_student(solo, tok.layout, MultiSeatConfig(use_wait_action=False))
    policy = CoopPolicy.from_model(
        mp,
        tok,
        config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=False, temperature=0.0),
    )

    # Collect a real sequence of multi-seat frames from FakeHost
    host = FakeHost(vocab, seed=41)
    frame = host.reset(seed=701, characters=(1, 2), ascension=0, flags=15131)
    rng = np.random.default_rng(41)
    partner_frames: list[tuple[int, bytes]] = []
    advisor_frames: list[tuple[int, bytes]] = []
    for _ in range(120):
        if frame.is_obs and frame.n_actions >= 2:
            raw_bytes = bytes(frame.payload)
            s1_spob, kept1 = filter_spob_actions_for_seat(raw_bytes, seat=1)
            s0_spob, kept0 = filter_spob_actions_for_seat(raw_bytes, seat=0)
            if len(kept1) >= 2 and len(partner_frames) < 6:
                partner_frames.append((1, s1_spob))
            if len(kept0) >= 2 and len(advisor_frames) < 6:
                advisor_frames.append((0, s0_spob))
            if len(partner_frames) >= 6 and len(advisor_frames) >= 6:
                break
        frame = host.step(int(rng.integers(0, frame.n_actions))) if frame.n_actions else host.reset(seed=702, characters=(1, 2))
    assert len(partner_frames) >= 4
    assert len(advisor_frames) >= 4

    def _run_session(interleave_advisor: bool) -> tuple[list[tuple[int, list[float], bool]], list[tuple[int, list[float], bool]], MultiplayerInferenceServer, CoopPolicyBackend]:
        backend = CoopPolicyBackend(policy, enable_wait=False, comm_enabled=True, use_cycle_ban=True)
        server = MultiplayerInferenceServer(
            backend,
            HandshakeExpectation(vocab_hash=int(vocab.hash)),
            host="127.0.0.1",
            port=0,
        )
        msgs = [
            encode_message(
                WireMessageType.HELLO,
                _hello(vocab_hash=int(vocab.hash), catalog_hash=0, sha="", flags=15131),
            ),
            encode_message(WireMessageType.STATE_EVENT, {"event": "run_started", "seat": -1, "board_epoch": 0}),
        ]
        req_id = 1
        req_kinds: dict[int, str] = {}
        for idx, (p_seat, p_spob) in enumerate(partner_frames):
            if interleave_advisor:
                a_seat, a_spob = advisor_frames[idx % len(advisor_frames)]
                # Query advisor multiple times on the human seat AND on the partner's own seat,
                # toggling comm_mode on/off to verify both idempotency and zero partner interference.
                for rep in range(3):
                    comm_flag = (rep % 2 == 0)
                    msgs.append(
                        encode_message(
                            WireMessageType.DECISION_REQUEST,
                            {
                                "request_id": req_id,
                                "seat": a_seat,
                                "n_seats": 2,
                                "mode": "advisor",
                                "allow_wait": False,
                                "comm_mode": comm_flag,
                                "board_epoch": idx + 1,
                                "teammate_comm": [],
                            },
                            a_spob,
                        )
                    )
                    req_kinds[req_id] = f"advisor_s0_{idx}_{rep}_{int(comm_flag)}"
                    req_id += 1
                # Also interleave an advisor query on the partner's own seat with the exact same frame
                msgs.append(
                    encode_message(
                        WireMessageType.DECISION_REQUEST,
                        {
                            "request_id": req_id,
                            "seat": p_seat,
                            "n_seats": 2,
                            "mode": "advisor",
                            "allow_wait": False,
                            "comm_mode": False,
                            "board_epoch": idx + 1,
                            "teammate_comm": [],
                        },
                        p_spob,
                    )
                )
                req_kinds[req_id] = f"advisor_same_seat_{idx}"
                req_id += 1

            msgs.append(
                encode_message(
                    WireMessageType.DECISION_REQUEST,
                    {
                        "request_id": req_id,
                        "seat": p_seat,
                        "n_seats": 2,
                        "mode": "partner",
                        "allow_wait": False,
                        "comm_mode": (idx % 2 == 0),
                        "board_epoch": idx + 1,
                        "teammate_comm": [],
                    },
                    p_spob,
                )
            )
            req_kinds[req_id] = "partner"
            req_id += 1

        replies = asyncio.run(_exchange(server, b"".join(msgs)))
        assert replies[0].msg_type == WireMessageType.HELLO_ACK and replies[0].meta["ok"] is True
        partner_out: list[tuple[int, list[float], bool]] = []
        advisor_out: list[tuple[int, list[float], bool]] = []
        for env in replies[1:]:
            assert env.msg_type == WireMessageType.DECISION_REPLY, env.meta
            rid = int(env.meta["request_id"])
            entry = (int(env.meta["action_index"]), list(env.meta["probs"]), bool(env.meta["comm_used"]))
            if req_kinds[rid] == "partner":
                partner_out.append(entry)
            else:
                advisor_out.append(entry)
        return partner_out, advisor_out, server, backend

    base_partner, _, _, _ = _run_session(interleave_advisor=False)
    inter_partner, inter_advisor, srv, bk = _run_session(interleave_advisor=True)

    # 1. Partner actions, probs, and comm_used must be bit-for-bit identical with vs without advisor queries
    assert len(base_partner) == len(inter_partner) == len(partner_frames)
    for step_i, (a, b) in enumerate(zip(base_partner, inter_partner)):
        assert a[0] == b[0], f"partner step {step_i} action_index drifted: {a[0]} vs {b[0]}"
        assert a[1] == b[1], f"partner step {step_i} probs drifted"
        assert a[2] == b[2], f"partner step {step_i} comm_used drifted"

    # 2. Seat 0 (advisor-only) must never be added to persistent CycleBan or _intention_cache
    assert 0 not in bk._cycle_bans
    assert 0 not in srv._intention_cache

    # 3. Repeated advisor queries on the exact same frame with same comm_mode must be 100% idempotent
    #    and comm_used must match requested comm_mode
    backend_idem = CoopPolicyBackend(policy, enable_wait=False, comm_enabled=True, use_cycle_ban=True)
    a_seat0, a_spob0 = advisor_frames[0]
    first_on = backend_idem.infer(a_spob0, seat=a_seat0, allow_wait=False, comm_mode=True, teammate_comm=[], mode="advisor")
    first_off = backend_idem.infer(a_spob0, seat=a_seat0, allow_wait=False, comm_mode=False, teammate_comm=[], mode="advisor")
    assert first_on.comm_used is True
    assert first_off.comm_used is False
    for _ in range(5):
        again_on = backend_idem.infer(a_spob0, seat=a_seat0, allow_wait=False, comm_mode=True, teammate_comm=[], mode="advisor")
        again_off = backend_idem.infer(a_spob0, seat=a_seat0, allow_wait=False, comm_mode=False, teammate_comm=[], mode="advisor")
        assert again_on.action_index == first_on.action_index and again_on.probs == first_on.probs and again_on.comm_used is True
        assert again_off.action_index == first_off.action_index and again_off.probs == first_off.probs and again_off.comm_used is False
    assert a_seat0 not in backend_idem._cycle_bans


def test_build_top_k_drops_masked_actions_so_reply_is_strict_json():
    import json

    from spire_coop.mod_bridge.backend import _build_top_k

    # 3 legal options, 2 masked (-inf logit, prob 0): the reply must not list them.
    probs = [0.6, 0.0, 0.3, 0.1, 0.0]
    logits = [1.0, float("-inf"), 0.3, -0.8, float("-inf")]
    top = _build_top_k(probs, 5, False, k=5, logits=logits)
    assert [c["action_index"] for c in top] == [0, 2, 3]
    json.dumps(top, allow_nan=False)


def test_reconnect_clears_previous_episode():
    backend = DummyPolicyBackend()
    server = MultiplayerInferenceServer(backend, HandshakeExpectation(vocab_hash=100), port=0)
    hello = encode_message(WireMessageType.HELLO, _hello())
    asyncio.run(_exchange(server, hello))
    asyncio.run(_exchange(server, encode_message(WireMessageType.HELLO, _hello(vocab_hash=999))))
    assert backend.episode_resets == 0
    asyncio.run(_exchange(server, hello))
    assert backend.episode_resets == 1


def test_handshake_mod_version_negotiation() -> None:
    backend = DummyPolicyBackend()
    expect = HandshakeExpectation(
        vocab_hash=100,
        catalog_hash=200,
        sts2_sha256="abc",
        reset_flags=15131,
        min_mod_version="0.1.1",
    )
    server = MultiplayerInferenceServer(backend, expect, host="127.0.0.1", port=0)

    # Too old mod_version -> rejected with clear version info in HELLO_ACK
    old_hello = {**_hello(), "mod_version": "0.1.0"}
    replies_old = asyncio.run(_exchange(server, encode_message(WireMessageType.HELLO, old_hello)))
    assert len(replies_old) == 1
    assert replies_old[0].meta["ok"] is False
    assert "mod_version" in replies_old[0].meta["error"]
    assert replies_old[0].meta["min_mod_version"] == "0.1.1"
    assert replies_old[0].meta["launcher_version"]

    # Matching or newer mod_version -> accepted
    ok_hello = {**_hello(), "mod_version": "0.1.1"}
    replies_ok = asyncio.run(_exchange(server, encode_message(WireMessageType.HELLO, ok_hello)))
    assert len(replies_ok) == 1
    assert replies_ok[0].meta["ok"] is True
    assert replies_ok[0].meta["min_mod_version"] == "0.1.1"
    assert replies_ok[0].meta["launcher_version"]

    # Legacy clients that omit mod_version remain compatible
    replies_legacy = asyncio.run(_exchange(server, encode_message(WireMessageType.HELLO, _hello())))
    assert len(replies_legacy) == 1
    assert replies_legacy[0].meta["ok"] is True
