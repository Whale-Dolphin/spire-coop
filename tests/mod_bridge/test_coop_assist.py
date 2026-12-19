"""Human-lead co-op assist: vote parsing, seat roles, follow/avoid overrides, human-first deferral."""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from spire.schema import (
    EventFlag,
    G,
    Kind,
    MapNodeCol,
    MapNodeFlag,
    OptionCol,
    OptionFlag,
    OptionKind,
    SeatStatus,
    Table,
    TreasurePhase,
    Verb,
)
from spire.synth import FrameBuilder

from spire_coop.mod_bridge import coop_assist as ca
from spire_coop.mod_bridge.backend import DummyPolicyBackend
from spire_coop.mod_bridge.coop_assist import (
    AssistConfig,
    SeatRoles,
    apply_coop_assist,
    parse_vote_screen,
    should_defer_for_humans,
)
from spire_coop.mod_bridge.protocol import WireMessageType, encode_message, read_envelope
from spire_coop.mod_bridge.server import HandshakeExpectation, MultiplayerInferenceServer, main


# --------------------------------------------------------------------------- frame builders


def _base(kind: int, n_seats: int, acting: int) -> FrameBuilder:
    fb = FrameBuilder()
    fb.glob[G.KIND] = kind
    fb.glob[G.N_SEATS] = n_seats
    fb.glob[G.ACTING_SEAT] = acting
    fb.glob[G.TOTAL_FLOOR] = 7
    for s in range(n_seats):
        fb.add(Table.SEATS, seat=s, character_id=1, alive=1, hp=50, max_hp=80)
    return fb


def map_frame(n_seats: int, acting: int, node_votes: list[list[int]], status: dict[int, int] | None = None) -> bytes:
    """One reachable node per entry; node_votes[i] = seats that voted for node i."""
    fb = _base(int(Kind.MAP), n_seats, acting)
    for i, voters in enumerate(node_votes):
        flags = 0
        for s in voters:
            flags |= int(MapNodeFlag.VOTE_SEAT0) << s
        fb.add(Table.MAP_NODES, row=1, col=i, point_type=1, state=1, resolved_room=0, flags=flags)
    for i in range(len(node_votes)):
        fb.add(Table.ACTIONS, verb=int(Verb.TRAVEL), seat=acting, src_table=int(Table.MAP_NODES), src_row=i,
               tgt_row=-1, aux=0, flags=0)
    for s, bits in (status or {}).items():
        fb.glob[G.SEAT_STATUS0 + s] = bits
    return fb.build(hashes=True)


def option_frame(
    kind: int,
    n_seats: int,
    acting: int,
    opt_votes: list[list[int]],
    *,
    option_kind: int,
    event_flags: int = 0,
    kind_sub: int = 0,
    extra_potion_action: bool = False,
) -> bytes:
    fb = _base(kind, n_seats, acting)
    fb.glob[G.KIND_SUB] = kind_sub
    fb.glob[G.EVENT_FLAGS] = event_flags
    if kind == int(Kind.TREASURE):
        fb.glob[G.TREASURE_PHASE] = kind_sub
    for i, voters in enumerate(opt_votes):
        flags = 0
        for s in voters:
            flags |= int(OptionFlag.VOTE_SEAT0) << s
        fb.add(Table.OPTIONS, kind=option_kind, seat=acting, pos=i, key_id=0, flags=flags)
    for i in range(len(opt_votes)):
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=acting, src_table=int(Table.OPTIONS), src_row=i,
               tgt_row=-1, aux=0, flags=0)
    if extra_potion_action:
        fb.add(Table.ACTIONS, verb=int(Verb.USE_POTION), seat=acting, src_table=-1, src_row=-1, tgt_row=-1, aux=0,
               flags=0)
    return fb.build(hashes=True)


def treasure_frame(n_seats: int, acting: int, opt_votes: list[list[int]], **kw) -> bytes:
    return option_frame(int(Kind.TREASURE), n_seats, acting, opt_votes,
                        option_kind=int(OptionKind.TREASURE_RELIC), kind_sub=int(TreasurePhase.RELIC), **kw)


def event_frame(n_seats: int, acting: int, opt_votes: list[list[int]], *, shared: bool = True) -> bytes:
    return option_frame(int(Kind.EVENT), n_seats, acting, opt_votes, option_kind=int(OptionKind.EVENT_OPTION),
                        event_flags=int(EventFlag.SHARED) if shared else 0)


# --------------------------------------------------------------------------- pure logic


def test_constants_mirror_spire_schema() -> None:
    assert ca.KIND_MAP == int(Kind.MAP) and ca.KIND_EVENT == int(Kind.EVENT) and ca.KIND_TREASURE == int(Kind.TREASURE)
    assert ca.TREASURE_PHASE_RELIC == int(TreasurePhase.RELIC)
    assert ca.VERB_TRAVEL == int(Verb.TRAVEL) and ca.VERB_CHOOSE_OPTION == int(Verb.CHOOSE_OPTION)
    assert ca.TABLE_MAP_NODES == int(Table.MAP_NODES) and ca.TABLE_OPTIONS == int(Table.OPTIONS)
    assert ca.MAP_NODE_FLAGS_COL == int(MapNodeCol.FLAGS)
    assert ca.OPTION_KIND_COL == int(OptionCol.KIND) and ca.OPTION_FLAGS_COL == int(OptionCol.FLAGS)
    assert ca.OPTION_KIND_EVENT == int(OptionKind.EVENT_OPTION)
    assert ca.OPTION_KIND_TREASURE_RELIC == int(OptionKind.TREASURE_RELIC)
    assert 1 << ca.MAP_VOTE_SHIFT == int(MapNodeFlag.VOTE_SEAT0)
    assert 1 << ca.OPTION_VOTE_SHIFT == int(OptionFlag.VOTE_SEAT0)
    assert ca.EVENT_FLAG_SHARED == int(EventFlag.SHARED) and ca.EVENT_FLAG_FINISHED == int(EventFlag.FINISHED)
    assert ca.SEAT_STATUS_VOTED_MAP == int(SeatStatus.VOTED_MAP)
    assert ca.SEAT_STATUS_VOTED_SHARED_EVENT == int(SeatStatus.VOTED_SHARED_EVENT)
    assert ca.SEAT_STATUS_VOTED_TREASURE == int(SeatStatus.VOTED_TREASURE)
    for name in ("KIND", "KIND_SUB", "N_SEATS", "ACTING_SEAT", "ACT_INDEX", "TOTAL_FLOOR", "EVENT_ID",
                 "EVENT_PAGE_KEY", "EVENT_FLAGS", "TREASURE_PHASE", "SEAT_STATUS0"):
        assert getattr(ca, f"GL_{name}") == int(getattr(G, name)), name


def test_parse_map_votes_and_status_bits() -> None:
    scr = parse_vote_screen(map_frame(3, 2, [[], [0], [1]], status={1: int(SeatStatus.VOTED_MAP)}))
    assert scr is not None and scr.kind == ca.SCREEN_MAP
    assert scr.row_votes == (0, 0b001, 0b010)
    assert scr.voted_seats == frozenset({0, 1})
    # SEAT_STATUS alone also marks a seat as voted (vote target outside the reachable rows).
    scr2 = parse_vote_screen(map_frame(3, 2, [[], []], status={0: int(SeatStatus.VOTED_MAP)}))
    assert scr2 is not None and scr2.voted_seats == frozenset({0})


def test_parse_ignores_solo_nonshared_event_and_chest_phase() -> None:
    assert parse_vote_screen(map_frame(1, 0, [[], []])) is None
    assert parse_vote_screen(event_frame(2, 1, [[0], []], shared=False)) is None
    chest = option_frame(int(Kind.TREASURE), 2, 1, [[]], option_kind=int(OptionKind.TREASURE_RELIC),
                         kind_sub=int(TreasurePhase.CHEST))
    assert parse_vote_screen(chest) is None


def _probs(n: int, best: int) -> list[float]:
    p = [0.5 / max(1, n - 1)] * n
    p[best] = 0.5
    return p


def test_follow_human_map_vote_overrides_policy() -> None:
    scr = parse_vote_screen(map_frame(2, 1, [[], [], [0]]))
    d = apply_coop_assist(scr, policy_action_index=0, probs=_probs(3, 0), human_seats=frozenset({0}), cfg=AssistConfig())
    assert d is not None and d.reason == "follow_human_map" and d.action_index == 2 and d.changed
    assert d.to_json()["policy_action_index"] == 0


def test_follow_most_voted_human_node_and_tie_break_by_policy() -> None:
    # 4 seats: humans 0,1,2; AI 3. Node1 has two human votes, node2 one.
    scr = parse_vote_screen(map_frame(4, 3, [[], [0, 1], [2]]))
    d = apply_coop_assist(scr, policy_action_index=2, probs=_probs(3, 2), human_seats=frozenset({0, 1, 2}),
                          cfg=AssistConfig())
    assert d is not None and d.action_index == 1
    # Tie (one human vote each) -> the policy's preferred node among the tied ones.
    scr_tie = parse_vote_screen(map_frame(3, 2, [[0], [1], []]))
    d_tie = apply_coop_assist(scr_tie, policy_action_index=1, probs=_probs(3, 1), human_seats=frozenset({0, 1}),
                              cfg=AssistConfig())
    assert d_tie is not None and d_tie.action_index == 1 and not d_tie.changed


def test_no_follow_when_only_ai_teammates_voted_or_disabled() -> None:
    scr = parse_vote_screen(map_frame(3, 2, [[], [1]]))
    # seat 1 is another AI partner, seat 0 (human) has not voted -> policy stands.
    assert apply_coop_assist(scr, policy_action_index=0, probs=_probs(2, 0), human_seats=frozenset({0}),
                             cfg=AssistConfig()) is None
    scr_h = parse_vote_screen(map_frame(2, 1, [[], [0]]))
    off = AssistConfig(follow_human_map=False)
    assert apply_coop_assist(scr_h, policy_action_index=0, probs=_probs(2, 0), human_seats=frozenset({0}), cfg=off) is None


def test_follow_human_shared_event_vote() -> None:
    scr = parse_vote_screen(event_frame(2, 1, [[], [0], []]))
    assert scr is not None and scr.kind == ca.SCREEN_EVENT
    d = apply_coop_assist(scr, policy_action_index=2, probs=_probs(3, 2), human_seats=frozenset({0}), cfg=AssistConfig())
    assert d is not None and d.reason == "follow_human_event" and d.action_index == 1


def test_treasure_never_takes_a_claimed_relic() -> None:
    scr = parse_vote_screen(treasure_frame(3, 2, [[0], [], []]))
    probs = [0.6, 0.15, 0.25]
    d = apply_coop_assist(scr, policy_action_index=0, probs=probs, human_seats=frozenset({0, 1}), cfg=AssistConfig())
    assert d is not None and d.reason == "avoid_human_treasure"
    assert d.action_index == 2  # best policy prob among unclaimed relics
    assert d.detail["masked_action_indices"] == [0] and d.detail["claimed_by_seats"] == [0]
    # Policy already picked a free relic -> no override.
    assert apply_coop_assist(scr, policy_action_index=1, probs=probs, human_seats=frozenset({0, 1}),
                             cfg=AssistConfig()) is None


def test_treasure_teammate_claim_and_all_claimed_fallback_and_potion() -> None:
    scr = parse_vote_screen(treasure_frame(3, 2, [[1], []]))
    d = apply_coop_assist(scr, policy_action_index=0, probs=[0.9, 0.1], human_seats=frozenset({0}), cfg=AssistConfig())
    assert d is not None and d.reason == "avoid_teammate_treasure" and d.action_index == 1
    # All legal relics claimed -> keep policy pick, never stall.
    scr_all = parse_vote_screen(treasure_frame(3, 2, [[0], [1]]))
    assert apply_coop_assist(scr_all, policy_action_index=0, probs=[0.9, 0.1], human_seats=frozenset({0}),
                             cfg=AssistConfig()) is None
    # A non-relic action (potion) chosen by the policy is never touched.
    scr_p = parse_vote_screen(treasure_frame(2, 1, [[0], []], extra_potion_action=True))
    assert scr_p is not None
    potion_row = scr_p.row_votes.index(None)
    probs_p = [0.1, 0.1, 0.1]
    probs_p[potion_row] = 0.8
    assert apply_coop_assist(scr_p, policy_action_index=potion_row, probs=probs_p, human_seats=frozenset({0}),
                             cfg=AssistConfig()) is None
    off = AssistConfig(avoid_treasure_collision=False)
    assert apply_coop_assist(scr, policy_action_index=0, probs=[0.9, 0.1], human_seats=frozenset({0}), cfg=off) is None


def test_seat_roles_infer_humans_from_partner_requests() -> None:
    roles = SeatRoles()
    assert roles.human_seats(3) == frozenset({0, 1, 2})
    roles.note_request(2, "partner", {})
    assert roles.human_seats(3) == frozenset({0, 1})  # host + friend human, seat 2 AI
    roles.note_request(0, "advisor", {})
    assert roles.human_seats(3) == frozenset({0, 1})
    roles.note_request(1, "partner", {})
    assert roles.human_seats(3) == frozenset({0})
    roles.note_request(1, "partner", {"human_seats": [0, 3]})
    assert roles.human_seats(4) == frozenset({0, 3})
    roles.reset()
    assert roles.human_seats(2) == frozenset({0, 1})


def test_should_defer_rules() -> None:
    cfg = AssistConfig(human_first_grace_s=10.0)
    scr = parse_vote_screen(map_frame(3, 2, [[], []]))
    humans = frozenset({0, 1})
    assert should_defer_for_humans(scr, humans, first_seen_s=0.0, now_s=1.0, cfg=cfg)
    assert not should_defer_for_humans(scr, humans, first_seen_s=0.0, now_s=10.5, cfg=cfg)  # grace expired
    assert not should_defer_for_humans(scr, frozenset(), first_seen_s=0.0, now_s=1.0, cfg=cfg)  # all-AI team
    assert not should_defer_for_humans(None, humans, first_seen_s=0.0, now_s=1.0, cfg=cfg)
    assert not should_defer_for_humans(scr, humans, first_seen_s=0.0, now_s=1.0, cfg=AssistConfig(human_first_grace_s=0))
    # 3-seat mixed game: only seat 0 voted, human seat 1 still pending -> keep waiting.
    one = parse_vote_screen(map_frame(3, 2, [[0], []]))
    assert should_defer_for_humans(one, humans, first_seen_s=0.0, now_s=1.0, cfg=cfg)
    both = parse_vote_screen(map_frame(3, 2, [[0], [1]]))
    assert not should_defer_for_humans(both, humans, first_seen_s=0.0, now_s=1.0, cfg=cfg)
    tre = parse_vote_screen(treasure_frame(2, 1, [[], []]))
    assert not should_defer_for_humans(tre, frozenset({0}), first_seen_s=0.0, now_s=1.0,
                                       cfg=AssistConfig(avoid_treasure_collision=False))


# --------------------------------------------------------------------------- server integration


class _Writer:
    def __init__(self) -> None:
        self.buf = bytearray()

    def write(self, data: bytes) -> None:
        self.buf.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def wait_closed(self) -> None:
        return None


def _hello(**extra) -> dict:
    return {"protocol_version": 1, "schema_version": 1, "vocab_hash": 0, "catalog_hash": 0, "sts2_sha256": "",
            "reset_flags": 15131, **extra}


def _req(rid: int, seat: int, n_seats: int, mode: str = "partner", **extra) -> dict:
    return {"request_id": rid, "seat": seat, "n_seats": n_seats, "mode": mode, "allow_wait": False,
            "comm_mode": False, "board_epoch": 1, "teammate_comm": [], **extra}


def _run(server: MultiplayerInferenceServer, msgs: list[bytes]) -> list:
    async def go() -> list:
        reader = asyncio.StreamReader()
        reader.feed_data(b"".join([encode_message(WireMessageType.HELLO, _hello()), *msgs]))
        reader.feed_eof()
        w = _Writer()
        await server._handle_client(reader, w)  # type: ignore[arg-type]
        out = asyncio.StreamReader()
        out.feed_data(bytes(w.buf))
        out.feed_eof()
        envs = []
        while (env := await read_envelope(out)) is not None:
            envs.append(env)
        return envs

    return asyncio.run(go())


def _server(cfg: AssistConfig | None = None, preferred: int = 0) -> MultiplayerInferenceServer:
    cfg = cfg or AssistConfig(human_first_grace_s=0.0, defer_poll_s=0.0)
    return MultiplayerInferenceServer(DummyPolicyBackend(preferred_action_index=preferred), HandshakeExpectation(),
                                      port=0, assist=cfg)


def _decision(spob: bytes, seat: int, n: int, mode: str = "partner", rid: int = 1, **extra) -> bytes:
    return encode_message(WireMessageType.DECISION_REQUEST, _req(rid, seat, n, mode, **extra), spob)


def test_server_hello_reports_assist_config_and_no_global_for_m1_style_backend() -> None:
    reader_msgs: list[bytes] = []
    envs = _run(_server(), reader_msgs)
    ack = envs[0].meta
    assert ack["ok"] and ack["coop_assist"]["follow_human_map"] is True and ack["global_actions"] is False
    assert ack["dtype"] == "fp32"


def test_server_follows_human_map_vote_in_3_seat_mixed_game() -> None:
    # Seats: 0 host (human), 1 friend (human), 2 AI partner. Human 1 voted node 2; policy prefers node 0.
    spob = map_frame(3, 2, [[], [], [1]])
    envs = _run(_server(), [_decision(spob, 2, 3)])
    rep = envs[1].meta
    assert envs[1].msg_type == WireMessageType.DECISION_REPLY
    assert rep["action_index"] == 2
    assert rep["assist"]["override"] == "follow_human_map" and rep["assist"]["policy_action_index"] == 0


def test_server_advisor_mode_is_never_overridden_or_deferred() -> None:
    spob = map_frame(2, 0, [[], [1]])
    cfg = AssistConfig(human_first_grace_s=30.0, defer_poll_s=0.0)
    envs = _run(_server(cfg), [_decision(spob, 0, 2, mode="advisor")])
    rep = envs[1].meta
    assert envs[1].msg_type == WireMessageType.DECISION_REPLY
    assert rep["action_index"] == 0 and "assist" not in rep


def test_server_avoids_human_treasure_relic() -> None:
    spob = treasure_frame(2, 1, [[0], [], []])
    envs = _run(_server(), [_decision(spob, 1, 2)])
    rep = envs[1].meta
    assert rep["action_index"] != 0 and rep["assist"]["override"] == "avoid_human_treasure"


def test_server_follow_disabled_by_config() -> None:
    spob = map_frame(2, 1, [[], [0]])
    cfg = AssistConfig(follow_human_map=False, follow_human_event=False, human_first_grace_s=0.0)
    envs = _run(_server(cfg), [_decision(spob, 1, 2)])
    assert envs[1].meta["action_index"] == 0 and "assist" not in envs[1].meta


def test_server_defers_until_human_votes_then_decides() -> None:
    cfg = AssistConfig(human_first_grace_s=30.0, defer_poll_s=0.0)
    server = _server(cfg)
    envs = _run(server, [_decision(map_frame(2, 1, [[], []]), 1, 2, rid=7)])
    assert envs[1].msg_type == WireMessageType.ERROR
    assert envs[1].meta["code"] == "awaiting_human" and envs[1].meta["request_id"] == 7
    # Human seat 0 now voted node 1 -> answered immediately, following the human.
    envs2 = _run(server, [_decision(map_frame(2, 1, [[], [0]]), 1, 2, rid=8)])
    assert envs2[1].msg_type == WireMessageType.DECISION_REPLY and envs2[1].meta["action_index"] == 1


def test_server_defer_grace_expiry_and_all_ai_team() -> None:
    cfg = AssistConfig(human_first_grace_s=5.0, defer_poll_s=0.0)
    server = _server(cfg)
    clock = [100.0]
    server._clock = lambda: clock[0]
    spob = map_frame(2, 1, [[], []])
    assert _run(server, [_decision(spob, 1, 2)])[1].meta["code"] == "awaiting_human"
    clock[0] = 106.0
    assert _run(server, [_decision(spob, 1, 2)])[1].msg_type == WireMessageType.DECISION_REPLY
    # All-AI team (both seats sent partner requests) -> never deferred.
    server2 = _server(cfg)
    spob0 = map_frame(2, 0, [[], []])
    envs = _run(server2, [_decision(spob, 1, 2, rid=1), _decision(spob0, 0, 2, rid=2), _decision(spob, 1, 2, rid=3)])
    by_id = {e.meta["request_id"]: e.msg_type for e in envs[1:]}
    assert by_id[1] == WireMessageType.ERROR  # seat 0 not yet known as AI -> treated as human
    assert by_id[2] == WireMessageType.DECISION_REPLY and by_id[3] == WireMessageType.DECISION_REPLY


def test_server_run_started_resets_seat_roles() -> None:
    server = _server()
    _run(server, [_decision(map_frame(3, 2, [[], []]), 2, 3)])
    assert server.seat_roles.ai_seats == frozenset({2})
    _run(server, [encode_message(WireMessageType.STATE_EVENT, {"event": "run_started", "seat": -1})])
    assert server.seat_roles.ai_seats == frozenset()


def test_server_rejects_unnegotiated_global_actions() -> None:
    from spire_coop.mod_bridge.perspective import KIND_COMBAT, build_synthetic_spob

    spob = build_synthetic_spob(kind=KIND_COMBAT, n_seats=2, acting_seat=0,
                                actions=[[3, 0, -1, -1, -1, 0, 0], [3, 1, -1, -1, -1, 0, 0]])
    envs = _run(_server(), [_decision(spob, 0, 2, global_actions=True)])
    assert envs[1].msg_type == WireMessageType.ERROR and envs[1].meta["code"] == "invalid_request"


def test_cli_flags_parse_into_assist_config() -> None:
    from spire_coop.mod_bridge.server import assist_config_from_args, build_arg_parser

    a = build_arg_parser().parse_args([])
    cfg = assist_config_from_args(a)
    assert cfg.follow_human_map and cfg.follow_human_event and cfg.avoid_treasure_collision
    assert a.device == "auto" and a.dtype == "auto"
    b = build_arg_parser().parse_args(["--no-follow-human", "--no-avoid-treasure-collision", "--human-first-grace-s", "0"])
    cfg_b = assist_config_from_args(b)
    assert not cfg_b.follow_human_map and not cfg_b.avoid_treasure_collision and cfg_b.human_first_grace_s == 0.0
    with pytest.raises(SystemExit):
        main(["--checkpoint", "x.pt"])  # --vocab-dir missing -> argparse error, never binds a port
    assert np.isfinite(cfg.defer_poll_s)


def test_server_skips_deferral_for_clients_that_gate_humans_themselves() -> None:
    cfg = AssistConfig(human_first_grace_s=30.0, defer_poll_s=0.0)
    spob = map_frame(2, 1, [[], [0]])
    envs = _run(_server(cfg), [_decision(map_frame(2, 1, [[], []]), 1, 2, rid=1, human_seats=[0]),
                               _decision(spob, 1, 2, rid=2, human_seats=[0])])
    assert [e.msg_type for e in envs[1:]] == [WireMessageType.DECISION_REPLY] * 2
    assert envs[2].meta["assist"]["override"] == "follow_human_map"
