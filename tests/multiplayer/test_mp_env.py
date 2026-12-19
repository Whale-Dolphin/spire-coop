#!/usr/bin/env python3
"""Unit & Leak Tests for mp_env.py and mp_batched.py (pure CPU, fast, no SpireHost needed)."""
from __future__ import annotations

from spire_coop.config import default_coop_panels_dir, default_vocab_path
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["WANDB_MODE"] = "disabled"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pytest

from spire.host import ActionRejected, Host
from spire.proto import Frame, ResetCmd, frame_problems
from spire.schema import (
    CALC_N_COLS,
    FORECAST_N_COLS,
    FRAME_MAGIC,
    GLOBAL_LEN,
    HEADER_LEN,
    N_COLS,
    N_TABLES,
    PUB_V2_N_COLS,
    SCHEMA_VERSION,
    STRUCT_REF_N_COLS,
    ActionCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    EventFlag,
    ForecastCol,
    FrameFlag,
    G,
    H,
    IntentCol,
    ItemZone,
    Kind,
    MapNodeCol,
    MapNodeFlag,
    MsgType,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    PowerCol,
    PubParentMenuCol,
    PubRunCol,
    RelicCol,
    Result,
    SeatCol,
    Table,
    TerminalReason,
    Verb,
    ViewMode,
    Zone,
)
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Vocab

from spire_coop.evaluation.panels_n1000 import BAND_HI as MP_PANEL_INT_HI, BAND_LO as MP_PANEL_INT_LO, lineup_from_seed
from spire_coop.evaluation.mp_batched import (
    load_completed_jsonl,
    summarize_records,
)
from spire_coop.multiplayer.env.mp_env import (
    WAIT_HOST_ACTION,
    HelperAiConfig,
    HelperAiType,
    IntentAction,
    MpEnvConfig,
    MultiplayerEnv,
    PrivateScreenSnapshot,
    SeatAssignment,
    build_frame_from_parts,
    build_intent_from_logits,
    canonicalize_frame_for_seat,
    sample_seat_assignments,
    strip_frame_trailers,
)

VOCAB_PATH = default_vocab_path()


@pytest.fixture(scope="module")
def vocab() -> Vocab:
    return Vocab.load(VOCAB_PATH)


# ============================================================================
# Synthetic Multi-Seat Frame Builder & Scripted MockHost
# ============================================================================


def make_synthetic_frame(
    vocab: Vocab,
    *,
    n_seats: int = 4,
    chars: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "FOOL"),
    kind: Kind = Kind.COMBAT,
    acting_seat: int = -1,
    in_combat: bool = True,
    combat_round: int = 1,
    total_floor: int = 3,
    act_index: int = 0,
    room_type: int = 1,
    step_id: int = 0,
    episode_id: int = 1,
    msg_type: MsgType = MsgType.OBS,
    result: Result = Result.IN_PROGRESS,
    terminal_reason: TerminalReason = TerminalReason.NONE,
    abort_reason: int = 0,
    seat_alive: tuple[int, ...] | None = None,
    seat_hp: tuple[int, ...] | None = None,
    seat_ready: tuple[int, ...] | None = None,
    seat_screens: tuple[int, ...] | None = None,
    seat_statuses: tuple[int, ...] | None = None,
    actions: list[tuple[int, int, int, int, int, int, int]] | None = None,
    options: list[list[int]] | None = None,
    extra_cards: list[list[int]] | None = None,
    extra_relics: list[list[int]] | None = None,
    extra_potions: list[list[int]] | None = None,
    event_id: int = 0,
    event_page_key: int = 0,
    event_flags: int = 0,
    include_trailers: bool = True,
    pub_parent_rows: list[list[int]] | None = None,
    compute_hashes: bool = True,
) -> Frame:
    hdr = np.zeros(HEADER_LEN, dtype=np.int32)
    hdr[int(H.MAGIC)] = FRAME_MAGIC
    hdr[int(H.SCHEMA_VERSION)] = SCHEMA_VERSION
    hdr[int(H.MSG_TYPE)] = int(msg_type)
    hdr[int(H.VOCAB_HASH)] = vocab.hash
    hdr[int(H.CATALOG_HASH)] = 0
    hdr[int(H.EPISODE_ID)] = episode_id
    hdr[int(H.STEP_ID)] = step_id
    hdr[int(H.FLAGS)] = int(FrameFlag.TEAM_VIEW) | (int(FrameFlag.TERMINAL) if msg_type == MsgType.TERMINAL else 0)
    hdr[int(H.RESULT)] = int(result)

    gl = np.zeros(GLOBAL_LEN, dtype=np.int32)
    gl[int(G.KIND)] = int(kind)
    gl[int(G.N_SEATS)] = n_seats
    gl[int(G.VIEW_MODE)] = int(ViewMode.TEAM)
    gl[int(G.VIEW_SEAT)] = -1
    gl[int(G.ACTING_SEAT)] = acting_seat
    gl[int(G.ASCENSION)] = 10
    gl[int(G.ACT_INDEX)] = act_index
    gl[int(G.TOTAL_FLOOR)] = total_floor
    gl[int(G.ROOM_TYPE)] = room_type
    gl[int(G.IN_COMBAT)] = int(in_combat)
    gl[int(G.COMBAT_ROUND)] = combat_round if in_combat else 0
    gl[int(G.EVENT_ID)] = event_id
    gl[int(G.EVENT_PAGE_KEY)] = event_page_key
    gl[int(G.EVENT_FLAGS)] = event_flags
    gl[int(G.LAST_WON_TOTAL_FLOOR)] = -1
    if msg_type == MsgType.TERMINAL:
        gl[int(G.TERMINAL_REASON)] = int(terminal_reason)
        gl[int(G.ABORT_REASON)] = int(abort_reason)
        gl[int(G.POLICY_DECISIONS)] = step_id

    alive_t = seat_alive if seat_alive is not None else tuple(1 for _ in range(n_seats))
    hp_t = seat_hp if seat_hp is not None else tuple(50 + s * 5 for s in range(n_seats))
    ready_t = seat_ready if seat_ready is not None else tuple(0 for _ in range(n_seats))
    scr_t = seat_screens if seat_screens is not None else tuple(int(kind) for _ in range(n_seats))
    sta_t = seat_statuses if seat_statuses is not None else tuple(0 for _ in range(n_seats))
    gl[int(G.PLAYERS_ALIVE)] = sum(alive_t)
    if n_seats > 1:
        for s in range(n_seats):
            gl[int(G.SEAT_SCREEN0) + s] = scr_t[s]
            gl[int(G.SEAT_STATUS0) + s] = sta_t[s]

    tables = [np.zeros((0, N_COLS[t]), dtype=np.int32) for t in range(N_TABLES)]

    # SEATS
    seats = np.zeros((n_seats, N_COLS[int(Table.SEATS)]), dtype=np.int32)
    for s in range(n_seats):
        cid = int(vocab["character"].index[chars[s]])
        seats[s, int(SeatCol.SEAT)] = s
        seats[s, int(SeatCol.CHARACTER_ID)] = cid
        seats[s, int(SeatCol.CREATURE_ROW)] = s if in_combat else -1
        seats[s, int(SeatCol.PRIVATE_VISIBLE)] = 1
        seats[s, int(SeatCol.ALIVE)] = alive_t[s]
        seats[s, int(SeatCol.HP)] = hp_t[s]
        seats[s, int(SeatCol.MAX_HP)] = 80
        seats[s, int(SeatCol.GOLD)] = 99 + 10 * s
        seats[s, int(SeatCol.ENERGY)] = 3 if in_combat else -1
        seats[s, int(SeatCol.MAX_ENERGY)] = 3
        seats[s, int(SeatCol.READY_TO_END_TURN)] = ready_t[s]
        seats[s, int(SeatCol.HAND_COUNT)] = 1 if in_combat else 0
    tables[int(Table.SEATS)] = seats

    # CREATURES + INTENTS (in combat: n_seats players + 1 enemy)
    if in_combat:
        cre = np.zeros((n_seats + 1, N_COLS[int(Table.CREATURES)]), dtype=np.int32)
        for s in range(n_seats):
            cre[s, int(CreatureCol.KIND)] = int(CreatureKind.PLAYER)
            cre[s, int(CreatureCol.SEAT)] = s
            cre[s, int(CreatureCol.POS)] = s
            cre[s, int(CreatureCol.MODEL_ID)] = int(vocab["character"].index[chars[s]])
            cre[s, int(CreatureCol.HP)] = hp_t[s]
            cre[s, int(CreatureCol.MAX_HP)] = 80
            cre[s, int(CreatureCol.ALIVE)] = alive_t[s]
            cre[s, int(CreatureCol.HITTABLE)] = alive_t[s]
            cre[s, int(CreatureCol.POWER_OFF)] = -1
            cre[s, int(CreatureCol.INTENT_OFF)] = -1
        # Enemy row = n_seats
        cre[n_seats, int(CreatureCol.KIND)] = int(CreatureKind.ENEMY)
        cre[n_seats, int(CreatureCol.SEAT)] = -1
        cre[n_seats, int(CreatureCol.POS)] = 0
        cre[n_seats, int(CreatureCol.MODEL_ID)] = 2
        cre[n_seats, int(CreatureCol.HP)] = 40
        cre[n_seats, int(CreatureCol.MAX_HP)] = 40
        cre[n_seats, int(CreatureCol.ALIVE)] = 1
        cre[n_seats, int(CreatureCol.HITTABLE)] = 1
        cre[n_seats, int(CreatureCol.POWER_OFF)] = -1
        cre[n_seats, int(CreatureCol.INTENT_OFF)] = 0
        cre[n_seats, int(CreatureCol.INTENT_CNT)] = 1
        tables[int(Table.CREATURES)] = cre

        intents = np.zeros((1, N_COLS[int(Table.INTENTS)]), dtype=np.int32)
        intents[0, int(IntentCol.OWNER_ROW)] = n_seats
        intents[0, int(IntentCol.IDX)] = 0
        intents[0, int(IntentCol.INTENT_TYPE)] = 1
        intents[0, int(IntentCol.HITS)] = 1
        for s in range(4):
            intents[0, int(IntentCol.DMG_SEAT0) + s] = (10 + 3 * s) if s < n_seats else -1
        tables[int(Table.INTENTS)] = intents

    # CARDS
    card_rows: list[list[int]] = []
    if in_combat:
        for s in range(n_seats):
            row = [0] * N_COLS[int(Table.CARDS)]
            row[int(CardCol.ZONE)] = int(Zone.HAND)
            row[int(CardCol.SEAT)] = s
            row[int(CardCol.POS)] = 0
            row[int(CardCol.COUNT)] = 1
            row[int(CardCol.CARD_ID)] = 2 + s
            row[int(CardCol.ENERGY_COST)] = 1
            row[int(CardCol.VAR_OFF)] = -1
            row[int(CardCol.LINK_ROW)] = -1
            card_rows.append(row)
    if extra_cards:
        card_rows.extend(extra_cards)
    if card_rows:
        tables[int(Table.CARDS)] = np.array(card_rows, dtype=np.int32)

    if extra_relics:
        tables[int(Table.RELICS)] = np.array(extra_relics, dtype=np.int32)
    if extra_potions:
        tables[int(Table.POTIONS)] = np.array(extra_potions, dtype=np.int32)
    if options:
        tables[int(Table.OPTIONS)] = np.array(options, dtype=np.int32)

    # MAP_NODES (at least 1 node so Tokenizer.route_summary is always happy)
    mn = np.zeros((1, N_COLS[int(Table.MAP_NODES)]), dtype=np.int32)
    mn[0, int(MapNodeCol.ROW)] = 0
    mn[0, int(MapNodeCol.COL)] = 0
    mn[0, int(MapNodeCol.POINT_TYPE)] = 1
    mn[0, int(MapNodeCol.FLAGS)] = int(MapNodeFlag.VOTE_SEAT0) if n_seats > 1 else 0
    tables[int(Table.MAP_NODES)] = mn
    hdr[int(H.FLAGS)] |= int(FrameFlag.HAS_MAP)

    # ACTIONS
    if actions is None and msg_type == MsgType.OBS:
        actions = []
        if in_combat:
            for s in range(n_seats):
                if alive_t[s] and not ready_t[s]:
                    # END_TURN
                    actions.append((int(Verb.END_TURN), s, -1, -1, -1, 0, 0))
                    # PLAY_CARD
                    actions.append((int(Verb.PLAY_CARD), s, int(Table.CARDS), s, n_seats, 0, 0))
            actions.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4], r[5]))
        else:
            s_act = acting_seat if acting_seat >= 0 else 0
            actions.append((int(Verb.PROCEED), s_act, -1, -1, -1, 0, 0))
    if actions:
        tables[int(Table.ACTIONS)] = np.array(actions, dtype=np.int32)

    # Optional trailers (FORECAST + CALC + STRUCT_REF + PUB_V2)
    fc = calc = sr = pv2 = None
    if include_trailers:
        fc = np.zeros((1 if in_combat else 0, FORECAST_N_COLS), dtype=np.int32)
        if in_combat:
            fc[0, int(ForecastCol.OWNER_ROW)] = n_seats
            for s in range(4):
                fc[0, int(ForecastCol.DMG_SEAT0) + s] = (10 + 3 * s) if s < n_seats else -1
        turn = np.zeros((0, CALC_N_COLS[0]), dtype=np.int32)
        foe = np.zeros((0, CALC_N_COLS[1]), dtype=np.int32)
        route = np.zeros((0, CALC_N_COLS[2]), dtype=np.int32)
        calc = (turn, foe, route)
        sr = np.zeros((0, STRUCT_REF_N_COLS), dtype=np.int32)
        pr = np.zeros((1, PUB_V2_N_COLS[0]), dtype=np.int32)
        pr[0, int(PubRunCol.UNK_PROB_MONSTER)] = 10000
        ppm = (
            np.array(pub_parent_rows, dtype=np.int32)
            if pub_parent_rows
            else np.zeros((0, PUB_V2_N_COLS[5]), dtype=np.int32)
        )
        pv2 = [
            pr,
            np.zeros((0, PUB_V2_N_COLS[1]), dtype=np.int32),
            np.zeros((0, PUB_V2_N_COLS[2]), dtype=np.int32),
            np.zeros((0, PUB_V2_N_COLS[3]), dtype=np.int32),
            np.zeros((0, PUB_V2_N_COLS[4]), dtype=np.int32),
            ppm,
        ]

    return build_frame_from_parts(
        hdr,
        gl,
        tables,
        forecast=fc,
        calc=calc,
        struct_refs=sr,
        pub_v2=pv2,
        compute_hashes=compute_hashes,
    )


class ScriptedMockHost(Host):
    """Minimal in-memory Host for deterministic unit testing of MultiplayerEnv."""

    def __init__(self, frames: list[Frame], reject_on_step: int | None = None) -> None:
        super().__init__(reset_timeout=5.0, step_timeout=5.0)
        self._frames = list(frames)
        self._idx = 0
        self._reject_on_step = reject_on_step
        self.received_actions: list[tuple[int, int]] = []
        self.reset_cmds: list[ResetCmd] = []

    def _send(self, message: bytes) -> None:
        pass

    def _recv(self, timeout: float) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def reset_with(self, cmd: ResetCmd) -> Frame:
        self.reset_cmds.append(cmd)
        self._idx = 0
        fr = self._frames[self._idx]
        self.last_frame = fr
        return fr

    def step(self, action_index: int, *, step_id: int | None = None) -> Frame:
        sid = 0 if step_id is None else int(step_id)
        if self._reject_on_step is not None and len(self.received_actions) == self._reject_on_step:
            err = np.zeros(HEADER_LEN + GLOBAL_LEN + N_TABLES * 5, dtype=np.int32)
            err[int(H.MAGIC)] = FRAME_MAGIC
            err[int(H.SCHEMA_VERSION)] = SCHEMA_VERSION
            err[int(H.MSG_TYPE)] = int(MsgType.ERROR)
            err[int(H.N_TABLES)] = N_TABLES
            err[int(H.GLOBAL_LEN)] = GLOBAL_LEN
            err[int(H.FRAME_BYTES)] = err.size * 4
            err[HEADER_LEN + 0] = 1  # BAD_INDEX
            raise ActionRejected(1, self._frames[self._idx], self._frames[self._idx])
        self.received_actions.append((sid, int(action_index)))
        self._idx = min(self._idx + 1, len(self._frames) - 1)
        fr = self._frames[self._idx]
        self.last_frame = fr
        return fr


# ============================================================================
# 1. Combat Union Splitting, Ego-Frame Rotation & Round-Robin Order
# ============================================================================


def test_combat_union_splitting_and_ego_canonicalization(vocab: Vocab) -> None:
    f0 = make_synthetic_frame(vocab, n_seats=4, step_id=0)
    f1 = make_synthetic_frame(vocab, n_seats=4, step_id=1)
    f2 = make_synthetic_frame(vocab, n_seats=4, step_id=2)
    f3 = make_synthetic_frame(vocab, n_seats=4, step_id=3)
    ft = make_synthetic_frame(
        vocab, n_seats=4, step_id=4, msg_type=MsgType.TERMINAL, result=Result.WIN, terminal_reason=TerminalReason.WIN,
        actions=[],
    )
    host = ScriptedMockHost([f0, f1, f2, f3, ft])
    env = MultiplayerEnv(host, vocab, MpEnvConfig(enable_wait=False, comm_enabled=False))
    obs, term = env.reset(seed=12345, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"), ascension=10)
    assert term is None and obs is not None

    seen_seats = []
    while obs is not None:
        seen_seats.append(obs.seat)
        assert not obs.has_wait
        assert obs.ego_frame.gvals[int(G.ACTING_SEAT)] == 0
        # Verify ego_frame passes SpireHost's strict frame_problems checker!
        assert frame_problems(obs.ego_frame) == []
        # Verify SEATS[0] is this seat's character & INTENTS.DMG_SEAT0 is this seat's damage
        seats_tbl = obs.ego_frame.table(Table.SEATS)
        assert int(seats_tbl[0, int(SeatCol.CHARACTER_ID)]) == obs.character_id
        intents = obs.ego_frame.table(Table.INTENTS)
        assert int(intents[0, int(IntentCol.DMG_SEAT0)]) == 10 + 3 * obs.seat
        # Every action in ego_frame belongs to relative seat 0 and maps back to obs.seat in raw_frame
        assert obs.ego_frame.n_actions == len(obs.legal_host_actions)
        for ha in obs.legal_host_actions:
            assert int(obs.raw_frame.actions[ha, int(ActionCol.SEAT)]) == obs.seat
        obs, done, info = env.step(0)
        assert info.host_stepped and not info.is_wait
        if done:
            assert info.terminal is not None and info.terminal.outcome == "win"
            break

    assert seen_seats == [0, 1, 2, 3]
    assert len(host.received_actions) == 4


# ============================================================================
# 2. WAIT Action & Deadlock Prevention
# ============================================================================


def test_wait_action_and_deadlock_prevention(vocab: Vocab) -> None:
    # 3 active seats: 0, 1, 2; seat 3 already ended turn
    f0 = make_synthetic_frame(vocab, n_seats=4, step_id=0, seat_ready=(0, 0, 0, 1))
    f1 = make_synthetic_frame(vocab, n_seats=4, step_id=1, seat_ready=(0, 0, 0, 1))
    ft = make_synthetic_frame(
        vocab, n_seats=4, step_id=2, msg_type=MsgType.TERMINAL, result=Result.WIN, terminal_reason=TerminalReason.WIN,
        actions=[],
    )
    host = ScriptedMockHost([f0, f1, ft])
    env = MultiplayerEnv(host, vocab, MpEnvConfig(enable_wait=True, comm_enabled=False))
    obs, _ = env.reset(seed=77, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"))
    assert obs is not None and obs.seat == 0 and obs.has_wait and obs.wait_action_index == len(obs.legal_host_actions)

    # Seat 0 chooses WAIT -> host NOT stepped, advances to seat 1
    obs1, done, info0 = env.step(obs.wait_action_index)
    assert not done and info0.is_wait and not info0.host_stepped and info0.host_action == WAIT_HOST_ACTION
    assert len(host.received_actions) == 0
    assert obs1 is not None and obs1.seat == 1 and obs1.has_wait
    # Seat 1 sees relative seat 3 (= abs seat 0) waiting!
    assert obs1.waiting_rel_seats[obs1.abs_to_rel_seat[0]] is True

    # Seat 1 chooses WAIT -> host still NOT stepped, advances to seat 2
    obs2, done, info1 = env.step(obs1.wait_action_index)
    assert not done and info1.is_wait and not info1.host_stepped
    assert len(host.received_actions) == 0
    assert obs2 is not None and obs2.seat == 2
    # DEADLOCK GUARD: seat 0 & 1 are WAIT, seat 3 ended turn -> seat 2 MUST NOT be allowed to WAIT!
    assert obs2.has_wait is False
    assert obs2.wait_action_index is None

    # Seat 2 takes a real action -> host IS stepped, wait set clears, seat 0 gets asked again with WAIT legal!
    obs3, done, info2 = env.step(0)
    assert not done and not info2.is_wait and info2.host_stepped
    assert len(host.received_actions) == 1
    assert obs3 is not None and obs3.seat == 0 and obs3.has_wait is True
    assert not any(obs3.waiting_rel_seats)


def test_wait_disabled_when_single_active_seat_or_ooc(vocab: Vocab) -> None:
    # Only seat 2 alive/active in combat -> no WAIT
    f_solo_cb = make_synthetic_frame(vocab, n_seats=4, step_id=0, seat_ready=(1, 1, 0, 1))
    # OOC SHOP for seat 1 -> no WAIT
    f_shop = make_synthetic_frame(vocab, n_seats=4, step_id=1, kind=Kind.SHOP, acting_seat=1, in_combat=False)
    ft = make_synthetic_frame(
        vocab, n_seats=4, step_id=2, msg_type=MsgType.TERMINAL, result=Result.WIN, terminal_reason=TerminalReason.WIN,
        actions=[],
    )
    host = ScriptedMockHost([f_solo_cb, f_shop, ft])
    env = MultiplayerEnv(host, vocab, MpEnvConfig(enable_wait=True, comm_enabled=False))
    obs, _ = env.reset(seed=9, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"))
    assert obs is not None and obs.seat == 2 and obs.has_wait is False
    obs2, _, _ = env.step(0)
    assert obs2 is not None and obs2.seat == 1 and obs2.kind == int(Kind.SHOP) and obs2.has_wait is False


# ============================================================================
# 3. H5-2 Ordering & MEND Target Seat Rotation
# ============================================================================


def test_h5_2_ordering_and_mend_aux_rotation(vocab: Vocab) -> None:
    mend_key = int(vocab["rest_option"].index["MEND"])
    # Seat 2 on REST with MEND targeting seats 0, 1, 3
    opt = [0] * N_COLS[int(Table.OPTIONS)]
    opt[int(OptionCol.KIND)] = int(OptionKind.REST_OPTION)
    opt[int(OptionCol.SEAT)] = 2
    opt[int(OptionCol.POS)] = 0
    opt[int(OptionCol.KEY_ID)] = mend_key
    opt[int(OptionCol.REF_TABLE)] = -1
    opt[int(OptionCol.REF_ROW)] = -1
    opt[int(OptionCol.VAR_OFF)] = -1
    opt[int(OptionCol.REF_OFF)] = -1
    mend_actions = [
        (int(Verb.CHOOSE_OPTION), 2, int(Table.OPTIONS), 0, -1, 0, 0),
        (int(Verb.CHOOSE_OPTION), 2, int(Table.OPTIONS), 0, -1, 1, 0),
        (int(Verb.CHOOSE_OPTION), 2, int(Table.OPTIONS), 0, -1, 3, 0),
    ]
    f_rest = make_synthetic_frame(
        vocab, n_seats=4, kind=Kind.REST, acting_seat=2, in_combat=False, options=[opt], actions=mend_actions
    )
    ego, mapping = canonicalize_frame_for_seat(f_rest, viewer_seat=2, mend_key_id=mend_key, compute_hashes=True)
    assert frame_problems(ego) == []
    # In relative seat coords for viewer=2: abs 3 -> rel 1, abs 0 -> rel 2, abs 1 -> rel 3
    # Sorted canonically by aux: rel targets must be [1, 2, 3], mapping back to raw indices [2, 0, 1]
    assert ego.actions[:, int(ActionCol.AUX)].tolist() == [1, 2, 3]
    assert mapping == (2, 0, 1)


# ============================================================================
# 4. Communication Mode Leak Tests (OFF = Zero Leak, ON = Must Reflect)
# ============================================================================


def _make_private_screen_frame(
    vocab: Vocab,
    *,
    kind: Kind,
    acting_seat: int,
    variant: int,
    step_id: int = 0,
    floor: int = 4,
) -> Frame:
    """Create two distinct variants (variant=0 vs variant=1) of a seat's private screen."""
    opts: list[list[int]] = []
    extra_cards: list[list[int]] = []
    extra_relics: list[list[int]] = []
    event_id = 0
    event_page = 0
    pub_parent: list[list[int]] = []

    if kind == Kind.CARD_REWARD:
        c = [0] * N_COLS[int(Table.CARDS)]
        c[int(CardCol.ZONE)] = int(Zone.OFFER)
        c[int(CardCol.SEAT)] = acting_seat
        c[int(CardCol.POS)] = 0
        c[int(CardCol.COUNT)] = 1
        c[int(CardCol.CARD_ID)] = 10 + variant * 7
        c[int(CardCol.VAR_OFF)] = -1
        c[int(CardCol.LINK_ROW)] = -1
        extra_cards.append(c)
    elif kind == Kind.SHOP:
        o = [0] * N_COLS[int(Table.OPTIONS)]
        o[int(OptionCol.KIND)] = int(OptionKind.SHOP_ENTRY)
        o[int(OptionCol.SEAT)] = acting_seat
        o[int(OptionCol.PRICE)] = 50 + variant * 40
        o[int(OptionCol.REF_TABLE)] = int(Table.RELICS)
        o[int(OptionCol.REF_ROW)] = 0
        o[int(OptionCol.VAR_OFF)] = -1
        o[int(OptionCol.REF_OFF)] = -1
        opts.append(o)
        r = [0] * N_COLS[int(Table.RELICS)]
        r[int(RelicCol.SEAT)] = acting_seat
        r[int(RelicCol.ZONE)] = int(ItemZone.OFFER)
        r[int(RelicCol.RELIC_ID)] = 5 + variant * 9
        r[int(RelicCol.VAR_OFF)] = -1
        extra_relics.append(r)
        pm = [0] * PUB_V2_N_COLS[5]
        pm[int(PubParentMenuCol.PARENT_KIND)] = int(Kind.SHOP)
        pm[int(PubParentMenuCol.ITEM_KIND)] = 6
        pm[int(PubParentMenuCol.PRICE)] = 50 + variant * 40
        pub_parent.append(pm)
    elif kind == Kind.REST:
        o = [0] * N_COLS[int(Table.OPTIONS)]
        o[int(OptionCol.KIND)] = int(OptionKind.REST_OPTION)
        o[int(OptionCol.SEAT)] = acting_seat
        o[int(OptionCol.KEY_ID)] = 1 + variant
        o[int(OptionCol.REF_TABLE)] = -1
        o[int(OptionCol.REF_ROW)] = -1
        o[int(OptionCol.VAR_OFF)] = -1
        o[int(OptionCol.REF_OFF)] = -1
        opts.append(o)
    elif kind == Kind.EVENT:
        event_id = 3 + variant * 5
        event_page = 2 + variant
        o = [0] * N_COLS[int(Table.OPTIONS)]
        o[int(OptionCol.KIND)] = int(OptionKind.EVENT_OPTION)
        o[int(OptionCol.SEAT)] = acting_seat
        o[int(OptionCol.KEY_ID)] = 4 + variant * 3
        o[int(OptionCol.REF_TABLE)] = -1
        o[int(OptionCol.REF_ROW)] = -1
        o[int(OptionCol.VAR_OFF)] = -1
        o[int(OptionCol.REF_OFF)] = -1
        opts.append(o)

    return make_synthetic_frame(
        vocab,
        n_seats=4,
        kind=kind,
        acting_seat=acting_seat,
        in_combat=False,
        total_floor=floor,
        room_type=2,
        step_id=step_id,
        seat_screens=(int(Kind.MAP), int(kind), int(Kind.MAP), int(Kind.MAP)),
        options=opts or None,
        extra_cards=extra_cards or None,
        extra_relics=extra_relics or None,
        event_id=event_id,
        event_page_key=event_page,
        event_flags=0,  # non-shared private event
        pub_parent_rows=pub_parent or None,
    )


@pytest.mark.parametrize("priv_kind", [Kind.CARD_REWARD, Kind.SHOP, Kind.REST, Kind.EVENT])
def test_comm_mode_private_screen_leak_and_sensitivity(vocab: Vocab, priv_kind: Kind) -> None:
    """Test BOTH:
    (a) Live foreign private screen while viewer=0 observes;
    (b) Sequential OOC room cache (seat 1 visits private screen, then seat 0 decides on its own screen in same room).
    OFF => bit-exact zero leak; ON => strictly reflects the change.
    """
    f_seat1_A = _make_private_screen_frame(vocab, kind=priv_kind, acting_seat=1, variant=0, step_id=0)
    f_seat1_B = _make_private_screen_frame(vocab, kind=priv_kind, acting_seat=1, variant=1, step_id=0)
    # Next frame in the SAME room/floor: seat 0 decides on MAP (identical public state in A and B!)
    f_seat0_map = make_synthetic_frame(
        vocab,
        n_seats=4,
        kind=Kind.MAP,
        acting_seat=0,
        in_combat=False,
        total_floor=4,
        room_type=2,
        step_id=1,
        seat_screens=(int(Kind.MAP), int(Kind.MAP), int(Kind.MAP), int(Kind.MAP)),
    )

    for comm_on in (False, True):
        env_A = MultiplayerEnv(
            ScriptedMockHost([f_seat1_A, f_seat0_map]),
            vocab,
            MpEnvConfig(enable_wait=False, comm_enabled=comm_on),
        )
        env_B = MultiplayerEnv(
            ScriptedMockHost([f_seat1_B, f_seat0_map]),
            vocab,
            MpEnvConfig(enable_wait=False, comm_enabled=comm_on),
        )
        env_A.reset(seed=100, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"))
        env_B.reset(seed=100, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"))

        # (a) Live inspection from seat 0's perspective while seat 1 is on its private screen
        live_A = env_A.make_observation_for_seat(0)
        live_B = env_B.make_observation_for_seat(0)
        if not comm_on:
            assert live_A.teammate_private_screens == {}
            assert live_B.teammate_private_screens == {}
            assert live_A.ego_frame.payload == live_B.ego_frame.payload
            assert live_A.actor_fingerprint() == live_B.actor_fingerprint()
        else:
            assert 1 in live_A.teammate_private_screens and 1 in live_B.teammate_private_screens
            assert live_A.actor_fingerprint() != live_B.actor_fingerprint()

        # (b) Seat 1 finishes its step, now seat 0 is asked on MAP in the same room
        obs0_A, _, _ = env_A.step(0)
        obs0_B, _, _ = env_B.step(0)
        assert obs0_A is not None and obs0_B is not None and obs0_A.seat == 0 and obs0_B.seat == 0
        if not comm_on:
            assert obs0_A.teammate_private_screens == {}
            assert obs0_A.actor_fingerprint() == obs0_B.actor_fingerprint()
        else:
            assert 1 in obs0_A.teammate_private_screens
            assert obs0_A.actor_fingerprint() != obs0_B.actor_fingerprint()


def test_comm_mode_teammate_intent_leak_and_sensitivity(vocab: Vocab) -> None:
    f0 = make_synthetic_frame(vocab, n_seats=4, step_id=0)
    for comm_on in (False, True):
        env_A = MultiplayerEnv(ScriptedMockHost([f0]), vocab, MpEnvConfig(enable_wait=True, comm_enabled=comm_on))
        env_B = MultiplayerEnv(ScriptedMockHost([f0]), vocab, MpEnvConfig(enable_wait=True, comm_enabled=comm_on))
        obs_A, _ = env_A.reset(seed=202, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"))
        obs_B, _ = env_B.reset(seed=202, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"))
        assert obs_A is not None and obs_B is not None

        obs_mate1 = env_A.make_observation_for_seat(1)
        intent_A = build_intent_from_logits(obs_mate1, np.array([5.0, 1.0, -2.0]), top_k=2)
        intent_B = build_intent_from_logits(obs_mate1, np.array([1.0, 5.0, -2.0]), top_k=2)
        env_A.set_teammate_intent(1, intent_A)
        env_B.set_teammate_intent(1, intent_B)

        cur_A = env_A.current_obs
        cur_B = env_B.current_obs
        assert cur_A is not None and cur_B is not None
        if not comm_on:
            assert cur_A.teammate_intents == {}
            assert cur_B.teammate_intents == {}
            assert cur_A.actor_fingerprint() == cur_B.actor_fingerprint()
        else:
            assert 1 in cur_A.teammate_intents and 1 in cur_B.teammate_intents
            assert cur_A.teammate_intents[1].top_k[0].local_action == 0
            assert cur_B.teammate_intents[1].top_k[0].local_action == 1
            assert cur_A.actor_fingerprint() != cur_B.actor_fingerprint()


# ============================================================================
# 5. Helper AI Distribution, Replacement Flag & Non-Leak
# ============================================================================


def test_helper_ai_sampling_distribution(vocab: Vocab) -> None:
    cfg = HelperAiConfig(enabled=True, old_ckpt_pool=("ckpt_a", "ckpt_b"))
    rng = np.random.default_rng(42)
    cids = [int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT", "DEFECT", "FOOL")]
    cnames = ("IRONCLAD", "SILENT", "DEFECT", "FOOL")

    counts: Counter[HelperAiType] = Counter()
    eps_seen: Counter[float] = Counter()
    main_seats: Counter[int] = Counter()
    n_trials = 3000
    for _ in range(n_trials):
        ms, assigns = sample_seat_assignments(cids, cnames, cfg, rng)
        main_seats[ms] += 1
        for a in assigns:
            if a.is_main:
                assert a.helper_type == HelperAiType.MAIN
            else:
                counts[a.helper_type] += 1
                if a.helper_type == HelperAiType.EPS_RANDOM:
                    eps_seen[a.epsilon] += 1
                if a.helper_type == HelperAiType.OLD_CKPT:
                    assert a.old_ckpt_id in ("ckpt_a", "ckpt_b")

    tot = sum(counts.values())
    assert abs(counts[HelperAiType.CLEAN] / tot - 0.40) < 0.025
    assert abs(counts[HelperAiType.EPS_RANDOM] / tot - 0.30) < 0.025
    assert abs(counts[HelperAiType.SUBOPTIMAL] / tot - 0.15) < 0.020
    assert abs(counts[HelperAiType.OLD_CKPT] / tot - 0.15) < 0.020
    assert set(eps_seen.keys()) == {0.05, 0.10, 0.20}
    assert set(main_seats.keys()) == {0, 1, 2, 3}


def test_helper_ai_perturbation_and_pg_mask(vocab: Vocab) -> None:
    f0 = make_synthetic_frame(vocab, n_seats=4, step_id=0)
    # Give seat 0..3 explicit helper types and test each
    cids = [int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT", "DEFECT", "FOOL")]
    assigns = (
        SeatAssignment(0, cids[0], "IRONCLAD", True, HelperAiType.MAIN),
        SeatAssignment(1, cids[1], "SILENT", False, HelperAiType.EPS_RANDOM, epsilon=1.0),
        SeatAssignment(2, cids[2], "DEFECT", False, HelperAiType.SUBOPTIMAL, suboptimal_mode="rank_2_3"),
        SeatAssignment(3, cids[3], "FOOL", False, HelperAiType.OLD_CKPT, old_ckpt_id="ckpt_old"),
    )
    env = MultiplayerEnv(ScriptedMockHost([f0]), vocab, MpEnvConfig(enable_wait=True, comm_enabled=False), rng_seed=7)
    env.reset(seed=55, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"), seat_assignments=assigns)

    # Helper AI info MUST NOT leak into SeatObservation
    env_clean = MultiplayerEnv(ScriptedMockHost([f0]), vocab, MpEnvConfig(enable_wait=True, comm_enabled=False), rng_seed=7)
    env_clean.reset(seed=55, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"), main_seat=0)
    assert env.make_observation_for_seat(0).actor_fingerprint() == env_clean.make_observation_for_seat(0).actor_fingerprint()

    logits = np.array([10.0, 5.0, 1.0])  # n_actions = 3 (END_TURN, PLAY_CARD, WAIT)

    # Seat 0 (MAIN): never replaced
    p0 = env.perturb_action(env.make_observation_for_seat(0), logits, greedy=True)
    assert p0.executed_action == 0 and not p0.action_replaced and p0.pg_mask

    # Seat 1 (EPS_RANDOM with eps=1.0): always replaced
    p1 = env.perturb_action(env.make_observation_for_seat(1), logits, greedy=True)
    assert p1.action_replaced and not p1.pg_mask and p1.replacement_reason == "eps_random"

    # Seat 2 (SUBOPTIMAL rank_2_3): always picks rank 2 or 3 (action 1 or 2), never rank 1 (action 0)
    obs2 = env.make_observation_for_seat(2)
    picked2 = {env.perturb_action(obs2, logits, greedy=True).executed_action for _ in range(50)}
    assert picked2 == {1, 2}
    p2 = env.perturb_action(obs2, logits, greedy=True)
    assert p2.action_replaced and not p2.pg_mask and p2.replacement_reason == "suboptimal_rank_2_3"

    # Seat 3 (OLD_CKPT): always marked action_replaced=True, pg_mask=False
    p3 = env.perturb_action(env.make_observation_for_seat(3), logits, greedy=True)
    assert p3.action_replaced and not p3.pg_mask and p3.replacement_reason == "old_ckpt"


# ============================================================================
# 6. Trailer Stripping & Real SpireNet Tokenizer Compatibility
# ============================================================================


def test_trailer_stripping_and_spire_tokenizer(vocab: Vocab) -> None:
    f_full = make_synthetic_frame(vocab, n_seats=4, step_id=0, include_trailers=True)
    assert int(f_full.header[int(H.N_TABLES)]) == 27  # 16 + 1 + 3 + 1 + 6

    ego, _ = canonicalize_frame_for_seat(f_full, viewer_seat=2, compute_hashes=True)
    assert frame_problems(ego) == []

    # SILENT (795): 20 tables
    f_silent = strip_frame_trailers(ego, keep_structured_refs=False, keep_public_inputs_v2=False, compute_hashes=True)
    assert int(f_silent.header[int(H.N_TABLES)]) == 20
    assert frame_problems(f_silent) == []
    tok_silent = Tokenizer(
        vocab,
        TokenizerConfig(
            forecast=True, calc=True, route_summary=True, map_tokens="no_combat", coop_features=True, mend_target=True
        ),
    )
    s_silent = tok_silent.encode(f_silent)
    assert s_silent.n_actions == ego.n_actions

    # DEFECT (6939): 21 tables
    f_defect = strip_frame_trailers(ego, keep_structured_refs=True, keep_public_inputs_v2=False, compute_hashes=True)
    assert int(f_defect.header[int(H.N_TABLES)]) == 21
    assert frame_problems(f_defect) == []
    tok_defect = Tokenizer(
        vocab,
        TokenizerConfig(
            forecast=True,
            calc=True,
            route_summary=True,
            map_tokens="no_combat",
            coop_features=True,
            mend_target=True,
            structured_obs=True,
        ),
    )
    s_defect = tok_defect.encode(f_defect)
    assert s_defect.n_actions == ego.n_actions

    # IRONCLAD/FOOL/REGENT/NECRO (15131): 27 tables
    tok_full = Tokenizer(
        vocab,
        TokenizerConfig(
            forecast=True,
            calc=True,
            route_summary=True,
            map_tokens="no_combat",
            coop_features=True,
            mend_target=True,
            structured_obs=True,
            public_inputs_v2=True,
        ),
    )
    s_full = tok_full.encode(ego)
    assert s_full.n_actions == ego.n_actions


# ============================================================================
# 7. Error Classification, Per-Seat Death Tracking & Eval Resume
# ============================================================================


@pytest.mark.parametrize(
    "res,tr,expected_outcome",
    [
        (Result.WIN, TerminalReason.WIN, "win"),
        (Result.LOSS, TerminalReason.DEATH, "loss"),
        (Result.ABORTED, TerminalReason.ABORTED, "error"),
        (Result.LOSS, TerminalReason.DECISION_CAP, "error"),
        (Result.LOSS, TerminalReason.COMBAT_TURN_CAP, "error"),
    ],
)
def test_terminal_error_classification(vocab: Vocab, res: Result, tr: TerminalReason, expected_outcome: str) -> None:
    f0 = make_synthetic_frame(vocab, n_seats=2, chars=("IRONCLAD", "SILENT"), step_id=0, total_floor=10)
    ft = make_synthetic_frame(
        vocab,
        n_seats=2,
        chars=("IRONCLAD", "SILENT"),
        step_id=1,
        total_floor=10,
        msg_type=MsgType.TERMINAL,
        result=res,
        terminal_reason=tr,
        seat_alive=(0, 0) if res == Result.LOSS else (1, 1),
        seat_hp=(0, 0) if res == Result.LOSS else (40, 35),
        actions=[],
    )
    env = MultiplayerEnv(ScriptedMockHost([f0, ft]), vocab, MpEnvConfig(enable_wait=False, comm_enabled=False))
    obs, _ = env.reset(seed=1, characters=("IRONCLAD", "SILENT"))
    assert obs is not None
    _, done, info = env.step(0)
    assert done and info.terminal is not None
    assert info.terminal.outcome == expected_outcome
    if expected_outcome == "error":
        assert info.terminal.error_message is not None and not info.terminal.won


def test_action_rejected_classified_as_error(vocab: Vocab) -> None:
    f0 = make_synthetic_frame(vocab, n_seats=2, chars=("IRONCLAD", "SILENT"), step_id=0)
    env = MultiplayerEnv(ScriptedMockHost([f0], reject_on_step=0), vocab, MpEnvConfig(enable_wait=False))
    env.reset(seed=1, characters=("IRONCLAD", "SILENT"))
    _, done, info = env.step(0)
    assert done and info.terminal is not None and info.terminal.outcome == "error"
    assert "ACTION_REJECTED" in (info.terminal.error_message or "")


def test_seat_death_and_revival_tracking(vocab: Vocab) -> None:
    # Floor 5: both alive; Floor 5 next frame: seat 1 dies; Floor 6: seat 1 revived; Floor 12: team wipe
    f0 = make_synthetic_frame(vocab, n_seats=2, chars=("IRONCLAD", "SILENT"), step_id=0, total_floor=5, seat_alive=(1, 1))
    f1 = make_synthetic_frame(vocab, n_seats=2, chars=("IRONCLAD", "SILENT"), step_id=1, total_floor=5, seat_alive=(1, 0), seat_hp=(40, 0))
    f2 = make_synthetic_frame(vocab, n_seats=2, chars=("IRONCLAD", "SILENT"), step_id=2, total_floor=6, seat_alive=(1, 1), seat_hp=(40, 30))
    ft = make_synthetic_frame(
        vocab,
        n_seats=2,
        chars=("IRONCLAD", "SILENT"),
        step_id=3,
        total_floor=12,
        msg_type=MsgType.TERMINAL,
        result=Result.LOSS,
        terminal_reason=TerminalReason.DEATH,
        seat_alive=(0, 0),
        seat_hp=(0, 0),
        actions=[],
    )
    env = MultiplayerEnv(ScriptedMockHost([f0, f1, f2, ft]), vocab, MpEnvConfig(enable_wait=False))
    env.reset(seed=5, characters=("IRONCLAD", "SILENT"))
    for _ in range(3):
        _, done, info = env.step(0)
    assert done and info.terminal is not None
    assert info.terminal.seat_all_death_floors == ((12,), (5, 12))
    assert info.terminal.seat_death_floors == (12, 12)


def test_terminal_win_post_architect_zero_hp_not_counted_as_death(vocab: Vocab) -> None:
    """SpireHost TERMINAL(WIN) after Architect can have ALIVE=0, HP=0; must preserve last live OBS HP/alive."""
    f0 = make_synthetic_frame(vocab, n_seats=2, chars=("IRONCLAD", "SILENT"), step_id=0, total_floor=49, seat_alive=(1, 1), seat_hp=(52, 41))
    ft = make_synthetic_frame(
        vocab,
        n_seats=2,
        chars=("IRONCLAD", "SILENT"),
        step_id=1,
        total_floor=49,
        msg_type=MsgType.TERMINAL,
        result=Result.WIN,
        terminal_reason=TerminalReason.WIN,
        seat_alive=(0, 0),
        seat_hp=(0, 0),
        actions=[],
    )
    env = MultiplayerEnv(ScriptedMockHost([f0, ft]), vocab, MpEnvConfig(enable_wait=False))
    env.reset(seed=6, characters=("IRONCLAD", "SILENT"))
    _, done, info = env.step(0)
    assert done and info.terminal is not None and info.terminal.outcome == "win"
    assert info.terminal.seat_death_floors == (None, None)
    assert info.terminal.seat_all_death_floors == ((), ())
    assert info.terminal.seat_final_alive == (True, True)
    assert info.terminal.seat_final_hp == (52, 41)


def test_critic_private_screens_isolated_from_seat_obs(vocab: Vocab) -> None:
    """When comm_enabled=False, SeatObservation MUST NOT expose teammate private screens,
    while env.critic_private_screens() MUST return all seats' private screens (read-only)."""
    f_seat1_shop = _make_private_screen_frame(vocab, kind=Kind.SHOP, acting_seat=1, variant=0, step_id=0)
    f_seat0_map = make_synthetic_frame(
        vocab,
        n_seats=4,
        kind=Kind.MAP,
        acting_seat=0,
        in_combat=False,
        total_floor=4,
        room_type=2,
        step_id=1,
        seat_screens=(int(Kind.MAP), int(Kind.MAP), int(Kind.MAP), int(Kind.MAP)),
    )
    env = MultiplayerEnv(
        ScriptedMockHost([f_seat1_shop, f_seat0_map]),
        vocab,
        MpEnvConfig(enable_wait=False, comm_enabled=False),
    )
    obs1, _ = env.reset(seed=321, characters=("IRONCLAD", "SILENT", "DEFECT", "FOOL"))
    assert obs1 is not None and obs1.seat == 1

    # While seat 1 is on SHOP, advance to seat 0's MAP decision in the same room
    obs0, done, _ = env.step(0)
    assert not done and obs0 is not None and obs0.seat == 0
    assert obs0.comm_enabled is False
    # Actor observation MUST NOT contain teammate private screens
    assert obs0.teammate_private_screens == {}
    # Centralized Critic view MUST contain seat 1's private SHOP snapshot and be read-only
    c_priv = env.critic_private_screens()
    assert 1 in c_priv
    assert c_priv[1].kind == int(Kind.SHOP)
    assert c_priv[1].options.shape[0] == 1
    assert c_priv[1].offer_relics.shape[0] == 1
    with pytest.raises(TypeError):
        c_priv[0] = c_priv[1]  # type: ignore[index]


def test_terminal_result_name_distinguishes_aborted_and_step_cap(vocab: Vocab) -> None:
    # 1. Host ABORTED -> result_name == "ABORTED"
    f0 = make_synthetic_frame(vocab, n_seats=2, chars=("IRONCLAD", "SILENT"), step_id=0)
    f_abort = make_synthetic_frame(
        vocab,
        n_seats=2,
        chars=("IRONCLAD", "SILENT"),
        step_id=1,
        msg_type=MsgType.TERMINAL,
        result=Result.ABORTED,
        terminal_reason=TerminalReason.ABORTED,
        actions=[],
    )
    env_a = MultiplayerEnv(ScriptedMockHost([f0, f_abort]), vocab, MpEnvConfig(enable_wait=False))
    env_a.reset(seed=10, characters=("IRONCLAD", "SILENT"))
    _, done, info_a = env_a.step(0)
    assert done and info_a.terminal is not None
    assert info_a.terminal.outcome == "error" and info_a.terminal.result_name == "ABORTED"

    # 2. Host DECISION_CAP -> result_name == "STEP_CAP"
    f_dcap = make_synthetic_frame(
        vocab,
        n_seats=2,
        chars=("IRONCLAD", "SILENT"),
        step_id=1,
        msg_type=MsgType.TERMINAL,
        result=Result.LOSS,
        terminal_reason=TerminalReason.DECISION_CAP,
        actions=[],
    )
    env_d = MultiplayerEnv(ScriptedMockHost([f0, f_dcap]), vocab, MpEnvConfig(enable_wait=False))
    env_d.reset(seed=11, characters=("IRONCLAD", "SILENT"))
    _, done, info_d = env_d.step(0)
    assert done and info_d.terminal is not None
    assert info_d.terminal.outcome == "error" and info_d.terminal.result_name == "STEP_CAP"

    # 3. Python max_host_steps cap -> result_name == "STEP_CAP"
    f1 = make_synthetic_frame(vocab, n_seats=2, chars=("IRONCLAD", "SILENT"), step_id=1)
    env_c = MultiplayerEnv(ScriptedMockHost([f0, f1]), vocab, MpEnvConfig(enable_wait=False, max_host_steps=1))
    env_c.reset(seed=12, characters=("IRONCLAD", "SILENT"))
    _, done, info_c = env_c.step(0)
    assert done and info_c.terminal is not None
    assert info_c.terminal.outcome == "error" and info_c.terminal.result_name == "STEP_CAP"
    assert info_c.terminal.result_name != info_a.terminal.result_name


def test_eval_panel_and_resume_logic() -> None:
    # Verify deterministic lineup from seed
    w = MP_PANEL_INT_LO + 123456789
    assert lineup_from_seed(w, 4) == lineup_from_seed(w, 4)
    assert len(lineup_from_seed(w, 4)) == 4
    assert len(lineup_from_seed(w, 2)) == 2
    assert len(lineup_from_seed(w, 1)) == 1

    # Verify generated panels exist and satisfy [2^60, 2^61)
    pdir = default_coop_panels_dir()
    all_seeds: set[str] = set()
    for s in (1, 2, 3, 4):
        p = pdir / f"mp_eval_s{s}_n1000.json"
        assert p.is_file(), f"Missing generated panel {p}"
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["n_seats"] == s and len(d["episodes"]) == 1000
        for ep in d["episodes"]:
            assert MP_PANEL_INT_LO <= ep["wire_int"] < MP_PANEL_INT_HI
            assert tuple(ep["lineup"]) == lineup_from_seed(ep["wire_int"], s)
            assert ep["seed"] not in all_seeds
            all_seeds.add(ep["seed"])

    # Verify JSONL resume tolerates corrupt trailing line and separates errors from losses
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "test.jsonl"
        rows = [
            {"n_seats": 4, "seed": "A", "outcome": "win", "final_floor": 49, "host_decisions": 1000, "env_decisions": 1000, "elapsed_s": 10.0},
            {"n_seats": 4, "seed": "B", "outcome": "loss", "final_floor": 20, "host_decisions": 500, "env_decisions": 500, "elapsed_s": 5.0},
            {"n_seats": 4, "seed": "C", "outcome": "error", "error": "ABORTED", "final_floor": 8, "host_decisions": 100, "env_decisions": 100, "elapsed_s": 1.0},
        ]
        jp.write_text("\n".join(json.dumps(r) for r in rows) + "\n{truncated_corrupt_line\n", encoding="utf-8")
        loaded = load_completed_jsonl(jp)
        assert len(loaded) == 3
        summ = summarize_records(list(loaded.values()), seat_cond_mode="override_sp")
        assert summ["wins"] == 1 and summ["losses"] == 1 and summ["errors"] == 1
        assert summ["n_valid"] == 2 and summ["win_rate_valid"] == 0.5
