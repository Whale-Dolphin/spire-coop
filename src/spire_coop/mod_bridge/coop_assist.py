"""Human-lead co-op assist for AI partner seats (map / shared-event / treasure votes).

Reads the public vote bits SpireHost's encoder already writes into every SPOB frame
(erratum H5, no C# change needed):
  - MAP:      `Table.MAP_NODES` FLAGS bits 4..7  (`MapNodeFlag.VOTE_SEAT0..3`)
  - EVENT:    `Table.OPTIONS`   FLAGS bits 7..10 (`OptionFlag.VOTE_SEAT0..3`), shared pages only
  - TREASURE: `Table.OPTIONS`   FLAGS bits 7..10 on `OptionKind.TREASURE_RELIC` rows
plus `G.SEAT_STATUS0..3` (`SeatStatus.VOTED_*`) as a second "this seat has voted" source.

Policy (partner mode only; advisor output is never touched):
  - follow_human_map / follow_human_event: pick the legal vote action with the most human votes
    (ties broken by the policy's own probability).
  - avoid_human_treasure / avoid_teammate_treasure: never pick a relic another seat already voted
    for while an un-voted relic is still legal.
  - human-first deferral: while some human seat has not voted yet on such a screen, the server
    answers the request with a paced ERROR so the mod retries with a fresh frame, until the grace
    period for that screen expires.

Zero torch / game dependencies (same constants style as `perspective.py`).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from spire_coop.mod_bridge.perspective import (
    ACT_SRC_ROW,
    ACT_SRC_TABLE,
    ACT_VERB,
    ACTIONS_N_COLS,
    ACTIONS_TABLE_ID,
    DIR_OFFSET_WORDS,
    DIR_STRIDE,
    GLOBAL_WORDS,
    HEADER_WORDS,
)

# Mirrors spire.schema (verified against it in tests/mod_bridge/test_coop_assist.py).
KIND_MAP = 1
KIND_EVENT = 6
KIND_TREASURE = 9
TREASURE_PHASE_RELIC = 2
VERB_TRAVEL = 6
VERB_CHOOSE_OPTION = 11
TABLE_MAP_NODES = 10
TABLE_OPTIONS = 12
MAP_NODE_FLAGS_COL = 5
OPTION_KIND_COL = 0
OPTION_FLAGS_COL = 4
OPTION_KIND_EVENT = 1
OPTION_KIND_TREASURE_RELIC = 6
MAP_VOTE_SHIFT = 4
OPTION_VOTE_SHIFT = 7
EVENT_FLAG_SHARED = 1 << 0
EVENT_FLAG_FINISHED = 1 << 2
SEAT_STATUS_VOTED_MAP = 1 << 1
SEAT_STATUS_VOTED_SHARED_EVENT = 1 << 3
SEAT_STATUS_VOTED_TREASURE = 1 << 4

GL_KIND = 0
GL_KIND_SUB = 1
GL_N_SEATS = 2
GL_ACTING_SEAT = 5
GL_ACT_INDEX = 8
GL_TOTAL_FLOOR = 11
GL_EVENT_ID = 31
GL_EVENT_PAGE_KEY = 32
GL_EVENT_FLAGS = 33
GL_TREASURE_PHASE = 37
GL_SEAT_STATUS0 = 56

SCREEN_MAP = "map"
SCREEN_EVENT = "event"
SCREEN_TREASURE = "treasure"

REASON_FOLLOW_MAP = "follow_human_map"
REASON_FOLLOW_EVENT = "follow_human_event"
REASON_AVOID_HUMAN_TREASURE = "avoid_human_treasure"
REASON_AVOID_TEAMMATE_TREASURE = "avoid_teammate_treasure"


@dataclass(frozen=True)
class AssistConfig:
    follow_human_map: bool = True
    follow_human_event: bool = True
    avoid_treasure_collision: bool = True
    # Seconds a partner seat waits for humans to vote first on one vote screen (0 = never wait).
    human_first_grace_s: float = 20.0
    # Delay before answering a deferred request; the mod re-asks with a fresh frame right after.
    defer_poll_s: float = 1.0

    def screen_enabled(self, screen_kind: str) -> bool:
        if screen_kind == SCREEN_MAP:
            return self.follow_human_map
        if screen_kind == SCREEN_EVENT:
            return self.follow_human_event
        if screen_kind == SCREEN_TREASURE:
            return self.avoid_treasure_collision
        return False

    def to_json(self) -> dict[str, Any]:
        return {
            "follow_human_map": self.follow_human_map,
            "follow_human_event": self.follow_human_event,
            "avoid_treasure_collision": self.avoid_treasure_collision,
            "human_first_grace_s": self.human_first_grace_s,
        }


@dataclass(frozen=True)
class VoteScreen:
    kind: str
    n_seats: int
    acting_seat: int
    # Per SPOB action row: seat bitmask voting for that row's node/option; None = not a vote action.
    row_votes: tuple[int | None, ...]
    voted_seats: frozenset[int]
    screen_key: tuple[int, ...]


@dataclass(frozen=True)
class AssistDecision:
    action_index: int
    reason: str
    changed: bool
    policy_action_index: int
    detail: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "override": self.reason,
            "changed": self.changed,
            "policy_action_index": self.policy_action_index,
            **self.detail,
        }


def _seats_of(mask: int) -> list[int]:
    return [s for s in range(4) if mask & (1 << s)]


def _read_table(mv: memoryview, table_id: int) -> tuple[int, int, int]:
    off = (DIR_OFFSET_WORDS + table_id * DIR_STRIDE) * 4
    _tid, n_rows, n_cols, byte_off, _h = struct.unpack_from("<5i", mv, off)
    return n_rows, n_cols, byte_off


def _cell(mv: memoryview, byte_off: int, n_cols: int, row: int, col: int) -> int:
    return struct.unpack_from("<i", mv, byte_off + (row * n_cols + col) * 4)[0]


def parse_vote_screen(spob: bytes) -> VoteScreen | None:
    """Returns the vote view of a multi-seat MAP / shared EVENT / TREASURE-relic frame, else None.

    Assumes `spob` already passed `inspect_spob` (bounds/hash checked by the server).
    """
    mv = memoryview(spob)
    glob = struct.unpack_from(f"<{GLOBAL_WORDS}i", mv, HEADER_WORDS * 4)
    n_seats = int(glob[GL_N_SEATS])
    if n_seats <= 1:
        return None
    kind = int(glob[GL_KIND])
    if kind == KIND_MAP:
        screen, status_bit = SCREEN_MAP, SEAT_STATUS_VOTED_MAP
    elif kind == KIND_EVENT:
        ev_flags = int(glob[GL_EVENT_FLAGS])
        if not (ev_flags & EVENT_FLAG_SHARED) or (ev_flags & EVENT_FLAG_FINISHED):
            return None
        screen, status_bit = SCREEN_EVENT, SEAT_STATUS_VOTED_SHARED_EVENT
    elif kind == KIND_TREASURE:
        if int(glob[GL_KIND_SUB]) != TREASURE_PHASE_RELIC and int(glob[GL_TREASURE_PHASE]) != TREASURE_PHASE_RELIC:
            return None
        screen, status_bit = SCREEN_TREASURE, SEAT_STATUS_VOTED_TREASURE
    else:
        return None

    seat_mask = (1 << min(n_seats, 4)) - 1
    voted_bits = 0
    if screen == SCREEN_MAP:
        n_nodes, node_cols, node_off = _read_table(mv, TABLE_MAP_NODES)
        node_votes = [
            (_cell(mv, node_off, node_cols, r, MAP_NODE_FLAGS_COL) >> MAP_VOTE_SHIFT) & seat_mask
            for r in range(n_nodes)
        ]
        voted_bits = 0
        for v in node_votes:
            voted_bits |= v
        opt_votes: list[int] = []
        opt_kinds: list[int] = []
    else:
        n_opts, opt_cols, opt_off = _read_table(mv, TABLE_OPTIONS)
        want_kind = OPTION_KIND_EVENT if screen == SCREEN_EVENT else OPTION_KIND_TREASURE_RELIC
        opt_kinds = [_cell(mv, opt_off, opt_cols, r, OPTION_KIND_COL) for r in range(n_opts)]
        opt_votes = [
            (_cell(mv, opt_off, opt_cols, r, OPTION_FLAGS_COL) >> OPTION_VOTE_SHIFT) & seat_mask
            for r in range(n_opts)
        ]
        for k, v in zip(opt_kinds, opt_votes):
            if k == want_kind:
                voted_bits |= v
        node_votes = []

    for s in range(min(n_seats, 4)):
        if int(glob[GL_SEAT_STATUS0 + s]) & status_bit:
            voted_bits |= 1 << s

    n_act, act_cols, act_off = _read_table(mv, ACTIONS_TABLE_ID)
    if act_cols != ACTIONS_N_COLS:
        return None
    row_votes: list[int | None] = []
    for r in range(n_act):
        verb = _cell(mv, act_off, act_cols, r, ACT_VERB)
        src_table = _cell(mv, act_off, act_cols, r, ACT_SRC_TABLE)
        src_row = _cell(mv, act_off, act_cols, r, ACT_SRC_ROW)
        vote: int | None = None
        if screen == SCREEN_MAP:
            if verb == VERB_TRAVEL and src_table == TABLE_MAP_NODES and 0 <= src_row < len(node_votes):
                vote = node_votes[src_row]
        elif verb == VERB_CHOOSE_OPTION and src_table == TABLE_OPTIONS and 0 <= src_row < len(opt_votes):
            if opt_kinds[src_row] == want_kind:
                vote = opt_votes[src_row]
        row_votes.append(vote)

    if not any(v is not None for v in row_votes):
        return None
    key = (
        kind,
        int(glob[GL_KIND_SUB]),
        int(glob[GL_ACT_INDEX]),
        int(glob[GL_TOTAL_FLOOR]),
        int(glob[GL_EVENT_ID]) if screen == SCREEN_EVENT else 0,
        int(glob[GL_EVENT_PAGE_KEY]) if screen == SCREEN_EVENT else 0,
    )
    return VoteScreen(
        kind=screen,
        n_seats=n_seats,
        acting_seat=int(glob[GL_ACTING_SEAT]),
        row_votes=tuple(row_votes),
        voted_seats=frozenset(_seats_of(voted_bits)),
        screen_key=key,
    )


class SeatRoles:
    """Tracks which absolute seats are AI partners vs humans, with zero C# changes.

    A seat that sends a `mode="partner"` request is an AI partner; a seat that sends
    `mode="advisor"` is the local human. Every other seat in `0..n_seats-1` is treated as human
    (remote friends never talk to this server). An explicit `human_seats` / `ai_seats` list in
    the request (newer mods) overrides the inference.
    """

    def __init__(self) -> None:
        self._ai: set[int] = set()
        self._advisor: set[int] = set()
        self._explicit_human: frozenset[int] | None = None

    def reset(self) -> None:
        self._ai.clear()
        self._advisor.clear()
        self._explicit_human = None

    def note_request(self, seat: int, mode: str, meta: Mapping[str, Any]) -> None:
        if mode == "partner":
            self._ai.add(int(seat))
            self._advisor.discard(int(seat))
        elif mode == "advisor" and int(seat) not in self._ai:
            self._advisor.add(int(seat))
        humans = meta.get("human_seats")
        if isinstance(humans, list):
            self._explicit_human = frozenset(int(s) for s in humans if isinstance(s, int))
        ais = meta.get("ai_seats")
        if isinstance(ais, list):
            self._ai.update(int(s) for s in ais if isinstance(s, int))

    @property
    def ai_seats(self) -> frozenset[int]:
        return frozenset(self._ai)

    def human_seats(self, n_seats: int) -> frozenset[int]:
        if self._explicit_human is not None:
            return frozenset(s for s in self._explicit_human if 0 <= s < n_seats)
        return frozenset(s for s in range(n_seats) if s not in self._ai)


def pending_human_seats(screen: VoteScreen, human_seats: Iterable[int]) -> frozenset[int]:
    return frozenset(s for s in human_seats if s != screen.acting_seat and s not in screen.voted_seats)


def should_defer_for_humans(
    screen: VoteScreen | None,
    human_seats: frozenset[int],
    *,
    first_seen_s: float,
    now_s: float,
    cfg: AssistConfig,
) -> bool:
    """True while some human has not voted on this vote screen and its grace period is running."""
    if screen is None or cfg.human_first_grace_s <= 0 or not cfg.screen_enabled(screen.kind):
        return False
    if not pending_human_seats(screen, human_seats):
        return False
    return (now_s - first_seen_s) < cfg.human_first_grace_s


def _best_by_prob(rows: Sequence[int], probs: Sequence[float]) -> int:
    return max(rows, key=lambda r: (float(probs[r]) if r < len(probs) else 0.0, -r))


def apply_coop_assist(
    screen: VoteScreen | None,
    *,
    policy_action_index: int,
    probs: Sequence[float],
    human_seats: frozenset[int],
    cfg: AssistConfig,
) -> AssistDecision | None:
    """Returns the overriding decision for a partner seat, or None when the policy stands."""
    if screen is None or not cfg.screen_enabled(screen.kind):
        return None
    acting = screen.acting_seat
    human_mask = 0
    for s in human_seats:
        if s != acting and 0 <= s < 4:
            human_mask |= 1 << s
    legal_vote_rows = [r for r, v in enumerate(screen.row_votes) if v is not None and r < len(probs) and probs[r] > 0.0]
    if not legal_vote_rows:
        return None

    if screen.kind in (SCREEN_MAP, SCREEN_EVENT):
        scored = [(bin(screen.row_votes[r] & human_mask).count("1"), r) for r in legal_vote_rows]
        top = max(score for score, _ in scored)
        if top <= 0:
            return None
        best_rows = [r for score, r in scored if score == top]
        chosen = _best_by_prob(best_rows, probs)
        reason = REASON_FOLLOW_MAP if screen.kind == SCREEN_MAP else REASON_FOLLOW_EVENT
        return AssistDecision(
            action_index=chosen,
            reason=reason,
            changed=chosen != policy_action_index,
            policy_action_index=policy_action_index,
            detail={"human_votes": top, "human_seats_voted": _seats_of(screen.row_votes[chosen] & human_mask)},
        )

    # TREASURE: never collide with a relic another seat already claimed.
    others_mask = ((1 << min(screen.n_seats, 4)) - 1) & ~(1 << acting if 0 <= acting < 4 else 0)
    taken = [r for r in legal_vote_rows if screen.row_votes[r] & others_mask]
    free = [r for r in legal_vote_rows if not (screen.row_votes[r] & others_mask)]
    if not taken or policy_action_index not in taken:
        return None
    if not free:
        # Every legal relic is already claimed: keep the policy pick instead of stalling the room.
        return None
    chosen = _best_by_prob(free, probs)
    claimed_by = screen.row_votes[policy_action_index] & others_mask
    reason = REASON_AVOID_HUMAN_TREASURE if claimed_by & human_mask else REASON_AVOID_TEAMMATE_TREASURE
    return AssistDecision(
        action_index=chosen,
        reason=reason,
        changed=True,
        policy_action_index=policy_action_index,
        detail={"masked_action_indices": taken, "claimed_by_seats": _seats_of(claimed_by)},
    )
