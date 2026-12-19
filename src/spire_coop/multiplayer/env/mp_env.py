"""Multiplayer Co-op Environment Wrapper over SpireHost H5 TEAM View.

Implements the specification in `mp_env_interface.md` and Sections 3.2-3.4 of
`multiplayer_design.md` purely in Python without modifying the `spirenet/` repo:

  1. Per-seat decision loop over SpireHost's H5 TEAM frames:
     - Combat union frames (`acting_seat == -1`) are split by `ActionCol.SEAT`
       and queried seat-by-seat in cyclic round-robin order.
     - Optional combat `WAIT` action with strict deadlock prevention: `WAIT` is
       forbidden whenever all other active (alive, non-ended-turn) seats are
       already waiting. Any real host action clears the turn's wait set.
     - Prompts, remote rewards, OOC room screens, and team votes follow H5-2.
  2. Communication mode (`comm_enabled` ON / OFF):
     - OFF: strictly public TEAM-view state only; all foreign-seat private screen
       rows/globals are stripped from `ego_frame`, and `teammate_private_screens`
       / `teammate_intents` are empty.
     - ON: exposes cached/live teammate private screens (card offers, shop, rest,
       non-shared events, rewards, crystal, prompts) and externally supplied
       teammate top-k action intentions + probabilities.
  3. Helper AI mechanism (Design Doc 3.4):
     - Designates one `main_seat` per episode; other seats sample `HelperAiType`
       (`CLEAN` 40%, `EPS_RANDOM` 30%, `SUBOPTIMAL` 15%, `OLD_CKPT` 15%).
     - Tracks `action_replaced` and `pg_mask` on every step so PPO masks policy
       gradient on perturbed/off-policy steps while keeping V/GAE intact.
     - Never exposes `main_seat` or teammate helper types / epsilons in `SeatObservation`.
  4. Binary Frame projection utilities:
     - `canonicalize_frame_for_seat`: rotates all seat indices/masks/damage cols
       so `viewer_seat -> 0`, optionally filters ACTIONS to `viewer_seat` and
       strips foreign private rows.
     - `strip_frame_trailers`: truncates optional trailer tables (20 / 21..26) so
       heterogeneous SpireNet teachers (SILENT 795, DEFECT 6939, others 15131)
       can share a single SpireHost episode cleanly.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from spire.host import ActionRejected, Host, HostError
from spire.proto import Frame, ResetCmd, fnv1a32, parse_frame
from spire.schema import (
    ACTION_SORT_COLS,
    CALC_N_COLS,
    CALC_TABLES,
    DATA_OFFSET,
    DIR_OFFSET,
    DIR_STRIDE,
    FNV_EMPTY_I32,
    FORECAST_N_COLS,
    FORECAST_TABLE,
    GLOBAL_LEN,
    GLOBAL_OFFSET,
    HDRAW_N_COLS,
    HDRAW_TABLE,
    HEADER_LEN,
    N_COLS,
    N_TABLES,
    PUB_V2_N_COLS,
    PUB_V2_TABLES,
    SLICES,
    STRUCT_REF_N_COLS,
    STRUCT_REF_TABLE,
    TRUNCATION_REASONS,
    WORD,
    ActionCol,
    ArrowCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    EventFlag,
    ForecastCol,
    FrameFlag,
    G,
    H,
    HDrawCol,
    IntentCol,
    ItemZone,
    Kind,
    MapNodeCol,
    OptionCol,
    OptionKind,
    OrbCol,
    PotionCol,
    PowerCol,
    PubCardMetaCol,
    PubCardRowExtraCol,
    RefCol,
    RelicCol,
    Result,
    SeatCol,
    StructRefCol,
    Table,
    TerminalReason,
    VarCol,
    Verb,
    ViewMode,
    Zone,
)
from spire.vocab import Vocab

I32 = NDArray[np.int32]

WAIT_HOST_ACTION: int = -1
DEFAULT_MP_RESET_FLAGS: int = 15131
RESET_FLAG_ASK_EVERY_SEAT: int = 1 << 6
RESET_FLAG_OFFER_UNDO_END_TURN: int = 1 << 7

CHARS: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

_PRIVATE_SCREEN_KINDS: frozenset[int] = frozenset(
    {
        int(Kind.CARD_SELECT),
        int(Kind.REWARD),
        int(Kind.CARD_REWARD),
        int(Kind.SHOP),
        int(Kind.REST),
        int(Kind.CONFIRM),
        int(Kind.BUNDLE),
        int(Kind.CRYSTAL),
    }
)

_PRIVATE_GLOBAL_SLOTS: tuple[int, ...] = (
    int(G.PROMPT_KEY),
    int(G.PROMPT_SOURCE_CAT),
    int(G.PROMPT_SOURCE_ID),
    int(G.SEL_MIN),
    int(G.SEL_MAX),
    int(G.SEL_COUNT),
    int(G.SEL_FLAGS),
    int(G.EVENT_ID),
    int(G.EVENT_PAGE_KEY),
    int(G.EVENT_FLAGS),
    int(G.REST_FLAGS),
    int(G.REWARD_FLAGS),
    int(G.SHOP_FLAGS),
    int(G.CARD_REWARD_FLAGS),
    int(G.BUNDLE_FLAGS),
    int(G.CONFIRM_KEY),
    int(G.CRYSTAL_DIVINATIONS),
    int(G.CRYSTAL_TOOL),
    int(G.SEL_ENCHANT_ID),
)

_SHARED_OPTION_KINDS: frozenset[int] = frozenset({int(OptionKind.TREASURE_RELIC)})
_PRIVATE_CARD_ZONES: frozenset[int] = frozenset({int(Zone.OFFER), int(Zone.CHOICE), int(Zone.PREVIEW)})
_TRUNC_SET: frozenset[int] = frozenset(int(x) for x in TRUNCATION_REASONS)
_TERM_REASON_MAP: dict[int, str] = {int(x): x.name for x in TerminalReason}


# ============================================================================
# Enums & Configuration Dataclasses
# ============================================================================


class HelperAiType(str, Enum):
    MAIN = "main"
    CLEAN = "clean"
    EPS_RANDOM = "eps_random"
    SUBOPTIMAL = "suboptimal"
    OLD_CKPT = "old_ckpt"


@dataclass(frozen=True)
class HelperAiConfig:
    """Optional env-side helper AI configuration (default OFF).

    Training pipelines (M1/M2) unify helper AI role sampling and action perturbation
    in the rollout layer (`mp_env_adapter.AuxScheduleConfig` / `select_action_with_aux`),
    so `enabled` defaults to `False` here to prevent dual-layer double perturbation.
    """

    enabled: bool = False
    prob_clean: float = 0.40
    prob_eps_random: float = 0.30
    prob_suboptimal: float = 0.15
    prob_old_ckpt: float = 0.15
    eps_choices: tuple[float, ...] = (0.05, 0.10, 0.20)
    suboptimal_mode: str = "mixed"  # "high_temp" | "rank_2_3" | "mixed"
    suboptimal_temp: float = 2.0
    old_ckpt_pool: tuple[str, ...] = ()
    fixed_main_seat: int | None = None

    def __post_init__(self) -> None:
        if self.suboptimal_mode not in ("high_temp", "rank_2_3", "mixed"):
            raise ValueError(f"invalid suboptimal_mode: {self.suboptimal_mode!r}")
        if self.suboptimal_temp <= 0.0:
            raise ValueError(f"suboptimal_temp must be > 0, got {self.suboptimal_temp}")
        total = self.prob_clean + self.prob_eps_random + self.prob_suboptimal + self.prob_old_ckpt
        if self.enabled and total <= 0.0:
            raise ValueError("helper AI probabilities must sum to > 0")


@dataclass(frozen=True)
class MpEnvConfig:
    enable_wait: bool = True
    comm_enabled: bool | None = True
    comm_open_prob: float = 0.75
    reset_flags: int = DEFAULT_MP_RESET_FLAGS
    ask_every_seat: bool = False
    offer_undo_end_turn: bool = False
    max_host_steps: int = 8000
    max_wait_streak_per_turn: int = 64
    intent_top_k: int = 4
    helper: HelperAiConfig = field(default_factory=HelperAiConfig)
    build_ego_frame: bool = True


# ============================================================================
# Observation, Action, Helper AI & Terminal Dataclasses
# ============================================================================


def _ro_i32(arr: np.ndarray) -> I32:
    out = np.ascontiguousarray(arr, dtype=np.int32).copy()
    out.flags.writeable = False
    return out


def _empty_table(n_cols: int) -> I32:
    a = np.zeros((0, n_cols), dtype=np.int32)
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class PrivateScreenSnapshot:
    abs_seat: int
    rel_seat: int
    kind: int
    kind_sub: int
    floor: int
    act_index: int
    room_type: int
    step_id: int
    event_id: int
    event_page_key: int
    options: I32
    offer_cards: I32
    choice_cards: I32
    offer_relics: I32
    offer_potions: I32
    cells: I32
    refs: I32
    vars: I32

    def with_rel_seat(self, rel_seat: int) -> "PrivateScreenSnapshot":
        if self.rel_seat == rel_seat:
            return self
        return PrivateScreenSnapshot(
            abs_seat=self.abs_seat,
            rel_seat=rel_seat,
            kind=self.kind,
            kind_sub=self.kind_sub,
            floor=self.floor,
            act_index=self.act_index,
            room_type=self.room_type,
            step_id=self.step_id,
            event_id=self.event_id,
            event_page_key=self.event_page_key,
            options=self.options,
            offer_cards=self.offer_cards,
            choice_cards=self.choice_cards,
            offer_relics=self.offer_relics,
            offer_potions=self.offer_potions,
            cells=self.cells,
            refs=self.refs,
            vars=self.vars,
        )

    def digest_into(self, h: "hashlib._Hash") -> None:
        meta = struct.pack(
            "<10i",
            self.abs_seat,
            self.rel_seat,
            self.kind,
            self.kind_sub,
            self.floor,
            self.act_index,
            self.room_type,
            self.step_id,
            self.event_id,
            self.event_page_key,
        )
        h.update(meta)
        for arr in (
            self.options,
            self.offer_cards,
            self.choice_cards,
            self.offer_relics,
            self.offer_potions,
            self.cells,
            self.refs,
            self.vars,
        ):
            h.update(struct.pack("<2i", arr.shape[0], arr.shape[1]))
            h.update(arr.tobytes())


@dataclass(frozen=True)
class IntentAction:
    local_action: int
    host_action: int
    is_wait: bool
    verb: int
    src_table: int
    src_row: int
    tgt_row: int
    aux: int
    prob: float


@dataclass(frozen=True)
class TeammateIntent:
    abs_seat: int
    rel_seat: int
    step_id: int
    valid: bool
    top_k: tuple[IntentAction, ...]

    def digest_into(self, h: "hashlib._Hash") -> None:
        h.update(struct.pack("<4i", self.abs_seat, self.rel_seat, self.step_id, int(self.valid)))
        h.update(struct.pack("<i", len(self.top_k)))
        for ia in self.top_k:
            h.update(
                struct.pack(
                    "<8if",
                    ia.local_action,
                    ia.host_action,
                    int(ia.is_wait),
                    ia.verb,
                    ia.src_table,
                    ia.src_row,
                    ia.tgt_row,
                    ia.aux,
                    float(ia.prob),
                )
            )


@dataclass(frozen=True)
class SeatObservation:
    episode_id: int
    host_step_id: int
    env_step_id: int
    seat: int
    n_seats: int
    character_id: int
    character_name: str
    lineup_rel_char_ids: tuple[int, ...]
    rel_to_abs_seat: tuple[int, ...]
    abs_to_rel_seat: tuple[int, ...]

    ego_frame: Frame
    raw_frame: Frame

    legal_host_actions: tuple[int, ...]
    has_wait: bool
    wait_action_index: int | None
    n_actions: int
    raw_action_mask: NDArray[np.bool_]

    kind: int
    in_combat: bool
    combat_round: int
    total_floor: int
    act_index: int
    public_seat_screens: tuple[int, ...]
    public_seat_statuses: tuple[int, ...]
    waiting_rel_seats: tuple[bool, ...]
    ready_to_end_rel_seats: tuple[bool, ...]

    comm_enabled: bool
    teammate_private_screens: Mapping[int, PrivateScreenSnapshot]
    teammate_intents: Mapping[int, TeammateIntent]
    wait_streak: int = 0
    max_wait_streak: int = 64

    def decode_local_action(self, local_action: int) -> tuple[bool, int]:
        """Return ``(is_wait, host_action_index)`` for a local action index."""
        if not 0 <= local_action < self.n_actions:
            raise ValueError(f"local_action {local_action} out of [0, {self.n_actions})")
        if self.has_wait and local_action == self.wait_action_index:
            return True, WAIT_HOST_ACTION
        return False, self.legal_host_actions[local_action]

    def actor_fingerprint(self) -> bytes:
        """SHA-256 digest of everything visible to this seat's Actor (excluding volatile host_us).

        Used by leak tests:
          - With ``comm_enabled=False``, altering any teammate's private screen or intent MUST
            leave ``actor_fingerprint()`` bit-identical.
          - With ``comm_enabled=True``, altering a teammate's private screen or intent MUST
            change ``actor_fingerprint()``.
        """
        h = hashlib.sha256()
        # Zero out volatile header words (EPISODE_ID, STEP_ID, AUTO_STEPS, HOST_US) on ego_frame
        w = self.ego_frame.words.copy()
        w[int(H.EPISODE_ID)] = 0
        w[int(H.STEP_ID)] = 0
        w[int(H.AUTO_STEPS)] = 0
        w[int(H.HOST_US)] = 0
        h.update(w.tobytes())
        h.update(
            struct.pack(
                "<5i",
                self.seat,
                self.n_seats,
                int(self.has_wait),
                self.n_actions,
                int(self.comm_enabled),
            )
        )
        h.update(bytes(int(b) for b in self.waiting_rel_seats))
        h.update(bytes(int(b) for b in self.ready_to_end_rel_seats))
        h.update(struct.pack(f"<{len(self.public_seat_screens)}i", *self.public_seat_screens))
        h.update(struct.pack(f"<{len(self.public_seat_statuses)}i", *self.public_seat_statuses))
        # Teammate private screens (empty when comm_enabled=False)
        h.update(struct.pack("<i", len(self.teammate_private_screens)))
        for rel_s in sorted(self.teammate_private_screens):
            h.update(struct.pack("<i", rel_s))
            self.teammate_private_screens[rel_s].digest_into(h)
        # Teammate intents (empty when comm_enabled=False)
        h.update(struct.pack("<i", len(self.teammate_intents)))
        for rel_s in sorted(self.teammate_intents):
            h.update(struct.pack("<i", rel_s))
            self.teammate_intents[rel_s].digest_into(h)
        return h.digest()


@dataclass(frozen=True)
class SeatAssignment:
    seat: int
    character_id: int
    character_name: str
    is_main: bool
    helper_type: HelperAiType
    epsilon: float = 0.0
    suboptimal_mode: str = "none"
    suboptimal_temp: float = 1.0
    old_ckpt_id: str | None = None


@dataclass(frozen=True)
class PerturbedAction:
    executed_action: int
    proposed_action: int
    action_replaced: bool
    pg_mask: bool
    replacement_reason: str
    executed_differs_from_proposed: bool
    behavior_logp: float | None = None


@dataclass(frozen=True)
class TerminalInfo:
    outcome: str  # "win" | "loss" | "error"
    won: bool
    result_name: str
    terminal_reason: str
    abort_reason: int
    error_message: str | None
    final_floor: int
    final_act: int
    host_decisions: int
    env_decisions: int
    wait_actions: int
    seat_death_floors: tuple[int | None, ...]
    seat_all_death_floors: tuple[tuple[int, ...], ...]
    seat_final_alive: tuple[bool, ...]
    seat_final_hp: tuple[int, ...]
    raw_terminal_frame: Frame | None


@dataclass(frozen=True)
class StepInfo:
    env_step_id: int
    host_step_id: int
    seat: int
    is_main_seat: bool
    helper_type: HelperAiType
    proposed_action: int
    executed_action: int
    is_wait: bool
    host_stepped: bool
    host_action: int
    action_replaced: bool
    pg_mask: bool
    replacement_reason: str
    comm_enabled: bool
    done: bool
    terminal: TerminalInfo | None = None


# ============================================================================
# Frame Serialization, Trailer Stripping & Ego-Seat Canonicalization
# ============================================================================


def _hash_table(arr: I32, compute_hashes: bool) -> int:
    if not compute_hashes:
        return FNV_EMPTY_I32
    u = fnv1a32(arr.tobytes())
    return u - (1 << 32) if u >= (1 << 31) else u


def build_frame_from_parts(
    header: I32,
    glob: I32,
    tables: Sequence[I32],
    *,
    forecast: I32 | None = None,
    calc: tuple[I32, I32, I32] | None = None,
    struct_refs: I32 | None = None,
    pub_v2: Sequence[I32] | None = None,
    hdraw: I32 | None = None,
    compute_hashes: bool = False,
) -> Frame:
    """Serialize header, global, 16 base tables, and optional trailers into a valid SpireHost Frame."""
    assert len(header) == HEADER_LEN
    assert len(glob) == GLOBAL_LEN
    assert len(tables) == N_TABLES

    hdr = np.array(header, dtype=np.int32, copy=True)
    gl = np.array(glob, dtype=np.int32, copy=True)
    # Clear ELIDED flag since all 16 base tables are materialized
    hdr[int(H.FLAGS)] = int(hdr[int(H.FLAGS)]) & ~int(FrameFlag.ELIDED)

    directory = np.zeros((N_TABLES, DIR_STRIDE), dtype=np.int32)
    parts: list[I32] = []
    off_bytes = DATA_OFFSET
    for t in range(N_TABLES):
        a = np.ascontiguousarray(tables[t], dtype=np.int32)
        assert a.ndim == 2 and a.shape[1] == N_COLS[t], f"table {t} shape {a.shape}"
        directory[t, 0] = t
        directory[t, 1] = a.shape[0]
        directory[t, 2] = N_COLS[t]
        directory[t, 3] = off_bytes
        directory[t, 4] = _hash_table(a, compute_hashes)
        off_bytes += a.size * WORD
        if a.size:
            parts.append(a.ravel())

    n_trailers = 0
    trailers: list[tuple[int, int, I32]] = []
    if forecast is not None:
        trailers.append((FORECAST_TABLE, FORECAST_N_COLS, forecast))
    if calc is not None:
        for tid, nc, arr in zip(CALC_TABLES, CALC_N_COLS, calc):
            trailers.append((tid, nc, arr))
    if struct_refs is not None:
        trailers.append((STRUCT_REF_TABLE, STRUCT_REF_N_COLS, struct_refs))
    if pub_v2 is not None:
        for k, arr in enumerate(pub_v2):
            trailers.append((PUB_V2_TABLES[k], PUB_V2_N_COLS[k], arr))
    if hdraw is not None:
        trailers.append((HDRAW_TABLE, HDRAW_N_COLS, hdraw))

    for tid, nc, raw_arr in trailers:
        a = np.ascontiguousarray(raw_arr, dtype=np.int32)
        assert a.ndim == 2 and a.shape[1] == nc, f"trailer {tid} shape {a.shape}"
        data_off = off_bytes + DIR_STRIDE * WORD
        entry = np.array([tid, a.shape[0], nc, data_off, _hash_table(a, compute_hashes)], dtype=np.int32)
        parts.append(entry)
        if a.size:
            parts.append(a.ravel())
        off_bytes = data_off + a.size * WORD
        n_trailers += 1

    hdr[int(H.N_TABLES)] = N_TABLES + n_trailers
    hdr[int(H.GLOBAL_LEN)] = GLOBAL_LEN
    hdr[int(H.FRAME_BYTES)] = off_bytes
    hdr[int(H.N_ACTIONS)] = int(tables[int(Table.ACTIONS)].shape[0])

    all_words = np.concatenate([hdr, gl, directory.ravel(), *parts]).astype("<i4", copy=False)
    payload = all_words.tobytes()
    return parse_frame(payload, verify_hashes=compute_hashes)


def strip_frame_trailers(
    frame: Frame,
    *,
    keep_structured_refs: bool,
    keep_public_inputs_v2: bool,
    normalize_known_draw_pos: bool = False,
    compute_hashes: bool = False,
) -> Frame:
    """Truncate trailer tables so heterogeneous SpireNet teachers can consume a shared 15131 frame.

    - SILENT teacher (`795`): `keep_structured_refs=False, keep_public_inputs_v2=False` -> 20 tables.
    - DEFECT teacher (`6939`): `keep_structured_refs=True, keep_public_inputs_v2=False` -> 21 tables.
    - IRONCLAD/REGENT/NECRO/FOOL (`15131`): keep both -> original frame returned unchanged.
    """
    has_sr = frame.sr_rows >= 0
    has_pv2 = frame.pub_rows is not None
    need_strip_sr = has_sr and not keep_structured_refs
    need_strip_pv2 = has_pv2 and not keep_public_inputs_v2
    if not need_strip_sr and not need_strip_pv2 and not normalize_known_draw_pos:
        return frame

    # Fast byte-slice path when we only need to truncate trailing tables (no CARDS rewrite needed)
    if not normalize_known_draw_pos and not frame.elided and frame.hd_rows < 0:
        # Locate exact cut offset in words
        cut_words: int | None = None
        new_ntabs = int(frame.header[int(H.N_TABLES)])
        if need_strip_sr and has_sr:
            # Cut right before STRUCT_REF directory entry (which precedes PUB_V2)
            cut_words = frame.sr_off - DIR_STRIDE
            new_ntabs -= 1 + (len(frame.pub_rows) if frame.pub_rows is not None else 0)
        elif need_strip_pv2 and has_pv2 and frame.pub_off is not None and len(frame.pub_off) > 0:
            # Cut right before PUB_RUN (table 21) directory entry
            cut_words = frame.pub_off[0] - DIR_STRIDE
            new_ntabs -= len(frame.pub_rows)  # type: ignore[arg-type]
        if cut_words is not None:
            w = frame.words[:cut_words].copy()
            w[int(H.N_TABLES)] = new_ntabs
            w[int(H.FRAME_BYTES)] = cut_words * WORD
            return parse_frame(w.astype("<i4", copy=False).tobytes(), verify_hashes=compute_hashes)

    # General rebuild path
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    calc = None if frame.cc_rows is None else (frame.turn.copy(), frame.foe.copy(), frame.route.copy())  # type: ignore[union-attr]
    sr = frame.struct_refs.copy() if (keep_structured_refs and frame.struct_refs is not None) else None
    pv2 = (
        [frame.pub_v2_table(k).copy() for k in range(len(frame.pub_rows))]  # type: ignore[union-attr]
        if (keep_public_inputs_v2 and frame.pub_rows is not None)
        else None
    )
    fc = frame.forecast.copy() if frame.forecast is not None else None
    hd = frame.hdraw.copy() if frame.hdraw is not None else None
    return build_frame_from_parts(
        frame.header,
        frame.glob,
        tables,
        forecast=fc,
        calc=calc,
        struct_refs=sr,
        pub_v2=pv2,
        hdraw=hd,
        compute_hashes=compute_hashes,
    )


def _rotate_bitmask(vals: NDArray[np.int32], bit0: int, n_seats: int, viewer_seat: int) -> NDArray[np.int32]:
    """Rotate `n_seats` bits starting at `bit0` by `s -> (s - viewer_seat) % n_seats`."""
    mask_all = ((1 << n_seats) - 1) << bit0
    cleared = vals & ~mask_all
    rotated = np.zeros_like(vals)
    for abs_s in range(n_seats):
        rel_s = (abs_s - viewer_seat) % n_seats
        bit_set = ((vals >> (bit0 + abs_s)) & 1) << (bit0 + rel_s)
        rotated |= bit_set
    return cleared | rotated


def _rotate_seat_col(vals: NDArray[np.int32], n_seats: int, viewer_seat: int) -> NDArray[np.int32]:
    valid = (vals >= 0) & (vals < n_seats)
    return np.where(valid, (vals - viewer_seat) % n_seats, vals).astype(np.int32)


def _is_shared_event_frame(g: I32) -> bool:
    return int(g[int(G.KIND)]) == int(Kind.EVENT) and (int(g[int(G.EVENT_FLAGS)]) & int(EventFlag.SHARED)) != 0


def _is_private_screen_frame(g: I32) -> bool:
    kind = int(g[int(G.KIND)])
    if kind in _PRIVATE_SCREEN_KINDS:
        return True
    if kind == int(Kind.EVENT) and not _is_shared_event_frame(g):
        return True
    return False


def _rebuild_csr_child(
    tables: list[I32],
    child_t: int,
    owner_table_col: int | None,
    owner_row_col: int,
    owner_specs: Sequence[tuple[int, int, int]],
    old_to_new: Mapping[int, I32],
) -> None:
    """Filter child rows (VARS / REFS) to kept owners, remap owner_row, and recompute CSR off/cnt."""
    child = tables[child_t]
    if child.shape[0] == 0:
        for ot, off_c, cnt_c in owner_specs:
            if tables[ot].shape[0]:
                tables[ot][:, off_c] = -1
                tables[ot][:, cnt_c] = 0
        return

    n_child = child.shape[0]
    keep = np.ones(n_child, dtype=np.bool_)
    new_orow = child[:, owner_row_col].copy()
    if owner_table_col is not None:
        ot_col = child[:, owner_table_col]
        for ot, mapping in old_to_new.items():
            m = ot_col == ot
            if m.any():
                mapped = mapping[child[m, owner_row_col]]
                keep[m] = mapped >= 0
                new_orow[m] = mapped
    else:
        # Single owner table (REFS -> OPTIONS)
        ot = owner_specs[0][0]
        mapping = old_to_new.get(ot)
        if mapping is not None:
            mapped = mapping[child[:, owner_row_col]]
            keep = mapped >= 0
            new_orow = mapped

    kept = child[keep].copy()
    kept[:, owner_row_col] = new_orow[keep]

    # Sort canonically so CSR slices are contiguous per owner
    if kept.shape[0] > 1:
        if child_t == int(Table.VARS):
            order = np.lexsort(
                (
                    kept[:, int(VarCol.VAR_ID)],
                    kept[:, int(VarCol.TARGET_ROW)],
                    kept[:, int(VarCol.OWNER_ROW)],
                    kept[:, int(VarCol.OWNER_TABLE)],
                )
            )
            kept = kept[order]
        elif child_t == int(Table.REFS):
            order = np.lexsort((np.arange(kept.shape[0]), kept[:, int(RefCol.OWNER_ROW)]))
            kept = kept[order]

    tables[child_t] = kept

    # Recompute CSR slices for every owner table
    for ot, off_c, cnt_c in owner_specs:
        own = tables[ot]
        if own.shape[0] == 0:
            continue
        own[:, off_c] = -1
        own[:, cnt_c] = 0
        if kept.shape[0] == 0:
            continue
        if owner_table_col is not None:
            idxs = np.flatnonzero(kept[:, owner_table_col] == ot)
        else:
            idxs = np.arange(kept.shape[0], dtype=np.int64)
        if idxs.size == 0:
            continue
        orows = kept[idxs, owner_row_col]
        # Contiguous runs because kept is sorted by (owner_table, owner_row)
        change = np.flatnonzero(np.concatenate(([True], orows[1:] != orows[:-1], [True])))
        for k in range(len(change) - 1):
            a, b = int(change[k]), int(change[k + 1])
            r = int(orows[a])
            own[r, off_c] = int(idxs[a])
            own[r, cnt_c] = b - a


def canonicalize_frame_for_seat(
    frame: Frame,
    viewer_seat: int,
    *,
    filter_actions_to_seat: bool = True,
    strip_foreign_private: bool = True,
    mend_key_id: int = -1,
    compute_hashes: bool = False,
) -> tuple[Frame, tuple[int, ...]]:
    """Build an ego-centric SpireHost Frame with ``viewer_seat`` rotated to relative seat 0.

    Returns ``(ego_frame, ego_to_raw_action_indices)`` where ``ego_to_raw_action_indices[i]``
    is the row index in ``frame.actions`` corresponding to ``ego_frame.actions[i]``.
    """
    g0 = frame.gvals
    n_seats = int(g0[int(G.N_SEATS)])
    if not 0 <= viewer_seat < max(1, n_seats):
        raise ValueError(f"viewer_seat {viewer_seat} out of range for n_seats={n_seats}")

    # Fast zero-copy path for 1-seat frames
    if n_seats <= 1 and viewer_seat == 0 and not frame.elided:
        return frame, tuple(range(frame.n_actions))

    hdr = frame.header.copy()
    gl = frame.glob.copy()
    tables = [frame.table(t).copy() for t in range(N_TABLES)]

    raw_acting_seat = int(gl[int(G.ACTING_SEAT)])
    raw_kind = int(gl[int(G.KIND)])
    is_shared_evt = _is_shared_event_frame(gl)
    is_priv_frame = _is_private_screen_frame(gl)
    foreign_priv_screen = strip_foreign_private and is_priv_frame and raw_acting_seat >= 0 and raw_acting_seat != viewer_seat

    # ---- 1. Optionally strip foreign-seat private rows BEFORE seat rotation ----
    old_to_new: dict[int, I32] = {}
    dropped_any = False

    if strip_foreign_private:
        # 1a. CARDS: drop foreign OFFER / CHOICE / PREVIEW rows
        cards = tables[int(Table.CARDS)]
        if cards.shape[0]:
            z = cards[:, int(CardCol.ZONE)]
            s = cards[:, int(CardCol.SEAT)]
            is_priv_z = (z == int(Zone.OFFER)) | (z == int(Zone.CHOICE)) | (z == int(Zone.PREVIEW))
            keep_c = ~(is_priv_z & (s != viewer_seat))
            if not bool(keep_c.all()):
                dropped_any = True
                m = np.full(cards.shape[0], -1, dtype=np.int32)
                m[keep_c] = np.arange(int(keep_c.sum()), dtype=np.int32)
                old_to_new[int(Table.CARDS)] = m
                cards = cards[keep_c].copy()
                # Remap LINK_ROW inside CARDS
                lr = cards[:, int(CardCol.LINK_ROW)]
                has_lr = lr >= 0
                if has_lr.any():
                    cards[has_lr, int(CardCol.LINK_ROW)] = m[lr[has_lr]]
                tables[int(Table.CARDS)] = cards

        # 1b. RELICS: drop foreign ItemZone.OFFER rows
        relics = tables[int(Table.RELICS)]
        if relics.shape[0]:
            keep_r = ~((relics[:, int(RelicCol.ZONE)] == int(ItemZone.OFFER)) & (relics[:, int(RelicCol.SEAT)] != viewer_seat))
            if not bool(keep_r.all()):
                dropped_any = True
                m = np.full(relics.shape[0], -1, dtype=np.int32)
                m[keep_r] = np.arange(int(keep_r.sum()), dtype=np.int32)
                old_to_new[int(Table.RELICS)] = m
                tables[int(Table.RELICS)] = relics[keep_r].copy()

        # 1c. POTIONS: drop foreign ItemZone.OFFER rows
        potions = tables[int(Table.POTIONS)]
        if potions.shape[0]:
            keep_p = ~((potions[:, int(PotionCol.ZONE)] == int(ItemZone.OFFER)) & (potions[:, int(PotionCol.SEAT)] != viewer_seat))
            if not bool(keep_p.all()):
                dropped_any = True
                m = np.full(potions.shape[0], -1, dtype=np.int32)
                m[keep_p] = np.arange(int(keep_p.sum()), dtype=np.int32)
                old_to_new[int(Table.POTIONS)] = m
                tables[int(Table.POTIONS)] = potions[keep_p].copy()

        # 1d. OPTIONS: drop foreign non-shared options
        opts = tables[int(Table.OPTIONS)]
        if opts.shape[0]:
            okind = opts[:, int(OptionCol.KIND)]
            oseat = opts[:, int(OptionCol.SEAT)]
            is_shared_opt = okind == int(OptionKind.TREASURE_RELIC)
            if is_shared_evt:
                is_shared_opt = is_shared_opt | (okind == int(OptionKind.EVENT_OPTION))
            keep_o = is_shared_opt | (oseat == viewer_seat)
            if not bool(keep_o.all()):
                dropped_any = True
                m = np.full(opts.shape[0], -1, dtype=np.int32)
                m[keep_o] = np.arange(int(keep_o.sum()), dtype=np.int32)
                old_to_new[int(Table.OPTIONS)] = m
                tables[int(Table.OPTIONS)] = opts[keep_o].copy()

        # 1e. CELLS (CRYSTAL): belongs solely to acting_seat
        if foreign_priv_screen and tables[int(Table.CELLS)].shape[0]:
            tables[int(Table.CELLS)] = _empty_table(N_COLS[int(Table.CELLS)])

        # 1f. Update dynamic pointers if any table compacted
        if dropped_any:
            opts = tables[int(Table.OPTIONS)]
            if opts.shape[0]:
                rt = opts[:, int(OptionCol.REF_TABLE)]
                rr = opts[:, int(OptionCol.REF_ROW)]
                for tgt_t, mapping in old_to_new.items():
                    hit = (rt == tgt_t) & (rr >= 0)
                    if hit.any():
                        new_r = mapping[rr[hit]]
                        opts[hit, int(OptionCol.REF_ROW)] = new_r
                        bad = hit.copy()
                        bad[hit] = new_r < 0
                        if bad.any():
                            opts[bad, int(OptionCol.REF_TABLE)] = -1
                            opts[bad, int(OptionCol.REF_ROW)] = -1

            refs = tables[int(Table.REFS)]
            if refs.shape[0]:
                et = refs[:, int(RefCol.ENT_TABLE)]
                er = refs[:, int(RefCol.ENT_ROW)]
                for tgt_t, mapping in old_to_new.items():
                    hit = (et == tgt_t) & (er >= 0)
                    if hit.any():
                        new_r = mapping[er[hit]]
                        refs[hit, int(RefCol.ENT_ROW)] = new_r
                        bad = hit.copy()
                        bad[hit] = new_r < 0
                        if bad.any():
                            refs[bad, int(RefCol.ENT_TABLE)] = -1
                            refs[bad, int(RefCol.ENT_ROW)] = -1

            # Rebuild REFS CSR slice (owner = OPTIONS) and VARS CSR slice (owners = CARDS/POWERS/RELICS/POTIONS/OPTIONS)
            _rebuild_csr_child(
                tables,
                int(Table.REFS),
                None,
                int(RefCol.OWNER_ROW),
                [(int(Table.OPTIONS), int(OptionCol.REF_OFF), int(OptionCol.REF_CNT))],
                old_to_new,
            )
            _rebuild_csr_child(
                tables,
                int(Table.VARS),
                int(VarCol.OWNER_TABLE),
                int(VarCol.OWNER_ROW),
                [
                    (int(Table.CARDS), int(CardCol.VAR_OFF), int(CardCol.VAR_CNT)),
                    (int(Table.POWERS), int(PowerCol.VAR_OFF), int(PowerCol.VAR_CNT)),
                    (int(Table.RELICS), int(RelicCol.VAR_OFF), int(RelicCol.VAR_CNT)),
                    (int(Table.POTIONS), int(PotionCol.VAR_OFF), int(PotionCol.VAR_CNT)),
                    (int(Table.OPTIONS), int(OptionCol.VAR_OFF), int(OptionCol.VAR_CNT)),
                ],
                old_to_new,
            )

    # ---- 2. Filter & remap ACTIONS (before seat rotation, keeping raw index mapping) ----
    acts = tables[int(Table.ACTIONS)]
    raw_indices = np.arange(acts.shape[0], dtype=np.int64)
    if acts.shape[0]:
        keep_a = np.ones(acts.shape[0], dtype=np.bool_)
        if filter_actions_to_seat:
            keep_a &= acts[:, int(ActionCol.SEAT)] == viewer_seat
        if dropped_any:
            st_col = acts[:, int(ActionCol.SRC_TABLE)]
            sr_col = acts[:, int(ActionCol.SRC_ROW)]
            for tgt_t, mapping in old_to_new.items():
                hit = keep_a & (st_col == tgt_t) & (sr_col >= 0)
                if hit.any():
                    keep_a[hit] &= mapping[sr_col[hit]] >= 0
        acts = acts[keep_a].copy()
        raw_indices = raw_indices[keep_a]
        if dropped_any and acts.shape[0]:
            st_col = acts[:, int(ActionCol.SRC_TABLE)]
            sr_col = acts[:, int(ActionCol.SRC_ROW)]
            for tgt_t, mapping in old_to_new.items():
                hit = (st_col == tgt_t) & (sr_col >= 0)
                if hit.any():
                    acts[hit, int(ActionCol.SRC_ROW)] = mapping[sr_col[hit]]

    # ---- 3. Rotate all seat-indexed fields: abs_s -> (abs_s - viewer_seat) % n_seats ----
    # 3a. GLOBAL
    if foreign_priv_screen:
        for slot in _PRIVATE_GLOBAL_SLOTS:
            gl[slot] = 0
        gl[int(G.KIND_SUB)] = 0
        # Replace foreign private kind with viewer's own public screen kind (from GLOBAL[52+viewer_seat])
        own_scr = int(gl[int(G.SEAT_SCREEN0) + viewer_seat])
        gl[int(G.KIND)] = own_scr if own_scr > 0 else int(Kind.NONE)

    gl[int(G.ACTING_SEAT)] = 0 if (filter_actions_to_seat or raw_acting_seat == viewer_seat) else (
        (raw_acting_seat - viewer_seat) % n_seats if 0 <= raw_acting_seat < n_seats else raw_acting_seat
    )
    if n_seats > 1:
        old_scr = [int(gl[int(G.SEAT_SCREEN0) + s]) for s in range(n_seats)]
        old_sta = [int(gl[int(G.SEAT_STATUS0) + s]) for s in range(n_seats)]
        for rel_s in range(n_seats):
            abs_s = (viewer_seat + rel_s) % n_seats
            gl[int(G.SEAT_SCREEN0) + rel_s] = old_scr[abs_s]
            gl[int(G.SEAT_STATUS0) + rel_s] = old_sta[abs_s]

    # 3b. SEATS (reorder rows so row r == relative seat r, with SeatCol.SEAT == r)
    seats = tables[int(Table.SEATS)]
    if seats.shape[0] == n_seats and viewer_seat != 0:
        perm = [(viewer_seat + r) % n_seats for r in range(n_seats)]
        seats = seats[perm].copy()
        seats[:, int(SeatCol.SEAT)] = np.arange(n_seats, dtype=np.int32)
        tables[int(Table.SEATS)] = seats

    # 3c. CARDS / CREATURES / RELICS / POTIONS / ORBS / ARROWS / OPTIONS seat columns
    if viewer_seat != 0:
        for t_id, col in (
            (int(Table.CARDS), int(CardCol.SEAT)),
            (int(Table.CREATURES), int(CreatureCol.SEAT)),
            (int(Table.RELICS), int(RelicCol.SEAT)),
            (int(Table.POTIONS), int(PotionCol.SEAT)),
            (int(Table.ORBS), int(OrbCol.SEAT)),
            (int(Table.ARROWS), int(ArrowCol.SEAT)),
            (int(Table.OPTIONS), int(OptionCol.SEAT)),
        ):
            arr = tables[t_id]
            if arr.shape[0]:
                arr[:, col] = _rotate_seat_col(arr[:, col], n_seats, viewer_seat)

        # POWERS.VISIBLE_MASK bits 0..n_seats-1
        pw = tables[int(Table.POWERS)]
        if pw.shape[0]:
            pw[:, int(PowerCol.VISIBLE_MASK)] = _rotate_bitmask(
                pw[:, int(PowerCol.VISIBLE_MASK)], 0, n_seats, viewer_seat
            )

        # INTENTS.DMG_SEAT0..3
        intents = tables[int(Table.INTENTS)]
        if intents.shape[0]:
            old_dmg = intents[:, int(IntentCol.DMG_SEAT0) : int(IntentCol.DMG_SEAT0) + n_seats].copy()
            for rel_s in range(n_seats):
                abs_s = (viewer_seat + rel_s) % n_seats
                intents[:, int(IntentCol.DMG_SEAT0) + rel_s] = old_dmg[:, abs_s]

        # MAP_NODES.FLAGS bits 4..4+n_seats-1
        mn = tables[int(Table.MAP_NODES)]
        if mn.shape[0]:
            mn[:, int(MapNodeCol.FLAGS)] = _rotate_bitmask(mn[:, int(MapNodeCol.FLAGS)], 4, n_seats, viewer_seat)

        # OPTIONS.FLAGS bits 7..7+n_seats-1
        opts = tables[int(Table.OPTIONS)]
        if opts.shape[0]:
            opts[:, int(OptionCol.FLAGS)] = _rotate_bitmask(opts[:, int(OptionCol.FLAGS)], 7, n_seats, viewer_seat)

        # REFS pointing to SEATS rows
        refs = tables[int(Table.REFS)]
        if refs.shape[0]:
            hit_s = (refs[:, int(RefCol.ENT_TABLE)] == int(Table.SEATS)) & (refs[:, int(RefCol.ENT_ROW)] >= 0)
            if hit_s.any():
                refs[hit_s, int(RefCol.ENT_ROW)] = _rotate_seat_col(
                    refs[hit_s, int(RefCol.ENT_ROW)], n_seats, viewer_seat
                )

    # 3d. ACTIONS seat & MEND aux rotation + canonical sort
    if acts.shape[0]:
        if viewer_seat != 0:
            acts[:, int(ActionCol.SEAT)] = _rotate_seat_col(acts[:, int(ActionCol.SEAT)], n_seats, viewer_seat)
            if mend_key_id >= 0:
                opts = tables[int(Table.OPTIONS)]
                is_opt = (acts[:, int(ActionCol.VERB)] == int(Verb.CHOOSE_OPTION)) & (
                    acts[:, int(ActionCol.SRC_TABLE)] == int(Table.OPTIONS)
                )
                if is_opt.any() and opts.shape[0]:
                    opt_idxs = np.flatnonzero(is_opt)
                    srows = acts[opt_idxs, int(ActionCol.SRC_ROW)]
                    is_mend = (opts[srows, int(OptionCol.KIND)] == int(OptionKind.REST_OPTION)) & (
                        opts[srows, int(OptionCol.KEY_ID)] == mend_key_id
                    )
                    if is_mend.any():
                        mend_idxs = opt_idxs[is_mend]
                        acts[mend_idxs, int(ActionCol.AUX)] = _rotate_seat_col(
                            acts[mend_idxs, int(ActionCol.AUX)], n_seats, viewer_seat
                        )
        # Re-sort ACTIONS canonically by ACTION_SORT_COLS (needed when MEND aux rotated or unfiltered multi-seat rotated)
        if acts.shape[0] > 1:
            keys = tuple(acts[:, int(c)] for c in reversed(ACTION_SORT_COLS))
            order = np.lexsort(keys)
            acts = acts[order]
            raw_indices = raw_indices[order]
    tables[int(Table.ACTIONS)] = acts

    # ---- 4. Trailer tables ----
    fc = frame.forecast.copy() if frame.forecast is not None else None
    if fc is not None and fc.shape[0] and viewer_seat != 0:
        old_dmg = fc[:, int(ForecastCol.DMG_SEAT0) : int(ForecastCol.DMG_SEAT0) + n_seats].copy()
        for rel_s in range(n_seats):
            abs_s = (viewer_seat + rel_s) % n_seats
            fc[:, int(ForecastCol.DMG_SEAT0) + rel_s] = old_dmg[:, abs_s]

    calc = (
        None
        if frame.cc_rows is None
        else (frame.turn.copy(), frame.foe.copy(), frame.route.copy())  # type: ignore[union-attr]
    )

    sr = frame.struct_refs.copy() if frame.struct_refs is not None else None
    if sr is not None and sr.shape[0] and dropped_any:
        keep_sr = np.ones(sr.shape[0], dtype=np.bool_)
        ot_sr = sr[:, int(StructRefCol.OWNER_TABLE)]
        for tgt_t, mapping in old_to_new.items():
            hit = ot_sr == tgt_t
            if hit.any():
                mapped = mapping[sr[hit, int(StructRefCol.OWNER_ROW)]]
                keep_sr[hit] = mapped >= 0
                sr[hit, int(StructRefCol.OWNER_ROW)] = mapped
        sr = sr[keep_sr].copy()
        if sr.shape[0] > 1:
            order = np.lexsort(
                (
                    sr[:, int(StructRefCol.ENCHANT_ID)],
                    sr[:, int(StructRefCol.UPGRADE_LEVEL)],
                    sr[:, int(StructRefCol.VOCAB_ID)],
                    sr[:, int(StructRefCol.ROLE)],
                    sr[:, int(StructRefCol.OWNER_ROW)],
                    sr[:, int(StructRefCol.OWNER_TABLE)],
                )
            )
            sr = sr[order]

    pv2: list[I32] | None = None
    if frame.pub_rows is not None:
        pv2 = [frame.pub_v2_table(k).copy() for k in range(len(frame.pub_rows))]  # type: ignore[union-attr]
        # Table 22: PUB_CARD_META (owners = RELICS or POWERS)
        if dropped_any and len(pv2) > 1 and pv2[1].shape[0] and int(Table.RELICS) in old_to_new:
            pcm = pv2[1]
            m_rel = old_to_new[int(Table.RELICS)]
            hit = pcm[:, int(PubCardMetaCol.OWNER_TABLE)] == int(Table.RELICS)
            if hit.any():
                mapped = m_rel[pcm[hit, int(PubCardMetaCol.OWNER_ROW)]]
                keep_m = np.ones(pcm.shape[0], dtype=np.bool_)
                keep_m[hit] = mapped >= 0
                pcm[hit, int(PubCardMetaCol.OWNER_ROW)] = mapped
                pcm = pcm[keep_m].copy()
                if pcm.shape[0] > 1:
                    keys = tuple(pcm[:, c] for c in range(int(PubCardMetaCol.COUNT) - 1, -1, -1))
                    pcm = pcm[np.lexsort(keys)]
                pv2[1] = pcm
        # Table 24: PUB_CARD_ROW_EXTRA (owner = CARDS)
        if dropped_any and len(pv2) > 3 and pv2[3].shape[0] and int(Table.CARDS) in old_to_new:
            pce = pv2[3]
            mapped = old_to_new[int(Table.CARDS)][pce[:, int(PubCardRowExtraCol.OWNER_CARD_ROW)]]
            keep_e = mapped >= 0
            pce = pce[keep_e].copy()
            pce[:, int(PubCardRowExtraCol.OWNER_CARD_ROW)] = mapped[keep_e]
            if pce.shape[0] > 1:
                order = np.lexsort(
                    (
                        pce[:, int(PubCardRowExtraCol.MAD_SCIENCE_RIDER)],
                        pce[:, int(PubCardRowExtraCol.MAD_SCIENCE_CARD_TYPE)],
                        pce[:, int(PubCardRowExtraCol.OWNER_CARD_ROW)],
                    )
                )
                pce = pce[order]
            pv2[3] = pce
        # Table 26: PUB_PARENT_MENU (acting seat's private parent menu)
        if foreign_priv_screen and len(pv2) > 5 and pv2[5].shape[0]:
            pv2[5] = _empty_table(PUB_V2_N_COLS[5])

    hd = frame.hdraw.copy() if frame.hdraw is not None else None
    if hd is not None and hd.shape[0]:
        if int(Table.CARDS) in old_to_new:
            mapped = old_to_new[int(Table.CARDS)][hd[:, int(HDrawCol.OWNER_ROW)]]
            keep_h = mapped >= 0
            hd = hd[keep_h].copy()
            hd[:, int(HDrawCol.OWNER_ROW)] = mapped[keep_h]
        if viewer_seat != 0 and hd.shape[0]:
            hd[:, int(HDrawCol.SEAT)] = _rotate_seat_col(hd[:, int(HDrawCol.SEAT)], n_seats, viewer_seat)
            order = np.lexsort((hd[:, int(HDrawCol.POS)], hd[:, int(HDrawCol.SEAT)]))
            hd = hd[order]

    ego_frame = build_frame_from_parts(
        hdr,
        gl,
        tables,
        forecast=fc,
        calc=calc,
        struct_refs=sr,
        pub_v2=pv2,
        hdraw=hd,
        compute_hashes=compute_hashes,
    )
    return ego_frame, tuple(int(i) for i in raw_indices.tolist())


# ============================================================================
# Private Screen Extraction & Intent Builder Helpers
# ============================================================================


def extract_private_screen_snapshot(frame: Frame, abs_seat: int) -> PrivateScreenSnapshot | None:
    """Extract ``abs_seat``'s private screen contents from a SpireHost TEAM frame, if present."""
    gl = frame.glob
    if not _is_private_screen_frame(gl):
        return None
    if int(gl[int(G.ACTING_SEAT)]) != abs_seat:
        return None

    opts = frame.table(Table.OPTIONS)
    if opts.shape[0]:
        opt_mask = (opts[:, int(OptionCol.SEAT)] == abs_seat) & (
            opts[:, int(OptionCol.KIND)] != int(OptionKind.TREASURE_RELIC)
        )
        opt_idxs = np.flatnonzero(opt_mask)
        seat_opts = _ro_i32(opts[opt_idxs])
    else:
        opt_idxs = np.zeros(0, dtype=np.int64)
        seat_opts = _empty_table(N_COLS[int(Table.OPTIONS)])

    cards = frame.table(Table.CARDS)
    if cards.shape[0]:
        off_idxs = np.flatnonzero(
            (cards[:, int(CardCol.SEAT)] == abs_seat) & (cards[:, int(CardCol.ZONE)] == int(Zone.OFFER))
        )
        ch_idxs = np.flatnonzero(
            (cards[:, int(CardCol.SEAT)] == abs_seat) & (cards[:, int(CardCol.ZONE)] == int(Zone.CHOICE))
        )
        offer_cards = _ro_i32(cards[off_idxs])
        choice_cards = _ro_i32(cards[ch_idxs])
    else:
        off_idxs = np.zeros(0, dtype=np.int64)
        ch_idxs = np.zeros(0, dtype=np.int64)
        offer_cards = _empty_table(N_COLS[int(Table.CARDS)])
        choice_cards = _empty_table(N_COLS[int(Table.CARDS)])

    relics = frame.table(Table.RELICS)
    if relics.shape[0]:
        offer_relics = _ro_i32(
            relics[(relics[:, int(RelicCol.SEAT)] == abs_seat) & (relics[:, int(RelicCol.ZONE)] == int(ItemZone.OFFER))]
        )
    else:
        offer_relics = _empty_table(N_COLS[int(Table.RELICS)])

    potions = frame.table(Table.POTIONS)
    if potions.shape[0]:
        offer_potions = _ro_i32(
            potions[
                (potions[:, int(PotionCol.SEAT)] == abs_seat) & (potions[:, int(PotionCol.ZONE)] == int(ItemZone.OFFER))
            ]
        )
    else:
        offer_potions = _empty_table(N_COLS[int(Table.POTIONS)])

    cells = _ro_i32(frame.table(Table.CELLS)) if int(gl[int(G.KIND)]) == int(Kind.CRYSTAL) else _empty_table(
        N_COLS[int(Table.CELLS)]
    )

    refs = frame.table(Table.REFS)
    if refs.shape[0] and opt_idxs.size:
        opt_set = set(opt_idxs.tolist())
        rmask = np.array([int(r) in opt_set for r in refs[:, int(RefCol.OWNER_ROW)]], dtype=np.bool_)
        seat_refs = _ro_i32(refs[rmask])
    else:
        seat_refs = _empty_table(N_COLS[int(Table.REFS)])

    vars_t = frame.table(Table.VARS)
    if vars_t.shape[0] and (opt_idxs.size or off_idxs.size or ch_idxs.size):
        opt_set = set(opt_idxs.tolist())
        card_set = set(off_idxs.tolist()) | set(ch_idxs.tolist())
        ot = vars_t[:, int(VarCol.OWNER_TABLE)]
        orow = vars_t[:, int(VarCol.OWNER_ROW)]
        vmask = np.array(
            [
                (int(t) == int(Table.OPTIONS) and int(r) in opt_set)
                or (int(t) == int(Table.CARDS) and int(r) in card_set)
                for t, r in zip(ot.tolist(), orow.tolist())
            ],
            dtype=np.bool_,
        )
        seat_vars = _ro_i32(vars_t[vmask])
    else:
        seat_vars = _empty_table(N_COLS[int(Table.VARS)])

    return PrivateScreenSnapshot(
        abs_seat=abs_seat,
        rel_seat=0,
        kind=int(gl[int(G.KIND)]),
        kind_sub=int(gl[int(G.KIND_SUB)]),
        floor=int(gl[int(G.TOTAL_FLOOR)]),
        act_index=int(gl[int(G.ACT_INDEX)]),
        room_type=int(gl[int(G.ROOM_TYPE)]),
        step_id=int(frame.step_id),
        event_id=int(gl[int(G.EVENT_ID)]),
        event_page_key=int(gl[int(G.EVENT_PAGE_KEY)]),
        options=seat_opts,
        offer_cards=offer_cards,
        choice_cards=choice_cards,
        offer_relics=offer_relics,
        offer_potions=offer_potions,
        cells=cells,
        refs=seat_refs,
        vars=seat_vars,
    )


def build_intent_from_logits(
    obs: SeatObservation,
    logits: np.ndarray,
    *,
    top_k: int = 4,
) -> tuple[IntentAction, ...]:
    """Convert a seat's policy logits over ``[0, obs.n_actions)`` into top-k ``IntentAction``s."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if z.shape[0] < obs.n_actions:
        raise ValueError(f"logits len {z.shape[0]} < obs.n_actions {obs.n_actions}")
    z = z[: obs.n_actions]
    if obs.n_actions == 0:
        return ()
    finite = np.isfinite(z)
    if not bool(finite.any()):
        probs = np.full(obs.n_actions, 1.0 / obs.n_actions, dtype=np.float64)
    else:
        z_max = float(np.max(z[finite]))
        ez = np.where(finite, np.exp(np.clip(z - z_max, -80.0, 0.0)), 0.0)
        s = float(ez.sum())
        probs = ez / s if s > 1e-30 else np.full(obs.n_actions, 1.0 / obs.n_actions, dtype=np.float64)

    k = min(max(1, int(top_k)), obs.n_actions)
    # Stable descending order by probability
    order = np.argsort(-probs, kind="stable")[:k]
    raw_acts = obs.raw_frame.actions
    out: list[IntentAction] = []
    for a in order.tolist():
        is_w, ha = obs.decode_local_action(a)
        if is_w:
            out.append(
                IntentAction(
                    local_action=a,
                    host_action=WAIT_HOST_ACTION,
                    is_wait=True,
                    verb=0,
                    src_table=-1,
                    src_row=-1,
                    tgt_row=-1,
                    aux=0,
                    prob=float(probs[a]),
                )
            )
        else:
            row = raw_acts[ha]
            out.append(
                IntentAction(
                    local_action=a,
                    host_action=ha,
                    is_wait=False,
                    verb=int(row[int(ActionCol.VERB)]),
                    src_table=int(row[int(ActionCol.SRC_TABLE)]),
                    src_row=int(row[int(ActionCol.SRC_ROW)]),
                    tgt_row=int(row[int(ActionCol.TGT_ROW)]),
                    aux=int(row[int(ActionCol.AUX)]),
                    prob=float(probs[a]),
                )
            )
    return tuple(out)


# ============================================================================
# Helper AI Sampler & Perturbation
# ============================================================================


def sample_seat_assignments(
    char_ids: Sequence[int],
    char_names: Sequence[str],
    cfg: HelperAiConfig,
    rng: np.random.Generator,
) -> tuple[int, tuple[SeatAssignment, ...]]:
    """Sample main seat and per-seat helper AI assignments per Design Doc Section 3.4."""
    n = len(char_ids)
    assert n == len(char_names) and 1 <= n <= 4
    if cfg.fixed_main_seat is not None:
        if not 0 <= cfg.fixed_main_seat < n:
            raise ValueError(f"fixed_main_seat {cfg.fixed_main_seat} out of [0, {n})")
        main_seat = int(cfg.fixed_main_seat)
    else:
        main_seat = int(rng.integers(0, n))

    weights = np.array(
        [cfg.prob_clean, cfg.prob_eps_random, cfg.prob_suboptimal, cfg.prob_old_ckpt],
        dtype=np.float64,
    )
    probs = weights / float(weights.sum())
    types = (HelperAiType.CLEAN, HelperAiType.EPS_RANDOM, HelperAiType.SUBOPTIMAL, HelperAiType.OLD_CKPT)

    out: list[SeatAssignment] = []
    for s in range(n):
        if s == main_seat or not cfg.enabled:
            ht = HelperAiType.MAIN if s == main_seat else HelperAiType.CLEAN
            out.append(
                SeatAssignment(
                    seat=s,
                    character_id=int(char_ids[s]),
                    character_name=str(char_names[s]),
                    is_main=(s == main_seat),
                    helper_type=ht,
                )
            )
            continue

        idx = int(rng.choice(4, p=probs))
        ht = types[idx]
        eps = 0.0
        sub_mode = "none"
        sub_temp = 1.0
        ckpt_id: str | None = None
        if ht == HelperAiType.EPS_RANDOM:
            eps = float(cfg.eps_choices[int(rng.integers(0, len(cfg.eps_choices)))])
        elif ht == HelperAiType.SUBOPTIMAL:
            if cfg.suboptimal_mode == "mixed":
                sub_mode = "high_temp" if int(rng.integers(0, 2)) == 0 else "rank_2_3"
            else:
                sub_mode = cfg.suboptimal_mode
            sub_temp = float(cfg.suboptimal_temp) if sub_mode == "high_temp" else 1.0
        elif ht == HelperAiType.OLD_CKPT:
            if cfg.old_ckpt_pool:
                ckpt_id = str(cfg.old_ckpt_pool[int(rng.integers(0, len(cfg.old_ckpt_pool)))])
            else:
                ckpt_id = "__old_ckpt_unassigned__"

        out.append(
            SeatAssignment(
                seat=s,
                character_id=int(char_ids[s]),
                character_name=str(char_names[s]),
                is_main=False,
                helper_type=ht,
                epsilon=eps,
                suboptimal_mode=sub_mode,
                suboptimal_temp=sub_temp,
                old_ckpt_id=ckpt_id,
            )
        )
    return main_seat, tuple(out)


def _softmax_safe(z: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = np.asarray(z, dtype=np.float64)
    finite = np.isfinite(x)
    if not bool(finite.any()):
        return np.full(len(x), 1.0 / max(1, len(x)), dtype=np.float64)
    scaled = np.where(finite, x / max(1e-6, float(temp)), -1e9)
    m = float(np.max(scaled[finite]))
    e = np.where(finite, np.exp(np.clip(scaled - m, -80.0, 0.0)), 0.0)
    s = float(e.sum())
    return e / s if s > 1e-30 else np.full(len(x), 1.0 / max(1, len(x)), dtype=np.float64)


# ============================================================================
# MultiplayerEnv
# ============================================================================


class MultiplayerEnv:
    """Per-seat multiplayer decision wrapper around SpireHost H5 TEAM view."""

    def __init__(
        self,
        host: Host,
        vocab: Vocab,
        config: MpEnvConfig = MpEnvConfig(),
        *,
        rng_seed: int = 0,
    ) -> None:
        self.host = host
        self.vocab = vocab
        self.cfg = config
        self._rng = np.random.default_rng(int(rng_seed))
        self._mend_key_id = int(vocab["rest_option"].index.get("MEND", -1))

        # Episode state
        self._n_seats: int = 1
        self._char_ids: tuple[int, ...] = ()
        self._char_names: tuple[str, ...] = ()
        self._main_seat: int = 0
        self._comm_enabled: bool = bool(config.comm_enabled) if config.comm_enabled is not None else True
        self._assignments: tuple[SeatAssignment, ...] = ()
        self._raw_frame: Frame | None = None
        self._current_obs: SeatObservation | None = None
        self._done: bool = True
        self._terminal_info: TerminalInfo | None = None

        # Counters & combat turn / wait state
        self._env_step_id: int = 0
        self._host_decisions: int = 0
        self._wait_actions: int = 0
        self._wait_streak: int = 0
        self._waiting_seats: set[int] = set()
        self._rr_cursor: int = 0
        self._combat_turn_key: tuple[int, int, int] = (-1, -1, -1)
        self._room_cache_key: tuple[int, int, int, int] = (-1, -1, -1, -1)

        # Communication state (private screen cache per room + external teammate intents)
        self._room_private_screens: dict[int, PrivateScreenSnapshot] = {}
        self._teammate_intents: dict[int, TeammateIntent] = {}

        # Per-seat death & snapshot tracking
        self._prev_alive: list[bool] = []
        self._seat_all_deaths: list[list[int]] = []
        self._seat_last_death: list[int | None] = []
        self._last_hp: list[int] = []
        self._last_alive: list[bool] = []
        self._last_floor: int = 0
        self._last_act: int = 1

    # ---- Properties ----

    @property
    def n_seats(self) -> int:
        return self._n_seats

    @property
    def main_seat(self) -> int:
        return self._main_seat

    @property
    def comm_enabled(self) -> bool:
        return self._comm_enabled

    @property
    def seat_assignments(self) -> tuple[SeatAssignment, ...]:
        return self._assignments

    @property
    def current_obs(self) -> SeatObservation | None:
        return self._current_obs

    @property
    def done(self) -> bool:
        return self._done

    @property
    def terminal_info(self) -> TerminalInfo | None:
        return self._terminal_info

    # ---- Reset & Step ----

    def _resolve_characters(self, characters: Sequence[int | str]) -> tuple[tuple[int, ...], tuple[str, ...]]:
        if not 1 <= len(characters) <= 4:
            raise ValueError(f"characters must have length 1..4, got {len(characters)}")
        cat = self.vocab["character"]
        ids: list[int] = []
        names: list[str] = []
        for c in characters:
            if isinstance(c, str):
                cid = int(cat.index[c.upper()])
                cname = cat.entries[cid]
            else:
                cid = int(c)
                cname = cat.entries[cid]
            ids.append(cid)
            names.append(cname)
        return tuple(ids), tuple(names)

    def _effective_reset_flags(self, n_seats: int, override_flags: int | None) -> int:
        base = int(self.cfg.reset_flags if override_flags is None else override_flags)
        if n_seats > 1:
            if self.cfg.ask_every_seat:
                base |= RESET_FLAG_ASK_EVERY_SEAT
            if self.cfg.offer_undo_end_turn:
                base |= RESET_FLAG_OFFER_UNDO_END_TURN
        else:
            # Bits 6-7 are illegal on 1-seat RESET (ProtocolServer.cs / H5-1)
            base &= ~(RESET_FLAG_ASK_EVERY_SEAT | RESET_FLAG_OFFER_UNDO_END_TURN)
        return base

    def reset(
        self,
        *,
        seed: int | None,
        characters: Sequence[int | str],
        ascension: int = 10,
        comm_enabled: bool | None = None,
        main_seat: int | None = None,
        seat_assignments: Sequence[SeatAssignment] | None = None,
        flags: int | None = None,
        max_decisions: int = 0,
    ) -> tuple[SeatObservation | None, TerminalInfo | None]:
        char_ids, char_names = self._resolve_characters(characters)
        self._n_seats = len(char_ids)
        self._char_ids = char_ids
        self._char_names = char_names

        if comm_enabled is not None:
            self._comm_enabled = bool(comm_enabled)
        elif self.cfg.comm_enabled is not None:
            self._comm_enabled = bool(self.cfg.comm_enabled)
        else:
            self._comm_enabled = bool(self._rng.random() < self.cfg.comm_open_prob)

        if seat_assignments is not None:
            if len(seat_assignments) != self._n_seats:
                raise ValueError("seat_assignments length must equal n_seats")
            self._assignments = tuple(seat_assignments)
            mains = [a.seat for a in self._assignments if a.is_main]
            self._main_seat = mains[0] if mains else (0 if main_seat is None else int(main_seat))
        else:
            hcfg = self.cfg.helper
            if main_seat is not None:
                hcfg = HelperAiConfig(
                    enabled=hcfg.enabled,
                    prob_clean=hcfg.prob_clean,
                    prob_eps_random=hcfg.prob_eps_random,
                    prob_suboptimal=hcfg.prob_suboptimal,
                    prob_old_ckpt=hcfg.prob_old_ckpt,
                    eps_choices=hcfg.eps_choices,
                    suboptimal_mode=hcfg.suboptimal_mode,
                    suboptimal_temp=hcfg.suboptimal_temp,
                    old_ckpt_pool=hcfg.old_ckpt_pool,
                    fixed_main_seat=int(main_seat),
                )
            self._main_seat, self._assignments = sample_seat_assignments(char_ids, char_names, hcfg, self._rng)

        # Reset episode trackers
        self._env_step_id = 0
        self._host_decisions = 0
        self._wait_actions = 0
        self._wait_streak = 0
        self._waiting_seats.clear()
        self._rr_cursor = 0
        self._combat_turn_key = (-1, -1, -1)
        self._room_cache_key = (-1, -1, -1, -1)
        self._room_private_screens.clear()
        self._teammate_intents.clear()
        self._prev_alive = [True] * self._n_seats
        self._seat_all_deaths = [[] for _ in range(self._n_seats)]
        self._seat_last_death = [None] * self._n_seats
        self._last_hp = [1] * self._n_seats
        self._last_alive = [True] * self._n_seats
        self._last_floor = 0
        self._last_act = 1
        self._raw_frame = None
        self._current_obs = None
        self._terminal_info = None
        self._done = False

        eff_flags = self._effective_reset_flags(self._n_seats, flags)
        cmd = ResetCmd(
            characters=char_ids,
            ascension=int(ascension),
            seed=seed,
            view_mode=int(ViewMode.TEAM),
            view_seat=-1,
            flags=eff_flags,
            max_decisions=int(max_decisions),
        )
        try:
            fr = self.host.reset_with(cmd)
        except ActionRejected as exc:
            self._done = True
            self._terminal_info = self._make_error_terminal(f"RESET_REJECTED:{exc.code}", exc.error_frame)
            return None, self._terminal_info
        except (HostError, Exception) as exc:
            self._done = True
            self._terminal_info = self._make_error_terminal(f"RESET_EXCEPTION:{type(exc).__name__}:{exc}", None)
            return None, self._terminal_info

        return self._ingest_host_frame(fr)

    def _update_seat_health_and_caches(self, fr: Frame) -> None:
        g = fr.gvals
        floor = int(g[int(G.TOTAL_FLOOR)])
        act_1 = max(1, min(3, int(g[int(G.ACT_INDEX)]) + 1))
        self._last_floor = floor
        self._last_act = act_1

        seats = fr.table(Table.SEATS)
        is_terminal_win = fr.is_terminal and int(fr.result) == int(Result.WIN)
        if seats.shape[0] >= self._n_seats and not is_terminal_win:
            for s in range(self._n_seats):
                alive = bool(int(seats[s, int(SeatCol.ALIVE)]) != 0)
                hp = int(seats[s, int(SeatCol.HP)])
                if self._prev_alive[s] and not alive:
                    self._seat_all_deaths[s].append(floor)
                    self._seat_last_death[s] = floor
                self._prev_alive[s] = alive
                self._last_alive[s] = alive
                self._last_hp[s] = hp

        if fr.is_obs:
            in_combat = int(g[int(G.IN_COMBAT)])
            room_key = (int(g[int(G.ACT_INDEX)]), floor, int(g[int(G.ROOM_TYPE)]), in_combat)
            if room_key != self._room_cache_key:
                self._room_cache_key = room_key
                self._room_private_screens.clear()
                self._teammate_intents.clear()

            if in_combat:
                tkey = (floor, int(g[int(G.COMBATS_WON)]), int(g[int(G.COMBAT_ROUND)]))
                if tkey != self._combat_turn_key:
                    self._combat_turn_key = tkey
                    self._waiting_seats.clear()
                    self._wait_streak = 0
                    self._rr_cursor = 0
                    self._teammate_intents.clear()

            # Capture live private screen into per-room cache (exposed ONLY when comm_enabled=True)
            acting = int(g[int(G.ACTING_SEAT)])
            if 0 <= acting < self._n_seats:
                snap = extract_private_screen_snapshot(fr, acting)
                if snap is not None:
                    self._room_private_screens[acting] = snap

    def _active_combat_seats(self, fr: Frame) -> list[int]:
        """Seats that currently have legal actions in ``fr`` (and have not ended turn)."""
        acts = fr.actions
        if acts.shape[0] == 0:
            return []
        seats_tbl = fr.table(Table.SEATS)
        present = set(int(x) for x in acts[:, int(ActionCol.SEAT)].tolist())
        active: list[int] = []
        for s in range(self._n_seats):
            if s not in present:
                continue
            if seats_tbl.shape[0] > s and int(seats_tbl[s, int(SeatCol.READY_TO_END_TURN)]) != 0:
                # If OFFER_UNDO_END_TURN is off, a ready seat has no actions anyway; if on, skip as ended-turn
                if not self.cfg.offer_undo_end_turn:
                    continue
            active.append(s)
        if not active:
            active = sorted(present)
        return active

    def _non_ended_active_seats(self, fr: Frame) -> list[int]:
        """Seats with legal actions whose READY_TO_END_TURN == 0 (for deadlock prevention)."""
        acts = fr.actions
        if acts.shape[0] == 0:
            return []
        seats_tbl = fr.table(Table.SEATS)
        present = set(int(x) for x in acts[:, int(ActionCol.SEAT)].tolist())
        out: list[int] = []
        for s in range(self._n_seats):
            if s in present:
                if seats_tbl.shape[0] > s and int(seats_tbl[s, int(SeatCol.READY_TO_END_TURN)]) != 0:
                    continue
                out.append(s)
        return out

    def _select_next_seat(self, fr: Frame) -> int:
        """Select which seat acts next on ``fr`` following H5-2 and combat round-robin."""
        g = fr.gvals
        kind = int(g[int(G.KIND)])
        acting = int(g[int(G.ACTING_SEAT)])

        # H5-2: outside COMBAT (and single-seat prompts inside combat), SpireHost names acting_seat >= 0
        if kind != int(Kind.COMBAT) or self._n_seats == 1:
            if 0 <= acting < self._n_seats:
                return acting
            # Fallback to first seat present in ACTIONS
            return int(fr.actions[0, int(ActionCol.SEAT)])

        active = self._active_combat_seats(fr)
        if not active:
            return 0
        active_set = set(active)
        # Drop stale waiting seats that are no longer active (e.g. died or ended turn)
        self._waiting_seats &= active_set

        # Round-robin starting at self._rr_cursor, skipping waiting seats
        for offset in range(self._n_seats):
            cand = (self._rr_cursor + offset) % self._n_seats
            if cand in active_set and cand not in self._waiting_seats:
                return cand

        # Safety fallback (should be unreachable thanks to deadlock prevention)
        self._waiting_seats.clear()
        for offset in range(self._n_seats):
            cand = (self._rr_cursor + offset) % self._n_seats
            if cand in active_set:
                return cand
        return active[0]

    def _can_seat_wait(self, fr: Frame, seat: int) -> bool:
        """Deadlock-free WAIT legality: allowed only in multi-seat COMBAT when >=1 other active seat is not waiting."""
        if not self.cfg.enable_wait or self._n_seats <= 1:
            return False
        if int(fr.gvals[int(G.KIND)]) != int(Kind.COMBAT):
            return False
        if self._wait_streak >= self.cfg.max_wait_streak_per_turn:
            return False
        non_ended = self._non_ended_active_seats(fr)
        return any(other != seat and other not in self._waiting_seats for other in non_ended)

    def make_observation_for_seat(
        self,
        viewer_seat: int,
        *,
        frame: Frame | None = None,
        compute_hashes: bool = False,
    ) -> SeatObservation:
        """Build a leak-checked ``SeatObservation`` for ``viewer_seat`` from the current (or given) frame."""
        fr = self._raw_frame if frame is None else frame
        if fr is None or not fr.is_obs:
            raise RuntimeError("make_observation_for_seat requires an active OBS frame")
        if not 0 <= viewer_seat < self._n_seats:
            raise ValueError(f"viewer_seat {viewer_seat} out of [0, {self._n_seats})")

        n = self._n_seats
        rel_to_abs = tuple((viewer_seat + r) % n for r in range(n))
        abs_to_rel = tuple((s - viewer_seat) % n for s in range(n))
        lineup_rel_char_ids = tuple(self._char_ids[rel_to_abs[r]] for r in range(n))

        if self.cfg.build_ego_frame:
            ego_frame, legal_host_actions = canonicalize_frame_for_seat(
                fr,
                viewer_seat,
                filter_actions_to_seat=True,
                strip_foreign_private=(not self._comm_enabled),
                mend_key_id=self._mend_key_id,
                compute_hashes=compute_hashes,
            )
        else:
            ego_frame = fr
            acts = fr.actions
            legal_host_actions = tuple(
                int(i) for i in np.flatnonzero(acts[:, int(ActionCol.SEAT)] == viewer_seat).tolist()
            )

        raw_mask = np.zeros(fr.n_actions, dtype=np.bool_)
        if legal_host_actions:
            raw_mask[list(legal_host_actions)] = True
        raw_mask.flags.writeable = False

        has_wait = self._can_seat_wait(fr, viewer_seat) if legal_host_actions else False
        wait_idx = len(legal_host_actions) if has_wait else None
        n_actions = len(legal_host_actions) + (1 if has_wait else 0)

        g = fr.gvals
        seats_tbl = fr.table(Table.SEATS)
        public_screens = tuple(int(g[int(G.SEAT_SCREEN0) + rel_to_abs[r]]) for r in range(n))
        public_statuses = tuple(int(g[int(G.SEAT_STATUS0) + rel_to_abs[r]]) for r in range(n))
        waiting_rel = tuple(rel_to_abs[r] in self._waiting_seats for r in range(n))
        ready_rel = tuple(
            bool(seats_tbl.shape[0] > rel_to_abs[r] and int(seats_tbl[rel_to_abs[r], int(SeatCol.READY_TO_END_TURN)]) != 0)
            for r in range(n)
        )

        # Communication mode gating: strictly empty when comm_enabled is False!
        if self._comm_enabled:
            priv_map: dict[int, PrivateScreenSnapshot] = {}
            for rel_s in range(1, n):
                abs_s = rel_to_abs[rel_s]
                snap = self._room_private_screens.get(abs_s)
                if snap is not None:
                    priv_map[rel_s] = snap.with_rel_seat(rel_s)

            intent_map: dict[int, TeammateIntent] = {}
            for rel_s in range(1, n):
                abs_s = rel_to_abs[rel_s]
                ti = self._teammate_intents.get(abs_s)
                if ti is not None and ti.valid:
                    # Re-express rel_seat relative to viewer_seat
                    intent_map[rel_s] = TeammateIntent(
                        abs_seat=abs_s,
                        rel_seat=rel_s,
                        step_id=ti.step_id,
                        valid=True,
                        top_k=ti.top_k[: self.cfg.intent_top_k],
                    )
        else:
            priv_map = {}
            intent_map = {}

        return SeatObservation(
            episode_id=int(fr.episode_id),
            host_step_id=int(fr.step_id),
            env_step_id=self._env_step_id,
            seat=viewer_seat,
            n_seats=n,
            character_id=self._char_ids[viewer_seat],
            character_name=self._char_names[viewer_seat],
            lineup_rel_char_ids=lineup_rel_char_ids,
            rel_to_abs_seat=rel_to_abs,
            abs_to_rel_seat=abs_to_rel,
            ego_frame=ego_frame,
            raw_frame=fr,
            legal_host_actions=legal_host_actions,
            has_wait=has_wait,
            wait_action_index=wait_idx,
            n_actions=n_actions,
            raw_action_mask=raw_mask,
            kind=int(g[int(G.KIND)]),
            in_combat=bool(int(g[int(G.IN_COMBAT)]) != 0),
            combat_round=int(g[int(G.COMBAT_ROUND)]),
            total_floor=int(g[int(G.TOTAL_FLOOR)]),
            act_index=int(g[int(G.ACT_INDEX)]),
            public_seat_screens=public_screens,
            public_seat_statuses=public_statuses,
            waiting_rel_seats=waiting_rel,
            ready_to_end_rel_seats=ready_rel,
            comm_enabled=self._comm_enabled,
            teammate_private_screens=MappingProxyType(priv_map),
            teammate_intents=MappingProxyType(intent_map),
            wait_streak=int(self._wait_streak),
            max_wait_streak=int(self.cfg.max_wait_streak_per_turn),
        )

    def _ingest_host_frame(self, fr: Frame) -> tuple[SeatObservation | None, TerminalInfo | None]:
        self._raw_frame = fr
        if fr.is_error:
            self._done = True
            self._current_obs = None
            self._terminal_info = self._make_error_terminal(f"ERROR_FRAME:{fr.error_code}", fr)
            return None, self._terminal_info

        self._update_seat_health_and_caches(fr)

        if fr.is_terminal:
            self._done = True
            self._current_obs = None
            self._terminal_info = self._classify_terminal_frame(fr)
            return None, self._terminal_info

        if self._host_decisions >= self.cfg.max_host_steps:
            self._done = True
            self._current_obs = None
            self._terminal_info = self._make_error_terminal(
                "STEP_CAP:MAX_HOST_STEPS",
                fr,
                result_name="STEP_CAP",
                terminal_reason="STEP_CAP",
            )
            return None, self._terminal_info

        seat = self._select_next_seat(fr)
        obs = self.make_observation_for_seat(seat)
        self._current_obs = obs
        return obs, None

    def step(
        self,
        local_action: int,
        *,
        proposed_action: int | None = None,
        action_replaced: bool = False,
        replacement_reason: str = "none",
    ) -> tuple[SeatObservation | None, bool, StepInfo]:
        if self._done or self._current_obs is None or self._raw_frame is None:
            raise RuntimeError("step() called when episode is done or not reset")

        obs = self._current_obs
        seat = obs.seat
        assign = self._assignments[seat]
        is_wait, host_action = obs.decode_local_action(int(local_action))
        prop = int(local_action) if proposed_action is None else int(proposed_action)
        cur_env_step = self._env_step_id
        cur_host_step = obs.host_step_id
        self._env_step_id += 1

        if is_wait:
            # Environment-level WAIT: do NOT send STEP to SpireHost!
            self._waiting_seats.add(seat)
            self._wait_actions += 1
            self._wait_streak += 1
            self._rr_cursor = (seat + 1) % self._n_seats
            next_seat = self._select_next_seat(self._raw_frame)
            next_obs = self.make_observation_for_seat(next_seat)
            self._current_obs = next_obs
            info = StepInfo(
                env_step_id=cur_env_step,
                host_step_id=cur_host_step,
                seat=seat,
                is_main_seat=assign.is_main,
                helper_type=assign.helper_type,
                proposed_action=prop,
                executed_action=int(local_action),
                is_wait=True,
                host_stepped=False,
                host_action=WAIT_HOST_ACTION,
                action_replaced=bool(action_replaced),
                pg_mask=(not bool(action_replaced)),
                replacement_reason=str(replacement_reason),
                comm_enabled=self._comm_enabled,
                done=False,
                terminal=None,
            )
            return next_obs, False, info

        # Real SpireHost action: clear WAIT set, clear acting seat's stale intent, advance round-robin cursor
        self._waiting_seats.clear()
        self._wait_streak = 0
        self._teammate_intents.pop(seat, None)
        if obs.kind == int(Kind.COMBAT):
            self._rr_cursor = (seat + 1) % self._n_seats

        try:
            next_fr = self.host.step(host_action, step_id=cur_host_step)
        except ActionRejected as exc:
            self._done = True
            self._current_obs = None
            term = self._make_error_terminal(f"ACTION_REJECTED:{exc.code}", exc.error_frame)
            self._terminal_info = term
            info = StepInfo(
                env_step_id=cur_env_step,
                host_step_id=cur_host_step,
                seat=seat,
                is_main_seat=assign.is_main,
                helper_type=assign.helper_type,
                proposed_action=prop,
                executed_action=int(local_action),
                is_wait=False,
                host_stepped=False,
                host_action=host_action,
                action_replaced=bool(action_replaced),
                pg_mask=(not bool(action_replaced)),
                replacement_reason=str(replacement_reason),
                comm_enabled=self._comm_enabled,
                done=True,
                terminal=term,
            )
            return None, True, info
        except (HostError, Exception) as exc:
            self._done = True
            self._current_obs = None
            term = self._make_error_terminal(f"STEP_EXCEPTION:{type(exc).__name__}:{exc}", None)
            self._terminal_info = term
            info = StepInfo(
                env_step_id=cur_env_step,
                host_step_id=cur_host_step,
                seat=seat,
                is_main_seat=assign.is_main,
                helper_type=assign.helper_type,
                proposed_action=prop,
                executed_action=int(local_action),
                is_wait=False,
                host_stepped=False,
                host_action=host_action,
                action_replaced=bool(action_replaced),
                pg_mask=(not bool(action_replaced)),
                replacement_reason=str(replacement_reason),
                comm_enabled=self._comm_enabled,
                done=True,
                terminal=term,
            )
            return None, True, info

        self._host_decisions += 1
        next_obs, term = self._ingest_host_frame(next_fr)
        done = term is not None
        info = StepInfo(
            env_step_id=cur_env_step,
            host_step_id=cur_host_step,
            seat=seat,
            is_main_seat=assign.is_main,
            helper_type=assign.helper_type,
            proposed_action=prop,
            executed_action=int(local_action),
            is_wait=False,
            host_stepped=True,
            host_action=host_action,
            action_replaced=bool(action_replaced),
            pg_mask=(not bool(action_replaced)),
            replacement_reason=str(replacement_reason),
            comm_enabled=self._comm_enabled,
            done=done,
            terminal=term,
        )
        return next_obs, done, info

    # ---- Helper AI Action Perturbation ----

    def perturb_action(
        self,
        obs: SeatObservation,
        logits: np.ndarray,
        *,
        proposed_action: int | None = None,
        greedy: bool = False,
    ) -> PerturbedAction:
        """Apply Design Doc 3.4 helper AI perturbation for ``obs.seat`` and mark ``action_replaced``."""
        z = np.asarray(logits, dtype=np.float64).reshape(-1)
        n_act = obs.n_actions
        if n_act <= 0:
            raise ValueError("obs has 0 legal actions")
        if z.shape[0] < n_act:
            raise ValueError(f"logits length {z.shape[0]} < n_actions {n_act}")
        z = z[:n_act]

        base_probs = _softmax_safe(z, temp=1.0)
        if proposed_action is None:
            if greedy:
                prop = int(np.argmax(z))
            else:
                prop = int(self._rng.choice(n_act, p=base_probs))
        else:
            prop = int(proposed_action)
            if not 0 <= prop < n_act:
                raise ValueError(f"proposed_action {prop} out of [0, {n_act})")

        assign = self._assignments[obs.seat]
        ht = assign.helper_type

        if ht in (HelperAiType.MAIN, HelperAiType.CLEAN):
            return PerturbedAction(
                executed_action=prop,
                proposed_action=prop,
                action_replaced=False,
                pg_mask=True,
                replacement_reason="none",
                executed_differs_from_proposed=False,
                behavior_logp=float(np.log(max(1e-30, base_probs[prop]))),
            )

        if ht == HelperAiType.OLD_CKPT:
            # Generated by an old checkpoint -> NOT current on-policy pi_theta -> mask PG!
            return PerturbedAction(
                executed_action=prop,
                proposed_action=prop,
                action_replaced=True,
                pg_mask=False,
                replacement_reason="old_ckpt",
                executed_differs_from_proposed=False,
                behavior_logp=float(np.log(max(1e-30, base_probs[prop]))),
            )

        if ht == HelperAiType.EPS_RANDOM:
            if n_act > 1 and float(self._rng.random()) < assign.epsilon:
                exec_a = int(self._rng.integers(0, n_act))
                return PerturbedAction(
                    executed_action=exec_a,
                    proposed_action=prop,
                    action_replaced=True,
                    pg_mask=False,
                    replacement_reason="eps_random",
                    executed_differs_from_proposed=(exec_a != prop),
                    behavior_logp=float(-np.log(float(n_act))),
                )
            return PerturbedAction(
                executed_action=prop,
                proposed_action=prop,
                action_replaced=False,
                pg_mask=True,
                replacement_reason="none",
                executed_differs_from_proposed=False,
                behavior_logp=float(np.log(max(1e-30, base_probs[prop]))),
            )

        if ht == HelperAiType.SUBOPTIMAL:
            if n_act <= 1:
                return PerturbedAction(
                    executed_action=prop,
                    proposed_action=prop,
                    action_replaced=False,
                    pg_mask=True,
                    replacement_reason="none",
                    executed_differs_from_proposed=False,
                    behavior_logp=0.0,
                )
            if assign.suboptimal_mode == "high_temp":
                hi_probs = _softmax_safe(z, temp=assign.suboptimal_temp)
                exec_a = int(self._rng.choice(n_act, p=hi_probs))
                return PerturbedAction(
                    executed_action=exec_a,
                    proposed_action=prop,
                    action_replaced=True,
                    pg_mask=False,
                    replacement_reason="suboptimal_high_temp",
                    executed_differs_from_proposed=(exec_a != prop),
                    behavior_logp=float(np.log(max(1e-30, hi_probs[exec_a]))),
                )
            # rank_2_3: uniformly pick between 2nd-best and 3rd-best legal action (or 2nd if n_act == 2)
            order = np.argsort(-z, kind="stable")
            cands = order[1 : min(3, n_act)]
            exec_a = int(cands[int(self._rng.integers(0, len(cands)))])
            return PerturbedAction(
                executed_action=exec_a,
                proposed_action=prop,
                action_replaced=True,
                pg_mask=False,
                replacement_reason="suboptimal_rank_2_3",
                executed_differs_from_proposed=(exec_a != prop),
                behavior_logp=float(-np.log(float(len(cands)))),
            )

        raise AssertionError(f"Unhandled HelperAiType: {ht}")

    # ---- Communication External Hooks ----

    def set_teammate_intent(
        self,
        abs_seat: int,
        top_k: Sequence[IntentAction],
        *,
        step_id: int | None = None,
    ) -> None:
        if not 0 <= abs_seat < self._n_seats:
            raise ValueError(f"abs_seat {abs_seat} out of [0, {self._n_seats})")
        sid = int(self._raw_frame.step_id) if (step_id is None and self._raw_frame is not None) else int(step_id or -1)
        items = tuple(top_k[: self.cfg.intent_top_k])
        self._teammate_intents[abs_seat] = TeammateIntent(
            abs_seat=abs_seat,
            rel_seat=0,
            step_id=sid,
            valid=len(items) > 0,
            top_k=items,
        )
        # Refresh current_obs so caller immediately observes updated intent if comm_enabled
        if self._current_obs is not None and self._raw_frame is not None and self._raw_frame.is_obs:
            self._current_obs = self.make_observation_for_seat(self._current_obs.seat)

    def clear_teammate_intents(self) -> None:
        self._teammate_intents.clear()
        if self._current_obs is not None and self._raw_frame is not None and self._raw_frame.is_obs:
            self._current_obs = self.make_observation_for_seat(self._current_obs.seat)

    def set_teammate_private_screen(
        self,
        abs_seat: int,
        snapshot: PrivateScreenSnapshot | None,
    ) -> None:
        if not 0 <= abs_seat < self._n_seats:
            raise ValueError(f"abs_seat {abs_seat} out of [0, {self._n_seats})")
        if snapshot is None:
            self._room_private_screens.pop(abs_seat, None)
        else:
            self._room_private_screens[abs_seat] = snapshot
        if self._current_obs is not None and self._raw_frame is not None and self._raw_frame.is_obs:
            self._current_obs = self.make_observation_for_seat(self._current_obs.seat)

    def critic_private_screens(self) -> Mapping[int, PrivateScreenSnapshot]:
        """Read-only view of all seats' current/cached private screens (keyed by absolute seat 0..n_seats-1).

        Always populated for the centralized training Critic regardless of ``comm_enabled``.
        NEVER included in ``SeatObservation`` when ``comm_enabled=False``.
        """
        return MappingProxyType(dict(self._room_private_screens))

    # ---- Terminal Classification ----

    def _classify_terminal_frame(self, fr: Frame) -> TerminalInfo:
        g = fr.gvals
        res = Result(int(fr.result))
        tr_int = int(g[int(G.TERMINAL_REASON)])
        tr_name = _TERM_REASON_MAP.get(tr_int, str(tr_int))
        ar_int = int(g[int(G.ABORT_REASON)])
        final_floor = int(g[int(G.TOTAL_FLOOR)])
        final_act = max(1, min(3, int(g[int(G.ACT_INDEX)]) + 1))

        if res == Result.ABORTED or tr_int == int(TerminalReason.ABORTED):
            outcome = "error"
            won = False
            result_name = "ABORTED"
            err_msg: str | None = f"{res.name}:{tr_name}:{ar_int}"
        elif tr_int == int(TerminalReason.DECISION_CAP):
            outcome = "error"
            won = False
            result_name = "STEP_CAP"
            err_msg = f"{res.name}:{tr_name}:{ar_int}"
        elif tr_int in _TRUNC_SET:
            outcome = "error"
            won = False
            result_name = tr_name
            err_msg = f"{res.name}:{tr_name}:{ar_int}"
        elif res == Result.WIN:
            outcome = "win"
            won = True
            result_name = "WIN"
            err_msg = None
        elif res == Result.LOSS:
            outcome = "loss"
            won = False
            result_name = "LOSS"
            err_msg = None
        else:
            outcome = "error"
            won = False
            result_name = f"OTHER_{res.name}"
            err_msg = f"UNEXPECTED_RESULT:{res.name}:{tr_name}:{ar_int}"

        # On a death loss, any seat whose last death was not recorded yet died on final_floor
        seat_death_floors: list[int | None] = []
        for s in range(self._n_seats):
            if outcome == "win":
                seat_death_floors.append(None)
            elif outcome == "loss":
                if not self._last_alive[s] and self._seat_last_death[s] is not None:
                    seat_death_floors.append(self._seat_last_death[s])
                elif not self._last_alive[s]:
                    seat_death_floors.append(final_floor)
                else:
                    # Team wipe where TERMINAL reflects final death on final_floor
                    seat_death_floors.append(final_floor)
            else:
                seat_death_floors.append(self._seat_last_death[s])

        return TerminalInfo(
            outcome=outcome,
            won=won,
            result_name=result_name,
            terminal_reason=tr_name,
            abort_reason=ar_int,
            error_message=err_msg,
            final_floor=final_floor,
            final_act=final_act,
            host_decisions=self._host_decisions,
            env_decisions=self._env_step_id,
            wait_actions=self._wait_actions,
            seat_death_floors=tuple(seat_death_floors),
            seat_all_death_floors=tuple(tuple(d) for d in self._seat_all_deaths),
            seat_final_alive=tuple(self._last_alive),
            seat_final_hp=tuple(self._last_hp),
            raw_terminal_frame=fr,
        )

    def _make_error_terminal(
        self,
        msg: str,
        fr: Frame | None,
        *,
        result_name: str = "ERROR",
        terminal_reason: str = "ERROR",
    ) -> TerminalInfo:
        return TerminalInfo(
            outcome="error",
            won=False,
            result_name=result_name,
            terminal_reason=terminal_reason,
            abort_reason=-1,
            error_message=msg,
            final_floor=self._last_floor,
            final_act=self._last_act,
            host_decisions=self._host_decisions,
            env_decisions=self._env_step_id,
            wait_actions=self._wait_actions,
            seat_death_floors=tuple(self._seat_last_death),
            seat_all_death_floors=tuple(tuple(d) for d in self._seat_all_deaths),
            seat_final_alive=tuple(self._last_alive),
            seat_final_hp=tuple(self._last_hp),
            raw_terminal_frame=fr,
        )
