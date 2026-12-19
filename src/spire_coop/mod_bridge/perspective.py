"""SPOB binary frame utilities, seat perspective filtering, and fair-play comm guards.

Compatible with obs-schema-v1 (SpireHost.Obs/Schema/SchemaV1.cs & spire/schema.py) and
Sts2AiMp.Core.Perspective.SeatPerspectiveFilter.cs. Zero game or torch dependencies.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Sequence

SPOB_MAGIC = 0x424F5053  # "SPOB"
SCHEMA_VERSION = 1
HEADER_WORDS = 16
GLOBAL_WORDS = 64
N_TABLES = 16
DIR_STRIDE = 5
DIR_OFFSET_WORDS = HEADER_WORDS + GLOBAL_WORDS  # 80
DATA_OFFSET_WORDS = DIR_OFFSET_WORDS + N_TABLES * DIR_STRIDE  # 160 (byte 640)

TABLE_N_COLS = (32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7)
ACTIONS_TABLE_ID = 15
ACTIONS_N_COLS = 7

# Header word indices
HD_MAGIC = 0
HD_SCHEMA_VERSION = 1
HD_MSG_TYPE = 2
HD_VOCAB_HASH = 3
HD_CATALOG_HASH = 4
HD_EPISODE_ID = 5
HD_STEP_ID = 6
HD_FRAME_BYTES = 7
HD_N_TABLES = 8
HD_GLOBAL_LEN = 9
HD_FLAGS = 10
HD_RESULT = 11
HD_N_ACTIONS = 12
HD_AUTO_STEPS = 13
HD_HOST_US = 14
HD_RESERVED = 15

# Global indices
GL_KIND = 0
GL_KIND_SUB = 1
GL_N_SEATS = 2
GL_VIEW_MODE = 3
GL_VIEW_SEAT = 4
GL_ACTING_SEAT = 5
GL_IN_COMBAT = 19

# Action columns
ACT_VERB = 0
ACT_SEAT = 1
ACT_SRC_TABLE = 2
ACT_SRC_ROW = 3
ACT_TGT_ROW = 4
ACT_AUX = 5
ACT_FLAGS = 6

KIND_COMBAT = 2

FNV_OFFSET_BASIS = 2166136261
FNV_PRIME = 16777619


class FairnessViolationError(ValueError):
    """Raised when a request violates fair-play / seat-perspective invariants."""


def fnv1a32(data: bytes | bytearray | memoryview) -> int:
    h = FNV_OFFSET_BASIS
    for b in bytes(data):
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFF
    return h


def u32_to_i32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


@dataclass(frozen=True)
class SpobSummary:
    schema_version: int
    vocab_hash: int
    catalog_hash: int
    n_tables: int
    n_actions: int
    kind: int
    n_seats: int
    acting_seat: int
    in_combat: bool
    action_seats: tuple[int, ...]


def inspect_spob(spob: bytes | memoryview) -> SpobSummary:
    """Validates basic obs-schema-v1 structure, ACTIONS FNV-1a hash, and extracts summary fields."""
    mv = memoryview(spob)
    if len(mv) < DATA_OFFSET_WORDS * 4:
        raise ValueError(f"SPOB too short: {len(mv)} < {DATA_OFFSET_WORDS * 4}.")
    header = struct.unpack_from(f"<{HEADER_WORDS}i", mv, 0)
    if header[HD_MAGIC] != SPOB_MAGIC:
        raise ValueError(f"Bad SPOB magic: 0x{header[HD_MAGIC] & 0xFFFFFFFF:08X}.")
    if header[HD_SCHEMA_VERSION] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {header[HD_SCHEMA_VERSION]}.")
    if header[HD_FRAME_BYTES] != len(mv):
        raise ValueError(f"SPOB frame_bytes mismatch: header={header[HD_FRAME_BYTES]}, actual={len(mv)}.")
    if header[HD_GLOBAL_LEN] != GLOBAL_WORDS:
        raise ValueError(f"Unexpected global_len {header[HD_GLOBAL_LEN]}.")
    if header[HD_N_TABLES] < N_TABLES:
        raise ValueError(f"Unexpected n_tables {header[HD_N_TABLES]}.")

    glob = struct.unpack_from(f"<{GLOBAL_WORDS}i", mv, HEADER_WORDS * 4)
    act_dir_off = (DIR_OFFSET_WORDS + ACTIONS_TABLE_ID * DIR_STRIDE) * 4
    tid, n_rows, n_cols, byte_off, recorded_hash = struct.unpack_from("<5i", mv, act_dir_off)
    if tid != ACTIONS_TABLE_ID or n_cols != ACTIONS_N_COLS:
        raise ValueError(f"Malformed ACTIONS directory entry: id={tid}, cols={n_cols}.")
    if n_rows != header[HD_N_ACTIONS]:
        raise ValueError(f"HEADER.N_ACTIONS ({header[HD_N_ACTIONS]}) != ACTIONS.n_rows ({n_rows}).")

    act_bytes_len = n_rows * n_cols * 4
    if byte_off < 0 or byte_off + act_bytes_len > len(mv):
        raise ValueError("ACTIONS byte range out of bounds.")
    actual_hash = u32_to_i32(fnv1a32(mv[byte_off : byte_off + act_bytes_len]))
    if actual_hash != recorded_hash:
        raise ValueError(f"ACTIONS FNV-1a mismatch: header={recorded_hash}, actual={actual_hash}.")

    seats: list[int] = []
    for r in range(n_rows):
        seat_val = struct.unpack_from("<i", mv, byte_off + (r * n_cols + ACT_SEAT) * 4)[0]
        seats.append(seat_val)

    return SpobSummary(
        schema_version=header[HD_SCHEMA_VERSION],
        vocab_hash=header[HD_VOCAB_HASH],
        catalog_hash=header[HD_CATALOG_HASH],
        n_tables=header[HD_N_TABLES],
        n_actions=n_rows,
        kind=glob[GL_KIND],
        n_seats=glob[GL_N_SEATS],
        acting_seat=glob[GL_ACTING_SEAT],
        in_combat=bool(glob[GL_IN_COMBAT]),
        action_seats=tuple(seats),
    )


def build_synthetic_spob(
    *,
    kind: int = KIND_COMBAT,
    n_seats: int = 2,
    acting_seat: int = -1,
    in_combat: bool = True,
    actions: Sequence[Sequence[int]] = (),
    vocab_hash: int = 0x11223344,
    catalog_hash: int = 0x55667788,
    trailers: Sequence[tuple[int, int, Sequence[int]]] = (),
) -> bytes:
    """Builds a valid obs-schema-v1 SPOB binary frame for game-independent unit tests.

    ``trailers`` is a sequence of ``(table_id, n_cols, flat_int32_values)`` matching
    SpireHost FrameWriter's interleaved ``[5-word dir][data]`` trailer layout.
    """
    n_actions = len(actions)
    for row in actions:
        if len(row) != ACTIONS_N_COLS:
            raise ValueError(f"Action row must have {ACTIONS_N_COLS} columns.")

    header = [0] * HEADER_WORDS
    header[HD_MAGIC] = SPOB_MAGIC
    header[HD_SCHEMA_VERSION] = SCHEMA_VERSION
    header[HD_MSG_TYPE] = 1  # OBS
    header[HD_VOCAB_HASH] = u32_to_i32(vocab_hash)
    header[HD_CATALOG_HASH] = u32_to_i32(catalog_hash)
    header[HD_N_TABLES] = N_TABLES + len(trailers)
    header[HD_GLOBAL_LEN] = GLOBAL_WORDS
    header[HD_N_ACTIONS] = n_actions

    glob = [0] * GLOBAL_WORDS
    glob[GL_KIND] = kind
    glob[GL_N_SEATS] = n_seats
    glob[GL_VIEW_MODE] = 0
    glob[GL_VIEW_SEAT] = -1
    glob[GL_ACTING_SEAT] = acting_seat
    glob[GL_IN_COMBAT] = 1 if in_combat else 0

    directory: list[int] = []
    pos_bytes = DATA_OFFSET_WORDS * 4
    empty_hash = u32_to_i32(fnv1a32(b""))

    act_data = bytearray()
    for row in actions:
        act_data.extend(struct.pack(f"<{ACTIONS_N_COLS}i", *row))

    for tid in range(N_TABLES):
        cols = TABLE_N_COLS[tid]
        if tid == ACTIONS_TABLE_ID:
            rows = n_actions
            h = u32_to_i32(fnv1a32(act_data))
            directory.extend((tid, rows, cols, pos_bytes, h))
            pos_bytes += len(act_data)
        else:
            directory.extend((tid, 0, cols, pos_bytes, empty_hash))

    trailer_bytes = bytearray()
    for tid, cols, flat_vals in trailers:
        if cols <= 0 or len(flat_vals) % cols != 0:
            raise ValueError(f"Invalid trailer ({tid}, cols={cols}, len={len(flat_vals)}).")
        rows = len(flat_vals) // cols
        data_bytes = struct.pack(f"<{len(flat_vals)}i", *flat_vals) if flat_vals else b""
        data_off = pos_bytes + DIR_STRIDE * 4
        h = u32_to_i32(fnv1a32(data_bytes))
        trailer_bytes.extend(struct.pack("<5i", tid, rows, cols, data_off, h))
        trailer_bytes.extend(data_bytes)
        pos_bytes = data_off + len(data_bytes)

    header[HD_FRAME_BYTES] = pos_bytes
    return (
        struct.pack(f"<{HEADER_WORDS}i", *header)
        + struct.pack(f"<{GLOBAL_WORDS}i", *glob)
        + struct.pack(f"<{N_TABLES * DIR_STRIDE}i", *directory)
        + bytes(act_data)
        + bytes(trailer_bytes)
    )


def filter_spob_actions_for_seat(spob: bytes, seat: int) -> tuple[bytes, list[int]]:
    """Filters SPOB Table.ACTIONS to rows with seat == ``seat``, updating header/dir/trailers."""
    summary = inspect_spob(spob)
    mv = memoryview(spob)
    act_dir_off = (DIR_OFFSET_WORDS + ACTIONS_TABLE_ID * DIR_STRIDE) * 4
    _, act_rows, act_cols, act_byte_off, _ = struct.unpack_from("<5i", mv, act_dir_off)
    row_bytes = act_cols * 4
    old_act_bytes = act_rows * row_bytes
    act_end_off = act_byte_off + old_act_bytes

    kept: list[int] = []
    kept_rows = bytearray()
    for r in range(act_rows):
        row_start = act_byte_off + r * row_bytes
        row_seat = struct.unpack_from("<i", mv, row_start + ACT_SEAT * 4)[0]
        if row_seat == seat:
            kept.append(r)
            kept_rows.extend(mv[row_start : row_start + row_bytes])

    delta_bytes = len(kept_rows) - old_act_bytes
    new_total = len(spob) + delta_bytes
    out = bytearray(mv[:act_byte_off])
    out.extend(kept_rows)

    trailer_slice = bytearray(mv[act_end_off:])
    if trailer_slice:
        n_trailers = summary.n_tables - N_TABLES
        cursor = 0
        for _ in range(n_trailers):
            if cursor + 20 > len(trailer_slice):
                break
            _, t_rows, t_cols, t_old_off, _ = struct.unpack_from("<5i", trailer_slice, cursor)
            struct.pack_into("<i", trailer_slice, cursor + 12, t_old_off + delta_bytes)
            cursor += 20 + max(0, t_rows) * t_cols * 4
        out.extend(trailer_slice)

    struct.pack_into("<i", out, HD_FRAME_BYTES * 4, new_total)
    struct.pack_into("<i", out, HD_N_ACTIONS * 4, len(kept))
    struct.pack_into("<i", out, (HEADER_WORDS + GL_ACTING_SEAT) * 4, seat)
    struct.pack_into("<i", out, act_dir_off + 4, len(kept))
    struct.pack_into("<i", out, act_dir_off + 16, u32_to_i32(fnv1a32(kept_rows)))
    return bytes(out), kept


def filter_teammate_comm(
    acting_seat: int,
    comm_mode: bool,
    raw_entries: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Filters teammate private options according to comm_mode and strict fair-play guards."""
    if not comm_mode or not raw_entries:
        return []
    out: list[dict[str, Any]] = []
    for entry in raw_entries:
        seat = int(entry.get("seat", -1))
        if seat == acting_seat or seat < 0 or seat >= 4:
            continue
        screen = str(entry.get("screen", "none"))
        card_reward_opened = bool(entry.get("card_reward_opened", False))
        if screen == "card_reward" and not card_reward_opened:
            continue
        safe_opts = [
            dict(opt, hidden=False)
            for opt in (entry.get("options") or [])
            if not bool(opt.get("hidden", False))
        ]
        intention = entry.get("intention")
        if not safe_opts and intention is None:
            continue
        out.append(
            {
                "seat": seat,
                "screen": screen,
                "card_reward_opened": card_reward_opened,
                "options": safe_opts,
                "intention": intention,
            }
        )
    out.sort(key=lambda e: e["seat"])
    return out


def validate_decision_request(
    meta: dict[str, Any],
    spob: bytes,
    *,
    allow_global_actions: bool = False,
) -> SpobSummary:
    """Server-side fail-closed validation of seat perspective and comm fairness invariants.

    With ``allow_global_actions`` (negotiated in HELLO) and ``meta["global_actions"]`` set, a COMBAT
    frame may carry every active seat's public actions (team-wide Table.ACTIONS for Global B2);
    it must still contain at least one action of the requesting seat.
    """
    mode = meta.get("mode", "partner")
    if not isinstance(mode, str) or mode not in ("partner", "advisor"):
        raise ValueError(f"Unsupported request mode {mode!r}; expected 'partner' or 'advisor'.")
    summary = inspect_spob(spob)
    seat = int(meta.get("seat", -1))
    n_seats = int(meta.get("n_seats", summary.n_seats))
    if seat < 0 or seat >= max(1, n_seats):
        raise FairnessViolationError(f"Invalid request seat {seat} for n_seats={n_seats}.")
    if summary.acting_seat != seat:
        raise FairnessViolationError(
            f"SPOB ACTING_SEAT ({summary.acting_seat}) != request seat ({seat})."
        )
    is_global = bool(meta.get("global_actions", False))
    if is_global:
        if not allow_global_actions:
            raise FairnessViolationError("global_actions=True was not negotiated in HELLO.")
        if summary.kind != KIND_COMBAT:
            raise FairnessViolationError(f"global_actions=True is only valid in COMBAT (got kind={summary.kind}).")
        if any(s < 0 or s >= max(1, n_seats) for s in summary.action_seats):
            raise FairnessViolationError(f"SPOB Table.ACTIONS has out-of-range seats {set(summary.action_seats)}.")
        if seat not in summary.action_seats:
            raise FairnessViolationError(f"Global SPOB Table.ACTIONS has no action for request seat {seat}.")
    elif any(s != seat for s in summary.action_seats):
        raise FairnessViolationError(
            f"SPOB Table.ACTIONS contains actions for seats {set(summary.action_seats)} != {seat}."
        )
    if summary.n_actions <= 0:
        raise FairnessViolationError("DECISION_REQUEST contains 0 legal actions.")

    allow_wait = bool(meta.get("allow_wait", False))
    if allow_wait and summary.kind != KIND_COMBAT:
        raise FairnessViolationError(f"allow_wait=True is only valid in COMBAT (got kind={summary.kind}).")

    comm_mode = bool(meta.get("comm_mode", False))
    comm_entries = meta.get("teammate_comm") or []
    if not comm_mode and len(comm_entries) > 0:
        raise FairnessViolationError("comm_mode=False but teammate_comm is non-empty.")

    for entry in comm_entries:
        e_seat = int(entry.get("seat", -1))
        if e_seat == seat:
            raise FairnessViolationError(f"teammate_comm must not include acting seat {seat}.")
        screen = str(entry.get("screen", "none"))
        opts = entry.get("options") or []
        if screen == "card_reward" and not bool(entry.get("card_reward_opened", False)) and opts:
            raise FairnessViolationError(
                f"Fair-play violation: unopened CardReward options leaked for seat {e_seat}."
            )
        for opt in opts:
            if bool(opt.get("hidden", False)):
                raise FairnessViolationError(
                    f"Fair-play violation: hidden option/cell leaked for seat {e_seat}."
                )
    return summary
