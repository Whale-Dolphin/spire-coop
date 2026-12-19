"""Byte-for-byte SPOB parity checker between SpireHost and real-client mod frame dumps.

Masks only HEADER_VOLATILE = {EPISODE_ID, STEP_ID, AUTO_STEPS, HOST_US} (spire/schema.py)
and reports the exact header/global/table/row/col of any mismatch.
"""
from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

from spire_coop.mod_bridge.perspective import (
    DATA_OFFSET_WORDS,
    DIR_OFFSET_WORDS,
    DIR_STRIDE,
    HD_AUTO_STEPS,
    HD_EPISODE_ID,
    HD_HOST_US,
    HD_STEP_ID,
    HEADER_WORDS,
    N_TABLES,
)

HEADER_VOLATILE = frozenset({HD_EPISODE_ID, HD_STEP_ID, HD_AUTO_STEPS, HD_HOST_US})
TABLE_NAMES = (
    "SEATS",
    "CARDS",
    "VARS",
    "CREATURES",
    "POWERS",
    "INTENTS",
    "RELICS",
    "POTIONS",
    "ORBS",
    "ARROWS",
    "MAP_NODES",
    "MAP_EDGES",
    "OPTIONS",
    "REFS",
    "CELLS",
    "ACTIONS",
)


@dataclass(frozen=True)
class ParityResult:
    equal: bool
    summary: str
    first_diff_word: int = -1


def mask_volatile_header(spob: bytes) -> bytes:
    """Returns a copy of ``spob`` with HEADER_VOLATILE words zeroed out."""
    if len(spob) < HEADER_WORDS * 4:
        raise ValueError(f"SPOB shorter than header ({len(spob)} bytes).")
    buf = bytearray(spob)
    for w in HEADER_VOLATILE:
        struct.pack_into("<i", buf, w * 4, 0)
    return bytes(buf)


def compare_spob_bytes(host_spob: bytes, client_spob: bytes) -> ParityResult:
    """Compares two SPOB frames byte-for-byte after masking HEADER_VOLATILE."""
    a = mask_volatile_header(host_spob)
    b = mask_volatile_header(client_spob)
    if a == b:
        return ParityResult(equal=True, summary=f"MATCH ({len(a)} bytes, 0 diffs)")

    if len(a) != len(b):
        return ParityResult(
            equal=False,
            summary=f"LENGTH_MISMATCH: host={len(a)} bytes vs client={len(b)} bytes",
        )

    n_words = len(a) // 4
    for w in range(n_words):
        va = struct.unpack_from("<i", a, w * 4)[0]
        vb = struct.unpack_from("<i", b, w * 4)[0]
        if va != vb:
            loc = _describe_word(a, w)
            return ParityResult(
                equal=False,
                summary=f"DIFF at word {w} (byte {w * 4}, {loc}): host={va} vs client={vb}",
                first_diff_word=w,
            )

    return ParityResult(equal=False, summary="TAIL_BYTE_DIFF (unaligned trailing bytes)")


def _describe_word(spob: bytes, w: int) -> str:
    if w < HEADER_WORDS:
        return f"HEADER[{w}]"
    if w < DIR_OFFSET_WORDS:
        return f"GLOBAL[{w - HEADER_WORDS}]"
    if w < DATA_OFFSET_WORDS:
        rel = w - DIR_OFFSET_WORDS
        tid, field = divmod(rel, DIR_STRIDE)
        tname = TABLE_NAMES[tid] if tid < len(TABLE_NAMES) else f"T{tid}"
        return f"DIR[{tname}].field{field}"
    byte_pos = w * 4
    for tid in range(N_TABLES):
        off = (DIR_OFFSET_WORDS + tid * DIR_STRIDE) * 4
        _, rows, cols, byte_off, _ = struct.unpack_from("<5i", spob, off)
        end = byte_off + rows * cols * 4
        if byte_off <= byte_pos < end and cols > 0:
            elem = (byte_pos - byte_off) // 4
            r, c = divmod(elem, cols)
            return f"{TABLE_NAMES[tid]}[{r},{c}]"
    return "TRAILER"


def main() -> int:
    ap = argparse.ArgumentParser(description="Byte-for-byte SPOB parity checker (SpireHost vs client mod)")
    ap.add_argument("host_frame", type=Path)
    ap.add_argument("client_frame", type=Path)
    args = ap.parse_args()
    res = compare_spob_bytes(args.host_frame.read_bytes(), args.client_frame.read_bytes())
    print(res.summary)
    return 0 if res.equal else 1


if __name__ == "__main__":
    sys.exit(main())
