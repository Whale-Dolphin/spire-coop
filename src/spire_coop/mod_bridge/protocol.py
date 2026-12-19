"""Wire protocol codec for STS2 multiplayer AI mod Protocol v1.

Byte-compatible with `Sts2AiMp.Core.Protocol.WireCodec`:

Frame layout (all little-endian):
  [0..4)   uint32 total_len  = 8 + json_len + bin_len
  [4]      uint8  msg_type   (WireMessageType)
  [5]      uint8  flags      (bit 0 = HAS_SPOB_BINARY)
  [6..8)   uint16 reserved   (must be 0)
  [8..12)  uint32 json_len   (UTF-8 JSON length)
  [12..12+J)     json_bytes
  [12+J..4+L)    bin_bytes   (raw SpireHost SPOB bytes for DECISION_REQUEST)
"""
from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

PROTOCOL_VERSION = 1
SCHEMA_VERSION = 1
HEADER_BYTES = 12
MIN_TOTAL_LEN = 8
MAX_TOTAL_LEN = 8 * 1024 * 1024
SPOB_MAGIC = 0x424F5053  # b"SPOB"

FLAG_NONE = 0
FLAG_HAS_SPOB_BINARY = 1 << 0

_LEN_STRUCT = struct.Struct("<I")
_BODY_HDR_STRUCT = struct.Struct("<BBHI")
_HTTP_PREFIXES = (b"GET ", b"POST", b"PUT ", b"HEAD", b"OPTI")


class WireMessageType(IntEnum):
    HELLO = 1
    HELLO_ACK = 2
    DECISION_REQUEST = 3
    DECISION_REPLY = 4
    STATE_EVENT = 5
    PING = 6
    PONG = 7
    ERROR = 8
    GOODBYE = 9


class WireProtocolError(ValueError):
    """Raised when an incoming or outgoing frame violates Protocol v1."""


@dataclass(frozen=True)
class WireEnvelope:
    msg_type: WireMessageType
    flags: int
    meta: dict[str, Any]
    binary_payload: bytes = b""


def looks_like_http_prefix(first4: bytes) -> bool:
    return len(first4) >= 4 and first4[:4] in _HTTP_PREFIXES


def encode_message(
    msg_type: WireMessageType,
    meta: dict[str, Any],
    binary_payload: bytes = b"",
) -> bytes:
    """Encodes a protocol envelope into bytes ready for TCP write."""
    if msg_type == WireMessageType.DECISION_REQUEST:
        if len(binary_payload) < 4 or _LEN_STRUCT.unpack_from(binary_payload, 0)[0] != SPOB_MAGIC:
            raise WireProtocolError("DECISION_REQUEST must carry a valid SPOB binary frame.")

    json_bytes = json.dumps(meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    total_len = 8 + len(json_bytes) + len(binary_payload)
    if total_len < MIN_TOTAL_LEN or total_len > MAX_TOTAL_LEN:
        raise WireProtocolError(f"total_len {total_len} out of bounds [{MIN_TOTAL_LEN}, {MAX_TOTAL_LEN}].")

    flags = FLAG_HAS_SPOB_BINARY if binary_payload else FLAG_NONE
    header = _LEN_STRUCT.pack(total_len) + _BODY_HDR_STRUCT.pack(int(msg_type), flags, 0, len(json_bytes))
    return header + json_bytes + binary_payload


def decode_frame(raw: bytes | memoryview) -> WireEnvelope:
    """Decodes one complete framed message (including its 4-byte total_len prefix)."""
    mv = memoryview(raw)
    if len(mv) < HEADER_BYTES:
        raise WireProtocolError(f"Frame too short ({len(mv)} bytes).")
    if looks_like_http_prefix(bytes(mv[:4])):
        raise WireProtocolError("Rejected HTTP traffic on binary inference socket.")
    total_len = _LEN_STRUCT.unpack_from(mv, 0)[0]
    if total_len < MIN_TOTAL_LEN or total_len > MAX_TOTAL_LEN:
        raise WireProtocolError(f"Invalid total_len {total_len}.")
    if len(mv) != 4 + total_len:
        raise WireProtocolError(f"Frame length mismatch: expected {4 + total_len}, got {len(mv)}.")
    return _parse_body(mv[4:])


def _parse_body(body: memoryview) -> WireEnvelope:
    if len(body) < MIN_TOTAL_LEN:
        raise WireProtocolError(f"Body too short ({len(body)} bytes).")
    raw_type, flags, reserved, json_len = _BODY_HDR_STRUCT.unpack_from(body, 0)
    try:
        msg_type = WireMessageType(raw_type)
    except ValueError as exc:
        raise WireProtocolError(f"Unknown wire message type {raw_type}.") from exc
    if reserved != 0:
        raise WireProtocolError(f"Non-zero reserved field {reserved}.")

    avail = len(body) - 8
    if json_len > avail:
        raise WireProtocolError(f"json_len {json_len} exceeds available payload {avail}.")

    bin_len = avail - json_len
    has_flag = bool(flags & FLAG_HAS_SPOB_BINARY)
    if has_flag != (bin_len > 0):
        raise WireProtocolError(
            f"HAS_SPOB_BINARY flag ({has_flag}) disagrees with binary length ({bin_len})."
        )

    json_slice = bytes(body[8 : 8 + json_len])
    bin_slice = bytes(body[8 + json_len :]) if bin_len > 0 else b""

    if msg_type == WireMessageType.DECISION_REQUEST:
        if len(bin_slice) < 4 or _LEN_STRUCT.unpack_from(bin_slice, 0)[0] != SPOB_MAGIC:
            raise WireProtocolError("DECISION_REQUEST missing valid SPOB magic.")

    try:
        meta = json.loads(json_slice.decode("utf-8")) if json_slice else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WireProtocolError(f"Malformed JSON metadata: {exc}") from exc
    if not isinstance(meta, dict):
        raise WireProtocolError("JSON metadata root must be an object.")

    return WireEnvelope(msg_type=msg_type, flags=flags, meta=meta, binary_payload=bin_slice)


async def read_envelope(reader: asyncio.StreamReader) -> WireEnvelope | None:
    """Reads one framed message from an asyncio StreamReader; returns None on clean EOF."""
    try:
        prefix = await reader.readexactly(4)
    except asyncio.IncompleteReadError as exc:
        if len(exc.partial) == 0:
            return None
        raise WireProtocolError(f"Unexpected EOF in length prefix ({len(exc.partial)}/4 bytes).") from exc

    if looks_like_http_prefix(prefix):
        raise WireProtocolError("Rejected HTTP traffic on binary inference socket.")

    total_len = _LEN_STRUCT.unpack_from(prefix, 0)[0]
    if total_len < MIN_TOTAL_LEN or total_len > MAX_TOTAL_LEN:
        raise WireProtocolError(f"Invalid total_len {total_len}.")

    try:
        body = await reader.readexactly(total_len)
    except asyncio.IncompleteReadError as exc:
        raise WireProtocolError(
            f"Unexpected EOF in body ({len(exc.partial)}/{total_len} bytes)."
        ) from exc

    return _parse_body(memoryview(body))


async def write_envelope(
    writer: asyncio.StreamWriter,
    msg_type: WireMessageType,
    meta: dict[str, Any],
    binary_payload: bytes = b"",
) -> None:
    frame = encode_message(msg_type, meta, binary_payload)
    writer.write(frame)
    await writer.drain()
