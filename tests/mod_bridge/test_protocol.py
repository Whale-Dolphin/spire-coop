"""Game-independent tests for mod_bridge wire protocol codec and SPOB parity comparison."""
from __future__ import annotations

import asyncio
import struct

import pytest

from spire_coop.mod_bridge.compare_frames import compare_spob_bytes
from spire_coop.mod_bridge.perspective import HD_EPISODE_ID, HD_HOST_US, HD_STEP_ID, build_synthetic_spob
from spire_coop.mod_bridge.protocol import (
    FLAG_HAS_SPOB_BINARY,
    FLAG_NONE,
    WireMessageType,
    WireProtocolError,
    decode_frame,
    encode_message,
    looks_like_http_prefix,
    read_envelope,
)


def test_hello_encode_decode_roundtrip() -> None:
    meta = {
        "protocol_version": 1,
        "schema_version": 1,
        "vocab_hash": -42,
        "catalog_hash": 999,
        "sts2_sha256": "deadbeef",
        "game_version": "v0.114.0",
        "reset_flags": 15131,
        "client_role": "host",
    }
    raw = encode_message(WireMessageType.HELLO, meta)
    env = decode_frame(raw)
    assert env.msg_type == WireMessageType.HELLO
    assert env.flags == FLAG_NONE
    assert env.binary_payload == b""
    assert env.meta == meta


def test_decision_request_preserves_exact_spob_bytes() -> None:
    spob = build_synthetic_spob(
        acting_seat=1,
        actions=[[3, 1, 1, 0, 1, 0, 0], [1, 1, -1, -1, -1, 0, 0]],
        trailers=[(16, 2, [10, 20, 30, 40])],
    )
    meta = {"request_id": 7, "seat": 1, "n_seats": 2, "allow_wait": True, "comm_mode": False, "board_epoch": 3}
    raw = encode_message(WireMessageType.DECISION_REQUEST, meta, spob)
    env = decode_frame(raw)
    assert env.msg_type == WireMessageType.DECISION_REQUEST
    assert env.flags == FLAG_HAS_SPOB_BINARY
    assert env.binary_payload == spob
    assert env.meta["request_id"] == 7


def test_rejects_http_and_malformed_frames() -> None:
    for prefix in (b"GET / HTTP/1.1", b"POST / HTTP/1.1", b"HEAD / HTTP/1.1", b"PUT / HTTP/1.1", b"OPTIONS /"):
        assert looks_like_http_prefix(prefix)
        with pytest.raises(WireProtocolError, match="HTTP"):
            decode_frame(prefix + b"    ")

    with pytest.raises(WireProtocolError, match="SPOB"):
        encode_message(WireMessageType.DECISION_REQUEST, {"request_id": 1}, b"NOPE")

    raw = bytearray(encode_message(WireMessageType.PING, {"ts_ms": 1}))
    struct.pack_into("<H", raw, 6, 1)
    with pytest.raises(WireProtocolError, match="reserved"):
        decode_frame(bytes(raw))

    raw2 = bytearray(encode_message(WireMessageType.PING, {"ts_ms": 1}))
    raw2[5] = FLAG_HAS_SPOB_BINARY
    with pytest.raises(WireProtocolError, match="HAS_SPOB_BINARY"):
        decode_frame(bytes(raw2))


def test_async_chunked_stream_reads_multiple_envelopes() -> None:
    async def _run() -> None:
        spob = build_synthetic_spob(acting_seat=0, actions=[[1, 0, -1, -1, -1, 0, 0]])
        m1 = encode_message(WireMessageType.PING, {"ts_ms": 111})
        m2 = encode_message(WireMessageType.DECISION_REQUEST, {"request_id": 2, "seat": 0}, spob)
        reader = asyncio.StreamReader()
        stream_data = m1 + m2
        for i in range(0, len(stream_data), 3):
            reader.feed_data(stream_data[i : i + 3])
        reader.feed_eof()

        e1 = await read_envelope(reader)
        e2 = await read_envelope(reader)
        e3 = await read_envelope(reader)
        assert e1 is not None and e1.msg_type == WireMessageType.PING
        assert e2 is not None and e2.binary_payload == spob
        assert e3 is None

    asyncio.run(_run())


def test_compare_frames_ignores_volatile_header_and_locates_diffs() -> None:
    host = bytearray(build_synthetic_spob(acting_seat=0, actions=[[1, 0, -1, -1, -1, 0, 0]]))
    client = bytearray(host)
    struct.pack_into("<i", client, HD_EPISODE_ID * 4, 99)
    struct.pack_into("<i", client, HD_STEP_ID * 4, 42)
    struct.pack_into("<i", client, HD_HOST_US * 4, 12345)
    res_ok = compare_spob_bytes(bytes(host), bytes(client))
    assert res_ok.equal

    struct.pack_into("<i", client, 640, 3)  # ACTIONS[0, 0] verb 1 -> 3
    res_diff = compare_spob_bytes(bytes(host), bytes(client))
    assert not res_diff.equal
    assert "ACTIONS[0,0]" in res_diff.summary
