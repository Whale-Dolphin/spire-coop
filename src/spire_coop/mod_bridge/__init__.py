"""Local TCP inference bridge between the in-game STS2 multiplayer AI mod and `CoopPolicy`."""
from __future__ import annotations

from spire_coop.mod_bridge.backend import CoopPolicyBackend, DummyPolicyBackend, PolicyBackend, PolicyOutput
from spire_coop.mod_bridge.comm_bridge import (
    KIND_TO_SCREEN_NAME,
    SCREEN_NAME_TO_KIND,
    private_snapshots_to_wire_comm,
    wire_comm_to_comm_options,
)
from spire_coop.mod_bridge.compare_frames import ParityResult, compare_spob_bytes, mask_volatile_header
from spire_coop.mod_bridge.perspective import (
    FairnessViolationError,
    SpobSummary,
    build_synthetic_spob,
    filter_spob_actions_for_seat,
    filter_teammate_comm,
    inspect_spob,
    validate_decision_request,
)
from spire_coop.mod_bridge.protocol import (
    PROTOCOL_VERSION,
    SCHEMA_VERSION,
    WireEnvelope,
    WireMessageType,
    WireProtocolError,
    decode_frame,
    encode_message,
    looks_like_http_prefix,
    read_envelope,
    write_envelope,
)
from spire_coop.mod_bridge.server import HandshakeExpectation, MultiplayerInferenceServer
from spire_coop.mod_bridge.wait_logic import SeatControlMode, SeatTurnState, WaitCoordinator, mask_and_softmax

__all__ = [
    "CoopPolicyBackend",
    "DummyPolicyBackend",
    "FairnessViolationError",
    "HandshakeExpectation",
    "KIND_TO_SCREEN_NAME",
    "MultiplayerInferenceServer",
    "ParityResult",
    "PolicyBackend",
    "PolicyOutput",
    "PROTOCOL_VERSION",
    "SCHEMA_VERSION",
    "SCREEN_NAME_TO_KIND",
    "SeatControlMode",
    "SeatTurnState",
    "SpobSummary",
    "WaitCoordinator",
    "WireEnvelope",
    "WireMessageType",
    "WireProtocolError",
    "build_synthetic_spob",
    "compare_spob_bytes",
    "decode_frame",
    "encode_message",
    "filter_spob_actions_for_seat",
    "filter_teammate_comm",
    "inspect_spob",
    "looks_like_http_prefix",
    "mask_and_softmax",
    "mask_volatile_header",
    "private_snapshots_to_wire_comm",
    "read_envelope",
    "validate_decision_request",
    "wire_comm_to_comm_options",
    "write_envelope",
]
