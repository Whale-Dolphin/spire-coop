"""WC580 BF16 export lacks the append-only ID registry required by the Windows client."""
import hashlib
import json
from pathlib import Path

ACTOR_SHA256 = "94c8370c8847c037d6cab1f594c85454780d555600ac509edcd66fbc4566d847"


def with_training_registry(state):
    if (state.get("format") != "team_global_b2/1" or state.get("vocab_hash") != 946162464
            or state.get("vocab_registry") or "boss_features.weight" not in state.get("state_dict", {})):
        return state
    raw = Path(__file__).with_name("wc580_vocab.txt").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != "9b30abe844b8fbf85890d1b72f58f658514aa9fba9c803c288c9f05f52696002":
        raise ValueError("Invalid WC580 training token registry")
    return dict(state, vocab_registry=json.loads(raw))
