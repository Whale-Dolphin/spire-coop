"""Export Global actor weights without training state."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from spire_coop.models.solo_student import StudentConfig, make_student_tokenizer_config

FORMAT = "team_global_b2/1"


def compute_vocab_content_hash(vocab_obj: Mapping[str, Any]) -> int:
    """Platform-independent canonical hash of `vocab.json` ignoring `sts2_sha256`."""
    normalized = dict(vocab_obj)
    normalized["sts2_sha256"] = ""
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "little", signed=True)


def extract_vocab_registry(vocab_obj: Mapping[str, Any]) -> dict[str, list[str]]:
    """Extract pure token-name -> embedding-row index registry (no game text/assets)."""
    cats = vocab_obj.get("categories")
    if not isinstance(cats, Mapping):
        raise ValueError("vocab.json missing 'categories'")
    return {str(name): [str(e) for e in cat["entries"]] for name, cat in sorted(cats.items())}


def export_checkpoint(
    checkpoint: Path,
    output: Path,
    *,
    vocab_json: Path | None = None,
) -> str:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    key = {
        FORMAT: "state_dict",
        "team_global_b2_resume/1": "model_state_dict",
        "team_global_b2_ppo_resume/1": "actor_state_dict",
    }.get(state.get("format"))
    if key is None or not state.get(key):
        raise ValueError("Expected a Global B2 actor checkpoint")
    actor = {}
    for name, tensor in state[key].items():
        name = name.removeprefix("_orig_mod.")
        if name in actor or not torch.is_tensor(tensor) or name.startswith(("critic.", "optimizer.")):
            raise ValueError(f"Invalid actor entry {name}")
        actor[name] = (tensor.bfloat16() if tensor.is_floating_point() else tensor).contiguous().clone()
    features = any(k.startswith("team_features.") for k in actor)
    meta = state.get("config_check", {})
    if state.get("team_features", features) != features:
        raise ValueError("Inconsistent team_features flag")
    payload: dict[str, Any] = dict(
        format=FORMAT,
        state_dict=actor,
        team_features=features,
        vocab_hash=int(state.get("vocab_hash", meta.get("vocab_hash"))),
        tokenizer_config=state.get("tokenizer_config", dataclasses.asdict(make_student_tokenizer_config())),
        student_config=state.get("student_config", StudentConfig().to_dict()),
    )
    if isinstance(state.get("vocab_registry"), Mapping):
        payload["vocab_registry"] = dict(state["vocab_registry"])
    if state.get("vocab_content_hash") is not None:
        payload["vocab_content_hash"] = int(state["vocab_content_hash"])
    if state.get("vocab_version") is not None:
        payload["vocab_version"] = int(state["vocab_version"])
    if state.get("game_version") is not None:
        payload["game_version"] = str(state["game_version"])
    if vocab_json is not None:
        vobj = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
        payload["vocab_registry"] = extract_vocab_registry(vobj)
        payload["vocab_content_hash"] = compute_vocab_content_hash(vobj)
        payload["vocab_version"] = int(vobj.get("vocab_version", 1))
        payload["game_version"] = str(vobj.get("game_version", ""))
    with output.open("xb") as stream:
        torch.save(payload, stream)
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"{digest}  {output.name}  {output.stat().st_size} bytes")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--vocab-json",
        type=Path,
        default=None,
        help="Optional vocab.json to embed cross-platform vocab_content_hash & append-only vocab_registry",
    )
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output, vocab_json=args.vocab_json)


if __name__ == "__main__":
    main()
