"""Export Global actor weights without training state."""

import argparse
import dataclasses
import hashlib
from pathlib import Path

import torch

from spire_coop.models.solo_student import StudentConfig, make_student_tokenizer_config

FORMAT = "team_global_b2/1"


def export_checkpoint(checkpoint: Path, output: Path) -> str:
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
    payload = dict(
        format=FORMAT,
        state_dict=actor,
        team_features=features,
        vocab_hash=int(state.get("vocab_hash", meta.get("vocab_hash"))),
        tokenizer_config=state.get("tokenizer_config", dataclasses.asdict(make_student_tokenizer_config())),
        student_config=state.get("student_config", StudentConfig().to_dict()),
    )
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
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
