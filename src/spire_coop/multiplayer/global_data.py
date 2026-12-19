from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import numpy as np
from spire.cycle import CycleBan
from spire.proto import Frame, parse_frame

from spire_coop.evaluation.panels_n1000 import default_exclude_dirs
from spire_coop.multiplayer.env.mp_env import MultiplayerEnv

PANEL_DIRS = default_exclude_dirs()
RESERVED_3M_BAND = (3_000_000, 4_000_000)
SCHEMA = "team_ctrl_label/1"
ANCHOR_SCHEMA = "team_ctrl_anchor/1"


def new_cycle_bans(vocab: Any, n_seats: int) -> list[CycleBan]:
    """Same CycleBan settings as the M1 evaluator."""
    return [
        CycleBan(vocab, commit_select=False, mode="mask", mask_dominated_potion_discard=True)
        for _ in range(n_seats)
    ]


def active_combat_seats(frame: Frame, n_seats: int) -> list[int]:
    """`MultiplayerEnv._active_combat_seats` itself, run without an env (offer_undo_end_turn=False)."""
    stub = SimpleNamespace(_n_seats=int(n_seats), cfg=SimpleNamespace(offer_undo_end_turn=False))
    return MultiplayerEnv._active_combat_seats(stub, frame)


class NpzFrameStore:
    """Resolves `frame_ref = "<npz file>#<key>"` relative to the label file's directory."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self._files: dict[str, Any] = {}

    def get(self, frame_ref: str) -> Frame:
        fname, key = frame_ref.split("#", 1)
        if fname not in self._files:
            self._files[fname] = np.load(self.base_dir / fname)
        return parse_frame(self._files[fname][key].tobytes())


def check_label_header(label: Mapping[str, Any], *, game_version: str, vocab_hash: int) -> None:
    if label.get("schema") not in (SCHEMA, ANCHOR_SCHEMA):
        raise ValueError(f"schema {label.get('schema')!r} not in {(SCHEMA, ANCHOR_SCHEMA)}")
    if str(label["game_version"]) != game_version:
        raise ValueError(f"label game_version {label['game_version']} != live {game_version}")
    if int(label["vocab_hash"]) != int(vocab_hash):
        raise ValueError(f"label vocab_hash {label['vocab_hash']} != live {vocab_hash}")


def label_score_meta(label: Mapping[str, Any]) -> dict[str, Any]:
    """score_def, the potion cost already inside the fight score, and native cap telemetry.

    solver.py (first batch, team_fight_v1) scored fights with --fight-potion-penalty 0.0 and did not record it;
    solver_v2 records `fight_potion_penalty` in solver_cfg and puts the search point telemetry (incl.
    fight_cap_hits = rollouts that ended "capped") into the label itself as `search_point`."""
    cfg = label.get("solver_cfg") or {}
    meta: dict[str, Any] = {
        "score_def": str(label.get("score_def", cfg.get("score_def", "?"))),
        "solver_fight_potion_penalty": float(cfg.get("fight_potion_penalty", 0.0)),
    }
    sp = label.get("search_point")
    if sp is not None:
        meta["fight_cap_hits"] = int(sp["fight_cap_hits"])
    return meta


def iter_label_lines(paths: Iterable[Path]) -> Iterable[tuple[Path, dict]]:
    for p in paths:
        with Path(p).open() as f:
            for line in f:
                if line.strip():
                    yield Path(p), json.loads(line)


def finished_episodes(shard_dir: Path, *, only_won: bool = False) -> dict[str, str]:
    """seed (as the label string) -> outcome, for episodes in `<shard>/summary.json.done.jsonl` (the solver's
    --resume ledger: an episode is listed only after all its labels / anchors / frames were written)."""
    ledger = Path(shard_dir) / "summary.json.done.jsonl"
    out: dict[str, str] = {}
    with ledger.open() as f:
        for line in f:
            if line.strip():
                ep = json.loads(line)
                if not only_won or ep.get("outcome") == "win":
                    out[str(ep["seed"])] = str(ep.get("outcome"))
    return out


def search_point_cap_hits(shard_dir: Path) -> dict[tuple[str, int], int]:
    """(seed string, step_id) -> fight_cap_hits from `<shard>/summary.json` search_point_records (keyed by ep_idx,
    mapped to seeds through the ledger). NOTE: the solver keeps these records only for episodes run by the current
    process, so after a --resume the earlier episodes have no record (their labels come back "unlinked")."""
    d = Path(shard_dir)
    idx2seed: dict[int, str] = {}
    with (d / "summary.json.done.jsonl").open() as f:
        for line in f:
            if line.strip():
                ep = json.loads(line)
                idx2seed[int(ep["ep_idx"])] = str(ep["seed"])
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
    out: dict[tuple[str, int], int] = {}
    for r in summ.get("search_point_records", ()):
        seed = idx2seed.get(int(r["ep_idx"]))
        if seed is not None:
            out[(seed, int(r["step_id"]))] = int(r.get("fight_cap_hits", 0))
    return out
