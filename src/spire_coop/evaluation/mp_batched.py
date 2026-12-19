#!/usr/bin/env python3
"""Batched Single-GPU Multiplayer Evaluator (`eval_mp_batched.py`) for M2 Milestone Gates.

Replaces per-worker batch=1 CUDA evaluation (`eval_mp_zeroshot.py`) with a single-GPU-process
batched inference architecture:
  - Main process owns the ONLY CUDA context, loading 1+ policies:
      * Solo `SpireToE2EStudent` (`spire_e2e_student/1`, e.g. B2 12.3M)
      * M1 or M2 `MultiSeatSpireStudent` (`mp_spire_student/1`, `mp_m1_resume/1`,
        `mp_m2_resume/1`, `mp_ppo_student/1`, `mp_m2_student/1`)
      * Optional frozen partner policy (`--partner-mode frozen_b2 --partner-ckpt <path>`)
  - `W` spawned CPU worker processes each host `E` SpireHost `MultiplayerEnv` instances
    (e.g. 32–48 workers x 2–4 envs on G4 -> active batch 32–128), encode `ego_frame`
    with `Tokenizer`, maintain per-seat `CycleBan` & full telemetry, and send compact
    `SampleBlock` packets over `Pipe`.
  - Main process coalesces ready workers into dynamic batches (32–128), runs bf16/fp32
    packed Varlen forward (`forward_student_packed` / `forward_mp_student_packed`, with
    automatic dense fallback), selects greedy actions, and immediately dispatches steps
    back so SpireHosts advance while GPU serves the next batch.

Compatibility & parity guarantees:
  - Does NOT modify `eval_mp_zeroshot.py`.
  - 100% schema-compatible JSONL & `.summary.json` output (including MultiplayerOnly,
    shared events, treasure collisions, MEND HP, potion ratios, and all 6 collaboration
    metrics) directly readable by `eval_mp_m2_gate.py`.
  - Crash-safe append & resume by `(n_seats, seed)`.
  - Dual codebase version compatibility: runs cleanly on BOTH G4 M1-era `mp_student.py`
    (no `mp_coop_catalog.py`, no `load_mp_state_dict`, older `SingleSeatExtras` fields)
    AND new Mac `mp_student.py` (`waiting_rel_seats`, `wait_streak`, MEND override,
    coop summary features).
"""
from __future__ import annotations

from spire_coop.config import (
    default_coop_panels_dir,
    default_host_cmd,
    default_vocab_path,
)
import argparse
import dataclasses
import gzip
import inspect
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait as mp_wait
import os
from pathlib import Path
import queue
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

# Enforce offline & single-threaded CPU ops BEFORE importing torch/numpy
os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("DOTNET_TC_QuickJit", "0")
os.environ.setdefault("DOTNET_GCConserveMemory", "9")
os.environ.setdefault("DOTNET_EnableDiagnostics", "0")
os.environ.setdefault("DOTNET_PROCESSOR_COUNT", "1")

# Path resolution strictly relative to __file__ first (works on G4 /content, Mac, and isolated tarballs)
import numpy as np
import torch
from torch import Tensor

from spire_coop.multiplayer.env.mp_env import (
    CHARS,
    DEFAULT_MP_RESET_FLAGS,
    HelperAiConfig,
    MpEnvConfig,
    MultiplayerEnv,
    strip_frame_trailers,
)

# Optional collaboration catalog (present on new Mac / M2 bundle; graceful None fallback on M1-era G4)
try:
    from spire_coop.models.mp_coop_catalog import MpCoopCatalog, build_mp_coop_catalog
except Exception:
    MpCoopCatalog = Any  # type: ignore[misc, assignment]
    build_mp_coop_catalog = None  # type: ignore[assignment]

# Reuse `is_vote_explore_frame` from `mp_rollout` (with identical fallback for M1-era G4 codebases)
try:
    from spire_coop.multiplayer.distill.rollout import is_vote_explore_frame as _mp_is_vote_explore_frame
except Exception:
    _mp_is_vote_explore_frame = None  # type: ignore[assignment]

DEFAULT_HOST_CMD = default_host_cmd()
DEFAULT_VOCAB_DIR = str(default_vocab_path().parent)
DEFAULT_MP_PANEL_DIR = str(default_coop_panels_dir())

_MP_STUDENT_FORMATS: frozenset[str] = frozenset(
    {
        "mp_spire_student/1",
        "mp_m1_resume/1",
        "mp_m2_resume/1",
        "mp_ppo_student/1",
        "mp_m2_student/1",
    }
)
_MP_RESUME_FORMATS: frozenset[str] = frozenset({"mp_m1_resume/1", "mp_m2_resume/1"})


# ============================================================================
# Shared Helpers (Self-Contained for M1-Era & New Mac Version Compatibility)
# ============================================================================


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _resolve_bool_switch(flag_val: bool, explicit_mode: str | None) -> bool:
    if explicit_mode is not None:
        return explicit_mode == "on"
    return bool(flag_val)


def _softmax_masked(logits: np.ndarray) -> np.ndarray:
    """Stable softmax over finite entries of `logits`; masked (`-inf`) entries get 0.0."""
    z = np.asarray(logits, dtype=np.float64)
    out = np.zeros_like(z, dtype=np.float32)
    fin = np.isfinite(z)
    if not bool(fin.any()):
        if len(out) > 0:
            out[0] = 1.0
        return out
    zm = z[fin]
    zm = zm - float(np.max(zm))
    ex = np.exp(zm)
    s = float(np.sum(ex))
    out[fin] = (ex / max(s, 1e-12)).astype(np.float32)
    return out


def _sample_from_masked_logits(logits: np.ndarray, temp: float, rng: np.random.Generator) -> int:
    """Sample an action index from `softmax(z / temp)` over finite entries of `logits`."""
    z = np.asarray(logits, dtype=np.float64)
    fin = np.isfinite(z)
    if not bool(fin.any()):
        return 0
    fin_idx = np.flatnonzero(fin)
    if len(fin_idx) == 1:
        return int(fin_idx[0])
    zm = z[fin_idx] / float(temp)
    zm = zm - float(np.max(zm))
    ex = np.exp(zm)
    s = float(np.sum(ex))
    if not (math.isfinite(s) and s > 0.0):
        return int(fin_idx[int(np.argmax(z[fin_idx]))])
    p = ex / s
    p = p / float(np.sum(p))
    return int(rng.choice(fin_idx, p=p))


def _is_vote_explore_frame_compat(frame: Any) -> bool:
    """Classify multi-seat MAP vote & shared EVENT vote screens (reuses `mp_rollout.is_vote_explore_frame`)."""
    if _mp_is_vote_explore_frame is not None:
        return bool(_mp_is_vote_explore_frame(frame))
    from spire.schema import EventFlag, G, Kind

    n_seats = int(frame.gvals[G.N_SEATS])
    if n_seats <= 1:
        return False
    kind = int(frame.gvals[G.KIND])
    if kind == int(Kind.MAP):
        return True
    if kind == int(Kind.EVENT) and bool(int(frame.gvals[G.EVENT_FLAGS]) & int(EventFlag.SHARED)):
        return True
    return False


def compute_treasure_voted_action_mask(
    raw_frame: Any,
    acting_seat: int,
    legal_host_actions: Sequence[int],
) -> np.ndarray | None:
    """Return a bool mask over `legal_host_actions` for TREASURE_RELIC options already voted by another seat.

    Strictly scoped to multi-seat `Kind.TREASURE` (`TreasurePhase.RELIC`) screens so `MAP` and shared `EVENT`
    votes (where consensus is beneficial) and non-relic actions (e.g. potions) are never touched.
    Returns `None` unless at least one already-voted relic AND at least one unvoted relic are legal.
    """
    from spire.schema import ActionCol, G, Kind, OptionCol, OptionKind, Table, TreasurePhase, Verb

    gvals = raw_frame.gvals
    n_seats = int(gvals[G.N_SEATS])
    if n_seats <= 1:
        return None
    if int(gvals[G.KIND]) != int(Kind.TREASURE) or int(gvals[G.KIND_SUB]) != int(TreasurePhase.RELIC):
        return None

    acts_tbl = raw_frame.table(Table.ACTIONS)
    opts_tbl = raw_frame.table(Table.OPTIONS)
    if len(acts_tbl) == 0 or len(opts_tbl) == 0:
        return None

    all_seat_bits = (1 << min(n_seats, 4)) - 1
    self_bit = (1 << acting_seat) if 0 <= acting_seat < 4 else 0
    other_bits_mask = all_seat_bits & (~self_bit)
    if other_bits_mask == 0:
        return None

    n_sh = len(legal_host_actions)
    voted_mask = np.zeros(n_sh, dtype=np.bool_)
    has_voted = False
    has_unvoted = False
    for loc_a, h_idx in enumerate(legal_host_actions):
        if not (0 <= h_idx < len(acts_tbl)):
            continue
        ar = acts_tbl[h_idx]
        if int(ar[int(ActionCol.VERB)]) != int(Verb.CHOOSE_OPTION):
            continue
        if int(ar[int(ActionCol.SRC_TABLE)]) != int(Table.OPTIONS):
            continue
        sr = int(ar[int(ActionCol.SRC_ROW)])
        if not (0 <= sr < len(opts_tbl)):
            continue
        if int(opts_tbl[sr, int(OptionCol.KIND)]) != int(OptionKind.TREASURE_RELIC):
            continue
        vbits = (int(opts_tbl[sr, int(OptionCol.FLAGS)]) >> 7) & other_bits_mask
        if vbits != 0:
            voted_mask[loc_a] = True
            has_voted = True
        else:
            has_unvoted = True

    return voted_mask if (has_voted and has_unvoted) else None


def apply_treasure_vote_logit_penalty(
    logits: np.ndarray,
    voted_mask: np.ndarray | None,
    penalty: float,
) -> np.ndarray:
    """Subtract soft `penalty` (>0) from already-voted treasure relic logits (returns a new array if modified)."""
    if penalty <= 0.0 or voted_mask is None:
        return logits
    out = np.array(logits, dtype=np.float32, copy=True)
    n = min(len(out), len(voted_mask))
    if n > 0:
        m = np.asarray(voted_mask[:n], dtype=np.bool_)
        if bool(m.any()):
            out[:n][m] -= float(penalty)
    return out


def _load_mp_only_card_ids(vocab_dir: Path) -> frozenset[int]:
    """Load integer card vocab IDs marked `multiplayer_constraint == 'MultiplayerOnly'` in `catalog.json`."""
    cat_path = vocab_dir / "catalog.json"
    if not cat_path.is_file():
        return frozenset()
    try:
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        cards = cat.get("categories", {}).get("card", {})
        return frozenset(
            int(k)
            for k, vs in cards.items()
            if any(
                isinstance(x, dict) and x.get("multiplayer_constraint") == "MultiplayerOnly"
                for x in (vs if isinstance(vs, list) else [vs])
            )
        )
    except Exception:
        return frozenset()


def _load_card_rarity_map(vocab_dir: Path) -> dict[int, str]:
    """Load `card_id -> rarity_str` mapping from `catalog.json` (empty dict if unavailable)."""
    cat_path = vocab_dir / "catalog.json"
    if not cat_path.is_file():
        return {}
    try:
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        cards = cat.get("categories", {}).get("card", {})
        out: dict[int, str] = {}
        for k, vs in cards.items():
            entries = vs if isinstance(vs, list) else [vs]
            for x in entries:
                if isinstance(x, dict) and x.get("rarity"):
                    out[int(k)] = str(x["rarity"])
                    break
        return out
    except Exception:
        return {}


def _vocab_name(vocab: Any, category: str, vid: int) -> str:
    """Safe vocab id -> string name lookup."""
    if vocab is None or vid < 0:
        return "UNKNOWN"
    try:
        cat = vocab[category]
        entries = getattr(cat, "entries", None)
        if entries is not None and 0 <= vid < len(entries):
            return str(entries[vid])
    except Exception:
        pass
    return f"{category}#{vid}"


def _resolve_student_weights_key(ck: Mapping[str, Any], fmt: str, weights_key: str) -> str:
    if weights_key != "auto":
        if weights_key not in ck or not isinstance(ck[weights_key], dict):
            raise KeyError(
                f"Requested --student-weights={weights_key!r} not found in checkpoint keys: {list(ck.keys())}"
            )
        return weights_key
    if fmt in _MP_RESUME_FORMATS:
        pref = ("ema_state_dict", "student_state_dict", "actor_ema", "actor_state_dict", "state_dict", "ema", "model")
    else:
        pref = ("state_dict", "ema", "ema_state_dict", "actor_ema", "model", "student_state_dict", "actor_state_dict")
    chosen = next((k for k in pref if k in ck and isinstance(ck[k], dict)), None)
    if chosen is None:
        raise KeyError(f"Checkpoint lacks recognizable weight dict among {pref}; keys={list(ck.keys())}")
    return chosen


def _load_mp_state_dict_compat(net: Any, sd: Mapping[str, Tensor]) -> tuple[list[str], list[str]]:
    """Load MultiSeatSpireStudent state_dict across BOTH old M1-era G4 and new Mac codebases."""
    if hasattr(net, "load_mp_state_dict"):
        return net.load_mp_state_dict(sd, strict_base=True)
    # Fallback for M1-era G4 `mp_student.py` lacking `load_mp_state_dict`:
    model_keys = set(net.state_dict().keys())
    cleaned = {
        k.removeprefix("_orig_mod."): v
        for k, v in sd.items()
        if k.removeprefix("_orig_mod.") in model_keys
    }
    res = net.load_state_dict(cleaned, strict=False)
    missing = list(res.missing_keys)
    unexpected = list(res.unexpected_keys)
    bad_missing = [k for k in missing if k.startswith("base.")]
    if bad_missing:
        raise RuntimeError(f"Missing required base student keys in checkpoint: {bad_missing[:8]}")
    return missing, unexpected


def _make_single_seat_extras_compat(
    *,
    acting_seat: int,
    n_seats: int,
    comm_mode: int,
    seat_action_mask: np.ndarray,
    wait_legal: bool | None,
    comm_options: list[Any],
    waiting_rel_seats: tuple[bool, ...],
    wait_streak: int,
    max_wait_streak: int,
) -> Any:
    """Construct `SingleSeatExtras` passing only fields supported by the live `mp_student.py` version."""
    from spire_coop.models.mp_student import SingleSeatExtras

    valid_fields = {f.name for f in dataclasses.fields(SingleSeatExtras)}
    candidates: dict[str, Any] = {
        "acting_seat": int(acting_seat),
        "n_seats": int(n_seats),
        "comm_mode": int(comm_mode),
        "seat_action_mask": seat_action_mask,
        "wait_legal": wait_legal,
        "comm_options": comm_options,
        "waiting_rel_seats": waiting_rel_seats,
        "wait_streak": int(wait_streak),
        "max_wait_streak": int(max_wait_streak),
    }
    kwargs = {k: v for k, v in candidates.items() if k in valid_fields}
    return SingleSeatExtras(**kwargs)


def _private_snapshots_to_comm_options_compat(priv_map: Mapping[int, Any]) -> list[Any]:
    """Convert `obs.teammate_private_screens` to `list[CommPrivateOption]` across M1-era & new Mac."""
    try:
        from spire_coop.multiplayer.env.env_adapter import _private_snapshots_to_comm_options

        return _private_snapshots_to_comm_options(dict(priv_map), use_rel_seat=True)
    except Exception:
        from spire_coop.models.mp_student import CommPrivateOption

        opts: list[Any] = []
        for rel_seat, snap in sorted(priv_map.items()):
            sk = int(getattr(snap, "screen_kind", 0))
            for item in getattr(snap, "options", ()):
                opts.append(
                    CommPrivateOption(
                        seat=int(rel_seat),
                        screen_kind=sk,
                        option_kind=int(getattr(item, "option_kind", 0)),
                        entity_cat=str(getattr(item, "entity_cat", "")),
                        entity_vocab_id=int(getattr(item, "entity_vocab_id", 0)),
                        price=int(getattr(item, "price", 0)),
                        amount=int(getattr(item, "amount", 0)),
                        flags=int(getattr(item, "flags", 0)),
                    )
                )
        return opts


def _batch_to_device(batch: dict[str, Any], device: torch.device, non_blocking: bool = False) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v) for k, v in batch.items()}


def load_completed_jsonl(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Read existing JSONL safely for resume: skip corrupt trailing lines, last record per (n_seats, seed) wins."""
    done: dict[tuple[int, str], dict[str, Any]] = {}
    if not path.exists():
        return done
    bad = 0
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception as exc:
            bad += 1
            print(f"[WARN] Skipping corrupt JSONL line {path.name}:{lineno}: {exc}", flush=True)
            continue
        if "n_seats" in rec and "seed" in rec:
            done[(int(rec["n_seats"]), str(rec["seed"]))] = rec
    if bad:
        print(f"[WARN] Skipped {bad} corrupt line(s) in {path}", flush=True)
    return done


def summarize_records(records: list[dict[str, Any]], seat_cond_mode: str) -> dict[str, Any]:
    """Summary schema 100% compatible with `eval_mp_zeroshot.py` and `eval_mp_m2_gate.py`."""
    n_total = len(records)
    wins = sum(1 for r in records if r.get("outcome") == "win")
    losses = sum(1 for r in records if r.get("outcome") == "loss")
    errors = sum(1 for r in records if r.get("outcome") not in ("win", "loss"))
    n_valid = wins + losses

    err_breakdown: dict[str, int] = {}
    for r in records:
        if r.get("outcome") not in ("win", "loss"):
            key = str(r.get("error") or r.get("terminal_reason") or "UNKNOWN_ERROR")
            err_breakdown[key] = err_breakdown.get(key, 0) + 1

    tot_host_dec = sum(int(r.get("host_decisions", 0)) for r in records)
    tot_env_dec = sum(int(r.get("env_decisions", 0)) for r in records)
    tot_wait_dec = sum(int(r.get("wait_actions", 0)) for r in records)
    tot_wait_legal = sum(int(r.get("wait_legal_decisions", 0)) for r in records)
    tot_combat_dec = sum(int(r.get("combat_decisions", 0)) for r in records)
    tot_tr_rounds = sum(int(r.get("treasure_rounds", 0)) for r in records)
    tot_tr_coll = sum(int(r.get("treasure_collisions", 0)) for r in records)
    tot_rest_dec = sum(int(r.get("rest_decisions", 0)) for r in records)
    tot_mend_act = sum(int(r.get("mend_actions", 0)) for r in records)
    mend_hp_ratios: list[float] = []
    for r in records:
        for v in r.get("mend_target_hp_ratios", []):
            mend_hp_ratios.append(float(v))
    tot_pot_self = sum(int(r.get("potion_self_uses", 0)) for r in records)
    tot_pot_ally = sum(int(r.get("potion_ally_uses", 0)) for r in records)
    tot_pot_enemy = sum(int(r.get("potion_enemy_uses", 0)) for r in records)
    tot_pre_vuln_before = sum(int(r.get("pre_vuln_tm_attacks_before", 0)) for r in records)
    tot_pre_vuln_after = sum(int(r.get("pre_vuln_tm_attacks_after", 0)) for r in records)
    tot_vuln_events = sum(int(r.get("vuln_events", 0)) for r in records)
    tot_vuln_followups = sum(int(r.get("vuln_events_with_followup", 0)) for r in records)
    tot_vo_opps = sum(int(r.get("vuln_order_opps", 0)) for r in records)
    tot_vo_yields = sum(int(r.get("vuln_order_yields", 0)) for r in records)
    tot_vo_waits = sum(int(r.get("vuln_order_waits", 0)) for r in records)
    tot_vo_preempt = sum(int(r.get("vuln_order_preempt_atks", 0)) for r in records)
    tot_fv_opps = sum(int(r.get("fresh_vuln_opps", 0)) for r in records)
    tot_fv_plays = sum(int(r.get("fresh_vuln_plays", 0)) for r in records)
    tot_fv_psum = sum(float(r.get("fresh_vuln_prob_sum", 0.0)) for r in records)
    tot_fw_opps = sum(int(r.get("fresh_weak_opps", 0)) for r in records)
    tot_fw_plays = sum(int(r.get("fresh_weak_plays", 0)) for r in records)
    tot_fw_psum = sum(float(r.get("fresh_weak_prob_sum", 0.0)) for r in records)
    tot_tb_checks = sum(int(r.get("team_buff_tgt_checks", 0)) for r in records)
    tot_tb_valid = sum(int(r.get("team_buff_tgt_valid", 0)) for r in records)
    ally_spreads: list[float] = []
    for r in records:
        for v in r.get("ally_target_prob_spreads", []):
            ally_spreads.append(float(v))
    tot_wait_foll = sum(int(r.get("wait_followed_steps", 0)) for r in records)
    tot_wait_prod = sum(int(r.get("wait_productive_steps", 0)) for r in records)
    tot_mp_rew = sum(int(r.get("mp_only_reward_offers", 0)) for r in records)
    tot_mp_pick = sum(int(r.get("mp_only_reward_picked", 0)) for r in records)
    tot_mp_hand = sum(int(r.get("mp_only_hand_turns", 0)) for r in records)
    tot_mp_play = sum(int(r.get("mp_only_cards_played", 0)) for r in records)
    tot_sh_evt = sum(int(r.get("shared_events_seen", 0)) for r in records)
    tot_sh_dec = sum(int(r.get("shared_event_decisions", 0)) for r in records)
    tot_vote_exp_dec = sum(int(r.get("vote_explore_decisions", 0)) for r in records)
    tot_sec = sum(float(r.get("elapsed_s", 0.0)) for r in records)
    floors = [int(r.get("final_floor", 0)) for r in records if r.get("outcome") in ("win", "loss")]

    mend_bins = {
        "<30%": sum(1 for x in mend_hp_ratios if x < 0.30),
        "30-50%": sum(1 for x in mend_hp_ratios if 0.30 <= x < 0.50),
        "50-75%": sum(1 for x in mend_hp_ratios if 0.50 <= x < 0.75),
        ">=75%": sum(1 for x in mend_hp_ratios if x >= 0.75),
    }
    pot_friendly = tot_pot_self + tot_pot_ally

    ci_valid = wilson_ci(wins, n_valid)
    ci_all = wilson_ci(wins, n_total)
    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "wins": wins,
        "losses": losses,
        "errors": errors,
        "error_rate": round(errors / n_total, 4) if n_total else 0.0,
        "error_breakdown": err_breakdown,
        "win_rate_valid": round(wins / n_valid, 4) if n_valid else None,
        "win_rate_valid_ci95": [round(ci_valid[0], 4), round(ci_valid[1], 4)] if n_valid else None,
        "win_rate_all": round(wins / n_total, 4) if n_total else None,
        "win_rate_all_ci95": [round(ci_all[0], 4), round(ci_all[1], 4)] if n_total else None,
        "mean_floor_valid": round(float(np.mean(floors)), 2) if floors else None,
        "total_host_decisions": tot_host_dec,
        "total_env_decisions": tot_env_dec,
        "total_wait_actions": tot_wait_dec,
        "total_wait_legal_decisions": tot_wait_legal,
        "total_combat_decisions": tot_combat_dec,
        "wait_rate_all": round(tot_wait_dec / max(1, tot_env_dec), 5) if tot_env_dec else 0.0,
        "wait_rate_legal": round(tot_wait_dec / max(1, tot_wait_legal), 5) if tot_wait_legal else 0.0,
        "wait_rate_combat": round(tot_wait_dec / max(1, tot_combat_dec), 5) if tot_combat_dec else 0.0,
        "mean_wait_per_episode": round(tot_wait_dec / n_total, 2) if n_total else 0.0,
        "treasure_rounds": tot_tr_rounds,
        "treasure_collisions": tot_tr_coll,
        "treasure_collision_rate": round(tot_tr_coll / tot_tr_rounds, 4) if tot_tr_rounds else None,
        "rest_decisions": tot_rest_dec,
        "mend_actions": tot_mend_act,
        "mend_rate_on_rest": round(tot_mend_act / tot_rest_dec, 4) if tot_rest_dec else None,
        "mend_target_hp_mean": round(float(np.mean(mend_hp_ratios)), 4) if mend_hp_ratios else None,
        "mend_target_hp_p50": round(float(np.median(mend_hp_ratios)), 4) if mend_hp_ratios else None,
        "mend_target_hp_bins": mend_bins,
        "potion_self_uses": tot_pot_self,
        "potion_ally_uses": tot_pot_ally,
        "potion_enemy_uses": tot_pot_enemy,
        "potion_self_frac_of_friendly": round(tot_pot_self / pot_friendly, 4) if pot_friendly else None,
        "potion_ally_frac_of_friendly": round(tot_pot_ally / pot_friendly, 4) if pot_friendly else None,
        "pre_vuln_attack_waste_rate": (
            round(tot_pre_vuln_before / (tot_pre_vuln_before + tot_pre_vuln_after), 4)
            if (tot_pre_vuln_before + tot_pre_vuln_after) > 0
            else None
        ),
        "vuln_same_turn_followup_rate": (
            round(tot_vuln_followups / tot_vuln_events, 4) if tot_vuln_events > 0 else None
        ),
        "vuln_order_yield_rate": round(tot_vo_yields / tot_vo_opps, 4) if tot_vo_opps > 0 else None,
        "vuln_order_wait_rate": round(tot_vo_waits / tot_vo_opps, 4) if tot_vo_opps > 0 else None,
        "vuln_order_preempt_atk_rate": round(tot_vo_preempt / tot_vo_opps, 4) if tot_vo_opps > 0 else None,
        "fresh_vuln_play_rate": round(tot_fv_plays / tot_fv_opps, 4) if tot_fv_opps > 0 else None,
        "fresh_vuln_prob_mean": round(tot_fv_psum / tot_fv_opps, 4) if tot_fv_opps > 0 else None,
        "fresh_weak_play_rate": round(tot_fw_plays / tot_fw_opps, 4) if tot_fw_opps > 0 else None,
        "fresh_weak_prob_mean": round(tot_fw_psum / tot_fw_opps, 4) if tot_fw_opps > 0 else None,
        "team_buff_target_valid_rate": round(tot_tb_valid / tot_tb_checks, 4) if tot_tb_checks > 0 else None,
        "ally_target_prob_spread_med": round(float(np.median(ally_spreads)), 4) if ally_spreads else None,
        "wait_productive_rate": round(tot_wait_prod / tot_wait_foll, 4) if tot_wait_foll > 0 else None,
        "mean_decisions_per_episode": round(tot_host_dec / n_total, 1) if n_total else 0.0,
        "total_mp_only_reward_offers": tot_mp_rew,
        "total_mp_only_reward_picked": tot_mp_pick,
        "total_mp_only_hand_turns": tot_mp_hand,
        "total_mp_only_cards_played": tot_mp_play,
        "total_shared_events_seen": tot_sh_evt,
        "total_shared_event_decisions": tot_sh_dec,
        "total_vote_explore_decisions": tot_vote_exp_dec,
        "mp_only_reward_offers_per_ep": round(tot_mp_rew / n_total, 3) if n_total else 0.0,
        "mp_only_hand_turns_per_ep": round(tot_mp_hand / n_total, 3) if n_total else 0.0,
        "mp_only_cards_played_per_ep": round(tot_mp_play / n_total, 3) if n_total else 0.0,
        "shared_events_per_ep": round(tot_sh_evt / n_total, 3) if n_total else 0.0,
        "total_elapsed_s": round(tot_sec, 2),
        "overall_dec_per_s": round(tot_host_dec / max(1e-6, tot_sec), 2),
        "seat_cond_mode": seat_cond_mode,
    }


def _format_ep_line(rec: Mapping[str, Any], *, worker_id: int | None = None) -> str:
    w_tag = f" w={worker_id}" if worker_id is not None else ""
    wait_tag = f" wait={rec.get('wait_actions', 0)}" if rec.get("enable_wait") else ""
    err_tag = f" err={rec['error']}" if rec.get("error") else ""
    return (
        f"[ep {rec['idx']:3d}]{w_tag} s={rec['n_seats']} comm={int(bool(rec.get('comm_enabled')))} "
        f"seed={rec['seed']} lineup={'+'.join(rec['lineup'])} -> {str(rec['outcome']).upper()} "
        f"fl={rec['final_floor']} deaths={rec['seat_death_floors']} "
        f"dec={rec['host_decisions']}{wait_tag} ({rec['dec_per_s']:.1f} dec/s, {rec['elapsed_s']:.1f}s){err_tag}"
    )


# ============================================================================
# Main-Process Batched Policy Loader & Inference Engine (Single CUDA Context)
# ============================================================================


class BatchedStudentPolicy:
    """Single-process batched policy wrapper for BOTH solo `SpireToE2EStudent` and `MultiSeatSpireStudent`."""

    def __init__(
        self,
        ckpt_path: Path,
        vocab_dir: Path,
        *,
        seat_cond_mode: str = "override_sp",
        weights_key: str = "auto",
        use_cycle_ban: bool = True,
        comm_enabled: bool = False,
        enable_wait: bool = False,
        wait_logit_bias: float | None = None,
        device: str = "cuda",
        bf16: bool | None = None,
        use_packed: bool = True,
    ) -> None:
        from spire.tokenize import CYCLE_BAN_SLOTS, Tokenizer, TokenizerConfig
        from spire.train import build
        from spire.vocab import Catalog, Vocab
        from spire_coop.models.solo_student import (
            STUDENT_FORMAT,
            SpireToE2EStudent,
            StudentConfig,
            make_student_tokenizer_config,
        )

        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing student checkpoint: {ckpt_path}")

        self.ckpt_path = ckpt_path
        self.ckpt_tag = ckpt_path.name
        self.vocab_dir = vocab_dir
        self.seat_cond_mode = seat_cond_mode
        self.use_cycle_ban = bool(use_cycle_ban)
        self.comm_enabled = bool(comm_enabled)
        self.enable_wait = bool(enable_wait)
        self.wait_logit_bias_override = None if wait_logit_bias is None else float(wait_logit_bias)
        self.effective_wait_logit_bias: float | None = None
        self.dev = torch.device(device)
        self.use_cuda = self.dev.type == "cuda"
        self.use_bf16 = bool(self.use_cuda if bf16 is None else bf16)
        self.use_packed = bool(use_packed)
        self._cycle_ban_slots = int(CYCLE_BAN_SLOTS)

        t0 = time.perf_counter()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fmt = str(ck.get("format", STUDENT_FORMAT))
        self.ckpt_format = fmt
        meta = ck.get("meta") if isinstance(ck.get("meta"), dict) else {}
        if "stage" in meta:
            self.ckpt_stage = str(meta["stage"])
        elif fmt == "mp_m2_resume/1":
            self.ckpt_stage = f"M2_RESUME_{ck.get('phase', 'ppo')}"
        elif fmt == "mp_m1_resume/1":
            self.ckpt_stage = "M1_RESUME"
        elif fmt in _MP_STUDENT_FORMATS:
            self.ckpt_stage = "M1_OR_M2_MP"
        else:
            self.ckpt_stage = "SOLO"

        self.is_multiseat = fmt in _MP_STUDENT_FORMATS
        if (not self.is_multiseat) and fmt != STUDENT_FORMAT:
            raise ValueError(
                f"Unsupported student checkpoint format {fmt!r} "
                f"(expected {STUDENT_FORMAT!r} or one of {sorted(_MP_STUDENT_FORMATS)})"
            )

        vocab = Vocab.load(vocab_dir / "vocab.json")
        if "vocab_hash" in ck and int(ck["vocab_hash"]) != int(vocab.hash):
            raise ValueError(f"Student vocab_hash {ck['vocab_hash']} != live vocab.hash {vocab.hash}")
        catalog = Catalog.load(vocab_dir / "catalog.json", vocab)

        tok_cfg_raw = ck.get("tokenizer_config")
        tok_cfg = build(TokenizerConfig, tok_cfg_raw) if tok_cfg_raw is not None else make_student_tokenizer_config()
        stu_cfg_raw = ck.get("student_config")
        stu_cfg = StudentConfig.from_dict(stu_cfg_raw) if stu_cfg_raw is not None else StudentConfig()

        self.tok = Tokenizer(vocab, tok_cfg)
        self.tok_cfg_dict = dataclasses.asdict(tok_cfg)
        base_net = SpireToE2EStudent(self.tok.layout, catalog, stu_cfg)

        chosen_key = _resolve_student_weights_key(ck, fmt, weights_key)
        self.weights_key = chosen_key
        sd_raw = ck[chosen_key]
        sd = {k.removeprefix("_orig_mod."): (v.float() if v.is_floating_point() else v) for k, v in sd_raw.items()}

        if self.is_multiseat:
            from spire_coop.models.mp_student import MultiSeatConfig, MultiSeatSpireStudent

            ms_raw = ck.get("multi_seat_config")
            if isinstance(ms_raw, dict):
                valid_fields = {f.name for f in dataclasses.fields(MultiSeatConfig)}
                filtered_ms = {k: v for k, v in ms_raw.items() if k in valid_fields}
                # M1 checkpoints save `use_wait_action=False`; mirror `train_mp_ppo.py` by enabling the WAIT
                # head whenever `--enable-wait` is explicitly requested on a MultiSeatSpireStudent.
                if self.enable_wait and "use_wait_action" in valid_fields:
                    filtered_ms["use_wait_action"] = True
                mp_cfg = MultiSeatConfig(**filtered_ms)
            else:
                mp_cfg = MultiSeatConfig(use_wait_action=self.enable_wait)
            self.net: Any = MultiSeatSpireStudent.from_solo_student(base_net, self.tok.layout, mp_cfg)
            _load_mp_state_dict_compat(self.net, sd)
            if self.wait_logit_bias_override is not None:
                if hasattr(self.net, "wait_logit_bias"):
                    with torch.no_grad():
                        self.net.wait_logit_bias.fill_(float(self.wait_logit_bias_override))
                else:
                    print(
                        f"[batched:mp_student] WARN: --wait-logit-bias={self.wait_logit_bias_override} "
                        f"ignored (model lacks wait_logit_bias)",
                        flush=True,
                    )
            self.net.base.bag_atomic = self.use_cuda
            self.policy_name = "mp_student"
            self._has_wait_head = bool(
                getattr(self.net.mp_cfg, "use_wait_action", False) and hasattr(self.net, "wait_logit_bias")
            )
            self.effective_wait_logit_bias = (
                float(self.net.wait_logit_bias.detach().item()) if hasattr(self.net, "wait_logit_bias") else None
            )
            if (
                self.enable_wait
                and self.wait_logit_bias_override is None
                and self.effective_wait_logit_bias is not None
                and abs(self.effective_wait_logit_bias) < 1e-9
            ):
                print(
                    f"[batched:mp_student] WARN: --enable-wait is ON with wait_logit_bias=0.0 from ckpt "
                    f"(pass --wait-logit-bias, e.g. -4.4058 for M1 4M, to match calibrated WAIT prior)",
                    flush=True,
                )
        else:
            base_net.load_state_dict(sd, strict=True)
            base_net.bag_atomic = self.use_cuda
            self.net = base_net
            self.policy_name = "student"
            self._has_wait_head = False
            self.effective_wait_logit_bias = None
            if self.enable_wait:
                print(
                    f"[batched:{self.policy_name}] Note: solo checkpoint has no WAIT head; forcing enable_wait=False",
                    flush=True,
                )
                self.enable_wait = False
            if self.wait_logit_bias_override is not None:
                print(
                    f"[batched:{self.policy_name}] WARN: --wait-logit-bias={self.wait_logit_bias_override} "
                    f"ignored on solo checkpoint",
                    flush=True,
                )

        self.net.to(self.dev).eval()

        # Resolve packed forward helpers lazily (with clean fallback to dense)
        self._forward_solo_packed: Any = None
        self._precompute_packed_meta: Any = None
        self._forward_mp_packed: Any = None
        if self.use_packed:
            try:
                from spire_coop.models.packed import forward_student_packed, precompute_packed_meta

                self._forward_solo_packed = forward_student_packed
                self._precompute_packed_meta = precompute_packed_meta
            except Exception:
                self._forward_solo_packed = None
            if self.is_multiseat:
                try:
                    from spire_coop.models.mp_packed import forward_mp_student_packed

                    self._forward_mp_packed = forward_mp_student_packed
                except Exception:
                    self._forward_mp_packed = None

        n_params = sum(p.numel() for p in self.net.parameters())
        packed_active = bool(
            self.use_packed and (self._forward_mp_packed is not None if self.is_multiseat else self._forward_solo_packed is not None)
        )
        wb_str = (
            f" wait_bias={self.effective_wait_logit_bias:.4f}"
            if self.effective_wait_logit_bias is not None
            else ""
        )
        print(
            f"[batched:{self.policy_name}] Loaded {ckpt_path.name} (fmt={fmt}, stage={self.ckpt_stage}, key={chosen_key}, "
            f"params={n_params/1e6:.2f}M) in {time.perf_counter() - t0:.2f}s | dev={self.dev} "
            f"bf16={self.use_bf16} packed={packed_active} comm={self.comm_enabled} wait={self.enable_wait}{wb_str} "
            f"struct_obs={tok_cfg.structured_obs} pub_v2={tok_cfg.public_inputs_v2}",
            flush=True,
        )

    @torch.inference_mode()
    def infer_batch(
        self,
        samples: Sequence[Any],
        *,
        n_sh_list: Sequence[int],
        n_seats_list: Sequence[int],
        comm_modes: Sequence[int],
        comm_ons: Sequence[bool],
        comm_opts_list: Sequence[list[Any]],
        wait_legal_list: Sequence[bool],
        disable_wait_list: Sequence[bool],
        waiting_rel_list: Sequence[tuple[bool, ...]],
        wait_streak_list: Sequence[int],
        max_wait_streak_list: Sequence[int],
        need_probs_list: Sequence[bool],
        sample_temps: Sequence[float] | None = None,
        rngs: Sequence[np.random.Generator | None] | None = None,
        treasure_voted_masks: Sequence[np.ndarray | None] | None = None,
        treasure_voted_logit_penalty: float = 0.0,
        return_logits: bool = False,
    ) -> tuple[list[int], list[np.ndarray | None], list[np.ndarray] | None]:
        """Run ONE batched forward pass (greedy when temp<=0, or softmax(z/T) sampling when temp>0)."""
        B = len(samples)
        if B == 0:
            return [], [], ([] if return_logits else None)

        batch_cpu = self.tok.collate(samples, pin_memory=self.use_cuda)
        T = int(batch_cpu["tok_mask"].shape[1])
        max_sh = int(batch_cpu["act_mask"].shape[1])

        if self.is_multiseat:
            from spire_coop.models.mp_student import collate_mp_extras

            # Determine whether any row in this batch actually needs the WAIT slot
            row_use_wait = [
                bool(
                    (not disable_wait_list[i])
                    and self.enable_wait
                    and self._has_wait_head
                    and int(n_seats_list[i]) > 1
                )
                for i in range(B)
            ]
            batch_has_wait = any(row_use_wait)

            extras_list = [
                _make_single_seat_extras_compat(
                    acting_seat=0,  # ego_frame always rotates viewer -> seat 0
                    n_seats=int(n_seats_list[i]),
                    comm_mode=int(comm_modes[i]),
                    seat_action_mask=np.ones(int(n_sh_list[i]), dtype=np.bool_),
                    wait_legal=(bool(wait_legal_list[i]) if row_use_wait[i] else (False if batch_has_wait else None)),
                    comm_options=(comm_opts_list[i] if bool(comm_ons[i]) else []),
                    waiting_rel_seats=waiting_rel_list[i],
                    wait_streak=int(wait_streak_list[i]),
                    max_wait_streak=int(max_wait_streak_list[i]),
                )
                for i in range(B)
            ]
            batch = _batch_to_device(batch_cpu, self.dev, non_blocking=self.use_cuda)
            mp_ex = collate_mp_extras(
                extras_list,
                self.tok.layout,
                max_sh,
                device=self.dev,
                force_wait_slot=batch_has_wait,
            )
            if self._forward_mp_packed is not None:
                z_all_t, _, _ = self._forward_mp_packed(self.net, batch, mp_ex, bf16=self.use_bf16)
            else:
                z_all_t = self.net.policy(batch, mp_ex, bf16=self.use_bf16)
            z_all = z_all_t.float().cpu().numpy()
        else:
            row_use_wait = [False] * B
            batch_has_wait = False
            batch = _batch_to_device(batch_cpu, self.dev, non_blocking=self.use_cuda)
            if self._forward_solo_packed is not None:
                meta = None
                if self._precompute_packed_meta is not None:
                    meta = self._precompute_packed_meta(
                        samples,
                        T,
                        max_sh,
                        g_in_combat_slot=self.net._g_in_combat,
                        promote_powers=bool(self.net.cfg.promote_powers),
                        pin_memory=self.use_cuda,
                    ).to(self.dev, non_blocking=self.use_cuda)
                z_all_t, _, _ = self._forward_solo_packed(
                    self.net,
                    batch,
                    meta=meta,
                    bf16=self.use_bf16,
                    apply_cycle_ban=False,
                )
            else:
                z_all_t = self.net.policy(batch, bf16=self.use_bf16)
            z_all = z_all_t.float().cpu().numpy()

        acts_out: list[int] = []
        probs_out: list[np.ndarray | None] = []
        logits_out: list[np.ndarray] | None = [] if return_logits else None

        for i in range(B):
            n_sh = int(n_sh_list[i])
            use_w_i = row_use_wait[i]
            if batch_has_wait and use_w_i:
                logits = np.concatenate([z_all[i, :n_sh], z_all[i, max_sh : max_sh + 1]]).astype(np.float32, copy=True)
                if not bool(wait_legal_list[i]):
                    logits[n_sh] = -np.inf
            else:
                logits = np.array(z_all[i, :n_sh], dtype=np.float32, copy=True)

            # Apply external CycleBan mask to SpireHost actions [:n_sh] (NEVER mask WAIT!)
            if self.use_cycle_ban and n_sh > 0:
                bans = samples[i].history[-self._cycle_ban_slots :]
                masked_sh = logits[:n_sh].copy()
                for b_val in bans.tolist():
                    if b_val > 0 and (b_val - 1) < n_sh:
                        masked_sh[b_val - 1] = -np.inf
                if bool(np.isfinite(masked_sh).any()):
                    logits[:n_sh] = masked_sh

            if treasure_voted_logit_penalty > 0.0 and treasure_voted_masks is not None and treasure_voted_masks[i] is not None:
                logits = apply_treasure_vote_logit_penalty(logits, treasure_voted_masks[i], treasure_voted_logit_penalty)

            temp_i = float(sample_temps[i]) if sample_temps is not None else 0.0
            if temp_i > 0.0:
                rng_i = rngs[i] if (rngs is not None and rngs[i] is not None) else np.random.default_rng()
                act = _sample_from_masked_logits(logits, temp_i, rng_i)
            else:
                act = int(np.argmax(logits)) if bool(np.isfinite(logits).any()) else 0
            is_wait = use_w_i and bool(wait_legal_list[i]) and (act == n_sh)
            if (not is_wait) and act >= n_sh:
                sh_z = logits[:n_sh]
                if temp_i > 0.0:
                    rng_i = rngs[i] if (rngs is not None and rngs[i] is not None) else np.random.default_rng()
                    act = _sample_from_masked_logits(sh_z, temp_i, rng_i) if (n_sh > 0 and bool(np.isfinite(sh_z).any())) else 0
                else:
                    act = int(np.argmax(sh_z)) if (n_sh > 0 and bool(np.isfinite(sh_z).any())) else 0

            # Return local action index: [0..n_sh-1] for host action, or `n_sh` for WAIT (worker maps to wait_action_index)
            acts_out.append(n_sh if is_wait else act)
            probs_out.append(_softmax_masked(logits) if need_probs_list[i] else None)
            if logits_out is not None:
                logits_out.append(logits)

        return acts_out, probs_out, logits_out


# ============================================================================
# Per-Episode Worker State & Telemetry Tracker (100% Parity with eval_mp_zeroshot)
# ============================================================================


class _SlotEpisodeState:
    """Tracks one active episode inside a worker slot with exact `eval_mp_zeroshot.py` telemetry."""

    def __init__(
        self,
        ep_spec: Mapping[str, Any],
        *,
        ascension: int,
        comm_enabled: bool,
        enable_wait: bool,
        partner_mode: str,
        policy_meta: Mapping[str, Any],
        use_cycle_ban: bool,
        vocab: Any,
        mp_only_card_ids: frozenset[int],
        mend_key_id: int,
        coop_cat: Any | None,
        detailed_telemetry: bool = False,
        card_rarity_map: Mapping[int, str] | None = None,
    ) -> None:
        from spire.cycle import CycleBan

        self.ep_spec = dict(ep_spec)
        self.n_seats = int(ep_spec["n_seats"])
        self.seed_str = str(ep_spec["seed"])
        self.wire_int = int(ep_spec["wire_int"])
        self.lineup = tuple(str(c).upper() for c in ep_spec["lineup"])
        self.ascension = int(ascension)
        self.eff_comm = bool(comm_enabled) if self.n_seats > 1 else False
        self.eff_wait = bool(enable_wait) if self.n_seats > 1 else False
        self.partner_mode = str(partner_mode)
        self.policy_meta = policy_meta
        self.mp_ids = mp_only_card_ids
        self.mend_key_id = int(mend_key_id)
        self.coop_cat = coop_cat
        self.vocab = vocab
        self.detailed_telemetry = bool(detailed_telemetry)
        self.card_rarity_map: Mapping[int, str] = card_rarity_map or {}

        self.cycle_bans: list[Any] = (
            [
                CycleBan(
                    vocab,
                    commit_select=False,
                    mode="mask",
                    mask_dominated_potion_discard=True,
                )
                for _ in range(self.n_seats)
            ]
            if use_cycle_ban
            else [None] * self.n_seats
        )

        self.t0 = time.perf_counter()
        self.seat_decs = [0] * self.n_seats
        self.wait_actions = 0
        self.wait_legal_decisions = 0
        self.combat_decisions = 0
        self.rest_decisions = 0
        self.mend_actions = 0
        self.mend_target_hp_ratios: list[float] = []
        self.potion_self_uses = 0
        self.potion_ally_uses = 0
        self.potion_enemy_uses = 0
        self.treasure_picks_by_round: dict[tuple[int, int], dict[int, int]] = {}
        self.mp_rew_seen: set[tuple[int, int, int, int]] = set()
        self.mp_hand_seen: set[tuple[int, int, int, int, int]] = set()
        self.mp_rew_picked = 0
        self.mp_cards_played = 0
        self.shared_events_seen_set: set[tuple[int, int, int]] = set()
        self.shared_event_decisions = 0
        self.vote_explore_decisions = 0

        # 6 collaboration telemetry accumulators (ANALYSIS §4.3)
        self.turn_pre_atk_seats: dict[tuple[int, int, int, int], dict[int, int]] = {}
        self.turn_vuln_applier: dict[tuple[int, int, int, int], int] = {}
        self.turn_post_atk_non_applier: dict[tuple[int, int, int, int], int] = {}
        self.vuln_order_opps = 0
        self.vuln_order_yields = 0
        self.vuln_order_waits = 0
        self.vuln_order_preempt_atks = 0
        self.fresh_vuln_opps = 0
        self.fresh_vuln_plays = 0
        self.fresh_vuln_prob_sum = 0.0
        self.fresh_weak_opps = 0
        self.fresh_weak_plays = 0
        self.fresh_weak_prob_sum = 0.0
        self.team_buff_tgt_checks = 0
        self.team_buff_tgt_valid = 0
        self.ally_target_prob_spreads: list[float] = []
        self.wait_followed_steps = 0
        self.wait_productive_steps = 0
        self.pending_wait: tuple[int, int, int, int, int] | None = None

        # Per-step cached frame/obs state between prepare and apply
        self.obs: Any = None
        self.adapted_frame: Any = None
        self.check_wait_kill_after: bool = False
        self.prev_alive_for_wait: int = 0

        # Opt-in per-episode detailed telemetry (ONLY allocated & populated when --detailed-telemetry is enabled;
        # strictly passive read-only inspection -> bit-identical greedy actions!)
        self.det_card_rewards: list[dict[str, Any]] = []
        self.det_mp_cards_played: dict[str, int] = {}
        self.det_final_decks: dict[int, dict[str, Any]] = {}
        self.det_deck_removals: list[int] = [0] * self.n_seats
        self.det_final_relics: dict[int, list[str]] = {}
        self.det_route_nodes: list[dict[str, Any]] = []
        self._det_last_route_key: tuple[int, int, str] | None = None
        self.det_rest_choices: list[dict[str, Any]] = []
        self.det_potion_uses: list[dict[str, Any]] = []
        self.det_potion_discards: int = 0
        self.det_owned_potions_last: int = 0
        self.det_last_combat_ctx: dict[str, Any] = {}
        self.det_prev_alive: list[bool] = [True] * self.n_seats
        self.det_seat_deaths: list[dict[str, Any]] = []
        self.det_boss_encounters: list[dict[str, Any]] = []
        self._det_seen_boss_keys: set[tuple[int, int, str]] = set()
        self.det_combats_won: int = 0
        self.det_elites_won: int = 0
        self.det_bosses_won: int = 0

    def _det_snapshot_frame(self, rf: Any, acting_seat: int | None = None) -> None:
        """Passively extract route/deck/relic/potion/combat/boss/death state when `detailed_telemetry=True`."""
        from spire.schema import (
            CardCol,
            CreatureCol,
            CreatureKind,
            G,
            ItemZone,
            Kind,
            PotionCol,
            RelicCol,
            SeatCol,
            Table,
            Zone,
        )

        gvals = rf.gvals
        kind = int(gvals[G.KIND])
        fl = int(gvals[G.TOTAL_FLOOR])
        act_num = int(gvals[G.ACT_INDEX])
        room_id = int(gvals[G.ROOM_TYPE])
        room_name = _vocab_name(self.vocab, "enum:RoomType", room_id)

        cw = int(gvals[G.COMBATS_WON])
        ew = int(gvals[G.ELITES_WON])
        bw = int(gvals[G.BOSSES_WON])
        if bw > self.det_bosses_won and self.det_boss_encounters:
            for be in reversed(self.det_boss_encounters):
                if not be["passed"]:
                    be["passed"] = True
                    break
        self.det_combats_won = max(self.det_combats_won, cw)
        self.det_elites_won = max(self.det_elites_won, ew)
        self.det_bosses_won = max(self.det_bosses_won, bw)

        # Route node transitions (skip Unassigned/Map/<PAD>/<UNK> placeholders)
        if fl > 0 and room_name not in ("<PAD>", "<UNK>", "Unassigned", "Map", "UNKNOWN"):
            rkey = (act_num, fl, room_name)
            if rkey != self._det_last_route_key:
                self._det_last_route_key = rkey
                self.det_route_nodes.append({"act": act_num, "fl": fl, "room": room_name})

        # Combat enemies & Boss encounter tracking
        if kind == int(Kind.COMBAT):
            ct = rf.table(Table.CREATURES)
            enemies: list[str] = []
            if len(ct) > 0:
                for crow in ct:
                    if int(crow[CreatureCol.KIND]) == int(CreatureKind.ENEMY):
                        mname = _vocab_name(self.vocab, "monster", int(crow[CreatureCol.MODEL_ID]))
                        enemies.append(mname)
            enc_name = ""
            if room_name == "Boss":
                b_id = int(gvals[G.BOSS_ENCOUNTER])
                b2_id = int(gvals[G.SECOND_BOSS_ENCOUNTER])
                # On A10 double boss, pick second boss if already won Act 3's first boss
                enc_name = _vocab_name(self.vocab, "encounter", b_id)
                if b2_id > 1 and act_num >= 2 and any(
                    be["act"] == act_num and be["passed"] and be["boss"] == enc_name for be in self.det_boss_encounters
                ):
                    enc_name = _vocab_name(self.vocab, "encounter", b2_id)
                bkey = (act_num, fl, enc_name)
                if bkey not in self._det_seen_boss_keys:
                    self._det_seen_boss_keys.add(bkey)
                    self.det_boss_encounters.append(
                        {"act": act_num, "fl": fl, "boss": enc_name, "enemies": list(enemies), "passed": False}
                    )
            self.det_last_combat_ctx = {
                "act": act_num,
                "fl": fl,
                "room": room_name,
                "encounter": enc_name,
                "enemies": enemies,
            }

        # Seat alive -> dead transition tracking (exact killer enemies/boss)
        seats_tbl = rf.table(Table.SEATS)
        if len(seats_tbl) > 0:
            for sk in range(min(self.n_seats, len(seats_tbl))):
                alive_now = int(seats_tbl[sk, SeatCol.ALIVE]) != 0
                if self.det_prev_alive[sk] and not alive_now:
                    ctx = self.det_last_combat_ctx
                    self.det_seat_deaths.append(
                        {
                            "s": sk,
                            "ch": self.lineup[sk] if sk < len(self.lineup) else "UNKNOWN",
                            "fl": fl,
                            "act": act_num,
                            "room": ctx.get("room", room_name),
                            "encounter": ctx.get("encounter", ""),
                            "enemies": list(ctx.get("enemies", ())),
                        }
                    )
                self.det_prev_alive[sk] = alive_now

        # Deck snapshots (Zone.DECK rows per seat)
        cards_tbl = rf.table(Table.CARDS)
        if len(cards_tbl) > 0:
            deck_by_seat: dict[int, list[tuple[int, int, int]]] = {}
            for crow in cards_tbl:
                if int(crow[CardCol.ZONE]) == int(Zone.DECK):
                    cs = int(crow[CardCol.SEAT])
                    if 0 <= cs < self.n_seats:
                        cnt = max(1, int(crow[CardCol.COUNT]))
                        deck_by_seat.setdefault(cs, []).append(
                            (int(crow[CardCol.CARD_ID]), int(crow[CardCol.UPGRADE_LEVEL]), cnt)
                        )
            for cs, entries in deck_by_seat.items():
                n_cards = 0
                n_up = 0
                n_curse = 0
                by_rar: dict[str, int] = {}
                names: list[str] = []
                for cid, upg, cnt in entries:
                    cname = _vocab_name(self.vocab, "card", cid)
                    rar = self.card_rarity_map.get(cid, "Unknown")
                    n_cards += cnt
                    if upg > 0:
                        n_up += cnt
                    if rar == "Curse":
                        n_curse += cnt
                    by_rar[rar] = by_rar.get(rar, 0) + cnt
                    for _ in range(cnt):
                        names.append(f"{cname}+" if upg > 0 else cname)
                self.det_final_decks[cs] = {
                    "s": cs,
                    "ch": self.lineup[cs] if cs < len(self.lineup) else "UNKNOWN",
                    "n_cards": n_cards,
                    "n_upgraded": n_up,
                    "n_curses": n_curse,
                    "by_rarity": by_rar,
                    "cards": names,
                }

        # Owned relics per seat
        relics_tbl = rf.table(Table.RELICS)
        if len(relics_tbl) > 0:
            rel_by_seat: dict[int, list[str]] = {}
            for rrow in relics_tbl:
                if int(rrow[RelicCol.ZONE]) == int(ItemZone.OWNED):
                    rs = int(rrow[RelicCol.SEAT])
                    if 0 <= rs < self.n_seats:
                        rname = _vocab_name(self.vocab, "relic", int(rrow[RelicCol.RELIC_ID]))
                        rel_by_seat.setdefault(rs, []).append(rname)
            for rs, rlist in rel_by_seat.items():
                self.det_final_relics[rs] = rlist

        # Owned potions count (for unused-on-death waste tracking)
        pots_tbl = rf.table(Table.POTIONS)
        if len(pots_tbl) > 0:
            self.det_owned_potions_last = int(
                sum(1 for prow in pots_tbl if int(prow[PotionCol.ZONE]) == int(ItemZone.OWNED))
            )
        else:
            self.det_owned_potions_last = 0

    @staticmethod
    def _alive_enemy_count(frame: Any) -> int:
        from spire.schema import CreatureCol, CreatureKind, Table

        ct = frame.table(Table.CREATURES)
        if len(ct) == 0:
            return 0
        return int(
            np.sum(
                (ct[:, int(CreatureCol.KIND)] == int(CreatureKind.ENEMY))
                & (ct[:, int(CreatureCol.ALIVE)] != 0)
            )
        )

    def _enemy_vuln_weak_maps(self, frame: Any) -> tuple[dict[int, int], dict[int, int]]:
        from spire.schema import PowerCol, Table

        v_map: dict[int, int] = {}
        w_map: dict[int, int] = {}
        if self.coop_cat is None:
            return v_map, w_map
        pt = frame.table(Table.POWERS)
        if len(pt) == 0:
            return v_map, w_map
        vpid = self.coop_cat.vuln_power_id
        wpid = self.coop_cat.weak_power_id
        for prow in pt:
            pid = int(prow[int(PowerCol.POWER_ID)])
            amt = int(prow[int(PowerCol.AMOUNT)])
            if amt <= 0:
                continue
            orow = int(prow[int(PowerCol.OWNER_ROW)])
            if pid == vpid:
                v_map[orow] = amt
            elif pid == wpid:
                w_map[orow] = amt
        return v_map, w_map

    @staticmethod
    def _seat_incoming_dmg(frame: Any, n_s: int) -> list[int]:
        from spire.schema import CreatureCol, CreatureKind, IntentCol, Table

        dmg = [0] * n_s
        ct = frame.table(Table.CREATURES)
        it = frame.table(Table.INTENTS)
        if len(ct) == 0 or len(it) == 0:
            return dmg
        alive_enemies = {
            r
            for r in range(len(ct))
            if int(ct[r, int(CreatureCol.KIND)]) == int(CreatureKind.ENEMY)
            and int(ct[r, int(CreatureCol.ALIVE)]) != 0
        }
        dmg_cols = (int(IntentCol.DMG_SEAT0), int(IntentCol.DMG_SEAT1), int(IntentCol.DMG_SEAT2), int(IntentCol.DMG_SEAT3))
        for irow in it:
            if int(irow[int(IntentCol.OWNER_ROW)]) not in alive_enemies:
                continue
            hits = max(1, int(irow[int(IntentCol.HITS)]))
            for sk in range(min(n_s, 4)):
                d_sk = int(irow[dmg_cols[sk]])
                if d_sk > 0:
                    dmg[sk] += d_sk * hits
        return dmg

    def record_pre_action_obs(self, obs: Any) -> tuple[int, int, int, int]:
        """Update pre-action screen counters (mirrors `eval_mp_zeroshot.run_episode`)."""
        from spire.schema import CardCol, EventFlag, G, Kind, Table, Zone

        rf = obs.raw_frame
        gvals = rf.gvals
        kind = int(gvals[G.KIND])
        fl = int(gvals[G.TOTAL_FLOOR])
        act_num = int(gvals[G.ACT_INDEX])
        cround = int(gvals[G.COMBAT_ROUND])
        s = int(obs.seat)

        if kind == int(Kind.COMBAT):
            self.combat_decisions += 1
        elif kind == int(Kind.REST):
            self.rest_decisions += 1
        if obs.has_wait:
            self.wait_legal_decisions += 1

        if self.pending_wait is not None and (
            kind != int(Kind.COMBAT)
            or self.pending_wait[0] != act_num
            or self.pending_wait[1] != fl
            or self.pending_wait[2] != cround
        ):
            self.pending_wait = None

        if kind == int(Kind.EVENT) and (int(gvals[G.EVENT_FLAGS]) & int(EventFlag.SHARED)) != 0:
            self.shared_event_decisions += 1
            self.shared_events_seen_set.add((act_num, fl, int(gvals[G.EVENT_ID])))
        if _is_vote_explore_frame_compat(rf):
            self.vote_explore_decisions += 1

        if self.mp_ids:
            cards_tbl = rf.table(Table.CARDS)
            if len(cards_tbl) > 0:
                if kind == int(Kind.CARD_REWARD):
                    for row in cards_tbl:
                        if int(row[CardCol.ZONE]) == int(Zone.OFFER) and int(row[CardCol.SEAT]) == s:
                            cid = int(row[CardCol.CARD_ID])
                            if cid in self.mp_ids:
                                self.mp_rew_seen.add((fl, s, int(row[CardCol.POS]), cid))
                elif kind == int(Kind.COMBAT):
                    for row in cards_tbl:
                        if int(row[CardCol.ZONE]) == int(Zone.HAND) and int(row[CardCol.SEAT]) == s:
                            cid = int(row[CardCol.CARD_ID])
                            if cid in self.mp_ids:
                                self.mp_hand_seen.add((fl, cround, s, int(row[CardCol.POS]), cid))

        if self.detailed_telemetry:
            self._det_snapshot_frame(rf, acting_seat=s)

        return kind, fl, act_num, cround

    def record_chosen_action(
        self,
        obs: Any,
        local_act: int,
        act_probs: np.ndarray | None,
    ) -> int:
        """Record CycleBan & all action/collaboration telemetry; returns env action index to pass to `env.step`."""
        from spire.schema import (
            ActionCol,
            CardCol,
            CreatureCol,
            CreatureKind,
            G,
            HandFlag,
            Kind,
            OptionCol,
            OptionKind,
            PotionCol,
            SeatCol,
            Table,
            Verb,
            Zone,
        )

        rf = obs.raw_frame
        gvals = rf.gvals
        kind = int(gvals[G.KIND])
        fl = int(gvals[G.TOTAL_FLOOR])
        act_num = int(gvals[G.ACT_INDEX])
        cround = int(gvals[G.COMBAT_ROUND])
        s = int(obs.seat)
        n_sh = len(obs.legal_host_actions)
        is_wait_chosen = bool(obs.has_wait and obs.wait_action_index is not None and local_act == n_sh)
        env_act = int(obs.wait_action_index) if is_wait_chosen else int(local_act)

        cb = self.cycle_bans[s]
        if cb is not None and cb.observed is not None:
            if is_wait_chosen or local_act in cb.active_bans:
                cb.observed = None
            else:
                cb.record(self.adapted_frame, int(local_act))

        cards_tbl = rf.table(Table.CARDS) if (self.mp_ids or self.coop_cat is not None or self.detailed_telemetry) else None
        self.check_wait_kill_after = False
        self.prev_alive_for_wait = 0

        if self.coop_cat is not None and kind == int(Kind.COMBAT):
            acts_tbl_c = rf.table(Table.ACTIONS)
            creatures_c = rf.table(Table.CREATURES)
            seats_c = rf.table(Table.SEATS)
            potions_c = rf.table(Table.POTIONS)
            v_map, w_map = self._enemy_vuln_weak_maps(rf)
            alive_enemy_rows = [
                r
                for r in range(len(creatures_c))
                if int(creatures_c[r, int(CreatureCol.KIND)]) == int(CreatureKind.ENEMY)
                and int(creatures_c[r, int(CreatureCol.ALIVE)]) != 0
            ]
            unvuln_enemy_rows = [r for r in alive_enemy_rows if v_map.get(r, 0) == 0]
            unweak_enemy_rows = [r for r in alive_enemy_rows if w_map.get(r, 0) == 0]

            fresh_vuln_acts: list[int] = []
            fresh_weak_acts: list[int] = []
            unvuln_atk_acts: set[int] = set()
            ally_tgt_groups: dict[tuple[int, int, int], list[float]] = {}
            for loc_a, h_idx in enumerate(obs.legal_host_actions):
                if not (0 <= h_idx < len(acts_tbl_c)):
                    continue
                ar = acts_tbl_c[h_idx]
                vb = int(ar[int(ActionCol.VERB)])
                st = int(ar[int(ActionCol.SRC_TABLE)])
                sr = int(ar[int(ActionCol.SRC_ROW)])
                tr = int(ar[int(ActionCol.TGT_ROW)])
                if vb == int(Verb.PLAY_CARD) and st == int(Table.CARDS) and cards_tbl is not None and 0 <= sr < len(cards_tbl):
                    cid = int(cards_tbl[sr, int(CardCol.CARD_ID)])
                    if cid in self.coop_cat.vuln_apply_cards:
                        if (tr >= 0 and tr in unvuln_enemy_rows) or (tr < 0 and len(unvuln_enemy_rows) > 0):
                            fresh_vuln_acts.append(loc_a)
                    if cid in self.coop_cat.weak_apply_cards:
                        if (tr >= 0 and tr in unweak_enemy_rows) or (tr < 0 and len(unweak_enemy_rows) > 0):
                            fresh_weak_acts.append(loc_a)
                    if cid in self.coop_cat.attack_cards:
                        if (tr >= 0 and tr in unvuln_enemy_rows) or (tr < 0 and len(unvuln_enemy_rows) > 0):
                            unvuln_atk_acts.add(loc_a)
                    if (
                        self.n_seats >= 3
                        and act_probs is not None
                        and loc_a < len(act_probs)
                        and cid in self.coop_cat.any_ally_cards
                        and 0 <= tr < len(creatures_c)
                        and int(creatures_c[tr, int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER)
                        and int(creatures_c[tr, int(CreatureCol.ALIVE)]) != 0
                        and int(creatures_c[tr, int(CreatureCol.SEAT)]) != s
                    ):
                        ally_tgt_groups.setdefault((vb, st, sr), []).append(float(act_probs[loc_a]))
                elif (
                    vb == int(Verb.USE_POTION)
                    and self.n_seats >= 3
                    and act_probs is not None
                    and loc_a < len(act_probs)
                    and 0 <= tr < len(creatures_c)
                    and int(creatures_c[tr, int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER)
                    and int(creatures_c[tr, int(CreatureCol.ALIVE)]) != 0
                    and int(creatures_c[tr, int(CreatureCol.SEAT)]) != s
                ):
                    ally_tgt_groups.setdefault((vb, st, sr), []).append(float(act_probs[loc_a]))

            if fresh_vuln_acts:
                self.fresh_vuln_opps += 1
                if (not is_wait_chosen) and local_act in fresh_vuln_acts:
                    self.fresh_vuln_plays += 1
                if act_probs is not None:
                    self.fresh_vuln_prob_sum += float(
                        sum(float(act_probs[a]) for a in fresh_vuln_acts if a < len(act_probs))
                    )
            if fresh_weak_acts:
                self.fresh_weak_opps += 1
                if (not is_wait_chosen) and local_act in fresh_weak_acts:
                    self.fresh_weak_plays += 1
                if act_probs is not None:
                    self.fresh_weak_prob_sum += float(
                        sum(float(act_probs[a]) for a in fresh_weak_acts if a < len(act_probs))
                    )

            for ps_list in ally_tgt_groups.values():
                if len(ps_list) >= 2:
                    self.ally_target_prob_spreads.append(round(float(max(ps_list) - min(ps_list)), 5))

            if self.n_seats > 1 and unvuln_atk_acts and cards_tbl is not None and len(cards_tbl) > 0:
                w_rel_now = getattr(obs, "waiting_rel_seats", ())
                ally_has_playable_vuln = False
                for crow in cards_tbl:
                    if int(crow[int(CardCol.ZONE)]) != int(Zone.HAND):
                        continue
                    cs = int(crow[int(CardCol.SEAT)])
                    if cs == s or not (0 <= cs < len(seats_c)):
                        continue
                    if int(seats_c[cs, int(SeatCol.ALIVE)]) == 0:
                        continue
                    if int(seats_c[cs, int(SeatCol.READY_TO_END_TURN)]) != 0:
                        continue
                    rel_cs = (cs - s) % self.n_seats
                    if rel_cs < len(w_rel_now) and bool(w_rel_now[rel_cs]):
                        continue
                    cid_a = int(crow[int(CardCol.CARD_ID)])
                    if cid_a not in self.coop_cat.vuln_apply_cards:
                        continue
                    can_play_flag = (int(crow[int(CardCol.HAND_FLAGS)]) & int(HandFlag.CAN_PLAY)) != 0
                    ecost = int(crow[int(CardCol.ENERGY_COST)])
                    s_energy = int(seats_c[cs, int(SeatCol.ENERGY)])
                    if can_play_flag or (0 <= ecost <= s_energy):
                        ally_has_playable_vuln = True
                        break
                if ally_has_playable_vuln:
                    self.vuln_order_opps += 1
                    if is_wait_chosen:
                        self.vuln_order_waits += 1
                        self.vuln_order_yields += 1
                    elif local_act in unvuln_atk_acts:
                        self.vuln_order_preempt_atks += 1
                    else:
                        self.vuln_order_yields += 1

            if is_wait_chosen:
                self.pending_wait = (act_num, fl, cround, s, len(alive_enemy_rows))
            elif self.pending_wait is not None and self.pending_wait[3] != s and 0 <= local_act < n_sh:
                h_idx_w = int(obs.legal_host_actions[local_act])
                if 0 <= h_idx_w < len(acts_tbl_c):
                    ar_w = acts_tbl_c[h_idx_w]
                    vb_w = int(ar_w[int(ActionCol.VERB)])
                    st_w = int(ar_w[int(ActionCol.SRC_TABLE)])
                    sr_w = int(ar_w[int(ActionCol.SRC_ROW)])
                    tr_w = int(ar_w[int(ActionCol.TGT_ROW)])
                    self.wait_followed_steps += 1
                    prod_now = False
                    if vb_w == int(Verb.PLAY_CARD) and st_w == int(Table.CARDS) and cards_tbl is not None and 0 <= sr_w < len(cards_tbl):
                        cid_w = int(cards_tbl[sr_w, int(CardCol.CARD_ID)])
                        if (
                            cid_w in self.coop_cat.vuln_apply_cards
                            or cid_w in self.coop_cat.weak_apply_cards
                            or cid_w in self.coop_cat.other_debuff_cards
                            or cid_w in self.coop_cat.team_buff_cards
                        ):
                            prod_now = True
                    elif vb_w == int(Verb.USE_POTION) and st_w == int(Table.POTIONS) and 0 <= sr_w < len(potions_c):
                        pid_w = int(potions_c[sr_w, int(PotionCol.POTION_ID)])
                        if pid_w in self.coop_cat.potion_enemy_debuff:
                            prod_now = True
                        elif (
                            0 <= tr_w < len(creatures_c)
                            and int(creatures_c[tr_w, int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER)
                            and int(creatures_c[tr_w, int(CreatureCol.SEAT)]) != s
                        ):
                            prod_now = True
                    if prod_now:
                        self.wait_productive_steps += 1
                    else:
                        self.check_wait_kill_after = True
                        self.prev_alive_for_wait = self.pending_wait[4]
                    self.pending_wait = None

            if (not is_wait_chosen) and 0 <= local_act < n_sh:
                h_idx_c = int(obs.legal_host_actions[local_act])
                if 0 <= h_idx_c < len(acts_tbl_c):
                    ar_c = acts_tbl_c[h_idx_c]
                    vb_c = int(ar_c[int(ActionCol.VERB)])
                    st_c = int(ar_c[int(ActionCol.SRC_TABLE)])
                    sr_c = int(ar_c[int(ActionCol.SRC_ROW)])
                    tr_c = int(ar_c[int(ActionCol.TGT_ROW)])

                    if vb_c == int(Verb.PLAY_CARD) and st_c == int(Table.CARDS) and cards_tbl is not None and 0 <= sr_c < len(cards_tbl):
                        cid_c = int(cards_tbl[sr_c, int(CardCol.CARD_ID)])
                        if cid_c in self.coop_cat.attack_cards:
                            tgt_es = [tr_c] if (tr_c >= 0 and tr_c in alive_enemy_rows) else alive_enemy_rows
                            for er in tgt_es:
                                ek = (act_num, fl, cround, er)
                                if ek in self.turn_vuln_applier:
                                    if self.turn_vuln_applier[ek] != s:
                                        self.turn_post_atk_non_applier[ek] = self.turn_post_atk_non_applier.get(ek, 0) + 1
                                elif v_map.get(er, 0) == 0:
                                    d_pre = self.turn_pre_atk_seats.setdefault(ek, {})
                                    d_pre[s] = d_pre.get(s, 0) + 1
                        if cid_c in self.coop_cat.vuln_apply_cards:
                            tgt_es = [tr_c] if (tr_c >= 0 and tr_c in unvuln_enemy_rows) else unvuln_enemy_rows
                            for er in tgt_es:
                                ek = (act_num, fl, cround, er)
                                if ek not in self.turn_vuln_applier:
                                    self.turn_vuln_applier[ek] = s

                    if self.n_seats > 1 and 0 <= tr_c < len(creatures_c) and int(creatures_c[tr_c, int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER):
                        t_seat = int(creatures_c[tr_c, int(CreatureCol.SEAT)])
                        if 0 <= t_seat < len(seats_c):
                            check_rule = False
                            is_valid_tgt = True
                            if vb_c == int(Verb.PLAY_CARD) and st_c == int(Table.CARDS) and cards_tbl is not None and 0 <= sr_c < len(cards_tbl):
                                cid_c = int(cards_tbl[sr_c, int(CardCol.CARD_ID)])
                                if cid_c in self.coop_cat.ally_turn_resource_cards or cid_c in self.coop_cat.ally_turn_atk_cards:
                                    check_rule = True
                                    if int(seats_c[t_seat, int(SeatCol.READY_TO_END_TURN)]) != 0:
                                        is_valid_tgt = False
                                    elif cid_c in self.coop_cat.ally_turn_atk_cards:
                                        t_has_atk = any(
                                            int(r[int(CardCol.ZONE)]) == int(Zone.HAND)
                                            and int(r[int(CardCol.SEAT)]) == t_seat
                                            and int(r[int(CardCol.CARD_ID)]) in self.coop_cat.attack_cards
                                            for r in cards_tbl
                                        )
                                        if not t_has_atk:
                                            is_valid_tgt = False
                                elif cid_c in self.coop_cat.ally_guard_cards:
                                    check_rule = True
                                    inc_list = self._seat_incoming_dmg(rf, len(seats_c))
                                    if inc_list[t_seat] == 0 and any(
                                        inc_list[k] > 0 and int(seats_c[k, int(SeatCol.ALIVE)]) != 0
                                        for k in range(len(seats_c))
                                    ):
                                        is_valid_tgt = False
                            elif vb_c == int(Verb.USE_POTION) and st_c == int(Table.POTIONS) and 0 <= sr_c < len(potions_c):
                                pid_c = int(potions_c[sr_c, int(PotionCol.POTION_ID)])
                                if pid_c in self.coop_cat.potion_turn_resource or pid_c in self.coop_cat.potion_turn_atk:
                                    check_rule = True
                                    if int(seats_c[t_seat, int(SeatCol.READY_TO_END_TURN)]) != 0:
                                        is_valid_tgt = False
                                    elif pid_c in self.coop_cat.potion_turn_atk and cards_tbl is not None:
                                        t_has_atk = any(
                                            int(r[int(CardCol.ZONE)]) == int(Zone.HAND)
                                            and int(r[int(CardCol.SEAT)]) == t_seat
                                            and int(r[int(CardCol.CARD_ID)]) in self.coop_cat.attack_cards
                                            for r in cards_tbl
                                        )
                                        if not t_has_atk:
                                            is_valid_tgt = False
                                elif pid_c in self.coop_cat.potion_guard:
                                    check_rule = True
                                    inc_list = self._seat_incoming_dmg(rf, len(seats_c))
                                    if inc_list[t_seat] == 0 and any(
                                        inc_list[k] > 0 and int(seats_c[k, int(SeatCol.ALIVE)]) != 0
                                        for k in range(len(seats_c))
                                    ):
                                        is_valid_tgt = False
                                elif pid_c in self.coop_cat.potion_heal:
                                    check_rule = True
                                    thp_h = max(0.0, float(seats_c[t_seat, int(SeatCol.HP)]))
                                    tmhp_h = max(1.0, float(seats_c[t_seat, int(SeatCol.MAX_HP)]))
                                    if (thp_h / tmhp_h) >= 0.95:
                                        is_valid_tgt = False
                            if check_rule:
                                self.team_buff_tgt_checks += 1
                                if is_valid_tgt:
                                    self.team_buff_tgt_valid += 1

        if is_wait_chosen:
            self.wait_actions += 1
        elif 0 <= local_act < n_sh:
            host_act_idx = int(obs.legal_host_actions[local_act])
            acts_tbl = rf.table(Table.ACTIONS)
            if 0 <= host_act_idx < len(acts_tbl):
                arow = acts_tbl[host_act_idx]
                verb = int(arow[ActionCol.VERB])
                src_tbl = int(arow[ActionCol.SRC_TABLE])
                src_row = int(arow[ActionCol.SRC_ROW])
                tgt_row = int(arow[ActionCol.TGT_ROW])
                aux_val = int(arow[ActionCol.AUX])

                if self.mp_ids and cards_tbl is not None and src_tbl == int(Table.CARDS) and 0 <= src_row < len(cards_tbl):
                    cid = int(cards_tbl[src_row, CardCol.CARD_ID])
                    if cid in self.mp_ids:
                        if verb == int(Verb.PLAY_CARD):
                            self.mp_cards_played += 1
                            if self.detailed_telemetry:
                                cname_mp = _vocab_name(self.vocab, "card", cid)
                                self.det_mp_cards_played[cname_mp] = self.det_mp_cards_played.get(cname_mp, 0) + 1
                        elif verb == int(Verb.PICK_OFFER_CARD):
                            self.mp_rew_picked += 1

                if self.detailed_telemetry:
                    from spire.schema import CardSelectSub

                    # 1. Card reward offers + picked / skipped
                    if kind == int(Kind.CARD_REWARD) and cards_tbl is not None:
                        offer_names: list[str] = []
                        mp_offer_names: list[str] = []
                        for crow in cards_tbl:
                            if int(crow[CardCol.ZONE]) == int(Zone.OFFER) and int(crow[CardCol.SEAT]) == s:
                                cid_o = int(crow[CardCol.CARD_ID])
                                cname_o = _vocab_name(self.vocab, "card", cid_o)
                                offer_names.append(cname_o)
                                if cid_o in self.mp_ids:
                                    mp_offer_names.append(cname_o)
                        if offer_names and verb in (int(Verb.PICK_OFFER_CARD), int(Verb.SKIP), int(Verb.CHOOSE_OPTION)):
                            picked_name: str | None = None
                            if verb == int(Verb.PICK_OFFER_CARD) and src_tbl == int(Table.CARDS) and 0 <= src_row < len(cards_tbl):
                                picked_name = _vocab_name(self.vocab, "card", int(cards_tbl[src_row, CardCol.CARD_ID]))
                            self.det_card_rewards.append(
                                {
                                    "fl": fl,
                                    "act": act_num,
                                    "s": s,
                                    "ch": self.lineup[s] if s < len(self.lineup) else "UNKNOWN",
                                    "offers": offer_names,
                                    "picked": picked_name,
                                    "skipped": picked_name is None,
                                    "mp_only": mp_offer_names,
                                }
                            )

                    # 2. Deck removals (CARD_SELECT DECK_REMOVAL)
                    if kind == int(Kind.CARD_SELECT) and int(gvals[G.KIND_SUB]) == int(CardSelectSub.DECK_REMOVAL):
                        if verb in (int(Verb.SELECT_CARD), int(Verb.CONFIRM_SELECTION)):
                            if verb == int(Verb.SELECT_CARD) or int(gvals[G.SEL_COUNT]) == 0:
                                self.det_deck_removals[s] += 1

                    # 3. Campfire / Rest choices + acting HP ratio
                    if kind == int(Kind.REST) and verb == int(Verb.CHOOSE_OPTION):
                        opts_tbl_d = rf.table(Table.OPTIONS)
                        opt_name_d = "OTHER"
                        tgt_s_d = -1
                        tgt_hp_d: float | None = None
                        if src_tbl == int(Table.OPTIONS) and 0 <= src_row < len(opts_tbl_d):
                            ok_d = int(opts_tbl_d[src_row, OptionCol.KIND])
                            okey_d = int(opts_tbl_d[src_row, OptionCol.KEY_ID])
                            if ok_d == int(OptionKind.REST_OPTION):
                                opt_name_d = _vocab_name(self.vocab, "rest_option", okey_d)
                                if opt_name_d == "MEND" or (self.mend_key_id >= 0 and okey_d == self.mend_key_id):
                                    tgt_s_d = aux_val
                        seats_tbl_d = rf.table(Table.SEATS)
                        hp_ratio_d = 1.0
                        if 0 <= s < len(seats_tbl_d):
                            hp_ratio_d = round(
                                max(0.0, float(seats_tbl_d[s, SeatCol.HP])) / max(1.0, float(seats_tbl_d[s, SeatCol.MAX_HP])),
                                4,
                            )
                        if 0 <= tgt_s_d < len(seats_tbl_d):
                            tgt_hp_d = round(
                                max(0.0, float(seats_tbl_d[tgt_s_d, SeatCol.HP])) / max(1.0, float(seats_tbl_d[tgt_s_d, SeatCol.MAX_HP])),
                                4,
                            )
                        self.det_rest_choices.append(
                            {
                                "fl": fl,
                                "act": act_num,
                                "s": s,
                                "ch": self.lineup[s] if s < len(self.lineup) else "UNKNOWN",
                                "opt": opt_name_d,
                                "hp_ratio": hp_ratio_d,
                                "tgt_s": tgt_s_d,
                                "tgt_hp_ratio": tgt_hp_d,
                            }
                        )

                    # 4. Potion uses (with boss timing & target kind) and discards
                    if verb == int(Verb.DISCARD_POTION):
                        self.det_potion_discards += 1
                    elif verb == int(Verb.USE_POTION):
                        pots_tbl_d = rf.table(Table.POTIONS)
                        pot_name_d = "UNKNOWN"
                        if src_tbl == int(Table.POTIONS) and 0 <= src_row < len(pots_tbl_d):
                            pot_name_d = _vocab_name(self.vocab, "potion", int(pots_tbl_d[src_row, PotionCol.POTION_ID]))
                        room_d = _vocab_name(self.vocab, "enum:RoomType", int(gvals[G.ROOM_TYPE]))
                        tgt_kind_d = "self"
                        if tgt_row >= 0:
                            ct_d = rf.table(Table.CREATURES)
                            if 0 <= tgt_row < len(ct_d):
                                ck_d = int(ct_d[tgt_row, CreatureCol.KIND])
                                cs_d = int(ct_d[tgt_row, CreatureCol.SEAT])
                                if ck_d == int(CreatureKind.ENEMY):
                                    tgt_kind_d = "enemy"
                                elif ck_d in (int(CreatureKind.PLAYER), int(CreatureKind.PET)) and cs_d >= 0 and cs_d != s:
                                    tgt_kind_d = "ally"
                        self.det_potion_uses.append(
                            {
                                "fl": fl,
                                "act": act_num,
                                "s": s,
                                "ch": self.lineup[s] if s < len(self.lineup) else "UNKNOWN",
                                "potion": pot_name_d,
                                "room": room_d,
                                "is_boss": room_d == "Boss",
                                "tgt_kind": tgt_kind_d,
                            }
                        )

                if kind == int(Kind.TREASURE) and self.n_seats > 1 and verb == int(Verb.CHOOSE_OPTION):
                    opts_tbl = rf.table(Table.OPTIONS)
                    pick_key = src_row
                    if src_tbl == int(Table.OPTIONS) and 0 <= src_row < len(opts_tbl):
                        pick_key = int(opts_tbl[src_row, OptionCol.POS])
                    self.treasure_picks_by_round.setdefault((act_num, fl), {})[s] = pick_key

                if kind == int(Kind.REST) and verb == int(Verb.CHOOSE_OPTION):
                    opts_tbl = rf.table(Table.OPTIONS)
                    is_mend = False
                    mend_tgt_seat = -1
                    if src_tbl == int(Table.OPTIONS) and 0 <= src_row < len(opts_tbl):
                        ok = int(opts_tbl[src_row, OptionCol.KIND])
                        okey = int(opts_tbl[src_row, OptionCol.KEY_ID])
                        if self.mend_key_id >= 0 and ok == int(OptionKind.REST_OPTION) and okey == self.mend_key_id:
                            is_mend = True
                            mend_tgt_seat = aux_val
                        else:
                            rtab = int(opts_tbl[src_row, OptionCol.REF_TABLE])
                            rrow = int(opts_tbl[src_row, OptionCol.REF_ROW])
                            if rtab == int(Table.SEATS) and 0 <= rrow < self.n_seats and rrow != s:
                                is_mend = True
                                mend_tgt_seat = rrow
                    if is_mend:
                        self.mend_actions += 1
                        seats_tbl = rf.table(Table.SEATS)
                        if 0 <= mend_tgt_seat < len(seats_tbl):
                            thp = max(0.0, float(seats_tbl[mend_tgt_seat, SeatCol.HP]))
                            tmhp = max(1.0, float(seats_tbl[mend_tgt_seat, SeatCol.MAX_HP]))
                            self.mend_target_hp_ratios.append(round(thp / tmhp, 4))

                if verb == int(Verb.USE_POTION):
                    if tgt_row < 0:
                        self.potion_self_uses += 1
                    else:
                        creatures_tbl = rf.table(Table.CREATURES)
                        if 0 <= tgt_row < len(creatures_tbl):
                            ck = int(creatures_tbl[tgt_row, CreatureCol.KIND])
                            cs = int(creatures_tbl[tgt_row, CreatureCol.SEAT])
                            if ck == int(CreatureKind.ENEMY):
                                self.potion_enemy_uses += 1
                            elif ck in (int(CreatureKind.PLAYER), int(CreatureKind.PET)) and cs >= 0 and cs != s:
                                self.potion_ally_uses += 1
                            else:
                                self.potion_self_uses += 1
                        else:
                            self.potion_self_uses += 1

        self.seat_decs[s] += 1
        return env_act

    def record_post_step(self, next_obs: Any, done: bool, term: Any) -> None:
        from spire.schema import G, Kind

        if self.detailed_telemetry and next_obs is not None and not done:
            self._det_snapshot_frame(next_obs.raw_frame, acting_seat=int(next_obs.seat))
        if self.detailed_telemetry and done and term is not None and term.won:
            for be in self.det_boss_encounters:
                be["passed"] = True

        if self.check_wait_kill_after:
            if done:
                if term is not None and term.won:
                    self.wait_productive_steps += 1
            elif next_obs is not None:
                nxt_kind = int(next_obs.raw_frame.gvals[G.KIND])
                if nxt_kind != int(Kind.COMBAT) or self._alive_enemy_count(next_obs.raw_frame) < self.prev_alive_for_wait:
                    self.wait_productive_steps += 1
            self.check_wait_kill_after = False

    def build_record(self, term: Any) -> dict[str, Any]:
        elapsed_s = time.perf_counter() - self.t0
        dec_per_s = term.host_decisions / max(1e-6, elapsed_s)
        treasure_rounds = sum(1 for picks in self.treasure_picks_by_round.values() if len(picks) >= 2)
        treasure_collisions = sum(
            1 for picks in self.treasure_picks_by_round.values() if len(picks) >= 2 and len(set(picks.values())) < len(picks)
        )
        pre_vuln_before = 0
        pre_vuln_after = 0
        vuln_events = 0
        vuln_followups = 0
        for ek, applier_s in self.turn_vuln_applier.items():
            bef = sum(cnt for st_k, cnt in self.turn_pre_atk_seats.get(ek, {}).items() if st_k != applier_s)
            aft = int(self.turn_post_atk_non_applier.get(ek, 0))
            pre_vuln_before += bef
            pre_vuln_after += aft
            vuln_events += 1
            if aft > 0:
                vuln_followups += 1

        return {
            "idx": int(self.ep_spec["idx"]),
            "seed": self.seed_str,
            "wire_int": self.wire_int,
            "n_seats": self.n_seats,
            "ascension": self.ascension,
            "comm_enabled": self.eff_comm,
            "enable_wait": self.eff_wait,
            "partner_mode": self.partner_mode,
            "wait_actions": int(self.wait_actions),
            "wait_legal_decisions": int(self.wait_legal_decisions),
            "combat_decisions": int(self.combat_decisions),
            "treasure_rounds": int(treasure_rounds),
            "treasure_collisions": int(treasure_collisions),
            "rest_decisions": int(self.rest_decisions),
            "mend_actions": int(self.mend_actions),
            "mend_target_hp_ratios": self.mend_target_hp_ratios,
            "potion_self_uses": int(self.potion_self_uses),
            "potion_ally_uses": int(self.potion_ally_uses),
            "potion_enemy_uses": int(self.potion_enemy_uses),
            "pre_vuln_tm_attacks_before": int(pre_vuln_before),
            "pre_vuln_tm_attacks_after": int(pre_vuln_after),
            "vuln_events": int(vuln_events),
            "vuln_events_with_followup": int(vuln_followups),
            "vuln_order_opps": int(self.vuln_order_opps),
            "vuln_order_yields": int(self.vuln_order_yields),
            "vuln_order_waits": int(self.vuln_order_waits),
            "vuln_order_preempt_atks": int(self.vuln_order_preempt_atks),
            "fresh_vuln_opps": int(self.fresh_vuln_opps),
            "fresh_vuln_plays": int(self.fresh_vuln_plays),
            "fresh_vuln_prob_sum": round(self.fresh_vuln_prob_sum, 5),
            "fresh_weak_opps": int(self.fresh_weak_opps),
            "fresh_weak_plays": int(self.fresh_weak_plays),
            "fresh_weak_prob_sum": round(self.fresh_weak_prob_sum, 5),
            "team_buff_tgt_checks": int(self.team_buff_tgt_checks),
            "team_buff_tgt_valid": int(self.team_buff_tgt_valid),
            "ally_target_prob_spreads": self.ally_target_prob_spreads,
            "wait_followed_steps": int(self.wait_followed_steps),
            "wait_productive_steps": int(self.wait_productive_steps),
            "mp_only_reward_offers": len(self.mp_rew_seen),
            "mp_only_reward_picked": int(self.mp_rew_picked),
            "mp_only_hand_turns": len(self.mp_hand_seen),
            "mp_only_cards_played": int(self.mp_cards_played),
            "shared_events_seen": len(self.shared_events_seen_set),
            "shared_event_decisions": int(self.shared_event_decisions),
            "vote_explore_decisions": int(self.vote_explore_decisions),
            "lineup": list(self.lineup),
            "policy": self.policy_meta["policy_name"],
            "student_ckpt": self.policy_meta["student_ckpt"],
            "partner_ckpt": self.policy_meta["partner_ckpt"],
            "ckpt_format": self.policy_meta["ckpt_format"],
            "ckpt_stage": self.policy_meta["ckpt_stage"],
            "seat_cond_mode": self.policy_meta["seat_cond_mode"],
            "outcome": term.outcome,
            "won": bool(term.won),
            "result_name": term.result_name,
            "terminal_reason": term.terminal_reason,
            "abort_reason": int(term.abort_reason),
            "error": term.error_message,
            "final_floor": int(term.final_floor),
            "final_act": int(term.final_act),
            "seat_death_floors": list(term.seat_death_floors),
            "seat_all_death_floors": [list(xs) for xs in term.seat_all_death_floors],
            "seat_final_alive": list(term.seat_final_alive),
            "seat_final_hp": list(term.seat_final_hp),
            "host_decisions": int(term.host_decisions),
            "env_decisions": int(term.env_decisions),
            "seat_decisions": self.seat_decs,
            "elapsed_s": round(elapsed_s, 3),
            "dec_per_s": round(dec_per_s, 2),
        }

    def build_detail_record(self, term: Any) -> dict[str, Any]:
        """Build compact per-episode detailed telemetry record for sidecar `.details.jsonl.gz`."""
        route_counts: dict[str, int] = {}
        for rn in self.det_route_nodes:
            r = str(rn["room"])
            route_counts[r] = route_counts.get(r, 0) + 1

        team_death: dict[str, Any] | None = None
        if not bool(term.won) and term.outcome == "loss":
            ctx = self.det_last_combat_ctx
            team_death = {
                "fl": int(term.final_floor),
                "act": int(term.final_act),
                "room": ctx.get("room", ""),
                "encounter": ctx.get("encounter", ""),
                "enemies": list(ctx.get("enemies", ())),
            }

        # Ensure any seat that died on the final blow has a death entry
        recorded_death_seats = {int(d["s"]) for d in self.det_seat_deaths}
        for sk in range(self.n_seats):
            if sk < len(term.seat_death_floors) and term.seat_death_floors[sk] is not None and sk not in recorded_death_seats:
                ctx = self.det_last_combat_ctx
                self.det_seat_deaths.append(
                    {
                        "s": sk,
                        "ch": self.lineup[sk] if sk < len(self.lineup) else "UNKNOWN",
                        "fl": int(term.seat_death_floors[sk]),
                        "act": int(term.final_act),
                        "room": ctx.get("room", ""),
                        "encounter": ctx.get("encounter", ""),
                        "enemies": list(ctx.get("enemies", ())),
                    }
                )

        decks_out = [
            self.det_final_decks.get(
                sk,
                {
                    "s": sk,
                    "ch": self.lineup[sk] if sk < len(self.lineup) else "UNKNOWN",
                    "n_cards": 0,
                    "n_upgraded": 0,
                    "n_curses": 0,
                    "by_rarity": {},
                    "cards": [],
                },
            )
            for sk in range(self.n_seats)
        ]
        for sk, d_ent in enumerate(decks_out):
            d_ent["removals"] = int(self.det_deck_removals[sk])

        relics_out = [
            {"s": sk, "ch": self.lineup[sk] if sk < len(self.lineup) else "UNKNOWN", "relics": self.det_final_relics.get(sk, [])}
            for sk in range(self.n_seats)
        ]

        return {
            "idx": int(self.ep_spec["idx"]),
            "seed": self.seed_str,
            "wire_int": self.wire_int,
            "n_seats": self.n_seats,
            "lineup": list(self.lineup),
            "outcome": term.outcome,
            "won": bool(term.won),
            "final_floor": int(term.final_floor),
            "final_act": int(term.final_act),
            "combats_won": int(self.det_combats_won),
            "elites_won": int(self.det_elites_won),
            "bosses_won": int(self.det_bosses_won),
            "card_rewards": self.det_card_rewards,
            "mp_cards_played_names": self.det_mp_cards_played,
            "final_decks": decks_out,
            "final_relics": relics_out,
            "route_nodes": self.det_route_nodes,
            "route_counts": route_counts,
            "rest_choices": self.det_rest_choices,
            "potion_uses": self.det_potion_uses,
            "potion_discards": int(self.det_potion_discards),
            "potions_unused_at_end": int(self.det_owned_potions_last),
            "boss_encounters": self.det_boss_encounters,
            "team_death": team_death,
            "seat_deaths": self.det_seat_deaths,
        }


# ============================================================================
# Worker Subprocess (Pure CPU SpireHost + Tokenizer; Zero CUDA!)
# ============================================================================


def _batched_eval_worker(
    worker_id: int,
    conn: Any,
    task_q: Any,
    cfg: dict[str, Any],
) -> None:
    """Spawned CPU worker owning `envs_per_worker` real C# SpireHost `MultiplayerEnv` slots."""
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["DOTNET_TC_QuickJit"] = "0"
    os.environ["DOTNET_GCConserveMemory"] = "9"
    os.environ["DOTNET_EnableDiagnostics"] = "0"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"

    hosts: list[Any] = []
    try:
        from spire.host import HostConfig, HostProcess
        from spire.schema import G, Kind
        from spire.tokenize import SampleBlock, Tokenizer, TokenizerConfig
        from spire.train import build
        from spire.vocab import Catalog, Vocab

        try:
            from spire_coop.models.mp_student import COMM_MODE_OFF, COMM_MODE_ON, COMM_MODE_SOLO
        except Exception:
            COMM_MODE_SOLO, COMM_MODE_OFF, COMM_MODE_ON = 0, 1, 2

        stagger = float(cfg.get("stagger_sec", 0.05))
        if stagger > 0.0 and worker_id > 0:
            time.sleep(min(15.0, worker_id * stagger))

        vocab_dir = Path(cfg["vocab_dir"])
        os.chdir(vocab_dir)
        vocab = Vocab.load(vocab_dir / "vocab.json")
        cat_path = vocab_dir / "catalog.json"
        catalog = Catalog.load(cat_path, vocab) if cat_path.is_file() else None
        coop_cat = build_mp_coop_catalog(vocab, catalog) if build_mp_coop_catalog is not None else None
        mp_only_ids = _load_mp_only_card_ids(vocab_dir)
        detailed_telemetry = bool(cfg.get("detailed_telemetry", False))
        card_rarity_map = _load_card_rarity_map(vocab_dir) if detailed_telemetry else {}
        mend_key_id = int(vocab["rest_option"].index.get("MEND", -1)) if "rest_option" in vocab else -1

        main_tok_cfg = build(TokenizerConfig, cfg["main_tok_cfg"])
        main_tok = Tokenizer(vocab, main_tok_cfg)
        partner_tok_cfg_raw = cfg.get("partner_tok_cfg")
        partner_tok = Tokenizer(vocab, build(TokenizerConfig, partner_tok_cfg_raw)) if partner_tok_cfg_raw else None

        n_envs = max(1, int(cfg["envs_per_worker"]))
        eff_comm = bool(cfg["eff_comm"])
        eff_wait = bool(cfg["eff_wait"])
        ascension = int(cfg["ascension"])
        partner_mode = str(cfg["partner_mode"])
        main_is_ms = bool(cfg["main_is_multiseat"])
        partner_is_ms = bool(cfg.get("partner_is_multiseat", False))
        seat_cond_mode = str(cfg["seat_cond_mode"])
        use_cb = bool(cfg["use_cycle_ban"])
        skip_single_legal = bool(cfg.get("skip_single_legal", True))
        policy_meta = dict(cfg["policy_meta"])

        host_env = dict(os.environ)
        host_env["DOTNET_PROCESSOR_COUNT"] = "1"
        env_cfg = MpEnvConfig(
            enable_wait=eff_wait,
            comm_enabled=eff_comm,
            reset_flags=DEFAULT_MP_RESET_FLAGS,
            ask_every_seat=False,
            offer_undo_end_turn=False,
            max_host_steps=int(cfg["max_host_steps"]),
            helper=HelperAiConfig(enabled=False),
            build_ego_frame=True,
        )

        envs: list[MultiplayerEnv] = []
        for si in range(n_envs):
            hc = HostConfig(
                command=(str(cfg["host_cmd"]),),
                env=host_env,
                reset_timeout=60.0,
                step_timeout=30.0,
                start_timeout=120.0,
                name=f"mp_beval_w{worker_id}_e{si}",
            )
            h = HostProcess(hc)
            hosts.append(h)
            envs.append(MultiplayerEnv(h, vocab, env_cfg, rng_seed=int(cfg["rng_seed"]) + worker_id * 1009 + si))

        slot_states: list[_SlotEpisodeState | None] = [None] * n_envs
        queue_exhausted = False
        completed_records: list[dict[str, Any]] = []
        completed_details: list[dict[str, Any]] = []

        def _fill_slot(si: int) -> bool:
            nonlocal queue_exhausted
            while not queue_exhausted:
                try:
                    ep = task_q.get_nowait()
                except queue.Empty:
                    queue_exhausted = True
                    slot_states[si] = None
                    return False
                if ep is None:
                    queue_exhausted = True
                    slot_states[si] = None
                    return False
                st = _SlotEpisodeState(
                    ep,
                    ascension=ascension,
                    comm_enabled=eff_comm,
                    enable_wait=eff_wait,
                    partner_mode=partner_mode,
                    policy_meta=policy_meta,
                    use_cycle_ban=use_cb,
                    vocab=vocab,
                    mp_only_card_ids=mp_only_ids,
                    mend_key_id=mend_key_id,
                    coop_cat=coop_cat,
                    detailed_telemetry=detailed_telemetry,
                    card_rarity_map=card_rarity_map,
                )
                obs, term = envs[si].reset(
                    seed=st.wire_int,
                    characters=st.lineup,
                    ascension=ascension,
                    comm_enabled=st.eff_comm,
                )
                if obs is None or term is not None:
                    assert term is not None
                    completed_records.append(st.build_record(term))
                    if detailed_telemetry:
                        completed_details.append(st.build_detail_record(term))
                    continue
                st.obs = obs
                slot_states[si] = st
                return True
            slot_states[si] = None
            return False

        def _prepare_batch() -> dict[str, Any] | None:
            samples: list[Any] = []
            slot_ids: list[int] = []
            n_sh_list: list[int] = []
            n_seats_list: list[int] = []
            comm_modes: list[int] = []
            comm_ons: list[bool] = []
            comm_opts_list: list[list[Any]] = []
            wait_legal_list: list[bool] = []
            disable_wait_list: list[bool] = []
            use_partner_list: list[bool] = []
            waiting_rel_list: list[tuple[bool, ...]] = []
            wait_streak_list: list[int] = []
            max_wait_streak_list: list[int] = []
            need_probs_list: list[bool] = []
            is_vote_explore_list: list[bool] = []
            treasure_voted_masks: list[np.ndarray | None] = []
            ep_wire_ints: list[int] = []
            single_legal_skipped = 0
            tr_vote_pen_w = float(worker_cfg.get("treasure_voted_logit_penalty", 0.0))

            for si in range(n_envs):
                while True:
                    st = slot_states[si]
                    if st is None:
                        if not _fill_slot(si):
                            break
                        st = slot_states[si]
                    assert st is not None and st.obs is not None
                    obs = st.obs
                    s = int(obs.seat)
                    ns = int(obs.n_seats)

                    kind, _fl, _an, _cr = st.record_pre_action_obs(obs)

                    use_partner = bool(s > 0 and partner_mode == "frozen_b2" and partner_tok is not None)
                    disable_wait = bool(
                        use_partner or (s > 0 and partner_mode == "impatient_no_wait") or (not st.eff_wait)
                    )
                    tok = partner_tok if use_partner else main_tok
                    is_ms = partner_is_ms if use_partner else main_is_ms

                    adapted_frame = strip_frame_trailers(
                        obs.ego_frame,
                        keep_structured_refs=bool(tok.config.structured_obs),
                        keep_public_inputs_v2=bool(tok.config.public_inputs_v2),
                    )
                    st.adapted_frame = adapted_frame
                    n_sh = int(adapted_frame.n_actions)
                    has_w = bool(obs.has_wait) and (not disable_wait) and is_ms and ns > 1

                    # Mathematically-exact single-legal shortcut (1 finite action -> argmax=0, softmax=[1.0])
                    if skip_single_legal and n_sh == 1 and (not has_w):
                        cb = st.cycle_bans[s]
                        if cb is not None:
                            samp_tmp = tok.encode(adapted_frame)
                            cb.observe(adapted_frame, samp_tmp)
                        env_act = st.record_chosen_action(
                            obs,
                            0,
                            np.array([1.0], dtype=np.float32) if (coop_cat is not None and kind == int(Kind.COMBAT)) else None,
                        )
                        nxt, done, sinfo = envs[si].step(env_act)
                        st.record_post_step(nxt, done, sinfo.terminal)
                        single_legal_skipped += 1
                        if done or nxt is None:
                            assert sinfo.terminal is not None
                            completed_records.append(st.build_record(sinfo.terminal))
                            if detailed_telemetry:
                                completed_details.append(st.build_detail_record(sinfo.terminal))
                            slot_states[si] = None
                        else:
                            st.obs = nxt
                        continue

                    sample = tok.encode(adapted_frame)
                    if (not is_ms) and seat_cond_mode == "override_sp" and ns > 1:
                        cond = sample.cond.copy()
                        cond[1] = 1
                        cond[2] = obs.character_id
                        cond[3:6] = 0
                        sample.cond = cond

                    cb = st.cycle_bans[s]
                    if cb is not None:
                        cb.observe(adapted_frame, sample)

                    c_on = bool(obs.comm_enabled) if (ns > 1 and (not use_partner)) else False
                    c_mode = COMM_MODE_SOLO if ns == 1 else (COMM_MODE_ON if c_on else COMM_MODE_OFF)
                    priv_opts = _private_snapshots_to_comm_options_compat(obs.teammate_private_screens) if (c_on and is_ms) else []
                    w_rel = tuple(bool(x) for x in getattr(obs, "waiting_rel_seats", ()))
                    if len(w_rel) != ns:
                        w_rel = tuple(False for _ in range(ns))

                    samples.append(sample)
                    slot_ids.append(si)
                    n_sh_list.append(n_sh)
                    n_seats_list.append(ns)
                    comm_modes.append(c_mode)
                    comm_ons.append(c_on)
                    comm_opts_list.append(priv_opts)
                    wait_legal_list.append(bool(obs.has_wait))
                    disable_wait_list.append(disable_wait)
                    use_partner_list.append(use_partner)
                    waiting_rel_list.append(w_rel)
                    wait_streak_list.append(int(getattr(obs, "wait_streak", 0)))
                    max_wait_streak_list.append(int(getattr(obs, "max_wait_streak", 64)))
                    need_probs_list.append(bool(coop_cat is not None and kind == int(Kind.COMBAT)))
                    is_vote_explore_list.append(_is_vote_explore_frame_compat(obs.raw_frame))
                    treasure_voted_masks.append(
                        compute_treasure_voted_action_mask(obs.raw_frame, s, obs.legal_host_actions)
                        if (tr_vote_pen_w > 0.0 and not use_partner)
                        else None
                    )
                    ep_wire_ints.append(int(st.wire_int))
                    break

            fin_out = list(completed_records)
            completed_records.clear()
            fin_det_out = list(completed_details)
            completed_details.clear()
            if not samples:
                return {
                    "done": True,
                    "completed_records": fin_out,
                    "completed_details": fin_det_out,
                    "single_legal_skipped": single_legal_skipped,
                }
            return {
                "done": False,
                "s_blk": SampleBlock.from_samples(samples),
                "slot_ids": slot_ids,
                "n_sh_list": n_sh_list,
                "n_seats_list": n_seats_list,
                "comm_modes": comm_modes,
                "comm_ons": comm_ons,
                "comm_opts_list": comm_opts_list,
                "wait_legal_list": wait_legal_list,
                "disable_wait_list": disable_wait_list,
                "use_partner_list": use_partner_list,
                "waiting_rel_list": waiting_rel_list,
                "wait_streak_list": wait_streak_list,
                "max_wait_streak_list": max_wait_streak_list,
                "need_probs_list": need_probs_list,
                "is_vote_explore_list": is_vote_explore_list,
                "treasure_voted_masks": treasure_voted_masks,
                "ep_wire_ints": ep_wire_ints,
                "completed_records": fin_out,
                "completed_details": fin_det_out,
                "single_legal_skipped": single_legal_skipped,
            }

        conn.send(("READY", worker_id))
        pkt = _prepare_batch()
        assert pkt is not None
        if pkt["done"]:
            conn.send(("DONE", worker_id, pkt["completed_records"], pkt["single_legal_skipped"], pkt["completed_details"]))
            return
        conn.send(("BATCH", worker_id, pkt))

        while True:
            msg = conn.recv()
            tag = msg[0]
            if tag == "STOP":
                break
            if tag == "STEP":
                actions_payload: Sequence[tuple[int, int, np.ndarray | None]] = msg[1]
                for si, local_act, probs in actions_payload:
                    st = slot_states[si]
                    assert st is not None and st.obs is not None
                    env_act = st.record_chosen_action(st.obs, int(local_act), probs)
                    nxt, done, sinfo = envs[si].step(env_act)
                    st.record_post_step(nxt, done, sinfo.terminal)
                    if done or nxt is None:
                        assert sinfo.terminal is not None
                        completed_records.append(st.build_record(sinfo.terminal))
                        if detailed_telemetry:
                            completed_details.append(st.build_detail_record(sinfo.terminal))
                        slot_states[si] = None
                    else:
                        st.obs = nxt
                pkt = _prepare_batch()
                assert pkt is not None
                if pkt["done"]:
                    conn.send(("DONE", worker_id, pkt["completed_records"], pkt["single_legal_skipped"], pkt["completed_details"]))
                    break
                conn.send(("BATCH", worker_id, pkt))
    except BaseException:
        try:
            conn.send(("ERROR", worker_id, traceback.format_exc()))
        except Exception:
            pass
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


# ============================================================================
# Main-Process Batched Evaluation Runner
# ============================================================================


def run_batched_eval(
    todo_eps: Sequence[dict[str, Any]],
    main_policy: BatchedStudentPolicy,
    *,
    partner_policy: BatchedStudentPolicy | None,
    partner_mode: str,
    n_seats: int,
    ascension: int,
    eff_comm: bool,
    eff_wait: bool,
    n_workers: int,
    envs_per_worker: int,
    stagger_sec: float,
    max_host_steps: int,
    rng_seed: int,
    host_cmd: str,
    vocab_dir: Path,
    out_path: Path,
    done_map: dict[tuple[int, str], dict[str, Any]],
    target_batch_size: int = 64,
    max_batch_size: int = 128,
    coalesce_ms: float = 2.0,
    skip_single_legal: bool = True,
    worker_timeout_sec: float = 240.0,
    sample_temp: float = 0.0,
    vote_sample_temp: float | None = None,
    sample_seed: int = 20261210,
    treasure_voted_logit_penalty: float = 0.0,
    detailed_telemetry: bool = False,
    details_out_path: Path | None = None,
) -> dict[str, Any]:
    """Run all `todo_eps` using `n_workers` CPU workers + 1 batched GPU/CPU main process."""
    if not todo_eps:
        return {
            "total_gpu_batches": 0,
            "total_gpu_samples": 0,
            "mean_batch_size": 0.0,
            "gpu_infer_s": 0.0,
            "ipc_wait_s": 0.0,
            "single_legal_skipped": 0,
        }

    eff_workers = max(1, min(int(n_workers), len(todo_eps)))
    eff_epw = max(1, min(int(envs_per_worker), math.ceil(len(todo_eps) / eff_workers)))

    ctx = mp.get_context("spawn")
    task_q = ctx.Queue()
    for ep in todo_eps:
        task_q.put(ep)
    for _ in range(eff_workers):
        task_q.put(None)

    worker_cfg: dict[str, Any] = {
        "vocab_dir": str(vocab_dir),
        "host_cmd": str(host_cmd),
        "envs_per_worker": eff_epw,
        "eff_comm": bool(eff_comm),
        "eff_wait": bool(eff_wait),
        "ascension": int(ascension),
        "partner_mode": str(partner_mode),
        "main_tok_cfg": main_policy.tok_cfg_dict,
        "partner_tok_cfg": (partner_policy.tok_cfg_dict if partner_policy is not None else None),
        "main_is_multiseat": bool(main_policy.is_multiseat),
        "partner_is_multiseat": bool(partner_policy.is_multiseat) if partner_policy is not None else False,
        "seat_cond_mode": str(main_policy.seat_cond_mode),
        "use_cycle_ban": bool(main_policy.use_cycle_ban),
        "max_host_steps": int(max_host_steps),
        "rng_seed": int(rng_seed),
        "stagger_sec": float(stagger_sec),
        "skip_single_legal": bool(skip_single_legal),
        "treasure_voted_logit_penalty": float(treasure_voted_logit_penalty),
        "detailed_telemetry": bool(detailed_telemetry),
        "policy_meta": {
            "policy_name": main_policy.policy_name,
            "student_ckpt": main_policy.ckpt_tag,
            "partner_ckpt": (partner_policy.ckpt_tag if partner_policy is not None else None),
            "ckpt_format": main_policy.ckpt_format,
            "ckpt_stage": main_policy.ckpt_stage,
            "seat_cond_mode": main_policy.seat_cond_mode,
        },
    }

    procs: list[mp.Process] = []
    conns: list[Any] = []
    for wid in range(eff_workers):
        parent_c, child_c = ctx.Pipe(duplex=True)
        p = ctx.Process(
            target=_batched_eval_worker,
            args=(wid, child_c, task_q, worker_cfg),
            daemon=True,
            name=f"mp_beval_w{wid}",
        )
        p.start()
        child_c.close()
        procs.append(p)
        conns.append(parent_c)

    total_gpu_batches = 0
    total_gpu_samples = 0
    gpu_infer_s = 0.0
    ipc_wait_s = 0.0
    total_single_skipped = 0
    received_eps = 0
    eff_sample_temp = float(sample_temp)
    eff_vote_temp = None if vote_sample_temp is None else float(vote_sample_temp)
    use_sampling = (eff_sample_temp > 0.0) or (eff_vote_temp is not None and eff_vote_temp > 0.0)
    ep_rngs: dict[int, np.random.Generator] = {}

    def _emit_records(
        wid: int,
        recs: Sequence[dict[str, Any]],
        details: Sequence[dict[str, Any]] = (),
    ) -> None:
        nonlocal received_eps
        if not recs:
            return
        with out_path.open("a", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_map[(int(rec["n_seats"]), str(rec["seed"]))] = rec
                if "wire_int" in rec:
                    ep_rngs.pop(int(rec["wire_int"]), None)
                received_eps += 1
                print(_format_ep_line(rec, worker_id=wid), flush=True)
            fh.flush()
        if detailed_telemetry and details and details_out_path is not None:
            details_out_path.parent.mkdir(parents=True, exist_ok=True)
            opener = gzip.open if str(details_out_path).endswith(".gz") else open
            with opener(details_out_path, "at", encoding="utf-8") as dfh:
                for det in details:
                    dfh.write(json.dumps(det, ensure_ascii=False, separators=(",", ":")) + "\n")
                dfh.flush()

    try:
        # 1. Wait for all workers READY
        ready_set: set[int] = set()
        t_boot = time.perf_counter()
        while len(ready_set) < eff_workers:
            if time.perf_counter() - t_boot > max(180.0, worker_timeout_sec):
                raise RuntimeError(f"Batched eval startup timeout: only {len(ready_set)}/{eff_workers} workers ready")
            for wid, c in enumerate(conns):
                if wid in ready_set:
                    continue
                if c.poll(0.05):
                    msg = c.recv()
                    if msg[0] == "ERROR":
                        raise RuntimeError(f"Batched eval worker {msg[1]} crashed on startup:\n{msg[2]}")
                    if msg[0] == "READY":
                        ready_set.add(int(msg[1]))
                elif not procs[wid].is_alive():
                    raise RuntimeError(f"Batched eval worker {wid} died on startup (exitcode={procs[wid].exitcode})")

        # 2. Main dynamic-batching inference loop
        active_wids: set[int] = set(range(eff_workers))
        conn_to_wid = {c: wid for wid, c in enumerate(conns)}
        coalesce_sec = max(0.0, float(coalesce_ms) / 1000.0)
        eff_target_bs = max(1, int(target_batch_size))
        eff_max_bs = max(eff_target_bs, int(max_batch_size))

        while active_wids:
            active_conns = [conns[w] for w in sorted(active_wids)]
            t_w0 = time.perf_counter()
            ready_conns = mp_wait(active_conns, timeout=float(worker_timeout_sec))
            if not ready_conns:
                for w in sorted(active_wids):
                    if not procs[w].is_alive():
                        raise RuntimeError(f"Batched eval worker {w} died unexpectedly (exitcode={procs[w].exitcode})")
                raise RuntimeError(f"Batched eval stall: no worker responded within {worker_timeout_sec:.0f}s")

            # Drain ready packets & briefly coalesce more ready workers to form larger GPU batches (32–128)
            batch_pkts: list[tuple[int, dict[str, Any]]] = []
            pending_samples = 0
            seen_conns: set[Any] = set()

            def _drain(c_list: Sequence[Any]) -> None:
                nonlocal pending_samples, total_single_skipped
                for c in c_list:
                    if c in seen_conns:
                        continue
                    seen_conns.add(c)
                    wid = conn_to_wid[c]
                    msg = c.recv()
                    tag = msg[0]
                    if tag == "ERROR":
                        raise RuntimeError(f"Batched eval worker {msg[1]} crashed:\n{msg[2]}")
                    if tag == "DONE":
                        fin_recs = msg[2]
                        sk = msg[3]
                        fin_dets = msg[4] if len(msg) > 4 else ()
                        total_single_skipped += int(sk)
                        _emit_records(wid, fin_recs, fin_dets)
                        active_wids.discard(wid)
                        continue
                    assert tag == "BATCH", f"Unexpected worker tag: {tag!r}"
                    pkt = msg[2]
                    total_single_skipped += int(pkt.get("single_legal_skipped", 0))
                    _emit_records(wid, pkt.get("completed_records", ()), pkt.get("completed_details", ()))
                    batch_pkts.append((wid, pkt))
                    pending_samples += len(pkt["s_blk"])

            _drain(ready_conns)
            if coalesce_sec > 0.0 and pending_samples < eff_target_bs and len(seen_conns) < len(active_wids):
                deadline = time.perf_counter() + coalesce_sec
                while pending_samples < eff_target_bs and pending_samples < eff_max_bs:
                    rem_t = deadline - time.perf_counter()
                    if rem_t <= 0.0:
                        break
                    rem_conns = [conns[w] for w in sorted(active_wids) if conns[w] not in seen_conns]
                    if not rem_conns:
                        break
                    more = mp_wait(rem_conns, timeout=rem_t)
                    if not more:
                        break
                    _drain(more)
            ipc_wait_s += time.perf_counter() - t_w0

            if not batch_pkts:
                continue

            # Flatten across workers and split by policy (main vs optional frozen_b2 partner)
            main_rows: list[Any] = []
            part_rows: list[Any] = []
            for wid, pkt in batch_pkts:
                s_blk = pkt["s_blk"]
                slot_ids = pkt["slot_ids"]
                n_sh_l = pkt["n_sh_list"]
                ns_l = pkt["n_seats_list"]
                cm_l = pkt["comm_modes"]
                co_l = pkt["comm_ons"]
                copts_l = pkt["comm_opts_list"]
                wl_l = pkt["wait_legal_list"]
                dw_l = pkt["disable_wait_list"]
                up_l = pkt["use_partner_list"]
                wrel_l = pkt["waiting_rel_list"]
                ws_l = pkt["wait_streak_list"]
                mws_l = pkt["max_wait_streak_list"]
                np_l = pkt["need_probs_list"]
                ve_l = pkt["is_vote_explore_list"]
                tvm_l = pkt.get("treasure_voted_masks")
                wi_l = pkt["ep_wire_ints"]
                for i in range(len(s_blk)):
                    row = (
                        wid,
                        int(slot_ids[i]),
                        s_blk[i],
                        int(n_sh_l[i]),
                        int(ns_l[i]),
                        int(cm_l[i]),
                        bool(co_l[i]),
                        copts_l[i],
                        bool(wl_l[i]),
                        bool(dw_l[i]),
                        wrel_l[i],
                        int(ws_l[i]),
                        int(mws_l[i]),
                        bool(np_l[i]),
                        bool(ve_l[i]),
                        int(wi_l[i]),
                        (tvm_l[i] if tvm_l is not None else None),
                    )
                    if bool(up_l[i]) and partner_policy is not None:
                        part_rows.append(row)
                    else:
                        main_rows.append(row)

            replies: dict[int, list[tuple[int, int, np.ndarray | None]]] = {}
            t_g0 = time.perf_counter()

            def _run_group(pol: BatchedStudentPolicy, rows: list[Any], *, allow_sampling: bool) -> None:
                nonlocal total_gpu_batches, total_gpu_samples
                if not rows:
                    return
                for lo in range(0, len(rows), eff_max_bs):
                    chunk = rows[lo : lo + eff_max_bs]
                    chunk_temps: list[float] | None = None
                    chunk_rngs: list[np.random.Generator | None] | None = None
                    if allow_sampling and use_sampling:
                        chunk_temps = [
                            (eff_vote_temp if (bool(r[14]) and eff_vote_temp is not None) else eff_sample_temp)
                            for r in chunk
                        ]
                        chunk_rngs = []
                        for r, t_i in zip(chunk, chunk_temps):
                            if t_i > 0.0:
                                w_int = int(r[15])
                                g_rng = ep_rngs.get(w_int)
                                if g_rng is None:
                                    g_rng = np.random.default_rng(
                                        np.random.SeedSequence([int(sample_seed), w_int])
                                    )
                                    ep_rngs[w_int] = g_rng
                                chunk_rngs.append(g_rng)
                            else:
                                chunk_rngs.append(None)
                    acts, probs, _ = pol.infer_batch(
                        [r[2] for r in chunk],
                        n_sh_list=[r[3] for r in chunk],
                        n_seats_list=[r[4] for r in chunk],
                        comm_modes=[r[5] for r in chunk],
                        comm_ons=[r[6] for r in chunk],
                        comm_opts_list=[r[7] for r in chunk],
                        wait_legal_list=[r[8] for r in chunk],
                        disable_wait_list=[r[9] for r in chunk],
                        waiting_rel_list=[r[10] for r in chunk],
                        wait_streak_list=[r[11] for r in chunk],
                        max_wait_streak_list=[r[12] for r in chunk],
                        need_probs_list=[r[13] for r in chunk],
                        sample_temps=chunk_temps,
                        rngs=chunk_rngs,
                        treasure_voted_masks=([r[16] for r in chunk] if (allow_sampling and treasure_voted_logit_penalty > 0.0) else None),
                        treasure_voted_logit_penalty=(float(treasure_voted_logit_penalty) if allow_sampling else 0.0),
                        return_logits=False,
                    )
                    total_gpu_batches += 1
                    total_gpu_samples += len(chunk)
                    for r, a_i, p_i in zip(chunk, acts, probs):
                        replies.setdefault(r[0], []).append((r[1], int(a_i), p_i))

            _run_group(main_policy, main_rows, allow_sampling=True)
            if partner_policy is not None and part_rows:
                _run_group(partner_policy, part_rows, allow_sampling=False)
            gpu_infer_s += time.perf_counter() - t_g0

            # Dispatch actions back to workers IMMEDIATELY
            for wid, payload in replies.items():
                conns[wid].send(("STEP", payload))

        if received_eps < len(todo_eps):
            raise RuntimeError(f"Batched eval incomplete: got {received_eps}/{len(todo_eps)} episodes")

        return {
            "total_gpu_batches": total_gpu_batches,
            "total_gpu_samples": total_gpu_samples,
            "mean_batch_size": round(total_gpu_samples / max(1, total_gpu_batches), 2),
            "gpu_infer_s": round(gpu_infer_s, 3),
            "ipc_wait_s": round(ipc_wait_s, 3),
            "single_legal_skipped": total_single_skipped,
        }
    finally:
        for c in conns:
            try:
                c.send(("STOP",))
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in procs:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)


# ============================================================================
# CLI
# ============================================================================


def cmd_run(args: argparse.Namespace) -> int:
    if args.device == "cpu":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    elif torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vocab_dir = Path(args.vocab_dir)
    n_seats = int(args.seats)
    if not args.student_ckpt:
        raise ValueError("--student-ckpt <path> is required")

    eff_comm = _resolve_bool_switch(bool(args.comm_enabled), args.comm) if n_seats > 1 else False
    eff_wait_req = _resolve_bool_switch(bool(args.enable_wait), args.wait) if n_seats > 1 else False

    panel_path = Path(args.panel) if args.panel else Path(DEFAULT_MP_PANEL_DIR) / f"mp_zeroshot_s{n_seats}_n200.json"
    if not panel_path.is_file():
        raise FileNotFoundError(f"Panel not found: {panel_path}")
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    all_eps: list[dict[str, Any]] = list(panel["episodes"])

    start_idx = max(0, int(args.start_idx))
    end_idx = len(all_eps) if args.limit is None else min(len(all_eps), start_idx + int(args.limit))
    target_eps = all_eps[start_idx:end_idx]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_map = load_completed_jsonl(out_path)
    todo_eps = [ep for ep in target_eps if (int(ep["n_seats"]), str(ep["seed"])) not in done_map]

    sample_temp = float(args.sample_temp)
    vote_sample_temp = None if args.vote_sample_temp is None else float(args.vote_sample_temp)
    if sample_temp < 0.0:
        raise ValueError(f"--sample-temp must be >= 0.0 (got {sample_temp})")
    if vote_sample_temp is not None and vote_sample_temp < 0.0:
        raise ValueError(f"--vote-sample-temp must be >= 0.0 (got {vote_sample_temp})")
    treasure_voted_logit_penalty = float(args.treasure_voted_logit_penalty)
    if treasure_voted_logit_penalty < 0.0:
        raise ValueError(f"--treasure-voted-logit-penalty must be >= 0.0 (got {treasure_voted_logit_penalty})")
    wait_logit_bias_override = None if args.wait_logit_bias is None else float(args.wait_logit_bias)

    use_bf16 = (args.device != "cpu") if args.bf16 is None else bool(args.bf16)

    samp_tag = (
        f"temp={sample_temp:g}" + (f"(vote={vote_sample_temp:g})" if vote_sample_temp is not None else "")
        if (sample_temp > 0.0 or (vote_sample_temp is not None and vote_sample_temp > 0.0))
        else "greedy"
    )
    wb_tag = f" wait_bias_override={wait_logit_bias_override:.4f}" if wait_logit_bias_override is not None else ""
    print(
        f"[eval_mp_batched] ckpt={Path(args.student_ckpt).name} panel={panel_path.name} seats={n_seats} "
        f"A{args.ascension} comm={eff_comm} wait={eff_wait_req}{wb_tag} action={samp_tag} partner={args.partner_mode} "
        f"workers={args.workers}x{args.envs_per_worker} dev={args.device} bf16={use_bf16} packed={args.packed} "
        f"bs={args.target_batch_size}..{args.max_batch_size} slice=[{start_idx}:{end_idx}] "
        f"already_done={len(target_eps) - len(todo_eps)} todo={len(todo_eps)}",
        flush=True,
    )

    t_wall0 = time.perf_counter()
    policy_name_out = str(args.policy)
    ckpt_format_out: str | None = None
    ckpt_stage_out: str | None = None
    eff_wait_out = eff_wait_req
    eff_wait_bias_out: float | None = wait_logit_bias_override
    batch_stats: dict[str, Any] = {}

    if todo_eps:
        main_policy = BatchedStudentPolicy(
            ckpt_path=Path(args.student_ckpt),
            vocab_dir=vocab_dir,
            seat_cond_mode=str(args.seat_cond_mode),
            weights_key=str(args.student_weights),
            use_cycle_ban=(not bool(args.no_student_cycle_ban)),
            comm_enabled=eff_comm,
            enable_wait=eff_wait_req,
            wait_logit_bias=wait_logit_bias_override,
            device=str(args.device),
            bf16=use_bf16,
            use_packed=bool(args.packed),
        )
        policy_name_out = main_policy.policy_name
        ckpt_format_out = main_policy.ckpt_format
        ckpt_stage_out = main_policy.ckpt_stage
        eff_wait_out = bool(eff_wait_req and main_policy.enable_wait) if n_seats > 1 else False
        eff_wait_bias_out = main_policy.effective_wait_logit_bias

        partner_policy: BatchedStudentPolicy | None = None
        if str(args.partner_mode) == "frozen_b2":
            if not args.partner_ckpt:
                raise ValueError("--partner-mode frozen_b2 requires --partner-ckpt <path>")
            partner_policy = BatchedStudentPolicy(
                ckpt_path=Path(args.partner_ckpt),
                vocab_dir=vocab_dir,
                seat_cond_mode=str(args.seat_cond_mode),
                weights_key="auto",
                use_cycle_ban=(not bool(args.no_student_cycle_ban)),
                comm_enabled=False,
                enable_wait=False,
                device=str(args.device),
                bf16=use_bf16,
                use_packed=bool(args.packed),
            )

        batch_stats = run_batched_eval(
            todo_eps,
            main_policy,
            partner_policy=partner_policy,
            partner_mode=str(args.partner_mode),
            n_seats=n_seats,
            ascension=int(args.ascension),
            eff_comm=eff_comm,
            eff_wait=eff_wait_out,
            n_workers=int(args.workers),
            envs_per_worker=int(args.envs_per_worker),
            stagger_sec=float(args.stagger_sec),
            max_host_steps=int(args.max_host_steps),
            rng_seed=int(args.rng_seed),
            host_cmd=str(args.host_cmd),
            vocab_dir=vocab_dir,
            out_path=out_path,
            done_map=done_map,
            target_batch_size=int(args.target_batch_size),
            max_batch_size=int(args.max_batch_size),
            coalesce_ms=float(args.coalesce_ms),
            skip_single_legal=(not bool(args.no_skip_single_legal)),
            sample_temp=sample_temp,
            vote_sample_temp=vote_sample_temp,
            sample_seed=int(args.sample_seed),
            treasure_voted_logit_penalty=treasure_voted_logit_penalty,
            detailed_telemetry=bool(args.detailed_telemetry),
            details_out_path=(
                Path(args.details_out)
                if args.details_out
                else out_path.with_suffix(".details.jsonl.gz")
            )
            if bool(args.detailed_telemetry)
            else None,
        )

    wall_s = time.perf_counter() - t_wall0
    slice_records = [
        done_map[(int(ep["n_seats"]), str(ep["seed"]))]
        for ep in target_eps
        if (int(ep["n_seats"]), str(ep["seed"])) in done_map
    ]
    if slice_records:
        policy_name_out = str(slice_records[0].get("policy", policy_name_out))
        ckpt_format_out = slice_records[0].get("ckpt_format", ckpt_format_out)
        ckpt_stage_out = slice_records[0].get("ckpt_stage", ckpt_stage_out)
        if "enable_wait" in slice_records[0]:
            eff_wait_out = bool(slice_records[0]["enable_wait"])

    summary = summarize_records(slice_records, seat_cond_mode=args.seat_cond_mode)
    summary["policy"] = policy_name_out
    summary["student_ckpt"] = str(args.student_ckpt)
    summary["ckpt_format"] = ckpt_format_out
    summary["ckpt_stage"] = ckpt_stage_out
    summary["comm_enabled"] = eff_comm
    summary["enable_wait"] = eff_wait_out
    summary["wait_logit_bias_override"] = wait_logit_bias_override
    summary["effective_wait_logit_bias"] = eff_wait_bias_out
    summary["sample_temp"] = sample_temp
    summary["vote_sample_temp"] = vote_sample_temp
    summary["sample_seed"] = int(args.sample_seed)
    summary["treasure_voted_logit_penalty"] = treasure_voted_logit_penalty
    summary["partner_mode"] = str(args.partner_mode)
    summary["workers"] = int(args.workers)
    summary["envs_per_worker"] = int(args.envs_per_worker)
    summary["bf16"] = use_bf16
    summary["packed"] = bool(args.packed)
    summary["batched_eval"] = True
    summary["detailed_telemetry"] = bool(args.detailed_telemetry)
    summary["details_out"] = (
        str(Path(args.details_out) if args.details_out else out_path.with_suffix(".details.jsonl.gz"))
        if bool(args.detailed_telemetry)
        else None
    )
    summary["wall_s"] = round(wall_s, 2)
    summary["wall_dec_per_s"] = round(summary["total_host_decisions"] / max(1e-6, wall_s), 2)
    summary["batch_stats"] = batch_stats
    summary["panel"] = str(panel_path)
    summary["n_seats"] = n_seats
    summary["ascension"] = int(args.ascension)
    summary["slice"] = [start_idx, end_idx]

    summary_path = Path(args.summary_out) if args.summary_out else out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[summary] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batched Single-GPU Multiplayer SpireHost Evaluator (M2 Milestone Gate Accelerator)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="Run batched evaluation on a frozen multiplayer panel")
    pr.add_argument("--seats", type=int, required=True, choices=(1, 2, 3, 4))
    pr.add_argument("--policy", type=str, choices=("student", "mp_student"), default="mp_student")
    pr.add_argument("--student-ckpt", type=str, required=True, help="Solo B2, M1, or M2 MultiSeatSpireStudent .pt checkpoint")
    pr.add_argument(
        "--student-weights",
        type=str,
        choices=("auto", "ema", "state_dict", "model", "ema_state_dict", "student_state_dict"),
        default="auto",
    )
    pr.add_argument("--no-student-cycle-ban", action="store_true")
    pr.add_argument("--comm-enabled", "--comm-on", dest="comm_enabled", action="store_true", default=False)
    pr.add_argument("--comm-off", "--no-comm", dest="comm_enabled", action="store_false")
    pr.add_argument("--comm", type=str, choices=("on", "off"), default=None)
    pr.add_argument("--partner-mode", type=str, choices=("self", "frozen_b2", "impatient_no_wait"), default="self")
    pr.add_argument("--partner-ckpt", type=str, default=None)
    pr.add_argument("--enable-wait", "--wait-on", dest="enable_wait", action="store_true", default=False)
    pr.add_argument("--no-wait", "--wait-off", dest="enable_wait", action="store_false")
    pr.add_argument("--wait", type=str, choices=("on", "off"), default=None)
    pr.add_argument(
        "--wait-logit-bias",
        type=float,
        default=None,
        help="Override checkpoint wait_logit_bias after loading (e.g. -4.4058 for calibrated M1 4M with --enable-wait)",
    )
    pr.add_argument(
        "--sample-temp",
        type=float,
        default=0.0,
        help="Sampling temperature T>0 for softmax(z/T) action sampling; 0.0 = greedy (default)",
    )
    pr.add_argument(
        "--vote-sample-temp",
        type=float,
        default=None,
        help="Optional separate sampling temperature on multi-seat MAP/shared EVENT vote screens (reuses is_vote_explore_frame)",
    )
    pr.add_argument(
        "--sample-seed",
        type=int,
        default=20261210,
        help="Fixed base RNG seed for deterministic per-episode action sampling",
    )
    pr.add_argument(
        "--treasure-voted-logit-penalty",
        type=float,
        default=0.0,
        help="Optional soft logit penalty subtracted from already-voted TREASURE_RELIC options (0.0 = off, default)",
    )
    # Parallel SpireHost workers & batched GPU controls
    pr.add_argument("--workers", type=int, default=32, help="Number of CPU SpireHost worker processes")
    pr.add_argument("--envs-per-worker", type=int, default=2, help="SpireHost games per worker (total games = workers * envs_per_worker)")
    pr.add_argument("--target-batch-size", type=int, default=64, help="Target coalesced batch size for GPU inference (32-128)")
    pr.add_argument("--max-batch-size", type=int, default=128, help="Maximum single forward batch size")
    pr.add_argument("--coalesce-ms", type=float, default=2.0, help="Short IPC coalescing window in milliseconds")
    pr.add_argument("--stagger-sec", type=float, default=0.05)
    pr.add_argument("--device", type=str, default="cuda", help="Single main-process inference device (cuda or cpu)")
    pr.add_argument("--bf16", dest="bf16", action="store_true", default=None, help="Force bfloat16 autocast (default: ON on cuda, OFF on cpu)")
    pr.add_argument("--fp32", dest="bf16", action="store_false", help="Force full fp32 inference")
    pr.add_argument("--packed", dest="packed", action="store_true", default=True, help="Use packed Varlen forward (default ON)")
    pr.add_argument("--no-packed", dest="packed", action="store_false", help="Use dense padded forward")
    pr.add_argument("--no-skip-single-legal", action="store_true", help="Send forced 1-action frames to policy too")
    # Panel & episode controls
    pr.add_argument("--panel", type=str, default=None)
    pr.add_argument("--out", type=str, required=True)
    pr.add_argument("--summary-out", type=str, default=None)
    pr.add_argument(
        "--detailed-telemetry",
        action="store_true",
        default=False,
        help="Write gzip-compressed per-episode detailed telemetry sidecar (.details.jsonl.gz) with card rewards, decks, relics, route, rest choices, potions, boss/killer info (default OFF; zero effect on actions)",
    )
    pr.add_argument("--details-out", type=str, default=None, help="Optional explicit path for detailed telemetry sidecar (.jsonl.gz or .jsonl)")
    pr.add_argument("--start-idx", type=int, default=0)
    pr.add_argument("--limit", type=int, default=None)
    pr.add_argument("--ascension", type=int, default=10)
    pr.add_argument("--seat-cond-mode", type=str, choices=("override_sp", "native"), default="override_sp")
    pr.add_argument("--max-host-steps", type=int, default=8000)
    pr.add_argument("--rng-seed", type=int, default=20261207)
    pr.add_argument("--host-cmd", type=str, default=DEFAULT_HOST_CMD)
    pr.add_argument("--vocab-dir", type=str, default=DEFAULT_VOCAB_DIR)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    raise AssertionError(f"unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
