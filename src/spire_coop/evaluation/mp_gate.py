#!/usr/bin/env python3
"""Paired M2 Multiplayer Gate Evaluator & McNemar Report Generator.

Reuses `compare_mp_mcnemar.py` (`exact_mcnemar`, `wilson_ci`) and `eval_mp_zeroshot.py`
to evaluate and compare two multiplayer checkpoints on identical frozen `[2^60, 2^61)`
panels (`mp_zeroshot_s{1,2,3,4}_n200.json`), broken down by:
  - `(n_seats, comm_enabled)` cell (`s1_comm_off`, `s2_comm_on`, `s2_comm_off`, ...)
  - `n_seats` (`s1`, `s2`, `s3`, `s4`)
  - `comm_enabled` (`comm_on`, `comm_off`) + paired `comm_on` vs `comm_off` self-check
  - Multi-seat aggregate (`n_seats >= 2`) & overall aggregate

Enforces hard M2 acceptance / telemetry gates:
  1. Error rate <= 2.0% (`--max-error-rate`, default `0.02`) across ALL evaluated cells.
  2. Strict `(n_seats, comm_enabled, seed)` pairing with identical `lineup` verification.
  3. Exact binomial McNemar two-sided and one-sided (gain / drop) p-values.
  4. Solo (`s1`) non-regression & multi-seat non-regression checks.
  5. Rolling milestone curve (`mp_m2_curve.json` & `mp_m2_curve.md`).

Subcommands:
  - `compare`: Compare existing candidate & baseline JSONL files / directories (0 SpireHost calls).
  - `run`    : Run `eval_mp_zeroshot.py` on candidate (and baseline if not already cached) across
               specified seats & comm modes, then run the paired McNemar gate and emit reports.
"""
from __future__ import annotations

from spire_coop.config import (
    default_coop_panels_dir,
    default_host_cmd,
    default_vocab_path,
)
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")


from spire_coop.evaluation.mcnemar import exact_mcnemar, wilson_ci  # noqa: E402

DEFAULT_HOST_CMD = default_host_cmd()
DEFAULT_VOCAB_DIR = str(default_vocab_path().parent)
DEFAULT_PANEL_DIR = str(default_coop_panels_dir())


def _is_valid(rec: Mapping[str, Any]) -> bool:
    return rec.get("outcome") in ("win", "loss")


def _is_win(rec: Mapping[str, Any]) -> bool:
    return rec.get("outcome") == "win"


def _rec_comm(rec: Mapping[str, Any]) -> bool:
    ns = int(rec.get("n_seats", 1))
    if ns <= 1:
        return False
    return bool(rec.get("comm_enabled", False))


def _cell_key_str(n_seats: int, comm_on: bool) -> str:
    return f"s{int(n_seats)}_comm_{'on' if comm_on else 'off'}"


def collect_jsonl_paths(files: Sequence[Path] | None, directory: Path | None) -> list[Path]:
    out: list[Path] = []
    if files:
        for p in files:
            out.append(Path(p))
    if directory is not None:
        d = Path(directory)
        if not d.is_dir():
            raise FileNotFoundError(f"Directory not found: {d}")
        for p in sorted(d.glob("*.jsonl")):
            out.append(p)
    # Deduplicate preserving order
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in out:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def load_jsonl_by_seat_comm_seed(
    paths: Sequence[Path],
) -> dict[tuple[int, bool, str], dict[str, Any]]:
    """Load `eval_mp_zeroshot.py` JSONL file(s) keyed by `(n_seats, comm_enabled, seed)`."""
    out: dict[tuple[int, bool, str], dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"JSONL not found: {p}")
        for raw in p.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue
            if "n_seats" in rec and "seed" in rec:
                ns = int(rec["n_seats"])
                comm = _rec_comm(rec)
                out[(ns, comm, str(rec["seed"]))] = rec
    return out


def _compute_paired_stats(
    keys: Sequence[tuple[int, bool, str]],
    cand_map: Mapping[tuple[int, bool, str], Mapping[str, Any]],
    base_map: Mapping[tuple[int, bool, str], Mapping[str, Any]],
    cand_subset: Sequence[Mapping[str, Any]],
    base_subset: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    c_total = len(cand_subset)
    b_total = len(base_subset)
    c_err = sum(1 for r in cand_subset if not _is_valid(r))
    b_err = sum(1 for r in base_subset if not _is_valid(r))
    c_waits = [int(r.get("wait_actions", 0)) for r in cand_subset]
    b_waits = [int(r.get("wait_actions", 0)) for r in base_subset]

    n_paired_total = len(keys)
    n_both_valid = 0
    cand_wins = 0
    base_wins = 0
    both_win = 0
    both_loss = 0
    mc_b = 0  # cand win, base loss
    mc_c = 0  # base win, cand loss
    lineup_mismatches = 0

    for k in keys:
        rc = cand_map[k]
        rb = base_map[k]
        if rc.get("lineup") is not None and rb.get("lineup") is not None:
            if list(rc["lineup"]) != list(rb["lineup"]):
                lineup_mismatches += 1
        if not (_is_valid(rc) and _is_valid(rb)):
            continue
        n_both_valid += 1
        cw = _is_win(rc)
        bw = _is_win(rb)
        cand_wins += int(cw)
        base_wins += int(bw)
        if cw and bw:
            both_win += 1
        elif (not cw) and (not bw):
            both_loss += 1
        elif cw and (not bw):
            mc_b += 1
        else:
            mc_c += 1

    if lineup_mismatches > 0:
        raise ValueError(f"Lineup mismatch on {lineup_mismatches} paired episode(s)!")

    mc = exact_mcnemar(mc_b, mc_c)
    c_wr = cand_wins / n_both_valid if n_both_valid > 0 else None
    b_wr = base_wins / n_both_valid if n_both_valid > 0 else None
    delta_pp = 100.0 * (c_wr - b_wr) if (c_wr is not None and b_wr is not None) else None
    c_ci = wilson_ci(cand_wins, n_both_valid)
    b_ci = wilson_ci(base_wins, n_both_valid)
    c_err_rate = c_err / c_total if c_total > 0 else 0.0
    b_err_rate = b_err / b_total if b_total > 0 else 0.0

    # Also report unpaired candidate valid WR (useful when baseline is missing or partial)
    c_valid_all = sum(1 for r in cand_subset if _is_valid(r))
    c_wins_all = sum(1 for r in cand_subset if _is_win(r))
    c_unpaired_wr = c_wins_all / c_valid_all if c_valid_all > 0 else None

    return {
        "cand_total": c_total,
        "cand_errors": c_err,
        "cand_error_rate": round(c_err_rate, 4),
        "cand_unpaired_valid": c_valid_all,
        "cand_unpaired_wr": round(c_unpaired_wr, 4) if c_unpaired_wr is not None else None,
        "cand_mean_wait": round(sum(c_waits) / max(1, len(c_waits)), 2) if c_waits else 0.0,
        "base_total": b_total,
        "base_errors": b_err,
        "base_error_rate": round(b_err_rate, 4),
        "base_mean_wait": round(sum(b_waits) / max(1, len(b_waits)), 2) if b_waits else 0.0,
        "paired_total": n_paired_total,
        "paired_both_valid": n_both_valid,
        "cand_wins": cand_wins,
        "base_wins": base_wins,
        "cand_wr": round(c_wr, 4) if c_wr is not None else None,
        "cand_ci95": [round(c_ci[0], 4), round(c_ci[1], 4)] if n_both_valid else None,
        "base_wr": round(b_wr, 4) if b_wr is not None else None,
        "base_ci95": [round(b_ci[0], 4), round(b_ci[1], 4)] if n_both_valid else None,
        "delta_pp": round(delta_pp, 2) if delta_pp is not None else None,
        "both_win": both_win,
        "both_loss": both_loss,
        "mcnemar_b_cand_only": mc_b,
        "mcnemar_c_base_only": mc_c,
        "mcnemar_p_two_sided": round(mc["p_two_sided"], 6),
        "mcnemar_p_one_sided_gain": round(mc["p_one_sided_gain"], 6),
        "mcnemar_p_one_sided_drop": round(mc["p_one_sided_drop"], 6),
    }


def compute_behavior_telemetry(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate M2 collaboration & behavior telemetry across episode records (Item #9).

    Metrics:
      1. WAIT ratio (`wait_rate_all`, `wait_rate_legal`, `wait_rate_combat`)
      2. Treasure vote collision rate (`treasure_collision_rate`, `treasure_collisions`, `treasure_rounds`)
      3. MEND target teammate HP distribution (`mend_target_hp_mean`, p25/p50/p75, bins)
      4. Potion self vs ally ratio (`potion_self_frac_of_friendly`, `potion_ally_frac_of_friendly`, `potion_self_to_ally_ratio`)
    """
    n_ep = len(records)
    tot_env_dec = sum(int(r.get("env_decisions", 0)) for r in records)
    tot_wait = sum(int(r.get("wait_actions", 0)) for r in records)
    tot_wait_legal = sum(int(r.get("wait_legal_decisions", 0)) for r in records)
    tot_combat_dec = sum(int(r.get("combat_decisions", 0)) for r in records)

    tot_tr_rounds = sum(int(r.get("treasure_rounds", 0)) for r in records)
    tot_tr_coll = sum(int(r.get("treasure_collisions", 0)) for r in records)

    tot_rest_dec = sum(int(r.get("rest_decisions", 0)) for r in records)
    tot_mend = sum(int(r.get("mend_actions", 0)) for r in records)
    mend_hps: list[float] = []
    for r in records:
        for v in r.get("mend_target_hp_ratios", []):
            mend_hps.append(float(v))
    mend_hps.sort()

    def _pct(vals: list[float], q: float) -> float | None:
        if not vals:
            return None
        pos = q * (len(vals) - 1)
        lo = int(pos)
        hi = min(len(vals) - 1, lo + 1)
        frac = pos - lo
        return round(vals[lo] * (1.0 - frac) + vals[hi] * frac, 4)

    mend_bins = {
        "<30%": sum(1 for x in mend_hps if x < 0.30),
        "30-50%": sum(1 for x in mend_hps if 0.30 <= x < 0.50),
        "50-75%": sum(1 for x in mend_hps if 0.50 <= x < 0.75),
        ">=75%": sum(1 for x in mend_hps if x >= 0.75),
    }

    pot_self = sum(int(r.get("potion_self_uses", 0)) for r in records)
    pot_ally = sum(int(r.get("potion_ally_uses", 0)) for r in records)
    pot_enemy = sum(int(r.get("potion_enemy_uses", 0)) for r in records)
    pot_friendly = pot_self + pot_ally

    # 6 collaboration metrics (ANALYSIS_mp_coop_buffs_debuffs_20261209.md §4.3)
    pre_vuln_bef = sum(int(r.get("pre_vuln_tm_attacks_before", 0)) for r in records)
    pre_vuln_aft = sum(int(r.get("pre_vuln_tm_attacks_after", 0)) for r in records)
    vuln_ev = sum(int(r.get("vuln_events", 0)) for r in records)
    vuln_foll = sum(int(r.get("vuln_events_with_followup", 0)) for r in records)
    vo_opps = sum(int(r.get("vuln_order_opps", 0)) for r in records)
    vo_yields = sum(int(r.get("vuln_order_yields", 0)) for r in records)
    vo_waits = sum(int(r.get("vuln_order_waits", 0)) for r in records)
    vo_preempt = sum(int(r.get("vuln_order_preempt_atks", 0)) for r in records)
    fv_opps = sum(int(r.get("fresh_vuln_opps", 0)) for r in records)
    fv_plays = sum(int(r.get("fresh_vuln_plays", 0)) for r in records)
    fv_psum = sum(float(r.get("fresh_vuln_prob_sum", 0.0)) for r in records)
    fw_opps = sum(int(r.get("fresh_weak_opps", 0)) for r in records)
    fw_plays = sum(int(r.get("fresh_weak_plays", 0)) for r in records)
    fw_psum = sum(float(r.get("fresh_weak_prob_sum", 0.0)) for r in records)
    tb_checks = sum(int(r.get("team_buff_tgt_checks", 0)) for r in records)
    tb_valid = sum(int(r.get("team_buff_tgt_valid", 0)) for r in records)
    ally_spreads: list[float] = []
    for r in records:
        for v in r.get("ally_target_prob_spreads", []):
            ally_spreads.append(float(v))
    ally_spreads.sort()
    wait_foll = sum(int(r.get("wait_followed_steps", 0)) for r in records)
    wait_prod = sum(int(r.get("wait_productive_steps", 0)) for r in records)

    return {
        "n_episodes": n_ep,
        "wait_actions": tot_wait,
        "wait_legal_decisions": tot_wait_legal,
        "combat_decisions": tot_combat_dec,
        "env_decisions": tot_env_dec,
        "wait_rate_all": round(tot_wait / max(1, tot_env_dec), 5) if tot_env_dec > 0 else 0.0,
        "wait_rate_legal": round(tot_wait / max(1, tot_wait_legal), 5) if tot_wait_legal > 0 else 0.0,
        "wait_rate_combat": round(tot_wait / max(1, tot_combat_dec), 5) if tot_combat_dec > 0 else 0.0,
        "treasure_rounds": tot_tr_rounds,
        "treasure_collisions": tot_tr_coll,
        "treasure_collision_rate": round(tot_tr_coll / tot_tr_rounds, 4) if tot_tr_rounds > 0 else None,
        "rest_decisions": tot_rest_dec,
        "mend_actions": tot_mend,
        "mend_rate_on_rest": round(tot_mend / tot_rest_dec, 4) if tot_rest_dec > 0 else None,
        "mend_target_hp_count": len(mend_hps),
        "mend_target_hp_mean": round(sum(mend_hps) / len(mend_hps), 4) if mend_hps else None,
        "mend_target_hp_p25": _pct(mend_hps, 0.25),
        "mend_target_hp_p50": _pct(mend_hps, 0.50),
        "mend_target_hp_p75": _pct(mend_hps, 0.75),
        "mend_target_hp_bins": mend_bins,
        "potion_self_uses": pot_self,
        "potion_ally_uses": pot_ally,
        "potion_enemy_uses": pot_enemy,
        "potion_self_frac_of_friendly": round(pot_self / pot_friendly, 4) if pot_friendly > 0 else None,
        "potion_ally_frac_of_friendly": round(pot_ally / pot_friendly, 4) if pot_friendly > 0 else None,
        "potion_self_to_ally_ratio": round(pot_self / pot_ally, 4) if pot_ally > 0 else None,
        # 6 collaboration metrics (ANALYSIS §4.3)
        "pre_vuln_tm_attacks_before": pre_vuln_bef,
        "pre_vuln_tm_attacks_after": pre_vuln_aft,
        "pre_vuln_attack_waste_rate": (
            round(pre_vuln_bef / (pre_vuln_bef + pre_vuln_aft), 4) if (pre_vuln_bef + pre_vuln_aft) > 0 else None
        ),
        "vuln_same_turn_followup_rate": round(vuln_foll / vuln_ev, 4) if vuln_ev > 0 else None,
        "vuln_order_opps": vo_opps,
        "vuln_order_yield_rate": round(vo_yields / vo_opps, 4) if vo_opps > 0 else None,
        "vuln_order_wait_rate": round(vo_waits / vo_opps, 4) if vo_opps > 0 else None,
        "vuln_order_preempt_atk_rate": round(vo_preempt / vo_opps, 4) if vo_opps > 0 else None,
        "fresh_vuln_opps": fv_opps,
        "fresh_vuln_play_rate": round(fv_plays / fv_opps, 4) if fv_opps > 0 else None,
        "fresh_vuln_prob_mean": round(fv_psum / fv_opps, 4) if fv_opps > 0 else None,
        "fresh_weak_opps": fw_opps,
        "fresh_weak_play_rate": round(fw_plays / fw_opps, 4) if fw_opps > 0 else None,
        "fresh_weak_prob_mean": round(fw_psum / fw_opps, 4) if fw_opps > 0 else None,
        "team_buff_tgt_checks": tb_checks,
        "team_buff_target_valid_rate": round(tb_valid / tb_checks, 4) if tb_checks > 0 else None,
        "ally_target_prob_spread_count": len(ally_spreads),
        "ally_target_prob_spread_med": _pct(ally_spreads, 0.50),
        "wait_followed_steps": wait_foll,
        "wait_productive_steps": wait_prod,
        "wait_productive_rate": round(wait_prod / wait_foll, 4) if wait_foll > 0 else None,
    }


def evaluate_zsc_partner_records(
    records: Sequence[Mapping[str, Any]],
    *,
    partner_mode: str,
    label_cand: str = "candidate",
    self_play_wr: float | None = None,
) -> dict[str, Any]:
    """Summarize Zero-Shot Coordination (`frozen_b2`) or `impatient_no_wait` partner evaluation records."""
    n_total = len(records)
    n_valid = sum(1 for r in records if _is_valid(r))
    wins = sum(1 for r in records if _is_win(r))
    errors = n_total - n_valid
    wr = wins / n_valid if n_valid > 0 else None
    ci = wilson_ci(wins, n_valid)
    delta_vs_self_pp = (
        round(100.0 * (wr - float(self_play_wr)), 2) if (wr is not None and self_play_wr is not None) else None
    )

    by_seat: dict[str, Any] = {}
    for ns in sorted({int(r.get("n_seats", 2)) for r in records}):
        sub = [r for r in records if int(r.get("n_seats", 2)) == ns]
        nv = sum(1 for r in sub if _is_valid(r))
        nw = sum(1 for r in sub if _is_win(r))
        sc = wilson_ci(nw, nv)
        by_seat[f"s{ns}"] = {
            "n_seats": ns,
            "n_total": len(sub),
            "n_valid": nv,
            "wins": nw,
            "error_rate": round((len(sub) - nv) / max(1, len(sub)), 4),
            "win_rate": round(nw / nv, 4) if nv > 0 else None,
            "ci95": [round(sc[0], 4), round(sc[1], 4)] if nv > 0 else None,
            "behavior": compute_behavior_telemetry(sub),
        }

    return {
        "partner_mode": str(partner_mode),
        "label_cand": str(label_cand),
        "n_total": n_total,
        "n_valid": n_valid,
        "wins": wins,
        "errors": errors,
        "error_rate": round(errors / max(1, n_total), 4) if n_total > 0 else 0.0,
        "win_rate": round(wr, 4) if wr is not None else None,
        "delta_vs_self_pp": delta_vs_self_pp,
        "ci95": [round(ci[0], 4), round(ci[1], 4)] if n_valid > 0 else None,
        "by_seat": by_seat,
        "behavior": compute_behavior_telemetry(records),
    }


def _compute_comm_self_comparison(
    cand_map: Mapping[tuple[int, bool, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Paired McNemar comparing candidate `comm_on` vs candidate `comm_off` on shared multi-seat seeds."""
    on_map = {(ns, seed): rec for (ns, comm, seed), rec in cand_map.items() if ns > 1 and comm}
    off_map = {(ns, seed): rec for (ns, comm, seed), rec in cand_map.items() if ns > 1 and not comm}
    common = sorted(set(on_map.keys()) & set(off_map.keys()))

    by_seat: dict[str, Any] = {}
    tot_valid = 0
    tot_on_w = 0
    tot_off_w = 0
    tot_b = 0
    tot_c = 0

    for ns in sorted({k[0] for k in common}):
        ns_keys = [k for k in common if k[0] == ns]
        nv = 0
        on_w = 0
        off_w = 0
        b = 0  # comm_on win, comm_off loss
        c = 0  # comm_off win, comm_on loss
        for k in ns_keys:
            ron = on_map[k]
            roff = off_map[k]
            if not (_is_valid(ron) and _is_valid(roff)):
                continue
            nv += 1
            ow = _is_win(ron)
            fw = _is_win(roff)
            on_w += int(ow)
            off_w += int(fw)
            if ow and not fw:
                b += 1
            elif fw and not ow:
                c += 1
        mc = exact_mcnemar(b, c)
        wr_on = on_w / nv if nv else None
        wr_off = off_w / nv if nv else None
        d_pp = 100.0 * (wr_on - wr_off) if (wr_on is not None and wr_off is not None) else None
        by_seat[f"s{ns}"] = {
            "n_seats": ns,
            "paired_both_valid": nv,
            "comm_on_wr": round(wr_on, 4) if wr_on is not None else None,
            "comm_off_wr": round(wr_off, 4) if wr_off is not None else None,
            "delta_on_minus_off_pp": round(d_pp, 2) if d_pp is not None else None,
            "mcnemar_b_on_only": b,
            "mcnemar_c_off_only": c,
            "mcnemar_p_two_sided": round(mc["p_two_sided"], 6),
            "mcnemar_p_one_sided_gain": round(mc["p_one_sided_gain"], 6),
            "mcnemar_p_one_sided_drop": round(mc["p_one_sided_drop"], 6),
        }
        tot_valid += nv
        tot_on_w += on_w
        tot_off_w += off_w
        tot_b += b
        tot_c += c

    mc_all = exact_mcnemar(tot_b, tot_c)
    wr_on_all = tot_on_w / tot_valid if tot_valid else None
    wr_off_all = tot_off_w / tot_valid if tot_valid else None
    d_all = 100.0 * (wr_on_all - wr_off_all) if (wr_on_all is not None and wr_off_all is not None) else None
    return {
        "by_seat": by_seat,
        "overall": {
            "paired_both_valid": tot_valid,
            "comm_on_wr": round(wr_on_all, 4) if wr_on_all is not None else None,
            "comm_off_wr": round(wr_off_all, 4) if wr_off_all is not None else None,
            "delta_on_minus_off_pp": round(d_all, 2) if d_all is not None else None,
            "mcnemar_b_on_only": tot_b,
            "mcnemar_c_off_only": tot_c,
            "mcnemar_p_two_sided": round(mc_all["p_two_sided"], 6),
            "mcnemar_p_one_sided_gain": round(mc_all["p_one_sided_gain"], 6),
            "mcnemar_p_one_sided_drop": round(mc_all["p_one_sided_drop"], 6),
        },
    }


def evaluate_m2_paired_gate(
    cand_map: Mapping[tuple[int, bool, str], Mapping[str, Any]],
    base_map: Mapping[tuple[int, bool, str], Mapping[str, Any]],
    *,
    label_cand: str = "candidate",
    label_base: str = "baseline",
    max_error_rate: float = 0.02,
    max_s1_drop_pp: float = 2.0,
    max_mp_drop_pp: float = 3.5,
    mcnemar_alpha: float = 0.05,
    min_gain_pp: float = 0.0,
    require_gain: bool = False,
) -> dict[str, Any]:
    """Run paired McNemar analysis grouped by `(n_seats, comm)`, `n_seats`, `comm`, and evaluate M2 gates."""
    common_keys = sorted(set(cand_map.keys()) & set(base_map.keys()))
    all_keys = set(cand_map.keys()) | set(base_map.keys())
    cells_present = sorted({(k[0], k[1]) for k in all_keys})
    seats_present = sorted({k[0] for k in all_keys})
    comms_present = sorted({k[1] for k in all_keys}, reverse=True)  # True (comm_on) first, then False

    # 1. Per (n_seats, comm_enabled) cell
    per_seat_comm: dict[str, Any] = {}
    for ns, comm in cells_present:
        c_sub = [v for (s, cm, _), v in cand_map.items() if s == ns and cm == comm]
        b_sub = [v for (s, cm, _), v in base_map.items() if s == ns and cm == comm]
        k_sub = [k for k in common_keys if k[0] == ns and k[1] == comm]
        st = _compute_paired_stats(k_sub, cand_map, base_map, c_sub, b_sub)
        st["n_seats"] = ns
        st["comm_enabled"] = comm
        per_seat_comm[_cell_key_str(ns, comm)] = st

    # 2. Aggregated by n_seats
    per_seat: dict[str, Any] = {}
    for ns in seats_present:
        c_sub = [v for (s, _, _), v in cand_map.items() if s == ns]
        b_sub = [v for (s, _, _), v in base_map.items() if s == ns]
        k_sub = [k for k in common_keys if k[0] == ns]
        st = _compute_paired_stats(k_sub, cand_map, base_map, c_sub, b_sub)
        st["n_seats"] = ns
        per_seat[f"s{ns}"] = st

    # 3. Aggregated by comm_enabled (multi-seat and all)
    per_comm: dict[str, Any] = {}
    for comm in comms_present:
        tag = "comm_on" if comm else "comm_off"
        c_sub = [v for (_, cm, _), v in cand_map.items() if cm == comm]
        b_sub = [v for (_, cm, _), v in base_map.items() if cm == comm]
        k_sub = [k for k in common_keys if k[1] == comm]
        st = _compute_paired_stats(k_sub, cand_map, base_map, c_sub, b_sub)
        st["comm_enabled"] = comm
        per_comm[tag] = st

    # 4. Multi-seat aggregate (n_seats >= 2) & overall aggregate
    mp_c = [v for (s, _, _), v in cand_map.items() if s >= 2]
    mp_b = [v for (s, _, _), v in base_map.items() if s >= 2]
    mp_k = [k for k in common_keys if k[0] >= 2]
    multiseat_paired = _compute_paired_stats(mp_k, cand_map, base_map, mp_c, mp_b)

    overall_paired = _compute_paired_stats(
        common_keys,
        cand_map,
        base_map,
        list(cand_map.values()),
        list(base_map.values()),
    )

    # 5. Candidate internal comm_on vs comm_off paired McNemar
    comm_self = _compute_comm_self_comparison(cand_map)

    # 6. Gate checks
    gates: dict[str, Any] = {}

    # Gate 1: Error rate <= max_error_rate (default 2%) on ALL evaluated cells and overall
    per_cell_err = {
        ck: float(v["cand_error_rate"])
        for ck, v in per_seat_comm.items()
        if int(v["cand_total"]) > 0
    }
    err_cells_ok = all(r <= float(max_error_rate) + 1e-12 for r in per_cell_err.values())
    err_overall_ok = float(overall_paired["cand_error_rate"]) <= float(max_error_rate) + 1e-12
    gates["error_rate_le_2pct"] = {
        "passed": bool(err_cells_ok and err_overall_ok),
        "max_allowed": float(max_error_rate),
        "overall_cand_error_rate": float(overall_paired["cand_error_rate"]),
        "per_cell_cand_error_rate": per_cell_err,
        "rule": f"cand_error_rate <= {100*max_error_rate:.1f}% on all (seat, comm) cells and overall",
    }

    # Gate 2: s1 non-regression (if paired s1 data exists)
    if "s1" in per_seat and per_seat["s1"]["delta_pp"] is not None:
        d1 = float(per_seat["s1"]["delta_pp"])
        p1_drop = float(per_seat["s1"]["mcnemar_p_one_sided_drop"])
        gates["s1_non_regression"] = {
            "passed": d1 >= -float(max_s1_drop_pp),
            "delta_pp": d1,
            "p_one_sided_drop": p1_drop,
            "rule": f"s1 delta_pp >= -{max_s1_drop_pp:.1f} pp",
        }

    # Gate 3: Multi-seat non-regression (no (seat>=2, comm) cell drops > max_mp_drop_pp with p_drop < alpha)
    mp_regressions: list[dict[str, Any]] = []
    for ck, v in per_seat_comm.items():
        if int(v["n_seats"]) < 2 or v["delta_pp"] is None:
            continue
        ds = float(v["delta_pp"])
        pd = float(v["mcnemar_p_one_sided_drop"])
        if ds < -float(max_mp_drop_pp) and pd < float(mcnemar_alpha):
            mp_regressions.append({"cell": ck, "delta_pp": ds, "p_one_sided_drop": pd})
    gates["multiseat_non_regression"] = {
        "passed": len(mp_regressions) == 0,
        "regressions": mp_regressions,
        "rule": f"No (seat>=2, comm) cell with delta_pp < -{max_mp_drop_pp:.1f} pp AND McNemar p_drop < {mcnemar_alpha}",
    }

    # Gate 4: Comm health (comm_on should not significantly degrade vs comm_off on candidate)
    cs_ov = comm_self["overall"]
    if cs_ov["paired_both_valid"] > 0 and cs_ov["delta_on_minus_off_pp"] is not None:
        d_comm = float(cs_ov["delta_on_minus_off_pp"])
        p_comm_drop = float(cs_ov["mcnemar_p_one_sided_drop"])
        comm_ok = not (d_comm < -3.0 and p_comm_drop < float(mcnemar_alpha))
        gates["comm_health"] = {
            "passed": comm_ok,
            "delta_on_minus_off_pp": d_comm,
            "p_one_sided_drop": p_comm_drop,
            "rule": "comm_on must not significantly underperform comm_off (delta < -3.0 pp & p_drop < 0.05)",
        }

    # Gate 5: Optional positive gain check on multi-seat paired aggregate
    if multiseat_paired["delta_pp"] is not None:
        d_mp = float(multiseat_paired["delta_pp"])
        p_mp_gain = float(multiseat_paired["mcnemar_p_one_sided_gain"])
        gain_met = (d_mp >= float(min_gain_pp)) and (p_mp_gain < float(mcnemar_alpha) if require_gain else True)
        gates["multiseat_gain"] = {
            "passed": bool(gain_met),
            "enforced": bool(require_gain),
            "delta_pp": d_mp,
            "p_one_sided_gain": p_mp_gain,
            "rule": f"multiseat delta_pp >= +{min_gain_pp:.1f} pp"
            + (f" AND p_one_sided_gain < {mcnemar_alpha}" if require_gain else " (informational)"),
        }

    required_gate_keys = [
        k for k in ("error_rate_le_2pct", "s1_non_regression", "multiseat_non_regression", "comm_health")
        if k in gates
    ]
    if require_gain and "multiseat_gain" in gates:
        required_gate_keys.append("multiseat_gain")

    gate_passed = all(bool(gates[k]["passed"]) for k in required_gate_keys)
    gates["gate_passed"] = gate_passed
    gates["required_gates"] = required_gate_keys

    return {
        "label_cand": label_cand,
        "label_base": label_base,
        "per_seat_comm": per_seat_comm,
        "per_seat": per_seat,
        "per_comm": per_comm,
        "multiseat_paired": multiseat_paired,
        "overall_paired": overall_paired,
        "cand_comm_on_vs_off": comm_self,
        "cand_behavior_telemetry": compute_behavior_telemetry(mp_c if mp_c else list(cand_map.values())),
        "base_behavior_telemetry": compute_behavior_telemetry(mp_b if mp_b else list(base_map.values())),
        "gates": gates,
    }


def _fmt_pct(v: float | None) -> str:
    return f"{100.0 * v:.1f}%" if v is not None else "N/A"


def _fmt_delta(v: float | None) -> str:
    return f"{v:+.2f}" if v is not None else "N/A"


def format_gate_markdown(rep: Mapping[str, Any]) -> str:
    lc = rep["label_cand"]
    lb = rep["label_base"]
    lines = [
        f"# Multiplayer Paired Gate Report: `{lc}` vs `{lb}`",
        "",
        "## 1. Per `(Seats, Comm)` Breakdown",
        "",
        f"| Cell | Paired Valid | {lb} WR | {lc} WR | Delta (pp) | b/c | p(2-sided) | p(gain) | p(drop) | {lc} Err | {lc} Wait |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ck, v in rep["per_seat_comm"].items():
        lines.append(
            f"| {ck} | {v['paired_both_valid']}/{v['paired_total']} | {_fmt_pct(v['base_wr'])} | "
            f"{_fmt_pct(v['cand_wr'])} | {_fmt_delta(v['delta_pp'])} | "
            f"{v['mcnemar_b_cand_only']}/{v['mcnemar_c_base_only']} | {v['mcnemar_p_two_sided']:.4g} | "
            f"{v['mcnemar_p_one_sided_gain']:.4g} | {v['mcnemar_p_one_sided_drop']:.4g} | "
            f"{100.0 * v['cand_error_rate']:.1f}% | {v['cand_mean_wait']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Per Seat-Count Summary",
        "",
        f"| Seats | Paired Valid | {lb} WR | {lc} WR | Delta (pp) | b/c | p(2-sided) | p(gain) | {lc} Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sk, v in rep["per_seat"].items():
        lines.append(
            f"| {sk} | {v['paired_both_valid']}/{v['paired_total']} | {_fmt_pct(v['base_wr'])} | "
            f"{_fmt_pct(v['cand_wr'])} | {_fmt_delta(v['delta_pp'])} | "
            f"{v['mcnemar_b_cand_only']}/{v['mcnemar_c_base_only']} | {v['mcnemar_p_two_sided']:.4g} | "
            f"{v['mcnemar_p_one_sided_gain']:.4g} | {100.0 * v['cand_error_rate']:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. Per Comm-Mode Summary",
        "",
        f"| Comm | Paired Valid | {lb} WR | {lc} WR | Delta (pp) | b/c | p(2-sided) | p(gain) | {lc} Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cmk, v in rep["per_comm"].items():
        lines.append(
            f"| {cmk} | {v['paired_both_valid']}/{v['paired_total']} | {_fmt_pct(v['base_wr'])} | "
            f"{_fmt_pct(v['cand_wr'])} | {_fmt_delta(v['delta_pp'])} | "
            f"{v['mcnemar_b_cand_only']}/{v['mcnemar_c_base_only']} | {v['mcnemar_p_two_sided']:.4g} | "
            f"{v['mcnemar_p_one_sided_gain']:.4g} | {100.0 * v['cand_error_rate']:.1f}% |"
        )

    mp = rep["multiseat_paired"]
    ov = rep["overall_paired"]
    lines.extend([
        "",
        "## 4. Aggregate Paired Summary",
        "",
        f"| Scope | Paired Valid | {lb} WR | {lc} WR | Delta (pp) | b/c | p(2-sided) | p(gain) | {lc} Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Multi-Seat (s2-s4)** | **{mp['paired_both_valid']}** | **{_fmt_pct(mp['base_wr'])}** | "
        f"**{_fmt_pct(mp['cand_wr'])}** | **{_fmt_delta(mp['delta_pp'])}** | "
        f"**{mp['mcnemar_b_cand_only']}/{mp['mcnemar_c_base_only']}** | "
        f"**{mp['mcnemar_p_two_sided']:.4g}** | **{mp['mcnemar_p_one_sided_gain']:.4g}** | "
        f"**{100.0 * mp['cand_error_rate']:.1f}%** |",
        f"| **ALL (s1-s4)** | **{ov['paired_both_valid']}** | **{_fmt_pct(ov['base_wr'])}** | "
        f"**{_fmt_pct(ov['cand_wr'])}** | **{_fmt_delta(ov['delta_pp'])}** | "
        f"**{ov['mcnemar_b_cand_only']}/{ov['mcnemar_c_base_only']}** | "
        f"**{ov['mcnemar_p_two_sided']:.4g}** | **{ov['mcnemar_p_one_sided_gain']:.4g}** | "
        f"**{100.0 * ov['cand_error_rate']:.1f}%** |",
    ])

    cs = rep.get("cand_comm_on_vs_off", {})
    if cs.get("overall", {}).get("paired_both_valid", 0) > 0:
        lines.extend([
            "",
            f"## 5. Candidate `{lc}` Internal Paired `comm_on` vs `comm_off`",
            "",
            "| Seats | Paired Valid | comm_off WR | comm_on WR | Delta (on-off pp) | on/off only | p(2-sided) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for sk, v in cs["by_seat"].items():
            lines.append(
                f"| {sk} | {v['paired_both_valid']} | {_fmt_pct(v['comm_off_wr'])} | "
                f"{_fmt_pct(v['comm_on_wr'])} | {_fmt_delta(v['delta_on_minus_off_pp'])} | "
                f"{v['mcnemar_b_on_only']}/{v['mcnemar_c_off_only']} | {v['mcnemar_p_two_sided']:.4g} |"
            )
        cov = cs["overall"]
        lines.append(
            f"| **ALL MP** | **{cov['paired_both_valid']}** | **{_fmt_pct(cov['comm_off_wr'])}** | "
            f"**{_fmt_pct(cov['comm_on_wr'])}** | **{_fmt_delta(cov['delta_on_minus_off_pp'])}** | "
            f"**{cov['mcnemar_b_on_only']}/{cov['mcnemar_c_off_only']}** | **{cov['mcnemar_p_two_sided']:.4g}** |"
        )

    # 6. Collaboration & Behavior Telemetry (Item #9)
    cb = rep.get("cand_behavior_telemetry")
    bb = rep.get("base_behavior_telemetry")
    if isinstance(cb, Mapping):
        lines.extend([
            "",
            "## 6. Collaboration & Behavior Telemetry (Multi-Seat)",
            "",
            f"| Metric | {lb} | {lc} |",
            "|---|---:|---:|",
        ])

        def _bt(d: Mapping[str, Any] | None, k: str, pct: bool = False) -> str:
            if not isinstance(d, Mapping) or d.get(k) is None:
                return "N/A"
            v = float(d[k])
            return f"{100.0 * v:.2f}%" if pct else f"{v:.3f}"

        lines.append(f"| WAIT rate (of legal) | {_bt(bb, 'wait_rate_legal', True)} | {_bt(cb, 'wait_rate_legal', True)} |")
        lines.append(f"| WAIT rate (of all steps) | {_bt(bb, 'wait_rate_all', True)} | {_bt(cb, 'wait_rate_all', True)} |")
        lines.append(
            f"| Treasure vote collision rate | {_bt(bb, 'treasure_collision_rate', True)} | "
            f"{_bt(cb, 'treasure_collision_rate', True)} |"
        )
        lines.append(
            f"| MEND rate (on REST) | {_bt(bb, 'mend_rate_on_rest', True)} | {_bt(cb, 'mend_rate_on_rest', True)} |"
        )
        lines.append(
            f"| MEND target HP mean / p50 | {_bt(bb, 'mend_target_hp_mean', True)} / {_bt(bb, 'mend_target_hp_p50', True)} | "
            f"{_bt(cb, 'mend_target_hp_mean', True)} / {_bt(cb, 'mend_target_hp_p50', True)} |"
        )
        lines.append(
            f"| Potion self / ally share (friendly) | {_bt(bb, 'potion_self_frac_of_friendly', True)} / {_bt(bb, 'potion_ally_frac_of_friendly', True)} | "
            f"{_bt(cb, 'potion_self_frac_of_friendly', True)} / {_bt(cb, 'potion_ally_frac_of_friendly', True)} |"
        )
        lines.append(
            f"| Pre-Vuln attack waste rate | {_bt(bb, 'pre_vuln_attack_waste_rate', True)} | {_bt(cb, 'pre_vuln_attack_waste_rate', True)} |"
        )
        lines.append(
            f"| Vuln-order yield rate | {_bt(bb, 'vuln_order_yield_rate', True)} | {_bt(cb, 'vuln_order_yield_rate', True)} |"
        )
        lines.append(
            f"| Fresh Vuln / Weak play rate | {_bt(bb, 'fresh_vuln_play_rate', True)} / {_bt(bb, 'fresh_weak_play_rate', True)} | "
            f"{_bt(cb, 'fresh_vuln_play_rate', True)} / {_bt(cb, 'fresh_weak_play_rate', True)} |"
        )
        lines.append(
            f"| Team-buff target valid rate | {_bt(bb, 'team_buff_target_valid_rate', True)} | {_bt(cb, 'team_buff_target_valid_rate', True)} |"
        )
        lines.append(
            f"| Ally target prob spread (median) | {_bt(bb, 'ally_target_prob_spread_med', False)} | {_bt(cb, 'ally_target_prob_spread_med', False)} |"
        )
        lines.append(
            f"| WAIT productive rate | {_bt(bb, 'wait_productive_rate', True)} | {_bt(cb, 'wait_productive_rate', True)} |"
        )

    # 7. Zero-Shot Coordination (ZSC: frozen B2) & Impatient Partner Eval
    zsc = rep.get("zsc_eval")
    if isinstance(zsc, Mapping) and zsc:
        lines.extend([
            "",
            "## 7. Partner Generalization (ZSC `frozen_b2` & `impatient_no_wait`)",
            "",
            "| Partner Mode | Valid/Total | WR | Delta vs Self (pp) | 95% CI | Err | WAIT (legal) | WAIT Prod | Pre-Vuln Waste |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|",
        ])
        for pmode, pv in zsc.items():
            beh = pv.get("behavior", {})
            ci = pv.get("ci95")
            ci_s = f"[{100*ci[0]:.1f}%, {100*ci[1]:.1f}%]" if ci else "N/A"
            wp = beh.get("wait_productive_rate")
            pvw = beh.get("pre_vuln_attack_waste_rate")
            lines.append(
                f"| {pmode} | {pv['n_valid']}/{pv['n_total']} | {_fmt_pct(pv['win_rate'])} | "
                f"{_fmt_delta(pv.get('delta_vs_self_pp'))} | {ci_s} | "
                f"{100.0 * pv['error_rate']:.1f}% | {100.0 * float(beh.get('wait_rate_legal', 0.0)):.2f}% | "
                f"{_fmt_pct(wp)} | {_fmt_pct(pvw)} |"
            )

    g = rep["gates"]
    verdict = "PASS" if g["gate_passed"] else "FAIL"
    lines.extend([
        "",
        f"## Gate Verdict: **{verdict}**",
        "",
    ])
    for gk in ("error_rate_le_2pct", "s1_non_regression", "multiseat_non_regression", "comm_health", "multiseat_gain"):
        if gk in g:
            status = "PASS" if g[gk]["passed"] else "FAIL"
            lines.append(f"- `{gk}`: **{status}** — {g[gk]['rule']}")
    return "\n".join(lines) + "\n"


def rebuild_m2_curve(eval_dir: Path) -> None:
    """Aggregate all completed `gate_*.json` files in `eval_dir` into `mp_m2_curve.json` and `mp_m2_curve.md`."""
    rows: list[dict[str, Any]] = []
    for p in sorted(eval_dir.glob("gate_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append(d)
    rows.sort(key=lambda r: (float(r.get("milestone_m", -1.0)), str(r.get("tag", ""))))

    (eval_dir / "mp_m2_curve.json").write_text(
        json.dumps({"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "milestones": rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    md = [
        "# M2 Multiplayer CTDE PPO Milestone Gate Curve",
        "",
        "| Tag | Gate | MP Paired WR (Delta) | s1 | s2 | s3 | s4 | comm_on | comm_off | Max Err |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt_cell(d: Mapping[str, Any] | None) -> str:
        if not d:
            return "-"
        wr = d.get("cand_wr")
        if wr is None:
            wr = d.get("cand_unpaired_wr")
        if wr is None:
            return "-"
        s = f"{100.0 * float(wr):.1f}%"
        if d.get("delta_pp") is not None:
            s += f" ({float(d['delta_pp']):+.1f})"
        return s

    for r in rows:
        g = r.get("gates", {})
        verdict = "PASS" if g.get("gate_passed") else "FAIL"
        ps = r.get("per_seat", {})
        pc = r.get("per_comm", {})
        per_err = g.get("error_rate_le_2pct", {}).get("per_cell_cand_error_rate", {})
        max_err = max(per_err.values()) if per_err else float(r.get("overall_paired", {}).get("cand_error_rate", 0.0))
        md.append(
            f"| {r.get('tag', r.get('label_cand', '-'))} | {verdict} | "
            f"{_fmt_cell(r.get('multiseat_paired'))} | "
            f"{_fmt_cell(ps.get('s1'))} | {_fmt_cell(ps.get('s2'))} | "
            f"{_fmt_cell(ps.get('s3'))} | {_fmt_cell(ps.get('s4'))} | "
            f"{_fmt_cell(pc.get('comm_on'))} | {_fmt_cell(pc.get('comm_off'))} | "
            f"{100.0 * max_err:.1f}% |"
        )
    (eval_dir / "mp_m2_curve.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _run_eval_grid(
    *,
    ckpt: Path,
    out_dir: Path,
    tag_prefix: str,
    seats: Sequence[int],
    comm_modes: Sequence[str],
    enable_wait: bool,
    student_weights: str,
    seat_cond_mode: str,
    workers: int,
    stagger_sec: float,
    device: str,
    ascension: int,
    limit: int | None,
    start_idx: int,
    max_host_steps: int,
    host_cmd: str,
    vocab_dir: str,
    panel_dir: str,
    partner_mode: str = "self",
    partner_ckpt: Path | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_paths: list[Path] = []
    env = {
        **os.environ,
        "WANDB_MODE": "disabled",
        "WANDB_DISABLED": "true",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }

    for ns in seats:
        ns_int = int(ns)
        # 1-seat solo has no teammates, so only comm=off applies
        modes = ["off"] if ns_int == 1 else list(comm_modes)
        panel_path = Path(panel_dir) / f"mp_zeroshot_s{ns_int}_n200.json"
        if not panel_path.is_file():
            raise FileNotFoundError(f"Frozen panel missing: {panel_path}")
        for cm in modes:
            out_jsonl = out_dir / f"{tag_prefix}_s{ns_int}_comm_{cm}.jsonl"
            out_summary = out_dir / f"{tag_prefix}_s{ns_int}_comm_{cm}.summary.json"
            cmd = [
                sys.executable,
                "-u",
                "-m", "spire_coop.evaluation.mp_zeroshot",
                "run",
                "--seats", str(ns_int),
                "--policy", "mp_student",
                "--student-ckpt", str(ckpt),
                "--student-weights", str(student_weights),
                "--comm", cm,
                "--wait", ("on" if (enable_wait and ns_int > 1) else "off"),
                "--workers", str(int(workers)),
                "--stagger-sec", str(float(stagger_sec)),
                "--device", str(device),
                "--panel", str(panel_path),
                "--out", str(out_jsonl),
                "--summary-out", str(out_summary),
                "--start-idx", str(int(start_idx)),
                "--ascension", str(int(ascension)),
                "--seat-cond-mode", str(seat_cond_mode),
                "--max-host-steps", str(int(max_host_steps)),
                "--host-cmd", str(host_cmd),
                "--vocab-dir", str(vocab_dir),
                "--partner-mode", str(partner_mode),
            ]
            if partner_ckpt is not None:
                cmd.extend(["--partner-ckpt", str(partner_ckpt)])
            if limit is not None:
                cmd.extend(["--limit", str(int(limit))])
            print(f"[mp-m2-gate] Running: {' '.join(cmd)}", flush=True)
            proc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"eval_mp_zeroshot.py failed (rc={proc.returncode}) for {tag_prefix} s{ns_int} comm={cm}"
                )
            jsonl_paths.append(out_jsonl)
    return jsonl_paths


def _parse_milestone_m(tag: str) -> float:
    import re

    m = re.search(r"([0-9]+(?:\.[0-9]+)?)[mM]", tag)
    if m:
        return float(m.group(1))
    if "final" in tag.lower():
        return 1e6
    return -1.0


def cmd_compare(args: argparse.Namespace) -> int:
    cand_paths = collect_jsonl_paths(args.candidate, args.cand_dir)
    base_paths = collect_jsonl_paths(args.baseline, args.base_dir)
    if not cand_paths:
        raise ValueError("Provide at least one candidate JSONL via --candidate or --cand-dir")
    if not base_paths:
        raise ValueError("Provide at least one baseline JSONL via --baseline or --base-dir")

    cand_map = load_jsonl_by_seat_comm_seed(cand_paths)
    base_map = load_jsonl_by_seat_comm_seed(base_paths)
    rep = evaluate_m2_paired_gate(
        cand_map,
        base_map,
        label_cand=args.label_cand,
        label_base=args.label_base,
        max_error_rate=float(args.max_error_rate),
        max_s1_drop_pp=float(args.max_s1_drop_pp),
        max_mp_drop_pp=float(args.max_mp_drop_pp),
        mcnemar_alpha=float(args.mcnemar_alpha),
        min_gain_pp=float(args.min_gain_pp),
        require_gain=bool(args.require_gain),
    )
    rep["tag"] = args.tag or args.label_cand
    rep["milestone_m"] = float(args.milestone_m) if args.milestone_m is not None else _parse_milestone_m(rep["tag"])

    self_mp_wr = rep.get("multiseat_paired", {}).get("cand_wr")
    if self_mp_wr is None:
        self_mp_wr = rep.get("multiseat_paired", {}).get("cand_unpaired_wr")
    zsc_eval: dict[str, Any] = {}
    if getattr(args, "zsc_b2_dir", None):
        z_paths = collect_jsonl_paths(None, args.zsc_b2_dir)
        z_recs = list(load_jsonl_by_seat_comm_seed(z_paths).values())
        if z_recs:
            zsc_eval["frozen_b2"] = evaluate_zsc_partner_records(
                z_recs, partner_mode="frozen_b2", label_cand=args.label_cand, self_play_wr=self_mp_wr
            )
    if getattr(args, "zsc_impatient_dir", None):
        z_paths = collect_jsonl_paths(None, args.zsc_impatient_dir)
        z_recs = list(load_jsonl_by_seat_comm_seed(z_paths).values())
        if z_recs:
            zsc_eval["impatient_no_wait"] = evaluate_zsc_partner_records(
                z_recs, partner_mode="impatient_no_wait", label_cand=args.label_cand, self_play_wr=self_mp_wr
            )
    if zsc_eval:
        rep["zsc_eval"] = zsc_eval

    md = format_gate_markdown(rep)
    print(md, flush=True)

    if args.out is not None:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        md_p = Path(args.out_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")

    if args.fail_on_gate and not rep["gates"]["gate_passed"]:
        return 2
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    tag = str(args.tag)
    cand_dir = eval_dir / tag
    base_dir = Path(args.base_dir) if args.base_dir else (eval_dir / "baseline")

    t0 = time.time()
    cand_paths = _run_eval_grid(
        ckpt=Path(args.cand_ckpt),
        out_dir=cand_dir,
        tag_prefix=tag,
        seats=args.seats,
        comm_modes=args.comm_modes,
        enable_wait=bool(args.enable_wait),
        student_weights=args.student_weights,
        seat_cond_mode=args.seat_cond_mode,
        workers=int(args.workers),
        stagger_sec=float(args.stagger_sec),
        device=args.device,
        ascension=int(args.ascension),
        limit=args.limit,
        start_idx=int(args.start_idx),
        max_host_steps=int(args.max_host_steps),
        host_cmd=args.host_cmd,
        vocab_dir=args.vocab_dir,
        panel_dir=args.panel_dir,
    )

    if args.base_ckpt:
        base_paths = _run_eval_grid(
            ckpt=Path(args.base_ckpt),
            out_dir=base_dir,
            tag_prefix="baseline",
            seats=args.seats,
            comm_modes=args.comm_modes,
            enable_wait=bool(args.base_enable_wait),
            student_weights=args.base_student_weights,
            seat_cond_mode=args.seat_cond_mode,
            workers=int(args.workers),
            stagger_sec=float(args.stagger_sec),
            device=args.device,
            ascension=int(args.ascension),
            limit=args.limit,
            start_idx=int(args.start_idx),
            max_host_steps=int(args.max_host_steps),
            host_cmd=args.host_cmd,
            vocab_dir=args.vocab_dir,
            panel_dir=args.panel_dir,
        )
    else:
        base_paths = collect_jsonl_paths(None, base_dir)
        if not base_paths:
            raise FileNotFoundError(
                f"No baseline JSONLs found in {base_dir}; pass --base-ckpt <path> or populate --base-dir"
            )

    cand_map = load_jsonl_by_seat_comm_seed(cand_paths)
    base_map = load_jsonl_by_seat_comm_seed(base_paths)

    rep = evaluate_m2_paired_gate(
        cand_map,
        base_map,
        label_cand=args.label_cand or tag,
        label_base=args.label_base,
        max_error_rate=float(args.max_error_rate),
        max_s1_drop_pp=float(args.max_s1_drop_pp),
        max_mp_drop_pp=float(args.max_mp_drop_pp),
        mcnemar_alpha=float(args.mcnemar_alpha),
        min_gain_pp=float(args.min_gain_pp),
        require_gain=bool(args.require_gain),
    )
    rep["tag"] = tag
    rep["milestone_m"] = float(args.milestone_m) if args.milestone_m is not None else _parse_milestone_m(tag)
    rep["cand_ckpt"] = str(args.cand_ckpt)
    rep["base_ckpt"] = str(args.base_ckpt) if args.base_ckpt else str(base_dir)
    rep["enable_wait"] = bool(args.enable_wait)
    rep["seats"] = [int(s) for s in args.seats]
    rep["comm_modes"] = list(args.comm_modes)

    # Optional ZSC (frozen B2 partner) and impatient_no_wait partner eval slices (Item #9)
    zsc_eval: dict[str, Any] = {}
    zsc_seats = [int(s) for s in (args.zsc_seats if args.zsc_seats else [s for s in args.seats if int(s) >= 2])]
    zsc_limit = args.zsc_limit if args.zsc_limit is not None else args.limit
    if args.zsc_b2_ckpt and zsc_seats:
        z_dir = cand_dir / "zsc_frozen_b2"
        z_paths = _run_eval_grid(
            ckpt=Path(args.cand_ckpt),
            out_dir=z_dir,
            tag_prefix=f"{tag}_zsc_b2",
            seats=zsc_seats,
            comm_modes=["off"],
            enable_wait=bool(args.enable_wait),
            student_weights=args.student_weights,
            seat_cond_mode=args.seat_cond_mode,
            workers=int(args.workers),
            stagger_sec=float(args.stagger_sec),
            device=args.device,
            ascension=int(args.ascension),
            limit=zsc_limit,
            start_idx=int(args.start_idx),
            max_host_steps=int(args.max_host_steps),
            host_cmd=args.host_cmd,
            vocab_dir=args.vocab_dir,
            panel_dir=args.panel_dir,
            partner_mode="frozen_b2",
            partner_ckpt=Path(args.zsc_b2_ckpt),
        )
        self_mp_wr = rep.get("multiseat_paired", {}).get("cand_wr")
        if self_mp_wr is None:
            self_mp_wr = rep.get("multiseat_paired", {}).get("cand_unpaired_wr")
        z_recs = list(load_jsonl_by_seat_comm_seed(z_paths).values())
        zsc_eval["frozen_b2"] = evaluate_zsc_partner_records(
            z_recs, partner_mode="frozen_b2", label_cand=args.label_cand or tag, self_play_wr=self_mp_wr
        )
    if bool(args.run_impatient_partner) and zsc_seats:
        imp_dir = cand_dir / "zsc_impatient_no_wait"
        imp_paths = _run_eval_grid(
            ckpt=Path(args.cand_ckpt),
            out_dir=imp_dir,
            tag_prefix=f"{tag}_impatient",
            seats=zsc_seats,
            comm_modes=args.comm_modes,
            enable_wait=bool(args.enable_wait),
            student_weights=args.student_weights,
            seat_cond_mode=args.seat_cond_mode,
            workers=int(args.workers),
            stagger_sec=float(args.stagger_sec),
            device=args.device,
            ascension=int(args.ascension),
            limit=zsc_limit,
            start_idx=int(args.start_idx),
            max_host_steps=int(args.max_host_steps),
            host_cmd=args.host_cmd,
            vocab_dir=args.vocab_dir,
            panel_dir=args.panel_dir,
            partner_mode="impatient_no_wait",
        )
        self_mp_wr = rep.get("multiseat_paired", {}).get("cand_wr")
        if self_mp_wr is None:
            self_mp_wr = rep.get("multiseat_paired", {}).get("cand_unpaired_wr")
        imp_recs = list(load_jsonl_by_seat_comm_seed(imp_paths).values())
        zsc_eval["impatient_no_wait"] = evaluate_zsc_partner_records(
            imp_recs, partner_mode="impatient_no_wait", label_cand=args.label_cand or tag, self_play_wr=self_mp_wr
        )
    if zsc_eval:
        rep["zsc_eval"] = zsc_eval

    rep["wall_s"] = round(time.time() - t0, 1)

    md = format_gate_markdown(rep)
    print(md, flush=True)

    gate_json = eval_dir / f"gate_{tag}.json"
    gate_md = eval_dir / f"gate_{tag}.md"
    gate_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    gate_md.write_text(md, encoding="utf-8")
    (eval_dir / "latest_gate.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    rebuild_m2_curve(eval_dir)

    if args.fail_on_gate and not rep["gates"]["gate_passed"]:
        return 2
    return 0


def _add_gate_threshold_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--max-error-rate", type=float, default=0.02, help="Max allowed error rate (default 0.02 = 2%%)")
    ap.add_argument("--max-s1-drop-pp", type=float, default=2.0, help="Max allowed solo (s1) drop in pp")
    ap.add_argument("--max-mp-drop-pp", type=float, default=3.5, help="Max allowed multi-seat cell drop in pp before McNemar check")
    ap.add_argument("--mcnemar-alpha", type=float, default=0.05, help="McNemar significance alpha")
    ap.add_argument("--min-gain-pp", type=float, default=0.0, help="Min multi-seat gain pp for optional --require-gain")
    ap.add_argument("--require-gain", action="store_true", help="Require statistically significant multi-seat gain for PASS")
    ap.add_argument("--fail-on-gate", action="store_true", help="Exit with code 2 when gate_passed is False")
    ap.add_argument("--milestone-m", type=float, default=None, help="Numeric milestone in M steps (auto-parsed from tag if omitted)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paired M2 Multiplayer Gate Evaluator (McNemar + Seat/Comm Breakdown + <=2%% Error Gate)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compare", help="Compare existing candidate & baseline eval JSONL files/dirs")
    pc.add_argument("--candidate", type=Path, nargs="*", default=None, help="Candidate eval JSONL file(s)")
    pc.add_argument("--cand-dir", type=Path, default=None, help="Directory of candidate *.jsonl files")
    pc.add_argument("--baseline", type=Path, nargs="*", default=None, help="Baseline eval JSONL file(s)")
    pc.add_argument("--base-dir", type=Path, default=None, help="Directory of baseline *.jsonl files")
    pc.add_argument("--label-cand", type=str, default="candidate")
    pc.add_argument("--label-base", type=str, default="baseline")
    pc.add_argument("--tag", type=str, default=None)
    pc.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    pc.add_argument("--out-md", type=Path, default=None, help="Optional output Markdown report path")
    pc.add_argument("--zsc-b2-dir", type=Path, default=None, help="Optional directory of frozen_b2 ZSC eval JSONLs")
    pc.add_argument("--zsc-impatient-dir", type=Path, default=None, help="Optional directory of impatient_no_wait eval JSONLs")
    _add_gate_threshold_args(pc)

    pr = sub.add_parser("run", help="Run paired multiplayer evals on frozen panels and check M2 gates")
    pr.add_argument("--cand-ckpt", type=str, required=True, help="Candidate checkpoint (.pt)")
    pr.add_argument("--base-ckpt", type=str, default="", help="Baseline checkpoint (.pt); optional if --base-dir has cached JSONLs")
    pr.add_argument("--base-dir", type=str, default="", help="Directory containing cached/target baseline JSONLs")
    pr.add_argument("--eval-dir", type=str, required=True, help="Output directory for eval JSONLs, gate_*.json/md, and curve")
    pr.add_argument("--tag", type=str, required=True, help="Milestone tag (e.g. m2_2.0M)")
    pr.add_argument("--label-cand", type=str, default="")
    pr.add_argument("--label-base", type=str, default="baseline")
    pr.add_argument("--seats", type=int, nargs="+", default=[1, 2, 3, 4], choices=(1, 2, 3, 4))
    pr.add_argument("--comm-modes", type=str, nargs="+", default=["on", "off"], choices=("on", "off"))
    pr.add_argument("--enable-wait", action="store_true", help="Enable WAIT for candidate multi-seat eval")
    pr.add_argument("--base-enable-wait", action="store_true", help="Enable WAIT for baseline multi-seat eval")
    pr.add_argument("--student-weights", type=str, default="auto")
    pr.add_argument("--base-student-weights", type=str, default="auto")
    pr.add_argument("--seat-cond-mode", type=str, default="override_sp", choices=("override_sp", "native"))
    pr.add_argument("--workers", type=int, default=4, help="Parallel SpireHost workers per eval slice")
    pr.add_argument("--stagger-sec", type=float, default=0.1)
    pr.add_argument("--device", type=str, default="cuda")
    pr.add_argument("--ascension", type=int, default=10)
    pr.add_argument("--start-idx", type=int, default=0)
    pr.add_argument("--limit", type=int, default=None, help="Optional episode cap per panel (for fast smoke)")
    pr.add_argument("--max-host-steps", type=int, default=8000)
    pr.add_argument("--host-cmd", type=str, default=DEFAULT_HOST_CMD)
    pr.add_argument("--vocab-dir", type=str, default=DEFAULT_VOCAB_DIR)
    pr.add_argument("--panel-dir", type=str, default=DEFAULT_PANEL_DIR)
    # ZSC & Impatient Partner evaluation (Item #9)
    pr.add_argument("--zsc-b2-ckpt", type=str, default="", help="Optional frozen solo B2 checkpoint for ZSC partner eval")
    pr.add_argument("--run-impatient-partner", action="store_true", help="Also run impatient_no_wait partner eval slice")
    pr.add_argument("--zsc-seats", type=int, nargs="*", default=None, choices=(2, 3, 4), help="Seat counts for ZSC partner eval (default: all multi-seat)")
    pr.add_argument("--zsc-limit", type=int, default=None, help="Optional episode cap for ZSC partner slices")
    _add_gate_threshold_args(pr)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "run":
        return cmd_run(args)
    raise AssertionError(f"unknown cmd: {args.cmd}")


__all__ = [
    "collect_jsonl_paths",
    "compute_behavior_telemetry",
    "evaluate_m2_paired_gate",
    "evaluate_zsc_partner_records",
    "format_gate_markdown",
    "load_jsonl_by_seat_comm_seed",
    "rebuild_m2_curve",
]

if __name__ == "__main__":
    raise SystemExit(main())
