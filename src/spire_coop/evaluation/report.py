#!/usr/bin/env python3
"""Comprehensive Run 4 Multiplayer Evaluation Statistics, Diagnostics & Report Generator.

Consumes `eval_mp_batched.py` JSONL outputs (and optional `.details.jsonl.gz` sidecars emitted via
`--detailed-telemetry`) and produces:
  - `report.md`  : sectioned Markdown report opening with a 1-page Executive Summary
  - `report.json`: full structured metrics, CIs, Holm-corrected McNemar tests, and diagnostics
  - `tables/*.csv`: tidy CSV tables for downstream plotting/spreadsheets
  - `plots/*.png` : optional matplotlib PNG charts (`--plots`, written strictly into `--out-dir`)

Every small-sample cell (`n < --min-n`, default `30`) is explicitly labeled with `n`, marked as
inconclusive (`[n<30]`), greyed out in plots, and excluded from headline takeaways.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

CHARS: tuple[str, ...] = (
    "IRONCLAD",
    "SILENT",
    "DEFECT",
    "NECROBINDER",
    "REGENT",
    "FOOL",
)

# Standard A10 Act floor boundaries (Act 1: 1-17, Act 2: 18-34, Act 3: 35-51)
_ACT_BOSS_FLOORS = {1: (16, 17), 2: (33, 34), 3: (48, 51)}


# ============================================================================
# Core Statistical Primitives (Wilson CI, Exact McNemar, Holm-Bonferroni)
# ============================================================================


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(b: int, c: int) -> dict[str, float]:
    """Exact two-sided & one-sided binomial McNemar test on discordant pairs `(b, c)`.

    `b`: candidate won & baseline lost; `c`: baseline won & candidate lost.
    """
    b_i = int(b)
    c_i = int(c)
    n = b_i + c_i
    if n <= 0:
        return {"p_two_sided": 1.0, "p_one_sided_gain": 1.0, "p_one_sided_drop": 1.0}
    denom = float(1 << n) if n <= 1000 else None

    def _prob(k: int) -> float:
        if denom is not None:
            return math.comb(n, k) / denom
        return math.exp(
            math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)
        )

    p_gain = min(1.0, sum(_prob(k) for k in range(b_i, n + 1)))
    p_drop = min(1.0, sum(_prob(k) for k in range(c_i, n + 1)))
    lo = min(b_i, c_i)
    p_two = min(1.0, 2.0 * sum(_prob(k) for k in range(0, lo + 1)))
    return {
        "p_two_sided": float(p_two),
        "p_one_sided_gain": float(p_gain),
        "p_one_sided_drop": float(p_drop),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserves input order, monotone in [0, 1])."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        mult = m - rank
        val = min(1.0, max(running_max, pval * mult))
        running_max = val
        adj[orig_idx] = float(val)
    return adj


def _quantile(vals: Sequence[float], q: float) -> float | None:
    if not vals:
        return None
    xs = sorted(float(v) for v in vals)
    pos = max(0.0, min(1.0, float(q))) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _mean(vals: Sequence[float]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def _fmt_pct(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "—"
    return f"{100.0 * v:.{digits}f}%"


def _fmt_pp(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v:+.{digits}f}pp"


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_n_tag(n: int, min_n: int) -> str:
    return f"n={n}" if n >= min_n else f"n={n} *(n<{min_n})*"


# ============================================================================
# Loading JSONL + Sidecar `.details.jsonl.gz`
# ============================================================================


def load_jsonl_records(paths: Sequence[Path]) -> dict[tuple[int, str], dict[str, Any]]:
    """Load one or more JSONL / JSONL.GZ files deduplicated by `(n_seats, seed)`."""
    out: dict[tuple[int, str], dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            continue
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    continue
                if "n_seats" in rec and "seed" in rec:
                    out[(int(rec["n_seats"]), str(rec["seed"]))] = rec
    return out


def discover_details_path(jsonl_path: Path) -> Path | None:
    """Locate `.details.jsonl.gz` or `.details.jsonl` sidecar matching `jsonl_path`."""
    for cand in (
        jsonl_path.with_suffix(".details.jsonl.gz"),
        jsonl_path.with_suffix(".details.jsonl"),
    ):
        if cand.is_file():
            return cand
    return None


def _is_valid(rec: Mapping[str, Any]) -> bool:
    return rec.get("outcome") in ("win", "loss")


def _is_win(rec: Mapping[str, Any]) -> bool:
    return rec.get("outcome") == "win"


def load_suite_from_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load suite specification from `manifest.json` written by `g4_mp_run4_eval.py`."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    groups: dict[str, dict[str, Any]] = {}
    for g in raw.get("groups", ()):
        gid = str(g["id"])
        files: list[Path] = []
        detail_files: list[Path] = []
        for f_str in g.get("jsonl_files", ()):
            fp = Path(f_str)
            if not fp.is_absolute():
                fp = base_dir / fp
            if fp.is_file():
                files.append(fp)
                dp = discover_details_path(fp)
                if dp is not None:
                    detail_files.append(dp)
        for df_str in g.get("detail_files", ()):
            dp = Path(df_str)
            if not dp.is_absolute():
                dp = base_dir / dp
            if dp.is_file() and dp not in detail_files:
                detail_files.append(dp)
        groups[gid] = {
            "id": gid,
            "label": str(g.get("label", gid)),
            "role": str(g.get("role", "")),
            "urows_m": g.get("urows_m"),
            "comm": str(g.get("comm", "on")),
            "partner_mode": str(g.get("partner_mode", "self")),
            "records": load_jsonl_records(files),
            "details": load_jsonl_records(detail_files),
            "jsonl_files": [str(p) for p in files],
            "detail_files": [str(p) for p in detail_files],
        }
    return {
        "title": str(raw.get("title", "Run 4 Multiplayer Evaluation Report")),
        "primary_id": str(raw.get("primary_id", "run4_final")),
        "m1_id": str(raw.get("m1_id", "m1_4m")),
        "b2_id": str(raw.get("b2_id", "b2")),
        "milestone_order": list(raw.get("milestone_order", ())),
        "comparisons": list(raw.get("comparisons", ())),
        "groups": groups,
    }


def load_suite_from_dir(eval_dir: Path) -> dict[str, Any]:
    """Auto-discover JSONL files in `eval_dir` grouped by `<group_id>/mp_eval_s*.jsonl` or filename stem."""
    groups_files: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(eval_dir.rglob("*.jsonl")):
        if p.name.endswith(".details.jsonl"):
            continue
        rel = p.relative_to(eval_dir)
        if len(rel.parts) >= 2:
            gid = rel.parts[0]
        else:
            m = re.match(r"mp_eval_s\d+_(.+)\.jsonl$", p.name)
            gid = m.group(1) if m else p.stem
        groups_files[gid].append(p)

    groups: dict[str, dict[str, Any]] = {}
    for gid, files in sorted(groups_files.items()):
        det_files = [dp for fp in files if (dp := discover_details_path(fp)) is not None]
        recs = load_jsonl_records(files)
        first_rec = next(iter(recs.values()), {})
        groups[gid] = {
            "id": gid,
            "label": gid,
            "role": "",
            "urows_m": None,
            "comm": "on" if first_rec.get("comm_enabled", True) else "off",
            "partner_mode": str(first_rec.get("partner_mode", "self")),
            "records": recs,
            "details": load_jsonl_records(det_files),
            "jsonl_files": [str(p) for p in files],
            "detail_files": [str(p) for p in det_files],
        }

    # Heuristic defaults for primary/m1/b2 & comparisons
    gids = list(groups.keys())
    primary_id = next((g for g in gids if "final" in g and "off" not in g and "zsc" not in g), gids[0] if gids else "")
    m1_id = next((g for g in gids if "m1" in g and "off" not in g), "")
    b2_id = next((g for g in gids if "b2" in g and "zsc" not in g), "")
    comps: list[dict[str, str]] = []
    if primary_id and m1_id and primary_id != m1_id:
        comps.append({"cand": primary_id, "base": m1_id, "name": f"{primary_id} vs {m1_id}"})
    if primary_id and b2_id and primary_id != b2_id:
        comps.append({"cand": primary_id, "base": b2_id, "name": f"{primary_id} vs {b2_id}"})
    if m1_id and b2_id and m1_id != b2_id:
        comps.append({"cand": m1_id, "base": b2_id, "name": f"{m1_id} vs {b2_id}"})
    for g in gids:
        if "comm_off" in g:
            if "final" in g and primary_id:
                comps.append({"cand": primary_id, "base": g, "name": f"{primary_id} comm-on vs comm-off"})
            elif "m1" in g and m1_id:
                comps.append({"cand": m1_id, "base": g, "name": f"{m1_id} comm-on vs comm-off"})
        if "zsc" in g and primary_id:
            comps.append({"cand": g, "base": primary_id, "name": f"{g} (ZSC) vs {primary_id} (self)"})
            if b2_id:
                comps.append({"cand": g, "base": b2_id, "name": f"{g} (ZSC) vs {b2_id}"})
    return {
        "title": f"Multiplayer Evaluation Report ({eval_dir.name})",
        "primary_id": primary_id,
        "m1_id": m1_id,
        "b2_id": b2_id,
        "milestone_order": [g for g in gids if ("m1" in g or "mid" in g or "ms" in g or "final" in g) and "off" not in g and "zsc" not in g],
        "comparisons": comps,
        "groups": groups,
    }


# ============================================================================
# Analytics Engines
# ============================================================================


def compute_group_overview(recs: Mapping[tuple[int, str], Mapping[str, Any]]) -> dict[str, Any]:
    """Per-seat & overall win rates, Wilson 95% CIs, error rates, floors, and aggregate coop telemetry."""
    by_seat: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for (ns, _seed), r in recs.items():
        by_seat[ns].append(r)

    seat_stats: dict[str, Any] = {}
    tot_valid = 0
    tot_wins = 0
    tot_all = 0
    tot_errs = 0
    all_valid_recs: list[Mapping[str, Any]] = []

    for ns in sorted(by_seat.keys()):
        rs = by_seat[ns]
        valid = [r for r in rs if _is_valid(r)]
        wins = sum(1 for r in valid if _is_win(r))
        errs = len(rs) - len(valid)
        n = len(valid)
        wr = wins / n if n > 0 else None
        lo, hi = wilson_ci(wins, n)
        floors = [float(r.get("final_floor", 0)) for r in valid]
        loss_floors = [float(r.get("final_floor", 0)) for r in valid if not _is_win(r)]
        decs = [float(r.get("host_decisions", 0)) for r in valid]
        seat_stats[f"s{ns}"] = {
            "n_seats": ns,
            "n_total": len(rs),
            "n_valid": n,
            "n_errors": errs,
            "error_rate": round(errs / max(1, len(rs)), 4),
            "wins": wins,
            "win_rate": round(wr, 4) if wr is not None else None,
            "ci95": [round(lo, 4), round(hi, 4)] if n > 0 else None,
            "mean_floor": round(_mean(floors), 2) if floors else None,
            "median_floor": round(_quantile(floors, 0.5), 1) if floors else None,
            "mean_loss_floor": round(_mean(loss_floors), 2) if loss_floors else None,
            "mean_host_decisions": round(_mean(decs), 1) if decs else None,
        }
        tot_valid += n
        tot_wins += wins
        tot_all += len(rs)
        tot_errs += errs
        all_valid_recs.extend(valid)

    ov_wr = tot_wins / tot_valid if tot_valid > 0 else None
    ov_lo, ov_hi = wilson_ci(tot_wins, tot_valid)
    mp_valid = [r for r in all_valid_recs if int(r.get("n_seats", 1)) > 1]
    mp_wins = sum(1 for r in mp_valid if _is_win(r))
    mp_wr = mp_wins / len(mp_valid) if mp_valid else None
    mp_lo, mp_hi = wilson_ci(mp_wins, len(mp_valid))

    return {
        "by_seat": seat_stats,
        "overall": {
            "n_total": tot_all,
            "n_valid": tot_valid,
            "n_errors": tot_errs,
            "wins": tot_wins,
            "win_rate": round(ov_wr, 4) if ov_wr is not None else None,
            "ci95": [round(ov_lo, 4), round(ov_hi, 4)] if tot_valid > 0 else None,
        },
        "mp_combined": {
            "n_valid": len(mp_valid),
            "wins": mp_wins,
            "win_rate": round(mp_wr, 4) if mp_wr is not None else None,
            "ci95": [round(mp_lo, 4), round(mp_hi, 4)] if mp_valid else None,
        },
        "coop_behavior": compute_coop_behavior_metrics(all_valid_recs),
    }


def compute_coop_behavior_metrics(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate collaboration & multiplayer behavioral metrics from JSONL records (multiplayer `n_seats > 1`)."""
    mp = [r for r in recs if int(r.get("n_seats", 1)) > 1 and _is_valid(r)]
    if not mp:
        return {"n_mp_valid": 0}

    rest_dec = sum(int(r.get("rest_decisions", 0)) for r in mp)
    mend_act = sum(int(r.get("mend_actions", 0)) for r in mp)
    mend_hps: list[float] = []
    for r in mp:
        mend_hps.extend(float(x) for x in r.get("mend_target_hp_ratios", ()) if x is not None)

    tr_rounds = sum(int(r.get("treasure_rounds", 0)) for r in mp)
    tr_colls = sum(int(r.get("treasure_collisions", 0)) for r in mp)

    pot_self = sum(int(r.get("potion_self_uses", 0)) for r in mp)
    pot_ally = sum(int(r.get("potion_ally_uses", 0)) for r in mp)
    pot_enemy = sum(int(r.get("potion_enemy_uses", 0)) for r in mp)
    pot_player_tot = pot_self + pot_ally

    pre_bef = sum(int(r.get("pre_vuln_tm_attacks_before", 0)) for r in mp)
    pre_aft = sum(int(r.get("pre_vuln_tm_attacks_after", 0)) for r in mp)
    vo_opp = sum(int(r.get("vuln_order_opps", 0)) for r in mp)
    vo_yld = sum(int(r.get("vuln_order_yields", 0)) for r in mp)
    fv_opp = sum(int(r.get("fresh_vuln_opps", 0)) for r in mp)
    fv_play = sum(int(r.get("fresh_vuln_plays", 0)) for r in mp)
    fw_opp = sum(int(r.get("fresh_weak_opps", 0)) for r in mp)
    fw_play = sum(int(r.get("fresh_weak_plays", 0)) for r in mp)
    tb_chk = sum(int(r.get("team_buff_tgt_checks", 0)) for r in mp)
    tb_val = sum(int(r.get("team_buff_tgt_valid", 0)) for r in mp)
    spreads: list[float] = []
    for r in mp:
        spreads.extend(float(x) for x in r.get("ally_target_prob_spreads", ()) if x is not None)

    wait_act = sum(int(r.get("wait_actions", 0)) for r in mp)
    wait_leg = sum(int(r.get("wait_legal_decisions", 0)) for r in mp)
    wait_fol = sum(int(r.get("wait_followed_steps", 0)) for r in mp)
    wait_prod = sum(int(r.get("wait_productive_steps", 0)) for r in mp)

    mp_off = sum(int(r.get("mp_only_reward_offers", 0)) for r in mp)
    mp_pick = sum(int(r.get("mp_only_reward_picked", 0)) for r in mp)
    mp_hand = sum(int(r.get("mp_only_hand_turns", 0)) for r in mp)
    mp_play = sum(int(r.get("mp_only_cards_played", 0)) for r in mp)

    return {
        "n_mp_valid": len(mp),
        "rest_decisions": rest_dec,
        "mend_actions": mend_act,
        "mend_rate": round(mend_act / rest_dec, 4) if rest_dec > 0 else None,
        "mend_target_hp_n": len(mend_hps),
        "mend_target_hp_mean": round(_mean(mend_hps), 4) if mend_hps else None,
        "mend_target_hp_median": round(_quantile(mend_hps, 0.5), 4) if mend_hps else None,
        "mend_target_hp_p25": round(_quantile(mend_hps, 0.25), 4) if mend_hps else None,
        "mend_target_hp_p75": round(_quantile(mend_hps, 0.75), 4) if mend_hps else None,
        "mend_target_hp_lt50_frac": round(sum(1 for x in mend_hps if x < 0.50) / len(mend_hps), 4) if mend_hps else None,
        "mend_target_hp_ge80_frac": round(sum(1 for x in mend_hps if x >= 0.80) / len(mend_hps), 4) if mend_hps else None,
        "treasure_rounds": tr_rounds,
        "treasure_collisions": tr_colls,
        "treasure_collision_rate": round(tr_colls / tr_rounds, 4) if tr_rounds > 0 else None,
        "potion_self_uses": pot_self,
        "potion_ally_uses": pot_ally,
        "potion_enemy_uses": pot_enemy,
        "potion_ally_share_of_player": round(pot_ally / pot_player_tot, 4) if pot_player_tot > 0 else None,
        "potion_self_share_of_player": round(pot_self / pot_player_tot, 4) if pot_player_tot > 0 else None,
        "pre_vuln_attack_waste_n": pre_bef + pre_aft,
        "pre_vuln_attack_waste_rate": round(pre_bef / (pre_bef + pre_aft), 4) if (pre_bef + pre_aft) > 0 else None,
        "vuln_order_opps": vo_opp,
        "vuln_order_yield_rate": round(vo_yld / vo_opp, 4) if vo_opp > 0 else None,
        "fresh_vuln_opps": fv_opp,
        "fresh_vuln_play_rate": round(fv_play / fv_opp, 4) if fv_opp > 0 else None,
        "fresh_weak_opps": fw_opp,
        "fresh_weak_play_rate": round(fw_play / fw_opp, 4) if fw_opp > 0 else None,
        "team_buff_tgt_checks": tb_chk,
        "team_buff_target_valid_rate": round(tb_val / tb_chk, 4) if tb_chk > 0 else None,
        "ally_target_prob_spread_n": len(spreads),
        "ally_target_prob_spread_med": round(_quantile(spreads, 0.5), 4) if spreads else None,
        "wait_actions": wait_act,
        "wait_legal_decisions": wait_leg,
        "wait_rate_legal": round(wait_act / wait_leg, 4) if wait_leg > 0 else None,
        "wait_followed_steps": wait_fol,
        "wait_productive_rate": round(wait_prod / wait_fol, 4) if wait_fol > 0 else None,
        "mp_only_reward_offers": mp_off,
        "mp_only_reward_picked": mp_pick,
        "mp_only_pick_rate": round(mp_pick / mp_off, 4) if mp_off > 0 else None,
        "mp_only_hand_turns": mp_hand,
        "mp_only_cards_played": mp_play,
        "mp_only_play_rate": round(mp_play / mp_hand, 4) if mp_hand > 0 else None,
    }


def compute_paired_comparisons_with_holm(
    groups: Mapping[str, Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Run paired McNemar per-seat and overall across all requested comparisons, with Holm correction."""
    out: list[dict[str, Any]] = []
    # Collect per-seat p-values & overall p-values separately for clean Holm families
    seat_entries: list[dict[str, Any]] = []
    overall_entries: list[dict[str, Any]] = []

    for comp in comparisons:
        cid = str(comp["cand"])
        bid = str(comp["base"])
        cname = str(comp.get("name", f"{cid} vs {bid}"))
        if cid not in groups or bid not in groups:
            continue
        cmap = groups[cid]["records"]
        bmap = groups[bid]["records"]
        common = sorted(set(cmap.keys()) & set(bmap.keys()))
        if not common:
            continue
        seats_present = sorted({k[0] for k in common})
        per_seat: dict[str, dict[str, Any]] = {}
        ov_b = ov_c = ov_cw = ov_bw = ov_n = 0

        for ns in seats_present:
            keys_ns = [k for k in common if k[0] == ns]
            n_val = cw = bw = mc_b = mc_c = 0
            for k in keys_ns:
                rc, rb = cmap[k], bmap[k]
                if rc.get("lineup") is not None and rb.get("lineup") is not None:
                    if list(rc["lineup"]) != list(rb["lineup"]):
                        raise ValueError(f"Lineup mismatch on {cname} s{ns} seed={k[1]}!")
                if not (_is_valid(rc) and _is_valid(rb)):
                    continue
                n_val += 1
                w_c = _is_win(rc)
                w_b = _is_win(rb)
                cw += int(w_c)
                bw += int(w_b)
                if w_c and not w_b:
                    mc_b += 1
                elif w_b and not w_c:
                    mc_c += 1
            mc = exact_mcnemar(mc_b, mc_c)
            c_wr = cw / n_val if n_val > 0 else None
            b_wr = bw / n_val if n_val > 0 else None
            delta = 100.0 * (c_wr - b_wr) if (c_wr is not None and b_wr is not None) else None
            c_ci = wilson_ci(cw, n_val)
            b_ci = wilson_ci(bw, n_val)
            entry = {
                "n_seats": ns,
                "n_paired": n_val,
                "cand_wins": cw,
                "base_wins": bw,
                "cand_wr": round(c_wr, 4) if c_wr is not None else None,
                "cand_ci95": [round(c_ci[0], 4), round(c_ci[1], 4)] if n_val else None,
                "base_wr": round(b_wr, 4) if b_wr is not None else None,
                "base_ci95": [round(b_ci[0], 4), round(b_ci[1], 4)] if n_val else None,
                "delta_pp": round(delta, 2) if delta is not None else None,
                "b_cand_only": mc_b,
                "c_base_only": mc_c,
                "p_two_sided": round(mc["p_two_sided"], 6),
                "p_holm": None,
            }
            per_seat[f"s{ns}"] = entry
            seat_entries.append(entry)
            ov_b += mc_b
            ov_c += mc_c
            ov_cw += cw
            ov_bw += bw
            ov_n += n_val

        ov_mc = exact_mcnemar(ov_b, ov_c)
        ov_cwr = ov_cw / ov_n if ov_n > 0 else None
        ov_bwr = ov_bw / ov_n if ov_n > 0 else None
        ov_d = 100.0 * (ov_cwr - ov_bwr) if (ov_cwr is not None and ov_bwr is not None) else None
        ov_cci = wilson_ci(ov_cw, ov_n)
        ov_bci = wilson_ci(ov_bw, ov_n)
        ov_entry = {
            "n_paired": ov_n,
            "cand_wins": ov_cw,
            "base_wins": ov_bw,
            "cand_wr": round(ov_cwr, 4) if ov_cwr is not None else None,
            "cand_ci95": [round(ov_cci[0], 4), round(ov_cci[1], 4)] if ov_n else None,
            "base_wr": round(ov_bwr, 4) if ov_bwr is not None else None,
            "base_ci95": [round(ov_bci[0], 4), round(ov_bci[1], 4)] if ov_n else None,
            "delta_pp": round(ov_d, 2) if ov_d is not None else None,
            "b_cand_only": ov_b,
            "c_base_only": ov_c,
            "p_two_sided": round(ov_mc["p_two_sided"], 6),
            "p_holm": None,
        }
        overall_entries.append(ov_entry)
        out.append(
            {
                "name": cname,
                "cand_id": cid,
                "base_id": bid,
                "per_seat": per_seat,
                "overall": ov_entry,
            }
        )

    # Apply Holm-Bonferroni correction across the per-seat family & across the overall family
    seat_adj = holm_bonferroni([e["p_two_sided"] for e in seat_entries])
    for e, pa in zip(seat_entries, seat_adj):
        e["p_holm"] = round(pa, 6)
    ov_adj = holm_bonferroni([e["p_two_sided"] for e in overall_entries])
    for e, pa in zip(overall_entries, ov_adj):
        e["p_holm"] = round(pa, 6)

    return out


def compute_character_analysis(
    recs: Mapping[tuple[int, str], Mapping[str, Any]],
    details: Mapping[tuple[int, str], Mapping[str, Any]],
    *,
    min_n: int = 30,
) -> dict[str, Any]:
    """Per-character WR, lineup presence contribution, s2/s3/s4 breakdown, 6x6 pair matrix, & deaths/killers."""
    valid_items = [(k, r) for k, r in recs.items() if _is_valid(r)]
    mp_items = [(k, r) for k, r in valid_items if int(r.get("n_seats", 1)) > 1]

    char_rows: dict[str, dict[str, Any]] = {}
    for ch in CHARS:
        # Solo (s1)
        s1_r = [r for (_k, r) in valid_items if int(r.get("n_seats", 1)) == 1 and ch in r.get("lineup", ())]
        s1_w = sum(1 for r in s1_r if _is_win(r))
        # Per multiplayer seat count (team WR when ch is in lineup)
        by_ns: dict[str, dict[str, Any]] = {}
        for ns in (2, 3, 4):
            rs_ns = [r for (_k, r) in mp_items if int(r.get("n_seats", 1)) == ns and ch in r.get("lineup", ())]
            w_ns = sum(1 for r in rs_ns if _is_win(r))
            lo, hi = wilson_ci(w_ns, len(rs_ns))
            by_ns[f"s{ns}"] = {
                "n": len(rs_ns),
                "wins": w_ns,
                "wr": round(w_ns / len(rs_ns), 4) if rs_ns else None,
                "ci95": [round(lo, 4), round(hi, 4)] if rs_ns else None,
                "low_n": len(rs_ns) < min_n,
            }
        # Presence vs absence in multiplayer (team WR contribution)
        with_mp = [r for (_k, r) in mp_items if ch in r.get("lineup", ())]
        without_mp = [r for (_k, r) in mp_items if ch not in r.get("lineup", ())]
        w_with = sum(1 for r in with_mp if _is_win(r))
        w_without = sum(1 for r in without_mp if _is_win(r))
        wr_with = w_with / len(with_mp) if with_mp else None
        wr_without = w_without / len(without_mp) if without_mp else None
        contrib_pp = 100.0 * (wr_with - wr_without) if (wr_with is not None and wr_without is not None) else None

        # Combined across all seats (s1..s4)
        all_with = [r for (_k, r) in valid_items if ch in r.get("lineup", ())]
        w_all = sum(1 for r in all_with if _is_win(r))
        all_lo, all_hi = wilson_ci(w_all, len(all_with))
        s1_lo, s1_hi = wilson_ci(s1_w, len(s1_r))
        mw_lo, mw_hi = wilson_ci(w_with, len(with_mp))

        # Death floor distribution & killers for this character (from seat_death_floors + details seat_deaths)
        death_act_bins: Counter[str] = Counter()
        killers: Counter[str] = Counter()
        death_floors_list: list[int] = []
        for k, r in valid_items:
            lu = list(r.get("lineup", ()))
            sdf = list(r.get("seat_death_floors", ()))
            det = details.get(k)
            if det is not None and det.get("seat_deaths"):
                for sd in det["seat_deaths"]:
                    if str(sd.get("ch", "")) != ch:
                        continue
                    fl = int(sd.get("fl", 0))
                    act_i = int(sd.get("act", _act_from_floor(fl)))
                    room = str(sd.get("room", ""))
                    death_floors_list.append(fl)
                    death_act_bins[_classify_death_bucket(act_i, fl, room)] += 1
                    enc = str(sd.get("encounter", "")).strip()
                    ens = [str(e) for e in sd.get("enemies", ()) if str(e) and str(e) != "UNKNOWN"]
                    killer_lbl = enc if enc else (", ".join(sorted(set(ens))) if ens else "Unknown")
                    killers[killer_lbl] += 1
            else:
                for sk, c_name in enumerate(lu):
                    if c_name == ch and sk < len(sdf) and sdf[sk] is not None:
                        fl = int(sdf[sk])
                        act_i = _act_from_floor(fl)
                        death_floors_list.append(fl)
                        death_act_bins[_classify_death_bucket(act_i, fl, "")] += 1

        char_rows[ch] = {
            "character": ch,
            "overall_n": len(all_with),
            "overall_wins": w_all,
            "overall_wr": round(w_all / len(all_with), 4) if all_with else None,
            "overall_ci95": [round(all_lo, 4), round(all_hi, 4)] if all_with else None,
            "solo_n": len(s1_r),
            "solo_wins": s1_w,
            "solo_wr": round(s1_w / len(s1_r), 4) if s1_r else None,
            "solo_ci95": [round(s1_lo, 4), round(s1_hi, 4)] if s1_r else None,
            "mp_with_n": len(with_mp),
            "mp_with_wins": w_with,
            "mp_with_wr": round(wr_with, 4) if wr_with is not None else None,
            "mp_with_ci95": [round(mw_lo, 4), round(mw_hi, 4)] if with_mp else None,
            "mp_without_n": len(without_mp),
            "mp_without_wr": round(wr_without, 4) if wr_without is not None else None,
            "mp_contribution_pp": round(contrib_pp, 2) if contrib_pp is not None else None,
            "by_seat": by_ns,
            "n_deaths": len(death_floors_list),
            "mean_death_floor": round(_mean([float(x) for x in death_floors_list]), 1) if death_floors_list else None,
            "death_buckets": dict(death_act_bins),
            "top_killers": killers.most_common(6),
            "low_n": len(with_mp) < min_n,
        }

    # 6x6 Pairwise synergy matrix in multiplayer (s2-s4)
    pair_matrix: dict[str, dict[str, dict[str, Any]]] = {c1: {} for c1 in CHARS}
    for i, c1 in enumerate(CHARS):
        for j, c2 in enumerate(CHARS):
            if c1 == c2:
                # Duplicate pair (at least 2 copies of c1 in lineup)
                rs_p = [r for (_k, r) in mp_items if list(r.get("lineup", ())).count(c1) >= 2]
            else:
                rs_p = [r for (_k, r) in mp_items if c1 in r.get("lineup", ()) and c2 in r.get("lineup", ())]
            w_p = sum(1 for r in rs_p if _is_win(r))
            lo, hi = wilson_ci(w_p, len(rs_p))
            pair_matrix[c1][c2] = {
                "n": len(rs_p),
                "wins": w_p,
                "wr": round(w_p / len(rs_p), 4) if rs_p else None,
                "ci95": [round(lo, 4), round(hi, 4)] if rs_p else None,
                "low_n": len(rs_p) < min_n,
            }

    return {
        "per_character": char_rows,
        "pair_matrix_mp": pair_matrix,
    }


def _act_from_floor(fl: int) -> int:
    if fl <= 17:
        return 1
    if fl <= 34:
        return 2
    return 3


def _classify_death_bucket(act_num: int, floor: int, room: str) -> str:
    act_i = max(1, min(3, int(act_num) if act_num in (1, 2, 3) else _act_from_floor(floor)))
    is_boss = (room == "Boss") or (
        act_i in _ACT_BOSS_FLOORS and _ACT_BOSS_FLOORS[act_i][0] <= floor <= _ACT_BOSS_FLOORS[act_i][1]
    )
    return f"Act{act_i}_Boss" if is_boss else f"Act{act_i}_NonBoss"


def compute_death_and_boss_analysis(
    recs: Mapping[tuple[int, str], Mapping[str, Any]],
    details: Mapping[tuple[int, str], Mapping[str, Any]],
    *,
    min_n: int = 30,
) -> dict[str, Any]:
    """Team death floor distribution by Act/Boss, top killer enemies, and per-Act / per-Boss pass rates."""
    valid_items = [(k, r) for k, r in recs.items() if _is_valid(r)]
    death_buckets: Counter[str] = Counter()
    death_buckets_by_seat: dict[str, Counter[str]] = defaultdict(Counter)
    team_killers: Counter[str] = Counter()
    n_losses = 0

    boss_by_act: dict[int, list[int]] = defaultdict(lambda: [0, 0])  # [entered, passed]
    boss_by_name: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for k, r in valid_items:
        ns = int(r.get("n_seats", 1))
        det = details.get(k)
        if not _is_win(r):
            n_losses += 1
            fl = int(r.get("final_floor", 0))
            act_i = int(r.get("final_act", 0)) or _act_from_floor(fl)
            room = ""
            if det is not None and det.get("team_death"):
                td = det["team_death"]
                room = str(td.get("room", ""))
                enc = str(td.get("encounter", "")).strip()
                ens = [str(e) for e in td.get("enemies", ()) if str(e) and str(e) != "UNKNOWN"]
                klbl = enc if enc else (", ".join(sorted(set(ens))) if ens else "Unknown")
                team_killers[klbl] += 1
            bkt = _classify_death_bucket(act_i, fl, room)
            death_buckets[bkt] += 1
            death_buckets_by_seat[f"s{ns}"][bkt] += 1

        if det is not None and det.get("boss_encounters"):
            for be in det["boss_encounters"]:
                ai = max(1, int(be.get("act", 0)) + 1 if int(be.get("act", 0)) == 0 else int(be.get("act", 1)))
                # Normalize 0-indexed ACT_INDEX (0,1,2) vs 1-indexed (1,2,3) using floor fallback
                fl_b = int(be.get("fl", 0))
                ai = _act_from_floor(fl_b) if fl_b > 0 else ai
                bname = str(be.get("boss", "UNKNOWN"))
                passed = bool(be.get("passed", False))
                boss_by_act[ai][0] += 1
                boss_by_act[ai][1] += int(passed)
                boss_by_name[bname][0] += 1
                boss_by_name[bname][1] += int(passed)

    act_boss_pass = {}
    for ai in sorted(boss_by_act.keys()):
        ent, pas = boss_by_act[ai]
        lo, hi = wilson_ci(pas, ent)
        act_boss_pass[f"Act{ai}"] = {
            "entered": ent,
            "passed": pas,
            "pass_rate": round(pas / ent, 4) if ent > 0 else None,
            "ci95": [round(lo, 4), round(hi, 4)] if ent > 0 else None,
            "low_n": ent < min_n,
        }

    boss_name_rows = []
    for bname, (ent, pas) in sorted(boss_by_name.items(), key=lambda x: (-x[1][0], x[0])):
        lo, hi = wilson_ci(pas, ent)
        boss_name_rows.append(
            {
                "boss": bname,
                "entered": ent,
                "passed": pas,
                "pass_rate": round(pas / ent, 4) if ent > 0 else None,
                "ci95": [round(lo, 4), round(hi, 4)] if ent > 0 else None,
                "low_n": ent < min_n,
            }
        )

    return {
        "n_valid": len(valid_items),
        "n_losses": n_losses,
        "death_buckets": dict(death_buckets),
        "death_buckets_by_seat": {k: dict(v) for k, v in sorted(death_buckets_by_seat.items())},
        "top_team_killers": team_killers.most_common(12),
        "act_boss_pass_rates": act_boss_pass,
        "boss_pass_rates": boss_name_rows,
    }


def compute_detailed_gameplay_diagnostics(
    details: Mapping[tuple[int, str], Mapping[str, Any]],
    *,
    min_n: int = 30,
) -> dict[str, Any]:
    """Card drafting, final decks, MP-only cards, route, campfire-by-HP, relics, and potion timing/waste."""
    valid_dets = [d for d in details.values() if _is_valid(d)]
    if not valid_dets:
        return {"available": False, "n_episodes": 0}

    # --- 1. Card Drafting (overall, by char, by seat_bucket: s1 vs mp & s1..s4) ---
    # Track per-key: offers, picks, skips, ep_picked_wins/n, ep_skipped_wins/n
    card_overall: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"offers": 0, "picks": 0, "skips": 0, "pick_ep_w": 0, "pick_ep_n": 0, "skip_ep_w": 0, "skip_ep_n": 0, "is_mp_only": False}
    )
    card_by_char: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"offers": 0, "picks": 0, "skips": 0, "pick_ep_w": 0, "pick_ep_n": 0, "skip_ep_w": 0, "skip_ep_n": 0}
    )
    card_by_seat: dict[tuple[str, int], dict[str, Any]] = defaultdict(
        lambda: {"offers": 0, "picks": 0, "skips": 0, "pick_ep_w": 0, "pick_ep_n": 0, "skip_ep_w": 0, "skip_ep_n": 0}
    )
    mp_only_played: Counter[str] = Counter()

    # --- 2. Final Decks ---
    deck_sizes: list[float] = []
    deck_upg_rates: list[float] = []
    deck_curses: list[float] = []
    deck_removals: list[float] = []
    rarity_totals: Counter[str] = Counter()
    deck_by_char: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # --- 3. Route vs Win Rate ---
    route_totals: Counter[str] = Counter()
    route_bins: dict[str, dict[str, list[int]]] = {
        "Elite": defaultdict(lambda: [0, 0]),
        "RestSite": defaultdict(lambda: [0, 0]),
        "Shop": defaultdict(lambda: [0, 0]),
        "Event": defaultdict(lambda: [0, 0]),
    }

    # --- 4. Campfire Choices by HP Ratio ---
    rest_overall: Counter[str] = Counter()
    rest_by_hp_bin: dict[str, Counter[str]] = defaultdict(Counter)

    # --- 5. Relics vs Win Rate ---
    relic_ep: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [n_eps_owned, wins]

    # --- 6. Potions timing & waste ---
    pot_total_uses = 0
    pot_boss_uses = 0
    pot_by_tgt: Counter[str] = Counter()
    pot_discards = 0
    pot_unused_on_loss: list[int] = []
    pot_unused_on_win: list[int] = []

    total_wins = sum(1 for d in valid_dets if _is_win(d))
    total_eps = len(valid_dets)

    def _bin_count(v: int) -> str:
        if v <= 1:
            return "0-1"
        if v <= 3:
            return "2-3"
        return "4+"

    def _bin_hp(hp_r: float) -> str:
        if hp_r < 0.40:
            return "<40%"
        if hp_r < 0.70:
            return "40-70%"
        return ">=70%"

    for d in valid_dets:
        won = _is_win(d)
        ns = int(d.get("n_seats", 1))

        # Per-episode sets for clean episode-level WR when picked vs offered-not-picked
        ep_offered: set[str] = set()
        ep_picked: set[str] = set()
        ep_offered_char: set[tuple[str, str]] = set()
        ep_picked_char: set[tuple[str, str]] = set()
        ep_offered_seat: set[tuple[str, int]] = set()
        ep_picked_seat: set[tuple[str, int]] = set()

        for cr in d.get("card_rewards", ()):
            ch = str(cr.get("ch", "UNKNOWN"))
            offers = [str(c) for c in cr.get("offers", ())]
            picked = cr.get("picked")
            mp_set = set(str(c) for c in cr.get("mp_only", ()))
            skipped = bool(cr.get("skipped", picked is None))
            for cname in offers:
                st = card_overall[cname]
                st["offers"] += 1
                if cname in mp_set:
                    st["is_mp_only"] = True
                if picked == cname:
                    st["picks"] += 1
                elif skipped:
                    st["skips"] += 1
                ep_offered.add(cname)
                if picked == cname:
                    ep_picked.add(cname)

                stc = card_by_char[(cname, ch)]
                stc["offers"] += 1
                if picked == cname:
                    stc["picks"] += 1
                elif skipped:
                    stc["skips"] += 1
                ep_offered_char.add((cname, ch))
                if picked == cname:
                    ep_picked_char.add((cname, ch))

                sts = card_by_seat[(cname, ns)]
                sts["offers"] += 1
                if picked == cname:
                    sts["picks"] += 1
                elif skipped:
                    sts["skips"] += 1
                ep_offered_seat.add((cname, ns))
                if picked == cname:
                    ep_picked_seat.add((cname, ns))

        for cname in ep_offered:
            st = card_overall[cname]
            if cname in ep_picked:
                st["pick_ep_n"] += 1
                st["pick_ep_w"] += int(won)
            else:
                st["skip_ep_n"] += 1
                st["skip_ep_w"] += int(won)
        for ck in ep_offered_char:
            stc = card_by_char[ck]
            if ck in ep_picked_char:
                stc["pick_ep_n"] += 1
                stc["pick_ep_w"] += int(won)
            else:
                stc["skip_ep_n"] += 1
                stc["skip_ep_w"] += int(won)
        for sk in ep_offered_seat:
            sts = card_by_seat[sk]
            if sk in ep_picked_seat:
                sts["pick_ep_n"] += 1
                sts["pick_ep_w"] += int(won)
            else:
                sts["skip_ep_n"] += 1
                sts["skip_ep_w"] += int(won)

        for cname_mp, cnt in (d.get("mp_cards_played_names") or {}).items():
            mp_only_played[str(cname_mp)] += int(cnt)
            card_overall[str(cname_mp)]["is_mp_only"] = True

        # Final decks
        for dk in d.get("final_decks", ()):
            nc = int(dk.get("n_cards", 0))
            if nc <= 0:
                continue
            nu = int(dk.get("n_upgraded", 0))
            ncu = int(dk.get("n_curses", 0))
            nrem = int(dk.get("removals", 0))
            deck_sizes.append(float(nc))
            deck_upg_rates.append(nu / nc)
            deck_curses.append(float(ncu))
            deck_removals.append(float(nrem))
            for rar, rcnt in (dk.get("by_rarity") or {}).items():
                rarity_totals[str(rar)] += int(rcnt)
            deck_by_char[str(dk.get("ch", "UNKNOWN"))].append(
                {"n_cards": nc, "upg_rate": nu / nc, "curses": ncu, "removals": nrem}
            )

        # Route counts
        rc = d.get("route_counts") or {}
        for rname, rcnt in rc.items():
            route_totals[str(rname)] += int(rcnt)
        for key in ("Elite", "RestSite", "Shop", "Event"):
            b = _bin_count(int(rc.get(key, 0)))
            route_bins[key][b][0] += 1
            route_bins[key][b][1] += int(won)

        # Campfire choices
        for rst in d.get("rest_choices", ()):
            opt = str(rst.get("opt", "OTHER"))
            hpr = float(rst.get("hp_ratio", 1.0))
            rest_overall[opt] += 1
            rest_by_hp_bin[_bin_hp(hpr)][opt] += 1

        # Relics (episode-level presence across team)
        ep_relics: set[str] = set()
        for rel_s in d.get("final_relics", ()):
            for rn in rel_s.get("relics", ()):
                ep_relics.add(str(rn))
        for rn in ep_relics:
            relic_ep[rn][0] += 1
            relic_ep[rn][1] += int(won)

        # Potions
        for pu in d.get("potion_uses", ()):
            pot_total_uses += 1
            if bool(pu.get("is_boss", False)):
                pot_boss_uses += 1
            pot_by_tgt[str(pu.get("tgt_kind", "self"))] += 1
        pot_discards += int(d.get("potion_discards", 0))
        unused_p = int(d.get("potions_unused_at_end", 0))
        if won:
            pot_unused_on_win.append(unused_p)
        else:
            pot_unused_on_loss.append(unused_p)

    # Format card draft rows
    def _finalize_card_row(name: str, st: Mapping[str, Any], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        off = int(st["offers"])
        pk = int(st["picks"])
        skp = int(st["skips"])
        pn = int(st["pick_ep_n"])
        pw = int(st["pick_ep_w"])
        sn = int(st["skip_ep_n"])
        sw = int(st["skip_ep_w"])
        pwr = pw / pn if pn > 0 else None
        swr = sw / sn if sn > 0 else None
        dpp = 100.0 * (pwr - swr) if (pwr is not None and swr is not None) else None
        row: dict[str, Any] = {
            "card": name,
            "offers": off,
            "picks": pk,
            "pick_rate": round(pk / off, 4) if off > 0 else None,
            "skip_rate": round(skp / off, 4) if off > 0 else None,
            "pick_ep_n": pn,
            "pick_ep_wr": round(pwr, 4) if pwr is not None else None,
            "not_pick_ep_n": sn,
            "not_pick_ep_wr": round(swr, 4) if swr is not None else None,
            "delta_pp": round(dpp, 2) if dpp is not None else None,
            "low_n": (pn < min_n or sn < min_n),
        }
        if extra:
            row.update(extra)
        return row

    card_rows_all = [
        _finalize_card_row(c, st, {"is_mp_only": bool(st["is_mp_only"]), "mp_played": int(mp_only_played.get(c, 0))})
        for c, st in sorted(card_overall.items(), key=lambda x: (-x[1]["offers"], x[0]))
    ]
    card_rows_by_char = [
        _finalize_card_row(c, st, {"character": ch})
        for (c, ch), st in sorted(card_by_char.items(), key=lambda x: (x[0][1], -x[1]["offers"], x[0][0]))
    ]
    card_rows_by_seat = [
        _finalize_card_row(c, st, {"n_seats": ns})
        for (c, ns), st in sorted(card_by_seat.items(), key=lambda x: (x[0][1], -x[1]["offers"], x[0][0]))
    ]
    mp_only_cards_rows = [r for r in card_rows_all if r["is_mp_only"]]

    # Format final deck summary
    tot_cards_rar = max(1, sum(rarity_totals.values()))
    deck_summary = {
        "n_seat_decks": len(deck_sizes),
        "mean_deck_size": round(_mean(deck_sizes), 2) if deck_sizes else None,
        "mean_upgrade_rate": round(_mean(deck_upg_rates), 4) if deck_upg_rates else None,
        "mean_curses": round(_mean(deck_curses), 3) if deck_curses else None,
        "mean_removals": round(_mean(deck_removals), 3) if deck_removals else None,
        "rarity_shares": {k: round(v / tot_cards_rar, 4) for k, v in sorted(rarity_totals.items())},
        "by_char": {
            ch: {
                "n": len(lst),
                "mean_deck_size": round(_mean([x["n_cards"] for x in lst]), 2),
                "mean_upgrade_rate": round(_mean([x["upg_rate"] for x in lst]), 4),
                "mean_curses": round(_mean([x["curses"] for x in lst]), 3),
                "mean_removals": round(_mean([x["removals"] for x in lst]), 3),
            }
            for ch, lst in sorted(deck_by_char.items())
        },
    }

    # Format route summary
    route_summary = {
        "mean_per_ep": {k: round(v / max(1, total_eps), 2) for k, v in sorted(route_totals.items())},
        "wr_by_count_bin": {
            key: {
                b: {
                    "n": cnt_w[0],
                    "wins": cnt_w[1],
                    "wr": round(cnt_w[1] / cnt_w[0], 4) if cnt_w[0] > 0 else None,
                    "low_n": cnt_w[0] < min_n,
                }
                for b, cnt_w in sorted(bins.items())
            }
            for key, bins in route_bins.items()
        },
    }

    # Format campfire summary
    tot_rest = max(1, sum(rest_overall.values()))
    campfire_summary = {
        "total_choices": sum(rest_overall.values()),
        "overall_counts": dict(rest_overall),
        "overall_shares": {k: round(v / tot_rest, 4) for k, v in sorted(rest_overall.items())},
        "by_hp_bin": {
            hb: {
                "n": sum(cnts.values()),
                "counts": dict(cnts),
                "shares": {k: round(v / max(1, sum(cnts.values())), 4) for k, v in sorted(cnts.items())},
                "low_n": sum(cnts.values()) < min_n,
            }
            for hb in ("<40%", "40-70%", ">=70%")
            for cnts in [rest_by_hp_bin.get(hb, Counter())]
        },
    }

    # Format relic summary
    relic_rows = []
    for rn, (n_own, w_own) in sorted(relic_ep.items(), key=lambda x: (-x[1][0], x[0])):
        n_not = total_eps - n_own
        w_not = total_wins - w_own
        wr_own = w_own / n_own if n_own > 0 else None
        wr_not = w_not / n_not if n_not > 0 else None
        dpp = 100.0 * (wr_own - wr_not) if (wr_own is not None and wr_not is not None) else None
        relic_rows.append(
            {
                "relic": rn,
                "n_owned": n_own,
                "own_rate": round(n_own / max(1, total_eps), 4),
                "wr_owned": round(wr_own, 4) if wr_own is not None else None,
                "n_not_owned": n_not,
                "wr_not_owned": round(wr_not, 4) if wr_not is not None else None,
                "delta_pp": round(dpp, 2) if dpp is not None else None,
                "low_n": (n_own < min_n or n_not < min_n),
            }
        )

    # Format potion summary
    potion_summary = {
        "total_uses": pot_total_uses,
        "uses_per_ep": round(pot_total_uses / max(1, total_eps), 2),
        "boss_uses": pot_boss_uses,
        "boss_use_share": round(pot_boss_uses / pot_total_uses, 4) if pot_total_uses > 0 else None,
        "by_target": dict(pot_by_tgt),
        "discards": pot_discards,
        "discards_per_ep": round(pot_discards / max(1, total_eps), 2),
        "mean_unused_on_loss": round(_mean([float(x) for x in pot_unused_on_loss]), 2) if pot_unused_on_loss else None,
        "mean_unused_on_win": round(_mean([float(x) for x in pot_unused_on_win]), 2) if pot_unused_on_win else None,
    }

    return {
        "available": True,
        "n_episodes": total_eps,
        "card_draft_all": card_rows_all,
        "card_draft_by_char": card_rows_by_char,
        "card_draft_by_seat": card_rows_by_seat,
        "mp_only_cards": mp_only_cards_rows,
        "final_decks": deck_summary,
        "route": route_summary,
        "campfire": campfire_summary,
        "relics": relic_rows,
        "potions": potion_summary,
    }


def compute_milestone_curve(
    groups: Mapping[str, Mapping[str, Any]],
    milestone_order: Sequence[str],
) -> list[dict[str, Any]]:
    """Compute paired milestone progression curve across `milestone_order`."""
    present = [gid for gid in milestone_order if gid in groups and groups[gid]["records"]]
    if not present:
        return []
    # Find common paired seeds per seat across all milestones in the curve
    common_by_seat: dict[int, set[tuple[int, str]]] = {}
    for ns in (1, 2, 3, 4):
        sets_ns = [
            {k for k, r in groups[gid]["records"].items() if k[0] == ns and _is_valid(r)}
            for gid in present
        ]
        if sets_ns and all(len(s) > 0 for s in sets_ns):
            common_by_seat[ns] = set.intersection(*sets_ns)

    rows: list[dict[str, Any]] = []
    for gid in present:
        g = groups[gid]
        recs = g["records"]
        row: dict[str, Any] = {
            "id": gid,
            "label": g["label"],
            "urows_m": g.get("urows_m"),
            "seats": {},
        }
        all_paired_recs: list[Mapping[str, Any]] = []
        for ns, keys in sorted(common_by_seat.items()):
            rs = [recs[k] for k in sorted(keys)]
            w = sum(1 for r in rs if _is_win(r))
            lo, hi = wilson_ci(w, len(rs))
            row["seats"][f"s{ns}"] = {
                "n": len(rs),
                "wins": w,
                "wr": round(w / len(rs), 4) if rs else None,
                "ci95": [round(lo, 4), round(hi, 4)] if rs else None,
            }
            all_paired_recs.extend(rs)
        coop = compute_coop_behavior_metrics(all_paired_recs)
        row["mend_rate"] = coop.get("mend_rate")
        row["treasure_collision_rate"] = coop.get("treasure_collision_rate")
        row["fresh_vuln_play_rate"] = coop.get("fresh_vuln_play_rate")
        row["vuln_order_yield_rate"] = coop.get("vuln_order_yield_rate")
        rows.append(row)
    return rows


# ============================================================================
# Full Report Orchestrator, CSV Exporter, Markdown Renderer & Optional Plots
# ============================================================================


def build_full_report(suite: Mapping[str, Any], *, min_n: int = 30) -> dict[str, Any]:
    groups = suite["groups"]
    overviews = {gid: compute_group_overview(g["records"]) for gid, g in groups.items()}
    comparisons = compute_paired_comparisons_with_holm(groups, suite.get("comparisons", ()))
    curve = compute_milestone_curve(groups, suite.get("milestone_order", ()))

    primary_id = str(suite.get("primary_id", ""))
    m1_id = str(suite.get("m1_id", ""))
    char_by_group: dict[str, Any] = {}
    death_boss_by_group: dict[str, Any] = {}
    detail_by_group: dict[str, Any] = {}
    for gid in [x for x in (primary_id, m1_id, suite.get("b2_id", "")) if x and x in groups]:
        g = groups[gid]
        char_by_group[gid] = compute_character_analysis(g["records"], g["details"], min_n=min_n)
        death_boss_by_group[gid] = compute_death_and_boss_analysis(g["records"], g["details"], min_n=min_n)
        detail_by_group[gid] = compute_detailed_gameplay_diagnostics(g["details"], min_n=min_n)

    # Behavior diff: primary vs M1 4M
    behavior_diff: list[dict[str, Any]] = []
    if primary_id in overviews and m1_id in overviews:
        c_p = overviews[primary_id]["coop_behavior"]
        c_m = overviews[m1_id]["coop_behavior"]
        metric_specs = (
            ("mend_rate", "MEND 率 (MEND / Rest 决策)", True),
            ("mend_target_hp_mean", "MEND 目标队友平均 HP", True),
            ("mend_target_hp_ge80_frac", "MEND 目标 HP≥80% 占比", True),
            ("treasure_collision_rate", "宝箱投票撞车率", True),
            ("potion_ally_share_of_player", "药水给队友占比 (队友/(自+队友))", True),
            ("pre_vuln_attack_waste_rate", "易伤前抢攻浪费率", True),
            ("vuln_order_yield_rate", "易伤让序率 (vuln_order_yield)", True),
            ("fresh_vuln_play_rate", "无易伤时打出易伤牌率", True),
            ("fresh_weak_play_rate", "无虚弱时打出虚弱牌率", True),
            ("team_buff_target_valid_rate", "团队 Buff 目标合理率", True),
            ("ally_target_prob_spread_med", "队友目标概率差中位数 (spread)", False),
            ("mp_only_pick_rate", "多人专属卡选取率", True),
            ("mp_only_play_rate", "多人专属卡手牌打出率", True),
        )
        for key, label, is_pct in metric_specs:
            vp = c_p.get(key)
            vm = c_m.get(key)
            diff = (100.0 * (vp - vm) if is_pct else (vp - vm)) if (vp is not None and vm is not None) else None
            behavior_diff.append(
                {
                    "metric": key,
                    "label": label,
                    "is_pct": is_pct,
                    "primary": vp,
                    "m1_4m": vm,
                    "diff": round(diff, 3) if diff is not None else None,
                }
            )

    return {
        "title": suite["title"],
        "min_n": int(min_n),
        "primary_id": primary_id,
        "m1_id": m1_id,
        "b2_id": suite.get("b2_id", ""),
        "overviews": overviews,
        "comparisons_holm": comparisons,
        "milestone_curve": curve,
        "character_analysis": char_by_group,
        "death_boss_analysis": death_boss_by_group,
        "detailed_diagnostics": detail_by_group,
        "behavior_diff_vs_m1": behavior_diff,
    }


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def export_csv_tables(report: Mapping[str, Any], tables_dir: Path) -> list[str]:
    written: list[str] = []

    # 1. win_rates.csv
    wr_rows = []
    for gid, ov in report["overviews"].items():
        for sk, st in ov["by_seat"].items():
            ci = st.get("ci95") or [None, None]
            wr_rows.append(
                {
                    "group": gid,
                    "seat": sk,
                    "n_valid": st["n_valid"],
                    "wins": st["wins"],
                    "win_rate": st["win_rate"],
                    "ci95_lo": ci[0],
                    "ci95_hi": ci[1],
                    "error_rate": st["error_rate"],
                    "mean_floor": st["mean_floor"],
                    "median_floor": st["median_floor"],
                }
            )
    p = tables_dir / "win_rates.csv"
    _write_csv(p, ["group", "seat", "n_valid", "wins", "win_rate", "ci95_lo", "ci95_hi", "error_rate", "mean_floor", "median_floor"], wr_rows)
    written.append(p.name)

    # 2. mcnemar_holm.csv
    mc_rows = []
    for comp in report["comparisons_holm"]:
        for sk, st in comp["per_seat"].items():
            mc_rows.append({"comparison": comp["name"], "scope": sk, **st})
        mc_rows.append({"comparison": comp["name"], "scope": "overall", **comp["overall"]})
    p = tables_dir / "mcnemar_holm.csv"
    _write_csv(
        p,
        ["comparison", "scope", "n_paired", "cand_wr", "base_wr", "delta_pp", "b_cand_only", "c_base_only", "p_two_sided", "p_holm"],
        mc_rows,
    )
    written.append(p.name)

    # 3. milestone_curve.csv
    cur_rows = []
    for m in report["milestone_curve"]:
        r = {"id": m["id"], "label": m["label"], "urows_m": m.get("urows_m"), "mend_rate": m.get("mend_rate"), "fresh_vuln_play_rate": m.get("fresh_vuln_play_rate")}
        for ns in (1, 2, 3, 4):
            s_d = m["seats"].get(f"s{ns}", {})
            r[f"s{ns}_wr"] = s_d.get("wr")
            r[f"s{ns}_n"] = s_d.get("n")
        cur_rows.append(r)
    p = tables_dir / "milestone_curve.csv"
    _write_csv(p, ["id", "label", "urows_m", "s1_wr", "s1_n", "s2_wr", "s2_n", "s3_wr", "s3_n", "s4_wr", "s4_n", "mend_rate", "fresh_vuln_play_rate"], cur_rows)
    written.append(p.name)

    # 4. Primary character stats + pair matrix + cards + relics + boss pass rates
    pid = report["primary_id"]
    if pid in report["character_analysis"]:
        ca = report["character_analysis"][pid]
        c_rows = []
        for ch, d in ca["per_character"].items():
            c_rows.append(
                {
                    "character": ch,
                    "overall_n": d["overall_n"],
                    "overall_wr": d["overall_wr"],
                    "solo_n": d["solo_n"],
                    "solo_wr": d["solo_wr"],
                    "mp_with_n": d["mp_with_n"],
                    "mp_with_wr": d["mp_with_wr"],
                    "mp_without_wr": d["mp_without_wr"],
                    "mp_contribution_pp": d["mp_contribution_pp"],
                    "s2_n": d["by_seat"]["s2"]["n"],
                    "s2_wr": d["by_seat"]["s2"]["wr"],
                    "s3_n": d["by_seat"]["s3"]["n"],
                    "s3_wr": d["by_seat"]["s3"]["wr"],
                    "s4_n": d["by_seat"]["s4"]["n"],
                    "s4_wr": d["by_seat"]["s4"]["wr"],
                    "mean_death_floor": d["mean_death_floor"],
                }
            )
        p = tables_dir / "char_stats.csv"
        _write_csv(p, list(c_rows[0].keys()) if c_rows else ["character"], c_rows)
        written.append(p.name)

        pm_rows = []
        for c1 in CHARS:
            for c2 in CHARS:
                cell = ca["pair_matrix_mp"][c1][c2]
                pm_rows.append({"char_a": c1, "char_b": c2, "n": cell["n"], "wins": cell["wins"], "wr": cell["wr"], "low_n": cell["low_n"]})
        p = tables_dir / "char_pair_matrix.csv"
        _write_csv(p, ["char_a", "char_b", "n", "wins", "wr", "low_n"], pm_rows)
        written.append(p.name)

    if pid in report["detailed_diagnostics"] and report["detailed_diagnostics"][pid].get("available"):
        dd = report["detailed_diagnostics"][pid]
        p = tables_dir / "card_draft_all.csv"
        _write_csv(
            p,
            ["card", "is_mp_only", "offers", "picks", "pick_rate", "skip_rate", "pick_ep_n", "pick_ep_wr", "not_pick_ep_n", "not_pick_ep_wr", "delta_pp", "mp_played", "low_n"],
            dd["card_draft_all"],
        )
        written.append(p.name)

        p = tables_dir / "card_draft_by_char.csv"
        _write_csv(
            p,
            ["character", "card", "offers", "picks", "pick_rate", "skip_rate", "pick_ep_n", "pick_ep_wr", "not_pick_ep_n", "not_pick_ep_wr", "delta_pp", "low_n"],
            dd["card_draft_by_char"],
        )
        written.append(p.name)

        p = tables_dir / "card_draft_by_seat.csv"
        _write_csv(
            p,
            ["n_seats", "card", "offers", "picks", "pick_rate", "skip_rate", "pick_ep_n", "pick_ep_wr", "not_pick_ep_n", "not_pick_ep_wr", "delta_pp", "low_n"],
            dd["card_draft_by_seat"],
        )
        written.append(p.name)

        p = tables_dir / "relic_stats.csv"
        _write_csv(p, ["relic", "n_owned", "own_rate", "wr_owned", "n_not_owned", "wr_not_owned", "delta_pp", "low_n"], dd["relics"])
        written.append(p.name)

    if pid in report["death_boss_analysis"]:
        p = tables_dir / "boss_pass_rates.csv"
        _write_csv(p, ["boss", "entered", "passed", "pass_rate", "low_n"], report["death_boss_analysis"][pid]["boss_pass_rates"])
        written.append(p.name)

    if report["behavior_diff_vs_m1"]:
        p = tables_dir / "coop_behavior_diff.csv"
        _write_csv(p, ["metric", "label", "primary", "m1_4m", "diff"], report["behavior_diff_vs_m1"])
        written.append(p.name)

    return written


def render_markdown_report(report: Mapping[str, Any]) -> str:
    min_n = int(report["min_n"])
    pid = str(report["primary_id"])
    mid = str(report["m1_id"])
    bid = str(report["b2_id"])
    L: list[str] = []

    L.append(f"# {report['title']}\n")
    L.append(f"> **统计口径**：所有对比均按同 `(n_seats, seed)` 严格配对；胜率附 95% Wilson 置信区间；McNemar 精确检验附 Holm-Bonferroni 多重比较校正；小样本单元（`n < {min_n}`）明确标 `n` 且不下结论。\n")

    # ---------------- Page 1: Executive Summary ----------------
    L.append("## 0. 一页结论摘要（Executive Summary）\n")
    prim_comp_m1 = next((c for c in report["comparisons_holm"] if c["cand_id"] == pid and c["base_id"] == mid), None)
    prim_comp_b2 = next((c for c in report["comparisons_holm"] if c["cand_id"] == pid and c["base_id"] == bid), None)
    if prim_comp_m1 is not None:
        ov = prim_comp_m1["overall"]
        L.append(
            f"- **主对照 `{pid}` vs `{mid}`（配对 `n={ov['n_paired']}`）**：总胜率 **{_fmt_pct(ov['cand_wr'])}** vs **{_fmt_pct(ov['base_wr'])}**（**{_fmt_pp(ov['delta_pp'])}**，McNemar `b/c={ov['b_cand_only']}/{ov['c_base_only']}`，`p={_fmt_p(ov['p_two_sided'])}`，Holm 校正 `p_holm={_fmt_p(ov['p_holm'])}`）。"
        )
        seat_bits = [
            f"{sk}: {_fmt_pct(st['cand_wr'])} vs {_fmt_pct(st['base_wr'])} ({_fmt_pp(st['delta_pp'])}, p_holm={_fmt_p(st['p_holm'])})"
            for sk, st in prim_comp_m1["per_seat"].items()
        ]
        L.append(f"  - 分座位数：{' | '.join(seat_bits)}")
    if prim_comp_b2 is not None:
        ov2 = prim_comp_b2["overall"]
        L.append(
            f"- **相对单人基线 `{pid}` vs `{bid}`（配对 `n={ov2['n_paired']}`）**：总胜率 **{_fmt_pct(ov2['cand_wr'])}** vs **{_fmt_pct(ov2['base_wr'])}**（**{_fmt_pp(ov2['delta_pp'])}**，`p_holm={_fmt_p(ov2['p_holm'])}`）。"
        )
    for comp in report["comparisons_holm"]:
        if "comm-off" in comp["name"] or "ZSC" in comp["name"]:
            ovk = comp["overall"]
            L.append(
                f"- **{comp['name']}（配对 `n={ovk['n_paired']}`）**：{_fmt_pct(ovk['cand_wr'])} vs {_fmt_pct(ovk['base_wr'])}（**{_fmt_pp(ovk['delta_pp'])}**，`p_holm={_fmt_p(ovk['p_holm'])}`）。"
            )
    if report["behavior_diff_vs_m1"]:
        top_shifts = [b for b in report["behavior_diff_vs_m1"] if b["diff"] is not None]
        top_shifts.sort(key=lambda x: abs(float(x["diff"])), reverse=True)
        if top_shifts:
            shift_strs = []
            for b in top_shifts[:4]:
                diff_txt = _fmt_pp(b["diff"]) if b["is_pct"] else f"{float(b['diff']):+.4f}"
                shift_strs.append(f"{b['label']} ({diff_txt})")
            L.append(f"- **PPO 相对 M1 4M 最显著行为变化**：{'；'.join(shift_strs)}。")
    if pid in report["character_analysis"]:
        ca_p = report["character_analysis"][pid]["per_character"]
        valid_chars = [d for d in ca_p.values() if not d["low_n"] and d["mp_contribution_pp"] is not None]
        if valid_chars:
            best_c = max(valid_chars, key=lambda x: float(x["mp_contribution_pp"]))
            worst_c = min(valid_chars, key=lambda x: float(x["mp_contribution_pp"]))
            L.append(
                f"- **角色多人贡献（`n≥{min_n}`）**：最高 `{best_c['character']}`（含该角色胜率 {_fmt_pct(best_c['mp_with_wr'])}，贡献 {_fmt_pp(best_c['mp_contribution_pp'])}）；最低 `{worst_c['character']}`（{_fmt_pct(worst_c['mp_with_wr'])}，贡献 {_fmt_pp(worst_c['mp_contribution_pp'])}）。"
            )
    L.append("\n---\n")

    # ---------------- Section 1: Win Rates & Paired McNemar + Holm ----------------
    L.append("## 1. 胜率总览（Wilson 95% CI）与配对 McNemar + Holm 校正\n")
    L.append("| 配置组 | s1 胜率 [95% CI] (n) | s2 胜率 [95% CI] (n) | s3 胜率 [95% CI] (n) | s4 胜率 [95% CI] (n) | 多人合并 (s2–s4) |")
    L.append("|---|---|---|---|---|---|")
    for gid, ov in report["overviews"].items():
        cells = []
        for ns in (1, 2, 3, 4):
            st = ov["by_seat"].get(f"s{ns}")
            if st and st["n_valid"] > 0:
                ci = st["ci95"]
                cells.append(f"{_fmt_pct(st['win_rate'])} [{_fmt_pct(ci[0], 1)}, {_fmt_pct(ci[1], 1)}] ({_fmt_n_tag(st['n_valid'], min_n)})")
            else:
                cells.append("—")
        mp = ov["mp_combined"]
        mp_cell = f"{_fmt_pct(mp['win_rate'])} (n={mp['n_valid']})" if mp["n_valid"] > 0 else "—"
        L.append(f"| `{gid}` | " + " | ".join(cells) + f" | {mp_cell} |")

    L.append("\n### 1.1 配对 McNemar 检验（附 Holm-Bonferroni 校正）\n")
    L.append("| 对比 | 范围 | 配对 n | 候选胜率 | 基线胜率 | 差值 | b / c | 原始 p | Holm p |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for comp in report["comparisons_holm"]:
        for sk, st in comp["per_seat"].items():
            sig = " **" if (st["p_holm"] is not None and st["p_holm"] < 0.05) else ""
            L.append(
                f"| {comp['name']} | `{sk}` | {_fmt_n_tag(st['n_paired'], min_n)} | {_fmt_pct(st['cand_wr'])} | {_fmt_pct(st['base_wr'])} | "
                f"{_fmt_pp(st['delta_pp'])} | {st['b_cand_only']}/{st['c_base_only']} | {_fmt_p(st['p_two_sided'])} | {_fmt_p(st['p_holm'])}{sig} |"
            )
        ov = comp["overall"]
        sig = " **" if (ov["p_holm"] is not None and ov["p_holm"] < 0.05) else ""
        L.append(
            f"| **{comp['name']}** | **overall** | **{ov['n_paired']}** | **{_fmt_pct(ov['cand_wr'])}** | **{_fmt_pct(ov['base_wr'])}** | "
            f"**{_fmt_pp(ov['delta_pp'])}** | {ov['b_cand_only']}/{ov['c_base_only']} | {_fmt_p(ov['p_two_sided'])} | **{_fmt_p(ov['p_holm'])}{sig}** |"
        )

    # ---------------- Section 2: Milestone Curve ----------------
    if report["milestone_curve"]:
        L.append("\n## 2. Milestone 训练曲线（同种子配对）\n")
        L.append("| Milestone | s1 | s2 | s3 | s4 | MEND 率 | 宝箱撞车率 | Fresh-Vuln 率 | Vuln 让序率 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in report["milestone_curve"]:
            sc = []
            for ns in (1, 2, 3, 4):
                sd = m["seats"].get(f"s{ns}")
                sc.append(f"{_fmt_pct(sd['wr'])} (n={sd['n']})" if sd and sd["n"] > 0 else "—")
            L.append(
                f"| `{m['label']}` | {' | '.join(sc)} | {_fmt_pct(m.get('mend_rate'))} | "
                f"{_fmt_pct(m.get('treasure_collision_rate'))} | {_fmt_pct(m.get('fresh_vuln_play_rate'))} | {_fmt_pct(m.get('vuln_order_yield_rate'))} |"
            )

    # ---------------- Section 3: Per-Character & Pairwise Matrix ----------------
    if pid in report["character_analysis"]:
        ca = report["character_analysis"][pid]
        L.append(f"\n## 3. 按角色统计与组合协同矩阵（`{pid}`）\n")
        L.append("| 角色 | 总体胜率 (n) | 单人 s1 | 多人出场胜率 | 不含该角色 | 贡献差值 | s2 胜率 | s3 胜率 | s4 胜率 | 平均死亡层 | Top 击杀敌人 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for ch in CHARS:
            d = ca["per_character"][ch]
            s2 = d["by_seat"]["s2"]
            s3 = d["by_seat"]["s3"]
            s4 = d["by_seat"]["s4"]
            tk = ", ".join(f"{nm}({cnt})" for nm, cnt in d["top_killers"][:3]) or "—"
            L.append(
                f"| **{ch}** | {_fmt_pct(d['overall_wr'])} ({_fmt_n_tag(d['overall_n'], min_n)}) | "
                f"{_fmt_pct(d['solo_wr'])} ({_fmt_n_tag(d['solo_n'], min_n)}) | "
                f"{_fmt_pct(d['mp_with_wr'])} ({_fmt_n_tag(d['mp_with_n'], min_n)}) | {_fmt_pct(d['mp_without_wr'])} | "
                f"{_fmt_pp(d['mp_contribution_pp'])} | "
                f"{_fmt_pct(s2['wr'])} ({_fmt_n_tag(s2['n'], min_n)}) | "
                f"{_fmt_pct(s3['wr'])} ({_fmt_n_tag(s3['n'], min_n)}) | "
                f"{_fmt_pct(s4['wr'])} ({_fmt_n_tag(s4['n'], min_n)}) | "
                f"{d['mean_death_floor'] if d['mean_death_floor'] is not None else '—'} | {tk} |"
            )

        L.append(f"\n### 3.1 多人局（s2–s4）角色两两组合胜率矩阵（`n<{min_n}` 标灰不下结论）\n")
        L.append("| 角色 A \\ B | " + " | ".join(CHARS) + " |")
        L.append("|---|" + "|".join(["---:"] * len(CHARS)) + "|")
        for c1 in CHARS:
            row_cells = []
            for c2 in CHARS:
                cell = ca["pair_matrix_mp"][c1][c2]
                if cell["n"] == 0:
                    row_cells.append("—")
                elif cell["low_n"]:
                    row_cells.append(f"*{_fmt_pct(cell['wr'])} (n={cell['n']})*")
                else:
                    row_cells.append(f"**{_fmt_pct(cell['wr'])}** (n={cell['n']})")
            L.append(f"| **{c1}** | " + " | ".join(row_cells) + " |")

    # ---------------- Section 4: Floor Progression, Death Distribution & Boss Pass Rates ----------------
    if pid in report["death_boss_analysis"]:
        db = report["death_boss_analysis"][pid]
        L.append(f"\n## 4. 楼层推进、死亡分布与每幕 Boss 通过率（`{pid}`）\n")
        ov_p = report["overviews"][pid]["by_seat"]
        L.append("| 座位数 | 平均到达楼层 | 中位楼层 | 败局平均死亡楼层 | Act1 非Boss死 | Act1 Boss死 | Act2 非Boss死 | Act2 Boss死 | Act3 非Boss死 | Act3 Boss死 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sk, st in ov_p.items():
            bk = db["death_buckets_by_seat"].get(sk, {})
            L.append(
                f"| `{sk}` | {st['mean_floor']} | {st['median_floor']} | {st['mean_loss_floor']} | "
                f"{bk.get('Act1_NonBoss', 0)} | {bk.get('Act1_Boss', 0)} | {bk.get('Act2_NonBoss', 0)} | "
                f"{bk.get('Act2_Boss', 0)} | {bk.get('Act3_NonBoss', 0)} | {bk.get('Act3_Boss', 0)} |"
            )
        if db["top_team_killers"]:
            L.append("\n**Top 团灭敌人 / Boss**：" + "、".join(f"`{nm}` ({cnt})" for nm, cnt in db["top_team_killers"][:10]) + "\n")
        if db["act_boss_pass_rates"]:
            L.append("### 4.1 每幕 Boss 通过率\n")
            L.append("| 幕 | 遭遇次数 | 通过次数 | 通过率 [95% CI] |")
            L.append("|---|---:|---:|---:|")
            for ak, bv in db["act_boss_pass_rates"].items():
                ci = bv["ci95"] or [0.0, 0.0]
                L.append(f"| {ak} | {_fmt_n_tag(bv['entered'], min_n)} | {bv['passed']} | {_fmt_pct(bv['pass_rate'])} [{_fmt_pct(ci[0])}, {_fmt_pct(ci[1])}] |")

    # ---------------- Section 5: Collaboration & Behavioral Diff vs M1 4M ----------------
    L.append(f"\n## 5. 协作行为指标与 M1 4M 逐项差异\n")
    if report["behavior_diff_vs_m1"]:
        L.append(f"| 协作 / 行为指标 | `{pid}` | `{mid}` | 差异 (`{pid} - {mid}`) |")
        L.append("|---|---:|---:|---:|")
        for b in report["behavior_diff_vs_m1"]:
            vp_s = _fmt_pct(b["primary"]) if b["is_pct"] else (f"{b['primary']:.4f}" if b["primary"] is not None else "—")
            vm_s = _fmt_pct(b["m1_4m"]) if b["is_pct"] else (f"{b['m1_4m']:.4f}" if b["m1_4m"] is not None else "—")
            df_s = _fmt_pp(b["diff"]) if (b["is_pct"] and b["diff"] is not None) else (f"{b['diff']:+.4f}" if b["diff"] is not None else "—")
            L.append(f"| {b['label']} | {vp_s} | {vm_s} | **{df_s}** |")

    # ---------------- Section 6 & 7: Detailed Telemetry Deep-Dive ----------------
    dd = report["detailed_diagnostics"].get(pid, {})
    if dd.get("available"):
        L.append(f"\n## 6. 选牌（抓牌）与最终牌组诊断（`{pid}`，明细 `n={dd['n_episodes']}` 局）\n")
        dk = dd["final_decks"]
        rar_str = ", ".join(f"{k}: {_fmt_pct(v)}" for k, v in dk["rarity_shares"].items())
        L.append(
            f"- **最终牌组均值**（`{dk['n_seat_decks']}` 份个人牌组）：平均牌数 **{dk['mean_deck_size']}** 张，升级率 **{_fmt_pct(dk['mean_upgrade_rate'])}**，平均移除 **{dk['mean_removals']}** 次，平均诅咒 **{dk['mean_curses']}** 张。"
        )
        L.append(f"- **稀有度占比**：{rar_str}\n")

        L.append(f"### 6.1 高频提供卡牌选取与胜率对比（Top 20，`n<{min_n}` 标为仅参考）\n")
        L.append("| 卡牌 | MP专属 | 提供 | 选取 | 选取率 | 跳过率 | 选了胜率 (n) | 未选胜率 (n) | 胜率差 |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in dd["card_draft_all"][:20]:
            L.append(
                f"| `{r['card']}` | {'是' if r['is_mp_only'] else ''} | {r['offers']} | {r['picks']} | "
                f"{_fmt_pct(r['pick_rate'])} | {_fmt_pct(r['skip_rate'])} | "
                f"{_fmt_pct(r['pick_ep_wr'])} ({_fmt_n_tag(r['pick_ep_n'], min_n)}) | "
                f"{_fmt_pct(r['not_pick_ep_wr'])} ({_fmt_n_tag(r['not_pick_ep_n'], min_n)}) | {_fmt_pp(r['delta_pp'])} |"
            )

        if dd["mp_only_cards"]:
            L.append("\n### 6.2 多人专属卡选取与打出情况（Top 15）\n")
            L.append("| 多人专属卡 | 提供 | 选取 | 选取率 | 战斗打出次数 | 选了胜率 (n) | 胜率差 |")
            L.append("|---|---:|---:|---:|---:|---:|---:|")
            for r in dd["mp_only_cards"][:15]:
                L.append(
                    f"| `{r['card']}` | {r['offers']} | {r['picks']} | {_fmt_pct(r['pick_rate'])} | {r['mp_played']} | "
                    f"{_fmt_pct(r['pick_ep_wr'])} ({_fmt_n_tag(r['pick_ep_n'], min_n)}) | {_fmt_pp(r['delta_pp'])} |"
                )
        L.append("\n*(完整按角色与按人数拆分的卡牌表见 `tables/card_draft_by_char.csv` 与 `tables/card_draft_by_seat.csv`。)*")

        L.append(f"\n## 7. 路线、营火、遗物与药水诊断（`{pid}`）\n")
        rt = dd["route"]
        L.append("- **平均每局路线节点数**：" + ", ".join(f"{k}: {v}" for k, v in rt["mean_per_ep"].items()) + "\n")
        L.append("| 房间类型 | 0-1 次胜率 (n) | 2-3 次胜率 (n) | 4+ 次胜率 (n) |")
        L.append("|---|---:|---:|---:|")
        for key in ("Elite", "RestSite", "Shop", "Event"):
            bins = rt["wr_by_count_bin"].get(key, {})
            cells = []
            for b in ("0-1", "2-3", "4+"):
                bv = bins.get(b)
                cells.append(f"{_fmt_pct(bv['wr'])} ({_fmt_n_tag(bv['n'], min_n)})" if bv and bv["n"] > 0 else "—")
            L.append(f"| {key} | {' | '.join(cells)} |")

        cf = dd["campfire"]
        L.append(f"\n### 7.1 营火选择分布与当前 HP 关系（总计 `{cf['total_choices']}` 次）\n")
        L.append("| 当前 HP 区间 | n | HEAL | SMITH | MEND | 其他 |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for hb in ("<40%", "40-70%", ">=70%"):
            hd = cf["by_hp_bin"].get(hb, {"n": 0, "shares": {}})
            sh = hd["shares"]
            other_s = max(0.0, 1.0 - sh.get("HEAL", 0.0) - sh.get("SMITH", 0.0) - sh.get("MEND", 0.0)) if hd["n"] > 0 else 0.0
            L.append(
                f"| {hb} | {_fmt_n_tag(hd['n'], min_n)} | {_fmt_pct(sh.get('HEAL', 0.0))} | "
                f"{_fmt_pct(sh.get('SMITH', 0.0))} | {_fmt_pct(sh.get('MEND', 0.0))} | {_fmt_pct(other_s)} |"
            )

        pt = dd["potions"]
        L.append(
            f"\n### 7.2 药水使用时机与浪费\n"
            f"- 平均每局使用 **{pt['uses_per_ep']}** 瓶（总计 `{pt['total_uses']}` 瓶），其中 Boss 战使用占比 **{_fmt_pct(pt['boss_use_share'])}**；\n"
            f"- 目标分布：`{pt['by_target']}`；主动丢弃 `{pt['discards']}` 瓶（`{pt['discards_per_ep']}`/局）；\n"
            f"- 死亡时平均剩余未使用药水：**{pt['mean_unused_on_loss']}** 瓶（胜局结束剩余 `{pt['mean_unused_on_win']}` 瓶）。\n"
        )

        if dd["relics"]:
            L.append(f"### 7.3 高频遗物与胜率关系（Top 15，`n<{min_n}` 标为仅参考）\n")
            L.append("| 遗物 | 持有局数 | 持有率 | 持有胜率 | 未持有胜率 | 胜率差 |")
            L.append("|---|---:|---:|---:|---:|---:|")
            for r in dd["relics"][:15]:
                L.append(
                    f"| `{r['relic']}` | {_fmt_n_tag(r['n_owned'], min_n)} | {_fmt_pct(r['own_rate'])} | "
                    f"{_fmt_pct(r['wr_owned'])} | {_fmt_pct(r['wr_not_owned'])} | {_fmt_pp(r['delta_pp'])} |"
                )
    else:
        L.append("\n## 6–7. 明细遥测诊断\n> 未检测到 `.details.jsonl.gz` 侧车文件；在 `eval_mp_batched.py` 中启用 `--detailed-telemetry` 后可自动生成选牌、最终牌组、路线、营火、遗物、药水与击杀 Boss 诊断。\n")

    return "\n".join(L) + "\n"


def maybe_generate_plots(report: Mapping[str, Any], plots_dir: Path) -> list[str]:
    """Generate diagnostic PNG charts via matplotlib into `plots_dir` (graceful skip if unavailable)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return []

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    min_n = int(report["min_n"])
    pid = str(report["primary_id"])

    # 1. Win rate comparison bar chart across seats
    comp_gids = [g for g in (report["primary_id"], report["m1_id"], report["b2_id"]) if g and g in report["overviews"]]
    if comp_gids:
        seats = ["s1", "s2", "s3", "s4"]
        x = np.arange(len(seats))
        width = 0.8 / max(1, len(comp_gids))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for idx, gid in enumerate(comp_gids):
            ov = report["overviews"][gid]["by_seat"]
            ys = [100.0 * (ov[sk]["win_rate"] or 0.0) if sk in ov else 0.0 for sk in seats]
            errs_lo = [100.0 * ((ov[sk]["win_rate"] or 0.0) - ov[sk]["ci95"][0]) if (sk in ov and ov[sk]["ci95"]) else 0.0 for sk in seats]
            errs_hi = [100.0 * (ov[sk]["ci95"][1] - (ov[sk]["win_rate"] or 0.0)) if (sk in ov and ov[sk]["ci95"]) else 0.0 for sk in seats]
            ax.bar(x + (idx - (len(comp_gids) - 1) / 2.0) * width, ys, width, yerr=[errs_lo, errs_hi], capsize=3, label=gid)
        ax.set_xticks(x)
        ax.set_xticklabels(seats)
        ax.set_ylabel("Win Rate (%)")
        ax.set_title("Win Rate by Seat Count (95% Wilson CI)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        out_p = plots_dir / "win_rate_comparison.png"
        fig.tight_layout()
        fig.savefig(out_p, dpi=140)
        plt.close(fig)
        saved.append(out_p.name)

    # 2. Milestone learning curve
    if len(report["milestone_curve"]) >= 2:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        xs = list(range(len(report["milestone_curve"])))
        labels = [m["label"] for m in report["milestone_curve"]]
        for sk in ("s1", "s2", "s3", "s4"):
            pts = [(i, 100.0 * m["seats"][sk]["wr"]) for i, m in enumerate(report["milestone_curve"]) if sk in m["seats"] and m["seats"][sk]["wr"] is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=sk)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylabel("Win Rate (%)")
        ax.set_title("Paired Milestone Learning Curve")
        ax.legend()
        ax.grid(alpha=0.3)
        out_p = plots_dir / "milestone_curve.png"
        fig.tight_layout()
        fig.savefig(out_p, dpi=140)
        plt.close(fig)
        saved.append(out_p.name)

    # 3. 6x6 Character Pair Synergy Heatmap (grey out n < min_n!)
    if pid in report["character_analysis"]:
        pm = report["character_analysis"][pid]["pair_matrix_mp"]
        mat = np.full((len(CHARS), len(CHARS)), np.nan)
        fig, ax = plt.subplots(figsize=(6.8, 5.8))
        for i, c1 in enumerate(CHARS):
            for j, c2 in enumerate(CHARS):
                cell = pm[c1][c2]
                if cell["wr"] is not None and not cell["low_n"]:
                    mat[i, j] = 100.0 * cell["wr"]
        cmap = plt.cm.RdYlGn.copy()
        cmap.set_bad(color="#cccccc")
        im = ax.imshow(mat, cmap=cmap, vmin=20.0, vmax=80.0)
        ax.set_xticks(range(len(CHARS)))
        ax.set_yticks(range(len(CHARS)))
        ax.set_xticklabels(CHARS, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(CHARS, fontsize=8)
        for i, c1 in enumerate(CHARS):
            for j, c2 in enumerate(CHARS):
                cell = pm[c1][c2]
                if cell["n"] == 0:
                    txt = "—"
                else:
                    txt = f"{100.0 * cell['wr']:.0f}%\nn={cell['n']}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="#555555" if cell["low_n"] else "black")
        ax.set_title(f"{pid} Pairwise MP Win Rate (grey: n<{min_n})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="WR (%)")
        out_p = plots_dir / "char_pair_heatmap.png"
        fig.tight_layout()
        fig.savefig(out_p, dpi=140)
        plt.close(fig)
        saved.append(out_p.name)

    return saved


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generate comprehensive Run 4 multiplayer evaluation report")
    ap.add_argument("--manifest", type=Path, default=None, help="Path to suite manifest.json")
    ap.add_argument("--eval-dir", type=Path, default=None, help="Directory containing eval JSONLs (auto-discovery)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for report.md, report.json, tables/, plots/")
    ap.add_argument("--min-n", type=int, default=30, help="Small-sample threshold (default 30; cells < min-n flagged)")
    ap.add_argument("--plots", action="store_true", default=False, help="Also render matplotlib PNG charts into out-dir/plots/")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.manifest is not None:
        suite = load_suite_from_manifest(args.manifest)
    elif args.eval_dir is not None:
        suite = load_suite_from_dir(args.eval_dir)
    else:
        raise SystemExit("Provide either --manifest <manifest.json> or --eval-dir <dir>")

    report = build_full_report(suite, min_n=int(args.min_n))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = render_markdown_report(report)
    (out_dir / "report.md").write_text(md_text, encoding="utf-8")
    csvs = export_csv_tables(report, out_dir / "tables")
    plots = maybe_generate_plots(report, out_dir / "plots") if bool(args.plots) else []
    print(
        json.dumps(
            {
                "ok": True,
                "out_dir": str(out_dir),
                "report_md": str(out_dir / "report.md"),
                "report_json": str(out_dir / "report.json"),
                "csv_tables": csvs,
                "plots": plots,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
