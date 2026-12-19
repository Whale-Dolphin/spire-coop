#!/usr/bin/env python3
"""Paired McNemar comparison & M1 acceptance gate script for multiplayer SpireHost evaluations.

Compares candidate vs baseline JSONL files emitted by `eval_mp_zeroshot.py` (supports 1/2/3/4 seats).
Matches strictly on `(n_seats, seed)` and verifies identical `lineup` on every paired episode.

Usage examples:
  # Compare a single seat-count JSONL pair (e.g. M1 student vs 41M zero-shot on 4 seats):
  python compare_mp_mcnemar.py --candidate m1_s4.jsonl --baseline base41m_s4.jsonl --label-cand M1_6M --label-base Solo41M

  # Compare multiple seat-count JSONL files together & evaluate M1 acceptance gates:
  python compare_mp_mcnemar.py \
    --candidate m1_s1.jsonl m1_s2.jsonl m1_s3.jsonl m1_s4.jsonl \
    --baseline  b41_s1.jsonl b41_s2.jsonl b41_s3.jsonl b41_s4.jsonl \
    --check-m1-gates --out m1_vs_41m_report.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    z2 = z * z
    denom = 1.0 + z2 / n
    c = (p + z2 / (2.0 * n)) / denom
    h = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return (max(0.0, c - h), min(1.0, c + h))


def exact_mcnemar(b: int, c: int) -> dict[str, float]:
    """Exact binomial McNemar test on discordant pairs `(b, c)`.

    `b`: candidate WON & baseline LOST.
    `c`: baseline WON & candidate LOST.
    Returns:
      - `p_two_sided`: 2 * P(Bin(b+c, 0.5) <= min(b, c))
      - `p_one_sided_gain`: P(Bin(b+c, 0.5) >= b)  (tests candidate > baseline)
      - `p_one_sided_drop`: P(Bin(b+c, 0.5) >= c)  (tests candidate < baseline)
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


def load_jsonl_map(paths: Sequence[Path]) -> dict[tuple[int, str], dict[str, Any]]:
    """Load one or more `eval_mp_zeroshot.py` JSONL files into `(n_seats, seed) -> record`."""
    out: dict[tuple[int, str], dict[str, Any]] = {}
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
                out[(int(rec["n_seats"]), str(rec["seed"]))] = rec
    return out


def _is_valid(rec: Mapping[str, Any]) -> bool:
    return rec.get("outcome") in ("win", "loss")


def _is_win(rec: Mapping[str, Any]) -> bool:
    return rec.get("outcome") == "win"


def compare_paired_records(
    cand_map: Mapping[tuple[int, str], Mapping[str, Any]],
    base_map: Mapping[tuple[int, str], Mapping[str, Any]],
    *,
    label_cand: str = "candidate",
    label_base: str = "baseline",
    check_m1_gates: bool = False,
) -> dict[str, Any]:
    """Run paired McNemar comparison grouped by `n_seats` and overall."""
    common_keys = sorted(set(cand_map.keys()) & set(base_map.keys()))
    seats_present = sorted({k[0] for k in common_keys} | {k[0] for k in cand_map.keys()} | {k[0] for k in base_map.keys()})

    per_seat: dict[str, Any] = {}
    all_b = 0
    all_c = 0
    all_cand_w = 0
    all_base_w = 0
    all_both_valid = 0

    for ns in seats_present:
        c_recs = [v for (s, _), v in cand_map.items() if s == ns]
        b_recs = [v for (s, _), v in base_map.items() if s == ns]
        c_err = sum(1 for r in c_recs if not _is_valid(r))
        b_err = sum(1 for r in b_recs if not _is_valid(r))

        keys_ns = [k for k in common_keys if k[0] == ns]
        n_paired_total = len(keys_ns)
        n_both_valid = 0
        cand_wins = 0
        base_wins = 0
        both_win = 0
        both_loss = 0
        mc_b = 0  # cand win, base loss
        mc_c = 0  # base win, cand loss
        lineup_mismatches = 0

        for k in keys_ns:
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
            raise ValueError(f"Lineup mismatch on {lineup_mismatches} paired episode(s) for n_seats={ns}!")

        mc = exact_mcnemar(mc_b, mc_c)
        c_wr = cand_wins / n_both_valid if n_both_valid > 0 else None
        b_wr = base_wins / n_both_valid if n_both_valid > 0 else None
        delta_pp = 100.0 * (c_wr - b_wr) if (c_wr is not None and b_wr is not None) else None
        c_ci = wilson_ci(cand_wins, n_both_valid)
        b_ci = wilson_ci(base_wins, n_both_valid)
        c_err_rate = c_err / max(1, len(c_recs))
        b_err_rate = b_err / max(1, len(b_recs))

        per_seat[f"s{ns}"] = {
            "n_seats": ns,
            "cand_total": len(c_recs),
            "cand_errors": c_err,
            "cand_error_rate": round(c_err_rate, 4),
            "base_total": len(b_recs),
            "base_errors": b_err,
            "base_error_rate": round(b_err_rate, 4),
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
        all_b += mc_b
        all_c += mc_c
        all_cand_w += cand_wins
        all_base_w += base_wins
        all_both_valid += n_both_valid

    overall_mc = exact_mcnemar(all_b, all_c)
    ov_c_wr = all_cand_w / all_both_valid if all_both_valid > 0 else None
    ov_b_wr = all_base_w / all_both_valid if all_both_valid > 0 else None
    ov_delta = 100.0 * (ov_c_wr - ov_b_wr) if (ov_c_wr is not None and ov_b_wr is not None) else None

    rep: dict[str, Any] = {
        "label_cand": label_cand,
        "label_base": label_base,
        "per_seat": per_seat,
        "overall_paired": {
            "paired_both_valid": all_both_valid,
            "cand_wins": all_cand_w,
            "base_wins": all_base_w,
            "cand_wr": round(ov_c_wr, 4) if ov_c_wr is not None else None,
            "base_wr": round(ov_b_wr, 4) if ov_b_wr is not None else None,
            "delta_pp": round(ov_delta, 2) if ov_delta is not None else None,
            "mcnemar_b_cand_only": all_b,
            "mcnemar_c_base_only": all_c,
            "mcnemar_p_two_sided": round(overall_mc["p_two_sided"], 6),
            "mcnemar_p_one_sided_gain": round(overall_mc["p_one_sided_gain"], 6),
            "mcnemar_p_one_sided_drop": round(overall_mc["p_one_sided_drop"], 6),
        },
    }

    if check_m1_gates:
        gates: dict[str, Any] = {}
        # Gate 1: s1 drop <= 2.0 pp
        if "s1" in per_seat and per_seat["s1"]["delta_pp"] is not None:
            d1 = float(per_seat["s1"]["delta_pp"])
            gates["s1_non_regression"] = {
                "passed": d1 >= -2.0,
                "delta_pp": d1,
                "rule": "delta_pp >= -2.0 pp",
            }
        # Gate 2: s2 & s4 gain >= +5.0 pp AND McNemar p_two_sided < 0.05 (with b > c)
        for sk in ("s2", "s4"):
            if sk in per_seat and per_seat[sk]["delta_pp"] is not None:
                ds = float(per_seat[sk]["delta_pp"])
                p2 = float(per_seat[sk]["mcnemar_p_two_sided"])
                b_cnt = int(per_seat[sk]["mcnemar_b_cand_only"])
                c_cnt = int(per_seat[sk]["mcnemar_c_base_only"])
                gates[f"{sk}_significant_gain"] = {
                    "passed": (ds >= 5.0 and p2 < 0.05 and b_cnt > c_cnt),
                    "delta_pp": ds,
                    "p_two_sided": p2,
                    "rule": "delta_pp >= +5.0 pp AND p_two_sided < 0.05",
                }
        # Gate 3: error rate < 2% on all evaluated seat counts
        err_ok = all(float(v["cand_error_rate"]) < 0.02 for v in per_seat.values() if int(v["cand_total"]) > 0)
        gates["error_rate_lt_2pct"] = {
            "passed": err_ok,
            "per_seat_err": {k: v["cand_error_rate"] for k, v in per_seat.items()},
            "rule": "cand_error_rate < 0.02 on all seat counts",
        }
        gates["all_present_gates_passed"] = all(bool(v["passed"]) for v in gates.values())
        rep["m1_gates"] = gates

    return rep


def format_markdown_table(rep: Mapping[str, Any]) -> str:
    lc = rep["label_cand"]
    lb = rep["label_base"]
    lines = [
        f"| Seats | Paired Valid | {lb} WR | {lc} WR | Delta (pp) | b/c | p(2-sided) | p(gain) | {lc} Err |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sk, v in rep["per_seat"].items():
        b_s = f"{100*v['base_wr']:.1f}%" if v["base_wr"] is not None else "N/A"
        c_s = f"{100*v['cand_wr']:.1f}%" if v["cand_wr"] is not None else "N/A"
        d_s = f"{v['delta_pp']:+.2f}" if v["delta_pp"] is not None else "N/A"
        lines.append(
            f"| {sk} | {v['paired_both_valid']}/{v['paired_total']} | {b_s} | {c_s} | {d_s} | "
            f"{v['mcnemar_b_cand_only']}/{v['mcnemar_c_base_only']} | {v['mcnemar_p_two_sided']:.4g} | "
            f"{v['mcnemar_p_one_sided_gain']:.4g} | {100*v['cand_error_rate']:.1f}% |"
        )
    ov = rep["overall_paired"]
    b_s = f"{100*ov['base_wr']:.1f}%" if ov["base_wr"] is not None else "N/A"
    c_s = f"{100*ov['cand_wr']:.1f}%" if ov["cand_wr"] is not None else "N/A"
    d_s = f"{ov['delta_pp']:+.2f}" if ov["delta_pp"] is not None else "N/A"
    lines.append(
        f"| **ALL** | **{ov['paired_both_valid']}** | **{b_s}** | **{c_s}** | **{d_s}** | "
        f"**{ov['mcnemar_b_cand_only']}/{ov['mcnemar_c_base_only']}** | "
        f"**{ov['mcnemar_p_two_sided']:.4g}** | **{ov['mcnemar_p_one_sided_gain']:.4g}** | — |"
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Paired McNemar comparison for multiplayer SpireHost eval JSONL files")
    ap.add_argument("--candidate", type=Path, nargs="+", required=True, help="Candidate eval JSONL file(s)")
    ap.add_argument("--baseline", type=Path, nargs="+", required=True, help="Baseline eval JSONL file(s)")
    ap.add_argument("--label-cand", type=str, default="candidate")
    ap.add_argument("--label-base", type=str, default="baseline")
    ap.add_argument("--check-m1-gates", action="store_true", help="Evaluate M1 acceptance gates (READINESS §3.4)")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    args = ap.parse_args()

    cand_map = load_jsonl_map(args.candidate)
    base_map = load_jsonl_map(args.baseline)
    rep = compare_paired_records(
        cand_map,
        base_map,
        label_cand=args.label_cand,
        label_base=args.label_base,
        check_m1_gates=bool(args.check_m1_gates),
    )
    print(format_markdown_table(rep))
    if "m1_gates" in rep:
        print("\nM1 Gates:", json.dumps(rep["m1_gates"], indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0


__all__ = [
    "compare_paired_records",
    "exact_mcnemar",
    "format_markdown_table",
    "load_jsonl_map",
    "wilson_ci",
]

if __name__ == "__main__":
    raise SystemExit(main())
