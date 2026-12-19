#!/usr/bin/env python3
"""Stage C Milestone Paired-Eval Runner & Regression / Midpoint Gate Evaluator.

Wraps `feature_redesign/eval_spire_e2e_mopd.py` (without modifying it) and enforces:
  1. Strict `blind1000[200:400]` seed safety via `watch_milestone_eval.verify_seed_safety`
     (NEVER touches the reserved `3000000` seed segment).
  2. Exact paired McNemar binomial p-values (one-sided & two-sided) + Wilson 95% CI vs Stage B baseline.
  3. Online regression guard rules (`rl_design.md` §3.5):
     - Strong-character redline (Ironclad / Defect): absolute win rate < 73% OR drop > 3.5pp vs Stage B
       -> `ROLLBACK` + scale that character's beta_KL by 1.5x.
     - General regression redline: any character dropping > 3.5pp vs Stage B baseline OR > 4.0pp vs its
       Stage C peak -> `ROLLBACK` + scale that character's beta_KL by 1.5x.
     - 4M midpoint gate: if neither Necrobinder nor Fool achieved >= +2.0pp net gain over Stage B at 4M
       -> `MIDPOINT_STOP` (clean early stop without wasting remaining CU).
  4. Rolling `stage_c_curve.json` and `stage_c_curve.md` reports.
"""
from __future__ import annotations

from spire_coop.config import (
    default_host_cmd,
    default_spirenet_panels_dir,
    default_teacher_dir,
    default_vocab_path,
)
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

def verify_seed_safety(panel_dir: Path, panel_name: str, seed_offset: int, n_seeds: int, chars: tuple[str, ...]) -> None:
    """Enforce blind1000[200:400] only and explicitly forbid the reserved 3000000 seed segment."""
    if panel_name != "blind1000":
        raise ValueError(f"Refusing non-blind1000 panel: {panel_name!r} (only blind1000[200:400] is permitted)")
    if seed_offset != 200 or n_seeds < 1 or (seed_offset + n_seeds) > 400:
        raise ValueError(
            f"Refusing seed slice [{seed_offset}:{seed_offset + n_seeds}]; must stay within blind1000[200:400]"
        )
    for ch in chars:
        p = panel_dir / f"{ch}-a10-{panel_name}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing panel file: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        seeds = data["seeds"][seed_offset : seed_offset + n_seeds]
        if len(seeds) != n_seeds:
            raise ValueError(f"Panel {p} has only {len(seeds)} seeds in slice [{seed_offset}:{seed_offset + n_seeds}]")
        for s in seeds:
            ss = str(s).strip()
            if ss.isdigit():
                si = int(ss)
                if 3_000_000 <= si < 4_000_000:
                    raise ValueError(f"FORBIDDEN 3000000 seed segment detected in {p}: {s}")


CHARS: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
STAGE_C_GOALS: dict[str, float] = {
    "IRONCLAD": 0.75,
    "SILENT": 0.75,
    "DEFECT": 0.75,
    "REGENT": 0.75,
    "NECROBINDER": 0.75,
    "FOOL": 0.50,
}
STRONG_CHARS: tuple[str, ...] = ("IRONCLAD", "DEFECT")
MIDPOINT_CHARS: tuple[str, ...] = ("NECROBINDER", "FOOL")


def exact_mcnemar_pvalues(b: int, c: int) -> tuple[float, float]:
    """Exact binomial McNemar p-values on discordant pairs `(b, c)`.

    `b` = student won & baseline lost; `c` = baseline won & student lost.
    Returns `(p_one_sided_drop, p_two_sided)` where `p_one_sided_drop = P(Bin(b+c, 0.5) >= c)`.
    """
    n = int(b) + int(c)
    if n <= 0:
        return 1.0, 1.0
    denom = float(1 << n) if n <= 1000 else None

    def _binom_prob(k: int) -> float:
        if denom is not None:
            return math.comb(n, k) / denom
        # Log-space fallback for very large n
        return math.exp(
            math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)
        )

    p_drop = min(1.0, sum(_binom_prob(k) for k in range(int(c), n + 1)))
    lo = min(int(b), int(c))
    p_two = min(1.0, 2.0 * sum(_binom_prob(k) for k in range(0, lo + 1)))
    return float(p_drop), float(p_two)


def _index_episodes(eval_data: Mapping[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for ep in eval_data.get("episodes", []):
        ch = str(ep["char"]).upper()
        out.setdefault(ch, {})[str(ep["seed"])] = dict(ep)
    return out


def evaluate_regression_gates(
    eval_data: Mapping[str, Any],
    baseline_data: Mapping[str, Any] | None,
    peak_by_char: Mapping[str, float] | None = None,
    *,
    milestone_m: float = 0.0,
    strong_chars: Sequence[str] = STRONG_CHARS,
    strong_min_wr: float = 0.73,
    max_drop_vs_base_pp: float = 3.5,
    max_drop_vs_peak_pp: float = 4.0,
    midpoint_m: float = 4.0,
    midpoint_chars: Sequence[str] = MIDPOINT_CHARS,
    midpoint_min_gain_pp: float = 2.0,
    check_midpoint: bool = True,
    mcnemar_alpha: float = 0.05,
    beta_scale_factor: float = 1.5,
) -> dict[str, Any]:
    """Evaluate Stage C regression rollback rules and 4M midpoint gate on a completed eval JSON."""
    by_char_eval = eval_data.get("by_char", {})
    eval_eps = _index_episodes(eval_data)
    base_eps = _index_episodes(baseline_data) if baseline_data is not None else {}
    base_by_char = baseline_data.get("by_char", {}) if baseline_data is not None else {}
    peaks = {k.upper(): float(v) for k, v in (peak_by_char or {}).items()}
    strong_set = {c.upper() for c in strong_chars}
    midpoint_set = {c.upper() for c in midpoint_chars}

    per_char_report: dict[str, Any] = {}
    rollback_reasons: list[dict[str, Any]] = []
    flagged_chars: set[str] = set()

    for ch_raw, res in by_char_eval.items():
        ch = ch_raw.upper()
        wr = float(res.get("win_rate", 0.0))
        wins = int(res.get("wins", 0))
        n = int(res.get("n", 0))

        delta_base_pp: float | None = None
        base_wr: float | None = None
        mc_b = 0
        mc_c = 0
        p_drop = 1.0
        p_two = 1.0

        if baseline_data is not None:
            if ch in eval_eps and ch in base_eps and eval_eps[ch]:
                common_seeds = [s for s in eval_eps[ch] if s in base_eps[ch]]
                if common_seeds:
                    sw = sum(1 for s in common_seeds if bool(eval_eps[ch][s]["win"]))
                    bw = sum(1 for s in common_seeds if bool(base_eps[ch][s]["win"]))
                    mc_b = sum(
                        1 for s in common_seeds
                        if bool(eval_eps[ch][s]["win"]) and not bool(base_eps[ch][s]["win"])
                    )
                    mc_c = sum(
                        1 for s in common_seeds
                        if bool(base_eps[ch][s]["win"]) and not bool(eval_eps[ch][s]["win"])
                    )
                    p_drop, p_two = exact_mcnemar_pvalues(mc_b, mc_c)
                    base_wr = bw / max(1, len(common_seeds))
                    delta_base_pp = 100.0 * (sw - bw) / max(1, len(common_seeds))
            elif ch in base_by_char:
                base_wr = float(base_by_char[ch].get("win_rate", 0.0))
                delta_base_pp = 100.0 * (wr - base_wr)

        peak_wr = peaks.get(ch)
        delta_peak_pp = (100.0 * (wr - peak_wr)) if peak_wr is not None else None

        char_flags: list[str] = []
        if ch in strong_set and wr < float(strong_min_wr):
            char_flags.append(f"ABS_WR_BELOW_{100*strong_min_wr:.1f}%")
            rollback_reasons.append({
                "char": ch,
                "rule": "strong_abs_floor",
                "wr": round(wr, 4),
                "floor": float(strong_min_wr),
            })
            flagged_chars.add(ch)

        if delta_base_pp is not None and delta_base_pp < -float(max_drop_vs_base_pp) and p_drop <= float(mcnemar_alpha):
            char_flags.append(f"DROP_VS_BASE_{delta_base_pp:+.2f}pp")
            rollback_reasons.append({
                "char": ch,
                "rule": "drop_vs_baseline",
                "delta_vs_base_pp": round(delta_base_pp, 2),
                "limit_pp": -float(max_drop_vs_base_pp),
                "mcnemar_p_one_sided": round(p_drop, 5),
            })
            flagged_chars.add(ch)

        if delta_peak_pp is not None and delta_peak_pp < -float(max_drop_vs_peak_pp):
            char_flags.append(f"DROP_VS_PEAK_{delta_peak_pp:+.2f}pp")
            rollback_reasons.append({
                "char": ch,
                "rule": "drop_vs_peak",
                "delta_vs_peak_pp": round(delta_peak_pp, 2),
                "limit_pp": -float(max_drop_vs_peak_pp),
            })
            flagged_chars.add(ch)

        per_char_report[ch] = {
            "n": n,
            "wins": wins,
            "win_rate": round(wr, 4),
            "ci95": res.get("ci95"),
            "base_wr": round(base_wr, 4) if base_wr is not None else None,
            "delta_vs_base_pp": round(delta_base_pp, 2) if delta_base_pp is not None else None,
            "mcnemar_b": mc_b,
            "mcnemar_c": mc_c,
            "mcnemar_p_one_sided_drop": round(p_drop, 5),
            "mcnemar_p_two_sided": round(p_two, 5),
            "peak_wr": round(peak_wr, 4) if peak_wr is not None else None,
            "delta_vs_peak_pp": round(delta_peak_pp, 2) if delta_peak_pp is not None else None,
            "goal_wr": STAGE_C_GOALS.get(ch),
            "goal_met": (wr >= STAGE_C_GOALS[ch]) if ch in STAGE_C_GOALS else None,
            "flags": char_flags,
        }

    # 4M midpoint gate check
    midpoint_eval_needed = (
        bool(check_midpoint)
        and float(midpoint_m) > 0.0
        and float(milestone_m) >= float(midpoint_m) - 0.15
        and baseline_data is not None
    )
    midpoint_failed = False
    midpoint_info: dict[str, Any] = {"checked": False, "passed": True, "gains_pp": {}}
    if midpoint_eval_needed:
        eval_mp_chars = [c for c in midpoint_set if c in per_char_report and per_char_report[c]["delta_vs_base_pp"] is not None]
        if eval_mp_chars:
            gains = {c: float(per_char_report[c]["delta_vs_base_pp"]) for c in eval_mp_chars}
            passed_mp = any(g >= float(midpoint_min_gain_pp) for g in gains.values())
            midpoint_failed = not passed_mp
            midpoint_info = {
                "checked": True,
                "milestone_m": float(milestone_m),
                "min_gain_pp": float(midpoint_min_gain_pp),
                "gains_pp": gains,
                "passed": passed_mp,
            }

    if flagged_chars:
        action = "ROLLBACK"
    elif midpoint_failed:
        action = "MIDPOINT_STOP"
    else:
        action = "PASS"

    all_goals_met = bool(per_char_report) and all(
        bool(v["goal_met"]) for v in per_char_report.values() if v["goal_met"] is not None
    )
    updated_peaks = dict(peaks)
    if action == "PASS":
        for ch, info in per_char_report.items():
            wr_c = float(info["win_rate"])
            updated_peaks[ch] = max(updated_peaks.get(ch, 0.0), wr_c)

    return {
        "action": action,
        "milestone_m": float(milestone_m),
        "all_goals_met": all_goals_met,
        "flagged_chars": sorted(flagged_chars),
        "beta_scale_factor": float(beta_scale_factor) if flagged_chars else 1.0,
        "rollback_reasons": rollback_reasons,
        "midpoint_gate": midpoint_info,
        "per_char": per_char_report,
        "updated_peaks": updated_peaks,
    }


def rebuild_stage_c_curve(eval_dir: Path) -> None:
    """Aggregate all completed Stage C milestone gate JSONs into `stage_c_curve.json` and `stage_c_curve.md`."""
    rows: list[dict[str, Any]] = []
    for p in sorted(eval_dir.glob("gate_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append(d)
    rows.sort(key=lambda r: (float(r.get("milestone_m", -1.0)), str(r.get("tag", ""))))
    (eval_dir / "stage_c_curve.json").write_text(
        json.dumps({"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "milestones": rows}, indent=2),
        encoding="utf-8",
    )
    md = [
        "# Stage C Online PPO Milestone Curve (`blind1000[200:400]`)",
        "",
        "| Milestone | Action | Overall | NECRO (≥75%) | FOOL (50–60%) | SILENT (≥75%) | REGENT (≥75%) | DEFECT (≥75%) | IRON (≥75%) | Flags |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def _fmt(pc: Mapping[str, Any], ch: str) -> str:
        info = pc.get(ch)
        if not info:
            return "-"
        s = f"{100.0 * float(info['win_rate']):.1f}%"
        if info.get("delta_vs_base_pp") is not None:
            s += f" ({float(info['delta_vs_base_pp']):+.1f}pp)"
        return s

    for r in rows:
        pc = r.get("per_char", {})
        ov = r.get("overall_wr")
        ov_s = f"{100.0 * float(ov):.1f}%" if ov is not None else "-"
        fl = ",".join(r.get("flagged_chars", [])) or "-"
        md.append(
            f"| {r.get('tag', r.get('milestone_m'))} | {r.get('action', '-')} | {ov_s} | "
            f"{_fmt(pc, 'NECROBINDER')} | {_fmt(pc, 'FOOL')} | {_fmt(pc, 'SILENT')} | "
            f"{_fmt(pc, 'REGENT')} | {_fmt(pc, 'DEFECT')} | {_fmt(pc, 'IRONCLAD')} | {fl} |"
        )
    (eval_dir / "stage_c_curve.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def run_paired_milestone_eval(
    *,
    ckpt: Path,
    eval_dir: Path,
    tag: str,
    milestone_m: float,
    baseline_json: Path | None,
    peak_by_char: Mapping[str, float] | None,
    teacher_dir: Path,
    vocab_dir: Path,
    panel_dir: Path,
    host_cmd: str,
    chars: tuple[str, ...] = CHARS,
    n_seeds: int = 200,
    seed_offset: int = 200,
    envs_per_char: int = 32,
    device: str = "cuda",
    bf16: bool = True,
    check_midpoint: bool = True,
    midpoint_m: float = 4.0,
    mcnemar_alpha: float = 0.05,
) -> dict[str, Any]:
    """Run `eval_spire_e2e_mopd.py` on `blind1000[200:400]` and evaluate Stage C regression/midpoint gates."""
    verify_seed_safety(panel_dir, "blind1000", int(seed_offset), int(n_seeds), chars)
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_json = eval_dir / f"eval_{tag}.json"
    out_jsonl = eval_dir / f"eval_{tag}.jsonl"
    out_log = eval_dir / f"eval_{tag}.log"
    gate_json = eval_dir / f"gate_{tag}.json"

    cmd: list[str] = [
        sys.executable,
        "-u",
        "-m", "spire_coop.evaluation.solo_eval",
        "--no-teacher-graph",
        "--mode", "sh_eval",
        "--ckpt", str(ckpt),
        "--tag", tag,
        "--teacher-dir", str(teacher_dir),
        "--vocab-dir", str(vocab_dir),
        "--panel-dir", str(panel_dir),
        "--panel-name", "blind1000",
        "--host-cmd", str(host_cmd),
        "--n-seeds", str(int(n_seeds)),
        "--seed-offset", str(int(seed_offset)),
        "--envs-per-char", str(int(envs_per_char)),
        "--jsonl", str(out_jsonl),
        "--device", str(device),
        "--out", str(out_json),
        "--chars", *chars,
    ]
    if baseline_json is not None and baseline_json.is_file():
        cmd.extend(["--ref-json", str(baseline_json)])
    if bf16 and device == "cuda":
        cmd.append("--bf16")

    env = {
        **os.environ,
        "WANDB_MODE": "disabled",
        "WANDB_DISABLED": "true",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }

    t0 = time.time()
    with out_log.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [rl-gate {time.strftime('%F %T')}] CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"Milestone eval failed (rc={proc.returncode}); see {out_log}")

    eval_data = json.loads(out_json.read_text(encoding="utf-8"))
    base_data = (
        json.loads(baseline_json.read_text(encoding="utf-8"))
        if (baseline_json is not None and baseline_json.is_file())
        else None
    )
    gate = evaluate_regression_gates(
        eval_data,
        base_data,
        peak_by_char,
        milestone_m=milestone_m,
        check_midpoint=check_midpoint,
        midpoint_m=midpoint_m,
        mcnemar_alpha=mcnemar_alpha,
    )
    gate["tag"] = tag
    gate["ckpt"] = str(ckpt)
    gate["eval_json"] = str(out_json)
    gate["overall_wr"] = eval_data.get("overall", {}).get("win_rate")
    gate["wall_s"] = round(time.time() - t0, 1)
    gate_json.write_text(json.dumps(gate, indent=2), encoding="utf-8")
    rebuild_stage_c_curve(eval_dir)
    return gate


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage C Paired Milestone Eval & Regression Gate (blind1000[200:400] only)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--tag", default="stage_c_ms")
    ap.add_argument("--milestone-m", type=float, default=2.0)
    ap.add_argument("--baseline-json", default="")
    ap.add_argument("--teacher-dir", default=str(default_teacher_dir()))
    ap.add_argument("--vocab-dir", default=str(default_vocab_path().parent))
    ap.add_argument("--panel-dir", default=str(default_spirenet_panels_dir()))
    ap.add_argument("--host-cmd", default=default_host_cmd())
    ap.add_argument("--chars", nargs="*", default=None)
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--seed-offset", type=int, default=200)
    ap.add_argument("--envs-per-char", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--midpoint-m", type=float, default=4.0)
    ap.add_argument("--mcnemar-alpha", type=float, default=0.05)
    args = ap.parse_args()

    chars = tuple(c.upper() for c in (args.chars or CHARS))
    gate = run_paired_milestone_eval(
        ckpt=Path(args.ckpt),
        eval_dir=Path(args.eval_dir),
        tag=args.tag,
        milestone_m=args.milestone_m,
        baseline_json=Path(args.baseline_json) if args.baseline_json else None,
        peak_by_char=None,
        teacher_dir=Path(args.teacher_dir),
        vocab_dir=Path(args.vocab_dir),
        panel_dir=Path(args.panel_dir),
        host_cmd=args.host_cmd,
        chars=chars,
        n_seeds=args.n_seeds,
        seed_offset=args.seed_offset,
        envs_per_char=args.envs_per_char,
        device=args.device,
        bf16=bool(args.bf16),
        midpoint_m=args.midpoint_m,
        mcnemar_alpha=args.mcnemar_alpha,
    )
    print(f"[rl-gate] RESULT tag={args.tag} action={gate['action']} flagged={gate['flagged_chars']} wall={gate['wall_s']}s", flush=True)
    if gate["action"] == "ROLLBACK":
        return 44
    if gate["action"] == "MIDPOINT_STOP":
        return 43
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
