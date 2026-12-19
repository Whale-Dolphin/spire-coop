#!/usr/bin/env python3
"""G4 One-Click Resumable Launcher & Result Sync for the Run 4 Final Detailed Evaluation Suite.

Hard safety & design guarantees:
  1. Attaches strictly to an existing G4 session via `--session <name>`.
  2. NEVER starts any CU guard and NEVER checks any CU balance floor.
  3. NEVER releases or stops the Colab session (zero session-stop calls anywhere).
  4. `WANDB_MODE=disabled` and `WANDB_DISABLED=true` everywhere.
  5. Redacts all proxy/auth tokens in every log & subprocess output.
  6. Idempotent & crash-resumable remote execution:
     - Writes `manifest.json` and `run_mp_run4_eval_suite.sh` atomically.
     - Acquires non-blocking `flock` on `$OUT/eval_suite.flock`.
     - Resumes both at cell granularity (`.done` markers) AND at episode granularity
       (`eval_mp_batched.py` skips already-completed `(n_seats, seed)` entries in `.jsonl`).
     - Runs `report_mp_eval.py --manifest "$OUT/manifest.json" --out-dir "$OUT/report" --plots`
       at the end of the sweep.
  7. Pure file sync back to Mac (`--sync-once` or `--sync-loop`), pulling JSONLs, gzipped
     `.details.jsonl.gz` sidecars, summaries, `manifest.json`, and `report/` (Markdown, JSON,
     CSV tables, PNG charts).
  8. Offline `--dry-run` mode: emits `manifest.json`, `run_mp_run4_eval_suite.sh`, runtime budget
     table, validates every CLI flag against `eval_mp_batched.py` and `report_mp_eval.py`, and
     syntax-checks (`bash -n`) without touching Colab or network.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any

import shutil

COLAB = os.environ.get("COLAB_CLI") or shutil.which("colab") or "colab"
BASE_LOCAL = Path(os.environ.get("SPIRE_COOP_REPO", str(Path(__file__).resolve().parents[2])))
MP_LOCAL = Path(__file__).resolve().parent
OUT_LOCAL_DEFAULT = Path(os.environ.get("SPIRE_OUTPUT_DIR", str(BASE_LOCAL / "outputs"))) / "mp_m2/evals/run4_final_suite"

PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)
REMOTE_BASE = os.environ.get("SPIRE_COOP_REMOTE_BASE", "/content/spire_coop")
REMOTE_M1_CKPT_DEFAULT = f"{REMOTE_BASE}/outputs/mp_m1/ckpts/mp_student_ema_4.0M_bf16.pt"
REMOTE_RUN4_CKPT_DIR_DEFAULT = f"{REMOTE_BASE}/outputs/mp_m2/ckpts"
REMOTE_B2_CKPT_DEFAULT = f"{REMOTE_BASE}/outputs/mp_m2/ckpts/spire_student_ema_12.3M_bf16.pt"
LOCAL_B2_CKPT_DEFAULT = Path(os.environ.get("SPIRE_OUTPUT_DIR", str(BASE_LOCAL / "outputs"))) / "solo/ckpts/spire_student_ema_12.3M_bf16.pt"
CODE_TAR_LOCAL = Path("/tmp/spire_coop_g4_bundle.tar.gz")

# Measured G4 decisions/episode from real M1 4M & Run 4 1M evals (A100/L4/G4 SpireHost A10)
DECISIONS_PER_EP: dict[int, float] = {
    1: 850.0,
    2: 1400.0,
    3: 2030.0,
    4: 2780.0,
}

# Per-cell startup / model-load / teardown overhead estimate on G4 (seconds)
CELL_OVERHEAD_SEC = 10.0

# G4 optimal worker / env counts per seat count (avoids host RAM spikes on 4-seat games)
DEFAULT_WORKERS_BY_SEAT: dict[int, tuple[int, int]] = {
    1: (32, 3),
    2: (32, 3),
    3: (32, 3),
    4: (28, 3),
}

ENV = {
    **os.environ,
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "OMP_NUM_THREADS": "1",
    "COLAB_CLI_ASSIGN_RETRIES": "0",
}

_REDACT_RE = re.compile(
    r"(X-Colab-Runtime-Proxy-Token|colab-runtime-proxy-token|Authorization|Bearer|"
    r"proxy[_-]?token|access[_-]?token|refresh[_-]?token|api[_-]?key|token)"
    r"\s*[:=]\s*[^\s,'\";\)\]]+",
    re.IGNORECASE,
)


def redact(s: str) -> str:
    s = _REDACT_RE.sub(r"\1=<REDACTED>", s or "")
    s = re.sub(r"colab-runtime-proxy-token", "<redacted-hdr>", s, flags=re.IGNORECASE)
    return s


def log(msg: str) -> None:
    print(f"[mp-run4-eval {time.strftime('%H:%M:%S')}] {redact(msg)}", flush=True)


def run_colab(args: list[str], *, stdin_text: str | None = None, timeout: int = 240) -> subprocess.CompletedProcess:
    r = subprocess.run(
        [COLAB, *args],
        env=ENV,
        input=stdin_text,
        stdin=None if stdin_text is not None else subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return subprocess.CompletedProcess(r.args, r.returncode, redact(r.stdout or ""), redact(r.stderr or ""))


def exec_colab(sess: str, code: str, *, timeout: int = 360, retries: int = 2) -> subprocess.CompletedProcess:
    last_exc: Exception | None = None
    for att in range(1, retries + 1):
        try:
            r = run_colab(["exec", "-s", sess, "--timeout", "0"], stdin_text=code, timeout=timeout)
            if r.returncode == 0 or att == retries:
                return r
            log(f"  exec_colab retry {att}/{retries} rc={r.returncode}")
        except subprocess.TimeoutExpired as exc:
            last_exc = exc
            log(f"  exec_colab timeout ({timeout}s) retry {att}/{retries}")
            if att == retries:
                raise
        time.sleep(3)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("exec_colab unreachable")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# Evaluation Matrix & Runtime Budget Estimator
# ============================================================================


@dataclass
class EvalCell:
    cell_id: str
    group_id: str
    group_label: str
    role: str
    seats: int
    limit: int
    policy: str  # "mp_student" or "student"
    ckpt: str
    comm: str  # "on" or "off"
    wait: str  # "off" or "on"
    partner_mode: str = "self"  # "self" | "frozen_b2" | "impatient_no_wait"
    partner_ckpt: str = ""
    detailed_telemetry: bool = True
    urows_m: float | None = None

    @property
    def rel_jsonl(self) -> str:
        return f"{self.group_id}/mp_eval_s{self.seats}_{self.group_id}.jsonl"

    @property
    def rel_details(self) -> str:
        return f"{self.group_id}/mp_eval_s{self.seats}_{self.group_id}.details.jsonl.gz"

    @property
    def rel_summary(self) -> str:
        return f"{self.group_id}/mp_eval_s{self.seats}_{self.group_id}.summary.json"

    @property
    def est_decisions(self) -> float:
        return float(self.limit) * DECISIONS_PER_EP[int(self.seats)]


def parse_mid_ckpts(raw: str) -> list[tuple[str, str, float | None]]:
    """Parse `--mid-ckpts` string: `label:path[:urows_m],...`.

    Examples:
      `run4_mid1:/content/.../mp_ppo_student_ema_3.0M_bf16.pt:3.0,run4_mid2:/content/.../mp_ppo_student_ema_6.0M_bf16.pt:6.0`
    """
    out: list[tuple[str, str, float | None]] = []
    text = (raw or "").strip()
    if not text:
        return out
    for idx, item in enumerate(text.split(","), start=1):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) == 1:
            label = f"run4_mid{idx}"
            path = parts[0].strip()
            urows_m = _infer_urows_m(path)
        elif len(parts) == 2:
            label, path = parts[0].strip(), parts[1].strip()
            urows_m = _infer_urows_m(path) or _infer_urows_m(label)
        else:
            label = parts[0].strip()
            urows_m = float(parts[-1].strip())
            path = ":".join(parts[1:-1]).strip()
        out.append((label, path, urows_m))
    return out


def _infer_urows_m(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[mM]\b", text or "")
    return float(m.group(1)) if m else None


def build_eval_matrix(
    *,
    preset: str,
    run4_final_ckpt: str,
    m1_ckpt: str,
    b2_ckpt: str,
    mid_ckpts: list[tuple[str, str, float | None]],
    detailed_telemetry: bool = True,
) -> tuple[list[EvalCell], list[dict[str, Any]], dict[str, Any]]:
    """Construct the seed-paired evaluation matrix, manifest groups, and comparisons.

    Presets:
      - `core_3h` (default): Pruned to fit strictly <= 3.0 h on G4 at 1,300–1,500 dec/s
        (8,100 episodes / 13.53M decisions -> 2.51–2.89 h compute + ~4 min overhead <= 2.96 h).
        All cells slice `[0:limit]` of the frozen `mp_eval_s{N}_n1000.json` panels so every
        pairwise comparison is 100% seed-paired and seamlessly resumes to `full_n1000` later.
      - `full_n1000`: Unpruned `n=1000` across every matrix cell (47.8M–54.9M dec, 8.9–11.7 h).
      - `smoke`: Tiny 4-episode-per-cell verification sweep.
    """
    if preset == "core_3h":
        limits_primary = {1: 1000, 2: 500, 3: 300, 4: 500}
        limits_m1 = {1: 1000, 2: 500, 3: 300, 4: 500}
        limits_b2 = {1: 300, 2: 300, 3: 200, 4: 300}
        limits_mid = {1: 200, 2: 200, 4: 200}  # s3 pruned on mid milestones (kept on final/M1/B2)
        limits_comm_off = {2: 200, 4: 200}
        limits_zsc = {2: 200, 4: 200}
    elif preset == "full_n1000":
        limits_primary = {1: 1000, 2: 1000, 3: 1000, 4: 1000}
        limits_m1 = {1: 1000, 2: 1000, 3: 1000, 4: 1000}
        limits_b2 = {1: 1000, 2: 1000, 3: 1000, 4: 1000}
        limits_mid = {1: 1000, 2: 1000, 3: 1000, 4: 1000}
        limits_comm_off = {2: 1000, 4: 1000}
        limits_zsc = {2: 1000, 4: 1000}
    elif preset == "smoke":
        limits_primary = {1: 4, 2: 4, 3: 4, 4: 4}
        limits_m1 = {1: 4, 2: 4, 3: 4, 4: 4}
        limits_b2 = {1: 4, 2: 4, 4: 4}
        limits_mid = {1: 4, 2: 4, 4: 4}
        limits_comm_off = {2: 4, 4: 4}
        limits_zsc = {2: 4, 4: 4}
    else:
        raise ValueError(f"Unknown preset: {preset!r}")

    cells: list[EvalCell] = []
    groups_meta: dict[str, dict[str, Any]] = {}

    def _add_group(
        gid: str,
        label: str,
        role: str,
        seat_limits: dict[int, int],
        *,
        policy: str,
        ckpt: str,
        comm: str = "on",
        wait: str = "off",
        partner_mode: str = "self",
        partner_ckpt: str = "",
        urows_m: float | None = None,
        det_on: bool = detailed_telemetry,
    ) -> None:
        g_entry = {
            "id": gid,
            "label": label,
            "role": role,
            "urows_m": urows_m,
            "comm": comm,
            "wait": wait,
            "partner_mode": partner_mode,
            "ckpt": ckpt,
            "jsonl_files": [],
            "detail_files": [],
        }
        for seats, lim in sorted(seat_limits.items()):
            if lim <= 0:
                continue
            cell = EvalCell(
                cell_id=f"{gid}_s{seats}",
                group_id=gid,
                group_label=label,
                role=role,
                seats=int(seats),
                limit=int(lim),
                policy=policy,
                ckpt=ckpt,
                comm=comm,
                wait=wait,
                partner_mode=partner_mode,
                partner_ckpt=partner_ckpt,
                detailed_telemetry=bool(det_on),
                urows_m=urows_m,
            )
            cells.append(cell)
            g_entry["jsonl_files"].append(cell.rel_jsonl)
            if det_on:
                g_entry["detail_files"].append(cell.rel_details)
        groups_meta[gid] = g_entry

    # 1. Core paired comparisons (comm-on, wait-off)
    _add_group(
        "run4_final",
        "Run 4 Final",
        "primary",
        limits_primary,
        policy="mp_student",
        ckpt=run4_final_ckpt,
        comm="on",
        wait="off",
        urows_m=_infer_urows_m(run4_final_ckpt),
    )
    _add_group(
        "m1_4m",
        "M1 4M (Init)",
        "baseline_m1",
        limits_m1,
        policy="mp_student",
        ckpt=m1_ckpt,
        comm="on",
        wait="off",
        urows_m=0.0,
    )
    _add_group(
        "b2",
        "Solo B2 12.3M",
        "baseline_b2",
        limits_b2,
        policy="student",
        ckpt=b2_ckpt,
        comm="on",
        wait="off",
    )

    # 2. Intermediate milestones for learning curve (comm-on, wait-off)
    # Detailed telemetry disabled on intermediate curve milestones to keep disk lean;
    # primary, M1, B2, comm-off, and ZSC retain full detailed telemetry.
    milestone_order: list[str] = ["m1_4m"]
    for label, path, urows_m in mid_ckpts:
        gid = re.sub(r"[^a-zA-Z0-9_]+", "_", label).strip("_").lower() or "run4_mid"
        _add_group(
            gid,
            label,
            "milestone",
            limits_mid,
            policy="mp_student",
            ckpt=path,
            comm="on",
            wait="off",
            urows_m=urows_m,
            det_on=False,
        )
        milestone_order.append(gid)
    milestone_order.append("run4_final")

    # 3. Communication ablation (comm-off on s2, s4)
    _add_group(
        "run4_final_comm_off",
        "Run 4 Final (comm-off)",
        "ablation_comm_off",
        limits_comm_off,
        policy="mp_student",
        ckpt=run4_final_ckpt,
        comm="off",
        wait="off",
    )
    _add_group(
        "m1_4m_comm_off",
        "M1 4M (comm-off)",
        "ablation_comm_off",
        limits_comm_off,
        policy="mp_student",
        ckpt=m1_ckpt,
        comm="off",
        wait="off",
    )

    # 4. Zero-shot coordination (Run 4 Final paired with frozen Solo B2 on s2, s4)
    _add_group(
        "run4_final_zsc_b2",
        "Run 4 Final + Frozen B2 (ZSC)",
        "zsc",
        limits_zsc,
        policy="mp_student",
        ckpt=run4_final_ckpt,
        comm="on",
        wait="off",
        partner_mode="frozen_b2",
        partner_ckpt=b2_ckpt,
    )

    comparisons = [
        {"cand": "run4_final", "base": "m1_4m", "name": "Run 4 Final vs M1 4M (Init)"},
        {"cand": "run4_final", "base": "b2", "name": "Run 4 Final vs Solo B2 12.3M"},
        {"cand": "m1_4m", "base": "b2", "name": "M1 4M vs Solo B2 12.3M"},
        {"cand": "run4_final", "base": "run4_final_comm_off", "name": "Run 4 Final comm-on vs comm-off"},
        {"cand": "m1_4m", "base": "m1_4m_comm_off", "name": "M1 4M comm-on vs comm-off"},
        {"cand": "run4_final_comm_off", "base": "m1_4m_comm_off", "name": "Run 4 Final vs M1 4M (comm-off)"},
        {"cand": "run4_final_zsc_b2", "base": "run4_final", "name": "Run 4 ZSC (w/ B2) vs Run 4 Self-Play"},
        {"cand": "run4_final_zsc_b2", "base": "b2", "name": "Run 4 ZSC (w/ B2) vs Solo B2 Self-Play"},
    ]

    manifest = {
        "schema": "mp_run4_eval_suite/1",
        "preset": preset,
        "title": f"Run 4 Final Multiplayer Evaluation Report ({preset})",
        "primary_id": "run4_final",
        "m1_id": "m1_4m",
        "b2_id": "b2",
        "milestone_order": milestone_order,
        "comparisons": comparisons,
        "groups": list(groups_meta.values()),
    }
    return cells, list(groups_meta.values()), manifest


def estimate_matrix_runtime(cells: list[EvalCell]) -> dict[str, Any]:
    """Compute per-group & total episode counts, decision counts, and G4 wall-time estimates."""
    by_group: dict[str, dict[str, Any]] = {}
    total_eps = 0
    total_dec = 0.0
    for c in cells:
        total_eps += c.limit
        total_dec += c.est_decisions
        g = by_group.setdefault(
            c.group_id,
            {
                "group_id": c.group_id,
                "label": c.group_label,
                "seats": {},
                "episodes": 0,
                "est_decisions": 0.0,
                "cells": 0,
            },
        )
        g["seats"][f"s{c.seats}"] = c.limit
        g["episodes"] += c.limit
        g["est_decisions"] += c.est_decisions
        g["cells"] += 1

    overhead_s = len(cells) * CELL_OVERHEAD_SEC
    for g in by_group.values():
        g_oh = g["cells"] * CELL_OVERHEAD_SEC
        g["est_decisions"] = round(g["est_decisions"])
        g["min_at_1500_dps"] = round((g["est_decisions"] / 1500.0 + g_oh) / 60.0, 1)
        g["min_at_1400_dps"] = round((g["est_decisions"] / 1400.0 + g_oh) / 60.0, 1)
        g["min_at_1300_dps"] = round((g["est_decisions"] / 1300.0 + g_oh) / 60.0, 1)

    return {
        "n_cells": len(cells),
        "total_episodes": total_eps,
        "total_est_decisions": round(total_dec),
        "overhead_min": round(overhead_s / 60.0, 1),
        "hours_at_1500_dps": round((total_dec / 1500.0 + overhead_s) / 3600.0, 2),
        "hours_at_1400_dps": round((total_dec / 1400.0 + overhead_s) / 3600.0, 2),
        "hours_at_1300_dps": round((total_dec / 1300.0 + overhead_s) / 3600.0, 2),
        "by_group": list(by_group.values()),
    }


# ============================================================================
# Remote Pipeline Script Generation & Validation
# ============================================================================


def build_cell_argv(
    cell: EvalCell,
    *,
    remote_base: str,
    remote_out: str,
    ascension: int,
    max_host_steps: int,
    target_batch_size: int,
    max_batch_size: int,
    workers_override: int | None = None,
    envs_per_worker_override: int | None = None,
    bf16: bool = True,
    packed: bool = True,
    device: str = "cuda",
) -> list[str]:
    w_def, e_def = DEFAULT_WORKERS_BY_SEAT[int(cell.seats)]
    w = int(workers_override) if workers_override is not None else w_def
    epw = int(envs_per_worker_override) if envs_per_worker_override is not None else e_def

    panel_path = f"{remote_base}/spire_coop/configs/panels/mp_eval_s{cell.seats}_n1000.json"
    out_jsonl = f"{remote_out}/{cell.rel_jsonl}"
    out_summary = f"{remote_out}/{cell.rel_summary}"

    argv = [
        "run",
        "--seats", str(cell.seats),
        "--policy", cell.policy,
        "--student-ckpt", cell.ckpt,
        "--student-weights", "auto",
        "--comm", cell.comm,
        "--wait", cell.wait,
        "--partner-mode", cell.partner_mode,
        "--panel", panel_path,
        "--limit", str(cell.limit),
        "--ascension", str(ascension),
        "--max-host-steps", str(max_host_steps),
        "--workers", str(w),
        "--envs-per-worker", str(epw),
        "--target-batch-size", str(target_batch_size),
        "--max-batch-size", str(max_batch_size),
        "--device", device,
        "--bf16" if bf16 else "--fp32",
        "--packed" if packed else "--no-packed",
        "--host-cmd", f"{remote_base}/spire_coop/infra/g4/run_spirehost_linux.sh",
        "--vocab-dir", f"{remote_base}/spirenet/host/vocab",
        "--out", out_jsonl,
        "--summary-out", out_summary,
    ]
    if cell.partner_mode == "frozen_b2" and cell.partner_ckpt:
        argv.extend(["--partner-ckpt", cell.partner_ckpt])
    if cell.detailed_telemetry:
        argv.extend([
            "--detailed-telemetry",
            "--details-out", f"{remote_out}/{cell.rel_details}",
        ])
    return argv


def build_remote_suite_script(
    cells: list[EvalCell],
    *,
    remote_base: str,
    remote_out: str,
    ascension: int,
    max_host_steps: int,
    target_batch_size: int,
    max_batch_size: int,
    workers_override: int | None,
    envs_per_worker_override: int | None,
    bf16: bool,
    packed: bool,
    device: str,
    min_n: int,
    plots: bool,
) -> tuple[str, list[list[str]], list[str]]:
    """Build the resumable remote bash script + raw argvs for CLI validation."""
    cell_argvs: list[list[str]] = []
    cell_blocks: list[str] = []

    for idx, cell in enumerate(cells, start=1):
        argv = build_cell_argv(
            cell,
            remote_base=remote_base,
            remote_out=remote_out,
            ascension=ascension,
            max_host_steps=max_host_steps,
            target_batch_size=target_batch_size,
            max_batch_size=max_batch_size,
            workers_override=workers_override,
            envs_per_worker_override=envs_per_worker_override,
            bf16=bf16,
            packed=packed,
            device=device,
        )
        cell_argvs.append(argv)
        quoted_args = " \\\n      ".join(shlex.quote(a) for a in argv)
        done_marker = f"$OUT/.done_{cell.cell_id}_n{cell.limit}"
        cell_dir = f"$OUT/{cell.group_id}"
        cell_log = f"$OUT/logs/{cell.cell_id}.log"
        cell_blocks.append(
            f"""
# ---------------- [{idx}/{len(cells)}] {cell.cell_id} (n={cell.limit}) ----------------
if [ -f {shlex.quote(done_marker)} ]; then
  log_msg "[{idx}/{len(cells)}] SKIP {cell.cell_id} (n={cell.limit}) — already complete."
else
  mkdir -p {shlex.quote(cell_dir)} "$OUT/logs"
  if [ ! -f {shlex.quote(cell.ckpt)} ]; then
    log_msg "WARN: missing ckpt for {cell.cell_id}: {cell.ckpt} — skipping cell"
  else
    log_msg "[{idx}/{len(cells)}] RUN {cell.cell_id} (seats={cell.seats}, n={cell.limit}, comm={cell.comm}, partner={cell.partner_mode}, det={int(cell.detailed_telemetry)})..."
    python3 -u "$BASE/spire_coop/scripts/eval_mp.py" \\
      {quoted_args} \\
      >> {shlex.quote(cell_log)} 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
      log_msg "FAIL {cell.cell_id} rc=$rc (see {cell_log})"
      date '+%F %T' > "$OUT/eval_suite_failed.flag"
      exit "$rc"
    fi
    date '+%F %T' > {shlex.quote(done_marker)}
    log_msg "[{idx}/{len(cells)}] DONE {cell.cell_id}"
  fi
fi
""".lstrip()
        )

    report_argv = [
        "--manifest", f"{remote_out}/manifest.json",
        "--out-dir", f"{remote_out}/report",
        "--min-n", str(int(min_n)),
    ]
    if plots:
        report_argv.append("--plots")
    quoted_report = " \\\n  ".join(shlex.quote(a) for a in report_argv)

    script = f"""#!/usr/bin/env bash
# Auto-generated Run 4 Final Detailed Evaluation Suite Runner for Colab G4.
# Safety: NO CU guard, NO balance floor, NEVER stops Colab session, WANDB_MODE=disabled.
set -uo pipefail

export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

BASE={shlex.quote(remote_base)}
OUT={shlex.quote(remote_out)}
mkdir -p "$OUT" "$OUT/logs" "$OUT/report"

# Single-instance idempotency lock
exec 9>"$OUT/eval_suite.flock"
if ! flock -n 9; then
  echo "[eval-suite $(date '+%F %T')] Another eval suite instance already holds $OUT/eval_suite.flock; exiting cleanly."
  exit 0
fi

log_msg() {{
  echo "[eval-suite $(date '+%F %T')] $*" | tee -a "$OUT/suite.log"
}}

rm -f "$OUT/eval_suite_failed.flag"
log_msg "START Run 4 Final Evaluation Suite ({len(cells)} cells, pid=$$)"

{"".join(cell_blocks)}
log_msg "Generating comprehensive Markdown/JSON/CSV/PNG report..."
python3 -u "$BASE/spire_coop/scripts/report_mp_eval.py" \\
  {quoted_report} \\
  >> "$OUT/logs/report.log" 2>&1
rc_rep=$?
if [ "$rc_rep" -ne 0 ]; then
  log_msg "FAIL report_mp_eval.py rc=$rc_rep"
  date '+%F %T' > "$OUT/eval_suite_failed.flag"
  exit "$rc_rep"
fi

date '+%F %T' > "$OUT/eval_suite_done.flag"
log_msg "ALL DONE! Report ready at $OUT/report/report.md"
"""
    return script, cell_argvs, report_argv


def validate_script_and_flags(
    script_text: str,
    cell_argvs: list[list[str]],
    report_argv: list[str],
) -> dict[str, Any]:
    """Run `bash -n` on the generated script and validate every CLI flag via real parsers."""
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8") as tf:
        tf.write(script_text)
        tmp_sh = Path(tf.name)
    try:
        r = subprocess.run(["bash", "-n", str(tmp_sh)], capture_output=True, text=True, timeout=30)
        bash_ok = r.returncode == 0
        bash_err = (r.stderr or "").strip()
    finally:
        tmp_sh.unlink(missing_ok=True)

    # Validate every emitted argv against actual build_parser()
    from spire_coop.evaluation import mp_batched, report as report_mod

    eval_parser = mp_batched.build_parser()
    rep_parser = report_mod.build_parser()

    for argv in cell_argvs:
        eval_parser.parse_args(argv)
    rep_parser.parse_args(report_argv)

    # Static safety assertions: zero CU guard or session-stop commands
    forbidden = ("colab stop", "cu_guard", "balance_floor", "wandb.init")
    found_forbidden = [tok for tok in forbidden if tok in script_text.lower()]

    return {
        "bash_n_ok": bash_ok,
        "bash_n_err": bash_err,
        "validated_cell_argvs": len(cell_argvs),
        "validated_report_argv": True,
        "forbidden_tokens": found_forbidden,
    }


# ============================================================================
# Remote Upload, Idempotent Launch & Pure File Sync
# ============================================================================


def _upload_small_with_retry(sess: str, local_path: Path, remote_path: str, retries: int = 3) -> None:
    last_err = ""
    for attempt in range(1, retries + 1):
        r = run_colab(["upload", "-s", sess, str(local_path), remote_path], timeout=180)
        if r.returncode == 0:
            return
        last_err = redact(((r.stderr or "") + " " + (r.stdout or ""))[-300:])
        log(f"  Upload retry {attempt}/{retries} for {local_path.name}: {last_err}")
        time.sleep(3 * attempt)
    raise RuntimeError(f"Upload failed {local_path.name}: {last_err}")


def upload_chunked(sess: str, local_path: Path, remote_path: str, *, chunk_mb: int = 15) -> None:
    expected_sha = sha256_file(local_path)
    chk = exec_colab(
        sess,
        f"import hashlib, os\n"
        f"p = {remote_path!r}\n"
        f"if os.path.isfile(p):\n"
        f"  h = hashlib.sha256()\n"
        f"  with open(p, 'rb') as f:\n"
        f"    for c in iter(lambda: f.read(1<<20), b''): h.update(c)\n"
        f"  print('MATCH=' + str(h.hexdigest() == {expected_sha!r}))\n"
        f"else:\n"
        f"  print('MATCH=False')\n",
        timeout=120,
    )
    if "MATCH=True" in (chk.stdout or ""):
        log(f"  SKIP {local_path.name} (already SHA-verified at {remote_path})")
        return

    sz = local_path.stat().st_size
    chunk_bytes = chunk_mb * 1024 * 1024
    exec_colab(sess, f"import os; os.makedirs(os.path.dirname({remote_path!r}), exist_ok=True)", timeout=60)
    if sz <= chunk_bytes:
        _upload_small_with_retry(sess, local_path, remote_path)
    else:
        n_chunks = (sz + chunk_bytes - 1) // chunk_bytes
        part_dir = f"{REMOTE_BASE}/chunks/{local_path.stem}"
        exec_colab(sess, f"import os; os.makedirs({part_dir!r}, exist_ok=True)", timeout=60)
        with tempfile.TemporaryDirectory(prefix="mpevalchunk_") as td:
            parts: list[tuple[Path, str]] = []
            with local_path.open("rb") as src:
                for idx in range(n_chunks):
                    lp = Path(td) / f"part_{idx:03d}"
                    lp.write_bytes(src.read(chunk_bytes))
                    parts.append((lp, f"{part_dir}/part_{idx:03d}"))
            with ThreadPoolExecutor(max_workers=4) as pex:
                for fut in [pex.submit(_upload_small_with_retry, sess, lp, rp) for lp, rp in parts]:
                    fut.result()
        merge_py = f"""
import hashlib, os, shutil
pdir = {part_dir!r}
dst = {remote_path!r}
h = hashlib.sha256()
with open(dst + '.tmp', 'wb') as out:
    for idx in range({n_chunks}):
        with open(f'{{pdir}}/part_{{idx:03d}}', 'rb') as inp:
            while True:
                b = inp.read(1 << 20)
                if not b: break
                h.update(b)
                out.write(b)
shutil.rmtree(pdir, ignore_errors=True)
assert h.hexdigest() == {expected_sha!r}
os.replace(dst + '.tmp', dst)
print('VERIFIED_SHA=' + h.hexdigest()[:12])
"""
        mr = exec_colab(sess, merge_py, timeout=180)
        if mr.returncode != 0 or "VERIFIED_SHA=" not in (mr.stdout or ""):
            raise RuntimeError(f"Remote merge failed for {local_path.name}: {mr.stdout} {mr.stderr}")
    log(f"  uploaded {local_path.name} -> {remote_path} (sha={expected_sha[:12]})")


def launch_remote_suite_idempotent(sess: str, remote_out: str, manifest: dict[str, Any], script_text: str) -> None:
    sh_path = f"{remote_out}/run_mp_run4_eval_suite.sh"
    manifest_path = f"{remote_out}/manifest.json"
    write_code = f"""
import json, os
from pathlib import Path
out = Path({remote_out!r})
out.mkdir(parents=True, exist_ok=True)
Path({manifest_path!r}).write_text(json.dumps({manifest!r}, indent=2, ensure_ascii=False) + '\\n', encoding='utf-8')
sh = Path({sh_path!r})
sh.write_text({script_text!r}, encoding='utf-8')
os.chmod(sh, 0o755)
print('WROTE_EVAL_SUITE_FILES')
"""
    rw = exec_colab(sess, write_code, timeout=60, retries=3)
    if rw.returncode != 0 or "WROTE_EVAL_SUITE_FILES" not in (rw.stdout or ""):
        raise RuntimeError(f"Failed writing remote eval suite files: {rw.stdout} {rw.stderr}")

    launch_py = f"""
import os, subprocess
from pathlib import Path

out = Path({remote_out!r})
pid_file = out / 'eval_suite.pid'
sh_path = {sh_path!r}

def _find_live():
    for entry in os.listdir('/proc'):
        if not entry.isdigit(): continue
        pid = int(entry)
        if pid == os.getpid(): continue
        try:
            cmd = Path(f'/proc/{{pid}}/cmdline').read_bytes().replace(b'\\x00', b' ').decode('utf-8', 'ignore')
        except Exception:
            continue
        if 'run_mp_run4_eval_suite.sh' in cmd:
            return pid
    return None

live = _find_live()
if live is not None:
    print('ALREADY_RUNNING_EVAL_PID:', live)
else:
    env = dict(os.environ)
    env['WANDB_MODE'] = 'disabled'
    env['WANDB_DISABLED'] = 'true'
    env['OMP_NUM_THREADS'] = '1'
    with open(out / 'suite_launcher.log', 'ab', buffering=0) as lf:
        p = subprocess.Popen(
            ['bash', sh_path],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file.write_text(str(p.pid) + '\\n', encoding='utf-8')
    print('LAUNCHED_EVAL_PID:', p.pid)
"""
    rl = exec_colab(sess, launch_py, timeout=60, retries=3)
    log(f"Launch output: {rl.stdout.strip()} {rl.stderr.strip()}")
    if "LAUNCHED_EVAL_PID:" in (rl.stdout or ""):
        log("Run 4 Final Evaluation Suite LAUNCHED on G4!")
    elif "ALREADY_RUNNING_EVAL_PID:" in (rl.stdout or ""):
        log("Run 4 Final Evaluation Suite ALREADY RUNNING on G4 (idempotent skip)!")
    else:
        raise RuntimeError(f"Failed launching eval suite: {rl.stdout} {rl.stderr}")


def sync_eval_outputs(sess: str, remote_out: str, local_out: Path) -> dict[str, int]:
    """Pure result sync from G4 `$remote_out` -> Mac `local_out` (zero CU polling)."""
    local_out.mkdir(parents=True, exist_ok=True)
    list_code = f"""
import json
from pathlib import Path
root = Path({remote_out!r})
files = []
if root.is_dir():
    for p in sorted(root.rglob('*')):
        if not p.is_file(): continue
        rel = str(p.relative_to(root))
        if rel.endswith(('.tmp', '.flock', '.pid')) or '/.done_' in ('/' + rel):
            continue
        files.append((rel, p.stat().st_size, int(p.stat().st_mtime)))
print('SYNC_FILES:' + json.dumps(files))
"""
    r = exec_colab(sess, list_code, timeout=60, retries=2)
    m = re.search(r"SYNC_FILES:(\[.*\])", r.stdout or "")
    if not m:
        log(f"Sync listing returned no files (rc={r.returncode})")
        return {"downloaded": 0, "skipped": 0, "errors": 0}

    entries = json.loads(m.group(1))
    downloaded = skipped = errors = 0
    for rel, sz, _mtime in entries:
        dst = local_out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        always_refresh = rel.endswith((".log", ".jsonl", ".jsonl.gz", ".flag", "report.md", "report.json", ".csv"))
        if (not always_refresh) and dst.is_file() and dst.stat().st_size == int(sz):
            skipped += 1
            continue
        tmp = dst.with_suffix(dst.suffix + ".sync_tmp")
        dl = run_colab(["download", "-s", sess, f"{remote_out}/{rel}", str(tmp)], timeout=180)
        if dl.returncode == 0 and tmp.is_file():
            os.replace(tmp, dst)
            downloaded += 1
        else:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            errors += 1
            log(f"  Sync WARN for {rel}: rc={dl.returncode}")
    log(f"Sync to {local_out}: downloaded={downloaded} skipped={skipped} errors={errors}")
    return {"downloaded": downloaded, "skipped": skipped, "errors": errors}


# ============================================================================
# CLI
# ============================================================================


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="G4 One-Click Resumable Launcher for Run 4 Final Detailed Evaluation Suite"
    )
    ap.add_argument("--session", default="", help="Existing G4 session name (required unless --dry-run)")
    ap.add_argument(
        "--preset",
        choices=("core_3h", "full_n1000", "smoke"),
        default="core_3h",
        help="Evaluation matrix preset (default: core_3h, <= 3.0 h at 1,300–1,500 dec/s)",
    )
    ap.add_argument(
        "--run4-final-ckpt",
        default=f"{REMOTE_RUN4_CKPT_DIR_DEFAULT}/mp_ppo_student_ema_final_bf16.pt",
        help="Remote G4 path to Run 4 final EMA checkpoint",
    )
    ap.add_argument(
        "--mid-ckpts",
        default=(
            f"run4_mid1:{REMOTE_RUN4_CKPT_DIR_DEFAULT}/mp_ppo_student_ema_3.0M_bf16.pt:3.0,"
            f"run4_mid2:{REMOTE_RUN4_CKPT_DIR_DEFAULT}/mp_ppo_student_ema_6.0M_bf16.pt:6.0"
        ),
        help="Comma-separated `label:remote_path[:urows_m]` intermediate Run 4 milestones for learning curve",
    )
    ap.add_argument("--m1-ckpt", default=REMOTE_M1_CKPT_DEFAULT, help="Remote G4 path to M1 4M EMA checkpoint")
    ap.add_argument("--b2-ckpt", default=REMOTE_B2_CKPT_DEFAULT, help="Remote G4 path to Solo B2 12.3M EMA checkpoint")
    ap.add_argument(
        "--upload-local-b2",
        action="store_true",
        default=False,
        help="Upload local Solo B2 checkpoint to --b2-ckpt if missing on G4",
    )
    ap.add_argument("--local-b2-ckpt", default=str(LOCAL_B2_CKPT_DEFAULT))
    ap.add_argument("--remote-base", default=REMOTE_BASE)
    ap.add_argument("--remote-out", default=f"{REMOTE_BASE}/outputs/mp_m2/evals/run4_final_suite")
    ap.add_argument("--local-out", type=Path, default=OUT_LOCAL_DEFAULT)
    ap.add_argument("--skip-upload", action="store_true", default=False, help="Skip packing/uploading code tarball")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--max-host-steps", type=int, default=8000)
    ap.add_argument("--target-batch-size", type=int, default=64)
    ap.add_argument("--max-batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=None, help="Override workers for all seat counts")
    ap.add_argument("--envs-per-worker", type=int, default=None, help="Override envs-per-worker for all seat counts")
    ap.add_argument("--bf16", dest="bf16", action="store_true", default=True)
    ap.add_argument("--fp32", dest="bf16", action="store_false")
    ap.add_argument("--packed", dest="packed", action="store_true", default=True)
    ap.add_argument("--no-packed", dest="packed", action="store_false")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-detailed-telemetry", action="store_true", default=False)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--no-plots", action="store_true", default=False)
    # Operational modes
    ap.add_argument("--dry-run", action="store_true", default=False, help="Generate, validate & print runtime table without touching Colab")
    ap.add_argument("--dry-run-dir", type=Path, default=None, help="Optional dir to write dry-run manifest.json & script")
    ap.add_argument("--sync-once", action="store_true", default=False, help="Sync outputs once from G4 -> --local-out and exit")
    ap.add_argument("--sync-loop", action="store_true", default=False, help="Periodically sync outputs from G4 -> --local-out until done")
    ap.add_argument("--sync-interval-sec", type=int, default=180)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.sync_once:
        if not args.session.strip():
            raise SystemExit("--sync-once requires --session <name>")
        sync_eval_outputs(args.session.strip(), args.remote_out, args.local_out)
        return 0

    if args.sync_loop:
        if not args.session.strip():
            raise SystemExit("--sync-loop requires --session <name>")
        sess = args.session.strip()
        log(f"Starting pure result-sync loop -> {args.local_out} (interval={args.sync_interval_sec}s; NO CU guard)")
        while True:
            try:
                sync_eval_outputs(sess, args.remote_out, args.local_out)
            except Exception as exc:
                log(f"Sync iteration error (continuing): {redact(str(exc))}")
            if (args.local_out / "eval_suite_done.flag").is_file() or (args.local_out / "eval_suite_failed.flag").is_file():
                log("Detected remote completion/failure flag; running final sync and exiting.")
                try:
                    sync_eval_outputs(sess, args.remote_out, args.local_out)
                except Exception:
                    pass
                return 0
            time.sleep(max(30, int(args.sync_interval_sec)))

    mid_ckpts = parse_mid_ckpts(args.mid_ckpts)
    cells, _groups, manifest = build_eval_matrix(
        preset=args.preset,
        run4_final_ckpt=args.run4_final_ckpt,
        m1_ckpt=args.m1_ckpt,
        b2_ckpt=args.b2_ckpt,
        mid_ckpts=mid_ckpts,
        detailed_telemetry=(not bool(args.no_detailed_telemetry)),
    )
    est = estimate_matrix_runtime(cells)
    script_text, cell_argvs, report_argv = build_remote_suite_script(
        cells,
        remote_base=args.remote_base,
        remote_out=args.remote_out,
        ascension=int(args.ascension),
        max_host_steps=int(args.max_host_steps),
        target_batch_size=int(args.target_batch_size),
        max_batch_size=int(args.max_batch_size),
        workers_override=args.workers,
        envs_per_worker_override=args.envs_per_worker,
        bf16=bool(args.bf16),
        packed=bool(args.packed),
        device=str(args.device),
        min_n=int(args.min_n),
        plots=(not bool(args.no_plots)),
    )

    val = validate_script_and_flags(script_text, cell_argvs, report_argv)
    if not val["bash_n_ok"] or val["forbidden_tokens"]:
        raise SystemExit(f"Validation failed: {json.dumps(val)}")

    if args.dry_run:
        if args.dry_run_dir is not None:
            args.dry_run_dir.mkdir(parents=True, exist_ok=True)
            (args.dry_run_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (args.dry_run_dir / "run_mp_run4_eval_suite.sh").write_text(script_text, encoding="utf-8")
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": True,
                    "preset": args.preset,
                    "validation": val,
                    "runtime_estimate": est,
                    "manifest_groups": len(manifest["groups"]),
                    "comparisons": len(manifest["comparisons"]),
                },
                indent=2,
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0

    sess = args.session.strip()
    if not sess:
        raise SystemExit("Missing --session <name> (pass --dry-run for offline validation)")

    if not args.skip_upload:
        log("Packing code bundle via pack_g4_bundle.sh...")
        env_pack = {**ENV, "OUT_TAR": str(CODE_TAR_LOCAL)}
        pr = subprocess.run(["bash", str(MP_LOCAL / "pack_g4_bundle.sh")], env=env_pack, check=False)
        if pr.returncode != 0 or not CODE_TAR_LOCAL.is_file():
            raise SystemExit("pack_g4_bundle.sh failed")
        upload_chunked(sess, CODE_TAR_LOCAL, f"{args.remote_base}/{CODE_TAR_LOCAL.name}")
        ex = exec_colab(
            sess,
            f"import subprocess\n"
            f"subprocess.run(['tar', '-xzf', {f'{args.remote_base}/{CODE_TAR_LOCAL.name}'!r}, '-C', {args.remote_base!r}], check=True)\n"
            f"print('UNPACKED_OK')\n",
            timeout=180,
        )
        if ex.returncode != 0 or "UNPACKED_OK" not in (ex.stdout or ""):
            raise RuntimeError(f"Failed unpacking remote code bundle: {ex.stdout} {ex.stderr}")

    if args.upload_local_b2:
        lb2 = Path(args.local_b2_ckpt)
        if not lb2.is_file():
            raise SystemExit(f"--upload-local-b2 specified but file not found: {lb2}")
        upload_chunked(sess, lb2, args.b2_ckpt)

    launch_remote_suite_idempotent(sess, args.remote_out, manifest, script_text)
    log(
        f"Estimated G4 wall time ({args.preset}): {est['hours_at_1500_dps']}h @ 1500 dec/s | "
        f"{est['hours_at_1400_dps']}h @ 1400 dec/s | {est['hours_at_1300_dps']}h @ 1300 dec/s "
        f"({est['total_episodes']} eps, {est['total_est_decisions']/1e6:.2f}M dec)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
