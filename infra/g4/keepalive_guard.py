#!/usr/bin/env python3
"""Detached Mac-side Colab G4 keepalive, CU floor guard (<=1250 CU), and milestone sync daemon."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

COLAB = os.environ.get("COLAB_CLI") or shutil.which("colab") or "colab"

ENV = {**os.environ, "WANDB_MODE": "disabled", "WANDB_DISABLED": "true"}


def log(msg: str) -> None:
    print(f"[g4-guard {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_colab(args: list[str], *, stdin_text: str | None = None, timeout: int = 90) -> subprocess.CompletedProcess:
    return subprocess.run(
        [COLAB, *args],
        env=ENV,
        input=stdin_text,
        stdin=None if stdin_text is not None else subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def exec_colab(sess: str, code: str, timeout: int = 90) -> subprocess.CompletedProcess:
    return run_colab(["exec", "-s", sess, "--timeout", "0"], stdin_text=code, timeout=timeout)


def parse_balance() -> tuple[float | None, str]:
    r = run_colab(["usage"], timeout=40)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", txt)
    bal = float(m.group(1)) if m else None
    summary = " | ".join(ln.strip() for ln in txt.splitlines() if "balance" in ln.lower() or "usage rate" in ln.lower() or "active assignments" in ln.lower())
    return bal, summary


def sync_files(sess: str, remote_dir: str, local_dir: Path, synced: set[str]) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    # List remote outputs & ckpts
    code = f"""
import os, json
out = []
for sub in ("", "ckpts", "evals"):
    d = os.path.join({remote_dir!r}, sub)
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            fp = os.path.join(d, fn)
            if os.path.isfile(fp) and (fn == "train_10m.log" or fn.endswith(".json") or fn.endswith(".jsonl") or fn.endswith(".flag") or (fn.startswith("mopd_sh_ema_") and fn.endswith("_bf16.pt"))):
                out.append((os.path.relpath(fp, {remote_dir!r}), os.path.getsize(fp)))
print("SYNC_LIST:" + json.dumps(out))
"""
    r = exec_colab(sess, code, timeout=60)
    m = re.search(r"SYNC_LIST:(\[.*\])", r.stdout or "")
    if not m:
        return
    items = json.loads(m.group(1))
    for rel, sz in items:
        key = f"{rel}:{sz}"
        is_log = rel.endswith(".jsonl") or rel.endswith(".json") or rel.endswith(".flag") or rel.endswith(".log")
        if (not is_log) and key in synced:
            continue
        if is_log and key in synced:
            continue
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = f"{remote_dir}/{rel}"
        dr = run_colab(["download", "-s", sess, src, str(dst)], timeout=180)
        if dr.returncode == 0 and dst.exists():
            synced.add(key)
            log(f"SYNCED {rel} ({sz:,} bytes)")
        else:
            log(f"WARN sync failed for {rel}: {(dr.stderr or dr.stdout or '')[:160]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--remote-dir", default=os.environ.get("SPIRE_COOP_REMOTE_BASE", "/content/spire_coop") + "/outputs")
    ap.add_argument("--local-dir", default="<LOCAL_SPIRE_PATH>")
    ap.add_argument("--cu-floor", type=float, default=1250.0)
    ap.add_argument("--max-spend", type=float, default=44.0)
    ap.add_argument("--start-cu", type=float, default=0.0)
    ap.add_argument("--interval", type=int, default=240)
    args = ap.parse_args()

    local_dir = Path(args.local_dir)
    synced: set[str] = set()
    start_bal = args.start_cu
    if start_bal <= 0:
        b, s = parse_balance()
        start_bal = b or 1510.30
        log(f"Initial CU: {s}")

    while True:
        try:
            # 1. Keepalive heartbeat + check remote process
            hb = exec_colab(args.session, "import time; print('HEARTBEAT', int(time.time()))\n", timeout=45)
            if hb.returncode != 0:
                log(f"Keepalive WARN (rc={hb.returncode}): {(hb.stderr or hb.stdout or '')[:160]}")
            else:
                log("Keepalive OK")

            # 2. Check CU floor & budget
            bal, summary = parse_balance()
            log(f"CU status: {summary}")
            if bal is not None:
                spent = start_bal - bal
                if bal <= args.cu_floor or spent >= args.max_spend:
                    log(f"EMERGENCY STOP triggered! bal={bal:.2f} (floor={args.cu_floor}) spent={spent:.2f} (max={args.max_spend})")
                    sync_files(args.session, args.remote_dir, local_dir, synced)
                    run_colab(["stop", "-s", args.session], timeout=60)
                    log(f"Stopped session {args.session} cleanly.")
                    return 0

            # 3. Sync new logs, evals, and 2.5M EMA checkpoints
            sync_files(args.session, args.remote_dir, local_dir, synced)
        except Exception as exc:
            log(f"Loop exception: {exc}")

        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
