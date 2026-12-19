#!/usr/bin/env python3
"""M1 Multiplayer MOPD Boot & Launch Script for Colab G4 (modelled on `g4_stage_c_boot.py`).

Hard safety guarantees:
  1. STRICTLY G4-only (`--gpu-order G4` enforced; hardware lock `vram>=75GB, ram>=140GB, vcpu>=32`).
  2. NEVER releases or stops the Colab session (zero `colab stop` calls anywhere in this script).
  3. Passes the hard `1050.0 CU` floor to `g4_phase1_guard.py` (`--cu-floor 1050.0 --max-spend 0.0 --max-wall-sec 0`).
  4. `WANDB_MODE=disabled` everywhere.
  5. Supports attaching to an existing G4 session (`--session <name>`) OR allocating a new G4 session.
  6. **IDEMPOTENT REMOTE LAUNCH**:
     - Writes `run_mp_m1_pipeline.sh` as a separate idempotent step.
     - Before spawning, checks BOTH `pipeline.pid` (`/proc/<pid>/cmdline`) AND live `/proc` scan for
       any existing `run_mp_m1_pipeline.sh` / `train_mp_mopd.py` process.
     - Inside `run_mp_m1_pipeline.sh` itself, acquires a non-blocking `flock` on `$OUT/pipeline.flock`.
     - If an exec retry fires after a timeout, detects `ALREADY_RUNNING_MP_M1_PID` and NEVER spawns
       duplicate pipelines.
  7. Crash detector ONLY in trainer (logs throughput; NEVER aborts on slow throughput).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

COLAB = os.environ.get("COLAB_CLI") or shutil.which("colab") or "colab"
BASE_LOCAL = Path(os.environ.get("SPIRE_COOP_REPO", str(Path(__file__).resolve().parents[2])))
INFRA_G4 = Path(__file__).resolve().parent
MP_LOCAL = Path(__file__).resolve().parent
OUT_LOCAL = Path(os.environ.get("SPIRE_OUTPUT_DIR", str(BASE_LOCAL / "outputs"))) / "mp_m1"

PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)
REMOTE_BASE = os.environ.get("SPIRE_COOP_REMOTE_BASE", "/content/spire_coop")
REMOTE_OUT = f"{REMOTE_BASE}/outputs/mp_m1"

ENV = {
    **os.environ,
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "COLAB_CLI_ASSIGN_RETRIES": "0",
}

_REDACT_RE = re.compile(
    r"(X-Colab-Runtime-Proxy-Token|colab-runtime-proxy-token|Authorization|Bearer|proxy[_-]?token|access[_-]?token)\s*[:=]\s*[^\s,'\";\)\]]+",
    re.IGNORECASE,
)


def redact(s: str) -> str:
    s = _REDACT_RE.sub(r"\1=<REDACTED>", s or "")
    s = re.sub(r"colab-runtime-proxy-token", "<redacted-hdr>", s, flags=re.IGNORECASE)
    return s


def log(msg: str) -> None:
    print(f"[mp-m1-boot {time.strftime('%H:%M:%S')}] {redact(msg)}", flush=True)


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


def get_usage() -> tuple[float | None, int | None, str]:
    r = run_colab(["usage"], timeout=40)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", txt)
    bal = float(m.group(1)) if m else None
    ma = re.search(r"Active assignments:\s*(\d+)", txt)
    n_act = int(ma.group(1)) if ma else None
    summary = " | ".join(
        ln.strip()
        for ln in txt.splitlines()
        if any(k in ln.lower() for k in ("balance", "usage rate", "active assignments"))
    )
    return bal, n_act, summary


def list_mp_m1_sessions() -> list[str]:
    r = run_colab(["sessions"], timeout=45)
    found: list[str] = []
    for ln in (r.stdout or "").splitlines():
        m = re.search(r"\[(sts2-mpm1-g4-[^\]]+)\]", ln)
        if m:
            found.append(m.group(1))
    return found


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def allocate_or_attach_g4(explicit_session: str, *, skip_cu_check: bool = False) -> tuple[str, float, str]:
    bal0, n_act0, usage0 = get_usage()
    log(f"Pre-boot usage: {usage0}")
    if (not skip_cu_check) and bal0 is not None and bal0 <= 1050.0:
        raise RuntimeError(f"Refusing to boot: balance {bal0:.2f} <= 1050.0 CU floor!")

    if explicit_session:
        log(f"Attaching to explicit G4 session: {explicit_session}")
        (OUT_LOCAL / "g4_session.txt").write_text(explicit_session + "\n", encoding="utf-8")
        return explicit_session, (bal0 or 1200.0), usage0

    if n_act0 and n_act0 > 0:
        existing = list_mp_m1_sessions()
        if existing:
            keep = existing[0]
            log(f"Reusing existing M1 G4 session: {keep}")
            (OUT_LOCAL / "g4_session.txt").write_text(keep + "\n", encoding="utf-8")
            return keep, (bal0 or 1200.0), usage0
        raise RuntimeError(
            f"Active assignment(s) detected ({n_act0}); pass --session <name> explicitly to attach to an existing G4 session."
        )

    attempt = 0
    base_wait_s = 10.0
    backoff_wait_s = 60.0
    cur_wait_s = base_wait_s
    _RATE_LIMIT_RE = re.compile(r"(429|rate[\s_-]*limit|too many requests|quota exceeded|resource_exhausted)", re.IGNORECASE)
    while True:
        existing = list_mp_m1_sessions()
        if existing:
            keep = existing[0]
            (OUT_LOCAL / "g4_session.txt").write_text(keep + "\n", encoding="utf-8")
            return keep, (bal0 or 1200.0), usage0
        attempt += 1
        sess = f"sts2-mpm1-g4-{time.strftime('%m%d%H%M%S')}"
        log(f"Attempt #{attempt}: requesting --gpu G4 (session={sess})...")
        try:
            r = run_colab(["new", "-s", sess, "--gpu", "G4"], timeout=90)
            if r.returncode == 0:
                log(f"ALLOCATED G4: {sess}")
                (OUT_LOCAL / "g4_session.txt").write_text(sess + "\n", encoding="utf-8")
                bal1, _, usage1 = get_usage()
                log(f"Post-alloc usage: {usage1}")
                return sess, (bal0 or bal1 or 1200.0), usage1
            combined = (r.stderr or "") + "\n" + (r.stdout or "")
            err_lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
            saw_rl = bool(_RATE_LIMIT_RE.search(combined))
            log(f"  G4 unavailable: {err_lines[-1] if err_lines else 'rc=' + str(r.returncode)}")
            cur_wait_s = backoff_wait_s if saw_rl else max(base_wait_s, cur_wait_s - 15.0)
        except subprocess.TimeoutExpired:
            log("  Timeout requesting G4; checking sessions...")
        time.sleep(cur_wait_s)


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


def upload_one_chunked(
    sess: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_mb: int = 15,
    expected_sha: str | None = None,
    remote_already_ok: bool = False,
) -> None:
    t0 = time.time()
    expected_sha = expected_sha or sha256_file(local_path)
    sz = local_path.stat().st_size
    if remote_already_ok:
        log(f"  SKIP {local_path.name} ({sz/(1024*1024):.1f}MB) already SHA-verified!")
        return
    chunk_bytes = chunk_mb * 1024 * 1024
    if sz <= chunk_bytes:
        _upload_small_with_retry(sess, local_path, remote_path)
        chk = exec_colab(
            sess,
            f"import hashlib\nh=hashlib.sha256()\nwith open({remote_path!r},'rb') as f:\n  for c in iter(lambda:f.read(1<<20),b''): h.update(c)\nassert h.hexdigest()=={expected_sha!r}\nprint('VERIFIED_SHA=' + h.hexdigest()[:12])\n",
            timeout=120,
        )
        if chk.returncode != 0 or "VERIFIED_SHA=" not in chk.stdout:
            raise RuntimeError(f"SHA verify failed for {local_path.name}")
    else:
        n_chunks = (sz + chunk_bytes - 1) // chunk_bytes
        remote_part_dir = f"{REMOTE_BASE}/chunks/{local_path.stem}"
        exec_colab(sess, f"import os; os.makedirs({remote_part_dir!r}, exist_ok=True)", timeout=90)
        with tempfile.TemporaryDirectory(prefix="mpchunk_") as td:
            part_files: list[tuple[Path, str]] = []
            with local_path.open("rb") as src:
                for idx in range(n_chunks):
                    lp = Path(td) / f"part_{idx:03d}"
                    lp.write_bytes(src.read(chunk_bytes))
                    part_files.append((lp, f"{remote_part_dir}/part_{idx:03d}"))
            with ThreadPoolExecutor(max_workers=4) as pex:
                futs = [pex.submit(_upload_small_with_retry, sess, lp, rp) for lp, rp in part_files]
                for f in futs:
                    f.result()
        merge_py = f"""
import hashlib, os, shutil
pdir = {remote_part_dir!r}
dst = {remote_path!r}
os.makedirs(os.path.dirname(dst), exist_ok=True)
h = hashlib.sha256()
with open(dst + '.tmp', 'wb') as out:
    for idx in range({n_chunks}):
        pp = f'{{pdir}}/part_{{idx:03d}}'
        with open(pp, 'rb') as inp:
            while True:
                b = inp.read(1 << 20)
                if not b:
                    break
                h.update(b)
                out.write(b)
got = h.hexdigest()
shutil.rmtree(pdir, ignore_errors=True)
assert got == {expected_sha!r}, f'sha256 mismatch: {{got}} != {expected_sha}'
os.replace(dst + '.tmp', dst)
print('VERIFIED_SHA=' + got[:12])
"""
        mr = exec_colab(sess, merge_py, timeout=180)
        if mr.returncode != 0 or "VERIFIED_SHA=" not in mr.stdout:
            raise RuntimeError(f"Remote merge/sha256 failed for {local_path.name}: {mr.stdout} {mr.stderr}")
    log(f"  uploaded & verified {local_path.name} ({sz/(1024*1024):.1f}MB, sha={expected_sha[:12]}) in {time.time()-t0:.1f}s")


def upload_and_verify(
    sess: str,
    init_ckpt: Path | None,
    remote_init_ckpt: str,
) -> None:
    exec_colab(
        sess,
        f"import os\nfor d in ('{REMOTE_BASE}/checkpoints', '{REMOTE_BASE}/chunks', '{REMOTE_OUT}/ckpts', '{REMOTE_OUT}/evals'): os.makedirs(d, exist_ok=True)\nprint('DIRS_OK')\n",
        timeout=90,
    )
    # Fast-pull 6 SpireNet v2.1 teachers from GitHub Releases if missing
    gh_base = "https://github.com/YuuLuo/spirenet/releases/download/v2.1"
    t_names = [p.name for p in sorted((BASE_LOCAL / "checkpoints").glob("*.pt"))]
    gh_code = f"""
import os, subprocess
from concurrent.futures import ThreadPoolExecutor
base = {gh_base!r}
names = {t_names!r}
def _dl(nm):
    dst = '{REMOTE_BASE}/checkpoints/' + nm
    if os.path.isfile(dst) and os.path.getsize(dst) > 1024 * 1024:
        return nm, 0
    r = subprocess.run(['curl', '-fsSL', '--max-time', '90', f'{{base}}/{{nm}}', '-o', dst], check=False)
    return nm, r.returncode
with ThreadPoolExecutor(max_workers=6) as ex:
    for nm, rc in ex.map(_dl, names):
        print(f'GH_PULL {{nm}} rc={{rc}}')
"""
    exec_colab(sess, gh_code, timeout=150)

    uploads: list[tuple[Path, str]] = [
        (Path("/tmp/mp_m1_g4_code.tar.gz"), f"{REMOTE_BASE}/mp_m1_g4_code.tar.gz"),
    ]
    if init_ckpt is not None:
        uploads.append((init_ckpt, remote_init_ckpt))
    for ck in sorted((BASE_LOCAL / "checkpoints").glob("*.pt")):
        uploads.append((ck, f"{REMOTE_BASE}/checkpoints/{ck.name}"))

    local_shas = {dst: sha256_file(src) for src, dst in uploads}
    batch_chk = exec_colab(
        sess,
        f"""
import hashlib, json, os
exp = {json.dumps(local_shas)}
ok = {{}}
for p, esha in exp.items():
    if os.path.isfile(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for c in iter(lambda: f.read(1<<20), b''): h.update(c)
        ok[p] = (h.hexdigest() == esha)
    else:
        ok[p] = False
print('BATCH_SHA:' + json.dumps(ok))
""",
        timeout=150,
    )
    m = re.search(r"BATCH_SHA:(\{.*\})", batch_chk.stdout or "")
    remote_ok_map: dict[str, bool] = json.loads(m.group(1)) if m else {}

    for src, dst in uploads:
        upload_one_chunked(
            sess,
            src,
            dst,
            chunk_mb=15,
            expected_sha=local_shas[dst],
            remote_already_ok=bool(remote_ok_map.get(dst, False)),
        )

    rext = exec_colab(
        sess,
        f"import subprocess\nsubprocess.run(['tar', '-xzf', '{REMOTE_BASE}/mp_m1_g4_code.tar.gz', '-C', '{REMOTE_BASE}'], check=True)\nprint('EXTRACT_OK')\n",
        timeout=90,
    )
    if rext.returncode != 0 or "EXTRACT_OK" not in rext.stdout:
        raise RuntimeError(f"Extract failed: {rext.stdout} {rext.stderr}")
    log("Extracted M1 multiplayer bundle and verified checkpoints.")


def run_remote_setup(sess: str) -> None:
    log("Running setup_mp_g4_linux.sh on remote G4...")
    code = f"""
import subprocess
r = subprocess.run(['bash', '{REMOTE_BASE}/mopd_sh/multiplayer/setup_mp_g4_linux.sh'], capture_output=True, text=True)
print(r.stdout)
if r.stderr: print("STDERR:", r.stderr)
print("SETUP_RC:", r.returncode)
"""
    r = exec_colab(sess, code, timeout=480)
    (OUT_LOCAL / "setup_mp_m1.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    if "SETUP_RC: 0" not in r.stdout or "ALL CHECKS PASSED!" not in r.stdout:
        raise RuntimeError(f"setup_mp_g4_linux.sh failed! Check {OUT_LOCAL / 'setup_mp_m1.log'}")
    log("Linux setup_mp_g4_linux.sh PASSED!")


def probe_g4_hardware(sess: str) -> dict[str, object]:
    code = """
import json, os, shutil, torch
props = torch.cuda.get_device_properties(0)
mem_gb = 0.0
with open('/proc/meminfo') as f:
    for ln in f:
        if ln.startswith('MemTotal:'):
            mem_gb = int(ln.split()[1]) / (1024 * 1024)
            break
du = shutil.disk_usage('/content')
info = {
    'gpu_name': props.name,
    'sm': f'{props.major}.{props.minor}',
    'vram_gb': round(props.total_memory / (1024**3), 1),
    'vcpu': os.cpu_count() or 8,
    'ram_gb': round(mem_gb, 1),
    'disk_free_gb': round(du.free / (1024**3), 1),
    'bf16_ok': bool(torch.cuda.is_bf16_supported()),
}
print('HW_INFO:' + json.dumps(info))
"""
    r = exec_colab(sess, code, timeout=60)
    m = re.search(r"HW_INFO:(\{.*\})", r.stdout or "")
    if not m:
        raise RuntimeError(f"Failed probing remote hardware: {r.stdout} {r.stderr}")
    hw = json.loads(m.group(1))
    is_g4 = float(hw["vram_gb"]) >= 75.0 and float(hw["ram_gb"]) >= 140.0 and int(hw["vcpu"]) >= 32
    hw["is_g4"] = is_g4
    (OUT_LOCAL / "hardware_info.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
    if not is_g4:
        raise RuntimeError(f"Refusing non-G4 hardware (G4-only lock; session NOT released): {hw}")
    log(f"Verified G4 hardware: {json.dumps(hw)}")
    return hw


def start_guard(sess: str, start_cu: float) -> int:
    guard_log = OUT_LOCAL / "mp_m1_guard.log"
    guard_pid = OUT_LOCAL / "mp_m1_guard.pid"
    with open(guard_log, "ab", buffering=0) as lf:
        p = subprocess.Popen(
            [
                PYTHON_BIN,
                "-u",
                str(INFRA_G4 / "keepalive_guard.py"),
                "--session", sess,
                "--remote-dir", REMOTE_OUT,
                "--local-dir", str(OUT_LOCAL),
                "--cu-floor", "1050.0",
                "--max-spend", "0.0",
                "--max-wall-sec", "0",
                "--start-cu", str(start_cu),
                "--interval", "60",
                "--sync-every", "180",
                "--done-grace-sec", "0",
            ],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=ENV,
        )
    guard_pid.write_text(f"{p.pid}\n", encoding="utf-8")
    log(f"Started CU/sync guard PID={p.pid} (floor=1050.0 CU, keep-alive mode, log={guard_log})")
    return p.pid


def build_remote_pipeline_script(
    remote_init_ckpt: str,
    *,
    target_urows: int = 6_000_000,
    milestone_urows: int = 2_000_000,
    workers: int = 32,
    envs_per_worker: int = 6,
    batch_urows: int = 2048,
    micro_bs: int = 128,
    lr_new: float = 3e-4,
    lr_base: float = 5e-5,
    shuffle_reservoir_mult: int = 16,
    mask_dominated_potion_discard: bool = False,
    skip_graph_check: bool = False,
) -> str:
    skip_gc = "1" if skip_graph_check else "0"
    mask_pot_flag = "--mask-dominated-potion-discard" if mask_dominated_potion_discard else ""
    return f"""#!/usr/bin/env bash
set -uo pipefail
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DOTNET_ROOT="$HOME/.dotnet"
export PATH="$DOTNET_ROOT:$HOME/.local/bin:$PATH"

BASE="{REMOTE_BASE}"
OUT="{REMOTE_OUT}"
INIT_CKPT="{remote_init_ckpt}"
export PYTHONPATH="$BASE/mopd_sh/multiplayer/train:$BASE/mopd_sh/multiplayer:$BASE/mopd_sh/feature_redesign:$BASE/mopd_sh/g4_opt:$BASE/mopd_sh:$BASE/spirenet/py:$BASE/ppo_py"
mkdir -p "$OUT/ckpts" "$OUT/evals"

# Double-idempotency guard: non-blocking flock ensures only ONE pipeline instance can ever run
exec 9>"$OUT/pipeline.flock"
if ! flock -n 9; then
  echo "[mp-m1-pipeline $(date '+%F %T')] ALREADY_RUNNING (flock held); exiting cleanly without duplicating." | tee -a "$OUT/pipeline.log"
  exit 0
fi
echo "$$" > "$OUT/pipeline.pid"

rm -f "$OUT/phase1_done.flag" "$OUT/phase1_failed.flag"

log_msg() {{
  echo "[mp-m1-pipeline $(date '+%F %T')] $1" | tee -a "$OUT/pipeline.log" "$OUT/train_phase1_5m.log"
}}

log_msg "START M1 Multiplayer MOPD (pid=$$ init=$INIT_CKPT target_urows={target_urows})"

# ---------------- Phase 0: 6-Teacher Shared-Pool CUDA Graph Check ----------------
TEACHER_GRAPH_FLAGS="--use-teacher-graph"
if [ "{skip_gc}" -eq 0 ]; then
  log_msg "Phase 0: Verifying 6-teacher shared-pool CUDA Graphs (max_batch=128, extended-tokens)..."
  python3 -u "$BASE/mopd_sh/feature_redesign/shared_pool_teacher_graph.py" \\
    --verify-6-teachers \\
    --teacher-dir "$BASE/checkpoints" \\
    --vocab-dir "$BASE/spirenet/host/vocab" \\
    --host-cmd "$BASE/mopd_sh/run_spirehost_linux.sh" \\
    --rounds 100 \\
    --max-batch 128 \\
    --cover-max-batch \\
    --extended-tokens \\
    --out "$OUT/shared_pool_graph_check.json" \\
    > "$OUT/shared_pool_graph_check.log" 2>&1
  RC_G=$?
  if [ "$RC_G" -eq 0 ]; then
    TEACHER_GRAPH_FLAGS="--use-teacher-graph"
    log_msg "Phase 0 PASSED! Using SharedPoolFixedBucketTeacherRunner with 4-seat mp_teacher_buckets."
  else
    TEACHER_GRAPH_FLAGS=""
    log_msg "Phase 0 WARN (rc=$RC_G); falling back cleanly to eager teachers."
  fi
fi

# ---------------- Phase 1: M1 Multi-Seat MOPD Training (6.0M urows, 2M milestones) ----------------
RESUME_ARG=""
if [ -f "$OUT/ckpts/latest_resume_state.pt" ]; then
  RESUME_ARG="--resume-ckpt $OUT/ckpts/latest_resume_state.pt"
  log_msg "Auto-resuming from $OUT/ckpts/latest_resume_state.pt"
fi

log_msg "Starting M1 trainer: {workers}w x {envs_per_worker}e, seats=1/2/3/4@10/30/30/30, comm=75%, lr={lr_new}/{lr_base}..."
python3 -u "$BASE/mopd_sh/multiplayer/train/train_mp_mopd.py" \\
  $TEACHER_GRAPH_FLAGS \\
  $RESUME_ARG \\
  {mask_pot_flag} \\
  --student-ckpt "$INIT_CKPT" \\
  --teacher-dir "$BASE/checkpoints" \\
  --vocab-dir "$BASE/spirenet/host/vocab" \\
  --panel-dir "$BASE/spirenet/eval/panels" \\
  --host-cmd "$BASE/mopd_sh/run_spirehost_linux.sh" \\
  --out-dir "$OUT" \\
  --pid-file "$OUT/train.pid" \\
  --workers {workers} \\
  --envs-per-worker {envs_per_worker} \\
  --stagger-sec 0.15 \\
  --worker-timeout-sec 240 \\
  --seat-choices "1,2,3,4" \\
  --seat-probs "0.10,0.30,0.30,0.30" \\
  --comm-on-prob 0.75 \\
  --ascension 10 \\
  --flags 15131 \\
  --max-host-steps 8000 \\
  --drop-aborted-mode episode \\
  --teacher-seat-cond-mode override_sp \\
  --teacher-graph-max-batch 128 \\
  --teacher-split-tok 80 \\
  --target-urows {target_urows} \\
  --milestone-urows {milestone_urows} \\
  --batch-urows {batch_urows} \\
  --shuffle-reservoir-mult {shuffle_reservoir_mult} \\
  --micro-bs {micro_bs} \\
  --lr-new {lr_new} \\
  --lr-base {lr_base} \\
  --lr-min-ratio 0.1 \\
  --warmup-frac 0.05 \\
  --weight-decay 1e-4 \\
  --ema-decay 0.995 \\
  --jsd-beta 0.5 \\
  --combat-weight 1.0 \\
  --ooc-weight 3.0 \\
  --max-grad-norm 1.0 \\
  --policy-temp 0.5 \\
  --save-every-sec 540 \\
  --log-every 1 \\
  --packed \\
  --bf16 \\
  --device cuda \\
  2>&1 | tee -a "$OUT/train_mp_m1_6m.log" "$OUT/train_phase1_5m.log"
RC_TR=${{PIPESTATUS[0]}}
log_msg "M1 trainer exited with rc=$RC_TR"

if [ "$RC_TR" -ne 0 ]; then
  log_msg "M1 FAILED rc=$RC_TR (keeping G4 session alive)."
  echo "MP_M1_FAILED rc=$RC_TR" > "$OUT/phase1_failed.flag"
  exit "$RC_TR"
fi

log_msg "M1 MULTIPLAYER MOPD {target_urows} UROWS ALL DONE! (Keeping G4 session alive.)"
echo "MP_M1_ALL_DONE" > "$OUT/phase1_done.flag"
"""


def build_idempotent_launch_python(remote_out: str, pipeline_sh_path: str) -> str:
    """Build remote Python snippet that checks live pipeline PID BEFORE spawning.

    Guaranteed idempotent across `colab exec` timeouts and retries:
      1. Reads `{remote_out}/pipeline.pid` and verifies `/proc/<pid>/cmdline` matches the pipeline.
      2. Scans `/proc/*/cmdline` for any live `run_mp_m1_pipeline.sh` or `train_mp_mopd.py`.
      3. Only spawns if NO existing pipeline is alive; otherwise prints `ALREADY_RUNNING_MP_M1_PID:<pid>`.
    """
    return f"""
import os, subprocess
from pathlib import Path

out_dir = Path({remote_out!r})
sh_path = Path({pipeline_sh_path!r})
pid_file = out_dir / 'pipeline.pid'

def _cmdline(pid: int) -> str:
    try:
        return Path(f'/proc/{{pid}}/cmdline').read_bytes().replace(b'\\x00', b' ').decode('utf-8', errors='replace')
    except Exception:
        return ''

def _find_live_pipeline_pid() -> int | None:
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding='utf-8').strip())
            if pid > 1:
                os.kill(pid, 0)
                cmd = _cmdline(pid)
                if 'run_mp_m1_pipeline.sh' in cmd or 'train_mp_mopd.py' in cmd:
                    return pid
        except Exception:
            pass
    my_pid = os.getpid()
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        cmd = _cmdline(pid)
        if 'run_mp_m1_pipeline.sh' in cmd or 'train_mp_mopd.py' in cmd:
            return pid
    return None

live_pid = _find_live_pipeline_pid()
if live_pid is not None:
    print('ALREADY_RUNNING_MP_M1_PID:', live_pid)
else:
    with open(out_dir / 'pipeline_launcher.log', 'ab') as lf:
        p = subprocess.Popen(
            ['bash', str(sh_path)],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file.write_text(str(p.pid), encoding='utf-8')
    print('LAUNCHED_MP_M1_PID:', p.pid)
"""


def launch_mp_m1_pipeline(
    sess: str,
    remote_init_ckpt: str,
    *,
    target_urows: int = 6_000_000,
    milestone_urows: int = 2_000_000,
    workers: int = 32,
    envs_per_worker: int = 6,
    batch_urows: int = 2048,
    micro_bs: int = 128,
    lr_new: float = 3e-4,
    lr_base: float = 5e-5,
    shuffle_reservoir_mult: int = 16,
    mask_dominated_potion_discard: bool = False,
    skip_graph_check: bool = False,
) -> None:
    pipeline_sh = build_remote_pipeline_script(
        remote_init_ckpt,
        target_urows=target_urows,
        milestone_urows=milestone_urows,
        workers=workers,
        envs_per_worker=envs_per_worker,
        batch_urows=batch_urows,
        micro_bs=micro_bs,
        lr_new=lr_new,
        lr_base=lr_base,
        shuffle_reservoir_mult=shuffle_reservoir_mult,
        mask_dominated_potion_discard=mask_dominated_potion_discard,
        skip_graph_check=skip_graph_check,
    )
    sh_path = f"{REMOTE_OUT}/run_mp_m1_pipeline.sh"

    # Step A: Idempotently write the remote pipeline script first
    write_code = f"""
import os
from pathlib import Path
sh = Path({sh_path!r})
sh.parent.mkdir(parents=True, exist_ok=True)
sh.write_text({pipeline_sh!r}, encoding='utf-8')
os.chmod(sh, 0o755)
print('WROTE_PIPELINE_SH')
"""
    rw = exec_colab(sess, write_code, timeout=60, retries=3)
    if rw.returncode != 0 or "WROTE_PIPELINE_SH" not in rw.stdout:
        raise RuntimeError(f"Failed writing remote pipeline script: {rw.stdout} {rw.stderr}")

    # Step B: Idempotent launch (safe to retry after timeout — checks live PID first!)
    launch_code = build_idempotent_launch_python(REMOTE_OUT, sh_path)
    r = exec_colab(sess, launch_code, timeout=60, retries=3)
    log(f"Launch output: {r.stdout.strip()} {r.stderr.strip()}")
    if "LAUNCHED_MP_M1_PID:" in r.stdout:
        log("M1 multiplayer pipeline LAUNCHED on G4!")
    elif "ALREADY_RUNNING_MP_M1_PID:" in r.stdout:
        log("M1 multiplayer pipeline ALREADY RUNNING on G4 (idempotent skip; zero duplicates spawned)!")
    else:
        raise RuntimeError(f"Failed launching M1 pipeline: {r.stdout} {r.stderr}")


def main() -> int:
    ap = argparse.ArgumentParser(description="G4-only M1 Multiplayer MOPD Launcher (NEVER releases session)")
    ap.add_argument("--session", default="", help="Optional existing G4 session name to attach to")
    ap.add_argument(
        "--init-ckpt",
        default=str(BASE_LOCAL / "mopd_sh/g4_outputs/plan2_align/ckpts/spire_student_ema_41.0M_bf16.pt"),
        help="Local 41M solo student EMA checkpoint to upload",
    )
    ap.add_argument(
        "--remote-init-ckpt",
        default="",
        help="Optional already-on-G4 checkpoint path (skips uploading --init-ckpt)",
    )
    ap.add_argument("--gpu-order", default="G4", help="Strictly G4 ONLY")
    ap.add_argument("--target-urows", type=int, default=6_000_000)
    ap.add_argument("--milestone-urows", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--envs-per-worker", type=int, default=6)
    ap.add_argument("--batch-urows", type=int, default=2048)
    ap.add_argument("--shuffle-reservoir-mult", type=int, default=16)
    ap.add_argument("--mask-dominated-potion-discard", action="store_true")
    ap.add_argument("--micro-bs", type=int, default=128)
    ap.add_argument("--lr-new", type=float, default=3e-4)
    ap.add_argument("--lr-base", type=float, default=5e-5)
    ap.add_argument("--skip-graph-check", action="store_true")
    ap.add_argument("--no-guard", action="store_true", help="Do not spawn a new local CU guard (reuse existing keep-alive guard)")
    ap.add_argument("--skip-cu-check", action="store_true", help="Bypass the 1050.0 CU pre-boot floor check (when G4 has no CU floor)")
    args = ap.parse_args()

    gpu_order = tuple(g.strip().upper() for g in args.gpu_order.split(",") if g.strip())
    assert gpu_order == ("G4",), f"M1 launch is locked strictly to ('G4',) ONLY; got {gpu_order}!"

    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    local_init: Path | None = None
    if args.remote_init_ckpt:
        remote_init = args.remote_init_ckpt
    else:
        local_init = Path(args.init_ckpt)
        assert local_init.is_file(), f"Missing --init-ckpt: {local_init}"
        remote_init = f"{REMOTE_OUT}/ckpts/{local_init.name}"

    subprocess.run(["bash", str(INFRA_G4 / "pack_g4_bundle.sh")], check=True)

    # NOTE: NEVER calls `colab stop` — session is NEVER released by this boot script!
    sess, start_cu, _usage = allocate_or_attach_g4(args.session, skip_cu_check=bool(args.skip_cu_check))
    upload_and_verify(sess, local_init, remote_init)
    run_remote_setup(sess)
    probe_g4_hardware(sess)
    launch_mp_m1_pipeline(
        sess,
        remote_init,
        target_urows=int(args.target_urows),
        milestone_urows=int(args.milestone_urows),
        workers=int(args.workers),
        envs_per_worker=int(args.envs_per_worker),
        batch_urows=int(args.batch_urows),
        micro_bs=int(args.micro_bs),
        lr_new=float(args.lr_new),
        lr_base=float(args.lr_base),
        shuffle_reservoir_mult=int(args.shuffle_reservoir_mult),
        mask_dominated_potion_discard=bool(args.mask_dominated_potion_discard),
        skip_graph_check=bool(args.skip_graph_check),
    )
    if not args.no_guard:
        start_guard(sess, start_cu)
        log(f"MP_M1_BOOT_AND_LAUNCH_SUCCESS! session={sess} (session will NOT be released; 1050 CU floor guard active)")
    else:
        log(f"MP_M1_BOOT_AND_LAUNCH_SUCCESS! session={sess} (--no-guard set; reusing existing keep-alive guard)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
