#!/usr/bin/env python3
"""Stage C Online PPO Boot & Launch Script for Colab G4 (mirrors `g4_plan2_boot.py` style).

Hard safety guarantees:
  1. STRICTLY G4-only (`--gpu-order G4` enforced; NEVER A100/H100/L4).
  2. NEVER releases or stops the Colab session (no `colab stop` calls anywhere in this script).
  3. Passes the hard `1050.0 CU` floor to `g4_phase1_guard.py` (`--cu-floor 1050.0 --max-spend 0.0 --max-wall-sec 0`).
  4. `WANDB_MODE=disabled` everywhere.
  5. Supports either attaching to an already-running G4 session (`--session <name>`) once Stage B
     distillation finishes, OR allocating a new G4 session.
  6. Remote pipeline runs:
     - Phase 0: 6-teacher shared-pool CUDA Graph check (`--cover-max-batch --extended-tokens`)
     - Phase 0.5: Stage C 3-min G4 throughput & parity pre-check (§9 Assumption #4)
     - Phase C0: Value & `pwin_head` warm-start (`0.5M`, gates `EV > 0.65`, `AUROC > 0.85`)
     - Phase C1: Online PPO (`8M`, `batch=32768`, `mb=4096`, `2 epochs`, `T=1.0`, per-char β schedule,
       per-char workers `NECROBINDER=8,FOOL=8,SILENT=4,REGENT=4,DEFECT=3,IRONCLAD=3`,
       `--use-shared-teacher-graph --teacher-graph-cover-batch --rollout-char-group 3`,
       2M milestone paired eval on `blind1000[200:400]` with rollback + 1.5x β + 4M midpoint gate).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COLAB = os.environ.get("COLAB_CLI") or shutil.which("colab") or "colab"
BASE_LOCAL = Path(os.environ.get("SPIRE_COOP_REPO", str(Path(__file__).resolve().parents[2])))
INFRA_G4 = Path(__file__).resolve().parent
RL_LOCAL = Path(__file__).resolve().parent
OUT_LOCAL = Path(os.environ.get("SPIRE_OUTPUT_DIR", str(BASE_LOCAL / "outputs"))) / "solo_ppo"

PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)
REMOTE_BASE = os.environ.get("SPIRE_COOP_REMOTE_BASE", "/content/spire_coop")
REMOTE_OUT = f"{REMOTE_BASE}/outputs/solo_ppo"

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
    print(f"[stage-c-boot {time.strftime('%H:%M:%S')}] {redact(msg)}", flush=True)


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


def list_stage_c_sessions() -> list[str]:
    r = run_colab(["sessions"], timeout=45)
    found: list[str] = []
    for ln in (r.stdout or "").splitlines():
        m = re.search(r"\[(sts2-stagec-g4-[^\]]+)\]", ln)
        if m:
            found.append(m.group(1))
    return found


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def allocate_or_attach_g4(explicit_session: str) -> tuple[str, float, str]:
    bal0, n_act0, usage0 = get_usage()
    log(f"Pre-boot usage: {usage0}")
    if bal0 is not None and bal0 <= 1050.0:
        raise RuntimeError(f"Refusing to boot: balance {bal0:.2f} <= 1050.0 CU floor!")

    if explicit_session:
        log(f"Attaching to explicit G4 session: {explicit_session}")
        (OUT_LOCAL / "g4_session.txt").write_text(explicit_session + "\n", encoding="utf-8")
        return explicit_session, (bal0 or 1200.0), usage0

    if n_act0 and n_act0 > 0:
        existing = list_stage_c_sessions()
        if existing:
            keep = existing[0]
            log(f"Reusing existing Stage C G4 session: {keep}")
            (OUT_LOCAL / "g4_session.txt").write_text(keep + "\n", encoding="utf-8")
            return keep, (bal0 or 1200.0), usage0
        raise RuntimeError(
            f"Active assignment(s) detected ({n_act0}); pass --session <name> explicitly to reuse an existing G4 session."
        )

    attempt = 0
    base_wait_s = 10.0
    backoff_wait_s = 60.0
    cur_wait_s = base_wait_s
    _RATE_LIMIT_RE = re.compile(r"(429|rate[\s_-]*limit|too many requests|quota exceeded|resource_exhausted)", re.IGNORECASE)
    while True:
        existing = list_stage_c_sessions()
        if existing:
            keep = existing[0]
            (OUT_LOCAL / "g4_session.txt").write_text(keep + "\n", encoding="utf-8")
            return keep, (bal0 or 1200.0), usage0
        attempt += 1
        sess = f"sts2-stagec-g4-{time.strftime('%m%d%H%M%S')}"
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
            if saw_rl:
                cur_wait_s = backoff_wait_s
            else:
                cur_wait_s = max(base_wait_s, cur_wait_s - 15.0)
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
        with tempfile.TemporaryDirectory(prefix="scchunk_") as td:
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
    baseline_eval_json: Path | None,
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
        (Path("/tmp/stage_c_g4_code.tar.gz"), f"{REMOTE_BASE}/stage_c_g4_code.tar.gz"),
    ]
    if init_ckpt is not None:
        uploads.append((init_ckpt, remote_init_ckpt))
    if baseline_eval_json is not None and baseline_eval_json.is_file():
        uploads.append((baseline_eval_json, f"{REMOTE_OUT}/evals/stage_b_baseline.json"))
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
        f"import subprocess\nsubprocess.run(['tar', '-xzf', '{REMOTE_BASE}/stage_c_g4_code.tar.gz', '-C', '{REMOTE_BASE}'], check=True)\nprint('EXTRACT_OK')\n",
        timeout=90,
    )
    if rext.returncode != 0 or "EXTRACT_OK" not in rext.stdout:
        raise RuntimeError(f"Extract failed: {rext.stdout} {rext.stderr}")
    log("Extracted Stage C bundle and verified checkpoints.")


def run_remote_setup(sess: str) -> None:
    log("Running setup_stage_c_g4_linux.sh on remote G4...")
    code = f"""
import subprocess
r = subprocess.run(['bash', '{REMOTE_BASE}/mopd_sh/rl_finetune/setup_stage_c_g4_linux.sh'], capture_output=True, text=True)
print(r.stdout)
if r.stderr: print("STDERR:", r.stderr)
print("SETUP_RC:", r.returncode)
"""
    r = exec_colab(sess, code, timeout=480)
    (OUT_LOCAL / "setup_stage_c.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    if "SETUP_RC: 0" not in r.stdout or "ALL CHECKS PASSED!" not in r.stdout:
        raise RuntimeError(f"setup_stage_c_g4_linux.sh failed! Check {OUT_LOCAL / 'setup_stage_c.log'}")
    log("Linux setup_stage_c_g4_linux.sh PASSED!")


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
    guard_log = OUT_LOCAL / "stage_c_guard.log"
    guard_pid = OUT_LOCAL / "stage_c_guard.pid"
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


def launch_stage_c_pipeline(
    sess: str,
    remote_init_ckpt: str,
    remote_baseline_eval: str,
    *,
    skip_smoke_check: bool = False,
) -> None:
    baseline_flag = (
        f'--baseline-eval-json "{remote_baseline_eval}"' if remote_baseline_eval else ""
    )
    smoke_flag = "1" if skip_smoke_check else "0"
    pipeline_sh = f"""#!/usr/bin/env bash
set -uo pipefail
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DOTNET_ROOT="$HOME/.dotnet"
export PATH="$DOTNET_ROOT:$HOME/.local/bin:$PATH"

BASE="{REMOTE_BASE}"
OUT="{REMOTE_OUT}"
INIT_CKPT="{remote_init_ckpt}"
export PYTHONPATH="$BASE/mopd_sh/rl_finetune:$BASE/mopd_sh/feature_redesign:$BASE/mopd_sh/g4_opt:$BASE/spirenet/py:$BASE/ppo_py"
mkdir -p "$OUT/ckpts" "$OUT/evals"
rm -f "$OUT/phase1_done.flag" "$OUT/phase1_failed.flag"

log_msg() {{
  echo "[stage-c-pipeline $(date '+%F %T')] $1" | tee -a "$OUT/pipeline.log" "$OUT/train_phase1_5m.log"
}}

log_msg "START Stage C Online PPO (init=$INIT_CKPT)"

# ---------------- Phase 0: Shared-Pool Fixed-Bucket 6-Teacher CUDA Graph Check ----------------
log_msg "Phase 0: Checking 6-teacher shared-pool CUDA Graphs (cover-max-batch + extended-tokens, max_batch=192)..."
python3 -u "$BASE/mopd_sh/feature_redesign/shared_pool_teacher_graph.py" \\
  --verify-6-teachers \\
  --teacher-dir "$BASE/checkpoints" \\
  --vocab-dir "$BASE/spirenet/host/vocab" \\
  --host-cmd "$BASE/mopd_sh/run_spirehost_linux.sh" \\
  --rounds 150 \\
  --max-batch 192 \\
  --cover-max-batch \\
  --extended-tokens \\
  --out "$OUT/shared_pool_graph_check.json" \\
  > "$OUT/shared_pool_graph_check.log" 2>&1
RC_G=$?
TEACHER_GRAPH_FLAGS=""
if [ "$RC_G" -eq 0 ]; then
  TEACHER_GRAPH_FLAGS="--use-shared-teacher-graph --teacher-graph-cover-batch --teacher-graph-extended-tokens"
  log_msg "Phase 0 PASSED! Using SharedPoolFixedBucketTeacherRunner with cover-max-batch + extended-tokens."
else
  log_msg "Phase 0 WARN (rc=$RC_G); falling back cleanly to eager teachers."
fi

# ---------------- Phase 0.5: G4 Assumption #4 Throughput & Parity Pre-Check ----------------
if [ "{smoke_flag}" -eq 0 ]; then
  log_msg "Phase 0.5: Running Stage C G4 3-step PPO throughput & parity pre-check..."
  python3 -u "$BASE/mopd_sh/rl_finetune/train_stage_c_ppo.py" \\
    $TEACHER_GRAPH_FLAGS \\
    --phase ppo \\
    --init-ckpt "$INIT_CKPT" \\
    --teacher-dir "$BASE/checkpoints" \\
    --vocab-dir "$BASE/spirenet/host/vocab" \\
    --panel-dir "$BASE/spirenet/eval/panels" \\
    --host-cmd "$BASE/mopd_sh/run_spirehost_linux.sh" \\
    --out-dir "/tmp/stage_c_g4_precheck" \\
    --rollout-batch-size 16384 \\
    --minibatch-size 4096 \\
    --micro-bs 512 \\
    --ppo-epochs 2 \\
    --max-steps 3 \\
    --workers-per-char-map "NECROBINDER=8,FOOL=8,SILENT=4,REGENT=4,DEFECT=3,IRONCLAD=3" \\
    --envs-per-worker 22 \\
    --rollout-char-group 3 \\
    --worker-precollate \\
    --save-every-sec 0 \\
    --bf16 \\
    --device cuda \\
    > "$OUT/stage_c_precheck.log" 2>&1
  RC_PC=$?
  cp /tmp/stage_c_g4_precheck/packed_rl_parity.json "$OUT/packed_rl_parity.json" 2>/dev/null || true
  if [ "$RC_PC" -ne 0 ]; then
    rm -rf /tmp/stage_c_g4_precheck || true
    log_msg "Phase 0.5 PRE-CHECK FAILED rc=$RC_PC"
    echo "STAGE_C_PRECHECK_FAILED rc=$RC_PC" > "$OUT/phase1_failed.flag"
    exit "$RC_PC"
  fi
  PC_STATUS=$(python3 -c "
import json
from pathlib import Path
jl = Path('/tmp/stage_c_g4_precheck/train_stage_c_ppo.jsonl')
recs = [json.loads(ln) for ln in jl.read_text(encoding='utf-8').splitlines() if ln.strip()] if jl.is_file() else []
if len(recs) >= 2 and float(recs[-1].get('wall_s', 0)) > float(recs[0].get('wall_s', 0)):
    sps = (int(recs[-1]['urows']) - int(recs[0]['urows'])) / (float(recs[-1]['wall_s']) - float(recs[0]['wall_s']))
elif recs:
    sps = float(recs[-1].get('ups', 0.0))
else:
    sps = 0.0
rep = {{'steady_sps': round(sps, 1), 'n_steps': len(recs), 'stall_floor_sps': 300.0, 'target_sps': 800.0}}
Path('$OUT/stage_c_precheck_summary.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
if sps < 300.0:
    print(f'STALL {{sps:.1f}}')
elif sps < 800.0:
    print(f'WARN_LT800 {{sps:.1f}}')
else:
    print(f'OK {{sps:.1f}}')
")
  rm -rf /tmp/stage_c_g4_precheck || true
  tail -n 5 "$OUT/stage_c_precheck.log" | tee -a "$OUT/pipeline.log" "$OUT/train_phase1_5m.log"
  if [[ "$PC_STATUS" == STALL* ]]; then
    log_msg "Phase 0.5 PRE-CHECK STALL/CRASH ($PC_STATUS sps < 300.0 sps floor)! Aborting (keeping G4 alive)."
    echo "STAGE_C_PRECHECK_STALL $PC_STATUS" > "$OUT/phase1_failed.flag"
    exit 42
  elif [[ "$PC_STATUS" == WARN_LT800* ]]; then
    log_msg "Phase 0.5 PRE-CHECK WARN: $PC_STATUS sps (< 800 target, >= 300 stall floor); logging and continuing (goal over speed)."
  else
    log_msg "Phase 0.5 PRE-CHECK PASSED ($PC_STATUS sps >= 800 target)!"
  fi
fi

# ---------------- Phase C0 + C1: Value Warm-Start (0.5M) + Online PPO (8.0M) ----------------
log_msg "Starting Stage C full run (C0 0.5M -> C1 8.0M, 2M milestones + paired eval on blind1000[200:400])..."
RESUME_ARG=""
if [ -f "$OUT/ckpts/latest_resume_state.pt" ]; then
  RESUME_ARG="--resume-ckpt $OUT/ckpts/latest_resume_state.pt"
  log_msg "Auto-resuming from $OUT/ckpts/latest_resume_state.pt"
fi

python3 -u "$BASE/mopd_sh/rl_finetune/train_stage_c_ppo.py" \\
  $TEACHER_GRAPH_FLAGS \\
  $RESUME_ARG \\
  {baseline_flag} \\
  --phase both \\
  --init-ckpt "$INIT_CKPT" \\
  --teacher-dir "$BASE/checkpoints" \\
  --vocab-dir "$BASE/spirenet/host/vocab" \\
  --panel-dir "$BASE/spirenet/eval/panels" \\
  --host-cmd "$BASE/mopd_sh/run_spirehost_linux.sh" \\
  --out-dir "$OUT" \\
  --pid-file "$OUT/train.pid" \\
  --c0-target-samples 500000 \\
  --c0-min-samples 200000 \\
  --c0-max-samples 750000 \\
  --c0-batch-size 16384 \\
  --c0-epochs-per-batch 2 \\
  --c0-lr 1e-4 \\
  --c0-ev-gate 0.65 \\
  --c0-auroc-gate 0.85 \\
  --target-samples 8000000 \\
  --rollout-batch-size 32768 \\
  --minibatch-size 4096 \\
  --micro-bs 512 \\
  --ppo-epochs 2 \\
  --gamma 0.9998 \\
  --gae-lambda 0.95 \\
  --clip-eps 0.2 \\
  --vf-coef 0.5 \\
  --pwin-coef 0.1 \\
  --value-grad-scale 0.25 \\
  --lr 3e-5 \\
  --lr-min 5e-6 \\
  --lr-v 1e-4 \\
  --lr-v-min 2e-5 \\
  --warmup-steps 20 \\
  --max-grad-norm 0.5 \\
  --ent-coef-start 0.005 \\
  --ent-coef-end 0.001 \\
  --kl-lr-target 0.015 \\
  --kl-early-stop 0.025 \\
  --student-rollout-temp 1.0 \\
  --ema-decay 0.995 \\
  --ema-warmup \\
  --char-weights "NECROBINDER=25,FOOL=25,SILENT=15,REGENT=15,DEFECT=10,IRONCLAD=10" \\
  --workers-per-char-map "NECROBINDER=8,FOOL=8,SILENT=4,REGENT=4,DEFECT=3,IRONCLAD=3" \\
  --envs-per-worker 22 \\
  --stagger-sec 0.15 \\
  --teacher-split-tok 44 \\
  --rollout-char-group 3 \\
  --worker-precollate \\
  --milestone-rows 2000000 \\
  --milestone-eval \\
  --eval-n-seeds 200 \\
  --eval-seed-offset 200 \\
  --eval-envs-per-char 32 \\
  --max-rollbacks 3 \\
  --midpoint-gate-m 4.0 \\
  --mcnemar-alpha 0.05 \\
  --save-every-sec 540 \\
  --log-every 1 \\
  --bf16 \\
  --device cuda \\
  > "$OUT/train_stage_c_8m.log" 2>&1
RC_SC=$?
log_msg "Stage C trainer exited with rc=$RC_SC"

if [ "$RC_SC" -eq 43 ]; then
  log_msg "Stage C stopped cleanly at 4M midpoint gate (rc=43). Keeping G4 session alive."
  echo "STAGE_C_MIDPOINT_STOP" > "$OUT/phase1_done.flag"
  exit 0
fi
if [ "$RC_SC" -eq 44 ]; then
  log_msg "Stage C stopped cleanly after reaching max rollbacks (rc=44). Keeping G4 session alive."
  echo "STAGE_C_MAX_ROLLBACKS" > "$OUT/phase1_done.flag"
  exit 0
fi
if [ "$RC_SC" -ne 0 ]; then
  log_msg "Stage C FAILED rc=$RC_SC (keeping G4 session alive)."
  echo "STAGE_C_FAILED rc=$RC_SC" > "$OUT/phase1_failed.flag"
  exit "$RC_SC"
fi

log_msg "STAGE C ONLINE PPO 8M + MILESTONE PAIRED EVALS ALL DONE! (Keeping G4 session alive.)"
echo "STAGE_C_ALL_DONE" > "$OUT/phase1_done.flag"
"""
    launch_code = f"""
import os, subprocess
from pathlib import Path
sh = Path('{REMOTE_OUT}/run_stage_c_pipeline.sh')
sh.write_text({pipeline_sh!r}, encoding='utf-8')
os.chmod(sh, 0o755)
with open('{REMOTE_OUT}/pipeline_launcher.log', 'ab') as lf:
    p = subprocess.Popen(['bash', str(sh)], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
Path('{REMOTE_OUT}/pipeline.pid').write_text(str(p.pid), encoding='utf-8')
print('LAUNCHED_STAGE_C_PID:', p.pid)
"""
    r = exec_colab(sess, launch_code, timeout=60)
    log(f"Launch output: {r.stdout.strip()} {r.stderr.strip()}")
    if "LAUNCHED_STAGE_C_PID:" not in r.stdout:
        raise RuntimeError(f"Failed launching Stage C pipeline: {r.stdout} {r.stderr}")
    log("Stage C pipeline is RUNNING on G4!")


def main() -> int:
    ap = argparse.ArgumentParser(description="G4-only Stage C Online PPO Launcher (NEVER releases session)")
    ap.add_argument("--session", default="", help="Optional existing G4 session name to attach to")
    ap.add_argument(
        "--init-ckpt",
        default=str(BASE_LOCAL / "mopd_sh/g4_outputs/plan2_align/ckpts/spire_student_ema_6.0M_bf16.pt"),
        help="Local Stage B distilled student EMA checkpoint to upload",
    )
    ap.add_argument(
        "--remote-init-ckpt",
        default="",
        help="Optional already-on-G4 checkpoint path (skips uploading --init-ckpt)",
    )
    ap.add_argument(
        "--baseline-eval-json",
        default="",
        help="Optional local Stage B paired eval JSON on blind1000[200:400] for regression & 4M midpoint gates",
    )
    ap.add_argument("--remote-baseline-eval", default="", help="Optional already-on-G4 Stage B baseline eval JSON")
    ap.add_argument("--gpu-order", default="G4", help="Strictly G4 ONLY")
    ap.add_argument("--skip-smoke-check", action="store_true")
    args = ap.parse_args()

    gpu_order = tuple(g.strip().upper() for g in args.gpu_order.split(",") if g.strip())
    assert gpu_order == ("G4",), f"Stage C launch is locked strictly to ('G4',) ONLY; got {gpu_order}!"

    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    local_init: Path | None = None
    if args.remote_init_ckpt:
        remote_init = args.remote_init_ckpt
    else:
        local_init = Path(args.init_ckpt)
        assert local_init.is_file(), f"Missing --init-ckpt: {local_init}"
        remote_init = f"{REMOTE_OUT}/ckpts/{local_init.name}"

    local_base: Path | None = Path(args.baseline_eval_json) if args.baseline_eval_json else None
    if args.remote_baseline_eval:
        remote_base = args.remote_baseline_eval
    elif local_base is not None and local_base.is_file():
        remote_base = f"{REMOTE_OUT}/evals/stage_b_baseline.json"
    else:
        remote_base = ""

    subprocess.run(["bash", str(INFRA_G4 / "pack_g4_bundle.sh")], check=True)

    # NOTE: NEVER calls `colab stop` — session is NEVER released by this boot script!
    sess, start_cu, _usage = allocate_or_attach_g4(args.session)
    upload_and_verify(sess, local_init, remote_init, local_base)
    run_remote_setup(sess)
    probe_g4_hardware(sess)
    launch_stage_c_pipeline(
        sess,
        remote_init,
        remote_base,
        skip_smoke_check=bool(args.skip_smoke_check),
    )
    start_guard(sess, start_cu)
    log(f"STAGE_C_BOOT_AND_LAUNCH_SUCCESS! session={sess} (session will NOT be released; 1050 CU floor guard active)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
