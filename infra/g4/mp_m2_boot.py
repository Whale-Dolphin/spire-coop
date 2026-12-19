#!/usr/bin/env python3
"""M2 Multiplayer CTDE PPO Boot & Launch Script for Colab G4.

Hard safety & design guarantees:
  1. Attaches to an existing G4 session via `--session <name>` (hardware lock:
     `vram>=75GB, ram>=140GB, vcpu>=32`).
  2. NEVER starts any CU guard and NEVER checks any CU balance floor (guard runs externally).
  3. NEVER releases or stops the Colab session (zero `colab stop` calls anywhere).
  4. `WANDB_MODE=disabled` and `WANDB_DISABLED=true` everywhere.
  5. Redacts all proxy/auth tokens in every log & subprocess output.
  6. Idempotent remote launch:
     - Writes `run_mp_m2_pipeline.sh` as a separate idempotent step.
     - Checks BOTH `pipeline.pid` (`/proc/<pid>/cmdline`) AND live `/proc` scan for
       existing `run_mp_m2_pipeline.sh` / `train_mp_ppo.py` BEFORE spawning.
     - Acquires non-blocking `flock` on `$OUT/pipeline.flock` inside the pipeline script.
  7. Auto-resume: automatically passes `--resume-ckpt $OUT/ckpts/latest_resume_state.pt`
     when present.
  8. Automatic milestone paired gate evaluation (`eval_mp_m2_gate.py`) for every saved
     EMA milestone (`mp_ppo_student_ema_*.pt`), with pure file-sync back to Mac
     `mopd_sh/g4_outputs/mp_m2/` (zero CU polling).
  9. Offline `--dry-run` mode: generates and syntax-checks (`bash -n`) the remote pipeline
     script without touching Colab or network.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

COLAB = os.environ.get("COLAB_CLI") or shutil.which("colab") or "colab"
BASE_LOCAL = Path(os.environ.get("SPIRE_COOP_REPO", str(Path(__file__).resolve().parents[2])))
INFRA_G4 = Path(__file__).resolve().parent
MP_LOCAL = Path(__file__).resolve().parent
OUT_LOCAL = Path(os.environ.get("SPIRE_OUTPUT_DIR", str(BASE_LOCAL / "outputs"))) / "mp_m2"

PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)
REMOTE_BASE = os.environ.get("SPIRE_COOP_REMOTE_BASE", "/content/spire_coop")
REMOTE_OUT = f"{REMOTE_BASE}/outputs/mp_m2"
REMOTE_M1_CKPT_DIR = f"{REMOTE_BASE}/outputs/mp_m1/ckpts"
M2_TAR_LOCAL = Path("/tmp/mp_m2_g4_code.tar.gz")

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
    print(f"[mp-m2-boot {time.strftime('%H:%M:%S')}] {redact(msg)}", flush=True)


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


def attach_g4_session(explicit_session: str) -> str:
    """Attach strictly to an existing G4 session via `--session`.

    NEVER checks CU balance, NEVER allocates/stops sessions, NEVER spawns a CU guard.
    """
    sess = explicit_session.strip()
    if not sess:
        raise RuntimeError("Missing --session <name>: g4_mp_m2_boot.py requires attaching to an existing G4 session.")
    log(f"Attaching to existing G4 session: {sess}")
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    (OUT_LOCAL / "g4_session.txt").write_text(sess + "\n", encoding="utf-8")
    return sess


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
            f"import hashlib\nh=hashlib.sha256()\nwith open({remote_path!r},'rb') as f:\n"
            f"  for c in iter(lambda:f.read(1<<20),b''): h.update(c)\n"
            f"assert h.hexdigest()=={expected_sha!r}\nprint('VERIFIED_SHA=' + h.hexdigest()[:12])\n",
            timeout=120,
        )
        if chk.returncode != 0 or "VERIFIED_SHA=" not in chk.stdout:
            raise RuntimeError(f"SHA verify failed for {local_path.name}")
    else:
        n_chunks = (sz + chunk_bytes - 1) // chunk_bytes
        remote_part_dir = f"{REMOTE_BASE}/chunks/{local_path.stem}"
        exec_colab(sess, f"import os; os.makedirs({remote_part_dir!r}, exist_ok=True)", timeout=90)
        with tempfile.TemporaryDirectory(prefix="mpm2chunk_") as td:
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
    extra_uploads: list[tuple[Path, str]] | None = None,
) -> None:
    exec_colab(
        sess,
        f"import os\nfor d in ('{REMOTE_BASE}/chunks', '{REMOTE_OUT}/ckpts', '{REMOTE_OUT}/evals'): "
        f"os.makedirs(d, exist_ok=True)\nprint('DIRS_OK')\n",
        timeout=90,
    )

    # M2 CTDE PPO does NOT need SpireNet teacher checkpoints (uses frozen pi_0 from init_ckpt)
    uploads: list[tuple[Path, str]] = [
        (M2_TAR_LOCAL, f"{REMOTE_BASE}/{M2_TAR_LOCAL.name}"),
    ]
    if init_ckpt is not None:
        uploads.append((init_ckpt, remote_init_ckpt))
    if extra_uploads:
        seen_dsts = {dst for _, dst in uploads}
        for src_e, dst_e in extra_uploads:
            if dst_e not in seen_dsts:
                uploads.append((src_e, dst_e))
                seen_dsts.add(dst_e)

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
        f"import subprocess\nsubprocess.run(['tar', '-xzf', '{REMOTE_BASE}/{M2_TAR_LOCAL.name}', '-C', '{REMOTE_BASE}'], check=True)\nprint('EXTRACT_OK')\n",
        timeout=90,
    )
    if rext.returncode != 0 or "EXTRACT_OK" not in rext.stdout:
        raise RuntimeError(f"Extract failed: {rext.stdout} {rext.stderr}")
    log("Extracted M2 multiplayer bundle and verified init checkpoint.")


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
    (OUT_LOCAL / "setup_mp_m2.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    if "SETUP_RC: 0" not in r.stdout or "ALL CHECKS PASSED!" not in r.stdout:
        raise RuntimeError(f"setup_mp_g4_linux.sh failed! Check {OUT_LOCAL / 'setup_mp_m2.log'}")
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
    (OUT_LOCAL / "hardware_info.json").write_text(json.dumps(hw, indent=2) + "\n", encoding="utf-8")
    if not is_g4:
        raise RuntimeError(f"Refusing non-G4 hardware (G4-only lock; session NOT released): {hw}")
    log(f"Verified G4 hardware: {json.dumps(hw)}")
    return hw


def build_remote_pipeline_script(
    remote_init_ckpt: str,
    *,
    student_weights: str = "auto",
    # Pool & env mix
    workers: int = 32,
    envs_per_worker: int = 8,
    max_workers_per_batch: int = 0,
    stagger_sec: float = 0.15,
    worker_timeout_sec: float = 240.0,
    seat_choices: str = "1,2,3,4",
    seat_probs: str = "0.10,0.30,0.30,0.30",
    comm_on_prob: float = 0.75,
    ascension: int = 10,
    flags: int = 15131,
    max_host_steps: int = 8000,
    no_cycle_ban: bool = False,
    no_mask_dominated_potion_discard: bool = False,
    no_skip_forced: bool = False,
    # Reward & PBRS (ANALYSIS §4.2 defaults + SpireNet v2.0 shaping/fade)
    reward_mode: str = "dense_pbrs",
    pbrs_c_combat: float = 0.01,
    pbrs_hp_coef: float = 0.1,
    pbrs_elite_bonus: float = 0.02,
    pbrs_boss_bonus: float = 0.10,
    pbrs_team_hp_coef: float = 0.0,
    pbrs_enemy_hp_coef: float = 0.0,
    spirenet_floor_reward: float = 0.01,
    spirenet_elite_reward: float = 0.02,
    spirenet_boss_reward: float = 0.10,
    spirenet_hp_coef: float = 0.10,
    reward_gamma: float | None = None,
    shaping_fade_updates: int = 0,
    shaping_end_scale: float = 0.25,
    shaping_start_update: int = 0,
    win_reward: float = 1.0,
    loss_reward: float = -0.1,
    step_cap_as_loss: bool = False,
    # Phase M2-V0: Value warmup
    value_warmup_steps: int = 20,
    value_warmup_max_steps: int = 60,
    value_warmup_ev_threshold: float = 0.45,
    value_warmup_batch_steps: int = 8192,
    value_warmup_epochs: int = 2,
    value_warmup_lr: float = 3e-4,
    value_warmup_rollout_mode: str = "episode",
    value_norm_init_episodes: int = 64,
    # Phase M2-PPO (M2-20261209 defaults)
    target_urows: int = 8_000_000,
    milestone_urows: int = 2_000_000,
    rollout_steps: int = 32_768,
    rollout_mode: str = "segment",
    minibatch_size: int = 4096,
    micro_bs: int = 512,
    ppo_epochs: int = 2,
    actor_lr: float = 1e-5,
    actor_lr_mp: float | None = None,
    actor_lr_new: float = 0.0,
    freeze_actor_base: bool = False,
    actor_lr_min_ratio: float = 0.2,
    critic_lr: float = 1e-4,
    critic_lr_min_ratio: float = 0.2,
    warmup_frac: float = 0.05,
    lr_warmup_steps: int = -1,
    weight_decay: float = 0.0,
    ema_decay: float = 0.995,
    gamma: float = 0.9998,
    gae_gamma: float | None = None,
    gae_lam: float = 0.95,
    gae_lam_macro: float | None = None,
    gae_mode: str = "global_aec",
    use_seat_trace_decay: bool = True,
    clip_eps: float = 0.1,
    kl_init_beta: float = 0.15,
    kl_init_beta_end: float = 0.05,
    kl_mp_actions_beta: float = 0.0,
    kl_ramp_start_update: int = 0,
    kl_ramp_updates: int = 0,
    vf_coef: float = 0.5,
    win_bce_coef: float = 0.25,
    vf_loss_type: str = "smooth_l1",
    ent_coef: float = 0.002,
    ent_coef_vote: float = 0.04,
    ent_coef_seat_scaled: bool = False,
    kl_lr_target: float = 0.015,
    kl_early_stop: float = 0.025,
    max_grad_norm: float = 0.5,
    policy_temp: float = 0.85,
    vote_policy_temp: float = 1.5,
    # SpireNet v2.0 decision-kind exploration, confident subsampling, hard-case seed_replay, staleness
    combat_temperature: float | None = None,
    ooc_temperature: float | None = None,
    exploration_by_kind: str = "",
    mp_vote_explore_eps: float = 0.0,
    mp_wait_explore_eps: float = 0.0,
    confident_tau: float = 0.0,
    confident_keep: float = 1.0,
    confident_exempt_kinds: str = "1,5,6,7,8",
    confident_unbiased_mode: str = "ipw",
    hard_case_p: float = 0.0,
    hard_case_pool_size: int = 512,
    hard_case_max_replays: int = 3,
    hard_case_max_age_updates: int = 3000,
    max_staleness: int = -1,
    # Critic arch (reuse student backbone + ValueNorm OR HL-Gauss 51 bins)
    critic_init_from_student: bool = True,
    critic_freeze_backbone: bool = True,
    critic_unfreeze_top_k: int = 0,
    critic_backbone_lr_scale: float = 0.1,
    no_value_norm: bool = False,
    critic_value_bins: int = 0,
    critic_value_vmin: float = -0.5,
    critic_value_vmax: float = 2.5,
    critic_value_sigma: float = 0.05,
    critic_dim: int = 256,
    critic_layers: int = 2,
    critic_heads: int = 4,
    critic_ffn: int = 768,
    # WAIT & auto-calibration
    enable_wait: bool = False,
    wait_logit_bias: float | None = None,
    wait_target_prob: float = 0.025,
    wait_fallback_bias: float = -4.0,
    wait_calib_samples: int = 64,
    wait_calib_max_rounds: int = 80,
    # FCP Stratified Pool + Biased / Impatient Teammates + NAHT
    aux_eps_prob: float = 0.0,
    aux_subopt_prob: float = 0.0,
    aux_old_ckpt_prob: float = 0.0,
    aux_biased_prob: float = 0.0,
    aux_impatient_prob: float = 0.0,
    aux_biased_delta: float = 1.5,
    naht_random_k: bool = False,
    aux_eps_choices: str = "0.05,0.10,0.20",
    aux_subopt_temp: float = 2.0,
    old_ckpt_pool_size: int = 4,
    old_ckpt_snapshot_interval: int = 10,
    no_fcp_pool: bool = False,
    remote_fcp_b2_ckpt: str = "",
    remote_fcp_m1_ckpt: str = "",
    fcp_m2_milestones_urows: str = "1000000,3500000,6500000",
    # System
    save_every_sec: float = 540.0,
    log_every: int = 1,
    seed: int = 20261209,
    packed: bool = True,
    use_compile: bool = False,
    # Automatic milestone paired gate eval
    enable_milestone_eval: bool = True,
    eval_seats: tuple[int, ...] = (1, 2, 3, 4),
    eval_comm_modes: tuple[str, ...] = ("on", "off"),
    eval_workers: int = 4,
    eval_device: str = "cuda",
    eval_limit: int | None = None,
    eval_poll_sec: int = 60,
    eval_max_error_rate: float = 0.02,
    eval_zsc_b2_ckpt: str = "",
    eval_run_impatient: bool = False,
) -> str:
    """Build self-contained remote bash pipeline script for G4 M2 CTDE PPO + milestone gate eval."""
    extra_train_flags: list[str] = []
    if no_cycle_ban:
        extra_train_flags.append("--no-cycle-ban")
    if no_mask_dominated_potion_discard:
        extra_train_flags.append("--no-mask-dominated-potion-discard")
    if no_skip_forced:
        extra_train_flags.append("--no-skip-forced")
    if step_cap_as_loss:
        extra_train_flags.append("--step-cap-as-loss")
    if actor_lr_mp is not None:
        extra_train_flags.append(f"--actor-lr-mp {float(actor_lr_mp)}")
    if freeze_actor_base:
        extra_train_flags.append("--freeze-actor-base")
    if critic_init_from_student:
        extra_train_flags.append("--critic-init-from-student")
    else:
        extra_train_flags.append("--no-critic-init-from-student")
    if critic_freeze_backbone:
        extra_train_flags.append("--critic-freeze-backbone")
    else:
        extra_train_flags.append("--no-critic-freeze-backbone")
    if int(critic_unfreeze_top_k) > 0:
        extra_train_flags.append(f"--critic-unfreeze-top-k {int(critic_unfreeze_top_k)}")
    extra_train_flags.append(f"--critic-backbone-lr-scale {float(critic_backbone_lr_scale)}")
    if no_value_norm:
        extra_train_flags.append("--no-value-norm")
    if int(critic_value_bins) > 0:
        extra_train_flags.append(f"--critic-value-bins {int(critic_value_bins)}")
        extra_train_flags.append(f"--critic-value-vmin {float(critic_value_vmin)}")
        extra_train_flags.append(f"--critic-value-vmax {float(critic_value_vmax)}")
        extra_train_flags.append(f"--critic-value-sigma {float(critic_value_sigma)}")
    if reward_mode == "spirenet" or int(shaping_fade_updates) > 0:
        extra_train_flags.append(f"--spirenet-floor-reward {float(spirenet_floor_reward)}")
        extra_train_flags.append(f"--spirenet-elite-reward {float(spirenet_elite_reward)}")
        extra_train_flags.append(f"--spirenet-boss-reward {float(spirenet_boss_reward)}")
        extra_train_flags.append(f"--spirenet-hp-coef {float(spirenet_hp_coef)}")
    if reward_gamma is not None:
        extra_train_flags.append(f"--reward-gamma {float(reward_gamma)}")
    if int(shaping_fade_updates) > 0:
        extra_train_flags.append(f"--shaping-fade-updates {int(shaping_fade_updates)}")
        extra_train_flags.append(f"--shaping-end-scale {float(shaping_end_scale)}")
        if int(shaping_start_update) > 0:
            extra_train_flags.append(f"--shaping-start-update {int(shaping_start_update)}")
    if gae_gamma is not None:
        extra_train_flags.append(f"--gae-gamma {float(gae_gamma)}")
    if gae_lam_macro is not None:
        extra_train_flags.append(f"--gae-lam-macro {float(gae_lam_macro)}")
    if not use_seat_trace_decay:
        extra_train_flags.append("--no-seat-trace-decay")
    if float(kl_mp_actions_beta) > 0.0:
        extra_train_flags.append(f"--kl-mp-actions-beta {float(kl_mp_actions_beta)}")
    if int(kl_ramp_start_update) > 0:
        extra_train_flags.append(f"--kl-ramp-start-update {int(kl_ramp_start_update)}")
    if int(kl_ramp_updates) > 0:
        extra_train_flags.append(f"--kl-ramp-updates {int(kl_ramp_updates)}")
    if ent_coef_seat_scaled:
        extra_train_flags.append("--ent-coef-seat-scaled")
    if combat_temperature is not None:
        extra_train_flags.append(f"--combat-temperature {float(combat_temperature)}")
    if ooc_temperature is not None:
        extra_train_flags.append(f"--ooc-temperature {float(ooc_temperature)}")
    if exploration_by_kind:
        extra_train_flags.append(f"--exploration-by-kind {shlex.quote(exploration_by_kind)}")
    if float(mp_vote_explore_eps) > 0.0:
        extra_train_flags.append(f"--mp-vote-explore-eps {float(mp_vote_explore_eps)}")
    if float(mp_wait_explore_eps) > 0.0:
        extra_train_flags.append(f"--mp-wait-explore-eps {float(mp_wait_explore_eps)}")
    if float(confident_tau) > 0.0:
        extra_train_flags.append(f"--confident-tau {float(confident_tau)}")
        extra_train_flags.append(f"--confident-keep {float(confident_keep)}")
        extra_train_flags.append(f"--confident-exempt-kinds {shlex.quote(confident_exempt_kinds)}")
        extra_train_flags.append(f"--confident-unbiased-mode {shlex.quote(confident_unbiased_mode)}")
    if float(hard_case_p) > 0.0:
        extra_train_flags.append(f"--hard-case-p {float(hard_case_p)}")
        extra_train_flags.append(f"--hard-case-pool-size {int(hard_case_pool_size)}")
        extra_train_flags.append(f"--hard-case-max-replays {int(hard_case_max_replays)}")
        extra_train_flags.append(f"--hard-case-max-age-updates {int(hard_case_max_age_updates)}")
    if int(max_staleness) >= 0:
        extra_train_flags.append(f"--max-staleness {int(max_staleness)}")
    if use_compile:
        extra_train_flags.append("--compile")
    if enable_wait:
        extra_train_flags.append("--enable-wait")
        if wait_logit_bias is not None:
            extra_train_flags.append(f"--wait-logit-bias {float(wait_logit_bias)}")
        extra_train_flags.append(f"--wait-target-prob {float(wait_target_prob)}")
        extra_train_flags.append(f"--wait-fallback-bias {float(wait_fallback_bias)}")
        extra_train_flags.append(f"--wait-calib-samples {int(wait_calib_samples)}")
        extra_train_flags.append(f"--wait-calib-max-rounds {int(wait_calib_max_rounds)}")
    if aux_eps_prob > 0.0:
        extra_train_flags.append(f"--aux-eps-prob {float(aux_eps_prob)}")
        extra_train_flags.append(f"--aux-eps-choices {shlex.quote(aux_eps_choices)}")
    if aux_subopt_prob > 0.0:
        extra_train_flags.append(f"--aux-subopt-prob {float(aux_subopt_prob)}")
        extra_train_flags.append(f"--aux-subopt-temp {float(aux_subopt_temp)}")
    if aux_biased_prob > 0.0:
        extra_train_flags.append(f"--aux-biased-prob {float(aux_biased_prob)}")
        extra_train_flags.append(f"--aux-biased-delta {float(aux_biased_delta)}")
    if aux_impatient_prob > 0.0:
        extra_train_flags.append(f"--aux-impatient-prob {float(aux_impatient_prob)}")
    if naht_random_k:
        extra_train_flags.append("--naht-random-k")
    if aux_old_ckpt_prob > 0.0:
        extra_train_flags.append(f"--aux-old-ckpt-prob {float(aux_old_ckpt_prob)}")
        extra_train_flags.append(f"--old-ckpt-pool-size {int(old_ckpt_pool_size)}")
        extra_train_flags.append(f"--old-ckpt-snapshot-interval {int(old_ckpt_snapshot_interval)}")
        if no_fcp_pool:
            extra_train_flags.append("--no-fcp-pool")
        else:
            if remote_fcp_b2_ckpt:
                extra_train_flags.append(f"--fcp-b2-ckpt {shlex.quote(remote_fcp_b2_ckpt)}")
            if remote_fcp_m1_ckpt:
                extra_train_flags.append(f"--fcp-m1-ckpt {shlex.quote(remote_fcp_m1_ckpt)}")
            if fcp_m2_milestones_urows:
                extra_train_flags.append(f"--fcp-m2-milestones-urows {shlex.quote(fcp_m2_milestones_urows)}")
    extra_train_flags.append("--packed" if packed else "--no-packed")

    extra_flags_block = ""
    if extra_train_flags:
        extra_flags_block = "\n".join(f"  {fl} \\" for fl in extra_train_flags) + "\n"

    eval_seats_str = " ".join(str(int(s)) for s in eval_seats)
    eval_comm_str = " ".join(str(c) for c in eval_comm_modes)
    eval_wait_flag = "--enable-wait" if enable_wait else ""
    eval_limit_flag = f"--limit {int(eval_limit)}" if eval_limit is not None else ""
    eval_zsc_flags = ""
    if eval_zsc_b2_ckpt:
        eval_zsc_flags += f" --zsc-b2-ckpt {shlex.quote(eval_zsc_b2_ckpt)}"
    if eval_run_impatient:
        eval_zsc_flags += " --run-impatient-partner"
    do_eval = "1" if enable_milestone_eval else "0"

    return f"""#!/usr/bin/env bash
set -uo pipefail
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DOTNET_ROOT="$HOME/.dotnet"
export PATH="$DOTNET_ROOT:$HOME/.local/bin:$PATH"

BASE="{REMOTE_BASE}"
OUT="{REMOTE_OUT}"
INIT_CKPT="{remote_init_ckpt}"
export PYTHONPATH="$BASE/mopd_sh/multiplayer/train:$BASE/mopd_sh/multiplayer:$BASE/mopd_sh/rl_finetune:$BASE/mopd_sh/feature_redesign:$BASE/mopd_sh/g4_opt:$BASE/mopd_sh:$BASE/spirenet/py:$BASE/ppo_py"
mkdir -p "$OUT/ckpts" "$OUT/evals"

# Double-idempotency guard: non-blocking flock ensures only ONE M2 pipeline instance can run
exec 9>"$OUT/pipeline.flock"
if ! flock -n 9; then
  echo "[mp-m2-pipeline $(date '+%F %T')] ALREADY_RUNNING (flock held); exiting cleanly without duplicating." | tee -a "$OUT/pipeline.log"
  exit 0
fi
echo "$$" > "$OUT/pipeline.pid"

rm -f "$OUT/mp_m2_done.flag" "$OUT/mp_m2_failed.flag"

log_msg() {{
  echo "[mp-m2-pipeline $(date '+%F %T')] $1" | tee -a "$OUT/pipeline.log" "$OUT/train_mp_m2.log"
}}

# ---------------- Milestone Paired Gate Evaluation Helper ----------------
DO_MILESTONE_EVAL="{do_eval}"
EVAL_SEATS=({eval_seats_str})
EVAL_COMM_MODES=({eval_comm_str})
EVAL_WORKERS="{int(eval_workers)}"
EVAL_DEVICE="{eval_device}"
EVAL_POLL_SEC="{int(eval_poll_sec)}"
EVAL_MAX_ERR="{float(eval_max_error_rate)}"

ensure_baseline_eval() {{
  local base_dir="$OUT/evals/baseline"
  local done_flag="$base_dir/.baseline_complete"
  if [ -f "$done_flag" ]; then
    return 0
  fi
  mkdir -p "$base_dir"
  log_msg "Running resumable baseline eval for INIT_CKPT=$INIT_CKPT (seats=${{EVAL_SEATS[*]}} comm=${{EVAL_COMM_MODES[*]}})..."
  for ns in "${{EVAL_SEATS[@]}}"; do
    local modes=("${{EVAL_COMM_MODES[@]}}")
    if [ "$ns" -eq 1 ]; then
      modes=("off")
    fi
    for cm in "${{modes[@]}}"; do
      python3 -u "$BASE/mopd_sh/multiplayer/eval_mp_zeroshot.py" run \\
        --seats "$ns" \\
        --policy mp_student \\
        --student-ckpt "$INIT_CKPT" \\
        --comm "$cm" \\
        --wait off \\
        --workers "$EVAL_WORKERS" \\
        --device "$EVAL_DEVICE" \\
        --panel "$BASE/mopd_sh/multiplayer/panels/mp_zeroshot_s${{ns}}_n200.json" \\
        --out "$base_dir/baseline_s${{ns}}_comm_${{cm}}.jsonl" \\
        --summary-out "$base_dir/baseline_s${{ns}}_comm_${{cm}}.summary.json" \\
        --host-cmd "$BASE/mopd_sh/run_spirehost_linux.sh" \\
        --vocab-dir "$BASE/spirenet/host/vocab" \\
        {eval_limit_flag} \\
        >> "$OUT/evals/baseline_eval.log" 2>&1 || return 1
    done
  done
  date '+%F %T' > "$done_flag"
  log_msg "Baseline eval complete -> $base_dir"
}}

run_milestone_gate_sweep() {{
  (
    exec 8>"$OUT/eval_watcher.flock"
    if ! flock -n 8; then
      exit 0
    fi
    if ! ensure_baseline_eval; then
      log_msg "WARN: baseline eval failed; skipping milestone gate sweep for now."
      exit 0
    fi
    shopt -s nullglob
    for ck in "$OUT"/ckpts/mp_ppo_student_ema_*.pt; do
      local bn
      bn="$(basename "$ck" .pt)"
      local tag="${{bn#mp_ppo_student_ema_}}"
      tag="${{tag%_bf16}}"
      local gate_json="$OUT/evals/gate_${{tag}}.json"
      if [ -f "$gate_json" ]; then
        continue
      fi
      log_msg "Evaluating milestone gate tag=$tag ckpt=$ck ..."
      python3 -u "$BASE/mopd_sh/multiplayer/eval_mp_m2_gate.py" run \\
        --cand-ckpt "$ck" \\
        --base-dir "$OUT/evals/baseline" \\
        --eval-dir "$OUT/evals" \\
        --tag "$tag" \\
        --label-cand "M2_${{tag}}" \\
        --label-base "init_baseline" \\
        --seats "${{EVAL_SEATS[@]}}" \\
        --comm-modes "${{EVAL_COMM_MODES[@]}}" \\
        --workers "$EVAL_WORKERS" \\
        --device "$EVAL_DEVICE" \\
        --max-error-rate "$EVAL_MAX_ERR" \\
        --host-cmd "$BASE/mopd_sh/run_spirehost_linux.sh" \\
        --vocab-dir "$BASE/spirenet/host/vocab" \\
        --panel-dir "$BASE/mopd_sh/multiplayer/panels" \\
        {eval_wait_flag} {eval_limit_flag}{eval_zsc_flags} \\
        >> "$OUT/evals/gate_${{tag}}.log" 2>&1
      local rc_g=$?
      log_msg "Milestone gate tag=$tag finished rc=$rc_g (report=$gate_json)"
    done
  )
}}

EVAL_WATCH_PID=""
if [ "$DO_MILESTONE_EVAL" -eq 1 ]; then
  (
    while [ ! -f "$OUT/.train_exited" ]; do
      run_milestone_gate_sweep
      sleep "$EVAL_POLL_SEC"
    done
  ) &
  EVAL_WATCH_PID=$!
  echo "$EVAL_WATCH_PID" > "$OUT/eval_watcher.pid"
  log_msg "Started background milestone gate watcher PID=$EVAL_WATCH_PID (poll=${{EVAL_POLL_SEC}}s)"
fi

cleanup_watcher() {{
  touch "$OUT/.train_exited"
  if [ -n "$EVAL_WATCH_PID" ] && kill -0 "$EVAL_WATCH_PID" 2>/dev/null; then
    wait "$EVAL_WATCH_PID" 2>/dev/null || true
  fi
}}
trap cleanup_watcher EXIT
rm -f "$OUT/.train_exited"

log_msg "START M2 Multiplayer CTDE PPO (pid=$$ init=$INIT_CKPT target_urows={int(target_urows)})"

# ---------------- Auto-Resume Detection ----------------
RESUME_ARG=""
if [ -f "$OUT/ckpts/latest_resume_state.pt" ]; then
  RESUME_ARG="--resume-ckpt $OUT/ckpts/latest_resume_state.pt"
  log_msg "Auto-resuming from $OUT/ckpts/latest_resume_state.pt"
fi

# ---------------- Launch M2 CTDE PPO Trainer ----------------
log_msg "Starting M2 trainer: {int(workers)}w x {int(envs_per_worker)}e, seats={seat_choices}@{seat_probs}, comm={comm_on_prob}, reward={reward_mode}({win_reward}/{loss_reward}), gae={gae_mode}, lr={actor_lr}/{critic_lr}, clip={clip_eps}, kl_beta={kl_init_beta}->{kl_init_beta_end}, temp={policy_temp}/{vote_policy_temp}, wait={enable_wait}..."
python3 -u "$BASE/mopd_sh/multiplayer/train/train_mp_ppo.py" \\
  $RESUME_ARG \\
  --student-ckpt "$INIT_CKPT" \\
  --student-weights "{student_weights}" \\
  --vocab-dir "$BASE/spirenet/host/vocab" \\
  --panel-dir "$BASE/spirenet/eval/panels" \\
  --host-cmd "$BASE/mopd_sh/run_spirehost_linux.sh" \\
  --out-dir "$OUT" \\
  --pid-file "$OUT/train.pid" \\
  --workers {int(workers)} \\
  --envs-per-worker {int(envs_per_worker)} \\
  --max-workers-per-batch {int(max_workers_per_batch)} \\
  --stagger-sec {float(stagger_sec)} \\
  --worker-timeout-sec {float(worker_timeout_sec)} \\
  --seat-choices "{seat_choices}" \\
  --seat-probs "{seat_probs}" \\
  --comm-on-prob {float(comm_on_prob)} \\
  --ascension {int(ascension)} \\
  --flags {int(flags)} \\
  --max-host-steps {int(max_host_steps)} \\
  --reward-mode "{reward_mode}" \\
  --pbrs-c-combat {float(pbrs_c_combat)} \\
  --pbrs-hp-coef {float(pbrs_hp_coef)} \\
  --pbrs-elite-bonus {float(pbrs_elite_bonus)} \\
  --pbrs-boss-bonus {float(pbrs_boss_bonus)} \\
  --pbrs-team-hp-coef {float(pbrs_team_hp_coef)} \\
  --pbrs-enemy-hp-coef {float(pbrs_enemy_hp_coef)} \\
  --win-reward {float(win_reward)} \\
  --loss-reward {float(loss_reward)} \\
  --value-warmup-steps {int(value_warmup_steps)} \\
  --value-warmup-max-steps {int(value_warmup_max_steps)} \\
  --value-warmup-ev-threshold {float(value_warmup_ev_threshold)} \\
  --value-warmup-batch-steps {int(value_warmup_batch_steps)} \\
  --value-warmup-epochs {int(value_warmup_epochs)} \\
  --value-warmup-lr {float(value_warmup_lr)} \\
  --value-warmup-rollout-mode "{value_warmup_rollout_mode}" \\
  --value-norm-init-episodes {int(value_norm_init_episodes)} \\
  --target-urows {int(target_urows)} \\
  --milestone-urows {int(milestone_urows)} \\
  --rollout-steps {int(rollout_steps)} \\
  --rollout-mode "{rollout_mode}" \\
  --minibatch-size {int(minibatch_size)} \\
  --micro-bs {int(micro_bs)} \\
  --ppo-epochs {int(ppo_epochs)} \\
  --actor-lr {float(actor_lr)} \\
  --actor-lr-new {float(actor_lr_new)} \\
  --actor-lr-min-ratio {float(actor_lr_min_ratio)} \\
  --critic-lr {float(critic_lr)} \\
  --critic-lr-min-ratio {float(critic_lr_min_ratio)} \\
  --warmup-frac {float(warmup_frac)} \\
  --lr-warmup-steps {int(lr_warmup_steps)} \\
  --weight-decay {float(weight_decay)} \\
  --ema-decay {float(ema_decay)} \\
  --gamma {float(gamma)} \\
  --gae-lam {float(gae_lam)} \\
  --gae-mode "{gae_mode}" \\
  --clip-eps {float(clip_eps)} \\
  --kl-init-beta {float(kl_init_beta)} \\
  --kl-init-beta-end {float(kl_init_beta_end)} \\
  --vf-coef {float(vf_coef)} \\
  --win-bce-coef {float(win_bce_coef)} \\
  --vf-loss-type "{vf_loss_type}" \\
  --ent-coef {float(ent_coef)} \\
  --ent-coef-vote {float(ent_coef_vote)} \\
  --kl-lr-target {float(kl_lr_target)} \\
  --kl-early-stop {float(kl_early_stop)} \\
  --max-grad-norm {float(max_grad_norm)} \\
  --policy-temp {float(policy_temp)} \\
  --vote-policy-temp {float(vote_policy_temp)} \\
  --critic-dim {int(critic_dim)} \\
  --critic-layers {int(critic_layers)} \\
  --critic-heads {int(critic_heads)} \\
  --critic-ffn {int(critic_ffn)} \\
{extra_flags_block}  --save-every-sec {float(save_every_sec)} \\
  --log-every {int(log_every)} \\
  --seed {int(seed)} \\
  --bf16 \\
  --device cuda \\
  2>&1 | tee -a "$OUT/train_mp_m2.log"
RC_TR=${{PIPESTATUS[0]}}
log_msg "M2 trainer exited with rc=$RC_TR"

touch "$OUT/.train_exited"
if [ -n "$EVAL_WATCH_PID" ] && kill -0 "$EVAL_WATCH_PID" 2>/dev/null; then
  wait "$EVAL_WATCH_PID" 2>/dev/null || true
fi

# Final synchronous milestone gate sweep (ensures final EMA checkpoint is always gated)
if [ "$DO_MILESTONE_EVAL" -eq 1 ]; then
  log_msg "Running final synchronous milestone gate sweep..."
  run_milestone_gate_sweep
fi

if [ "$RC_TR" -ne 0 ]; then
  log_msg "M2 FAILED rc=$RC_TR (keeping G4 session alive)."
  echo "MP_M2_FAILED rc=$RC_TR" > "$OUT/mp_m2_failed.flag"
  exit "$RC_TR"
fi

log_msg "M2 MULTIPLAYER CTDE PPO {int(target_urows)} UROWS ALL DONE! (Keeping G4 session alive.)"
echo "MP_M2_ALL_DONE" > "$OUT/mp_m2_done.flag"
"""


def build_idempotent_launch_python(remote_out: str, pipeline_sh_path: str) -> str:
    """Build remote Python snippet that checks live pipeline PID BEFORE spawning.

    Guaranteed idempotent across `colab exec` timeouts and retries:
      1. Reads `{remote_out}/pipeline.pid` and verifies `/proc/<pid>/cmdline` matches.
      2. Scans `/proc/*/cmdline` for any live `run_mp_m2_pipeline.sh` or `train_mp_ppo.py`.
      3. Only spawns if NO existing M2 pipeline is alive; otherwise prints
         `ALREADY_RUNNING_MP_M2_PID:<pid>`.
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
                if 'run_mp_m2_pipeline.sh' in cmd or 'train_mp_ppo.py' in cmd:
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
        if 'run_mp_m2_pipeline.sh' in cmd or 'train_mp_ppo.py' in cmd:
            return pid
    return None

live_pid = _find_live_pipeline_pid()
if live_pid is not None:
    print('ALREADY_RUNNING_MP_M2_PID:', live_pid)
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
    print('LAUNCHED_MP_M2_PID:', p.pid)
"""


def launch_mp_m2_pipeline(sess: str, pipeline_sh: str) -> None:
    sh_path = f"{REMOTE_OUT}/run_mp_m2_pipeline.sh"

    # Step A: Idempotently write remote pipeline script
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
        raise RuntimeError(f"Failed writing remote M2 pipeline script: {rw.stdout} {rw.stderr}")

    # Step B: Idempotent launch (safe to retry after timeout — checks live PID first!)
    launch_code = build_idempotent_launch_python(REMOTE_OUT, sh_path)
    r = exec_colab(sess, launch_code, timeout=60, retries=3)
    log(f"Launch output: {r.stdout.strip()} {r.stderr.strip()}")
    if "LAUNCHED_MP_M2_PID:" in r.stdout:
        log("M2 multiplayer pipeline LAUNCHED on G4!")
    elif "ALREADY_RUNNING_MP_M2_PID:" in r.stdout:
        log("M2 multiplayer pipeline ALREADY RUNNING on G4 (idempotent skip; zero duplicates spawned)!")
    else:
        raise RuntimeError(f"Failed launching M2 pipeline: {r.stdout} {r.stderr}")


def sync_remote_outputs(
    sess: str,
    local_out: Path = OUT_LOCAL,
    *,
    include_ckpts: bool = False,
) -> dict[str, int]:
    """Pure artifact/eval sync from G4 `$REMOTE_OUT` -> Mac `g4_outputs/mp_m2/`.

    NEVER polls CU, NEVER checks any balance floor, NEVER stops any Colab session.
    """
    local_out.mkdir(parents=True, exist_ok=True)
    list_code = f"""
import json, os
from pathlib import Path

root = Path({REMOTE_OUT!r})
files = []
if root.is_dir():
    for p in sorted(root.rglob('*')):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if rel.endswith('.tmp') or rel.endswith('.flock') or rel.endswith('.pid'):
            continue
        if rel.startswith('ckpts/'):
            if {bool(include_ckpts)!r} and rel.endswith('.pt') and 'latest_resume_state' not in rel:
                files.append((rel, p.stat().st_size, int(p.stat().st_mtime)))
            continue
        if rel.startswith('evals/') or p.name in (
            'train_mp_m2.jsonl',
            'wait_calibration.json',
            'v0_warmup_summary.json',
            'throughput_check.json',
            'train_mp_m2_summary.json',
            'crash.json',
            'pipeline.log',
            'train_mp_m2.log',
            'mp_m2_done.flag',
            'mp_m2_failed.flag',
        ):
            files.append((rel, p.stat().st_size, int(p.stat().st_mtime)))
print('SYNC_FILES:' + json.dumps(files))
"""
    r = exec_colab(sess, list_code, timeout=60, retries=2)
    m = re.search(r"SYNC_FILES:(\[.*\])", r.stdout or "")
    if not m:
        log(f"Sync listing returned no files (rc={r.returncode})")
        return {"downloaded": 0, "skipped": 0, "errors": 0}

    entries = json.loads(m.group(1))
    downloaded = 0
    skipped = 0
    errors = 0
    for rel, sz, _mtime in entries:
        dst = local_out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Re-download growing logs/jsonl/curves; skip immutable files with matching size
        always_refresh = rel.endswith((".log", ".jsonl", ".flag", "mp_m2_curve.json", "mp_m2_curve.md", "latest_gate.json"))
        if (not always_refresh) and dst.is_file() and dst.stat().st_size == int(sz):
            skipped += 1
            continue
        tmp = dst.with_suffix(dst.suffix + ".sync_tmp")
        dl = run_colab(["download", "-s", sess, f"{REMOTE_OUT}/{rel}", str(tmp)], timeout=180)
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


def run_sync_loop(sess: str, local_out: Path = OUT_LOCAL, *, interval_sec: int = 180, include_ckpts: bool = False) -> int:
    """Idempotent local file-sync loop (NO CU guard, NO balance floor, NO session stop)."""
    local_out.mkdir(parents=True, exist_ok=True)
    pid_file = local_out / "sync_results.pid"
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    log(f"Started pure result-sync loop PID={os.getpid()} -> {local_out} (interval={interval_sec}s; NO CU guard)")
    while True:
        try:
            sync_remote_outputs(sess, local_out, include_ckpts=include_ckpts)
        except Exception as exc:
            log(f"Sync iteration error (continuing): {redact(str(exc))}")
        if (local_out / "mp_m2_done.flag").is_file() or (local_out / "mp_m2_failed.flag").is_file():
            log("Detected remote completion/failure flag; running one final sync and exiting sync loop.")
            try:
                sync_remote_outputs(sess, local_out, include_ckpts=include_ckpts)
            except Exception:
                pass
            return 0
        time.sleep(max(30, int(interval_sec)))


def _start_local_sync_daemon(sess: str, *, interval_sec: int = 180, include_ckpts: bool = False) -> int:
    """Spawn at most one idempotent local file-sync process (pure artifact sync, zero CU logic)."""
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    pid_file = OUT_LOCAL / "sync_results.pid"
    if pid_file.is_file():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
            if old_pid > 1:
                os.kill(old_pid, 0)
                log(f"Local result-sync loop already running PID={old_pid} (idempotent skip)")
                return old_pid
        except Exception:
            pass

    sync_log = OUT_LOCAL / "sync_results.log"
    cmd = [
        PYTHON_BIN if Path(PYTHON_BIN).is_file() else sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--session", sess,
        "--sync-loop",
        "--sync-interval-sec", str(int(interval_sec)),
    ]
    if include_ckpts:
        cmd.append("--sync-ckpts")
    with open(sync_log, "ab", buffering=0) as lf:
        p = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=ENV,
        )
    pid_file.write_text(f"{p.pid}\n", encoding="utf-8")
    log(f"Started local result-sync process PID={p.pid} (log={sync_log}; pure eval/log sync, NO CU guard)")
    return p.pid


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="G4 M2 Multiplayer CTDE PPO Launcher (attaches via --session; NO CU guard; NEVER releases session)"
    )
    ap.add_argument("--session", default="", help="Existing G4 session name to attach to (required unless --dry-run)")
    ap.add_argument(
        "--init-ckpt",
        default=str(BASE_LOCAL / "mopd_sh/g4_outputs/plan2_b2f40/ckpts/spire_student_ema_12.3M_bf16.pt"),
        help="Local solo or M1 MultiSeatSpireStudent EMA checkpoint to upload (ignored if --remote-init-ckpt or --m1-ckpt-name is set)",
    )
    ap.add_argument(
        "--remote-init-ckpt",
        default="",
        help="Already-on-G4 init checkpoint path (e.g. /content/spirenet_mopd/outputs/mp_m1/ckpts/<file>.pt)",
    )
    ap.add_argument(
        "--m1-ckpt-name",
        default="",
        help=f"Convenience filename under {REMOTE_M1_CKPT_DIR}/ for already-on-G4 M1 init ckpt (sets --remote-init-ckpt)",
    )
    ap.add_argument("--student-weights", choices=("auto", "state_dict", "ema", "model"), default="auto")
    ap.add_argument("--dry-run", action="store_true", help="Generate & bash-n validate pipeline script locally without touching G4")
    ap.add_argument("--dry-run-out", default="", help="Optional path to write dry-run pipeline script")
    ap.add_argument("--print-script", action="store_true", help="Print generated pipeline script in --dry-run mode")
    ap.add_argument("--sync-once", action="store_true", help="Sync M2 outputs/evals from --session to Mac once and exit")
    ap.add_argument("--sync-loop", action="store_true", help="Run pure result-sync loop from --session to Mac (NO CU guard)")
    ap.add_argument("--no-sync-daemon", action="store_true", help="Do not spawn background local result-sync process after launch")
    ap.add_argument("--sync-interval-sec", type=int, default=180)
    ap.add_argument("--sync-ckpts", action="store_true", help="Also sync milestone .pt checkpoints back to Mac")

    # Pool & environment mix
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--envs-per-worker", type=int, default=8)
    ap.add_argument("--max-workers-per-batch", type=int, default=0)
    ap.add_argument("--stagger-sec", type=float, default=0.15)
    ap.add_argument("--worker-timeout-sec", type=float, default=240.0)
    ap.add_argument("--seat-choices", default="1,2,3,4")
    ap.add_argument("--seat-probs", default="0.10,0.30,0.30,0.30")
    ap.add_argument("--comm-on-prob", type=float, default=0.75)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--flags", type=int, default=15131)
    ap.add_argument("--max-host-steps", type=int, default=8000)
    ap.add_argument("--no-cycle-ban", action="store_true")
    ap.add_argument("--no-mask-dominated-potion-discard", action="store_true")
    ap.add_argument("--no-skip-forced", action="store_true")

    # Reward & PBRS (ANALYSIS §4.2 defaults + SpireNet v2.0 shaping/fade)
    ap.add_argument("--reward-mode", choices=("dense_pbrs", "spirenet", "terminal", "dense", "terminal_pbrs_hp"), default="dense_pbrs")
    ap.add_argument("--pbrs-c-combat", type=float, default=0.01)
    ap.add_argument("--pbrs-hp-coef", type=float, default=0.1)
    ap.add_argument("--pbrs-elite-bonus", type=float, default=0.02)
    ap.add_argument("--pbrs-boss-bonus", type=float, default=0.10)
    ap.add_argument("--pbrs-team-hp-coef", type=float, default=0.0)
    ap.add_argument("--pbrs-enemy-hp-coef", type=float, default=0.0)
    ap.add_argument("--spirenet-floor-reward", type=float, default=0.01)
    ap.add_argument("--spirenet-elite-reward", type=float, default=0.02)
    ap.add_argument("--spirenet-boss-reward", type=float, default=0.10)
    ap.add_argument("--spirenet-hp-coef", type=float, default=0.10)
    ap.add_argument("--reward-gamma", type=float, default=None)
    ap.add_argument("--shaping-fade-updates", type=int, default=0)
    ap.add_argument("--shaping-end-scale", type=float, default=0.25)
    ap.add_argument("--shaping-start-update", type=int, default=0)
    ap.add_argument("--win-reward", type=float, default=1.0)
    ap.add_argument("--loss-reward", type=float, default=-0.1)
    ap.add_argument("--step-cap-as-loss", action="store_true")

    # Value warmup (Phase M2-V0)
    ap.add_argument("--value-warmup-steps", type=int, default=20)
    ap.add_argument("--value-warmup-max-steps", type=int, default=60)
    ap.add_argument("--value-warmup-ev-threshold", type=float, default=0.45)
    ap.add_argument("--value-warmup-batch-steps", type=int, default=8192)
    ap.add_argument("--value-warmup-epochs", type=int, default=2)
    ap.add_argument("--value-warmup-lr", type=float, default=3e-4)
    ap.add_argument("--value-warmup-rollout-mode", choices=("episode", "segment"), default="episode")
    ap.add_argument("--value-norm-init-episodes", type=int, default=64)

    # PPO hyperparameters (M2-20261209 defaults)
    ap.add_argument("--target-urows", type=int, default=8_000_000)
    ap.add_argument("--milestone-urows", type=int, default=2_000_000)
    ap.add_argument("--rollout-steps", type=int, default=32_768)
    ap.add_argument("--rollout-mode", choices=("segment", "episode"), default="segment")
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--micro-bs", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--actor-lr", type=float, default=1e-5)
    ap.add_argument("--actor-lr-mp", type=float, default=None)
    ap.add_argument("--actor-lr-new", type=float, default=0.0)
    ap.add_argument("--freeze-actor-base", action="store_true", default=False)
    ap.add_argument("--actor-lr-min-ratio", type=float, default=0.2)
    ap.add_argument("--critic-lr", type=float, default=1e-4)
    ap.add_argument("--critic-lr-min-ratio", type=float, default=0.2)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-warmup-steps", type=int, default=-1)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--gamma", type=float, default=0.9998)
    ap.add_argument("--gae-gamma", type=float, default=None)
    ap.add_argument("--gae-lam", type=float, default=0.95)
    ap.add_argument("--gae-lam-macro", type=float, default=None)
    ap.add_argument("--gae-mode", choices=("per_seat", "global_aec", "macro_micro"), default="global_aec")
    ap.add_argument("--no-seat-trace-decay", dest="use_seat_trace_decay", action="store_false", default=True)
    ap.add_argument("--clip-eps", type=float, default=0.1)
    ap.add_argument("--kl-init-beta", type=float, default=0.15)
    ap.add_argument("--kl-init-beta-end", type=float, default=0.05)
    ap.add_argument("--kl-mp-actions-beta", type=float, default=0.0)
    ap.add_argument("--kl-ramp-start-update", type=int, default=0)
    ap.add_argument("--kl-ramp-updates", type=int, default=0)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--win-bce-coef", type=float, default=0.25)
    ap.add_argument("--vf-loss-type", choices=("smooth_l1", "mse"), default="smooth_l1")
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--ent-coef-vote", type=float, default=0.04)
    ap.add_argument("--ent-coef-seat-scaled", action="store_true", default=False)
    ap.add_argument("--kl-lr-target", type=float, default=0.015)
    ap.add_argument("--kl-early-stop", type=float, default=0.025)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--policy-temp", type=float, default=0.85)
    ap.add_argument("--vote-policy-temp", type=float, default=1.5)
    # SpireNet v2.0 recipe switches
    ap.add_argument("--combat-temperature", type=float, default=None)
    ap.add_argument("--ooc-temperature", type=float, default=None)
    ap.add_argument("--exploration-by-kind", default="")
    ap.add_argument("--mp-vote-explore-eps", type=float, default=0.0)
    ap.add_argument("--mp-wait-explore-eps", type=float, default=0.0)
    ap.add_argument("--confident-tau", type=float, default=0.0)
    ap.add_argument("--confident-keep", type=float, default=1.0)
    ap.add_argument("--confident-exempt-kinds", default="1,5,6,7,8")
    ap.add_argument("--confident-unbiased-mode", choices=("ipw", "state_only", "none"), default="ipw")
    ap.add_argument("--hard-case-p", type=float, default=0.0)
    ap.add_argument("--hard-case-pool-size", type=int, default=512)
    ap.add_argument("--hard-case-max-replays", type=int, default=3)
    ap.add_argument("--hard-case-max-age-updates", type=int, default=3000)
    ap.add_argument("--max-staleness", type=int, default=-1)

    # Critic architecture (default: reuse student backbone + ValueNorm OR HL-Gauss 51 bins)
    ap.add_argument("--critic-init-from-student", dest="critic_init_from_student", action="store_true", default=True)
    ap.add_argument("--no-critic-init-from-student", dest="critic_init_from_student", action="store_false")
    ap.add_argument("--critic-freeze-backbone", dest="critic_freeze_backbone", action="store_true", default=True)
    ap.add_argument("--no-critic-freeze-backbone", dest="critic_freeze_backbone", action="store_false")
    ap.add_argument("--critic-unfreeze-top-k", type=int, default=0)
    ap.add_argument("--critic-backbone-lr-scale", type=float, default=0.1)
    ap.add_argument("--no-value-norm", action="store_true", default=False)
    ap.add_argument("--critic-value-bins", type=int, default=0)
    ap.add_argument("--critic-value-vmin", type=float, default=-0.5)
    ap.add_argument("--critic-value-vmax", type=float, default=2.5)
    ap.add_argument("--critic-value-sigma", type=float, default=0.05)
    ap.add_argument("--critic-dim", type=int, default=256)
    ap.add_argument("--critic-layers", type=int, default=2)
    ap.add_argument("--critic-heads", type=int, default=4)
    ap.add_argument("--critic-ffn", type=int, default=768)

    # WAIT auto-calibration & FCP Stratified Pool / Biased / Impatient Teammates / NAHT
    ap.add_argument("--enable-wait", action="store_true", default=False)
    ap.add_argument("--wait-logit-bias", type=float, default=None, help="Explicit wait_logit_bias; omit for startup auto-calibration")
    ap.add_argument("--wait-target-prob", type=float, default=0.025)
    ap.add_argument("--wait-fallback-bias", type=float, default=-4.0)
    ap.add_argument("--wait-calib-samples", type=int, default=64)
    ap.add_argument("--wait-calib-max-rounds", type=int, default=80)
    ap.add_argument("--aux-eps-prob", type=float, default=0.0)
    ap.add_argument("--aux-subopt-prob", type=float, default=0.0)
    ap.add_argument("--aux-old-ckpt-prob", type=float, default=0.0)
    ap.add_argument("--aux-biased-prob", type=float, default=0.0)
    ap.add_argument("--aux-impatient-prob", type=float, default=0.0)
    ap.add_argument("--aux-biased-delta", type=float, default=1.5)
    ap.add_argument("--naht-random-k", action="store_true", default=False)
    ap.add_argument("--aux-eps-choices", default="0.05,0.10,0.20")
    ap.add_argument("--aux-subopt-temp", type=float, default=2.0)
    ap.add_argument("--old-ckpt-pool-size", type=int, default=4)
    ap.add_argument("--old-ckpt-snapshot-interval", type=int, default=10)
    ap.add_argument("--no-fcp-pool", action="store_true", default=False)
    ap.add_argument("--fcp-b2-ckpt", default="", help="Solo B2 ckpt (remote /content/... path OR local path to auto-upload)")
    ap.add_argument("--fcp-m1-ckpt", default="", help=f"M1 final ckpt (remote /content/... path under {REMOTE_M1_CKPT_DIR}/ OR local path to auto-upload)")
    ap.add_argument("--fcp-m2-milestones-urows", default="1000000,3500000,6500000")

    # System
    ap.add_argument("--save-every-sec", type=float, default=540.0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--packed", dest="packed", action="store_true", default=True)
    ap.add_argument("--no-packed", dest="packed", action="store_false")
    ap.add_argument("--compile", action="store_true", default=False)

    # Automatic milestone paired gate eval options
    ap.add_argument("--no-milestone-eval", action="store_true", help="Disable automatic milestone gate eval watcher on G4")
    ap.add_argument("--eval-seats", type=int, nargs="+", default=[1, 2, 3, 4], choices=(1, 2, 3, 4))
    ap.add_argument("--eval-comm-modes", type=str, nargs="+", default=["on", "off"], choices=("on", "off"))
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--eval-device", default="cuda")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--eval-poll-sec", type=int, default=60)
    ap.add_argument("--eval-max-error-rate", type=float, default=0.02)
    ap.add_argument("--eval-run-impatient", action="store_true", default=False, help="Run impatient_no_wait partner eval during milestone gate sweep")
    return ap


def validate_generated_train_flags(pipeline_sh: str) -> list[str]:
    """Validate that EVERY CLI flag emitted to `train_mp_ppo.py` in `pipeline_sh` is recognized (0 unknown flags)."""
    from spire_coop.multiplayer.rl import trainer as train_mp_ppo

    # Extract the multiline `python3 -u ".../train_mp_ppo.py" \` invocation block
    m = re.search(r'python3\s+-u\s+"\$BASE/mopd_sh/multiplayer/train/train_mp_ppo\.py"\s+\\\n(.*?)\n\s*2>&1', pipeline_sh, re.S)
    if not m:
        raise RuntimeError("Could not locate train_mp_ppo.py invocation in generated pipeline script!")
    raw_block = m.group(1)
    # Strip line continuations & shell variable `$RESUME_ARG`, replace quoted $BASE/$OUT/$INIT_CKPT placeholders
    cleaned = re.sub(r"\\\s*\n", " ", raw_block).rstrip().rstrip("\\").strip()
    cleaned = cleaned.replace("$RESUME_ARG", "")
    cleaned = cleaned.replace("$BASE", REMOTE_BASE).replace("$OUT", REMOTE_OUT).replace("$INIT_CKPT", "/content/dummy_init.pt")
    tokens = shlex.split(cleaned)
    _parsed, unknown = train_mp_ppo.build_parser().parse_known_args(tokens)
    if unknown:
        raise RuntimeError(f"Generated train_mp_ppo.py CLI contains UNKNOWN flag(s): {unknown}")
    return tokens


def _resolve_ckpt_spec(spec: str, *, dry_run: bool, extra_uploads: list[tuple[Path, str]]) -> str:
    """Resolve a checkpoint spec: `/content/...` stays remote; local Mac path schedules upload to `$REMOTE_OUT/ckpts/`."""
    s = spec.strip()
    if not s:
        return ""
    if s.startswith("/content/"):
        return s
    lp = Path(s)
    if not dry_run and not lp.is_file():
        raise FileNotFoundError(f"Missing local checkpoint to upload: {lp}")
    remote_dst = f"{REMOTE_OUT}/ckpts/{lp.name}"
    extra_uploads.append((lp, remote_dst))
    return remote_dst


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.sync_once:
        sess = attach_g4_session(args.session)
        sync_remote_outputs(sess, OUT_LOCAL, include_ckpts=bool(args.sync_ckpts))
        return 0

    if args.sync_loop:
        sess = attach_g4_session(args.session)
        return run_sync_loop(
            sess,
            OUT_LOCAL,
            interval_sec=int(args.sync_interval_sec),
            include_ckpts=bool(args.sync_ckpts),
        )

    local_init: Path | None = None
    extra_uploads: list[tuple[Path, str]] = []
    if args.remote_init_ckpt:
        remote_init = str(args.remote_init_ckpt)
    elif args.m1_ckpt_name:
        remote_init = f"{REMOTE_M1_CKPT_DIR}/{str(args.m1_ckpt_name).lstrip('/')}"
    else:
        local_init = Path(args.init_ckpt)
        if not args.dry_run:
            assert local_init.is_file(), f"Missing --init-ckpt: {local_init}"
        remote_init = f"{REMOTE_OUT}/ckpts/{local_init.name}"

    remote_fcp_b2 = _resolve_ckpt_spec(str(args.fcp_b2_ckpt), dry_run=bool(args.dry_run), extra_uploads=extra_uploads)
    remote_fcp_m1 = _resolve_ckpt_spec(str(args.fcp_m1_ckpt), dry_run=bool(args.dry_run), extra_uploads=extra_uploads)
    if not remote_fcp_m1 and remote_init.startswith(REMOTE_M1_CKPT_DIR):
        remote_fcp_m1 = remote_init

    pipeline_sh = build_remote_pipeline_script(
        remote_init,
        student_weights=str(args.student_weights),
        workers=int(args.workers),
        envs_per_worker=int(args.envs_per_worker),
        max_workers_per_batch=int(args.max_workers_per_batch),
        stagger_sec=float(args.stagger_sec),
        worker_timeout_sec=float(args.worker_timeout_sec),
        seat_choices=str(args.seat_choices),
        seat_probs=str(args.seat_probs),
        comm_on_prob=float(args.comm_on_prob),
        ascension=int(args.ascension),
        flags=int(args.flags),
        max_host_steps=int(args.max_host_steps),
        no_cycle_ban=bool(args.no_cycle_ban),
        no_mask_dominated_potion_discard=bool(args.no_mask_dominated_potion_discard),
        no_skip_forced=bool(args.no_skip_forced),
        reward_mode=str(args.reward_mode),
        pbrs_c_combat=float(args.pbrs_c_combat),
        pbrs_hp_coef=float(args.pbrs_hp_coef),
        pbrs_elite_bonus=float(args.pbrs_elite_bonus),
        pbrs_boss_bonus=float(args.pbrs_boss_bonus),
        pbrs_team_hp_coef=float(args.pbrs_team_hp_coef),
        pbrs_enemy_hp_coef=float(args.pbrs_enemy_hp_coef),
        spirenet_floor_reward=float(args.spirenet_floor_reward),
        spirenet_elite_reward=float(args.spirenet_elite_reward),
        spirenet_boss_reward=float(args.spirenet_boss_reward),
        spirenet_hp_coef=float(args.spirenet_hp_coef),
        reward_gamma=(None if args.reward_gamma is None else float(args.reward_gamma)),
        shaping_fade_updates=int(args.shaping_fade_updates),
        shaping_end_scale=float(args.shaping_end_scale),
        shaping_start_update=int(args.shaping_start_update),
        win_reward=float(args.win_reward),
        loss_reward=float(args.loss_reward),
        step_cap_as_loss=bool(args.step_cap_as_loss),
        value_warmup_steps=int(args.value_warmup_steps),
        value_warmup_max_steps=int(args.value_warmup_max_steps),
        value_warmup_ev_threshold=float(args.value_warmup_ev_threshold),
        value_warmup_batch_steps=int(args.value_warmup_batch_steps),
        value_warmup_epochs=int(args.value_warmup_epochs),
        value_warmup_lr=float(args.value_warmup_lr),
        value_warmup_rollout_mode=str(args.value_warmup_rollout_mode),
        value_norm_init_episodes=int(args.value_norm_init_episodes),
        target_urows=int(args.target_urows),
        milestone_urows=int(args.milestone_urows),
        rollout_steps=int(args.rollout_steps),
        rollout_mode=str(args.rollout_mode),
        minibatch_size=int(args.minibatch_size),
        micro_bs=int(args.micro_bs),
        ppo_epochs=int(args.ppo_epochs),
        actor_lr=float(args.actor_lr),
        actor_lr_mp=(None if args.actor_lr_mp is None else float(args.actor_lr_mp)),
        actor_lr_new=float(args.actor_lr_new),
        freeze_actor_base=bool(args.freeze_actor_base),
        actor_lr_min_ratio=float(args.actor_lr_min_ratio),
        critic_lr=float(args.critic_lr),
        critic_lr_min_ratio=float(args.critic_lr_min_ratio),
        warmup_frac=float(args.warmup_frac),
        lr_warmup_steps=int(args.lr_warmup_steps),
        weight_decay=float(args.weight_decay),
        ema_decay=float(args.ema_decay),
        gamma=float(args.gamma),
        gae_gamma=(None if args.gae_gamma is None else float(args.gae_gamma)),
        gae_lam=float(args.gae_lam),
        gae_lam_macro=(None if args.gae_lam_macro is None else float(args.gae_lam_macro)),
        gae_mode=str(args.gae_mode),
        use_seat_trace_decay=bool(args.use_seat_trace_decay),
        clip_eps=float(args.clip_eps),
        kl_init_beta=float(args.kl_init_beta),
        kl_init_beta_end=float(args.kl_init_beta_end),
        kl_mp_actions_beta=float(args.kl_mp_actions_beta),
        kl_ramp_start_update=int(args.kl_ramp_start_update),
        kl_ramp_updates=int(args.kl_ramp_updates),
        vf_coef=float(args.vf_coef),
        win_bce_coef=float(args.win_bce_coef),
        vf_loss_type=str(args.vf_loss_type),
        ent_coef=float(args.ent_coef),
        ent_coef_vote=float(args.ent_coef_vote),
        ent_coef_seat_scaled=bool(args.ent_coef_seat_scaled),
        kl_lr_target=float(args.kl_lr_target),
        kl_early_stop=float(args.kl_early_stop),
        max_grad_norm=float(args.max_grad_norm),
        policy_temp=float(args.policy_temp),
        vote_policy_temp=float(args.vote_policy_temp),
        combat_temperature=(None if args.combat_temperature is None else float(args.combat_temperature)),
        ooc_temperature=(None if args.ooc_temperature is None else float(args.ooc_temperature)),
        exploration_by_kind=str(args.exploration_by_kind),
        mp_vote_explore_eps=float(args.mp_vote_explore_eps),
        mp_wait_explore_eps=float(args.mp_wait_explore_eps),
        confident_tau=float(args.confident_tau),
        confident_keep=float(args.confident_keep),
        confident_exempt_kinds=str(args.confident_exempt_kinds),
        confident_unbiased_mode=str(args.confident_unbiased_mode),
        hard_case_p=float(args.hard_case_p),
        hard_case_pool_size=int(args.hard_case_pool_size),
        hard_case_max_replays=int(args.hard_case_max_replays),
        hard_case_max_age_updates=int(args.hard_case_max_age_updates),
        max_staleness=int(args.max_staleness),
        critic_init_from_student=bool(args.critic_init_from_student),
        critic_freeze_backbone=bool(args.critic_freeze_backbone),
        critic_unfreeze_top_k=int(args.critic_unfreeze_top_k),
        critic_backbone_lr_scale=float(args.critic_backbone_lr_scale),
        no_value_norm=bool(args.no_value_norm),
        critic_value_bins=int(args.critic_value_bins),
        critic_value_vmin=float(args.critic_value_vmin),
        critic_value_vmax=float(args.critic_value_vmax),
        critic_value_sigma=float(args.critic_value_sigma),
        critic_dim=int(args.critic_dim),
        critic_layers=int(args.critic_layers),
        critic_heads=int(args.critic_heads),
        critic_ffn=int(args.critic_ffn),
        enable_wait=bool(args.enable_wait),
        wait_logit_bias=(None if args.wait_logit_bias is None else float(args.wait_logit_bias)),
        wait_target_prob=float(args.wait_target_prob),
        wait_fallback_bias=float(args.wait_fallback_bias),
        wait_calib_samples=int(args.wait_calib_samples),
        wait_calib_max_rounds=int(args.wait_calib_max_rounds),
        aux_eps_prob=float(args.aux_eps_prob),
        aux_subopt_prob=float(args.aux_subopt_prob),
        aux_old_ckpt_prob=float(args.aux_old_ckpt_prob),
        aux_biased_prob=float(args.aux_biased_prob),
        aux_impatient_prob=float(args.aux_impatient_prob),
        aux_biased_delta=float(args.aux_biased_delta),
        naht_random_k=bool(args.naht_random_k),
        aux_eps_choices=str(args.aux_eps_choices),
        aux_subopt_temp=float(args.aux_subopt_temp),
        old_ckpt_pool_size=int(args.old_ckpt_pool_size),
        old_ckpt_snapshot_interval=int(args.old_ckpt_snapshot_interval),
        no_fcp_pool=bool(args.no_fcp_pool),
        remote_fcp_b2_ckpt=remote_fcp_b2,
        remote_fcp_m1_ckpt=remote_fcp_m1,
        fcp_m2_milestones_urows=str(args.fcp_m2_milestones_urows),
        save_every_sec=float(args.save_every_sec),
        log_every=int(args.log_every),
        seed=int(args.seed),
        packed=bool(args.packed),
        use_compile=bool(args.compile),
        enable_milestone_eval=(not bool(args.no_milestone_eval)),
        eval_seats=tuple(int(s) for s in args.eval_seats),
        eval_comm_modes=tuple(str(c) for c in args.eval_comm_modes),
        eval_workers=int(args.eval_workers),
        eval_device=str(args.eval_device),
        eval_limit=args.eval_limit,
        eval_poll_sec=int(args.eval_poll_sec),
        eval_max_error_rate=float(args.eval_max_error_rate),
        eval_zsc_b2_ckpt=remote_fcp_b2,
        eval_run_impatient=bool(args.eval_run_impatient),
    )

    if args.dry_run:
        dry_out = Path(args.dry_run_out) if args.dry_run_out else (OUT_LOCAL / "dry_run_pipeline.sh")
        dry_out.parent.mkdir(parents=True, exist_ok=True)
        dry_out.write_text(pipeline_sh, encoding="utf-8")
        os.chmod(dry_out, 0o755)
        chk = subprocess.run(["bash", "-n", str(dry_out)], capture_output=True, text=True, check=False)
        if chk.returncode != 0:
            raise RuntimeError(f"Dry-run pipeline bash syntax error:\n{chk.stderr}")
        validated_tokens = validate_generated_train_flags(pipeline_sh)
        launch_py = build_idempotent_launch_python(REMOTE_OUT, f"{REMOTE_OUT}/run_mp_m2_pipeline.sh")
        compile(launch_py, "<idempotent_launch>", "exec")
        log(
            f"DRY_RUN_OK: wrote {dry_out} ({len(pipeline_sh)} bytes, bash -n PASS, "
            f"0 unknown train_mp_ppo flags across {len(validated_tokens)} tokens, idempotent launcher compile PASS)"
        )
        if args.print_script:
            print(pipeline_sh)
        return 0

    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    pack_env = {**ENV, "OUT_TAR": str(M2_TAR_LOCAL)}
    subprocess.run(["bash", str(INFRA_G4 / "pack_g4_bundle.sh")], env=pack_env, check=True)

    # NOTE: Attaches via --session ONLY. NEVER checks CU floor, NEVER spawns CU guard, NEVER stops session!
    sess = attach_g4_session(args.session)
    upload_and_verify(sess, local_init, remote_init, extra_uploads=extra_uploads)
    run_remote_setup(sess)
    probe_g4_hardware(sess)
    launch_mp_m2_pipeline(sess, pipeline_sh)

    if not args.no_sync_daemon:
        _start_local_sync_daemon(
            sess,
            interval_sec=int(args.sync_interval_sec),
            include_ckpts=bool(args.sync_ckpts),
        )
    log(f"MP_M2_BOOT_AND_LAUNCH_SUCCESS! session={sess} (NO CU guard started; session NOT released)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
