#!/usr/bin/env python3
"""Stage C Online PPO Trainer for `SpireToE2EStudent` (Phase C0 Value Warm-Start + Phase C1 PPO-Clip + Per-Char Reverse-KL).

Implements `rl_design.md` §3, §8, §9 cleanly without modifying any `feature_redesign/` files:
  - Phase C0: Freezes frontend, 6-layer trunk & policy heads; trains `student.value` + `pwin_head`
    on 0.7 * real episode (G_real, y_win) + 0.3 * teacher (V_T, pwin_T) with EV > 0.65 & AUROC > 0.85 gates.
  - Phase C1: On-policy PPO-Clip (T=1.0 rollout, gamma=0.9998, lambda=0.95, clip_eps=0.2,
    value_grad_scale=0.25, 2 epochs, minibatch 4096 over 32768 rollout frames) + per-character
    Reverse-KL to 6 co-resident SpireNet teachers (SharedPoolFixedBucketTeacherRunner) + adaptive
    KL early-stop guardrail (target 0.015, hard stop 0.025 -> skip & halve LR).
  - Per-character sampling weights (Necro 25, Fool 25, Silent 15, Regent 15, Defect 10, Ironclad 10)
    via `--char-weights` and `--workers-per-char-map`.
  - Milestones & EMA checkpoints every 2M up to 8M, with paired eval hooks on `blind1000[200:400]`
    (rollback + 1.5x beta on >3.5pp drop or Ironclad/Defect <73%, plus 4M midpoint gate).
  - Crash detector ONLY (NaN/Inf, worker death, recv timeout); NO throughput abort.
  - Fully resumable (`--resume-ckpt`), `--max-steps` for smoke tests, `WANDB_MODE=disabled` always.
"""
from __future__ import annotations

from spire_coop.config import (
    default_coop_panels_dir,
    default_host_cmd,
    default_spirenet_panels_dir,
    default_teacher_dir,
    default_vocab_path,
)
import argparse
import copy
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spire.distributions import (
    batch_choice_keys,
    choice_uniform_probs,
    exploration_table,
    kind_coefficients,
    sample_choice_keys,
)
from spire.model import ModelConfig, SpireNet
from spire.rewards import Facts, RewardConfig, RoomIds
from spire.schema import ActionCol
from spire.tokenize import Ent, Sample, Tokenizer, TokenizerConfig
from spire.train import build
from spire.vocab import Catalog, Vocab

from spire_coop.evaluation.solo_rl_gate import run_paired_milestone_eval
from spire_coop.models.packed import (
    ema_update_foreach,
    precompute_packed_meta,
    teacher_probs_from_logits_nosync,
)
from spire_coop.solo.rl.ppo_math import (
    CHARS,
    DEFAULT_CHAR_SAMPLING_WEIGHTS,
    DEFAULT_COMBAT_TEMPERATURE,
    DEFAULT_EXPLORATION_BY_KIND,
    DEFAULT_HLGAUSS_BINS,
    DEFAULT_HLGAUSS_SIGMA,
    DEFAULT_HLGAUSS_VMAX,
    DEFAULT_HLGAUSS_VMIN,
    STRATEGIC_KINDS,
    PerCharBetaSchedule,
    behavior_log_probs,
    compute_auroc,
    compute_entropy,
    compute_explained_variance,
    compute_hlgauss_value_loss,
    compute_ppo_clip_loss,
    compute_reverse_kl,
    compute_subspace_entropy,
    entropy_coef_schedule,
    parse_kind_list,
    parse_kind_pairs,
    progress_reward_scale,
    sample_behavior_actions,
    shaping_scale_at,
    subsample_confident_rows,
)
from spire_coop.solo.rl.rollout_buffer import FinalizedTransition, PPORolloutBuffer, PendingStep
from spire_coop.solo.rl.worker_pool import PPOCharWorkerPool, load_all_excluded_seeds, load_excluded_seed_ints
from spire_coop.runtime.shared_teacher_graph import SharedGraphPool, TEACHER_FILENAMES
from spire_coop.models.solo_student import (
    SpireToE2EStudent,
    StudentConfig,
    apply_cycle_ban_mask,
    make_student_tokenizer_config,
)
from spire_coop.solo.rl.student_wrapper import (
    StudentRLWrapper,
    TeacherWithValueRunner,
    load_rl_student_from_ckpt,
    save_rl_ema_ckpt,
)
from spire_coop.solo.distill.trainer import (
    _build_legal_mask_np,
    batch_to_device,
    cosine_lr,
    get_host_ram_gb,
    parse_char_weights,
    parse_int_list,
    parse_workers_per_char_map,
)


def default_init_ckpt() -> str:
    return os.environ.get("SPIRE_SOLO_CKPT", "")


def sample_actions_and_logp(logits: torch.Tensor, temp: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample actions from `logits` at `temp` (default 1.0 for on-policy PPO) and return `(acts [B], old_logp [B])`."""
    z = logits.float()
    if temp <= 1e-6:
        acts = torch.argmax(z, dim=-1)
        logp_all = torch.log_softmax(z, dim=-1)
        old_logp = logp_all.gather(1, acts.unsqueeze(1)).squeeze(1)
        return acts, old_logp
    z_t = z / float(temp)
    finite = torch.isfinite(z_t)
    has_any = finite.any(dim=-1, keepdim=True)
    z_safe = torch.where(finite, z_t, torch.where(~has_any, torch.zeros_like(z_t), torch.full_like(z_t, float("-inf"))))
    logp_behav = torch.log_softmax(z_safe, dim=-1)
    probs = torch.softmax(z_safe, dim=-1)
    probs = torch.where(finite | (~has_any), probs, torch.zeros_like(probs))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    acts = torch.multinomial(probs, 1).squeeze(-1)
    old_logp = logp_behav.gather(1, acts.unsqueeze(1)).squeeze(1)
    return acts, old_logp


@torch.inference_mode()
def verify_rl_packed_parity(
    wrapper: StudentRLWrapper,
    s_tok: Tokenizer,
    samples: list[Sample],
    dev: torch.device,
    use_bf16: bool,
    out_dir: Path,
) -> tuple[bool, dict[str, Any]]:
    """Verify `StudentRLWrapper.forward_packed` matches `forward_dense` on logits, value, HL-Gauss, and aux heads."""
    was_training = wrapper.training
    wrapper.eval()
    try:
        sb = s_tok.collate(samples, pin_memory=(dev.type == "cuda"))
        sb_d = batch_to_device(sb, dev, non_blocking=False)
        _B, T = sb["tok_mask"].shape
        A = sb["act_mask"].shape[1]
        meta = precompute_packed_meta(
            samples,
            T,
            A,
            g_in_combat_slot=wrapper.student._g_in_combat,
            promote_powers=wrapper.student.cfg.promote_powers,
            pin_memory=(dev.type == "cuda"),
        ).to(dev)
        out_p = wrapper.forward_packed(sb_d, meta=meta, bf16=use_bf16, apply_cycle_ban=True)
        out_d = wrapper.forward_dense(sb_d, bf16=use_bf16, apply_cycle_ban=True)
        fin = torch.isfinite(out_p.logits) & torch.isfinite(out_d.logits)
        max_ldiff = float((out_p.logits - out_d.logits).abs()[fin].max().item()) if bool(fin.any()) else 0.0
        max_vdiff = float((out_p.value - out_d.value).abs().max().item())
        max_pwdiff = float((out_p.pwin_logit - out_d.pwin_logit).abs().max().item())
        max_vldiff = (
            float((out_p.value_logits - out_d.value_logits).abs().max().item())
            if (out_p.value_logits is not None and out_d.value_logits is not None)
            else 0.0
        )
        top1_eq = float((out_p.logits.argmax(dim=-1) == out_d.logits.argmax(dim=-1)).float().mean().item())
        tol = 5e-2 if use_bf16 else 1e-3
        ok = (max_ldiff < tol) and (max_vdiff < tol) and (max_pwdiff < tol) and (max_vldiff < tol) and (top1_eq >= 0.99)
        rep = {
            "pass": ok,
            "n_frames": len(samples),
            "bf16": use_bf16,
            "value_bins": wrapper.value_bins,
            "critic_mode": wrapper.critic_mode,
            "critic_unfreeze_top_k": wrapper.critic_unfreeze_top_k,
            "max_logit_diff": round(max_ldiff, 6),
            "max_value_diff": round(max_vdiff, 6),
            "max_value_logits_diff": round(max_vldiff, 6),
            "max_pwin_diff": round(max_pwdiff, 6),
            "top1_match": round(top1_eq, 4),
        }
        (out_dir / "packed_rl_parity.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"[stage-c] Packed vs Dense parity ({len(samples)} frames, bf16={use_bf16}, "
            f"vbins={wrapper.value_bins}, critic={wrapper.critic_mode}:{wrapper.critic_unfreeze_top_k}): "
            f"PASS={ok} max_ldiff={max_ldiff:.2e} max_vdiff={max_vdiff:.2e} max_vldiff={max_vldiff:.2e} "
            f"max_pwdiff={max_pwdiff:.2e} top1={100*top1_eq:.1f}%",
            flush=True,
        )
        return ok, rep
    finally:
        wrapper.train(was_training)


def build_c1_optimizer(
    wrapper: StudentRLWrapper,
    lr_pol: float,
    lr_val: float,
    weight_decay: float = 0.0,
    critic_backbone_lr_scale: float = 0.3,
) -> torch.optim.AdamW:
    pol_params, c_head_params, c_bb_params = wrapper.split_trainable_param_groups()
    groups: list[dict[str, Any]] = []
    if pol_params:
        groups.append({"name": "policy", "params": pol_params, "lr": float(lr_pol), "weight_decay": float(weight_decay)})
    if c_head_params:
        groups.append({"name": "value", "params": c_head_params, "lr": float(lr_val), "weight_decay": float(weight_decay)})
    if c_bb_params:
        groups.append(
            {
                "name": "critic_backbone",
                "params": c_bb_params,
                "lr": float(lr_val) * max(0.0, float(critic_backbone_lr_scale)),
                "weight_decay": float(weight_decay),
            }
        )
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-5)


def build_c0_optimizer(
    wrapper: StudentRLWrapper,
    lr_val: float,
    critic_backbone_lr_scale: float = 0.3,
) -> torch.optim.AdamW:
    _pol, c_head_params, c_bb_params = wrapper.split_trainable_param_groups()
    groups: list[dict[str, Any]] = []
    if c_head_params:
        groups.append({"name": "value", "params": c_head_params, "lr": float(lr_val)})
    if c_bb_params:
        groups.append(
            {
                "name": "critic_backbone",
                "params": c_bb_params,
                "lr": float(lr_val) * max(0.0, float(critic_backbone_lr_scale)),
            }
        )
    if not groups:
        groups = [{"name": "value", "params": [p for p in wrapper.parameters() if p.requires_grad], "lr": float(lr_val)}]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-5)


def run_training(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    eval_dir = out_dir / "evals"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    if args.pid_file:
        pf = Path(args.pid_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(f"{os.getpid()}\n", encoding="utf-8")

    dev = torch.device(args.device)
    use_cuda = dev.type == "cuda"
    use_bf16 = bool(args.bf16 and use_cuda)
    if dev.type == "cpu":
        torch.set_num_threads(1)

    stop_requested = False

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"[stage-c] Received signal {signum}; will save checkpoint and exit cleanly after current step.", flush=True)

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    vocab_dir = Path(args.vocab_dir)
    vocab = Vocab.load(str(vocab_dir / "vocab.json"))
    catalog = Catalog.load(str(vocab_dir / "catalog.json"), vocab)
    rooms = RoomIds.from_vocab(vocab)
    s_tok = Tokenizer(vocab, make_student_tokenizer_config())
    choice_verb_slot = int(s_tok.layout.slot(Ent.ACTION, ActionCol.VERB))

    chars = tuple(c.upper() for c in (args.chars or CHARS))
    char_weights = parse_char_weights(
        args.char_weights or ",".join(f"{k}={v}" for k, v in DEFAULT_CHAR_SAMPLING_WEIGHTS.items()),
        chars,
    )
    workers_by_char = parse_workers_per_char_map(args.workers_per_char_map, chars, args.workers_per_char)

    # Parse SpireNet recipe schedules / tables
    exploration_pairs = parse_kind_pairs(args.exploration_by_kind)
    exploration_tbl_np = exploration_table(exploration_pairs) if exploration_pairs else None
    exploration_tbl_t = (
        torch.as_tensor(exploration_tbl_np, device=dev, dtype=torch.float32) if exploration_tbl_np is not None else None
    )
    ent_kind_pairs = parse_kind_pairs(args.ent_coef_by_kind)
    ent_kind_overrides = {int(k): float(v) for k, v in ent_kind_pairs}
    confident_exempt_kinds = parse_kind_list(args.confident_exempt_kinds)
    use_choice_uniform = not bool(args.no_exploration_choice_uniform)
    exclude_discard_pot = not bool(args.no_exclude_discard_potion_uniform)

    # Effective combat temperature (legacy --student-rollout-temp supported if explicitly changed from 1.0)
    combat_temp = float(args.combat_temperature)
    if args.student_rollout_temp is not None and abs(float(args.student_rollout_temp) - 1.0) > 1e-6 and abs(combat_temp - DEFAULT_COMBAT_TEMPERATURE) < 1e-9:
        combat_temp = float(args.student_rollout_temp)
    assert math.isfinite(combat_temp) and combat_temp > 0.0, f"Invalid combat_temperature: {combat_temp}"

    # 1. Load distilled student + wrap with HL-Gauss / top-K critic / aux heads + EMA copy
    init_path = Path(args.init_ckpt)
    assert init_path.is_file(), f"Missing --init-ckpt: {init_path}"
    ck_init = torch.load(str(init_path), map_location="cpu", weights_only=True)
    s_cfg = StudentConfig.from_dict(ck_init["student_config"])
    if args.valve and not s_cfg.valve:
        s_cfg = StudentConfig(**{**s_cfg.to_dict(), "valve": True})
    student_base = SpireToE2EStudent(s_tok.layout, catalog, s_cfg)
    student_base.bag_atomic = use_cuda
    use_value_norm = bool(args.value_norm and int(args.value_bins) == 0)
    if args.value_norm and int(args.value_bins) > 0:
        print("[stage-c] NOTE: --value-norm ignored when --value-bins > 0 (HL-Gauss operates in raw return units).", flush=True)
    wrapper = StudentRLWrapper(
        student_base,
        value_bins=int(args.value_bins),
        value_vmin=float(args.value_vmin),
        value_vmax=float(args.value_vmax),
        value_sigma=float(args.value_sigma),
        critic_mode=str(args.critic_mode),
        critic_unfreeze_top_k=int(args.critic_unfreeze_top_k),
        use_value_norm=use_value_norm,
        zero_init_value_head=False,
    )
    load_rl_student_from_ckpt(
        wrapper,
        init_path,
        zero_init_value_head=bool(args.zero_init_value_head and not args.hlgauss_migrate_from_scalar),
        hlgauss_migrate_from_scalar=bool(args.hlgauss_migrate_from_scalar),
    )
    wrapper.to(dev)

    ema_wrapper = copy.deepcopy(wrapper).to(dev)
    ema_wrapper.eval()
    for p in ema_wrapper.parameters():
        p.requires_grad_(False)

    if args.compile:
        wrapper.compile_model(mode=str(args.compile_mode))

    print(
        f"[stage-c] Loaded student from {init_path} | params={wrapper.student.n_params/1e6:.2f}M "
        f"| vbins={wrapper.value_bins} [{wrapper.value_vmin},{wrapper.value_vmax}] sigma={wrapper.value_sigma} "
        f"| critic={wrapper.critic_mode}(top_k={wrapper.critic_unfreeze_top_k}) zero_v={args.zero_init_value_head} "
        f"vnorm={use_value_norm} compile={args.compile} | dev={dev} bf16={use_bf16} "
        f"| chars={list(chars)} wpc={workers_by_char} epw={args.envs_per_worker}",
        flush=True,
    )

    # 2. Optional 6 (or selected) SpireNet teachers + TeacherWithValueRunner
    use_teachers = not bool(args.no_teacher_kl)
    teacher_dir = Path(args.teacher_dir)
    t_tok_dicts: dict[str, dict[str, Any]] | None = {} if use_teachers else None
    t_runners: dict[str, TeacherWithValueRunner] = {}
    shared_pool = SharedGraphPool(dev) if (use_teachers and use_cuda and args.use_shared_teacher_graph) else None
    explicit_bkt_batches = parse_int_list(args.teacher_graph_buckets)
    if use_teachers:
        assert t_tok_dicts is not None
        for ch in chars:
            t_ckpt = teacher_dir / TEACHER_FILENAMES[ch]
            assert t_ckpt.is_file(), f"Missing teacher checkpoint: {t_ckpt}"
            tck = torch.load(str(t_ckpt), map_location="cpu", weights_only=True)
            t_tok_dicts[ch] = tck["extra"]["tokenizer"]
            t_tok = Tokenizer(vocab, build(TokenizerConfig, t_tok_dicts[ch]))
            t_net = SpireNet(t_tok.layout, build(ModelConfig, tck["extra"]["model_config"]), catalog)
            t_net.load_state_dict(tck["ema"], strict=True)
            t_net.to(dev).eval()
            for p in t_net.parameters():
                p.requires_grad_(False)
            char_max_b = workers_by_char[ch] * int(args.envs_per_worker)
            eff_max_b = int(args.teacher_graph_max_batch) if int(args.teacher_graph_max_batch) > 0 else (
                max(32, char_max_b) if args.teacher_graph_cover_batch else min(128, max(32, char_max_b))
            )
            t_runners[ch] = TeacherWithValueRunner(
                t_net,
                t_tok,
                shared_pool,
                max_batch=eff_max_b,
                cover_max_batch=bool(args.teacher_graph_cover_batch),
                bucket_batches=explicit_bkt_batches,
                extended_tokens=bool(args.teacher_graph_extended_tokens or args.teacher_graph_cover_batch),
                async_h2d=use_cuda,
                split_tok=int(args.teacher_split_tok),
                dtype=(torch.bfloat16 if use_bf16 else torch.float32),
            )
        if shared_pool is not None:
            print(
                f"[stage-c] SharedPool teacher graphs pre-captured: "
                + ", ".join(f"{c}={len(t_runners[c].buckets)}bkts" for c in chars),
                flush=True,
            )
    else:
        print("[stage-c] --no-teacher-kl active: skipping SpireNet teacher loading (pure SpireNet PPO mode).", flush=True)

    # 3. Boot PPOCharWorkerPool (strictly excluding ALL eval panels + 3_000_000..4_000_000 + optional seed_replay)
    panel_dirs = [p for p in (Path(args.panel_dir), default_coop_panels_dir()) if p.is_dir()]
    excluded_seeds, excluded_seed_strs = load_all_excluded_seeds(panel_dirs)
    hard_case_cfg = {
        "mode": str(args.hard_case_mode),
        "p_hard": float(args.hard_case_p),
        "pool_size": int(args.hard_case_pool_size),
        "max_replays": int(args.hard_case_max_replays),
        "max_age_updates": int(args.hard_case_max_age_updates),
    }
    pool = PPOCharWorkerPool(
        chars=chars,
        workers_per_char=int(args.workers_per_char),
        envs_per_worker=int(args.envs_per_worker),
        host_cmd=str(args.host_cmd),
        vocab_dir=str(vocab_dir),
        t_tok_dicts=t_tok_dicts,
        excluded=excluded_seeds,
        seed=int(args.seed),
        stagger_sec=float(args.stagger_sec),
        workers_by_char=workers_by_char,
        startup_concurrency=int(args.worker_startup_concurrency),
        worker_precollate=bool(args.worker_precollate),
        recv_timeout_sec=float(args.recv_timeout_sec),
        excluded_strs=excluded_seed_strs,
        hard_case_cfg=hard_case_cfg,
    )
    print(
        f"[stage-c] WorkerPool ready | excluded_panel_seeds={len(excluded_seeds):,} "
        f"| hard_case={hard_case_cfg['mode']}(p={hard_case_cfg['p_hard']}, pool={hard_case_cfg['pool_size']}, "
        f"max_rep={hard_case_cfg['max_replays']}, max_age={hard_case_cfg['max_age_updates']})",
        flush=True,
    )

    # State variables & schedules
    beta_sched = PerCharBetaSchedule.from_spec(args.beta_schedule, target_samples=int(args.target_samples))
    reward_cfg = RewardConfig(
        floor=float(args.reward_floor),
        elite=float(args.reward_elite),
        boss=float(args.reward_boss),
        win=float(args.reward_win),
        death=float(args.reward_death),
        hp_coef=float(args.hp_coef),
        gamma=float(args.reward_gamma),
        kills="counters",
        caps_as_failure=True,
    )
    rollout_buf = PPORolloutBuffer(
        rooms,
        gamma=float(args.gae_gamma),
        gae_lambda=float(args.gae_lambda),
        reward_gamma=float(args.reward_gamma),
        reward_cfg=reward_cfg,
        gae_mode=str(args.gae_mode),
        lam_macro=float(args.gae_lam_macro),
        lam_micro=float(args.gae_lam_micro),
        stitch_segments=not bool(args.no_stitch_segments),
        segment_len=int(args.segment_len),
    )

    c0_urows = 0
    c0_step = 0
    c0_done = args.phase == "ppo"
    c0_ev = 0.0
    c0_auroc = 0.5
    c0_gate_passed = False

    step = 0
    opt_step = 0
    urows = 0
    shaping_start_update = 0
    next_ms = int(args.milestone_rows) if int(args.milestone_rows) > 0 else 10**12
    lr_mult = 1.0
    rollback_count = 0
    midpoint_checked = False
    peak_eval_by_char: dict[str, float] = {}
    best_ckpt_path = str(init_path)
    prev_good_resume_path = ""

    def _empty_char_stats() -> dict[str, dict[str, int]]:
        return {c: {"n": 0, "w": 0, "floor_sum": 0, "dec_sum": 0} for c in chars}

    ep_stats: dict[str, Any] = {
        "emitted": 0,
        "auto_skipped": 0,
        "forced_skipped": 0,
        "cb_hits": 0,
        "by_char": _empty_char_stats(),
        "by_char_normal": _empty_char_stats(),
        "by_char_replay": _empty_char_stats(),
    }

    resume_state_path = ckpt_dir / "latest_resume_state.pt"
    prev_good_default = ckpt_dir / "prev_good_resume_state.pt"
    log_path = out_dir / "train_stage_c_ppo.jsonl"
    use_packed = not bool(args.no_packed_student)
    packed_checked = not use_packed
    rollout_char_group = max(1, int(args.rollout_char_group))
    t0 = time.time()
    last_resume_save_t = t0

    # Pending initial OBS from all workers
    pending_obs: dict[str, list[dict[str, Any]]] = {}
    pending_legal_parts: dict[str, list[np.ndarray | None]] = {}
    for ch in chars:
        obs_items, term_evs, cnt, lparts = pool.recv_char(ch)
        pending_obs[ch] = obs_items
        pending_legal_parts[ch] = lparts
        for k in ("emitted", "auto_skipped", "forced_skipped", "cb_hits"):
            ep_stats[k] += int(cnt[k])

    def _record_term_stats(term_evs: list[dict[str, Any]]) -> None:
        for ev in term_evs:
            if ev["result"] == "aborted":
                continue
            ch_e = ev["char"]
            src = str(ev.get("source", "normal"))
            for bucket_key in ("by_char", "by_char_replay" if src == "hard_seed" else "by_char_normal"):
                bc = ep_stats[bucket_key].setdefault(ch_e, {"n": 0, "w": 0, "floor_sum": 0, "dec_sum": 0})
                bc["n"] += 1
                bc["w"] += int(bool(ev["win"]))
                bc["floor_sum"] += int(ev["floor"])
                bc["dec_sum"] += int(ev["decisions"])

    @torch.inference_mode()
    def _student_rollout_forward(
        samples: list[Sample],
        *,
        compute_policy: bool = True,
        compute_value: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        was_training = wrapper.training
        wrapper.eval()
        try:
            sb = s_tok.collate(samples, pin_memory=use_cuda)
            sb_d = batch_to_device(sb, dev, non_blocking=use_cuda)
            meta = None
            if use_packed:
                _B, T = sb["tok_mask"].shape
                A = sb["act_mask"].shape[1]
                meta = precompute_packed_meta(
                    samples,
                    T,
                    A,
                    g_in_combat_slot=wrapper.student._g_in_combat,
                    promote_powers=wrapper.student.cfg.promote_powers,
                    pin_memory=use_cuda,
                ).to(dev)
            out = wrapper(
                sb_d,
                meta=meta,
                use_packed=use_packed,
                bf16=use_bf16,
                apply_cycle_ban=True,
                compute_policy=compute_policy,
                compute_value=compute_value,
            )
            val = out.value
            if wrapper.value_norm is not None:
                val = wrapper.value_norm.denormalize(val)
            return out.logits, out.logp, val, out.pwin_logit
        finally:
            wrapper.train(was_training)

    def _save_resume(path: Path, phase_tag: str, opt_obj: torch.optim.Optimizer | None) -> None:
        nonlocal last_resume_save_t
        if use_cuda:
            torch.cuda.synchronize(dev)
        payload = {
            "phase": phase_tag,
            "c0_urows": int(c0_urows),
            "c0_step": int(c0_step),
            "c0_done": bool(c0_done),
            "c0_ev": float(c0_ev),
            "c0_auroc": float(c0_auroc),
            "c0_gate_passed": bool(c0_gate_passed),
            "step": int(step),
            "opt_step": int(opt_step),
            "urows": int(urows),
            "shaping_start_update": int(shaping_start_update),
            "next_ms": int(next_ms),
            "lr_mult": float(lr_mult),
            "beta_schedule": beta_sched.state_dict(),
            "rollback_count": int(rollback_count),
            "midpoint_checked": bool(midpoint_checked),
            "peak_eval_by_char": dict(peak_eval_by_char),
            "best_ckpt_path": best_ckpt_path,
            "prev_good_resume_path": prev_good_resume_path,
            "ep_stats": copy.deepcopy(ep_stats),
            "student": {k.removeprefix("_orig_mod."): v.detach().cpu() for k, v in wrapper.student.state_dict().items()},
            "pwin_head": {k: v.detach().cpu() for k, v in wrapper.pwin_head.state_dict().items()},
            "rl_heads": wrapper.rl_heads_state_dict(),
            "ema_student": {k.removeprefix("_orig_mod."): v.detach().cpu() for k, v in ema_wrapper.student.state_dict().items()},
            "ema_pwin_head": {k: v.detach().cpu() for k, v in ema_wrapper.pwin_head.state_dict().items()},
            "ema_rl_heads": ema_wrapper.rl_heads_state_dict(),
            "opt": opt_obj.state_dict() if opt_obj is not None else None,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, str(tmp))
        os.replace(tmp, path)
        last_resume_save_t = time.time()
        print(
            f"[stage-c] SAVED resume state phase={phase_tag} step={step} urows={urows:,} c0_urows={c0_urows:,} -> {path}",
            flush=True,
        )

    resumed_opt_state: dict[str, Any] | None = None
    resumed_phase: str | None = None
    if args.resume_ckpt and Path(args.resume_ckpt).is_file():
        rck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        wrapper.student.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in rck["student"].items()}, strict=True)
        ema_wrapper.student.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in rck["ema_student"].items()}, strict=True)
        if isinstance(rck.get("rl_heads"), dict):
            wrapper.load_rl_heads_state_dict(rck["rl_heads"])
        elif "pwin_head" in rck:
            wrapper.pwin_head.load_state_dict(rck["pwin_head"], strict=True)
        if isinstance(rck.get("ema_rl_heads"), dict):
            ema_wrapper.load_rl_heads_state_dict(rck["ema_rl_heads"])
        elif "ema_pwin_head" in rck:
            ema_wrapper.pwin_head.load_state_dict(rck["ema_pwin_head"], strict=True)
        resumed_phase = str(rck.get("phase", "ppo"))
        c0_urows = int(rck.get("c0_urows", 0))
        c0_step = int(rck.get("c0_step", 0))
        c0_done = bool(rck.get("c0_done", args.phase == "ppo"))
        c0_ev = float(rck.get("c0_ev", 0.0))
        c0_auroc = float(rck.get("c0_auroc", 0.5))
        c0_gate_passed = bool(rck.get("c0_gate_passed", False))
        step = int(rck.get("step", 0))
        opt_step = int(rck.get("opt_step", 0))
        urows = int(rck.get("urows", 0))
        shaping_start_update = int(rck.get("shaping_start_update", 0))
        next_ms = int(rck.get("next_ms", ((urows // max(1, int(args.milestone_rows))) + 1) * int(args.milestone_rows)))
        lr_mult = float(rck.get("lr_mult", 1.0))
        if isinstance(rck.get("beta_schedule"), dict):
            beta_sched.load_state_dict(rck["beta_schedule"])
        rollback_count = int(rck.get("rollback_count", 0))
        midpoint_checked = bool(rck.get("midpoint_checked", False))
        if isinstance(rck.get("peak_eval_by_char"), dict):
            peak_eval_by_char.update({k.upper(): float(v) for k, v in rck["peak_eval_by_char"].items()})
        best_ckpt_path = str(rck.get("best_ckpt_path", best_ckpt_path))
        prev_good_resume_path = str(rck.get("prev_good_resume_path", ""))
        if isinstance(rck.get("ep_stats"), dict):
            ep_stats.update(rck["ep_stats"])
            ep_stats.setdefault("by_char_normal", _empty_char_stats())
            ep_stats.setdefault("by_char_replay", _empty_char_stats())
        resumed_opt_state = rck.get("opt")
        print(
            f"[stage-c] RESUMED from {args.resume_ckpt}: phase={resumed_phase} c0_done={c0_done} "
            f"step={step} urows={urows:,} next_ms={next_ms:,} lr_mult={lr_mult:.3f} beta_mult={beta_sched.mult}",
            flush=True,
        )

    def _collect_wave(
        selected_chars: list[str],
        *,
        mode: str,
        prog_scale: float,
        prof_dst: dict[str, float],
    ) -> list[FinalizedTransition]:
        nonlocal use_packed, packed_checked
        pool.check_alive()
        char_recs: list[dict[str, Any]] = []
        all_stu_samples: list[Sample] = []
        all_kinds: list[int] = []
        all_in_combat: list[bool] = []

        for ch in selected_chars:
            obs_items = pending_obs[ch]
            if not obs_items:
                continue
            lo = len(all_stu_samples)
            for it in obs_items:
                all_stu_samples.append(it["ss"])
                all_kinds.append(int(it["facts"].kind))
                all_in_combat.append(bool(it["facts"].in_combat))
            hi = len(all_stu_samples)
            char_recs.append({
                "ch": ch,
                "obs": obs_items,
                "t_samples": [it["ts"] for it in obs_items],
                "n_acts": [it["n_actions"] for it in obs_items],
                "lparts": pending_legal_parts[ch],
                "stu_lo": lo,
                "stu_hi": hi,
            })

        if not char_recs:
            return []

        if not packed_checked and len(all_stu_samples) >= 4:
            ok, _ = verify_rl_packed_parity(wrapper, s_tok, all_stu_samples[: min(64, len(all_stu_samples))], dev, use_bf16, out_dir)
            use_packed = ok
            packed_checked = True

        # 1) Optional Teacher forward (skipped completely when --no-teacher-kl)
        t0_t = time.perf_counter()
        if use_teachers:
            with torch.inference_mode():
                for r in char_recs:
                    ch = r["ch"]
                    t_logits, t_val, t_pwin_logit = t_runners[ch].infer_with_value(r["t_samples"])
                    a_pad = int(t_logits.shape[1])
                    if args.worker_precollate and r["lparts"] and all(lp is not None for lp in r["lparts"]):
                        mask_np = np.zeros((len(r["obs"]), a_pad), dtype=np.bool_)
                        pos = 0
                        for lp in r["lparts"]:
                            assert lp is not None
                            nr, nc = lp.shape
                            c_copy = min(nc, a_pad)
                            mask_np[pos : pos + nr, :c_copy] = lp[:, :c_copy]
                            pos += nr
                    else:
                        mask_np = _build_legal_mask_np(r["t_samples"], r["n_acts"], a_pad)
                    t_legal = torch.from_numpy(mask_np).to(dev, non_blocking=use_cuda)
                    t_probs = teacher_probs_from_logits_nosync(t_logits, t_legal)
                    r["t_probs_np"] = t_probs.cpu().numpy()
                    r["t_val_np"] = t_val.cpu().numpy()
                    r["t_pwin_np"] = torch.sigmoid(t_pwin_logit).cpu().numpy()
        else:
            for r in char_recs:
                r["t_probs_np"] = None
                r["t_val_np"] = None
                r["t_pwin_np"] = None
        prof_dst["tea"] += time.perf_counter() - t0_t

        # 2) Combined multi-char student rollout forward with SpireNet exploration_by_kind + combat_temperature
        t0_s = time.perf_counter()
        s_logits_all, _s_logp_all, s_val_all, s_pwin_all = _student_rollout_forward(
            all_stu_samples, compute_policy=True, compute_value=True
        )
        if not bool(torch.isfinite(s_val_all).all().item()):
            raise RuntimeError("Non-finite student value detected during rollout (crash detector)")

        ref_probs_rollout: torch.Tensor | None = None
        if exploration_tbl_t is not None and use_choice_uniform:
            legal_r = torch.isfinite(s_logits_all)
            keys_np = sample_choice_keys(
                all_stu_samples,
                choice_verb_slot,
                int(s_logits_all.shape[1]),
                exclude_discard_potion=exclude_discard_pot,
            )
            keys_t = torch.from_numpy(keys_np).to(device=dev, dtype=torch.long)
            ref_probs_rollout = choice_uniform_probs(legal_r, keys_t)

        beh_out = sample_behavior_actions(
            s_logits_all,
            np.asarray(all_kinds, dtype=np.int64),
            np.asarray(all_in_combat, dtype=np.bool_),
            combat_temperature=combat_temp,
            exploration_tbl=exploration_tbl_t,
            reference_probs=ref_probs_rollout,
            greedy=False,
        )
        acts_np = beh_out.actions.cpu().numpy()
        old_logp_np = beh_out.old_logp.cpu().numpy()
        beh_temp_np = beh_out.beh_temp.cpu().numpy()
        beh_maxp_np = beh_out.beh_max_prob.cpu().numpy()
        s_val_np = s_val_all.cpu().numpy()
        s_pwin_np = s_pwin_all.cpu().numpy()
        prof_dst["stu"] += time.perf_counter() - t0_s

        # 3) Record pending steps & dispatch STEP immediately (passing current policy_version for seed_replay expiry)
        for r in char_recs:
            ch = r["ch"]
            actions_by_wid: dict[int, list[tuple[int, int]]] = {wid: [] for wid, _ in pool.conns_by_char[ch]}
            lo = r["stu_lo"]
            t_probs_np = r["t_probs_np"]
            t_val_np = r["t_val_np"]
            t_pwin_np = r["t_pwin_np"]
            for j, it in enumerate(r["obs"]):
                gi = lo + j
                act = int(acts_np[gi])
                n_a = int(it["n_actions"])
                key = (int(it["wid"]), int(it["slot_id"]))
                rollout_buf.record_step(
                    key,
                    int(it["ep_seq"]),
                    PendingStep(
                        sample=it["ss"],
                        char=ch,
                        is_combat=bool(it["is_combat"]),
                        n_actions=n_a,
                        action=act,
                        old_logp=float(old_logp_np[gi]),
                        value=float(s_val_np[gi]),
                        pwin_logit=float(s_pwin_np[gi]),
                        teacher_probs=(t_probs_np[j, :n_a].copy() if t_probs_np is not None else None),
                        teacher_value=(float(t_val_np[j]) if t_val_np is not None else 0.0),
                        teacher_pwin=(float(t_pwin_np[j]) if t_pwin_np is not None else 0.5),
                        facts=it["facts"],
                        kind=int(all_kinds[gi]),
                        beh_temp=float(beh_temp_np[gi]),
                        beh_max_prob=float(beh_maxp_np[gi]),
                    ),
                )
                actions_by_wid[int(it["wid"])].append((int(it["slot_id"]), act))
            pool.send_char(ch, actions_by_wid, policy_version=step)

        # 4) Receive next OBS + term_events & finalize completed episodes
        t0_r = time.perf_counter()
        finalized: list[FinalizedTransition] = []
        for r in char_recs:
            ch = r["ch"]
            obs_next, term_evs, cnt, lparts_next = pool.recv_char(ch)
            pending_obs[ch] = obs_next
            pending_legal_parts[ch] = lparts_next
            for k in ("emitted", "auto_skipped", "forced_skipped", "cb_hits"):
                ep_stats[k] += int(cnt[k])
            if term_evs:
                _record_term_stats(term_evs)
                for ev in term_evs:
                    key = (int(ev["wid"]), int(ev["slot_id"]))
                    fin = rollout_buf.finish_episode(
                        key,
                        int(ev["ep_seq"]),
                        ev["term_facts"],
                        prog_scale=prog_scale,
                        mode=mode,
                    )
                    if fin:
                        finalized.extend(fin)
        prof_dst["recv"] += time.perf_counter() - t0_r
        return finalized

    def _finalize_window_ongoing(mode: str, prog_scale: float, prof_dst: dict[str, float]) -> list[FinalizedTransition]:
        t0_g = time.perf_counter()
        active_keys = rollout_buf.active_keys()
        if not active_keys:
            return []
        obs_by_key: dict[tuple[int, int], dict[str, Any]] = {}
        for ch in chars:
            for it in pending_obs[ch]:
                obs_by_key[(int(it["wid"]), int(it["slot_id"]))] = it

        boot_keys: list[tuple[int, int]] = []
        boot_samples: list[Sample] = []
        next_facts_by_key: dict[tuple[int, int], tuple[int, Facts]] = {}
        for k in active_keys:
            it = obs_by_key.get(k)
            if it is None:
                continue
            ep_a = rollout_buf.active_ep_seq(k)
            if ep_a is not None and int(it["ep_seq"]) == ep_a:
                boot_keys.append(k)
                boot_samples.append(it["ss"])
                next_facts_by_key[k] = (int(it["ep_seq"]), it["facts"])

        next_val_by_key: dict[tuple[int, int], float] = {}
        if boot_samples:
            chunk = max(64, int(args.micro_bs))
            vals_list: list[np.ndarray] = []
            for i in range(0, len(boot_samples), chunk):
                _, _, v_b, _ = _student_rollout_forward(
                    boot_samples[i : i + chunk], compute_policy=False, compute_value=True
                )
                vals_list.append(v_b.cpu().numpy())
            v_all = np.concatenate(vals_list, axis=0)
            for idx, k in enumerate(boot_keys):
                next_val_by_key[k] = float(v_all[idx])

        fin = rollout_buf.finalize_ongoing_window(
            next_facts_by_key,
            next_val_by_key,
            prog_scale=prog_scale,
            mode=mode,
        )
        prof_dst["gae"] += time.perf_counter() - t0_g
        return fin

    def _pick_wave_chars(window_counts: dict[str, int], target_window: int) -> list[str]:
        want_k = min(len(chars), rollout_char_group)
        ordered = sorted(
            chars,
            key=lambda c: float(window_counts[c]) / max(1.0, char_weights[c] * float(target_window)),
        )
        return ordered[:want_k]

    def _eval_c0_val(val_items: list[FinalizedTransition]) -> tuple[float, float, float, float]:
        if not val_items:
            return 0.0, 0.5, 0.0, 0.0
        was_training = wrapper.training
        wrapper.eval()
        preds_v: list[np.ndarray] = []
        preds_p: list[np.ndarray] = []
        trues_v = np.asarray([x.ret for x in val_items], dtype=np.float32)
        trues_w = np.asarray([x.win_target for x in val_items], dtype=np.float32)
        has_w = np.asarray([x.has_win_target for x in val_items], dtype=np.bool_)
        chunk = max(64, int(args.micro_bs))
        with torch.inference_mode():
            for i in range(0, len(val_items), chunk):
                sub = val_items[i : i + chunk]
                _, _, v_p, pw_l = _student_rollout_forward([x.sample for x in sub], compute_policy=False, compute_value=True)
                preds_v.append(v_p.cpu().numpy())
                preds_p.append(torch.sigmoid(pw_l).cpu().numpy())
        wrapper.train(was_training)
        vp = np.concatenate(preds_v, axis=0)
        pp = np.concatenate(preds_p, axis=0)
        ev = compute_explained_variance(trues_v, vp)
        auroc = compute_auroc(trues_w[has_w], pp[has_w]) if int(has_w.sum()) >= 2 else 0.5
        v_mae = float(np.mean(np.abs(trues_v - vp)))
        p_brier = float(np.mean((trues_w[has_w] - pp[has_w]) ** 2)) if int(has_w.sum()) >= 1 else 0.0
        return ev, auroc, v_mae, p_brier

    exit_code = 0
    try:
        with log_path.open("a", encoding="utf-8") as log_fh:
            # =====================================================================
            # PHASE C0: Value Head (HL-Gauss 51-bin / Scalar) & Aux Warm Start
            # =====================================================================
            if args.phase in ("value_warmup", "both") and not c0_done:
                wrapper.set_freeze_mode("c0_value_only")
                opt_c0 = build_c0_optimizer(
                    wrapper,
                    lr_val=float(args.c0_lr),
                    critic_backbone_lr_scale=float(args.critic_backbone_lr_scale),
                )
                if resumed_phase == "c0" and resumed_opt_state is not None:
                    try:
                        opt_c0.load_state_dict(resumed_opt_state)
                    except Exception as exc:
                        print(f"[stage-c] WARN: C0 opt reload skipped ({exc})", flush=True)
                ps = wrapper.param_groups_summary()
                c0_tea_w = float(args.c0_teacher_weight) if use_teachers else 0.0
                c0_real_w = 1.0 - c0_tea_w
                print(
                    f"[stage-c] === START PHASE C0 (Value Warm-Start) === "
                    f"trainable={ps['trainable']:,}/{ps['total']:,} "
                    f"(head={ps['critic_head_trainable']:,}, critic_bb={ps['critic_backbone_trainable']:,}) "
                    f"vbins={wrapper.value_bins} real_w={c0_real_w:.2f} tea_w={c0_tea_w:.2f} "
                    f"target={args.c0_target_samples:,} gates=(EV>{args.c0_ev_gate}, AUROC>{args.c0_auroc_gate})",
                    flush=True,
                )

                c0_train_buf: list[FinalizedTransition] = []
                c0_val_buf: list[FinalizedTransition] = []
                c0_val_cap = 16_384
                c0_ep_counter = 0
                c0_prof = {"tea": 0.0, "stu": 0.0, "recv": 0.0, "gae": 0.0, "fwd_bwd": 0.0, "opt": 0.0}
                c0_win_counts = {c: 0 for c in chars}
                c0_batch_sz = int(args.c0_batch_size)
                c0_target = int(args.c0_target_samples)
                c0_max_samples = max(c0_target, int(args.c0_max_samples))
                vnorm_initialized = (
                    wrapper.value_norm is not None and float(wrapper.value_norm.debiasing_term.item()) > 1e-4
                )

                while not stop_requested:
                    if int(args.c0_max_steps) > 0 and c0_step >= int(args.c0_max_steps):
                        break
                    if c0_urows >= c0_max_samples:
                        break
                    if c0_urows >= c0_target and c0_gate_passed:
                        break

                    # Collect completed episodes until train_buf >= c0_batch_sz (full-episode MC returns)
                    while len(c0_train_buf) < c0_batch_sz and not stop_requested:
                        sel = _pick_wave_chars(c0_win_counts, c0_batch_sz)
                        fin = _collect_wave(sel, mode="c0", prog_scale=1.0, prof_dst=c0_prof)
                        for ch in sel:
                            c0_win_counts[ch] += len(pending_obs[ch])
                        if fin:
                            c0_ep_counter += 1
                            # Deterministic 10% episode-level holdout for EV / AUROC validation
                            if (c0_ep_counter % 10 == 0) and len(c0_train_buf) > 0:
                                c0_val_buf.extend(fin)
                                if len(c0_val_buf) > c0_val_cap:
                                    c0_val_buf = c0_val_buf[-c0_val_cap:]
                            else:
                                c0_train_buf.extend(fin)
                        if args.c0_bootstrap_incomplete and rollout_buf.active_step_count() >= c0_batch_sz:
                            boot_fin = _finalize_window_ongoing("c0_bootstrap", 1.0, c0_prof)
                            if boot_fin:
                                split_i = max(1, int(0.85 * len(boot_fin)))
                                c0_train_buf.extend(boot_fin[:split_i])
                                c0_val_buf.extend(boot_fin[split_i:])

                    if not c0_train_buf or stop_requested:
                        break

                    batch_c0 = c0_train_buf[:c0_batch_sz]
                    c0_train_buf = c0_train_buf[c0_batch_sz:]
                    n_c0 = len(batch_c0)
                    c0_urows += n_c0

                    # Lesson #2: initialize ValueNorm from real episode returns when using scalar critic
                    if wrapper.value_norm is not None:
                        rets_c0_np = np.asarray([x.ret for x in batch_c0], dtype=np.float64)
                        if not vnorm_initialized:
                            wrapper.value_norm.init_from_returns(rets_c0_np)
                            if ema_wrapper.value_norm is not None:
                                ema_wrapper.value_norm.init_from_returns(rets_c0_np)
                            vnorm_initialized = True
                        else:
                            wrapper.value_norm.update(torch.from_numpy(rets_c0_np).to(dev))
                            if ema_wrapper.value_norm is not None:
                                ema_wrapper.value_norm.load_state_dict(wrapper.value_norm.state_dict())

                    wrapper.train()
                    t0_fb = time.perf_counter()
                    loss_sum = 0.0
                    v_real_sum = 0.0
                    v_tea_sum = 0.0
                    n_mb_tot = 0
                    eff_mbs = max(1, min(int(args.micro_bs), n_c0))
                    floors_scale = max(1.0, float(args.floors_scale))
                    for _ep in range(max(1, int(args.c0_epochs_per_batch))):
                        perm = rng.permutation(n_c0)
                        for mb_lo in range(0, n_c0, int(args.minibatch_size)):
                            mb_idx = perm[mb_lo : mb_lo + int(args.minibatch_size)]
                            if mb_idx.size == 0:
                                continue
                            opt_c0.zero_grad(set_to_none=True)
                            mb_n = int(mb_idx.size)
                            mb_loss_acc = 0.0
                            for mi in range(0, mb_n, eff_mbs):
                                sub_idx = mb_idx[mi : mi + eff_mbs]
                                sub = [batch_c0[int(k)] for k in sub_idx]
                                B_m = len(sub)
                                sb = s_tok.collate([x.sample for x in sub], pin_memory=use_cuda)
                                sb_d = batch_to_device(sb, dev, non_blocking=use_cuda)
                                meta_m = None
                                if use_packed:
                                    _B, T_m = sb["tok_mask"].shape
                                    A_m = sb["act_mask"].shape[1]
                                    meta_m = precompute_packed_meta(
                                        [x.sample for x in sub],
                                        T_m,
                                        A_m,
                                        g_in_combat_slot=wrapper.student._g_in_combat,
                                        promote_powers=wrapper.student.cfg.promote_powers,
                                        pin_memory=use_cuda,
                                    ).to(dev)
                                out = wrapper(
                                    sb_d,
                                    meta=meta_m,
                                    use_packed=use_packed,
                                    bf16=use_bf16,
                                    apply_cycle_ban=True,
                                    compute_policy=False,
                                    compute_value=True,
                                    detach_trunk_for_value=True,
                                )
                                ret_t = torch.tensor([x.ret for x in sub], dtype=torch.float32, device=dev)
                                win_t = torch.tensor([max(0.0, x.win_target) for x in sub], dtype=torch.float32, device=dev)
                                has_w_t = torch.tensor([x.has_win_target for x in sub], dtype=torch.bool, device=dev)
                                fl_t = torch.tensor([x.floors_left / floors_scale for x in sub], dtype=torch.float32, device=dev)
                                hp_t = torch.tensor([x.hp_post for x in sub], dtype=torch.float32, device=dev)
                                hp_m_t = torch.tensor([x.hp_mask for x in sub], dtype=torch.bool, device=dev)

                                if wrapper.value_bins > 0 and out.value_logits is not None:
                                    l_v_real = compute_hlgauss_value_loss(
                                        out.value_logits,
                                        ret_t,
                                        wrapper.val_edges,
                                        vmin=wrapper.value_vmin,
                                        vmax=wrapper.value_vmax,
                                        sigma=wrapper.value_sigma,
                                    )
                                elif wrapper.value_norm is not None:
                                    l_v_real = F.smooth_l1_loss(out.value, wrapper.value_norm.normalize(ret_t))
                                else:
                                    l_v_real = F.smooth_l1_loss(out.value, ret_t)

                                if bool(has_w_t.any().item()):
                                    l_p_real = F.binary_cross_entropy_with_logits(out.pwin_logit[has_w_t], win_t[has_w_t])
                                else:
                                    l_p_real = out.value.new_zeros(())

                                aux_extra = out.value.new_zeros(())
                                if float(args.aux_floors_coef) > 0.0 and out.floors_pred is not None and bool(has_w_t.any().item()):
                                    aux_extra = aux_extra + float(args.aux_floors_coef) * F.mse_loss(
                                        out.floors_pred[has_w_t], fl_t[has_w_t]
                                    )
                                if float(args.aux_hp_coef) > 0.0 and out.hp_pred is not None and bool(hp_m_t.any().item()):
                                    aux_extra = aux_extra + float(args.aux_hp_coef) * F.mse_loss(
                                        out.hp_pred[hp_m_t], hp_t[hp_m_t]
                                    )

                                if c0_tea_w > 0.0:
                                    tv_t = torch.tensor([x.teacher_value for x in sub], dtype=torch.float32, device=dev)
                                    tp_t = torch.tensor([x.teacher_pwin for x in sub], dtype=torch.float32, device=dev).clamp(1e-5, 1.0 - 1e-5)
                                    if wrapper.value_bins > 0 and out.value_logits is not None:
                                        l_v_tea = compute_hlgauss_value_loss(
                                            out.value_logits,
                                            tv_t,
                                            wrapper.val_edges,
                                            vmin=wrapper.value_vmin,
                                            vmax=wrapper.value_vmax,
                                            sigma=wrapper.value_sigma,
                                        )
                                    elif wrapper.value_norm is not None:
                                        l_v_tea = F.smooth_l1_loss(out.value, wrapper.value_norm.normalize(tv_t))
                                    else:
                                        l_v_tea = F.smooth_l1_loss(out.value, tv_t)
                                    l_p_tea = F.binary_cross_entropy_with_logits(out.pwin_logit, tp_t)
                                    loss_m = c0_real_w * (l_v_real + l_p_real) + c0_tea_w * (l_v_tea + l_p_tea) + aux_extra
                                else:
                                    l_v_tea = out.value.new_zeros(())
                                    loss_m = l_v_real + l_p_real + aux_extra

                                if not bool(torch.isfinite(loss_m).item()):
                                    raise RuntimeError(f"Non-finite Phase C0 loss at c0_step={c0_step}: {loss_m.item()}")
                                scale = float(B_m) / float(mb_n)
                                (loss_m * scale).backward()
                                mb_loss_acc += float(loss_m.item()) * scale
                                v_real_sum += float(l_v_real.item()) * scale
                                v_tea_sum += float(l_v_tea.item()) * scale

                            gn = float(
                                nn.utils.clip_grad_norm_(
                                    [p for p in wrapper.parameters() if p.requires_grad and p.grad is not None],
                                    max_norm=float(args.max_grad_norm),
                                ).item()
                            )
                            if not math.isfinite(gn):
                                raise RuntimeError(f"Non-finite Phase C0 grad norm at c0_step={c0_step}")
                            opt_c0.step()
                            ema_update_foreach(ema_wrapper, wrapper, float(args.ema_decay), trainable_only=True)
                            loss_sum += mb_loss_acc
                            n_mb_tot += 1
                    c0_prof["fwd_bwd"] += time.perf_counter() - t0_fb
                    c0_step += 1

                    c0_ev, c0_auroc, c0_mae, c0_brier = _eval_c0_val(c0_val_buf)
                    c0_gate_passed = (
                        c0_urows >= int(args.c0_min_samples)
                        and c0_ev >= float(args.c0_ev_gate)
                        and c0_auroc >= float(args.c0_auroc_gate)
                    )
                    wall_s = time.time() - t0
                    rec = {
                        "phase": "c0",
                        "c0_step": c0_step,
                        "c0_urows": c0_urows,
                        "loss": round(loss_sum / max(1, n_mb_tot), 5),
                        "v_real_loss": round(v_real_sum / max(1, n_mb_tot), 5),
                        "v_tea_loss": round(v_tea_sum / max(1, n_mb_tot), 5),
                        "val_n": len(c0_val_buf),
                        "val_ev": round(c0_ev, 4),
                        "val_auroc": round(c0_auroc, 4),
                        "val_mae": round(c0_mae, 4),
                        "val_brier": round(c0_brier, 4),
                        "gate_passed": c0_gate_passed,
                        "ups": round(c0_urows / max(1e-3, wall_s), 1),
                        "wall_s": round(wall_s, 1),
                    }
                    log_fh.write(json.dumps(rec) + "\n")
                    log_fh.flush()
                    print(
                        f"[stage-c:C0] step={c0_step} c0_urows={c0_urows:,}/{c0_target:,} ({rec['ups']:.1f} u/s) "
                        f"loss={rec['loss']:.4f} val_n={len(c0_val_buf)} EV={c0_ev:.3f} (>{args.c0_ev_gate}) "
                        f"AUROC={c0_auroc:.3f} (>{args.c0_auroc_gate}) gate={c0_gate_passed}",
                        flush=True,
                    )

                    if args.save_every_sec > 0 and (time.time() - last_resume_save_t) >= float(args.save_every_sec):
                        _save_resume(resume_state_path, "c0", opt_c0)

                    if c0_gate_passed and c0_urows >= c0_target:
                        break

                if not stop_requested:
                    c0_done = True
                    c0_ckpt = ckpt_dir / "spire_student_ema_c0_warmstart_bf16.pt"
                    save_rl_ema_ckpt(
                        c0_ckpt,
                        ema_wrapper,
                        s_tok,
                        {
                            "phase": "c0",
                            "c0_urows": c0_urows,
                            "c0_ev": round(c0_ev, 4),
                            "c0_auroc": round(c0_auroc, 4),
                            "c0_gate_passed": c0_gate_passed,
                            "value_bins": wrapper.value_bins,
                            "critic_mode": wrapper.critic_mode,
                            "critic_unfreeze_top_k": wrapper.critic_unfreeze_top_k,
                        },
                        bf16_weights=True,
                    )
                    best_ckpt_path = str(c0_ckpt)
                    _save_resume(prev_good_default, "c1", None)
                    prev_good_resume_path = str(prev_good_default)
                    _save_resume(resume_state_path, "c1", None)
                    (out_dir / "c0_summary.json").write_text(
                        json.dumps(
                            {
                                "c0_urows": c0_urows,
                                "c0_step": c0_step,
                                "val_ev": round(c0_ev, 4),
                                "val_auroc": round(c0_auroc, 4),
                                "ev_gate": float(args.c0_ev_gate),
                                "auroc_gate": float(args.c0_auroc_gate),
                                "gate_passed": c0_gate_passed,
                                "value_bins": wrapper.value_bins,
                                "ckpt": str(c0_ckpt),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(
                        f"[stage-c:C0] DONE c0_urows={c0_urows:,} EV={c0_ev:.3f} AUROC={c0_auroc:.3f} "
                        f"gate_passed={c0_gate_passed} saved={c0_ckpt}",
                        flush=True,
                    )
                    rollout_buf.clear_active()

            # =====================================================================
            # PHASE C1: SpireNet-Grade Online PPO-Clip + macro_micro GAE + HL-Gauss
            # =====================================================================
            if args.phase in ("ppo", "both") and not stop_requested:
                wrapper.set_freeze_mode("c1_full_ppo")
                opt_c1 = build_c1_optimizer(
                    wrapper,
                    lr_pol=float(args.lr),
                    lr_val=float(args.lr_v),
                    weight_decay=float(args.weight_decay),
                    critic_backbone_lr_scale=float(args.critic_backbone_lr_scale),
                )
                if resumed_phase == "c1" and resumed_opt_state is not None:
                    try:
                        opt_c1.load_state_dict(resumed_opt_state)
                    except Exception as exc:
                        print(f"[stage-c] WARN: C1 opt reload skipped ({exc}); using fresh AdamW.", flush=True)

                if not prev_good_resume_path:
                    _save_resume(prev_good_default, "c1", opt_c1)
                    prev_good_resume_path = str(prev_good_default)

                rollout_bs = int(args.rollout_batch_size)
                minibatch_sz = int(args.minibatch_size)
                micro_bs = int(args.micro_bs)
                ppo_epochs = int(args.ppo_epochs)
                target_samples = int(args.target_samples)
                mbs_per_rollout = max(1, (rollout_bs + minibatch_sz - 1) // minibatch_sz)
                est_total_opt_steps = max(1, int(math.ceil(target_samples / max(1, rollout_bs))) * ppo_epochs * mbs_per_rollout)
                floors_scale = max(1.0, float(args.floors_scale))

                def _apply_c1_lrs(cur_opt_step: int) -> tuple[float, float]:
                    lr_p = cosine_lr(cur_opt_step, est_total_opt_steps, int(args.warmup_steps), float(args.lr), float(args.lr_min)) * lr_mult
                    lr_v = cosine_lr(cur_opt_step, est_total_opt_steps, int(args.warmup_steps), float(args.lr_v), float(args.lr_v_min)) * lr_mult
                    lr_cb = lr_v * max(0.0, float(args.critic_backbone_lr_scale))
                    for g in opt_c1.param_groups:
                        gn = g.get("name")
                        if gn == "value":
                            g["lr"] = lr_v
                        elif gn == "critic_backbone":
                            g["lr"] = lr_cb
                        else:
                            g["lr"] = lr_p
                    return lr_p, lr_v

                ps_c1 = wrapper.param_groups_summary()
                print(
                    f"[stage-c] === START PHASE C1 (SpireNet PPO) === target={target_samples:,} "
                    f"rollout_bs={rollout_bs:,} mb={minibatch_sz:,} micro_bs={micro_bs} epochs={ppo_epochs} "
                    f"r_gamma={args.reward_gamma} gae={args.gae_mode}(g={args.gae_gamma},lam={args.gae_lam_macro}/{args.gae_lam_micro},stitch={not args.no_stitch_segments}) "
                    f"shaping_fade={args.shaping_fade_updates}->{args.shaping_end_scale} "
                    f"vbins={wrapper.value_bins} critic={wrapper.critic_mode}(k={wrapper.critic_unfreeze_top_k},bb={ps_c1['critic_backbone_trainable']:,}) "
                    f"combat_T={combat_temp} explore={exploration_pairs} "
                    f"conf=({args.confident_tau},{args.confident_keep},{args.confident_unbiased_mode}) "
                    f"hard_case={args.hard_case_mode}({args.hard_case_p}) teacher_kl={use_teachers}",
                    flush=True,
                )

                prof = {"tea": 0.0, "stu": 0.0, "recv": 0.0, "gae": 0.0, "fwd_bwd": 0.0, "opt": 0.0}
                t_c1_start = time.time()
                urows_c1_start = urows
                steps_this_run = 0

                while urows < target_samples and not stop_requested:
                    if int(args.max_steps) > 0 and steps_this_run >= int(args.max_steps):
                        break

                    # Item 1: SpireNet shaping fade (floor/elite/boss -> shaping_end_scale over shaping_fade_updates)
                    if int(args.shaping_fade_updates) > 0:
                        prog_scale = shaping_scale_at(
                            step,
                            fade_updates=int(args.shaping_fade_updates),
                            end_scale=float(args.shaping_end_scale),
                            start_update=shaping_start_update,
                        )
                    else:
                        prog_scale = 1.0
                    ent_coef = entropy_coef_schedule(
                        urows, target_samples, start=float(args.ent_coef_start), end=float(args.ent_coef_end)
                    )
                    beta_now = beta_sched.beta_dict(urows, chars)

                    # 1) Collect one on-policy rollout window of `rollout_bs` frames
                    ready_trans: list[FinalizedTransition] = []
                    win_counts = {c: 0 for c in chars}
                    while (len(ready_trans) + rollout_buf.active_step_count()) < rollout_bs and not stop_requested:
                        sel = _pick_wave_chars(win_counts, rollout_bs)
                        fin = _collect_wave(sel, mode="c1", prog_scale=prog_scale, prof_dst=prof)
                        for ch in sel:
                            win_counts[ch] += len(pending_obs[ch])
                        if fin:
                            ready_trans.extend(fin)

                    if stop_requested:
                        break

                    # Finalize all ongoing slots with exact next_facts + V(s_next) bootstrap
                    ongoing_fin = _finalize_window_ongoing("c1", prog_scale, prof)
                    if ongoing_fin:
                        ready_trans.extend(ongoing_fin)

                    n_batch = len(ready_trans)
                    if n_batch == 0:
                        continue

                    # Full-batch advantage normalization BEFORE confident subsampling (exact SpireNet learner.py)
                    adv_all = np.asarray([x.advantage for x in ready_trans], dtype=np.float32)
                    if adv_all.size > 1:
                        adv_all = (adv_all - float(adv_all.mean())) / (float(adv_all.std()) + 1e-8)

                    # Item 5: High-confidence decision subsampling (strategic kinds exempt) + unbiased IPW weights
                    sub_res = subsample_confident_rows(
                        kinds=np.asarray([x.kind for x in ready_trans], dtype=np.int64),
                        old_logp=np.asarray([x.old_logp for x in ready_trans], dtype=np.float32),
                        beh_max_prob=np.asarray([x.beh_max_prob for x in ready_trans], dtype=np.float32),
                        confident_tau=float(args.confident_tau),
                        confident_keep=float(args.confident_keep),
                        exempt_kinds=confident_exempt_kinds,
                        unbiased_mode=str(args.confident_unbiased_mode),  # type: ignore[arg-type]
                        seed=int(args.seed),
                        update_idx=step,
                    )
                    kept_idx = sub_res.kept_indices
                    pol_w_kept = sub_res.policy_weights
                    val_w_kept = sub_res.value_weights
                    n_kept = int(kept_idx.size)

                    # Optional scalar ValueNorm update on full rollout returns
                    if wrapper.value_norm is not None:
                        rets_all_t = torch.tensor([x.ret for x in ready_trans], dtype=torch.float32, device=dev)
                        wrapper.value_norm.update(rets_all_t)

                    # 2) PPO update (default 1 epoch, minibatch 8192)
                    wrapper.train()
                    t0_learn = time.perf_counter()
                    pol_loss_sum = 0.0
                    vf_loss_sum = 0.0
                    pwin_loss_sum = 0.0
                    floors_loss_sum = 0.0
                    hp_loss_sum = 0.0
                    rev_kl_sum = 0.0
                    ent_sum = 0.0
                    approx_kl_sum = 0.0
                    clip_frac_sum = 0.0
                    gnorm_sum = 0.0
                    n_mbs_done = 0
                    rows_learned = 0
                    early_stopped = False
                    rev_kl_by_char_sum = {c: 0.0 for c in chars}
                    rev_kl_by_char_cnt = {c: 0 for c in chars}

                    for ep_i in range(ppo_epochs):
                        perm_k = rng.permutation(n_kept)
                        for mb_lo in range(0, n_kept, minibatch_sz):
                            mb_kpos = perm_k[mb_lo : mb_lo + minibatch_sz]
                            mb_n = int(mb_kpos.size)
                            if mb_n < 1:
                                continue

                            lr_p_now, lr_v_now = _apply_c1_lrs(opt_step)
                            mb_pol_w_sum = float(pol_w_kept[mb_kpos].sum())
                            mb_val_w_sum = float(val_w_kept[mb_kpos].sum())

                            opt_c1.zero_grad(set_to_none=True)
                            eff_mbs = max(1, min(micro_bs, mb_n))
                            mb_pol = 0.0
                            mb_vf = 0.0
                            mb_pw = 0.0
                            mb_fl = 0.0
                            mb_hp = 0.0
                            mb_rkl = 0.0
                            mb_ent = 0.0
                            mb_akl = 0.0
                            mb_cf = 0.0

                            for mi in range(0, mb_n, eff_mbs):
                                sub_kpos = mb_kpos[mi : mi + eff_mbs]
                                sub_orig_idx = kept_idx[sub_kpos]
                                sub = [ready_trans[int(k)] for k in sub_orig_idx]
                                B_m = len(sub)
                                sb = s_tok.collate([x.sample for x in sub], pin_memory=use_cuda)
                                sb_d = batch_to_device(sb, dev, non_blocking=use_cuda)
                                _B_s, T_m = sb["tok_mask"].shape
                                A_m = sb["act_mask"].shape[1]
                                meta_m = None
                                if use_packed:
                                    meta_m = precompute_packed_meta(
                                        [x.sample for x in sub],
                                        T_m,
                                        A_m,
                                        g_in_combat_slot=wrapper.student._g_in_combat,
                                        promote_powers=wrapper.student.cfg.promote_powers,
                                        pin_memory=use_cuda,
                                    ).to(dev)

                                act_t = torch.tensor([x.action for x in sub], dtype=torch.long, device=dev)
                                old_lp_t = torch.tensor([x.old_logp for x in sub], dtype=torch.float32, device=dev)
                                beh_temp_t = torch.tensor([x.beh_temp for x in sub], dtype=torch.float32, device=dev)
                                kinds_t = torch.tensor([x.kind for x in sub], dtype=torch.long, device=dev)
                                adv_t = torch.from_numpy(adv_all[sub_orig_idx]).to(dev, non_blocking=use_cuda)
                                ret_t = torch.tensor([x.ret for x in sub], dtype=torch.float32, device=dev)
                                win_t = torch.tensor([max(0.0, x.win_target) for x in sub], dtype=torch.float32, device=dev)
                                has_w_t = torch.tensor([x.has_win_target for x in sub], dtype=torch.bool, device=dev)
                                fl_t = torch.tensor([x.floors_left / floors_scale for x in sub], dtype=torch.float32, device=dev)
                                hp_t = torch.tensor([x.hp_post for x in sub], dtype=torch.float32, device=dev)
                                hp_m_t = torch.tensor([x.hp_mask for x in sub], dtype=torch.bool, device=dev)
                                pol_w_t = torch.from_numpy(pol_w_kept[sub_kpos]).to(dev, non_blocking=use_cuda)
                                val_w_t = torch.from_numpy(val_w_kept[sub_kpos]).to(dev, non_blocking=use_cuda)

                                legal_m = apply_cycle_ban_mask(sb_d["act_mask"], sb_d.get("history"))
                                out = wrapper(
                                    sb_d,
                                    meta=meta_m,
                                    use_packed=use_packed,
                                    bf16=use_bf16,
                                    apply_cycle_ban=True,
                                    compute_policy=True,
                                    compute_value=True,
                                    value_grad_scale=float(args.value_grad_scale),
                                    detach_trunk_for_value=bool(args.valve),
                                )

                                # Item 4: Exact learner behaviour log-prob correction using STORED per-step beh_temp & exploration_by_kind
                                eps_t = exploration_tbl_t[kinds_t] if exploration_tbl_t is not None else None
                                ref_probs_m: torch.Tensor | None = None
                                if eps_t is not None and use_choice_uniform:
                                    keys_m = batch_choice_keys(
                                        sb_d,
                                        choice_verb_slot,
                                        exclude_discard_potion=exclude_discard_pot,
                                    )
                                    ref_probs_m = choice_uniform_probs(legal_m, keys_m)
                                logp_beh_new = behavior_log_probs(out.logits, beh_temp_t, eps_t, ref_probs_m)
                                new_lp_act = logp_beh_new.gather(1, act_t.unsqueeze(1)).squeeze(1)

                                ppo_out = compute_ppo_clip_loss(
                                    new_lp_act,
                                    old_lp_t,
                                    adv_t,
                                    clip_eps=float(args.clip_eps),
                                    weights=pol_w_t,
                                )

                                # Optional Teacher Reverse-KL + Lesson #3 KL-subspace-safe entropy
                                kl_action_mask: torch.Tensor | None = None
                                if use_teachers:
                                    p_t_np = np.zeros((B_m, A_m), dtype=np.float32)
                                    has_t_row = np.zeros(B_m, dtype=np.bool_)
                                    for j, x in enumerate(sub):
                                        if x.teacher_probs is not None:
                                            n_a = min(len(x.teacher_probs), A_m)
                                            p_t_np[j, :n_a] = x.teacher_probs[:n_a]
                                            has_t_row[j] = True
                                    p_t_t = torch.from_numpy(p_t_np).to(dev, non_blocking=use_cuda)
                                    beta_t = torch.tensor(
                                        [beta_now[x.char] if has_t_row[j] else 0.0 for j, x in enumerate(sub)],
                                        dtype=torch.float32,
                                        device=dev,
                                    )
                                    rev_kl_vec = compute_reverse_kl(out.logp, p_t_t, legal_m)
                                    kl_loss = (beta_t * rev_kl_vec * pol_w_t).sum() / pol_w_t.sum().clamp_min(1e-8)
                                    if bool(args.entropy_kl_subspace_only):
                                        # Restrict entropy to actions with positive KL anchor support (Lesson #3)
                                        has_beta = (beta_t > 0.0)[:, None]
                                        kl_action_mask = torch.where(has_beta, p_t_t > 0.0, legal_m)
                                else:
                                    rev_kl_vec = out.value.new_zeros(B_m)
                                    kl_loss = out.value.new_zeros(())

                                ent_vec = compute_subspace_entropy(out.logits, legal_m, kl_action_mask)
                                if ent_kind_overrides:
                                    ec_vec = torch.tensor(
                                        [ent_kind_overrides.get(int(x.kind), float(ent_coef)) for x in sub],
                                        dtype=torch.float32,
                                        device=dev,
                                    )
                                    ent_loss = -(ec_vec * ent_vec * pol_w_t).sum() / pol_w_t.sum().clamp_min(1e-8)
                                else:
                                    ent_loss = -float(ent_coef) * (ent_vec * pol_w_t).sum() / pol_w_t.sum().clamp_min(1e-8)

                                # Item 3: HL-Gauss 51-bin value loss (or scalar SmoothL1 / ValueNorm) with unbiased val_w_t
                                if wrapper.value_bins > 0 and out.value_logits is not None:
                                    vf_loss = compute_hlgauss_value_loss(
                                        out.value_logits,
                                        ret_t,
                                        wrapper.val_edges,
                                        vmin=wrapper.value_vmin,
                                        vmax=wrapper.value_vmax,
                                        sigma=wrapper.value_sigma,
                                        weights=val_w_t,
                                    )
                                else:
                                    tgt_v = wrapper.value_norm.normalize(ret_t) if wrapper.value_norm is not None else ret_t
                                    vf_per = F.smooth_l1_loss(out.value, tgt_v, reduction="none")
                                    vf_loss = (vf_per * val_w_t).sum() / val_w_t.sum().clamp_min(1e-8)

                                if bool(has_w_t.any().item()) and float(args.pwin_coef) > 0.0:
                                    pw_per = F.binary_cross_entropy_with_logits(out.pwin_logit, win_t, reduction="none")
                                    pw_w = val_w_t * has_w_t.float()
                                    pwin_loss = (pw_per * pw_w).sum() / pw_w.sum().clamp_min(1e-8)
                                else:
                                    pwin_loss = out.value.new_zeros(())

                                if bool(has_w_t.any().item()) and float(args.aux_floors_coef) > 0.0 and out.floors_pred is not None:
                                    fl_per = (out.floors_pred - fl_t).square()
                                    fl_w = val_w_t * has_w_t.float()
                                    floors_loss = (fl_per * fl_w).sum() / fl_w.sum().clamp_min(1e-8)
                                else:
                                    floors_loss = out.value.new_zeros(())

                                if bool(hp_m_t.any().item()) and float(args.aux_hp_coef) > 0.0 and out.hp_pred is not None:
                                    hp_per = (out.hp_pred - hp_t).square()
                                    hp_w = val_w_t * hp_m_t.float()
                                    hp_loss = (hp_per * hp_w).sum() / hp_w.sum().clamp_min(1e-8)
                                else:
                                    hp_loss = out.value.new_zeros(())

                                pol_scale = float(pol_w_t.sum().item()) / max(1e-8, mb_pol_w_sum)
                                val_scale = float(val_w_t.sum().item()) / max(1e-8, mb_val_w_sum)
                                pol_part = ppo_out.policy_loss + kl_loss + ent_loss
                                val_part = (
                                    float(args.vf_coef) * vf_loss
                                    + float(args.pwin_coef) * pwin_loss
                                    + float(args.aux_floors_coef) * floors_loss
                                    + float(args.aux_hp_coef) * hp_loss
                                )
                                total_loss = pol_part * pol_scale + val_part * val_scale
                                if not bool(torch.isfinite(total_loss).item()):
                                    raise RuntimeError(
                                        f"Non-finite PPO loss at step={step} ep={ep_i}: total={total_loss.item()}"
                                    )
                                total_loss.backward()
                                rows_learned += B_m

                                mb_pol += float(ppo_out.policy_loss.item()) * pol_scale
                                mb_vf += float(vf_loss.item()) * val_scale
                                mb_pw += float(pwin_loss.item()) * val_scale
                                mb_fl += float(floors_loss.item()) * val_scale
                                mb_hp += float(hp_loss.item()) * val_scale
                                mb_rkl += float(((rev_kl_vec * pol_w_t).sum() / pol_w_t.sum().clamp_min(1e-8)).item()) * pol_scale
                                mb_ent += float(((ent_vec * pol_w_t).sum() / pol_w_t.sum().clamp_min(1e-8)).item()) * pol_scale
                                mb_akl += float(ppo_out.approx_kl.item()) * pol_scale
                                mb_cf += float(ppo_out.clip_frac.item()) * pol_scale
                                if use_teachers:
                                    rkl_np = rev_kl_vec.detach().cpu().numpy()
                                    for j, x in enumerate(sub):
                                        rev_kl_by_char_sum[x.char] += float(rkl_np[j])
                                        rev_kl_by_char_cnt[x.char] += 1

                            t0_opt = time.perf_counter()
                            gn = float(
                                nn.utils.clip_grad_norm_(
                                    [p for p in wrapper.parameters() if p.requires_grad and p.grad is not None],
                                    max_norm=float(args.max_grad_norm),
                                ).item()
                            )
                            if not math.isfinite(gn):
                                raise RuntimeError(f"Non-finite PPO grad norm at step={step} opt_step={opt_step}: {gn}")
                            opt_c1.step()
                            opt_step += 1
                            eff_ema_decay = (
                                min(float(args.ema_decay), float(1 + opt_step) / float(15 + opt_step))
                                if args.ema_warmup
                                else float(args.ema_decay)
                            )
                            ema_update_foreach(ema_wrapper, wrapper, eff_ema_decay, trainable_only=False)
                            if wrapper.value_norm is not None and ema_wrapper.value_norm is not None:
                                ema_wrapper.value_norm.load_state_dict(wrapper.value_norm.state_dict())
                            prof["opt"] += time.perf_counter() - t0_opt

                            pol_loss_sum += mb_pol
                            vf_loss_sum += mb_vf
                            pwin_loss_sum += mb_pw
                            floors_loss_sum += mb_fl
                            hp_loss_sum += mb_hp
                            rev_kl_sum += mb_rkl
                            ent_sum += mb_ent
                            approx_kl_sum += mb_akl
                            clip_frac_sum += mb_cf
                            gnorm_sum += gn
                            n_mbs_done += 1

                            # Adaptive KL guardrail
                            if mb_akl > float(args.kl_early_stop):
                                lr_mult = max(0.25, lr_mult * 0.5)
                                _apply_c1_lrs(opt_step)
                                print(
                                    f"[stage-c] KL_EARLY_STOP step={step+1} ep={ep_i}: approx_kl={mb_akl:.4f} > {args.kl_early_stop}; "
                                    f"skipping remaining minibatches/epochs and halving lr_mult -> {lr_mult:.3f}",
                                    flush=True,
                                )
                                early_stopped = True
                                break
                            elif mb_akl > float(args.kl_lr_target):
                                lr_mult = max(0.25, lr_mult * 0.85)
                                _apply_c1_lrs(opt_step)

                        if early_stopped:
                            break

                    learn_wall_s = max(1e-6, time.perf_counter() - t0_learn)
                    learn_rows_per_sec = float(rows_learned) / learn_wall_s
                    rollout_rows_per_sec = float(n_batch) / learn_wall_s
                    prof["fwd_bwd"] += learn_wall_s
                    step += 1
                    steps_this_run += 1
                    urows += n_batch

                    mean_akl = approx_kl_sum / max(1, n_mbs_done)
                    if (not early_stopped) and mean_akl < 0.5 * float(args.kl_lr_target) and lr_mult < 1.0:
                        lr_mult = min(1.0, lr_mult * 1.1)

                    if step % max(1, int(args.log_every)) == 0 or urows >= target_samples:
                        wall_c1 = max(1e-3, time.time() - t_c1_start)
                        ups = (urows - urows_c1_start) / wall_c1
                        vram_mb = int(torch.cuda.max_memory_allocated(dev) // (1024 * 1024)) if use_cuda else 0
                        ram_gb = get_host_ram_gb()
                        p_tot = max(1e-6, sum(prof.values()))
                        prof_pct = {k: round(100.0 * v / p_tot, 1) for k, v in prof.items()}

                        def _wr_map(bkey: str) -> dict[str, float]:
                            return {
                                c: round(ep_stats[bkey][c]["w"] / max(1, ep_stats[bkey][c]["n"]), 3)
                                for c in chars
                            }

                        norm_n = sum(ep_stats["by_char_normal"][c]["n"] for c in chars)
                        norm_w = sum(ep_stats["by_char_normal"][c]["w"] for c in chars)
                        rep_n = sum(ep_stats["by_char_replay"][c]["n"] for c in chars)
                        rep_w = sum(ep_stats["by_char_replay"][c]["w"] for c in chars)

                        char_rkl = {
                            c: round(rev_kl_by_char_sum[c] / max(1, rev_kl_by_char_cnt[c]), 4)
                            for c in chars
                        }
                        v_arr = np.asarray([x.value for x in ready_trans], dtype=np.float32)
                        r_arr = np.asarray([x.ret for x in ready_trans], dtype=np.float32)
                        ev_batch = compute_explained_variance(r_arr, v_arr)
                        lr_p_cur, lr_v_cur = _apply_c1_lrs(opt_step)
                        rec = {
                            "phase": "c1",
                            "step": step,
                            "opt_step": opt_step,
                            "urows": urows,
                            "batch_n": n_batch,
                            "kept_n": n_kept,
                            "conf_kept_frac": round(n_kept / max(1, n_batch), 4),
                            "ups": round(ups, 1),
                            "learn_rows_per_sec": round(learn_rows_per_sec, 1),
                            "rollout_rows_per_sec": round(rollout_rows_per_sec, 1),
                            "learn_wall_s": round(learn_wall_s, 3),
                            "pol_loss": round(pol_loss_sum / max(1, n_mbs_done), 5),
                            "vf_loss": round(vf_loss_sum / max(1, n_mbs_done), 5),
                            "pwin_loss": round(pwin_loss_sum / max(1, n_mbs_done), 5),
                            "floors_loss": round(floors_loss_sum / max(1, n_mbs_done), 5),
                            "hp_loss": round(hp_loss_sum / max(1, n_mbs_done), 5),
                            "rev_kl": round(rev_kl_sum / max(1, n_mbs_done), 5),
                            "rev_kl_by_char": char_rkl,
                            "entropy": round(ent_sum / max(1, n_mbs_done), 4),
                            "approx_kl": round(mean_akl, 5),
                            "clip_frac": round(clip_frac_sum / max(1, n_mbs_done), 4),
                            "ev_batch": round(ev_batch, 4),
                            "grad_norm": round(gnorm_sum / max(1, n_mbs_done), 4),
                            "early_stopped": early_stopped,
                            "lr_pol": float(f"{lr_p_cur:.3e}"),
                            "lr_val": float(f"{lr_v_cur:.3e}"),
                            "lr_mult": round(lr_mult, 4),
                            "prog_scale": round(prog_scale, 4),
                            "ent_coef": round(ent_coef, 5),
                            "betas": {c: round(beta_now[c], 5) for c in chars} if use_teachers else {},
                            "char_wr": _wr_map("by_char"),
                            "char_wr_normal": _wr_map("by_char_normal"),
                            "char_wr_replay": _wr_map("by_char_replay"),
                            "normal_ep_n": norm_n,
                            "normal_wr": round(norm_w / max(1, norm_n), 4) if norm_n > 0 else None,
                            "replay_ep_n": rep_n,
                            "replay_wr": round(rep_w / max(1, rep_n), 4) if rep_n > 0 else None,
                            "hc_totals": dict(pool.hc_totals),
                            "ep_n": sum(ep_stats["by_char"][c]["n"] for c in chars),
                            "vram_mb": vram_mb,
                            "ram_gb": ram_gb,
                            "wall_s": round(time.time() - t0, 1),
                            "prof_pct": prof_pct,
                        }
                        log_fh.write(json.dumps(rec) + "\n")
                        log_fh.flush()
                        print(
                            f"[stage-c:C1] step={step} urows={urows:,}/{target_samples:,} ({ups:.1f} u/s, "
                            f"learn={learn_rows_per_sec:.1f} rows/s, kept={n_kept}/{n_batch}) "
                            f"pol={rec['pol_loss']:.4f} vf={rec['vf_loss']:.4f} rkl={rec['rev_kl']:.4f} "
                            f"ent={rec['entropy']:.3f} akl={rec['approx_kl']:.4f} cf={100*rec['clip_frac']:.1f}% "
                            f"ev={ev_batch:.3f} gn={rec['grad_norm']:.2f} ps={prog_scale:.3f} "
                            f"wr_norm={rec['normal_wr']}(n={norm_n}) wr_rep={rec['replay_wr']}(n={rep_n}) "
                            f"lr_p={lr_p_cur:.2e} m={lr_mult:.2f}",
                            flush=True,
                        )

                    # Periodic resumable checkpoint
                    if args.save_every_sec > 0 and (time.time() - last_resume_save_t) >= float(args.save_every_sec):
                        _save_resume(resume_state_path, "c1", opt_c1)

                    # Milestone checkpoint + optional paired eval & regression guard
                    if urows >= next_ms:
                        ms_m = round(urows / 1e6, 2)
                        tag_m = f"{urows / 1e6:.1f}M"
                        ms_ckpt = ckpt_dir / f"spire_student_ema_{tag_m}_bf16.pt"
                        save_rl_ema_ckpt(
                            ms_ckpt,
                            ema_wrapper,
                            s_tok,
                            {
                                "phase": "c1",
                                "step": step,
                                "urows": urows,
                                "beta_mult": dict(beta_sched.mult),
                                "rollback_count": rollback_count,
                                "value_bins": wrapper.value_bins,
                                "critic_mode": wrapper.critic_mode,
                            },
                            bf16_weights=True,
                        )
                        _save_resume(resume_state_path, "c1", opt_c1)

                        if args.milestone_eval:
                            base_p = Path(args.baseline_eval_json) if args.baseline_eval_json else None
                            gate = run_paired_milestone_eval(
                                ckpt=ms_ckpt,
                                eval_dir=eval_dir,
                                tag=f"ms_{tag_m}",
                                milestone_m=ms_m,
                                baseline_json=base_p,
                                peak_by_char=peak_eval_by_char,
                                teacher_dir=teacher_dir,
                                vocab_dir=vocab_dir,
                                panel_dir=Path(args.panel_dir),
                                host_cmd=str(args.host_cmd),
                                chars=chars,
                                n_seeds=int(args.eval_n_seeds),
                                seed_offset=int(args.eval_seed_offset),
                                envs_per_char=int(args.eval_envs_per_char),
                                device=str(args.device),
                                bf16=use_bf16,
                                check_midpoint=(not midpoint_checked),
                                midpoint_m=float(args.midpoint_gate_m),
                                mcnemar_alpha=float(args.mcnemar_alpha),
                            )
                            if gate.get("midpoint_gate", {}).get("checked"):
                                midpoint_checked = True
                            action = gate["action"]
                            print(
                                f"[stage-c] MILESTONE {tag_m} GATE: action={action} "
                                f"flagged={gate['flagged_chars']} all_goals_met={gate['all_goals_met']}",
                                flush=True,
                            )
                            if action == "PASS":
                                peak_eval_by_char = dict(gate["updated_peaks"])
                                best_ckpt_path = str(ms_ckpt)
                                _save_resume(prev_good_default, "c1", opt_c1)
                                prev_good_resume_path = str(prev_good_default)
                            elif action == "ROLLBACK":
                                rollback_count += 1
                                for ch_f in gate["flagged_chars"]:
                                    new_m = beta_sched.scale_char(ch_f, factor=1.5)
                                    print(
                                        f"[stage-c] REGRESSION ROLLBACK #{rollback_count}: "
                                        f"scaled beta_mult[{ch_f}] -> {new_m:.3f} (x1.5)",
                                        flush=True,
                                    )
                                if prev_good_resume_path and Path(prev_good_resume_path).is_file():
                                    rb_ck = torch.load(prev_good_resume_path, map_location="cpu", weights_only=False)
                                    wrapper.student.load_state_dict(rb_ck["student"], strict=True)
                                    ema_wrapper.student.load_state_dict(rb_ck["ema_student"], strict=True)
                                    if isinstance(rb_ck.get("rl_heads"), dict):
                                        wrapper.load_rl_heads_state_dict(rb_ck["rl_heads"])
                                    elif "pwin_head" in rb_ck:
                                        wrapper.pwin_head.load_state_dict(rb_ck["pwin_head"], strict=True)
                                    if isinstance(rb_ck.get("ema_rl_heads"), dict):
                                        ema_wrapper.load_rl_heads_state_dict(rb_ck["ema_rl_heads"])
                                    elif "ema_pwin_head" in rb_ck:
                                        ema_wrapper.pwin_head.load_state_dict(rb_ck["ema_pwin_head"], strict=True)
                                    opt_c1 = build_c1_optimizer(
                                        wrapper,
                                        lr_pol=float(args.lr),
                                        lr_val=float(args.lr_v),
                                        weight_decay=float(args.weight_decay),
                                        critic_backbone_lr_scale=float(args.critic_backbone_lr_scale),
                                    )
                                    rollout_buf.clear_active()
                                    print(
                                        f"[stage-c] RESTORED weights from {prev_good_resume_path} after rollback #{rollback_count}",
                                        flush=True,
                                    )
                                _save_resume(resume_state_path, "c1", opt_c1)
                                if rollback_count >= int(args.max_rollbacks):
                                    print(
                                        f"[stage-c] Reached max_rollbacks={args.max_rollbacks}; stopping cleanly for inspection.",
                                        flush=True,
                                    )
                                    exit_code = 44
                                    break
                            elif action == "MIDPOINT_STOP":
                                print(
                                    f"[stage-c] 4M MIDPOINT GATE FAILED ({gate['midpoint_gate']}); stopping cleanly to save CU!",
                                    flush=True,
                                )
                                _save_resume(resume_state_path, "c1", opt_c1)
                                exit_code = 43
                                break

                        next_ms += int(args.milestone_rows)

                # Save final Stage C EMA checkpoint + resume state
                final_tag = f"{urows / 1e6:.1f}M" if urows >= 100_000 else f"{urows}rows"
                final_path = ckpt_dir / f"spire_student_ema_{final_tag}_bf16.pt"
                save_rl_ema_ckpt(
                    final_path,
                    ema_wrapper,
                    s_tok,
                    {
                        "phase": "c1",
                        "step": step,
                        "urows": urows,
                        "stopped_early": stop_requested,
                        "exit_code": exit_code,
                        "beta_mult": dict(beta_sched.mult),
                        "rollback_count": rollback_count,
                        "value_bins": wrapper.value_bins,
                        "critic_mode": wrapper.critic_mode,
                        "critic_unfreeze_top_k": wrapper.critic_unfreeze_top_k,
                    },
                    bf16_weights=True,
                )
                _save_resume(resume_state_path, "c1", opt_c1)
                print(
                    f"[stage-c] DONE exit_code={exit_code} step={step} urows={urows:,} "
                    f"wall={time.time()-t0:.1f}s saved={final_path}",
                    flush=True,
                )
        return exit_code
    finally:
        for r in t_runners.values():
            try:
                r.close()
            except Exception:
                pass
        pool.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage C Online PPO Trainer for SpireToE2EStudent (SpireNet PPO Recipe + Phase C0/C1)"
    )
    ap.add_argument("--phase", default="both", choices=("both", "value_warmup", "ppo"))
    ap.add_argument("--init-ckpt", default=default_init_ckpt())
    ap.add_argument("--teacher-dir", default=str(default_teacher_dir()))
    ap.add_argument("--vocab-dir", default=str(default_vocab_path().parent))
    ap.add_argument("--panel-dir", default=str(default_spirenet_panels_dir()))
    ap.add_argument("--host-cmd", default=default_host_cmd())
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pid-file", default="")
    ap.add_argument("--chars", nargs="*", default=None)

    # Phase C0 (Value & Aux warm start with full-episode MC returns)
    ap.add_argument("--c0-target-samples", type=int, default=500_000)
    ap.add_argument("--c0-min-samples", type=int, default=200_000)
    ap.add_argument("--c0-max-samples", type=int, default=750_000)
    ap.add_argument("--c0-batch-size", type=int, default=16_384)
    ap.add_argument("--c0-epochs-per-batch", type=int, default=2)
    ap.add_argument("--c0-lr", type=float, default=1e-4)
    ap.add_argument("--c0-ev-gate", type=float, default=0.65)
    ap.add_argument("--c0-auroc-gate", type=float, default=0.85)
    ap.add_argument("--c0-teacher-weight", type=float, default=0.0, help="Teacher value blend in C0 (0.0 = pure real MC returns)")
    ap.add_argument("--c0-max-steps", type=int, default=0, help="If >0, cap C0 batch updates (smoke tests)")
    ap.add_argument("--c0-bootstrap-incomplete", action="store_true", help="Smoke-only: bootstrap incomplete episodes in C0")

    # Item 1: SpireNet reward shaping & linear fade + reward_gamma vs gae_gamma split
    ap.add_argument("--reward-floor", type=float, default=0.01)
    ap.add_argument("--reward-elite", type=float, default=0.02)
    ap.add_argument("--reward-boss", type=float, default=0.1)
    ap.add_argument("--reward-win", type=float, default=1.0)
    ap.add_argument("--reward-death", type=float, default=-0.1)
    ap.add_argument("--hp-coef", type=float, default=0.1)
    ap.add_argument("--reward-gamma", type=float, default=0.9998, help="Per-decision reward discount for Ng HP shaping")
    ap.add_argument("--gae-gamma", type=float, default=1.0, help="GAE gamma (SpireNet uses 1.0 while reward-gamma=0.9998)")
    ap.add_argument("--shaping-fade-updates", type=int, default=4000, help="Updates to fade floor/elite/boss shaping (0=off)")
    ap.add_argument("--shaping-end-scale", type=float, default=0.25, help="Final scale for floor/elite/boss shaping")

    # Item 2: macro_micro GAE & cross-segment stitching
    ap.add_argument("--gae-mode", default="macro_micro", choices=("macro_micro", "standard"))
    ap.add_argument("--gae-lambda", type=float, default=0.99)
    ap.add_argument("--gae-lam-macro", type=float, default=0.99)
    ap.add_argument("--gae-lam-micro", type=float, default=0.99)
    ap.add_argument("--segment-len", type=int, default=256)
    ap.add_argument("--no-stitch-segments", action="store_true", help="Disable cross-segment GAE stitching")

    # Item 3: HL-Gauss 51-bin distributional value head + zero-init / ValueNorm + aux heads
    ap.add_argument("--value-bins", type=int, default=DEFAULT_HLGAUSS_BINS, help="HL-Gauss bins (51=SpireNet, 0=scalar)")
    ap.add_argument("--value-vmin", type=float, default=DEFAULT_HLGAUSS_VMIN)
    ap.add_argument("--value-vmax", type=float, default=DEFAULT_HLGAUSS_VMAX)
    ap.add_argument("--value-sigma", type=float, default=DEFAULT_HLGAUSS_SIGMA)
    ap.add_argument("--zero-init-value-head", action=argparse.BooleanOptionalAction, default=True, help="Zero-init value output layer on fresh start")
    ap.add_argument("--hlgauss-migrate-from-scalar", action="store_true", help="Project scalar value head into HL-Gauss bins")
    ap.add_argument("--value-norm", action="store_true", help="Enable running ValueNorm (only when --value-bins 0)")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--pwin-coef", type=float, default=0.25)
    ap.add_argument("--aux-floors-coef", type=float, default=0.1)
    ap.add_argument("--aux-hp-coef", type=float, default=0.1)
    ap.add_argument("--floors-scale", type=float, default=50.0)

    # Item 4: exploration_by_kind + combat_temperature + per-step temp correction + KL-subspace entropy
    ap.add_argument("--combat-temperature", type=float, default=DEFAULT_COMBAT_TEMPERATURE, help="Combat sampling T (default 0.65; 1.0=off)")
    ap.add_argument("--student-rollout-temp", type=float, default=None, help="Deprecated alias for --combat-temperature")
    ap.add_argument(
        "--exploration-by-kind",
        default=",".join(f"{k}={v}" for k, v in DEFAULT_EXPLORATION_BY_KIND),
        help="Per-kind strategic exploration eps 'kind=eps,...' ('none' to disable)",
    )
    ap.add_argument("--no-exploration-choice-uniform", action="store_true", help="Use raw legal-row uniform instead of choice-uniform")
    ap.add_argument("--no-exclude-discard-potion-uniform", action="store_true", help="Include DISCARD_POTION in choice-uniform")
    ap.add_argument("--ent-coef-start", type=float, default=0.0025)
    ap.add_argument("--ent-coef-end", type=float, default=0.001)
    ap.add_argument("--ent-coef-by-kind", default="", help="Optional per-kind entropy override '5=0.03,7=0.03,8=0.03'")
    ap.add_argument("--entropy-kl-subspace-only", action=argparse.BooleanOptionalAction, default=True, help="Restrict entropy to KL-anchored actions when teacher KL is active")

    # Item 5: High-confidence decision subsampling + unbiased IPW
    ap.add_argument("--confident-tau", type=float, default=0.90, help="Confidence threshold for subsampling")
    ap.add_argument("--confident-keep", type=float, default=0.20, help="Keep prob for confident non-strategic steps (1.0=off)")
    ap.add_argument(
        "--confident-exempt-kinds",
        default=",".join(str(k) for k in STRATEGIC_KINDS),
        help="Strategic kinds exempt from confident subsampling",
    )
    ap.add_argument(
        "--confident-unbiased-mode",
        default="ipw_all",
        choices=("ipw_all", "ipw_value", "state_only", "off"),
        help="Unbiased weight correction mode for confident subsampling",
    )

    # Item 6: Hard-case seed_replay
    ap.add_argument("--hard-case-mode", default="seed_replay", choices=("off", "seed_replay"))
    ap.add_argument("--hard-case-p", type=float, default=0.30, help="Probability of replaying a recently lost seed")
    ap.add_argument("--hard-case-pool-size", type=int, default=512)
    ap.add_argument("--hard-case-max-replays", type=int, default=3)
    ap.add_argument("--hard-case-max-age-updates", type=int, default=3000)

    # Item 7: Speedup (1 epoch, minibatch 8192, top-K critic unfreeze, optional torch.compile default OFF)
    ap.add_argument("--target-samples", type=int, default=8_000_000)
    ap.add_argument("--rollout-batch-size", type=int, default=32_768)
    ap.add_argument("--minibatch-size", type=int, default=8_192)
    ap.add_argument("--micro-bs", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--critic-mode", default="top_k_split", choices=("top_k_split", "shared", "decoupled"))
    ap.add_argument("--critic-unfreeze-top-k", type=int, default=1, help="Top trunk layers unfrozen/cloned for critic")
    ap.add_argument("--critic-backbone-lr-scale", type=float, default=0.3)
    ap.add_argument("--value-grad-scale", type=float, default=0.25)
    ap.add_argument("--valve", action="store_true", help="Hard stop-gradient from ValueModule into trunk (shared mode)")
    ap.add_argument("--compile", action="store_true", default=False, help="Enable torch.compile on student forward (default OFF)")
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--no-teacher-kl", action="store_true", help="Skip SpireNet teachers (pure SpireNet PPO without teacher KL)")

    # Optimizer, KL guardrails, EMA
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--lr-v", type=float, default=1e-4)
    ap.add_argument("--lr-v-min", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--kl-lr-target", type=float, default=0.004)
    ap.add_argument("--kl-early-stop", type=float, default=0.03)
    ap.add_argument("--beta-schedule", default="", help="Optional per-char override 'CHAR=start:end,...'")
    ap.add_argument("--ema-decay", type=float, default=0.9985)
    ap.add_argument("--ema-warmup", action="store_true")

    # Per-character workers & pipeline flags
    ap.add_argument("--char-weights", default="NECROBINDER=25,FOOL=25,SILENT=15,REGENT=15,DEFECT=10,IRONCLAD=10")
    ap.add_argument("--workers-per-char", type=int, default=5)
    ap.add_argument("--workers-per-char-map", default="")
    ap.add_argument("--envs-per-worker", type=int, default=22)
    ap.add_argument("--stagger-sec", type=float, default=0.15)
    ap.add_argument("--worker-startup-concurrency", type=int, default=0)
    ap.add_argument("--worker-precollate", action="store_true")
    ap.add_argument("--use-shared-teacher-graph", action="store_true")
    ap.add_argument("--teacher-graph-cover-batch", action="store_true")
    ap.add_argument("--teacher-graph-extended-tokens", action="store_true")
    ap.add_argument("--teacher-graph-max-batch", type=int, default=0)
    ap.add_argument("--teacher-graph-buckets", default="")
    ap.add_argument("--teacher-split-tok", type=int, default=44)
    ap.add_argument("--rollout-char-group", type=int, default=3)
    ap.add_argument("--no-packed-student", action="store_true")

    # Milestones, eval & regression guards
    ap.add_argument("--milestone-rows", type=int, default=2_000_000)
    ap.add_argument("--milestone-eval", action="store_true")
    ap.add_argument("--baseline-eval-json", default="")
    ap.add_argument("--eval-n-seeds", type=int, default=200)
    ap.add_argument("--eval-seed-offset", type=int, default=200)
    ap.add_argument("--eval-envs-per-char", type=int, default=32)
    ap.add_argument("--max-rollbacks", type=int, default=3)
    ap.add_argument("--midpoint-gate-m", type=float, default=4.0)
    ap.add_argument("--mcnemar-alpha", type=float, default=0.05)

    # Checkpointing, crash detector, smoke
    ap.add_argument("--save-every-sec", type=int, default=540)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, cap C1 PPO rollout-update steps (smoke tests)")
    ap.add_argument("--recv-timeout-sec", type=float, default=300.0, help="Worker stall crash detector timeout (s)")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--device", default="cuda")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
