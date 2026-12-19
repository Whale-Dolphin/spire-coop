#!/usr/bin/env python3
"""M2 Multi-Seat CTDE PPO Trainer — Full G4 Production & Mac Smoke Entrypoint.

Implements `multiplayer_design.md` §3.1-3.5 and `M2_INTERFACES.md`:
  1. **Full M2 Multiprocess CTDE PPO Mode** (default CLI mode):
     - Loads either a solo checkpoint (`spire_e2e_student/1`, default B2
       `plan2_b2f40/ckpts/spire_student_ema_12.3M_bf16.pt`, via `from_solo_student`)
       OR an M1 multiplayer checkpoint (`mp_spire_student/1`).
     - Decentralized Actor (`MultiSeatSpireStudent`, shared across all 6 chars & all seats)
       seeing ONLY its own `ego_frame` + optional `comm_on` teammate private screens (75/25).
     - Centralized Critic (`CentralizedTeamCritic`) seeing full-team `raw_frame`
       (`ViewMode.TEAM`) + ALL seats' `env.critic_private_screens()` regardless of `comm_on`.
     - Multiprocess `MpPPOEnvPool` (seat mix 1/2/3/4 at 10%/30%/30%/30%), full-team terminal
       win/loss reward (`+1.0 / -1.0`), per-seat MAPPO GAE, strict `ABORTED` dropping,
       per-seat `CycleBan`.
     - **Phase M2-V0 (Value Warmup)**: freezes Actor and trains Critic for N steps until
       Explained Variance (EV) passes threshold (with hard max-step cap).
     - **Phase M2-PPO**: PPO-Clip + Reverse-KL anchor to frozen initial policy `pi_0`
       (single-player v2 stable defaults: `kl_init_beta=0.2`, `actor_lr=1e-5`, `clip_eps=0.1`),
       adaptive approx-KL early-stop guardrail, FP32 EMA (`ema_update_foreach`).
     - Optional C-owned switches (ALL default OFF): `--enable-wait` (`wait_logit_bias=-2.0`),
       auxiliary AI error rates (`--aux-eps-prob`, `--aux-subopt-prob`), disk-backed bf16
       old-checkpoint teammate pool (`--aux-old-ckpt-prob`).
     - Atomic resume (`latest_resume_state.pt`, SIGTERM/SIGINT safe) + EMA milestones every 2M.
     - `WANDB_MODE=disabled`, zero CU guard (managed externally), crash detector only.
  2. **Legacy Single-Process CPU Smoke Mode** (`--smoke` and `run_m2_training`):
     - Preserved intact for `test_mp_train.py`.
"""
from __future__ import annotations

from spire_coop.config import (
    default_coop_panels_dir,
    default_host_cmd,
    default_output_dir,
    default_spirenet_panels_dir,
    default_vocab_path,
)
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import dataclasses
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Mapping, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np
import torch

from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab

from spire_coop.models.solo_student import (
    SpireToE2EStudent,
    StudentConfig,
    make_student_tokenizer_config,
)
from spire_coop.solo.distill.trainer import batch_to_device, cosine_lr, get_host_ram_gb

from spire_coop.multiplayer.env.env_adapter import (
    AuxScheduleConfig,
    CLEAN_AUX_CFG,
    MpEnvProtocol,
    SyntheticMpEnv,
)
from spire_coop.models.mp_packed import (
    CriticPackedMeta,
    MpPackedMeta,
    ema_update_foreach,
    forward_mp_student_packed,
    forward_team_critic_packed,
    precompute_critic_packed_meta,
    precompute_mp_packed_meta,
)
from spire_coop.multiplayer.rl.ppo import (
    MpPPOConfig,
    compute_auroc,
    compute_explained_variance,
    compute_kl_betas,
    compute_kl_ramp_scale,
    compute_mp_critic_losses,
    compute_mp_ppo_losses,
    linear_kl_beta,
    map_step_actions_to_batch_cols,
    normalize_advantages_masked,
)
from spire_coop.multiplayer.rl.ppo_pool import (
    MpPPOEnvPool,
    MpPPOPoolConfig,
    MpPPOStepItem,
    OldCkptPoolProtocol,
)
from spire_coop.multiplayer.distill.rollout import (
    FCPStratifiedCkptPool,
    MpStepRecord,
    OldCkptPool,
    _deepcopy_student_as_bf16_cpu,
    apply_wait_logit_bias,
    build_mp_legal_mask,
    calibrate_wait_logit_bias,
    collect_mp_rollouts,
    compute_shaping_scale,
    filter_stale_items,
    subsample_confident_items,
)
from spire_coop.models.mp_student import (
    CentralizedTeamCritic,
    MultiSeatConfig,
    MultiSeatSpireStudent,
    collate_mp_extras,
    collate_team_critic_extras,
)
from spire_coop.multiplayer.distill.trainer import (
    MP_STUDENT_FORMAT,
    load_mp_student_from_ckpt,
    save_mp_student_ema_ckpt,
)

MP_M2_RESUME_FORMAT = "mp_m2_resume/1"
DEFAULT_B2_INIT_CKPT = Path(os.environ.get("SPIRE_SOLO_CKPT", ""))


# --------------------------------------------------------------------------- Helpers


def _parse_int_tuple(spec: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def _parse_float_tuple(spec: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in spec.split(",") if x.strip())


def _compute_train_wr_by_seats(pool_stats: Mapping[str, Any]) -> dict[str, float | None]:
    """Compute per-seat-count training win rates (current-seat, fresh-seed, and replay-seed separately)."""
    c_eps = pool_stats.get("cur_seat_episodes_by_seats") or pool_stats.get("episodes_by_seats") or {}
    c_wins = pool_stats.get("cur_seat_wins_by_seats") or pool_stats.get("wins_by_seats") or {}
    f_eps = pool_stats.get("fresh_episodes_by_seats") or {}
    f_wins = pool_stats.get("fresh_wins_by_seats") or {}
    r_eps = pool_stats.get("replay_episodes_by_seats") or {}
    r_wins = pool_stats.get("replay_wins_by_seats") or {}
    out: dict[str, float | None] = {}
    for s in (1, 2, 3, 4):
        n_s = int(c_eps.get(s, 0))
        w_s = int(c_wins.get(s, 0))
        out[f"train_wr_s{s}"] = round(w_s / n_s, 4) if n_s > 0 else None
        nf_s = int(f_eps.get(s, 0))
        wf_s = int(f_wins.get(s, 0))
        out[f"fresh_wr_s{s}"] = round(wf_s / nf_s, 4) if nf_s > 0 else None
        nr_s = int(r_eps.get(s, 0))
        wr_s = int(r_wins.get(s, 0))
        out[f"replay_wr_s{s}"] = round(wr_s / nr_s, 4) if nr_s > 0 else None
    n_f_tot = int(pool_stats.get("fresh_episodes_completed", 0))
    w_f_tot = int(pool_stats.get("fresh_episodes_won", 0))
    n_r_tot = int(pool_stats.get("replay_episodes_completed", 0))
    w_r_tot = int(pool_stats.get("replay_episodes_won", 0))
    out["fresh_wr"] = round(w_f_tot / n_f_tot, 4) if n_f_tot > 0 else None
    out["replay_wr"] = round(w_r_tot / n_r_tot, 4) if n_r_tot > 0 else None
    out["replay_ep_frac"] = round(n_r_tot / max(1, n_f_tot + n_r_tot), 4) if (n_f_tot + n_r_tot) > 0 else 0.0
    return out


def _update_ema(net: MultiSeatSpireStudent, ema_shadow: dict[str, torch.Tensor], decay: float) -> None:
    with torch.no_grad():
        for k, v in net.state_dict().items():
            if v.is_floating_point() and "prior" not in k:
                ema_shadow[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
            else:
                ema_shadow[k].copy_(v.detach())


def _set_actor_trainable(
    student: MultiSeatSpireStudent,
    trainable: bool,
    *,
    freeze_base: bool = False,
) -> None:
    if not trainable:
        for p in student.parameters():
            p.requires_grad_(False)
        return
    for p in student.mp_parameters():
        p.requires_grad_(True)
    for p in student.base_parameters():
        p.requires_grad_(not bool(freeze_base))


def _build_actor_optimizer(
    student: MultiSeatSpireStudent,
    *,
    lr_base: float,
    lr_mp: float | None = None,
    lr_new: float = 0.0,
    opt_vote_lr_mult: float = 1.0,
    freeze_base: bool = False,
    weight_decay: float = 0.0,
    use_cuda: bool = False,
) -> torch.optim.AdamW:
    """Build Actor AdamW with separate LR for `student.mp_parameters()`, optional `opt_vote_proj` LR boost, and optional base freeze."""
    if lr_mp is not None:
        eff_lr_mp = float(lr_mp)
    elif float(lr_new) > 0.0:
        eff_lr_mp = float(lr_new)
    else:
        eff_lr_mp = float(lr_base)
    ov_mult = float(opt_vote_lr_mult)
    if ov_mult <= 0.0:
        raise ValueError(f"opt_vote_lr_mult must be > 0, got {ov_mult}")
    _set_actor_trainable(student, True, freeze_base=bool(freeze_base))
    opt_vote_ids: set[int] = set()
    opt_vote_params: list[torch.nn.Parameter] = []
    if ov_mult != 1.0 and hasattr(student, "opt_vote_proj"):
        for p in student.opt_vote_proj.parameters():
            if p.requires_grad:
                opt_vote_ids.add(id(p))
                opt_vote_params.append(p)
    new_params = [p for p in student.mp_parameters() if p.requires_grad and id(p) not in opt_vote_ids]
    base_params = [p for p in student.base_parameters() if p.requires_grad]
    groups: list[dict[str, Any]] = []
    if opt_vote_params:
        groups.append({"name": "mp_opt_vote", "params": opt_vote_params, "lr": eff_lr_mp * ov_mult})
    if new_params:
        groups.append({"name": "mp_new", "params": new_params, "lr": eff_lr_mp})
    if (not freeze_base) and base_params:
        groups.append({"name": "solo_base", "params": base_params, "lr": float(lr_base)})
    if not groups:
        raise ValueError("Actor optimizer has zero trainable parameters!")
    return torch.optim.AdamW(groups, weight_decay=float(weight_decay), eps=1e-5, fused=bool(use_cuda))


def _build_critic_optimizer(
    critic: CentralizedTeamCritic,
    *,
    lr: float,
    backbone_lr_scale: float,
    freeze_backbone: bool,
    unfreeze_top_k: int = 0,
    weight_decay: float = 0.0,
    use_cuda: bool = False,
) -> torch.optim.AdamW:
    """Build Critic AdamW supporting full freeze, partial top-K unfreeze, or full slow backbone LR."""
    critic.configure_backbone_freezing(
        freeze_backbone=bool(freeze_backbone),
        unfreeze_top_k=int(unfreeze_top_k),
    )
    head_params = [p for p in critic.head_parameters() if p.requires_grad]
    bb_params = [p for p in critic.backbone_parameters() if p.requires_grad]
    groups: list[dict[str, Any]] = []
    if head_params:
        groups.append({"name": "critic_head", "params": head_params, "lr": float(lr)})
    if bb_params:
        groups.append(
            {
                "name": "critic_backbone",
                "params": bb_params,
                "lr": float(lr) * max(0.0, float(backbone_lr_scale)),
            }
        )
    if not groups:
        groups = [{"name": "critic_all", "params": list(critic.parameters()), "lr": float(lr)}]
    return torch.optim.AdamW(groups, weight_decay=float(weight_decay), eps=1e-5, fused=bool(use_cuda))


def _load_optimizer_state_compat(
    opt: torch.optim.Optimizer,
    saved_sd: Mapping[str, Any],
    *,
    label: str = "optimizer",
    strict: bool = False,
) -> dict[str, Any]:
    """Load saved optimizer state_dict, tolerating param-group topology changes via named-group matching.

    - Exact match (same group count & per-group param counts): loads via `opt.load_state_dict`, then
      restores the current run's configured target LRs.
    - Topology changed (e.g. adding `critic_backbone` via `--critic-unfreeze-top-k`, or dropping
      `solo_base` via `--freeze-actor-base`): transfers AdamW per-parameter state for every matching
      named group whose parameter count and tensor shapes match, initializing new groups cleanly.
    - Incompatible (mismatched param count/shape inside a matched group, or zero matching groups):
      raises `ValueError` when `strict=True`, or logs a warning and starts fresh when `strict=False`.
    """
    saved_groups = saved_sd.get("param_groups")
    saved_state = saved_sd.get("state")
    if not isinstance(saved_groups, list) or not isinstance(saved_state, Mapping):
        msg = f"{label}: invalid saved optimizer state_dict (missing param_groups/state)"
        if strict:
            raise ValueError(msg)
        print(f"[mp-m2] WARN: {msg}; starting fresh optimizer state.", flush=True)
        return {"mode": "fresh_invalid", "loaded_groups": [], "fresh_groups": [], "dropped_groups": []}

    cur_groups = opt.param_groups
    target_lrs = [float(pg["lr"]) for pg in cur_groups]
    cur_sig = [(pg.get("name"), len(pg["params"])) for pg in cur_groups]
    sav_sig = [(sg.get("name"), len(sg.get("params", ()))) for sg in saved_groups]

    if cur_sig == sav_sig:
        try:
            opt.load_state_dict(dict(saved_sd))
            for pg, lr_val in zip(opt.param_groups, target_lrs):
                pg["lr"] = lr_val
            return {
                "mode": "exact",
                "loaded_groups": [str(pg.get("name", i)) for i, pg in enumerate(cur_groups)],
                "fresh_groups": [],
                "dropped_groups": [],
            }
        except Exception as exc:
            if strict:
                raise ValueError(f"{label}: exact optimizer load_state_dict failed: {exc}") from exc
            print(f"[mp-m2] WARN: {label} exact reload failed ({exc}); starting fresh optimizer state.", flush=True)
            return {"mode": "fresh_error", "loaded_groups": [], "fresh_groups": [], "dropped_groups": []}

    # Named-group partial compatibility transfer
    saved_by_name: dict[str, Mapping[str, Any]] = {}
    for sg in saved_groups:
        gname = sg.get("name")
        if isinstance(gname, str) and gname:
            saved_by_name[gname] = sg

    loaded_names: list[str] = []
    fresh_names: list[str] = []
    mismatches: list[str] = []
    cur_name_set: set[str] = set()

    for idx, pg in enumerate(cur_groups):
        gname = pg.get("name")
        if not isinstance(gname, str) or not gname:
            mismatches.append(f"current group[{idx}] is unnamed")
            continue
        cur_name_set.add(gname)
        sg = saved_by_name.get(gname)
        if sg is None:
            fresh_names.append(gname)
            continue
        old_pids = list(sg.get("params", ()))
        cur_params = list(pg["params"])
        if len(old_pids) != len(cur_params):
            mismatches.append(
                f"group {gname!r} param count mismatch (saved={len(old_pids)} vs current={len(cur_params)})"
            )
            continue
        # Verify tensor shapes before mutating opt.state
        shape_bad = False
        for old_pid, p_cur in zip(old_pids, cur_params):
            st_entry = saved_state.get(old_pid)
            if not isinstance(st_entry, Mapping):
                continue
            for sk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                sv = st_entry.get(sk)
                if torch.is_tensor(sv) and tuple(sv.shape) != tuple(p_cur.shape):
                    mismatches.append(
                        f"group {gname!r} state {sk!r} shape mismatch (saved={tuple(sv.shape)} vs current={tuple(p_cur.shape)})"
                    )
                    shape_bad = True
                    break
            if shape_bad:
                break
        if shape_bad:
            continue
        for old_pid, p_cur in zip(old_pids, cur_params):
            st_entry = saved_state.get(old_pid)
            if not isinstance(st_entry, Mapping):
                continue
            copied: dict[str, Any] = {}
            for sk, sv in st_entry.items():
                if torch.is_tensor(sv):
                    if sk == "step":
                        copied[sk] = sv.detach().clone().to(device=p_cur.device if sv.is_cuda else sv.device)
                    else:
                        copied[sk] = sv.detach().clone().to(device=p_cur.device, dtype=p_cur.dtype)
                else:
                    copied[sk] = copy.deepcopy(sv)
            opt.state[p_cur] = copied
        loaded_names.append(gname)

    dropped_names = [n for n in saved_by_name if n not in cur_name_set]
    if mismatches or not loaded_names:
        detail = "; ".join(mismatches) if mismatches else f"no matching named groups (saved={sav_sig} vs cur={cur_sig})"
        msg = f"{label}: incompatible optimizer param-group structure ({detail})"
        if strict:
            raise ValueError(msg)
        opt.state.clear()
        print(f"[mp-m2] WARN: {msg}; starting fresh optimizer state.", flush=True)
        return {
            "mode": "fresh_incompatible",
            "loaded_groups": [],
            "fresh_groups": [str(pg.get("name", i)) for i, pg in enumerate(cur_groups)],
            "dropped_groups": dropped_names,
            "error": detail,
        }

    print(
        f"[mp-m2] COMPAT_RESUME {label}: loaded={loaded_names} fresh={fresh_names} dropped={dropped_names}",
        flush=True,
    )
    return {
        "mode": "compat_partial",
        "loaded_groups": loaded_names,
        "fresh_groups": fresh_names,
        "dropped_groups": dropped_names,
    }


def _pack_kl_and_vote_tensors(
    items: Sequence[MpPPOStepItem],
    max_sh: int,
    has_wait: bool,
    device: torch.device,
    use_cuda: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `(kl_action_mask [B, A], kl_step_mask [B], vote_step_mask [B], behavior_temp [B], behavior_eps [B])`."""
    B = len(items)
    cols = max_sh + (1 if has_wait else 0)
    kl_act = np.ones((B, cols), dtype=np.bool_)
    if has_wait:
        kl_act[:, max_sh] = False  # WAIT is ALWAYS exempt from KL to solo pi_0
    kl_step = np.ones(B, dtype=np.bool_)
    vote_step = np.zeros(B, dtype=np.bool_)
    behav_temp = np.empty(B, dtype=np.float32)
    behav_eps = np.empty(B, dtype=np.float32)

    for i, it in enumerate(items):
        kl_step[i] = not bool(it.mp_exclusive_decision)
        vote_step[i] = bool(it.is_vote_explore)
        behav_temp[i] = float(it.behavior_temp)
        behav_eps[i] = float(getattr(it, "behavior_eps", 0.0))
        if it.mp_exclusive_decision:
            kl_act[i, :] = False
        elif it.mp_exclusive_action_mask is not None:
            na = min(int(it.n_actions), max_sh)
            if na > 0:
                kl_act[i, :na] = ~np.asarray(it.mp_exclusive_action_mask[:na], dtype=np.bool_)

    def _to_dev(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        if use_cuda:
            t = t.pin_memory()
        return t.to(device, non_blocking=use_cuda)

    return _to_dev(kl_act), _to_dev(kl_step), _to_dev(vote_step), _to_dev(behav_temp), _to_dev(behav_eps)


def _collate_ppo_microbatch_cpu(
    sub: list[MpPPOStepItem],
    sub_adv: np.ndarray,
    sub_pol: np.ndarray,
    sub_weights: np.ndarray,
    sub_rep_cnt: int,
    tok: Tokenizer,
    enable_wait: bool,
    need_ref: bool,
    pin_mem: bool,
    need_ref_mp: bool = False,
    pin_extras: bool = False,
    precompute_meta: bool = False,
    g_in_combat_slot: int | None = None,
    promote_powers: bool = True,
    bucket_pad_mult: int = 0,
) -> dict[str, Any]:
    """Collate one PPO micro-batch on CPU (safe to prefetch on a background thread while GPU runs)."""
    B_m = len(sub)
    seat_samples = [it.seat_sample for it in sub]
    team_samples = [it.team_sample for it in sub]
    same_team = all(it.team_sample is it.seat_sample for it in sub)

    seat_batch = tok.collate(seat_samples, pin_memory=pin_mem)
    team_batch = seat_batch if same_team else tok.collate(team_samples, pin_memory=pin_mem)
    max_sh = int(seat_batch["act_mask"].shape[1])

    mp_ex = collate_mp_extras(
        [it.seat_extras for it in sub],
        tok.layout,
        max_sh,
        device="cpu",
        force_wait_slot=enable_wait,
        pin_memory=(pin_mem and bool(pin_extras)),
    )
    legal_m = build_mp_legal_mask(
        seat_samples,
        [it.n_actions for it in sub],
        max_sh,
        wait_legal_list=([it.has_wait for it in sub] if enable_wait else None),
        device="cpu",
        pin=pin_mem,
    )
    kl_act_m, kl_step_m, vote_step_m, behav_temp_t, behav_eps_t = _pack_kl_and_vote_tensors(
        sub, max_sh, enable_wait, torch.device("cpu"), pin_mem
    )
    sub_eff_cpu = kl_act_m & kl_step_m.unsqueeze(-1)
    mp_mask_cpu = legal_m & (~sub_eff_cpu)
    has_sub_cpu = sub_eff_cpu.any(dim=-1)
    has_mixed_mp_cpu = bool((has_sub_cpu & mp_mask_cpu.any(dim=-1)).any().item())
    has_pure_mp_cpu = bool(((~has_sub_cpu) & (mp_mask_cpu.sum(dim=-1) >= 2)).any().item())
    ref_p_t = (
        _pack_ref_probs_tensor(sub, max_sh, enable_wait, torch.device("cpu"), pin_mem)
        if need_ref
        else None
    )
    ref_mp_mass_t = (
        _pack_ref_mp_mass_tensor(sub, torch.device("cpu"), pin_mem)
        if (need_ref_mp and has_mixed_mp_cpu)
        else None
    )
    ref_p_full_t = (
        _pack_ref_probs_full_tensor(sub, max_sh, enable_wait, torch.device("cpu"), pin_mem)
        if (need_ref_mp and has_pure_mp_cpu)
        else None
    )
    crit_ex = collate_team_critic_extras(
        [it.n_seats for it in sub],
        [it.team_priv_opts for it in sub],
        tok.layout,
        device="cpu",
        acting_seats=[it.seat for it in sub],
        seat_role_types_list=[it.seat_role_types for it in sub],
        seat_role_eps_list=[it.seat_role_eps for it in sub],
        waiting_seats_list=[it.waiting_abs_seats for it in sub],
        pin_memory=(pin_mem and bool(pin_extras)),
    )
    actor_meta: MpPackedMeta | None = None
    critic_meta: CriticPackedMeta | None = None
    if precompute_meta:
        actor_meta = precompute_mp_packed_meta(
            seat_samples,
            mp_ex,
            int(seat_batch["tok_mask"].shape[1]),
            max_sh,
            g_in_combat_slot=g_in_combat_slot,
            promote_powers=promote_powers,
            pin_memory=pin_mem,
            bucket_pad_mult=int(bucket_pad_mult),
        )
        critic_meta = precompute_critic_packed_meta(
            team_samples,
            crit_ex,
            int(team_batch["tok_mask"].shape[1]),
            int(team_batch["act_mask"].shape[1]),
            g_in_combat_slot=g_in_combat_slot,
            promote_powers=promote_powers,
            pin_memory=pin_mem,
            bucket_pad_mult=int(bucket_pad_mult),
        )
    has_eps_cpu = bool((behav_eps_t > 0.0).any().item())
    act_cols = _map_ppo_item_actions(sub, max_sh, enable_wait)
    w_arr = np.ascontiguousarray(sub_weights, dtype=np.float32)
    pol_arr = np.asarray(sub_pol, dtype=np.bool_)

    def _pin(t: torch.Tensor) -> torch.Tensor:
        return t.pin_memory() if pin_mem else t

    return {
        "B_m": B_m,
        "max_sh": max_sh,
        "same_team": same_team,
        "seat_batch": seat_batch,
        "team_batch": team_batch,
        "mp_ex": mp_ex,
        "legal_m": legal_m,
        "kl_act_m": kl_act_m,
        "kl_step_m": kl_step_m,
        "vote_step_m": vote_step_m,
        "behav_temp_t": behav_temp_t,
        "behav_eps_t": behav_eps_t,
        "sample_weights_t": _pin(torch.from_numpy(w_arr)),
        "n_seats_t": _pin(torch.tensor([it.n_seats for it in sub], dtype=torch.long)),
        "ref_p_t": ref_p_t,
        "ref_mp_mass_t": ref_mp_mass_t,
        "ref_p_full_t": ref_p_full_t,
        "has_mixed_mp_cpu": has_mixed_mp_cpu,
        "has_pure_mp_cpu": has_pure_mp_cpu,
        "has_eps_cpu": has_eps_cpu,
        "actor_meta": actor_meta,
        "critic_meta": critic_meta,
        "crit_ex": crit_ex,
        "actions": _pin(torch.from_numpy(act_cols)),
        "logp_old": _pin(torch.tensor([it.logp_old for it in sub], dtype=torch.float32)),
        "advantages": _pin(torch.from_numpy(np.ascontiguousarray(sub_adv, dtype=np.float32))),
        "returns": _pin(torch.tensor([it.ret for it in sub], dtype=torch.float32)),
        "values_old": _pin(torch.tensor([it.value_old for it in sub], dtype=torch.float32)),
        "win_target": _pin(torch.tensor([it.win for it in sub], dtype=torch.float32)),
        "win_mask": _pin(torch.tensor([it.win_mask for it in sub], dtype=torch.bool)),
        "pol_mask": _pin(torch.from_numpy(np.ascontiguousarray(pol_arr, dtype=np.bool_))),
        "n_pol_cpu": int(pol_arr.sum()),
        "pol_w_sum_cpu": float(w_arr[pol_arr].sum()) if bool(pol_arr.any()) else 0.0,
        "val_w_sum_cpu": float(w_arr.sum()),
        "has_vote_pol_cpu": bool((vote_step_m.numpy() & pol_arr).any()),
        "n_replaced": int(sub_rep_cnt),
    }


def _make_ref_student(
    student: MultiSeatSpireStudent,
    *,
    device: torch.device,
    bf16: bool,
) -> MultiSeatSpireStudent:
    """Create frozen reference policy pi_0 for Reverse-KL anchoring (ZERO GPU fp32 deep copy).

    When `bf16=True` on CUDA, uses C's `_deepcopy_student_as_bf16_cpu` so `head_*.out`,
    `value`, `wait_logit_bias`, and `clean_mech` buffers stay fp32 while trunk weights are bf16.
    """
    if bf16 and device.type == "cuda":
        ref = _deepcopy_student_as_bf16_cpu(student).to(device=device)
    else:
        ref = copy.deepcopy(student).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        ref = ref.to(device=device)
    return ref


def _deepcopy_critic_as_bf16_cpu(critic: CentralizedTeamCritic) -> CentralizedTeamCritic:
    """Clone `CentralizedTeamCritic` on CPU with trunk weights in bf16 and value/pwin/norm heads in fp32."""
    fp32_substrings = (
        "v_combat_dist",
        "v_run_dist",
        "pwin_head",
        "encoder.value",
        "value_norm",
        "val_edges",
        "val_centers",
        "clean_mech",
    )
    clone = copy.deepcopy(critic).to(device="cpu").eval()
    for p in clone.parameters():
        p.requires_grad_(False)
    for name, p in clone.named_parameters():
        if p.is_floating_point() and not any(tok in name for tok in fp32_substrings):
            p.data = p.data.to(dtype=torch.bfloat16)
    if hasattr(clone.encoder, "_eval_static_cache"):
        clone.encoder._eval_static_cache = None
    return clone


def _make_infer_snapshot_models(
    student: MultiSeatSpireStudent,
    critic: CentralizedTeamCritic,
    *,
    device: torch.device,
    bf16: bool,
) -> tuple[MultiSeatSpireStudent, CentralizedTeamCritic]:
    """Create frozen inference snapshots `(actor_infer, critic_infer)` for lock-free async rollout."""
    actor_infer = _make_ref_student(student, device=device, bf16=bf16)
    if bf16 and device.type == "cuda":
        critic_infer = _deepcopy_critic_as_bf16_cpu(critic).to(device=device)
    else:
        critic_infer = copy.deepcopy(critic).eval()
        for p in critic_infer.parameters():
            p.requires_grad_(False)
        critic_infer = critic_infer.to(device=device)
    actor_infer.base.bag_atomic = device.type == "cuda"
    critic_infer.encoder.bag_atomic = device.type == "cuda"
    return actor_infer, critic_infer


@torch.no_grad()
def _sync_infer_snapshot_in_place(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    """Copy `src` weights & buffers into `dst` in-place (preserving tensor addresses for compiled graphs)."""
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    for k, dst_t in dst_sd.items():
        src_t = src_sd.get(k)
        if src_t is None:
            continue
        if dst_t.dtype == src_t.dtype and dst_t.device == src_t.device:
            dst_t.copy_(src_t)
        else:
            dst_t.copy_(src_t.detach().to(device=dst_t.device, dtype=dst_t.dtype))
    if hasattr(dst, "base") and hasattr(dst.base, "_eval_static_cache"):
        dst.base._eval_static_cache = None
    if hasattr(dst, "encoder") and hasattr(dst.encoder, "_eval_static_cache"):
        dst.encoder._eval_static_cache = None
    if hasattr(dst, "_eval_static_cache"):
        dst._eval_static_cache = None


@torch.inference_mode()
def _compute_subsampled_ref_kl_monitor(
    student: MultiSeatSpireStudent,
    ref_student: MultiSeatSpireStudent,
    items: Sequence[MpPPOStepItem],
    tok: Tokenizer,
    *,
    max_samples: int,
    enable_wait: bool,
    device: torch.device,
    bf16: bool,
    use_packed: bool,
    kl_solo_active: bool,
    kl_mp_active: bool,
    ppo_loss_cfg: MpPPOConfig,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Lightweight no-grad monitoring of `(kl_init, kl_mp)` on a random subsample of `<= max_samples` rows.

    Uses the exact same `compute_mp_ppo_losses` formulas as full rollout monitoring at <1% of the compute cost.
    """
    if not items or int(max_samples) <= 0 or (not kl_solo_active and not kl_mp_active):
        return 0.0, 0.0
    pol_indices = [i for i, it in enumerate(items) if (not it.is_replaced) and int(it.n_legal) > 1]
    if not pol_indices:
        return 0.0, 0.0
    k = min(int(max_samples), len(pol_indices))
    if k < len(pol_indices):
        chosen = rng.choice(len(pol_indices), size=k, replace=False)
        sub = [items[pol_indices[int(c)]] for c in chosen]
    else:
        sub = [items[i] for i in pol_indices]

    use_cuda = device.type == "cuda"
    use_bf16 = bool(bf16 and use_cuda)
    B_m = len(sub)
    seat_samples = [it.seat_sample for it in sub]
    seat_batch = batch_to_device(tok.collate(seat_samples, pin_memory=use_cuda), device, non_blocking=use_cuda)
    max_sh = int(seat_batch["act_mask"].shape[1])
    mp_ex = collate_mp_extras(
        [it.seat_extras for it in sub],
        tok.layout,
        max_sh,
        device=device,
        force_wait_slot=enable_wait,
    )
    legal_m = build_mp_legal_mask(
        seat_samples,
        [it.n_actions for it in sub],
        max_sh,
        wait_legal_list=([it.has_wait for it in sub] if enable_wait else None),
        device=device,
        pin=use_cuda,
    )
    kl_act_m, kl_step_m, vote_step_m, behav_temp_t, behav_eps_t = _pack_kl_and_vote_tensors(
        sub, max_sh, enable_wait, device, use_cuda
    )

    stu_was_train = student.training
    student.eval()
    ref_student.eval()
    try:
        if use_packed:
            a_raw, _, _ = forward_mp_student_packed(student, seat_batch, mp_ex, bf16=use_bf16)
        else:
            a_raw = student.policy(seat_batch, mp_ex, bf16=use_bf16)
        ref_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in ref_student.parameters()))
        if use_packed:
            r_raw, _, _ = forward_mp_student_packed(ref_student, seat_batch, mp_ex, bf16=ref_bf16)
        else:
            r_raw = ref_student.policy(seat_batch, mp_ex, bf16=ref_bf16)
    finally:
        student.train(stu_was_train)

    a_logits = a_raw.float().masked_fill(~legal_m, float("-inf"))
    r_logits = r_raw.float()
    sub_eff = legal_m & kl_act_m & kl_step_m.unsqueeze(-1)
    mp_mask = legal_m & (~sub_eff)

    ref_p_t: torch.Tensor | None = None
    if kl_solo_active:
        r_sub_m = r_logits.masked_fill(~sub_eff, float("-inf"))
        r_sub_fin = torch.isfinite(r_sub_m).any(dim=-1, keepdim=True)
        r_sub_safe = torch.where(
            r_sub_fin, r_sub_m, torch.where(sub_eff, torch.zeros_like(r_sub_m), torch.full_like(r_sub_m, float("-inf")))
        )
        ref_p_t = torch.where(sub_eff, torch.softmax(r_sub_safe, dim=-1), torch.zeros_like(r_sub_safe))

    ref_mp_mass_t: torch.Tensor | None = None
    ref_p_full_t: torch.Tensor | None = None
    if kl_mp_active:
        r_full_m = r_logits.masked_fill(~legal_m, float("-inf"))
        r_full_fin = torch.isfinite(r_full_m).any(dim=-1, keepdim=True)
        r_full_safe = torch.where(
            r_full_fin,
            r_full_m,
            torch.where(legal_m, torch.zeros_like(r_full_m), torch.full_like(r_full_m, float("-inf"))),
        )
        r_full_p = torch.where(legal_m, torch.softmax(r_full_safe, dim=-1), torch.zeros_like(r_full_safe))
        has_sub_row = sub_eff.any(dim=-1)
        has_mp_row = mp_mask.any(dim=-1)
        mixed_row = has_sub_row & has_mp_row
        pure_mp_row = (~has_sub_row) & (mp_mask.sum(dim=-1) >= 2)
        if bool(mixed_row.any()):
            ref_mp_mass_t = torch.where(mixed_row, (r_full_p * mp_mask.float()).sum(dim=-1), torch.full((B_m,), -1.0, device=device))
        if bool(pure_mp_row.any()):
            ref_p_full_t = torch.where(pure_mp_row.unsqueeze(-1), r_full_p, torch.zeros_like(r_full_p))

    act_cols = torch.from_numpy(_map_ppo_item_actions(sub, max_sh, enable_wait)).to(device)
    dummy_z = torch.zeros(B_m, dtype=torch.float32, device=device)
    loss_out = compute_mp_ppo_losses(
        a_logits,
        dummy_z,
        dummy_z,
        actions=act_cols,
        logp_old=torch.tensor([it.logp_old for it in sub], dtype=torch.float32, device=device),
        advantages=dummy_z,
        returns=dummy_z,
        values_old=dummy_z,
        win_target=dummy_z,
        win_mask=torch.zeros(B_m, dtype=torch.bool, device=device),
        pol_mask=torch.ones(B_m, dtype=torch.bool, device=device),
        val_mask=torch.zeros(B_m, dtype=torch.bool, device=device),
        n_replaced=0,
        cfg=ppo_loss_cfg,
        ref_probs=ref_p_t,
        kl_action_mask=kl_act_m,
        kl_step_mask=kl_step_m,
        vote_step_mask=vote_step_m,
        kl_beta_override=0.0,
        kl_mp_actions_beta_override=0.0,
        ref_mp_mass=ref_mp_mass_t,
        ref_probs_full=ref_p_full_t,
        behavior_temp=behav_temp_t,
        behavior_eps=behav_eps_t,
    )
    kl0_val = float(loss_out.kl_init_loss.item()) if kl_solo_active else 0.0
    kl_mp_val = float(loss_out.kl_mp_loss.item()) if (kl_mp_active and loss_out.kl_mp_loss is not None) else 0.0
    return kl0_val, kl_mp_val


def save_mp_m2_resume_state(
    out_path: Path,
    student: MultiSeatSpireStudent,
    ema_net: MultiSeatSpireStudent,
    critic: CentralizedTeamCritic,
    actor_opt: torch.optim.Optimizer | None,
    critic_opt: torch.optim.Optimizer | None,
    tok: Tokenizer,
    *,
    phase: str,
    warmup_step: int,
    warmup_urows: int,
    warmup_done: bool,
    warmup_ev: float,
    step: int,
    opt_step: int,
    urows: int,
    next_milestone_idx: int,
    lr_mult: float,
    wall_s_accum: float,
    init_wait_logit_bias: float,
    old_ckpt_pool: OldCkptPoolProtocol | None,
    pool_stats: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Atomically save full FP32 M2 actor + EMA + centralized critic + optimizers + cursors."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": MP_M2_RESUME_FORMAT,
        "phase": str(phase),
        "student_config": student.base.cfg.to_dict(),
        "multi_seat_config": student.mp_cfg.to_dict(),
        "critic_config": critic.cfg.to_dict(),
        "tokenizer_config": dataclasses.asdict(tok.config),
        "vocab_hash": tok.vocab.hash,
        "student_state_dict": {k.removeprefix("_orig_mod."): v.detach().cpu() for k, v in student.state_dict().items()},
        "ema_state_dict": {k.removeprefix("_orig_mod."): v.detach().cpu() for k, v in ema_net.state_dict().items()},
        "critic_state_dict": {k.removeprefix("_orig_mod."): v.detach().cpu() for k, v in critic.state_dict().items()},
        "actor_opt_state_dict": actor_opt.state_dict() if actor_opt is not None else None,
        "critic_opt_state_dict": critic_opt.state_dict() if critic_opt is not None else None,
        "warmup_step": int(warmup_step),
        "warmup_urows": int(warmup_urows),
        "warmup_done": bool(warmup_done),
        "warmup_ev": float(warmup_ev),
        "step": int(step),
        "opt_step": int(opt_step),
        "urows": int(urows),
        "next_milestone_idx": int(next_milestone_idx),
        "lr_mult": float(lr_mult),
        "wall_s_accum": float(wall_s_accum),
        "init_wait_logit_bias": float(init_wait_logit_bias),
        "old_ckpt_pool_state": old_ckpt_pool.state_dict() if old_ckpt_pool is not None else None,
        "pool_stats": dict(pool_stats),
        "extra": dict(extra or {}),
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, out_path)


def _pack_ref_probs_tensor(
    items: Sequence[MpPPOStepItem],
    max_sh: int,
    has_wait: bool,
    device: torch.device,
    use_cuda: bool,
) -> torch.Tensor | None:
    """Pack per-item `ref_probs` into `[B, max_sh (+1)]` fp32 tensor, or None if any item lacks ref_probs."""
    if any(it.ref_probs is None for it in items):
        return None
    B = len(items)
    cols = max_sh + (1 if has_wait else 0)
    arr = np.zeros((B, cols), dtype=np.float32)
    for i, it in enumerate(items):
        rp = it.ref_probs
        assert rp is not None
        na = min(int(it.n_actions), max_sh)
        if na > 0:
            arr[i, :na] = rp[:na]
        if has_wait and len(rp) > int(it.n_actions):
            arr[i, max_sh] = float(rp[int(it.n_actions)])
    t = torch.from_numpy(arr)
    if use_cuda:
        t = t.pin_memory()
    return t.to(device, non_blocking=use_cuda)


def _pack_ref_mp_mass_tensor(
    items: Sequence[MpPPOStepItem],
    device: torch.device,
    use_cuda: bool,
) -> torch.Tensor | None:
    """Pack per-item cached `ref_mp_mass` into `[B]` fp32 tensor (`-1.0` where absent), or None if all absent."""
    vals = [float(getattr(it, "ref_mp_mass", -1.0)) for it in items]
    if not any(v >= 0.0 for v in vals):
        return None
    t = torch.tensor(vals, dtype=torch.float32)
    if use_cuda:
        t = t.pin_memory()
    return t.to(device, non_blocking=use_cuda)


def _pack_ref_probs_full_tensor(
    items: Sequence[MpPPOStepItem],
    max_sh: int,
    has_wait: bool,
    device: torch.device,
    use_cuda: bool,
) -> torch.Tensor | None:
    """Pack per-item cached `ref_probs_full` (pure-MP vote screens) into `[B, cols]` fp32, or None if all absent."""
    if not any(getattr(it, "ref_probs_full", None) is not None for it in items):
        return None
    B = len(items)
    cols = max_sh + (1 if has_wait else 0)
    arr = np.zeros((B, cols), dtype=np.float32)
    for i, it in enumerate(items):
        rp = getattr(it, "ref_probs_full", None)
        if rp is None:
            continue
        na = min(int(it.n_actions), max_sh)
        if na > 0:
            arr[i, :na] = rp[:na]
        if has_wait and len(rp) > int(it.n_actions):
            arr[i, max_sh] = float(rp[int(it.n_actions)])
    t = torch.from_numpy(arr)
    if use_cuda:
        t = t.pin_memory()
    return t.to(device, non_blocking=use_cuda)


def _map_ppo_item_actions(
    items: Sequence[MpPPOStepItem],
    max_sh: int,
    has_wait: bool,
) -> np.ndarray:
    cols = np.empty(len(items), dtype=np.int64)
    for i, it in enumerate(items):
        if has_wait and it.action == int(it.n_actions):
            cols[i] = max_sh
        else:
            cols[i] = int(it.action)
    return cols


# --------------------------------------------------------------------------- Legacy Single-Process M2 Loop (test_mp_train.py)


def run_m2_training(
    student: MultiSeatSpireStudent,
    critic: CentralizedTeamCritic,
    tokenizer: Tokenizer,
    env: MpEnvProtocol,
    cfg: MpPPOConfig,
    *,
    ref_student: MultiSeatSpireStudent | None = None,
) -> dict[str, Any]:
    """Run legacy single-process M2 CTDE PPO loop (preserved for `test_mp_train.py` CPU smoke)."""
    dev = torch.device(cfg.device)
    student = student.to(dev)
    critic = critic.to(dev)
    use_cuda = dev.type == "cuda"
    use_bf16 = bool(cfg.bf16 and use_cuda)

    if ref_student is None and float(cfg.kl_init_beta) > 0.0:
        ref_student = _make_ref_student(student, device=dev, bf16=use_bf16)

    actor_opt = torch.optim.AdamW(
        student.parameters(),
        lr=cfg.actor_lr,
        weight_decay=cfg.weight_decay,
        fused=use_cuda,
    )
    critic_opt = torch.optim.AdamW(
        critic.parameters(),
        lr=cfg.critic_lr,
        weight_decay=cfg.weight_decay,
        fused=use_cuda,
    )
    ema_shadow: dict[str, torch.Tensor] = {
        k: v.detach().float().clone() for k, v in student.state_dict().items()
    }

    old_ckpts: deque[MultiSeatSpireStudent] = deque(maxlen=max(1, cfg.old_ckpt_pool_size))
    snap0 = copy.deepcopy(student).eval()
    for p in snap0.parameters():
        p.requires_grad_(False)
    old_ckpts.append(snap0)

    rng = np.random.default_rng(cfg.seed + 4242)
    history: list[dict[str, Any]] = []
    ep_cursor = 0
    t0 = time.perf_counter()

    log_fh = cfg.log_path.open("a", encoding="utf-8") if cfg.log_path is not None else None
    try:
        for update in range(1, cfg.total_updates + 1):
            rb = collect_mp_rollouts(
                env,
                student,
                tokenizer,
                n_episodes=cfg.episodes_per_update,
                n_seats_choices=cfg.n_seats_choices,
                n_seats_probs=(
                    cfg.n_seats_probs
                    if (cfg.n_seats_probs is not None and len(cfg.n_seats_probs) == len(cfg.n_seats_choices))
                    else None
                ),
                aux_cfg=cfg.aux_cfg,
                comm_on_prob=cfg.comm_on_prob,
                policy_temp=cfg.policy_temp,
                gamma=cfg.gamma,
                gae_lam=cfg.gae_lam,
                critic=critic,
                old_ckpts=list(old_ckpts),
                device=dev,
                bf16=use_bf16,
                seed=cfg.seed + update * 7919,
                episode_id_start=ep_cursor,
                enable_wait=cfg.enable_wait,
            )
            ep_cursor += len(rb.episodes)
            steps = list(rb.steps)
            n = len(steps)
            if n == 0:
                continue

            is_rep_all = np.asarray([s.is_replaced for s in steps], dtype=np.bool_)
            n_leg_all = np.asarray([s.n_legal for s in steps], dtype=np.int64)
            pol_mask_all = (~is_rep_all) & (n_leg_all > 1)
            raw_adv = np.asarray([s.advantage for s in steps], dtype=np.float32)
            norm_adv = (
                normalize_advantages_masked(raw_adv, pol_mask_all)
                if cfg.adv_norm
                else np.where(pol_mask_all, raw_adv, 0.0)
            )

            pg_losses: list[float] = []
            kl_init_losses: list[float] = []
            vf_losses: list[float] = []
            bce_losses: list[float] = []
            ents: list[float] = []
            kls: list[float] = []
            clips: list[float] = []
            actor_gnorms: list[float] = []
            critic_gnorms: list[float] = []
            early_stopped = False
            epochs_done = 0

            student.train()
            critic.train()
            mbs = max(1, min(cfg.minibatch_size, n))

            for ep in range(cfg.ppo_epochs):
                epochs_done = ep + 1
                perm = rng.permutation(n)
                ep_kls: list[float] = []

                for lo in range(0, n, mbs):
                    mb_idx = perm[lo : lo + mbs]
                    mb_steps: list[MpStepRecord] = [steps[int(i)] for i in mb_idx]

                    seat_batch = tokenizer.collate([s.seat_sample for s in mb_steps])
                    seat_batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in seat_batch.items()}
                    max_sh = int(seat_batch["act_mask"].shape[1])
                    has_wait = any(s.seat_extras.wait_legal is not None for s in mb_steps)
                    mp_ex = collate_mp_extras(
                        [s.seat_extras for s in mb_steps],
                        tokenizer.layout,
                        max_sh,
                        device=dev,
                        force_wait_slot=has_wait,
                    )
                    actor_logits = student.policy(seat_batch, mp_ex, bf16=use_bf16)

                    ref_logits: torch.Tensor | None = None
                    if ref_student is not None and float(cfg.kl_init_beta) > 0.0:
                        with torch.no_grad():
                            ref_logits = ref_student.policy(seat_batch, mp_ex, bf16=use_bf16)

                    team_batch = tokenizer.collate([s.team_sample for s in mb_steps])
                    team_batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in team_batch.items()}
                    crit_ex = collate_team_critic_extras(
                        [s.n_seats for s in mb_steps],
                        [s.team_priv_opts for s in mb_steps],
                        tokenizer.layout,
                        device=dev,
                    )
                    c_out = critic.forward(team_batch, crit_ex, bf16=use_bf16)

                    act_cols = map_step_actions_to_batch_cols(mb_steps, max_sh, has_wait)
                    mb_pol = pol_mask_all[mb_idx]
                    mb_rep = is_rep_all[mb_idx]
                    loss_out = compute_mp_ppo_losses(
                        actor_logits,
                        c_out.value,
                        c_out.pwin_logit,
                        actions=torch.from_numpy(act_cols).to(dev),
                        logp_old=torch.tensor([s.logp_old for s in mb_steps], dtype=torch.float32, device=dev),
                        advantages=torch.from_numpy(norm_adv[mb_idx]).to(dev),
                        returns=torch.tensor([s.ret for s in mb_steps], dtype=torch.float32, device=dev),
                        values_old=torch.tensor([s.value_old for s in mb_steps], dtype=torch.float32, device=dev),
                        win_target=torch.tensor([s.win for s in mb_steps], dtype=torch.float32, device=dev),
                        win_mask=torch.tensor([s.win_mask for s in mb_steps], dtype=torch.bool, device=dev),
                        pol_mask=torch.from_numpy(mb_pol).to(dev),
                        val_mask=torch.ones(len(mb_steps), dtype=torch.bool, device=dev),
                        n_replaced=int(mb_rep.sum()),
                        cfg=cfg,
                        ref_logits=ref_logits,
                        behavior_temp=float(cfg.policy_temp),
                        value_norm=critic.value_norm,
                    )

                    if not (torch.isfinite(loss_out.actor_loss) and torch.isfinite(loss_out.critic_loss)):
                        raise FloatingPointError(
                            f"Non-finite M2 PPO loss at update {update}: actor={loss_out.actor_loss}, critic={loss_out.critic_loss}"
                        )

                    if loss_out.n_pol_steps > 0:
                        actor_opt.zero_grad(set_to_none=True)
                        loss_out.actor_loss.backward()
                        a_gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm).item())
                        if not math.isfinite(a_gn):
                            raise FloatingPointError(f"Non-finite actor grad_norm at update {update}: {a_gn}")
                        actor_opt.step()
                        actor_gnorms.append(a_gn)

                    critic_opt.zero_grad(set_to_none=True)
                    loss_out.critic_loss.backward()
                    c_gn = float(torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm).item())
                    if not math.isfinite(c_gn):
                        raise FloatingPointError(f"Non-finite critic grad_norm at update {update}: {c_gn}")
                    critic_opt.step()
                    critic_gnorms.append(c_gn)

                    pg_losses.append(float(loss_out.pg_loss.item()))
                    kl_init_losses.append(float(loss_out.kl_init_loss.item()))
                    vf_losses.append(float(loss_out.vf_loss.item()))
                    bce_losses.append(float(loss_out.win_bce_loss.item()))
                    ents.append(float(loss_out.entropy.item()))
                    kl_v = float(loss_out.approx_kl.item())
                    kls.append(kl_v)
                    ep_kls.append(kl_v)
                    clips.append(float(loss_out.clipfrac.item()))

                if cfg.target_kl > 0.0 and ep_kls and float(np.mean(ep_kls)) > cfg.target_kl:
                    early_stopped = True
                    break

            _update_ema(student, ema_shadow, cfg.ema_decay)

            if cfg.snapshot_interval > 0 and (update % cfg.snapshot_interval == 0):
                snap = copy.deepcopy(student).eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                old_ckpts.append(snap)

            rec = {
                "update": update,
                "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "kl_init_loss": float(np.mean(kl_init_losses)) if kl_init_losses else 0.0,
                "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
                "win_bce_loss": float(np.mean(bce_losses)) if bce_losses else 0.0,
                "entropy": float(np.mean(ents)) if ents else 0.0,
                "approx_kl": float(np.mean(kls)) if kls else 0.0,
                "clipfrac": float(np.mean(clips)) if clips else 0.0,
                "actor_gnorm": float(np.mean(actor_gnorms)) if actor_gnorms else 0.0,
                "critic_gnorm": float(np.mean(critic_gnorms)) if critic_gnorms else 0.0,
                "epochs_done": epochs_done,
                "early_stopped": early_stopped,
                "n_steps": n,
                "n_pol_steps": int(pol_mask_all.sum()),
                "n_replaced_steps": int(is_rep_all.sum()),
                "old_ckpt_pool": len(old_ckpts),
                "rollout": rb.stats(),
            }
            history.append(rec)
            if log_fh is not None:
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    vfs = [h["vf_loss"] for h in history]
    rets = [h["rollout"]["mean_return"] for h in history]
    k = max(1, min(5, len(history) // 2)) if history else 1
    return {
        "mode": "M2_CTDE_PPO",
        "updates": len(history),
        "wall_s": round(time.perf_counter() - t0, 3),
        "vf_loss_first": float(np.mean(vfs[:k])) if vfs else 0.0,
        "vf_loss_last": float(np.mean(vfs[-k:])) if vfs else 0.0,
        "mean_return_first": float(np.mean(rets[:k])) if rets else 0.0,
        "mean_return_last": float(np.mean(rets[-k:])) if rets else 0.0,
        "total_steps": sum(h["n_steps"] for h in history),
        "total_pol_steps": sum(h["n_pol_steps"] for h in history),
        "total_replaced_steps": sum(h["n_replaced_steps"] for h in history),
        "comm_on_frac": float(np.mean([h["rollout"]["comm_on_frac"] for h in history])) if history else 0.0,
        "history": history,
    }


# --------------------------------------------------------------------------- Full High-Throughput M2 CTDE PPO Trainer


def run_m2_full(args: argparse.Namespace) -> int:
    """Full M2 CTDE PPO training loop (Phase M2-V0 Value Warmup -> Phase M2-PPO + KL Anchor)."""
    dev = torch.device(args.device)
    use_cuda = dev.type == "cuda"
    use_bf16 = bool(args.bf16 and use_cuda)
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_num_threads(1)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "train_mp_m2.jsonl"
    resume_state_path = ckpt_dir / "latest_resume_state.pt"

    if args.pid_file:
        pf = Path(args.pid_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(f"{os.getpid()}\n", encoding="utf-8")

    sigterm_received = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal sigterm_received
        sigterm_received = True
        print(f"[mp-m2] Received signal {signum}; will save resume state and exit cleanly.", flush=True)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    vocab_dir = Path(args.vocab_dir)
    enable_wait = bool(args.enable_wait)
    mp_cfg = MultiSeatConfig(
        comm_top_k=3,
        use_rel_seat=True,
        use_rel_intent_dmg=True,
        use_coop_screen=True,
        use_seat_count_film=True,
        use_comm=True,
        use_wait_action=enable_wait,
    )

    # 1. Load initial student (accepts BOTH solo spire_e2e_student/1 and M1 mp_spire_student/1)
    t_boot0 = time.perf_counter()
    if not args.student_ckpt:
        raise ValueError("--student-ckpt is required (e.g. B2 12.3M solo ckpt or M1 multiplayer ckpt)")
    student, tok, _vocab, catalog, ck_info = load_mp_student_from_ckpt(
        Path(args.student_ckpt),
        vocab_dir,
        mp_cfg=mp_cfg,
        weights_key=args.student_weights,
        device=dev,
    )
    student.base.bag_atomic = use_cuda

    # Check if resuming before finalizing init_wait_logit_bias & ref_student
    resume_path = Path(args.resume_ckpt) if args.resume_ckpt else None
    rck: dict[str, Any] | None = None
    if resume_path is not None and resume_path.is_file():
        rck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if int(rck.get("vocab_hash", tok.vocab.hash)) != int(tok.vocab.hash):
            raise ValueError("Resume checkpoint vocab_hash mismatch!")

    need_wait_calib = False
    if enable_wait:
        if rck is not None and "init_wait_logit_bias" in rck:
            init_wait_bias = float(rck["init_wait_logit_bias"])
            with torch.no_grad():
                student.wait_logit_bias.fill_(init_wait_bias)
        elif args.wait_logit_bias is not None:
            apply_wait_logit_bias(student, float(args.wait_logit_bias), only_if_zero=True)
            init_wait_bias = float(student.wait_logit_bias.item())
        else:
            # Auto-calibrate on real combat samples after MpPPOEnvPool boots (Audit §4.3)
            need_wait_calib = True
            apply_wait_logit_bias(student, float(args.wait_fallback_bias), only_if_zero=True)
            init_wait_bias = float(student.wait_logit_bias.item())
    else:
        init_wait_bias = float(student.wait_logit_bias.item())

    # Frozen reference policy pi_0 for Reverse-KL anchor (built BEFORE loading resumed actor weights!)
    kl_ramp_start = max(0, int(args.kl_ramp_start_update))
    kl_ramp_updates = max(0, int(args.kl_ramp_updates))
    kl_ramp_active = (kl_ramp_start > 0) or (kl_ramp_updates > 0)
    kl_mp_beta_target = max(0.0, float(args.kl_mp_actions_beta))
    kl_solo_target_active = (
        float(args.kl_init_beta) > 0.0
        if kl_ramp_active
        else max(float(args.kl_init_beta), float(args.kl_init_beta_end)) > 0.0
    )
    kl_mp_target_active = kl_mp_beta_target > 0.0
    kl_active = kl_solo_target_active or kl_mp_target_active
    ref_student: MultiSeatSpireStudent | None = (
        _make_ref_student(student, device=dev, bf16=use_bf16) if kl_active else None
    )

    kl_sched_desc = (
        f"ramp(S={kl_ramp_start},N={kl_ramp_updates},solo=0->{args.kl_init_beta},mp=0->{kl_mp_beta_target})"
        if kl_ramp_active
        else f"legacy(solo={args.kl_init_beta}->{args.kl_init_beta_end},mp={kl_mp_beta_target})"
    )
    print(
        f"[mp-m2] Loaded init student from {args.student_ckpt} ({ck_info['format']}, key={ck_info['weights_key']}): "
        f"base={ck_info['base_params']/1e6:.2f}M + new_mp={ck_info['new_mp_params']/1e6:.2f}M "
        f"= {ck_info['total_params']/1e6:.2f}M | enable_wait={enable_wait} "
        f"(wait_bias={'auto_calib' if need_wait_calib else f'{init_wait_bias:.2f}'}) "
        f"| kl={kl_sched_desc} "
        f"| policy_temp={args.policy_temp} (vote={args.vote_policy_temp})",
        flush=True,
    )

    ema_net = copy.deepcopy(student).to(dev).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    # 2. Build CentralizedTeamCritic (Item #5: reuse student backbone + ValueNorm OR HL-Gauss 51 bins)
    rck_extra = rck.get("extra", {}) if isinstance(rck, dict) else {}
    use_critic_from_student = (
        bool(rck_extra.get("critic_init_from_student", bool(args.critic_init_from_student)))
        if rck is not None
        else bool(args.critic_init_from_student)
    )
    critic_freeze_bb = bool(args.critic_freeze_backbone)
    critic_unfreeze_top_k = int(args.critic_unfreeze_top_k)
    if critic_unfreeze_top_k < 0:
        raise ValueError(f"--critic-unfreeze-top-k must be >= 0 (got {critic_unfreeze_top_k})")
    freeze_actor_base = bool(args.freeze_actor_base)
    critic_value_bins = (
        int(rck_extra.get("critic_value_bins", int(args.critic_value_bins)))
        if rck is not None
        else int(args.critic_value_bins)
    )
    critic_value_vmin = (
        float(rck_extra.get("critic_value_vmin", float(args.critic_value_vmin)))
        if rck is not None
        else float(args.critic_value_vmin)
    )
    critic_value_vmax = (
        float(rck_extra.get("critic_value_vmax", float(args.critic_value_vmax)))
        if rck is not None
        else float(args.critic_value_vmax)
    )
    critic_value_sigma = (
        float(rck_extra.get("critic_value_sigma", float(args.critic_value_sigma)))
        if rck is not None
        else float(args.critic_value_sigma)
    )
    use_value_norm = (
        bool(rck_extra.get("use_value_norm", not bool(args.no_value_norm)))
        if rck is not None
        else (not bool(args.no_value_norm))
    )
    if critic_value_bins > 0 and use_value_norm:
        print(
            f"[mp-m2] HL-Gauss enabled (bins={critic_value_bins}, support=[{critic_value_vmin}, {critic_value_vmax}], "
            f"sigma={critic_value_sigma}); auto-disabling ValueNorm (mutually exclusive with HL-Gauss).",
            flush=True,
        )
        use_value_norm = False
    if use_critic_from_student:
        critic = CentralizedTeamCritic.from_student(
            student,
            tok.layout,
            catalog,
            freeze_backbone=critic_freeze_bb,
            unfreeze_top_k=critic_unfreeze_top_k,
            use_value_norm=use_value_norm,
            value_bins=critic_value_bins,
            value_vmin=critic_value_vmin,
            value_vmax=critic_value_vmax,
            value_sigma=critic_value_sigma,
        ).to(dev)
        critic_cfg = critic.cfg
    else:
        if rck is not None and isinstance(rck.get("critic_config"), dict):
            critic_cfg = StudentConfig.from_dict(rck["critic_config"])
        else:
            critic_cfg = StudentConfig(
                dim=int(args.critic_dim),
                n_layers=int(args.critic_layers),
                n_heads=int(args.critic_heads),
                ffn=int(args.critic_ffn),
                head_hidden=max(64, int(args.critic_dim) // 2),
                value_layers=1,
                d_id=max(64, int(args.critic_dim) // 2),
                d_static=max(32, int(args.critic_dim) // 4),
                promote_powers=True,
                use_clean_mech=True,
                use_structured_obs=True,
                use_public_inputs_v2=True,
            )
        critic = CentralizedTeamCritic(
            tok.layout,
            catalog,
            critic_cfg,
            freeze_backbone=critic_freeze_bb,
            unfreeze_top_k=critic_unfreeze_top_k,
            use_value_norm=use_value_norm,
            value_bins=critic_value_bins,
            value_vmin=critic_value_vmin,
            value_vmax=critic_value_vmax,
            value_sigma=critic_value_sigma,
        ).to(dev)
    critic.encoder.bag_atomic = use_cuda
    n_c_bb_train = sum(p.numel() for p in critic.backbone_parameters() if p.requires_grad)
    hl_desc = (
        f"hl_gauss={critic.value_bins}@[{critic.value_vmin},{critic.value_vmax}]/sig={critic.value_sigma}"
        if critic.value_bins > 0
        else f"scalar(value_norm={use_value_norm})"
    )
    print(
        f"[mp-m2] Built CentralizedTeamCritic: {critic.n_params/1e6:.2f}M params "
        f"(from_student={use_critic_from_student}, freeze_bb={critic_freeze_bb}, "
        f"unfreeze_top_k={critic.unfreeze_top_k}, bb_train={n_c_bb_train/1e6:.2f}M, "
        f"bb_lr_scale={args.critic_backbone_lr_scale}, value_head={hl_desc}, "
        f"dim={critic_cfg.dim}, layers={critic_cfg.n_layers}, heads={critic_cfg.n_heads}, ffn={critic_cfg.ffn})",
        flush=True,
    )

    # Phase-2 throughput flags (ALL default OFF)
    use_sync_free = bool(args.sync_free)
    use_bf16_rollout_infer = bool(args.bf16_rollout_infer)
    use_pin_extras = bool(args.pin_extras)
    learn_len_bucket_pad = max(0, int(args.learn_len_bucket_pad))
    use_critic_share_trunk = bool(args.critic_share_actor_trunk)
    if use_critic_share_trunk and (
        (not bool(args.packed)) or (not bool(critic.freeze_backbone)) or int(critic.unfreeze_top_k) <= 0
    ):
        raise ValueError(
            "--critic-share-actor-trunk requires --packed, --critic-freeze-backbone, and --critic-unfreeze-top-k > 0"
        )
    share_trunk_layer_idx: int | None = (
        len(student.base.blocks) - int(critic.unfreeze_top_k) if use_critic_share_trunk else None
    )

    # Optional opt-in torch.compile (default OFF; wraps forward callables cleanly without mutating state_dict keys)
    use_compile = bool(args.compile)
    _compile_warned = False
    _compiled_actor_fwd = None
    _compiled_critic_fwd = None
    if use_compile:
        try:
            def _actor_fwd_raw(sb: dict[str, torch.Tensor], me: Any, meta: Any = None) -> torch.Tensor:
                if args.packed:
                    z_out, _, _ = forward_mp_student_packed(
                        student, sb, me, meta=meta, bf16=use_bf16, sync_free=use_sync_free
                    )
                    return z_out
                return student.policy(sb, me, bf16=use_bf16)

            def _critic_fwd_raw(tb: dict[str, torch.Tensor], ce: Any, meta: Any = None) -> Any:
                if args.packed:
                    return forward_team_critic_packed(
                        critic, tb, ce, meta=meta, bf16=use_bf16, sync_free=use_sync_free
                    )
                return critic.forward(tb, ce, bf16=use_bf16)

            _compiled_actor_fwd = torch.compile(_actor_fwd_raw, dynamic=True)
            _compiled_critic_fwd = torch.compile(_critic_fwd_raw, dynamic=True)
            print("[mp-m2] Enabled torch.compile(dynamic=True) for actor & critic learn forwards.", flush=True)
        except Exception as exc:
            print(f"[mp-m2] WARN: torch.compile setup failed ({exc}); falling back to eager.", flush=True)
            _compiled_actor_fwd = None
            _compiled_critic_fwd = None

    def _run_actor_learn_fwd(
        sb: dict[str, torch.Tensor], me: Any, meta: Any = None
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        nonlocal _compiled_actor_fwd, _compile_warned
        if share_trunk_layer_idx is not None:
            z_out, _, _, shared_pack = forward_mp_student_packed(
                student,
                sb,
                me,
                meta=meta,
                bf16=use_bf16,
                sync_free=use_sync_free,
                return_hidden_after_layer=share_trunk_layer_idx,
            )
            return z_out, shared_pack
        if _compiled_actor_fwd is not None:
            try:
                return _compiled_actor_fwd(sb, me, meta), None
            except Exception as exc:
                if not _compile_warned:
                    print(f"[mp-m2] WARN: torch.compile actor forward failed ({exc}); falling back to eager.", flush=True)
                    _compile_warned = True
                _compiled_actor_fwd = None
        if args.packed:
            z_out, _, _ = forward_mp_student_packed(
                student, sb, me, meta=meta, bf16=use_bf16, sync_free=use_sync_free
            )
            return z_out, None
        return student.policy(sb, me, bf16=use_bf16), None

    def _run_critic_learn_fwd(
        tb: dict[str, torch.Tensor],
        ce: Any,
        meta: Any = None,
        shared_pack: dict[str, Any] | None = None,
    ) -> Any:
        nonlocal _compiled_critic_fwd, _compile_warned
        if shared_pack is not None:
            return forward_team_critic_packed(
                critic,
                tb,
                ce,
                bf16=use_bf16,
                sync_free=use_sync_free,
                shared_trunk_pack=shared_pack,
            )
        if _compiled_critic_fwd is not None:
            try:
                return _compiled_critic_fwd(tb, ce, meta)
            except Exception as exc:
                if not _compile_warned:
                    print(f"[mp-m2] WARN: torch.compile critic forward failed ({exc}); falling back to eager.", flush=True)
                    _compile_warned = True
                _compiled_critic_fwd = None
        if args.packed:
            return forward_team_critic_packed(
                critic, tb, ce, meta=meta, bf16=use_bf16, sync_free=use_sync_free
            )
        return critic.forward(tb, ce, bf16=use_bf16)

    # 3. Auxiliary AI mixture + FCP Stratified Permanent Pool + Biased/Impatient Teammates + NAHT (Item #6 & Addendum #4)
    aux_eps = float(args.aux_eps_prob)
    aux_sub = float(args.aux_subopt_prob)
    aux_old = float(args.aux_old_ckpt_prob)
    aux_biased = float(args.aux_biased_prob)
    aux_imp = float(args.aux_impatient_prob)
    naht_random_k = bool(args.naht_random_k)
    aux_cur = 1.0 - (aux_eps + aux_sub + aux_old + aux_biased + aux_imp)
    if aux_cur < -1e-6 or min(aux_eps, aux_sub, aux_old, aux_biased, aux_imp) < 0.0:
        raise ValueError(
            f"Invalid aux probabilities: eps={aux_eps}, subopt={aux_sub}, old_ckpt={aux_old}, "
            f"biased={aux_biased}, impatient={aux_imp} (sum must be <= 1.0)"
        )
    aux_cur = max(0.0, aux_cur)
    if aux_eps == 0.0 and aux_sub == 0.0 and aux_old == 0.0 and aux_biased == 0.0 and aux_imp == 0.0:
        aux_cfg = CLEAN_AUX_CFG
    else:
        aux_cfg = AuxScheduleConfig(
            p_current=aux_cur,
            p_eps_random=aux_eps,
            p_suboptimal=aux_sub,
            p_old_ckpt=aux_old,
            p_biased=aux_biased,
            p_impatient=aux_imp,
            eps_choices=_parse_float_tuple(args.aux_eps_choices),
            suboptimal_temp=float(args.aux_subopt_temp),
            biased_logit_delta=float(args.aux_biased_delta),
            naht_random_k=naht_random_k,
        )

    fcp_m2_milestones = _parse_int_tuple(args.fcp_m2_milestones_urows) if args.fcp_m2_milestones_urows else ()
    old_ckpt_pool: OldCkptPool | None = None
    if aux_old > 0.0:
        if bool(args.no_fcp_pool):
            old_ckpt_pool = OldCkptPool(
                pool_dir=ckpt_dir / "old_pool",
                max_size=int(args.old_ckpt_pool_size),
                device=dev,
                bf16_mem=use_bf16,
                keep_on_device=False,
            )
        else:
            old_ckpt_pool = FCPStratifiedCkptPool(
                pool_dir=ckpt_dir / "old_pool",
                max_size=int(args.old_ckpt_pool_size),
                device=dev,
                bf16_mem=use_bf16,
                keep_on_device=False,
            )

    # 4. Restore resume state if provided
    warmup_step = 0
    warmup_urows = 0
    warmup_done = int(args.value_warmup_steps) <= 0
    warmup_ev = 0.0
    step = 0
    opt_step = 0
    urows = 0
    next_milestone_idx = 1
    lr_mult = 1.0
    wall_s_accum = 0.0
    resumed = False
    resumed_phase: str | None = None
    resumed_actor_opt_sd: dict[str, Any] | None = None
    resumed_critic_opt_sd: dict[str, Any] | None = None

    if rck is not None:
        student.load_mp_state_dict(rck["student_state_dict"], strict_base=True)
        ema_net.load_mp_state_dict(rck["ema_state_dict"], strict_base=True)
        critic.load_state_dict(rck["critic_state_dict"], strict=True)
        resumed_phase = str(rck.get("phase", "ppo"))
        warmup_step = int(rck.get("warmup_step", 0))
        warmup_urows = int(rck.get("warmup_urows", 0))
        warmup_done = bool(rck.get("warmup_done", int(args.value_warmup_steps) <= 0))
        warmup_ev = float(rck.get("warmup_ev", 0.0))
        step = int(rck.get("step", 0))
        opt_step = int(rck.get("opt_step", 0))
        urows = int(rck.get("urows", 0))
        next_milestone_idx = int(
            rck.get("next_milestone_idx", max(1, (urows // max(1, int(args.milestone_urows))) + 1))
        )
        lr_mult = float(rck.get("lr_mult", 1.0))
        wall_s_accum = float(rck.get("wall_s_accum", 0.0))
        resumed_actor_opt_sd = rck.get("actor_opt_state_dict")
        resumed_critic_opt_sd = rck.get("critic_opt_state_dict")
        if old_ckpt_pool is not None and isinstance(rck.get("old_ckpt_pool_state"), dict):
            old_ckpt_pool.load_state_dict(
                rck["old_ckpt_pool_state"], student_template=student, device=dev
            )
        resumed = True
        print(
            f"[mp-m2] RESUMED from {resume_path}: phase={resumed_phase} warmup_done={warmup_done} "
            f"(v0_step={warmup_step} ev={warmup_ev:.3f}) ppo_step={step} urows={urows:,} "
            f"lr_mult={lr_mult:.3f}",
            flush=True,
        )

    # Seed FCP permanent tiers (solo_b2, m1_final) before starting rollout pool
    if isinstance(old_ckpt_pool, FCPStratifiedCkptPool):
        if args.fcp_b2_ckpt and Path(args.fcp_b2_ckpt).is_file() and not old_ckpt_pool.has_tier("solo_b2"):
            old_ckpt_pool.add_permanent_ckpt("solo_b2", Path(args.fcp_b2_ckpt), student_template=student)
        elif (not resumed) and ck_info["format"] != MP_STUDENT_FORMAT and not old_ckpt_pool.has_tier("solo_b2"):
            old_ckpt_pool.add_permanent_ckpt("solo_b2", student, step=0, urows=0)
        if args.fcp_m1_ckpt and Path(args.fcp_m1_ckpt).is_file() and not old_ckpt_pool.has_tier("m1_final"):
            old_ckpt_pool.add_permanent_ckpt("m1_final", Path(args.fcp_m1_ckpt), student_template=student)
        elif (not resumed) and ck_info["format"] == MP_STUDENT_FORMAT and not old_ckpt_pool.has_tier("m1_final"):
            old_ckpt_pool.add_permanent_ckpt("m1_final", student, step=0, urows=0)
        if len(old_ckpt_pool) == 0:
            old_ckpt_pool.add_snapshot(student, step=step, urows=urows)
        print(
            f"[mp-m2] FCP Stratified Pool ready: total={len(old_ckpt_pool)} "
            f"permanent_tiers={list(old_ckpt_pool.permanent_tiers)}",
            flush=True,
        )
    elif old_ckpt_pool is not None and len(old_ckpt_pool) == 0:
        old_ckpt_pool.add_snapshot(student, step=step, urows=urows)

    # 5. Boot multiprocess MpPPOEnvPool
    seat_choices = _parse_int_tuple(args.seat_choices)
    seat_probs = _parse_float_tuple(args.seat_probs)
    assert len(seat_choices) == len(seat_probs), "seat-choices and seat-probs must have equal length"

    panel_dirs = tuple(
        p
        for p in (
            Path(args.panel_dir) if args.panel_dir else None,
            default_coop_panels_dir(),
            default_coop_panels_dir(),
        )
        if p is not None and p.is_dir()
    )
    eff_ooc_temp: float | None = (
        float(args.ooc_temperature)
        if args.ooc_temperature is not None
        else (1.0 if (args.combat_temperature is not None or bool(args.exploration_by_kind)) else None)
    )
    pool_cfg = MpPPOPoolConfig(
        host_cmd=str(args.host_cmd),
        vocab_dir=vocab_dir,
        panel_dirs=panel_dirs,
        n_workers=int(args.workers),
        envs_per_worker=int(args.envs_per_worker),
        n_seats_choices=seat_choices,
        n_seats_probs=seat_probs,
        comm_on_prob=float(args.comm_on_prob),
        enable_wait=enable_wait,
        ascension=int(args.ascension),
        flags=int(args.flags),
        max_host_steps=int(args.max_host_steps),
        use_cycle_ban=(not bool(args.no_cycle_ban)),
        mask_dominated_potion_discard=(not bool(args.no_mask_dominated_potion_discard)),
        skip_forced_single=(not bool(args.no_skip_forced)),
        stagger_sec=float(args.stagger_sec),
        worker_timeout_sec=float(args.worker_timeout_sec),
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
        gamma=float(args.gamma),
        gae_gamma=(None if args.gae_gamma is None else float(args.gae_gamma)),
        gae_lam=float(args.gae_lam),
        gae_lam_macro=(None if args.gae_lam_macro is None else float(args.gae_lam_macro)),
        gae_mode=str(args.gae_mode),
        use_seat_trace_decay=bool(args.use_seat_trace_decay),
        rollout_mode=str(args.rollout_mode),
        vote_policy_temp=float(args.vote_policy_temp),
        combat_temperature=(None if args.combat_temperature is None else float(args.combat_temperature)),
        ooc_temperature=eff_ooc_temp,
        exploration_by_kind=str(args.exploration_by_kind),
        mp_vote_explore_eps=float(args.mp_vote_explore_eps),
        mp_wait_explore_eps=float(args.mp_wait_explore_eps),
        treasure_collision_penalty=float(args.treasure_collision_penalty),
        hard_case_p=float(args.hard_case_p),
        hard_case_pool_size=int(args.hard_case_pool_size),
        hard_case_max_replays=int(args.hard_case_max_replays),
        hard_case_max_age_updates=int(args.hard_case_max_age_updates),
        min_batch_workers=int(args.min_batch_workers),
        batch_wait_ms=float(args.batch_wait_ms),
        aux_cfg=aux_cfg,
        seed=int(args.seed) + ((step + warmup_step) * 9973 if resumed else 0),
    )

    pool = MpPPOEnvPool(
        pool_cfg,
        tok,
        initial_old_ckpt_count=(len(old_ckpt_pool) if old_ckpt_pool is not None else 0),
    )
    if resumed and isinstance(rck, dict) and isinstance(rck.get("pool_stats"), dict):
        ps_old = rck["pool_stats"]
        for k_int in (
            "episodes_completed",
            "episodes_dropped",
            "episodes_won",
            "episodes_step_cap",
            "fresh_episodes_completed",
            "fresh_episodes_won",
            "replay_episodes_completed",
            "replay_episodes_won",
        ):
            if k_int in ps_old:
                pool.stats[k_int] = int(ps_old[k_int])
        for k_map in (
            "episodes_by_seats",
            "wins_by_seats",
            "cur_seat_episodes_by_seats",
            "cur_seat_wins_by_seats",
            "fresh_episodes_by_seats",
            "fresh_wins_by_seats",
            "replay_episodes_by_seats",
            "replay_wins_by_seats",
        ):
            if isinstance(ps_old.get(k_map), dict):
                pool.stats[k_map] = {int(sk): int(sv) for sk, sv in ps_old[k_map].items()}
    print(
        f"[mp-m2] MpPPOEnvPool READY in {time.perf_counter() - t_boot0:.1f}s: "
        f"{args.workers}w x {args.envs_per_worker}e = {args.workers * args.envs_per_worker} games | "
        f"seats={seat_choices}@{seat_probs} | comm_on={args.comm_on_prob:.2f} | "
        f"rollout={args.rollout_mode} reward={args.reward_mode}({args.win_reward}/{args.loss_reward}) "
        f"gae={args.gae_mode} | wait={enable_wait} | "
        f"aux=(cur={aux_cfg.p_current:.2f},eps={aux_cfg.p_eps_random:.2f},sub={aux_cfg.p_suboptimal:.2f},"
        f"old={aux_cfg.p_old_ckpt:.2f},biased={aux_cfg.p_biased:.2f},imp={aux_cfg.p_impatient:.2f},naht_k={aux_cfg.naht_random_k}) | "
        f"packed={args.packed} bf16={use_bf16}",
        flush=True,
    )

    # Startup WAIT logit bias auto-calibration on frozen pi_0 using real combat frames (Item #3, Audit §4.3)
    if enable_wait and need_wait_calib:
        cal_pairs = pool.collect_wait_calibration_samples(
            int(args.wait_calib_samples),
            student,
            critic,
            max_rounds=max(16, int(args.wait_calib_max_rounds)),
            device=dev,
            bf16=use_bf16,
            policy_temp=float(args.policy_temp),
            use_packed=bool(args.packed),
        )
        cal_bias, cal_info = calibrate_wait_logit_bias(
            student,
            [p[0] for p in cal_pairs],
            [p[1] for p in cal_pairs],
            tok,
            target_prob=float(args.wait_target_prob),
            fallback_bias=float(args.wait_fallback_bias),
            policy_temp=float(args.policy_temp),
            device=dev,
            bf16=use_bf16,
            use_packed=bool(args.packed),
        )
        init_wait_bias = float(cal_bias)
        with torch.no_grad():
            student.wait_logit_bias.fill_(init_wait_bias)
            ema_net.wait_logit_bias.fill_(init_wait_bias)
            if ref_student is not None and hasattr(ref_student, "wait_logit_bias"):
                ref_student.wait_logit_bias.fill_(init_wait_bias)
        (out_dir / "wait_calibration.json").write_text(json.dumps(cal_info, indent=2), encoding="utf-8")
        print(f"[mp-m2] WAIT CALIBRATION: {json.dumps(cal_info)}", flush=True)

    rng = np.random.default_rng(int(args.seed) + 4242 + step + warmup_step)
    t_run0 = time.perf_counter()
    last_save_t = t_run0
    max_wpb = int(args.max_workers_per_batch) if int(args.max_workers_per_batch) > 0 else None

    def _save_resume(
        phase_tag: str,
        a_opt: torch.optim.Optimizer | None,
        c_opt: torch.optim.Optimizer | None,
        pool_stats_override: Mapping[str, Any] | None = None,
    ) -> None:
        nonlocal last_save_t
        if use_cuda:
            torch.cuda.synchronize(dev)
        save_mp_m2_resume_state(
            resume_state_path,
            student,
            ema_net,
            critic,
            a_opt,
            c_opt,
            tok,
            phase=phase_tag,
            warmup_step=warmup_step,
            warmup_urows=warmup_urows,
            warmup_done=warmup_done,
            warmup_ev=warmup_ev,
            step=step,
            opt_step=opt_step,
            urows=urows,
            next_milestone_idx=next_milestone_idx,
            lr_mult=lr_mult,
            wall_s_accum=wall_s_accum + (time.perf_counter() - t_run0),
            init_wait_logit_bias=init_wait_bias,
            old_ckpt_pool=old_ckpt_pool,
            pool_stats=(pool_stats_override if pool_stats_override is not None else pool.stats),
            extra={
                "critic_init_from_student": use_critic_from_student,
                "critic_freeze_backbone": critic_freeze_bb,
                "critic_unfreeze_top_k": critic.unfreeze_top_k,
                "freeze_actor_base": freeze_actor_base,
                "use_value_norm": use_value_norm,
                "critic_value_bins": critic.value_bins,
                "critic_value_vmin": critic.value_vmin,
                "critic_value_vmax": critic.value_vmax,
                "critic_value_sigma": critic.value_sigma,
                "kl_ramp_start_update": kl_ramp_start,
                "kl_ramp_updates": kl_ramp_updates,
                "kl_mp_actions_beta": kl_mp_beta_target,
            },
        )
        last_save_t = time.perf_counter()

    def _save_milestone(tag_m: float) -> Path:
        mp_path = ckpt_dir / f"mp_ppo_student_ema_{tag_m:.1f}M_bf16.pt"
        save_mp_student_ema_ckpt(
            mp_path,
            ema_net,
            tok,
            meta={
                "stage": "M2_CTDE_PPO",
                "step": step,
                "urows": urows,
                "milestone_m": round(tag_m, 2),
                "wall_s": round(wall_s_accum + (time.perf_counter() - t_run0), 1),
                "seat_choices": list(seat_choices),
                "seat_probs": list(seat_probs),
                "comm_on_prob": float(args.comm_on_prob),
                "enable_wait": enable_wait,
                "kl_init_beta": float(args.kl_init_beta),
                "actor_lr": float(args.actor_lr),
                "clip_eps": float(args.clip_eps),
                "reward_mode": str(args.reward_mode),
                "gae_mode": str(args.gae_mode),
                "init_ckpt": str(args.student_ckpt),
            },
            bf16_weights=True,
        )
        print(f"[mp-m2] SAVED MILESTONE {tag_m:.1f}M -> {mp_path}", flush=True)
        return mp_path

    log_fh = jsonl_path.open("a", encoding="utf-8")
    try:
        # =====================================================================
        # PHASE M2-V0: Value Warmup (Actor Frozen, Train CentralizedTeamCritic)
        # =====================================================================
        if int(args.value_warmup_steps) > 0 and not warmup_done and not sigterm_received:
            _set_actor_trainable(student, False)
            student.eval()
            critic_opt_v0 = _build_critic_optimizer(
                critic,
                lr=float(args.value_warmup_lr),
                backbone_lr_scale=float(args.critic_backbone_lr_scale),
                freeze_backbone=critic_freeze_bb,
                unfreeze_top_k=critic_unfreeze_top_k,
                weight_decay=float(args.weight_decay),
                use_cuda=use_cuda,
            )
            if resumed_phase == "v0" and resumed_critic_opt_sd is not None:
                _load_optimizer_state_compat(critic_opt_v0, resumed_critic_opt_sd, label="critic_opt_v0", strict=False)

            v0_min_steps = int(args.value_warmup_steps)
            v0_max_steps = max(v0_min_steps, int(args.value_warmup_max_steps))
            v0_ev_thr = float(args.value_warmup_ev_threshold)
            v0_batch_steps = int(args.value_warmup_batch_steps)
            v0_epochs = max(1, int(args.value_warmup_epochs))
            v0_mbs = int(args.minibatch_size)
            v0_micro = int(args.micro_bs)
            v0_rollout_mode = str(args.value_warmup_rollout_mode)
            v0_use_mc = v0_rollout_mode == "episode"
            v0_vn_init_eps = max(0, int(args.value_norm_init_episodes))
            v0_vn_initialized = (critic.value_norm is None) or (
                float(critic.value_norm.debiasing_term.item()) > 0.0
            )

            print(
                f"[mp-m2:V0] === START VALUE WARMUP (Actor Frozen) === "
                f"mode={v0_rollout_mode}(mc={v0_use_mc}) vn_init_eps={v0_vn_init_eps} "
                f"min_steps={v0_min_steps} max_steps={v0_max_steps} ev_thr={v0_ev_thr} "
                f"batch={v0_batch_steps:,} lr={args.value_warmup_lr}",
                flush=True,
            )

            while not sigterm_received:
                if warmup_step >= v0_max_steps:
                    break
                if warmup_step >= v0_min_steps and warmup_ev >= v0_ev_thr:
                    break

                t_v0 = time.perf_counter()
                need_min_eps = (
                    v0_vn_init_eps
                    if (v0_use_mc and (not v0_vn_initialized) and v0_vn_init_eps > 0)
                    else (1 if v0_use_mc else 0)
                )
                ep_before = int(pool.stats["episodes_completed"])
                items = pool.collect_steps(
                    v0_batch_steps,
                    student,
                    critic,
                    ref_student=None,
                    old_ckpt_pool=old_ckpt_pool,
                    compute_ref_probs=False,
                    device=dev,
                    bf16=use_bf16,
                    policy_temp=float(args.policy_temp),
                    vote_policy_temp=float(args.vote_policy_temp),
                    use_packed=bool(args.packed),
                    max_workers_per_batch=max_wpb,
                    rollout_mode_override=v0_rollout_mode,
                    min_episodes=need_min_eps,
                    use_mc_returns=v0_use_mc,
                    defer_critic_batch_size=int(args.defer_critic_batch_size),
                )
                ep_got = int(pool.stats["episodes_completed"]) - ep_before
                t_roll_s = time.perf_counter() - t_v0
                n = len(items)
                if n == 0:
                    continue

                ret_arr = np.asarray([it.ret for it in items], dtype=np.float32)
                val_old_arr = np.asarray([it.value_old for it in items], dtype=np.float32)
                ev_pre = compute_explained_variance(ret_arr, val_old_arr)
                if critic.value_norm is not None:
                    ret_t = torch.from_numpy(ret_arr).to(dev)
                    if not v0_vn_initialized:
                        critic.value_norm.initialize_from_targets(ret_t)
                        v0_vn_initialized = True
                        print(
                            f"[mp-m2:V0] Initialized ValueNorm from {ep_got} complete episodes ({n:,} rows): "
                            f"mean={float(critic.value_norm.mean.item()):+.4f} "
                            f"std={float(critic.value_norm.std.item()):.4f}",
                            flush=True,
                        )
                    else:
                        critic.value_norm.update(ret_t)

                t_learn0 = time.perf_counter()
                critic.train()
                vf_sum = 0.0
                bce_sum = 0.0
                gn_sum = 0.0
                n_mb_done = 0
                eff_mbs_outer = max(1, min(v0_mbs, n))

                for _ep in range(v0_epochs):
                    perm = rng.permutation(n)
                    for mb_lo in range(0, n, eff_mbs_outer):
                        mb_idx = perm[mb_lo : mb_lo + eff_mbs_outer]
                        mb_n = int(mb_idx.size)
                        if mb_n == 0:
                            continue
                        critic_opt_v0.zero_grad(set_to_none=True)
                        eff_micro = max(1, min(v0_micro, mb_n))
                        mb_vf = 0.0
                        mb_bce = 0.0
                        for mi in range(0, mb_n, eff_micro):
                            sub_idx = mb_idx[mi : mi + eff_micro]
                            sub = [items[int(k)] for k in sub_idx]
                            B_m = len(sub)
                            team_batch = batch_to_device(
                                tok.collate([it.team_sample for it in sub], pin_memory=use_cuda),
                                dev,
                                non_blocking=use_cuda,
                            )
                            crit_ex = collate_team_critic_extras(
                                [it.n_seats for it in sub],
                                [it.team_priv_opts for it in sub],
                                tok.layout,
                                device=dev,
                                acting_seats=[it.seat for it in sub],
                                seat_role_types_list=[it.seat_role_types for it in sub],
                                seat_role_eps_list=[it.seat_role_eps for it in sub],
                                waiting_seats_list=[it.waiting_abs_seats for it in sub],
                            )
                            c_out = _run_critic_learn_fwd(team_batch, crit_ex)

                            c_loss, vf_l, bce_l, _ = compute_mp_critic_losses(
                                c_out.value,
                                c_out.pwin_logit,
                                returns=torch.tensor([it.ret for it in sub], dtype=torch.float32, device=dev),
                                values_old=torch.tensor([it.value_old for it in sub], dtype=torch.float32, device=dev),
                                win_target=torch.tensor([it.win for it in sub], dtype=torch.float32, device=dev),
                                win_mask=torch.tensor([it.win_mask for it in sub], dtype=torch.bool, device=dev),
                                val_mask=torch.ones(B_m, dtype=torch.bool, device=dev),
                                vf_coef=float(args.vf_coef),
                                win_bce_coef=float(args.win_bce_coef),
                                vf_loss_type=str(args.vf_loss_type),
                                value_norm=critic.value_norm,
                                critic_value_logits=c_out.value_logits,
                                hl_gauss_edges=(critic.val_edges if critic.value_bins > 0 else None),
                                hl_gauss_vmin=critic.value_vmin,
                                hl_gauss_vmax=critic.value_vmax,
                                hl_gauss_sigma=critic.value_sigma,
                            )
                            if not torch.isfinite(c_loss):
                                raise FloatingPointError(f"CRASH: Non-finite V0 critic loss at v0_step={warmup_step + 1}")
                            scale = float(B_m) / float(mb_n)
                            (c_loss * scale).backward()
                            mb_vf += float(vf_l.item()) * scale
                            mb_bce += float(bce_l.item()) * scale

                        c_gn = float(
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in critic.parameters() if p.requires_grad], float(args.max_grad_norm)
                            ).item()
                        )
                        if not math.isfinite(c_gn):
                            raise FloatingPointError(f"CRASH: Non-finite V0 critic grad_norm={c_gn}")
                        critic_opt_v0.step()
                        vf_sum += mb_vf
                        bce_sum += mb_bce
                        gn_sum += c_gn
                        n_mb_done += 1

                t_learn_s = time.perf_counter() - t_learn0

                # Post-update EV & AUROC diagnostic on this batch
                critic.eval()
                post_v: list[np.ndarray] = []
                post_p: list[np.ndarray] = []
                with torch.inference_mode():
                    for mi in range(0, n, max(1, v0_micro)):
                        sub = items[mi : mi + max(1, v0_micro)]
                        tb = batch_to_device(
                            tok.collate([it.team_sample for it in sub], pin_memory=use_cuda), dev, non_blocking=use_cuda
                        )
                        ce = collate_team_critic_extras(
                            [it.n_seats for it in sub],
                            [it.team_priv_opts for it in sub],
                            tok.layout,
                            device=dev,
                            acting_seats=[it.seat for it in sub],
                            seat_role_types_list=[it.seat_role_types for it in sub],
                            seat_role_eps_list=[it.seat_role_eps for it in sub],
                            waiting_seats_list=[it.waiting_abs_seats for it in sub],
                        )
                        co = (
                            forward_team_critic_packed(critic, tb, ce, bf16=use_bf16)
                            if args.packed
                            else critic.forward(tb, ce, bf16=use_bf16)
                        )
                        post_v.append(co.value.float().cpu().numpy())
                        post_p.append(torch.sigmoid(co.pwin_logit.float()).cpu().numpy())
                ev_post = compute_explained_variance(ret_arr, np.concatenate(post_v, axis=0))
                win_arr = np.asarray([it.win for it in items], dtype=np.float32)
                wmask_arr = np.asarray([it.win_mask for it in items], dtype=np.bool_)
                auroc = (
                    compute_auroc(win_arr[wmask_arr], np.concatenate(post_p, axis=0)[wmask_arr])
                    if int(wmask_arr.sum()) >= 2
                    else 0.5
                )

                warmup_step += 1
                warmup_urows += n
                warmup_ev = ev_pre
                wall_now = wall_s_accum + (time.perf_counter() - t_run0)
                t_step_s = time.perf_counter() - t_v0
                vn_mean_v0 = float(critic.value_norm.mean.item()) if critic.value_norm is not None else 0.0
                vn_std_v0 = float(critic.value_norm.std.item()) if critic.value_norm is not None else 1.0
                v0_train_wrs = _compute_train_wr_by_seats(pool.stats)
                rec = {
                    "phase": "v0",
                    "v0_step": warmup_step,
                    "v0_urows": warmup_urows,
                    "v0_rollout_mode": v0_rollout_mode,
                    "v0_use_mc": bool(v0_use_mc),
                    "batch_n": n,
                    "batch_eps": int(ep_got),
                    "ret_mean": round(float(ret_arr.mean()), 5),
                    "ret_std": round(float(ret_arr.std()), 5),
                    "value_norm_mean": round(vn_mean_v0, 4),
                    "value_norm_std": round(vn_std_v0, 4),
                    "vf_loss": round(vf_sum / max(1, n_mb_done), 5),
                    "win_bce": round(bce_sum / max(1, n_mb_done), 5),
                    "critic_gnorm": round(gn_sum / max(1, n_mb_done), 4),
                    "ev_pre": round(ev_pre, 4),
                    "ev_post": round(ev_post, 4),
                    "auroc": round(auroc, 4),
                    "ev_gate_passed": bool(ev_pre >= v0_ev_thr),
                    "step_ups": round(n / max(1e-6, t_step_s), 2),
                    "roll_s": round(t_roll_s, 3),
                    "learn_s": round(t_learn_s, 3),
                    "episodes_completed": int(pool.stats["episodes_completed"]),
                    "episodes_dropped": int(pool.stats["episodes_dropped"]),
                    "episodes_won": int(pool.stats["episodes_won"]),
                    **v0_train_wrs,
                    "wall_s": round(wall_now, 2),
                }
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                print(
                    f"[mp-m2:V0 step={warmup_step:3d}/{v0_max_steps} urows={warmup_urows:8,d}] "
                    f"vf={rec['vf_loss']:.4f} bce={rec['win_bce']:.4f} ev_pre={ev_pre:.3f} ev_post={ev_post:.3f} "
                    f"(thr={v0_ev_thr}) auroc={auroc:.3f} vn={vn_mean_v0:+.3f}±{vn_std_v0:.3f} | "
                    f"{rec['step_ups']:.1f} u/s (roll={t_roll_s:.2f}s learn={t_learn_s:.2f}s) | "
                    f"ep={rec['episodes_completed']} won={rec['episodes_won']} drop={rec['episodes_dropped']}",
                    flush=True,
                )

                if float(args.save_every_sec) > 0 and (time.perf_counter() - last_save_t) >= float(args.save_every_sec):
                    _save_resume("v0", None, critic_opt_v0)

            if sigterm_received:
                _save_resume("v0", None, critic_opt_v0)
                return 0

            warmup_done = True
            v0_summary = {
                "warmup_step": warmup_step,
                "warmup_urows": warmup_urows,
                "v0_rollout_mode": v0_rollout_mode,
                "v0_use_mc": bool(v0_use_mc),
                "final_ev_pre": round(warmup_ev, 4),
                "ev_threshold": v0_ev_thr,
                "gate_passed": bool(warmup_ev >= v0_ev_thr),
                "value_norm_mean": round(float(critic.value_norm.mean.item()), 4) if critic.value_norm is not None else 0.0,
                "value_norm_std": round(float(critic.value_norm.std.item()), 4) if critic.value_norm is not None else 1.0,
                "episodes_completed": int(pool.stats["episodes_completed"]),
                **_compute_train_wr_by_seats(pool.stats),
            }
            (out_dir / "v0_warmup_summary.json").write_text(json.dumps(v0_summary, indent=2), encoding="utf-8")
            print(f"[mp-m2:V0] DONE: {json.dumps(v0_summary)}", flush=True)
            pool.clear_pending_buffers()
            _save_resume("ppo", None, None)

        # =====================================================================
        # PHASE M2-PPO: Joint CTDE PPO + Initial Policy Reverse-KL Anchor
        # =====================================================================
        actor_lr_base = float(args.actor_lr)
        if args.actor_lr_mp is not None:
            actor_lr_mp = float(args.actor_lr_mp)
        elif float(args.actor_lr_new) > 0.0:
            actor_lr_mp = float(args.actor_lr_new)
        else:
            actor_lr_mp = actor_lr_base
        opt_vote_lr_mult = float(args.opt_vote_lr_mult)
        actor_opt = _build_actor_optimizer(
            student,
            lr_base=actor_lr_base,
            lr_mp=actor_lr_mp,
            lr_new=float(args.actor_lr_new),
            opt_vote_lr_mult=opt_vote_lr_mult,
            freeze_base=freeze_actor_base,
            weight_decay=float(args.weight_decay),
            use_cuda=use_cuda,
        )
        critic_opt = _build_critic_optimizer(
            critic,
            lr=float(args.critic_lr),
            backbone_lr_scale=float(args.critic_backbone_lr_scale),
            freeze_backbone=critic_freeze_bb,
            unfreeze_top_k=critic_unfreeze_top_k,
            weight_decay=float(args.weight_decay),
            use_cuda=use_cuda,
        )
        if resumed_phase == "ppo":
            if resumed_actor_opt_sd is not None:
                _load_optimizer_state_compat(actor_opt, resumed_actor_opt_sd, label="actor_opt", strict=False)
            if resumed_critic_opt_sd is not None:
                _load_optimizer_state_compat(critic_opt, resumed_critic_opt_sd, label="critic_opt", strict=False)

        target_urows = int(args.target_urows)
        rollout_steps = int(args.rollout_steps)
        minibatch_size = int(args.minibatch_size)
        micro_bs = int(args.micro_bs)
        ppo_epochs = max(1, int(args.ppo_epochs))
        max_step_cap = (step + int(args.max_steps)) if int(args.max_steps) > 0 else 0

        mbs_per_rollout = max(1, (rollout_steps + minibatch_size - 1) // max(1, minibatch_size))
        est_total_opt_steps = max(
            1, int(math.ceil(target_urows / max(1, rollout_steps))) * ppo_epochs * mbs_per_rollout
        )
        lr_warmup_steps = (
            max(0, int(args.lr_warmup_steps))
            if int(args.lr_warmup_steps) >= 0
            else min(200, int(round(est_total_opt_steps * float(args.warmup_frac))))
        )
        actor_lr_min_ratio = float(args.actor_lr_min_ratio)
        critic_lr_base = float(args.critic_lr)
        critic_lr_min = critic_lr_base * float(args.critic_lr_min_ratio)

        ppo_loss_cfg = MpPPOConfig(
            clip_eps=float(args.clip_eps),
            kl_init_beta=float(args.kl_init_beta),
            kl_init_beta_end=float(args.kl_init_beta_end),
            kl_mp_actions_beta=kl_mp_beta_target,
            kl_ramp_start_update=kl_ramp_start,
            kl_ramp_updates=kl_ramp_updates,
            vf_coef=float(args.vf_coef),
            win_bce_coef=float(args.win_bce_coef),
            vf_loss_type=str(args.vf_loss_type),
            ent_coef=float(args.ent_coef),
            ent_coef_vote=float(args.ent_coef_vote),
            policy_temp=float(args.policy_temp),
            vote_policy_temp=float(args.vote_policy_temp),
            target_kl=float(args.kl_early_stop),
            kl_lr_target=float(args.kl_lr_target),
            max_grad_norm=float(args.max_grad_norm),
            gamma=float(args.gamma),
            gae_lam=float(args.gae_lam),
        )

        critic_bb_lr_scale = max(0.0, float(args.critic_backbone_lr_scale))

        def _apply_lrs(cur_opt: int) -> tuple[float, float, float]:
            lr_a_base = cosine_lr(
                cur_opt, est_total_opt_steps, lr_warmup_steps, actor_lr_base, actor_lr_base * actor_lr_min_ratio
            ) * lr_mult
            lr_a_mp = cosine_lr(
                cur_opt, est_total_opt_steps, lr_warmup_steps, actor_lr_mp, actor_lr_mp * actor_lr_min_ratio
            ) * lr_mult
            lr_c = cosine_lr(cur_opt, est_total_opt_steps, lr_warmup_steps, critic_lr_base, critic_lr_min)
            for pg in actor_opt.param_groups:
                if pg.get("name") == "mp_opt_vote":
                    pg["lr"] = lr_a_mp * opt_vote_lr_mult
                elif pg.get("name") == "mp_new":
                    pg["lr"] = lr_a_mp
                else:
                    pg["lr"] = lr_a_base
            for pg in critic_opt.param_groups:
                if pg.get("name") == "critic_backbone":
                    pg["lr"] = lr_c * critic_bb_lr_scale
                else:
                    pg["lr"] = lr_c
            return (0.0 if freeze_actor_base else lr_a_base), lr_a_mp, lr_c

        # Steady-state throughput snapshot (step 10 -> 25; log-only, NEVER aborts!)
        tp_anchor_step = step + 10 if resumed else 10
        tp_end_step = step + 25 if resumed else 25
        tp_anchor_t: float | None = None
        tp_anchor_urows = 0
        tp_logged = False

        use_async_rollout = bool(args.async_rollout)
        skip_ref_kl0 = bool(args.skip_ref_when_kl_zero)
        ref_monitor_every = max(0, int(args.ref_monitor_every))
        ref_monitor_samples = max(1, int(args.ref_monitor_samples))
        defer_critic_bs = max(0, int(args.defer_critic_batch_size))
        use_compile_rollout = bool(args.compile_rollout)
        sort_micro_by_len = bool(args.sort_microbatches_by_len)
        if use_async_rollout and int(args.max_staleness) == 0:
            raise ValueError(
                "--async-rollout produces 1-step policy lag and requires --max-staleness != 0 (use -1 or >= 1)"
            )

        # Build dedicated lock-free / pure-BF16 inference snapshot models when --async-rollout OR --bf16-rollout-infer is enabled
        actor_infer: MultiSeatSpireStudent = student
        critic_infer: CentralizedTeamCritic = critic
        has_infer_snapshots = use_async_rollout or use_bf16_rollout_infer
        rollout_stream = torch.cuda.Stream(device=dev) if (use_async_rollout and use_cuda) else None
        if has_infer_snapshots:
            actor_infer, critic_infer = _make_infer_snapshot_models(
                student, critic, device=dev, bf16=use_bf16
            )

        # Optional opt-in torch.compile(dynamic=True) for rollout Actor & Critic inference (default OFF)
        _rollout_compile_warned = False
        _compiled_rollout_actor = None
        _compiled_rollout_critic = None
        if use_compile_rollout:
            try:
                _r_act_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in actor_infer.parameters()))
                _r_cri_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic_infer.parameters()))

                def _rollout_actor_raw(sb: Mapping[str, torch.Tensor], me: Any, meta: Any = None) -> torch.Tensor:
                    if args.packed:
                        z_out, _, _ = forward_mp_student_packed(
                            actor_infer, sb, me, meta=meta, bf16=_r_act_bf16, sync_free=use_sync_free
                        )
                        return z_out
                    return actor_infer.policy(sb, me, bf16=_r_act_bf16)

                def _rollout_critic_raw(tb: Mapping[str, torch.Tensor], ce: Any, meta: Any = None) -> Any:
                    if args.packed:
                        return forward_team_critic_packed(
                            critic_infer, tb, ce, meta=meta, bf16=_r_cri_bf16, sync_free=use_sync_free
                        )
                    return critic_infer.forward(tb, ce, bf16=_r_cri_bf16)

                _compiled_rollout_actor = torch.compile(_rollout_actor_raw, dynamic=True)
                _compiled_rollout_critic = torch.compile(_rollout_critic_raw, dynamic=True)
                print(
                    "[mp-m2] Enabled torch.compile(dynamic=True) for rollout actor & critic inference.",
                    flush=True,
                )
            except Exception as exc:
                print(f"[mp-m2] WARN: rollout torch.compile setup failed ({exc}); falling back to eager.", flush=True)
                _compiled_rollout_actor = None
                _compiled_rollout_critic = None

        def _make_rollout_fwd_hooks() -> tuple[Any, Any]:
            if _compiled_rollout_actor is None and _compiled_rollout_critic is None:
                return None, None

            def _act_hook(sb: Mapping[str, torch.Tensor], me: Any, meta: Any = None) -> torch.Tensor:
                nonlocal _compiled_rollout_actor, _rollout_compile_warned
                if _compiled_rollout_actor is not None:
                    try:
                        return _compiled_rollout_actor(sb, me, meta)
                    except Exception as exc:
                        if not _rollout_compile_warned:
                            print(
                                f"[mp-m2] WARN: rollout torch.compile actor failed ({exc}); falling back to eager.",
                                flush=True,
                            )
                            _rollout_compile_warned = True
                        _compiled_rollout_actor = None
                _bf = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in actor_infer.parameters()))
                if args.packed:
                    z_out, _, _ = forward_mp_student_packed(
                        actor_infer, sb, me, meta=meta, bf16=_bf, sync_free=use_sync_free
                    )
                    return z_out
                return actor_infer.policy(sb, me, bf16=_bf)

            def _cri_hook(tb: Mapping[str, torch.Tensor], ce: Any, meta: Any = None) -> Any:
                nonlocal _compiled_rollout_critic, _rollout_compile_warned
                if _compiled_rollout_critic is not None:
                    try:
                        return _compiled_rollout_critic(tb, ce, meta)
                    except Exception as exc:
                        if not _rollout_compile_warned:
                            print(
                                f"[mp-m2] WARN: rollout torch.compile critic failed ({exc}); falling back to eager.",
                                flush=True,
                            )
                            _rollout_compile_warned = True
                        _compiled_rollout_critic = None
                _bf = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic_infer.parameters()))
                if args.packed:
                    return forward_team_critic_packed(
                        critic_infer, tb, ce, meta=meta, bf16=_bf, sync_free=use_sync_free
                    )
                return critic_infer.forward(tb, ce, bf16=_bf)

            return _act_hook, _cri_hook

        def _ref_flags_for_update(upd_idx: int, cur_urows: int) -> tuple[bool, bool]:
            kb_s, kb_m = compute_kl_betas(
                upd_idx,
                progress=float(cur_urows) / float(max(1, target_urows)),
                kl_init_beta=float(args.kl_init_beta),
                kl_init_beta_end=float(args.kl_init_beta_end),
                kl_mp_actions_beta=kl_mp_beta_target,
                ramp_start_update=kl_ramp_start,
                ramp_updates=kl_ramp_updates,
            )
            if skip_ref_kl0 and kb_s <= 0.0 and kb_m <= 0.0:
                return False, False
            return (ref_student is not None and kl_solo_target_active), (
                ref_student is not None and kl_mp_target_active
            )

        print(
            f"[mp-m2:PPO] === START CTDE PPO === target={target_urows:,} rollout={rollout_steps:,} "
            f"mb={minibatch_size:,} micro={micro_bs} epochs={ppo_epochs} "
            f"actor_lr={actor_lr_base}(mp={actor_lr_mp}, freeze_base={freeze_actor_base}) "
            f"critic_lr={critic_lr_base}(bb_scale={critic_bb_lr_scale}, freeze_bb={critic_freeze_bb}, top_k={critic.unfreeze_top_k}) "
            f"clip={args.clip_eps} kl={kl_sched_desc} "
            f"ent={args.ent_coef} ent_vote={args.ent_coef_vote} temp={args.policy_temp}/{args.vote_policy_temp} "
            f"kl_stop={args.kl_early_stop}"
            + (
                f" | perf(async={use_async_rollout}, skip_ref_kl0={skip_ref_kl0}, "
                f"ref_mon={ref_monitor_every}@{ref_monitor_samples}, defer_critic={defer_critic_bs}, "
                f"min_bw={args.min_batch_workers}@{args.batch_wait_ms}ms, "
                f"compile_roll={use_compile_rollout}, sort_mb={sort_micro_by_len}, "
                f"sync_free={use_sync_free}, bf16_roll={use_bf16_rollout_infer}, "
                f"pin_ex={use_pin_extras}, bucket_pad={learn_len_bucket_pad}, share_trunk={use_critic_share_trunk})"
                if (
                    use_async_rollout
                    or skip_ref_kl0
                    or defer_critic_bs > 0
                    or int(args.min_batch_workers) > 0
                    or use_compile_rollout
                    or sort_micro_by_len
                    or use_sync_free
                    or use_bf16_rollout_infer
                    or use_pin_extras
                    or learn_len_bucket_pad > 0
                    or use_critic_share_trunk
                )
                else ""
            ),
            flush=True,
        )

        prefetch_pool = ThreadPoolExecutor(max_workers=2) if use_cuda else None
        rollout_exec = ThreadPoolExecutor(max_workers=1) if use_async_rollout else None
        pending_rollout_fut: Any = None
        pending_old_pool_sync = False
        act_roll_hook, cri_roll_hook = _make_rollout_fwd_hooks()

        def _run_rollout_job(gen_upd: int, target_kl_upd: int, est_urows: int) -> tuple[list[MpPPOStepItem], dict[str, Any], float]:
            comp_ref_s, comp_ref_m = _ref_flags_for_update(target_kl_upd, est_urows)
            t_r0 = time.perf_counter()
            if rollout_stream is not None:
                with torch.cuda.stream(rollout_stream):
                    out_items = pool.collect_steps(
                        rollout_steps,
                        actor_infer,
                        critic_infer,
                        ref_student=ref_student,
                        old_ckpt_pool=old_ckpt_pool,
                        compute_ref_probs=comp_ref_s,
                        compute_ref_mp=comp_ref_m,
                        device=dev,
                        bf16=use_bf16,
                        policy_temp=float(args.policy_temp),
                        vote_policy_temp=float(args.vote_policy_temp),
                        use_packed=bool(args.packed),
                        max_workers_per_batch=max_wpb,
                        current_update=gen_upd,
                        defer_critic_batch_size=defer_critic_bs,
                        actor_fwd_fn=act_roll_hook,
                        critic_fwd_fn=cri_roll_hook,
                        sync_free=use_sync_free,
                        pin_extras=use_pin_extras,
                        bucket_pad_mult=learn_len_bucket_pad,
                        critic_share_actor_trunk=use_critic_share_trunk,
                    )
                rollout_stream.synchronize()
            else:
                out_items = pool.collect_steps(
                    rollout_steps,
                    actor_infer,
                    critic_infer,
                    ref_student=ref_student,
                    old_ckpt_pool=old_ckpt_pool,
                    compute_ref_probs=comp_ref_s,
                    compute_ref_mp=comp_ref_m,
                    device=dev,
                    bf16=use_bf16,
                    policy_temp=float(args.policy_temp),
                    vote_policy_temp=float(args.vote_policy_temp),
                    use_packed=bool(args.packed),
                    max_workers_per_batch=max_wpb,
                    current_update=gen_upd,
                    defer_critic_batch_size=defer_critic_bs,
                    actor_fwd_fn=act_roll_hook,
                    critic_fwd_fn=cri_roll_hook,
                    sync_free=use_sync_free,
                    pin_extras=use_pin_extras,
                    bucket_pad_mult=learn_len_bucket_pad,
                    critic_share_actor_trunk=use_critic_share_trunk,
                )
            dt_r = time.perf_counter() - t_r0
            return out_items, copy.deepcopy(pool.stats), dt_r

        try:
          if use_async_rollout and rollout_exec is not None and urows < target_urows and not sigterm_received and (
              max_step_cap == 0 or step < max_step_cap
          ):
              _sync_infer_snapshot_in_place(actor_infer, student)
              _sync_infer_snapshot_in_place(critic_infer, critic)
              pending_rollout_fut = rollout_exec.submit(_run_rollout_job, step, step, urows)

          while urows < target_urows and not sigterm_received:
            if max_step_cap > 0 and step >= max_step_cap:
                break

            kl_beta_cur, kl_mp_beta_cur = compute_kl_betas(
                step,
                progress=float(urows) / float(max(1, target_urows)),
                kl_init_beta=float(args.kl_init_beta),
                kl_init_beta_end=float(args.kl_init_beta_end),
                kl_mp_actions_beta=kl_mp_beta_target,
                ramp_start_update=kl_ramp_start,
                ramp_updates=kl_ramp_updates,
            )

            t_step0 = time.perf_counter()
            if use_async_rollout and rollout_exec is not None:
                if pending_rollout_fut is None:
                    _sync_infer_snapshot_in_place(actor_infer, student)
                    _sync_infer_snapshot_in_place(critic_infer, critic)
                    pending_rollout_fut = rollout_exec.submit(_run_rollout_job, step, step, urows)
                items, cur_pool_stats, t_roll_worker_s = pending_rollout_fut.result()
                pending_rollout_fut = None
                t_roll_s = time.perf_counter() - t_step0
                # Flush any deferred old_ckpt_pool snapshot while NO rollout is in flight
                if pending_old_pool_sync and old_ckpt_pool is not None:
                    if isinstance(old_ckpt_pool, FCPStratifiedCkptPool) and fcp_m2_milestones:
                        captured = old_ckpt_pool.maybe_capture_m2_stage(
                            student, urows=urows, step=step, milestones_urows=fcp_m2_milestones
                        )
                        if captured:
                            print(f"[mp-m2] FCP captured permanent tier(s): {captured} at urows={urows:,}", flush=True)
                    if int(args.old_ckpt_snapshot_interval) > 0 and step > 0 and step % int(args.old_ckpt_snapshot_interval) == 0:
                        old_ckpt_pool.add_snapshot(student, step=step, urows=urows)
                    pending_old_pool_sync = False
            else:
                if has_infer_snapshots:
                    _sync_infer_snapshot_in_place(actor_infer, student)
                    _sync_infer_snapshot_in_place(critic_infer, critic)
                comp_ref_s, comp_ref_m = _ref_flags_for_update(step, urows)
                items = pool.collect_steps(
                    rollout_steps,
                    actor_infer,
                    critic_infer,
                    ref_student=ref_student,
                    old_ckpt_pool=old_ckpt_pool,
                    compute_ref_probs=comp_ref_s,
                    compute_ref_mp=comp_ref_m,
                    device=dev,
                    bf16=use_bf16,
                    policy_temp=float(args.policy_temp),
                    vote_policy_temp=float(args.vote_policy_temp),
                    use_packed=bool(args.packed),
                    max_workers_per_batch=max_wpb,
                    current_update=step,
                    defer_critic_batch_size=defer_critic_bs,
                    actor_fwd_fn=act_roll_hook,
                    critic_fwd_fn=cri_roll_hook,
                    sync_free=use_sync_free,
                    pin_extras=use_pin_extras,
                    bucket_pad_mult=learn_len_bucket_pad,
                    critic_share_actor_trunk=use_critic_share_trunk,
                )
                t_roll_s = time.perf_counter() - t_step0
                t_roll_worker_s = t_roll_s
                cur_pool_stats = pool.stats

            n_raw = len(items)
            if n_raw == 0:
                continue

            # Staleness guard (Item #7: drop transitions older than --max-staleness updates)
            items, n_stale_dropped = filter_stale_items(
                items,
                current_update=step,
                max_staleness=int(args.max_staleness),
            )
            n_after_stale = len(items)
            if n_after_stale == 0:
                continue

            is_rep_all_full = np.asarray([it.is_replaced for it in items], dtype=np.bool_)
            n_leg_all_full = np.asarray([it.n_legal for it in items], dtype=np.int64)
            pol_mask_full = (~is_rep_all_full) & (n_leg_all_full > 1)
            raw_adv_full = np.asarray([it.advantage for it in items], dtype=np.float32)
            ret_arr_full = np.asarray([it.ret for it in items], dtype=np.float32)
            val_old_arr_full = np.asarray([it.value_old for it in items], dtype=np.float32)
            ev_batch = compute_explained_variance(ret_arr_full, val_old_arr_full)
            if critic.value_norm is not None:
                critic.value_norm.update(torch.from_numpy(ret_arr_full).to(dev))

            # In async mode, sync latest pre-learn weights (theta_step) to inference snapshot and IMMEDIATELY
            # launch rollout for step+1 in background so rollout overlaps 100% with learn below!
            if (
                use_async_rollout
                and rollout_exec is not None
                and (not sigterm_received)
                and (urows + n_after_stale < target_urows)
                and (max_step_cap == 0 or (step + 1) < max_step_cap)
            ):
                if use_cuda:
                    torch.cuda.synchronize(dev)
                _sync_infer_snapshot_in_place(actor_infer, student)
                _sync_infer_snapshot_in_place(critic_infer, critic)
                pending_rollout_fut = rollout_exec.submit(
                    _run_rollout_job, step, step + 1, urows + n_after_stale
                )

            # Policy lag & WAIT vs non-WAIT advantage diagnostics (measured on full batch BEFORE subsampling)
            lags_arr = np.maximum(0, int(step) - np.asarray([it.gen_update for it in items], dtype=np.int64))
            lag_p50 = float(np.median(lags_arr))
            lag_p90 = float(np.percentile(lags_arr, 90))
            lag_max = int(lags_arr.max())
            wait_leg_mask = np.asarray([it.has_wait for it in items], dtype=np.bool_) & pol_mask_full
            wait_act_mask = (
                np.asarray([it.has_wait and int(it.action) == int(it.n_actions) for it in items], dtype=np.bool_)
                & pol_mask_full
            )
            nonwait_act_mask = wait_leg_mask & (~wait_act_mask)
            adv_raw_sub = raw_adv_full[pol_mask_full] if bool(pol_mask_full.any()) else raw_adv_full
            adv_raw_mean = float(adv_raw_sub.mean()) if adv_raw_sub.size > 0 else 0.0
            adv_raw_std = float(adv_raw_sub.std()) if adv_raw_sub.size > 0 else 0.0
            adv_wait_mean = float(raw_adv_full[wait_act_mask].mean()) if bool(wait_act_mask.any()) else 0.0
            adv_wait_std = float(raw_adv_full[wait_act_mask].std()) if bool(wait_act_mask.any()) else 0.0
            adv_nw_mean = float(raw_adv_full[nonwait_act_mask].mean()) if bool(nonwait_act_mask.any()) else 0.0
            adv_nw_std = float(raw_adv_full[nonwait_act_mask].std()) if bool(nonwait_act_mask.any()) else 0.0

            # Confident-decision subsampling (Item #5: exempts strategic kinds + MP new actions; unbiased IPW!)
            exempt_kinds_t = _parse_int_tuple(args.confident_exempt_kinds) if args.confident_exempt_kinds else ()
            kept_idx, sample_weights_all, conf_stats = subsample_confident_items(
                items,
                tau=float(args.confident_tau),
                keep=float(args.confident_keep),
                exempt_kinds=exempt_kinds_t,
                unbiased_mode=str(args.confident_unbiased_mode),
                rng=rng,
            )
            learn_items = [items[int(k)] for k in kept_idx] if len(kept_idx) < n_after_stale else items
            is_rep_all = is_rep_all_full[kept_idx]
            pol_mask_all = pol_mask_full[kept_idx]
            raw_adv = raw_adv_full[kept_idx]
            n = len(learn_items)
            if n == 0:
                continue

            t_learn0 = time.perf_counter()
            student.train()
            critic.train()
            actor_trainable_params = [p for p in student.parameters() if p.requires_grad]
            critic_trainable_params = [p for p in critic.parameters() if p.requires_grad]

            pg_sum = 0.0
            kl_init_sum = 0.0
            kl_mp_sum = 0.0
            vf_sum = 0.0
            bce_sum = 0.0
            ent_sum = 0.0
            ent_vote_sum = 0.0
            n_ent_vote_mb = 0
            akl_sum = 0.0
            clip_sum = 0.0
            a_gn_sum = 0.0
            c_gn_sum = 0.0
            n_mb_done = 0
            n_actor_mb = 0
            early_stopped = False
            epochs_done = 0
            eff_mbs_outer = max(1, min(minibatch_size, n))
            lr_a_cur, lr_a_mp_cur, lr_c_cur = _apply_lrs(opt_step)
            need_ref_loss_now = ref_student is not None and kl_beta_cur > 0.0
            need_ref_mp_loss_now = ref_student is not None and kl_mp_beta_cur > 0.0
            ref_skipped_this_step = bool(skip_ref_kl0 and (not need_ref_loss_now) and (not need_ref_mp_loss_now))
            # Pack cached rollout ref_probs & ref_mp_mass unless skipped via --skip-ref-when-kl-zero;
            # NEVER trigger an extra on-the-fly ref_student forward when effective betas are 0.
            pack_ref_solo = (not ref_skipped_this_step) and (ref_student is not None and kl_solo_target_active)
            pack_ref_mp = (not ref_skipped_this_step) and (ref_student is not None and kl_mp_target_active)

            for ep_i in range(ppo_epochs):
                epochs_done = ep_i + 1
                perm = rng.permutation(n)

                for mb_lo in range(0, n, eff_mbs_outer):
                    mb_idx = perm[mb_lo : mb_lo + eff_mbs_outer]
                    mb_n = int(mb_idx.size)
                    if mb_n < 1:
                        continue

                    if sort_micro_by_len and mb_n > micro_bs:
                        mb_lens = np.asarray(
                            [
                                int(learn_items[int(k)].seat_sample.counts[0])
                                + int(learn_items[int(k)].team_sample.counts[0])
                                for k in mb_idx
                            ],
                            dtype=np.int32,
                        )
                        mb_idx = mb_idx[np.argsort(mb_lens, kind="stable")]

                    lr_a_cur, lr_a_mp_cur, lr_c_cur = _apply_lrs(opt_step)
                    mb_pol_all = pol_mask_all[mb_idx]
                    mb_weights_all = sample_weights_all[mb_idx]
                    mb_adv_norm = normalize_advantages_masked(raw_adv[mb_idx], mb_pol_all)

                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    eff_micro = max(1, min(micro_bs, mb_n))

                    # Accumulate scalar metrics on-device to avoid 10x GPU-CPU .item() stalls per micro-batch
                    mb_pg_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_kli_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_klmp_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_vf_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_bce_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_ent_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_ent_vote_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_akl_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_cf_t = torch.zeros((), dtype=torch.float32, device=dev)
                    mb_loss_bad_t = torch.zeros((), dtype=torch.bool, device=dev)
                    mb_pol_w_tot = float(mb_weights_all[mb_pol_all].sum()) if bool(mb_pol_all.any()) else 0.0
                    mb_val_w_tot = float(mb_weights_all.sum())
                    mb_pol_seen = 0
                    mb_vote_cnt = 0

                    # Build micro-batch slices and prefetch next micro-batch on CPU while GPU computes
                    micro_slices = [np.arange(mi, min(mb_n, mi + eff_micro)) for mi in range(0, mb_n, eff_micro)]

                    def _prep_slice(pos_arr: np.ndarray) -> dict[str, Any]:
                        s_idx = mb_idx[pos_arr]
                        sub_items = [learn_items[int(k)] for k in s_idx]
                        return _collate_ppo_microbatch_cpu(
                            sub_items,
                            mb_adv_norm[pos_arr],
                            mb_pol_all[pos_arr],
                            mb_weights_all[pos_arr],
                            int(is_rep_all[s_idx].sum()),
                            tok,
                            enable_wait,
                            pack_ref_solo,
                            use_cuda,
                            need_ref_mp=pack_ref_mp,
                            pin_extras=use_pin_extras,
                            precompute_meta=(use_sync_free and bool(args.packed)),
                            g_in_combat_slot=int(student.base._g_in_combat),
                            promote_powers=bool(student.base.cfg.promote_powers),
                            bucket_pad_mult=learn_len_bucket_pad,
                        )

                    next_fut = prefetch_pool.submit(_prep_slice, micro_slices[0]) if (prefetch_pool and micro_slices) else None

                    for s_i, sub_pos in enumerate(micro_slices):
                        if prefetch_pool is not None and next_fut is not None:
                            pkg = next_fut.result()
                            if s_i + 1 < len(micro_slices):
                                next_fut = prefetch_pool.submit(_prep_slice, micro_slices[s_i + 1])
                            else:
                                next_fut = None
                        else:
                            pkg = _prep_slice(sub_pos)

                        B_m = int(pkg["B_m"])
                        seat_batch = batch_to_device(pkg["seat_batch"], dev, non_blocking=use_cuda)
                        team_batch = seat_batch if pkg["same_team"] else batch_to_device(pkg["team_batch"], dev, non_blocking=use_cuda)
                        mp_ex = pkg["mp_ex"].to(dev)
                        legal_m = pkg["legal_m"].to(dev, non_blocking=use_cuda)
                        kl_act_m = pkg["kl_act_m"].to(dev, non_blocking=use_cuda)
                        kl_step_m = pkg["kl_step_m"].to(dev, non_blocking=use_cuda)
                        vote_step_m = pkg["vote_step_m"].to(dev, non_blocking=use_cuda)
                        behav_temp_t = pkg["behav_temp_t"].to(dev, non_blocking=use_cuda)
                        behav_eps_t = pkg["behav_eps_t"].to(dev, non_blocking=use_cuda)
                        sample_w_t = pkg["sample_weights_t"].to(dev, non_blocking=use_cuda)
                        n_seats_t = pkg["n_seats_t"].to(dev, non_blocking=use_cuda)
                        crit_ex = pkg["crit_ex"].to(dev)
                        actor_meta_d = pkg["actor_meta"].to(dev, non_blocking=use_cuda) if pkg.get("actor_meta") is not None else None
                        critic_meta_d = pkg["critic_meta"].to(dev, non_blocking=use_cuda) if pkg.get("critic_meta") is not None else None

                        # 1. Decentralized Actor forward + exact same CycleBan legal mask as rollout
                        a_logits_raw, shared_pack = _run_actor_learn_fwd(seat_batch, mp_ex, actor_meta_d)
                        a_logits = a_logits_raw.float().masked_fill(~legal_m, float("-inf"))

                        # Reference policy pi_0 probs (cached from rollout on solo subspace & MP actions;
                        # on-the-fly ref_student fallback ONLY runs when effective beta > 0 and cache is absent!)
                        ref_p_t: torch.Tensor | None = None
                        ref_mp_mass_t: torch.Tensor | None = None
                        ref_p_full_t: torch.Tensor | None = None
                        ref_z_t: torch.Tensor | None = None
                        if pack_ref_solo or pack_ref_mp:
                            if pack_ref_solo and pkg["ref_p_t"] is not None:
                                ref_p_t = pkg["ref_p_t"].to(dev, non_blocking=use_cuda)
                            if pack_ref_mp:
                                if pkg["ref_mp_mass_t"] is not None:
                                    ref_mp_mass_t = pkg["ref_mp_mass_t"].to(dev, non_blocking=use_cuda)
                                if pkg["ref_p_full_t"] is not None:
                                    ref_p_full_t = pkg["ref_p_full_t"].to(dev, non_blocking=use_cuda)
                            missing_solo_ref = need_ref_loss_now and ref_p_t is None
                            missing_mp_ref = need_ref_mp_loss_now and (
                                (bool(pkg["has_mixed_mp_cpu"]) and ref_mp_mass_t is None)
                                or (bool(pkg["has_pure_mp_cpu"]) and ref_p_full_t is None)
                            )
                            if missing_solo_ref or missing_mp_ref:
                                assert ref_student is not None
                                ref_bf16 = bool(
                                    use_bf16 or any(p.dtype == torch.bfloat16 for p in ref_student.parameters())
                                )
                                with torch.no_grad():
                                    if args.packed:
                                        rz, _, _ = forward_mp_student_packed(
                                            ref_student, seat_batch, mp_ex, bf16=ref_bf16
                                        )
                                    else:
                                        rz = ref_student.policy(seat_batch, mp_ex, bf16=ref_bf16)
                                    # Mask only illegal actions; compute_mp_ppo_losses slices sub_mask vs legal cleanly.
                                    ref_z_t = rz.float().masked_fill(~legal_m, float("-inf"))

                        # 2. Centralized Critic forward (zero-backward no_grad bottom trunk when freeze_backbone=True!)
                        c_out = _run_critic_learn_fwd(
                            (seat_batch if shared_pack is not None else team_batch),
                            crit_ex,
                            critic_meta_d,
                            shared_pack,
                        )

                        # 3. Decoupled CTDE PPO + Solo-Subspace Reverse-KL + Exact (beh_temp, beh_eps) + IPW + HL-Gauss
                        loss_out = compute_mp_ppo_losses(
                            a_logits,
                            c_out.value,
                            c_out.pwin_logit,
                            actions=pkg["actions"].to(dev, non_blocking=use_cuda),
                            logp_old=pkg["logp_old"].to(dev, non_blocking=use_cuda),
                            advantages=pkg["advantages"].to(dev, non_blocking=use_cuda),
                            returns=pkg["returns"].to(dev, non_blocking=use_cuda),
                            values_old=pkg["values_old"].to(dev, non_blocking=use_cuda),
                            win_target=pkg["win_target"].to(dev, non_blocking=use_cuda),
                            win_mask=pkg["win_mask"].to(dev, non_blocking=use_cuda),
                            pol_mask=pkg["pol_mask"].to(dev, non_blocking=use_cuda),
                            val_mask=torch.ones(B_m, dtype=torch.bool, device=dev),
                            n_replaced=int(pkg["n_replaced"]),
                            cfg=ppo_loss_cfg,
                            ref_probs=ref_p_t,
                            ref_logits=ref_z_t,
                            kl_action_mask=kl_act_m,
                            kl_step_mask=kl_step_m,
                            vote_step_mask=vote_step_m,
                            kl_beta_override=kl_beta_cur,
                            kl_mp_actions_beta_override=kl_mp_beta_cur,
                            ref_mp_mass=ref_mp_mass_t,
                            ref_probs_full=ref_p_full_t,
                            behavior_temp=behav_temp_t,
                            behavior_eps=behav_eps_t,
                            sample_weights=sample_w_t,
                            value_norm=critic.value_norm,
                            critic_value_logits=c_out.value_logits,
                            hl_gauss_edges=(critic.val_edges if critic.value_bins > 0 else None),
                            hl_gauss_vmin=critic.value_vmin,
                            hl_gauss_vmax=critic.value_vmax,
                            hl_gauss_sigma=critic.value_sigma,
                            ent_coef_seat_scaled=bool(args.ent_coef_seat_scaled),
                            n_seats=n_seats_t,
                            sync_free=use_sync_free,
                            n_pol_cpu=int(pkg["n_pol_cpu"]),
                            n_val_cpu=B_m,
                            has_eps_cpu=bool(pkg.get("has_eps_cpu", True)),
                        )

                        mb_loss_bad_t = mb_loss_bad_t | (~torch.isfinite(loss_out.actor_loss)) | (~torch.isfinite(loss_out.critic_loss))

                        n_pol_m = int(pkg["n_pol_cpu"])
                        pol_w_m = float(pkg["pol_w_sum_cpu"])
                        if n_pol_m > 0 and mb_pol_w_tot > 0.0:
                            a_scale = pol_w_m / mb_pol_w_tot
                            (loss_out.actor_loss * a_scale).backward()
                            mb_pg_t = mb_pg_t + loss_out.pg_loss.detach() * a_scale
                            mb_kli_t = mb_kli_t + loss_out.kl_init_loss.detach() * a_scale
                            if loss_out.kl_mp_loss is not None:
                                mb_klmp_t = mb_klmp_t + loss_out.kl_mp_loss.detach() * a_scale
                            mb_ent_t = mb_ent_t + loss_out.entropy.detach() * a_scale
                            if pkg["has_vote_pol_cpu"] and loss_out.entropy_vote is not None:
                                mb_ent_vote_t = mb_ent_vote_t + loss_out.entropy_vote.detach()
                                mb_vote_cnt += 1
                            mb_akl_t = mb_akl_t + loss_out.approx_kl.detach() * a_scale
                            mb_cf_t = mb_cf_t + loss_out.clipfrac.detach() * a_scale
                            mb_pol_seen += n_pol_m

                        c_scale = float(pkg["val_w_sum_cpu"]) / max(1e-8, mb_val_w_tot)
                        (loss_out.critic_loss * c_scale).backward()
                        mb_vf_t = mb_vf_t + loss_out.vf_loss.detach() * c_scale
                        mb_bce_t = mb_bce_t + loss_out.win_bce_loss.detach() * c_scale

                    if bool(mb_loss_bad_t.item()):
                        raise FloatingPointError(f"CRASH: Non-finite M2 PPO loss at step={step + 1} ep={ep_i}")

                    mb_pg = float(mb_pg_t.item())
                    mb_kli = float(mb_kli_t.item())
                    mb_klmp = float(mb_klmp_t.item())
                    mb_vf = float(mb_vf_t.item())
                    mb_bce = float(mb_bce_t.item())
                    mb_ent = float(mb_ent_t.item())
                    mb_akl = float(mb_akl_t.item())
                    mb_cf = float(mb_cf_t.item())
                    if mb_vote_cnt > 0:
                        ent_vote_sum += float(mb_ent_vote_t.item())
                        n_ent_vote_mb += mb_vote_cnt

                    if mb_pol_seen > 0:
                        a_gn = float(
                            torch.nn.utils.clip_grad_norm_(actor_trainable_params, float(args.max_grad_norm)).item()
                        )
                        if not math.isfinite(a_gn):
                            raise FloatingPointError(f"CRASH: Non-finite actor grad_norm at step={step + 1}: {a_gn}")
                        actor_opt.step()
                        ema_update_foreach(ema_net, student, float(args.ema_decay))
                        a_gn_sum += a_gn
                        n_actor_mb += 1

                    c_gn = float(
                        torch.nn.utils.clip_grad_norm_(critic_trainable_params, float(args.max_grad_norm)).item()
                    )
                    if not math.isfinite(c_gn):
                        raise FloatingPointError(f"CRASH: Non-finite critic grad_norm at step={step + 1}: {c_gn}")
                    critic_opt.step()
                    c_gn_sum += c_gn

                    opt_step += 1
                    n_mb_done += 1
                    pg_sum += mb_pg
                    kl_init_sum += mb_kli
                    kl_mp_sum += mb_klmp
                    vf_sum += mb_vf
                    bce_sum += mb_bce
                    ent_sum += mb_ent
                    akl_sum += mb_akl
                    clip_sum += mb_cf

                    # Adaptive KL early-stop guardrail (reused from train_stage_c_ppo.py)
                    if mb_pol_seen > 0 and float(args.kl_early_stop) > 0.0 and mb_akl > float(args.kl_early_stop):
                        lr_mult = max(0.25, lr_mult * 0.5)
                        _apply_lrs(opt_step)
                        print(
                            f"[mp-m2:PPO] KL_EARLY_STOP step={step + 1} ep={ep_i}: approx_kl={mb_akl:.4f} > "
                            f"{args.kl_early_stop}; halving lr_mult -> {lr_mult:.3f}",
                            flush=True,
                        )
                        early_stopped = True
                        break
                    elif mb_pol_seen > 0 and float(args.kl_lr_target) > 0.0 and mb_akl > float(args.kl_lr_target):
                        lr_mult = max(0.25, lr_mult * 0.85)
                        _apply_lrs(opt_step)

                if early_stopped:
                    break

            t_learn_s = time.perf_counter() - t_learn0

            # Optional lightweight subsampled KL drift monitoring when --skip-ref-when-kl-zero skipped rollout ref
            ref_monitored_this_step = not ref_skipped_this_step
            kl_init_logged = kl_init_sum / max(1, n_actor_mb)
            kl_mp_logged = kl_mp_sum / max(1, n_actor_mb)
            if (
                ref_skipped_this_step
                and ref_student is not None
                and ref_monitor_every > 0
                and ((step + 1) % ref_monitor_every == 0)
            ):
                kl_init_logged, kl_mp_logged = _compute_subsampled_ref_kl_monitor(
                    student,
                    ref_student,
                    learn_items,
                    tok,
                    max_samples=ref_monitor_samples,
                    enable_wait=enable_wait,
                    device=dev,
                    bf16=use_bf16,
                    use_packed=bool(args.packed),
                    kl_solo_active=kl_solo_target_active,
                    kl_mp_active=kl_mp_target_active,
                    ppo_loss_cfg=ppo_loss_cfg,
                    rng=rng,
                )
                ref_monitored_this_step = True

            t_step_s = time.perf_counter() - t_step0
            step += 1
            urows += n_after_stale

            mean_akl = akl_sum / max(1, n_actor_mb)
            if (not early_stopped) and float(args.kl_lr_target) > 0.0 and mean_akl < 0.5 * float(args.kl_lr_target) and lr_mult < 1.0:
                lr_mult = min(1.0, lr_mult * 1.1)

            if use_async_rollout:
                if old_ckpt_pool is not None:
                    pending_old_pool_sync = True
            else:
                if isinstance(old_ckpt_pool, FCPStratifiedCkptPool) and fcp_m2_milestones:
                    captured = old_ckpt_pool.maybe_capture_m2_stage(
                        student, urows=urows, step=step, milestones_urows=fcp_m2_milestones
                    )
                    if captured:
                        print(f"[mp-m2] FCP captured permanent tier(s): {captured} at urows={urows:,}", flush=True)
                if old_ckpt_pool is not None and int(args.old_ckpt_snapshot_interval) > 0:
                    if step % int(args.old_ckpt_snapshot_interval) == 0:
                        old_ckpt_pool.add_snapshot(student, step=step, urows=urows)

            wall_now = wall_s_accum + (time.perf_counter() - t_run0)
            step_ups = n_after_stale / max(1e-6, t_step_s)
            total_ups = urows / max(1e-6, wall_now)

            # Throughput snapshot (step 10 -> 25; log-only, NEVER aborts!)
            if (not tp_logged) and step == tp_anchor_step:
                tp_anchor_t = time.perf_counter()
                tp_anchor_urows = urows
            elif (not tp_logged) and tp_anchor_t is not None and step >= tp_end_step:
                dt_tp = max(1e-6, time.perf_counter() - tp_anchor_t)
                steady_ups = (urows - tp_anchor_urows) / dt_tp
                tp_rep = {
                    "anchor_step": tp_anchor_step,
                    "end_step": step,
                    "steady_urows": urows - tp_anchor_urows,
                    "steady_sec": round(dt_tp, 2),
                    "steady_ups": round(steady_ups, 2),
                    "pool_stats": dict(cur_pool_stats),
                    "host_ram_gb": get_host_ram_gb(),
                }
                (out_dir / "throughput_check.json").write_text(json.dumps(tp_rep, indent=2), encoding="utf-8")
                print(
                    f"[mp-m2] THROUGHPUT SNAPSHOT (step {tp_anchor_step}->{step}): "
                    f"steady={steady_ups:.1f} u/s | ram={tp_rep['host_ram_gb']}GB",
                    flush=True,
                )
                tp_logged = True

            seat_hist = {s: sum(1 for it in items if it.n_seats == s) for s in (1, 2, 3, 4)}
            mp_cnt = sum(1 for it in items if it.n_seats > 1)
            comm_on_cnt = sum(1 for it in items if it.n_seats > 1 and it.comm_on)
            wait_act_batch = sum(1 for it in items if it.has_wait and int(it.action) == int(it.n_actions))
            wait_leg_batch = sum(1 for it in items if it.has_wait)
            vote_exp_batch = sum(1 for it in items if it.is_vote_explore)
            cur_wait_bias = float(student.wait_logit_bias.detach().float().item()) if hasattr(student, "wait_logit_bias") else 0.0
            vn_mean = float(critic.value_norm.mean.item()) if critic.value_norm is not None else 0.0
            vn_std = float(critic.value_norm.std.item()) if critic.value_norm is not None else 1.0
            ep_comp = max(1, int(cur_pool_stats["episodes_completed"]))
            wr_by_seats = {
                s: round(
                    int(cur_pool_stats["wins_by_seats"].get(s, 0)) / max(1, int(cur_pool_stats["episodes_by_seats"].get(s, 0))),
                    3,
                )
                for s in (1, 2, 3, 4)
            }
            train_wr_fields = _compute_train_wr_by_seats(cur_pool_stats)
            shaping_scale_cur = compute_shaping_scale(
                step - 1,
                start_update=int(args.shaping_start_update),
                fade_updates=int(args.shaping_fade_updates),
                end_scale=float(args.shaping_end_scale),
            )

            rec = {
                "phase": "ppo",
                "step": step,
                "opt_step": opt_step,
                "urows": urows,
                "batch_n_raw": n_raw,
                "batch_n": n_after_stale,
                "learn_n": n,
                "stale_dropped_steps": int(n_stale_dropped),
                "stale_dropped_frac": round(n_stale_dropped / max(1, n_raw), 4),
                "conf_subsampling_enabled": bool(conf_stats["enabled"]),
                "conf_frac": float(conf_stats["conf_frac"]),
                "conf_kept_frac": float(conf_stats["kept_frac"]),
                "conf_n_kept": int(conf_stats["n_kept"]),
                "conf_n_dropped": int(conf_stats["n_dropped"]),
                "shaping_scale": round(shaping_scale_cur, 4),
                "n_pol_steps": int(pol_mask_all.sum()),
                "n_replaced_steps": int(is_rep_all.sum()),
                "wall_s": round(wall_now, 2),
                "step_s": round(t_step_s, 3),
                "roll_s": round(t_roll_s, 3),
                "roll_worker_s": round(t_roll_worker_s, 3),
                "async_rollout": bool(use_async_rollout),
                "learn_s": round(t_learn_s, 3),
                "learn_rows_per_s": round((n * max(1, epochs_done)) / max(1e-6, t_learn_s), 1),
                "step_ups": round(step_ups, 2),
                "total_ups": round(total_ups, 2),
                "rollout_mode": str(args.rollout_mode),
                "gae_mode": str(args.gae_mode),
                "policy_lag_p50": round(lag_p50, 2),
                "policy_lag_p90": round(lag_p90, 2),
                "policy_lag_max": int(lag_max),
                "adv_raw_mean": round(adv_raw_mean, 5),
                "adv_raw_std": round(adv_raw_std, 5),
                "adv_wait_mean": round(adv_wait_mean, 5),
                "adv_wait_std": round(adv_wait_std, 5),
                "adv_nonwait_mean": round(adv_nw_mean, 5),
                "adv_nonwait_std": round(adv_nw_std, 5),
                "pg_loss": round(pg_sum / max(1, n_actor_mb), 5),
                "kl_init": round(kl_init_logged, 5),
                "kl_beta": round(kl_beta_cur, 5),
                "kl_beta_eff": round(kl_beta_cur, 5),
                "kl_mp": round(kl_mp_logged, 5),
                "kl_mp_beta": round(kl_mp_beta_cur, 5),
                "kl_mp_beta_eff": round(kl_mp_beta_cur, 5),
                "ref_monitored": bool(ref_monitored_this_step),
                "vf_loss": round(vf_sum / max(1, n_mb_done), 5),
                "win_bce": round(bce_sum / max(1, n_mb_done), 5),
                "entropy": round(ent_sum / max(1, n_actor_mb), 4),
                "entropy_vote": round(ent_vote_sum / max(1, n_ent_vote_mb), 4) if n_ent_vote_mb else 0.0,
                "approx_kl": round(mean_akl, 5),
                "clipfrac": round(clip_sum / max(1, n_actor_mb), 4),
                "ev_batch": round(ev_batch, 4),
                "value_norm_mean": round(vn_mean, 4),
                "value_norm_std": round(vn_std, 4),
                "critic_value_bins": int(critic.value_bins),
                "actor_gnorm": round(a_gn_sum / max(1, n_actor_mb), 4),
                "critic_gnorm": round(c_gn_sum / max(1, n_mb_done), 4),
                "lr_actor": lr_a_cur,
                "lr_actor_mp": lr_a_mp_cur,
                "lr_critic": lr_c_cur,
                "lr_mult": round(lr_mult, 4),
                "epochs_done": epochs_done,
                "early_stopped": early_stopped,
                "seat_hist": seat_hist,
                "comm_on_mp_frac": round(comm_on_cnt / max(1, mp_cnt), 3) if mp_cnt else 0.0,
                "episodes_completed": int(cur_pool_stats["episodes_completed"]),
                "episodes_dropped": int(cur_pool_stats["episodes_dropped"]),
                "episodes_won": int(cur_pool_stats["episodes_won"]),
                "fresh_episodes_completed": int(cur_pool_stats.get("fresh_episodes_completed", 0)),
                "replay_episodes_completed": int(cur_pool_stats.get("replay_episodes_completed", 0)),
                "loss_seed_pool_size": int(cur_pool_stats.get("loss_seed_pool_size", 0)),
                "win_rate": round(int(cur_pool_stats["episodes_won"]) / ep_comp, 4),
                "wr_by_seats": wr_by_seats,
                **train_wr_fields,
                "wait_actions": int(cur_pool_stats["wait_actions"]),
                "wait_actions_batch": int(wait_act_batch),
                "wait_legal_batch": int(wait_leg_batch),
                "wait_rate": round(wait_act_batch / max(1, n_after_stale), 5),
                "wait_rate_legal": round(wait_act_batch / max(1, wait_leg_batch), 5) if wait_leg_batch else 0.0,
                "wait_logit_bias": round(cur_wait_bias, 4),
                "vote_explore_batch": int(vote_exp_batch),
                "fcp_tiers": list(old_ckpt_pool.permanent_tiers) if isinstance(old_ckpt_pool, FCPStratifiedCkptPool) else [],
                "ram_gb": get_host_ram_gb(),
            }
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()

            if step % max(1, int(args.log_every)) == 0 or step <= 5:
                swr_str = ",".join(
                    f"s{s}={100*train_wr_fields[f'train_wr_s{s}']:.0f}%"
                    if train_wr_fields[f"train_wr_s{s}"] is not None
                    else f"s{s}=--"
                    for s in (1, 2, 3, 4)
                )
                kept_str = f" keep={100*rec['conf_kept_frac']:.0f}%" if conf_stats["enabled"] else ""
                rep_str = (
                    f" fresh={100*(train_wr_fields['fresh_wr'] or 0.0):.0f}%/rep={100*(train_wr_fields['replay_wr'] or 0.0):.0f}%(pool={rec['loss_seed_pool_size']})"
                    if int(cur_pool_stats.get("replay_episodes_completed", 0)) > 0
                    else ""
                )
                klmp_str = f" kl_mp={rec['kl_mp']:.4f}(b={kl_mp_beta_cur:.4f})" if kl_mp_target_active else ""
                roll_str = f"roll={t_roll_s:.2f}s(bg={t_roll_worker_s:.2f}s)" if use_async_rollout else f"roll={t_roll_s:.2f}s"
                print(
                    f"[mp-m2:PPO step={step:4d} urows={urows:8,d}] pg={rec['pg_loss']:+.4f} "
                    f"kl0={rec['kl_init']:.4f}(b={kl_beta_cur:.4f}){klmp_str} vf={rec['vf_loss']:.4f} ev={ev_batch:.3f} "
                    f"sh={shaping_scale_cur:.2f} adv={adv_raw_mean:+.4f}±{adv_raw_std:.3f} "
                    f"ent={rec['entropy']:.3f}(v={rec['entropy_vote']:.2f}) akl={mean_akl:.4f} cf={100*rec['clipfrac']:.1f}%{kept_str} "
                    f"wait={100*rec['wait_rate_legal']:.2f}%(b={cur_wait_bias:.2f}) "
                    f"lag={lag_p50:.0f}/{lag_p90:.0f} "
                    f"lr={lr_a_cur:.1e} m={lr_mult:.2f} | {step_ups:.1f} u/s "
                    f"({roll_str} learn={t_learn_s:.2f}s {rec['learn_rows_per_s']:.0f}r/s) | seats={seat_hist} "
                    f"comm={100*rec['comm_on_mp_frac']:.0f}% | ep={rec['episodes_completed']} "
                    f"wr={100*rec['win_rate']:.1f}%({swr_str}){rep_str} drop={rec['episodes_dropped']}",
                    flush=True,
                )

            # Milestones every --milestone-urows (default 2M)
            if int(args.milestone_urows) > 0:
                while urows >= next_milestone_idx * int(args.milestone_urows):
                    tag_m = (next_milestone_idx * int(args.milestone_urows)) / 1e6
                    _save_milestone(tag_m)
                    next_milestone_idx += 1
                    _save_resume("ppo", actor_opt, critic_opt, pool_stats_override=cur_pool_stats)

            # Periodic resume checkpoint
            if float(args.save_every_sec) > 0 and (time.perf_counter() - last_save_t) >= float(args.save_every_sec):
                _save_resume("ppo", actor_opt, critic_opt, pool_stats_override=cur_pool_stats)
        finally:
            if pending_rollout_fut is not None:
                try:
                    pending_rollout_fut.result()
                except Exception:
                    pass
                pending_rollout_fut = None
            if rollout_exec is not None:
                rollout_exec.shutdown(wait=True)
            if prefetch_pool is not None:
                prefetch_pool.shutdown(wait=True)

        # Clean completion or SIGTERM save
        final_wall = wall_s_accum + (time.perf_counter() - t_run0)
        _save_resume("ppo", actor_opt, critic_opt)
        final_ckpt = ckpt_dir / "mp_ppo_student_ema_final_bf16.pt"
        save_mp_student_ema_ckpt(
            final_ckpt,
            ema_net,
            tok,
            meta={
                "stage": "M2_CTDE_PPO",
                "step": step,
                "urows": urows,
                "wall_s": round(final_wall, 1),
                "seat_choices": list(seat_choices),
                "seat_probs": list(seat_probs),
                "comm_on_prob": float(args.comm_on_prob),
                "enable_wait": enable_wait,
                "kl_init_beta": float(args.kl_init_beta),
                "actor_lr": float(args.actor_lr),
                "clip_eps": float(args.clip_eps),
                "reward_mode": str(args.reward_mode),
                "gae_mode": str(args.gae_mode),
                "init_ckpt": str(args.student_ckpt),
                "stopped_early": sigterm_received,
            },
            bf16_weights=True,
        )
        summary = {
            "status": "STOPPED_SIGNAL" if sigterm_received else "DONE",
            "warmup_step": warmup_step,
            "warmup_urows": warmup_urows,
            "warmup_ev": round(warmup_ev, 4),
            "step": step,
            "opt_step": opt_step,
            "urows": urows,
            "wall_s": round(final_wall, 2),
            "avg_ups": round(urows / max(1e-6, final_wall), 2),
            "final_ckpt": str(final_ckpt),
            "resume_ckpt": str(resume_state_path),
            "pool_stats": dict(pool.stats),
        }
        (out_dir / "train_mp_m2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[mp-m2] DONE: {json.dumps(summary)}", flush=True)
        return 0
    except BaseException as exc:
        crash_rep = {
            "status": "CRASH",
            "warmup_step": warmup_step,
            "step": step,
            "urows": urows,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": round(wall_s_accum + (time.perf_counter() - t_run0), 2),
        }
        try:
            (out_dir / "crash.json").write_text(json.dumps(crash_rep, indent=2), encoding="utf-8")
        except Exception:
            pass
        print(f"[mp-m2] CRASH at step={step} urows={urows:,}: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        log_fh.close()
        pool.close()


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M2 Multi-Seat CTDE PPO Trainer (Full G4 Pool Run or CPU Synthetic Smoke)")
    ap.add_argument("--smoke", action="store_true", help="Run tiny single-process CPU synthetic smoke test")
    # Paths & Checkpoints
    ap.add_argument(
        "--student-ckpt",
        type=str,
        default=str(DEFAULT_B2_INIT_CKPT),
        help="Init checkpoint (B2/solo spire_e2e_student/1 OR M1 mp_spire_student/1)",
    )
    ap.add_argument("--student-weights", choices=("auto", "state_dict", "ema", "model"), default="auto")
    ap.add_argument("--resume-ckpt", type=str, default="", help="Optional latest_resume_state.pt (mp_m2_resume/1)")
    ap.add_argument("--vocab-dir", type=Path, default=default_vocab_path().parent)
    ap.add_argument("--panel-dir", type=str, default=str(default_spirenet_panels_dir()))
    ap.add_argument("--host-cmd", type=str, default=default_host_cmd())
    ap.add_argument("--out-dir", type=str, default=str(default_output_dir("mp_m2")))
    ap.add_argument("--pid-file", type=str, default="")
    # Rollout pool & env mix
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--envs-per-worker", type=int, default=8)
    ap.add_argument("--max-workers-per-batch", type=int, default=0, help="0=drain all ready workers")
    ap.add_argument("--stagger-sec", type=float, default=0.15)
    ap.add_argument("--worker-timeout-sec", type=float, default=240.0)
    ap.add_argument("--seat-choices", type=str, default="1,2,3,4")
    ap.add_argument("--seat-probs", type=str, default="0.10,0.30,0.30,0.30")
    ap.add_argument("--comm-on-prob", type=float, default=0.75)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--flags", type=int, default=15131)
    ap.add_argument("--max-host-steps", type=int, default=8000)
    ap.add_argument("--no-cycle-ban", action="store_true")
    ap.add_argument("--no-mask-dominated-potion-discard", action="store_true")
    ap.add_argument("--no-skip-forced", action="store_true")
    # Reward (Unified Monotonic Progress + Team HP PBRS OR SpireNet v2.0 shaping + linear fade)
    ap.add_argument(
        "--reward-mode",
        choices=("dense_pbrs", "spirenet", "terminal", "dense", "terminal_pbrs_hp"),
        default="dense_pbrs",
    )
    ap.add_argument("--pbrs-c-combat", type=float, default=0.01, help="UnifiedCoopPBRSTracker progress coef per combat")
    ap.add_argument("--pbrs-hp-coef", type=float, default=0.1, help="UnifiedCoopPBRSTracker team HP potential coef (matches spire.rewards)")
    ap.add_argument("--pbrs-elite-bonus", type=float, default=0.02, help="UnifiedCoopPBRSTracker elite kill bonus")
    ap.add_argument("--pbrs-boss-bonus", type=float, default=0.10, help="UnifiedCoopPBRSTracker boss kill bonus")
    ap.add_argument("--pbrs-team-hp-coef", type=float, default=0.0, help="Legacy terminal_pbrs_hp team HP potential weight")
    ap.add_argument("--pbrs-enemy-hp-coef", type=float, default=0.0, help="Legacy terminal_pbrs_hp enemy HP potential weight")
    ap.add_argument("--spirenet-floor-reward", type=float, default=0.01, help="SpireNet per-floor reward (+0.01)")
    ap.add_argument("--spirenet-elite-reward", type=float, default=0.02, help="SpireNet elite kill reward (+0.02)")
    ap.add_argument("--spirenet-boss-reward", type=float, default=0.10, help="SpireNet boss kill reward (+0.10)")
    ap.add_argument("--spirenet-hp-coef", type=float, default=0.10, help="SpireNet team-mean HP potential coef (0.1)")
    ap.add_argument("--reward-gamma", type=float, default=None, help="HP-potential discount (default=--gamma; Run 4: 0.9998)")
    ap.add_argument("--shaping-fade-updates", type=int, default=0, help="Linearly decay floor/elite/boss over N updates (0=off)")
    ap.add_argument("--shaping-end-scale", type=float, default=0.25, help="Final floor/elite/boss shaping scale after fade")
    ap.add_argument("--shaping-start-update", type=int, default=0, help="Starting update index for shaping fade")
    ap.add_argument("--win-reward", type=float, default=1.0)
    ap.add_argument("--loss-reward", type=float, default=-0.1)
    ap.add_argument("--step-cap-as-loss", action="store_true")
    # Phase M2-V0: Value Warmup (Actor Frozen)
    ap.add_argument("--value-warmup-steps", type=int, default=20, help="Min critic-only updates before EV gate (0=skip)")
    ap.add_argument("--value-warmup-max-steps", type=int, default=60, help="Hard cap on value warmup updates")
    ap.add_argument("--value-warmup-ev-threshold", type=float, default=0.45)
    ap.add_argument("--value-warmup-batch-steps", type=int, default=8192)
    ap.add_argument("--value-warmup-epochs", type=int, default=2)
    ap.add_argument("--value-warmup-lr", type=float, default=3e-4)
    ap.add_argument(
        "--value-warmup-rollout-mode",
        choices=("episode", "segment"),
        default="episode",
        help="V0 rollout mode (default 'episode' with true complete-episode MC returns, zero bootstrap)",
    )
    ap.add_argument(
        "--value-norm-init-episodes",
        type=int,
        default=64,
        help="Min complete episodes collected before directly initializing Critic ValueNorm in V0",
    )
    # Phase M2-PPO: CTDE PPO + Solo-Subspace KL Anchor (M2-20261209 defaults)
    ap.add_argument("--target-urows", type=int, default=8_000_000)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, cap PPO updates in this invocation (smoke/test)")
    ap.add_argument("--rollout-steps", type=int, default=32_768)
    ap.add_argument("--rollout-mode", choices=("segment", "episode"), default="segment", help="Truncated segment rollout (default, lag=0) vs legacy full-episode rollout")
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--micro-bs", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--actor-lr", type=float, default=1e-5)
    ap.add_argument("--actor-lr-mp", type=float, default=None, help="Differential LR for student.mp_parameters() (~1.92M); default = --actor-lr")
    ap.add_argument("--actor-lr-new", type=float, default=0.0, help="Legacy alias for --actor-lr-mp (if >0 and --actor-lr-mp omitted)")
    ap.add_argument(
        "--opt-vote-lr-mult",
        type=float,
        default=1.0,
        help="Optional LR multiplier for `student.opt_vote_proj` relative to `--actor-lr-mp` (1.0 = off, default)",
    )
    ap.add_argument("--freeze-actor-base", action="store_true", default=False, help="Freeze base.* actor params and exclude them from actor optimizer")
    ap.add_argument("--actor-lr-min-ratio", type=float, default=0.2)
    ap.add_argument("--critic-lr", type=float, default=1e-4)
    ap.add_argument("--critic-lr-min-ratio", type=float, default=0.2)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-warmup-steps", type=int, default=-1, help="If >=0, exact LR warmup opt steps; -1 uses min(200, warmup_frac * total)")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--gamma", type=float, default=0.9998)
    ap.add_argument("--gae-gamma", type=float, default=None, help="GAE discount (default=--gamma; SpireNet Run 4: 1.0)")
    ap.add_argument("--gae-lam", type=float, default=0.95)
    ap.add_argument("--gae-lam-macro", type=float, default=None, help="Macro-stream lambda for macro_micro GAE (default=--gae-lam)")
    ap.add_argument(
        "--gae-mode",
        choices=("per_seat", "global_aec", "macro_micro"),
        default="global_aec",
        help="GAE attribution mode: global_aec, per_seat, or SpireNet macro_micro (combat/OOC split)",
    )
    ap.add_argument(
        "--no-seat-trace-decay",
        dest="use_seat_trace_decay",
        action="store_false",
        default=True,
        help="Disable SpireNet seat_trace_decay (lam**(1/n_seats)) in macro_micro GAE",
    )
    ap.add_argument("--clip-eps", type=float, default=0.1)
    ap.add_argument("--kl-init-beta", type=float, default=0.15, help="Initial solo-subspace KL beta (anneals linearly to --kl-init-beta-end)")
    ap.add_argument("--kl-init-beta-end", type=float, default=0.05, help="Final solo-subspace KL beta (never 0)")
    ap.add_argument(
        "--kl-mp-actions-beta",
        type=float,
        default=0.0,
        help="Weak Reverse-KL anchor beta on MP-new actions (WAIT/MEND/ally/MP-cards/votes) toward pi_0 (0=exempt)",
    )
    ap.add_argument(
        "--kl-ramp-start-update",
        type=int,
        default=0,
        help="KL warmup ramp start update S (update < S holds both solo & MP KL betas strictly at 0; 0 with ramp-updates=0 uses legacy schedule)",
    )
    ap.add_argument(
        "--kl-ramp-updates",
        type=int,
        default=0,
        help="Number of PPO updates N to linearly ramp solo & MP KL betas from 0 to target (--kl-init-beta / --kl-mp-actions-beta), then hold constant",
    )
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--win-bce-coef", type=float, default=0.25)
    ap.add_argument("--vf-loss-type", choices=("smooth_l1", "mse"), default="smooth_l1")
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--ent-coef-vote", type=float, default=0.04, help="Elevated entropy coef on MAP / shared EVENT vote screens (0.03-0.05)")
    ap.add_argument("--ent-coef-seat-scaled", action="store_true", default=False, help="Scale normal ent_coef by 1/n_seats (SpireNet multi-seat setting)")
    ap.add_argument("--kl-lr-target", type=float, default=0.015)
    ap.add_argument("--kl-early-stop", type=float, default=0.025)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--policy-temp", type=float, default=0.85, help="Default rollout sampling temperature (0.85)")
    ap.add_argument("--vote-policy-temp", type=float, default=1.5, help="Elevated sampling temperature on MAP / shared EVENT vote screens")
    # SpireNet v2.0 decision-kind exploration, confident subsampling, hard-case seed_replay, staleness
    ap.add_argument("--combat-temperature", type=float, default=None, help="If set (e.g. 0.5), overrides sampling temp on combat decisions")
    ap.add_argument("--ooc-temperature", type=float, default=None, help="If set (e.g. 1.0), overrides sampling temp on non-vote OOC decisions")
    ap.add_argument("--exploration-by-kind", type=str, default="", help="SpireNet per-kind legal-uniform eps, e.g. '1:0.01,5:0.025,6:0.025,7:0.025,8:0.025'")
    ap.add_argument("--mp-vote-explore-eps", type=float, default=0.0, help="Legal-uniform exploration eps floor on MP vote screens (MAP/SHARED_EVENT/TREASURE)")
    ap.add_argument("--mp-wait-explore-eps", type=float, default=0.0, help="Optional legal-uniform exploration eps on combat frames where WAIT is legal")
    ap.add_argument(
        "--treasure-collision-penalty",
        type=float,
        default=0.0,
        help="Optional immediate negative step reward on avoidable TREASURE_RELIC vote collision (0.0 = off, default)",
    )
    ap.add_argument("--confident-tau", type=float, default=0.0, help="Confident-decision subsampling probability threshold (0=off; Run 4: 0.90)")
    ap.add_argument("--confident-keep", type=float, default=1.0, help="Keep fraction for confident non-exempt decisions (Run 4: 0.20)")
    ap.add_argument("--confident-exempt-kinds", type=str, default="1,5,6,7,8", help="Strategic decision kinds exempt from confident subsampling")
    ap.add_argument("--confident-unbiased-mode", choices=("ipw", "state_only", "none"), default="ipw", help="Unbiased importance weighting mode for confident subsampling")
    ap.add_argument("--hard-case-p", type=float, default=0.0, help="Hard-case seed_replay episode share (0=off; Run 4: 0.25)")
    ap.add_argument("--hard-case-pool-size", type=int, default=512, help="Per-worker bounded FIFO ring capacity for lost fresh training seeds")
    ap.add_argument("--hard-case-max-replays", type=int, default=3, help="Max replay count per lost seed before eviction")
    ap.add_argument("--hard-case-max-age-updates", type=int, default=3000, help="Max age in PPO updates before lost seed expires")
    ap.add_argument("--max-staleness", type=int, default=-1, help="Drop transitions older than N updates (-1=off; Run 4: 2)")
    # Centralized Critic architecture (default: reuse student backbone + ValueNorm OR HL-Gauss 51 bins)
    ap.add_argument("--critic-init-from-student", dest="critic_init_from_student", action="store_true", default=True)
    ap.add_argument("--no-critic-init-from-student", dest="critic_init_from_student", action="store_false")
    ap.add_argument("--critic-freeze-backbone", dest="critic_freeze_backbone", action="store_true", default=True)
    ap.add_argument("--no-critic-freeze-backbone", dest="critic_freeze_backbone", action="store_false")
    ap.add_argument(
        "--critic-unfreeze-top-k",
        type=int,
        default=0,
        help="When critic_freeze_backbone=True, unfreeze top-K encoder blocks + final norm at critic_lr * backbone_lr_scale (0=keep frozen)",
    )
    ap.add_argument("--critic-backbone-lr-scale", type=float, default=0.1, help="Slow LR multiplier for reused critic backbone")
    ap.add_argument("--no-value-norm", action="store_true", default=False, help="Disable Critic ValueNorm")
    ap.add_argument("--critic-value-bins", type=int, default=0, help="HL-Gauss distributional value bins (0=scalar; SpireNet Run 4: 51, mutually exclusive with ValueNorm)")
    ap.add_argument("--critic-value-vmin", type=float, default=-0.5, help="HL-Gauss support lower bound (-0.5)")
    ap.add_argument("--critic-value-vmax", type=float, default=2.5, help="HL-Gauss support upper bound (2.5)")
    ap.add_argument("--critic-value-sigma", type=float, default=0.05, help="HL-Gauss smoothing sigma (0.05)")
    ap.add_argument("--critic-dim", type=int, default=256)
    ap.add_argument("--critic-layers", type=int, default=2)
    ap.add_argument("--critic-heads", type=int, default=4)
    ap.add_argument("--critic-ffn", type=int, default=768)
    # WAIT & FCP Teammate Pool / Biased Teammates / NAHT
    ap.add_argument("--enable-wait", action="store_true", default=False)
    ap.add_argument("--wait-logit-bias", type=float, default=None, help="Explicit wait_logit_bias; omit to auto-calibrate to --wait-target-prob")
    ap.add_argument("--wait-target-prob", type=float, default=0.025, help="Target median p(WAIT) for startup auto-calibration")
    ap.add_argument("--wait-fallback-bias", type=float, default=-4.0, help="Fallback wait_logit_bias when auto-calibration finds no combat samples")
    ap.add_argument("--wait-calib-samples", type=int, default=64, help="Min real combat wait_legal samples for WAIT auto-calibration")
    ap.add_argument("--wait-calib-max-rounds", type=int, default=80)
    ap.add_argument("--aux-eps-prob", type=float, default=0.0)
    ap.add_argument("--aux-subopt-prob", type=float, default=0.0)
    ap.add_argument("--aux-old-ckpt-prob", type=float, default=0.0)
    ap.add_argument("--aux-biased-prob", type=float, default=0.0, help="Probability of zero-cost biased teammate (impatient/greedy_atk/greedy_def)")
    ap.add_argument("--aux-impatient-prob", type=float, default=0.0, help="Dedicated probability of biased_impatient (no-WAIT) teammate (recommended 0.15-0.20)")
    ap.add_argument("--aux-biased-delta", type=float, default=1.5, help="Logit boost for greedy_atk / greedy_def biased teammates")
    ap.add_argument("--naht-random-k", action="store_true", default=False, help="NAHT: draw clean AI count k uniformly from {1..N}")
    ap.add_argument("--aux-eps-choices", type=str, default="0.05,0.10,0.20")
    ap.add_argument("--aux-subopt-temp", type=float, default=2.0)
    ap.add_argument("--old-ckpt-pool-size", type=int, default=4)
    ap.add_argument("--old-ckpt-snapshot-interval", type=int, default=10)
    ap.add_argument("--no-fcp-pool", action="store_true", default=False, help="Disable FCP permanent tiers and use plain FIFO OldCkptPool")
    ap.add_argument("--fcp-b2-ckpt", type=str, default="", help="Permanent solo B2 checkpoint for FCP stratified pool")
    ap.add_argument("--fcp-m1-ckpt", type=str, default="", help="Permanent M1 final checkpoint for FCP stratified pool")
    ap.add_argument("--fcp-m2-milestones-urows", type=str, default="1000000,3500000,6500000", help="urows thresholds for permanent m2_early,m2_mid,m2_late tiers")
    # System & checkpointing
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--packed", dest="packed", action="store_true", default=True)
    ap.add_argument("--no-packed", dest="packed", action="store_false")
    ap.add_argument("--compile", action="store_true", default=False, help="Opt-in torch.compile(dynamic=True) for learn forwards (default OFF)")
    # Throughput optimizations (ALL default OFF so existing Run 4 behavior is 100% preserved)
    ap.add_argument("--async-rollout", action="store_true", default=False, help="Overlap rollout for step+1 with learn of step using 1-step lagged inference snapshot (requires --max-staleness != 0)")
    ap.add_argument("--skip-ref-when-kl-zero", action="store_true", default=False, help="Skip rollout ref_student forward when both effective KL betas are 0.0")
    ap.add_argument("--ref-monitor-every", type=int, default=0, help="When --skip-ref-when-kl-zero skips rollout ref, subsample-monitor kl0/kl_mp every N PPO updates (0=disable)")
    ap.add_argument("--ref-monitor-samples", type=int, default=512, help="Number of policy rows subsampled for periodic KL drift monitoring when --ref-monitor-every > 0")
    ap.add_argument("--defer-critic-batch-size", type=int, default=0, help="Defer rollout critic inference out of step_round into length-sorted chunks of size N before GAE (0=inline per-round)")
    ap.add_argument("--min-batch-workers", type=int, default=0, help="Coalesce at least K workers within --batch-wait-ms before launching rollout inference (0=legacy 2ms wait)")
    ap.add_argument("--batch-wait-ms", type=float, default=2.0, help="Max coalescing window in ms when --min-batch-workers > 0")
    ap.add_argument("--compile-rollout", action="store_true", default=False, help="Opt-in torch.compile(dynamic=True) for rollout actor & critic inference (default OFF)")
    ap.add_argument("--sort-microbatches-by-len", action="store_true", default=False, help="Sort each PPO minibatch by token length before slicing microbatches (exact same summed gradient, less padding)")
    # Phase-2 throughput optimizations (ALL default OFF)
    ap.add_argument("--sync-free", action="store_true", default=False, help="Eliminate GPU-CPU sync barriers in mp_student, mp_packed_student (MpPackedMeta/CriticPackedMeta + packed ValueModule), and mp_ppo")
    ap.add_argument("--bf16-rollout-infer", action="store_true", default=False, help="Keep persistent BF16 inference mirror models on CUDA for rollout even when --async-rollout is OFF")
    ap.add_argument("--pin-extras", action="store_true", default=False, help="Pin MultiSeatExtras & TeamCriticExtras CPU tensors for non-blocking CUDA H2D transfers")
    ap.add_argument("--learn-len-bucket-pad", type=int, default=0, help="Round packed max_seqlen up to multiples of M (e.g. 32 or 64) to minimize torch.compile recompilations (0=disabled)")
    ap.add_argument("--critic-share-actor-trunk", action="store_true", default=False, help="Experimental: reuse detached Actor bottom-(L-K) packed hidden states in Critic (requires --packed, --critic-freeze-backbone, --critic-unfreeze-top-k > 0; NOT for Run 4 resume)")
    ap.add_argument("--milestone-urows", type=int, default=2_000_000)
    ap.add_argument("--save-every-sec", type=float, default=540.0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261209)
    # Legacy --smoke args
    ap.add_argument("--updates", type=int, default=25)
    ap.add_argument("--episodes-per-update", type=int, default=4)
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    if args.smoke:
        torch.set_num_threads(1)
        vocab = Vocab.load(str(args.vocab_dir / "vocab.json"))
        catalog = Catalog.load(str(args.vocab_dir / "catalog.json"), vocab)
        tok = Tokenizer(vocab, make_student_tokenizer_config())
        scfg = StudentConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            ffn=128,
            head_hidden=64,
            value_layers=1,
            d_id=64,
            d_static=32,
            promote_powers=True,
            use_clean_mech=False,
            use_structured_obs=False,
            use_public_inputs_v2=False,
        )
        base = SpireToE2EStudent(tok.layout, catalog, scfg)
        student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig())
        critic = CentralizedTeamCritic(tok.layout, catalog, scfg)
        env = SyntheticMpEnv(vocab, max_steps=16, include_ooc_votes=True)
        ppo_cfg = MpPPOConfig(
            total_updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            ppo_epochs=2,
            minibatch_size=32,
            actor_lr=5e-4 if args.actor_lr == 1e-5 else args.actor_lr,
            critic_lr=2e-3 if args.critic_lr == 1e-4 else args.critic_lr,
            n_seats_choices=(2, 3, 4),
            n_seats_probs=None,
            device="cpu" if args.device == "cuda" and not torch.cuda.is_available() else args.device,
            seed=args.seed,
        )
        res = run_m2_training(student, critic, tok, env, ppo_cfg)
        print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
        return 0

    return run_m2_full(args)


__all__ = [
    "DEFAULT_B2_INIT_CKPT",
    "MP_M2_RESUME_FORMAT",
    "_build_actor_optimizer",
    "_build_critic_optimizer",
    "_compute_subsampled_ref_kl_monitor",
    "_deepcopy_critic_as_bf16_cpu",
    "_load_optimizer_state_compat",
    "_make_infer_snapshot_models",
    "_set_actor_trainable",
    "_sync_infer_snapshot_in_place",
    "build_parser",
    "run_m2_full",
    "run_m2_training",
    "save_mp_m2_resume_state",
]

if __name__ == "__main__":
    raise SystemExit(main())
