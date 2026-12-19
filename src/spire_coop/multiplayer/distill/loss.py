"""M1 Multi-Seat MOPD Loss (reusing `mopd_loss.py` with multiplayer masking).

Implements requirement #2 (`multiplayer_design.md` §3.5 M1):
  - Each seat receives a JSD_{beta=0.5} target from its character's SpireNet teacher.
  - Combat sample weight = 1.0, OOC sample weight = 3.0 (matching `train_spirehost_mopd.py`).
  - Multiplayer-exclusive decisions (map vote, shared event vote, treasure vote) receive
    zero weight in the loss (`step_valid = False`).
  - Multiplayer-exclusive actions within otherwise normal frames (`WAIT`, cards/potions
    targeting a teammate, `MEND` teammate) are masked out of BOTH the teacher target
    projection AND the student's conditional `log_softmax` so their logits receive
    identically `0.0` gradient.
  - Replaced steps (`is_replaced == True`) are strictly excluded from the loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from spire_coop.solo.distill.loss import (
    compute_grouped_jsd_loss,
    project_teacher_probs_to_groups,
    weighted_batch_loss,
)
from spire_coop.multiplayer.distill.rollout import MpStepRecord


@dataclass
class M1LossOut:
    loss: Tensor          # scalar differentiable fp32 loss
    weight_sum: Tensor    # scalar total sample weight included
    jsd_mean: Tensor      # scalar mean unweighted JSD over valid steps
    jsd_combat: Tensor    # scalar mean combat JSD
    jsd_ooc: Tensor       # scalar mean OOC JSD
    top1_agree: Tensor    # scalar greedy top-1 agreement over valid steps
    n_valid: int
    n_replaced_masked: int
    n_mp_excl_masked: int
    n_low_support_masked: int


def prepare_m1_targets(
    steps: Sequence[MpStepRecord],
    max_sh_actions: int,
    has_wait_slot: bool,
    device: torch.device | str,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, dict[str, int]]:
    """Build padded M1 distillation targets & masks for a minibatch of `MpStepRecord`s.

    Returns:
      comparable_mask : bool [B, A_total] — True ONLY for legal, non-mp-exclusive SpireHost actions
      teacher_probs   : float32 [B, A_total] — teacher distribution renormalized over comparable actions
      step_valid      : bool [B] — True iff step enters loss (~is_replaced & ~mp_excl_dec & >=2 comparable & support>1e-6)
      is_ooc          : bool [B]
      group_ids       : int64 [B, A_total] — identity 1-to-1 grouping (`0..A_total-1`)
      counts          : dict of mask counts for diagnostics
    """
    B = len(steps)
    A_tot = max_sh_actions + (1 if has_wait_slot else 0)
    comp_np = np.zeros((B, A_tot), dtype=np.bool_)
    tp_np = np.zeros((B, A_tot), dtype=np.float32)
    valid_np = np.zeros(B, dtype=np.bool_)
    ooc_np = np.zeros(B, dtype=np.bool_)

    n_replaced = 0
    n_mp_excl = 0
    n_low_sup = 0

    for i, s in enumerate(steps):
        ooc_np[i] = bool(s.is_ooc)
        if s.is_replaced:
            n_replaced += 1
            continue
        if s.mp_exclusive_decision or s.teacher_logits is None:
            n_mp_excl += 1
            continue

        n_sh = int(s.seat_sample.n_actions)
        seat_mask = s.seat_extras.seat_action_mask
        if seat_mask is None:
            seat_mask_arr = np.ones(n_sh, dtype=np.bool_)
        else:
            seat_mask_arr = np.asarray(seat_mask[:n_sh], dtype=np.bool_)
        excl_sh = np.asarray(s.mp_exclusive_action_mask[:n_sh], dtype=np.bool_)

        # Teacher-comparable legal SpireHost actions for this seat (WAIT slot is ALWAYS False!)
        comp_sh = seat_mask_arr & (~excl_sh)
        comp_local_indices = np.flatnonzero(comp_sh).tolist()
        if len(comp_local_indices) < 2:
            n_mp_excl += 1
            continue

        # Align local action indices with teacher_logits:
        # When teacher ran on ego_frame (matching eval_mp_zeroshot.py), len(teacher_logits) == n_sh
        # and indices are 1-to-1 with comp_local_indices. If teacher ran on raw team_frame, map via ego_to_raw_actions.
        if (
            s.ego_to_raw_actions is not None
            and len(s.teacher_logits) > n_sh
        ):
            teacher_indices = [int(s.ego_to_raw_actions[a]) for a in comp_local_indices]
        else:
            teacher_indices = comp_local_indices

        # Remove excluded actions from teacher logits BEFORE softmax & renormalization so
        # extreme hallucinated logits on MEND / MultiplayerOnly cards cannot underflow valid
        # comparable actions, while still dropping steps where all comparable logits are -inf.
        z_t = np.asarray(s.teacher_logits, dtype=np.float64)
        n_tz = len(z_t)
        z_comp = np.array(
            [z_t[ai] if (0 <= ai < n_tz) else -np.inf for ai in teacher_indices],
            dtype=np.float64,
        )
        p_grp, sup_mass = project_teacher_probs_to_groups(z_comp, list(range(len(teacher_indices))))
        if sup_mass <= 1e-6:
            n_low_sup += 1
            continue

        for g_idx, a_local in enumerate(comp_local_indices):
            if a_local < max_sh_actions:
                comp_np[i, a_local] = True
                tp_np[i, a_local] = float(p_grp[g_idx])
        valid_np[i] = True

    dev = torch.device(device)
    gids = torch.arange(A_tot, dtype=torch.long, device=dev).unsqueeze(0).expand(B, A_tot).contiguous()
    counts = {
        "n_valid": int(valid_np.sum()),
        "n_replaced_masked": n_replaced,
        "n_mp_excl_masked": n_mp_excl,
        "n_low_support_masked": n_low_sup,
    }
    return (
        torch.from_numpy(comp_np).to(dev),
        torch.from_numpy(tp_np).to(dev),
        torch.from_numpy(valid_np).to(dev),
        torch.from_numpy(ooc_np).to(dev),
        gids,
        counts,
    )


def compute_mp_mopd_loss(
    student_logits: Tensor,
    steps: Sequence[MpStepRecord],
    max_sh_actions: int,
    has_wait_slot: bool,
    *,
    jsd_beta: float = 0.5,
    combat_weight: float = 1.0,
    ooc_weight: float = 3.0,
) -> M1LossOut:
    """Compute exact masked multi-seat M1 JSD loss reusing `mopd_loss.compute_grouped_jsd_loss`.

    Key guarantees:
      1. `student_logits` on excluded actions (`WAIT`, teammate-targeted cards/potions, other seats'
         actions) are masked to `-inf` BEFORE `log_softmax` -> **exact 0.0 gradient** on those actions!
      2. Steps with `is_replaced == True` or `mp_exclusive_decision == True` have `step_valid == False`
         -> **exact 0.0 weight and 0.0 gradient**!
      3. If an entire minibatch has `n_valid == 0`, returns a zero scalar connected to the graph
         (`student_logits.sum() * 0.0`) so backward succeeds without NaN.
    """
    dev = student_logits.device
    comp_mask, t_probs, step_valid, is_ooc, gids, counts = prepare_m1_targets(
        steps, max_sh_actions, has_wait_slot, device=dev
    )

    if counts["n_valid"] == 0:
        zero = (student_logits.float().nan_to_num(0.0).sum()) * 0.0
        return M1LossOut(
            loss=zero,
            weight_sum=torch.zeros((), dtype=torch.float32, device=dev),
            jsd_mean=torch.zeros((), dtype=torch.float32, device=dev),
            jsd_combat=torch.zeros((), dtype=torch.float32, device=dev),
            jsd_ooc=torch.zeros((), dtype=torch.float32, device=dev),
            top1_agree=torch.zeros((), dtype=torch.float32, device=dev),
            **counts,
        )

    # Mask student logits strictly to comparable actions.
    # IMPORTANT: Replace non-comparable entries with 0.0 BEFORE applying -inf mask so that
    # invalid rows (e.g. replaced/vote steps where col 0 of student_logits may itself be -inf)
    # get [0.0, -inf, ...] instead of all -inf (which would produce NaN in log_softmax backward!).
    valid_row_comp = comp_mask & step_valid[:, None]
    row_has_any = valid_row_comp.any(dim=-1, keepdim=True)
    safe_student = torch.where(valid_row_comp, student_logits.float(), torch.zeros_like(student_logits.float()))
    safe_mask = torch.where(row_has_any, valid_row_comp, F_one_hot_col0(comp_mask))
    masked_logits = torch.where(
        safe_mask, safe_student, torch.full_like(safe_student, float("-inf"))
    )
    s_logp = torch.log_softmax(masked_logits, dim=-1)

    jsd_per, _rkl, _fkl, log_ps_grp = compute_grouped_jsd_loss(
        masked_logits,
        s_logp,
        gids,
        t_probs,
        valid_row_comp,
        jsd_beta=jsd_beta,
    )

    loss, w_sum = weighted_batch_loss(
        jsd_per,
        is_ooc,
        step_valid,
        combat_weight=combat_weight,
        ooc_weight=ooc_weight,
    )

    with torch.no_grad():
        vf = step_valid.float()
        v_cnt = vf.sum().clamp_min(1.0)
        jsd_mean = (jsd_per * vf).sum() / v_cnt
        cmb_m = (step_valid & (~is_ooc)).float()
        ooc_m = (step_valid & is_ooc).float()
        jsd_cmb = (jsd_per * cmb_m).sum() / cmb_m.sum().clamp_min(1.0)
        jsd_ooc = (jsd_per * ooc_m).sum() / ooc_m.sum().clamp_min(1.0)
        s_top = torch.where(valid_row_comp, log_ps_grp, torch.full_like(log_ps_grp, -1e9)).argmax(dim=-1)
        t_top = torch.where(valid_row_comp, t_probs, torch.full_like(t_probs, -1.0)).argmax(dim=-1)
        agree = ((s_top == t_top).float() * vf).sum() / v_cnt

    return M1LossOut(
        loss=loss,
        weight_sum=w_sum.detach(),
        jsd_mean=jsd_mean.detach(),
        jsd_combat=jsd_cmb.detach(),
        jsd_ooc=jsd_ooc.detach(),
        top1_agree=agree.detach(),
        **counts,
    )


def F_one_hot_col0(like_bool: Tensor) -> Tensor:
    out = torch.zeros_like(like_bool)
    out[:, 0] = True
    return out


__all__ = [
    "M1LossOut",
    "compute_mp_mopd_loss",
    "prepare_m1_targets",
]
