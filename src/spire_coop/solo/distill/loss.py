"""Differentiable MOPD distillation loss with exact SHOP CARD_REMOVAL logsumexp grouping.

Implements `塔二AI`'s Step 2 MOPD loss specification:
  - For 1-to-1 decisions: projects teacher distribution pi_T(a|s) onto student classes
    p_T(c) = sum_{a in c} pi_T(a|s), then computes JSD_{beta=0.5}(p_T || pi_theta).
  - For many-to-one decisions (specifically `Kind.SHOP` where `sts2-rs` expands
    SpireHost's single `CARD_REMOVAL` action into K `shop_remove_card(deck_idx)` classes):
    aggregates student log-probabilities in SpireHost action space via exact numerically
    stable `logsumexp`:
        log pi_theta^SH(g) = logsumexp_{c : group_ids[c] == g} log pi_theta(c)
    and computes JSD_{beta=0.5}(p_T^SH || pi_theta^SH) over SpireHost action groups g.
    This teaches the exact total `CARD_REMOVAL` mass without distorting the within-group
    relative logits across deck indices (the within-group "which card to remove" choice is
    taught cleanly by the teacher on the immediately following `CARD_SELECT` screen).
  - Combat sample weight = 1.0, OOC sample weight = 3.0.
  - Synthetic `POTION_SWAP` steps (`any(a < 0 for a in class_to_sh)`) are excluded from loss.
  - `value_loss_weight = 0.0`, no stage3b KL anchor.
"""
from __future__ import annotations

import numpy as np
import torch


EXPECTED_TEACHER_FLAGS: dict[str, int] = {
    "SILENT": 795,
    "DEFECT": 6939,
    "IRONCLAD": 15131,
    "REGENT": 15131,
    "NECROBINDER": 15131,
    "FOOL": 15131,
}


def p_student_schedule(rows_done: int) -> float:
    """Per-episode probability that the student acts (drawn once at episode reset).

    - 0 .. 2M samples  : 0.50 (50% teacher / 50% student episodes)
    - 2M .. 6M samples : linear ramp 0.50 -> 1.00
    - 6M .. 10M+       : 1.00 (100% student episodes)
    """
    r = max(0, int(rows_done))
    if r <= 2_000_000:
        return 0.50
    if r >= 6_000_000:
        return 1.00
    return 0.50 + 0.50 * (r - 2_000_000) / 4_000_000.0


def is_synthetic_potion_swap(class_to_sh: list[int] | tuple[int, ...]) -> bool:
    """Return True if any student class is synthetic (e.g. `ordered_sh == -2` decline)."""
    return any(int(a) < 0 for a in class_to_sh)


def build_action_groups(class_to_sh: list[int] | tuple[int, ...]) -> tuple[np.ndarray, list[int]]:
    """Map each student class c in [0, C) to its SpireHost action group g in [0, G).

    Returns:
      group_ids: int64 array of shape [C] with values in [0, G-1]
      uniq_sh  : list of length G containing unique valid SpireHost action indices (>= 0)
                 in order of first appearance (deterministic).

    Raises ValueError if any action is synthetic (< 0) or if C == 0.
    """
    if not class_to_sh:
        raise ValueError("class_to_sh must be non-empty")
    uniq_sh: list[int] = []
    sh_to_grp: dict[int, int] = {}
    group_ids = np.empty(len(class_to_sh), dtype=np.int64)
    for c, a in enumerate(class_to_sh):
        ai = int(a)
        if ai < 0:
            raise ValueError(f"Synthetic negative SpireHost action {ai} must be excluded before grouping")
        g = sh_to_grp.get(ai)
        if g is None:
            g = len(uniq_sh)
            sh_to_grp[ai] = g
            uniq_sh.append(ai)
        group_ids[c] = g
    return group_ids, uniq_sh


def project_teacher_probs_to_groups(
    teacher_logits: np.ndarray,
    uniq_sh: list[int],
) -> tuple[np.ndarray, float]:
    """Convert raw teacher logits over SpireHost actions into a normalized group distribution.

    Args:
      teacher_logits: 1-D float array of length `n_sh_actions` (masked actions may be -inf).
      uniq_sh       : list of length G of valid SpireHost action indices.

    Returns:
      (p_t_grp, support_mass):
        p_t_grp     : float32 array of shape [G], summing to 1.0 if support_mass > 1e-6 else uniform.
        support_mass: total teacher probability mass falling on `uniq_sh` before renormalization.
    """
    z = np.asarray(teacher_logits, dtype=np.float64)
    g_n = len(uniq_sh)
    if g_n == 0:
        return np.zeros(0, dtype=np.float32), 0.0
    finite = np.isfinite(z)
    if not bool(finite.any()):
        return np.full(g_n, 1.0 / g_n, dtype=np.float32), 0.0
    z_max = float(np.max(z[finite]))
    ez = np.where(finite, np.exp(np.clip(z - z_max, -80.0, 0.0)), 0.0)
    z_sum = float(np.sum(ez))
    if z_sum <= 1e-30:
        return np.full(g_n, 1.0 / g_n, dtype=np.float32), 0.0
    p_sh = ez / z_sum

    p_grp = np.zeros(g_n, dtype=np.float64)
    n_sh = len(p_sh)
    for g, ai in enumerate(uniq_sh):
        if 0 <= ai < n_sh:
            p_grp[g] = p_sh[ai]
    support_mass = float(np.sum(p_grp))
    if support_mass > 1e-6:
        p_grp = p_grp / support_mass
    else:
        p_grp = np.full(g_n, 1.0 / g_n, dtype=np.float64)
    return p_grp.astype(np.float32), support_mass


def pack_group_tensors(
    group_ids_list: list[np.ndarray],
    teacher_probs_list: list[np.ndarray],
    max_classes: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ragged per-sample `(group_ids, teacher_group_probs)` into padded batch tensors.

    Returns:
      group_ids_t     : int64 [B, max_classes] (padded classes point to group 0, masked out)
      teacher_probs_t : float32 [B, max_groups]
      group_valid_t   : bool [B, max_groups]
    """
    bs = len(group_ids_list)
    max_g = max((len(p) for p in teacher_probs_list), default=1)
    max_g = max(1, max_g)
    gids_np = np.zeros((bs, max_classes), dtype=np.int64)
    tprobs_np = np.zeros((bs, max_g), dtype=np.float32)
    gvalid_np = np.zeros((bs, max_g), dtype=np.bool_)
    for i, (gids, tp) in enumerate(zip(group_ids_list, teacher_probs_list)):
        c_n = min(len(gids), max_classes)
        g_n = len(tp)
        if c_n > 0:
            gids_np[i, :c_n] = gids[:c_n]
        if g_n > 0:
            tprobs_np[i, :g_n] = tp
            gvalid_np[i, :g_n] = True
    dev_obj = torch.device(device)
    if dev_obj.type == "cuda":
        return (
            torch.from_numpy(gids_np).pin_memory().to(dev_obj, non_blocking=True),
            torch.from_numpy(tprobs_np).pin_memory().to(dev_obj, non_blocking=True),
            torch.from_numpy(gvalid_np).pin_memory().to(dev_obj, non_blocking=True),
        )
    return (
        torch.from_numpy(gids_np).to(dev_obj, non_blocking=True),
        torch.from_numpy(tprobs_np).to(dev_obj, non_blocking=True),
        torch.from_numpy(gvalid_np).to(dev_obj, non_blocking=True),
    )


def compute_grouped_jsd_loss(
    student_logits: torch.Tensor,
    student_logp: torch.Tensor,
    group_ids: torch.Tensor,
    teacher_group_probs: torch.Tensor,
    group_valid_mask: torch.Tensor,
    *,
    jsd_beta: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact differentiable JSD_beta(p_T || pi_theta) in SpireHost action-group space.

    For 1-to-1 decisions (`group_ids[b, c] == c`), `log_pS_grp == student_logp` identically.
    For many-to-one decisions (e.g., `Kind.SHOP` `CARD_REMOVAL` expanded across K deck slots),
    computes:
        log_pS_grp[b, g] = logsumexp_{c : class_mask[b, c] and group_ids[b, c] == g} log_pS[b, c]
    using max-shifted scatter_add for full numerical stability and exact gradients.

    Returns:
      (jsd_per, rkl_per, fkl_per, log_pS_grp):
        jsd_per    : float32 [B]
        rkl_per    : float32 [B]  KL(pi_S^grp || p_T^grp)
        fkl_per    : float32 [B]  KL(p_T^grp || pi_S^grp)
        log_pS_grp : float32 [B, G_max]  aggregated student log-probs (0.0 on invalid groups)
    """
    dtype = torch.float32
    dev = student_logits.device
    B, C_max = student_logits.shape
    G_max = teacher_group_probs.shape[1]

    class_mask = torch.isfinite(student_logits)
    # Safe student log-probabilities in fp32 (recompute from logits if caller passed unmasked logp)
    log_pS_raw = student_logp.to(dtype)
    log_pS_safe = torch.where(class_mask, log_pS_raw, torch.full_like(log_pS_raw, -1e9))

    # Numerically stable grouped logsumexp:
    # 1. Per-group max over valid classes (detached shift does not alter exact gradient!)
    neg_big = torch.full((B, G_max), -1e9, dtype=dtype, device=dev)
    g_max = neg_big.scatter_reduce(1, group_ids, log_pS_safe, reduce="amax", include_self=True)
    g_max = torch.where(group_valid_mask, g_max, torch.zeros_like(g_max)).detach()

    # 2. Shifted exp summed per group (NaN-proof on -inf padded classes)
    g_max_per_cls = g_max.gather(1, group_ids)
    diff = torch.where(class_mask, log_pS_raw, g_max_per_cls) - g_max_per_cls
    shifted_exp = torch.where(class_mask, torch.exp(diff), torch.zeros_like(diff))
    sum_exp = torch.zeros((B, G_max), dtype=dtype, device=dev).scatter_add(1, group_ids, shifted_exp)

    # 3. Grouped log-probs & probs
    log_pS_grp = torch.where(
        group_valid_mask,
        g_max + torch.log(sum_exp.clamp_min(1e-30)),
        torch.zeros((B, G_max), dtype=dtype, device=dev),
    )
    pS_grp = torch.where(group_valid_mask, torch.exp(log_pS_grp), torch.zeros_like(log_pS_grp))

    # 4. Clean teacher group distribution
    pT = torch.where(group_valid_mask, teacher_group_probs.to(dtype).clamp_min(0.0), torch.zeros_like(pS_grp))
    pT = pT / pT.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    log_pT = torch.where(group_valid_mask, torch.log(pT.clamp_min(1e-8)), torch.zeros_like(pT))

    # 5. Divergences
    rkl_per = (pS_grp * (log_pS_grp - log_pT)).sum(dim=-1).clamp_min(0.0)
    fkl_per = (pT * (log_pT - log_pS_grp)).sum(dim=-1).clamp_min(0.0)

    beta = float(min(0.999, max(0.001, jsd_beta)))
    m_prob = (beta * pT + (1.0 - beta) * pS_grp).clamp_min(1e-12)
    log_m = torch.where(group_valid_mask, torch.log(m_prob), torch.zeros_like(m_prob))
    kl_t_m = (pT * (log_pT - log_m)).sum(dim=-1).clamp_min(0.0)
    kl_s_m = (pS_grp * (log_pS_grp - log_m)).sum(dim=-1).clamp_min(0.0)
    jsd_per = beta * kl_t_m + (1.0 - beta) * kl_s_m

    return jsd_per, rkl_per, fkl_per, log_pS_grp


def weighted_batch_loss(
    jsd_per: torch.Tensor,
    is_ooc: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    combat_weight: float = 1.0,
    ooc_weight: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute weighted mean JSD loss with Combat=1.0, OOC=3.0, and valid_mask exclusion."""
    weights = torch.where(
        is_ooc.bool(),
        torch.full_like(jsd_per, float(ooc_weight)),
        torch.full_like(jsd_per, float(combat_weight)),
    )
    weights = torch.where(valid_mask.bool(), weights, torch.zeros_like(weights))
    denom = weights.sum().clamp_min(1e-8)
    return (jsd_per * weights).sum() / denom, weights.sum()
