"""M2 Multi-Seat CTDE PPO Loss & Minibatch Utilities.

Implements requirement #3 (`multiplayer_design.md` §3.1, §3.4, §3.5 M2):
  - Centralized Critic sees full-team state (`team_sample` + all seats' `team_priv_opts`)
    and predicts team return (`value`) + team win probability (`pwin_logit`).
  - Decentralized Actor sees only its own seat's perspective (`seat_sample` + `seat_extras`).
  - GAE uses shared team rewards over the full chronological trajectory (including replaced steps).
  - Replaced auxiliary steps (`is_replaced == True`) contribute ONLY to critic value / win
    losses and receive strictly `0.0` weight in policy gradient & entropy losses.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from spire.distributions import legal_uniform_log_probs
from spire.model import hl_gauss_probs

from spire_coop.solo.rl.ppo_math import compute_auroc, compute_explained_variance, compute_reverse_kl
from spire_coop.multiplayer.env.env_adapter import AuxScheduleConfig
from spire_coop.multiplayer.distill.rollout import MpStepRecord
from spire_coop.models.mp_student import ValueNorm


def linear_kl_beta(
    progress: float,
    beta_start: float = 0.15,
    beta_end: float = 0.05,
) -> float:
    """Linearly anneal Reverse-KL beta from `beta_start` (0.15) to `beta_end` (0.05), never dropping below `beta_end`."""
    b0 = float(beta_start)
    b1 = float(beta_end)
    if b0 <= 0.0 and b1 <= 0.0:
        return 0.0
    p = max(0.0, min(1.0, float(progress)))
    return float(b0 + (b1 - b0) * p)


def compute_kl_ramp_scale(
    update: int,
    *,
    ramp_start_update: int = 0,
    ramp_updates: int = 0,
) -> float:
    """Linear warmup ramp scale in `[0, 1]` indexed by 0-based PPO update `update`.

    - For `update < ramp_start_update` (the first `S` updates): returns strictly `0.0`.
    - For `update >= ramp_start_update`: linearly ramps `1/N -> 1.0` over `N = ramp_updates`
      updates (`update = S .. S + N - 1`), then stays constant at `1.0`.
    - If `ramp_updates <= 0`, steps immediately to `1.0` at `update >= ramp_start_update`.
    """
    u = int(update)
    s = max(0, int(ramp_start_update))
    n = max(0, int(ramp_updates))
    if u < s:
        return 0.0
    if n <= 0:
        return 1.0
    return float(min(1.0, float(u - s + 1) / float(n)))


def compute_kl_betas(
    update: int,
    *,
    progress: float = 0.0,
    kl_init_beta: float = 0.15,
    kl_init_beta_end: float = 0.05,
    kl_mp_actions_beta: float = 0.0,
    ramp_start_update: int = 0,
    ramp_updates: int = 0,
) -> tuple[float, float]:
    """Compute effective `(kl_beta_eff, kl_mp_beta_eff)` for PPO update `update` (0-indexed).

    - When `ramp_start_update > 0 or ramp_updates > 0` (ramp mode):
      both solo-subspace KL (`0 -> kl_init_beta`) and MP-action KL (`0 -> kl_mp_actions_beta`)
      hold strictly at `0.0` for `update < ramp_start_update`, then linearly ramp to their
      targets over `ramp_updates` updates and stay constant thereafter.
    - When `ramp_start_update == 0 and ramp_updates == 0` (legacy mode):
      preserves exact backward-compatible `linear_kl_beta(progress, kl_init_beta, kl_init_beta_end)`
      and constant `kl_mp_actions_beta`.
    """
    s = max(0, int(ramp_start_update))
    n = max(0, int(ramp_updates))
    if s > 0 or n > 0:
        scale = compute_kl_ramp_scale(update, ramp_start_update=s, ramp_updates=n)
        return (
            max(0.0, float(kl_init_beta)) * scale,
            max(0.0, float(kl_mp_actions_beta)) * scale,
        )
    return (
        linear_kl_beta(progress, float(kl_init_beta), float(kl_init_beta_end)),
        max(0.0, float(kl_mp_actions_beta)),
    )


@dataclass
class MpPPOConfig:
    total_updates: int = 30
    episodes_per_update: int = 4
    ppo_epochs: int = 2
    minibatch_size: int = 32
    # Stabilized M2 defaults: actor_lr=1e-5, clip_eps=0.1, subspace KL 0.15 -> 0.05, policy_temp=0.85
    actor_lr: float = 1e-5
    critic_lr: float = 1e-4
    weight_decay: float = 0.0
    ema_decay: float = 0.995
    gamma: float = 0.9998
    gae_lam: float = 0.95
    clip_eps: float = 0.1
    kl_init_beta: float = 0.15      # Reverse-KL anchor start/target beta (subspace conditional KL)
    kl_init_beta_end: float = 0.05  # Legacy end beta when ramp_start=ramp_updates=0
    kl_mp_actions_beta: float = 0.0  # Weak Reverse-KL anchor on MP-new actions (WAIT/MEND/ally/vote/MP-card); 0=exempt
    kl_ramp_start_update: int = 0   # Ramp mode: hold both KL betas at 0 for update < S
    kl_ramp_updates: int = 0        # Ramp mode: linearly ramp 0 -> target over N updates (0 with start=0 = legacy)
    vf_coef: float = 0.5
    win_bce_coef: float = 0.25
    vf_loss_type: str = "smooth_l1"  # "smooth_l1" (Stage C default) | "mse"
    ent_coef: float = 0.002
    ent_coef_vote: float = 0.04     # Elevated entropy coefficient (0.03-0.05) on MAP / SHARED_EVENT vote screens
    target_kl: float = 0.025
    kl_lr_target: float = 0.015
    max_grad_norm: float = 0.5
    adv_norm: bool = True
    value_clip: float | None = None
    comm_on_prob: float = 0.75      # 75% on, 25% off (design §3.2)
    policy_temp: float = 0.85       # Avoids T=1.0 20-28pp WR collapse (Audit / Research R3)
    vote_policy_temp: float = 1.5   # Higher sampling temp on MAP / SHARED_EVENT vote screens
    n_seats_choices: tuple[int, ...] = (1, 2, 3, 4)
    n_seats_probs: tuple[float, ...] | None = (0.10, 0.30, 0.30, 0.30)
    aux_cfg: AuxScheduleConfig = AuxScheduleConfig()
    old_ckpt_pool_size: int = 4
    snapshot_interval: int = 10
    enable_wait: bool = True  # Legacy smoke default; production CLI defaults to False!
    wait_logit_bias: float = -4.0  # Fallback when auto-calibration unavailable (Audit §4.3)
    seed: int = 20261207
    device: str = "cpu"
    bf16: bool = False
    log_path: Path | None = None


@dataclass
class MpPPOLossOut:
    actor_loss: Tensor     # scalar (pg_loss + eff_kl_beta * kl_init_loss - ent_bonus), zero-weighted on replaced steps
    critic_loss: Tensor    # scalar (vf_coef * vf_loss + win_bce_coef * win_bce), includes replaced steps
    pg_loss: Tensor
    kl_init_loss: Tensor   # mean Reverse-KL KL(pi_theta || pi_0) over solo comparable subspace
    vf_loss: Tensor
    win_bce_loss: Tensor
    entropy: Tensor
    approx_kl: Tensor
    clipfrac: Tensor
    n_pol_steps: int       # unreplaced steps with n_legal > 1
    n_val_steps: int       # all valid steps (including replaced)
    n_replaced_steps: int
    n_kl_steps: int = 0
    kl_sub_mean: Tensor | None = None
    entropy_vote: Tensor | None = None
    kl_mp_loss: Tensor | None = None  # Weak Reverse-KL on MP-new actions (binary mass KL on mixed screens + full KL on votes)
    n_kl_mp_steps: int = 0


def map_step_actions_to_batch_cols(
    steps: Sequence[MpStepRecord],
    max_sh_actions: int,
    has_wait_slot: bool,
) -> np.ndarray:
    """Map each step's stored `action` into its column in batched logits `[B, max_sh (+1)]`.

    When `has_wait_slot=True`, `WAIT` (stored as `action == n_sh`) maps to column `max_sh_actions`.
    """
    cols = np.empty(len(steps), dtype=np.int64)
    for i, s in enumerate(steps):
        n_sh = int(s.seat_sample.n_actions)
        if has_wait_slot and s.seat_extras.wait_legal is not None and s.action == n_sh:
            cols[i] = max_sh_actions
        else:
            cols[i] = int(s.action)
    return cols


def normalize_advantages_masked(
    advantages: np.ndarray,
    pol_mask: np.ndarray,
) -> np.ndarray:
    """Normalize advantages using ONLY `pol_mask` steps (unreplaced & n_legal > 1)."""
    adv = np.asarray(advantages, dtype=np.float32).copy()
    m = np.asarray(pol_mask, dtype=np.bool_)
    if int(m.sum()) > 1:
        sub = adv[m]
        mean = float(sub.mean())
        std = float(sub.std())
        adv = (adv - mean) / (std + 1e-8)
    return np.where(m, adv, 0.0).astype(np.float32)


def compute_mp_critic_losses(
    critic_value: Tensor,
    critic_pwin_logit: Tensor,
    *,
    returns: Tensor,
    values_old: Tensor,
    win_target: Tensor,
    win_mask: Tensor,
    val_mask: Tensor,
    vf_coef: float = 0.5,
    win_bce_coef: float = 0.25,
    vf_loss_type: str = "smooth_l1",
    value_clip: float | None = None,
    value_norm: ValueNorm | None = None,
    critic_value_logits: Tensor | None = None,
    hl_gauss_edges: Tensor | None = None,
    hl_gauss_vmin: float = -0.5,
    hl_gauss_vmax: float = 2.5,
    hl_gauss_sigma: float = 0.05,
    sample_weights: Tensor | None = None,
    sync_free: bool = False,
    n_val_cpu: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Compute Centralized Critic value (scalar or HL-Gauss CE) + team win-rate BCE losses.

    Supports:
      - HL-Gauss 51-bin cross-entropy via `spire.model.hl_gauss_probs` when `critic_value_logits`
        and `hl_gauss_edges` are provided (mutually exclusive with `ValueNorm` and `value_clip`).
      - Optional `sample_weights` `[B]` for unbiased IPW under confident-decision subsampling.
      - Optional `sync_free=True`: branchless GPU-resident masking with ZERO `.item()` host syncs.
    """
    use_hl_gauss = critic_value_logits is not None and hl_gauss_edges is not None
    if use_hl_gauss and value_norm is not None:
        raise ValueError("HL-Gauss (`critic_value_logits`) and `value_norm` are mutually exclusive.")
    dev = critic_value.device
    sw = (
        sample_weights.to(device=dev, dtype=torch.float32)
        if sample_weights is not None
        else torch.ones_like(critic_value.float())
    )
    val_w = val_mask.float() * sw
    val_w_sum = val_w.sum()

    if sync_free:
        n_val = int(n_val_cpu) if n_val_cpu is not None else int(val_mask.shape[0])
        if use_hl_gauss:
            assert critic_value_logits is not None and hl_gauss_edges is not None
            logits_v = critic_value_logits.float()
            edges_v = hl_gauss_edges.to(device=dev, dtype=torch.float32)
            p_tgt = hl_gauss_probs(
                returns.float(),
                edges_v,
                float(hl_gauss_vmin),
                float(hl_gauss_vmax),
                float(hl_gauss_sigma),
            )
            vf_per = -(p_tgt * F.log_softmax(logits_v, dim=-1)).sum(dim=-1)
        else:
            if value_norm is not None:
                v_pred = value_norm.normalize(critic_value.float(), sync_free=True)
                ret_f = value_norm.normalize(returns.float(), sync_free=True)
                v_old_f = value_norm.normalize(values_old.float(), sync_free=True)
            else:
                v_pred = critic_value.float()
                ret_f = returns.float()
                v_old_f = values_old.float()
            if vf_loss_type == "smooth_l1":
                vf_per = F.smooth_l1_loss(v_pred, ret_f, reduction="none")
                if value_clip is not None and value_clip > 0.0:
                    v_clipped = v_old_f + (v_pred - v_old_f).clamp(-value_clip, value_clip)
                    vf2 = F.smooth_l1_loss(v_clipped, ret_f, reduction="none")
                    vf_per = torch.maximum(vf_per, vf2)
            else:
                if value_clip is not None and value_clip > 0.0:
                    v_clipped = v_old_f + (v_pred - v_old_f).clamp(-value_clip, value_clip)
                    vf1 = (v_pred - ret_f) ** 2
                    vf2 = (v_clipped - ret_f) ** 2
                    vf_per = 0.5 * torch.maximum(vf1, vf2)
                else:
                    vf_per = 0.5 * (v_pred - ret_f) ** 2
        has_v = (val_w_sum > 0.0).float()
        vf_loss = ((vf_per * val_w).sum() / val_w_sum.clamp_min(1e-8)) * has_v

        wm = win_mask & val_mask
        win_w = wm.float() * sw
        if win_bce_coef > 0.0:
            win_w_sum = win_w.sum()
            bce_per = F.binary_cross_entropy_with_logits(
                critic_pwin_logit.float(), win_target.float().clamp(0.0, 1.0), reduction="none"
            )
            win_bce_loss = ((bce_per * win_w).sum() / win_w_sum.clamp_min(1e-8)) * (win_w_sum > 0.0).float()
        else:
            win_bce_loss = (critic_pwin_logit.float().sum()) * 0.0

        critic_loss = float(vf_coef) * vf_loss + float(win_bce_coef) * win_bce_loss
        return critic_loss, vf_loss, win_bce_loss, n_val

    n_val = int(val_mask.sum().item())

    if n_val > 0 and float(val_w_sum.item()) > 0.0:
        if use_hl_gauss:
            assert critic_value_logits is not None and hl_gauss_edges is not None
            logits_v = critic_value_logits.float()
            edges_v = hl_gauss_edges.to(device=dev, dtype=torch.float32)
            p_tgt = hl_gauss_probs(
                returns.float(),
                edges_v,
                float(hl_gauss_vmin),
                float(hl_gauss_vmax),
                float(hl_gauss_sigma),
            )
            vf_per = -(p_tgt * F.log_softmax(logits_v, dim=-1)).sum(dim=-1)
        else:
            if value_norm is not None:
                v_pred = value_norm.normalize(critic_value.float())
                ret_f = value_norm.normalize(returns.float())
                v_old_f = value_norm.normalize(values_old.float())
            else:
                v_pred = critic_value.float()
                ret_f = returns.float()
                v_old_f = values_old.float()
            if vf_loss_type == "smooth_l1":
                vf_per = F.smooth_l1_loss(v_pred, ret_f, reduction="none")
                if value_clip is not None and value_clip > 0.0:
                    v_clipped = v_old_f + (v_pred - v_old_f).clamp(-value_clip, value_clip)
                    vf2 = F.smooth_l1_loss(v_clipped, ret_f, reduction="none")
                    vf_per = torch.maximum(vf_per, vf2)
            else:
                if value_clip is not None and value_clip > 0.0:
                    v_clipped = v_old_f + (v_pred - v_old_f).clamp(-value_clip, value_clip)
                    vf1 = (v_pred - ret_f) ** 2
                    vf2 = (v_clipped - ret_f) ** 2
                    vf_per = 0.5 * torch.maximum(vf1, vf2)
                else:
                    vf_per = 0.5 * (v_pred - ret_f) ** 2
        vf_loss = (vf_per * val_w).sum() / val_w_sum.clamp_min(1e-8)
    else:
        zero_src = critic_value_logits.float() if (use_hl_gauss and critic_value_logits is not None) else critic_value.float()
        vf_loss = zero_src.sum() * 0.0

    wm = win_mask & val_mask
    win_w = wm.float() * sw
    n_win = int(wm.sum().item())
    if n_win > 0 and win_bce_coef > 0.0 and float(win_w.sum().item()) > 0.0:
        bce_per = F.binary_cross_entropy_with_logits(
            critic_pwin_logit.float(), win_target.float().clamp(0.0, 1.0), reduction="none"
        )
        win_bce_loss = (bce_per * win_w).sum() / win_w.sum().clamp_min(1e-8)
    else:
        win_bce_loss = (critic_pwin_logit.float().sum()) * 0.0

    critic_loss = float(vf_coef) * vf_loss + float(win_bce_coef) * win_bce_loss
    return critic_loss, vf_loss, win_bce_loss, n_val


def compute_mp_ppo_losses(
    actor_logits: Tensor,
    critic_value: Tensor,
    critic_pwin_logit: Tensor,
    *,
    actions: Tensor,           # [B] int64 column indices in actor_logits
    logp_old: Tensor,          # [B] float32
    advantages: Tensor,        # [B] float32 (already normalized over pol_mask if adv_norm)
    returns: Tensor,           # [B] float32 (TD(lambda) team return)
    values_old: Tensor,        # [B] float32
    win_target: Tensor,        # [B] float32 in {0.0, 1.0}
    win_mask: Tensor,          # [B] bool
    pol_mask: Tensor,          # [B] bool: (~is_replaced) & (n_legal > 1)
    val_mask: Tensor,          # [B] bool: all valid steps (including is_replaced == True!)
    n_replaced: int,
    cfg: MpPPOConfig,
    ref_probs: Tensor | None = None,        # [B, A_tot] float32 initial policy pi_0 probs (on sub_mask or legal)
    ref_logits: Tensor | None = None,       # [B, A_tot] float32 optional initial policy logits
    kl_action_mask: Tensor | None = None,   # [B, A_tot] bool: solo comparable actions (exempts WAIT/MEND/ally/MP-cards)
    kl_step_mask: Tensor | None = None,     # [B] bool: False on vote screens (MAP/SHARED_EVENT/TREASURE)
    vote_step_mask: Tensor | None = None,   # [B] bool: True on MAP/SHARED_EVENT vote screens (uses ent_coef_vote)
    kl_beta_override: float | None = None,  # Annealed beta override (default cfg.kl_init_beta)
    kl_mp_actions_beta_override: float | None = None,  # Weak KL beta on MP-new actions (default cfg.kl_mp_actions_beta=0)
    ref_mp_mass: Tensor | None = None,      # [B] float32 pi_0(M | legal) for mixed solo+MP screens (<0 if unavailable)
    ref_probs_full: Tensor | None = None,   # [B, A_tot] float32 pi_0(. | legal) for pure-MP vote screens
    behavior_temp: Tensor | float = 1.0,    # Rollout sampling temperature (scalar or [B] fp32) for exact on-policy ratio
    behavior_eps: Tensor | float = 0.0,     # Rollout uniform exploration epsilon (scalar or [B] fp32) for exact ratio
    sample_weights: Tensor | None = None,   # Optional [B] fp32 IPW weights for confident-decision subsampling
    value_norm: ValueNorm | None = None,    # Optional MAPPO ValueNorm (mutually exclusive with HL-Gauss)
    critic_value_logits: Tensor | None = None,
    hl_gauss_edges: Tensor | None = None,
    hl_gauss_vmin: float = -0.5,
    hl_gauss_vmax: float = 2.5,
    hl_gauss_sigma: float = 0.05,
    ent_coef_seat_scaled: bool = False,
    n_seats: Tensor | None = None,          # Optional [B] int64 for SpireNet ent_coef_seat_scaled (ent / n_seats)
    sync_free: bool = False,                # Opt-in zero-GPU-sync branchless loss computation (default OFF)
    n_pol_cpu: int | None = None,           # Optional CPU-precomputed pol_mask.sum() for sync_free=True
    n_val_cpu: int | None = None,           # Optional CPU-precomputed val_mask.sum() for sync_free=True
    has_eps_cpu: bool | None = None,        # Optional CPU-precomputed (behavior_eps > 0).any() for sync_free=True
) -> MpPPOLossOut:
    """Compute decoupled CTDE Actor PPO + Solo-Subspace Conditional Reverse-KL + Centralized Critic loss.

    Guarantees (Audit §4.2 + Research R2/R3/R4 + SpireNet v2.0 Recipe):
      - `pol_mask` strictly zeros out `is_replaced == True` steps from actor losses -> ZERO actor grad!
      - Subspace conditional Reverse-KL `KL(pi_theta(.|sub) || pi_0(.|sub))` over `sub_mask = legal & kl_action_mask`
        (and `kl_step_mask == True` with `>= 2` comparable actions) uses `ppo_math.compute_reverse_kl`:
        exempt actions (WAIT, votes, MEND, ally-targets, MultiplayerOnly cards) receive **identically 0.0 KL grad**!
      - Vote screens (`vote_step_mask == True`) receive elevated entropy bonus `cfg.ent_coef_vote` (0.03-0.05).
      - `(behavior_temp, behavior_eps)` aligns `chosen_logp` with rollout sampling distribution
        `q = (1 - eps) * softmax(z / T) + eps * u_legal` via `spire.distributions.legal_uniform_log_probs`,
        guaranteeing `ratio == 1.0` and `approx_kl == 0.0` when `pi_theta == pi_old`!
      - Optional `sample_weights` applies Horvitz-Thompson IPW (`1 / confident_keep`) on subsampled rows
        so policy gradient, KL, entropy, and value losses remain strictly unbiased.
      - `val_mask` includes BOTH unreplaced AND replaced steps in `vf_loss` and `win_bce_loss`!
    """
    dev = actor_logits.device
    z = actor_logits.float()
    B = z.shape[0]
    row_idx = torch.arange(B, device=dev)

    # Legal action mask and temperature-aligned behavior logits
    legal = torch.isfinite(z)
    has_legal = legal.any(dim=-1, keepdim=True)
    if torch.is_tensor(behavior_temp):
        temp_col = behavior_temp.to(device=dev, dtype=torch.float32).clamp_min(1e-4).view(B, 1)
        z_behav = z / temp_col
    else:
        t_val = float(behavior_temp)
        z_behav = z if (t_val <= 1e-6 or abs(t_val - 1.0) < 1e-6) else (z / t_val)
    z_safe = torch.where(has_legal, z_behav, torch.zeros_like(z_behav))
    logp_unmixed = torch.log_softmax(z_safe, dim=-1)
    p_unmixed = torch.where(legal, torch.exp(logp_unmixed), torch.zeros_like(logp_unmixed))

    # Exact behavior distribution log-probs (including per-step exploration epsilon when > 0)
    has_eps = False
    if torch.is_tensor(behavior_eps):
        eps_t = behavior_eps.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).view(B)
        if sync_free:
            has_eps = bool(has_eps_cpu) if has_eps_cpu is not None else True
        else:
            has_eps = bool((eps_t > 0.0).any().item())
    else:
        eps_val = max(0.0, min(1.0, float(behavior_eps)))
        eps_t = torch.full((B,), eps_val, device=dev, dtype=torch.float32)
        has_eps = eps_val > 0.0

    if has_eps:
        z_for_mix = torch.where(legal, z_behav, torch.full_like(z_behav, float("-inf")))
        # Guard degenerate all-illegal rows (never selected when pol_mask=True)
        z_for_mix = torch.where(has_legal, z_for_mix, torch.zeros_like(z_for_mix))
        logp_beh = torch.where(
            legal,
            legal_uniform_log_probs(z_for_mix, eps_t),
            torch.full_like(z_behav, float("-inf")),
        )
    else:
        logp_beh = logp_unmixed

    # Chosen action log-prob under exact behavior distribution
    chosen_logp = logp_beh[row_idx, actions]
    if not sync_free:
        if bool(pol_mask.any()):
            assert bool(torch.isfinite(chosen_logp[pol_mask]).all()), "Illegal action chosen on a policy step!"

    # Solo-subspace mask (Audit §4.2): exempts WAIT, votes, MEND, ally-targets, and MultiplayerOnly cards!
    eff_kl_beta = float(cfg.kl_init_beta) if kl_beta_override is None else float(kl_beta_override)
    sub_mask = legal if kl_action_mask is None else (legal & kl_action_mask.bool())
    step_ok = pol_mask if kl_step_mask is None else (pol_mask & kl_step_mask.bool())
    has_sub = sub_mask.sum(dim=-1) >= 2
    kl_row_mask = step_ok & has_sub
    n_kl_steps = 0 if sync_free else int(kl_row_mask.sum().item())

    # Full-legal entropy (unmixed policy; used ONLY on vote screens with ent_coef_vote)
    ent_full_per = -(p_unmixed * torch.where(legal, logp_unmixed, torch.zeros_like(logp_unmixed))).sum(dim=-1)

    # Normal-screen entropy restricted strictly to `sub_mask` (KL-anchored solo actions only):
    # guarantees zero entropy drift / exact 0.0 gradient on KL-exempt actions (MEND, WAIT, etc.)!
    z_sub_behav = torch.where(sub_mask, z_behav, torch.full_like(z_behav, float("-inf")))
    has_sub_any = sub_mask.any(dim=-1, keepdim=True)
    z_sub_behav_safe = torch.where(has_sub_any, z_sub_behav, torch.zeros_like(z_sub_behav))
    logp_sub_behav = torch.log_softmax(z_sub_behav_safe, dim=-1)
    p_sub_behav = torch.where(sub_mask, torch.exp(logp_sub_behav), torch.zeros_like(logp_sub_behav))
    ent_sub_per = -(p_sub_behav * torch.where(sub_mask, logp_sub_behav, torch.zeros_like(logp_sub_behav))).sum(dim=-1)
    ent_sub_per = torch.where(has_sub, ent_sub_per, torch.zeros_like(ent_sub_per))

    eff_ref_probs: Tensor | None = ref_probs
    if eff_ref_probs is None and ref_logits is not None:
        rz = torch.where(sub_mask, ref_logits.float(), torch.full_like(z, float("-inf")))
        r_fin = torch.isfinite(rz).any(dim=-1, keepdim=True)
        rz_safe = torch.where(
            r_fin, rz, torch.where(sub_mask, torch.zeros_like(z), torch.full_like(z, float("-inf")))
        )
        eff_ref_probs = torch.where(sub_mask, torch.softmax(rz_safe, dim=-1), torch.zeros_like(z))

    sw = (
        sample_weights.to(device=dev, dtype=torch.float32)
        if sample_weights is not None
        else torch.ones(B, dtype=torch.float32, device=dev)
    )
    pol_f = pol_mask.float() * sw
    n_pol = (int(n_pol_cpu) if n_pol_cpu is not None else B) if sync_free else int(pol_mask.sum().item())
    pol_w_sum = pol_f.sum()
    kl_sub_mean = torch.zeros((), dtype=torch.float32, device=dev)
    ent_vote_mean = torch.zeros((), dtype=torch.float32, device=dev)
    eff_kl_mp_beta = (
        float(cfg.kl_mp_actions_beta)
        if kl_mp_actions_beta_override is None
        else float(kl_mp_actions_beta_override)
    )
    kl_mp_loss = torch.zeros((), dtype=torch.float32, device=dev)
    n_kl_mp_steps = 0

    run_pol_branch = (n_pol > 0) if sync_free else (n_pol > 0 and float(pol_w_sum.item()) > 0.0)
    if run_pol_branch:
        has_pol_f = (pol_w_sum > 0.0).float() if sync_free else None
        log_ratio = torch.where(pol_mask, chosen_logp - logp_old.float(), torch.zeros_like(chosen_logp))
        log_ratio = log_ratio.clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        adv_safe = torch.where(pol_mask, advantages.float(), torch.zeros_like(advantages.float()))
        surr1 = ratio * adv_safe
        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_safe
        pg_per = -torch.minimum(surr1, surr2)
        pg_loss = (pg_per * pol_f).sum() / pol_w_sum.clamp_min(1e-8)

        seat_ent_scale = (
            (1.0 / n_seats.to(device=dev, dtype=torch.float32).clamp_min(1.0))
            if (ent_coef_seat_scaled and n_seats is not None)
            else torch.ones(B, dtype=torch.float32, device=dev)
        )

        # Normal screens use `ent_sub_per` (strictly over KL-anchored `sub_mask`);
        # MAP / SHARED_EVENT vote screens keep full-legal `ent_full_per` with `cfg.ent_coef_vote`.
        use_vote_ent = (vote_step_mask is not None) if sync_free else (
            vote_step_mask is not None and bool((vote_step_mask & pol_mask).any())
        )
        if use_vote_ent:
            assert vote_step_mask is not None
            vm = vote_step_mask.bool()
            ent_eff_per = torch.where(vm, ent_full_per, ent_sub_per)
            ent_coef_per = torch.where(
                vm,
                torch.full_like(ent_eff_per, float(cfg.ent_coef_vote)),
                torch.full_like(ent_eff_per, float(cfg.ent_coef)) * seat_ent_scale,
            )
            ent_mean = (ent_eff_per * pol_f).sum() / pol_w_sum.clamp_min(1e-8)
            ent_bonus = (ent_coef_per * ent_eff_per * pol_f).sum() / pol_w_sum.clamp_min(1e-8)
            with torch.no_grad():
                vpm = (vm & pol_mask).float() * sw
                ent_vote_mean = (ent_full_per * vpm).sum() / vpm.sum().clamp_min(1e-8)
        else:
            ent_mean = (ent_sub_per * pol_f).sum() / pol_w_sum.clamp_min(1e-8)
            ent_bonus = (float(cfg.ent_coef) * seat_ent_scale * ent_sub_per * pol_f).sum() / pol_w_sum.clamp_min(1e-8)

        if eff_ref_probs is not None and (sync_free or n_kl_steps > 0):
            if eff_kl_beta > 0.0:
                # Conditional log-softmax strictly over sub_mask (unscaled T=1.0 logits -> exact 0 grad on exempt actions!)
                z_sub = torch.where(sub_mask, z, torch.full_like(z, float("-inf")))
                z_sub_safe = torch.where(sub_mask.any(dim=-1, keepdim=True), z_sub, torch.zeros_like(z))
                logp_sub = torch.log_softmax(z_sub_safe, dim=-1)
                rev_kl_per = compute_reverse_kl(logp_sub, eff_ref_probs, sub_mask, eps=1e-6)
                kl_f = kl_row_mask.float() * sw
                kl_init_loss = (rev_kl_per * kl_f).sum() / pol_w_sum.clamp_min(1e-8)
                with torch.no_grad():
                    kl_sub_mean = (rev_kl_per * kl_f).sum() / kl_f.sum().clamp_min(1e-8)
            else:
                # Zero effective beta (e.g. KL ramp warmup update < S): monitor natural drift under no_grad
                # with strictly 0.0 KL loss/gradient added to actor_loss!
                with torch.no_grad():
                    z_sub = torch.where(sub_mask, z.detach(), torch.full_like(z, float("-inf")))
                    z_sub_safe = torch.where(sub_mask.any(dim=-1, keepdim=True), z_sub, torch.zeros_like(z))
                    logp_sub = torch.log_softmax(z_sub_safe, dim=-1)
                    rev_kl_per = compute_reverse_kl(logp_sub, eff_ref_probs, sub_mask, eps=1e-6)
                    kl_f = kl_row_mask.float() * sw
                    kl_init_loss = (rev_kl_per * kl_f).sum() / pol_w_sum.clamp_min(1e-8)
                    kl_sub_mean = (rev_kl_per * kl_f).sum() / kl_f.sum().clamp_min(1e-8)
        else:
            kl_init_loss = torch.where(legal, z_safe, torch.zeros_like(z_safe)).sum() * 0.0

        monitor_kl_mp = (eff_kl_mp_beta <= 0.0) and (ref_mp_mass is not None or ref_probs_full is not None)
        if eff_kl_mp_beta > 0.0 or monitor_kl_mp:
            with torch.set_grad_enabled(eff_kl_mp_beta > 0.0):
                z_mp_src = z if eff_kl_mp_beta > 0.0 else z.detach()
                sub_eff = sub_mask if kl_step_mask is None else (sub_mask & kl_step_mask.bool().unsqueeze(-1))
                mp_mask = legal & (~sub_eff)
                has_mp_row = mp_mask.any(dim=-1)
                has_sub_row = sub_eff.any(dim=-1)
                mixed_mask = pol_mask & has_sub_row & has_mp_row
                pure_mp_mask = pol_mask & (~has_sub_row) & (mp_mask.sum(dim=-1) >= 2)

                # Resolve reference full probs / reference MP mass from cached tensors or ref_logits fallback
                eff_q_full: Tensor | None = ref_probs_full
                if eff_q_full is None and ref_logits is not None and eff_kl_mp_beta > 0.0:
                    rz_all = torch.where(legal, ref_logits.float(), torch.full_like(z_mp_src, float("-inf")))
                    rz_fin = torch.isfinite(rz_all).any(dim=-1, keepdim=True)
                    rz_all_safe = torch.where(
                        rz_fin, rz_all, torch.where(legal, torch.zeros_like(z_mp_src), torch.full_like(z_mp_src, float("-inf")))
                    )
                    eff_q_full = torch.where(legal, torch.softmax(rz_all_safe, dim=-1), torch.zeros_like(z_mp_src))

                eff_q_mp: Tensor | None = None
                if ref_mp_mass is not None:
                    eff_q_mp = ref_mp_mass.to(device=dev, dtype=torch.float32)
                elif eff_q_full is not None:
                    eff_q_mp = (eff_q_full * mp_mask.float()).sum(dim=-1)

                kl_mp_per = torch.zeros(B, dtype=torch.float32, device=dev)
                valid_mp_rows = torch.zeros(B, dtype=torch.bool, device=dev)

                if eff_q_mp is not None and (sync_free or bool(mixed_mask.any())):
                    q_valid = mixed_mask & (eff_q_mp >= 0.0)
                    if sync_free or bool(q_valid.any()):
                        z_leg_t1 = torch.where(legal, z_mp_src, torch.full_like(z_mp_src, float("-inf")))
                        z_leg_t1_safe = torch.where(has_legal, z_leg_t1, torch.zeros_like(z_mp_src))
                        log_z_all = torch.logsumexp(z_leg_t1_safe, dim=-1)

                        z_sub_t1 = torch.where(sub_eff, z_mp_src, torch.full_like(z_mp_src, float("-inf")))
                        z_sub_t1_safe = torch.where(has_sub_row.unsqueeze(-1), z_sub_t1, torch.zeros_like(z_mp_src))
                        log_p_s = (torch.logsumexp(z_sub_t1_safe, dim=-1) - log_z_all).clamp(-30.0, 0.0)

                        z_mp_t1 = torch.where(mp_mask, z_mp_src, torch.full_like(z_mp_src, float("-inf")))
                        z_mp_t1_safe = torch.where(has_mp_row.unsqueeze(-1), z_mp_t1, torch.zeros_like(z_mp_src))
                        log_p_m = (torch.logsumexp(z_mp_t1_safe, dim=-1) - log_z_all).clamp(-30.0, 0.0)

                        p_s = torch.exp(log_p_s)
                        p_m = torch.exp(log_p_m)
                        q_m = eff_q_mp.clamp(1e-6, 1.0 - 1e-6)
                        q_s = (1.0 - q_m).clamp(1e-6, 1.0 - 1e-6)
                        kl_bin = (p_m * (log_p_m - torch.log(q_m)) + p_s * (log_p_s - torch.log(q_s))).clamp_min(0.0)
                        kl_mp_per = torch.where(q_valid, kl_bin, kl_mp_per)
                        valid_mp_rows = valid_mp_rows | q_valid

                if eff_q_full is not None and (sync_free or bool(pure_mp_mask.any())):
                    q_full_ok = pure_mp_mask & (eff_q_full.sum(dim=-1) > 0.5)
                    if sync_free or bool(q_full_ok.any()):
                        z_leg_t1 = torch.where(legal, z_mp_src, torch.full_like(z_mp_src, float("-inf")))
                        z_leg_t1_safe = torch.where(has_legal, z_leg_t1, torch.zeros_like(z_mp_src))
                        logp_leg_t1 = torch.log_softmax(z_leg_t1_safe, dim=-1)
                        kl_vote = compute_reverse_kl(logp_leg_t1, eff_q_full, legal, eps=1e-6)
                        kl_mp_per = torch.where(q_full_ok, kl_vote, kl_mp_per)
                        valid_mp_rows = valid_mp_rows | q_full_ok

                if sync_free:
                    n_kl_mp_steps = 0
                    mp_w = valid_mp_rows.float() * sw
                    kl_mp_loss = ((kl_mp_per * mp_w).sum() / pol_w_sum.clamp_min(1e-8)) * (mp_w.sum() > 0.0).float()
                else:
                    n_kl_mp_steps = int(valid_mp_rows.sum().item())
                    if n_kl_mp_steps > 0:
                        kl_mp_loss = (kl_mp_per * valid_mp_rows.float() * sw).sum() / pol_w_sum.clamp_min(1e-8)
                    else:
                        kl_mp_loss = torch.where(legal, z_safe, torch.zeros_like(z_safe)).sum() * 0.0

        actor_loss = pg_loss - ent_bonus
        if eff_kl_beta > 0.0:
            actor_loss = actor_loss + eff_kl_beta * kl_init_loss
        if eff_kl_mp_beta > 0.0:
            actor_loss = actor_loss + eff_kl_mp_beta * kl_mp_loss
        if has_pol_f is not None:
            pg_loss = pg_loss * has_pol_f
            ent_mean = ent_mean * has_pol_f
            kl_init_loss = kl_init_loss * has_pol_f
            kl_mp_loss = kl_mp_loss * has_pol_f
            actor_loss = actor_loss * has_pol_f
        with torch.no_grad():
            approx_kl = ((((ratio - 1.0) - log_ratio) * pol_f).sum() / pol_w_sum.clamp_min(1e-8)).clamp_min(0.0)
            clipped = ((ratio - 1.0).abs() > cfg.clip_eps).float()
            clipfrac = (clipped * pol_f).sum() / pol_w_sum.clamp_min(1e-8)
            if has_pol_f is not None:
                approx_kl = approx_kl * has_pol_f
                clipfrac = clipfrac * has_pol_f
    else:
        zero_a = torch.where(legal, z_safe, torch.zeros_like(z_safe)).sum() * 0.0
        pg_loss = zero_a
        kl_init_loss = zero_a
        ent_mean = zero_a
        actor_loss = zero_a
        approx_kl = torch.zeros((), dtype=torch.float32, device=dev)
        clipfrac = torch.zeros((), dtype=torch.float32, device=dev)

    # Centralized Critic value loss + team win-rate BCE loss (INCLUDES replaced steps!)
    critic_loss, vf_loss, win_bce_loss, n_val = compute_mp_critic_losses(
        critic_value,
        critic_pwin_logit,
        returns=returns,
        values_old=values_old,
        win_target=win_target,
        win_mask=win_mask,
        val_mask=val_mask,
        vf_coef=cfg.vf_coef,
        win_bce_coef=cfg.win_bce_coef,
        vf_loss_type=cfg.vf_loss_type,
        value_clip=cfg.value_clip,
        value_norm=value_norm,
        critic_value_logits=critic_value_logits,
        hl_gauss_edges=hl_gauss_edges,
        hl_gauss_vmin=hl_gauss_vmin,
        hl_gauss_vmax=hl_gauss_vmax,
        hl_gauss_sigma=hl_gauss_sigma,
        sample_weights=sample_weights,
        sync_free=sync_free,
        n_val_cpu=n_val_cpu,
    )

    return MpPPOLossOut(
        actor_loss=actor_loss,
        critic_loss=critic_loss,
        pg_loss=pg_loss.detach(),
        kl_init_loss=kl_init_loss.detach(),
        vf_loss=vf_loss.detach(),
        win_bce_loss=win_bce_loss.detach(),
        entropy=ent_mean.detach(),
        approx_kl=approx_kl.detach(),
        clipfrac=clipfrac.detach(),
        n_pol_steps=n_pol,
        n_val_steps=n_val,
        n_replaced_steps=int(n_replaced),
        n_kl_steps=n_kl_steps,
        kl_sub_mean=kl_sub_mean.detach(),
        entropy_vote=ent_vote_mean.detach(),
        kl_mp_loss=kl_mp_loss.detach(),
        n_kl_mp_steps=n_kl_mp_steps,
    )


__all__ = [
    "MpPPOConfig",
    "MpPPOLossOut",
    "compute_auroc",
    "compute_explained_variance",
    "compute_kl_betas",
    "compute_kl_ramp_scale",
    "compute_mp_critic_losses",
    "compute_mp_ppo_losses",
    "compute_reverse_kl",
    "linear_kl_beta",
    "map_step_actions_to_batch_cols",
    "normalize_advantages_masked",
]
