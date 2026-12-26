"""Global B2 (`GlobalPolicy + team_features`) PPO Trainer (SpireNet v2.0 Recipe).

Adapts the verified M2 / SpireNet v2.0 PPO recipe (`macro_micro` GAE + `seat_trace_decay`,
HL-Gauss 51-bin dual-head Critic, Value Warmup, `T=0.5` + strategic OOC/vote exploration,
IPW confident-decision subsampling, hard-case `seed_replay`, BF16 packed Varlen, fused AdamW,
EMA shadow weights, atomic `team_global_b2/1` checkpoints & resume) directly to the single-frame
Global B2 policy without modifying `multiplayer/` or `spirenet/`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from spire.distributions import legal_uniform_log_probs
from torch import Tensor, nn

from spire_coop.config import default_host_cmd
from spire_coop.models.global_policy import (
    FORMAT as GLOBAL_CKPT_FORMAT,
)
from spire_coop.models.global_policy import (
    GlobalFrame,
    GlobalPolicy,
    collate_global_batch,
    move_batch_to_device,
)
from spire_coop.models.mp_packed import CriticPackedMeta, forward_team_critic_packed
from spire_coop.models.mp_student import CentralizedTeamCritic, CriticOut, TeamCriticExtras
from spire_coop.models.team_features import TEAM_FEATURES_PREFIX
from spire_coop.multiplayer.distill.rollout import compute_shaping_scale
from spire_coop.multiplayer.env.global_ppo_env import (
    DEFAULT_EXPLORATION_BY_KIND,
    GlobalPPOEnvPool,
    GlobalPPOPoolConfig,
    GlobalPPOStepItem,
)
from spire_coop.multiplayer.global_sft import (
    _optimizer_state_to_cpu,
    _optimizer_state_to_device,
    atomic_torch_save,
    atomic_write_json,
    capture_rng_state,
    restore_rng_state,
)
from spire_coop.multiplayer.rl.ppo import compute_mp_critic_losses
from spire_coop.runtime.gpu_telemetry import GpuTelemetry
from spire_coop.solo.rl.ppo_math import compute_explained_variance

PPO_RESUME_FORMAT = "team_global_b2_ppo_resume/1"
DEFAULT_CONFIDENT_EXEMPT_KINDS = (1, 5, 6, 7, 8, 9)  # MAP, CARD_REWARD, EVENT, SHOP, REST, TREASURE


# ---------------------------------------------------------------- Critic adapter & packed parity


def build_global_critic(
    actor_policy: GlobalPolicy,
    *,
    init_ckpt: Path | None = None,
    freeze_backbone: bool = True,
    unfreeze_top_k: int = 2,
    value_bins: int = 51,
    value_vmin: float = -0.5,
    value_vmax: float = 2.5,
    value_sigma: float = 0.05,
) -> CentralizedTeamCritic:
    """Build a standalone HL-Gauss 51-bin `CentralizedTeamCritic` initialized from `actor_policy`.

    Instantiates a fresh `GlobalPolicy` encoder so all `team_features` forward hooks are bound
    strictly to the critic's own modules (zero shared closures or gradients with the actor).
    """
    enc_pol = GlobalPolicy(
        str(actor_policy.device),
        ckpt=init_ckpt,
        bf16=actor_policy.bf16,
        use_packed=actor_policy.use_packed,
        compile_mode="off",
        team_features=actor_policy.team_features,
    )
    enc_pol.net.load_state_dict(actor_policy.net.state_dict(), strict=True)
    critic = CentralizedTeamCritic(
        actor_policy.tok.layout,
        None,
        pretrained_encoder=enc_pol.net,
        freeze_backbone=bool(freeze_backbone),
        unfreeze_top_k=int(unfreeze_top_k),
        use_value_norm=(int(value_bins) <= 0),
        value_bins=int(value_bins),
        value_vmin=float(value_vmin),
        value_vmax=float(value_vmax),
        value_sigma=float(value_sigma),
    ).to(actor_policy.device)
    critic.configure_backbone_freezing(
        freeze_backbone=bool(freeze_backbone),
        unfreeze_top_k=int(unfreeze_top_k),
    )
    return critic


def build_critic_packed_meta_from_actor(meta: Any) -> CriticPackedMeta:
    """O(1) zero-copy wrapper adapting Actor's `PackedMeta` to `CriticPackedMeta` (`v_n_priv_total=0`)."""
    dev = meta.cu_seqlens.device
    return CriticPackedMeta(
        trunk_meta=meta,
        trunk_max_seqlen=int(meta.max_seqlen),
        v_cu_seqlens=meta.cu_seqlens,
        v_max_seqlen=int(meta.max_seqlen),
        v_n_total=int(meta.n_valid_total),
        v_n_priv_total=0,
        v_h_dst=torch.arange(int(meta.n_valid_total), dtype=torch.long, device=dev),
        v_p_src_flat=torch.empty(0, dtype=torch.long, device=dev),
        v_p_dst=torch.empty(0, dtype=torch.long, device=dev),
        v_global_idx=meta.global_packed_idx,
    )


def forward_global_critic(
    critic: CentralizedTeamCritic,
    batch: dict[str, Any],
    meta: Any | None,
    n_seats: Tensor,
    acting_seats: Tensor,
    *,
    use_packed: bool = True,
    bf16: bool = False,
    sync_free: bool = False,
) -> CriticOut:
    """Forward `CentralizedTeamCritic` on a Global B2 batch (packed or dense)."""
    extras = TeamCriticExtras(
        n_seats=n_seats.to(device=batch["tok_mask"].device, dtype=torch.long),
        acting_seat=acting_seats.to(device=batch["tok_mask"].device, dtype=torch.long).clamp(0, 3),
    )
    if use_packed and meta is not None:
        c_meta = build_critic_packed_meta_from_actor(meta)
        return forward_team_critic_packed(
            critic,
            batch,
            extras,
            meta=c_meta,
            bf16=bf16,
            varlen_mode="auto",
            sync_free=sync_free,
        )
    return critic(batch, extras, bf16=bf16)


def make_critic_eval_fn(
    critic: CentralizedTeamCritic,
    tok: Any,
    *,
    device: torch.device,
    use_packed: bool,
    bf16: bool,
    g_in_combat_slot: int | None,
    promote_powers: bool,
    eval_batch_size: int = 512,
):
    """Return batched `(frames, n_seats, acting_seats) -> float32[N]` value predictor for rollout GAE."""

    if eval_batch_size <= 0:
        raise ValueError("critic eval batch must be positive")

    @torch.inference_mode()
    def _eval(
        frames: Sequence[GlobalFrame],
        n_seats: Sequence[int],
        acting_seats: Sequence[int],
    ) -> np.ndarray:
        if not frames:
            return np.zeros(0, dtype=np.float32)
        was_train = critic.training
        critic.eval()
        use_cuda = device.type == "cuda"
        chunks: list[Tensor] = []

        def prepare(lo: int):
            return collate_global_batch(
                tok,
                frames[lo : lo + eval_batch_size],
                use_packed=use_packed,
                g_in_combat_slot=g_in_combat_slot,
                promote_powers=promote_powers,
                pin_memory=use_cuda,
            )

        try:
            seats = torch.tensor((n_seats, acting_seats), dtype=torch.long, pin_memory=use_cuda)
            seats = seats.to(device, non_blocking=use_cuda)
            # Keep one batch in flight and preserve value order for GAE.
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(prepare, 0)
                for lo in range(0, len(frames), eval_batch_size):
                    hi = min(len(frames), lo + eval_batch_size)
                    b_cpu, m_cpu = pending.result()
                    if hi < len(frames):
                        pending = pool.submit(prepare, hi)
                    batch, meta = move_batch_to_device(b_cpu, m_cpu, device, non_blocking=use_cuda)
                    cout = forward_global_critic(
                        critic,
                        batch,
                        meta,
                        seats[0, lo:hi],
                        seats[1, lo:hi],
                        use_packed=use_packed,
                        bf16=bf16,
                        sync_free=True,
                    )
                    chunks.append(cout.value.detach().float())
        finally:
            if was_train:
                critic.train()
        return torch.cat(chunks, dim=0).cpu().numpy()

    return _eval


# ---------------------------------------------------------------- Confident subsampling (unbiased IPW)


def subsample_global_confident_items(
    items: Sequence[GlobalPPOStepItem],
    *,
    tau: float = 0.90,
    keep: float = 0.20,
    exempt_kinds: Sequence[int] = DEFAULT_CONFIDENT_EXEMPT_KINDS,
    rng: np.random.Generator | None = None,
) -> tuple[list[GlobalPPOStepItem], np.ndarray, dict[str, float]]:
    """Horvitz-Thompson unbiased confident-decision subsampling for Global PPO.

    Strictly exempts strategic OOC & vote kinds (`MAP`, `CARD_REWARD`, `EVENT`, `SHOP`, `REST`,
    `TREASURE`), `is_vote_explore`, and `has_mp_exclusive` (MEND / ally-target / MP-only cards).
    Kept confident combat steps receive IPW weight `1.0 / keep`; all exempt/non-confident steps
    receive weight `1.0`.
    """
    n = len(items)
    if n == 0 or tau >= 1.0 or keep >= 1.0:
        return (
            list(items),
            np.ones(n, dtype=np.float32),
            {
                "conf_frac": 0.0,
                "conf_kept_frac": 1.0,
                "conf_n_kept": float(n),
                "conf_n_dropped": 0.0,
            },
        )
    if not (0.0 < keep < 1.0):
        raise ValueError(f"confident keep must be in (0, 1], got {keep}")
    gen = rng if rng is not None else np.random.default_rng(0)
    exempt_set = {int(k) for k in exempt_kinds}

    kept_items: list[GlobalPPOStepItem] = []
    weights: list[float] = []
    n_conf = 0
    n_drop = 0
    inv_keep = 1.0 / float(keep)
    for it in items:
        is_exempt = (
            int(it.frame_kind) in exempt_set
            or bool(it.is_vote_explore)
            or bool(it.has_mp_exclusive)
            or int(it.n_legal) <= 1
        )
        if (not is_exempt) and float(it.beh_max_prob) >= float(tau):
            n_conf += 1
            if float(gen.random()) < float(keep):
                kept_items.append(it)
                weights.append(inv_keep)
            else:
                n_drop += 1
        else:
            kept_items.append(it)
            weights.append(1.0)
    stats = {
        "conf_frac": float(n_conf) / max(1, n),
        "conf_kept_frac": float(len(kept_items)) / max(1, n),
        "conf_n_kept": float(len(kept_items)),
        "conf_n_dropped": float(n_drop),
    }
    return kept_items, np.asarray(weights, dtype=np.float32), stats


# ---------------------------------------------------------------- Losses & Optimizers


@dataclass
class GlobalPPOLossOut:
    actor_loss: Tensor
    critic_loss: Tensor
    pg_loss: Tensor
    vf_loss: Tensor
    win_bce_loss: Tensor
    entropy: Tensor
    approx_kl: Tensor
    clipfrac: Tensor
    kl_combat: Tensor
    kl_ooc: Tensor
    kl_combat_sum: Tensor
    kl_combat_den: Tensor
    kl_ooc_sum: Tensor
    kl_ooc_den: Tensor
    agree_combat_sum: Tensor
    agree_ooc_sum: Tensor


def compute_global_ppo_loss(
    actor_logits: Tensor,
    critic_out: CriticOut,
    *,
    actions: Tensor,  # [B] int64 Host Action IDs
    logp_old: Tensor,  # [B] float32 behavior logp
    advantages: Tensor,  # [B] float32 (already masked-normalized)
    returns: Tensor,  # [B] float32
    values_old: Tensor,  # [B] float32
    win_target: Tensor,  # [B] float32
    win_mask: Tensor,  # [B] bool
    is_combat: Tensor,  # [B] bool
    pol_mask: Tensor,  # [B] bool (n_legal > 1)
    val_mask: Tensor,  # [B] bool
    behavior_temp: Tensor,  # [B] float32
    behavior_eps: Tensor,  # [B] float32
    sample_weights: Tensor,  # [B] float32 IPW weights
    vote_mask: Tensor | None = None,
    ref_logits: Tensor | None = None,
    clip_eps: float = 0.1,
    ent_coef: float = 0.0,
    ent_coef_vote: float = 0.0,
    kl_combat_beta: float = 0.0,
    kl_ooc_beta: float = 0.0,
    vf_coef: float = 0.5,
    win_bce_coef: float = 0.25,
    hl_gauss_edges: Tensor | None = None,
    hl_gauss_vmin: float = -0.5,
    hl_gauss_vmax: float = 2.5,
    hl_gauss_sigma: float = 0.05,
    sync_free: bool = False,
    pg_scale: float = 1.0,
    kl_combat_denom: float | None = None,
    kl_ooc_denom: float | None = None,
) -> GlobalPPOLossOut:
    """Compute exact-ratio Global PPO actor loss + HL-Gauss 51-bin critic loss + optional ref KL."""
    dev = actor_logits.device
    z = actor_logits.float()
    finite = torch.isfinite(z)
    has_any = finite.any(dim=-1, keepdim=True)
    t_row = behavior_temp.to(device=dev, dtype=torch.float32).clamp_min(1e-6).unsqueeze(-1)
    eps_t = behavior_eps.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0 - 1e-7)
    z_t = z / t_row
    z_safe = torch.where(
        finite, z_t, torch.where(~has_any, torch.zeros_like(z_t), torch.full_like(z_t, float("-inf")))
    )
    # Exact behavior logp matching `sample_actions_logp_and_maxp` (ratio == 1.0 at unchanged weights!)
    logp_behav = torch.where(
        finite | (~has_any),
        legal_uniform_log_probs(z_safe, eps_t),
        torch.full_like(z_safe, float("-inf")),
    )
    logp_new = logp_behav.gather(1, actions.long().unsqueeze(1)).squeeze(1)

    # Unmixed policy entropy at T=1 (standard SpireNet convention)
    z_raw_safe = torch.where(
        finite, z, torch.where(~has_any, torch.zeros_like(z), torch.full_like(z, float("-inf")))
    )
    logp_raw = torch.log_softmax(z_raw_safe, dim=-1)
    p_raw = torch.where(finite | (~has_any), torch.exp(logp_raw), torch.zeros_like(logp_raw))
    ent_per = -(p_raw * torch.where(finite | (~has_any), logp_raw, torch.zeros_like(logp_raw))).sum(dim=-1)

    sw = sample_weights.to(device=dev, dtype=torch.float32)
    pol_w = pol_mask.float() * sw
    pol_w_sum = pol_w.sum()
    has_pol = (pol_w_sum > 0.0).float()

    log_ratio = (logp_new - logp_old.float()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.float()
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
    pg_per = -torch.minimum(surr1, surr2)
    pg_loss = ((pg_per * pol_w).sum() / pol_w_sum.clamp_min(1e-8)) * has_pol

    approx_kl_per = (ratio - 1.0) - log_ratio
    approx_kl = ((approx_kl_per * pol_w).sum() / pol_w_sum.clamp_min(1e-8)) * has_pol
    clip_per = ((ratio - 1.0).abs() > float(clip_eps)).float()
    clipfrac = ((clip_per * pol_w).sum() / pol_w_sum.clamp_min(1e-8)) * has_pol
    entropy = ((ent_per * pol_w).sum() / pol_w_sum.clamp_min(1e-8)) * has_pol

    if vote_mask is not None and float(ent_coef_vote) > 0.0:
        ent_c_row = torch.where(
            vote_mask,
            torch.full_like(ent_per, float(ent_coef_vote)),
            torch.full_like(ent_per, float(ent_coef)),
        )
        ent_bonus = ((ent_c_row * ent_per * pol_w).sum() / pol_w_sum.clamp_min(1e-8)) * has_pol
    else:
        ent_bonus = float(ent_coef) * entropy

    # Optional reference Reverse-KL + greedy-agreement monitoring (and opt-in regularization when beta > 0)
    if ref_logits is not None:
        r_z = ref_logits.float()
        r_fin = torch.isfinite(r_z) & finite
        r_has = r_fin.any(dim=-1, keepdim=True)
        r_safe = torch.where(
            r_fin, r_z, torch.where(~r_has, torch.zeros_like(r_z), torch.full_like(r_z, float("-inf")))
        )
        cur_safe = torch.where(
            r_fin, z, torch.where(~r_has, torch.zeros_like(z), torch.full_like(z, float("-inf")))
        )
        logp_r = torch.log_softmax(r_safe, dim=-1)
        logp_c = torch.log_softmax(cur_safe, dim=-1)
        p_c = torch.where(r_fin, torch.exp(logp_c), torch.zeros_like(logp_c))
        kl_per = (
            (p_c * torch.where(r_fin, logp_c - logp_r, torch.zeros_like(logp_c))).sum(dim=-1).clamp_min(0.0)
        )
        agree_per = (cur_safe.argmax(dim=-1) == r_safe.argmax(dim=-1)).float()
        cmb_w = pol_w * is_combat.float()
        ooc_w = pol_w * (~is_combat).float()
        kl_combat_sum = (kl_per * cmb_w).sum()
        kl_combat_den = cmb_w.sum()
        kl_ooc_sum = (kl_per * ooc_w).sum()
        kl_ooc_den = ooc_w.sum()
        agree_combat_sum = (agree_per * cmb_w).sum()
        agree_ooc_sum = (agree_per * ooc_w).sum()
        kl_combat = (kl_combat_sum / kl_combat_den.clamp_min(1e-8)) * (kl_combat_den > 0.0).float()
        kl_ooc = (kl_ooc_sum / kl_ooc_den.clamp_min(1e-8)) * (kl_ooc_den > 0.0).float()
    else:
        zero_s = z.new_zeros(())
        kl_combat = zero_s
        kl_ooc = zero_s
        kl_combat_sum = zero_s
        kl_combat_den = zero_s
        kl_ooc_sum = zero_s
        kl_ooc_den = zero_s
        agree_combat_sum = zero_s
        agree_ooc_sum = zero_s

    actor_loss = (pg_loss - ent_bonus) * float(pg_scale)
    if float(kl_combat_beta) > 0.0 and ref_logits is not None:
        if kl_combat_denom is not None:
            if float(kl_combat_denom) > 0.0:
                actor_loss = actor_loss + float(kl_combat_beta) * (kl_combat_sum / float(kl_combat_denom))
        else:
            actor_loss = actor_loss + float(kl_combat_beta) * kl_combat * float(pg_scale)
    if float(kl_ooc_beta) > 0.0 and ref_logits is not None:
        if kl_ooc_denom is not None:
            if float(kl_ooc_denom) > 0.0:
                actor_loss = actor_loss + float(kl_ooc_beta) * (kl_ooc_sum / float(kl_ooc_denom))
        else:
            actor_loss = actor_loss + float(kl_ooc_beta) * kl_ooc * float(pg_scale)

    critic_loss, vf_loss, win_bce_loss, _n_val = compute_mp_critic_losses(
        critic_out.value,
        critic_out.pwin_logit,
        returns=returns,
        values_old=values_old,
        win_target=win_target,
        win_mask=win_mask,
        val_mask=val_mask,
        vf_coef=float(vf_coef),
        win_bce_coef=float(win_bce_coef),
        critic_value_logits=critic_out.value_logits,
        hl_gauss_edges=hl_gauss_edges,
        hl_gauss_vmin=float(hl_gauss_vmin),
        hl_gauss_vmax=float(hl_gauss_vmax),
        hl_gauss_sigma=float(hl_gauss_sigma),
        sample_weights=sw,
        sync_free=sync_free,
    )
    return GlobalPPOLossOut(
        actor_loss=actor_loss,
        critic_loss=critic_loss,
        pg_loss=pg_loss,
        vf_loss=vf_loss,
        win_bce_loss=win_bce_loss,
        entropy=entropy,
        approx_kl=approx_kl,
        clipfrac=clipfrac,
        kl_combat=kl_combat,
        kl_ooc=kl_ooc,
        kl_combat_sum=kl_combat_sum,
        kl_combat_den=kl_combat_den,
        kl_ooc_sum=kl_ooc_sum,
        kl_ooc_den=kl_ooc_den,
        agree_combat_sum=agree_combat_sum,
        agree_ooc_sum=agree_ooc_sum,
    )


def _make_adamw(
    groups: list[dict[str, Any]],
    *,
    device: torch.device,
    fused_mode: str = "auto",
) -> tuple[torch.optim.AdamW, bool]:
    if fused_mode not in ("auto", "on", "off"):
        raise ValueError(f"fused_mode must be auto|on|off, got {fused_mode!r}")
    want_fused = (fused_mode == "on") or (fused_mode == "auto" and device.type == "cuda")
    if want_fused:
        if device.type != "cuda":
            if fused_mode == "on":
                raise ValueError("--fused-adamw on requires a CUDA device")
            want_fused = False
        else:
            try:
                return torch.optim.AdamW(groups, fused=True), True
            except Exception:
                if fused_mode == "on":
                    raise
                want_fused = False
    return torch.optim.AdamW(groups), False


def build_global_actor_optimizer(
    net: nn.Module,
    *,
    lr: float,
    feature_lr: float | None,
    weight_decay: float,
    device: torch.device,
    fused_mode: str = "auto",
) -> tuple[torch.optim.AdamW, bool]:
    """Build Actor AdamW (skips frozen `value.*`; supports higher LR for `team_features.*`)."""
    # Freeze unused solo value head on Actor (Global PPO uses standalone HL-Gauss critic)
    if hasattr(net, "value") and net.value is not None:
        net.value.requires_grad_(False)
    base_d, base_nd, feat_d, feat_nd = [], [], [], []
    f_lr = float(lr if feature_lr is None else feature_lr)
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_feat = name.startswith(TEAM_FEATURES_PREFIX)
        if p.ndim >= 2:
            (feat_d if is_feat else base_d).append(p)
        else:
            (feat_nd if is_feat else base_nd).append(p)
    groups: list[dict[str, Any]] = []
    for params, glr, gwd in (
        (base_d, float(lr), float(weight_decay)),
        (base_nd, float(lr), 0.0),
        (feat_d, f_lr, float(weight_decay)),
        (feat_nd, f_lr, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": glr, "base_lr": glr, "weight_decay": gwd})
    return _make_adamw(groups, device=device, fused_mode=fused_mode)


def build_global_critic_optimizer(
    critic: CentralizedTeamCritic,
    *,
    lr: float,
    backbone_lr_scale: float = 0.3,
    weight_decay: float = 0.0,
    device: torch.device,
    fused_mode: str = "auto",
) -> tuple[torch.optim.AdamW, bool]:
    """Build Critic AdamW (full `lr` on value/HL-Gauss/pwin heads, scaled `lr` on top-K blocks)."""
    head_ids = {id(p) for p in critic.head_parameters()}
    h_d, h_nd, b_d, b_nd = [], [], [], []
    bb_lr = float(lr) * float(backbone_lr_scale)
    for p in critic.parameters():
        if not p.requires_grad:
            continue
        in_head = id(p) in head_ids
        if p.ndim >= 2:
            (h_d if in_head else b_d).append(p)
        else:
            (h_nd if in_head else b_nd).append(p)
    groups: list[dict[str, Any]] = []
    for params, glr, gwd, role in (
        (h_d, float(lr), float(weight_decay), "head"),
        (h_nd, float(lr), 0.0, "head"),
        (b_d, bb_lr, float(weight_decay), "backbone"),
        (b_nd, bb_lr, 0.0, "backbone"),
    ):
        if params:
            groups.append(
                {
                    "params": params,
                    "lr": glr,
                    "base_lr": glr,
                    "weight_decay": gwd,
                    "role": role,
                }
            )
    return _make_adamw(groups, device=device, fused_mode=fused_mode)


def set_critic_optimizer_lr(critic_opt: torch.optim.Optimizer, lr: float, backbone_lr_scale: float) -> None:
    """Update Critic optimizer group LRs cleanly (used to switch between Warmup LR and PPO LR)."""
    head_lr = float(lr)
    bb_lr = float(lr) * float(backbone_lr_scale)
    for g in critic_opt.param_groups:
        role = g.get("role")
        if role == "backbone":
            g["lr"] = bb_lr
        elif role == "head":
            g["lr"] = head_lr
        else:
            # Backward-compatible fallback for restored param groups without explicit role
            base = float(g.get("base_lr", head_lr))
            g["lr"] = head_lr if abs(base - head_lr) <= abs(base - bb_lr) else bb_lr


class WarmupEpisodeBuffer:
    """Episode-level FIFO replay buffer with strict held-out validation split for Phase 0 MC Warmup."""

    def __init__(
        self,
        *,
        max_train_steps: int = 400_000,
        val_frac: float = 0.20,
        max_val_steps: int | None = None,
    ) -> None:
        self.max_train_steps = max(1, int(max_train_steps))
        self.val_frac = max(0.0, min(0.5, float(val_frac)))
        self.max_val_steps = (
            max(1, int(max_val_steps))
            if max_val_steps is not None
            else max(20_000, int(round(self.max_train_steps * max(self.val_frac, 0.1))))
        )
        self.train_eps: deque[list[GlobalPPOStepItem]] = deque()
        self.val_eps: deque[list[GlobalPPOStepItem]] = deque()
        self.train_steps = 0
        self.val_steps = 0
        self._ep_counter = 0

    def add_items(self, items: Sequence[GlobalPPOStepItem]) -> tuple[int, int]:
        by_ep: dict[Any, list[GlobalPPOStepItem]] = {}
        order: list[Any] = []
        for it in items:
            key = it.ep_key if it.ep_key is not None else ("anon", id(it) // 1)
            if key not in by_ep:
                by_ep[key] = []
                order.append(key)
            by_ep[key].append(it)
        n_tr = 0
        n_va = 0
        for key in order:
            ep_items = by_ep[key]
            idx = self._ep_counter
            self._ep_counter += 1
            # Deterministic exact-proportion split so val never starves and episodes never leak
            to_val = self.val_frac > 0.0 and (int((idx + 1) * self.val_frac) > int(idx * self.val_frac))
            if to_val and (self.train_eps or len(order) >= 2):
                self.val_eps.append(ep_items)
                self.val_steps += len(ep_items)
                n_va += 1
                while len(self.val_eps) > 1 and self.val_steps > self.max_val_steps:
                    old = self.val_eps.popleft()
                    self.val_steps -= len(old)
            else:
                self.train_eps.append(ep_items)
                self.train_steps += len(ep_items)
                n_tr += 1
                while len(self.train_eps) > 1 and self.train_steps > self.max_train_steps:
                    old = self.train_eps.popleft()
                    self.train_steps -= len(old)
        return n_tr, n_va

    def sample_train_items(self, max_steps: int, rng: np.random.Generator) -> list[GlobalPPOStepItem]:
        flat = [it for ep in self.train_eps for it in ep]
        if max_steps > 0 and len(flat) > max_steps:
            idx = rng.choice(len(flat), size=int(max_steps), replace=False)
            return [flat[int(i)] for i in idx]
        return flat

    def get_val_items(self, max_steps: int = 32768) -> list[GlobalPPOStepItem]:
        flat = [it for ep in self.val_eps for it in ep]
        if max_steps > 0 and len(flat) > max_steps:
            # Deterministic stride slice so val EV stays comparable across rounds
            step = max(1, len(flat) // max_steps)
            return flat[::step][:max_steps]
        return flat


# ---------------------------------------------------------------- EMA & Checkpoints


def init_ema_shadow(net: nn.Module) -> dict[str, Tensor]:
    return {
        k: (v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone())
        for k, v in net.state_dict().items()
    }


@torch.no_grad()
def update_ema_shadow(net: nn.Module, ema_shadow: dict[str, Tensor], decay: float) -> None:
    d = float(decay)
    for k, v in net.state_dict().items():
        cur = v.detach().cpu()
        if v.is_floating_point():
            ema_shadow[k].mul_(d).add_(cur.float(), alpha=(1.0 - d))
        else:
            ema_shadow[k].copy_(cur)


def save_global_infer_ckpt(
    path: Path,
    state_dict: Mapping[str, Tensor],
    *,
    actor: GlobalPolicy,
    step: int,
    bf16: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Atomically write `team_global_b2/1` inference checkpoint (compatible with `GlobalPolicy`)."""
    sd: dict[str, Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        if bf16 and t.is_floating_point():
            t = t.to(torch.bfloat16)
        sd[k] = t.clone()
    payload: dict[str, Any] = {
        "format": GLOBAL_CKPT_FORMAT,
        "dtype": "bfloat16" if bf16 else "float32",
        "state_dict": sd,
        "step": int(step),
        "vocab_hash": int(actor.vocab.hash),
        "student_config": actor.net.cfg.to_dict(),
        "tokenizer_config": dataclasses.asdict(actor.tok.config),
        "val": dict(extra) if extra is not None else None,
    }
    if actor.team_features:
        payload["team_features"] = True
    atomic_torch_save(payload, path)


def save_ppo_resume_ckpt(
    path: Path,
    *,
    actor: GlobalPolicy,
    ema_shadow: Mapping[str, Tensor],
    critic: CentralizedTeamCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    update: int,
    warmup_done: bool,
    warmup_updates: int,
    urows: int,
    config_check: Mapping[str, Any],
) -> None:
    payload = {
        "format": PPO_RESUME_FORMAT,
        "student_config": actor.net.cfg.to_dict(),
        "tokenizer_config": dataclasses.asdict(actor.tok.config),
        "update": int(update),
        "warmup_done": bool(warmup_done),
        "warmup_updates": int(warmup_updates),
        "urows": int(urows),
        "actor_state_dict": {
            k: (v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone())
            for k, v in actor.net.state_dict().items()
        },
        "ema_shadow": {k: v.detach().cpu().clone() for k, v in ema_shadow.items()},
        "critic_state_dict": {
            k: (v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone())
            for k, v in critic.state_dict().items()
        },
        "actor_opt_state_dict": _optimizer_state_to_cpu(actor_opt.state_dict()),
        "critic_opt_state_dict": _optimizer_state_to_cpu(critic_opt.state_dict()),
        "rng_state": capture_rng_state(),
        "config_check": dict(config_check),
    }
    atomic_torch_save(payload, path)


# ---------------------------------------------------------------- Training step & CLI


@dataclass
class _RolloutScalars:
    indices: Tensor
    floats: Tensor
    masks: Tensor

    def select(self, rows: np.ndarray) -> dict[str, Tensor]:
        # Group the gathers by dtype so action IDs never round-trip through float32.
        idx = torch.from_numpy(rows).to(self.indices.device, non_blocking=True)
        selected = {}
        for names, block in (
            (("ns", "as", "act"), self.indices),
            (("lp_old", "adv", "ret", "vo", "wt", "bt", "be", "sw"), self.floats),
            (("wm", "cmb", "pm", "vm", "vote"), self.masks),
        ):
            selected.update(zip(names, block.index_select(1, idx).unbind(0), strict=True))
        return selected


def _pack_rollout_scalars(
    items: Sequence[GlobalPPOStepItem],
    adv_norm: np.ndarray,
    returns: np.ndarray,
    old_values: np.ndarray,
    weights: np.ndarray,
    combat: np.ndarray,
    policy_mask: np.ndarray,
    device: torch.device,
) -> _RolloutScalars:
    def upload(values, dtype):
        block = torch.from_numpy(np.asarray(values, dtype=dtype))
        if device.type == "cuda":
            block = block.pin_memory()
        return block.to(device, non_blocking=True)

    return _RolloutScalars(
        upload(
            [[it.n_seats for it in items], [it.acting_seat for it in items], [it.action for it in items]],
            np.int64,
        ),
        upload(
            [
                [it.logp_old for it in items],
                adv_norm,
                returns,
                old_values,
                [it.win for it in items],
                [it.behavior_temp for it in items],
                [it.behavior_eps for it in items],
                weights,
            ],
            np.float32,
        ),
        upload(
            [
                [it.win_mask for it in items],
                combat,
                policy_mask,
                np.ones(len(items), dtype=bool),
                [it.is_vote_explore for it in items],
            ],
            np.bool_,
        ),
    )


def _ppo_update_pass(
    actor: GlobalPolicy,
    critic: CentralizedTeamCritic,
    actor_opt: torch.optim.Optimizer | None,
    critic_opt: torch.optim.Optimizer,
    items: Sequence[GlobalPPOStepItem],
    weights: np.ndarray,
    *,
    ref_actor: GlobalPolicy | None,
    train_actor: bool,
    ppo_epochs: int,
    minibatch_size: int,
    microbatch_size: int,
    clip_eps: float,
    ent_coef: float,
    ent_coef_vote: float,
    kl_combat_beta: float,
    kl_ooc_beta: float,
    vf_coef: float,
    win_bce_coef: float,
    max_grad_norm: float,
    target_kl: float,
    rng: np.random.Generator,
    monitor_ref_kl_stride: int = 4,
    prefetch: int = 2,
) -> dict[str, float]:
    """Run `ppo_epochs` over `items` with weighted minibatch gradient accumulation.

    Uses within-minibatch length sorting, async CPU microbatch prefetching with pinned H2D,
    and minibatch-level GPU scalar reduction (zero per-microbatch GPU-CPU syncs).
    """
    n = len(items)
    if n == 0:
        return {"n_items": 0.0}

    dev = actor.device
    use_cuda = dev.type == "cuda"
    use_packed = actor.use_packed
    use_bf16 = actor.bf16

    adv_all = np.asarray([it.advantage for it in items], dtype=np.float32)
    ret_all = np.asarray([it.ret for it in items], dtype=np.float32)
    val_old_all = np.asarray([it.value_old for it in items], dtype=np.float32)
    pol_m_all = np.asarray([it.n_legal > 1 for it in items], dtype=bool)
    is_cmb_all = np.asarray([it.is_combat for it in items], dtype=bool)
    seq_lens_all = np.asarray([len(it.frame.sample.types) for it in items], dtype=np.int32)
    # Note: compute_explained_variance signature is (y_true, y_pred)
    ev_pre = float(compute_explained_variance(ret_all, val_old_all))

    # R2: Weighted advantage normalization separately for combat and OOC decisions
    adv_norm = adv_all.copy()
    for grp_mask in (pol_m_all & is_cmb_all, pol_m_all & (~is_cmb_all)):
        if grp_mask.any():
            pw = weights[grp_mask].astype(np.float64)
            pa = adv_all[grp_mask].astype(np.float64)
            wsum = float(pw.sum())
            if wsum > 1e-8:
                mean_a = float((pw * pa).sum() / wsum)
                var_a = float((pw * (pa - mean_a) ** 2).sum() / wsum)
                adv_norm[grp_mask] = ((adv_all[grp_mask] - mean_a) / max(1e-6, math.sqrt(var_a))).astype(
                    np.float32
                )

    edges = getattr(critic, "val_edges", None)
    vmin = float(getattr(critic, "value_vmin", -0.5))
    vmax = float(getattr(critic, "value_vmax", 2.5))
    vsigma = float(getattr(critic, "value_sigma", 0.05))

    if train_actor:
        actor.net.train()
    else:
        actor.net.eval()
    critic.train()

    sums = {
        "pg_loss": 0.0,
        "vf_loss": 0.0,
        "win_bce": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clipfrac": 0.0,
        "actor_gnorm": 0.0,
        "critic_gnorm": 0.0,
    }
    ref_totals = {
        "kl_cmb_sum": 0.0,
        "kl_cmb_den": 0.0,
        "kl_ooc_sum": 0.0,
        "kl_ooc_den": 0.0,
        "agree_cmb_sum": 0.0,
        "agree_ooc_sum": 0.0,
    }
    n_opt = 0
    early_stop = False
    mb_sz = max(1, int(minibatch_size))
    ub_sz = max(1, min(mb_sz, int(microbatch_size)))
    need_ref_for_loss = (ref_actor is not None) and (float(kl_combat_beta) > 0.0 or float(kl_ooc_beta) > 0.0)
    kl_stride = max(1, int(monitor_ref_kl_stride))
    c_params = [p for p in critic.parameters() if p.requires_grad]
    a_params = (
        [p for p in actor.net.parameters() if p.requires_grad]
        if (train_actor and actor_opt is not None)
        else []
    )

    scalars = _pack_rollout_scalars(
        items, adv_norm, ret_all, val_old_all, weights, is_cmb_all, pol_m_all, dev
    )

    def _prepare_ub_cpu(u_idx: np.ndarray, mb_w_tot: float) -> tuple[Any, Any, float]:
        sub_items = [items[int(i)] for i in u_idx]
        sub_w = weights[u_idx]
        scale = float(sub_w.sum()) / mb_w_tot
        b_cpu, m_cpu = collate_global_batch(
            actor.tok,
            [it.frame for it in sub_items],
            use_packed=use_packed,
            g_in_combat_slot=actor.g_in_combat_slot,
            promote_powers=actor.promote_powers,
            pin_memory=use_cuda,
        )
        return b_cpu, m_cpu, scale

    use_async = int(prefetch) > 0 and n > ub_sz
    pool_exec = ThreadPoolExecutor(max_workers=1) if use_async else None
    try:
        for _ep in range(max(1, int(ppo_epochs))):
            perm = rng.permutation(n)
            for mb_num, mb_lo in enumerate(range(0, n, mb_sz)):
                mb_idx = perm[mb_lo : mb_lo + mb_sz]
                if len(mb_idx) == 0:
                    continue
                mb_w_tot = float(weights[mb_idx].sum())
                if mb_w_tot <= 0.0:
                    continue
                # B3: Precompute exact minibatch combat/OOC policy weight totals for microbatch-invariant KL
                mb_pol_w = weights[mb_idx] * pol_m_all[mb_idx].astype(np.float32)
                mb_cmb_w_tot = float((mb_pol_w * is_cmb_all[mb_idx].astype(np.float32)).sum())
                mb_ooc_w_tot = float((mb_pol_w * (~is_cmb_all[mb_idx]).astype(np.float32)).sum())

                # Sort within minibatch by token length (identical summed gradient, tighter packed attention)
                if len(mb_idx) > ub_sz:
                    mb_idx = mb_idx[np.argsort(seq_lens_all[mb_idx], kind="mergesort")]
                ub_slices = [mb_idx[lo : lo + ub_sz] for lo in range(0, len(mb_idx), ub_sz)]
                run_ref = (ref_actor is not None) and (need_ref_for_loss or (mb_num % kl_stride == 0))

                if train_actor and actor_opt is not None:
                    actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)

                # [0..5]: pg, vf, win_bce, ent, approx_kl, clipfrac
                # [6..11]: kl_cmb_sum, kl_cmb_den, kl_ooc_sum, kl_ooc_den, agree_cmb_sum, agree_ooc_sum
                mb_acc_t = torch.zeros(12, dtype=torch.float32, device=dev)

                def _iter_prepared():
                    if pool_exec is None:
                        for u_idx in ub_slices:
                            yield _prepare_ub_cpu(u_idx, mb_w_tot)
                        return
                    q: deque[Any] = deque()
                    next_i = 0
                    while next_i < min(int(prefetch) + 1, len(ub_slices)):
                        q.append(pool_exec.submit(_prepare_ub_cpu, ub_slices[next_i], mb_w_tot))
                        next_i += 1
                    while q:
                        res = q.popleft().result()
                        if next_i < len(ub_slices):
                            q.append(pool_exec.submit(_prepare_ub_cpu, ub_slices[next_i], mb_w_tot))
                            next_i += 1
                        yield res

                mb_scalars = scalars.select(mb_idx)
                for j, (b_cpu, m_cpu, scale) in enumerate(_iter_prepared()):
                    b_dev, m_dev = move_batch_to_device(b_cpu, m_cpu, dev, non_blocking=use_cuda)
                    sc = {k: v[j * ub_sz : (j + 1) * ub_sz] for k, v in mb_scalars.items()}

                    cout = forward_global_critic(
                        critic,
                        b_dev,
                        m_dev,
                        sc["ns"],
                        sc["as"],
                        use_packed=use_packed,
                        bf16=use_bf16,
                        sync_free=True,
                    )
                    if (not train_actor) and (ref_actor is None):
                        # Fast path for Phase 0 Critic Warmup: skip unused Actor forward completely (~2x speedup)
                        c_loss, vf_loss, win_bce_loss, _n_val = compute_mp_critic_losses(
                            cout.value,
                            cout.pwin_logit,
                            returns=sc["ret"],
                            values_old=sc["vo"],
                            win_target=sc["wt"],
                            win_mask=sc["wm"],
                            val_mask=sc["vm"],
                            vf_coef=float(vf_coef),
                            win_bce_coef=float(win_bce_coef),
                            critic_value_logits=cout.value_logits,
                            hl_gauss_edges=edges,
                            hl_gauss_vmin=vmin,
                            hl_gauss_vmax=vmax,
                            hl_gauss_sigma=vsigma,
                            sample_weights=sc["sw"],
                            sync_free=True,
                        )
                        (c_loss * scale).backward()
                        mb_acc_t[1] += vf_loss.detach() * scale
                        mb_acc_t[2] += win_bce_loss.detach() * scale
                        continue

                    if train_actor:
                        a_logits = actor.logits_from_batch(b_dev, m_dev)
                    else:
                        with torch.no_grad():
                            a_logits = actor.logits_from_batch(b_dev, m_dev)

                    ref_z = None
                    if run_ref and ref_actor is not None:
                        with torch.no_grad():
                            ref_z = ref_actor.logits_from_batch(b_dev, m_dev)

                    lout = compute_global_ppo_loss(
                        a_logits,
                        cout,
                        actions=sc["act"],
                        logp_old=sc["lp_old"],
                        advantages=sc["adv"],
                        returns=sc["ret"],
                        values_old=sc["vo"],
                        win_target=sc["wt"],
                        win_mask=sc["wm"],
                        is_combat=sc["cmb"],
                        pol_mask=sc["pm"],
                        val_mask=sc["vm"],
                        behavior_temp=sc["bt"],
                        behavior_eps=sc["be"],
                        sample_weights=sc["sw"],
                        vote_mask=sc["vote"],
                        ref_logits=ref_z,
                        clip_eps=clip_eps,
                        ent_coef=ent_coef,
                        ent_coef_vote=ent_coef_vote,
                        kl_combat_beta=kl_combat_beta,
                        kl_ooc_beta=kl_ooc_beta,
                        vf_coef=vf_coef,
                        win_bce_coef=win_bce_coef,
                        hl_gauss_edges=edges,
                        hl_gauss_vmin=vmin,
                        hl_gauss_vmax=vmax,
                        hl_gauss_sigma=vsigma,
                        sync_free=True,
                        pg_scale=scale,
                        kl_combat_denom=mb_cmb_w_tot,
                        kl_ooc_denom=mb_ooc_w_tot,
                    )
                    if train_actor:
                        lout.actor_loss.backward()
                    (lout.critic_loss * scale).backward()

                    mb_acc_t[0] += lout.pg_loss.detach() * scale
                    mb_acc_t[1] += lout.vf_loss.detach() * scale
                    mb_acc_t[2] += lout.win_bce_loss.detach() * scale
                    mb_acc_t[3] += lout.entropy.detach() * scale
                    mb_acc_t[4] += lout.approx_kl.detach() * scale
                    mb_acc_t[5] += lout.clipfrac.detach() * scale
                    if run_ref:
                        mb_acc_t[6] += lout.kl_combat_sum.detach()
                        mb_acc_t[7] += lout.kl_combat_den.detach()
                        mb_acc_t[8] += lout.kl_ooc_sum.detach()
                        mb_acc_t[9] += lout.kl_ooc_den.detach()
                        mb_acc_t[10] += lout.agree_combat_sum.detach()
                        mb_acc_t[11] += lout.agree_ooc_sum.detach()

                c_gn_t = torch.nn.utils.clip_grad_norm_(c_params, float(max_grad_norm)).detach()
                critic_opt.step()

                a_gn_t = None
                if train_actor and actor_opt is not None:
                    a_gn_t = torch.nn.utils.clip_grad_norm_(a_params, float(max_grad_norm)).detach()
                    actor_opt.step()

                # Single GPU->CPU sync per minibatch!
                mb_vals = mb_acc_t.cpu().tolist()
                sums["pg_loss"] += mb_vals[0]
                sums["vf_loss"] += mb_vals[1]
                sums["win_bce"] += mb_vals[2]
                sums["entropy"] += mb_vals[3]
                sums["approx_kl"] += mb_vals[4]
                sums["clipfrac"] += mb_vals[5]
                if run_ref:
                    ref_totals["kl_cmb_sum"] += mb_vals[6]
                    ref_totals["kl_cmb_den"] += mb_vals[7]
                    ref_totals["kl_ooc_sum"] += mb_vals[8]
                    ref_totals["kl_ooc_den"] += mb_vals[9]
                    ref_totals["agree_cmb_sum"] += mb_vals[10]
                    ref_totals["agree_ooc_sum"] += mb_vals[11]
                sums["critic_gnorm"] += float(c_gn_t.cpu())
                if a_gn_t is not None:
                    sums["actor_gnorm"] += float(a_gn_t.cpu())
                n_opt += 1

                if train_actor and float(target_kl) > 0.0 and mb_vals[4] > 1.5 * float(target_kl):
                    early_stop = True
                    break
            if early_stop:
                break
    finally:
        if pool_exec is not None:
            pool_exec.shutdown(wait=True, cancel_futures=True)

    denom = max(1, n_opt)
    out: dict[str, Any] = {k: round(v / denom, 6) for k, v in sums.items()}
    out["kl_combat"] = (
        round(ref_totals["kl_cmb_sum"] / ref_totals["kl_cmb_den"], 6)
        if ref_totals["kl_cmb_den"] > 0.0
        else 0.0
    )
    out["kl_ooc"] = (
        round(ref_totals["kl_ooc_sum"] / ref_totals["kl_ooc_den"], 6)
        if ref_totals["kl_ooc_den"] > 0.0
        else 0.0
    )
    out["greedy_agree_combat"] = (
        round(ref_totals["agree_cmb_sum"] / ref_totals["kl_cmb_den"], 5)
        if ref_totals["kl_cmb_den"] > 0.0
        else None
    )
    out["greedy_agree_ooc"] = (
        round(ref_totals["agree_ooc_sum"] / ref_totals["kl_ooc_den"], 5)
        if ref_totals["kl_ooc_den"] > 0.0
        else None
    )
    out["ev_pre"] = round(ev_pre, 5) if math.isfinite(ev_pre) else None
    out["n_opt_steps"] = float(n_opt)
    out["early_stopped"] = 1.0 if early_stop else 0.0
    return out


def _summarize_pool_telemetry(stats: Mapping[str, Any]) -> dict[str, Any]:
    def _rate(num: float, den: float) -> float | None:
        return round(float(num) / float(den), 4) if den > 0 else None

    out: dict[str, Any] = {
        "episodes_completed": int(stats["episodes_completed"]),
        "episodes_dropped": int(stats["episodes_dropped"]),
        "fresh_wr": _rate(stats["fresh_wins"], stats["fresh_episodes"]),
        "replay_wr": _rate(stats["replay_wins"], stats["replay_episodes"]),
        "treasure_avoidable_rounds": int(stats["treasure_avoidable_rounds"]),
        "treasure_collision_rate": _rate(
            stats["treasure_avoidable_collisions"], stats["treasure_avoidable_rounds"]
        ),
        "mend_actions": int(stats["mend_actions"]),
        "mend_rate": _rate(stats["mend_actions"], stats["rest_decisions"]),
        "mend_full_hp_rate": _rate(stats["mend_full_hp_actions"], stats["mend_actions"]),
    }
    for s in (1, 2, 3, 4):
        if stats["fresh_ep_by_seats"][s] > 0:
            out[f"fresh_wr_s{s}"] = _rate(stats["fresh_win_by_seats"][s], stats["fresh_ep_by_seats"][s])
        if stats["ep_count_by_seats"][s] > 0:
            out[f"mean_floor_s{s}"] = round(
                float(stats["floor_sum_by_seats"][s]) / float(stats["ep_count_by_seats"][s]), 2
            )
            out[f"act3_boss_deaths_s{s}"] = int(stats["act3_boss_deaths_by_seats"][s])
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Global B2 (+team_features) PPO Trainer (SpireNet v2.0 Recipe)")
    ap.add_argument(
        "--init-ckpt",
        type=Path,
        required=True,
        help="Starting team_global_b2/1 checkpoint (e.g. V3a best.pt or V2 B/step1000.pt)",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--host-cmd", type=str, default=str(default_host_cmd()))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--packed", dest="packed", action="store_true", default=True)
    ap.add_argument("--no-packed", dest="packed", action="store_false")
    ap.add_argument("--fused-adamw", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--save-bf16", dest="save_bf16", action="store_true", default=True)
    ap.add_argument("--no-save-bf16", dest="save_bf16", action="store_false")
    # Rollout & env pool
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--envs-per-worker", type=int, default=4)
    ap.add_argument("--pair-host-starts", action="store_true", help="Start two hosts per worker before reset")
    ap.add_argument(
        "--rollout-groups", type=int, default=2, help="1=lockstep, 2=double-buffered CPU/GPU rollout pipeline"
    )
    ap.add_argument(
        "--in-process", action="store_true", help="Single-process pool (for local CPU smoke/tests)"
    )
    ap.add_argument("--seat-choices", type=str, default="2,3,4")
    ap.add_argument("--seat-probs", type=str, default="0.35,0.25,0.40")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--max-host-steps", type=int, default=8000)
    ap.add_argument("--ask-every-seat", action="store_true", default=False)
    ap.add_argument("--segment-len", type=int, default=128)
    # Schedule & PPO hyperparams
    ap.add_argument("--updates", type=int, default=250)
    ap.add_argument(
        "--stop-at-update",
        type=int,
        default=0,
        help="If >0, cleanly stop after this update saving step<k>.pt + resume.pt (without final.pt unless k==updates)",
    )
    ap.add_argument("--rollout-steps", type=int, default=32768)
    # Phase 0: Episode-mode MC Critic Warmup (Opus-audited B2)
    ap.add_argument(
        "--warmup-updates",
        type=int,
        default=15,
        help="Max Phase 0 Critic warmup updates before gating Actor unlock",
    )
    ap.add_argument(
        "--warmup-episode-mode",
        dest="warmup_episode_mode",
        action="store_true",
        default=True,
        help="Collect complete episodes with zero-bootstrap MC returns during warmup",
    )
    ap.add_argument("--no-warmup-episode-mode", dest="warmup_episode_mode", action="store_false")
    ap.add_argument("--warmup-rollout-steps", type=int, default=16384)
    ap.add_argument(
        "--warmup-min-episodes",
        type=int,
        default=16,
        help="Min complete episodes per warmup round when --warmup-episode-mode is enabled",
    )
    ap.add_argument(
        "--warmup-buffer-steps",
        type=int,
        default=400_000,
        help="Max transitions in episode-level warmup train replay buffer",
    )
    ap.add_argument(
        "--warmup-train-steps-per-update",
        type=int,
        default=65536,
        help="Max sampled replay steps per warmup update (0=all)",
    )
    ap.add_argument(
        "--warmup-val-frac",
        type=float,
        default=0.20,
        help="Fraction of warmup episodes held out strictly for EV gating",
    )
    ap.add_argument(
        "--warmup-lr",
        type=float,
        default=3e-4,
        help="Critic head LR during Phase 0 warmup (restored to --critic-lr afterwards)",
    )
    ap.add_argument(
        "--warmup-grad-clip", type=float, default=1.5, help="Critic grad clip norm during Phase 0 warmup"
    )
    ap.add_argument(
        "--warmup-ev-threshold",
        type=float,
        default=0.35,
        help="Held-out MC EV threshold (rolling mean) to unlock Actor",
    )
    ap.add_argument(
        "--warmup-ev-window", type=int, default=3, help="Rolling window length for held-out warmup EV gate"
    )
    ap.add_argument(
        "--warmup-min-updates", type=int, default=3, help="Minimum warmup updates before Actor unlock"
    )
    ap.add_argument(
        "--warmup-require-ev",
        action="store_true",
        default=False,
        help="Abort instead of unlocking Actor if warmup fails to reach threshold",
    )
    ap.add_argument("--warmup-epochs", type=int, default=2, help="Critic epochs per Phase 0 warmup update")
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--microbatch-size", type=int, default=384)
    ap.add_argument("--critic-eval-batch", type=int, default=512)
    ap.add_argument("--gpu-monitor-interval-s", type=float, default=0, help="NVIDIA polling interval, 0 disables")
    ap.add_argument("--actor-lr", type=float, default=3e-6)
    ap.add_argument("--feature-lr", type=float, default=9e-6)
    ap.add_argument("--critic-lr", type=float, default=1.5e-4)
    ap.add_argument("--critic-backbone-lr-scale", type=float, default=0.3)
    ap.add_argument("--critic-unfreeze-top-k", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip-eps", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    # Rewards, GAE, Exploration, Confident subsampling
    ap.add_argument(
        "--hp-coef",
        type=float,
        default=0.02,
        help="PBRS HP shaping coef (low default prevents MEND-spam reward hacking)",
    )
    ap.add_argument("--shaping-fade-updates", type=int, default=1500)
    ap.add_argument("--shaping-end-scale", type=float, default=0.25)
    ap.add_argument("--treasure-collision-penalty", type=float, default=0.02)
    ap.add_argument("--full-hp-mend-penalty", type=float, default=0.03)
    ap.add_argument("--gae-gamma", type=float, default=1.0)
    ap.add_argument("--gae-lam", type=float, default=0.99)
    ap.add_argument("--combat-temperature", type=float, default=0.15)
    ap.add_argument("--ooc-temperature", type=float, default=0.40)
    ap.add_argument("--exploration-by-kind", type=str, default=DEFAULT_EXPLORATION_BY_KIND)
    ap.add_argument("--mp-vote-explore-eps", type=float, default=0.025)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--ent-coef-vote", type=float, default=0.0)
    ap.add_argument("--kl-combat-beta", type=float, default=0.0)
    ap.add_argument("--kl-ooc-beta", type=float, default=0.0)
    ap.add_argument("--monitor-ref-kl", action="store_true", default=False)
    ap.add_argument(
        "--monitor-ref-kl-stride",
        type=int,
        default=4,
        help="Evaluate ref_actor every K minibatches when monitoring-only (beta=0)",
    )
    ap.add_argument(
        "--drift-agree-threshold",
        type=float,
        default=0.95,
        help="Greedy agreement alert floor vs ref_actor (combat & OOC)",
    )
    ap.add_argument(
        "--drift-kl-ooc-threshold", type=float, default=0.03, help="OOC KL(T=1) alert ceiling vs ref_actor"
    )
    ap.add_argument(
        "--drift-eval-cooldown",
        type=int,
        default=10,
        help="Min updates after resume before another drift-triggered early eval",
    )
    ap.add_argument(
        "--drift-stop-for-eval",
        action="store_true",
        default=False,
        help="On drift alert (upd>=5), save step<k>.pt + resume.pt + drift_eval_needed.json and exit 0 for immediate milestone eval",
    )
    ap.add_argument(
        "--prefetch", type=int, default=2, help="Async CPU microbatch prefetch depth during PPO update"
    )
    ap.add_argument("--confident-tau", type=float, default=0.98)
    ap.add_argument("--confident-keep", type=float, default=0.50)
    ap.add_argument("--hard-case-p", type=float, default=0.25)
    # Checkpointing & control
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def run_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    seat_choices = tuple(int(x) for x in a.seat_choices.split(",") if x.strip())
    seat_probs = tuple(float(x) for x in a.seat_probs.split(",") if x.strip())
    if len(seat_choices) != len(seat_probs) or not seat_choices:
        ap.error("--seat-choices and --seat-probs must have matching non-empty lengths")
    if a.critic_eval_batch <= 0:
        ap.error("--critic-eval-batch must be positive")
    if a.pair_host_starts and (a.in_process or a.workers <= 0):
        ap.error("--pair-host-starts requires subprocess workers")
    if not a.init_ckpt.is_file():
        raise FileNotFoundError(f"init checkpoint not found: {a.init_ckpt}")

    if a.dry_run:
        plan = {
            "dry_run": True,
            "pair_host_starts": a.pair_host_starts,
            "init_ckpt": str(a.init_ckpt),
            "out_dir": str(a.out_dir),
            "device": a.device,
            "packed": a.packed,
            "bf16": a.bf16,
            "seat_choices": list(seat_choices),
            "seat_probs": list(seat_probs),
            "updates": a.updates,
            "warmup_updates": a.warmup_updates,
            "rollout_steps": a.rollout_steps,
            "actor_lr": a.actor_lr,
            "feature_lr": a.feature_lr,
            "critic_lr": a.critic_lr,
            "treasure_collision_penalty": a.treasure_collision_penalty,
            "exploration_by_kind": a.exploration_by_kind,
        }
        print(json.dumps(plan, indent=2), flush=True)
        return plan

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    actor = GlobalPolicy(a.device, ckpt=a.init_ckpt, bf16=a.bf16, use_packed=a.packed)
    critic = build_global_critic(
        actor,
        init_ckpt=a.init_ckpt,
        freeze_backbone=True,
        unfreeze_top_k=a.critic_unfreeze_top_k,
    )
    ref_actor: GlobalPolicy | None = None
    if a.monitor_ref_kl or a.kl_combat_beta > 0.0 or a.kl_ooc_beta > 0.0:
        ref_actor = GlobalPolicy(a.device, ckpt=a.init_ckpt, bf16=a.bf16, use_packed=a.packed)
        ref_actor.net.requires_grad_(False)
        ref_actor.net.eval()

    actor.net.requires_grad_(True)
    if hasattr(actor.net, "value") and actor.net.value is not None:
        actor.net.value.requires_grad_(False)
    actor_opt, a_fused = build_global_actor_optimizer(
        actor.net,
        lr=a.actor_lr,
        feature_lr=a.feature_lr,
        weight_decay=a.weight_decay,
        device=actor.device,
        fused_mode=a.fused_adamw,
    )
    critic_opt, c_fused = build_global_critic_optimizer(
        critic,
        lr=a.critic_lr,
        backbone_lr_scale=a.critic_backbone_lr_scale,
        weight_decay=a.weight_decay,
        device=actor.device,
        fused_mode=a.fused_adamw,
    )
    ema_shadow = init_ema_shadow(actor.net)

    config_check = {
        "vocab_hash": int(actor.vocab.hash),
        "team_features": bool(actor.team_features),
        "actor_lr": float(a.actor_lr),
        "feature_lr": float(a.feature_lr),
        "critic_lr": float(a.critic_lr),
        "critic_unfreeze_top_k": int(a.critic_unfreeze_top_k),
        "seat_choices": list(seat_choices),
        "seed": int(a.seed),
    }

    a.out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = a.out_dir / "resume.pt"
    start_update = 0
    warmup_done = a.warmup_updates <= 0
    warmup_u = 0
    urows = 0

    if a.resume and resume_path.is_file():
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        if ck.get("format") != PPO_RESUME_FORMAT:
            raise ValueError(f"unsupported PPO resume format: {ck.get('format')!r}")
        for k, exp in config_check.items():
            if (ck.get("config_check") or {}).get(k) != exp:
                raise ValueError(
                    f"PPO resume config mismatch on {k}: ckpt={ck['config_check'].get(k)!r} vs {exp!r}"
                )
        actor.net.load_state_dict(ck["actor_state_dict"], strict=True)
        ema_shadow = {k: v.clone() for k, v in ck["ema_shadow"].items()}
        critic.load_state_dict(ck["critic_state_dict"], strict=True)
        a_rt_fused = [g.get("fused") for g in actor_opt.param_groups]
        c_rt_fused = [g.get("fused") for g in critic_opt.param_groups]
        actor_opt.load_state_dict(ck["actor_opt_state_dict"])
        critic_opt.load_state_dict(ck["critic_opt_state_dict"])
        for i, g in enumerate(actor_opt.param_groups):
            if "fused" in g and i < len(a_rt_fused):
                g["fused"] = a_rt_fused[i]
        for i, g in enumerate(critic_opt.param_groups):
            if "fused" in g and i < len(c_rt_fused):
                g["fused"] = c_rt_fused[i]
        _optimizer_state_to_device(actor_opt, actor.device)
        _optimizer_state_to_device(critic_opt, actor.device)
        restore_rng_state(ck["rng_state"])
        start_update = int(ck["update"])
        warmup_done = bool(ck["warmup_done"])
        warmup_u = int(ck["warmup_updates"])
        urows = int(ck["urows"])

    target_end = min(int(a.updates), int(a.stop_at_update)) if int(a.stop_at_update) > 0 else int(a.updates)
    if start_update >= target_end and warmup_done:
        return {
            "init_ckpt": str(a.init_ckpt),
            "updates": start_update,
            "target_end": target_end,
            "warmup_updates": warmup_u,
            "urows": urows,
            "actor_fused": a_fused,
            "critic_fused": c_fused,
            "already_at_target": True,
            "last_row": {},
        }

    # Opus Catch #2: mix start_update into pool seed_offset so resumed segments sample fresh episodes/lineups
    pool_cfg = GlobalPPOPoolConfig(
        host_cmd=a.host_cmd,
        n_workers=0 if a.in_process else a.workers,
        envs_per_worker=a.envs_per_worker,
        pair_host_starts=a.pair_host_starts,
        seat_choices=seat_choices,
        seat_probs=seat_probs,
        ascension=a.ascension,
        max_host_steps=a.max_host_steps,
        ask_every_seat=a.ask_every_seat,
        segment_len=a.segment_len,
        seed=a.seed,
        seed_offset=int(start_update) * 100_003,
        hp_coef=a.hp_coef,
        treasure_collision_penalty=a.treasure_collision_penalty,
        full_hp_mend_penalty=a.full_hp_mend_penalty,
        combat_temperature=a.combat_temperature,
        ooc_temperature=a.ooc_temperature,
        exploration_by_kind=a.exploration_by_kind,
        mp_vote_explore_eps=a.mp_vote_explore_eps,
        hard_case_p=a.hard_case_p,
    )
    critic_eval = make_critic_eval_fn(
        critic,
        actor.tok,
        device=actor.device,
        use_packed=actor.use_packed,
        bf16=actor.bf16,
        g_in_combat_slot=actor.g_in_combat_slot,
        promote_powers=actor.promote_powers,
        eval_batch_size=a.critic_eval_batch,
    )
    rng = np.random.default_rng(a.seed + 777 + start_update)
    log_path = a.out_dir / "train_global_ppo.jsonl"
    last_row: dict[str, Any] = {}
    last_completed_upd = start_update
    stopped_for_drift = False
    drift_info: dict[str, Any] | None = None

    interval = a.gpu_monitor_interval_s if actor.device.type == "cuda" else 0
    device_id = getattr(torch.cuda.get_device_properties(actor.device), "uuid", None) if interval > 0 else None
    with (
        GpuTelemetry(interval, str(device_id) if device_id else None) as gpu,
        GlobalPPOEnvPool(pool_cfg, actor.tok, in_process=a.in_process) as pool,
        log_path.open("a", encoding="utf-8") as log_f,
    ):
        # Phase 0: Value Warmup (Opus-audited B2: complete-episode MC returns + held-out val EV rolling gate)
        did_warmup = False
        ev_val_hist: list[float] = []
        ep_buf = WarmupEpisodeBuffer(
            max_train_steps=int(a.warmup_buffer_steps),
            val_frac=float(a.warmup_val_frac),
        )
        if not warmup_done and warmup_u < a.warmup_updates:
            set_critic_optimizer_lr(critic_opt, float(a.warmup_lr), float(a.critic_backbone_lr_scale))
        try:
            while not warmup_done and warmup_u < a.warmup_updates:
                did_warmup = True
                warmup_u += 1
                use_ep_mc = bool(a.warmup_episode_mode)
                items, rinfo = pool.collect_rollout(
                    actor,
                    critic_eval,
                    target_steps=a.warmup_rollout_steps,
                    gen_update=0,
                    shaping_scale=1.0,
                    gae_gamma=a.gae_gamma,
                    gae_lam_micro=a.gae_lam,
                    gae_lam_macro=a.gae_lam,
                    use_mc_returns=use_ep_mc,
                    require_complete_episodes=use_ep_mc,
                    episode_mode=use_ep_mc,
                    min_episodes=(int(a.warmup_min_episodes) if use_ep_mc else 0),
                    rollout_groups=a.rollout_groups,
                )
                if use_ep_mc and int(a.warmup_buffer_steps) > 0:
                    n_tr_ep, n_va_ep = ep_buf.add_items(items)
                    train_items = ep_buf.sample_train_items(int(a.warmup_train_steps_per_update), rng)
                    val_items = ep_buf.get_val_items()
                elif use_ep_mc:
                    # Fresh-only episode MC warmup (exact M2 recipe: zero replay-buffer memorization;
                    # every round's `ev_pre` is strictly out-of-sample on unseen complete episodes).
                    n_tr_ep, n_va_ep = len({it.ep_key for it in items}), 0
                    train_items = items
                    val_items = []
                else:
                    n_tr_ep, n_va_ep = 0, 0
                    train_items = items
                    val_items = []

                w_ones = np.ones(len(train_items), dtype=np.float32)
                t_wl0 = time.perf_counter()
                linfo = _ppo_update_pass(
                    actor,
                    critic,
                    None,
                    critic_opt,
                    train_items,
                    w_ones,
                    ref_actor=None,
                    train_actor=False,
                    ppo_epochs=max(1, int(a.warmup_epochs)),
                    minibatch_size=a.minibatch_size,
                    microbatch_size=a.microbatch_size,
                    clip_eps=a.clip_eps,
                    ent_coef=0.0,
                    ent_coef_vote=0.0,
                    kl_combat_beta=0.0,
                    kl_ooc_beta=0.0,
                    vf_coef=0.5,
                    win_bce_coef=0.25,
                    max_grad_norm=float(a.warmup_grad_clip),
                    target_kl=0.0,
                    rng=rng,
                    monitor_ref_kl_stride=a.monitor_ref_kl_stride,
                    prefetch=a.prefetch,
                )
                learn_s = round(time.perf_counter() - t_wl0, 3)

                # Held-out complete-episode MC EV (never trained on!)
                ev_val_mc: float | None = None
                if val_items:
                    v_pred = critic_eval(
                        [it.frame for it in val_items],
                        [int(it.n_seats) for it in val_items],
                        [int(it.acting_seat) for it in val_items],
                    )
                    v_ret = np.asarray([it.ret for it in val_items], dtype=np.float32)
                    ev_raw = float(compute_explained_variance(v_ret, v_pred))
                    if math.isfinite(ev_raw):
                        ev_val_mc = round(ev_raw, 5)
                        ev_val_hist.append(ev_raw)
                elif linfo.get("ev_pre") is not None:
                    ev_val_mc = float(linfo["ev_pre"])
                    ev_val_hist.append(ev_val_mc)

                win_k = max(1, int(a.warmup_ev_window))
                ev_val_roll: float | None = (
                    round(float(np.mean(ev_val_hist[-win_k:])), 5) if len(ev_val_hist) >= win_k else None
                )

                r_tel = _summarize_pool_telemetry(rinfo["round_stats"])
                row = {
                    "phase": "warmup",
                    "warmup_update": warmup_u,
                    "warmup_episode_mode": use_ep_mc,
                    "n_items": len(items),
                    "n_train_items": len(train_items),
                    "buf_train_steps": ep_buf.train_steps,
                    "buf_val_steps": ep_buf.val_steps,
                    "new_train_eps": n_tr_ep,
                    "new_val_eps": n_va_ep,
                    **linfo,
                    "ev_val_mc": ev_val_mc,
                    "ev_val_roll": ev_val_roll,
                    "learn_s": learn_s,
                    "roll_s": rinfo["roll_s"],
                    "actor_infer_s": rinfo["actor_infer_s"],
                    "critic_infer_s": rinfo["critic_infer_s"],
                    **_summarize_pool_telemetry(pool.stats),
                    "round_eps": r_tel.get("episodes_completed"),
                    "round_fresh_wr": r_tel.get("fresh_wr"),
                    "round_tcoll": r_tel.get("treasure_collision_rate"),
                    "round_mend_full_hp": r_tel.get("mend_full_hp_rate"),
                }
                print(json.dumps(row, allow_nan=False), file=log_f, flush=True)
                print(json.dumps(row, allow_nan=False), flush=True)
                last_row = row
                if (
                    warmup_u >= max(1, int(a.warmup_min_updates))
                    and ev_val_roll is not None
                    and ev_val_roll >= float(a.warmup_ev_threshold)
                ):
                    warmup_done = True
        finally:
            if did_warmup:
                set_critic_optimizer_lr(critic_opt, float(a.critic_lr), float(a.critic_backbone_lr_scale))

        if did_warmup and a.warmup_require_ev and (not warmup_done):
            last_roll = ev_val_hist[-max(1, int(a.warmup_ev_window)) :]
            roll_str = f"{float(np.mean(last_roll)):.4f}" if last_roll else "None"
            raise RuntimeError(
                f"Phase 0 Critic warmup failed to reach held-out MC EV threshold {a.warmup_ev_threshold} "
                f"after {warmup_u} updates (rolling_mean={roll_str}, hist={ev_val_hist[-5:]}); "
                f"aborting without unlocking Actor!"
            )
        warmup_done = True
        if did_warmup:
            save_ppo_resume_ckpt(
                resume_path,
                actor=actor,
                ema_shadow=ema_shadow,
                critic=critic,
                actor_opt=actor_opt,
                critic_opt=critic_opt,
                update=start_update,
                warmup_done=warmup_done,
                warmup_updates=warmup_u,
                urows=urows,
                config_check=config_check,
            )

        # Phase 1: Global PPO Updates (up to target_end)
        for upd in range(start_update + 1, target_end + 1):
            gpu.drain()  # Exclude warmup and checkpoint writes.
            update_start = time.perf_counter()
            shaping_scale = compute_shaping_scale(
                upd - 1, fade_updates=a.shaping_fade_updates, end_scale=a.shaping_end_scale
            )
            items, rinfo = pool.collect_rollout(
                actor,
                critic_eval,
                target_steps=a.rollout_steps,
                gen_update=upd,
                shaping_scale=shaping_scale,
                gae_gamma=a.gae_gamma,
                gae_lam_micro=a.gae_lam,
                gae_lam_macro=a.gae_lam,
                rollout_groups=a.rollout_groups,
            )
            rollout_gpu = gpu.drain()
            urows += len(items)
            sub_items, sub_w, conf_stats = subsample_global_confident_items(
                items, tau=a.confident_tau, keep=a.confident_keep, rng=rng
            )
            t_l0 = time.perf_counter()
            linfo = _ppo_update_pass(
                actor,
                critic,
                actor_opt,
                critic_opt,
                sub_items,
                sub_w,
                ref_actor=ref_actor,
                train_actor=True,
                ppo_epochs=a.ppo_epochs,
                minibatch_size=a.minibatch_size,
                microbatch_size=a.microbatch_size,
                clip_eps=a.clip_eps,
                ent_coef=a.ent_coef,
                ent_coef_vote=a.ent_coef_vote,
                kl_combat_beta=a.kl_combat_beta,
                kl_ooc_beta=a.kl_ooc_beta,
                vf_coef=0.5,
                win_bce_coef=0.25,
                max_grad_norm=a.max_grad_norm,
                target_kl=a.target_kl,
                rng=rng,
                monitor_ref_kl_stride=a.monitor_ref_kl_stride,
                prefetch=a.prefetch,
            )
            learn_s = round(time.perf_counter() - t_l0, 3)
            update_ema_shadow(actor.net, ema_shadow, a.ema_decay)
            last_completed_upd = upd

            # Check Opus-agreed active drift guard (when KL=0 monitoring-only).
            # Combat SFT logits have many near-ties so healthy RL naturally moves greedy_agree_combat
            # to ~0.80-0.90; only trigger early stop on OOC drift (<0.95 / kl_ooc>0.03) or extreme combat shift (<0.70).
            drift_reasons: list[str] = []
            ag_c = linfo.get("greedy_agree_combat")
            ag_o = linfo.get("greedy_agree_ooc")
            kl_o = float(linfo.get("kl_ooc") or 0.0)
            combat_floor = min(0.70, float(a.drift_agree_threshold))
            if ag_c is not None and float(ag_c) < combat_floor:
                drift_reasons.append(f"greedy_agree_combat={ag_c}<{combat_floor}")
            if ag_o is not None and float(ag_o) < float(a.drift_agree_threshold):
                drift_reasons.append(f"greedy_agree_ooc={ag_o}<{a.drift_agree_threshold}")
            if float(a.drift_kl_ooc_threshold) > 0.0 and kl_o > float(a.drift_kl_ooc_threshold):
                drift_reasons.append(f"kl_ooc={kl_o}>{a.drift_kl_ooc_threshold}")

            r_tel = _summarize_pool_telemetry(rinfo["round_stats"])
            row = {
                "phase": "ppo",
                **({"phase_gpu": {"rollout": rollout_gpu, "learner": gpu.drain()}} if interval > 0 else {}),
                "kept_rows_per_s": round(len(sub_items) / max(time.perf_counter() - update_start, 1e-6), 2),
                "actor_collate_s": rinfo["actor_collate_s"],
                "group_wait_s": rinfo["group_wait_s"],
                "update": upd,
                "urows": urows,
                "shaping_scale": round(shaping_scale, 4),
                "roll_s": rinfo["roll_s"],
                "actor_infer_s": rinfo["actor_infer_s"],
                "critic_infer_s": rinfo["critic_infer_s"],
                "learn_s": learn_s,
                "loss_pool_size": rinfo["loss_pool_size"],
                "drift_alert": bool(drift_reasons),
                **conf_stats,
                **linfo,
                **_summarize_pool_telemetry(pool.stats),
                "round_eps": r_tel.get("episodes_completed"),
                "round_fresh_wr": r_tel.get("fresh_wr"),
                "round_tcoll": r_tel.get("treasure_collision_rate"),
                "round_mend_full_hp": r_tel.get("mend_full_hp_rate"),
                "round_floor_s2": r_tel.get("mean_floor_s2"),
                "round_floor_s3": r_tel.get("mean_floor_s3"),
                "round_floor_s4": r_tel.get("mean_floor_s4"),
            }
            print(json.dumps(row, allow_nan=False), file=log_f, flush=True)
            print(json.dumps(row, allow_nan=False), flush=True)
            last_row = row

            min_drift_upd = 5 if start_update == 0 else (start_update + max(1, int(a.drift_eval_cooldown)))
            trigger_drift_stop = bool(a.drift_stop_for_eval) and upd >= min_drift_upd and bool(drift_reasons)
            is_boundary = (upd == target_end) or trigger_drift_stop
            if (a.save_every > 0 and upd % a.save_every == 0) or is_boundary:
                save_global_infer_ckpt(
                    a.out_dir / f"step{upd}.pt",
                    actor.net.state_dict(),
                    actor=actor,
                    step=upd,
                    bf16=a.save_bf16,
                    extra=row,
                )
                save_global_infer_ckpt(
                    a.out_dir / f"ema_step{upd}.pt",
                    ema_shadow,
                    actor=actor,
                    step=upd,
                    bf16=a.save_bf16,
                    extra=row,
                )
                save_ppo_resume_ckpt(
                    resume_path,
                    actor=actor,
                    ema_shadow=ema_shadow,
                    critic=critic,
                    actor_opt=actor_opt,
                    critic_opt=critic_opt,
                    update=upd,
                    warmup_done=warmup_done,
                    warmup_updates=warmup_u,
                    urows=urows,
                    config_check=config_check,
                )
            if trigger_drift_stop:
                stopped_for_drift = True
                drift_info = {
                    "update": upd,
                    "reasons": drift_reasons,
                    "greedy_agree_combat": ag_c,
                    "greedy_agree_ooc": ag_o,
                    "kl_ooc": kl_o,
                }
                atomic_write_json(a.out_dir / "drift_eval_needed.json", drift_info)
                break

    if last_completed_upd >= int(a.updates) and not stopped_for_drift:
        save_global_infer_ckpt(
            a.out_dir / "final.pt",
            actor.net.state_dict(),
            actor=actor,
            step=last_completed_upd,
            bf16=a.save_bf16,
            extra=last_row,
        )
        save_global_infer_ckpt(
            a.out_dir / "ema_final.pt",
            ema_shadow,
            actor=actor,
            step=last_completed_upd,
            bf16=a.save_bf16,
            extra=last_row,
        )
    summary = {
        "init_ckpt": str(a.init_ckpt),
        "updates": last_completed_upd,
        "target_updates": int(a.updates),
        "target_end": target_end,
        "stopped_for_drift": stopped_for_drift,
        "drift_info": drift_info,
        "warmup_updates": warmup_u,
        "urows": urows,
        "actor_fused": a_fused,
        "critic_fused": c_fused,
        "last_row": last_row,
    }
    atomic_write_json(a.out_dir / "summary.json", summary)
    return summary


def main() -> None:
    run_cli()


if __name__ == "__main__":
    run_cli()
