from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch


@dataclass
class SftConfig:
    policy: str = "legacy"  # legacy | joint | attention
    stage: int = 1  # 1, 2, or 12 (= stage 1 for stage1_steps, then stage 2 for steps, one process)
    beta: float = (
        0.005  # A2_REPORT §6: 0.05 keeps ~1/5 of the extractable gain (Monster even < 0); 0.005 ~ argmax
    )
    ce_mode: str = "full"  # "full" | "cand"; see module docstring for why "full" is the default
    seat_target: str = "max"  # "max" | "maxprior" | "joint"; see seat_level_targets
    action_target: str = "m1prior"  # "m1prior" | "boltz" | "full"; see _group_ce_parts
    detach_seat_features: int = (
        1  # 1: stop pi(s) grads at h_s/max_logit; 0: let seat loss train M1 trunk in stage 2
    )
    lam_kl: float = 1.0  # global scale of both KL terms below (stub runs: λ=0/1/10 -> KL 1.98/0.33/0.037)
    lam_kl_labelled: float = (
        0.3  # KL(pi(a|s) || M1) on rows of CE (labelled) groups; m1prior already anchors them
    )
    lam_kl_anchor: float = 1.0  # KL on anchor rows (OOC + combat anchors, incl. demoted labels)
    anchor_ooc_frac: float = 0.5  # share of anchor_groups drawn from out-of-combat anchors
    anchors_in_batch: str = "auto"  # "auto" (= on iff lam_kl * lam_kl_anchor > 0) | "on" | "off"
    potion_cand_penalty: float = 0.02  # subtracted from a USE_POTION candidate's score_mean before targets
    v2_score_map: str = (
        "native"  # "native" | "clip0": team_fight_v2 scores as is, or max(0, s) (= v1 death rule)
    )
    ent_coef: float = 0.0
    lr_head: float = 1e-3
    lr_m1: float = 1e-5
    lr_schedule: str = "constant"  # "constant" | "cosine" (linear warmup + cosine decay to min_lr_ratio)
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.0
    batch_groups: int = 8
    anchor_groups: int = 8
    steps: int = 300
    stage1_steps: int = 0
    lr_head_stage2: float = 1e-4
    device: str = "cpu"
    bf16: int = 0
    val_frac: float = 0.05
    eval_every: int = 0  # 0 = every 0.5 effective epoch of the labelled training groups
    save_every: int = 1000
    max_anchors: int = 40000
    min_score_spread: float = 1e-6
    keep_unlinked_labels: int = 0
    max_val_anchors: int = 2000
    grad_clip: float = 1.0
    seed: int = 0
    log_every: int = 10
    eps: float = 0.03
    hidden: int = 128


def _lr_mult(step: int, total_steps: int, cfg: SftConfig) -> float:
    if cfg.lr_schedule == "constant":
        return 1.0
    if cfg.lr_schedule != "cosine":
        raise ValueError(f"lr_schedule must be constant or cosine, got {cfg.lr_schedule}")
    warm = max(0, int(round(total_steps * cfg.warmup_frac)))
    if warm > 0 and step <= warm:
        return max(1e-3, step / float(warm))
    prog = (step - warm) / float(max(1, total_steps - warm))
    prog = min(1.0, max(0.0, prog))
    return float(cfg.min_lr_ratio) + (1.0 - float(cfg.min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _param_groups_with_wd(params: Sequence[torch.nn.Parameter], lr: float, wd: float) -> list[dict[str, Any]]:
    decay = [p for p in params if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in params if p.requires_grad and p.ndim < 2]
    groups = []
    if decay:
        groups.append({"params": decay, "lr": lr, "base_lr": lr, "weight_decay": wd})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "base_lr": lr, "weight_decay": 0.0})
    return groups


def split_by_episode(examples: Sequence[Any], val_frac: float, seed: int) -> tuple[list, list, list[str]]:
    """Hold out whole episodes (by meta seed) -- labelled groups AND anchors of a validation episode all go to
    validation, so no validation state has a near-duplicate in training. Returns (train, val, val seeds)."""
    seeds = sorted({str(ex.meta.get("seed")) for ex in examples})
    rng = np.random.default_rng(seed)
    n_val = int(round(len(seeds) * val_frac)) if val_frac > 0 else 0
    val_seeds = set(rng.choice(seeds, size=n_val, replace=False).tolist()) if n_val else set()
    train_ex = [ex for ex in examples if str(ex.meta.get("seed")) not in val_seeds]
    val_ex = [ex for ex in examples if str(ex.meta.get("seed")) in val_seeds]
    assert not ({str(e.meta.get("seed")) for e in train_ex} & {str(e.meta.get("seed")) for e in val_ex})
    return train_ex, val_ex, sorted(val_seeds)
