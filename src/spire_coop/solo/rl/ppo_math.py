"""Pure RL math primitives for Stage C online PPO (including SpireNet PPO recipe):
  - GAE & Monte-Carlo returns (handling terminal, truncated, and ongoing rollout boundaries)
  - Numerically-safe per-sample Reverse-KL KL(pi_student || pi_teacher) and KL-subspace-safe entropy
  - PPO-Clip objective (with optional IPW sample weights), Schulman k3 approx-KL, and clip fraction
  - Per-character Reverse-KL beta schedule with rollback multiplier support
  - SpireNet shaping fade schedule (`shaping_scale_at`: linear 1.0 -> end_scale over fade_updates)
  - Decision-kind exploration + per-step combat temperature sampling & exact learner logp correction
  - High-confidence decision subsampling (`confident_tau` / `confident_keep`) with unbiased IPW weights
  - HL-Gauss 51-bin distributional value loss (reusing `spire.model.hl_gauss_probs`) & optional ValueNorm
  - Pure-NumPy Explained Variance (EV) & AUROC for Phase C0 gates
  - Custom autograd gradient scaler (`scale_grad`) for value-to-trunk gradient protection
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, NamedTuple, Sequence


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from spire.distributions import (
    choice_uniform_probs,
    exploration_table,
    kind_coefficients,
    legal_uniform_log_probs,
)
from spire.model import hl_gauss_probs
from spire.schema import Kind
from spire.temperature import COMBAT_KINDS, combat_steps, step_temperatures, tempered_log_probs

CHARS: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

# SpireNet strategic decision kinds: MAP(1), CARD_REWARD(5), EVENT(6), SHOP(7), REST(8)
STRATEGIC_KINDS: tuple[int, ...] = (
    int(Kind.MAP),
    int(Kind.CARD_REWARD),
    int(Kind.EVENT),
    int(Kind.SHOP),
    int(Kind.REST),
)

# SpireNet production exploration mixture weights (only on strategic decisions, 0 in combat)
DEFAULT_EXPLORATION_BY_KIND: tuple[tuple[int, float], ...] = (
    (int(Kind.MAP), 0.01),
    (int(Kind.CARD_REWARD), 0.025),
    (int(Kind.EVENT), 0.025),
    (int(Kind.SHOP), 0.025),
    (int(Kind.REST), 0.025),
)

DEFAULT_COMBAT_TEMPERATURE: float = 0.65
DEFAULT_HLGAUSS_BINS: int = 51
DEFAULT_HLGAUSS_VMIN: float = -0.5
DEFAULT_HLGAUSS_VMAX: float = 2.5
DEFAULT_HLGAUSS_SIGMA: float = 0.05

_KIND_NAME_TO_INT: dict[str, int] = {k.name.upper(): int(k) for k in Kind}

DEFAULT_CHAR_SAMPLING_WEIGHTS: dict[str, float] = {
    "NECROBINDER": 25.0,
    "FOOL": 25.0,
    "SILENT": 15.0,
    "REGENT": 15.0,
    "DEFECT": 10.0,
    "IRONCLAD": 10.0,
}

DEFAULT_G4_WORKERS_PER_CHAR: dict[str, int] = {
    "NECROBINDER": 8,
    "FOOL": 8,
    "SILENT": 4,
    "REGENT": 4,
    "DEFECT": 3,
    "IRONCLAD": 3,
}

DEFAULT_BETA_SCHEDULE: dict[str, tuple[float, float]] = {
    "NECROBINDER": (0.040, 0.015),
    "FOOL": (0.040, 0.015),
    "SILENT": (0.050, 0.020),
    "REGENT": (0.050, 0.020),
    "DEFECT": (0.060, 0.030),
    "IRONCLAD": (0.060, 0.030),
}


class _ScaleGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, scale: float) -> Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        return grad_output * ctx.scale, None


def scale_grad(x: Tensor, scale: float) -> Tensor:
    """Identity in forward pass; multiplies gradient flowing back through `x` by `scale`."""
    s = float(scale)
    if s == 1.0:
        return x
    if s == 0.0:
        return x.detach()
    return _ScaleGradFn.apply(x, s)


def compute_mc_returns(
    rewards: Sequence[float] | np.ndarray,
    *,
    gamma: float = 0.9998,
    bootstrap_value: float = 0.0,
) -> np.ndarray:
    """Compute exact discounted returns G_t = sum_{k=t}^{T-1} gamma^(k-t) r_k + gamma^(T-t) bootstrap_value."""
    r = np.asarray(rewards, dtype=np.float64)
    T = int(r.shape[0])
    out = np.empty(T, dtype=np.float64)
    g = float(bootstrap_value)
    gm = float(gamma)
    for t in range(T - 1, -1, -1):
        g = r[t] + gm * g
        out[t] = g
    return out.astype(np.float32)


def compute_gae_and_returns(
    rewards: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    dones: Sequence[bool] | np.ndarray,
    next_values: Sequence[float] | np.ndarray,
    *,
    truncateds: Sequence[bool] | np.ndarray | None = None,
    gamma: float = 0.9998,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE-lambda) and TD(lambda) returns.

    Args:
      rewards:     [T] transition rewards r_t
      values:      [T] critic estimates V(s_t)
      dones:       [T] True iff step t ended an episode (terminal OR truncated)
      next_values: [T] V(s_{t+1}); ignored when dones[t] & ~truncateds[t]
      truncateds:  [T] optional bool; True iff step t was truncated (bootstrap next_values[t],
                   but do NOT propagate GAE across episode boundary)
      gamma:       per-decision discount (default 0.9998)
      lam:         GAE smoothing parameter (default 0.95)

    Returns:
      (advantages [T] float32, returns [T] float32) where returns = advantages + values.
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    d = np.asarray(dones, dtype=np.bool_)
    nv = np.asarray(next_values, dtype=np.float64)
    T = int(r.shape[0])
    if v.shape != (T,) or d.shape != (T,) or nv.shape != (T,):
        raise ValueError(f"Shape mismatch: r={r.shape}, v={v.shape}, d={d.shape}, nv={nv.shape}")
    if truncateds is None:
        tr = np.zeros(T, dtype=np.bool_)
    else:
        tr = np.asarray(truncateds, dtype=np.bool_)
        if tr.shape != (T,):
            raise ValueError(f"truncateds shape mismatch: {tr.shape} vs ({T},)")

    adv = np.empty(T, dtype=np.float64)
    gm = float(gamma)
    gl = gm * float(lam)
    gae = 0.0
    for t in range(T - 1, -1, -1):
        done_t = bool(d[t])
        trunc_t = bool(tr[t])
        # Bootstrap next_value unless it was a true terminal state
        v_next = float(nv[t]) if ((not done_t) or trunc_t) else 0.0
        delta = float(r[t]) + gm * v_next - float(v[t])
        # Never propagate GAE across an episode boundary
        gae = delta + (0.0 if done_t else gl * gae)
        adv[t] = gae

    ret = adv + v
    return adv.astype(np.float32), ret.astype(np.float32)


def compute_reverse_kl(
    student_logp: Tensor,
    teacher_probs: Tensor,
    legal_mask: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """Per-sample Reverse-KL: KL(pi_student(.|s) || pi_teacher(.|s)) in fp32, zero-sync, strictly >= 0.

    Applies a small probability floor `eps` on legal actions and renormalizes the teacher
    distribution over `legal_mask` so `p_smooth` is a proper probability distribution on the
    legal support (guaranteeing finite gradients and Gibbs' inequality KL >= 0).
    """
    mask = legal_mask.bool()
    p_raw = torch.where(
        mask,
        teacher_probs.float().clamp_min(0.0),
        torch.zeros_like(teacher_probs, dtype=torch.float32),
    )
    p_sum = p_raw.sum(dim=-1, keepdim=True)
    # If a row somehow had all-zero teacher_probs on legal actions, fall back to uniform over legal_mask
    n_legal = mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    p_norm = torch.where(p_sum > 1e-12, p_raw / p_sum.clamp_min(1e-12), mask.float() / n_legal)

    if eps > 0.0:
        p_smooth = torch.where(mask, p_norm.clamp_min(float(eps)), torch.zeros_like(p_norm))
        p_smooth = p_smooth / p_smooth.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        p_smooth = p_norm

    log_p = torch.where(mask, torch.log(p_smooth.clamp_min(1e-12)), torch.zeros_like(p_smooth))
    log_q = torch.where(
        mask,
        student_logp.float().clamp(min=-80.0, max=0.0),
        torch.zeros_like(student_logp, dtype=torch.float32),
    )
    q = torch.where(mask, torch.exp(log_q), torch.zeros_like(log_q))
    kl = torch.where(mask, q * (log_q - log_p), torch.zeros_like(q)).sum(dim=-1)
    return kl.clamp_min(0.0)


def compute_entropy(student_logp: Tensor, legal_mask: Tensor) -> Tensor:
    """Per-sample Shannon entropy H(pi_student(.|s)) over legal actions in fp32 (zero-sync)."""
    mask = legal_mask.bool()
    log_q = torch.where(
        mask,
        student_logp.float().clamp(min=-80.0, max=0.0),
        torch.zeros_like(student_logp, dtype=torch.float32),
    )
    q = torch.where(mask, torch.exp(log_q), torch.zeros_like(log_q))
    ent = -torch.where(mask, q * log_q, torch.zeros_like(q)).sum(dim=-1)
    return ent.clamp_min(0.0)


def compute_subspace_entropy(
    logits: Tensor,
    legal_mask: Tensor,
    kl_action_mask: Tensor | None = None,
) -> Tensor:
    """Per-sample Shannon entropy restricted strictly to the KL-anchored action subspace.

    Matches multiplayer Lesson #3 (`mp_ppo.py:274-282`): when `kl_action_mask` is provided,
    entropy is computed over the conditional distribution on `sub_mask = legal_mask & kl_action_mask`
    (zeroed when `sub_mask.sum(-1) < 2`), guaranteeing exact `0.0` entropy gradient on any action
    that is exempt from KL anchoring so unanchored actions never drift upward.
    """
    legal = legal_mask.bool()
    sub_mask = legal if kl_action_mask is None else (legal & kl_action_mask.bool())
    has_any = sub_mask.any(dim=-1, keepdim=True)
    has_two = sub_mask.sum(dim=-1) >= 2
    z_sub = torch.where(sub_mask, logits.float(), torch.full_like(logits, float("-inf"), dtype=torch.float32))
    z_safe = torch.where(has_any, z_sub, torch.zeros_like(z_sub))
    logp_sub = torch.log_softmax(z_safe, dim=-1)
    p_sub = torch.where(sub_mask, torch.exp(logp_sub), torch.zeros_like(logp_sub))
    ent = -torch.where(sub_mask, p_sub * logp_sub, torch.zeros_like(p_sub)).sum(dim=-1)
    return torch.where(has_two, ent.clamp_min(0.0), torch.zeros_like(ent))


class PPOLossOut(NamedTuple):
    policy_loss: Tensor
    approx_kl: Tensor
    clip_frac: Tensor
    ratio_mean: Tensor
    ratio_max: Tensor


def compute_ppo_clip_loss(
    new_logp_act: Tensor,
    old_logp_act: Tensor,
    advantages: Tensor,
    *,
    clip_eps: float = 0.2,
    normalize_adv: bool = False,
    weights: Tensor | None = None,
) -> PPOLossOut:
    """Standard PPO-Clip surrogate loss with Schulman k3 unbiased non-negative approx-KL.

    Args:
      new_logp_act: [B] log q_theta(a_t | s_t) (exact behaviour probability at step temperature & exploration)
      old_logp_act: [B] log q_old(a_t | s_t)
      advantages:   [B] GAE advantages (pre-normalized per minibatch, or set normalize_adv=True)
      clip_eps:     PPO clip range epsilon (default 0.2)
      weights:      optional [B] non-negative sample weights (e.g. unbiased Horvitz-Thompson IPW weights)
    """
    adv = advantages.float()
    if normalize_adv and adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    log_ratio = (new_logp_act.float() - old_logp_act.float()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    eps = float(clip_eps)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv
    per_pol = -torch.min(surr1, surr2)
    per_kl = (ratio - 1.0) - log_ratio
    per_cf = ((ratio - 1.0).abs() > eps).float()
    if weights is None:
        policy_loss = per_pol.mean()
        approx_kl = per_kl.mean().clamp_min(0.0)
        clip_frac = per_cf.mean()
        ratio_mean = ratio.mean()
    else:
        w = weights.float().clamp_min(0.0)
        w_den = w.sum().clamp_min(1e-8)
        policy_loss = (per_pol * w).sum() / w_den
        approx_kl = ((per_kl * w).sum() / w_den).clamp_min(0.0)
        clip_frac = (per_cf * w).sum() / w_den
        ratio_mean = (ratio * w).sum() / w_den
    return PPOLossOut(
        policy_loss=policy_loss,
        approx_kl=approx_kl,
        clip_frac=clip_frac,
        ratio_mean=ratio_mean,
        ratio_max=ratio.max(),
    )


@dataclass
class PerCharBetaSchedule:
    """Linearly annealed per-character Reverse-KL coefficient beta_KL(c, urows) * mult[c].

    Matches rl_design.md §3.4 (0M -> target_samples, default 8M):
      NECROBINDER / FOOL: 0.040 -> 0.015
      SILENT / REGENT:    0.050 -> 0.020
      DEFECT / IRONCLAD:  0.060 -> 0.030
    """

    target_samples: int = 8_000_000
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_BETA_SCHEDULE)
    )
    mult: dict[str, float] = field(
        default_factory=lambda: {c: 1.0 for c in CHARS}
    )

    def __post_init__(self) -> None:
        self.bounds = {k.upper(): (float(v[0]), float(v[1])) for k, v in self.bounds.items()}
        self.mult = {k.upper(): float(v) for k, v in self.mult.items()}
        for c in self.bounds:
            self.mult.setdefault(c, 1.0)

    def base_beta(self, char: str, urows: int) -> float:
        ch = char.upper()
        b0, b1 = self.bounds.get(ch, (0.050, 0.020))
        if self.target_samples <= 0:
            return b1
        prog = min(1.0, max(0.0, float(urows) / float(self.target_samples)))
        return b0 + prog * (b1 - b0)

    def beta(self, char: str, urows: int) -> float:
        ch = char.upper()
        return self.base_beta(ch, urows) * self.mult.get(ch, 1.0)

    def beta_dict(self, urows: int, chars: Sequence[str] = CHARS) -> dict[str, float]:
        return {c.upper(): self.beta(c, urows) for c in chars}

    def scale_char(self, char: str, factor: float = 1.5, *, max_mult: float = 10.0) -> float:
        ch = char.upper()
        cur = self.mult.get(ch, 1.0)
        nxt = min(float(max_mult), cur * float(factor))
        self.mult[ch] = nxt
        return nxt

    def state_dict(self) -> dict[str, Any]:
        return {
            "target_samples": int(self.target_samples),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in self.bounds.items()},
            "mult": {k: float(v) for k, v in self.mult.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "target_samples" in state:
            self.target_samples = int(state["target_samples"])
        if "bounds" in state and isinstance(state["bounds"], Mapping):
            self.bounds = {str(k).upper(): (float(v[0]), float(v[1])) for k, v in state["bounds"].items()}
        if "mult" in state and isinstance(state["mult"], Mapping):
            for k, v in state["mult"].items():
                self.mult[str(k).upper()] = float(v)

    @classmethod
    def from_spec(cls, spec: str, target_samples: int = 8_000_000) -> "PerCharBetaSchedule":
        """Parse optional override string like 'NECROBINDER=0.04:0.015,FOOL=0.04:0.015,...'."""
        bounds = dict(DEFAULT_BETA_SCHEDULE)
        if spec and spec.strip():
            for tok in spec.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                ch_s, rng_s = tok.split("=")
                if ":" in rng_s:
                    a_s, b_s = rng_s.split(":")
                    bounds[ch_s.strip().upper()] = (float(a_s), float(b_s))
                else:
                    v = float(rng_s)
                    bounds[ch_s.strip().upper()] = (v, v)
        return cls(target_samples=target_samples, bounds=bounds)


def progress_reward_scale(urows: int, target_samples: int = 8_000_000) -> float:
    """Anneal floor/elite/boss progress reward weight linearly 1.0 -> 0.5 over second half (4M -> 8M)."""
    if target_samples <= 0:
        return 0.5
    half = 0.5 * float(target_samples)
    if float(urows) <= half:
        return 1.0
    if float(urows) >= float(target_samples):
        return 0.5
    prog = (float(urows) - half) / max(1.0, float(target_samples) - half)
    return 1.0 - 0.5 * prog


def entropy_coef_schedule(
    urows: int,
    target_samples: int = 8_000_000,
    *,
    start: float = 0.005,
    end: float = 0.001,
) -> float:
    """Linearly anneal entropy bonus coefficient from `start` (0.005) to `end` (0.001)."""
    if target_samples <= 0:
        return float(end)
    prog = min(1.0, max(0.0, float(urows) / float(target_samples)))
    return float(start) + prog * (float(end) - float(start))


def shaping_scale_at(
    update: int,
    *,
    fade_updates: int = 4000,
    end_scale: float = 0.25,
    start_update: int = 0,
) -> float:
    """SpireNet linear shaping fade (`spire/learner.py:1059-1065`):

    Linearly decays floor/elite/boss shaping reward scale from `1.0` -> `end_scale` (default `0.25`)
    over `fade_updates` updates starting at `start_update`. Setting `fade_updates <= 0` or
    `end_scale == 1.0` disables decay and returns `1.0`.
    """
    es = float(end_scale)
    if not (math.isfinite(es) and 0.0 <= es <= 1.0):
        raise ValueError(f"shaping_end_scale must be in [0, 1], got {end_scale!r}")
    if int(fade_updates) <= 0 or es == 1.0:
        return 1.0
    frac = min(1.0, max(0.0, float(int(update) - int(start_update)) / float(int(fade_updates))))
    return float(1.0 + (es - 1.0) * frac)


def _parse_kind_token(tok: str) -> int:
    s = tok.strip().upper()
    if s.isdigit():
        k = int(s)
        Kind(k)  # validate
        return k
    if s in _KIND_NAME_TO_INT:
        return _KIND_NAME_TO_INT[s]
    raise ValueError(f"Unknown decision kind token: {tok!r}")


def parse_kind_pairs(spec: str) -> tuple[tuple[int, float], ...]:
    """Parse '1=0.01,5=0.025,6=0.025,7=0.025,8=0.025' or 'MAP=0.01,...' -> tuple[(kind_int, val)]."""
    s = (spec or "").strip()
    if not s or s.lower() in ("none", "off", "empty"):
        return ()
    out: list[tuple[int, float]] = []
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        k_s, v_s = item.split("=", 1)
        out.append((_parse_kind_token(k_s), float(v_s)))
    return tuple(out)


def parse_kind_list(spec: str) -> tuple[int, ...]:
    """Parse '1,5,6,7,8' or 'MAP,CARD_REWARD,...' -> tuple[kind_int]."""
    s = (spec or "").strip()
    if not s or s.lower() in ("none", "off", "empty"):
        return ()
    return tuple(_parse_kind_token(tok) for tok in s.split(",") if tok.strip())


def behavior_log_probs(
    logits: Tensor,
    beh_temp: Tensor,
    exploration_eps: Tensor | None = None,
    reference_probs: Tensor | None = None,
) -> Tensor:
    """Exact log behaviour probabilities `log q(a|s)` reusing `spire.temperature.tempered_log_probs`:

        q(a|s) = (1 - eps_kind) * softmax(logits / beh_temp)_a + eps_kind * reference(a|s)

    Illegal entries (`~isfinite(logits)`) are returned as `0.0` (matching SpireNet convention).
    Gradients wrt `logits` are exact and finite for both `eps == 0` and `eps > 0`.
    """
    return tempered_log_probs(
        logits.float(),
        beh_temp.to(device=logits.device, dtype=torch.float32).clamp_min(1e-4),
        exploration_eps.to(device=logits.device, dtype=torch.float32) if exploration_eps is not None else None,
        reference_probs.to(device=logits.device, dtype=torch.float32) if reference_probs is not None else None,
    )


class BehaviorSampleOut(NamedTuple):
    actions: Tensor        # [B] int64 sampled actions
    old_logp: Tensor       # [B] float32 exact log q_beh(a_t | s_t)
    beh_temp: Tensor       # [B] float32 stored per-step temperature T(step)
    beh_max_prob: Tensor   # [B] float32 max_a q_beh(a | s_t) for state-only confident subsampling
    is_combat_step: Tensor # [B] bool (IN_COMBAT & kind in (COMBAT, CARD_SELECT))


def sample_behavior_actions(
    logits: Tensor,
    kinds: np.ndarray | Tensor,
    in_combat: np.ndarray | Tensor,
    *,
    combat_temperature: float = DEFAULT_COMBAT_TEMPERATURE,
    exploration_tbl: np.ndarray | Tensor | None = None,
    reference_probs: Tensor | None = None,
    greedy: bool = False,
) -> BehaviorSampleOut:
    """Sample rollout actions under SpireNet's per-kind exploration + per-step combat temperature.

    - Combat steps (`spire.temperature.combat_steps`: `in_combat != 0` and `kind in {COMBAT, CARD_SELECT}`)
      sample at `T = combat_temperature` with `eps = 0` (when `exploration_tbl` only enables strategic kinds).
    - Strategic decisions (`MAP, CARD_REWARD, EVENT, SHOP, REST`) sample at `T = 1.0` with uniform/choice-uniform
      mixture `eps = exploration_tbl[kind]`.
    - Returns exact per-step `beh_temp`, `old_logp = log q_beh(a_t|s_t)`, and `beh_max_prob = max_a q_beh(a|s_t)`
      so the learner recomputes `log q_theta(a_t|s_t)` using the STORED `beh_temp` for exact importance ratios.
    """
    dev = logits.device
    z = logits.float()
    B = int(z.shape[0])
    kinds_np = kinds.detach().cpu().numpy().astype(np.int64) if torch.is_tensor(kinds) else np.asarray(kinds, dtype=np.int64)
    ic_np = in_combat.detach().cpu().numpy().astype(np.bool_) if torch.is_tensor(in_combat) else np.asarray(in_combat, dtype=np.bool_)

    is_cmb_np = combat_steps(kinds_np, ic_np)
    temps_np = step_temperatures(is_cmb_np, float(combat_temperature))
    beh_temp_t = torch.from_numpy(temps_np).to(device=dev, dtype=torch.float32)

    eps_t: Tensor | None = None
    if exploration_tbl is not None:
        if torch.is_tensor(exploration_tbl):
            tbl_t = exploration_tbl.to(device=dev, dtype=torch.float32)
            eps_t = tbl_t[torch.from_numpy(kinds_np).to(device=dev, dtype=torch.long)]
        else:
            eps_np = np.asarray(exploration_tbl, dtype=np.float32)[kinds_np]
            eps_t = torch.from_numpy(eps_np).to(device=dev, dtype=torch.float32)

    legal = torch.isfinite(z)
    has_any = legal.any(dim=-1, keepdim=True)
    z_safe = torch.where(legal, z, torch.where(~has_any, torch.zeros_like(z), torch.full_like(z, float("-inf"))))
    eff_legal = legal | (~has_any)

    logp_beh_all = behavior_log_probs(z_safe, beh_temp_t, eps_t, reference_probs)
    # Mask illegal entries to -inf when taking max / probs
    logp_masked = torch.where(eff_legal, logp_beh_all, torch.full_like(logp_beh_all, float("-inf")))
    probs = torch.where(eff_legal, torch.exp(logp_beh_all), torch.zeros_like(logp_beh_all))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    beh_max_prob = torch.exp(logp_masked.max(dim=-1).values).clamp(0.0, 1.0)

    if greedy:
        acts = torch.argmax(z_safe, dim=-1)
    else:
        acts = torch.multinomial(probs, 1).squeeze(-1)
    old_logp = logp_beh_all.gather(1, acts.unsqueeze(1)).squeeze(1)
    return BehaviorSampleOut(
        actions=acts,
        old_logp=old_logp,
        beh_temp=beh_temp_t,
        beh_max_prob=beh_max_prob,
        is_combat_step=torch.from_numpy(is_cmb_np).to(device=dev, dtype=torch.bool),
    )


class ConfidentSubsampleResult(NamedTuple):
    kept_indices: np.ndarray     # int64 indices of kept rows
    policy_weights: np.ndarray   # float32 weights aligned with kept_indices
    value_weights: np.ndarray    # float32 weights aligned with kept_indices
    n_total: int
    n_confident: int
    n_exempt: int
    n_eligible: int
    n_kept: int


def subsample_confident_rows(
    *,
    kinds: np.ndarray,
    old_logp: np.ndarray,
    beh_max_prob: np.ndarray | None = None,
    confident_tau: float = 0.90,
    confident_keep: float = 0.20,
    exempt_kinds: Sequence[int] = STRATEGIC_KINDS,
    unbiased_mode: Literal["ipw_all", "ipw_value", "state_only", "off"] = "ipw_all",
    seed: int = 0,
    update_idx: int = 0,
) -> ConfidentSubsampleResult:
    """High-confidence decision subsampling with strategic-kind exemption & unbiased Horvitz-Thompson IPW.

    Modes:
      - ``"ipw_all"`` (default): state-only criterion ``beh_max_prob >= tau`` (zero action-selection bias)
        plus exact Horvitz-Thompson weight ``1 / confident_keep`` on drop-eligible kept rows for BOTH
        policy and value/aux losses (provably unbiased full-batch loss estimator).
      - ``"ipw_value"`` (SpireNet ``ipw_value``): ``exp(old_logp) >= tau``, IPW ``1 / keep`` on value/aux only.
      - ``"state_only"`` (SpireNet ``state_only``): ``beh_max_prob >= tau``, uniform weights `1.0`.
      - ``"off"``: ``exp(old_logp) >= tau``, uniform weights `1.0`.
    """
    if not (0.0 < float(confident_keep) <= 1.0):
        raise ValueError(f"confident_keep must be in (0, 1], got {confident_keep}")
    if not (0.0 < float(confident_tau) <= 1.0):
        raise ValueError(f"confident_tau must be in (0, 1], got {confident_tau}")
    if unbiased_mode not in ("ipw_all", "ipw_value", "state_only", "off"):
        raise ValueError(f"Unknown confident unbiased_mode: {unbiased_mode!r}")

    kinds_i = np.asarray(kinds, dtype=np.int64)
    n = int(kinds_i.shape[0])
    if n == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float32)
        return ConfidentSubsampleResult(empty_i, empty_f, empty_f, 0, 0, 0, 0, 0)

    if float(confident_keep) >= 1.0:
        all_idx = np.arange(n, dtype=np.int64)
        ones = np.ones(n, dtype=np.float32)
        return ConfidentSubsampleResult(all_idx, ones, ones.copy(), n, 0, n, 0, n)

    if unbiased_mode in ("ipw_all", "state_only"):
        if beh_max_prob is None:
            raise ValueError(f"unbiased_mode={unbiased_mode!r} requires per-step beh_max_prob")
        conf = np.asarray(beh_max_prob, dtype=np.float64) >= float(confident_tau)
    else:
        conf = np.exp(np.asarray(old_logp, dtype=np.float64)) >= float(confident_tau)

    exempt_arr = np.zeros(max(int(k) for k in Kind) + 1, dtype=np.bool_)
    for ek in exempt_kinds:
        exempt_arr[int(ek)] = True
    exempt = exempt_arr[np.clip(kinds_i, 0, len(exempt_arr) - 1)]
    eligible = conf & (~exempt)

    rng = np.random.default_rng((int(seed), int(update_idx), 0x636F6E66))
    draw = rng.random(n)
    keep_mask = (~eligible) | (draw < float(confident_keep))
    kept_idx = np.flatnonzero(keep_mask).astype(np.int64)
    if kept_idx.size == 0:
        # Degenerate tiny-batch safeguard: keep row 0 with unit weight
        kept_idx = np.array([0], dtype=np.int64)
        ones = np.ones(1, dtype=np.float32)
        return ConfidentSubsampleResult(
            kept_idx, ones, ones.copy(), n, int(conf.sum()), int(exempt.sum()), int(eligible.sum()), 1
        )

    ht_w = np.where(eligible[kept_idx], np.float32(1.0 / float(confident_keep)), np.float32(1.0)).astype(np.float32)
    ones = np.ones(kept_idx.size, dtype=np.float32)
    if unbiased_mode == "ipw_all":
        pol_w, val_w = ht_w, ht_w.copy()
    elif unbiased_mode == "ipw_value":
        pol_w, val_w = ones, ht_w
    else:
        pol_w, val_w = ones, ones.copy()

    return ConfidentSubsampleResult(
        kept_indices=kept_idx,
        policy_weights=pol_w,
        value_weights=val_w,
        n_total=n,
        n_confident=int(conf.sum()),
        n_exempt=int(exempt.sum()),
        n_eligible=int(eligible.sum()),
        n_kept=int(kept_idx.size),
    )


def compute_hlgauss_value_loss(
    value_logits: Tensor,
    returns: Tensor,
    edges: Tensor,
    *,
    vmin: float = DEFAULT_HLGAUSS_VMIN,
    vmax: float = DEFAULT_HLGAUSS_VMAX,
    sigma: float = DEFAULT_HLGAUSS_SIGMA,
    weights: Tensor | None = None,
) -> Tensor:
    """HL-Gauss distributional cross-entropy value loss reusing `spire.model.hl_gauss_probs`."""
    p_tgt = hl_gauss_probs(
        returns.float(),
        edges.to(device=value_logits.device, dtype=torch.float32),
        float(vmin),
        float(vmax),
        float(sigma),
    )
    ce = -(p_tgt * F.log_softmax(value_logits.float(), dim=-1)).sum(dim=-1)
    if weights is None:
        return ce.mean()
    w = weights.float().clamp_min(0.0)
    return (ce * w).sum() / w.sum().clamp_min(1e-8)


class ValueNorm(nn.Module):
    """Running mean/std target normalizer for optional scalar-critic ablation (Lesson #2).

    Note: HL-Gauss 51-bin operates directly in raw return units `[-0.5, 2.5]` and does NOT
    use ValueNorm (matching `spire/trainstep.py:197`). ValueNorm is supported when `--value-bins 0`.
    """

    def __init__(self, beta: float = 0.995, eps: float = 1e-5, min_std: float = 0.05) -> None:
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)
        self.min_std = float(min_std)
        self.register_buffer("running_mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("running_mean_sq", torch.zeros((), dtype=torch.float64))
        self.register_buffer("debiasing_term", torch.zeros((), dtype=torch.float64))

    def init_from_returns(self, returns: np.ndarray | Tensor) -> None:
        """Initialize running statistics directly from real episode MC returns (e.g. end of C0)."""
        x = (
            returns.detach().to(device=self.running_mean.device, dtype=torch.float64).reshape(-1)
            if torch.is_tensor(returns)
            else torch.as_tensor(np.asarray(returns, dtype=np.float64), device=self.running_mean.device).reshape(-1)
        )
        if x.numel() == 0:
            return
        with torch.no_grad():
            self.running_mean.fill_(float(x.mean().item()))
            self.running_mean_sq.fill_(float((x * x).mean().item()))
            self.debiasing_term.fill_(1.0)

    @torch.no_grad()
    def update(self, returns: Tensor) -> None:
        x = returns.detach().to(device=self.running_mean.device, dtype=torch.float64).reshape(-1)
        if x.numel() == 0:
            return
        b_mean = x.mean()
        b_sq = (x * x).mean()
        b = self.beta
        self.running_mean.mul_(b).add_(b_mean * (1.0 - b))
        self.running_mean_sq.mul_(b).add_(b_sq * (1.0 - b))
        self.debiasing_term.mul_(b).add_(1.0 - b)

    def mean_std(self) -> tuple[Tensor, Tensor]:
        deb = self.debiasing_term.clamp_min(self.eps)
        mean = self.running_mean / deb
        var = (self.running_mean_sq / deb - mean * mean).clamp_min(self.min_std ** 2)
        return mean.float(), torch.sqrt(var).float()

    def normalize(self, x: Tensor) -> Tensor:
        if float(self.debiasing_term.item()) < self.eps:
            return x.float()
        mean, std = self.mean_std()
        return (x.float() - mean.to(x.device)) / std.to(x.device)

    def denormalize(self, x: Tensor) -> Tensor:
        if float(self.debiasing_term.item()) < self.eps:
            return x.float()
        mean, std = self.mean_std()
        return x.float() * std.to(x.device) + mean.to(x.device)


def compute_explained_variance(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> float:
    """Explained variance: 1 - Var(y_true - y_pred) / Var(y_true). Returns 0.0 if Var(y_true) == 0."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size < 2:
        return 0.0
    var_y = float(np.var(yt))
    if var_y <= 1e-12:
        return 0.0
    return float(1.0 - np.var(yt - yp) / var_y)


def compute_auroc(
    y_true: Sequence[float | int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U, tie-safe, pure NumPy). Returns 0.5 if single class."""
    yt = np.asarray(y_true, dtype=np.float64) > 0.5
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(yt.sum())
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]
    # Average ranks for ties (1-indexed)
    n = ys_s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(ranks[yt_s].sum())
    u = sum_pos_ranks - n_pos * (n_pos + 1) * 0.5
    return float(u / (n_pos * n_neg))


__all__ = [
    "BehaviorSampleOut",
    "CHARS",
    "COMBAT_KINDS",
    "ConfidentSubsampleResult",
    "DEFAULT_BETA_SCHEDULE",
    "DEFAULT_CHAR_SAMPLING_WEIGHTS",
    "DEFAULT_COMBAT_TEMPERATURE",
    "DEFAULT_EXPLORATION_BY_KIND",
    "DEFAULT_G4_WORKERS_PER_CHAR",
    "DEFAULT_HLGAUSS_BINS",
    "DEFAULT_HLGAUSS_SIGMA",
    "DEFAULT_HLGAUSS_VMAX",
    "DEFAULT_HLGAUSS_VMIN",
    "PPOLossOut",
    "PerCharBetaSchedule",
    "STRATEGIC_KINDS",
    "ValueNorm",
    "behavior_log_probs",
    "choice_uniform_probs",
    "combat_steps",
    "compute_auroc",
    "compute_entropy",
    "compute_explained_variance",
    "compute_gae_and_returns",
    "compute_hlgauss_value_loss",
    "compute_mc_returns",
    "compute_ppo_clip_loss",
    "compute_reverse_kl",
    "compute_subspace_entropy",
    "entropy_coef_schedule",
    "exploration_table",
    "hl_gauss_probs",
    "kind_coefficients",
    "legal_uniform_log_probs",
    "parse_kind_list",
    "parse_kind_pairs",
    "progress_reward_scale",
    "sample_behavior_actions",
    "scale_grad",
    "shaping_scale_at",
    "step_temperatures",
    "subsample_confident_rows",
    "tempered_log_probs",
]
