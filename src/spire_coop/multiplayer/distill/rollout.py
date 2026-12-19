"""Multi-seat rollout collector, WAIT auto-calibration, FCP stratified pool, and per-seat MAPPO GAE.

Implements:
  - Both main seat and auxiliary seats run current policy forward, then apply auxiliary
    replacement (`current` / `eps_random` / `suboptimal` / `old_ckpt` / `biased_*`).
  - Every step stores: `seat`, `is_main_seat`, `is_replaced`, `comm_on`, `team_sample`
    + `team_priv_opts` (full team state for centralized critic), `seat_sample`, `seat_extras`,
    `action`, `logp_old`, `value_old`, `reward`, `done`, `truncated`, `is_ooc`, `n_legal`,
    `mp_exclusive_decision`, `mp_exclusive_action_mask`, `is_vote_explore`, and optional `teacher_logits`.
  - Per-seat MAPPO GAE (`compute_per_seat_gae`): each seat computes GAE strictly along its
    own decision sequence, accumulating all team rewards generated between consecutive
    decisions of that seat onto the preceding decision, using centralized critic values at
    that seat's decision times and per-seat discount `gamma` (matching solo effective horizon).
    Replaced steps remain in the value chain and are excluded only from policy gradient.
  - Startup WAIT logit bias auto-calibration (`calibrate_wait_logit_bias`, Audit §4.3).
  - FCP Stratified Permanent Checkpoint Pool (`FCPStratifiedCkptPool`): permanently retains
    solo B2, M1 final, and M2 early/mid/late milestones (never FIFO-evicted).
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from spire.cycle import CycleBan
from spire.distributions import exploration_table, legal_uniform_log_probs
from spire.proto import Frame
from spire.rollout import seat_trace_decay
from spire.schema import EventFlag, G, Kind
from spire.temperature import COMBAT_KINDS
from spire.tokenize import CYCLE_BAN_SLOTS, Sample, Tokenizer

from spire_coop.multiplayer.env.env_adapter import (
    AUX_BIASED_TYPES,
    AUX_OLD_CKPT,
    AuxScheduleConfig,
    CHARS,
    CLEAN_AUX_CFG,
    MpDecisionObs,
    MpEnvProtocol,
    SeatRoleSpec,
    WAIT_ACTION,
    build_biased_action_masks,
    detect_mp_exclusive,
    resolve_card_combat_style_ids,
    sample_episode_roles,
    select_action_with_aux,
)
from spire_coop.models.mp_packed import forward_mp_student_packed
from spire_coop.models.mp_student import (
    COMM_MODE_OFF,
    COMM_MODE_ON,
    COMM_MODE_SOLO,
    CentralizedTeamCritic,
    CommPrivateOption,
    MultiSeatExtras,
    MultiSeatSpireStudent,
    SingleSeatExtras,
    collate_mp_extras,
    collate_team_critic_extras,
)

# Default design-doc §3.4 auxiliary AI mixture (40% current / 30% eps-random / 15% suboptimal / 15% old_ckpt).
# Auxiliary perturbation defaults to OFF (`CLEAN_AUX_CFG`); opt in via `DEFAULT_M2_AUX_CFG` or
# `make_aux_schedule_config(enabled=True, ...)`.
DEFAULT_M2_AUX_CFG = AuxScheduleConfig(
    p_current=0.40,
    p_eps_random=0.30,
    p_suboptimal=0.15,
    p_old_ckpt=0.15,
    eps_choices=(0.05, 0.10, 0.20),
)


@dataclass
class MpStepRecord:
    """Complete per-step transition stored during multi-seat rollout."""

    episode_id: int
    step_in_ep: int
    seat: int
    n_seats: int
    character: str
    is_main_seat: bool
    is_replaced: bool
    comm_on: bool
    aux_type: str
    aux_eps: float
    # Actor observation (acting seat's perspective)
    seat_sample: Sample
    seat_extras: SingleSeatExtras
    # Full-team state for centralized critic (ViewMode.TEAM + all seats' private options)
    team_sample: Sample
    team_priv_opts: list[CommPrivateOption]
    # Action, behavior stats, reward & flags
    action: int
    logp_old: float
    value_old: float
    reward: float
    done: bool
    truncated: bool
    is_ooc: bool
    n_legal: int
    # M1/M2 multiplayer-exclusive flags
    mp_exclusive_decision: bool
    mp_exclusive_action_mask: np.ndarray  # bool[A_total] (includes WAIT slot when wait_legal)
    is_vote_explore: bool = False  # True on multi-seat MAP / shared EVENT vote screens (elevated exploration)
    ego_to_raw_actions: tuple[int, ...] | None = None  # local action i -> raw team_frame action index
    # Filled post-episode / by teacher
    teacher_logits: np.ndarray | None = None  # float32[n_sh_actions]
    win: float = 0.0
    win_mask: bool = False
    advantage: float = 0.0
    ret: float = 0.0


@dataclass
class MpEpisodeSummary:
    episode_id: int
    n_seats: int
    characters: tuple[str, ...]
    main_seat: int
    comm_on: bool
    result: str
    win: bool
    total_floor: int
    n_steps: int
    n_replaced: int
    n_wait_actions: int
    team_return: float
    aux_types: tuple[str, ...]


@dataclass
class MpRolloutBatch:
    """Flattened multi-seat rollout batch ready for M1 MOPD or M2 PPO updates."""

    steps: list[MpStepRecord]
    episodes: list[MpEpisodeSummary]
    n_dropped_episodes: int = 0

    def __len__(self) -> int:
        return len(self.steps)

    def stats(self) -> dict[str, Any]:
        n = len(self.steps)
        if n == 0:
            return {
                "n_steps": 0,
                "n_episodes": len(self.episodes),
                "n_dropped_episodes": int(self.n_dropped_episodes),
            }
        n_rep = sum(1 for s in self.steps if s.is_replaced)
        n_main = sum(1 for s in self.steps if s.is_main_seat)
        n_comm = sum(1 for s in self.steps if s.comm_on)
        n_ooc = sum(1 for s in self.steps if s.is_ooc)
        n_excl = sum(1 for s in self.steps if s.mp_exclusive_decision)
        n_ep = len(self.episodes)
        n_win = sum(1 for e in self.episodes if e.win)
        n_wait = sum(e.n_wait_actions for e in self.episodes)
        return {
            "n_steps": n,
            "n_episodes": n_ep,
            "n_dropped_episodes": int(self.n_dropped_episodes),
            "win_rate": n_win / max(1, n_ep),
            "mean_return": float(np.mean([e.team_return for e in self.episodes])) if n_ep else 0.0,
            "mean_floor": float(np.mean([e.total_floor for e in self.episodes])) if n_ep else 0.0,
            "replaced_frac": n_rep / n,
            "main_seat_frac": n_main / n,
            "comm_on_frac": n_comm / n,
            "ooc_frac": n_ooc / n,
            "mp_excl_dec_frac": n_excl / n,
            "wait_actions": n_wait,
        }


# --------------------------------------------------------------------------- Vote Exploration Screen Classifier


def is_vote_explore_frame(frame: Frame) -> bool:
    """Return True on multi-seat MAP vote and shared EVENT vote screens (item #8 elevated exploration)."""
    n_seats = int(frame.gvals[G.N_SEATS])
    if n_seats <= 1:
        return False
    kind = int(frame.gvals[G.KIND])
    if kind == int(Kind.MAP):
        return True
    if kind == int(Kind.EVENT) and bool(int(frame.gvals[G.EVENT_FLAGS]) & int(EventFlag.SHARED)):
        return True
    return False


# --------------------------------------------------------------------------- Per-Seat MAPPO GAE


def compute_per_seat_gae(
    seats: np.ndarray,
    rewards: np.ndarray,
    values: np.ndarray,
    *,
    terminated: bool,
    gamma: float = 0.9998,
    lam: float = 0.95,
    bootstrap_value: float = 0.0,
    bootstrap_values_by_seat: Mapping[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Standard MAPPO per-seat GAE using shared team rewards and centralized critic values.

    For each seat `k` whose own decisions occur at strictly increasing episode steps
    `t_0 < t_1 < ... < t_{M-1}`:
      - All team rewards produced between seat `k`'s decision `t_j` and its next decision
        `t_{j+1}` (or segment/episode end `T` for `j = M - 1`) are accumulated onto step `t_j`:
            R_j^(k) = sum_{tau = t_j}^{t_{j+1} - 1} r_tau
      - Value `V(t_j)` is the centralized critic estimate at seat `k`'s decision time `t_j`.
      - Discount `gamma` and GAE parameter `lam` apply per decision of seat `k` (keeping
        the effective horizon identical to single-player).
      - Replaced steps (`is_replaced=True`) stay in seat `k`'s sequence so they participate
        in the temporal value chain and critic updates, while being masked out of policy gradient.
      - On the final decision `j = M - 1` of each seat: if `terminated` is True, no bootstrap;
        if truncated (`terminated` is False), bootstrap with `bootstrap_values_by_seat[k]`
        when provided, falling back to the segment-end global state value `bootstrap_value`.
    """
    T = len(rewards)
    if T == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    s_arr = np.asarray(seats, dtype=np.int64)
    r_arr = np.asarray(rewards, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    assert len(s_arr) == T and len(v_arr) == T

    csum = np.zeros(T + 1, dtype=np.float64)
    np.cumsum(r_arr, out=csum[1:])

    adv = np.zeros(T, dtype=np.float64)
    ret = np.zeros(T, dtype=np.float64)

    for seat_id in np.unique(s_arr).tolist():
        idxs = np.flatnonzero(s_arr == seat_id)
        M = len(idxs)
        carry = 0.0
        boot_s = (
            float(bootstrap_values_by_seat[int(seat_id)])
            if (bootstrap_values_by_seat is not None and int(seat_id) in bootstrap_values_by_seat)
            else float(bootstrap_value)
        )
        for j in range(M - 1, -1, -1):
            t_cur = int(idxs[j])
            t_end = int(idxs[j + 1]) if (j + 1 < M) else T
            r_acc = float(csum[t_end] - csum[t_cur])
            v_cur = float(v_arr[t_cur])
            if j + 1 < M:
                v_next = float(v_arr[int(idxs[j + 1])])
                delta = r_acc + gamma * v_next - v_cur
                carry = delta + gamma * lam * carry
            else:
                if terminated:
                    delta = r_acc - v_cur
                else:
                    delta = r_acc + gamma * boot_s - v_cur
                carry = delta
            adv[t_cur] = carry
            ret[t_cur] = carry + v_cur

    return adv.astype(np.float32), ret.astype(np.float32)


def compute_global_aec_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    *,
    terminated: bool,
    gamma: float = 0.9998,
    lam: float = 0.95,
    bootstrap_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Global sequential turn-order (AEC) GAE across all seats `t -> t+1` (ablation mode).

    Uses 1-step temporal differences `delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)` along the
    full interleaved multi-seat decision sequence (with replaced steps kept in the value chain).
    """
    T = len(rewards)
    if T == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    r_arr = np.asarray(rewards, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    assert len(v_arr) == T

    adv = np.zeros(T, dtype=np.float64)
    ret = np.zeros(T, dtype=np.float64)
    carry = 0.0
    for t in range(T - 1, -1, -1):
        v_cur = float(v_arr[t])
        if t + 1 < T:
            v_next = float(v_arr[t + 1])
            delta = float(r_arr[t]) + gamma * v_next - v_cur
            carry = delta + gamma * lam * carry
        else:
            if terminated:
                delta = float(r_arr[t]) - v_cur
            else:
                delta = float(r_arr[t]) + gamma * float(bootstrap_value) - v_cur
            carry = delta
        adv[t] = carry
        ret[t] = carry + v_cur

    return adv.astype(np.float32), ret.astype(np.float32)


# --------------------------------------------------------------------------- SpireNet v2.0 Recipe Helpers
# Shaping Fade, Decision-Kind Exploration, macro_micro GAE, Confident Subsampling, Staleness Filter


STRATEGIC_DECISION_KINDS: frozenset[int] = frozenset(
    (int(Kind.MAP), int(Kind.CARD_REWARD), int(Kind.EVENT), int(Kind.SHOP), int(Kind.REST))
)
SPIRENET_DEFAULT_EXPLORATION_SPEC: str = "1:0.01,5:0.025,6:0.025,7:0.025,8:0.025"


def compute_shaping_scale(
    update: int,
    *,
    start_update: int = 0,
    fade_updates: int = 0,
    end_scale: float = 0.25,
) -> float:
    """Linearly decay progress-shaping weight (`floor + elite + boss`) from 1.0 to `end_scale`.

    Matches `spire.learner.PPOConfig.shaping_fade_updates` / `shaping_end_scale`.
    When `fade_updates <= 0`, returns `1.0` (no decay).
    """
    if int(fade_updates) <= 0:
        return 1.0
    frac = min(1.0, max(0.0, float(int(update) - int(start_update)) / float(int(fade_updates))))
    return float(1.0 + (float(end_scale) - 1.0) * frac)


def apply_shaping_fade_to_rewards(
    raw_rewards: np.ndarray,
    r_prog: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Scale ONLY progress-shaping (`floor + elite + boss`), leaving terminal & HP potential intact.

    Exact formula from `spire.learner.py:1104-1113`:
        `r_eff = r_raw - (1.0 - scale) * r_prog`
    """
    r_arr = np.asarray(raw_rewards, dtype=np.float32)
    p_arr = np.asarray(r_prog, dtype=np.float32)
    s = float(scale)
    if abs(s - 1.0) <= 1e-7:
        return r_arr.copy()
    return (r_arr - (1.0 - s) * p_arr).astype(np.float32)


def parse_exploration_by_kind(spec: str) -> tuple[tuple[int, float], ...]:
    """Parse `'1:0.01,5:0.025,6:0.025,7:0.025,8:0.025'` into SpireNet `exploration_by_kind` pairs."""
    s = (spec or "").strip()
    if not s:
        return ()
    pairs: list[tuple[int, float]] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid exploration_by_kind entry {tok!r}; expected '<kind>:<eps>'")
        k_s, v_s = tok.split(":", 1)
        pairs.append((int(k_s.strip()), float(v_s.strip())))
    return tuple(pairs)


def build_exploration_table(spec: str) -> np.ndarray:
    """Build SpireNet per-kind legal-uniform epsilon lookup table via `spire.distributions.exploration_table`."""
    pairs = parse_exploration_by_kind(spec)
    return exploration_table(pairs)


def compute_macro_micro_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    combat_ids: np.ndarray,
    *,
    n_seats: int = 1,
    terminated: bool,
    gamma: float = 1.0,
    lam_micro: float = 0.99,
    lam_macro: float = 0.99,
    bootstrap_value: float = 0.0,
    use_seat_trace_decay: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """SpireNet `macro_micro` GAE integrated with chronological multi-seat (`global_aec`) turn order.

    Exact semantics from `spire/rollout.py:_gae_macro_micro` + `seat_trace_decay`:
      - Effective lambda per decision scales by `seat_trace_decay(lam, n_seats) = lam ** (1 / n_seats)`
        when `use_seat_trace_decay=True`, keeping effective horizon invariant across 1/2/3/4 seats.
      - **Micro stream** (`combat_ids[t] >= 0`): all seats' combat decisions stay in one chronological
        turn-order (`global_aec`) stream so `WAIT` receives unbiased 1-step TD. Trace carries across
        adjacent steps with the SAME `combat_id`, and breaks at combat end (bootstrapping `V(s_{t+1})`,
        the first post-combat state!).
      - **Macro stream** (`combat_ids[t] < 0`): semi-MDP option jumping across intervening combat steps
        (`dist` micro steps with accumulated discounted reward `s_acc`):
            `disc = gamma ** (1 + dist)`
            `delta = r[t] + gamma * s_acc + disc * hv - v[t]`
            `a_mac = delta + disc * lam_mac * ha` (when a subsequent macro decision exists)
        where `hv` is the next macro decision's `V` (or `0.0` at terminal, or `bootstrap_value` at
        an unjoined segment cut).
    """
    T = len(rewards)
    if T == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    r_arr = np.asarray(rewards, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    c_arr = np.asarray(combat_ids, dtype=np.int64)
    assert len(v_arr) == T and len(c_arr) == T

    ns = max(1, int(n_seats))
    lam_mic = float(seat_trace_decay(float(lam_micro), ns)) if use_seat_trace_decay else float(lam_micro)
    lam_mac = float(seat_trace_decay(float(lam_macro), ns)) if use_seat_trace_decay else float(lam_macro)
    g = float(gamma)

    adv = np.zeros(T, dtype=np.float64)
    ret = np.zeros(T, dtype=np.float64)

    hv = 0.0 if terminated else float(bootstrap_value)
    ha = 0.0
    have_macro = False
    s_acc = 0.0
    dist = 0
    m_adv = 0.0

    for t in range(T - 1, -1, -1):
        cid = int(c_arr[t])
        v_cur = float(v_arr[t])
        r_cur = float(r_arr[t])
        if cid >= 0:
            if t + 1 < T:
                nv = float(v_arr[t + 1])
                same_combat = int(c_arr[t + 1]) == cid
                delta = r_cur + g * nv - v_cur
                m_adv = delta + (g * lam_mic * m_adv if same_combat else 0.0)
            else:
                nv = 0.0 if terminated else float(bootstrap_value)
                delta = r_cur + g * nv - v_cur
                m_adv = delta
            adv[t] = m_adv
            ret[t] = m_adv + v_cur
            s_acc = r_cur + g * s_acc
            dist += 1
        else:
            disc = (g ** (1 + dist)) if g != 1.0 else 1.0
            delta_mac = r_cur + g * s_acc + disc * hv - v_cur
            a_mac = delta_mac + (disc * lam_mac * ha if have_macro else 0.0)
            adv[t] = a_mac
            ret[t] = a_mac + v_cur
            hv = v_cur
            ha = a_mac
            have_macro = True
            s_acc = 0.0
            dist = 0
            m_adv = 0.0

    return adv.astype(np.float32), ret.astype(np.float32)


@dataclass
class MacroMicroSegment:
    """Segment descriptor for cross-segment stitched `macro_micro` GAE (matching `spire/rollout.py:stitch_joins`)."""

    ep_key: Any
    start_step: int
    rewards: np.ndarray
    values: np.ndarray
    combat_ids: np.ndarray
    n_seats: int
    terminated: bool
    bootstrap_value: float = 0.0


def compute_macro_micro_gae_stitched(
    segments: Sequence[MacroMicroSegment],
    *,
    gamma: float = 1.0,
    lam_micro: float = 0.99,
    lam_macro: float = 0.99,
    use_seat_trace_decay: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stitch contiguous same-episode segments before computing `macro_micro` GAE.

    Two segments `(prev, nxt)` stitch iff:
      1. `prev.ep_key == nxt.ep_key`
      2. `not prev.terminated`
      3. `prev.start_step + len(prev.rewards) == nxt.start_step`
    Returns per-segment `(adv, ret)` aligned 1-to-1 with input `segments`.
    """
    n_seg = len(segments)
    out: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_seg
    if n_seg == 0:
        return []

    by_ep: dict[Any, list[int]] = {}
    for idx, seg in enumerate(segments):
        by_ep.setdefault(seg.ep_key, []).append(idx)

    for _ep_key, idxs in by_ep.items():
        idxs.sort(key=lambda i: int(segments[i].start_step))
        # Partition into maximal contiguous chains
        chains: list[list[int]] = []
        cur_chain: list[int] = [idxs[0]]
        for nxt_i in idxs[1:]:
            prev_seg = segments[cur_chain[-1]]
            nxt_seg = segments[nxt_i]
            if (not prev_seg.terminated) and (
                int(prev_seg.start_step) + len(prev_seg.rewards) == int(nxt_seg.start_step)
            ):
                cur_chain.append(nxt_i)
            else:
                chains.append(cur_chain)
                cur_chain = [nxt_i]
        chains.append(cur_chain)

        for chain in chains:
            if len(chain) == 1:
                si = chain[0]
                s = segments[si]
                out[si] = compute_macro_micro_gae(
                    s.rewards,
                    s.values,
                    s.combat_ids,
                    n_seats=s.n_seats,
                    terminated=s.terminated,
                    gamma=gamma,
                    lam_micro=lam_micro,
                    lam_macro=lam_macro,
                    bootstrap_value=s.bootstrap_value,
                    use_seat_trace_decay=use_seat_trace_decay,
                )
            else:
                r_cat = np.concatenate([np.asarray(segments[i].rewards, dtype=np.float32) for i in chain], axis=0)
                v_cat = np.concatenate([np.asarray(segments[i].values, dtype=np.float32) for i in chain], axis=0)
                c_cat = np.concatenate([np.asarray(segments[i].combat_ids, dtype=np.int64) for i in chain], axis=0)
                tail = segments[chain[-1]]
                adv_cat, ret_cat = compute_macro_micro_gae(
                    r_cat,
                    v_cat,
                    c_cat,
                    n_seats=tail.n_seats,
                    terminated=tail.terminated,
                    gamma=gamma,
                    lam_micro=lam_micro,
                    lam_macro=lam_macro,
                    bootstrap_value=tail.bootstrap_value,
                    use_seat_trace_decay=use_seat_trace_decay,
                )
                off = 0
                for si in chain:
                    L = len(segments[si].rewards)
                    out[si] = (adv_cat[off : off + L].copy(), ret_cat[off : off + L].copy())
                    off += L

    return [x for x in out if x is not None]


def subsample_confident_items(
    items: Sequence[Any],
    *,
    tau: float = 0.0,
    keep: float = 1.0,
    exempt_kinds: Sequence[int] | frozenset[int] = (1, 5, 6, 7, 8),
    unbiased_mode: str = "ipw",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """SpireNet-style confident-decision subsampling with unbiased Horvitz-Thompson IPW correction.

    Drops a fraction `(1 - keep)` of high-confidence decisions (`p >= tau`) while NEVER dropping:
      1. Strategic decision kinds (`exempt_kinds`, default `{1:MAP, 5:CARD_REWARD, 6:EVENT, 7:SHOP, 8:REST}`).
      2. Multiplayer new decisions / actions:
         - Vote screens (`mp_exclusive_decision` or `is_vote_explore`)
         - Any step offering a non-WAIT multiplayer-exclusive action (MEND, MultiplayerOnly card, ally-targeted card/potion)
         - WAIT-chosen steps (`has_wait and action == n_actions`)

    Unbiasedness modes:
      - `"ipw"` (default): `drop_eligible = (~exempt) & (exp(logp_old) >= tau)`. Kept drop-eligible rows
        get importance weight `1.0 / keep`, all other rows get `1.0`. Exact Horvitz-Thompson expectation:
        `E[1[kept_i] * w_i * g_i] = g_i` for BOTH policy gradient and value losses!
      - `"state_only"`: `drop_eligible = (~state_exempt) & (beh_max_prob >= tau)` (depends ONLY on state
        distribution, never on the sampled action), with `w_i = 1.0 / keep` on kept drop-eligible rows.
      - `"none"`: subsamples with unit weights `1.0` (biased ablation only).

    Returns `(kept_indices [K] int64, sample_weights [K] float32, stats_dict)`.
    """
    n = len(items)
    if n == 0 or float(tau) <= 0.0 or float(keep) >= 1.0 - 1e-7:
        return (
            np.arange(n, dtype=np.int64),
            np.ones(n, dtype=np.float32),
            {
                "enabled": False,
                "n_total": n,
                "n_kept": n,
                "n_confident": 0,
                "n_exempt": 0,
                "n_drop_eligible": 0,
                "n_dropped": 0,
                "conf_frac": 0.0,
                "kept_frac": 1.0,
            },
        )
    if float(keep) <= 0.0 or float(keep) > 1.0:
        raise ValueError(f"confident_keep must be in (0, 1], got {keep}")
    if unbiased_mode not in ("ipw", "state_only", "none"):
        raise ValueError(f"Unknown unbiased_mode={unbiased_mode!r}; expected 'ipw', 'state_only', or 'none'")

    ex_set = frozenset(int(k) for k in exempt_kinds)
    rng_eff = rng if rng is not None else np.random.default_rng(0)

    is_conf = np.zeros(n, dtype=np.bool_)
    is_exempt = np.zeros(n, dtype=np.bool_)
    tau_f = float(tau)
    keep_f = float(keep)

    for i, it in enumerate(items):
        fk = int(getattr(it, "frame_kind", -1))
        mp_dec = bool(getattr(it, "mp_exclusive_decision", False)) or bool(getattr(it, "is_vote_explore", False))
        na = int(getattr(it, "n_actions", 0))
        mp_mask = getattr(it, "mp_exclusive_action_mask", None)
        has_mp_nonwait = False
        if mp_mask is not None and na > 0:
            has_mp_nonwait = bool(np.asarray(mp_mask[:na], dtype=np.bool_).any())
        chose_wait = bool(getattr(it, "has_wait", False)) and int(getattr(it, "action", -1)) == na

        if unbiased_mode == "state_only":
            exempt_i = (fk in ex_set) or mp_dec or has_mp_nonwait
            p_i = float(getattr(it, "beh_max_prob", math.exp(float(getattr(it, "logp_old", -100.0)))))
        else:
            exempt_i = (fk in ex_set) or mp_dec or has_mp_nonwait or chose_wait
            p_i = math.exp(max(-80.0, min(0.0, float(getattr(it, "logp_old", -100.0)))))

        is_exempt[i] = exempt_i
        is_conf[i] = p_i >= tau_f

    drop_eligible = is_conf & (~is_exempt)
    draws = rng_eff.random(n)
    kept_mask = (~drop_eligible) | (draws < keep_f)
    kept_idx = np.flatnonzero(kept_mask).astype(np.int64)
    if unbiased_mode in ("ipw", "state_only"):
        inv_keep = np.float32(1.0 / keep_f)
        weights = np.where(drop_eligible[kept_idx], inv_keep, np.float32(1.0)).astype(np.float32)
    else:
        weights = np.ones(len(kept_idx), dtype=np.float32)

    n_kept = int(len(kept_idx))
    n_conf = int(is_conf.sum())
    n_ex = int(is_exempt.sum())
    n_elig = int(drop_eligible.sum())
    stats = {
        "enabled": True,
        "n_total": n,
        "n_kept": n_kept,
        "n_confident": n_conf,
        "n_exempt": n_ex,
        "n_drop_eligible": n_elig,
        "n_dropped": n - n_kept,
        "conf_frac": round(n_conf / max(1, n), 4),
        "kept_frac": round(n_kept / max(1, n), 4),
    }
    return kept_idx, weights, stats


def filter_stale_items(
    items: Sequence[Any],
    *,
    current_update: int,
    max_staleness: int,
) -> tuple[list[Any], int]:
    """Drop transitions older than `max_staleness` updates (`current_update - gen_update > max_staleness`).

    When `max_staleness < 0`, returns all items unchanged (`n_dropped = 0`).
    """
    if int(max_staleness) < 0:
        return list(items), 0
    lim = int(max_staleness)
    cur = int(current_update)
    kept = [it for it in items if max(0, cur - int(getattr(it, "gen_update", cur))) <= lim]
    return kept, len(items) - len(kept)


def compute_mp_gae(
    seats: np.ndarray,
    rewards: np.ndarray,
    values: np.ndarray,
    *,
    gae_mode: str = "global_aec",
    terminated: bool,
    gamma: float = 0.9998,
    lam: float = 0.95,
    bootstrap_value: float = 0.0,
    bootstrap_values_by_seat: Mapping[int, float] | None = None,
    combat_ids: np.ndarray | None = None,
    n_seats: int = 1,
    lam_macro: float | None = None,
    use_seat_trace_decay: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch between `global_aec`, `per_seat`, and SpireNet `macro_micro` GAE."""
    if gae_mode == "per_seat":
        return compute_per_seat_gae(
            seats,
            rewards,
            values,
            terminated=terminated,
            gamma=gamma,
            lam=lam,
            bootstrap_value=bootstrap_value,
            bootstrap_values_by_seat=bootstrap_values_by_seat,
        )
    if gae_mode == "global_aec":
        return compute_global_aec_gae(
            rewards,
            values,
            terminated=terminated,
            gamma=gamma,
            lam=lam,
            bootstrap_value=bootstrap_value,
        )
    if gae_mode == "macro_micro":
        c_arr = (
            np.asarray(combat_ids, dtype=np.int64)
            if combat_ids is not None
            else np.full(len(rewards), -1, dtype=np.int64)
        )
        return compute_macro_micro_gae(
            rewards,
            values,
            c_arr,
            n_seats=int(n_seats),
            terminated=terminated,
            gamma=gamma,
            lam_micro=lam,
            lam_macro=(float(lam) if lam_macro is None else float(lam_macro)),
            bootstrap_value=bootstrap_value,
            use_seat_trace_decay=use_seat_trace_decay,
        )
    raise ValueError(f"Unknown gae_mode={gae_mode!r}; expected 'per_seat', 'global_aec', or 'macro_micro'")


# --------------------------------------------------------------------------- Multi-Seat Rollout Collector


def _batch_to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _query_teacher_logits_single(
    teacher_fn: Callable[..., np.ndarray] | None,
    char_name: str,
    frame: Frame,
    sample: Sample,
    *,
    acting_seat: int = 0,
    frame_is_ego: bool = False,
) -> np.ndarray | None:
    if teacher_fn is None:
        return None
    try:
        return np.asarray(
            teacher_fn(char_name, frame, sample, acting_seat=acting_seat, frame_is_ego=frame_is_ego),
            dtype=np.float32,
        )
    except TypeError:
        # Backward compatibility with simple 3-arg callables (char_name, frame, sample)
        return np.asarray(teacher_fn(char_name, frame, sample), dtype=np.float32)


def is_clean_aux_cfg(cfg: AuxScheduleConfig) -> bool:
    """Return True iff `cfg` disables all auxiliary seat perturbations (`p_current == 1.0`)."""
    return (
        float(cfg.p_eps_random) == 0.0
        and float(cfg.p_suboptimal) == 0.0
        and float(cfg.p_old_ckpt) == 0.0
        and float(getattr(cfg, "p_biased", 0.0)) == 0.0
        and float(getattr(cfg, "p_impatient", 0.0)) == 0.0
    )


def make_aux_schedule_config(
    *,
    enabled: bool = False,
    p_current: float = 0.40,
    p_eps_random: float = 0.30,
    p_suboptimal: float = 0.15,
    p_old_ckpt: float = 0.15,
    p_biased: float = 0.0,
    p_impatient: float = 0.0,
    eps_choices: Sequence[float] = (0.05, 0.10, 0.20),
    suboptimal_temp: float = 2.0,
    suboptimal_rank23_prob: float = 0.50,
    biased_logit_delta: float = 1.5,
    naht_random_k: bool = False,
) -> AuxScheduleConfig:
    """Build a rollout-layer `AuxScheduleConfig` (single source of truth; default OFF).

    When `enabled=False` (default), returns `CLEAN_AUX_CFG` (`p_current=1.0`, no perturbation).
    When `enabled=True`, defaults to design doc §3.4's 40/30/15/15 split with configurable ratios
    plus optional zero-cost biased styles (`p_biased`, `p_impatient`) and NAHT random-k clean seat count (`naht_random_k`).
    """
    if not enabled:
        return CLEAN_AUX_CFG
    return AuxScheduleConfig(
        p_current=float(p_current),
        p_eps_random=float(p_eps_random),
        p_suboptimal=float(p_suboptimal),
        p_old_ckpt=float(p_old_ckpt),
        p_biased=float(p_biased),
        p_impatient=float(p_impatient),
        eps_choices=tuple(float(e) for e in eps_choices),
        suboptimal_temp=float(suboptimal_temp),
        suboptimal_rank23_prob=float(suboptimal_rank23_prob),
        biased_logit_delta=float(biased_logit_delta),
        naht_random_k=bool(naht_random_k),
    )


def assert_no_double_helper(env: Any, aux_cfg: AuxScheduleConfig) -> None:
    """Prevent dual-layer helper AI perturbation between `MpEnvConfig.helper` and rollout `aux_cfg`."""
    if is_clean_aux_cfg(aux_cfg):
        return
    inner = getattr(env, "env", env)
    inner_cfg = getattr(inner, "cfg", None)
    helper_cfg = getattr(inner_cfg, "helper", None)
    if helper_cfg is not None and bool(getattr(helper_cfg, "enabled", False)):
        raise ValueError(
            "Dual-layer helper AI conflict: MpEnvConfig.helper.enabled=True while rollout aux_cfg is active. "
            "Keep MpEnvConfig.helper=HelperAiConfig(enabled=False) and configure helper AI only via AuxScheduleConfig."
        )


def apply_wait_logit_bias(
    student: MultiSeatSpireStudent,
    wait_logit_bias: float = -2.0,
    *,
    only_if_zero: bool = True,
) -> bool:
    """Initialize `student.wait_logit_bias` (default `-2.0`) when WAIT is enabled.

    When `only_if_zero=True` (default), preserves an already-trained non-zero bias on resume.
    Returns True if `wait_logit_bias` was written, False if skipped.
    """
    src = getattr(student, "_orig_mod", student)
    if not hasattr(src, "wait_logit_bias"):
        return False
    with torch.no_grad():
        cur = float(src.wait_logit_bias.detach().float().item())
        if only_if_zero and abs(cur) > 1e-6:
            return False
        src.wait_logit_bias.fill_(float(wait_logit_bias))
        return True


@torch.inference_mode()
def calibrate_wait_logit_bias(
    student: MultiSeatSpireStudent,
    samples: Sequence[Sample],
    extras_list: Sequence[SingleSeatExtras],
    tokenizer: Tokenizer,
    *,
    target_prob: float = 0.025,
    fallback_bias: float = -4.0,
    min_bias: float = -10.0,
    max_bias: float = 2.0,
    policy_temp: float = 1.0,
    device: torch.device | str = "cpu",
    bf16: bool = False,
    use_packed: bool = True,
    batch_size: int = 64,
    calib_stat: str = "mean",
) -> tuple[float, dict[str, Any]]:
    """Auto-calibrate `wait_logit_bias` on frozen `pi_0` so median `p(WAIT) ~= target_prob` (Audit §4.3).

    For each combat sample where `wait_legal is True` and at least 1 SpireHost action is legal:
      With `wait_logit_bias = 0`:
        `p(WAIT | bias=b) = exp((z_wait0 + b) / T) / (exp((z_wait0 + b) / T) + sum_a exp(z_a / T))`
      Solving `p(WAIT | bias=b_i) = p*` yields:
        `b_i = T * logsumexp(z_sh_i / T) - z_wait0_i + T * log(p* / (1 - p*))`
    Takes `median(b_i)` clipped to `[min_bias, max_bias]`. Falls back to `fallback_bias` (`-4.0`)
    when no valid combat samples with `wait_legal=True` are provided.
    """
    p_star = float(np.clip(float(target_prob), 1e-4, 0.5))
    temp = max(float(policy_temp), 1e-6)
    src = getattr(student, "_orig_mod", student)
    if not getattr(src.mp_cfg, "use_wait_action", False) or not hasattr(src, "wait_logit_bias"):
        return float(fallback_bias), {
            "calibrated": False,
            "reason": "use_wait_action_disabled",
            "n_samples": 0,
            "bias": float(fallback_bias),
        }

    # Filter to valid samples where wait_legal is True and n_actions >= 1
    valid_pairs: list[tuple[Sample, SingleSeatExtras]] = [
        (s, ex)
        for s, ex in zip(samples, extras_list)
        if ex.wait_legal is True and int(s.n_actions) >= 1 and int(ex.n_seats) > 1
    ]
    if not valid_pairs:
        return float(fallback_bias), {
            "calibrated": False,
            "reason": "no_valid_combat_samples",
            "n_samples": 0,
            "bias": float(fallback_bias),
        }

    dev = torch.device(device)
    was_training = student.training
    student.eval()
    prev_bias = float(src.wait_logit_bias.detach().float().item())
    target_logit_gap = temp * math.log(p_star / (1.0 - p_star))

    per_sample_b: list[float] = []
    per_sample_lse_minus_zw0: list[float] = []
    try:
        with torch.no_grad():
            src.wait_logit_bias.fill_(0.0)
        for st in range(0, len(valid_pairs), max(1, int(batch_size))):
            chunk = valid_pairs[st : st + max(1, int(batch_size))]
            sub_s = [p[0] for p in chunk]
            sub_ex = [p[1] for p in chunk]
            batch = _batch_to_device(tokenizer.collate(sub_s, pin_memory=(dev.type == "cuda")), dev)
            a_pad = int(batch["act_mask"].shape[1])
            mp_ex = collate_mp_extras(sub_ex, tokenizer.layout, a_pad, device=dev, force_wait_slot=True)
            if use_packed:
                z, _, _ = forward_mp_student_packed(student, batch, mp_ex, bf16=bf16)
            else:
                z = student.policy(batch, mp_ex, bf16=bf16)
            z_np = z.float().cpu().numpy()
            for bi, (s, ex) in enumerate(chunk):
                n_sh = int(s.n_actions)
                z_sh = z_np[bi, :n_sh]
                z_w0 = float(z_np[bi, a_pad])
                if not np.isfinite(z_w0):
                    continue
                if ex.seat_action_mask is not None:
                    leg = np.asarray(ex.seat_action_mask[:n_sh], dtype=np.bool_) & np.isfinite(z_sh)
                else:
                    leg = np.isfinite(z_sh)
                if not bool(leg.any()):
                    continue
                zt = z_sh[leg] / temp
                zm = float(np.max(zt))
                lse = temp * (zm + math.log(float(np.exp(np.clip(zt - zm, -80.0, 0.0)).sum())))
                gap = lse - z_w0
                per_sample_lse_minus_zw0.append(gap)
                per_sample_b.append(gap + target_logit_gap)
    finally:
        with torch.no_grad():
            src.wait_logit_bias.fill_(prev_bias)
        student.train(was_training)

    if not per_sample_b:
        return float(fallback_bias), {
            "calibrated": False,
            "reason": "all_wait_logits_nonfinite",
            "n_samples": 0,
            "bias": float(fallback_bias),
        }

    b_arr = np.asarray(per_sample_b, dtype=np.float64)
    gap_arr = np.asarray(per_sample_lse_minus_zw0, dtype=np.float64)
    raw_median = float(np.median(b_arr))
    if calib_stat == "mean":
        # Monotonic bisection so mean(p(WAIT)) == target_prob (prevents right-skewed 2.5% median -> ~10% mean jump)
        lo_b = float(min_bias)
        hi_b = float(max_bias)
        for _ in range(40):
            mid = 0.5 * (lo_b + hi_b)
            pm = float(np.mean(1.0 / (1.0 + np.exp(np.clip((gap_arr - mid) / temp, -60.0, 60.0)))))
            if pm < p_star:
                lo_b = mid
            else:
                hi_b = mid
        cal_bias = float(np.clip(0.5 * (lo_b + hi_b), float(min_bias), float(max_bias)))
    else:
        cal_bias = float(np.clip(raw_median, float(min_bias), float(max_bias)))

    # Post-calibration p(WAIT) diagnostics across the calibration batch
    # logit_diff_i = (z_w0 + cal_bias - lse) / temp = (cal_bias - gap_i) / temp
    post_p = 1.0 / (1.0 + np.exp(np.clip((gap_arr - cal_bias) / temp, -60.0, 60.0)))
    return cal_bias, {
        "calibrated": True,
        "calib_stat": str(calib_stat),
        "n_samples": int(len(per_sample_b)),
        "target_prob": p_star,
        "policy_temp": temp,
        "raw_median_bias": raw_median,
        "bias": cal_bias,
        "post_p_wait_median": float(np.median(post_p)),
        "post_p_wait_mean": float(np.mean(post_p)),
        "post_p_wait_p90": float(np.percentile(post_p, 90)),
    }


def build_mp_legal_mask(
    samples: Sequence[Sample],
    n_sh_list: Sequence[int],
    a_pad: int,
    *,
    wait_legal_list: Sequence[bool] | None = None,
    device: torch.device | str = "cpu",
    pin: bool = False,
) -> Tensor:
    """Build legal + per-seat CycleBan mask `[B, a_pad]` (or `[B, a_pad + 1]` when `wait_legal_list` is set).

    Applies CycleBan slots in `sample.history[-CYCLE_BAN_SLOTS:]` ONLY to SpireHost columns
    `[0..n_sh-1]`; NEVER masks the WAIT column (`a_pad`). Falls back to unbanned `[0..n_sh-1]`
    if every SpireHost action would become masked.
    """
    B = len(samples)
    has_wait = wait_legal_list is not None
    cols = int(a_pad) + (1 if has_wait else 0)
    mask_np = np.zeros((B, cols), dtype=np.bool_)
    for i, (s, n_sh_i) in enumerate(zip(samples, n_sh_list)):
        na = min(int(n_sh_i), int(a_pad))
        if na > 0:
            row = np.ones(na, dtype=np.bool_)
            bans = s.history[-CYCLE_BAN_SLOTS:]
            any_ban = False
            neg_keep = -1
            for b in bans.tolist():
                bi = int(b)
                if bi < 0:
                    keep = -bi - 1
                    if 0 <= keep < na:
                        neg_keep = keep
                elif 1 <= bi <= na:
                    row[bi - 1] = False
                    any_ban = True
            if neg_keep >= 0:
                row[:] = False
                row[neg_keep] = True
                any_ban = True
            if any_ban and not bool(row.any()):
                row[:] = True
            mask_np[i, :na] = row
        if has_wait and wait_legal_list is not None:
            mask_np[i, a_pad] = bool(wait_legal_list[i])
    t = torch.from_numpy(mask_np)
    dev = torch.device(device)
    if pin and dev.type == "cuda":
        t = t.pin_memory()
    return t.to(dev, non_blocking=(dev.type == "cuda"))


def _param_must_stay_fp32(name: str, fp32_heads: bool) -> bool:
    """Tiny output-projection / value / wait-bias params that `ActionHead`/`ValueModule` multiply in fp32."""
    if "head_combat.out" in name or "head_ooc.out" in name:
        return True
    if fp32_heads and ("head_combat" in name or "head_ooc" in name):
        return True
    if ".value." in name or name.startswith("base.value."):
        return True
    if "wait_logit_bias" in name:
        return True
    return False


def _deepcopy_student_as_bf16_cpu(student: MultiSeatSpireStudent) -> MultiSeatSpireStudent:
    """Deep-copy `student` directly onto CPU with parameters cast to `bfloat16` (ZERO GPU fp32 deep copy).

    Buffers retain their original dtype (required by `clean_mech` fp32 index_add lookup tables),
    and tiny fp32 output heads (`head_*.out`, `value`, `wait_logit_bias`) stay fp32 for exact head ops.
    """
    src = getattr(student, "_orig_mod", student)
    fp32_heads = bool(getattr(getattr(src, "base", None), "cfg", None) and src.base.cfg.fp32_heads)
    memo: dict[int, Any] = {}
    for name, p in src.named_parameters():
        if p.is_floating_point():
            dt = torch.float32 if _param_must_stay_fp32(name, fp32_heads) else torch.bfloat16
            t = p.detach().to(device="cpu", dtype=dt).clone()
        else:
            t = p.detach().to(device="cpu").clone()
        memo[id(p)] = nn.Parameter(t, requires_grad=False)
    for _name, buf in src.named_buffers():
        memo[id(buf)] = buf.detach().to(device="cpu").clone()
    snap: MultiSeatSpireStudent = copy.deepcopy(src, memo)
    snap.eval()
    if hasattr(snap, "base") and hasattr(snap.base, "_eval_static_cache"):
        snap.base._eval_static_cache = None
    return snap


def _extract_bf16_cpu_state_dict(student: MultiSeatSpireStudent) -> dict[str, Tensor]:
    """Extract a compact CPU state_dict with bf16 weights directly from `student` (ZERO GPU fp32 copy)."""
    src = getattr(student, "_orig_mod", student)
    fp32_heads = bool(getattr(getattr(src, "base", None), "cfg", None) and src.base.cfg.fp32_heads)
    param_names = {k.removeprefix("_orig_mod.") for k, _ in src.named_parameters()}
    sd: dict[str, Tensor] = {}
    for k, v in src.state_dict().items():
        kc = k.removeprefix("_orig_mod.")
        if kc in param_names and v.is_floating_point() and not _param_must_stay_fp32(kc, fp32_heads):
            sd[kc] = v.detach().to(device="cpu", dtype=torch.bfloat16).clone()
        else:
            sd[kc] = v.detach().to(device="cpu").clone()
    return sd


def _load_bf16_state_dict_into_shell(shell: MultiSeatSpireStudent, sd_raw: Mapping[str, Tensor]) -> None:
    """Load a bf16/fp32 state_dict into a pre-cast bf16 eval shell preserving each slot's target dtype.

    Tolerates legacy `comm_int_proj.*` keys (ignored) and newly added zero-init M2 layers (kept at 0)
    while strictly requiring all `base.*` weights to be present.
    """
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in sd_raw.items()}
    target_sd = shell.state_dict()
    aligned: dict[str, Tensor] = {}
    missing_base: list[str] = []
    for k, dst in target_sd.items():
        if k in cleaned:
            src_t = cleaned[k]
            if dst.is_floating_point() and src_t.dtype != dst.dtype:
                aligned[k] = src_t.to(device=dst.device, dtype=dst.dtype)
            else:
                aligned[k] = src_t.to(device=dst.device)
        elif k.startswith("base."):
            missing_base.append(k)
        else:
            aligned[k] = torch.zeros_like(dst)
    if missing_base:
        raise KeyError(f"Missing base.* keys when loading old ckpt into shell: {missing_base[:5]}")
    shell.load_state_dict(aligned, strict=True)
    if hasattr(shell, "base") and hasattr(shell.base, "_eval_static_cache"):
        shell.base._eval_static_cache = None


class OldCkptPool:
    """Disk-backed bounded FIFO old-checkpoint teammate pool with bf16 batched inference.

    Implements `OldCkptPoolProtocol` (`M2_INTERFACES.md` §3.5):
      - NEVER allocates an fp32 deep copy on GPU: snapshots are copied directly to CPU in
        `bfloat16`, atomically saved to `pool_dir`, and kept in `bfloat16` for eval inference.
      - Supports disk persistence & full resume (`state_dict()` / `load_state_dict()`).
      - Supports batched bf16 inference per checkpoint (`infer_logits`) and grouped multi-ckpt
        batch inference (`infer_batch_grouped`) for `MpEnvPool` / `MpPPOEnvPool` / `mp_rollout`.
      - Optional `keep_on_device=False` stores only bf16 CPU state_dicts plus ONE shared bf16
        eval model on `device` for minimal VRAM usage.
    """

    FORMAT = "mp_old_ckpt_bf16/1"

    def __init__(
        self,
        pool_dir: Path | str | None = None,
        *,
        max_size: int = 4,
        device: torch.device | str = "cpu",
        bf16_mem: bool = True,
        keep_on_device: bool = True,
    ) -> None:
        self.pool_dir: Path | None = Path(pool_dir) if pool_dir is not None else None
        self.max_size = max(1, int(max_size))
        self.device = torch.device(device)
        # Always store compact bf16 weights (NEVER fp32 GPU deep copy); accept `bf16_mem` for protocol parity.
        self.bf16_mem = True
        self._requested_bf16_mem = bool(bf16_mem)
        self.keep_on_device = bool(keep_on_device)
        self._paths: deque[Path | None] = deque(maxlen=self.max_size)
        self._meta: deque[dict[str, Any]] = deque(maxlen=self.max_size)
        self._models: deque[MultiSeatSpireStudent] = deque(maxlen=self.max_size)
        self._cpu_sds: deque[dict[str, Tensor]] = deque(maxlen=self.max_size)
        self._shared_eval_model: MultiSeatSpireStudent | None = None
        self._shared_loaded_idx: int = -1
        self._counter = 0

    def __len__(self) -> int:
        return len(self._models) if self.keep_on_device else len(self._cpu_sds)

    def _evict_oldest_file_if_full(self) -> None:
        if len(self._paths) == self.max_size:
            evicted = self._paths[0]
            if evicted is not None:
                try:
                    if evicted.is_file():
                        evicted.unlink()
                except OSError:
                    pass

    def add_snapshot(
        self,
        student: MultiSeatSpireStudent,
        *,
        step: int = 0,
        urows: int = 0,
    ) -> Path | None:
        """Save a compact bf16 snapshot to disk (if `pool_dir` set) and register an eval handle."""
        self._counter += 1
        sd_cpu = _extract_bf16_cpu_state_dict(student)
        out_path: Path | None = None
        if self.pool_dir is not None:
            self.pool_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.pool_dir / f"old_snap_{self._counter:04d}_s{int(step)}.pt"
            tmp = out_path.with_suffix(".pt.tmp")
            payload = {
                "format": self.FORMAT,
                "step": int(step),
                "urows": int(urows),
                "created_at": time.time(),
                "state_dict": sd_cpu,
            }
            torch.save(payload, str(tmp))
            os.replace(tmp, out_path)

        self._evict_oldest_file_if_full()
        self._paths.append(out_path)
        self._meta.append({"step": int(step), "urows": int(urows), "path": str(out_path) if out_path else None})

        if self.keep_on_device:
            snap = _deepcopy_student_as_bf16_cpu(student)
            if self.device.type != "cpu":
                snap = snap.to(device=self.device)
            self._models.append(snap)
        else:
            if self._shared_eval_model is None:
                shell = _deepcopy_student_as_bf16_cpu(student)
                if self.device.type != "cpu":
                    shell = shell.to(device=self.device)
                self._shared_eval_model = shell
            self._cpu_sds.append(sd_cpu)
            self._shared_loaded_idx = -1
        return out_path

    def _get_eval_model(self, pool_idx: int) -> MultiSeatSpireStudent:
        n = len(self)
        if n == 0:
            raise RuntimeError("OldCkptPool is empty; call add_snapshot() or load_state_dict() first")
        idx = int(pool_idx) % n
        if self.keep_on_device:
            return self._models[idx]
        assert self._shared_eval_model is not None
        if self._shared_loaded_idx != idx:
            _load_bf16_state_dict_into_shell(self._shared_eval_model, self._cpu_sds[idx])
            self._shared_loaded_idx = idx
        return self._shared_eval_model

    @torch.inference_mode()
    def infer_logits(
        self,
        pool_idx: int,
        seat_batch: Mapping[str, Tensor],
        mp_extras: MultiSeatExtras,
        *,
        bf16: bool = True,
        use_packed: bool = True,
    ) -> Tensor:
        """Run bf16 batched policy inference on snapshot `pool_idx`; returns fp32 logits `[B_sub, A_tot]`."""
        net = self._get_eval_model(pool_idx)
        dev = self.device
        batch_dev = {
            k: (v.to(dev, non_blocking=(dev.type == "cuda")) if (torch.is_tensor(v) and v.device != dev) else v)
            for k, v in seat_batch.items()
        }
        ex_dev = mp_extras.to(dev) if mp_extras.acting_seat.device != dev else mp_extras
        # Weights are stored in bf16 -> always run with bf16 autocast (safe & fast on both CPU and CUDA)
        use_amp = True
        if use_packed:
            z, _, _ = forward_mp_student_packed(net, batch_dev, ex_dev, bf16=use_amp)
            return z.float()
        return net.policy(batch_dev, ex_dev, bf16=use_amp).float()

    @torch.inference_mode()
    def infer_batch_grouped(
        self,
        samples: Sequence[Sample],
        extras_list: Sequence[SingleSeatExtras],
        row_pool_pairs: Sequence[tuple[int, int]],
        tokenizer: Tokenizer,
        *,
        force_wait_slot: bool = False,
        bf16: bool = True,
        use_packed: bool = True,
    ) -> dict[int, np.ndarray]:
        """Group `(row_idx, pool_idx)` pairs by checkpoint and run ONE bf16 batched forward per checkpoint.

        Returns `{row_idx: fp32_logits_1d}` aligned to `[0..n_sh-1]` (plus WAIT at `n_sh` if `force_wait_slot`).
        """
        if not row_pool_pairs or len(self) == 0:
            return {}
        by_pool: dict[int, list[int]] = {}
        n_pool = len(self)
        for row_idx, pool_idx in row_pool_pairs:
            by_pool.setdefault(int(pool_idx) % n_pool, []).append(int(row_idx))

        out: dict[int, np.ndarray] = {}
        use_cuda = self.device.type == "cuda"
        for pool_idx, r_idxs in by_pool.items():
            sub_samples = [samples[r] for r in r_idxs]
            sub_extras = [extras_list[r] for r in r_idxs]
            sub_batch = _batch_to_device(tokenizer.collate(sub_samples, pin_memory=use_cuda), self.device)
            a_pad = int(sub_batch["act_mask"].shape[1])
            sub_mp_ex = collate_mp_extras(
                sub_extras, tokenizer.layout, a_pad, device=self.device, force_wait_slot=force_wait_slot
            )
            z_gpu = self.infer_logits(pool_idx, sub_batch, sub_mp_ex, bf16=bf16, use_packed=use_packed)
            z_cpu = z_gpu.float().cpu().numpy()
            for bi, orig_r in enumerate(r_idxs):
                n_sh = int(samples[orig_r].n_actions)
                if force_wait_slot:
                    out[orig_r] = np.concatenate([z_cpu[bi, :n_sh], z_cpu[bi, a_pad : a_pad + 1]]).astype(np.float32)
                else:
                    out[orig_r] = np.ascontiguousarray(z_cpu[bi, :n_sh], dtype=np.float32)
        return out

    def state_dict(self) -> dict[str, Any]:
        """Return serializable metadata (ordered disk paths + max_size + counter) for resume."""
        return {
            "format": self.FORMAT,
            "max_size": int(self.max_size),
            "counter": int(self._counter),
            "pool_dir": str(self.pool_dir) if self.pool_dir is not None else None,
            "keep_on_device": bool(self.keep_on_device),
            "paths": [str(p) for p in self._paths if p is not None],
            "meta": list(self._meta),
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        student_template: MultiSeatSpireStudent,
        device: torch.device | str = "cpu",
    ) -> None:
        """Reload compact bf16 snapshots from disk on resume (ZERO GPU fp32 copy)."""
        self.device = torch.device(device)
        self.max_size = max(1, int(state.get("max_size", self.max_size)))
        self._counter = int(state.get("counter", 0))
        if state.get("pool_dir") is not None and self.pool_dir is None:
            self.pool_dir = Path(str(state["pool_dir"]))
        self._paths = deque(maxlen=self.max_size)
        self._meta = deque(maxlen=self.max_size)
        self._models = deque(maxlen=self.max_size)
        self._cpu_sds = deque(maxlen=self.max_size)
        self._shared_eval_model = None
        self._shared_loaded_idx = -1

        meta_in = list(state.get("meta", []))
        for idx, p_str in enumerate(state.get("paths", [])):
            p = Path(p_str)
            if not p.is_file():
                continue
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            sd_raw = ck["state_dict"] if isinstance(ck, Mapping) and "state_dict" in ck else ck
            self._paths.append(p)
            m = (
                dict(meta_in[idx])
                if idx < len(meta_in)
                else {"step": int(ck.get("step", 0)), "urows": int(ck.get("urows", 0)), "path": str(p)}
            )
            self._meta.append(m)
            if self.keep_on_device:
                snap = _deepcopy_student_as_bf16_cpu(student_template)
                _load_bf16_state_dict_into_shell(snap, sd_raw)
                if self.device.type != "cpu":
                    snap = snap.to(device=self.device)
                self._models.append(snap)
            else:
                if self._shared_eval_model is None:
                    shell = _deepcopy_student_as_bf16_cpu(student_template)
                    if self.device.type != "cpu":
                        shell = shell.to(device=self.device)
                    self._shared_eval_model = shell
                self._cpu_sds.append({k: v.detach().cpu() for k, v in sd_raw.items()})

    def memory_summary(self) -> dict[str, Any]:
        """Report bf16 vs fp32 parameter footprint across all resident snapshots."""
        bf16_cnt = 0
        fp32_cnt = 0
        bf16_bytes = 0
        fp32_bytes = 0
        if self.keep_on_device:
            for m in self._models:
                for p in m.parameters():
                    if p.dtype == torch.bfloat16:
                        bf16_cnt += p.numel()
                        bf16_bytes += p.numel() * p.element_size()
                    elif p.dtype == torch.float32:
                        fp32_cnt += p.numel()
                        fp32_bytes += p.numel() * p.element_size()
        else:
            for sd in self._cpu_sds:
                for v in sd.values():
                    if v.dtype == torch.bfloat16:
                        bf16_cnt += v.numel()
                        bf16_bytes += v.numel() * v.element_size()
                    elif v.dtype == torch.float32:
                        fp32_cnt += v.numel()
                        fp32_bytes += v.numel() * v.element_size()
        return {
            "n_snapshots": len(self),
            "max_size": self.max_size,
            "device": str(self.device),
            "keep_on_device": self.keep_on_device,
            "bf16_param_count": bf16_cnt,
            "fp32_param_count": fp32_cnt,
            "bf16_param_bytes": bf16_bytes,
            "fp32_param_bytes": fp32_bytes,
            "paths": [str(p) for p in self._paths if p is not None],
        }


FCP_PERMANENT_TIERS: tuple[str, ...] = ("solo_b2", "m1_final", "m2_early", "m2_mid", "m2_late")


def _extract_student_sd_from_ckpt_file(
    ckpt_path: Path | str,
    student_template: MultiSeatSpireStudent,
) -> dict[str, Tensor]:
    """Load a solo B2 or M1/M2 multi-seat `.pt` checkpoint into a compact bf16 CPU state_dict."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ck, Mapping):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}, got {type(ck)}")
    # M1/M2 milestone ckpts (`mp_spire_student/1`) store `state_dict` + `multi_seat_config`, with keys already `base.`-prefixed.
    is_multi_seat = (
        "student_state_dict" in ck
        or "ema_state_dict" in ck
        or "mp_cfg" in ck
        or "multi_seat_config" in ck
        or str(ck.get("format", "")).startswith("mp_")
    )
    if is_multi_seat:
        raw_sd = ck.get("ema_state_dict") or ck.get("student_state_dict") or ck.get("state_dict")
        assert isinstance(raw_sd, Mapping)
        cleaned = {k.removeprefix("_orig_mod."): v for k, v in raw_sd.items()}
    else:
        # Solo SpireToE2EStudent checkpoint -> prefix with `base.` and zero-fill MP adapter layers
        raw_base = ck.get("model") or ck.get("ema") or ck.get("state_dict") or ck
        assert isinstance(raw_base, Mapping)
        cleaned = {f"base.{k.removeprefix('_orig_mod.')}": v for k, v in raw_base.items()}

    src = getattr(student_template, "_orig_mod", student_template)
    fp32_heads = bool(getattr(getattr(src, "base", None), "cfg", None) and src.base.cfg.fp32_heads)
    param_names = {k.removeprefix("_orig_mod.") for k, _ in src.named_parameters()}
    sd_out: dict[str, Tensor] = {}
    for k, dst in src.state_dict().items():
        kc = k.removeprefix("_orig_mod.")
        src_t = cleaned.get(kc)
        if src_t is None:
            if kc.startswith("base."):
                raise KeyError(f"Missing base weight {kc!r} in checkpoint {ckpt_path}")
            # All multi-seat params are zero-initialised by design; the template here may already hold trained values.
            t = torch.zeros_like(dst, device="cpu")
        else:
            t = src_t.detach().to(device="cpu").clone()
        if kc in param_names and t.is_floating_point() and not _param_must_stay_fp32(kc, fp32_heads):
            sd_out[kc] = t.to(dtype=torch.bfloat16)
        else:
            sd_out[kc] = t
    return sd_out


class FCPStratifiedCkptPool(OldCkptPool):
    """FCP Stratified Permanent Teammate Pool + bounded rolling FIFO snapshots (Item #6).

    Permanently retains key skill tiers (NEVER evicted by FIFO `add_snapshot`):
      - `solo_b2`: solo B2 baseline
      - `m1_final`: M1 multi-seat distillation checkpoint
      - `m2_early`, `m2_mid`, `m2_late`: M2 RL early/mid/late milestones

    Indexing across `0 .. len(pool)-1` transparently spans `[permanent_tiers..., rolling_fifo...]`,
    implementing full `OldCkptPoolProtocol` parity (`len`, `infer_logits`, `infer_batch_grouped`,
    `add_snapshot`, `state_dict`, `load_state_dict`).
    """

    FORMAT = "mp_fcp_stratified_bf16/1"

    def __init__(
        self,
        pool_dir: Path | str | None = None,
        *,
        max_size: int = 4,
        device: torch.device | str = "cpu",
        bf16_mem: bool = True,
        keep_on_device: bool = False,
    ) -> None:
        super().__init__(
            pool_dir=pool_dir,
            max_size=max_size,
            device=device,
            bf16_mem=bf16_mem,
            keep_on_device=keep_on_device,
        )
        self._perm_tiers: list[str] = []
        self._perm_paths: list[Path | None] = []
        self._perm_meta: list[dict[str, Any]] = []
        self._perm_models: list[MultiSeatSpireStudent] = []
        self._perm_cpu_sds: list[dict[str, Tensor]] = []

    def __len__(self) -> int:
        return len(self._perm_tiers) + super().__len__()

    @property
    def permanent_tiers(self) -> tuple[str, ...]:
        return tuple(self._perm_tiers)

    def has_tier(self, tier_name: str) -> bool:
        return str(tier_name) in self._perm_tiers

    def add_permanent_ckpt(
        self,
        tier_name: str,
        ckpt_or_student: Path | str | MultiSeatSpireStudent,
        *,
        student_template: MultiSeatSpireStudent | None = None,
        step: int = 0,
        urows: int = 0,
    ) -> Path | None:
        """Register or replace a permanent non-evicted tier (`solo_b2`, `m1_final`, `m2_early/mid/late`)."""
        tier = str(tier_name)
        if isinstance(ckpt_or_student, MultiSeatSpireStudent):
            tmpl = ckpt_or_student
            sd_cpu = _extract_bf16_cpu_state_dict(ckpt_or_student)
            src_label = f"in_memory:{tier}"
        else:
            if student_template is None:
                raise ValueError("student_template is required when loading a permanent tier from a file path")
            tmpl = student_template
            sd_cpu = _extract_student_sd_from_ckpt_file(ckpt_or_student, student_template)
            src_label = str(ckpt_or_student)

        # Untrained-WAIT checkpoints (solo B2, M1) carry wait_logit_bias == 0.0; clamp to -1e4 (finite,
        # bf16/softmax-safe) so they behave as non-WAIT teammates while M2 tiers keep their bias intact.
        wb_t = sd_cpu.get("wait_logit_bias")
        if wb_t is not None and float(wb_t.float().item()) == 0.0:
            sd_cpu["wait_logit_bias"] = torch.full_like(wb_t, -1e4)

        out_path: Path | None = None
        if self.pool_dir is not None:
            self.pool_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.pool_dir / f"fcp_{tier}.pt"
            tmp = out_path.with_suffix(".pt.tmp")
            payload = {
                "format": self.FORMAT,
                "tier": tier,
                "step": int(step),
                "urows": int(urows),
                "source": src_label,
                "created_at": time.time(),
                "state_dict": sd_cpu,
            }
            torch.save(payload, str(tmp))
            os.replace(tmp, out_path)

        meta = {
            "tier": tier,
            "step": int(step),
            "urows": int(urows),
            "source": src_label,
            "path": str(out_path) if out_path else None,
        }

        if self.keep_on_device:
            snap = _deepcopy_student_as_bf16_cpu(tmpl)
            _load_bf16_state_dict_into_shell(snap, sd_cpu)
            if self.device.type != "cpu":
                snap = snap.to(device=self.device)
        else:
            snap = None
            if self._shared_eval_model is None:
                shell = _deepcopy_student_as_bf16_cpu(tmpl)
                if self.device.type != "cpu":
                    shell = shell.to(device=self.device)
                self._shared_eval_model = shell

        if tier in self._perm_tiers:
            idx = self._perm_tiers.index(tier)
            self._perm_paths[idx] = out_path
            self._perm_meta[idx] = meta
            if self.keep_on_device:
                assert snap is not None
                self._perm_models[idx] = snap
            else:
                self._perm_cpu_sds[idx] = sd_cpu
                self._shared_loaded_idx = -1
        else:
            self._perm_tiers.append(tier)
            self._perm_paths.append(out_path)
            self._perm_meta.append(meta)
            if self.keep_on_device:
                assert snap is not None
                self._perm_models.append(snap)
            else:
                self._perm_cpu_sds.append(sd_cpu)
                self._shared_loaded_idx = -1
        return out_path

    def maybe_capture_m2_stage(
        self,
        student: MultiSeatSpireStudent,
        *,
        urows: int,
        step: int,
        milestones_urows: Sequence[int] = (1_000_000, 3_500_000, 6_500_000),
    ) -> list[str]:
        """Capture permanent `m2_early`, `m2_mid`, `m2_late` checkpoints once each when `urows` crosses threshold."""
        stage_names = ("m2_early", "m2_mid", "m2_late")
        captured: list[str] = []
        for tier, thresh in zip(stage_names, milestones_urows):
            if int(thresh) > 0 and int(urows) >= int(thresh) and not self.has_tier(tier):
                self.add_permanent_ckpt(tier, student, step=step, urows=urows)
                captured.append(tier)
        return captured

    def _get_eval_model(self, pool_idx: int) -> MultiSeatSpireStudent:
        n_total = len(self)
        if n_total == 0:
            raise RuntimeError("FCPStratifiedCkptPool is empty")
        idx = int(pool_idx) % n_total
        n_perm = len(self._perm_tiers)
        if idx < n_perm:
            if self.keep_on_device:
                return self._perm_models[idx]
            assert self._shared_eval_model is not None
            if self._shared_loaded_idx != idx:
                _load_bf16_state_dict_into_shell(self._shared_eval_model, self._perm_cpu_sds[idx])
                self._shared_loaded_idx = idx
            return self._shared_eval_model
        roll_idx = idx - n_perm
        if self.keep_on_device:
            return self._models[roll_idx]
        assert self._shared_eval_model is not None
        if self._shared_loaded_idx != idx:
            _load_bf16_state_dict_into_shell(self._shared_eval_model, self._cpu_sds[roll_idx])
            self._shared_loaded_idx = idx
        return self._shared_eval_model

    def state_dict(self) -> dict[str, Any]:
        st = super().state_dict()
        st["format"] = self.FORMAT
        st["permanent_tiers"] = list(self._perm_tiers)
        st["permanent_paths"] = [str(p) if p is not None else None for p in self._perm_paths]
        st["permanent_meta"] = list(self._perm_meta)
        return st

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        student_template: MultiSeatSpireStudent,
        device: torch.device | str = "cpu",
    ) -> None:
        super().load_state_dict(state, student_template=student_template, device=device)
        self._perm_tiers = []
        self._perm_paths = []
        self._perm_meta = []
        self._perm_models = []
        self._perm_cpu_sds = []
        self._shared_loaded_idx = -1

        tiers_in = list(state.get("permanent_tiers", []))
        paths_in = list(state.get("permanent_paths", []))
        meta_in = list(state.get("permanent_meta", []))
        for idx, tier in enumerate(tiers_in):
            p_str = paths_in[idx] if idx < len(paths_in) else None
            if not p_str:
                continue
            p = Path(p_str)
            if not p.is_file():
                continue
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            sd_raw = ck["state_dict"] if isinstance(ck, Mapping) and "state_dict" in ck else ck
            self._perm_tiers.append(str(tier))
            self._perm_paths.append(p)
            m = dict(meta_in[idx]) if idx < len(meta_in) else {"tier": str(tier), "path": str(p)}
            self._perm_meta.append(m)
            if self.keep_on_device:
                snap = _deepcopy_student_as_bf16_cpu(student_template)
                _load_bf16_state_dict_into_shell(snap, sd_raw)
                if self.device.type != "cpu":
                    snap = snap.to(device=self.device)
                self._perm_models.append(snap)
            else:
                if self._shared_eval_model is None:
                    shell = _deepcopy_student_as_bf16_cpu(student_template)
                    if self.device.type != "cpu":
                        shell = shell.to(device=self.device)
                    self._shared_eval_model = shell
                self._perm_cpu_sds.append({k: v.detach().cpu() for k, v in sd_raw.items()})

    def memory_summary(self) -> dict[str, Any]:
        s = super().memory_summary()
        s["permanent_tiers"] = list(self._perm_tiers)
        s["n_permanent"] = len(self._perm_tiers)
        s["n_rolling"] = super().__len__()
        return s


def apply_external_cycle_ban(
    logits: np.ndarray,
    sample_history: np.ndarray,
    n_sh: int,
) -> np.ndarray:
    """Apply SpireHost CycleBan slots in `sample_history[-CYCLE_BAN_SLOTS:]` to `logits[:n_sh]`.

    Never masks the WAIT slot (`logits[n_sh]`, if present) and safely falls back to the
    unmasked logits if every SpireHost action would become `-inf`.
    """
    bans = sample_history[-CYCLE_BAN_SLOTS:]
    masked_sh = np.asarray(logits[:n_sh], dtype=np.float64).copy()
    any_ban = False
    neg_keep = -1
    for b in bans.tolist():
        bi = int(b)
        if bi < 0:
            keep = -bi - 1
            if 0 <= keep < n_sh:
                neg_keep = keep
        elif 1 <= bi <= n_sh:
            masked_sh[bi - 1] = -np.inf
            any_ban = True
    if neg_keep >= 0 and np.isfinite(masked_sh[neg_keep]):
        keep_val = float(masked_sh[neg_keep])
        masked_sh[:] = -np.inf
        masked_sh[neg_keep] = keep_val
        any_ban = True
    if any_ban and bool(np.isfinite(masked_sh).any()):
        out = np.asarray(logits, dtype=np.float64).copy()
        out[:n_sh] = masked_sh
        return out
    return np.asarray(logits, dtype=np.float64)


@torch.no_grad()
def collect_mp_rollouts(
    env: MpEnvProtocol,
    student: MultiSeatSpireStudent,
    tokenizer: Tokenizer,
    *,
    n_episodes: int,
    n_seats_choices: Sequence[int] = (2, 3, 4),
    n_seats_probs: Sequence[float] | None = None,
    char_pool: Sequence[str] = CHARS,
    aux_cfg: AuxScheduleConfig = CLEAN_AUX_CFG,
    comm_on_prob: float = 0.75,
    policy_temp: float = 1.0,
    gamma: float = 0.9998,
    gae_lam: float = 0.95,
    gae_mode: str = "per_seat",
    critic: CentralizedTeamCritic | None = None,
    old_ckpts: OldCkptPool | Sequence[MultiSeatSpireStudent] = (),
    teacher_fn: Callable[..., np.ndarray] | None = None,
    device: torch.device | str = "cpu",
    bf16: bool = False,
    seed: int = 20261207,
    ascension: int = 10,
    flags: int = 15131,
    episode_id_start: int = 0,
    fixed_comm_on: bool | None = None,
    enable_wait: bool = False,
    wait_logit_bias: float | None = -2.0,
    use_cycle_ban: bool = True,
    mask_dominated_potion_discard: bool = False,
    drop_aborted: bool = True,
    catalog: Any | None = None,
) -> MpRolloutBatch:
    """Collect `n_episodes` multi-seat episodes with auxiliary AI replacement, comm mode, and team GAE."""
    assert_no_double_helper(env, aux_cfg)
    if enable_wait:
        if not student.mp_cfg.use_wait_action:
            raise ValueError("enable_wait=True requires student.mp_cfg.use_wait_action=True")
        if wait_logit_bias is not None:
            apply_wait_logit_bias(student, float(wait_logit_bias), only_if_zero=True)

    attack_card_ids, defend_card_ids = resolve_card_combat_style_ids(catalog)

    dev = torch.device(device)
    student_was_training = student.training
    student.eval()
    critic_was_training = critic.training if critic is not None else False
    if critic is not None:
        critic.eval()
    old_is_pool = hasattr(old_ckpts, "infer_logits")
    if not old_is_pool:
        for ock in old_ckpts:
            ock.eval()

    rng = np.random.default_rng(int(seed))
    char_id_map = {ch: int(tokenizer.vocab["character"].index[ch]) for ch in char_pool}
    seat_choices_arr = np.asarray(n_seats_choices, dtype=np.int64)
    if n_seats_probs is not None:
        seat_p_arr = np.asarray(n_seats_probs, dtype=np.float64)
        assert len(seat_p_arr) == len(seat_choices_arr), "n_seats_probs length must match n_seats_choices"
        seat_p_arr = seat_p_arr / max(float(seat_p_arr.sum()), 1e-12)
    else:
        seat_p_arr = None

    all_steps: list[MpStepRecord] = []
    all_episodes: list[MpEpisodeSummary] = []
    n_dropped_episodes = 0

    try:
        for ep_offset in range(n_episodes):
            ep_id = int(episode_id_start) + ep_offset
            if seat_p_arr is not None:
                n_seats = int(rng.choice(seat_choices_arr, p=seat_p_arr))
            else:
                n_seats = int(seat_choices_arr[int(rng.integers(0, len(seat_choices_arr)))])
            ep_char_names = tuple(str(char_pool[int(rng.integers(0, len(char_pool)))]) for _ in range(n_seats))
            ep_char_ids = tuple(char_id_map[c] for c in ep_char_names)
            ep_seed = int(rng.integers(10_000, 10_000_000))

            roles = sample_episode_roles(n_seats, rng, aux_cfg, n_old_ckpts=len(old_ckpts))
            main_seat = next(r.seat for r in roles if r.is_main)
            if fixed_comm_on is not None:
                comm_on = bool(fixed_comm_on) if n_seats > 1 else False
            else:
                comm_on = bool(rng.random() < float(comm_on_prob)) if n_seats > 1 else False

            obs = env.reset(
                seed=ep_seed,
                characters=ep_char_ids,
                ascension=ascension,
                flags=flags,
                comm_enabled=comm_on,
            )
            cycle_bans: list[CycleBan | None] = (
                [
                    CycleBan(
                        tokenizer.vocab,
                        commit_select=False,
                        mode="mask",
                        mask_dominated_potion_discard=bool(mask_dominated_potion_discard),
                    )
                    for _ in range(n_seats)
                ]
                if use_cycle_ban
                else [None] * n_seats
            )
            ep_steps: list[MpStepRecord] = []
            n_wait_ep = 0
            ep_result = "in_progress"
            ep_floor = 1
            ep_win = False
            ep_finished = False
            ep_dropped = False
            step_in_ep = 0

            while obs is not None:
                seat = int(obs.acting_seat)
                role = roles[seat]
                team_frame = obs.team_frame
                seat_frame = obs.seat_frame if obs.seat_frame is not None else team_frame

                # Guard against double rotation when caller passes an already-ego-rotated frame
                if obs.seat_frame_is_ego:
                    ego_act_seat = int(seat_frame.gvals[G.ACTING_SEAT])
                    assert ego_act_seat in (-1, 0), (
                        f"Expected ego_frame G.ACTING_SEAT in (-1, 0), got {ego_act_seat} (double-rotation bug)"
                    )

                # Encode actor perspective & full team state with real spire.tokenize.Tokenizer
                team_sample = tokenizer.encode(team_frame)
                seat_sample = team_sample if (seat_frame is team_frame) else tokenizer.encode(seat_frame)
                cb = cycle_bans[seat]
                if cb is not None:
                    cb.observe(seat_frame, seat_sample)

                eff_comm_on = comm_on if obs.env_comm_enabled is None else bool(obs.env_comm_enabled)
                if n_seats == 1:
                    eff_comm_on = False
                eff_comm_mode = COMM_MODE_SOLO if n_seats == 1 else (COMM_MODE_ON if eff_comm_on else COMM_MODE_OFF)

                use_wait_slot = bool(enable_wait) and (n_seats > 1)
                # When seat_frame is an ego_frame (from mp_env.MultiplayerEnv), acting seat is rotated to 0
                obs_acting_seat = 0 if obs.seat_frame_is_ego else seat
                seat_extras = SingleSeatExtras(
                    acting_seat=obs_acting_seat,
                    n_seats=n_seats,
                    comm_mode=eff_comm_mode,
                    seat_action_mask=np.asarray(obs.seat_action_mask, dtype=np.bool_),
                    wait_legal=(bool(obs.wait_legal) if use_wait_slot else None),
                    comm_options=list(obs.all_seats_private_options) if eff_comm_on else [],
                    waiting_rel_seats=obs.waiting_rel_seats,
                    wait_streak=int(obs.wait_streak),
                    max_wait_streak=int(obs.max_wait_streak),
                )

                # Current policy forward (runs for BOTH main seat AND auxiliary seats)
                seat_batch = _batch_to_device(tokenizer.collate([seat_sample]), dev)
                max_sh_act = int(seat_batch["act_mask"].shape[1])
                mp_ex = collate_mp_extras(
                    [seat_extras], tokenizer.layout, max_sh_act, device=dev, force_wait_slot=use_wait_slot
                )
                s_out = student.forward(seat_batch, mp_ex, bf16=bf16)
                logits_full = s_out.logits[0].float().cpu().numpy()
                n_sh = int(seat_frame.n_actions)
                if use_wait_slot:
                    # Slice real SpireHost actions [0..n_sh-1] + WAIT column [max_sh_act]
                    cur_logits = np.concatenate([logits_full[:n_sh], logits_full[max_sh_act : max_sh_act + 1]])
                else:
                    cur_logits = logits_full[:n_sh]

                # Apply per-seat external CycleBan mask (never bans WAIT column)
                if cb is not None and n_sh > 0:
                    cur_logits = apply_external_cycle_ban(cur_logits, seat_sample.history, n_sh)

                # Optional old checkpoint forward for AUX_OLD_CKPT seats (supports OldCkptPool bf16 & legacy list)
                old_logits: np.ndarray | None = None
                if role.aux_type == AUX_OLD_CKPT and 0 <= role.old_ckpt_idx < len(old_ckpts):
                    if old_is_pool:
                        old_raw = (
                            old_ckpts.infer_logits(  # type: ignore[union-attr]
                                role.old_ckpt_idx, seat_batch, mp_ex, bf16=True, use_packed=False
                            )[0]
                            .float()
                            .cpu()
                            .numpy()
                        )
                    else:
                        old_net = old_ckpts[role.old_ckpt_idx]  # type: ignore[index]
                        old_raw = old_net.policy(seat_batch, mp_ex, bf16=bf16)[0].float().cpu().numpy()
                    if use_wait_slot:
                        old_logits = np.concatenate([old_raw[:n_sh], old_raw[max_sh_act : max_sh_act + 1]])
                    else:
                        old_logits = old_raw[:n_sh]
                    if cb is not None and n_sh > 0:
                        old_logits = apply_external_cycle_ban(old_logits, seat_sample.history, n_sh)

                # Centralized critic forward on full-team state (ViewMode.TEAM + ALL seats' private options,
                # ALWAYS populated via critic_private_screens() regardless of comm_enabled per M2_INTERFACES §3.1)
                critic_priv_opts = (
                    list(obs.critic_private_options)
                    if obs.critic_private_options is not None
                    else list(obs.all_seats_private_options)
                )
                if critic is not None:
                    team_batch = _batch_to_device(tokenizer.collate([team_sample]), dev)
                    c_ex = collate_team_critic_extras(
                        [n_seats], [critic_priv_opts], tokenizer.layout, device=dev
                    )
                    v_old = float(critic.forward(team_batch, c_ex, bf16=bf16).value[0].item())
                else:
                    v_old = float(s_out.value[0].item())

                # Select action according to main/aux role
                atk_mask: np.ndarray | None = None
                def_mask: np.ndarray | None = None
                if role.aux_type in AUX_BIASED_TYPES:
                    atk_mask, def_mask = build_biased_action_masks(
                        seat_frame,
                        attack_card_ids,
                        defend_card_ids,
                        seat_action_mask=obs.seat_action_mask,
                    )
                chosen_act, logp_old, is_replaced = select_action_with_aux(
                    cur_logits,
                    role,
                    rng,
                    aux_cfg=aux_cfg,
                    old_logits=old_logits,
                    policy_temp=policy_temp,
                    wait_col_idx=(n_sh if use_wait_slot else None),
                    attack_act_mask=atk_mask,
                    defend_act_mask=def_mask,
                )
                n_legal = int(np.isfinite(cur_logits).sum())

                # Multiplayer-exclusive detection for M1
                if obs.mp_exclusive_decision is not None and obs.mp_exclusive_action_mask is not None:
                    mp_excl_dec = bool(obs.mp_exclusive_decision)
                    if use_wait_slot:
                        mp_excl_mask = np.concatenate(
                            [np.asarray(obs.mp_exclusive_action_mask[:n_sh], dtype=np.bool_), np.array([True], dtype=np.bool_)]
                        )
                    else:
                        mp_excl_mask = np.asarray(obs.mp_exclusive_action_mask[:n_sh], dtype=np.bool_)
                else:
                    mp_excl_dec, raw_excl = detect_mp_exclusive(
                        seat_frame,
                        obs_acting_seat,
                        bool(obs.wait_legal) and use_wait_slot,
                        seat_action_mask=obs.seat_action_mask,
                        vocab=tokenizer.vocab,
                        catalog=catalog,
                    )
                    if use_wait_slot:
                        mp_excl_mask = np.zeros(n_sh + 1, dtype=np.bool_)
                        mp_excl_mask[:n_sh] = raw_excl[:n_sh]
                        mp_excl_mask[n_sh] = True  # WAIT slot is always excluded from teacher JSD
                    else:
                        mp_excl_mask = raw_excl[:n_sh]

                # Optional teacher logits (M1): pass ego_frame when available (matching eval_mp_zeroshot.py),
                # otherwise pass team_frame with acting_seat so SpireNetTeacherBank canonicalizes viewer -> 0.
                t_frame = seat_frame if obs.seat_frame_is_ego else team_frame
                t_sample = seat_sample if obs.seat_frame_is_ego else team_sample
                t_logits = _query_teacher_logits_single(
                    teacher_fn,
                    obs.character_names[seat],
                    t_frame,
                    t_sample,
                    acting_seat=0 if obs.seat_frame_is_ego else seat,
                    frame_is_ego=bool(obs.seat_frame_is_ego),
                )

                # Step environment (translate WAIT index `n_sh` -> `WAIT_ACTION`)
                is_wait_chosen = use_wait_slot and (chosen_act == n_sh)
                env_act = WAIT_ACTION if is_wait_chosen else int(chosen_act)
                # Record real actions into per-seat CycleBan (NEVER pollute CycleBan with WAIT!)
                if cb is not None and cb.observed is not None:
                    if is_wait_chosen or int(chosen_act) in cb.active_bans:
                        cb.observed = None
                    else:
                        cb.record(seat_frame, int(chosen_act))

                next_obs, team_reward, terminated, truncated, info = env.step(env_act)
                if info.get("wait_applied", False) or is_wait_chosen:
                    n_wait_ep += 1

                is_ooc = bool(info.get("is_ooc", not bool(int(team_frame.gvals[G.IN_COMBAT]))))
                vote_explore = is_vote_explore_frame(team_frame)
                ep_steps.append(
                    MpStepRecord(
                        episode_id=ep_id,
                        step_in_ep=step_in_ep,
                        seat=seat,
                        n_seats=n_seats,
                        character=obs.character_names[seat],
                        is_main_seat=role.is_main,
                        is_replaced=is_replaced,
                        comm_on=eff_comm_on,
                        aux_type=role.aux_type,
                        aux_eps=role.eps,
                        seat_sample=seat_sample,
                        seat_extras=seat_extras,
                        team_sample=team_sample,
                        team_priv_opts=critic_priv_opts,
                        action=int(chosen_act),
                        logp_old=float(logp_old),
                        value_old=float(v_old),
                        reward=float(team_reward),
                        done=bool(terminated),
                        truncated=bool(truncated),
                        is_ooc=is_ooc,
                        n_legal=n_legal,
                        mp_exclusive_decision=mp_excl_dec,
                        mp_exclusive_action_mask=mp_excl_mask,
                        is_vote_explore=vote_explore,
                        ego_to_raw_actions=obs.ego_to_raw_actions,
                        teacher_logits=t_logits,
                    )
                )
                step_in_ep += 1
                ep_result = str(info.get("result", ep_result))
                ep_floor = int(info.get("total_floor", ep_floor))
                if bool(info.get("dropped", False)) or ep_result in ("aborted", "overflow", "error"):
                    ep_dropped = True

                if terminated or truncated or next_obs is None:
                    ep_win = (ep_result == "win") and (not ep_dropped)
                    ep_finished = bool(terminated) and (not ep_dropped)
                    break
                obs = next_obs

            # Drop ABORTED / OVERFLOW / ERROR episodes completely (spire.rewards contract)
            if drop_aborted and ep_dropped:
                n_dropped_episodes += 1
                continue

            # Compute per-seat MAPPO GAE over the completed episode (replaced steps remain in value chain!)
            if ep_steps:
                seats_arr = np.asarray([s.seat for s in ep_steps], dtype=np.int64)
                rewards_arr = np.asarray([s.reward for s in ep_steps], dtype=np.float32)
                values_arr = np.asarray([s.value_old for s in ep_steps], dtype=np.float32)
                # Bootstrap last state value if truncated (not terminated); 0.0 on true terminal
                boot_v = 0.0 if ep_finished else float(values_arr[-1])
                adv_arr, ret_arr = compute_mp_gae(
                    seats_arr,
                    rewards_arr,
                    values_arr,
                    gae_mode=gae_mode,
                    terminated=ep_finished,
                    gamma=gamma,
                    lam=gae_lam,
                    bootstrap_value=boot_v,
                )
                for i, s in enumerate(ep_steps):
                    s.advantage = float(adv_arr[i])
                    s.ret = float(ret_arr[i])
                    s.win = 1.0 if ep_win else 0.0
                    s.win_mask = ep_finished

                all_steps.extend(ep_steps)
                all_episodes.append(
                    MpEpisodeSummary(
                        episode_id=ep_id,
                        n_seats=n_seats,
                        characters=ep_char_names,
                        main_seat=main_seat,
                        comm_on=comm_on,
                        result=ep_result,
                        win=ep_win,
                        total_floor=ep_floor,
                        n_steps=len(ep_steps),
                        n_replaced=sum(1 for s in ep_steps if s.is_replaced),
                        n_wait_actions=n_wait_ep,
                        team_return=float(rewards_arr.sum()),
                        aux_types=tuple(r.aux_type for r in roles),
                    )
                )
    finally:
        student.train(student_was_training)
        if critic is not None:
            critic.train(critic_was_training)

    return MpRolloutBatch(steps=all_steps, episodes=all_episodes, n_dropped_episodes=n_dropped_episodes)


__all__ = [
    "DEFAULT_M2_AUX_CFG",
    "FCP_PERMANENT_TIERS",
    "FCPStratifiedCkptPool",
    "MacroMicroSegment",
    "MpEpisodeSummary",
    "MpRolloutBatch",
    "MpStepRecord",
    "OldCkptPool",
    "SPIRENET_DEFAULT_EXPLORATION_SPEC",
    "STRATEGIC_DECISION_KINDS",
    "apply_external_cycle_ban",
    "apply_shaping_fade_to_rewards",
    "apply_wait_logit_bias",
    "assert_no_double_helper",
    "build_exploration_table",
    "build_mp_legal_mask",
    "calibrate_wait_logit_bias",
    "collect_mp_rollouts",
    "compute_global_aec_gae",
    "compute_macro_micro_gae",
    "compute_macro_micro_gae_stitched",
    "compute_mp_gae",
    "compute_per_seat_gae",
    "compute_shaping_scale",
    "filter_stale_items",
    "is_clean_aux_cfg",
    "is_vote_explore_frame",
    "make_aux_schedule_config",
    "parse_exploration_by_kind",
    "subsample_confident_items",
]
