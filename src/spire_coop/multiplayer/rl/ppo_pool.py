"""Multiprocess CTDE PPO Rollout Pool (`MpPPOEnvPool`) for M2 Multi-Seat Training.

Owned by session A (see `M2_INTERFACES.md`). Imports read-only from `mp_env_pool.py`,
`mp_rollout.py`, `mp_env_adapter.py`, `mp_packed_student.py`, and `train_spire_e2e_mopd.py`
without modifying B or C's files.

Key M2 CTDE guarantees:
  - Decentralized Actor receives ONLY `obs.ego_frame` + `obs.teammate_private_screens`
    (strictly empty when `comm_enabled=False`; 75% ON / 25% OFF on multi-seat games).
  - Centralized Team Critic receives `obs.raw_frame` (`ViewMode.TEAM`) + ALL seats'
    `env.critic_private_screens()` (keyed by `abs_seat`, ALWAYS populated regardless of
    `comm_enabled`).
  - Full-team terminal reward (default `win=+1.0`, `loss=-1.0`, `0.0` mid-episode; optional
    `dense` mode via `IncrementalTeamRewardTracker`) + per-seat MAPPO GAE (`compute_per_seat_gae`).
  - Strict `ABORTED` / `OVERFLOW` / `ERROR` episode dropping (entire episode buffer discarded).
  - Strict eval-seed exclusion (`spirenet/eval/panels`, `mopd_sh/panels`,
    `mopd_sh/multiplayer/panels`, `[2^55, 2^61)`, `[3_000_000, 3_010_000)`).
  - Feature switches (owned by C, ALL default OFF here with clean protocol hooks):
      * `enable_wait=False` (`wait_logit_bias=-2.0` when enabled)
      * per-seat `CycleBan` (never masks or records `WAIT`)
      * `aux_cfg=CLEAN_AUX_CFG` (`p_current=1.0`, optional eps-random / suboptimal / old_ckpt)
      * `mp_rollout.OldCkptPool` (`OldCkptPoolProtocol`, 0 overhead when disabled)
"""
from __future__ import annotations

from collections import deque
import copy
import dataclasses
from dataclasses import dataclass
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"

import numpy as np
import torch
from torch import Tensor

from spire.distributions import legal_uniform_log_probs
from spire.rewards import RewardConfig, RoomIds, frame_facts
from spire.schema import G, Kind
from spire.temperature import COMBAT_KINDS
from spire.tokenize import CYCLE_BAN_SLOTS, Sample, SampleBlock, Tokenizer, TokenizerConfig
from spire.train import build
from spire.vocab import Catalog, Vocab

from spire_coop.runtime.fast_worker_ipc import is_forced_single_legal
from spire_coop.solo.rl.ppo_math import compute_mc_returns
from spire_coop.solo.distill.trainer import batch_to_device

from spire_coop.multiplayer.env.env_adapter import (
    AUX_CURRENT,
    AUX_OLD_CKPT,
    AuxScheduleConfig,
    CHARS,
    CLEAN_AUX_CFG,
    IncrementalTeamRewardTracker,
    SeatRoleSpec,
    TeamCombatPotentialTracker,
    UnifiedCoopPBRSTracker,
    WAIT_ACTION,
    _private_snapshots_to_comm_options,
    build_biased_action_masks,
    detect_mp_exclusive,
    resolve_card_combat_style_ids,
    resolve_mend_key_id,
    resolve_mp_only_card_ids,
    sample_episode_roles,
    select_action_with_aux,
)
from spire_coop.multiplayer.distill.env_pool import (
    _RESERVED_3M_HI,
    _RESERVED_3M_LO,
    load_all_excluded_mp_seeds,
    sample_safe_mp_train_seed,
)
from spire_coop.models.mp_packed import (
    CriticPackedMeta,
    MpPackedMeta,
    forward_mp_student_packed,
    forward_team_critic_packed,
    precompute_critic_packed_meta,
    precompute_mp_packed_meta,
)
from spire_coop.multiplayer.distill.rollout import (
    OldCkptPool,
    apply_external_cycle_ban,
    apply_shaping_fade_to_rewards,
    apply_wait_logit_bias,
    build_exploration_table,
    build_mp_legal_mask,
    compute_mp_gae,
    compute_per_seat_gae,
    compute_shaping_scale,
    is_clean_aux_cfg,
    is_vote_explore_frame,
)
from spire_coop.models.mp_student import (
    COMM_MODE_OFF,
    COMM_MODE_ON,
    COMM_MODE_SOLO,
    CentralizedTeamCritic,
    CommPrivateOption,
    MultiSeatExtras,
    MultiSeatSpireStudent,
    SingleSeatExtras,
    aux_type_to_critic_role_id,
    collate_mp_extras,
    collate_team_critic_extras,
)


# --------------------------------------------------------------------------- Sampling Helpers, Seed Replay Pool & Protocol


_FORBIDDEN_HIGH_SEED_LO = 1 << 55
_FORBIDDEN_HIGH_SEED_HI = 1 << 61


def is_forbidden_mp_seed(seed: int, excluded_seeds: set[int] | frozenset[int]) -> bool:
    """Return True iff `seed` belongs to any eval panel, the 3,000,000 band, or [2^55, 2^61)."""
    s = int(seed)
    if _RESERVED_3M_LO <= s < _RESERVED_3M_HI:
        return True
    if _FORBIDDEN_HIGH_SEED_LO <= s < _FORBIDDEN_HIGH_SEED_HI:
        return True
    return s in excluded_seeds


@dataclass
class LossSeedEntry:
    """One recently lost fresh training episode eligible for hard-case `seed_replay`."""

    seed: int
    n_seats: int
    lineup: tuple[str, ...]
    comm_on: bool
    added_update: int
    replays_used: int = 0


class MpLossSeedPool:
    """Bounded FIFO ring of recently lost fresh training seeds (ported from `spire.hard_case.LossSeedPool`).

    Hard safety guarantees:
      - NEVER admits or samples any eval panel seed, any seed in `[3_000_000, 3_010_000)`,
        or any seed in `[2^55, 2^61)`.
      - NEVER re-admits a replay loss (only `is_replay=False` losses enter the pool).
      - Evicts entries once `replays_used >= max_replays` or `current_update - added_update > max_age_updates`.
    """

    def __init__(
        self,
        excluded_seeds: set[int] | frozenset[int],
        *,
        pool_size: int = 512,
        max_replays: int = 3,
        max_age_updates: int = 3000,
    ) -> None:
        self._excluded: frozenset[int] = frozenset(int(x) for x in excluded_seeds)
        self.pool_size = max(1, int(pool_size))
        self.max_replays = max(1, int(max_replays))
        self.max_age_updates = max(0, int(max_age_updates))
        self._entries: deque[LossSeedEntry] = deque(maxlen=self.pool_size)
        self.rejected_forbidden: int = 0
        self.admitted_total: int = 0
        self.replays_issued: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def _prune(self, current_update: int) -> None:
        if self.max_age_updates <= 0 or not self._entries:
            return
        cur = int(current_update)
        while self._entries and (cur - self._entries[0].added_update) > self.max_age_updates:
            self._entries.popleft()

    def add(
        self,
        *,
        seed: int,
        n_seats: int,
        lineup: Sequence[str],
        comm_on: bool,
        current_update: int,
        is_replay: bool = False,
    ) -> bool:
        """Admit a lost fresh training episode seed. Returns True if admitted, False if rejected."""
        if is_replay:
            return False
        s = int(seed)
        if is_forbidden_mp_seed(s, self._excluded):
            self.rejected_forbidden += 1
            return False
        self._prune(current_update)
        self._entries.append(
            LossSeedEntry(
                seed=s,
                n_seats=int(n_seats),
                lineup=tuple(str(c) for c in lineup),
                comm_on=bool(comm_on),
                added_update=int(current_update),
                replays_used=0,
            )
        )
        self.admitted_total += 1
        return True

    def sample(
        self,
        rng: np.random.Generator,
        *,
        current_update: int,
        p_hard: float,
    ) -> LossSeedEntry | None:
        """With probability `p_hard`, sample a non-expired lost seed entry; else return None."""
        if float(p_hard) <= 0.0:
            return None
        self._prune(current_update)
        if not self._entries or float(rng.random()) >= float(p_hard):
            return None
        idx = int(rng.integers(0, len(self._entries)))
        entry = self._entries[idx]
        if is_forbidden_mp_seed(entry.seed, self._excluded):
            del self._entries[idx]
            self.rejected_forbidden += 1
            raise AssertionError(f"Forbidden seed {entry.seed} unexpectedly present in MpLossSeedPool!")
        entry.replays_used += 1
        self.replays_issued += 1
        out = LossSeedEntry(
            seed=entry.seed,
            n_seats=entry.n_seats,
            lineup=entry.lineup,
            comm_on=entry.comm_on,
            added_update=entry.added_update,
            replays_used=entry.replays_used,
        )
        if entry.replays_used >= self.max_replays:
            del self._entries[idx]
        return out


def sample_actions_logp_and_maxp(
    logits: Tensor,
    *,
    temp: float | Tensor = 1.0,
    eps: float | Tensor = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample actions from `q = (1 - eps) * softmax(z / temp) + eps * u_legal`.

    Uses `spire.distributions.legal_uniform_log_probs` when `eps > 0` so rollout and learner
    log-probabilities match identically (`ratio == 1.0`, `approx_kl == 0.0` at unchanged weights).
    Returns `(acts [B], old_logp [B], beh_max_prob [B])`.
    """
    z = logits.float()
    B = z.shape[0]
    finite = torch.isfinite(z)
    has_any = finite.any(dim=-1, keepdim=True)

    if not torch.is_tensor(temp) and float(temp) <= 1e-6:
        z_safe = torch.where(
            finite,
            z,
            torch.where(~has_any, torch.zeros_like(z), torch.full_like(z, float("-inf"))),
        )
        acts = torch.argmax(z_safe, dim=-1)
        logp_all = torch.log_softmax(z_safe, dim=-1)
        probs = torch.where(finite | (~has_any), torch.exp(logp_all), torch.zeros_like(logp_all))
        old_logp = logp_all.gather(1, acts.unsqueeze(1)).squeeze(1)
        max_p = probs.max(dim=-1).values
        return acts, old_logp, max_p

    if torch.is_tensor(temp):
        t_row = temp.to(device=z.device, dtype=torch.float32, non_blocking=True).clamp_min(1e-6).unsqueeze(-1)
        z_t = z / t_row
    else:
        z_t = z / float(temp)

    z_safe = torch.where(
        finite,
        z_t,
        torch.where(~has_any, torch.zeros_like(z_t), torch.full_like(z_t, float("-inf"))),
    )

    if torch.is_tensor(eps):
        # Global rollout supplies CPU exploration settings. Test them before the transfer.
        eps_f = eps.float()
        has_eps = bool((eps_f > 0.0).any().item())
        eps_t = eps_f.to(device=z.device, non_blocking=True).clamp(0.0, 1.0 - 1e-7).view(B)
    else:
        eps_v = max(0.0, min(1.0 - 1e-7, float(eps)))
        eps_t = torch.full((B,), eps_v, device=z.device, dtype=torch.float32)
        has_eps = eps_v > 0.0

    if has_eps:
        logp_behav = torch.where(
            finite | (~has_any),
            legal_uniform_log_probs(z_safe, eps_t),
            torch.full_like(z_safe, float("-inf")),
        )
        probs = torch.where(finite | (~has_any), torch.exp(logp_behav), torch.zeros_like(logp_behav))
    else:
        logp_behav = torch.log_softmax(z_safe, dim=-1)
        probs = torch.softmax(z_safe, dim=-1)
        probs = torch.where(finite | (~has_any), probs, torch.zeros_like(probs))

    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    acts = torch.multinomial(probs, 1).squeeze(-1)
    old_logp = logp_behav.gather(1, acts.unsqueeze(1)).squeeze(1)
    max_p = probs.max(dim=-1).values
    return acts, old_logp, max_p


def sample_actions_and_logp(
    logits: Tensor,
    *,
    temp: float | Tensor = 1.0,
    eps: float | Tensor = 0.0,
) -> tuple[Tensor, Tensor]:
    """Sample actions from masked fp32 `logits` and return `(acts [B], old_logp [B])`.

    Supports scalar or per-row `[B]` `temp` and exploration mixture `eps`.
    """
    acts, old_logp, _ = sample_actions_logp_and_maxp(logits, temp=temp, eps=eps)
    return acts, old_logp


@runtime_checkable
class OldCkptPoolProtocol(Protocol):
    """Protocol shared between A and C for disk-backed bf16 old-checkpoint teammate pools."""

    def __len__(self) -> int:
        ...

    def add_snapshot(
        self,
        student: MultiSeatSpireStudent,
        *,
        step: int = 0,
        urows: int = 0,
    ) -> Path | None:
        ...

    def infer_logits(
        self,
        pool_idx: int,
        seat_batch: Mapping[str, Tensor],
        mp_extras: MultiSeatExtras,
        *,
        bf16: bool = False,
        use_packed: bool = True,
    ) -> Tensor:
        ...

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
        ...

    def state_dict(self) -> dict[str, Any]:
        ...

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        student_template: MultiSeatSpireStudent,
        device: torch.device | str = "cpu",
    ) -> None:
        ...


# --------------------------------------------------------------------------- M2 Pool Config & Transition Item


@dataclass
class MpPPOPoolConfig:
    host_cmd: str
    vocab_dir: Path
    panel_dirs: tuple[Path, ...] = ()
    n_workers: int = 4
    envs_per_worker: int = 4
    n_seats_choices: tuple[int, ...] = (1, 2, 3, 4)
    n_seats_probs: tuple[float, ...] = (0.10, 0.30, 0.30, 0.30)
    comm_on_prob: float = 0.75
    enable_wait: bool = False  # Default OFF per spec; C switch
    ascension: int = 10
    flags: int = 15131
    max_host_steps: int = 8000
    use_cycle_ban: bool = True
    mask_dominated_potion_discard: bool = True
    skip_forced_single: bool = True
    stagger_sec: float = 0.15
    worker_timeout_sec: float = 240.0
    reward_mode: str = "dense_pbrs"  # "dense_pbrs" | "spirenet" | "terminal" | "dense" | "terminal_pbrs_hp"
    pbrs_c_combat: float = 0.01  # UnifiedCoopPBRSTracker progress coef
    pbrs_hp_coef: float = 0.1  # UnifiedCoopPBRSTracker team HP coef (matches spire.rewards)
    pbrs_elite_bonus: float = 0.02
    pbrs_boss_bonus: float = 0.10
    pbrs_team_hp_coef: float = 0.0  # Legacy terminal_pbrs_hp hook
    pbrs_enemy_hp_coef: float = 0.0  # Legacy terminal_pbrs_hp hook
    # SpireNet v2.0 reward shaping + linear fade (`reward_mode="spirenet"` or `"dense"`)
    spirenet_floor_reward: float = 0.01
    spirenet_elite_reward: float = 0.02
    spirenet_boss_reward: float = 0.10
    spirenet_hp_coef: float = 0.10
    reward_gamma: float | None = None  # If None, uses `gamma` (Run 4: reward_gamma=0.9998, gae_gamma=1.0)
    shaping_fade_updates: int = 0      # 0 = no fade; >0 linearly decays floor/elite/boss to shaping_end_scale
    shaping_end_scale: float = 0.25
    shaping_start_update: int = 0
    win_reward: float = 1.0
    loss_reward: float = -0.1
    step_cap_as_loss: bool = False
    gamma: float = 0.9998
    gae_gamma: float | None = None     # If None, uses `gamma` (Run 4: 1.0)
    gae_lam: float = 0.95
    gae_lam_macro: float | None = None  # For `macro_micro`; if None, uses `gae_lam`
    gae_mode: str = "global_aec"  # "global_aec" | "per_seat" | "macro_micro"
    use_seat_trace_decay: bool = True
    rollout_mode: str = "segment"  # "segment" (default truncated K-step rollout, lag=0) | "episode"
    vote_policy_temp: float = 1.5
    # SpireNet v2.0 decision-kind exploration & combat temperature (ALL default OFF/None for backward compat)
    combat_temperature: float | None = None  # If set (e.g. 0.5), overrides policy_temp on combat steps
    ooc_temperature: float | None = None     # If set (e.g. 1.0), overrides policy_temp on non-vote OOC steps
    exploration_by_kind: str = ""            # e.g. "1:0.01,5:0.025,6:0.025,7:0.025,8:0.025"
    mp_vote_explore_eps: float = 0.0         # Legal-uniform eps floor on MP vote screens (MAP/SHARED_EVENT/TREASURE)
    mp_wait_explore_eps: float = 0.0         # Optional legal-uniform eps on combat frames when WAIT is legal
    treasure_collision_penalty: float = 0.0  # Optional immediate negative reward on avoidable TREASURE vote collision (0=off)
    # Hard-case seed_replay (default OFF: hard_case_p=0.0)
    hard_case_p: float = 0.0
    hard_case_pool_size: int = 512
    hard_case_max_replays: int = 3
    hard_case_max_age_updates: int = 3000
    # Rollout batch coalescing (default OFF: min_batch_workers=0 preserves exact 2ms wait)
    min_batch_workers: int = 0
    batch_wait_ms: float = 2.0
    aux_cfg: AuxScheduleConfig = CLEAN_AUX_CFG
    seed: int = 20261209


@dataclass
class MpPPOStepItem:
    """Finalized or buffered M2 CTDE PPO transition produced by `MpPPOEnvPool`."""

    seat: int
    n_seats: int
    character: str
    comm_on: bool
    is_ooc: bool
    is_main_seat: bool
    is_replaced: bool
    aux_type: str
    # Decentralized Actor inputs (viewer=0 ego_frame + comm_options iff comm_on)
    seat_sample: Sample
    seat_extras: SingleSeatExtras
    # Centralized Critic inputs (full ViewMode.TEAM raw_frame + ALL seats' critic_private_screens + privileged roles)
    team_sample: Sample
    team_priv_opts: list[CommPrivateOption]
    # Action & rollout behavior stats
    n_actions: int        # number of SpireHost actions (excluding WAIT)
    has_wait: bool        # True iff WAIT was legal on this step
    action: int           # local action index in [0..n_actions-1], or `n_actions` for WAIT
    n_legal: int          # number of finite legal actions after CycleBan (incl. WAIT if legal)
    logp_old: float
    value_old: float
    ref_probs: np.ndarray | None = None  # float32[n_actions (+1 if enable_wait)] solo-subspace pi_0 probs
    ref_mp_mass: float = -1.0            # pi_0(M | legal) on mixed solo+MP screens when kl_mp_actions_beta > 0
    ref_probs_full: np.ndarray | None = None  # pi_0(. | legal) on pure-MP vote screens when kl_mp_actions_beta > 0
    mp_exclusive_decision: bool = False
    mp_exclusive_action_mask: np.ndarray | None = None  # bool[n_actions (+1 if enable_wait)]
    is_vote_explore: bool = False
    behavior_temp: float = 0.85
    behavior_eps: float = 0.0
    beh_max_prob: float = 0.0
    frame_kind: int = -1
    combat_id: int = -1
    step_in_ep: int = 0
    is_replay: bool = False
    # Privileged teammate types & waiting status for CentralizedTeamCritic ONLY (NEVER passed to Actor)
    seat_role_types: tuple[int, ...] = ()
    seat_role_eps: tuple[float, ...] = ()
    waiting_abs_seats: tuple[bool, ...] = ()
    # Reward & GAE targets (filled on segment flush or episode completion)
    reward: float = 0.0
    r_prog: float = 0.0   # Progress-only component (floor + elite + boss) for shaping_fade_updates
    advantage: float = 0.0
    ret: float = 0.0
    win: float = 0.0
    win_mask: bool = False
    gen_update: int = 0  # PPO update index when this transition was generated (for policy-lag telemetry)


# --------------------------------------------------------------------------- Worker Subprocess Loop


def compute_treasure_vote_collision_reward(
    raw_frame: Any,
    acting_seat: int,
    local_action: int,
    legal_host_actions: Sequence[int],
    penalty: float,
) -> float:
    """Return `-penalty` if `local_action` collides with an ally's TREASURE_RELIC vote while an unvoted relic exists.

    Strictly scoped to multi-seat `Kind.TREASURE` (`TreasurePhase.RELIC`). Returns `0.0` when `penalty <= 0.0`,
    for seat 0 (no prior votes), on `MAP`/`SHARED_EVENT`, or when no unvoted treasure relic option is legal.
    """
    if penalty <= 0.0:
        return 0.0
    from spire.schema import ActionCol, G, Kind, OptionCol, OptionKind, Table, TreasurePhase, Verb

    gvals = raw_frame.gvals
    n_seats = int(gvals[G.N_SEATS])
    if n_seats <= 1:
        return 0.0
    if int(gvals[G.KIND]) != int(Kind.TREASURE) or int(gvals[G.KIND_SUB]) != int(TreasurePhase.RELIC):
        return 0.0
    if not (0 <= int(local_action) < len(legal_host_actions)):
        return 0.0

    acts_tbl = raw_frame.table(Table.ACTIONS)
    opts_tbl = raw_frame.table(Table.OPTIONS)
    if len(acts_tbl) == 0 or len(opts_tbl) == 0:
        return 0.0

    all_seat_bits = (1 << min(n_seats, 4)) - 1
    self_bit = (1 << int(acting_seat)) if 0 <= int(acting_seat) < 4 else 0
    other_bits_mask = all_seat_bits & (~self_bit)
    if other_bits_mask == 0:
        return 0.0

    chosen_collided = False
    has_unvoted = False
    for loc_a, h_idx in enumerate(legal_host_actions):
        if not (0 <= h_idx < len(acts_tbl)):
            continue
        ar = acts_tbl[h_idx]
        if int(ar[int(ActionCol.VERB)]) != int(Verb.CHOOSE_OPTION):
            continue
        if int(ar[int(ActionCol.SRC_TABLE)]) != int(Table.OPTIONS):
            continue
        sr = int(ar[int(ActionCol.SRC_ROW)])
        if not (0 <= sr < len(opts_tbl)):
            continue
        if int(opts_tbl[sr, int(OptionCol.KIND)]) != int(OptionKind.TREASURE_RELIC):
            continue
        other_voted = bool((int(opts_tbl[sr, int(OptionCol.FLAGS)]) >> 7) & other_bits_mask)
        if not other_voted:
            has_unvoted = True
        elif loc_a == int(local_action):
            chosen_collided = True

    return -float(penalty) if (chosen_collided and has_unvoted) else 0.0


def _mp_ppo_worker_loop(
    worker_id: int,
    conn: Any,
    cfg_dict: dict[str, Any],
    student_tok_cfg_dict: dict[str, Any],
    excluded_seeds: set[int],
) -> None:
    """Subprocess owning `envs_per_worker` real C# SpireHost `MultiplayerEnv` instances for M2 PPO."""
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["DOTNET_TC_QuickJit"] = "0"
    os.environ["DOTNET_GCConserveMemory"] = "9"
    os.environ["DOTNET_EnableDiagnostics"] = "0"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"

    hosts: list[Any] = []
    try:
        from spire.cycle import CycleBan
        from spire.host import HostConfig, HostProcess
        from spire.tokenize import Tokenizer, TokenizerConfig
        from spire.train import build
        from spire.vocab import Vocab
        from mp_env import HelperAiConfig, MpEnvConfig, MultiplayerEnv

        vocab_dir = Path(cfg_dict["vocab_dir"])
        os.chdir(vocab_dir)
        vocab = Vocab.load(str(vocab_dir / "vocab.json"))
        cat_path = vocab_dir / "catalog.json"
        catalog = Catalog.load(str(cat_path), vocab) if cat_path.is_file() else None
        mend_key_id = resolve_mend_key_id(vocab)
        mp_only_card_ids = resolve_mp_only_card_ids(catalog)
        need_biased_masks = bool(cfg_dict.get("need_biased_masks", False))
        attack_card_ids, defend_card_ids = (
            resolve_card_combat_style_ids(catalog) if need_biased_masks else (frozenset(), frozenset())
        )
        rooms = RoomIds.from_vocab(vocab)
        s_tok_cfg = build(TokenizerConfig, student_tok_cfg_dict)
        s_tok = Tokenizer(vocab, s_tok_cfg)

        rng = np.random.default_rng(int(cfg_dict["seed"]) + worker_id * 10007)
        seat_choices = np.asarray(cfg_dict["n_seats_choices"], dtype=np.int64)
        seat_probs = np.asarray(cfg_dict["n_seats_probs"], dtype=np.float64)
        seat_probs = seat_probs / max(float(seat_probs.sum()), 1e-12)
        comm_on_prob = float(cfg_dict["comm_on_prob"])
        enable_wait = bool(cfg_dict["enable_wait"])
        ascension = int(cfg_dict["ascension"])
        use_cb = bool(cfg_dict["use_cycle_ban"])
        mask_dom_pot = bool(cfg_dict.get("mask_dominated_potion_discard", True))
        skip_forced = bool(cfg_dict["skip_forced_single"])
        n_envs = int(cfg_dict["envs_per_worker"])
        stagger = float(cfg_dict["stagger_sec"])
        reward_mode = str(cfg_dict["reward_mode"])
        pbrs_c_combat = float(cfg_dict.get("pbrs_c_combat", 0.01))
        pbrs_hp_coef = float(cfg_dict.get("pbrs_hp_coef", 0.1))
        pbrs_elite_bonus = float(cfg_dict.get("pbrs_elite_bonus", 0.02))
        pbrs_boss_bonus = float(cfg_dict.get("pbrs_boss_bonus", 0.10))
        pbrs_team_hp_coef = float(cfg_dict.get("pbrs_team_hp_coef", 0.0))
        pbrs_enemy_hp_coef = float(cfg_dict.get("pbrs_enemy_hp_coef", 0.0))
        win_reward_val = float(cfg_dict.get("win_reward", 1.0))
        loss_reward_val = float(cfg_dict.get("loss_reward", -0.1))
        treasure_coll_pen = max(0.0, float(cfg_dict.get("treasure_collision_penalty", 0.0)))
        gamma_val = float(cfg_dict["gamma"])
        reward_gamma_val = float(
            cfg_dict["reward_gamma"] if cfg_dict.get("reward_gamma") is not None else gamma_val
        )
        if reward_mode == "spirenet":
            rw_cfg = RewardConfig(
                floor=float(cfg_dict.get("spirenet_floor_reward", 0.01)),
                elite=float(cfg_dict.get("spirenet_elite_reward", 0.02)),
                boss=float(cfg_dict.get("spirenet_boss_reward", 0.10)),
                win=win_reward_val,
                death=loss_reward_val,
                hp_coef=float(cfg_dict.get("spirenet_hp_coef", 0.10)),
                gamma=reward_gamma_val,
                kills="counters",
                caps_as_failure=bool(cfg_dict["step_cap_as_loss"]),
            )
        else:
            rw_cfg = RewardConfig(
                gamma=reward_gamma_val,
                kills="counters",
                caps_as_failure=bool(cfg_dict["step_cap_as_loss"]),
            )
        hard_case_p = float(cfg_dict.get("hard_case_p", 0.0))
        loss_seed_pool = MpLossSeedPool(
            excluded_seeds,
            pool_size=int(cfg_dict.get("hard_case_pool_size", 512)),
            max_replays=int(cfg_dict.get("hard_case_max_replays", 3)),
            max_age_updates=int(cfg_dict.get("hard_case_max_age_updates", 3000)),
        )
        worker_current_update = 0

        if stagger > 0.0 and worker_id > 0:
            time.sleep(min(15.0, worker_id * stagger * 0.5))

        env_cfg = MpEnvConfig(
            enable_wait=enable_wait,
            comm_enabled=None,
            comm_open_prob=comm_on_prob,
            reset_flags=int(cfg_dict["flags"]),
            ask_every_seat=False,
            offer_undo_end_turn=False,
            max_host_steps=int(cfg_dict["max_host_steps"]),
            helper=HelperAiConfig(enabled=False),  # Single source of truth: never double-perturb
            build_ego_frame=True,
        )

        envs: list[MultiplayerEnv] = []
        host_env = dict(os.environ)
        host_env["DOTNET_PROCESSOR_COUNT"] = "1"
        for si in range(n_envs):
            if stagger > 0.0 and si > 0:
                time.sleep(stagger)
            hc = HostConfig(
                command=(str(cfg_dict["host_cmd"]),),
                env=host_env,
                reset_timeout=90.0,
                step_timeout=45.0,
                start_timeout=180.0,
                name=f"mp_ppo_w{worker_id}_e{si}",
            )
            h = HostProcess(hc)
            hosts.append(h)
            envs.append(MultiplayerEnv(h, vocab, env_cfg, rng_seed=int(cfg_dict["seed"]) + worker_id * 101 + si))

        # Per-slot runtime state
        slot_obs: list[Any] = [None] * n_envs
        slot_ep_seq: list[int] = [0] * n_envs
        slot_n_seats: list[int] = [1] * n_envs
        slot_comm_on: list[bool] = [False] * n_envs
        slot_ep_seed: list[int] = [0] * n_envs
        slot_lineup: list[tuple[str, ...]] = [() for _ in range(n_envs)]
        slot_is_replay: list[bool] = [False] * n_envs
        slot_step_in_ep: list[int] = [0] * n_envs
        slot_cbs: list[list[Any]] = [[] for _ in range(n_envs)]
        slot_trackers: list[IncrementalTeamRewardTracker] = [
            IncrementalTeamRewardTracker(rooms, rw_cfg) for _ in range(n_envs)
        ]
        slot_unified_pbrs: list[UnifiedCoopPBRSTracker] = [
            UnifiedCoopPBRSTracker(
                rooms,
                c_combat=pbrs_c_combat,
                hp_coef=pbrs_hp_coef,
                elite_bonus=pbrs_elite_bonus,
                boss_bonus=pbrs_boss_bonus,
                win_reward=win_reward_val,
                loss_reward=loss_reward_val,
                gamma=reward_gamma_val,
                caps_as_failure=bool(cfg_dict["step_cap_as_loss"]),
            )
            for _ in range(n_envs)
        ]
        slot_pbrs_trackers: list[TeamCombatPotentialTracker] = [
            TeamCombatPotentialTracker(
                team_hp_coef=pbrs_team_hp_coef,
                enemy_hp_coef=pbrs_enemy_hp_coef,
                gamma=reward_gamma_val,
            )
            for _ in range(n_envs)
        ]
        slot_last_host_step: list[int] = [-1] * n_envs
        slot_pending_rw: list[float] = [0.0] * n_envs
        slot_pending_r_prog: list[float] = [0.0] * n_envs
        finished_eps: list[dict[str, Any]] = []

        def _advance_dense_reward(
            si: int,
            next_obs: Any,
            done: bool,
            term: Any,
            *,
            is_wait: bool = False,
        ) -> tuple[float, float, bool]:
            """Advance reward & combat_id trackers. Returns `(rw_inc, r_prog_inc, rw_dropped)`."""
            # Always identify newly arrived host frame (WAIT does NOT advance the C# host!)
            new_raw = None
            if done and term is not None and term.raw_terminal_frame is not None:
                new_raw = term.raw_terminal_frame
            elif (not is_wait) and next_obs is not None and int(next_obs.host_step_id) != slot_last_host_step[si]:
                new_raw = next_obs.raw_frame
                slot_last_host_step[si] = int(next_obs.host_step_id)

            # Always advance `slot_trackers[si]` on real host transitions so `combat_id` is ALWAYS
            # accurate for `macro_micro` GAE regardless of `reward_mode`!
            sp_rw = 0.0
            sp_prog = 0.0
            sp_drop = False
            if new_raw is not None and (new_raw.is_obs or new_raw.is_terminal):
                sp_rw, sp_prog, _cid, sp_out = slot_trackers[si].step_with_prog(frame_facts(new_raw))
                sp_drop = bool(sp_out.dropped)

            if reward_mode in ("dense", "spirenet"):
                if is_wait and not done:
                    return 0.0, 0.0, False
                return float(sp_rw), float(sp_prog), sp_drop
            if reward_mode == "dense_pbrs":
                if is_wait and not done:
                    cur_raw = next_obs.raw_frame if next_obs is not None else None
                    if cur_raw is not None:
                        rw_w, _sh_w, out_w = slot_unified_pbrs[si].step(cur_raw, is_wait=True)
                        return float(rw_w), 0.0, bool(out_w.dropped)
                    return 0.0, 0.0, False
                if new_raw is not None and (new_raw.is_obs or new_raw.is_terminal):
                    rw_u, _sh_u, out_u = slot_unified_pbrs[si].step(new_raw, is_wait=False)
                    return float(rw_u), 0.0, bool(out_u.dropped)
                return 0.0, 0.0, False
            if reward_mode == "terminal_pbrs_hp":
                if done:
                    shaping = slot_pbrs_trackers[si].step(None, terminal=True)
                    return float(shaping), 0.0, False
                if new_raw is not None:
                    shaping = slot_pbrs_trackers[si].step(new_raw, terminal=False)
                    return float(shaping), 0.0, False
                return 0.0, 0.0, False
            return 0.0, 0.0, False

        def _record_terminal(si: int, term: Any, rw_dropped: bool = False) -> None:
            res_name = str(term.result_name) if term is not None else "ERROR"
            outcome_str = str(term.outcome) if term is not None else "error"
            is_step_cap = res_name == "STEP_CAP"
            dropped = bool(
                rw_dropped
                or res_name in ("ABORTED", "ERROR")
                or (outcome_str == "error" and not is_step_cap)
            )
            term_rw = float(slot_pending_rw[si])
            term_r_prog = float(slot_pending_r_prog[si])
            slot_pending_rw[si] = 0.0
            slot_pending_r_prog[si] = 0.0
            is_loss_for_replay = (not dropped) and (
                outcome_str == "loss" or (is_step_cap and bool(cfg_dict["step_cap_as_loss"]))
            )
            if hard_case_p > 0.0 and is_loss_for_replay and (not slot_is_replay[si]):
                loss_seed_pool.add(
                    seed=slot_ep_seed[si],
                    n_seats=slot_n_seats[si],
                    lineup=slot_lineup[si],
                    comm_on=slot_comm_on[si],
                    current_update=worker_current_update,
                    is_replay=False,
                )
            finished_eps.append(
                {
                    "slot": si,
                    "ep_seq": slot_ep_seq[si],
                    "ep_seed": int(slot_ep_seed[si]),
                    "is_replay": bool(slot_is_replay[si]),
                    "n_seats": slot_n_seats[si],
                    "comm_on": slot_comm_on[si],
                    "outcome": outcome_str,
                    "result_name": res_name,
                    "dropped": dropped,
                    "term_reward": term_rw,
                    "term_r_prog": term_r_prog,
                    "final_floor": int(term.final_floor) if term is not None else 0,
                    "host_decisions": int(term.host_decisions) if term is not None else 0,
                    "env_decisions": int(term.env_decisions) if term is not None else 0,
                }
            )

        def _reset_slot(si: int) -> None:
            for _attempt in range(8):
                slot_ep_seq[si] += 1
                replay_entry = (
                    loss_seed_pool.sample(rng, current_update=worker_current_update, p_hard=hard_case_p)
                    if hard_case_p > 0.0
                    else None
                )
                if replay_entry is not None:
                    ns = int(replay_entry.n_seats)
                    lineup = tuple(replay_entry.lineup)
                    comm_on = bool(replay_entry.comm_on)
                    ep_seed = int(replay_entry.seed)
                    is_rep_ep = True
                else:
                    ns = int(rng.choice(seat_choices, p=seat_probs))
                    lineup = tuple(str(CHARS[int(rng.integers(0, len(CHARS)))]) for _ in range(ns))
                    comm_on = bool(rng.random() < comm_on_prob) if ns > 1 else False
                    ep_seed = sample_safe_mp_train_seed(rng, excluded_seeds)
                    is_rep_ep = False
                slot_n_seats[si] = ns
                slot_comm_on[si] = comm_on
                slot_ep_seed[si] = int(ep_seed)
                slot_lineup[si] = lineup
                slot_is_replay[si] = bool(is_rep_ep)
                slot_step_in_ep[si] = 0
                slot_cbs[si] = (
                    [
                        CycleBan(
                            vocab,
                            commit_select=False,
                            mode="mask",
                            mask_dominated_potion_discard=mask_dom_pot,
                        )
                        for _ in range(ns)
                    ]
                    if use_cb
                    else [None] * ns
                )
                slot_pending_rw[si] = 0.0
                slot_pending_r_prog[si] = 0.0
                obs, term = envs[si].reset(seed=ep_seed, characters=lineup, ascension=ascension, comm_enabled=comm_on)
                if obs is not None and term is None:
                    slot_obs[si] = obs
                    slot_last_host_step[si] = int(obs.host_step_id)
                    # Always reset `slot_trackers[si]` so `combat_id` is tracked in every reward mode
                    slot_trackers[si].reset(frame_facts(obs.raw_frame))
                    if reward_mode == "dense_pbrs":
                        slot_unified_pbrs[si].reset(obs.raw_frame)
                    elif reward_mode == "terminal_pbrs_hp":
                        slot_pbrs_trackers[si].reset(obs.raw_frame)
                    return
                _record_terminal(si, term)
            raise RuntimeError(f"M2 Worker {worker_id} slot {si}: failed to reset MultiplayerEnv after 8 attempts")

        def _prepare_ready_round() -> dict[str, Any]:
            s_samples: list[Sample] = []
            team_samples: list[Sample] = []
            team_map: list[int] = []  # index in team_samples, or -1 if shared with s_samples (1-seat)
            slot_ids: list[int] = []
            ep_seqs: list[int] = []
            seats_arr: list[int] = []
            n_seats_arr: list[int] = []
            comm_modes: list[int] = []
            comm_ons: list[bool] = []
            char_names: list[str] = []
            is_ooc_arr: list[bool] = []
            n_actions_arr: list[int] = []
            has_wait_arr: list[bool] = []
            waiting_rel_list: list[tuple[bool, ...]] = []
            waiting_abs_list: list[tuple[bool, ...]] = []
            wait_streak_arr: list[int] = []
            max_wait_streak_arr: list[int] = []
            mp_excl_dec_arr: list[bool] = []
            mp_excl_act_list: list[np.ndarray] = []
            is_vote_exp_arr: list[bool] = []
            atk_mask_list: list[np.ndarray | None] = []
            def_mask_list: list[np.ndarray | None] = []
            actor_comm_opts_list: list[list[CommPrivateOption]] = []
            critic_priv_opts_list: list[list[CommPrivateOption]] = []
            prev_dense_rws: list[float] = []
            prev_r_progs: list[float] = []
            frame_kinds_arr: list[int] = []
            combat_ids_arr: list[int] = []
            step_in_ep_arr: list[int] = []
            is_replay_arr: list[bool] = []
            forced_skipped = 0

            for si in range(n_envs):
                while True:
                    obs = slot_obs[si]
                    if obs is None:
                        _reset_slot(si)
                        obs = slot_obs[si]
                    assert obs is not None
                    f_ego = obs.ego_frame
                    seat = int(obs.seat)
                    n_sh = int(f_ego.n_actions)
                    has_w = bool(obs.has_wait) and enable_wait
                    cb = slot_cbs[si][seat]

                    assert int(f_ego.gvals[G.ACTING_SEAT]) in (-1, 0), (
                        f"Expected ego_frame ACTING_SEAT in (-1, 0), got {int(f_ego.gvals[G.ACTING_SEAT])}"
                    )

                    ss = s_tok.encode(f_ego)
                    if cb is not None:
                        cb.observe(f_ego, ss)

                    forced_a: int | None = None
                    if not has_w:
                        if n_sh <= 1:
                            forced_a = 0
                        elif skip_forced:
                            forced_a = is_forced_single_legal(n_sh, ss.history)

                    if forced_a is not None:
                        if cb is not None and cb.observed is not None:
                            if int(forced_a) in cb.active_bans:
                                cb.observed = None
                            else:
                                cb.record(f_ego, int(forced_a))
                        nxt, done, sinfo = envs[si].step(int(forced_a))
                        rw_inc, r_prog_inc, rw_drop = _advance_dense_reward(si, nxt, done, sinfo.terminal)
                        slot_pending_rw[si] += rw_inc
                        slot_pending_r_prog[si] += r_prog_inc
                        forced_skipped += 1
                        if done or nxt is None:
                            _record_terminal(si, sinfo.terminal, rw_dropped=rw_drop)
                            slot_obs[si] = None
                        else:
                            slot_obs[si] = nxt
                        continue

                    # Slot is READY for batched Actor + Critic inference!
                    ns = int(obs.n_seats)
                    if ns == 1:
                        team_map.append(-1)
                    else:
                        ts = s_tok.encode(obs.raw_frame)
                        team_map.append(len(team_samples))
                        team_samples.append(ts)

                    c_on = bool(obs.comm_enabled) if ns > 1 else False
                    c_mode = COMM_MODE_SOLO if ns == 1 else (COMM_MODE_ON if c_on else COMM_MODE_OFF)

                    # Strict CTDE separation:
                    # - Actor gets ONLY teammate_private_screens (rel_seat) when comm_on, else []
                    # - Critic ALWAYS gets ALL seats' critic_private_screens() (abs_seat), even when comm_off!
                    actor_opts = (
                        _private_snapshots_to_comm_options(dict(obs.teammate_private_screens), use_rel_seat=True)
                        if c_on
                        else []
                    )
                    critic_opts = _private_snapshots_to_comm_options(
                        dict(envs[si].critic_private_screens()), use_rel_seat=False
                    )
                    mp_excl_dec, mp_excl_act_raw = detect_mp_exclusive(
                        f_ego,
                        acting_seat=0,
                        wait_legal=has_w,
                        mend_key_id=mend_key_id,
                        mp_only_card_ids=mp_only_card_ids,
                    )
                    vote_exp = is_vote_explore_frame(obs.raw_frame)
                    if need_biased_masks:
                        atk_m, def_m = build_biased_action_masks(f_ego, attack_card_ids, defend_card_ids)
                    else:
                        atk_m, def_m = None, None
                    w_rel = tuple(bool(x) for x in getattr(obs, "waiting_rel_seats", ()))
                    if len(w_rel) != ns:
                        w_rel = tuple(False for _ in range(ns))
                    w_abs_mut = [False] * ns
                    for rel_i, w_flag in enumerate(w_rel):
                        w_abs_mut[(seat + rel_i) % ns] = bool(w_flag)
                    w_abs = tuple(w_abs_mut)

                    s_samples.append(ss)
                    slot_ids.append(si)
                    ep_seqs.append(slot_ep_seq[si])
                    seats_arr.append(seat)
                    n_seats_arr.append(ns)
                    comm_modes.append(c_mode)
                    comm_ons.append(c_on)
                    char_names.append(str(obs.character_name))
                    is_ooc_arr.append(not bool(obs.in_combat))
                    n_actions_arr.append(n_sh)
                    has_wait_arr.append(has_w)
                    waiting_rel_list.append(w_rel)
                    waiting_abs_list.append(w_abs)
                    wait_streak_arr.append(int(getattr(obs, "wait_streak", 0)))
                    max_wait_streak_arr.append(int(getattr(obs, "max_wait_streak", 64)))
                    mp_excl_dec_arr.append(bool(mp_excl_dec))
                    mp_excl_act_list.append(np.asarray(mp_excl_act_raw[:n_sh], dtype=np.bool_))
                    is_vote_exp_arr.append(bool(vote_exp))
                    atk_mask_list.append(atk_m)
                    def_mask_list.append(def_m)
                    actor_comm_opts_list.append(actor_opts)
                    critic_priv_opts_list.append(critic_opts)
                    prev_dense_rws.append(float(slot_pending_rw[si]))
                    prev_r_progs.append(float(slot_pending_r_prog[si]))
                    slot_pending_rw[si] = 0.0
                    slot_pending_r_prog[si] = 0.0
                    frame_kinds_arr.append(int(obs.raw_frame.gvals[G.KIND]))
                    combat_ids_arr.append(int(slot_trackers[si].combat_id))
                    step_in_ep_arr.append(int(slot_step_in_ep[si]))
                    slot_step_in_ep[si] += 1
                    is_replay_arr.append(bool(slot_is_replay[si]))
                    break

            fin_out = list(finished_eps)
            finished_eps.clear()
            return {
                "s_blk": SampleBlock.from_samples(s_samples),
                "team_blk": SampleBlock.from_samples(team_samples) if team_samples else None,
                "team_map": np.asarray(team_map, dtype=np.int16),
                "slot_ids": np.asarray(slot_ids, dtype=np.int16),
                "ep_seqs": np.asarray(ep_seqs, dtype=np.int64),
                "seats": np.asarray(seats_arr, dtype=np.int8),
                "n_seats": np.asarray(n_seats_arr, dtype=np.int8),
                "comm_modes": np.asarray(comm_modes, dtype=np.int8),
                "comm_ons": np.asarray(comm_ons, dtype=np.bool_),
                "char_names": char_names,
                "is_ooc": np.asarray(is_ooc_arr, dtype=np.bool_),
                "n_actions": np.asarray(n_actions_arr, dtype=np.int16),
                "has_wait": np.asarray(has_wait_arr, dtype=np.bool_),
                "waiting_rel_list": waiting_rel_list,
                "waiting_abs_list": waiting_abs_list,
                "wait_streak": np.asarray(wait_streak_arr, dtype=np.int16),
                "max_wait_streak": np.asarray(max_wait_streak_arr, dtype=np.int16),
                "mp_excl_dec": np.asarray(mp_excl_dec_arr, dtype=np.bool_),
                "mp_excl_act_list": mp_excl_act_list,
                "is_vote_explore": np.asarray(is_vote_exp_arr, dtype=np.bool_),
                "atk_mask_list": atk_mask_list,
                "def_mask_list": def_mask_list,
                "actor_comm_opts_list": actor_comm_opts_list,
                "critic_priv_opts_list": critic_priv_opts_list,
                "prev_dense_rws": np.asarray(prev_dense_rws, dtype=np.float32),
                "prev_r_progs": np.asarray(prev_r_progs, dtype=np.float32),
                "frame_kinds": np.asarray(frame_kinds_arr, dtype=np.int16),
                "combat_ids": np.asarray(combat_ids_arr, dtype=np.int32),
                "step_in_ep": np.asarray(step_in_ep_arr, dtype=np.int32),
                "is_replays": np.asarray(is_replay_arr, dtype=np.bool_),
                "loss_pool_size": int(len(loss_seed_pool)),
                "finished_eps": fin_out,
                "forced_skipped": forced_skipped,
            }

        for si in range(n_envs):
            _reset_slot(si)

        conn.send(("READY", worker_id))
        pkt = _prepare_ready_round()
        conn.send(("BATCH", worker_id, pkt))

        while True:
            msg = conn.recv()
            tag = msg[0]
            if tag == "STOP":
                break
            if tag == "STEP":
                actions_by_slot: Sequence[tuple[int, int]] = msg[1]
                if len(msg) >= 3:
                    worker_current_update = int(msg[2])
                for si, act in actions_by_slot:
                    obs = slot_obs[si]
                    assert obs is not None
                    seat = int(obs.seat)
                    cb = slot_cbs[si][seat]
                    is_wait_act = (int(act) == WAIT_ACTION) or (bool(obs.has_wait) and int(act) == len(obs.legal_host_actions))
                    if is_wait_act:
                        assert obs.has_wait and obs.wait_action_index is not None
                        if cb is not None:
                            cb.observed = None  # NEVER pollute CycleBan with WAIT
                        local_act = int(obs.wait_action_index)
                    else:
                        if cb is not None and cb.observed is not None:
                            if int(act) in cb.active_bans:
                                cb.observed = None
                            else:
                                cb.record(obs.ego_frame, int(act))
                        local_act = int(act)
                    tr_coll_rw = (
                        compute_treasure_vote_collision_reward(
                            obs.raw_frame, seat, local_act, obs.legal_host_actions, treasure_coll_pen
                        )
                        if (treasure_coll_pen > 0.0 and not is_wait_act)
                        else 0.0
                    )
                    nxt, done, sinfo = envs[si].step(local_act)
                    rw_inc, r_prog_inc, rw_drop = _advance_dense_reward(
                        si, nxt, done, sinfo.terminal, is_wait=is_wait_act
                    )
                    slot_pending_rw[si] += rw_inc + tr_coll_rw
                    slot_pending_r_prog[si] += r_prog_inc
                    if done or nxt is None:
                        _record_terminal(si, sinfo.terminal, rw_dropped=rw_drop)
                        slot_obs[si] = None
                    else:
                        slot_obs[si] = nxt
                pkt = _prepare_ready_round()
                conn.send(("BATCH", worker_id, pkt))
    except BaseException:
        try:
            conn.send(("ERROR", worker_id, traceback.format_exc()))
        except Exception:
            pass
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- Main-Process CTDE PPO Pool


class MpPPOEnvPool:
    """Multiprocess CTDE PPO rollout pool with per-seat GAE, critic_private_screens, and ABORTED dropping."""

    def __init__(
        self,
        cfg: MpPPOPoolConfig,
        student_tok: Tokenizer,
        *,
        initial_old_ckpt_count: int = 0,
    ) -> None:
        self.cfg = cfg
        self.student_tok = student_tok
        self.ctx = mp.get_context("spawn")
        self.procs: list[mp.Process] = []
        self.conns: list[Any] = []
        self.closed = False
        self._rng = np.random.default_rng(int(cfg.seed) + 99991)

        # Per-episode step buffers, stashed post-segment worker batches, & helper roles
        self._ep_buffers: dict[tuple[int, int, int], list[MpPPOStepItem]] = {}
        self._ep_roles: dict[tuple[int, int, int], list[SeatRoleSpec]] = {}
        self._stashed_batches: dict[int, dict[str, Any]] = {}
        self._pending_completed_eps: list[tuple[list[MpPPOStepItem], dict[str, Any], bool, int]] = []
        self._clean_aux = is_clean_aux_cfg(cfg.aux_cfg)
        self._eps_table = build_exploration_table(cfg.exploration_by_kind)
        self._worker_pool_sizes: dict[int, int] = {}
        self.ready_queue: deque[MpPPOStepItem] = deque()

        self.stats: dict[str, Any] = {
            "rounds": 0,
            "env_decisions": 0,
            "forced_skipped": 0,
            "segments_flushed": 0,
            "episodes_completed": 0,
            "episodes_dropped": 0,
            "episodes_won": 0,
            "episodes_step_cap": 0,
            "episodes_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "wins_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "cur_seat_episodes_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "cur_seat_wins_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "fresh_episodes_completed": 0,
            "fresh_episodes_won": 0,
            "fresh_episodes_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "fresh_wins_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "replay_episodes_completed": 0,
            "replay_episodes_won": 0,
            "replay_episodes_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "replay_wins_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "loss_seed_pool_size": 0,
            "steps_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "comm_on_mp_steps": 0,
            "comm_off_mp_steps": 0,
            "wait_actions": 0,
            "wait_legal_steps": 0,
            "vote_explore_steps": 0,
            "replaced_steps": 0,
            "actor_infer_s": 0.0,
            "critic_infer_s": 0.0,
            "ref_infer_s": 0.0,
            "ipc_wait_s": 0.0,
            "min_batch_size": 0,
            "max_batch_size": 0,
            "deferred_critic_batches": 0,
            "critic_skipped_dropped_steps": 0,
        }

        excluded = load_all_excluded_mp_seeds(cfg.panel_dirs)
        cfg_dict = {
            "host_cmd": str(cfg.host_cmd),
            "vocab_dir": str(cfg.vocab_dir),
            "envs_per_worker": int(cfg.envs_per_worker),
            "n_seats_choices": tuple(int(x) for x in cfg.n_seats_choices),
            "n_seats_probs": tuple(float(x) for x in cfg.n_seats_probs),
            "comm_on_prob": float(cfg.comm_on_prob),
            "enable_wait": bool(cfg.enable_wait),
            "ascension": int(cfg.ascension),
            "flags": int(cfg.flags),
            "max_host_steps": int(cfg.max_host_steps),
            "use_cycle_ban": bool(cfg.use_cycle_ban),
            "mask_dominated_potion_discard": bool(cfg.mask_dominated_potion_discard),
            "skip_forced_single": bool(cfg.skip_forced_single),
            "stagger_sec": float(cfg.stagger_sec),
            "reward_mode": str(cfg.reward_mode),
            "pbrs_c_combat": float(cfg.pbrs_c_combat),
            "pbrs_hp_coef": float(cfg.pbrs_hp_coef),
            "pbrs_elite_bonus": float(cfg.pbrs_elite_bonus),
            "pbrs_boss_bonus": float(cfg.pbrs_boss_bonus),
            "pbrs_team_hp_coef": float(cfg.pbrs_team_hp_coef),
            "pbrs_enemy_hp_coef": float(cfg.pbrs_enemy_hp_coef),
            "spirenet_floor_reward": float(cfg.spirenet_floor_reward),
            "spirenet_elite_reward": float(cfg.spirenet_elite_reward),
            "spirenet_boss_reward": float(cfg.spirenet_boss_reward),
            "spirenet_hp_coef": float(cfg.spirenet_hp_coef),
            "reward_gamma": (float(cfg.reward_gamma) if cfg.reward_gamma is not None else float(cfg.gamma)),
            "win_reward": float(cfg.win_reward),
            "loss_reward": float(cfg.loss_reward),
            "treasure_collision_penalty": float(cfg.treasure_collision_penalty),
            "gamma": float(cfg.gamma),
            "step_cap_as_loss": bool(cfg.step_cap_as_loss),
            "hard_case_p": float(cfg.hard_case_p),
            "hard_case_pool_size": int(cfg.hard_case_pool_size),
            "hard_case_max_replays": int(cfg.hard_case_max_replays),
            "hard_case_max_age_updates": int(cfg.hard_case_max_age_updates),
            "need_biased_masks": bool(float(getattr(cfg.aux_cfg, "p_biased", 0.0)) > 0.0),
            "seed": int(cfg.seed),
        }
        s_tok_cfg_dict = dataclasses.asdict(student_tok.config)

        for wid in range(int(cfg.n_workers)):
            parent_c, child_c = self.ctx.Pipe(duplex=True)
            p = self.ctx.Process(
                target=_mp_ppo_worker_loop,
                args=(wid, child_c, cfg_dict, s_tok_cfg_dict, excluded),
                daemon=True,
                name=f"mp_ppo_worker_{wid}",
            )
            p.start()
            child_c.close()
            self.procs.append(p)
            self.conns.append(parent_c)

        ready_set: set[int] = set()
        t_start = time.perf_counter()
        while len(ready_set) < len(self.conns):
            if time.perf_counter() - t_start > max(240.0, cfg.worker_timeout_sec):
                self.close()
                raise RuntimeError(f"MpPPOEnvPool startup timeout: only {len(ready_set)}/{len(self.conns)} ready")
            for wid, c in enumerate(self.conns):
                if wid in ready_set:
                    continue
                if c.poll(0.1):
                    msg = c.recv()
                    if msg[0] == "ERROR":
                        self.close()
                        raise RuntimeError(f"MpPPOEnvPool worker {msg[1]} crashed on startup:\n{msg[2]}")
                    if msg[0] == "READY":
                        ready_set.add(int(msg[1]))
                elif not self.procs[wid].is_alive():
                    self.close()
                    raise RuntimeError(
                        f"MpPPOEnvPool worker {wid} died on startup (exitcode={self.procs[wid].exitcode})"
                    )

    def _check_worker_health(self) -> None:
        for wid, p in enumerate(self.procs):
            if not p.is_alive():
                raise RuntimeError(f"MpPPOEnvPool worker {wid} died unexpectedly (exitcode={p.exitcode})")

    def _active_buffered_steps(self) -> int:
        return sum(len(buf) for buf in self._ep_buffers.values())

    def _pending_completed_steps(self) -> int:
        return sum(len(buf) for buf, _ep, _mc, _upd in self._pending_completed_eps)

    def _poll_ready_batches(self, max_workers_per_batch: int | None = None) -> list[tuple[int, dict[str, Any]]]:
        from multiprocessing.connection import wait as mp_wait

        cap = len(self.conns) if max_workers_per_batch is None else max(1, int(max_workers_per_batch))
        if self._stashed_batches:
            batches: list[tuple[int, dict[str, Any]]] = []
            for wid in sorted(list(self._stashed_batches.keys()))[:cap]:
                batches.append((wid, self._stashed_batches.pop(wid)))
            return batches

        t0 = time.perf_counter()
        ready_conns = mp_wait(self.conns, timeout=float(self.cfg.worker_timeout_sec))
        if not ready_conns:
            self._check_worker_health()
            raise RuntimeError(
                f"MpPPOEnvPool stall/crash detected: no worker responded within {self.cfg.worker_timeout_sec:.0f}s"
            )
        min_w = min(cap, max(0, int(self.cfg.min_batch_workers)))
        wait_sec = max(0.0, float(self.cfg.batch_wait_ms)) / 1000.0
        if min_w > 0 and len(ready_conns) < min_w and wait_sec > 0.0:
            deadline = time.perf_counter() + wait_sec
            seen = set(ready_conns)
            while len(ready_conns) < min_w:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                missing = [c for c in self.conns if c not in seen]
                if not missing:
                    break
                more = mp_wait(missing, timeout=rem)
                if not more:
                    break
                for c in more:
                    if c not in seen:
                        ready_conns.append(c)
                        seen.add(c)
        elif len(ready_conns) < len(self.conns):
            more = mp_wait(self.conns, timeout=0.002)
            seen = set(ready_conns)
            for c in more:
                if c not in seen:
                    ready_conns.append(c)
                    seen.add(c)
        self.stats["ipc_wait_s"] += time.perf_counter() - t0

        conn_to_wid = {c: wid for wid, c in enumerate(self.conns)}
        batches = []
        for c in ready_conns[:cap]:
            msg = c.recv()
            if msg[0] == "ERROR":
                raise RuntimeError(f"MpPPOEnvPool worker {msg[1]} crashed:\n{msg[2]}")
            assert msg[0] == "BATCH", f"Unexpected worker message: {msg[0]!r}"
            batches.append((conn_to_wid[c], msg[2]))
        return batches

    def _collect_all_worker_batches(self) -> list[tuple[int, dict[str, Any]]]:
        """Wait for and collect the next pending `BATCH` packet from EVERY worker (for clean segment boundary flush)."""
        from multiprocessing.connection import wait as mp_wait

        got: dict[int, dict[str, Any]] = dict(self._stashed_batches)
        self._stashed_batches.clear()
        t0 = time.perf_counter()
        deadline = t0 + float(self.cfg.worker_timeout_sec)
        while len(got) < len(self.conns):
            missing_conns = [self.conns[w] for w in range(len(self.conns)) if w not in got]
            rem = max(0.1, deadline - time.perf_counter())
            ready = mp_wait(missing_conns, timeout=rem)
            if not ready:
                self._check_worker_health()
                raise RuntimeError(
                    f"MpPPOEnvPool segment flush stall: got {len(got)}/{len(self.conns)} workers "
                    f"within {self.cfg.worker_timeout_sec:.0f}s"
                )
            conn_to_wid = {self.conns[w]: w for w in range(len(self.conns))}
            for c in ready:
                msg = c.recv()
                if msg[0] == "ERROR":
                    raise RuntimeError(f"MpPPOEnvPool worker {msg[1]} crashed:\n{msg[2]}")
                assert msg[0] == "BATCH", f"Unexpected worker message: {msg[0]!r}"
                got[conn_to_wid[c]] = msg[2]
        self.stats["ipc_wait_s"] += time.perf_counter() - t0
        return [(w, got[w]) for w in range(len(self.conns))]

    def clear_pending_buffers(self) -> None:
        """Drop buffered in-flight transitions (e.g., at V0 episode -> PPO segment phase transition)."""
        self.ready_queue.clear()
        self._ep_buffers.clear()
        self._pending_completed_eps.clear()

    def _eff_gae_gamma(self) -> float:
        return float(self.cfg.gae_gamma) if self.cfg.gae_gamma is not None else float(self.cfg.gamma)

    def _shaping_scale_for(self, current_update: int) -> float:
        if self.cfg.reward_mode not in ("spirenet", "dense") or int(self.cfg.shaping_fade_updates) <= 0:
            return 1.0
        return compute_shaping_scale(
            int(current_update),
            start_update=int(self.cfg.shaping_start_update),
            fade_updates=int(self.cfg.shaping_fade_updates),
            end_scale=float(self.cfg.shaping_end_scale),
        )

    def _record_completed_episode_stats(
        self,
        ep: Mapping[str, Any],
        ep_roles: list[SeatRoleSpec] | None,
    ) -> None:
        """Record completed episode outcomes (total, current-policy-seat weighted, AND separate fresh vs replay)."""
        self.stats["episodes_completed"] += 1
        ns_ep = int(ep["n_seats"])
        self.stats["episodes_by_seats"][ns_ep] = self.stats["episodes_by_seats"].get(ns_ep, 0) + 1
        is_win = str(ep["outcome"]) == "win"
        is_rep_ep = bool(ep.get("is_replay", False))
        if is_win:
            self.stats["episodes_won"] += 1
            self.stats["wins_by_seats"][ns_ep] = self.stats["wins_by_seats"].get(ns_ep, 0) + 1
        elif str(ep["result_name"]) == "STEP_CAP":
            self.stats["episodes_step_cap"] += 1

        if is_rep_ep:
            self.stats["replay_episodes_completed"] += 1
            self.stats["replay_episodes_by_seats"][ns_ep] = (
                self.stats["replay_episodes_by_seats"].get(ns_ep, 0) + 1
            )
            if is_win:
                self.stats["replay_episodes_won"] += 1
                self.stats["replay_wins_by_seats"][ns_ep] = (
                    self.stats["replay_wins_by_seats"].get(ns_ep, 0) + 1
                )
        else:
            self.stats["fresh_episodes_completed"] += 1
            self.stats["fresh_episodes_by_seats"][ns_ep] = (
                self.stats["fresh_episodes_by_seats"].get(ns_ep, 0) + 1
            )
            if is_win:
                self.stats["fresh_episodes_won"] += 1
                self.stats["fresh_wins_by_seats"][ns_ep] = (
                    self.stats["fresh_wins_by_seats"].get(ns_ep, 0) + 1
                )

        if self._clean_aux or not ep_roles:
            k_cur = ns_ep
        else:
            k_cur = sum(1 for r in ep_roles if r.aux_type == AUX_CURRENT)
        if k_cur > 0:
            self.stats["cur_seat_episodes_by_seats"][ns_ep] = (
                self.stats["cur_seat_episodes_by_seats"].get(ns_ep, 0) + k_cur
            )
            if is_win:
                self.stats["cur_seat_wins_by_seats"][ns_ep] = (
                    self.stats["cur_seat_wins_by_seats"].get(ns_ep, 0) + k_cur
                )

    def _finalize_segment(
        self,
        buf: list[MpPPOStepItem],
        *,
        bootstrap_value: float,
        bootstrap_values_by_seat: Mapping[int, float] | None = None,
        current_update: int = 0,
    ) -> None:
        """Finalize a non-terminal truncated segment with exact post-segment critic V bootstrap."""
        if not buf:
            return
        if self.cfg.reward_mode == "terminal":
            for it in buf:
                it.reward = 0.0
        seats_arr = np.asarray([it.seat for it in buf], dtype=np.int64)
        rewards_raw = np.asarray([it.reward for it in buf], dtype=np.float32)
        r_prog_arr = np.asarray([it.r_prog for it in buf], dtype=np.float32)
        sh_scale = self._shaping_scale_for(current_update)
        rewards_arr = apply_shaping_fade_to_rewards(rewards_raw, r_prog_arr, sh_scale)
        values_arr = np.asarray([it.value_old for it in buf], dtype=np.float32)
        combat_ids_arr = np.asarray([it.combat_id for it in buf], dtype=np.int64)
        adv_arr, ret_arr = compute_mp_gae(
            seats_arr,
            rewards_arr,
            values_arr,
            terminated=False,
            gamma=self._eff_gae_gamma(),
            lam=float(self.cfg.gae_lam),
            bootstrap_value=float(bootstrap_value),
            bootstrap_values_by_seat=bootstrap_values_by_seat,
            gae_mode=str(self.cfg.gae_mode),
            combat_ids=combat_ids_arr,
            n_seats=int(buf[0].n_seats),
            lam_macro=self.cfg.gae_lam_macro,
            use_seat_trace_decay=bool(self.cfg.use_seat_trace_decay),
        )
        for i, it in enumerate(buf):
            it.reward = float(rewards_arr[i])
            it.advantage = float(adv_arr[i])
            it.ret = float(ret_arr[i])
            it.win = 0.0
            it.win_mask = False
        self.ready_queue.extend(buf)
        self.stats["segments_flushed"] += 1

    @torch.inference_mode()
    def _eval_critic_queries_chunked(
        self,
        critic: CentralizedTeamCritic,
        team_samples: Sequence[Sample],
        critic_priv_list: Sequence[list[CommPrivateOption]],
        n_seats_flat: Sequence[int],
        acting_seats_flat: Sequence[int],
        seat_role_types_batch: Sequence[tuple[int, ...]],
        seat_role_eps_batch: Sequence[tuple[float, ...]],
        waiting_abs_flat: Sequence[tuple[bool, ...]],
        *,
        batch_size: int,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        use_packed: bool = True,
        critic_fwd_fn: Callable[..., Any] | None = None,
        sync_free: bool = False,
        pin_extras: bool = False,
        bucket_pad_mult: int = 0,
    ) -> np.ndarray:
        """Evaluate `critic` on arbitrary-length query list using length-sorted chunks of `batch_size`."""
        total = len(team_samples)
        if total == 0:
            return np.zeros(0, dtype=np.float32)
        dev = torch.device(device)
        use_cuda = dev.type == "cuda"
        use_bf16 = bool((bf16 and use_cuda) or any(p.dtype == torch.bfloat16 for p in critic.parameters()))
        bs = max(1, int(batch_size))

        # Sort by token count so every chunk has minimal padding in front-end & ValueModule!
        order = sorted(range(total), key=lambda idx: int(team_samples[idx].counts[0]))
        out = np.empty(total, dtype=np.float32)

        t_c0 = time.perf_counter()
        crit_was_train = critic.training
        critic.eval()
        try:
            for lo in range(0, total, bs):
                chunk_idx = order[lo : lo + bs]
                chunk_samples = [team_samples[i] for i in chunk_idx]
                team_batch_cpu = self.student_tok.collate(chunk_samples, pin_memory=use_cuda)
                crit_ex_cpu = collate_team_critic_extras(
                    [n_seats_flat[i] for i in chunk_idx],
                    [critic_priv_list[i] for i in chunk_idx],
                    self.student_tok.layout,
                    device=("cpu" if (sync_free and use_packed) else dev),
                    acting_seats=[acting_seats_flat[i] for i in chunk_idx],
                    seat_role_types_list=[seat_role_types_batch[i] for i in chunk_idx],
                    seat_role_eps_list=[seat_role_eps_batch[i] for i in chunk_idx],
                    waiting_seats_list=[waiting_abs_flat[i] for i in chunk_idx],
                    pin_memory=(use_cuda and bool(pin_extras)),
                )
                c_meta: CriticPackedMeta | None = None
                if sync_free and use_packed:
                    c_meta = precompute_critic_packed_meta(
                        chunk_samples,
                        crit_ex_cpu,
                        int(team_batch_cpu["tok_mask"].shape[1]),
                        int(team_batch_cpu["act_mask"].shape[1]),
                        g_in_combat_slot=int(critic.encoder._g_in_combat),
                        promote_powers=bool(critic.encoder.cfg.promote_powers),
                        pin_memory=use_cuda,
                        bucket_pad_mult=int(bucket_pad_mult),
                    ).to(dev, non_blocking=use_cuda)
                    crit_ex = crit_ex_cpu.to(dev)
                else:
                    crit_ex = crit_ex_cpu
                team_batch = batch_to_device(team_batch_cpu, dev, non_blocking=use_cuda)
                if critic_fwd_fn is not None:
                    c_out = critic_fwd_fn(team_batch, crit_ex, c_meta) if c_meta is not None else critic_fwd_fn(team_batch, crit_ex)
                elif use_packed:
                    crit_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic.parameters()))
                    c_out = forward_team_critic_packed(
                        critic, team_batch, crit_ex, meta=c_meta, bf16=crit_bf16, sync_free=sync_free
                    )
                else:
                    crit_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic.parameters()))
                    c_out = critic.forward(team_batch, crit_ex, bf16=crit_bf16)
                v_chunk = c_out.value.float().cpu().numpy()
                if not bool(np.isfinite(v_chunk).all()):
                    raise FloatingPointError("Non-finite CentralizedTeamCritic value during deferred rollout eval!")
                for pos, orig_i in enumerate(chunk_idx):
                    out[orig_i] = float(v_chunk[pos])
                self.stats["deferred_critic_batches"] += 1
        finally:
            critic.train(crit_was_train)
        self.stats["critic_infer_s"] += time.perf_counter() - t_c0
        return out

    @torch.inference_mode()
    def _eval_deferred_critic_and_finalize(
        self,
        critic: CentralizedTeamCritic,
        *,
        batch_size: int,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        use_packed: bool = True,
        current_update: int = 0,
        flush_active_segments: bool = True,
        critic_fwd_fn: Callable[..., Any] | None = None,
        sync_free: bool = False,
        pin_extras: bool = False,
        bucket_pad_mult: int = 0,
    ) -> int:
        """Batch-evaluate deferred critic values (length-sorted) and finalize all pending episodes & active segments."""
        all_batches: list[tuple[int, dict[str, Any]]] = []
        live_entries: list[tuple[tuple[int, int, int], list[MpPPOStepItem], int]] = []
        boot_team_samples: list[Sample] = []
        boot_priv_list: list[list[CommPrivateOption]] = []
        boot_n_seats: list[int] = []
        boot_acting_seats: list[int] = []
        boot_role_types: list[tuple[int, ...]] = []
        boot_role_eps: list[tuple[float, ...]] = []
        boot_waiting_abs: list[tuple[bool, ...]] = []

        if flush_active_segments:
            all_batches = self._collect_all_worker_batches()
            for wid, pkt in all_batches:
                self.stats["forced_skipped"] += int(pkt.get("forced_skipped", 0))
                pkt["forced_skipped"] = 0
                if "loss_pool_size" in pkt:
                    self._worker_pool_sizes[wid] = int(pkt["loss_pool_size"])
                    self.stats["loss_seed_pool_size"] = sum(self._worker_pool_sizes.values())
                fin_list = pkt.get("finished_eps", [])
                for ep in fin_list:
                    key = (wid, int(ep["slot"]), int(ep["ep_seq"]))
                    buf = self._ep_buffers.pop(key, None)
                    ep_roles = self._ep_roles.pop(key, None)
                    if bool(ep["dropped"]):
                        self.stats["episodes_dropped"] += 1
                        if buf:
                            self.stats["critic_skipped_dropped_steps"] += len(buf)
                        continue
                    self._record_completed_episode_stats(ep, ep_roles)
                    if buf:
                        self._pending_completed_eps.append((buf, ep, False, int(current_update)))
                pkt["finished_eps"] = []

            for wid, pkt in all_batches:
                s_blk: SampleBlock = pkt["s_blk"]
                team_blk: SampleBlock | None = pkt["team_blk"]
                team_map = pkt["team_map"]
                slot_ids = pkt["slot_ids"]
                ep_seqs = pkt["ep_seqs"]
                seats_arr = pkt["seats"]
                n_seats_arr = pkt["n_seats"]
                waiting_abs_list = pkt.get("waiting_abs_list")
                critic_priv_opts_list = pkt["critic_priv_opts_list"]
                prev_dense_rws = pkt["prev_dense_rws"]
                prev_r_progs = pkt.get("prev_r_progs")

                for i in range(len(s_blk)):
                    sid = int(slot_ids[i])
                    eseq = int(ep_seqs[i])
                    key = (wid, sid, eseq)
                    prev_buf = self._ep_buffers.get(key)
                    if not prev_buf:
                        continue
                    if self.cfg.reward_mode in ("dense", "spirenet", "dense_pbrs", "terminal_pbrs_hp"):
                        prev_buf[-1].reward += float(prev_dense_rws[i])
                        prev_dense_rws[i] = 0.0
                        if prev_r_progs is not None:
                            prev_buf[-1].r_prog += float(prev_r_progs[i])
                            prev_r_progs[i] = 0.0

                    ti = int(team_map[i])
                    ts = s_blk[i] if (ti < 0 or team_blk is None) else team_blk[ti]
                    ns = int(n_seats_arr[i])
                    seat_i = int(seats_arr[i])
                    if self._clean_aux:
                        ep_roles = [
                            SeatRoleSpec(seat=s_k, is_main=(s_k == 0), aux_type=AUX_CURRENT) for s_k in range(ns)
                        ]
                    else:
                        ep_roles = self._ep_roles.get(key)
                        if ep_roles is None:
                            ep_roles = [
                                SeatRoleSpec(seat=s_k, is_main=(s_k == 0), aux_type=AUX_CURRENT) for s_k in range(ns)
                            ]
                    seat_rt = tuple(aux_type_to_critic_role_id(r.aux_type) for r in ep_roles)
                    seat_re = tuple(float(r.eps) for r in ep_roles)

                    live_entries.append((key, prev_buf, seat_i))
                    boot_team_samples.append(ts)
                    boot_priv_list.append(critic_priv_opts_list[i])
                    boot_n_seats.append(ns)
                    boot_acting_seats.append(seat_i)
                    boot_role_types.append(seat_rt)
                    boot_role_eps.append(seat_re)
                    boot_waiting_abs.append(
                        waiting_abs_list[i] if waiting_abs_list is not None else tuple(False for _ in range(ns))
                    )

        # Gather all step items that need deferred critic values + live bootstrap queries into ONE unified pass
        step_items_to_eval: list[MpPPOStepItem] = []
        for buf, _ep, _mc, _upd in self._pending_completed_eps:
            step_items_to_eval.extend(buf)
        for _key, prev_buf, _seat_i in live_entries:
            step_items_to_eval.extend(prev_buf)

        n_steps_q = len(step_items_to_eval)
        n_boot_q = len(boot_team_samples)
        if n_steps_q + n_boot_q > 0:
            q_samples = [it.team_sample for it in step_items_to_eval] + boot_team_samples
            q_priv = [it.team_priv_opts for it in step_items_to_eval] + boot_priv_list
            q_ns = [it.n_seats for it in step_items_to_eval] + boot_n_seats
            q_act = [it.seat for it in step_items_to_eval] + boot_acting_seats
            q_rt = [it.seat_role_types for it in step_items_to_eval] + boot_role_types
            q_re = [it.seat_role_eps for it in step_items_to_eval] + boot_role_eps
            q_wait = [it.waiting_abs_seats for it in step_items_to_eval] + boot_waiting_abs

            v_all = self._eval_critic_queries_chunked(
                critic,
                q_samples,
                q_priv,
                q_ns,
                q_act,
                q_rt,
                q_re,
                q_wait,
                batch_size=batch_size,
                device=device,
                bf16=bf16,
                use_packed=use_packed,
                critic_fwd_fn=critic_fwd_fn,
                sync_free=sync_free,
                pin_extras=pin_extras,
                bucket_pad_mult=bucket_pad_mult,
            )
            for idx, it in enumerate(step_items_to_eval):
                it.value_old = float(v_all[idx])
            v_boot_np = v_all[n_steps_q:]
        else:
            v_boot_np = np.zeros(0, dtype=np.float32)

        # Finalize all completed episodes in FIFO order
        pending_eps = list(self._pending_completed_eps)
        self._pending_completed_eps.clear()
        for buf, ep, ep_mc, ep_upd in pending_eps:
            self._finalize_episode(buf, ep, use_mc_returns=ep_mc, current_update=ep_upd)

        # Finalize active segments with exact bootstrap V(s_next)
        flushed_steps = 0
        for j, (key, prev_buf, next_seat) in enumerate(live_entries):
            v_b = float(v_boot_np[j])
            self._finalize_segment(
                prev_buf,
                bootstrap_value=v_b,
                bootstrap_values_by_seat={int(next_seat): v_b},
                current_update=current_update,
            )
            flushed_steps += len(prev_buf)
            self._ep_buffers.pop(key, None)

        for wid, pkt in all_batches:
            self._stashed_batches[wid] = pkt
        return flushed_steps

    @torch.inference_mode()
    def _flush_active_segments(
        self,
        critic: CentralizedTeamCritic,
        *,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        use_packed: bool = True,
        current_update: int = 0,
        critic_fwd_fn: Callable[..., Any] | None = None,
        sync_free: bool = False,
        pin_extras: bool = False,
        bucket_pad_mult: int = 0,
    ) -> int:
        """Flush every ongoing episode's buffered steps as a truncated segment with exact critic V(s_next) bootstrap.

        Waits for all workers' post-step `BATCH` packets, attributes final step rewards `prev_dense_rws`,
        finalizes any newly completed episodes with `terminated=True`, evaluates `critic` ONCE on all live
        post-segment states for exact bootstrap values, and stashes those packets so the next `step_round`
        resumes seamlessly with zero dropped or duplicated frames.
        """
        dev = torch.device(device)
        use_cuda = dev.type == "cuda"
        use_bf16 = bool(bf16 and use_cuda)

        all_batches = self._collect_all_worker_batches()
        # 1. Process any episodes that terminated on the final step before the segment cut
        for wid, pkt in all_batches:
            self.stats["forced_skipped"] += int(pkt.get("forced_skipped", 0))
            pkt["forced_skipped"] = 0
            if "loss_pool_size" in pkt:
                self._worker_pool_sizes[wid] = int(pkt["loss_pool_size"])
                self.stats["loss_seed_pool_size"] = sum(self._worker_pool_sizes.values())
            fin_list = pkt.get("finished_eps", [])
            for ep in fin_list:
                key = (wid, int(ep["slot"]), int(ep["ep_seq"]))
                buf = self._ep_buffers.pop(key, None)
                ep_roles = self._ep_roles.pop(key, None)
                if bool(ep["dropped"]):
                    self.stats["episodes_dropped"] += 1
                    continue
                self._record_completed_episode_stats(ep, ep_roles)
                if buf:
                    self._finalize_episode(buf, ep, current_update=current_update)
            pkt["finished_eps"] = []

        # 2. Collect all live post-segment states whose episode has buffered steps
        live_entries: list[tuple[tuple[int, int, int], list[MpPPOStepItem], int]] = []
        team_samples: list[Sample] = []
        critic_priv_list: list[list[CommPrivateOption]] = []
        n_seats_flat: list[int] = []
        acting_seats_flat: list[int] = []
        seat_role_types_batch: list[tuple[int, ...]] = []
        seat_role_eps_batch: list[tuple[float, ...]] = []
        waiting_abs_flat: list[tuple[bool, ...]] = []

        for wid, pkt in all_batches:
            s_blk: SampleBlock = pkt["s_blk"]
            team_blk: SampleBlock | None = pkt["team_blk"]
            team_map = pkt["team_map"]
            slot_ids = pkt["slot_ids"]
            ep_seqs = pkt["ep_seqs"]
            seats_arr = pkt["seats"]
            n_seats_arr = pkt["n_seats"]
            waiting_abs_list = pkt.get("waiting_abs_list")
            critic_priv_opts_list = pkt["critic_priv_opts_list"]
            prev_dense_rws = pkt["prev_dense_rws"]
            prev_r_progs = pkt.get("prev_r_progs")

            for i in range(len(s_blk)):
                sid = int(slot_ids[i])
                eseq = int(ep_seqs[i])
                key = (wid, sid, eseq)
                prev_buf = self._ep_buffers.get(key)
                if not prev_buf:
                    continue
                # Attribute the boundary transition's exact step/PBRS/SpireNet reward BEFORE flushing,
                # and zero it in pkt so the next step_round does not double-count it.
                if self.cfg.reward_mode in ("dense", "spirenet", "dense_pbrs", "terminal_pbrs_hp"):
                    prev_buf[-1].reward += float(prev_dense_rws[i])
                    prev_dense_rws[i] = 0.0
                    if prev_r_progs is not None:
                        prev_buf[-1].r_prog += float(prev_r_progs[i])
                        prev_r_progs[i] = 0.0

                ti = int(team_map[i])
                ts = s_blk[i] if (ti < 0 or team_blk is None) else team_blk[ti]
                ns = int(n_seats_arr[i])
                seat_i = int(seats_arr[i])
                if self._clean_aux:
                    ep_roles = [
                        SeatRoleSpec(seat=s_k, is_main=(s_k == 0), aux_type=AUX_CURRENT) for s_k in range(ns)
                    ]
                else:
                    ep_roles = self._ep_roles.get(key)
                    if ep_roles is None:
                        ep_roles = [
                            SeatRoleSpec(seat=s_k, is_main=(s_k == 0), aux_type=AUX_CURRENT) for s_k in range(ns)
                        ]
                seat_rt = tuple(aux_type_to_critic_role_id(r.aux_type) for r in ep_roles)
                seat_re = tuple(float(r.eps) for r in ep_roles)

                live_entries.append((key, prev_buf, seat_i))
                team_samples.append(ts)
                critic_priv_list.append(critic_priv_opts_list[i])
                n_seats_flat.append(ns)
                acting_seats_flat.append(seat_i)
                seat_role_types_batch.append(seat_rt)
                seat_role_eps_batch.append(seat_re)
                waiting_abs_flat.append(
                    waiting_abs_list[i] if waiting_abs_list is not None else tuple(False for _ in range(ns))
                )

        # 3. Evaluate centralized critic ONCE on all live post-segment states for exact bootstrap V(s_next)
        flushed_steps = 0
        if live_entries:
            t_c0 = time.perf_counter()
            crit_was_train = critic.training
            critic.eval()
            try:
                team_batch_cpu = self.student_tok.collate(team_samples, pin_memory=use_cuda)
                crit_ex_cpu = collate_team_critic_extras(
                    n_seats_flat,
                    critic_priv_list,
                    self.student_tok.layout,
                    device=("cpu" if (sync_free and use_packed) else dev),
                    acting_seats=acting_seats_flat,
                    seat_role_types_list=seat_role_types_batch,
                    seat_role_eps_list=seat_role_eps_batch,
                    waiting_seats_list=waiting_abs_flat,
                    pin_memory=(use_cuda and bool(pin_extras)),
                )
                c_meta_fl: CriticPackedMeta | None = None
                if sync_free and use_packed:
                    c_meta_fl = precompute_critic_packed_meta(
                        team_samples,
                        crit_ex_cpu,
                        int(team_batch_cpu["tok_mask"].shape[1]),
                        int(team_batch_cpu["act_mask"].shape[1]),
                        g_in_combat_slot=int(critic.encoder._g_in_combat),
                        promote_powers=bool(critic.encoder.cfg.promote_powers),
                        pin_memory=use_cuda,
                        bucket_pad_mult=int(bucket_pad_mult),
                    ).to(dev, non_blocking=use_cuda)
                    crit_ex = crit_ex_cpu.to(dev)
                else:
                    crit_ex = crit_ex_cpu
                team_batch = batch_to_device(team_batch_cpu, dev, non_blocking=use_cuda)
                if critic_fwd_fn is not None:
                    c_out = critic_fwd_fn(team_batch, crit_ex, c_meta_fl) if c_meta_fl is not None else critic_fwd_fn(team_batch, crit_ex)
                elif use_packed:
                    crit_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic.parameters()))
                    c_out = forward_team_critic_packed(
                        critic, team_batch, crit_ex, meta=c_meta_fl, bf16=crit_bf16, sync_free=sync_free
                    )
                else:
                    crit_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic.parameters()))
                    c_out = critic.forward(team_batch, crit_ex, bf16=crit_bf16)
                v_boot_np = c_out.value.float().cpu().numpy()
            finally:
                critic.train(crit_was_train)
            self.stats["critic_infer_s"] += time.perf_counter() - t_c0

            if not bool(np.isfinite(v_boot_np).all()):
                raise FloatingPointError("Non-finite CentralizedTeamCritic bootstrap value during segment flush!")

            for j, (key, prev_buf, next_seat) in enumerate(live_entries):
                v_b = float(v_boot_np[j])
                self._finalize_segment(
                    prev_buf,
                    bootstrap_value=v_b,
                    bootstrap_values_by_seat={int(next_seat): v_b},
                    current_update=current_update,
                )
                flushed_steps += len(prev_buf)
                self._ep_buffers.pop(key, None)

        # 4. Stash packets so the next step_round immediately steps from these exact post-segment observations
        for wid, pkt in all_batches:
            self._stashed_batches[wid] = pkt
        return flushed_steps

    def _finalize_episode(
        self,
        buf: list[MpPPOStepItem],
        ep: Mapping[str, Any],
        *,
        use_mc_returns: bool = False,
        current_update: int = 0,
    ) -> None:
        if not buf:
            return
        outcome = str(ep["outcome"])
        res_name = str(ep["result_name"])
        is_step_cap = res_name == "STEP_CAP"
        is_win = outcome == "win"

        if self.cfg.reward_mode == "terminal":
            for it in buf:
                it.reward = 0.0
            if outcome == "win":
                buf[-1].reward = float(self.cfg.win_reward)
                terminated = True
                win_mask = True
            elif outcome == "loss":
                buf[-1].reward = float(self.cfg.loss_reward)
                terminated = True
                win_mask = True
            elif is_step_cap and self.cfg.step_cap_as_loss:
                buf[-1].reward = float(self.cfg.loss_reward)
                terminated = True
                win_mask = True
            else:
                buf[-1].reward = 0.0
                terminated = False
                win_mask = False
        elif self.cfg.reward_mode == "terminal_pbrs_hp":
            # Terminal win/loss reward + telescoping PBRS increments accumulated on each step
            buf[-1].reward += float(ep.get("term_reward", 0.0))
            if outcome == "win":
                buf[-1].reward += float(self.cfg.win_reward)
                terminated = True
                win_mask = True
            elif outcome == "loss":
                buf[-1].reward += float(self.cfg.loss_reward)
                terminated = True
                win_mask = True
            elif is_step_cap and self.cfg.step_cap_as_loss:
                buf[-1].reward += float(self.cfg.loss_reward)
                terminated = True
                win_mask = True
            else:
                terminated = False
                win_mask = False
        else:
            buf[-1].reward += float(ep.get("term_reward", 0.0))
            buf[-1].r_prog += float(ep.get("term_r_prog", 0.0))
            terminated = (outcome in ("win", "loss")) or (is_step_cap and self.cfg.step_cap_as_loss)
            win_mask = terminated

        seats_arr = np.asarray([it.seat for it in buf], dtype=np.int64)
        rewards_raw = np.asarray([it.reward for it in buf], dtype=np.float32)
        r_prog_arr = np.asarray([it.r_prog for it in buf], dtype=np.float32)
        sh_scale = self._shaping_scale_for(current_update)
        rewards_arr = apply_shaping_fade_to_rewards(rewards_raw, r_prog_arr, sh_scale)
        values_arr = np.asarray([it.value_old for it in buf], dtype=np.float32)
        combat_ids_arr = np.asarray([it.combat_id for it in buf], dtype=np.int64)
        boot_v = 0.0 if terminated else float(values_arr[-1])
        gae_g = self._eff_gae_gamma()
        if use_mc_returns:
            ret_arr = compute_mc_returns(
                rewards_arr,
                gamma=gae_g,
                bootstrap_value=boot_v,
            )
            adv_arr = (ret_arr - values_arr).astype(np.float32)
        else:
            adv_arr, ret_arr = compute_mp_gae(
                seats_arr,
                rewards_arr,
                values_arr,
                terminated=terminated,
                gamma=gae_g,
                lam=float(self.cfg.gae_lam),
                bootstrap_value=boot_v,
                gae_mode=str(self.cfg.gae_mode),
                combat_ids=combat_ids_arr,
                n_seats=int(buf[0].n_seats),
                lam_macro=self.cfg.gae_lam_macro,
                use_seat_trace_decay=bool(self.cfg.use_seat_trace_decay),
            )
        win_f = 1.0 if is_win else 0.0
        for i, it in enumerate(buf):
            it.reward = float(rewards_arr[i])
            it.advantage = float(adv_arr[i])
            it.ret = float(ret_arr[i])
            it.win = win_f
            it.win_mask = win_mask
        self.ready_queue.extend(buf)

    @torch.inference_mode()
    def step_round(
        self,
        student: MultiSeatSpireStudent,
        critic: CentralizedTeamCritic,
        *,
        ref_student: MultiSeatSpireStudent | None = None,
        old_ckpt_pool: OldCkptPoolProtocol | None = None,
        compute_ref_probs: bool = True,
        compute_ref_mp: bool = False,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        policy_temp: float = 0.85,
        vote_policy_temp: float | None = None,
        use_packed: bool = True,
        max_workers_per_batch: int | None = None,
        calibration_out: list[tuple[Sample, SingleSeatExtras]] | None = None,
        current_update: int = 0,
        use_mc_returns: bool = False,
        defer_critic: bool = False,
        actor_fwd_fn: Callable[..., Any] | None = None,
        critic_fwd_fn: Callable[..., Any] | None = None,
        sync_free: bool = False,
        pin_extras: bool = False,
        bucket_pad_mult: int = 0,
        critic_share_actor_trunk: bool = False,
    ) -> int:
        """Run ONE batched CTDE rollout round (Actor + optional inline Critic + optional Ref pi_0)."""
        dev = torch.device(device)
        use_cuda = dev.type == "cuda"
        use_bf16 = bool(bf16 and use_cuda)
        eff_vote_temp = float(self.cfg.vote_policy_temp if vote_policy_temp is None else vote_policy_temp)
        batches = self._poll_ready_batches(max_workers_per_batch=max_workers_per_batch)

        # 1. Process finished episodes first (drop ABORTED, finalize clean episodes with GAE or MC returns)
        for wid, pkt in batches:
            self.stats["forced_skipped"] += int(pkt.get("forced_skipped", 0))
            if "loss_pool_size" in pkt:
                self._worker_pool_sizes[wid] = int(pkt["loss_pool_size"])
                self.stats["loss_seed_pool_size"] = sum(self._worker_pool_sizes.values())
            for ep in pkt.get("finished_eps", []):
                key = (wid, int(ep["slot"]), int(ep["ep_seq"]))
                buf = self._ep_buffers.pop(key, None)
                ep_roles = self._ep_roles.pop(key, None)
                if bool(ep["dropped"]):
                    self.stats["episodes_dropped"] += 1
                    if defer_critic and buf:
                        self.stats["critic_skipped_dropped_steps"] += len(buf)
                    continue
                self._record_completed_episode_stats(ep, ep_roles)
                if buf:
                    if defer_critic:
                        self._pending_completed_eps.append((buf, ep, bool(use_mc_returns), int(current_update)))
                    else:
                        self._finalize_episode(
                            buf, ep, use_mc_returns=use_mc_returns, current_update=int(current_update)
                        )

        # 2. Unpack ready slots
        s_samples: list[Sample] = []
        team_samples: list[Sample] = []
        extras_list: list[SingleSeatExtras] = []
        critic_priv_list: list[list[CommPrivateOption]] = []
        n_seats_flat: list[int] = []
        acting_seats_flat: list[int] = []
        seat_role_types_batch: list[tuple[int, ...]] = []
        seat_role_eps_batch: list[tuple[float, ...]] = []
        waiting_abs_flat: list[tuple[bool, ...]] = []
        n_sh_flat: list[int] = []
        wait_legal_flat: list[bool] = []
        mp_excl_dec_flat: list[bool] = []
        mp_excl_act_flat: list[np.ndarray] = []
        is_vote_exp_flat: list[bool] = []
        row_temps_flat: list[float] = []
        row_eps_flat: list[float] = []
        frame_kinds_flat: list[int] = []
        combat_ids_flat: list[int] = []
        step_in_ep_flat: list[int] = []
        is_replay_flat: list[bool] = []
        atk_masks_flat: list[np.ndarray | None] = []
        def_masks_flat: list[np.ndarray | None] = []
        role_list: list[SeatRoleSpec] = []
        meta_rows: list[tuple[int, int, int, int, int, bool, str, bool, int, bool]] = []
        # (wid, slot_id, ep_seq, seat, n_seats, comm_on, char_name, is_ooc, n_sh, has_wait)

        use_wait_slot = bool(self.cfg.enable_wait)
        combat_temp_cfg = self.cfg.combat_temperature
        ooc_temp_cfg = self.cfg.ooc_temperature
        vote_eps_cfg = max(0.0, float(self.cfg.mp_vote_explore_eps))
        wait_eps_cfg = max(0.0, float(self.cfg.mp_wait_explore_eps))
        eps_tbl = self._eps_table
        for wid, pkt in batches:
            s_blk: SampleBlock = pkt["s_blk"]
            team_blk: SampleBlock | None = pkt["team_blk"]
            team_map = pkt["team_map"]
            slot_ids = pkt["slot_ids"]
            ep_seqs = pkt["ep_seqs"]
            seats_arr = pkt["seats"]
            n_seats_arr = pkt["n_seats"]
            comm_modes = pkt["comm_modes"]
            comm_ons = pkt["comm_ons"]
            char_names = pkt["char_names"]
            is_ooc_arr = pkt["is_ooc"]
            n_actions_arr = pkt["n_actions"]
            has_wait_arr = pkt["has_wait"]
            waiting_rel_list = pkt["waiting_rel_list"]
            waiting_abs_list = pkt.get("waiting_abs_list")
            wait_streak_arr = pkt["wait_streak"]
            max_wait_streak_arr = pkt["max_wait_streak"]
            mp_excl_dec_arr = pkt["mp_excl_dec"]
            mp_excl_act_list = pkt["mp_excl_act_list"]
            is_vote_exp_arr = pkt["is_vote_explore"]
            atk_mask_list = pkt["atk_mask_list"]
            def_mask_list = pkt["def_mask_list"]
            actor_comm_opts_list = pkt["actor_comm_opts_list"]
            critic_priv_opts_list = pkt["critic_priv_opts_list"]
            prev_dense_rws = pkt["prev_dense_rws"]
            prev_r_progs = pkt.get("prev_r_progs")
            frame_kinds_arr = pkt.get("frame_kinds")
            combat_ids_arr = pkt.get("combat_ids")
            step_in_ep_arr = pkt.get("step_in_ep")
            is_replays_arr = pkt.get("is_replays")
            n_old_live = len(old_ckpt_pool) if old_ckpt_pool is not None else 0

            for i in range(len(s_blk)):
                sid = int(slot_ids[i])
                eseq = int(ep_seqs[i])
                key = (wid, sid, eseq)
                # Attribute any accumulated dense / SpireNet / PBRS / auxiliary treasure reward from the previous decision
                if (
                    self.cfg.reward_mode in ("dense", "spirenet", "dense_pbrs", "terminal_pbrs_hp")
                    or float(self.cfg.treasure_collision_penalty) > 0.0
                ):
                    prev_buf = self._ep_buffers.get(key)
                    if prev_buf:
                        prev_buf[-1].reward += float(prev_dense_rws[i])
                        if prev_r_progs is not None:
                            prev_buf[-1].r_prog += float(prev_r_progs[i])

                ss = s_blk[i]
                ti = int(team_map[i])
                ts = ss if (ti < 0 or team_blk is None) else team_blk[ti]
                seat_i = int(seats_arr[i])
                ns = int(n_seats_arr[i])
                c_on = bool(comm_ons[i])
                na = int(n_actions_arr[i])
                hw = bool(has_wait_arr[i]) and use_wait_slot
                se = SingleSeatExtras(
                    acting_seat=0,  # ego_frame always rotates viewer -> seat 0
                    n_seats=ns,
                    comm_mode=int(comm_modes[i]),
                    seat_action_mask=np.ones(na, dtype=np.bool_),
                    wait_legal=(hw if use_wait_slot else None),
                    comm_options=actor_comm_opts_list[i] if c_on else [],
                    waiting_rel_seats=waiting_rel_list[i],
                    wait_streak=int(wait_streak_arr[i]),
                    max_wait_streak=int(max_wait_streak_arr[i]),
                )
                if calibration_out is not None and hw:
                    calibration_out.append((ss, se))
                if self._clean_aux:
                    ep_roles = [
                        SeatRoleSpec(seat=s_k, is_main=(s_k == 0), aux_type=AUX_CURRENT) for s_k in range(ns)
                    ]
                    role = ep_roles[seat_i]
                else:
                    ep_roles = self._ep_roles.get(key)
                    if ep_roles is None:
                        ep_roles = sample_episode_roles(ns, self._rng, self.cfg.aux_cfg, n_old_ckpts=n_old_live)
                        self._ep_roles[key] = ep_roles
                    role = ep_roles[seat_i]
                seat_rt = tuple(aux_type_to_critic_role_id(r.aux_type) for r in ep_roles)
                seat_re = tuple(float(r.eps) for r in ep_roles)

                v_exp = bool(is_vote_exp_arr[i])
                mp_dec_i = bool(mp_excl_dec_arr[i])
                fk_i = int(frame_kinds_arr[i]) if frame_kinds_arr is not None else -1
                cid_i = int(combat_ids_arr[i]) if combat_ids_arr is not None else -1
                in_combat_i = not bool(is_ooc_arr[i])

                # Per-step behavior temperature (SpireNet combat_temperature vs OOC vs vote screen)
                if v_exp and eff_vote_temp > 0.0:
                    r_temp = eff_vote_temp
                elif (in_combat_i or fk_i in COMBAT_KINDS) and combat_temp_cfg is not None:
                    r_temp = float(combat_temp_cfg)
                elif (not in_combat_i) and ooc_temp_cfg is not None:
                    r_temp = float(ooc_temp_cfg)
                else:
                    r_temp = float(policy_temp)

                # Per-step legal-uniform exploration epsilon (`exploration_by_kind` + MP vote/WAIT)
                r_eps = float(eps_tbl[fk_i]) if (0 <= fk_i < len(eps_tbl)) else 0.0
                if (mp_dec_i or v_exp) and vote_eps_cfg > 0.0:
                    r_eps = max(r_eps, vote_eps_cfg)
                if hw and wait_eps_cfg > 0.0:
                    r_eps = max(r_eps, wait_eps_cfg)

                mp_ex_sh = np.asarray(mp_excl_act_list[i][:na], dtype=np.bool_)
                if use_wait_slot:
                    mp_ex_full = np.concatenate([mp_ex_sh, np.array([True], dtype=np.bool_)])
                else:
                    mp_ex_full = mp_ex_sh

                role_list.append(role)
                s_samples.append(ss)
                team_samples.append(ts)
                extras_list.append(se)
                critic_priv_list.append(critic_priv_opts_list[i])
                n_seats_flat.append(ns)
                acting_seats_flat.append(seat_i)
                seat_role_types_batch.append(seat_rt)
                seat_role_eps_batch.append(seat_re)
                waiting_abs_flat.append(
                    waiting_abs_list[i] if waiting_abs_list is not None else tuple(False for _ in range(ns))
                )
                n_sh_flat.append(na)
                wait_legal_flat.append(hw)
                mp_excl_dec_flat.append(mp_dec_i)
                mp_excl_act_flat.append(mp_ex_full)
                is_vote_exp_flat.append(v_exp)
                row_temps_flat.append(r_temp)
                row_eps_flat.append(r_eps)
                frame_kinds_flat.append(fk_i)
                combat_ids_flat.append(cid_i)
                step_in_ep_flat.append(int(step_in_ep_arr[i]) if step_in_ep_arr is not None else 0)
                is_replay_flat.append(bool(is_replays_arr[i]) if is_replays_arr is not None else False)
                atk_masks_flat.append(atk_mask_list[i])
                def_masks_flat.append(def_mask_list[i])
                meta_rows.append(
                    (wid, sid, eseq, seat_i, ns, c_on, str(char_names[i]), bool(is_ooc_arr[i]), na, hw)
                )

        B = len(s_samples)
        if B == 0:
            return 0

        # 3. Batched Actor forward + per-seat CycleBan mask + action sampling
        t_a0 = time.perf_counter()
        stu_was_train = student.training
        student.eval()
        shared_trunk_pack: dict[str, Any] | None = None
        a_meta: MpPackedMeta | None = None
        use_share_trunk = bool(critic_share_actor_trunk) and use_packed and (not defer_critic) and bool(critic.freeze_backbone)
        share_layer_idx: int | None = None
        if use_share_trunk:
            n_blk = len(student.base.blocks)
            unfreeze_k = max(0, min(int(getattr(critic, "unfreeze_top_k", 0)), n_blk))
            share_layer_idx = n_blk - unfreeze_k
        try:
            seat_batch_cpu = self.student_tok.collate(s_samples, pin_memory=use_cuda)
            a_pad = int(seat_batch_cpu["act_mask"].shape[1])
            mp_ex_cpu = collate_mp_extras(
                extras_list,
                self.student_tok.layout,
                a_pad,
                device=("cpu" if (sync_free and use_packed) else dev),
                force_wait_slot=use_wait_slot,
                pin_memory=(use_cuda and bool(pin_extras)),
            )
            if sync_free and use_packed:
                a_meta = precompute_mp_packed_meta(
                    s_samples,
                    mp_ex_cpu,
                    int(seat_batch_cpu["tok_mask"].shape[1]),
                    a_pad,
                    g_in_combat_slot=int(student.base._g_in_combat),
                    promote_powers=bool(student.base.cfg.promote_powers),
                    pin_memory=use_cuda,
                    bucket_pad_mult=int(bucket_pad_mult),
                ).to(dev, non_blocking=use_cuda)
                mp_ex = mp_ex_cpu.to(dev)
            else:
                mp_ex = mp_ex_cpu
            seat_batch = batch_to_device(seat_batch_cpu, dev, non_blocking=use_cuda)
            if actor_fwd_fn is not None and share_layer_idx is None:
                s_logits = actor_fwd_fn(seat_batch, mp_ex, a_meta) if a_meta is not None else actor_fwd_fn(seat_batch, mp_ex)
            elif use_packed:
                stu_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in student.parameters()))
                if share_layer_idx is not None:
                    s_logits, _, _, shared_trunk_pack = forward_mp_student_packed(
                        student,
                        seat_batch,
                        mp_ex,
                        meta=a_meta,
                        bf16=stu_bf16,
                        sync_free=sync_free,
                        return_hidden_after_layer=share_layer_idx,
                    )
                else:
                    s_logits, _, _ = forward_mp_student_packed(
                        student, seat_batch, mp_ex, meta=a_meta, bf16=stu_bf16, sync_free=sync_free
                    )
            else:
                stu_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in student.parameters()))
                s_logits = student.policy(seat_batch, mp_ex, bf16=stu_bf16)

            legal_mask = build_mp_legal_mask(
                s_samples,
                n_sh_flat,
                a_pad,
                wait_legal_list=(wait_legal_flat if use_wait_slot else None),
                device=dev,
                pin=use_cuda,
            )
            masked_logits = s_logits.float().masked_fill(~legal_mask, float("-inf"))
            n_legal_np = legal_mask.sum(dim=-1).cpu().numpy()

            any_aux = any(r.aux_type != AUX_CURRENT for r in role_list)
            any_eps = any(re_v > 0.0 for re_v in row_eps_flat)
            if not any_aux:
                if any(abs(rt - float(policy_temp)) > 1e-6 for rt in row_temps_flat):
                    t_arg: float | Tensor = torch.tensor(row_temps_flat, device=dev, dtype=torch.float32)
                else:
                    t_arg = float(policy_temp)
                eps_arg: float | Tensor = (
                    torch.tensor(row_eps_flat, device=dev, dtype=torch.float32) if any_eps else 0.0
                )
                acts_gpu, logp_gpu, maxp_gpu = sample_actions_logp_and_maxp(
                    masked_logits, temp=t_arg, eps=eps_arg
                )
                chosen_col_np = acts_gpu.cpu().numpy()
                logp_old_np = logp_gpu.cpu().numpy()
                beh_max_prob_np = maxp_gpu.cpu().numpy()
                is_rep_np = np.zeros(B, dtype=np.bool_)
            else:
                logits_np = masked_logits.cpu().numpy()
                old_logits_by_row: dict[int, np.ndarray] = {}
                if old_ckpt_pool is not None and len(old_ckpt_pool) > 0:
                    row_pool_pairs = [
                        (i, r.old_ckpt_idx)
                        for i, r in enumerate(role_list)
                        if r.aux_type == AUX_OLD_CKPT and r.old_ckpt_idx >= 0
                    ]
                    if row_pool_pairs:
                        raw_old_map = old_ckpt_pool.infer_batch_grouped(
                            s_samples,
                            extras_list,
                            row_pool_pairs,
                            self.student_tok,
                            force_wait_slot=use_wait_slot,
                            bf16=use_bf16,
                            use_packed=use_packed,
                        )
                        for orig_i, raw_old_z in raw_old_map.items():
                            # Apply post-CycleBan mask to SpireHost columns [0..n_sh-1] (never masks WAIT)
                            masked_old = apply_external_cycle_ban(
                                raw_old_z, s_samples[orig_i].history, n_sh_flat[orig_i]
                            )
                            if use_wait_slot and not wait_legal_flat[orig_i] and len(masked_old) > n_sh_flat[orig_i]:
                                masked_old[n_sh_flat[orig_i]] = -np.inf
                            old_logits_by_row[orig_i] = masked_old.astype(np.float32)

                chosen_col_np = np.empty(B, dtype=np.int64)
                logp_old_np = np.empty(B, dtype=np.float32)
                beh_max_prob_np = np.empty(B, dtype=np.float32)
                is_rep_np = np.zeros(B, dtype=np.bool_)
                for i, role in enumerate(role_list):
                    na_i = n_sh_flat[i]
                    if use_wait_slot:
                        row_z = np.concatenate([logits_np[i, :na_i], logits_np[i, a_pad : a_pad + 1]])
                    else:
                        row_z = logits_np[i, :na_i]
                    act_local, lp_i, rep_i = select_action_with_aux(
                        row_z,
                        role,
                        self._rng,
                        aux_cfg=self.cfg.aux_cfg,
                        old_logits=old_logits_by_row.get(i),
                        policy_temp=float(row_temps_flat[i]),
                        behavior_eps=float(row_eps_flat[i]),
                        wait_col_idx=(na_i if use_wait_slot else None),
                        attack_act_mask=atk_masks_flat[i],
                        defend_act_mask=def_masks_flat[i],
                    )
                    chosen_col_np[i] = a_pad if (use_wait_slot and act_local == na_i) else act_local
                    logp_old_np[i] = float(lp_i)
                    # Compute exact state max probability under current policy's behavior distribution
                    fin_m = np.isfinite(row_z)
                    if bool(fin_m.any()):
                        rt_i = max(1e-6, float(row_temps_flat[i]))
                        z_s = (row_z[fin_m] / rt_i).astype(np.float64)
                        z_s = z_s - z_s.max()
                        p_s = np.exp(z_s)
                        p_s /= max(float(p_s.sum()), 1e-12)
                        eps_i = max(0.0, min(1.0 - 1e-7, float(row_eps_flat[i])))
                        if eps_i > 0.0:
                            p_s = (1.0 - eps_i) * p_s + eps_i / float(len(p_s))
                        beh_max_prob_np[i] = float(p_s.max())
                    else:
                        beh_max_prob_np[i] = 1.0
                    is_rep_np[i] = bool(rep_i)
        finally:
            student.train(stu_was_train)
        self.stats["actor_infer_s"] += time.perf_counter() - t_a0

        # 4. Dispatch actions back to workers IMMEDIATELY so C# SpireHosts step while GPU runs Critic & Ref pi_0!
        acts_per_worker: dict[int, list[tuple[int, int]]] = {}
        local_actions: list[int] = []
        for i, m in enumerate(meta_rows):
            col = int(chosen_col_np[i])
            na_i = m[8]
            if m[9]:
                self.stats["wait_legal_steps"] += 1
            if is_vote_exp_flat[i]:
                self.stats["vote_explore_steps"] += 1
            if use_wait_slot and col == a_pad:
                worker_act = WAIT_ACTION
                local_act = na_i
                self.stats["wait_actions"] += 1
            else:
                worker_act = col
                local_act = col
            local_actions.append(local_act)
            acts_per_worker.setdefault(m[0], []).append((m[1], worker_act))
        for wid, act_pairs in acts_per_worker.items():
            self.conns[wid].send(("STEP", act_pairs, int(current_update)))

        # 5. Batched Centralized Critic forward (ViewMode.TEAM + ALL seats' critic_private_screens + privileged roles!)
        if defer_critic:
            v_old_np = np.zeros(B, dtype=np.float32)
        else:
            t_c0 = time.perf_counter()
            crit_was_train = critic.training
            critic.eval()
            try:
                if shared_trunk_pack is not None:
                    crit_ex = collate_team_critic_extras(
                        n_seats_flat,
                        critic_priv_list,
                        self.student_tok.layout,
                        device=dev,
                        acting_seats=acting_seats_flat,
                        seat_role_types_list=seat_role_types_batch,
                        seat_role_eps_list=seat_role_eps_batch,
                        waiting_seats_list=waiting_abs_flat,
                        pin_memory=(use_cuda and bool(pin_extras)),
                    )
                    crit_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic.parameters()))
                    c_out = forward_team_critic_packed(
                        critic,
                        seat_batch,
                        crit_ex,
                        bf16=crit_bf16,
                        sync_free=sync_free,
                        shared_trunk_pack=shared_trunk_pack,
                    )
                else:
                    team_batch_cpu = self.student_tok.collate(team_samples, pin_memory=use_cuda)
                    crit_ex_cpu = collate_team_critic_extras(
                        n_seats_flat,
                        critic_priv_list,
                        self.student_tok.layout,
                        device=("cpu" if (sync_free and use_packed) else dev),
                        acting_seats=acting_seats_flat,
                        seat_role_types_list=seat_role_types_batch,
                        seat_role_eps_list=seat_role_eps_batch,
                        waiting_seats_list=waiting_abs_flat,
                        pin_memory=(use_cuda and bool(pin_extras)),
                    )
                    c_meta_r: CriticPackedMeta | None = None
                    if sync_free and use_packed:
                        c_meta_r = precompute_critic_packed_meta(
                            team_samples,
                            crit_ex_cpu,
                            int(team_batch_cpu["tok_mask"].shape[1]),
                            int(team_batch_cpu["act_mask"].shape[1]),
                            g_in_combat_slot=int(critic.encoder._g_in_combat),
                            promote_powers=bool(critic.encoder.cfg.promote_powers),
                            pin_memory=use_cuda,
                            bucket_pad_mult=int(bucket_pad_mult),
                        ).to(dev, non_blocking=use_cuda)
                        crit_ex = crit_ex_cpu.to(dev)
                    else:
                        crit_ex = crit_ex_cpu
                    team_batch = batch_to_device(team_batch_cpu, dev, non_blocking=use_cuda)
                    if critic_fwd_fn is not None:
                        c_out = critic_fwd_fn(team_batch, crit_ex, c_meta_r) if c_meta_r is not None else critic_fwd_fn(team_batch, crit_ex)
                    elif use_packed:
                        crit_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic.parameters()))
                        c_out = forward_team_critic_packed(
                            critic, team_batch, crit_ex, meta=c_meta_r, bf16=crit_bf16, sync_free=sync_free
                        )
                    else:
                        crit_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in critic.parameters()))
                        c_out = critic.forward(team_batch, crit_ex, bf16=crit_bf16)
                v_old_np = c_out.value.float().cpu().numpy()
            finally:
                critic.train(crit_was_train)
            self.stats["critic_infer_s"] += time.perf_counter() - t_c0

            if not bool(np.isfinite(v_old_np).all()):
                raise FloatingPointError("Non-finite CentralizedTeamCritic value during rollout!")

        # 6. Optional frozen initial policy pi_0 forward for Solo-Subspace & MP-Action Reverse-KL anchors
        ref_probs_list: list[np.ndarray | None] = [None] * B
        ref_mp_mass_list: list[float] = [-1.0] * B
        ref_probs_full_list: list[np.ndarray | None] = [None] * B
        if ref_student is not None and (compute_ref_probs or compute_ref_mp):
            t_r0 = time.perf_counter()
            ref_student.eval()
            ref_bf16 = bool(use_bf16 or any(p.dtype == torch.bfloat16 for p in ref_student.parameters()))
            if use_packed:
                r_logits, _, _ = forward_mp_student_packed(
                    ref_student, seat_batch, mp_ex, meta=a_meta, bf16=ref_bf16, sync_free=sync_free
                )
            else:
                r_logits = ref_student.policy(seat_batch, mp_ex, bf16=ref_bf16)

            # Build solo-subspace mask `sub_mask = legal_mask & kl_action_mask` (exempts WAIT, votes, MEND,
            # ally-targeted actions, and MultiplayerOnly cards!)
            legal_mask_np = legal_mask.cpu().numpy()
            sub_mask_np = legal_mask_np.copy()
            for i in range(B):
                na_i = n_sh_flat[i]
                if mp_excl_dec_flat[i]:
                    sub_mask_np[i, :] = False
                else:
                    ex_row = mp_excl_act_flat[i]
                    if na_i > 0:
                        sub_mask_np[i, :na_i] &= ~ex_row[:na_i]
                    if use_wait_slot:
                        sub_mask_np[i, a_pad] = False
            if compute_ref_probs:
                sub_mask = torch.from_numpy(sub_mask_np).to(device=dev)
                r_masked = r_logits.float().masked_fill(~sub_mask, float("-inf"))
                r_fin = torch.isfinite(r_masked).any(dim=-1, keepdim=True)
                r_safe = torch.where(
                    r_fin,
                    r_masked,
                    torch.where(sub_mask, torch.zeros_like(r_masked), torch.full_like(r_masked, float("-inf"))),
                )
                r_probs_np = torch.where(sub_mask, torch.softmax(r_safe, dim=-1), torch.zeros_like(r_safe)).cpu().numpy()
                for i in range(B):
                    na_i = n_sh_flat[i]
                    if use_wait_slot:
                        rp = np.concatenate([r_probs_np[i, :na_i], r_probs_np[i, a_pad : a_pad + 1]]).astype(np.float32)
                    else:
                        rp = np.ascontiguousarray(r_probs_np[i, :na_i], dtype=np.float32)
                    ref_probs_list[i] = rp

            if compute_ref_mp:
                r_full_masked = r_logits.float().masked_fill(~legal_mask, float("-inf"))
                r_full_fin = torch.isfinite(r_full_masked).any(dim=-1, keepdim=True)
                r_full_safe = torch.where(
                    r_full_fin,
                    r_full_masked,
                    torch.where(legal_mask, torch.zeros_like(r_full_masked), torch.full_like(r_full_masked, float("-inf"))),
                )
                r_full_np = torch.where(
                    legal_mask, torch.softmax(r_full_safe, dim=-1), torch.zeros_like(r_full_safe)
                ).cpu().numpy()
                for i in range(B):
                    mp_m_row = legal_mask_np[i] & (~sub_mask_np[i])
                    has_s_i = bool(sub_mask_np[i].any())
                    has_m_i = bool(mp_m_row.any())
                    if has_s_i and has_m_i:
                        ref_mp_mass_list[i] = float(r_full_np[i, mp_m_row].sum())
                    elif (not has_s_i) and int(mp_m_row.sum()) >= 2:
                        na_i = n_sh_flat[i]
                        if use_wait_slot:
                            rpf = np.concatenate([r_full_np[i, :na_i], r_full_np[i, a_pad : a_pad + 1]]).astype(np.float32)
                        else:
                            rpf = np.ascontiguousarray(r_full_np[i, :na_i], dtype=np.float32)
                        ref_probs_full_list[i] = rpf
            self.stats["ref_infer_s"] += time.perf_counter() - t_r0

        # 7. Buffer steps into per-episode buffers (released ONLY on clean episode completion)
        for i, m in enumerate(meta_rows):
            wid, sid, eseq, seat, ns, c_on, ch, is_ooc, na, hw = m
            role = role_list[i]
            item = MpPPOStepItem(
                seat=seat,
                n_seats=ns,
                character=ch,
                comm_on=c_on,
                is_ooc=is_ooc,
                is_main_seat=role.is_main,
                is_replaced=bool(is_rep_np[i]),
                aux_type=role.aux_type,
                seat_sample=s_samples[i],
                seat_extras=extras_list[i],
                team_sample=team_samples[i],
                team_priv_opts=critic_priv_list[i],
                n_actions=na,
                has_wait=hw,
                action=local_actions[i],
                n_legal=int(n_legal_np[i]),
                logp_old=float(logp_old_np[i]),
                value_old=float(v_old_np[i]),
                ref_probs=ref_probs_list[i],
                ref_mp_mass=float(ref_mp_mass_list[i]),
                ref_probs_full=ref_probs_full_list[i],
                mp_exclusive_decision=mp_excl_dec_flat[i],
                mp_exclusive_action_mask=mp_excl_act_flat[i],
                is_vote_explore=is_vote_exp_flat[i],
                behavior_temp=float(row_temps_flat[i]),
                behavior_eps=float(row_eps_flat[i]),
                beh_max_prob=float(beh_max_prob_np[i]),
                frame_kind=int(frame_kinds_flat[i]),
                combat_id=int(combat_ids_flat[i]),
                step_in_ep=int(step_in_ep_flat[i]),
                is_replay=bool(is_replay_flat[i]),
                seat_role_types=seat_role_types_batch[i],
                seat_role_eps=seat_role_eps_batch[i],
                waiting_abs_seats=waiting_abs_flat[i],
                gen_update=int(current_update),
            )
            self._ep_buffers.setdefault((wid, sid, eseq), []).append(item)
            self.stats["steps_by_seats"][ns] = self.stats["steps_by_seats"].get(ns, 0) + 1
            if ns > 1:
                if c_on:
                    self.stats["comm_on_mp_steps"] += 1
                else:
                    self.stats["comm_off_mp_steps"] += 1
            if item.is_replaced:
                self.stats["replaced_steps"] += 1

        self.stats["rounds"] += 1
        self.stats["env_decisions"] += B
        if self.stats["min_batch_size"] == 0 or B < int(self.stats["min_batch_size"]):
            self.stats["min_batch_size"] = int(B)
        if B > int(self.stats["max_batch_size"]):
            self.stats["max_batch_size"] = int(B)
        return B

    def collect_wait_calibration_samples(
        self,
        min_samples: int,
        student: MultiSeatSpireStudent,
        critic: CentralizedTeamCritic,
        *,
        max_rounds: int = 80,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        policy_temp: float = 0.85,
        use_packed: bool = True,
    ) -> list[tuple[Sample, SingleSeatExtras]]:
        """Probe real combat `wait_legal=True` frames from live workers for WAIT bias auto-calibration.

        Discards probe transitions from `ready_queue` and `_ep_buffers` so zero pre-calibration
        steps leak into training.
        """
        samples_out: list[tuple[Sample, SingleSeatExtras]] = []
        if not self.cfg.enable_wait:
            return samples_out
        for _ in range(max(1, int(max_rounds))):
            if len(samples_out) >= int(min_samples):
                break
            self.step_round(
                student,
                critic,
                ref_student=None,
                old_ckpt_pool=None,
                compute_ref_probs=False,
                device=device,
                bf16=bf16,
                policy_temp=policy_temp,
                use_packed=use_packed,
                calibration_out=samples_out,
            )
        # Drop pre-calibration probe transitions so training starts strictly on calibrated policy
        self.ready_queue.clear()
        self._ep_buffers.clear()
        self._ep_roles.clear()
        return samples_out

    def collect_steps(
        self,
        min_steps: int,
        student: MultiSeatSpireStudent,
        critic: CentralizedTeamCritic,
        *,
        ref_student: MultiSeatSpireStudent | None = None,
        old_ckpt_pool: OldCkptPoolProtocol | None = None,
        compute_ref_probs: bool = True,
        compute_ref_mp: bool = False,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        policy_temp: float = 0.85,
        vote_policy_temp: float | None = None,
        use_packed: bool = True,
        max_workers_per_batch: int | None = None,
        drain_all_ready: bool = True,
        current_update: int = 0,
        rollout_mode_override: str | None = None,
        min_episodes: int = 0,
        use_mc_returns: bool = False,
        defer_critic_batch_size: int = 0,
        actor_fwd_fn: Callable[..., Any] | None = None,
        critic_fwd_fn: Callable[..., Any] | None = None,
        sync_free: bool = False,
        pin_extras: bool = False,
        bucket_pad_mult: int = 0,
        critic_share_actor_trunk: bool = False,
    ) -> list[MpPPOStepItem]:
        """Collect >= `min_steps` finalized transitions (and >= `min_episodes` completed episodes in episode mode).

        In `rollout_mode='segment'` (default for PPO): collects `~min_steps / n_envs` fresh steps per env across
        all concurrent envs (`policy_lag == 0`, balanced seat mix), then flushes ongoing episodes as
        truncated segments bootstrapped with exact post-segment critic `V(s_next)`.
        In `rollout_mode='episode'` (default for V0): waits for full episodes to terminate before releasing steps
        (with exact complete-episode MC returns when `use_mc_returns=True`, zero critic bootstrap).
        When `defer_critic_batch_size > 0`: skips inline per-round critic inference and instead evaluates all
        non-dropped steps + post-segment bootstraps in length-sorted batches of size `defer_critic_batch_size`
        immediately before GAE finalization (mathematically identical values and GAE).
        """
        eff_mode = str(rollout_mode_override) if rollout_mode_override is not None else str(self.cfg.rollout_mode)
        use_defer_critic = int(defer_critic_batch_size) > 0
        if eff_mode == "segment":
            while (len(self.ready_queue) + self._pending_completed_steps() + self._active_buffered_steps()) < int(min_steps):
                self.step_round(
                    student,
                    critic,
                    ref_student=ref_student,
                    old_ckpt_pool=old_ckpt_pool,
                    compute_ref_probs=compute_ref_probs,
                    compute_ref_mp=compute_ref_mp,
                    device=device,
                    bf16=bf16,
                    policy_temp=policy_temp,
                    vote_policy_temp=vote_policy_temp,
                    use_packed=use_packed,
                    max_workers_per_batch=max_workers_per_batch,
                    current_update=int(current_update),
                    use_mc_returns=False,
                    defer_critic=use_defer_critic,
                    actor_fwd_fn=actor_fwd_fn,
                    critic_fwd_fn=critic_fwd_fn,
                    sync_free=sync_free,
                    pin_extras=pin_extras,
                    bucket_pad_mult=bucket_pad_mult,
                    critic_share_actor_trunk=critic_share_actor_trunk,
                )
            if use_defer_critic:
                self._eval_deferred_critic_and_finalize(
                    critic,
                    batch_size=int(defer_critic_batch_size),
                    device=device,
                    bf16=bf16,
                    use_packed=use_packed,
                    current_update=int(current_update),
                    flush_active_segments=True,
                    critic_fwd_fn=critic_fwd_fn,
                    sync_free=sync_free,
                    pin_extras=pin_extras,
                    bucket_pad_mult=bucket_pad_mult,
                )
            else:
                self._flush_active_segments(
                    critic,
                    device=device,
                    bf16=bf16,
                    use_packed=use_packed,
                    current_update=int(current_update),
                    critic_fwd_fn=critic_fwd_fn,
                    sync_free=sync_free,
                    pin_extras=pin_extras,
                    bucket_pad_mult=bucket_pad_mult,
                )
        else:
            ep0 = int(self.stats["episodes_completed"])
            req_eps = max(0, int(min_episodes))
            while (len(self.ready_queue) + self._pending_completed_steps()) < int(min_steps) or (
                int(self.stats["episodes_completed"]) - ep0
            ) < req_eps:
                self.step_round(
                    student,
                    critic,
                    ref_student=ref_student,
                    old_ckpt_pool=old_ckpt_pool,
                    compute_ref_probs=compute_ref_probs,
                    compute_ref_mp=compute_ref_mp,
                    device=device,
                    bf16=bf16,
                    policy_temp=policy_temp,
                    vote_policy_temp=vote_policy_temp,
                    use_packed=use_packed,
                    max_workers_per_batch=max_workers_per_batch,
                    current_update=int(current_update),
                    use_mc_returns=bool(use_mc_returns),
                    defer_critic=use_defer_critic,
                    actor_fwd_fn=actor_fwd_fn,
                    critic_fwd_fn=critic_fwd_fn,
                    sync_free=sync_free,
                    pin_extras=pin_extras,
                    bucket_pad_mult=bucket_pad_mult,
                    critic_share_actor_trunk=critic_share_actor_trunk,
                )
            if use_defer_critic:
                self._eval_deferred_critic_and_finalize(
                    critic,
                    batch_size=int(defer_critic_batch_size),
                    device=device,
                    bf16=bf16,
                    use_packed=use_packed,
                    current_update=int(current_update),
                    flush_active_segments=False,
                    critic_fwd_fn=critic_fwd_fn,
                    sync_free=sync_free,
                    pin_extras=pin_extras,
                    bucket_pad_mult=bucket_pad_mult,
                )
        if drain_all_ready:
            out = list(self.ready_queue)
            self.ready_queue.clear()
            return out
        return [self.ready_queue.popleft() for _ in range(int(min_steps))]

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for c in self.conns:
            try:
                c.send(("STOP",))
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)
            except Exception:
                pass
        self.procs.clear()
        self.conns.clear()


__all__ = [
    "LossSeedEntry",
    "MpLossSeedPool",
    "MpPPOEnvPool",
    "MpPPOPoolConfig",
    "MpPPOStepItem",
    "OldCkptPool",
    "OldCkptPoolProtocol",
    "apply_wait_logit_bias",
    "build_mp_legal_mask",
    "is_forbidden_mp_seed",
    "sample_actions_and_logp",
    "sample_actions_logp_and_maxp",
]
