"""Multiplayer environment adapter, auxiliary AI role sampler, and synthetic/SpireHost test envs.

Provides:
  1. `MpDecisionObs` & `MpEnvProtocol`: matches `INTERFACE_NEEDS.md` for multiplayer A's `mp_env.py`.
  2. `detect_mp_exclusive(frame, acting_seat, wait_legal)`: identifies multiplayer-exclusive
     decisions (map vote, shared event vote, multiplayer treasure vote) and actions (`WAIT`,
     teammate-targeted cards/potions, `MEND` teammate) so M1 MOPD places zero teacher constraint
     on them.
  3. Auxiliary AI sampling (`AuxScheduleConfig`, `SeatRoleSpec`, `sample_episode_roles`,
     `select_action_with_aux`) implementing `multiplayer_design.md` §3.4:
       - 40% current policy (no errors)
       - 30% current policy + per-step uniform random replacement with eps in {5%, 10%, 20%}
       - 15% current policy suboptimal (high temperature OR 2nd/3rd ranked action)
       - 15% old checkpoint policy
  4. `SyntheticMpEnv`: fast, deterministic 1-4 seat environment producing real `spire.proto.Frame`
     wire frames (via `spire.synth.FrameBuilder`) with combat, OOC screens, teammate targeting,
     private options, votes, and `WAIT` with anti-deadlock — ideal for Mac CPU tests.
  5. `SpireHostMpEnvFallback`: thin real C# SpireHost 2-4 seat wrapper implementing per-seat
     action masking, `WAIT` anti-deadlock, and `spire.rewards` team rewards (used if `mp_env.py`
     is not yet present).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import AbstractSet, Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from spire.proto import Frame, parse_frame
from spire.rewards import Facts, Outcome, RewardConfig, RoomIds, episode_targets, frame_facts
from spire.schema import (
    ActionCol,
    CALC_N_COLS,
    CardCol,
    CreatureCol,
    CreatureKind,
    EventFlag,
    FORECAST_N_COLS,
    ForecastCol,
    FrameFlag,
    G,
    HandFlag,
    IntentCol,
    Kind,
    MsgType,
    OptionCol,
    OptionKind,
    PUB_V2_N_COLS,
    PotionCol,
    PotionFlag,
    RelicCol,
    Result,
    STRUCT_REF_N_COLS,
    SeatCol,
    SeatStatus,
    TRUNCATION_REASONS,
    Table,
    TerminalReason,
    Verb,
    ViewMode,
    Zone,
)
from spire.synth import FrameBuilder
from spire.vocab import Catalog, Vocab

from spire_coop.models.mp_student import CommPrivateOption

CHARS: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

# Sentinel action id for WAIT when passed to MpEnvProtocol.step(action)
WAIT_ACTION = -1

# Auxiliary AI types (design §3.4 + M2 FCP zero-cost biased styles)
AUX_CURRENT = "current"
AUX_EPS_RANDOM = "eps_random"
AUX_SUBOPTIMAL = "suboptimal"
AUX_OLD_CKPT = "old_ckpt"
AUX_BIASED_IMPATIENT = "biased_impatient"
AUX_BIASED_GREEDY_ATK = "biased_greedy_atk"
AUX_BIASED_GREEDY_DEF = "biased_greedy_def"
AUX_BIASED_TYPES: tuple[str, ...] = (
    AUX_BIASED_IMPATIENT,
    AUX_BIASED_GREEDY_ATK,
    AUX_BIASED_GREEDY_DEF,
)


# --------------------------------------------------------------------------- MpEnv Interface


@dataclass
class MpDecisionObs:
    """Single-seat decision observation package expected from `mp_env.py`."""

    acting_seat: int
    n_seats: int
    characters: tuple[int, ...]
    character_names: tuple[str, ...]
    team_frame: Frame
    seat_action_mask: np.ndarray  # bool[n_seat_actions] (on seat_frame if seat_frame is not None else team_frame)
    wait_legal: bool
    seat_frame: Frame | None = None
    seat_frame_is_ego: bool = False  # True when seat_frame already rotated acting_seat -> 0 (mp_env.SeatObservation.ego_frame)
    ego_to_raw_actions: tuple[int, ...] | None = None  # local action i -> raw team_frame action index
    mp_exclusive_decision: bool | None = None
    mp_exclusive_action_mask: np.ndarray | None = None  # bool[n_seat_actions]
    all_seats_private_options: list[CommPrivateOption] = field(default_factory=list)
    critic_private_options: list[CommPrivateOption] | None = None  # Always all seats (abs_seat) via critic_private_screens()
    teammate_action_masks: dict[int, tuple[np.ndarray, bool]] | None = None
    env_comm_enabled: bool | None = None  # If set by mp_env.MultiplayerEnv, rollout honors it directly
    waiting_rel_seats: tuple[bool, ...] | None = None
    wait_streak: int = 0
    max_wait_streak: int = 64


@runtime_checkable
class MpEnvProtocol(Protocol):
    def reset(
        self,
        *,
        seed: int,
        characters: Sequence[int],
        ascension: int = 10,
        flags: int = 15131,
        comm_enabled: bool | None = None,
    ) -> MpDecisionObs:
        ...

    def step(self, action: int) -> tuple[MpDecisionObs | None, float, bool, bool, dict[str, Any]]:
        ...

    def close(self) -> None:
        ...


# --------------------------------------------------------------------------- O(1) Incremental Team Reward Tracker


_TRUNC_REASON_SET: frozenset[int] = frozenset(int(r) for r in TRUNCATION_REASONS)
_CAP_REASON_SET: frozenset[int] = frozenset(
    (int(TerminalReason.DECISION_CAP), int(TerminalReason.COMBAT_TURN_CAP))
)


class IncrementalTeamRewardTracker:
    """O(1)-per-step incremental team reward tracker bit-equivalent to `spire.rewards.episode_targets`.

    Eliminates the O(T^2) cost of re-running `episode_targets(self._facts_history, ...)` on
    every step of long 2-4 seat runs (~2,800 steps) while preserving exact `Outcome`
    classification (WIN / LOSS / TRUNCATED / ABORTED / OVERFLOW) and `combat_id` numbering.
    """

    def __init__(self, rooms: RoomIds, cfg: RewardConfig = RewardConfig()) -> None:
        self.rooms = rooms
        self.cfg = cfg
        self._prev: Facts | None = None
        self._overflow: bool = False
        self._combat_count: int = 0
        self._cur_combat_id: int = -1
        self._outcome: Outcome = Outcome.ONGOING
        self._last_r_prog: float = 0.0

    @property
    def outcome(self) -> Outcome:
        return self._outcome

    @property
    def combat_id(self) -> int:
        return self._cur_combat_id

    @property
    def last_r_prog(self) -> float:
        """Progress-only reward component (`r_floor + r_elite + r_boss`) of the last transition."""
        return self._last_r_prog

    def reset(self, first_facts: Facts) -> None:
        self._prev = first_facts
        self._overflow = bool(first_facts.overflow)
        self._outcome = Outcome.OVERFLOW if self._overflow else Outcome.ONGOING
        self._last_r_prog = 0.0
        if first_facts.in_combat and not first_facts.terminal:
            self._cur_combat_id = 0
            self._combat_count = 1
        else:
            self._cur_combat_id = -1
            self._combat_count = 0

    def step_with_prog(self, next_facts: Facts) -> tuple[float, float, int, Outcome]:
        """Advance by one host transition `prev -> next_facts` in O(1) time.

        Returns `(reward_f32, r_prog_f32, next_combat_id, outcome)` where `r_prog_f32` is
        strictly `r_floor + r_elite + r_boss` (the portion scaled by `shaping_fade_updates`,
        matching `spire.rewards` / `spire.learner`).
        """
        reward, cid, outcome = self.step(next_facts)
        return reward, self._last_r_prog, cid, outcome

    def step(self, next_facts: Facts) -> tuple[float, int, Outcome]:
        """Advance by one host transition `prev -> next_facts` in O(1) time.

        Returns `(reward_f32, combat_id, outcome)` matching `episode_targets`:
          - On `Outcome.ABORTED` or `Outcome.OVERFLOW` terminal frames, returns `0.0` and
            `outcome.dropped == True` so the rollout layer discards the episode.
        """
        if self._prev is None:
            self.reset(next_facts)
            return 0.0, self._cur_combat_id, self._outcome

        prev = self._prev
        if next_facts.overflow:
            self._overflow = True

        ended = next_facts.msg_type == int(MsgType.TERMINAL)
        result = int(next_facts.result) if ended else int(Result.IN_PROGRESS)
        cap_failure = (
            ended
            and result == int(Result.LOSS)
            and int(next_facts.terminal_reason) in _CAP_REASON_SET
            and self.cfg.caps_as_failure
        )

        if self._overflow:
            outcome = Outcome.OVERFLOW
        elif ended and result == int(Result.ABORTED):
            outcome = Outcome.ABORTED
        elif ended and result == int(Result.LOSS) and int(next_facts.terminal_reason) in _TRUNC_REASON_SET and not cap_failure:
            outcome = Outcome.TRUNCATED
        elif ended:
            outcome = Outcome.WIN if result == int(Result.WIN) else Outcome.LOSS
        else:
            outcome = Outcome.ONGOING
        self._outcome = outcome

        # Dropped terminal (ABORTED / OVERFLOW) is not a valid transition
        if ended and outcome.dropped:
            self._last_r_prog = 0.0
            return 0.0, self._cur_combat_id, outcome

        term_next = ended and (outcome != Outcome.TRUNCATED)
        phi_prev = self.cfg.hp_coef * float(prev.hp_frac)
        phi_next = 0.0 if term_next else (self.cfg.hp_coef * float(next_facts.hp_frac))

        ic_prev = bool(prev.in_combat)
        ic_next = (bool(next_facts.in_combat) and (not term_next)) or (cap_failure and bool(next_facts.in_combat))
        same_floor = int(next_facts.total_floor) == int(prev.total_floor)
        continues = ic_prev and ic_next and same_floor
        ends = ic_prev and (not continues)

        if self.cfg.kills == "counters":
            elite_k = max(0.0, float(next_facts.elites_won - prev.elites_won))
            boss_k = max(0.0, float(next_facts.bosses_won - prev.bosses_won))
        else:
            kill = ends and not (term_next and outcome == Outcome.LOSS)
            elite_k = 1.0 if (kill and int(prev.room_type) == self.rooms.elite) else 0.0
            boss_k = 1.0 if (kill and int(prev.room_type) == self.rooms.boss) else 0.0

        r_floor = self.cfg.floor * max(0.0, float(next_facts.total_floor - prev.total_floor))
        r_elite = self.cfg.elite * elite_k
        r_boss = self.cfg.boss * boss_k
        r_hp = self.cfg.gamma * phi_next - phi_prev
        r_term = (self.cfg.win if outcome == Outcome.WIN else self.cfg.death) if outcome.finished else 0.0
        self._last_r_prog = float(np.float32(r_floor + r_elite + r_boss))
        reward = float(np.float32(r_floor + r_elite + r_boss + r_term + r_hp))

        if not ended:
            if next_facts.in_combat:
                if not continues:
                    self._cur_combat_id = self._combat_count
                    self._combat_count += 1
            else:
                self._cur_combat_id = -1
        self._prev = next_facts
        return reward, self._cur_combat_id, outcome


# --------------------------------------------------------------------------- PBRS Combat Potential Hook (Interface Only; Default OFF)


def compute_team_combat_potential(
    frame: Frame | None,
    *,
    team_hp_coef: float = 0.0,
    enemy_hp_coef: float = 0.0,
) -> float:
    """Potential function Phi(s) over team HP ratio and enemy total HP ratio (PBRS hook).

    Returns 0.0 on terminal/None frames or out-of-combat frames so telescoping
    `sum_t gamma^t * (gamma * Phi(s_{t+1}) - Phi(s_t))` equals `-Phi(s_0)` (policy-invariant
    under Ng et al., 1999).
    """
    if frame is None or (not frame.is_obs):
        return 0.0
    if not bool(int(frame.gvals[G.IN_COMBAT])):
        return 0.0
    if float(team_hp_coef) == 0.0 and float(enemy_hp_coef) == 0.0:
        return 0.0

    phi = 0.0
    if float(team_hp_coef) != 0.0:
        seats = frame.table(Table.SEATS)
        if len(seats) > 0:
            hp_sum = float(np.maximum(seats[:, SeatCol.HP], 0).sum())
            max_sum = float(np.maximum(seats[:, SeatCol.MAX_HP], 1).sum())
            phi += float(team_hp_coef) * (hp_sum / max(1.0, max_sum))

    if float(enemy_hp_coef) != 0.0:
        creatures = frame.table(Table.CREATURES)
        if len(creatures) > 0:
            is_enemy = creatures[:, CreatureCol.KIND] == int(CreatureKind.ENEMY)
            if bool(is_enemy.any()):
                e_hp = float(np.maximum(creatures[is_enemy, CreatureCol.HP], 0).sum())
                e_max = float(np.maximum(creatures[is_enemy, CreatureCol.MAX_HP], 1).sum())
                phi -= float(enemy_hp_coef) * (e_hp / max(1.0, e_max))

    return float(phi)


class TeamCombatPotentialTracker:
    """PBRS shaping tracker: `F(s, s') = gamma * Phi(s') - Phi(s)` (opt-in via `reward_mode='terminal_pbrs_hp'`)."""

    def __init__(
        self,
        *,
        team_hp_coef: float = 0.0,
        enemy_hp_coef: float = 0.0,
        gamma: float = 0.9998,
    ) -> None:
        self.team_hp_coef = float(team_hp_coef)
        self.enemy_hp_coef = float(enemy_hp_coef)
        self.gamma = float(gamma)
        self._phi_prev: float = 0.0

    @property
    def enabled(self) -> bool:
        return (self.team_hp_coef != 0.0) or (self.enemy_hp_coef != 0.0)

    def reset(self, first_frame: Frame | None) -> float:
        self._phi_prev = compute_team_combat_potential(
            first_frame,
            team_hp_coef=self.team_hp_coef,
            enemy_hp_coef=self.enemy_hp_coef,
        )
        return self._phi_prev

    def step(self, next_frame: Frame | None, *, terminal: bool = False) -> float:
        phi_next = (
            0.0
            if terminal
            else compute_team_combat_potential(
                next_frame,
                team_hp_coef=self.team_hp_coef,
                enemy_hp_coef=self.enemy_hp_coef,
            )
        )
        shaping = float(self.gamma * phi_next - self._phi_prev)
        self._phi_prev = phi_next
        return shaping


class UnifiedCoopPBRSTracker:
    """Zero-reward-hacking Unified Monotonic Progress + Team HP PBRS (`reward_mode='dense_pbrs'`).

    Implements `ANALYSIS_mp_coop_buffs_debuffs_20261209.md` §4.2(a):
      Phi_prog(s) = c_combat * (CombatsWon(s) + 1[in_combat(s)] * InitEnemyDmgFrac(s)) >= 0
      Phi_hp(s)   = hp_coef  * team_hp_fraction(s) >= 0    (reuses `spire.rewards.frame_facts`)
      Phi(s)      = Phi_prog(s) + Phi_hp(s) >= 0,  Phi(TERMINAL) = 0.0

    Strict guarantees:
      1. Pure potential difference `F(s, s') = gamma * Phi(s') - Phi(s)` (+ elite/boss/terminal rewards).
      2. WAIT invariance: unchanged frame keeps `Phi(s') == Phi(s)`, yielding `F = -(1-gamma)*Phi <= 0`
         (NEVER positive -> WAIT cannot farm reward).
      3. Enemy healing cancels exactly under Ng et al. (1999) telescoping (`r1 + gamma*r2 = -(1-gamma^2)*Phi <= 0`).
      4. Initial enemy roster `E_0` (non-sentinel `0 < max_hp < 9999`) locks denominator `H_0`:
         summoned minions added mid-combat are ignored and cannot alter `Phi_prog`.
      5. Zero cliff on combat victory: `CombatsWon` increments `k -> k+1` as `in_combat` transitions `True -> False`,
         so `Phi_prog` moves smoothly from `c_combat * (k + ~1.0)` to `c_combat * (k + 1.0)`.
    """

    def __init__(
        self,
        rooms: RoomIds | None = None,
        *,
        c_combat: float = 0.01,
        hp_coef: float = 0.1,
        elite_bonus: float = 0.02,
        boss_bonus: float = 0.10,
        win_reward: float = 1.0,
        loss_reward: float = -0.1,
        gamma: float = 0.9998,
        caps_as_failure: bool = True,
    ) -> None:
        self.rooms = rooms
        self.c_combat = float(c_combat)
        self.hp_coef = float(hp_coef)
        self.elite_bonus = float(elite_bonus)
        self.boss_bonus = float(boss_bonus)
        self.win_reward = float(win_reward)
        self.loss_reward = float(loss_reward)
        self.gamma = float(gamma)
        self.caps_as_failure = bool(caps_as_failure)

        self._prev_facts: Facts | None = None
        self._overflow: bool = False
        self._outcome: Outcome = Outcome.ONGOING
        self._combats_won: int = 0
        self._in_combat: bool = False
        self._combat_floor: int = -1
        # Initial enemy roster E_0: list of (row_idx, model_id, pos, max_hp_0)
        self._init_enemies: list[tuple[int, int, int, int]] = []
        self._init_hp_sum: float = 0.0
        self._phi_prog: float = 0.0
        self._phi_hp: float = 0.0
        self._phi_prev: float = 0.0

    @property
    def phi(self) -> float:
        return self._phi_prev

    @property
    def phi_prog(self) -> float:
        return self._phi_prog

    @property
    def phi_hp(self) -> float:
        return self._phi_hp

    @property
    def combats_won(self) -> int:
        return self._combats_won

    @property
    def outcome(self) -> Outcome:
        return self._outcome

    def _capture_init_enemies(self, frame: Frame) -> None:
        creatures = frame.table(Table.CREATURES)
        roster: list[tuple[int, int, int, int]] = []
        hp_sum = 0.0
        for r_idx in range(len(creatures)):
            if int(creatures[r_idx, CreatureCol.KIND]) != int(CreatureKind.ENEMY):
                continue
            mhp = int(creatures[r_idx, CreatureCol.MAX_HP])
            if mhp <= 0 or mhp >= 9999:
                continue  # Ignore sentinel/invulnerable dummies
            mid = int(creatures[r_idx, CreatureCol.MODEL_ID])
            pos = int(creatures[r_idx, CreatureCol.POS])
            roster.append((r_idx, mid, pos, mhp))
            hp_sum += float(mhp)
        self._init_enemies = roster
        self._init_hp_sum = hp_sum

    def _compute_init_enemy_dmg_frac(self, frame: Frame) -> float:
        if not self._init_enemies or self._init_hp_sum <= 0.0:
            return 0.0
        creatures = frame.table(Table.CREATURES)
        n_c = len(creatures)
        used_rows: set[int] = set()
        rem_hp = 0.0

        # Pass 1: exact (row_idx, model_id, pos) match for stable initial roster rows
        unmatched: list[tuple[int, int, int, int]] = []
        for r_idx, mid, pos, mhp0 in self._init_enemies:
            if (
                0 <= r_idx < n_c
                and r_idx not in used_rows
                and int(creatures[r_idx, CreatureCol.KIND]) == int(CreatureKind.ENEMY)
                and int(creatures[r_idx, CreatureCol.MODEL_ID]) == mid
                and int(creatures[r_idx, CreatureCol.POS]) == pos
            ):
                used_rows.add(r_idx)
                alive = int(creatures[r_idx, CreatureCol.ALIVE]) != 0
                hp_cur = int(creatures[r_idx, CreatureCol.HP]) if alive else 0
                rem_hp += float(min(max(0, hp_cur), mhp0))
            else:
                unmatched.append((r_idx, mid, pos, mhp0))

        # Pass 2: fallback match by (model_id, pos) then model_id (ignores newly summoned enemies)
        for _r_idx, mid, pos, mhp0 in unmatched:
            found_row = -1
            for cand in range(n_c):
                if cand in used_rows:
                    continue
                if (
                    int(creatures[cand, CreatureCol.KIND]) == int(CreatureKind.ENEMY)
                    and int(creatures[cand, CreatureCol.MODEL_ID]) == mid
                    and int(creatures[cand, CreatureCol.POS]) == pos
                ):
                    found_row = cand
                    break
            if found_row >= 0:
                used_rows.add(found_row)
                alive = int(creatures[found_row, CreatureCol.ALIVE]) != 0
                hp_cur = int(creatures[found_row, CreatureCol.HP]) if alive else 0
                rem_hp += float(min(max(0, hp_cur), mhp0))
            # If not found -> initial enemy was killed and removed -> contributes 0 remaining HP

        frac_rem = min(1.0, max(0.0, rem_hp / self._init_hp_sum))
        return float(1.0 - frac_rem)

    def reset(self, first_frame: Frame) -> float:
        facts = frame_facts(first_frame)
        self._prev_facts = facts
        self._overflow = bool(facts.overflow)
        self._outcome = Outcome.OVERFLOW if self._overflow else Outcome.ONGOING
        self._combats_won = 0
        self._in_combat = bool(facts.in_combat) and (not facts.terminal)
        self._combat_floor = int(facts.total_floor) if self._in_combat else -1
        self._init_enemies = []
        self._init_hp_sum = 0.0
        if self._in_combat:
            self._capture_init_enemies(first_frame)
            dmg_frac = self._compute_init_enemy_dmg_frac(first_frame)
        else:
            dmg_frac = 0.0
        self._phi_prog = self.c_combat * (float(self._combats_won) + (dmg_frac if self._in_combat else 0.0))
        self._phi_hp = self.hp_coef * float(facts.hp_frac)
        self._phi_prev = float(self._phi_prog + self._phi_hp)
        return self._phi_prev

    def step(self, next_frame: Frame, *, is_wait: bool = False) -> tuple[float, float, Outcome]:
        """Advance PBRS by one transition `prev -> next_frame`.

        Returns `(total_reward, pbrs_shaping_only, outcome)`.
        When `is_wait=True`, `Phi(s') == Phi(s)` strictly -> `pbrs_shaping = -(1 - gamma) * Phi <= 0`.
        """
        if self._prev_facts is None:
            self.reset(next_frame)
            return 0.0, 0.0, self._outcome

        if is_wait:
            # WAIT leaves game state & potential unchanged: F = gamma * Phi - Phi = -(1-gamma)*Phi <= 0
            shaping = float((self.gamma - 1.0) * self._phi_prev)
            return float(np.float32(shaping)), shaping, self._outcome

        prev = self._prev_facts
        facts = frame_facts(next_frame)
        if facts.overflow:
            self._overflow = True

        ended = facts.msg_type == int(MsgType.TERMINAL)
        result = int(facts.result) if ended else int(Result.IN_PROGRESS)
        cap_failure = (
            ended
            and result == int(Result.LOSS)
            and int(facts.terminal_reason) in _CAP_REASON_SET
            and self.caps_as_failure
        )
        if self._overflow:
            outcome = Outcome.OVERFLOW
        elif ended and result == int(Result.ABORTED):
            outcome = Outcome.ABORTED
        elif ended and result == int(Result.LOSS) and int(facts.terminal_reason) in _TRUNC_REASON_SET and not cap_failure:
            outcome = Outcome.TRUNCATED
        elif ended:
            outcome = Outcome.WIN if result == int(Result.WIN) else Outcome.LOSS
        else:
            outcome = Outcome.ONGOING
        self._outcome = outcome

        if ended and outcome.dropped:
            return 0.0, 0.0, outcome

        term_next = ended and (outcome != Outcome.TRUNCATED)
        ic_prev = self._in_combat
        ic_next = bool(facts.in_combat) and (not term_next)
        same_floor = int(facts.total_floor) == int(self._combat_floor)
        continues = ic_prev and ic_next and same_floor
        exited_combat = ic_prev and (not continues)

        # Combat won transition -> increment CombatsWon smoothly (ZERO cliff!)
        if exited_combat and not (term_next and outcome == Outcome.LOSS):
            self._combats_won += 1

        if ic_next:
            if not continues:
                self._capture_init_enemies(next_frame)
                self._combat_floor = int(facts.total_floor)
            dmg_frac = self._compute_init_enemy_dmg_frac(next_frame)
        else:
            self._init_enemies = []
            self._init_hp_sum = 0.0
            self._combat_floor = -1
            dmg_frac = 0.0
        self._in_combat = ic_next

        if term_next:
            phi_prog_next = 0.0
            phi_hp_next = 0.0
        else:
            phi_prog_next = self.c_combat * (float(self._combats_won) + (dmg_frac if ic_next else 0.0))
            phi_hp_next = self.hp_coef * float(facts.hp_frac)
        phi_next = float(phi_prog_next + phi_hp_next)

        shaping = float(self.gamma * phi_next - self._phi_prev)
        self._phi_prog = phi_prog_next
        self._phi_hp = phi_hp_next
        self._phi_prev = phi_next

        elite_k = max(0.0, float(facts.elites_won - prev.elites_won))
        boss_k = max(0.0, float(facts.bosses_won - prev.bosses_won))
        r_elite = self.elite_bonus * elite_k
        r_boss = self.boss_bonus * boss_k
        r_term = (self.win_reward if outcome == Outcome.WIN else self.loss_reward) if outcome.finished else 0.0
        total_rw = float(np.float32(shaping + r_elite + r_boss + r_term))

        self._prev_facts = facts
        return total_rw, shaping, outcome


# --------------------------------------------------------------------------- Multiplayer-Exclusive Detection


EXCL_CATEGORIES: tuple[str, ...] = ("mend", "mp_card", "ally_target", "vote")


def resolve_mend_key_id(vocab: Vocab | None) -> int:
    """Resolve REST option `MEND` vocab id dynamically (never hardcoded); returns -1 if absent."""
    if vocab is None or "rest_option" not in vocab:
        return -1
    return int(vocab["rest_option"].index.get("MEND", -1))


def resolve_mp_only_card_ids(catalog: Catalog | None) -> frozenset[int]:
    """Return all card vocab ids whose catalog `multiplayer_constraint == 'MultiplayerOnly'`."""
    if catalog is None:
        return frozenset()
    out: set[int] = set()
    for cid, levels in catalog.entries.get("card", {}).items():
        lv0 = levels[0] if isinstance(levels, list) and levels else levels
        if isinstance(lv0, Mapping) and lv0.get("multiplayer_constraint") == "MultiplayerOnly":
            out.add(int(cid))
    return frozenset(out)


def resolve_card_combat_style_ids(catalog: Catalog | None) -> tuple[frozenset[int], frozenset[int]]:
    """Return `(attack_card_ids, defend_card_ids)` from `catalog.json` for zero-cost biased teammates."""
    if catalog is None:
        return frozenset(), frozenset()
    attacks: set[int] = set()
    defends: set[int] = set()
    for cid, levels in catalog.entries.get("card", {}).items():
        lv0 = levels[0] if isinstance(levels, list) and levels else levels
        if not isinstance(lv0, Mapping):
            continue
        if lv0.get("type") == "Attack":
            attacks.add(int(cid))
        if bool(lv0.get("gains_block")):
            defends.add(int(cid))
    return frozenset(attacks), frozenset(defends)


def build_biased_action_masks(
    frame: Frame,
    attack_card_ids: AbstractSet[int],
    defend_card_ids: AbstractSet[int],
    *,
    seat_action_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build bool[n_sh_actions] masks for attack-card and block-card `PLAY_CARD` actions."""
    n_sh = int(frame.n_actions)
    atk_m = np.zeros(n_sh, dtype=np.bool_)
    def_m = np.zeros(n_sh, dtype=np.bool_)
    if n_sh == 0 or (not attack_card_ids and not defend_card_ids):
        return atk_m, def_m
    acts = frame.table(Table.ACTIONS)
    cards = frame.table(Table.CARDS)
    for a in range(n_sh):
        if seat_action_mask is not None and not bool(seat_action_mask[a]):
            continue
        if int(acts[a, ActionCol.VERB]) != int(Verb.PLAY_CARD):
            continue
        src_tab = int(acts[a, ActionCol.SRC_TABLE])
        src_row = int(acts[a, ActionCol.SRC_ROW])
        if src_tab == int(Table.CARDS) and 0 <= src_row < len(cards):
            cid = int(cards[src_row, CardCol.CARD_ID])
            if cid in attack_card_ids:
                atk_m[a] = True
            if cid in defend_card_ids:
                def_m[a] = True
    return atk_m, def_m


def _action_source_card_id(frame: Frame, src_tab: int, src_row: int, cards: np.ndarray, options: np.ndarray) -> int:
    """Return the source `CardCol.CARD_ID` for an action whose source is a card (directly or via OPTIONS.REF_TABLE)."""
    if src_tab == int(Table.CARDS) and 0 <= src_row < len(cards):
        return int(cards[src_row, CardCol.CARD_ID])
    if src_tab == int(Table.OPTIONS) and 0 <= src_row < len(options):
        ref_tab = int(options[src_row, OptionCol.REF_TABLE])
        ref_row = int(options[src_row, OptionCol.REF_ROW])
        if ref_tab == int(Table.CARDS) and 0 <= ref_row < len(cards):
            return int(cards[ref_row, CardCol.CARD_ID])
    return -1


def detect_mp_exclusive_detailed(
    frame: Frame,
    acting_seat: int,
    wait_legal: bool,
    *,
    seat_action_mask: np.ndarray | None = None,
    mend_key_id: int | None = None,
    mp_only_card_ids: AbstractSet[int] | None = None,
    vocab: Vocab | None = None,
    catalog: Catalog | None = None,
) -> tuple[bool, np.ndarray, dict[str, int]]:
    """Identify multiplayer-exclusive decisions & actions plus per-category excluded action counts.

    Returns:
      (mp_exclusive_decision, mp_exclusive_action_mask, excl_counts):
        mp_exclusive_decision: True if the entire decision is a multiplayer vote
            (multi-seat MAP vote, shared EVENT vote, multi-seat TREASURE vote).
        mp_exclusive_action_mask: bool array of length `n_sh_actions + (1 if wait_legal else 0)`,
            True for every action that must be excluded from teacher JSD:
              - WAIT action
              - Any action on a multiplayer vote screen (`vote`)
              - REST screen `MEND` option (`OptionCol.KIND == REST_OPTION` & `KEY_ID == MEND`) (`mend`)
              - Any action whose source entity is a `MultiplayerOnly` card across ALL screens
                (`COMBAT`, `CARD_REWARD`, `SHOP`, `CARD_SELECT`, `REWARD`, etc.) (`mp_card`)
              - `PLAY_CARD` / `USE_POTION` targeting a teammate creature (PLAYER or PET) (`ally_target`)
        excl_counts: dict with keys `("mend", "mp_card", "ally_target", "vote")` counting excluded
            SpireHost actions for this acting seat (mutually exclusive priority: vote > mend > mp_card > ally_target).
    """
    n_seats = int(frame.gvals[G.N_SEATS])
    kind = int(frame.gvals[G.KIND])
    ev_flags = int(frame.gvals[G.EVENT_FLAGS])
    n_sh = int(frame.n_actions)
    n_tot = n_sh + (1 if wait_legal else 0)
    excl = np.zeros(n_tot, dtype=np.bool_)
    counts: dict[str, int] = {"mend": 0, "mp_card": 0, "ally_target": 0, "vote": 0}

    if wait_legal:
        excl[n_sh] = True  # WAIT has no teacher action

    is_vote_decision = False
    if n_seats > 1:
        if kind == int(Kind.MAP):
            is_vote_decision = True
        elif kind == int(Kind.EVENT) and bool(ev_flags & int(EventFlag.SHARED)):
            is_vote_decision = True
        elif kind == int(Kind.TREASURE):
            is_vote_decision = True

    if is_vote_decision:
        excl[:] = True
        if seat_action_mask is not None:
            counts["vote"] = int(np.asarray(seat_action_mask[:n_sh], dtype=np.bool_).sum())
        else:
            counts["vote"] = n_sh
        return True, excl, counts

    if n_seats <= 1 or n_sh == 0:
        return False, excl, counts

    eff_mend_id = int(mend_key_id) if mend_key_id is not None else resolve_mend_key_id(vocab)
    eff_mp_cards: AbstractSet[int] = (
        mp_only_card_ids if mp_only_card_ids is not None else resolve_mp_only_card_ids(catalog)
    )

    acts = frame.table(Table.ACTIONS)
    cards = frame.table(Table.CARDS)
    creatures = frame.table(Table.CREATURES)
    options = frame.table(Table.OPTIONS)

    for a in range(n_sh):
        if seat_action_mask is not None and not bool(seat_action_mask[a]):
            continue
        verb = int(acts[a, ActionCol.VERB])
        tgt_row = int(acts[a, ActionCol.TGT_ROW])
        src_tab = int(acts[a, ActionCol.SRC_TABLE])
        src_row = int(acts[a, ActionCol.SRC_ROW])

        # 1. Rest-site MEND option (real SpireHost: REST_OPTION with KEY_ID == MEND, target in AUX)
        is_mend = False
        if verb == int(Verb.CHOOSE_OPTION) and kind == int(Kind.REST):
            if src_tab == int(Table.OPTIONS) and 0 <= src_row < len(options):
                opt_kind = int(options[src_row, OptionCol.KIND])
                opt_key = int(options[src_row, OptionCol.KEY_ID])
                if eff_mend_id >= 0 and opt_kind == int(OptionKind.REST_OPTION) and opt_key == eff_mend_id:
                    is_mend = True
                else:
                    ref_tab = int(options[src_row, OptionCol.REF_TABLE])
                    ref_row = int(options[src_row, OptionCol.REF_ROW])
                    if ref_tab == int(Table.SEATS) and ref_row >= 0 and ref_row != acting_seat:
                        is_mend = True
            if (not is_mend) and 0 <= tgt_row < n_seats and tgt_row != acting_seat:
                is_mend = True
        if is_mend:
            excl[a] = True
            counts["mend"] += 1
            continue

        # 2. MultiplayerOnly cards across ALL decision types (COMBAT, CARD_REWARD, SHOP, CARD_SELECT, REWARD, ...)
        if eff_mp_cards:
            card_id = _action_source_card_id(frame, src_tab, src_row, cards, options)
            if card_id >= 0 and card_id in eff_mp_cards:
                excl[a] = True
                counts["mp_card"] += 1
                continue

        # 3. Cards or potions targeting a teammate (PLAYER or teammate PET)
        if verb in (int(Verb.PLAY_CARD), int(Verb.USE_POTION)) and 0 <= tgt_row < len(creatures):
            ckind = int(creatures[tgt_row, CreatureCol.KIND])
            cseat = int(creatures[tgt_row, CreatureCol.SEAT])
            if ckind in (int(CreatureKind.PLAYER), int(CreatureKind.PET)) and cseat >= 0 and cseat != acting_seat:
                excl[a] = True
                counts["ally_target"] += 1
                continue

    return False, excl, counts


def detect_mp_exclusive(
    frame: Frame,
    acting_seat: int,
    wait_legal: bool,
    *,
    seat_action_mask: np.ndarray | None = None,
    mend_key_id: int | None = None,
    mp_only_card_ids: AbstractSet[int] | None = None,
    vocab: Vocab | None = None,
    catalog: Catalog | None = None,
) -> tuple[bool, np.ndarray]:
    """Identify multiplayer-exclusive decisions & actions that receive NO teacher constraint in M1."""
    mp_excl_dec, excl, _counts = detect_mp_exclusive_detailed(
        frame,
        acting_seat,
        wait_legal,
        seat_action_mask=seat_action_mask,
        mend_key_id=mend_key_id,
        mp_only_card_ids=mp_only_card_ids,
        vocab=vocab,
        catalog=catalog,
    )
    return mp_excl_dec, excl


# --------------------------------------------------------------------------- Auxiliary AI Role Sampling (§3.4)


@dataclass(frozen=True)
class AuxScheduleConfig:
    """Auxiliary AI mixture probabilities (`multiplayer_design.md` §3.4 + M2 FCP biased & NAHT)."""

    p_current: float = 0.40
    p_eps_random: float = 0.30
    p_suboptimal: float = 0.15
    p_old_ckpt: float = 0.15
    p_biased: float = 0.0
    p_impatient: float = 0.0  # Dedicated probability for `biased_impatient` (no-WAIT teammate)
    eps_choices: tuple[float, ...] = (0.05, 0.10, 0.20)
    suboptimal_temp: float = 2.0
    suboptimal_rank23_prob: float = 0.50
    biased_logit_delta: float = 1.5
    naht_random_k: bool = False

    def __post_init__(self) -> None:
        s = (
            self.p_current
            + self.p_eps_random
            + self.p_suboptimal
            + self.p_old_ckpt
            + self.p_biased
            + self.p_impatient
        )
        assert abs(s - 1.0) < 1e-6, f"Aux probabilities must sum to 1.0, got {s}"


# M1 clean auxiliary schedule: no perturbation on auxiliary seats (p_current=1.0).
CLEAN_AUX_CFG = AuxScheduleConfig(
    p_current=1.0,
    p_eps_random=0.0,
    p_suboptimal=0.0,
    p_old_ckpt=0.0,
    p_biased=0.0,
    p_impatient=0.0,
    naht_random_k=False,
)


@dataclass(frozen=True)
class SeatRoleSpec:
    """Per-seat role assignment drawn once at episode reset."""

    seat: int
    is_main: bool
    aux_type: str  # AUX_CURRENT | AUX_EPS_RANDOM | AUX_SUBOPTIMAL | AUX_OLD_CKPT | AUX_BIASED_*
    eps: float = 0.0
    subopt_mode: str = "high_temp"  # "high_temp" | "rank_23"
    old_ckpt_idx: int = -1


def _sample_single_non_clean_role(
    seat: int,
    rng: np.random.Generator,
    cfg: AuxScheduleConfig,
    *,
    types: tuple[str, ...],
    probs: np.ndarray,
    n_old_ckpts: int,
) -> SeatRoleSpec:
    aux_t = str(types[int(rng.choice(len(types), p=probs))])
    if aux_t == "biased":
        aux_t = str(AUX_BIASED_TYPES[int(rng.integers(0, len(AUX_BIASED_TYPES)))])
    eps = float(cfg.eps_choices[int(rng.integers(0, len(cfg.eps_choices)))]) if aux_t == AUX_EPS_RANDOM else 0.0
    subopt_m = (
        ("rank_23" if rng.random() < cfg.suboptimal_rank23_prob else "high_temp")
        if aux_t == AUX_SUBOPTIMAL
        else "high_temp"
    )
    old_idx = int(rng.integers(0, n_old_ckpts)) if (aux_t == AUX_OLD_CKPT and n_old_ckpts > 0) else -1
    return SeatRoleSpec(
        seat=seat,
        is_main=False,
        aux_type=aux_t,
        eps=eps,
        subopt_mode=subopt_m,
        old_ckpt_idx=old_idx,
    )


def sample_episode_roles(
    n_seats: int,
    rng: np.random.Generator,
    cfg: AuxScheduleConfig = AuxScheduleConfig(),
    *,
    n_old_ckpts: int = 0,
    main_seat: int | None = None,
) -> list[SeatRoleSpec]:
    """Assign main seat and auxiliary seats (design §3.4 + NAHT random-k clean seats + biased styles)."""
    assert 1 <= n_seats <= 4
    ms = int(rng.integers(0, n_seats)) if main_seat is None else int(main_seat)

    if bool(cfg.naht_random_k):
        # NAHT: draw number of clean AI seats k uniformly from {1..N}
        k_clean = int(rng.integers(1, n_seats + 1))
        other_seats = [s for s in range(n_seats) if s != ms]
        clean_set = {ms}
        if k_clean > 1 and other_seats:
            chosen_clean = rng.choice(other_seats, size=min(k_clean - 1, len(other_seats)), replace=False)
            for cs in chosen_clean.tolist():
                clean_set.add(int(cs))
        non_clean_probs = np.array(
            [cfg.p_eps_random, cfg.p_suboptimal, cfg.p_old_ckpt, cfg.p_biased, cfg.p_impatient],
            dtype=np.float64,
        )
        non_clean_types = (AUX_EPS_RANDOM, AUX_SUBOPTIMAL, AUX_OLD_CKPT, "biased", AUX_BIASED_IMPATIENT)
        nc_sum = float(non_clean_probs.sum())
        if nc_sum > 1e-12:
            non_clean_probs = non_clean_probs / nc_sum
        roles: list[SeatRoleSpec] = []
        for s in range(n_seats):
            if s in clean_set:
                roles.append(SeatRoleSpec(seat=s, is_main=(s == ms), aux_type=AUX_CURRENT))
            elif nc_sum <= 1e-12:
                roles.append(SeatRoleSpec(seat=s, is_main=False, aux_type=AUX_CURRENT))
            else:
                roles.append(
                    _sample_single_non_clean_role(
                        s,
                        rng,
                        cfg,
                        types=non_clean_types,
                        probs=non_clean_probs,
                        n_old_ckpts=n_old_ckpts,
                    )
                )
        return roles

    # Preserve exact 4-way RNG draw when p_biased == 0.0 and p_impatient == 0.0 (bit-exact with M1/Part-C baselines!)
    if float(cfg.p_biased) <= 0.0 and float(cfg.p_impatient) <= 0.0:
        probs = np.array([cfg.p_current, cfg.p_eps_random, cfg.p_suboptimal, cfg.p_old_ckpt], dtype=np.float64)
        types: tuple[str, ...] = (AUX_CURRENT, AUX_EPS_RANDOM, AUX_SUBOPTIMAL, AUX_OLD_CKPT)
    else:
        probs = np.array(
            [cfg.p_current, cfg.p_eps_random, cfg.p_suboptimal, cfg.p_old_ckpt, cfg.p_biased, cfg.p_impatient],
            dtype=np.float64,
        )
        types = (AUX_CURRENT, AUX_EPS_RANDOM, AUX_SUBOPTIMAL, AUX_OLD_CKPT, "biased", AUX_BIASED_IMPATIENT)

    roles = []
    for s in range(n_seats):
        if s == ms:
            roles.append(SeatRoleSpec(seat=s, is_main=True, aux_type=AUX_CURRENT))
            continue
        roles.append(
            _sample_single_non_clean_role(
                s,
                rng,
                cfg,
                types=types,
                probs=probs,
                n_old_ckpts=n_old_ckpts,
            )
        )
    return roles


def _log_softmax_masked(logits: np.ndarray, temp: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=np.float64)
    legal = np.isfinite(z)
    if not bool(legal.any()):
        raise ValueError("No legal actions (all logits are -inf/NaN)")
    zt = z / max(float(temp), 1e-6)
    zm = float(np.max(zt[legal]))
    shifted = np.where(legal, zt - zm, -1e30)
    ex = np.where(legal, np.exp(np.clip(shifted, -80.0, 0.0)), 0.0)
    denom = float(ex.sum())
    probs = ex / max(denom, 1e-30)
    logp = np.where(legal, shifted - np.log(max(denom, 1e-30)), -np.inf)
    return logp, probs


def select_action_with_aux(
    cur_logits: np.ndarray,
    role: SeatRoleSpec,
    rng: np.random.Generator,
    *,
    aux_cfg: AuxScheduleConfig = AuxScheduleConfig(),
    old_logits: np.ndarray | None = None,
    policy_temp: float = 1.0,
    behavior_eps: float = 0.0,
    wait_col_idx: int | None = None,
    attack_act_mask: np.ndarray | None = None,
    defend_act_mask: np.ndarray | None = None,
) -> tuple[int, float, bool]:
    """Sample an action for `role` given current policy logits (and optional old-ckpt logits).

    When `behavior_eps > 0`, mixes uniform exploration over legal actions into the current
    policy's behavior distribution: `q(a) = (1 - eps) * softmax(z / T) + eps / n_legal`.

    Returns:
      (action_idx, logp_under_current_policy, is_replaced)
    """
    z = np.asarray(cur_logits, dtype=np.float64)
    legal_idx = np.flatnonzero(np.isfinite(z))
    n_legal = len(legal_idx)
    assert n_legal >= 1, "At least one legal action is required"

    # Log-prob under the current policy's exact behavior distribution (used when unreplaced)
    eval_temp = 1.0 if policy_temp <= 1e-6 else float(policy_temp)
    logp_cur, probs_cur = _log_softmax_masked(z, temp=eval_temp)
    eps_mix = max(0.0, min(1.0 - 1e-7, float(behavior_eps)))
    if eps_mix > 0.0 and n_legal >= 1:
        u_mass = eps_mix / float(n_legal)
        probs_mix = np.zeros_like(probs_cur)
        probs_mix[legal_idx] = (1.0 - eps_mix) * probs_cur[legal_idx] + u_mass
        probs_mix[legal_idx] /= max(float(probs_mix[legal_idx].sum()), 1e-12)
        logp_mix = np.full_like(logp_cur, -np.inf)
        logp_mix[legal_idx] = np.log(np.maximum(probs_mix[legal_idx], 1e-30))
        probs_cur = probs_mix
        logp_cur = logp_mix

    def sample_cur() -> int:
        if policy_temp <= 1e-6:
            return int(legal_idx[int(np.argmax(z[legal_idx]))])
        return int(rng.choice(len(z), p=probs_cur))

    def sample_from_z(z_mod: np.ndarray) -> int:
        l_idx = np.flatnonzero(np.isfinite(z_mod))
        if len(l_idx) == 0:
            return sample_cur()
        if policy_temp <= 1e-6:
            return int(l_idx[int(np.argmax(z_mod[l_idx]))])
        _, p_mod = _log_softmax_masked(z_mod, temp=eval_temp)
        return int(rng.choice(len(z_mod), p=p_mod))

    # Main seat or error-free current aux seat
    if role.is_main or role.aux_type == AUX_CURRENT:
        act = sample_cur()
        return act, float(logp_cur[act]), False

    # Epsilon-random aux seat: independent coin flip => unreplaced steps remain unbiased on-policy
    if role.aux_type == AUX_EPS_RANDOM:
        if n_legal >= 2 and rng.random() < role.eps:
            act = int(legal_idx[int(rng.integers(0, n_legal))])
            return act, float(logp_cur[act]), True
        act = sample_cur()
        return act, float(logp_cur[act]), False

    # Suboptimal aux seat: high-temp sampling or 2nd/3rd ranked action => always replaced
    if role.aux_type == AUX_SUBOPTIMAL:
        if n_legal == 1:
            act = int(legal_idx[0])
            return act, float(logp_cur[act]), True
        if role.subopt_mode == "rank_23":
            ranked = legal_idx[np.argsort(-z[legal_idx], kind="stable")]
            cands = ranked[1 : min(3, len(ranked))]
            act = int(cands[int(rng.integers(0, len(cands)))])
            return act, float(logp_cur[act]), True
        _, p_hi = _log_softmax_masked(z, temp=aux_cfg.suboptimal_temp)
        act = int(rng.choice(len(z), p=p_hi))
        return act, float(logp_cur[act]), True

    # Old checkpoint aux seat: always replaced (sampled from old checkpoint, or high-temp fallback)
    if role.aux_type == AUX_OLD_CKPT:
        if old_logits is not None and np.isfinite(old_logits).any():
            # Restrict old logits to current legal support
            masked_old = np.where(np.isfinite(z), np.asarray(old_logits, dtype=np.float64), -np.inf)
            if np.isfinite(masked_old).any():
                _, p_old = _log_softmax_masked(masked_old, temp=eval_temp)
                act = int(rng.choice(len(z), p=p_old))
                return act, float(logp_cur[act]), True
        _, p_hi = _log_softmax_masked(z, temp=aux_cfg.suboptimal_temp)
        act = int(rng.choice(len(z), p=p_hi))
        return act, float(logp_cur[act]), True

    # Zero-cost logit-biased teammate styles (FCP cheap diversity: impatient / greedy_atk / greedy_def)
    if role.aux_type == AUX_BIASED_IMPATIENT:
        z_mod = z.copy()
        if wait_col_idx is not None and 0 <= int(wait_col_idx) < len(z_mod) and n_legal >= 2:
            z_mod[int(wait_col_idx)] = -np.inf
        act = sample_from_z(z_mod)
        return act, float(logp_cur[act]), True

    if role.aux_type == AUX_BIASED_GREEDY_ATK:
        z_mod = z.copy()
        if attack_act_mask is not None and len(attack_act_mask) > 0:
            n_m = min(len(z_mod), len(attack_act_mask))
            boost = np.asarray(attack_act_mask[:n_m], dtype=np.bool_) & np.isfinite(z_mod[:n_m])
            z_mod[:n_m] = np.where(boost, z_mod[:n_m] + float(aux_cfg.biased_logit_delta), z_mod[:n_m])
        act = sample_from_z(z_mod)
        return act, float(logp_cur[act]), True

    if role.aux_type == AUX_BIASED_GREEDY_DEF:
        z_mod = z.copy()
        if defend_act_mask is not None and len(defend_act_mask) > 0:
            n_m = min(len(z_mod), len(defend_act_mask))
            boost = np.asarray(defend_act_mask[:n_m], dtype=np.bool_) & np.isfinite(z_mod[:n_m])
            z_mod[:n_m] = np.where(boost, z_mod[:n_m] + float(aux_cfg.biased_logit_delta), z_mod[:n_m])
        act = sample_from_z(z_mod)
        return act, float(logp_cur[act]), True

    raise ValueError(f"Unknown aux_type: {role.aux_type!r}")


# --------------------------------------------------------------------------- Synthetic Multi-Seat Env (CPU Smoke & Unit Tests)


class SyntheticMpEnv:
    """Protocol-valid multi-seat test environment building genuine `spire.proto.Frame`s.

    Features:
      - 1..4 seats with real character/card/potion/power/monster IDs from `vocab.json`.
      - Combat rounds with per-seat round-robin, enemy intents targeting specific seats
        (`DMG_SEAT0..3`), `WAIT` with strict anti-deadlock, teammate-targeted potion/card,
        and optimal action structure (playing attack cards deals damage & wins faster -> positive
        team reward; picking high-value card rewards boosts damage -> learnable in M1 & M2!).
      - OOC screens (`CARD_REWARD` with teammate private options, `MAP` multiplayer vote,
        shared `EVENT` vote) so both combat/OOC weighting and M1 exclusive masking are exercised.
    """

    def __init__(
        self,
        vocab: Vocab,
        *,
        max_steps: int = 24,
        include_ooc_votes: bool = True,
        reward_cfg: RewardConfig = RewardConfig(),
    ) -> None:
        self.vocab = vocab
        self.max_steps = int(max_steps)
        self.include_ooc_votes = bool(include_ooc_votes)
        self.reward_cfg = reward_cfg

        # Resolve real vocab IDs cleanly (no hardcoded ints)
        self._char_ids = {ch: int(vocab["character"].index[ch]) for ch in CHARS}
        self._id_to_char = {v: k for k, v in self._char_ids.items()}
        self._act_id = 1 if vocab.size("act") > 1 else 0
        self._room_monster = vocab.id("enum:RoomType", "Monster")
        self._room_event = vocab.id("enum:RoomType", "Event")
        self._combat_side_player = vocab.id("enum:CombatSide", "Player")
        self._phase_play = vocab.id("enum:PlayerTurnPhase", "Play")
        self._intent_attack = vocab.id("enum:IntentType", "Attack")
        self._intent_defend = vocab.id("enum:IntentType", "Defend")
        self._monster_id = 2 if vocab.size("monster") > 2 else 1
        self._power_id = 2 if vocab.size("power") > 2 else 1
        self._potion_id = 2 if vocab.size("potion") > 2 else 1
        # Pick 4 distinct valid card IDs from vocab (strike/defend/strong/weak)
        n_cards = vocab.size("card")
        self._card_ids = [min(k, n_cards - 1) for k in (2, 3, 4, 5)]

        # Mutable episode state
        self._rng = np.random.default_rng(0)
        self._n_seats = 2
        self._chars: tuple[int, ...] = ()
        self._char_names: tuple[str, ...] = ()
        self._step_idx = 0
        self._floor = 1
        self._combat_round = 1
        self._combat_id = 0
        self._hp: list[int] = []
        self._max_hp: list[int] = []
        self._energy: list[int] = []
        self._enemy_hp = 30
        self._enemy_max_hp = 30
        self._ended_turn: list[bool] = []
        self._waiting: list[bool] = []
        self._wait_streak = 0
        self._acting_seat = 0
        self._phase = "combat"  # "combat" | "card_reward" | "map_vote" | "shared_event"
        self._cur_obs: MpDecisionObs | None = None
        self._prev_team_hp_frac = 1.0
        self._ep_id = 0
        self._comm_enabled: bool | None = None

    def _team_hp_frac(self) -> float:
        return float(np.mean([max(0, h) / max(1, m) for h, m in zip(self._hp, self._max_hp)]))

    def _compute_wait_legal(self, seat: int) -> bool:
        if self._phase != "combat" or self._n_seats <= 1:
            return False
        # Anti-deadlock: WAIT is legal iff at least one OTHER active (alive & not ended-turn) seat is NOT waiting
        other_active_not_waiting = [
            s
            for s in range(self._n_seats)
            if s != seat and self._hp[s] > 0 and (not self._ended_turn[s]) and (not self._waiting[s])
        ]
        return len(other_active_not_waiting) > 0

    def _next_active_seat(self, start_after: int) -> int | None:
        for off in range(1, self._n_seats + 1):
            s = (start_after + off) % self._n_seats
            if self._hp[s] > 0 and (not self._ended_turn[s]) and (not self._waiting[s]):
                return s
        # If all remaining non-ended seats are waiting, clear waiting and pick first non-ended
        for s in range(self._n_seats):
            if self._hp[s] > 0 and not self._ended_turn[s]:
                self._waiting[s] = False
                return s
        return None

    def _build_frame(self, msg_type: int = MsgType.OBS, result: int = Result.IN_PROGRESS) -> tuple[Frame, np.ndarray, list[CommPrivateOption]]:
        fb = FrameBuilder(msg_type=msg_type)
        fb.vocab_hash = int(self.vocab.hash)
        fb.episode_id = self._ep_id
        fb.step_id = self._step_idx
        fb.result = int(result)
        fb.flags = int(FrameFlag.TEAM_VIEW) | (int(FrameFlag.TERMINAL) if msg_type == MsgType.TERMINAL else 0)

        in_combat = 1 if (self._phase == "combat" and msg_type == MsgType.OBS) else 0
        if msg_type == MsgType.TERMINAL:
            kind = int(Kind.TERMINAL)
        elif self._phase == "combat":
            kind = int(Kind.COMBAT)
        elif self._phase == "card_reward":
            kind = int(Kind.CARD_REWARD)
        elif self._phase == "map_vote":
            kind = int(Kind.MAP)
        else:
            kind = int(Kind.EVENT)

        fb.glob[G.KIND] = kind
        fb.glob[G.N_SEATS] = self._n_seats
        fb.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
        fb.glob[G.VIEW_SEAT] = -1
        fb.glob[G.ACTING_SEAT] = -1 if (in_combat and self._n_seats > 1) else self._acting_seat
        fb.glob[G.ASCENSION] = 10
        fb.glob[G.ACT_INDEX] = 0
        fb.glob[G.ACT_ID] = self._act_id
        fb.glob[G.ACT_FLOOR] = self._floor
        fb.glob[G.TOTAL_FLOOR] = self._floor
        fb.glob[G.ROOM_TYPE] = self._room_monster if in_combat else self._room_event
        fb.glob[G.IN_COMBAT] = in_combat
        fb.glob[G.COMBAT_ROUND] = self._combat_round if in_combat else 0
        fb.glob[G.COMBAT_SIDE] = self._combat_side_player if in_combat else 0
        fb.glob[G.PLAYER_PHASE] = self._phase_play if in_combat else 0
        fb.glob[G.PLAYERS_ALIVE] = sum(1 for h in self._hp if h > 0)
        if self._phase == "shared_event" and self._n_seats > 1:
            fb.glob[G.EVENT_FLAGS] = int(EventFlag.SHARED)

        for s in range(self._n_seats):
            fb.glob[G.SEAT_SCREEN0 + s] = kind
            st_bits = 0
            if self._ended_turn[s]:
                st_bits |= int(SeatStatus.ACT_READY)
            fb.glob[G.SEAT_STATUS0 + s] = st_bits

        # Add CREATURES: players 0..n_seats-1, then 1 enemy in combat
        player_crows: list[int] = []
        for s in range(self._n_seats):
            cr = fb.add(
                Table.CREATURES,
                kind=int(CreatureKind.PLAYER),
                seat=s,
                pos=s,
                model_id=self._chars[s],
                hp=max(0, self._hp[s]),
                max_hp=self._max_hp[s],
                block=5 if self._ended_turn[s] else 0,
                alive=1 if self._hp[s] > 0 else 0,
                hittable=1 if self._hp[s] > 0 else 0,
            )
            player_crows.append(cr)

        enemy_crow = -1
        if in_combat:
            enemy_crow = fb.add(
                Table.CREATURES,
                kind=int(CreatureKind.ENEMY),
                seat=-1,
                pos=0,
                model_id=self._monster_id,
                hp=max(0, self._enemy_hp),
                max_hp=self._enemy_max_hp,
                block=0,
                alive=1 if self._enemy_hp > 0 else 0,
                hittable=1 if self._enemy_hp > 0 else 0,
            )
            # Attach a Power on seat 0 and an Intent on the enemy targeting seats
            p_row = fb.new_rows(Table.POWERS, 1)
            p_row[0, 1] = self._power_id  # power_id
            p_row[0, 2] = 2  # amount
            p_row[0, 6] = (1 << self._n_seats) - 1  # visible_mask
            fb.attach(Table.POWERS, player_crows[0], p_row)

            i_row = fb.new_rows(Table.INTENTS, 1)
            i_row[0, IntentCol.IDX] = 0
            i_row[0, IntentCol.INTENT_TYPE] = self._intent_attack
            i_row[0, IntentCol.HITS] = 1
            for s in range(4):
                i_row[0, IntentCol.DMG_SEAT0 + s] = (6 + 2 * s) if s < self._n_seats else -1
            fb.attach(Table.INTENTS, enemy_crow, i_row)

        # Add SEATS
        for s in range(self._n_seats):
            fb.add(
                Table.SEATS,
                seat=s,
                character_id=self._chars[s],
                creature_row=player_crows[s],
                private_visible=1,
                alive=1 if self._hp[s] > 0 else 0,
                hp=max(0, self._hp[s]),
                max_hp=self._max_hp[s],
                block=5 if self._ended_turn[s] else 0,
                gold=100,
                potion_slots=3,
                energy=self._energy[s] if in_combat else -1,
                max_energy=3,
                hand_count=3 if in_combat else 0,
                draw_count=5 if in_combat else -1,
                discard_count=2 if in_combat else -1,
                exhaust_count=0 if in_combat else -1,
                deck_count=10,
                ready_to_end_turn=1 if self._ended_turn[s] else 0,
                turn_number=self._combat_round if in_combat else 0,
            )

        priv_opts: list[CommPrivateOption] = []
        if msg_type == MsgType.OBS:
            if in_combat:
                # Each seat gets 2 hand cards (attack + defend) and 1 potion
                for s in range(self._n_seats):
                    c_atk = fb.add(
                        Table.CARDS,
                        zone=int(Zone.HAND),
                        seat=s,
                        pos=0,
                        count=1,
                        card_id=self._card_ids[0],
                        energy_cost=1,
                        hand_flags=int(HandFlag.CAN_PLAY) if self._energy[s] >= 1 else 0,
                    )
                    c_def = fb.add(
                        Table.CARDS,
                        zone=int(Zone.HAND),
                        seat=s,
                        pos=1,
                        count=1,
                        card_id=self._card_ids[1],
                        energy_cost=1,
                        hand_flags=int(HandFlag.CAN_PLAY) if self._energy[s] >= 1 else 0,
                    )
                    pot = fb.add(
                        Table.POTIONS,
                        seat=s,
                        zone=1,
                        slot=0,
                        potion_id=self._potion_id,
                        flags=int(PotionFlag.USABLE | PotionFlag.DISCARDABLE),
                    )
                    if not self._ended_turn[s]:
                        if self._energy[s] >= 1:
                            fb.add(
                                Table.ACTIONS,
                                verb=int(Verb.PLAY_CARD),
                                seat=s,
                                src_table=int(Table.CARDS),
                                src_row=c_atk,
                                tgt_row=enemy_crow,
                            )
                            fb.add(
                                Table.ACTIONS,
                                verb=int(Verb.PLAY_CARD),
                                seat=s,
                                src_table=int(Table.CARDS),
                                src_row=c_def,
                                tgt_row=-1,
                            )
                        # Teammate-targeted potion in multiplayer (tests M1 teammate-target exclusion!)
                        if self._n_seats > 1:
                            ally = (s + 1) % self._n_seats
                            fb.add(
                                Table.ACTIONS,
                                verb=int(Verb.USE_POTION),
                                seat=s,
                                src_table=int(Table.POTIONS),
                                src_row=pot,
                                tgt_row=player_crows[ally],
                            )
                        fb.add(
                            Table.ACTIONS,
                            verb=int(Verb.END_TURN),
                            seat=s,
                            src_table=-1,
                            src_row=-1,
                            tgt_row=-1,
                        )
            elif self._phase == "card_reward":
                # Acting seat has 3 card offers + skip; teammates also have private card offers
                for s in range(self._n_seats):
                    for pos in range(3):
                        cid = self._card_ids[(s + pos) % len(self._card_ids)]
                        priv_opts.append(
                            CommPrivateOption(
                                seat=s,
                                screen_kind=int(Kind.CARD_REWARD),
                                option_kind=0,
                                entity_cat="card",
                                entity_vocab_id=cid,
                                amount=pos,
                            )
                        )
                        if s == self._acting_seat:
                            crow = fb.add(
                                Table.CARDS,
                                zone=int(Zone.OFFER),
                                seat=s,
                                pos=pos,
                                count=1,
                                card_id=cid,
                                energy_cost=1,
                            )
                            fb.add(
                                Table.ACTIONS,
                                verb=int(Verb.PICK_OFFER_CARD),
                                seat=s,
                                src_table=int(Table.CARDS),
                                src_row=crow,
                                tgt_row=-1,
                            )
                fb.add(Table.ACTIONS, verb=int(Verb.SKIP), seat=self._acting_seat, src_table=-1, src_row=-1, tgt_row=-1)
            elif self._phase == "map_vote":
                # 2 map node choices for voting (multiplayer-exclusive decision!)
                for col in range(2):
                    nrow = fb.add(Table.MAP_NODES, row=self._floor, col=col, point_type=1, state=1)
                    fb.add(
                        Table.ACTIONS,
                        verb=int(Verb.TRAVEL),
                        seat=self._acting_seat,
                        src_table=int(Table.MAP_NODES),
                        src_row=nrow,
                        tgt_row=-1,
                    )
            else:  # shared_event
                for pos in range(2):
                    orow = fb.add(
                        Table.OPTIONS,
                        kind=int(OptionKind.EVENT_OPTION),
                        seat=self._acting_seat,
                        pos=pos,
                        key_id=1,
                    )
                    fb.add(
                        Table.ACTIONS,
                        verb=int(Verb.CHOOSE_OPTION),
                        seat=self._acting_seat,
                        src_table=int(Table.OPTIONS),
                        src_row=orow,
                        tgt_row=-1,
                    )

        # Populate FORECAST / CALC / STRUCT_REF / PUB_V2 trailer tables to match flags=15131
        if in_combat and enemy_crow >= 0:
            # route_summary=True requires >=1 MAP_NODES row in combat
            n0 = fb.add(Table.MAP_NODES, row=self._floor, col=0, point_type=1, state=3)
            n1 = fb.add(Table.MAP_NODES, row=self._floor + 1, col=0, point_type=1, state=1)
            fb.add(Table.MAP_EDGES, from_node_row=n0, to_node_row=n1)
            fc_row = np.zeros((1, FORECAST_N_COLS), dtype=np.int64)
            fc_row[0, ForecastCol.OWNER_ROW] = enemy_crow
            fc_row[0, ForecastCol.IDX] = 0
            fc_row[0, ForecastCol.INTENT_TYPE] = self._intent_attack
            fc_row[0, ForecastCol.HITS] = 1
            for s in range(4):
                fc_row[0, ForecastCol.DMG_SEAT0 + s] = (6 + 2 * s) if s < self._n_seats else -1
            fc_row[0, ForecastCol.AHEAD] = 1
            fc_row[0, ForecastCol.N_CAND] = 1
            fc_row[0, ForecastCol.PROB] = 10000
            fb.forecast = fc_row
            route_row = np.zeros((1, CALC_N_COLS[2]), dtype=np.int64)
            route_row[0, 0] = n1  # OWNER_ROW
            route_row[0, 1] = 10  # ROWS_TO_BOSS
            fb.calc = (
                np.zeros((0, CALC_N_COLS[0]), dtype=np.int64),
                np.zeros((0, CALC_N_COLS[1]), dtype=np.int64),
                route_row,
            )
        else:
            fb.forecast = np.zeros((0, FORECAST_N_COLS), dtype=np.int64)
            fb.calc = tuple(np.zeros((0, nc), dtype=np.int64) for nc in CALC_N_COLS)
        fb.struct_refs = np.zeros((0, STRUCT_REF_N_COLS), dtype=np.int64)
        fb.pub_v2 = tuple(np.zeros((0, nc), dtype=np.int64) for nc in PUB_V2_N_COLS)

        payload = fb.build(hashes=False)
        frame = parse_frame(payload, verify_hashes=False)
        acts = frame.table(Table.ACTIONS)
        seat_mask = (acts[:, ActionCol.SEAT] == self._acting_seat) if len(acts) > 0 else np.zeros(0, dtype=np.bool_)
        return frame, seat_mask, priv_opts

    def _make_obs(self) -> MpDecisionObs:
        frame, seat_mask, priv_opts = self._build_frame(MsgType.OBS, Result.IN_PROGRESS)
        wait_legal = self._compute_wait_legal(self._acting_seat)
        mp_excl_dec, mp_excl_act = detect_mp_exclusive(frame, self._acting_seat, wait_legal, seat_action_mask=seat_mask)
        waiting_rel = tuple(
            bool(self._waiting[(self._acting_seat + off) % self._n_seats]) for off in range(self._n_seats)
        )
        obs = MpDecisionObs(
            acting_seat=self._acting_seat,
            n_seats=self._n_seats,
            characters=self._chars,
            character_names=self._char_names,
            team_frame=frame,
            seat_action_mask=seat_mask,
            wait_legal=wait_legal,
            mp_exclusive_decision=mp_excl_dec,
            mp_exclusive_action_mask=mp_excl_act[: int(frame.n_actions)],
            all_seats_private_options=priv_opts,
            env_comm_enabled=self._comm_enabled,
            waiting_rel_seats=waiting_rel,
            wait_streak=int(self._wait_streak),
            max_wait_streak=64,
        )
        self._cur_obs = obs
        return obs

    def reset(
        self,
        *,
        seed: int,
        characters: Sequence[int],
        ascension: int = 10,
        flags: int = 15131,
        comm_enabled: bool | None = None,
    ) -> MpDecisionObs:
        del ascension, flags
        self._ep_id += 1
        self._comm_enabled = None if comm_enabled is None else bool(comm_enabled)
        self._rng = np.random.default_rng(int(seed))
        self._n_seats = len(characters)
        assert 1 <= self._n_seats <= 4
        self._chars = tuple(int(c) for c in characters)
        self._char_names = tuple(self._id_to_char.get(c, "IRONCLAD") for c in self._chars)
        self._step_idx = 0
        self._floor = 1
        self._combat_round = 1
        self._combat_id = 0
        self._max_hp = [60] * self._n_seats
        self._hp = [60] * self._n_seats
        self._energy = [3] * self._n_seats
        self._enemy_max_hp = 18 * self._n_seats
        self._enemy_hp = self._enemy_max_hp
        self._ended_turn = [False] * self._n_seats
        self._waiting = [False] * self._n_seats
        self._wait_streak = 0
        self._acting_seat = 0
        self._phase = "combat"
        self._prev_team_hp_frac = self._team_hp_frac()
        return self._make_obs()

    def step(self, action: int) -> tuple[MpDecisionObs | None, float, bool, bool, dict[str, Any]]:
        assert self._cur_obs is not None, "Call reset() before step()"
        obs = self._cur_obs
        frame = obs.team_frame
        n_sh = int(frame.n_actions)
        is_ooc = self._phase != "combat"
        cur_cid = -1 if is_ooc else self._combat_id
        prev_floor = self._floor
        prev_hp = self._prev_team_hp_frac

        is_wait = (action == WAIT_ACTION) or (obs.wait_legal and action == n_sh)
        wait_applied = False
        self._step_idx += 1

        if is_wait:
            assert obs.wait_legal, "WAIT attempted when wait_legal=False (anti-deadlock violation!)"
            self._waiting[self._acting_seat] = True
            self._wait_streak += 1
            wait_applied = True
            nxt = self._next_active_seat(self._acting_seat)
            assert nxt is not None
            self._acting_seat = nxt
        else:
            assert 0 <= action < n_sh and bool(obs.seat_action_mask[action]), (
                f"Illegal action {action} for seat {self._acting_seat} (n_sh={n_sh})"
            )
            acts = frame.table(Table.ACTIONS)
            verb = int(acts[action, ActionCol.VERB])
            if self._phase == "combat":
                # Any real combat action clears waiting flags for all seats (design §3.3)
                self._waiting = [False] * self._n_seats
                self._wait_streak = 0
                if verb == int(Verb.PLAY_CARD):
                    self._energy[self._acting_seat] = max(0, self._energy[self._acting_seat] - 1)
                    tgt = int(acts[action, ActionCol.TGT_ROW])
                    if tgt >= 0:
                        self._enemy_hp = max(0, self._enemy_hp - 12)
                    else:
                        self._hp[self._acting_seat] = min(self._max_hp[self._acting_seat], self._hp[self._acting_seat] + 2)
                elif verb == int(Verb.USE_POTION):
                    # Heal teammate slightly
                    ally = (self._acting_seat + 1) % self._n_seats
                    self._hp[ally] = min(self._max_hp[ally], self._hp[ally] + 4)
                elif verb == int(Verb.END_TURN):
                    self._ended_turn[self._acting_seat] = True

                # Check enemy defeated
                if self._enemy_hp <= 0:
                    self._floor += 1
                    self._phase = "card_reward"
                    self._acting_seat = 0
                else:
                    # Check if all alive seats ended turn -> enemy attacks, next round
                    if all(self._ended_turn[s] or self._hp[s] <= 0 for s in range(self._n_seats)):
                        for s in range(self._n_seats):
                            if self._hp[s] > 0:
                                self._hp[s] = max(0, self._hp[s] - (6 + 2 * s))
                        self._combat_round += 1
                        self._ended_turn = [False] * self._n_seats
                        self._waiting = [False] * self._n_seats
                        self._energy = [3] * self._n_seats
                        self._acting_seat = 0
                    else:
                        nxt = self._next_active_seat(self._acting_seat)
                        if nxt is not None:
                            self._acting_seat = nxt
            elif self._phase == "card_reward":
                if self.include_ooc_votes and self._n_seats > 1:
                    self._phase = "map_vote" if (self._floor % 2 == 0) else "shared_event"
                else:
                    self._start_next_combat()
            else:
                # Vote completed -> enter next combat
                self._start_next_combat()

        # Check terminal conditions
        all_dead = all(h <= 0 for h in self._hp)
        won = self._floor >= 4
        hit_cap = self._step_idx >= self.max_steps

        terminated = bool(all_dead or won)
        truncated = bool((not terminated) and hit_cap)

        # Team reward (same structure as spire.rewards)
        new_hp = self._team_hp_frac()
        phi_prev = self.reward_cfg.hp_coef * prev_hp
        phi_next = 0.0 if terminated else (self.reward_cfg.hp_coef * new_hp)
        r_floor = self.reward_cfg.floor * max(0, self._floor - prev_floor)
        r_hp = self.reward_cfg.gamma * phi_next - phi_prev
        r_term = (self.reward_cfg.win if won else self.reward_cfg.death) if terminated else 0.0
        team_reward = float(r_floor + r_hp + r_term)
        self._prev_team_hp_frac = new_hp

        info: dict[str, Any] = {
            "result": "win" if won else ("loss" if all_dead else ("truncated" if truncated else "in_progress")),
            "total_floor": self._floor,
            "is_ooc": is_ooc,
            "combat_id": cur_cid,
            "wait_applied": wait_applied,
            "terminal_frame": None,
        }

        if terminated or truncated:
            res = Result.WIN if won else Result.LOSS
            term_f, _, _ = self._build_frame(MsgType.TERMINAL, int(res))
            info["terminal_frame"] = term_f
            self._cur_obs = None
            return None, team_reward, terminated, truncated, info

        next_obs = self._make_obs()
        return next_obs, team_reward, False, False, info

    def _start_next_combat(self) -> None:
        self._phase = "combat"
        self._combat_id += 1
        self._combat_round = 1
        self._enemy_hp = self._enemy_max_hp
        self._ended_turn = [False] * self._n_seats
        self._waiting = [False] * self._n_seats
        self._wait_streak = 0
        self._energy = [3] * self._n_seats
        self._acting_seat = 0

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- Real SpireHost Multi-Seat Fallback


class SpireHostMpEnvFallback:
    """Thin real-SpireHost 2-4 seat wrapper implementing `MpEnvProtocol` directly on `HostProcess`.

    Used to verify real C# SpireHost multiplayer wire-frame compatibility before `mp_env.py` lands.
    """

    def __init__(
        self,
        host_cmd: Sequence[str],
        vocab: Vocab,
        *,
        catalog: Catalog | None = None,
        max_decisions: int = 2000,
        reward_cfg: RewardConfig = RewardConfig(),
    ) -> None:
        from spire.host import HostConfig, HostProcess

        self.vocab = vocab
        self.catalog = catalog
        self._mend_key_id = resolve_mend_key_id(vocab)
        self._mp_only_card_ids = resolve_mp_only_card_ids(catalog)
        self.max_decisions = int(max_decisions)
        self.reward_cfg = reward_cfg
        self.room_ids = RoomIds.from_vocab(vocab)
        self._host = HostProcess(HostConfig(command=tuple(host_cmd)))
        self._id_to_char = {int(vocab["character"].index[ch]): ch for ch in CHARS if ch in vocab["character"].index}

        self._frame: Frame | None = None
        self._n_seats = 1
        self._chars: tuple[int, ...] = ()
        self._char_names: tuple[str, ...] = ()
        self._waiting: list[bool] = []
        self._wait_streak = 0
        self._acting_seat = 0
        self._decisions = 0
        self._reward_tracker = IncrementalTeamRewardTracker(self.room_ids, self.reward_cfg)
        self._comm_enabled: bool | None = None
        self._cur_obs: MpDecisionObs | None = None

    def _active_seats_in_frame(self, f: Frame) -> list[int]:
        acts = f.table(Table.ACTIONS)
        if len(acts) == 0:
            return []
        seats = sorted({int(s) for s in acts[:, ActionCol.SEAT].tolist() if int(s) >= 0})
        return seats

    def _pick_next_seat(self, f: Frame, after_seat: int | None = None) -> int:
        in_combat = bool(int(f.gvals[G.IN_COMBAT]))
        frame_act = int(f.gvals[G.ACTING_SEAT])
        if (not in_combat) and 0 <= frame_act < self._n_seats:
            return frame_act
        avail = self._active_seats_in_frame(f)
        if not avail:
            return max(0, frame_act)
        non_wait = [s for s in avail if not self._waiting[s]]
        if not non_wait:
            self._waiting = [False] * self._n_seats
            non_wait = avail
        if after_seat is None:
            return non_wait[0]
        for off in range(1, self._n_seats + 1):
            cand = (after_seat + off) % self._n_seats
            if cand in non_wait:
                return cand
        return non_wait[0]

    def _wait_legal(self, f: Frame, seat: int) -> bool:
        if self._n_seats <= 1 or not bool(int(f.gvals[G.IN_COMBAT])):
            return False
        avail = self._active_seats_in_frame(f)
        other_non_wait = [s for s in avail if s != seat and not self._waiting[s]]
        return len(other_non_wait) > 0

    def _make_obs(self, f: Frame) -> MpDecisionObs:
        acts = f.table(Table.ACTIONS)
        if len(acts) > 0:
            mask = acts[:, ActionCol.SEAT] == self._acting_seat
            if not bool(mask.any()):
                mask = np.ones(len(acts), dtype=np.bool_)
        else:
            mask = np.zeros(0, dtype=np.bool_)
        wl = self._wait_legal(f, self._acting_seat)
        mp_excl_dec, mp_excl_act = detect_mp_exclusive(
            f,
            self._acting_seat,
            wl,
            seat_action_mask=mask,
            mend_key_id=getattr(self, "_mend_key_id", -1),
            mp_only_card_ids=getattr(self, "_mp_only_card_ids", frozenset()),
        )
        waiting_rel = tuple(
            bool(self._waiting[(self._acting_seat + off) % self._n_seats]) for off in range(self._n_seats)
        )
        obs = MpDecisionObs(
            acting_seat=self._acting_seat,
            n_seats=self._n_seats,
            characters=self._chars,
            character_names=self._char_names,
            team_frame=f,
            seat_action_mask=mask,
            wait_legal=wl,
            mp_exclusive_decision=mp_excl_dec,
            mp_exclusive_action_mask=mp_excl_act[: int(f.n_actions)],
            env_comm_enabled=self._comm_enabled,
            waiting_rel_seats=waiting_rel,
            wait_streak=int(self._wait_streak),
            max_wait_streak=64,
        )
        self._cur_obs = obs
        return obs

    def reset(
        self,
        *,
        seed: int,
        characters: Sequence[int],
        ascension: int = 10,
        flags: int = 15131,
        comm_enabled: bool | None = None,
    ) -> MpDecisionObs:
        self._n_seats = len(characters)
        self._chars = tuple(int(c) for c in characters)
        self._char_names = tuple(self._id_to_char.get(c, "IRONCLAD") for c in self._chars)
        self._waiting = [False] * self._n_seats
        self._wait_streak = 0
        self._decisions = 0
        self._comm_enabled = None if comm_enabled is None else bool(comm_enabled)
        f = self._host.reset(
            seed=int(seed),
            characters=self._chars,
            ascension=int(ascension),
            view_mode=int(ViewMode.TEAM),
            view_seat=-1,
            flags=int(flags),
        )
        self._frame = f
        self._reward_tracker.reset(frame_facts(f))
        self._acting_seat = self._pick_next_seat(f, after_seat=None)
        return self._make_obs(f)

    def step(self, action: int) -> tuple[MpDecisionObs | None, float, bool, bool, dict[str, Any]]:
        assert self._frame is not None and self._cur_obs is not None
        f = self._frame
        obs = self._cur_obs
        n_sh = int(f.n_actions)
        is_ooc = not bool(int(f.gvals[G.IN_COMBAT]))
        is_wait = (action == WAIT_ACTION) or (obs.wait_legal and action == n_sh)
        self._decisions += 1

        if is_wait:
            assert obs.wait_legal
            self._waiting[self._acting_seat] = True
            self._wait_streak += 1
            self._acting_seat = self._pick_next_seat(f, after_seat=self._acting_seat)
            next_obs = self._make_obs(f)
            return next_obs, 0.0, False, False, {
                "result": "in_progress",
                "total_floor": int(f.gvals[G.TOTAL_FLOOR]),
                "is_ooc": is_ooc,
                "combat_id": -1 if is_ooc else int(f.gvals[G.TOTAL_FLOOR]),
                "wait_applied": True,
                "terminal_frame": None,
            }

        self._waiting = [False] * self._n_seats
        self._wait_streak = 0
        f_next = self._host.step(int(action))
        self._frame = f_next
        team_reward, combat_id, outcome = self._reward_tracker.step(frame_facts(f_next))

        dropped = bool(outcome.dropped)
        terminated = (not f_next.is_obs) and outcome.finished and (not dropped)
        truncated = ((not f_next.is_obs) and (not terminated)) or (self._decisions >= self.max_decisions)
        if dropped:
            res_str = outcome.name.lower()
            res_name = outcome.name
        elif not f_next.is_obs:
            res_str = Result(f_next.result).name.lower()
            res_name = Result(f_next.result).name
        elif truncated:
            res_str = "step_cap"
            res_name = "STEP_CAP"
        else:
            res_str = "in_progress"
            res_name = "IN_PROGRESS"
        info = {
            "result": res_str,
            "result_name": res_name,
            "dropped": dropped,
            "total_floor": int(f_next.gvals[G.TOTAL_FLOOR]),
            "is_ooc": is_ooc,
            "combat_id": combat_id,
            "wait_applied": False,
            "terminal_frame": f_next if (terminated or truncated) else None,
        }
        if terminated or truncated:
            self._cur_obs = None
            return None, team_reward, terminated, truncated, info

        self._acting_seat = self._pick_next_seat(f_next, after_seat=self._acting_seat)
        return self._make_obs(f_next), team_reward, False, False, info

    def close(self) -> None:
        self._host.close()


def try_import_mp_env() -> Any | None:
    """Import `spire_coop.multiplayer.env.mp_env`."""
    try:
        import spire_coop.multiplayer.env.mp_env as mp_env  # type: ignore[import-not-found]
        return mp_env
    except ImportError:
        return None


def _private_snapshots_to_comm_options(
    snapshots: dict[int, Any],
    *,
    use_rel_seat: bool = True,
) -> list[CommPrivateOption]:
    """Convert `mp_env.PrivateScreenSnapshot` mapping into structured `CommPrivateOption` tokens."""
    out: list[CommPrivateOption] = []
    for _k, snap in snapshots.items():
        seat_idx = int(snap.rel_seat) if use_rel_seat else int(snap.abs_seat)
        sk = int(snap.kind)
        if len(snap.offer_cards) > 0:
            for row in snap.offer_cards:
                out.append(
                    CommPrivateOption(
                        seat=seat_idx,
                        screen_kind=sk,
                        option_kind=0,
                        entity_cat="card",
                        entity_vocab_id=int(row[CardCol.CARD_ID]),
                        amount=int(row[CardCol.UPGRADE_LEVEL]),
                        flags=int(row[CardCol.KEYWORD_BITS]),
                    )
                )
        if len(snap.choice_cards) > 0:
            for row in snap.choice_cards:
                out.append(
                    CommPrivateOption(
                        seat=seat_idx,
                        screen_kind=sk,
                        option_kind=0,
                        entity_cat="card",
                        entity_vocab_id=int(row[CardCol.CARD_ID]),
                        amount=int(row[CardCol.UPGRADE_LEVEL]),
                    )
                )
        if len(snap.offer_relics) > 0:
            for row in snap.offer_relics:
                out.append(
                    CommPrivateOption(
                        seat=seat_idx,
                        screen_kind=sk,
                        option_kind=int(OptionKind.TREASURE_RELIC),
                        entity_cat="relic",
                        entity_vocab_id=int(row[RelicCol.RELIC_ID]),
                        amount=int(row[RelicCol.COUNTER]),
                    )
                )
        if len(snap.offer_potions) > 0:
            for row in snap.offer_potions:
                out.append(
                    CommPrivateOption(
                        seat=seat_idx,
                        screen_kind=sk,
                        option_kind=int(OptionKind.REWARD_ITEM),
                        entity_cat="potion",
                        entity_vocab_id=int(row[PotionCol.POTION_ID]),
                    )
                )
        if len(snap.options) > 0:
            for row in snap.options:
                out.append(
                    CommPrivateOption(
                        seat=seat_idx,
                        screen_kind=sk,
                        option_kind=int(row[OptionCol.KIND]),
                        entity_cat="",
                        entity_vocab_id=0,
                        price=int(row[OptionCol.PRICE]),
                        amount=int(row[OptionCol.AMOUNT]),
                        flags=int(row[OptionCol.FLAGS]),
                    )
                )
    return out


class MultiplayerEnvAdapter:
    """Thin adapter connecting multiplayer A's real `mp_env.MultiplayerEnv` to `MpEnvProtocol`.

    Bridges:
      - `SeatObservation` -> `MpDecisionObs` (`ego_frame` as `seat_frame` with `seat_frame_is_ego=True`,
        `raw_frame` as `team_frame`, `legal_host_actions` as `ego_to_raw_actions`)
      - `PrivateScreenSnapshot` -> `CommPrivateOption`
      - `TeammateIntent` -> `CommActionIntent`
      - `raw_frame` history -> exact `spire.rewards` scalar `team_reward`
    """

    def __init__(
        self,
        mp_env_inst: Any,
        vocab: Vocab,
        *,
        catalog: Catalog | None = None,
        reward_cfg: RewardConfig = RewardConfig(),
    ) -> None:
        self.env = mp_env_inst
        self.vocab = vocab
        self.catalog = catalog
        self._mend_key_id = resolve_mend_key_id(vocab)
        self._mp_only_card_ids = resolve_mp_only_card_ids(catalog)
        self.reward_cfg = reward_cfg
        self.room_ids = RoomIds.from_vocab(vocab)
        self._id_to_char = {int(vocab["character"].index[ch]): ch for ch in CHARS if ch in vocab["character"].index}
        self._cur_seat_obs: Any = None
        self._reward_tracker = IncrementalTeamRewardTracker(self.room_ids, self.reward_cfg)
        self._last_host_step_id = -1

    def _convert_obs(self, sobs: Any) -> MpDecisionObs:
        n_seats = int(sobs.n_seats)
        # Reconstruct absolute-seat character tuple from rel_to_abs_seat & lineup_rel_char_ids
        abs_chars = [0] * n_seats
        for rel_i, abs_s in enumerate(sobs.rel_to_abs_seat):
            abs_chars[int(abs_s)] = int(sobs.lineup_rel_char_ids[rel_i])
        char_names = tuple(self._id_to_char.get(c, "IRONCLAD") for c in abs_chars)

        n_local_sh = len(sobs.legal_host_actions)
        seat_mask = np.ones(n_local_sh, dtype=np.bool_)
        # Detect mp-exclusive on ego_frame (viewer is seat 0!)
        mp_excl_dec, mp_excl_act = detect_mp_exclusive(
            sobs.ego_frame,
            acting_seat=0,
            wait_legal=bool(sobs.has_wait),
            seat_action_mask=seat_mask,
            mend_key_id=self._mend_key_id,
            mp_only_card_ids=self._mp_only_card_ids,
        )

        # Convert teammate private screen snapshots (already relative to viewer=0; empty when comm_off)
        priv_opts = _private_snapshots_to_comm_options(dict(sobs.teammate_private_screens), use_rel_seat=True)

        # Centralized Critic privileged view: ALL seats' private screens (keyed by abs_seat),
        # ALWAYS populated regardless of comm_enabled (CTDE isolation).
        if hasattr(self.env, "critic_private_screens"):
            critic_priv_opts = _private_snapshots_to_comm_options(
                dict(self.env.critic_private_screens()), use_rel_seat=False
            )
        else:
            critic_priv_opts = list(priv_opts)

        waiting_rel = tuple(bool(x) for x in getattr(sobs, "waiting_rel_seats", ()))
        if len(waiting_rel) != n_seats:
            waiting_rel = tuple(False for _ in range(n_seats))

        return MpDecisionObs(
            acting_seat=int(sobs.seat),
            n_seats=n_seats,
            characters=tuple(abs_chars),
            character_names=char_names,
            team_frame=sobs.raw_frame,
            seat_action_mask=seat_mask,
            wait_legal=bool(sobs.has_wait),
            seat_frame=sobs.ego_frame,
            seat_frame_is_ego=True,
            ego_to_raw_actions=tuple(int(x) for x in sobs.legal_host_actions),
            mp_exclusive_decision=mp_excl_dec,
            mp_exclusive_action_mask=mp_excl_act[:n_local_sh],
            all_seats_private_options=priv_opts,
            critic_private_options=critic_priv_opts,
            env_comm_enabled=bool(sobs.comm_enabled),
            waiting_rel_seats=waiting_rel,
            wait_streak=int(getattr(sobs, "wait_streak", 0)),
            max_wait_streak=int(getattr(sobs, "max_wait_streak", 64)),
        )

    def reset(
        self,
        *,
        seed: int,
        characters: Sequence[int],
        ascension: int = 10,
        flags: int = 15131,
        comm_enabled: bool | None = None,
    ) -> MpDecisionObs:
        sobs, term = self.env.reset(
            seed=seed,
            characters=list(characters),
            ascension=ascension,
            comm_enabled=comm_enabled,
            flags=flags,
        )
        if sobs is None:
            raise RuntimeError(f"MultiplayerEnv terminated immediately on reset: {term}")
        self._cur_seat_obs = sobs
        self._reward_tracker.reset(frame_facts(sobs.raw_frame))
        self._last_host_step_id = int(sobs.host_step_id)
        return self._convert_obs(sobs)

    def step(self, action: int) -> tuple[MpDecisionObs | None, float, bool, bool, dict[str, Any]]:
        assert self._cur_seat_obs is not None, "Call reset() before step()"
        sobs = self._cur_seat_obs
        n_local_sh = len(sobs.legal_host_actions)
        is_wait = (action == WAIT_ACTION) or (bool(sobs.has_wait) and action == n_local_sh)
        local_act = int(sobs.wait_action_index) if is_wait else int(action)
        prev_ooc = not bool(sobs.in_combat)
        prev_floor = int(sobs.total_floor)

        next_sobs, done, step_info = self.env.step(local_act)
        team_reward = 0.0

        # O(1) incremental reward update whenever SpireHost advanced (or terminated)
        new_raw = None
        if done and step_info.terminal is not None and step_info.terminal.raw_terminal_frame is not None:
            new_raw = step_info.terminal.raw_terminal_frame
        elif next_sobs is not None and int(next_sobs.host_step_id) != self._last_host_step_id:
            new_raw = next_sobs.raw_frame
            self._last_host_step_id = int(next_sobs.host_step_id)

        combat_id = self._reward_tracker.combat_id
        rw_outcome = self._reward_tracker.outcome
        if new_raw is not None and (new_raw.is_obs or new_raw.is_terminal):
            team_reward, combat_id, rw_outcome = self._reward_tracker.step(frame_facts(new_raw))

        if done or next_sobs is None:
            term = step_info.terminal
            outcome_str = term.outcome if term is not None else "error"
            result_name = term.result_name if term is not None else "ERROR"
            is_step_cap = result_name == "STEP_CAP"
            dropped = bool(
                rw_outcome.dropped
                or result_name in ("ABORTED", "ERROR")
                or (outcome_str == "error" and not is_step_cap)
            )
            terminated = (outcome_str in ("win", "loss")) and (not dropped)
            truncated = not terminated
            if dropped:
                team_reward = 0.0
                res_label = "overflow" if rw_outcome == Outcome.OVERFLOW else (
                    "aborted" if result_name == "ABORTED" else "error"
                )
            elif is_step_cap:
                res_label = "step_cap"
            else:
                res_label = outcome_str
            info = {
                "result": res_label,
                "result_name": result_name,
                "dropped": dropped,
                "total_floor": int(term.final_floor) if term is not None else prev_floor,
                "is_ooc": prev_ooc,
                "combat_id": combat_id,
                "wait_applied": bool(step_info.is_wait),
                "terminal_frame": term.raw_terminal_frame if term is not None else None,
            }
            self._cur_seat_obs = None
            return None, team_reward, terminated, truncated, info

        self._cur_seat_obs = next_sobs
        info = {
            "result": "in_progress",
            "result_name": "IN_PROGRESS",
            "dropped": False,
            "total_floor": int(next_sobs.total_floor),
            "is_ooc": prev_ooc,
            "combat_id": combat_id,
            "wait_applied": bool(step_info.is_wait),
            "terminal_frame": None,
        }
        return self._convert_obs(next_sobs), team_reward, False, False, info

    def close(self) -> None:
        if hasattr(self.env, "host") and hasattr(self.env.host, "close"):
            self.env.host.close()


__all__ = [
    "AUX_BIASED_GREEDY_ATK",
    "AUX_BIASED_GREEDY_DEF",
    "AUX_BIASED_IMPATIENT",
    "AUX_BIASED_TYPES",
    "AUX_CURRENT",
    "AUX_EPS_RANDOM",
    "AUX_OLD_CKPT",
    "AUX_SUBOPTIMAL",
    "AuxScheduleConfig",
    "CHARS",
    "CLEAN_AUX_CFG",
    "EXCL_CATEGORIES",
    "IncrementalTeamRewardTracker",
    "MpDecisionObs",
    "MpEnvProtocol",
    "MultiplayerEnvAdapter",
    "SeatRoleSpec",
    "SpireHostMpEnvFallback",
    "SyntheticMpEnv",
    "TeamCombatPotentialTracker",
    "UnifiedCoopPBRSTracker",
    "WAIT_ACTION",
    "build_biased_action_masks",
    "compute_team_combat_potential",
    "detect_mp_exclusive",
    "detect_mp_exclusive_detailed",
    "resolve_card_combat_style_ids",
    "resolve_mend_key_id",
    "resolve_mp_only_card_ids",
    "sample_episode_roles",
    "select_action_with_aux",
    "try_import_mp_env",
]
