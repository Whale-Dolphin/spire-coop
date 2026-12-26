"""Global B2 (`GlobalPolicy + team_features`) PPO Rollout Pool & Trajectory Collector.

Drives `MultiplayerEnv(build_ego_frame=False, enable_wait=False, offer_undo_end_turn=False)`
with `JointCombatDriver` so every open combat decision uses ONE global full-team frame and
ONE full-team Host action table (no Ego rotation, no WAIT, no per-seat round-robin).

Directly reuses SpireNet v2.0 / M2 verified primitives (import-only; zero edits to
`multiplayer/` or `spirenet/`):
  - `IncrementalTeamRewardTracker` (`spirenet` reward mode) + `apply_shaping_fade_to_rewards`
  - `compute_macro_micro_gae_stitched` (`lam=0.99`, `seat_trace_decay`)
  - `compute_treasure_vote_collision_reward` (optional mild OOC collision shaping)
  - `MpLossSeedPool` + `is_forbidden_mp_seed` (strict eval-panel & 3M-band exclusion)
  - `sample_actions_logp_and_maxp` (exact `legal_uniform_log_probs` rollout/learner parity)
"""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from spire.host import HostConfig, HostProcess
from spire.proto import Frame
from spire.rewards import RewardConfig, RoomIds, frame_facts
from spire.schema import (
    ActionCol,
    CreatureCol,
    CreatureKind,
    G,
    Kind,
    OptionCol,
    OptionKind,
    SeatCol,
    Table,
    TreasurePhase,
    Verb,
)
from spire.temperature import COMBAT_KINDS
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab
from spire_coop.config import default_host_cmd, default_vocab_path
from spire_coop.models.global_policy import (
    GlobalFrame,
    GlobalPolicy,
    collate_global_batch,
    move_batch_to_device,
)
from spire_coop.multiplayer.distill.env_pool import load_all_excluded_mp_seeds
from spire_coop.multiplayer.distill.rollout import (
    MacroMicroSegment,
    apply_shaping_fade_to_rewards,
    build_exploration_table,
    compute_macro_micro_gae_stitched,
    is_vote_explore_frame,
)
from spire_coop.multiplayer.env.env_adapter import (
    CHARS,
    IncrementalTeamRewardTracker,
    resolve_mend_key_id,
    resolve_mp_only_card_ids,
)
from spire_coop.multiplayer.env.joint_env import JointCombatDriver
from spire_coop.multiplayer.env.mp_env import (
    HelperAiConfig,
    MpEnvConfig,
    MultiplayerEnv,
    strip_frame_trailers,
)
from spire_coop.multiplayer.global_data import PANEL_DIRS, active_combat_seats, new_cycle_bans
from spire_coop.multiplayer.rl.ppo_pool import (
    MpLossSeedPool,
    compute_treasure_vote_collision_reward,
    is_forbidden_mp_seed,
    sample_actions_logp_and_maxp,
)
from spire_coop.runtime.fast_worker_ipc import pipelined_step_hosts

DEFAULT_EXPLORATION_BY_KIND = "1:0.01,5:0.025,6:0.025,7:0.025,8:0.025,9:0.025"


def collect_global_excluded_seeds() -> frozenset[int]:
    """Union of all multiplayer/solo eval panel seeds (never admitted or sampled in PPO)."""
    seeds: set[int] = set(load_all_excluded_mp_seeds(list(PANEL_DIRS)))
    return frozenset(int(s) for s in seeds)


def _sample_fresh_seed(rng: np.random.Generator, excluded: frozenset[int]) -> int:
    for _ in range(1000):
        # Safe positive 31-bit band well away from reserved [3_000_000, 3_010_000) and [2^55, 2^61)
        s = int(rng.integers(10_000_000, 2_000_000_000))
        if not is_forbidden_mp_seed(s, excluded):
            return s
    raise RuntimeError("failed to sample a non-forbidden training seed")


def _encode_global_frame(
    tok: Tokenizer,
    raw: Frame,
    *,
    free: bool,
    default_seat: int,
    menu_bans: Sequence[Any],
) -> GlobalFrame:
    """Encode raw SpireHost frame identically to `GlobalPolicy.encode` + `GlobalPolicy.decide`."""
    frame = strip_frame_trailers(
        raw,
        keep_structured_refs=tok.config.structured_obs,
        keep_public_inputs_v2=tok.config.public_inputs_v2,
    )
    sample = tok.encode(frame)
    owners = frame.actions[:, int(ActionCol.SEAT)]
    if free:
        forced = int(frame.gvals[int(G.ACTING_SEAT)])
        if forced >= 0:
            legal = owners == forced
        else:
            legal = np.isin(owners, active_combat_seats(frame, int(frame.gvals[int(G.N_SEATS)])))
    else:
        legal = owners == int(default_seat)
        cb = menu_bans[int(default_seat)]
        cb.observe(frame, sample)
        if cb.active_bans:
            allowed = legal.copy()
            allowed[list(cb.active_bans)] = False
            if allowed.any():
                legal = allowed
            else:
                cb.clear()
    if not legal.any() or sample.n_actions != len(legal):
        raise ValueError("empty or misaligned global action table")
    return GlobalFrame(sample, legal)


def _has_mp_exclusive_action(
    raw: Frame,
    legal: np.ndarray,
    *,
    mend_key_id: int,
    mp_only_card_ids: frozenset[int],
) -> bool:
    """True if any legal action is MEND, ally-targeted, MP-only card, or multiplayer vote."""
    n_seats = int(raw.gvals[int(G.N_SEATS)])
    if n_seats <= 1:
        return False
    kind = int(raw.gvals[int(G.KIND)])
    if kind == int(Kind.TREASURE) and int(raw.gvals[int(G.KIND_SUB)]) == int(TreasurePhase.RELIC):
        return True
    if is_vote_explore_frame(raw):
        return True
    acts = raw.actions
    opts = raw.table(Table.OPTIONS)
    cards = raw.table(Table.CARDS)
    creatures = raw.table(Table.CREATURES)
    for h in np.flatnonzero(legal):
        ar = acts[int(h)]
        verb = int(ar[int(ActionCol.VERB)])
        actor_seat = int(ar[int(ActionCol.SEAT)])
        tgt_row = int(ar[int(ActionCol.TGT_ROW)])
        if 0 <= tgt_row < len(creatures):
            ck = int(creatures[tgt_row, int(CreatureCol.KIND)])
            cs = int(creatures[tgt_row, int(CreatureCol.SEAT)])
            if ck == int(CreatureKind.PLAYER) and cs != actor_seat:
                return True
        if verb == int(Verb.CHOOSE_OPTION) and int(ar[int(ActionCol.SRC_TABLE)]) == int(Table.OPTIONS):
            sr = int(ar[int(ActionCol.SRC_ROW)])
            if 0 <= sr < len(opts):
                if int(opts[sr, int(OptionCol.KIND)]) == int(OptionKind.REST_OPTION):
                    if mend_key_id >= 0 and int(opts[sr, int(OptionCol.KEY_ID)]) == mend_key_id:
                        return True
        if mp_only_card_ids and int(ar[int(ActionCol.SRC_TABLE)]) == int(Table.CARDS):
            sr = int(ar[int(ActionCol.SRC_ROW)])
            if 0 <= sr < len(cards) and int(cards[sr, 0]) in mp_only_card_ids:
                return True
    return False


def _record_ooc_telemetry(
    raw: Frame,
    acting_seat: int,
    host_action: int,
    legal: np.ndarray,
    *,
    mend_key_id: int,
    stats: dict[str, int],
) -> None:
    """Update lightweight OOC behavioral telemetry (TREASURE collisions & REST MEND quality)."""
    n_seats = int(raw.gvals[int(G.N_SEATS)])
    if n_seats <= 1:
        return
    kind = int(raw.gvals[int(G.KIND)])
    acts = raw.actions
    opts = raw.table(Table.OPTIONS)
    if kind == int(Kind.TREASURE) and int(raw.gvals[int(G.KIND_SUB)]) == int(TreasurePhase.RELIC):
        all_bits = (1 << min(n_seats, 4)) - 1
        other_bits = all_bits & ~(1 << int(acting_seat))
        other_voted_any = False
        has_unvoted = False
        chosen_collided = False
        for h in np.flatnonzero(legal):
            ar = acts[int(h)]
            if int(ar[int(ActionCol.VERB)]) != int(Verb.CHOOSE_OPTION):
                continue
            if int(ar[int(ActionCol.SRC_TABLE)]) != int(Table.OPTIONS):
                continue
            sr = int(ar[int(ActionCol.SRC_ROW)])
            if not (0 <= sr < len(opts)) or int(opts[sr, int(OptionCol.KIND)]) != int(
                OptionKind.TREASURE_RELIC
            ):
                continue
            ov = bool((int(opts[sr, int(OptionCol.FLAGS)]) >> 7) & other_bits)
            if ov:
                other_voted_any = True
                if int(h) == int(host_action):
                    chosen_collided = True
            else:
                has_unvoted = True
        if other_voted_any and has_unvoted:
            stats["treasure_avoidable_rounds"] += 1
            if chosen_collided:
                stats["treasure_avoidable_collisions"] += 1
    elif kind == int(Kind.REST):
        stats["rest_decisions"] += 1
        ar = acts[int(host_action)]
        if int(ar[int(ActionCol.VERB)]) == int(Verb.CHOOSE_OPTION) and int(
            ar[int(ActionCol.SRC_TABLE)]
        ) == int(Table.OPTIONS):
            sr = int(ar[int(ActionCol.SRC_ROW)])
            if 0 <= sr < len(opts) and int(opts[sr, int(OptionCol.KIND)]) == int(OptionKind.REST_OPTION):
                if mend_key_id >= 0 and int(opts[sr, int(OptionCol.KEY_ID)]) == mend_key_id:
                    stats["mend_actions"] += 1
                    tgt_seat = int(ar[int(ActionCol.AUX)])
                    seats_tbl = raw.table(Table.SEATS)
                    if 0 <= tgt_seat < len(seats_tbl):
                        hp = float(seats_tbl[tgt_seat, int(SeatCol.HP)])
                        mhp = max(1.0, float(seats_tbl[tgt_seat, int(SeatCol.MAX_HP)]))
                        if hp / mhp >= 0.999:
                            stats["mend_full_hp_actions"] += 1


@dataclass
class GlobalPPOPoolConfig:
    host_cmd: str = str(default_host_cmd())
    vocab_dir: str = str(default_vocab_path().parent)
    n_workers: int = 2
    envs_per_worker: int = 2
    seat_choices: tuple[int, ...] = (2, 3, 4)
    seat_probs: tuple[float, ...] = (0.35, 0.25, 0.40)
    ascension: int = 10
    reset_flags: int = 15131
    max_host_steps: int = 8000
    ask_every_seat: bool = False
    segment_len: int = 128
    seed: int = 20261216
    seed_offset: int = 0
    # SpireNet v2.0 reward config
    floor_reward: float = 0.01
    elite_reward: float = 0.02
    boss_reward: float = 0.10
    win_reward: float = 1.0
    loss_reward: float = -0.1
    hp_coef: float = 0.02
    reward_gamma: float = 0.9998
    caps_as_failure: bool = True
    # Optional mild OOC anti-pathology shaping (never fades with r_prog)
    treasure_collision_penalty: float = 0.0
    full_hp_mend_penalty: float = 0.0
    # Behavior policy sampling (calibrated for Global B2 SFT: Scheme B)
    combat_temperature: float = 0.15
    ooc_temperature: float = 0.40
    exploration_by_kind: str = DEFAULT_EXPLORATION_BY_KIND
    mp_vote_explore_eps: float = 0.025
    # Hard-case seed replay (strictly excludes eval panels & 3M band)
    hard_case_p: float = 0.25
    hard_case_pool_size: int = 512
    hard_case_max_replays: int = 3
    hard_case_max_age_updates: int = 3000
    pair_host_starts: bool = False


@dataclass
class GlobalPPOStepItem:
    """One Global B2 PPO transition (single full-team frame, Host Action ID)."""

    frame: GlobalFrame
    action: int  # chosen Host Action ID in [0..n_actions-1]
    n_actions: int
    n_legal: int
    acting_seat: int  # seat that executed `action` (or default_seat on OOC)
    n_seats: int
    is_combat: bool
    frame_kind: int
    combat_id: int
    step_in_ep: int
    logp_old: float
    value_old: float = 0.0
    behavior_temp: float = 0.5
    behavior_eps: float = 0.0
    beh_max_prob: float = 0.0
    is_vote_explore: bool = False
    has_mp_exclusive: bool = False
    is_replay: bool = False
    # Rewards & GAE targets
    reward: float = 0.0
    r_prog: float = 0.0
    advantage: float = 0.0
    ret: float = 0.0
    win: float = 0.0
    win_mask: bool = False
    gen_update: int = 0
    ep_key: tuple[int, int, int] = (0, 0, 0)


@dataclass
class _PendingGlobalSeg:
    ep_key: tuple[int, int, int]
    start_step: int
    n_seats: int
    items: list[GlobalPPOStepItem]
    terminated: bool
    won: bool
    dropped: bool
    bootstrap_frame: GlobalFrame | None = None
    bootstrap_n_seats: int = 1
    bootstrap_acting_seat: int = 0


def _make_reward_cfg(cfg: GlobalPPOPoolConfig) -> RewardConfig:
    return RewardConfig(
        floor=float(cfg.floor_reward),
        elite=float(cfg.elite_reward),
        boss=float(cfg.boss_reward),
        win=float(cfg.win_reward),
        death=float(cfg.loss_reward),
        hp_coef=float(cfg.hp_coef),
        gamma=float(cfg.reward_gamma),
        caps_as_failure=bool(cfg.caps_as_failure),
    )


def _fresh_stats() -> dict[str, Any]:
    return {
        "episodes_completed": 0,
        "episodes_dropped": 0,
        "episodes_won": 0,
        "fresh_episodes": 0,
        "fresh_wins": 0,
        "replay_episodes": 0,
        "replay_wins": 0,
        "fresh_ep_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
        "fresh_win_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
        "replay_ep_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
        "replay_win_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
        "floor_sum_by_seats": {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
        "ep_count_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
        "act3_boss_deaths_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
        "env_decisions": 0,
        "forced_skipped": 0,
        "treasure_avoidable_rounds": 0,
        "treasure_avoidable_collisions": 0,
        "rest_decisions": 0,
        "mend_actions": 0,
        "mend_full_hp_actions": 0,
        "actor_infer_s": 0.0,
        "critic_infer_s": 0.0,
    }


def _merge_stats(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, dict):
            sub = dst.setdefault(k, {})
            for sk, sv in v.items():
                sub[sk] = sub.get(sk, 0) + sv
        elif isinstance(v, (int, float)):
            dst[k] = dst.get(k, 0) + v


class _RolloutHost(HostProcess):
    """Deliver a previously dispatched STEP through MultiplayerEnv's normal error handling."""

    reply: tuple[int, int, Frame | Exception] | None = None

    def step(self, action_index: int, *, step_id: int | None = None) -> Frame:
        if self.reply is None:
            return super().step(action_index, step_id=step_id)
        action, expected_step, result = self.reply
        self.reply = None
        if (action_index, step_id) != (action, expected_step):
            raise RuntimeError("Pipelined STEP does not match the pending action")
        if isinstance(result, Exception):
            raise result
        return result


class _GlobalEnvSlot:
    """One persistent SpireHost MultiplayerEnv slot managed by a worker or in-process pool."""

    def __init__(
        self,
        slot_id: int,
        worker_id: int,
        cfg: GlobalPPOPoolConfig,
        vocab: Vocab,
        catalog: Catalog,
        tok: Tokenizer,
        rooms: RoomIds,
        rw_cfg: RewardConfig,
        mend_key_id: int,
        mp_only_card_ids: frozenset[int],
        expl_table: np.ndarray,
        excluded: frozenset[int],
        loss_pool: MpLossSeedPool,
        rng: np.random.Generator,
    ) -> None:
        self.slot_id = int(slot_id)
        self.worker_id = int(worker_id)
        self.cfg = cfg
        self.vocab = vocab
        self.tok = tok
        self.rooms = rooms
        self.rw_cfg = rw_cfg
        self.mend_key_id = mend_key_id
        self.mp_only_card_ids = mp_only_card_ids
        self.expl_table = expl_table
        self.excluded = excluded
        self.loss_pool = loss_pool
        self.rng = rng

        host_env = dict(os.environ)
        host_env["DOTNET_PROCESSOR_COUNT"] = "1"
        self.host = _RolloutHost(
            HostConfig(
                command=(str(cfg.host_cmd),),
                env=host_env,
                reset_timeout=60.0,
                step_timeout=30.0,
                start_timeout=120.0,
                name=f"global_ppo_w{worker_id}_e{slot_id}",
                expected_hashes=(int(vocab.hash), int(catalog.hash)),
            )
        )
        env_cfg = MpEnvConfig(
            enable_wait=False,
            offer_undo_end_turn=False,
            ask_every_seat=bool(cfg.ask_every_seat),
            build_ego_frame=False,
            comm_enabled=True,
            reset_flags=int(cfg.reset_flags),
            helper=HelperAiConfig(enabled=False),
        )
        self.env = MultiplayerEnv(
            self.host,
            vocab,
            env_cfg,
            rng_seed=int(cfg.seed) + int(cfg.seed_offset) + 97 * (worker_id * 16 + slot_id),
        )
        self.driver = JointCombatDriver(self.env)
        self.tracker = IncrementalTeamRewardTracker(rooms, rw_cfg)
        self.menu_bans: list[Any] = []
        self.ep_seq = 0
        self.ep_seed = 0
        self.n_seats = 2
        self.lineup: tuple[str, ...] = ()
        self.is_replay = False
        self.step_in_ep = 0
        self.seg_start_step = 0
        self.buf: list[GlobalPPOStepItem] = []
        self.pending_frame: GlobalFrame | None = None
        self.pending_meta: dict[str, Any] = {}
        self.last_floor = 0
        self.current_update = 0

    def close(self) -> None:
        try:
            self.host.close()
        except Exception:
            pass

    def _choose_episode_spec(self) -> tuple[int, int, tuple[str, ...], bool]:
        entry = self.loss_pool.sample(
            self.rng, current_update=self.current_update, p_hard=float(self.cfg.hard_case_p)
        )
        if entry is not None:
            return int(entry.seed), int(entry.n_seats), tuple(entry.lineup), True
        probs = np.asarray(self.cfg.seat_probs, dtype=np.float64)
        probs = probs / probs.sum()
        n_seats = int(self.rng.choice(self.cfg.seat_choices, p=probs))
        lineup = tuple(str(self.rng.choice(CHARS)) for _ in range(n_seats))
        seed = _sample_fresh_seed(self.rng, self.excluded)
        return seed, n_seats, lineup, False

    def reset_episode(self, stats: dict[str, Any]) -> None:
        for _ in range(16):
            seed, n_seats, lineup, is_replay = self._choose_episode_spec()
            self.ep_seq += 1
            self.ep_seed = seed
            self.n_seats = n_seats
            self.lineup = lineup
            self.is_replay = is_replay
            self.step_in_ep = 0
            self.seg_start_step = 0
            self.buf = []
            self.last_floor = 0
            self.menu_bans = new_cycle_bans(self.vocab, n_seats)
            obs, term = self.driver.reset(
                seed=seed,
                characters=lineup,
                ascension=int(self.cfg.ascension),
                comm_enabled=True,
                flags=int(self.cfg.reset_flags),
                max_decisions=int(self.cfg.max_host_steps),
            )
            if obs is None or term is not None:
                stats["episodes_dropped"] += 1
                continue
            f0 = frame_facts(obs.raw_frame)
            self.tracker.reset(f0)
            self.last_floor = int(f0.total_floor)
            seg = self._advance_to_decision(obs, stats)
            if seg is None:
                return
            # Rare immediate episode termination on forced steps; retry
        raise RuntimeError("failed to reset a live GlobalPPO episode after 16 attempts")

    def _prepare_frame(self, obs: Any) -> tuple[GlobalFrame, dict[str, Any]]:
        raw = obs.raw_frame
        in_combat = bool(raw.gvals[int(G.IN_COMBAT)])
        kind = int(raw.gvals[int(G.KIND)])
        free = in_combat and (kind == int(Kind.COMBAT))
        gf = _encode_global_frame(
            self.tok, raw, free=free, default_seat=int(obs.seat), menu_bans=self.menu_bans
        )
        n_legal = int(gf.legal.sum())
        is_vote = is_vote_explore_frame(raw)
        has_mp_ex = _has_mp_exclusive_action(
            raw, gf.legal, mend_key_id=self.mend_key_id, mp_only_card_ids=self.mp_only_card_ids
        )
        temp = float(self.cfg.combat_temperature if kind in COMBAT_KINDS else self.cfg.ooc_temperature)
        eps = float(self.expl_table[kind]) if 0 <= kind < len(self.expl_table) else 0.0
        if is_vote:
            eps = max(eps, float(self.cfg.mp_vote_explore_eps))
        if n_legal <= 1:
            eps = 0.0
        meta = {
            "raw": raw,
            "free": free,
            "default_seat": int(obs.seat),
            "in_combat": in_combat,
            "kind": kind,
            "n_legal": n_legal,
            "is_vote": is_vote,
            "has_mp_ex": has_mp_ex,
            "temp": temp,
            "eps": eps,
            "combat_id": int(self.tracker.combat_id),
        }
        return gf, meta

    def _advance_to_decision(self, obs: Any, stats: dict[str, Any]) -> _PendingGlobalSeg | None:
        """Fast-forward any forced single-legal steps, accumulating their rewards onto the previous item."""
        cur_obs = obs
        while True:
            gf, meta = self._prepare_frame(cur_obs)
            if meta["n_legal"] > 1:
                self.pending_frame = gf
                self.pending_meta = meta
                return None
            # Forced single legal action: execute directly without Actor forward
            host_a = int(np.flatnonzero(gf.legal)[0])
            stats["forced_skipped"] += 1
            raw = meta["raw"]
            if not meta["free"]:
                cb = self.menu_bans[meta["default_seat"]]
                if cb.observed is not None:
                    cb.record(raw, host_a)
            seat = int(raw.actions[host_a, int(ActionCol.SEAT)])
            chosen_obs = self.driver.global_observation(seat)
            local_a = chosen_obs.legal_host_actions.index(host_a)
            next_obs, done, _info = self.env.step(local_a)
            nxt_raw = self.env._raw_frame if done else next_obs.raw_frame
            nf = frame_facts(nxt_raw)
            r_step, r_prog, _cid, outcome = self.tracker.step_with_prog(nf)
            self.last_floor = max(self.last_floor, int(nf.total_floor))
            if self.buf:
                self.buf[-1].reward += float(r_step)
                self.buf[-1].r_prog += float(r_prog)
            if done:
                return self._finalize_episode(outcome, stats)
            cur_obs = next_obs

    def _finalize_episode(self, outcome: Any, stats: dict[str, Any]) -> _PendingGlobalSeg:
        dropped = bool(outcome.dropped)
        won = bool(outcome.name == "WIN")
        if dropped:
            stats["episodes_dropped"] += 1
        else:
            stats["episodes_completed"] += 1
            stats["episodes_won"] += int(won)
            ns = int(self.n_seats)
            stats["ep_count_by_seats"][ns] += 1
            stats["floor_sum_by_seats"][ns] += float(self.last_floor)
            if (not won) and self.last_floor >= 45:
                stats["act3_boss_deaths_by_seats"][ns] += 1
            if self.is_replay:
                stats["replay_episodes"] += 1
                stats["replay_wins"] += int(won)
                stats["replay_ep_by_seats"][ns] += 1
                stats["replay_win_by_seats"][ns] += int(won)
            else:
                stats["fresh_episodes"] += 1
                stats["fresh_wins"] += int(won)
                stats["fresh_ep_by_seats"][ns] += 1
                stats["fresh_win_by_seats"][ns] += int(won)
                if not won:
                    self.loss_pool.add(
                        seed=self.ep_seed,
                        n_seats=ns,
                        lineup=self.lineup,
                        comm_on=True,
                        current_update=self.current_update,
                        is_replay=False,
                    )
        seg = _PendingGlobalSeg(
            ep_key=(self.worker_id, self.slot_id, self.ep_seq),
            start_step=self.seg_start_step,
            n_seats=self.n_seats,
            items=list(self.buf),
            terminated=True,
            won=won,
            dropped=dropped,
        )
        self.buf = []
        self.pending_frame = None
        self.pending_meta = {}
        return seg

    def apply_action(
        self,
        host_action: int,
        logp_old: float,
        beh_max_prob: float,
        *,
        gen_update: int,
        stats: dict[str, Any],
        episode_mode: bool = False,
    ) -> _PendingGlobalSeg | None:
        assert self.pending_frame is not None
        gf = self.pending_frame
        meta = self.pending_meta
        raw = meta["raw"]
        host_a = int(host_action)
        if not meta["free"]:
            cb = self.menu_bans[meta["default_seat"]]
            if cb.observed is not None:
                cb.record(raw, host_a)
        seat = int(raw.actions[host_a, int(ActionCol.SEAT)])
        default_seat = int(meta["default_seat"])
        prev_full_hp_mends = int(stats["mend_full_hp_actions"])
        _record_ooc_telemetry(raw, seat, host_a, gf.legal, mend_key_id=self.mend_key_id, stats=stats)
        mend_pen = 0.0
        if self.cfg.full_hp_mend_penalty > 0.0 and int(stats["mend_full_hp_actions"]) > prev_full_hp_mends:
            mend_pen = -float(self.cfg.full_hp_mend_penalty)
        chosen_obs = self.driver.global_observation(seat)
        local_a = chosen_obs.legal_host_actions.index(host_a)
        coll_r = 0.0
        if self.cfg.treasure_collision_penalty > 0.0:
            coll_r = compute_treasure_vote_collision_reward(
                raw, seat, local_a, chosen_obs.legal_host_actions, float(self.cfg.treasure_collision_penalty)
            )

        next_obs, done, _info = self.env.step(local_a)
        nxt_raw = self.env._raw_frame if done else next_obs.raw_frame
        nf = frame_facts(nxt_raw)
        r_step, r_prog, _cid, outcome = self.tracker.step_with_prog(nf)
        self.last_floor = max(self.last_floor, int(nf.total_floor))

        # R5: Critic acting_seat uses state-only default_seat (obs.seat), never the sampled action's seat.
        # R6: Anti-pathology penalties stay out of r_prog so they never decay with shaping_fade.
        item = GlobalPPOStepItem(
            frame=gf,
            action=host_a,
            n_actions=int(raw.n_actions),
            n_legal=int(meta["n_legal"]),
            acting_seat=default_seat,
            n_seats=self.n_seats,
            is_combat=bool(meta["in_combat"]),
            frame_kind=int(meta["kind"]),
            combat_id=int(meta["combat_id"]),
            step_in_ep=self.step_in_ep,
            logp_old=float(logp_old),
            behavior_temp=float(meta["temp"]),
            behavior_eps=float(meta["eps"]),
            beh_max_prob=float(beh_max_prob),
            is_vote_explore=bool(meta["is_vote"]),
            has_mp_exclusive=bool(meta["has_mp_ex"]),
            is_replay=bool(self.is_replay),
            reward=float(r_step) + float(coll_r) + float(mend_pen),
            r_prog=float(r_prog),
            gen_update=int(gen_update),
        )
        self.buf.append(item)
        self.step_in_ep += 1
        stats["env_decisions"] += 1

        if done:
            seg = self._finalize_episode(outcome, stats)
            self.reset_episode(stats)
            return seg

        seg_done = self._advance_to_decision(next_obs, stats)
        if seg_done is not None:
            self.reset_episode(stats)
            return seg_done

        if (not episode_mode) and len(self.buf) >= int(self.cfg.segment_len):
            assert self.pending_frame is not None
            seg = _PendingGlobalSeg(
                ep_key=(self.worker_id, self.slot_id, self.ep_seq),
                start_step=self.seg_start_step,
                n_seats=self.n_seats,
                items=list(self.buf),
                terminated=False,
                won=False,
                dropped=False,
                bootstrap_frame=self.pending_frame,
                bootstrap_n_seats=self.n_seats,
                bootstrap_acting_seat=int(self.pending_meta["default_seat"]),
            )
            self.seg_start_step = self.step_in_ep
            self.buf = []
            return seg
        return None


def finalize_segments_with_critic_and_gae(
    segments: Sequence[_PendingGlobalSeg],
    critic_eval_fn: Callable[[Sequence[GlobalFrame], Sequence[int], Sequence[int]], np.ndarray],
    *,
    shaping_scale: float = 1.0,
    gae_gamma: float = 1.0,
    gae_lam_micro: float = 0.99,
    gae_lam_macro: float = 0.99,
    use_seat_trace_decay: bool = True,
    use_mc_returns: bool = False,
) -> tuple[list[GlobalPPOStepItem], float]:
    """Batch-evaluate Critic values on all segment items + bootstrap frames, then run stitched `macro_micro` GAE."""
    valid_segs = [s for s in segments if (not s.dropped) and len(s.items) > 0]
    if not valid_segs:
        return [], 0.0

    frames: list[GlobalFrame] = []
    n_seats_list: list[int] = []
    act_seats: list[int] = []
    boot_indices: list[int | None] = []
    for seg in valid_segs:
        for it in seg.items:
            frames.append(it.frame)
            n_seats_list.append(int(it.n_seats))
            act_seats.append(int(it.acting_seat))
        if (not seg.terminated) and seg.bootstrap_frame is not None:
            boot_indices.append(len(frames))
            frames.append(seg.bootstrap_frame)
            n_seats_list.append(int(seg.bootstrap_n_seats))
            act_seats.append(int(seg.bootstrap_acting_seat))
        else:
            boot_indices.append(None)

    t0 = time.perf_counter()
    vals = np.asarray(critic_eval_fn(frames, n_seats_list, act_seats), dtype=np.float32)
    critic_s = time.perf_counter() - t0

    cursor = 0
    mm_segs: list[MacroMicroSegment] = []
    for seg, b_idx in zip(valid_segs, boot_indices):
        L = len(seg.items)
        seg_vals = vals[cursor : cursor + L]
        cursor += L
        boot_v = 0.0
        if b_idx is not None:
            boot_v = float(vals[b_idx])
            cursor += 1
        raw_r = np.asarray([it.reward for it in seg.items], dtype=np.float32)
        r_prog = np.asarray([it.r_prog for it in seg.items], dtype=np.float32)
        eff_r = apply_shaping_fade_to_rewards(raw_r, r_prog, float(shaping_scale))
        cids = np.asarray([it.combat_id for it in seg.items], dtype=np.int64)
        for it, v_old in zip(seg.items, seg_vals):
            it.value_old = float(v_old)
        mm_segs.append(
            MacroMicroSegment(
                ep_key=seg.ep_key,
                start_step=seg.start_step,
                rewards=eff_r,
                values=seg_vals,
                combat_ids=cids,
                n_seats=seg.n_seats,
                terminated=seg.terminated,
                bootstrap_value=boot_v,
            )
        )

    if use_mc_returns:
        out_items: list[GlobalPPOStepItem] = []
        for seg, mm in zip(valid_segs, mm_segs):
            # Simple undiscounted backward MC sum for completed warmup episodes
            g_ret = 0.0 if seg.terminated else float(mm.bootstrap_value)
            rets = np.zeros(len(seg.items), dtype=np.float32)
            for t in range(len(seg.items) - 1, -1, -1):
                g_ret = float(mm.rewards[t]) + float(gae_gamma) * g_ret
                rets[t] = g_ret
            for it, r_t in zip(seg.items, rets):
                it.ret = float(r_t)
                it.advantage = float(r_t - it.value_old)
                it.ep_key = seg.ep_key
                if seg.terminated:
                    it.win = 1.0 if seg.won else 0.0
                    it.win_mask = True
                out_items.append(it)
        return out_items, critic_s

    gae_results = compute_macro_micro_gae_stitched(
        mm_segs,
        gamma=float(gae_gamma),
        lam_micro=float(gae_lam_micro),
        lam_macro=float(gae_lam_macro),
        use_seat_trace_decay=bool(use_seat_trace_decay),
    )
    # Propagate terminal win label across all segments sharing the same terminated ep_key
    term_win: dict[Any, float] = {
        seg.ep_key: (1.0 if seg.won else 0.0) for seg in valid_segs if seg.terminated
    }

    out_items = []
    for seg, res in zip(valid_segs, gae_results):
        assert res is not None
        adv, ret = res
        has_win = seg.ep_key in term_win
        w_val = term_win.get(seg.ep_key, 0.0)
        for it, a_t, r_t in zip(seg.items, adv, ret):
            it.advantage = float(a_t)
            it.ret = float(r_t)
            it.win = w_val
            it.win_mask = has_win
            it.ep_key = seg.ep_key
            out_items.append(it)
    return out_items, critic_s


def _worker_main(
    worker_id: int,
    conn: Any,
    cfg_dict: dict[str, Any],
    tok_cfg_dict: dict[str, Any],
    excluded_list: list[int],
) -> None:
    """Spawned worker hosting `envs_per_worker` SpireHost processes for Global PPO."""
    cfg = GlobalPPOPoolConfig(**cfg_dict)
    vocab = Vocab.load(Path(cfg.vocab_dir) / "vocab.json")
    catalog = Catalog.load(Path(cfg.vocab_dir) / "catalog.json", vocab)
    tok_cfg = TokenizerConfig(**tok_cfg_dict)
    tok = Tokenizer(vocab, tok_cfg)
    rooms = RoomIds.from_vocab(vocab)
    rw_cfg = _make_reward_cfg(cfg)
    mend_key_id = resolve_mend_key_id(vocab)
    mp_only_card_ids = resolve_mp_only_card_ids(catalog)
    expl_table = build_exploration_table(cfg.exploration_by_kind)
    excluded = frozenset(int(x) for x in excluded_list)
    loss_pool = MpLossSeedPool(
        excluded,
        pool_size=int(cfg.hard_case_pool_size),
        max_replays=int(cfg.hard_case_max_replays),
        max_age_updates=int(cfg.hard_case_max_age_updates),
    )
    rng = np.random.default_rng(int(cfg.seed) + int(cfg.seed_offset) + 1009 * (int(worker_id) + 1))

    slots: list[_GlobalEnvSlot] = []
    init_stats = _fresh_stats()
    width = 2 if cfg.pair_host_starts else 1
    try:
        for i in range(int(cfg.envs_per_worker)):
            sl = _GlobalEnvSlot(
                slot_id=i,
                worker_id=worker_id,
                cfg=cfg,
                vocab=vocab,
                catalog=catalog,
                tok=tok,
                rooms=rooms,
                rw_cfg=rw_cfg,
                mend_key_id=mend_key_id,
                mp_only_card_ids=mp_only_card_ids,
                expl_table=expl_table,
                excluded=excluded,
                loss_pool=loss_pool,
                rng=rng,
            )
            slots.append(sl)
            # Host startup can overlap. Resets share the worker RNG and must stay in slot order.
            if len(slots) % width == 0 or len(slots) == cfg.envs_per_worker:
                for ready_slot in slots[i - i % width :]:
                    ready_slot.reset_episode(init_stats)
        conn.send(("READY", init_stats, _pack_requests(slots)))

        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "CLOSE":
                break
            if cmd == "STEP":
                _, actions, logps, maxps, gen_update, ep_mode = msg
                step_stats = _fresh_stats()
                segs: list[_PendingGlobalSeg] = []
                # Global actions are host indices. Preserve slot order for rewards, RNG and resets.
                if len(slots) > 1:
                    ids = [int(sl.pending_meta["raw"].step_id) for sl in slots]
                    replies = pipelined_step_hosts([sl.host for sl in slots], list(enumerate(actions)), ids)
                    for i, sl in enumerate(slots):
                        sl.host.reply = (actions[i], ids[i], replies[i])
                for sl, a, lp, mp_v in zip(slots, actions, logps, maxps, strict=True):
                    sl.current_update = int(gen_update)
                    seg = sl.apply_action(
                        int(a),
                        float(lp),
                        float(mp_v),
                        gen_update=int(gen_update),
                        stats=step_stats,
                        episode_mode=bool(ep_mode),
                    )
                    if seg is not None:
                        segs.append(seg)
                conn.send(("STEP_OUT", step_stats, segs, _pack_requests(slots), len(loss_pool)))
    finally:
        for sl in slots:
            sl.close()
        conn.close()


def _pack_requests(slots: Sequence[_GlobalEnvSlot]) -> list[tuple[GlobalFrame, float, float]]:
    out: list[tuple[GlobalFrame, float, float]] = []
    for sl in slots:
        assert sl.pending_frame is not None
        out.append((sl.pending_frame, float(sl.pending_meta["temp"]), float(sl.pending_meta["eps"])))
    return out


class GlobalPPOEnvPool:
    """Multiprocess (or in-process when `n_workers <= 0`) rollout pool for Global B2 PPO."""

    def __init__(self, cfg: GlobalPPOPoolConfig, tok: Tokenizer, *, in_process: bool = False) -> None:
        self.cfg = cfg
        self.tok = tok
        self.in_process = bool(in_process) or int(cfg.n_workers) <= 0
        self.excluded = collect_global_excluded_seeds()
        self.stats = _fresh_stats()
        self.loss_pool_size = 0

        self._procs: list[Any] = []
        self._conns: list[Any] = []
        self._reqs: list[list[tuple[GlobalFrame, float, float]]] = []
        self._local_slots: list[_GlobalEnvSlot] = []
        self._local_loss_pool: MpLossSeedPool | None = None

        if self.in_process:
            vocab = Vocab.load(Path(cfg.vocab_dir) / "vocab.json")
            catalog = Catalog.load(Path(cfg.vocab_dir) / "catalog.json", vocab)
            rooms = RoomIds.from_vocab(vocab)
            rw_cfg = _make_reward_cfg(cfg)
            mend_key_id = resolve_mend_key_id(vocab)
            mp_only_card_ids = resolve_mp_only_card_ids(catalog)
            expl_table = build_exploration_table(cfg.exploration_by_kind)
            self._local_loss_pool = MpLossSeedPool(
                self.excluded,
                pool_size=int(cfg.hard_case_pool_size),
                max_replays=int(cfg.hard_case_max_replays),
                max_age_updates=int(cfg.hard_case_max_age_updates),
            )
            rng = np.random.default_rng(int(cfg.seed) + int(cfg.seed_offset) + 1009)
            n_envs = max(1, int(cfg.envs_per_worker))
            for i in range(n_envs):
                sl = _GlobalEnvSlot(
                    slot_id=i,
                    worker_id=0,
                    cfg=cfg,
                    vocab=vocab,
                    catalog=catalog,
                    tok=tok,
                    rooms=rooms,
                    rw_cfg=rw_cfg,
                    mend_key_id=mend_key_id,
                    mp_only_card_ids=mp_only_card_ids,
                    expl_table=expl_table,
                    excluded=self.excluded,
                    loss_pool=self._local_loss_pool,
                    rng=rng,
                )
                sl.reset_episode(self.stats)
                self._local_slots.append(sl)
            self._reqs = [_pack_requests(self._local_slots)]
        else:
            ctx = mp.get_context("spawn")
            cfg_dict = dataclasses.asdict(cfg)
            tok_cfg_dict = dataclasses.asdict(tok.config)
            excl_list = sorted(self.excluded)
            for wid in range(int(cfg.n_workers)):
                p_conn, c_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_worker_main,
                    args=(wid, c_conn, cfg_dict, tok_cfg_dict, excl_list),
                    daemon=True,
                )
                proc.start()
                c_conn.close()
                self._procs.append(proc)
                self._conns.append(p_conn)
                if int(cfg.n_workers) >= 8:
                    time.sleep(0.1)
            for conn in self._conns:
                tag, w_stats, reqs = conn.recv()
                assert tag == "READY"
                _merge_stats(self.stats, w_stats)
                self._reqs.append(reqs)

    def close(self) -> None:
        if self.in_process:
            for sl in self._local_slots:
                sl.close()
            self._local_slots.clear()
            return
        for conn in self._conns:
            try:
                conn.send(("CLOSE",))
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        self._procs.clear()
        self._conns.clear()

    def __enter__(self) -> "GlobalPPOEnvPool":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @torch.inference_mode()
    def collect_rollout(
        self,
        actor: GlobalPolicy,
        critic_eval_fn: Callable[[Sequence[GlobalFrame], Sequence[int], Sequence[int]], np.ndarray],
        *,
        target_steps: int,
        gen_update: int = 0,
        shaping_scale: float = 1.0,
        gae_gamma: float = 1.0,
        gae_lam_micro: float = 0.99,
        gae_lam_macro: float = 0.99,
        use_seat_trace_decay: bool = True,
        use_mc_returns: bool = False,
        require_complete_episodes: bool = False,
        episode_mode: bool = False,
        min_episodes: int = 0,
        rollout_groups: int = 2,
    ) -> tuple[list[GlobalPPOStepItem], dict[str, Any]]:
        """Collect >= `target_steps` transitions (and >= `min_episodes` complete episodes if set).

        When `episode_mode=True`, workers accumulate full episodes without 128-step truncation so
        `use_mc_returns=True` yields exact zero-bootstrap Monte Carlo returns for Phase 0 Warmup
        or step-0 temperature calibration.
        """
        actor.net.eval()
        collected_segs: list[_PendingGlobalSeg] = []
        n_steps = 0
        n_eps = 0
        t0 = time.perf_counter()
        actor_s = 0.0
        wait_s = 0.0
        collate_s = 0.0
        round_stats = _fresh_stats()
        use_cuda = actor.device.type == "cuda"
        ep_flag = bool(episode_mode)

        def _done_collecting() -> bool:
            if n_steps < int(target_steps):
                return False
            if int(min_episodes) > 0 and n_eps < int(min_episodes):
                return False
            return True

        def _infer_workers(
            w_ids: Sequence[int],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
            nonlocal actor_s, collate_s
            flat_frames: list[GlobalFrame] = []
            flat_temps: list[float] = []
            flat_eps: list[float] = []
            slices: list[tuple[int, int]] = []
            for wid in w_ids:
                lo = len(flat_frames)
                for gf, tp, ep in self._reqs[wid]:
                    flat_frames.append(gf)
                    flat_temps.append(tp)
                    flat_eps.append(ep)
                slices.append((lo, len(flat_frames)))

            ta0 = time.perf_counter()
            batch_cpu, meta_cpu = collate_global_batch(
                actor.tok,
                flat_frames,
                use_packed=actor.use_packed,
                g_in_combat_slot=actor.g_in_combat_slot,
                promote_powers=actor.promote_powers,
                pin_memory=use_cuda,
            )
            collate_s += time.perf_counter() - ta0
            batch_dev, meta_dev = move_batch_to_device(
                batch_cpu, meta_cpu, actor.device, non_blocking=use_cuda
            )
            params = torch.tensor((flat_temps, flat_eps), dtype=torch.float32, pin_memory=use_cuda)
            logits = actor.logits_from_batch(batch_dev, meta_dev)
            acts_t, logp_t, maxp_t = sample_actions_logp_and_maxp(
                logits,
                temp=params[0],
                eps=params[1],
            )
            acts_np = acts_t.cpu().numpy()
            logp_np = logp_t.cpu().numpy()
            maxp_np = maxp_t.cpu().numpy()
            actor_s += time.perf_counter() - ta0
            return acts_np, logp_np, maxp_np, slices

        def _send_workers(
            w_ids: Sequence[int],
            acts_np: np.ndarray,
            logp_np: np.ndarray,
            maxp_np: np.ndarray,
            slices: Sequence[tuple[int, int]],
        ) -> None:
            for wid, (lo, hi) in zip(w_ids, slices):
                self._conns[wid].send(
                    (
                        "STEP",
                        acts_np[lo:hi].tolist(),
                        logp_np[lo:hi].tolist(),
                        maxp_np[lo:hi].tolist(),
                        int(gen_update),
                        ep_flag,
                    )
                )

        def _recv_workers(w_ids: Sequence[int], lp_per_w: list[int]) -> None:
            nonlocal n_steps, n_eps
            for wid in w_ids:
                tag, w_stats, segs, reqs, lp_sz = self._conns[wid].recv()
                assert tag == "STEP_OUT"
                _merge_stats(round_stats, w_stats)
                lp_per_w[wid] = int(lp_sz)
                for seg in segs:
                    if not seg.dropped:
                        if (not require_complete_episodes) or seg.terminated:
                            collected_segs.append(seg)
                            n_steps += len(seg.items)
                            if seg.terminated:
                                n_eps += 1
                self._reqs[wid] = reqs

        if self.in_process:
            while not _done_collecting():
                acts_np, logp_np, maxp_np, slices = _infer_workers([0])
                lo, hi = slices[0]
                for sl, a, lp, mp_v in zip(self._local_slots, acts_np[lo:hi], logp_np[lo:hi], maxp_np[lo:hi]):
                    sl.current_update = int(gen_update)
                    seg = sl.apply_action(
                        int(a),
                        float(lp),
                        float(mp_v),
                        gen_update=int(gen_update),
                        stats=round_stats,
                        episode_mode=ep_flag,
                    )
                    if seg is not None and not seg.dropped:
                        if (not require_complete_episodes) or seg.terminated:
                            collected_segs.append(seg)
                            n_steps += len(seg.items)
                            if seg.terminated:
                                n_eps += 1
                self._reqs = [_pack_requests(self._local_slots)]
                self.loss_pool_size = len(self._local_loss_pool) if self._local_loss_pool is not None else 0
        elif int(rollout_groups) >= 2 and len(self._conns) >= 2:
            n_w = len(self._conns)
            mid = n_w // 2
            g0 = list(range(0, mid))
            g1 = list(range(mid, n_w))
            lp_per_w = [0] * n_w
            # Prime pipeline: infer + dispatch Group 0 first
            a0, lp0, mp0, sl0 = _infer_workers(g0)
            _send_workers(g0, a0, lp0, mp0, sl0)
            in_flight: list[int] = g0
            ready: list[int] = g1
            # The reader only touches the other group's pipes and request slots.
            with ThreadPoolExecutor(max_workers=1) as reader:
                while not _done_collecting():
                    received = reader.submit(_recv_workers, in_flight, lp_per_w)
                    _send_workers(ready, *_infer_workers(ready))
                    start_wait = time.perf_counter()
                    received.result()
                    wait_s += time.perf_counter() - start_wait
                    in_flight, ready = ready, in_flight
            # Drain the final in-flight group so self._reqs is clean for next rollout
            _recv_workers(in_flight, lp_per_w)
            self.loss_pool_size = sum(lp_per_w)
        else:
            all_w = list(range(len(self._conns)))
            lp_per_w = [0] * len(self._conns)
            while not _done_collecting():
                acts_np, logp_np, maxp_np, slices = _infer_workers(all_w)
                _send_workers(all_w, acts_np, logp_np, maxp_np, slices)
                _recv_workers(all_w, lp_per_w)
            self.loss_pool_size = sum(lp_per_w)

        items, critic_s = finalize_segments_with_critic_and_gae(
            collected_segs,
            critic_eval_fn,
            shaping_scale=shaping_scale,
            gae_gamma=gae_gamma,
            gae_lam_micro=gae_lam_micro,
            gae_lam_macro=gae_lam_macro,
            use_seat_trace_decay=use_seat_trace_decay,
            use_mc_returns=use_mc_returns,
        )
        round_stats["actor_infer_s"] = actor_s
        round_stats["critic_infer_s"] = critic_s
        _merge_stats(self.stats, round_stats)
        wall_s = time.perf_counter() - t0
        info = {
            "roll_s": round(wall_s, 3),
            "actor_infer_s": round(actor_s, 3),
            "actor_collate_s": round(collate_s, 3),
            "group_wait_s": round(wait_s, 3),
            "critic_infer_s": round(critic_s, 3),
            "n_items": len(items),
            "n_segments": len(collected_segs),
            "loss_pool_size": self.loss_pool_size,
            "round_stats": round_stats,
        }
        return items, info
