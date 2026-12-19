"""Per-slot trajectory tracking, `spire.rewards` reward extraction, and SpireNet `macro_micro`
cross-segment stitched GAE / MC return buffer for Stage C Phase C0 and Phase C1.

Directly reuses `spire.rewards.episode_targets` and `spire.rollout.{GAEConfig, Segment, SegmentEnd,
EpisodeMeta, gae, stitch_joins}` without modifying anything under `spirenet/`.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"

import numpy as np

from spire.rewards import Facts, Outcome, RewardConfig, RoomIds, episode_targets
from spire.rollout import EpisodeMeta, GAEConfig, Segment, SegmentEnd, gae as spire_gae, stitch_joins
from spire.tokenize import Sample

from spire_coop.solo.rl.ppo_math import compute_gae_and_returns, compute_mc_returns


@dataclass
class PendingStep:
    """One decision step taken by the student awaiting its next frame / reward."""

    sample: Sample
    char: str
    is_combat: bool
    n_actions: int
    action: int
    old_logp: float
    value: float
    pwin_logit: float
    teacher_probs: np.ndarray | None  # float32[n_actions] or None when teacher KL disabled
    teacher_value: float
    teacher_pwin: float
    facts: Facts
    kind: int = -1
    beh_temp: float = 1.0
    beh_max_prob: float = 1.0

    def __post_init__(self) -> None:
        if self.kind < 0 and self.facts is not None:
            self.kind = int(self.facts.kind)


@dataclass
class FinalizedTransition:
    """One transition with exact reward, return, GAE advantage, and stored behaviour accounting."""

    sample: Sample
    char: str
    is_combat: bool
    n_actions: int
    action: int
    old_logp: float
    value: float
    advantage: float
    ret: float
    win_target: float  # 1.0 / 0.0 when has_win_target else -1.0
    has_win_target: bool
    teacher_probs: np.ndarray | None  # float32[n_actions] or None
    teacher_value: float
    teacher_pwin: float
    kind: int = 0
    beh_temp: float = 1.0
    beh_max_prob: float = 1.0
    floors_left: float = 0.0
    hp_post: float = 0.0
    hp_mask: bool = False
    combat_id: int = -1


@dataclass
class _EpisodeTrack:
    ep_seq: int
    episode_uid: int
    env_id: int
    prefix_facts: list[Facts] = field(default_factory=list)
    emitted_steps: int = 0
    steps: list[PendingStep] = field(default_factory=list)


class PPORolloutBuffer:
    """Tracks per-`(wid, slot_id)` trajectories and computes exact `spire.rewards` +
    SpireNet `macro_micro` stitched GAE (or standard GAE / MC returns).

    Supports decoupled `reward_gamma` (default 0.9998 for Ng potential HP shaping) and
    `gae_gamma` (default 1.0 in SpireNet GAE), while remaining backward compatible when
    only `gamma` is provided.
    """

    def __init__(
        self,
        rooms: RoomIds,
        *,
        gamma: float = 0.9998,
        gae_lambda: float = 0.95,
        reward_gamma: float | None = None,
        reward_cfg: RewardConfig | None = None,
        gae_mode: str = "standard",
        lam_macro: float | None = None,
        lam_micro: float | None = None,
        stitch_segments: bool = True,
        segment_len: int = 256,
    ) -> None:
        if gae_mode not in ("standard", "macro_micro"):
            raise ValueError(f"Unknown gae_mode: {gae_mode!r}")
        self.rooms = rooms
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.gae_mode = str(gae_mode)
        self.lam_macro = float(gae_lambda if lam_macro is None else lam_macro)
        self.lam_micro = float(gae_lambda if lam_micro is None else lam_micro)
        self.stitch_segments = bool(stitch_segments)
        self.segment_len = max(1, int(segment_len))

        eff_reward_gamma = float(reward_cfg.gamma if reward_cfg is not None else (self.gamma if reward_gamma is None else reward_gamma))
        self.reward_gamma = eff_reward_gamma
        self.reward_cfg = reward_cfg or RewardConfig(
            gamma=self.reward_gamma,
            kills="counters",
            caps_as_failure=True,
        )
        self.gae_cfg = GAEConfig(
            gamma=self.gamma,
            lam=self.gae_lambda,
            macro_micro=(self.gae_mode == "macro_micro"),
            lam_macro=self.lam_macro,
            lam_micro=self.lam_micro,
            stitch_segments=self.stitch_segments,
        )

        # (wid, slot_id) -> _EpisodeTrack
        self._active: dict[tuple[int, int], _EpisodeTrack] = {}
        self._next_uid: int = 1
        self.dropped_episodes = 0
        self.finished_episodes = 0
        self.truncated_episodes = 0
        self.last_joined_cuts = 0

    @staticmethod
    def _env_id(key: tuple[int, int]) -> int:
        return int(key[0]) * 1024 + int(key[1])

    def active_step_count(self) -> int:
        return sum(len(tr.steps) for tr in self._active.values())

    def active_keys(self) -> list[tuple[int, int]]:
        return [k for k, tr in self._active.items() if tr.steps]

    def active_ep_seq(self, key: tuple[int, int]) -> int | None:
        tr = self._active.get(key)
        return tr.ep_seq if tr is not None else None

    def clear_active(self) -> None:
        self._active.clear()

    def record_step(self, key: tuple[int, int], ep_seq: int, step: PendingStep) -> None:
        tr = self._active.get(key)
        if tr is None or tr.ep_seq != int(ep_seq):
            uid = self._next_uid
            self._next_uid += 1
            self._active[key] = _EpisodeTrack(
                ep_seq=int(ep_seq),
                episode_uid=uid,
                env_id=self._env_id(key),
                prefix_facts=[],
                emitted_steps=0,
                steps=[step],
            )
        else:
            tr.steps.append(step)

    def _rewards_from_components(self, comp: Mapping[str, np.ndarray], prog_scale: float) -> np.ndarray:
        ps = float(prog_scale)
        return (
            comp["terminal"].astype(np.float64)
            + comp["hp"].astype(np.float64)
            + ps * (
                comp["floor"].astype(np.float64)
                + comp["elite"].astype(np.float64)
                + comp["boss"].astype(np.float64)
            )
        )

    def _compute_segment_gae(
        self,
        tr: _EpisodeTrack,
        rewards: np.ndarray,
        vals: np.ndarray,
        combat_id: np.ndarray,
        *,
        end_kind: SegmentEnd,
        bootstrap_value: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute GAE over the current episode chunk, optionally chunked into `segment_len`
        `spire.rollout.Segment`s and stitched via `spire.rollout.gae` (supporting `macro_micro`).
        """
        T = int(rewards.shape[0])
        if self.gae_mode == "standard" and not self.stitch_segments:
            dones = np.zeros(T, dtype=np.bool_)
            dones[-1] = end_kind != SegmentEnd.CUT
            truncs = np.zeros(T, dtype=np.bool_)
            truncs[-1] = end_kind == SegmentEnd.TRUNCATED
            next_vals = np.empty(T, dtype=np.float64)
            if T > 1:
                next_vals[:-1] = vals[1:]
            next_vals[-1] = 0.0 if end_kind == SegmentEnd.TERMINAL else float(bootstrap_value)
            return compute_gae_and_returns(
                rewards,
                vals,
                dones,
                next_vals,
                truncateds=truncs,
                gamma=self.gamma,
                lam=self.gae_lambda,
            )

        meta = EpisodeMeta(
            env_id=tr.env_id,
            episode_uid=tr.episode_uid,
            characters=(2,),  # solo 1-seat episode -> exact single-seat trace decay
            ascension=10,
        )
        segs: list[Segment] = []
        seg_len = self.segment_len
        for lo in range(0, T, seg_len):
            hi = min(T, lo + seg_len)
            is_last = hi == T
            s_end = end_kind if is_last else SegmentEnd.CUT
            s_boot = (0.0 if s_end == SegmentEnd.TERMINAL else float(bootstrap_value)) if is_last else float(vals[hi])
            n_s = hi - lo
            segs.append(
                Segment(
                    meta=meta,
                    start=tr.emitted_steps + lo,
                    samples=[],
                    actions=np.zeros(n_s, dtype=np.int64),
                    logp=np.zeros(n_s, dtype=np.float32),
                    values=vals[lo:hi].astype(np.float32),
                    kinds=np.zeros(n_s, dtype=np.int8),
                    n_legal=np.full(n_s, 2, dtype=np.int16),
                    policy_version=np.zeros(n_s, dtype=np.int64),
                    end=s_end,
                    bootstrap_value=s_boot,
                    rewards=rewards[lo:hi].astype(np.float32),
                    combat_id=combat_id[lo:hi].astype(np.int32),
                )
            )
        self.last_joined_cuts = int(stitch_joins(segs).sum())
        advs, rets = spire_gae(segs, self.gae_cfg)
        return advs, rets

    def finish_episode(
        self,
        key: tuple[int, int],
        ep_seq: int,
        term_facts: Facts,
        *,
        prog_scale: float = 1.0,
        mode: str = "c1",
    ) -> list[FinalizedTransition]:
        """Finalize an active slot trajectory upon receiving its `TERMINAL` / `DECISION_CAP` / `ABORTED` event."""
        tr = self._active.get(key)
        if tr is None or tr.ep_seq != int(ep_seq):
            return []
        self._active.pop(key, None)
        seg = tr.steps
        if not seg:
            return []

        n_prefix = len(tr.prefix_facts)
        all_facts = tr.prefix_facts + [st.facts for st in seg] + [term_facts]
        tgt = episode_targets(all_facts, self.rooms, self.reward_cfg)
        if tgt.outcome.dropped:
            self.dropped_episodes += 1
            return []

        T = len(seg)
        sl = slice(n_prefix, n_prefix + T)
        rewards_full = self._rewards_from_components(tgt.components, prog_scale)
        rewards = rewards_full[sl]
        combat_id = tgt.combat_id[sl]
        hp_post = np.nan_to_num(tgt.hp_post[sl], nan=0.0).astype(np.float32)
        hp_mask = tgt.hp_mask[sl].astype(np.bool_)
        floors_left = (
            tgt.floors_left[sl].astype(np.float32)
            if tgt.floors_left is not None
            else np.zeros(T, dtype=np.float32)
        )
        assert rewards.shape[0] == T, f"Reward length mismatch: {rewards.shape[0]} vs {T}"
        vals = np.asarray([st.value for st in seg], dtype=np.float64)

        if tgt.outcome == Outcome.TRUNCATED:
            self.truncated_episodes += 1
        elif tgt.outcome.finished:
            self.finished_episodes += 1

        if mode == "c0":
            # Phase C0 requires complete finished WIN/LOSS episodes for exact G_t^real and y_win
            if not tgt.outcome.finished or tgt.win is None:
                return []
            # MC returns use reward_gamma (0.9998) so full-episode return is exact discounted reward
            rets = compute_mc_returns(rewards, gamma=self.reward_gamma, bootstrap_value=0.0)
            advs = (rets - vals.astype(np.float32)).astype(np.float32)
            has_win = True
            win_t = float(tgt.win)
        elif mode == "c1":
            is_trunc = tgt.outcome == Outcome.TRUNCATED
            end_kind = SegmentEnd.TRUNCATED if is_trunc else SegmentEnd.TERMINAL
            boot_v = float(vals[-1]) if is_trunc else 0.0
            advs, rets = self._compute_segment_gae(
                tr,
                rewards,
                vals,
                combat_id,
                end_kind=end_kind,
                bootstrap_value=boot_v,
            )
            has_win = bool(tgt.outcome.finished and tgt.win is not None)
            win_t = float(tgt.win) if has_win else -1.0
        else:
            raise ValueError(f"Unknown finalize mode: {mode!r}")

        return self._pack_transitions(
            seg, advs, rets, win_t, has_win, floors_left=floors_left, hp_post=hp_post, hp_mask=hp_mask, combat_id=combat_id
        )

    def finalize_ongoing_window(
        self,
        next_facts_by_key: Mapping[tuple[int, int], tuple[int, Facts]],
        next_value_by_key: Mapping[tuple[int, int], float],
        *,
        prog_scale: float = 1.0,
        mode: str = "c1",
    ) -> list[FinalizedTransition]:
        """Finalize all currently ongoing trajectories at a rollout window boundary using exact
        transition rewards up to `next_facts` and critic bootstrap `V(s_next)`.

        Preserves each continuing episode's `prefix_facts`, `episode_uid`, and `emitted_steps`
        so subsequent segments of the same episode maintain exact `combat_id` continuity and
        consecutive segment start indices.
        """
        out: list[FinalizedTransition] = []
        keys = list(self._active.keys())
        for key in keys:
            tr = self._active[key]
            seg = tr.steps
            if not seg:
                continue
            nf_entry = next_facts_by_key.get(key)
            if nf_entry is None or nf_entry[0] != tr.ep_seq:
                self._active.pop(key, None)
                continue
            next_facts = nf_entry[1]
            v_boot = float(next_value_by_key.get(key, seg[-1].value))

            n_prefix = len(tr.prefix_facts)
            step_facts = [st.facts for st in seg]
            all_facts = tr.prefix_facts + step_facts + [next_facts]
            tgt = episode_targets(all_facts, self.rooms, self.reward_cfg)
            if tgt.outcome.dropped:
                self.dropped_episodes += 1
                self._active.pop(key, None)
                continue

            T = len(seg)
            sl = slice(n_prefix, n_prefix + T)
            rewards = self._rewards_from_components(tgt.components, prog_scale)[sl]
            combat_id = tgt.combat_id[sl]
            hp_post = np.nan_to_num(tgt.hp_post[sl], nan=0.0).astype(np.float32)
            hp_mask = tgt.hp_mask[sl].astype(np.bool_)
            floors_left = np.zeros(T, dtype=np.float32)
            assert rewards.shape[0] == T, f"Ongoing reward length mismatch: {rewards.shape[0]} vs {T}"
            vals = np.asarray([st.value for st in seg], dtype=np.float64)

            if mode == "c1":
                advs, rets = self._compute_segment_gae(
                    tr,
                    rewards,
                    vals,
                    combat_id,
                    end_kind=SegmentEnd.CUT,
                    bootstrap_value=v_boot,
                )
            elif mode == "c0_bootstrap":
                rets = compute_mc_returns(rewards, gamma=self.reward_gamma, bootstrap_value=v_boot)
                advs = (rets - vals.astype(np.float32)).astype(np.float32)
            else:
                raise ValueError(f"Unsupported ongoing finalize mode: {mode!r}")

            out.extend(
                self._pack_transitions(
                    seg,
                    advs,
                    rets,
                    -1.0,
                    False,
                    floors_left=floors_left,
                    hp_post=hp_post,
                    hp_mask=hp_mask,
                    combat_id=combat_id,
                )
            )
            # Keep episode continuity across rollout window cut
            tr.prefix_facts.extend(step_facts)
            tr.emitted_steps += T
            tr.steps = []
        return out

    @staticmethod
    def _pack_transitions(
        seg: list[PendingStep],
        advs: np.ndarray,
        rets: np.ndarray,
        win_target: float,
        has_win_target: bool,
        *,
        floors_left: np.ndarray | None = None,
        hp_post: np.ndarray | None = None,
        hp_mask: np.ndarray | None = None,
        combat_id: np.ndarray | None = None,
    ) -> list[FinalizedTransition]:
        out: list[FinalizedTransition] = []
        for i, st in enumerate(seg):
            out.append(
                FinalizedTransition(
                    sample=st.sample,
                    char=st.char,
                    is_combat=st.is_combat,
                    n_actions=st.n_actions,
                    action=st.action,
                    old_logp=st.old_logp,
                    value=st.value,
                    advantage=float(advs[i]),
                    ret=float(rets[i]),
                    win_target=float(win_target),
                    has_win_target=bool(has_win_target),
                    teacher_probs=st.teacher_probs,
                    teacher_value=st.teacher_value,
                    teacher_pwin=st.teacher_pwin,
                    kind=int(st.kind),
                    beh_temp=float(st.beh_temp),
                    beh_max_prob=float(st.beh_max_prob),
                    floors_left=float(floors_left[i]) if floors_left is not None else 0.0,
                    hp_post=float(hp_post[i]) if hp_post is not None else 0.0,
                    hp_mask=bool(hp_mask[i]) if hp_mask is not None else False,
                    combat_id=int(combat_id[i]) if combat_id is not None else (-1 if not st.is_combat else 0),
                )
            )
        return out


def compute_stitched_macro_micro_gae(
    segments: Sequence[Segment],
    *,
    gamma: float = 1.0,
    lam_macro: float = 0.99,
    lam_micro: float = 0.99,
    stitch_segments: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Convenience wrapper directly delegating to `spire.rollout.gae` + `stitch_joins`."""
    cfg = GAEConfig(
        gamma=float(gamma),
        lam=float(lam_micro),
        macro_micro=True,
        lam_macro=float(lam_macro),
        lam_micro=float(lam_micro),
        stitch_segments=bool(stitch_segments),
    )
    n_joins = int(stitch_joins(segments).sum()) if stitch_segments else 0
    adv, ret = spire_gae(segments, cfg)
    return adv, ret, n_joins


__all__ = [
    "FinalizedTransition",
    "PPORolloutBuffer",
    "PendingStep",
    "compute_stitched_macro_micro_gae",
]
