"""Joint-mode stepping on top of `mp_env.MultiplayerEnv` (import only; mp_env.py is not modified).

In multi-seat COMBAT frames the controller picks the acting seat among all seats that can act; everywhere else
(non-combat screens, prompts inside combat that name one acting seat, 1-seat games) the env's own seat choice is
kept. WAIT is never used.

This reads three internals of MultiplayerEnv: `_raw_frame` (current SpireHost frame), `_active_combat_seats`
(the same eligible set its round-robin uses: seats with legal actions and READY_TO_END_TURN == 0) and
`_current_obs` (overwritten with the chosen seat's observation before `env.step`, which then advances the
round-robin cursor past that seat exactly as for a round-robin step).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spire.schema import ActionCol, Kind, Verb

from spire_coop.multiplayer.env.mp_env import MultiplayerEnv, SeatObservation, StepInfo, TerminalInfo

MAX_SLOTS = 4


@dataclass(frozen=True)
class SeatCandidate:
    slot: int  # 0 = round-robin default seat; seat == (default + slot) % n_seats
    seat: int
    obs: SeatObservation
    only_end_turn: bool


def is_only_end_turn(obs: SeatObservation) -> bool:
    acts = obs.raw_frame.actions
    verbs = [int(acts[h, int(ActionCol.VERB)]) for h in obs.legal_host_actions]
    return len(verbs) > 0 and all(v == int(Verb.END_TURN) for v in verbs)


class JointCombatDriver:
    """Drives one MultiplayerEnv; `candidates()` lists who may act now, `step(seat, a)` executes."""

    def __init__(self, env: MultiplayerEnv) -> None:
        if env.cfg.enable_wait:
            raise ValueError("JointCombatDriver needs MpEnvConfig(enable_wait=False)")
        if env.cfg.offer_undo_end_turn:
            raise ValueError("offer_undo_end_turn would keep ended seats eligible")
        self.env = env
        self._cands: tuple[SeatCandidate, ...] = ()
        self._cands_step: int = -1

    def reset(self, **kwargs: Any) -> tuple[SeatObservation | None, TerminalInfo | None]:
        self._cands = ()
        self._cands_step = -1
        return self.env.reset(**kwargs)

    def is_joint_decision(self) -> bool:
        obs = self.env.current_obs
        return obs is not None and obs.n_seats > 1 and obs.kind == int(Kind.COMBAT)

    def global_observation(self, seat: int) -> SeatObservation:
        """Bind only the selected player to env.step after global inference, without rotating the frame."""
        if self.env.cfg.build_ego_frame:
            raise ValueError("global decisions require build_ego_frame=False")
        obs = self.env.current_obs
        if seat != obs.seat:
            if not self.is_joint_decision() or seat not in self.env._active_combat_seats(obs.raw_frame):
                raise ValueError(f"ineligible acting seat {seat}")
            obs = self.env.make_observation_for_seat(seat)
        self.env._current_obs = obs
        return obs

    def candidates(self) -> tuple[SeatCandidate, ...]:
        """Candidate seats ordered by slot. Non-joint decisions return only the env's own seat (slot 0)."""
        if not self.env.cfg.build_ego_frame:
            raise ValueError("per-seat decisions require build_ego_frame=True")
        obs = self.env.current_obs
        if obs is None:
            raise RuntimeError("episode is done")
        if self._cands_step == obs.env_step_id and self._cands:
            return self._cands
        if not self.is_joint_decision():
            cands = (SeatCandidate(0, obs.seat, obs, is_only_end_turn(obs)),)
        else:
            n = obs.n_seats
            eligible = set(self.env._active_combat_seats(self.env._raw_frame))
            if obs.seat not in eligible:
                raise RuntimeError(f"round-robin seat {obs.seat} not in eligible set {sorted(eligible)}")
            out: list[SeatCandidate] = []
            for slot in range(min(n, MAX_SLOTS)):
                seat = (obs.seat + slot) % n
                if seat not in eligible:
                    continue
                s_obs = obs if slot == 0 else self.env.make_observation_for_seat(seat)
                if not s_obs.legal_host_actions or s_obs.has_wait:
                    raise RuntimeError(f"seat {seat}: no legal actions or unexpected WAIT")
                out.append(SeatCandidate(slot, seat, s_obs, is_only_end_turn(s_obs)))
            cands = tuple(out)
        self._cands = cands
        self._cands_step = obs.env_step_id
        return cands

    def step(self, seat: int, local_action: int) -> tuple[SeatObservation | None, bool, StepInfo]:
        cands = self.candidates()
        chosen = next((c for c in cands if c.seat == seat), None)
        if chosen is None:
            raise ValueError(f"seat {seat} is not a candidate ({[c.seat for c in cands]})")
        self.env._current_obs = chosen.obs
        self._cands = ()
        self._cands_step = -1
        return self.env.step(int(local_action))
