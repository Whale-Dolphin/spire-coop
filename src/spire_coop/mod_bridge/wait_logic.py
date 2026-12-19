"""Python-side WAIT masking and deadlock coordination (mirrors Sts2AiMp.Core.Coordination.WaitCoordinator)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence


class SeatControlMode(IntEnum):
    HUMAN = 0
    AI_PARTNER = 1


@dataclass
class SeatTurnState:
    seat: int
    control: SeatControlMode
    alive: bool = True
    ended_turn: bool = False
    waiting: bool = False
    forced_no_wait: bool = False
    wait_since_epoch: int = 0


class WaitCoordinator:
    """Event-driven WAIT & deadlock-prevention state machine (no fixed timers)."""

    def __init__(self, seat_controls: Sequence[SeatControlMode]) -> None:
        if not (1 <= len(seat_controls) <= 4):
            raise ValueError("Seat count must be in 1..4.")
        self._seats = [SeatTurnState(i, SeatControlMode(c)) for i, c in enumerate(seat_controls)]
        self._in_combat = False
        self._turn_number = 0
        self._partner_go_this_turn = False
        self.board_epoch = 0

    @property
    def seat_count(self) -> int:
        return len(self._seats)

    def seat_state(self, seat: int) -> SeatTurnState:
        return self._seats[self._validate(seat)]

    def on_combat_started(self, alive_mask: Sequence[bool] | None = None) -> None:
        self._in_combat = True
        self._turn_number = 1
        self._partner_go_this_turn = False
        self.board_epoch += 1
        for i, st in enumerate(self._seats):
            st.alive = True if alive_mask is None else bool(alive_mask[i])
            st.ended_turn = False
            st.waiting = False
            st.forced_no_wait = False
            st.wait_since_epoch = 0

    def on_turn_started(self, turn_number: int, alive_mask: Sequence[bool] | None = None) -> None:
        self._in_combat = True
        self._turn_number = turn_number
        self._partner_go_this_turn = False
        self.board_epoch += 1
        for i, st in enumerate(self._seats):
            if alive_mask is not None:
                st.alive = bool(alive_mask[i])
            st.ended_turn = False
            st.waiting = False
            st.forced_no_wait = False
            st.wait_since_epoch = 0

    def on_combat_ended(self) -> None:
        self._in_combat = False
        self._partner_go_this_turn = False
        self.board_epoch += 1
        for st in self._seats:
            st.ended_turn = False
            st.waiting = False
            st.forced_no_wait = False

    def can_offer_wait(self, seat: int) -> bool:
        s = self._validate(seat)
        if not self._in_combat:
            return False
        me = self._seats[s]
        if not me.alive or me.ended_turn or me.forced_no_wait:
            return False
        for i, o in enumerate(self._seats):
            if i == s or not o.alive or o.ended_turn:
                continue
            if o.control == SeatControlMode.HUMAN:
                if not self._partner_go_this_turn:
                    return True
                continue
            if not o.waiting:
                return True
        return False

    def should_query_seat(self, seat: int) -> bool:
        s = self._validate(seat)
        if not self._in_combat:
            return False
        st = self._seats[s]
        return st.control == SeatControlMode.AI_PARTNER and st.alive and not st.ended_turn and not st.waiting

    def on_model_chose_wait(self, seat: int, reply_epoch: int) -> int:
        s = self._validate(seat)
        if not self._in_combat or reply_epoch != self.board_epoch:
            return -1
        st = self._seats[s]
        if not st.alive or st.ended_turn:
            return -1
        if not self.can_offer_wait(s):
            st.waiting = False
            st.forced_no_wait = True
            return s
        st.waiting = True
        st.wait_since_epoch = self.board_epoch
        return self.resolve_concurrent_deadlock()

    def on_teammate_acted(self, actor_seat: int) -> None:
        actor = self._validate(actor_seat)
        self.board_epoch += 1
        for i, st in enumerate(self._seats):
            st.forced_no_wait = False
            if i != actor and st.waiting:
                st.waiting = False

    def on_seat_ended_turn(self, actor_seat: int) -> int:
        actor = self._validate(actor_seat)
        st = self._seats[actor]
        st.ended_turn = True
        st.waiting = False
        st.forced_no_wait = False
        self.board_epoch += 1
        for i, o in enumerate(self._seats):
            if i != actor:
                o.waiting = False
                o.forced_no_wait = False
        return self.resolve_concurrent_deadlock()

    def trigger_partner_go(self) -> int:
        if not self._in_combat:
            return -1
        self._partner_go_this_turn = True
        self.board_epoch += 1
        for st in self._seats:
            if st.control == SeatControlMode.AI_PARTNER and st.alive and not st.ended_turn:
                st.waiting = False
                st.forced_no_wait = False
        return self.resolve_concurrent_deadlock()

    def resolve_concurrent_deadlock(self) -> int:
        if not self._in_combat:
            return -1
        lowest_waiting_ai = -1
        any_active_non_waiting = False
        for i, st in enumerate(self._seats):
            if not st.alive or st.ended_turn:
                continue
            if st.control == SeatControlMode.HUMAN:
                if not self._partner_go_this_turn:
                    any_active_non_waiting = True
                continue
            if not st.waiting:
                any_active_non_waiting = True
            elif lowest_waiting_ai < 0:
                lowest_waiting_ai = i
        if not any_active_non_waiting and lowest_waiting_ai >= 0:
            self._seats[lowest_waiting_ai].waiting = False
            self._seats[lowest_waiting_ai].forced_no_wait = True
            return lowest_waiting_ai
        return -1

    def _validate(self, seat: int) -> int:
        if not (0 <= seat < len(self._seats)):
            raise IndexError(f"Seat {seat} out of range [0, {len(self._seats)}).")
        return seat


def mask_and_softmax(
    action_logits: Sequence[float],
    wait_logit: float | None,
    *,
    allow_wait: bool,
    temperature: float = 1.0,
) -> tuple[list[float], bool, int, float]:
    """Applies allow_wait masking + numerically stable softmax and picks greedy argmax.

    Returns ``(probs, is_wait, action_index, wait_prob)``.
    When ``allow_wait`` is False, ``probs`` has length ``len(action_logits)`` and ``is_wait`` is False.
    When ``allow_wait`` is True, ``probs`` has length ``len(action_logits) + 1`` with WAIT at the end.
    """
    n_actions = len(action_logits)
    if n_actions <= 0:
        raise ValueError("action_logits must be non-empty.")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive.")

    logits = [float(x) / temperature for x in action_logits]
    if allow_wait:
        w = 0.0 if wait_logit is None else float(wait_logit) / temperature
        logits.append(w)

    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    probs = [e / total for e in exps]

    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    if allow_wait and best_idx == n_actions:
        return probs, True, -1, probs[n_actions]
    wait_prob = probs[n_actions] if allow_wait else 0.0
    return probs, False, best_idx, wait_prob
