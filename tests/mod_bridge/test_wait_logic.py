"""Game-independent tests for model-driven WAIT and deadlock prevention."""
from __future__ import annotations

import math

from spire_coop.mod_bridge.wait_logic import SeatControlMode, WaitCoordinator, mask_and_softmax


def test_two_ai_deadlock_masking_and_wakeup() -> None:
    wc = WaitCoordinator([SeatControlMode.AI_PARTNER, SeatControlMode.AI_PARTNER])
    wc.on_combat_started()
    assert wc.can_offer_wait(0)
    assert wc.can_offer_wait(1)

    assert wc.on_model_chose_wait(0, wc.board_epoch) == -1
    assert not wc.should_query_seat(0)
    assert not wc.can_offer_wait(1)

    wc.on_teammate_acted(1)
    assert wc.should_query_seat(0)
    assert wc.can_offer_wait(0)
    assert wc.can_offer_wait(1)

    wc.on_seat_ended_turn(1)
    assert not wc.can_offer_wait(0)


def test_four_ai_concurrent_deadlock_breaks_deterministically() -> None:
    wc = WaitCoordinator([SeatControlMode.AI_PARTNER] * 4)
    wc.on_combat_started()
    ep = wc.board_epoch

    assert wc.on_model_chose_wait(1, ep) == -1
    assert wc.on_model_chose_wait(2, ep) == -1
    assert wc.on_model_chose_wait(3, ep) == -1
    assert not wc.can_offer_wait(0)

    woken = wc.on_model_chose_wait(0, ep)
    assert woken == 0
    assert wc.should_query_seat(0)
    assert not wc.can_offer_wait(0)


def test_human_plus_ai_waits_without_timer_until_human_acts_or_ends_turn() -> None:
    wc = WaitCoordinator([SeatControlMode.HUMAN, SeatControlMode.AI_PARTNER, SeatControlMode.AI_PARTNER])
    wc.on_combat_started()
    ep = wc.board_epoch

    assert wc.on_model_chose_wait(1, ep) == -1
    assert wc.on_model_chose_wait(2, ep) == -1
    assert not wc.should_query_seat(1)
    assert not wc.should_query_seat(2)

    wc.on_teammate_acted(0)
    assert wc.should_query_seat(1)
    assert wc.should_query_seat(2)

    ep2 = wc.board_epoch
    wc.on_model_chose_wait(1, ep2)
    wc.on_model_chose_wait(2, ep2)
    wc.on_seat_ended_turn(0)
    assert wc.should_query_seat(1)
    assert wc.should_query_seat(2)
    wc.on_model_chose_wait(1, wc.board_epoch)
    assert not wc.can_offer_wait(2)


def test_partner_go_releases_ai_for_current_turn_only() -> None:
    wc = WaitCoordinator([SeatControlMode.HUMAN, SeatControlMode.AI_PARTNER])
    wc.on_combat_started()
    wc.on_model_chose_wait(1, wc.board_epoch)
    assert not wc.should_query_seat(1)

    wc.trigger_partner_go()
    assert wc.should_query_seat(1)
    assert not wc.can_offer_wait(1)

    wc.on_turn_started(2)
    assert wc.can_offer_wait(1)


def test_mask_and_softmax_enforces_allow_wait() -> None:
    probs_wait, is_wait, idx, wait_p = mask_and_softmax([0.0, 1.0], wait_logit=5.0, allow_wait=True)
    assert is_wait is True
    assert idx == -1
    assert len(probs_wait) == 3
    assert math.isclose(sum(probs_wait), 1.0, rel_tol=1e-6)
    assert wait_p == probs_wait[2]
    assert wait_p > 0.9

    probs_nowait, is_wait2, idx2, wait_p2 = mask_and_softmax([0.0, 1.0], wait_logit=5.0, allow_wait=False)
    assert is_wait2 is False
    assert idx2 == 1
    assert wait_p2 == 0.0
    assert len(probs_nowait) == 2
    assert math.isclose(sum(probs_nowait), 1.0, rel_tol=1e-6)
