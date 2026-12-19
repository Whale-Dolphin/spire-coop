"""Game-independent tests for seat perspective filtering and fair-play comm guards."""
from __future__ import annotations

import pytest

from spire_coop.mod_bridge.perspective import (
    KIND_COMBAT,
    FairnessViolationError,
    build_synthetic_spob,
    filter_spob_actions_for_seat,
    filter_teammate_comm,
    inspect_spob,
    validate_decision_request,
)


def test_filter_spob_actions_for_seat_preserves_order_and_shifts_trailers() -> None:
    actions = [
        [1, 0, -1, -1, -1, 0, 0],  # seat 0 EndTurn
        [1, 1, -1, -1, -1, 0, 0],  # seat 1 EndTurn
        [3, 0, 1, 0, 1, 0, 0],     # seat 0 PlayCard
        [3, 1, 1, 2, 1, 0, 0],     # seat 1 PlayCard
        [4, 1, 7, 0, 1, 0, 0],     # seat 1 UsePotion
    ]
    team_spob = build_synthetic_spob(
        kind=KIND_COMBAT,
        n_seats=2,
        acting_seat=-1,
        actions=actions,
        trailers=[(16, 2, [11, 22, 33, 44]), (21, 3, [1, 2, 3])],
    )
    seat1_spob, kept = filter_spob_actions_for_seat(team_spob, seat=1)
    assert kept == [1, 3, 4]
    summary = inspect_spob(seat1_spob)
    assert summary.acting_seat == 1
    assert summary.n_actions == 3
    assert summary.action_seats == (1, 1, 1)
    assert summary.n_tables == 18


def test_filter_teammate_comm_enforces_comm_mode_and_unopened_card_reward_guard() -> None:
    raw = [
        {"seat": 1, "screen": "shop", "options": [{"kind": "shop_card", "id": "SELF"}]},
        {
            "seat": 0,
            "screen": "card_reward",
            "card_reward_opened": False,
            "options": [{"kind": "card_reward", "id": "UNOPENED_SECRET"}],
        },
        {
            "seat": 2,
            "screen": "card_reward",
            "card_reward_opened": True,
            "options": [{"kind": "card_reward", "id": "OPENED_OK"}],
        },
        {
            "seat": 3,
            "screen": "crystal",
            "options": [
                {"kind": "cell", "id": "0,0", "hidden": True},
                {"kind": "cell", "id": "1,0", "hidden": False},
            ],
        },
    ]

    assert filter_teammate_comm(1, comm_mode=False, raw_entries=raw) == []

    filtered = filter_teammate_comm(1, comm_mode=True, raw_entries=raw)
    assert [e["seat"] for e in filtered] == [2, 3]
    assert filtered[0]["options"] == [{"kind": "card_reward", "id": "OPENED_OK", "hidden": False}]
    assert filtered[1]["options"] == [{"kind": "cell", "id": "1,0", "hidden": False}]


def test_validate_decision_request_blocks_perspective_and_fairplay_violations() -> None:
    spob_seat1 = build_synthetic_spob(
        kind=KIND_COMBAT,
        n_seats=2,
        acting_seat=1,
        actions=[[1, 1, -1, -1, -1, 0, 0]],
    )
    validate_decision_request(
        {"seat": 1, "n_seats": 2, "allow_wait": True, "comm_mode": False, "teammate_comm": []},
        spob_seat1,
    )

    with pytest.raises(FairnessViolationError, match="ACTING_SEAT"):
        validate_decision_request(
            {"seat": 0, "n_seats": 2, "allow_wait": False, "comm_mode": False, "teammate_comm": []},
            spob_seat1,
        )

    mixed_spob = build_synthetic_spob(
        kind=KIND_COMBAT,
        n_seats=2,
        acting_seat=1,
        actions=[[1, 0, -1, -1, -1, 0, 0], [1, 1, -1, -1, -1, 0, 0]],
    )
    with pytest.raises(FairnessViolationError, match="Table.ACTIONS"):
        validate_decision_request(
            {"seat": 1, "n_seats": 2, "allow_wait": False, "comm_mode": False, "teammate_comm": []},
            mixed_spob,
        )

    shop_spob = build_synthetic_spob(
        kind=7,  # SHOP
        n_seats=2,
        acting_seat=1,
        in_combat=False,
        actions=[[13, 1, -1, -1, -1, 0, 0]],
    )
    with pytest.raises(FairnessViolationError, match="only valid in COMBAT"):
        validate_decision_request(
            {"seat": 1, "n_seats": 2, "allow_wait": True, "comm_mode": False, "teammate_comm": []},
            shop_spob,
        )

    with pytest.raises(FairnessViolationError, match="unopened CardReward"):
        validate_decision_request(
            {
                "seat": 1,
                "n_seats": 2,
                "allow_wait": False,
                "comm_mode": True,
                "teammate_comm": [
                    {
                        "seat": 0,
                        "screen": "card_reward",
                        "card_reward_opened": False,
                        "options": [{"kind": "card_reward", "id": "SECRET"}],
                    }
                ],
            },
            shop_spob,
        )

    with pytest.raises(FairnessViolationError, match="hidden option/cell"):
        validate_decision_request(
            {
                "seat": 1,
                "n_seats": 2,
                "allow_wait": False,
                "comm_mode": True,
                "teammate_comm": [
                    {
                        "seat": 0,
                        "screen": "crystal",
                        "options": [{"kind": "cell", "id": "0,0", "hidden": True}],
                    }
                ],
            },
            shop_spob,
        )
