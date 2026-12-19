#!/usr/bin/env python3
"""Unit tests for reservoir swap-pop sampling in `mp_env_pool.py`."""
from __future__ import annotations

import random
import sys
from pathlib import Path


from spire_coop.multiplayer.distill.env_pool import MpEnvPool, sample_from_ready_queue


def test_fifo_default_mult1_preserves_order_and_no_loss() -> None:
    q = list(range(100))
    b1 = sample_from_ready_queue(q, 25, shuffle_reservoir_mult=1)
    b2 = sample_from_ready_queue(q, 25, shuffle_reservoir_mult=1)
    assert b1 == list(range(0, 25))
    assert b2 == list(range(25, 50))
    assert q == list(range(50, 100))


def test_swap_pop_exact_count_no_duplicates_no_loss() -> None:
    total = 32768
    q = list(range(total))
    rng = random.Random(12345)
    drawn: list[int] = []
    # Draw 10 batches of 2048 without refilling (still leaves 12288 in q)
    for _ in range(10):
        batch = sample_from_ready_queue(q, 2048, shuffle_reservoir_mult=16, rng=rng)
        assert len(batch) == 2048
        assert len(set(batch)) == 2048, "duplicate inside batch"
        drawn.extend(batch)
    assert len(drawn) == 20480
    assert len(q) == total - 20480
    # Union of drawn + remaining must be exact bijection with range(total)
    combined = drawn + q
    assert len(combined) == total
    assert len(set(combined)) == total
    assert set(combined) == set(range(total))
    # Verify non-FIFO mixing
    assert drawn[:2048] != list(range(2048))


def test_collect_items_fills_reservoir_and_decorrelates_seats() -> None:
    # Construct a lightweight MpEnvPool instance without spawning subprocesses
    pool = object.__new__(MpEnvPool)
    pool.ready_queue = []
    pool._reservoir_rng = random.Random(20261209)

    next_id = 0
    ep_counter = 0
    seat_cycle = [1, 2, 2, 2, 3, 3, 3, 4, 4, 4]  # 10/30/30/30

    def fake_step_round(*_args, **_kwargs) -> int:
        nonlocal next_id, ep_counter
        # Simulate one full episode finishing per round (512 items from same seat)
        seat = seat_cycle[ep_counter % len(seat_cycle)]
        ep_counter += 1
        ep_items = [(next_id + i, seat) for i in range(512)]
        next_id += 512
        pool.ready_queue.extend(ep_items)
        return 512

    pool.step_round = fake_step_round  # type: ignore[method-assign]

    seen_ids: set[int] = set()
    batch_seat_counts = []
    for step_idx in range(12):
        batch = pool.collect_items(
            256,
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            shuffle_reservoir_mult=16,
        )
        assert len(batch) == 256
        # After drawing 256 from >= 16*256=4096, at least 15*256=3840 remain
        assert len(pool.ready_queue) >= 15 * 256
        ids = [x[0] for x in batch]
        assert len(set(ids)) == 256
        assert seen_ids.isdisjoint(ids), f"duplicate across batches at step {step_idx}"
        seen_ids.update(ids)
        counts = {s: sum(1 for _, st in batch if st == s) for s in (1, 2, 3, 4)}
        batch_seat_counts.append(counts)
        # Every batch must contain all 4 seat counts (no single-seat bursts!)
        assert all(counts[s] > 0 for s in (1, 2, 3, 4)), f"unmixed batch: {counts}"

    # Conservation check: seen_ids + remaining in ready_queue == all produced items
    rem_ids = [x[0] for x in pool.ready_queue]
    assert len(set(rem_ids)) == len(rem_ids)
    assert seen_ids.isdisjoint(rem_ids)
    assert len(seen_ids) + len(rem_ids) == next_id
    assert seen_ids.union(rem_ids) == set(range(next_id))


if __name__ == "__main__":
    test_fifo_default_mult1_preserves_order_and_no_loss()
    test_swap_pop_exact_count_no_duplicates_no_loss()
    test_collect_items_fills_reservoir_and_decorrelates_seats()
    print("ALL_RESERVOIR_TESTS_PASSED (3/3)")
