"""Unit tests for multiplayer treasure voting soft logit penalty (Scheme A)
and PPO collision reward / opt_vote_proj LR boost (Scheme C).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from torch import nn

from spire.schema import (
    ActionCol,
    EventFlag,
    G,
    Kind,
    N_COLS,
    OptionCol,
    OptionKind,
    Table,
    TreasurePhase,
    Verb,
)
from spire_coop.evaluation.mp_batched import (
    apply_treasure_vote_logit_penalty,
    build_parser as build_eval_parser,
    compute_treasure_voted_action_mask,
)
from spire_coop.multiplayer.rl.ppo_pool import (
    MpPPOPoolConfig,
    compute_treasure_vote_collision_reward,
)
from spire_coop.multiplayer.rl.trainer import _build_actor_optimizer


class _FakeFrame:
    """Minimal SpireHost Frame stub exposing `.gvals` and `.table(Table.*)`."""

    def __init__(self, gvals: np.ndarray, tables: dict[int, np.ndarray]) -> None:
        self.gvals = gvals
        self._tables = tables

    def table(self, t: Table) -> np.ndarray:
        return self._tables.get(int(t), np.zeros((0, int(N_COLS[int(t)])), dtype=np.int32))


def _make_vote_frame(
    *,
    kind: Kind,
    n_seats: int,
    option_kind: OptionKind,
    vote_masks_per_opt: list[int],
    kind_sub: int = 0,
    event_flags: int = 0,
    include_potion_discard: bool = False,
) -> tuple[_FakeFrame, list[int]]:
    g = np.zeros(64, dtype=np.int32)
    g[int(G.KIND)] = int(kind)
    g[int(G.KIND_SUB)] = int(kind_sub)
    g[int(G.N_SEATS)] = int(n_seats)
    g[int(G.EVENT_FLAGS)] = int(event_flags)

    n_opts = len(vote_masks_per_opt)
    opts = np.zeros((n_opts, int(N_COLS[int(Table.OPTIONS)])), dtype=np.int32)
    for i, vm in enumerate(vote_masks_per_opt):
        opts[i, int(OptionCol.KIND)] = int(option_kind)
        opts[i, int(OptionCol.POS)] = i
        opts[i, int(OptionCol.FLAGS)] = int(vm) << 7

    n_acts = n_opts + (1 if include_potion_discard else 0)
    acts = np.zeros((n_acts, int(N_COLS[int(Table.ACTIONS)])), dtype=np.int32)
    for i in range(n_opts):
        acts[i, int(ActionCol.VERB)] = int(Verb.CHOOSE_OPTION)
        acts[i, int(ActionCol.SRC_TABLE)] = int(Table.OPTIONS)
        acts[i, int(ActionCol.SRC_ROW)] = i
    if include_potion_discard:
        acts[n_opts, int(ActionCol.VERB)] = int(Verb.DISCARD_POTION)
        acts[n_opts, int(ActionCol.SRC_TABLE)] = int(Table.POTIONS)
        acts[n_opts, int(ActionCol.SRC_ROW)] = 0

    frame = _FakeFrame(g, {int(Table.OPTIONS): opts, int(Table.ACTIONS): acts})
    return frame, list(range(n_acts))


class _DummyStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base_lin = nn.Linear(4, 4)
        self.coop_emb = nn.Embedding(4, 4)
        self.opt_vote_proj = nn.Linear(6, 4, bias=False)

    def mp_parameters(self):
        yield from self.coop_emb.parameters()
        yield from self.opt_vote_proj.parameters()

    def base_parameters(self):
        yield from self.base_lin.parameters()


def test_cli_defaults_strictly_off() -> None:
    eval_args = build_eval_parser().parse_args(
        ["run", "--seats", "4", "--student-ckpt", "dummy.pt", "--out", "dummy.jsonl"]
    )
    assert eval_args.treasure_voted_logit_penalty == 0.0

    cfg = MpPPOPoolConfig(
        host_cmd="dummy",
        vocab_dir=Path("."),
    )
    assert cfg.treasure_collision_penalty == 0.0


def test_treasure_logit_penalty_targets_only_ally_voted_relics() -> None:
    frame, legal = _make_vote_frame(
        kind=Kind.TREASURE,
        kind_sub=int(TreasurePhase.RELIC),
        n_seats=4,
        option_kind=OptionKind.TREASURE_RELIC,
        vote_masks_per_opt=[0b0001, 0b0010, 0b0000, 0b0000],
        include_potion_discard=True,
    )
    mask = compute_treasure_voted_action_mask(frame, acting_seat=2, legal_host_actions=legal)
    assert mask is not None
    assert mask.tolist() == [True, True, False, False, False]

    base_logits = np.array([3.0, 2.5, 2.0, 1.0, -5.0], dtype=np.float32)

    z0 = apply_treasure_vote_logit_penalty(base_logits, mask, 0.0)
    np.testing.assert_allclose(z0, base_logits)

    z15 = apply_treasure_vote_logit_penalty(base_logits, mask, 1.5)
    np.testing.assert_allclose(z15, [1.5, 1.0, 2.0, 1.0, -5.0])
    assert int(np.argmax(z15)) == 2

    z05 = apply_treasure_vote_logit_penalty(base_logits, mask, 0.5)
    assert int(np.argmax(z05)) == 0


def test_treasure_logit_penalty_guards() -> None:
    f_s0, leg = _make_vote_frame(
        kind=Kind.TREASURE,
        kind_sub=int(TreasurePhase.RELIC),
        n_seats=4,
        option_kind=OptionKind.TREASURE_RELIC,
        vote_masks_per_opt=[0, 0, 0, 0],
    )
    assert compute_treasure_voted_action_mask(f_s0, acting_seat=0, legal_host_actions=leg) is None

    f_all, leg = _make_vote_frame(
        kind=Kind.TREASURE,
        kind_sub=int(TreasurePhase.RELIC),
        n_seats=2,
        option_kind=OptionKind.TREASURE_RELIC,
        vote_masks_per_opt=[0b0001, 0b0001],
    )
    assert compute_treasure_voted_action_mask(f_all, acting_seat=1, legal_host_actions=leg) is None

    f_evt, leg = _make_vote_frame(
        kind=Kind.EVENT,
        n_seats=4,
        option_kind=OptionKind.EVENT_OPTION,
        vote_masks_per_opt=[0b0001, 0b0000],
        event_flags=int(EventFlag.SHARED),
    )
    assert compute_treasure_voted_action_mask(f_evt, acting_seat=1, legal_host_actions=leg) is None

    f_map, leg = _make_vote_frame(
        kind=Kind.MAP,
        n_seats=4,
        option_kind=OptionKind.EVENT_OPTION,
        vote_masks_per_opt=[0b0001, 0b0000],
    )
    assert compute_treasure_voted_action_mask(f_map, acting_seat=1, legal_host_actions=leg) is None

    f_solo, leg = _make_vote_frame(
        kind=Kind.TREASURE,
        kind_sub=int(TreasurePhase.RELIC),
        n_seats=1,
        option_kind=OptionKind.TREASURE_RELIC,
        vote_masks_per_opt=[0b0001, 0b0000],
    )
    assert compute_treasure_voted_action_mask(f_solo, acting_seat=0, legal_host_actions=leg) is None


def test_ppo_treasure_collision_reward() -> None:
    frame, legal = _make_vote_frame(
        kind=Kind.TREASURE,
        kind_sub=int(TreasurePhase.RELIC),
        n_seats=4,
        option_kind=OptionKind.TREASURE_RELIC,
        vote_masks_per_opt=[0b0001, 0b0000, 0b0000, 0b0000],
    )
    assert compute_treasure_vote_collision_reward(frame, 1, 0, legal, 0.0) == 0.0
    assert compute_treasure_vote_collision_reward(frame, 1, 0, legal, 0.05) == pytest.approx(-0.05)
    assert compute_treasure_vote_collision_reward(frame, 1, 1, legal, 0.05) == 0.0
    assert compute_treasure_vote_collision_reward(frame, 0, 0, legal, 0.05) == 0.0

    f_evt, leg_e = _make_vote_frame(
        kind=Kind.EVENT,
        n_seats=4,
        option_kind=OptionKind.EVENT_OPTION,
        vote_masks_per_opt=[0b0001, 0b0000],
        event_flags=int(EventFlag.SHARED),
    )
    assert compute_treasure_vote_collision_reward(f_evt, 1, 0, leg_e, 0.05) == 0.0


def test_actor_optimizer_opt_vote_lr_mult() -> None:
    stu = _DummyStudent()

    opt_def = _build_actor_optimizer(stu, lr_base=1e-5, lr_mp=5e-5, opt_vote_lr_mult=1.0)
    names_def = [pg["name"] for pg in opt_def.param_groups]
    assert names_def == ["mp_new", "solo_base"]
    assert opt_def.param_groups[0]["lr"] == pytest.approx(5e-5)

    opt_boost = _build_actor_optimizer(stu, lr_base=1e-5, lr_mp=5e-5, opt_vote_lr_mult=10.0)
    by_name = {pg["name"]: pg for pg in opt_boost.param_groups}
    assert set(by_name.keys()) == {"mp_opt_vote", "mp_new", "solo_base"}
    assert by_name["mp_opt_vote"]["lr"] == pytest.approx(5e-4)
    assert by_name["mp_new"]["lr"] == pytest.approx(5e-5)
    assert by_name["solo_base"]["lr"] == pytest.approx(1e-5)

    seen_ids: list[int] = []
    for pg in opt_boost.param_groups:
        seen_ids.extend(id(p) for p in pg["params"])
    assert len(seen_ids) == len(set(seen_ids)) == sum(1 for _ in stu.parameters())
    assert {id(p) for p in by_name["mp_opt_vote"]["params"]} == {id(stu.opt_vote_proj.weight)}

    with pytest.raises(ValueError):
        _build_actor_optimizer(stu, lr_base=1e-5, lr_mp=5e-5, opt_vote_lr_mult=0.0)
