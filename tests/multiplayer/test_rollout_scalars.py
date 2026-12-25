import numpy as np
import torch

from spire_coop.multiplayer.env.global_ppo_env import GlobalPPOStepItem
from spire_coop.multiplayer.global_ppo import _pack_rollout_scalars


def test_rollout_scalar_permutation_preserves_microbatch_data():
    rng = np.random.default_rng(101)
    n = 77
    items = [
        GlobalPPOStepItem(
            frame=None,
            action=i,
            n_actions=n,
            n_legal=1 + i % 4,
            acting_seat=i % 2,
            n_seats=2 + i % 3,
            is_combat=bool(i % 3),
            frame_kind=0,
            combat_id=0,
            step_in_ep=i,
            logp_old=-i / 13,
            value_old=i / 11,
            behavior_temp=0.45 + i / 300,
            behavior_eps=i / 700,
            is_vote_explore=i % 7 == 0,
            win=float(i % 2),
            win_mask=i % 5 != 0,
            ret=-i / 75,
        )
        for i in range(n)
    ]
    adv, weights = rng.standard_normal(n).astype(np.float32), rng.random(n)
    packed = _pack_rollout_scalars(
        items,
        adv,
        np.array([r.ret for r in items]),
        np.array([r.value_old for r in items]),
        weights,
        np.array([r.is_combat for r in items]),
        np.array([r.n_legal > 1 for r in items]),
        torch.device("cpu"),
    )
    for _ in range(2):
        perm = rng.permutation(n)
        for start in range(0, n, 29):
            idx = perm[start : start + 29]
            values = packed.select(idx)
            for j in range(0, len(idx), 8):
                rows = idx[j : j + 8]
                subset = [items[i] for i in rows]
                expected = {
                    "ns": torch.tensor([r.n_seats for r in subset]),
                    "as": torch.tensor([r.acting_seat for r in subset]),
                    "act": torch.tensor([r.action for r in subset]),
                    "lp_old": torch.tensor([r.logp_old for r in subset]),
                    "adv": torch.from_numpy(adv[rows]),
                    "ret": torch.tensor([r.ret for r in subset]),
                    "vo": torch.tensor([r.value_old for r in subset]),
                    "wt": torch.tensor([r.win for r in subset]),
                    "bt": torch.tensor([r.behavior_temp for r in subset]),
                    "be": torch.tensor([r.behavior_eps for r in subset]),
                    "sw": torch.from_numpy(weights[rows].astype(np.float32)),
                    "wm": torch.tensor([r.win_mask for r in subset]),
                    "cmb": torch.tensor([r.is_combat for r in subset]),
                    "pm": torch.tensor([r.n_legal > 1 for r in subset]),
                    "vm": torch.ones(len(rows), dtype=torch.bool),
                    "vote": torch.tensor([r.is_vote_explore for r in subset]),
                }
                assert values.keys() == expected.keys()
                for name, reference in expected.items():
                    result = values[name][j : j + 8]
                    assert result.is_contiguous()
                    torch.testing.assert_close(result, reference, rtol=0, atol=0)
