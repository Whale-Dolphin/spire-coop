#!/usr/bin/env python3
"""Unit tests for Stage C Online PPO modules:
  1. GAE & returns computation (terminal, truncated, ongoing bootstrap, exact analytical checks, MC returns)
  2. Reverse-KL term (exactness, non-negativity, asymmetry, legal masking, finite gradients at p_T=0)
  3. PPO ratio, clipping, gradient zeroing outside [1-eps, 1+eps], and Schulman k3 approx-KL
  4. Per-character beta schedule (exact §3.4 bounds, linear annealing, x1.5 rollback multiplier, serialization)
  5. Value-grad scale (0.25x), progress reward & entropy annealing, EV & AUROC gates
  6. Regression & 4M midpoint gate logic (`eval_rl_gate.evaluate_regression_gates`)
  7. Seed safety guard (blocks 3_000_000..3_999_999 and non-blind1000[200:400])
  8. `PPORolloutBuffer` integration with `spire.rewards.episode_targets`
  9. Static verification of `g4_stage_c_boot.py` (G4-only, never releases session, 1050 CU floor)
"""
from __future__ import annotations

from spire_coop.config import repo_root
import math
import os
import sys
import unittest
from pathlib import Path

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

from spire.proto import Result
from spire.rewards import Facts, RoomIds
from spire.schema import MsgType, TerminalReason

from spire_coop.evaluation.solo_rl_gate import evaluate_regression_gates, exact_mcnemar_pvalues
from spire_coop.solo.rl.ppo_math import (
    CHARS,
    PerCharBetaSchedule,
    compute_auroc,
    compute_entropy,
    compute_explained_variance,
    compute_gae_and_returns,
    compute_mc_returns,
    compute_ppo_clip_loss,
    compute_reverse_kl,
    entropy_coef_schedule,
    progress_reward_scale,
    scale_grad,
)
from spire_coop.solo.rl.rollout_buffer import PPORolloutBuffer, PendingStep
from spire_coop.solo.rl.worker_pool import is_seed_allowed


class TestStageCPPO(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    # ---- 1. GAE & Returns ----
    def test_gae_terminal_exact(self) -> None:
        gamma = 0.9998
        lam = 0.95
        r = np.array([0.01, 0.02, 1.0], dtype=np.float64)
        v = np.array([0.2, 0.4, 0.7], dtype=np.float64)
        d = np.array([False, False, True], dtype=np.bool_)
        nv = np.array([0.4, 0.7, 999.0], dtype=np.float64)  # 999.0 must be ignored on terminal!

        adv, ret = compute_gae_and_returns(r, v, d, nv, gamma=gamma, lam=lam)

        d2 = r[2] + gamma * 0.0 - v[2]
        d1 = r[1] + gamma * v[2] - v[1]
        d0 = r[0] + gamma * v[1] - v[0]
        exp_a2 = d2
        exp_a1 = d1 + gamma * lam * exp_a2
        exp_a0 = d0 + gamma * lam * exp_a1
        np.testing.assert_allclose(adv, [exp_a0, exp_a1, exp_a2], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ret, adv + v, rtol=1e-5, atol=1e-6)

    def test_gae_ongoing_bootstrap_and_truncation(self) -> None:
        gamma = 0.9998
        lam = 0.95
        # Ongoing rollout window (not done at end -> bootstraps next_values[-1])
        r = np.array([0.01, 0.02], dtype=np.float64)
        v = np.array([0.3, 0.5], dtype=np.float64)
        d = np.array([False, False], dtype=np.bool_)
        nv = np.array([0.5, 0.8], dtype=np.float64)
        adv, ret = compute_gae_and_returns(r, v, d, nv, gamma=gamma, lam=lam)
        d1 = r[1] + gamma * 0.8 - v[1]
        d0 = r[0] + gamma * 0.5 - v[0]
        np.testing.assert_allclose(adv, [d0 + gamma * lam * d1, d1], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ret, adv + v, rtol=1e-5, atol=1e-6)

        # Truncation at t=0 followed by new episode at t=1: must bootstrap t=0, must NOT bleed t=1 into t=0
        r2 = np.array([0.05, 1.0], dtype=np.float64)
        v2 = np.array([0.2, 0.4], dtype=np.float64)
        d2 = np.array([True, True], dtype=np.bool_)
        tr2 = np.array([True, False], dtype=np.bool_)
        nv2 = np.array([0.6, 0.9], dtype=np.float64)
        adv2, _ = compute_gae_and_returns(r2, v2, d2, nv2, truncateds=tr2, gamma=gamma, lam=lam)
        self.assertAlmostEqual(float(adv2[0]), r2[0] + gamma * 0.6 - v2[0], places=5)
        self.assertAlmostEqual(float(adv2[1]), r2[1] - v2[1], places=5)

    def test_gae_lambda1_equals_mc_return(self) -> None:
        gamma = 0.9998
        r = np.array([0.01, -0.02, 0.05, 1.0], dtype=np.float64)
        v = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
        d = np.array([False, False, False, True], dtype=np.bool_)
        nv = np.array([0.2, 0.3, 0.4, 0.0], dtype=np.float64)
        _adv, ret = compute_gae_and_returns(r, v, d, nv, gamma=gamma, lam=1.0)
        mc = compute_mc_returns(r, gamma=gamma)
        np.testing.assert_allclose(ret, mc, rtol=1e-5, atol=1e-6)

    # ---- 2. Reverse-KL & Entropy ----
    def test_reverse_kl_exact_and_safe_gradients(self) -> None:
        # 2 rows, 4 actions (row 0 has 3 legal, row 1 has 2 legal)
        mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
        # Exact match -> KL == 0
        p_t = torch.tensor([[0.5, 0.3, 0.2, 0.0], [0.75, 0.25, 0.0, 0.0]])
        logits_same = torch.log(p_t.clamp_min(1e-12)).masked_fill(~mask, float("-inf"))
        logp_same = torch.log_softmax(logits_same, dim=-1)
        kl_zero = compute_reverse_kl(logp_same, p_t, mask, eps=0.0)
        torch.testing.assert_close(kl_zero, torch.zeros(2), atol=1e-6, rtol=1e-5)

        # Analytic check: q = [0.8, 0.2], p = [0.2, 0.8] -> KL(q||p) = 0.8*ln(4) + 0.2*ln(0.25) = 0.6*ln(4)
        q_dist = torch.tensor([[0.8, 0.2, 0.0, 0.0]])
        p_dist = torch.tensor([[0.2, 0.8, 0.0, 0.0]])
        m1 = torch.tensor([[True, True, False, False]])
        lp_q = torch.log(q_dist.clamp_min(1e-12)).masked_fill(~m1, float("-inf"))
        kl_val = compute_reverse_kl(lp_q, p_dist, m1, eps=0.0)
        expected = 0.8 * math.log(0.8 / 0.2) + 0.2 * math.log(0.2 / 0.8)
        self.assertAlmostEqual(float(kl_val[0].item()), expected, places=5)

        # Finite gradients even when teacher puts 0 probability on a legal action!
        z = torch.tensor([[1.0, 0.5, -0.2, 99.0]], requires_grad=True)
        z_masked = z.masked_fill(~mask[:1], float("-inf"))
        logp = torch.log_softmax(z_masked, dim=-1)
        p_zero_support = torch.tensor([[0.9, 0.1, 0.0, 0.0]])
        kl = compute_reverse_kl(logp, p_zero_support, mask[:1], eps=1e-6)
        self.assertGreater(float(kl.item()), 0.0)
        kl.backward()
        assert z.grad is not None
        self.assertTrue(bool(torch.isfinite(z.grad[:, :3]).all().item()))
        self.assertEqual(float(z.grad[0, 3].item()), 0.0)

        # Entropy of uniform over 2 legal actions = ln(2)
        lp_unif = torch.log_softmax(torch.tensor([[0.0, 0.0, float("-inf"), float("-inf")]]), dim=-1)
        ent = compute_entropy(lp_unif, m1)
        self.assertAlmostEqual(float(ent[0].item()), math.log(2.0), places=5)

    # ---- 3. PPO Ratio & Clipping ----
    def test_ppo_clip_loss_and_grad_cutoff(self) -> None:
        old_lp = torch.tensor([-1.0, -1.0, -1.0, -1.0])
        adv = torch.tensor([1.0, 1.0, -1.0, -1.0])

        # Identical policy -> ratio == 1, approx_kl == 0, clip_frac == 0
        out0 = compute_ppo_clip_loss(old_lp.clone(), old_lp, adv, clip_eps=0.2)
        self.assertAlmostEqual(float(out0.approx_kl.item()), 0.0, places=6)
        self.assertAlmostEqual(float(out0.clip_frac.item()), 0.0, places=6)
        self.assertAlmostEqual(float(out0.ratio_mean.item()), 1.0, places=6)

        # Ratio outside clip range:
        # idx 0: r=1.5 > 1.2, adv=+1 -> clipped (zero grad!)
        # idx 1: r=1.1 in [0.8,1.2], adv=+1 -> unclipped (nonzero grad!)
        # idx 2: r=0.5 < 0.8, adv=-1 -> clipped (zero grad!)
        # idx 3: r=0.9 in [0.8,1.2], adv=-1 -> unclipped (nonzero grad!)
        ratios_target = torch.tensor([1.5, 1.1, 0.5, 0.9])
        new_lp = (old_lp + torch.log(ratios_target)).detach().requires_grad_(True)
        out = compute_ppo_clip_loss(new_lp, old_lp, adv, clip_eps=0.2)
        self.assertAlmostEqual(float(out.clip_frac.item()), 0.5, places=6)
        self.assertGreater(float(out.approx_kl.item()), 0.0)
        # Expected surrogate = mean([1.2*1, 1.1*1, 0.8*(-1), 0.9*(-1)]) = (1.2 + 1.1 - 0.8 - 0.9) / 4 = 0.15
        self.assertAlmostEqual(float(out.policy_loss.item()), -0.15, places=5)
        out.policy_loss.backward()
        assert new_lp.grad is not None
        self.assertAlmostEqual(float(new_lp.grad[0].item()), 0.0, places=6)
        self.assertLess(float(new_lp.grad[1].item()), 0.0)
        self.assertAlmostEqual(float(new_lp.grad[2].item()), 0.0, places=6)
        self.assertGreater(float(new_lp.grad[3].item()), 0.0)

    # ---- 4. Per-Character Beta Schedule ----
    def test_per_char_beta_schedule(self) -> None:
        sched = PerCharBetaSchedule(target_samples=8_000_000)
        # Exact §3.4 start (0M), midpoint (4M), end (8M), and clamp (10M)
        self.assertAlmostEqual(sched.beta("NECROBINDER", 0), 0.040, places=6)
        self.assertAlmostEqual(sched.beta("FOOL", 0), 0.040, places=6)
        self.assertAlmostEqual(sched.beta("SILENT", 0), 0.050, places=6)
        self.assertAlmostEqual(sched.beta("REGENT", 0), 0.050, places=6)
        self.assertAlmostEqual(sched.beta("DEFECT", 0), 0.060, places=6)
        self.assertAlmostEqual(sched.beta("IRONCLAD", 0), 0.060, places=6)

        self.assertAlmostEqual(sched.beta("NECROBINDER", 4_000_000), 0.0275, places=6)
        self.assertAlmostEqual(sched.beta("SILENT", 4_000_000), 0.035, places=6)
        self.assertAlmostEqual(sched.beta("IRONCLAD", 4_000_000), 0.045, places=6)

        self.assertAlmostEqual(sched.beta("NECROBINDER", 8_000_000), 0.015, places=6)
        self.assertAlmostEqual(sched.beta("DEFECT", 8_000_000), 0.030, places=6)
        self.assertAlmostEqual(sched.beta("DEFECT", 12_000_000), 0.030, places=6)

        # Rollback 1.5x multiplier on DEFECT only
        sched.scale_char("DEFECT", 1.5)
        self.assertAlmostEqual(sched.beta("DEFECT", 4_000_000), 0.045 * 1.5, places=6)
        self.assertAlmostEqual(sched.beta("IRONCLAD", 4_000_000), 0.045, places=6)

        # Serialization roundtrip
        sd = sched.state_dict()
        sched2 = PerCharBetaSchedule(target_samples=1)
        sched2.load_state_dict(sd)
        for ch in CHARS:
            self.assertAlmostEqual(sched2.beta(ch, 4_000_000), sched.beta(ch, 4_000_000), places=7)

    # ---- 5. Grad Scale, Annealing, EV & AUROC ----
    def test_scale_grad_and_schedules(self) -> None:
        x = torch.tensor([2.0, 3.0], requires_grad=True)
        y = (scale_grad(x, 0.25) ** 2).sum()
        y.backward()
        assert x.grad is not None
        torch.testing.assert_close(x.grad, torch.tensor([1.0, 1.5]))

        self.assertAlmostEqual(progress_reward_scale(0, 8_000_000), 1.0, places=6)
        self.assertAlmostEqual(progress_reward_scale(4_000_000, 8_000_000), 1.0, places=6)
        self.assertAlmostEqual(progress_reward_scale(6_000_000, 8_000_000), 0.75, places=6)
        self.assertAlmostEqual(progress_reward_scale(8_000_000, 8_000_000), 0.5, places=6)

        self.assertAlmostEqual(entropy_coef_schedule(0, 8_000_000), 0.005, places=6)
        self.assertAlmostEqual(entropy_coef_schedule(4_000_000, 8_000_000), 0.003, places=6)
        self.assertAlmostEqual(entropy_coef_schedule(8_000_000, 8_000_000), 0.001, places=6)

        yt = np.array([0.0, 0.2, 0.8, 1.0])
        self.assertAlmostEqual(compute_explained_variance(yt, yt), 1.0, places=6)
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0, places=6)
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=6)

    # ---- 6. Regression & 4M Midpoint Gates ----
    def test_regression_and_midpoint_gates(self) -> None:
        def _mk_eval(wr_map: dict[str, float], n: int = 200) -> dict:
            by_char = {}
            eps = []
            for ch, wr in wr_map.items():
                w = int(round(wr * n))
                by_char[ch] = {"wins": w, "n": n, "win_rate": w / n}
                for i in range(n):
                    eps.append({"char": ch, "seed": f"S{i}", "win": i < w})
            return {"by_char": by_char, "episodes": eps}

        base = _mk_eval({
            "IRONCLAD": 0.78, "DEFECT": 0.76, "SILENT": 0.70,
            "REGENT": 0.72, "NECROBINDER": 0.60, "FOOL": 0.45,
        })
        # Case A: healthy gain at 4M -> PASS
        good4m = _mk_eval({
            "IRONCLAD": 0.77, "DEFECT": 0.76, "SILENT": 0.73,
            "REGENT": 0.74, "NECROBINDER": 0.65, "FOOL": 0.49,
        })
        g_pass = evaluate_regression_gates(good4m, base, {}, milestone_m=4.0)
        self.assertEqual(g_pass["action"], "PASS")
        self.assertEqual(g_pass["flagged_chars"], [])

        # Case B: Defect falls below 73% -> ROLLBACK + x1.5 on DEFECT
        bad_def = _mk_eval({
            "IRONCLAD": 0.77, "DEFECT": 0.72, "SILENT": 0.73,
            "REGENT": 0.74, "NECROBINDER": 0.65, "FOOL": 0.49,
        })
        g_rb = evaluate_regression_gates(bad_def, base, {}, milestone_m=2.0)
        self.assertEqual(g_rb["action"], "ROLLBACK")
        self.assertIn("DEFECT", g_rb["flagged_chars"])
        self.assertAlmostEqual(g_rb["beta_scale_factor"], 1.5)

        # Case C: Silent drops > 3.5pp vs baseline WITH p < 0.05 (0 vs 8 discordant -> p=0.0039) -> ROLLBACK on SILENT
        bad_sil = _mk_eval({
            "IRONCLAD": 0.78, "DEFECT": 0.76, "SILENT": 0.66,
            "REGENT": 0.73, "NECROBINDER": 0.64, "FOOL": 0.48,
        })
        g_rb2 = evaluate_regression_gates(bad_sil, base, {}, milestone_m=2.0)
        self.assertEqual(g_rb2["action"], "ROLLBACK")
        self.assertEqual(g_rb2["flagged_chars"], ["SILENT"])
        self.assertLess(g_rb2["per_char"]["SILENT"]["mcnemar_p_one_sided_drop"], 0.05)

        # Case C2: Noisy 4.0pp drop on Silent with p >= 0.05 (b=16, c=24 -> p_drop=0.134) does NOT roll back under default alpha=0.05
        noisy_sil = _mk_eval({
            "IRONCLAD": 0.78, "DEFECT": 0.76, "SILENT": 0.66,
            "REGENT": 0.73, "NECROBINDER": 0.64, "FOOL": 0.48,
        })
        # Re-assign SILENT episodes so b=16 (new wins where base lost) and c=24 (base wins where new lost): net -8/200 = -4.0pp
        noisy_eps = [ep for ep in noisy_sil["episodes"] if ep["char"] != "SILENT"]
        for i in range(200):
            # Base won S0..S139 (140), lost S140..S199 (60).
            # Make student win S0..S115 (116) + S140..S155 (16) = 132 wins -> b=16, c=24
            win_s = (i < 116) or (140 <= i < 156)
            noisy_eps.append({"char": "SILENT", "seed": f"S{i}", "win": win_s})
        noisy_sil["episodes"] = noisy_eps
        g_noisy = evaluate_regression_gates(noisy_sil, base, {}, milestone_m=2.0)
        self.assertEqual(g_noisy["action"], "PASS")
        self.assertGreater(g_noisy["per_char"]["SILENT"]["mcnemar_p_one_sided_drop"], 0.05)

        # Case C3: Ironclad/Defect absolute floor < 73% STILL triggers unconditionally even if p >= 0.05!
        floor_def = _mk_eval({
            "IRONCLAD": 0.78, "DEFECT": 0.72, "SILENT": 0.73,
            "REGENT": 0.73, "NECROBINDER": 0.64, "FOOL": 0.48,
        })
        f_eps = [ep for ep in floor_def["episodes"] if ep["char"] != "DEFECT"]
        for i in range(200):
            # Base won S0..S151 (152), lost S152..S199 (48).
            # Make student win S0..S127 (128) + S152..S167 (16) = 144 wins (72%) -> b=16, c=24, p=0.134 > 0.05
            win_d = (i < 128) or (152 <= i < 168)
            f_eps.append({"char": "DEFECT", "seed": f"S{i}", "win": win_d})
        floor_def["episodes"] = f_eps
        g_floor = evaluate_regression_gates(floor_def, base, {}, milestone_m=2.0)
        self.assertEqual(g_floor["action"], "ROLLBACK")
        self.assertEqual(g_floor["flagged_chars"], ["DEFECT"])
        self.assertGreater(g_floor["per_char"]["DEFECT"]["mcnemar_p_one_sided_drop"], 0.05)

        # Case D: 4M midpoint stall (Necro +1pp, Fool +1pp, both < +2pp) -> MIDPOINT_STOP
        stall4m = _mk_eval({
            "IRONCLAD": 0.78, "DEFECT": 0.76, "SILENT": 0.71,
            "REGENT": 0.72, "NECROBINDER": 0.61, "FOOL": 0.46,
        })
        g_mp = evaluate_regression_gates(stall4m, base, {}, milestone_m=4.0)
        self.assertEqual(g_mp["action"], "MIDPOINT_STOP")

        p_drop, p_two = exact_mcnemar_pvalues(2, 12)
        self.assertLess(p_drop, 0.01)
        self.assertLess(p_two, 0.02)

    # ---- 7. Seed Safety ----
    def test_seed_safety(self) -> None:
        excluded = {12345, 99999}
        self.assertFalse(is_seed_allowed(3_000_000, excluded))
        self.assertFalse(is_seed_allowed(3_500_000, excluded))
        self.assertFalse(is_seed_allowed(3_999_999, excluded))
        self.assertTrue(is_seed_allowed(2_999_999, excluded))
        self.assertTrue(is_seed_allowed(4_000_000, excluded))
        self.assertFalse(is_seed_allowed(12345, excluded))

    # ---- 8. PPORolloutBuffer with spire.rewards ----
    def test_rollout_buffer_rewards_and_annealing(self) -> None:
        rooms = RoomIds(elite=2, boss=3)
        buf = PPORolloutBuffer(rooms, gamma=0.9998, gae_lambda=0.95)

        def _f(floor: int, hp: float, elites: int = 0, bosses: int = 0, msg: int = int(MsgType.OBS), res: int = 0, reason: int = 0) -> Facts:
            return Facts(msg, res, 1, floor, 1, True, hp, 4, False, elites, bosses, reason)

        dummy_p = np.array([0.5, 0.5], dtype=np.float32)
        buf.record_step((0, 0), 1, PendingStep(None, "NECROBINDER", True, 2, 0, -0.69, 0.5, 0.0, dummy_p, 0.5, 0.5, _f(1, 1.0, 0, 0)))  # type: ignore[arg-type]
        buf.record_step((0, 0), 1, PendingStep(None, "NECROBINDER", True, 2, 1, -0.69, 0.6, 0.1, dummy_p, 0.6, 0.6, _f(2, 0.8, 1, 0)))  # type: ignore[arg-type]
        term = _f(3, 0.0, 1, 1, msg=int(MsgType.TERMINAL), res=int(Result.WIN))
        fin = buf.finish_episode((0, 0), 1, term, prog_scale=0.5, mode="c1")
        self.assertEqual(len(fin), 2)
        self.assertTrue(fin[0].has_win_target and fin[0].win_target == 1.0)
        # Transition 1 (step 1 -> TERMINAL WIN): terminal=+1.0, boss=0.5*0.10=0.05, floor=0.5*0.01=0.005, hp=0 - 0.1*0.8=-0.08
        exp_r1 = 1.0 + 0.05 + 0.005 - 0.08
        self.assertAlmostEqual(fin[1].advantage, exp_r1 - 0.6, places=4)

    # ---- 9. G4 Boot Script Hard Constraints ----
    def test_g4_boot_script_constraints(self) -> None:
        src = (repo_root() / "infra/g4/solo_ppo_boot.py").read_text(encoding="utf-8")
        self.assertNotIn('"stop"', src, "g4_stage_c_boot.py must NEVER call colab stop!")
        self.assertNotIn("'stop'", src, "g4_stage_c_boot.py must NEVER call colab stop!")
        self.assertIn('"--cu-floor", "1050.0"', src)
        self.assertIn("g4_phase1_guard.py", src)
        self.assertIn('assert gpu_order == ("G4",)', src)
        self.assertIn("--mcnemar-alpha 0.05", src)
        self.assertIn("sps < 300.0", src)
        self.assertIn("WARN_LT800", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
