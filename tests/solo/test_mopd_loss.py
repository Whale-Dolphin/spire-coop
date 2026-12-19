"""Unit tests for MOPD grouped JSD loss, SHOP CARD_REMOVAL logsumexp aggregation,
within-group invariance, gradient correctness, OOC/Combat weighting, and schedule/flags.
"""
from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from spire_coop.solo.distill.loss import (
    EXPECTED_TEACHER_FLAGS,
    build_action_groups,
    compute_grouped_jsd_loss,
    is_synthetic_potion_swap,
    p_student_schedule,
    pack_group_tensors,
    project_teacher_probs_to_groups,
    weighted_batch_loss,
)


def _reference_jsd_np(p_t: np.ndarray, p_s: np.ndarray, beta: float = 0.5) -> float:
    p_t = np.asarray(p_t, dtype=np.float64)
    p_s = np.asarray(p_s, dtype=np.float64)
    p_t = p_t / p_t.sum()
    p_s = p_s / p_s.sum()
    m = beta * p_t + (1.0 - beta) * p_s
    kl_t = sum(float(pt * math.log(pt / mi)) for pt, mi in zip(p_t, m) if pt > 0)
    kl_s = sum(float(ps * math.log(ps / mi)) for ps, mi in zip(p_s, m) if ps > 0)
    return beta * kl_t + (1.0 - beta) * kl_s


class TestMopdLoss(unittest.TestCase):
    def test_one_to_one_matches_exact_jsd(self) -> None:
        torch.manual_seed(0)
        # Batch of 2 normal 1-to-1 decisions with different class counts (3 and 5) padded to 5 with -inf
        logits = torch.tensor(
            [
                [1.2, -0.5, 0.3, float("-inf"), float("-inf")],
                [-0.2, 2.1, 0.0, -1.3, 0.7],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        logp = F.log_softmax(logits, dim=-1)
        gids0, ush0 = build_action_groups([0, 2, 4])
        gids1, ush1 = build_action_groups([0, 1, 2, 3, 4])
        p_t0, sup0 = project_teacher_probs_to_groups(np.array([0.8, -1e9, 1.5, -1e9, -0.2]), ush0)
        p_t1, sup1 = project_teacher_probs_to_groups(np.array([0.1, 1.9, -0.3, 0.4, 0.2]), ush1)
        self.assertAlmostEqual(sup0, 1.0, places=5)
        self.assertAlmostEqual(sup1, 1.0, places=5)

        gids_t, tp_t, gvalid_t = pack_group_tensors([gids0, gids1], [p_t0, p_t1], max_classes=5, device="cpu")
        jsd, rkl, fkl, log_ps_grp = compute_grouped_jsd_loss(logits, logp, gids_t, tp_t, gvalid_t, jsd_beta=0.5)

        p_s0 = torch.softmax(logits[0, :3], dim=-1).detach().numpy()
        p_s1 = torch.softmax(logits[1, :5], dim=-1).detach().numpy()
        self.assertAlmostEqual(float(jsd[0].item()), _reference_jsd_np(p_t0, p_s0), places=5)
        self.assertAlmostEqual(float(jsd[1].item()), _reference_jsd_np(p_t1, p_s1), places=5)

        # Verify backward produces zero NaNs even with -inf padded logits
        jsd.sum().backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad[:, :3]).all())
        self.assertEqual(float(logits.grad[0, 3].item()), 0.0)
        self.assertEqual(float(logits.grad[0, 4].item()), 0.0)

    def test_shop_card_removal_many_to_one_zero_loss_and_within_group_invariance(self) -> None:
        """Simulate Kind.SHOP: 3 normal shop items (sh 0,1,2) + CARD_REMOVAL (sh 3) expanded to 4 deck slots."""
        # Student classes: [buy_card0 (sh=0), buy_relic0 (sh=1), leave (sh=2), remove_d0..d3 (all sh=3)]
        class_to_sh = [0, 1, 2, 3, 3, 3, 3]
        gids, uniq_sh = build_action_groups(class_to_sh)
        self.assertEqual(uniq_sh, [0, 1, 2, 3])
        self.assertEqual(gids.tolist(), [0, 1, 2, 3, 3, 3, 3])

        # Teacher distribution in SpireHost action space: 10% buy_card, 10% buy_relic, 20% leave, 60% CARD_REMOVAL
        p_t_sh = np.array([0.10, 0.10, 0.20, 0.60], dtype=np.float32)

        # Case A: Student puts 60% total on CARD_REMOVAL, split unevenly across deck slots [0.05, 0.40, 0.10, 0.05]
        p_s_classes = torch.tensor([[0.10, 0.10, 0.20, 0.05, 0.40, 0.10, 0.05]], dtype=torch.float32)
        logits_a = torch.log(p_s_classes).clone().detach().requires_grad_(True)
        logp_a = F.log_softmax(logits_a, dim=-1)
        gids_t, tp_t, gvalid_t = pack_group_tensors([gids], [p_t_sh], max_classes=7, device="cpu")
        jsd_a, _, _, log_ps_grp_a = compute_grouped_jsd_loss(logits_a, logp_a, gids_t, tp_t, gvalid_t, jsd_beta=0.5)

        # Aggregated probability of CARD_REMOVAL must equal 0.60 and JSD must be 0.0!
        self.assertAlmostEqual(float(torch.exp(log_ps_grp_a[0, 3]).item()), 0.60, places=5)
        self.assertLess(float(jsd_a[0].item()), 1e-6)

        # Case B: Student puts only 15% total on CARD_REMOVAL (split unequally across 4 deck slots),
        # while Teacher wants 80% on CARD_REMOVAL.
        logits_b = torch.tensor([[0.5, 0.2, 0.8, -1.0, 0.4, -0.3, 0.1]], dtype=torch.float32, requires_grad=True)
        logp_b = F.log_softmax(logits_b, dim=-1)
        p_t_b = np.array([0.05, 0.05, 0.10, 0.80], dtype=np.float32)
        gids_t, tp_t, gvalid_t = pack_group_tensors([gids], [p_t_b], max_classes=7, device="cpu")
        jsd_b, _, _, log_ps_grp_b = compute_grouped_jsd_loss(logits_b, logp_b, gids_t, tp_t, gvalid_t, jsd_beta=0.5)

        # Compare against analytical JSD of aggregated probs
        p_s_b = torch.softmax(logits_b[0], dim=-1).detach().numpy()
        p_s_b_grp = np.array([p_s_b[0], p_s_b[1], p_s_b[2], p_s_b[3:].sum()])
        self.assertAlmostEqual(float(jsd_b[0].item()), _reference_jsd_np(p_t_b, p_s_b_grp), places=5)

        # Crucial gradient property:
        #   dL/dz_c for c in CARD_REMOVAL group must be strictly proportional to p_s(c | CARD_REMOVAL)!
        #   Equivalently: grad(z_c) / p_s(c) is IDENTICAL for all c in the CARD_REMOVAL group,
        #   meaning a gradient step increases total CARD_REMOVAL mass without biasing one deck slot over another
        #   when scaled by conditional probabilities (and any tangent vector keeping logsumexp constant has 0 directional derivative)!
        jsd_b.backward()
        assert logits_b.grad is not None
        g = logits_b.grad[0].detach().numpy()
        ratios = [g[c] / p_s_b[c] for c in (3, 4, 5, 6)]
        for r in ratios[1:]:
            self.assertAlmostEqual(r, ratios[0], places=5)
        # All CARD_REMOVAL logits should have negative gradient (pushing logits UP since teacher wants 0.80 > student)
        for c in (3, 4, 5, 6):
            self.assertLess(g[c], 0.0)

        # Directional derivative along any perturbation delta in CARD_REMOVAL that preserves sum_c exp(z_c):
        # sum_{c in rem} p_s(c) * delta_c == 0 => g . delta == 0!
        delta = np.zeros(7, dtype=np.float64)
        delta[3] = 1.0 / p_s_b[3]
        delta[4] = -1.0 / p_s_b[4]
        self.assertAlmostEqual(float(np.dot(g, delta)), 0.0, places=5)

    def test_autograd_finite_difference_mixed_batch(self) -> None:
        """Verify exact analytical gradient via finite differences on mixed 1-to-1 + SHOP batch."""
        torch.manual_seed(42)
        gids0, _ = build_action_groups([0, 1, 2, 3, 3, 3])  # SHOP many-to-one (6 classes -> 4 groups)
        gids1, _ = build_action_groups([0, 1, 2, 3])        # Combat 1-to-1 (4 classes -> 4 groups)
        p_t0 = np.array([0.15, 0.10, 0.25, 0.50], dtype=np.float32)
        p_t1 = np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float32)
        gids_t, tp_t, gvalid_t = pack_group_tensors([gids0, gids1], [p_t0, p_t1], max_classes=6, device="cpu")

        raw = torch.randn(2, 6, dtype=torch.float32)
        raw[1, 4:] = float("-inf")
        x = raw.clone().detach().requires_grad_(True)
        jsd, _, _, _ = compute_grouped_jsd_loss(x, F.log_softmax(x, dim=-1), gids_t, tp_t, gvalid_t)
        jsd.sum().backward()
        assert x.grad is not None
        analytic = x.grad.detach().clone()

        eps = 1e-3
        for b in range(2):
            for c in range(6):
                if not math.isfinite(float(raw[b, c].item())):
                    self.assertEqual(float(analytic[b, c].item()), 0.0)
                    continue
                xp = raw.clone(); xp[b, c] += eps
                xm = raw.clone(); xm[b, c] -= eps
                lp = compute_grouped_jsd_loss(xp, F.log_softmax(xp, dim=-1), gids_t, tp_t, gvalid_t)[0].sum().item()
                lm = compute_grouped_jsd_loss(xm, F.log_softmax(xm, dim=-1), gids_t, tp_t, gvalid_t)[0].sum().item()
                fd = (lp - lm) / (2.0 * eps)
                self.assertAlmostEqual(float(analytic[b, c].item()), fd, places=3)

    def test_weighting_and_synthetic_potion_swap_exclusion(self) -> None:
        self.assertTrue(is_synthetic_potion_swap([-2, 0, 1]))
        self.assertFalse(is_synthetic_potion_swap([0, 1, 2]))
        with self.assertRaises(ValueError):
            build_action_groups([-2, 0, 1])

        jsd = torch.tensor([0.20, 0.40, 0.99], dtype=torch.float32)
        is_ooc = torch.tensor([False, True, True], dtype=torch.bool)
        valid = torch.tensor([True, True, False], dtype=torch.bool)  # row 2 excluded (e.g. synthetic swap)
        loss, wsum = weighted_batch_loss(jsd, is_ooc, valid, combat_weight=1.0, ooc_weight=3.0)
        # (1.0 * 0.20 + 3.0 * 0.40) / (1.0 + 3.0) = 1.40 / 4.0 = 0.35
        self.assertAlmostEqual(float(wsum.item()), 4.0, places=5)
        self.assertAlmostEqual(float(loss.item()), 0.35, places=5)

    def test_p_student_schedule_and_flags(self) -> None:
        self.assertAlmostEqual(p_student_schedule(0), 0.50)
        self.assertAlmostEqual(p_student_schedule(2_000_000), 0.50)
        self.assertAlmostEqual(p_student_schedule(4_000_000), 0.75)
        self.assertAlmostEqual(p_student_schedule(6_000_000), 1.00)
        self.assertAlmostEqual(p_student_schedule(10_000_000), 1.00)
        self.assertEqual(EXPECTED_TEACHER_FLAGS["SILENT"], 795)
        self.assertEqual(EXPECTED_TEACHER_FLAGS["DEFECT"], 6939)
        for ch in ("IRONCLAD", "REGENT", "NECROBINDER", "FOOL"):
            self.assertEqual(EXPECTED_TEACHER_FLAGS[ch], 15131)


if __name__ == "__main__":
    unittest.main(verbosity=2)
