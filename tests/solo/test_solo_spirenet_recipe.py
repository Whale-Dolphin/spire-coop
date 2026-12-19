#!/usr/bin/env python3
"""Unit tests for the SpireNet PPO recipe ported to solo RL fine-tuning (`mopd_sh/rl_finetune/`):

  1. Reward shaping + linear fade (`shaping_fade_updates` -> `shaping_end_scale=0.25`) +
     decoupled `reward_gamma=0.9998` vs `gae_gamma=1.0`.
  2. `macro_micro` GAE (`lam=0.99`), combat vs OOC separation, and cross-segment stitching.
  3. HL-Gauss 51-bin distributional value head (`[-0.5, 2.5], sigma=0.05`), zero-init (`V_0 ≈ 0`),
     exact scalar-to-HL-Gauss migration, packed-vs-dense parity, and optional scalar `ValueNorm`.
  4. `exploration_by_kind` (strategic kinds only) + `combat_temperature` + stored per-step `beh_temp`
     exact learner correction + KL-subspace-safe entropy (0 grad on exempt actions).
  5. High-confidence decision subsampling (`confident_tau` / `confident_keep`), strategic exemption,
     and unbiased Horvitz-Thompson IPW weight correction (Monte-Carlo unbiasedness verification).
  6. Hard-case `seed_replay` (`SoloLossSeedPool`), airtight exclusion of `blind1000`/`dev1000`/
     `picks_6x1000` panels + `[3_000_000, 4_000_000)` band, max_replays & age expiry.
  7. Top-K critic unfreezing (`top_k_split` & `decoupled`), zero policy interference in C0/C1,
     checkpoint `strict=True` compatibility with `SpireToE2EStudent`, and all CLI ablation flags.
"""
from __future__ import annotations

from spire_coop.config import default_coop_panels_dir, default_spirenet_panels_dir, default_vocab_path
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

from spire.actor import seed_to_wire, wire_to_seed
from spire.distributions import choice_uniform_probs, exploration_table
from spire.proto import Result
from spire.rewards import Facts, RewardConfig, RoomIds
from spire.rollout import EpisodeMeta, Segment, SegmentEnd
from spire.schema import Kind, MsgType
from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab

from spire_coop.models.packed import precompute_packed_meta
from spire_coop.solo.rl.ppo_math import (
    DEFAULT_COMBAT_TEMPERATURE,
    DEFAULT_EXPLORATION_BY_KIND,
    DEFAULT_HLGAUSS_BINS,
    DEFAULT_HLGAUSS_SIGMA,
    DEFAULT_HLGAUSS_VMAX,
    DEFAULT_HLGAUSS_VMIN,
    STRATEGIC_KINDS,
    ValueNorm,
    behavior_log_probs,
    compute_hlgauss_value_loss,
    compute_ppo_clip_loss,
    compute_subspace_entropy,
    parse_kind_list,
    parse_kind_pairs,
    sample_behavior_actions,
    shaping_scale_at,
    subsample_confident_rows,
)
from spire_coop.solo.rl.rollout_buffer import PPORolloutBuffer, PendingStep, compute_stitched_macro_micro_gae
from spire_coop.solo.rl.worker_pool import (
    FORBIDDEN_SEED_HI,
    FORBIDDEN_SEED_LO,
    SoloLossSeedPool,
    is_seed_allowed,
    load_all_excluded_seeds,
)
from spire_coop.models.solo_student import SpireToE2EStudent, StudentConfig, make_student_tokenizer_config
from spire_coop.solo.rl.student_wrapper import StudentRLWrapper, load_rl_student_from_ckpt, save_rl_ema_ckpt
from spire_coop.solo.rl.trainer import build_arg_parser


def _make_tiny_student_and_tok() -> tuple[SpireToE2EStudent, Tokenizer, Vocab]:
    vocab_dir = default_vocab_path().parent
    vocab = Vocab.load(str(vocab_dir / "vocab.json"))
    catalog = Catalog.load(str(vocab_dir / "catalog.json"), vocab)
    tok = Tokenizer(vocab, make_student_tokenizer_config())
    cfg = StudentConfig(
        dim=64,
        n_layers=3,
        n_heads=4,
        ffn=128,
        head_hidden=32,
        value_layers=1,
        d_id=64,
        d_static=32,
        promote_powers=True,
        use_clean_mech=True,
        use_structured_obs=True,
        use_public_inputs_v2=True,
    )
    net = SpireToE2EStudent(tok.layout, catalog, cfg)
    return net, tok, vocab


def _make_synthetic_samples(tok: Tokenizer, n: int = 4) -> list:
    from spire.synth import FakeHost

    rng = np.random.default_rng(12345)
    samples = []
    # Generate valid synthetic OBS frames from SpireNet's FakeHost
    host = FakeHost(tok.vocab, seed=42)
    f = host.reset(seed=1001, characters=(2,), ascension=10, flags=15131)
    for _ in range(n * 4):
        if len(samples) >= n:
            break
        if f.is_obs and int(f.n_actions) >= 2:
            samples.append(tok.encode(f))
            act = int(rng.integers(0, int(f.n_actions)))
            f = host.step(act)
        elif f.is_obs:
            f = host.step(0)
        else:
            f = host.reset(seed=int(rng.integers(1002, 9999)), characters=(2,), ascension=10, flags=15131)
    assert len(samples) == n, f"Expected {n} synthetic samples, got {len(samples)}"
    return samples


class TestSoloSpireNetRecipe(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(7)

    # ---- Item 1: Reward shaping, linear fade, and reward_gamma vs gae_gamma split ----
    def test_shaping_fade_and_reward_gae_gamma_split(self) -> None:
        self.assertAlmostEqual(shaping_scale_at(0, fade_updates=4000, end_scale=0.25), 1.0, places=6)
        self.assertAlmostEqual(shaping_scale_at(2000, fade_updates=4000, end_scale=0.25), 0.625, places=6)
        self.assertAlmostEqual(shaping_scale_at(4000, fade_updates=4000, end_scale=0.25), 0.25, places=6)
        self.assertAlmostEqual(shaping_scale_at(8000, fade_updates=4000, end_scale=0.25), 0.25, places=6)
        self.assertAlmostEqual(shaping_scale_at(2000, fade_updates=0, end_scale=0.25), 1.0, places=6)

        rooms = RoomIds(elite=2, boss=3)
        buf = PPORolloutBuffer(
            rooms,
            gamma=1.0,            # GAE gamma = 1.0
            reward_gamma=0.9998,  # Reward HP potential discount = 0.9998
            gae_lambda=0.99,
            gae_mode="standard",
            stitch_segments=False,
        )
        self.assertAlmostEqual(buf.reward_cfg.gamma, 0.9998, places=7)
        self.assertAlmostEqual(buf.gae_cfg.gamma, 1.0, places=7)

        def _f(floor: int, hp: float, in_c: bool, elites: int = 0, bosses: int = 0,
               msg: int = int(MsgType.OBS), res: int = 0) -> Facts:
            return Facts(msg, res, int(Kind.COMBAT if in_c else Kind.MAP), floor, 1, in_c, hp, 3, False, elites, bosses, 0)

        # Transition 0: floor 1->2 (+0.01), elite 0->1 (+0.02), hp 1.0 -> 0.8 (0.9998*0.08 - 0.1)
        # Transition 1: floor 2->3 (+0.01), boss 0->1 (+0.10), WIN (+1.0), hp 0.8 -> term 0 (-0.08)
        buf.record_step((0, 0), 1, PendingStep(None, "SILENT", True, 3, 0, -1.0, 0.2, 0.0, None, 0.0, 0.5, _f(1, 1.0, True, 0, 0)))  # type: ignore[arg-type]
        buf.record_step((0, 0), 1, PendingStep(None, "SILENT", True, 3, 1, -1.0, 0.5, 0.0, None, 0.0, 0.5, _f(2, 0.8, True, 1, 0)))  # type: ignore[arg-type]
        term = _f(3, 0.0, False, 1, 1, msg=int(MsgType.TERMINAL), res=int(Result.WIN))
        fin = buf.finish_episode((0, 0), 1, term, prog_scale=0.25, mode="c1")
        self.assertEqual(len(fin), 2)

        r0 = 0.25 * (0.01 + 0.02) + (0.9998 * 0.1 * 0.8 - 0.1 * 1.0)
        r1 = 1.0 + 0.25 * (0.01 + 0.10) + (0.0 - 0.1 * 0.8)
        # With GAE gamma = 1.0, lam = 0.99:
        d1 = r1 + 1.0 * 0.0 - 0.5
        d0 = r0 + 1.0 * 0.5 - 0.2
        exp_a1 = d1
        exp_a0 = d0 + 1.0 * 0.99 * d1
        self.assertAlmostEqual(fin[1].advantage, exp_a1, places=5)
        self.assertAlmostEqual(fin[0].advantage, exp_a0, places=5)

    # ---- Item 2: macro_micro GAE & cross-segment stitching ----
    def test_macro_micro_gae_and_segment_stitching(self) -> None:
        # Episode layout: [0: OOC, 1: Combat0, 2: Combat0, 3: OOC, 4: Combat1, 5: Combat1, 6: OOC] -> TERMINAL
        r = np.array([0.01, 0.0, 0.02, 0.01, 0.0, 0.10, 1.0], dtype=np.float32)
        v = np.array([0.30, 0.35, 0.40, 0.50, 0.55, 0.65, 0.80], dtype=np.float32)
        cid = np.array([-1, 0, 0, -1, 1, 1, -1], dtype=np.int32)
        meta = EpisodeMeta(env_id=1, episode_uid=7, characters=(2,), ascension=10)

        def _mk_seg(lo: int, hi: int, end: SegmentEnd, boot: float) -> Segment:
            n = hi - lo
            return Segment(
                meta=meta,
                start=lo,
                samples=[],
                actions=np.zeros(n, dtype=np.int64),
                logp=np.zeros(n, dtype=np.float32),
                values=v[lo:hi].copy(),
                kinds=np.zeros(n, dtype=np.int8),
                n_legal=np.full(n, 2, dtype=np.int16),
                policy_version=np.zeros(n, dtype=np.int64),
                end=end,
                bootstrap_value=boot,
                rewards=r[lo:hi].copy(),
                combat_id=cid[lo:hi].copy(),
            )

        seg_full = [_mk_seg(0, 7, SegmentEnd.TERMINAL, 0.0)]
        adv_full, ret_full, joins_full = compute_stitched_macro_micro_gae(
            seg_full, gamma=1.0, lam_macro=0.99, lam_micro=0.99, stitch_segments=True
        )
        self.assertEqual(joins_full, 0)

        # Split right in the middle of Combat0 (cut after step 1) and inside Combat1 (cut after step 4)!
        segs_split = [
            _mk_seg(0, 2, SegmentEnd.CUT, float(v[2])),
            _mk_seg(2, 5, SegmentEnd.CUT, float(v[5])),
            _mk_seg(5, 7, SegmentEnd.TERMINAL, 0.0),
        ]
        adv_split, ret_split, joins_split = compute_stitched_macro_micro_gae(
            segs_split, gamma=1.0, lam_macro=0.99, lam_micro=0.99, stitch_segments=True
        )
        self.assertEqual(joins_split, 2)
        np.testing.assert_allclose(adv_split, adv_full, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ret_split, ret_full, rtol=1e-6, atol=1e-6)

        # Verify analytical macro/micro separation:
        # Combat0 ends at step 2 -> bootstraps v[3] (post-combat OOC), does NOT carry trace from step 3!
        d2 = float(r[2]) + 1.0 * float(v[3]) - float(v[2])
        d1 = float(r[1]) + 1.0 * float(v[2]) - float(v[1])
        self.assertAlmostEqual(float(adv_full[2]), d2, places=6)
        self.assertAlmostEqual(float(adv_full[1]), d1 + 0.99 * d2, places=6)
        # OOC step 6 (terminal): a6 = r[6] - v[6]
        a6 = float(r[6]) - float(v[6])
        self.assertAlmostEqual(float(adv_full[6]), a6, places=6)
        # OOC step 3 spans Combat1 (steps 4,5) -> option reward r[3]+r[4]+r[5], bootstraps v[6], trace 0.99*a6
        a3 = float(r[3] + r[4] + r[5]) + float(v[6]) - float(v[3]) + 0.99 * a6
        self.assertAlmostEqual(float(adv_full[3]), a3, places=5)
        # OOC step 0 spans Combat0 (steps 1,2) -> option reward r[0]+r[1]+r[2], bootstraps v[3], trace 0.99*a3
        a0 = float(r[0] + r[1] + r[2]) + float(v[3]) - float(v[0]) + 0.99 * a3
        self.assertAlmostEqual(float(adv_full[0]), a0, places=5)

    def test_buffer_macro_micro_and_cross_window_combat_continuity(self) -> None:
        rooms = RoomIds(elite=2, boss=3)
        buf = PPORolloutBuffer(
            rooms,
            gamma=1.0,
            reward_gamma=0.9998,
            gae_lambda=0.99,
            gae_mode="macro_micro",
            lam_macro=0.99,
            lam_micro=0.99,
            stitch_segments=True,
            segment_len=2,  # force multi-segment stitching inside buffer
        )

        def _f(floor: int, hp: float, in_c: bool, msg: int = int(MsgType.OBS), res: int = 0) -> Facts:
            return Facts(msg, res, int(Kind.COMBAT if in_c else Kind.MAP), floor, 1, in_c, hp, 3, False, 0, 0, 0)

        # Window 1: OOC(f1) -> Combat0(f2) -> window cut while still in Combat0(f2)
        buf.record_step((0, 0), 1, PendingStep(None, "SILENT", False, 3, 0, -1.0, 0.2, 0.0, None, 0.0, 0.5, _f(1, 1.0, False)))  # type: ignore[arg-type]
        buf.record_step((0, 0), 1, PendingStep(None, "SILENT", True, 3, 1, -1.0, 0.3, 0.0, None, 0.0, 0.5, _f(2, 1.0, True)))  # type: ignore[arg-type]
        f_next_cmb = _f(2, 0.9, True)
        fin1 = buf.finalize_ongoing_window({(0, 0): (1, f_next_cmb)}, {(0, 0): 0.35}, prog_scale=1.0, mode="c1")
        self.assertEqual(len(fin1), 2)
        self.assertEqual(fin1[0].combat_id, -1)
        self.assertEqual(fin1[1].combat_id, 0)

        # Window 2 continues SAME episode (ep_seq=1) in Combat0(f2) -> OOC(f3) -> Combat1(f3) -> WIN
        buf.record_step((0, 0), 1, PendingStep(None, "SILENT", True, 3, 0, -1.0, 0.35, 0.0, None, 0.0, 0.5, f_next_cmb))  # type: ignore[arg-type]
        buf.record_step((0, 0), 1, PendingStep(None, "SILENT", False, 3, 0, -1.0, 0.50, 0.0, None, 0.0, 0.5, _f(3, 0.9, False)))  # type: ignore[arg-type]
        buf.record_step((0, 0), 1, PendingStep(None, "SILENT", True, 3, 1, -1.0, 0.60, 0.0, None, 0.0, 0.5, _f(3, 0.9, True)))  # type: ignore[arg-type]
        fin2 = buf.finish_episode((0, 0), 1, _f(4, 0.0, False, msg=int(MsgType.TERMINAL), res=int(Result.WIN)), prog_scale=1.0, mode="c1")
        self.assertEqual(len(fin2), 3)
        # Combat ID continuity across window cut: still combat_id=0, then -1, then combat_id=1!
        self.assertEqual([x.combat_id for x in fin2], [0, -1, 1])
        self.assertGreaterEqual(buf.last_joined_cuts, 1)

    # ---- Item 3: HL-Gauss 51-bin, zero-init, scalar migration, ValueNorm, packed parity ----
    def test_hlgauss_zero_init_migration_loss_and_packed_parity(self) -> None:
        student, tok, _vocab = _make_tiny_student_and_tok()
        samples = _make_synthetic_samples(tok, n=4)
        sb = tok.collate(samples)
        _B, T = sb["tok_mask"].shape
        A = sb["act_mask"].shape[1]
        meta = precompute_packed_meta(
            samples, T, A, g_in_combat_slot=student._g_in_combat, promote_powers=student.cfg.promote_powers
        )

        # 3a) Zero-init HL-Gauss 51-bin gives V_0 ≈ 0.0 and finite non-zero gradients
        for cmode in ("top_k_split", "shared", "decoupled"):
            w = StudentRLWrapper(
                student,
                value_bins=DEFAULT_HLGAUSS_BINS,
                value_vmin=DEFAULT_HLGAUSS_VMIN,
                value_vmax=DEFAULT_HLGAUSS_VMAX,
                value_sigma=DEFAULT_HLGAUSS_SIGMA,
                critic_mode=cmode,
                critic_unfreeze_top_k=1,
                zero_init_value_head=True,
            )
            w.eval()
            out_p = w.forward_packed(sb, meta=meta)
            out_d = w.forward_dense(sb)
            assert out_p.value_logits is not None and out_d.value_logits is not None
            self.assertEqual(tuple(out_p.value_logits.shape), (4, 51))
            # Initial expected value ≈ 0.0 (zero inherited bias)
            self.assertLess(float(out_p.value.abs().max().item()), 1e-4)
            # Packed vs Dense exact parity
            fin = torch.isfinite(out_p.logits) & torch.isfinite(out_d.logits)
            self.assertLess(float((out_p.logits - out_d.logits).abs()[fin].max().item()), 1e-4)
            self.assertLess(float((out_p.value - out_d.value).abs().max().item()), 1e-4)
            self.assertLess(float((out_p.value_logits - out_d.value_logits).abs().max().item()), 1e-4)

        # 3b) Scalar -> HL-Gauss exponential-family migration matches scalar outputs within < 0.01
        with torch.no_grad():
            student.value.v_combat.weight.normal_(0.0, 0.05)
            student.value.v_combat.bias.fill_(0.85)
            student.value.v_run.weight.normal_(0.0, 0.05)
            student.value.v_run.bias.fill_(0.45)
        w_scalar = StudentRLWrapper(student, value_bins=0, critic_mode="shared")
        w_hl = StudentRLWrapper(student, value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05, critic_mode="shared")
        w_hl.migrate_scalar_to_hlgauss()
        w_scalar.eval()
        w_hl.eval()
        out_s = w_scalar.forward_packed(sb, meta=meta)
        out_h = w_hl.forward_packed(sb, meta=meta)
        self.assertLess(float((out_s.value - out_h.value).abs().max().item()), 0.015)

        # 3c) HL-Gauss loss decreases under optimizer step (both zero-init default and migrated) and respects weights
        for mdl, lr in ((w, 1e-3), (w_hl, 1e-4)):
            mdl.train()
            opt = torch.optim.AdamW(mdl.parameters(), lr=lr)
            rets = torch.tensor([0.2, 0.8, 1.1, -0.1], dtype=torch.float32)
            weights = torch.tensor([1.0, 5.0, 1.0, 5.0], dtype=torch.float32)
            out0 = mdl.forward_packed(sb, meta=meta)
            assert out0.value_logits is not None
            l0 = compute_hlgauss_value_loss(out0.value_logits, rets, mdl.val_edges, weights=weights)
            self.assertTrue(bool(torch.isfinite(l0).item()))
            opt.zero_grad()
            l0.backward()
            opt.step()
            out1 = mdl.forward_packed(sb, meta=meta)
            assert out1.value_logits is not None
            l1 = compute_hlgauss_value_loss(out1.value_logits, rets, mdl.val_edges, weights=weights)
            self.assertLess(float(l1.item()), float(l0.item()))

        # 3d) ValueNorm init_from_returns roundtrip
        vn = ValueNorm()
        arr = np.array([-0.1, 0.2, 0.9, 1.2, 1.3], dtype=np.float32)
        vn.init_from_returns(arr)
        t_in = torch.from_numpy(arr)
        t_norm = vn.normalize(t_in)
        self.assertAlmostEqual(float(t_norm.mean().item()), 0.0, places=4)
        self.assertAlmostEqual(float(t_norm.std(unbiased=False).item()), 1.0, places=3)
        torch.testing.assert_close(vn.denormalize(t_norm), t_in, atol=1e-5, rtol=1e-5)

    # ---- Item 4: exploration_by_kind + combat_temperature + exact learner correction + KL-subspace entropy ----
    def test_exploration_by_kind_combat_temp_and_exact_learner_ratio(self) -> None:
        exp_tbl = exploration_table(DEFAULT_EXPLORATION_BY_KIND)
        # Strategic kinds have eps > 0; combat & card_select & reward have eps == 0
        for k in STRATEGIC_KINDS:
            self.assertGreater(float(exp_tbl[k]), 0.0)
        for k in (int(Kind.COMBAT), int(Kind.CARD_SELECT), int(Kind.REWARD), int(Kind.TREASURE)):
            self.assertEqual(float(exp_tbl[k]), 0.0)

        # Build a mixed batch: row 0=COMBAT(in_combat=True), row 1=CARD_SELECT(in_combat=True),
        # row 2=CARD_REWARD(in_combat=False), row 3=SHOP(in_combat=False), row 4=MAP(in_combat=False)
        logits = torch.tensor(
            [
                [2.0, 0.5, -1.0, float("-inf")],
                [1.5, 1.2, 0.0, float("-inf")],
                [3.0, 0.2, -0.5, 0.1],
                [0.8, 0.7, 0.6, float("-inf")],
                [1.0, -0.2, float("-inf"), float("-inf")],
            ],
            dtype=torch.float32,
        )
        kinds = np.array([Kind.COMBAT, Kind.CARD_SELECT, Kind.CARD_REWARD, Kind.SHOP, Kind.MAP], dtype=np.int64)
        in_combat = np.array([True, True, False, False, False], dtype=np.bool_)

        # Sample with combat_temperature = 0.65
        beh = sample_behavior_actions(
            logits,
            kinds,
            in_combat,
            combat_temperature=0.65,
            exploration_tbl=exp_tbl,
        )
        np.testing.assert_allclose(beh.beh_temp.numpy(), [0.65, 0.65, 1.0, 1.0, 1.0], rtol=1e-6)

        # Learner recomputes log q using STORED beh_temp (even if learner's config T changed to 0.80!)
        logits_req = logits.clone().requires_grad_(True)
        eps_t = torch.as_tensor(exp_tbl[kinds], dtype=torch.float32)
        logp_beh_new = behavior_log_probs(logits_req, beh.beh_temp, eps_t)
        new_lp_act = logp_beh_new.gather(1, beh.actions.unsqueeze(1)).squeeze(1)

        # Exact ratio == 1.0 and approx_kl == 0.0 across ALL tempered & exploration-mixed rows!
        torch.testing.assert_close(new_lp_act, beh.old_logp, atol=1e-6, rtol=1e-6)
        ppo_out = compute_ppo_clip_loss(new_lp_act, beh.old_logp, torch.ones(5), clip_eps=0.2)
        self.assertAlmostEqual(float(ppo_out.ratio_mean.item()), 1.0, places=6)
        self.assertAlmostEqual(float(ppo_out.approx_kl.item()), 0.0, places=6)

        # Gradients wrt logits must be finite for BOTH eps=0 (combat) and eps>0 (strategic)
        new_lp_act.sum().backward()
        assert logits_req.grad is not None
        legal = torch.isfinite(logits)
        self.assertTrue(bool(torch.isfinite(logits_req.grad[legal]).all().item()))
        self.assertTrue(bool((logits_req.grad[~legal] == 0.0).all().item()))

    def test_subspace_entropy_zero_grad_on_kl_exempt_actions(self) -> None:
        # 3 legal actions; action 2 is exempt from KL anchor -> must get EXACT 0.0 entropy gradient!
        z = torch.tensor([[1.2, 0.4, -0.8, -5.0]], dtype=torch.float32, requires_grad=True)
        legal = torch.tensor([[True, True, True, False]])
        kl_mask = torch.tensor([[True, True, False, False]])
        ent = compute_subspace_entropy(z, legal, kl_mask)
        self.assertGreater(float(ent.item()), 0.0)
        ent.backward()
        assert z.grad is not None
        self.assertAlmostEqual(float(z.grad[0, 2].item()), 0.0, places=8)
        self.assertAlmostEqual(float(z.grad[0, 3].item()), 0.0, places=8)
        self.assertNotEqual(float(z.grad[0, 0].item()), 0.0)

    # ---- Item 5: High-confidence subsampling + strategic exemption + unbiased IPW ----
    def test_confident_subsampling_exemption_and_unbiased_ipw(self) -> None:
        rng = np.random.default_rng(99)
        N = 400
        # 100 strategic rows (always high confidence 0.99 -> MUST ALL BE KEPT!)
        # 200 confident combat rows (beh_max_prob = 0.96 -> subsampled to 0.20, weight = 5.0)
        # 100 uncertain combat rows (beh_max_prob = 0.60 -> always kept, weight = 1.0)
        kinds = np.concatenate([
            np.tile(np.array(STRATEGIC_KINDS, dtype=np.int64), 20),
            np.full(200, int(Kind.COMBAT), dtype=np.int64),
            np.full(100, int(Kind.COMBAT), dtype=np.int64),
        ])
        maxp = np.concatenate([
            np.full(100, 0.99, dtype=np.float32),
            np.full(200, 0.96, dtype=np.float32),
            np.full(100, 0.60, dtype=np.float32),
        ])
        old_lp = np.log(maxp).astype(np.float32)
        losses = rng.uniform(0.1, 3.0, size=N).astype(np.float64)
        # Give confident combat rows systematically different loss so bias is immediately obvious without IPW!
        losses[100:300] += 5.0
        true_mean = float(losses.mean())

        # Single draw invariants
        res0 = subsample_confident_rows(
            kinds=kinds, old_logp=old_lp, beh_max_prob=maxp,
            confident_tau=0.90, confident_keep=0.20,
            exempt_kinds=STRATEGIC_KINDS, unbiased_mode="ipw_all",
            seed=7, update_idx=0,
        )
        # All 100 strategic rows and all 100 uncertain combat rows MUST be kept
        kept_set = set(res0.kept_indices.tolist())
        for i in range(100):
            self.assertIn(i, kept_set)
        for i in range(300, 400):
            self.assertIn(i, kept_set)
        self.assertEqual(res0.n_exempt, 100)
        self.assertEqual(res0.n_eligible, 200)
        # Determinism check (same seed + update_idx -> identical indices & weights)
        res0_dup = subsample_confident_rows(
            kinds=kinds, old_logp=old_lp, beh_max_prob=maxp,
            confident_tau=0.90, confident_keep=0.20,
            exempt_kinds=STRATEGIC_KINDS, unbiased_mode="ipw_all",
            seed=7, update_idx=0,
        )
        np.testing.assert_array_equal(res0.kept_indices, res0_dup.kept_indices)
        np.testing.assert_array_equal(res0.policy_weights, res0_dup.policy_weights)

        # Monte-Carlo Horvitz-Thompson unbiasedness check over 1500 draws:
        # E[sum_{i in S} w_i * loss_i] / N == true_mean (and ratio estimator ≈ true_mean)
        ht_ests = []
        unweighted_ests = []
        for u in range(1500):
            r = subsample_confident_rows(
                kinds=kinds, old_logp=old_lp, beh_max_prob=maxp,
                confident_tau=0.90, confident_keep=0.20,
                exempt_kinds=STRATEGIC_KINDS, unbiased_mode="ipw_all",
                seed=123, update_idx=u,
            )
            ht_ests.append(float((losses[r.kept_indices] * r.policy_weights).sum() / N))
            unweighted_ests.append(float(losses[r.kept_indices].mean()))
        self.assertAlmostEqual(float(np.mean(ht_ests)), true_mean, delta=0.05)
        # Unweighted mean is severely biased (> 1.0 off!)
        self.assertGreater(abs(float(np.mean(unweighted_ests)) - true_mean), 1.0)

    # ---- Item 6: Hard-case seed_replay + panel & 3000000 exclusion ----
    def test_hard_case_seed_replay_and_airtight_panel_exclusion(self) -> None:
        panel_dirs = [default_spirenet_panels_dir(), default_coop_panels_dir()]
        excl_ints, excl_strs = load_all_excluded_seeds(panel_dirs)
        # blind1000 (6x1000) + dev1000 (6x1000) + dread1000 (6x1000) + picks_6x1000 (6x1000) -> > 15,000 seeds
        self.assertGreater(len(excl_ints), 15_000)
        self.assertGreater(len(excl_strs), 15_000)

        # Spot-check real blind1000, dev1000, and picks_6x1000 seeds are all excluded
        sample_blind_seed = "9E0A8RU4J495"  # SILENT-a10-blind1000[0]
        sample_dev_seed = "P85S8TYPUQM6"    # SILENT-a10-dev1000[0]
        sample_picks_seed = "6WRFUN72CMQJ"  # picks_6x1000 IRONCLAD[0]
        for s in (sample_blind_seed, sample_dev_seed, sample_picks_seed):
            self.assertIn(s, excl_strs)
            self.assertIn(seed_to_wire(s), excl_ints)
            self.assertFalse(is_seed_allowed(seed_to_wire(s), excl_ints))

        # HardCaseConfig enforces p_hard < 1.0 (never starve fresh episodes)
        with self.assertRaises(AssertionError):
            SoloLossSeedPool(p_hard=1.0, excluded_ints=excl_ints, excluded_strs=excl_strs)

        pool = SoloLossSeedPool(
            p_hard=0.999999,
            pool_size=4,
            max_replays=2,
            max_age_updates=10,
            excluded_ints=excl_ints,
            excluded_strs=excl_strs,
            char_name="SILENT",
            char_id=2,
        )
        # Must block panel seeds & [3_000_000, 4_000_000) band & non-normal replays
        self.assertFalse(pool.add_lost_seed(seed_to_wire(sample_blind_seed), version=0, source="normal"))
        self.assertFalse(pool.add_lost_seed(seed_to_wire(sample_dev_seed), version=0, source="normal"))
        self.assertFalse(pool.add_lost_seed(seed_to_wire(sample_picks_seed), version=0, source="normal"))
        self.assertFalse(pool.add_lost_seed(FORBIDDEN_SEED_LO, version=0, source="normal"))
        self.assertFalse(pool.add_lost_seed(3_456_789, version=0, source="normal"))
        self.assertFalse(pool.add_lost_seed(FORBIDDEN_SEED_HI - 1, version=0, source="normal"))
        self.assertFalse(pool.add_lost_seed(42_000_001, version=0, source="hard_seed"))  # replay never re-enters!
        self.assertEqual(len(pool), 0)

        # Valid normal lost seed enters, replays max_replays=2 times, then evicts
        safe_seed = 42_000_007
        self.assertTrue(pool.is_allowed(safe_seed))
        self.assertTrue(pool.add_lost_seed(safe_seed, version=5, source="normal"))
        self.assertEqual(len(pool), 1)
        rng = np.random.default_rng(1)
        s1 = pool.sample_replay_seed(rng, current_version=6)
        self.assertEqual(s1, safe_seed)
        self.assertEqual(len(pool), 1)
        s2 = pool.sample_replay_seed(rng, current_version=7)
        self.assertEqual(s2, safe_seed)
        self.assertEqual(len(pool), 0)  # evicted after max_replays=2

        # Stale expiry check (max_age_updates=10)
        self.assertTrue(pool.add_lost_seed(42_000_019, version=10, source="normal"))
        self.assertIsNone(pool.sample_replay_seed(rng, current_version=25))
        self.assertEqual(len(pool), 0)

    # ---- Item 7: Top-K critic unfreezing, zero policy corruption, ckpt strict compat, CLI flags ----
    def test_top_k_critic_isolation_and_ckpt_compatibility(self) -> None:
        student, tok, _vocab = _make_tiny_student_and_tok()
        samples = _make_synthetic_samples(tok, n=4)
        sb = tok.collate(samples)
        _B, T = sb["tok_mask"].shape
        A = sb["act_mask"].shape[1]
        meta = precompute_packed_meta(
            samples, T, A, g_in_combat_slot=student._g_in_combat, promote_powers=student.cfg.promote_powers
        )

        w = StudentRLWrapper(
            student,
            value_bins=51,
            critic_mode="top_k_split",
            critic_unfreeze_top_k=1,
            zero_init_value_head=True,
        )
        # In C0: policy params MUST be completely frozen; critic_top_blocks + value + heads MUST train
        w.set_freeze_mode("c0_value_only")
        ps_c0 = w.param_groups_summary()
        self.assertEqual(ps_c0["policy_trainable"], 0)
        self.assertGreater(ps_c0["critic_backbone_trainable"], 0)
        self.assertGreater(ps_c0["critic_head_trainable"], 0)

        w.eval()
        logits_before = w.forward_packed(sb, meta=meta).logits.clone()
        opt_c0 = torch.optim.AdamW([p for p in w.parameters() if p.requires_grad], lr=1e-2)
        # Step 0: val_dist is zero-initialized, so val_dist gets non-zero grad while policy gets 0 grad
        w.train()
        out_c0 = w.forward_packed(sb, meta=meta, compute_policy=False, compute_value=True)
        assert out_c0.value_logits is not None
        loss_c0 = compute_hlgauss_value_loss(out_c0.value_logits, torch.tensor([0.5, 0.8, 0.1, 1.0]), w.val_edges)
        loss_c0.backward()
        pol_grads = [p.grad for n, p in w.student.named_parameters() if not n.startswith("value.") and p.grad is not None]
        self.assertEqual(len(pol_grads), 0)
        head_grad_norm = sum(
            float(p.grad.abs().sum().item())
            for h in (w.val_dist_combat, w.val_dist_run)
            if h is not None
            for p in h.parameters()
            if p.grad is not None
        )
        self.assertGreater(head_grad_norm, 0.0)
        opt_c0.step()

        # Step 1: once val_dist weights are non-zero, critic_top_blocks MUST receive non-zero grad
        # while policy STILL gets 0 grad and logits remain bit-for-bit identical!
        opt_c0.zero_grad(set_to_none=True)
        out_c0_s1 = w.forward_packed(sb, meta=meta, compute_policy=False, compute_value=True)
        assert out_c0_s1.value_logits is not None
        loss_c0_s1 = compute_hlgauss_value_loss(out_c0_s1.value_logits, torch.tensor([0.5, 0.8, 0.1, 1.0]), w.val_edges)
        loss_c0_s1.backward()
        pol_grads_s1 = [p.grad for n, p in w.student.named_parameters() if not n.startswith("value.") and p.grad is not None]
        self.assertEqual(len(pol_grads_s1), 0)
        cb_grad_norm = sum(float(p.grad.abs().sum().item()) for p in w.critic_top_blocks.parameters() if p.grad is not None)
        self.assertGreater(cb_grad_norm, 0.0)
        opt_c0.step()

        w.eval()
        logits_after = w.forward_packed(sb, meta=meta).logits
        torch.testing.assert_close(logits_after, logits_before, atol=0.0, rtol=0.0)

        # In C1: value loss backward MUST STILL produce 0 grad in student.blocks (isolated via top_k_split detach!)
        # while critic_top_blocks receives non-zero grad.
        w.set_freeze_mode("c1_full_ppo")
        w.zero_grad(set_to_none=True)
        w.train()
        out_c1 = w.forward_packed(sb, meta=meta, compute_policy=True, compute_value=True)
        assert out_c1.value_logits is not None
        vf = compute_hlgauss_value_loss(out_c1.value_logits, torch.tensor([0.5, 0.8, 0.1, 1.0]), w.val_edges)
        vf.backward()
        trunk_v_grads = [p.grad for p in w.student.blocks.parameters() if p.grad is not None]
        self.assertEqual(len(trunk_v_grads), 0)
        cb_c1_grad_norm = sum(float(p.grad.abs().sum().item()) for p in w.critic_top_blocks.parameters() if p.grad is not None)
        self.assertGreater(cb_c1_grad_norm, 0.0)

        # Save EMA ckpt -> must load strict=True into plain SpireToE2EStudent AND restore RL heads into new wrapper!
        with tempfile.TemporaryDirectory() as td:
            ck_p = Path(td) / "test_ema.pt"
            save_rl_ema_ckpt(ck_p, w, tok, {"phase": "c1", "step": 1}, bf16_weights=False)
            ck = torch.load(str(ck_p), map_location="cpu", weights_only=True)
            plain_student, _, _ = _make_tiny_student_and_tok()
            plain_student.load_state_dict(ck["state_dict"], strict=True)

            w2 = StudentRLWrapper(
                plain_student,
                value_bins=51,
                critic_mode="top_k_split",
                critic_unfreeze_top_k=1,
            )
            load_rl_student_from_ckpt(w2, ck_p)
            w.eval()
            w2.eval()
            o1 = w.forward_packed(sb, meta=meta)
            o2 = w2.forward_packed(sb, meta=meta)
            torch.testing.assert_close(o1.value, o2.value, atol=1e-6, rtol=1e-6)
            assert o1.value_logits is not None and o2.value_logits is not None
            torch.testing.assert_close(o1.value_logits, o2.value_logits, atol=1e-6, rtol=1e-6)

    def test_cli_defaults_and_ablation_switches(self) -> None:
        ap = build_arg_parser()
        # Default SpireNet recipe configuration
        a = ap.parse_args(["--out-dir", "/tmp/test_out"])
        self.assertAlmostEqual(a.reward_floor, 0.01)
        self.assertAlmostEqual(a.reward_elite, 0.02)
        self.assertAlmostEqual(a.reward_boss, 0.1)
        self.assertAlmostEqual(a.reward_win, 1.0)
        self.assertAlmostEqual(a.reward_death, -0.1)
        self.assertAlmostEqual(a.hp_coef, 0.1)
        self.assertAlmostEqual(a.reward_gamma, 0.9998)
        self.assertAlmostEqual(a.gae_gamma, 1.0)
        self.assertEqual(a.shaping_fade_updates, 4000)
        self.assertAlmostEqual(a.shaping_end_scale, 0.25)
        self.assertEqual(a.gae_mode, "macro_micro")
        self.assertAlmostEqual(a.gae_lambda, 0.99)
        self.assertEqual(a.value_bins, 51)
        self.assertAlmostEqual(a.value_vmin, -0.5)
        self.assertAlmostEqual(a.value_vmax, 2.5)
        self.assertAlmostEqual(a.value_sigma, 0.05)
        self.assertTrue(a.zero_init_value_head)
        self.assertAlmostEqual(a.combat_temperature, DEFAULT_COMBAT_TEMPERATURE)
        self.assertEqual(parse_kind_pairs(a.exploration_by_kind), DEFAULT_EXPLORATION_BY_KIND)
        self.assertAlmostEqual(a.confident_tau, 0.90)
        self.assertAlmostEqual(a.confident_keep, 0.20)
        self.assertEqual(parse_kind_list(a.confident_exempt_kinds), STRATEGIC_KINDS)
        self.assertEqual(a.confident_unbiased_mode, "ipw_all")
        self.assertEqual(a.hard_case_mode, "seed_replay")
        self.assertEqual(a.ppo_epochs, 1)
        self.assertEqual(a.minibatch_size, 8192)
        self.assertEqual(a.critic_mode, "top_k_split")
        self.assertEqual(a.critic_unfreeze_top_k, 1)
        self.assertFalse(a.compile)  # default OFF
        self.assertTrue(a.entropy_kl_subspace_only)

        # Ablation switches: disable every single feature independently via CLI!
        b = ap.parse_args([
            "--out-dir", "/tmp/test_ablate",
            "--shaping-fade-updates", "0",
            "--gae-mode", "standard",
            "--gae-gamma", "0.9998",
            "--no-stitch-segments",
            "--value-bins", "0",
            "--value-norm",
            "--no-zero-init-value-head",
            "--combat-temperature", "1.0",
            "--exploration-by-kind", "none",
            "--confident-keep", "1.0",
            "--hard-case-mode", "off",
            "--ppo-epochs", "2",
            "--minibatch-size", "4096",
            "--critic-mode", "shared",
            "--compile",
            "--no-teacher-kl",
            "--no-entropy-kl-subspace-only",
        ])
        self.assertEqual(b.shaping_fade_updates, 0)
        self.assertEqual(b.gae_mode, "standard")
        self.assertTrue(b.no_stitch_segments)
        self.assertEqual(b.value_bins, 0)
        self.assertTrue(b.value_norm)
        self.assertFalse(b.zero_init_value_head)
        self.assertAlmostEqual(b.combat_temperature, 1.0)
        self.assertEqual(parse_kind_pairs(b.exploration_by_kind), ())
        self.assertAlmostEqual(b.confident_keep, 1.0)
        self.assertEqual(b.hard_case_mode, "off")
        self.assertEqual(b.ppo_epochs, 2)
        self.assertEqual(b.minibatch_size, 4096)
        self.assertEqual(b.critic_mode, "shared")
        self.assertTrue(b.compile)
        self.assertTrue(b.no_teacher_kl)
        self.assertFalse(b.entropy_kl_subspace_only)


if __name__ == "__main__":
    unittest.main(verbosity=2)
