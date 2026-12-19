#!/usr/bin/env python3
"""Unit, M1 Bit-Exact Regression, and Real SpireHost 2/4-Seat Smoke Tests for M2 Part C.

Covers:
  1. WAIT action switch (`enable_wait` default False, `wait_logit_bias=-2.0` when enabled,
     WAIT never enters CycleBan, anti-deadlock preserved).
  2. Per-seat CycleBan (independent per-seat `spire.cycle.CycleBan`, `build_mp_legal_mask`,
     fallback safety, WAIT never masked).
  3. Unified Auxiliary AI Error Mixture (single source of truth in rollout layer,
     `HelperAiConfig.enabled` default False in `mp_env.py`, double-helper guard,
     default OFF, 40/30/15/15 design ratios + custom configurable ratios).
  4. Disk-backed BF16 Old Checkpoint Pool (`OldCkptPool`: `OldCkptPoolProtocol` parity,
     bf16 storage & batched inference, disk save/evict/resume, zero GPU fp32 deep copy,
     both `keep_on_device=True` and `keep_on_device=False`).
  5. M1 Default Behavior Bit-Exact Regression (fixed-seed SHA256 exact match against
     pre-change M1 baselines for both `collect_mp_rollouts` and real SpireHost `MpEnvPool`).
  6. Real C# SpireHost 2-seat and 4-seat smoke tests with `OMP_NUM_THREADS=1` and <= 4 processes.
"""
from __future__ import annotations

from spire_coop.config import default_vocab_path
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["DOTNET_PROCESSOR_COUNT"] = "1"

import numpy as np
import torch

from spire.cycle import CycleBan
from spire.schema import G, Kind, Table
from spire.tokenize import CYCLE_BAN_SLOTS, Tokenizer
from spire.vocab import Catalog, Vocab

from spire_coop.models.solo_student import SpireToE2EStudent, StudentConfig, make_student_tokenizer_config
from spire_coop.multiplayer.env.mp_env import HelperAiConfig, MpEnvConfig, MultiplayerEnv
from spire_coop.multiplayer.env.env_adapter import (
    AUX_CURRENT,
    AUX_EPS_RANDOM,
    AUX_OLD_CKPT,
    AUX_SUBOPTIMAL,
    AuxScheduleConfig,
    CLEAN_AUX_CFG,
    MultiplayerEnvAdapter,
    SyntheticMpEnv,
    sample_episode_roles,
)
from spire_coop.multiplayer.distill.env_pool import MpEnvPool, MpPoolConfig
from spire_coop.multiplayer.distill.rollout import (
    DEFAULT_M2_AUX_CFG,
    OldCkptPool,
    apply_external_cycle_ban,
    apply_wait_logit_bias,
    assert_no_double_helper,
    build_mp_legal_mask,
    collect_mp_rollouts,
    is_clean_aux_cfg,
    make_aux_schedule_config,
)
from spire_coop.models.mp_student import (
    COMM_MODE_ON,
    COMM_MODE_SOLO,
    CentralizedTeamCritic,
    CommPrivateOption,
    MultiSeatConfig,
    MultiSeatSpireStudent,
    SingleSeatExtras,
    collate_mp_extras,
)
from spire_coop.multiplayer.distill.trainer import SyntheticTeacherBank

VOCAB_DIR = default_vocab_path().parent
HOST_CMD_MAC = os.environ.get("SPIRE_HOST_CMD", "")

# Golden SHA256 digests captured BEFORE any M2 Part C changes on fixed seeds:
M1_ROLLOUT_PRE_EDIT_SHA256 = "4d1697681123c9fe69eaa0a0973deea0c8e9f8df74931f9d9c515ee8ae819096"
M1_POOL_PRE_EDIT_SHA256 = "1f35f9df21c51931b4ec40ccb925a57ad053398ad77a0e37b1927aac1afe5920"


def _tiny_cfg(*, full_modules: bool = False) -> StudentConfig:
    return StudentConfig(
        dim=64,
        n_layers=2,
        n_heads=4,
        ffn=128,
        head_hidden=64,
        value_layers=1,
        d_id=64,
        d_static=32,
        promote_powers=True,
        use_clean_mech=full_modules,
        use_structured_obs=full_modules,
        use_public_inputs_v2=full_modules,
    )


def _make_student(
    tok: Tokenizer,
    catalog: Catalog,
    *,
    seed: int = 101,
    use_wait_action: bool = True,
    full_modules: bool = False,
) -> MultiSeatSpireStudent:
    torch.manual_seed(seed)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=full_modules))
    return MultiSeatSpireStudent.from_solo_student(
        base, tok.layout, MultiSeatConfig(use_wait_action=use_wait_action)
    ).eval()


def _get_ooc_menu_frame(vocab: Vocab):
    """Step SyntheticMpEnv by playing attack cards until an OOC menu frame (CARD_REWARD/MAP/EVENT) appears."""
    from spire.schema import ActionCol, Verb

    env = SyntheticMpEnv(vocab, max_steps=30, include_ooc_votes=True)
    c2 = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    obs = env.reset(seed=99, characters=c2)
    for _ in range(30):
        if obs is None:
            break
        if int(obs.team_frame.gvals[G.IN_COMBAT]) == 0 and int(obs.team_frame.n_actions) >= 2:
            return obs.team_frame
        legal = np.flatnonzero(obs.seat_action_mask)
        acts = obs.team_frame.table(Table.ACTIONS)
        # Prefer PLAY_CARD so enemy HP drops quickly to reach CARD_REWARD
        play_cards = [int(a) for a in legal if int(acts[a, ActionCol.VERB]) == int(Verb.PLAY_CARD)]
        act = play_cards[0] if play_cards else int(legal[0])
        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break
    raise AssertionError("Expected an OOC menu frame from SyntheticMpEnv")


# --------------------------------------------------------------------------- 1. WAIT Switch & Bias & CycleBan Isolation


def test_wait_switch_bias_and_cycleban_isolation(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    # 1a. Defaults are False in both MpPoolConfig and collect_mp_rollouts
    default_pool_cfg = MpPoolConfig(host_cmd=HOST_CMD_MAC, vocab_dir=VOCAB_DIR)
    assert default_pool_cfg.enable_wait is False
    assert default_pool_cfg.wait_logit_bias == -2.0
    assert is_clean_aux_cfg(default_pool_cfg.aux_cfg) is True

    student = _make_student(tok, catalog, seed=11, use_wait_action=True)
    assert float(student.wait_logit_bias.item()) == 0.0
    env = SyntheticMpEnv(vocab, max_steps=10, include_ooc_votes=True)

    # Default collect_mp_rollouts => enable_wait=False, wait_logit_bias untouched (still 0.0!)
    rb_off = collect_mp_rollouts(env, student, tok, n_episodes=3, n_seats_choices=(2, 3), seed=21)
    assert float(student.wait_logit_bias.item()) == 0.0, "wait_logit_bias must stay 0.0 when enable_wait=False"
    assert all(s.seat_extras.wait_legal is None for s in rb_off.steps)
    assert sum(e.n_wait_actions for e in rb_off.episodes) == 0

    # 1b. Enabling WAIT initializes wait_logit_bias=-2.0 and preserves trained non-zero values
    rb_on = collect_mp_rollouts(
        env, student, tok, n_episodes=4, n_seats_choices=(2, 3), enable_wait=True, seed=22
    )
    assert abs(float(student.wait_logit_bias.item()) - (-2.0)) < 1e-6
    assert any(s.seat_extras.wait_legal is True for s in rb_on.steps)

    # Trained non-zero bias must be preserved by only_if_zero=True
    with torch.no_grad():
        student.wait_logit_bias.fill_(-0.75)
    assert apply_wait_logit_bias(student, -2.0, only_if_zero=True) is False
    assert abs(float(student.wait_logit_bias.item()) - (-0.75)) < 1e-6
    assert apply_wait_logit_bias(student, -2.0, only_if_zero=False) is True
    assert abs(float(student.wait_logit_bias.item()) - (-2.0)) < 1e-6

    # Verify strongly positive bias produces WAIT actions & never crashes CycleBan
    with torch.no_grad():
        student.wait_logit_bias.fill_(12.0)
    rb_wait_heavy = collect_mp_rollouts(
        env,
        student,
        tok,
        n_episodes=3,
        n_seats_choices=(2, 3),
        enable_wait=True,
        wait_logit_bias=-2.0,  # only_if_zero=True preserves +12.0
        use_cycle_ban=True,
        policy_temp=0.1,
        seed=23,
    )
    n_waits = sum(e.n_wait_actions for e in rb_wait_heavy.episodes)
    assert n_waits > 0, "Expected WAIT actions to be selected when wait_logit_bias=+12.0"

    # 1c. WAIT NEVER enters CycleBan path/bans even on a menu-kind frame!
    menu_frame = _get_ooc_menu_frame(vocab)

    cb = CycleBan(vocab, commit_select=False, mode="mask")
    for _ in range(5):
        s_m = tok.encode(menu_frame)
        cb.observe(menu_frame, s_m)
        # Simulate choosing WAIT: clear observed without calling cb.record()
        cb.observed = None
        assert len(cb.path) == 0, "WAIT must never push onto CycleBan.path"
        assert len(cb.bans) == 0, "WAIT must never add entries to CycleBan.bans"
        assert len(cb.active_bans) == 0, "WAIT must never trigger active_bans"

    # Also verify build_mp_legal_mask & apply_external_cycle_ban NEVER mask the WAIT column
    s_ban = tok.encode(menu_frame)
    n_sh = int(menu_frame.n_actions)
    s_ban.history[-CYCLE_BAN_SLOTS] = 1  # Ban action 0
    lm = build_mp_legal_mask([s_ban], [n_sh], n_sh, wait_legal_list=[True])
    assert lm.shape == (1, n_sh + 1)
    assert bool(lm[0, 0].item()) is False  # action 0 banned
    assert bool(lm[0, n_sh].item()) is True  # WAIT untouched!

    z_in = np.zeros(n_sh + 1, dtype=np.float64)
    z_out = apply_external_cycle_ban(z_in, s_ban.history, n_sh)
    assert np.isneginf(z_out[0]) and np.isfinite(z_out[n_sh])

    return {
        "pass": True,
        "default_wait_disabled": True,
        "init_wait_bias": -2.0,
        "wait_actions_emitted_when_boosted": n_waits,
        "wait_excluded_from_cycleban": True,
    }


# --------------------------------------------------------------------------- 2. Per-Seat CycleBan Isolation


def test_per_seat_cycleban_isolation(vocab: Vocab, tok: Tokenizer) -> dict[str, Any]:
    menu_frame = _get_ooc_menu_frame(vocab)

    # Create independent CycleBan per seat (matching mp_rollout & mp_env_pool)
    cbs = [CycleBan(vocab, commit_select=False, mode="mask") for _ in range(2)]

    # Seat 0 observes menu_frame, takes action 0, returns to exact same menu_frame -> action 0 banned ONLY for seat 0
    s0_a = tok.encode(menu_frame)
    cbs[0].observe(menu_frame, s0_a)
    cbs[0].record(menu_frame, 0)

    s0_b = tok.encode(menu_frame)
    st0 = cbs[0].observe(menu_frame, s0_b)
    assert st0.banned is True and 0 in cbs[0].active_bans
    assert int(s0_b.history[-CYCLE_BAN_SLOTS]) == 1

    # Seat 1 observing the exact same menu_frame has ZERO bans (strictly per-seat isolation!)
    s1 = tok.encode(menu_frame)
    st1 = cbs[1].observe(menu_frame, s1)
    assert st1.banned is False and len(cbs[1].active_bans) == 0
    assert int(s1.history[-CYCLE_BAN_SLOTS]) == 0

    # Verify build_mp_legal_mask masks seat 0 action 0, keeps seat 1 action 0 legal, and falls back if all banned
    n_sh = int(menu_frame.n_actions)
    lm = build_mp_legal_mask([s0_b, s1], [n_sh, n_sh], n_sh + 2, wait_legal_list=[True, False])
    assert lm.shape == (2, n_sh + 3)
    assert bool(lm[0, 0].item()) is False and bool(lm[0, 1].item()) is True and bool(lm[0, n_sh + 2].item()) is True
    assert bool(lm[1, 0].item()) is True and bool(lm[1, n_sh + 2].item()) is False

    # All-banned fallback test: banning every SpireHost action must restore [0..n_sh-1] instead of producing all-False
    s_all = tok.encode(menu_frame)
    for k in range(min(n_sh, CYCLE_BAN_SLOTS)):
        s_all.history[-CYCLE_BAN_SLOTS + k] = k + 1
    if n_sh <= CYCLE_BAN_SLOTS:
        lm_fb = build_mp_legal_mask([s_all], [n_sh], n_sh)
        assert bool(lm_fb[0, :n_sh].all().item()) is True, "All-banned fallback must restore SH legal actions"

    return {
        "pass": True,
        "seat0_banned_action_0": True,
        "seat1_unaffected": True,
        "all_banned_fallback_ok": True,
    }


# --------------------------------------------------------------------------- 3. Unified Helper AI Mixture


def test_unified_helper_ai_and_ratios(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    # 3a. MpEnvConfig.helper defaults to disabled (single source of truth in rollout layer)
    assert HelperAiConfig().enabled is False
    assert MpEnvConfig().helper.enabled is False

    # 3b. Dual-layer guard raises ValueError if env.helper.enabled=True AND rollout aux_cfg is active
    class _FakeInnerEnv:
        cfg = MpEnvConfig(helper=HelperAiConfig(enabled=True))

    class _FakeAdapter:
        env = _FakeInnerEnv()

    assert_no_double_helper(_FakeAdapter(), CLEAN_AUX_CFG)  # clean is fine
    raised = False
    try:
        assert_no_double_helper(_FakeAdapter(), DEFAULT_M2_AUX_CFG)
    except ValueError:
        raised = True
    assert raised, "assert_no_double_helper must reject simultaneous MpEnvConfig.helper.enabled=True & active aux_cfg"

    # 3c. make_aux_schedule_config default OFF, design 40/30/15/15 when enabled, and custom configurable ratios
    cfg_off = make_aux_schedule_config()
    assert is_clean_aux_cfg(cfg_off) is True and cfg_off.p_current == 1.0

    cfg_design = make_aux_schedule_config(enabled=True)
    assert cfg_design == DEFAULT_M2_AUX_CFG
    assert (cfg_design.p_current, cfg_design.p_eps_random, cfg_design.p_suboptimal, cfg_design.p_old_ckpt) == (
        0.40,
        0.30,
        0.15,
        0.15,
    )
    assert cfg_design.eps_choices == (0.05, 0.10, 0.20)

    # Empirical distribution check over 4000 4-seat draws (= 12,000 aux seats)
    rng = np.random.default_rng(20261209)
    counts: Counter[str] = Counter()
    eps_seen: set[float] = set()
    for _ in range(4000):
        roles = sample_episode_roles(4, rng, cfg_design, n_old_ckpts=3)
        assert sum(1 for r in roles if r.is_main) == 1
        for r in roles:
            if not r.is_main:
                counts[r.aux_type] += 1
                if r.aux_type == AUX_EPS_RANDOM:
                    eps_seen.add(r.eps)
    tot = sum(counts.values())
    assert abs(counts[AUX_CURRENT] / tot - 0.40) < 0.02
    assert abs(counts[AUX_EPS_RANDOM] / tot - 0.30) < 0.02
    assert abs(counts[AUX_SUBOPTIMAL] / tot - 0.15) < 0.02
    assert abs(counts[AUX_OLD_CKPT] / tot - 0.15) < 0.02
    assert eps_seen == {0.05, 0.10, 0.20}

    # Custom configurable ratios check
    cfg_custom = make_aux_schedule_config(
        enabled=True,
        p_current=0.20,
        p_eps_random=0.50,
        p_suboptimal=0.20,
        p_old_ckpt=0.10,
        eps_choices=(0.12,),
    )
    counts_c: Counter[str] = Counter()
    for _ in range(2000):
        for r in sample_episode_roles(4, rng, cfg_custom, n_old_ckpts=2):
            if not r.is_main:
                counts_c[r.aux_type] += 1
    tot_c = sum(counts_c.values())
    assert abs(counts_c[AUX_EPS_RANDOM] / tot_c - 0.50) < 0.025
    assert abs(counts_c[AUX_OLD_CKPT] / tot_c - 0.10) < 0.02

    # 3d. Default collect_mp_rollouts has replaced_frac == 0.0; active aux_cfg produces replaced steps
    student = _make_student(tok, catalog, seed=31)
    env = SyntheticMpEnv(vocab, max_steps=10)
    rb_clean = collect_mp_rollouts(env, student, tok, n_episodes=3, n_seats_choices=(2, 3), seed=301)
    assert rb_clean.stats()["replaced_frac"] == 0.0

    rb_noisy = collect_mp_rollouts(
        env,
        student,
        tok,
        n_episodes=6,
        n_seats_choices=(2, 3),
        aux_cfg=make_aux_schedule_config(
            enabled=True, p_current=0.1, p_eps_random=0.5, p_suboptimal=0.4, p_old_ckpt=0.0, eps_choices=(0.5,)
        ),
        seed=302,
    )
    assert rb_noisy.stats()["replaced_frac"] > 0.0

    # 3e. Critic private options isolation (M2_INTERFACES §3.1)
    priv_marker = [CommPrivateOption(seat=1, screen_kind=3, option_kind=1, entity_cat="card", entity_vocab_id=2, price=50)]

    class _PrivEnv(SyntheticMpEnv):
        def reset(self, *, seed, characters, ascension=10, flags=15131, comm_enabled=None):
            o = super().reset(seed=seed, characters=characters, ascension=ascension, flags=flags, comm_enabled=comm_enabled)
            o.all_seats_private_options = []
            o.critic_private_options = list(priv_marker)
            return o

        def step(self, action: int):
            o, r, t, tr, info = super().step(action)
            if o is not None:
                o.all_seats_private_options = []
                o.critic_private_options = list(priv_marker)
            return o, r, t, tr, info

    critic = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg()).eval()
    rb_priv = collect_mp_rollouts(
        _PrivEnv(vocab, max_steps=6),
        student,
        tok,
        n_episodes=2,
        n_seats_choices=(2,),
        critic=critic,
        fixed_comm_on=False,
        seed=303,
    )
    assert all(len(s.seat_extras.comm_options) == 0 for s in rb_priv.steps), "Actor must not see private opts when comm_off"
    assert all(len(s.team_priv_opts) == 1 for s in rb_priv.steps), "Critic MUST still receive critic_private_options when comm_off"

    return {
        "pass": True,
        "env_helper_default_off": True,
        "double_helper_guard_ok": True,
        "design_ratios": {k: round(v / tot, 4) for k, v in counts.items()},
        "custom_eps_ratio": round(counts_c[AUX_EPS_RANDOM] / tot_c, 4),
        "critic_priv_isolation_ok": True,
    }


# --------------------------------------------------------------------------- 4. Disk-Backed BF16 OldCkptPool


def test_old_ckpt_pool_bf16_disk_resume_and_batched(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    from spire_coop.multiplayer.rl.ppo_pool import OldCkptPoolProtocol

    s1 = _make_student(tok, catalog, seed=401, use_wait_action=True, full_modules=True)
    s2 = _make_student(tok, catalog, seed=402, use_wait_action=True, full_modules=True)
    s3 = _make_student(tok, catalog, seed=403, use_wait_action=True, full_modules=True)

    env = SyntheticMpEnv(vocab, max_steps=8)
    c2 = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    obs = env.reset(seed=44, characters=c2)
    samp = tok.encode(obs.team_frame)
    se = SingleSeatExtras(
        acting_seat=0, n_seats=2, comm_mode=COMM_MODE_ON, seat_action_mask=obs.seat_action_mask, wait_legal=True
    )

    with tempfile.TemporaryDirectory(prefix="mp_old_pool_test_") as td:
        pool_dir = Path(td) / "old_pool"
        pool = OldCkptPool(pool_dir=pool_dir, max_size=2, device="cpu", bf16_mem=True, keep_on_device=True)
        assert isinstance(pool, OldCkptPoolProtocol), "OldCkptPool must satisfy OldCkptPoolProtocol"
        assert len(pool) == 0

        p1 = pool.add_snapshot(s1, step=10, urows=1000)
        p2 = pool.add_snapshot(s2, step=20, urows=2000)
        assert p1 is not None and p1.is_file() and p2 is not None and p2.is_file()
        assert len(pool) == 2

        # FIFO eviction: adding s3 must evict p1 from both memory and disk!
        p3 = pool.add_snapshot(s3, step=30, urows=3000)
        assert p3 is not None and p3.is_file()
        assert not p1.exists(), "Oldest evicted snapshot file must be removed from disk"
        assert len(pool) == 2

        # Verify bf16 parameter storage (NO fp32 deep copy!)
        mem = pool.memory_summary()
        bf16_frac = mem["bf16_param_count"] / max(1, mem["bf16_param_count"] + mem["fp32_param_count"])
        assert bf16_frac > 0.90, f"Expected >90% bf16 params in OldCkptPool, got {bf16_frac:.3f}"

        # Verify batched bf16 inference (packed & dense) vs fp32 reference
        batch = tok.collate([samp, samp, samp])
        a_pad = int(batch["act_mask"].shape[1])
        mp_ex = collate_mp_extras([se, se, se], tok.layout, a_pad, force_wait_slot=True)
        with torch.inference_mode():
            z_ref_s2 = s2.policy(batch, mp_ex, bf16=False)
            z_pool_packed = pool.infer_logits(0, batch, mp_ex, bf16=True, use_packed=True)
            z_pool_dense = pool.infer_logits(0, batch, mp_ex, bf16=True, use_packed=False)
        fin = torch.isfinite(z_ref_s2)
        diff_packed = float((z_ref_s2[fin] - z_pool_packed[fin]).abs().max().item())
        diff_dense = float((z_ref_s2[fin] - z_pool_dense[fin]).abs().max().item())
        assert z_pool_packed.dtype == torch.float32 and diff_packed < 5e-3, f"bf16 packed drift: {diff_packed}"
        assert z_pool_dense.dtype == torch.float32 and diff_dense < 5e-3, f"bf16 dense drift: {diff_dense}"

        # Verify infer_batch_grouped batches across multiple checkpoints
        grouped = pool.infer_batch_grouped(
            [samp, samp, samp, samp],
            [se, se, se, se],
            [(0, 0), (1, 1), (2, 0), (3, 1)],
            tok,
            force_wait_slot=True,
            bf16=True,
            use_packed=True,
        )
        assert set(grouped.keys()) == {0, 1, 2, 3}
        assert np.allclose(grouped[0], grouped[2], atol=1e-6)
        assert np.allclose(grouped[1], grouped[3], atol=1e-6)

        # Verify disk persistence & exact resume (both keep_on_device=True and keep_on_device=False!)
        st = pool.state_dict()
        assert len(st["paths"]) == 2
        for keep_flag in (True, False):
            restored = OldCkptPool(pool_dir=pool_dir, max_size=2, device="cpu", bf16_mem=True, keep_on_device=keep_flag)
            restored.load_state_dict(st, student_template=s1, device="cpu")
            assert len(restored) == 2
            z_res_0 = restored.infer_logits(0, batch, mp_ex, bf16=True, use_packed=True)
            z_res_1 = restored.infer_logits(1, batch, mp_ex, bf16=True, use_packed=True)
            z_orig_1 = pool.infer_logits(1, batch, mp_ex, bf16=True, use_packed=True)
            assert float((z_pool_packed[fin] - z_res_0[fin]).abs().max().item()) == 0.0
            assert float((z_orig_1[fin] - z_res_1[fin]).abs().max().item()) == 0.0

        # Verify OldCkptPool works directly inside collect_mp_rollouts
        rb_old = collect_mp_rollouts(
            env,
            s3,
            tok,
            n_episodes=3,
            n_seats_choices=(2, 3),
            aux_cfg=make_aux_schedule_config(
                enabled=True, p_current=0.0, p_eps_random=0.0, p_suboptimal=0.0, p_old_ckpt=1.0
            ),
            old_ckpts=pool,
            enable_wait=True,
            seed=45,
        )
        assert any(s.aux_type == AUX_OLD_CKPT and s.is_replaced for s in rb_old.steps)

    return {
        "pass": True,
        "bf16_param_frac": round(bf16_frac, 4),
        "bf16_packed_max_diff": round(diff_packed, 6),
        "bf16_dense_max_diff": round(diff_dense, 6),
        "fifo_disk_eviction_ok": True,
        "resume_bit_exact_both_modes": True,
        "rollout_with_old_pool_ok": True,
    }


# --------------------------------------------------------------------------- 5. M1 Bit-Exact Regression (Pre-Edit Golden)


def test_m1_rollout_bit_exact_regression(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    """Prove default M1 `collect_mp_rollouts` is BIT-FOR-BIT IDENTICAL to pre-change baseline."""
    student = _make_student(tok, catalog, seed=20261209, use_wait_action=False, full_modules=False)
    env = SyntheticMpEnv(vocab, max_steps=14, include_ooc_votes=True)
    teacher = SyntheticTeacherBank()

    # Call with DEFAULT enable_wait (False) and DEFAULT aux_cfg (CLEAN_AUX_CFG)!
    rb = collect_mp_rollouts(
        env,
        student,
        tok,
        n_episodes=6,
        n_seats_choices=(1, 2, 3, 4),
        n_seats_probs=(0.10, 0.30, 0.30, 0.30),
        comm_on_prob=0.75,
        policy_temp=0.5,
        teacher_fn=teacher,
        device="cpu",
        bf16=False,
        seed=20261209,
        use_cycle_ban=True,
        drop_aborted=True,
    )
    h = hashlib.sha256()
    for s in rb.steps:
        rec = (
            s.episode_id,
            s.step_in_ep,
            s.seat,
            s.n_seats,
            s.character,
            s.is_main_seat,
            s.is_replaced,
            s.comm_on,
            s.action,
            np.float32(s.logp_old).tobytes().hex(),
            np.float32(s.value_old).tobytes().hex(),
            np.float32(s.reward).tobytes().hex(),
            np.float32(s.advantage).tobytes().hex(),
            np.float32(s.ret).tobytes().hex(),
            s.done,
            s.truncated,
            s.is_ooc,
            s.n_legal,
            s.mp_exclusive_decision,
            s.mp_exclusive_action_mask.tobytes().hex(),
            s.seat_sample.history.tobytes().hex(),
        )
        h.update(repr(rec).encode("utf-8"))
    digest = h.hexdigest()
    assert digest == M1_ROLLOUT_PRE_EDIT_SHA256, (
        f"M1 collect_mp_rollouts bit-exact regression FAILED!\n"
        f"  expected={M1_ROLLOUT_PRE_EDIT_SHA256}\n"
        f"  got     ={digest}"
    )
    return {
        "pass": True,
        "n_steps": len(rb.steps),
        "n_episodes": len(rb.episodes),
        "sha256": digest,
        "matches_pre_edit_golden": True,
    }


# --------------------------------------------------------------------------- 6. Real C# SpireHost Tests (M1 Regression + 2-Seat & 4-Seat M2 Smokes)


class _DummyTeacherBank:
    def infer_batch(self, char_names, s_samples, t_samples, n_seats_list, n_actions_list):
        return [np.zeros(int(na), dtype=np.float32) for na in n_actions_list]


import pytest


@pytest.mark.real_host
def test_real_spirehost_m1_regression_and_m2_2s_4s_smokes(
    vocab: Vocab, catalog: Catalog, tok: Tokenizer
) -> dict[str, Any]:
    if not (HOST_CMD_MAC and Path(HOST_CMD_MAC).is_file()):
        pytest.skip("Set SPIRE_HOST_CMD to run real-host M2 Part C smoke.")
    # 6A. M1 MpEnvPool bit-exact regression against pre-edit golden digest on real SpireHost (1 worker + 1 SpireHost)!
    student_m1 = _make_student(tok, catalog, seed=20261208, use_wait_action=False, full_modules=False)
    cfg_m1 = MpPoolConfig(
        host_cmd=HOST_CMD_MAC,
        vocab_dir=VOCAB_DIR,
        n_workers=1,
        envs_per_worker=1,  # Strictly 1 game at a time (1 Python worker + 1 SpireHost)
        n_seats_choices=(2,),
        n_seats_probs=(1.0,),
        comm_on_prob=0.75,
        stagger_sec=0.0,
        drop_aborted_mode="stream",
        seed=20261208,
    )
    pool_m1 = MpEnvPool(cfg_m1, tok, {})
    try:
        torch.manual_seed(999001)
        items_m1 = pool_m1.collect_items(
            10, student_m1, _DummyTeacherBank(), device="cpu", bf16=False, policy_temp=0.5, use_packed=True
        )
    finally:
        pool_m1.close()

    h = hashlib.sha256()
    for it in items_m1:
        rec = (
            it.n_seats,
            it.comm_on,
            it.character,
            it.n_actions,
            it.is_ooc,
            it.is_replaced,
            it.mp_exclusive_decision,
            it.mp_exclusive_action_mask.tobytes().hex(),
            it.seat_sample.types.tobytes().hex(),
            it.seat_sample.raw.tobytes().hex(),
            it.seat_sample.history.tobytes().hex(),
            it.seat_sample.cond.tobytes().hex(),
            it.seat_extras.acting_seat,
            it.seat_extras.comm_mode,
            it.seat_extras.wait_legal,
            len(it.seat_extras.comm_options),
        )
        h.update(repr(rec).encode("utf-8"))
    pool_digest = h.hexdigest()
    assert pool_digest == M1_POOL_PRE_EDIT_SHA256, (
        f"M1 MpEnvPool bit-exact regression FAILED!\n"
        f"  expected={M1_POOL_PRE_EDIT_SHA256}\n"
        f"  got     ={pool_digest}"
    )

    # 6B. Real SpireHost 2-seat and 4-seat M2 Part C smokes (WAIT + CycleBan + 40/30/15/15 Aux + Disk BF16 OldCkptPool)
    smoke_reports: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="mp_m2_part_c_smoke_") as td:
        student_m2 = _make_student(tok, catalog, seed=601, use_wait_action=True, full_modules=False)
        old_pool = OldCkptPool(pool_dir=Path(td) / "old_pool", max_size=2, device="cpu", bf16_mem=True)
        old_pool.add_snapshot(_make_student(tok, catalog, seed=602, use_wait_action=True), step=1, urows=100)
        old_pool.add_snapshot(_make_student(tok, catalog, seed=603, use_wait_action=True), step=2, urows=200)
        # Save & reload pool from disk to verify end-to-end resume in real SpireHost smoke
        st_pool = old_pool.state_dict()
        reloaded_pool = OldCkptPool(pool_dir=Path(td) / "old_pool", max_size=2, device="cpu", bf16_mem=True)
        reloaded_pool.load_state_dict(st_pool, student_template=student_m2, device="cpu")

        for n_seats, smoke_aux in (
            (2, DEFAULT_M2_AUX_CFG),
            (
                4,
                make_aux_schedule_config(
                    enabled=True,
                    p_current=0.0,
                    p_eps_random=0.30,
                    p_suboptimal=0.20,
                    p_old_ckpt=0.50,
                    eps_choices=(0.20,),
                ),
            ),
        ):
            # Reset bias to 0.0 before each test to verify enable_wait auto-initializes to -2.0
            with torch.no_grad():
                student_m2.wait_logit_bias.zero_()
            cfg_s = MpPoolConfig(
                host_cmd=HOST_CMD_MAC,
                vocab_dir=VOCAB_DIR,
                n_workers=1,
                envs_per_worker=1,  # Strictly 1 game at a time (1 Python worker + 1 SpireHost)
                n_seats_choices=(n_seats,),
                n_seats_probs=(1.0,),
                comm_on_prob=0.75,
                enable_wait=True,
                wait_logit_bias=-2.0,
                aux_cfg=smoke_aux,
                use_cycle_ban=True,
                stagger_sec=0.0,
                drop_aborted_mode="stream",
                seed=20261209 + n_seats * 100,
            )
            pool_s = MpEnvPool(cfg_s, tok, {})
            try:
                items = pool_s.collect_items(
                    16,
                    student_m2,
                    teacher_bank=None,
                    device="cpu",
                    bf16=False,
                    policy_temp=1.0,
                    use_packed=True,
                    old_ckpt_pool=reloaded_pool,
                )
                stats_s = dict(pool_s.stats)
            finally:
                pool_s.close()

            assert abs(float(student_m2.wait_logit_bias.item()) - (-2.0)) < 1e-6
            assert len(items) == 16
            assert all(it.n_seats == n_seats for it in items)
            assert any(it.seat_extras.wait_legal is True for it in items), f"Expected wait_legal=True in {n_seats}-seat combat"
            assert all(np.isfinite(it.logp_old) for it in items)
            if n_seats == 4:
                assert stats_s["aux_type_steps"].get(AUX_OLD_CKPT, 0) > 0, (
                    f"Expected OldCkptPool to run in 4-seat smoke, got {stats_s['aux_type_steps']}"
                )
                assert stats_s["old_ckpt_infer_s"] > 0.0
                assert stats_s["replaced_steps"] > 0
            smoke_reports[f"s{n_seats}"] = {
                "n_items": len(items),
                "seats_seen": sorted({it.seat for it in items}),
                "wait_legal_steps": sum(1 for it in items if it.seat_extras.wait_legal),
                "wait_actions_taken": int(stats_s["wait_actions"]),
                "replaced_steps": int(stats_s["replaced_steps"]),
                "aux_type_steps": dict(stats_s["aux_type_steps"]),
                "old_ckpt_infer_s": round(float(stats_s["old_ckpt_infer_s"]), 4),
            }

    return {
        "pass": True,
        "m1_pool_sha256": pool_digest,
        "m1_pool_matches_pre_edit_golden": True,
        "real_host_smokes": smoke_reports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="M2 Part C Verification Suite")
    ap.add_argument("--with-real-host", action="store_true", help="Run real C# SpireHost M1 regression + 2/4-seat smokes")
    args = ap.parse_args()

    torch.set_num_threads(1)
    vocab = Vocab.load(str(VOCAB_DIR / "vocab.json"))
    catalog = Catalog.load(str(VOCAB_DIR / "catalog.json"), vocab)
    tok = Tokenizer(vocab, make_student_tokenizer_config())

    results: dict[str, Any] = {}
    t0 = time.perf_counter()

    tests = [
        ("test1_wait_switch_bias_and_cycleban_isolation", lambda: test_wait_switch_bias_and_cycleban_isolation(vocab, catalog, tok)),
        ("test2_per_seat_cycleban_isolation", lambda: test_per_seat_cycleban_isolation(vocab, tok)),
        ("test3_unified_helper_ai_and_ratios", lambda: test_unified_helper_ai_and_ratios(vocab, catalog, tok)),
        ("test4_old_ckpt_pool_bf16_disk_resume_and_batched", lambda: test_old_ckpt_pool_bf16_disk_resume_and_batched(vocab, catalog, tok)),
        ("test5_m1_rollout_bit_exact_regression", lambda: test_m1_rollout_bit_exact_regression(vocab, catalog, tok)),
    ]
    if args.with_real_host:
        tests.append(
            (
                "test6_real_spirehost_m1_regression_and_m2_2s_4s_smokes",
                lambda: test_real_spirehost_m1_regression_and_m2_2s_4s_smokes(vocab, catalog, tok),
            )
        )

    for name, fn in tests:
        ta = time.perf_counter()
        print(f"=== Running {name} ===", flush=True)
        res = fn()
        res["wall_s"] = round(time.perf_counter() - ta, 2)
        results[name] = res
        print(f"PASS {name} ({res['wall_s']}s): {json.dumps(res)}", flush=True)

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    results["all_pass"] = all(v["pass"] for k, v in results.items() if isinstance(v, dict) and "pass" in v)
    print("\n=== M2 PART C SUMMARY ===")
    print(json.dumps(results, indent=2))
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
