#!/usr/bin/env python3
"""Comprehensive M2 Multi-Seat CTDE PPO Readiness Suite (Mac CPU, OMP_NUM_THREADS=1, <=10 procs).

Covers all session-A verification items:
  1. `test_per_seat_gae_terminal_2_and_4_seats`:
     - Hand-calculated 2-seat and 4-seat per-seat MAPPO GAE with full-team terminal win/loss
       reward (+1.0 / -1.0), verifying every seat receives team terminal reward, replaced
       steps stay in the value chain, and truncated episodes bootstrap properly.
  2. `test_kl_anchor_and_masking`:
     - Reverse-KL anchor `KL(pi_theta || pi_0)` equals 0 at init, >0 when perturbed, pulls
       policy back toward `pi_0`, and respects `pol_mask` (strictly 0.0 actor grad on
       `is_replaced=True` and `n_legal<=1` steps while critic grad > 0).
     - `build_mp_legal_mask`: per-seat `CycleBan` masks SpireHost slots only, never masks
       the `WAIT` column, and safely falls back if all SpireHost actions are banned.
  3. `test_ctde_critic_private_screens_isolation`:
     - Real `mp_env.MultiplayerEnv` + `MultiplayerEnvAdapter` CTDE isolation test:
       with `comm_enabled=False`, mutating teammate private screens leaves Actor
       `ego_frame`, `seat_extras`, and `logits` bit-exact identical (`max_abs_diff == 0.0`)
       while `env.critic_private_screens()` & `CentralizedTeamCritic` respond (`delta > 0.0`).
     - With `comm_enabled=True`, Critic still sees ALL seats' private screens (keyed by
       `abs_seat`), while Actor sees teammates' private screens (keyed by `rel_seat`).
  4. `test_ckpt_loading_b2_solo_and_m1_mp_and_wait_bias`:
     - Loads real B2 solo checkpoint `plan2_b2f40/ckpts/spire_student_ema_12.3M_bf16.pt`
       (`spire_e2e_student/1`) into `MultiSeatSpireStudent` (70.63M + 3.08M).
     - Saves & reloads an M1 multiplayer checkpoint (`mp_spire_student/1`) with
       `enable_wait=False` and `enable_wait=True` (`wait_logit_bias=-2.0`).
     - Verifies `mp_rollout.OldCkptPool` snapshot save, bf16 `infer_batch_grouped`, and disk reload.
  5. `test_packed_critic_and_wait_actor_parity`:
     - `forward_team_critic_packed` vs dense `CentralizedTeamCritic.forward` (`max_diff < 1e-4`).
     - `forward_mp_student_packed` with `use_wait_action=True` (`wait_logit_bias=-2.0`) vs dense.
  6. `test_real_spirehost_m2_2seat_and_4seat_e2e_smoke` (`--with-real-host`):
     - Runs `train_mp_ppo.py` full multiprocess `MpPPOEnvPool` mode against real C# SpireHost
       (`run_spirehost_mac.sh`) for BOTH 2-seat and 4-seat (<= 7 processes total, `OMP_NUM_THREADS=1`):
       * Phase M2-V0 value warmup (actor frozen, EV rises!) -> Phase M2-PPO (finite losses,
         finite KL anchor, ckpt save) -> Resume from `latest_resume_state.pt` for extra update!
     - Also runs a real B2 73.7M `spire_student_ema_12.3M_bf16.pt` real-SpireHost 2-seat check.
"""
from __future__ import annotations

from spire_coop.config import default_coop_panels_dir, default_spirenet_panels_dir, default_vocab_path, repo_root
import pytest
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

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

torch.set_num_threads(1)

from spire.proto import parse_frame
from spire.rewards import RoomIds
from spire.schema import (
    ActionCol,
    CALC_N_COLS,
    CardCol,
    CreatureCol,
    CreatureKind,
    EventFlag,
    FORECAST_N_COLS,
    G,
    Kind,
    MsgType,
    OptionCol,
    OptionKind,
    PUB_V2_N_COLS,
    Result,
    STRUCT_REF_N_COLS,
    SeatCol,
    Table,
    TerminalReason,
    Verb,
    ViewMode,
    Zone,
)
from spire.synth import FrameBuilder
from spire.tokenize import CYCLE_BAN_SLOTS, Tokenizer
from spire.vocab import Catalog, Vocab

from spire_coop.models.solo_student import SpireToE2EStudent, StudentConfig, make_student_tokenizer_config
from spire_coop.models.mp_coop_catalog import build_mp_coop_catalog
from spire_coop.multiplayer.env.env_adapter import (
    AUX_BIASED_GREEDY_ATK,
    AUX_BIASED_GREEDY_DEF,
    AUX_BIASED_IMPATIENT,
    AUX_CURRENT,
    AuxScheduleConfig,
    IncrementalTeamRewardTracker,
    MultiplayerEnvAdapter,
    SeatRoleSpec,
    SyntheticMpEnv,
    TeamCombatPotentialTracker,
    UnifiedCoopPBRSTracker,
    build_biased_action_masks,
    compute_team_combat_potential,
    detect_mp_exclusive,
    resolve_card_combat_style_ids,
    resolve_mend_key_id,
    resolve_mp_only_card_ids,
    sample_episode_roles,
    select_action_with_aux,
    try_import_mp_env,
)
from spire_coop.multiplayer.distill.env_pool import load_all_excluded_mp_seeds
from spire_coop.models.mp_packed import forward_mp_student_packed, forward_team_critic_packed
from spire_coop.multiplayer.rl.ppo import (
    MpPPOConfig,
    compute_explained_variance,
    compute_mp_critic_losses,
    compute_mp_ppo_losses,
    linear_kl_beta,
)
from spire_coop.multiplayer.rl.ppo_pool import (
    MpLossSeedPool,
    MpPPOEnvPool,
    MpPPOPoolConfig,
    MpPPOStepItem,
    is_forbidden_mp_seed,
    sample_actions_and_logp,
    sample_actions_logp_and_maxp,
)
from spire_coop.multiplayer.distill.rollout import (
    FCPStratifiedCkptPool,
    MacroMicroSegment,
    OldCkptPool,
    SPIRENET_DEFAULT_EXPLORATION_SPEC,
    apply_shaping_fade_to_rewards,
    apply_wait_logit_bias,
    build_exploration_table,
    build_mp_legal_mask,
    calibrate_wait_logit_bias,
    compute_macro_micro_gae,
    compute_macro_micro_gae_stitched,
    compute_mp_gae,
    compute_per_seat_gae,
    compute_shaping_scale,
    filter_stale_items,
    is_vote_explore_frame,
    parse_exploration_by_kind,
    subsample_confident_items,
    _extract_student_sd_from_ckpt_file,
)
from spire_coop.models.mp_student import (
    COMM_MODE_OFF,
    COMM_MODE_ON,
    COMM_MODE_SOLO,
    CRITIC_ROLE_IMPATIENT,
    CRITIC_ROLE_CLEAN,
    CRITIC_ROLE_EPS,
    CRITIC_ROLE_OLD_CKPT,
    CentralizedTeamCritic,
    CommPrivateOption,
    MultiSeatConfig,
    ValueNorm,
    MultiSeatSpireStudent,
    SingleSeatExtras,
    collate_mp_extras,
    collate_team_critic_extras,
)
from spire_coop.multiplayer.distill.trainer import load_mp_student_from_ckpt, save_mp_student_ema_ckpt
from spire_coop.multiplayer.rl.trainer import DEFAULT_B2_INIT_CKPT, _make_ref_student, build_parser

REAL_M1_4M_CKPT = Path(os.environ.get("SPIRE_MP_CKPT", ""))
VOCAB_DIR = default_vocab_path().parent
HOST_CMD_MAC = os.environ.get("SPIRE_HOST_CMD", "")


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


# --------------------------------------------------------------------------- Test 1: Per-Seat GAE (2 & 4 seats, terminal reward)


def test_per_seat_gae_terminal_2_and_4_seats() -> dict[str, Any]:
    # 1A. 4-seat episode with pure full-team terminal WIN (+1.0 on last step t=5, 0.0 elsewhere)
    #   steps:  t=0(s0) t=1(s1) t=2(s2) t=3(s3) t=4(s0) t=5(s1, terminal +1.0)
    #   values:  0.1     0.2     0.3     0.4     0.5     0.6
    #   gamma=0.9, lam=0.8 (gl=0.72)
    #   Seat 0 (t=0, t=4): R0=0, R1=+1.0 (t=4..5 covers terminal t=5!)
    #     d1 = 1.0 - 0.5 = 0.5            => A[4]=0.5, G[4]=1.0
    #     d0 = 0 + 0.9*0.5 - 0.1 = 0.35   => A[0]=0.35 + 0.72*0.5 = 0.71, G[0]=0.81
    #   Seat 1 (t=1, t=5): R0=0, R1=+1.0
    #     d1 = 1.0 - 0.6 = 0.4            => A[5]=0.4, G[5]=1.0
    #     d0 = 0 + 0.9*0.6 - 0.2 = 0.34   => A[1]=0.34 + 0.72*0.4 = 0.628, G[1]=0.828
    #   Seat 2 (t=2): R0=+1.0 (t=2..5 covers terminal!) => A[2]=1.0-0.3=0.7, G[2]=1.0
    #   Seat 3 (t=3): R0=+1.0 (t=3..5 covers terminal!) => A[3]=1.0-0.4=0.6, G[3]=1.0
    seats4 = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
    rews4 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    vals4 = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
    adv4, ret4 = compute_per_seat_gae(seats4, rews4, vals4, terminated=True, gamma=0.9, lam=0.8)
    exp_adv4 = np.array([0.71, 0.628, 0.7, 0.6, 0.5, 0.4], dtype=np.float32)
    exp_ret4 = np.array([0.81, 0.828, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    err4 = float(np.max(np.abs(adv4 - exp_adv4)))
    assert err4 < 1e-5, f"4-seat terminal GAE adv mismatch: {adv4} vs {exp_adv4}"
    assert np.allclose(ret4, exp_ret4, atol=1e-5), f"4-seat terminal GAE ret mismatch: {ret4} vs {exp_ret4}"

    # 1B. 2-seat pure terminal LOSS (-1.0) with gamma=0.99, lam=1.0 (exact MC discounted returns)
    seats2 = np.array([0, 1, 0, 1], dtype=np.int64)
    rews2 = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    vals2 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    adv2, ret2 = compute_per_seat_gae(seats2, rews2, vals2, terminated=True, gamma=0.99, lam=1.0)
    exp_ret2 = np.array([-0.99, -0.99, -1.0, -1.0], dtype=np.float32)
    err2 = float(np.max(np.abs(ret2 - exp_ret2)))
    assert err2 < 1e-5, f"2-seat loss GAE mismatch: {ret2} vs {exp_ret2}"
    assert np.allclose(adv2, exp_ret2, atol=1e-5)

    # 1C. Truncated bootstrap check (terminated=False, bootstrap_value=0.5)
    adv_tr, ret_tr = compute_per_seat_gae(
        seats2, np.zeros(4, dtype=np.float32), np.array([0.2, 0.2, 0.3, 0.3], dtype=np.float32),
        terminated=False, gamma=0.9, lam=0.0, bootstrap_value=0.5,
    )
    # lam=0 -> 1-step TD: seat0 t=2: 0.9*0.5-0.3=0.15; seat0 t=0: 0.9*0.3-0.2=0.07
    assert np.allclose(adv_tr, np.array([0.07, 0.07, 0.15, 0.15], dtype=np.float32), atol=1e-5)
    assert np.allclose(ret_tr, adv_tr + np.array([0.2, 0.2, 0.3, 0.3], dtype=np.float32), atol=1e-5)

    return {"pass": True, "err_4seat_terminal": err4, "err_2seat_loss": err2}


# --------------------------------------------------------------------------- Test 2: KL Anchor & Masking & CycleBan


def test_kl_anchor_and_masking(vocab: Vocab, tok: Tokenizer) -> dict[str, Any]:
    torch.manual_seed(202)
    B, A = 6, 5
    # Row 0,1: normal policy steps (n_legal=4)
    # Row 2,3: replaced aux steps (is_replaced=True -> MUST get 0.0 actor grad, >0 critic grad)
    # Row 4: forced 1-legal-action step (n_legal=1 -> pol_mask=False -> 0.0 actor grad)
    # Row 5: normal policy step with WAIT column legal (col 4)
    ref_z = torch.tensor(
        [
            [1.0, 0.5, -0.2, 0.1, float("-inf")],
            [0.2, 1.4, -0.5, 0.0, float("-inf")],
            [0.8, 0.1, 0.3, -0.4, float("-inf")],
            [-0.1, 0.9, 0.2, 0.5, float("-inf")],
            [0.7, float("-inf"), float("-inf"), float("-inf"), float("-inf")],
            [0.5, 0.2, -0.3, float("-inf"), -2.0],
        ],
        dtype=torch.float32,
    )
    legal = torch.isfinite(ref_z)
    ref_probs = torch.where(legal, torch.softmax(ref_z, dim=-1), torch.zeros_like(ref_z))
    actions = torch.tensor([0, 1, 2, 1, 0, 4], dtype=torch.long)
    logp_old = torch.log_softmax(ref_z, dim=-1)[torch.arange(B), actions]
    adv = torch.tensor([1.0, -0.8, 50.0, -50.0, 20.0, 0.6], dtype=torch.float32)
    rets = torch.tensor([1.0, -1.0, 1.0, -1.0, 0.5, 1.0], dtype=torch.float32)
    vals_old = torch.zeros(B, dtype=torch.float32)
    win_t = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=torch.float32)
    win_m = torch.ones(B, dtype=torch.bool)
    is_rep = torch.tensor([False, False, True, True, False, False], dtype=torch.bool)
    pol_mask = torch.tensor([True, True, False, False, False, True], dtype=torch.bool)
    val_mask = torch.ones(B, dtype=torch.bool)

    cfg = MpPPOConfig(actor_lr=1e-5, clip_eps=0.1, kl_init_beta=0.2, ent_coef=0.0)

    # 2A. At init (actor == ref), kl_init_loss must be ~0.0 (within eps-smoothing 1e-5)
    z_init = ref_z.clone().requires_grad_(True)
    v_pred = torch.zeros(B, dtype=torch.float32, requires_grad=True)
    pw_pred = torch.zeros(B, dtype=torch.float32, requires_grad=True)
    out0 = compute_mp_ppo_losses(
        z_init, v_pred, pw_pred,
        actions=actions, logp_old=logp_old, advantages=adv, returns=rets, values_old=vals_old,
        win_target=win_t, win_mask=win_m, pol_mask=pol_mask, val_mask=val_mask,
        n_replaced=int(is_rep.sum()), cfg=cfg, ref_probs=ref_probs,
    )
    assert float(out0.kl_init_loss.item()) < 1e-5, f"Expected KL~0 at init, got {out0.kl_init_loss.item()}"
    assert float(out0.approx_kl.item()) < 1e-6

    # 2B. Perturbed actor logits: kl_init_loss > 0, pulls back toward pi_0, AND replaced rows get strictly 0.0 grad!
    delta = torch.zeros_like(ref_z)
    delta[legal] = torch.tensor([1.5, -1.0, 0.4, -0.9, -1.2, 1.3, 0.2, -0.3, 2.0, -1.0, 0.5, -1.5, -2.0, 1.0, 0.5, 0.5, 0.0, -1.0, 0.8, 0.5, 1.2])
    z_pert = (ref_z + delta).detach().requires_grad_(True)
    v_pred2 = torch.zeros(B, dtype=torch.float32, requires_grad=True)
    pw_pred2 = torch.zeros(B, dtype=torch.float32, requires_grad=True)
    out1 = compute_mp_ppo_losses(
        z_pert, v_pred2, pw_pred2,
        actions=actions, logp_old=logp_old, advantages=torch.zeros(B), returns=rets, values_old=vals_old,
        win_target=win_t, win_mask=win_m, pol_mask=pol_mask, val_mask=val_mask,
        n_replaced=int(is_rep.sum()), cfg=cfg, ref_probs=ref_probs,
    )
    kl_val = float(out1.kl_init_loss.item())
    assert kl_val > 0.05, f"Expected positive KL on perturbed logits, got {kl_val}"
    out1.actor_loss.backward()
    out1.critic_loss.backward()

    assert z_pert.grad is not None and v_pred2.grad is not None
    # Replaced rows (2, 3) and forced-single row (4) MUST have strictly 0.0 actor gradient!
    masked_rows_grad = float(z_pert.grad[~pol_mask].abs().max().item())
    assert masked_rows_grad == 0.0, f"Masked/replaced rows leaked into actor grad: {masked_rows_grad}"
    # Unmasked policy rows (0, 1, 5) MUST have >0 gradient pulling back toward ref_z (step decreases KL)!
    assert float(z_pert.grad[pol_mask].abs().max().item()) > 0.0
    z_stepped = (z_pert.detach() - 0.5 * z_pert.grad.detach()).masked_fill(~legal, float("-inf"))
    out_after = compute_mp_ppo_losses(
        z_stepped, v_pred2.detach(), pw_pred2.detach(),
        actions=actions, logp_old=logp_old, advantages=torch.zeros(B), returns=rets, values_old=vals_old,
        win_target=win_t, win_mask=win_m, pol_mask=pol_mask, val_mask=val_mask,
        n_replaced=int(is_rep.sum()), cfg=cfg, ref_probs=ref_probs,
    )
    assert float(out_after.kl_init_loss.item()) < kl_val, "KL gradient did not decrease KL(pi || pi_0)!"
    # Replaced rows MUST still receive critic gradient!
    critic_rep_grad = float(v_pred2.grad[is_rep].abs().max().item())
    assert critic_rep_grad > 0.0, "Replaced rows must update centralized critic!"

    # 2B-2. Regression check: kl_init_beta=0.0 and pol_mask=all-False MUST NOT produce NaN (guard -inf * 0.0)
    cfg_no_kl = MpPPOConfig(actor_lr=1e-5, clip_eps=0.1, kl_init_beta=0.0, ent_coef=0.0)
    out_nokl = compute_mp_ppo_losses(
        ref_z.clone().requires_grad_(True), torch.zeros(B, requires_grad=True), torch.zeros(B, requires_grad=True),
        actions=actions, logp_old=logp_old, advantages=adv, returns=rets, values_old=vals_old,
        win_target=win_t, win_mask=win_m, pol_mask=pol_mask, val_mask=val_mask,
        n_replaced=int(is_rep.sum()), cfg=cfg_no_kl, ref_probs=None,
    )
    assert torch.isfinite(out_nokl.actor_loss) and torch.isfinite(out_nokl.kl_init_loss)
    out_nopol = compute_mp_ppo_losses(
        ref_z.clone().requires_grad_(True), torch.zeros(B, requires_grad=True), torch.zeros(B, requires_grad=True),
        actions=actions, logp_old=logp_old, advantages=adv, returns=rets, values_old=vals_old,
        win_target=win_t, win_mask=win_m, pol_mask=torch.zeros(B, dtype=torch.bool), val_mask=val_mask,
        n_replaced=B, cfg=cfg_no_kl, ref_probs=None,
    )
    assert torch.isfinite(out_nopol.actor_loss)

    # 2C. Per-seat CycleBan mask with WAIT column (WAIT never banned; all-banned falls back safely)
    env = SyntheticMpEnv(vocab, max_steps=6)
    c2 = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    obs = env.reset(seed=555, characters=c2)
    s1 = tok.encode(obs.team_frame)
    s2 = tok.encode(obs.team_frame)
    n_sh = int(s1.n_actions)
    assert n_sh >= 2
    s1.history[-CYCLE_BAN_SLOTS:] = 0
    s1.history[-1] = 1  # ban action 0 (1-indexed)
    s2.history[-CYCLE_BAN_SLOTS:] = 0
    for k in range(min(n_sh, CYCLE_BAN_SLOTS)):
        s2.history[-CYCLE_BAN_SLOTS + k] = k + 1  # ban all n_sh actions -> fallback!
    lm = build_mp_legal_mask([s1, s2], [n_sh, n_sh], a_pad=n_sh, wait_legal_list=[True, False])
    assert lm.shape == (2, n_sh + 1)
    assert bool(lm[0, 0].item()) is False and bool(lm[0, 1].item()) is True
    assert bool(lm[0, n_sh].item()) is True, "CycleBan must NEVER ban WAIT column!"
    assert bool(lm[1, n_sh].item()) is False
    if n_sh <= CYCLE_BAN_SLOTS:
        assert bool(lm[1, :n_sh].all().item()), "All-banned row must fall back to all SpireHost actions legal!"

    return {
        "pass": True,
        "kl_at_init": round(float(out0.kl_init_loss.item()), 8),
        "kl_perturbed": round(kl_val, 5),
        "kl_after_grad_step": round(float(out_after.kl_init_loss.item()), 5),
        "masked_actor_grad_max": masked_rows_grad,
        "critic_replaced_grad_max": round(critic_rep_grad, 5),
        "cycle_ban_wait_safe": True,
    }


# --------------------------------------------------------------------------- Test 3: CTDE Critic Isolation via critic_private_screens()


def test_ctde_critic_private_screens_isolation(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    mp_mod = try_import_mp_env()
    assert mp_mod is not None, "Expected mp_env.py to be importable"

    class _SynHost:
        def __init__(self, v: Vocab) -> None:
            self._syn = SyntheticMpEnv(v, max_steps=12, include_ooc_votes=True)
            self._last_obs = None

        def reset_with(self, cmd):
            return self.reset(
                seed=cmd.seed, characters=cmd.characters, ascension=cmd.ascension,
                view_mode=cmd.view_mode, view_seat=cmd.view_seat, flags=cmd.flags,
            )

        def reset(self, *, seed=None, characters=(), ascension=10, view_mode=0, view_seat=-1, flags=15131):
            del view_mode, view_seat
            self._last_obs = self._syn.reset(seed=int(seed or 1), characters=characters, ascension=ascension, flags=flags)
            return self._last_obs.team_frame

        def step(self, action_index: int, step_id: int | None = None):
            del step_id
            assert self._last_obs is not None
            acts = self._last_obs.team_frame.table(Table.ACTIONS)
            owner_seat = int(acts[action_index, 1])
            self._syn._acting_seat = owner_seat
            self._syn._cur_obs = self._syn._make_obs()
            nxt, _r, term, trunc, info = self._syn.step(int(action_index))
            if term or trunc or nxt is None:
                self._last_obs = None
                return info["terminal_frame"]
            self._last_obs = nxt
            return nxt.team_frame

        def close(self) -> None:
            self._syn.close()

    torch.manual_seed(303)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    actor = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=False)).eval()
    critic = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=False)).eval()
    # Non-zero new MP params & critic value heads so any information flow produces non-zero deltas
    with torch.no_grad():
        for p in actor.mp_parameters():
            p.normal_(0.0, 0.05)
        torch.nn.init.normal_(critic.encoder.value.v_combat.weight, std=0.1)
        torch.nn.init.normal_(critic.encoder.value.v_run.weight, std=0.1)

    host = _SynHost(vocab)
    raw_env = mp_mod.MultiplayerEnv(
        host, vocab,
        mp_mod.MpEnvConfig(enable_wait=False, comm_enabled=None, helper=mp_mod.HelperAiConfig(enabled=False)),
        rng_seed=303,
    )
    adapter = MultiplayerEnvAdapter(raw_env, vocab)
    c3 = (
        int(vocab["character"].index["IRONCLAD"]),
        int(vocab["character"].index["SILENT"]),
        int(vocab["character"].index["DEFECT"]),
    )

    # Build two distinct teammate PrivateScreenSnapshots for abs_seat=1 (offer cards with different card IDs)
    def _make_card_snap(abs_seat: int, rel_seat: int, card_id: int) -> Any:
        n_cols = len(CardCol)
        oc = np.zeros((1, n_cols), dtype=np.int32)
        oc[0, int(CardCol.CARD_ID)] = int(card_id)
        oc[0, int(CardCol.UPGRADE_LEVEL)] = 1
        return mp_mod.PrivateScreenSnapshot(
            abs_seat=abs_seat,
            rel_seat=rel_seat,
            kind=int(Kind.CARD_REWARD),
            kind_sub=0,
            floor=2,
            act_index=0,
            room_type=0,
            step_id=1,
            event_id=0,
            event_page_key=0,
            options=np.zeros((0, 10), dtype=np.int32),
            offer_cards=oc,
            choice_cards=np.zeros((0, n_cols), dtype=np.int32),
            offer_relics=np.zeros((0, 6), dtype=np.int32),
            offer_potions=np.zeros((0, 6), dtype=np.int32),
            cells=np.zeros((0, 4), dtype=np.int32),
            refs=np.zeros((0, 4), dtype=np.int32),
            vars=np.zeros((0, 4), dtype=np.int32),
        )

    # 3A. comm_enabled=False -> Actor MUST be 100% blind to teammate private screens, Critic MUST see them!
    obs_off = adapter.reset(seed=1001, characters=c3, comm_enabled=False)
    assert obs_off.env_comm_enabled is False
    assert obs_off.acting_seat == 0

    raw_env.set_teammate_private_screen(1, _make_card_snap(1, 1, card_id=5))
    obs_off_a = adapter._convert_obs(raw_env.current_obs)
    raw_env.set_teammate_private_screen(1, _make_card_snap(1, 1, card_id=25))
    obs_off_b = adapter._convert_obs(raw_env.current_obs)

    assert obs_off_a.all_seats_private_options == [] and obs_off_b.all_seats_private_options == [], (
        "Actor comm_options MUST be empty when comm_enabled=False!"
    )
    assert obs_off_a.critic_private_options is not None and len(obs_off_a.critic_private_options) == 1
    assert obs_off_b.critic_private_options is not None and len(obs_off_b.critic_private_options) == 1
    assert obs_off_a.critic_private_options[0].seat == 1  # abs_seat=1
    assert obs_off_a.critic_private_options[0].entity_vocab_id == 5
    assert obs_off_b.critic_private_options[0].entity_vocab_id == 25

    def _eval_actor_critic(obs_obj: Any, c_mode: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert obs_obj.seat_frame is not None
        sb = tok.collate([tok.encode(obs_obj.seat_frame)])
        tb = tok.collate([tok.encode(obs_obj.team_frame)])
        mp_ex = collate_mp_extras(
            [
                SingleSeatExtras(
                    acting_seat=0,
                    n_seats=obs_obj.n_seats,
                    comm_mode=c_mode,
                    seat_action_mask=obs_obj.seat_action_mask,
                    wait_legal=None,
                    comm_options=obs_obj.all_seats_private_options if c_mode == COMM_MODE_ON else [],
                )
            ],
            tok.layout,
            int(sb["act_mask"].shape[1]),
            force_wait_slot=False,
        )
        c_ex = collate_team_critic_extras([obs_obj.n_seats], [obs_obj.critic_private_options or []], tok.layout)
        with torch.no_grad():
            z_a = actor.policy(sb, mp_ex)
            v_c = critic.forward(tb, c_ex).value
        return z_a, v_c

    za_off, vc_a_off = _eval_actor_critic(obs_off_a, COMM_MODE_OFF)
    zb_off, vc_b_off = _eval_actor_critic(obs_off_b, COMM_MODE_OFF)
    fin = torch.isfinite(za_off)
    actor_diff_off = float((za_off[fin] - zb_off[fin]).abs().max().item())
    critic_delta_off = float((vc_a_off - vc_b_off).abs().max().item())
    assert actor_diff_off == 0.0, f"CTDE LEAK: Actor changed under comm_off: {actor_diff_off}"
    assert critic_delta_off > 0.0, "Centralized Critic failed to read env.critic_private_screens() under comm_off!"

    # 3B. comm_enabled=True -> Critic sees BOTH seat 0 (self) and seat 1 (teammate); Actor sees ONLY teammate seat 1!
    adapter.reset(seed=1002, characters=c3, comm_enabled=True)
    raw_env.set_teammate_private_screen(0, _make_card_snap(0, 0, card_id=7))
    raw_env.set_teammate_private_screen(1, _make_card_snap(1, 1, card_id=12))
    obs_on = adapter._convert_obs(raw_env.current_obs)
    assert obs_on.env_comm_enabled is True
    assert obs_on.critic_private_options is not None
    critic_seats = sorted({o.seat for o in obs_on.critic_private_options})
    actor_seats = sorted({o.seat for o in obs_on.all_seats_private_options})
    assert critic_seats == [0, 1], f"Critic must see all seats [0, 1], got {critic_seats}"
    assert actor_seats == [1], f"Actor must see only teammate rel_seat [1], got {actor_seats}"

    return {
        "pass": True,
        "comm_off_actor_diff": actor_diff_off,
        "comm_off_critic_delta": round(critic_delta_off, 6),
        "comm_on_critic_abs_seats": critic_seats,
        "comm_on_actor_rel_seats": actor_seats,
    }


# --------------------------------------------------------------------------- Test 4: B2 Solo & M1 MP Checkpoint Loading + Wait Bias + Old Pool


@pytest.mark.real_weights
def test_ckpt_loading_b2_solo_and_m1_mp_and_wait_bias(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    if not DEFAULT_B2_INIT_CKPT.is_file():
        pytest.skip("Set SPIRE_SOLO_CKPT to a local solo student checkpoint to run B2 loader test.")
    assert DEFAULT_B2_INIT_CKPT.is_file(), f"Missing B2 solo checkpoint: {DEFAULT_B2_INIT_CKPT}"

    # 4A. Load REAL B2 solo checkpoint (spire_e2e_student/1)
    mp_b2, tok_b2, _v, _c, info_b2 = load_mp_student_from_ckpt(
        DEFAULT_B2_INIT_CKPT, VOCAB_DIR, mp_cfg=MultiSeatConfig(use_wait_action=False), device="cpu"
    )
    assert info_b2["format"] == "spire_e2e_student/1"
    assert info_b2["base_params"] > 70_000_000 and info_b2["new_mp_params"] > 1_500_000
    assert float(mp_b2.wait_logit_bias.item()) == 0.0

    # Verify wait_logit_bias initialization helper (-2.0)
    changed = apply_wait_logit_bias(mp_b2, -2.0, only_if_zero=True)
    assert changed is True and abs(float(mp_b2.wait_logit_bias.item()) - (-2.0)) < 1e-6
    # Calling again with only_if_zero=True preserves existing trained bias
    changed2 = apply_wait_logit_bias(mp_b2, -5.0, only_if_zero=True)
    assert changed2 is False and abs(float(mp_b2.wait_logit_bias.item()) - (-2.0)) < 1e-6
    del mp_b2, tok_b2

    # 4B. Save M1-format multiplayer checkpoint (mp_spire_student/1) and load with WAIT OFF & ON
    with tempfile.TemporaryDirectory(prefix="m2_ckpt_test_") as td:
        m1_path = Path(td) / "mp_student_ema_2.0M_bf16.pt"
        base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
        m1_stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=False))
        with torch.no_grad():
            m1_stu.rel_seat_emb.weight.fill_(0.125)  # simulate trained M1 multi-seat param
        save_mp_student_ema_ckpt(m1_path, m1_stu, tok, meta={"stage": "M1_test"}, bf16_weights=True)

        # Reload with enable_wait=False
        loaded_off, _, _, _, info_m1_off = load_mp_student_from_ckpt(
            m1_path, VOCAB_DIR, mp_cfg=MultiSeatConfig(use_wait_action=False), device="cpu"
        )
        assert info_m1_off["format"] == "mp_spire_student/1"
        assert loaded_off.mp_cfg.use_wait_action is False
        assert float((loaded_off.rel_seat_emb.weight - 0.125).abs().max().item()) < 1e-3

        # Reload with enable_wait=True and initialize wait_logit_bias=-2.0
        loaded_on, _, _, _, info_m1_on = load_mp_student_from_ckpt(
            m1_path, VOCAB_DIR, mp_cfg=MultiSeatConfig(use_wait_action=True), device="cpu"
        )
        assert info_m1_on["format"] == "mp_spire_student/1"
        assert loaded_on.mp_cfg.use_wait_action is True
        apply_wait_logit_bias(loaded_on, -2.0, only_if_zero=True)
        assert abs(float(loaded_on.wait_logit_bias.item()) - (-2.0)) < 1e-6

        # 4C. C's OldCkptPool (bf16, disk-backed, full_modules=True) save / infer_batch_grouped / reload roundtrip
        base_full = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=True))
        stu_full = MultiSeatSpireStudent.from_solo_student(base_full, tok.layout, MultiSeatConfig(use_wait_action=True))
        apply_wait_logit_bias(stu_full, -2.0, only_if_zero=True)
        pool = OldCkptPool(Path(td) / "old_pool", max_size=2, device="cpu", bf16_mem=True)
        pool.add_snapshot(stu_full, step=10, urows=1000)
        pool.add_snapshot(stu_full, step=20, urows=2000)
        assert len(pool) == 2
        # Verify bf16 infer_batch_grouped on full_modules=True (clean_mech + fp32 ActionHead.out!)
        syn_env = SyntheticMpEnv(vocab, max_steps=6)
        c2_ids = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
        s_obs = syn_env.reset(seed=4242, characters=c2_ids, comm_enabled=True)
        s_samp = tok.encode(s_obs.team_frame)
        s_ex = SingleSeatExtras(
            acting_seat=0, n_seats=2, comm_mode=COMM_MODE_ON,
            seat_action_mask=np.ones(s_samp.n_actions, dtype=np.bool_), wait_legal=True,
        )
        grouped_z = pool.infer_batch_grouped([s_samp], [s_ex], [(0, 0)], tok, force_wait_slot=True, bf16=True, use_packed=True)
        assert 0 in grouped_z and bool(np.isfinite(grouped_z[0]).all()), "OldCkptPool bf16 full_modules infer failed!"
        sd = pool.state_dict()
        pool2 = OldCkptPool(Path(td) / "old_pool", max_size=2, device="cpu", bf16_mem=True)
        pool2.load_state_dict(sd, student_template=stu_full, device="cpu")
        assert len(pool2) == 2
        grouped_z2 = pool2.infer_batch_grouped([s_samp], [s_ex], [(0, 1)], tok, force_wait_slot=True, bf16=True, use_packed=True)
        assert 0 in grouped_z2 and bool(np.isfinite(grouped_z2[0]).all())

    # 4D. Verify train_mp_ppo.py CLI defaults match M2-20261209 spec & switches default OFF
    args = build_parser().parse_args([])
    assert args.policy_temp == 0.85
    assert args.vote_policy_temp == 1.5
    assert args.kl_init_beta == 0.15 and args.kl_init_beta_end == 0.05
    assert args.ent_coef_vote == 0.04
    assert args.actor_lr == 1e-5
    assert args.clip_eps == 0.1
    assert args.enable_wait is False and args.wait_logit_bias is None
    assert args.wait_target_prob == 0.025 and args.wait_fallback_bias == -4.0
    assert args.critic_init_from_student is True and args.critic_freeze_backbone is True and args.critic_backbone_lr_scale == 0.1
    assert args.no_value_norm is False
    assert args.reward_mode == "dense_pbrs" and args.loss_reward == -0.1 and args.win_reward == 1.0
    assert args.pbrs_c_combat == 0.01 and args.pbrs_hp_coef == 0.1
    assert args.gae_mode == "global_aec"
    assert args.rollout_mode == "segment"
    assert args.micro_bs == 512 and args.minibatch_size == 4096
    assert (
        args.aux_eps_prob == 0.0
        and args.aux_subopt_prob == 0.0
        and args.aux_old_ckpt_prob == 0.0
        and args.aux_biased_prob == 0.0
        and args.aux_impatient_prob == 0.0
    )
    assert args.seat_choices == "1,2,3,4" and args.seat_probs == "0.10,0.30,0.30,0.30"
    assert args.comm_on_prob == 0.75
    assert args.milestone_urows == 2_000_000
    assert isinstance(args.student_ckpt, str)

    return {
        "pass": True,
        "b2_base_params": info_b2["base_params"],
        "b2_new_mp_params": info_b2["new_mp_params"],
        "m1_reload_ok": True,
        "old_ckpt_pool_roundtrip_ok": True,
        "cli_v2_defaults_ok": True,
    }


# --------------------------------------------------------------------------- Test 5: Packed Critic & Wait Actor Parity


def test_packed_critic_and_wait_actor_parity(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    torch.manual_seed(505)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    actor = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True)).eval()
    critic = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=False)).eval()
    with torch.no_grad():
        for p in actor.mp_parameters():
            p.normal_(0.0, 0.05)
        apply_wait_logit_bias(actor, -2.0, only_if_zero=False)
        torch.nn.init.normal_(critic.encoder.value.v_combat.weight, std=0.1)
        torch.nn.init.normal_(critic.encoder.value.v_run.weight, std=0.1)
        torch.nn.init.normal_(critic.pwin_head.weight, std=0.1)

    samples = []
    extras = []
    privs = []
    n_seats_list = []
    for idx, (ns, c_on, wl) in enumerate([(1, False, False), (2, True, True), (3, False, True), (4, True, False)]):
        env = SyntheticMpEnv(vocab, max_steps=8)
        cids = tuple(int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT", "DEFECT", "REGENT")[:ns])
        obs = env.reset(seed=600 + idx, characters=cids, comm_enabled=c_on)
        samples.append(tok.encode(obs.team_frame))
        n_seats_list.append(ns)
        po = [CommPrivateOption(seat=min(ns - 1, 1), screen_kind=int(Kind.CARD_REWARD), option_kind=0, entity_cat="card", entity_vocab_id=3)] if ns > 1 else []
        privs.append(po)
        extras.append(
            SingleSeatExtras(
                acting_seat=0,
                n_seats=ns,
                comm_mode=COMM_MODE_SOLO if ns == 1 else (COMM_MODE_ON if c_on else COMM_MODE_OFF),
                seat_action_mask=obs.seat_action_mask,
                wait_legal=wl,
                comm_options=po if c_on else [],
            )
        )

    batch = tok.collate(samples)
    max_sh = int(batch["act_mask"].shape[1])
    mp_ex = collate_mp_extras(extras, tok.layout, max_sh, force_wait_slot=True)
    crit_ex = collate_team_critic_extras(n_seats_list, privs, tok.layout)

    with torch.no_grad():
        za_d = actor.policy(batch, mp_ex, bf16=False)
        za_p, _, _ = forward_mp_student_packed(actor, batch, mp_ex, bf16=False)
        co_d = critic.forward(batch, crit_ex, bf16=False)
        co_p = forward_team_critic_packed(critic, batch, crit_ex, bf16=False)

    fin = torch.isfinite(za_d) & torch.isfinite(za_p)
    assert torch.equal(torch.isfinite(za_d), torch.isfinite(za_p))
    actor_diff = float((za_d[fin] - za_p[fin]).abs().max().item())
    critic_v_diff = float((co_d.value - co_p.value).abs().max().item())
    critic_p_diff = float((co_d.pwin_logit - co_p.pwin_logit).abs().max().item())
    assert actor_diff < 1e-4, f"Packed actor (WAIT) mismatch: {actor_diff}"
    assert critic_v_diff < 1e-4 and critic_p_diff < 1e-4, f"Packed critic mismatch: v={critic_v_diff}, pw={critic_p_diff}"

    return {
        "pass": True,
        "actor_wait_packed_max_diff": round(actor_diff, 8),
        "critic_value_packed_max_diff": round(critic_v_diff, 8),
        "critic_pwin_packed_max_diff": round(critic_p_diff, 8),
    }


# --------------------------------------------------------------------------- Test 6: Temp Alignment, Subspace KL & Vote Exploration (Items #1, #2, #8)


def test_temp_alignment_subspace_kl_and_vote_exploration(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    # 1. Exact temperature alignment at policy_temp=0.85 & per-row vote_policy_temp=1.5
    z_raw = torch.tensor([[1.8, -0.4, 0.5, float("-inf")], [0.2, 0.9, -0.1, 0.3]], dtype=torch.float32)
    temps = torch.tensor([0.85, 1.5], dtype=torch.float32)
    torch.manual_seed(601)
    acts, lp_old = sample_actions_and_logp(z_raw, temp=temps)
    cfg = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.15, kl_init_beta_end=0.05, ent_coef=0.002, ent_coef_vote=0.04)
    out_align = compute_mp_ppo_losses(
        z_raw.clone().requires_grad_(True),
        torch.zeros(2),
        torch.zeros(2),
        actions=acts,
        logp_old=lp_old,
        advantages=torch.tensor([1.0, -1.0]),
        returns=torch.zeros(2),
        values_old=torch.zeros(2),
        win_target=torch.zeros(2),
        win_mask=torch.zeros(2, dtype=torch.bool),
        pol_mask=torch.ones(2, dtype=torch.bool),
        val_mask=torch.ones(2, dtype=torch.bool),
        n_replaced=0,
        cfg=cfg,
        behavior_temp=temps,
    )
    assert abs(float(out_align.approx_kl.item())) < 1e-6, f"Temp-aligned approx_kl must be 0, got {out_align.approx_kl.item()}"
    assert float(out_align.clipfrac.item()) == 0.0

    # 2. Subspace conditional Reverse-KL: exempt WAIT / MEND / ally-target / MP-card / vote screens!
    z_ref = torch.tensor(
        [
            [2.0, 0.5, -1.0, 3.0, 4.0],  # row 0: cols 0,1,2 solo; col 3 ally-target (exempt); col 4 WAIT (exempt)
            [1.0, 0.0, -0.5, float("-inf"), float("-inf")],  # row 1: MAP vote screen (kl_step_mask=False!)
        ],
        dtype=torch.float32,
    )
    z_pol = torch.tensor(
        [
            [0.2, 1.5, 0.5, -5.0, 9.0],
            [-2.0, 2.5, 0.3, float("-inf"), float("-inf")],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    kl_act_mask = torch.tensor(
        [
            [True, True, True, False, False],  # cols 3 & 4 exempt!
            [False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    kl_step_mask = torch.tensor([True, False], dtype=torch.bool)
    # Build ref_probs strictly on sub_mask
    sub_ref_z = z_ref.masked_fill(~kl_act_mask, float("-inf"))
    ref_p = torch.where(kl_act_mask, torch.softmax(torch.where(kl_act_mask.any(-1, keepdim=True), sub_ref_z, torch.zeros_like(sub_ref_z)), dim=-1), torch.zeros_like(sub_ref_z))
    cfg_kl = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.15, ent_coef=0.0, ent_coef_vote=0.0)
    out_kl = compute_mp_ppo_losses(
        z_pol,
        torch.zeros(2),
        torch.zeros(2),
        actions=torch.tensor([0, 1]),
        logp_old=torch.zeros(2),
        advantages=torch.zeros(2),  # zero PG so ONLY KL contributes gradient!
        returns=torch.zeros(2),
        values_old=torch.zeros(2),
        win_target=torch.zeros(2),
        win_mask=torch.zeros(2, dtype=torch.bool),
        pol_mask=torch.ones(2, dtype=torch.bool),
        val_mask=torch.ones(2, dtype=torch.bool),
        n_replaced=0,
        cfg=cfg_kl,
        ref_probs=ref_p,
        kl_action_mask=kl_act_mask,
        kl_step_mask=kl_step_mask,
    )
    assert out_kl.n_kl_steps == 1
    assert float(out_kl.kl_init_loss.item()) > 0.05
    out_kl.actor_loss.backward()
    assert z_pol.grad is not None
    # Solo subspace cols [0, 1, 2] MUST have non-zero KL gradient; exempt cols [3, 4] & vote row 1 MUST be exact 0.0!
    assert float(z_pol.grad[0, :3].abs().max().item()) > 1e-4, "Solo subspace actions must get KL gradient!"
    assert float(z_pol.grad[0, 3:].abs().max().item()) == 0.0, f"Exempt actions got non-zero KL grad: {z_pol.grad[0, 3:]}"
    assert float(z_pol.grad[1].abs().max().item()) == 0.0, f"Vote screen row got non-zero KL grad: {z_pol.grad[1]}"

    # 3. Linear beta annealing: 0.15 -> 0.05, NEVER hits 0!
    assert abs(linear_kl_beta(0.0, 0.15, 0.05) - 0.15) < 1e-9
    assert abs(linear_kl_beta(0.5, 0.15, 0.05) - 0.10) < 1e-9
    assert abs(linear_kl_beta(1.0, 0.15, 0.05) - 0.05) < 1e-9
    assert abs(linear_kl_beta(1.5, 0.15, 0.05) - 0.05) < 1e-9

    # 4. Vote screen elevated entropy (ent_coef_vote=0.04 vs ent_coef=0.002)
    z_ent = torch.tensor([[1.5, 0.0, -0.5], [1.5, 0.0, -0.5]], dtype=torch.float32, requires_grad=True)
    vote_m = torch.tensor([False, True], dtype=torch.bool)
    cfg_ent = MpPPOConfig(kl_init_beta=0.0, ent_coef=0.002, ent_coef_vote=0.04)
    out_ent = compute_mp_ppo_losses(
        z_ent,
        torch.zeros(2),
        torch.zeros(2),
        actions=torch.tensor([0, 0]),
        logp_old=torch.zeros(2),
        advantages=torch.zeros(2),
        returns=torch.zeros(2),
        values_old=torch.zeros(2),
        win_target=torch.zeros(2),
        win_mask=torch.zeros(2, dtype=torch.bool),
        pol_mask=torch.ones(2, dtype=torch.bool),
        val_mask=torch.ones(2, dtype=torch.bool),
        n_replaced=0,
        cfg=cfg_ent,
        vote_step_mask=vote_m,
    )
    out_ent.actor_loss.backward()
    assert z_ent.grad is not None
    norm_normal = float(z_ent.grad[0].abs().sum().item())
    norm_vote = float(z_ent.grad[1].abs().sum().item())
    ratio_ent = norm_vote / max(norm_normal, 1e-12)
    assert abs(ratio_ent - (0.04 / 0.002)) < 1e-3, f"Expected 20x vote entropy grad ratio, got {ratio_ent}"

    # Verify is_vote_explore_frame on MAP, SHARED EVENT, solo MAP, and COMBAT
    fb_map = FrameBuilder(msg_type=MsgType.OBS)
    fb_map.glob[G.N_SEATS] = 2
    fb_map.glob[G.KIND] = int(Kind.MAP)
    assert is_vote_explore_frame(parse_frame(fb_map.build(hashes=False), verify_hashes=False)) is True
    fb_map.glob[G.N_SEATS] = 1
    assert is_vote_explore_frame(parse_frame(fb_map.build(hashes=False), verify_hashes=False)) is False
    fb_ev = FrameBuilder(msg_type=MsgType.OBS)
    fb_ev.glob[G.N_SEATS] = 3
    fb_ev.glob[G.KIND] = int(Kind.EVENT)
    fb_ev.glob[G.EVENT_FLAGS] = int(EventFlag.SHARED)
    assert is_vote_explore_frame(parse_frame(fb_ev.build(hashes=False), verify_hashes=False)) is True

    return {
        "pass": True,
        "temp_align_kl": round(float(out_align.approx_kl.item()), 8),
        "subspace_kl": round(float(out_kl.kl_init_loss.item()), 5),
        "exempt_grad_max": 0.0,
        "vote_ent_grad_ratio": round(ratio_ent, 2),
    }


# --------------------------------------------------------------------------- Test 7: WAIT Auto-Calibration & Wait State Features (Item #3)


def test_wait_auto_calibration_and_wait_features(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    torch.manual_seed(707)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True)).eval()

    # Collect 16 real synthetic combat frames with wait_legal=True
    env = SyntheticMpEnv(vocab, max_steps=12)
    cids = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    cal_s = []
    cal_ex = []
    for seed_i in range(16):
        obs = env.reset(seed=7000 + seed_i, characters=cids, comm_enabled=True)
        cal_s.append(tok.encode(obs.team_frame))
        cal_ex.append(
            SingleSeatExtras(
                acting_seat=0,
                n_seats=2,
                comm_mode=COMM_MODE_ON,
                seat_action_mask=obs.seat_action_mask,
                wait_legal=True,
                waiting_rel_seats=(False, True),
                wait_streak=2,
                max_wait_streak=64,
            )
        )

    # Fallback when empty batch
    fb_bias, fb_info = calibrate_wait_logit_bias(stu, [], [], tok, target_prob=0.025, fallback_bias=-4.0)
    assert fb_bias == -4.0 and fb_info["calibrated"] is False

    # Auto-calibrate targeting mean p(WAIT) = 2.5% (default) AND median p(WAIT) = 2.5% at policy_temp=0.85
    cal_bias, cal_info = calibrate_wait_logit_bias(
        stu, cal_s, cal_ex, tok, target_prob=0.025, fallback_bias=-4.0, policy_temp=0.85, use_packed=True
    )
    assert cal_info["calibrated"] is True and cal_info["n_samples"] == 16
    assert abs(cal_info["post_p_wait_mean"] - 0.025) < 0.005, f"Bad calibrated mean p(WAIT): {cal_info}"
    _cb_med, cal_info_med = calibrate_wait_logit_bias(
        stu, cal_s, cal_ex, tok, target_prob=0.025, fallback_bias=-4.0, policy_temp=0.85, use_packed=True, calib_stat="median"
    )
    assert abs(cal_info_med["post_p_wait_median"] - 0.025) < 0.005, f"Bad calibrated median p(WAIT): {cal_info_med}"

    # Verify waiting_rel_seats & wait_streak zero-init layers: 0 delta at init, non-zero once weighted
    batch = tok.collate(cal_s[:1])
    a_pad = int(batch["act_mask"].shape[1])
    ex_w0 = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=2, comm_mode=COMM_MODE_OFF, seat_action_mask=cal_ex[0].seat_action_mask, wait_legal=True, waiting_rel_seats=(False, False), wait_streak=0)],
        tok.layout, a_pad, force_wait_slot=True,
    )
    ex_w1 = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=2, comm_mode=COMM_MODE_OFF, seat_action_mask=cal_ex[0].seat_action_mask, wait_legal=True, waiting_rel_seats=(False, True), wait_streak=10)],
        tok.layout, a_pad, force_wait_slot=True,
    )
    with torch.no_grad():
        z0_init = stu.policy(batch, ex_w0)
        z1_init = stu.policy(batch, ex_w1)
    fin = torch.isfinite(z0_init)
    assert float((z0_init[fin] - z1_init[fin]).abs().max().item()) == 0.0, "Zero-init wait features must not perturb init!"

    with torch.no_grad():
        stu.wait_state_emb.weight.normal_(0.0, 0.2)
        stu.wait_feat_proj.weight.normal_(0.0, 0.2)
        z0_tr = stu.policy(batch, ex_w0)
        z1_tr = stu.policy(batch, ex_w1)
    diff_wait = float((z0_tr[fin] - z1_tr[fin]).abs().max().item())
    assert diff_wait > 1e-4, f"Wait features had no effect after non-zero weights: {diff_wait}"

    return {
        "pass": True,
        "fallback_bias": fb_bias,
        "cal_bias": round(cal_bias, 4),
        "post_p_wait_median": round(cal_info["post_p_wait_median"], 5),
        "wait_feat_sensitivity": round(diff_wait, 5),
    }


# --------------------------------------------------------------------------- Test 8: New Zero-Init Features & comm_intents Removal (Items #4, #7)


def test_new_mp_features_and_comm_intents_removal(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    torch.manual_seed(808)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True)).eval()

    # Item #7: comm_int_proj MUST be completely removed
    assert not hasattr(stu, "comm_int_proj"), "comm_int_proj should be deleted!"

    # Legacy M1 state_dict containing dummy comm_int_proj.* MUST still load cleanly via load_mp_state_dict!
    legacy_sd = {k: v.clone() for k, v in stu.state_dict().items()}
    legacy_sd["comm_int_proj.weight"] = torch.ones(64, 128)
    legacy_sd["comm_int_proj.bias"] = torch.ones(64)
    # Also drop new M2 feature keys to simulate loading an older M1 ckpt!
    for new_k in ("opt_vote_proj.weight", "mend_tgt_proj.weight", "mend_act_emb", "act_tgt_role_emb.weight", "wait_state_emb.weight", "wait_feat_proj.weight"):
        legacy_sd.pop(new_k, None)
    missing, unexpected = stu.load_mp_state_dict(legacy_sd, strict_base=True)
    assert unexpected == [], f"Legacy comm_int_proj.* should be silently ignored, got unexpected={unexpected}"
    assert "opt_vote_proj.weight" in missing, f"Expected opt_vote_proj.weight in missing={missing}"

    def _attach_empty_trailers(fb: FrameBuilder) -> None:
        fb.forecast = np.zeros((0, FORECAST_N_COLS), dtype=np.int64)
        fb.calc = tuple(np.zeros((0, nc), dtype=np.int64) for nc in CALC_N_COLS)
        fb.struct_refs = np.zeros((0, STRUCT_REF_N_COLS), dtype=np.int64)
        fb.pub_v2 = tuple(np.zeros((0, nc), dtype=np.int64) for nc in PUB_V2_N_COLS)

    # Item #4(b): MEND strips CrystalSphereToolType pollution -> all 3 MEND targets (AUX=1,2,3) MUST have IDENTICAL logits at init!
    mend_id = resolve_mend_key_id(vocab)
    chars4 = tuple(int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT", "DEFECT", "REGENT"))
    fb_r = FrameBuilder(msg_type=MsgType.OBS)
    fb_r.vocab_hash = int(vocab.hash)
    fb_r.glob[G.KIND] = int(Kind.REST)
    fb_r.glob[G.N_SEATS] = 4
    fb_r.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
    fb_r.glob[G.ACTING_SEAT] = 0
    fb_r.glob[G.ASCENSION] = 10
    fb_r.glob[G.ACT_ID] = 1
    fb_r.glob[G.TOTAL_FLOOR] = 6
    for s_i, hp_i in enumerate((60, 20, 45, 70)):
        cr = fb_r.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=s_i, pos=s_i, model_id=chars4[s_i], hp=hp_i, max_hp=70, alive=1)
        fb_r.add(Table.SEATS, seat=s_i, character_id=chars4[s_i], creature_row=cr, private_visible=1, alive=1, hp=hp_i, max_hp=70)
    o_m = fb_r.add(Table.OPTIONS, kind=int(OptionKind.REST_OPTION), seat=0, pos=0, key_id=mend_id, flags=0)
    for aux_s in (1, 2, 3):
        fb_r.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_m, tgt_row=-1, aux=aux_s)
    _attach_empty_trailers(fb_r)
    f_rest = parse_frame(fb_r.build(hashes=False), verify_hashes=False)
    s_rest = tok.encode(f_rest)
    b_rest = tok.collate([s_rest])
    ex_rest = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=4, comm_mode=COMM_MODE_OFF, seat_action_mask=np.ones(3, dtype=np.bool_))],
        tok.layout, int(b_rest["act_mask"].shape[1]), force_wait_slot=False,
    )
    with torch.no_grad():
        enc_mend_on = stu._encode_trunk_input_mp(b_rest, ex_rest)
        z_mend_init = stu.policy(b_rest, ex_rest)[0, :3]
        stu_polluted = MultiSeatSpireStudent.from_solo_student(
            stu.base, tok.layout, MultiSeatConfig(use_mend_features=False)
        ).eval()
        enc_mend_off = stu_polluted._encode_trunk_input_mp(b_rest, ex_rest)
    # Because CrystalSphereToolType AUX pollution is stripped & mend_tgt_proj is zero-init, P_act[:3] is EXACTLY 0.0 diff!
    mend_sym_diff = float((enc_mend_on["P_act"][:3] - enc_mend_on["P_act"][:1]).abs().max().item())
    mend_polluted_diff = float((enc_mend_off["P_act"][:3] - enc_mend_off["P_act"][:1]).abs().max().item())
    assert mend_sym_diff == 0.0, f"MEND action P_act still polluted by CrystalSphereToolType: {mend_sym_diff}"
    assert mend_polluted_diff > 1e-3, f"Expected polluted P_act when use_mend_features=False: {mend_polluted_diff}"
    # Once mend_tgt_proj is non-zero, it shifts logits across teammates with different HP (20 vs 45 vs 70)!
    with torch.no_grad():
        stu.mend_tgt_proj.weight.normal_(0.0, 0.25)
        z_mend_trained = stu.policy(b_rest, ex_rest)[0, :3]
    mend_spread = float((z_mend_trained - z_mend_init).abs().max().item())
    assert mend_spread > 1e-3, f"mend_tgt_proj failed to distinguish teammate targets: {z_mend_trained.tolist()}"

    # Item #4(a): Seat-rotated OptionCol.FLAGS bits 7..10 (VOTE_SEAT0..3)
    fb_v0 = FrameBuilder(msg_type=MsgType.OBS)
    fb_v0.vocab_hash = int(vocab.hash)
    fb_v0.glob[G.KIND] = int(Kind.TREASURE)
    fb_v0.glob[G.N_SEATS] = 3
    fb_v0.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
    fb_v0.glob[G.ACTING_SEAT] = 0
    fb_v0.glob[G.ASCENSION] = 10
    fb_v0.glob[G.ACT_ID] = 1
    fb_v0.glob[G.TOTAL_FLOOR] = 9
    for s_i in range(3):
        cr = fb_v0.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=s_i, pos=s_i, model_id=chars4[s_i], hp=60, max_hp=70, alive=1)
        fb_v0.add(Table.SEATS, seat=s_i, character_id=chars4[s_i], creature_row=cr, private_visible=1, alive=1, hp=60, max_hp=70)
    ov_a = fb_v0.add(Table.OPTIONS, kind=int(OptionKind.TREASURE_RELIC), seat=0, pos=0, flags=(1 << 8))  # seat 1 voted opt 0
    ov_b = fb_v0.add(Table.OPTIONS, kind=int(OptionKind.TREASURE_RELIC), seat=0, pos=1, flags=0)
    fb_v0.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=ov_a, tgt_row=-1)
    fb_v0.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=ov_b, tgt_row=-1)
    _attach_empty_trailers(fb_v0)
    b_vote = tok.collate([tok.encode(parse_frame(fb_v0.build(hashes=False), verify_hashes=False))])
    ex_v = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=3, comm_mode=COMM_MODE_OFF, seat_action_mask=np.ones(2, dtype=np.bool_))],
        tok.layout, int(b_vote["act_mask"].shape[1]), force_wait_slot=False,
    )
    with torch.no_grad():
        z_v_before = stu.policy(b_vote, ex_v)[0, :2].clone()
        stu.opt_vote_proj.weight.normal_(0.0, 0.25)
        z_v_after = stu.policy(b_vote, ex_v)[0, :2]
    vote_delta = float((z_v_after - z_v_before).abs().max().item())
    assert vote_delta > 1e-4, f"opt_vote_proj did not affect treasure vote logits: {vote_delta}"

    # Item #4(c): Action target self/ally role embedding (`act_tgt_role_emb`)
    syn_env = SyntheticMpEnv(vocab, max_steps=6)
    obs_c = syn_env.reset(seed=818, characters=chars4[:2], comm_enabled=False)
    b_c = tok.collate([tok.encode(obs_c.team_frame)])
    ex_c = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=2, comm_mode=COMM_MODE_OFF, seat_action_mask=obs_c.seat_action_mask)],
        tok.layout, int(b_c["act_mask"].shape[1]), force_wait_slot=False,
    )
    with torch.no_grad():
        z_role_before = stu.policy(b_c, ex_c)
        stu.act_tgt_role_emb.weight.normal_(0.0, 0.25)
        z_role_after = stu.policy(b_c, ex_c)
    fin_c = torch.isfinite(z_role_before)
    role_delta = float((z_role_after[fin_c] - z_role_before[fin_c]).abs().max().item())
    assert role_delta > 1e-4, f"act_tgt_role_emb did not affect combat logits: {role_delta}"

    return {
        "pass": True,
        "legacy_m1_load_ok": True,
        "mend_init_sym_diff": round(mend_sym_diff, 7),
        "mend_trained_spread": round(mend_spread, 5),
        "vote_flags_delta": round(vote_delta, 5),
        "tgt_role_delta": round(role_delta, 5),
    }


# --------------------------------------------------------------------------- Test 9: Critic Backbone Reuse, ValueNorm & Privileged Teammate Types (Item #5)


def test_critic_backbone_reuse_valuenorm_and_privileged_roles(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    from spire_coop.multiplayer.rl.trainer import _build_critic_optimizer

    torch.manual_seed(909)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True)).eval()

    # 1. Reuse student backbone (`from_student`) — verify cloned encoder weights match & differential LR works
    critic_slow = CentralizedTeamCritic.from_student(stu, tok.layout, catalog, freeze_backbone=False, use_value_norm=True)
    assert critic_slow.cfg.dim == stu.base.cfg.dim
    assert torch.equal(critic_slow.encoder.in_proj.weight, stu.base.in_proj.weight)
    assert torch.equal(next(critic_slow.encoder.blocks[0].parameters()), next(stu.base.blocks[0].parameters()))
    opt_slow = _build_critic_optimizer(critic_slow, lr=1e-4, backbone_lr_scale=0.1, freeze_backbone=False, weight_decay=0.0, use_cuda=False)
    assert len(opt_slow.param_groups) == 2
    assert abs(opt_slow.param_groups[0]["lr"] - 1e-4) < 1e-12
    assert abs(opt_slow.param_groups[1]["lr"] - 1e-5) < 1e-12

    critic_frozen = CentralizedTeamCritic.from_student(stu, tok.layout, catalog, freeze_backbone=True, use_value_norm=True)
    assert all(not p.requires_grad for p in critic_frozen.backbone_parameters())
    assert all(p.requires_grad for p in critic_frozen.head_parameters())
    opt_frozen = _build_critic_optimizer(critic_frozen, lr=1e-4, backbone_lr_scale=0.1, freeze_backbone=True, weight_decay=0.0, use_cuda=False)
    assert len(opt_frozen.param_groups) == 1

    # 2. ValueNorm update / normalize / denormalize / state_dict roundtrip
    vn = critic_slow.value_norm
    assert vn is not None
    rets = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32)
    vn.update(rets)
    normed = vn.normalize(rets)
    denormed = vn.denormalize(normed)
    assert float((denormed - rets).abs().max().item()) < 1e-4
    vn2 = ValueNorm()
    vn2.load_state_dict(vn.state_dict())
    assert abs(float(vn2.mean.item()) - float(vn.mean.item())) < 1e-6

    # 3. Privileged teammate role types injected into Critic ONLY (invisible to Actor!)
    with torch.no_grad():
        critic_slow.teammate_type_proj.weight.normal_(0.0, 0.25)
        critic_slow.acting_seat_emb.weight.normal_(0.0, 0.25)
        critic_slow.encoder.value.v_combat.weight.normal_(0.0, 0.1)
        critic_slow.encoder.value.v_run.weight.normal_(0.0, 0.1)
    env = SyntheticMpEnv(vocab, max_steps=6)
    c3 = tuple(int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT", "DEFECT"))
    obs = env.reset(seed=919, characters=c3, comm_enabled=False)
    tb = tok.collate([tok.encode(obs.team_frame)])
    ce_clean = collate_team_critic_extras(
        [3], [[]], tok.layout,
        acting_seats=[0],
        seat_role_types_list=[(CRITIC_ROLE_CLEAN, CRITIC_ROLE_CLEAN, CRITIC_ROLE_CLEAN)],
        seat_role_eps_list=[(0.0, 0.0, 0.0)],
    )
    ce_noisy = collate_team_critic_extras(
        [3], [[]], tok.layout,
        acting_seats=[0],
        seat_role_types_list=[(CRITIC_ROLE_CLEAN, CRITIC_ROLE_EPS, CRITIC_ROLE_IMPATIENT)],
        seat_role_eps_list=[(0.0, 0.20, 0.0)],
    )
    with torch.no_grad():
        v_clean = critic_slow.forward(tb, ce_clean).value
        v_noisy = critic_slow.forward(tb, ce_noisy).value
    role_v_diff = float((v_clean - v_noisy).abs().max().item())
    assert role_v_diff > 1e-4, f"Privileged teammate types did not affect Critic output: {role_v_diff}"

    return {
        "pass": True,
        "critic_from_student_ok": True,
        "frozen_and_slow_lr_ok": True,
        "valuenorm_roundtrip_ok": True,
        "privileged_role_critic_delta": round(role_v_diff, 5),
    }


# --------------------------------------------------------------------------- Test 10: FCP Stratified Pool, Biased Teammates & NAHT (Item #6)


def test_fcp_stratified_pool_biased_teammates_and_naht(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    torch.manual_seed(1010)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True)).eval()

    # 1. FCP Stratified Permanent Pool retains solo_b2 / m1_final / m2_early / m2_mid / m2_late across FIFO eviction & resume
    with tempfile.TemporaryDirectory(prefix="fcp_pool_test_") as td:
        pool = FCPStratifiedCkptPool(Path(td) / "fcp", max_size=2, device="cpu", bf16_mem=True, keep_on_device=False)
        pool.add_permanent_ckpt("solo_b2", stu, step=0, urows=0)
        pool.add_permanent_ckpt("m1_final", stu, step=0, urows=0)
        captured_early = pool.maybe_capture_m2_stage(stu, urows=1_000_000, step=10, milestones_urows=(1_000_000, 3_500_000, 6_500_000))
        captured_mid = pool.maybe_capture_m2_stage(stu, urows=3_500_000, step=35, milestones_urows=(1_000_000, 3_500_000, 6_500_000))
        captured_late = pool.maybe_capture_m2_stage(stu, urows=6_500_000, step=65, milestones_urows=(1_000_000, 3_500_000, 6_500_000))
        assert captured_early == ["m2_early"] and captured_mid == ["m2_mid"] and captured_late == ["m2_late"]
        # Push 6 rolling FIFO snapshots -> max_size=2 rolling + 5 permanent = 7 total, NONE of the 5 permanent evicted!
        for k in range(6):
            pool.add_snapshot(stu, step=100 + k, urows=7_000_000 + k * 1000)
        assert len(pool) == 7
        assert pool.permanent_tiers == ("solo_b2", "m1_final", "m2_early", "m2_mid", "m2_late")

        st = pool.state_dict()
        pool2 = FCPStratifiedCkptPool(Path(td) / "fcp", max_size=2, device="cpu", bf16_mem=True, keep_on_device=False)
        pool2.load_state_dict(st, student_template=stu, device="cpu")
        assert len(pool2) == 7 and pool2.permanent_tiers == pool.permanent_tiers

    # 2. Zero-cost biased teammates: impatient (never WAIT), greedy_atk (boosts attacks), greedy_def (boosts block)
    rng = np.random.default_rng(1011)
    z_wait_huge = np.array([0.0, 0.0, 10.0], dtype=np.float64)  # col 2 is WAIT with huge logit +10!
    r_imp = SeatRoleSpec(seat=1, is_main=False, aux_type=AUX_BIASED_IMPATIENT)
    imp_waits = sum(
        1 for _ in range(100)
        if select_action_with_aux(z_wait_huge, r_imp, rng, wait_col_idx=2, policy_temp=0.85)[0] == 2
    )
    assert imp_waits == 0, f"Impatient teammate must NEVER pick WAIT, got {imp_waits}/100"

    atk_ids, def_ids = resolve_card_combat_style_ids(catalog)
    assert len(atk_ids) > 100 and len(def_ids) > 50
    z_flat = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    atk_mask = np.array([True, False, False], dtype=np.bool_)
    def_mask = np.array([False, True, False], dtype=np.bool_)
    cfg_b = AuxScheduleConfig(p_current=0.5, p_eps_random=0.0, p_suboptimal=0.0, p_old_ckpt=0.0, p_biased=0.5, biased_logit_delta=2.5)
    r_atk = SeatRoleSpec(seat=1, is_main=False, aux_type=AUX_BIASED_GREEDY_ATK)
    r_def = SeatRoleSpec(seat=1, is_main=False, aux_type=AUX_BIASED_GREEDY_DEF)
    atk_picks = sum(1 for _ in range(200) if select_action_with_aux(z_flat, r_atk, rng, aux_cfg=cfg_b, attack_act_mask=atk_mask, policy_temp=0.85)[0] == 0)
    def_picks = sum(1 for _ in range(200) if select_action_with_aux(z_flat, r_def, rng, aux_cfg=cfg_b, defend_act_mask=def_mask, policy_temp=0.85)[0] == 1)
    assert atk_picks > 140 and def_picks > 140, f"Biased teammates did not shift picks: atk={atk_picks}/200 def={def_picks}/200"

    # 3. NAHT random-k clean AI count spans all k in {1..4}
    cfg_naht = AuxScheduleConfig(p_current=0.2, p_eps_random=0.2, p_suboptimal=0.1, p_old_ckpt=0.2, p_biased=0.3, naht_random_k=True)
    k_counts: set[int] = set()
    for _ in range(120):
        roles = sample_episode_roles(4, rng, cfg_naht, n_old_ckpts=3)
        k_clean = sum(1 for r in roles if r.aux_type == AUX_CURRENT)
        k_counts.add(k_clean)
    assert k_counts == {1, 2, 3, 4}, f"NAHT random-k must cover {{1,2,3,4}}, got {sorted(k_counts)}"

    return {
        "pass": True,
        "fcp_permanent_tiers": list(pool2.permanent_tiers),
        "impatient_waits": imp_waits,
        "greedy_atk_picks_200": atk_picks,
        "greedy_def_picks_200": def_picks,
        "naht_k_values": sorted(k_counts),
    }


# --------------------------------------------------------------------------- Test 11: Eval ZSC & Collaboration Telemetry + PBRS Interface Hook (Item #9 + PBRS)


def test_eval_zsc_telemetry_and_pbrs_hook(vocab: Vocab) -> dict[str, Any]:
    from spire_coop.evaluation.mp_gate import (
        compute_behavior_telemetry,
        evaluate_m2_paired_gate,
        evaluate_zsc_partner_records,
        format_gate_markdown,
    )

    # 1. Verify all 4 base + 6 collaboration telemetry metrics + ZSC report + Markdown rendering
    recs_cand = [
        {
            "n_seats": 2, "seed": "S0", "comm_enabled": True, "lineup": ["IRONCLAD", "SILENT"], "outcome": "win",
            "env_decisions": 100, "combat_decisions": 60, "wait_legal_decisions": 40, "wait_actions": 2,
            "treasure_rounds": 2, "treasure_collisions": 1,
            "rest_decisions": 4, "mend_actions": 1, "mend_target_hp_ratios": [0.35],
            "potion_self_uses": 3, "potion_ally_uses": 1, "potion_enemy_uses": 2,
            "pre_vuln_tm_attacks_before": 1, "pre_vuln_tm_attacks_after": 3,
            "vuln_events": 2, "vuln_events_with_followup": 2,
            "vuln_order_opps": 4, "vuln_order_yields": 3, "vuln_order_waits": 2, "vuln_order_preempt_atks": 1,
            "fresh_vuln_opps": 5, "fresh_vuln_plays": 4, "fresh_vuln_prob_sum": 3.5,
            "fresh_weak_opps": 4, "fresh_weak_plays": 2, "fresh_weak_prob_sum": 1.8,
            "team_buff_tgt_checks": 4, "team_buff_tgt_valid": 3,
            "ally_target_prob_spreads": [0.15, 0.35],
            "wait_followed_steps": 4, "wait_productive_steps": 3,
        },
        {
            "n_seats": 2, "seed": "S1", "comm_enabled": True, "lineup": ["DEFECT", "REGENT"], "outcome": "loss",
            "env_decisions": 100, "combat_decisions": 60, "wait_legal_decisions": 40, "wait_actions": 0,
            "treasure_rounds": 2, "treasure_collisions": 0,
            "rest_decisions": 4, "mend_actions": 1, "mend_target_hp_ratios": [0.65],
            "potion_self_uses": 1, "potion_ally_uses": 3, "potion_enemy_uses": 0,
            "pre_vuln_tm_attacks_before": 1, "pre_vuln_tm_attacks_after": 3,
            "vuln_events": 2, "vuln_events_with_followup": 1,
            "vuln_order_opps": 4, "vuln_order_yields": 1, "vuln_order_waits": 0, "vuln_order_preempt_atks": 3,
            "fresh_vuln_opps": 5, "fresh_vuln_plays": 2, "fresh_vuln_prob_sum": 2.5,
            "fresh_weak_opps": 4, "fresh_weak_plays": 2, "fresh_weak_prob_sum": 2.2,
            "team_buff_tgt_checks": 4, "team_buff_tgt_valid": 4,
            "ally_target_prob_spreads": [0.25],
            "wait_followed_steps": 1, "wait_productive_steps": 1,
        },
    ]
    bt = compute_behavior_telemetry(recs_cand)
    assert abs(bt["wait_rate_legal"] - (2 / 80)) < 1e-6
    assert abs(bt["treasure_collision_rate"] - 0.25) < 1e-6
    assert abs(bt["mend_rate_on_rest"] - 0.25) < 1e-6
    assert abs(bt["mend_target_hp_mean"] - 0.50) < 1e-6
    assert abs(bt["potion_self_frac_of_friendly"] - 0.50) < 1e-6
    assert abs(bt["potion_ally_frac_of_friendly"] - 0.50) < 1e-6
    assert abs(bt["pre_vuln_attack_waste_rate"] - 0.25) < 1e-6
    assert abs(bt["vuln_same_turn_followup_rate"] - 0.75) < 1e-6
    assert abs(bt["vuln_order_yield_rate"] - 0.50) < 1e-6
    assert abs(bt["fresh_vuln_play_rate"] - 0.60) < 1e-6
    assert abs(bt["fresh_weak_play_rate"] - 0.50) < 1e-6
    assert abs(bt["team_buff_target_valid_rate"] - (7 / 8)) < 1e-6
    assert abs(bt["ally_target_prob_spread_med"] - 0.25) < 1e-6
    assert abs(bt["wait_productive_rate"] - 0.80) < 1e-6

    zsc_b2 = evaluate_zsc_partner_records(recs_cand, partner_mode="frozen_b2", label_cand="m2", self_play_wr=0.60)
    zsc_imp = evaluate_zsc_partner_records(recs_cand, partner_mode="impatient_no_wait", label_cand="m2", self_play_wr=0.60)
    assert zsc_b2["win_rate"] == 0.5 and abs(zsc_b2["delta_vs_self_pp"] - (-10.0)) < 1e-6
    assert zsc_imp["win_rate"] == 0.5 and abs(zsc_imp["delta_vs_self_pp"] - (-10.0)) < 1e-6

    cand_map = {(2, True, r["seed"]): r for r in recs_cand}
    rep = evaluate_m2_paired_gate(cand_map, cand_map, label_cand="m2", label_base="m1")
    rep["zsc_eval"] = {"frozen_b2": zsc_b2, "impatient_no_wait": zsc_imp}
    md = format_gate_markdown(rep)
    assert "Collaboration & Behavior Telemetry" in md
    assert "Pre-Vuln attack waste rate" in md and "WAIT productive rate" in md
    assert "Partner Generalization" in md and "frozen_b2" in md and "impatient_no_wait" in md and "Delta vs Self" in md

    # 2. Verify PBRS interface hook telescoping invariance: sum_t gamma^t * (gamma*Phi_{t+1} - Phi_t) == -Phi_0
    gamma = 0.99
    tr = TeamCombatPotentialTracker(team_hp_coef=0.5, enemy_hp_coef=0.5, gamma=gamma)
    env = SyntheticMpEnv(vocab, max_steps=10)
    c2 = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    obs = env.reset(seed=1111, characters=c2)
    phi0 = tr.reset(obs.team_frame)
    disc_sum = 0.0
    for t in range(12):
        legal = np.flatnonzero(obs.seat_action_mask)
        nxt, _r, term, trunc, _info = env.step(int(legal[0]))
        f_t = tr.step(None if (term or trunc or nxt is None) else nxt.team_frame, terminal=(term or trunc or nxt is None))
        disc_sum += (gamma ** t) * f_t
        if term or trunc or nxt is None:
            break
        obs = nxt
    assert abs(disc_sum - (-phi0)) < 1e-5, f"PBRS telescoping violated: disc_sum={disc_sum}, -phi0={-phi0}"

    return {
        "pass": True,
        "wait_rate_legal": bt["wait_rate_legal"],
        "treasure_collision_rate": bt["treasure_collision_rate"],
        "mend_target_hp_mean": bt["mend_target_hp_mean"],
        "potion_ally_frac": bt["potion_ally_frac_of_friendly"],
        "pbrs_telescoping_err": round(abs(disc_sum - (-phi0)), 8),
    }


# --------------------------------------------------------------------------- Test 12: Collaboration Addendum (PBRS, 5 Coop Features, GAE Switch, p_impatient, Catalog)


def test_addendum_pbrs_coop_features_gae_and_catalog(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    from spire_coop.multiplayer.distill.rollout import compute_global_aec_gae, compute_mp_gae

    def _attach_empty_trailers(fb: FrameBuilder) -> None:
        fb.forecast = np.zeros((0, FORECAST_N_COLS), dtype=np.int64)
        fb.calc = tuple(np.zeros((0, nc), dtype=np.int64) for nc in CALC_N_COLS)
        fb.struct_refs = np.zeros((0, STRUCT_REF_N_COLS), dtype=np.int64)
        fb.pub_v2 = tuple(np.zeros((0, nc), dtype=np.int64) for nc in PUB_V2_N_COLS)

    c_ic = int(vocab["character"].index["IRONCLAD"])
    c_si = int(vocab["character"].index["SILENT"])
    chars2 = (c_ic, c_si)

    def _mk_combat_frame(
        *,
        floor: int = 1,
        in_combat: bool = True,
        seat_hps: tuple[tuple[int, int], ...] = ((70, 70), (60, 60)),
        enemies: Sequence[tuple[int, int, int, int, int]] = ((1, 0, 100, 100, 1),),  # (model_id, pos, hp, max_hp, alive)
        terminal_result: int | None = None,
    ) -> Any:
        fb = FrameBuilder(msg_type=(MsgType.TERMINAL if terminal_result is not None else MsgType.OBS))
        fb.vocab_hash = int(vocab.hash)
        fb.glob[G.KIND] = int(Kind.TERMINAL if terminal_result is not None else (Kind.COMBAT if in_combat else Kind.REWARD))
        fb.glob[G.IN_COMBAT] = int(in_combat and terminal_result is None)
        fb.glob[G.N_SEATS] = len(seat_hps)
        fb.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
        fb.glob[G.ACTING_SEAT] = 0
        fb.glob[G.ASCENSION] = 10
        fb.glob[G.ACT_ID] = 1
        fb.glob[G.TOTAL_FLOOR] = floor
        fb.glob[G.PLAYERS_ALIVE] = sum(1 for hp, _ in seat_hps if hp > 0)
        if terminal_result is not None:
            fb.result = int(terminal_result)
            fb.flags |= 1  # Flag.TERMINAL
            fb.glob[G.TERMINAL_REASON] = int(TerminalReason.WIN if terminal_result == int(Result.WIN) else TerminalReason.DEATH)
        for si, (hp, mhp) in enumerate(seat_hps):
            cid_s = chars2[si % 2]
            cr = fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=si, pos=si, model_id=cid_s, hp=hp, max_hp=mhp, alive=int(hp > 0))
            fb.add(Table.SEATS, seat=si, character_id=cid_s, creature_row=cr, private_visible=1, alive=int(hp > 0), hp=hp, max_hp=mhp, energy=3, max_energy=3)
        for mid, pos, hp, mhp, al in enemies:
            fb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=pos, model_id=mid, hp=hp, max_hp=mhp, alive=al, hittable=al)
        if terminal_result is None:
            fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
            fb.add(Table.MAP_NODES, row=0, col=0)
        _attach_empty_trailers(fb)
        return parse_frame(fb.build(hashes=False), verify_hashes=False)

    # 1. Addendum #1: UnifiedCoopPBRSTracker — ALL 5 required invariants!
    gamma = 0.99
    rooms = RoomIds.from_vocab(vocab)
    tr = UnifiedCoopPBRSTracker(
        rooms, c_combat=0.01, hp_coef=0.1, elite_bonus=0.02, boss_bonus=0.10, win_reward=1.0, loss_reward=-0.1, gamma=gamma
    )
    f0 = _mk_combat_frame(floor=1, in_combat=True, enemies=((1, 0, 100, 100, 1),))
    phi0 = tr.reset(f0)
    assert abs(tr.phi_prog - 0.0) < 1e-8 and abs(tr.phi_hp - 0.1) < 1e-8

    # (a) WAIT cannot farm reward: 10 consecutive WAITs leave Phi unchanged & F <= 0
    shaping_trace: list[float] = []
    for _ in range(10):
        rw_w, sh_w, _ = tr.step(f0, is_wait=True)
        assert sh_w <= 0.0 and rw_w <= 0.0, f"WAIT produced positive PBRS reward: rw={rw_w}, sh={sh_w}"
        assert abs(tr.phi - phi0) < 1e-8, "WAIT must leave Phi unchanged!"
        shaping_trace.append(sh_w)

    # (b) Enemy damage -> enemy heal -> enemy re-damage cancels cleanly under telescoping (no heal farming!)
    f_dmg = _mk_combat_frame(floor=1, in_combat=True, enemies=((1, 0, 50, 100, 1),))
    f_heal = _mk_combat_frame(floor=1, in_combat=True, enemies=((1, 0, 100, 100, 1),))
    _, sh_d1, _ = tr.step(f_dmg)
    _, sh_h1, _ = tr.step(f_heal)
    _, sh_d2, _ = tr.step(f_dmg)
    # Direct discounted sum of damage+heal cycle vs staying at f0 is strictly negative (time discount loss only)
    heal_cycle = sh_d1 + gamma * sh_h1
    assert heal_cycle < 0.0, f"Enemy damage+heal loop must not farm positive reward, got {heal_cycle}"
    shaping_trace.extend([sh_d1, sh_h1, sh_d2])

    # (c) Summoned minion added mid-combat MUST NOT alter denominator H_0 or Phi_prog!
    phi_prog_before_summon = tr.phi_prog
    f_summon = _mk_combat_frame(floor=1, in_combat=True, enemies=((1, 0, 50, 100, 1), (2, 1, 80, 80, 1)))
    _, sh_sum, _ = tr.step(f_summon)
    assert abs(tr.phi_prog - phi_prog_before_summon) < 1e-8, (
        f"Summoned enemy altered Phi_prog: {phi_prog_before_summon} -> {tr.phi_prog}"
    )
    shaping_trace.append(sh_sum)

    # (d) Combat victory across floors has ZERO cliff (initial enemy at 0 HP -> exit combat, CombatsWon 0 -> 1)
    f_kill_end = _mk_combat_frame(floor=1, in_combat=True, enemies=((1, 0, 0, 100, 0), (2, 1, 80, 80, 1)))
    _, sh_k, _ = tr.step(f_kill_end)
    phi_prog_at_kill = tr.phi_prog  # should be c_combat * 1.0 == 0.01
    assert abs(phi_prog_at_kill - 0.01) < 1e-8
    f_ooc_won = _mk_combat_frame(floor=2, in_combat=False, enemies=())
    _, sh_exit, _ = tr.step(f_ooc_won)
    assert tr.combats_won == 1
    assert abs(tr.phi_prog - phi_prog_at_kill) < 1e-8, (
        f"Combat victory cliff detected: phi_prog {phi_prog_at_kill} -> {tr.phi_prog}"
    )
    shaping_trace.extend([sh_k, sh_exit])

    # (e) Strict potential difference telescoping to terminal: sum_t gamma^t * sh_t == -Phi_0!
    f_term_win = _mk_combat_frame(floor=2, in_combat=False, enemies=(), terminal_result=int(Result.WIN))
    rw_term, sh_term, out_term = tr.step(f_term_win)
    assert out_term.finished and abs((rw_term - sh_term) - 1.0) < 1e-5
    shaping_trace.append(sh_term)
    disc_sum = sum((gamma ** t) * s_t for t, s_t in enumerate(shaping_trace))
    assert abs(disc_sum - (-phi0)) < 1e-5, f"Strict PBRS telescoping failed: disc={disc_sum}, -phi0={-phi0}"

    # 2. Addendum #6: Multiplayer-local MpCoopCatalog fixes all 6 habit.py-missed Weak cards & 2 Guard cards
    coop_cat = build_mp_coop_catalog(vocab, catalog)
    for w_name in ("HOBBLING_SHOT", "MALAISE", "NAIL", "PUTREFY", "THE_EMPRESS", "UPPERCUT"):
        wid = int(vocab["card"].index[w_name])
        assert wid in coop_cat.weak_apply_cards, f"Missing weak card in MpCoopCatalog: {w_name}"
    for g_name in ("LIFT", "INTERCEPT", "DEMONIC_SHIELD", "CONSTELLATION"):
        gid = int(vocab["card"].index[g_name])
        assert gid in coop_cat.ally_guard_cards, f"Missing ally guard card in MpCoopCatalog: {g_name}"
    assert len(coop_cat.mp_only_cards) == 43, f"Expected 43 MultiplayerOnly cards, got {len(coop_cat.mp_only_cards)}"

    # 3. Addendum #2: All 5 new zero-init features (0 at init, strictly 0 on n_seats==1 even when non-zero, responsive on MP, packed==dense)
    torch.manual_seed(1212)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True)).eval()
    crit = CentralizedTeamCritic.from_student(stu, tok.layout, catalog, freeze_backbone=False, use_value_norm=True).eval()

    for pname in ("ally_combat_summary_proj", "wait_synergy_proj", "enemy_mp_scale_proj", "seat_deck_profile_proj"):
        assert float(getattr(stu, pname).weight.abs().max().item()) == 0.0, f"{pname} not zero-init!"
    assert float(crit.critic_wait_proj.weight.abs().max().item()) == 0.0, "critic_wait_proj not zero-init!"

    bash_id = int(vocab["card"].index["BASH"])
    strike_id = int(vocab["card"].index["STRIKE_IRONCLAD"])
    # 1-seat frame with BASH + STRIKE + ENEMY
    fb_s1 = FrameBuilder(msg_type=MsgType.OBS)
    fb_s1.vocab_hash = int(vocab.hash)
    fb_s1.glob[G.KIND] = int(Kind.COMBAT)
    fb_s1.glob[G.IN_COMBAT] = 1
    fb_s1.glob[G.N_SEATS] = 1
    fb_s1.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
    fb_s1.glob[G.ACTING_SEAT] = 0
    fb_s1.glob[G.ASCENSION] = 10
    fb_s1.glob[G.ACT_ID] = 1
    fb_s1.glob[G.TOTAL_FLOOR] = 2
    fb_s1.glob[G.PLAYERS_ALIVE] = 1
    cr0 = fb_s1.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=c_ic, hp=60, max_hp=70, alive=1)
    fb_s1.add(Table.SEATS, seat=0, character_id=c_ic, creature_row=cr0, private_visible=1, alive=1, hp=60, max_hp=70, energy=3, max_energy=3)
    er0 = fb_s1.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=1, hp=80, max_hp=80, alive=1, hittable=1)
    c0 = fb_s1.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=strike_id, energy_cost=1, hand_flags=1)
    fb_s1.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=0, count=2, card_id=bash_id, energy_cost=2)
    fb_s1.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0, tgt_row=er0)
    fb_s1.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    fb_s1.add(Table.MAP_NODES, row=0, col=0)
    _attach_empty_trailers(fb_s1)
    b_s1 = tok.collate([tok.encode(parse_frame(fb_s1.build(hashes=False), verify_hashes=False))])
    ex_s1 = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=1, comm_mode=COMM_MODE_SOLO, seat_action_mask=np.ones(2, dtype=np.bool_), wait_legal=False)],
        tok.layout, int(b_s1["act_mask"].shape[1]), force_wait_slot=True,
    )
    ce_s1 = collate_team_critic_extras([1], [[]], tok.layout, acting_seats=[0], waiting_seats_list=[(True,)])

    # 2-seat frame with ally playable BASH + self STRIKE + enemy
    fb_s2 = FrameBuilder(msg_type=MsgType.OBS)
    fb_s2.vocab_hash = int(vocab.hash)
    fb_s2.glob[G.KIND] = int(Kind.COMBAT)
    fb_s2.glob[G.IN_COMBAT] = 1
    fb_s2.glob[G.N_SEATS] = 2
    fb_s2.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
    fb_s2.glob[G.ACTING_SEAT] = 0
    fb_s2.glob[G.ASCENSION] = 10
    fb_s2.glob[G.ACT_ID] = 1
    fb_s2.glob[G.TOTAL_FLOOR] = 2
    fb_s2.glob[G.PLAYERS_ALIVE] = 2
    for si in range(2):
        cr = fb_s2.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=si, pos=si, model_id=chars2[si], hp=60, max_hp=70, alive=1)
        fb_s2.add(Table.SEATS, seat=si, character_id=chars2[si], creature_row=cr, private_visible=1, alive=1, hp=60, max_hp=70, energy=3, max_energy=3, ready_to_end_turn=0)
    er2 = fb_s2.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=1, hp=140, max_hp=140, alive=1, hittable=1)
    c2_0 = fb_s2.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=strike_id, energy_cost=1, hand_flags=1)
    fb_s2.add(Table.CARDS, zone=int(Zone.HAND), seat=1, pos=0, count=1, card_id=bash_id, energy_cost=2, hand_flags=1)
    fb_s2.add(Table.CARDS, zone=int(Zone.DECK), seat=1, pos=0, count=2, card_id=bash_id, energy_cost=2)
    fb_s2.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c2_0, tgt_row=er2)
    fb_s2.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    fb_s2.add(Table.MAP_NODES, row=0, col=0)
    _attach_empty_trailers(fb_s2)
    b_s2 = tok.collate([tok.encode(parse_frame(fb_s2.build(hashes=False), verify_hashes=False))])
    ex_s2 = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=2, comm_mode=COMM_MODE_ON, seat_action_mask=np.ones(2, dtype=np.bool_), wait_legal=True, waiting_rel_seats=(False, False))],
        tok.layout, int(b_s2["act_mask"].shape[1]), force_wait_slot=True,
    )
    ce_s2_w0 = collate_team_critic_extras([2], [[]], tok.layout, acting_seats=[0], waiting_seats_list=[(False, False)])
    ce_s2_w1 = collate_team_critic_extras([2], [[]], tok.layout, acting_seats=[0], waiting_seats_list=[(False, True)])

    with torch.no_grad():
        z_s1_before = stu.policy(b_s1, ex_s1)
        z_s2_before = stu.policy(b_s2, ex_s2)
        v_s1_before = crit.forward(b_s1, ce_s1).value

        # Perturb EACH of the 4 actor coop layers individually -> 1-seat MUST stay bit-exact 0.0, 2-seat MUST respond!
        coop_deltas: dict[str, float] = {}
        for pname in ("ally_combat_summary_proj", "wait_synergy_proj", "enemy_mp_scale_proj", "seat_deck_profile_proj"):
            layer = getattr(stu, pname)
            layer.weight.normal_(0.0, 0.3)
            z_s1_after = stu.policy(b_s1, ex_s1)
            fin1 = torch.isfinite(z_s1_before)
            d1 = float((z_s1_after[fin1] - z_s1_before[fin1]).abs().max().item())
            assert d1 == 0.0, f"{pname} leaked into n_seats==1 output: max_diff={d1}"
            z_s2_after = stu.policy(b_s2, ex_s2)
            fin2 = torch.isfinite(z_s2_before)
            d2 = float((z_s2_after[fin2] - z_s2_before[fin2]).abs().max().item())
            assert d2 > 1e-4, f"{pname} had no effect on 2-seat frame: d2={d2}"
            coop_deltas[pname] = round(d2, 5)
            z_s2_before = z_s2_after

        # Packed vs dense parity with ALL 4 actor coop layers non-zero!
        z_s2_packed, _, _ = forward_mp_student_packed(stu, b_s2, ex_s2, bf16=False)
        fin2 = torch.isfinite(z_s2_before)
        actor_pack_diff = float((z_s2_packed[fin2] - z_s2_before[fin2]).abs().max().item())
        assert actor_pack_diff < 1e-4, f"Packed vs dense actor parity violated with coop layers: {actor_pack_diff}"

        # Critic critic_wait_proj: 0 on n_seats==1 even when non-zero, responsive on 2-seat, packed==dense!
        crit.critic_wait_proj.weight.normal_(0.0, 0.3)
        crit.encoder.value.v_combat.weight.normal_(0.0, 0.1)
        crit.encoder.value.v_run.weight.normal_(0.0, 0.1)
        v_s1_a = crit.forward(b_s1, ce_s1).value
        ce_s1_nowait = collate_team_critic_extras([1], [[]], tok.layout, acting_seats=[0], waiting_seats_list=[(False,)])
        v_s1_b = crit.forward(b_s1, ce_s1_nowait).value
        assert float((v_s1_a - v_s1_b).abs().max().item()) == 0.0, "critic_wait_proj leaked into n_seats==1!"

        v_w0 = crit.forward(b_s2, ce_s2_w0).value
        v_w1 = crit.forward(b_s2, ce_s2_w1).value
        crit_wait_delta = float((v_w1 - v_w0).abs().max().item())
        assert crit_wait_delta > 1e-4, f"critic_wait_proj had no effect on 2-seat critic: {crit_wait_delta}"
        v_w1_pack = forward_team_critic_packed(crit, b_s2, ce_s2_w1, bf16=False).value
        crit_pack_diff = float((v_w1_pack - v_w1).abs().max().item())
        assert crit_pack_diff < 1e-4, f"Packed vs dense critic parity violated with critic_wait_proj: {crit_pack_diff}"

    # 4. Addendum #3: GAE mode switch (`per_seat` vs `global_aec`), proving WAIT inherits teammate follow-up in `per_seat`
    # Trajectory: t=0 seat 0 WAITs (r=0.0, V=0.1), t=1 seat 1 applies Vuln (r=0.2, V=0.4), t=2 seat 0 attacks & wins (r=1.0, V=0.8)
    seats_g = np.array([0, 1, 0], dtype=np.int64)
    rews_g = np.array([0.0, 0.2, 1.0], dtype=np.float32)
    vals_g = np.array([0.1, 0.4, 0.8], dtype=np.float32)
    g_g, l_g = 0.9, 0.5
    adv_ps, ret_ps = compute_mp_gae(seats_g, rews_g, vals_g, terminated=True, gamma=g_g, lam=l_g, gae_mode="per_seat")
    adv_ga, ret_ga = compute_mp_gae(seats_g, rews_g, vals_g, terminated=True, gamma=g_g, lam=l_g, gae_mode="global_aec")
    # Hand-calc per_seat for seat 0 (indices 0 -> 2, aggregating intervening teammate reward r[1]=0.2):
    #   t=2: delta_2 = 1.0 - 0.8 = 0.2 -> A_2 = 0.2
    #   t=0: r_agg = 0.0 + 0.2 = 0.2; delta_0 = 0.2 + 0.9*0.8 - 0.1 = 0.82; A_0 = 0.82 + 0.9*0.5*0.2 = 0.91
    assert abs(float(adv_ps[2]) - 0.2) < 1e-5
    assert abs(float(adv_ps[0]) - 0.91) < 1e-5, f"per_seat WAIT adv mismatch: {adv_ps[0]} vs 0.91"
    # Hand-calc global_aec (t=2 -> 1 -> 0):
    #   d2 = 1.0 - 0.8 = 0.2 -> A2 = 0.2
    #   d1 = 0.2 + 0.9*0.8 - 0.4 = 0.52 -> A1 = 0.52 + 0.45*0.2 = 0.61
    #   d0 = 0.0 + 0.9*0.4 - 0.1 = 0.26 -> A0 = 0.26 + 0.45*0.61 = 0.5345
    assert abs(float(adv_ga[2]) - 0.2) < 1e-5
    assert abs(float(adv_ga[1]) - 0.61) < 1e-5
    assert abs(float(adv_ga[0]) - 0.5345) < 1e-5, f"global_aec adv mismatch: {adv_ga[0]} vs 0.5345"
    # Confirm compute_global_aec_gae matches compute_mp_gae(..., gae_mode='global_aec')
    adv_ga2, _ = compute_global_aec_gae(rews_g, vals_g, terminated=True, gamma=g_g, lam=l_g)
    assert float(np.max(np.abs(adv_ga - adv_ga2))) < 1e-6

    # 5. Addendum #4: Dedicated `p_impatient` auxiliary sampling (15-20% biased_impatient)
    rng_imp = np.random.default_rng(1213)
    cfg_imp = AuxScheduleConfig(
        p_current=0.80, p_eps_random=0.0, p_suboptimal=0.0, p_old_ckpt=0.0, p_biased=0.0, p_impatient=0.20
    )
    imp_cnt = 0
    tot_aux = 0
    for _ in range(400):
        roles = sample_episode_roles(4, rng_imp, cfg_imp, n_old_ckpts=0)
        for r in roles:
            if r.is_main:
                continue
            tot_aux += 1
            if r.aux_type == AUX_BIASED_IMPATIENT:
                imp_cnt += 1
    imp_frac = imp_cnt / max(1, tot_aux)
    assert 0.14 <= imp_frac <= 0.26, f"p_impatient=0.20 sampled {imp_frac:.3f} (out of expected band)"

    return {
        "pass": True,
        "pbrs_telescoping_err": round(abs(disc_sum - (-phi0)), 8),
        "pbrs_heal_cycle": round(heal_cycle, 6),
        "pbrs_combats_won": tr.combats_won,
        "coop_cat_weak_cnt": len(coop_cat.weak_apply_cards),
        "coop_cat_mp_only_cnt": len(coop_cat.mp_only_cards),
        "coop_feature_deltas": coop_deltas,
        "critic_wait_delta": round(crit_wait_delta, 5),
        "actor_pack_diff": round(actor_pack_diff, 7),
        "critic_pack_diff": round(crit_pack_diff, 7),
        "gae_per_seat_wait_adv": round(float(adv_ps[0]), 5),
        "gae_global_aec_wait_adv": round(float(adv_ga[0]), 5),
        "p_impatient_sampled_frac": round(imp_frac, 4),
    }


# --------------------------------------------------------------------------- Test 13: Real C# SpireHost 2-Seat & 4-Seat E2E Smoke + Resume


import pytest


@pytest.mark.real_host
def test_real_spirehost_m2_2seat_and_4seat_e2e_smoke(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    if not (HOST_CMD_MAC and Path(HOST_CMD_MAC).is_file()):
        pytest.skip("Set SPIRE_HOST_CMD to run real-host M2 2/4-seat smoke.")
    """End-to-end real C# SpireHost smoke for 2-seat and 4-seat (Mac CPU, OMP_NUM_THREADS=1, <=7 procs).

    Runs full `train_mp_ppo.py` multiprocess `MpPPOEnvPool` pipeline:
      - Phase M2-V0 value warmup (actor frozen, verifies EV rises!)
      - Phase M2-PPO (PPO clip + initial-policy Reverse-KL anchor, verifies finite losses!)
      - Resume from `latest_resume_state.pt` for additional PPO update(s)
      - Also verifies real B2 73.7M `spire_student_ema_12.3M_bf16.pt` loads & runs 1 update on real SpireHost!
    """
    assert Path(HOST_CMD_MAC).exists(), f"Missing real SpireHost script: {HOST_CMD_MAC}"
    py_bin = sys.executable
    reports: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="mp_m2_e2e_smoke_") as td:
        td_p = Path(td)
        # Create a compact M1-format student ckpt (mp_spire_student/1) so multi-update 2-seat & 4-seat
        # runs with full V0 warmup + PPO + resume finish quickly on 1-thread Mac CPU!
        compact_ckpt = td_p / "compact_m1_init_bf16.pt"
        torch.manual_seed(606)
        base_c = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=True))
        stu_c = MultiSeatSpireStudent.from_solo_student(base_c, tok.layout, MultiSeatConfig(use_wait_action=False))
        save_mp_student_ema_ckpt(compact_ckpt, stu_c, tok, meta={"stage": "M1_compact_smoke"}, bf16_weights=True)

        for n_seats in (2, 4):
            out_dir = td_p / f"run_s{n_seats}"
            t0 = time.perf_counter()
            # Run 1: V0 value warmup (3 steps -> EV rises) + 2 PPO updates
            # Mac process cap: workers=1 x envs=1 => 1 worker python + 1 C# SpireHost!
            cmd1 = [
                py_bin,
                str(_HERE / "train_mp_ppo.py"),
                "--student-ckpt", str(compact_ckpt),
                "--vocab-dir", str(VOCAB_DIR),
                "--host-cmd", HOST_CMD_MAC,
                "--out-dir", str(out_dir),
                "--workers", "1",
                "--envs-per-worker", "1",
                "--stagger-sec", "0.0",
                "--seat-choices", str(n_seats),
                "--seat-probs", "1.0",
                "--comm-on-prob", "0.75",
                "--ascension", "10",
                "--max-host-steps", "45",
                "--reward-mode", "terminal",
                "--win-reward", "1.0",
                "--loss-reward", "-1.0",
                "--step-cap-as-loss",
                "--gamma", "0.98",
                "--value-warmup-steps", "3",
                "--value-warmup-max-steps", "3",
                "--value-warmup-ev-threshold", "0.99",
                "--value-warmup-batch-steps", "60",
                "--value-warmup-epochs", "3",
                "--value-warmup-lr", "1e-3",
                "--value-warmup-rollout-mode", "episode",
                "--value-norm-init-episodes", "2",
                "--rollout-mode", "segment",
                "--target-urows", "5000",
                "--rollout-steps", "40",
                "--minibatch-size", "20",
                "--micro-bs", "10",
                "--ppo-epochs", "2",
                "--max-steps", "2",
                "--lr-warmup-steps", "0",
                "--actor-lr", "2e-4",
                "--critic-lr", "1e-3",
                "--clip-eps", "0.1",
                "--kl-init-beta", "0.2",
                "--critic-dim", "64",
                "--critic-layers", "2",
                "--critic-heads", "4",
                "--critic-ffn", "128",
                "--milestone-urows", "1000000",
                "--save-every-sec", "0",
                "--device", "cpu",
                "--seed", str(20261209 + n_seats * 100),
            ]
            r1 = subprocess.run(cmd1, capture_output=True, text=True, timeout=300)
            assert r1.returncode == 0, f"[{n_seats}-seat] M2 run1 failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}"

            resume_pt = out_dir / "ckpts/latest_resume_state.pt"
            final_pt = out_dir / "ckpts/mp_ppo_student_ema_final_bf16.pt"
            assert resume_pt.is_file() and final_pt.is_file(), f"[{n_seats}-seat] Missing ckpts!"

            # Run 2: Resume from latest_resume_state.pt for 1 more PPO update (step 2 -> step 3, skipping V0!)
            cmd2 = list(cmd1)
            cmd2[cmd2.index("--max-steps") + 1] = "1"
            cmd2.extend(["--resume-ckpt", str(resume_pt)])
            r2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=300)
            assert r2.returncode == 0, f"[{n_seats}-seat] M2 resume failed:\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}"

            jl_lines = (out_dir / "train_mp_m2.jsonl").read_text(encoding="utf-8").strip().splitlines()
            recs = [json.loads(ln) for ln in jl_lines]
            v0_recs = [r for r in recs if r["phase"] == "v0"]
            ppo_recs = [r for r in recs if r["phase"] == "ppo"]
            assert len(v0_recs) == 3, f"[{n_seats}-seat] Expected 3 V0 steps (not re-run on resume), got {len(v0_recs)}"
            assert [r["step"] for r in ppo_recs] == [1, 2, 3], (
                f"[{n_seats}-seat] Expected PPO steps [1, 2, 3] across resume, got {[r['step'] for r in ppo_recs]}"
            )
            assert ppo_recs[2]["urows"] > ppo_recs[1]["urows"] > ppo_recs[0]["urows"]

            # Verify all losses finite + new episode-V0 / segment-PPO / adv_raw / train_wr_s* telemetry
            for r in v0_recs:
                assert np.isfinite(r["vf_loss"]) and np.isfinite(r["win_bce"]) and np.isfinite(r["critic_gnorm"])
                assert r.get("v0_rollout_mode") == "episode" and bool(r.get("v0_use_mc")) is True
            for r in ppo_recs:
                for k in ("pg_loss", "kl_init", "vf_loss", "win_bce", "entropy", "approx_kl", "ev_batch", "adv_raw_mean", "adv_raw_std"):
                    assert np.isfinite(r[k]), f"[{n_seats}-seat] Non-finite {k}={r[k]}"
                assert r.get("rollout_mode") == "segment"
                assert f"train_wr_s{n_seats}" in r and r[f"train_wr_s{n_seats}"] is not None

            # Verify Reverse-KL anchor is live and finite once actor updates move away from pi_0
            assert max(float(r["kl_init"]) for r in ppo_recs) > 0.0, (
                f"[{n_seats}-seat] Expected positive kl_init after actor updates, got {[r['kl_init'] for r in ppo_recs]}"
            )

            # Verify EV rises during warmup/training!
            ev_start = float(v0_recs[0]["ev_pre"])
            ev_peak = max(
                [float(r["ev_post"]) for r in v0_recs]
                + [float(r["ev_pre"]) for r in v0_recs[1:]]
                + [float(r["ev_batch"]) for r in ppo_recs]
            )
            assert ev_peak > ev_start, f"[{n_seats}-seat] EV did not rise: start={ev_start}, peak={ev_peak}"

            # Verify final EMA ckpt reloads cleanly via load_mp_student_from_ckpt
            reloaded, _, _, _, r_info = load_mp_student_from_ckpt(final_pt, VOCAB_DIR, device="cpu")
            assert r_info["format"] == "mp_spire_student/1"
            del reloaded

            reports[f"s{n_seats}"] = {
                "wall_s": round(time.perf_counter() - t0, 2),
                "v0_steps": len(v0_recs),
                "v0_ev_pre": [r["ev_pre"] for r in v0_recs],
                "v0_ev_post": [r["ev_post"] for r in v0_recs],
                "ppo_steps": [r["step"] for r in ppo_recs],
                "ppo_urows": [r["urows"] for r in ppo_recs],
                "ppo_ev_batch": [r["ev_batch"] for r in ppo_recs],
                "ppo_kl_init": [r["kl_init"] for r in ppo_recs],
                "ppo_pg_loss": [r["pg_loss"] for r in ppo_recs],
                "ev_start": ev_start,
                "ev_peak": ev_peak,
                "resume_ok": True,
            }

        # Real B2 73.7M checkpoint (spire_student_ema_12.3M_bf16.pt) 1-update real SpireHost 2-seat verification
        b2_out = td_p / "run_b2_s2"
        t_b2 = time.perf_counter()
        cmd_b2 = [
            py_bin,
            str(_HERE / "train_mp_ppo.py"),
            "--student-ckpt", str(DEFAULT_B2_INIT_CKPT),
            "--vocab-dir", str(VOCAB_DIR),
            "--host-cmd", HOST_CMD_MAC,
            "--out-dir", str(b2_out),
            "--workers", "1",
            "--envs-per-worker", "1",
            "--stagger-sec", "0.0",
            "--seat-choices", "2",
            "--seat-probs", "1.0",
            "--comm-on-prob", "0.75",
            "--ascension", "10",
            "--max-host-steps", "20",
            "--reward-mode", "terminal",
            "--step-cap-as-loss",
            "--value-warmup-steps", "1",
            "--value-warmup-max-steps", "1",
            "--value-warmup-rollout-mode", "episode",
            "--value-norm-init-episodes", "1",
            "--value-warmup-batch-steps", "8",
            "--value-warmup-epochs", "1",
            "--rollout-steps", "8",
            "--minibatch-size", "8",
            "--micro-bs", "4",
            "--ppo-epochs", "1",
            "--max-steps", "1",
            "--no-critic-init-from-student",
            "--critic-dim", "64",
            "--critic-layers", "2",
            "--critic-heads", "4",
            "--critic-ffn", "128",
            "--milestone-urows", "1000000",
            "--save-every-sec", "0",
            "--device", "cpu",
            "--seed", "20261299",
        ]
        rb2 = subprocess.run(cmd_b2, capture_output=True, text=True, timeout=300)
        assert rb2.returncode == 0, f"[B2-73M s2] failed:\nSTDOUT:\n{rb2.stdout}\nSTDERR:\n{rb2.stderr}"
        b2_recs = [json.loads(ln) for ln in (b2_out / "train_mp_m2.jsonl").read_text(encoding="utf-8").strip().splitlines()]
        assert len(b2_recs) == 2 and b2_recs[0]["phase"] == "v0" and b2_recs[1]["phase"] == "ppo"
        assert np.isfinite(b2_recs[1]["pg_loss"]) and np.isfinite(b2_recs[1]["kl_init"])
        reports["b2_73m_s2"] = {
            "wall_s": round(time.perf_counter() - t_b2, 2),
            "v0_vf_loss": b2_recs[0]["vf_loss"],
            "ppo_pg_loss": b2_recs[1]["pg_loss"],
            "ppo_kl_init": b2_recs[1]["kl_init"],
            "ppo_urows": b2_recs[1]["urows"],
        }

        # Combined ALL-FEATURES M2 real C# SpireHost smoke for 2-seat and 4-seat!
        # Enables: auto-calibrated WAIT, policy_temp=0.85, vote_policy_temp=1.5, subspace KL (0.15->0.05),
        # ent_coef_vote=0.04, critic_init_from_student + ValueNorm, FCP stratified pool + biased teammates + NAHT.
        # Strict Mac cap: workers=1 x envs=1 => 1 game (1 worker python + 1 SpireHost).
        for n_seats in (2, 4):
            w_out = td_p / f"run_wait_aux_s{n_seats}"
            t_w = time.perf_counter()
            cmd_w = [
                py_bin,
                str(_HERE / "train_mp_ppo.py"),
                "--student-ckpt", str(compact_ckpt),
                "--vocab-dir", str(VOCAB_DIR),
                "--host-cmd", HOST_CMD_MAC,
                "--out-dir", str(w_out),
                "--workers", "1",
                "--envs-per-worker", "1",
                "--stagger-sec", "0.0",
                "--seat-choices", str(n_seats),
                "--seat-probs", "1.0",
                "--comm-on-prob", "0.75",
                "--ascension", "10",
                "--max-host-steps", "40",
                "--reward-mode", "dense_pbrs",
                "--pbrs-c-combat", "0.01",
                "--pbrs-hp-coef", "0.1",
                "--win-reward", "1.0",
                "--loss-reward", "-0.1",
                "--gae-mode", "per_seat",
                "--step-cap-as-loss",
                "--gamma", "0.98",
                "--policy-temp", "0.85",
                "--vote-policy-temp", "1.5",
                "--ent-coef-vote", "0.04",
                "--enable-wait",
                "--wait-calib-samples", "8",
                "--wait-calib-max-rounds", "25",
                "--aux-eps-prob", "0.15",
                "--aux-subopt-prob", "0.10",
                "--aux-biased-prob", "0.10",
                "--aux-impatient-prob", "0.15",
                "--aux-old-ckpt-prob", "0.25",
                "--naht-random-k",
                "--fcp-m2-milestones-urows", "20,50,100",
                "--old-ckpt-pool-size", "2",
                "--old-ckpt-snapshot-interval", "1",
                "--critic-init-from-student",
                "--critic-backbone-lr-scale", "0.1",
                "--value-warmup-steps", "1",
                "--value-warmup-max-steps", "1",
                "--value-warmup-rollout-mode", "episode",
                "--value-norm-init-episodes", "1",
                "--value-warmup-batch-steps", "20",
                "--value-warmup-epochs", "1",
                "--target-urows", "5000",
                "--rollout-steps", "25",
                "--minibatch-size", "16",
                "--micro-bs", "8",
                "--ppo-epochs", "1",
                "--max-steps", "2",
                "--lr-warmup-steps", "0",
                "--actor-lr", "1e-4",
                "--critic-lr", "1e-3",
                "--clip-eps", "0.1",
                "--kl-init-beta", "0.15",
                "--kl-init-beta-end", "0.05",
                "--kl-mp-actions-beta", "0.05",
                "--milestone-urows", "1000000",
                "--save-every-sec", "0",
                "--device", "cpu",
                "--seed", str(20261300 + n_seats * 17),
            ]
            rw = subprocess.run(cmd_w, capture_output=True, text=True, timeout=300)
            assert rw.returncode == 0, f"[all-feat s{n_seats}] failed:\nSTDOUT:\n{rw.stdout}\nSTDERR:\n{rw.stderr}"
            # Verify startup WAIT calibration ran & FCP stratified pool saved bf16 snapshots to disk!
            cal_json = w_out / "wait_calibration.json"
            assert cal_json.is_file(), f"[all-feat s{n_seats}] Missing wait_calibration.json!"
            cal_rep = json.loads(cal_json.read_text(encoding="utf-8"))
            pool_dir = w_out / "ckpts/old_pool"
            pool_files = list(pool_dir.glob("*.pt"))
            assert len(pool_files) >= 2, f"[all-feat s{n_seats}] Expected FCP permanent + rolling snapshots in {pool_dir}"
            resume_w = w_out / "ckpts/latest_resume_state.pt"
            cmd_w2 = list(cmd_w)
            cmd_w2[cmd_w2.index("--max-steps") + 1] = "1"
            cmd_w2.extend(["--resume-ckpt", str(resume_w)])
            rw2 = subprocess.run(cmd_w2, capture_output=True, text=True, timeout=300)
            assert rw2.returncode == 0, f"[all-feat s{n_seats}] resume failed:\nSTDOUT:\n{rw2.stdout}\nSTDERR:\n{rw2.stderr}"
            w_recs = [json.loads(ln) for ln in (w_out / "train_mp_m2.jsonl").read_text(encoding="utf-8").strip().splitlines()]
            w_ppo = [r for r in w_recs if r["phase"] == "ppo"]
            assert [r["step"] for r in w_ppo] == [1, 2, 3]
            for r in w_ppo:
                for k in ("pg_loss", "kl_init", "kl_beta", "vf_loss", "win_bce", "entropy", "approx_kl", "wait_rate_legal", "wait_logit_bias"):
                    assert np.isfinite(r[k]), f"[all-feat s{n_seats}] Non-finite {k}={r[k]}"
            assert "m1_final" in w_ppo[-1]["fcp_tiers"] and "m2_early" in w_ppo[-1]["fcp_tiers"], (
                f"[all-feat s{n_seats}] Missing FCP permanent tiers: {w_ppo[-1]['fcp_tiers']}"
            )
            reports[f"all_features_s{n_seats}"] = {
                "wall_s": round(time.perf_counter() - t_w, 2),
                "ppo_steps": [r["step"] for r in w_ppo],
                "ppo_urows": [r["urows"] for r in w_ppo],
                "replaced_steps": [r["n_replaced_steps"] for r in w_ppo],
                "wait_calib_bias": round(float(cal_rep["bias"]), 4),
                "wait_calib_ok": bool(cal_rep["calibrated"]),
                "wait_rate_legal": [r["wait_rate_legal"] for r in w_ppo],
                "fcp_tiers": w_ppo[-1]["fcp_tiers"],
                "old_pool_files": len(pool_files),
                "resume_ok": True,
            }

    return {"pass": True, **reports}


# --------------------------------------------------------------------------- Test 13: Real M1 4.0M & B2 12.3M FCP File Loading + Loaders Regression


@pytest.mark.real_weights
def test_real_ckpt_fcp_and_loaders(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    if not (REAL_M1_4M_CKPT.is_file() and REAL_B2_CKPT.is_file()):
        pytest.skip("Set SPIRE_MP_CKPT and SPIRE_SOLO_CKPT to run real checkpoint FCP loader test.")
    """Regression test for real G4 M1 (`mp_spire_student/1`) & B2 (`spire_e2e_student/1`) file loading.

    Guards against regressions like `_extract_student_sd_from_ckpt_file` misclassifying real M1
    milestone checkpoints (`multi_seat_config` + `state_dict`) as solo checkpoints and prepending
    a bogus `base.` prefix (`base.base.*`).
    """
    m1_path = REAL_M1_4M_CKPT
    b2_path = Path(DEFAULT_B2_INIT_CKPT)
    assert m1_path.is_file(), f"Missing real M1 4.0M checkpoint: {m1_path}"
    assert b2_path.is_file(), f"Missing real B2 12.3M checkpoint: {b2_path}"

    # 1. Load real M1 4.0M into M2 MultiSeatSpireStudent (enable_wait=True)
    mp_cfg = MultiSeatConfig(use_wait_action=True)
    stu_m1, tok_m1, _, cat_m1, info_m1 = load_mp_student_from_ckpt(
        m1_path, VOCAB_DIR, mp_cfg=mp_cfg, device="cpu"
    )
    assert info_m1["format"] == "mp_spire_student/1"
    assert info_m1["base_params"] == 70_629_177
    assert info_m1["new_mp_params"] == 1_918_465
    m1_comm_opt_norm = float(stu_m1.comm_opt_proj.weight.norm().item())
    assert m1_comm_opt_norm > 0.5, f"Expected trained M1 comm_opt_proj weight, got norm={m1_comm_opt_norm}"
    assert float(stu_m1.opt_vote_proj.weight.abs().max().item()) == 0.0, "New M2 zero-init layer must stay 0.0!"

    # 2. Direct `_extract_student_sd_from_ckpt_file` verification on BOTH real ckpts
    sd_m1 = _extract_student_sd_from_ckpt_file(m1_path, stu_m1)
    sd_b2 = _extract_student_sd_from_ckpt_file(b2_path, stu_m1)
    for label, sd in (("m1_4.0M", sd_m1), ("b2_12.3M", sd_b2)):
        bad_prefix = [k for k in sd if k.startswith("base.base.")]
        assert not bad_prefix, f"[{label}] Double base.base. prefix detected: {bad_prefix[:5]}"
        assert "base.act_norm.weight" in sd, f"[{label}] Missing base.act_norm.weight"
        assert not any(k.startswith("comm_int_proj.") for k in sd), f"[{label}] Obsolete comm_int_proj leaked!"
    assert float(sd_m1["comm_opt_proj.weight"].float().norm().item()) > 0.5
    assert float(sd_b2["comm_opt_proj.weight"].float().abs().max().item()) == 0.0

    # 3. Complete FCP `add_permanent_ckpt` file path + grouped inference + disk resume roundtrip
    syn_env = SyntheticMpEnv(vocab, max_steps=6)
    c2_ids = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    s_obs = syn_env.reset(seed=4242, characters=c2_ids, comm_enabled=True)
    s_samp = tok_m1.encode(s_obs.team_frame)
    s_ex = SingleSeatExtras(
        acting_seat=0,
        n_seats=2,
        comm_mode=COMM_MODE_ON,
        seat_action_mask=np.ones(s_samp.n_actions, dtype=np.bool_),
        wait_legal=True,
    )
    with tempfile.TemporaryDirectory(prefix="m2_real_fcp_reg_") as td:
        pool_dir = Path(td) / "old_pool"
        pool = FCPStratifiedCkptPool(
            pool_dir=pool_dir, max_size=4, device="cpu", bf16_mem=True, keep_on_device=False
        )
        p_b2 = pool.add_permanent_ckpt("solo_b2", b2_path, student_template=stu_m1)
        p_m1 = pool.add_permanent_ckpt("m1_final", m1_path, student_template=stu_m1)
        assert p_b2 is not None and p_b2.is_file()
        assert p_m1 is not None and p_m1.is_file()
        assert len(pool) == 2 and pool.permanent_tiers == ("solo_b2", "m1_final")

        # Untrained-WAIT legacy tiers (solo_b2, m1_final) MUST clamp wait_logit_bias == 0.0 -> -1e4
        for idx_t, name_t in ((0, "solo_b2"), (1, "m1_final")):
            wb_val = float(pool._get_eval_model(idx_t).wait_logit_bias.item())
            assert abs(wb_val - (-1e4)) < 32.0 and np.isfinite(wb_val), (
                f"[{name_t}] expected wait_logit_bias ~ -1e4, got {wb_val}"
            )

        # M2 snapshot tiers (permanent m2_early + rolling FIFO) with non-zero bias MUST stay untouched
        with torch.no_grad():
            stu_m1.wait_logit_bias.fill_(-2.0)
        pool.add_permanent_ckpt("m2_early", stu_m1, step=50, urows=1_000_000)
        pool.add_snapshot(stu_m1, step=60, urows=1_200_000)
        assert len(pool) == 4 and pool.permanent_tiers == ("solo_b2", "m1_final", "m2_early")
        wb_m2_early = float(pool._get_eval_model(2).wait_logit_bias.item())
        wb_roll = float(pool._get_eval_model(3).wait_logit_bias.item())
        assert abs(wb_m2_early - (-2.0)) < 1e-2, f"m2_early wait_logit_bias was altered: {wb_m2_early}"
        assert abs(wb_roll - (-2.0)) < 1e-2, f"rolling snapshot wait_logit_bias was altered: {wb_roll}"
        with torch.no_grad():
            stu_m1.wait_logit_bias.zero_()

        def _p_wait(z_row: np.ndarray) -> float:
            assert bool(np.isfinite(z_row).all()), f"Non-finite logits: {z_row}"
            z64 = z_row.astype(np.float64)
            z64 = z64 - float(np.max(z64))
            ex = np.exp(z64)
            probs = ex / float(np.sum(ex))
            assert bool(np.isfinite(probs).all()), f"NaN/Inf softmax probs: {probs}"
            return float(probs[-1])

        # Grouped inference across solo_b2 (0), m1_final (1), m2_early (2), rolling (3) in BOTH fp32 and bf16
        z_fp32 = pool.infer_batch_grouped(
            [s_samp] * 4, [s_ex] * 4, [(0, 0), (1, 1), (2, 2), (3, 3)], tok_m1,
            force_wait_slot=True, bf16=False, use_packed=True,
        )
        p_wait_b2_fp32 = _p_wait(z_fp32[0])
        p_wait_m1_fp32 = _p_wait(z_fp32[1])
        p_wait_m2_fp32 = _p_wait(z_fp32[2])
        p_wait_roll_fp32 = _p_wait(z_fp32[3])
        assert p_wait_b2_fp32 < 1e-6, f"solo_b2 fp32 p(WAIT)={p_wait_b2_fp32} >= 1e-6"
        assert p_wait_m1_fp32 < 1e-6, f"m1_final fp32 p(WAIT)={p_wait_m1_fp32} >= 1e-6"
        assert p_wait_m2_fp32 > 1e-4, f"m2_early fp32 p(WAIT) unexpectedly suppressed: {p_wait_m2_fp32}"
        assert abs(p_wait_roll_fp32 - p_wait_m2_fp32) < 1e-5
        b2_vs_m1_diff = float(np.max(np.abs(z_fp32[0][:-1] - z_fp32[1][:-1])))
        assert b2_vs_m1_diff > 1e-3, f"Expected solo_b2 and m1_final action logits to differ, got {b2_vs_m1_diff}"

        z_bf16 = pool.infer_batch_grouped(
            [s_samp] * 4, [s_ex] * 4, [(0, 0), (1, 1), (2, 2), (3, 3)], tok_m1,
            force_wait_slot=True, bf16=True, use_packed=True,
        )
        p_wait_b2_bf16 = _p_wait(z_bf16[0])
        p_wait_m1_bf16 = _p_wait(z_bf16[1])
        p_wait_m2_bf16 = _p_wait(z_bf16[2])
        assert p_wait_b2_bf16 < 1e-6, f"solo_b2 bf16 p(WAIT)={p_wait_b2_bf16} >= 1e-6"
        assert p_wait_m1_bf16 < 1e-6, f"m1_final bf16 p(WAIT)={p_wait_m1_bf16} >= 1e-6"
        assert p_wait_m2_bf16 > 1e-4, f"m2_early bf16 p(WAIT) unexpectedly suppressed: {p_wait_m2_bf16}"

        # Full state_dict -> load_state_dict roundtrip from disk (preserves both -1e4 clamp & M2 -2.0 bias)
        st = pool.state_dict()
        pool2 = FCPStratifiedCkptPool(
            pool_dir=pool_dir, max_size=4, device="cpu", bf16_mem=True, keep_on_device=False
        )
        pool2.load_state_dict(st, student_template=stu_m1, device="cpu")
        assert len(pool2) == 4 and pool2.permanent_tiers == ("solo_b2", "m1_final", "m2_early")
        z_rt = pool2.infer_batch_grouped(
            [s_samp] * 3, [s_ex] * 3, [(0, 0), (1, 1), (2, 2)], tok_m1,
            force_wait_slot=True, bf16=False, use_packed=True,
        )
        assert _p_wait(z_rt[0]) < 1e-6 and _p_wait(z_rt[1]) < 1e-6 and _p_wait(z_rt[2]) > 1e-4
        rt_diff = max(
            float(np.max(np.abs(z_rt[0] - z_fp32[0]))),
            float(np.max(np.abs(z_rt[1] - z_fp32[1]))),
            float(np.max(np.abs(z_rt[2] - z_fp32[2]))),
        )
        assert rt_diff < 1e-5, f"FCP disk roundtrip logit mismatch: {rt_diff}"

    # 4. Critic-from-student, ref policy pi_0, and both evaluators on real M1 4.0M
    ref_stu = _make_ref_student(stu_m1, device="cpu", bf16=False)
    critic = CentralizedTeamCritic.from_student(
        stu_m1, tok_m1.layout, cat_m1, freeze_backbone=False, use_value_norm=True
    )
    assert sum(p.numel() for p in ref_stu.parameters()) == info_m1["total_params"]
    assert critic.n_params > 70_000_000

    import spire_coop.evaluation.mp_batched as _eb
    import spire_coop.evaluation.mp_zeroshot as _ez

    bp_m1 = _eb.BatchedStudentPolicy(m1_path, VOCAB_DIR, device="cpu", bf16=False, use_packed=True, comm_enabled=True, enable_wait=False)
    zs_m1 = _ez.StudentPolicyAdapter(m1_path, VOCAB_DIR, device="cpu", comm_enabled=True, enable_wait=False)
    assert bp_m1.ckpt_format == "mp_spire_student/1" and zs_m1.ckpt_format == "mp_spire_student/1"

    return {
        "pass": True,
        "m1_total_params": info_m1["total_params"],
        "m1_comm_opt_norm": round(m1_comm_opt_norm, 4),
        "fcp_tiers": ["solo_b2", "m1_final", "m2_early"],
        "p_wait_b2_bf16": p_wait_b2_bf16,
        "p_wait_m1_bf16": p_wait_m1_bf16,
        "p_wait_m2_early_bf16": round(p_wait_m2_bf16, 4),
        "b2_vs_m1_logit_diff": round(b2_vs_m1_diff, 4),
        "fcp_roundtrip_max_diff": round(rt_diff, 8),
        "critic_from_student_params": int(critic.n_params),
        "eval_loaders_ok": True,
    }


# --------------------------------------------------------------------------- Test 14: Truncated-Segment GAE, PBRS Cut-Invariance, Frozen Critic & WAIT Bias


def test_segment_gae_pbrs_frozen_critic_and_wait_bias(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    """Covers G4 structural fixes (#1 truncated-segment GAE & PBRS, #2 zero-bwd frozen critic, #3 WAIT bias)."""
    # 14A. Segment GAE == full-episode GAE identically when segment length >= episode length (both modes)
    seats_ep = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    rews_ep = np.array([0.01, 0.02, 0.0, -0.01, 0.03, 1.0], dtype=np.float32)
    vals_ep = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
    for gm in ("per_seat", "global_aec"):
        a_full, r_full = compute_mp_gae(seats_ep, rews_ep, vals_ep, gae_mode=gm, terminated=True, gamma=0.9, lam=0.8, bootstrap_value=0.0)
        a_seg, r_seg = compute_mp_gae(seats_ep, rews_ep, vals_ep, gae_mode=gm, terminated=True, gamma=0.9, lam=0.8, bootstrap_value=99.0)
        assert float(np.max(np.abs(a_full - a_seg))) == 0.0 and float(np.max(np.abs(r_full - r_seg))) == 0.0

    # 14B. Hand-calculated truncated-segment bootstrap (per_seat with per-seat + global fallback, AND global_aec)
    # Segment steps: t=0(s0), t=1(s1), t=2(s2), t=3(s0)  (truncated: terminated=False, gamma=0.9, lam=0.8, gl=0.72)
    # rewards:       0.1,     0.2,     0.3,     0.4
    # values:        1.0,     1.1,     1.2,     1.3
    # bootstrap_values_by_seat = {0: 2.0, 1: 2.5}, fallback global bootstrap_value = 3.0 (used by seat 2!)
    # Hand calculation (per_seat):
    #   Seat 0 (t=0, t=3):
    #     t=3 (last of s0): r_acc = r[3] = 0.4, boot=2.0 -> d3 = 0.4 + 0.9*2.0 - 1.3 = 0.9, A[3] = 0.9
    #     t=0: r_acc = r[0]+r[1]+r[2] = 0.6, v_next=1.3 -> d0 = 0.6 + 0.9*1.3 - 1.0 = 0.77, A[0] = 0.77 + 0.72*0.9 = 1.418
    #   Seat 1 (t=1 only):
    #     t=1: r_acc = r[1]+r[2]+r[3] = 0.9, boot=2.5 -> A[1] = 0.9 + 0.9*2.5 - 1.1 = 2.05
    #   Seat 2 (t=2 only, NOT in by_seat -> falls back to global V=3.0!):
    #     t=2: r_acc = r[2]+r[3] = 0.7, boot=3.0 -> A[2] = 0.7 + 0.9*3.0 - 1.2 = 2.2
    s_tr = np.array([0, 1, 2, 0], dtype=np.int64)
    r_tr = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    v_tr = np.array([1.0, 1.1, 1.2, 1.3], dtype=np.float32)
    a_ps_tr, ret_ps_tr = compute_mp_gae(
        s_tr, r_tr, v_tr,
        gae_mode="per_seat", terminated=False, gamma=0.9, lam=0.8,
        bootstrap_value=3.0, bootstrap_values_by_seat={0: 2.0, 1: 2.5},
    )
    exp_ps = np.array([1.418, 2.05, 2.2, 0.9], dtype=np.float32)
    err_ps_boot = float(np.max(np.abs(a_ps_tr - exp_ps)))
    assert err_ps_boot < 1e-5, f"per_seat truncated bootstrap mismatch: got={a_ps_tr} exp={exp_ps}"
    assert float(np.max(np.abs(ret_ps_tr - (exp_ps + v_tr)))) < 1e-5

    # Hand calculation (global_aec, bootstrap_value=3.0):
    #   t=3: d3 = 0.4 + 0.9*3.0 - 1.3 = 1.80 -> A[3] = 1.80
    #   t=2: d2 = 0.3 + 0.9*1.3 - 1.2 = 0.27 -> A[2] = 0.27 + 0.72*1.80 = 1.566
    #   t=1: d1 = 0.2 + 0.9*1.2 - 1.1 = 0.18 -> A[1] = 0.18 + 0.72*1.566 = 1.30752
    #   t=0: d0 = 0.1 + 0.9*1.1 - 1.0 = 0.09 -> A[0] = 0.09 + 0.72*1.30752 = 1.0314144
    a_aec_tr, ret_aec_tr = compute_mp_gae(
        s_tr, r_tr, v_tr,
        gae_mode="global_aec", terminated=False, gamma=0.9, lam=0.8, bootstrap_value=3.0,
    )
    exp_aec = np.array([1.0314144, 1.30752, 1.566, 1.80], dtype=np.float32)
    err_aec_boot = float(np.max(np.abs(a_aec_tr - exp_aec)))
    assert err_aec_boot < 1e-5, f"global_aec truncated bootstrap mismatch: got={a_aec_tr} exp={exp_aec}"
    assert float(np.max(np.abs(ret_aec_tr - (exp_aec + v_tr)))) < 1e-5

    # 14C. PBRS telescoping invariance under arbitrary segment truncation cuts
    from spire_coop.multiplayer.env.env_adapter import UnifiedCoopPBRSTracker
    gamma_p = 0.9998
    rooms_p = RoomIds.from_vocab(vocab)
    chars2_p = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    tracker = UnifiedCoopPBRSTracker(
        rooms_p, c_combat=0.01, hp_coef=0.1, win_reward=1.0, loss_reward=-0.1, gamma=gamma_p
    )
    def _mk_f(in_cmb: bool, fl: int, e_hp: int, s_hp: int, term_res: int | None = None):
        fb = FrameBuilder(msg_type=(MsgType.TERMINAL if term_res is not None else MsgType.OBS))
        fb.vocab_hash = int(vocab.hash)
        fb.glob[G.KIND] = int(Kind.TERMINAL if term_res is not None else (Kind.COMBAT if in_cmb else Kind.REWARD))
        fb.glob[G.IN_COMBAT] = int(in_cmb and term_res is None)
        fb.glob[G.N_SEATS] = 2
        fb.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
        fb.glob[G.ACTING_SEAT] = 0
        fb.glob[G.ASCENSION] = 10
        fb.glob[G.ACT_ID] = 1
        fb.glob[G.TOTAL_FLOOR] = fl
        fb.glob[G.PLAYERS_ALIVE] = 2
        if term_res is not None:
            fb.result = int(term_res)
            fb.flags |= 1
            fb.glob[G.TERMINAL_REASON] = int(TerminalReason.WIN if term_res == int(Result.WIN) else TerminalReason.DEATH)
        for sk in (0, 1):
            cr = fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=sk, pos=sk, model_id=chars2_p[sk], hp=s_hp, max_hp=80, alive=1)
            fb.add(Table.SEATS, seat=sk, character_id=chars2_p[sk], creature_row=cr, private_visible=1, alive=1, hp=s_hp, max_hp=80, energy=3, max_energy=3)
        fb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=1, hp=e_hp, max_hp=100, alive=int(e_hp > 0), hittable=int(e_hp > 0))
        if term_res is None:
            fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
            fb.add(Table.MAP_NODES, row=0, col=0)
        return parse_frame(fb.build(hashes=False), verify_hashes=False)

    frames = [
        _mk_f(True, 1, 100, 80),
        _mk_f(True, 1, 70, 80),   # attack
        _mk_f(True, 1, 70, 80),   # WAIT (unchanged)
        _mk_f(True, 1, 80, 72),   # enemy heal + dmg player
        _mk_f(True, 1, 20, 72),   # ally burst
        _mk_f(False, 1, 0, 72),   # combat won!
        _mk_f(False, 2, 0, 72, term_res=int(Result.WIN)),
    ]
    tracker.reset(frames[0])
    phi0 = tracker.phi
    step_rws = []
    for f_next in frames[1:]:
        rw, _cid, _out = tracker.step(f_next)
        step_rws.append(rw)
    # Cut into 3 arbitrary segments [0:2], [2:4], [4:6] and compare discounted sum against full episode & exact theory!
    segs = [step_rws[0:2], step_rws[2:4], step_rws[4:6]]
    flat_from_segs = [r for seg in segs for r in seg]
    disc_full = sum((gamma_p ** t) * r for t, r in enumerate(step_rws))
    disc_segs = sum((gamma_p ** t) * r for t, r in enumerate(flat_from_segs))
    # Exact theory: terminal WIN (+1.0 at t=5) + telescoping gamma^6 * 0 - phi0
    expected_disc = (gamma_p ** (len(step_rws) - 1)) * 1.0 - phi0
    pbrs_cut_err = abs(disc_full - disc_segs) + abs(disc_segs - expected_disc)
    assert pbrs_cut_err < 1e-6, f"PBRS segment truncation telescoping error={pbrs_cut_err}"

    # 14D. True zero-backward frozen critic trunk: packed==dense parity + ZERO backbone grad + NON-ZERO CTDE head grad
    torch.manual_seed(1414)
    base_c = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    stu_c = MultiSeatSpireStudent.from_solo_student(base_c, tok.layout, MultiSeatConfig(use_wait_action=True))
    crit_frz = CentralizedTeamCritic.from_student(stu_c, tok.layout, catalog, freeze_backbone=True, use_value_norm=False)
    with torch.no_grad():
        crit_frz.teammate_type_proj.weight.normal_(0.0, 0.2)
        crit_frz.critic_wait_proj.weight.normal_(0.0, 0.2)
        crit_frz.priv_opt_proj.weight.normal_(0.0, 0.2)
        crit_frz.pwin_head.weight.normal_(0.0, 0.2)
        crit_frz.encoder.value.v_combat.weight.normal_(0.0, 0.1)
        crit_frz.encoder.value.v_run.weight.normal_(0.0, 0.1)
    syn_e = SyntheticMpEnv(vocab, max_steps=6)
    c2 = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    obs2 = syn_e.reset(seed=1414, characters=c2, comm_enabled=False)
    tb2 = tok.collate([tok.encode(obs2.team_frame), tok.encode(obs2.team_frame)])
    p_opt = CommPrivateOption(seat=1, screen_kind=4, option_kind=1, entity_cat="card", entity_vocab_id=1, price=0, amount=1, flags=0)
    ce_a = collate_team_critic_extras(
        [2, 2], [[p_opt], []], tok.layout,
        acting_seats=[0, 1],
        seat_role_types_list=[(CRITIC_ROLE_CLEAN, CRITIC_ROLE_EPS), (CRITIC_ROLE_CLEAN, CRITIC_ROLE_CLEAN)],
        seat_role_eps_list=[(0.0, 0.2), (0.0, 0.0)],
        waiting_seats_list=[(False, True), (False, False)],
    )
    out_dense = crit_frz.forward(tb2, ce_a, bf16=False)
    out_packed = forward_team_critic_packed(crit_frz, tb2, ce_a, bf16=False)
    frz_pack_diff = max(
        float((out_dense.value - out_packed.value).abs().max().item()),
        float((out_dense.pwin_logit - out_packed.pwin_logit).abs().max().item()),
    )
    assert frz_pack_diff < 1e-5, f"Frozen critic packed vs dense mismatch: {frz_pack_diff}"
    (out_packed.value.sum() + out_packed.pwin_logit.sum()).backward()
    assert all(p.grad is None for p in crit_frz.backbone_parameters()), "Frozen critic backbone received gradients!"
    assert crit_frz.priv_opt_proj.weight.grad is not None and float(crit_frz.priv_opt_proj.weight.grad.abs().max().item()) > 0.0
    assert crit_frz.teammate_type_proj.weight.grad is not None and float(crit_frz.teammate_type_proj.weight.grad.abs().max().item()) > 0.0
    assert crit_frz.critic_wait_proj.weight.grad is not None and float(crit_frz.critic_wait_proj.weight.grad.abs().max().item()) > 0.0
    assert crit_frz.pwin_head.weight.grad is not None and float(crit_frz.pwin_head.weight.grad.abs().max().item()) > 0.0

    # 14E. WAIT advantage bias elimination: under exact V* on 4-seat PBRS combat, global_aec has 0.0 WAIT bias
    rng_w = np.random.default_rng(2026)
    T_w = 60
    s_w = np.zeros(T_w, dtype=np.int64)
    is_w = np.zeros(T_w, dtype=np.bool_)
    phi_w = np.zeros(T_w + 1, dtype=np.float64)
    phi_w[0] = 0.10
    cs = 0
    for t in range(T_w):
        s_w[t] = cs
        if t % 6 == 1:
            is_w[t] = True
            phi_w[t + 1] = phi_w[t]
            cs = (cs + 1) % 4
        else:
            phi_w[t + 1] = phi_w[t] + 0.002
            if t % 3 == 0:
                cs = (cs + 1) % 4
    rw_w = np.array([gamma_p * phi_w[t + 1] - phi_w[t] for t in range(T_w)], dtype=np.float32)
    rw_w[-1] += 1.0
    g_star = np.zeros(T_w, dtype=np.float64)
    acc = 0.0
    for t in range(T_w - 1, -1, -1):
        acc = float(rw_w[t]) + gamma_p * acc
        g_star[t] = acc
    v_star = g_star.astype(np.float32)
    a_aec_star, _ = compute_mp_gae(s_w, rw_w, v_star, gae_mode="global_aec", terminated=True, gamma=gamma_p, lam=0.95)
    a_ps_star, _ = compute_mp_gae(s_w, rw_w, v_star, gae_mode="per_seat", terminated=True, gamma=gamma_p, lam=0.95)
    aec_wait_bias = abs(float(a_aec_star[is_w].mean()) - float(a_aec_star[~is_w].mean()))
    ps_wait_bias = float(a_ps_star[is_w].mean()) - float(a_ps_star[~is_w].mean())
    assert aec_wait_bias < 1e-5, f"global_aec should have 0 WAIT bias at V*, got {aec_wait_bias}"
    assert ps_wait_bias > 0.0, f"Expected per_seat gamma-horizon WAIT bias > 0, got {ps_wait_bias}"

    return {
        "pass": True,
        "err_ps_boot": round(err_ps_boot, 8),
        "err_aec_boot": round(err_aec_boot, 8),
        "pbrs_cut_err": round(pbrs_cut_err, 9),
        "frozen_critic_pack_diff": round(frz_pack_diff, 8),
        "aec_wait_bias_at_vstar": round(aec_wait_bias, 8),
        "per_seat_wait_bias_at_vstar": round(ps_wait_bias, 6),
    }


# --------------------------------------------------------------------------- Test 15: P0 Critic Calibration + P1 Subspace Entropy Zero-Grad on MEND/WAIT


def test_critic_calibration_and_subspace_entropy_zero_grad(
    vocab: Vocab,
    catalog: Catalog,
    tok: Tokenizer,
) -> dict[str, Any]:
    """Verify P0 critic zero-init + MC ValueNorm calibration and P1 subspace-only normal entropy.

    Checks:
      1. `CentralizedTeamCritic.from_student` zero-initializes `v_combat` and `v_run` heads so initial
         `V_0 == 0.0` even when the source solo student has a large `+0.85` value head bias.
      2. Complete-episode MC returns (`compute_mc_returns`, zero bootstrap) + `ValueNorm.initialize_from_targets`
         over 64 episodes match true mean/std (`< 1e-3`) and yield calibrated `|adv_raw_mean| < 0.02`.
      3. `sample_episode_roles` with all aux probs = 0 and `naht_random_k=False` assigns `AUX_CURRENT`
         to 100% of seats for n_seats in {1, 2, 3, 4}.
      4. `compute_mp_ppo_losses`: normal-screen entropy is computed strictly on `sub_mask` so with
         zero advantage (and non-zero `ent_coef` + `kl_init_beta`), `∂actor_loss/∂z_mend == 0.0` AND
         `∂actor_loss/∂z_wait == 0.0` identically, while solo actions and vote screens (`ent_coef_vote`)
         still receive finite non-zero gradients.
    """
    from spire_coop.multiplayer.env.env_adapter import CLEAN_AUX_CFG
    from spire_coop.solo.rl.ppo_math import compute_mc_returns

    # 1. Critic from_student zero-init vs biased solo student
    torch.manual_seed(20261210)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    with torch.no_grad():
        base.value.v_combat.weight.fill_(0.25)
        base.value.v_combat.bias.fill_(0.85)
        base.value.v_run.weight.fill_(0.25)
        base.value.v_run.bias.fill_(0.85)
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True)).eval()

    crit_zero = CentralizedTeamCritic.from_student(stu, tok.layout, catalog, freeze_backbone=True, use_value_norm=True).eval()
    crit_raw = CentralizedTeamCritic.from_student(
        stu, tok.layout, catalog, freeze_backbone=True, use_value_norm=True, zero_init_value_head=False
    ).eval()

    assert float(crit_zero.encoder.value.v_combat.weight.abs().max().item()) == 0.0
    assert float(crit_zero.encoder.value.v_combat.bias.abs().max().item()) == 0.0
    assert float(crit_zero.encoder.value.v_run.weight.abs().max().item()) == 0.0
    assert float(crit_zero.encoder.value.v_run.bias.abs().max().item()) == 0.0

    env = SyntheticMpEnv(vocab)
    obs = env.reset(seed=5151, characters=(1, 2), comm_enabled=True)
    tb = tok.collate([tok.encode(obs.team_frame)])
    ce = collate_team_critic_extras([2], [[]], tok.layout, acting_seats=[0])
    with torch.no_grad():
        v0_zero = float(crit_zero.forward(tb, ce, bf16=False).value.item())
        v0_raw = float(crit_raw.forward(tb, ce, bf16=False).value.item())
    assert abs(v0_zero) < 1e-7, f"Expected zero-init critic V_0 == 0, got {v0_zero}"
    assert abs(v0_raw) > 0.5, f"Expected un-reset biased solo critic |V_0| > 0.5, got {v0_raw}"

    # 2. 64 complete episodes MC returns + ValueNorm.initialize_from_targets calibration
    rng = np.random.default_rng(77)
    gamma = 0.9998
    ep_len = 100
    all_rets: list[np.ndarray] = []
    for ep_i in range(64):
        rw = np.zeros(ep_len, dtype=np.float32)
        # 10% win (+1.0), 90% loss (-1.0)
        rw[-1] = 1.0 if (ep_i % 10 == 0) else -1.0
        all_rets.append(compute_mc_returns(rw, gamma=gamma, bootstrap_value=0.0))
    ret_cat = np.concatenate(all_rets, axis=0)
    true_mean = float(ret_cat.mean())
    true_std = float(ret_cat.std())
    assert crit_zero.value_norm is not None
    crit_zero.value_norm.initialize_from_targets(torch.from_numpy(ret_cat))
    vn_mean = float(crit_zero.value_norm.mean.item())
    vn_std = float(crit_zero.value_norm.std.item())
    assert abs(vn_mean - true_mean) < 1e-4, f"ValueNorm mean mismatch: {vn_mean} vs {true_mean}"
    assert abs(vn_std - true_std) < 1e-3, f"ValueNorm std mismatch: {vn_std} vs {true_std}"
    # Because v_combat/v_run output 0.0 in normalized space, denormalized critic immediately predicts true_mean!
    with torch.no_grad():
        v_cal = float(crit_zero.forward(tb, ce, bf16=False).value.item())
    adv_raw_mean = float(np.mean(ret_cat - v_cal))
    assert abs(v_cal - true_mean) < 1e-3, f"Calibrated critic V={v_cal} != true_mean={true_mean}"
    assert abs(adv_raw_mean) < 1e-3, f"Calibrated adv_raw_mean={adv_raw_mean} not near 0!"

    # 3. Clean aux config -> 100% AUX_CURRENT when naht_random_k=False
    for ns in (1, 2, 3, 4):
        for _ in range(10):
            roles = sample_episode_roles(ns, rng, CLEAN_AUX_CFG, n_old_ckpts=2)
            assert all(r.aux_type == AUX_CURRENT for r in roles), f"Unexpected non-current role in CLEAN_AUX_CFG: {roles}"

    # 4. P1 Subspace-only normal entropy: ZERO grad on z_mend and z_wait at adv == 0!
    logits = torch.tensor(
        [
            [1.2, 0.3, -2.5],  # Row 0: REST [HEAL, SMITH, MEND(exempt)]
            [0.8, -0.4, -4.5],  # Row 1: COMBAT [PLAY, END, WAIT(exempt)]
            [0.9, -0.2, 0.1],  # Row 2: MAP VOTE [NODE0, NODE1, NODE2] (vote_step_mask=True)
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    kl_act_m = torch.tensor(
        [
            [True, True, False],   # MEND exempt
            [True, True, False],   # WAIT exempt
            [False, False, False],  # Vote screen all exempt from KL
        ],
        dtype=torch.bool,
    )
    kl_step_m = torch.tensor([True, True, False], dtype=torch.bool)
    vote_step_m = torch.tensor([False, False, True], dtype=torch.bool)
    behav_temp = torch.tensor([0.85, 0.85, 1.5], dtype=torch.float32)
    actions = torch.tensor([0, 0, 0], dtype=torch.long)
    with torch.no_grad():
        logp_old = torch.log_softmax(logits / behav_temp.unsqueeze(1), dim=-1)[torch.arange(3), actions]
    ref_probs = torch.tensor(
        [
            [0.65, 0.35, 0.0],
            [0.70, 0.30, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    cfg_ent = MpPPOConfig(
        clip_eps=0.1,
        kl_init_beta=0.15,
        ent_coef=0.05,       # Non-zero normal entropy MUST still give 0.0 grad on MEND & WAIT!
        ent_coef_vote=0.04,  # Vote screen keeps full-legal entropy exploration!
        policy_temp=0.85,
        vote_policy_temp=1.5,
    )
    c_val = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    c_pwin = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    loss_out = compute_mp_ppo_losses(
        logits,
        c_val,
        c_pwin,
        actions=actions,
        logp_old=logp_old,
        advantages=torch.zeros(3, dtype=torch.float32),
        returns=torch.zeros(3, dtype=torch.float32),
        values_old=torch.zeros(3, dtype=torch.float32),
        win_target=torch.zeros(3, dtype=torch.float32),
        win_mask=torch.zeros(3, dtype=torch.bool),
        pol_mask=torch.ones(3, dtype=torch.bool),
        val_mask=torch.ones(3, dtype=torch.bool),
        n_replaced=0,
        cfg=cfg_ent,
        ref_probs=ref_probs,
        kl_action_mask=kl_act_m,
        kl_step_mask=kl_step_m,
        vote_step_mask=vote_step_m,
        behavior_temp=behav_temp,
    )
    loss_out.actor_loss.backward()
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all()), f"Non-finite grad: {logits.grad}"
    g_mend = float(logits.grad[0, 2].item())
    g_wait = float(logits.grad[1, 2].item())
    g_solo_norm = float(logits.grad[0, :2].abs().max().item())
    g_vote_norm = float(logits.grad[2, :].abs().max().item())
    assert g_mend == 0.0, f"Expected exact 0.0 grad on z_mend at zero adv, got {g_mend}"
    assert g_wait == 0.0, f"Expected exact 0.0 grad on z_wait at zero adv, got {g_wait}"
    assert g_solo_norm > 1e-4, f"Expected non-zero grad on solo actions, got {g_solo_norm}"
    assert g_vote_norm > 1e-4, f"Expected non-zero vote entropy grad, got {g_vote_norm}"

    return {
        "pass": True,
        "v0_zero": v0_zero,
        "v0_raw_biased": round(v0_raw, 4),
        "vn_mean": round(vn_mean, 4),
        "vn_std": round(vn_std, 4),
        "adv_raw_mean_calibrated": round(adv_raw_mean, 6),
        "grad_z_mend": g_mend,
        "grad_z_wait": g_wait,
        "grad_solo_max": round(g_solo_norm, 6),
        "grad_vote_max": round(g_vote_norm, 6),
    }


# --------------------------------------------------------------------------- Test 16: Real M1+B2 Formal-Mode Dry Init Smoke (pre-V0, real SpireHost)


@pytest.mark.real_weights
def test_real_ckpt_m2_formal_dry_init_smoke() -> dict[str, Any]:
    if not REAL_M1_4M_CKPT.is_file():
        pytest.skip("Set SPIRE_MP_CKPT to run real checkpoint M2 dry-init smoke.")
    """Run `train_mp_ppo.py` formal mode up to pre-V0 using REAL M1 4.0M + REAL B2 12.3M on Mac.

    Covers the exact G4 launch initialization sequence end-to-end:
      1. `load_mp_student_from_ckpt` (real M1 4.0M `mp_spire_student/1`)
      2. Frozen reference policy `pi_0` + `ema_net`
      3. `CentralizedTeamCritic.from_student` (71.28M backbone reuse + ValueNorm)
      4. `FCPStratifiedCkptPool` loading BOTH real `--fcp-b2-ckpt` & `--fcp-m1-ckpt` from disk
      5. `MpPPOEnvPool` live C# SpireHost boot (1w x 1e = 2 procs)
      6. Live combat WAIT logit bias auto-calibration on frozen `pi_0`
      7. Clean pre-V0 exit (`--value-warmup-steps 0 --target-urows 0`) + resume/final ckpt save
    """
    m1_path = REAL_M1_4M_CKPT
    b2_path = Path(DEFAULT_B2_INIT_CKPT)
    assert m1_path.is_file(), f"Missing real M1 4.0M checkpoint: {m1_path}"
    assert b2_path.is_file(), f"Missing real B2 12.3M checkpoint: {b2_path}"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="m2_formal_dry_init_") as td:
        out_dir = Path(td) / "run_dry_init"
        cmd = [
            sys.executable,
            str(_HERE / "train_mp_ppo.py"),
            "--out-dir", str(out_dir),
            "--host-cmd", HOST_CMD_MAC,
            "--vocab-dir", str(VOCAB_DIR),
            "--student-ckpt", str(m1_path),
            "--fcp-b2-ckpt", str(b2_path),
            "--fcp-m1-ckpt", str(m1_path),
            "--critic-init-from-student",
            "--critic-backbone-lr-scale", "0.1",
            "--enable-wait",
            "--wait-calib-samples", "8",
            "--wait-calib-max-rounds", "24",
            "--reward-mode", "dense_pbrs",
            "--gae-mode", "global_aec",
            "--rollout-mode", "segment",
            "--aux-old-ckpt-prob", "0.15",
            "--aux-biased-prob", "0.10",
            "--aux-impatient-prob", "0.15",
            "--naht-random-k",
            "--workers", "1",
            "--envs-per-worker", "1",
            "--seat-choices", "2",
            "--seat-probs", "1.0",
            "--comm-on-prob", "0.75",
            "--max-host-steps", "400",
            "--value-warmup-steps", "0",
            "--target-urows", "0",
            "--save-every-sec", "0",
            "--device", "cpu",
            "--seed", "20261401",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        assert r.returncode == 0, f"Formal dry-init failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"

        assert "mp_spire_student/1" in r.stdout, f"Missing mp_spire_student/1 log:\n{r.stdout}"
        assert "from_student=True" in r.stdout and "value_norm=True" in r.stdout, f"Missing critic init log:\n{r.stdout}"
        assert "permanent_tiers=['solo_b2', 'm1_final']" in r.stdout, f"Missing FCP tiers log:\n{r.stdout}"
        assert "WAIT CALIBRATION:" in r.stdout, f"Missing WAIT calibration log:\n{r.stdout}"

        fcp_b2_file = out_dir / "ckpts/old_pool/fcp_solo_b2.pt"
        fcp_m1_file = out_dir / "ckpts/old_pool/fcp_m1_final.pt"
        cal_json = out_dir / "wait_calibration.json"
        resume_pt = out_dir / "ckpts/latest_resume_state.pt"
        final_pt = out_dir / "ckpts/mp_ppo_student_ema_final_bf16.pt"
        assert fcp_b2_file.is_file() and fcp_m1_file.is_file(), "Missing persisted FCP tier files!"
        assert cal_json.is_file(), "Missing wait_calibration.json!"
        assert resume_pt.is_file() and final_pt.is_file(), "Missing pre-V0 saved resume/final ckpts!"

        cal_rep = json.loads(cal_json.read_text(encoding="utf-8"))
        assert np.isfinite(float(cal_rep["bias"])), f"Non-finite calibrated WAIT bias: {cal_rep}"
        assert int(cal_rep.get("n_samples", 0)) >= 1, f"WAIT calibration collected 0 samples: {cal_rep}"

        return {
            "pass": True,
            "wall_s": round(time.perf_counter() - t0, 2),
            "fcp_tiers": ["solo_b2", "m1_final"],
            "wait_calibrated": bool(cal_rep["calibrated"]),
            "wait_calib_n_samples": int(cal_rep["n_samples"]),
            "wait_calib_bias": round(float(cal_rep["bias"]), 4),
            "wait_post_p_median": round(float(cal_rep.get("post_p_wait_median", -1.0)), 4),
            "resume_saved": True,
        }


def test_critic_no_freeze_and_unfreeze_top_k(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    """Verify critic `no_freeze` (Run 3) AND `--critic-unfreeze-top-k N` (Run 4):

    1. `freeze_backbone=False` (`no_freeze`): dense vs packed forward & backward parity < 1e-5;
       backbone + privileged head gradients non-zero; unused action heads stay frozen (grad is None).
    2. `freeze_backbone=True` with `unfreeze_top_k` in (0, 1, 2, L):
       - Unfrozen top-N blocks + final `encoder.norm` have `requires_grad=True` and non-zero grads;
       - Bottom (L - N) blocks + input encoders (`ids`, `decoder`, `type_emb`) stay `requires_grad=False`
         and have strictly `grad is None`;
       - Packed vs dense forward & backward parity < 1e-5 for every N;
       - `_build_critic_optimizer` sets `critic_head` LR = `critic_lr` and `critic_backbone` LR = `critic_lr * scale`.
    """
    from spire_coop.multiplayer.rl.trainer import _build_critic_optimizer

    torch.manual_seed(20260401)
    n_layers = 3
    scfg = StudentConfig(
        dim=64,
        n_layers=n_layers,
        n_heads=4,
        ffn=128,
        head_hidden=64,
        value_layers=1,
        d_id=64,
        d_static=32,
        promote_powers=True,
        use_clean_mech=False,
        use_structured_obs=False,
        use_public_inputs_v2=False,
    )
    base = SpireToE2EStudent(tok.layout, catalog, scfg)
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True))

    env = SyntheticMpEnv(vocab, max_steps=8, include_ooc_votes=True)
    obs = env.reset(seed=77, characters=(1, 2, 3, 4))
    samples = [tok.encode(obs.team_frame) for _ in range(4)]
    batch = tok.collate(samples)
    priv = [
        [CommPrivateOption(seat=1, screen_kind=5, option_kind=1, entity_cat="card", entity_vocab_id=10, price=50, amount=1, flags=0)],
        [],
        [
            CommPrivateOption(seat=2, screen_kind=6, option_kind=2, entity_cat="relic", entity_vocab_id=5, price=-1, amount=0, flags=1),
            CommPrivateOption(seat=3, screen_kind=5, option_kind=1, entity_cat="card", entity_vocab_id=12, price=75, amount=1, flags=0),
        ],
        [],
    ]
    ce = collate_team_critic_extras(
        [4, 4, 4, 4],
        priv,
        tok.layout,
        acting_seats=[0, 1, 2, 3],
        seat_role_types_list=[(1, 2, 3, 4)] * 4,
        seat_role_eps_list=[(0.0, 0.1, 0.0, 0.2)] * 4,
        waiting_seats_list=[(False, True, False, False)] * 4,
    )
    target = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float32)

    def _init_nonzero_heads(c: CentralizedTeamCritic) -> None:
        with torch.no_grad():
            c.encoder.value.v_combat.weight.normal_(0.0, 0.1)
            c.encoder.value.v_run.weight.normal_(0.0, 0.1)
            c.pwin_head.weight.normal_(0.0, 0.1)

    # ---- A. Full unfreeze (`no_freeze`: freeze_backbone=False) ----
    crit_nf = CentralizedTeamCritic.from_student(stu, tok.layout, freeze_backbone=False, use_value_norm=True)
    _init_nonzero_heads(crit_nf)
    opt_nf = _build_critic_optimizer(
        crit_nf, lr=1e-4, backbone_lr_scale=0.1, freeze_backbone=False, unfreeze_top_k=0, use_cuda=False
    )
    nf_groups = {pg["name"]: pg for pg in opt_nf.param_groups}
    assert set(nf_groups.keys()) == {"critic_head", "critic_backbone"}
    assert abs(nf_groups["critic_head"]["lr"] - 1e-4) < 1e-12
    assert abs(nf_groups["critic_backbone"]["lr"] - 1e-5) < 1e-12

    crit_nf.eval()
    with torch.no_grad():
        od = crit_nf.forward(batch, ce, bf16=False)
        op = forward_team_critic_packed(crit_nf, batch, ce, bf16=False)
    nf_v_diff = float((od.value - op.value).abs().max().item())
    nf_p_diff = float((od.pwin_logit - op.pwin_logit).abs().max().item())
    assert nf_v_diff < 1e-5 and nf_p_diff < 1e-5, f"no_freeze fwd parity fail: v={nf_v_diff} p={nf_p_diff}"

    crit_nf.train()
    crit_nf.zero_grad()
    od1 = crit_nf.forward(batch, ce, bf16=False)
    (((od1.value - target) ** 2).mean() + (od1.pwin_logit ** 2).mean()).backward()
    grads_d = {n: p.grad.clone() for n, p in crit_nf.named_parameters() if p.grad is not None}

    crit_nf.zero_grad()
    op1 = forward_team_critic_packed(crit_nf, batch, ce, bf16=False)
    (((op1.value - target) ** 2).mean() + (op1.pwin_logit ** 2).mean()).backward()
    grads_p = {n: p.grad.clone() for n, p in crit_nf.named_parameters() if p.grad is not None}

    assert set(grads_d.keys()) == set(grads_p.keys())
    nf_g_diff = max(float((grads_d[k] - grads_p[k]).abs().max().item()) for k in grads_d)
    assert nf_g_diff < 1e-5, f"no_freeze bwd parity fail: {nf_g_diff}"
    for b_idx in range(n_layers):
        b_gnorm = sum(float(p.grad.abs().sum().item()) for p in crit_nf.encoder.blocks[b_idx].parameters() if p.grad is not None)
        assert b_gnorm > 0.0, f"no_freeze block {b_idx} had 0 grad!"
    assert float(crit_nf.encoder.norm.weight.grad.abs().sum().item()) > 0.0
    for unused_name in ("head_combat", "head_ooc", "act_refs", "act_norm", "kind"):
        mod = getattr(crit_nf.encoder, unused_name, None)
        if mod is not None:
            for p in mod.parameters():
                assert (not p.requires_grad) and (p.grad is None), f"unused {unused_name} leaked grad!"

    # ---- B. Partial top-K unfreeze (`freeze_backbone=True`, N in {0, 1, 2, L}) ----
    topk_report: dict[str, Any] = {}
    for k in (0, 1, 2, n_layers):
        crit_k = CentralizedTeamCritic.from_student(
            stu, tok.layout, freeze_backbone=True, unfreeze_top_k=k, use_value_norm=True
        )
        _init_nonzero_heads(crit_k)
        opt_k = _build_critic_optimizer(
            crit_k,
            lr=1e-4,
            backbone_lr_scale=0.3,
            freeze_backbone=True,
            unfreeze_top_k=k,
            use_cuda=False,
        )
        k_groups = {pg["name"]: pg for pg in opt_k.param_groups}
        assert "critic_head" in k_groups and abs(k_groups["critic_head"]["lr"] - 1e-4) < 1e-12
        if k == 0:
            assert "critic_backbone" not in k_groups
        else:
            assert "critic_backbone" in k_groups
            assert abs(k_groups["critic_backbone"]["lr"] - 3e-5) < 1e-12
            exp_ids = {id(p) for p in crit_k.top_k_unfrozen_parameters()}
            got_ids = {id(p) for p in k_groups["critic_backbone"]["params"]}
            assert exp_ids == got_ids, f"k={k} critic_backbone params mismatch"

        # Forward parity (dense vs packed)
        crit_k.eval()
        with torch.no_grad():
            od_k = crit_k.forward(batch, ce, bf16=False)
            op_k = forward_team_critic_packed(crit_k, batch, ce, bf16=False)
        vk_diff = float((od_k.value - op_k.value).abs().max().item())
        pk_diff = float((od_k.pwin_logit - op_k.pwin_logit).abs().max().item())
        assert vk_diff < 1e-5 and pk_diff < 1e-5, f"top_k={k} fwd parity fail: v={vk_diff} p={pk_diff}"

        # Backward parity + exact grad isolation
        crit_k.train()
        crit_k.zero_grad()
        od_k1 = crit_k.forward(batch, ce, bf16=False)
        (((od_k1.value - target) ** 2).mean() + (od_k1.pwin_logit ** 2).mean()).backward()
        gd_k = {n: p.grad.clone() for n, p in crit_k.named_parameters() if p.grad is not None}

        crit_k.zero_grad()
        op_k1 = forward_team_critic_packed(crit_k, batch, ce, bf16=False)
        (((op_k1.value - target) ** 2).mean() + (op_k1.pwin_logit ** 2).mean()).backward()
        gp_k = {n: p.grad.clone() for n, p in crit_k.named_parameters() if p.grad is not None}

        assert set(gd_k.keys()) == set(gp_k.keys()), f"top_k={k} grad keys mismatch"
        gk_diff = max(float((gd_k[nm] - gp_k[nm]).abs().max().item()) for nm in gd_k)
        assert gk_diff < 1e-5, f"top_k={k} bwd parity fail: {gk_diff}"

        # Verify frozen blocks [0 .. L-k-1] and input encoder have strictly NO grad
        n_frz = n_layers - k
        for b_idx in range(n_frz):
            for p in crit_k.encoder.blocks[b_idx].parameters():
                assert (not p.requires_grad) and (p.grad is None), f"top_k={k} frozen block {b_idx} got grad!"
        for p in crit_k.encoder.ids.parameters():
            assert (not p.requires_grad) and (p.grad is None), f"top_k={k} frozen ids got grad!"
        for p in crit_k.encoder.type_emb.parameters():
            assert (not p.requires_grad) and (p.grad is None), f"top_k={k} frozen type_emb got grad!"

        # Verify unfrozen top-k blocks [L-k .. L-1] + final norm have non-zero grad (and norm frozen when k==0)
        for b_idx in range(n_frz, n_layers):
            b_gn = sum(float(p.grad.abs().sum().item()) for p in crit_k.encoder.blocks[b_idx].parameters() if p.grad is not None)
            assert b_gn > 0.0, f"top_k={k} unfrozen block {b_idx} had 0 grad!"
        if k == 0:
            for p in crit_k.encoder.norm.parameters():
                assert (not p.requires_grad) and (p.grad is None), "top_k=0 encoder.norm must stay frozen!"
        else:
            norm_gn = sum(float(p.grad.abs().sum().item()) for p in crit_k.encoder.norm.parameters() if p.grad is not None)
            assert norm_gn > 0.0, f"top_k={k} unfrozen encoder.norm had 0 grad!"

        topk_report[f"k={k}"] = {
            "v_diff": round(vk_diff, 8),
            "p_diff": round(pk_diff, 8),
            "g_diff": round(gk_diff, 8),
            "n_groups": len(opt_k.param_groups),
        }

    return {
        "pass": True,
        "no_freeze_v_diff": round(nf_v_diff, 8),
        "no_freeze_p_diff": round(nf_p_diff, 8),
        "no_freeze_g_diff": round(nf_g_diff, 8),
        "top_k": topk_report,
    }


def test_actor_lr_mp_freeze_base_and_resume_compat(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    """Verify `--actor-lr-mp`, `--freeze-actor-base`, 1-seat invariance, and optimizer resume compat."""
    from spire_coop.multiplayer.rl.trainer import _build_actor_optimizer, _build_critic_optimizer, _load_optimizer_state_compat

    torch.manual_seed(20260402)
    scfg = _tiny_cfg(full_modules=False)
    base = SpireToE2EStudent(tok.layout, catalog, scfg)
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True))

    # 1. Differential LR: mp_new @ 1e-4, solo_base @ 1e-5
    opt_diff = _build_actor_optimizer(stu, lr_base=1e-5, lr_mp=1e-4, freeze_base=False, use_cuda=False)
    gmap = {pg["name"]: pg for pg in opt_diff.param_groups}
    assert set(gmap.keys()) == {"mp_new", "solo_base"}
    assert abs(gmap["mp_new"]["lr"] - 1e-4) < 1e-12
    assert abs(gmap["solo_base"]["lr"] - 1e-5) < 1e-12
    assert {id(p) for p in gmap["mp_new"]["params"]} == {id(p) for p in stu.mp_parameters()}
    assert {id(p) for p in gmap["solo_base"]["params"]} == {id(p) for p in stu.base_parameters()}
    assert {id(p) for p in gmap["mp_new"]["params"]}.isdisjoint({id(p) for p in gmap["solo_base"]["params"]})

    # Default lr_mp=None equals actor_lr
    opt_eq = _build_actor_optimizer(stu, lr_base=1e-5, lr_mp=None, freeze_base=False, use_cuda=False)
    assert all(abs(pg["lr"] - 1e-5) < 1e-12 for pg in opt_eq.param_groups)

    # 2. `--freeze-actor-base`: only mp_new in optimizer, base.* has grad is None, 1-seat output bit-exact unchanged!
    env = SyntheticMpEnv(vocab, max_steps=8, include_ooc_votes=True)
    obs_s1 = env.reset(seed=91, characters=(1,))
    f_s1 = obs_s1.seat_frame if obs_s1.seat_frame is not None else obs_s1.team_frame
    b_s1 = tok.collate([tok.encode(f_s1)])
    ex_s1_solo = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=1, comm_mode=COMM_MODE_SOLO, seat_action_mask=None, wait_legal=None)],
        tok.layout,
        int(b_s1["act_mask"].shape[1]),
        force_wait_slot=False,
    )
    obs_s2 = env.reset(seed=92, characters=(1, 2))
    f_s2 = obs_s2.seat_frame if obs_s2.seat_frame is not None else obs_s2.team_frame
    b_s2 = tok.collate([tok.encode(f_s2)])
    ex_s2 = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=2, comm_mode=COMM_MODE_ON, seat_action_mask=np.ones(int(f_s2.n_actions), dtype=np.bool_), wait_legal=True)],
        tok.layout,
        int(b_s2["act_mask"].shape[1]),
        force_wait_slot=True,
    )

    stu.eval()
    with torch.no_grad():
        z_s1_solo_base = stu.base.policy(b_s1)
        z_s1_before = stu.policy(b_s1, ex_s1_solo)
        z_s1_none_before = stu.policy(b_s1, None)
        fin1 = torch.isfinite(z_s1_solo_base)
        assert torch.equal(fin1, torch.isfinite(z_s1_before))
        assert float((z_s1_before[fin1] - z_s1_solo_base[fin1]).abs().max().item()) == 0.0
        assert float((z_s1_none_before[fin1] - z_s1_solo_base[fin1]).abs().max().item()) == 0.0

    opt_frz = _build_actor_optimizer(stu, lr_base=1e-5, lr_mp=1e-2, freeze_base=True, use_cuda=False)
    assert len(opt_frz.param_groups) == 1 and opt_frz.param_groups[0]["name"] == "mp_new"
    opt_pids = {id(p) for pg in opt_frz.param_groups for p in pg["params"]}
    base_pids = {id(p) for p in stu.base_parameters()}
    assert opt_pids.isdisjoint(base_pids), "freeze_actor_base leaked base.* into optimizer!"

    base_snap = [p.detach().clone() for p in stu.base_parameters()]
    stu.train()
    opt_frz.zero_grad()
    z_s2 = stu.policy(b_s2, ex_s2)
    fin2 = torch.isfinite(z_s2)
    (z_s2[fin2] ** 2).mean().backward()
    for p in stu.base_parameters():
        assert (not p.requires_grad) and (p.grad is None), "freeze_actor_base: base param got grad!"
    mp_grad_sum = sum(float(p.grad.abs().sum().item()) for p in stu.mp_parameters() if p.grad is not None)
    assert mp_grad_sum > 0.0, "freeze_actor_base: mp_parameters got 0 grad!"
    opt_frz.step()

    for p0, p1 in zip(base_snap, stu.base_parameters()):
        assert torch.equal(p0, p1.detach()), "freeze_actor_base mutated base.* weights!"

    stu.eval()
    with torch.no_grad():
        z_s1_after = stu.policy(b_s1, ex_s1_solo)
        z_s1_none_after = stu.policy(b_s1, None)
    assert torch.equal(fin1, torch.isfinite(z_s1_after))
    s1_diff = float((z_s1_after[fin1] - z_s1_before[fin1]).abs().max().item())
    s1_none_diff = float((z_s1_none_after[fin1] - z_s1_solo_base[fin1]).abs().max().item())
    assert s1_diff == 0.0 and s1_none_diff == 0.0, f"1-seat solo output drifted after MP-only update: {s1_diff} / {s1_none_diff}"

    # 3. Optimizer resume compatibility across topology changes
    # 3a. Actor resume: old had 2 groups (mp_new + solo_base) -> new has 1 group (mp_new only via freeze_actor_base)
    opt_old_a = _build_actor_optimizer(stu, lr_base=1e-5, lr_mp=1e-5, freeze_base=False, use_cuda=False)
    stu.train()
    opt_old_a.zero_grad()
    z_tmp = stu.policy(b_s2, ex_s2)
    (z_tmp[torch.isfinite(z_tmp)] ** 2).mean().backward()
    opt_old_a.step()
    saved_a_sd = copy.deepcopy(opt_old_a.state_dict())

    opt_new_a_frz = _build_actor_optimizer(stu, lr_base=1e-5, lr_mp=1e-4, freeze_base=True, use_cuda=False)
    rep_a = _load_optimizer_state_compat(opt_new_a_frz, saved_a_sd, label="actor_test", strict=True)
    assert rep_a["mode"] == "compat_partial"
    assert rep_a["loaded_groups"] == ["mp_new"] and rep_a["dropped_groups"] == ["solo_base"]
    assert abs(opt_new_a_frz.param_groups[0]["lr"] - 1e-4) < 1e-12
    assert len(opt_new_a_frz.state) > 0, "Expected mp_new AdamW state to be preserved!"

    # 3b. Critic resume: old had 1 group (critic_head, top_k=0) -> new has 2 groups (critic_head + critic_backbone, top_k=2)
    crit = CentralizedTeamCritic.from_student(stu, tok.layout, freeze_backbone=True, unfreeze_top_k=0)
    opt_old_c = _build_critic_optimizer(crit, lr=1e-4, backbone_lr_scale=0.1, freeze_backbone=True, unfreeze_top_k=0)
    ce_s2 = collate_team_critic_extras([2], [[]], tok.layout, acting_seats=[0])
    opt_old_c.zero_grad()
    co = crit.forward(b_s2, ce_s2)
    (co.value ** 2 + co.pwin_logit ** 2).mean().backward()
    opt_old_c.step()
    saved_c_sd = copy.deepcopy(opt_old_c.state_dict())

    opt_new_c = _build_critic_optimizer(crit, lr=1e-4, backbone_lr_scale=0.3, freeze_backbone=True, unfreeze_top_k=2)
    rep_c = _load_optimizer_state_compat(opt_new_c, saved_c_sd, label="critic_test", strict=True)
    assert rep_c["mode"] == "compat_partial"
    assert rep_c["loaded_groups"] == ["critic_head"] and rep_c["fresh_groups"] == ["critic_backbone"]
    assert len(opt_new_c.state) > 0, "Expected critic_head AdamW state to be preserved!"

    # 3c. Truly incompatible structure (unnamed group / count mismatch) -> raises ValueError when strict=True, safe fallback when strict=False
    bad_sd = copy.deepcopy(saved_c_sd)
    bad_sd["param_groups"][0]["name"] = "critic_head"
    bad_sd["param_groups"][0]["params"] = bad_sd["param_groups"][0]["params"][:-1]
    opt_bad = _build_critic_optimizer(crit, lr=1e-4, backbone_lr_scale=0.3, freeze_backbone=True, unfreeze_top_k=2)
    raised = False
    try:
        _load_optimizer_state_compat(opt_bad, bad_sd, label="bad_test", strict=True)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError on incompatible optimizer param-group structure with strict=True!"
    rep_bad = _load_optimizer_state_compat(opt_bad, bad_sd, label="bad_test", strict=False)
    assert rep_bad["mode"] == "fresh_incompatible"

    return {
        "pass": True,
        "mp_param_count": sum(p.numel() for p in stu.mp_parameters()),
        "base_param_count": sum(p.numel() for p in stu.base_parameters()),
        "s1_diff_after_mp_step": s1_diff,
        "actor_resume_mode": rep_a["mode"],
        "critic_resume_mode": rep_c["mode"],
        "strict_incompat_raised": raised,
    }


def test_spirenet_reward_shaping_and_fade(vocab: Vocab) -> dict[str, Any]:
    """Run 4 Item #1: SpireNet reward shaping (team-mean HP + floor/elite/boss + win/death) & linear fade."""
    from spire.rewards import Facts, RewardConfig, RoomIds, episode_targets
    from spire.schema import MsgType, Result, TerminalReason

    rooms = RoomIds.from_vocab(vocab)
    monster_room = int(vocab["enum:RoomType"].index.get("Monster", 0))
    cfg = RewardConfig(
        floor=0.01, elite=0.02, boss=0.10, win=1.0, death=-0.1, hp_coef=0.1, gamma=0.9998, kills="counters"
    )
    # Team-mean HP fractions across 4 seats: 1.0 -> 0.8 (elite combat) -> 0.9 (floor+1, elite+1) -> 0.5 (boss) -> WIN
    facts_seq = [
        Facts(
            msg_type=int(MsgType.OBS), result=int(Result.IN_PROGRESS), kind=int(Kind.MAP),
            total_floor=1, room_type=monster_room, in_combat=False, hp_frac=1.0, n_actions=3,
            overflow=False, elites_won=0, bosses_won=0, terminal_reason=int(TerminalReason.NONE),
        ),
        Facts(
            msg_type=int(MsgType.OBS), result=int(Result.IN_PROGRESS), kind=int(Kind.COMBAT),
            total_floor=2, room_type=rooms.elite, in_combat=True, hp_frac=0.8, n_actions=4,
            overflow=False, elites_won=0, bosses_won=0, terminal_reason=int(TerminalReason.NONE),
        ),
        Facts(
            msg_type=int(MsgType.OBS), result=int(Result.IN_PROGRESS), kind=int(Kind.CARD_REWARD),
            total_floor=3, room_type=rooms.elite, in_combat=False, hp_frac=0.9, n_actions=3,
            overflow=False, elites_won=1, bosses_won=0, terminal_reason=int(TerminalReason.NONE),
        ),
        Facts(
            msg_type=int(MsgType.OBS), result=int(Result.IN_PROGRESS), kind=int(Kind.COMBAT),
            total_floor=16, room_type=rooms.boss, in_combat=True, hp_frac=0.5, n_actions=4,
            overflow=False, elites_won=1, bosses_won=0, terminal_reason=int(TerminalReason.NONE),
        ),
        Facts(
            msg_type=int(MsgType.TERMINAL), result=int(Result.WIN), kind=0,
            total_floor=17, room_type=rooms.boss, in_combat=False, hp_frac=0.5, n_actions=0,
            overflow=False, elites_won=1, bosses_won=1, terminal_reason=int(TerminalReason.NONE),
        ),
    ]
    tr = IncrementalTeamRewardTracker(rooms, cfg)
    tr.reset(facts_seq[0])
    rws: list[float] = []
    progs: list[float] = []
    for f in facts_seq[1:]:
        rw, rp, _cid, _out = tr.step_with_prog(f)
        rws.append(rw)
        progs.append(rp)

    ref_t = episode_targets(facts_seq, rooms, cfg)
    assert np.allclose(np.asarray(rws, dtype=np.float32), ref_t.rewards, atol=1e-6), (
        f"IncrementalTeamRewardTracker mismatch vs spire.rewards.episode_targets: {rws} vs {ref_t.rewards.tolist()}"
    )
    # Check exact progress components:
    # step 0->1: floor +1 => +0.01
    # step 1->2: floor +1 (+0.01) + elite +1 (+0.02) => +0.03
    # step 2->3: floor +13 => +0.13
    # step 3->4: floor +1 (+0.01) + boss +1 (+0.10) => +0.11 (win +1.0 is NOT in r_prog!)
    assert abs(progs[0] - 0.01) < 1e-6
    assert abs(progs[1] - 0.03) < 1e-6
    assert abs(progs[2] - 0.13) < 1e-6
    assert abs(progs[3] - 0.11) < 1e-6

    # Linear shaping fade: 1.0 -> 0.25 over 4000 updates, clamping at 0.25
    assert abs(compute_shaping_scale(0, fade_updates=4000, end_scale=0.25) - 1.0) < 1e-7
    assert abs(compute_shaping_scale(2000, fade_updates=4000, end_scale=0.25) - 0.625) < 1e-7
    assert abs(compute_shaping_scale(4000, fade_updates=4000, end_scale=0.25) - 0.25) < 1e-7
    assert abs(compute_shaping_scale(9999, fade_updates=4000, end_scale=0.25) - 0.25) < 1e-7
    assert abs(compute_shaping_scale(100, fade_updates=0, end_scale=0.25) - 1.0) < 1e-7

    # Fading scales ONLY floor+elite+boss; win (+1.0) & HP potential (0.9998*phi' - phi) are untouched!
    r_faded = apply_shaping_fade_to_rewards(np.asarray(rws, dtype=np.float32), np.asarray(progs, dtype=np.float32), 0.25)
    # Step 3->4 expected: 0.25 * 0.11 + 1.0 + (0.0 - 0.1 * 0.5)
    exp_last = 0.25 * 0.11 + 1.0 - 0.05
    assert abs(float(r_faded[3]) - exp_last) < 1e-5, f"Expected faded last reward {exp_last}, got {r_faded[3]}"

    return {
        "pass": True,
        "raw_rewards": [round(x, 5) for x in rws],
        "r_prog": [round(x, 5) for x in progs],
        "faded_at_end": [round(float(x), 5) for x in r_faded],
    }


def test_macro_micro_gae_stitched_and_wait() -> dict[str, Any]:
    """Run 4 Item #2: macro_micro GAE (combat/OOC split, seat_trace_decay, cross-segment stitching, WAIT unbiased)."""
    from spire.rollout import seat_trace_decay

    # 6-step 4-seat trajectory:
    # t=0: OOC (cid=-1), r=0.01, V=0.20
    # t=1: Combat 0 (cid=0, seat 0 WAIT), r=0.00, V=0.25
    # t=2: Combat 0 (cid=0, seat 1 attack), r=0.02, V=0.30
    # t=3: Combat 0 (cid=0, seat 2 kill), r=0.03, V=0.40
    # t=4: OOC (cid=-1, card reward), r=0.01, V=0.60
    # t=5: Combat 1 (cid=1, boss win), r=1.10, V=0.80 -> terminal
    rewards = np.array([0.01, 0.00, 0.02, 0.03, 0.01, 1.10], dtype=np.float32)
    values = np.array([0.20, 0.25, 0.30, 0.40, 0.60, 0.80], dtype=np.float32)
    cids = np.array([-1, 0, 0, 0, -1, 1], dtype=np.int64)
    lam = 0.99
    n_seats = 4
    lam_eff = seat_trace_decay(lam, n_seats)
    assert abs(lam_eff - (lam ** 0.25)) < 1e-9

    adv, ret = compute_macro_micro_gae(
        rewards, values, cids, n_seats=n_seats, terminated=True, gamma=1.0, lam_micro=lam, lam_macro=lam
    )

    # Hand-calculated ground truth (gamma=1.0):
    # t=5 (micro cid=1, terminal): delta5 = 1.10 - 0.80 = 0.30 -> A5 = 0.30
    # t=4 (macro, spans combat1 [t=5], terminal hv=0, have_macro=False):
    #   s_acc = 1.10, dist = 1, delta4 = 0.01 + 1.10 + 0 - 0.60 = 0.51 -> A4 = 0.51
    # t=3 (micro cid=0, next t=4 has cid=-1 -> trace stops, bootstraps V[4]=0.60):
    #   delta3 = 0.03 + 0.60 - 0.40 = 0.23 -> A3 = 0.23
    # t=2 (micro cid=0, next t=3 same cid):
    #   delta2 = 0.02 + 0.40 - 0.30 = 0.12 -> A2 = 0.12 + lam_eff * 0.23
    # t=1 (micro cid=0 WAIT, next t=2 same cid):
    #   delta1 = 0.00 + 0.30 - 0.25 = 0.05 -> A1 = 0.05 + lam_eff * A2
    # t=0 (macro, spans combat0 [t=1..3], next macro t=4 with hv=0.60, ha=A4=0.51):
    #   s_acc = 0.00 + 0.02 + 0.03 = 0.05, delta0 = 0.01 + 0.05 + 0.60 - 0.20 = 0.46
    #   A0 = 0.46 + lam_eff * 0.51
    exp_a5 = 0.30
    exp_a4 = 0.51
    exp_a3 = 0.23
    exp_a2 = 0.12 + lam_eff * exp_a3
    exp_a1 = 0.05 + lam_eff * exp_a2
    exp_a0 = 0.46 + lam_eff * exp_a4
    exp_adv = np.array([exp_a0, exp_a1, exp_a2, exp_a3, exp_a4, exp_a5], dtype=np.float32)
    assert np.allclose(adv, exp_adv, atol=1e-5), f"macro_micro GAE mismatch: {adv} vs {exp_adv}"
    assert np.allclose(ret, exp_adv + values, atol=1e-5)

    # Cross-segment stitching: split [0..2] + [3..5] and verify stitched result matches full episode to < 1e-6!
    seg1 = MacroMicroSegment(
        ep_key=("w0", 0, 1), start_step=0, rewards=rewards[:3], values=values[:3], combat_ids=cids[:3],
        n_seats=n_seats, terminated=False, bootstrap_value=999.0,  # ignored because stitched!
    )
    seg2 = MacroMicroSegment(
        ep_key=("w0", 0, 1), start_step=3, rewards=rewards[3:], values=values[3:], combat_ids=cids[3:],
        n_seats=n_seats, terminated=True, bootstrap_value=0.0,
    )
    stitched = compute_macro_micro_gae_stitched([seg1, seg2], gamma=1.0, lam_micro=lam, lam_macro=lam)
    adv_st = np.concatenate([stitched[0][0], stitched[1][0]])
    ret_st = np.concatenate([stitched[0][1], stitched[1][1]])
    assert float(np.max(np.abs(adv_st - adv))) < 1e-6, f"Stitched adv mismatch: {adv_st} vs {adv}"
    assert float(np.max(np.abs(ret_st - ret))) < 1e-6

    # Unjoined truncated segment cut bootstraps `bootstrap_value` accurately
    adv_cut, _ = compute_macro_micro_gae(
        rewards[:3], values[:3], cids[:3], n_seats=n_seats, terminated=False, gamma=1.0, lam_micro=lam, lam_macro=lam,
        bootstrap_value=0.40,
    )
    # t=2 bootstraps V_boot=0.40 => delta2 = 0.02 + 0.40 - 0.30 = 0.12
    assert abs(float(adv_cut[2]) - 0.12) < 1e-6

    # Dispatch check via compute_mp_gae
    adv_d, ret_d = compute_mp_gae(
        np.array([0, 0, 1, 2, 0, 1]), rewards, values,
        gae_mode="macro_micro", terminated=True, gamma=1.0, lam=lam, combat_ids=cids, n_seats=n_seats,
    )
    assert np.allclose(adv_d, adv, atol=1e-6) and np.allclose(ret_d, ret, atol=1e-6)
    return {"pass": True, "lam_eff_s4": round(lam_eff, 6), "stitched_max_diff": float(np.max(np.abs(adv_st - adv)))}


def test_hl_gauss_51bin_critic_dense_packed_and_exclusion(
    vocab: Vocab, catalog: Catalog, tok: Tokenizer
) -> dict[str, Any]:
    """Run 4 Item #3: HL-Gauss 51-bin critic ([-0.5, 2.5], sigma=0.05), dense vs packed parity, ValueNorm exclusion."""
    scfg = _tiny_cfg()
    base = SpireToE2EStudent(tok.layout, catalog, scfg)
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True))

    # 1. Mutual exclusion with ValueNorm MUST raise ValueError
    raised_excl = False
    try:
        CentralizedTeamCritic.from_student(
            stu, tok.layout, catalog, freeze_backbone=True, use_value_norm=True, value_bins=51
        )
    except ValueError:
        raised_excl = True
    assert raised_excl, "Expected ValueError when both value_bins=51 and use_value_norm=True!"

    env = SyntheticMpEnv(vocab, max_steps=8, include_ooc_votes=True)
    obs0 = env.reset(seed=77, characters=(1, 2, 3, 4))
    obs_ooc = None
    for _ in range(8):
        o_next = env.step(0)[0]
        if o_next is not None and not bool(int(o_next.team_frame.gvals[G.IN_COMBAT])):
            obs_ooc = o_next
            break
    if obs_ooc is None:
        obs_ooc = env.reset(seed=88, characters=(1, 2))
    f_cmb = obs0.team_frame
    f_ooc = obs_ooc.team_frame
    tb = tok.collate([tok.encode(f_cmb), tok.encode(f_ooc)])
    ce = collate_team_critic_extras(
        [int(f_cmb.gvals[G.N_SEATS]), int(f_ooc.gvals[G.N_SEATS])],
        [
            [CommPrivateOption(seat=1, screen_kind=5, option_kind=1, entity_cat="card", entity_vocab_id=10, price=50, amount=1, flags=0)],
            [],
        ],
        tok.layout,
        acting_seats=[0, 1],
    )

    # 2. Dense vs packed parity + unbiased V_0 == 0.0 across ALL 3 freeze modes
    max_diffs: dict[str, float] = {}
    for mode_name, fb, tk in (("freeze_all", True, 0), ("top_k_2", True, 2), ("no_freeze", False, 0)):
        crit = CentralizedTeamCritic.from_student(
            stu, tok.layout, catalog,
            freeze_backbone=fb, unfreeze_top_k=tk, use_value_norm=False,
            value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
        )
        crit.eval()
        with torch.no_grad():
            co_d = crit.forward(tb, ce)
            co_p = forward_team_critic_packed(crit, tb, ce)
        assert co_d.value_logits is not None and tuple(co_d.value_logits.shape) == (2, 51)
        assert co_p.value_logits is not None and tuple(co_p.value_logits.shape) == (2, 51)
        # Unbiased V_0 == 0.0 at init!
        assert float(co_d.value.abs().max().item()) < 1e-4, f"Expected HL-Gauss V_0 ~= 0, got {co_d.value.tolist()}"
        d_val = float((co_d.value - co_p.value).abs().max().item())
        d_log = float((co_d.value_logits - co_p.value_logits).abs().max().item())
        max_diffs[mode_name] = max(d_val, d_log)
        assert max_diffs[mode_name] < 1e-5, f"HL-Gauss dense/packed mismatch in {mode_name}: {max_diffs[mode_name]}"
        # Unused scalar heads inside encoder.value must be frozen
        assert not crit.encoder.value.v_combat.weight.requires_grad
        assert not crit.encoder.value.v_run.weight.requires_grad

    # 3. Training convergence check: 20 AdamW steps decrease HL-Gauss CE loss & move E[V] toward [1.2, -0.1]
    crit = CentralizedTeamCritic.from_student(
        stu, tok.layout, catalog,
        freeze_backbone=True, unfreeze_top_k=1, use_value_norm=False,
        value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
    )
    opt = torch.optim.AdamW([p for p in crit.parameters() if p.requires_grad], lr=3e-3)
    tgt_ret = torch.tensor([1.20, -0.10], dtype=torch.float32)
    v_old = torch.zeros(2, dtype=torch.float32)
    w_tgt = torch.tensor([1.0, 0.0], dtype=torch.float32)
    w_m = torch.ones(2, dtype=torch.bool)
    losses: list[float] = []
    for _ in range(20):
        opt.zero_grad()
        co = forward_team_critic_packed(crit, tb, ce)
        cl, vfl, _, _ = compute_mp_critic_losses(
            co.value, co.pwin_logit,
            returns=tgt_ret, values_old=v_old, win_target=w_tgt, win_mask=w_m, val_mask=w_m,
            vf_coef=0.5, win_bce_coef=0.25,
            critic_value_logits=co.value_logits,
            hl_gauss_edges=crit.val_edges, hl_gauss_vmin=crit.value_vmin,
            hl_gauss_vmax=crit.value_vmax, hl_gauss_sigma=crit.value_sigma,
        )
        cl.backward()
        opt.step()
        losses.append(float(vfl.item()))
    assert losses[-1] < losses[0], f"HL-Gauss CE loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    with torch.no_grad():
        v_end = forward_team_critic_packed(crit, tb, ce).value.tolist()
    assert v_end[0] > 0.5 and v_end[1] < 0.1, f"Expected HL-Gauss E[V] to track [1.2, -0.1], got {v_end}"

    return {
        "pass": True,
        "valuenorm_exclusion_raised": raised_excl,
        "dense_packed_max_diffs": max_diffs,
        "hl_ce_start": round(losses[0], 4),
        "hl_ce_end": round(losses[-1], 4),
        "v_end": [round(x, 4) for x in v_end],
    }


def test_exploration_by_kind_and_exact_ratio() -> dict[str, Any]:
    """Run 4 Item #4: exploration_by_kind + combat_temperature stored (beh_temp, beh_eps) -> exact ratio=1, akl=0."""
    pairs = parse_exploration_by_kind(SPIRENET_DEFAULT_EXPLORATION_SPEC)
    assert len(pairs) == 5
    tbl = build_exploration_table(SPIRENET_DEFAULT_EXPLORATION_SPEC)
    assert abs(float(tbl[int(Kind.MAP)]) - 0.01) < 1e-7
    assert abs(float(tbl[int(Kind.CARD_REWARD)]) - 0.025) < 1e-7
    assert abs(float(tbl[int(Kind.EVENT)]) - 0.025) < 1e-7
    assert abs(float(tbl[int(Kind.SHOP)]) - 0.025) < 1e-7
    assert abs(float(tbl[int(Kind.REST)]) - 0.025) < 1e-7
    assert float(tbl[int(Kind.COMBAT)]) == 0.0

    # Mixed batch: combat(T=0.5, eps=0.0), strategic REST(T=1.0, eps=0.025), vote(T=1.5, eps=0.025), WAIT-combat(T=0.5, eps=0.01)
    torch.manual_seed(42)
    z = torch.tensor(
        [
            [2.0, -0.5, 0.3, float("-inf")],
            [1.2, 0.8, -1.5, 0.2],
            [0.1, 0.2, 0.3, float("-inf")],
            [3.0, -2.0, -1.0, -4.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    beh_temps = torch.tensor([0.5, 1.0, 1.5, 0.5], dtype=torch.float32)
    beh_eps = torch.tensor([0.0, 0.025, 0.025, 0.01], dtype=torch.float32)
    acts, lp_old, max_p = sample_actions_logp_and_maxp(z.detach(), temp=beh_temps, eps=beh_eps)
    assert bool(torch.isfinite(lp_old).all()) and bool(((max_p > 0.0) & (max_p <= 1.0)).all())

    cfg = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.0, ent_coef=0.0)
    out = compute_mp_ppo_losses(
        z,
        torch.zeros(4),
        torch.zeros(4),
        actions=acts,
        logp_old=lp_old,
        advantages=torch.tensor([1.0, -0.5, 0.8, -1.2]),
        returns=torch.zeros(4),
        values_old=torch.zeros(4),
        win_target=torch.zeros(4),
        win_mask=torch.zeros(4, dtype=torch.bool),
        pol_mask=torch.ones(4, dtype=torch.bool),
        val_mask=torch.ones(4, dtype=torch.bool),
        n_replaced=0,
        cfg=cfg,
        behavior_temp=beh_temps,
        behavior_eps=beh_eps,
    )
    assert float(out.approx_kl.item()) < 1e-7, f"Expected approx_kl == 0 at unchanged weights, got {out.approx_kl.item()}"
    assert float(out.clipfrac.item()) == 0.0

    # Also verify uniform T=0.5 across ALL decision types (Run 4 final config:
    # combat_temp=0.5, ooc_temp=0.5, vote_temp=0.5, ent_coef=0.0, ent_coef_vote=0.0)
    # with exploration_by_kind eps in {0.0, 0.01, 0.025} -> exact ratio==1.0, approx_kl==0.0,
    # AND non-greedy low-logit action still has strictly positive sampling probability >= eps/n_legal!
    t_half = torch.full((4,), 0.5, dtype=torch.float32)
    eps_r4 = torch.tensor([0.0, 0.025, 0.01, 0.025], dtype=torch.float32)
    acts_r4, lp_old_r4, max_p_r4 = sample_actions_logp_and_maxp(z.detach(), temp=t_half, eps=eps_r4)
    # Verify exact closed-form q(a) = (1 - eps) * softmax(z / 0.5) + eps / n_legal on strategic OOC row 1
    z1_t = z[1].detach() / 0.5
    q1_ref = (1.0 - 0.025) * torch.softmax(z1_t, dim=-1) + 0.025 / 4.0
    assert abs(float(lp_old_r4[1].item()) - float(torch.log(q1_ref[int(acts_r4[1].item())]).item())) < 1e-6
    assert abs(float(max_p_r4[1].item()) - float(q1_ref.max().item())) < 1e-6

    cfg_r4 = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.0, ent_coef=0.0, ent_coef_vote=0.0)
    out_r4 = compute_mp_ppo_losses(
        z,
        torch.zeros(4),
        torch.zeros(4),
        actions=acts_r4,
        logp_old=lp_old_r4,
        advantages=torch.tensor([1.0, -0.5, 0.8, -1.2]),
        returns=torch.zeros(4),
        values_old=torch.zeros(4),
        win_target=torch.zeros(4),
        win_mask=torch.zeros(4, dtype=torch.bool),
        pol_mask=torch.ones(4, dtype=torch.bool),
        val_mask=torch.ones(4, dtype=torch.bool),
        n_replaced=0,
        cfg=cfg_r4,
        vote_step_mask=torch.tensor([False, False, True, False]),
        behavior_temp=t_half,
        behavior_eps=eps_r4,
    )
    assert float(out_r4.approx_kl.item()) < 1e-7, (
        f"Expected approx_kl == 0 at T=0.5 + eps_r4, got {out_r4.approx_kl.item()}"
    )
    assert float(out_r4.clipfrac.item()) == 0.0
    # Verify actor_loss == pg_loss when ent_coef=0 and ent_coef_vote=0 (zero vote entropy bonus)
    assert abs(float(out_r4.actor_loss.item()) - float(out_r4.pg_loss.item())) < 1e-6

    # Also verify select_action_with_aux with policy_temp=0.5 & behavior_eps=0.025 matches exact logp
    rng_np = np.random.default_rng(7)
    role_cur = SeatRoleSpec(seat=0, is_main=True, aux_type=AUX_CURRENT)
    act_aux, lp_aux, rep_aux = select_action_with_aux(
        z[1].detach().numpy(), role_cur, rng_np, policy_temp=0.5, behavior_eps=0.025
    )
    assert not rep_aux
    out_aux = compute_mp_ppo_losses(
        z[1:2],
        torch.zeros(1),
        torch.zeros(1),
        actions=torch.tensor([act_aux], dtype=torch.long),
        logp_old=torch.tensor([lp_aux], dtype=torch.float32),
        advantages=torch.tensor([1.0]),
        returns=torch.zeros(1),
        values_old=torch.zeros(1),
        win_target=torch.zeros(1),
        win_mask=torch.zeros(1, dtype=torch.bool),
        pol_mask=torch.ones(1, dtype=torch.bool),
        val_mask=torch.ones(1, dtype=torch.bool),
        n_replaced=0,
        cfg=cfg_r4,
        behavior_temp=torch.tensor([0.5]),
        behavior_eps=torch.tensor([0.025]),
    )
    assert float(out_aux.approx_kl.item()) < 1e-6

    return {
        "pass": True,
        "approx_kl_mixed": float(out.approx_kl.item()),
        "approx_kl_ooc_t05": float(out_r4.approx_kl.item()),
        "approx_kl_aux_t05": float(out_aux.approx_kl.item()),
    }


def test_confident_subsampling_exemptions_and_ipw_unbiased() -> dict[str, Any]:
    """Run 4 Item #5: confident subsampling exempts strategic kinds + MP new actions & IPW is unbiased."""
    import math
    from types import SimpleNamespace

    # Build 400 synthetic step items:
    # - 200 confident normal combat steps (p=0.98, kind=COMBAT) -> drop-eligible!
    # - 50 uncertain combat steps (p=0.50, kind=COMBAT) -> kept with w=1.0
    # - 50 confident strategic OOC steps (kinds 1,5,6,7,8, p=0.99) -> EXEMPT, kept with w=1.0
    # - 50 confident MP vote screens (mp_exclusive_decision=True, p=0.99) -> EXEMPT, kept with w=1.0
    # - 30 confident MP non-WAIT action screens (MEND/MP-card/ally-target, p=0.99) -> EXEMPT, kept with w=1.0
    # - 20 WAIT-chosen combat steps (has_wait=True, action=n_actions, p=0.95) -> EXEMPT, kept with w=1.0
    items: list[Any] = []
    for _ in range(200):
        items.append(SimpleNamespace(
            frame_kind=int(Kind.COMBAT), mp_exclusive_decision=False, is_vote_explore=False,
            n_actions=4, mp_exclusive_action_mask=np.zeros(4, dtype=np.bool_),
            has_wait=True, action=0, logp_old=math.log(0.98), beh_max_prob=0.98,
        ))
    for _ in range(50):
        items.append(SimpleNamespace(
            frame_kind=int(Kind.COMBAT), mp_exclusive_decision=False, is_vote_explore=False,
            n_actions=4, mp_exclusive_action_mask=np.zeros(4, dtype=np.bool_),
            has_wait=True, action=0, logp_old=math.log(0.50), beh_max_prob=0.50,
        ))
    for k in (1, 5, 6, 7, 8):
        for _ in range(10):
            items.append(SimpleNamespace(
                frame_kind=k, mp_exclusive_decision=False, is_vote_explore=False,
                n_actions=3, mp_exclusive_action_mask=np.zeros(3, dtype=np.bool_),
                has_wait=False, action=0, logp_old=math.log(0.99), beh_max_prob=0.99,
            ))
    for _ in range(50):
        items.append(SimpleNamespace(
            frame_kind=int(Kind.MAP), mp_exclusive_decision=True, is_vote_explore=True,
            n_actions=3, mp_exclusive_action_mask=np.ones(3, dtype=np.bool_),
            has_wait=False, action=0, logp_old=math.log(0.99), beh_max_prob=0.99,
        ))
    for _ in range(30):
        m = np.array([False, True, False, False], dtype=np.bool_)
        items.append(SimpleNamespace(
            frame_kind=int(Kind.COMBAT), mp_exclusive_decision=False, is_vote_explore=False,
            n_actions=4, mp_exclusive_action_mask=m,
            has_wait=False, action=0, logp_old=math.log(0.99), beh_max_prob=0.99,
        ))
    for _ in range(20):
        items.append(SimpleNamespace(
            frame_kind=int(Kind.COMBAT), mp_exclusive_decision=False, is_vote_explore=False,
            n_actions=4, mp_exclusive_action_mask=np.zeros(4, dtype=np.bool_),
            has_wait=True, action=4, logp_old=math.log(0.95), beh_max_prob=0.95,
        ))

    rng = np.random.default_rng(1234)
    kept_idx, weights, stats = subsample_confident_items(
        items, tau=0.90, keep=0.20, exempt_kinds=(1, 5, 6, 7, 8), unbiased_mode="ipw", rng=rng
    )
    kept_set = set(int(i) for i in kept_idx)
    # Every non-eligible / exempt row (indices 200..399) MUST be 100% preserved with weight 1.0!
    for idx in range(200, 400):
        assert idx in kept_set, f"Exempt/non-confident row {idx} was unexpectedly dropped!"
    for pos, idx in enumerate(kept_idx):
        if int(idx) >= 200:
            assert abs(float(weights[pos]) - 1.0) < 1e-6
        else:
            assert abs(float(weights[pos]) - 5.0) < 1e-5  # 1 / 0.20 == 5.0
    assert stats["n_drop_eligible"] == 200 and stats["n_dropped"] > 100

    # Monte Carlo unbiasedness check: E[sum(w_i * g_i)] == sum(g_i) within 2%
    g = np.linspace(0.5, 2.5, len(items), dtype=np.float64)
    true_sum = float(g.sum())
    est_sums = []
    for s in range(300):
        ki, w, _ = subsample_confident_items(
            items, tau=0.90, keep=0.20, exempt_kinds=(1, 5, 6, 7, 8), unbiased_mode="ipw",
            rng=np.random.default_rng(10_000 + s),
        )
        est_sums.append(float((w.astype(np.float64) * g[ki]).sum()))
    rel_err = abs(float(np.mean(est_sums)) - true_sum) / true_sum
    assert rel_err < 0.02, f"IPW estimator biased! rel_err={rel_err:.4f}"

    return {
        "pass": True,
        "kept_frac": stats["kept_frac"],
        "n_dropped": stats["n_dropped"],
        "ipw_mc_rel_err": round(rel_err, 5),
    }


def test_hard_case_seed_replay_and_exclusion() -> dict[str, Any]:
    """Run 4 Item #6: hard-case seed_replay FIFO ring, max_replays/age eviction, and strict eval/3M exclusion."""
    panel_dirs = tuple(
        p for p in (default_spirenet_panels_dir(), default_coop_panels_dir()) if p.is_dir()
    )
    excluded = load_all_excluded_mp_seeds(panel_dirs)
    assert len(excluded) > 0, "Expected non-empty eval panel excluded seeds"
    sample_panel_seed = next(iter(excluded))

    pool = MpLossSeedPool(excluded, pool_size=4, max_replays=2, max_age_updates=10)

    # 1. Forbidden seeds MUST be rejected (eval panel, 3,000,000 band, [2^55, 2^61))
    assert is_forbidden_mp_seed(sample_panel_seed, excluded)
    assert is_forbidden_mp_seed(3_000_000, excluded)
    assert is_forbidden_mp_seed(3_009_999, excluded)
    assert is_forbidden_mp_seed(1 << 56, excluded)
    assert not pool.add(seed=sample_panel_seed, n_seats=2, lineup=("IRONCLAD", "SILENT"), comm_on=True, current_update=1)
    assert not pool.add(seed=3_000_123, n_seats=2, lineup=("IRONCLAD", "SILENT"), comm_on=True, current_update=1)
    assert not pool.add(seed=(1 << 56) + 7, n_seats=2, lineup=("IRONCLAD", "SILENT"), comm_on=True, current_update=1)
    assert len(pool) == 0 and pool.rejected_forbidden == 3

    # 2. Replay losses MUST NOT be re-admitted
    assert not pool.add(
        seed=50_001, n_seats=2, lineup=("IRONCLAD", "SILENT"), comm_on=True, current_update=1, is_replay=True
    )
    assert len(pool) == 0

    # 3. Fresh training loss admitted & replayed up to max_replays=2, then evicted
    assert pool.add(seed=50_001, n_seats=2, lineup=("IRONCLAD", "SILENT"), comm_on=True, current_update=1)
    assert len(pool) == 1
    rng = np.random.default_rng(7)
    assert pool.sample(rng, current_update=2, p_hard=0.0) is None
    e1 = pool.sample(rng, current_update=2, p_hard=1.0)
    assert e1 is not None and e1.seed == 50_001 and e1.replays_used == 1
    e2 = pool.sample(rng, current_update=3, p_hard=1.0)
    assert e2 is not None and e2.seed == 50_001 and e2.replays_used == 2
    assert len(pool) == 0, "Entry should be evicted after reaching max_replays=2"

    # 4. Age eviction (> max_age_updates=10) & bounded pool_size=4 FIFO ring
    assert pool.add(seed=50_010, n_seats=4, lineup=("IRONCLAD", "SILENT", "DEFECT", "REGENT"), comm_on=False, current_update=5)
    assert pool.sample(rng, current_update=20, p_hard=1.0) is None  # age 15 > 10 => pruned
    assert len(pool) == 0
    for s_i in range(6):
        assert pool.add(seed=60_000 + s_i, n_seats=2, lineup=("IRONCLAD", "SILENT"), comm_on=True, current_update=20)
    assert len(pool) == 4, f"Expected FIFO ring capped at pool_size=4, got {len(pool)}"

    return {
        "pass": True,
        "excluded_panel_seeds_loaded": len(excluded),
        "rejected_forbidden": pool.rejected_forbidden,
    }


def test_staleness_filter_compile_and_run4_boot_dry_run() -> dict[str, Any]:
    """Run 4 Item #7: max_staleness filter + g4_mp_m2_boot.py --dry-run full Run 4 SpireNet CLI validation."""
    from types import SimpleNamespace

    raw_items = [SimpleNamespace(gen_update=u) for u in (10, 8, 7, 6, 10, 9)]
    kept_off, drop_off = filter_stale_items(raw_items, current_update=10, max_staleness=-1)
    assert len(kept_off) == 6 and drop_off == 0
    kept_2, drop_2 = filter_stale_items(raw_items, current_update=10, max_staleness=2)
    assert len(kept_2) == 4 and drop_2 == 2  # lags 0,2,0,1 kept; lags 3,4 dropped!

    # Validate full Run 4 CLI through g4_mp_m2_boot.py --dry-run (0 unknown flags + bash -n PASS)
    py_bin = sys.executable
    with tempfile.TemporaryDirectory(prefix="mp_run4_dry_") as td:
        out_sh = Path(td) / "run4_pipeline.sh"
        cmd = [
            py_bin,
            str(repo_root() / "infra/g4/mp_m2_boot.py"),
            "--dry-run",
            "--dry-run-out", str(out_sh),
            "--m1-ckpt-name", "mp_student_ema_4.0M_bf16.pt",
            "--reward-mode", "spirenet",
            "--spirenet-floor-reward", "0.01",
            "--spirenet-elite-reward", "0.02",
            "--spirenet-boss-reward", "0.10",
            "--spirenet-hp-coef", "0.10",
            "--reward-gamma", "0.9998",
            "--shaping-fade-updates", "4000",
            "--shaping-end-scale", "0.25",
            "--win-reward", "1.0",
            "--loss-reward", "-0.1",
            "--step-cap-as-loss",
            "--gae-mode", "macro_micro",
            "--gae-gamma", "1.0",
            "--gae-lam", "0.99",
            "--critic-value-bins", "51",
            "--critic-value-vmin", "-0.5",
            "--critic-value-vmax", "2.5",
            "--critic-value-sigma", "0.05",
            "--policy-temp", "0.5",
            "--combat-temperature", "0.5",
            "--ooc-temperature", "0.5",
            "--vote-policy-temp", "0.5",
            "--ent-coef", "0.0",
            "--ent-coef-vote", "0.0",
            "--exploration-by-kind", "1:0.01,5:0.025,6:0.025,7:0.025,8:0.025",
            "--mp-vote-explore-eps", "0.025",
            "--confident-tau", "0.90",
            "--confident-keep", "0.20",
            "--confident-exempt-kinds", "1,5,6,7,8",
            "--confident-unbiased-mode", "ipw",
            "--hard-case-p", "0.25",
            "--hard-case-pool-size", "512",
            "--hard-case-max-replays", "3",
            "--hard-case-max-age-updates", "3000",
            "--rollout-steps", "77824",
            "--minibatch-size", "8192",
            "--micro-bs", "512",
            "--ppo-epochs", "1",
            "--max-staleness", "2",
            "--critic-unfreeze-top-k", "2",
            "--critic-backbone-lr-scale", "0.3",
            "--actor-lr", "1e-5",
            "--actor-lr-mp", "1e-4",
            "--kl-mp-actions-beta", "0.05",
            "--kl-ramp-start-update", "10",
            "--kl-ramp-updates", "40",
            "--enable-wait",
            "--no-milestone-eval",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, f"Run 4 boot --dry-run failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        assert "DRY_RUN_OK" in r.stdout and "0 unknown train_mp_ppo flags" in r.stdout
        sh_txt = out_sh.read_text(encoding="utf-8")
        for needle in (
            "--reward-mode \"spirenet\"",
            "--gae-mode \"macro_micro\"",
            "--critic-value-bins 51",
            "--exploration-by-kind",
            "--confident-tau 0.9",
            "--hard-case-p 0.25",
            "--max-staleness 2",
            "--kl-mp-actions-beta 0.05",
            "--kl-ramp-start-update 10",
            "--kl-ramp-updates 40",
        ):
            assert needle in sh_txt, f"Expected {needle!r} in generated Run 4 pipeline script!"

    return {"pass": True, "stale_dropped": drop_2, "boot_dry_run_ok": True}


def test_kl_mp_actions_beta_anchor() -> dict[str, Any]:
    """Verify `--kl-mp-actions-beta B` weak Reverse-KL anchor on MP-new actions (WAIT/MEND/votes/etc.)."""
    neg_inf = float("-inf")
    ref_z = torch.tensor(
        [
            [1.2, 0.5, -1.6, -1.6],
            [1.0, 0.4, -0.3, -3.0],
            [0.6, 0.1, -0.4, neg_inf],
            [0.9, -0.2, 0.3, neg_inf],
        ],
        dtype=torch.float32,
    )
    legal = torch.isfinite(ref_z)
    kl_act_m = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
            [False, False, False, False],
            [True, True, True, False],
        ],
        dtype=torch.bool,
    )
    kl_step_m = torch.tensor([True, True, False, True], dtype=torch.bool)
    vote_step_m = torch.tensor([False, False, True, False], dtype=torch.bool)
    actions = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    behav_temp = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32)

    sub_m = legal & kl_act_m & kl_step_m.unsqueeze(-1)
    mp_m = legal & (~sub_m)
    ref_probs_sub = torch.zeros_like(ref_z)
    ref_mp_mass = torch.full((4,), -1.0, dtype=torch.float32)
    ref_probs_full = torch.zeros_like(ref_z)
    for i in range(4):
        if bool(sub_m[i].sum() >= 2):
            ref_probs_sub[i, sub_m[i]] = torch.softmax(ref_z[i, sub_m[i]], dim=-1)
        p_full = torch.softmax(ref_z[i, legal[i]], dim=-1)
        if bool(sub_m[i].any()) and bool(mp_m[i].any()):
            p_full_row = torch.zeros(4, dtype=torch.float32)
            p_full_row[legal[i]] = p_full
            ref_mp_mass[i] = float(p_full_row[mp_m[i]].sum().item())
        elif (not bool(sub_m[i].any())) and int(mp_m[i].sum().item()) >= 2:
            ref_probs_full[i, legal[i]] = p_full

    def _run(z_in: torch.Tensor, beta_mp: float, *, use_cached: bool = True, beta_solo: float = 0.15):
        z_t = z_in.detach().clone().requires_grad_(True)
        with torch.no_grad():
            lp_old = torch.log_softmax(z_t / behav_temp.unsqueeze(1), dim=-1)[torch.arange(4), actions]
        cfg = MpPPOConfig(
            clip_eps=0.1,
            kl_init_beta=beta_solo,
            kl_mp_actions_beta=beta_mp,
            ent_coef=0.0,
            ent_coef_vote=0.0,
            policy_temp=0.5,
            vote_policy_temp=0.5,
        )
        out = compute_mp_ppo_losses(
            z_t,
            torch.zeros(4, requires_grad=True),
            torch.zeros(4, requires_grad=True),
            actions=actions,
            logp_old=lp_old,
            advantages=torch.zeros(4, dtype=torch.float32),
            returns=torch.zeros(4, dtype=torch.float32),
            values_old=torch.zeros(4, dtype=torch.float32),
            win_target=torch.zeros(4, dtype=torch.float32),
            win_mask=torch.zeros(4, dtype=torch.bool),
            pol_mask=torch.ones(4, dtype=torch.bool),
            val_mask=torch.ones(4, dtype=torch.bool),
            n_replaced=0,
            cfg=cfg,
            ref_probs=(ref_probs_sub if use_cached else None),
            ref_logits=(None if use_cached else ref_z),
            ref_mp_mass=(ref_mp_mass if use_cached else None),
            ref_probs_full=(ref_probs_full if use_cached else None),
            kl_action_mask=kl_act_m,
            kl_step_mask=kl_step_m,
            vote_step_mask=vote_step_m,
            behavior_temp=behav_temp,
        )
        out.actor_loss.backward()
        assert z_t.grad is not None
        g_clean = torch.where(legal, z_t.grad, torch.zeros_like(z_t.grad))
        assert bool(torch.isfinite(g_clean).all()), f"Non-finite grad: {z_t.grad}"
        return out, g_clean

    z_up = ref_z.clone()
    z_up[0, 2] += 1.5
    z_up[0, 3] += 1.5
    z_up[1, 3] += 1.5
    z_up[2, 0] += 1.2
    out_b0_a, g_b0_a = _run(z_up, beta_mp=0.0, use_cached=True)
    out_b0_b, g_b0_b = _run(z_up, beta_mp=0.0, use_cached=False)
    assert float(out_b0_a.actor_loss.item()) == float(out_b0_b.actor_loss.item())
    assert float((g_b0_a - g_b0_b).abs().max().item()) == 0.0
    assert float(g_b0_a[0, 2].item()) == 0.0 and float(g_b0_a[0, 3].item()) == 0.0
    assert float(g_b0_a[1, 3].item()) == 0.0
    assert float(g_b0_a[2, :3].abs().max().item()) == 0.0
    assert out_b0_a.kl_mp_loss is not None and float(out_b0_a.kl_mp_loss.item()) > 0.05
    assert out_b0_b.kl_mp_loss is not None and float(out_b0_b.kl_mp_loss.item()) == 0.0

    out_eq, g_eq = _run(ref_z, beta_mp=0.05, use_cached=True)
    assert out_eq.kl_mp_loss is not None and float(out_eq.kl_mp_loss.item()) < 1e-7
    assert float(g_eq.abs().max().item()) < 1e-6

    out_up_c, g_up_c = _run(z_up, beta_mp=0.05, use_cached=True)
    out_up_f, g_up_f = _run(z_up, beta_mp=0.05, use_cached=False)
    assert out_up_c.kl_mp_loss is not None and float(out_up_c.kl_mp_loss.item()) > 0.05
    assert out_up_c.n_kl_mp_steps == 3
    assert float(g_up_c[0, 2].item()) > 1e-4 and float(g_up_c[0, 3].item()) > 1e-4
    assert float(g_up_c[1, 3].item()) > 1e-4
    assert float(g_up_c[2, 0].item()) > 1e-4
    assert float((g_up_c[3, :3] - g_b0_a[3, :3]).abs().max().item()) == 0.0
    _out_solo0, g_solo0 = _run(z_up, beta_mp=0.05, use_cached=True, beta_solo=0.0)
    assert float(g_solo0[3, :3].abs().max().item()) == 0.0
    cache_err = abs(float(out_up_c.kl_mp_loss.item()) - float(out_up_f.kl_mp_loss.item())) + float((g_up_c - g_up_f).abs().max().item())
    assert cache_err < 1e-6

    z_dn = ref_z.clone()
    z_dn[0, 2] -= 1.5
    z_dn[0, 3] -= 1.5
    z_dn[1, 3] -= 1.5
    out_dn, g_dn = _run(z_dn, beta_mp=0.05, use_cached=True)
    assert out_dn.kl_mp_loss is not None and float(out_dn.kl_mp_loss.item()) > 1e-3
    assert float(g_dn[0, 2].item()) < -1e-5 and float(g_dn[0, 3].item()) < -1e-5
    assert float(g_dn[1, 3].item()) < -1e-5

    z_retarget = ref_z.clone()
    lse_m0 = float(torch.logsumexp(ref_z[0, 2:4], dim=-1).item())
    z_retarget[0, 2] = lse_m0 + float(np.log(0.95))
    z_retarget[0, 3] = lse_m0 + float(np.log(0.05))
    out_rt, g_rt = _run(z_retarget, beta_mp=0.05, use_cached=True)
    assert out_rt.kl_mp_loss is not None and float(out_rt.kl_mp_loss.item()) < 1e-7
    assert float(g_rt[0, 2:4].abs().max().item()) < 1e-6

    return {
        "pass": True,
        "kl_mp_up": round(float(out_up_c.kl_mp_loss.item()), 5),
        "grad_mend_up": round(float(g_up_c[0, 2].item()), 6),
        "grad_wait_up": round(float(g_up_c[1, 3].item()), 6),
        "grad_mend_down": round(float(g_dn[0, 2].item()), 6),
        "grad_wait_down": round(float(g_dn[1, 3].item()), 6),
        "kl_mp_retarget": round(float(out_rt.kl_mp_loss.item()), 8),
        "cache_vs_fallback_err": round(cache_err, 8),
    }


def test_kl_linear_ramp_schedule_and_zero_grad(
    vocab: Vocab, catalog: Catalog, tok: Tokenizer
) -> dict[str, Any]:
    """Verify dual-KL linear warmup ramp (`--kl-ramp-start-update`, `--kl-ramp-updates`), resume continuity, & 0 grad at beta==0."""
    from spire_coop.multiplayer.rl.ppo import compute_kl_betas, compute_kl_ramp_scale, linear_kl_beta
    from spire_coop.multiplayer.rl.trainer import save_mp_m2_resume_state

    for u in range(10):
        b_s, b_m = compute_kl_betas(
            u, kl_init_beta=0.15, kl_init_beta_end=0.05, kl_mp_actions_beta=0.05, ramp_start_update=10, ramp_updates=40
        )
        assert b_s == 0.0 and b_m == 0.0

    b_s10, b_m10 = compute_kl_betas(
        10, kl_init_beta=0.15, kl_mp_actions_beta=0.05, ramp_start_update=10, ramp_updates=40
    )
    assert abs(b_s10 - 0.15 * (1.0 / 40.0)) < 1e-9 and abs(b_m10 - 0.05 * (1.0 / 40.0)) < 1e-9

    b_s29, b_m29 = compute_kl_betas(
        29, kl_init_beta=0.15, kl_mp_actions_beta=0.05, ramp_start_update=10, ramp_updates=40
    )
    assert abs(b_s29 - 0.075) < 1e-9 and abs(b_m29 - 0.025) < 1e-9

    b_s49, b_m49 = compute_kl_betas(
        49, kl_init_beta=0.15, kl_mp_actions_beta=0.05, ramp_start_update=10, ramp_updates=40
    )
    assert abs(b_s49 - 0.15) < 1e-9 and abs(b_m49 - 0.05) < 1e-9

    prev = (-1.0, -1.0)
    for u in range(0, 75):
        cur = compute_kl_betas(
            u, kl_init_beta=0.15, kl_mp_actions_beta=0.05, ramp_start_update=10, ramp_updates=40
        )
        assert cur[0] >= prev[0] - 1e-12 and cur[1] >= prev[1] - 1e-12
        if u >= 49:
            assert abs(cur[0] - 0.15) < 1e-9 and abs(cur[1] - 0.05) < 1e-9
        prev = cur

    leg_s, leg_m = compute_kl_betas(
        5, progress=0.5, kl_init_beta=0.15, kl_init_beta_end=0.05, kl_mp_actions_beta=0.05, ramp_start_update=0, ramp_updates=0
    )
    assert abs(leg_s - linear_kl_beta(0.5, 0.15, 0.05)) < 1e-9 and abs(leg_m - 0.05) < 1e-9
    assert compute_kl_ramp_scale(0, ramp_start_update=0, ramp_updates=0) == 1.0

    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=False))
    crit = CentralizedTeamCritic.from_student(stu, tok.layout, catalog, freeze_backbone=True, use_value_norm=False)
    with tempfile.TemporaryDirectory(prefix="mp_kl_ramp_res_") as td:
        rpath = Path(td) / "latest_resume_state.pt"
        save_mp_m2_resume_state(
            rpath,
            stu,
            stu,
            crit,
            None,
            None,
            tok,
            phase="ppo",
            warmup_step=10,
            warmup_urows=1000,
            warmup_done=True,
            warmup_ev=0.55,
            step=15,
            opt_step=30,
            urows=1_167_360,
            next_milestone_idx=2,
            lr_mult=1.0,
            wall_s_accum=123.0,
            init_wait_logit_bias=0.0,
            old_ckpt_pool=None,
            pool_stats={},
            extra={"kl_ramp_start_update": 10, "kl_ramp_updates": 40, "kl_mp_actions_beta": 0.05},
        )
        rck = torch.load(str(rpath), map_location="cpu", weights_only=False)
        resumed_step = int(rck["step"])
        assert resumed_step == 15
        res_betas = compute_kl_betas(
            resumed_step, kl_init_beta=0.15, kl_mp_actions_beta=0.05, ramp_start_update=10, ramp_updates=40
        )
        exp_betas = (0.15 * (6.0 / 40.0), 0.05 * (6.0 / 40.0))
        assert abs(res_betas[0] - exp_betas[0]) < 1e-9 and abs(res_betas[1] - exp_betas[1]) < 1e-9

    ref_z = torch.tensor([[1.2, 0.4, -1.5], [0.9, -0.3, -2.8]], dtype=torch.float32)
    z_drifted = (ref_z + torch.tensor([[1.4, -1.1, 1.8], [-1.2, 1.3, 1.9]], dtype=torch.float32)).requires_grad_(True)
    kl_act_m = torch.tensor([[True, True, False], [True, True, False]], dtype=torch.bool)
    kl_step_m = torch.tensor([True, True], dtype=torch.bool)
    actions = torch.tensor([0, 0], dtype=torch.long)
    with torch.no_grad():
        lp_old = torch.log_softmax(z_drifted / 0.5, dim=-1)[torch.arange(2), actions]
        ref_probs_sub = torch.zeros_like(ref_z)
        ref_probs_sub[:, :2] = torch.softmax(ref_z[:, :2], dim=-1)
        ref_mp_mass = torch.softmax(ref_z, dim=-1)[:, 2]
    cfg0 = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.15, kl_mp_actions_beta=0.05, ent_coef=0.0, ent_coef_vote=0.0)
    out0 = compute_mp_ppo_losses(
        z_drifted,
        torch.zeros(2, requires_grad=True),
        torch.zeros(2, requires_grad=True),
        actions=actions,
        logp_old=lp_old,
        advantages=torch.zeros(2, dtype=torch.float32),
        returns=torch.zeros(2, dtype=torch.float32),
        values_old=torch.zeros(2, dtype=torch.float32),
        win_target=torch.zeros(2, dtype=torch.float32),
        win_mask=torch.zeros(2, dtype=torch.bool),
        pol_mask=torch.ones(2, dtype=torch.bool),
        val_mask=torch.ones(2, dtype=torch.bool),
        n_replaced=0,
        cfg=cfg0,
        ref_probs=ref_probs_sub,
        ref_mp_mass=ref_mp_mass,
        kl_action_mask=kl_act_m,
        kl_step_mask=kl_step_m,
        kl_beta_override=0.0,
        kl_mp_actions_beta_override=0.0,
        behavior_temp=0.5,
    )
    out0.actor_loss.backward()
    assert z_drifted.grad is not None
    assert float(z_drifted.grad.abs().max().item()) == 0.0
    assert float(out0.kl_init_loss.item()) > 0.1
    assert out0.kl_mp_loss is not None and float(out0.kl_mp_loss.item()) > 0.05

    return {
        "pass": True,
        "u9_betas": (0.0, 0.0),
        "u10_betas": (round(b_s10, 6), round(b_m10, 6)),
        "u29_betas": (round(b_s29, 6), round(b_m29, 6)),
        "u49_betas": (round(b_s49, 6), round(b_m49, 6)),
        "resume_step15_betas": (round(res_betas[0], 6), round(res_betas[1], 6)),
        "zero_beta_grad_max": 0.0,
        "zero_beta_monitored_kl0": round(float(out0.kl_init_loss.item()), 4),
        "zero_beta_monitored_kl_mp": round(float(out0.kl_mp_loss.item()), 4),
    }


@pytest.mark.real_host
def test_real_spirehost_run4_spirenet_recipe_s2_s4(
    vocab: Vocab, catalog: Catalog, tok: Tokenizer
) -> dict[str, Any]:
    if not (HOST_CMD_MAC and Path(HOST_CMD_MAC).is_file()):
        pytest.skip("Set SPIRE_HOST_CMD to run real-host Run 4 SpireNet recipe smoke.")
    """Real C# SpireHost 2-seat and 4-seat E2E smoke with ALL 7 Run 4 SpireNet recipe features enabled!"""
    if not Path(HOST_CMD_MAC).is_file():
        return {"pass": False, "error": f"Missing {HOST_CMD_MAC}"}

    py_bin = sys.executable
    reports: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="mp_m2_run4_e2e_") as td:
        td_p = Path(td)
        compact_ckpt = td_p / "compact_init_m1.pt"
        scfg = _tiny_cfg()
        base = SpireToE2EStudent(tok.layout, catalog, scfg)
        stu = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=True))
        save_mp_student_ema_ckpt(compact_ckpt, stu, tok, meta={"test": "run4_e2e"}, bf16_weights=False)

        for n_seats in (2, 4):
            out_dir = td_p / f"run4_s{n_seats}"
            t0 = time.perf_counter()
            cmd = [
                py_bin,
                str(_HERE / "train_mp_ppo.py"),
                "--student-ckpt", str(compact_ckpt),
                "--vocab-dir", str(VOCAB_DIR),
                "--host-cmd", HOST_CMD_MAC,
                "--out-dir", str(out_dir),
                "--workers", "1",
                "--envs-per-worker", "1",
                "--stagger-sec", "0.0",
                "--seat-choices", str(n_seats),
                "--seat-probs", "1.0",
                "--comm-on-prob", "0.75",
                "--ascension", "10",
                "--max-host-steps", "40",
                "--reward-mode", "spirenet",
                "--spirenet-floor-reward", "0.01",
                "--spirenet-elite-reward", "0.02",
                "--spirenet-boss-reward", "0.10",
                "--spirenet-hp-coef", "0.10",
                "--reward-gamma", "0.9998",
                "--shaping-fade-updates", "10",
                "--shaping-end-scale", "0.25",
                "--win-reward", "1.0",
                "--loss-reward", "-0.1",
                "--step-cap-as-loss",
                "--gae-mode", "macro_micro",
                "--gae-gamma", "1.0",
                "--gae-lam", "0.99",
                "--critic-init-from-student",
                "--critic-freeze-backbone",
                "--critic-unfreeze-top-k", "1",
                "--critic-backbone-lr-scale", "0.3",
                "--critic-value-bins", "51",
                "--critic-value-vmin", "-0.5",
                "--critic-value-vmax", "2.5",
                "--critic-value-sigma", "0.05",
                "--combat-temperature", "0.5",
                "--ooc-temperature", "1.0",
                "--exploration-by-kind", "1:0.01,5:0.025,6:0.025,7:0.025,8:0.025",
                "--mp-vote-explore-eps", "0.025",
                "--confident-tau", "0.90",
                "--confident-keep", "0.20",
                "--confident-unbiased-mode", "ipw",
                "--hard-case-p", "0.25",
                "--hard-case-pool-size", "32",
                "--hard-case-max-replays", "2",
                "--max-staleness", "2",
                "--enable-wait",
                "--wait-calib-samples", "6",
                "--wait-calib-max-rounds", "20",
                "--value-warmup-steps", "1",
                "--value-warmup-max-steps", "1",
                "--value-warmup-rollout-mode", "episode",
                "--value-warmup-batch-steps", "16",
                "--value-warmup-epochs", "1",
                "--rollout-steps", "24",
                "--minibatch-size", "16",
                "--micro-bs", "8",
                "--ppo-epochs", "1",
                "--max-steps", "2",
                "--lr-warmup-steps", "0",
                "--actor-lr", "1e-5",
                "--actor-lr-mp", "1e-4",
                "--critic-lr", "1e-3",
                "--clip-eps", "0.1",
                "--kl-init-beta", "0.15",
                "--kl-init-beta-end", "0.05",
                "--kl-mp-actions-beta", "0.05",
                "--milestone-urows", "1000000",
                "--save-every-sec", "0",
                "--device", "cpu",
                "--seed", str(20261500 + n_seats * 31),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            assert r.returncode == 0, f"[Run4 E2E s{n_seats}] failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
            recs = [
                json.loads(ln)
                for ln in (out_dir / "train_mp_m2.jsonl").read_text(encoding="utf-8").strip().splitlines()
            ]
            v0_r = [x for x in recs if x.get("phase") == "v0"]
            ppo_r = [x for x in recs if x.get("phase") == "ppo"]
            assert len(v0_r) >= 1 and len(ppo_r) >= 2
            for x in ppo_r:
                assert x["gae_mode"] == "macro_micro"
                assert int(x["critic_value_bins"]) == 51
                assert bool(x["conf_subsampling_enabled"]) is True
                assert "fresh_wr" in x and "replay_wr" in x and "shaping_scale" in x
                for k in ("pg_loss", "vf_loss", "kl_init", "kl_mp", "approx_kl", "ev_batch"):
                    assert np.isfinite(x[k]), f"Non-finite {k}={x[k]}"
            # Verify shaping_scale decayed from step 1 -> step 2!
            assert ppo_r[1]["shaping_scale"] < ppo_r[0]["shaping_scale"], (
                f"Expected shaping_scale decay: {ppo_r[0]['shaping_scale']} -> {ppo_r[1]['shaping_scale']}"
            )
            reports[f"s{n_seats}"] = {
                "wall_s": round(time.perf_counter() - t0, 2),
                "v0_vf_loss": v0_r[0]["vf_loss"],
                "ppo_steps": len(ppo_r),
                "shaping_scales": [x["shaping_scale"] for x in ppo_r],
                "conf_kept_fracs": [x["conf_kept_frac"] for x in ppo_r],
                "vf_losses": [x["vf_loss"] for x in ppo_r],
                "kl_inits": [x["kl_init"] for x in ppo_r],
            }

    return {"pass": True, **reports}


def main() -> int:
    ap = argparse.ArgumentParser(description="M2 CTDE PPO Readiness Verification Suite")
    ap.add_argument("--with-real-host", action="store_true", help="Also run 2-seat & 4-seat real C# SpireHost E2E smoke + resume")
    ap.add_argument("--only-real-host", action="store_true", help="Run ONLY the real C# SpireHost E2E smoke")
    ap.add_argument("--only-dry-init", action="store_true", help="Run ONLY the real M1+B2 formal-mode pre-V0 dry-init smoke")
    args = ap.parse_args()

    vocab = Vocab.load(str(VOCAB_DIR / "vocab.json"))
    catalog = Catalog.load(str(VOCAB_DIR / "catalog.json"), vocab)
    tok = Tokenizer(vocab, make_student_tokenizer_config())

    tests: list[tuple[str, Any]] = [
        ("test1_per_seat_gae_terminal_2_4_seats", test_per_seat_gae_terminal_2_and_4_seats),
        ("test2_kl_anchor_masking_cycleban", lambda: test_kl_anchor_and_masking(vocab, tok)),
        ("test3_ctde_critic_private_screens_isolation", lambda: test_ctde_critic_private_screens_isolation(vocab, catalog, tok)),
        ("test4_ckpt_loading_b2_and_m1_and_wait_bias", lambda: test_ckpt_loading_b2_solo_and_m1_mp_and_wait_bias(vocab, catalog, tok)),
        ("test5_packed_critic_and_wait_actor_parity", lambda: test_packed_critic_and_wait_actor_parity(vocab, catalog, tok)),
        ("test6_temp_alignment_subspace_kl_and_vote_exploration", lambda: test_temp_alignment_subspace_kl_and_vote_exploration(vocab, catalog, tok)),
        ("test7_wait_auto_calibration_and_wait_features", lambda: test_wait_auto_calibration_and_wait_features(vocab, catalog, tok)),
        ("test8_new_mp_features_and_comm_intents_removal", lambda: test_new_mp_features_and_comm_intents_removal(vocab, catalog, tok)),
        ("test9_critic_backbone_reuse_valuenorm_and_privileged_roles", lambda: test_critic_backbone_reuse_valuenorm_and_privileged_roles(vocab, catalog, tok)),
        ("test10_fcp_stratified_pool_biased_teammates_and_naht", lambda: test_fcp_stratified_pool_biased_teammates_and_naht(vocab, catalog, tok)),
        ("test11_eval_zsc_telemetry_and_pbrs_hook", lambda: test_eval_zsc_telemetry_and_pbrs_hook(vocab)),
        ("test12_addendum_pbrs_coop_features_gae_and_catalog", lambda: test_addendum_pbrs_coop_features_gae_and_catalog(vocab, catalog, tok)),
        ("test13_real_ckpt_fcp_and_loaders", lambda: test_real_ckpt_fcp_and_loaders(vocab, catalog, tok)),
        ("test14_segment_gae_pbrs_frozen_critic_and_wait_bias", lambda: test_segment_gae_pbrs_frozen_critic_and_wait_bias(vocab, catalog, tok)),
        ("test15_critic_calibration_and_subspace_entropy_zero_grad", lambda: test_critic_calibration_and_subspace_entropy_zero_grad(vocab, catalog, tok)),
        ("test16_critic_no_freeze_and_unfreeze_top_k", lambda: test_critic_no_freeze_and_unfreeze_top_k(vocab, catalog, tok)),
        ("test17_actor_lr_mp_freeze_base_and_resume_compat", lambda: test_actor_lr_mp_freeze_base_and_resume_compat(vocab, catalog, tok)),
        ("test18_spirenet_reward_shaping_and_fade", lambda: test_spirenet_reward_shaping_and_fade(vocab)),
        ("test19_macro_micro_gae_stitched_and_wait", test_macro_micro_gae_stitched_and_wait),
        ("test20_hl_gauss_51bin_critic_dense_packed_and_exclusion", lambda: test_hl_gauss_51bin_critic_dense_packed_and_exclusion(vocab, catalog, tok)),
        ("test21_exploration_by_kind_and_exact_ratio", test_exploration_by_kind_and_exact_ratio),
        ("test22_confident_subsampling_exemptions_and_ipw_unbiased", test_confident_subsampling_exemptions_and_ipw_unbiased),
        ("test23_hard_case_seed_replay_and_exclusion", test_hard_case_seed_replay_and_exclusion),
        ("test24_staleness_filter_compile_and_run4_boot_dry_run", test_staleness_filter_compile_and_run4_boot_dry_run),
        ("test25_kl_mp_actions_beta_anchor", test_kl_mp_actions_beta_anchor),
        ("test26_kl_linear_ramp_schedule_and_zero_grad", lambda: test_kl_linear_ramp_schedule_and_zero_grad(vocab, catalog, tok)),
    ]
    if args.only_dry_init:
        tests = [("test27_real_ckpt_m2_formal_dry_init_smoke", test_real_ckpt_m2_formal_dry_init_smoke)]
    elif args.only_real_host:
        tests = [
            ("test27_real_ckpt_m2_formal_dry_init_smoke", test_real_ckpt_m2_formal_dry_init_smoke),
            ("test28_real_spirehost_m2_2_4_seat_e2e_resume", lambda: test_real_spirehost_m2_2seat_and_4seat_e2e_smoke(vocab, catalog, tok)),
            ("test29_real_spirehost_run4_spirenet_recipe_s2_s4", lambda: test_real_spirehost_run4_spirenet_recipe_s2_s4(vocab, catalog, tok)),
        ]
    elif args.with_real_host:
        tests.append(("test27_real_ckpt_m2_formal_dry_init_smoke", test_real_ckpt_m2_formal_dry_init_smoke))
        tests.append(("test28_real_spirehost_m2_2_4_seat_e2e_resume", lambda: test_real_spirehost_m2_2seat_and_4seat_e2e_smoke(vocab, catalog, tok)))
        tests.append(("test29_real_spirehost_run4_spirenet_recipe_s2_s4", lambda: test_real_spirehost_run4_spirenet_recipe_s2_s4(vocab, catalog, tok)))

    results: dict[str, Any] = {}
    t0 = time.perf_counter()
    for name, fn in tests:
        ta = time.perf_counter()
        print(f"=== Running {name} ===", flush=True)
        res = fn()
        res["wall_s"] = round(time.perf_counter() - ta, 2)
        results[name] = res
        print(f"PASS {name} ({res['wall_s']}s): {json.dumps(res)}", flush=True)

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    results["all_pass"] = all(v["pass"] for k, v in results.items() if isinstance(v, dict) and "pass" in v)
    print("\n=== M2 READINESS SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
