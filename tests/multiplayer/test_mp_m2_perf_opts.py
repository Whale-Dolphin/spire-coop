"""Pytest verification suite for M2 PPO throughput optimizations in `spire_coop`.

Covers:
  1. All new CLI flags default OFF (`async_rollout`, `skip_ref_when_kl_zero`, `ref_monitor_every`,
     `defer_critic_batch_size`, `min_batch_workers`, `compile_rollout`, `sort_microbatches_by_len`).
  2. Mathematical equivalence of `--defer-critic-batch-size` vs inline critic (`value_old`, `macro_micro` GAE `adv` & `ret`).
  3. Mathematical equivalence of `--skip-ref-when-kl-zero` + `_compute_subsampled_ref_kl_monitor`
     (exact 0.0 gradient diff when beta==0; exact kl0 & kl_mp match).
  4. Mathematical equivalence of `--sort-microbatches-by-len` (exact summed actor & critic gradients).
  5. Async inference snapshot isolation + exact PPO importance ratio correction under lag=0 & lag=1
     (with behavior_temp=0.5 and behavior_eps > 0).
"""
from __future__ import annotations

import copy
import os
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

from spire.distributions import legal_uniform_log_probs
from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab

from spire_coop.models.mp_packed import (
    forward_mp_student_packed,
    forward_team_critic_packed,
    precompute_critic_packed_meta,
    precompute_mp_packed_meta,
)
from spire_coop.models.mp_student import (
    CentralizedTeamCritic,
    MultiSeatConfig,
    MultiSeatSpireStudent,
    collate_mp_extras,
    collate_team_critic_extras,
)
from spire_coop.models.solo_student import SpireToE2EStudent, StudentConfig
from spire_coop.multiplayer.distill.rollout import build_mp_legal_mask, collect_mp_rollouts, compute_mp_gae
from spire_coop.multiplayer.env.env_adapter import SyntheticMpEnv
from spire_coop.multiplayer.rl.ppo import MpPPOConfig, compute_mp_ppo_losses, normalize_advantages_masked
from spire_coop.multiplayer.rl.ppo_pool import MpPPOEnvPool, MpPPOStepItem, sample_actions_logp_and_maxp
from spire_coop.multiplayer.rl.trainer import (
    _collate_ppo_microbatch_cpu,
    _compute_subsampled_ref_kl_monitor,
    _make_infer_snapshot_models,
    _make_ref_student,
    _pack_kl_and_vote_tensors,
    _sync_infer_snapshot_in_place,
    build_parser,
)


def _make_tiny_models(
    tok: Tokenizer, catalog: Catalog, *, enable_wait: bool = False
) -> tuple[MultiSeatSpireStudent, CentralizedTeamCritic]:
    torch.manual_seed(1234)
    scfg = StudentConfig(
        dim=64,
        n_layers=2,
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
    mp_cfg = MultiSeatConfig(use_wait_action=enable_wait)
    student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, mp_cfg)
    critic = CentralizedTeamCritic.from_student(
        student,
        tok.layout,
        catalog,
        freeze_backbone=True,
        unfreeze_top_k=1,
        use_value_norm=False,
        value_bins=51,
        value_vmin=-0.5,
        value_vmax=2.5,
        value_sigma=0.05,
    )
    return student, critic


def _make_synthetic_step_items(
    vocab: Vocab,
    tok: Tokenizer,
    student: MultiSeatSpireStudent,
    critic: CentralizedTeamCritic,
    *,
    n_episodes: int = 4,
    policy_temp: float = 0.5,
    behavior_eps: float = 0.025,
) -> list[MpPPOStepItem]:
    env = SyntheticMpEnv(vocab, max_steps=10, include_ooc_votes=True)
    rb = collect_mp_rollouts(
        env,
        student,
        tok,
        n_episodes=n_episodes,
        n_seats_choices=(1, 2, 3, 4),
        n_seats_probs=(0.25, 0.25, 0.25, 0.25),
        comm_on_prob=0.75,
        policy_temp=policy_temp,
        gamma=1.0,
        gae_lam=0.99,
        critic=critic,
        device="cpu",
        seed=20261210,
        enable_wait=False,
    )
    items: list[MpPPOStepItem] = []
    for idx, s in enumerate(rb.steps):
        na = int(s.seat_sample.n_actions)
        items.append(
            MpPPOStepItem(
                seat=int(s.seat),
                n_seats=int(s.n_seats),
                character=str(s.character),
                comm_on=bool(s.comm_on),
                is_ooc=bool(s.is_ooc),
                is_main_seat=bool(s.is_main_seat),
                is_replaced=bool(s.is_replaced),
                aux_type=str(s.aux_type),
                seat_sample=s.seat_sample,
                seat_extras=s.seat_extras,
                team_sample=s.team_sample,
                team_priv_opts=list(s.team_priv_opts),
                n_actions=na,
                has_wait=False,
                action=int(s.action),
                n_legal=int(s.n_legal),
                logp_old=float(s.logp_old),
                value_old=float(s.value_old),
                mp_exclusive_decision=bool(s.mp_exclusive_decision),
                mp_exclusive_action_mask=np.asarray(s.mp_exclusive_action_mask[:na], dtype=np.bool_),
                is_vote_explore=bool(s.is_vote_explore),
                behavior_temp=float(policy_temp),
                behavior_eps=float(behavior_eps if (idx % 2 == 0) else 0.0),
                beh_max_prob=0.5,
                frame_kind=1,
                combat_id=(-1 if s.is_ooc else 0),
                step_in_ep=int(s.step_in_ep),
                seat_role_types=tuple(1 for _ in range(int(s.n_seats))),
                seat_role_eps=tuple(0.0 for _ in range(int(s.n_seats))),
                waiting_abs_seats=tuple(False for _ in range(int(s.n_seats))),
                reward=float(s.reward),
                advantage=float(s.advantage),
                ret=float(s.ret),
                win=float(s.win),
                win_mask=bool(s.win_mask),
                gen_update=0,
            )
        )
    return items


def test_cli_defaults_all_off() -> None:
    ap = build_parser()
    args = ap.parse_args([])
    assert args.async_rollout is False
    assert args.skip_ref_when_kl_zero is False
    assert args.ref_monitor_every == 0
    assert args.ref_monitor_samples == 512
    assert args.defer_critic_batch_size == 0
    assert args.min_batch_workers == 0
    assert abs(float(args.batch_wait_ms) - 2.0) < 1e-9
    assert args.compile_rollout is False
    assert args.sort_microbatches_by_len is False
    assert args.sync_free is False
    assert args.bf16_rollout_infer is False
    assert args.pin_extras is False
    assert args.learn_len_bucket_pad == 0
    assert args.critic_share_actor_trunk is False


def test_deferred_critic_math_equivalence(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> None:
    student, critic = _make_tiny_models(tok, catalog)
    critic.eval()
    items = _make_synthetic_step_items(vocab, tok, student, critic, n_episodes=6)
    assert len(items) >= 16

    inline_vals = []
    with torch.inference_mode():
        for lo in range(0, len(items), 4):
            sub = items[lo : lo + 4]
            tb = tok.collate([it.team_sample for it in sub])
            ce = collate_team_critic_extras(
                [it.n_seats for it in sub],
                [it.team_priv_opts for it in sub],
                tok.layout,
                device="cpu",
                acting_seats=[it.seat for it in sub],
                seat_role_types_list=[it.seat_role_types for it in sub],
                seat_role_eps_list=[it.seat_role_eps for it in sub],
                waiting_seats_list=[it.waiting_abs_seats for it in sub],
            )
            co = forward_team_critic_packed(critic, tb, ce, bf16=False)
            inline_vals.append(co.value.float().numpy())
    v_inline = np.concatenate(inline_vals, axis=0)

    fake_pool = object.__new__(MpPPOEnvPool)
    fake_pool.student_tok = tok
    fake_pool.stats = {"critic_infer_s": 0.0, "deferred_critic_batches": 0}
    v_defer = fake_pool._eval_critic_queries_chunked(
        critic,
        [it.team_sample for it in items],
        [it.team_priv_opts for it in items],
        [it.n_seats for it in items],
        [it.seat for it in items],
        [it.seat_role_types for it in items],
        [it.seat_role_eps for it in items],
        [it.waiting_abs_seats for it in items],
        batch_size=16,
        device="cpu",
        bf16=False,
        use_packed=True,
    )
    assert float(np.max(np.abs(v_inline - v_defer))) < 1e-5

    seats = np.asarray([it.seat for it in items], dtype=np.int64)
    rewards = np.asarray([it.reward for it in items], dtype=np.float32)
    cids = np.asarray([it.combat_id for it in items], dtype=np.int64)
    adv_in, ret_in = compute_mp_gae(
        seats, rewards, v_inline, terminated=False, gamma=1.0, lam=0.99, bootstrap_value=0.123,
        gae_mode="macro_micro", combat_ids=cids, n_seats=4,
    )
    adv_df, ret_df = compute_mp_gae(
        seats, rewards, v_defer, terminated=False, gamma=1.0, lam=0.99, bootstrap_value=0.123,
        gae_mode="macro_micro", combat_ids=cids, n_seats=4,
    )
    assert float(np.max(np.abs(adv_in - adv_df))) < 1e-5
    assert float(np.max(np.abs(ret_in - ret_df))) < 1e-5


def test_skip_ref_zero_grad_and_subsampled_monitor(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> None:
    student, critic = _make_tiny_models(tok, catalog)
    ref_student = _make_ref_student(student, device=torch.device("cpu"), bf16=False)
    with torch.no_grad():
        for p in student.parameters():
            if p.is_floating_point():
                p.add_(0.03 * torch.randn_like(p))
    items = _make_synthetic_step_items(vocab, tok, student, critic, n_episodes=5)
    sub = items[:12]

    seat_batch = tok.collate([it.seat_sample for it in sub])
    max_sh = int(seat_batch["act_mask"].shape[1])
    mp_ex = collate_mp_extras([it.seat_extras for it in sub], tok.layout, max_sh, device="cpu", force_wait_slot=False)
    legal_m = build_mp_legal_mask([it.seat_sample for it in sub], [it.n_actions for it in sub], max_sh, device="cpu")
    kl_act_m, kl_step_m, vote_step_m, behav_temp_t, behav_eps_t = _pack_kl_and_vote_tensors(
        sub, max_sh, False, torch.device("cpu"), False
    )
    with torch.inference_mode():
        rz, _, _ = forward_mp_student_packed(ref_student, seat_batch, mp_ex, bf16=False)
        sub_eff = legal_m & kl_act_m & kl_step_m.unsqueeze(-1)
        r_sub_m = rz.float().masked_fill(~sub_eff, float("-inf"))
        r_sub_safe = torch.where(
            torch.isfinite(r_sub_m).any(dim=-1, keepdim=True),
            r_sub_m,
            torch.where(sub_eff, torch.zeros_like(r_sub_m), torch.full_like(r_sub_m, float("-inf"))),
        )
        r_probs = torch.where(sub_eff, torch.softmax(r_sub_safe, dim=-1), torch.zeros_like(r_sub_safe))
    for i, it in enumerate(sub):
        it.ref_probs = r_probs[i, : it.n_actions].numpy().astype(np.float32)

    ppo_cfg = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.15, kl_mp_actions_beta=0.05, ent_coef=0.0, ent_coef_vote=0.0)

    def _run_grad(pass_ref: bool) -> tuple[dict[str, torch.Tensor], float]:
        student.zero_grad(set_to_none=True)
        a_raw, _, _ = forward_mp_student_packed(student, seat_batch, mp_ex, bf16=False)
        a_logits = a_raw.float().masked_fill(~legal_m, float("-inf"))
        pol_m = torch.tensor([(not it.is_replaced) and it.n_legal > 1 for it in sub], dtype=torch.bool)
        z_b = a_logits.detach() / behav_temp_t.unsqueeze(-1)
        lp_all = legal_uniform_log_probs(torch.where(legal_m, z_b, torch.full_like(z_b, float("-inf"))), behav_eps_t)
        acts = torch.tensor([it.action for it in sub], dtype=torch.long)
        lp_old = lp_all[torch.arange(len(sub)), acts]
        out = compute_mp_ppo_losses(
            a_logits,
            torch.zeros(len(sub)),
            torch.zeros(len(sub)),
            actions=acts,
            logp_old=lp_old,
            advantages=torch.linspace(-1.0, 1.0, len(sub)),
            returns=torch.zeros(len(sub)),
            values_old=torch.zeros(len(sub)),
            win_target=torch.zeros(len(sub)),
            win_mask=torch.zeros(len(sub), dtype=torch.bool),
            pol_mask=pol_m,
            val_mask=torch.zeros(len(sub), dtype=torch.bool),
            n_replaced=0,
            cfg=ppo_cfg,
            ref_probs=(r_probs if pass_ref else None),
            kl_action_mask=kl_act_m,
            kl_step_mask=kl_step_m,
            vote_step_mask=vote_step_m,
            kl_beta_override=0.0,
            kl_mp_actions_beta_override=0.0,
            behavior_temp=behav_temp_t,
            behavior_eps=behav_eps_t,
        )
        out.actor_loss.backward()
        grads = {k: p.grad.detach().clone() for k, p in student.named_parameters() if p.grad is not None}
        return grads, float(out.kl_init_loss.item())

    g_with, kl0_full = _run_grad(True)
    g_skip, kl0_skip = _run_grad(False)
    assert set(g_with.keys()) == set(g_skip.keys())
    max_gdiff = max(float((g_with[k] - g_skip[k]).abs().max().item()) for k in g_with)
    assert max_gdiff == 0.0
    assert kl0_skip == 0.0 and kl0_full > 0.0

    with torch.inference_mode():
        a_raw, _, _ = forward_mp_student_packed(student, seat_batch, mp_ex, bf16=False)
        a_logits = a_raw.float().masked_fill(~legal_m, float("-inf"))
        z_b = a_logits / behav_temp_t.unsqueeze(-1)
        lp_all = legal_uniform_log_probs(torch.where(legal_m, z_b, torch.full_like(z_b, float("-inf"))), behav_eps_t)
        for i, it in enumerate(sub):
            it.logp_old = float(lp_all[i, it.action].item())
    kl0_mon, _ = _compute_subsampled_ref_kl_monitor(
        student,
        ref_student,
        sub,
        tok,
        max_samples=100,
        enable_wait=False,
        device=torch.device("cpu"),
        bf16=False,
        use_packed=True,
        kl_solo_active=True,
        kl_mp_active=True,
        ppo_loss_cfg=ppo_cfg,
        rng=np.random.default_rng(7),
    )
    assert abs(kl0_mon - kl0_full) < 1e-5


def test_sort_microbatches_grad_equivalence(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> None:
    student, critic = _make_tiny_models(tok, catalog)
    items = _make_synthetic_step_items(vocab, tok, student, critic, n_episodes=6)
    mb = items[:12]
    seat_b_all = tok.collate([it.seat_sample for it in mb])
    max_sh_all = int(seat_b_all["act_mask"].shape[1])
    mp_ex_all = collate_mp_extras([it.seat_extras for it in mb], tok.layout, max_sh_all, device="cpu", force_wait_slot=False)
    leg_all = build_mp_legal_mask([it.seat_sample for it in mb], [it.n_actions for it in mb], max_sh_all, device="cpu")
    _, _, _, bt_all, be_all = _pack_kl_and_vote_tensors(mb, max_sh_all, False, torch.device("cpu"), False)
    with torch.inference_mode():
        z0, _, _ = forward_mp_student_packed(student, seat_b_all, mp_ex_all, bf16=False)
        zm = z0.float().masked_fill(~leg_all, float("-inf"))
        lp = legal_uniform_log_probs(zm / bt_all.unsqueeze(-1), be_all)
        for i, it in enumerate(mb):
            it.logp_old = float(lp[i, it.action].item())

    pol_all = np.asarray([(not it.is_replaced) and it.n_legal > 1 for it in mb], dtype=np.bool_)
    w_all = np.ones(len(mb), dtype=np.float32)
    adv_norm = normalize_advantages_masked(np.asarray([it.advantage for it in mb], dtype=np.float32), pol_all)
    ppo_cfg = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.0, kl_mp_actions_beta=0.0, ent_coef=0.0, ent_coef_vote=0.0)

    def _accum_grads(order: np.ndarray) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        student.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        pol_w_tot = float(w_all[pol_all].sum())
        val_w_tot = float(w_all.sum())
        for lo in range(0, len(order), 4):
            idx = order[lo : lo + 4]
            pkg = _collate_ppo_microbatch_cpu(
                [mb[int(i)] for i in idx],
                adv_norm[idx],
                pol_all[idx],
                w_all[idx],
                0,
                tok,
                False,
                False,
                False,
                need_ref_mp=False,
            )
            a_raw, _, _ = forward_mp_student_packed(student, pkg["seat_batch"], pkg["mp_ex"], bf16=False)
            a_logits = a_raw.float().masked_fill(~pkg["legal_m"], float("-inf"))
            c_out = forward_team_critic_packed(critic, pkg["team_batch"], pkg["crit_ex"], bf16=False)
            out = compute_mp_ppo_losses(
                a_logits,
                c_out.value,
                c_out.pwin_logit,
                actions=pkg["actions"],
                logp_old=pkg["logp_old"],
                advantages=pkg["advantages"],
                returns=pkg["returns"],
                values_old=pkg["values_old"],
                win_target=pkg["win_target"],
                win_mask=pkg["win_mask"],
                pol_mask=pkg["pol_mask"],
                val_mask=torch.ones(pkg["B_m"], dtype=torch.bool),
                n_replaced=0,
                cfg=ppo_cfg,
                kl_action_mask=pkg["kl_act_m"],
                kl_step_mask=pkg["kl_step_m"],
                vote_step_mask=pkg["vote_step_m"],
                kl_beta_override=0.0,
                kl_mp_actions_beta_override=0.0,
                behavior_temp=pkg["behav_temp_t"],
                behavior_eps=pkg["behav_eps_t"],
                sample_weights=pkg["sample_weights_t"],
                critic_value_logits=c_out.value_logits,
                hl_gauss_edges=critic.val_edges,
                hl_gauss_vmin=critic.value_vmin,
                hl_gauss_vmax=critic.value_vmax,
                hl_gauss_sigma=critic.value_sigma,
            )
            if pkg["n_pol_cpu"] > 0 and pol_w_tot > 0.0:
                (out.actor_loss * (float(pkg["pol_w_sum_cpu"]) / pol_w_tot)).backward()
            (out.critic_loss * (float(pkg["val_w_sum_cpu"]) / val_w_tot)).backward()
        ag = {k: p.grad.detach().clone() for k, p in student.named_parameters() if p.grad is not None}
        cg = {k: p.grad.detach().clone() for k, p in critic.named_parameters() if p.grad is not None}
        return ag, cg

    unsorted_ord = np.arange(len(mb))
    lens = np.asarray([int(it.seat_sample.counts[0]) + int(it.team_sample.counts[0]) for it in mb])
    sorted_ord = np.argsort(lens, kind="stable")

    ag_u, cg_u = _accum_grads(unsorted_ord)
    ag_s, cg_s = _accum_grads(sorted_ord)
    assert max(float((ag_u[k] - ag_s[k]).abs().max().item()) for k in ag_u) < 1e-5
    assert max(float((cg_u[k] - cg_s[k]).abs().max().item()) for k in cg_u) < 1e-5


def test_async_snapshot_and_exact_lag1_ratio(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> None:
    student, critic = _make_tiny_models(tok, catalog)
    actor_infer, critic_infer = _make_infer_snapshot_models(student, critic, device=torch.device("cpu"), bf16=False)

    ptrs_before = {k: v.data_ptr() for k, v in actor_infer.state_dict().items()}
    _sync_infer_snapshot_in_place(actor_infer, student)
    ptrs_after = {k: v.data_ptr() for k, v in actor_infer.state_dict().items()}
    assert ptrs_before == ptrs_after

    items = _make_synthetic_step_items(vocab, tok, actor_infer, critic_infer, n_episodes=4, policy_temp=0.5, behavior_eps=0.025)
    sub = items[:12]
    sb = tok.collate([it.seat_sample for it in sub])
    max_sh = int(sb["act_mask"].shape[1])
    mp_ex = collate_mp_extras([it.seat_extras for it in sub], tok.layout, max_sh, device="cpu", force_wait_slot=False)
    leg = build_mp_legal_mask([it.seat_sample for it in sub], [it.n_actions for it in sub], max_sh, device="cpu")
    _, _, _, bt, be = _pack_kl_and_vote_tensors(sub, max_sh, False, torch.device("cpu"), False)

    torch.manual_seed(99)
    with torch.inference_mode():
        z0, _, _ = forward_mp_student_packed(actor_infer, sb, mp_ex, bf16=False)
        z0_m = z0.float().masked_fill(~leg, float("-inf"))
        acts, logp_old, _ = sample_actions_logp_and_maxp(z0_m, temp=bt, eps=be)

    ppo_cfg = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.0, ent_coef=0.0, ent_coef_vote=0.0)
    with torch.inference_mode():
        z_cur0, _, _ = forward_mp_student_packed(student, sb, mp_ex, bf16=False)
        z_cur0_m = z_cur0.float().masked_fill(~leg, float("-inf"))
    pol_m = leg.sum(dim=-1) > 1
    out0 = compute_mp_ppo_losses(
        z_cur0_m, torch.zeros(len(sub)), torch.zeros(len(sub)),
        actions=acts, logp_old=logp_old, advantages=torch.ones(len(sub)),
        returns=torch.zeros(len(sub)), values_old=torch.zeros(len(sub)),
        win_target=torch.zeros(len(sub)), win_mask=torch.zeros(len(sub), dtype=torch.bool),
        pol_mask=pol_m, val_mask=torch.zeros(len(sub), dtype=torch.bool), n_replaced=0,
        cfg=ppo_cfg, kl_beta_override=0.0, kl_mp_actions_beta_override=0.0,
        behavior_temp=bt, behavior_eps=be,
    )
    assert float(out0.approx_kl.item()) < 1e-6

    with torch.no_grad():
        for p in student.parameters():
            if p.is_floating_point():
                p.add_(0.02 * torch.randn_like(p))
    with torch.inference_mode():
        z0_again, _, _ = forward_mp_student_packed(actor_infer, sb, mp_ex, bf16=False)
        z1, _, _ = forward_mp_student_packed(student, sb, mp_ex, bf16=False)
    assert float((z0_again[leg] - z0[leg]).abs().max().item()) == 0.0

    z1_m = z1.float().masked_fill(~leg, float("-inf"))
    logp_new_ref = legal_uniform_log_probs(z1_m / bt.unsqueeze(-1), be)[torch.arange(len(sub)), acts]
    expected_log_ratio = torch.where(pol_m, (logp_new_ref - logp_old).clamp(-20.0, 20.0), torch.zeros_like(logp_old))
    expected_ratio = torch.exp(expected_log_ratio)
    expected_akl = ((((expected_ratio - 1.0) - expected_log_ratio) * pol_m.float()).sum() / pol_m.float().sum()).clamp_min(0.0)

    out1 = compute_mp_ppo_losses(
        z1_m, torch.zeros(len(sub)), torch.zeros(len(sub)),
        actions=acts, logp_old=logp_old, advantages=torch.ones(len(sub)),
        returns=torch.zeros(len(sub)), values_old=torch.zeros(len(sub)),
        win_target=torch.zeros(len(sub)), win_mask=torch.zeros(len(sub), dtype=torch.bool),
        pol_mask=pol_m, val_mask=torch.zeros(len(sub), dtype=torch.bool), n_replaced=0,
        cfg=ppo_cfg, kl_beta_override=0.0, kl_mp_actions_beta_override=0.0,
        behavior_temp=bt, behavior_eps=be,
    )
    assert abs(float(out1.approx_kl.item()) - float(expected_akl.item())) < 1e-6
    assert float(out1.approx_kl.item()) > 0.0


def test_sync_free_actor_critic_grads_and_dynamo(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> None:
    student, critic = _make_tiny_models(tok, catalog)
    torch.manual_seed(77)
    with torch.no_grad():
        for p in student.mp_parameters():
            p.normal_(0.0, 0.05)
        for p in critic.head_parameters():
            p.normal_(0.0, 0.05)

    items = _make_synthetic_step_items(vocab, tok, student, critic, n_episodes=6)
    sub = items[:12]
    sb = tok.collate([it.seat_sample for it in sub])
    tb = tok.collate([it.team_sample for it in sub])
    max_sh = int(sb["act_mask"].shape[1])
    mp_ex = collate_mp_extras([it.seat_extras for it in sub], tok.layout, max_sh, device="cpu", force_wait_slot=False)
    cr_ex = collate_team_critic_extras(
        [it.n_seats for it in sub],
        [it.team_priv_opts for it in sub],
        tok.layout,
        device="cpu",
        acting_seats=[it.seat for it in sub],
        seat_role_types_list=[it.seat_role_types for it in sub],
        seat_role_eps_list=[it.seat_role_eps for it in sub],
        waiting_seats_list=[it.waiting_abs_seats for it in sub],
    )
    a_meta = precompute_mp_packed_meta(
        [it.seat_sample for it in sub], mp_ex, int(sb["tok_mask"].shape[1]), max_sh,
        g_in_combat_slot=int(student.base._g_in_combat), promote_powers=True, bucket_pad_mult=64,
    )
    c_meta = precompute_critic_packed_meta(
        [it.team_sample for it in sub], cr_ex, int(tb["tok_mask"].shape[1]), int(tb["act_mask"].shape[1]),
        g_in_combat_slot=int(critic.encoder._g_in_combat), promote_powers=True, bucket_pad_mult=64,
    )

    student.train()
    student.zero_grad(set_to_none=True)
    z_ref, _, _ = forward_mp_student_packed(student, sb, mp_ex, bf16=False)
    fin = torch.isfinite(z_ref)
    z_ref[fin].pow(2).mean().backward()
    g_a_ref = {k: p.grad.detach().clone() for k, p in student.named_parameters() if p.grad is not None}

    student.zero_grad(set_to_none=True)
    z_sf, _, _ = forward_mp_student_packed(student, sb, mp_ex, meta=a_meta, bf16=False, sync_free=True)
    assert torch.equal(fin, torch.isfinite(z_sf))
    z_sf[fin].pow(2).mean().backward()
    g_a_sf = {k: p.grad.detach().clone() for k, p in student.named_parameters() if p.grad is not None}

    assert float((z_ref[fin] - z_sf[fin]).abs().max().item()) < 1e-5
    assert max(float((g_a_ref[k] - g_a_sf[k]).abs().max().item()) for k in g_a_ref) < 1e-5

    critic.train()
    critic.zero_grad(set_to_none=True)
    c_ref = forward_team_critic_packed(critic, tb, cr_ex, bf16=False)
    (c_ref.value.pow(2).mean() + c_ref.pwin_logit.pow(2).mean()).backward()
    g_c_ref = {k: p.grad.detach().clone() for k, p in critic.named_parameters() if p.grad is not None}

    critic.zero_grad(set_to_none=True)
    c_sf = forward_team_critic_packed(critic, tb, cr_ex, meta=c_meta, bf16=False, sync_free=True)
    (c_sf.value.pow(2).mean() + c_sf.pwin_logit.pow(2).mean()).backward()
    g_c_sf = {k: p.grad.detach().clone() for k, p in critic.named_parameters() if p.grad is not None}

    assert float((c_ref.value - c_sf.value).abs().max().item()) < 1e-5
    assert float((c_ref.value_logits - c_sf.value_logits).abs().max().item()) < 1e-5
    assert float((c_ref.pwin_logit - c_sf.pwin_logit).abs().max().item()) < 1e-5
    assert max(float((g_c_ref[k] - g_c_sf[k]).abs().max().item()) for k in g_c_ref) < 1e-5

    critic_unfr = copy.deepcopy(critic)
    critic_unfr.configure_backbone_freezing(freeze_backbone=False)
    with torch.inference_mode():
        cu_ref = forward_team_critic_packed(critic_unfr, tb, cr_ex, bf16=False)
        cu_sf = forward_team_critic_packed(critic_unfr, tb, cr_ex, meta=c_meta, bf16=False, sync_free=True)
    assert float((cu_ref.value - cu_sf.value).abs().max().item()) < 1e-5

    student.eval()
    critic.eval()
    exp_a = torch._dynamo.explain(lambda b, ex, m: forward_mp_student_packed(student, b, ex, meta=m, bf16=False, sync_free=True))(sb, mp_ex, a_meta)
    exp_c = torch._dynamo.explain(lambda b, ex, m: forward_team_critic_packed(critic, b, ex, meta=m, bf16=False, sync_free=True))(tb, cr_ex, c_meta)
    assert exp_a.graph_break_count == 0
    assert exp_c.graph_break_count == 0


def test_sync_free_ppo_loss_equivalence(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> None:
    student, critic = _make_tiny_models(tok, catalog)
    ref_student = _make_ref_student(student, device=torch.device("cpu"), bf16=False)
    with torch.no_grad():
        for p in student.parameters():
            if p.is_floating_point():
                p.add_(0.02 * torch.randn_like(p))
    items = _make_synthetic_step_items(vocab, tok, student, critic, n_episodes=5)
    sub = items[:12]
    sb = tok.collate([it.seat_sample for it in sub])
    tb = tok.collate([it.team_sample for it in sub])
    max_sh = int(sb["act_mask"].shape[1])
    mp_ex = collate_mp_extras([it.seat_extras for it in sub], tok.layout, max_sh, device="cpu", force_wait_slot=False)
    cr_ex = collate_team_critic_extras([it.n_seats for it in sub], [it.team_priv_opts for it in sub], tok.layout, device="cpu")
    leg = build_mp_legal_mask([it.seat_sample for it in sub], [it.n_actions for it in sub], max_sh, device="cpu")
    kl_act_m, kl_step_m, vote_step_m, bt, be = _pack_kl_and_vote_tensors(sub, max_sh, False, torch.device("cpu"), False)
    with torch.inference_mode():
        rz, _, _ = forward_mp_student_packed(ref_student, sb, mp_ex, bf16=False)
        rz_m = rz.float().masked_fill(~leg, float("-inf"))
        z0, _, _ = forward_mp_student_packed(student, sb, mp_ex, bf16=False)
        z0_m = z0.float().masked_fill(~leg, float("-inf"))
        lp_all = legal_uniform_log_probs(z0_m / bt.unsqueeze(-1), be)
    acts = torch.tensor([it.action for it in sub], dtype=torch.long)
    lp_old = lp_all[torch.arange(len(sub)), acts]
    pol_m = torch.tensor([(not it.is_replaced) and it.n_legal > 1 for it in sub], dtype=torch.bool)
    val_m = torch.ones(len(sub), dtype=torch.bool)
    sw = torch.linspace(1.0, 5.0, len(sub))
    adv = torch.linspace(-1.0, 1.0, len(sub))
    ret = torch.linspace(-0.2, 1.5, len(sub))
    wt = torch.tensor([1.0 if (i % 2 == 0) else 0.0 for i in range(len(sub))])
    wm = torch.tensor([(i % 3 == 0) for i in range(len(sub))], dtype=torch.bool)
    ppo_cfg = MpPPOConfig(clip_eps=0.1, kl_init_beta=0.15, kl_mp_actions_beta=0.05, ent_coef=0.01, ent_coef_vote=0.03)

    def _run_loss(sf: bool):
        student.zero_grad(set_to_none=True)
        critic.zero_grad(set_to_none=True)
        a_raw, _, _ = forward_mp_student_packed(student, sb, mp_ex, bf16=False)
        a_logits = a_raw.float().masked_fill(~leg, float("-inf"))
        c_out = forward_team_critic_packed(critic, tb, cr_ex, bf16=False)
        out = compute_mp_ppo_losses(
            a_logits, c_out.value, c_out.pwin_logit,
            actions=acts, logp_old=lp_old, advantages=adv, returns=ret,
            values_old=torch.zeros(len(sub)), win_target=wt, win_mask=wm,
            pol_mask=pol_m, val_mask=val_m, n_replaced=0, cfg=ppo_cfg,
            ref_logits=rz_m, kl_action_mask=kl_act_m, kl_step_mask=kl_step_m,
            vote_step_mask=vote_step_m, behavior_temp=bt, behavior_eps=be,
            sample_weights=sw, critic_value_logits=c_out.value_logits,
            hl_gauss_edges=critic.val_edges, hl_gauss_vmin=critic.value_vmin,
            hl_gauss_vmax=critic.value_vmax, hl_gauss_sigma=critic.value_sigma,
            sync_free=sf, n_pol_cpu=int(pol_m.sum().item()), n_val_cpu=len(sub), has_eps_cpu=True,
        )
        out.actor_loss.backward()
        out.critic_loss.backward()
        ag = {k: p.grad.detach().clone() for k, p in student.named_parameters() if p.grad is not None}
        cg = {k: p.grad.detach().clone() for k, p in critic.named_parameters() if p.grad is not None}
        return out, ag, cg

    o_ref, ag_ref, cg_ref = _run_loss(False)
    o_sf, ag_sf, cg_sf = _run_loss(True)
    for k in ("actor_loss", "critic_loss", "pg_loss", "vf_loss", "win_bce_loss", "entropy", "approx_kl", "clipfrac", "kl_init_loss", "kl_mp_loss"):
        assert abs(float(getattr(o_ref, k).item()) - float(getattr(o_sf, k).item())) < 1e-6
    assert max(float((ag_ref[k] - ag_sf[k]).abs().max().item()) for k in ag_ref) < 1e-5
    assert max(float((cg_ref[k] - cg_sf[k]).abs().max().item()) for k in cg_ref) < 1e-5


def test_critic_share_actor_trunk_grad_isolation(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> None:
    student, critic = _make_tiny_models(tok, catalog)
    items = _make_synthetic_step_items(vocab, tok, student, critic, n_episodes=4)
    sub = items[:8]
    sb = tok.collate([it.seat_sample for it in sub])
    max_sh = int(sb["act_mask"].shape[1])
    mp_ex = collate_mp_extras([it.seat_extras for it in sub], tok.layout, max_sh, device="cpu", force_wait_slot=False)
    cr_ex = collate_team_critic_extras([it.n_seats for it in sub], [it.team_priv_opts for it in sub], tok.layout, device="cpu")
    a_meta = precompute_mp_packed_meta(
        [it.seat_sample for it in sub], mp_ex, int(sb["tok_mask"].shape[1]), max_sh,
        g_in_combat_slot=int(student.base._g_in_combat), promote_powers=True,
    )

    student.train()
    critic.train()
    student.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    n_frozen = len(student.base.blocks) - int(critic.unfreeze_top_k)
    _z, _lp, _ic, shared_pack = forward_mp_student_packed(
        student, sb, mp_ex, meta=a_meta, bf16=False, sync_free=True, return_hidden_after_layer=n_frozen
    )
    assert not shared_pack["x_bottom"].requires_grad
    c_out = forward_team_critic_packed(critic, sb, cr_ex, bf16=False, sync_free=True, shared_trunk_pack=shared_pack)
    (c_out.value.pow(2).mean() + c_out.pwin_logit.pow(2).mean()).backward()
    assert all(p.grad is None for p in student.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in critic.parameters())
