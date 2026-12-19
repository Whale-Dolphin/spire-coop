#!/usr/bin/env python3
"""Unit & End-to-End CPU Verification Suite for Multiplayer Training Pipeline (0 CU, single-threaded).

Covers all verification items:
  1. 1-seat bit-exact equivalence between `MultiSeatSpireStudent` (zero-init new params)
     and solo `SpireToE2EStudent` across fast path, full multi-seat path, and real SpireHost frames.
  2. Multi-seat step-1 non-zero gradient flow on ALL newly added parameters + strict CTDE
     isolation between `CentralizedTeamCritic` and decentralized Actor.
  3. Exact M1 masking: replaced steps, vote decisions, `WAIT`, and teammate-targeted cards/potions
     produce identically `0.0` gradient / loss contribution.
  4. Exact M2 masking & Team GAE: replaced steps produce `0.0` actor gradient while updating
     centralized critic & propagating rewards via GAE; `WAIT` anti-deadlock & 75/25 comm sampling.
  5. M1 End-to-End CPU smoke (30 updates): loss decreases, agreement increases, 0 NaN/Inf.
  6. M2 End-to-End CPU smoke (30 updates): critic value loss decreases, replaced mask works, 0 NaN/Inf.
  7. Real C# SpireHost 1-seat bit-exact & 2-seat multiplayer wire-frame compatibility check.
"""
from __future__ import annotations

from spire_coop.config import default_vocab_path
import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Strictly single-threaded & offline (Mac safety constraints)
os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["DOTNET_TC_QuickJit"] = "0"
os.environ["DOTNET_GCConserveMemory"] = "9"
os.environ["DOTNET_EnableDiagnostics"] = "0"
os.environ["DOTNET_PROCESSOR_COUNT"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

from spire.host import HostConfig, HostProcess
from spire.schema import G, Kind, Table, Verb
from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab

from spire_coop.multiplayer.env.env_adapter import (
    AUX_CURRENT,
    AUX_EPS_RANDOM,
    AuxScheduleConfig,
    CHARS,
    MultiplayerEnvAdapter,
    SpireHostMpEnvFallback,
    SyntheticMpEnv,
    WAIT_ACTION,
    detect_mp_exclusive,
    try_import_mp_env,
)
from spire_coop.multiplayer.distill.loss import compute_mp_mopd_loss
from spire_coop.multiplayer.rl.ppo import (
    MpPPOConfig,
    compute_mp_ppo_losses,
    map_step_actions_to_batch_cols,
)
from spire_coop.multiplayer.distill.rollout import collect_mp_rollouts, compute_per_seat_gae
from spire_coop.models.mp_student import (
    COMM_MODE_OFF,
    COMM_MODE_ON,
    COMM_MODE_SOLO,
    CentralizedTeamCritic,
    CommPrivateOption,
    MultiSeatConfig,
    MultiSeatSpireStudent,
    SingleSeatExtras,
    collate_mp_extras,
    collate_team_critic_extras,
    compute_rel_seat_id,
)
from spire_coop.models.solo_student import (
    SpireToE2EStudent,
    StudentConfig,
    make_student_tokenizer_config,
)
from spire_coop.multiplayer.distill.trainer import M1TrainConfig, SyntheticTeacherBank, apply_teacher_seat_cond, run_m1_training
from spire_coop.multiplayer.rl.trainer import run_m2_training

VOCAB_DIR = default_vocab_path().parent
HOST_CMD = Path(os.environ.get("SPIRE_HOST_CMD", ""))


def _load_shared():
    vocab = Vocab.load(str(VOCAB_DIR / "vocab.json"))
    catalog = Catalog.load(str(VOCAB_DIR / "catalog.json"), vocab)
    tok = Tokenizer(vocab, make_student_tokenizer_config())
    return vocab, catalog, tok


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


def _assert_bit_exact(a: torch.Tensor, b: torch.Tensor, label: str) -> float:
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    finite_a = torch.isfinite(a)
    finite_b = torch.isfinite(b)
    assert torch.equal(finite_a, finite_b), f"{label}: finiteness mask differs"
    max_diff = float((a[finite_a] - b[finite_b]).abs().max().item()) if bool(finite_a.any()) else 0.0
    bit_eq = torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
    assert max_diff == 0.0 and bit_eq, f"{label}: not bit-exact! max_diff={max_diff}, bit_eq={bit_eq}"
    return max_diff


# --------------------------------------------------------------------------- Test 1: 1-Seat Bit-Exact Equivalence


def test_1seat_bit_exact_equivalence(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    torch.manual_seed(101)
    # Test with full front-end modules enabled (clean_mech + structured_obs + public_inputs_v2)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=True)).eval()
    mp_net = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig()).eval()

    # Verify EVERY newly added multi-seat parameter is strictly 0.0 at init
    mp_params = mp_net.mp_parameters()
    assert len(mp_params) >= 10, f"Expected >=10 new mp param tensors, got {len(mp_params)}"
    for p in mp_params:
        assert float(p.abs().max().item()) == 0.0, f"Non-zero newly added parameter at init: max={p.abs().max().item()}"

    # Collect 1-seat frames (combat + OOC)
    env = SyntheticMpEnv(vocab, max_steps=10, include_ooc_votes=False)
    cid = int(vocab["character"].index["IRONCLAD"])
    obs = env.reset(seed=777, characters=(cid,))
    samples = []
    seat_masks = []
    for _ in range(6):
        samples.append(tok.encode(obs.team_frame))
        seat_masks.append(obs.seat_action_mask.copy())
        legal = np.flatnonzero(obs.seat_action_mask)
        obs, _, term, trunc, _ = env.step(int(legal[0]))
        if term or trunc or obs is None:
            break

    batch = tok.collate(samples)
    max_sh = int(batch["act_mask"].shape[1])

    with torch.no_grad():
        ref = base.forward(batch)
        # Path A: mp_extras=None
        out_none = mp_net.forward(batch, None)
        # Path B: explicit 1-seat mp_extras (fast path)
        ex_fast = collate_mp_extras(
            [SingleSeatExtras(acting_seat=0, n_seats=1, comm_mode=COMM_MODE_SOLO) for _ in samples],
            tok.layout,
            max_sh,
            force_wait_slot=False,
        )
        out_fast = mp_net.forward(batch, ex_fast)
        # Path C: explicit 1-seat mp_extras with seat_action_mask=all-True -> FORCES full `_encode_trunk_input_mp` path!
        ex_full = collate_mp_extras(
            [
                SingleSeatExtras(
                    acting_seat=0,
                    n_seats=1,
                    comm_mode=COMM_MODE_SOLO,
                    seat_action_mask=m,
                )
                for m in seat_masks
            ],
            tok.layout,
            max_sh,
            force_wait_slot=False,
        )
        assert not mp_net._is_solo_fast_path(batch, ex_full), "Expected Path C to exercise full MP forward!"
        out_full = mp_net.forward(batch, ex_full)

    for tag, out in (("extras=None", out_none), ("1seat_fast", out_fast), ("1seat_full_mp_path", out_full)):
        _assert_bit_exact(ref.logits, out.logits, f"{tag}.logits")
        _assert_bit_exact(ref.logp, out.logp, f"{tag}.logp")
        _assert_bit_exact(ref.v_combat, out.v_combat, f"{tag}.v_combat")
        _assert_bit_exact(ref.v_run, out.v_run, f"{tag}.v_run")
        _assert_bit_exact(ref.value, out.value, f"{tag}.value")

    return {
        "pass": True,
        "n_frames": len(samples),
        "n_new_mp_param_tensors": len(mp_params),
        "n_new_mp_params": sum(p.numel() for p in mp_params),
        "max_abs_diff_all_paths": 0.0,
        "bit_exact": True,
    }


# --------------------------------------------------------------------------- Test 2: Gradient Flow & CTDE Isolation


def test_multiseat_grad_flow_and_ctde_isolation(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    torch.manual_seed(202)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    mp_net = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig()).train()
    critic = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=False)).eval()

    # Verify cyclic relative seat mapping
    assert compute_rel_seat_id(2, 2, 4) == 1  # self
    assert compute_rel_seat_id(3, 2, 4) == 2  # ally 1
    assert compute_rel_seat_id(0, 2, 4) == 3  # ally 2
    assert compute_rel_seat_id(1, 2, 4) == 4  # ally 3
    assert compute_rel_seat_id(-1, 2, 4) == 0  # enemy/none

    from spire.proto import parse_frame
    from spire.schema import (
        CALC_N_COLS,
        CreatureKind,
        FORECAST_N_COLS,
        MsgType,
        OptionKind,
        PUB_V2_N_COLS,
        Result,
        STRUCT_REF_N_COLS,
        ViewMode,
        Zone,
    )
    from spire.synth import FrameBuilder

    def _attach_empty_trailers(fb: FrameBuilder) -> None:
        fb.forecast = np.zeros((0, FORECAST_N_COLS), dtype=np.int64)
        fb.calc = tuple(np.zeros((0, nc), dtype=np.int64) for nc in CALC_N_COLS)
        fb.struct_refs = np.zeros((0, STRUCT_REF_N_COLS), dtype=np.int64)
        fb.pub_v2 = tuple(np.zeros((0, nc), dtype=np.int64) for nc in PUB_V2_N_COLS)

    env = SyntheticMpEnv(vocab, max_steps=12)
    chars = tuple(int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT", "DEFECT"))
    obs = env.reset(seed=333, characters=chars)
    samp_combat = tok.encode(obs.team_frame)

    # Frame 2: REST screen with MEND option (exercises mend_tgt_proj & mend_act_emb)
    mend_id = int(vocab["rest_option"].index["MEND"])
    fb_rest = FrameBuilder(msg_type=MsgType.OBS)
    fb_rest.vocab_hash = int(vocab.hash)
    fb_rest.glob[G.KIND] = int(Kind.REST)
    fb_rest.glob[G.N_SEATS] = 3
    fb_rest.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
    fb_rest.glob[G.ACTING_SEAT] = 0
    fb_rest.glob[G.ASCENSION] = 10
    fb_rest.glob[G.ACT_ID] = 1
    fb_rest.glob[G.TOTAL_FLOOR] = 6
    for s_i in range(3):
        cr = fb_rest.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=s_i, pos=s_i, model_id=chars[s_i], hp=40, max_hp=70, alive=1)
        fb_rest.add(Table.SEATS, seat=s_i, character_id=chars[s_i], creature_row=cr, private_visible=1, alive=1, hp=40, max_hp=70)
    o_mend = fb_rest.add(Table.OPTIONS, kind=int(OptionKind.REST_OPTION), seat=0, pos=0, key_id=mend_id, flags=0)
    fb_rest.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_mend, tgt_row=-1, aux=1)
    fb_rest.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_mend, tgt_row=-1, aux=2)
    _attach_empty_trailers(fb_rest)
    f_rest = parse_frame(fb_rest.build(hashes=False), verify_hashes=False)
    samp_rest = tok.encode(f_rest)

    # Frame 3: TREASURE screen with VOTE_SEAT bits 7..10 set (exercises opt_vote_proj)
    fb_vote = FrameBuilder(msg_type=MsgType.OBS)
    fb_vote.vocab_hash = int(vocab.hash)
    fb_vote.glob[G.KIND] = int(Kind.TREASURE)
    fb_vote.glob[G.N_SEATS] = 3
    fb_vote.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
    fb_vote.glob[G.ACTING_SEAT] = 0
    fb_vote.glob[G.ASCENSION] = 10
    fb_vote.glob[G.ACT_ID] = 1
    fb_vote.glob[G.TOTAL_FLOOR] = 9
    for s_i in range(3):
        cr = fb_vote.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=s_i, pos=s_i, model_id=chars[s_i], hp=50, max_hp=70, alive=1)
        fb_vote.add(Table.SEATS, seat=s_i, character_id=chars[s_i], creature_row=cr, private_visible=1, alive=1, hp=50, max_hp=70)
    o_v0 = fb_vote.add(Table.OPTIONS, kind=int(OptionKind.TREASURE_RELIC), seat=0, pos=0, flags=(1 << 8))
    o_v1 = fb_vote.add(Table.OPTIONS, kind=int(OptionKind.TREASURE_RELIC), seat=0, pos=1, flags=(1 << 9))
    fb_vote.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_v0, tgt_row=-1)
    fb_vote.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_v1, tgt_row=-1)
    _attach_empty_trailers(fb_vote)
    f_vote = parse_frame(fb_vote.build(hashes=False), verify_hashes=False)
    samp_vote = tok.encode(f_vote)

    # Frame 4: COMBAT frame with real Vuln card (BASH) in ally hand + Attack in self hand + enemy (exercises coop layers & wait_synergy_proj)
    bash_id = int(vocab["card"].index["BASH"])
    strike_id = int(vocab["card"].index["STRIKE_IRONCLAD"])
    fb_coop = FrameBuilder(msg_type=MsgType.OBS)
    fb_coop.vocab_hash = int(vocab.hash)
    fb_coop.glob[G.KIND] = int(Kind.COMBAT)
    fb_coop.glob[G.IN_COMBAT] = 1
    fb_coop.glob[G.N_SEATS] = 3
    fb_coop.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
    fb_coop.glob[G.ACTING_SEAT] = 0
    fb_coop.glob[G.ASCENSION] = 10
    fb_coop.glob[G.ACT_ID] = 1
    fb_coop.glob[G.TOTAL_FLOOR] = 4
    fb_coop.glob[G.PLAYERS_ALIVE] = 3
    for s_i in range(3):
        cr = fb_coop.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=s_i, pos=s_i, model_id=chars[s_i], hp=60, max_hp=70, alive=1)
        fb_coop.add(Table.SEATS, seat=s_i, character_id=chars[s_i], creature_row=cr, private_visible=1, alive=1, hp=60, max_hp=70, energy=3, max_energy=3, ready_to_end_turn=0)
    e_row = fb_coop.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=1, hp=140, max_hp=140, alive=1, hittable=1)
    c_self = fb_coop.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=strike_id, energy_cost=1, hand_flags=1)
    fb_coop.add(Table.CARDS, zone=int(Zone.HAND), seat=1, pos=0, count=1, card_id=bash_id, energy_cost=2, hand_flags=1)
    fb_coop.add(Table.CARDS, zone=int(Zone.DECK), seat=1, pos=0, count=2, card_id=bash_id, energy_cost=2)
    fb_coop.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c_self, tgt_row=e_row)
    fb_coop.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    fb_coop.add(Table.MAP_NODES, row=0, col=0)
    _attach_empty_trailers(fb_coop)
    samp_coop = tok.encode(parse_frame(fb_coop.build(hashes=False), verify_hashes=False))

    batch_all = tok.collate([samp_combat, samp_rest, samp_vote, samp_coop])
    max_sh_all = int(batch_all["act_mask"].shape[1])

    # Build rich multi-seat extras covering ALL new zero-init MP layers (comm_options, wait state/streak, MEND, vote bits, tgt role, coop layers)
    priv_opts = [
        CommPrivateOption(seat=1, screen_kind=int(Kind.CARD_REWARD), option_kind=0, entity_cat="card", entity_vocab_id=2, amount=1),
        CommPrivateOption(seat=2, screen_kind=int(Kind.SHOP), option_kind=4, entity_cat="relic", entity_vocab_id=2, price=150),
    ]
    ex_all = collate_mp_extras(
        [
            SingleSeatExtras(
                acting_seat=0,
                n_seats=3,
                comm_mode=COMM_MODE_ON,
                seat_action_mask=obs.seat_action_mask,
                wait_legal=True,
                comm_options=priv_opts,
                waiting_rel_seats=(False, True, False),
                wait_streak=3,
                max_wait_streak=64,
            ),
            SingleSeatExtras(
                acting_seat=0,
                n_seats=3,
                comm_mode=COMM_MODE_ON,
                seat_action_mask=np.ones(2, dtype=np.bool_),
                wait_legal=False,
                comm_options=priv_opts,
            ),
            SingleSeatExtras(
                acting_seat=0,
                n_seats=3,
                comm_mode=COMM_MODE_ON,
                seat_action_mask=np.ones(2, dtype=np.bool_),
                wait_legal=False,
                comm_options=[],
            ),
            SingleSeatExtras(
                acting_seat=0,
                n_seats=3,
                comm_mode=COMM_MODE_ON,
                seat_action_mask=np.ones(2, dtype=np.bool_),
                wait_legal=True,
                comm_options=[],
                waiting_rel_seats=(False, False, False),
                wait_streak=1,
                max_wait_streak=64,
            ),
        ],
        tok.layout,
        max_sh_all,
        force_wait_slot=True,
    )

    out = mp_net.forward(batch_all, ex_all)
    assert out.logits.shape == (4, max_sh_all + 1), f"Expected WAIT slot shape (4, {max_sh_all + 1}), got {out.logits.shape}"
    legal = torch.isfinite(out.logits)
    # Use a non-uniform loss over all legal actions (including WAIT!) so all logit pathways get gradient
    weights = torch.arange(1, out.logits.shape[1] + 1, dtype=torch.float32).unsqueeze(0)
    loss = (torch.where(legal, out.logits * weights, torch.zeros_like(out.logits))).sum()
    loss.backward()

    batch = tok.collate([samp_combat])
    max_sh = int(batch["act_mask"].shape[1])

    zero_grad_names = []
    checked_mp = []
    base_ids = {id(p) for p in mp_net.base.parameters()}
    for name, p in mp_net.named_parameters():
        if id(p) in base_ids:
            continue
        checked_mp.append(name)
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad/missing grad for {name}"
        if float(p.grad.abs().max().item()) == 0.0:
            zero_grad_names.append(name)
    assert not zero_grad_names, f"Dead-zero saddle point on new MP params: {zero_grad_names}"

    # Verify strict CTDE isolation when comm_on=False:
    # changing privileged all-seats private options changes Critic output while leaving Actor logits bit-exact!
    mp_net.eval()
    ex_off_a = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=3, comm_mode=COMM_MODE_OFF, seat_action_mask=obs.seat_action_mask, wait_legal=True, comm_options=priv_opts)],
        tok.layout,
        max_sh,
        force_wait_slot=True,
    )
    ex_off_b = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=3, comm_mode=COMM_MODE_OFF, seat_action_mask=obs.seat_action_mask, wait_legal=True, comm_options=[])],
        tok.layout,
        max_sh,
        force_wait_slot=True,
    )
    # ValueModule heads are zero-init by default in ppo.e2e.net; seed non-zero head weights
    # so we test real information flow from privileged team private options into Critic output.
    with torch.no_grad():
        torch.nn.init.normal_(critic.encoder.value.v_combat.weight, std=0.1)
        torch.nn.init.normal_(critic.encoder.value.v_run.weight, std=0.1)
    crit_a = collate_team_critic_extras([3], [priv_opts], tok.layout)
    crit_b = collate_team_critic_extras([3], [[]], tok.layout)
    with torch.no_grad():
        la = mp_net.policy(batch, ex_off_a)
        lb = mp_net.policy(batch, ex_off_b)
        va = critic.forward(batch, crit_a).value
        vb = critic.forward(batch, crit_b).value
    _assert_bit_exact(la, lb, "CTDE_comm_off_actor_isolation")
    critic_delta = float((va - vb).abs().max().item())
    assert critic_delta > 0.0, "Centralized critic should respond to privileged team private options"

    return {
        "pass": True,
        "checked_new_mp_params": len(checked_mp),
        "all_nonzero_finite_step1_grad": True,
        "ctde_actor_diff_on_priv_change": 0.0,
        "ctde_critic_delta_on_priv_change": round(critic_delta, 6),
    }


# --------------------------------------------------------------------------- Test 3: M1 Masking Exactness


def test_m1_masking_exactness(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    torch.manual_seed(303)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    mp_net = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig()).eval()
    env = SyntheticMpEnv(vocab, max_steps=16, include_ooc_votes=True)
    teacher_fn = SyntheticTeacherBank()

    # Collect rollouts with high eps-random so we have normal, replaced, teammate-target, WAIT, and vote steps
    rb = collect_mp_rollouts(
        env,
        mp_net,
        tok,
        n_episodes=6,
        n_seats_choices=(2, 3),
        aux_cfg=AuxScheduleConfig(p_current=0.2, p_eps_random=0.5, p_suboptimal=0.3, p_old_ckpt=0.0, eps_choices=(0.5,)),
        teacher_fn=teacher_fn,
        seed=404,
    )
    steps = rb.steps
    has_rep = any(s.is_replaced for s in steps)
    has_excl_dec = any(s.mp_exclusive_decision for s in steps)
    has_excl_act = any(
        (not s.is_replaced) and (not s.mp_exclusive_decision) and bool(s.mp_exclusive_action_mask.any())
        for s in steps
    )
    assert has_rep and has_excl_dec and has_excl_act, (
        f"Need all mask types: rep={has_rep}, excl_dec={has_excl_dec}, excl_act={has_excl_act}"
    )

    seat_batch = tok.collate([s.seat_sample for s in steps])
    max_sh = int(seat_batch["act_mask"].shape[1])
    mp_ex = collate_mp_extras([s.seat_extras for s in steps], tok.layout, max_sh, force_wait_slot=True)

    # 3A: Direct logit gradient check on WAIT & teammate-targeted actions + replaced & vote steps
    with torch.no_grad():
        logits_base = mp_net.policy(seat_batch, mp_ex)
    logits_var = logits_base.detach().clone().requires_grad_(True)
    out1 = compute_mp_mopd_loss(logits_var, steps, max_sh, has_wait_slot=True)
    out1.loss.backward()
    grad = logits_var.grad
    assert grad is not None and torch.isfinite(grad).all()

    # Verify exact 0.0 gradient on:
    # (i) WAIT column (index max_sh) for ALL rows
    wait_grad_max = float(grad[:, max_sh].abs().max().item())
    assert wait_grad_max == 0.0, f"WAIT action received non-zero M1 grad: {wait_grad_max}"

    # (ii) Every replaced step & every mp_exclusive_decision step
    rep_grad_max = 0.0
    vote_grad_max = 0.0
    ally_tgt_grad_max = 0.0
    normal_grad_max = 0.0
    for i, s in enumerate(steps):
        if s.is_replaced:
            rep_grad_max = max(rep_grad_max, float(grad[i].abs().max().item()))
        elif s.mp_exclusive_decision:
            vote_grad_max = max(vote_grad_max, float(grad[i].abs().max().item()))
        else:
            n_sh = int(s.seat_sample.n_actions)
            excl_sh = s.mp_exclusive_action_mask[:n_sh]
            for a in range(n_sh):
                g_abs = float(grad[i, a].abs().item())
                if excl_sh[a]:
                    ally_tgt_grad_max = max(ally_tgt_grad_max, g_abs)
                elif s.seat_extras.seat_action_mask is not None and s.seat_extras.seat_action_mask[a]:
                    normal_grad_max = max(normal_grad_max, g_abs)

    assert rep_grad_max == 0.0, f"Replaced steps got non-zero M1 grad: {rep_grad_max}"
    assert vote_grad_max == 0.0, f"Vote steps got non-zero M1 grad: {vote_grad_max}"
    assert ally_tgt_grad_max == 0.0, f"Teammate-targeted actions got non-zero M1 grad: {ally_tgt_grad_max}"
    assert normal_grad_max > 0.0, "Normal comparable actions must receive non-zero M1 grad"

    # 3B: Mutating teacher_logits on replaced/vote steps leaves loss bit-exact unchanged
    import copy
    steps_mut = copy.deepcopy(steps)
    for s in steps_mut:
        if s.is_replaced or s.mp_exclusive_decision:
            if s.teacher_logits is not None:
                s.teacher_logits = np.full_like(s.teacher_logits, 99.0)
    out2 = compute_mp_mopd_loss(logits_base.detach(), steps_mut, max_sh, has_wait_slot=True)
    assert float((out1.loss - out2.loss).abs().item()) == 0.0

    return {
        "pass": True,
        "wait_grad_max": wait_grad_max,
        "replaced_grad_max": rep_grad_max,
        "vote_grad_max": vote_grad_max,
        "teammate_target_grad_max": ally_tgt_grad_max,
        "normal_action_grad_max": round(normal_grad_max, 6),
    }


# --------------------------------------------------------------------------- Test 4: M2 Masking, Team GAE, Anti-Deadlock, 75/25 Comm


def test_m2_mask_gae_deadlock_comm(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    # 4A-1: Hand-calculated 2-seat MAPPO per-seat GAE (terminated=True, incl. replaced step t=1)
    #   steps:    t=0     t=1(rep)  t=2     t=3     t=4(term)
    #   seats:     0       1         0       1       0
    #   rewards:  0.1     0.2       0.3     0.4     1.0
    #   values:   0.5     0.6       0.7     0.8     0.9
    #   gamma=0.9, lam=0.8 (gamma*lam = 0.72)
    #
    #   Seat 0 (indices [0, 2, 4]):
    #     R0 = r0+r1 = 0.3,  R1 = r2+r3 = 0.7,  R2 = r4 = 1.0 (terminal)
    #     d2 = 1.0 - 0.9 = 0.1                      => A[4] = 0.1,      G[4] = 1.0
    #     d1 = 0.7 + 0.9*0.9 - 0.7 = 0.81           => A[2] = 0.81 + 0.72*0.1 = 0.882, G[2] = 1.582
    #     d0 = 0.3 + 0.9*0.7 - 0.5 = 0.43           => A[0] = 0.43 + 0.72*0.882 = 1.06504, G[0] = 1.56504
    #
    #   Seat 1 (indices [1, 3]; t=1 is replaced and stays in value chain!):
    #     R0 = r1+r2 = 0.5,  R1 = r3+r4 = 1.4 (terminal!)
    #     d1 = 1.4 - 0.8 = 0.6                      => A[3] = 0.6,      G[3] = 1.4
    #     d0 = 0.5 + 0.9*0.8 - 0.6 = 0.62           => A[1] = 0.62 + 0.72*0.6 = 1.052, G[1] = 1.652
    seats_toy = np.array([0, 1, 0, 1, 0], dtype=np.int64)
    rewards_toy = np.array([0.1, 0.2, 0.3, 0.4, 1.0], dtype=np.float32)
    values_toy = np.array([0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float32)
    adv_toy, ret_toy = compute_per_seat_gae(
        seats_toy, rewards_toy, values_toy, terminated=True, gamma=0.9, lam=0.8
    )
    expected_adv = np.array([1.06504, 1.052, 0.882, 0.6, 0.1], dtype=np.float32)
    expected_ret = np.array([1.56504, 1.652, 1.582, 1.4, 1.0], dtype=np.float32)
    assert np.allclose(adv_toy, expected_adv, atol=1e-5), f"adv mismatch: {adv_toy} vs {expected_adv}"
    assert np.allclose(ret_toy, expected_ret, atol=1e-5), f"ret mismatch: {ret_toy} vs {expected_ret}"

    # 4A-2: Hand-calculated truncated (non-terminal) bootstrap_value=0.4 check
    #   Seat 0: d2 = 1.0 + 0.9*0.4 - 0.9 = 0.46 => A[4]=0.46, A[2]=0.81+0.72*0.46=1.1412, A[0]=0.43+0.72*1.1412=1.251664
    #   Seat 1: d1 = 1.4 + 0.9*0.4 - 0.8 = 0.96 => A[3]=0.96, A[1]=0.62+0.72*0.96=1.3112
    adv_tr, ret_tr = compute_per_seat_gae(
        seats_toy, rewards_toy, values_toy, terminated=False, gamma=0.9, lam=0.8, bootstrap_value=0.4
    )
    exp_adv_tr = np.array([1.251664, 1.3112, 1.1412, 0.96, 0.46], dtype=np.float32)
    assert np.allclose(adv_tr, exp_adv_tr, atol=1e-5), f"trunc adv mismatch: {adv_tr} vs {exp_adv_tr}"
    assert np.allclose(ret_tr, exp_adv_tr + values_toy, atol=1e-5)

    # 4A-3: Verify reward on a replaced step (t=1, seat 1) accumulates into seat 0's preceding step (t=0)
    r_no = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    r_yes = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    s_2 = np.array([0, 1, 0, 1], dtype=np.int64)
    v_2 = np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    adv_a, _ = compute_per_seat_gae(s_2, r_no, v_2, terminated=True, gamma=0.99, lam=0.95)
    adv_b, ret_b = compute_per_seat_gae(s_2, r_yes, v_2, terminated=True, gamma=0.99, lam=0.95)
    assert np.isclose(adv_b[0] - adv_a[0], 1.0, atol=1e-5), f"Expected +1.0 team reward accumulation on seat 0 t=0, got {adv_b[0]-adv_a[0]}"
    assert np.isclose(ret_b[1] - 0.1, 0.9, atol=1e-4) or ret_b[1] > 0.9, "Replaced step keeps valid critic target"

    # 4A-4: Teacher conditioning mode check (`override_sp` default vs `native`)
    env_tc = SyntheticMpEnv(vocab, max_steps=6)
    c_iron = int(vocab["character"].index["IRONCLAD"])
    c_sil = int(vocab["character"].index["SILENT"])
    obs_tc = env_tc.reset(seed=111, characters=(c_iron, c_sil))
    s_ov = tok.encode(obs_tc.team_frame)
    apply_teacher_seat_cond(s_ov, seat_cond_mode="override_sp", own_char_id=c_sil, n_seats=2)
    assert int(s_ov.cond[1]) == 1 and list(s_ov.cond[2:6].tolist()) == [c_sil, 0, 0, 0]
    s_nat = tok.encode(obs_tc.team_frame)
    orig_cond = s_nat.cond.copy()
    apply_teacher_seat_cond(s_nat, seat_cond_mode="native", own_char_id=c_sil, n_seats=2)
    assert np.array_equal(s_nat.cond, orig_cond) and int(s_nat.cond[1]) == 2

    # 4B: M2 replaced-step gradient isolation (0.0 on actor, >0 on centralized critic)
    torch.manual_seed(404)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    mp_net = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig()).train()
    critic = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=False)).train()
    env = SyntheticMpEnv(vocab, max_steps=12)
    rb = collect_mp_rollouts(
        env,
        mp_net,
        tok,
        n_episodes=4,
        n_seats_choices=(2, 3),
        aux_cfg=AuxScheduleConfig(p_current=0.0, p_eps_random=0.0, p_suboptimal=1.0, p_old_ckpt=0.0),
        critic=critic,
        seed=505,
    )
    steps = rb.steps
    rep_mask = np.asarray([s.is_replaced for s in steps], dtype=np.bool_)
    assert bool(rep_mask.any()) and bool((~rep_mask).any()), "Need both replaced and unreplaced steps"

    seat_batch = tok.collate([s.seat_sample for s in steps])
    team_batch = tok.collate([s.team_sample for s in steps])
    max_sh = int(seat_batch["act_mask"].shape[1])
    mp_ex = collate_mp_extras([s.seat_extras for s in steps], tok.layout, max_sh, force_wait_slot=True)
    crit_ex = collate_team_critic_extras([s.n_seats for s in steps], [s.team_priv_opts for s in steps], tok.layout)

    a_logits = mp_net.policy(seat_batch, mp_ex)
    a_logits.retain_grad()
    c_out = critic.forward(team_batch, crit_ex)
    c_out.value.retain_grad()

    act_cols = map_step_actions_to_batch_cols(steps, max_sh, has_wait_slot=True)
    pol_mask = (~rep_mask) & (np.asarray([s.n_legal for s in steps]) > 1)
    ppo_cfg = MpPPOConfig()

    l_out = compute_mp_ppo_losses(
        a_logits,
        c_out.value,
        c_out.pwin_logit,
        actions=torch.from_numpy(act_cols),
        logp_old=torch.tensor([s.logp_old for s in steps], dtype=torch.float32),
        advantages=torch.tensor([1.0 if not s.is_replaced else 50.0 for s in steps], dtype=torch.float32),
        returns=torch.tensor([s.ret + (2.0 if s.is_replaced else 0.0) for s in steps], dtype=torch.float32),
        values_old=torch.tensor([s.value_old for s in steps], dtype=torch.float32),
        win_target=torch.tensor([s.win for s in steps], dtype=torch.float32),
        win_mask=torch.tensor([s.win_mask for s in steps], dtype=torch.bool),
        pol_mask=torch.from_numpy(pol_mask),
        val_mask=torch.ones(len(steps), dtype=torch.bool),
        n_replaced=int(rep_mask.sum()),
        cfg=ppo_cfg,
    )
    l_out.actor_loss.backward()
    l_out.critic_loss.backward()

    assert a_logits.grad is not None and c_out.value.grad is not None
    rep_t = torch.from_numpy(rep_mask)
    actor_rep_grad_max = float(a_logits.grad[rep_t].abs().max().item())
    actor_unrep_grad_max = float(a_logits.grad[~rep_t].abs().max().item())
    critic_rep_grad_max = float(c_out.value.grad[rep_t].abs().max().item())
    assert actor_rep_grad_max == 0.0, f"Replaced steps leaked into Actor PG grad: {actor_rep_grad_max}"
    assert actor_unrep_grad_max > 0.0, "Unreplaced steps must produce Actor PG grad"
    assert critic_rep_grad_max > 0.0, "Replaced steps MUST produce Centralized Critic grad"

    # 4C: WAIT anti-deadlock check in 3-seat combat
    env3 = SyntheticMpEnv(vocab, max_steps=16)
    c3 = tuple(int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT", "DEFECT"))
    o0 = env3.reset(seed=606, characters=c3)
    assert o0.wait_legal is True  # seat 0 can wait (seats 1,2 not waiting)
    o1, _, _, _, i1 = env3.step(WAIT_ACTION)
    assert o1 is not None and i1["wait_applied"] is True and o1.wait_legal is True  # seat 1 can wait (seat 2 not waiting)
    o2, _, _, _, i2 = env3.step(WAIT_ACTION)
    assert o2 is not None and i2["wait_applied"] is True and o2.wait_legal is False  # seat 2 CANNOT wait (anti-deadlock!)

    # 4D: 75/25 comm_on sampling check over 400 episodes
    rng_c = np.random.default_rng(707)
    comm_draws = rng_c.random(400) < ppo_cfg.comm_on_prob
    comm_rate = float(comm_draws.mean())
    assert 0.68 <= comm_rate <= 0.82, f"comm_on rate {comm_rate} far from 0.75"

    return {
        "pass": True,
        "hand_gae_2seat_term_max_err": float(np.max(np.abs(adv_toy - expected_adv))),
        "hand_gae_2seat_trunc_max_err": float(np.max(np.abs(adv_tr - exp_adv_tr))),
        "teacher_cond_override_sp_and_native_ok": True,
        "actor_replaced_grad_max": actor_rep_grad_max,
        "actor_unreplaced_grad_max": round(actor_unrep_grad_max, 6),
        "critic_replaced_grad_max": round(critic_rep_grad_max, 6),
        "wait_anti_deadlock_verified": True,
        "comm_75_25_sample_rate": round(comm_rate, 4),
    }


# --------------------------------------------------------------------------- Test 5: M1 End-to-End CPU Smoke


def test_m1_end_to_end_cpu_smoke(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    torch.manual_seed(505)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig())
    env = SyntheticMpEnv(vocab, max_steps=16, include_ooc_votes=True)
    teacher_fn = SyntheticTeacherBank()

    cfg = M1TrainConfig(
        total_updates=30,
        episodes_per_update=4,
        minibatch_size=32,
        lr=2e-3,
        warmup_steps=3,
        policy_temp=0.5,
        comm_on_prob=0.75,
        n_seats_choices=(2, 3, 4),
        seed=20261207,
        device="cpu",
    )
    res = run_m1_training(student, tok, env, teacher_fn, cfg)
    assert res["loss_last"] < res["loss_first"], (
        f"M1 loss did not decrease: first={res['loss_first']:.4f}, last={res['loss_last']:.4f}"
    )
    assert res["total_valid_steps"] > 0
    assert res["total_replaced_masked"] > 0
    assert res["total_mp_excl_masked"] > 0
    for h in res["history"]:
        assert np.isfinite(h["loss"]) and np.isfinite(h["grad_norm"])

    summary = {k: v for k, v in res.items() if k != "history"}
    summary["pass"] = True
    return summary


# --------------------------------------------------------------------------- Test 6: M2 End-to-End CPU Smoke


def test_m2_end_to_end_cpu_smoke(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    torch.manual_seed(606)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig())
    critic = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=False))
    env = SyntheticMpEnv(vocab, max_steps=16, include_ooc_votes=True)

    # Scratch random-init CPU smoke: explicitly disable initial-policy KL anchor (kl_init_beta=0.0)
    # and use the original scratch-training hyperparams (clip_eps=0.2, mse, ent_coef=0.01);
    # anchoring a random-weight actor to itself with kl_init_beta=0.2 prevents it from escaping
    # random play (production M2 fine-tuning starts from pre-trained B2/M1 weights where beta=0.2 applies).
    cfg = MpPPOConfig(
        total_updates=30,
        episodes_per_update=4,
        ppo_epochs=2,
        minibatch_size=32,
        actor_lr=5e-4,
        critic_lr=3e-3,
        clip_eps=0.2,
        kl_init_beta=0.0,
        vf_loss_type="mse",
        ent_coef=0.01,
        target_kl=0.05,
        max_grad_norm=1.0,
        comm_on_prob=0.75,
        n_seats_choices=(2, 3, 4),
        snapshot_interval=10,
        seed=20261208,
        device="cpu",
    )
    res = run_m2_training(student, critic, tok, env, cfg)
    assert res["vf_loss_last"] < res["vf_loss_first"], (
        f"M2 critic vf_loss did not decrease: first={res['vf_loss_first']:.5f}, last={res['vf_loss_last']:.5f}"
    )
    assert res["total_replaced_steps"] > 0
    assert res["total_pol_steps"] < res["total_steps"]
    assert 0.50 <= res["comm_on_frac"] <= 0.95, f"Unexpected comm_on_frac={res['comm_on_frac']}"
    for h in res["history"]:
        assert np.isfinite(h["pg_loss"]) and np.isfinite(h["vf_loss"]) and np.isfinite(h["entropy"])

    summary = {k: v for k, v in res.items() if k != "history"}
    summary["pass"] = True
    return summary


# --------------------------------------------------------------------------- Test 7: Full 70M Scale 1-Seat Bit-Exact


def test_full_scale_70m_1seat_bit_exact(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    """Verify bit-exact 1-seat equivalence on the FULL production 70M `SpireToE2EStudent` (`dim=768, 6L`)."""
    torch.manual_seed(7070)
    full_cfg = StudentConfig()  # dim=768, n_layers=6, n_heads=12, ffn=2048, all modules True
    base = SpireToE2EStudent(tok.layout, catalog, full_cfg).eval()
    mp_net = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig()).eval()

    mp_params = mp_net.mp_parameters()
    assert all(float(p.abs().max().item()) == 0.0 for p in mp_params)

    env = SyntheticMpEnv(vocab, max_steps=6, include_ooc_votes=False)
    cid = int(vocab["character"].index["FOOL"])
    obs = env.reset(seed=999, characters=(cid,))
    samps = [tok.encode(obs.team_frame)]
    masks = [obs.seat_action_mask.copy()]
    obs2, _, _, _, _ = env.step(int(np.flatnonzero(obs.seat_action_mask)[0]))
    if obs2 is not None:
        samps.append(tok.encode(obs2.team_frame))
        masks.append(obs2.seat_action_mask.copy())

    batch = tok.collate(samps)
    max_sh = int(batch["act_mask"].shape[1])
    ex_full = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=1, comm_mode=COMM_MODE_SOLO, seat_action_mask=m) for m in masks],
        tok.layout,
        max_sh,
        force_wait_slot=False,
    )
    with torch.no_grad():
        ref = base.forward(batch)
        out_none = mp_net.forward(batch, None)
        out_full = mp_net.forward(batch, ex_full)

    _assert_bit_exact(ref.logits, out_none.logits, "70M_none.logits")
    _assert_bit_exact(ref.logits, out_full.logits, "70M_full.logits")
    _assert_bit_exact(ref.value, out_full.value, "70M_full.value")
    return {
        "pass": True,
        "base_params": base.n_params,
        "new_mp_params": sum(p.numel() for p in mp_params),
        "max_abs_diff": 0.0,
        "bit_exact": True,
    }


# --------------------------------------------------------------------------- Test 8: mp_env.MultiplayerEnv Integration (Synthetic Host) + P0 Extension-Type Regression


def test_mp_env_synthetic_host_and_ext_types(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    """Verify:
      (a) P0 regression: frames with real `Ent.STRUCT_REF (25)` & `Ent.PUB_RUN (26)` rows do NOT
          trigger `type_emb` IndexError on Actor OR Critic regardless of `full_modules=True/False`.
      (b) `MultiplayerEnvAdapter` integration with multiplayer A's `mp_env.MultiplayerEnv` backed
          by `SyntheticMpEnv` (pure Python mock Host; NOT real C# SpireHost).
    """
    from spire.proto import parse_frame
    from spire.schema import PUB_V2_N_COLS, STRUCT_REF_N_COLS
    from spire.synth import FrameBuilder

    mp_mod = try_import_mp_env()
    assert mp_mod is not None, "Expected mopd_sh/multiplayer/mp_env.py to be importable"

    # (a) P0 regression check with non-empty STRUCT_REF (25) & PUB_RUN (26) tables on 2-seat frame
    env_p0 = SyntheticMpEnv(vocab, max_steps=8)
    c2 = (int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"]))
    o_p0 = env_p0.reset(seed=919, characters=c2)
    # Rebuild frame with explicit STRUCT_REF (1 row) + PUB_RUN (1 row) so `types` contains 25 & 26!
    raw_f = o_p0.team_frame
    fb = FrameBuilder()
    fb.vocab_hash = int(vocab.hash)
    fb.glob[:] = raw_f.gvals
    for t in range(16):
        rows = raw_f.table(t)
        if len(rows) > 0 and t not in (int(Table.VARS), int(Table.POWERS), int(Table.INTENTS), int(Table.REFS)):
            fb.extend(t, rows)
    fb.forecast = raw_f.forecast if raw_f.forecast is not None else np.zeros((0, 17), np.int64)
    fb.calc = tuple(raw_f.calc_table(k) for k in range(3))
    sr = np.zeros((1, STRUCT_REF_N_COLS), dtype=np.int64)
    sr[0, 0] = int(Table.CARDS)
    sr[0, 1] = 0
    fb.struct_refs = sr
    pr = np.zeros((1, PUB_V2_N_COLS[0]), dtype=np.int64)
    fb.pub_v2 = (pr,) + tuple(np.zeros((0, nc), dtype=np.int64) for nc in PUB_V2_N_COLS[1:])
    ext_frame = parse_frame(fb.build(hashes=False), verify_hashes=False)
    ext_samp = tok.encode(ext_frame)
    max_ent_type = int(ext_samp.types.max())
    assert max_ent_type >= 25, f"Expected extension entity types >= 25 in P0 regression frame, got max={max_ent_type}"

    ext_batch = tok.collate([ext_samp])
    ext_msh = int(ext_batch["act_mask"].shape[1])
    ext_mp_ex = collate_mp_extras(
        [SingleSeatExtras(acting_seat=0, n_seats=2, comm_mode=COMM_MODE_ON, seat_action_mask=np.ones(ext_samp.n_actions, dtype=np.bool_), wait_legal=True)],
        tok.layout,
        ext_msh,
        force_wait_slot=True,
    )
    ext_c_ex = collate_team_critic_extras([2], [[]], tok.layout)

    for full_mod in (False, True):
        a_net = MultiSeatSpireStudent.from_solo_student(
            SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=full_mod)), tok.layout, MultiSeatConfig()
        ).eval()
        c_net = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=full_mod)).eval()
        with torch.no_grad():
            # Test both solo fast path AND multi-seat path on Actor, plus Critic
            o_solo = a_net.forward(ext_batch, None)
            o_mp = a_net.forward(ext_batch, ext_mp_ex)
            o_cr = c_net.forward(ext_batch, ext_c_ex)
        assert torch.isfinite(o_solo.value).all() and torch.isfinite(o_mp.value).all()
        assert torch.isfinite(o_cr.value).all() and torch.isfinite(o_cr.pwin_logit).all()

    # (b) Synthetic-host integration with multiplayer A's real `mp_env.MultiplayerEnv`
    class _SynHost:
        def __init__(self, v: Vocab) -> None:
            self._syn = SyntheticMpEnv(v, max_steps=16, include_ooc_votes=True)
            self._last_obs = None

        def reset_with(self, cmd):
            return self.reset(
                seed=cmd.seed,
                characters=cmd.characters,
                ascension=cmd.ascension,
                view_mode=cmd.view_mode,
                view_seat=cmd.view_seat,
                flags=cmd.flags,
            )

        def reset(self, *, seed=None, characters=(), ascension=10, view_mode=0, view_seat=-1, flags=15131):
            del view_mode, view_seat
            self._last_obs = self._syn.reset(seed=int(seed or 1), characters=characters, ascension=ascension, flags=flags)
            return self._last_obs.team_frame

        def step(self, action_index: int, step_id: int | None = None):
            del step_id
            assert self._last_obs is not None
            acts = self._last_obs.team_frame.table(Table.ACTIONS)
            owner_seat = int(acts[action_index, 1])  # ActionCol.SEAT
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

    host = _SynHost(vocab)
    mp_cfg = mp_mod.MpEnvConfig(enable_wait=True, comm_enabled=None, comm_open_prob=0.75)
    raw_mp_env = mp_mod.MultiplayerEnv(host, vocab, mp_cfg, rng_seed=808)
    adapter = MultiplayerEnvAdapter(raw_mp_env, vocab)

    torch.manual_seed(808)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False))
    student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig())
    critic = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=False))
    teacher_fn = SyntheticTeacherBank()

    m1_res = run_m1_training(
        student,
        tok,
        adapter,
        teacher_fn,
        M1TrainConfig(total_updates=4, episodes_per_update=2, minibatch_size=16, lr=1e-3, n_seats_choices=(2, 3), seed=808),
    )
    m2_res = run_m2_training(
        student,
        critic,
        tok,
        adapter,
        MpPPOConfig(total_updates=4, episodes_per_update=2, ppo_epochs=1, minibatch_size=16, actor_lr=3e-4, critic_lr=1e-3, n_seats_choices=(2, 3), seed=809),
    )
    assert m1_res["total_valid_steps"] >= 30, f"Too few M1 steps via mp_env: {m1_res['total_valid_steps']}"
    assert m2_res["total_steps"] >= 50, f"Too few M2 steps via mp_env: {m2_res['total_steps']}"
    return {
        "pass": True,
        "host_backend": "SyntheticMpEnv (not real C# SpireHost)",
        "p0_ext_max_ent_type_tested": max_ent_type,
        "p0_actor_and_critic_both_modes_ok": True,
        "mp_env_path": str(Path(mp_mod.__file__).resolve()),
        "m1_valid_steps": m1_res["total_valid_steps"],
        "m1_loss_last": round(m1_res["loss_last"], 5),
        "m2_steps": m2_res["total_steps"],
        "m2_vf_loss_last": round(m2_res["vf_loss_last"], 6),
    }


# --------------------------------------------------------------------------- Test 9 (Real C# Host): 1-Seat, 2-Seat, and 4-Seat >=2 Combats Check


def _percentile_stats(vals: list[int]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "max": int(arr.max()),
    }


def _count_effective_tokens(samp: Any) -> tuple[int, int]:
    """Return `(base_tokens, effective_tokens_incl_promoted_powers)` matching `SpireToE2EStudent`."""
    from spire.tokenize import Ent

    t_base = int(samp.n_tokens)
    k_cnt = int(samp.counts[1])
    if k_cnt <= 0:
        return t_base, t_base
    kid_types = samp.types[t_base : t_base + k_cnt]
    kid_owners = samp.rel[t_base : t_base + k_cnt, 0]
    n_pow = int(((kid_types == int(Ent.POWER)) & (kid_owners >= 0) & (kid_owners < t_base)).sum())
    return t_base, t_base + n_pow


def _choose_greedy_progress_action(
    ego_frame: Any,
    ego_logits: np.ndarray,
    seat_action_mask: np.ndarray,
    *,
    same_screen_streak: int,
) -> int:
    """Greedy selection from init-weight actor logits with lightweight loop/suicide guards.

    - In combat: picks highest-logit legal PLAY_CARD when available (avoids suiciding turn 1
      with unspent energy), else highest-logit legal SpireHost action.
    - Out of combat: picks highest-logit legal action, breaking potential init-weight
      SELECT_CARD / SHOP / REWARD toggle loops after a short streak.
    """
    from spire.schema import ActionCol

    n_sh = int(ego_frame.n_actions)
    legal = np.flatnonzero(seat_action_mask[:n_sh])
    assert len(legal) > 0, "No legal SpireHost actions on frame"
    acts = ego_frame.table(Table.ACTIONS)
    in_combat = bool(int(ego_frame.gvals[G.IN_COMBAT]))
    kind = int(ego_frame.gvals[G.KIND])

    def _argmax_among(cands: np.ndarray) -> int:
        z = ego_logits[cands]
        fin = np.isfinite(z)
        if bool(fin.any()):
            return int(cands[int(np.argmax(np.where(fin, z, -1e30)))])
        return int(cands[0])

    if in_combat:
        verbs = acts[legal, ActionCol.VERB]
        # If in a mid-combat CARD_SELECT prompt and stuck toggling, prefer CONFIRM/SKIP/CANCEL
        if kind == int(Kind.CARD_SELECT) and same_screen_streak >= 4:
            exits = legal[np.isin(verbs, [int(Verb.CONFIRM_SELECTION), int(Verb.SKIP), int(Verb.CANCEL)])]
            if len(exits) > 0:
                return _argmax_among(exits)
        # Prefer playing cards over passing turn 1 with unspent energy; among PLAY_CARD,
        # prefer enemy-targeted plays so random init weights don't stall blocking forever.
        plays = legal[verbs == int(Verb.PLAY_CARD)]
        if len(plays) > 0 and same_screen_streak < 25:
            from spire.schema import CreatureCol, CreatureKind

            creatures = ego_frame.table(Table.CREATURES)
            tgts = acts[plays, ActionCol.TGT_ROW]
            enemy_plays = [
                int(a)
                for a, tr in zip(plays.tolist(), tgts.tolist())
                if 0 <= tr < len(creatures) and int(creatures[tr, CreatureCol.KIND]) == int(CreatureKind.ENEMY)
            ]
            if enemy_plays:
                return _argmax_among(np.asarray(enemy_plays, dtype=np.int64))
            return _argmax_among(plays)
        # Avoid pointless DISCARD_POTION if END_TURN is available
        non_disc = legal[verbs != int(Verb.DISCARD_POTION)]
        return _argmax_among(non_disc if len(non_disc) > 0 else legal)

    # OOC loop-breaking guard for init-weight greedy
    if same_screen_streak >= 4:
        verbs = acts[legal, ActionCol.VERB]
        exits = legal[np.isin(verbs, [int(Verb.CONFIRM_SELECTION), int(Verb.PROCEED), int(Verb.SKIP), int(Verb.CANCEL)])]
        if len(exits) > 0:
            return _argmax_among(exits)
    return _argmax_among(legal)


import pytest


@pytest.mark.real_host
def test_real_spirehost_1_2_4_seats(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict:
    if not HOST_CMD.is_file():
        pytest.skip("Set SPIRE_HOST_CMD to run real SpireHost tests.")
    """Real C# SpireHost test across 1, 2, and 4 seats (single process, >=2 finished combats each).

    Verifies:
      - 1-seat bit-exact equivalence (`full_modules=True`) on real OOC + combat frames, plus
        full >=2-combat token stats (mean & p95) for G4 budgeting.
      - 2-seat and 4-seat via real `mp_env.MultiplayerEnv` + `MultiplayerEnvAdapter`, each
        finishing >=2 combats while running BOTH Actor (`ego_frame`) and Centralized Critic
        (`raw_frame`) on EVERY step (plus `full_modules=False` P0 regression checks).
      - Real combat `WAIT` execution AND >=1 anti-deadlock block (`wait_legal=False` & `-inf`
        WAIT logit on the last remaining active seat) for both 2-seat and 4-seat.
      - Reports combat frames, WAIT count, deadlock_blocks, and per-frame token mean/p95 for
        1-seat, 2-seat, and 4-seat.
    """
    if not HOST_CMD.exists():
        return {"pass": True, "skipped": f"Missing {HOST_CMD}"}
    mp_mod = try_import_mp_env()
    assert mp_mod is not None, "Expected mp_env.py to be importable for real-host test"

    torch.manual_seed(707)
    base_full = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=True)).eval()
    actor_full = MultiSeatSpireStudent.from_solo_student(base_full, tok.layout, MultiSeatConfig()).eval()
    critic_full = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=True)).eval()

    base_lite = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg(full_modules=False)).eval()
    actor_lite = MultiSeatSpireStudent.from_solo_student(base_lite, tok.layout, MultiSeatConfig()).eval()
    critic_lite = CentralizedTeamCritic(tok.layout, catalog, _tiny_cfg(full_modules=False)).eval()

    c_iron = int(vocab["character"].index["IRONCLAD"])
    c_sil = int(vocab["character"].index["SILENT"])
    c_def = int(vocab["character"].index["DEFECT"])
    c_fool = int(vocab["character"].index["FOOL"])

    configs = [
        ("1_seat", (c_iron,), [123456789, 123456791, 123456793], 2, 500),
        ("2_seats", (c_iron, c_sil), [987654321, 987654323, 987654325], 2, 900),
        ("4_seats", (c_iron, c_sil, c_def, c_fool), [246813579, 246813581, 246813583], 2, 1400),
    ]

    seat_reports: dict[str, Any] = {}
    t_all = time.perf_counter()

    for label, lineup, seed_pool, target_combats, max_total_steps in configs:
        t_cfg = time.perf_counter()
        n_seats = len(lineup)
        host = HostProcess(HostConfig(command=(str(HOST_CMD),)))
        raw_mp_env = mp_mod.MultiplayerEnv(
            host,
            vocab,
            mp_mod.MpEnvConfig(enable_wait=(n_seats > 1), comm_enabled=(n_seats > 1)),
            rng_seed=seed_pool[0] & 0xFFFF,
        )
        adapter = MultiplayerEnvAdapter(raw_mp_env, vocab)

        combats_finished = 0
        combats_won_total = 0
        total_steps = 0
        combat_frames = 0
        ooc_frames = 0
        wait_count = 0
        deadlock_blocks = 0
        bit_exact_checked = 0
        lite_p0_checked = 0
        max_ent_ego = 0
        max_ent_team = 0
        kinds_hist: dict[str, int] = {}

        ego_tok_base_all: list[int] = []
        ego_tok_eff_all: list[int] = []
        ego_tok_eff_combat: list[int] = []
        team_tok_base_all: list[int] = []
        team_tok_eff_all: list[int] = []
        team_tok_eff_combat: list[int] = []

        try:
            for ep_idx, seed_val in enumerate(seed_pool):
                if combats_finished >= target_combats and (n_seats == 1 or (wait_count > 0 and deadlock_blocks > 0)):
                    break
                if total_steps >= max_total_steps or (time.perf_counter() - t_cfg) > 180.0:
                    break

                obs = adapter.reset(seed=seed_val, characters=lineup, ascension=10, flags=15131)
                prev_in_combat = False
                prev_combats_won = int(obs.team_frame.gvals[G.COMBATS_WON])
                prev_screen_key: tuple[int, int, int] | None = None
                same_screen_streak = 0
                # Trigger a deliberate WAIT-to-deadlock chain once per combat (up to 2 times)
                armed_deadlock_chain = n_seats > 1
                in_deadlock_chain = False
                deadlock_chains_done = 0

                while obs is not None and total_steps < max_total_steps and (time.perf_counter() - t_cfg) <= 180.0:
                    assert obs.seat_frame is not None and obs.seat_frame_is_ego
                    f_ego = obs.seat_frame
                    f_team = obs.team_frame
                    in_combat = bool(int(f_team.gvals[G.IN_COMBAT]))
                    kind_i = int(f_team.gvals[G.KIND])
                    kind_name = Kind(kind_i).name
                    kinds_hist[kind_name] = kinds_hist.get(kind_name, 0) + 1

                    # Track combat completion via G.COMBATS_WON and in_combat transitions
                    cur_cw = int(f_team.gvals[G.COMBATS_WON])
                    if cur_cw > prev_combats_won:
                        delta_cw = cur_cw - prev_combats_won
                        combats_won_total += delta_cw
                        combats_finished += delta_cw
                        prev_combats_won = cur_cw
                        if n_seats > 1 and deadlock_chains_done < 2:
                            armed_deadlock_chain = True
                    elif prev_in_combat and not in_combat:
                        # Combat exited without COMBATS_WON increment (e.g. escape/non-standard)
                        combats_finished += 1
                    prev_in_combat = in_combat

                    if combats_finished >= target_combats and (n_seats == 1 or (wait_count > 0 and deadlock_blocks > 0)):
                        break

                    # Screen streak for loop guard
                    scr_key = (int(f_team.gvals[G.TOTAL_FLOOR]), kind_i, obs.acting_seat)
                    if scr_key == prev_screen_key:
                        same_screen_streak += 1
                    else:
                        same_screen_streak = 0
                        prev_screen_key = scr_key

                    # Encode ego_frame (Actor) and raw_frame (Centralized Critic)
                    ego_s = tok.encode(f_ego)
                    team_s = tok.encode(f_team)
                    max_ent_ego = max(max_ent_ego, int(ego_s.types.max()))
                    max_ent_team = max(max_ent_team, int(team_s.types.max()))

                    eb, ee = _count_effective_tokens(ego_s)
                    tb, te = _count_effective_tokens(team_s)
                    ego_tok_base_all.append(eb)
                    ego_tok_eff_all.append(ee)
                    team_tok_base_all.append(tb)
                    team_tok_eff_all.append(te)
                    if in_combat:
                        combat_frames += 1
                        ego_tok_eff_combat.append(ee)
                        team_tok_eff_combat.append(te)
                    else:
                        ooc_frames += 1

                    b_ego = tok.collate([ego_s])
                    b_team = tok.collate([team_s])
                    msh = int(b_ego["act_mask"].shape[1])
                    use_wait_slot = n_seats > 1
                    ex = collate_mp_extras(
                        [
                            SingleSeatExtras(
                                acting_seat=0,
                                n_seats=n_seats,
                                comm_mode=COMM_MODE_ON if n_seats > 1 else COMM_MODE_SOLO,
                                seat_action_mask=obs.seat_action_mask,
                                wait_legal=obs.wait_legal if use_wait_slot else None,
                                comm_options=obs.all_seats_private_options if n_seats > 1 else [],
                            )
                        ],
                        tok.layout,
                        msh,
                        force_wait_slot=use_wait_slot,
                    )
                    c_ex = collate_team_critic_extras([n_seats], [obs.all_seats_private_options], tok.layout)

                    # Run BOTH Actor (ego_frame) and Centralized Critic (raw_frame) on EVERY step!
                    with torch.no_grad():
                        out_f = actor_full.forward(b_ego, ex)
                        vc_f = critic_full.forward(b_team, c_ex)

                        # 1-seat bit-exact check on first 6 frames (covering both OOC & combat!)
                        if n_seats == 1 and (bit_exact_checked < 6 or (in_combat and bit_exact_checked < 10)):
                            ref_1 = base_full.forward(b_ego)
                            out_1_none = actor_full.forward(b_ego, None)
                            _assert_bit_exact(ref_1.logits, out_1_none.logits, f"real_1seat_s{total_steps}_none.logits")
                            _assert_bit_exact(ref_1.logits, out_f.logits, f"real_1seat_s{total_steps}_full.logits")
                            _assert_bit_exact(ref_1.value, out_f.value, f"real_1seat_s{total_steps}_full.value")
                            bit_exact_checked += 1

                        # P0 regression check with full_modules=False on first 15 OOC + first 15 combat frames
                        if lite_p0_checked < 30 and (lite_p0_checked < 15 or in_combat):
                            out_l = actor_lite.forward(b_ego, ex)
                            vc_l = critic_lite.forward(b_team, c_ex)
                            assert torch.isfinite(out_l.value).all() and torch.isfinite(vc_l.value).all()
                            lite_p0_checked += 1

                    assert torch.isfinite(out_f.value).all()
                    assert torch.isfinite(vc_f.value).all() and torch.isfinite(vc_f.pwin_logit).all()

                    legal_sh = np.flatnonzero(obs.seat_action_mask)
                    assert len(legal_sh) > 0
                    assert bool(torch.isfinite(out_f.logits[0, int(legal_sh[0])]))

                    # WAIT & anti-deadlock trigger logic in multi-seat combat (strictly Kind.COMBAT)
                    chosen_action: int
                    if n_seats > 1 and in_combat and kind_i == int(Kind.COMBAT):
                        if armed_deadlock_chain and obs.wait_legal:
                            in_deadlock_chain = True
                            armed_deadlock_chain = False
                        if in_deadlock_chain:
                            if obs.wait_legal:
                                # Assert WAIT logit is finite when legal, then execute WAIT
                                assert bool(torch.isfinite(out_f.logits[0, msh])), "WAIT logit must be finite when wait_legal=True"
                                chosen_action = WAIT_ACTION
                            else:
                                # Verify anti-deadlock genuinely blocked WAIT (teammates are waiting & WAIT logit is -inf)
                                cur_sobs = raw_mp_env.current_obs
                                assert cur_sobs is not None and any(cur_sobs.waiting_rel_seats), (
                                    "Expected >=1 waiting teammate when anti-deadlock blocks WAIT"
                                )
                                assert not bool(torch.isfinite(out_f.logits[0, msh])), (
                                    "WAIT logit MUST be -inf when anti-deadlock blocks WAIT!"
                                )
                                deadlock_blocks += 1
                                in_deadlock_chain = False
                                deadlock_chains_done += 1
                                chosen_action = _choose_greedy_progress_action(
                                    f_ego, out_f.logits[0, : int(f_ego.n_actions)].cpu().numpy(),
                                    obs.seat_action_mask, same_screen_streak=same_screen_streak,
                                )
                        else:
                            if not obs.wait_legal:
                                assert not bool(torch.isfinite(out_f.logits[0, msh]))
                            chosen_action = _choose_greedy_progress_action(
                                f_ego, out_f.logits[0, : int(f_ego.n_actions)].cpu().numpy(),
                                obs.seat_action_mask, same_screen_streak=same_screen_streak,
                            )
                    else:
                        if n_seats > 1 and not obs.wait_legal:
                            assert not bool(torch.isfinite(out_f.logits[0, msh]))
                        chosen_action = _choose_greedy_progress_action(
                            f_ego, out_f.logits[0, : int(f_ego.n_actions)].cpu().numpy(),
                            obs.seat_action_mask, same_screen_streak=same_screen_streak,
                        )

                    next_obs, _r, term, trunc, info = adapter.step(chosen_action)
                    if info.get("wait_applied", False):
                        wait_count += 1
                    else:
                        in_deadlock_chain = False
                    total_steps += 1

                    # Check terminal frame for final combat win
                    if (term or trunc or next_obs is None) and info.get("terminal_frame") is not None:
                        tf = info["terminal_frame"]
                        cw_end = int(tf.gvals[G.COMBATS_WON])
                        if cw_end > prev_combats_won:
                            combats_won_total += cw_end - prev_combats_won
                            combats_finished += cw_end - prev_combats_won
                    obs = next_obs
                    if term or trunc:
                        break
        finally:
            adapter.close()

        assert combats_finished >= target_combats, (
            f"[{label}] Only finished {combats_finished} combats (< {target_combats}); steps={total_steps}, kinds={kinds_hist}"
        )
        assert combat_frames > 0, f"[{label}] Saw 0 combat frames!"
        if n_seats > 1:
            assert wait_count >= (n_seats - 1), f"[{label}] Expected >= {n_seats - 1} WAITs, got {wait_count}"
            assert deadlock_blocks >= 1, f"[{label}] Anti-deadlock block never triggered!"

        seat_reports[label] = {
            "n_seats": n_seats,
            "wall_s": round(time.perf_counter() - t_cfg, 2),
            "combats_finished": combats_finished,
            "combats_won": combats_won_total,
            "total_steps": total_steps,
            "combat_frames": combat_frames,
            "ooc_frames": ooc_frames,
            "wait_count": wait_count,
            "deadlock_blocks": deadlock_blocks,
            "bit_exact_frames_checked": bit_exact_checked,
            "lite_p0_frames_checked": lite_p0_checked,
            "max_ent_type_ego": max_ent_ego,
            "max_ent_type_team": max_ent_team,
            "ego_tokens_base_all": _percentile_stats(ego_tok_base_all),
            "ego_tokens_eff_all": _percentile_stats(ego_tok_eff_all),
            "ego_tokens_eff_combat": _percentile_stats(ego_tok_eff_combat),
            "team_tokens_base_all": _percentile_stats(team_tok_base_all),
            "team_tokens_eff_all": _percentile_stats(team_tok_eff_all),
            "team_tokens_eff_combat": _percentile_stats(team_tok_eff_combat),
            "kinds_hist": kinds_hist,
        }

    return {
        "pass": True,
        "total_real_host_wall_s": round(time.perf_counter() - t_all, 2),
        **seat_reports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Multiplayer training pipeline verification suite")
    ap.add_argument("--with-real-host", action="store_true", help="Also run C# SpireHost 1-seat/2-seat test (needs dotnet)")
    ap.add_argument("--only-real-host", action="store_true", help="Run ONLY the C# SpireHost test")
    args = ap.parse_args()

    t0 = time.perf_counter()
    vocab, catalog, tok = _load_shared()
    results = {}

    tests = [
        ("test1_1seat_bit_exact", test_1seat_bit_exact_equivalence),
        ("test2_grad_flow_ctde", test_multiseat_grad_flow_and_ctde_isolation),
        ("test3_m1_masking", test_m1_masking_exactness),
        ("test4_m2_mask_gae_deadlock_comm", test_m2_mask_gae_deadlock_comm),
        ("test5_m1_e2e_cpu_smoke", test_m1_end_to_end_cpu_smoke),
        ("test6_m2_e2e_cpu_smoke", test_m2_end_to_end_cpu_smoke),
        ("test7_full_70m_1seat_bit_exact", test_full_scale_70m_1seat_bit_exact),
        ("test8_mp_env_synhost_and_p0_ext_types", test_mp_env_synthetic_host_and_ext_types),
    ]
    if args.only_real_host:
        tests = [("test9_real_spirehost_1_2_4_seats", test_real_spirehost_1_2_4_seats)]
    elif args.with_real_host:
        tests.append(("test9_real_spirehost_1_2_4_seats", test_real_spirehost_1_2_4_seats))

    for name, fn in tests:
        ta = time.perf_counter()
        print(f"=== Running {name} ===", flush=True)
        res = fn(vocab, catalog, tok)
        res["wall_s"] = round(time.perf_counter() - ta, 2)
        results[name] = res
        print(f"PASS {name} ({res['wall_s']}s): {json.dumps(res)}", flush=True)

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    results["all_pass"] = all(results[k]["pass"] for k, _ in tests)
    print("\n=== ALL TESTS SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
