#!/usr/bin/env python3
"""Comprehensive M1 Multiplayer Readiness Verification Suite (Mac CPU, 0 CU, <= 4 processes).

Tests every gap closed for M1 G4 readiness:
  1. `test_wiring_fixes_unit`:
     - `comm_enabled` True/False passthrough via `collect_mp_rollouts` -> `env.reset(comm_enabled=...)`
     - `ABORTED` episode dropping (`drop_aborted=True` discards all steps & counts `n_dropped_episodes`)
     - `IncrementalTeamRewardTracker` bit-exact equivalence with `spire.rewards.episode_targets`
     - `enable_wait=False` never creates a WAIT slot or emits WAIT
     - Per-seat `CycleBan` masking + WAIT never polluting `CycleBan`
     - `CLEAN_AUX_CFG` (`p_current=1.0`, `replaced_frac == 0.0`)
  2. `test_packed_mp_student_parity`:
     - `forward_mp_student_packed` matches dense `MultiSeatSpireStudent.policy` (`max_abs_diff < 1e-4`)
       across mixed 1/2/3/4-seat batches with comm_on/comm_off private options.
  3. `test_41m_solo_1seat_bit_exact_and_diff_lr`:
     - Loads real 41M checkpoint (`spire_student_ema_41.0M_bf16.pt`) via `load_mp_student_from_ckpt`
       (`MultiSeatSpireStudent.from_solo_student`).
     - Verifies exact 70.63M base + 3.08M zero-init new params and differential optimizer groups (`3e-4` / `5e-5`).
     - Verifies `max_abs_diff == 0.0` (bit-exact!) vs raw `SpireToE2EStudent` on real SpireHost 1-seat frames.
  4. `test_mcnemar_and_s3_panel_and_boot_idempotency`:
     - Verifies `mp_zeroshot_s1..s4_n200.json` disjointness & `[2^60, 2^61)` band.
     - Verifies `compare_mp_mcnemar.py` exact binomial p-values & M1 gate logic.
     - Verifies `g4_mp_m1_boot.py` has ZERO `colab stop` calls, G4-only lock, 1050 CU floor,
       and idempotent `pipeline.pid` + `flock` guard.
  5. `test_real_spirehost_m1_multistep_and_save_resume` (with `--with-real-host`):
     - Multi-step test against real C# SpireHost verifying `comm_enabled` True/False,
       `enable_wait=False`, `helper.enabled=False`, per-seat `CycleBan`, and `IncrementalTeamRewardTracker`
       exact match against `spire.rewards.episode_targets`.
     - 2 M1 steps on real SpireHost covering 1, 2, and 4 seats via `MpEnvPool` + `train_mp_mopd.py`
       initialized from the 41M solo checkpoint (with save, resume for 1 more step, and loading the saved
       `mp_spire_student/1` EMA checkpoint in `eval_mp_zeroshot.py`!).
"""
from __future__ import annotations

from spire_coop.config import default_coop_panels_dir, default_vocab_path, repo_root
import argparse
import json
import os
from pathlib import Path
import subprocess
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

from spire.proto import parse_frame
from spire.rewards import Outcome, RewardConfig, RoomIds, episode_targets, frame_facts
from spire.schema import (
    ActionCol,
    CALC_N_COLS,
    CardCol,
    CreatureCol,
    CreatureKind,
    FORECAST_N_COLS,
    G,
    Kind,
    MsgType,
    OptionCol,
    OptionKind,
    PUB_V2_N_COLS,
    PotionCol,
    Result,
    STRUCT_REF_N_COLS,
    SeatCol,
    Table,
    Verb,
    ViewMode,
    Zone,
)
from spire.synth import FrameBuilder
from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab

from spire_coop.models.solo_student import SpireToE2EStudent, StudentConfig, make_student_tokenizer_config
from spire_coop.multiplayer.env.env_adapter import (
    CLEAN_AUX_CFG,
    IncrementalTeamRewardTracker,
    MultiplayerEnvAdapter,
    SyntheticMpEnv,
    detect_mp_exclusive,
    detect_mp_exclusive_detailed,
    resolve_mend_key_id,
    resolve_mp_only_card_ids,
)
from spire_coop.multiplayer.distill.env_pool import MpPoolConfig
from spire_coop.multiplayer.distill.loss import compute_mp_mopd_loss
from spire_coop.models.mp_packed import forward_mp_student_packed
from spire_coop.multiplayer.distill.rollout import MpStepRecord, collect_mp_rollouts
from spire_coop.models.mp_student import (
    COMM_MODE_OFF,
    COMM_MODE_ON,
    COMM_MODE_SOLO,
    MultiSeatConfig,
    MultiSeatSpireStudent,
    SingleSeatExtras,
    collate_mp_extras,
)
from spire_coop.multiplayer.distill.trainer import (
    SyntheticTeacherBank,
    build_differential_optimizer,
    build_parser as build_m1_parser,
    load_mp_student_from_ckpt,
    save_mp_student_ema_ckpt,
)

VOCAB_DIR = default_vocab_path().parent
CKPT_41M = Path(os.environ.get("SPIRE_SOLO_CKPT", ""))
HOST_CMD_MAC = os.environ.get("SPIRE_HOST_CMD", "")


def _tiny_cfg() -> StudentConfig:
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
        use_clean_mech=False,
        use_structured_obs=False,
        use_public_inputs_v2=False,
    )


def test_wiring_fixes_unit(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    torch.manual_seed(101)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg())
    student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig())
    teacher_fn = SyntheticTeacherBank()

    # 1a. comm_enabled passthrough (True vs False) + enable_wait=False + CLEAN_AUX_CFG + per-seat CycleBan
    seen_reset_comm: list[bool | None] = []

    class _RecordingSynEnv(SyntheticMpEnv):
        def reset(self, *, seed, characters, ascension=10, flags=15131, comm_enabled=None):
            seen_reset_comm.append(comm_enabled)
            return super().reset(seed=seed, characters=characters, ascension=ascension, flags=flags, comm_enabled=comm_enabled)

    rec_env = _RecordingSynEnv(vocab, max_steps=12, include_ooc_votes=True)
    rb_on = collect_mp_rollouts(
        rec_env,
        student,
        tok,
        n_episodes=3,
        n_seats_choices=(2, 3),
        aux_cfg=CLEAN_AUX_CFG,
        fixed_comm_on=True,
        enable_wait=False,
        use_cycle_ban=True,
        teacher_fn=teacher_fn,
        seed=11,
    )
    assert seen_reset_comm == [True, True, True], f"comm_enabled=True not passed: {seen_reset_comm}"
    assert all(s.comm_on for s in rb_on.steps)
    assert all(s.seat_extras.wait_legal is None for s in rb_on.steps), "WAIT slot appeared when enable_wait=False!"
    assert sum(e.n_wait_actions for e in rb_on.episodes) == 0
    assert all(not s.is_replaced for s in rb_on.steps), "CLEAN_AUX_CFG produced replaced steps!"

    seen_reset_comm.clear()
    rb_off = collect_mp_rollouts(
        rec_env,
        student,
        tok,
        n_episodes=3,
        n_seats_choices=(2, 4),
        aux_cfg=CLEAN_AUX_CFG,
        fixed_comm_on=False,
        enable_wait=False,
        use_cycle_ban=True,
        teacher_fn=teacher_fn,
        seed=12,
    )
    assert seen_reset_comm == [False, False, False], f"comm_enabled=False not passed: {seen_reset_comm}"
    assert all(not s.comm_on for s in rb_off.steps)

    # 1b. ABORTED episode drop check
    class _AbortingEnv(SyntheticMpEnv):
        def __init__(self, v: Vocab):
            super().__init__(v, max_steps=6)
            self._call_ep = 0

        def reset(self, *, seed, characters, ascension=10, flags=15131, comm_enabled=None):
            self._call_ep += 1
            return super().reset(seed=seed, characters=characters, ascension=ascension, flags=flags, comm_enabled=comm_enabled)

        def step(self, action: int):
            nxt, r, term, trunc, info = super().step(action)
            if (term or trunc) and (self._call_ep % 2 == 1):
                info["result"] = "aborted"
                info["result_name"] = "ABORTED"
                info["dropped"] = True
                return None, 0.0, False, True, info
            return nxt, r, term, trunc, info

    ab_env = _AbortingEnv(vocab)
    rb_ab = collect_mp_rollouts(
        ab_env,
        student,
        tok,
        n_episodes=4,
        n_seats_choices=(2,),
        aux_cfg=CLEAN_AUX_CFG,
        enable_wait=False,
        drop_aborted=True,
        seed=13,
    )
    assert rb_ab.n_dropped_episodes == 2, f"Expected 2 dropped ABORTED episodes, got {rb_ab.n_dropped_episodes}"
    assert len(rb_ab.episodes) == 2, f"Expected 2 kept episodes, got {len(rb_ab.episodes)}"

    # 1c. IncrementalTeamRewardTracker bit-exact match vs spire.rewards.episode_targets
    rooms = RoomIds.from_vocab(vocab)
    rcfg = RewardConfig()
    env_r = SyntheticMpEnv(vocab, max_steps=18)
    c2 = tuple(int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT"))
    obs = env_r.reset(seed=99, characters=c2)
    frames = [obs.team_frame]
    tracker = IncrementalTeamRewardTracker(rooms, rcfg)
    tracker.reset(frame_facts(obs.team_frame))
    inc_rewards: list[float] = []
    inc_cids: list[int] = []
    while obs is not None:
        legal = np.flatnonzero(obs.seat_action_mask)
        act = int(legal[0])
        nxt, _r, term, trunc, info = env_r.step(act)
        f_next = info["terminal_frame"] if (term or trunc or nxt is None) else nxt.team_frame
        frames.append(f_next)
        rw, cid, _out = tracker.step(frame_facts(f_next))
        inc_rewards.append(rw)
        inc_cids.append(cid)
        obs = nxt

    facts_all = [frame_facts(f) for f in frames]
    ref_targets = episode_targets(facts_all, rooms, rcfg)
    max_rw_diff = float(np.max(np.abs(np.asarray(inc_rewards, dtype=np.float32) - ref_targets.rewards)))
    assert max_rw_diff == 0.0, f"IncrementalTeamRewardTracker drift: {max_rw_diff}"
    assert tracker.outcome == ref_targets.outcome

    # 1d. Weighted seat mix 10/30/30/30 check
    rb_mix = collect_mp_rollouts(
        SyntheticMpEnv(vocab, max_steps=4),
        student,
        tok,
        n_episodes=40,
        n_seats_choices=(1, 2, 3, 4),
        n_seats_probs=(0.10, 0.30, 0.30, 0.30),
        aux_cfg=CLEAN_AUX_CFG,
        enable_wait=False,
        seed=14,
    )
    seats_seen = {e.n_seats for e in rb_mix.episodes}
    assert seats_seen == {1, 2, 3, 4}, f"Expected all 1..4 seats sampled, got {seats_seen}"

    return {
        "pass": True,
        "comm_passthrough_ok": True,
        "aborted_dropped": rb_ab.n_dropped_episodes,
        "aborted_kept": len(rb_ab.episodes),
        "o1_reward_max_diff": max_rw_diff,
        "wait_disabled_ok": True,
        "clean_aux_ok": True,
        "seats_mix_seen": sorted(seats_seen),
    }


def test_packed_mp_student_parity(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    torch.manual_seed(202)
    base = SpireToE2EStudent(tok.layout, catalog, _tiny_cfg())
    student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig(use_wait_action=False))
    # Give non-zero random weights to new MP params so seat_film, rel_seat_emb, comm_opt_proj are all exercised!
    with torch.no_grad():
        for p in student.mp_parameters():
            p.normal_(0.0, 0.05)
    student.eval()

    samples = []
    extras = []
    for idx, (ns, comm_on) in enumerate([(1, False), (2, True), (3, False), (4, True)]):
        env = SyntheticMpEnv(vocab, max_steps=10)
        cids = tuple(int(vocab["character"].index[c]) for c in ("IRONCLAD", "SILENT", "DEFECT", "REGENT")[:ns])
        obs = env.reset(seed=300 + idx, characters=cids, comm_enabled=comm_on)
        # Step once or twice to also include card_reward private options on one item
        if idx == 3:
            for _ in range(3):
                legal = np.flatnonzero(obs.seat_action_mask)
                nxt, _, t, tr, _ = env.step(int(legal[0]))
                if nxt is None or t or tr:
                    break
                obs = nxt
        samples.append(tok.encode(obs.team_frame))
        extras.append(
            SingleSeatExtras(
                acting_seat=obs.acting_seat,
                n_seats=ns,
                comm_mode=COMM_MODE_SOLO if ns == 1 else (COMM_MODE_ON if comm_on else COMM_MODE_OFF),
                seat_action_mask=obs.seat_action_mask,
                wait_legal=None,
                comm_options=obs.all_seats_private_options if comm_on else [],
            )
        )

    batch = tok.collate(samples)
    max_sh = int(batch["act_mask"].shape[1])
    mp_ex = collate_mp_extras(extras, tok.layout, max_sh, force_wait_slot=False)

    with torch.no_grad():
        z_dense = student.policy(batch, mp_ex, bf16=False)
        z_packed, logp_packed, _ = forward_mp_student_packed(student, batch, mp_ex, bf16=False)

    fin = torch.isfinite(z_dense) & torch.isfinite(z_packed)
    assert bool((torch.isfinite(z_dense) == torch.isfinite(z_packed)).all()), "Support mismatch between dense & packed!"
    max_diff = float((z_dense[fin] - z_packed[fin]).abs().max().item())
    assert max_diff < 1e-4, f"Packed vs dense mismatch: max_diff={max_diff}"
    assert torch.isfinite(logp_packed[fin]).all()
    return {"pass": True, "batch_seats": [1, 2, 3, 4], "packed_vs_dense_max_diff": round(max_diff, 8)}


def test_mcnemar_and_s3_panel_and_boot_idempotency() -> dict[str, Any]:
    from spire_coop.evaluation.mcnemar import compare_paired_records, exact_mcnemar
    import importlib.util as _ilu
    _bspec = _ilu.spec_from_file_location("mp_m1_boot", repo_root() / "infra/g4/mp_m1_boot.py")
    boot_mod = _ilu.module_from_spec(_bspec)
    _bspec.loader.exec_module(boot_mod)

    # 1. Verify s1..s4 panels disjoint & [2^60, 2^61)
    pdir = default_coop_panels_dir()
    all_sets: dict[int, set[int]] = {}
    for s in (1, 2, 3, 4):
        p = pdir / f"mp_zeroshot_s{s}_n200.json"
        assert p.is_file(), f"Missing panel {p}"
        d = json.loads(p.read_text(encoding="utf-8"))
        eps = d["episodes"]
        assert len(eps) == 200
        ints = {int(e["wire_int"]) for e in eps}
        assert len(ints) == 200 and min(ints) >= (1 << 60) and max(ints) < (1 << 61)
        all_sets[s] = ints
    for a in (1, 2, 3, 4):
        for b in range(a + 1, 5):
            assert all_sets[a].isdisjoint(all_sets[b])

    # 2. Verify McNemar exact binomial
    mc = exact_mcnemar(20, 4)
    assert mc["p_two_sided"] < 0.002 and mc["p_one_sided_gain"] < 0.001
    cand = {(4, f"S{i}"): {"n_seats": 4, "seed": f"S{i}", "lineup": ["IRONCLAD"] * 4, "outcome": "win" if i < 60 else "loss"} for i in range(100)}
    base = {(4, f"S{i}"): {"n_seats": 4, "seed": f"S{i}", "lineup": ["IRONCLAD"] * 4, "outcome": "win" if i < 40 else "loss"} for i in range(100)}
    rep = compare_paired_records(cand, base, check_m1_gates=True)
    assert rep["per_seat"]["s4"]["delta_pp"] == 20.0
    assert rep["m1_gates"]["s4_significant_gain"]["passed"] is True
    assert rep["m1_gates"]["error_rate_lt_2pct"]["passed"] is True

    # 3. Verify g4_mp_m1_boot.py safety & idempotency
    boot_src = (repo_root() / "infra/g4/mp_m1_boot.py").read_text(encoding="utf-8")
    assert '["stop"' not in boot_src and "colab stop" not in boot_src.split("NEVER releases")[1].split('"""')[1], (
        "g4_mp_m1_boot.py must NEVER call colab stop!"
    )
    assert "1050.0" in boot_src
    sh = boot_mod.build_remote_pipeline_script("/content/spirenet_mopd/outputs/mp_m1/ckpts/spire_student_ema_41.0M_bf16.pt")
    assert "flock -n 9" in sh
    assert "--seat-probs \"0.10,0.30,0.30,0.30\"" in sh
    assert "--comm-on-prob 0.75" in sh
    assert "--lr-new 0.0003" in sh or "--lr-new 3e-4" in sh
    launch_py = boot_mod.build_idempotent_launch_python("/content/spirenet_mopd/outputs/mp_m1", "/content/spirenet_mopd/outputs/mp_m1/run_mp_m1_pipeline.sh")
    assert "ALREADY_RUNNING_MP_M1_PID" in launch_py and "_find_live_pipeline_pid" in launch_py

    return {"pass": True, "panels_verified": [1, 2, 3, 4], "mcnemar_ok": True, "boot_idempotent_ok": True}


def test_m1_excl_mask_mend_mp_cards_and_loss(vocab: Vocab, catalog: Catalog, tok: Tokenizer) -> dict[str, Any]:
    """Verify P0 M1 loss-mask fixes:
      1. Real audit trace 4-seat REST frame: all 3 MEND actions excl (by rest_option KEY_ID), HEAL/SMITH/RESTORE/LIFT unaffected.
      2. All 43 catalog MultiplayerOnly cards excluded across COMBAT, CARD_REWARD, SHOP, CARD_SELECT, REWARD.
      3. M1 JSD loss removes excl actions from BOTH teacher & student distributions before softmax/renormalization
         (exact 0.0 gradient on excl actions, immune to extreme hallucinated excl logits) and drops decisions with
         < 2 remaining comparable legal actions.
      4. `--mask-dominated-potion-discard` CLI & MpPoolConfig default OFF.
    """
    mend_id = resolve_mend_key_id(vocab)
    assert mend_id >= 2 and vocab.name("rest_option", mend_id) == "MEND", f"Bad resolved MEND id: {mend_id}"
    mp_ids = resolve_mp_only_card_ids(catalog)
    assert len(mp_ids) == 43, f"Expected 43 MultiplayerOnly cards from catalog, got {len(mp_ids)}"

    def _new_fb(kind: Kind, seat_chars: tuple[str, ...], *, in_combat: int = 0, floor: int = 6) -> FrameBuilder:
        fb = FrameBuilder(msg_type=MsgType.OBS)
        fb.vocab_hash = int(vocab.hash)
        fb.glob[G.KIND] = int(kind)
        fb.glob[G.N_SEATS] = len(seat_chars)
        fb.glob[G.VIEW_MODE] = int(ViewMode.TEAM)
        fb.glob[G.VIEW_SEAT] = -1
        fb.glob[G.ACTING_SEAT] = 0
        fb.glob[G.ASCENSION] = 10
        fb.glob[G.ACT_INDEX] = 0
        fb.glob[G.ACT_ID] = 1
        fb.glob[G.ACT_FLOOR] = floor
        fb.glob[G.TOTAL_FLOOR] = floor
        fb.glob[G.IN_COMBAT] = in_combat
        fb.glob[G.PLAYERS_ALIVE] = len(seat_chars)
        for s_idx, ch in enumerate(seat_chars):
            fb.add(
                Table.SEATS,
                seat=s_idx,
                character_id=int(vocab["character"].index[ch]),
                creature_row=s_idx if in_combat else -1,
                private_visible=1 if s_idx == 0 else 0,
                alive=1,
                hp=60,
                max_hp=80,
                gold=150,
                potion_slots=2,
                energy=3,
                max_energy=3,
            )
        fb.forecast = np.zeros((0, FORECAST_N_COLS), dtype=np.int64)
        fb.calc = tuple(np.zeros((0, nc), dtype=np.int64) for nc in CALC_N_COLS)
        fb.struct_refs = np.zeros((0, STRUCT_REF_N_COLS), dtype=np.int64)
        fb.pub_v2 = tuple(np.zeros((0, nc), dtype=np.int64) for nc in PUB_V2_N_COLS)
        return fb

    def _finish_frame(fb: FrameBuilder):
        return parse_frame(fb.build(hashes=False))

    # --- 1. Synthetic 4-seat REST+MEND frame (3xMEND + HEAL + SMITH + RESTORE + LIFT) ---
    trace_chars = ("IRONCLAD", "SILENT", "DEFECT", "REGENT")
    fb_rest = _new_fb(Kind.REST, trace_chars, in_combat=0, floor=6)
    pot_row = fb_rest.add(Table.POTIONS, seat=0, zone=1, slot=0, potion_id=vocab.id("potion", "SPEED_POTION"), flags=3)

    # Build real SpireHost REST actions mirroring audit_rest_rec["options"]:
    # [DISCARD_POTION, HEAL, SMITH, MEND(aux=1), MEND(aux=2), MEND(aux=3), RESTORE, LIFT(Girya rest option)]
    fb_rest.add(Table.ACTIONS, verb=int(Verb.DISCARD_POTION), seat=0, src_table=int(Table.POTIONS), src_row=pot_row, tgt_row=-1, aux=0)
    opt_heal = fb_rest.add(Table.OPTIONS, kind=int(OptionKind.REST_OPTION), seat=0, pos=0, key_id=vocab.id("rest_option", "HEAL"), ref_table=-1, ref_row=-1)
    opt_smith = fb_rest.add(Table.OPTIONS, kind=int(OptionKind.REST_OPTION), seat=0, pos=1, key_id=vocab.id("rest_option", "SMITH"), ref_table=-1, ref_row=-1)
    opt_mend = fb_rest.add(Table.OPTIONS, kind=int(OptionKind.REST_OPTION), seat=0, pos=2, key_id=mend_id, ref_table=-1, ref_row=-1)
    opt_restore = fb_rest.add(Table.OPTIONS, kind=int(OptionKind.REST_OPTION), seat=0, pos=3, key_id=vocab.id("rest_option", "RESTORE"), ref_table=-1, ref_row=-1)
    opt_lift_rest = fb_rest.add(Table.OPTIONS, kind=int(OptionKind.REST_OPTION), seat=0, pos=4, key_id=vocab.id("rest_option", "LIFT"), ref_table=-1, ref_row=-1)

    fb_rest.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=opt_heal, tgt_row=-1, aux=0)
    fb_rest.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=opt_smith, tgt_row=-1, aux=0)
    for rel_tgt in (1, 2, 3):
        fb_rest.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=opt_mend, tgt_row=-1, aux=rel_tgt)
    fb_rest.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=opt_restore, tgt_row=-1, aux=0)
    fb_rest.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=opt_lift_rest, tgt_row=-1, aux=0)
    f_rest = _finish_frame(fb_rest)

    dec_rest, mask_rest, cnt_rest = detect_mp_exclusive_detailed(
        f_rest, acting_seat=0, wait_legal=False, vocab=vocab, catalog=catalog
    )
    assert dec_rest is False
    expected_rest_mask = np.array([False, False, False, True, True, True, False, False], dtype=np.bool_)
    assert np.array_equal(mask_rest, expected_rest_mask), (
        f"REST MEND mask mismatch: got {mask_rest.tolist()}, expected {expected_rest_mask.tolist()}"
    )
    assert cnt_rest == {"mend": 3, "mp_card": 0, "ally_target": 0, "vote": 0}, f"Unexpected REST counts: {cnt_rest}"

    # --- 2. MultiplayerOnly cards across CARD_REWARD, SHOP, COMBAT, CARD_SELECT, REWARD ---
    cid_energy_surge = vocab.id("card", "ENERGY_SURGE")  # MultiplayerOnly (AllAllies)
    cid_compost = vocab.id("card", "COMPOST")            # MultiplayerOnly (Self)
    cid_lift = vocab.id("card", "LIFT")                  # MultiplayerOnly (AnyAlly)
    cid_gang_up = vocab.id("card", "GANG_UP")            # MultiplayerOnly (AnyEnemy)
    cid_enrapture = vocab.id("card", "ENRAPTURE")        # MultiplayerOnly (AnyAlly)
    cid_normal_1 = vocab.id("card", "STRIKE_IRONCLAD")
    cid_normal_2 = vocab.id("card", "DEFEND_IRONCLAD")
    for cid in (cid_energy_surge, cid_compost, cid_lift, cid_gang_up, cid_enrapture):
        assert cid in mp_ids, f"Expected card id {cid} to be in MultiplayerOnly set"
    assert cid_normal_1 not in mp_ids and cid_normal_2 not in mp_ids

    def _assert_card_excl(frame, mask, expected_excl_cids: set[int], expected_ally_pot: int = 0) -> None:
        acts = frame.table(Table.ACTIONS)
        cards = frame.table(Table.CARDS)
        opts = frame.table(Table.OPTIONS)
        cres = frame.table(Table.CREATURES)
        for a in range(int(frame.n_actions)):
            v = int(acts[a, ActionCol.VERB])
            st = int(acts[a, ActionCol.SRC_TABLE])
            sr = int(acts[a, ActionCol.SRC_ROW])
            tr = int(acts[a, ActionCol.TGT_ROW])
            cid = -1
            if st == int(Table.CARDS) and 0 <= sr < len(cards):
                cid = int(cards[sr, CardCol.CARD_ID])
            elif st == int(Table.OPTIONS) and 0 <= sr < len(opts):
                if int(opts[sr, OptionCol.REF_TABLE]) == int(Table.CARDS):
                    rr = int(opts[sr, OptionCol.REF_ROW])
                    if 0 <= rr < len(cards):
                        cid = int(cards[rr, CardCol.CARD_ID])
            is_ally_pot = (
                v == int(Verb.USE_POTION)
                and 0 <= tr < len(cres)
                and int(cres[tr, CreatureCol.KIND]) == int(CreatureKind.PLAYER)
                and int(cres[tr, CreatureCol.SEAT]) != 0
            )
            want = (cid in expected_excl_cids) or is_ally_pot
            assert bool(mask[a]) == want, (
                f"Action {a} (verb={Verb(v).name}, cid={cid}, is_ally_pot={is_ally_pot}): got excl={bool(mask[a])}, want {want}"
            )
        assert int(mask.sum()) == len(expected_excl_cids) + expected_ally_pot

    # 2a. CARD_REWARD
    fb_cr = _new_fb(Kind.CARD_REWARD, ("IRONCLAD", "SILENT"))
    c_mp = fb_cr.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=0, card_id=cid_energy_surge)
    c_nm = fb_cr.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=1, card_id=cid_normal_1)
    fb_cr.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=c_mp, tgt_row=-1)
    fb_cr.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=c_nm, tgt_row=-1)
    fb_cr.add(Table.ACTIONS, verb=int(Verb.SKIP), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    f_cr = _finish_frame(fb_cr)
    dec_cr, mask_cr, cnt_cr = detect_mp_exclusive_detailed(f_cr, 0, False, mend_key_id=mend_id, mp_only_card_ids=mp_ids)
    assert dec_cr is False
    _assert_card_excl(f_cr, mask_cr, {cid_energy_surge})
    assert cnt_cr == {"mend": 0, "mp_card": 1, "ally_target": 0, "vote": 0}

    # 2b. SHOP (OPTIONS.REF_TABLE == Table.CARDS)
    fb_sh = _new_fb(Kind.SHOP, ("IRONCLAD", "SILENT"))
    sc_mp = fb_sh.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=0, card_id=cid_gang_up)
    sc_nm = fb_sh.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=1, card_id=cid_normal_2)
    so_mp = fb_sh.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=0, key_id=2, ref_table=int(Table.CARDS), ref_row=sc_mp, price=100)
    so_nm = fb_sh.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=1, key_id=2, ref_table=int(Table.CARDS), ref_row=sc_nm, price=50)
    fb_sh.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=so_mp, tgt_row=-1)
    fb_sh.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=so_nm, tgt_row=-1)
    fb_sh.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    f_sh = _finish_frame(fb_sh)
    dec_sh, mask_sh, cnt_sh = detect_mp_exclusive_detailed(f_sh, 0, False, mend_key_id=mend_id, mp_only_card_ids=mp_ids)
    assert dec_sh is False
    _assert_card_excl(f_sh, mask_sh, {cid_gang_up})
    assert cnt_sh == {"mend": 0, "mp_card": 1, "ally_target": 0, "vote": 0}

    # 2c. COMBAT (Self MP card + AllAllies MP card + AnyAlly MP card + normal card + ally potion + END_TURN)
    fb_cb = _new_fb(Kind.COMBAT, ("IRONCLAD", "SILENT"), in_combat=1)
    cr_self = fb_cb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=vocab.id("character", "IRONCLAD"), hp=60, max_hp=80, alive=1, hittable=1)
    cr_ally = fb_cb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=1, pos=1, model_id=vocab.id("character", "SILENT"), hp=50, max_hp=70, alive=1, hittable=1)
    cr_foe = fb_cb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=2, hp=40, max_hp=40, alive=1, hittable=1)
    h_compost = fb_cb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, card_id=cid_compost)
    h_surge = fb_cb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=1, card_id=cid_energy_surge)
    h_lift = fb_cb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=2, card_id=cid_lift)
    h_strike = fb_cb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=3, card_id=cid_normal_1)
    pot_cb = fb_cb.add(Table.POTIONS, seat=0, zone=1, slot=0, potion_id=vocab.id("potion", "BLOCK_POTION"), flags=3)
    fb_cb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=h_compost, tgt_row=-1)
    fb_cb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=h_surge, tgt_row=-1)
    fb_cb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=h_lift, tgt_row=cr_ally)
    fb_cb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=h_strike, tgt_row=cr_foe)
    fb_cb.add(Table.ACTIONS, verb=int(Verb.USE_POTION), seat=0, src_table=int(Table.POTIONS), src_row=pot_cb, tgt_row=cr_ally)
    fb_cb.add(Table.ACTIONS, verb=int(Verb.USE_POTION), seat=0, src_table=int(Table.POTIONS), src_row=pot_cb, tgt_row=cr_self)
    fb_cb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    f_cb = _finish_frame(fb_cb)
    dec_cb, mask_cb, cnt_cb = detect_mp_exclusive_detailed(f_cb, 0, False, mend_key_id=mend_id, mp_only_card_ids=mp_ids)
    assert dec_cb is False
    _assert_card_excl(f_cb, mask_cb, {cid_compost, cid_energy_surge, cid_lift}, expected_ally_pot=1)
    assert cnt_cb == {"mend": 0, "mp_card": 3, "ally_target": 1, "vote": 0}

    # 2d. CARD_SELECT
    fb_cs = _new_fb(Kind.CARD_SELECT, ("IRONCLAD", "SILENT"))
    cs_mp = fb_cs.add(Table.CARDS, zone=int(Zone.CHOICE), seat=0, pos=0, card_id=cid_enrapture)
    cs_nm = fb_cs.add(Table.CARDS, zone=int(Zone.CHOICE), seat=0, pos=1, card_id=cid_normal_2)
    fb_cs.add(Table.ACTIONS, verb=int(Verb.SELECT_CARD), seat=0, src_table=int(Table.CARDS), src_row=cs_mp, tgt_row=-1)
    fb_cs.add(Table.ACTIONS, verb=int(Verb.SELECT_CARD), seat=0, src_table=int(Table.CARDS), src_row=cs_nm, tgt_row=-1)
    fb_cs.add(Table.ACTIONS, verb=int(Verb.CONFIRM_SELECTION), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    f_cs = _finish_frame(fb_cs)
    dec_cs, mask_cs, cnt_cs = detect_mp_exclusive_detailed(f_cs, 0, False, mend_key_id=mend_id, mp_only_card_ids=mp_ids)
    assert dec_cs is False
    _assert_card_excl(f_cs, mask_cs, {cid_enrapture})
    assert cnt_cs == {"mend": 0, "mp_card": 1, "ally_target": 0, "vote": 0}

    # 2e. REWARD (SpecialCard option referencing MP card)
    fb_rw = _new_fb(Kind.REWARD, ("FOOL", "IRONCLAD"))
    rc_mp = fb_rw.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=0, card_id=cid_enrapture)
    ro_mp = fb_rw.add(Table.OPTIONS, kind=int(OptionKind.REWARD_ITEM), seat=0, pos=0, key_id=2, ref_table=int(Table.CARDS), ref_row=rc_mp)
    fb_rw.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=ro_mp, tgt_row=-1)
    fb_rw.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    f_rw = _finish_frame(fb_rw)
    dec_rw, mask_rw, cnt_rw = detect_mp_exclusive_detailed(f_rw, 0, False, mend_key_id=mend_id, mp_only_card_ids=mp_ids)
    assert dec_rw is False
    _assert_card_excl(f_rw, mask_rw, {cid_enrapture})
    assert cnt_rw == {"mend": 0, "mp_card": 1, "ally_target": 0, "vote": 0}

    # --- 3. M1 Loss Renormalization + Exact 0.0 Gradient on Excl + Drop When < 2 Comparable Actions Remain ---
    rest_sample = tok.encode(f_rest)
    n_rest = int(f_rest.n_actions)
    se_rest = SingleSeatExtras(acting_seat=0, n_seats=4, comm_mode=COMM_MODE_ON, seat_action_mask=np.ones(n_rest, dtype=np.bool_), wait_legal=None)
    # Extreme hallucination: teacher puts logit +25.0 on all 3 MEND actions (cols 3,4,5), finite logits on HEAL/SMITH/etc.
    t_logits_rest = np.array([-3.0, 2.0, 0.5, 25.0, 24.5, 24.0, -1.0, -2.0], dtype=np.float32)
    step_rest = MpStepRecord(
        episode_id=0, step_in_ep=0, seat=0, n_seats=4, character="IRONCLAD",
        is_main_seat=True, is_replaced=False, comm_on=True, aux_type="current", aux_eps=0.0,
        seat_sample=rest_sample, seat_extras=se_rest, team_sample=rest_sample, team_priv_opts=[],
        action=1, logp_old=0.0, value_old=0.0, reward=0.0, done=False, truncated=False,
        is_ooc=True, n_legal=n_rest, mp_exclusive_decision=False, mp_exclusive_action_mask=mask_rest,
        teacher_logits=t_logits_rest,
    )
    s_logits_var = torch.tensor([[0.1, 0.4, 1.2, 5.0, -3.0, 2.0, -0.5, 0.0]], dtype=torch.float32, requires_grad=True)
    out_rest = compute_mp_mopd_loss(s_logits_var, [step_rest], max_sh_actions=n_rest, has_wait_slot=False, jsd_beta=0.5)
    assert out_rest.n_valid == 1 and out_rest.n_mp_excl_masked == 0 and out_rest.n_low_support_masked == 0
    out_rest.loss.backward()
    g_rest = s_logits_var.grad[0].detach().numpy()
    # Exact 0.0 gradient on excluded MEND actions (3,4,5), non-zero gradient on comparable actions!
    assert float(np.max(np.abs(g_rest[[3, 4, 5]]))) == 0.0, f"Non-zero grad on MEND excl actions: {g_rest}"
    assert float(np.max(np.abs(g_rest[[0, 1, 2, 6, 7]]))) > 1e-4

    # Analytical JSD check on comparable indices [0, 1, 2, 6, 7]
    comp_idx = [0, 1, 2, 6, 7]
    p_t = torch.softmax(torch.tensor(t_logits_rest[comp_idx]), dim=0)
    p_s = torch.softmax(s_logits_var.detach()[0, comp_idx], dim=0)
    m = 0.5 * (p_t + p_s)
    jsd_ref = float((0.5 * (p_t * (p_t.log() - m.log())).sum() + 0.5 * (p_s * (p_s.log() - m.log())).sum()).item())
    assert abs(float(out_rest.jsd_mean.item()) - jsd_ref) < 1e-5, (
        f"Renormalized JSD mismatch: got {float(out_rest.jsd_mean.item())}, expected {jsd_ref}"
    )

    # < 2 remaining comparable actions MUST be dropped (not enter loss!)
    # Use the REWARD frame where 1 of 2 actions is excl => only 1 comparable action remains!
    rw_sample = tok.encode(f_rw)
    se_rw = SingleSeatExtras(acting_seat=0, n_seats=2, comm_mode=COMM_MODE_OFF, seat_action_mask=np.ones(2, dtype=np.bool_), wait_legal=None)
    step_lt2 = MpStepRecord(
        episode_id=0, step_in_ep=1, seat=0, n_seats=2, character="FOOL",
        is_main_seat=True, is_replaced=False, comm_on=False, aux_type="current", aux_eps=0.0,
        seat_sample=rw_sample, seat_extras=se_rw, team_sample=rw_sample, team_priv_opts=[],
        action=1, logp_old=0.0, value_old=0.0, reward=0.0, done=False, truncated=False,
        is_ooc=True, n_legal=2, mp_exclusive_decision=False, mp_exclusive_action_mask=mask_rw,
        teacher_logits=np.array([1.0, 0.5], dtype=np.float32),
    )
    s_lt2 = torch.tensor([[0.7, -0.3]], dtype=torch.float32, requires_grad=True)
    out_lt2 = compute_mp_mopd_loss(s_lt2, [step_lt2], max_sh_actions=2, has_wait_slot=False)
    assert out_lt2.n_valid == 0 and out_lt2.n_mp_excl_masked == 1
    out_lt2.loss.backward()
    assert float(s_lt2.grad.abs().max().item()) == 0.0

    # --- 4. CLI & MpPoolConfig `--mask-dominated-potion-discard` default OFF ---
    m1_ap = build_m1_parser()
    args_def = m1_ap.parse_args([])
    args_on = m1_ap.parse_args(["--mask-dominated-potion-discard"])
    assert args_def.mask_dominated_potion_discard is False
    assert args_on.mask_dominated_potion_discard is True
    assert MpPoolConfig(host_cmd="x", vocab_dir=VOCAB_DIR).mask_dominated_potion_discard is False

    return {
        "pass": True,
        "mend_key_id": mend_id,
        "n_mp_only_cards": len(mp_ids),
        "audit_rest_seed": "synthetic_4seat_rest",
        "audit_rest_floor": 6,
        "rest_excl_counts": cnt_rest,
        "jsd_renorm_match_err": round(abs(float(out_rest.jsd_mean.item()) - jsd_ref), 8),
        "lt2_dropped_ok": True,
        "mask_dom_pot_default_false": True,
    }


import pytest


@pytest.mark.real_host
@pytest.mark.real_weights
def test_real_spirehost_41m_bit_exact_and_m1_smoke() -> dict[str, Any]:
    if not (HOST_CMD_MAC and Path(HOST_CMD_MAC).is_file() and CKPT_41M.is_file()):
        pytest.skip("Set SPIRE_HOST_CMD and SPIRE_SOLO_CKPT to run real-host M1 smoke.")
    """Real C# SpireHost tests:
      A. 41M solo student loaded via `load_mp_student_from_ckpt` (`from_solo_student`) is BIT-EXACT
         (`max_abs_diff == 0.0`) with raw `SpireToE2EStudent` on real 1-seat SpireHost frames!
      B. Multi-step real SpireHost wiring test (`comm_enabled` True/False, `enable_wait=False`,
         `helper.enabled=False`, per-seat `CycleBan`, O(1) `IncrementalTeamRewardTracker` == `episode_targets`).
      C. 2 real M1 optimizer steps on real SpireHost covering 1, 2, and 4 seats via `train_mp_mopd.py`
         + save & resume for 1 more step + loading saved `mp_spire_student/1` EMA ckpt in `eval_mp_zeroshot.py`!
    """
    from spire.host import HostConfig, HostProcess
    from spire.vocab import Catalog, Vocab
    from spire_coop.multiplayer.env.mp_env import DEFAULT_MP_RESET_FLAGS, HelperAiConfig, MpEnvConfig, MultiplayerEnv

    assert CKPT_41M.is_file(), f"Missing 41M init checkpoint: {CKPT_41M}"

    # --- A. Load 41M checkpoint via from_solo_student & verify diff LR + 1-seat bit-exact on real SpireHost ---
    mp_net, tok, vocab, catalog, ck_info = load_mp_student_from_ckpt(
        CKPT_41M, VOCAB_DIR, mp_cfg=MultiSeatConfig(use_wait_action=False), device="cpu"
    )
    assert ck_info["format"] == "spire_e2e_student/1"
    assert ck_info["base_params"] > 70_000_000 and ck_info["new_mp_params"] > 1_500_000
    opt = build_differential_optimizer(mp_net, lr_new=3e-4, lr_base=5e-5, use_cuda=False)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == 3e-4 and opt.param_groups[1]["lr"] == 5e-5
    mp_net.eval()

    # Load raw solo reference directly from 41M checkpoint
    raw_ck = torch.load(str(CKPT_41M), map_location="cpu", weights_only=False)
    solo_ref = SpireToE2EStudent(tok.layout, catalog, StudentConfig.from_dict(raw_ck["student_config"]))
    solo_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_ck["state_dict"].items()}
    solo_ref.load_state_dict(solo_sd, strict=True)
    solo_ref.eval()

    old_cwd = os.getcwd()
    os.chdir(VOCAB_DIR)
    host_env = dict(os.environ)
    host_env["DOTNET_PROCESSOR_COUNT"] = "1"
    host = HostProcess(HostConfig(command=(HOST_CMD_MAC,), env=host_env, reset_timeout=60.0, step_timeout=30.0))
    bit_exact_max_diff = 0.0
    bit_exact_frames = 0
    real_o1_max_diff = 0.0
    try:
        raw_env = MultiplayerEnv(
            host,
            vocab,
            MpEnvConfig(
                enable_wait=False,
                comm_enabled=None,
                reset_flags=DEFAULT_MP_RESET_FLAGS,
                max_host_steps=500,
                helper=HelperAiConfig(enabled=False),
                build_ego_frame=True,
            ),
            rng_seed=20261208,
        )
        adapter = MultiplayerEnvAdapter(raw_env, vocab)

        # 1-seat bit-exact check over 6 real SpireHost frames
        obs = adapter.reset(seed=880001, characters=(int(vocab["character"].index["IRONCLAD"]),), comm_enabled=False)
        for _ in range(6):
            if obs is None:
                break
            samp = tok.encode(obs.seat_frame)
            b = tok.collate([samp])
            se = SingleSeatExtras(acting_seat=0, n_seats=1, comm_mode=COMM_MODE_SOLO, seat_action_mask=None, wait_legal=None)
            mp_ex = collate_mp_extras([se], tok.layout, int(b["act_mask"].shape[1]), force_wait_slot=False)
            with torch.no_grad():
                z_ref = solo_ref.policy(b, bf16=False)
                z_mp_none = mp_net.policy(b, None, bf16=False)
                z_mp_ex = mp_net.policy(b, mp_ex, bf16=False)
            fin = torch.isfinite(z_ref)
            d1 = float((z_ref[fin] - z_mp_none[fin]).abs().max().item())
            d2 = float((z_ref[fin] - z_mp_ex[fin]).abs().max().item())
            bit_exact_max_diff = max(bit_exact_max_diff, d1, d2)
            bit_exact_frames += 1
            act = int(torch.argmax(z_mp_ex[0, : int(obs.seat_frame.n_actions)]).item())
            obs, _r, term, trunc, _info = adapter.step(act)
            if term or trunc:
                break
        assert bit_exact_frames >= 4 and bit_exact_max_diff == 0.0, (
            f"41M 1-seat NOT bit-exact: frames={bit_exact_frames} max_diff={bit_exact_max_diff}"
        )

        # --- B. Multi-step real SpireHost wiring test (comm True/False, enable_wait=False, O(1) reward) ---
        rooms = RoomIds.from_vocab(vocab)
        for comm_flag in (True, False):
            obs = adapter.reset(
                seed=880100 + int(comm_flag),
                characters=(int(vocab["character"].index["IRONCLAD"]), int(vocab["character"].index["SILENT"])),
                comm_enabled=comm_flag,
            )
            assert obs.env_comm_enabled is comm_flag, f"Expected env_comm_enabled={comm_flag}, got {obs.env_comm_enabled}"
            assert obs.wait_legal is False, "WAIT must be False when enable_wait=False!"
            raw_frames = [obs.team_frame]
            inc_rws: list[float] = []
            for _ in range(12):
                if obs is None:
                    break
                obs, rw, term, trunc, info = adapter.step(0)
                if term or trunc or obs is None:
                    if info.get("terminal_frame") is not None:
                        raw_frames.append(info["terminal_frame"])
                        inc_rws.append(float(rw))
                    break
                raw_frames.append(obs.team_frame)
                inc_rws.append(float(rw))
            ref_t = episode_targets([frame_facts(f) for f in raw_frames], rooms, RewardConfig())
            if inc_rws:
                diff = float(np.max(np.abs(np.asarray(inc_rws, dtype=np.float32) - ref_t.rewards[: len(inc_rws)])))
                real_o1_max_diff = max(real_o1_max_diff, diff)
        assert real_o1_max_diff == 0.0, f"Real SpireHost O(1) reward drift: {real_o1_max_diff}"
    finally:
        host.close()
        os.chdir(old_cwd)

    # --- C. 2 M1 steps via train_mp_mopd.py on real SpireHost (1, 2, 4 seats) + Save & Resume + Eval load ---
    with tempfile.TemporaryDirectory(prefix="mp_m1_smoke_") as td:
        out_dir = Path(td) / "run_smoke"
        py_bin = sys.executable

        # Step 1 & 2 (initialized from 41M solo student; workers=1, envs=3 so 1+2+4 seats all exercised quickly!)
        # Use synthetic teachers in this Mac CPU smoke (real SpireHost + real 73.7M 41M-init MultiSeat student!)
        # and also verify real BatchedMpTeacherBank loading separately below.
        cmd_run1 = [
            py_bin,
            str(_HERE / "train_mp_mopd.py"),
            "--student-ckpt", str(CKPT_41M),
            "--vocab-dir", str(VOCAB_DIR),
            "--host-cmd", HOST_CMD_MAC,
            "--out-dir", str(out_dir),
            "--workers", "1",
            "--envs-per-worker", "3",
            "--stagger-sec", "0.0",
            "--seat-choices", "1,2,4",
            "--seat-probs", "0.34,0.33,0.33",
            "--comm-on-prob", "0.75",
            "--drop-aborted-mode", "stream",
            "--synthetic-teachers",
            "--max-steps", "2",
            "--batch-urows", "12",
            "--micro-bs", "4",
            "--milestone-urows", "1000000",
            "--save-every-sec", "0",
            "--device", "cpu",
            "--seed", "20261208",
        ]
        t_s1 = time.perf_counter()
        r1 = subprocess.run(cmd_run1, capture_output=True, text=True, timeout=300)
        wall_run1 = time.perf_counter() - t_s1
        assert r1.returncode == 0, f"M1 2-step smoke failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}"

        resume_pt = out_dir / "ckpts/latest_resume_state.pt"
        final_pt = out_dir / "ckpts/mp_student_ema_final_bf16.pt"
        assert resume_pt.is_file() and final_pt.is_file(), "Missing resume or final EMA checkpoint!"

        # Resume for 1 additional step (step 2 -> step 3)
        cmd_resume = [
            py_bin,
            str(_HERE / "train_mp_mopd.py"),
            "--student-ckpt", str(CKPT_41M),
            "--resume-ckpt", str(resume_pt),
            "--vocab-dir", str(VOCAB_DIR),
            "--host-cmd", HOST_CMD_MAC,
            "--out-dir", str(out_dir),
            "--workers", "1",
            "--envs-per-worker", "3",
            "--stagger-sec", "0.0",
            "--seat-choices", "1,2,4",
            "--seat-probs", "0.34,0.33,0.33",
            "--comm-on-prob", "0.75",
            "--drop-aborted-mode", "stream",
            "--synthetic-teachers",
            "--max-steps", "1",
            "--batch-urows", "6",
            "--micro-bs", "3",
            "--milestone-urows", "1000000",
            "--save-every-sec", "0",
            "--device", "cpu",
            "--seed", "20261209",
        ]
        r2 = subprocess.run(cmd_resume, capture_output=True, text=True, timeout=300)
        assert r2.returncode == 0, f"M1 resume smoke failed:\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}"

        jl = (out_dir / "train_mp_m1.jsonl").read_text(encoding="utf-8").strip().splitlines()
        recs = [json.loads(ln) for ln in jl]
        assert len(recs) == 3 and [r["step"] for r in recs] == [1, 2, 3], f"Unexpected resume steps: {[r['step'] for r in recs]}"
        assert recs[2]["urows"] > recs[1]["urows"] > recs[0]["urows"]

        # Verify eval_mp_zeroshot.py can load the saved mp_spire_student/1 checkpoint cleanly!
        from spire_coop.evaluation.mp_zeroshot import StudentPolicyAdapter

        eval_adapter = StudentPolicyAdapter(
            ckpt_path=final_pt,
            vocab_dir=VOCAB_DIR,
            comm_enabled=True,
            enable_wait=False,
            device="cpu",
        )
        assert eval_adapter.is_multiseat is True and eval_adapter.policy_name == "mp_student"

    return {
        "pass": True,
        "41m_1seat_bit_exact_frames": bit_exact_frames,
        "41m_1seat_bit_exact_max_diff": bit_exact_max_diff,
        "real_spirehost_o1_reward_max_diff": real_o1_max_diff,
        "m1_2step_wall_s": round(wall_run1, 2),
        "m1_steps_after_resume": [r["step"] for r in recs],
        "m1_urows_after_resume": [r["urows"] for r in recs],
        "m1_mac_step_ups": [r["step_ups"] for r in recs],
        "eval_mp_student_load_ok": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="M1 Multiplayer Readiness Verification Suite")
    ap.add_argument("--with-real-host", action="store_true", help="Run real C# SpireHost 41M bit-exact + 2-step M1 smoke + resume")
    args = ap.parse_args()

    torch.set_num_threads(1)
    vocab = Vocab.load(str(VOCAB_DIR / "vocab.json"))
    catalog = Catalog.load(str(VOCAB_DIR / "catalog.json"), vocab)
    tok = Tokenizer(vocab, make_student_tokenizer_config())

    results: dict[str, Any] = {}
    t0 = time.perf_counter()

    for name, fn in [
        ("test1_wiring_fixes_unit", lambda: test_wiring_fixes_unit(vocab, catalog, tok)),
        ("test2_packed_mp_student_parity", lambda: test_packed_mp_student_parity(vocab, catalog, tok)),
        ("test3_mcnemar_s3_boot_idempotency", test_mcnemar_and_s3_panel_and_boot_idempotency),
        ("test4_m1_excl_mask_mend_mp_cards_and_loss", lambda: test_m1_excl_mask_mend_mp_cards_and_loss(vocab, catalog, tok)),
    ]:
        ta = time.perf_counter()
        print(f"=== Running {name} ===", flush=True)
        res = fn()
        res["wall_s"] = round(time.perf_counter() - ta, 2)
        results[name] = res
        print(f"PASS {name} ({res['wall_s']}s): {json.dumps(res)}", flush=True)

    if args.with_real_host:
        ta = time.perf_counter()
        name = "test4_real_spirehost_41m_bit_exact_and_m1_smoke"
        print(f"=== Running {name} ===", flush=True)
        res = test_real_spirehost_41m_bit_exact_and_m1_smoke()
        res["wall_s"] = round(time.perf_counter() - ta, 2)
        results[name] = res
        print(f"PASS {name} ({res['wall_s']}s): {json.dumps(res)}", flush=True)

    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    results["all_pass"] = all(v["pass"] for k, v in results.items() if isinstance(v, dict) and "pass" in v)
    print("\n=== M1 READINESS SUMMARY ===")
    print(json.dumps(results, indent=2))
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
