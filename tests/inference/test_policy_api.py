"""Unit & contract tests for the Mod-ready `spire_coop.inference.CoopPolicy` API."""
from __future__ import annotations

import numpy as np
import torch

from spire.schema import ActionCol, Kind, SeatCol, Table
from spire.synth import FakeHost, make_synthetic_vocab
from spire.tokenize import Tokenizer
from spire.vocab import Vocab

from spire_coop.inference import CoopPolicy, PolicyConfig, PolicyDecision
from spire_coop.models.mp_student import MultiSeatConfig, MultiSeatSpireStudent
from spire_coop.models.solo_student import (
    SpireToE2EStudent,
    StudentConfig,
    make_student_tokenizer_config,
)
from spire_coop.multiplayer.env.mp_env import SeatObservation, canonicalize_frame_for_seat


def _tiny_models():
    vocab = Vocab(make_synthetic_vocab())
    catalog = None
    tok_cfg = make_student_tokenizer_config()
    tok = Tokenizer(vocab, tok_cfg)
    stu_cfg = StudentConfig(dim=64, n_layers=1, n_heads=4, ffn=128, head_hidden=64, value_layers=1, d_id=64, d_static=32)
    solo = SpireToE2EStudent(tok.layout, catalog, stu_cfg)
    mp_cfg = MultiSeatConfig(use_wait_action=True)
    mp = MultiSeatSpireStudent.from_solo_student(solo, tok.layout, mp_cfg)
    return vocab, tok, solo, mp


def _make_synth_mp_combat_frame(vocab: Vocab, n_seats: int = 2, seed: int = 7):
    host = FakeHost(vocab, seed=seed)
    rng = np.random.default_rng(seed)
    frame = host.reset(seed=100 + seed, characters=tuple(range(1, n_seats + 1)), ascension=10, flags=15131)
    for _ in range(64):
        if frame.is_obs and int(frame.kind) == int(Kind.COMBAT) and frame.n_actions >= 2:
            seats_col = frame.actions[:, ActionCol.SEAT]
            s0 = [i for i in range(frame.n_actions) if int(seats_col[i]) in (0, -1)]
            s1 = [i for i in range(frame.n_actions) if int(seats_col[i]) in (1, -1)]
            if s0 and s1:
                return frame, tuple(s0), tuple(s1)
        if not frame.is_obs or frame.n_actions == 0:
            frame = host.reset(seed=int(rng.integers(1, 10000)), characters=tuple(range(1, n_seats + 1)), ascension=10, flags=15131)
        else:
            frame = host.step(int(rng.integers(0, frame.n_actions)))
    raise AssertionError("Failed to synthesize a 2-seat combat frame with actions for both seats")


def test_coop_policy_predict_frame_rotation_comm_and_wait() -> None:
    torch.manual_seed(0)
    vocab, tok, _solo, mp = _tiny_models()
    policy = CoopPolicy.from_model(
        mp,
        tok,
        config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=True, temperature=0.0, top_k=4),
    )

    frame, _s0_acts, s1_acts = _make_synth_mp_combat_frame(vocab, n_seats=2, seed=7)

    # Seat 1 acting with WAIT legal
    d_wait = policy.predict_frame(
        frame,
        acting_seat=1,
        n_seats=2,
        comm_enabled=True,
        enable_wait=True,
        wait_legal=True,
        waiting_rel_seats=(False, False),
    )
    assert isinstance(d_wait, PolicyDecision)
    assert d_wait.n_host_actions == len(s1_acts)
    assert d_wait.wait_legal is True
    assert d_wait.comm_enabled is True
    assert d_wait.probs.shape == (len(s1_acts) + 1,)
    assert np.isclose(float(d_wait.probs.sum()), 1.0, atol=1e-5)
    assert len(d_wait.top_k) == min(4, len(s1_acts) + 1)
    if not d_wait.is_wait:
        assert d_wait.host_action_index in s1_acts

    # Force WAIT via wait_logit_bias_override
    policy_force_wait = CoopPolicy.from_model(
        mp,
        tok,
        config=PolicyConfig(
            device="cpu",
            comm_enabled=False,
            enable_wait=True,
            wait_logit_bias_override=50.0,
        ),
    )
    d_forced = policy_force_wait.predict_frame(frame, acting_seat=1, n_seats=2, wait_legal=True)
    assert d_forced.is_wait is True
    assert d_forced.action_index == len(s1_acts)
    assert d_forced.host_action_index is None
    assert d_forced.comm_enabled is False

    # Deadlock guard: when wait_legal=False, policy MUST NOT emit WAIT even with high bias
    d_no_wait = policy_force_wait.predict_frame(frame, acting_seat=1, n_seats=2, wait_legal=False)
    assert d_no_wait.is_wait is False
    assert d_no_wait.wait_legal is False
    assert d_no_wait.host_action_index in s1_acts


def test_coop_policy_predict_observation_and_solo_compat() -> None:
    torch.manual_seed(1)
    vocab, tok, solo, mp = _tiny_models()
    frame, _s0_acts, _s1_acts = _make_synth_mp_combat_frame(vocab, n_seats=2, seed=11)

    ego, legal_s0 = canonicalize_frame_for_seat(frame, 0, filter_actions_to_seat=True)
    seats_tbl = ego.table(Table.SEATS)
    char_id = int(seats_tbl[0, SeatCol.CHARACTER_ID]) if seats_tbl.shape[0] > 0 else 0
    raw_mask = np.zeros(int(frame.n_actions), dtype=np.bool_)
    for idx in legal_s0:
        raw_mask[idx] = True
    obs = SeatObservation(
        episode_id=1,
        host_step_id=1,
        env_step_id=1,
        seat=0,
        n_seats=2,
        character_id=char_id,
        character_name="IRONCLAD",
        lineup_rel_char_ids=(char_id, char_id),
        rel_to_abs_seat=(0, 1),
        abs_to_rel_seat=(0, 1),
        ego_frame=ego,
        raw_frame=frame,
        legal_host_actions=legal_s0,
        has_wait=True,
        wait_action_index=len(legal_s0),
        n_actions=len(legal_s0) + 1,
        raw_action_mask=raw_mask,
        kind=int(Kind.COMBAT),
        in_combat=True,
        combat_round=1,
        total_floor=1,
        act_index=0,
        public_seat_screens=(0, 0),
        public_seat_statuses=(0, 0),
        waiting_rel_seats=(False, True),
        ready_to_end_rel_seats=(False, False),
        comm_enabled=True,
        teammate_private_screens={},
        teammate_intents={},
        wait_streak=1,
    )

    mp_pol = CoopPolicy.from_model(mp, tok, config=PolicyConfig(device="cpu", temperature=0.5))
    rng = np.random.default_rng(42)
    d_mp = mp_pol.predict_observation(obs, rng=rng)
    assert d_mp.probs.shape == (len(legal_s0) + 1,)
    assert np.isclose(float(d_mp.probs.sum()), 1.0, atol=1e-5)

    # Solo student wrapper gracefully ignores WAIT and preserves model.training state
    solo_pol = CoopPolicy.from_model(solo, tok, config=PolicyConfig(device="cpu", enable_wait=True))
    solo_pol.model.train(True)
    d_solo = solo_pol.predict_observation(obs)
    assert d_solo.is_wait is False
    assert d_solo.wait_legal is False
    assert d_solo.probs.shape == (len(legal_s0),)
    assert solo_pol.model.training is True


def test_coop_policy_default_greedy_nowait_bit_identical_and_m1_ckpt_wait_switch(tmp_path) -> None:
    """Regression test: enable_wait=False + temperature=0.0 is bit-identical to direct model forward,
    and M1 checkpoints saved with use_wait_action=False stay unchanged unless enable_wait=True."""
    from spire_coop.models.mp_student import (
        COMM_MODE_ON,
        SingleSeatExtras,
        collate_mp_extras,
    )

    torch.manual_seed(123)
    vocab = Vocab(make_synthetic_vocab())
    tok_cfg = make_student_tokenizer_config()
    tok = Tokenizer(vocab, tok_cfg)
    stu_cfg = StudentConfig(dim=64, n_layers=1, n_heads=4, ffn=128, head_hidden=64, value_layers=1, d_id=64, d_static=32)
    solo = SpireToE2EStudent(tok.layout, None, stu_cfg)
    mp_m1_cfg = MultiSeatConfig(use_wait_action=False)
    mp = MultiSeatSpireStudent.from_solo_student(solo, tok.layout, mp_m1_cfg)
    mp.eval()

    frame, _s0_acts, _s1_acts = _make_synth_mp_combat_frame(vocab, n_seats=2, seed=19)
    ego, legal_ids = canonicalize_frame_for_seat(frame, 1, filter_actions_to_seat=True)

    # Direct model forward reference
    sample = tok.encode(ego)
    batch = tok.collate([sample])
    n_sh = int(ego.n_actions)
    se = SingleSeatExtras(
        acting_seat=0,
        n_seats=2,
        comm_mode=COMM_MODE_ON,
        seat_action_mask=np.ones(n_sh, dtype=np.bool_),
        wait_legal=None,
        comm_options=[],
        waiting_rel_seats=(False, False),
        wait_streak=0,
        max_wait_streak=64,
    )
    mp_ex = collate_mp_extras([se], tok.layout, int(batch["act_mask"].shape[1]), device=torch.device("cpu"), force_wait_slot=False)
    with torch.inference_mode():
        ref_logits = mp.policy(batch, mp_ex, bf16=False)[0, :n_sh].float().cpu().numpy()
    ref_act = int(np.argmax(ref_logits))

    # CoopPolicy with enable_wait=False, temperature=0.0 must be bit-identical
    pol = CoopPolicy.from_model(
        mp,
        tok,
        config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=False, temperature=0.0),
    )
    dec = pol.predict_frame(frame, acting_seat=1, n_seats=2, comm_enabled=True, enable_wait=False, wait_legal=False)
    assert np.array_equal(dec.logits, ref_logits)
    assert dec.action_index == ref_act
    assert dec.host_action_index == legal_ids[ref_act]
    assert dec.legal_host_actions == legal_ids
    assert dec.is_wait is False
    assert dec.wait_legal is False

    # Save an M1-style checkpoint (use_wait_action=False) and verify from_checkpoint wait switch
    import dataclasses
    import json
    from spire.vocab import Catalog

    vdir = tmp_path / "vocab"
    vdir.mkdir()
    raw_vocab = make_synthetic_vocab()
    (vdir / "vocab.json").write_text(json.dumps(raw_vocab), encoding="utf-8")
    (vdir / "catalog.json").write_text(json.dumps({"vocab_hash": int(vocab.hash), "categories": {}}), encoding="utf-8")
    vocab_loaded = Vocab.load(vdir / "vocab.json")
    catalog_loaded = Catalog.load(vdir / "catalog.json", vocab_loaded)
    tok_loaded = Tokenizer(vocab_loaded, tok_cfg)
    solo_cat = SpireToE2EStudent(tok_loaded.layout, catalog_loaded, stu_cfg)
    mp_cat = MultiSeatSpireStudent.from_solo_student(solo_cat, tok_loaded.layout, mp_m1_cfg)
    mp_cat.eval()

    pol_cat_ref = CoopPolicy.from_model(
        mp_cat,
        tok_loaded,
        config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=False, temperature=0.0),
    )
    ref_cat_dec = pol_cat_ref.predict_frame(frame, acting_seat=1, n_seats=2, wait_legal=False)

    ckpt_path = tmp_path / "m1_tiny.pt"
    torch.save(
        {
            "format": "mp_spire_student/1",
            "vocab_hash": int(vocab_loaded.hash),
            "student_config": stu_cfg.to_dict(),
            "multi_seat_config": mp_m1_cfg.to_dict(),
            "tokenizer_config": dataclasses.asdict(tok_cfg),
            "state_dict": mp_cat.state_dict(),
        },
        ckpt_path,
    )

    pol_nowait = CoopPolicy.from_checkpoint(
        ckpt_path,
        vocab_dir=vdir,
        config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=False, temperature=0.0),
    )
    assert pol_nowait.model.mp_cfg.use_wait_action is False
    dec_nowait = pol_nowait.predict_frame(frame, acting_seat=1, n_seats=2, wait_legal=True)
    assert np.array_equal(dec_nowait.logits, ref_cat_dec.logits)
    assert dec_nowait.is_wait is False

    pol_wait = CoopPolicy.from_checkpoint(
        ckpt_path,
        vocab_dir=vdir,
        config=PolicyConfig(
            device="cpu",
            comm_enabled=True,
            enable_wait=True,
            wait_logit_bias_override=50.0,
            temperature=0.0,
        ),
    )
    assert pol_wait.model.mp_cfg.use_wait_action is True
    dec_wait = pol_wait.predict_frame(frame, acting_seat=1, n_seats=2, wait_legal=True)
    assert dec_wait.is_wait is True
    assert dec_wait.wait_legal is True


def test_check_vocab_append_only_accepts_appended_entries_and_rejects_changes():
    import pytest

    from spire_coop.inference.policy import check_vocab_append_only

    class _Cat:
        def __init__(self, entries):
            self.entries = entries

    live = {"card": _Cat(["<pad>", "STRIKE", "TUNE"]), "relic": _Cat(["<pad>", "BURNING_BLOOD"])}
    check_vocab_append_only({"card": ["<pad>", "STRIKE"], "relic": ["<pad>", "BURNING_BLOOD"]}, live)

    with pytest.raises(ValueError, match="changed"):
        check_vocab_append_only({"card": ["<pad>", "DEFEND"]}, live)
    with pytest.raises(ValueError, match="shrank"):
        check_vocab_append_only({"relic": ["<pad>", "BURNING_BLOOD", "ANCHOR"]}, live)
    with pytest.raises(ValueError, match="missing"):
        check_vocab_append_only({"potion": ["<pad>"]}, live)
