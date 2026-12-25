"""Semantic-equivalence, training-safety, and optimization regression tests for `GlobalPolicy` hot paths."""
from __future__ import annotations

import numpy as np
import torch

from spire.schema import ActionCol, G, Kind
from spire.synth import FakeHost, make_synthetic_vocab
from spire.tokenize import Tokenizer
from spire.vocab import Vocab

from spire_coop.models.global_policy import GlobalFrame, GlobalPolicy, collate_global_batch
from spire_coop.models.packed import forward_student_packed, precompute_packed_meta
from spire_coop.models.solo_student import (
    SpireToE2EStudent,
    StudentConfig,
    make_student_tokenizer_config,
)
from spire_coop.models.team_features import attach_team_features


def _perturb_nonzero_preserving_padding(module: torch.nn.Module, seed: int = 123) -> None:
    """Perturb zero-init residual modules while preserving `padding_idx=0` rows at exact zero."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for sub in module.modules():
            if isinstance(sub, torch.nn.Embedding):
                sub.weight.normal_(0.0, 0.05, generator=g)
                if sub.padding_idx is not None:
                    sub.weight[sub.padding_idx].zero_()
            elif isinstance(sub, torch.nn.Linear):
                sub.weight.normal_(0.0, 0.05, generator=g)
                if sub.bias is not None:
                    sub.bias.normal_(0.0, 0.05, generator=g)
        for p in module.parameters(recurse=False):
            p.normal_(0.0, 0.05, generator=g)


def _build_tiny_student(vocab: Vocab, *, with_team_features: bool) -> tuple[Tokenizer, SpireToE2EStudent]:
    tok = Tokenizer(vocab, make_student_tokenizer_config())
    cfg = StudentConfig(
        dim=64,
        n_layers=2,
        n_heads=4,
        ffn=128,
        head_hidden=64,
        value_layers=1,
        d_id=64,
        d_static=32,
    )
    net = SpireToE2EStudent(tok.layout, None, cfg)
    if with_team_features:
        attach_team_features(net, tok.layout)
        _perturb_nonzero_preserving_padding(net.team_features, seed=101)
    if net.structured_obs is not None:
        _perturb_nonzero_preserving_padding(net.structured_obs, seed=102)
    if net.public_inputs_v2 is not None:
        _perturb_nonzero_preserving_padding(net.public_inputs_v2, seed=103)
    return tok, net


def _collect_4seat_frames(vocab: Vocab, tok: Tokenizer, n_combat: int = 12, n_ooc: int = 6):
    host = FakeHost(vocab, seed=42)
    rng = np.random.default_rng(42)
    combat: list[GlobalFrame] = []
    ooc: list[GlobalFrame] = []
    frame = host.reset(seed=101, characters=(1, 2, 3, 4), ascension=10, flags=15131)
    for _ in range(400):
        if frame.is_obs and frame.n_actions > 0:
            sample = tok.encode(frame)
            owners = frame.actions[:, int(ActionCol.SEAT)]
            in_combat = bool(frame.gvals[int(G.IN_COMBAT)])
            if in_combat and int(frame.kind) == int(Kind.COMBAT):
                legal = np.ones(frame.n_actions, dtype=np.bool_)
                # Exercise partial legal-action masking (e.g. inactive seats in combat)
                if len(combat) % 3 == 1 and frame.n_actions > 2:
                    legal[0] = False
                combat.append(GlobalFrame(sample, legal))
            else:
                legal = owners == owners[0]
                if legal.any():
                    ooc.append(GlobalFrame(sample, legal))
        if not frame.is_obs or frame.n_actions == 0:
            frame = host.reset(
                seed=int(rng.integers(1, 10000)),
                characters=(1, 2, 3, 4),
                ascension=10,
                flags=15131,
            )
        else:
            frame = host.step(int(rng.integers(0, frame.n_actions)))
        if len(combat) >= n_combat and len(ooc) >= n_ooc:
            break
    assert len(combat) >= n_combat and len(ooc) >= n_ooc
    return combat, ooc


def test_packed_vs_dense_parity_combat_mixed_and_single() -> None:
    vocab = Vocab(make_synthetic_vocab())
    for with_tf in (True, False):
        tok, net = _build_tiny_student(vocab, with_team_features=with_tf)
        net.eval()
        combat, ooc = _collect_4seat_frames(vocab, tok, n_combat=8, n_ooc=4)

        batches = [
            ("single_combat", combat[:1]),
            ("single_ooc", ooc[:1]),
            ("pure_combat", combat[:8]),
            ("pure_ooc", ooc[:4]),
            ("mixed", combat[:6] + ooc[:4]),
        ]
        with torch.inference_mode():
            for label, frames in batches:
                batch, meta = collate_global_batch(
                    tok,
                    frames,
                    use_packed=True,
                    g_in_combat_slot=net._g_in_combat,
                    promote_powers=True,
                )
                assert meta is not None
                assert meta._i64_buf is not None
                # Also verify fallback PackedMeta built without `batch_cpu` matches exactly
                meta_legacy = precompute_packed_meta(
                    [f.sample for f in frames],
                    int(batch["tok_mask"].shape[1]),
                    int(batch["act_mask"].shape[1]),
                    g_in_combat_slot=net._g_in_combat,
                    promote_powers=True,
                )
                logits_p, logp_p, is_cmb_p = forward_student_packed(net, batch, meta=meta, bf16=False)
                logits_p_nologp, empty_lp, _ = forward_student_packed(
                    net, batch, meta=meta, bf16=False, return_logp=False
                )
                logits_leg, _, _ = forward_student_packed(net, batch, meta=meta_legacy, bf16=False)
                logits_d = net.policy(batch, bf16=False)

                mask = batch["act_mask"]
                assert empty_lp.numel() == 0
                assert torch.equal(logits_p, logits_p_nologp)
                assert torch.isneginf(logits_p[~mask]).all()
                assert torch.isneginf(logp_p[~mask]).all()
                assert (logits_p - logits_d).abs()[mask].max().item() < 1e-5, f"{label} tf={with_tf}"
                assert (logits_p - logits_leg).abs()[mask].max().item() < 1e-5, f"{label} legacy tf={with_tf}"
                assert (logp_p - logits_d.log_softmax(-1)).abs()[mask].max().item() < 1e-5
                assert torch.equal(logits_p.argmax(-1), logits_d.argmax(-1))
                assert is_cmb_p.shape == (len(frames),)


def test_packed_meta_buffer_transfer_and_eval_cache_invalidation() -> None:
    vocab = Vocab(make_synthetic_vocab())
    tok, net = _build_tiny_student(vocab, with_team_features=True)
    net.eval()
    combat, ooc = _collect_4seat_frames(vocab, tok, n_combat=4, n_ooc=2)
    frames = combat[:4] + ooc[:2]

    batch, meta = collate_global_batch(
        tok, frames, use_packed=True, g_in_combat_slot=net._g_in_combat, promote_powers=True
    )
    assert meta is not None
    meta_moved = meta.to(torch.device("cpu"), non_blocking=False)
    assert meta_moved._i64_buf is not None
    assert torch.equal(meta_moved.base_src_flat, meta.base_src_flat)
    assert torch.equal(meta_moved.act_valid_flat, meta.act_valid_flat)
    assert torch.equal(meta_moved.cu_seqlens, meta.cu_seqlens)

    with torch.inference_mode():
        out_before, _, _ = forward_student_packed(net, batch, meta=meta, bf16=False)
        # In-place weight mutation under eval mode MUST invalidate cached id table & fused clean_mech weights
        net.ids.weight[2].add_(0.5)
        net.clean_mech.card_in.weight.add_(0.05)
        out_after, _, _ = forward_student_packed(net, batch, meta=meta, bf16=False)
        out_dense = net.policy(batch, bf16=False)

    mask = batch["act_mask"]
    assert (out_after - out_before).abs()[mask].max().item() > 1e-4
    assert (out_after - out_dense).abs()[mask].max().item() < 1e-5


def test_training_autograd_and_team_features_handoff_safety() -> None:
    vocab = Vocab(make_synthetic_vocab())
    tok, net = _build_tiny_student(vocab, with_team_features=True)
    combat, ooc = _collect_4seat_frames(vocab, tok, n_combat=4, n_ooc=2)
    frames = combat[:4] + ooc[:2]

    net.train()
    batch, meta = collate_global_batch(
        tok, frames, use_packed=True, g_in_combat_slot=net._g_in_combat, promote_powers=True
    )
    logits, logp, _ = forward_student_packed(net, batch, meta=meta, bf16=False)
    loss = -logp[batch["act_mask"]].mean()
    assert torch.isfinite(loss)
    loss.backward()

    # Verify gradients reach clean_mech, team_features, and trunk parameters cleanly
    assert net.clean_mech is not None and net.clean_mech.card_in.weight.grad is not None
    assert torch.isfinite(net.clean_mech.card_in.weight.grad).all()
    assert net.team_features.seat_mech_proj.weight.grad is not None
    assert torch.isfinite(net.team_features.seat_mech_proj.weight.grad).all()
    assert net.blocks[0].qkv.weight.grad is not None
    assert torch.isfinite(net.blocks[0].qkv.weight.grad).all()


def test_global_policy_rank_matches_dense_and_packed(vocab, catalog, tok, tmp_path) -> None:
    cfg = StudentConfig(
        dim=64, n_layers=2, n_heads=4, ffn=128, head_hidden=64, value_layers=1, d_id=64, d_static=32
    )
    net = SpireToE2EStudent(tok.layout, catalog, cfg)
    attach_team_features(net, tok.layout)
    _perturb_nonzero_preserving_padding(net.team_features, seed=7)
    ckpt = tmp_path / "global_b2.pt"
    torch.save(
        {
            "format": "team_global_b2/1",
            "state_dict": net.state_dict(),
            "vocab_hash": int(vocab.hash),
            "student_config": cfg.to_dict(),
            "team_features": True,
        },
        ckpt,
    )
    pol_packed = GlobalPolicy("cpu", ckpt, use_packed=True)
    pol_dense = GlobalPolicy("cpu", ckpt, use_packed=False)
    combat, ooc = _collect_4seat_frames(vocab, pol_packed.tok, n_combat=4, n_ooc=2)
    frames = combat[:4] + ooc[:2]

    lp_packed = pol_packed.rank(frames)
    lp_dense = pol_dense.rank(frames)
    with torch.inference_mode():
        lp_via_logits = pol_packed.logits(frames).log_softmax(-1).numpy()

    assert lp_packed.shape == lp_dense.shape == lp_via_logits.shape
    for row, frame in enumerate(frames):
        legal = frame.legal
        p_row = lp_packed[row, : len(legal)]
        d_row = lp_dense[row, : len(legal)]
        l_row = lp_via_logits[row, : len(legal)]
        assert np.max(np.abs(p_row[legal] - d_row[legal])) < 1e-5
        assert np.max(np.abs(p_row[legal] - l_row[legal])) < 1e-6
        assert int(np.argmax(p_row)) == int(np.argmax(d_row))
        assert np.all(np.isneginf(p_row[~legal]))
    assert pol_packed.n_batches == 1 and pol_packed.n_forwards == len(frames)


def test_inference_mode_construction_and_load_no_version_error(vocab, catalog, tok, tmp_path) -> None:
    """Building and loading models inside `torch.inference_mode()` creates inference tensors without `_version`."""
    cfg = StudentConfig(
        dim=64, n_layers=2, n_heads=4, ffn=128, head_hidden=64, value_layers=1, d_id=64, d_static=32
    )
    net_src = SpireToE2EStudent(tok.layout, catalog, cfg)
    attach_team_features(net_src, tok.layout)
    ckpt = tmp_path / "global_b2_infer.pt"
    torch.save(
        {
            "format": "team_global_b2/1",
            "state_dict": net_src.state_dict(),
            "vocab_hash": int(vocab.hash),
            "student_config": cfg.to_dict(),
            "team_features": True,
        },
        ckpt,
    )
    combat, ooc = _collect_4seat_frames(vocab, tok, n_combat=2, n_ooc=1)
    frames = combat[:2] + ooc[:1]

    with torch.inference_mode():
        net_inf = SpireToE2EStudent(tok.layout, catalog, cfg)
        attach_team_features(net_inf, tok.layout)
        net_inf.eval()
        assert net_inf.ids.weight.is_inference()
        batch, meta = collate_global_batch(
            tok, frames, use_packed=True, g_in_combat_slot=net_inf._g_in_combat, promote_powers=True
        )
        logits_p, _, _ = forward_student_packed(net_inf, batch, meta=meta, bf16=False)
        logits_d = net_inf.policy(batch, bf16=False)
        assert (logits_p - logits_d).abs()[batch["act_mask"]].max().item() < 1e-5

        pol = GlobalPolicy("cpu", ckpt, use_packed=True)
        lp = pol.rank(frames)
        assert lp.shape[0] == len(frames)
        assert np.isfinite(lp[0, : len(frames[0].legal)][frames[0].legal]).all()


@torch.inference_mode()
def test_packed_bf16_sparse_updates():
    vocab = Vocab(make_synthetic_vocab())
    tok, net = _build_tiny_student(vocab, with_team_features=True)
    net.eval()
    combat, ooc = _collect_4seat_frames(vocab, tok)
    frames = combat + ooc
    batch, meta = collate_global_batch(
        tok, frames, use_packed=True, g_in_combat_slot=net._g_in_combat, promote_powers=True
    )
    logits, logp, _ = forward_student_packed(
        net, batch, meta=meta, bf16=True, apply_cycle_ban=False, varlen_mode="pad", split_heads_by_combat=True
    )
    assert torch.isfinite(logp[batch["act_mask"]]).all()
    assert torch.equal(logp.argmax(-1), logits.argmax(-1))


def test_optional_boss_checkpoint(vocab, catalog, tok, tmp_path):
    cfg = StudentConfig(dim=64, n_layers=2, n_heads=4, ffn=128, head_hidden=64,
                        value_layers=1, d_id=64, d_static=32)
    net = SpireToE2EStudent(tok.layout, catalog, cfg)
    attach_team_features(net, tok.layout)
    state = net.state_dict()
    ckpt = tmp_path / "boss.pt"
    weight = torch.randn(25, cfg.dim, generator=torch.Generator().manual_seed(25))
    state["boss_features.weight"] = weight
    payload = {"format": "team_global_b2/1", "state_dict": state,
               "vocab_hash": int(vocab.hash), "student_config": cfg.to_dict(), "team_features": True}
    torch.save(payload, ckpt)
    policy = GlobalPolicy("cpu", ckpt, use_packed=True)
    assert torch.equal(policy.net.boss_features.weight, weight)
    combat, ooc = _collect_4seat_frames(vocab, policy.tok, n_combat=3, n_ooc=2)
    frames = combat + ooc
    packed = policy.rank(frames)
    policy.use_packed = False
    dense = policy.rank(frames)
    np.testing.assert_allclose(packed, dense, atol=1e-5, rtol=1e-5)
    state["boss_features.weight"] = weight[:-1]
    torch.save(payload, ckpt)
    with np.testing.assert_raises_regex(RuntimeError, "size mismatch"):
        GlobalPolicy("cpu", ckpt, use_packed=True)
