"""Legal-row or choice-uniform behaviour mixtures, shared by eager and captured PPO."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from typing import TYPE_CHECKING, Mapping, Sequence

from .schema import DECISION_KINDS, VOCAB_PAD, VOCAB_UNK, Kind, Verb

if TYPE_CHECKING:
    from .tokenize import EncodedBatch, Sample
    from .vocab import Vocab

_N_VERBS = max(int(v) for v in Verb) + 1
DEFAULT_POTION_EXPLORATION_ROOMS: tuple[str, ...] = ("Elite", "Boss")


def sample_choice_keys(samples: Sequence["Sample"], verb_slot: int, actions: int, *,
                       exclude_discard_potion: bool = False) -> np.ndarray:
    """Choice = (source entity, verb, acting seat), independent of target and aux.

    Sources have unique entity rows, including the distinct REST option rows. A missing
    source still has a verb and seat. Padding is -1; only finite-logit rows participate.
    When ``exclude_discard_potion=True``, ``Verb.DISCARD_POTION`` rows receive sentinel key -2
    so :func:`choice_uniform_probs_numpy` assigns them zero uniform/exploration mass whenever
    another legal action exists.
    """
    keys = np.full((len(samples), actions), -1, np.int64)
    for i, sample in enumerate(samples):
        n = sample.n_actions
        assert n <= actions
        start = sum(sample.counts[:3])
        rel = sample.rel[start:].astype(np.int64)
        verb = sample.raw[start:, verb_slot].astype(np.int64)
        k = ((rel[:, 0] + 1) * _N_VERBS + verb) * (len(sample.raw) + 1) + rel[:, 2] + 1
        if exclude_discard_potion:
            k = np.where(verb == int(Verb.DISCARD_POTION), -2, k)
        keys[i, :n] = k
    return keys


def batch_choice_keys(batch: dict[str, Tensor], verb_slot: int, *,
                      exclude_discard_potion: bool = False) -> Tensor:
    """The same choice equivalence on a collated batch, with static shapes for CUDA graphs."""
    b, a = batch["act_mask"].shape
    start = batch["tok_mask"].numel() + batch["kid_mask"].numel() + batch["var_mask"].numel()
    n = start + b * a
    rel = batch["rel"]
    verb = batch["raw"][:, verb_slot].long()
    keys = (rel[:, 0] * _N_VERBS + verb) * (n + 1) + rel[:, 2]
    if exclude_discard_potion:
        keys = torch.where(verb == int(Verb.DISCARD_POTION), -2, keys)
    return keys.new_full((n + 2,), -1).index_copy(0, batch["dest"], keys)[start:n].view(b, a)


def choice_uniform_probs(legal: Tensor, keys: Tensor) -> Tensor:
    """Uniform over choices, then over each choice's currently legal target rows.

    Sorting plus fixed-size scatter avoids an action-squared comparison tensor and works
    inside the captured learner body. Empty padding rows have probability zero.
    Sentinel key -2 (excluded choices such as DISCARD_POTION) receives zero mass whenever
    at least one non-excluded legal action exists in the row.
    """
    keep = legal & (keys != -2)
    eff = torch.where(keep.any(-1, keepdim=True), keep, legal)
    ordered, order = torch.where(eff, keys, -1).sort(-1)
    valid = eff.gather(-1, order)
    first = torch.cat((torch.ones_like(valid[:, :1]), ordered[:, 1:] != ordered[:, :-1]), -1) & valid
    group = first.long().cumsum(-1)
    counts = torch.zeros((*legal.shape[:-1], legal.shape[-1] + 1), device=legal.device,
                         dtype=torch.float32).scatter_add(
        -1, group, valid.float())
    probability = valid.float() / counts.gather(-1, group).clamp_min(1) / first.sum(-1, keepdim=True).clamp_min(1)
    return torch.zeros_like(probability).scatter(-1, order, probability)


def choice_uniform_probs_numpy(legal: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Host sampler counterpart of :func:`choice_uniform_probs`."""
    assert legal.shape == keys.shape
    probability = np.zeros(legal.shape, np.float64)
    for i in range(len(legal)):
        assert legal[i].any(), "actor frame has no legal action"
        keep = legal[i] & (keys[i] != -2)
        eff = keep if keep.any() else legal[i]
        _, inverse, counts = np.unique(keys[i, eff], return_inverse=True, return_counts=True)
        probability[i, eff] = 1.0 / (len(counts) * counts[inverse])
    return probability


def kind_coefficients(pairs: tuple[tuple[int, float], ...]) -> np.ndarray:
    """Nonnegative per-kind coefficients, with zero for unconfigured decision kinds."""
    assert len({k for k, _ in pairs}) == len(pairs), "duplicate decision kind"
    table = np.zeros(max(int(k) for k in Kind) + 1, np.float32)
    for kind, coefficient in pairs:
        assert kind in DECISION_KINDS, "coefficient requires a decision kind"
        assert np.isfinite(coefficient) and coefficient >= 0, "coefficient must be finite and nonnegative"
        table[kind] = coefficient
    return table


def exploration_table(pairs: tuple[tuple[int, float], ...]) -> np.ndarray:
    """Per-kind legal-uniform mixture weights."""
    table = kind_coefficients(pairs)
    assert (table < 1).all(), "exploration epsilon must be in [0, 1)"
    return table


def legal_uniform_log_probs(logits: Tensor, epsilon: Tensor | None = None,
                            reference: Tensor | None = None) -> Tensor:
    """Log q for q=(1-epsilon) softmax(logits)+epsilon*reference; illegal entries are zero.

    The default reference is uniform over legal rows; callers may provide choice-uniform.
    Zero illegal entries keep entropy products finite. Empty rows are CUDA micro-batch
    padding and have no loss weight. Log-space mixing retains gradients for very small
    policy probabilities and for rows whose configured epsilon is zero.
    """
    legal = torch.isfinite(logits)
    logp = torch.log_softmax(logits.masked_fill(~legal, -1e30), -1)
    if epsilon is not None:
        eps = epsilon[:, None]
        if reference is None:
            log_uniform = eps.log() - legal.sum(-1, keepdim=True).clamp_min(1).log()
        else:
            pos = legal & (reference > 0)
            log_uniform = torch.where(pos, eps.log() + reference.clamp_min(1e-30).log(), float("-inf"))
        logp = torch.logaddexp(logp + torch.log1p(-eps), log_uniform)
    return torch.where(legal, logp, 0.0)


def uniform_cross_entropy(logits: Tensor, reference: Tensor | None = None) -> Tensor:
    """CE(reference, base policy), with a legal-row-uniform reference by default.

    The gradient on a legal logit is pi(a)-reference(a), which continues to restore a
    collapsed action even when its probability is arbitrarily small. Empty padded
    rows contribute zero, matching their zero training weight.
    """
    logp = legal_uniform_log_probs(logits)
    if reference is not None:
        return -(reference * logp).sum(-1)
    legal = torch.isfinite(logits)
    return -logp.sum(-1) / legal.sum(-1).clamp_min(1)


def resolve_room_ids(vocab: "Vocab", rooms: Sequence[str]) -> tuple[int, ...]:
    """Resolve ``enum:RoomType`` room names to vocab ids (zero hardcoded integer room ids)."""
    if "enum:RoomType" not in vocab:
        raise ValueError("vocab lacks enum:RoomType")
    cat = vocab["enum:RoomType"]
    ids: list[int] = []
    seen: set[str] = set()
    for name in rooms:
        if not isinstance(name, str) or not name:
            raise ValueError(f"invalid enum:RoomType name {name!r}")
        if name in seen:
            raise ValueError(f"duplicate enum:RoomType {name!r}")
        seen.add(name)
        idx = cat.index.get(name, VOCAB_UNK)
        if idx in (VOCAB_PAD, VOCAB_UNK):
            valid = [e for e in cat.entries[2:]]
            raise ValueError(f"unknown enum:RoomType {name!r}; valid: {valid}")
        ids.append(int(idx))
    return tuple(ids)


def potion_eligible_mask(kinds: np.ndarray, in_combat: np.ndarray, room_types: np.ndarray,
                         room_ids: Sequence[int] | np.ndarray) -> np.ndarray:
    """Boolean mask of frames eligible for combat potion exploration: Kind.COMBAT, in_combat, and room in room_ids."""
    return (
        (np.asarray(kinds) == int(Kind.COMBAT))
        & (np.asarray(in_combat) != 0)
        & np.isin(np.asarray(room_types), room_ids)
    )


def sample_potion_mask(samples: Sequence["Sample"], verb_slot: int, actions: int) -> np.ndarray:
    """Boolean mask (B, A) of ``Verb.USE_POTION`` action rows from decoded samples."""
    mask = np.zeros((len(samples), actions), np.bool_)
    use_potion = int(Verb.USE_POTION)
    for i, sample in enumerate(samples):
        n = sample.n_actions
        assert n <= actions
        start = sum(sample.counts[:3])
        mask[i, :n] = sample.raw[start:, verb_slot] == use_potion
    return mask


def encoded_potion_mask(enc: "EncodedBatch", lo: int, hi: int, verb_slot: int, actions: int) -> np.ndarray:
    """Boolean mask (B, A) of ``Verb.USE_POTION`` action rows directly from ``EncodedBatch[lo:hi]``."""
    mask = np.zeros((hi - lo, actions), np.bool_)
    use_potion = int(Verb.USE_POTION)
    counts = enc.counts
    row0 = enc.row0
    raw = enc.raw
    for k in range(lo, hi):
        na = int(counts[k, 3])
        assert na <= actions
        end = int(row0[k + 1])
        mask[k - lo, :na] = raw[end - na:end, verb_slot] == use_potion
    return mask


def batch_potion_mask(batch: Mapping[str, Tensor], verb_slot: int) -> Tensor:
    """Boolean mask (B, A) of ``Verb.USE_POTION`` action rows on a collated batch, static shapes for CUDA graphs."""
    b, a = batch["act_mask"].shape
    start = batch["tok_mask"].numel() + batch["kid_mask"].numel() + batch["var_mask"].numel()
    n = start + b * a
    verb = batch["raw"][:, verb_slot].long()
    return verb.new_full((n + 2,), -1).index_copy(0, batch["dest"], verb)[start:n].view(b, a) == int(Verb.USE_POTION)


def potion_mix_log_probs(logp: Tensor, legal: Tensor, potion_mask: Tensor, epsilon: Tensor) -> Tensor:
    """Log behaviour policy ``q(a) = (1 - eps) * exp(logp(a)) + eps * u_potion(a)`` on eligible rows.

    ``logp``: (B, A) log-probs (0 at illegal entries), ``legal``: (B, A) bool,
    ``potion_mask``: (B, A) bool (``Verb.USE_POTION`` rows), ``epsilon``: (B,) float32 in [0, 1).
    Rows with ``epsilon == 0`` or zero legal potion rows are returned untouched.
    Static shapes, no dynamic Python branching (CUDA-graph-capture-safe), finite gradients everywhere.
    """
    pot_legal = legal & potion_mask
    n_pot = pot_legal.sum(-1, keepdim=True)
    eps = epsilon[:, None]
    active = (eps > 0.0) & (n_pot > 0)
    eff_eps = torch.where(active, eps, torch.zeros_like(eps))
    log_pot = torch.where(
        pot_legal & active,
        eff_eps.clamp_min(1e-30).log() - n_pot.clamp_min(1).float().log(),
        float("-inf"),
    )
    mixed = torch.logaddexp(logp + torch.log1p(-eff_eps), log_pot)
    return torch.where(legal & active, mixed, logp)


def potion_mix_log_probs_numpy(logp: np.ndarray, legal: np.ndarray, potion_mask: np.ndarray,
                               epsilon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host sampler counterpart of :func:`potion_mix_log_probs`.

    Returns ``(logp_mixed, probs_mixed, active_rows)`` with ``active_rows`` shape ``(B,)`` bool.
    """
    pot_legal = legal & potion_mask
    n_pot = pot_legal.sum(1, keepdims=True)
    eps = np.asarray(epsilon, np.float64)[:, None]
    active = (eps > 0.0) & (n_pot > 0)
    active_1d = active[:, 0]
    if not active_1d.any():
        return logp, np.where(legal, np.exp(logp), 0.0), active_1d
    eff_eps = np.where(active, eps, 0.0)
    log_eps = np.full_like(eff_eps, -np.inf)
    np.log(eff_eps, out=log_eps, where=active)
    log_n = np.log(np.maximum(n_pot, 1))
    log_pot = np.where(pot_legal & active, log_eps - log_n, -np.inf)
    mixed = np.logaddexp(logp.astype(np.float64) + np.log1p(-eff_eps), log_pot)
    out_logp = np.where(legal & active, mixed, np.where(legal, logp, 0.0))
    out_probs = np.where(legal, np.exp(out_logp), 0.0)
    return out_logp, out_probs, active_1d
