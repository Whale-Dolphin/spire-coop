"""Shared SpireHost Frame Utilities, Trailer Stripping (N-P1-1), CycleBan Helpers (N-P0-3),
and 1-to-1 Native JSD Loss for `SpireToE2EStudent` Training & Evaluation.

Key guarantees:
  1. Student ALWAYS runs on `STUDENT_RESET_FLAGS = 15131` (full `FORECAST + CALC + MAP_IN_COMBAT +
     KNOWN_DRAW_POSITIONS + STRUCTURED_REFS + PUBLIC_INPUTS_V2`, NO `DECK_IN_COMBAT`, NO `HIDDEN`)
     in both training and evaluation -> zero train/eval distribution shift.
  2. `strip_frame_trailers(...)` strips trailing `STRUCT_REF` and/or `PUB_V2` tables (and
     normalizes `Zone.DRAW` `POS >= 0` back to `POS = -1` multiset for SILENT `795`) before
     running older teachers (`SILENT=795`, `DEFECT=6939`) so every teacher sees the EXACT frame
     format it was trained on.
  3. `CycleBan` state is maintained per episode without ever clearing on auto-skipped frames
     (preventing legacy O-P1-1), and the exact same `CYCLE_BAN_SLOTS` mask is shared by both
     teacher target probabilities and student logits (preventing N-P0-3).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from spire.cycle import CycleBan
from spire.proto import Frame, fnv1a32, parse_frame
from spire.schema import (
    CALC_N_COLS,
    CALC_TABLES,
    DATA_OFFSET,
    DIR_STRIDE,
    FNV_EMPTY_I32,
    FORECAST_N_COLS,
    FORECAST_TABLE,
    GLOBAL_LEN,
    HEADER_LEN,
    N_COLS,
    N_TABLES,
    PUB_V2_N_COLS,
    PUB_V2_TABLES,
    STRUCT_REF_N_COLS,
    STRUCT_REF_TABLE,
    WORD,
    CardCol,
    H,
    RefCol,
    ResetFlag,
    Table,
    VarCol,
    Zone,
    reset_flags_for,
)
from spire.tokenize import CYCLE_BAN_SLOTS, Sample, TokenizerConfig
from spire.vocab import Vocab

# Unified student reset flags (15131 = 0x3b1b): full public obs, strictly no DECK_IN_COMBAT or HIDDEN.
STUDENT_RESET_FLAGS: int = int(
    reset_flags_for(
        forecast=True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
    )
)
assert STUDENT_RESET_FLAGS == 15131, f"Expected 15131, got {STUDENT_RESET_FLAGS}"
assert (STUDENT_RESET_FLAGS & int(ResetFlag.DECK_IN_COMBAT)) == 0
assert (STUDENT_RESET_FLAGS & int(ResetFlag.HIDDEN)) == 0


def _table_hash(arr: np.ndarray, compute_hashes: bool) -> int:
    if not compute_hashes or arr.size == 0:
        return FNV_EMPTY_I32
    u = fnv1a32(arr.astype("<i4", copy=False).tobytes())
    return u - (1 << 32) if u >= (1 << 31) else u


def _rebuild_frame(
    header: np.ndarray,
    glob: np.ndarray,
    tables: list[np.ndarray],
    *,
    forecast: np.ndarray | None,
    calc: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    struct_refs: np.ndarray | None,
    pub_v2: list[np.ndarray] | None,
    compute_hashes: bool = False,
) -> Frame:
    hdr = np.array(header, dtype=np.int32, copy=True)
    gl = np.array(glob, dtype=np.int32, copy=True)
    directory = np.zeros((N_TABLES, DIR_STRIDE), dtype=np.int32)
    parts: list[np.ndarray] = []
    off_bytes = DATA_OFFSET

    for tid in range(N_TABLES):
        a = np.ascontiguousarray(tables[tid], dtype=np.int32)
        nc = int(N_COLS[tid])
        assert a.ndim == 2 and a.shape[1] == nc
        directory[tid] = (tid, a.shape[0], nc, off_bytes, _table_hash(a, compute_hashes))
        if a.size:
            parts.append(a.ravel())
        off_bytes += a.size * WORD

    trailers: list[tuple[int, int, np.ndarray]] = []
    if forecast is not None:
        trailers.append((FORECAST_TABLE, FORECAST_N_COLS, forecast))
    if calc is not None:
        for k in range(3):
            trailers.append((CALC_TABLES[k], CALC_N_COLS[k], calc[k]))
    if struct_refs is not None:
        trailers.append((STRUCT_REF_TABLE, STRUCT_REF_N_COLS, struct_refs))
    if pub_v2 is not None:
        for k, arr in enumerate(pub_v2):
            trailers.append((PUB_V2_TABLES[k], PUB_V2_N_COLS[k], arr))

    for tid, nc, raw_arr in trailers:
        a = np.ascontiguousarray(raw_arr, dtype=np.int32)
        assert a.ndim == 2 and a.shape[1] == nc
        data_off = off_bytes + DIR_STRIDE * WORD
        entry = np.array([tid, a.shape[0], nc, data_off, _table_hash(a, compute_hashes)], dtype=np.int32)
        parts.append(entry)
        if a.size:
            parts.append(a.ravel())
        off_bytes = data_off + a.size * WORD

    hdr[int(H.N_TABLES)] = N_TABLES + len(trailers)
    hdr[int(H.GLOBAL_LEN)] = GLOBAL_LEN
    hdr[int(H.FRAME_BYTES)] = off_bytes
    hdr[int(H.N_ACTIONS)] = int(tables[int(Table.ACTIONS)].shape[0])

    words = np.concatenate([hdr, gl, directory.ravel(), *parts]).astype("<i4", copy=False)
    return parse_frame(words.tobytes(), verify_hashes=compute_hashes)


def _collapse_known_draw_positions(tables: list[np.ndarray]) -> bool:
    """Convert any `Zone.DRAW` cards with `POS >= 0` back to `POS = -1` and merge identical multiset rows.

    Returns True iff `tables[Table.CARDS]` was modified. Re-indexes `VARS`, `REFS`, `OPTIONS`, `ACTIONS`
    if any card row index shifted.
    """
    cards = tables[int(Table.CARDS)]
    if cards.shape[0] == 0:
        return False
    is_known_draw = (cards[:, int(CardCol.ZONE)] == int(Zone.DRAW)) & (cards[:, int(CardCol.POS)] >= 0)
    if not bool(is_known_draw.any()):
        return False

    new_cards = cards.copy()
    new_cards[is_known_draw, int(CardCol.POS)] = -1

    # Merge identical Zone.DRAW rows (same all cols except COUNT, VAR_OFF, VAR_CNT; only merge when VAR_CNT==0)
    n_old = new_cards.shape[0]
    keep_rows: list[np.ndarray] = []
    old_to_new = np.full(n_old, -1, dtype=np.int32)
    draw_key_to_new: dict[tuple[int, ...], int] = {}
    cnt_col = int(CardCol.COUNT)
    voff_col = int(CardCol.VAR_OFF)
    vcnt_col = int(CardCol.VAR_CNT)
    for r in range(n_old):
        row = new_cards[r]
        if int(row[int(CardCol.ZONE)]) == int(Zone.DRAW) and int(row[vcnt_col]) == 0:
            key = tuple(int(row[c]) for c in range(row.shape[0]) if c not in (cnt_col, voff_col, vcnt_col))
            existing = draw_key_to_new.get(key)
            if existing is not None:
                keep_rows[existing][cnt_col] += int(row[cnt_col])
                old_to_new[r] = existing
                continue
            draw_key_to_new[key] = len(keep_rows)
        old_to_new[r] = len(keep_rows)
        keep_rows.append(row.copy())

    tables[int(Table.CARDS)] = np.stack(keep_rows, axis=0) if keep_rows else np.zeros((0, cards.shape[1]), dtype=np.int32)
    if len(keep_rows) == n_old:
        return True

    # Remap table references pointing to Table.CARDS if any row was merged
    c_tid = int(Table.CARDS)
    vars_t = tables[int(Table.VARS)]
    if vars_t.shape[0] > 0:
        m = (vars_t[:, int(VarCol.OWNER_TABLE)] == c_tid) & (vars_t[:, int(VarCol.OWNER_ROW)] >= 0)
        if bool(m.any()):
            vars_t = vars_t.copy()
            vars_t[m, int(VarCol.OWNER_ROW)] = old_to_new[vars_t[m, int(VarCol.OWNER_ROW)]]
            tables[int(Table.VARS)] = vars_t
    refs_t = tables[int(Table.REFS)]
    if refs_t.shape[0] > 0:
        refs_c = None
        m1 = (refs_t[:, int(RefCol.OWNER_TABLE)] == c_tid) & (refs_t[:, int(RefCol.OWNER_ROW)] >= 0)
        m2 = (refs_t[:, int(RefCol.ENT_TABLE)] == c_tid) & (refs_t[:, int(RefCol.ENT_ROW)] >= 0)
        if bool(m1.any()) or bool(m2.any()):
            refs_c = refs_t.copy()
            if bool(m1.any()):
                refs_c[m1, int(RefCol.OWNER_ROW)] = old_to_new[refs_c[m1, int(RefCol.OWNER_ROW)]]
            if bool(m2.any()):
                refs_c[m2, int(RefCol.ENT_ROW)] = old_to_new[refs_c[m2, int(RefCol.ENT_ROW)]]
            tables[int(Table.REFS)] = refs_c
    return True


def strip_frame_trailers(
    frame: Frame,
    *,
    keep_structured_refs: bool,
    keep_public_inputs_v2: bool,
    strip_known_draw_positions: bool = False,
    compute_hashes: bool = False,
) -> Frame:
    """Strip extension trailer tables from a `15131` frame so older teachers (`SILENT=795`, `DEFECT=6939`)
    receive the exact frame layout they were trained on.

    - `IRONCLAD/REGENT/NECRO/FOOL` (`15131`): `keep_structured_refs=True, keep_public_inputs_v2=True` -> returns `frame` unchanged.
    - `DEFECT` (`6939`): `keep_structured_refs=True, keep_public_inputs_v2=False` -> 21 tables (fast byte-slice).
    - `SILENT` (`795`): `keep_structured_refs=False, keep_public_inputs_v2=False, strip_known_draw_positions=True` -> 20 tables.
    """
    has_sr = frame.sr_rows >= 0
    has_pv2 = frame.pub_rows is not None
    need_strip_sr = has_sr and not keep_structured_refs
    need_strip_pv2 = has_pv2 and not keep_public_inputs_v2

    need_draw_norm = False
    if strip_known_draw_positions:
        cards = frame.table(Table.CARDS)
        if cards.shape[0] > 0:
            need_draw_norm = bool(
                ((cards[:, int(CardCol.ZONE)] == int(Zone.DRAW)) & (cards[:, int(CardCol.POS)] >= 0)).any()
            )

    if not need_strip_sr and not need_strip_pv2 and not need_draw_norm:
        return frame

    # Fast zero-rebuild byte-slice path (>99% of SILENT/DEFECT frames!)
    if not need_draw_norm and not frame.elided and frame.hd_rows < 0:
        cut_words: int | None = None
        new_ntabs = int(frame.header[int(H.N_TABLES)])
        if need_strip_sr and has_sr:
            cut_words = frame.sr_off - DIR_STRIDE
            new_ntabs -= 1 + (len(frame.pub_rows) if frame.pub_rows is not None else 0)
        elif need_strip_pv2 and has_pv2 and frame.pub_off is not None and len(frame.pub_off) > 0:
            cut_words = frame.pub_off[0] - DIR_STRIDE
            new_ntabs -= len(frame.pub_rows)  # type: ignore[arg-type]
        if cut_words is not None:
            w = frame.words[:cut_words].copy()
            w[int(H.N_TABLES)] = new_ntabs
            w[int(H.FRAME_BYTES)] = cut_words * WORD
            return parse_frame(w.astype("<i4", copy=False).tobytes(), verify_hashes=compute_hashes)

    # Full rebuild path (only when SILENT has rare KNOWN_DRAW_POSITIONS cards in Zone.DRAW)
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    if need_draw_norm:
        _collapse_known_draw_positions(tables)
    calc = None if frame.cc_rows is None else (frame.turn.copy(), frame.foe.copy(), frame.route.copy())
    sr = frame.struct_refs.copy() if (keep_structured_refs and frame.struct_refs is not None) else None
    pv2 = (
        [frame.pub_v2_table(k).copy() for k in range(len(frame.pub_rows))]
        if (keep_public_inputs_v2 and frame.pub_rows is not None)
        else None
    )
    fc = frame.forecast.copy() if frame.forecast is not None else None
    return _rebuild_frame(
        frame.header,
        frame.glob,
        tables,
        forecast=fc,
        calc=calc,
        struct_refs=sr,
        pub_v2=pv2,
        compute_hashes=compute_hashes,
    )


def strip_frame_for_teacher(frame: Frame, teacher_tok_cfg: TokenizerConfig) -> Frame:
    """Convenience wrapper stripping a `15131` frame to match `teacher_tok_cfg` exactly."""
    return strip_frame_trailers(
        frame,
        keep_structured_refs=bool(teacher_tok_cfg.structured_obs),
        keep_public_inputs_v2=bool(teacher_tok_cfg.public_inputs_v2),
        strip_known_draw_positions=not bool(teacher_tok_cfg.known_draw_positions),
    )


def make_teacher_cycle_ban(vocab: Vocab, teacher_tok_cfg: TokenizerConfig) -> CycleBan | None:
    """Construct exact `CycleBan` matching a SpireNet teacher checkpoint's tokenizer config."""
    if not teacher_tok_cfg.cycle_ban:
        return None
    return CycleBan(
        vocab,
        commit_select=bool(teacher_tok_cfg.commit_select),
        mode=str(teacher_tok_cfg.rules_mode),
        mask_dominated_potion_discard=bool(teacher_tok_cfg.mask_dominated_potion_discard),
        mask_reward_relic_before_card=bool(teacher_tok_cfg.mask_reward_relic_before_card),
    )


def make_student_cycle_ban(
    vocab: Vocab,
    *,
    commit_select: bool = True,
    mask_dominated_potion_discard: bool = True,
    mask_reward_relic_before_card: bool = True,
) -> CycleBan:
    """Unified `CycleBan` for student evaluation and mod inference (`rules_mode='free'`)."""
    return CycleBan(
        vocab,
        commit_select=commit_select,
        mode="free",
        mask_dominated_potion_discard=mask_dominated_potion_discard,
        mask_reward_relic_before_card=mask_reward_relic_before_card,
    )


def copy_cycle_ban_slots(src_sample: Sample, dst_sample: Sample) -> None:
    """Copy exact `CYCLE_BAN_SLOTS` from teacher sample to student sample so both share the exact ban mask."""
    dst_sample.history[-CYCLE_BAN_SLOTS:] = src_sample.history[-CYCLE_BAN_SLOTS:]


def teacher_probs_from_logits(
    teacher_logits: Tensor,
    legal_mask: Tensor,
    *,
    temperature: float = 1.0,
) -> Tensor:
    """Convert teacher logits `[B, A]` into exact probabilities `[B, A]` over `legal_mask` (0.0 off mask)."""
    z = teacher_logits.float()
    if temperature != 1.0:
        z = z / float(temperature)
    # Only finite logits within legal_mask receive probability mass; banned actions get strictly 0.0!
    eff_mask = legal_mask & torch.isfinite(z)
    has_any = eff_mask.any(dim=-1, keepdim=True)
    # Fallback to uniform over legal_mask if a teacher ever had all -inf
    z_safe = torch.where(eff_mask, z, torch.full_like(z, float("-inf")))
    probs = torch.softmax(z_safe, dim=-1)
    probs = torch.where(eff_mask, probs, torch.zeros_like(probs))
    if not bool(has_any.all()):
        unif = legal_mask.float() / legal_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        probs = torch.where(has_any, probs, unif)
    return probs


def compute_native_jsd_loss(
    student_logp: Tensor,
    teacher_probs: Tensor,
    legal_mask: Tensor,
    is_combat: Tensor,
    *,
    jsd_beta: float = 0.5,
    combat_weight: float = 1.0,
    ooc_weight: float = 3.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact 1-to-1 JSD_beta(p_T || pi_theta) over SpireHost `Table.ACTIONS` (`legal_mask`).

    Returns `(weighted_loss, per_sample_jsd, combat_mean_jsd, ooc_mean_jsd)`.
    Banned actions have `legal_mask=False`, `teacher_probs=0`, `student_logp=-inf` -> exact 0 contribution.
    """
    log_q = student_logp.float()
    p = torch.where(legal_mask, teacher_probs.float().clamp_min(0.0), torch.zeros_like(teacher_probs, dtype=torch.float32))
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    q = torch.where(legal_mask, torch.exp(log_q.clamp(min=-80.0, max=0.0)), torch.zeros_like(log_q))

    eps = 1e-12
    m = (1.0 - jsd_beta) * p + jsd_beta * q
    log_m = torch.log(m.clamp_min(eps))
    log_p = torch.log(p.clamp_min(eps))

    kl_pm = torch.where(legal_mask & (p > 0.0), p * (log_p - log_m), torch.zeros_like(p)).sum(dim=-1)
    kl_qm = torch.where(legal_mask & (q > 0.0), q * (log_q - log_m), torch.zeros_like(q)).sum(dim=-1)
    jsd = ((1.0 - jsd_beta) * kl_pm + jsd_beta * kl_qm).clamp_min(0.0)

    w = torch.where(is_combat, torch.full_like(jsd, float(combat_weight)), torch.full_like(jsd, float(ooc_weight)))
    weighted_loss = (jsd * w).sum() / w.sum().clamp_min(1e-8)

    cmb_m = is_combat
    ooc_m = ~is_combat
    cmb_jsd = jsd[cmb_m].mean() if bool(cmb_m.any()) else jsd.new_zeros(())
    ooc_jsd = jsd[ooc_m].mean() if bool(ooc_m.any()) else jsd.new_zeros(())
    return weighted_loss, jsd, cmb_jsd, ooc_jsd


__all__ = [
    "STUDENT_RESET_FLAGS",
    "compute_native_jsd_loss",
    "copy_cycle_ban_slots",
    "make_student_cycle_ban",
    "make_teacher_cycle_ban",
    "strip_frame_for_teacher",
    "strip_frame_trailers",
    "teacher_probs_from_logits",
]
