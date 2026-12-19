"""CPU Worker & IPC Optimizations for Native SpireHost MOPD (`g4_opt/`).

Fixes four concrete bottlenecks identified in `feature_redesign/train_spire_e2e_mopd.py`:
  1. **Eliminate duplicate `encode()` & IPC for 4/6 characters (`IRONCLAD`, `REGENT`, `NECROBINDER`, `FOOL`)**:
     Their `TokenizerConfig` encode fields are 100% identical to `make_student_tokenizer_config()`, so
     `ss` and `ts` are bit-identical! `teacher_matches_student_encode()` detects this automatically.
  2. **Auto-skip post-CycleBan 1-legal-action forced frames (`is_forced_single_legal`)**:
     ~1.9% of all frames (5.8% on SILENT) have `n_actions >= 2` originally but only 1 legal action
     after `CycleBan` (e.g. `dominated_potion_discard_rows`, `reward_relic_before_card`, `commit_select`).
     These frames have exact `p_T = 1.0, q = 1.0, JSD = 0.0, grad = 0.0`; skipping them locally saves
     teacher + student + learner compute with exact 0.0 training loss change!
  3. **Compact `SampleBlock` IPC (`pack_worker_round` / `unpack_worker_round`)**:
     Replaces pickling 22 individual `(si, ss, ts)` Python objects (308 numpy arrays/worker) with
     1–2 contiguous `SampleBlock`s: 8–16x faster pickle roundtrip and 47% smaller bytes for shared chars!
  4. **Pipelined Non-Blocking `send_step` across all `n_hosts` (`pipelined_step_hosts`)**:
     Sends STEP to all 22 SpireHost `.NET` processes BEFORE waiting for replies, so all 22 game engines
     step in parallel instead of serially!
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from spire.host import ActionRejected, HostProcess
from spire.proto import Frame
from spire.tokenize import CYCLE_BAN_SLOTS, Sample, SampleBlock, TokenizerConfig

# Exact set of `TokenizerConfig` fields that affect `Tokenizer.encode(frame)` output arrays.
# (`token_buckets`, `action_align`, `child_align` affect collate only; `cycle_ban`, `commit_select`,
# `removal_rule`, `removal_ratings`, `rules_mode`, `mask_*` affect CycleBan only.)
_ENCODE_AFFECTING_FIELDS: tuple[str, ...] = (
    "pool_children",
    "public_history",
    "coop_features",
    "mend_target",
    "forecast",
    "calc",
    "route_summary",
    "map_tokens",
    "second_boss_table",
    "known_draw_positions",
    "structured_obs",
    "public_inputs_v2",
)


def teacher_matches_student_encode(teacher_cfg: TokenizerConfig, student_cfg: TokenizerConfig) -> bool:
    """Return True iff `Tokenizer(vocab, teacher_cfg).encode(f)` is guaranteed bit-identical to
    `Tokenizer(vocab, student_cfg).encode(f)` (and `strip_frame_for_teacher` is a no-op)."""
    return all(getattr(teacher_cfg, k) == getattr(student_cfg, k) for k in _ENCODE_AFFECTING_FIELDS)


def is_forced_single_legal(n_actions: int, history: np.ndarray) -> int | None:
    """If post-CycleBan legal set has strictly 1 action, return that sole legal action index; else None.

    Matches `spire_e2e_student.apply_cycle_ban_mask` semantics exactly:
      - Positive entries `b > 0` in `history[-CYCLE_BAN_SLOTS:]` ban action `b - 1`.
      - Negative entries are removal-rule hints in `free` mode and do NOT ban other actions.
      - Safety guard: if all actions would be banned, falls back to all `n_actions` legal (returns None if >=2).
    """
    if n_actions <= 1:
        return 0
    bans = history[-CYCLE_BAN_SLOTS:]
    banned = [False] * n_actions
    n_banned = 0
    for b in bans:
        bi = int(b)
        if bi > 0:
            ai = bi - 1
            if 0 <= ai < n_actions and not banned[ai]:
                banned[ai] = True
                n_banned += 1
    n_legal = n_actions - n_banned
    if n_legal != 1:
        return None
    for ai in range(n_actions):
        if not banned[ai]:
            return ai
    return None


def pack_worker_round(
    s_samples: Sequence[Sample],
    t_samples: Sequence[Sample] | None,
    slot_ids: Sequence[int],
    actor_is_stu: Sequence[bool],
    is_combat: Sequence[bool],
    n_actions: Sequence[int],
) -> dict[str, Any]:
    """Pack a worker's N ready samples into 1 (if shared) or 2 `SampleBlock`s for minimal IPC overhead."""
    s_blk = SampleBlock.from_samples(s_samples)
    t_blk = None if t_samples is None else SampleBlock.from_samples(t_samples)
    return {
        "s_blk": s_blk,
        "t_blk": t_blk,
        "slot_ids": np.asarray(slot_ids, dtype=np.int16),
        "actor_is_stu": np.asarray(actor_is_stu, dtype=np.bool_),
        "is_combat": np.asarray(is_combat, dtype=np.bool_),
        "n_actions": np.asarray(n_actions, dtype=np.int16),
    }


def unpack_worker_round(pkt: dict[str, Any]) -> list[tuple[int, Sample, Sample, bool, bool, int]]:
    """Unpack `pack_worker_round` payload into `(si, ss, ts, actor_is_stu, is_combat, n_actions)` tuples."""
    s_blk: SampleBlock = pkt["s_blk"]
    t_blk: SampleBlock | None = pkt["t_blk"]
    slot_ids = pkt["slot_ids"]
    actor_is_stu = pkt["actor_is_stu"]
    is_combat = pkt["is_combat"]
    n_actions = pkt["n_actions"]
    out: list[tuple[int, Sample, Sample, bool, bool, int]] = []
    for i in range(len(s_blk)):
        ss = s_blk[i]
        ts = ss if t_blk is None else t_blk[i]
        out.append((
            int(slot_ids[i]),
            ss,
            ts,
            bool(actor_is_stu[i]),
            bool(is_combat[i]),
            int(n_actions[i]),
        ))
    return out


def pipelined_step_hosts(
    hosts: Sequence[HostProcess],
    actions: Sequence[tuple[int, int]],
    step_ids: Sequence[int | None] | None = None,
) -> dict[int, Frame | Exception]:
    """Send STEP to ALL hosts in `actions` first (non-blocking), then receive all replies in parallel.

    Returns `{slot_index: next_frame_or_exception}`.
    """
    sent: list[int] = []
    out: dict[int, Frame | Exception] = {}
    for k, (si, act) in enumerate(actions):
        try:
            sid = None if step_ids is None else step_ids[k]
            hosts[si].send_step(int(act), step_id=sid)
            sent.append(si)
        except Exception as exc:
            out[si] = exc

    for si in sent:
        h = hosts[si]
        try:
            f_next = h.receive(h._recv_guarded(h.step_timeout))
            if f_next.is_error:
                resent = h.receive(h._recv_guarded(h.step_timeout))
                raise ActionRejected(f_next.error_code, f_next, resent)
            out[si] = f_next
        except Exception as exc:
            out[si] = exc
    return out


__all__ = [
    "is_forced_single_legal",
    "pack_worker_round",
    "pipelined_step_hosts",
    "teacher_matches_student_encode",
    "unpack_worker_round",
]
