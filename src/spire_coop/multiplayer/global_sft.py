"""Supervise B2 directly on raw multiplayer frames, one distribution over host actions.

Features:
  1. Length-bucketed, duplicate-free, reproducible & resumable epoch sampler (`BucketBatchSampler`)
     plus an atomic tokenized dataset cache (`global_sft_cache/1`) with strict invalidation checks
     and preserved raw solver scores.
  2. Periodic BF16 inference checkpoints (`step<k>.pt`, `best.pt`, `final.pt`) and atomic complete
     training resume checkpoints (`resume.pt` with model, optimizer, RNG, sampler, step, LR schedule,
     best metrics, and strict config compatibility checks).
  3. Rich evaluation metrics: CE, outside, in-cand coverage, candidate prob mass, tie-aware Hit@0
     and Hit@0.005 (overall & in-cand), regret (in-cand & pessimistic), gain vs base, with explicit
     denominators and per-seat-count (2 / 3 / 4) breakdown.
  4. Packed B2 forward/backward (`packed_student.py`, keeping dense path intact), BF16 autocast,
     fused AdamW on CUDA, async CPU prefetch with pinned memory & non-blocking H2D, reduced GPU-CPU
     syncs, opt-in `torch.compile`, and a built-in `--profile-steps` profiler.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import math
import random
import time
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from spire.schema import ActionCol, G, Kind, Verb
from spire.tokenize import Sample

from spire_coop.models.global_policy import (
    GlobalFrame,
    GlobalPolicy,
    move_batch_to_device,
    sample_seq_len,
)
from spire_coop.multiplayer.global_data import (
    SCHEMA,
    NpzFrameStore,
    check_label_header,
    finished_episodes,
    iter_label_lines,
    label_score_meta,
    search_point_cap_hits,
)
from spire_coop.multiplayer.global_joint import (
    OOC_SAMPLER_SEED_OFFSET,
    AsyncJointBatchPrefetcher,
    JointBatchSampler,
    OocExample,
    evaluate_ooc,
    joint_objective_from_tensors,
    joint_v3_objective_from_tensors,
    load_ooc_data,
    load_split_manifest,
    ooc_examples_key_hash,
    verify_no_split_leakage,
)
from spire_coop.multiplayer.global_joint import (
    atomic_write_bytes as _atomic_write_bytes,
)
from spire_coop.multiplayer.sft_schedule import SftConfig, _lr_mult, _param_groups_with_wd, split_by_episode
from spire_coop.multiplayer.v3_training import (
    V3_PROMPT_SAMPLER_SEED_OFFSET,
    AsyncCombatPromptBatchPrefetcher,
    CombatPromptBatchSampler,
    V3PromptExample,
    build_v3_prompt_target_probs_cpu,
    combat_budget_objective_from_tensors,
    evaluate_v3_prompts,
    load_v3_prompt_data,
    resolve_v3_prompt_budget,
    split_v3_prompt_examples,
    v3_prompt_examples_key_hash,
)

CACHE_FORMAT = "global_sft_cache/1"
RESUME_FORMAT = "team_global_b2_resume/1"
TIE_EPS = 1e-12
HIT005_TOL = 0.005


# ---------------------------------------------------------------- data & tokenized cache


@dataclass
class RawRecord:
    """Tokenized solver frame with RAW (unadjusted) candidate scores preserved."""

    frame: GlobalFrame
    actions: np.ndarray  # [C] int64 host action ids
    raw_scores: np.ndarray  # [C] float64 raw solver score_mean
    cand_is_potion: np.ndarray  # [C] bool
    solver_fight_potion_penalty: float
    score_def: str
    base_action: int  # host action id, or -1
    n_seats: int
    seed: str
    step: int
    seq_len: int


@dataclass
class Example:
    frame: GlobalFrame
    actions: np.ndarray
    scores: np.ndarray
    meta: dict
    raw_scores: np.ndarray | None = None
    seq_len: int = 0


def atomic_torch_save(payload: Any, path: Path) -> None:
    _atomic_write_bytes(path, lambda f: torch.save(payload, f))


def compute_cache_fingerprint(
    policy: GlobalPolicy,
    dirs: Sequence[Path],
    *,
    exclude_path: Path | None = None,
    extra_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict fingerprint of shard files, vocab, tokenizer config, and GlobalPolicy.encode source."""
    excl = Path(exclude_path).resolve() if exclude_path is not None else None
    shard_entries = []
    for d in sorted(Path(p).resolve() for p in dirs):
        files = []
        candidates = [
            d / "summary.json.done.jsonl",
            d / "labels.jsonl",
            d / "summary.json",
            *sorted(d.glob("*.npz")),
        ]
        seen: set[str] = set()
        for fp in candidates:
            if fp.name in seen or not fp.is_file():
                continue
            if excl is not None and fp.resolve() == excl:
                continue
            seen.add(fp.name)
            st = fp.stat()
            files.append({"name": fp.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
        shard_entries.append({"dir": str(d), "files": files})
    encode_src = inspect.getsource(GlobalPolicy.encode)
    tok_cfg = dataclasses.asdict(policy.tok.config) if dataclasses.is_dataclass(policy.tok.config) else {}
    body: dict[str, Any] = {
        "cache_format": CACHE_FORMAT,
        "game_version": str(policy.vocab.game_version),
        "vocab_hash": int(policy.vocab.hash),
        "tok_config": tok_cfg,
        "tok_raw_width": int(policy.tok.layout.width),
        "promote_powers": bool(policy.promote_powers),
        "encode_sha256": hashlib.sha256(encode_src.encode("utf-8")).hexdigest(),
        "shards": shard_entries,
    }
    if extra_fingerprint is not None:
        body["extra_fingerprint"] = extra_fingerprint
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    return {"digest": digest, "detail": body}


def _load_raw_from_shards(policy: GlobalPolicy, dirs: Sequence[Path]) -> tuple[list[RawRecord], Counter]:
    records: list[RawRecord] = []
    counts: Counter = Counter()
    seeds: set[str] = set()
    promote_powers = policy.promote_powers
    for root in sorted(Path(p).resolve() for p in dirs):
        done = finished_episodes(root)
        if seeds.intersection(done):
            raise ValueError(f"duplicate episode across shards: {root}")
        seeds.update(done)
        caps = search_point_cap_hits(root)
        frames = NpzFrameStore(root)
        for _, record in iter_label_lines([root / "labels.jsonl"]):
            seed, step = str(record["seed"]), int(record["step_id"])
            if seed not in done:
                counts["unfinished"] += 1
                continue
            check_label_header(
                record, game_version=str(policy.vocab.game_version), vocab_hash=int(policy.vocab.hash)
            )
            if record["schema"] != SCHEMA:
                raise ValueError("expected solver labels")
            meta = label_score_meta(record)
            cap = meta.get("fight_cap_hits", caps.get((seed, step)))
            if cap != 0:
                counts["unlinked" if cap is None else "capped"] += 1
                continue
            raw = frames.get(record["frame_ref"])
            n_seats = int(record["n_seats"])
            if raw.step_id != step or int(raw.gvals[int(G.N_SEATS)]) != n_seats:
                raise ValueError(f"misaligned frame for {seed}/{step}")
            cands = record["candidates"]
            ids = np.array([c["host_action"] for c in cands], dtype=np.int64)
            raw_scores = np.array([c["score_mean"] for c in cands], dtype=np.float64)
            if (
                not len(ids)
                or len(set(ids.tolist())) != len(ids)
                or np.any(ids < 0)
                or np.any(ids >= raw.n_actions)
                or not np.isfinite(raw_scores).all()
                or not np.array_equal(raw.actions[ids, int(ActionCol.SEAT)], [c["seat"] for c in cands])
            ):
                raise ValueError(f"invalid candidates for {seed}/{step}")
            frame = policy.encode(raw)
            if not frame.legal[ids].all():
                counts["masked_candidate"] += 1
                continue
            cand_is_potion = (raw.actions[ids, int(ActionCol.VERB)] == int(Verb.USE_POTION)).astype(np.bool_)
            base = record.get("base")
            base_action = (
                int(base["host_action"])
                if isinstance(base, dict) and base.get("host_action") is not None
                else -1
            )
            records.append(
                RawRecord(
                    frame=frame,
                    actions=ids,
                    raw_scores=raw_scores,
                    cand_is_potion=cand_is_potion,
                    solver_fight_potion_penalty=float(meta["solver_fight_potion_penalty"]),
                    score_def=str(meta["score_def"]),
                    base_action=base_action,
                    n_seats=n_seats,
                    seed=seed,
                    step=step,
                    seq_len=sample_seq_len(frame.sample, promote_powers=promote_powers),
                )
            )
    return records, counts


def save_tokenized_cache(
    cache_path: Path,
    records: Sequence[RawRecord],
    raw_counts: Counter,
    fingerprint: dict[str, Any],
) -> None:
    """Save tokenized RawRecords + raw scores into a single atomic uncompressed .npz file."""
    n = len(records)
    raw_w = int(records[0].frame.sample.raw.shape[1]) if n else 0
    hist_w = int(records[0].frame.sample.history.shape[0]) if n else 0
    has_ban = any(r.frame.sample.ban_cards is not None for r in records)

    types_cat = np.concatenate([r.frame.sample.types for r in records]) if n else np.zeros(0, dtype=np.int8)
    raw_cat = (
        np.concatenate([r.frame.sample.raw for r in records], axis=0)
        if n
        else np.zeros((0, raw_w), dtype=np.int16)
    )
    rel_cat = (
        np.concatenate([r.frame.sample.rel for r in records], axis=0)
        if n
        else np.zeros((0, 3), dtype=np.int16)
    )
    edges_parts = [r.frame.sample.edges for r in records if len(r.frame.sample.edges)]
    edges_cat = np.concatenate(edges_parts, axis=0) if edges_parts else np.zeros((0, 3), dtype=np.int16)
    cond_mat = (
        np.stack([r.frame.sample.cond for r in records], axis=0) if n else np.zeros((0, 6), dtype=np.int16)
    )
    counts_mat = np.array([r.frame.sample.counts for r in records], dtype=np.int32).reshape(n, 4)
    hist_mat = (
        np.stack([r.frame.sample.history for r in records], axis=0)
        if n
        else np.zeros((0, hist_w), dtype=np.int16)
    )

    row_off = np.zeros(n + 1, dtype=np.int64)
    edge_off = np.zeros(n + 1, dtype=np.int64)
    legal_off = np.zeros(n + 1, dtype=np.int64)
    cand_off = np.zeros(n + 1, dtype=np.int64)
    if n:
        np.cumsum([int(sum(r.frame.sample.counts)) for r in records], out=row_off[1:])
        np.cumsum([int(r.frame.sample.edges.shape[0]) for r in records], out=edge_off[1:])
        np.cumsum([int(len(r.frame.legal)) for r in records], out=legal_off[1:])
        np.cumsum([int(len(r.actions)) for r in records], out=cand_off[1:])

    legal_cat = (
        np.concatenate([r.frame.legal.astype(np.bool_) for r in records])
        if n
        else np.zeros(0, dtype=np.bool_)
    )
    actions_cat = np.concatenate([r.actions for r in records]) if n else np.zeros(0, dtype=np.int64)
    scores_cat = np.concatenate([r.raw_scores for r in records]) if n else np.zeros(0, dtype=np.float64)
    potion_cat = np.concatenate([r.cand_is_potion for r in records]) if n else np.zeros(0, dtype=np.bool_)

    ban_off = np.zeros(n + 1, dtype=np.int64)
    ban_present = np.zeros(n, dtype=np.bool_)
    if has_ban:
        ban_parts = []
        for i, r in enumerate(records):
            bc = r.frame.sample.ban_cards
            if bc is not None:
                ban_present[i] = True
                ban_parts.append(bc)
                ban_off[i + 1] = ban_off[i] + len(bc)
            else:
                ban_off[i + 1] = ban_off[i]
        ban_cat = np.concatenate(ban_parts) if ban_parts else np.zeros(0, dtype=np.int16)
    else:
        ban_cat = np.zeros(0, dtype=np.int16)

    meta_obj = {
        "cache_format": CACHE_FORMAT,
        "fingerprint": fingerprint["digest"],
        "fingerprint_detail": fingerprint["detail"],
        "raw_counts": dict(raw_counts),
        "n_records": n,
        "meta_rows": [
            [
                r.seed,
                r.step,
                r.n_seats,
                r.base_action,
                r.solver_fight_potion_penalty,
                r.score_def,
                r.seq_len,
            ]
            for r in records
        ],
    }
    meta_bytes = np.frombuffer(json.dumps(meta_obj).encode("utf-8"), dtype=np.uint8)

    arrays = {
        "meta_json": meta_bytes,
        "types": types_cat,
        "raw": raw_cat,
        "rel": rel_cat,
        "edges": edges_cat,
        "cond": cond_mat,
        "counts": counts_mat,
        "history": hist_mat,
        "row_off": row_off,
        "edge_off": edge_off,
        "legal": legal_cat,
        "legal_off": legal_off,
        "actions": actions_cat,
        "raw_scores": scores_cat,
        "cand_is_potion": potion_cat,
        "cand_off": cand_off,
        "ban_cards": ban_cat,
        "ban_off": ban_off,
        "ban_present": ban_present,
    }
    _atomic_write_bytes(cache_path, lambda f: np.savez(f, **arrays))


def load_tokenized_cache(
    cache_path: Path,
    expected_fingerprint: dict[str, Any],
) -> tuple[list[RawRecord], Counter] | None:
    """Load tokenized RawRecords if cache exists and fingerprint matches; return None on miss/invalid."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as z:
            meta_obj = json.loads(z["meta_json"].tobytes().decode("utf-8"))
            if meta_obj.get("cache_format") != CACHE_FORMAT:
                return None
            if meta_obj.get("fingerprint") != expected_fingerprint["digest"]:
                return None
            n = int(meta_obj["n_records"])
            types_cat = np.array(z["types"], copy=True)
            raw_cat = np.array(z["raw"], copy=True)
            rel_cat = np.array(z["rel"], copy=True)
            edges_cat = np.array(z["edges"], copy=True)
            cond_mat = np.array(z["cond"], copy=True)
            counts_mat = np.array(z["counts"], copy=True)
            hist_mat = np.array(z["history"], copy=True)
            row_off = z["row_off"]
            edge_off = z["edge_off"]
            legal_cat = np.array(z["legal"], copy=True)
            legal_off = z["legal_off"]
            actions_cat = np.array(z["actions"], copy=True)
            scores_cat = np.array(z["raw_scores"], copy=True)
            potion_cat = np.array(z["cand_is_potion"], copy=True)
            cand_off = z["cand_off"]
            ban_cat = np.array(z["ban_cards"], copy=True)
            ban_off = z["ban_off"]
            ban_present = z["ban_present"]
            meta_rows = meta_obj["meta_rows"]
            if len(meta_rows) != n:
                return None

            def _valid_off(off: np.ndarray, total_len: int) -> bool:
                return (
                    off.ndim == 1
                    and len(off) == n + 1
                    and int(off[0]) == 0
                    and int(off[-1]) == int(total_len)
                    and bool(np.all(off[1:] >= off[:-1]))
                )

            if not (
                len(cond_mat) == n
                and len(counts_mat) == n
                and len(hist_mat) == n
                and len(ban_present) == n
                and len(raw_cat) == len(types_cat)
                and len(rel_cat) == len(types_cat)
                and len(scores_cat) == len(actions_cat)
                and len(potion_cat) == len(actions_cat)
                and _valid_off(row_off, len(types_cat))
                and _valid_off(edge_off, len(edges_cat))
                and _valid_off(legal_off, len(legal_cat))
                and _valid_off(cand_off, len(actions_cat))
                and _valid_off(ban_off, len(ban_cat))
                and (n == 0 or np.array_equal(np.diff(row_off), counts_mat.sum(axis=1)))
            ):
                return None
            records: list[RawRecord] = []
            for i in range(n):
                r0, r1 = int(row_off[i]), int(row_off[i + 1])
                e0, e1 = int(edge_off[i]), int(edge_off[i + 1])
                l0, l1 = int(legal_off[i]), int(legal_off[i + 1])
                c0, c1 = int(cand_off[i]), int(cand_off[i + 1])
                bc = ban_cat[int(ban_off[i]) : int(ban_off[i + 1])] if bool(ban_present[i]) else None
                sample = Sample(
                    types=types_cat[r0:r1],
                    raw=raw_cat[r0:r1],
                    rel=rel_cat[r0:r1],
                    edges=edges_cat[e0:e1],
                    cond=cond_mat[i],
                    counts=tuple(int(x) for x in counts_mat[i]),
                    history=hist_mat[i],
                    ban_cards=bc,
                )
                seed, step, n_seats, base_action, sol_pot, score_def, seq_len = meta_rows[i]
                records.append(
                    RawRecord(
                        frame=GlobalFrame(sample, legal_cat[l0:l1]),
                        actions=actions_cat[c0:c1],
                        raw_scores=scores_cat[c0:c1],
                        cand_is_potion=potion_cat[c0:c1],
                        solver_fight_potion_penalty=float(sol_pot),
                        score_def=str(score_def),
                        base_action=int(base_action),
                        n_seats=int(n_seats),
                        seed=str(seed),
                        step=int(step),
                        seq_len=int(seq_len),
                    )
                )
            return records, Counter({k: int(v) for k, v in meta_obj.get("raw_counts", {}).items()})
    except Exception:
        return None


def prepare_examples(
    records: Sequence[RawRecord],
    raw_counts: Counter,
    *,
    potion_cand_penalty: float = 0.02,
    v2_score_map: str = "native",
    min_score_spread: float = 1e-6,
) -> tuple[list[Example], Counter]:
    """Apply score adjustments & flat filtering on RawRecords without mutating cached raw_scores."""
    if v2_score_map not in ("native", "clip0"):
        raise ValueError(f"v2_score_map must be native or clip0, got {v2_score_map}")
    counts = Counter(raw_counts)
    examples: list[Example] = []
    for r in records:
        scores = r.raw_scores.astype(np.float64, copy=True)
        if r.solver_fight_potion_penalty == 0.0 and potion_cand_penalty != 0.0:
            scores -= float(potion_cand_penalty) * r.cand_is_potion
        if v2_score_map == "clip0" and r.score_def == "team_fight_v2":
            scores = np.maximum(scores, 0.0)
        if float(np.ptp(scores)) < float(min_score_spread):
            counts["flat"] += 1
            continue
        examples.append(
            Example(
                frame=r.frame,
                actions=r.actions,
                scores=scores,
                raw_scores=r.raw_scores,
                seq_len=r.seq_len,
                meta={
                    "seed": r.seed,
                    "step": r.step,
                    "n_seats": r.n_seats,
                    "base_action": r.base_action,
                    "score_def": r.score_def,
                },
            )
        )
        counts["kept"] += 1
    return examples, counts


def load_data(
    policy: GlobalPolicy,
    dirs: Sequence[Path],
    *,
    cache_path: Path | None = None,
    potion_cand_penalty: float = 0.02,
    v2_score_map: str = "native",
    min_score_spread: float = 1e-6,
    cache_info: dict[str, Any] | None = None,
    extra_fingerprint: dict[str, Any] | None = None,
) -> tuple[list[Example], Counter]:
    """Load and tokenize shard dirs (optionally backed by an invalidated tokenized cache)."""
    if v2_score_map not in ("native", "clip0"):
        raise ValueError(f"v2_score_map must be native or clip0, got {v2_score_map}")
    fp = (
        compute_cache_fingerprint(policy, dirs, exclude_path=cache_path, extra_fingerprint=extra_fingerprint)
        if cache_path is not None
        else None
    )
    loaded = load_tokenized_cache(cache_path, fp) if (cache_path is not None and fp is not None) else None
    if loaded is not None:
        records, raw_counts = loaded
        hit = True
    else:
        records, raw_counts = _load_raw_from_shards(policy, dirs)
        hit = False
        if cache_path is not None and fp is not None:
            save_tokenized_cache(cache_path, records, raw_counts, fp)
    if cache_info is not None:
        cache_info.update(
            {
                "cache_path": str(cache_path) if cache_path is not None else None,
                "cache_hit": hit,
                "fingerprint": fp["digest"] if fp is not None else None,
                "raw_records": len(records),
            }
        )
    return prepare_examples(
        records,
        raw_counts,
        potion_cand_penalty=potion_cand_penalty,
        v2_score_map=v2_score_map,
        min_score_spread=min_score_spread,
    )


# ---------------------------------------------------------------- length-bucketed resumable sampler


class BucketBatchSampler:
    """Length-bucketed, duplicate-free, deterministic & resumable batch sampler.

    - Within each epoch, builds a megabatch length-bucketed permutation of `0..n-1` (every index
      appears exactly once), then shuffles the full batches so long and short batches interleave.
    - Across an epoch boundary (when fewer than `batch_size` items remain), picks the missing items
      from the next epoch WITHOUT overlapping `rem` AND removes them from the next epoch's pool,
      fixing the cross-epoch double-sampling bug in `_epoch_batch_sampler`.
    - `snapshot()` returns an O(1) immutable tuple for async prefetch alignment; `state_dict()` /
      `load_state_dict()` restore exact future batches from any step.
    """

    VERSION = 1

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        seed: int = 0,
        bucket_mult: int = 16,
    ) -> None:
        if len(lengths) == 0:
            raise ValueError("lengths must be non-empty")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if bucket_mult < 0:
            raise ValueError(f"bucket_mult must be >= 0, got {bucket_mult}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")
        self.lengths = np.array(lengths, dtype=np.int64, copy=True)
        self.n = int(len(self.lengths))
        self.batch_size = int(batch_size)
        self.k = min(self.batch_size, self.n)
        self.seed = int(seed)
        self.bucket_mult = int(bucket_mult)
        self.epoch = 0
        self.pos = 0
        self.steps_yielded = 0
        self._order: np.ndarray = self._build_epoch(self.epoch)

    def _bucket_arrange(self, perm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.bucket_mult <= 1 or len(perm) <= self.k:
            out = perm.astype(np.int64, copy=True)
            out.flags.writeable = False
            return out
        mega = max(self.k, self.bucket_mult * self.k)
        chunks: list[np.ndarray] = []
        tail = np.zeros(0, dtype=np.int64)
        for lo in range(0, len(perm), mega):
            block = perm[lo : lo + mega]
            order = np.argsort(self.lengths[block], kind="mergesort")
            block = block[order]
            n_full = (len(block) // self.k) * self.k
            for b0 in range(0, n_full, self.k):
                chunks.append(block[b0 : b0 + self.k])
            if n_full < len(block):
                tail = np.concatenate([tail, block[n_full:]]) if len(tail) else block[n_full:]
        if len(tail) >= self.k:
            order = np.argsort(self.lengths[tail], kind="mergesort")
            tail = tail[order]
            n_full = (len(tail) // self.k) * self.k
            for b0 in range(0, n_full, self.k):
                chunks.append(tail[b0 : b0 + self.k])
            tail = tail[n_full:]
        if chunks:
            perm_c = rng.permutation(len(chunks))
            ordered_chunks = [chunks[int(i)] for i in perm_c]
            out = np.concatenate(ordered_chunks + ([tail] if len(tail) else []))
        else:
            out = tail.copy()
        out.flags.writeable = False
        return out

    def _build_epoch(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, int(epoch)])
        perm = rng.permutation(self.n).astype(np.int64, copy=False)
        out = self._bucket_arrange(perm, rng)
        assert len(out) == self.n
        return out

    def __iter__(self):
        return self

    def __next__(self) -> list[int]:
        rem_len = len(self._order) - self.pos
        if rem_len >= self.k:
            batch = self._order[self.pos : self.pos + self.k].tolist()
            self.pos += self.k
            if self.pos == len(self._order):
                self.epoch += 1
                self._order = self._build_epoch(self.epoch)
                self.pos = 0
            self.steps_yielded += 1
            return batch

        rem = self._order[self.pos :]
        need = self.k - len(rem)
        self.epoch += 1
        rng = np.random.default_rng([self.seed, int(self.epoch)])
        raw_perm = rng.permutation(self.n).astype(np.int64, copy=False)
        rem_set = set(rem.tolist())
        avail_mask = np.array([int(x) not in rem_set for x in raw_perm], dtype=np.bool_)
        avail_pos = np.flatnonzero(avail_mask)
        if len(avail_pos) < need:
            raise RuntimeError("insufficient unique items to form boundary batch")
        if self.bucket_mult > 1 and len(rem) > 0:
            # Prefer length-matched candidates from the new epoch while keeping determinism
            target_len = float(np.median(self.lengths[rem]))
            dists = np.abs(self.lengths[raw_perm[avail_pos]].astype(np.float64) - target_len)
            pick_rel = np.argsort(dists, kind="mergesort")[:need]
            pick_pos = np.sort(avail_pos[pick_rel])
        else:
            pick_pos = avail_pos[:need]
        extra = raw_perm[pick_pos]
        keep_mask = np.ones(len(raw_perm), dtype=np.bool_)
        keep_mask[pick_pos] = False
        remaining_perm = raw_perm[keep_mask]
        # Re-bucket the remaining n - need items cleanly so epoch >= 1 keeps full bucketing alignment!
        if len(remaining_perm) == 0:
            self.epoch += 1
            self._order = self._build_epoch(self.epoch)
        else:
            self._order = self._bucket_arrange(remaining_perm, rng)
        self.pos = 0
        self.steps_yielded += 1
        return np.concatenate([rem, extra]).tolist()

    def snapshot(self) -> tuple[int, int, int, np.ndarray]:
        """O(1) immutable state snapshot (safe to hold in async prefetch queue)."""
        return (self.epoch, self.pos, self.steps_yielded, self._order)

    def state_dict_from_snapshot(self, snap: tuple[int, int, int, np.ndarray]) -> dict[str, Any]:
        epoch, pos, steps_yielded, order = snap
        return {
            "version": self.VERSION,
            "n": self.n,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "bucket_mult": self.bucket_mult,
            "epoch": int(epoch),
            "pos": 0,
            "steps_yielded": int(steps_yielded),
            "remaining_order": order[pos:].tolist(),
        }

    def state_dict(self) -> dict[str, Any]:
        return self.state_dict_from_snapshot(self.snapshot())

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != self.VERSION:
            raise ValueError(f"unsupported sampler state version: {state.get('version')}")
        for k in ("n", "batch_size", "seed", "bucket_mult"):
            if int(state[k]) != getattr(self, k):
                raise ValueError(
                    f"sampler state mismatch for {k}: ckpt={state[k]} vs current={getattr(self, k)}"
                )
        epoch = int(state["epoch"])
        steps_yielded = int(state["steps_yielded"])
        if epoch < 0 or steps_yielded < 0:
            raise ValueError(
                f"invalid negative sampler counters: epoch={epoch}, steps_yielded={steps_yielded}"
            )
        rem = np.array(state["remaining_order"], dtype=np.int64, copy=True)
        if rem.ndim != 1 or not (1 <= len(rem) <= self.n):
            raise ValueError(f"invalid remaining_order length {len(rem)} for n={self.n}")
        if int(rem.min()) < 0 or int(rem.max()) >= self.n or len(set(rem.tolist())) != len(rem):
            raise ValueError("remaining_order contains out-of-range or duplicate indices")
        rem.flags.writeable = False
        self.epoch = epoch
        self.steps_yielded = steps_yielded
        self._order = rem
        self.pos = 0


# ---------------------------------------------------------------- batch preparation & async prefetch


def build_target_scores_cpu(
    examples: Sequence[Example],
    max_actions: int,
    beta: float,
    *,
    pin_memory: bool = False,
) -> torch.Tensor:
    if not (math.isfinite(beta) and beta > 0.0):
        raise ValueError(f"beta must be finite and > 0, got {beta}")
    scores = np.full((len(examples), int(max_actions)), -np.inf, dtype=np.float32)
    inv_beta = 1.0 / float(beta)
    for row, e in enumerate(examples):
        # Clamp finite scaled scores to >= -1e9 so extreme tiny beta never overflows float32 to -inf
        scaled = np.maximum((e.scores - e.scores.max()) * inv_beta, -1e9)
        scores[row, e.actions] = scaled.astype(np.float32)
    t = torch.from_numpy(scores)
    return t.pin_memory() if pin_memory else t


class AsyncBatchPrefetcher:
    """Single-worker background CPU collation/pinning with O(1) exact per-step sampler snapshots."""

    def __init__(
        self,
        policy: GlobalPolicy,
        examples: Sequence[Example],
        sampler: BucketBatchSampler,
        *,
        beta: float,
        prefetch: int = 2,
        pin_memory: bool = False,
        max_batches: int | None = None,
    ) -> None:
        self.policy = policy
        self.examples = examples
        self.sampler = sampler
        self.beta = float(beta)
        self.prefetch = max(0, int(prefetch))
        self.pin_memory = bool(pin_memory)
        self.max_batches = None if max_batches is None else max(0, int(max_batches))
        self._submitted = 0
        self._closed = False
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="global_sft_prefetch")
            if self.prefetch > 0
            else None
        )
        self._q: deque[tuple[Future, tuple[int, int, int, np.ndarray]]] = deque()

    def _prepare(self, idxs: list[int]):
        t0 = time.perf_counter()
        part = [self.examples[i] for i in idxs]
        batch, meta = self.policy.collate([e.frame for e in part], pin_memory=self.pin_memory)
        target = build_target_scores_cpu(
            part, int(batch["act_mask"].shape[1]), self.beta, pin_memory=self.pin_memory
        )
        return batch, meta, target, time.perf_counter() - t0

    def _enqueue_one(self) -> None:
        assert self._pool is not None
        if self.max_batches is not None and self._submitted >= self.max_batches:
            return
        idxs = next(self.sampler)
        snap = self.sampler.snapshot()
        fut = self._pool.submit(self._prepare, idxs)
        self._q.append((fut, snap))
        self._submitted += 1

    def next_batch(self):
        if self._closed:
            raise RuntimeError("AsyncBatchPrefetcher is closed")
        if self._pool is None:
            idxs = next(self.sampler)
            snap = self.sampler.snapshot()
            batch, meta, target, collate_s = self._prepare(idxs)
            return batch, meta, target, snap, collate_s
        while len(self._q) < self.prefetch and (
            self.max_batches is None or self._submitted < self.max_batches
        ):
            self._enqueue_one()
        if not self._q:
            self._enqueue_one()
        fut, snap = self._q.popleft()
        # Keep the worker busy preparing the next batch while main thread trains on current
        self._enqueue_one()
        batch, meta, target, collate_s = fut.result()
        return batch, meta, target, snap, collate_s

    def close(self) -> None:
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
            self._q.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


# ---------------------------------------------------------------- objective & rich metrics


def objective_from_tensors(
    logits: torch.Tensor,
    target: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode not in ("full", "cand"):
        raise ValueError(f"unsupported ce mode: {mode!r}")
    if logits.ndim != 2 or tuple(logits.shape) != tuple(target.shape):
        raise ValueError(
            f"logits/target shape mismatch: logits={tuple(logits.shape)} vs target={tuple(target.shape)}"
        )
    logits_f = logits.float()
    candidates = torch.isfinite(target)
    predicted = logits_f.argmax(-1, keepdim=True)
    outside = ~candidates.gather(1, predicted)
    logits_ce = logits_f.masked_fill(~candidates, -torch.inf) if mode == "cand" else logits_f
    logp = logits_ce.log_softmax(-1).masked_fill(~candidates, 0.0)
    ce = -(target.softmax(-1) * logp).sum(-1).mean()
    return ce, outside.float().mean()


def objective(
    policy: GlobalPolicy, examples: Sequence[Example], beta: float, mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = policy.logits([e.frame for e in examples])
    target = build_target_scores_cpu(examples, int(logits.shape[1]), beta, pin_memory=False).to(logits.device)
    return objective_from_tensors(logits, target, mode)


class _MetricBucket:
    def __init__(self) -> None:
        self.n = 0
        self.n_in = 0
        self.n_out = 0
        self.n_gain = 0
        self.ce_sum = 0.0
        self.cand_prob_mass_sum = 0.0
        self.hit0_sum = 0.0
        self.hit005_sum = 0.0
        self.regret_in_sum = 0.0
        self.regret_pess_sum = 0.0
        self.gain_vs_base_sum = 0.0

    def add(
        self,
        *,
        ce: float,
        cand_prob_mass: float,
        in_cand: bool,
        hit0: float,
        hit005: float,
        regret_in: float | None,
        regret_pess: float,
        gain_vs_base: float | None,
    ) -> None:
        self.n += 1
        self.ce_sum += ce
        self.cand_prob_mass_sum += cand_prob_mass
        self.regret_pess_sum += regret_pess
        if in_cand:
            self.n_in += 1
            self.hit0_sum += hit0
            self.hit005_sum += hit005
            assert regret_in is not None
            self.regret_in_sum += regret_in
            if gain_vs_base is not None:
                self.n_gain += 1
                self.gain_vs_base_sum += gain_vs_base
        else:
            self.n_out += 1

    def finalize(self) -> dict[str, Any]:
        if self.n == 0:
            return {
                "ce": None,
                "outside": None,
                "in_cand_rate": None,
                "cand_prob_mass": None,
                "hit_tie0": None,
                "hit_tie005": None,
                "hit_tie0_in_cand": None,
                "hit_tie005_in_cand": None,
                "regret_in_cand": None,
                "regret_pess": None,
                "gain_vs_base_in_cand": None,
                "n": 0,
                "n_in_cand": 0,
                "n_out_of_cand": 0,
                "n_gain_vs_base": 0,
            }
        return {
            "ce": self.ce_sum / self.n,
            "outside": self.n_out / self.n,
            "in_cand_rate": self.n_in / self.n,
            "cand_prob_mass": self.cand_prob_mass_sum / self.n,
            "hit_tie0": self.hit0_sum / self.n,
            "hit_tie005": self.hit005_sum / self.n,
            "hit_tie0_in_cand": (self.hit0_sum / self.n_in) if self.n_in > 0 else None,
            "hit_tie005_in_cand": (self.hit005_sum / self.n_in) if self.n_in > 0 else None,
            "regret_in_cand": (self.regret_in_sum / self.n_in) if self.n_in > 0 else None,
            "regret_pess": self.regret_pess_sum / self.n,
            "gain_vs_base_in_cand": (self.gain_vs_base_sum / self.n_gain) if self.n_gain > 0 else None,
            "n": self.n,
            "n_in_cand": self.n_in,
            "n_out_of_cand": self.n_out,
            "n_gain_vs_base": self.n_gain,
        }


class EvalMetricsAccumulator:
    """Computes CE, outside, coverage, tie-aware Hit@0 / Hit@0.005, regret (in-cand & pess),
    gain vs base, and exact denominators overall + per seat count (2 / 3 / 4)."""

    def __init__(self) -> None:
        self.overall = _MetricBucket()
        self.by_seats: dict[str, _MetricBucket] = {}

    def update(self, logits: torch.Tensor, examples: Sequence[Example], beta: float, mode: str) -> None:
        if mode not in ("full", "cand"):
            raise ValueError(f"unsupported ce mode: {mode!r}")
        if logits.ndim != 2 or int(logits.shape[0]) != len(examples):
            raise ValueError(
                f"logits batch size {tuple(logits.shape)} does not match {len(examples)} examples"
            )
        if len(examples) == 0:
            return
        logits_f = logits.detach().float().cpu()
        target = build_target_scores_cpu(examples, int(logits_f.shape[1]), beta, pin_memory=False)
        candidates = torch.isfinite(target)
        # Full policy distribution (over all legal actions) for coverage mass and greedy prediction
        full_probs = logits_f.softmax(-1)
        cand_mass = (full_probs * candidates.float()).sum(-1).tolist()
        preds = logits_f.argmax(-1).tolist()
        logits_ce = logits_f.masked_fill(~candidates, -torch.inf) if mode == "cand" else logits_f
        logp_ce = logits_ce.log_softmax(-1).masked_fill(~candidates, 0.0)
        ce_per = (-(target.softmax(-1) * logp_ce).sum(-1)).tolist()

        for i, ex in enumerate(examples):
            pred = int(preds[i])
            r = ex.scores
            best_r = float(r.max())
            worst_r = float(r.min())
            act_to_score = {int(a): float(s) for a, s in zip(ex.actions.tolist(), r.tolist())}
            in_cand = pred in act_to_score
            if in_cand:
                sc = act_to_score[pred]
                hit0 = 1.0 if sc >= best_r - TIE_EPS else 0.0
                hit005 = 1.0 if sc >= best_r - HIT005_TOL - TIE_EPS else 0.0
                regret_in = max(0.0, best_r - sc)
                regret_pess = regret_in
                base_raw = ex.meta.get("base_action")
                base_a = -1 if base_raw is None else int(base_raw)
                gain = (sc - act_to_score[base_a]) if base_a in act_to_score else None
            else:
                hit0 = 0.0
                hit005 = 0.0
                regret_in = None
                regret_pess = max(0.0, best_r - worst_r)
                gain = None
            rec = dict(
                ce=float(ce_per[i]),
                cand_prob_mass=float(cand_mass[i]),
                in_cand=in_cand,
                hit0=hit0,
                hit005=hit005,
                regret_in=regret_in,
                regret_pess=regret_pess,
                gain_vs_base=gain,
            )
            self.overall.add(**rec)
            n_seats = ex.meta.get("n_seats")
            if n_seats is not None:
                key = str(int(n_seats))
                self.by_seats.setdefault(key, _MetricBucket()).add(**rec)

    def finalize(self) -> dict[str, Any]:
        out = self.overall.finalize()
        out["by_seats"] = {
            k: self.by_seats[k].finalize() for k in sorted(self.by_seats, key=lambda x: int(x))
        }
        return out


@torch.no_grad()
def evaluate(policy: GlobalPolicy, examples: Sequence[Example], cfg: SftConfig) -> dict[str, Any]:
    was_training = policy.net.training
    policy.net.eval()
    try:
        acc = EvalMetricsAccumulator()
        # Sort val examples by length for faster evaluation (evaluation metrics are order-invariant)
        order = sorted(range(len(examples)), key=lambda i: examples[i].seq_len)
        pin = policy.device.type == "cuda"
        for start in range(0, len(order), cfg.batch_groups):
            part = [examples[i] for i in order[start : start + cfg.batch_groups]]
            batch, meta = policy.collate([e.frame for e in part], pin_memory=pin)
            batch, meta = move_batch_to_device(batch, meta, policy.device, non_blocking=pin)
            logits = policy.logits_from_batch(batch, meta)
            acc.update(logits, part, cfg.beta, cfg.ce_mode)
        return acc.finalize()
    finally:
        policy.net.train(was_training)


@torch.no_grad()
def evaluate_joint(
    policy: GlobalPolicy,
    combat_examples: Sequence[Example],
    ooc_examples: Sequence[OocExample],
    cfg: SftConfig,
    *,
    ooc_batch_size: int = 64,
    ooc_temp: float = 1.0,
    combat_weight: float = 0.5,
    ooc_weight: float = 0.5,
) -> dict[str, Any]:
    combat_val = evaluate(policy, combat_examples, cfg)
    ooc_val = evaluate_ooc(policy, ooc_examples, batch_size=ooc_batch_size, temp=ooc_temp)
    if combat_val["ce"] is not None and ooc_val["ce"] is not None:
        joint_ce: float | None = float(combat_weight) * float(combat_val["ce"]) + float(ooc_weight) * float(
            ooc_val["ce"]
        )
    else:
        joint_ce = None
    return {
        "ce": joint_ce,
        "combat_ce": combat_val["ce"],
        "ooc_ce": ooc_val["ce"],
        "ooc_kl": ooc_val["kl"],
        "ooc_agree": ooc_val["agree"],
        "combat": combat_val,
        "ooc": ooc_val,
    }


# ---------------------------------------------------------------- checkpoints & atomic resume


def create_policy(args: argparse.Namespace) -> GlobalPolicy:
    """Single policy construction hook (used by run_cli; extension point for future feature flags)."""
    return GlobalPolicy(
        args.device,
        ckpt=args.init_ckpt,
        team_features=args.team_features,
        bf16=args.bf16,
        use_packed=args.packed,
        compile_mode=args.compile,
    )


def _extra_feature_meta(policy: GlobalPolicy) -> dict[str, Any] | None:
    if policy.team_features:
        return {"team_features": True}
    return None


def _init_ckpt_fingerprint(init_ckpt: Path | None) -> dict[str, Any] | None:
    if init_ckpt is None:
        return None
    p = Path(init_ckpt).resolve()
    st = p.stat()
    return {"path": str(p), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def build_infer_ckpt(
    policy: GlobalPolicy,
    step: int,
    *,
    bf16: bool = True,
    val_metrics: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = policy.export_checkpoint(step=step, bf16=bf16, val=val_metrics)
    if extra_meta is not None:
        payload.update(extra_meta)
    return payload


def _optimizer_state_to_cpu(opt_state: dict[str, Any]) -> dict[str, Any]:
    def _mv(x: Any) -> Any:
        if torch.is_tensor(x):
            return x.detach().cpu().clone()
        if isinstance(x, dict):
            return {k: _mv(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_mv(v) for v in x]
        if isinstance(x, tuple):
            return tuple(_mv(v) for v in x)
        return x

    return _mv(opt_state)


def _optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for st in optimizer.state.values():
        for k, v in st.items():
            if torch.is_tensor(v):
                # PyTorch AdamW keeps scalar `step` tensor on CPU unless fused=True (CUDA)
                if k == "step" and v.ndim == 0 and not optimizer.param_groups[0].get("fused", False):
                    st[k] = v.to("cpu")
                else:
                    st[k] = v.to(device)


def capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    cuda_states = state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif len(cuda_states) > 0:
            torch.cuda.set_rng_state(cuda_states[0])


def _examples_key_hash(examples: Sequence[Example]) -> str:
    keys = [(e.meta["seed"], int(e.meta["step"])) for e in examples]
    return hashlib.sha256(json.dumps(keys).encode("utf-8")).hexdigest()


def build_resume_config_check(
    policy: GlobalPolicy,
    train_ex: Sequence[Example],
    val_ex: Sequence[Example],
    val_seeds: Sequence[str],
    args: argparse.Namespace,
    *,
    ooc_train: Sequence[OocExample] | None = None,
    ooc_val: Sequence[OocExample] | None = None,
    ooc_batch_groups: int | None = None,
    v3_prompt_train: Sequence[V3PromptExample] | None = None,
    v3_prompt_val: Sequence[V3PromptExample] | None = None,
    v3_prompt_val_seeds: Sequence[str] | None = None,
    v3_prompt_batch_groups: int | None = None,
    solver_combat_batch_groups: int | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    joint = ooc_train is not None
    v3_prompt = v3_prompt_train is not None
    if joint and v3_prompt:
        mode = "joint_v3_prompt"
    elif joint:
        mode = "joint"
    elif v3_prompt:
        mode = "combat_v3_prompt"
    else:
        mode = "combat"
    check: dict[str, Any] = {
        "mode": mode,
        "init_ckpt": _init_ckpt_fingerprint(getattr(args, "init_ckpt", None)),
        "vocab_hash": int(policy.vocab.hash),
        "train_size": len(train_ex),
        "val_size": len(val_ex),
        "val_seeds": list(val_seeds),
        "train_key_hash": _examples_key_hash(train_ex),
        "val_key_hash": _examples_key_hash(val_ex),
        "beta": float(args.beta),
        "ce_mode": str(args.ce_mode),
        "batch_groups": int(args.batch_groups),
        "bucket_mult": int(args.bucket_mult),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "seed": int(args.seed),
        "packed": bool(args.packed),
        "bf16": bool(args.bf16),
        "potion_cand_penalty": float(args.potion_cand_penalty),
        "v2_score_map": str(args.v2_score_map),
        "min_score_spread": float(args.min_score_spread),
    }
    if joint:
        assert ooc_train is not None and ooc_val is not None and ooc_batch_groups is not None
        check.update(
            {
                "ooc_train_size": len(ooc_train),
                "ooc_val_size": len(ooc_val),
                "ooc_train_key_hash": ooc_examples_key_hash(ooc_train),
                "ooc_val_key_hash": ooc_examples_key_hash(ooc_val),
                "ooc_batch_groups": int(ooc_batch_groups),
                "ooc_temp": float(args.ooc_temp),
                "combat_loss_weight": float(args.combat_loss_weight),
                "ooc_loss_weight": float(args.ooc_loss_weight),
            }
        )
    if v3_prompt:
        assert (
            v3_prompt_train is not None
            and v3_prompt_batch_groups is not None
            and solver_combat_batch_groups is not None
        )
        vp_val = v3_prompt_val or ()
        check.update(
            {
                "v3_prompt_enabled": True,
                "v3_prompt_train_size": len(v3_prompt_train),
                "v3_prompt_val_size": len(vp_val),
                "v3_prompt_train_key_hash": v3_prompt_examples_key_hash(v3_prompt_train),
                "v3_prompt_val_key_hash": v3_prompt_examples_key_hash(vp_val),
                "v3_prompt_val_seeds": list(v3_prompt_val_seeds or ()),
                "v3_prompt_batch_groups": int(v3_prompt_batch_groups),
                "solver_combat_batch_groups": int(solver_combat_batch_groups),
            }
        )
    if extra_meta is not None:
        check["extra_meta"] = extra_meta
        if extra_meta.get("team_features"):
            check["feature_lr"] = float(args.feature_lr)
    return check


def build_lr_schedule_meta(args: argparse.Namespace, cfg: SftConfig, last_lr_scale: float) -> dict[str, Any]:
    return {
        "schedule": str(cfg.lr_schedule),
        "lr": float(args.lr),
        "total_steps": int(args.steps),
        "warmup_frac": float(cfg.warmup_frac),
        "min_lr_ratio": float(cfg.min_lr_ratio),
        "last_lr_scale": float(last_lr_scale),
    }


def save_resume_ckpt(
    path: Path,
    *,
    policy: GlobalPolicy,
    optimizer: torch.optim.Optimizer,
    sampler_state: dict[str, Any],
    step: int,
    lr_schedule_meta: dict[str, Any],
    best: dict[str, Any],
    config_check: dict[str, Any],
) -> None:
    payload = {
        "format": RESUME_FORMAT,
        "student_config": policy.net.cfg.to_dict(),
        "tokenizer_config": dataclasses.asdict(policy.tok.config),
        "step": int(step),
        "model_state_dict": {
            k: (v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone())
            for k, v in policy.net.state_dict().items()
        },
        "optimizer_state_dict": _optimizer_state_to_cpu(optimizer.state_dict()),
        "sampler_state": sampler_state,
        "rng_state": capture_rng_state(),
        "lr_schedule": lr_schedule_meta,
        "best": best,
        "config_check": config_check,
    }
    atomic_torch_save(payload, path)


def verify_resume_compat(
    ckpt: dict[str, Any],
    expected_check: dict[str, Any],
    expected_sched: dict[str, Any],
    *,
    allow_schedule_change: bool = False,
) -> None:
    if ckpt.get("format") != RESUME_FORMAT:
        raise ValueError(f"unsupported resume checkpoint format: {ckpt.get('format')!r} != {RESUME_FORMAT!r}")
    saved_check = ckpt.get("config_check") or {}
    diffs = []
    if "extra_meta" in saved_check and "extra_meta" not in expected_check:
        diffs.append("extra_meta: feature configuration missing on resume")
    if "v3_prompt_enabled" in saved_check and "v3_prompt_enabled" not in expected_check:
        diffs.append("v3_prompt_enabled: V3 prompt configuration missing on resume")
    for k, exp in expected_check.items():
        got = saved_check.get(k)
        if got != exp:
            diffs.append(f"{k}: ckpt={got!r} vs current={exp!r}")
    if not allow_schedule_change:
        saved_sched = ckpt.get("lr_schedule") or {}
        for k in ("schedule", "total_steps", "warmup_frac", "min_lr_ratio"):
            if saved_sched.get(k) != expected_sched.get(k):
                diffs.append(
                    f"lr_schedule.{k}: ckpt={saved_sched.get(k)!r} vs current={expected_sched.get(k)!r}"
                )
    if diffs:
        raise ValueError("resume checkpoint config mismatch:\n  " + "\n  ".join(diffs))


def _truncate_curve_for_resume(curve_path: Path, max_step: int) -> None:
    if not curve_path.is_file():
        return
    by_step: dict[int, dict[str, Any]] = {}
    for line in curve_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or row.get("step") is None:
            continue
        try:
            st = int(row["step"])
        except (TypeError, ValueError):
            continue
        if st <= max_step:
            by_step[st] = row
    kept = [json.dumps(by_step[st], allow_nan=False) for st in sorted(by_step)]
    data = (("\n".join(kept) + "\n") if kept else "").encode("utf-8")
    _atomic_write_bytes(curve_path, lambda f: f.write(data))


# ---------------------------------------------------------------- optimizer & profiling


def build_optimizer(
    net: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    device: torch.device,
    fused_mode: str = "auto",
    feature_lr: float = 1e-4,
) -> tuple[torch.optim.AdamW, bool]:
    if fused_mode not in ("auto", "on", "off"):
        raise ValueError(f"fused_adamw must be auto, on or off, got {fused_mode}")
    feature_params = []
    base_params = []
    for name, param in net.named_parameters():
        if name.startswith("team_features."):
            feature_params.append(param)
        else:
            base_params.append(param)
    groups = _param_groups_with_wd(base_params, lr, weight_decay)
    groups.extend(_param_groups_with_wd(feature_params, feature_lr, weight_decay))
    use_fused = False
    if fused_mode == "on":
        if device.type != "cuda":
            raise ValueError("--fused-adamw on requires a CUDA device")
        use_fused = True
    elif fused_mode == "auto" and device.type == "cuda":
        use_fused = "fused" in inspect.signature(torch.optim.AdamW).parameters
    opt = torch.optim.AdamW(groups, fused=use_fused) if use_fused else torch.optim.AdamW(groups)
    return opt, use_fused


def _freeze_unused_combat_sft_heads(net: torch.nn.Module) -> None:
    """Freeze value and OOC heads during combat-only global SFT so dense and packed optimization match
    (dense would otherwise generate zero-grads on head_ooc and apply spurious weight decay)."""
    for attr in ("value", "head_ooc"):
        mod = getattr(net, attr, None)
        if mod is not None:
            mod.requires_grad_(False)


def _freeze_value_head(net: torch.nn.Module) -> None:
    """Freeze only the unused value head during joint Combat+OOC SFT (head_ooc stays unfrozen)."""
    mod = getattr(net, "value", None)
    if mod is not None:
        mod.requires_grad_(False)


def configure_trainable_params(net: torch.nn.Module, *, joint: bool) -> None:
    net.requires_grad_(True)
    if joint:
        _freeze_value_head(net)
    else:
        _freeze_unused_combat_sft_heads(net)


def profile_training(
    policy: GlobalPolicy,
    train_ex: Sequence[Example],
    sampler: BucketBatchSampler | CombatPromptBatchSampler | JointBatchSampler,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    cfg: SftConfig,
    *,
    ooc_train_ex: Sequence[OocExample] | None = None,
    ooc_batch_groups: int | None = None,
    v3_prompt_train_ex: Sequence[V3PromptExample] | None = None,
    v3_prompt_batch_groups: int | None = None,
    solver_combat_batch_groups: int | None = None,
) -> dict[str, Any]:
    """Profile collate, H2D, forward, backward, optimizer step, padding savings, and optional torch.profiler."""
    warmup = max(0, int(args.profile_warmup))
    steps = max(1, int(args.profile_steps))
    total = warmup + steps
    pin = policy.device.type == "cuda"
    use_cuda = policy.device.type == "cuda"
    joint = ooc_train_ex is not None
    v3_prompt = v3_prompt_train_ex is not None
    net = policy.net
    net.train()

    def _sync():
        if use_cuda:
            torch.cuda.synchronize(policy.device)

    timings: dict[str, list[float]] = {
        k: [] for k in ("collate", "collate_wait", "h2d", "fwd", "bwd", "opt", "step")
    }
    dense_tok_total = packed_tok_total = 0
    dense_act_total = packed_act_total = 0
    samples_total = 0

    prof_ctx = None
    if args.profile_trace:
        trace_dir = Path(args.profile_trace)
        trace_dir.mkdir(parents=True, exist_ok=True)
        acts = [torch.profiler.ProfilerActivity.CPU]
        if use_cuda:
            acts.append(torch.profiler.ProfilerActivity.CUDA)
        prof_ctx = torch.profiler.profile(
            activities=acts,
            record_shapes=True,
            profile_memory=True,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(trace_dir)),
        )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(policy.device)

    fetcher: Any
    if joint:
        assert isinstance(sampler, JointBatchSampler) and ooc_train_ex is not None
        fetcher = AsyncJointBatchPrefetcher(
            policy,
            train_ex,
            ooc_train_ex,
            sampler,
            beta=args.beta,
            ooc_temp=args.ooc_temp,
            build_combat_target_fn=build_target_scores_cpu,
            prompt_examples=v3_prompt_train_ex if v3_prompt else None,
            build_prompt_target_fn=build_v3_prompt_target_probs_cpu if v3_prompt else None,
            prefetch=args.prefetch,
            pin_memory=pin,
            max_batches=total,
        )
    elif v3_prompt:
        assert isinstance(sampler, CombatPromptBatchSampler) and v3_prompt_train_ex is not None
        fetcher = AsyncCombatPromptBatchPrefetcher(
            policy,
            train_ex,
            v3_prompt_train_ex,
            sampler,
            beta=args.beta,
            build_combat_target_fn=build_target_scores_cpu,
            prefetch=args.prefetch,
            pin_memory=pin,
            max_batches=total,
        )
    else:
        assert isinstance(sampler, BucketBatchSampler)
        fetcher = AsyncBatchPrefetcher(
            policy,
            train_ex,
            sampler,
            beta=args.beta,
            prefetch=args.prefetch,
            pin_memory=pin,
            max_batches=total,
        )

    with fetcher:
        if prof_ctx is not None:
            prof_ctx.__enter__()
        try:
            for idx in range(total):
                t_step0 = time.perf_counter()
                t_wait0 = time.perf_counter()
                if joint and v3_prompt:
                    (
                        batch_cpu,
                        meta_cpu,
                        solver_target_cpu,
                        prompt_target_cpu,
                        ooc_target_cpu,
                        n_solver,
                        n_prompt,
                        _snap,
                        collate_s,
                    ) = fetcher.next_batch()
                elif joint:
                    batch_cpu, meta_cpu, combat_target_cpu, ooc_target_cpu, n_combat, _snap, collate_s = (
                        fetcher.next_batch()
                    )
                elif v3_prompt:
                    batch_cpu, meta_cpu, solver_target_cpu, prompt_target_cpu, n_solver, _snap, collate_s = (
                        fetcher.next_batch()
                    )
                else:
                    batch_cpu, meta_cpu, target_cpu, _snap, collate_s = fetcher.next_batch()
                wait_s = time.perf_counter() - t_wait0
                B = int(batch_cpu["tok_mask"].shape[0])
                T = int(batch_cpu["tok_mask"].shape[1])
                A = int(batch_cpu["act_mask"].shape[1])
                if idx >= warmup:
                    samples_total += B
                    # Unified token/action padding accounting across packed and dense paths
                    if meta_cpu is not None:
                        p_lens = meta_cpu.cu_seqlens[1:] - meta_cpu.cu_seqlens[:-1]
                        base_lens = batch_cpu["tok_mask"].sum(dim=1)
                        p_max = int((p_lens - base_lens).max().item()) if B > 0 else 0
                        dense_tok_total += B * (T + p_max)
                        packed_tok_total += meta_cpu.n_valid_total
                        dense_act_total += B * A
                        packed_act_total += int(meta_cpu.act_valid_flat.numel())
                    else:
                        # Compute promoted-power-inclusive valid token count on dense batches too
                        base_lens = batch_cpu["tok_mask"].sum(dim=1)
                        dense_tok_total += B * T
                        packed_tok_total += int(base_lens.sum().item())
                        dense_act_total += B * A
                        packed_act_total += int(batch_cpu["act_mask"].sum().item())

                t0 = time.perf_counter()
                batch, meta = move_batch_to_device(batch_cpu, meta_cpu, policy.device, non_blocking=pin)
                if joint and v3_prompt:
                    solver_target = solver_target_cpu.to(policy.device, non_blocking=pin)
                    prompt_target = prompt_target_cpu.to(policy.device, non_blocking=pin)
                    ooc_target = ooc_target_cpu.to(policy.device, non_blocking=pin)
                elif joint:
                    combat_target = combat_target_cpu.to(policy.device, non_blocking=pin)
                    ooc_target = ooc_target_cpu.to(policy.device, non_blocking=pin)
                elif v3_prompt:
                    solver_target = solver_target_cpu.to(policy.device, non_blocking=pin)
                    prompt_target = prompt_target_cpu.to(policy.device, non_blocking=pin)
                else:
                    target = target_cpu.to(policy.device, non_blocking=pin)
                _sync()
                h2d_s = time.perf_counter() - t0

                optimizer.zero_grad(set_to_none=True)
                t0 = time.perf_counter()
                logits = policy.logits_from_batch(batch, meta)
                if joint and v3_prompt:
                    loss, _, _, _, _, _, _, _ = joint_v3_objective_from_tensors(
                        logits,
                        solver_target,
                        prompt_target,
                        ooc_target,
                        n_solver,
                        n_prompt,
                        ce_mode=args.ce_mode,
                        combat_weight=args.combat_loss_weight,
                        ooc_weight=args.ooc_loss_weight,
                        combat_budget_objective_fn=combat_budget_objective_from_tensors,
                        combat_objective_fn=objective_from_tensors,
                    )
                elif joint:
                    loss, _, _, _, _ = joint_objective_from_tensors(
                        logits,
                        combat_target,
                        ooc_target,
                        n_combat,
                        ce_mode=args.ce_mode,
                        combat_weight=args.combat_loss_weight,
                        ooc_weight=args.ooc_loss_weight,
                        combat_objective_fn=objective_from_tensors,
                    )
                elif v3_prompt:
                    loss, _, _, _, _ = combat_budget_objective_from_tensors(
                        logits,
                        solver_target,
                        prompt_target,
                        n_solver,
                        ce_mode=args.ce_mode,
                        combat_objective_fn=objective_from_tensors,
                    )
                else:
                    loss, _ = objective_from_tensors(logits, target, args.ce_mode)
                _sync()
                fwd_s = time.perf_counter() - t0

                t0 = time.perf_counter()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip, error_if_nonfinite=False)
                _sync()
                bwd_s = time.perf_counter() - t0

                t0 = time.perf_counter()
                optimizer.step()
                _sync()
                opt_s = time.perf_counter() - t0
                step_s = time.perf_counter() - t_step0

                if prof_ctx is not None:
                    prof_ctx.step()
                if idx >= warmup:
                    timings["collate"].append(collate_s * 1000.0)
                    timings["collate_wait"].append(wait_s * 1000.0)
                    timings["h2d"].append(h2d_s * 1000.0)
                    timings["fwd"].append(fwd_s * 1000.0)
                    timings["bwd"].append(bwd_s * 1000.0)
                    timings["opt"].append(opt_s * 1000.0)
                    timings["step"].append(step_s * 1000.0)
        finally:
            if prof_ctx is not None:
                prof_ctx.__exit__(None, None, None)

    total_s = sum(timings["step"]) / 1000.0
    if joint and v3_prompt:
        prof_mode = "joint_v3_prompt"
    elif joint:
        prof_mode = "joint"
    elif v3_prompt:
        prof_mode = "combat_v3_prompt"
    else:
        prof_mode = "combat"
    report: dict[str, Any] = {
        "mode": prof_mode,
        "device": str(policy.device),
        "packed": bool(policy.use_packed),
        "bf16": bool(policy.bf16),
        "compile": str(policy.compile_mode),
        "prefetch": int(args.prefetch),
        "batch_groups": int(args.batch_groups),
        "bucket_mult": int(args.bucket_mult),
        "warmup_steps": warmup,
        "measured_steps": steps,
        "mean_ms": {k: round(float(np.mean(v)), 3) for k, v in timings.items()},
        "p50_ms": {k: round(float(np.median(v)), 3) for k, v in timings.items()},
        "samples_per_s": round(samples_total / max(1e-9, total_s), 2),
        "valid_tokens_per_s": round(packed_tok_total / max(1e-9, total_s), 2),
        "token_padding_saved_frac": round(1.0 - packed_tok_total / max(1, dense_tok_total), 4),
        "action_padding_saved_frac": round(1.0 - packed_act_total / max(1, dense_act_total), 4),
        "peak_cuda_mem_mb": round(torch.cuda.max_memory_allocated(policy.device) / (1024 * 1024), 1)
        if use_cuda
        else None,
    }
    if v3_prompt and v3_prompt_batch_groups is not None and solver_combat_batch_groups is not None:
        report["solver_combat_batch_groups"] = int(solver_combat_batch_groups)
        report["v3_prompt_batch_groups"] = int(v3_prompt_batch_groups)
    if joint and ooc_batch_groups is not None:
        report["ooc_batch_groups"] = int(ooc_batch_groups)
        report["total_batch_groups"] = int(args.batch_groups) + int(ooc_batch_groups)
    if prof_ctx is not None:
        sort_by = "cuda_time_total" if use_cuda else "cpu_time_total"
        report["top_ops"] = prof_ctx.key_averages().table(sort_by=sort_by, row_limit=15)
    return report


# ---------------------------------------------------------------- CLI & training loop


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--cache-path", type=Path, default=None, help="atomic tokenized combat dataset cache (.npz)"
    )
    ap.add_argument(
        "--init-ckpt",
        type=Path,
        default=None,
        help="optional global B2 checkpoint (team_global_b2/1, e.g. V1 step1000.pt) to initialize from; default solo B2",
    )
    ap.add_argument(
        "--ooc-dir",
        type=Path,
        default=None,
        help="optional directory of ooc_labels.py outputs (train_*.jsonl, val_*.jsonl) for joint Combat+OOC training",
    )
    ap.add_argument(
        "--ooc-cache-path", type=Path, default=None, help="atomic tokenized OOC dataset cache (.npz)"
    )
    ap.add_argument(
        "--ooc-shard-root",
        type=Path,
        default=None,
        help="optional root for resolving relative shard paths in OOC jsonl (default: SPIRE_OUTPUT_DIR)",
    )
    ap.add_argument(
        "--ooc-batch-groups",
        type=int,
        default=None,
        help="OOC examples per mixed step (default: same as --batch-groups, i.e. 64+64=128)",
    )
    ap.add_argument(
        "--ooc-temp",
        type=float,
        default=1.0,
        help="temperature for OOC teacher logits softmax (default: 1.0)",
    )
    ap.add_argument(
        "--combat-loss-weight",
        type=float,
        default=0.5,
        help="weight on combat CE in joint mode (default: 0.5)",
    )
    ap.add_argument(
        "--ooc-loss-weight", type=float, default=0.5, help="weight on OOC CE in joint mode (default: 0.5)"
    )
    ap.add_argument(
        "--v3-prompt-labels",
        type=Path,
        nargs="+",
        default=None,
        help="optional V3 combat-prompt JSONL label file(s) mixed into combat budget (default: off)",
    )
    ap.add_argument(
        "--v3-prompt-data-dirs",
        type=Path,
        nargs="+",
        default=None,
        help="v3_collect dataset dir(s) for reading raw frames of --v3-prompt-labels",
    )
    ap.add_argument(
        "--v3-prompt-cache-path",
        type=Path,
        default=None,
        help="optional atomic tokenized V3 prompt dataset cache (.npz)",
    )
    ap.add_argument(
        "--v3-prompt-batch-groups",
        type=int,
        default=None,
        help="exact V3 prompt examples per step carved out of --batch-groups (keeps OOC share unchanged)",
    )
    ap.add_argument(
        "--v3-prompt-frac",
        type=float,
        default=None,
        help="fraction of --batch-groups allocated to V3 prompts in (0, 1) (default 0.125 when enabled)",
    )
    ap.add_argument(
        "--v3-prompt-split-manifest",
        type=Path,
        default=None,
        help="optional episode split manifest (train_seeds/val_seeds) for V3 prompt labels",
    )
    ap.add_argument(
        "--v3-prompt-val-frac",
        type=float,
        default=None,
        help="optional episode val fraction for V3 prompts in [0, 1); 0=train-only, default inherits --val-frac",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument(
        "--packed", dest="packed", action="store_true", default=True, help="use B2 Packed Student forward"
    )
    ap.add_argument("--no-packed", dest="packed", action="store_false", help="use dense padded B2 forward")
    ap.add_argument(
        "--compile",
        choices=["off", "default", "reduce-overhead"],
        default="off",
        help="opt-in torch.compile mode (pending GPU verification; default off)",
    )
    ap.add_argument("--fused-adamw", choices=["auto", "on", "off"], default="auto")
    ap.add_argument(
        "--prefetch", type=int, default=-1, help="async CPU prefetch depth (-1 = 2 on CUDA, 0 on CPU)"
    )
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument(
        "--save-every", type=int, default=500, help="periodic BF16 inference ckpt period (0 = off)"
    )
    ap.add_argument(
        "--resume-every", type=int, default=0, help="atomic resume.pt period (0 = save_every / eval_every)"
    )
    ap.add_argument("--log-every", type=int, default=1, help="flush GPU metrics & curve.jsonl every N steps")
    ap.add_argument(
        "--save-bf16",
        dest="save_bf16",
        action="store_true",
        default=True,
        help="save inference ckpts (step*/best/final) in bfloat16 (default ON)",
    )
    ap.add_argument(
        "--no-save-bf16", dest="save_bf16", action="store_false", help="save inference ckpts in fp32"
    )
    ap.add_argument(
        "--batch-groups",
        type=int,
        default=64,
        help="combat examples per step (also OOC examples per step in joint mode unless --ooc-batch-groups is set)",
    )
    ap.add_argument(
        "--bucket-mult", type=int, default=16, help="length-bucketing megabatch multiplier (<=1 disables)"
    )
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--team-features", action="store_true", help="enable the V2 multiplayer input features")
    ap.add_argument(
        "--feature-lr", type=float, default=1e-4, help="learning rate for new team feature parameters"
    )
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.005)
    ap.add_argument("--ce-mode", choices=["full", "cand"], default="full")
    ap.add_argument("--potion-cand-penalty", type=float, default=0.02)
    ap.add_argument("--v2-score-map", choices=["native", "clip0"], default="native")
    ap.add_argument("--min-score-spread", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument(
        "--split-manifest", type=Path, help="reuse val_seeds (and train_seeds in joint mode) from a manifest"
    )
    ap.add_argument("--resume", action="store_true", help="resume from <out-dir>/resume.pt")
    ap.add_argument("--resume-from", type=Path, default=None, help="explicit resume checkpoint path")
    ap.add_argument(
        "--stop-at-step",
        type=int,
        default=0,
        help="optional clean early stop step (<= --steps) after saving resume.pt; 0 = run to --steps",
    )
    ap.add_argument(
        "--allow-schedule-change",
        action="store_true",
        help="allow changing total_steps/lr_schedule when resuming",
    )
    ap.add_argument("--datacheck", action="store_true")
    ap.add_argument("--profile-steps", type=int, default=0, help="if > 0, run profiler for N steps and exit")
    ap.add_argument("--profile-warmup", type=int, default=2)
    ap.add_argument("--profile-trace", type=Path, default=None, help="optional torch.profiler trace dir")
    return ap


def run_cli(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    joint_mode = a.ooc_dir is not None
    v3_prompt_mode = a.v3_prompt_labels is not None
    ooc_batch_groups = a.batch_groups if a.ooc_batch_groups is None else int(a.ooc_batch_groups)
    if (
        not math.isfinite(a.feature_lr)
        or min(
            a.feature_lr,
            a.beta,
            a.lr,
            a.steps,
            a.eval_every,
            a.batch_groups,
            a.log_every,
            a.grad_clip,
            ooc_batch_groups,
        )
        <= 0
        or not (math.isfinite(a.ooc_temp) and a.ooc_temp > 0.0)
        or not (math.isfinite(a.combat_loss_weight) and a.combat_loss_weight >= 0.0)
        or not (math.isfinite(a.ooc_loss_weight) and a.ooc_loss_weight >= 0.0)
        or (a.combat_loss_weight + a.ooc_loss_weight) <= 0.0
        or not 0 < a.val_frac < 1
        or a.save_every < 0
        or a.resume_every < 0
        or a.bucket_mult < 0
        or a.stop_at_step < 0
        or a.seed < 0
    ):
        ap.error("invalid hyperparameters")
    if joint_mode and a.split_manifest is None:
        ap.error("--ooc-dir requires --split-manifest for strict leak-free train/val splits")
    if not v3_prompt_mode:
        if any(
            x is not None
            for x in (
                a.v3_prompt_data_dirs,
                a.v3_prompt_cache_path,
                a.v3_prompt_batch_groups,
                a.v3_prompt_frac,
                a.v3_prompt_split_manifest,
                a.v3_prompt_val_frac,
            )
        ):
            ap.error("V3 prompt options require --v3-prompt-labels")
        solver_combat_batch_groups = int(a.batch_groups)
        v3_prompt_batch_groups = 0
    else:
        if not a.v3_prompt_data_dirs:
            ap.error("--v3-prompt-labels requires --v3-prompt-data-dirs")
        if a.v3_prompt_val_frac is not None and not (
            math.isfinite(a.v3_prompt_val_frac) and 0.0 <= a.v3_prompt_val_frac < 1.0
        ):
            ap.error("--v3-prompt-val-frac must be in [0, 1)")
        try:
            solver_combat_batch_groups, v3_prompt_batch_groups = resolve_v3_prompt_budget(
                a.batch_groups,
                prompt_batch_groups=a.v3_prompt_batch_groups,
                prompt_frac=a.v3_prompt_frac,
            )
        except ValueError as exc:
            ap.error(str(exc))

    if a.init_ckpt is not None and not a.init_ckpt.is_file():
        raise FileNotFoundError(f"init checkpoint not found: {a.init_ckpt}")
    if a.prefetch < 0:
        a.prefetch = 2 if torch.device(a.device).type == "cuda" else 0
    cfg = SftConfig(
        lr_schedule="cosine",
        warmup_frac=a.warmup_frac,
        min_lr_ratio=a.min_lr_ratio,
        batch_groups=a.batch_groups,
        ce_mode=a.ce_mode,
        beta=a.beta,
        weight_decay=a.weight_decay,
    )

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    policy = create_policy(a)
    extra_meta = _extra_feature_meta(policy)

    cache_info: dict[str, Any] = {}
    t_load0 = time.perf_counter()
    examples, stats = load_data(
        policy,
        a.shard_dirs,
        cache_path=a.cache_path,
        potion_cand_penalty=a.potion_cand_penalty,
        v2_score_map=a.v2_score_map,
        min_score_spread=a.min_score_spread,
        cache_info=cache_info,
        extra_fingerprint=extra_meta,
    )
    load_s = round(time.perf_counter() - t_load0, 3)

    manifest_train: set[str] | None = None
    manifest_val: set[str] | None = None
    if a.split_manifest:
        manifest_train, manifest_val = load_split_manifest(a.split_manifest, require_train_seeds=joint_mode)
        if joint_mode:
            assert manifest_train is not None
            allowed_all = manifest_train | manifest_val
            unknown = sorted({e.meta["seed"] for e in examples if e.meta["seed"] not in allowed_all})
            if unknown:
                raise ValueError(
                    f"combat shards contain {len(unknown)} seed(s) outside split_manifest (e.g. {unknown[:3]})"
                )
            train_ex = [e for e in examples if e.meta["seed"] in manifest_train]
            val_ex = [e for e in examples if e.meta["seed"] in manifest_val]
        else:
            train_ex = [e for e in examples if e.meta["seed"] not in manifest_val]
            val_ex = [e for e in examples if e.meta["seed"] in manifest_val]
        val_seeds = sorted(manifest_val)
    else:
        train_ex, val_ex, val_seeds = split_by_episode(examples, a.val_frac, a.seed)
    if not train_ex or not val_ex:
        ap.error("need nonempty train and validation sets, adjust --val-frac for small shards")

    ooc_train_ex: list[OocExample] | None = None
    ooc_val_ex: list[OocExample] | None = None
    ooc_stats: Counter | None = None
    ooc_cache_info: dict[str, Any] = {}
    ooc_load_s: float | None = None
    if joint_mode:
        assert a.ooc_dir is not None and a.split_manifest is not None
        t_ooc0 = time.perf_counter()
        ooc_train_ex, ooc_val_ex, ooc_stats = load_ooc_data(
            policy,
            a.ooc_dir,
            a.split_manifest,
            cache_path=a.ooc_cache_path,
            shard_root=a.ooc_shard_root,
            cache_info=ooc_cache_info,
            extra_fingerprint=extra_meta,
        )
        ooc_load_s = round(time.perf_counter() - t_ooc0, 3)
        if not ooc_train_ex or not ooc_val_ex:
            ap.error("need nonempty OOC train and validation sets")

    v3_prompt_train_ex: list[V3PromptExample] | None = None
    v3_prompt_val_ex: list[V3PromptExample] | None = None
    v3_prompt_val_seeds: list[str] = []
    v3_prompt_manifest_train: set[str] | None = None
    v3_prompt_manifest_val: set[str] | None = None
    v3_prompt_stats: Counter | None = None
    v3_prompt_cache_info: dict[str, Any] = {}
    v3_prompt_load_s: float | None = None
    if v3_prompt_mode:
        assert a.v3_prompt_labels is not None and a.v3_prompt_data_dirs is not None
        t_vp0 = time.perf_counter()
        v3_prompt_all, v3_prompt_stats = load_v3_prompt_data(
            policy,
            a.v3_prompt_labels,
            a.v3_prompt_data_dirs,
            cache_path=a.v3_prompt_cache_path,
            cache_info=v3_prompt_cache_info,
            extra_fingerprint=extra_meta,
        )
        v3_prompt_load_s = round(time.perf_counter() - t_vp0, 3)
        vp_vf = a.val_frac if a.v3_prompt_val_frac is None else float(a.v3_prompt_val_frac)
        (
            v3_prompt_train_ex,
            v3_prompt_val_ex,
            v3_prompt_val_seeds,
            v3_prompt_manifest_train,
            v3_prompt_manifest_val,
        ) = split_v3_prompt_examples(
            v3_prompt_all,
            split_manifest=a.v3_prompt_split_manifest,
            val_frac=vp_vf,
            seed=a.seed,
        )
        if not v3_prompt_train_ex:
            ap.error("need nonempty V3 prompt train set")
        if len(train_ex) < solver_combat_batch_groups:
            raise ValueError(
                f"solver_combat_batch_groups ({solver_combat_batch_groups}) exceeds combat train size ({len(train_ex)})"
            )
        if len(v3_prompt_train_ex) < v3_prompt_batch_groups:
            raise ValueError(
                f"v3_prompt_batch_groups ({v3_prompt_batch_groups}) exceeds V3 prompt train size ({len(v3_prompt_train_ex)})"
            )

    if joint_mode or v3_prompt_mode:
        verify_no_split_leakage(
            train_ex,
            val_ex,
            ooc_train_ex or (),
            ooc_val_ex or (),
            manifest_train=manifest_train if joint_mode else None,
            manifest_val=manifest_val,
            v3_prompt_train=v3_prompt_train_ex,
            v3_prompt_val=v3_prompt_val_ex,
            v3_prompt_manifest_train=v3_prompt_manifest_train,
            v3_prompt_manifest_val=v3_prompt_manifest_val,
        )

    resume_path: Path | None = a.resume_from or ((a.out_dir / "resume.pt") if a.resume else None)
    resuming = resume_path is not None
    if resuming and not resume_path.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")

    if joint_mode and v3_prompt_mode:
        mode_name = "joint_v3_prompt"
    elif joint_mode:
        mode_name = "joint"
    elif v3_prompt_mode:
        mode_name = "combat_v3_prompt"
    else:
        mode_name = "combat"

    run_meta: dict[str, Any] = {
        "mode": mode_name,
        "init_ckpt": str(a.init_ckpt.resolve()) if a.init_ckpt is not None else None,
        "args": vars(a),
        "counts": dict(stats),
        "cache": cache_info,
        "load_s": load_s,
        "train": len(train_ex),
        "val": len(val_ex),
        "val_seeds": val_seeds,
        "by_seats_train": dict(Counter(str(e.meta["n_seats"]) for e in train_ex)),
        "by_seats_val": dict(Counter(str(e.meta["n_seats"]) for e in val_ex)),
    }
    if extra_meta is not None:
        run_meta["extra_meta"] = extra_meta
    if joint_mode:
        assert ooc_train_ex is not None and ooc_val_ex is not None and ooc_stats is not None
        run_meta.update(
            {
                "ooc_counts": dict(ooc_stats),
                "ooc_cache": ooc_cache_info,
                "ooc_load_s": ooc_load_s,
                "ooc_train": len(ooc_train_ex),
                "ooc_val": len(ooc_val_ex),
                "ooc_batch_groups": ooc_batch_groups,
                "total_batch_groups": int(a.batch_groups) + int(ooc_batch_groups),
                "by_seats_ooc_train": dict(Counter(str(e.meta["n_seats"]) for e in ooc_train_ex)),
                "by_seats_ooc_val": dict(Counter(str(e.meta["n_seats"]) for e in ooc_val_ex)),
                "by_kind_ooc_train": dict(Counter(Kind(int(e.meta["kind"])).name for e in ooc_train_ex)),
                "by_kind_ooc_val": dict(Counter(Kind(int(e.meta["kind"])).name for e in ooc_val_ex)),
            }
        )
    if v3_prompt_mode:
        assert v3_prompt_train_ex is not None and v3_prompt_val_ex is not None and v3_prompt_stats is not None
        run_meta.update(
            {
                "solver_combat_batch_groups": solver_combat_batch_groups,
                "v3_prompt_batch_groups": v3_prompt_batch_groups,
                "combat_budget_batch_groups": int(a.batch_groups),
                "v3_prompt_counts": dict(v3_prompt_stats),
                "v3_prompt_cache": v3_prompt_cache_info,
                "v3_prompt_load_s": v3_prompt_load_s,
                "v3_prompt_train": len(v3_prompt_train_ex),
                "v3_prompt_val": len(v3_prompt_val_ex),
                "v3_prompt_val_seeds": v3_prompt_val_seeds,
                "by_seats_v3_prompt_train": dict(Counter(str(e.meta["n_seats"]) for e in v3_prompt_train_ex)),
                "by_seats_v3_prompt_val": dict(Counter(str(e.meta["n_seats"]) for e in v3_prompt_val_ex)),
                "by_kind_v3_prompt_train": dict(
                    Counter(Kind(int(e.meta["kind"])).name for e in v3_prompt_train_ex)
                ),
                "by_kind_v3_prompt_val": dict(
                    Counter(Kind(int(e.meta["kind"])).name for e in v3_prompt_val_ex)
                ),
            }
        )

    if joint_mode and v3_prompt_mode:
        assert ooc_train_ex is not None and ooc_val_ex is not None and ooc_stats is not None
        assert v3_prompt_train_ex is not None and v3_prompt_val_ex is not None and v3_prompt_stats is not None
        print(
            f"[global_sft:joint_v3_prompt] combat(counts={dict(stats)} train={len(train_ex)} val={len(val_ex)} "
            f"load_s={load_s} cache_hit={cache_info.get('cache_hit')}) "
            f"v3_prompt(counts={dict(v3_prompt_stats)} train={len(v3_prompt_train_ex)} val={len(v3_prompt_val_ex)} "
            f"load_s={v3_prompt_load_s} cache_hit={v3_prompt_cache_info.get('cache_hit')}) "
            f"ooc(counts={dict(ooc_stats)} train={len(ooc_train_ex)} val={len(ooc_val_ex)} "
            f"load_s={ooc_load_s} cache_hit={ooc_cache_info.get('cache_hit')}) "
            f"batch=({solver_combat_batch_groups}+{v3_prompt_batch_groups})+{ooc_batch_groups}={a.batch_groups + ooc_batch_groups} "
            f"init_ckpt={a.init_ckpt or 'B2'} packed={policy.use_packed} bf16={policy.bf16}",
            flush=True,
        )
    elif joint_mode:
        assert ooc_train_ex is not None and ooc_val_ex is not None and ooc_stats is not None
        print(
            f"[global_sft:joint] combat(counts={dict(stats)} train={len(train_ex)} val={len(val_ex)} "
            f"load_s={load_s} cache_hit={cache_info.get('cache_hit')}) "
            f"ooc(counts={dict(ooc_stats)} train={len(ooc_train_ex)} val={len(ooc_val_ex)} "
            f"load_s={ooc_load_s} cache_hit={ooc_cache_info.get('cache_hit')}) "
            f"batch={a.batch_groups}+{ooc_batch_groups}={a.batch_groups + ooc_batch_groups} "
            f"init_ckpt={a.init_ckpt or 'B2'} packed={policy.use_packed} bf16={policy.bf16}",
            flush=True,
        )
    elif v3_prompt_mode:
        assert v3_prompt_train_ex is not None and v3_prompt_val_ex is not None and v3_prompt_stats is not None
        print(
            f"[global_sft:combat_v3_prompt] combat(counts={dict(stats)} train={len(train_ex)} val={len(val_ex)} "
            f"load_s={load_s} cache_hit={cache_info.get('cache_hit')}) "
            f"v3_prompt(counts={dict(v3_prompt_stats)} train={len(v3_prompt_train_ex)} val={len(v3_prompt_val_ex)} "
            f"load_s={v3_prompt_load_s} cache_hit={v3_prompt_cache_info.get('cache_hit')}) "
            f"batch={solver_combat_batch_groups}+{v3_prompt_batch_groups}={a.batch_groups} "
            f"init_ckpt={a.init_ckpt or 'B2'} packed={policy.use_packed} bf16={policy.bf16}",
            flush=True,
        )
    else:
        print(
            f"[global_sft] counts={dict(stats)} train={len(train_ex)} val={len(val_ex)} "
            f"load_s={load_s} cache_hit={cache_info.get('cache_hit')} "
            f"init_ckpt={a.init_ckpt or 'B2'} packed={policy.use_packed} bf16={policy.bf16}",
            flush=True,
        )
    if a.datacheck:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        with (a.out_dir / "run.json").open("x") as f:
            json.dump(run_meta, f, default=str, indent=2)
        return run_meta

    net = policy.net
    configure_trainable_params(net, joint=joint_mode)
    optimizer, fused_used = build_optimizer(
        net,
        lr=a.lr,
        weight_decay=a.weight_decay,
        device=policy.device,
        fused_mode=a.fused_adamw,
        feature_lr=a.feature_lr,
    )
    combat_sampler = BucketBatchSampler(
        [e.seq_len for e in train_ex], solver_combat_batch_groups, seed=a.seed, bucket_mult=a.bucket_mult
    )
    v3_prompt_sampler: BucketBatchSampler | None = None
    if v3_prompt_mode:
        assert v3_prompt_train_ex is not None
        v3_prompt_sampler = BucketBatchSampler(
            [e.seq_len for e in v3_prompt_train_ex],
            v3_prompt_batch_groups,
            seed=a.seed + V3_PROMPT_SAMPLER_SEED_OFFSET,
            bucket_mult=a.bucket_mult,
        )
    sampler: BucketBatchSampler | CombatPromptBatchSampler | JointBatchSampler
    if joint_mode:
        assert ooc_train_ex is not None
        ooc_sampler = BucketBatchSampler(
            [e.seq_len for e in ooc_train_ex],
            ooc_batch_groups,
            seed=a.seed + OOC_SAMPLER_SEED_OFFSET,
            bucket_mult=a.bucket_mult,
        )
        sampler = JointBatchSampler(combat_sampler, ooc_sampler, prompt_sampler=v3_prompt_sampler)
    elif v3_prompt_mode:
        assert v3_prompt_sampler is not None
        sampler = CombatPromptBatchSampler(combat_sampler, v3_prompt_sampler)
    else:
        sampler = combat_sampler

    if a.profile_steps > 0:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        if not resuming and not (a.out_dir / "run.json").exists():
            with (a.out_dir / "run.json").open("x") as f:
                json.dump(run_meta, f, default=str, indent=2)
        prof = profile_training(
            policy,
            train_ex,
            sampler,
            optimizer,
            a,
            cfg,
            ooc_train_ex=ooc_train_ex,
            ooc_batch_groups=ooc_batch_groups if joint_mode else None,
            v3_prompt_train_ex=v3_prompt_train_ex,
            v3_prompt_batch_groups=v3_prompt_batch_groups if v3_prompt_mode else None,
            solver_combat_batch_groups=solver_combat_batch_groups if v3_prompt_mode else None,
        )
        prof["fused_adamw"] = fused_used
        atomic_write_json(a.out_dir / "profile.json", prof)
        print(
            json.dumps({k: v for k, v in prof.items() if k != "top_ops"}, indent=2, allow_nan=False),
            flush=True,
        )
        if "top_ops" in prof:
            print(prof["top_ops"], flush=True)
        return prof

    config_check = build_resume_config_check(
        policy,
        train_ex,
        val_ex,
        val_seeds,
        a,
        ooc_train=ooc_train_ex,
        ooc_val=ooc_val_ex,
        ooc_batch_groups=ooc_batch_groups if joint_mode else None,
        v3_prompt_train=v3_prompt_train_ex,
        v3_prompt_val=v3_prompt_val_ex,
        v3_prompt_val_seeds=v3_prompt_val_seeds if v3_prompt_mode else None,
        v3_prompt_batch_groups=v3_prompt_batch_groups if v3_prompt_mode else None,
        solver_combat_batch_groups=solver_combat_batch_groups if v3_prompt_mode else None,
        extra_meta=extra_meta,
    )
    start_step = 0
    best_val_ce = float("inf")
    best_step = 0
    best_val_metrics: dict[str, Any] | None = None
    last_lr_scale = 1.0
    target_end_step = min(a.steps, a.stop_at_step) if a.stop_at_step > 0 else a.steps

    if resuming:
        assert resume_path is not None
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        exp_sched = build_lr_schedule_meta(a, cfg, 1.0)
        verify_resume_compat(ck, config_check, exp_sched, allow_schedule_change=a.allow_schedule_change)
        start_step = int(ck["step"])
        if start_step >= target_end_step:
            raise ValueError(
                f"resume checkpoint step {start_step} >= target end step {target_end_step} "
                f"(use --steps > {start_step} with --allow-schedule-change to continue further)"
            )
        net.load_state_dict(ck["model_state_dict"], strict=True)
        runtime_fused = [g.get("fused") for g in optimizer.param_groups]
        base_rates = [g["base_lr"] for g in optimizer.param_groups]
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        # Preserve current runtime fused decision & base_lr across CPU/CUDA or --fused-adamw changes
        for idx, group in enumerate(optimizer.param_groups):
            group["base_lr"] = base_rates[idx]
            if "fused" in group:
                group["fused"] = (
                    runtime_fused[idx] if idx < len(runtime_fused) else (True if fused_used else None)
                )
        _optimizer_state_to_device(optimizer, policy.device)
        sampler.load_state_dict(ck["sampler_state"])
        best_info = ck.get("best") or {}
        best_val_ce = float(best_info.get("val_ce", float("inf")))
        best_step = int(best_info.get("step", 0))
        best_val_metrics = best_info.get("val_metrics")
        last_lr_scale = float((ck.get("lr_schedule") or {}).get("last_lr_scale", 1.0))
        a.out_dir.mkdir(parents=True, exist_ok=True)
        # If resuming into a new out_dir, carry over best.pt so summary.json's best_step stays valid
        src_best = resume_path.parent / "best.pt"
        dst_best = a.out_dir / "best.pt"
        if (
            resume_path.parent.resolve() != a.out_dir.resolve()
            and src_best.is_file()
            and not dst_best.is_file()
        ):
            _atomic_write_bytes(dst_best, lambda f: f.write(src_best.read_bytes()))
        atomic_write_json(a.out_dir / "run_resumed.json", run_meta)
        _truncate_curve_for_resume(a.out_dir / "curve.jsonl", start_step)
        restore_rng_state(ck["rng_state"])
        print(
            f"[global_sft] resumed from {resume_path} at step {start_step} (best_ce={best_val_ce:.4f}@{best_step})",
            flush=True,
        )
    else:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        with (a.out_dir / "run.json").open("x") as f:
            json.dump(run_meta, f, default=str, indent=2)

    curve_path = a.out_dir / "curve.jsonl"
    curve_mode = "a" if resuming else "x"
    pin = policy.device.type == "cuda"
    # Tuple: (step, loss, combat_loss|None, ooc_loss|None, solver_combat_loss|None, v3_prompt_loss|None, grad_norm, lr_scale)
    pending_logs: list[
        tuple[
            int,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor,
            float,
        ]
    ] = []
    last_val: dict[str, Any] | None = best_val_metrics
    last_row: dict[str, Any] | None = None

    def _materialize_pending() -> tuple[
        list[float],
        list[float] | None,
        list[float] | None,
        list[float] | None,
        list[float] | None,
        list[float],
    ]:
        losses = torch.stack([x[1] for x in pending_logs]).cpu().tolist()
        norms = torch.stack([x[6] for x in pending_logs]).cpu().tolist()
        cmb_losses = (
            torch.stack([x[2] for x in pending_logs if x[2] is not None]).cpu().tolist()
            if (joint_mode or v3_prompt_mode)
            else None
        )
        ooc_losses = (
            torch.stack([x[3] for x in pending_logs if x[3] is not None]).cpu().tolist()
            if joint_mode
            else None
        )
        solver_losses = (
            torch.stack([x[4] for x in pending_logs if x[4] is not None]).cpu().tolist()
            if v3_prompt_mode
            else None
        )
        prompt_losses = (
            torch.stack([x[5] for x in pending_logs if x[5] is not None]).cpu().tolist()
            if v3_prompt_mode
            else None
        )
        for idx, (st, _lt, _ct, _ot, _sct, _pt, _nt, _lr_sc) in enumerate(pending_logs):
            lv = losses[idx]
            nv = norms[idx]
            if not (math.isfinite(lv) and math.isfinite(nv)):
                pending_logs.clear()
                raise RuntimeError(f"non-finite loss or grad_norm at step {st}: loss={lv}, grad_norm={nv}")
            if joint_mode:
                assert cmb_losses is not None and ooc_losses is not None
                cv, ov = cmb_losses[idx], ooc_losses[idx]
                if not (math.isfinite(cv) and math.isfinite(ov)):
                    pending_logs.clear()
                    raise RuntimeError(
                        f"non-finite combat/ooc loss at step {st}: combat_loss={cv}, ooc_loss={ov}"
                    )
            if v3_prompt_mode:
                assert cmb_losses is not None and solver_losses is not None and prompt_losses is not None
                cv, sv, pv = cmb_losses[idx], solver_losses[idx], prompt_losses[idx]
                if not (math.isfinite(cv) and math.isfinite(sv) and math.isfinite(pv)):
                    pending_logs.clear()
                    raise RuntimeError(
                        f"non-finite combat/prompt loss at step {st}: combat_loss={cv}, "
                        f"solver_combat_loss={sv}, v3_prompt_loss={pv}"
                    )
        return losses, cmb_losses, ooc_losses, solver_losses, prompt_losses, norms

    def _flush_logs(
        log_f, *, attach_val_step: int | None = None, attach_val: dict[str, Any] | None = None
    ) -> None:
        nonlocal last_row
        if not pending_logs:
            return
        losses, cmb_losses, ooc_losses, solver_losses, prompt_losses, norms = _materialize_pending()
        for idx, (st, _lt, _ct, _ot, _sct, _pt, _nt, lr_sc) in enumerate(pending_logs):
            row: dict[str, Any] = {"step": st, "loss": float(losses[idx])}
            if joint_mode or v3_prompt_mode:
                assert cmb_losses is not None
                row["combat_loss"] = float(cmb_losses[idx])
            if v3_prompt_mode:
                assert solver_losses is not None and prompt_losses is not None
                row["solver_combat_loss"] = float(solver_losses[idx])
                row["v3_prompt_loss"] = float(prompt_losses[idx])
            if joint_mode:
                assert ooc_losses is not None
                row["ooc_loss"] = float(ooc_losses[idx])
            row["grad_norm"] = float(norms[idx])
            row["lr_scale"] = float(lr_sc)
            if attach_val is not None and st == attach_val_step:
                row["val"] = attach_val
                print(json.dumps(row, allow_nan=False), flush=True)
            print(json.dumps(row, allow_nan=False), file=log_f, flush=True)
            last_row = row
        pending_logs.clear()

    def _check_pending_finite() -> None:
        if not pending_logs:
            return
        _materialize_pending()

    n_steps_to_run = max(0, target_end_step - start_step)
    fetcher: Any
    if joint_mode:
        assert ooc_train_ex is not None and isinstance(sampler, JointBatchSampler)
        fetcher = AsyncJointBatchPrefetcher(
            policy,
            train_ex,
            ooc_train_ex,
            sampler,
            beta=a.beta,
            ooc_temp=a.ooc_temp,
            build_combat_target_fn=build_target_scores_cpu,
            prompt_examples=v3_prompt_train_ex if v3_prompt_mode else None,
            build_prompt_target_fn=build_v3_prompt_target_probs_cpu if v3_prompt_mode else None,
            prefetch=a.prefetch,
            pin_memory=pin,
            max_batches=n_steps_to_run,
        )
    elif v3_prompt_mode:
        assert v3_prompt_train_ex is not None and isinstance(sampler, CombatPromptBatchSampler)
        fetcher = AsyncCombatPromptBatchPrefetcher(
            policy,
            train_ex,
            v3_prompt_train_ex,
            sampler,
            beta=a.beta,
            build_combat_target_fn=build_target_scores_cpu,
            prefetch=a.prefetch,
            pin_memory=pin,
            max_batches=n_steps_to_run,
        )
    else:
        assert isinstance(sampler, BucketBatchSampler)
        fetcher = AsyncBatchPrefetcher(
            policy,
            train_ex,
            sampler,
            beta=a.beta,
            prefetch=a.prefetch,
            pin_memory=pin,
            max_batches=n_steps_to_run,
        )

    with curve_path.open(curve_mode) as log_f, fetcher:
        for step in range(start_step + 1, target_end_step + 1):
            net.train()
            last_lr_scale = _lr_mult(step, a.steps, cfg)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * last_lr_scale

            optimizer.zero_grad(set_to_none=True)
            if joint_mode and v3_prompt_mode:
                (
                    batch_cpu,
                    meta_cpu,
                    solver_target_cpu,
                    prompt_target_cpu,
                    ooc_target_cpu,
                    n_solver,
                    n_prompt,
                    post_snap,
                    _collate_s,
                ) = fetcher.next_batch()
                batch, meta = move_batch_to_device(batch_cpu, meta_cpu, policy.device, non_blocking=pin)
                solver_target = solver_target_cpu.to(policy.device, non_blocking=pin)
                prompt_target = prompt_target_cpu.to(policy.device, non_blocking=pin)
                ooc_target = ooc_target_cpu.to(policy.device, non_blocking=pin)
                logits = policy.logits_from_batch(batch, meta)
                loss, combat_ce, solver_ce, prompt_ce, ooc_ce, _, _, _ = joint_v3_objective_from_tensors(
                    logits,
                    solver_target,
                    prompt_target,
                    ooc_target,
                    n_solver,
                    n_prompt,
                    ce_mode=a.ce_mode,
                    combat_weight=a.combat_loss_weight,
                    ooc_weight=a.ooc_loss_weight,
                    combat_budget_objective_fn=combat_budget_objective_from_tensors,
                    combat_objective_fn=objective_from_tensors,
                )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), a.grad_clip, error_if_nonfinite=False)
                optimizer.step()
                pending_logs.append(
                    (
                        step,
                        loss.detach().float(),
                        combat_ce.detach().float(),
                        ooc_ce.detach().float(),
                        solver_ce.detach().float(),
                        prompt_ce.detach().float(),
                        norm.detach().float(),
                        last_lr_scale,
                    )
                )
            elif joint_mode:
                batch_cpu, meta_cpu, combat_target_cpu, ooc_target_cpu, n_combat, post_snap, _collate_s = (
                    fetcher.next_batch()
                )
                batch, meta = move_batch_to_device(batch_cpu, meta_cpu, policy.device, non_blocking=pin)
                combat_target = combat_target_cpu.to(policy.device, non_blocking=pin)
                ooc_target = ooc_target_cpu.to(policy.device, non_blocking=pin)
                logits = policy.logits_from_batch(batch, meta)
                loss, combat_ce, ooc_ce, _, _ = joint_objective_from_tensors(
                    logits,
                    combat_target,
                    ooc_target,
                    n_combat,
                    ce_mode=a.ce_mode,
                    combat_weight=a.combat_loss_weight,
                    ooc_weight=a.ooc_loss_weight,
                    combat_objective_fn=objective_from_tensors,
                )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), a.grad_clip, error_if_nonfinite=False)
                optimizer.step()
                pending_logs.append(
                    (
                        step,
                        loss.detach().float(),
                        combat_ce.detach().float(),
                        ooc_ce.detach().float(),
                        None,
                        None,
                        norm.detach().float(),
                        last_lr_scale,
                    )
                )
            elif v3_prompt_mode:
                batch_cpu, meta_cpu, solver_target_cpu, prompt_target_cpu, n_solver, post_snap, _collate_s = (
                    fetcher.next_batch()
                )
                batch, meta = move_batch_to_device(batch_cpu, meta_cpu, policy.device, non_blocking=pin)
                solver_target = solver_target_cpu.to(policy.device, non_blocking=pin)
                prompt_target = prompt_target_cpu.to(policy.device, non_blocking=pin)
                logits = policy.logits_from_batch(batch, meta)
                combat_ce, solver_ce, prompt_ce, _, _ = combat_budget_objective_from_tensors(
                    logits,
                    solver_target,
                    prompt_target,
                    n_solver,
                    ce_mode=a.ce_mode,
                    combat_objective_fn=objective_from_tensors,
                )
                combat_ce.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), a.grad_clip, error_if_nonfinite=False)
                optimizer.step()
                pending_logs.append(
                    (
                        step,
                        combat_ce.detach().float(),
                        combat_ce.detach().float(),
                        None,
                        solver_ce.detach().float(),
                        prompt_ce.detach().float(),
                        norm.detach().float(),
                        last_lr_scale,
                    )
                )
            else:
                batch_cpu, meta_cpu, target_cpu, post_snap, _collate_s = fetcher.next_batch()
                batch, meta = move_batch_to_device(batch_cpu, meta_cpu, policy.device, non_blocking=pin)
                target = target_cpu.to(policy.device, non_blocking=pin)
                logits = policy.logits_from_batch(batch, meta)
                ce, _ = objective_from_tensors(logits, target, a.ce_mode)
                ce.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), a.grad_clip, error_if_nonfinite=False)
                optimizer.step()
                pending_logs.append(
                    (step, ce.detach().float(), None, None, None, None, norm.detach().float(), last_lr_scale)
                )

            do_eval = (step % a.eval_every == 0) or (step == a.steps)
            do_save = a.save_every > 0 and step % a.save_every == 0 and step < a.steps
            do_resume_save = (
                (a.resume_every > 0 and step % a.resume_every == 0)
                or (a.resume_every == 0 and (do_save or do_eval))
                or (step == target_end_step)
            )
            # Check finiteness BEFORE saving any checkpoint so NaN/Inf never reaches disk
            if do_eval or do_save or do_resume_save or step == a.steps:
                _check_pending_finite()

            val_m: dict[str, Any] | None = None
            if do_eval:
                if joint_mode:
                    assert ooc_val_ex is not None
                    val_m = evaluate_joint(
                        policy,
                        val_ex,
                        ooc_val_ex,
                        cfg,
                        ooc_batch_size=ooc_batch_groups,
                        ooc_temp=a.ooc_temp,
                        combat_weight=a.combat_loss_weight,
                        ooc_weight=a.ooc_loss_weight,
                    )
                else:
                    val_m = evaluate(policy, val_ex, cfg)
                if v3_prompt_mode:
                    assert v3_prompt_val_ex is not None
                    vp_val_m = evaluate_v3_prompts(policy, v3_prompt_val_ex, batch_size=a.batch_groups)
                    val_m["v3_prompt_ce"] = vp_val_m["ce"]
                    val_m["v3_prompt_kl"] = vp_val_m["kl"]
                    val_m["v3_prompt_agree"] = vp_val_m["agree"]
                    val_m["v3_prompt"] = vp_val_m
                last_val = val_m
                if val_m["ce"] is not None and val_m["ce"] < best_val_ce:
                    best_val_ce = float(val_m["ce"])
                    best_step = step
                    best_val_metrics = val_m
                    atomic_torch_save(
                        build_infer_ckpt(
                            policy, step, bf16=a.save_bf16, val_metrics=val_m, extra_meta=extra_meta
                        ),
                        a.out_dir / "best.pt",
                    )
            if do_save:
                atomic_torch_save(
                    build_infer_ckpt(
                        policy, step, bf16=a.save_bf16, val_metrics=val_m, extra_meta=extra_meta
                    ),
                    a.out_dir / f"step{step}.pt",
                )
            if step == a.steps:
                atomic_torch_save(
                    build_infer_ckpt(
                        policy, step, bf16=a.save_bf16, val_metrics=val_m, extra_meta=extra_meta
                    ),
                    a.out_dir / "final.pt",
                )

            if (
                do_eval
                or do_save
                or do_resume_save
                or (step % a.log_every == 0)
                or (step == 1)
                or (step == target_end_step)
            ):
                _flush_logs(log_f, attach_val_step=step if val_m is not None else None, attach_val=val_m)

            if do_resume_save:
                save_resume_ckpt(
                    a.out_dir / "resume.pt",
                    policy=policy,
                    optimizer=optimizer,
                    sampler_state=sampler.state_dict_from_snapshot(post_snap),
                    step=step,
                    lr_schedule_meta=build_lr_schedule_meta(a, cfg, last_lr_scale),
                    best={"val_ce": best_val_ce, "step": best_step, "val_metrics": best_val_metrics},
                    config_check=config_check,
                )

    summary: dict[str, Any] = {
        "mode": mode_name,
        "init_ckpt": str(a.init_ckpt.resolve()) if a.init_ckpt is not None else None,
        "steps": a.steps,
        "completed_step": target_end_step,
        "resumed_from_step": start_step if resuming else 0,
        "fused_adamw": fused_used,
        "packed": policy.use_packed,
        "bf16": policy.bf16,
        "save_bf16": a.save_bf16,
        "best_val_ce": None if not math.isfinite(best_val_ce) else best_val_ce,
        "best_step": best_step,
        "final_val": last_val,
        "last_row": last_row,
        "cache": cache_info,
    }
    if joint_mode:
        summary["ooc_cache"] = ooc_cache_info
        summary["ooc_batch_groups"] = ooc_batch_groups
        summary["total_batch_groups"] = int(a.batch_groups) + int(ooc_batch_groups)
    if v3_prompt_mode:
        summary["v3_prompt_cache"] = v3_prompt_cache_info
        summary["solver_combat_batch_groups"] = solver_combat_batch_groups
        summary["v3_prompt_batch_groups"] = v3_prompt_batch_groups
        summary["combat_budget_batch_groups"] = int(a.batch_groups)
    atomic_write_json(a.out_dir / "summary.json", summary)
    return summary


def atomic_write_json(path: Path, obj: Any) -> None:
    data = (json.dumps(obj, default=str, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, lambda f: f.write(data))


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
