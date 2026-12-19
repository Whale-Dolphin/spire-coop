"""Optional V3 combat-prompt mixing helpers for `global_sft.py`.

Loads V3 prompt probability labels (`wire_int`, `step_id`, `host_actions`, `probs`)
backed by raw SpireHost frames from `v3_collect.open_dataset(...)`, enforces strict
`IN_COMBAT=1` combat-head routing and leak-free episode splitting / eval-seed exclusion,
and mixes prompt examples into the combat budget without changing OOC batch or loss share.
"""

from __future__ import annotations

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
from typing import Any, Callable, Sequence

import numpy as np
import torch
from spire.schema import G, Kind
from spire.tokenize import Sample

from spire_coop.models.global_policy import GlobalFrame, GlobalPolicy, move_batch_to_device, sample_seq_len
from spire_coop.multiplayer import v3_dataset as v3_collect
from spire_coop.multiplayer.distill.env_pool import load_all_excluded_mp_seeds
from spire_coop.multiplayer.global_data import PANEL_DIRS, RESERVED_3M_BAND
from spire_coop.multiplayer.global_joint import atomic_write_bytes, load_split_manifest

V3_PROMPT_CACHE_FORMAT = "global_v3_prompt_cache/1"
V3_PROMPT_SAMPLER_SEED_OFFSET = 2_000_003
DEFAULT_V3_PROMPT_FRAC = 0.125
PROBS_SUM_ATOL = 1e-4
TIE_EPS = 1e-12

_EXCLUDED_EVAL_SEEDS_CACHE: set[int] | None = None


def _get_excluded_eval_seeds() -> set[int]:
    global _EXCLUDED_EVAL_SEEDS_CACHE
    if _EXCLUDED_EVAL_SEEDS_CACHE is None:
        seeds: set[int] = set(load_all_excluded_mp_seeds(list(PANEL_DIRS)))
        _EXCLUDED_EVAL_SEEDS_CACHE = seeds
    return _EXCLUDED_EVAL_SEEDS_CACHE


@dataclass
class V3PromptExample:
    frame: GlobalFrame
    actions: np.ndarray  # [C] int64 ascending unique legal host action ids
    probs: np.ndarray  # [C] float64 target probabilities aligned with `actions`, summing to 1.0
    meta: dict[str, Any]
    seq_len: int = 0


# ---------------------------------------------------------------- budget & seed/split helpers


def resolve_v3_prompt_budget(
    combat_budget: int,
    *,
    prompt_batch_groups: int | None = None,
    prompt_frac: float | None = None,
) -> tuple[int, int]:
    """Split total combat budget `combat_budget` into `(solver_combat_batch_groups, v3_prompt_batch_groups)`.

    Carves V3 prompts strictly out of the combat budget so total combat rows stay `combat_budget`
    and OOC batch/loss proportions remain completely unchanged.
    """
    budget = int(combat_budget)
    if prompt_batch_groups is not None and prompt_frac is not None:
        raise ValueError("specify at most one of --v3-prompt-batch-groups and --v3-prompt-frac")
    if budget < 2:
        raise ValueError(f"V3 prompt mixing requires --batch-groups >= 2, got {budget}")

    if prompt_batch_groups is not None:
        n_prompt = int(prompt_batch_groups)
        if not (1 <= n_prompt < budget):
            raise ValueError(
                f"--v3-prompt-batch-groups must satisfy 1 <= k < --batch-groups ({budget}), got {n_prompt}"
            )
    else:
        frac = DEFAULT_V3_PROMPT_FRAC if prompt_frac is None else float(prompt_frac)
        if not (math.isfinite(frac) and 0.0 < frac < 1.0):
            raise ValueError(f"--v3-prompt-frac must be finite and in (0, 1), got {frac}")
        n_prompt = max(1, min(budget - 1, int(round(budget * frac))))

    n_solver = budget - n_prompt
    assert n_solver >= 1 and n_prompt >= 1 and (n_solver + n_prompt) == budget
    return n_solver, n_prompt


def v3_prompt_examples_key_hash(examples: Sequence[V3PromptExample]) -> str:
    keys = [(int(e.meta["wire_int"]), int(e.meta["step"])) for e in examples]
    return hashlib.sha256(json.dumps(keys).encode("utf-8")).hexdigest()


def verify_v3_prompt_seeds_excluded_from_eval(examples: Sequence[V3PromptExample]) -> None:
    """Reject any V3 prompt example whose `wire_int` touches eval panels or reserved 3M seed band."""
    excluded = _get_excluded_eval_seeds()
    lo, hi = int(RESERVED_3M_BAND[0]), int(RESERVED_3M_BAND[1])
    bad_reserved: list[int] = []
    bad_panel: list[int] = []
    for ex in examples:
        w = int(ex.meta["wire_int"])
        if lo <= w < hi:
            bad_reserved.append(w)
        elif w in excluded:
            bad_panel.append(w)
    if bad_reserved:
        raise ValueError(
            f"V3 prompt labels contain {len(set(bad_reserved))} seed(s) in reserved 3M band "
            f"[{lo}, {hi}): {sorted(set(bad_reserved))[:5]}"
        )
    if bad_panel:
        raise ValueError(
            f"V3 prompt labels contain {len(set(bad_panel))} evaluation panel seed(s): "
            f"{sorted(set(bad_panel))[:5]}"
        )


def split_v3_prompt_examples(
    examples: Sequence[V3PromptExample],
    *,
    split_manifest: Path | None = None,
    val_frac: float = 0.05,
    seed: int = 0,
) -> tuple[list[V3PromptExample], list[V3PromptExample], list[str], set[str] | None, set[str] | None]:
    """Episode-level leak-free split of V3 prompt examples into train and val.

    Precedence:
      1. Explicit `split_manifest` (`train_seeds` and `val_seeds` strictly disjoint).
      2. Explicit per-record `meta["split"]` (`"train"` / `"val"` on all records), with strict
         episode-seed disjointness check.
      3. Deterministic episode-level split using `val_frac` (`0.0` = train-only with empty val).
    """
    if not examples:
        raise ValueError("V3 prompt dataset is empty")
    if not (math.isfinite(val_frac) and 0.0 <= val_frac < 1.0):
        raise ValueError(f"v3_prompt_val_frac must be in [0, 1), got {val_frac}")

    if split_manifest is not None:
        m_train, m_val = load_split_manifest(split_manifest, require_train_seeds=True)
        assert m_train is not None
        allowed = m_train | m_val
        train_out: list[V3PromptExample] = []
        val_out: list[V3PromptExample] = []
        for ex in examples:
            s = str(ex.meta["seed"])
            if s not in allowed:
                raise ValueError(
                    f"V3 prompt seed {s} (step={ex.meta['step']}) is outside v3_prompt_split_manifest: {split_manifest}"
                )
            rec_split = ex.meta.get("split")
            if s in m_train:
                if rec_split is not None and rec_split != "train":
                    raise ValueError(
                        f"V3 prompt record (wire_int={ex.meta['wire_int']}, step={ex.meta['step']}) "
                        f"has split={rec_split!r} conflicting with manifest train_seeds"
                    )
                train_out.append(ex)
            else:
                if rec_split is not None and rec_split != "val":
                    raise ValueError(
                        f"V3 prompt record (wire_int={ex.meta['wire_int']}, step={ex.meta['step']}) "
                        f"has split={rec_split!r} conflicting with manifest val_seeds"
                    )
                val_out.append(ex)
        return train_out, val_out, sorted(m_val), m_train, m_val

    has_split = [ex.meta.get("split") is not None for ex in examples]
    if any(has_split):
        if not all(has_split):
            raise ValueError(
                "V3 prompt labels have inconsistent 'split' field (present on only some records)"
            )
        train_out = []
        val_out = []
        for ex in examples:
            sp = str(ex.meta["split"])
            if sp == "train":
                train_out.append(ex)
            elif sp == "val":
                val_out.append(ex)
            else:
                raise ValueError(f"unsupported V3 prompt split value: {sp!r} (expected 'train' or 'val')")
        tr_seeds = {str(e.meta["seed"]) for e in train_out}
        va_seeds = {str(e.meta["seed"]) for e in val_out}
        overlap = tr_seeds & va_seeds
        if overlap:
            raise ValueError(
                f"V3 prompt train/val seed leakage in explicit split tags ({len(overlap)} seeds): "
                f"{sorted(overlap)[:5]}"
            )
        return train_out, val_out, sorted(va_seeds), None, None

    if val_frac == 0.0:
        return list(examples), [], [], None, None

    episodes = sorted({str(ex.meta["seed"]) for ex in examples})
    if len(episodes) < 2:
        raise ValueError(
            f"cannot split {len(episodes)} V3 prompt episode into leak-free train and val; "
            "pass --v3-prompt-val-frac 0 for train-only prompts or provide >= 2 episodes"
        )
    n_val = max(1, min(len(episodes) - 1, int(round(len(episodes) * float(val_frac)))))
    val_set = set(random.Random(int(seed)).sample(episodes, n_val))
    train_out = [ex for ex in examples if str(ex.meta["seed"]) not in val_set]
    val_out = [ex for ex in examples if str(ex.meta["seed"]) in val_set]
    return train_out, val_out, sorted(val_set), None, None


# ---------------------------------------------------------------- loading & atomic cache


def _resolve_label_files(label_paths: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for p in label_paths:
        rp = Path(p).resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"V3 prompt label file not found: {p}")
        if rp not in seen:
            seen.add(rp)
            files.append(rp)
    if not files:
        raise ValueError("at least one V3 prompt label file is required")
    return sorted(files)


def compute_v3_prompt_cache_fingerprint(
    policy: GlobalPolicy,
    label_paths: Sequence[Path],
    data_dirs: Sequence[Path],
    *,
    exclude_path: Path | None = None,
    extra_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict fingerprint of label JSONLs, v3_collect data dirs, vocab, tokenizer, and SearchTask.to_global_frame."""
    excl = Path(exclude_path).resolve() if exclude_path is not None else None
    label_entries = []
    for fp in _resolve_label_files(label_paths):
        st = fp.stat()
        label_entries.append({"path": str(fp), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})

    dir_entries = []
    for d in sorted(Path(p).resolve() for p in data_dirs):
        if not d.is_dir():
            raise FileNotFoundError(f"v3_collect directory not found: {d}")
        files = []
        candidates = [
            d / "manifest.json",
            d / "episodes.jsonl",
            d / "keyframes.jsonl",
            *sorted(d.glob("*.npz")),
        ]
        seen_names: set[str] = set()
        for fp in candidates:
            if fp.name in seen_names or not fp.is_file():
                continue
            if excl is not None and fp.resolve() == excl:
                continue
            seen_names.add(fp.name)
            st = fp.stat()
            files.append({"name": fp.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
        dir_entries.append({"dir": str(d), "files": files})

    encode_src = inspect.getsource(v3_collect.SearchTask.to_global_frame)
    tok_cfg = dataclasses.asdict(policy.tok.config) if dataclasses.is_dataclass(policy.tok.config) else {}
    body: dict[str, Any] = {
        "cache_format": V3_PROMPT_CACHE_FORMAT,
        "game_version": str(policy.vocab.game_version),
        "vocab_hash": int(policy.vocab.hash),
        "tok_config": tok_cfg,
        "tok_raw_width": int(policy.tok.layout.width),
        "promote_powers": bool(policy.promote_powers),
        "encode_sha256": hashlib.sha256(encode_src.encode("utf-8")).hexdigest(),
        "label_files": label_entries,
        "data_dirs": dir_entries,
    }
    if extra_fingerprint is not None:
        body["extra_fingerprint"] = extra_fingerprint
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    return {"digest": digest, "detail": body}


def _load_v3_prompts_from_jsonl(
    policy: GlobalPolicy,
    label_paths: Sequence[Path],
    data_dirs: Sequence[Path],
) -> tuple[list[V3PromptExample], Counter]:
    files = _resolve_label_files(label_paths)
    ds = v3_collect.open_dataset(data_dirs, vocab=policy.vocab, strict_version=True)
    counts: Counter = Counter()
    examples: list[V3PromptExample] = []
    promote_powers = bool(policy.promote_powers)
    g_in_combat_slot = policy.g_in_combat_slot

    try:
        kf_index: dict[tuple[int, int], v3_collect.KeyframeRecord] = {}
        for kf in ds.keyframes:
            key = (int(kf.wire_int), int(kf.step_id))
            if key in kf_index:
                raise ValueError(
                    f"duplicate (wire_int={key[0]}, step_id={key[1]}) across v3_collect data dirs"
                )
            kf_index[key] = kf

        seen_keys: set[tuple[int, int]] = set()
        for fp in files:
            with fp.open("r", encoding="utf-8") as f:
                for lineno, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        raise ValueError(f"expected JSON object in {fp.name}:{lineno}")
                    for req in ("wire_int", "step_id", "host_actions", "probs"):
                        if req not in rec:
                            raise ValueError(f"missing required field {req!r} in {fp.name}:{lineno}")

                    wire_int = int(rec["wire_int"])
                    step_id = int(rec["step_id"])
                    key = (wire_int, step_id)
                    if key in seen_keys:
                        raise ValueError(
                            f"duplicate V3 prompt label (wire_int={wire_int}, step_id={step_id}) in {fp.name}:{lineno}"
                        )
                    seen_keys.add(key)

                    kf = kf_index.get(key)
                    if kf is None:
                        raise ValueError(
                            f"V3 prompt label (wire_int={wire_int}, step_id={step_id}) in {fp.name}:{lineno} "
                            "not found in v3_collect data dirs"
                        )

                    # Optional metadata cross-checks when provided by labeler
                    if rec.get("keyframe_id") is not None and str(rec["keyframe_id"]) != kf.keyframe_id:
                        raise ValueError(
                            f"keyframe_id mismatch in {fp.name}:{lineno}: {rec['keyframe_id']!r} != {kf.keyframe_id!r}"
                        )
                    if rec.get("seed") is not None and str(rec["seed"]) != str(kf.seed):
                        raise ValueError(
                            f"seed mismatch in {fp.name}:{lineno}: {rec['seed']!r} != {kf.seed!r}"
                        )
                    if rec.get("vocab_hash") is not None and int(rec["vocab_hash"]) != int(policy.vocab.hash):
                        raise ValueError(
                            f"vocab_hash mismatch in {fp.name}:{lineno}: {rec['vocab_hash']} != {policy.vocab.hash}"
                        )
                    if rec.get("game_version") is not None and str(rec["game_version"]) != str(
                        policy.vocab.game_version
                    ):
                        raise ValueError(
                            f"game_version mismatch in {fp.name}:{lineno}: "
                            f"{rec['game_version']!r} != {policy.vocab.game_version!r}"
                        )
                    if rec.get("n_seats") is not None and int(rec["n_seats"]) != int(kf.n_seats):
                        raise ValueError(
                            f"n_seats mismatch in {fp.name}:{lineno}: {rec['n_seats']} != {kf.n_seats}"
                        )
                    if rec.get("kind") is not None:
                        rec_kind = rec["kind"]
                        if isinstance(rec_kind, str):
                            if rec_kind.upper() != kf.kind_name.upper():
                                raise ValueError(
                                    f"kind mismatch in {fp.name}:{lineno}: {rec_kind!r} != {kf.kind_name!r}"
                                )
                        elif int(rec_kind) != int(kf.kind):
                            raise ValueError(f"kind mismatch in {fp.name}:{lineno}: {rec_kind} != {kf.kind}")
                    if rec.get("frame_sha256") is not None and str(rec["frame_sha256"]) != kf.frame_sha256:
                        raise ValueError(f"frame_sha256 mismatch in {fp.name}:{lineno}")
                    if rec.get("in_combat") is not None and not bool(rec["in_combat"]):
                        raise ValueError(
                            f"non-combat V3 prompt record (in_combat=False) in {fp.name}:{lineno}; "
                            "combat-head routing requires IN_COMBAT=1"
                        )

                    raw_host_actions = rec["host_actions"]
                    raw_probs = rec["probs"]
                    if not isinstance(raw_host_actions, list) or not isinstance(raw_probs, list):
                        raise ValueError(f"host_actions and probs must be lists in {fp.name}:{lineno}")
                    host_actions = np.asarray(raw_host_actions, dtype=np.int64)
                    probs = np.asarray(raw_probs, dtype=np.float64)
                    if (
                        host_actions.ndim != 1
                        or probs.ndim != 1
                        or len(host_actions) == 0
                        or len(host_actions) != len(probs)
                        or len(set(host_actions.tolist())) != len(host_actions)
                    ):
                        raise ValueError(
                            f"invalid host_actions/probs shape or duplicates in {fp.name}:{lineno}"
                        )
                    if (not np.isfinite(probs).all()) or bool((probs < 0.0).any()):
                        raise ValueError(f"non-finite or negative probs in {fp.name}:{lineno}")
                    prob_sum = float(probs.sum())
                    if not math.isclose(prob_sum, 1.0, rel_tol=0.0, abs_tol=PROBS_SUM_ATOL):
                        raise ValueError(f"probs must sum to 1.0 (got {prob_sum:.8f}) in {fp.name}:{lineno}")
                    probs = probs / prob_sum

                    task = ds.build_search_task(kf, verify_frame=True)
                    frame_in_combat = bool(int(task.frame.gvals[int(G.IN_COMBAT)]) != 0)
                    if not (frame_in_combat and bool(kf.in_combat)):
                        raise ValueError(
                            f"V3 prompt record (wire_int={wire_int}, step_id={step_id}) in {fp.name}:{lineno} "
                            f"is not IN_COMBAT (frame_in_combat={frame_in_combat}, phase={kf.phase}, kind={kf.kind_name}); "
                            "combat-head routing requires IN_COMBAT=1"
                        )

                    if int(host_actions.min()) < 0 or int(host_actions.max()) >= task.frame.n_actions:
                        raise ValueError(
                            f"host_actions out of bounds [0, {task.frame.n_actions}) in {fp.name}:{lineno}"
                        )
                    if set(host_actions.tolist()) != set(kf.legal_host_actions):
                        raise ValueError(
                            f"host_actions {sorted(host_actions.tolist())} != recorded legal_host_actions "
                            f"{sorted(kf.legal_host_actions)} in {fp.name}:{lineno}"
                        )

                    # Canonicalize ascending action order while preserving exact action <-> prob alignment
                    order = np.argsort(host_actions, kind="mergesort")
                    actions_sorted = host_actions[order].astype(np.int64, copy=True)
                    probs_sorted = probs[order].astype(np.float64, copy=True)

                    gframe = task.to_global_frame(policy.tok)
                    if (
                        gframe.sample.n_actions != len(gframe.legal)
                        or not bool(gframe.legal[actions_sorted].all())
                        or int(gframe.legal.sum()) != len(actions_sorted)
                    ):
                        raise ValueError(
                            f"restored V3 prompt frame/legal mask mismatch in {fp.name}:{lineno}"
                        )
                    if g_in_combat_slot is not None and int(gframe.sample.raw[0, g_in_combat_slot]) == 0:
                        raise ValueError(
                            f"encoded sample has IN_COMBAT=0 at slot {g_in_combat_slot} in {fp.name}:{lineno}"
                        )

                    top1_action = int(actions_sorted[int(probs_sorted.argmax())])
                    meta: dict[str, Any] = {
                        "wire_int": wire_int,
                        "seed": str(kf.seed),
                        "step": step_id,
                        "keyframe_id": str(kf.keyframe_id),
                        "n_seats": int(kf.n_seats),
                        "seat": int(kf.acting_seat),
                        "kind": int(kf.kind),
                        "phase": str(kf.phase),
                        "in_combat": True,
                        "top1_action": top1_action,
                    }
                    if rec.get("split") is not None:
                        meta["split"] = str(rec["split"])

                    examples.append(
                        V3PromptExample(
                            frame=gframe,
                            actions=actions_sorted,
                            probs=probs_sorted,
                            meta=meta,
                            seq_len=sample_seq_len(gframe.sample, promote_powers=promote_powers),
                        )
                    )
                    counts["kept"] += 1
                    counts[f"phase_{kf.phase}"] += 1
    finally:
        ds.close()

    if not examples:
        raise ValueError(f"no V3 prompt records found in {[str(p) for p in files]}")
    verify_v3_prompt_seeds_excluded_from_eval(examples)
    return examples, counts


def save_v3_prompt_tokenized_cache(
    cache_path: Path,
    examples: Sequence[V3PromptExample],
    counts: Counter,
    fingerprint: dict[str, Any],
) -> None:
    """Save tokenized V3PromptExamples atomically into an uncompressed .npz file."""
    n = len(examples)
    raw_w = int(examples[0].frame.sample.raw.shape[1]) if n else 0
    hist_w = int(examples[0].frame.sample.history.shape[0]) if n else 0
    has_ban = any(e.frame.sample.ban_cards is not None for e in examples)

    types_cat = np.concatenate([e.frame.sample.types for e in examples]) if n else np.zeros(0, dtype=np.int8)
    raw_cat = (
        np.concatenate([e.frame.sample.raw for e in examples], axis=0)
        if n
        else np.zeros((0, raw_w), dtype=np.int16)
    )
    rel_cat = (
        np.concatenate([e.frame.sample.rel for e in examples], axis=0)
        if n
        else np.zeros((0, 3), dtype=np.int16)
    )
    edges_parts = [e.frame.sample.edges for e in examples if len(e.frame.sample.edges)]
    edges_cat = np.concatenate(edges_parts, axis=0) if edges_parts else np.zeros((0, 3), dtype=np.int16)
    cond_mat = (
        np.stack([e.frame.sample.cond for e in examples], axis=0) if n else np.zeros((0, 6), dtype=np.int16)
    )
    counts_mat = np.array([e.frame.sample.counts for e in examples], dtype=np.int32).reshape(n, 4)
    hist_mat = (
        np.stack([e.frame.sample.history for e in examples], axis=0)
        if n
        else np.zeros((0, hist_w), dtype=np.int16)
    )

    row_off = np.zeros(n + 1, dtype=np.int64)
    edge_off = np.zeros(n + 1, dtype=np.int64)
    legal_off = np.zeros(n + 1, dtype=np.int64)
    cand_off = np.zeros(n + 1, dtype=np.int64)
    if n:
        np.cumsum([int(sum(e.frame.sample.counts)) for e in examples], out=row_off[1:])
        np.cumsum([int(e.frame.sample.edges.shape[0]) for e in examples], out=edge_off[1:])
        np.cumsum([int(len(e.frame.legal)) for e in examples], out=legal_off[1:])
        np.cumsum([int(len(e.actions)) for e in examples], out=cand_off[1:])

    legal_cat = (
        np.concatenate([e.frame.legal.astype(np.bool_) for e in examples])
        if n
        else np.zeros(0, dtype=np.bool_)
    )
    actions_cat = np.concatenate([e.actions for e in examples]) if n else np.zeros(0, dtype=np.int64)
    probs_cat = np.concatenate([e.probs for e in examples]) if n else np.zeros(0, dtype=np.float64)

    ban_off = np.zeros(n + 1, dtype=np.int64)
    ban_present = np.zeros(n, dtype=np.bool_)
    if has_ban:
        ban_parts = []
        for i, e in enumerate(examples):
            bc = e.frame.sample.ban_cards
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
        "cache_format": V3_PROMPT_CACHE_FORMAT,
        "fingerprint": fingerprint["digest"],
        "fingerprint_detail": fingerprint["detail"],
        "counts": dict(counts),
        "n_records": n,
        "meta_rows": [
            [
                int(e.meta["wire_int"]),
                str(e.meta["seed"]),
                int(e.meta["step"]),
                str(e.meta["keyframe_id"]),
                int(e.meta["n_seats"]),
                int(e.meta["seat"]),
                int(e.meta["kind"]),
                str(e.meta["phase"]),
                int(e.meta["top1_action"]),
                e.meta.get("split"),
                int(e.seq_len),
            ]
            for e in examples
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
        "probs": probs_cat,
        "cand_off": cand_off,
        "ban_cards": ban_cat,
        "ban_off": ban_off,
        "ban_present": ban_present,
    }
    atomic_write_bytes(cache_path, lambda f: np.savez(f, **arrays))


def load_v3_prompt_tokenized_cache(
    cache_path: Path,
    expected_fingerprint: dict[str, Any],
    *,
    g_in_combat_slot: int | None = None,
) -> tuple[list[V3PromptExample], Counter] | None:
    """Load tokenized V3PromptExamples if cache matches fingerprint; return None on miss/invalid."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as z:
            meta_obj = json.loads(z["meta_json"].tobytes().decode("utf-8"))
            if meta_obj.get("cache_format") != V3_PROMPT_CACHE_FORMAT:
                return None
            if meta_obj.get("fingerprint") != expected_fingerprint["digest"]:
                return None
            n = int(meta_obj["n_records"])
            meta_rows = meta_obj["meta_rows"]
            if n < 0 or len(meta_rows) != n:
                return None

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
            probs_cat = np.array(z["probs"], copy=True)
            cand_off = z["cand_off"]
            ban_cat = np.array(z["ban_cards"], copy=True)
            ban_off = z["ban_off"]
            ban_present = z["ban_present"]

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
                and len(probs_cat) == len(actions_cat)
                and _valid_off(row_off, len(types_cat))
                and _valid_off(edge_off, len(edges_cat))
                and _valid_off(legal_off, len(legal_cat))
                and _valid_off(cand_off, len(actions_cat))
                and _valid_off(ban_off, len(ban_cat))
                and (n == 0 or np.array_equal(np.diff(row_off), counts_mat.sum(axis=1)))
            ):
                return None

            examples: list[V3PromptExample] = []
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
                if g_in_combat_slot is not None and int(sample.raw[0, g_in_combat_slot]) == 0:
                    return None
                wire_int, seed, step, kf_id, n_seats, seat, kind, phase, top1, split_val, seq_len = meta_rows[
                    i
                ]
                meta: dict[str, Any] = {
                    "wire_int": int(wire_int),
                    "seed": str(seed),
                    "step": int(step),
                    "keyframe_id": str(kf_id),
                    "n_seats": int(n_seats),
                    "seat": int(seat),
                    "kind": int(kind),
                    "phase": str(phase),
                    "in_combat": True,
                    "top1_action": int(top1),
                }
                if split_val is not None:
                    meta["split"] = str(split_val)
                examples.append(
                    V3PromptExample(
                        frame=GlobalFrame(sample, legal_cat[l0:l1]),
                        actions=actions_cat[c0:c1],
                        probs=probs_cat[c0:c1],
                        meta=meta,
                        seq_len=int(seq_len),
                    )
                )
            counts = Counter({k: int(v) for k, v in meta_obj.get("counts", {}).items()})
            return examples, counts
    except Exception:
        return None


def load_v3_prompt_data(
    policy: GlobalPolicy,
    label_paths: Sequence[Path],
    data_dirs: Sequence[Path],
    *,
    cache_path: Path | None = None,
    cache_info: dict[str, Any] | None = None,
    extra_fingerprint: dict[str, Any] | None = None,
) -> tuple[list[V3PromptExample], Counter]:
    """Load tokenized V3 prompt examples (optionally backed by an atomic invalidated cache)."""
    fp = (
        compute_v3_prompt_cache_fingerprint(
            policy,
            label_paths,
            data_dirs,
            exclude_path=cache_path,
            extra_fingerprint=extra_fingerprint,
        )
        if cache_path is not None
        else None
    )
    loaded = (
        load_v3_prompt_tokenized_cache(cache_path, fp, g_in_combat_slot=policy.g_in_combat_slot)
        if (cache_path is not None and fp is not None)
        else None
    )
    if loaded is not None:
        examples, counts = loaded
        verify_v3_prompt_seeds_excluded_from_eval(examples)
        hit = True
    else:
        examples, counts = _load_v3_prompts_from_jsonl(policy, label_paths, data_dirs)
        hit = False
        if cache_path is not None and fp is not None:
            save_v3_prompt_tokenized_cache(cache_path, examples, counts, fp)

    if cache_info is not None:
        cache_info.update(
            {
                "cache_path": str(cache_path) if cache_path is not None else None,
                "cache_hit": hit,
                "fingerprint": fp["digest"] if fp is not None else None,
                "records": len(examples),
            }
        )
    return examples, counts


# ---------------------------------------------------------------- target, objective, sampler, prefetcher


def build_v3_prompt_target_probs_cpu(
    examples: Sequence[V3PromptExample],
    max_actions: int,
    *,
    pin_memory: bool = False,
) -> torch.Tensor:
    probs = np.zeros((len(examples), int(max_actions)), dtype=np.float32)
    for row, ex in enumerate(examples):
        probs[row, ex.actions] = ex.probs.astype(np.float32)
    t = torch.from_numpy(probs)
    return t.pin_memory() if pin_memory else t


def v3_prompt_objective_from_tensors(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy and KL(p || student) over the legal action set for V3 prompt probability targets."""
    if logits.ndim != 2 or tuple(logits.shape) != tuple(target_probs.shape):
        raise ValueError(
            f"V3 prompt logits/target shape mismatch: logits={tuple(logits.shape)} vs target={tuple(target_probs.shape)}"
        )
    logits_f = logits.float()
    p = target_probs.float()
    pos = p > 0.0
    logp = logits_f.log_softmax(-1)
    safe_logp = torch.where(pos, logp, torch.zeros_like(logp))
    ce = -(p * safe_logp).sum(-1).mean()
    log_p = torch.where(pos, torch.log(p.clamp_min(1e-30)), torch.zeros_like(p))
    kl = (p * (log_p - safe_logp)).sum(-1).mean()
    return ce, kl


def combat_budget_objective_from_tensors(
    logits: torch.Tensor,
    solver_target: torch.Tensor,
    prompt_target_probs: torch.Tensor,
    n_solver: int,
    *,
    ce_mode: str,
    combat_objective_fn: Callable[[torch.Tensor, torch.Tensor, str], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact per-example mean CE across a mixed combat budget `[solver_combat, v3_prompt]`.

    Returns `(combat_ce, solver_ce, prompt_ce, solver_outside, prompt_kl)`.
    """
    if logits.ndim != 2:
        raise ValueError(f"expected 2D logits, got {tuple(logits.shape)}")
    B_c = int(logits.shape[0])
    n_prompt = B_c - int(n_solver)
    if not (0 < n_solver < B_c):
        raise ValueError(f"invalid n_solver={n_solver} for combat batch size {B_c}")
    if int(solver_target.shape[0]) != n_solver or int(prompt_target_probs.shape[0]) != n_prompt:
        raise ValueError(
            f"combat target row count mismatch: solver={solver_target.shape[0]}, prompt={prompt_target_probs.shape[0]}, "
            f"n_solver={n_solver}, total_combat={B_c}"
        )
    solver_ce, solver_outside = combat_objective_fn(logits[:n_solver], solver_target, ce_mode)
    prompt_ce, prompt_kl = v3_prompt_objective_from_tensors(logits[n_solver:], prompt_target_probs)
    combat_ce = (float(n_solver) * solver_ce + float(n_prompt) * prompt_ce) / float(B_c)
    return combat_ce, solver_ce, prompt_ce, solver_outside, prompt_kl


class CombatPromptBatchSampler:
    """Coordinated dual-stream length-bucketed sampler (solver combat + V3 prompt) within combat budget."""

    VERSION = 1

    def __init__(self, combat_sampler: Any, prompt_sampler: Any) -> None:
        self.combat = combat_sampler
        self.v3_prompt = prompt_sampler

    def __iter__(self):
        return self

    def __next__(self) -> tuple[list[int], list[int]]:
        return next(self.combat), next(self.v3_prompt)

    def snapshot(self) -> tuple[Any, Any]:
        return (self.combat.snapshot(), self.v3_prompt.snapshot())

    def state_dict_from_snapshot(self, snap: tuple[Any, Any]) -> dict[str, Any]:
        c_snap, p_snap = snap
        return {
            "version": self.VERSION,
            "mode": "combat_v3_prompt",
            "combat": self.combat.state_dict_from_snapshot(c_snap),
            "v3_prompt": self.v3_prompt.state_dict_from_snapshot(p_snap),
        }

    def state_dict(self) -> dict[str, Any]:
        return self.state_dict_from_snapshot(self.snapshot())

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("version") != self.VERSION
            or state.get("mode") != "combat_v3_prompt"
        ):
            raise ValueError(f"unsupported combat+v3_prompt sampler state: {state!r}")
        if "combat" not in state or "v3_prompt" not in state:
            raise ValueError("combat+v3_prompt sampler state missing 'combat' or 'v3_prompt' entry")
        self.combat.load_state_dict(state["combat"])
        self.v3_prompt.load_state_dict(state["v3_prompt"])


class AsyncCombatPromptBatchPrefetcher:
    """Single-worker background CPU collation/pinning for mixed solver-combat + V3-prompt batches."""

    def __init__(
        self,
        policy: GlobalPolicy,
        combat_examples: Sequence[Any],
        prompt_examples: Sequence[V3PromptExample],
        sampler: CombatPromptBatchSampler,
        *,
        beta: float,
        build_combat_target_fn: Callable[..., torch.Tensor],
        prefetch: int = 2,
        pin_memory: bool = False,
        max_batches: int | None = None,
    ) -> None:
        self.policy = policy
        self.combat_examples = combat_examples
        self.prompt_examples = prompt_examples
        self.sampler = sampler
        self.beta = float(beta)
        self._build_combat_target = build_combat_target_fn
        self.prefetch = max(0, int(prefetch))
        self.pin_memory = bool(pin_memory)
        self.max_batches = None if max_batches is None else max(0, int(max_batches))
        self._submitted = 0
        self._closed = False
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="global_v3_prompt_prefetch")
            if self.prefetch > 0
            else None
        )
        self._q: deque[tuple[Future, tuple[Any, Any]]] = deque()

    def _prepare(self, idxs: tuple[list[int], list[int]]):
        t0 = time.perf_counter()
        c_idxs, p_idxs = idxs
        part_c = [self.combat_examples[i] for i in c_idxs]
        part_p = [self.prompt_examples[i] for i in p_idxs]
        frames = [e.frame for e in part_c] + [e.frame for e in part_p]
        batch, meta = self.policy.collate(frames, pin_memory=self.pin_memory)
        max_a = int(batch["act_mask"].shape[1])
        solver_target = self._build_combat_target(part_c, max_a, self.beta, pin_memory=self.pin_memory)
        prompt_target = build_v3_prompt_target_probs_cpu(part_p, max_a, pin_memory=self.pin_memory)
        return batch, meta, solver_target, prompt_target, len(part_c), time.perf_counter() - t0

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
            raise RuntimeError("AsyncCombatPromptBatchPrefetcher is closed")
        if self._pool is None:
            idxs = next(self.sampler)
            snap = self.sampler.snapshot()
            batch, meta, solver_target, prompt_target, n_solver, collate_s = self._prepare(idxs)
            return batch, meta, solver_target, prompt_target, n_solver, snap, collate_s
        while len(self._q) < self.prefetch and (
            self.max_batches is None or self._submitted < self.max_batches
        ):
            self._enqueue_one()
        if not self._q:
            self._enqueue_one()
        fut, snap = self._q.popleft()
        self._enqueue_one()
        batch, meta, solver_target, prompt_target, n_solver, collate_s = fut.result()
        return batch, meta, solver_target, prompt_target, n_solver, snap, collate_s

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


# ---------------------------------------------------------------- V3 prompt evaluation metrics


class _PromptMetricBucket:
    def __init__(self) -> None:
        self.n = 0
        self.ce_sum = 0.0
        self.kl_sum = 0.0
        self.tv_sum = 0.0
        self.agree_sum = 0.0

    def add(self, *, ce: float, kl: float, tv: float, agree: float) -> None:
        self.n += 1
        self.ce_sum += ce
        self.kl_sum += kl
        self.tv_sum += tv
        self.agree_sum += agree

    def finalize(self) -> dict[str, Any]:
        if self.n == 0:
            return {"ce": None, "kl": None, "tv": None, "agree": None, "n": 0}
        return {
            "ce": self.ce_sum / self.n,
            "kl": self.kl_sum / self.n,
            "tv": self.tv_sum / self.n,
            "agree": self.agree_sum / self.n,
            "n": self.n,
        }


class V3PromptEvalMetricsAccumulator:
    """Computes V3 prompt CE, KL(p || model), TV, and tie-aware Top-1 agree overall, by Kind, and by seats."""

    def __init__(self) -> None:
        self.overall = _PromptMetricBucket()
        self.by_kind: dict[str, _PromptMetricBucket] = {}
        self.by_seats: dict[str, _PromptMetricBucket] = {}

    def update(self, logits: torch.Tensor, examples: Sequence[V3PromptExample]) -> None:
        if logits.ndim != 2 or int(logits.shape[0]) != len(examples):
            raise ValueError(
                f"logits batch size {tuple(logits.shape)} does not match {len(examples)} V3 prompt examples"
            )
        if len(examples) == 0:
            return
        logp_all = logits.detach().float().log_softmax(-1).cpu().numpy()
        for i, ex in enumerate(examples):
            lp = logp_all[i, ex.actions].astype(np.float64)
            q_mod = np.exp(lp)
            if not np.isfinite(lp).all() or not np.isclose(q_mod.sum(), 1.0, atol=1e-4):
                raise ValueError(
                    f"invalid V3 prompt model probabilities for wire_int={ex.meta.get('wire_int')} "
                    f"step={ex.meta.get('step')}"
                )
            p = np.asarray(ex.probs, dtype=np.float64)
            pos = p > 0.0
            ce = float(-(p[pos] * lp[pos]).sum())
            kl = float((p[pos] * (np.log(p[pos]) - lp[pos])).sum())
            tv = float(np.abs(p - q_mod).sum() / 2.0)
            pred_idx = int(lp.argmax())
            agree = 1.0 if float(p[pred_idx]) >= float(p.max()) - TIE_EPS else 0.0

            rec = dict(ce=ce, kl=kl, tv=tv, agree=agree)
            self.overall.add(**rec)
            kind_val = ex.meta.get("kind")
            if kind_val is not None:
                kind_name = Kind(int(kind_val)).name
                self.by_kind.setdefault(kind_name, _PromptMetricBucket()).add(**rec)
            n_seats = ex.meta.get("n_seats")
            if n_seats is not None:
                self.by_seats.setdefault(str(int(n_seats)), _PromptMetricBucket()).add(**rec)

    def finalize(self) -> dict[str, Any]:
        out = self.overall.finalize()
        out["by_kind"] = {k: self.by_kind[k].finalize() for k in sorted(self.by_kind)}
        out["by_seats"] = {
            k: self.by_seats[k].finalize() for k in sorted(self.by_seats, key=lambda x: int(x))
        }
        return out


@torch.no_grad()
def evaluate_v3_prompts(
    policy: GlobalPolicy,
    examples: Sequence[V3PromptExample],
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    was_training = policy.net.training
    policy.net.eval()
    try:
        acc = V3PromptEvalMetricsAccumulator()
        if not examples:
            return acc.finalize()
        order = sorted(range(len(examples)), key=lambda i: examples[i].seq_len)
        pin = policy.device.type == "cuda"
        step_sz = max(1, int(batch_size))
        for start in range(0, len(order), step_sz):
            part = [examples[i] for i in order[start : start + step_sz]]
            batch, meta = policy.collate([e.frame for e in part], pin_memory=pin)
            batch, meta = move_batch_to_device(batch, meta, policy.device, non_blocking=pin)
            logits = policy.logits_from_batch(batch, meta)
            acc.update(logits, part)
        return acc.finalize()
    finally:
        policy.net.train(was_training)


__all__ = [
    "AsyncCombatPromptBatchPrefetcher",
    "CombatPromptBatchSampler",
    "DEFAULT_V3_PROMPT_FRAC",
    "V3PromptEvalMetricsAccumulator",
    "V3PromptExample",
    "V3_PROMPT_CACHE_FORMAT",
    "V3_PROMPT_SAMPLER_SEED_OFFSET",
    "build_v3_prompt_target_probs_cpu",
    "combat_budget_objective_from_tensors",
    "compute_v3_prompt_cache_fingerprint",
    "evaluate_v3_prompts",
    "load_v3_prompt_data",
    "load_v3_prompt_tokenized_cache",
    "resolve_v3_prompt_budget",
    "save_v3_prompt_tokenized_cache",
    "split_v3_prompt_examples",
    "v3_prompt_examples_key_hash",
    "v3_prompt_objective_from_tensors",
    "verify_v3_prompt_seeds_excluded_from_eval",
]
