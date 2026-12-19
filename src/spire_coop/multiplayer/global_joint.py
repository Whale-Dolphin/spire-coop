"""Joint Combat + OOC training helpers for `global_sft.py`.

Provides:
  - Strict manifest-checked OOC dataset loading via `restore` (no train/val leakage)
  - Atomic tokenized OOC cache (`global_ooc_cache/1`) with strict invalidation checks
  - Dual-stream length-bucketed resumable batch sampler (`JointBatchSampler`)
  - Async mixed-batch CPU prefetcher (`AsyncJointBatchPrefetcher`) with O(1) exact snapshots
  - OOC and combined mixed-batch CE objectives (`ooc_objective_from_tensors`, `joint_objective_from_tensors`)
  - OOC validation metrics (`OocEvalMetricsAccumulator`, `evaluate_ooc`) aligned with `ooc_diagnose.scores`
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
import os
import time
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from spire.schema import ActionCol, G, Kind
from spire.tokenize import Sample

from spire_coop.config import default_output_dir
from spire_coop.models.global_policy import GlobalFrame, GlobalPolicy, move_batch_to_device, sample_seq_len
from spire_coop.multiplayer.env.mp_env import canonicalize_frame_for_seat, strip_frame_trailers
from spire_coop.multiplayer.global_data import NpzFrameStore

OOC_CACHE_FORMAT = "global_ooc_cache/1"
OOC_SAMPLER_SEED_OFFSET = 1_000_003


def atomic_write_bytes(path: Path, writer: Callable[[Any], None]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp.open("wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass
class OocExample:
    frame: GlobalFrame
    actions: np.ndarray  # [C] int64 ascending host action ids
    teacher_logits: np.ndarray  # [C] float64 raw unnormalized M1 teacher logits
    meta: dict[str, Any]
    seq_len: int = 0


# ---------------------------------------------------------------- manifest & leakage checks


def load_split_manifest(
    manifest_path: Path,
    *,
    require_train_seeds: bool = False,
) -> tuple[set[str] | None, set[str]]:
    """Parse split_manifest.json and validate strict disjointness of train_seeds and val_seeds."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "val_seeds" not in raw:
        raise ValueError(f"split manifest missing val_seeds: {manifest_path}")
    val_seeds = {str(s) for s in raw["val_seeds"]}
    if not val_seeds:
        raise ValueError(f"split manifest has empty val_seeds: {manifest_path}")

    train_raw = raw.get("train_seeds")
    if train_raw is None:
        if require_train_seeds:
            raise ValueError(
                f"split manifest missing train_seeds (required for joint OOC mode): {manifest_path}"
            )
        return None, val_seeds

    train_seeds = {str(s) for s in train_raw}
    if not train_seeds:
        raise ValueError(f"split manifest has empty train_seeds: {manifest_path}")
    overlap = train_seeds & val_seeds
    if overlap:
        raise ValueError(
            f"split manifest train_seeds and val_seeds overlap ({len(overlap)} seeds): {manifest_path}"
        )
    return train_seeds, val_seeds


def verify_no_split_leakage(
    combat_train: Sequence[Any],
    combat_val: Sequence[Any],
    ooc_train: Sequence[OocExample],
    ooc_val: Sequence[OocExample],
    *,
    manifest_train: set[str] | None = None,
    manifest_val: set[str] | None = None,
    v3_prompt_train: Sequence[Any] | None = None,
    v3_prompt_val: Sequence[Any] | None = None,
    v3_prompt_manifest_train: set[str] | None = None,
    v3_prompt_manifest_val: set[str] | None = None,
) -> None:
    """Assert zero episode-seed leakage across combat, OOC, and optional V3 prompt train/val partitions."""
    ct = {str(e.meta["seed"]) for e in combat_train}
    cv = {str(e.meta["seed"]) for e in combat_val}
    ot = {str(e.meta["seed"]) for e in ooc_train}
    ov = {str(e.meta["seed"]) for e in ooc_val}
    pt = {str(e.meta["seed"]) for e in (v3_prompt_train or ())}
    pv = {str(e.meta["seed"]) for e in (v3_prompt_val or ())}

    if ct & cv:
        raise ValueError(f"combat train/val seed leakage: {len(ct & cv)} overlapping seeds")
    if ot & ov:
        raise ValueError(f"OOC train/val seed leakage: {len(ot & ov)} overlapping seeds")
    if pt & pv:
        raise ValueError(f"V3 prompt train/val seed leakage: {len(pt & pv)} overlapping seeds")
    if ct & ov:
        raise ValueError(f"cross-domain leakage (combat train vs OOC val): {len(ct & ov)} overlapping seeds")
    if ot & cv:
        raise ValueError(f"cross-domain leakage (OOC train vs combat val): {len(ot & cv)} overlapping seeds")
    if pt & cv:
        raise ValueError(
            f"cross-domain leakage (V3 prompt train vs combat val): {len(pt & cv)} overlapping seeds"
        )
    if pt & ov:
        raise ValueError(
            f"cross-domain leakage (V3 prompt train vs OOC val): {len(pt & ov)} overlapping seeds"
        )
    if pv & ct:
        raise ValueError(
            f"cross-domain leakage (combat train vs V3 prompt val): {len(pv & ct)} overlapping seeds"
        )
    if pv & ot:
        raise ValueError(
            f"cross-domain leakage (OOC train vs V3 prompt val): {len(pv & ot)} overlapping seeds"
        )

    if manifest_val is not None and (pt & manifest_val):
        raise ValueError(
            f"V3 prompt train leaks into manifest val_seeds: {len(pt & manifest_val)} overlapping seeds"
        )
    if manifest_train is not None and (pv & manifest_train):
        raise ValueError(
            f"V3 prompt val leaks into manifest train_seeds: {len(pv & manifest_train)} overlapping seeds"
        )

    if manifest_train is not None and manifest_val is not None:
        if manifest_train & manifest_val:
            raise ValueError("manifest train_seeds and val_seeds overlap")
        for label, seeds, allowed in (
            ("combat train", ct, manifest_train),
            ("combat val", cv, manifest_val),
            ("OOC train", ot, manifest_train),
            ("OOC val", ov, manifest_val),
        ):
            extra = seeds - allowed
            if extra:
                raise ValueError(
                    f"{label} contains {len(extra)} seed(s) outside manifest split (e.g. {sorted(extra)[:3]})"
                )

    if v3_prompt_manifest_train is not None and v3_prompt_manifest_val is not None:
        if v3_prompt_manifest_train & v3_prompt_manifest_val:
            raise ValueError("V3 prompt manifest train_seeds and val_seeds overlap")
        for label, seeds, allowed in (
            ("V3 prompt train", pt, v3_prompt_manifest_train),
            ("V3 prompt val", pv, v3_prompt_manifest_val),
        ):
            extra = seeds - allowed
            if extra:
                raise ValueError(
                    f"{label} contains {len(extra)} seed(s) outside V3 prompt manifest split (e.g. {sorted(extra)[:3]})"
                )


def ooc_examples_key_hash(examples: Sequence[OocExample]) -> str:
    keys = [(str(e.meta["seed"]), int(e.meta["step"])) for e in examples]
    return hashlib.sha256(json.dumps(keys).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- OOC data loading & atomic cache


def _resolve_ooc_shard_dir(shard_str: str, shard_root: Path) -> Path:
    p = Path(shard_str)
    return p.resolve() if p.is_absolute() else (shard_root / p).resolve()


def _discover_ooc_jsonl_files(
    ooc_dir: Path,
    *,
    exclude_path: Path | None = None,
) -> tuple[list[Path], list[Path]]:
    ooc_dir = Path(ooc_dir).resolve()
    if not ooc_dir.is_dir():
        raise FileNotFoundError(f"OOC directory not found: {ooc_dir}")
    excl = Path(exclude_path).resolve() if exclude_path is not None else None
    train_files = sorted(
        p for p in ooc_dir.glob("train_*.jsonl") if p.is_file() and (excl is None or p.resolve() != excl)
    )
    val_files = sorted(
        p for p in ooc_dir.glob("val_*.jsonl") if p.is_file() and (excl is None or p.resolve() != excl)
    )
    if not train_files:
        raise FileNotFoundError(f"no train_*.jsonl files found in OOC directory: {ooc_dir}")
    if not val_files:
        raise FileNotFoundError(f"no val_*.jsonl files found in OOC directory: {ooc_dir}")
    return train_files, val_files


def compute_ooc_cache_fingerprint(
    policy: GlobalPolicy,
    ooc_dir: Path,
    split_manifest: Path,
    *,
    shard_root: Path | None = None,
    exclude_path: Path | None = None,
    extra_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict fingerprint of OOC jsonl files, split manifest, vocab, tokenizer config, and restore."""
    train_files, val_files = _discover_ooc_jsonl_files(ooc_dir, exclude_path=exclude_path)
    resolved_shard_root = (
        Path(shard_root).resolve() if shard_root is not None else default_output_dir().resolve()
    )
    manifest_bytes = Path(split_manifest).read_bytes()

    def _file_entries(files: Sequence[Path]) -> list[dict[str, Any]]:
        out = []
        for fp in files:
            st = fp.stat()
            out.append({"name": fp.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
        return out

    restore_src = inspect.getsource(restore)
    tok_cfg = dataclasses.asdict(policy.tok.config) if dataclasses.is_dataclass(policy.tok.config) else {}
    body: dict[str, Any] = {
        "cache_format": OOC_CACHE_FORMAT,
        "game_version": str(policy.vocab.game_version),
        "vocab_hash": int(policy.vocab.hash),
        "tok_config": tok_cfg,
        "tok_raw_width": int(policy.tok.layout.width),
        "promote_powers": bool(policy.promote_powers),
        "restore_sha256": hashlib.sha256(restore_src.encode("utf-8")).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "ooc_dir": str(Path(ooc_dir).resolve()),
        "shard_root": str(resolved_shard_root),
        "train_files": _file_entries(train_files),
        "val_files": _file_entries(val_files),
    }
    if extra_fingerprint is not None:
        body["extra_fingerprint"] = extra_fingerprint
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    return {"digest": digest, "detail": body}


def _load_ooc_from_jsonl(
    policy: GlobalPolicy,
    ooc_dir: Path,
    split_manifest: Path,
    *,
    shard_root: Path | None = None,
) -> tuple[list[OocExample], list[OocExample], Counter, list[dict[str, Any]]]:
    train_seeds, val_seeds = load_split_manifest(split_manifest, require_train_seeds=True)
    assert train_seeds is not None
    train_files, val_files = _discover_ooc_jsonl_files(ooc_dir)
    resolved_shard_root = (
        Path(shard_root).resolve() if shard_root is not None else default_output_dir().resolve()
    )

    mend = int(policy.vocab["rest_option"].index["MEND"])
    promote_powers = bool(policy.promote_powers)
    stores: dict[Path, NpzFrameStore] = {}
    ref_frame_files: dict[str, dict[str, Any]] = {}
    seen_keys: set[tuple[str, int]] = set()
    counts: Counter = Counter()
    train_out: list[OocExample] = []
    val_out: list[OocExample] = []

    for split_name, files, allowed_seeds, forbidden_seeds, dst_list in (
        ("train", train_files, train_seeds, val_seeds, train_out),
        ("val", val_files, val_seeds, train_seeds, val_out),
    ):
        for fp in files:
            with fp.open("r", encoding="utf-8") as f:
                for lineno, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("split") != split_name:
                        raise ValueError(
                            f"OOC record split mismatch in {fp.name}:{lineno}: expected {split_name!r}, got {rec.get('split')!r}"
                        )
                    seed = str(rec["seed"])
                    step = int(rec["step_id"])
                    if seed in forbidden_seeds or seed not in allowed_seeds:
                        raise ValueError(
                            f"OOC manifest leakage/mismatch in {fp.name}:{lineno}: seed={seed} not valid for split={split_name}"
                        )
                    key = (seed, step)
                    if key in seen_keys:
                        raise ValueError(
                            f"duplicate OOC record (seed={seed}, step_id={step}) in {fp.name}:{lineno}"
                        )
                    seen_keys.add(key)

                    host_actions = np.asarray(rec["host_actions"], dtype=np.int64)
                    teacher_logits = np.asarray(rec["teacher_logits"], dtype=np.float64)
                    ego_to_host = rec["ego_to_host"]
                    if (
                        len(host_actions) < 2
                        or len(host_actions) != len(teacher_logits)
                        or not np.isfinite(teacher_logits).all()
                        or sorted(ego_to_host) != list(range(len(ego_to_host)))
                        or not set(host_actions.tolist()).issubset(set(ego_to_host))
                    ):
                        raise ValueError(f"invalid OOC action/logit fields in {fp.name}:{lineno}")
                    if int(rec["teacher_top1"]) != int(host_actions[int(teacher_logits.argmax())]):
                        raise ValueError(f"inconsistent teacher_top1 in {fp.name}:{lineno}")

                    shard_dir = _resolve_ooc_shard_dir(str(rec["shard"]), resolved_shard_root)
                    frame_file_name = str(rec["frame_ref"]).split("#", 1)[0]
                    frame_file = (shard_dir / frame_file_name).resolve()
                    ff_key = str(frame_file)
                    if ff_key not in ref_frame_files:
                        st = frame_file.stat()
                        ref_frame_files[ff_key] = {
                            "path": ff_key,
                            "size": int(st.st_size),
                            "mtime_ns": int(st.st_mtime_ns),
                        }
                    store = stores.setdefault(shard_dir, NpzFrameStore(shard_dir))
                    raw = store.get(rec["frame_ref"])
                    frame, idx = restore(rec, raw, policy.tok, mend, ego=False)
                    if (
                        not np.array_equal(idx, host_actions)
                        or frame.sample.n_actions != len(frame.legal)
                        or not frame.legal[idx].all()
                        or int(frame.legal.sum()) != len(idx)
                    ):
                        raise ValueError(f"restored OOC frame/mask mismatch in {fp.name}:{lineno}")

                    dst_list.append(
                        OocExample(
                            frame=frame,
                            actions=idx.astype(np.int64, copy=True),
                            teacher_logits=teacher_logits,
                            meta={
                                "seed": seed,
                                "step": step,
                                "n_seats": int(rec["n_seats"]),
                                "seat": int(rec["seat"]),
                                "kind": int(rec["kind"]),
                                "comm": bool(rec["comm"]),
                                "split": split_name,
                                "teacher_top1": int(rec["teacher_top1"]),
                            },
                            seq_len=sample_seq_len(frame.sample, promote_powers=promote_powers),
                        )
                    )
                    counts[f"{split_name}_kept"] += 1
                    counts["kept"] += 1

    ref_list = [ref_frame_files[k] for k in sorted(ref_frame_files)]
    return train_out, val_out, counts, ref_list


def save_ooc_tokenized_cache(
    cache_path: Path,
    train_examples: Sequence[OocExample],
    val_examples: Sequence[OocExample],
    counts: Counter,
    fingerprint: dict[str, Any],
    referenced_frame_files: Sequence[dict[str, Any]],
) -> None:
    """Save tokenized OOC train + val examples atomically into an uncompressed .npz file."""
    all_ex = list(train_examples) + list(val_examples)
    n = len(all_ex)
    raw_w = int(all_ex[0].frame.sample.raw.shape[1]) if n else 0
    hist_w = int(all_ex[0].frame.sample.history.shape[0]) if n else 0
    has_ban = any(e.frame.sample.ban_cards is not None for e in all_ex)

    types_cat = np.concatenate([e.frame.sample.types for e in all_ex]) if n else np.zeros(0, dtype=np.int8)
    raw_cat = (
        np.concatenate([e.frame.sample.raw for e in all_ex], axis=0)
        if n
        else np.zeros((0, raw_w), dtype=np.int16)
    )
    rel_cat = (
        np.concatenate([e.frame.sample.rel for e in all_ex], axis=0)
        if n
        else np.zeros((0, 3), dtype=np.int16)
    )
    edges_parts = [e.frame.sample.edges for e in all_ex if len(e.frame.sample.edges)]
    edges_cat = np.concatenate(edges_parts, axis=0) if edges_parts else np.zeros((0, 3), dtype=np.int16)
    cond_mat = (
        np.stack([e.frame.sample.cond for e in all_ex], axis=0) if n else np.zeros((0, 6), dtype=np.int16)
    )
    counts_mat = np.array([e.frame.sample.counts for e in all_ex], dtype=np.int32).reshape(n, 4)
    hist_mat = (
        np.stack([e.frame.sample.history for e in all_ex], axis=0)
        if n
        else np.zeros((0, hist_w), dtype=np.int16)
    )

    row_off = np.zeros(n + 1, dtype=np.int64)
    edge_off = np.zeros(n + 1, dtype=np.int64)
    legal_off = np.zeros(n + 1, dtype=np.int64)
    cand_off = np.zeros(n + 1, dtype=np.int64)
    if n:
        np.cumsum([int(sum(e.frame.sample.counts)) for e in all_ex], out=row_off[1:])
        np.cumsum([int(e.frame.sample.edges.shape[0]) for e in all_ex], out=edge_off[1:])
        np.cumsum([int(len(e.frame.legal)) for e in all_ex], out=legal_off[1:])
        np.cumsum([int(len(e.actions)) for e in all_ex], out=cand_off[1:])

    legal_cat = (
        np.concatenate([e.frame.legal.astype(np.bool_) for e in all_ex]) if n else np.zeros(0, dtype=np.bool_)
    )
    actions_cat = np.concatenate([e.actions for e in all_ex]) if n else np.zeros(0, dtype=np.int64)
    logits_cat = np.concatenate([e.teacher_logits for e in all_ex]) if n else np.zeros(0, dtype=np.float64)

    ban_off = np.zeros(n + 1, dtype=np.int64)
    ban_present = np.zeros(n, dtype=np.bool_)
    if has_ban:
        ban_parts = []
        for i, e in enumerate(all_ex):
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
        "cache_format": OOC_CACHE_FORMAT,
        "fingerprint": fingerprint["digest"],
        "fingerprint_detail": fingerprint["detail"],
        "referenced_frame_files": list(referenced_frame_files),
        "counts": dict(counts),
        "n_train": len(train_examples),
        "n_val": len(val_examples),
        "meta_rows": [
            [
                e.meta["seed"],
                int(e.meta["step"]),
                int(e.meta["n_seats"]),
                int(e.meta["seat"]),
                int(e.meta["kind"]),
                bool(e.meta["comm"]),
                str(e.meta["split"]),
                int(e.meta["teacher_top1"]),
                int(e.seq_len),
            ]
            for e in all_ex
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
        "teacher_logits": logits_cat,
        "cand_off": cand_off,
        "ban_cards": ban_cat,
        "ban_off": ban_off,
        "ban_present": ban_present,
    }
    atomic_write_bytes(cache_path, lambda f: np.savez(f, **arrays))


def load_ooc_tokenized_cache(
    cache_path: Path,
    expected_fingerprint: dict[str, Any],
) -> tuple[list[OocExample], list[OocExample], Counter] | None:
    """Load tokenized OOC train + val examples if cache matches fingerprint and referenced frame files."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as z:
            meta_obj = json.loads(z["meta_json"].tobytes().decode("utf-8"))
            if meta_obj.get("cache_format") != OOC_CACHE_FORMAT:
                return None
            if meta_obj.get("fingerprint") != expected_fingerprint["digest"]:
                return None
            ref_files = meta_obj.get("referenced_frame_files")
            if not isinstance(ref_files, list):
                return None
            for rf in ref_files:
                fp = Path(rf["path"])
                if not fp.is_file():
                    return None
                st = fp.stat()
                if int(st.st_size) != int(rf["size"]) or int(st.st_mtime_ns) != int(rf["mtime_ns"]):
                    return None

            n_train = int(meta_obj["n_train"])
            n_val = int(meta_obj["n_val"])
            n = n_train + n_val
            meta_rows = meta_obj["meta_rows"]
            if n_train < 0 or n_val < 0 or len(meta_rows) != n:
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
            logits_cat = np.array(z["teacher_logits"], copy=True)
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
                and len(logits_cat) == len(actions_cat)
                and _valid_off(row_off, len(types_cat))
                and _valid_off(edge_off, len(edges_cat))
                and _valid_off(legal_off, len(legal_cat))
                and _valid_off(cand_off, len(actions_cat))
                and _valid_off(ban_off, len(ban_cat))
                and (n == 0 or np.array_equal(np.diff(row_off), counts_mat.sum(axis=1)))
            ):
                return None

            all_ex: list[OocExample] = []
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
                seed, step, n_seats, seat, kind, comm, split_name, top1, seq_len = meta_rows[i]
                all_ex.append(
                    OocExample(
                        frame=GlobalFrame(sample, legal_cat[l0:l1]),
                        actions=actions_cat[c0:c1],
                        teacher_logits=logits_cat[c0:c1],
                        meta={
                            "seed": str(seed),
                            "step": int(step),
                            "n_seats": int(n_seats),
                            "seat": int(seat),
                            "kind": int(kind),
                            "comm": bool(comm),
                            "split": str(split_name),
                            "teacher_top1": int(top1),
                        },
                        seq_len=int(seq_len),
                    )
                )
            train_ex = all_ex[:n_train]
            val_ex = all_ex[n_train:]
            if any(e.meta["split"] != "train" for e in train_ex) or any(
                e.meta["split"] != "val" for e in val_ex
            ):
                return None
            counts = Counter({k: int(v) for k, v in meta_obj.get("counts", {}).items()})
            return train_ex, val_ex, counts
    except Exception:
        return None


def load_ooc_data(
    policy: GlobalPolicy,
    ooc_dir: Path,
    split_manifest: Path,
    *,
    cache_path: Path | None = None,
    shard_root: Path | None = None,
    cache_info: dict[str, Any] | None = None,
    extra_fingerprint: dict[str, Any] | None = None,
) -> tuple[list[OocExample], list[OocExample], Counter]:
    """Load tokenized OOC train/val examples (optionally backed by an atomic invalidated cache)."""
    fp = (
        compute_ooc_cache_fingerprint(
            policy,
            ooc_dir,
            split_manifest,
            shard_root=shard_root,
            exclude_path=cache_path,
            extra_fingerprint=extra_fingerprint,
        )
        if cache_path is not None
        else None
    )
    loaded = load_ooc_tokenized_cache(cache_path, fp) if (cache_path is not None and fp is not None) else None
    if loaded is not None:
        train_ex, val_ex, counts = loaded
        hit = True
    else:
        train_ex, val_ex, counts, ref_files = _load_ooc_from_jsonl(
            policy, ooc_dir, split_manifest, shard_root=shard_root
        )
        hit = False
        if cache_path is not None and fp is not None:
            save_ooc_tokenized_cache(cache_path, train_ex, val_ex, counts, fp, ref_files)

    if cache_info is not None:
        cache_info.update(
            {
                "cache_path": str(cache_path) if cache_path is not None else None,
                "cache_hit": hit,
                "fingerprint": fp["digest"] if fp is not None else None,
                "train_records": len(train_ex),
                "val_records": len(val_ex),
            }
        )
    return train_ex, val_ex, counts


# ---------------------------------------------------------------- dual-stream sampler & prefetcher


class JointBatchSampler:
    """Coordinated multi-stream length-bucketed sampler (combat [+ optional V3 prompt] + OOC) with exact resume."""

    VERSION = 1

    def __init__(self, combat_sampler: Any, ooc_sampler: Any, prompt_sampler: Any | None = None) -> None:
        self.combat = combat_sampler
        self.ooc = ooc_sampler
        self.v3_prompt = prompt_sampler

    def __iter__(self):
        return self

    def __next__(self) -> tuple[Any, ...]:
        if self.v3_prompt is not None:
            return next(self.combat), next(self.v3_prompt), next(self.ooc)
        return next(self.combat), next(self.ooc)

    def snapshot(self) -> tuple[Any, ...]:
        if self.v3_prompt is not None:
            return (self.combat.snapshot(), self.v3_prompt.snapshot(), self.ooc.snapshot())
        return (self.combat.snapshot(), self.ooc.snapshot())

    def state_dict_from_snapshot(self, snap: tuple[Any, ...]) -> dict[str, Any]:
        if self.v3_prompt is not None:
            c_snap, p_snap, o_snap = snap
            return {
                "version": self.VERSION,
                "mode": "joint_v3_prompt",
                "combat": self.combat.state_dict_from_snapshot(c_snap),
                "v3_prompt": self.v3_prompt.state_dict_from_snapshot(p_snap),
                "ooc": self.ooc.state_dict_from_snapshot(o_snap),
            }
        c_snap, o_snap = snap
        return {
            "version": self.VERSION,
            "mode": "joint",
            "combat": self.combat.state_dict_from_snapshot(c_snap),
            "ooc": self.ooc.state_dict_from_snapshot(o_snap),
        }

    def state_dict(self) -> dict[str, Any]:
        return self.state_dict_from_snapshot(self.snapshot())

    def load_state_dict(self, state: dict[str, Any]) -> None:
        expected_mode = "joint_v3_prompt" if self.v3_prompt is not None else "joint"
        if (
            not isinstance(state, dict)
            or state.get("version") != self.VERSION
            or state.get("mode") != expected_mode
        ):
            raise ValueError(f"unsupported joint sampler state: {state!r} (expected mode={expected_mode!r})")
        if "combat" not in state or "ooc" not in state:
            raise ValueError("joint sampler state missing 'combat' or 'ooc' entry")
        if self.v3_prompt is not None:
            if "v3_prompt" not in state:
                raise ValueError("joint_v3_prompt sampler state missing 'v3_prompt' entry")
            self.combat.load_state_dict(state["combat"])
            self.v3_prompt.load_state_dict(state["v3_prompt"])
            self.ooc.load_state_dict(state["ooc"])
        else:
            self.combat.load_state_dict(state["combat"])
            self.ooc.load_state_dict(state["ooc"])


def build_ooc_target_scores_cpu(
    examples: Sequence[OocExample],
    max_actions: int,
    temp: float = 1.0,
    *,
    pin_memory: bool = False,
) -> torch.Tensor:
    if not (math.isfinite(temp) and temp > 0.0):
        raise ValueError(f"ooc_temp must be finite and > 0, got {temp}")
    scores = np.full((len(examples), int(max_actions)), -np.inf, dtype=np.float32)
    inv_t = 1.0 / float(temp)
    for row, ex in enumerate(examples):
        scaled = np.maximum((ex.teacher_logits - ex.teacher_logits.max()) * inv_t, -1e9)
        scores[row, ex.actions] = scaled.astype(np.float32)
    t = torch.from_numpy(scores)
    return t.pin_memory() if pin_memory else t


class AsyncJointBatchPrefetcher:
    """Single-worker background CPU collation/pinning for mixed Combat [+ optional V3 prompt] + OOC batches."""

    def __init__(
        self,
        policy: GlobalPolicy,
        combat_examples: Sequence[Any],
        ooc_examples: Sequence[OocExample],
        sampler: JointBatchSampler,
        *,
        beta: float,
        ooc_temp: float,
        build_combat_target_fn: Callable[..., torch.Tensor],
        prompt_examples: Sequence[Any] | None = None,
        build_prompt_target_fn: Callable[..., torch.Tensor] | None = None,
        prefetch: int = 2,
        pin_memory: bool = False,
        max_batches: int | None = None,
    ) -> None:
        if (prompt_examples is None) != (sampler.v3_prompt is None):
            raise ValueError("prompt_examples and sampler.v3_prompt must both be set or both be None")
        if prompt_examples is not None and build_prompt_target_fn is None:
            raise ValueError("build_prompt_target_fn is required when prompt_examples is set")
        self.policy = policy
        self.combat_examples = combat_examples
        self.prompt_examples = prompt_examples
        self.ooc_examples = ooc_examples
        self.sampler = sampler
        self.beta = float(beta)
        self.ooc_temp = float(ooc_temp)
        self._build_combat_target = build_combat_target_fn
        self._build_prompt_target = build_prompt_target_fn
        self.prefetch = max(0, int(prefetch))
        self.pin_memory = bool(pin_memory)
        self.max_batches = None if max_batches is None else max(0, int(max_batches))
        self._submitted = 0
        self._closed = False
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="global_joint_prefetch")
            if self.prefetch > 0
            else None
        )
        self._q: deque[tuple[Future, tuple[Any, ...]]] = deque()

    def _prepare(self, idxs: tuple[Any, ...]):
        t0 = time.perf_counter()
        if self.prompt_examples is not None:
            assert self._build_prompt_target is not None
            c_idxs, p_idxs, o_idxs = idxs
            part_c = [self.combat_examples[i] for i in c_idxs]
            part_p = [self.prompt_examples[i] for i in p_idxs]
            part_o = [self.ooc_examples[i] for i in o_idxs]
            frames = [e.frame for e in part_c] + [e.frame for e in part_p] + [e.frame for e in part_o]
            batch, meta = self.policy.collate(frames, pin_memory=self.pin_memory)
            max_a = int(batch["act_mask"].shape[1])
            combat_target = self._build_combat_target(part_c, max_a, self.beta, pin_memory=self.pin_memory)
            prompt_target = self._build_prompt_target(part_p, max_a, pin_memory=self.pin_memory)
            ooc_target = build_ooc_target_scores_cpu(part_o, max_a, self.ooc_temp, pin_memory=self.pin_memory)
            return (
                batch,
                meta,
                combat_target,
                prompt_target,
                ooc_target,
                len(part_c),
                len(part_p),
                time.perf_counter() - t0,
            )

        c_idxs, o_idxs = idxs
        part_c = [self.combat_examples[i] for i in c_idxs]
        part_o = [self.ooc_examples[i] for i in o_idxs]
        frames = [e.frame for e in part_c] + [e.frame for e in part_o]
        batch, meta = self.policy.collate(frames, pin_memory=self.pin_memory)
        max_a = int(batch["act_mask"].shape[1])
        combat_target = self._build_combat_target(part_c, max_a, self.beta, pin_memory=self.pin_memory)
        ooc_target = build_ooc_target_scores_cpu(part_o, max_a, self.ooc_temp, pin_memory=self.pin_memory)
        return batch, meta, combat_target, ooc_target, len(part_c), time.perf_counter() - t0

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
            raise RuntimeError("AsyncJointBatchPrefetcher is closed")
        if self._pool is None:
            idxs = next(self.sampler)
            snap = self.sampler.snapshot()
            prepared = self._prepare(idxs)
        else:
            while len(self._q) < self.prefetch and (
                self.max_batches is None or self._submitted < self.max_batches
            ):
                self._enqueue_one()
            if not self._q:
                self._enqueue_one()
            fut, snap = self._q.popleft()
            self._enqueue_one()
            prepared = fut.result()
        if self.prompt_examples is not None:
            batch, meta, combat_target, prompt_target, ooc_target, n_solver, n_prompt, collate_s = prepared
            return batch, meta, combat_target, prompt_target, ooc_target, n_solver, n_prompt, snap, collate_s
        batch, meta, combat_target, ooc_target, n_combat, collate_s = prepared
        return batch, meta, combat_target, ooc_target, n_combat, snap, collate_s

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


# ---------------------------------------------------------------- objectives & OOC evaluation


def ooc_objective_from_tensors(
    logits: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy and KL(teacher || student) over the historical legal OOC action set."""
    if logits.ndim != 2 or tuple(logits.shape) != tuple(target.shape):
        raise ValueError(
            f"OOC logits/target shape mismatch: logits={tuple(logits.shape)} vs target={tuple(target.shape)}"
        )
    logits_f = logits.float()
    valid = torch.isfinite(target)
    logp = logits_f.log_softmax(-1).masked_fill(~valid, 0.0)
    log_q = target.log_softmax(-1)
    q = log_q.exp()
    ce = -(q * logp).sum(-1).mean()
    kl = (q * (log_q.masked_fill(~valid, 0.0) - logp)).sum(-1).mean()
    return ce, kl


def joint_objective_from_tensors(
    logits: torch.Tensor,
    combat_target: torch.Tensor,
    ooc_target: torch.Tensor,
    n_combat: int,
    *,
    ce_mode: str,
    combat_weight: float = 0.5,
    ooc_weight: float = 0.5,
    combat_objective_fn: Callable[[torch.Tensor, torch.Tensor, str], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute weighted single-forward joint loss = combat_weight * combat_ce + ooc_weight * ooc_ce."""
    if logits.ndim != 2:
        raise ValueError(f"expected 2D logits, got {tuple(logits.shape)}")
    B = int(logits.shape[0])
    if not (0 < n_combat < B):
        raise ValueError(f"invalid n_combat={n_combat} for batch size {B}")
    if int(combat_target.shape[0]) != n_combat or int(ooc_target.shape[0]) != (B - n_combat):
        raise ValueError(
            f"target row counts mismatch: combat={combat_target.shape[0]}, ooc={ooc_target.shape[0]}, "
            f"n_combat={n_combat}, total={B}"
        )
    combat_ce, combat_outside = combat_objective_fn(logits[:n_combat], combat_target, ce_mode)
    ooc_ce, ooc_kl = ooc_objective_from_tensors(logits[n_combat:], ooc_target)
    total_loss = float(combat_weight) * combat_ce + float(ooc_weight) * ooc_ce
    return total_loss, combat_ce, ooc_ce, combat_outside, ooc_kl


def joint_v3_objective_from_tensors(
    logits: torch.Tensor,
    solver_target: torch.Tensor,
    prompt_target_probs: torch.Tensor,
    ooc_target: torch.Tensor,
    n_solver: int,
    n_prompt: int,
    *,
    ce_mode: str,
    combat_weight: float = 0.5,
    ooc_weight: float = 0.5,
    combat_budget_objective_fn: Callable[
        ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ],
    combat_objective_fn: Callable[[torch.Tensor, torch.Tensor, str], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Single-forward joint loss with V3 prompts mixed into the combat budget while preserving OOC share.

    Batch layout: `[solver_combat (n_solver), v3_prompt (n_prompt), ooc (B - n_solver - n_prompt)]`.
    Returns `(total_loss, combat_ce, solver_ce, prompt_ce, ooc_ce, solver_outside, prompt_kl, ooc_kl)`.
    """
    if logits.ndim != 2:
        raise ValueError(f"expected 2D logits, got {tuple(logits.shape)}")
    B = int(logits.shape[0])
    n_combat = int(n_solver) + int(n_prompt)
    if not (n_solver > 0 and n_prompt > 0 and n_combat < B):
        raise ValueError(f"invalid n_solver={n_solver}, n_prompt={n_prompt} for batch size {B}")
    if (
        int(solver_target.shape[0]) != n_solver
        or int(prompt_target_probs.shape[0]) != n_prompt
        or int(ooc_target.shape[0]) != (B - n_combat)
    ):
        raise ValueError(
            f"target row counts mismatch: solver={solver_target.shape[0]}, prompt={prompt_target_probs.shape[0]}, "
            f"ooc={ooc_target.shape[0]}, n_solver={n_solver}, n_prompt={n_prompt}, total={B}"
        )
    combat_ce, solver_ce, prompt_ce, solver_outside, prompt_kl = combat_budget_objective_fn(
        logits[:n_combat],
        solver_target,
        prompt_target_probs,
        n_solver,
        ce_mode=ce_mode,
        combat_objective_fn=combat_objective_fn,
    )
    ooc_ce, ooc_kl = ooc_objective_from_tensors(logits[n_combat:], ooc_target)
    total_loss = float(combat_weight) * combat_ce + float(ooc_weight) * ooc_ce
    return total_loss, combat_ce, solver_ce, prompt_ce, ooc_ce, solver_outside, prompt_kl, ooc_kl


class _OocMetricBucket:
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


class OocEvalMetricsAccumulator:
    """Computes OOC CE, KL(teacher||model), TV, and Top-1 agree overall, by Kind, and by seat count."""

    def __init__(self, *, temp: float = 1.0) -> None:
        if not (math.isfinite(temp) and temp > 0.0):
            raise ValueError(f"ooc_temp must be finite and > 0, got {temp}")
        self.temp = float(temp)
        self.overall = _OocMetricBucket()
        self.by_kind: dict[str, _OocMetricBucket] = {}
        self.by_seats: dict[str, _OocMetricBucket] = {}

    def update(self, logits: torch.Tensor, examples: Sequence[OocExample]) -> None:
        if logits.ndim != 2 or int(logits.shape[0]) != len(examples):
            raise ValueError(
                f"logits batch size {tuple(logits.shape)} does not match {len(examples)} OOC examples"
            )
        if len(examples) == 0:
            return
        logp_all = logits.detach().float().log_softmax(-1).cpu().numpy()
        inv_t = 1.0 / self.temp
        for i, ex in enumerate(examples):
            lp = logp_all[i, ex.actions].astype(np.float64)
            if not np.isfinite(lp).all() or not np.isclose(np.exp(lp).sum(), 1.0, atol=1e-4):
                raise ValueError(
                    f"invalid OOC model probabilities for seed={ex.meta.get('seed')} step={ex.meta.get('step')}"
                )
            z = np.asarray(ex.teacher_logits, dtype=np.float64) * inv_t
            z = z - z.max()
            target_logp = z - np.log(np.exp(z).sum())
            p = np.exp(target_logp)
            ce = float(-p @ lp)
            kl = float(p @ (target_logp - lp))
            tv = float(np.abs(p - np.exp(lp)).sum() / 2.0)
            agree = float(int(z.argmax()) == int(lp.argmax()))

            rec = dict(ce=ce, kl=kl, tv=tv, agree=agree)
            self.overall.add(**rec)
            kind_val = ex.meta.get("kind")
            if kind_val is not None:
                kind_name = Kind(int(kind_val)).name
                self.by_kind.setdefault(kind_name, _OocMetricBucket()).add(**rec)
            n_seats = ex.meta.get("n_seats")
            if n_seats is not None:
                self.by_seats.setdefault(str(int(n_seats)), _OocMetricBucket()).add(**rec)

    def finalize(self) -> dict[str, Any]:
        out = self.overall.finalize()
        out["by_kind"] = {k: self.by_kind[k].finalize() for k in sorted(self.by_kind)}
        out["by_seats"] = {
            k: self.by_seats[k].finalize() for k in sorted(self.by_seats, key=lambda x: int(x))
        }
        return out


@torch.no_grad()
def evaluate_ooc(
    policy: GlobalPolicy,
    examples: Sequence[OocExample],
    *,
    batch_size: int = 64,
    temp: float = 1.0,
) -> dict[str, Any]:
    was_training = policy.net.training
    policy.net.eval()
    try:
        acc = OocEvalMetricsAccumulator(temp=temp)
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
    "AsyncJointBatchPrefetcher",
    "JointBatchSampler",
    "OOC_CACHE_FORMAT",
    "OOC_SAMPLER_SEED_OFFSET",
    "OocEvalMetricsAccumulator",
    "OocExample",
    "atomic_write_bytes",
    "build_ooc_target_scores_cpu",
    "compute_ooc_cache_fingerprint",
    "evaluate_ooc",
    "joint_objective_from_tensors",
    "joint_v3_objective_from_tensors",
    "load_ooc_data",
    "load_ooc_tokenized_cache",
    "load_split_manifest",
    "ooc_examples_key_hash",
    "ooc_objective_from_tensors",
    "save_ooc_tokenized_cache",
    "verify_no_split_leakage",
]


def restore(record, raw, tok, mend, ego=False):
    n = raw.n_actions
    ids = np.array(record["host_actions"], dtype=np.int64)
    if (
        raw.gvals[G.IN_COMBAT]
        or raw.step_id != record["step_id"]
        or raw.gvals[G.KIND] != record["kind"]
        or raw.gvals[G.N_SEATS] != record["n_seats"]
        or not np.all(raw.actions[:, ActionCol.SEAT] == record["seat"])
        or len(ids) < 2
        or len(ids) != len(record["teacher_logits"])
        or ids[0] < 0
        or ids[-1] >= n
        or np.any(np.diff(ids) <= 0)
        or not np.isfinite(record["teacher_logits"]).all()
    ):
        raise ValueError("inconsistent frame or target")
    order = np.arange(n)
    if ego:
        raw, order = canonicalize_frame_for_seat(
            raw,
            record["seat"],
            filter_actions_to_seat=True,
            strip_foreign_private=not record["comm"],
            mend_key_id=mend,
        )
        if list(order) != record["ego_to_host"]:
            raise ValueError("ego mapping changed")
    sample = tok.encode(
        strip_frame_trailers(
            raw,
            keep_structured_refs=tok.config.structured_obs,
            keep_public_inputs_v2=tok.config.public_inputs_v2,
        )
    )
    legal = np.isin(order, ids)
    return GlobalFrame(sample, legal), np.argsort(order)[ids]
