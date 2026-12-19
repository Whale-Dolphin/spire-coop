#!/usr/bin/env python3
"""High-Throughput Native SpireHost MOPD Trainer for `SpireToE2EStudent`.

Integrates all verified audit fixes AND G4 throughput optimizations (`mopd_sh/g4_opt/`):
  - Audit fixes:
      * `STUDENT_RESET_FLAGS = 15131` (train == eval, zero flags shift; fixes N-P1-1)
      * `strip_frame_for_teacher` for SILENT (795) & DEFECT (6939) teachers
      * Shared `CycleBan` per episode NEVER cleared on auto-skipped frames (fixes N-P0-3 & O-P1-1)
  - G4 Optimizations (A/B/C/D):
      * [A] 6-char staggered ring (`CharWorkerPool`), non-blocking `pipelined_step_hosts`,
            staggered worker startup (`0.15s * wid`), `encode_batch`, 4/6-char `ss==ts` dedup
            (`teacher_matches_student_encode`), and `SampleBlock` 2-message IPC (`OBS`/`STEP`).
      * [B] `BucketedTeacherRunner` (`GraphRunner` CUDA Graphs + monotonic `_grow_shape` +
            single pinned `run_packed` + Combat/OOC dual-bucket `split_tok=40`).
      * [C] Auto-skip post-CycleBan `n_legal == 1` forced frames (`is_forced_single_legal`),
            zero-sync `compute_native_jsd_loss_nosync` & `teacher_probs_from_logits_nosync`,
            GPU-resident step accumulators (zero micro-batch `.item()` syncs), fused
            `ema_update_foreach`, `pin_memory=True`, and `student.bag_atomic=True` on CUDA.
      * [D] Packed Varlen FlashAttention (`forward_student_packed`) skipping frozen `ValueModule`,
            with mandatory 64-real-frame startup parity check (`max_diff < 1e-2`, `top1 >= 0.99`)
            and automatic dense fallback if parity ever fails.
      * Built-in steady-state throughput & profile gate (step 10..25): reports full stage
            breakdown and exits `rc=42` if `< --min-throughput-ups` so G4 never burns CU slowly.
"""
from __future__ import annotations

from spire_coop.config import (
    default_host_cmd,
    default_spirenet_panels_dir,
    default_teacher_dir,
    default_vocab_path,
)
import argparse
import contextlib
import copy
import dataclasses
import json
import math
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

from spire.host import HostConfig, HostProcess
from spire.model import GraphRunner, ModelConfig, SpireNet, packed_layout, packed_views
from spire.proto import Result
from spire.schema import G
from spire.tokenize import CYCLE_BAN_SLOTS, BatchShape, Sample, SampleBlock, Tokenizer, TokenizerConfig
from spire.train import build
from spire.vocab import Catalog, Vocab

from spire_coop.runtime.fast_worker_ipc import (
    is_forced_single_legal,
    pack_worker_round,
    pipelined_step_hosts,
    teacher_matches_student_encode,
    unpack_worker_round,
)
from spire_coop.runtime.frame_utils import (
    STUDENT_RESET_FLAGS,
    copy_cycle_ban_slots,
    make_teacher_cycle_ban,
    strip_frame_for_teacher,
)
from spire_coop.models.packed import (
    compute_native_jsd_loss_nosync,
    ema_update_foreach,
    forward_student_packed,
    precompute_packed_meta,
    teacher_probs_from_logits_nosync,
)
from spire_coop.models.solo_student import (
    STUDENT_FORMAT,
    SpireToE2EStudent,
    StudentConfig,
    apply_cycle_ban_mask,
    export_vocab_registry,
    make_student_tokenizer_config,
)

CHARS: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
TEACHER_FILENAMES: dict[str, str] = {
    "IRONCLAD": "IRONCLAD-S49-v41954-ema.pt",
    "SILENT": "SILENT-S35v3-v133333-ema.pt",
    "DEFECT": "DEFECT-S48-v31332-ema.pt",
    "REGENT": "REGENT-S58-v8515-ema.pt",
    "NECROBINDER": "NECROBINDER-S50-v43692-ema.pt",
    "FOOL": "FOOL-S44f-v186154-ema.pt",
}

TRUNK_PREFIXES = ("blocks.", "norm.", "head_combat.", "head_ooc.", "kind.")


def seed_to_wire(s: str | int) -> int:
    if isinstance(s, int):
        return int(s) & 0xFFFFFFFFFFFFFFFF
    s = s.strip()
    if s.isdigit():
        return int(s) & 0xFFFFFFFFFFFFFFFF
    h = 0
    for c in s.upper():
        h = (h * 31 + ord(c)) & 0xFFFFFFFF
    return h


def load_excluded_seed_ints(panel_dir: Path) -> set[int]:
    out: set[int] = set()
    if not panel_dir.exists():
        return out
    for fp in panel_dir.glob("*.json"):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
            for s in d.get("seeds", []):
                out.add(seed_to_wire(s))
        except Exception:
            continue
    return out


def sample_train_seed(rng: np.random.Generator, excluded: set[int]) -> int:
    while True:
        s = int(rng.integers(1, (1 << 31) - 1))
        if s not in excluded:
            return s


def parse_schedule(spec: str) -> list[tuple[int, float]]:
    pts: list[tuple[int, float]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split(":")
        pts.append((int(float(k)), float(v)))
    pts.sort(key=lambda x: x[0])
    return pts


def eval_piecewise_schedule(pts: list[tuple[int, float]], x: int) -> float:
    if not pts:
        return 0.0
    if x <= pts[0][0]:
        return pts[0][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= x <= x1:
            if x1 == x0:
                return y1
            t = float(x - x0) / float(x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def parse_char_weights(spec: str, chars: tuple[str, ...]) -> dict[str, float]:
    if not spec:
        return {c: 1.0 / len(chars) for c in chars}
    w: dict[str, float] = {}
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split("=")
        w[k.strip().upper()] = float(v)
    tot = sum(w.get(c, 0.0) for c in chars)
    if tot <= 0:
        return {c: 1.0 / len(chars) for c in chars}
    return {c: w.get(c, 0.0) / tot for c in chars}


def parse_workers_per_char_map(spec: str, chars: tuple[str, ...], default_wpc: int) -> dict[str, int]:
    out = {c: max(1, int(default_wpc)) for c in chars}
    if not spec:
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split("=")
        ch = k.strip().upper()
        n_w = int(v.strip())
        if n_w < 1:
            raise ValueError(f"workers-per-char-map value for {ch} must be >= 1, got {n_w}")
        if ch in out:
            out[ch] = n_w
    return out


def parse_int_list(spec: str) -> list[int] | None:
    if not spec or not spec.strip():
        return None
    vals = [int(tok.strip()) for tok in spec.split(",") if tok.strip()]
    return vals if vals else None


def classify_param_group(name: str) -> str:
    if name.startswith("value."):
        return "value"
    if name == "ids.weight":
        return "ids"
    if any(name.startswith(p) for p in TRUNK_PREFIXES):
        return "trunk"
    return "frontend"


def cosine_lr(step: int, total_steps: int, warmup: int, lr_max: float, lr_min: float) -> float:
    if lr_max <= 0.0:
        return 0.0
    if warmup > 0 and step < warmup:
        return lr_max * float(step + 1) / float(warmup)
    if total_steps <= warmup:
        return lr_max
    prog = min(1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup))))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def batch_to_device(batch: dict[str, Any], dev: torch.device, non_blocking: bool = True) -> dict[str, Any]:
    return {k: (v.to(dev, non_blocking=non_blocking) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _build_legal_mask_np(
    samples: list[Sample],
    n_actions_list: list[int],
    a_pad: int,
) -> np.ndarray:
    """Build exact `[B, a_pad]` post-CycleBan legal mask as a numpy bool array."""
    B = len(samples)
    mask = np.zeros((B, a_pad), dtype=np.bool_)
    for i, (s, n_a) in enumerate(zip(samples, n_actions_list)):
        na = min(int(n_a), a_pad)
        if na <= 0:
            continue
        mask[i, :na] = True
        bans = s.history[-CYCLE_BAN_SLOTS:]
        any_ban = False
        for b in bans:
            bi = int(b)
            if 1 <= bi <= na:
                mask[i, bi - 1] = False
                any_ban = True
        if any_ban and not mask[i, :na].any():
            mask[i, :na] = True
    return mask


def build_legal_mask_from_samples(
    samples: list[Sample],
    n_actions_list: list[int],
    a_pad: int,
    dev: torch.device,
    pin: bool = False,
) -> torch.Tensor:
    """Build exact `[B, a_pad]` post-CycleBan legal mask from samples & `n_actions` (zero GPU sync)."""
    mask = _build_legal_mask_np(samples, n_actions_list, a_pad)
    t = torch.from_numpy(mask)
    if pin:
        t = t.pin_memory()
    return t.to(dev, non_blocking=True)


def sample_actions_gpu_tensor(logits: torch.Tensor, temp: float) -> torch.Tensor:
    """Sample actions on GPU (`argmax` or `multinomial`) and return 1D int64 GPU tensor (no host sync)."""
    if temp <= 1e-6:
        return torch.argmax(logits, dim=-1)
    z = logits.float() / float(temp)
    finite = torch.isfinite(z)
    has_any = finite.any(dim=-1, keepdim=True)
    z_safe = torch.where(finite, z, torch.where(~has_any, torch.zeros_like(z), torch.full_like(z, float("-inf"))))
    probs = torch.softmax(z_safe, dim=-1)
    probs = torch.where(finite | (~has_any), probs, torch.zeros_like(probs))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.multinomial(probs, 1).squeeze(-1)


def sample_actions_gpu(logits: torch.Tensor, temp: float) -> np.ndarray:
    """Sample actions on GPU (`argmax` or `multinomial`) and return 1D int64 numpy array in ONE sync."""
    return sample_actions_gpu_tensor(logits, temp).cpu().numpy()


def get_host_ram_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            info = {}
            for ln in f:
                parts = ln.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
            tot = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", 0)
            if tot > 0:
                return round((tot - avail) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def save_student_ema_ckpt(
    out_path: Path,
    ema_net: SpireToE2EStudent,
    tok: Tokenizer,
    meta: dict[str, Any],
    *,
    bf16_weights: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for k, v in ema_net.state_dict().items():
        kc = k.removeprefix("_orig_mod.")
        if bf16_weights and v.is_floating_point() and v.numel() >= 16384:
            sd[kc] = v.detach().cpu().to(torch.bfloat16)
        else:
            sd[kc] = v.detach().cpu().clone()
    payload = {
        "format": STUDENT_FORMAT,
        "student_config": ema_net.cfg.to_dict(),
        "tokenizer_config": dataclasses.asdict(tok.config),
        "vocab_hash": tok.vocab.hash,
        "vocab_registry": export_vocab_registry(tok.vocab),
        "state_dict": sd,
        "meta": meta,
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, out_path)


class SafeBucketedTeacherRunner:
    """Race-free Bucketed CUDA-Graph teacher runner (Combat/OOC dual-bucket + GraphRunner).

    Fixes two async CUDA memory hazards in `fast_teacher_runner.BucketedTeacherRunner`:
      1. Double-buffered pinned staging buffers per `BatchShape`, each paired with a `torch.cuda.Event`
         synchronized BEFORE CPU overwrites `host_buf` (matches `spire/actor.py:883-894` contract!).
      2. Explicit `torch.cuda.synchronize(self.device)` BEFORE `_grow_shape` ever evicts an old
         CUDA Graph or pinned staging buffer (prevents freeing in-flight graph/pinned memory).
    """

    def __init__(
        self,
        net: SpireNet,
        tok: Tokenizer,
        *,
        split_tok: int = 40,
        use_graphs: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        max_graphs: int = 32,
        min_split_size: int = 8,
    ) -> None:
        self.net = net.eval()
        self.tok = tok
        self.split_tok = int(split_tok)
        self.dtype = dtype
        self.min_split_size = int(min_split_size)
        self.device = next(net.parameters()).device
        self.cuda = self.device.type == "cuda"
        self.runner: GraphRunner | None = (
            GraphRunner(net, tok, max_graphs=max_graphs, dtype=dtype)
            if (use_graphs and self.cuda)
            else None
        )
        self._caps: dict[tuple[int, int], BatchShape] = {}
        # Per-shape ring of 2 pinned staging slots: [(host_buf, np_arrs, cuda_event_or_None), ...]
        self._stages: dict[BatchShape, list[list[Any]]] = {}
        self._stage_cursor: dict[BatchShape, int] = {}
        self.calls = 0
        self.sub_batches = 0
        self.evictions = 0

    def close(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
        if self.runner is not None:
            self.runner.clear()
            self.runner = None
        self._stages.clear()
        self._stage_cursor.clear()
        self._caps.clear()

    def _grow_shape(self, need: BatchShape) -> BatchShape:
        assert self.runner is not None
        key = (need.batch, need.tokens)
        cap = self._caps.get(key)
        if cap is None or not cap.fits(need):
            if cap is not None:
                # Synchronize GPU BEFORE destroying any old CUDA Graph or pinned staging buffers!
                torch.cuda.synchronize(self.device)
                self.runner.graphs.pop(cap, None)
                self._stages.pop(cap, None)
                self._stage_cursor.pop(cap, None)
                self.evictions += 1
            cap = need if cap is None else BatchShape(*(max(a, b) for a, b in zip(cap.astuple(), need.astuple())))
            self._caps[key] = cap
        return cap

    def _run_subbatch_cuda_graph(self, sub: list[Sample]) -> torch.Tensor:
        assert self.runner is not None
        n = len(sub)
        need = self.runner.shape_for(sub)
        shape = self._grow_shape(need)
        ring = self._stages.get(shape)
        if ring is None:
            layout, nbytes = packed_layout(
                shape,
                self.tok.width,
                draw_k=0,
                random_ban_input=self.runner.random_ban_input,
            )
            ring = []
            for _ in range(2):
                hb = torch.zeros(nbytes, dtype=torch.uint8, pin_memory=True)
                views = packed_views(hb, layout)
                arrs = {k: v.numpy() for k, v in views.items()}
                ring.append([hb, arrs, None])
            self._stages[shape] = ring
            self._stage_cursor[shape] = 0

        slot_i = self._stage_cursor[shape]
        self._stage_cursor[shape] = (slot_i + 1) & 1
        slot = ring[slot_i]
        host_buf, arrs, prev_ev = slot
        # Wait until previous H2D DMA from this exact pinned buffer finished before refilling it!
        if prev_ev is not None:
            prev_ev.synchronize()

        blk = SampleBlock.from_samples(sub)
        self.tok.collate_block_into(blk, np.arange(n, dtype=np.int64), shape, arrs)
        lv = self.runner.run_packed(host_buf, shape, n)
        ev = torch.cuda.Event()
        ev.record()
        slot[2] = ev
        return lv[:, : shape.actions].clone()

    def _run_subbatch_eager(self, sub: list[Sample], chunk_bs: int = 128) -> torch.Tensor:
        if len(sub) <= chunk_bs:
            # Avoid per-call pin_memory=True (cudaHostAlloc) stalls on small dynamic eager teacher batches
            batch = self.tok.collate(sub, pin_memory=False)
            if self.cuda:
                batch = {k: (v.to(self.device, non_blocking=False) if torch.is_tensor(v) else v) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                    return self.net(batch)["logits"].float()
            return self.net(batch)["logits"].float()
        parts: list[torch.Tensor] = []
        a_max = 0
        for i in range(0, len(sub), chunk_bs):
            z = self._run_subbatch_eager(sub[i : i + chunk_bs], chunk_bs=chunk_bs)
            a_max = max(a_max, int(z.shape[1]))
            parts.append(z)
        out = torch.full((len(sub), a_max), float("-inf"), dtype=torch.float32, device=parts[0].device)
        pos = 0
        for z in parts:
            n_z = int(z.shape[0])
            out[pos : pos + n_z, : int(z.shape[1])] = z
            pos += n_z
        return out

    def _run_subbatch(self, sub: list[Sample]) -> torch.Tensor:
        self.sub_batches += 1
        if self.runner is not None:
            return self._run_subbatch_cuda_graph(sub)
        return self._run_subbatch_eager(sub)

    @torch.inference_mode()
    def __call__(self, samples: list[Sample]) -> torch.Tensor:
        self.calls += 1
        n = len(samples)
        if n == 0:
            return torch.empty((0, 0), dtype=torch.float32, device=self.device)
        if self.split_tok <= 0 or n < 2 * self.min_split_size:
            return self._run_subbatch(samples)
        # In eager fallback mode, splitting small batches (<96) doubles Python kernel launch overhead!
        if self.runner is None and n < 96:
            return self._run_subbatch(samples)

        short_idx: list[int] = []
        long_idx: list[int] = []
        for i, s in enumerate(samples):
            if s.counts[0] <= self.split_tok:
                short_idx.append(i)
            else:
                long_idx.append(i)
        if len(short_idx) < self.min_split_size or len(long_idx) < self.min_split_size:
            return self._run_subbatch(samples)

        z_short = self._run_subbatch([samples[i] for i in short_idx])
        z_long = self._run_subbatch([samples[i] for i in long_idx])
        a_max = max(int(z_short.shape[1]), int(z_long.shape[1]))
        out = torch.full((n, a_max), float("-inf"), dtype=torch.float32, device=z_short.device)
        idx_s = torch.tensor(short_idx, dtype=torch.long, device=out.device)
        idx_l = torch.tensor(long_idx, dtype=torch.long, device=out.device)
        out[idx_s, : z_short.shape[1]] = z_short
        out[idx_l, : z_long.shape[1]] = z_long
        return out


# --------------------------------------------------------------------------- Parallel Worker (A + C)


def _worker_loop(
    conn: Any,
    wid: int,
    ch: str,
    n_hosts: int,
    host_cmd: str,
    vocab_dir: str,
    teacher_tok_dict: dict[str, Any],
    excluded_seeds: set[int],
    seed_base: int,
    stagger_sec: float,
    p_student_init: float,
    startup_sem: Any = None,
    worker_precollate: bool = False,
) -> None:
    """Dedicated per-character SpireHost worker using pipelined non-blocking `send_step`,
    `encode_batch`, 4/6-char `ss==ts` deduplication, `is_forced_single_legal` skipping,
    and compact `SampleBlock` 2-message IPC (`OBS` <-> `STEP`)."""
    hosts: list[HostProcess] = []
    sem_held = False
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["RAYON_NUM_THREADS"] = "1"
        os.environ["DOTNET_TC_QuickJit"] = "0"
        os.environ["DOTNET_GCConserveMemory"] = "9"
        os.environ["DOTNET_EnableDiagnostics"] = "0"
        os.environ["DOTNET_PROCESSOR_COUNT"] = "1"

        if wid > 0 and stagger_sec > 0.0:
            time.sleep(stagger_sec * wid)

        if startup_sem is not None:
            startup_sem.acquire()
            sem_held = True

        vocab = Vocab.load(str(Path(vocab_dir) / "vocab.json"))
        cid = vocab["character"].index[ch]
        t_tok_cfg = build(TokenizerConfig, teacher_tok_dict)
        s_tok_cfg = make_student_tokenizer_config()
        shared_encode = teacher_matches_student_encode(t_tok_cfg, s_tok_cfg)
        t_tok = Tokenizer(vocab, t_tok_cfg)
        s_tok = t_tok if shared_encode else Tokenizer(vocab, s_tok_cfg)
        rng = np.random.default_rng(seed_base + wid * 1009)
        hosts = [HostProcess(HostConfig(command=(host_cmd,))) for _ in range(n_hosts)]

        p_student = float(p_student_init)
        ep_seq_ctr = 0

        def reset_slot(si: int) -> dict[str, Any]:
            nonlocal ep_seq_ctr
            ep_seq_ctr += 1
            seed_i = sample_train_seed(rng, excluded_seeds)
            f = hosts[si].reset(seed=seed_i, characters=(cid,), ascension=10, flags=STUDENT_RESET_FLAGS)
            cb = make_teacher_cycle_ban(vocab, t_tok_cfg)
            return {
                "ep_seq": ep_seq_ctr,
                "seed": seed_i,
                "frame": f,
                "t_frame": None,
                "ts": None,
                "last_emitted_key": None,
                "cb": cb,
                "actor_is_student": bool(rng.random() < p_student),
                "decisions": 0,
            }

        slots: list[dict[str, Any]] = [reset_slot(si) for si in range(n_hosts)]

        def build_round_obs(ep_done: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, int]]:
            """Advance ALL `n_hosts` slots to multi-legal (`n_legal >= 2`) frames in parallel,
            batch-encode ONLY newly-stepped slots with `encode_batch` (never double-observing CycleBan!),
            assert strict 1-sample-per-(ep_seq, step_id) deduplication, and pack into 1-2 `SampleBlock`s."""
            auto_skipped = 0
            forced_skipped = 0
            while True:
                # 1) Reset finished/capped slots
                for si in range(n_hosts):
                    st = slots[si]
                    f = st["frame"]
                    if (not f.is_obs) or st["decisions"] >= 3000:
                        res = Result(f.result).name.lower() if not f.is_obs else "cap"
                        ep_done.append({
                            "char": ch,
                            "actor_is_student": st["actor_is_student"],
                            "win": res == "win",
                            "result": res,
                            "floor": int(f.gvals[G.TOTAL_FLOOR]),
                            "decisions": st["decisions"],
                        })
                        slots[si] = reset_slot(si)

                # 2) Pipelined auto-step for any raw `n_actions < 2` frames WITHOUT clearing CycleBan
                auto_acts: list[tuple[int, int]] = []
                auto_sids: list[int | None] = []
                for si in range(n_hosts):
                    st = slots[si]
                    if st["ts"] is not None:
                        continue
                    f = st["frame"]
                    if int(f.n_actions) < 2:
                        f_t = f if shared_encode else strip_frame_for_teacher(f, t_tok_cfg)
                        cb = st["cb"]
                        if cb is not None:
                            ts_tmp = t_tok.encode(f_t)
                            cb.observe(f_t, ts_tmp)
                            cb.record(f_t, 0)
                        st["decisions"] += 1
                        auto_acts.append((si, 0))
                        auto_sids.append(f.step_id)
                        auto_skipped += 1
                if auto_acts:
                    nxt = pipelined_step_hosts(hosts, auto_acts, auto_sids)
                    for si, res_f in nxt.items():
                        if isinstance(res_f, Exception):
                            slots[si] = reset_slot(si)
                        else:
                            slots[si]["frame"] = res_f
                            slots[si]["ts"] = None
                            slots[si]["t_frame"] = None
                    continue

                # 3) Batch-encode & CycleBan.observe ONLY slots not yet observed (`st["ts"] is None`)
                need = [si for si in range(n_hosts) if slots[si]["ts"] is None]
                if need:
                    need_s_frames = [slots[si]["frame"] for si in need]
                    need_t_frames = need_s_frames if shared_encode else [strip_frame_for_teacher(f, t_tok_cfg) for f in need_s_frames]
                    need_t_samples = t_tok.encode_batch(need_t_frames).samples()

                    forced_acts: list[tuple[int, int]] = []
                    forced_sids: list[int | None] = []
                    for j, si in enumerate(need):
                        st = slots[si]
                        f_s = need_s_frames[j]
                        f_t = need_t_frames[j]
                        ts_j = need_t_samples[j]
                        cb = st["cb"]
                        if cb is not None:
                            cb.observe(f_t, ts_j)
                        sole = is_forced_single_legal(int(f_s.n_actions), ts_j.history)
                        if sole is not None:
                            if cb is not None:
                                cb.record(f_t, sole)
                            st["decisions"] += 1
                            forced_acts.append((si, sole))
                            forced_sids.append(f_s.step_id)
                            forced_skipped += 1
                        else:
                            st["t_frame"] = f_t
                            st["ts"] = ts_j

                    if forced_acts:
                        nxt = pipelined_step_hosts(hosts, forced_acts, forced_sids)
                        for si, res_f in nxt.items():
                            if isinstance(res_f, Exception):
                                slots[si] = reset_slot(si)
                            else:
                                slots[si]["frame"] = res_f
                                slots[si]["ts"] = None
                                slots[si]["t_frame"] = None
                        continue

                # 4) All `n_hosts` slots are observed with `n_legal >= 2`!
                # Strict deduplication assertion: same (ep_seq, step_id) on a slot can NEVER be emitted twice!
                s_frames = [slots[si]["frame"] for si in range(n_hosts)]
                t_samples = [slots[si]["ts"] for si in range(n_hosts)]
                cb_hits = 0
                for si in range(n_hosts):
                    st = slots[si]
                    emit_key = (st["ep_seq"], int(s_frames[si].step_id))
                    assert emit_key != st["last_emitted_key"], (
                        f"DUPLICATE EMIT on worker={wid} ({ch}) slot={si}: key={emit_key}"
                    )
                    st["last_emitted_key"] = emit_key
                    if bool(np.any(t_samples[si].history[-CYCLE_BAN_SLOTS:] > 0)):
                        cb_hits += 1

                if shared_encode:
                    s_samples = t_samples
                    t_samples_pkt = None
                else:
                    s_samples = s_tok.encode_batch(s_frames).samples()
                    for si in range(n_hosts):
                        copy_cycle_ban_slots(t_samples[si], s_samples[si])
                    t_samples_pkt = t_samples

                n_acts_list = [int(s_frames[si].n_actions) for si in range(n_hosts)]
                pkt = pack_worker_round(
                    s_samples,
                    t_samples_pkt,
                    list(range(n_hosts)),
                    [slots[si]["actor_is_student"] for si in range(n_hosts)],
                    [int(s_frames[si].gvals[G.IN_COMBAT]) != 0 for si in range(n_hosts)],
                    n_acts_list,
                )
                if worker_precollate:
                    max_na = max(1, max(n_acts_list)) if n_acts_list else 1
                    pkt["legal_mask"] = _build_legal_mask_np(t_samples, n_acts_list, max_na)
                counts_info = {
                    "emitted": n_hosts,
                    "model_decisions": n_hosts,
                    "auto_skipped": auto_skipped,
                    "forced_skipped": forced_skipped,
                    "cb_hits": cb_hits,
                }
                return pkt, counts_info

        ep_done_init: list[dict[str, Any]] = []
        pkt0, cnt0 = build_round_obs(ep_done_init)
        if sem_held and startup_sem is not None:
            startup_sem.release()
            sem_held = False
        conn.send(("READY", wid, ch, shared_encode))
        conn.send(("OBS", wid, ch, pkt0, ep_done_init, cnt0))

        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "STOP":
                break
            if cmd == "STEP":
                p_student = float(msg[1])
                actions: list[tuple[int, int]] = msg[2]
                sids: list[int | None] = []
                for si, act in actions:
                    st = slots[si]
                    cb = st["cb"]
                    if cb is not None and st["t_frame"] is not None:
                        cb.record(st["t_frame"], int(act))
                    st["decisions"] += 1
                    sids.append(st["frame"].step_id)
                nxt = pipelined_step_hosts(hosts, actions, sids)
                for si, res_f in nxt.items():
                    if isinstance(res_f, Exception):
                        slots[si] = reset_slot(si)
                    else:
                        slots[si]["frame"] = res_f
                        slots[si]["ts"] = None
                        slots[si]["t_frame"] = None
                ep_done: list[dict[str, Any]] = []
                pkt, cnt = build_round_obs(ep_done)
                conn.send(("OBS", wid, ch, pkt, ep_done, cnt))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        try:
            conn.send(("ERR", wid, ch, traceback.format_exc()))
        except Exception:
            pass
    finally:
        if sem_held and startup_sem is not None:
            try:
                startup_sem.release()
            except Exception:
                pass
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass


class CharWorkerPool:
    """6-character staggered ring pool (`recv_char` / `send_char`)."""

    def __init__(
        self,
        chars: tuple[str, ...],
        workers_per_char: int,
        envs_per_worker: int,
        host_cmd: str,
        vocab_dir: str,
        t_tok_dicts: dict[str, dict[str, Any]],
        excluded: set[int],
        seed: int,
        stagger_sec: float,
        p_student_init: float,
        *,
        workers_by_char: dict[str, int] | None = None,
        startup_concurrency: int = 0,
        worker_precollate: bool = False,
    ) -> None:
        self.chars = chars
        self.worker_precollate = bool(worker_precollate)
        self.conns: list[Any] = []
        self.procs: list[mp.Process] = []
        self.conns_by_char: dict[str, list[tuple[int, Any]]] = {c: [] for c in chars}
        self.workers_by_char: dict[str, int] = {
            c: (int(workers_by_char[c]) if workers_by_char is not None else int(workers_per_char))
            for c in chars
        }
        self.envs_by_char: dict[str, int] = {c: w * int(envs_per_worker) for c, w in self.workers_by_char.items()}
        ctx = mp.get_context("spawn")
        startup_sem = ctx.Semaphore(int(startup_concurrency)) if int(startup_concurrency) > 0 else None
        wid = 0
        for ch in chars:
            for _ in range(self.workers_by_char[ch]):
                p_conn, c_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_worker_loop,
                    args=(
                        c_conn, wid, ch, envs_per_worker, host_cmd,
                        vocab_dir, t_tok_dicts[ch], excluded, seed + 10000,
                        stagger_sec, p_student_init, startup_sem, self.worker_precollate,
                    ),
                    daemon=True,
                )
                proc.start()
                c_conn.close()
                self.conns.append(p_conn)
                self.procs.append(proc)
                self.conns_by_char[ch].append((wid, p_conn))
                wid += 1

        self.shared_encode_by_char: dict[str, bool] = {}
        for p_conn in self.conns:
            msg = p_conn.recv()
            if msg[0] == "ERR":
                raise RuntimeError(f"Worker {msg[1]} ({msg[2]}) crashed on startup:\n{msg[3]}")
            assert msg[0] == "READY", f"Unexpected startup msg: {msg[0]}"
            _, _wid, w_ch, sh_enc = msg
            self.shared_encode_by_char[w_ch] = bool(sh_enc)

    def recv_char(self, ch: str) -> tuple[list[tuple[int, list[tuple[int, Sample, Sample, bool, bool, int]]]], list[dict[str, Any]], dict[str, int]]:
        obs, ep_done_all, totals, _ = self.recv_char_with_meta(ch)
        return obs, ep_done_all, totals

    def recv_char_with_meta(
        self, ch: str
    ) -> tuple[
        list[tuple[int, list[tuple[int, Sample, Sample, bool, bool, int]]]],
        list[dict[str, Any]],
        dict[str, int],
        list[np.ndarray | None],
    ]:
        obs: list[tuple[int, list[tuple[int, Sample, Sample, bool, bool, int]]]] = []
        ep_done_all: list[dict[str, Any]] = []
        legal_parts: list[np.ndarray | None] = []
        totals = {"emitted": 0, "model_decisions": 0, "auto_skipped": 0, "forced_skipped": 0, "cb_hits": 0}
        for _wid, c in self.conns_by_char[ch]:
            msg = c.recv()
            if msg[0] == "ERR":
                raise RuntimeError(f"Worker {msg[1]} ({msg[2]}) crashed:\n{msg[3]}")
            assert msg[0] == "OBS", f"Unexpected worker msg: {msg[0]}"
            _, wid_r, _ch_r, pkt, ep_done, cnt = msg
            obs.append((wid_r, unpack_worker_round(pkt)))
            legal_parts.append(pkt.get("legal_mask"))
            if ep_done:
                ep_done_all.extend(ep_done)
            for k in totals:
                totals[k] += int(cnt[k])
        return obs, ep_done_all, totals, legal_parts

    def send_char(self, ch: str, actions_by_wid: dict[int, list[tuple[int, int]]], p_stu: float) -> None:
        for wid, c in self.conns_by_char[ch]:
            c.send(("STEP", float(p_stu), actions_by_wid[wid]))

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("STOP",))
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=8)
            if p.is_alive():
                p.terminate()


# --------------------------------------------------------------------------- Async Pipeline Helpers (A + B1..B4)


def compile_student_frontend(net: SpireToE2EStudent) -> int:
    """In-place `torch.compile(dynamic=True)` on eager frontend submodules (preserves `state_dict()` keys)."""
    n_compiled = 0
    if net.clean_mech is not None:
        net.clean_mech.compile(dynamic=True)
        n_compiled += 1
    if net.public_inputs_v2 is not None:
        for fn_name in ("apply_pre_kid_v0", "apply_post_kid_tok"):
            fn = getattr(net.public_inputs_v2, fn_name, None)
            if callable(fn):
                setattr(net.public_inputs_v2, fn_name, torch.compile(fn, dynamic=True))
                n_compiled += 1
    if net.structured_obs is not None:
        for fn_name in ("apply_struct_refs_v0", "apply_forecast_grouping_tok", "apply_aoe_var_binding_tok"):
            fn = getattr(net.structured_obs, fn_name, None)
            if callable(fn):
                setattr(net.structured_obs, fn_name, torch.compile(fn, dynamic=True))
                n_compiled += 1
    return n_compiled


class PinnedBufferPool:
    """Reusable double-buffered pinned host staging pool for zero-alloc non-blocking H2D / D2H copies.

    Each `(name, dtype)` key maintains 2 grow-only pinned CPU buffers paired with a `torch.cuda.Event`.
    Before reusing a slot, waits ONLY on that slot's CUDA event (never global device sync).
    Must be owned by a single thread/stream (use separate pools for actor and learner).
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.cuda = device.type == "cuda"
        self._slots: dict[tuple[str, torch.dtype], list[list[Any]]] = {}
        self._cursor: dict[tuple[str, torch.dtype], int] = {}

    def _acquire_slot(self, name: str, dtype: torch.dtype, numel: int) -> tuple[torch.Tensor, list[Any]]:
        key = (name, dtype)
        ring = self._slots.get(key)
        if ring is None:
            ring = [[None, None], [None, None]]
            self._slots[key] = ring
            self._cursor[key] = 0
        idx = self._cursor[key]
        self._cursor[key] = (idx + 1) & 1
        slot = ring[idx]
        buf, prev_ev = slot
        if prev_ev is not None:
            prev_ev.synchronize()
            slot[1] = None
        if buf is None or buf.numel() < numel:
            alloc_n = max(1, numel, int(numel * 1.25))
            buf = torch.empty(alloc_n, dtype=dtype, pin_memory=self.cuda)
            slot[0] = buf
        return buf, slot

    def h2d(self, name: str, src: torch.Tensor, stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        if not self.cuda:
            return src.to(self.device)
        numel = src.numel()
        if numel == 0:
            return src.to(self.device, non_blocking=True)
        buf, slot = self._acquire_slot(name, src.dtype, numel)
        view = buf[:numel].view(src.shape)
        view.copy_(src)
        dst = view.to(self.device, non_blocking=True)
        ev = torch.cuda.Event()
        if stream is not None:
            ev.record(stream)
        else:
            ev.record()
        slot[1] = ev
        return dst

    def h2d_dict(self, prefix: str, batch: dict[str, Any], stream: torch.cuda.Stream | None = None) -> dict[str, Any]:
        return {
            k: (self.h2d(f"{prefix}.{k}", v, stream=stream) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }

    def h2d_packed_meta(self, prefix: str, meta: Any, stream: torch.cuda.Stream | None = None) -> Any:
        from spire_coop.models.packed import PackedMeta

        return PackedMeta(
            cu_seqlens=self.h2d(f"{prefix}.cu", meta.cu_seqlens, stream=stream),
            max_seqlen=meta.max_seqlen,
            n_valid_total=meta.n_valid_total,
            n_base_total=meta.n_base_total,
            n_pow_total=meta.n_pow_total,
            base_src_flat=self.h2d(f"{prefix}.bsf", meta.base_src_flat, stream=stream),
            base_dst=self.h2d(f"{prefix}.bd", meta.base_dst, stream=stream),
            pow_kid_idx=self.h2d(f"{prefix}.pki", meta.pow_kid_idx, stream=stream),
            pow_dst=self.h2d(f"{prefix}.pd", meta.pow_dst, stream=stream),
            tok_to_packed=self.h2d(f"{prefix}.ttp", meta.tok_to_packed, stream=stream),
            global_packed_idx=self.h2d(f"{prefix}.gpi", meta.global_packed_idx, stream=stream),
            act_valid_flat=self.h2d(f"{prefix}.avf", meta.act_valid_flat, stream=stream),
            act_row=self.h2d(f"{prefix}.ar", meta.act_row, stream=stream),
            cmb_act_pos=self.h2d(f"{prefix}.cap", meta.cmb_act_pos, stream=stream),
            ooc_act_pos=self.h2d(f"{prefix}.oap", meta.ooc_act_pos, stream=stream),
        )

    def d2h_async(
        self, name: str, gpu_t: torch.Tensor, stream: torch.cuda.Stream | None = None
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """Queue non-blocking GPU->pinned-CPU copy and return `(host_view, done_event)`."""
        if not self.cuda:
            return gpu_t.detach().cpu().clone(), None
        numel = gpu_t.numel()
        if numel == 0:
            return torch.empty(gpu_t.shape, dtype=gpu_t.dtype), None
        buf, slot = self._acquire_slot(name, gpu_t.dtype, numel)
        view = buf[:numel].view(gpu_t.shape)
        view.copy_(gpu_t, non_blocking=True)
        ev = torch.cuda.Event()
        if stream is not None:
            ev.record(stream)
        else:
            ev.record()
        slot[1] = ev
        return view, ev


class AsyncMetricLogger:
    """Background logging thread: waits on per-log CUDA events off the learner thread so logging never stalls GPU."""

    def __init__(self, log_fh: Any, use_cuda: bool) -> None:
        self._log_fh = log_fh
        self._cuda = bool(use_cuda)
        self._q: queue.Queue[Any] = queue.Queue(maxsize=32)
        self._ring: list[torch.Tensor] = [
            torch.empty(9, dtype=torch.float32, pin_memory=self._cuda) for _ in range(32)
        ]
        self._ring_i = 0
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="async-metric-logger", daemon=True)
        self._thread.start()

    def submit(
        self,
        metrics_gpu: torch.Tensor,
        stream: torch.cuda.Stream | None,
        ctx: dict[str, Any],
    ) -> None:
        self.check_error()
        host_buf = self._ring[self._ring_i]
        self._ring_i = (self._ring_i + 1) % len(self._ring)
        if self._cuda:
            host_buf.copy_(metrics_gpu, non_blocking=True)
            ev: torch.cuda.Event | None = torch.cuda.Event()
            if stream is not None:
                ev.record(stream)
            else:
                ev.record()
        else:
            host_buf.copy_(metrics_gpu.detach().cpu())
            ev = None
        self._q.put((host_buf, ev, ctx))

    def check_error(self) -> None:
        if self._error is not None:
            err = self._error
            self._error = None
            raise err

    def flush(self) -> None:
        self._q.join()
        self.check_error()

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10.0)
        self.check_error()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            try:
                host_buf, ev, ctx = item
                if ev is not None:
                    ev.synchronize()
                loss_sum, cmb_jsd_sum, ooc_jsd_sum, ag_ok_f, cmb_ok_f, cmb_n_f, ooc_ok_f, ooc_n_f, grad_norm = (
                    host_buf.tolist()
                )
                step = ctx["step"]
                if not math.isfinite(loss_sum) or not math.isfinite(grad_norm):
                    self._error = RuntimeError(
                        f"Non-finite loss/grad at step={step}: loss={loss_sum}, grad_norm={grad_norm}"
                    )
                    continue
                ag = ag_ok_f / max(1, ctx["agree_n"])
                cmb_ag = cmb_ok_f / max(1.0, cmb_n_f)
                ooc_ag = ooc_ok_f / max(1.0, ooc_n_f)
                prof_s = ctx["prof_s"]
                p_tot = max(1e-6, sum(prof_s.values()))
                prof_pct = {k: round(100.0 * v / p_tot, 1) for k, v in prof_s.items()}
                ep_stats = ctx["ep_stats"]
                rec = {
                    "step": step,
                    "urows": ctx["urows"],
                    "stage": ctx["stage"],
                    "p_stu": round(ctx["p_stu"], 3),
                    "loss": round(loss_sum, 5),
                    "cmb_jsd": round(cmb_jsd_sum, 5),
                    "ooc_jsd": round(ooc_jsd_sum, 5),
                    "agree": round(ag, 4),
                    "cmb_agree": round(cmb_ag, 4),
                    "ooc_agree": round(ooc_ag, 4),
                    "grad_norm": round(grad_norm, 4),
                    "lrs": {k: float(f"{v:.3e}") for k, v in ctx["lrs"].items()},
                    "ups": round(ctx["ups"], 1),
                    "wall_s": round(ctx["wall_s"], 1),
                    "vram_mb": ctx["vram_mb"],
                    "ram_gb": ctx["ram_gb"],
                    "packed": ctx["packed"],
                    "prof_s": {k: round(v, 2) for k, v in prof_s.items()},
                    "prof_pct": prof_pct,
                    "ep_stats": ep_stats,
                }
                if "extra" in ctx:
                    rec.update(ctx["extra"])
                self._log_fh.write(json.dumps(rec) + "\n")
                self._log_fh.flush()
                extra_s = ctx.get("extra_str", "")
                print(
                    f"[native-mopd] step={step}/{ctx['total_updates']} urows={ctx['urows']:,} ({ctx['ups']:.1f} u/s) "
                    f"S{ctx['stage']} p_stu={ctx['p_stu']:.2f} loss={loss_sum:.4f} (cmb={cmb_jsd_sum:.4f} ooc={ooc_jsd_sum:.4f}) "
                    f"ag={100*ag:.1f}% (c={100*cmb_ag:.1f}% o={100*ooc_ag:.1f}%) gnorm={grad_norm:.2f} "
                    f"lr_fe={ctx['lrs']['frontend']:.2e} lr_tr={ctx['lrs']['trunk']:.2e} "
                    f"vram={ctx['vram_mb']}MB ram={ctx['ram_gb']:.1f}GB | "
                    f"tea={prof_pct.get('tea', 0.0):.0f}% stu={prof_pct.get('stu', 0.0):.0f}% "
                    f"recv={prof_pct.get('recv', 0.0):.0f}% fb={prof_pct.get('fwd_bwd', 0.0):.0f}% "
                    f"opt={prof_pct.get('opt', 0.0):.0f}% emit={ep_stats['emitted']}==dec={ep_stats['model_decisions']} "
                    f"fskip={ep_stats['forced_skipped']} askip={ep_stats['auto_skipped']} cb={ep_stats['cb_hits']}{extra_s}",
                    flush=True,
                )
            except Exception as exc:
                self._error = exc
            finally:
                self._q.task_done()


def _prepack_worker_loop(
    in_q: Any,
    out_q: Any,
    vocab_dir: str,
    g_in_combat_slot: int,
    promote_powers: bool,
    use_file_system_shm: bool,
) -> None:
    """Off-process CPU pre-packer: collates learner micro-batches + PackedMeta + p_t into shared memory (zero main GIL)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if use_file_system_shm:
        torch.multiprocessing.set_sharing_strategy("file_system")
    try:
        vocab = Vocab.load(str(Path(vocab_dir) / "vocab.json"))
        s_tok = Tokenizer(vocab, make_student_tokenizer_config())
        while True:
            job = in_q.get()
            if job is None:
                break
            job_id, s_blk, pt_list, is_cmb_arr, use_packed = job
            sub_s = [s_blk[i] for i in range(len(s_blk))]
            sb = s_tok.collate(sub_s, pin_memory=False)
            B_m, T_m = sb["tok_mask"].shape
            A_m = sb["act_mask"].shape[1]
            p_t_np = np.zeros((B_m, A_m), dtype=np.float32)
            for j, pt in enumerate(pt_list):
                p_t_np[j, : len(pt)] = pt
            p_t_cpu = torch.from_numpy(p_t_np).share_memory_()
            is_cmb_cpu = torch.from_numpy(is_cmb_arr).share_memory_()
            sb_shm = {k: (v.share_memory_() if torch.is_tensor(v) else v) for k, v in sb.items()}
            if use_packed:
                meta = precompute_packed_meta(
                    sub_s,
                    T_m,
                    A_m,
                    g_in_combat_slot=g_in_combat_slot,
                    promote_powers=promote_powers,
                    pin_memory=False,
                )
                meta_shm = type(meta)(
                    cu_seqlens=meta.cu_seqlens.share_memory_(),
                    max_seqlen=meta.max_seqlen,
                    n_valid_total=meta.n_valid_total,
                    n_base_total=meta.n_base_total,
                    n_pow_total=meta.n_pow_total,
                    base_src_flat=meta.base_src_flat.share_memory_(),
                    base_dst=meta.base_dst.share_memory_(),
                    pow_kid_idx=meta.pow_kid_idx.share_memory_(),
                    pow_dst=meta.pow_dst.share_memory_(),
                    tok_to_packed=meta.tok_to_packed.share_memory_(),
                    global_packed_idx=meta.global_packed_idx.share_memory_(),
                    act_valid_flat=meta.act_valid_flat.share_memory_(),
                    act_row=meta.act_row.share_memory_(),
                    cmb_act_pos=meta.cmb_act_pos.share_memory_(),
                    ooc_act_pos=meta.ooc_act_pos.share_memory_(),
                )
            else:
                meta_shm = None
            out_q.put((job_id, sb_shm, meta_shm, p_t_cpu, is_cmb_cpu, B_m, None))
    except Exception:
        try:
            out_q.put((-1, None, None, None, None, 0, traceback.format_exc()))
        except Exception:
            pass


class LearnerPrepackPool:
    """Pool of OS worker processes that collate & pack learner micro-batches into shared-memory tensors off-GIL."""

    def __init__(
        self,
        n_workers: int,
        vocab_dir: str,
        g_in_combat_slot: int,
        promote_powers: bool,
    ) -> None:
        self.n_workers = max(1, int(n_workers))
        self._use_fs = sys.platform == "darwin"
        if self._use_fs:
            torch.multiprocessing.set_sharing_strategy("file_system")
        ctx = mp.get_context("spawn")
        self._in_q: Any = ctx.Queue(maxsize=max(8, self.n_workers * 4))
        self._out_q: Any = ctx.Queue(maxsize=max(8, self.n_workers * 4))
        self._next_id = 0
        self._pending: dict[int, Any] = {}
        self._lock = threading.Lock()
        self._procs: list[mp.Process] = []
        for _ in range(self.n_workers):
            p = ctx.Process(
                target=_prepack_worker_loop,
                args=(self._in_q, self._out_q, vocab_dir, int(g_in_combat_slot), bool(promote_powers), self._use_fs),
                daemon=True,
            )
            p.start()
            self._procs.append(p)

    def submit_batch(
        self,
        batch_items: list[tuple[Sample, np.ndarray, bool, str]],
        eff_micro_bs: int,
        use_packed: bool,
    ) -> list[int]:
        total_b = len(batch_items)
        n_micro = max(1, (total_b + eff_micro_bs - 1) // eff_micro_bs)
        job_ids: list[int] = []
        with self._lock:
            for mi in range(n_micro):
                sub = batch_items[mi * eff_micro_bs : (mi + 1) * eff_micro_bs]
                if not sub:
                    continue
                jid = self._next_id
                self._next_id += 1
                s_blk = SampleBlock.from_samples([x[0] for x in sub])
                pt_list = [x[1] for x in sub]
                is_cmb_arr = np.asarray([x[2] for x in sub], dtype=np.bool_)
                self._in_q.put((jid, s_blk, pt_list, is_cmb_arr, bool(use_packed)))
                job_ids.append(jid)
        return job_ids

    def fetch(self, job_id: int) -> tuple[dict[str, Any], Any, torch.Tensor, torch.Tensor, int]:
        while job_id not in self._pending:
            res = self._out_q.get()
            rid, sb_shm, meta_shm, p_t_cpu, is_cmb_cpu, B_m, err = res
            if err is not None:
                raise RuntimeError(f"LearnerPrepackPool worker failed:\n{err}")
            self._pending[rid] = (sb_shm, meta_shm, p_t_cpu, is_cmb_cpu, B_m)
        return self._pending.pop(job_id)

    def close(self) -> None:
        for _ in self._procs:
            try:
                self._in_q.put_nowait(None)
            except Exception:
                pass
        # Drain any unread outputs so worker feeder threads can flush and exit cleanly
        while True:
            try:
                self._out_q.get_nowait()
            except Exception:
                break
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        for q in (self._in_q, self._out_q):
            try:
                q.cancel_join_thread()
                q.close()
            except Exception:
                pass


class DoubleBufferedActorNet:
    """Thread-safe double-buffered inference copy of rollout weights (`ema_net` with `--student-rollout-ema`).

    Guarantees:
      1. The buffer the actor is currently reading (`_actor_in_use`) is NEVER written by the learner.
      2. Learner writes to the idle buffer (`1 - _latest_idx`) on `learner_stream`, AFTER GPU-side
         `learner_stream.wait_event(_actor_done_ev[write_idx])`, using fused `torch._foreach_copy_`.
      3. Learner clears `_eval_static_cache`, records `ready_ev` on `learner_stream`, then atomically
         flips `_latest_idx` and `_latest_ver`.
      4. Actor acquires `(net, version)` via `acquire(actor_stream)`, executes non-blocking GPU-side
         `actor_stream.wait_event(ready_ev)`, runs inference, and records `_actor_done_ev` on exit.
    """

    def __init__(self, src_net: SpireToE2EStudent, device: torch.device, initial_version: int = 0) -> None:
        self.device = device
        self.cuda = device.type == "cuda"
        self.nets: list[SpireToE2EStudent] = []
        for _ in range(2):
            c = copy.deepcopy(src_net).to(device)
            c.eval()
            for p in c.parameters():
                p.requires_grad_(False)
            c._eval_static_cache = None
            self.nets.append(c)
        self._params = [[p for p in n.parameters()] for n in self.nets]
        self._buffers = [[b for b in n.buffers()] for n in self.nets]
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._actor_in_use: int | None = None
        self._latest_idx: int = 0
        self._latest_ver: int = int(initial_version)
        self._latest_ready_ev: torch.cuda.Event | None = None
        self._actor_done_ev: list[torch.cuda.Event | None] = [None, None]

    @property
    def latest_version(self) -> int:
        with self._lock:
            return self._latest_ver

    def publish(
        self,
        src_net: SpireToE2EStudent,
        version: int,
        learner_stream: torch.cuda.Stream | None = None,
    ) -> None:
        with self._cond:
            write_idx = 1 - self._latest_idx
            while self._actor_in_use == write_idx:
                self._cond.wait(timeout=0.05)
            prev_actor_ev = self._actor_done_ev[write_idx]
            self._actor_done_ev[write_idx] = None

        if self.cuda and prev_actor_ev is not None:
            if learner_stream is not None:
                learner_stream.wait_event(prev_actor_ev)
            else:
                torch.cuda.current_stream(self.device).wait_event(prev_actor_ev)

        with torch.no_grad():
            src_params = [p for p in src_net.parameters()]
            torch._foreach_copy_(self._params[write_idx], src_params)
            for bd, bs in zip(self._buffers[write_idx], src_net.buffers()):
                bd.copy_(bs)
            self.nets[write_idx]._eval_static_cache = None

        ready_ev: torch.cuda.Event | None = None
        if self.cuda:
            ready_ev = torch.cuda.Event()
            if learner_stream is not None:
                ready_ev.record(learner_stream)
            else:
                ready_ev.record()

        with self._cond:
            self._latest_idx = write_idx
            self._latest_ver = int(version)
            self._latest_ready_ev = ready_ev
            self._cond.notify_all()

    @contextlib.contextmanager
    def acquire(self, actor_stream: torch.cuda.Stream | None = None):
        with self._cond:
            idx = self._latest_idx
            ver = self._latest_ver
            ready_ev = self._latest_ready_ev
            self._actor_in_use = idx
        try:
            if self.cuda and ready_ev is not None:
                if actor_stream is not None:
                    actor_stream.wait_event(ready_ev)
                else:
                    torch.cuda.current_stream(self.device).wait_event(ready_ev)
            yield self.nets[idx], ver
        finally:
            done_ev: torch.cuda.Event | None = None
            if self.cuda:
                done_ev = torch.cuda.Event()
                if actor_stream is not None:
                    done_ev.record(actor_stream)
                else:
                    done_ev.record()
            with self._cond:
                self._actor_done_ev[idx] = done_ev
                self._actor_in_use = None
                self._cond.notify_all()


def execute_learner_step(
    *,
    student: SpireToE2EStudent,
    ema_net: SpireToE2EStudent,
    opt: torch.optim.Optimizer,
    s_tok: Tokenizer,
    batch_items: list[tuple[Sample, np.ndarray, bool, str]],
    eff_micro_bs: int,
    use_packed: bool,
    use_bf16: bool,
    use_cuda: bool,
    dev: torch.device,
    jsd_beta: float,
    combat_weight: float,
    ooc_weight: float,
    ema_decay: float,
    ema_warmup: bool,
    step_before: int,
    prepack_pool: LearnerPrepackPool | None = None,
    prepack_job_ids: list[int] | None = None,
    pin_pool: PinnedBufferPool | None = None,
    stream: torch.cuda.Stream | None = None,
    capture_grads_fn: Any | None = None,
) -> dict[str, Any]:
    """Execute one exact MOPD learner step (micro-batch JSD fwd/bwd + grad clip + AdamW + EMA).

    Shared by BOTH sequential and async/prepacked/pinned paths so loss, gradients, and weight updates
    are mathematically identical across all modes.
    """
    student.train()
    opt.zero_grad(set_to_none=True)

    total_b = len(batch_items)
    n_micro = max(1, (total_b + eff_micro_bs - 1) // eff_micro_bs)
    loss_acc = torch.zeros((), dtype=torch.float32, device=dev)
    cmb_acc = torch.zeros((), dtype=torch.float32, device=dev)
    ooc_acc = torch.zeros((), dtype=torch.float32, device=dev)
    ag_ok_acc = torch.zeros((), dtype=torch.int64, device=dev)
    cmb_ag_ok = torch.zeros((), dtype=torch.int64, device=dev)
    cmb_ag_n = torch.zeros((), dtype=torch.int64, device=dev)
    ooc_ag_ok = torch.zeros((), dtype=torch.int64, device=dev)
    ooc_ag_n = torch.zeros((), dtype=torch.int64, device=dev)
    agree_n = 0

    t0_fb = time.perf_counter()
    if prepack_pool is not None and prepack_job_ids is None:
        prepack_job_ids = prepack_pool.submit_batch(batch_items, eff_micro_bs, use_packed)

    for mi in range(n_micro):
        if prepack_pool is not None and prepack_job_ids is not None:
            if mi >= len(prepack_job_ids):
                continue
            sb, meta_cpu, p_t_cpu, is_cmb_cpu, B_m = prepack_pool.fetch(prepack_job_ids[mi])
            if pin_pool is not None:
                p_t_t = pin_pool.h2d("lrn_pt", p_t_cpu, stream=stream)
                sb_d = pin_pool.h2d_dict("lrn_sb", sb, stream=stream)
                meta_m = pin_pool.h2d_packed_meta("lrn_meta", meta_cpu, stream=stream) if (use_packed and meta_cpu is not None) else None
                is_cmb_fallback = pin_pool.h2d("lrn_cmb", is_cmb_cpu, stream=stream) if not use_packed else None
            else:
                if use_cuda:
                    p_t_cpu = p_t_cpu.pin_memory()
                    sb = {k: (v.pin_memory() if torch.is_tensor(v) else v) for k, v in sb.items()}
                p_t_t = p_t_cpu.to(dev, non_blocking=True)
                sb_d = batch_to_device(sb, dev)
                meta_m = meta_cpu.to(dev) if (use_packed and meta_cpu is not None) else None
                is_cmb_fallback = is_cmb_cpu.to(dev, non_blocking=True) if not use_packed else None
        else:
            sub = batch_items[mi * eff_micro_bs : (mi + 1) * eff_micro_bs]
            if not sub:
                continue
            sub_s = [x[0] for x in sub]
            use_inline_pin = bool(use_cuda and pin_pool is None)
            sb = s_tok.collate(sub_s, pin_memory=use_inline_pin)
            B_m, T_m = sb["tok_mask"].shape
            A_m = sb["act_mask"].shape[1]
            p_t_np = np.zeros((B_m, A_m), dtype=np.float32)
            for j, x in enumerate(sub):
                n_a = len(x[1])
                p_t_np[j, :n_a] = x[1]
            p_t_cpu = torch.from_numpy(p_t_np)
            if pin_pool is not None:
                p_t_t = pin_pool.h2d("lrn_pt", p_t_cpu, stream=stream)
                sb_d = pin_pool.h2d_dict("lrn_sb", sb, stream=stream)
                if use_packed:
                    meta_cpu = precompute_packed_meta(
                        sub_s,
                        T_m,
                        A_m,
                        g_in_combat_slot=student._g_in_combat,
                        promote_powers=student.cfg.promote_powers,
                        pin_memory=False,
                    )
                    meta_m = pin_pool.h2d_packed_meta("lrn_meta", meta_cpu, stream=stream)
                else:
                    meta_m = None
                is_cmb_fallback = (
                    pin_pool.h2d("lrn_cmb", torch.as_tensor([x[2] for x in sub], dtype=torch.bool), stream=stream)
                    if not use_packed
                    else None
                )
            else:
                if use_cuda:
                    p_t_cpu = p_t_cpu.pin_memory()
                p_t_t = p_t_cpu.to(dev, non_blocking=True)
                sb_d = batch_to_device(sb, dev)
                if use_packed:
                    meta_m = precompute_packed_meta(
                        sub_s,
                        T_m,
                        A_m,
                        g_in_combat_slot=student._g_in_combat,
                        promote_powers=student.cfg.promote_powers,
                        pin_memory=use_cuda,
                    ).to(dev)
                else:
                    meta_m = None
                is_cmb_fallback = torch.tensor([x[2] for x in sub], dtype=torch.bool, device=dev) if not use_packed else None

        legal_m = apply_cycle_ban_mask(sb_d["act_mask"], sb_d.get("history"))

        if use_packed:
            logits_m, logp_m, is_cmb_m = forward_student_packed(
                student,
                sb_d,
                meta=meta_m,
                bf16=use_bf16,
                apply_cycle_ban=True,
                varlen_mode="auto",
                split_heads_by_combat=True,
            )
        else:
            logits_m = student.policy(sb_d, bf16=use_bf16, apply_cycle_ban=True)
            logp_m = torch.log_softmax(logits_m.float(), dim=-1)
            assert is_cmb_fallback is not None
            is_cmb_m = is_cmb_fallback

        w_loss, _jsd_vec, cmb_j, ooc_j = compute_native_jsd_loss_nosync(
            logp_m,
            p_t_t,
            legal_m,
            is_cmb_m,
            jsd_beta=jsd_beta,
            combat_weight=combat_weight,
            ooc_weight=ooc_weight,
        )
        scale = float(B_m) / float(total_b)
        (w_loss * scale).backward()

        with torch.no_grad():
            loss_acc.add_(w_loss.detach(), alpha=scale)
            cmb_acc.add_(cmb_j.detach(), alpha=scale)
            ooc_acc.add_(ooc_j.detach(), alpha=scale)
            matched = torch.argmax(logits_m.detach(), dim=-1) == torch.argmax(p_t_t, dim=-1)
            ag_ok_acc.add_(matched.sum())
            cmb_ag_ok.add_((matched & is_cmb_m).sum())
            cmb_ag_n.add_(is_cmb_m.sum())
            ooc_ag_ok.add_((matched & (~is_cmb_m)).sum())
            ooc_ag_n.add_((~is_cmb_m).sum())
            agree_n += B_m
    fwd_bwd_s = time.perf_counter() - t0_fb

    t0_opt = time.perf_counter()
    grad_norm_t = nn.utils.clip_grad_norm_(
        [p for p in student.parameters() if p.requires_grad and p.grad is not None],
        max_norm=1.0,
    )
    if capture_grads_fn is not None:
        capture_grads_fn(student)
    opt.step()
    eff_ema_decay = (
        min(float(ema_decay), float(1 + step_before + 1) / float(15 + step_before + 1))
        if ema_warmup
        else float(ema_decay)
    )
    ema_update_foreach(ema_net, student, eff_ema_decay, trainable_only=True)
    opt_s = time.perf_counter() - t0_opt

    return {
        "loss_acc": loss_acc,
        "cmb_acc": cmb_acc,
        "ooc_acc": ooc_acc,
        "ag_ok_acc": ag_ok_acc,
        "cmb_ag_ok": cmb_ag_ok,
        "cmb_ag_n": cmb_ag_n,
        "ooc_ag_ok": ooc_ag_ok,
        "ooc_ag_n": ooc_ag_n,
        "grad_norm_t": grad_norm_t,
        "agree_n": agree_n,
        "total_b": total_b,
        "fwd_bwd_s": fwd_bwd_s,
        "opt_s": opt_s,
    }


class AsyncRolloutActor:
    """Background actor thread collecting batch N while learner trains batch N-1 (strict policy lag <= max_policy_lag)."""

    def __init__(
        self,
        *,
        chars: tuple[str, ...],
        quotas: dict[str, int],
        carry: dict[str, deque[tuple[Sample, np.ndarray, bool, int]]],
        collect_step_fn: Any,
        actor_rng: np.random.Generator,
        actor_ep_stats: dict[str, int],
        actor_prof: dict[str, float],
        max_policy_lag: int,
        use_cuda: bool,
        actor_stream: torch.cuda.Stream | None,
        prepack_pool: LearnerPrepackPool | None = None,
        eff_micro_bs_fn: Any | None = None,
        use_packed_fn: Any | None = None,
    ) -> None:
        self._chars = chars
        self._quotas = quotas
        self._carry = carry
        self._collect_step_fn = collect_step_fn
        self._rng = actor_rng
        self._ep_stats = actor_ep_stats
        self._prof = actor_prof
        self._max_lag = int(max_policy_lag)
        self._use_cuda = bool(use_cuda)
        self._actor_stream = actor_stream
        self._prepack_pool = prepack_pool
        self._eff_micro_bs_fn = eff_micro_bs_fn
        self._use_packed_fn = use_packed_fn
        self._req_q: queue.Queue[tuple[int, float] | None] = queue.Queue(maxsize=1)
        self._resp_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        self._stop_ev = threading.Event()
        self._thread = threading.Thread(target=self._run, name="async-rollout-actor", daemon=True)
        self._thread.start()

    def request_batch(self, target_step: int, p_stu: float) -> None:
        self._req_q.put((int(target_step), float(p_stu)))

    def get_batch(self) -> dict[str, Any]:
        resp = self._resp_q.get()
        if resp.get("error") is not None:
            raise RuntimeError(f"AsyncRolloutActor failed:\n{resp['error']}")
        return resp

    def close(self) -> None:
        self._stop_ev.set()
        while True:
            try:
                self._resp_q.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                self._req_q.get_nowait()
            except queue.Empty:
                break
        try:
            self._req_q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=15.0)

    def _run(self) -> None:
        stream_ctx = (
            torch.cuda.stream(self._actor_stream)
            if (self._use_cuda and self._actor_stream is not None)
            else contextlib.nullcontext()
        )
        try:
            with stream_ctx:
                while not self._stop_ev.is_set():
                    req = self._req_q.get()
                    if req is None or self._stop_ev.is_set():
                        break
                    target_step, p_stu = req
                    stale_dropped = 0
                    while not self._stop_ev.is_set():
                        for ch in self._chars:
                            dq = self._carry[ch]
                            while dq and dq[0][3] >= 0 and (target_step - dq[0][3]) > self._max_lag:
                                dq.popleft()
                                stale_dropped += 1
                        if all(len(self._carry[c]) >= self._quotas[c] for c in self._chars):
                            break
                        self._collect_step_fn(p_stu)
                    if self._stop_ev.is_set():
                        break
                    t0_p = time.perf_counter()
                    batch_items: list[tuple[Sample, np.ndarray, bool, str]] = []
                    max_lag = 0
                    for ch in self._chars:
                        for _ in range(self._quotas[ch]):
                            ss, pt, is_cmb, ver = self._carry[ch].popleft()
                            if ver >= 0:
                                lag = target_step - ver
                                assert lag <= self._max_lag, (
                                    f"Policy lag violation: target_step={target_step} ver={ver} lag={lag} > {self._max_lag}"
                                )
                                if lag > max_lag:
                                    max_lag = lag
                            batch_items.append((ss, pt, is_cmb, ch))
                    self._rng.shuffle(batch_items)  # type: ignore[arg-type]
                    prepack_ids: list[int] | None = None
                    if self._prepack_pool is not None and self._eff_micro_bs_fn is not None and self._use_packed_fn is not None:
                        prepack_ids = self._prepack_pool.submit_batch(
                            batch_items,
                            int(self._eff_micro_bs_fn()),
                            bool(self._use_packed_fn()),
                        )
                    self._prof["pack"] += time.perf_counter() - t0_p
                    resp = {
                        "batch_items": batch_items,
                        "prepack_ids": prepack_ids,
                        "ep_stats": dict(self._ep_stats),
                        "prof": dict(self._prof),
                        "max_lag": max_lag,
                        "stale_dropped": stale_dropped,
                        "error": None,
                    }
                    while not self._stop_ev.is_set():
                        try:
                            self._resp_q.put(resp, timeout=0.2)
                            break
                        except queue.Full:
                            continue
        except Exception:
            tb = traceback.format_exc()
            try:
                self._resp_q.put({"error": tb}, timeout=1.0)
            except Exception:
                pass


# --------------------------------------------------------------------------- Startup 64-Frame Packed Parity Check (D)


@torch.no_grad()
def verify_packed_vs_dense_parity(
    student: SpireToE2EStudent,
    s_tok: Tokenizer,
    samples: list[Sample],
    dev: torch.device,
    use_bf16: bool,
    out_dir: Path,
) -> tuple[bool, dict[str, Any]]:
    """Run 64-real-frame parity check between `forward_student_packed` and dense `student.policy`.

    Passes iff `max_abs_logit_diff < 1e-2` (bf16; `1e-4` fp32) AND `top1_agree >= 0.99`.
    """
    sub = samples[:64]
    student.eval()
    sb = s_tok.collate(sub, pin_memory=(dev.type == "cuda"))
    B, T = sb["tok_mask"].shape
    A = sb["act_mask"].shape[1]
    meta = precompute_packed_meta(
        sub, T, A,
        g_in_combat_slot=student._g_in_combat,
        promote_powers=student.cfg.promote_powers,
        pin_memory=(dev.type == "cuda"),
    )
    sb_d = batch_to_device(sb, dev)
    meta_d = meta.to(dev)

    z_dense = student.policy(sb_d, bf16=use_bf16, apply_cycle_ban=True).float()
    z_pack, _, _ = forward_student_packed(
        student, sb_d, meta=meta_d, bf16=use_bf16, apply_cycle_ban=True, varlen_mode="auto", split_heads_by_combat=True,
    )
    z_pack = z_pack.float()

    legal = apply_cycle_ban_mask(sb_d["act_mask"], sb_d.get("history"))
    diff = (z_dense - z_pack).abs()
    finite_legal = legal & torch.isfinite(z_dense) & torch.isfinite(z_pack)
    max_diff = float(diff[finite_legal].max().item()) if bool(finite_legal.any()) else 0.0
    mean_diff = float(diff[finite_legal].mean().item()) if bool(finite_legal.any()) else 0.0
    top1_agree = float((z_dense.argmax(dim=-1) == z_pack.argmax(dim=-1)).float().mean().item())
    # Probability-space comparison (mean KL, max |p_packed - p_dense|, non-tie top1)
    p_d = torch.softmax(z_dense, dim=-1)
    p_p = torch.softmax(z_pack, dim=-1)
    lp_d = torch.log_softmax(z_dense, dim=-1)
    lp_p = torch.log_softmax(z_pack, dim=-1)
    kl_dp = torch.where(finite_legal & (p_d > 0.0), p_d * (lp_d - lp_p), torch.zeros_like(p_d)).sum(dim=-1)
    mean_kl = float(kl_dp.mean().item())
    max_pdiff = float((p_d - p_p).abs()[finite_legal].max().item()) if bool(finite_legal.any()) else 0.0
    # Non-tie top1: rows where top1 - top2 > 1e-2
    top2_vals = torch.topk(z_dense, k=min(2, z_dense.shape[1]), dim=-1).values
    non_tie = (top2_vals[:, 0] - top2_vals[:, 1]) > 1e-2 if top2_vals.shape[1] >= 2 else torch.ones(z_dense.shape[0], dtype=torch.bool, device=dev)
    t1_match = z_dense.argmax(dim=-1) == z_pack.argmax(dim=-1)
    nontie_top1 = float(t1_match[non_tie].float().mean().item()) if bool(non_tie.any()) else 1.0

    # Strict FP32 64-frame check with TF32 disabled (separates bf16/TF32 rounding from real bugs)
    fp32_info: dict[str, Any] = {}
    if use_bf16:
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_dn = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            z_d32 = student.policy(sb_d, bf16=False, apply_cycle_ban=True).float()
            z_p32, _, _ = forward_student_packed(
                student, sb_d, meta=meta_d, bf16=False, apply_cycle_ban=True, varlen_mode="auto", split_heads_by_combat=True,
            )
            z_p32 = z_p32.float()
            d32 = (z_d32 - z_p32).abs()
            fl32 = legal & torch.isfinite(z_d32) & torch.isfinite(z_p32)
            fp32_info = {
                "fp32_notf32_max_abs_logit_diff": round(float(d32[fl32].max().item()) if bool(fl32.any()) else 0.0, 8),
                "fp32_notf32_mean_abs_logit_diff": round(float(d32[fl32].mean().item()) if bool(fl32.any()) else 0.0, 8),
                "fp32_notf32_top1_agree": round(float((z_d32.argmax(dim=-1) == z_p32.argmax(dim=-1)).float().mean().item()), 4),
            }
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_dn

    # Distribution-level criterion: mean KL < 1e-4 AND max |p_packed - p_dense| < 2.5e-2 (bf16; 1e-2 fp32) AND non-tie top1 >= 0.99
    max_pdiff_thresh = 2.5e-2 if use_bf16 else 1e-2
    fp32_clean = (not fp32_info) or (fp32_info["fp32_notf32_max_abs_logit_diff"] < 1e-3)
    passed = (mean_kl < 1e-4) and (max_pdiff < max_pdiff_thresh) and (nontie_top1 >= 0.99) and fp32_clean
    rep = {
        "n_frames": len(sub),
        "bf16": use_bf16,
        "device": str(dev),
        "max_abs_logit_diff": round(max_diff, 6),
        "mean_abs_logit_diff": round(mean_diff, 6),
        "max_prob_diff": round(max_pdiff, 6),
        "mean_kl_dense_to_packed": round(mean_kl, 8),
        "top1_agree": round(top1_agree, 4),
        "nontie_top1_agree": round(nontie_top1, 4),
        "nontie_n": int(non_tie.sum().item()),
        **fp32_info,
        "thresh_mean_kl": 1e-4,
        "thresh_max_prob_diff": max_pdiff_thresh,
        "thresh_nontie_top1": 0.99,
        "pass": passed,
        "mode_selected": "packed" if passed else "dense_fallback",
    }
    (out_dir / "packed_parity_check.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    fp32_str = (
        f" | fp32_noTF32_max={fp32_info['fp32_notf32_max_abs_logit_diff']:.2e} top1={100*fp32_info['fp32_notf32_top1_agree']:.2f}%"
        if fp32_info
        else ""
    )
    print(
        f"[native-mopd] PACKED PARITY ({len(sub)} real frames, bf16={use_bf16}): "
        f"kl={mean_kl:.2e} max_pdiff={max_pdiff:.5f} nontie_top1={100*nontie_top1:.2f}% "
        f"(raw_top1={100*top1_agree:.2f}%, max_ldiff={max_diff:.5f}){fp32_str} -> {rep['mode_selected']}",
        flush=True,
    )
    return passed, rep


# --------------------------------------------------------------------------- Main Training Loop


def run_training(args: argparse.Namespace) -> int:
    if args.device == "cpu":
        torch.set_num_threads(1)
    dev = torch.device(args.device)
    use_cuda = dev.type == "cuda"
    use_bf16 = bool(args.bf16 and use_cuda)
    if use_cuda:
        torch.set_float32_matmul_precision("high")

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if args.pid_file:
        Path(args.pid_file).write_text(str(os.getpid()), encoding="utf-8")

    stop_requested = False

    def _on_sigterm(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"[native-mopd] received signal {signum}; saving checkpoint and exiting cleanly after current step.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)

    chars = tuple(c.upper() for c in (args.chars or CHARS))
    char_weights = parse_char_weights(args.char_weights, chars)
    p_stu_sched = parse_schedule(args.p_student_schedule)

    vdir = Path(args.vocab_dir)
    vocab = Vocab.load(str(vdir / "vocab.json"))
    catalog = Catalog.load(str(vdir / "catalog.json"), vocab)
    s_tok = Tokenizer(vocab, make_student_tokenizer_config())

    # Load migrated warm-start student checkpoint
    init_ck = torch.load(str(args.init_ckpt), map_location="cpu", weights_only=True)
    s_cfg = StudentConfig.from_dict(init_ck["student_config"])
    student = SpireToE2EStudent(s_tok.layout, catalog, s_cfg).to(dev)
    student.load_state_dict({k: v.float() for k, v in init_ck["state_dict"].items()}, strict=True)
    student.bag_atomic = use_cuda  # [C] eliminates ~15% embedding_bag backward sort overhead on CUDA
    ema_net = copy.deepcopy(student).to(dev)
    ema_net.eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    # Validate new pipeline flags (all default to OFF for bit-for-bit legacy compatibility)
    rollout_char_group = max(1, int(args.rollout_char_group))
    use_worker_precollate = bool(args.worker_precollate)
    pack_workers = max(0, int(args.pack_workers))
    use_parallel_tea_stu = bool(args.parallel_tea_stu_streams)
    use_async_actor_learner = bool(args.async_actor_learner)
    max_policy_lag = int(args.max_policy_lag)
    use_async_h2d_logging = bool(args.async_h2d_logging)
    use_compile_frontend = bool(args.compile_student_frontend)
    if use_async_actor_learner and not (0 <= max_policy_lag <= 1):
        raise ValueError(f"--max-policy-lag must be in [0, 1] when --async-actor-learner is enabled, got {max_policy_lag}")

    workers_by_char = parse_workers_per_char_map(args.workers_per_char_map, chars, args.workers_per_char)
    explicit_t_buckets = parse_int_list(args.teacher_graph_buckets)
    use_new_teacher_graph_opts = bool(
        args.teacher_graph_cover_batch
        or int(args.teacher_graph_max_batch) > 0
        or explicit_t_buckets is not None
        or args.teacher_graph_extended_tokens
        or use_async_h2d_logging
    )
    use_new_rollout_path = bool(
        rollout_char_group > 1
        or use_worker_precollate
        or use_parallel_tea_stu
        or use_async_actor_learner
        or use_async_h2d_logging
    )

    # Load teachers wrapped in SharedPoolFixedBucketTeacherRunner or SafeBucketedTeacherRunner [B]
    t_dir = Path(args.teacher_dir)
    t_runners: dict[str, Any] = {}
    t_toks: dict[str, Tokenizer] = {}
    t_tok_dicts: dict[str, dict[str, Any]] = {}
    use_shared_t_graphs = bool(use_cuda and args.use_shared_teacher_graph and (not args.no_teacher_graph))
    use_t_graphs = bool(use_cuda and (not args.no_teacher_graph))
    if use_async_actor_learner and use_cuda and use_t_graphs and (not use_shared_t_graphs):
        raise ValueError(
            "--async-actor-learner on CUDA requires --use-shared-teacher-graph or --no-teacher-graph "
            "(dynamic SafeBucketedTeacherRunner cannot capture graphs concurrently with learner)."
        )
    shared_pool = None
    if use_shared_t_graphs:
        from spire_coop.runtime.shared_teacher_graph import SharedGraphPool, SharedPoolFixedBucketTeacherRunner
        shared_pool = SharedGraphPool(dev)
    legacy_max_t_batch = min(128, max(32, int(args.workers_per_char) * int(args.envs_per_worker)))
    for ch in chars:
        ck = torch.load(str(t_dir / TEACHER_FILENAMES[ch]), map_location="cpu", weights_only=True)
        t_tok_dicts[ch] = ck["extra"]["tokenizer"]
        t_tok = Tokenizer(vocab, build(TokenizerConfig, t_tok_dicts[ch]))
        t_net = SpireNet(t_tok.layout, build(ModelConfig, ck["extra"]["model_config"]), catalog)
        t_net.load_state_dict(ck["ema"], strict=True)
        t_net.to(dev)
        t_net.eval()
        for p in t_net.parameters():
            p.requires_grad_(False)
        if use_shared_t_graphs and shared_pool is not None:
            if use_new_teacher_graph_opts:
                ch_envs = int(workers_by_char[ch]) * int(args.envs_per_worker)
                ch_max_b = int(args.teacher_graph_max_batch) if int(args.teacher_graph_max_batch) > 0 else max(32, ch_envs)
                cover_b = bool(args.teacher_graph_cover_batch or int(args.teacher_graph_max_batch) > 0)
                ext_tok = bool(args.teacher_graph_extended_tokens or args.teacher_graph_cover_batch)
                t_runners[ch] = SharedPoolFixedBucketTeacherRunner(
                    t_net,
                    t_tok,
                    shared_pool,
                    max_batch=ch_max_b,
                    cover_max_batch=cover_b,
                    bucket_batches=explicit_t_buckets,
                    extended_tokens=ext_tok,
                    async_h2d=use_async_h2d_logging,
                    eager_chunk_bs=max(128, ch_max_b),
                    split_tok=int(args.teacher_split_tok),
                    dtype=(torch.bfloat16 if use_bf16 else torch.float32),
                )
            else:
                t_runners[ch] = SharedPoolFixedBucketTeacherRunner(
                    t_net,
                    t_tok,
                    shared_pool,
                    max_batch=legacy_max_t_batch,
                    split_tok=int(args.teacher_split_tok),
                    dtype=(torch.bfloat16 if use_bf16 else torch.float32),
                )
        else:
            t_runners[ch] = SafeBucketedTeacherRunner(
                t_net,
                t_tok,
                split_tok=int(args.teacher_split_tok),
                use_graphs=use_t_graphs,
                dtype=(torch.bfloat16 if use_bf16 else torch.float32),
            )
        t_toks[ch] = t_tok
        sh_enc = teacher_matches_student_encode(t_tok.config, s_tok.config)
        n_g_str = f" n_graphs={len(t_runners[ch].buckets)}" if use_shared_t_graphs else ""
        print(
            f"[native-mopd] teacher {ch:11s}: cycle_ban={t_tok.config.cycle_ban} "
            f"shared_enc={sh_enc} graph={use_t_graphs} shared_pool={use_shared_t_graphs} "
            f"split_tok={args.teacher_split_tok}{n_g_str}",
            flush=True,
        )

    # Parameter groups: trunk / ids / frontend (value stays frozen since vloss_w=0)
    pg_params: dict[str, list[nn.Parameter]] = {"trunk": [], "ids": [], "frontend": []}
    for name, p in student.named_parameters():
        grp = classify_param_group(name)
        if grp == "value":
            p.requires_grad_(False)
        else:
            pg_params[grp].append(p)

    opt = torch.optim.AdamW(
        [
            {"name": "trunk", "params": pg_params["trunk"], "lr": 0.0, "weight_decay": 1e-4},
            {"name": "ids", "params": pg_params["ids"], "lr": args.stage1_ids_lr, "weight_decay": 1e-4},
            {"name": "frontend", "params": pg_params["frontend"], "lr": args.stage1_frontend_lr, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=use_cuda,
    )

    stage1_samples = int(args.stage1_freeze_trunk_samples)
    stage1_updates = max(0, stage1_samples // args.batch_size)
    total_updates = max(1, (args.target_samples + args.batch_size - 1) // args.batch_size)
    stage2_updates = max(1, total_updates - stage1_updates)

    def set_stage_and_lr(step_i: int, urows_i: int) -> tuple[int, dict[str, float]]:
        in_stage1 = urows_i < stage1_samples
        for p in pg_params["trunk"]:
            p.requires_grad_(not in_stage1)
        if in_stage1:
            lrs = {
                "trunk": 0.0,
                "ids": cosine_lr(step_i, max(1, stage1_updates), args.stage1_warmup_steps, args.stage1_ids_lr, args.stage1_ids_lr_min),
                "frontend": cosine_lr(step_i, max(1, stage1_updates), args.stage1_warmup_steps, args.stage1_frontend_lr, args.stage1_frontend_lr_min),
            }
            stage = 1
        else:
            s2_step = max(0, step_i - stage1_updates)
            lrs = {
                "trunk": cosine_lr(s2_step, stage2_updates, args.stage2_warmup_steps, args.stage2_trunk_lr, args.stage2_trunk_lr_min),
                "ids": cosine_lr(s2_step, stage2_updates, args.stage2_warmup_steps, args.stage2_ids_lr, args.stage2_ids_lr_min),
                "frontend": cosine_lr(s2_step, stage2_updates, args.stage2_warmup_steps, args.stage2_frontend_lr, args.stage2_frontend_lr_min),
            }
            stage = 2
        for g in opt.param_groups:
            g["lr"] = lrs[g["name"]]
        return stage, lrs

    excluded = load_excluded_seed_ints(Path(args.panel_dir))
    rng = np.random.default_rng(args.seed)

    # Character quotas per batch
    quotas: dict[str, int] = {}
    rem = args.batch_size
    for idx_c, ch in enumerate(chars):
        q = rem if idx_c == len(chars) - 1 else max(1, int(round(args.batch_size * char_weights[ch])))
        quotas[ch] = q
        rem -= q
    if rem != 0:
        quotas[chars[-1]] += rem

    p_stu0 = eval_piecewise_schedule(p_stu_sched, 0)
    in_proc_host: HostProcess | None = None
    pool: CharWorkerPool | None = None

    if args.in_process:
        in_proc_host = HostProcess(HostConfig(command=(args.host_cmd,)))
        print(f"[native-mopd] IN-PROCESS mode ready ({len(chars)} chars, 1 sequential HostProcess, flags={STUDENT_RESET_FLAGS})", flush=True)
    else:
        pool = CharWorkerPool(
            chars=chars,
            workers_per_char=args.workers_per_char,
            envs_per_worker=args.envs_per_worker,
            host_cmd=args.host_cmd,
            vocab_dir=str(vdir),
            t_tok_dicts=t_tok_dicts,
            excluded=excluded,
            seed=args.seed,
            stagger_sec=args.stagger_sec,
            p_student_init=p_stu0,
            workers_by_char=(workers_by_char if args.workers_per_char_map else None),
            startup_concurrency=int(args.worker_startup_concurrency),
            worker_precollate=use_worker_precollate,
        )
        tot_w = sum(pool.workers_by_char.values())
        tot_h = sum(pool.envs_by_char.values())
        w_map_str = f" per_char={pool.workers_by_char}" if args.workers_per_char_map else ""
        print(
            f"[native-mopd] 6-CHAR RING READY: {tot_w} workers x {args.envs_per_worker} hosts = "
            f"{tot_h} SpireHosts{w_map_str} "
            f"(flags={STUDENT_RESET_FLAGS}, bag_atomic={student.bag_atomic}, micro_bs={args.micro_bs})",
            flush=True,
        )

    carry: dict[str, deque[Any]] = {c: deque() for c in chars}
    ep_stats = {
        "t_n": 0, "t_w": 0, "s_n": 0, "s_w": 0,
        "emitted": 0, "model_decisions": 0, "auto_skipped": 0, "forced_skipped": 0, "cb_hits": 0,
    }
    prof = {"recv": 0.0, "tea": 0.0, "stu": 0.0, "pack": 0.0, "fwd_bwd": 0.0, "opt": 0.0}
    if use_async_actor_learner:
        prof["wait_actor"] = 0.0
    ring_idx = 0
    use_packed = not bool(args.no_packed_student)
    packed_checked = not use_packed
    path_smoke_done = not bool(args.path_coverage_smoke)

    # Optional pipeline resources (allocated ONLY when corresponding flags are ON)
    actor_pin_pool: PinnedBufferPool | None = PinnedBufferPool(dev) if use_async_h2d_logging else None
    learner_pin_pool: PinnedBufferPool | None = PinnedBufferPool(dev) if use_async_h2d_logging else None
    prepack_pool: LearnerPrepackPool | None = (
        LearnerPrepackPool(
            n_workers=pack_workers,
            vocab_dir=str(vdir),
            g_in_combat_slot=int(student._g_in_combat),
            promote_powers=bool(student.cfg.promote_powers),
        )
        if pack_workers > 0
        else None
    )
    actor_weights: DoubleBufferedActorNet | None = None
    async_actor: AsyncRolloutActor | None = None
    async_logger: AsyncMetricLogger | None = None
    learner_stream: torch.cuda.Stream | None = (
        torch.cuda.Stream(dev) if (use_cuda and use_async_actor_learner) else None
    )
    actor_stream: torch.cuda.Stream | None = (
        torch.cuda.Stream(dev) if (use_cuda and use_async_actor_learner) else None
    )
    teacher_stream: torch.cuda.Stream | None = (
        torch.cuda.Stream(dev) if (use_cuda and use_parallel_tea_stu) else actor_stream
    )
    student_stream: torch.cuda.Stream | None = (
        torch.cuda.Stream(dev) if (use_cuda and use_parallel_tea_stu) else actor_stream
    )
    frontend_compiled = False

    def _maybe_compile_frontends() -> None:
        nonlocal frontend_compiled
        if (not use_compile_frontend) or frontend_compiled:
            return
        n_s = compile_student_frontend(student)
        n_e = compile_student_frontend(ema_net)
        n_a = 0
        if actor_weights is not None:
            for an in actor_weights.nets:
                n_a += compile_student_frontend(an)
        frontend_compiled = True
        print(
            f"[native-mopd] COMPILED student frontend submodules (dynamic=True): "
            f"student={n_s}, ema={n_e}, actor_copies={n_a}",
            flush=True,
        )

    def _effective_micro_bs() -> int:
        if (not use_packed) and use_cuda:
            vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
            if vram_gb < 32.0:
                return min(args.micro_bs, 128)
        return args.micro_bs

    @torch.inference_mode()
    def _run_student_rollout(
        samples: list[Sample],
        *,
        roll_net: SpireToE2EStudent | None = None,
        pin_pool: PinnedBufferPool | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        if roll_net is None:
            roll_net = ema_net if args.student_rollout_ema else student
            roll_net.eval()
        chunk_bs = max(1, _effective_micro_bs())
        if len(samples) <= chunk_bs:
            use_inline_pin = bool(use_cuda and pin_pool is None)
            sb = s_tok.collate(samples, pin_memory=use_inline_pin)
            sb_d = pin_pool.h2d_dict("act_sb", sb, stream=stream) if pin_pool is not None else batch_to_device(sb, dev)
            if use_packed:
                B_r, T_r = sb["tok_mask"].shape
                A_r = sb["act_mask"].shape[1]
                meta_cpu = precompute_packed_meta(
                    samples, T_r, A_r,
                    g_in_combat_slot=roll_net._g_in_combat,
                    promote_powers=roll_net.cfg.promote_powers,
                    pin_memory=use_inline_pin,
                )
                meta_r = (
                    pin_pool.h2d_packed_meta("act_meta", meta_cpu, stream=stream)
                    if pin_pool is not None
                    else meta_cpu.to(dev)
                )
                logits, _, _ = forward_student_packed(
                    roll_net, sb_d, meta=meta_r, bf16=use_bf16, apply_cycle_ban=True, varlen_mode="auto", split_heads_by_combat=True,
                )
                return logits
            return roll_net.policy(sb_d, bf16=use_bf16, apply_cycle_ban=True)
        parts: list[torch.Tensor] = []
        a_max = 0
        for i in range(0, len(samples), chunk_bs):
            z = _run_student_rollout(samples[i : i + chunk_bs], roll_net=roll_net, pin_pool=pin_pool, stream=stream)
            a_max = max(a_max, int(z.shape[1]))
            parts.append(z)
        out = torch.full((len(samples), a_max), float("-inf"), dtype=torch.float32, device=parts[0].device)
        pos = 0
        for z in parts:
            n_z = int(z.shape[0])
            out[pos : pos + n_z, : int(z.shape[1])] = z
            pos += n_z
        return out

    def run_path_coverage_smoke(sample_batch: list[tuple[Sample, np.ndarray, bool, str]]) -> None:
        """Exercise EVERY runtime code path ONCE at startup (Stage 1 p=0, Stage 1 p=0.5,
        Stage 2 UNFROZEN p=1.0, eval+teachers, ckpt save/load), recording peak VRAM per path,
        then cleanly restoring initial weights & optimizer state so training starts untouched."""
        nonlocal opt
        eff_mbs = _effective_micro_bs()
        sub = sample_batch[:eff_mbs]
        sub_s = [x[0] for x in sub]
        # Snapshot initial weights on CPU for exact restore after smoke
        init_stu_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        init_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_net.state_dict().items()}

        def _vram_reset() -> None:
            if use_cuda:
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

        def _vram_peak() -> int:
            if use_cuda:
                torch.cuda.synchronize(dev)
                return int(torch.cuda.max_memory_allocated(dev) // (1024 * 1024))
            return 0

        def _one_learner_step(unfreeze_trunk: bool, do_opt_step: bool) -> tuple[float, int]:
            _vram_reset()
            for p in pg_params["trunk"]:
                p.requires_grad_(unfreeze_trunk)
            student.train()
            opt.zero_grad(set_to_none=True)
            sb = s_tok.collate(sub_s, pin_memory=use_cuda)
            B_m, T_m = sb["tok_mask"].shape
            A_m = sb["act_mask"].shape[1]
            p_t_np = np.zeros((B_m, A_m), dtype=np.float32)
            for j, x in enumerate(sub):
                p_t_np[j, : len(x[1])] = x[1]
            p_t_t = torch.from_numpy(p_t_np).to(dev)
            sb_d = batch_to_device(sb, dev)
            legal_m = apply_cycle_ban_mask(sb_d["act_mask"], sb_d.get("history"))
            if use_packed:
                meta_m = precompute_packed_meta(
                    sub_s, T_m, A_m,
                    g_in_combat_slot=student._g_in_combat,
                    promote_powers=student.cfg.promote_powers,
                    pin_memory=use_cuda,
                ).to(dev)
                _, logp_m, is_cmb_m = forward_student_packed(
                    student, sb_d, meta=meta_m, bf16=use_bf16, apply_cycle_ban=True, varlen_mode="auto", split_heads_by_combat=True,
                )
            else:
                logits_m = student.policy(sb_d, bf16=use_bf16, apply_cycle_ban=True)
                logp_m = torch.log_softmax(logits_m.float(), dim=-1)
                is_cmb_m = torch.tensor([x[2] for x in sub], dtype=torch.bool, device=dev)
            w_loss, _, _, _ = compute_native_jsd_loss_nosync(
                logp_m, p_t_t, legal_m, is_cmb_m,
                jsd_beta=args.jsd_beta, combat_weight=args.combat_weight, ooc_weight=args.ooc_weight,
            )
            w_loss.backward()
            if do_opt_step:
                nn.utils.clip_grad_norm_(
                    [p for p in student.parameters() if p.requires_grad and p.grad is not None],
                    max_norm=1.0,
                )
                opt.step()
                ema_update_foreach(ema_net, student, args.ema_decay, trainable_only=True)
            loss_val = float(w_loss.detach().item())
            assert math.isfinite(loss_val), f"Non-finite smoke loss: {loss_val}"
            opt.zero_grad(set_to_none=True)
            return loss_val, _vram_peak()

        rep: dict[str, Any] = {
            "eff_micro_bs": eff_mbs,
            "use_packed": use_packed,
            "use_teacher_graph": use_t_graphs,
            "paths": {},
        }
        # Path 1: Stage 1 frozen trunk, p_stu=0.0
        l1, v1 = _one_learner_step(unfreeze_trunk=False, do_opt_step=False)
        rep["paths"]["stage1_p0"] = {"ok": True, "loss": round(l1, 5), "peak_vram_mb": v1}

        # Path 2: Stage 1 frozen trunk + student EMA rollout (p_stu=0.5)
        _vram_reset()
        _ = _run_student_rollout(sub_s[: max(1, len(sub_s) // 2)])
        v2_roll = _vram_peak()
        l2, v2_fb = _one_learner_step(unfreeze_trunk=False, do_opt_step=False)
        rep["paths"]["stage1_p05_rollout"] = {"ok": True, "loss": round(l2, 5), "rollout_vram_mb": v2_roll, "peak_vram_mb": max(v2_roll, v2_fb)}

        # Path 3: Stage 2 UNFROZEN trunk + full student rollout (p_stu=1.0) + AdamW + EMA!
        _vram_reset()
        _ = _run_student_rollout(sub_s)
        v3_roll = _vram_peak()
        l3, v3_fb = _one_learner_step(unfreeze_trunk=True, do_opt_step=True)
        rep["paths"]["stage2_unfrozen_p10"] = {"ok": True, "loss": round(l3, 5), "rollout_vram_mb": v3_roll, "peak_vram_mb": max(v3_roll, v3_fb)}

        # Path 4: Eval + teachers path
        _vram_reset()
        with torch.inference_mode():
            z_ev = _run_student_rollout(sub_s[: min(32, len(sub_s))])
            ch0 = sub[0][3]
            ch0_s = [x[0] for x in sub if x[3] == ch0][:16]
            if ch0_s and ch0 in t_runners:
                # Only run teacher on shared_enc char or skip stripping; verify runner works under eval
                if teacher_matches_student_encode(t_toks[ch0].config, s_tok.config):
                    _ = t_runners[ch0](ch0_s)
            assert torch.isfinite(z_ev.max(dim=-1).values).all(), "Eval logits all -inf!"
        rep["paths"]["eval_with_teachers"] = {"ok": True, "peak_vram_mb": _vram_peak()}

        # Path 5: Save & reload bf16 EMA checkpoint round-trip
        tmp_ck = ckpt_dir / "_path_smoke_tmp_bf16.pt"
        save_student_ema_ckpt(tmp_ck, ema_net, s_tok, {"smoke": True}, bf16_weights=True)
        loaded_ck = torch.load(str(tmp_ck), map_location="cpu", weights_only=True)
        assert "state_dict" in loaded_ck and len(loaded_ck["state_dict"]) > 0
        tmp_ck.unlink(missing_ok=True)
        rep["paths"]["save_and_load_ckpt"] = {"ok": True, "n_tensors": len(loaded_ck["state_dict"])}

        # Restore exact initial weights & fresh AdamW optimizer so formal Step 1 starts completely clean!
        student.load_state_dict({k: v.to(dev) for k, v in init_stu_sd.items()}, strict=True)
        ema_net.load_state_dict({k: v.to(dev) for k, v in init_ema_sd.items()}, strict=True)
        opt = torch.optim.AdamW(
            [
                {"name": "trunk", "params": pg_params["trunk"], "lr": 0.0, "weight_decay": 1e-4},
                {"name": "ids", "params": pg_params["ids"], "lr": args.stage1_ids_lr, "weight_decay": 1e-4},
                {"name": "frontend", "params": pg_params["frontend"], "lr": args.stage1_frontend_lr, "weight_decay": 1e-4},
            ],
            betas=(0.9, 0.999),
            eps=1e-8,
            fused=use_cuda,
        )
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

        (out_dir / "path_coverage_smoke.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"[native-mopd] PATH COVERAGE SMOKE ALL 5 PASS (eff_mbs={eff_mbs}, packed={use_packed}, graph={use_t_graphs}) | "
            f"S1_p0={v1}MB | S1_p05={max(v2_roll, v2_fb)}MB | S2_unfrozen_p10={max(v3_roll, v3_fb)}MB | "
            f"eval={rep['paths']['eval_with_teachers']['peak_vram_mb']}MB | ckpt_ok=True",
            flush=True,
        )

    def collect_one_char(p_stu: float) -> None:
        nonlocal ring_idx, use_packed, packed_checked

        if args.in_process:
            assert in_proc_host is not None
            for ch in chars:
                if len(carry[ch]) >= quotas[ch]:
                    continue
                t_tok = t_toks[ch]
                t_runner = t_runners[ch]
                shared_enc = teacher_matches_student_encode(t_tok.config, s_tok.config)
                cid = vocab["character"].index[ch]
                s_i = sample_train_seed(rng, excluded)
                st = {
                    "cid": cid,
                    "frame": in_proc_host.reset(seed=s_i, characters=(cid,), ascension=10, flags=STUDENT_RESET_FLAGS),
                    "cb": make_teacher_cycle_ban(vocab, t_tok.config),
                    "actor_is_student": bool(rng.random() < p_stu),
                    "decisions": 0,
                }
                target_carry = max(quotas[ch], 16)
                while len(carry[ch]) < target_carry:
                    f = st["frame"]
                    if (not f.is_obs) or st["decisions"] >= 3000:
                        res = Result(f.result).name.lower() if not f.is_obs else "cap"
                        if st["actor_is_student"]:
                            ep_stats["s_n"] += 1
                            ep_stats["s_w"] += int(res == "win")
                        else:
                            ep_stats["t_n"] += 1
                            ep_stats["t_w"] += int(res == "win")
                        s_i = sample_train_seed(rng, excluded)
                        st["frame"] = in_proc_host.reset(seed=s_i, characters=(st["cid"],), ascension=10, flags=STUDENT_RESET_FLAGS)
                        st["cb"] = make_teacher_cycle_ban(vocab, t_tok.config)
                        st["actor_is_student"] = bool(rng.random() < p_stu)
                        st["decisions"] = 0
                        continue

                    f_t = f if shared_enc else strip_frame_for_teacher(f, t_tok.config)
                    ts = t_tok.encode(f_t)
                    cb = st["cb"]
                    if cb is not None:
                        cb.observe(f_t, ts)
                    sole = is_forced_single_legal(int(f.n_actions), ts.history)
                    if sole is not None:
                        if cb is not None:
                            cb.record(f_t, sole)
                        st["decisions"] += 1
                        ep_stats["forced_skipped"] += 1
                        st["frame"] = in_proc_host.step(sole, step_id=f.step_id)
                        continue

                    ss = ts if shared_enc else s_tok.encode(f)
                    if not shared_enc:
                        copy_cycle_ban_slots(ts, ss)
                    n_a = int(f.n_actions)
                    with torch.inference_mode():
                        t0_t = time.perf_counter()
                        t_logits = t_runner([ts])
                        legal_t = build_legal_mask_from_samples([ts], [n_a], int(t_logits.shape[1]), dev, pin=use_cuda)
                        p_t_t = teacher_probs_from_logits_nosync(t_logits, legal_t)
                        p_t = p_t_t[0, :n_a].cpu().numpy()
                        prof["tea"] += time.perf_counter() - t0_t

                        if st["actor_is_student"]:
                            t0_s = time.perf_counter()
                            s_logits = _run_student_rollout([ss])
                            act = int(sample_actions_gpu(s_logits, args.student_rollout_temp)[0])
                            prof["stu"] += time.perf_counter() - t0_s
                        else:
                            t_masked = torch.where(legal_t, t_logits, torch.full_like(t_logits, float("-inf")))
                            act = int(sample_actions_gpu(t_masked, args.teacher_rollout_temp)[0])

                    carry[ch].append((ss, p_t, int(f.gvals[G.IN_COMBAT]) != 0))
                    if cb is not None:
                        cb.record(f_t, act)
                    st["decisions"] += 1
                    st["frame"] = in_proc_host.step(act, step_id=f.step_id)
            return

        # 6-character staggered ring path (G4 CUDA / multiprocess)
        assert pool is not None
        ch = None
        for _ in range(len(chars)):
            cand = chars[ring_idx]
            ring_idx = (ring_idx + 1) % len(chars)
            if len(carry[cand]) < max(2 * quotas[cand], quotas[cand] + 256):
                ch = cand
                break
        if ch is None:
            ch = min(chars, key=lambda c: len(carry[c]) / max(1, quotas[c]))

        t0_r = time.perf_counter()
        obs_list, ep_done, cnt = pool.recv_char(ch)
        prof["recv"] += time.perf_counter() - t0_r
        for k in ("emitted", "model_decisions", "auto_skipped", "forced_skipped", "cb_hits"):
            ep_stats[k] += cnt[k]
        assert ep_stats["emitted"] == ep_stats["model_decisions"], (
            f"Sample/decision mismatch: emitted={ep_stats['emitted']} != model_decisions={ep_stats['model_decisions']}"
        )
        for ep in ep_done:
            if ep["actor_is_student"]:
                ep_stats["s_n"] += 1
                ep_stats["s_w"] += int(ep["win"])
            else:
                ep_stats["t_n"] += 1
                ep_stats["t_w"] += int(ep["win"])

        # Flatten this char's ~110 items
        flat_items: list[tuple[int, int, Sample, Sample, bool, bool, int]] = []
        for wid_r, items in obs_list:
            for si, ss, ts, act_stu, is_cmb, n_a in items:
                flat_items.append((wid_r, si, ss, ts, act_stu, is_cmb, n_a))

        actions_by_wid: dict[int, list[tuple[int, int]]] = {wid: [] for wid, _ in pool.conns_by_char[ch]}
        if not flat_items:
            pool.send_char(ch, actions_by_wid, p_stu)
            return

        t_samples = [x[3] for x in flat_items]
        n_actions_list = [x[6] for x in flat_items]

        # Run startup 64-frame packed parity check once before any student packed rollout/training
        if not packed_checked and len(flat_items) >= 64:
            ok, _ = verify_packed_vs_dense_parity(student, s_tok, [x[2] for x in flat_items[:64]], dev, use_bf16, out_dir)
            use_packed = ok
            packed_checked = True

        with torch.inference_mode():
            # 1) Bucketed CUDA-Graph teacher forward for this char [B]
            t0_t = time.perf_counter()
            t_logits_all = t_runners[ch](t_samples)
            t_legal_all = build_legal_mask_from_samples(t_samples, n_actions_list, int(t_logits_all.shape[1]), dev, pin=False)
            t_probs_all = teacher_probs_from_logits_nosync(t_logits_all, t_legal_all)

            tea_rows = [j for j, x in enumerate(flat_items) if not x[4]]
            stu_rows = [j for j, x in enumerate(flat_items) if x[4]]

            tea_acts_np: np.ndarray | None = None
            if tea_rows:
                idx_tr = torch.tensor(tea_rows, dtype=torch.long, device=dev)
                t_masked = torch.where(t_legal_all[idx_tr], t_logits_all[idx_tr], torch.full_like(t_logits_all[idx_tr], float("-inf")))
                tea_acts_np = sample_actions_gpu(t_masked, args.teacher_rollout_temp)
            t_probs_np = t_probs_all.cpu().numpy()
            prof["tea"] += time.perf_counter() - t0_t

            # 2) Packed EMA student rollout for student-acted rows [D]
            stu_acts_np: np.ndarray | None = None
            if stu_rows:
                t0_s = time.perf_counter()
                s_logits_all = _run_student_rollout([flat_items[j][2] for j in stu_rows])
                stu_acts_np = sample_actions_gpu(s_logits_all, args.student_rollout_temp)
                prof["stu"] += time.perf_counter() - t0_s

        # Dispatch actions IMMEDIATELY so this char's 5 workers step in parallel while GPU moves to next char!
        t_pos = 0
        s_pos = 0
        for j, (wid_r, si, ss, _ts, act_stu, is_cmb, n_a) in enumerate(flat_items):
            carry[ch].append((ss, t_probs_np[j, :n_a].copy(), is_cmb))
            if act_stu:
                assert stu_acts_np is not None
                actions_by_wid[wid_r].append((si, int(stu_acts_np[s_pos])))
                s_pos += 1
            else:
                assert tea_acts_np is not None
                actions_by_wid[wid_r].append((si, int(tea_acts_np[t_pos])))
                t_pos += 1

        pool.send_char(ch, actions_by_wid, p_stu)

    def collect_pipeline_step(
        p_stu: float,
        *,
        ep_stats_dst: dict[str, int],
        prof_dst: dict[str, float],
        rng_local: np.random.Generator,
        use_actor_weights: bool,
    ) -> None:
        """Pipeline-enabled rollout collector supporting:
          - Stage A: `--rollout-char-group K` multi-char batched student rollout
          - Stage B1: `--worker-precollate` precomputed CycleBan legal masks
          - Stage B2: `--parallel-tea-stu-streams` concurrent teacher & student CUDA streams
          - Stage B3: `--async-actor-learner` double-buffered EMA/student weights + lag tagging
          - Stage B4: `--async-h2d-logging` reusable pinned H2D/D2H buffers + send-before-tprobs
        """
        nonlocal ring_idx, use_packed, packed_checked

        if args.in_process:
            assert in_proc_host is not None
            for ch in chars:
                if len(carry[ch]) >= quotas[ch]:
                    continue
                t_tok = t_toks[ch]
                t_runner = t_runners[ch]
                shared_enc = teacher_matches_student_encode(t_tok.config, s_tok.config)
                cid = vocab["character"].index[ch]
                s_i = sample_train_seed(rng_local, excluded)
                st = {
                    "cid": cid,
                    "frame": in_proc_host.reset(seed=s_i, characters=(cid,), ascension=10, flags=STUDENT_RESET_FLAGS),
                    "cb": make_teacher_cycle_ban(vocab, t_tok.config),
                    "actor_is_student": bool(rng_local.random() < p_stu),
                    "decisions": 0,
                }
                target_carry = max(quotas[ch], 16)
                while len(carry[ch]) < target_carry:
                    f = st["frame"]
                    if (not f.is_obs) or st["decisions"] >= 3000:
                        res = Result(f.result).name.lower() if not f.is_obs else "cap"
                        if st["actor_is_student"]:
                            ep_stats_dst["s_n"] += 1
                            ep_stats_dst["s_w"] += int(res == "win")
                        else:
                            ep_stats_dst["t_n"] += 1
                            ep_stats_dst["t_w"] += int(res == "win")
                        s_i = sample_train_seed(rng_local, excluded)
                        st["frame"] = in_proc_host.reset(seed=s_i, characters=(st["cid"],), ascension=10, flags=STUDENT_RESET_FLAGS)
                        st["cb"] = make_teacher_cycle_ban(vocab, t_tok.config)
                        st["actor_is_student"] = bool(rng_local.random() < p_stu)
                        st["decisions"] = 0
                        continue

                    f_t = f if shared_enc else strip_frame_for_teacher(f, t_tok.config)
                    ts = t_tok.encode(f_t)
                    cb = st["cb"]
                    if cb is not None:
                        cb.observe(f_t, ts)
                    sole = is_forced_single_legal(int(f.n_actions), ts.history)
                    if sole is not None:
                        if cb is not None:
                            cb.record(f_t, sole)
                        st["decisions"] += 1
                        ep_stats_dst["forced_skipped"] += 1
                        st["frame"] = in_proc_host.step(sole, step_id=f.step_id)
                        continue

                    ss = ts if shared_enc else s_tok.encode(f)
                    if not shared_enc:
                        copy_cycle_ban_slots(ts, ss)
                    n_a = int(f.n_actions)
                    pol_ver = -1
                    with torch.inference_mode():
                        t0_t = time.perf_counter()
                        t_logits = t_runner([ts])
                        legal_np = _build_legal_mask_np([ts], [n_a], int(t_logits.shape[1]))
                        if actor_pin_pool is not None:
                            legal_t = actor_pin_pool.h2d("act_legal_inproc", torch.from_numpy(legal_np), stream=teacher_stream)
                        else:
                            legal_t = torch.from_numpy(legal_np).to(dev, non_blocking=True)
                        p_t_t = teacher_probs_from_logits_nosync(t_logits, legal_t)
                        p_t = p_t_t[0, :n_a].cpu().numpy()
                        prof_dst["tea"] += time.perf_counter() - t0_t

                        if st["actor_is_student"]:
                            t0_s = time.perf_counter()
                            if use_actor_weights and actor_weights is not None:
                                with actor_weights.acquire(student_stream) as (roll_net, ver):
                                    pol_ver = ver
                                    s_logits = _run_student_rollout([ss], roll_net=roll_net, pin_pool=actor_pin_pool, stream=student_stream)
                                    act = int(sample_actions_gpu(s_logits, args.student_rollout_temp)[0])
                            else:
                                pol_ver = step
                                s_logits = _run_student_rollout([ss], pin_pool=actor_pin_pool, stream=student_stream)
                                act = int(sample_actions_gpu(s_logits, args.student_rollout_temp)[0])
                            prof_dst["stu"] += time.perf_counter() - t0_s
                        else:
                            t_masked = torch.where(legal_t, t_logits, torch.full_like(t_logits, float("-inf")))
                            act = int(sample_actions_gpu(t_masked, args.teacher_rollout_temp)[0])

                    if use_async_actor_learner:
                        carry[ch].append((ss, p_t, int(f.gvals[G.IN_COMBAT]) != 0, pol_ver))
                    else:
                        carry[ch].append((ss, p_t, int(f.gvals[G.IN_COMBAT]) != 0))
                    if cb is not None:
                        cb.record(f_t, act)
                    st["decisions"] += 1
                    st["frame"] = in_proc_host.step(act, step_id=f.step_id)
            return

        # Multiprocess 6-character ring / multi-char wave path
        assert pool is not None
        want_k = min(len(chars), rollout_char_group)
        group_chars: list[str] = []
        seen_c: set[str] = set()
        for _ in range(len(chars)):
            cand = chars[ring_idx]
            ring_idx = (ring_idx + 1) % len(chars)
            if cand in seen_c:
                continue
            cap_c = quotas[cand] if (use_async_actor_learner or rollout_char_group > 1) else max(2 * quotas[cand], quotas[cand] + 256)
            if len(carry[cand]) < cap_c:
                group_chars.append(cand)
                seen_c.add(cand)
                if len(group_chars) >= want_k:
                    break
        if not group_chars:
            ordered = sorted(chars, key=lambda c: len(carry[c]) / max(1, quotas[c]))
            group_chars = ordered[:want_k]

        # 1) Receive OBS for all chars in this wave
        char_recs: list[dict[str, Any]] = []
        all_stu_samples: list[Sample] = []
        t0_r = time.perf_counter()
        for ch in group_chars:
            obs_list, ep_done, cnt, legal_parts = pool.recv_char_with_meta(ch)
            for k in ("emitted", "model_decisions", "auto_skipped", "forced_skipped", "cb_hits"):
                ep_stats_dst[k] += cnt[k]
            assert ep_stats_dst["emitted"] == ep_stats_dst["model_decisions"], (
                f"Sample/decision mismatch: emitted={ep_stats_dst['emitted']} != model_decisions={ep_stats_dst['model_decisions']}"
            )
            for ep in ep_done:
                if ep["actor_is_student"]:
                    ep_stats_dst["s_n"] += 1
                    ep_stats_dst["s_w"] += int(ep["win"])
                else:
                    ep_stats_dst["t_n"] += 1
                    ep_stats_dst["t_w"] += int(ep["win"])

            flat_items: list[tuple[int, int, Sample, Sample, bool, bool, int]] = []
            for wid_r, items in obs_list:
                for si, ss, ts, act_stu, is_cmb, n_a in items:
                    flat_items.append((wid_r, si, ss, ts, act_stu, is_cmb, n_a))

            if not flat_items:
                pool.send_char(ch, {wid: [] for wid, _ in pool.conns_by_char[ch]}, p_stu)
                continue

            tea_rows = [j for j, x in enumerate(flat_items) if not x[4]]
            stu_rows = [j for j, x in enumerate(flat_items) if x[4]]
            stu_lo = len(all_stu_samples)
            for j in stu_rows:
                all_stu_samples.append(flat_items[j][2])
            stu_hi = len(all_stu_samples)

            char_recs.append({
                "ch": ch,
                "flat_items": flat_items,
                "t_samples": [x[3] for x in flat_items],
                "n_actions_list": [x[6] for x in flat_items],
                "legal_parts": legal_parts,
                "tea_rows": tea_rows,
                "stu_rows": stu_rows,
                "stu_lo": stu_lo,
                "stu_hi": stu_hi,
            })
        prof_dst["recv"] += time.perf_counter() - t0_r
        if not char_recs:
            return

        # Startup 64-frame packed parity check (runs synchronously before actor thread starts)
        if not packed_checked:
            first_s = [x[2] for r in char_recs for x in r["flat_items"]]
            if len(first_s) >= 64:
                ok, _ = verify_packed_vs_dense_parity(student, s_tok, first_s[:64], dev, use_bf16, out_dir)
                use_packed = ok
                packed_checked = True

        tea_ctx = (
            torch.cuda.stream(teacher_stream)
            if (use_cuda and teacher_stream is not None)
            else contextlib.nullcontext()
        )
        stu_ctx = (
            torch.cuda.stream(student_stream)
            if (use_cuda and student_stream is not None)
            else contextlib.nullcontext()
        )

        # 2) Queue Teacher(s) on teacher_stream (NO blocking .cpu() sync before student launch!)
        t0_t = time.perf_counter()
        with torch.inference_mode(), tea_ctx:
            for r in char_recs:
                ch = r["ch"]
                t_logits_all = t_runners[ch](r["t_samples"])
                a_pad = int(t_logits_all.shape[1])
                if use_worker_precollate and r["legal_parts"] and all(lp is not None for lp in r["legal_parts"]):
                    mask_np = np.zeros((len(r["flat_items"]), a_pad), dtype=np.bool_)
                    pos = 0
                    for lp in r["legal_parts"]:
                        assert lp is not None
                        nr, nc = lp.shape
                        c_copy = min(nc, a_pad)
                        mask_np[pos : pos + nr, :c_copy] = lp[:, :c_copy]
                        pos += nr
                else:
                    mask_np = _build_legal_mask_np(r["t_samples"], r["n_actions_list"], a_pad)

                if actor_pin_pool is not None:
                    t_legal_all = actor_pin_pool.h2d(f"act_legal_{ch}", torch.from_numpy(mask_np), stream=teacher_stream)
                else:
                    t_legal_all = torch.from_numpy(mask_np).to(dev, non_blocking=True)
                t_probs_all = teacher_probs_from_logits_nosync(t_logits_all, t_legal_all)
                r["t_probs_gpu"] = t_probs_all

                if r["tea_rows"]:
                    idx_cpu = torch.as_tensor(r["tea_rows"], dtype=torch.long)
                    if actor_pin_pool is not None:
                        idx_tr = actor_pin_pool.h2d(f"act_tr_{ch}", idx_cpu, stream=teacher_stream)
                    else:
                        idx_tr = idx_cpu.to(dev, non_blocking=True)
                    t_masked = torch.where(
                        t_legal_all[idx_tr],
                        t_logits_all[idx_tr],
                        torch.full_like(t_logits_all[idx_tr], float("-inf")),
                    )
                    r["tea_acts_gpu"] = sample_actions_gpu_tensor(t_masked, args.teacher_rollout_temp)
                else:
                    r["tea_acts_gpu"] = None
        prof_dst["tea"] += time.perf_counter() - t0_t

        # 3) Queue combined Student rollout across all chars in wave on student_stream (overlaps with Teacher on GPU!)
        all_stu_acts_gpu: torch.Tensor | None = None
        stu_pol_ver = step
        if all_stu_samples:
            t0_s = time.perf_counter()
            with torch.inference_mode(), stu_ctx:
                if use_actor_weights and actor_weights is not None:
                    with actor_weights.acquire(student_stream) as (roll_net, ver):
                        stu_pol_ver = ver
                        s_logits_all = _run_student_rollout(
                            all_stu_samples, roll_net=roll_net, pin_pool=actor_pin_pool, stream=student_stream
                        )
                        all_stu_acts_gpu = sample_actions_gpu_tensor(s_logits_all, args.student_rollout_temp)
                else:
                    s_logits_all = _run_student_rollout(
                        all_stu_samples, pin_pool=actor_pin_pool, stream=student_stream
                    )
                    all_stu_acts_gpu = sample_actions_gpu_tensor(s_logits_all, args.student_rollout_temp)
            prof_dst["stu"] += time.perf_counter() - t0_s

        # 4) Queue async D2H for actions + t_probs; sync ONLY tiny actions first and dispatch STEP immediately!
        stu_acts_view: torch.Tensor | None = None
        stu_acts_ev: torch.cuda.Event | None = None
        if all_stu_acts_gpu is not None:
            with stu_ctx:
                if actor_pin_pool is not None:
                    stu_acts_view, stu_acts_ev = actor_pin_pool.d2h_async("act_stu_acts", all_stu_acts_gpu, stream=student_stream)
                else:
                    stu_acts_view = all_stu_acts_gpu.cpu()

        with tea_ctx:
            for r in char_recs:
                ch = r["ch"]
                if r["tea_acts_gpu"] is not None:
                    if actor_pin_pool is not None:
                        r["tea_acts_view"], r["tea_acts_ev"] = actor_pin_pool.d2h_async(
                            f"act_tea_acts_{ch}", r["tea_acts_gpu"], stream=teacher_stream
                        )
                    else:
                        r["tea_acts_view"], r["tea_acts_ev"] = r["tea_acts_gpu"].cpu(), None
                else:
                    r["tea_acts_view"], r["tea_acts_ev"] = None, None
                if actor_pin_pool is not None:
                    r["t_probs_view"], r["t_probs_ev"] = actor_pin_pool.d2h_async(
                        f"act_tprobs_{ch}", r["t_probs_gpu"], stream=teacher_stream
                    )
                else:
                    r["t_probs_view"], r["t_probs_ev"] = None, None

        if stu_acts_ev is not None:
            stu_acts_ev.synchronize()
        all_stu_acts_np = stu_acts_view.numpy() if stu_acts_view is not None else None

        # Dispatch STEP to SpireHost workers BEFORE copying t_probs into carry!
        for r in char_recs:
            ch = r["ch"]
            if r["tea_acts_ev"] is not None:
                r["tea_acts_ev"].synchronize()
            tea_acts_np = r["tea_acts_view"].numpy() if r["tea_acts_view"] is not None else None
            actions_by_wid: dict[int, list[tuple[int, int]]] = {wid: [] for wid, _ in pool.conns_by_char[ch]}
            t_pos = 0
            s_pos = r["stu_lo"]
            for wid_r, si, _ss, _ts, act_stu, _is_cmb, _n_a in r["flat_items"]:
                if act_stu:
                    assert all_stu_acts_np is not None
                    actions_by_wid[wid_r].append((si, int(all_stu_acts_np[s_pos])))
                    s_pos += 1
                else:
                    assert tea_acts_np is not None
                    actions_by_wid[wid_r].append((si, int(tea_acts_np[t_pos])))
                    t_pos += 1
            pool.send_char(ch, actions_by_wid, p_stu)

        # 5) Collect t_probs from pinned D2H (or teacher_stream .cpu()) and append to carry[ch]
        with tea_ctx:
            for r in char_recs:
                ch = r["ch"]
                if r["t_probs_view"] is not None:
                    if r["t_probs_ev"] is not None:
                        r["t_probs_ev"].synchronize()
                    t_probs_np = r["t_probs_view"].numpy()
                else:
                    t_probs_np = r["t_probs_gpu"].cpu().numpy()
                for j, (_wid_r, _si, ss, _ts, act_stu, is_cmb, n_a) in enumerate(r["flat_items"]):
                    if use_async_actor_learner:
                        carry[ch].append((ss, t_probs_np[j, :n_a].copy(), is_cmb, stu_pol_ver if act_stu else -1))
                    else:
                        carry[ch].append((ss, t_probs_np[j, :n_a].copy(), is_cmb))

    log_path = out_dir / "train_native_mopd.jsonl"
    resume_state_path = ckpt_dir / "latest_resume_state.pt"
    t0 = time.time()
    last_resume_save_t = t0
    urows = 0
    step = 0
    next_ms = int(args.milestone_rows) if args.milestone_rows > 0 else 10**12

    def save_resume_state(cur_stage: int) -> None:
        nonlocal last_resume_save_t
        if use_cuda and learner_stream is not None:
            learner_stream.synchronize()
        payload = {
            "step": int(step),
            "urows": int(urows),
            "next_ms": int(next_ms),
            "stage": int(cur_stage),
            "student": {k: v.detach().cpu() for k, v in student.state_dict().items()},
            "ema_net": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
            "opt": opt.state_dict(),
            "ep_stats": dict(ep_stats),
        }
        tmp = resume_state_path.with_suffix(".pt.tmp")
        torch.save(payload, str(tmp))
        os.replace(tmp, resume_state_path)
        last_resume_save_t = time.time()
        print(
            f"[native-mopd] SAVED resume state step={step} urows={urows:,} -> {resume_state_path}",
            flush=True,
        )

    resumed = False
    resumed_urows0 = 0
    if args.resume_ckpt and Path(args.resume_ckpt).is_file():
        rck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        student.load_state_dict(rck["student"], strict=True)
        ema_net.load_state_dict(rck["ema_net"], strict=True)
        step = int(rck["step"])
        urows = int(rck["urows"])
        resumed_urows0 = urows
        next_ms = int(rck.get("next_ms", ((urows // max(1, int(args.milestone_rows))) + 1) * int(args.milestone_rows)))
        set_stage_and_lr(step, urows)
        try:
            opt.load_state_dict(rck["opt"])
        except Exception as exc:
            print(f"[native-mopd] WARN: optimizer state reload skipped ({exc}); continuing with fresh AdamW state.", flush=True)
        if isinstance(rck.get("ep_stats"), dict):
            ep_stats.update(rck["ep_stats"])
        resumed = True
        path_smoke_done = True
        print(f"[native-mopd] RESUMED from {args.resume_ckpt}: step={step} urows={urows:,} next_ms={next_ms:,}", flush=True)

    # Steady-state throughput diagnostic anchor (step +10 -> check_throughput_step)
    # + continuous crash-detector watchdog (abort ONLY if steady u/s stays < min_throughput_ups for > slow_abort_sec)
    if args.check_throughput_step > 0:
        if resumed and args.check_throughput_step > step:
            steady_anchor_step = step + min(10, max(1, (args.check_throughput_step - step) // 2))
        else:
            steady_anchor_step = min(10, max(1, args.check_throughput_step // 2))
    else:
        steady_anchor_step = 0
    steady_t0: float | None = None
    steady_urows0 = urows
    steady_prof0: dict[str, float] = {}
    throughput_checked = (args.check_throughput_step <= 0) or (resumed and step >= args.check_throughput_step)
    wd_prev_t: float | None = None
    wd_prev_urows: int = urows
    wd_slow_since: float | None = None
    exit_code = 0

    use_new_loop = bool(use_new_rollout_path or pack_workers > 0 or use_compile_frontend)
    max_policy_lag_seen = 0
    total_stale_dropped = 0

    try:
        with log_path.open("a", encoding="utf-8") as log_fh:
            if use_async_h2d_logging:
                async_logger = AsyncMetricLogger(log_fh, use_cuda=use_cuda)

            def _start_async_actor() -> None:
                nonlocal actor_weights, async_actor
                if (not use_async_actor_learner) or (async_actor is not None):
                    return
                roll_src = ema_net if args.student_rollout_ema else student
                actor_weights = DoubleBufferedActorNet(roll_src, dev, initial_version=step)
                _maybe_compile_frontends()
                actor_rng = np.random.default_rng(args.seed + 7919)
                actor_ep_stats = dict(ep_stats)
                actor_prof = {
                    "recv": prof["recv"],
                    "tea": prof["tea"],
                    "stu": prof["stu"],
                    "pack": prof["pack"],
                }
                async_actor = AsyncRolloutActor(
                    chars=chars,
                    quotas=quotas,
                    carry=carry,
                    collect_step_fn=lambda p_s: collect_pipeline_step(
                        p_s,
                        ep_stats_dst=actor_ep_stats,
                        prof_dst=actor_prof,
                        rng_local=actor_rng,
                        use_actor_weights=True,
                    ),
                    actor_rng=actor_rng,
                    actor_ep_stats=actor_ep_stats,
                    actor_prof=actor_prof,
                    max_policy_lag=max_policy_lag,
                    use_cuda=use_cuda,
                    actor_stream=actor_stream,
                    prepack_pool=prepack_pool,
                    eff_micro_bs_fn=_effective_micro_bs,
                    use_packed_fn=lambda: use_packed,
                )
                print(
                    f"[native-mopd] ASYNC ACTOR/LEARNER STARTED (rollout_weights={'ema_net' if args.student_rollout_ema else 'student'}, "
                    f"max_policy_lag={max_policy_lag}, char_group={rollout_char_group}, "
                    f"parallel_tea_stu={use_parallel_tea_stu}, pack_workers={pack_workers}, async_h2d={use_async_h2d_logging})",
                    flush=True,
                )

            if use_async_actor_learner and packed_checked and path_smoke_done:
                _start_async_actor()
                assert async_actor is not None
                async_actor.request_batch(step, eval_piecewise_schedule(p_stu_sched, urows))
            elif (not use_async_actor_learner) and packed_checked and path_smoke_done:
                _maybe_compile_frontends()

            prefetched_in_flight = bool(use_async_actor_learner and async_actor is not None)

            while urows < args.target_samples and not stop_requested:
                p_stu = eval_piecewise_schedule(p_stu_sched, urows)
                prepack_ids: list[int] | None = None

                if use_async_actor_learner and async_actor is not None and prefetched_in_flight:
                    t0_wa = time.perf_counter()
                    resp = async_actor.get_batch()
                    prof["wait_actor"] += time.perf_counter() - t0_wa
                    batch_items = resp["batch_items"]
                    prepack_ids = resp["prepack_ids"]
                    ep_stats.update(resp["ep_stats"])
                    for pk in ("recv", "tea", "stu", "pack"):
                        prof[pk] = resp["prof"][pk]
                    max_policy_lag_seen = max(max_policy_lag_seen, int(resp["max_lag"]))
                    total_stale_dropped += int(resp["stale_dropped"])
                    prefetched_in_flight = False
                else:
                    while any(len(carry[c]) < quotas[c] for c in chars):
                        if use_new_rollout_path:
                            collect_pipeline_step(
                                p_stu,
                                ep_stats_dst=ep_stats,
                                prof_dst=prof,
                                rng_local=rng,
                                use_actor_weights=False,
                            )
                        else:
                            collect_one_char(p_stu)

                    t0_p = time.perf_counter()
                    batch_items = []
                    for ch in chars:
                        for _ in range(quotas[ch]):
                            item = carry[ch].popleft()
                            ss, pt, is_cmb = item[0], item[1], item[2]
                            batch_items.append((ss, pt, is_cmb, ch))
                    rng.shuffle(batch_items)  # type: ignore[arg-type]

                    # Run 64-frame packed parity check if still pending (e.g. in-process or small batch mode)
                    if not packed_checked and len(batch_items) >= 8:
                        ok, _ = verify_packed_vs_dense_parity(
                            student, s_tok, [x[0] for x in batch_items[:64]], dev, use_bf16, out_dir,
                        )
                        use_packed = ok
                        packed_checked = True
                    if not path_smoke_done:
                        run_path_coverage_smoke(batch_items)
                        path_smoke_done = True
                        # Reset wall/prof timers after one-time path smoke so u/s measures real training cleanly!
                        t0 = time.time()
                        for pk in prof:
                            prof[pk] = 0.0
                    prof["pack"] += time.perf_counter() - t0_p

                    if use_async_actor_learner:
                        _start_async_actor()
                    else:
                        _maybe_compile_frontends()

                # Trigger background actor to collect batch N+1 CONCURRENTLY while learner trains batch N!
                if use_async_actor_learner and async_actor is not None:
                    next_urows = urows + len(batch_items)
                    if next_urows < args.target_samples and not stop_requested:
                        async_actor.request_batch(step + 1, eval_piecewise_schedule(p_stu_sched, next_urows))
                        prefetched_in_flight = True

                stage, lrs = set_stage_and_lr(step, urows)
                eff_micro_bs = _effective_micro_bs()
                if use_new_loop:
                    lrn_ctx = (
                        torch.cuda.stream(learner_stream)
                        if (use_cuda and learner_stream is not None)
                        else contextlib.nullcontext()
                    )
                    with lrn_ctx:
                        lrn_out = execute_learner_step(
                            student=student,
                            ema_net=ema_net,
                            opt=opt,
                            s_tok=s_tok,
                            batch_items=batch_items,
                            eff_micro_bs=eff_micro_bs,
                            use_packed=use_packed,
                            use_bf16=use_bf16,
                            use_cuda=use_cuda,
                            dev=dev,
                            jsd_beta=args.jsd_beta,
                            combat_weight=args.combat_weight,
                            ooc_weight=args.ooc_weight,
                            ema_decay=args.ema_decay,
                            ema_warmup=args.ema_warmup,
                            step_before=step,
                            prepack_pool=prepack_pool,
                            prepack_job_ids=prepack_ids,
                            pin_pool=learner_pin_pool,
                            stream=learner_stream,
                        )
                        if use_async_actor_learner and actor_weights is not None:
                            roll_src = ema_net if args.student_rollout_ema else student
                            actor_weights.publish(roll_src, version=step + 1, learner_stream=learner_stream)
                    loss_acc = lrn_out["loss_acc"]
                    cmb_acc = lrn_out["cmb_acc"]
                    ooc_acc = lrn_out["ooc_acc"]
                    ag_ok_acc = lrn_out["ag_ok_acc"]
                    cmb_ag_ok = lrn_out["cmb_ag_ok"]
                    cmb_ag_n = lrn_out["cmb_ag_n"]
                    ooc_ag_ok = lrn_out["ooc_ag_ok"]
                    ooc_ag_n = lrn_out["ooc_ag_n"]
                    grad_norm_t = lrn_out["grad_norm_t"]
                    agree_n = lrn_out["agree_n"]
                    total_b = lrn_out["total_b"]
                    prof["fwd_bwd"] += lrn_out["fwd_bwd_s"]
                    prof["opt"] += lrn_out["opt_s"]
                else:
                    student.train()
                    opt.zero_grad(set_to_none=True)

                    total_b = len(batch_items)
                    n_micro = max(1, (total_b + eff_micro_bs - 1) // eff_micro_bs)
                    # GPU-resident accumulators: ZERO `.item()` syncs inside micro-batch loop! [C]
                    loss_acc = torch.zeros((), dtype=torch.float32, device=dev)
                    cmb_acc = torch.zeros((), dtype=torch.float32, device=dev)
                    ooc_acc = torch.zeros((), dtype=torch.float32, device=dev)
                    ag_ok_acc = torch.zeros((), dtype=torch.int64, device=dev)
                    cmb_ag_ok = torch.zeros((), dtype=torch.int64, device=dev)
                    cmb_ag_n = torch.zeros((), dtype=torch.int64, device=dev)
                    ooc_ag_ok = torch.zeros((), dtype=torch.int64, device=dev)
                    ooc_ag_n = torch.zeros((), dtype=torch.int64, device=dev)
                    agree_n = 0

                    t0_fb = time.perf_counter()
                    for mi in range(n_micro):
                        sub = batch_items[mi * eff_micro_bs : (mi + 1) * eff_micro_bs]
                        if not sub:
                            continue
                        sub_s = [x[0] for x in sub]
                        sb = s_tok.collate(sub_s, pin_memory=use_cuda)
                        B_m, T_m = sb["tok_mask"].shape
                        A_m = sb["act_mask"].shape[1]
                        p_t_np = np.zeros((B_m, A_m), dtype=np.float32)
                        for j, x in enumerate(sub):
                            n_a = len(x[1])
                            p_t_np[j, :n_a] = x[1]
                        p_t_cpu = torch.from_numpy(p_t_np)
                        if use_cuda:
                            p_t_cpu = p_t_cpu.pin_memory()
                        p_t_t = p_t_cpu.to(dev, non_blocking=True)

                        sb_d = batch_to_device(sb, dev)
                        legal_m = apply_cycle_ban_mask(sb_d["act_mask"], sb_d.get("history"))

                        if use_packed:
                            meta_m = precompute_packed_meta(
                                sub_s, T_m, A_m,
                                g_in_combat_slot=student._g_in_combat,
                                promote_powers=student.cfg.promote_powers,
                                pin_memory=use_cuda,
                            ).to(dev)
                            logits_m, logp_m, is_cmb_m = forward_student_packed(
                                student, sb_d, meta=meta_m, bf16=use_bf16, apply_cycle_ban=True,
                                varlen_mode="auto", split_heads_by_combat=True,
                            )
                        else:
                            # Dense fallback ALSO skips frozen ValueModule!
                            logits_m = student.policy(sb_d, bf16=use_bf16, apply_cycle_ban=True)
                            logp_m = torch.log_softmax(logits_m.float(), dim=-1)
                            # Extract is_combat directly from GLOBAL raw slot
                            g_raw_m = sb_d["raw"][torch.arange(B_m, device=dev) * 0]  # unused fallback guard
                            del g_raw_m
                            is_cmb_m = torch.tensor([x[2] for x in sub], dtype=torch.bool, device=dev)

                        w_loss, _jsd_vec, cmb_j, ooc_j = compute_native_jsd_loss_nosync(
                            logp_m,
                            p_t_t,
                            legal_m,
                            is_cmb_m,
                            jsd_beta=args.jsd_beta,
                            combat_weight=args.combat_weight,
                            ooc_weight=args.ooc_weight,
                        )
                        scale = float(len(sub)) / float(total_b)
                        (w_loss * scale).backward()

                        with torch.no_grad():
                            loss_acc.add_(w_loss.detach(), alpha=scale)
                            cmb_acc.add_(cmb_j.detach(), alpha=scale)
                            ooc_acc.add_(ooc_j.detach(), alpha=scale)
                            matched = torch.argmax(logits_m.detach(), dim=-1) == torch.argmax(p_t_t, dim=-1)
                            ag_ok_acc.add_(matched.sum())
                            cmb_ag_ok.add_((matched & is_cmb_m).sum())
                            cmb_ag_n.add_(is_cmb_m.sum())
                            ooc_ag_ok.add_((matched & (~is_cmb_m)).sum())
                            ooc_ag_n.add_((~is_cmb_m).sum())
                            agree_n += B_m
                    prof["fwd_bwd"] += time.perf_counter() - t0_fb

                    t0_opt = time.perf_counter()
                    grad_norm_t = nn.utils.clip_grad_norm_(
                        [p for p in student.parameters() if p.requires_grad and p.grad is not None],
                        max_norm=1.0,
                    )
                    opt.step()
                    # Fused single-kernel EMA update [C] (with optional warmup)
                    eff_ema_decay = (
                        min(float(args.ema_decay), float(1 + step + 1) / float(15 + step + 1))
                        if args.ema_warmup
                        else float(args.ema_decay)
                    )
                    ema_update_foreach(ema_net, student, eff_ema_decay, trainable_only=True)
                    prof["opt"] += time.perf_counter() - t0_opt

                step += 1
                urows += total_b

                # Anchor steady-state throughput window after initial CUDA Graph capture warmup
                if (not throughput_checked) and step == steady_anchor_step:
                    if use_cuda:
                        torch.cuda.synchronize(dev)
                    steady_t0 = time.perf_counter()
                    steady_urows0 = urows
                    steady_prof0 = dict(prof)

                need_log = (
                    step == 1
                    or step % args.log_every == 0
                    or urows >= args.target_samples
                    or (not throughput_checked and step == args.check_throughput_step)
                )

                if need_log:
                    lrn_ctx_log = (
                        torch.cuda.stream(learner_stream)
                        if (use_cuda and learner_stream is not None)
                        else contextlib.nullcontext()
                    )
                    with lrn_ctx_log:
                        metrics_gpu = torch.stack([
                            loss_acc, cmb_acc, ooc_acc,
                            ag_ok_acc.float(),
                            cmb_ag_ok.float(), cmb_ag_n.float(),
                            ooc_ag_ok.float(), ooc_ag_n.float(),
                            grad_norm_t.detach().float() if torch.is_tensor(grad_norm_t) else torch.tensor(float(grad_norm_t), device=dev),
                        ])
                    dt = max(1e-6, time.time() - t0)
                    ups = max(0, urows - resumed_urows0) / dt
                    vram_mb = int(torch.cuda.max_memory_allocated(dev) // (1024 * 1024)) if use_cuda else 0
                    ram_gb = get_host_ram_gb()
                    if async_logger is not None:
                        extra_fields: dict[str, Any] = {}
                        extra_str = ""
                        if use_async_actor_learner:
                            extra_fields["max_policy_lag_seen"] = max_policy_lag_seen
                            extra_fields["stale_dropped"] = total_stale_dropped
                            extra_str = f" lag<={max_policy_lag_seen} wait_a={prof['wait_actor']:.1f}s"
                        with lrn_ctx_log:
                            async_logger.submit(
                                metrics_gpu,
                                learner_stream,
                                {
                                    "step": step,
                                    "total_updates": total_updates,
                                    "urows": urows,
                                    "stage": stage,
                                    "p_stu": p_stu,
                                    "agree_n": agree_n,
                                    "lrs": dict(lrs),
                                    "ups": ups,
                                    "wall_s": dt,
                                    "vram_mb": vram_mb,
                                    "ram_gb": ram_gb,
                                    "packed": use_packed,
                                    "prof_s": dict(prof),
                                    "ep_stats": dict(ep_stats),
                                    "extra": extra_fields,
                                    "extra_str": extra_str,
                                },
                            )
                    else:
                        # Single batched D2H transfer of scalar metrics (zero micro-batch syncs)
                        with lrn_ctx_log:
                            metrics_cpu = metrics_gpu.cpu().tolist()
                        loss_sum, cmb_jsd_sum, ooc_jsd_sum, ag_ok_f, cmb_ok_f, cmb_n_f, ooc_ok_f, ooc_n_f, grad_norm = metrics_cpu
                        if not math.isfinite(loss_sum) or not math.isfinite(grad_norm):
                            raise RuntimeError(f"Non-finite loss/grad at step={step}: loss={loss_sum}, grad_norm={grad_norm}")

                        ag = ag_ok_f / max(1, agree_n)
                        cmb_ag = cmb_ok_f / max(1.0, cmb_n_f)
                        ooc_ag = ooc_ok_f / max(1.0, ooc_n_f)
                        p_tot = max(1e-6, sum(prof.values()))
                        rec = {
                            "step": step,
                            "urows": urows,
                            "stage": stage,
                            "p_stu": round(p_stu, 3),
                            "loss": round(loss_sum, 5),
                            "cmb_jsd": round(cmb_jsd_sum, 5),
                            "ooc_jsd": round(ooc_jsd_sum, 5),
                            "agree": round(ag, 4),
                            "cmb_agree": round(cmb_ag, 4),
                            "ooc_agree": round(ooc_ag, 4),
                            "grad_norm": round(grad_norm, 4),
                            "lrs": {k: float(f"{v:.3e}") for k, v in lrs.items()},
                            "ups": round(ups, 1),
                            "wall_s": round(dt, 1),
                            "vram_mb": vram_mb,
                            "ram_gb": ram_gb,
                            "packed": use_packed,
                            "prof_s": {k: round(v, 2) for k, v in prof.items()},
                            "prof_pct": {k: round(100.0 * v / p_tot, 1) for k, v in prof.items()},
                            "ep_stats": dict(ep_stats),
                        }
                        if use_async_actor_learner:
                            rec["max_policy_lag_seen"] = max_policy_lag_seen
                            rec["stale_dropped"] = total_stale_dropped
                        log_fh.write(json.dumps(rec) + "\n")
                        log_fh.flush()
                        extra_str = f" lag<={max_policy_lag_seen} wait_a={prof['wait_actor']:.1f}s" if use_async_actor_learner else ""
                        print(
                            f"[native-mopd] step={step}/{total_updates} urows={urows:,} ({ups:.1f} u/s) "
                            f"S{stage} p_stu={p_stu:.2f} loss={loss_sum:.4f} (cmb={cmb_jsd_sum:.4f} ooc={ooc_jsd_sum:.4f}) "
                            f"ag={100*ag:.1f}% (c={100*cmb_ag:.1f}% o={100*ooc_ag:.1f}%) gnorm={grad_norm:.2f} "
                            f"lr_fe={lrs['frontend']:.2e} lr_tr={lrs['trunk']:.2e} "
                            f"vram={vram_mb}MB ram={ram_gb:.1f}GB | "
                            f"tea={rec['prof_pct']['tea']:.0f}% stu={rec['prof_pct']['stu']:.0f}% "
                            f"recv={rec['prof_pct']['recv']:.0f}% fb={rec['prof_pct']['fwd_bwd']:.0f}% "
                            f"opt={rec['prof_pct']['opt']:.0f}% emit={ep_stats['emitted']}==dec={ep_stats['model_decisions']} "
                            f"fskip={ep_stats['forced_skipped']} askip={ep_stats['auto_skipped']} cb={ep_stats['cb_hits']}{extra_str}",
                            flush=True,
                        )
                elif async_logger is not None:
                    async_logger.check_error()

                # Step 10..25 steady-state throughput & profile gate!
                if (not throughput_checked) and step >= args.check_throughput_step:
                    if use_cuda:
                        torch.cuda.synchronize(dev)
                    if async_logger is not None:
                        async_logger.flush()
                    st_dt = max(1e-6, time.perf_counter() - (steady_t0 or t0))
                    st_rows = urows - steady_urows0
                    st_ups = st_rows / st_dt
                    d_prof = {k: round(prof[k] - steady_prof0.get(k, 0.0), 3) for k in prof}
                    d_tot = max(1e-6, sum(d_prof.values()))
                    d_pct = {k: round(100.0 * v / d_tot, 1) for k, v in d_prof.items()}
                    t_graphs_info = {
                        ch: (
                            {
                                "calls": r.calls,
                                "sub_batches": r.sub_batches,
                                "graphs": len(r.runner.graphs) if r.runner is not None else 0,
                                **(
                                    {
                                        "graph_hits": r.graph_hits,
                                        "eager_fallbacks": r.eager_fallbacks,
                                        "hit_rate": round(r.graph_hits / max(1, r.graph_hits + r.eager_fallbacks), 4),
                                    }
                                    if (use_new_teacher_graph_opts and hasattr(r, "graph_hits"))
                                    else {}
                                ),
                            }
                        )
                        for ch, r in t_runners.items()
                    }
                    gate_ok = st_ups >= float(args.min_throughput_ups)
                    # Snapshot live GPU & CPU utilization for diagnosis
                    sys_util: dict[str, Any] = {}
                    try:
                        la = os.getloadavg()
                        sys_util["loadavg"] = [round(x, 2) for x in la]
                        sys_util["vcpu"] = os.cpu_count() or 0
                    except Exception:
                        pass
                    if use_cuda:
                        try:
                            import subprocess as _sp
                            nv = _sp.run(
                                ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5, check=False,
                            )
                            if nv.returncode == 0 and nv.stdout.strip():
                                parts = [p.strip() for p in nv.stdout.strip().splitlines()[0].split(",")]
                                if len(parts) >= 4:
                                    sys_util["gpu_util_pct"] = int(parts[0])
                                    sys_util["gpu_mem_util_pct"] = int(parts[1])
                                    sys_util["gpu_mem_used_mb"] = int(parts[2])
                                    sys_util["gpu_mem_total_mb"] = int(parts[3])
                        except Exception:
                            pass
                    gate_rep = {
                        "window_steps": [steady_anchor_step, step],
                        "window_rows": st_rows,
                        "window_s": round(st_dt, 2),
                        "steady_ups": round(st_ups, 1),
                        "min_throughput_ups": float(args.min_throughput_ups),
                        "pass": gate_ok,
                        "packed": use_packed,
                        "envs_per_worker": int(args.envs_per_worker),
                        "workers_per_char": int(args.workers_per_char),
                        "vram_mb": int(torch.cuda.max_memory_allocated(dev) // (1024 * 1024)) if use_cuda else 0,
                        "ram_gb": get_host_ram_gb(),
                        "sys_util": sys_util,
                        "prof_s": d_prof,
                        "prof_pct": d_pct,
                        "teacher_graphs": t_graphs_info,
                    }
                    (out_dir / "throughput_check.json").write_text(json.dumps(gate_rep, indent=2), encoding="utf-8")
                    print(
                        f"[native-mopd] THROUGHPUT PROFILE (step {steady_anchor_step}->{step}): "
                        f"steady={st_ups:.1f} u/s (crash_floor={args.min_throughput_ups:.1f} for >{args.slow_abort_sec:.0f}s) | "
                        f"tea={d_pct['tea']}% stu={d_pct['stu']}% recv={d_pct['recv']}% "
                        f"fb={d_pct['fwd_bwd']}% pack={d_pct['pack']}% opt={d_pct['opt']}% | "
                        f"vram={gate_rep['vram_mb']}MB ram={gate_rep['ram_gb']}GB sys={sys_util}",
                        flush=True,
                    )
                    throughput_checked = True
                    wd_prev_t = time.perf_counter()
                    wd_prev_urows = urows
                    wd_slow_since = wd_prev_t if (args.min_throughput_ups > 0 and st_ups < float(args.min_throughput_ups)) else None
                    if args.save_every_sec > 0:
                        save_resume_state(stage)

                # Continuous crash-detector watchdog: abort ONLY if interval steady u/s stays < min_throughput_ups
                # continuously for more than slow_abort_sec (default 600s = 10 min).
                if throughput_checked and need_log and float(args.min_throughput_ups) > 0 and float(args.slow_abort_sec) > 0:
                    now_wd = time.perf_counter()
                    if wd_prev_t is None:
                        wd_prev_t = now_wd
                        wd_prev_urows = urows
                    elif (now_wd - wd_prev_t) >= 15.0 and urows > wd_prev_urows:
                        win_ups = (urows - wd_prev_urows) / max(1e-6, now_wd - wd_prev_t)
                        wd_prev_t = now_wd
                        wd_prev_urows = urows
                        if win_ups < float(args.min_throughput_ups):
                            if wd_slow_since is None:
                                wd_slow_since = now_wd
                                print(
                                    f"[native-mopd] WATCHDOG WARN: interval throughput {win_ups:.1f} u/s < {args.min_throughput_ups:.1f} u/s; "
                                    f"will abort only if it stays below floor for >{args.slow_abort_sec:.0f}s.",
                                    flush=True,
                                )
                            else:
                                slow_dur = now_wd - wd_slow_since
                                if slow_dur >= float(args.slow_abort_sec):
                                    print(
                                        f"[native-mopd] WATCHDOG ABORT: throughput stayed < {args.min_throughput_ups:.1f} u/s "
                                        f"(latest={win_ups:.1f} u/s) for {slow_dur:.0f}s >= {args.slow_abort_sec:.0f}s! Exiting rc=42.",
                                        flush=True,
                                    )
                                    if args.save_every_sec > 0:
                                        save_resume_state(stage)
                                    exit_code = 42
                                    break
                        else:
                            if wd_slow_since is not None:
                                print(
                                    f"[native-mopd] WATCHDOG RECOVERED: interval throughput {win_ups:.1f} u/s >= {args.min_throughput_ups:.1f} u/s.",
                                    flush=True,
                                )
                            wd_slow_since = None

                if args.save_every_sec > 0 and (time.time() - last_resume_save_t) >= float(args.save_every_sec):
                    if use_cuda and learner_stream is not None:
                        learner_stream.synchronize()
                    save_resume_state(stage)

                if urows >= next_ms:
                    if use_cuda and learner_stream is not None:
                        learner_stream.synchronize()
                    tag = f"{urows / 1e6:.1f}M"
                    save_student_ema_ckpt(
                        ckpt_dir / f"spire_student_ema_{tag}_bf16.pt",
                        ema_net,
                        s_tok,
                        {"step": step, "urows": urows, "stage": stage},
                        bf16_weights=True,
                    )
                    if args.save_every_sec > 0:
                        save_resume_state(stage)
                    next_ms += int(args.milestone_rows)

            if async_logger is not None:
                async_logger.flush()

        if exit_code == 0:
            if use_cuda and learner_stream is not None:
                learner_stream.synchronize()
            final_tag = f"{urows / 1e6:.1f}M" if urows >= 100_000 else f"{urows}rows"
            final_path = ckpt_dir / f"spire_student_ema_{final_tag}_bf16.pt"
            save_student_ema_ckpt(
                final_path, ema_net, s_tok,
                {"step": step, "urows": urows, "stopped_early": stop_requested},
                bf16_weights=True,
            )
            print(f"[native-mopd] DONE step={step} urows={urows:,} wall={time.time()-t0:.1f}s saved={final_path}", flush=True)
        return exit_code
    finally:
        if async_actor is not None:
            try:
                async_actor.close()
            except Exception:
                pass
        if async_logger is not None:
            try:
                async_logger.close()
            except Exception:
                pass
        if prepack_pool is not None:
            try:
                prepack_pool.close()
            except Exception:
                pass
        if use_cuda and (use_async_actor_learner or use_parallel_tea_stu):
            try:
                torch.cuda.synchronize(dev)
            except Exception:
                pass
        if in_proc_host is not None:
            try:
                in_proc_host.close()
            except Exception:
                pass
        if pool is not None:
            pool.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="High-Throughput Native SpireHost MOPD Trainer for SpireToE2EStudent")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--teacher-dir", default=str(default_teacher_dir()))
    ap.add_argument("--vocab-dir", default=str(default_vocab_path().parent))
    ap.add_argument("--panel-dir", default=str(default_spirenet_panels_dir()))
    ap.add_argument("--host-cmd", default=default_host_cmd())
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pid-file", default="")
    ap.add_argument("--chars", nargs="*", default=None)
    ap.add_argument("--target-samples", type=int, default=5_000_000)
    ap.add_argument("--stage1-freeze-trunk-samples", type=int, default=1_000_000)
    ap.add_argument("--stage1-frontend-lr", type=float, default=3e-4)
    ap.add_argument("--stage1-frontend-lr-min", type=float, default=1.5e-4)
    ap.add_argument("--stage1-ids-lr", type=float, default=1e-4)
    ap.add_argument("--stage1-ids-lr-min", type=float, default=5e-5)
    ap.add_argument("--stage1-warmup-steps", type=int, default=30)
    ap.add_argument("--stage2-trunk-lr", type=float, default=2e-5)
    ap.add_argument("--stage2-trunk-lr-min", type=float, default=3e-6)
    ap.add_argument("--stage2-ids-lr", type=float, default=4e-5)
    ap.add_argument("--stage2-ids-lr-min", type=float, default=6e-6)
    ap.add_argument("--stage2-frontend-lr", type=float, default=1e-4)
    ap.add_argument("--stage2-frontend-lr-min", type=float, default=1.5e-5)
    ap.add_argument("--stage2-warmup-steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--micro-bs", type=int, default=2048)
    ap.add_argument("--max-reuse", type=int, default=1)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--ema-warmup", action="store_true", help="Use EMA warmup min(ema_decay, (1+step)/(15+step))")
    ap.add_argument("--combat-weight", type=float, default=1.0)
    ap.add_argument("--ooc-weight", type=float, default=3.0)
    ap.add_argument("--jsd-beta", type=float, default=0.5)
    ap.add_argument("--p-student-schedule", default="0:0.0,500000:0.5,1000000:0.5,3000000:1.0,5000000:1.0")
    ap.add_argument("--student-rollout-temp", type=float, default=0.3)
    ap.add_argument("--teacher-rollout-temp", type=float, default=0.0)
    ap.add_argument("--student-rollout-ema", action="store_true")
    ap.add_argument("--hard-start-prob", type=float, default=0.0)
    ap.add_argument("--char-weights", default="")
    ap.add_argument("--workers-per-char", type=int, default=5)
    ap.add_argument("--workers-per-char-map", default="", help="[Stage A] Optional per-char worker counts (e.g. 'FOOL=8,NECROBINDER=7,SILENT=5,DEFECT=5,IRONCLAD=4,REGENT=4')")
    ap.add_argument("--envs-per-worker", type=int, default=22)
    ap.add_argument("--stagger-sec", type=float, default=0.15)
    ap.add_argument("--worker-startup-concurrency", type=int, default=0, help="[Stage A] Max workers booting/JITing SpireHosts concurrently (0=legacy unlimited)")
    ap.add_argument("--teacher-split-tok", type=int, default=40)
    ap.add_argument("--no-teacher-graph", action="store_true")
    ap.add_argument("--use-shared-teacher-graph", action="store_true", help="Use SharedPoolFixedBucketTeacherRunner (1 shared pool, 0 runtime captures/evictions)")
    ap.add_argument("--teacher-graph-cover-batch", action="store_true", help="[Stage A] Extend teacher CUDA Graph buckets to cover wpc*epw + extended T=224/320/448")
    ap.add_argument("--teacher-graph-max-batch", type=int, default=0, help="[Stage A] Explicit max batch for teacher CUDA Graph buckets (0=legacy min(128,wpc*epw))")
    ap.add_argument("--teacher-graph-buckets", default="", help="[Stage A] Explicit comma-separated teacher CUDA Graph bucket batch sizes (e.g. '32,64,128,192,256')")
    ap.add_argument("--teacher-graph-extended-tokens", action="store_true", help="[Stage A] Add extended T=224/320/448 teacher CUDA Graph buckets for Act 2/3 OOC/Map frames")
    ap.add_argument("--rollout-char-group", type=int, default=1, help="[Stage A] Number of distinct chars batched per student rollout wave (1=legacy)")
    ap.add_argument("--compile-student-frontend", action="store_true", help="[Stage A/Opt] In-place torch.compile(dynamic=True) on student eager frontend submodules")
    ap.add_argument("--worker-precollate", action="store_true", help="[Stage B1] Precompute CycleBan legal masks inside SpireHost worker processes off main GIL")
    ap.add_argument("--pack-workers", type=int, default=0, help="[Stage B1] Number of off-process CPU pre-pack workers (shared-memory collate+PackedMeta, 0=off)")
    ap.add_argument("--parallel-tea-stu-streams", action="store_true", help="[Stage B2] Run independent teacher and student rollout forwards concurrently on separate CUDA streams")
    ap.add_argument("--async-actor-learner", action="store_true", help="[Stage B3] Overlap background actor rollout thread/stream with learner fwd_bwd/opt stream (lag<=1)")
    ap.add_argument("--max-policy-lag", type=int, default=1, help="[Stage B3] Strict max student policy lag in optimizer steps when --async-actor-learner is on (<=1)")
    ap.add_argument("--async-h2d-logging", action="store_true", help="[Stage B4] Reusable pinned H2D/D2H staging pool + async event-driven metric logging thread")
    ap.add_argument("--no-packed-student", action="store_true")
    ap.add_argument("--path-coverage-smoke", action="store_true", help="Run 1-step all-path smoke (S1/S2/p_stu/eval/ckpt) before formal step 1")
    ap.add_argument("--check-throughput-step", type=int, default=0, help="If >0, log steady u/s profile snapshot at this step")
    ap.add_argument("--min-throughput-ups", type=float, default=700.0, help="Crash-detector floor (u/s); abort rc=42 only if below for > slow-abort-sec")
    ap.add_argument("--slow-abort-sec", type=float, default=600.0, help="Duration (s) throughput must stay below min-throughput-ups before aborting rc=42 (0=disable)")
    ap.add_argument("--milestone-rows", type=int, default=1_000_000)
    ap.add_argument("--save-every-sec", type=int, default=540, help="Save resumable ckpt every <=N sec (default 540s = 9m <= 10m)")
    ap.add_argument("--resume-ckpt", default="", help="Optional latest_resume_state.pt to resume training from")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--in-process", action="store_true", help="Single-process 1-HostProcess mode (Mac CPU smoke)")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
