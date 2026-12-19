#!/usr/bin/env python3
"""Shared-Pool Fixed-Bucket CUDA-Graph Teacher Runner for 6 Co-Resident SpireNet Teachers.

Eliminates the `CUDA_ERROR_ILLEGAL_ADDRESS` hazard observed when 6 concurrent `GraphRunner`
instances each own a private `graph_pool_handle()` and dynamically capture/evict graphs at runtime:
  1. ONE process-wide shared `torch.cuda.graph_pool_handle()` (pinned alive by one tiny dummy graph).
  2. A small fixed list of pre-captured `BatchShape` buckets per teacher, captured ONCE up front
     before training/collection starts.
  3. ZERO dynamic captures and ZERO graph evictions at runtime:
     - If a sub-batch fits in one of the pre-captured buckets, replay the smallest fitting bucket.
     - If a rare oversized batch exceeds the largest pre-captured bucket, fall back cleanly to eager
       WITHOUT ever allocating or destroying a CUDA Graph!
  4. Double-buffered pinned host staging + per-slot `torch.cuda.Event` synchronization before CPU
     refill (race-free H2D DMA).

Includes CLI `--verify-6-teachers` reproducing the exact 6-teacher co-resident alternating training
pattern (300 rounds, bf16 + fp32 no-TF32 parity check, distribution KL / max_pdiff check).
"""
from __future__ import annotations

from spire_coop.config import (
    default_host_cmd,
    default_teacher_dir,
    default_vocab_path,
)
import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"

import threading
import numpy as np
import torch

import spire.actor as _spire_actor
from spire.actor import packed_layout, packed_views
from spire.model import SpireNet
from spire.tokenize import BatchShape, Sample, SampleBlock, Tokenizer

CAPTURE_LOCK = getattr(_spire_actor, "CAPTURE_LOCK", threading.Lock())

CHARS: tuple[str, ...] = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
TEACHER_FILENAMES: dict[str, str] = {
    "IRONCLAD": "IRONCLAD-S49-v41954-ema.pt",
    "SILENT": "SILENT-S35v3-v133333-ema.pt",
    "DEFECT": "DEFECT-S48-v31332-ema.pt",
    "REGENT": "REGENT-S58-v8515-ema.pt",
    "NECROBINDER": "NECROBINDER-S50-v43692-ema.pt",
    "FOOL": "FOOL-S44f-v186154-ema.pt",
}


class SharedGraphPool:
    """Process-wide single CUDA Graph memory pool pinned alive for the lifetime of the process."""

    def __init__(self, device: torch.device) -> None:
        assert device.type == "cuda", "SharedGraphPool requires CUDA"
        self.device = device
        self.handle = torch.cuda.graph_pool_handle()
        self._pin = torch.zeros(1, device=device)
        self._pin_graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            self._pin.add_(0)
        torch.cuda.current_stream(device).wait_stream(side)
        with CAPTURE_LOCK, torch.cuda.graph(self._pin_graph, pool=self.handle, capture_error_mode="thread_local"):
            self._pin.add_(0)
        torch.cuda.synchronize(device)


@dataclass
class _CapturedBucket:
    shape: BatchShape
    graph: torch.cuda.CUDAGraph
    dev_buf: torch.Tensor
    lv_out: torch.Tensor
    ring: list[list[Any]]  # [(host_buf, np_arrs, cuda_event_or_None), ...]
    cursor: int = 0


def default_fixed_buckets(
    max_batch: int = 128,
    *,
    cover_max_batch: bool = False,
    bucket_batches: Sequence[int] | None = None,
    extended_tokens: bool = False,
) -> list[BatchShape]:
    """Fixed pre-captured `BatchShape` buckets covering combat (short T<=48) and OOC/Map (long T<=160, or up to T<=448).

    Per-frame caps grounded in SpireHost BatchShape quantiles:
      - Short (T<=48):  actions<=48, kids<=64/f, vars<=64/f, edges<=64/f,  rows<=128/f
      - Medium (T<=96): actions<=64, kids<=64/f, vars<=64/f, edges<=192/f, rows<=192/f
      - Long (T<=160):  actions<=64, kids<=96/f, vars<=96/f, edges<=192/f, rows<=256/f
      - Extended (when `extended_tokens=True`): T<=224, T<=320, and T<=448 (for b<=64) to cover
        Act 2/3 maps/decks/shops and eliminate the 97.6% z_long eager fallback observed on G4.

    When `cover_max_batch=False`, `bucket_batches is None`, and `extended_tokens=False`, preserves
    exact legacy behavior (`b in (32, 64, 128) if b <= max(32, max_batch)` and T in (48, 96, 160)).
    """
    if bucket_batches is not None:
        b_sizes = sorted({int(b) for b in bucket_batches if int(b) > 0})
        if not b_sizes:
            b_sizes = [32]
    elif cover_max_batch:
        target = max(32, int(max_batch))
        ladder = (32, 64, 128, 192, 256, 384, 512)
        b_sizes = [b for b in ladder if b < target]
        ceil_b = next((b for b in ladder if b >= target), ((target + 63) // 64) * 64)
        if ceil_b not in b_sizes:
            b_sizes.append(ceil_b)
    else:
        b_sizes = [b for b in (32, 64, 128) if b <= max(32, max_batch)]
        if not b_sizes:
            b_sizes = [32]
    buckets: list[BatchShape] = []
    for b in b_sizes:
        # Short combat bucket (T <= 48)
        buckets.append(BatchShape(
            batch=b,
            tokens=48,
            actions=48,
            kids=max(128, b * 64),
            vars=max(128, b * 64),
            edges=max(128, b * 64),
            rows=max(1024, b * 128),
        ))
        # Medium combat / OOC / Map bucket (T <= 96)
        buckets.append(BatchShape(
            batch=b,
            tokens=96,
            actions=64,
            kids=max(256, b * 64),
            vars=max(256, b * 64),
            edges=max(256, b * 192),
            rows=max(2048, b * 192),
        ))
        # Long OOC / Map / large-deck bucket (T <= 160)
        buckets.append(BatchShape(
            batch=b,
            tokens=160,
            actions=64,
            kids=max(256, b * 96),
            vars=max(256, b * 96),
            edges=max(256, b * 192),
            rows=max(4096, b * 256),
        ))
        if extended_tokens:
            # Extended Act 2/3 OOC / Map / Shop buckets (T <= 224, T <= 320, and T <= 448 for b <= 64)
            buckets.append(BatchShape(
                batch=b,
                tokens=224,
                actions=96,
                kids=max(512, b * 128),
                vars=max(512, b * 128),
                edges=max(512, b * 256),
                rows=max(6144, b * 384),
            ))
            if b <= 192:
                buckets.append(BatchShape(
                    batch=b,
                    tokens=320,
                    actions=96,
                    kids=max(512, b * 160),
                    vars=max(512, b * 160),
                    edges=max(512, b * 320),
                    rows=max(8192, b * 512),
                ))
            if b <= 64:
                buckets.append(BatchShape(
                    batch=b,
                    tokens=448,
                    actions=96,
                    kids=max(512, b * 192),
                    vars=max(512, b * 192),
                    edges=max(512, b * 384),
                    rows=max(12288, b * 640),
                ))
    # Sort smallest-first by estimated compute cost (batch * tokens)
    buckets.sort(key=lambda s: (s.batch * s.tokens, s.batch, s.tokens, s.rows))
    return buckets


class SharedPoolFixedBucketTeacherRunner:
    """Drop-in replacement for `SafeBucketedTeacherRunner` using ONE shared graph pool + fixed pre-captured buckets.

    Guarantees:
      - `self.evictions == 0` and `self.runtime_captures == 0` ALWAYS.
      - Any oversized sub-batch falls back cleanly to `_run_subbatch_eager`.
    """

    def __init__(
        self,
        net: SpireNet,
        tok: Tokenizer,
        shared_pool: SharedGraphPool | None,
        *,
        buckets: Sequence[BatchShape] | None = None,
        max_batch: int = 128,
        cover_max_batch: bool = False,
        bucket_batches: Sequence[int] | None = None,
        extended_tokens: bool = False,
        async_h2d: bool = False,
        eager_chunk_bs: int = 128,
        split_tok: int = 44,
        dtype: torch.dtype = torch.bfloat16,
        min_split_size: int = 8,
    ) -> None:
        self.net = net.eval()
        self.tok = tok
        self.dtype = dtype
        self.split_tok = int(split_tok)
        self.min_split_size = int(min_split_size)
        self.eager_chunk_bs = max(1, int(eager_chunk_bs))
        self.async_h2d = bool(async_h2d)
        self.device = next(net.parameters()).device
        self.cuda = self.device.type == "cuda"
        self.shared_pool = shared_pool
        orig_net = getattr(net, "_orig_mod", net)
        self.random_ban_input = bool(getattr(getattr(orig_net, "config", None), "random_ban_input", False))

        self.buckets: list[_CapturedBucket] = []
        # Reusable double-buffered pinned int64 staging for split-scatter indices (avoids blocking H2D sync!)
        self._idx_ring: list[list[Any]] = [[None, None], [None, None]]
        self._idx_cursor = 0
        self.calls = 0
        self.sub_batches = 0
        self.graph_hits = 0
        self.eager_fallbacks = 0
        self.evictions = 0
        self.runtime_captures = 0

        if self.cuda and self.shared_pool is not None:
            b_list = (
                list(buckets)
                if buckets is not None
                else default_fixed_buckets(
                    max_batch=max_batch,
                    cover_max_batch=cover_max_batch,
                    bucket_batches=bucket_batches,
                    extended_tokens=extended_tokens,
                )
            )
            self._precapture_all(b_list)

    @property
    def runner(self) -> Any:
        # Compatibility shim for telemetry (`len(r.runner.graphs)`).
        return self if self.buckets else None

    @property
    def graphs(self) -> list[_CapturedBucket]:
        return self.buckets

    def _precapture_all(self, shapes: Sequence[BatchShape]) -> None:
        assert self.shared_pool is not None
        assert not self.net.training, "SharedPoolFixedBucketTeacherRunner requires net.eval()"
        side = torch.cuda.Stream(self.device)
        for shape in shapes:
            layout, nbytes = packed_layout(
                shape,
                self.tok.width,
                draw_k=0,
                random_ban_input=self.random_ban_input,
            )
            # Allocate double-buffered pinned host staging
            ring: list[list[Any]] = []
            for _ in range(2):
                hb = torch.zeros(nbytes, dtype=torch.uint8, pin_memory=True)
                views = packed_views(hb, layout)
                arrs = {k: v.numpy() for k, v in views.items()}
                ring.append([hb, arrs, None])
            # Zero-initialized device buffer with valid 1-row mask on row 0 so warmup & capture are finite
            dev_buf = torch.zeros(nbytes, dtype=torch.uint8, device=self.device)
            inputs = packed_views(dev_buf, layout)
            if "tok_mask" in inputs:
                inputs["tok_mask"][:, 0] = True
            if "act_mask" in inputs:
                inputs["act_mask"][:, 0] = True

            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side), torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                for _ in range(2):
                    self.net(inputs)
            torch.cuda.current_stream(self.device).wait_stream(side)

            g = torch.cuda.CUDAGraph()
            with CAPTURE_LOCK, torch.inference_mode(), \
                    torch.cuda.graph(g, pool=self.shared_pool.handle, capture_error_mode="thread_local"), \
                    torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                outputs = self.net(inputs)
                lv = torch.cat([outputs["logits"].float(), outputs["value"].float()[:, None]], dim=1)
            self.buckets.append(_CapturedBucket(shape=shape, graph=g, dev_buf=dev_buf, lv_out=lv, ring=ring))
        torch.cuda.synchronize(self.device)

    def close(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
        self.buckets.clear()

    def _find_bucket(self, need: BatchShape) -> _CapturedBucket | None:
        for b in self.buckets:
            if b.shape.fits(need):
                return b
        return None

    def _h2d_index_async(self, idx_list: list[int], device: torch.device) -> torch.Tensor:
        """Copy Python int list to GPU int64 index tensor via reusable pinned staging (no blocking sync)."""
        if (not self.async_h2d) or (not self.cuda):
            return torch.tensor(idx_list, dtype=torch.long, device=device)
        n = len(idx_list)
        slot_i = self._idx_cursor
        self._idx_cursor = (slot_i + 1) & 1
        slot = self._idx_ring[slot_i]
        buf, prev_ev = slot
        if prev_ev is not None:
            prev_ev.synchronize()
            slot[1] = None
        if buf is None or buf.numel() < n:
            buf = torch.empty(max(256, n * 2), dtype=torch.long, pin_memory=True)
            slot[0] = buf
        view = buf[:n]
        view.copy_(torch.as_tensor(idx_list, dtype=torch.long))
        dst = view.to(device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        slot[1] = ev
        return dst

    def _run_subbatch_eager(self, sub: list[Sample], chunk_bs: int | None = None) -> torch.Tensor:
        eff_chunk = self.eager_chunk_bs if chunk_bs is None else int(chunk_bs)
        if len(sub) <= eff_chunk:
            use_pin = bool(self.async_h2d and self.cuda)
            batch = self.tok.collate(sub, pin_memory=use_pin)
            if self.cuda:
                nb = use_pin
                batch = {k: (v.to(self.device, non_blocking=nb) if torch.is_tensor(v) else v) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=self.dtype, cache_enabled=False):
                    return self.net(batch)["logits"].float()
            return self.net(batch)["logits"].float()
        parts: list[torch.Tensor] = []
        a_max = 0
        for i in range(0, len(sub), eff_chunk):
            z = self._run_subbatch_eager(sub[i : i + eff_chunk], chunk_bs=eff_chunk)
            a_max = max(a_max, int(z.shape[1]))
            parts.append(z)
        out = torch.full((len(sub), a_max), float("-inf"), dtype=torch.float32, device=parts[0].device)
        pos = 0
        for z in parts:
            nz = int(z.shape[0])
            out[pos : pos + nz, : int(z.shape[1])] = z
            pos += nz
        return out

    def _run_subbatch_graph(self, sub: list[Sample], bkt: _CapturedBucket) -> torch.Tensor:
        n = len(sub)
        slot_i = bkt.cursor
        bkt.cursor = (slot_i + 1) & 1
        slot = bkt.ring[slot_i]
        host_buf, arrs, prev_ev = slot
        if prev_ev is not None:
            prev_ev.synchronize()

        blk = SampleBlock.from_samples(sub)
        self.tok.collate_block_into(blk, np.arange(n, dtype=np.int64), bkt.shape, arrs)
        bkt.dev_buf.copy_(host_buf, non_blocking=True)
        bkt.graph.replay()
        ev = torch.cuda.Event()
        ev.record()
        slot[2] = ev
        return bkt.lv_out[:n, : bkt.shape.actions].clone()

    def _run_subbatch(self, sub: list[Sample]) -> torch.Tensor:
        self.sub_batches += 1
        if self.buckets:
            need = self.tok.shape_of(sub)
            bkt = self._find_bucket(need)
            if bkt is not None:
                self.graph_hits += 1
                return self._run_subbatch_graph(sub, bkt)
        self.eager_fallbacks += 1
        return self._run_subbatch_eager(sub)

    @torch.inference_mode()
    def __call__(self, samples: list[Sample]) -> torch.Tensor:
        self.calls += 1
        n = len(samples)
        if n == 0:
            return torch.empty((0, 0), dtype=torch.float32, device=self.device)
        if not self.buckets:
            if self.split_tok <= 0 or n < 96:
                return self._run_subbatch(samples)
        elif self.split_tok <= 0 or n < 2 * self.min_split_size:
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
        idx_s = self._h2d_index_async(short_idx, out.device)
        idx_l = self._h2d_index_async(long_idx, out.device)
        out[idx_s, : z_short.shape[1]] = z_short
        out[idx_l, : z_long.shape[1]] = z_long
        return out

    def stats(self) -> dict[str, Any]:
        tot = max(1, self.graph_hits + self.eager_fallbacks)
        return {
            "calls": self.calls,
            "sub_batches": self.sub_batches,
            "graphs": len(self.buckets),
            "graph_hits": self.graph_hits,
            "eager_fallbacks": self.eager_fallbacks,
            "hit_rate": round(self.graph_hits / tot, 4),
            "evictions": self.evictions,
            "runtime_captures": self.runtime_captures,
        }


# --------------------------------------------------------------------------- 6-Teacher Co-Resident Verification CLI


def mp_teacher_buckets(
    max_batch: int = 128,
    *,
    bucket_batches: Sequence[int] | None = None,
) -> list[BatchShape]:
    """Fixed pre-captured `BatchShape` buckets sized for 1-4 seat multiplayer teacher inference."""
    if bucket_batches is not None:
        b_sizes = sorted({int(b) for b in bucket_batches if int(b) > 0})
        if not b_sizes:
            b_sizes = [32]
    else:
        target = max(16, int(max_batch))
        ladder = (16, 32, 64, 96, 128, 192, 256)
        b_sizes = [b for b in ladder if b < target]
        ceil_b = next((b for b in ladder if b >= target), ((target + 63) // 64) * 64)
        if ceil_b not in b_sizes:
            b_sizes.append(ceil_b)

    buckets: list[BatchShape] = []
    for b in b_sizes:
        buckets.append(
            BatchShape(
                batch=b,
                tokens=64,
                actions=48,
                kids=max(256, b * 96),
                vars=max(256, b * 96),
                edges=max(128, b * 96),
                rows=max(1536, b * 192),
            )
        )
        buckets.append(
            BatchShape(
                batch=b,
                tokens=128,
                actions=64,
                kids=max(384, b * 160),
                vars=max(384, b * 160),
                edges=max(256, b * 192),
                rows=max(2560, b * 320),
            )
        )
        buckets.append(
            BatchShape(
                batch=b,
                tokens=192,
                actions=96,
                kids=max(512, b * 224),
                vars=max(512, b * 224),
                edges=max(384, b * 256),
                rows=max(4096, b * 448),
            )
        )
        if b <= 128:
            buckets.append(
                BatchShape(
                    batch=b,
                    tokens=288,
                    actions=112,
                    kids=max(512, b * 256),
                    vars=max(512, b * 256),
                    edges=max(512, b * 320),
                    rows=max(6144, b * 576),
                )
            )
        if b <= 64:
            buckets.append(
                BatchShape(
                    batch=b,
                    tokens=448,
                    actions=128,
                    kids=max(768, b * 320),
                    vars=max(768, b * 320),
                    edges=max(512, b * 384),
                    rows=max(8192, b * 768),
                )
            )
    buckets.sort(key=lambda s: (s.batch * s.tokens, s.batch, s.tokens, s.rows))
    return buckets


def verify_6_teachers_shared_pool(
    *,
    teacher_dir: Path,
    vocab_dir: Path,
    host_cmd: str,
    rounds: int = 300,
    max_batch: int = 64,
    cover_max_batch: bool = False,
    bucket_batches: Sequence[int] | None = None,
    extended_tokens: bool = False,
    frames_per_char: int = 128,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Verify 6 co-resident SpireNet teachers sharing ONE graph pool + fixed pre-captured buckets:

      1. Collect real SpireHost frames for all 6 characters.
      2. FP32 no-TF32 exact parity check (max_ldiff < 1e-4).
      3. BF16 6-teacher co-resident 300-round alternating stress test with random batch sizes
         (verifies 0 CUDA_ERROR_ILLEGAL_ADDRESS, 0 evictions, 0 runtime captures, hit_rate, speedup,
         and distribution parity: mean_kl < 1e-4 AND max_pdiff < 0.05).
    """
    from spire_coop.runtime.frame_utils import STUDENT_RESET_FLAGS, strip_frame_for_teacher
    from spire.host import HostConfig, HostProcess
    from spire.model import ModelConfig
    from spire.tokenize import TokenizerConfig
    from spire.train import build
    from spire.vocab import Catalog, Vocab

    assert torch.cuda.is_available(), "CUDA required for shared-pool teacher Graph verification"
    dev = torch.device("cuda")
    vocab = Vocab.load(str(vocab_dir / "vocab.json"))
    catalog = Catalog.load(str(vocab_dir / "catalog.json"), vocab)

    # 1. Load all 6 teachers onto GPU simultaneously
    t_load0 = time.perf_counter()
    nets: dict[str, SpireNet] = {}
    toks: dict[str, Tokenizer] = {}
    for ch in CHARS:
        ck = torch.load(str(teacher_dir / TEACHER_FILENAMES[ch]), map_location="cpu", weights_only=True)
        tok = Tokenizer(vocab, build(TokenizerConfig, ck["extra"]["tokenizer"]))
        net = SpireNet(tok.layout, build(ModelConfig, ck["extra"]["model_config"]), catalog)
        net.load_state_dict(ck["ema"], strict=True)
        net.to(dev).eval()
        nets[ch] = net
        toks[ch] = tok
    vram_base_mb = int(torch.cuda.memory_allocated(dev) // (1024 * 1024))

    # 2. Collect real frames for all 6 chars (1 SpireHost process)
    old_cwd = os.getcwd()
    os.chdir(vocab_dir)
    pool_samples: dict[str, list[Sample]] = {ch: [] for ch in CHARS}
    host = HostProcess(HostConfig(command=(host_cmd,)))
    try:
        for ci, ch in enumerate(CHARS):
            cid = vocab["character"].index[ch]
            sd = 99001 + ci * 137
            while len(pool_samples[ch]) < frames_per_char:
                f = host.reset(seed=sd, characters=(cid,), ascension=10, flags=STUDENT_RESET_FLAGS)
                sd += 1
                dec = 0
                while f.is_obs and dec < 250 and len(pool_samples[ch]) < frames_per_char:
                    if f.n_actions >= 2:
                        ts = toks[ch].encode(strip_frame_for_teacher(f, toks[ch].config))
                        pool_samples[ch].append(ts)
                        with torch.inference_mode():
                            tb = toks[ch].collate([ts], pin_memory=False)
                            tb = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in tb.items()}
                            act = int(nets[ch](tb)["logits"][0, : f.n_actions].argmax().item())
                    else:
                        act = 0
                    f = host.step(act, step_id=f.step_id)
                    dec += 1
    finally:
        host.close()
        os.chdir(old_cwd)

    buckets = default_fixed_buckets(
        max_batch=max_batch,
        cover_max_batch=cover_max_batch,
        bucket_batches=bucket_batches,
        extended_tokens=extended_tokens,
    )

    # 3. FP32 no-TF32 parity check across all 6 teachers on ONE shared pool
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_dn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fp32_max_ldiff = 0.0
    try:
        sp32 = SharedGraphPool(dev)
        runners32 = {
            ch: SharedPoolFixedBucketTeacherRunner(nets[ch], toks[ch], sp32, buckets=buckets, dtype=torch.float32)
            for ch in CHARS
        }
        with torch.inference_mode():
            for ch in CHARS:
                sub = pool_samples[ch][:32]
                z_g = runners32[ch](sub)
                z_e = runners32[ch]._run_subbatch_eager(sub)
                na_c = min(z_g.shape[1], z_e.shape[1])
                fin = torch.isfinite(z_g[:, :na_c]) & torch.isfinite(z_e[:, :na_c])
                if bool(fin.any()):
                    d = float((z_g[:, :na_c] - z_e[:, :na_c]).abs()[fin].max().item())
                    fp32_max_ldiff = max(fp32_max_ldiff, d)
        for r in runners32.values():
            r.close()
        del runners32, sp32
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_dn

    # 4. BF16 6-teacher co-resident 300-round alternating stress test + distribution check + timing
    t_cap0 = time.perf_counter()
    sp16 = SharedGraphPool(dev)
    runners16 = {
        ch: SharedPoolFixedBucketTeacherRunner(nets[ch], toks[ch], sp16, buckets=buckets, dtype=torch.bfloat16)
        for ch in CHARS
    }
    torch.cuda.synchronize(dev)
    cap_s = time.perf_counter() - t_cap0
    vram_after_cap_mb = int(torch.cuda.memory_allocated(dev) // (1024 * 1024))

    rng = random.Random(20261208)
    max_pdiff = 0.0
    kl_vals: list[float] = []
    # Distribution parity vs bf16 eager across all 6 teachers
    with torch.inference_mode():
        for ch in CHARS:
            for bs in (20, 44, min(64, max_batch)):
                sub = [rng.choice(pool_samples[ch]) for _ in range(bs)]
                z_g = runners16[ch](sub)
                z_e = runners16[ch]._run_subbatch_eager(sub)
                na_c = min(z_g.shape[1], z_e.shape[1])
                zg = z_g[:, :na_c].float()
                ze = z_e[:, :na_c].float()
                fin = torch.isfinite(zg) & torch.isfinite(ze)
                pg = torch.softmax(zg.masked_fill(~fin, float("-inf")), dim=-1)
                pe = torch.softmax(ze.masked_fill(~fin, float("-inf")), dim=-1)
                lpg = torch.log_softmax(zg.masked_fill(~fin, float("-inf")), dim=-1)
                lpe = torch.log_softmax(ze.masked_fill(~fin, float("-inf")), dim=-1)
                kl = torch.where(fin & (pe > 0), pe * (lpe - lpg), torch.zeros_like(pe)).sum(dim=-1)
                kl_vals.extend(kl.cpu().tolist())
                if bool(fin.any()):
                    max_pdiff = max(max_pdiff, float((pg - pe).abs()[fin].max().item()))

    # 300 alternating rounds across all 6 teachers (random batch sizes up to max_batch)
    t_g0 = time.perf_counter()
    with torch.inference_mode():
        for _rd in range(rounds):
            for ch in CHARS:
                bs = rng.randint(12, max_batch)
                sub = [rng.choice(pool_samples[ch]) for _ in range(bs)]
                _ = runners16[ch](sub)
    torch.cuda.synchronize(dev)
    graph_s = time.perf_counter() - t_g0

    # Benchmark eager on 30 alternating rounds for speedup comparison
    eager_rounds = min(30, rounds)
    t_e0 = time.perf_counter()
    with torch.inference_mode():
        for _rd in range(eager_rounds):
            for ch in CHARS:
                bs = rng.randint(12, max_batch)
                sub = [rng.choice(pool_samples[ch]) for _ in range(bs)]
                _ = runners16[ch]._run_subbatch_eager(sub)
    torch.cuda.synchronize(dev)
    eager_s = (time.perf_counter() - t_e0) * (rounds / max(1, eager_rounds))

    per_char_stats = {ch: runners16[ch].stats() for ch in CHARS}
    tot_hits = sum(s["graph_hits"] for s in per_char_stats.values())
    tot_sub = sum(s["graph_hits"] + s["eager_fallbacks"] for s in per_char_stats.values())
    hit_rate = tot_hits / max(1, tot_sub)
    mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
    vram_peak_mb = int(torch.cuda.max_memory_allocated(dev) // (1024 * 1024))

    for r in runners16.values():
        r.close()
    del runners16, sp16
    torch.cuda.synchronize(dev)

    passed = (
        fp32_max_ldiff < 1e-4
        and mean_kl < 1e-4
        and max_pdiff < 0.05
        and hit_rate >= 0.90
        and all(s["evictions"] == 0 and s["runtime_captures"] == 0 for s in per_char_stats.values())
    )
    rep = {
        "pass": passed,
        "rounds": rounds,
        "max_batch": max_batch,
        "n_buckets_per_teacher": len(buckets),
        "precapture_s": round(cap_s, 2),
        "fp32_notf32_max_ldiff": round(fp32_max_ldiff, 7),
        "bf16_mean_kl": round(mean_kl, 8),
        "bf16_max_pdiff": round(max_pdiff, 6),
        "hit_rate": round(hit_rate, 4),
        "graph_300r_s": round(graph_s, 2),
        "eager_est_300r_s": round(eager_s, 2),
        "speedup_vs_eager": round(eager_s / max(1e-6, graph_s), 2),
        "vram_base_mb": vram_base_mb,
        "vram_after_cap_mb": vram_after_cap_mb,
        "vram_delta_mb": vram_after_cap_mb - vram_base_mb,
        "vram_peak_mb": vram_peak_mb,
        "load_s": round(time.perf_counter() - t_load0, 1),
        "per_char": per_char_stats,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"[shared-pool-graph] PASS={passed} | fp32_max_ldiff={fp32_max_ldiff:.2e} "
        f"bf16_mean_kl={mean_kl:.2e} max_pdiff={max_pdiff:.4f} | "
        f"hit={100*hit_rate:.1f}% speedup={rep['speedup_vs_eager']:.2f}x "
        f"(graph={graph_s:.2f}s vs eager={eager_s:.2f}s) | "
        f"vram_delta={rep['vram_delta_mb']}MB peak={vram_peak_mb}MB cap_s={cap_s:.1f}s",
        flush=True,
    )
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description="Shared-Pool Fixed-Bucket 6-Teacher CUDA Graph Verification")
    ap.add_argument("--verify-6-teachers", action="store_true")
    ap.add_argument("--teacher-dir", default=str(default_teacher_dir()))
    ap.add_argument("--vocab-dir", default=str(default_vocab_path().parent))
    ap.add_argument("--host-cmd", default=default_host_cmd())
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--cover-max-batch", action="store_true", help="Extend bucket ladder up to smallest bucket >= max_batch")
    ap.add_argument("--extended-tokens", action="store_true", help="Include extended T=224/320/448 buckets for Act 2/3 OOC/Map frames")
    ap.add_argument("--bucket-batches", default="", help="Optional comma-separated explicit bucket batch sizes (e.g. 32,64,128,192,256)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.verify_6_teachers:
        b_batches = [int(x) for x in args.bucket_batches.split(",") if x.strip()] if args.bucket_batches else None
        rep = verify_6_teachers_shared_pool(
            teacher_dir=Path(args.teacher_dir),
            vocab_dir=Path(args.vocab_dir),
            host_cmd=args.host_cmd,
            rounds=args.rounds,
            max_batch=args.max_batch,
            cover_max_batch=bool(args.cover_max_batch),
            bucket_batches=b_batches,
            extended_tokens=bool(args.extended_tokens),
            out_json=Path(args.out) if args.out else None,
        )
        return 0 if rep["pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
