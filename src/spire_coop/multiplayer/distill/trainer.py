#!/usr/bin/env python3
"""M1 Multi-Seat On-Policy Distillation (MOPD) Trainer — Full G4 & Mac Smoke Entrypoint.

Supports two execution modes:
  1. **Full M1 Multiprocess Pool Run** (default CLI mode):
     - Loads 41M single-player checkpoint (`spire_e2e_student/1`) via
       `MultiSeatSpireStudent.from_solo_student()` (70.63M base + 3.08M strict zero-init new params).
     - Differential AdamW learning rates: `lr_new=3e-4` (new multi-seat params),
       `lr_base=5e-5` (41M base params), Cosine schedule to `0.1x` with 5% warmup.
     - Mixed-precision bf16 training + FP32 master weights + FP32 EMA (`decay=0.995`, `ema_update_foreach`).
     - Packed varlen MultiSeat student forward (`forward_mp_student_packed`) + `bag_atomic=True` on CUDA.
     - Multiprocess `MpEnvPool` + 6 co-resident SpireNet teachers via `shared_pool_teacher_graph.py`
       with 4-seat fixed buckets (`mp_teacher_buckets`).
     - Seat mix 1/2/3/4 at 10%/30%/30%/30%, communication ON for 75% of multi-seat games,
       `enable_wait=False`, `helper.enabled=False`, `p_current=1.0`, per-seat `CycleBan`,
       strict `ABORTED` episode dropping.
     - Save & resume (`latest_resume_state.pt` + SIGTERM handler) + EMA milestones every 2M urows.
     - Crash detector ONLY (NaN/Inf, dead worker, hung IPC, consecutive 0-valid steps).
       NEVER aborts on slow throughput — logs full throughput breakdown instead.
  2. **Legacy CPU Synthetic Smoke Mode** (`--smoke` and `run_m1_training`):
     - Preserved for fast single-process unit tests (`test_mp_train.py`).
"""
from __future__ import annotations

from spire_coop.config import (
    default_coop_panels_dir,
    default_host_cmd,
    default_output_dir,
    default_spirenet_panels_dir,
    default_teacher_dir,
    default_vocab_path,
)
import argparse
import copy
import dataclasses
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Callable, Mapping, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import numpy as np
import torch

from spire.proto import Frame
from spire.schema import ActionCol, G, Table, Verb
from spire.tokenize import Sample, Tokenizer, TokenizerConfig
from spire.train import build
from spire.vocab import Catalog, Vocab

from spire_coop.models.solo_student import (
    STUDENT_FORMAT,
    SpireToE2EStudent,
    StudentConfig,
    export_vocab_registry,
    make_student_tokenizer_config,
)
from spire_coop.solo.distill.trainer import batch_to_device, cosine_lr, get_host_ram_gb

from spire_coop.multiplayer.env.env_adapter import (
    AuxScheduleConfig,
    CHARS,
    CLEAN_AUX_CFG,
    MpEnvProtocol,
    SyntheticMpEnv,
    resolve_mend_key_id,
)
from spire_coop.multiplayer.distill.env_pool import (
    BatchedMpTeacherBank,
    MpEnvPool,
    MpPoolConfig,
    MpTrainItem,
)
from spire_coop.multiplayer.distill.loss import compute_mp_mopd_loss
from spire_coop.models.mp_packed import ema_update_foreach, forward_mp_student_packed
from spire_coop.multiplayer.distill.rollout import MpStepRecord, collect_mp_rollouts
from spire_coop.models.mp_student import (
    MultiSeatConfig,
    MultiSeatSpireStudent,
    collate_mp_extras,
)

MP_STUDENT_FORMAT = "mp_spire_student/1"

TEACHER_FILENAMES: dict[str, str] = {
    "IRONCLAD": "IRONCLAD-S49-v41954-ema.pt",
    "SILENT": "SILENT-S35v3-v133333-ema.pt",
    "DEFECT": "DEFECT-S48-v31332-ema.pt",
    "REGENT": "REGENT-S58-v8515-ema.pt",
    "NECROBINDER": "NECROBINDER-S50-v43692-ema.pt",
    "FOOL": "FOOL-S44f-v186154-ema.pt",
}


# --------------------------------------------------------------------------- Checkpoint Loading & Saving


def _resolve_weights_dict(ck: Mapping[str, Any], weights_key: str = "auto") -> tuple[str, dict[str, torch.Tensor]]:
    if weights_key == "auto":
        chosen = next((k for k in ("state_dict", "ema", "model") if k in ck and isinstance(ck[k], dict)), None)
        if chosen is None:
            raise KeyError(f"Checkpoint lacks state_dict/ema/model keys: {list(ck.keys())}")
        return chosen, ck[chosen]
    if weights_key not in ck:
        raise KeyError(f"Requested weights_key={weights_key!r} not found in {list(ck.keys())}")
    return weights_key, ck[weights_key]


def load_mp_student_from_ckpt(
    ckpt_path: Path,
    vocab_dir: Path,
    *,
    mp_cfg: MultiSeatConfig | None = None,
    weights_key: str = "auto",
    device: torch.device | str = "cpu",
) -> tuple[MultiSeatSpireStudent, Tokenizer, Vocab, Catalog, dict[str, Any]]:
    """Load either a solo `spire_e2e_student/1` checkpoint (via `from_solo_student`) OR a
    multi-seat `mp_spire_student/1` checkpoint into fp32 `MultiSeatSpireStudent`.
    """
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing student checkpoint: {ckpt_path}")

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    fmt = str(ck.get("format", STUDENT_FORMAT))

    vocab = Vocab.load(str(vocab_dir / "vocab.json"))
    if "vocab_hash" in ck and int(ck["vocab_hash"]) != int(vocab.hash):
        raise ValueError(f"Checkpoint vocab_hash {ck['vocab_hash']} != live vocab.hash {vocab.hash}")
    catalog = Catalog.load(str(vocab_dir / "catalog.json"), vocab)

    tok_cfg_raw = ck.get("tokenizer_config")
    tok_cfg = build(TokenizerConfig, tok_cfg_raw) if tok_cfg_raw is not None else make_student_tokenizer_config()
    tok = Tokenizer(vocab, tok_cfg)

    stu_cfg_raw = ck.get("student_config")
    stu_cfg = StudentConfig.from_dict(stu_cfg_raw) if stu_cfg_raw is not None else StudentConfig()
    base = SpireToE2EStudent(tok.layout, catalog, stu_cfg)

    chosen_key, sd_raw = _resolve_weights_dict(ck, weights_key=weights_key)
    sd = {k.removeprefix("_orig_mod."): (v.float() if v.is_floating_point() else v) for k, v in sd_raw.items()}

    if fmt == MP_STUDENT_FORMAT:
        ms_raw = ck.get("multi_seat_config")
        if mp_cfg is None and isinstance(ms_raw, dict):
            valid_ms = {f.name for f in dataclasses.fields(MultiSeatConfig)}
            eff_mp_cfg = MultiSeatConfig(**{k: v for k, v in ms_raw.items() if k in valid_ms})
        else:
            eff_mp_cfg = mp_cfg or MultiSeatConfig()
        student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, eff_mp_cfg)
        student.load_mp_state_dict(sd, strict_base=True)
    elif fmt == STUDENT_FORMAT:
        base.load_state_dict(sd, strict=True)
        eff_mp_cfg = mp_cfg or MultiSeatConfig()
        student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, eff_mp_cfg)
    else:
        raise ValueError(f"Unsupported checkpoint format {fmt!r} (expected {STUDENT_FORMAT!r} or {MP_STUDENT_FORMAT!r})")

    student = student.to(torch.device(device))
    info = {
        "format": fmt,
        "weights_key": chosen_key,
        "base_params": sum(p.numel() for p in student.base_parameters()),
        "new_mp_params": sum(p.numel() for p in student.mp_parameters()),
        "total_params": sum(p.numel() for p in student.parameters()),
        "meta": ck.get("meta", {}),
    }
    return student, tok, vocab, catalog, info


def save_mp_student_ema_ckpt(
    out_path: Path,
    ema_net: MultiSeatSpireStudent,
    tok: Tokenizer,
    meta: dict[str, Any],
    *,
    bf16_weights: bool = True,
) -> None:
    """Atomically save a `MultiSeatSpireStudent` EMA checkpoint (`mp_spire_student/1`)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for k, v in ema_net.state_dict().items():
        kc = k.removeprefix("_orig_mod.")
        if bf16_weights and v.is_floating_point() and v.numel() >= 16384:
            sd[kc] = v.detach().cpu().to(torch.bfloat16)
        else:
            sd[kc] = v.detach().cpu().clone()
    payload = {
        "format": MP_STUDENT_FORMAT,
        "student_config": ema_net.base.cfg.to_dict(),
        "multi_seat_config": ema_net.mp_cfg.to_dict(),
        "tokenizer_config": dataclasses.asdict(tok.config),
        "vocab_hash": tok.vocab.hash,
        "vocab_registry": export_vocab_registry(tok.vocab),
        "state_dict": sd,
        "meta": meta,
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, out_path)


def save_mp_resume_state(
    out_path: Path,
    student: MultiSeatSpireStudent,
    ema_net: MultiSeatSpireStudent,
    opt: torch.optim.Optimizer,
    tok: Tokenizer,
    *,
    step: int,
    urows: int,
    next_milestone_idx: int,
    wall_s_accum: float,
    pool_stats: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Atomically save full FP32 student + EMA + optimizer + cursor state for exact resume."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "mp_m1_resume/1",
        "student_config": student.base.cfg.to_dict(),
        "multi_seat_config": student.mp_cfg.to_dict(),
        "tokenizer_config": dataclasses.asdict(tok.config),
        "vocab_hash": tok.vocab.hash,
        "student_state_dict": {k.removeprefix("_orig_mod."): v.detach().cpu() for k, v in student.state_dict().items()},
        "ema_state_dict": {k.removeprefix("_orig_mod."): v.detach().cpu() for k, v in ema_net.state_dict().items()},
        "optimizer_state_dict": opt.state_dict(),
        "step": int(step),
        "urows": int(urows),
        "next_milestone_idx": int(next_milestone_idx),
        "wall_s_accum": float(wall_s_accum),
        "pool_stats": dict(pool_stats),
        "extra": dict(extra or {}),
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, out_path)


# --------------------------------------------------------------------------- Teacher Banks (Legacy & Synthetic)


def apply_teacher_seat_cond(
    sample: Sample,
    *,
    seat_cond_mode: str,
    own_char_id: int,
    n_seats: int,
) -> Sample:
    """Apply SpireNet teacher seat-count & character conditioning matching `eval_mp_zeroshot.py`.

    - `"override_sp"` (default): forces `cond[1] = 1` and `cond[2:6] = [own_char_id, 0, 0, 0]`
      so 1-seat A10 specialist teachers keep in-distribution FiLM modulation while attending
      over all multi-seat tokens.
    - `"native"`: keeps `sample.cond` verbatim (`cond[1] = n_seats`, `cond[2:2+n_seats] = lineup`).
    """
    if seat_cond_mode not in ("override_sp", "native"):
        raise ValueError(f"invalid seat_cond_mode: {seat_cond_mode!r} (expected 'override_sp' or 'native')")
    if seat_cond_mode == "override_sp" and int(n_seats) > 1:
        cond = sample.cond.copy()
        cond[1] = 1
        cond[2] = int(own_char_id)
        cond[3:6] = 0
        sample.cond = cond
    return sample


class SpireNetTeacherBank:
    """Loads all 6 character-specific SpireNet v2.1 EMA teachers for single-frame calls."""

    def __init__(
        self,
        teacher_dir: Path,
        vocab_path: Path,
        catalog_path: Path,
        device: torch.device | str = "cpu",
        chars: Sequence[str] = CHARS,
        seat_cond_mode: str = "override_sp",
    ) -> None:
        from spire.evalpanel import load_policy_net

        if seat_cond_mode not in ("override_sp", "native"):
            raise ValueError(f"invalid seat_cond_mode: {seat_cond_mode!r}")
        self.dev = torch.device(device)
        self.use_cuda = self.dev.type == "cuda"
        self.seat_cond_mode = seat_cond_mode
        self.teachers: dict[str, Any] = {}
        self.tokenizers: dict[str, Tokenizer] = {}
        self._char_ids: dict[str, int] = {}
        for ch in chars:
            p = teacher_dir / TEACHER_FILENAMES[ch]
            assert p.exists(), f"Missing teacher checkpoint for {ch}: {p}"
            t_net, t_tok, _ver, _extra = load_policy_net(
                str(p),
                device=str(self.dev),
                weights="ema",
                vocab_path=str(vocab_path),
                catalog_path=str(catalog_path),
            )
            t_net.eval()
            for param in t_net.parameters():
                param.requires_grad_(False)
            self.teachers[ch] = t_net
            self.tokenizers[ch] = t_tok
            self._char_ids[ch] = int(t_tok.vocab["character"].index[ch])

    @torch.inference_mode()
    def __call__(
        self,
        char_name: str,
        frame: Frame,
        _student_sample: Sample,
        *,
        acting_seat: int = 0,
        frame_is_ego: bool = False,
    ) -> np.ndarray:
        from spire_coop.multiplayer.env.env_adapter import try_import_mp_env

        t_tok = self.tokenizers[char_name]
        t_net = self.teachers[char_name]
        mp_mod = try_import_mp_env()
        n_seats = int(frame.gvals[G.N_SEATS])

        f_work = frame
        ego_to_raw: tuple[int, ...] | None = None
        if (not frame_is_ego) and n_seats > 1 and mp_mod is not None and hasattr(mp_mod, "canonicalize_frame_for_seat"):
            f_work, ego_to_raw = mp_mod.canonicalize_frame_for_seat(
                frame,
                int(acting_seat),
                filter_actions_to_seat=True,
                strip_foreign_private=True,
                mend_key_id=resolve_mend_key_id(t_tok.vocab),
            )

        f_in = f_work
        if (not t_tok.config.structured_obs) or (not t_tok.config.public_inputs_v2):
            if mp_mod is not None and hasattr(mp_mod, "strip_frame_trailers"):
                f_in = mp_mod.strip_frame_trailers(
                    f_work,
                    keep_structured_refs=bool(t_tok.config.structured_obs),
                    keep_public_inputs_v2=bool(t_tok.config.public_inputs_v2),
                )

        tsamp = t_tok.encode(f_in)
        apply_teacher_seat_cond(
            tsamp,
            seat_cond_mode=self.seat_cond_mode,
            own_char_id=self._char_ids[char_name],
            n_seats=n_seats,
        )

        tb = t_tok.collate([tsamp])
        tb = {k: (v.to(self.dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in tb.items()}
        if self.use_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = t_net(tb)
        else:
            out = t_net(tb)
        ego_logits = out["logits"][0, : int(f_in.n_actions)].float().cpu().numpy()

        if ego_to_raw is not None:
            raw_logits = np.full(int(frame.n_actions), -np.inf, dtype=np.float32)
            for i_ego, i_raw in enumerate(ego_to_raw):
                if 0 <= i_raw < len(raw_logits):
                    raw_logits[i_raw] = ego_logits[i_ego]
            return raw_logits
        return ego_logits


class SyntheticTeacherBank:
    """Fast character-conditioned teacher for CPU smoke tests (no 6x19M checkpoints required)."""

    def __init__(self, chars: Sequence[str] = CHARS) -> None:
        self.char_bias = {ch: float(i) * 0.25 for i, ch in enumerate(chars)}

    def __call__(self, char_name: str, frame: Frame, _student_sample: Sample) -> np.ndarray:
        n_sh = int(frame.n_actions)
        acts = frame.table(Table.ACTIONS)
        logits = np.zeros(n_sh, dtype=np.float32)
        cb = self.char_bias.get(char_name, 0.0)
        for a in range(n_sh):
            verb = int(acts[a, ActionCol.VERB])
            tgt = int(acts[a, ActionCol.TGT_ROW])
            if verb == int(Verb.PLAY_CARD):
                logits[a] = (2.8 + cb) if tgt >= 0 else (1.2 - 0.1 * cb)
            elif verb == int(Verb.END_TURN):
                logits[a] = -1.5
            elif verb == int(Verb.PICK_OFFER_CARD):
                src_r = int(acts[a, ActionCol.SRC_ROW])
                pref = (src_r + int(round(cb * 4))) % 3
                logits[a] = 2.5 if pref == 0 else (0.5 if pref == 1 else -0.8)
            elif verb == int(Verb.SKIP):
                logits[a] = -1.2
            else:
                logits[a] = 0.0
        return logits


class SyntheticBatchedTeacherBank:
    """Fast batched synthetic teacher implementing `BatchedMpTeacherBank`'s interface for CPU tests."""

    def __init__(self, student_tok_cfg: TokenizerConfig, chars: Sequence[str] = CHARS) -> None:
        self.char_bias = {ch: float(i) * 0.25 for i, ch in enumerate(chars)}
        self._tok_cfg_dicts = {ch: dataclasses.asdict(student_tok_cfg) for ch in chars}

    def get_worker_teacher_tok_configs(self) -> dict[str, dict[str, Any]]:
        return dict(self._tok_cfg_dicts)

    def infer_batch(
        self,
        char_names: Sequence[str],
        s_samples: Sequence[Sample],
        t_samples: Sequence[Sample | None],
        n_seats_list: Sequence[int],
        n_actions_list: Sequence[int],
    ) -> list[np.ndarray]:
        del s_samples, t_samples, n_seats_list
        out: list[np.ndarray] = []
        for ch, na in zip(char_names, n_actions_list):
            cb = self.char_bias.get(ch, 0.0)
            arr = np.linspace(1.5 + cb, -1.0, max(1, int(na)), dtype=np.float32)[: int(na)]
            out.append(arr)
        return out

    def stats(self) -> dict[str, Any]:
        return {"hit_rate": 1.0, "total_graph_hits": 0, "total_sub_batches": 0, "synthetic": True}

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- Legacy Single-Process M1 Loop


@dataclass
class M1TrainConfig:
    total_updates: int = 30
    episodes_per_update: int = 4
    minibatch_size: int = 32
    lr: float = 3e-4
    lr_base: float | None = None  # If set, applies differential LR (lr for mp_params, lr_base for base_params)
    lr_min_ratio: float = 0.1
    warmup_steps: int = 5
    weight_decay: float = 1e-4
    ema_decay: float = 0.995
    jsd_beta: float = 0.5
    combat_weight: float = 1.0
    ooc_weight: float = 3.0
    max_grad_norm: float = 1.0
    policy_temp: float = 0.5
    comm_on_prob: float = 0.75
    n_seats_choices: tuple[int, ...] = (2, 3, 4)
    n_seats_probs: tuple[float, ...] | None = None
    aux_cfg: AuxScheduleConfig = AuxScheduleConfig()
    enable_wait: bool = False
    use_cycle_ban: bool = True
    mask_dominated_potion_discard: bool = False
    drop_aborted: bool = True
    seed: int = 20261207
    device: str = "cpu"
    bf16: bool = False
    log_path: Path | None = None


def _update_ema(student: MultiSeatSpireStudent, ema_shadow: dict[str, torch.Tensor], decay: float) -> None:
    with torch.no_grad():
        for k, v in student.state_dict().items():
            if v.is_floating_point() and "prior" not in k:
                ema_shadow[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
            else:
                ema_shadow[k].copy_(v.detach())


def build_differential_optimizer(
    student: MultiSeatSpireStudent,
    *,
    lr_new: float,
    lr_base: float,
    weight_decay: float = 1e-4,
    use_cuda: bool = False,
) -> torch.optim.AdamW:
    """Create AdamW with differential LR: `lr_new` (3e-4) for new multi-seat params, `lr_base` (5e-5) for 41M base."""
    new_params = [p for p in student.mp_parameters() if p.requires_grad]
    base_params = [p for p in student.base_parameters() if p.requires_grad]
    groups = [
        {"params": new_params, "lr": float(lr_new), "name": "mp_new"},
        {"params": base_params, "lr": float(lr_base), "name": "solo_base"},
    ]
    return torch.optim.AdamW(groups, weight_decay=float(weight_decay), fused=bool(use_cuda))


def run_m1_training(
    student: MultiSeatSpireStudent,
    tokenizer: Tokenizer,
    env: MpEnvProtocol,
    teacher_fn: Callable[[str, Frame, Sample], np.ndarray],
    cfg: M1TrainConfig,
) -> dict[str, Any]:
    """Run legacy single-process M1 multi-seat MOPD distillation loop (CPU smoke & unit tests)."""
    dev = torch.device(cfg.device)
    student = student.to(dev)
    use_cuda = dev.type == "cuda"
    use_bf16 = bool(cfg.bf16 and use_cuda)

    if cfg.lr_base is not None:
        opt = build_differential_optimizer(
            student, lr_new=cfg.lr, lr_base=cfg.lr_base, weight_decay=cfg.weight_decay, use_cuda=use_cuda
        )
    else:
        opt = torch.optim.AdamW(
            student.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            fused=use_cuda,
        )
    warmup = min(max(0, cfg.warmup_steps), max(1, cfg.total_updates // 5))

    def lr_lambda(s: int) -> float:
        if warmup > 0 and s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, cfg.total_updates - warmup))
        prog = min(1.0, max(0.0, prog))
        return cfg.lr_min_ratio + (1.0 - cfg.lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema_shadow: dict[str, torch.Tensor] = {
        k: v.detach().float().clone() for k, v in student.state_dict().items()
    }

    rng = np.random.default_rng(cfg.seed + 1337)
    history: list[dict[str, Any]] = []
    ep_cursor = 0
    t0 = time.perf_counter()

    log_fh = cfg.log_path.open("a", encoding="utf-8") if cfg.log_path is not None else None
    try:
        for step in range(1, cfg.total_updates + 1):
            rb = collect_mp_rollouts(
                env,
                student,
                tokenizer,
                n_episodes=cfg.episodes_per_update,
                n_seats_choices=cfg.n_seats_choices,
                n_seats_probs=cfg.n_seats_probs,
                aux_cfg=cfg.aux_cfg,
                comm_on_prob=cfg.comm_on_prob,
                policy_temp=cfg.policy_temp,
                teacher_fn=teacher_fn,
                device=dev,
                bf16=use_bf16,
                seed=cfg.seed + step * 9973,
                episode_id_start=ep_cursor,
                enable_wait=cfg.enable_wait,
                use_cycle_ban=cfg.use_cycle_ban,
                mask_dominated_potion_discard=cfg.mask_dominated_potion_discard,
                drop_aborted=cfg.drop_aborted,
            )
            ep_cursor += len(rb.episodes)
            steps = list(rb.steps)
            if not steps:
                continue

            order = rng.permutation(len(steps))
            student.train()
            opt.zero_grad(set_to_none=True)

            mbs = max(1, min(cfg.minibatch_size, len(steps)))
            chunks = [order[lo : lo + mbs] for lo in range(0, len(steps), mbs)]

            loss_sum = 0.0
            jsd_sum = 0.0
            agree_sum = 0.0
            tot_valid = 0
            tot_rep_masked = 0
            tot_excl_masked = 0
            tot_w = 0.0

            for ch_idx in chunks:
                chunk_steps: list[MpStepRecord] = [steps[int(i)] for i in ch_idx]
                seat_batch = tokenizer.collate([s.seat_sample for s in chunk_steps])
                seat_batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in seat_batch.items()}
                max_sh = int(seat_batch["act_mask"].shape[1])
                has_wait = any(s.seat_extras.wait_legal is not None for s in chunk_steps)
                mp_ex = collate_mp_extras(
                    [s.seat_extras for s in chunk_steps],
                    tokenizer.layout,
                    max_sh,
                    device=dev,
                    force_wait_slot=has_wait,
                )
                s_logits = student.policy(seat_batch, mp_ex, bf16=use_bf16)
                out = compute_mp_mopd_loss(
                    s_logits,
                    chunk_steps,
                    max_sh,
                    has_wait,
                    jsd_beta=cfg.jsd_beta,
                    combat_weight=cfg.combat_weight,
                    ooc_weight=cfg.ooc_weight,
                )
                if not torch.isfinite(out.loss):
                    raise FloatingPointError(f"Non-finite M1 loss at step {step}: {out.loss}")

                if out.n_valid > 0:
                    (out.loss / max(1, len(chunks))).backward()
                    w_val = float(out.weight_sum.item())
                    loss_sum += float(out.loss.item()) * w_val
                    jsd_sum += float(out.jsd_mean.item()) * out.n_valid
                    agree_sum += float(out.top1_agree.item()) * out.n_valid
                    tot_w += w_val
                tot_valid += out.n_valid
                tot_rep_masked += out.n_replaced_masked
                tot_excl_masked += out.n_mp_excl_masked

            grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm).item())
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite grad_norm at M1 step {step}: {grad_norm}")
            opt.step()
            sched.step()
            _update_ema(student, ema_shadow, cfg.ema_decay)

            rec = {
                "step": step,
                "loss": loss_sum / max(1e-8, tot_w) if tot_w > 0 else 0.0,
                "jsd": jsd_sum / max(1, tot_valid),
                "top1_agree": agree_sum / max(1, tot_valid),
                "grad_norm": grad_norm,
                "lr": float(sched.get_last_lr()[0]),
                "n_steps": len(steps),
                "n_valid": tot_valid,
                "n_replaced_masked": tot_rep_masked,
                "n_mp_excl_masked": tot_excl_masked,
                "rollout": rb.stats(),
            }
            history.append(rec)
            if log_fh is not None:
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    losses = [h["loss"] for h in history if h["n_valid"] > 0]
    k = max(1, min(5, len(losses) // 2)) if losses else 1
    return {
        "mode": "M1_MOPD",
        "updates": len(history),
        "wall_s": round(time.perf_counter() - t0, 3),
        "loss_first": float(np.mean(losses[:k])) if losses else 0.0,
        "loss_last": float(np.mean(losses[-k:])) if losses else 0.0,
        "agree_first": float(np.mean([h["top1_agree"] for h in history[:k]])) if history else 0.0,
        "agree_last": float(np.mean([h["top1_agree"] for h in history[-k:]])) if history else 0.0,
        "total_valid_steps": sum(h["n_valid"] for h in history),
        "total_replaced_masked": sum(h["n_replaced_masked"] for h in history),
        "total_mp_excl_masked": sum(h["n_mp_excl_masked"] for h in history),
        "history": history,
    }


# --------------------------------------------------------------------------- Full High-Throughput M1 Pool Trainer


def _parse_int_tuple(spec: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def _parse_float_tuple(spec: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in spec.split(",") if x.strip())


def run_m1_full(args: argparse.Namespace) -> int:
    """Full M1 multiplayer distillation training loop (G4 Blackwell or Mac CPU smoke)."""
    dev = torch.device(args.device)
    use_cuda = dev.type == "cuda"
    use_bf16 = bool(args.bf16 and use_cuda)
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_num_threads(1)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "train_mp_m1.jsonl"
    resume_state_path = ckpt_dir / "latest_resume_state.pt"

    if args.pid_file:
        pf = Path(args.pid_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(f"{os.getpid()}\n", encoding="utf-8")

    # Graceful SIGTERM flag (e.g. from g4_phase1_guard.py on 1050 CU floor)
    sigterm_received = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal sigterm_received
        sigterm_received = True

    signal.signal(signal.SIGTERM, _on_sigterm)

    vocab_dir = Path(args.vocab_dir)
    mp_cfg = MultiSeatConfig(
        comm_top_k=3,
        use_rel_seat=True,
        use_rel_intent_dmg=True,
        use_coop_screen=True,
        use_seat_count_film=True,
        use_comm=True,
        use_wait_action=False,  # M1 strictly disables WAIT
    )

    # 1. Load 41M solo student (or existing mp checkpoint) via from_solo_student
    t_boot0 = time.perf_counter()
    if args.student_ckpt:
        student, tok, _vocab, _catalog, ck_info = load_mp_student_from_ckpt(
            Path(args.student_ckpt),
            vocab_dir,
            mp_cfg=mp_cfg,
            weights_key=args.student_weights,
            device=dev,
        )
        print(
            f"[mp-m1] Loaded student from {args.student_ckpt} ({ck_info['format']}, key={ck_info['weights_key']}): "
            f"base={ck_info['base_params']/1e6:.2f}M + new_mp={ck_info['new_mp_params']/1e6:.2f}M "
            f"= {ck_info['total_params']/1e6:.2f}M",
            flush=True,
        )
    else:
        raise ValueError("--student-ckpt is required for full M1 runs (e.g. spire_student_ema_41.0M_bf16.pt)")

    student.base.bag_atomic = use_cuda
    ema_net = copy.deepcopy(student).to(dev)
    ema_net.eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    # 2. Differential AdamW optimizer (3e-4 new, 5e-5 base)
    opt = build_differential_optimizer(
        student,
        lr_new=float(args.lr_new),
        lr_base=float(args.lr_base),
        weight_decay=float(args.weight_decay),
        use_cuda=use_cuda,
    )

    # 3. Optional resume from latest_resume_state.pt
    step = 0
    urows = 0
    next_milestone_idx = 1
    wall_s_accum = 0.0
    resumed = False
    resume_path = Path(args.resume_ckpt) if args.resume_ckpt else None
    if resume_path is not None and resume_path.is_file():
        rck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if int(rck.get("vocab_hash", tok.vocab.hash)) != int(tok.vocab.hash):
            raise ValueError("Resume checkpoint vocab_hash mismatch!")
        student.load_state_dict(rck["student_state_dict"], strict=True)
        ema_net.load_state_dict(rck["ema_state_dict"], strict=True)
        opt.load_state_dict(rck["optimizer_state_dict"])
        step = int(rck["step"])
        urows = int(rck["urows"])
        next_milestone_idx = int(rck.get("next_milestone_idx", max(1, (urows // max(1, int(args.milestone_urows))) + 1)))
        wall_s_accum = float(rck.get("wall_s_accum", 0.0))
        resumed = True
        print(
            f"[mp-m1] RESUMED from {resume_path}: step={step} urows={urows:,} "
            f"next_milestone={next_milestone_idx * args.milestone_urows:,}",
            flush=True,
        )

    # 4. Load 6 SpireNet teachers via shared_pool_teacher_graph.py (or synthetic teachers for Mac quick smoke)
    if args.synthetic_teachers:
        teacher_bank: Any = SyntheticBatchedTeacherBank(tok.config)
        print("[mp-m1] Using SyntheticBatchedTeacherBank (smoke/test mode)", flush=True)
    else:
        b_batches = _parse_int_tuple(args.teacher_bucket_batches) if args.teacher_bucket_batches else None
        teacher_bank = BatchedMpTeacherBank(
            teacher_dir=Path(args.teacher_dir),
            vocab_dir=vocab_dir,
            device=dev,
            seat_cond_mode=args.teacher_seat_cond_mode,
            use_graph=(bool(args.use_teacher_graph) and use_cuda),
            max_batch=int(args.teacher_graph_max_batch),
            bucket_batches=b_batches,
            dtype=torch.bfloat16 if use_bf16 else torch.float32,
            split_tok=int(args.teacher_split_tok),
            async_h2d=use_cuda,
        )
        print(
            f"[mp-m1] Loaded 6 SpireNet teachers (cond={args.teacher_seat_cond_mode}, "
            f"graph={bool(args.use_teacher_graph and use_cuda)}, max_batch={args.teacher_graph_max_batch}) "
            f"in {time.perf_counter() - t_boot0:.1f}s",
            flush=True,
        )

    # 5. Start multiprocess MpEnvPool
    seat_choices = _parse_int_tuple(args.seat_choices)
    seat_probs = _parse_float_tuple(args.seat_probs)
    assert len(seat_choices) == len(seat_probs), "seat-choices and seat-probs must have equal length"

    panel_dirs = tuple(
        p for p in (
            Path(args.panel_dir) if args.panel_dir else None,
            default_coop_panels_dir(),
            default_coop_panels_dir(),
        )
        if p is not None and p.is_dir()
    )
    pool_cfg = MpPoolConfig(
        host_cmd=str(args.host_cmd),
        vocab_dir=vocab_dir,
        panel_dirs=panel_dirs,
        n_workers=int(args.workers),
        envs_per_worker=int(args.envs_per_worker),
        n_seats_choices=seat_choices,
        n_seats_probs=seat_probs,
        comm_on_prob=float(args.comm_on_prob),
        enable_wait=False,
        ascension=int(args.ascension),
        flags=int(args.flags),
        max_host_steps=int(args.max_host_steps),
        use_cycle_ban=(not bool(args.no_cycle_ban)),
        mask_dominated_potion_discard=bool(args.mask_dominated_potion_discard),
        skip_forced_single=(not bool(args.no_skip_forced)),
        stagger_sec=float(args.stagger_sec),
        worker_timeout_sec=float(args.worker_timeout_sec),
        drop_aborted_mode=str(args.drop_aborted_mode),
        seed=int(args.seed) + (step * 9973 if resumed else 0),
    )

    pool = MpEnvPool(pool_cfg, tok, teacher_bank.get_worker_teacher_tok_configs())
    print(
        f"[mp-m1] MpEnvPool READY: {args.workers}w x {args.envs_per_worker}e = "
        f"{args.workers * args.envs_per_worker} concurrent games | seats={seat_choices}@{seat_probs} | "
        f"comm_on={args.comm_on_prob:.2f} | wait=False | helper=False | packed={args.packed} | "
        f"mask_dom_pot={args.mask_dominated_potion_discard} | drop_mode={args.drop_aborted_mode}",
        flush=True,
    )

    # Schedule planning
    target_urows = int(args.target_urows)
    batch_urows = int(args.batch_urows)
    total_steps_est = max(1, math.ceil(target_urows / max(1, batch_urows)))
    if args.max_steps > 0:
        max_step_cap = step + int(args.max_steps)
    else:
        max_step_cap = 0
    warmup_steps = int(args.warmup_steps) if args.warmup_steps >= 0 else max(1, int(round(total_steps_est * float(args.warmup_frac))))
    lr_new_min = float(args.lr_new) * float(args.lr_min_ratio)
    lr_base_min = float(args.lr_base) * float(args.lr_min_ratio)

    rng = np.random.default_rng(int(args.seed) + 4242 + step)
    t_run0 = time.perf_counter()
    last_save_t = t_run0
    consec_zero_valid = 0

    # Steady-state throughput logger (step 10 -> 25; NEVER aborts on throughput — logs only!)
    tp_anchor_step = step + 10 if resumed else 10
    tp_end_step = step + 25 if resumed else 25
    tp_anchor_t: float | None = None
    tp_anchor_urows = 0
    tp_logged = False

    def _save_milestone(tag_m: float) -> Path:
        mp_path = ckpt_dir / f"mp_student_ema_{tag_m:.1f}M_bf16.pt"
        save_mp_student_ema_ckpt(
            mp_path,
            ema_net,
            tok,
            meta={
                "step": step,
                "urows": urows,
                "milestone_m": round(tag_m, 2),
                "wall_s": round(wall_s_accum + (time.perf_counter() - t_run0), 1),
                "seat_choices": list(seat_choices),
                "seat_probs": list(seat_probs),
                "comm_on_prob": float(args.comm_on_prob),
                "lr_new": float(args.lr_new),
                "lr_base": float(args.lr_base),
                "teacher_seat_cond_mode": str(args.teacher_seat_cond_mode),
                "init_ckpt": str(args.student_ckpt),
            },
            bf16_weights=True,
        )
        print(f"[mp-m1] SAVED MILESTONE {tag_m:.1f}M -> {mp_path}", flush=True)
        return mp_path

    log_fh = jsonl_path.open("a", encoding="utf-8")
    try:
        while urows < target_urows:
            if max_step_cap > 0 and step >= max_step_cap:
                break
            if sigterm_received:
                print(f"[mp-m1] SIGTERM received at step={step} urows={urows:,}; saving resume state...", flush=True)
                save_mp_resume_state(
                    resume_state_path,
                    student,
                    ema_net,
                    opt,
                    tok,
                    step=step,
                    urows=urows,
                    next_milestone_idx=next_milestone_idx,
                    wall_s_accum=wall_s_accum + (time.perf_counter() - t_run0),
                    pool_stats=pool.stats,
                )
                return 0

            t_step0 = time.perf_counter()
            items: list[MpTrainItem] = pool.collect_items(
                batch_urows,
                student,
                teacher_bank,
                device=dev,
                bf16=use_bf16,
                policy_temp=float(args.policy_temp),
                use_packed=bool(args.packed),
                max_workers_per_batch=int(args.max_workers_per_batch) if args.max_workers_per_batch > 0 else None,
                shuffle_reservoir_mult=int(args.shuffle_reservoir_mult),
            )
            t_roll_s = time.perf_counter() - t_step0

            # Differential Cosine LR update
            cur_lr_new = cosine_lr(step, total_steps_est, warmup_steps, float(args.lr_new), lr_new_min)
            cur_lr_base = cosine_lr(step, total_steps_est, warmup_steps, float(args.lr_base), lr_base_min)
            opt.param_groups[0]["lr"] = cur_lr_new
            opt.param_groups[1]["lr"] = cur_lr_base

            # Learner update over collected batch (accumulated over micro-batches)
            t_learn0 = time.perf_counter()
            order = rng.permutation(len(items))
            mbs = max(1, min(int(args.micro_bs), len(items)))
            chunks = [order[lo : lo + mbs] for lo in range(0, len(items), mbs)]

            student.train()
            opt.zero_grad(set_to_none=True)

            loss_w_sum = 0.0
            tot_w = 0.0
            jsd_sum = 0.0
            jsd_cmb_sum = 0.0
            jsd_ooc_sum = 0.0
            cmb_valid_cnt = 0
            ooc_valid_cnt = 0
            agree_sum = 0.0
            tot_valid = 0
            tot_excl = 0
            tot_low_sup = 0

            # First count valid chunks so gradient accumulation scales cleanly
            n_chunks = max(1, len(chunks))
            for ch_idx in chunks:
                ch_items = [items[int(i)] for i in ch_idx]
                seat_batch = batch_to_device(
                    tok.collate([it.seat_sample for it in ch_items], pin_memory=use_cuda), dev, non_blocking=use_cuda
                )
                max_sh = int(seat_batch["act_mask"].shape[1])
                mp_ex = collate_mp_extras(
                    [it.seat_extras for it in ch_items],
                    tok.layout,
                    max_sh,
                    device=dev,
                    force_wait_slot=False,
                )
                if args.packed:
                    s_logits, _, _ = forward_mp_student_packed(student, seat_batch, mp_ex, bf16=use_bf16)
                else:
                    s_logits = student.policy(seat_batch, mp_ex, bf16=use_bf16)

                out = compute_mp_mopd_loss(
                    s_logits,
                    ch_items,
                    max_sh,
                    has_wait_slot=False,
                    jsd_beta=float(args.jsd_beta),
                    combat_weight=float(args.combat_weight),
                    ooc_weight=float(args.ooc_weight),
                )
                if not torch.isfinite(out.loss):
                    raise FloatingPointError(f"CRASH: Non-finite M1 loss at step={step + 1}: {out.loss}")

                if out.n_valid > 0:
                    (out.loss / n_chunks).backward()
                    w_val = float(out.weight_sum.item())
                    loss_w_sum += float(out.loss.item()) * w_val
                    tot_w += w_val
                    jsd_sum += float(out.jsd_mean.item()) * out.n_valid
                    agree_sum += float(out.top1_agree.item()) * out.n_valid
                    n_ooc_c = sum(1 for it in ch_items if it.is_ooc and (not it.mp_exclusive_decision))
                    n_cmb_c = max(0, out.n_valid - n_ooc_c)
                    jsd_cmb_sum += float(out.jsd_combat.item()) * n_cmb_c
                    jsd_ooc_sum += float(out.jsd_ooc.item()) * n_ooc_c
                    cmb_valid_cnt += n_cmb_c
                    ooc_valid_cnt += n_ooc_c
                tot_valid += out.n_valid
                tot_excl += out.n_mp_excl_masked
                tot_low_sup += out.n_low_support_masked

            if tot_valid == 0:
                consec_zero_valid += 1
                if consec_zero_valid >= 5:
                    raise RuntimeError(f"CRASH: {consec_zero_valid} consecutive steps had 0 valid distillation rows!")
                opt.zero_grad(set_to_none=True)
                grad_norm = 0.0
            else:
                consec_zero_valid = 0
                grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), float(args.max_grad_norm)).item())
                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f"CRASH: Non-finite grad_norm at step={step + 1}: {grad_norm}")
                opt.step()
                ema_update_foreach(ema_net, student, float(args.ema_decay))

            t_learn_s = time.perf_counter() - t_learn0
            t_step_s = time.perf_counter() - t_step0

            step += 1
            urows += tot_valid
            wall_now = wall_s_accum + (time.perf_counter() - t_run0)
            step_ups = tot_valid / max(1e-6, t_step_s)
            total_ups = urows / max(1e-6, wall_now)

            # Throughput snapshot logging (step 10 -> 25; NEVER aborts on throughput!)
            if (not tp_logged) and step == tp_anchor_step:
                tp_anchor_t = time.perf_counter()
                tp_anchor_urows = urows
            elif (not tp_logged) and tp_anchor_t is not None and step >= tp_end_step:
                dt_tp = max(1e-6, time.perf_counter() - tp_anchor_t)
                steady_ups = (urows - tp_anchor_urows) / dt_tp
                tp_rep = {
                    "anchor_step": tp_anchor_step,
                    "end_step": step,
                    "steady_urows": urows - tp_anchor_urows,
                    "steady_sec": round(dt_tp, 2),
                    "steady_ups": round(steady_ups, 2),
                    "teacher_stats": teacher_bank.stats(),
                    "pool_stats": dict(pool.stats),
                    "host_ram_gb": get_host_ram_gb(),
                }
                (out_dir / "throughput_check.json").write_text(json.dumps(tp_rep, indent=2), encoding="utf-8")
                print(
                    f"[mp-m1] THROUGHPUT SNAPSHOT (step {tp_anchor_step}->{step}): "
                    f"steady={steady_ups:.1f} u/s | teacher_hit={100*tp_rep['teacher_stats']['hit_rate']:.1f}% | "
                    f"ram={tp_rep['host_ram_gb']}GB (log-only, never aborts on speed)",
                    flush=True,
                )
                tp_logged = True

            # Seat, comm, and per-category excluded action counts in this batch
            seat_hist = {s: sum(1 for it in items if it.n_seats == s) for s in (1, 2, 3, 4)}
            mp_cnt = sum(1 for it in items if it.n_seats > 1)
            comm_on_cnt = sum(1 for it in items if it.n_seats > 1 and it.comm_on)
            excl_actions = {
                "mend": sum(int(it.excl_mend_actions) for it in items),
                "mp_card": sum(int(it.excl_mp_card_actions) for it in items),
                "ally_target": sum(int(it.excl_ally_target_actions) for it in items),
                "vote": sum(int(it.excl_vote_actions) for it in items),
            }
            excl_actions_total = sum(excl_actions.values())

            rec = {
                "step": step,
                "urows": urows,
                "wall_s": round(wall_now, 2),
                "step_s": round(t_step_s, 3),
                "roll_s": round(t_roll_s, 3),
                "learn_s": round(t_learn_s, 3),
                "step_ups": round(step_ups, 2),
                "total_ups": round(total_ups, 2),
                "loss": round(loss_w_sum / max(1e-8, tot_w), 5) if tot_w > 0 else 0.0,
                "jsd": round(jsd_sum / max(1, tot_valid), 5),
                "jsd_combat": round(jsd_cmb_sum / max(1, cmb_valid_cnt), 5),
                "jsd_ooc": round(jsd_ooc_sum / max(1, ooc_valid_cnt), 5),
                "top1_agree": round(agree_sum / max(1, tot_valid), 4),
                "grad_norm": round(grad_norm, 4),
                "lr_new": cur_lr_new,
                "lr_base": cur_lr_base,
                "n_items": len(items),
                "n_valid": tot_valid,
                "n_mp_excl_masked": tot_excl,
                "n_low_sup": tot_low_sup,
                "excl_actions": excl_actions,
                "excl_actions_total": excl_actions_total,
                "seat_hist": seat_hist,
                "comm_on_mp_frac": round(comm_on_cnt / max(1, mp_cnt), 3) if mp_cnt else 0.0,
                "episodes_completed": int(pool.stats["episodes_completed"]),
                "episodes_dropped": int(pool.stats["episodes_dropped"]),
                "episodes_won": int(pool.stats["episodes_won"]),
                "teacher_hit_rate": teacher_bank.stats().get("hit_rate", 0.0),
                "ram_gb": get_host_ram_gb(),
            }
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()

            if step % max(1, int(args.log_every)) == 0 or step <= 5:
                print(
                    f"[mp-m1 step={step:4d} urows={urows:8,d}] loss={rec['loss']:.4f} jsd={rec['jsd']:.4f} "
                    f"agree={100*rec['top1_agree']:.1f}% gnorm={rec['grad_norm']:.2f} "
                    f"lr={cur_lr_new:.1e}/{cur_lr_base:.1e} | {step_ups:.1f} u/s "
                    f"(roll={t_roll_s:.2f}s learn={t_learn_s:.2f}s) | "
                    f"excl_act={excl_actions_total}(mend={excl_actions['mend']},mp={excl_actions['mp_card']},"
                    f"ally={excl_actions['ally_target']},vote={excl_actions['vote']}) | "
                    f"seats={seat_hist} comm={100*rec['comm_on_mp_frac']:.0f}% | "
                    f"ep={rec['episodes_completed']} drop={rec['episodes_dropped']} "
                    f"t_hit={100*rec['teacher_hit_rate']:.0f}%",
                    flush=True,
                )

            # Milestones every --milestone-urows (default 2M)
            if int(args.milestone_urows) > 0:
                while urows >= next_milestone_idx * int(args.milestone_urows):
                    tag_m = (next_milestone_idx * int(args.milestone_urows)) / 1e6
                    _save_milestone(tag_m)
                    save_mp_resume_state(
                        resume_state_path,
                        student,
                        ema_net,
                        opt,
                        tok,
                        step=step,
                        urows=urows,
                        next_milestone_idx=next_milestone_idx + 1,
                        wall_s_accum=wall_now,
                        pool_stats=pool.stats,
                    )
                    next_milestone_idx += 1
                    last_save_t = time.perf_counter()

            # Periodic resume checkpoint save
            if float(args.save_every_sec) > 0 and (time.perf_counter() - last_save_t) >= float(args.save_every_sec):
                save_mp_resume_state(
                    resume_state_path,
                    student,
                    ema_net,
                    opt,
                    tok,
                    step=step,
                    urows=urows,
                    next_milestone_idx=next_milestone_idx,
                    wall_s_accum=wall_now,
                    pool_stats=pool.stats,
                )
                last_save_t = time.perf_counter()

        # Final save on clean completion
        final_wall = wall_s_accum + (time.perf_counter() - t_run0)
        save_mp_resume_state(
            resume_state_path,
            student,
            ema_net,
            opt,
            tok,
            step=step,
            urows=urows,
            next_milestone_idx=next_milestone_idx,
            wall_s_accum=final_wall,
            pool_stats=pool.stats,
        )
        final_ckpt = ckpt_dir / "mp_student_ema_final_bf16.pt"
        save_mp_student_ema_ckpt(
            final_ckpt,
            ema_net,
            tok,
            meta={
                "step": step,
                "urows": urows,
                "wall_s": round(final_wall, 1),
                "seat_choices": list(seat_choices),
                "seat_probs": list(seat_probs),
                "comm_on_prob": float(args.comm_on_prob),
                "init_ckpt": str(args.student_ckpt),
            },
            bf16_weights=True,
        )
        summary = {
            "status": "DONE",
            "step": step,
            "urows": urows,
            "wall_s": round(final_wall, 2),
            "avg_ups": round(urows / max(1e-6, final_wall), 2),
            "final_ckpt": str(final_ckpt),
            "resume_ckpt": str(resume_state_path),
            "teacher_stats": teacher_bank.stats(),
            "pool_stats": dict(pool.stats),
        }
        (out_dir / "train_mp_m1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[mp-m1] DONE: {json.dumps(summary)}", flush=True)
        return 0
    except BaseException as exc:
        crash_rep = {
            "status": "CRASH",
            "step": step,
            "urows": urows,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": round(wall_s_accum + (time.perf_counter() - t_run0), 2),
        }
        try:
            (out_dir / "crash.json").write_text(json.dumps(crash_rep, indent=2), encoding="utf-8")
        except Exception:
            pass
        print(f"[mp-m1] CRASH at step={step} urows={urows:,}: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        log_fh.close()
        pool.close()
        teacher_bank.close()


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M1 Multi-Seat MOPD Trainer (Full G4 Pool Run or CPU Synthetic Smoke)")
    ap.add_argument("--smoke", action="store_true", help="Run tiny single-process CPU synthetic smoke test")
    # Paths
    ap.add_argument(
        "--student-ckpt",
        type=str,
        default=os.environ.get("SPIRE_SOLO_CKPT", ""),
        help="Init checkpoint (41M solo spire_e2e_student/1 OR mp_spire_student/1)",
    )
    ap.add_argument("--student-weights", choices=("auto", "state_dict", "ema", "model"), default="auto")
    ap.add_argument("--resume-ckpt", type=str, default="", help="Optional latest_resume_state.pt to resume from")
    ap.add_argument("--teacher-dir", type=str, default=str(default_teacher_dir()))
    ap.add_argument("--vocab-dir", type=Path, default=default_vocab_path().parent)
    ap.add_argument("--panel-dir", type=str, default=str(default_spirenet_panels_dir()))
    ap.add_argument("--host-cmd", type=str, default=default_host_cmd())
    ap.add_argument("--out-dir", type=str, default=str(default_output_dir("mp_m1")))
    ap.add_argument("--pid-file", type=str, default="")
    # Pool & env mix
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--envs-per-worker", type=int, default=6)
    ap.add_argument("--max-workers-per-batch", type=int, default=0, help="0=drain all ready workers")
    ap.add_argument("--stagger-sec", type=float, default=0.15)
    ap.add_argument("--worker-timeout-sec", type=float, default=180.0)
    ap.add_argument("--seat-choices", type=str, default="1,2,3,4")
    ap.add_argument("--seat-probs", type=str, default="0.10,0.30,0.30,0.30")
    ap.add_argument("--comm-on-prob", type=float, default=0.75)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--flags", type=int, default=15131)
    ap.add_argument("--max-host-steps", type=int, default=8000)
    ap.add_argument("--drop-aborted-mode", choices=("episode", "stream"), default="episode")
    ap.add_argument("--no-cycle-ban", action="store_true")
    ap.add_argument(
        "--mask-dominated-potion-discard",
        action="store_true",
        default=False,
        help="Mask strictly dominated DISCARD_POTION actions in student per-seat CycleBan (default OFF; matches SILENT/FOOL teachers)",
    )
    ap.add_argument("--no-skip-forced", action="store_true")
    # Teacher Graph
    ap.add_argument("--teacher-seat-cond-mode", choices=("override_sp", "native"), default="override_sp")
    ap.add_argument("--use-teacher-graph", action="store_true", default=False)
    ap.add_argument("--teacher-graph-max-batch", type=int, default=128)
    ap.add_argument("--teacher-bucket-batches", type=str, default="")
    ap.add_argument("--teacher-split-tok", type=int, default=80)
    ap.add_argument("--synthetic-teachers", action="store_true", help="Use fast synthetic teachers (Mac smoke only)")
    # Training hyperparams
    ap.add_argument("--target-urows", type=int, default=6_000_000)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps (for smoke)")
    ap.add_argument("--batch-urows", type=int, default=2048)
    ap.add_argument(
        "--shuffle-reservoir-mult",
        type=int,
        default=1,
        help="Reservoir size multiplier before swap-pop random sampling without replacement (1=legacy FIFO; e.g. 16 for ~32k reservoir)",
    )
    ap.add_argument("--micro-bs", type=int, default=128)
    ap.add_argument("--lr-new", type=float, default=3e-4)
    ap.add_argument("--lr-base", type=float, default=5e-5)
    ap.add_argument("--lr-min-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=-1, help="-1 => 5% of total steps")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--jsd-beta", type=float, default=0.5)
    ap.add_argument("--combat-weight", type=float, default=1.0)
    ap.add_argument("--ooc-weight", type=float, default=3.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--policy-temp", type=float, default=0.5)
    # System & checkpointing
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--packed", dest="packed", action="store_true", default=True)
    ap.add_argument("--no-packed", dest="packed", action="store_false")
    ap.add_argument("--milestone-urows", type=int, default=2_000_000)
    ap.add_argument("--save-every-sec", type=float, default=540.0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261208)
    # Legacy --smoke args
    ap.add_argument("--updates", type=int, default=25)
    ap.add_argument("--episodes-per-update", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    if args.smoke:
        torch.set_num_threads(1)
        vocab = Vocab.load(str(args.vocab_dir / "vocab.json"))
        catalog = Catalog.load(str(args.vocab_dir / "catalog.json"), vocab)
        tok = Tokenizer(vocab, make_student_tokenizer_config())
        scfg = StudentConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            ffn=128,
            head_hidden=64,
            value_layers=1,
            d_id=64,
            d_static=32,
            promote_powers=True,
            use_clean_mech=False,
            use_structured_obs=False,
            use_public_inputs_v2=False,
        )
        base = SpireToE2EStudent(tok.layout, catalog, scfg)
        student = MultiSeatSpireStudent.from_solo_student(base, tok.layout, MultiSeatConfig())
        env = SyntheticMpEnv(vocab, max_steps=16, include_ooc_votes=True)
        teacher_fn = SyntheticTeacherBank()
        m1_cfg = M1TrainConfig(
            total_updates=args.updates,
            episodes_per_update=args.episodes_per_update,
            minibatch_size=32,
            lr=args.lr,
            aux_cfg=CLEAN_AUX_CFG,
            enable_wait=False,
            device=args.device,
            seed=args.seed,
        )
        res = run_m1_training(student, tok, env, teacher_fn, m1_cfg)
        print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
        return 0

    return run_m1_full(args)


__all__ = [
    "M1TrainConfig",
    "MP_STUDENT_FORMAT",
    "SpireNetTeacherBank",
    "SyntheticBatchedTeacherBank",
    "SyntheticTeacherBank",
    "TEACHER_FILENAMES",
    "apply_teacher_seat_cond",
    "build_differential_optimizer",
    "load_mp_student_from_ckpt",
    "run_m1_full",
    "run_m1_training",
    "save_mp_resume_state",
    "save_mp_student_ema_ckpt",
]

if __name__ == "__main__":
    raise SystemExit(main())
