"""Multiprocess `MpEnvPool` + Batched GPU Teacher/Student Collector for M1 Multiplayer MOPD.

Reuses single-player G4 patterns (import-only; zero edits to `feature_redesign/` or `g4_opt/`):
  - `mopd_sh/feature_redesign/shared_pool_teacher_graph.py`: `SharedGraphPool` + `SharedPoolFixedBucketTeacherRunner`
  - `mopd_sh/g4_opt/fast_worker_ipc.py`: `teacher_matches_student_encode`, `is_forced_single_legal`
  - `mopd_sh/feature_redesign/train_spire_e2e_mopd.py`: `load_excluded_seed_ints`, `sample_actions_gpu`, `batch_to_device`
  - `mopd_sh/multiplayer/train/mp_packed_student.py`: `forward_mp_student_packed`, `teacher_probs_from_logits_nosync`
  - `mopd_sh/multiplayer/train/probe_mp_buckets.py`: `mp_teacher_buckets`

Key M1 guarantees:
  - `enable_wait=False` and `HelperAiConfig(enabled=False)` (no double perturbation, `p_current=1.0`).
  - Seat mix `1/2/3/4` at `10%/30%/30%/30%`, `comm_enabled` ON for 75% of multi-seat games (strictly passed to `env.reset`).
  - Per-seat `CycleBan` inside every worker (no deadlock loops; auto-steps forced 1-legal-action frames).
  - Strict eval-seed isolation: excludes `spirenet/eval/panels`, `mopd_sh/panels`, `mopd_sh/multiplayer/panels`,
    the `[2^60, 2^61)` multiplayer panel band, and the reserved `3000000` band.
  - Strict `ABORTED` / `OVERFLOW` / `ERROR` episode dropping (buffered per-slot in `episode` mode, or immediate
    discard of aborted buffers in `stream` mode for short smoke runs).
  - Crash detector: immediately surfaces worker exceptions, unexpected worker exit, or hung IPC timeout.
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"

import numpy as np
import torch

from spire.schema import G
from spire.tokenize import CYCLE_BAN_SLOTS, BatchShape, Sample, SampleBlock, Tokenizer, TokenizerConfig
from spire.train import build
from spire.vocab import Catalog, Vocab

from spire_coop.runtime.fast_worker_ipc import is_forced_single_legal, teacher_matches_student_encode
from spire_coop.runtime.shared_teacher_graph import (
    TEACHER_FILENAMES,
    SharedGraphPool,
    SharedPoolFixedBucketTeacherRunner,
)
from spire_coop.solo.distill.trainer import (
    batch_to_device,
    build_legal_mask_from_samples,
    load_excluded_seed_ints,
    sample_actions_gpu,
)
from spire_coop.multiplayer.env.env_adapter import (
    AUX_CURRENT,
    AUX_OLD_CKPT,
    AuxScheduleConfig,
    CHARS,
    CLEAN_AUX_CFG,
    EXCL_CATEGORIES,
    SeatRoleSpec,
    WAIT_ACTION,
    _private_snapshots_to_comm_options,
    detect_mp_exclusive,
    detect_mp_exclusive_detailed,
    resolve_mend_key_id,
    resolve_mp_only_card_ids,
    sample_episode_roles,
    select_action_with_aux,
)
from spire_coop.models.mp_packed import forward_mp_student_packed
from spire_coop.multiplayer.distill.rollout import (
    DEFAULT_M2_AUX_CFG,
    OldCkptPool,
    apply_wait_logit_bias,
    build_mp_legal_mask,
    is_clean_aux_cfg,
    make_aux_schedule_config,
)
from spire_coop.models.mp_student import (
    COMM_MODE_OFF,
    COMM_MODE_ON,
    COMM_MODE_SOLO,
    CommPrivateOption,
    MultiSeatSpireStudent,
    SingleSeatExtras,
    collate_mp_extras,
)
from spire_coop.runtime.shared_teacher_graph import mp_teacher_buckets


# Disjoint seed safety bounds: NEVER touch [3_000_000, 3_010_000) or >= 2^55 (picks / mp panels)
_RESERVED_3M_LO = 3_000_000
_RESERVED_3M_HI = 3_010_000
_TRAIN_SEED_LO = 10_000
_TRAIN_SEED_HI = (1 << 50) - 1


def load_all_excluded_mp_seeds(panel_dirs: Sequence[Path]) -> set[int]:
    """Load all excluded seed wire-ints across single-player & multiplayer eval panels."""
    from spire.actor import canonical_seed, seed_to_wire

    excluded: set[int] = set()
    for pdir in panel_dirs:
        if not pdir.is_dir():
            continue
        excluded.update(load_excluded_seed_ints(pdir))
        for fp in sorted(pdir.glob("*.json")):
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            for ep in d.get("episodes", []):
                if isinstance(ep, dict):
                    if "wire_int" in ep:
                        excluded.add(int(ep["wire_int"]))
                    if "seed" in ep and isinstance(ep["seed"], str):
                        try:
                            excluded.add(int(seed_to_wire(canonical_seed(ep["seed"]))))
                        except Exception:
                            pass
    return excluded


def sample_safe_mp_train_seed(rng: np.random.Generator, excluded: set[int]) -> int:
    """Sample a training seed strictly disjoint from all eval panels, [2^55, 2^61), and 3000000 band."""
    while True:
        x = int(rng.integers(_TRAIN_SEED_LO, _TRAIN_SEED_HI, dtype=np.int64))
        if _RESERVED_3M_LO <= x < _RESERVED_3M_HI:
            continue
        if x in excluded:
            continue
        return x


def _clone_sample_with_override_sp(sample: Sample, own_char_id: int, n_seats: int, seat_cond_mode: str) -> Sample:
    """Shallow-copy `sample` and apply `override_sp` `cond` when `n_seats > 1` (zero array copy except 6-int cond)."""
    if seat_cond_mode != "override_sp" or int(n_seats) <= 1:
        return sample
    s_copy = copy.copy(sample)
    cond = sample.cond.copy()
    cond[1] = 1
    cond[2] = int(own_char_id)
    cond[3:6] = 0
    s_copy.cond = cond
    return s_copy


# --------------------------------------------------------------------------- Batched GPU Teacher Bank


class BatchedMpTeacherBank:
    """6 Co-Resident SpireNet Teachers using `shared_pool_teacher_graph.py` with 4-seat fixed buckets.

    On CUDA with `use_graph=True`: creates ONE `SharedGraphPool` and 6 `SharedPoolFixedBucketTeacherRunner`s
    using `mp_teacher_buckets(max_batch=...)` (zero runtime captures, zero evictions, eager fallback on rare
    oversized batches). On CPU or `use_graph=False`: runs clean eager batched inference.
    """

    def __init__(
        self,
        teacher_dir: Path,
        vocab_dir: Path,
        *,
        device: torch.device | str = "cpu",
        chars: Sequence[str] = CHARS,
        seat_cond_mode: str = "override_sp",
        use_graph: bool = True,
        max_batch: int = 128,
        bucket_batches: Sequence[int] | None = None,
        buckets: Sequence[BatchShape] | None = None,
        dtype: torch.dtype = torch.bfloat16,
        split_tok: int = 80,
        async_h2d: bool = True,
    ) -> None:
        from spire.model import ModelConfig, SpireNet

        if seat_cond_mode not in ("override_sp", "native"):
            raise ValueError(f"invalid seat_cond_mode: {seat_cond_mode!r}")

        self.dev = torch.device(device)
        self.use_cuda = self.dev.type == "cuda"
        self.seat_cond_mode = seat_cond_mode
        self.chars = tuple(chars)
        self.vocab = Vocab.load(str(vocab_dir / "vocab.json"))
        self.catalog = Catalog.load(str(vocab_dir / "catalog.json"), self.vocab)

        self.nets: dict[str, SpireNet] = {}
        self.tokenizers: dict[str, Tokenizer] = {}
        self.tok_cfg_dicts: dict[str, dict[str, Any]] = {}
        self.char_ids: dict[str, int] = {}
        self.shared_pool: SharedGraphPool | None = SharedGraphPool(self.dev) if (self.use_cuda and use_graph) else None
        self.runners: dict[str, SharedPoolFixedBucketTeacherRunner] = {}

        b_list = (
            list(buckets)
            if buckets is not None
            else mp_teacher_buckets(max_batch=max_batch, bucket_batches=bucket_batches)
        )

        for ch in self.chars:
            p = teacher_dir / TEACHER_FILENAMES[ch]
            if not p.is_file():
                raise FileNotFoundError(f"Missing teacher checkpoint for {ch}: {p}")
            ck = torch.load(str(p), map_location="cpu", weights_only=True)
            t_cfg_dict = dict(ck["extra"]["tokenizer"])
            t_cfg = build(TokenizerConfig, t_cfg_dict)
            tok = Tokenizer(self.vocab, t_cfg)
            net = SpireNet(tok.layout, build(ModelConfig, ck["extra"]["model_config"]), self.catalog)
            net.load_state_dict(ck["ema"], strict=True)
            net.to(self.dev).eval()
            for param in net.parameters():
                param.requires_grad_(False)
            self.nets[ch] = net
            self.tokenizers[ch] = tok
            self.tok_cfg_dicts[ch] = t_cfg_dict
            self.char_ids[ch] = int(self.vocab["character"].index[ch])
            self.runners[ch] = SharedPoolFixedBucketTeacherRunner(
                net,
                tok,
                self.shared_pool,
                buckets=b_list if (self.use_cuda and use_graph) else None,
                max_batch=max_batch,
                async_h2d=async_h2d and self.use_cuda,
                split_tok=split_tok,
                dtype=dtype if self.use_cuda else torch.float32,
            )

    def get_worker_teacher_tok_configs(self) -> dict[str, dict[str, Any]]:
        """Serializable per-character TokenizerConfig dicts for CPU worker processes."""
        return dict(self.tok_cfg_dicts)

    @torch.inference_mode()
    def infer_batch(
        self,
        char_names: Sequence[str],
        s_samples: Sequence[Sample],
        t_samples: Sequence[Sample | None],
        n_seats_list: Sequence[int],
        n_actions_list: Sequence[int],
    ) -> list[np.ndarray]:
        """Run batched GPU/CPU inference grouped by character; returns list of `float32[n_sh]` teacher logits."""
        n = len(char_names)
        if n == 0:
            return []
        by_char: dict[str, list[int]] = {}
        for i, ch in enumerate(char_names):
            by_char.setdefault(ch, []).append(i)

        out: list[np.ndarray | None] = [None] * n
        for ch, idxs in by_char.items():
            cid = self.char_ids[ch]
            sub: list[Sample] = []
            for i in idxs:
                base_s = s_samples[i] if t_samples[i] is None else t_samples[i]
                assert base_s is not None
                sub.append(_clone_sample_with_override_sp(base_s, cid, int(n_seats_list[i]), self.seat_cond_mode))
            z_gpu = self.runners[ch](sub)
            z_cpu = z_gpu.float().cpu().numpy()
            for row_i, orig_i in enumerate(idxs):
                na = int(n_actions_list[orig_i])
                out[orig_i] = np.ascontiguousarray(z_cpu[row_i, :na], dtype=np.float32)

        return [x if x is not None else np.zeros(0, dtype=np.float32) for x in out]

    def stats(self) -> dict[str, Any]:
        per_char = {ch: self.runners[ch].stats() for ch in self.chars}
        tot_hits = sum(s["graph_hits"] for s in per_char.values())
        tot_sub = sum(s["graph_hits"] + s["eager_fallbacks"] for s in per_char.values())
        return {
            "hit_rate": round(tot_hits / max(1, tot_sub), 4),
            "total_graph_hits": tot_hits,
            "total_sub_batches": tot_sub,
            "per_char": per_char,
        }

    def close(self) -> None:
        for r in self.runners.values():
            r.close()
        self.runners.clear()
        self.shared_pool = None


# --------------------------------------------------------------------------- Worker Config & Process Loop


@dataclass
class MpPoolConfig:
    host_cmd: str
    vocab_dir: Path
    panel_dirs: tuple[Path, ...] = ()
    n_workers: int = 4
    envs_per_worker: int = 4
    n_seats_choices: tuple[int, ...] = (1, 2, 3, 4)
    n_seats_probs: tuple[float, ...] = (0.10, 0.30, 0.30, 0.30)
    comm_on_prob: float = 0.75
    enable_wait: bool = False  # Default OFF (M1 strictly disables WAIT; M2 opts in with wait_logit_bias=-2.0)
    wait_logit_bias: float = -2.0
    aux_cfg: AuxScheduleConfig = CLEAN_AUX_CFG  # Default OFF (unified rollout-layer helper AI; M2 opts in)
    ascension: int = 10
    flags: int = 15131
    max_host_steps: int = 8000
    use_cycle_ban: bool = True
    mask_dominated_potion_discard: bool = False  # Default OFF; G4 M1 enables to match SILENT/FOOL teachers
    skip_forced_single: bool = True
    stagger_sec: float = 0.15
    worker_timeout_sec: float = 180.0
    drop_aborted_mode: str = "episode"  # "episode" (strict full-ep buffer) | "stream" (fast smoke)
    seed: int = 20261208


@dataclass
class MpTrainItem:
    """Compact training sample produced by `MpEnvPool`."""

    seat_sample: Sample
    seat_extras: SingleSeatExtras
    teacher_logits: np.ndarray  # float32[n_sh]
    mp_exclusive_decision: bool
    mp_exclusive_action_mask: np.ndarray  # bool[n_sh] (or bool[n_sh+1] when enable_wait=True)
    is_ooc: bool
    n_seats: int
    comm_on: bool
    character: str
    n_actions: int
    is_replaced: bool = False  # M1 always False (p_current=1.0)
    ego_to_raw_actions: tuple[int, ...] | None = None
    seat: int = 0
    action: int = -1
    logp_old: float = 0.0
    aux_type: str = AUX_CURRENT
    is_wait_action: bool = False
    excl_mend_actions: int = 0
    excl_mp_card_actions: int = 0
    excl_ally_target_actions: int = 0
    excl_vote_actions: int = 0


def _mp_worker_loop(
    worker_id: int,
    conn: Any,
    cfg_dict: dict[str, Any],
    student_tok_cfg_dict: dict[str, Any],
    teacher_tok_cfg_dicts: dict[str, dict[str, Any]],
    excluded_seeds: set[int],
) -> None:
    """Subprocess owning `envs_per_worker` real C# SpireHost `MultiplayerEnv` instances."""
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["DOTNET_TC_QuickJit"] = "0"
    os.environ["DOTNET_GCConserveMemory"] = "9"
    os.environ["DOTNET_EnableDiagnostics"] = "0"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"

    hosts: list[Any] = []
    try:
        from spire.cycle import CycleBan
        from spire.host import HostConfig, HostProcess
        from spire.tokenize import Tokenizer, TokenizerConfig
        from spire.train import build
        from spire.vocab import Catalog, Vocab
        from spire_coop.multiplayer.env.mp_env import HelperAiConfig, MpEnvConfig, MultiplayerEnv, strip_frame_trailers

        vocab_dir = Path(cfg_dict["vocab_dir"])
        os.chdir(vocab_dir)
        vocab = Vocab.load(str(vocab_dir / "vocab.json"))
        catalog = Catalog.load(str(vocab_dir / "catalog.json"), vocab)
        mend_key_id = resolve_mend_key_id(vocab)
        mp_only_card_ids = resolve_mp_only_card_ids(catalog)
        s_tok_cfg = build(TokenizerConfig, student_tok_cfg_dict)
        s_tok = Tokenizer(vocab, s_tok_cfg)

        t_toks: dict[str, Tokenizer | None] = {}
        for ch, td in teacher_tok_cfg_dicts.items():
            tc = build(TokenizerConfig, td)
            if teacher_matches_student_encode(tc, s_tok_cfg):
                t_toks[ch] = None  # Bit-identical encode -> skip duplicate encode & IPC!
            else:
                t_toks[ch] = Tokenizer(vocab, tc)

        rng = np.random.default_rng(int(cfg_dict["seed"]) + worker_id * 10007)
        seat_choices = np.asarray(cfg_dict["n_seats_choices"], dtype=np.int64)
        seat_probs = np.asarray(cfg_dict["n_seats_probs"], dtype=np.float64)
        seat_probs = seat_probs / max(float(seat_probs.sum()), 1e-12)
        comm_on_prob = float(cfg_dict["comm_on_prob"])
        ascension = int(cfg_dict["ascension"])
        use_cb = bool(cfg_dict["use_cycle_ban"])
        mask_dom_pot = bool(cfg_dict.get("mask_dominated_potion_discard", False))
        skip_forced = bool(cfg_dict["skip_forced_single"])
        n_envs = int(cfg_dict["envs_per_worker"])
        stagger = float(cfg_dict["stagger_sec"])

        # Stagger across workers so 32 workers don't launch 192 .NET processes on the exact same millisecond
        if stagger > 0.0 and worker_id > 0:
            time.sleep(min(15.0, worker_id * stagger * 0.5))

        env_cfg = MpEnvConfig(
            enable_wait=bool(cfg_dict["enable_wait"]),
            comm_enabled=None,
            comm_open_prob=comm_on_prob,
            reset_flags=int(cfg_dict["flags"]),
            ask_every_seat=False,
            offer_undo_end_turn=False,
            max_host_steps=int(cfg_dict["max_host_steps"]),
            helper=HelperAiConfig(enabled=False),  # NEVER double-perturb!
            build_ego_frame=True,
        )

        envs: list[MultiplayerEnv] = []
        host_env = dict(os.environ)
        host_env["DOTNET_PROCESSOR_COUNT"] = "1"
        for si in range(n_envs):
            if stagger > 0.0 and si > 0:
                time.sleep(stagger)
            hc = HostConfig(
                command=(str(cfg_dict["host_cmd"]),),
                env=host_env,
                reset_timeout=90.0,
                step_timeout=45.0,
                start_timeout=180.0,
                name=f"mp_w{worker_id}_e{si}",
            )
            h = HostProcess(hc)
            hosts.append(h)
            envs.append(MultiplayerEnv(h, vocab, env_cfg, rng_seed=int(cfg_dict["seed"]) + worker_id * 101 + si))

        # Per-slot runtime state
        slot_obs: list[Any] = [None] * n_envs
        slot_ep_seq: list[int] = [0] * n_envs
        slot_n_seats: list[int] = [1] * n_envs
        slot_comm_on: list[bool] = [False] * n_envs
        slot_cbs: list[list[Any]] = [[] for _ in range(n_envs)]
        finished_eps: list[dict[str, Any]] = []

        def _record_terminal(si: int, term: Any) -> None:
            res_name = str(term.result_name) if term is not None else "ERROR"
            outcome_str = str(term.outcome) if term is not None else "error"
            is_step_cap = res_name == "STEP_CAP"
            dropped = bool(res_name in ("ABORTED", "ERROR") or (outcome_str == "error" and not is_step_cap))
            finished_eps.append(
                {
                    "slot": si,
                    "ep_seq": slot_ep_seq[si],
                    "n_seats": slot_n_seats[si],
                    "comm_on": slot_comm_on[si],
                    "outcome": outcome_str,
                    "result_name": res_name,
                    "dropped": dropped,
                    "final_floor": int(term.final_floor) if term is not None else 0,
                    "host_decisions": int(term.host_decisions) if term is not None else 0,
                    "env_decisions": int(term.env_decisions) if term is not None else 0,
                }
            )

        def _reset_slot(si: int) -> None:
            for _attempt in range(8):
                slot_ep_seq[si] += 1
                ns = int(rng.choice(seat_choices, p=seat_probs))
                lineup = tuple(str(CHARS[int(rng.integers(0, len(CHARS)))]) for _ in range(ns))
                comm_on = bool(rng.random() < comm_on_prob) if ns > 1 else False
                ep_seed = sample_safe_mp_train_seed(rng, excluded_seeds)
                slot_n_seats[si] = ns
                slot_comm_on[si] = comm_on
                slot_cbs[si] = (
                    [
                        CycleBan(
                            vocab,
                            commit_select=False,
                            mode="mask",
                            mask_dominated_potion_discard=mask_dom_pot,
                        )
                        for _ in range(ns)
                    ]
                    if use_cb
                    else [None] * ns
                )
                obs, term = envs[si].reset(seed=ep_seed, characters=lineup, ascension=ascension, comm_enabled=comm_on)
                if obs is not None and term is None:
                    slot_obs[si] = obs
                    return
                _record_terminal(si, term)
            raise RuntimeError(f"Worker {worker_id} slot {si}: failed to reset MultiplayerEnv after 8 attempts")

        def _prepare_ready_round() -> dict[str, Any]:
            s_samples: list[Sample] = []
            t_samples: list[Sample] = []
            t_map: list[int] = []  # index into t_samples, or -1 if shared with s_samples
            slot_ids: list[int] = []
            ep_seqs: list[int] = []
            seats_arr: list[int] = []
            n_seats_arr: list[int] = []
            comm_modes: list[int] = []
            comm_ons: list[bool] = []
            char_names: list[str] = []
            is_ooc_arr: list[bool] = []
            n_actions_arr: list[int] = []
            wait_legals: list[bool] = []
            mp_excl_decs: list[bool] = []
            mp_excl_masks: list[np.ndarray] = []
            mp_excl_cats: list[tuple[int, int, int, int]] = []
            comm_opts_list: list[list[CommPrivateOption]] = []
            forced_skipped = 0
            enable_wait_cfg = bool(cfg_dict["enable_wait"])

            for si in range(n_envs):
                while True:
                    obs = slot_obs[si]
                    if obs is None:
                        _reset_slot(si)
                        obs = slot_obs[si]
                    assert obs is not None
                    f_ego = obs.ego_frame
                    seat = int(obs.seat)
                    n_sh = int(f_ego.n_actions)
                    has_wait = bool(enable_wait_cfg and obs.has_wait and int(obs.n_seats) > 1)
                    cb = slot_cbs[si][seat]

                    # Guard against double-rotation
                    assert int(f_ego.gvals[G.ACTING_SEAT]) in (-1, 0), (
                        f"Expected ego_frame ACTING_SEAT in (-1, 0), got {int(f_ego.gvals[G.ACTING_SEAT])}"
                    )

                    ss = s_tok.encode(f_ego)
                    if cb is not None:
                        cb.observe(f_ego, ss)

                    forced_a: int | None = None
                    if not has_wait:
                        if n_sh <= 1:
                            forced_a = 0
                        elif skip_forced:
                            forced_a = is_forced_single_legal(n_sh, ss.history)

                    if forced_a is not None:
                        if cb is not None and cb.observed is not None:
                            if int(forced_a) in cb.active_bans:
                                cb.observed = None
                            else:
                                cb.record(f_ego, int(forced_a))
                        nxt, done, sinfo = envs[si].step(int(forced_a))
                        forced_skipped += 1
                        if done or nxt is None:
                            _record_terminal(si, sinfo.terminal)
                            slot_obs[si] = None
                        else:
                            slot_obs[si] = nxt
                        continue

                    # Slot is READY for GPU inference!
                    ch = str(obs.character_name)
                    t_tok = t_toks.get(ch)
                    if t_tok is None:
                        t_map.append(-1)
                    else:
                        f_t = strip_frame_trailers(
                            f_ego,
                            keep_structured_refs=bool(t_tok.config.structured_obs),
                            keep_public_inputs_v2=bool(t_tok.config.public_inputs_v2),
                        )
                        ts = t_tok.encode(f_t)
                        t_map.append(len(t_samples))
                        t_samples.append(ts)

                    ns = int(obs.n_seats)
                    c_on = bool(obs.comm_enabled) if ns > 1 else False
                    c_mode = COMM_MODE_SOLO if ns == 1 else (COMM_MODE_ON if c_on else COMM_MODE_OFF)
                    seat_mask = np.ones(n_sh, dtype=np.bool_)
                    mp_excl_dec, mp_excl_act, excl_cats = detect_mp_exclusive_detailed(
                        f_ego,
                        acting_seat=0,
                        wait_legal=has_wait,
                        seat_action_mask=seat_mask,
                        mend_key_id=mend_key_id,
                        mp_only_card_ids=mp_only_card_ids,
                    )
                    if enable_wait_cfg:
                        excl_mask_out = np.zeros(n_sh + 1, dtype=np.bool_)
                        excl_mask_out[:n_sh] = mp_excl_act[:n_sh]
                        excl_mask_out[n_sh] = True
                    else:
                        excl_mask_out = np.asarray(mp_excl_act[:n_sh], dtype=np.bool_)
                    priv_opts = (
                        _private_snapshots_to_comm_options(dict(obs.teammate_private_screens), use_rel_seat=True)
                        if c_on
                        else []
                    )

                    s_samples.append(ss)
                    slot_ids.append(si)
                    ep_seqs.append(slot_ep_seq[si])
                    seats_arr.append(seat)
                    n_seats_arr.append(ns)
                    comm_modes.append(c_mode)
                    comm_ons.append(c_on)
                    char_names.append(ch)
                    is_ooc_arr.append(not bool(obs.in_combat))
                    n_actions_arr.append(n_sh)
                    wait_legals.append(has_wait)
                    mp_excl_decs.append(bool(mp_excl_dec))
                    mp_excl_masks.append(excl_mask_out)
                    mp_excl_cats.append(
                        (
                            int(excl_cats["mend"]),
                            int(excl_cats["mp_card"]),
                            int(excl_cats["ally_target"]),
                            int(excl_cats["vote"]),
                        )
                    )
                    comm_opts_list.append(priv_opts)
                    break

            fin_out = list(finished_eps)
            finished_eps.clear()
            return {
                "s_blk": SampleBlock.from_samples(s_samples),
                "t_blk": SampleBlock.from_samples(t_samples) if t_samples else None,
                "t_map": np.asarray(t_map, dtype=np.int16),
                "slot_ids": np.asarray(slot_ids, dtype=np.int16),
                "ep_seqs": np.asarray(ep_seqs, dtype=np.int64),
                "seats": np.asarray(seats_arr, dtype=np.int8),
                "n_seats": np.asarray(n_seats_arr, dtype=np.int8),
                "comm_modes": np.asarray(comm_modes, dtype=np.int8),
                "comm_ons": np.asarray(comm_ons, dtype=np.bool_),
                "char_names": char_names,
                "is_ooc": np.asarray(is_ooc_arr, dtype=np.bool_),
                "n_actions": np.asarray(n_actions_arr, dtype=np.int16),
                "wait_legals": np.asarray(wait_legals, dtype=np.bool_),
                "mp_excl_decs": np.asarray(mp_excl_decs, dtype=np.bool_),
                "mp_excl_masks": mp_excl_masks,
                "mp_excl_cats": np.asarray(mp_excl_cats, dtype=np.int16).reshape(-1, 4),
                "comm_opts_list": comm_opts_list,
                "finished_eps": fin_out,
                "forced_skipped": forced_skipped,
            }

        # Initial reset of all slots
        for si in range(n_envs):
            _reset_slot(si)

        conn.send(("READY", worker_id))
        pkt = _prepare_ready_round()
        conn.send(("BATCH", worker_id, pkt))

        while True:
            msg = conn.recv()
            tag = msg[0]
            if tag == "STOP":
                break
            if tag == "STEP":
                actions_by_slot: Sequence[tuple[int, int]] = msg[1]
                for si, act in actions_by_slot:
                    obs = slot_obs[si]
                    assert obs is not None
                    seat = int(obs.seat)
                    cb = slot_cbs[si][seat]
                    is_wait_chosen = int(act) == WAIT_ACTION
                    if is_wait_chosen:
                        assert obs.has_wait and obs.wait_action_index is not None, (
                            f"Worker {worker_id} slot {si}: WAIT chosen when wait_legal is False"
                        )
                        env_act = int(obs.wait_action_index)
                    else:
                        env_act = int(act)
                    # Record real actions into per-seat CycleBan (NEVER pollute CycleBan with WAIT!)
                    if cb is not None and cb.observed is not None:
                        if is_wait_chosen or env_act in cb.active_bans:
                            cb.observed = None
                        else:
                            cb.record(obs.ego_frame, env_act)
                    nxt, done, sinfo = envs[si].step(env_act)
                    if done or nxt is None:
                        _record_terminal(si, sinfo.terminal)
                        slot_obs[si] = None
                    else:
                        slot_obs[si] = nxt
                pkt = _prepare_ready_round()
                conn.send(("BATCH", worker_id, pkt))
    except BaseException:
        try:
            conn.send(("ERROR", worker_id, traceback.format_exc()))
        except Exception:
            pass
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- Main-Process Pool Orchestrator


def sample_from_ready_queue(
    ready_queue: list[Any],
    n_items: int,
    *,
    shuffle_reservoir_mult: int = 1,
    rng: random.Random | None = None,
) -> list[Any]:
    """Pop `n_items` from `ready_queue` (FIFO when mult<=1, O(1) swap-pop random without replacement when mult>1)."""
    n_req = int(n_items)
    if n_req <= 0:
        return []
    assert len(ready_queue) >= n_req, f"ready_queue has {len(ready_queue)} < {n_req}"
    if int(shuffle_reservoir_mult) <= 1:
        out = ready_queue[:n_req]
        del ready_queue[:n_req]
        return out
    r = rng if rng is not None else random.Random()
    out = []
    for _ in range(n_req):
        idx = r.randrange(len(ready_queue))
        out.append(ready_queue[idx])
        last = ready_queue.pop()
        if idx < len(ready_queue):
            ready_queue[idx] = last
    return out


class MpEnvPool:
    """Multiprocess multiplayer SpireHost worker pool with batched GPU student & teacher inference."""

    def __init__(
        self,
        cfg: MpPoolConfig,
        student_tok: Tokenizer,
        teacher_tok_cfg_dicts: Mapping[str, dict[str, Any]],
    ) -> None:
        self.cfg = cfg
        self.student_tok = student_tok
        self.ctx = mp.get_context("spawn")
        self.procs: list[mp.Process] = []
        self.conns: list[Any] = []
        self.closed = False

        # Episode buffers for strict ABORTED dropping: (wid, slot_id, ep_seq) -> list[MpTrainItem]
        self._ep_buffers: dict[tuple[int, int, int], list[MpTrainItem]] = {}
        self.ready_queue: list[MpTrainItem] = []
        self._reservoir_rng = random.Random(int(getattr(cfg, "rng_seed", cfg.seed)) ^ 0x5A17D00D)
        # Rollout-layer auxiliary AI state (only touched when `not is_clean_aux_cfg(cfg.aux_cfg)`)
        self._aux_rng = np.random.default_rng(int(cfg.seed) + 99991)
        self._slot_roles: dict[tuple[int, int, int], list[SeatRoleSpec]] = {}
        self._wait_bias_applied: bool = False

        # Telemetry
        self.stats: dict[str, Any] = {
            "rounds": 0,
            "env_decisions": 0,
            "forced_skipped": 0,
            "wait_actions": 0,
            "replaced_steps": 0,
            "aux_type_steps": {},
            "episodes_completed": 0,
            "episodes_dropped": 0,
            "episodes_won": 0,
            "episodes_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "steps_by_seats": {1: 0, 2: 0, 3: 0, 4: 0},
            "comm_on_mp_steps": 0,
            "comm_off_mp_steps": 0,
            "excl_actions_by_cat": {k: 0 for k in EXCL_CATEGORIES},
            "student_infer_s": 0.0,
            "teacher_infer_s": 0.0,
            "old_ckpt_infer_s": 0.0,
            "ipc_wait_s": 0.0,
        }

        excluded = load_all_excluded_mp_seeds(cfg.panel_dirs)
        import dataclasses

        cfg_dict = {
            "host_cmd": str(cfg.host_cmd),
            "vocab_dir": str(cfg.vocab_dir),
            "envs_per_worker": int(cfg.envs_per_worker),
            "n_seats_choices": tuple(int(x) for x in cfg.n_seats_choices),
            "n_seats_probs": tuple(float(x) for x in cfg.n_seats_probs),
            "comm_on_prob": float(cfg.comm_on_prob),
            "enable_wait": bool(cfg.enable_wait),
            "ascension": int(cfg.ascension),
            "flags": int(cfg.flags),
            "max_host_steps": int(cfg.max_host_steps),
            "use_cycle_ban": bool(cfg.use_cycle_ban),
            "mask_dominated_potion_discard": bool(cfg.mask_dominated_potion_discard),
            "skip_forced_single": bool(cfg.skip_forced_single),
            "stagger_sec": float(cfg.stagger_sec),
            "seed": int(cfg.seed),
        }
        s_tok_cfg_dict = dataclasses.asdict(student_tok.config)

        for wid in range(int(cfg.n_workers)):
            parent_c, child_c = self.ctx.Pipe(duplex=True)
            p = self.ctx.Process(
                target=_mp_worker_loop,
                args=(wid, child_c, cfg_dict, s_tok_cfg_dict, dict(teacher_tok_cfg_dicts), excluded),
                daemon=True,
                name=f"mp_worker_{wid}",
            )
            p.start()
            child_c.close()
            self.procs.append(p)
            self.conns.append(parent_c)

        # Wait for all workers to report READY
        ready_set: set[int] = set()
        t_start = time.perf_counter()
        while len(ready_set) < len(self.conns):
            if time.perf_counter() - t_start > max(240.0, cfg.worker_timeout_sec):
                raise RuntimeError(f"MpEnvPool startup timeout: only {len(ready_set)}/{len(self.conns)} ready")
            for wid, c in enumerate(self.conns):
                if wid in ready_set:
                    continue
                if c.poll(0.1):
                    msg = c.recv()
                    if msg[0] == "ERROR":
                        self.close()
                        raise RuntimeError(f"MpEnvPool worker {msg[1]} crashed on startup:\n{msg[2]}")
                    if msg[0] == "READY":
                        ready_set.add(int(msg[1]))
                elif not self.procs[wid].is_alive():
                    self.close()
                    raise RuntimeError(f"MpEnvPool worker {wid} died on startup (exitcode={self.procs[wid].exitcode})")

    def _check_worker_health(self) -> None:
        for wid, p in enumerate(self.procs):
            if not p.is_alive():
                raise RuntimeError(f"MpEnvPool worker {wid} died unexpectedly (exitcode={p.exitcode})")

    def _poll_ready_batches(self, max_workers_per_batch: int | None = None) -> list[tuple[int, dict[str, Any]]]:
        """Wait for >=1 worker batch, then drain any other immediately-ready workers for fat GPU batching."""
        from multiprocessing.connection import wait as mp_wait

        t0 = time.perf_counter()
        ready_conns = mp_wait(self.conns, timeout=float(self.cfg.worker_timeout_sec))
        if not ready_conns:
            self._check_worker_health()
            raise RuntimeError(
                f"MpEnvPool stall/crash detected: no worker responded within {self.cfg.worker_timeout_sec:.0f}s"
            )
        # Brief 1ms coalesce if multiple workers finish almost simultaneously
        if len(ready_conns) < len(self.conns):
            more = mp_wait(self.conns, timeout=0.002)
            seen = set(ready_conns)
            for c in more:
                if c not in seen:
                    ready_conns.append(c)
                    seen.add(c)
        self.stats["ipc_wait_s"] += time.perf_counter() - t0

        conn_to_wid = {c: wid for wid, c in enumerate(self.conns)}
        batches: list[tuple[int, dict[str, Any]]] = []
        cap = len(ready_conns) if max_workers_per_batch is None else max(1, int(max_workers_per_batch))
        for c in ready_conns[:cap]:
            msg = c.recv()
            if msg[0] == "ERROR":
                raise RuntimeError(f"MpEnvPool worker {msg[1]} crashed:\n{msg[2]}")
            assert msg[0] == "BATCH", f"Unexpected worker message: {msg[0]!r}"
            batches.append((conn_to_wid[c], msg[2]))
        return batches

    @torch.inference_mode()
    def step_round(
        self,
        student: MultiSeatSpireStudent,
        teacher_bank: BatchedMpTeacherBank | None = None,
        *,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        policy_temp: float = 0.5,
        use_packed: bool = True,
        max_workers_per_batch: int | None = None,
        old_ckpt_pool: OldCkptPool | Sequence[MultiSeatSpireStudent] | None = None,
    ) -> int:
        """Execute ONE batched GPU student (+ optional teacher / old-ckpt) round across ready workers."""
        dev = torch.device(device)
        use_cuda = dev.type == "cuda"
        use_wait_slot = bool(self.cfg.enable_wait)
        aux_active = not is_clean_aux_cfg(self.cfg.aux_cfg)

        if use_wait_slot:
            if not student.mp_cfg.use_wait_action:
                raise ValueError("MpPoolConfig.enable_wait=True requires student.mp_cfg.use_wait_action=True")
            if not self._wait_bias_applied:
                apply_wait_logit_bias(student, float(self.cfg.wait_logit_bias), only_if_zero=True)
                self._wait_bias_applied = True

        batches = self._poll_ready_batches(max_workers_per_batch=max_workers_per_batch)

        # 1. Process finished episodes first (drop ABORTED buffers, flush clean completed episodes)
        for wid, pkt in batches:
            self.stats["forced_skipped"] += int(pkt.get("forced_skipped", 0))
            for ep in pkt.get("finished_eps", []):
                key = (wid, int(ep["slot"]), int(ep["ep_seq"]))
                buf = self._ep_buffers.pop(key, None)
                self._slot_roles.pop(key, None)
                if bool(ep["dropped"]):
                    self.stats["episodes_dropped"] += 1
                    continue
                self.stats["episodes_completed"] += 1
                if ep["outcome"] == "win":
                    self.stats["episodes_won"] += 1
                ns_ep = int(ep["n_seats"])
                self.stats["episodes_by_seats"][ns_ep] = self.stats["episodes_by_seats"].get(ns_ep, 0) + 1
                if buf and self.cfg.drop_aborted_mode == "episode":
                    self.ready_queue.extend(buf)

        # 2. Unpack all ready slots into flat batch lists
        s_samples: list[Sample] = []
        t_samples: list[Sample | None] = []
        extras_list: list[SingleSeatExtras] = []
        meta_rows: list[
            tuple[int, int, int, int, int, bool, str, bool, int, bool, bool, np.ndarray, tuple[int, int, int, int]]
        ] = []
        # (wid, slot_id, ep_seq, seat, n_seats, comm_on, char_name, is_ooc, n_sh, wait_legal, mp_excl_dec, mp_excl_mask, excl_cats4)

        for wid, pkt in batches:
            s_blk: SampleBlock = pkt["s_blk"]
            t_blk: SampleBlock | None = pkt["t_blk"]
            t_map = pkt["t_map"]
            slot_ids = pkt["slot_ids"]
            ep_seqs = pkt["ep_seqs"]
            seats_arr = pkt["seats"]
            n_seats_arr = pkt["n_seats"]
            comm_modes = pkt["comm_modes"]
            comm_ons = pkt["comm_ons"]
            char_names = pkt["char_names"]
            is_ooc_arr = pkt["is_ooc"]
            n_actions_arr = pkt["n_actions"]
            wait_legals_arr = pkt["wait_legals"]
            mp_excl_decs = pkt["mp_excl_decs"]
            mp_excl_masks = pkt["mp_excl_masks"]
            mp_excl_cats_arr = pkt.get("mp_excl_cats")
            comm_opts_list = pkt["comm_opts_list"]

            for i in range(len(s_blk)):
                ss = s_blk[i]
                ti = int(t_map[i])
                ts = None if (ti < 0 or t_blk is None) else t_blk[ti]
                seat_i = int(seats_arr[i])
                ns = int(n_seats_arr[i])
                c_on = bool(comm_ons[i])
                na = int(n_actions_arr[i])
                wl_i = bool(wait_legals_arr[i]) if (use_wait_slot and ns > 1) else False
                ec_row = (
                    (
                        int(mp_excl_cats_arr[i, 0]),
                        int(mp_excl_cats_arr[i, 1]),
                        int(mp_excl_cats_arr[i, 2]),
                        int(mp_excl_cats_arr[i, 3]),
                    )
                    if mp_excl_cats_arr is not None
                    else (0, 0, 0, 0)
                )
                se = SingleSeatExtras(
                    acting_seat=0,  # ego_frame always has viewer at seat 0
                    n_seats=ns,
                    comm_mode=int(comm_modes[i]),
                    seat_action_mask=np.ones(na, dtype=np.bool_),
                    wait_legal=(wl_i if use_wait_slot else None),
                    comm_options=comm_opts_list[i] if c_on else [],
                )
                s_samples.append(ss)
                t_samples.append(ts)
                extras_list.append(se)
                meta_rows.append(
                    (
                        wid,
                        int(slot_ids[i]),
                        int(ep_seqs[i]),
                        seat_i,
                        ns,
                        c_on,
                        str(char_names[i]),
                        bool(is_ooc_arr[i]),
                        na,
                        wl_i,
                        bool(mp_excl_decs[i]),
                        mp_excl_masks[i],
                        ec_row,
                    )
                )

        B = len(s_samples)
        if B == 0:
            return 0

        # 3. Batched GPU student forward + per-seat CycleBan mask + action sampling (+ optional aux AI / old ckpt)
        t_s0 = time.perf_counter()
        was_training = student.training
        student.eval()
        try:
            seat_batch = batch_to_device(self.student_tok.collate(s_samples, pin_memory=use_cuda), dev, non_blocking=use_cuda)
            a_pad = int(seat_batch["act_mask"].shape[1])
            mp_ex = collate_mp_extras(extras_list, self.student_tok.layout, a_pad, device=dev, force_wait_slot=use_wait_slot)
            if use_packed:
                s_logits, _, _ = forward_mp_student_packed(student, seat_batch, mp_ex, bf16=(bf16 and use_cuda))
            else:
                s_logits = student.policy(seat_batch, mp_ex, bf16=(bf16 and use_cuda))
            n_actions_flat = [m[8] for m in meta_rows]
            wait_legal_flat = [m[9] for m in meta_rows] if use_wait_slot else None
            legal_cb_mask = build_mp_legal_mask(
                s_samples,
                n_actions_flat,
                a_pad,
                wait_legal_list=wait_legal_flat,
                device=dev,
                pin=use_cuda,
            )
            masked_logits = s_logits.float().masked_fill(~legal_cb_mask, float("-inf"))
            if not aux_active:
                # M1 exact fast path: ZERO extra RNG calls, bit-identical to pre-M2 behavior!
                chosen_cols = sample_actions_gpu(masked_logits, float(policy_temp))
                logp_list = [0.0] * B
                replaced_list = [False] * B
                aux_type_list = [AUX_CURRENT] * B
                env_actions_list = [
                    (WAIT_ACTION if (use_wait_slot and int(chosen_cols[i]) == a_pad) else int(chosen_cols[i]))
                    for i in range(B)
                ]
                item_actions_list = [
                    (meta_rows[i][8] if (use_wait_slot and int(chosen_cols[i]) == a_pad) else int(chosen_cols[i]))
                    for i in range(B)
                ]
                is_wait_list = [bool(use_wait_slot and int(chosen_cols[i]) == a_pad) for i in range(B)]
            else:
                # Unified rollout-layer auxiliary AI (40/30/15/15 configurable + batched bf16 old-ckpt pool)
                n_old = len(old_ckpt_pool) if old_ckpt_pool is not None else 0
                roles_row: list[SeatRoleSpec] = []
                old_req_pairs: list[tuple[int, int]] = []
                for i, m in enumerate(meta_rows):
                    key = (m[0], m[1], m[2])
                    ns_i = m[4]
                    seat_i = m[3]
                    ep_roles = self._slot_roles.get(key)
                    if ep_roles is None or len(ep_roles) != ns_i:
                        ep_roles = sample_episode_roles(ns_i, self._aux_rng, self.cfg.aux_cfg, n_old_ckpts=n_old)
                        self._slot_roles[key] = ep_roles
                    role = ep_roles[seat_i]
                    roles_row.append(role)
                    if role.aux_type == AUX_OLD_CKPT and n_old > 0 and 0 <= role.old_ckpt_idx < n_old:
                        old_req_pairs.append((i, role.old_ckpt_idx))

                old_logits_map: dict[int, np.ndarray] = {}
                if old_req_pairs and old_ckpt_pool is not None:
                    t_old0 = time.perf_counter()
                    if hasattr(old_ckpt_pool, "infer_batch_grouped"):
                        old_logits_map = old_ckpt_pool.infer_batch_grouped(  # type: ignore[union-attr]
                            s_samples,
                            extras_list,
                            old_req_pairs,
                            self.student_tok,
                            force_wait_slot=use_wait_slot,
                            bf16=True,
                            use_packed=use_packed,
                        )
                    elif hasattr(old_ckpt_pool, "infer_logits"):
                        by_pool: dict[int, list[int]] = {}
                        for ri, pi in old_req_pairs:
                            by_pool.setdefault(pi, []).append(ri)
                        for pi, r_idxs in by_pool.items():
                            sub_s = [s_samples[r] for r in r_idxs]
                            sub_e = [extras_list[r] for r in r_idxs]
                            sub_b = batch_to_device(
                                self.student_tok.collate(sub_s, pin_memory=use_cuda), dev, non_blocking=use_cuda
                            )
                            sub_apad = int(sub_b["act_mask"].shape[1])
                            sub_ex = collate_mp_extras(
                                sub_e, self.student_tok.layout, sub_apad, device=dev, force_wait_slot=use_wait_slot
                            )
                            z_old = (
                                old_ckpt_pool.infer_logits(  # type: ignore[union-attr]
                                    pi, sub_b, sub_ex, bf16=(bf16 and use_cuda), use_packed=use_packed
                                )
                                .float()
                                .cpu()
                                .numpy()
                            )
                            for bi, orig_r in enumerate(r_idxs):
                                n_sh_r = int(meta_rows[orig_r][8])
                                if use_wait_slot:
                                    old_logits_map[orig_r] = np.concatenate(
                                        [z_old[bi, :n_sh_r], z_old[bi, sub_apad : sub_apad + 1]]
                                    ).astype(np.float32)
                                else:
                                    old_logits_map[orig_r] = np.ascontiguousarray(z_old[bi, :n_sh_r], dtype=np.float32)
                    else:
                        by_pool_seq: dict[int, list[int]] = {}
                        for ri, pi in old_req_pairs:
                            by_pool_seq.setdefault(pi, []).append(ri)
                        for pi, r_idxs in by_pool_seq.items():
                            net_old = old_ckpt_pool[pi]  # type: ignore[index]
                            sub_s = [s_samples[r] for r in r_idxs]
                            sub_e = [extras_list[r] for r in r_idxs]
                            sub_b = batch_to_device(
                                self.student_tok.collate(sub_s, pin_memory=use_cuda), dev, non_blocking=use_cuda
                            )
                            sub_apad = int(sub_b["act_mask"].shape[1])
                            sub_ex = collate_mp_extras(
                                sub_e, self.student_tok.layout, sub_apad, device=dev, force_wait_slot=use_wait_slot
                            )
                            z_old = net_old.policy(sub_b, sub_ex, bf16=(bf16 and use_cuda)).float().cpu().numpy()
                            for bi, orig_r in enumerate(r_idxs):
                                n_sh_r = int(meta_rows[orig_r][8])
                                if use_wait_slot:
                                    old_logits_map[orig_r] = np.concatenate(
                                        [z_old[bi, :n_sh_r], z_old[bi, sub_apad : sub_apad + 1]]
                                    ).astype(np.float32)
                                else:
                                    old_logits_map[orig_r] = np.ascontiguousarray(z_old[bi, :n_sh_r], dtype=np.float32)
                    self.stats["old_ckpt_infer_s"] += time.perf_counter() - t_old0

                masked_cpu = masked_logits.float().cpu().numpy()
                logp_list = []
                replaced_list = []
                aux_type_list = []
                env_actions_list = []
                item_actions_list = []
                is_wait_list = []
                for i, m in enumerate(meta_rows):
                    n_sh_i = int(m[8])
                    if use_wait_slot:
                        cur_z = np.concatenate([masked_cpu[i, :n_sh_i], masked_cpu[i, a_pad : a_pad + 1]])
                    else:
                        cur_z = masked_cpu[i, :n_sh_i]
                    act_i, lp_i, rep_i = select_action_with_aux(
                        cur_z,
                        roles_row[i],
                        self._aux_rng,
                        aux_cfg=self.cfg.aux_cfg,
                        old_logits=old_logits_map.get(i),
                        policy_temp=float(policy_temp),
                    )
                    is_w = bool(use_wait_slot and act_i == n_sh_i)
                    env_actions_list.append(WAIT_ACTION if is_w else int(act_i))
                    item_actions_list.append(int(act_i))
                    logp_list.append(float(lp_i))
                    replaced_list.append(bool(rep_i))
                    aux_type_list.append(str(roles_row[i].aux_type))
                    is_wait_list.append(is_w)
        finally:
            student.train(was_training)
        self.stats["student_infer_s"] += time.perf_counter() - t_s0

        # 4. Dispatch actions back to workers IMMEDIATELY so C# SpireHosts step while GPU runs teachers!
        acts_per_worker: dict[int, list[tuple[int, int]]] = {}
        for i, m in enumerate(meta_rows):
            acts_per_worker.setdefault(m[0], []).append((m[1], int(env_actions_list[i])))
            if is_wait_list[i]:
                self.stats["wait_actions"] += 1
            if replaced_list[i]:
                self.stats["replaced_steps"] += 1
            at_i = aux_type_list[i]
            self.stats["aux_type_steps"][at_i] = self.stats["aux_type_steps"].get(at_i, 0) + 1
        for wid, act_pairs in acts_per_worker.items():
            self.conns[wid].send(("STEP", act_pairs))

        # 5. Optional batched GPU teacher inference (SharedPoolFixedBucketTeacherRunner)
        if teacher_bank is not None:
            t_t0 = time.perf_counter()
            t_logits_list = teacher_bank.infer_batch(
                [m[6] for m in meta_rows],
                s_samples,
                t_samples,
                [m[4] for m in meta_rows],
                [m[8] for m in meta_rows],
            )
            self.stats["teacher_infer_s"] += time.perf_counter() - t_t0
        else:
            t_logits_list = [np.zeros(0, dtype=np.float32) for _ in range(B)]

        # 6. Buffer or stream training items
        excl_by_cat = self.stats["excl_actions_by_cat"]
        for i, m in enumerate(meta_rows):
            wid, slot_id, ep_seq, seat_i, ns, c_on, ch, is_ooc, na, _wl, mp_excl_dec, mp_excl_mask, ec4 = m
            item = MpTrainItem(
                seat_sample=s_samples[i],
                seat_extras=extras_list[i],
                teacher_logits=t_logits_list[i],
                mp_exclusive_decision=mp_excl_dec,
                mp_exclusive_action_mask=mp_excl_mask,
                is_ooc=is_ooc,
                n_seats=ns,
                comm_on=c_on,
                character=ch,
                n_actions=na,
                is_replaced=replaced_list[i],
                seat=seat_i,
                action=item_actions_list[i],
                logp_old=logp_list[i],
                aux_type=aux_type_list[i],
                is_wait_action=is_wait_list[i],
                excl_mend_actions=ec4[0],
                excl_mp_card_actions=ec4[1],
                excl_ally_target_actions=ec4[2],
                excl_vote_actions=ec4[3],
            )
            excl_by_cat["mend"] += ec4[0]
            excl_by_cat["mp_card"] += ec4[1]
            excl_by_cat["ally_target"] += ec4[2]
            excl_by_cat["vote"] += ec4[3]
            self.stats["steps_by_seats"][ns] = self.stats["steps_by_seats"].get(ns, 0) + 1
            if ns > 1:
                if c_on:
                    self.stats["comm_on_mp_steps"] += 1
                else:
                    self.stats["comm_off_mp_steps"] += 1

            if self.cfg.drop_aborted_mode == "stream":
                self.ready_queue.append(item)
            else:
                self._ep_buffers.setdefault((wid, slot_id, ep_seq), []).append(item)

        self.stats["rounds"] += 1
        self.stats["env_decisions"] += B
        return B

    def collect_items(
        self,
        n_items: int,
        student: MultiSeatSpireStudent,
        teacher_bank: BatchedMpTeacherBank | None = None,
        *,
        device: torch.device | str = "cpu",
        bf16: bool = False,
        policy_temp: float = 0.5,
        use_packed: bool = True,
        max_workers_per_batch: int | None = None,
        shuffle_reservoir_mult: int = 1,
        old_ckpt_pool: OldCkptPool | Sequence[MultiSeatSpireStudent] | None = None,
    ) -> list[MpTrainItem]:
        """Collect `n_items` ready training items (dropping any ABORTED episodes).

        When `shuffle_reservoir_mult <= 1`, preserves legacy FIFO behavior.
        When `shuffle_reservoir_mult > 1`, fills `ready_queue` to at least
        `max(n_items, shuffle_reservoir_mult * n_items)` and draws `n_items`
        items uniformly at random without replacement via O(1) swap-pop,
        leaving the remaining items in `ready_queue`.
        """
        n_req = int(n_items)
        mult = max(1, int(shuffle_reservoir_mult))
        target_ready = max(n_req, n_req * mult)
        while len(self.ready_queue) < target_ready:
            self.step_round(
                student,
                teacher_bank,
                device=device,
                bf16=bf16,
                policy_temp=policy_temp,
                use_packed=use_packed,
                max_workers_per_batch=max_workers_per_batch,
                old_ckpt_pool=old_ckpt_pool,
            )
        return sample_from_ready_queue(
            self.ready_queue,
            n_req,
            shuffle_reservoir_mult=mult,
            rng=self._reservoir_rng,
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for c in self.conns:
            try:
                c.send(("STOP",))
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)
            except Exception:
                pass
        self.procs.clear()
        self.conns.clear()


__all__ = [
    "BatchedMpTeacherBank",
    "DEFAULT_M2_AUX_CFG",
    "MpEnvPool",
    "MpPoolConfig",
    "MpTrainItem",
    "OldCkptPool",
    "apply_wait_logit_bias",
    "build_mp_legal_mask",
    "is_clean_aux_cfg",
    "load_all_excluded_mp_seeds",
    "make_aux_schedule_config",
    "sample_from_ready_queue",
    "sample_safe_mp_train_seed",
]
