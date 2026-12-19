"""PPO-aware SpireHost character worker pool reusing `feature_redesign` & `g4_opt` primitives.

Extends the `CharWorkerPool` pattern from `train_spire_e2e_mopd.py` (without modifying it) to:
  1. Emit per-slot `ep_seq` and `spire.rewards.Facts` alongside compact `SampleBlock` IPC.
  2. Emit exact `term_events` (`TERMINAL`, `DECISION_CAP`, or `ABORTED`) with full `Facts` and
     overflow propagation across auto-skipped / forced-single-legal frames so `spire.rewards.episode_targets`
     computes exact floor/elite/boss/terminal/potential-HP rewards.
  3. Enforce strict seed safety: excludes all panel seeds (`blind1000`, etc.) AND explicitly
     blocks the reserved `3_000_000 <= seed < 4_000_000` segment.
  4. Support per-character worker allocation (`workers_by_char`) and recv timeout crash detection
     (NO throughput abort).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"

import numpy as np

from spire.actor import EpisodeJob, canonical_seed, seed_to_wire, wire_to_seed
from spire.hard_case import HardCaseConfig, LossSeedPool
from spire.host import HostConfig, HostProcess
from spire.proto import Result
from spire.rewards import Facts, frame_facts
from spire.schema import FrameFlag, G, MsgType, TerminalReason
from spire.tokenize import CYCLE_BAN_SLOTS, Sample, Tokenizer, TokenizerConfig
from spire.train import build
from spire.vocab import Vocab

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
from spire_coop.models.solo_student import make_student_tokenizer_config
from spire_coop.solo.distill.trainer import _build_legal_mask_np, load_excluded_seed_ints

FORBIDDEN_SEED_LO = 3_000_000
FORBIDDEN_SEED_HI = 4_000_000


def is_seed_allowed(seed: int, excluded: set[int]) -> bool:
    if FORBIDDEN_SEED_LO <= int(seed) < FORBIDDEN_SEED_HI:
        return False
    return int(seed) not in excluded


def load_all_excluded_seeds(panel_dirs: Path | Sequence[Path]) -> tuple[set[int], frozenset[str]]:
    """Load ALL eval-panel seeds (blind1000, dev1000, dread1000, GATE_*, picks_6x1000, etc.)
    across one or more panel directories, returning `(excluded_wire_ints, excluded_canon_strs)`.
    """
    dirs = [panel_dirs] if isinstance(panel_dirs, Path) else list(panel_dirs)
    ints: set[int] = set()
    strs: set[str] = set()
    for pdir in dirs:
        if not pdir or not pdir.is_dir():
            continue
        for fp in pdir.glob("*.json"):
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            raw_list: list[Any] = []
            if isinstance(d, dict):
                if isinstance(d.get("seeds"), list):
                    raw_list.extend(d["seeds"])
                if isinstance(d.get("seeds_by_char"), dict):
                    for vs in d["seeds_by_char"].values():
                        if isinstance(vs, list):
                            raw_list.extend(vs)
                if isinstance(d.get("entries"), list):
                    for e in d["entries"]:
                        if isinstance(e, dict) and "seed" in e:
                            raw_list.append(e["seed"])
            for s in raw_list:
                if isinstance(s, str) and s.strip():
                    cs = canonical_seed(s)
                    strs.add(cs)
                    try:
                        ints.add(seed_to_wire(cs))
                    except Exception:
                        pass
                elif isinstance(s, int):
                    ints.add(int(s))
                    try:
                        strs.add(wire_to_seed(int(s)))
                    except Exception:
                        pass
    return ints, frozenset(strs)


def sample_safe_train_seed(rng: np.random.Generator, excluded: set[int]) -> int:
    """Sample a training seed guaranteed outside `excluded` (blind1000/dev1000/panels) and `[3_000_000, 4_000_000)`."""
    while True:
        s = int(rng.integers(1, (1 << 31) - 1))
        if is_seed_allowed(s, excluded):
            return s


class SoloLossSeedPool:
    """Wrapper around `spire.hard_case.LossSeedPool` enforcing BOTH:
      1. Panel seed exclusion (blind1000 / dev1000 / dread1000 / picks_6x1000) via wire int AND canonical 12-char seed.
      2. Reserved `3_000_000 <= seed < 4_000_000` band hard block on both `add_lost_seed` and `sample_replay_seed`.
    """

    def __init__(
        self,
        *,
        p_hard: float = 0.3,
        pool_size: int = 512,
        max_replays: int = 3,
        max_age_updates: int = 3000,
        excluded_ints: set[int] | frozenset[int] = frozenset(),
        excluded_strs: frozenset[str] = frozenset(),
        char_name: str = "IRONCLAD",
        char_id: int = 2,
        ascension: int = 10,
    ) -> None:
        self.p_hard = float(p_hard)
        self.char_name = str(char_name).upper()
        self.char_id = int(char_id)
        self.ascension = int(ascension)
        self.excluded_ints: frozenset[int] = frozenset(int(x) for x in excluded_ints)
        all_strs = set(canonical_seed(s) for s in excluded_strs if s)
        for xi in self.excluded_ints:
            if xi >= 0:
                try:
                    all_strs.add(wire_to_seed(xi))
                except Exception:
                    pass
        self.excluded_strs: frozenset[str] = frozenset(all_strs)
        self.cfg = HardCaseConfig(
            mode="seed_replay" if self.p_hard > 0.0 else "off",
            p_hard=self.p_hard,
            pool_size=int(pool_size),
            max_replays=int(max_replays),
            max_age_updates=int(max_age_updates),
        )
        self._pool = LossSeedPool(self.cfg, exclude=self.excluded_strs)
        self.forbidden_band_blocked: int = 0
        self.excluded_int_blocked: int = 0

    def __len__(self) -> int:
        return len(self._pool)

    def is_allowed(self, seed_int: int) -> bool:
        si = int(seed_int)
        if FORBIDDEN_SEED_LO <= si < FORBIDDEN_SEED_HI:
            return False
        if si in self.excluded_ints:
            return False
        try:
            cs = wire_to_seed(si)
        except Exception:
            return False
        return cs not in self.excluded_strs

    def add_lost_seed(self, seed_int: int, *, version: int, source: str = "normal") -> bool:
        """Record a lost normal-episode seed. Rejects non-normal replays, panel seeds, and [3M, 4M)."""
        if source != "normal":
            return False
        si = int(seed_int)
        if FORBIDDEN_SEED_LO <= si < FORBIDDEN_SEED_HI:
            self.forbidden_band_blocked += 1
            return False
        if si in self.excluded_ints:
            self.excluded_int_blocked += 1
            return False
        try:
            s_str = wire_to_seed(si)
        except Exception:
            return False
        job = EpisodeJob(
            characters=(self.char_id,),
            lineup=self.char_name,
            ascension=self.ascension,
            seed=s_str,
        )
        return self._pool.add(job, version=int(version))

    def sample_replay_seed(self, rng: np.random.Generator, *, current_version: int) -> int | None:
        """Draw a replay seed from the pool (respecting `p_hard`). Returns None if drawing a fresh seed."""
        if not self.cfg.on or len(self._pool) == 0:
            return None
        if float(rng.random()) >= self.p_hard:
            return None
        job = self._pool.sample(rng, current_version=int(current_version))
        if job is None or job.seed is None:
            return None
        si = int(seed_to_wire(job.seed))
        assert self.is_allowed(si), f"Seed safety violation in SoloLossSeedPool.sample_replay_seed: seed={si} ({job.seed})"
        return si

    def take_counters(self) -> dict[str, int]:
        c = self._pool.take_counters()
        c["forbidden_band_blocked"] = self.forbidden_band_blocked
        c["excluded_int_blocked"] = self.excluded_int_blocked
        c["pool_len"] = len(self._pool)
        self.forbidden_band_blocked = 0
        self.excluded_int_blocked = 0
        return c


def _make_cap_terminal_facts(f: Any, had_overflow: bool) -> Facts:
    ff = frame_facts(f)
    return Facts(
        msg_type=int(MsgType.TERMINAL),
        result=int(Result.LOSS),
        kind=ff.kind,
        total_floor=ff.total_floor,
        room_type=ff.room_type,
        in_combat=ff.in_combat,
        hp_frac=ff.hp_frac,
        n_actions=0,
        overflow=bool(ff.overflow or had_overflow),
        elites_won=ff.elites_won,
        bosses_won=ff.bosses_won,
        terminal_reason=int(TerminalReason.DECISION_CAP),
    )


def _make_aborted_facts(had_overflow: bool = False) -> Facts:
    return Facts(
        msg_type=int(MsgType.TERMINAL),
        result=int(Result.ABORTED),
        kind=0,
        total_floor=0,
        room_type=0,
        in_combat=False,
        hp_frac=0.0,
        n_actions=0,
        overflow=bool(had_overflow),
        elites_won=0,
        bosses_won=0,
        terminal_reason=0,
    )


def _with_overflow(ff: Facts, had_overflow: bool) -> Facts:
    if not had_overflow or ff.overflow:
        return ff
    return ff._replace(overflow=True)


def _ppo_worker_loop(
    conn: Any,
    wid: int,
    ch: str,
    n_hosts: int,
    host_cmd: str,
    vocab_dir: str,
    teacher_tok_dict: dict[str, Any] | None,
    excluded_seeds: set[int],
    seed_base: int,
    stagger_sec: float,
    startup_sem: Any = None,
    worker_precollate: bool = False,
    max_decisions_per_ep: int = 3000,
    excluded_seed_strs: frozenset[str] = frozenset(),
    hard_case_cfg: dict[str, Any] | None = None,
) -> None:
    """Dedicated per-character SpireHost worker for Stage C online PPO (with optional seed_replay)."""
    hosts: list[HostProcess] = []
    sem_held = False
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["RAYON_NUM_THREADS"] = "1"
        os.environ["DOTNET_TC_QuickJit"] = "0"
        os.environ["DOTNET_GCConserveMemory"] = "9"
        os.environ["DOTNET_EnableDiagnostics"] = "0"
        os.environ["DOTNET_PROCESSOR_COUNT"] = "1"

        assert STUDENT_RESET_FLAGS == 15131, f"Fair-play violation: STUDENT_RESET_FLAGS={STUDENT_RESET_FLAGS} != 15131"

        if wid > 0 and stagger_sec > 0.0:
            time.sleep(stagger_sec * wid)

        if startup_sem is not None:
            startup_sem.acquire()
            sem_held = True

        vocab = Vocab.load(str(Path(vocab_dir) / "vocab.json"))
        cid = vocab["character"].index[ch]
        s_tok_cfg = make_student_tokenizer_config()
        if teacher_tok_dict is None:
            t_tok_cfg = s_tok_cfg
            shared_encode = True
        else:
            t_tok_cfg = build(TokenizerConfig, teacher_tok_dict)
            shared_encode = teacher_matches_student_encode(t_tok_cfg, s_tok_cfg)
        t_tok = Tokenizer(vocab, t_tok_cfg)
        s_tok = t_tok if shared_encode else Tokenizer(vocab, s_tok_cfg)
        rng = np.random.default_rng(seed_base + wid * 1009)
        hosts = [HostProcess(HostConfig(command=(host_cmd,))) for _ in range(n_hosts)]

        hc_pool: SoloLossSeedPool | None = None
        if hard_case_cfg and str(hard_case_cfg.get("mode", "off")) == "seed_replay" and float(hard_case_cfg.get("p_hard", 0.0)) > 0.0:
            hc_pool = SoloLossSeedPool(
                p_hard=float(hard_case_cfg.get("p_hard", 0.3)),
                pool_size=int(hard_case_cfg.get("pool_size", 512)),
                max_replays=int(hard_case_cfg.get("max_replays", 3)),
                max_age_updates=int(hard_case_cfg.get("max_age_updates", 3000)),
                excluded_ints=excluded_seeds,
                excluded_strs=excluded_seed_strs,
                char_name=ch,
                char_id=cid,
                ascension=10,
            )

        ep_seq_ctr = 0
        policy_version = 0

        def reset_slot(si: int) -> dict[str, Any]:
            nonlocal ep_seq_ctr
            ep_seq_ctr += 1
            replay_seed = hc_pool.sample_replay_seed(rng, current_version=policy_version) if hc_pool is not None else None
            if replay_seed is not None:
                seed_i = int(replay_seed)
                source = "hard_seed"
            else:
                seed_i = sample_safe_train_seed(rng, excluded_seeds)
                source = "normal"
            assert is_seed_allowed(seed_i, excluded_seeds), f"Forbidden training seed selected: {seed_i}"
            f = hosts[si].reset(seed=seed_i, characters=(cid,), ascension=10, flags=STUDENT_RESET_FLAGS)
            cb = make_teacher_cycle_ban(vocab, t_tok_cfg)
            return {
                "ep_seq": ep_seq_ctr,
                "seed": seed_i,
                "source": source,
                "frame": f,
                "t_frame": None,
                "ts": None,
                "last_emitted_key": None,
                "cb": cb,
                "decisions": 0,
                "had_overflow": bool(f.flags & int(FrameFlag.OVERFLOW)),
            }

        slots: list[dict[str, Any]] = [reset_slot(si) for si in range(n_hosts)]

        def _maybe_record_lost_seed(st: dict[str, Any], res_name: str, overflow: bool) -> None:
            if hc_pool is None or overflow:
                return
            if st["source"] == "normal" and res_name in ("loss", "cap"):
                hc_pool.add_lost_seed(int(st["seed"]), version=policy_version, source="normal")

        def build_round_obs(term_events: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
            auto_skipped = 0
            forced_skipped = 0
            while True:
                # 1) Finalize finished or decision-capped slots
                for si in range(n_hosts):
                    st = slots[si]
                    f = st["frame"]
                    st["had_overflow"] = st["had_overflow"] or bool(f.flags & int(FrameFlag.OVERFLOW))
                    if (not f.is_obs) or st["decisions"] >= max_decisions_per_ep:
                        if not f.is_obs:
                            tf = _with_overflow(frame_facts(f), st["had_overflow"])
                            res_name = Result(f.result).name.lower()
                        else:
                            tf = _make_cap_terminal_facts(f, st["had_overflow"])
                            res_name = "cap"
                        _maybe_record_lost_seed(st, res_name, bool(tf.overflow))
                        term_events.append({
                            "wid": wid,
                            "slot_id": si,
                            "ep_seq": st["ep_seq"],
                            "char": ch,
                            "seed": st["seed"],
                            "source": st["source"],
                            "win": res_name == "win",
                            "result": res_name,
                            "floor": int(tf.total_floor),
                            "decisions": int(st["decisions"]),
                            "term_facts": tf,
                        })
                        slots[si] = reset_slot(si)

                # 2) Pipelined auto-step for raw n_actions < 2 frames WITHOUT clearing CycleBan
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
                            st = slots[si]
                            term_events.append({
                                "wid": wid,
                                "slot_id": si,
                                "ep_seq": st["ep_seq"],
                                "char": ch,
                                "seed": st["seed"],
                                "source": st["source"],
                                "win": False,
                                "result": "aborted",
                                "floor": 0,
                                "decisions": int(st["decisions"]),
                                "term_facts": _make_aborted_facts(st["had_overflow"]),
                            })
                            slots[si] = reset_slot(si)
                        else:
                            slots[si]["frame"] = res_f
                            slots[si]["had_overflow"] = slots[si]["had_overflow"] or bool(
                                res_f.flags & int(FrameFlag.OVERFLOW)
                            )
                            slots[si]["ts"] = None
                            slots[si]["t_frame"] = None
                    continue

                # 3) Batch-encode & CycleBan.observe ONLY unobserved slots
                need = [si for si in range(n_hosts) if slots[si]["ts"] is None]
                if need:
                    need_s_frames = [slots[si]["frame"] for si in need]
                    need_t_frames = (
                        need_s_frames
                        if shared_encode
                        else [strip_frame_for_teacher(f, t_tok_cfg) for f in need_s_frames]
                    )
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
                                st = slots[si]
                                term_events.append({
                                    "wid": wid,
                                    "slot_id": si,
                                    "ep_seq": st["ep_seq"],
                                    "char": ch,
                                    "seed": st["seed"],
                                    "source": st["source"],
                                    "win": False,
                                    "result": "aborted",
                                    "floor": 0,
                                    "decisions": int(st["decisions"]),
                                    "term_facts": _make_aborted_facts(st["had_overflow"]),
                                })
                                slots[si] = reset_slot(si)
                            else:
                                slots[si]["frame"] = res_f
                                slots[si]["had_overflow"] = slots[si]["had_overflow"] or bool(
                                    res_f.flags & int(FrameFlag.OVERFLOW)
                                )
                                slots[si]["ts"] = None
                                slots[si]["t_frame"] = None
                        continue

                # 4) All slots are at multi-legal decisions
                s_frames = [slots[si]["frame"] for si in range(n_hosts)]
                t_samples = [slots[si]["ts"] for si in range(n_hosts)]
                cb_hits = 0
                facts_list: list[Facts] = []
                ep_seqs: list[int] = []
                for si in range(n_hosts):
                    st = slots[si]
                    emit_key = (st["ep_seq"], int(s_frames[si].step_id))
                    assert emit_key != st["last_emitted_key"], (
                        f"DUPLICATE EMIT on worker={wid} ({ch}) slot={si}: key={emit_key}"
                    )
                    st["last_emitted_key"] = emit_key
                    if bool(np.any(t_samples[si].history[-CYCLE_BAN_SLOTS:] > 0)):
                        cb_hits += 1
                    facts_list.append(_with_overflow(frame_facts(s_frames[si]), st["had_overflow"]))
                    ep_seqs.append(int(st["ep_seq"]))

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
                    [True] * n_hosts,
                    [int(s_frames[si].gvals[G.IN_COMBAT]) != 0 for si in range(n_hosts)],
                    n_acts_list,
                )
                pkt["ep_seqs"] = np.asarray(ep_seqs, dtype=np.int64)
                pkt["facts"] = facts_list
                if worker_precollate:
                    max_na = max(1, max(n_acts_list)) if n_acts_list else 1
                    pkt["legal_mask"] = _build_legal_mask_np(t_samples, n_acts_list, max_na)
                counts_info: dict[str, Any] = {
                    "emitted": n_hosts,
                    "model_decisions": n_hosts,
                    "auto_skipped": auto_skipped,
                    "forced_skipped": forced_skipped,
                    "cb_hits": cb_hits,
                }
                if hc_pool is not None:
                    counts_info["hc_stats"] = hc_pool.take_counters()
                return pkt, counts_info

        term_init: list[dict[str, Any]] = []
        pkt0, cnt0 = build_round_obs(term_init)
        if sem_held and startup_sem is not None:
            startup_sem.release()
            sem_held = False
        conn.send(("READY", wid, ch, shared_encode))
        conn.send(("OBS", wid, ch, pkt0, term_init, cnt0))

        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "STOP":
                break
            if cmd == "STEP":
                actions: list[tuple[int, int]] = msg[1]
                if len(msg) >= 3 and msg[2] is not None:
                    policy_version = int(msg[2])
                sids: list[int | None] = []
                for si, act in actions:
                    st = slots[si]
                    cb = st["cb"]
                    if cb is not None and st["t_frame"] is not None:
                        cb.record(st["t_frame"], int(act))
                    st["decisions"] += 1
                    sids.append(st["frame"].step_id)
                nxt = pipelined_step_hosts(hosts, actions, sids)
                term_events: list[dict[str, Any]] = []
                for si, res_f in nxt.items():
                    if isinstance(res_f, Exception):
                        st = slots[si]
                        term_events.append({
                            "wid": wid,
                            "slot_id": si,
                            "ep_seq": st["ep_seq"],
                            "char": ch,
                            "seed": st["seed"],
                            "source": st["source"],
                            "win": False,
                            "result": "aborted",
                            "floor": 0,
                            "decisions": int(st["decisions"]),
                            "term_facts": _make_aborted_facts(st["had_overflow"]),
                        })
                        slots[si] = reset_slot(si)
                    else:
                        slots[si]["frame"] = res_f
                        slots[si]["had_overflow"] = slots[si]["had_overflow"] or bool(
                            res_f.flags & int(FrameFlag.OVERFLOW)
                        )
                        slots[si]["ts"] = None
                        slots[si]["t_frame"] = None
                pkt, cnt = build_round_obs(term_events)
                conn.send(("OBS", wid, ch, pkt, term_events, cnt))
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


class PPOCharWorkerPool:
    """Multi-character SpireHost worker pool for Stage C PPO with per-episode `Facts`,
    hard-case `seed_replay`, optional teacher-less mode, and crash timeout detection."""

    def __init__(
        self,
        chars: tuple[str, ...],
        workers_per_char: int,
        envs_per_worker: int,
        host_cmd: str,
        vocab_dir: str,
        t_tok_dicts: dict[str, dict[str, Any]] | None,
        excluded: set[int],
        seed: int,
        stagger_sec: float = 0.15,
        *,
        workers_by_char: dict[str, int] | None = None,
        startup_concurrency: int = 0,
        worker_precollate: bool = False,
        max_decisions_per_ep: int = 3000,
        recv_timeout_sec: float = 300.0,
        excluded_strs: frozenset[str] = frozenset(),
        hard_case_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.chars = chars
        self.worker_precollate = bool(worker_precollate)
        self.recv_timeout_sec = float(recv_timeout_sec)
        self.conns: list[Any] = []
        self.procs: list[mp.Process] = []
        self.conns_by_char: dict[str, list[tuple[int, Any]]] = {c: [] for c in chars}
        self.workers_by_char: dict[str, int] = {
            c: (int(workers_by_char[c]) if workers_by_char is not None else int(workers_per_char))
            for c in chars
        }
        self.envs_by_char: dict[str, int] = {c: w * int(envs_per_worker) for c, w in self.workers_by_char.items()}
        self.hc_totals: dict[str, int] = {
            "added": 0,
            "replays_started": 0,
            "evicted_max_replays": 0,
            "evicted_stale": 0,
            "evicted_capacity": 0,
            "excluded_blocked": 0,
            "forbidden_band_blocked": 0,
            "excluded_int_blocked": 0,
        }
        self.hc_pool_len_by_wid: dict[int, int] = {}
        ctx = mp.get_context("spawn")
        startup_sem = ctx.Semaphore(int(startup_concurrency)) if int(startup_concurrency) > 0 else None
        wid = 0
        for ch in chars:
            t_dict_ch = None if t_tok_dicts is None else t_tok_dicts.get(ch)
            for _ in range(self.workers_by_char[ch]):
                p_conn, c_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_ppo_worker_loop,
                    args=(
                        c_conn,
                        wid,
                        ch,
                        envs_per_worker,
                        host_cmd,
                        vocab_dir,
                        t_dict_ch,
                        excluded,
                        seed + 20000,
                        stagger_sec,
                        startup_sem,
                        self.worker_precollate,
                        int(max_decisions_per_ep),
                        excluded_strs,
                        hard_case_cfg,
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
        for idx, p_conn in enumerate(self.conns):
            if self.recv_timeout_sec > 0 and not p_conn.poll(self.recv_timeout_sec):
                raise TimeoutError(f"PPO worker {idx} timed out during startup after {self.recv_timeout_sec}s")
            msg = p_conn.recv()
            if msg[0] == "ERR":
                raise RuntimeError(f"PPO worker {msg[1]} ({msg[2]}) crashed on startup:\n{msg[3]}")
            assert msg[0] == "READY", f"Unexpected startup msg: {msg[0]}"
            _, _wid, w_ch, sh_enc = msg
            self.shared_encode_by_char[w_ch] = bool(sh_enc)

    def recv_char(
        self, ch: str
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        dict[str, int],
        list[np.ndarray | None],
    ]:
        """Receive one round of observations for character `ch`."""
        obs_items: list[dict[str, Any]] = []
        term_all: list[dict[str, Any]] = []
        legal_parts: list[np.ndarray | None] = []
        totals = {"emitted": 0, "model_decisions": 0, "auto_skipped": 0, "forced_skipped": 0, "cb_hits": 0}
        for wid_expected, c in self.conns_by_char[ch]:
            if self.recv_timeout_sec > 0 and not c.poll(self.recv_timeout_sec):
                raise TimeoutError(
                    f"PPO worker {wid_expected} ({ch}) stalled for >{self.recv_timeout_sec:.0f}s (crash detector)"
                )
            msg = c.recv()
            if msg[0] == "ERR":
                raise RuntimeError(f"PPO worker {msg[1]} ({msg[2]}) crashed:\n{msg[3]}")
            assert msg[0] == "OBS", f"Unexpected worker msg: {msg[0]}"
            _, wid_r, _ch_r, pkt, term_ev, cnt = msg
            unpacked = unpack_worker_round(pkt)
            ep_seqs = pkt["ep_seqs"]
            facts_list = pkt["facts"]
            for i, (si, ss, ts, _act_stu, is_cmb, n_a) in enumerate(unpacked):
                obs_items.append({
                    "wid": int(wid_r),
                    "slot_id": int(si),
                    "ep_seq": int(ep_seqs[i]),
                    "ss": ss,
                    "ts": ts,
                    "facts": facts_list[i],
                    "is_combat": bool(is_cmb),
                    "n_actions": int(n_a),
                })
            legal_parts.append(pkt.get("legal_mask"))
            if term_ev:
                term_all.extend(term_ev)
            for k in totals:
                totals[k] += int(cnt[k])
            hc_st = cnt.get("hc_stats")
            if isinstance(hc_st, dict):
                self.hc_pool_len_by_wid[int(wid_r)] = int(hc_st.get("pool_len", 0))
                for hk in self.hc_totals:
                    self.hc_totals[hk] += int(hc_st.get(hk, 0))
        return obs_items, term_all, totals, legal_parts

    def send_char(
        self,
        ch: str,
        actions_by_wid: dict[int, list[tuple[int, int]]],
        *,
        policy_version: int = 0,
    ) -> None:
        for wid, c in self.conns_by_char[ch]:
            c.send(("STEP", actions_by_wid[wid], int(policy_version)))

    def check_alive(self) -> None:
        """Crash detector: raise immediately if any worker process died unexpectedly."""
        for wid, p in enumerate(self.procs):
            if not p.is_alive():
                raise RuntimeError(f"PPO worker process {wid} died unexpectedly (exitcode={p.exitcode})")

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
                p.join(timeout=3)


__all__ = [
    "FORBIDDEN_SEED_HI",
    "FORBIDDEN_SEED_LO",
    "PPOCharWorkerPool",
    "SoloLossSeedPool",
    "is_seed_allowed",
    "load_all_excluded_seeds",
    "load_excluded_seed_ints",
    "sample_safe_train_seed",
]
