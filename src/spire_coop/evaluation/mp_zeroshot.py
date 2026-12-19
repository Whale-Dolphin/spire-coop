#!/usr/bin/env python3
"""Zero-shot & Trained Multiplayer Evaluation on SpireHost H5 (1 / 2 / 3 / 4 seats, A10, resumable, multiprocess).

Subcommands:
  - make_panel : Generate frozen seed panels in wire-int band [2^60, 2^61) (< 34^12),
                 mathematically disjoint from MOPD training seeds, [2^55, 2^60) picks panel,
                 < 10^10 numeric bands, and all existing spirenet/eval/panels/*.json.
                 Each episode's lineup is deterministically drawn with replacement from the 6
                 characters as a pure function of (wire_int, n_seats).
  - run        : Run multiplayer evaluation on SpireHost (A10) for:
                   * 6 per-character SpireNet A10 EMA teachers (`--policy teachers`)
                   * Solo `SpireToE2EStudent` (`spire_e2e_student/1`)
                   * Multi-seat `MultiSeatSpireStudent` M1 & M2 checkpoints
                     (`mp_spire_student/1`, `mp_m1_resume/1`, `mp_m2_resume/1`)
                 Supports explicit comm on/off switches, combat WAIT on/off switches,
                 single-process or spawn-based multiprocess (`--workers N`) execution,
                 and crash-safe JSONL resumption by `(n_seats, seed)`.

Seat-count conditioning note (`--seat-cond-mode`):
  All 6 released SpireNet teachers were trained exclusively as 1-seat A10 specialists:
  their FiLM/AdaLN `cond_seats.weight[1]` (norm ~0.29-0.43) and `cond_char.weight[own]`
  (norm ~0.38-0.45) are actively trained, while `cond_seats.weight[2..4]` (~0.13-0.18)
  and foreign `cond_char` rows (~0.13-0.18) are stale/decayed.
  - `override_sp` (default): After ego-seat rotation (`viewer_seat -> 0`, `G.ACTING_SEAT = 0`),
    overrides `sample.cond[1] = 1` and `sample.cond[2:6] = [own_char_id, 0, 0, 0]` so the
    FiLM modulation stays in-distribution for each specialist teacher while all multi-seat
    tokens (teammates, enemies, ally-targeted actions) remain intact in the attention sequence.
  - `native`: Keeps `sample.cond` verbatim (`cond[1] = n_seats`, `cond[2:2+n_seats] = lineup`).
"""
from __future__ import annotations

from spire_coop.config import (
    default_coop_panels_dir,
    default_host_cmd,
    default_spirenet_panels_dir,
    default_teacher_dir,
    default_vocab_path,
)
import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Enforce strict single-threaded & offline execution BEFORE importing torch / numpy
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

import numpy as np

from spire_coop.models.mp_coop_catalog import MpCoopCatalog, build_mp_coop_catalog
from spire_coop.multiplayer.env.mp_env import (
    CHARS,
    DEFAULT_MP_RESET_FLAGS,
    HelperAiConfig,
    MpEnvConfig,
    MultiplayerEnv,
    strip_frame_trailers,
)

DEFAULT_HOST_CMD = default_host_cmd()
DEFAULT_VOCAB_DIR = str(default_vocab_path().parent)
DEFAULT_CKPT_DIR = str(default_teacher_dir())
DEFAULT_MP_PANEL_DIR = str(default_coop_panels_dir())
DEFAULT_EXCL_PANEL_DIRS = (
    str(default_spirenet_panels_dir()),
    str(default_coop_panels_dir()),
)

TEACHER_CKPT_FILES: dict[str, str] = {
    "IRONCLAD": "IRONCLAD-S49-v41954-ema.pt",
    "SILENT": "SILENT-S35v3-v133333-ema.pt",
    "DEFECT": "DEFECT-S48-v31332-ema.pt",
    "REGENT": "REGENT-S58-v8515-ema.pt",
    "NECROBINDER": "NECROBINDER-S50-v43692-ema.pt",
    "FOOL": "FOOL-S44f-v186154-ema.pt",
}

# Disjoint wire-int band [2^60, 2^61), strictly above picks panel [2^55, 2^60) and < 34^12 (~2^61.05)
MP_PANEL_INT_LO: int = 1 << 60
MP_PANEL_INT_HI: int = 1 << 61
MAX_SEED_WIRE_INT: int = 34**12  # 2,386,420,683,693,101,056


def splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def lineup_from_seed(wire_int: int, n_seats: int) -> tuple[str, ...]:
    """Deterministically draw `n_seats` characters WITH replacement from CHARS based on (wire_int, n_seats)."""
    if n_seats not in (1, 2, 3, 4):
        raise ValueError(f"unsupported n_seats={n_seats}")
    state = (int(wire_int) ^ (int(n_seats) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    out: list[str] = []
    for k in range(n_seats):
        state = splitmix64(state + k + 1)
        out.append(CHARS[state % len(CHARS)])
    return tuple(out)


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    z2 = z * z
    denom = 1.0 + z2 / n
    c = (p + z2 / (2.0 * n)) / denom
    h = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return (max(0.0, c - h), min(1.0, c + h))


# ============================================================================
# Panel Generation
# ============================================================================


def collect_excluded_seeds(dirs: tuple[str, ...]) -> tuple[set[str], set[int], list[str]]:
    from spire.actor import canonical_seed, seed_to_wire

    excl_strs: set[str] = set()
    excl_ints: set[int] = set()
    sources: list[str] = []
    for d_str in dirs:
        pdir = Path(d_str)
        if not pdir.exists():
            continue
        for p in sorted(pdir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            found: list[Any] = []
            if isinstance(d.get("seeds"), list):
                found.extend(d["seeds"])
            if isinstance(d.get("seeds_by_char"), dict):
                for lst in d["seeds_by_char"].values():
                    if isinstance(lst, list):
                        found.extend(lst)
            if isinstance(d.get("episodes"), list):
                for ep in d["episodes"]:
                    if isinstance(ep, dict) and "seed" in ep:
                        found.append(ep["seed"])
            if found:
                sources.append(f"{p.name}({len(found)})")
                for s in found:
                    if isinstance(s, str):
                        cs = canonical_seed(s)
                        excl_strs.add(cs)
                        try:
                            excl_ints.add(int(seed_to_wire(cs)))
                        except Exception:
                            pass
                    elif isinstance(s, int):
                        excl_ints.add(int(s))
    return excl_strs, excl_ints, sources


def cmd_make_panel(args: argparse.Namespace) -> int:
    from spire.actor import seed_to_wire, wire_to_seed

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seats_list = [int(s) for s in args.seats]
    for s in seats_list:
        if s not in (1, 2, 3, 4):
            raise ValueError(f"--seats entries must be in {{1, 2, 3, 4}}, got {s}")
    n_ep = int(args.n_episodes)
    assert MP_PANEL_INT_LO < MP_PANEL_INT_HI < MAX_SEED_WIRE_INT

    excl_strs, excl_ints, sources = collect_excluded_seeds(DEFAULT_EXCL_PANEL_DIRS)
    # Use a single stream across seats_list and pre-seed used_* from any existing mp_zeroshot_*.json in out_dir
    # so generating e.g. `--seats 3` standalone stays 100% disjoint from existing s1 / s2 / s4 panels!
    rng = np.random.default_rng(int(args.rng_seed))
    used_ints: set[int] = set()
    used_strs: set[str] = set()
    existing_mp_panels: list[str] = []
    for existing_p in sorted(out_dir.glob("mp_zeroshot_*.json")):
        try:
            d_ex = json.loads(existing_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        eps_ex = d_ex.get("episodes", [])
        if eps_ex:
            existing_mp_panels.append(f"{existing_p.name}({len(eps_ex)})")
            for ep in eps_ex:
                if "seed" in ep:
                    used_strs.add(str(ep["seed"]))
                if "wire_int" in ep:
                    used_ints.add(int(ep["wire_int"]))
    sources.extend(existing_mp_panels)

    for n_seats in seats_list:
        out_path = out_dir / f"mp_zeroshot_s{n_seats}_n{n_ep}.json"
        if out_path.exists() and not args.force:
            d = json.loads(out_path.read_text(encoding="utf-8"))
            print(f"[make_panel] Frozen panel already exists: {out_path} ({len(d['episodes'])} episodes)", flush=True)
            for ep in d["episodes"]:
                used_strs.add(ep["seed"])
                used_ints.add(int(ep["wire_int"]))
            continue

        episodes: list[dict[str, Any]] = []
        panel_ints: list[int] = []
        while len(episodes) < n_ep:
            x = int(rng.integers(MP_PANEL_INT_LO, MP_PANEL_INT_HI, dtype=np.int64))
            if x in excl_ints or x in used_ints:
                continue
            s = wire_to_seed(x)
            if s in excl_strs or s in used_strs:
                continue
            assert seed_to_wire(s) == x
            used_ints.add(x)
            used_strs.add(s)
            panel_ints.append(x)
            lu = list(lineup_from_seed(x, n_seats))
            episodes.append(
                {
                    "idx": len(episodes),
                    "seed": s,
                    "wire_int": x,
                    "n_seats": n_seats,
                    "lineup": lu,
                }
            )

        assert min(panel_ints) >= MP_PANEL_INT_LO
        assert max(panel_ints) < MP_PANEL_INT_HI < MAX_SEED_WIRE_INT
        assert set(panel_ints).isdisjoint(excl_ints)

        payload = {
            "name": f"mp_zeroshot_s{n_seats}_n{n_ep}_v1",
            "n_seats": n_seats,
            "ascension": 10,
            "n_episodes": n_ep,
            "rng_seed": int(args.rng_seed),
            "wire_int_band": [MP_PANEL_INT_LO, MP_PANEL_INT_HI],
            "lineup_rule": "splitmix64(wire_int ^ (n_seats * 0x9E3779B97F4A7C15)), with replacement from 6 CHARS",
            "disjointness_proof": {
                "band_lo": MP_PANEL_INT_LO,
                "band_hi": MP_PANEL_INT_HI,
                "max_seed_wire_int_34pow12": MAX_SEED_WIRE_INT,
                "panel_min_wire_int": min(panel_ints),
                "panel_max_wire_int": max(panel_ints),
                "strictly_above_picks_panel_2pow60": min(panel_ints) >= (1 << 60),
                "strictly_below_34pow12": max(panel_ints) < MAX_SEED_WIRE_INT,
                "excluded_panel_files": sources,
                "excluded_unique_seeds": len(excl_strs),
                "overlap_with_excluded": 0,
            },
            "episodes": episodes,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[make_panel] Wrote {out_path} | seats={n_seats} n={n_ep} | "
            f"wire_range=[{min(panel_ints)}, {max(panel_ints)}] | overlap=0",
            flush=True,
        )
    return 0


# ============================================================================
# Teacher Bank & Per-Seat Inference
# ============================================================================


def _softmax_masked(logits: np.ndarray) -> np.ndarray:
    """Stable softmax over finite entries of `logits`; masked (`-inf`) entries get 0.0."""
    z = np.asarray(logits, dtype=np.float64)
    out = np.zeros_like(z, dtype=np.float32)
    fin = np.isfinite(z)
    if not bool(fin.any()):
        if len(out) > 0:
            out[0] = 1.0
        return out
    zm = z[fin]
    zm = zm - float(np.max(zm))
    ex = np.exp(zm)
    s = float(np.sum(ex))
    out[fin] = (ex / max(s, 1e-12)).astype(np.float32)
    return out


def _make_cycle_ban(t_tok: Any, vocab_dir: Path) -> Any:
    from spire.cycle import CycleBan
    from spire.removal import load_rule

    if not getattr(t_tok.config, "cycle_ban", False):
        return None
    rem_rule = None
    if getattr(t_tok.config, "removal_rule", False) and getattr(t_tok.config, "removal_ratings", None):
        rp = vocab_dir / str(t_tok.config.removal_ratings)
        if rp.exists():
            rem_rule = load_rule(t_tok.vocab, rp)
    return CycleBan(
        t_tok.vocab,
        commit_select=t_tok.config.commit_select,
        removal=rem_rule,
        mode=t_tok.config.rules_mode,
        mask_dominated_potion_discard=t_tok.config.mask_dominated_potion_discard,
        mask_reward_relic_before_card=t_tok.config.mask_reward_relic_before_card,
    )


class TeacherBank:
    """Lazily loads per-character SpireNet A10 EMA teachers on CPU (single-threaded)."""

    policy_name: str = "teachers"

    def __init__(self, ckpt_dir: Path, vocab_dir: Path, seat_cond_mode: str = "override_sp") -> None:
        if seat_cond_mode not in ("override_sp", "native"):
            raise ValueError(f"invalid seat_cond_mode: {seat_cond_mode!r}")
        self.ckpt_dir = ckpt_dir
        self.vocab_dir = vocab_dir
        self.seat_cond_mode = seat_cond_mode
        self.ckpt_tag: str | None = None
        self.ckpt_format: str = "spirenet_teachers"
        self.ckpt_stage: str = "TEACHERS"
        self.is_multiseat: bool = False
        self.enable_wait: bool = False
        self.comm_enabled: bool = False
        self.comm_intents: bool = False
        self._cache: dict[str, tuple[Any, Any]] = {}  # char_name -> (net, tok)

    def get(self, char_name: str) -> tuple[Any, Any]:
        key = char_name.upper()
        if key not in self._cache:
            from spire.evalpanel import load_policy_net

            ckpt_path = self.ckpt_dir / TEACHER_CKPT_FILES[key]
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing teacher checkpoint for {key}: {ckpt_path}")
            t0 = time.perf_counter()
            net, tok, _ver, _extra = load_policy_net(
                ckpt_path,
                device="cpu",
                weights="ema",
                vocab_path=self.vocab_dir / "vocab.json",
                catalog_path=self.vocab_dir / "catalog.json",
            )
            net.eval()
            print(
                f"[teacher] Loaded {key} ({ckpt_path.name}) in {time.perf_counter() - t0:.2f}s "
                f"| struct_obs={tok.config.structured_obs} pub_v2={tok.config.public_inputs_v2}",
                flush=True,
            )
            self._cache[key] = (net, tok)
        return self._cache[key]

    def new_cycle_bans(self, lineup: tuple[str, ...]) -> list[Any]:
        bans: list[Any] = []
        for ch in lineup:
            _net, tok = self.get(ch)
            bans.append(_make_cycle_ban(tok, self.vocab_dir))
        return bans

    def act_greedy(
        self,
        obs: Any,
        cycle_ban: Any | None,
        intent_cache: dict[int, list[Any]] | None = None,
        *,
        return_probs: bool = False,
    ) -> int | tuple[int, np.ndarray]:
        import torch

        del intent_cache
        net, tok = self.get(obs.character_name)
        # Adapt trailer tables to this teacher's TokenizerConfig (SILENT=20, DEFECT=21, others=27)
        adapted_frame = strip_frame_trailers(
            obs.ego_frame,
            keep_structured_refs=bool(tok.config.structured_obs),
            keep_public_inputs_v2=bool(tok.config.public_inputs_v2),
        )
        sample = tok.encode(adapted_frame)

        # Seat-count & character conditioning override for 1-seat A10 specialist teachers
        if self.seat_cond_mode == "override_sp" and obs.n_seats > 1:
            cond = sample.cond.copy()
            cond[1] = 1
            cond[2] = obs.character_id
            cond[3:6] = 0
            sample.cond = cond

        if cycle_ban is not None:
            cycle_ban.observe(adapted_frame, sample)

        n_sh = int(adapted_frame.n_actions)
        batch = tok.collate([sample])
        with torch.inference_mode():
            logits = net(batch)["logits"][0, :n_sh].float().numpy()

        # Fallback if CycleBan masked every action (should not happen, defensive guard)
        if not bool(np.isfinite(logits).any()):
            act = 0
        else:
            act = int(np.argmax(logits))

        if cycle_ban is not None and cycle_ban.observed is not None:
            cycle_ban.record(adapted_frame, act)
        if return_probs:
            return act, _softmax_masked(logits)
        return act


_MP_STUDENT_FORMATS: frozenset[str] = frozenset(
    {
        "mp_spire_student/1",
        "mp_m1_resume/1",
        "mp_m2_resume/1",
        "mp_ppo_student/1",
        "mp_m2_student/1",
    }
)
_MP_RESUME_FORMATS: frozenset[str] = frozenset({"mp_m1_resume/1", "mp_m2_resume/1"})


def _resolve_student_weights_key(ck: dict[str, Any], fmt: str, weights_key: str) -> str:
    if weights_key != "auto":
        if weights_key not in ck or not isinstance(ck[weights_key], dict):
            raise KeyError(f"Requested --student-weights={weights_key!r} not found in checkpoint keys: {list(ck.keys())}")
        return weights_key
    if fmt in _MP_RESUME_FORMATS:
        pref = ("ema_state_dict", "student_state_dict", "actor_ema", "actor_state_dict", "state_dict", "ema", "model")
    else:
        pref = ("state_dict", "ema", "ema_state_dict", "actor_ema", "model", "student_state_dict", "actor_state_dict")
    chosen = next((k for k in pref if k in ck and isinstance(ck[k], dict)), None)
    if chosen is None:
        raise KeyError(f"Student checkpoint lacks recognizable weight dict among {pref}; keys={list(ck.keys())}")
    return chosen


class StudentPolicyAdapter:
    """Single shared `SpireToE2EStudent` OR `MultiSeatSpireStudent` controlling all seats.

    Automatically detects checkpoint format:
      - `spire_e2e_student/1`: solo `SpireToE2EStudent` (e.g., 41M / 12.3M zero-shot baseline)
      - `mp_spire_student/1`: `MultiSeatSpireStudent` EMA checkpoint (both M1 MOPD & M2 CTDE PPO)
      - `mp_m1_resume/1` / `mp_m2_resume/1`: full M1 / M2 resume state (loads `ema_state_dict` by default)
      - `mp_ppo_student/1` / `mp_m2_student/1`: alternate M2 student export tags
    Supports relative seat embeddings, seat-count FiLM, comm_on/off private options (and optional
    teammate top-k intents), and combat WAIT action toggle.
    """

    policy_name: str = "student"

    def __init__(
        self,
        ckpt_path: Path,
        vocab_dir: Path,
        *,
        seat_cond_mode: str = "override_sp",
        weights_key: str = "auto",
        use_cycle_ban: bool = True,
        comm_enabled: bool = False,
        enable_wait: bool = False,
        comm_intents: bool = False,
        device: str = "cpu",
    ) -> None:
        import torch
        from spire.tokenize import CYCLE_BAN_SLOTS, Tokenizer, TokenizerConfig
        from spire.train import build
        from spire.vocab import Catalog, Vocab
        from spire_coop.models.solo_student import (
            STUDENT_FORMAT,
            SpireToE2EStudent,
            StudentConfig,
            make_student_tokenizer_config,
        )

        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing student checkpoint: {ckpt_path}")
        self.ckpt_path = ckpt_path
        self.ckpt_tag = ckpt_path.name
        self.vocab_dir = vocab_dir
        self.seat_cond_mode = seat_cond_mode
        self.use_cycle_ban = bool(use_cycle_ban)
        self.comm_enabled = bool(comm_enabled)
        self.enable_wait = bool(enable_wait)
        self.dev = torch.device(device)
        self.use_cuda = self.dev.type == "cuda"
        self._cycle_ban_slots = int(CYCLE_BAN_SLOTS)

        t0 = time.perf_counter()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fmt = str(ck.get("format", STUDENT_FORMAT))
        self.ckpt_format = fmt
        meta = ck.get("meta") if isinstance(ck.get("meta"), dict) else {}
        if "stage" in meta:
            self.ckpt_stage = str(meta["stage"])
        elif fmt == "mp_m2_resume/1":
            self.ckpt_stage = f"M2_RESUME_{ck.get('phase', 'ppo')}"
        elif fmt == "mp_m1_resume/1":
            self.ckpt_stage = "M1_RESUME"
        elif fmt in _MP_STUDENT_FORMATS:
            self.ckpt_stage = "M1_OR_M2_MP"
        else:
            self.ckpt_stage = "SOLO"

        self.is_multiseat = fmt in _MP_STUDENT_FORMATS
        if (not self.is_multiseat) and fmt != STUDENT_FORMAT:
            raise ValueError(
                f"Unsupported student checkpoint format {fmt!r} "
                f"(expected {STUDENT_FORMAT!r} or one of {sorted(_MP_STUDENT_FORMATS)})"
            )

        vocab = Vocab.load(vocab_dir / "vocab.json")
        if "vocab_hash" in ck and int(ck["vocab_hash"]) != int(vocab.hash):
            raise ValueError(f"Student vocab_hash {ck['vocab_hash']} != live vocab.hash {vocab.hash}")
        catalog = Catalog.load(vocab_dir / "catalog.json", vocab)

        tok_cfg_raw = ck.get("tokenizer_config")
        tok_cfg = build(TokenizerConfig, tok_cfg_raw) if tok_cfg_raw is not None else make_student_tokenizer_config()
        stu_cfg_raw = ck.get("student_config")
        stu_cfg = StudentConfig.from_dict(stu_cfg_raw) if stu_cfg_raw is not None else StudentConfig()

        self.tok = Tokenizer(vocab, tok_cfg)
        base_net = SpireToE2EStudent(self.tok.layout, catalog, stu_cfg)

        chosen_key = _resolve_student_weights_key(ck, fmt, weights_key)
        self.weights_key = chosen_key

        sd_raw = ck[chosen_key]
        sd = {k.removeprefix("_orig_mod."): (v.float() if v.is_floating_point() else v) for k, v in sd_raw.items()}

        if self.is_multiseat:
            from spire_coop.models.mp_student import MultiSeatConfig, MultiSeatSpireStudent

            ms_raw = ck.get("multi_seat_config")
            if isinstance(ms_raw, dict):
                valid_fields = {f.name for f in dataclasses.fields(MultiSeatConfig)}
                filtered_ms = {k: v for k, v in ms_raw.items() if k in valid_fields}
                mp_cfg = MultiSeatConfig(**filtered_ms)
            else:
                mp_cfg = MultiSeatConfig()
            self.net: Any = MultiSeatSpireStudent.from_solo_student(base_net, self.tok.layout, mp_cfg)
            self.net.load_mp_state_dict(sd, strict_base=True)
            self.policy_name = "mp_student"
        else:
            base_net.load_state_dict(sd, strict=True)
            self.net = base_net
            self.policy_name = "student"
            if self.enable_wait:
                print(
                    f"[{self.policy_name}] Note: solo checkpoint has no WAIT head; forcing enable_wait=False",
                    flush=True,
                )
                self.enable_wait = False

        self.net.to(self.dev).eval()
        n_params = sum(p.numel() for p in self.net.parameters())
        print(
            f"[{self.policy_name}] Loaded {ckpt_path.name} (fmt={fmt}, stage={self.ckpt_stage}, key={chosen_key}, "
            f"params={n_params/1e6:.2f}M) in {time.perf_counter() - t0:.2f}s | dev={self.dev} "
            f"comm={self.comm_enabled} wait={self.enable_wait} "
            f"struct_obs={tok_cfg.structured_obs} pub_v2={tok_cfg.public_inputs_v2} cycle_ban_ext={self.use_cycle_ban}",
            flush=True,
        )

    def new_cycle_bans(self, lineup: tuple[str, ...]) -> list[Any]:
        if not self.use_cycle_ban:
            return [None for _ in lineup]
        from spire.cycle import CycleBan

        return [
            CycleBan(
                self.tok.vocab,
                commit_select=False,
                mode="mask",
                mask_dominated_potion_discard=True,
            )
            for _ in lineup
        ]

    def act_greedy(
        self,
        obs: Any,
        cycle_ban: Any | None,
        *,
        disable_wait_override: bool = False,
        return_probs: bool = False,
    ) -> int | tuple[int, np.ndarray]:
        import torch

        adapted_frame = strip_frame_trailers(
            obs.ego_frame,
            keep_structured_refs=bool(self.tok.config.structured_obs),
            keep_public_inputs_v2=bool(self.tok.config.public_inputs_v2),
        )
        sample = self.tok.encode(adapted_frame)

        # Keep cond aligned with acting seat's character for solo students
        if (not self.is_multiseat) and self.seat_cond_mode == "override_sp" and obs.n_seats > 1:
            cond = sample.cond.copy()
            cond[1] = 1
            cond[2] = obs.character_id
            cond[3:6] = 0
            sample.cond = cond

        if cycle_ban is not None:
            cycle_ban.observe(adapted_frame, sample)

        batch = self.tok.collate([sample])
        if self.use_cuda:
            batch = {k: (v.to(self.dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

        # CRITICAL: obs.n_actions includes the virtual WAIT action when obs.has_wait is True;
        # SpireHost action count is adapted_frame.n_actions == len(obs.legal_host_actions).
        n_sh = int(adapted_frame.n_actions)
        use_wait_slot = False
        c_on = False
        ns = int(obs.n_seats)
        if self.is_multiseat:
            from spire_coop.multiplayer.env.env_adapter import _private_snapshots_to_comm_options
            from spire_coop.models.mp_student import (
                COMM_MODE_OFF,
                COMM_MODE_ON,
                COMM_MODE_SOLO,
                SingleSeatExtras,
                collate_mp_extras,
            )

            c_on = bool(obs.comm_enabled) if ns > 1 else False
            c_mode = COMM_MODE_SOLO if ns == 1 else (COMM_MODE_ON if c_on else COMM_MODE_OFF)
            use_wait_slot = bool(
                (not disable_wait_override) and self.enable_wait and self.net.mp_cfg.use_wait_action and ns > 1
            )
            priv_opts = (
                _private_snapshots_to_comm_options(dict(obs.teammate_private_screens), use_rel_seat=True)
                if c_on
                else []
            )
            w_rel = tuple(bool(x) for x in getattr(obs, "waiting_rel_seats", ()))
            if len(w_rel) != ns:
                w_rel = tuple(False for _ in range(ns))
            se = SingleSeatExtras(
                acting_seat=0,  # ego_frame always has viewer rotated to seat 0
                n_seats=ns,
                comm_mode=c_mode,
                seat_action_mask=np.ones(n_sh, dtype=np.bool_),
                wait_legal=(bool(obs.has_wait) if use_wait_slot else None),
                comm_options=priv_opts,
                waiting_rel_seats=w_rel,
                wait_streak=int(getattr(obs, "wait_streak", 0)),
                max_wait_streak=int(getattr(obs, "max_wait_streak", 64)),
            )
            max_sh = int(batch["act_mask"].shape[1])
            mp_ex = collate_mp_extras([se], self.tok.layout, max_sh, device=self.dev, force_wait_slot=use_wait_slot)
            with torch.inference_mode():
                z_all = self.net.policy(batch, mp_ex, bf16=self.use_cuda)[0].float().cpu().numpy()
            if use_wait_slot:
                logits = np.concatenate([z_all[:n_sh], z_all[max_sh : max_sh + 1]])
            else:
                logits = z_all[:n_sh]
        else:
            with torch.inference_mode():
                logits = self.net.policy(batch, bf16=self.use_cuda)[0, :n_sh].float().cpu().numpy()

        # Apply external CycleBan mask to SpireHost actions [:n_sh] (never mask WAIT!)
        if cycle_ban is not None and n_sh > 0:
            bans = sample.history[-self._cycle_ban_slots :]
            masked_sh = logits[:n_sh].copy()
            for b in bans.tolist():
                if b > 0 and (b - 1) < n_sh:
                    masked_sh[b - 1] = -np.inf
            if bool(np.isfinite(masked_sh).any()):
                logits = logits.copy()
                logits[:n_sh] = masked_sh

        act = int(np.argmax(logits)) if bool(np.isfinite(logits).any()) else 0
        is_wait = use_wait_slot and bool(obs.has_wait) and (act == n_sh)
        if (not is_wait) and act >= n_sh:
            # Defensive guard: never emit an out-of-range SpireHost index when WAIT is illegal
            sh_logits = logits[:n_sh]
            act = int(np.argmax(sh_logits)) if (n_sh > 0 and bool(np.isfinite(sh_logits).any())) else 0

        if cycle_ban is not None and cycle_ban.observed is not None:
            if is_wait or act in cycle_ban.active_bans:
                cycle_ban.observed = None
            else:
                cycle_ban.record(adapted_frame, act)
        out_act = int(obs.wait_action_index) if is_wait else act
        if return_probs:
            return out_act, _softmax_masked(logits)
        return out_act


# ============================================================================
# Resume Helper & Summary Builder
# ============================================================================


def load_completed_jsonl(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """Read existing JSONL safely for resume: skip corrupt trailing lines, last record per (n_seats, seed) wins."""
    done: dict[tuple[int, str], dict[str, Any]] = {}
    if not path.exists():
        return done
    bad = 0
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except Exception as exc:
            bad += 1
            print(f"[WARN] Skipping corrupt JSONL line {path.name}:{lineno}: {exc}", flush=True)
            continue
        if "n_seats" in rec and "seed" in rec:
            done[(int(rec["n_seats"]), str(rec["seed"]))] = rec
    if bad:
        print(f"[WARN] Skipped {bad} corrupt line(s) in {path}", flush=True)
    return done


def summarize_records(records: list[dict[str, Any]], seat_cond_mode: str) -> dict[str, Any]:
    n_total = len(records)
    wins = sum(1 for r in records if r.get("outcome") == "win")
    losses = sum(1 for r in records if r.get("outcome") == "loss")
    errors = sum(1 for r in records if r.get("outcome") not in ("win", "loss"))
    n_valid = wins + losses

    err_breakdown: dict[str, int] = {}
    for r in records:
        if r.get("outcome") not in ("win", "loss"):
            key = str(r.get("error") or r.get("terminal_reason") or "UNKNOWN_ERROR")
            err_breakdown[key] = err_breakdown.get(key, 0) + 1

    tot_host_dec = sum(int(r.get("host_decisions", 0)) for r in records)
    tot_env_dec = sum(int(r.get("env_decisions", 0)) for r in records)
    tot_wait_dec = sum(int(r.get("wait_actions", 0)) for r in records)
    tot_wait_legal = sum(int(r.get("wait_legal_decisions", 0)) for r in records)
    tot_combat_dec = sum(int(r.get("combat_decisions", 0)) for r in records)
    tot_tr_rounds = sum(int(r.get("treasure_rounds", 0)) for r in records)
    tot_tr_coll = sum(int(r.get("treasure_collisions", 0)) for r in records)
    tot_rest_dec = sum(int(r.get("rest_decisions", 0)) for r in records)
    tot_mend_act = sum(int(r.get("mend_actions", 0)) for r in records)
    mend_hp_ratios: list[float] = []
    for r in records:
        for v in r.get("mend_target_hp_ratios", []):
            mend_hp_ratios.append(float(v))
    tot_pot_self = sum(int(r.get("potion_self_uses", 0)) for r in records)
    tot_pot_ally = sum(int(r.get("potion_ally_uses", 0)) for r in records)
    tot_pot_enemy = sum(int(r.get("potion_enemy_uses", 0)) for r in records)
    tot_pre_vuln_before = sum(int(r.get("pre_vuln_tm_attacks_before", 0)) for r in records)
    tot_pre_vuln_after = sum(int(r.get("pre_vuln_tm_attacks_after", 0)) for r in records)
    tot_vuln_events = sum(int(r.get("vuln_events", 0)) for r in records)
    tot_vuln_followups = sum(int(r.get("vuln_events_with_followup", 0)) for r in records)
    tot_vo_opps = sum(int(r.get("vuln_order_opps", 0)) for r in records)
    tot_vo_yields = sum(int(r.get("vuln_order_yields", 0)) for r in records)
    tot_vo_waits = sum(int(r.get("vuln_order_waits", 0)) for r in records)
    tot_vo_preempt = sum(int(r.get("vuln_order_preempt_atks", 0)) for r in records)
    tot_fv_opps = sum(int(r.get("fresh_vuln_opps", 0)) for r in records)
    tot_fv_plays = sum(int(r.get("fresh_vuln_plays", 0)) for r in records)
    tot_fv_psum = sum(float(r.get("fresh_vuln_prob_sum", 0.0)) for r in records)
    tot_fw_opps = sum(int(r.get("fresh_weak_opps", 0)) for r in records)
    tot_fw_plays = sum(int(r.get("fresh_weak_plays", 0)) for r in records)
    tot_fw_psum = sum(float(r.get("fresh_weak_prob_sum", 0.0)) for r in records)
    tot_tb_checks = sum(int(r.get("team_buff_tgt_checks", 0)) for r in records)
    tot_tb_valid = sum(int(r.get("team_buff_tgt_valid", 0)) for r in records)
    ally_spreads: list[float] = []
    for r in records:
        for v in r.get("ally_target_prob_spreads", []):
            ally_spreads.append(float(v))
    tot_wait_foll = sum(int(r.get("wait_followed_steps", 0)) for r in records)
    tot_wait_prod = sum(int(r.get("wait_productive_steps", 0)) for r in records)
    tot_mp_rew = sum(int(r.get("mp_only_reward_offers", 0)) for r in records)
    tot_mp_pick = sum(int(r.get("mp_only_reward_picked", 0)) for r in records)
    tot_mp_hand = sum(int(r.get("mp_only_hand_turns", 0)) for r in records)
    tot_mp_play = sum(int(r.get("mp_only_cards_played", 0)) for r in records)
    tot_sh_evt = sum(int(r.get("shared_events_seen", 0)) for r in records)
    tot_sh_dec = sum(int(r.get("shared_event_decisions", 0)) for r in records)
    tot_sec = sum(float(r.get("elapsed_s", 0.0)) for r in records)
    floors = [int(r.get("final_floor", 0)) for r in records if r.get("outcome") in ("win", "loss")]

    mend_bins = {
        "<30%": sum(1 for x in mend_hp_ratios if x < 0.30),
        "30-50%": sum(1 for x in mend_hp_ratios if 0.30 <= x < 0.50),
        "50-75%": sum(1 for x in mend_hp_ratios if 0.50 <= x < 0.75),
        ">=75%": sum(1 for x in mend_hp_ratios if x >= 0.75),
    }
    pot_friendly = tot_pot_self + tot_pot_ally

    ci_valid = wilson_ci(wins, n_valid)
    ci_all = wilson_ci(wins, n_total)
    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "wins": wins,
        "losses": losses,
        "errors": errors,
        "error_rate": round(errors / n_total, 4) if n_total else 0.0,
        "error_breakdown": err_breakdown,
        "win_rate_valid": round(wins / n_valid, 4) if n_valid else None,
        "win_rate_valid_ci95": [round(ci_valid[0], 4), round(ci_valid[1], 4)] if n_valid else None,
        "win_rate_all": round(wins / n_total, 4) if n_total else None,
        "win_rate_all_ci95": [round(ci_all[0], 4), round(ci_all[1], 4)] if n_total else None,
        "mean_floor_valid": round(float(np.mean(floors)), 2) if floors else None,
        "total_host_decisions": tot_host_dec,
        "total_env_decisions": tot_env_dec,
        "total_wait_actions": tot_wait_dec,
        "total_wait_legal_decisions": tot_wait_legal,
        "total_combat_decisions": tot_combat_dec,
        "wait_rate_all": round(tot_wait_dec / max(1, tot_env_dec), 5) if tot_env_dec else 0.0,
        "wait_rate_legal": round(tot_wait_dec / max(1, tot_wait_legal), 5) if tot_wait_legal else 0.0,
        "wait_rate_combat": round(tot_wait_dec / max(1, tot_combat_dec), 5) if tot_combat_dec else 0.0,
        "mean_wait_per_episode": round(tot_wait_dec / n_total, 2) if n_total else 0.0,
        "treasure_rounds": tot_tr_rounds,
        "treasure_collisions": tot_tr_coll,
        "treasure_collision_rate": round(tot_tr_coll / tot_tr_rounds, 4) if tot_tr_rounds else None,
        "rest_decisions": tot_rest_dec,
        "mend_actions": tot_mend_act,
        "mend_rate_on_rest": round(tot_mend_act / tot_rest_dec, 4) if tot_rest_dec else None,
        "mend_target_hp_mean": round(float(np.mean(mend_hp_ratios)), 4) if mend_hp_ratios else None,
        "mend_target_hp_p50": round(float(np.median(mend_hp_ratios)), 4) if mend_hp_ratios else None,
        "mend_target_hp_bins": mend_bins,
        "potion_self_uses": tot_pot_self,
        "potion_ally_uses": tot_pot_ally,
        "potion_enemy_uses": tot_pot_enemy,
        "potion_self_frac_of_friendly": round(tot_pot_self / pot_friendly, 4) if pot_friendly else None,
        "potion_ally_frac_of_friendly": round(tot_pot_ally / pot_friendly, 4) if pot_friendly else None,
        # 6 collaboration metrics (ANALYSIS_mp_coop_buffs_debuffs_20261209.md §4.3)
        "pre_vuln_attack_waste_rate": (
            round(tot_pre_vuln_before / (tot_pre_vuln_before + tot_pre_vuln_after), 4)
            if (tot_pre_vuln_before + tot_pre_vuln_after) > 0
            else None
        ),
        "vuln_same_turn_followup_rate": (
            round(tot_vuln_followups / tot_vuln_events, 4) if tot_vuln_events > 0 else None
        ),
        "vuln_order_yield_rate": round(tot_vo_yields / tot_vo_opps, 4) if tot_vo_opps > 0 else None,
        "vuln_order_wait_rate": round(tot_vo_waits / tot_vo_opps, 4) if tot_vo_opps > 0 else None,
        "vuln_order_preempt_atk_rate": round(tot_vo_preempt / tot_vo_opps, 4) if tot_vo_opps > 0 else None,
        "fresh_vuln_play_rate": round(tot_fv_plays / tot_fv_opps, 4) if tot_fv_opps > 0 else None,
        "fresh_vuln_prob_mean": round(tot_fv_psum / tot_fv_opps, 4) if tot_fv_opps > 0 else None,
        "fresh_weak_play_rate": round(tot_fw_plays / tot_fw_opps, 4) if tot_fw_opps > 0 else None,
        "fresh_weak_prob_mean": round(tot_fw_psum / tot_fw_opps, 4) if tot_fw_opps > 0 else None,
        "team_buff_target_valid_rate": round(tot_tb_valid / tot_tb_checks, 4) if tot_tb_checks > 0 else None,
        "ally_target_prob_spread_med": round(float(np.median(ally_spreads)), 4) if ally_spreads else None,
        "wait_productive_rate": round(tot_wait_prod / tot_wait_foll, 4) if tot_wait_foll > 0 else None,
        "mean_decisions_per_episode": round(tot_host_dec / n_total, 1) if n_total else 0.0,
        "total_mp_only_reward_offers": tot_mp_rew,
        "total_mp_only_reward_picked": tot_mp_pick,
        "total_mp_only_hand_turns": tot_mp_hand,
        "total_mp_only_cards_played": tot_mp_play,
        "total_shared_events_seen": tot_sh_evt,
        "total_shared_event_decisions": tot_sh_dec,
        "mp_only_reward_offers_per_ep": round(tot_mp_rew / n_total, 3) if n_total else 0.0,
        "mp_only_hand_turns_per_ep": round(tot_mp_hand / n_total, 3) if n_total else 0.0,
        "mp_only_cards_played_per_ep": round(tot_mp_play / n_total, 3) if n_total else 0.0,
        "shared_events_per_ep": round(tot_sh_evt / n_total, 3) if n_total else 0.0,
        "total_elapsed_s": round(tot_sec, 2),
        "overall_dec_per_s": round(tot_host_dec / max(1e-6, tot_sec), 2),
        "seat_cond_mode": seat_cond_mode,
    }


# ============================================================================
# Runner (Single-Process & Spawn Multiprocess)
# ============================================================================


def _resolve_bool_switch(flag_val: bool, explicit_mode: str | None) -> bool:
    if explicit_mode is not None:
        return explicit_mode == "on"
    return bool(flag_val)


def _load_mp_only_card_ids(vocab_dir: Path) -> frozenset[int]:
    """Load integer card vocab IDs marked `multiplayer_constraint == 'MultiplayerOnly'` in `catalog.json`."""
    cat_path = vocab_dir / "catalog.json"
    if not cat_path.is_file():
        return frozenset()
    try:
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        cards = cat.get("categories", {}).get("card", {})
        return frozenset(
            int(k)
            for k, vs in cards.items()
            if any(
                isinstance(x, dict) and x.get("multiplayer_constraint") == "MultiplayerOnly"
                for x in (vs if isinstance(vs, list) else [vs])
            )
        )
    except Exception:
        return frozenset()


def run_episode(
    env: MultiplayerEnv,
    policy: TeacherBank | StudentPolicyAdapter,
    ep_spec: dict[str, Any],
    ascension: int,
    *,
    comm_enabled: bool = False,
    enable_wait: bool = False,
    mp_only_card_ids: frozenset[int] | None = None,
    mend_key_id: int = -1,
    partner_mode: str = "self",
    partner_policy: TeacherBank | StudentPolicyAdapter | None = None,
    coop_cat: MpCoopCatalog | None = None,
) -> dict[str, Any]:
    from spire.schema import (
        ActionCol,
        CardCol,
        CreatureCol,
        CreatureKind,
        EventFlag,
        G,
        HandFlag,
        IntentCol,
        Kind,
        OptionCol,
        OptionKind,
        PotionCol,
        PowerCol,
        SeatCol,
        Table,
        Verb,
        Zone,
    )

    n_seats = int(ep_spec["n_seats"])
    seed_str = str(ep_spec["seed"])
    wire_int = int(ep_spec["wire_int"])
    lineup = tuple(str(c).upper() for c in ep_spec["lineup"])
    assert len(lineup) == n_seats

    # Per-seat CycleBan matching the controlling policy for each seat (seat 0 = candidate, 1..N-1 = partner)
    cand_bans = policy.new_cycle_bans(lineup)
    if partner_mode == "frozen_b2" and partner_policy is not None and n_seats > 1:
        part_bans = partner_policy.new_cycle_bans(lineup)
        cycle_bans = [cand_bans[0]] + part_bans[1:]
    else:
        cycle_bans = cand_bans

    seat_decs = [0] * n_seats
    wait_actions = 0
    wait_legal_decisions = 0
    combat_decisions = 0
    rest_decisions = 0
    mend_actions = 0
    mend_target_hp_ratios: list[float] = []
    potion_self_uses = 0
    potion_ally_uses = 0
    potion_enemy_uses = 0
    # Treasure vote collision tracking: (act_num, floor) -> {seat: chosen_option_pos_or_row}
    treasure_picks_by_round: dict[tuple[int, int], dict[int, int]] = {}
    mp_ids = mp_only_card_ids if mp_only_card_ids is not None else frozenset()
    mp_rew_seen: set[tuple[int, int, int, int]] = set()
    mp_hand_seen: set[tuple[int, int, int, int, int]] = set()
    mp_rew_picked = 0
    mp_cards_played = 0
    shared_events_seen_set: set[tuple[int, int, int]] = set()
    shared_event_decisions = 0
    # 6 collaboration telemetry accumulators (ANALYSIS §4.3)
    turn_pre_atk_seats: dict[tuple[int, int, int, int], dict[int, int]] = {}
    turn_vuln_applier: dict[tuple[int, int, int, int], int] = {}
    turn_post_atk_non_applier: dict[tuple[int, int, int, int], int] = {}
    vuln_order_opps = 0
    vuln_order_yields = 0
    vuln_order_waits = 0
    vuln_order_preempt_atks = 0
    fresh_vuln_opps = 0
    fresh_vuln_plays = 0
    fresh_vuln_prob_sum = 0.0
    fresh_weak_opps = 0
    fresh_weak_plays = 0
    fresh_weak_prob_sum = 0.0
    team_buff_tgt_checks = 0
    team_buff_tgt_valid = 0
    ally_target_prob_spreads: list[float] = []
    wait_followed_steps = 0
    wait_productive_steps = 0
    # Pending WAIT check: (act_num, fl, cround, waiting_seat, prev_alive_enemies)
    pending_wait: tuple[int, int, int, int, int] | None = None

    eff_comm = bool(comm_enabled) if n_seats > 1 else False
    eff_wait = bool(enable_wait and getattr(policy, "enable_wait", False)) if n_seats > 1 else False

    def _alive_enemy_count(frame: Any) -> int:
        ct = frame.table(Table.CREATURES)
        if len(ct) == 0:
            return 0
        return int(
            np.sum(
                (ct[:, int(CreatureCol.KIND)] == int(CreatureKind.ENEMY))
                & (ct[:, int(CreatureCol.ALIVE)] != 0)
            )
        )

    def _enemy_vuln_weak_maps(frame: Any) -> tuple[dict[int, int], dict[int, int]]:
        v_map: dict[int, int] = {}
        w_map: dict[int, int] = {}
        if coop_cat is None:
            return v_map, w_map
        pt = frame.table(Table.POWERS)
        if len(pt) == 0:
            return v_map, w_map
        vpid = coop_cat.vuln_power_id
        wpid = coop_cat.weak_power_id
        for prow in pt:
            pid = int(prow[int(PowerCol.POWER_ID)])
            amt = int(prow[int(PowerCol.AMOUNT)])
            if amt <= 0:
                continue
            orow = int(prow[int(PowerCol.OWNER_ROW)])
            if pid == vpid:
                v_map[orow] = amt
            elif pid == wpid:
                w_map[orow] = amt
        return v_map, w_map

    def _seat_incoming_dmg(frame: Any, n_s: int) -> list[int]:
        dmg = [0] * n_s
        ct = frame.table(Table.CREATURES)
        it = frame.table(Table.INTENTS)
        if len(ct) == 0 or len(it) == 0:
            return dmg
        alive_enemies = {
            r
            for r in range(len(ct))
            if int(ct[r, int(CreatureCol.KIND)]) == int(CreatureKind.ENEMY)
            and int(ct[r, int(CreatureCol.ALIVE)]) != 0
        }
        dmg_cols = (int(IntentCol.DMG_SEAT0), int(IntentCol.DMG_SEAT1), int(IntentCol.DMG_SEAT2), int(IntentCol.DMG_SEAT3))
        for irow in it:
            if int(irow[int(IntentCol.OWNER_ROW)]) not in alive_enemies:
                continue
            hits = max(1, int(irow[int(IntentCol.HITS)]))
            for sk in range(min(n_s, 4)):
                d_sk = int(irow[dmg_cols[sk]])
                if d_sk > 0:
                    dmg[sk] += d_sk * hits
        return dmg

    t0 = time.perf_counter()
    obs, term = env.reset(
        seed=wire_int,
        characters=lineup,
        ascension=ascension,
        comm_enabled=eff_comm,
    )
    while obs is not None and term is None:
        rf = obs.raw_frame
        gvals = rf.gvals
        kind = int(gvals[G.KIND])
        fl = int(gvals[G.TOTAL_FLOOR])
        act_num = int(gvals[G.ACT_INDEX])
        cround = int(gvals[G.COMBAT_ROUND])

        if kind == int(Kind.COMBAT):
            combat_decisions += 1
        elif kind == int(Kind.REST):
            rest_decisions += 1
        if obs.has_wait:
            wait_legal_decisions += 1

        if pending_wait is not None and (
            kind != int(Kind.COMBAT)
            or pending_wait[0] != act_num
            or pending_wait[1] != fl
            or pending_wait[2] != cround
        ):
            pending_wait = None

        # Track shared events & MultiplayerOnly card appearances (reward offers & combat hand)
        if kind == int(Kind.EVENT) and (int(gvals[G.EVENT_FLAGS]) & int(EventFlag.SHARED)) != 0:
            shared_event_decisions += 1
            shared_events_seen_set.add((act_num, fl, int(gvals[G.EVENT_ID])))

        s = obs.seat
        cards_tbl = rf.table(Table.CARDS) if (mp_ids or coop_cat is not None) else None
        if mp_ids and cards_tbl is not None and len(cards_tbl) > 0:
            if kind == int(Kind.CARD_REWARD):
                for row in cards_tbl:
                    if int(row[CardCol.ZONE]) == int(Zone.OFFER) and int(row[CardCol.SEAT]) == s:
                        cid = int(row[CardCol.CARD_ID])
                        if cid in mp_ids:
                            mp_rew_seen.add((fl, s, int(row[CardCol.POS]), cid))
            elif kind == int(Kind.COMBAT):
                for row in cards_tbl:
                    if int(row[CardCol.ZONE]) == int(Zone.HAND) and int(row[CardCol.SEAT]) == s:
                        cid = int(row[CardCol.CARD_ID])
                        if cid in mp_ids:
                            mp_hand_seen.add((fl, cround, s, int(row[CardCol.POS]), cid))

        # Dispatch seat 0 to candidate policy; seats 1..N-1 according to partner_mode
        need_probs = coop_cat is not None and kind == int(Kind.COMBAT)
        act_probs: np.ndarray | None = None
        if s > 0 and partner_mode == "frozen_b2" and partner_policy is not None:
            if isinstance(partner_policy, StudentPolicyAdapter):
                res_a = partner_policy.act_greedy(
                    obs, cycle_bans[s], disable_wait_override=True, return_probs=need_probs
                )
            else:
                res_a = partner_policy.act_greedy(obs, cycle_bans[s], return_probs=need_probs)
        elif s > 0 and partner_mode == "impatient_no_wait":
            if isinstance(policy, StudentPolicyAdapter):
                res_a = policy.act_greedy(
                    obs, cycle_bans[s], disable_wait_override=True, return_probs=need_probs
                )
            else:
                res_a = policy.act_greedy(obs, cycle_bans[s], return_probs=need_probs)
        else:
            if isinstance(policy, StudentPolicyAdapter):
                res_a = policy.act_greedy(
                    obs, cycle_bans[s], disable_wait_override=False, return_probs=need_probs
                )
            else:
                res_a = policy.act_greedy(obs, cycle_bans[s], return_probs=need_probs)
        if isinstance(res_a, tuple):
            act, act_probs = int(res_a[0]), res_a[1]
        else:
            act = int(res_a)

        is_wait_chosen = bool(obs.has_wait and obs.wait_action_index is not None and act == int(obs.wait_action_index))

        # --- Collaboration telemetry on COMBAT frames (ANALYSIS §4.3) ---
        check_wait_kill_after = False
        prev_alive_for_wait = 0
        if coop_cat is not None and kind == int(Kind.COMBAT):
            acts_tbl_c = rf.table(Table.ACTIONS)
            creatures_c = rf.table(Table.CREATURES)
            seats_c = rf.table(Table.SEATS)
            potions_c = rf.table(Table.POTIONS)
            v_map, w_map = _enemy_vuln_weak_maps(rf)
            alive_enemy_rows = [
                r
                for r in range(len(creatures_c))
                if int(creatures_c[r, int(CreatureCol.KIND)]) == int(CreatureKind.ENEMY)
                and int(creatures_c[r, int(CreatureCol.ALIVE)]) != 0
            ]
            unvuln_enemy_rows = [r for r in alive_enemy_rows if v_map.get(r, 0) == 0]
            unweak_enemy_rows = [r for r in alive_enemy_rows if w_map.get(r, 0) == 0]

            # Scan legal actions for fresh_vuln, fresh_weak, vuln_order, and ally_target_prob_spread
            fresh_vuln_acts: list[int] = []
            fresh_weak_acts: list[int] = []
            unvuln_atk_acts: set[int] = set()
            ally_tgt_groups: dict[tuple[int, int, int], list[float]] = {}
            for loc_a, h_idx in enumerate(obs.legal_host_actions):
                if not (0 <= h_idx < len(acts_tbl_c)):
                    continue
                ar = acts_tbl_c[h_idx]
                vb = int(ar[int(ActionCol.VERB)])
                st = int(ar[int(ActionCol.SRC_TABLE)])
                sr = int(ar[int(ActionCol.SRC_ROW)])
                tr = int(ar[int(ActionCol.TGT_ROW)])
                if vb == int(Verb.PLAY_CARD) and st == int(Table.CARDS) and cards_tbl is not None and 0 <= sr < len(cards_tbl):
                    cid = int(cards_tbl[sr, int(CardCol.CARD_ID)])
                    if cid in coop_cat.vuln_apply_cards:
                        if (tr >= 0 and tr in unvuln_enemy_rows) or (tr < 0 and len(unvuln_enemy_rows) > 0):
                            fresh_vuln_acts.append(loc_a)
                    if cid in coop_cat.weak_apply_cards:
                        if (tr >= 0 and tr in unweak_enemy_rows) or (tr < 0 and len(unweak_enemy_rows) > 0):
                            fresh_weak_acts.append(loc_a)
                    if cid in coop_cat.attack_cards:
                        if (tr >= 0 and tr in unvuln_enemy_rows) or (tr < 0 and len(unvuln_enemy_rows) > 0):
                            unvuln_atk_acts.add(loc_a)
                    if (
                        n_seats >= 3
                        and act_probs is not None
                        and loc_a < len(act_probs)
                        and cid in coop_cat.any_ally_cards
                        and 0 <= tr < len(creatures_c)
                        and int(creatures_c[tr, int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER)
                        and int(creatures_c[tr, int(CreatureCol.ALIVE)]) != 0
                        and int(creatures_c[tr, int(CreatureCol.SEAT)]) != s
                    ):
                        ally_tgt_groups.setdefault((vb, st, sr), []).append(float(act_probs[loc_a]))
                elif (
                    vb == int(Verb.USE_POTION)
                    and n_seats >= 3
                    and act_probs is not None
                    and loc_a < len(act_probs)
                    and 0 <= tr < len(creatures_c)
                    and int(creatures_c[tr, int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER)
                    and int(creatures_c[tr, int(CreatureCol.ALIVE)]) != 0
                    and int(creatures_c[tr, int(CreatureCol.SEAT)]) != s
                ):
                    ally_tgt_groups.setdefault((vb, st, sr), []).append(float(act_probs[loc_a]))

            # Metric 3: fresh_vuln / fresh_weak play rate & mean softmax prob
            if fresh_vuln_acts:
                fresh_vuln_opps += 1
                if (not is_wait_chosen) and act in fresh_vuln_acts:
                    fresh_vuln_plays += 1
                if act_probs is not None:
                    fresh_vuln_prob_sum += float(
                        sum(float(act_probs[a]) for a in fresh_vuln_acts if a < len(act_probs))
                    )
            if fresh_weak_acts:
                fresh_weak_opps += 1
                if (not is_wait_chosen) and act in fresh_weak_acts:
                    fresh_weak_plays += 1
                if act_probs is not None:
                    fresh_weak_prob_sum += float(
                        sum(float(act_probs[a]) for a in fresh_weak_acts if a < len(act_probs))
                    )

            # Metric 5: ally_target_prob_spread_med (3-4 seat multi-ally target discrimination)
            for ps_list in ally_tgt_groups.values():
                if len(ps_list) >= 2:
                    ally_target_prob_spreads.append(round(float(max(ps_list) - min(ps_list)), 5))

            # Metric 2: vuln_order_yield_rate (multi-seat: self has un-vuln attack & active ally has playable vuln)
            if n_seats > 1 and unvuln_atk_acts and cards_tbl is not None and len(cards_tbl) > 0:
                w_rel_now = getattr(obs, "waiting_rel_seats", ())
                ally_has_playable_vuln = False
                for crow in cards_tbl:
                    if int(crow[int(CardCol.ZONE)]) != int(Zone.HAND):
                        continue
                    cs = int(crow[int(CardCol.SEAT)])
                    if cs == s or not (0 <= cs < len(seats_c)):
                        continue
                    if int(seats_c[cs, int(SeatCol.ALIVE)]) == 0:
                        continue
                    if int(seats_c[cs, int(SeatCol.READY_TO_END_TURN)]) != 0:
                        continue
                    rel_cs = (cs - s) % n_seats
                    if rel_cs < len(w_rel_now) and bool(w_rel_now[rel_cs]):
                        continue
                    cid_a = int(crow[int(CardCol.CARD_ID)])
                    if cid_a not in coop_cat.vuln_apply_cards:
                        continue
                    can_play_flag = (int(crow[int(CardCol.HAND_FLAGS)]) & int(HandFlag.CAN_PLAY)) != 0
                    ecost = int(crow[int(CardCol.ENERGY_COST)])
                    s_energy = int(seats_c[cs, int(SeatCol.ENERGY)])
                    if can_play_flag or (0 <= ecost <= s_energy):
                        ally_has_playable_vuln = True
                        break
                if ally_has_playable_vuln:
                    vuln_order_opps += 1
                    if is_wait_chosen:
                        vuln_order_waits += 1
                        vuln_order_yields += 1
                    elif act in unvuln_atk_acts:
                        vuln_order_preempt_atks += 1
                    else:
                        vuln_order_yields += 1

            # Metric 6 (part A): record pending WAIT or evaluate teammate follow-up action
            if is_wait_chosen:
                pending_wait = (act_num, fl, cround, s, len(alive_enemy_rows))
            elif pending_wait is not None and pending_wait[3] != s and 0 <= act < len(obs.legal_host_actions):
                h_idx_w = int(obs.legal_host_actions[act])
                if 0 <= h_idx_w < len(acts_tbl_c):
                    ar_w = acts_tbl_c[h_idx_w]
                    vb_w = int(ar_w[int(ActionCol.VERB)])
                    st_w = int(ar_w[int(ActionCol.SRC_TABLE)])
                    sr_w = int(ar_w[int(ActionCol.SRC_ROW)])
                    tr_w = int(ar_w[int(ActionCol.TGT_ROW)])
                    wait_followed_steps += 1
                    prod_now = False
                    if vb_w == int(Verb.PLAY_CARD) and st_w == int(Table.CARDS) and cards_tbl is not None and 0 <= sr_w < len(cards_tbl):
                        cid_w = int(cards_tbl[sr_w, int(CardCol.CARD_ID)])
                        if (
                            cid_w in coop_cat.vuln_apply_cards
                            or cid_w in coop_cat.weak_apply_cards
                            or cid_w in coop_cat.other_debuff_cards
                            or cid_w in coop_cat.team_buff_cards
                        ):
                            prod_now = True
                    elif vb_w == int(Verb.USE_POTION) and st_w == int(Table.POTIONS) and 0 <= sr_w < len(potions_c):
                        pid_w = int(potions_c[sr_w, int(PotionCol.POTION_ID)])
                        if pid_w in coop_cat.potion_enemy_debuff:
                            prod_now = True
                        elif 0 <= tr_w < len(creatures_c) and int(creatures_c[tr_w, int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER) and int(creatures_c[tr_w, int(CreatureCol.SEAT)]) != s:
                            prod_now = True
                    if prod_now:
                        wait_productive_steps += 1
                    else:
                        check_wait_kill_after = True
                        prev_alive_for_wait = pending_wait[4]
                    pending_wait = None

            # Metrics 1 & 4 on chosen real combat action
            if (not is_wait_chosen) and 0 <= act < len(obs.legal_host_actions):
                h_idx_c = int(obs.legal_host_actions[act])
                if 0 <= h_idx_c < len(acts_tbl_c):
                    ar_c = acts_tbl_c[h_idx_c]
                    vb_c = int(ar_c[int(ActionCol.VERB)])
                    st_c = int(ar_c[int(ActionCol.SRC_TABLE)])
                    sr_c = int(ar_c[int(ActionCol.SRC_ROW)])
                    tr_c = int(ar_c[int(ActionCol.TGT_ROW)])

                    # Metric 1: pre-vuln attack waste & same-turn teammate follow-up
                    if vb_c == int(Verb.PLAY_CARD) and st_c == int(Table.CARDS) and cards_tbl is not None and 0 <= sr_c < len(cards_tbl):
                        cid_c = int(cards_tbl[sr_c, int(CardCol.CARD_ID)])
                        if cid_c in coop_cat.attack_cards:
                            tgt_es = [tr_c] if (tr_c >= 0 and tr_c in alive_enemy_rows) else alive_enemy_rows
                            for er in tgt_es:
                                ek = (act_num, fl, cround, er)
                                if ek in turn_vuln_applier:
                                    if turn_vuln_applier[ek] != s:
                                        turn_post_atk_non_applier[ek] = turn_post_atk_non_applier.get(ek, 0) + 1
                                elif v_map.get(er, 0) == 0:
                                    d_pre = turn_pre_atk_seats.setdefault(ek, {})
                                    d_pre[s] = d_pre.get(s, 0) + 1
                        if cid_c in coop_cat.vuln_apply_cards:
                            tgt_es = [tr_c] if (tr_c >= 0 and tr_c in unvuln_enemy_rows) else unvuln_enemy_rows
                            for er in tgt_es:
                                ek = (act_num, fl, cround, er)
                                if ek not in turn_vuln_applier:
                                    turn_vuln_applier[ek] = s

                    # Metric 4: team_buff_target_valid_rate (3 rules from ANALYSIS §4.3)
                    if n_seats > 1 and 0 <= tr_c < len(creatures_c) and int(creatures_c[tr_c, int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER):
                        t_seat = int(creatures_c[tr_c, int(CreatureCol.SEAT)])
                        if 0 <= t_seat < len(seats_c):
                            check_rule = False
                            is_valid_tgt = True
                            if vb_c == int(Verb.PLAY_CARD) and st_c == int(Table.CARDS) and cards_tbl is not None and 0 <= sr_c < len(cards_tbl):
                                cid_c = int(cards_tbl[sr_c, int(CardCol.CARD_ID)])
                                if cid_c in coop_cat.ally_turn_resource_cards or cid_c in coop_cat.ally_turn_atk_cards:
                                    check_rule = True
                                    if int(seats_c[t_seat, int(SeatCol.READY_TO_END_TURN)]) != 0:
                                        is_valid_tgt = False
                                    elif cid_c in coop_cat.ally_turn_atk_cards:
                                        t_has_atk = any(
                                            int(r[int(CardCol.ZONE)]) == int(Zone.HAND)
                                            and int(r[int(CardCol.SEAT)]) == t_seat
                                            and int(r[int(CardCol.CARD_ID)]) in coop_cat.attack_cards
                                            for r in cards_tbl
                                        )
                                        if not t_has_atk:
                                            is_valid_tgt = False
                                elif cid_c in coop_cat.ally_guard_cards:
                                    check_rule = True
                                    inc_list = _seat_incoming_dmg(rf, len(seats_c))
                                    if inc_list[t_seat] == 0 and any(
                                        inc_list[k] > 0 and int(seats_c[k, int(SeatCol.ALIVE)]) != 0
                                        for k in range(len(seats_c))
                                    ):
                                        is_valid_tgt = False
                            elif vb_c == int(Verb.USE_POTION) and st_c == int(Table.POTIONS) and 0 <= sr_c < len(potions_c):
                                pid_c = int(potions_c[sr_c, int(PotionCol.POTION_ID)])
                                if pid_c in coop_cat.potion_turn_resource or pid_c in coop_cat.potion_turn_atk:
                                    check_rule = True
                                    if int(seats_c[t_seat, int(SeatCol.READY_TO_END_TURN)]) != 0:
                                        is_valid_tgt = False
                                    elif pid_c in coop_cat.potion_turn_atk and cards_tbl is not None:
                                        t_has_atk = any(
                                            int(r[int(CardCol.ZONE)]) == int(Zone.HAND)
                                            and int(r[int(CardCol.SEAT)]) == t_seat
                                            and int(r[int(CardCol.CARD_ID)]) in coop_cat.attack_cards
                                            for r in cards_tbl
                                        )
                                        if not t_has_atk:
                                            is_valid_tgt = False
                                elif pid_c in coop_cat.potion_guard:
                                    check_rule = True
                                    inc_list = _seat_incoming_dmg(rf, len(seats_c))
                                    if inc_list[t_seat] == 0 and any(
                                        inc_list[k] > 0 and int(seats_c[k, int(SeatCol.ALIVE)]) != 0
                                        for k in range(len(seats_c))
                                    ):
                                        is_valid_tgt = False
                                elif pid_c in coop_cat.potion_heal:
                                    check_rule = True
                                    thp_h = max(0.0, float(seats_c[t_seat, int(SeatCol.HP)]))
                                    tmhp_h = max(1.0, float(seats_c[t_seat, int(SeatCol.MAX_HP)]))
                                    if (thp_h / tmhp_h) >= 0.95:
                                        is_valid_tgt = False
                            if check_rule:
                                team_buff_tgt_checks += 1
                                if is_valid_tgt:
                                    team_buff_tgt_valid += 1

        if is_wait_chosen:
            wait_actions += 1
        elif 0 <= act < len(obs.legal_host_actions):
            host_act_idx = int(obs.legal_host_actions[act])
            acts_tbl = rf.table(Table.ACTIONS)
            if 0 <= host_act_idx < len(acts_tbl):
                arow = acts_tbl[host_act_idx]
                verb = int(arow[ActionCol.VERB])
                src_tbl = int(arow[ActionCol.SRC_TABLE])
                src_row = int(arow[ActionCol.SRC_ROW])
                tgt_row = int(arow[ActionCol.TGT_ROW])
                aux_val = int(arow[ActionCol.AUX])

                # 1. MultiplayerOnly card tracking
                if mp_ids and cards_tbl is not None and src_tbl == int(Table.CARDS) and 0 <= src_row < len(cards_tbl):
                    cid = int(cards_tbl[src_row, CardCol.CARD_ID])
                    if cid in mp_ids:
                        if verb == int(Verb.PLAY_CARD):
                            mp_cards_played += 1
                        elif verb == int(Verb.PICK_OFFER_CARD):
                            mp_rew_picked += 1

                # 2. Treasure vote collision tracking
                if kind == int(Kind.TREASURE) and n_seats > 1 and verb == int(Verb.CHOOSE_OPTION):
                    opts_tbl = rf.table(Table.OPTIONS)
                    pick_key = src_row
                    if src_tbl == int(Table.OPTIONS) and 0 <= src_row < len(opts_tbl):
                        pick_key = int(opts_tbl[src_row, OptionCol.POS])
                    treasure_picks_by_round.setdefault((act_num, fl), {})[s] = pick_key

                # 3. Rest-site MEND target teammate HP ratio
                if kind == int(Kind.REST) and verb == int(Verb.CHOOSE_OPTION):
                    opts_tbl = rf.table(Table.OPTIONS)
                    is_mend = False
                    mend_tgt_seat = -1
                    if src_tbl == int(Table.OPTIONS) and 0 <= src_row < len(opts_tbl):
                        ok = int(opts_tbl[src_row, OptionCol.KIND])
                        okey = int(opts_tbl[src_row, OptionCol.KEY_ID])
                        if mend_key_id >= 0 and ok == int(OptionKind.REST_OPTION) and okey == mend_key_id:
                            is_mend = True
                            mend_tgt_seat = aux_val
                        else:
                            rtab = int(opts_tbl[src_row, OptionCol.REF_TABLE])
                            rrow = int(opts_tbl[src_row, OptionCol.REF_ROW])
                            if rtab == int(Table.SEATS) and 0 <= rrow < n_seats and rrow != s:
                                is_mend = True
                                mend_tgt_seat = rrow
                    if is_mend:
                        mend_actions += 1
                        seats_tbl = rf.table(Table.SEATS)
                        if 0 <= mend_tgt_seat < len(seats_tbl):
                            thp = max(0.0, float(seats_tbl[mend_tgt_seat, SeatCol.HP]))
                            tmhp = max(1.0, float(seats_tbl[mend_tgt_seat, SeatCol.MAX_HP]))
                            mend_target_hp_ratios.append(round(thp / tmhp, 4))

                # 4. Potion self vs ally vs enemy ratio
                if verb == int(Verb.USE_POTION):
                    if tgt_row < 0:
                        potion_self_uses += 1
                    else:
                        creatures_tbl = rf.table(Table.CREATURES)
                        if 0 <= tgt_row < len(creatures_tbl):
                            ck = int(creatures_tbl[tgt_row, CreatureCol.KIND])
                            cs = int(creatures_tbl[tgt_row, CreatureCol.SEAT])
                            if ck == int(CreatureKind.ENEMY):
                                potion_enemy_uses += 1
                            elif ck in (int(CreatureKind.PLAYER), int(CreatureKind.PET)) and cs >= 0 and cs != s:
                                potion_ally_uses += 1
                            else:
                                potion_self_uses += 1
                        else:
                            potion_self_uses += 1

        seat_decs[s] += 1
        next_obs, done, info = env.step(act)
        if check_wait_kill_after:
            if done:
                if info.terminal is not None and info.terminal.won:
                    wait_productive_steps += 1
            elif next_obs is not None:
                nxt_kind = int(next_obs.raw_frame.gvals[G.KIND])
                if nxt_kind != int(Kind.COMBAT) or _alive_enemy_count(next_obs.raw_frame) < prev_alive_for_wait:
                    wait_productive_steps += 1
        obs = next_obs
        if done:
            term = info.terminal
            break

    elapsed_s = time.perf_counter() - t0
    assert term is not None, "episode ended without TerminalInfo"
    dec_per_s = term.host_decisions / max(1e-6, elapsed_s)

    treasure_rounds = sum(1 for picks in treasure_picks_by_round.values() if len(picks) >= 2)
    treasure_collisions = sum(
        1 for picks in treasure_picks_by_round.values() if len(picks) >= 2 and len(set(picks.values())) < len(picks)
    )

    pre_vuln_tm_attacks_before = 0
    pre_vuln_tm_attacks_after = 0
    vuln_events = 0
    vuln_events_with_followup = 0
    for ek, applier_s in turn_vuln_applier.items():
        bef = sum(cnt for st_k, cnt in turn_pre_atk_seats.get(ek, {}).items() if st_k != applier_s)
        aft = int(turn_post_atk_non_applier.get(ek, 0))
        pre_vuln_tm_attacks_before += bef
        pre_vuln_tm_attacks_after += aft
        vuln_events += 1
        if aft > 0:
            vuln_events_with_followup += 1

    return {
        "idx": int(ep_spec["idx"]),
        "seed": seed_str,
        "wire_int": wire_int,
        "n_seats": n_seats,
        "ascension": int(ascension),
        "comm_enabled": eff_comm,
        "enable_wait": eff_wait,
        "partner_mode": str(partner_mode),
        "wait_actions": int(wait_actions),
        "wait_legal_decisions": int(wait_legal_decisions),
        "combat_decisions": int(combat_decisions),
        "treasure_rounds": int(treasure_rounds),
        "treasure_collisions": int(treasure_collisions),
        "rest_decisions": int(rest_decisions),
        "mend_actions": int(mend_actions),
        "mend_target_hp_ratios": mend_target_hp_ratios,
        "potion_self_uses": int(potion_self_uses),
        "potion_ally_uses": int(potion_ally_uses),
        "potion_enemy_uses": int(potion_enemy_uses),
        "pre_vuln_tm_attacks_before": int(pre_vuln_tm_attacks_before),
        "pre_vuln_tm_attacks_after": int(pre_vuln_tm_attacks_after),
        "vuln_events": int(vuln_events),
        "vuln_events_with_followup": int(vuln_events_with_followup),
        "vuln_order_opps": int(vuln_order_opps),
        "vuln_order_yields": int(vuln_order_yields),
        "vuln_order_waits": int(vuln_order_waits),
        "vuln_order_preempt_atks": int(vuln_order_preempt_atks),
        "fresh_vuln_opps": int(fresh_vuln_opps),
        "fresh_vuln_plays": int(fresh_vuln_plays),
        "fresh_vuln_prob_sum": round(fresh_vuln_prob_sum, 5),
        "fresh_weak_opps": int(fresh_weak_opps),
        "fresh_weak_plays": int(fresh_weak_plays),
        "fresh_weak_prob_sum": round(fresh_weak_prob_sum, 5),
        "team_buff_tgt_checks": int(team_buff_tgt_checks),
        "team_buff_tgt_valid": int(team_buff_tgt_valid),
        "ally_target_prob_spreads": ally_target_prob_spreads,
        "wait_followed_steps": int(wait_followed_steps),
        "wait_productive_steps": int(wait_productive_steps),
        "mp_only_reward_offers": len(mp_rew_seen),
        "mp_only_reward_picked": int(mp_rew_picked),
        "mp_only_hand_turns": len(mp_hand_seen),
        "mp_only_cards_played": int(mp_cards_played),
        "shared_events_seen": len(shared_events_seen_set),
        "shared_event_decisions": int(shared_event_decisions),
        "lineup": list(lineup),
        "policy": policy.policy_name,
        "student_ckpt": policy.ckpt_tag,
        "partner_ckpt": getattr(partner_policy, "ckpt_tag", None) if partner_policy is not None else None,
        "ckpt_format": getattr(policy, "ckpt_format", None),
        "ckpt_stage": getattr(policy, "ckpt_stage", None),
        "seat_cond_mode": policy.seat_cond_mode,
        "outcome": term.outcome,
        "won": bool(term.won),
        "result_name": term.result_name,
        "terminal_reason": term.terminal_reason,
        "abort_reason": int(term.abort_reason),
        "error": term.error_message,
        "final_floor": int(term.final_floor),
        "final_act": int(term.final_act),
        "seat_death_floors": list(term.seat_death_floors),
        "seat_all_death_floors": [list(xs) for xs in term.seat_all_death_floors],
        "seat_final_alive": list(term.seat_final_alive),
        "seat_final_hp": list(term.seat_final_hp),
        "host_decisions": int(term.host_decisions),
        "env_decisions": int(term.env_decisions),
        "seat_decisions": seat_decs,
        "elapsed_s": round(elapsed_s, 3),
        "dec_per_s": round(dec_per_s, 2),
    }


def _build_policy_from_cfg(cfg: dict[str, Any]) -> TeacherBank | StudentPolicyAdapter:
    vocab_dir = Path(cfg["vocab_dir"])
    if cfg["policy"] in ("student", "mp_student"):
        return StudentPolicyAdapter(
            ckpt_path=Path(cfg["student_ckpt"]),
            vocab_dir=vocab_dir,
            seat_cond_mode=str(cfg["seat_cond_mode"]),
            weights_key=str(cfg["student_weights"]),
            use_cycle_ban=bool(cfg["use_cycle_ban"]),
            comm_enabled=bool(cfg["eff_comm"]),
            enable_wait=bool(cfg["eff_wait"]),
            device=str(cfg["device"]),
        )
    return TeacherBank(
        ckpt_dir=Path(cfg["ckpt_dir"]),
        vocab_dir=vocab_dir,
        seat_cond_mode=str(cfg["seat_cond_mode"]),
    )


def _build_partner_policy_from_cfg(cfg: dict[str, Any]) -> StudentPolicyAdapter | None:
    if str(cfg.get("partner_mode", "self")) != "frozen_b2":
        return None
    p_ckpt = cfg.get("partner_ckpt")
    if not p_ckpt:
        raise ValueError("--partner-mode frozen_b2 requires --partner-ckpt <path>")
    return StudentPolicyAdapter(
        ckpt_path=Path(p_ckpt),
        vocab_dir=Path(cfg["vocab_dir"]),
        seat_cond_mode=str(cfg["seat_cond_mode"]),
        weights_key="auto",
        use_cycle_ban=bool(cfg["use_cycle_ban"]),
        comm_enabled=False,
        enable_wait=False,
        device=str(cfg["device"]),
    )


def _eval_worker_main(
    worker_id: int,
    cfg: dict[str, Any],
    task_q: Any,
    result_q: Any,
) -> None:
    """Spawned worker owning one SpireHost process + policy instance, pulling episodes dynamically."""
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"

    import torch
    from spire.host import HostConfig, HostProcess
    from spire.vocab import Vocab

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    stagger = float(cfg.get("stagger_sec", 0.0))
    if stagger > 0.0 and worker_id > 0:
        time.sleep(worker_id * stagger)

    host: Any = None
    old_cwd = os.getcwd()
    try:
        vocab_dir = Path(cfg["vocab_dir"])
        from spire.vocab import Catalog

        vocab = Vocab.load(vocab_dir / "vocab.json")
        cat_path = vocab_dir / "catalog.json"
        catalog = Catalog.load(cat_path, vocab) if cat_path.is_file() else None
        coop_cat = build_mp_coop_catalog(vocab, catalog)
        mp_only_ids = _load_mp_only_card_ids(vocab_dir)
        mend_key_id = int(vocab["rest_option"].index.get("MEND", -1)) if "rest_option" in vocab else -1
        policy = _build_policy_from_cfg(cfg)
        partner_policy = _build_partner_policy_from_cfg(cfg)
        partner_mode = str(cfg.get("partner_mode", "self"))
        n_seats = int(cfg["n_seats"])
        eff_comm = bool(cfg["eff_comm"])
        eff_wait = bool(cfg["eff_wait"] and getattr(policy, "enable_wait", False)) if n_seats > 1 else False

        host_env = dict(os.environ)
        host_env["DOTNET_PROCESSOR_COUNT"] = "1"
        host_cfg = HostConfig(
            command=(str(cfg["host_cmd"]),),
            env=host_env,
            reset_timeout=60.0,
            step_timeout=30.0,
            start_timeout=120.0,
            name=f"mp_eval_{cfg['policy']}_s{n_seats}_w{worker_id}",
        )
        env_cfg = MpEnvConfig(
            enable_wait=eff_wait,
            comm_enabled=eff_comm,
            reset_flags=DEFAULT_MP_RESET_FLAGS,
            ask_every_seat=False,
            offer_undo_end_turn=False,
            max_host_steps=int(cfg["max_host_steps"]),
            helper=HelperAiConfig(enabled=False),
            build_ego_frame=True,
        )
        os.chdir(vocab_dir)
        host = HostProcess(host_cfg)
        env = MultiplayerEnv(host, vocab, env_cfg, rng_seed=int(cfg["rng_seed"]) + worker_id * 1009)

        while True:
            ep = task_q.get()
            if ep is None:
                break
            try:
                rec = run_episode(
                    env,
                    policy,
                    ep,
                    ascension=int(cfg["ascension"]),
                    comm_enabled=eff_comm,
                    enable_wait=eff_wait,
                    mp_only_card_ids=mp_only_ids,
                    mend_key_id=mend_key_id,
                    partner_mode=partner_mode,
                    partner_policy=partner_policy,
                    coop_cat=coop_cat,
                )
                result_q.put(("ok", worker_id, rec))
            except Exception:
                result_q.put(("ep_err", worker_id, ep, traceback.format_exc()))
    except Exception:
        result_q.put(("worker_fatal", worker_id, traceback.format_exc()))
    finally:
        if host is not None:
            try:
                host.close()
            except Exception:
                pass
        try:
            os.chdir(old_cwd)
        except Exception:
            pass
        result_q.put(("worker_done", worker_id))


def _format_ep_line(rec: dict[str, Any], *, worker_id: int | None = None) -> str:
    w_tag = f" w={worker_id}" if worker_id is not None else ""
    wait_tag = f" wait={rec.get('wait_actions', 0)}" if rec.get("enable_wait") else ""
    err_tag = f" err={rec['error']}" if rec.get("error") else ""
    return (
        f"[ep {rec['idx']:3d}]{w_tag} s={rec['n_seats']} comm={int(bool(rec.get('comm_enabled')))} "
        f"seed={rec['seed']} lineup={'+'.join(rec['lineup'])} -> {rec['outcome'].upper()} "
        f"fl={rec['final_floor']} deaths={rec['seat_death_floors']} "
        f"dec={rec['host_decisions']}{wait_tag} ({rec['dec_per_s']:.1f} dec/s, {rec['elapsed_s']:.1f}s){err_tag}"
    )


def _run_multiprocess(
    todo_eps: list[dict[str, Any]],
    worker_cfg: dict[str, Any],
    *,
    n_workers: int,
    out_path: Path,
    done_map: dict[tuple[int, str], dict[str, Any]],
) -> None:
    eff_workers = max(1, min(int(n_workers), len(todo_eps)))
    ctx = mp.get_context("spawn")
    task_q = ctx.Queue()
    result_q = ctx.Queue()

    for ep in todo_eps:
        task_q.put(ep)
    for _ in range(eff_workers):
        task_q.put(None)

    procs = [
        ctx.Process(
            target=_eval_worker_main,
            args=(wid, worker_cfg, task_q, result_q),
            name=f"eval_mp_w{wid}",
        )
        for wid in range(eff_workers)
    ]
    for p in procs:
        p.start()

    finished_workers = 0
    received_eps = 0
    fatal_errors: list[str] = []
    try:
        while finished_workers < eff_workers:
            try:
                msg = result_q.get(timeout=5.0)
            except queue.Empty:
                alive = sum(1 for p in procs if p.is_alive())
                if alive == 0 and result_q.empty():
                    break
                continue
            kind = msg[0]
            if kind == "ok":
                _, wid, rec = msg
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                done_map[(int(rec["n_seats"]), str(rec["seed"]))] = rec
                received_eps += 1
                print(_format_ep_line(rec, worker_id=wid), flush=True)
            elif kind == "ep_err":
                _, wid, ep, tb = msg
                print(f"[ERROR w={wid} ep={ep.get('idx')} seed={ep.get('seed')}]\n{tb}", flush=True)
                fatal_errors.append(f"w={wid} ep={ep.get('idx')}: {tb.splitlines()[-1] if tb.splitlines() else tb}")
            elif kind == "worker_fatal":
                _, wid, tb = msg
                print(f"[FATAL w={wid}]\n{tb}", flush=True)
                fatal_errors.append(f"w={wid} fatal: {tb.splitlines()[-1] if tb.splitlines() else tb}")
            elif kind == "worker_done":
                finished_workers += 1
    finally:
        for p in procs:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)

    if fatal_errors:
        raise RuntimeError(f"Multiprocess eval encountered {len(fatal_errors)} worker error(s): {fatal_errors[0]}")
    if received_eps < len(todo_eps):
        raise RuntimeError(f"Multiprocess eval incomplete: got {received_eps}/{len(todo_eps)} episodes")


def cmd_run(args: argparse.Namespace) -> int:
    import torch
    from spire.host import HostConfig, HostProcess
    from spire.vocab import Vocab

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    vocab_dir = Path(args.vocab_dir)
    ckpt_dir = Path(args.ckpt_dir)
    n_seats = int(args.seats)
    if n_seats not in (1, 2, 3, 4):
        raise ValueError(f"--seats must be 1, 2, 3, or 4; got {n_seats}")
    if args.policy in ("student", "mp_student") and not args.student_ckpt:
        raise ValueError("--policy student/mp_student requires --student-ckpt <path>")

    n_workers = max(1, int(args.workers))
    eff_comm = _resolve_bool_switch(bool(args.comm_enabled), args.comm) if n_seats > 1 else False
    req_wait = _resolve_bool_switch(bool(args.enable_wait), args.wait) if n_seats > 1 else False
    eff_wait = req_wait if args.policy in ("student", "mp_student") else False

    panel_path = Path(args.panel) if args.panel else Path(DEFAULT_MP_PANEL_DIR) / f"mp_zeroshot_s{n_seats}_n200.json"
    if not panel_path.is_file():
        raise FileNotFoundError(f"Panel not found: {panel_path} (run make_panel first)")
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    all_eps: list[dict[str, Any]] = list(panel["episodes"])

    start_idx = max(0, int(args.start_idx))
    end_idx = len(all_eps) if args.limit is None else min(len(all_eps), start_idx + int(args.limit))
    target_eps = all_eps[start_idx:end_idx]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_map = load_completed_jsonl(out_path)
    todo_eps = [ep for ep in target_eps if (int(ep["n_seats"]), str(ep["seed"])) not in done_map]

    print(
        f"[eval_mp] policy={args.policy}"
        + (f" ckpt={Path(args.student_ckpt).name}" if args.policy in ("student", "mp_student") else "")
        + f" panel={panel_path.name} seats={n_seats} A{args.ascension} "
        f"comm={eff_comm} wait={eff_wait} workers={n_workers} dev={args.device} "
        f"cond={args.seat_cond_mode} slice=[{start_idx}:{end_idx}] "
        f"already_done={len(target_eps) - len(todo_eps)} todo={len(todo_eps)}",
        flush=True,
    )

    worker_cfg: dict[str, Any] = {
        "policy": str(args.policy),
        "student_ckpt": str(args.student_ckpt) if args.student_ckpt else None,
        "student_weights": str(args.student_weights),
        "use_cycle_ban": not bool(args.no_student_cycle_ban),
        "eff_comm": eff_comm,
        "eff_wait": eff_wait,
        "partner_mode": str(args.partner_mode),
        "partner_ckpt": str(args.partner_ckpt) if args.partner_ckpt else None,
        "device": str(args.device),
        "vocab_dir": str(vocab_dir),
        "ckpt_dir": str(ckpt_dir),
        "seat_cond_mode": str(args.seat_cond_mode),
        "host_cmd": str(args.host_cmd),
        "n_seats": n_seats,
        "ascension": int(args.ascension),
        "max_host_steps": int(args.max_host_steps),
        "rng_seed": int(args.rng_seed),
        "stagger_sec": float(args.stagger_sec),
    }

    policy_name_out = str(args.policy)
    ckpt_format_out: str | None = None
    ckpt_stage_out: str | None = None
    eff_wait_out = eff_wait
    t_wall0 = time.perf_counter()

    if todo_eps:
        if n_workers > 1 and len(todo_eps) > 1:
            _run_multiprocess(
                todo_eps,
                worker_cfg,
                n_workers=n_workers,
                out_path=out_path,
                done_map=done_map,
            )
        else:
            from spire.vocab import Catalog

            vocab = Vocab.load(vocab_dir / "vocab.json")
            cat_path = vocab_dir / "catalog.json"
            catalog = Catalog.load(cat_path, vocab) if cat_path.is_file() else None
            coop_cat = build_mp_coop_catalog(vocab, catalog)
            mp_only_ids = _load_mp_only_card_ids(vocab_dir)
            mend_key_id = int(vocab["rest_option"].index.get("MEND", -1)) if "rest_option" in vocab else -1
            policy = _build_policy_from_cfg(worker_cfg)
            partner_policy = _build_partner_policy_from_cfg(worker_cfg)
            partner_mode = str(args.partner_mode)
            policy_name_out = policy.policy_name
            ckpt_format_out = getattr(policy, "ckpt_format", None)
            ckpt_stage_out = getattr(policy, "ckpt_stage", None)
            eff_wait_out = bool(eff_wait and getattr(policy, "enable_wait", False)) if n_seats > 1 else False

            host_env = dict(os.environ)
            host_env["DOTNET_PROCESSOR_COUNT"] = "1"
            host_cfg = HostConfig(
                command=(str(args.host_cmd),),
                env=host_env,
                reset_timeout=60.0,
                step_timeout=30.0,
                start_timeout=120.0,
                name=f"mp_eval_{args.policy}_s{n_seats}",
            )
            env_cfg = MpEnvConfig(
                enable_wait=eff_wait_out,
                comm_enabled=eff_comm,
                reset_flags=DEFAULT_MP_RESET_FLAGS,
                ask_every_seat=False,
                offer_undo_end_turn=False,
                max_host_steps=int(args.max_host_steps),
                helper=HelperAiConfig(enabled=False),
                build_ego_frame=True,
            )
            # Ensure SpireHost localization & relative vocab paths work cleanly
            old_cwd = os.getcwd()
            os.chdir(vocab_dir)
            host = HostProcess(host_cfg)
            try:
                env = MultiplayerEnv(host, vocab, env_cfg, rng_seed=int(args.rng_seed))
                for ep in todo_eps:
                    rec = run_episode(
                        env,
                        policy,
                        ep,
                        ascension=int(args.ascension),
                        comm_enabled=eff_comm,
                        enable_wait=eff_wait_out,
                        mp_only_card_ids=mp_only_ids,
                        mend_key_id=mend_key_id,
                        partner_mode=partner_mode,
                        partner_policy=partner_policy,
                        coop_cat=coop_cat,
                    )
                    with out_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                    done_map[(rec["n_seats"], rec["seed"])] = rec
                    print(_format_ep_line(rec), flush=True)
            finally:
                host.close()
                os.chdir(old_cwd)

    wall_s = time.perf_counter() - t_wall0
    slice_records = [
        done_map[(int(ep["n_seats"]), str(ep["seed"]))]
        for ep in target_eps
        if (int(ep["n_seats"]), str(ep["seed"])) in done_map
    ]
    if slice_records:
        policy_name_out = str(slice_records[0].get("policy", policy_name_out))
        ckpt_format_out = slice_records[0].get("ckpt_format", ckpt_format_out)
        ckpt_stage_out = slice_records[0].get("ckpt_stage", ckpt_stage_out)
        if "enable_wait" in slice_records[0]:
            eff_wait_out = bool(slice_records[0]["enable_wait"])

    summary = summarize_records(slice_records, seat_cond_mode=args.seat_cond_mode)
    summary["policy"] = policy_name_out
    summary["student_ckpt"] = str(args.student_ckpt) if args.policy in ("student", "mp_student") else None
    summary["ckpt_format"] = ckpt_format_out
    summary["ckpt_stage"] = ckpt_stage_out
    summary["comm_enabled"] = eff_comm
    summary["enable_wait"] = eff_wait_out
    summary["workers"] = n_workers
    summary["wall_s"] = round(wall_s, 2)
    summary["panel"] = str(panel_path)
    summary["n_seats"] = n_seats
    summary["ascension"] = int(args.ascension)
    summary["slice"] = [start_idx, end_idx]

    summary_path = Path(args.summary_out) if args.summary_out else out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[summary] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


# ============================================================================
# CLI
# ============================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multiplayer SpireHost evaluation (1 / 2 / 3 / 4 seats, A10)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("make_panel", help="Generate frozen [2^60, 2^61) multiplayer seed panels")
    pm.add_argument("--seats", type=int, nargs="+", default=[1, 2, 3, 4])
    pm.add_argument("--n-episodes", type=int, default=200)
    pm.add_argument("--rng-seed", type=int, default=20261207)
    pm.add_argument("--out-dir", type=str, default=DEFAULT_MP_PANEL_DIR)
    pm.add_argument("--force", action="store_true")

    pr = sub.add_parser("run", help="Run SpireNet teachers, solo SpireToE2EStudent, or MultiSeatSpireStudent on a panel")
    pr.add_argument("--seats", type=int, required=True, choices=(1, 2, 3, 4))
    pr.add_argument("--policy", type=str, choices=("teachers", "student", "mp_student"), default="teachers")
    pr.add_argument("--student-ckpt", type=str, default=None, help="Path to solo, M1, or M2 MultiSeatSpireStudent .pt checkpoint")
    pr.add_argument(
        "--student-weights",
        type=str,
        choices=("auto", "ema", "state_dict", "model", "ema_state_dict", "student_state_dict"),
        default="auto",
        help="Weight dict key to load from --student-ckpt (auto resolves M1/M2 EMA & resume states)",
    )
    pr.add_argument(
        "--no-student-cycle-ban",
        action="store_true",
        help="Disable external CycleBan mask for --policy student/mp_student",
    )
    # Explicit comm on/off switches (backward-compatible with --comm-enabled)
    pr.add_argument(
        "--comm-enabled", "--comm-on",
        dest="comm_enabled",
        action="store_true",
        default=False,
        help="Enable teammate communication (private screens) on multi-seat runs",
    )
    pr.add_argument(
        "--comm-off", "--no-comm",
        dest="comm_enabled",
        action="store_false",
        help="Explicitly disable teammate communication on multi-seat runs",
    )
    pr.add_argument(
        "--comm",
        type=str,
        choices=("on", "off"),
        default=None,
        help="Explicit comm switch override ('on' or 'off')",
    )
    pr.add_argument(
        "--partner-mode",
        type=str,
        choices=("self", "frozen_b2", "impatient_no_wait"),
        default="self",
        help="Partner matchup mode for seats 1..N-1: self (self-play), frozen_b2 (ZSC with --partner-ckpt), impatient_no_wait (teammates never WAIT)",
    )
    pr.add_argument(
        "--partner-ckpt",
        type=str,
        default=None,
        help="Frozen partner checkpoint (.pt) for --partner-mode frozen_b2 (ZSC)",
    )
    # Explicit WAIT on/off switches (backward-compatible with --enable-wait)
    pr.add_argument(
        "--enable-wait", "--wait-on",
        dest="enable_wait",
        action="store_true",
        default=False,
        help="Enable combat WAIT action for MultiSeatSpireStudent (M2)",
    )
    pr.add_argument(
        "--no-wait", "--wait-off",
        dest="enable_wait",
        action="store_false",
        help="Explicitly disable combat WAIT action",
    )
    pr.add_argument(
        "--wait",
        type=str,
        choices=("on", "off"),
        default=None,
        help="Explicit WAIT switch override ('on' or 'off')",
    )
    pr.add_argument("--workers", type=int, default=1, help="Number of parallel SpireHost worker processes (spawn)")
    pr.add_argument("--stagger-sec", type=float, default=0.1, help="Startup stagger (seconds) between parallel workers")
    pr.add_argument("--device", type=str, default="cpu", help="Torch device for student policy (cpu or cuda)")
    pr.add_argument("--panel", type=str, default=None)
    pr.add_argument("--out", type=str, required=True)
    pr.add_argument("--summary-out", type=str, default=None)
    pr.add_argument("--start-idx", type=int, default=0)
    pr.add_argument("--limit", type=int, default=None)
    pr.add_argument("--ascension", type=int, default=10)
    pr.add_argument("--seat-cond-mode", type=str, choices=("override_sp", "native"), default="override_sp")
    pr.add_argument("--max-host-steps", type=int, default=8000)
    pr.add_argument("--rng-seed", type=int, default=20261207)
    pr.add_argument("--host-cmd", type=str, default=DEFAULT_HOST_CMD)
    pr.add_argument("--vocab-dir", type=str, default=DEFAULT_VOCAB_DIR)
    pr.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "make_panel":
        return cmd_make_panel(args)
    if args.cmd == "run":
        return cmd_run(args)
    raise AssertionError(f"unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
