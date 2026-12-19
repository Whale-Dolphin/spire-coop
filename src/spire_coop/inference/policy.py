"""Mod-ready inference API for `spire_coop` (Solo & 1-4 Seat Cooperative AI).

Exposes a clean, typed interface (`CoopPolicy`, `PolicyConfig`, `PolicyDecision`)
that accepts either:
  1. A `SeatObservation` from `spire_coop.multiplayer.env.mp_env.MultiplayerEnv`, or
  2. A raw SpireHost `Frame` (for future multiplayer game mod integration over IPC/socket).

Both solo (`SpireToE2EStudent`) and multiplayer (`MultiSeatSpireStudent`, M1/M2)
checkpoints are supported transparently.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from spire_coop.config import default_vocab_path
from spire_coop.models.mp_student import (
    COMM_MODE_OFF,
    COMM_MODE_ON,
    COMM_MODE_SOLO,
    CommPrivateOption,
    MultiSeatConfig,
    MultiSeatSpireStudent,
    SingleSeatExtras,
    collate_mp_extras,
)
from spire_coop.models.solo_student import (
    STUDENT_FORMAT,
    SpireToE2EStudent,
    StudentConfig,
    make_student_tokenizer_config,
)
from spire_coop.multiplayer.env.env_adapter import _private_snapshots_to_comm_options
from spire_coop.multiplayer.env.mp_env import SeatObservation, canonicalize_frame_for_seat
from spire_coop.runtime.frame_utils import strip_frame_trailers

_MP_CHECKPOINT_FORMATS = frozenset(
    {
        "mp_spire_student/1",
        "mp_m1_resume/1",
        "mp_m2_resume/1",
        "mp_ppo_student/1",
        "mp_m2_student/1",
    }
)


@dataclass(frozen=True)
class PolicyConfig:
    """Runtime inference configuration for `CoopPolicy`."""

    device: str = "cpu"
    comm_enabled: bool = True
    enable_wait: bool = True
    temperature: float = 0.0
    use_cycle_ban: bool = True
    wait_logit_bias_override: float | None = None
    seat_cond_mode: str = "override_sp"
    weights_key: str = "auto"
    top_k: int = 5
    use_bf16: bool | None = None
    # Accept a live vocab that differs from the checkpoint's only by appended entries
    # (game patch added names); existing ids keep their trained embedding rows.
    allow_compat_vocab: bool = False


@dataclass(frozen=True)
class ActionCandidate:
    """One ranked legal action candidate returned inside `PolicyDecision.top_k`."""

    action_index: int
    host_action_index: int | None
    is_wait: bool
    prob: float
    logit: float


@dataclass(frozen=True)
class PolicyDecision:
    """Structured inference result returned by `CoopPolicy`."""

    action_index: int
    host_action_index: int | None
    is_wait: bool
    probs: np.ndarray
    logits: np.ndarray
    top_k: tuple[ActionCandidate, ...]
    n_host_actions: int
    acting_seat: int
    n_seats: int
    comm_enabled: bool
    wait_legal: bool
    legal_host_actions: tuple[int, ...] = ()


def _softmax_masked(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32)
    finite = np.isfinite(arr)
    if not bool(finite.any()):
        return np.full(arr.shape, 1.0 / arr.size, dtype=np.float32)
    t = max(float(temperature), 1e-6)
    scaled = np.where(finite, arr / t, -np.inf)
    m = float(np.max(scaled[finite]))
    ex = np.where(finite, np.exp(scaled - m), 0.0)
    s = float(np.sum(ex))
    if not np.isfinite(s) or s <= 0.0:
        out = np.zeros_like(arr, dtype=np.float32)
        out[int(np.argmax(np.where(finite, arr, -np.inf)))] = 1.0
        return out
    return (ex / s).astype(np.float32)


def _resolve_weights_key(ck: Mapping[str, Any], fmt: str, requested: str) -> str:
    if requested != "auto":
        if requested not in ck:
            raise KeyError(f"Requested weights_key {requested!r} not in checkpoint keys {sorted(ck.keys())}")
        return requested
    candidates = (
        ("ema_state_dict", "state_dict", "actor_state_dict", "model_state_dict")
        if fmt in _MP_CHECKPOINT_FORMATS
        else ("state_dict", "ema_state_dict", "model_state_dict")
    )
    for key in candidates:
        if key in ck and isinstance(ck[key], Mapping):
            return key
    raise KeyError(f"No recognized state_dict key found in checkpoint (keys={sorted(ck.keys())})")


def check_vocab_append_only(old_registry: Mapping[str, Sequence[str]], vocab: Any) -> None:
    """Raise unless every checkpoint vocab category survives in `vocab` with the same ids, only extended."""
    for cat_name, old_entries in old_registry.items():
        if cat_name not in vocab:
            raise ValueError(f"compat-vocab violation: category {cat_name!r} missing in live vocab")
        new_entries = vocab[cat_name].entries
        if len(new_entries) < len(old_entries):
            raise ValueError(f"compat-vocab violation: category {cat_name!r} shrank {len(old_entries)} -> {len(new_entries)}")
        for idx, old_name in enumerate(old_entries):
            if new_entries[idx] != old_name:
                raise ValueError(f"compat-vocab violation: {cat_name}[{idx}] changed {old_name!r} -> {new_entries[idx]!r}")


class CoopPolicy:
    """Unified inference interface for solo and 1-4 seat cooperative `spire_coop` policies.

    Designed for both offline evaluation and future multiplayer game-mod integration:
    call `predict_observation(obs)` inside `MultiplayerEnv` loops, or `predict_frame(frame, ...)`
    when streaming raw SpireHost `Frame` messages from a game mod.
    """

    def __init__(
        self,
        model: MultiSeatSpireStudent | SpireToE2EStudent,
        tokenizer: Any,
        *,
        config: PolicyConfig | None = None,
        ckpt_format: str = "in_memory",
        weights_key: str = "in_memory",
        vocab_hash: int | None = None,
        catalog_hash: int | None = None,
    ) -> None:
        self.config = config or PolicyConfig()
        self.model = model
        self.tokenizer = tokenizer
        self.is_multiseat = isinstance(model, MultiSeatSpireStudent)
        self.ckpt_format = ckpt_format
        self.weights_key = weights_key
        vocab_obj = getattr(tokenizer, "vocab", None)
        self.vocab_hash = (
            int(vocab_hash)
            if vocab_hash is not None
            else (int(vocab_obj.hash) if vocab_obj is not None and hasattr(vocab_obj, "hash") else 0)
        )
        self.catalog_hash = int(catalog_hash) if catalog_hash is not None else 0
        self.device = torch.device(self.config.device)
        self.use_bf16 = (
            bool(self.config.use_bf16)
            if self.config.use_bf16 is not None
            else (self.device.type == "cuda")
        )
        self.model.to(self.device)
        self.model.eval()
        self._mend_key_id = self._resolve_mend_key_id()

    def _resolve_mend_key_id(self) -> int:
        vocab = getattr(self.tokenizer, "vocab", None)
        if vocab is None:
            return -1
        try:
            return int(vocab.id("rest_option", "MEND"))
        except Exception:
            return -1

    @classmethod
    def from_model(
        cls,
        model: MultiSeatSpireStudent | SpireToE2EStudent,
        tokenizer: Any,
        config: PolicyConfig | None = None,
    ) -> CoopPolicy:
        """Construct a `CoopPolicy` directly from an in-memory model and tokenizer."""
        return cls(model=model, tokenizer=tokenizer, config=config)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        vocab_dir: str | Path | None = None,
        *,
        config: PolicyConfig | None = None,
    ) -> CoopPolicy:
        """Load a solo (`SpireToE2EStudent`) or multiplayer (`MultiSeatSpireStudent`) checkpoint."""
        from spire.tokenize import Tokenizer, TokenizerConfig
        from spire.train import build
        from spire.vocab import Catalog, Vocab

        cfg = config or PolicyConfig()
        ckpt = Path(ckpt_path).expanduser()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

        vdir = Path(vocab_dir).expanduser() if vocab_dir is not None else default_vocab_path().parent
        vocab = Vocab.load(vdir / "vocab.json")
        catalog = Catalog.load(vdir / "catalog.json", vocab)

        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        fmt = str(ck.get("format", STUDENT_FORMAT))
        is_mp = fmt in _MP_CHECKPOINT_FORMATS
        if (not is_mp) and fmt != STUDENT_FORMAT:
            raise ValueError(
                f"Unsupported checkpoint format {fmt!r} "
                f"(expected {STUDENT_FORMAT!r} or one of {sorted(_MP_CHECKPOINT_FORMATS)})"
            )
        if "vocab_hash" in ck and int(ck["vocab_hash"]) != int(vocab.hash):
            if not cfg.allow_compat_vocab:
                raise ValueError(
                    f"Checkpoint vocab_hash {ck['vocab_hash']} != live vocab.hash {vocab.hash} "
                    "(pass allow_compat_vocab to run across an append-only vocab update)"
                )
            old_registry = ck.get("vocab_registry")
            if not isinstance(old_registry, Mapping):
                raise ValueError("allow_compat_vocab needs the checkpoint's vocab_registry to verify append-only growth")
            check_vocab_append_only(old_registry, vocab)

        tok_cfg_raw = ck.get("tokenizer_config")
        tok_cfg = build(TokenizerConfig, tok_cfg_raw) if tok_cfg_raw is not None else make_student_tokenizer_config()
        stu_cfg_raw = ck.get("student_config")
        stu_cfg = StudentConfig.from_dict(stu_cfg_raw) if stu_cfg_raw is not None else StudentConfig()

        tokenizer = Tokenizer(vocab, tok_cfg)
        base_net = SpireToE2EStudent(tokenizer.layout, catalog, stu_cfg)

        chosen_key = _resolve_weights_key(ck, fmt, cfg.weights_key)
        sd_raw = ck[chosen_key]
        sd = {k.removeprefix("_orig_mod."): (v.float() if v.is_floating_point() else v) for k, v in sd_raw.items()}
        from spire_coop.mod_bridge.global_backend import remap_ids_weight_for_vocab_growth

        ids_key = "base.ids.weight" if (is_mp and "base.ids.weight" in sd) else "ids.weight"
        sd = remap_ids_weight_for_vocab_growth(
            sd,
            registry=ck.get("vocab_registry"),
            tok_cfg=tok_cfg,
            live_layout=tokenizer.layout,
            key=ids_key,
        )

        model: MultiSeatSpireStudent | SpireToE2EStudent
        if is_mp:
            ms_raw = ck.get("multi_seat_config")
            if isinstance(ms_raw, Mapping):
                valid_fields = {f.name for f in dataclasses.fields(MultiSeatConfig)}
                filtered_ms = {k: v for k, v in ms_raw.items() if k in valid_fields}
                # M1 checkpoints save `use_wait_action=False`; mirror `mp_batched.py` by enabling the WAIT
                # head only when `cfg.enable_wait` is explicitly True. When `enable_wait=False`, the
                # loaded config and forward path remain bit-identical.
                if cfg.enable_wait and "use_wait_action" in valid_fields:
                    filtered_ms["use_wait_action"] = True
                mp_cfg = MultiSeatConfig(**filtered_ms)
            else:
                mp_cfg = MultiSeatConfig(use_wait_action=bool(cfg.enable_wait))
            mp_net = MultiSeatSpireStudent.from_solo_student(base_net, tokenizer.layout, mp_cfg)
            mp_net.load_mp_state_dict(sd, strict_base=True)
            model = mp_net
        else:
            base_net.load_state_dict(sd, strict=True)
            model = base_net

        return cls(
            model=model,
            tokenizer=tokenizer,
            config=cfg,
            ckpt_format=fmt,
            weights_key=chosen_key,
            vocab_hash=int(vocab.hash),
            catalog_hash=int(catalog.hash) if catalog is not None and hasattr(catalog, "hash") else 0,
        )

    def new_cycle_ban(self) -> Any:
        """Create a fresh per-seat `CycleBan` instance matching this policy's vocab."""
        from spire.cycle import CycleBan

        return CycleBan(
            self.tokenizer.vocab,
            commit_select=False,
            mode="mask",
            mask_dominated_potion_discard=True,
        )

    def predict_observation(
        self,
        obs: SeatObservation,
        *,
        cycle_ban: Any | None = None,
        comm_enabled: bool | None = None,
        enable_wait: bool | None = None,
        temperature: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> PolicyDecision:
        """Score legal actions and select an action from a `MultiplayerEnv` `SeatObservation`."""
        eff_comm = bool(obs.comm_enabled) if comm_enabled is None else bool(comm_enabled)
        eff_wait = self.config.enable_wait if enable_wait is None else bool(enable_wait)
        priv_opts = (
            _private_snapshots_to_comm_options(dict(obs.teammate_private_screens), use_rel_seat=True)
            if (eff_comm and int(obs.n_seats) > 1)
            else []
        )
        return self._predict_ego_frame(
            ego_frame=obs.ego_frame,
            acting_seat=int(obs.seat),
            n_seats=int(obs.n_seats),
            character_id=int(obs.character_id),
            legal_host_actions=tuple(int(i) for i in obs.legal_host_actions),
            comm_enabled=eff_comm,
            enable_wait=eff_wait,
            wait_legal=bool(obs.has_wait),
            wait_action_index=(
                int(obs.wait_action_index)
                if obs.wait_action_index is not None
                else len(obs.legal_host_actions)
            ),
            waiting_rel_seats=tuple(bool(x) for x in getattr(obs, "waiting_rel_seats", ())),
            wait_streak=int(getattr(obs, "wait_streak", 0)),
            max_wait_streak=int(getattr(obs, "max_wait_streak", 64)),
            comm_options=priv_opts,
            cycle_ban=cycle_ban,
            temperature=temperature,
            rng=rng,
        )

    def predict_frame(
        self,
        frame: Any,
        *,
        acting_seat: int = 0,
        n_seats: int | None = None,
        legal_host_actions: Sequence[int] | None = None,
        frame_is_ego: bool = False,
        comm_enabled: bool | None = None,
        enable_wait: bool | None = None,
        wait_legal: bool = False,
        waiting_rel_seats: Sequence[bool] = (),
        wait_streak: int = 0,
        max_wait_streak: int = 64,
        comm_options: Sequence[CommPrivateOption] = (),
        cycle_ban: Any | None = None,
        temperature: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> PolicyDecision:
        """Score legal actions and select an action directly from a SpireHost `Frame`.

        When `frame_is_ego=False` (the default for raw SpireHost / game-mod frames),
        the frame is rotated into `acting_seat`'s ego perspective (viewer -> seat 0)
        and filtered to `acting_seat`'s legal actions before tokenization.
        """
        from spire.schema import G, SeatCol, Table

        inferred_seats = int(frame.gvals[G.N_SEATS]) if n_seats is None else int(n_seats)
        inferred_seats = max(1, inferred_seats)

        if frame_is_ego:
            ego_frame = frame
            legal_ids = (
                tuple(int(i) for i in legal_host_actions)
                if legal_host_actions is not None
                else tuple(range(int(frame.n_actions)))
            )
        else:
            ego_frame, auto_legal_ids = canonicalize_frame_for_seat(
                frame,
                int(acting_seat),
                filter_actions_to_seat=(inferred_seats > 1),
                mend_key_id=self._mend_key_id,
            )
            legal_ids = (
                tuple(int(i) for i in legal_host_actions)
                if legal_host_actions is not None
                else tuple(int(i) for i in auto_legal_ids)
            )

        seats_tbl = ego_frame.table(Table.SEATS)
        char_id = int(seats_tbl[0, SeatCol.CHARACTER_ID]) if seats_tbl.shape[0] > 0 else 0
        eff_comm = self.config.comm_enabled if comm_enabled is None else bool(comm_enabled)
        eff_wait = self.config.enable_wait if enable_wait is None else bool(enable_wait)
        return self._predict_ego_frame(
            ego_frame=ego_frame,
            acting_seat=int(acting_seat),
            n_seats=inferred_seats,
            character_id=char_id,
            legal_host_actions=legal_ids,
            comm_enabled=eff_comm,
            enable_wait=eff_wait,
            wait_legal=bool(wait_legal),
            wait_action_index=len(legal_ids),
            waiting_rel_seats=tuple(bool(x) for x in waiting_rel_seats),
            wait_streak=int(wait_streak),
            max_wait_streak=int(max_wait_streak),
            comm_options=list(comm_options) if (eff_comm and inferred_seats > 1) else [],
            cycle_ban=cycle_ban,
            temperature=temperature,
            rng=rng,
        )

    def _predict_ego_frame(
        self,
        *,
        ego_frame: Any,
        acting_seat: int,
        n_seats: int,
        character_id: int,
        legal_host_actions: tuple[int, ...],
        comm_enabled: bool,
        enable_wait: bool,
        wait_legal: bool,
        wait_action_index: int,
        waiting_rel_seats: tuple[bool, ...],
        wait_streak: int,
        max_wait_streak: int,
        comm_options: list[CommPrivateOption],
        cycle_ban: Any | None,
        temperature: float | None,
        rng: np.random.Generator | None,
    ) -> PolicyDecision:
        from spire.tokenize import CYCLE_BAN_SLOTS

        adapted_frame = strip_frame_trailers(
            ego_frame,
            keep_structured_refs=bool(self.tokenizer.config.structured_obs),
            keep_public_inputs_v2=bool(self.tokenizer.config.public_inputs_v2),
        )
        sample = self.tokenizer.encode(adapted_frame)

        if (not self.is_multiseat) and self.config.seat_cond_mode == "override_sp" and n_seats > 1:
            cond = sample.cond.copy()
            cond[1] = 1
            cond[2] = int(character_id)
            cond[3:6] = 0
            sample.cond = cond

        if cycle_ban is not None:
            cycle_ban.observe(adapted_frame, sample)

        batch = self.tokenizer.collate([sample])
        batch = {
            k: (v.to(self.device, non_blocking=(self.device.type == "cuda")) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }

        n_sh = int(adapted_frame.n_actions)
        use_wait_slot = bool(
            self.is_multiseat
            and enable_wait
            and getattr(self.model, "mp_cfg", None) is not None
            and self.model.mp_cfg.use_wait_action
            and n_seats > 1
        )
        eff_comm = bool(comm_enabled) if n_seats > 1 else False

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode():
                if self.is_multiseat:
                    assert isinstance(self.model, MultiSeatSpireStudent)
                    c_mode = COMM_MODE_SOLO if n_seats == 1 else (COMM_MODE_ON if eff_comm else COMM_MODE_OFF)
                    w_rel = waiting_rel_seats if len(waiting_rel_seats) == n_seats else tuple(False for _ in range(n_seats))
                    se = SingleSeatExtras(
                        acting_seat=0,
                        n_seats=n_seats,
                        comm_mode=c_mode,
                        seat_action_mask=np.ones(n_sh, dtype=np.bool_),
                        wait_legal=(bool(wait_legal) if use_wait_slot else None),
                        comm_options=comm_options,
                        waiting_rel_seats=w_rel,
                        wait_streak=wait_streak,
                        max_wait_streak=max_wait_streak,
                    )
                    max_sh = int(batch["act_mask"].shape[1])
                    mp_ex = collate_mp_extras(
                        [se],
                        self.tokenizer.layout,
                        max_sh,
                        device=self.device,
                        force_wait_slot=use_wait_slot,
                    )
                    z_all = self.model.policy(batch, mp_ex, bf16=self.use_bf16)[0].float().cpu().numpy()
                    if use_wait_slot:
                        wait_logit = z_all[max_sh : max_sh + 1].copy()
                        if self.config.wait_logit_bias_override is not None and bool(wait_legal):
                            base_bias = float(self.model.wait_logit_bias.detach().float().item())
                            wait_logit = wait_logit - base_bias + float(self.config.wait_logit_bias_override)
                        logits = np.concatenate([z_all[:n_sh], wait_logit])
                    else:
                        logits = z_all[:n_sh]
                else:
                    assert isinstance(self.model, SpireToE2EStudent)
                    logits = self.model.policy(batch, bf16=self.use_bf16)[0, :n_sh].float().cpu().numpy()
        finally:
            self.model.train(was_training)

        # Mask CycleBan bans on SpireHost actions [:n_sh] only (never mask WAIT)
        if cycle_ban is not None and n_sh > 0:
            bans = sample.history[-int(CYCLE_BAN_SLOTS) :]
            masked_sh = logits[:n_sh].copy()
            for b in bans.tolist():
                if b > 0 and (b - 1) < n_sh:
                    masked_sh[b - 1] = -np.inf
            if bool(np.isfinite(masked_sh).any()):
                logits = logits.copy()
                logits[:n_sh] = masked_sh

        eff_temp = self.config.temperature if temperature is None else float(temperature)
        probs = _softmax_masked(logits, temperature=(eff_temp if eff_temp > 0.0 else 1.0))

        if eff_temp > 0.0 and logits.size > 0 and bool(np.isfinite(logits).any()):
            gen = rng if rng is not None else np.random.default_rng()
            act = int(gen.choice(logits.size, p=probs.astype(np.float64) / float(probs.sum())))
        else:
            act = int(np.argmax(logits)) if (logits.size > 0 and bool(np.isfinite(logits).any())) else 0

        eff_wait_legal = bool(use_wait_slot and wait_legal)
        is_wait = eff_wait_legal and (act == n_sh)
        if (not is_wait) and act >= n_sh:
            sh_logits = logits[:n_sh]
            act = int(np.argmax(sh_logits)) if (n_sh > 0 and bool(np.isfinite(sh_logits).any())) else 0

        if cycle_ban is not None and getattr(cycle_ban, "observed", None) is not None:
            if is_wait or act in getattr(cycle_ban, "active_bans", ()):
                cycle_ban.observed = None
            else:
                cycle_ban.record(adapted_frame, act)

        out_act = int(wait_action_index) if is_wait else int(act)
        host_idx: int | None = None
        if not is_wait and 0 <= act < len(legal_host_actions):
            host_idx = int(legal_host_actions[act])

        # Build ranked top-k candidate summary (helpful for mod UI tooltips & telemetry)
        k = max(1, min(int(self.config.top_k), int(logits.size))) if logits.size > 0 else 0
        top_candidates: list[ActionCandidate] = []
        if k > 0:
            order = np.argsort(-np.where(np.isfinite(logits), logits, -1e30))[:k]
            for idx_raw in order.tolist():
                cand_wait = eff_wait_legal and (idx_raw == n_sh)
                cand_host = (
                    None
                    if cand_wait
                    else (int(legal_host_actions[idx_raw]) if 0 <= idx_raw < len(legal_host_actions) else None)
                )
                top_candidates.append(
                    ActionCandidate(
                        action_index=(int(wait_action_index) if cand_wait else int(idx_raw)),
                        host_action_index=cand_host,
                        is_wait=cand_wait,
                        prob=float(probs[idx_raw]),
                        logit=float(logits[idx_raw]),
                    )
                )

        return PolicyDecision(
            action_index=out_act,
            host_action_index=host_idx,
            is_wait=is_wait,
            probs=probs,
            logits=logits.astype(np.float32),
            top_k=tuple(top_candidates),
            n_host_actions=n_sh,
            acting_seat=int(acting_seat),
            n_seats=int(n_seats),
            comm_enabled=eff_comm,
            wait_legal=eff_wait_legal,
            legal_host_actions=legal_host_actions,
        )


__all__ = [
    "ActionCandidate",
    "CoopPolicy",
    "PolicyConfig",
    "PolicyDecision",
]
