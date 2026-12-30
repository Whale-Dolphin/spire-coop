"""`team_global_b2/1` (Global B2 + team_features) backend for the local mod server.

The Global B2 policy is a solo `SpireToE2EStudent` (B2 architecture) fine-tuned to read one raw,
absolute-seat SpireHost frame for the whole team (no ego rotation) and score every row of
`Table.ACTIONS`, whose `ActionCol.SEAT` says which seat would perform it. Mirrors
`mopd_sh/team_ctrl/global_policy.py::GlobalPolicy` (encode / decide), adapted to the mod protocol:

  - Single-seat frames (current mod): `G.ACTING_SEAT == seat` and every action row belongs to `seat`;
    legal = all rows (the same "forced acting seat" path GlobalPolicy uses).
  - Global frames (`global_actions=True`, combat only): rows of every seat that can act now. The
    frame's ACTING_SEAT is rewritten to -1 (open combat, as in training), the team-wide argmax is
    computed, and if it belongs to another seat the partner WAITs for that seat when the mod allows
    WAIT (guarded by `max_wait_streak`), otherwise it plays its own best row.
  - Out of combat: legal = rows of `seat`, with a per-seat `CycleBan` (fresh one for advisor queries).

License note: checkpoints are loaded only from user-local paths outside this repository.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from spire_coop.mod_bridge.backend import PolicyOutput, build_top_k
from spire_coop.mod_bridge.device import (
    InferenceDevice,
    apply_torch_runtime,
    place_trunk_on_device,
    set_model_amp_dtype,
)
from spire_coop.mod_bridge.perspective import (
    GL_ACTING_SEAT,
    HD_AUTO_STEPS,
    HD_EPISODE_ID,
    HD_HOST_US,
    HD_STEP_ID,
    HEADER_WORDS,
)

GLOBAL_B2_FORMAT = "team_global_b2/1"
TEAM_FEATURES_PREFIX = "team_features."
_VERB_END_TURN = 1
_LOGIT_CACHE_SIZE = 16


@dataclass(frozen=True)
class _EncodedFrame:
    sample: Any
    legal: np.ndarray  # bool per SPOB action row
    owners: np.ndarray  # ActionCol.SEAT per row
    verbs: np.ndarray
    in_combat: bool
    cycle_ban: Any | None


def frame_cache_key(spob: bytes) -> bytes:
    """Board signature: SPOB bytes minus volatile header words and the requesting seat."""
    buf = bytearray(spob)
    for word in (HD_EPISODE_ID, HD_STEP_ID, HD_AUTO_STEPS, HD_HOST_US):
        struct.pack_into("<i", buf, word * 4, 0)
    struct.pack_into("<i", buf, (HEADER_WORDS + GL_ACTING_SEAT) * 4, 0)
    return hashlib.blake2b(bytes(buf), digest_size=16).digest()


def _set_acting_seat(spob: bytes, seat: int) -> bytes:
    buf = bytearray(spob)
    struct.pack_into("<i", buf, (HEADER_WORDS + GL_ACTING_SEAT) * 4, int(seat))
    return bytes(buf)


def compute_vocab_content_hash(vocab_obj: Mapping[str, Any]) -> int:
    """Platform-independent canonical hash of `vocab.json` ignoring `sts2_sha256`."""
    normalized = dict(vocab_obj)
    normalized["sts2_sha256"] = ""
    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "little", signed=True)


def _verify_vocab_registry_compat(registry: Mapping[str, Any], live_vocab: Any) -> tuple[bool, str]:
    """Verify live vocab is an exact or append-only superset of the checkpoint's `vocab_registry`."""
    if live_vocab is None or not hasattr(live_vocab, "categories"):
        return True, "no_live_vocab_obj"
    for cat_name, ck_entries in registry.items():
        if cat_name not in live_vocab.categories:
            return False, f"missing category '{cat_name}' in live vocab"
        live_entries = live_vocab.categories[cat_name].entries
        ck_list = list(ck_entries)
        if len(live_entries) < len(ck_list):
            return False, f"category '{cat_name}' shrank ({len(live_entries)} < {len(ck_list)})"
        for idx, name in enumerate(ck_list):
            if live_entries[idx] != name:
                return (
                    False,
                    f"category '{cat_name}' ID mismatch at index {idx}: "
                    f"ckpt={name!r} != live={live_entries[idx]!r}",
                )
        if len(live_entries) > live_vocab.embedding_rows(cat_name):
            return False, f"category '{cat_name}' exceeds embedding slack"
    return True, "ok"


def remap_ids_weight_for_vocab_growth(
    sd: dict[str, Any],
    *,
    registry: Mapping[str, Any] | None,
    tok_cfg: Any,
    live_layout: Any,
    key: str = "ids.weight",
) -> dict[str, Any]:
    """Remap flat learned-ID embedding table when append-only vocab growth (e.g. BaseLib prompt
    keys or a game update) pushes any category across its 64-row alignment boundary."""
    import torch
    from spire.tokenize import Tokenizer
    from spire.vocab import Vocab

    ck_w = sd.get(key)
    if not torch.is_tensor(ck_w) or ck_w.ndim != 2 or int(ck_w.shape[0]) == int(live_layout.n_learned):
        return sd
    if not isinstance(registry, Mapping) or not registry:
        raise ValueError(
            f"{key} shape mismatch ({tuple(ck_w.shape)} vs ({live_layout.n_learned}, {ck_w.shape[1]})) "
            "and checkpoint lacks vocab_registry to remap per-category embedding regions"
        )
    ck_vocab_obj = {
        "schema": 1,
        "game_version": "checkpoint",
        "sts2_sha256": "",
        "vocab_version": 1,
        "categories": {
            str(cat): {"entries": [str(e) for e in entries], "retired": []}
            for cat, entries in registry.items()
        },
    }
    ck_layout = Tokenizer(Vocab(ck_vocab_obj), tok_cfg).layout
    if int(ck_layout.n_learned) != int(ck_w.shape[0]):
        raise ValueError(
            f"Cannot remap {key}: checkpoint vocab_registry layout n_learned={ck_layout.n_learned} "
            f"!= tensor rows={ck_w.shape[0]}"
        )
    new_w = torch.zeros((int(live_layout.n_learned), int(ck_w.shape[1])), dtype=ck_w.dtype)
    new_w[0] = ck_w[0]
    for region_key, (live_off, live_rows) in live_layout.regions.items():
        if region_key not in ck_layout.regions:
            continue
        ck_off, ck_rows = ck_layout.regions[region_key]
        copy_n = min(int(ck_rows), int(live_rows))
        new_w[live_off : live_off + copy_n] = ck_w[ck_off : ck_off + copy_n]
        if int(live_rows) > copy_n and not region_key.startswith("p:") and int(ck_rows) > 1:
            # New alignment rows beyond checkpoint slack default to that category's trained <UNK>.
            new_w[live_off + copy_n : live_off + int(live_rows)] = ck_w[ck_off + 1]
    out = dict(sd)
    out[key] = new_w
    return out


def _check_global_checkpoint(
    state: Any,
    live_vocab_hash: int,
    *,
    allow_compat_vocab: bool,
    live_vocab: Any = None,
) -> dict[str, Any]:
    if not isinstance(state, Mapping) or state.get("format") != GLOBAL_B2_FORMAT:
        raise ValueError(f"expected a {GLOBAL_B2_FORMAT!r} checkpoint")
    sd = state.get("state_dict")
    if not isinstance(sd, Mapping):
        raise ValueError("checkpoint missing state_dict")
    ck_hash = state.get("vocab_hash")
    if ck_hash is not None and int(ck_hash) != int(live_vocab_hash):
        # Cross-platform match: identical vocab content, differing only in platform `sts2_sha256`
        # (e.g. Windows v0.115.0 vs macOS v0.115.0) is accepted automatically.
        ck_content_hash = state.get("vocab_content_hash")
        live_raw = getattr(live_vocab, "raw", None)
        content_matches = (
            ck_content_hash is not None
            and isinstance(live_raw, Mapping)
            and int(ck_content_hash) == compute_vocab_content_hash(live_raw)
        )
        registry = state.get("vocab_registry")
        if not content_matches:
            if not allow_compat_vocab:
                raise ValueError(
                    f"Checkpoint vocab_hash {ck_hash} != live vocab.hash {live_vocab_hash} "
                    "(pass --allow-compat-vocab to run across an append-only vocab update)"
                )
            if not isinstance(registry, Mapping):
                raise ValueError(
                    f"Checkpoint vocab_hash {ck_hash} != live vocab.hash {live_vocab_hash} and the "
                    f"{GLOBAL_B2_FORMAT} checkpoint has no vocab_registry to verify append-only growth; "
                    "use the vocab directory the checkpoint was trained with"
                )
            ok, reason = _verify_vocab_registry_compat(registry, live_vocab)
            if not ok:
                raise ValueError(
                    f"Live vocab is incompatible with checkpoint vocab_registry ({reason}); "
                    "delete stale vocab.json and let SpireCoop re-export with vocab_seed.json"
                )
    has_tf_keys = any(str(k).startswith(TEAM_FEATURES_PREFIX) for k in sd)
    flag = state.get("team_features")
    if flag is False and has_tf_keys:
        raise ValueError("inconsistent checkpoint: team_features=False but state_dict has team_features.* keys")
    if flag is True and not has_tf_keys:
        raise ValueError("inconsistent checkpoint: team_features=True but state_dict lacks team_features.* keys")
    return dict(state)


class GlobalB2PolicyBackend:
    """Mod-server backend for `team_global_b2/1` checkpoints."""

    supports_comm = False  # Global B2 reads only the public frame; teammate_comm is ignored.
    supports_global_actions = True

    def __init__(
        self,
        net: Any,
        tokenizer: Any,
        *,
        device: InferenceDevice,
        vocab_hash: int,
        catalog_hash: int,
        team_features: bool,
        use_cycle_ban: bool = True,
        enable_wait: bool = True,
        top_k: int = 5,
        temperature: float = 0.0,
    ) -> None:
        import torch

        self._net = net
        self.win_factory = None
        self._combat_ms: list[float] = []
        self._tok = tokenizer
        self._torch = torch
        self._dev = torch.device(device.torch_device)
        self._autocast = device.autocast_enabled
        self._use_cycle_ban = bool(use_cycle_ban)
        self._top_k = max(1, int(top_k))
        self._temperature = float(temperature)
        self._cycle_bans: dict[int, Any] = {}
        self._logit_cache: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self.cache_hits = 0
        self.model_format = GLOBAL_B2_FORMAT
        self.device = device.device
        self.device_label = device.display_label
        self.dtype = device.dtype
        self.vocab_hash = int(vocab_hash)
        self.catalog_hash = int(catalog_hash)
        self.team_features = bool(team_features)
        # WAIT is offered only on global frames ("wait for the seat whose action the team policy ranks
        # first"); single-seat frames never produce WAIT.
        self.supports_wait = bool(enable_wait)
        self.is_multiseat = True

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        vocab_dir: str | Path,
        *,
        device: InferenceDevice,
        base_b2_ckpt: str | Path | None = None,
        allow_compat_vocab: bool = False,
        use_cycle_ban: bool = True,
        enable_wait: bool = True,
        top_k: int = 5,
        temperature: float = 0.0,
        state: Mapping[str, Any] | None = None,
    ) -> GlobalB2PolicyBackend:
        import torch
        from spire.tokenize import Tokenizer, TokenizerConfig
        from spire.train import build
        from spire.vocab import Catalog, Vocab
        from spire_coop.models.solo_student import SpireToE2EStudent, StudentConfig, make_student_tokenizer_config
        from spire_coop.models.team_features import attach_team_features

        ckpt = Path(checkpoint_path).expanduser()
        vdir = Path(vocab_dir).expanduser()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        if not (vdir / "vocab.json").is_file():
            raise FileNotFoundError(f"vocab.json not found in {vdir}")
        # Ensure CleanGeneralMech loads fair-localization-eng.json from vocab_dir when present.
        loc_file = vdir / "fair-localization-eng.json"
        if loc_file.is_file() and not os.environ.get("SPIREHOST_LOCALIZATION"):
            os.environ["SPIREHOST_LOCALIZATION"] = str(loc_file)
        if loc_file.is_file() and not os.environ.get("SPIREHOST_GAME_DIR"):
            os.environ["SPIREHOST_GAME_DIR"] = str(vdir)
        apply_torch_runtime(device)

        vocab = Vocab.load(vdir / "vocab.json")
        catalog = Catalog.load(vdir / "catalog.json", vocab)
        raw_state = state if state is not None else torch.load(ckpt, map_location="cpu", weights_only=True)
        from spire_coop.models.wc580 import with_training_registry
        st = _check_global_checkpoint(
            with_training_registry(raw_state), int(vocab.hash), allow_compat_vocab=allow_compat_vocab, live_vocab=vocab
        )

        # Prefer embedded architecture configs. Legacy exports can use an optional
        # Solo B2 checkpoint or the B2 defaults
        # (`make_student_tokenizer_config()` / `StudentConfig()` == plan2_b2f40 B2 configs).
        tok_raw = st.get("tokenizer_config")
        stu_raw = st.get("student_config")
        if (tok_raw is None or stu_raw is None) and base_b2_ckpt is not None:
            base_path = Path(base_b2_ckpt).expanduser()
            if not base_path.is_file():
                raise FileNotFoundError(f"--base-b2-ckpt not found: {base_path}")
            base = torch.load(base_path, map_location="cpu", weights_only=True)
            tok_raw = tok_raw if tok_raw is not None else base.get("tokenizer_config")
            stu_raw = stu_raw if stu_raw is not None else base.get("student_config")
        tok_cfg = build(TokenizerConfig, tok_raw) if tok_raw is not None else make_student_tokenizer_config()
        stu_cfg = StudentConfig.from_dict(stu_raw) if stu_raw is not None else StudentConfig()

        tokenizer = Tokenizer(vocab, tok_cfg)
        net = SpireToE2EStudent(tokenizer.layout, catalog, stu_cfg)
        sd = {
            str(k).removeprefix("_orig_mod."): (v.float() if v.is_floating_point() else v)
            for k, v in st["state_dict"].items()
        }
        sd = remap_ids_weight_for_vocab_growth(
            sd,
            registry=st.get("vocab_registry"),
            tok_cfg=tok_cfg,
            live_layout=tokenizer.layout,
            key="ids.weight",
        )
        team_features = bool(st.get("team_features")) or any(k.startswith(TEAM_FEATURES_PREFIX) for k in sd)
        if team_features:
            attach_team_features(net, tokenizer.layout)
        if "boss_features.weight" in sd:
            from spire_coop.models.boss25_features import attach_boss_features

            if not team_features or tuple(sd["boss_features.weight"].shape) != (25, net.cfg.dim):
                raise ValueError("WC580 requires team features and a 25-row boss embedding")
            attach_boss_features(net, tokenizer, catalog.raw)
        net.load_state_dict(sd, strict=True)
        net.to(torch.device(device.torch_device))
        place_trunk_on_device(net, device)
        if device.is_dml_hybrid:
            from spire_coop.mod_bridge.dml_trunk import OnnxDirectMLTrunk

            try:
                net.external_trunk = OnnxDirectMLTrunk.from_student(net, cache_dir=ckpt.parent)
            except Exception as exc:
                logging.getLogger(__name__).warning("DirectML model initialization failed, using CPU: %s", exc)
                device = InferenceDevice("cpu", "fp32", device.cpu_threads)
        net.eval()
        if device.autocast_enabled:
            set_model_amp_dtype(net, device.dtype)
        backend = cls(
            net,
            tokenizer,
            device=device,
            vocab_hash=int(vocab.hash),
            catalog_hash=int(getattr(catalog, "hash", 0) or 0),
            team_features=team_features,
            use_cycle_ban=use_cycle_ban,
            enable_wait=enable_wait,
            top_k=top_k,
            temperature=temperature,
        )
        # Capture configuration only. No critic file access, weights or network until opt-in.
        actor_meta = {k: st.get(k) for k in ("vocab_hash", "vocab_registry", "team_features")}

        def make_win_predictor():
            from spire_coop.mod_bridge.team_win import TeamWinPredictor

            return TeamWinPredictor.load(ckpt, actor_meta, tokenizer, catalog, stu_cfg, team_features)

        backend.win_factory = make_win_predictor
        return backend

    # ------------------------------------------------------------------ state

    def reset_episode(self) -> None:
        self._cycle_bans.clear()
        self._logit_cache.clear()

    def _new_cycle_ban(self) -> Any:
        from spire.cycle import CycleBan

        return CycleBan(self._tok.vocab, commit_select=False, mode="mask", mask_dominated_potion_discard=True)

    def _seat_cycle_ban(self, seat: int, mode: str) -> Any | None:
        if not self._use_cycle_ban:
            return None
        if mode == "advisor":
            return self._new_cycle_ban()
        ban = self._cycle_bans.get(seat)
        if ban is None:
            ban = self._new_cycle_ban()
            self._cycle_bans[seat] = ban
        return ban

    # ------------------------------------------------------------------ inference

    def _encode(self, frame: Any, seat: int, *, global_combat: bool, mode: str) -> _EncodedFrame:
        from spire.schema import ActionCol, G, Kind, SeatCol, Table
        from spire_coop.runtime.frame_utils import strip_frame_trailers

        frame = strip_frame_trailers(
            frame,
            keep_structured_refs=bool(self._tok.config.structured_obs),
            keep_public_inputs_v2=bool(self._tok.config.public_inputs_v2),
        )
        sample = self._tok.encode(frame)
        owners = np.asarray(frame.actions[:, int(ActionCol.SEAT)], dtype=np.int64)
        verbs = np.asarray(frame.actions[:, int(ActionCol.VERB)], dtype=np.int64)
        in_combat = bool(int(frame.gvals[int(G.IN_COMBAT)])) and int(frame.kind) == int(Kind.COMBAT)
        cycle_ban = None
        if in_combat:
            if global_combat:
                # MultiplayerEnv._active_combat_seats: seats with rows that have not ended their turn.
                seats_tbl = frame.table(Table.SEATS)
                present = sorted(set(owners.tolist()))
                active = [
                    s for s in present
                    if not (seats_tbl.shape[0] > s and int(seats_tbl[s, int(SeatCol.READY_TO_END_TURN)]) != 0)
                ] or present
                legal = np.isin(owners, active)
            else:
                legal = owners == seat
        else:
            legal = owners == seat
            cycle_ban = self._seat_cycle_ban(seat, mode)
            if cycle_ban is not None:
                cycle_ban.observe(frame, sample)
                if cycle_ban.active_bans:
                    allowed = legal.copy()
                    allowed[list(cycle_ban.active_bans)] = False
                    if allowed.any():
                        legal = allowed
                    else:
                        cycle_ban.clear()
        if not legal.any() or sample.n_actions != len(legal):
            raise ValueError("empty or misaligned Global B2 action table")
        return _EncodedFrame(sample, legal, owners, verbs, in_combat, cycle_ban)

    def _logits(self, enc: _EncodedFrame) -> np.ndarray:
        torch = self._torch
        batch = self._tok.collate([enc.sample])
        mask = batch["act_mask"]
        mask[0, : len(enc.legal)] &= torch.from_numpy(enc.legal)
        batch = {k: (v.to(self._dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.inference_mode():
            try:
                z = self._net.policy(batch, bf16=self._autocast)
            except Exception as exc:
                if self.device != "dml-hybrid" or self._net.external_trunk is None:
                    raise
                # Only the trunk was offloaded. All fp32 parameters are still resident on CPU.
                logging.getLogger(__name__).warning("DirectML inference failed, retrying on CPU: %s", exc)
                self._net.external_trunk = None
                self.device = "cpu"
                self.device_label = "CPU"
                self._combat_ms.clear()
                self._logit_cache.clear()
                z = self._net.policy(batch, bf16=False)
        return z[0, : len(enc.legal)].float().cpu().numpy()

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        finite = np.isfinite(logits)
        t = self._temperature if self._temperature > 0.0 else 1.0
        z = np.where(finite, logits / t, -np.inf)
        m = float(np.max(z[finite]))
        ex = np.where(finite, np.exp(z - m), 0.0)
        return ex / float(ex.sum())

    def infer(
        self,
        spob: bytes,
        *,
        seat: int,
        allow_wait: bool,
        comm_mode: bool,
        teammate_comm: list[dict[str, Any]],
        waiting_rel_seats: Sequence[bool] = (),
        wait_streak: int = 0,
        max_wait_streak: int = 64,
        frame_is_ego: bool = False,
        mode: str = "partner",
        global_actions: bool = False,
        human_seats: frozenset[int] = frozenset(),
    ) -> PolicyOutput:
        from spire.proto import parse_frame
        from spire.schema import G, Kind

        if frame_is_ego and seat != 0:
            raise ValueError("Global B2 needs raw absolute-seat frames (frame_is_ego=True is unsupported)")
        started = time.perf_counter()
        frame = parse_frame(spob)
        n_actions = int(frame.n_actions)
        if n_actions <= 0:
            raise ValueError("SPOB frame contains 0 legal actions.")
        is_combat = bool(int(frame.gvals[int(G.IN_COMBAT)])) and int(frame.kind) == int(Kind.COMBAT)
        global_combat = bool(global_actions) and is_combat
        if global_combat:
            spob = _set_acting_seat(spob, -1)
            frame = parse_frame(spob)

        enc = self._encode(frame, seat, global_combat=global_combat, mode=mode)
        logits: np.ndarray | None = None
        key = frame_cache_key(spob) if enc.in_combat else None
        if key is not None:
            cached = self._logit_cache.get(key)
            if cached is not None and len(cached) == n_actions:
                self._logit_cache.move_to_end(key)
                self.cache_hits += 1
                logits = cached
        if logits is None:
            logits = self._logits(enc)
            if enc.in_combat:
                self._combat_ms.append((time.perf_counter() - started) * 1000)
                if len(self._combat_ms) >= 30:
                    p50, p95 = np.percentile(self._combat_ms, [50, 95])
                    print(f"[SpireCoop] Combat latency ({self.device}, 30 uncached): "
                          f"p50={p50:.0f}ms p95={p95:.0f}ms", flush=True)
                    self._combat_ms.clear()
            if key is not None:
                self._logit_cache[key] = logits
                while len(self._logit_cache) > _LOGIT_CACHE_SIZE:
                    self._logit_cache.popitem(last=False)
        logits = np.where(enc.legal, logits, -np.inf)
        probs = self._softmax(logits)

        own = enc.legal & (enc.owners == seat)
        if not own.any():
            raise ValueError(f"SPOB frame has no legal action for seat {seat}")
        own_logits = np.where(own, logits, -np.inf)
        own_best = int(np.argmax(own_logits))
        team_best = int(np.argmax(logits))
        best_seat = int(enc.owners[team_best])

        extras: dict[str, Any] = {}
        is_wait = False
        if global_combat:
            extras["team_best"] = {"seat": best_seat, "action_index": team_best, "prob": round(float(probs[team_best]), 6)}
            can_wait = (
                mode == "partner"
                and self.supports_wait
                and bool(allow_wait)
                and int(wait_streak) < int(max_wait_streak)
                and best_seat != seat
                and int(enc.verbs[team_best]) != _VERB_END_TURN
            )
            if can_wait:
                is_wait = True
                extras["wait_for"] = {
                    "seat": best_seat,
                    "action_index": team_best,
                    "is_human": best_seat in human_seats,
                }

        act_idx = -1 if is_wait else own_best
        if enc.cycle_ban is not None and mode == "partner" and enc.cycle_ban.observed is not None:
            enc.cycle_ban.record(frame, own_best)

        out_probs = [float(p) for p in probs]
        out_logits = [float(x) for x in own_logits]
        wait_prob = 0.0
        if allow_wait:
            wait_prob = float(probs[team_best]) if is_wait else 0.0
            out_probs.append(wait_prob)
            out_logits.append(0.0 if is_wait else float("-inf"))
        top_k = build_top_k(out_probs, n_actions, bool(allow_wait), k=self._top_k, logits=out_logits)
        return PolicyOutput(
            is_wait=is_wait,
            action_index=act_idx,
            action_prob=wait_prob if is_wait else float(probs[own_best]),
            wait_prob=wait_prob,
            probs=out_probs,
            value=None,
            top_k=top_k,
            comm_used=False,
            extras=extras or None,
        )


def peek_checkpoint_format(path: str | Path) -> tuple[str, Mapping[str, Any] | None]:
    """Returns (format, loaded_state_if_global). Loads once; M1 files are re-read by CoopPolicy."""
    import torch

    state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    fmt = str(state.get("format", "")) if isinstance(state, Mapping) else ""
    return fmt, (state if fmt == GLOBAL_B2_FORMAT else None)


__all__ = ["GLOBAL_B2_FORMAT", "GlobalB2PolicyBackend", "frame_cache_key", "peek_checkpoint_format"]
