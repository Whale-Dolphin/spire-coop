from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from spire.proto import Frame, ResetCmd
from spire.schema import HEADER_LEN, WORD, H, Kind, Verb
from spire.tokenize import CYCLE_BAN_SLOTS
from spire.vocab import Vocab

from spire_coop.models.global_policy import GlobalFrame
from spire_coop.multiplayer.env.mp_env import strip_frame_trailers
from spire_coop.multiplayer.global_data import NpzFrameStore


def normalize_payload(payload: bytes | bytearray) -> bytes:
    """Zero out ONLY H.EPISODE_ID (word 5) and H.HOST_US (word 14) for cross-process comparison."""
    buf = bytearray(payload)
    assert len(buf) >= HEADER_LEN * WORD
    ep_off = int(H.EPISODE_ID) * WORD
    us_off = int(H.HOST_US) * WORD
    buf[ep_off : ep_off + WORD] = b"\x00\x00\x00\x00"
    buf[us_off : us_off + WORD] = b"\x00\x00\x00\x00"
    return bytes(buf)


MANIFEST_SCHEMA = "v3_collect_manifest/1"
EPISODE_SCHEMA = "v3_collect_episode/1"
KEYFRAME_SCHEMA = "v3_collect_keyframe/1"


def normalize_frame_payload(payload: bytes | bytearray) -> bytes:
    """Zero out ONLY H.EPISODE_ID and H.HOST_US (reusing `solver/verify_a0_fork.normalize_payload`)."""
    return normalize_payload(payload)


def frame_payload_sha256(payload: bytes | bytearray) -> str:
    """SHA-256 hex digest of normalized raw SpireHost frame payload."""
    return hashlib.sha256(normalize_frame_payload(payload)).hexdigest()


def _kind_name(kind_id: int) -> str:
    try:
        return Kind(int(kind_id)).name
    except ValueError:
        return f"KIND_{int(kind_id)}"


def _verb_name(verb_id: int) -> str:
    try:
        return Verb(int(verb_id)).name
    except ValueError:
        return f"VERB_{int(verb_id)}"


@dataclass(frozen=True)
class EpisodeRecord:
    """One collected episode including its COMPLETE replayable host action prefix."""

    schema: str
    episode_id: str
    ep_idx: int
    game_version: str
    vocab_hash: int
    catalog_hash: int
    seed: str
    wire_int: int
    seed_canonical: str
    n_seats: int
    lineup: tuple[str, ...]
    character_ids: tuple[int, ...]
    lineup_pattern: str
    ascension: int
    comm_enabled: bool
    view_mode: int
    view_seat: int
    reset_flags: int
    max_decisions: int
    policy_ckpt: str
    policy_ckpt_md5: str
    policy_team_features: bool
    policy_temperature: float
    outcome: str
    won: bool
    final_floor: int
    truncated_reason: str | None
    error: str | None
    n_steps: int
    n_combat_steps: int
    n_combat_prompt_steps: int
    n_ooc_steps: int
    n_keyframes: int
    n_searchable_combat_keyframes: int
    n_searchable_ooc_keyframes: int
    host_actions: tuple[int, ...]
    step_ids: tuple[int, ...]
    final_frame_sha256: str | None
    terminal_result: int | None
    wall_s: float
    sim_s: float
    infer_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "episode_id": self.episode_id,
            "ep_idx": self.ep_idx,
            "game_version": self.game_version,
            "vocab_hash": self.vocab_hash,
            "catalog_hash": self.catalog_hash,
            "seed": self.seed,
            "wire_int": self.wire_int,
            "seed_canonical": self.seed_canonical,
            "n_seats": self.n_seats,
            "lineup": list(self.lineup),
            "character_ids": list(self.character_ids),
            "lineup_pattern": self.lineup_pattern,
            "ascension": self.ascension,
            "comm_enabled": self.comm_enabled,
            "view_mode": self.view_mode,
            "view_seat": self.view_seat,
            "reset_flags": self.reset_flags,
            "max_decisions": self.max_decisions,
            "policy_ckpt": self.policy_ckpt,
            "policy_ckpt_md5": self.policy_ckpt_md5,
            "policy_team_features": self.policy_team_features,
            "policy_temperature": self.policy_temperature,
            "outcome": self.outcome,
            "won": self.won,
            "final_floor": self.final_floor,
            "truncated_reason": self.truncated_reason,
            "error": self.error,
            "n_steps": self.n_steps,
            "n_combat_steps": self.n_combat_steps,
            "n_combat_prompt_steps": self.n_combat_prompt_steps,
            "n_ooc_steps": self.n_ooc_steps,
            "n_keyframes": self.n_keyframes,
            "n_searchable_combat_keyframes": self.n_searchable_combat_keyframes,
            "n_searchable_ooc_keyframes": self.n_searchable_ooc_keyframes,
            "host_actions": list(self.host_actions),
            "step_ids": list(self.step_ids),
            "final_frame_sha256": self.final_frame_sha256,
            "terminal_result": self.terminal_result,
            "wall_s": self.wall_s,
            "sim_s": self.sim_s,
            "infer_s": self.infer_s,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EpisodeRecord:
        if d.get("schema") != EPISODE_SCHEMA:
            raise ValueError(f"Expected schema {EPISODE_SCHEMA!r}, got {d.get('schema')!r}")
        host_actions = tuple(int(a) for a in d["host_actions"])
        step_ids = tuple(int(s) for s in d["step_ids"])
        if len(host_actions) != len(step_ids) or len(host_actions) != int(d["n_steps"]):
            raise ValueError(
                f"Episode {d.get('episode_id')} prefix length mismatch: "
                f"n_steps={d.get('n_steps')} host_actions={len(host_actions)} step_ids={len(step_ids)}"
            )
        return cls(
            schema=str(d["schema"]),
            episode_id=str(d["episode_id"]),
            ep_idx=int(d["ep_idx"]),
            game_version=str(d["game_version"]),
            vocab_hash=int(d["vocab_hash"]),
            catalog_hash=int(d["catalog_hash"]),
            seed=str(d["seed"]),
            wire_int=int(d["wire_int"]),
            seed_canonical=str(d["seed_canonical"]),
            n_seats=int(d["n_seats"]),
            lineup=tuple(str(c) for c in d["lineup"]),
            character_ids=tuple(int(c) for c in d["character_ids"]),
            lineup_pattern=str(d["lineup_pattern"]),
            ascension=int(d["ascension"]),
            comm_enabled=bool(d["comm_enabled"]),
            view_mode=int(d["view_mode"]),
            view_seat=int(d["view_seat"]),
            reset_flags=int(d["reset_flags"]),
            max_decisions=int(d.get("max_decisions", 0)),
            policy_ckpt=str(d["policy_ckpt"]),
            policy_ckpt_md5=str(d["policy_ckpt_md5"]),
            policy_team_features=bool(d["policy_team_features"]),
            policy_temperature=float(d["policy_temperature"]),
            outcome=str(d["outcome"]),
            won=bool(d["won"]),
            final_floor=int(d["final_floor"]),
            truncated_reason=d.get("truncated_reason"),
            error=d.get("error"),
            n_steps=int(d["n_steps"]),
            n_combat_steps=int(d["n_combat_steps"]),
            n_combat_prompt_steps=int(d["n_combat_prompt_steps"]),
            n_ooc_steps=int(d["n_ooc_steps"]),
            n_keyframes=int(d["n_keyframes"]),
            n_searchable_combat_keyframes=int(d["n_searchable_combat_keyframes"]),
            n_searchable_ooc_keyframes=int(d["n_searchable_ooc_keyframes"]),
            host_actions=host_actions,
            step_ids=step_ids,
            final_frame_sha256=d.get("final_frame_sha256"),
            terminal_result=(int(d["terminal_result"]) if d.get("terminal_result") is not None else None),
            wall_s=float(d["wall_s"]),
            sim_s=float(d["sim_s"]),
            infer_s=float(d["infer_s"]),
        )

    def to_reset_cmd(self, vocab: Vocab | None = None) -> ResetCmd:
        """Build the exact `spire.proto.ResetCmd` to replay this episode on SpireHost."""
        char_ids = self.character_ids
        if vocab is not None:
            resolved = tuple(int(vocab.id("character", c)) for c in self.lineup)
            if resolved != char_ids:
                raise ValueError(
                    f"Character ID mismatch for {self.episode_id}: recorded {char_ids} vs vocab {resolved}"
                )
        return ResetCmd(
            seed=int(self.wire_int),
            characters=char_ids,
            ascension=int(self.ascension),
            view_mode=int(self.view_mode),
            view_seat=int(self.view_seat),
            flags=int(self.reset_flags),
            max_decisions=int(self.max_decisions),
        )

    def prefix_for(self, prefix_len: int) -> tuple[int, ...]:
        """Return the exact host action prefix `[0 : prefix_len]` to reach decision `prefix_len`."""
        n = int(prefix_len)
        if not (0 <= n <= len(self.host_actions)):
            raise IndexError(f"prefix_len={n} out of [0, {len(self.host_actions)}] for {self.episode_id}")
        return self.host_actions[:n]


@dataclass(frozen=True)
class KeyframeRecord:
    """One recorded decision keyframe (combat, combat_prompt, or non-combat OOC)."""

    schema: str
    keyframe_id: str
    episode_id: str
    ep_idx: int
    game_version: str
    vocab_hash: int
    catalog_hash: int
    seed: str
    wire_int: int
    n_seats: int
    lineup: tuple[str, ...]
    ascension: int
    comm_enabled: bool
    reset_flags: int
    prefix_len: int
    step_id: int
    phase: str  # "combat" | "combat_prompt" | "ooc"
    in_combat: bool
    kind: int
    kind_name: str
    act_index: int
    act_floor: int
    floor: int
    room_type: int
    room_name: str
    round: int
    acting_seat: int
    rr_seat: int
    active_combat_seats: tuple[int, ...]
    n_actions: int
    n_legal: int
    legal_mask: tuple[bool, ...]
    legal_host_actions: tuple[int, ...]
    action_ban: tuple[bool, ...] | None
    cycle_ban_slots: tuple[int, ...] | None
    chosen_seat: int
    chosen_host_action: int
    chosen_verb: int
    chosen_action_type: str
    chosen_prob: float
    top1_prob: float
    top2_prob: float
    entropy: float
    policy_topk: tuple[dict[str, Any], ...]
    keyframe_tags: tuple[str, ...]
    is_searchable_combat: bool
    is_searchable_ooc: bool
    frame_ref: str
    frame_sha256: str
    teammate_private_screens: dict[str, Any] | None
    source_dir: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "keyframe_id": self.keyframe_id,
            "episode_id": self.episode_id,
            "ep_idx": self.ep_idx,
            "game_version": self.game_version,
            "vocab_hash": self.vocab_hash,
            "catalog_hash": self.catalog_hash,
            "seed": self.seed,
            "wire_int": self.wire_int,
            "n_seats": self.n_seats,
            "lineup": list(self.lineup),
            "ascension": self.ascension,
            "comm_enabled": self.comm_enabled,
            "reset_flags": self.reset_flags,
            "prefix_len": self.prefix_len,
            "step_id": self.step_id,
            "phase": self.phase,
            "in_combat": self.in_combat,
            "kind": self.kind,
            "kind_name": self.kind_name,
            "act_index": self.act_index,
            "act_floor": self.act_floor,
            "floor": self.floor,
            "room_type": self.room_type,
            "room_name": self.room_name,
            "round": self.round,
            "acting_seat": self.acting_seat,
            "rr_seat": self.rr_seat,
            "active_combat_seats": list(self.active_combat_seats),
            "n_actions": self.n_actions,
            "n_legal": self.n_legal,
            "legal_mask": list(self.legal_mask),
            "legal_host_actions": list(self.legal_host_actions),
            "action_ban": (list(self.action_ban) if self.action_ban is not None else None),
            "cycle_ban_slots": (list(self.cycle_ban_slots) if self.cycle_ban_slots is not None else None),
            "chosen_seat": self.chosen_seat,
            "chosen_host_action": self.chosen_host_action,
            "chosen_verb": self.chosen_verb,
            "chosen_action_type": self.chosen_action_type,
            "chosen_prob": self.chosen_prob,
            "top1_prob": self.top1_prob,
            "top2_prob": self.top2_prob,
            "entropy": self.entropy,
            "policy_topk": [dict(x) for x in self.policy_topk],
            "keyframe_tags": list(self.keyframe_tags),
            "is_searchable_combat": self.is_searchable_combat,
            "is_searchable_ooc": self.is_searchable_ooc,
            "frame_ref": self.frame_ref,
            "frame_sha256": self.frame_sha256,
            "teammate_private_screens": self.teammate_private_screens,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], *, source_dir: str = "") -> KeyframeRecord:
        if d.get("schema") != KEYFRAME_SCHEMA:
            raise ValueError(f"Expected schema {KEYFRAME_SCHEMA!r}, got {d.get('schema')!r}")
        legal_mask = tuple(bool(x) for x in d["legal_mask"])
        legal_ids = tuple(int(x) for x in d["legal_host_actions"])
        if len(legal_mask) != int(d["n_actions"]):
            raise ValueError(f"legal_mask length {len(legal_mask)} != n_actions {d['n_actions']}")
        if len(legal_ids) != int(d["n_legal"]) or sum(legal_mask) != len(legal_ids):
            raise ValueError(f"legal_mask / legal_host_actions count mismatch on {d.get('keyframe_id')}")
        ab = d.get("action_ban")
        cb = d.get("cycle_ban_slots")
        return cls(
            schema=str(d["schema"]),
            keyframe_id=str(d["keyframe_id"]),
            episode_id=str(d["episode_id"]),
            ep_idx=int(d["ep_idx"]),
            game_version=str(d["game_version"]),
            vocab_hash=int(d["vocab_hash"]),
            catalog_hash=int(d["catalog_hash"]),
            seed=str(d["seed"]),
            wire_int=int(d["wire_int"]),
            n_seats=int(d["n_seats"]),
            lineup=tuple(str(c) for c in d["lineup"]),
            ascension=int(d["ascension"]),
            comm_enabled=bool(d["comm_enabled"]),
            reset_flags=int(d["reset_flags"]),
            prefix_len=int(d["prefix_len"]),
            step_id=int(d["step_id"]),
            phase=str(d["phase"]),
            in_combat=bool(d["in_combat"]),
            kind=int(d["kind"]),
            kind_name=str(d["kind_name"]),
            act_index=int(d["act_index"]),
            act_floor=int(d["act_floor"]),
            floor=int(d["floor"]),
            room_type=int(d["room_type"]),
            room_name=str(d["room_name"]),
            round=int(d["round"]),
            acting_seat=int(d["acting_seat"]),
            rr_seat=int(d["rr_seat"]),
            active_combat_seats=tuple(int(s) for s in d["active_combat_seats"]),
            n_actions=int(d["n_actions"]),
            n_legal=int(d["n_legal"]),
            legal_mask=legal_mask,
            legal_host_actions=legal_ids,
            action_ban=(tuple(bool(x) for x in ab) if ab is not None else None),
            cycle_ban_slots=(tuple(int(x) for x in cb) if cb is not None else None),
            chosen_seat=int(d["chosen_seat"]),
            chosen_host_action=int(d["chosen_host_action"]),
            chosen_verb=int(d["chosen_verb"]),
            chosen_action_type=str(d["chosen_action_type"]),
            chosen_prob=float(d["chosen_prob"]),
            top1_prob=float(d["top1_prob"]),
            top2_prob=float(d["top2_prob"]),
            entropy=float(d["entropy"]),
            policy_topk=tuple(dict(x) for x in (d.get("policy_topk") or ())),
            keyframe_tags=tuple(str(t) for t in (d.get("keyframe_tags") or ())),
            is_searchable_combat=bool(d["is_searchable_combat"]),
            is_searchable_ooc=bool(d["is_searchable_ooc"]),
            frame_ref=str(d["frame_ref"]),
            frame_sha256=str(d["frame_sha256"]),
            teammate_private_screens=d.get("teammate_private_screens"),
            source_dir=str(source_dir),
        )


@dataclass(frozen=True)
class SearchTask:
    """Search-ready unit tying a keyframe to its raw Frame, exact host prefix, mask, and BranchContext."""

    episode: EpisodeRecord
    keyframe: KeyframeRecord
    frame: Frame
    reset_cmd: ResetCmd
    prefix_host_actions: tuple[int, ...]
    legal_mask: np.ndarray  # [n_actions] bool
    legal_host_actions: tuple[int, ...]
    cycle_ban_slots: tuple[int, ...] | None

    def to_global_frame(self, tok: Any) -> GlobalFrame:
        """Encode this keyframe into a `GlobalFrame` with exact recorded legal_mask and CycleBan slots."""
        adapted = strip_frame_trailers(
            self.frame,
            keep_structured_refs=bool(tok.config.structured_obs),
            keep_public_inputs_v2=bool(tok.config.public_inputs_v2),
        )
        sample = tok.encode(adapted)
        if self.cycle_ban_slots is not None:
            if len(self.cycle_ban_slots) != CYCLE_BAN_SLOTS:
                raise ValueError(
                    f"Expected {CYCLE_BAN_SLOTS} cycle_ban_slots, got {len(self.cycle_ban_slots)}"
                )
            sample.history[-CYCLE_BAN_SLOTS:] = np.asarray(self.cycle_ban_slots, dtype=sample.history.dtype)
        if sample.n_actions != len(self.legal_mask):
            raise ValueError(
                f"sample.n_actions={sample.n_actions} != len(legal_mask)={len(self.legal_mask)} "
                f"for {self.keyframe.keyframe_id}"
            )
        return GlobalFrame(sample=sample, legal=self.legal_mask.copy())


class V3TrajectoryDataset:
    """Search-facing reader over one or more `v3_collect` output directories.

    Guarantees version/vocab consistency, resolves sidecar `.npz` frames via `sft_data.NpzFrameStore`,
    verifies frame payload SHA-256 on demand, and builds `solver/backends.py` `BranchContext` objects.
    """

    def __init__(
        self,
        dirs: Path | str | Sequence[Path | str],
        *,
        vocab: Vocab | None = None,
        strict_version: bool = True,
    ) -> None:
        if isinstance(dirs, (str, Path)):
            dir_list = [Path(dirs)]
        else:
            dir_list = [Path(d) for d in dirs]
        if not dir_list:
            raise ValueError("V3TrajectoryDataset requires at least one directory")
        self.dirs: tuple[Path, ...] = tuple(d.resolve() for d in dir_list)
        self.vocab = vocab
        self.manifests: list[dict[str, Any]] = []
        self.episodes: dict[str, EpisodeRecord] = {}
        self.keyframes: list[KeyframeRecord] = []
        self._episode_dir: dict[str, Path] = {}
        self._keyframes_by_ep: dict[str, list[KeyframeRecord]] = {}
        self._stores: dict[Path, NpzFrameStore] = {}

        exp_ver = str(getattr(vocab, "game_version", "")) if vocab is not None else None
        exp_vhash = int(vocab.hash) if vocab is not None else None

        for d in self.dirs:
            if not d.is_dir():
                raise FileNotFoundError(f"v3_collect directory not found: {d}")
            mpath = d / "manifest.json"
            if mpath.is_file():
                m = json.loads(mpath.read_text(encoding="utf-8"))
                if m.get("schema") != MANIFEST_SCHEMA:
                    raise ValueError(f"Unexpected manifest schema in {mpath}: {m.get('schema')!r}")
                if strict_version and exp_ver is not None and str(m.get("game_version")) != exp_ver:
                    raise ValueError(
                        f"game_version mismatch in {mpath}: {m.get('game_version')} != {exp_ver}"
                    )
                if strict_version and exp_vhash is not None and int(m.get("vocab_hash", -1)) != exp_vhash:
                    raise ValueError(f"vocab_hash mismatch in {mpath}: {m.get('vocab_hash')} != {exp_vhash}")
                self.manifests.append(m)

            ep_path = d / "episodes.jsonl"
            if not ep_path.is_file():
                raise FileNotFoundError(f"Missing episodes.jsonl in {d}")
            with ep_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    ep = EpisodeRecord.from_dict(json.loads(line))
                    if strict_version and exp_ver is not None and ep.game_version != exp_ver:
                        raise ValueError(
                            f"Episode {ep.episode_id} game_version {ep.game_version} != {exp_ver}"
                        )
                    if strict_version and exp_vhash is not None and ep.vocab_hash != exp_vhash:
                        raise ValueError(f"Episode {ep.episode_id} vocab_hash {ep.vocab_hash} != {exp_vhash}")
                    if ep.episode_id in self.episodes:
                        raise ValueError(f"Duplicate episode_id across dataset dirs: {ep.episode_id}")
                    self.episodes[ep.episode_id] = ep
                    self._episode_dir[ep.episode_id] = d
                    self._keyframes_by_ep[ep.episode_id] = []

            kf_path = d / "keyframes.jsonl"
            if not kf_path.is_file():
                raise FileNotFoundError(f"Missing keyframes.jsonl in {d}")
            with kf_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    kf = KeyframeRecord.from_dict(json.loads(line), source_dir=str(d))
                    if kf.episode_id not in self.episodes:
                        raise ValueError(
                            f"Keyframe {kf.keyframe_id} references unknown episode {kf.episode_id}"
                        )
                    ep = self.episodes[kf.episode_id]
                    if kf.prefix_len < 0 or kf.prefix_len >= ep.n_steps:
                        raise ValueError(
                            f"Keyframe {kf.keyframe_id} prefix_len={kf.prefix_len} out of [0, {ep.n_steps})"
                        )
                    if ep.step_ids[kf.prefix_len] != kf.step_id:
                        raise ValueError(
                            f"Keyframe {kf.keyframe_id} step_id={kf.step_id} != episode step_id={ep.step_ids[kf.prefix_len]}"
                        )
                    if ep.host_actions[kf.prefix_len] != kf.chosen_host_action:
                        raise ValueError(
                            f"Keyframe {kf.keyframe_id} chosen_host_action={kf.chosen_host_action} != "
                            f"episode host_actions[{kf.prefix_len}]={ep.host_actions[kf.prefix_len]}"
                        )
                    self.keyframes.append(kf)
                    self._keyframes_by_ep[kf.episode_id].append(kf)

    def __len__(self) -> int:
        return len(self.keyframes)

    def close(self) -> None:
        for store in self._stores.values():
            for npz in getattr(store, "_files", {}).values():
                try:
                    npz.close()
                except Exception:
                    pass
        self._stores.clear()

    def _store_for(self, kf: KeyframeRecord) -> NpzFrameStore:
        d = Path(kf.source_dir) if kf.source_dir else self._episode_dir[kf.episode_id]
        store = self._stores.get(d)
        if store is None:
            store = NpzFrameStore(d)
            self._stores[d] = store
        return store

    def list_episodes(
        self,
        *,
        outcomes: Sequence[str] | None = None,
        n_seats: Sequence[int] | None = None,
    ) -> list[EpisodeRecord]:
        out_set = set(outcomes) if outcomes is not None else None
        seat_set = {int(s) for s in n_seats} if n_seats is not None else None
        res: list[EpisodeRecord] = []
        for ep in self.episodes.values():
            if out_set is not None and ep.outcome not in out_set:
                continue
            if seat_set is not None and ep.n_seats not in seat_set:
                continue
            res.append(ep)
        return res

    def keyframes_for_episode(self, episode_id: str) -> list[KeyframeRecord]:
        return list(self._keyframes_by_ep[episode_id])

    def get_prefix_actions(self, kf: KeyframeRecord) -> tuple[int, ...]:
        return self.episodes[kf.episode_id].prefix_for(kf.prefix_len)

    def load_frame(self, kf: KeyframeRecord, *, verify_sha256: bool = True) -> Frame:
        frame = self._store_for(kf).get(kf.frame_ref)
        if verify_sha256:
            got = frame_payload_sha256(frame.payload)
            if got != kf.frame_sha256:
                raise ValueError(
                    f"Frame SHA-256 mismatch for {kf.keyframe_id} ({kf.frame_ref}): "
                    f"stored={got} != recorded={kf.frame_sha256}"
                )
        if frame.step_id != kf.step_id or frame.n_actions != kf.n_actions:
            raise ValueError(
                f"Frame metadata mismatch for {kf.keyframe_id}: "
                f"frame=(step={frame.step_id}, n_act={frame.n_actions}) != "
                f"record=(step={kf.step_id}, n_act={kf.n_actions})"
            )
        return frame

    def iter_keyframes(
        self,
        *,
        phase: str | None = None,
        phases: Sequence[str] | None = None,
        searchable_combat_only: bool = False,
        searchable_ooc_only: bool = False,
        n_seats: Sequence[int] | None = None,
        kinds: Sequence[str | int] | None = None,
        tags_any: Sequence[str] | None = None,
        tags_all: Sequence[str] | None = None,
        min_legal: int | None = None,
        max_top1_prob: float | None = None,
        episode_ids: Sequence[str] | None = None,
        outcomes: Sequence[str] | None = None,
    ) -> Iterator[KeyframeRecord]:
        phase_set: set[str] | None = None
        if phase is not None:
            phase_set = {phase}
        if phases is not None:
            phase_set = (phase_set or set()) | set(phases)
        seat_set = {int(s) for s in n_seats} if n_seats is not None else None
        ep_set = set(episode_ids) if episode_ids is not None else None
        out_set = set(outcomes) if outcomes is not None else None
        kind_int_set: set[int] | None = None
        kind_name_set: set[str] | None = None
        if kinds is not None:
            kind_int_set = {int(k) for k in kinds if isinstance(k, int)}
            kind_name_set = {str(k).upper() for k in kinds if isinstance(k, str)}
        any_tag_set = set(tags_any) if tags_any is not None else None
        all_tag_set = set(tags_all) if tags_all is not None else None

        for kf in self.keyframes:
            if ep_set is not None and kf.episode_id not in ep_set:
                continue
            if out_set is not None and self.episodes[kf.episode_id].outcome not in out_set:
                continue
            if phase_set is not None and kf.phase not in phase_set:
                continue
            if searchable_combat_only and not kf.is_searchable_combat:
                continue
            if searchable_ooc_only and not kf.is_searchable_ooc:
                continue
            if seat_set is not None and kf.n_seats not in seat_set:
                continue
            if kind_int_set is not None or kind_name_set is not None:
                match_k = (kind_int_set is not None and kf.kind in kind_int_set) or (
                    kind_name_set is not None and kf.kind_name.upper() in kind_name_set
                )
                if not match_k:
                    continue
            if min_legal is not None and kf.n_legal < int(min_legal):
                continue
            if max_top1_prob is not None and kf.top1_prob > float(max_top1_prob):
                continue
            if any_tag_set is not None and not (any_tag_set & set(kf.keyframe_tags)):
                continue
            if all_tag_set is not None and not all_tag_set.issubset(kf.keyframe_tags):
                continue
            yield kf

    def build_search_task(
        self,
        kf: KeyframeRecord,
        *,
        verify_frame: bool = True,
    ) -> SearchTask:
        ep = self.episodes[kf.episode_id]
        frame = self.load_frame(kf, verify_sha256=verify_frame)
        return SearchTask(
            episode=ep,
            keyframe=kf,
            frame=frame,
            reset_cmd=ep.to_reset_cmd(self.vocab),
            prefix_host_actions=ep.prefix_for(kf.prefix_len),
            legal_mask=np.asarray(kf.legal_mask, dtype=bool),
            legal_host_actions=kf.legal_host_actions,
            cycle_ban_slots=kf.cycle_ban_slots,
        )


def open_dataset(
    dirs: Path | str | Sequence[Path | str],
    *,
    vocab: Vocab | None = None,
    strict_version: bool = True,
) -> V3TrajectoryDataset:
    """Convenience entrypoint for search scripts to open one or more `v3_collect` directories."""
    return V3TrajectoryDataset(dirs, vocab=vocab, strict_version=strict_version)


# --------------------------------------------------------------------------- Behavior Policy Step & Keyframe Selection
