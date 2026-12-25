"""One raw SpireHost frame per row. Action indices stay in host order throughout."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from spire.proto import Frame
from spire.schema import ActionCol, G, Kind
from spire.tokenize import Ent, Sample
from spire.vocab import Vocab

from spire_coop.config import default_vocab_path
from spire_coop.evaluation.mp_batched import BatchedStudentPolicy
from spire_coop.models.packed import PackedMeta, forward_student_packed, precompute_packed_meta
from spire_coop.models.team_features import TEAM_FEATURES_PREFIX, attach_team_features
from spire_coop.multiplayer.env.mp_env import strip_frame_trailers
from spire_coop.multiplayer.global_data import active_combat_seats, new_cycle_bans

B2 = Path(os.environ.get("SPIRE_SOLO_CKPT", "solo-b2.pt")).expanduser()
FORMAT = "team_global_b2/1"


@dataclass
class GlobalFrame:
    sample: Sample
    legal: np.ndarray


def sample_seq_len(sample: Sample, *, promote_powers: bool = True) -> int:
    """Exact packed Transformer token count (base tokens + promoted Ent.POWER kids)."""
    c0, c1, _c2, _c3 = sample.counts
    if not promote_powers or c1 <= 0:
        return int(c0)
    kt = sample.types[c0 : c0 + c1]
    ko = sample.rel[c0 : c0 + c1, 0]
    n_pow = int(((kt == int(Ent.POWER)) & (ko >= 0) & (ko < c0)).sum())
    return int(c0) + n_pow


_INFER_BATCH_KEYS = (
    "types",
    "raw",
    "rel",
    "dest",
    "edges",
    "tok_mask",
    "act_mask",
    "kid_mask",
    "var_mask",
    "no_boss_features",
)


class _PinnedHostStaging:
    """Grow-only reusable pinned CPU staging buffers for async H2D copies on CUDA.

    Eliminates per-batch `cudaHostAlloc` / `cudaFreeHost` driver syncs while keeping
    consecutive `logits()` / `rank()` calls race-free via a CUDA stream event.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._bufs: dict[tuple[str, torch.dtype], torch.Tensor] = {}
        self._ready_event: Any = None

    def _stage_and_copy(self, key: str, src: torch.Tensor) -> torch.Tensor:
        n = int(src.numel())
        if n == 0:
            return src.to(self.device, non_blocking=True)
        buf_key = (key, src.dtype)
        buf = self._bufs.get(buf_key)
        if buf is None or int(buf.numel()) < n:
            cap = max(n, int(buf.numel()) * 2 if buf is not None else n)
            buf = torch.empty(cap, dtype=src.dtype, pin_memory=True)
            self._bufs[buf_key] = buf
        view = buf.narrow(0, 0, n).view(src.shape)
        view.copy_(src)
        return view.to(self.device, non_blocking=True)

    def transfer(
        self,
        batch: dict[str, Any],
        meta: PackedMeta | None,
        *,
        infer_only: bool = True,
    ) -> tuple[dict[str, Any], PackedMeta | None]:
        if self._ready_event is not None:
            self._ready_event.synchronize()
        keys = _INFER_BATCH_KEYS if infer_only else tuple(batch.keys())
        batch_dev: dict[str, Any] = {}
        for k in keys:
            if k not in batch:
                continue
            v = batch[k]
            batch_dev[k] = self._stage_and_copy(f"b:{k}", v) if torch.is_tensor(v) else v
        if meta is None:
            meta_dev = None
        elif meta._i64_buf is not None and meta._i64_slices is not None:
            cu_dev = self._stage_and_copy("m:cu", meta.cu_seqlens)
            i64_dev = self._stage_and_copy("m:i64", meta._i64_buf)
            meta_dev = meta._rebuild_with_buffers(cu_dev, i64_dev)
        else:
            meta_dev = meta.to(self.device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self._ready_event = ev
        return batch_dev, meta_dev


def collate_global_batch(
    tok: Any,
    frames: Sequence[GlobalFrame],
    *,
    use_packed: bool = False,
    g_in_combat_slot: int | None = None,
    promote_powers: bool = True,
    pin_memory: bool = False,
) -> tuple[dict[str, Any], PackedMeta | None]:
    """Collate GlobalFrames on CPU, apply per-frame legal masks, and optionally precompute PackedMeta."""
    samples = [f.sample for f in frames]
    batch = tok.collate(samples, pin_memory=pin_memory)
    mask = batch["act_mask"]
    mask_np = mask.numpy()
    for row, frame in enumerate(frames):
        legal = frame.legal
        mask_np[row, : len(legal)] &= legal
    meta: PackedMeta | None = None
    if use_packed:
        T = int(batch["tok_mask"].shape[1])
        A = int(mask.shape[1])
        meta = precompute_packed_meta(
            samples,
            T,
            A,
            g_in_combat_slot=g_in_combat_slot,
            promote_powers=promote_powers,
            pin_memory=pin_memory,
            # Training needs the original parameter participation for AdamW.
            act_mask_np=mask_np if torch.is_inference_mode_enabled() else None,
            batch_cpu=batch if torch.is_inference_mode_enabled() else None,
        )
    return batch, meta


def move_batch_to_device(
    batch: dict[str, Any],
    meta: PackedMeta | None,
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> tuple[dict[str, Any], PackedMeta | None]:
    batch_dev = {
        k: (v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v) for k, v in batch.items()
    }
    meta_dev = meta.to(device, non_blocking=non_blocking) if meta is not None else None
    return batch_dev, meta_dev


class GlobalPolicy:
    def __init__(
        self,
        device: str,
        ckpt: Path | None = None,
        bf16: bool = False,
        *,
        use_packed: bool = False,
        compile_mode: str = "off",
        team_features: bool = False,
    ):
        if compile_mode not in ("off", "default", "reduce-overhead"):
            raise ValueError(f"compile_mode must be off, default or reduce-overhead, got {compile_mode}")
        self.device = torch.device(device)
        self.bf16 = bool(bf16)
        self.use_packed = bool(use_packed)
        self.compile_mode = compile_mode
        self.vocab = Vocab.load(default_vocab_path().parent / "vocab.json")
        state: dict[str, Any] | None = None
        ckpt_team_features = False
        if ckpt is not None:
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            if (
                not isinstance(state, dict)
                or state.get("format") != FORMAT
                or state.get("vocab_hash") != int(self.vocab.hash)
            ):
                raise ValueError("expected a global B2 checkpoint with matching vocabulary")
            sd = state.get("state_dict")
            if not isinstance(sd, dict):
                raise ValueError("checkpoint missing state_dict")
            has_tf_keys = any(k.startswith(TEAM_FEATURES_PREFIX) for k in sd)
            flag = state.get("team_features")
            if flag is False and has_tf_keys:
                raise ValueError(
                    "inconsistent checkpoint: team_features=False but state_dict has team_features.* keys"
                )
            if flag is True and not has_tf_keys:
                raise ValueError(
                    "inconsistent checkpoint: team_features=True but state_dict lacks team_features.* keys"
                )
            ckpt_team_features = bool(flag) or has_tf_keys

        if state is not None:
            from spire.tokenize import Tokenizer, TokenizerConfig
            from spire.train import build
            from spire.vocab import Catalog

            from spire_coop.models.solo_student import (
                SpireToE2EStudent,
                StudentConfig,
                make_student_tokenizer_config,
            )

            tok_cfg = (
                build(TokenizerConfig, state["tokenizer_config"])
                if "tokenizer_config" in state
                else make_student_tokenizer_config()
            )
            self.tok = Tokenizer(self.vocab, tok_cfg)
            catalog = Catalog.load(default_vocab_path().with_name("catalog.json"), self.vocab)
            cfg = (
                StudentConfig.from_dict(state["student_config"])
                if "student_config" in state
                else StudentConfig()
            )
            self.net = SpireToE2EStudent(self.tok.layout, catalog, cfg)
        else:
            pol = BatchedStudentPolicy(
                B2,
                default_vocab_path().parent,
                device=device,
                bf16=bf16,
                use_packed=False,
                allow_compat_vocab=True,
                enable_wait=False,
                use_cycle_ban=True,
            )
            self.net, self.tok = pol.net, pol.tok

        self.team_features: bool = bool(team_features) or ckpt_team_features
        if self.team_features:
            attach_team_features(self.net, self.tok.layout)

        if state is not None:
            sd = state["state_dict"]
            if "boss_features.weight" in sd:
                from spire_coop.models.boss_features import attach_boss_features

                raw_catalog = json.loads(default_vocab_path().with_name("catalog.json").read_text())
                attach_boss_features(self.net, self.tok, raw_catalog)
            if self.team_features and not ckpt_team_features:
                # Upgrading a legacy checkpoint (no team_features.*) to team_features=True:
                # require strict match on every base key while keeping team_features.* zero-initialized.
                res = self.net.load_state_dict(sd, strict=False)
                bad_missing = [k for k in res.missing_keys if not k.startswith(TEAM_FEATURES_PREFIX)]
                if bad_missing or res.unexpected_keys:
                    raise RuntimeError(
                        f"legacy checkpoint incompatible with team_features=True "
                        f"(missing={bad_missing[:8]}, unexpected={res.unexpected_keys[:8]})"
                    )
            else:
                self.net.load_state_dict(sd, strict=True)
        self.net.to(self.device).eval()
        self._staging: _PinnedHostStaging | None = (
            _PinnedHostStaging(self.device) if self.device.type == "cuda" else None
        )
        self._compiled_dense: Any = None
        self._compiled_packed: Any = None
        if self.compile_mode != "off":
            self._init_compile(self.compile_mode)
        self.infer_s = 0.0
        self.n_forwards = self.n_batches = 0

    def export_checkpoint(
        self,
        *,
        step: int = 0,
        bf16: bool = True,
        val: Any = None,
    ) -> dict[str, Any]:
        """Serialize policy weights in `team_global_b2/1` format (includes top-level `team_features=True` when enabled)."""
        sd = {}
        for k, v in self.net.state_dict().items():
            t = v.detach().cpu()
            if bf16 and t.is_floating_point():
                t = t.to(torch.bfloat16)
            sd[k] = t.clone()
        payload: dict[str, Any] = {
            "format": FORMAT,
            "dtype": "bfloat16" if bf16 else "float32",
            "state_dict": sd,
            "tokenizer_config": dataclasses.asdict(self.tok.config),
            "student_config": self.net.cfg.to_dict(),
            "step": int(step),
            "vocab_hash": int(self.vocab.hash),
            "val": val,
        }
        if self.team_features:
            payload["team_features"] = True
        return payload

    def _init_compile(self, mode: str) -> None:
        # Opt-in torch.compile wrapper; keeps self.net unwrapped so state_dict() keys remain clean.
        def _dense_fn(batch: dict[str, Any]) -> torch.Tensor:
            return self.net.policy(batch, bf16=self.bf16)

        def _packed_fn(batch: dict[str, Any], meta: PackedMeta | None) -> torch.Tensor:
            logits, _, _ = forward_student_packed(
                self.net,
                batch,
                meta=meta,
                bf16=self.bf16,
                apply_cycle_ban=False,
                varlen_mode="auto",
                split_heads_by_combat=True,
                return_logp=False,
            )
            return logits

        kwargs: dict[str, Any] = {"dynamic": True}
        if mode != "default":
            kwargs["mode"] = mode
        self._compiled_dense = torch.compile(_dense_fn, **kwargs)
        self._compiled_packed = torch.compile(_packed_fn, **kwargs)

    @property
    def promote_powers(self) -> bool:
        return bool(getattr(self.net.cfg, "promote_powers", True))

    @property
    def g_in_combat_slot(self) -> int | None:
        return getattr(self.net, "_g_in_combat", None)

    def begin_episode(self, n_seats: int):
        self.menu_bans = new_cycle_bans(self.vocab, n_seats)

    def encode(self, raw: Frame, actor: int | None = None) -> GlobalFrame:
        frame = strip_frame_trailers(
            raw,
            keep_structured_refs=self.tok.config.structured_obs,
            keep_public_inputs_v2=self.tok.config.public_inputs_v2,
        )
        sample = self.tok.encode(frame)
        owners = frame.actions[:, int(ActionCol.SEAT)]
        if actor is None:
            if not int(frame.gvals[int(G.IN_COMBAT)]):
                raise ValueError("global battle input requires combat")
            # CycleBan's potion heuristic indexes a single acting seat. Open combat has ACTING_SEAT=-1.
            forced = int(frame.gvals[int(G.ACTING_SEAT)])
            if forced >= 0:
                legal = owners == forced
            elif int(frame.kind) == int(Kind.COMBAT):
                legal = np.isin(owners, active_combat_seats(frame, int(frame.gvals[int(G.N_SEATS)])))
            else:
                legal = owners == owners[0]
        else:
            legal = owners == actor
            cb = self.menu_bans[actor]
            cb.observe(frame, sample)
            if cb.active_bans:
                allowed = legal.copy()
                allowed[list(cb.active_bans)] = False
                if allowed.any():
                    legal = allowed
                else:
                    cb.clear()
        if not legal.any() or sample.n_actions != len(legal):
            raise ValueError("empty or misaligned global action table")
        return GlobalFrame(sample, legal)

    def collate(
        self,
        frames: Sequence[GlobalFrame],
        *,
        use_packed: bool | None = None,
        pin_memory: bool = False,
    ) -> tuple[dict[str, Any], PackedMeta | None]:
        packed = self.use_packed if use_packed is None else bool(use_packed)
        batch, meta = collate_global_batch(
            self.tok,
            frames,
            use_packed=packed,
            g_in_combat_slot=self.g_in_combat_slot,
            promote_powers=self.promote_powers,
            pin_memory=pin_memory,
        )

        if hasattr(self.net, "boss_features") and not torch.is_grad_enabled():
            from spire_coop.models.boss_features import has_mechanic

            batch["no_boss_features"] = not has_mechanic(batch, self.net.boss_features)
        return batch, meta

    def _transfer_for_inference(
        self,
        batch: dict[str, Any],
        meta: PackedMeta | None,
    ) -> tuple[dict[str, Any], PackedMeta | None]:
        if self.device.type == "cpu":
            return batch, meta
        if self._staging is not None:
            return self._staging.transfer(batch, meta, infer_only=True)
        return move_batch_to_device(batch, meta, self.device, non_blocking=False)

    def logits_from_batch(
        self,
        batch: dict[str, Any],
        meta: PackedMeta | None = None,
        *,
        use_packed: bool | None = None,
    ) -> torch.Tensor:
        packed = self.use_packed if use_packed is None else bool(use_packed)
        if packed:
            if self._compiled_packed is not None:
                return self._compiled_packed(batch, meta)
            logits, _, _ = forward_student_packed(
                self.net,
                batch,
                meta=meta,
                bf16=self.bf16,
                apply_cycle_ban=False,
                varlen_mode="auto",
                split_heads_by_combat=True,
                return_logp=False,
            )
            return logits
        if self._compiled_dense is not None:
            return self._compiled_dense(batch)
        return self.net.policy(batch, bf16=self.bf16)

    def logits(
        self,
        frames: Sequence[GlobalFrame],
        *,
        use_packed: bool | None = None,
    ) -> torch.Tensor:
        batch, meta = self.collate(frames, use_packed=use_packed, pin_memory=False)
        batch, meta = self._transfer_for_inference(batch, meta)
        return self.logits_from_batch(batch, meta, use_packed=use_packed)

    @torch.inference_mode()
    def rank(self, frames: Sequence[GlobalFrame]) -> np.ndarray:
        start = time.perf_counter()
        batch, meta = self.collate(frames, use_packed=self.use_packed, pin_memory=False)
        batch, meta = self._transfer_for_inference(batch, meta)
        if self.use_packed and self._compiled_packed is None:
            _, logp_t, _ = forward_student_packed(
                self.net,
                batch,
                meta=meta,
                bf16=self.bf16,
                apply_cycle_ban=False,
                varlen_mode="auto",
                split_heads_by_combat=True,
                return_logp=True,
            )
            logp = logp_t.cpu().numpy()
        else:
            logp = self.logits_from_batch(batch, meta, use_packed=self.use_packed).log_softmax(-1).cpu().numpy()
        self.infer_s += time.perf_counter() - start
        self.n_forwards += len(frames)
        self.n_batches += 1
        return logp

    @torch.inference_mode()
    def decide(self, raw: Frame, default: int) -> tuple[int, int, np.ndarray]:
        free = bool(raw.gvals[int(G.IN_COMBAT)]) and int(raw.kind) == int(Kind.COMBAT)
        frame = self.encode(raw, None if free else default)
        probs = np.exp(self.rank([frame])[0, : raw.n_actions])
        host = int(probs.argmax())
        if not free:
            if self.menu_bans[default].observed is not None:
                self.menu_bans[default].record(raw, host)
        return int(raw.actions[host, int(ActionCol.SEAT)]), host, probs
