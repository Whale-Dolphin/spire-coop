"""Policy inference backends for the local STS2 multiplayer AI mod server.

License note:
  Policy checkpoints distilled from SpireNet carry no redistribution license and must
  ONLY be loaded from a user-local path outside this repository / mod package.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from spire_coop.mod_bridge.device import (
    InferenceDevice,
    apply_torch_runtime,
    place_trunk_on_device,
    set_model_amp_dtype,
)
from spire_coop.mod_bridge.perspective import inspect_spob
from spire_coop.mod_bridge.wait_logic import mask_and_softmax


@dataclass(frozen=True)
class PolicyOutput:
    is_wait: bool
    action_index: int
    action_prob: float
    wait_prob: float
    probs: list[float]
    value: float | None
    top_k: list[dict[str, Any]]
    comm_used: bool = False
    # Optional backend-specific reply fields (e.g. Global B2 `wait_for` / `team_best`), merged into
    # DECISION_REPLY; old mods ignore unknown JSON keys.
    extras: dict[str, Any] | None = None


class PolicyBackend(Protocol):
    model_format: str
    supports_wait: bool
    supports_comm: bool
    device: str

    def reset_episode(self) -> None: ...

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
    ) -> PolicyOutput: ...


def _build_top_k(
    probs: list[float],
    n_actions: int,
    allow_wait: bool,
    k: int = 5,
    logits: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    # Masked (illegal) actions carry a -inf logit; they are not candidates, and
    # json.dumps would emit the non-JSON token -Infinity that the mod cannot parse.
    candidates = [
        i for i in range(len(probs))
        if logits is None or i >= len(logits) or math.isfinite(float(logits[i]))
    ]
    ranked = sorted(candidates, key=lambda i: probs[i], reverse=True)[:k]
    out: list[dict[str, Any]] = []
    for idx in ranked:
        is_wait = allow_wait and idx == n_actions
        entry: dict[str, Any] = {
            "is_wait": is_wait,
            "action_index": -1 if is_wait else idx,
            "prob": round(float(probs[idx]), 6),
        }
        if logits is not None and idx < len(logits):
            entry["logit"] = round(float(logits[idx]), 6)
        out.append(entry)
    return out


build_top_k = _build_top_k


class DummyPolicyBackend:
    """Game-free, torch-free deterministic backend for offline protocol/WAIT/perspective tests."""

    def __init__(
        self,
        *,
        wait_logit_bias: float = -10.0,
        preferred_action_index: int = 0,
        temperature: float = 1.0,
    ) -> None:
        self.model_format = "dummy_test/1"
        self.supports_wait = True
        self.supports_comm = True
        self.device = "cpu"
        self._wait_logit_bias = wait_logit_bias
        self._preferred_action_index = preferred_action_index
        self._temperature = temperature
        self.episode_resets = 0

    def reset_episode(self) -> None:
        self.episode_resets += 1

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
    ) -> PolicyOutput:
        summary = inspect_spob(spob)
        n = summary.n_actions
        logits = [0.0] * n
        pref = min(max(0, self._preferred_action_index), n - 1)
        logits[pref] = 1.5
        probs, is_wait, act_idx, wait_prob = mask_and_softmax(
            logits,
            self._wait_logit_bias if allow_wait else None,
            allow_wait=allow_wait,
            temperature=self._temperature,
        )
        act_prob = wait_prob if is_wait else probs[act_idx]
        all_logits = logits + ([self._wait_logit_bias] if allow_wait else [])
        eff_comm = bool(comm_mode) and self.supports_comm and (summary.n_seats > 1)
        return PolicyOutput(
            is_wait=is_wait,
            action_index=act_idx,
            action_prob=act_prob,
            wait_prob=wait_prob,
            probs=probs,
            value=0.5,
            top_k=_build_top_k(probs, n, allow_wait, logits=all_logits),
            comm_used=eff_comm,
        )


class CoopPolicyBackend:
    """Production multiplayer backend wrapping `spire_coop.inference.CoopPolicy`.

    Supports 1-4 seats, ego-frame rotation (including `MEND` `OptionCol.KEY_ID` target rotation),
    per-seat `CycleBan`, greedy inference (`temperature=0.0`), `enable_wait=False` default (with
    switch), and `comm_on` with automatic fallback to `comm_off`.
    """

    def __init__(
        self,
        policy: Any,
        *,
        enable_wait: bool = False,
        comm_enabled: bool = True,
        use_cycle_ban: bool = True,
        top_k: int = 5,
    ) -> None:
        self._policy = policy
        self._use_cycle_ban = bool(use_cycle_ban)
        self._top_k = max(1, int(top_k))
        self._cycle_bans: dict[int, Any] = {}

        self.model_format = str(getattr(policy, "ckpt_format", "mp_spire_student/1"))
        self.device = str(getattr(policy, "device", "cpu"))
        self.dtype = "bf16" if bool(getattr(policy, "use_bf16", False)) else "fp32"
        self.vocab_hash = int(getattr(policy, "vocab_hash", 0))
        self.catalog_hash = int(getattr(policy, "catalog_hash", 0))
        self.is_multiseat = bool(getattr(policy, "is_multiseat", False))
        self.supports_wait = bool(
            enable_wait
            and self.is_multiseat
            and getattr(getattr(policy.model, "mp_cfg", None), "use_wait_action", False)
        )
        self.supports_comm = bool(comm_enabled and self.is_multiseat)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        vocab_dir: str | Path,
        *,
        device: str = "cpu",
        temperature: float = 0.0,
        enable_wait: bool = False,
        wait_logit_bias: float | None = None,
        comm_enabled: bool = True,
        use_cycle_ban: bool = True,
        top_k: int = 5,
        use_bf16: bool | None = None,
        allow_compat_vocab: bool = False,
        inference_device: InferenceDevice | None = None,
    ) -> CoopPolicyBackend:
        import torch
        from spire_coop.inference.policy import CoopPolicy, PolicyConfig

        ckpt = Path(checkpoint_path).expanduser()
        vdir = Path(vocab_dir).expanduser()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        if not (vdir / "vocab.json").is_file():
            raise FileNotFoundError(f"vocab.json not found in {vdir}")

        if inference_device is not None:
            # Resolved by the server (--device/--dtype/--cpu-threads); overrides device/use_bf16.
            apply_torch_runtime(inference_device)
            device = inference_device.torch_device
            use_bf16 = inference_device.autocast_enabled
        elif str(device) == "cpu":
            torch.set_num_threads(1)

        cfg = PolicyConfig(
            device=str(device),
            comm_enabled=bool(comm_enabled),
            enable_wait=bool(enable_wait),
            temperature=float(temperature),
            use_cycle_ban=bool(use_cycle_ban),
            wait_logit_bias_override=wait_logit_bias,
            top_k=int(top_k),
            use_bf16=use_bf16,
            allow_compat_vocab=bool(allow_compat_vocab),
        )
        policy = CoopPolicy.from_checkpoint(ckpt, vocab_dir=vdir, config=cfg)
        if inference_device is not None:
            place_trunk_on_device(policy.model, inference_device)
        if inference_device is not None and inference_device.autocast_enabled:
            set_model_amp_dtype(policy.model, inference_device.dtype)
        backend = cls(
            policy,
            enable_wait=bool(enable_wait),
            comm_enabled=bool(comm_enabled),
            use_cycle_ban=bool(use_cycle_ban),
            top_k=int(top_k),
        )
        if inference_device is not None:
            backend.device = inference_device.device
            backend.dtype = inference_device.dtype
        return backend

    def reset_episode(self) -> None:
        self._cycle_bans.clear()

    def _get_cycle_ban(self, seat: int) -> Any | None:
        if not self._use_cycle_ban:
            return None
        ban = self._cycle_bans.get(seat)
        if ban is None:
            ban = self._policy.new_cycle_ban()
            self._cycle_bans[seat] = ban
        return ban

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
    ) -> PolicyOutput:
        from spire.proto import parse_frame
        from spire.schema import G
        from spire_coop.mod_bridge.comm_bridge import wire_comm_to_comm_options

        frame = parse_frame(spob)
        n_seats = max(1, int(frame.gvals[G.N_SEATS]))
        n_actions = int(frame.n_actions)
        if n_actions <= 0:
            raise ValueError("SPOB frame contains 0 legal actions.")

        eff_comm = bool(comm_mode) and self.supports_comm and (n_seats > 1)
        comm_opts = (
            wire_comm_to_comm_options(
                teammate_comm,
                acting_seat=seat,
                n_seats=n_seats,
                vocab=getattr(self._policy.tokenizer, "vocab", None),
            )
            if eff_comm
            else []
        )

        eff_wait_legal = bool(allow_wait) and self.supports_wait and (n_seats > 1)
        # Advisor queries are read-only and must be idempotent without mutating or
        # contaminating any per-seat partner CycleBan state (still keeping static
        # mask_dominated_potion_discard via a fresh one-shot CycleBan).
        if mode == "advisor":
            cycle_ban = self._policy.new_cycle_ban() if self._use_cycle_ban else None
        else:
            cycle_ban = self._get_cycle_ban(seat)

        decision = self._policy.predict_frame(
            frame,
            acting_seat=seat,
            n_seats=n_seats,
            frame_is_ego=bool(frame_is_ego),
            comm_enabled=eff_comm,
            enable_wait=self.supports_wait,
            wait_legal=eff_wait_legal,
            waiting_rel_seats=tuple(bool(x) for x in waiting_rel_seats),
            wait_streak=int(wait_streak),
            max_wait_streak=int(max_wait_streak),
            comm_options=comm_opts,
            cycle_ban=cycle_ban,
        )

        # Remap probs and logits from canonicalized ego-action order back to the caller's input
        # SPOB Table.ACTIONS order (critical when seat > 0 re-orders MEND actions after AUX rotation).
        ego_to_raw = decision.legal_host_actions or tuple(range(decision.n_host_actions))
        raw_probs = [0.0] * n_actions
        raw_logits = [float("-inf")] * n_actions
        for ego_i, raw_i in enumerate(ego_to_raw):
            if 0 <= raw_i < n_actions and ego_i < len(decision.probs):
                raw_probs[raw_i] = float(decision.probs[ego_i])
                raw_logits[raw_i] = float(decision.logits[ego_i])

        if allow_wait:
            if decision.wait_legal and len(decision.probs) > decision.n_host_actions:
                wait_prob = float(decision.probs[decision.n_host_actions])
                wait_logit = float(decision.logits[decision.n_host_actions])
            else:
                wait_prob = 0.0
                wait_logit = float("-inf")
            raw_probs.append(wait_prob)
            raw_logits.append(wait_logit)
        else:
            wait_prob = 0.0

        if decision.is_wait and allow_wait:
            act_idx = -1
            act_prob = wait_prob
            is_wait = True
        else:
            act_idx = int(decision.host_action_index) if decision.host_action_index is not None else 0
            act_idx = max(0, min(n_actions - 1, act_idx))
            act_prob = float(raw_probs[act_idx])
            is_wait = False

        top_k = _build_top_k(raw_probs, n_actions, allow_wait, k=self._top_k, logits=raw_logits)
        return PolicyOutput(
            is_wait=is_wait,
            action_index=act_idx,
            action_prob=act_prob,
            wait_prob=wait_prob,
            probs=raw_probs,
            value=None,
            top_k=top_k,
            comm_used=eff_comm,
        )


def load_policy_backend(
    checkpoint_path: str | Path,
    vocab_dir: str | Path,
    *,
    inference_device: InferenceDevice,
    temperature: float = 0.0,
    enable_wait: bool = False,
    wait_logit_bias: float | None = None,
    comm_enabled: bool = True,
    use_cycle_ban: bool = True,
    top_k: int = 5,
    allow_compat_vocab: bool = False,
    base_b2_ckpt: str | Path | None = None,
    global_wait: bool = True,
) -> PolicyBackend:
    """Builds the backend matching the checkpoint's `format` field.

    - `team_global_b2/1` -> `GlobalB2PolicyBackend` (`global_wait` controls team-order WAIT on global frames)
    - anything else (`mp_spire_student/1`, M2, solo student) -> `CoopPolicyBackend`, unchanged.
    """
    from spire_coop.mod_bridge.global_backend import (
        GLOBAL_B2_FORMAT,
        GlobalB2PolicyBackend,
        peek_checkpoint_format,
    )

    ckpt = Path(checkpoint_path).expanduser()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    fmt, state = peek_checkpoint_format(ckpt)
    if fmt == GLOBAL_B2_FORMAT:
        return GlobalB2PolicyBackend.from_checkpoint(
            ckpt,
            vocab_dir,
            device=inference_device,
            base_b2_ckpt=base_b2_ckpt,
            allow_compat_vocab=allow_compat_vocab,
            use_cycle_ban=use_cycle_ban,
            enable_wait=global_wait,
            top_k=top_k,
            temperature=temperature,
            state=state,
        )
    return CoopPolicyBackend.from_checkpoint(
        ckpt,
        vocab_dir,
        temperature=temperature,
        enable_wait=enable_wait,
        wait_logit_bias=wait_logit_bias,
        comm_enabled=comm_enabled,
        use_cycle_ban=use_cycle_ban,
        top_k=top_k,
        allow_compat_vocab=allow_compat_vocab,
        inference_device=inference_device,
    )
