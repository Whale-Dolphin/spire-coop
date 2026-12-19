"""Optional end-to-end smoke tests against a real C# SpireHost and real local checkpoints.

Skipped automatically unless the user provides local paths via environment variables:
  - ``SPIRE_HOST_CMD``: executable/script launching ``SpireHost --serve``
  - ``SPIRE_VOCAB`` & ``SPIRE_CATALOG`` (or ``SPIRE_ROOT``)
  - ``SPIRE_SOLO_CKPT``: local solo ``SpireToE2EStudent`` checkpoint (for solo smoke)
  - ``SPIRE_MP_CKPT``: local multiplayer ``MultiSeatSpireStudent`` checkpoint (for MP smoke)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from spire.host import HostConfig, HostProcess
from spire.proto import MsgType

from spire_coop.inference import CoopPolicy, PolicyConfig
from spire_coop.multiplayer.env.mp_env import MpEnvConfig, MultiplayerEnv


def _safe_host_env() -> dict[str, str]:
    return {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "DOTNET_PROCESSOR_COUNT": "1",
        "WANDB_MODE": "disabled",
    }


@pytest.mark.real_host
@pytest.mark.real_weights
def test_solo_e2e_real_host_smoke(
    spire_host_cmd: str,
    spire_vocab_dir: Path,
    solo_ckpt_path: Path,
) -> None:
    """Drive 10 real Ascension-10 solo decisions on SpireHost with a real solo student checkpoint."""
    policy = CoopPolicy.from_checkpoint(
        solo_ckpt_path,
        vocab_dir=spire_vocab_dir,
        config=PolicyConfig(device="cpu", comm_enabled=False, enable_wait=False, temperature=0.0),
    )
    ban = policy.new_cycle_ban()
    ironclad_id = int(policy.tokenizer.vocab.id("character", "IRONCLAD"))

    host = HostProcess(
        HostConfig(command=(spire_host_cmd,), env=_safe_host_env(), reset_timeout=60.0, step_timeout=30.0)
    )
    try:
        frame = host.reset(
            seed=990001,
            characters=(ironclad_id,),
            ascension=10,
            flags=15131,
        )
        steps = 0
        while frame.msg_type == MsgType.OBS and steps < 10:
            dec = policy.predict_frame(frame, acting_seat=0, n_seats=1, frame_is_ego=True, cycle_ban=ban)
            assert dec.n_host_actions == int(frame.n_actions)
            assert dec.is_wait is False
            assert 0 <= dec.action_index < dec.n_host_actions
            assert np.isfinite(dec.probs).all()
            assert np.isclose(float(dec.probs.sum()), 1.0, atol=1e-4)
            frame = host.step(dec.action_index)
            steps += 1
        assert steps >= 5, f"Expected at least 5 real SpireHost decisions, got {steps}"
    finally:
        host.close()


@pytest.mark.real_host
@pytest.mark.real_weights
def test_multiplayer_e2e_real_host_smoke(
    spire_host_cmd: str,
    spire_vocab_dir: Path,
    mp_ckpt_path: Path,
) -> None:
    """Drive 12 real 2-seat Ascension-10 cooperative decisions via MultiplayerEnv + CoopPolicy."""
    policy = CoopPolicy.from_checkpoint(
        mp_ckpt_path,
        vocab_dir=spire_vocab_dir,
        config=PolicyConfig(device="cpu", comm_enabled=True, enable_wait=True, temperature=0.0),
    )
    assert policy.is_multiseat is True
    bans = [policy.new_cycle_ban() for _ in range(2)]
    vocab = policy.tokenizer.vocab

    host = HostProcess(
        HostConfig(command=(spire_host_cmd,), env=_safe_host_env(), reset_timeout=60.0, step_timeout=30.0)
    )
    env = MultiplayerEnv(
        host,
        vocab,
        MpEnvConfig(enable_wait=True, comm_enabled=True, reset_flags=15131),
        rng_seed=42,
    )
    try:
        obs, _term = env.reset(
            seed=990002,
            characters=("IRONCLAD", "SILENT"),
            ascension=10,
            comm_enabled=True,
        )
        steps = 0
        while obs is not None and steps < 12:
            dec = policy.predict_observation(obs, cycle_ban=bans[obs.seat])
            assert np.isfinite(dec.probs).all()
            assert np.isclose(float(dec.probs.sum()), 1.0, atol=1e-4)
            assert len(dec.top_k) >= 1
            obs, done, _step_info = env.step(dec.action_index)
            steps += 1
            if done:
                break
        assert steps >= 6, f"Expected at least 6 real 2-seat decisions, got {steps}"
    finally:
        host.close()
