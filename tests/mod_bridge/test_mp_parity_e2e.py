"""Real-host + real-weights E2E two-path parity test (Path A eval_mp_batched vs Path B TCP mod_bridge).

Requires environment variables:
  SPIRE_COOP_CKPT        -- local path to M1 4M student checkpoint (.pt)
  SPIRE_COOP_VOCAB_DIR   -- local path to SpireHost vocab/ directory
  SPIRE_COOP_HOST_CMD    -- local path to SpireHost launcher script
  SPIRE_COOP_MOPD_MP_DIR -- local path to directory containing eval_mp_batched.py
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


@pytest.mark.real_host
@pytest.mark.real_weights
def test_two_path_e2e_parity_2p_and_4p() -> None:
    ckpt = os.environ.get("SPIRE_COOP_CKPT")
    vocab_dir = os.environ.get("SPIRE_COOP_VOCAB_DIR")
    host_cmd = os.environ.get("SPIRE_COOP_HOST_CMD")
    mopd_mp_dir = os.environ.get("SPIRE_COOP_MOPD_MP_DIR")
    if not (ckpt and vocab_dir and host_cmd and mopd_mp_dir):
        pytest.skip("Set SPIRE_COOP_CKPT, SPIRE_COOP_VOCAB_DIR, SPIRE_COOP_HOST_CMD, SPIRE_COOP_MOPD_MP_DIR to run.")

    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from verify_mod_server_parity import run_two_path_parity

    report = run_two_path_parity(
        ckpt_path=Path(ckpt),
        vocab_dir=Path(vocab_dir),
        host_cmd=host_cmd,
        mopd_mp_dir=Path(mopd_mp_dir),
        episodes_2p=2,
        episodes_4p=2,
        max_host_steps=600,
        max_decisions_per_ep=150,
        device="cpu",
    )
    assert report.total_decisions > 0
    assert len(report.mismatches) == 0, f"Found {len(report.mismatches)} mismatches: {report.mismatches[:5]}"
