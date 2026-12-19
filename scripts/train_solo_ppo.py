#!/usr/bin/env python3
"""Thin CLI entrypoint for Solo PPO (SpireNet v2.0 recipe, `spire_coop.solo.rl.trainer`)."""
from __future__ import annotations

from spire_coop.solo.rl.trainer import main

if __name__ == "__main__":
    raise SystemExit(main())
