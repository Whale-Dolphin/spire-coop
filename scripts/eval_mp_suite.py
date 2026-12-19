#!/usr/bin/env python3
"""Thin CLI entrypoint for the G4 one-click resumable Run 4 evaluation suite launcher."""
from __future__ import annotations

from pathlib import Path
import sys

_INFRA_G4 = Path(__file__).resolve().parents[1] / "infra" / "g4"
if str(_INFRA_G4) not in sys.path:
    sys.path.insert(0, str(_INFRA_G4))

from mp_run4_eval import main  # type: ignore[import-not-found]

if __name__ == "__main__":
    raise SystemExit(main())
