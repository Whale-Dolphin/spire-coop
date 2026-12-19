#!/usr/bin/env python3
"""Thin CLI entrypoint for Solo Online MOPD Distillation (`spire_coop.solo.distill.trainer`)."""
from __future__ import annotations

import sys
from spire_coop.solo.distill.trainer import main

if __name__ == "__main__":
    raise SystemExit(main())
