#!/usr/bin/env python3
"""Thin CLI entrypoint for generating & verifying frozen n=1000 multiplayer panels."""
from __future__ import annotations

from spire_coop.evaluation.panels_n1000 import main

if __name__ == "__main__":
    raise SystemExit(main())
