#!/usr/bin/env bash
set -eu
root="$HOME/Library/Application Support/SpireCoop"
if ! "$root/runtime/bin/python3" -B "$root/app/bundle_setup.py" --diagnose; then
    echo "Installation incomplete. Close the game and rerun Install-SpireCoop.command from the unzipped package."
    exit 1
fi
echo "Report: $root/diagnostics.txt"
