#!/usr/bin/env bash
# Use the installed package so this also works outside a source checkout.
# Example: bash radar/scripts/3_run_radar.sh demo --out demo.json
set -euo pipefail
exec python -m radar "$@"
