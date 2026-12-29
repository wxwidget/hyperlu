#!/usr/bin/env bash
set -euo pipefail
B=$1
K=$2
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/worker-1" \
    --lists "$B/mf.list" --update-mode refactor --trials 1 --threads 1 --updates 100 \
    --timeout 300 --residual 1e-12 --cktso-lib "$K" --out "$B/hundred"
