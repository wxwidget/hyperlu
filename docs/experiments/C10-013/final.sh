#!/usr/bin/env bash
set -euo pipefail
B=$1
D=$2
cc -O3 -mfma -mavx2 -DFAST=1 -I. -Iinclude -Ibenchmarks "$B/driver.c" \
    "$B/lib/libhyperlu.a" -lm -pthread -ldl -o "$B/final"
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/final" \
    --lists "$D/dev.list" "$D/heldout.list" "$D/blind.list" --threads 1 --trials 1 \
    --updates "${UPDATES:-10}" --update-mode refactor --residual 1e-12 --timeout 180 --out "$B/direct"
