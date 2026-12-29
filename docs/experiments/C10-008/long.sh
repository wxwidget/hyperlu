#!/usr/bin/env bash
set -euo pipefail
B=$1
K=$2
E=docs/experiments/C10-008
python3 "$E/worker.py" "$B"
for v in full local; do
    cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks \
       "$B/$v-worker.c" "$B/hyperlu_analyze.c" "$B/lib/libhyperlu.a" -o "$B/$v-worker" -ldl -lm -pthread
done
python3 benchmarks/solver_workflow.py --driver "$B/local-worker" --reference-driver "$B/full-worker" \
    --cktso-lib "$K" --lists "$B/mf.list" --threads 1 --trials 1 --updates 20 --update-mode refactor --out "$B/long"
