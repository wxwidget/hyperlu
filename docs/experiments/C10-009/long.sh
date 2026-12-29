#!/usr/bin/env bash
set -euo pipefail
B=$1
R=$2
K=$3
E=docs/experiments/C10-009
python3 "$E/worker.py" "$B/worker.c"
for cap in 0 64; do
    cc -O3 -mfma -mavx2 -DCACHE_MIB=$cap -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST \
       -I. -Iinclude -Ibenchmarks "$B/worker.c" "$R/hyperlu_analyze.c" hyperlu_mf_real.c \
       "$R/lib/libhyperlu.a" -o "$B/worker-$cap" -ldl -lm -pthread
done
python3 benchmarks/solver_workflow.py --driver "$B/worker-64" --reference-driver "$B/worker-0" \
    --cktso-lib "$K" --lists "$B/mf.list" --threads 1 --trials 1 --updates 12 --update-mode refactor --out "$B/long"
