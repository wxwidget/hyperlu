#!/usr/bin/env bash
# From repository root: bash docs/experiments/C10-009/run.sh NEW_DIR DEV_LIST CKTSO_SO
set -euo pipefail
B=$(realpath -m "$1")
D=$(realpath "$2")
K=$(realpath "$3")
E=docs/experiments/C10-009
bash docs/experiments/C10-003/build.sh "$B"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$D" > "$B/mf.list"
test "$(wc -l < "$B/mf.list")" = 6
cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks -Itests \
    "$E/compare.c" "$B/hyperlu_analyze.c" "$B/lib/libhyperlu.a" -o "$B/check" -lm -pthread
taskset -c "${CPU:-0}" "$B/check" "$B/mf.list" 12 64 > "$B/runs.csv"
bash "$E/long.sh" "$B" "$B" "$K"
args=(--driver "$B/worker-64" --reference-driver "$B/worker-0" --lists "$B/mf.list" --trials 1 --update-mode refactor)
python3 benchmarks/solver_workflow.py "${args[@]}" --threads 2 4 --updates 1 --out "$B/parallel"
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py "${args[@]}" --cktso-lib "$K" \
    --threads 1 --updates 24 --out "$B/pinned"
python3 "$E/replay.py" "$B"
