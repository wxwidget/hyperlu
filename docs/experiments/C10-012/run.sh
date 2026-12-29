#!/usr/bin/env bash
# Linux/GCC. Run at this experiment's revision.
set -euo pipefail
B=$(realpath -m "${1:?new output directory}")
D=$(realpath "${2:?dev.list}")
K=$(realpath "${3:?licensed CKTSO library}")
E=docs/experiments/C10-012
bash docs/experiments/C10-003/build.sh "$B"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$D" >"$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks -Itests \
    "$E/paired.c" "$B/hyperlu_analyze.c" "$B/lib/libhyperlu.a" -lm -pthread -o "$B/paired"
taskset -c "${CPU:-0}" "$B/paired" "$B/mf.list" 16 64 >"$B/paired.csv"
bash "$E/workflow.sh" "$B" "$B" "$K"
bash "$E/long.sh" "$B" "$K"
python3 "$E/replay.py" "$B"
