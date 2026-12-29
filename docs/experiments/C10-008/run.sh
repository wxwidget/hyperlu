#!/usr/bin/env bash
# Run from the experiment revision. Linux, GCC, taskset, licensed CKTSO.
set -euo pipefail
B=$(realpath -m "${1:?new output folder}")
D=$(realpath "${2:?dev.list}")
K=$(realpath "${3:?CKTSO shared library}")
E=docs/experiments/C10-008
bash docs/experiments/C10-003/build.sh "$B"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$D" >"$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks -Itests \
    "$E/local.c" "$B/hyperlu_analyze.c" "$B/lib/libhyperlu.a" -o "$B/local" -lm -pthread
taskset -c "${CPU:-0}" "$B/local" "$B/mf.list" "${4:-6}" >"$B/runs.csv"
bash "$E/long.sh" "$B" "$K"
python3 "$E/replay.py" "$B/runs.csv"
