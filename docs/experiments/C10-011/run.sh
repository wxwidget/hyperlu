#!/usr/bin/env bash
# Linux, GCC, taskset. Call from the repository root with a new output directory.
set -euo pipefail
B=$(realpath -m "${1:?new output directory}")
D=$(realpath "${2:?dev.list}")
E=docs/experiments/C10-011
bash docs/experiments/C10-003/build.sh "$B"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$D" >"$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
unset REVERSE
bash "$E/measure.sh" "$B" "$B"
bash "$E/measure.sh" "$B" "$B" -DTEST_CSC csc
REVERSE=1 bash "$E/measure.sh" "$B" "$B" -DTEST_CSC csc2
REVERSE=1 bash "$E/measure.sh" "$B" "$B" '' runs2
python3 "$E/replay.py" "$B"
