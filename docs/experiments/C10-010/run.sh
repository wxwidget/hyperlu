#!/usr/bin/env bash
set -euo pipefail
B=$(realpath -m "$1")
D=$(realpath "$2")
K=$(realpath "$3")
E=docs/experiments/C10-010
bash docs/experiments/C10-003/build.sh "$B"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$D" >"$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
python3 "$E/paired.py" "$B" "$B"
taskset -c "${CPU:-0}" "$B/paired" "$B/mf.list" 8 64 >"$B/paired.csv"
bash "$E/workflow.sh" "$B" "$B" "$K"
python3 "$E/replay.py" "$B"
