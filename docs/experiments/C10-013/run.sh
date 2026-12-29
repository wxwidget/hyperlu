#!/usr/bin/env bash
set -euo pipefail
B=$(realpath -m "${1:?new output directory}")
D=$(realpath "${2:?directory with dev.list, heldout.list, blind.list}")
K=$(realpath "${3:?licensed CKTSO library}")
E=docs/experiments/C10-013
mkdir "$B"
make -j3 BUILD="$B/lib" "$B/lib/libhyperlu.a"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$D/dev.list" >"$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
bash "$E/full.sh" "$B" "$D" "$K"
bash "$E/final.sh" "$B" "$D"
bash "$E/recover.sh" "$B" "$D"
bash "$E/guard.sh" "$B" "$D"
bash "$E/devices.sh" "$B"
python3 "$E/replay.py" "$B"
python3 "$E/table.py" "$B" >"$B/results.md"
