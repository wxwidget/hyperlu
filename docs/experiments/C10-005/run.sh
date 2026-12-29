#!/usr/bin/env bash
# Run from the repository root. R is the C10-003 driver built at 614c843.
set -euo pipefail
B=$(realpath -m "${1:?output}")
R=$(realpath "${2:?baseline folder}")
E=docs/experiments/C10-005
mkdir -p "$B"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$3" >"$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
flags=(-O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks)
lib="$R/lib/libhyperlu.a"
if [[ ${4:-all} != audit ]]; then
    cc "${flags[@]}" benchmarks/bench_solver_workflow.c "$R/hyperlu_analyze.c" hyperlu_mf_real.c "$lib" -o "$B/plan" -ldl -lm -pthread
    python3 benchmarks/solver_workflow.py --driver "$B/plan" --reference-driver "$R/short" --lists "$B/mf.list" --threads 1 --trials 3 --updates 4 --update-mode refactor --out "$B/pair"
fi
python3 "$E/probe.py" "$B/probe.c"
cc "${flags[@]}" "$B/probe.c" "$R/hyperlu_analyze.c" "$lib" -o "$B/probe" -ldl -lm -pthread
echo matrix,old_stack,new_stack,copy_removed >"$B/storage.csv"
while read -r line; do
    echo "$line" >"$B/one.list"
    "$B/probe" hyperlu "$B/one.list" 1 0 1e-6 1e-8 refactor 2>>"$B/storage.csv"
done < "$B/mf.list"
python3 benchmarks/solver_workflow.py --driver "$B/plan" --lists "$B/mf.list" --threads 2 4 --updates 1 --trials 1 --update-mode refactor --out "$B/parallel"
