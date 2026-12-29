#!/usr/bin/env bash
# Run from repository root with a fresh folder and the C10-003 build.
set -euo pipefail
B=$(realpath -m "${1:?output}")
R=$(realpath "${2:?C10-003 build}")
E=docs/experiments/C10-004
mkdir -p "$B"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$3" >"$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
patch --fuzz=0 -o "$B/hyperlu_mf_real.c" hyperlu_mf_real.c < "$E/merge.patch"
flags=(-O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks)
link=("$R/hyperlu_analyze.c" "$R/lib/libhyperlu.a" -ldl -lm -pthread)
cc "${flags[@]}" benchmarks/bench_solver_workflow.c "${link[0]}" "$B/hyperlu_mf_real.c" "${link[@]:1}" -o "$B/merge"
if [[ ${4:-run} != audit ]]; then
    python3 benchmarks/solver_workflow.py --driver "$B/merge" --reference-driver "$R/short" --lists "$B/mf.list" --threads 1 --trials 3 --updates 4 --update-mode refactor --out "$B/pair"
fi
python3 "$E/audit.py" "$B"
: > "$B/flat.log"
echo matrix,variant,nodes,cb_bytes,padded_upper > "$B/audit.csv"
for variant in exact relaxed; do
    if [[ $variant == exact ]]; then cp hyperlu_mf_real.c "$B/exact.c"; sed 's/"hyperlu_mf_real.c"/"exact.c"/' "$B/audit.c" >"$B/native.c"; else cp "$B/audit.c" "$B/native.c"; fi
    cc "${flags[@]}" "$B/native.c" "${link[@]}" -o "$B/test"
    while read -r line; do
        echo "$line" >"$B/one.list"
        echo -n "${line%% *},$variant," >>"$B/audit.csv"
        "$B/test" hyperlu "$B/one.list" 1 1 1e-6 1e-8 refactor 2>>"$B/audit.csv" >>"$B/flat.log"
    done <"$B/mf.list"
done
