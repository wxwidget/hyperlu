#!/usr/bin/env bash
# Linux, GCC and GNU binutils. Start from the experiment revision.
set -euo pipefail
B=$(realpath -m "${1:?output directory}")
D=$(realpath "${2:?dev.list}")
R="${3:-$B/lib}"
mkdir -p "$(dirname "$B")"
mkdir "$B"
if [[ $# -lt 3 ]]; then bash docs/experiments/C10-003/build.sh "$R"; fi
git show 3f69ab8:hyperlu_mf_real.c > "$B/old.c"
cp hyperlu_mf_real.c "$B/fused.c"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$D" > "$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
for v in old fused; do
    cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks \
        benchmarks/bench_solver_workflow.c "$R/hyperlu_analyze.c" "$B/$v.c" \
        "$R/lib/libhyperlu.a" -o "$B/$v" -ldl -lm -pthread
done
python3 docs/experiments/C10-006/paired.py "$B" "$R"
workflow() {
    python3 benchmarks/solver_workflow.py --driver "$B/fused" --lists "$B/mf.list" --update-mode refactor "$@"
}
workflow --reference-driver "$B/old" --threads 1 --trials 3 --updates 4 --out "$B/pair"
workflow --threads 2 4 --trials 1 --updates 1 --out "$B/parallel"
python3 docs/experiments/C10-007/traffic.py "$B" "$R"
python3 docs/experiments/C10-007/replay.py "$B"
