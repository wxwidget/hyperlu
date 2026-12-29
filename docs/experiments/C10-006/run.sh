#!/usr/bin/env bash
# Linux x86-64, GNU binutils, GCC. Run at the experiment revision.
set -euo pipefail
B=$(realpath -m "${1:?new output directory}")
D=$(realpath "${2:?dev.list}")
K=$(realpath "${3:?licensed CKTSO shared library}")
E=docs/experiments/C10-006
mkdir -p "$(dirname "$B")"
mkdir "$B"
R="$B/lib"
bash docs/experiments/C10-003/build.sh "$R"
git show d199124:hyperlu_mf_real.c >"$B/old.c"
cp hyperlu_mf_real.c "$B/fused.c"
grep -E '^(nasasrb|G2_circuit|wang4|torso2|bcsstk18|wathen100) ' "$D" >"$B/mf.list"
test "$(wc -l <"$B/mf.list")" -eq 6
for v in old fused; do
    cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks \
        benchmarks/bench_solver_workflow.c "$R/hyperlu_analyze.c" "$B/$v.c" \
        "$R/lib/libhyperlu.a" -o "$B/$v" -ldl -lm -pthread
done
python3 "$E/profile.py" "$B" "$R" "$B/old.c"
workflow() {
    python3 benchmarks/solver_workflow.py --driver "$B/fused" --update-mode refactor "$@"
}
workflow --reference-driver "$B/old" --lists "$B/mf.list" --threads 1 --trials 3 --updates 4 --out "$B/fused-pair"
bash "$E/split.sh" "$B" "$R"
workflow --lists "$B/mf.list" --threads 2 4 --trials 1 --updates 1 --out "$B/parallel"
python3 "$E/paired.py" "$B" "$R"
workflow --cktso-lib "$K" --lists "$D" --threads 1 --trials 1 --updates 10 --out "$B/dev"
python3 "$E/replay.py" "$B"
