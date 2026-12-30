#!/usr/bin/env bash
# Run from the project root at the C10-018 revision, with a fresh directory.
set -euo pipefail
B=$(realpath -m "${1:?new build directory}")
K=$(realpath "${2:?licensed CKTSO shared library}")
D=$(realpath -m "${3:-benchmarks/data}")
E=docs/experiments/C10-018
CPU=${CPU:-0}
export OMP_NUM_THREADS=1
mkdir -p "$B"
mkdir "$B/previous"
git archive 2ced57f -- Makefile '*.h' '*.c' include | tar -x -C "$B/previous"
make -C "$B/previous" build/libhyperlu.a
make BUILD="$B/check" "$B/check/libhyperlu.a"
make -C benchmarks ../build/bench_klu_workflow
driver() {
    local output=$1
    shift
    cc -O3 -Iinclude benchmarks/bench_solver_workflow.c "$@" -o "$B/$output" -pthread -ldl -lm
}
old="$B/previous/build"
driver base "$old/libhyperlu.a"
driver final "$B/check/libhyperlu.a"
# Match the incremental archive and individual kernel overrides used for screening.
mapfile -t objects <docs/experiments/C10-017/objects.txt
ar rcs "$B/reference.a" "${objects[@]/#/$old/obj32/}"
driver reference "$old/obj32/hyperlu_analyze.o" "$B/reference.a"
driver pilot "$B/check/obj32/hyperlu_mf_real.o" "$old/obj32/hyperlu_analyze.o" "$B/reference.a"
driver new "$B/check/obj32/hyperlu_mf_real.o" "$B/check/obj32/hyperlu_mf_real_ext.o" \
    "$old/obj32/hyperlu_analyze.o" "$B/reference.a"
sed '/#include "correction.h"/a #include "profile.h"
 /double residual = NAN/i\        if (!rc \&\& step == 1) profile_plan((HyperLUContext *)solver);' \
    benchmarks/bench_solver_workflow.c >"$B/probe.c"
cc -O3 -mfma -mavx2 -I"$B/previous/include" -I"$B/previous" -Ibenchmarks -I"$E" \
    "$B/probe.c" "$old/libhyperlu.a" -o "$B/probe" -pthread -ldl -lm
python3 benchmarks/download_suitesparse.py --split circuits --data-dir "$D"
python3 docs/experiments/C10-017/holdout.py "$D"
(cd "$D/circuits" && sha256sum -c -) <docs/experiments/C10-016/matrices.sha256
(cd "$D/validation" && sha256sum -c -) <docs/experiments/C10-017/validation.sha256
cat "$D/circuits.list" "$D/validation.list" >"$B/all.list"
while read -r name rest; do
    echo "$name $rest" >"$B/one.list"
    "$B/probe" hyperlu "$B/one.list" 1 1 1e-6 1e-8 refactor | sed -n "s/^PROFILE,/$name,/p"
done <"$B/all.list" >"$B/profile.csv"
grep -E '^circuit5M_dc |^ASIC_320ks ' "$B/all.list" >"$B/target.list"
grep -E '^scircuit |^ASIC_680k ' "$B/all.list" >"$B/ext.list"
cat "$B/target.list" "$B/ext.list" >"$B/affected.list"
worker=(taskset -c "$CPU" python3 benchmarks/solver_workflow.py --threads 1 --updates 10 --timeout 300)
"${worker[@]}" --driver "$B/pilot" --reference-driver "$B/reference" --trials 3 --lists "$B/target.list" --out "$B/pair"
"${worker[@]}" --driver "$B/new" --reference-driver "$B/reference" --trials 3 --lists "$B/ext.list" --out "$B/epair"
(ulimit -v 6291456
 "${worker[@]}" --driver "$B/final" --reference-driver "$B/reference" --trials 1 --klu-driver build/bench_klu_workflow \
    --cktso-lib "$K" --lists "$D/circuits.list" "$D/validation.list" --out "$B/live")
python3 benchmarks/solver_workflow.py --driver "$B/final" --threads 2 4 --lists "$B/affected.list" \
    --trials 1 --updates 2 --timeout 240 --out "$B/smp"
"${worker[@]}" --driver "$B/final" --reference-driver "$B/base" --trials 3 --lists "$B/affected.list" --out "$B/clean"
python3 benchmarks/download_suitesparse.py --split all --data-dir "$D"
taskset -c "$CPU" python3 benchmarks/solver_workflow.py --driver "$B/final" --reference-driver "$B/base" \
    --threads 1 --lists "$D"/{dev,heldout,blind}.list --trials 1 --updates 1 --timeout 240 --out "$B/regression"
grep "^ASIC_320ks " "$B/affected.list" >"$B/recheck.list"
"${worker[@]}" --driver "$B/final" --reference-driver "$B/base" --trials 7 --lists "$B/recheck.list" --out "$B/recheck"
python3 "$E/report.py" "$B" | tee "$B/results.md"
