#!/usr/bin/env bash
# Rebuild the archived baseline and the current candidate in independent directories.
set -euo pipefail
B=$(realpath -m "${1:?new build directory}")
K=$(realpath "${2:?licensed CKTSO library}")
D=$(realpath -m "${3:-benchmarks/data}")
E=docs/experiments/C10-017
mkdir -p "$B/trace"
mkdir "$B/previous"
export OMP_NUM_THREADS=1
CPU=${CPU:-0}
git archive f8eb115 -- Makefile '*.h' '*.c' include | tar -x -C "$B/previous"
make -C "$B/previous" build/libhyperlu.a
ln -s build/libhyperlu.a "$B/previous/libhyperlu.a"
make BUILD="$B/current" "$B/current/libhyperlu.a"
# Preserve the object order of the original incremental build.
mapfile -t objects <"$E/objects.txt"
ar rcs "$B/reference.a" "${objects[@]/#/$B/previous/build/obj32/}"
make -C benchmarks ../build/bench_klu_workflow
cc -O3 -I"$B/previous/include" benchmarks/bench_solver_workflow.c "$B/reference.a" \
    -o "$B/base" -pthread -ldl -lm
cc -O3 -Iinclude benchmarks/bench_solver_workflow.c "$B/current/obj32/hyperlu_analyze.o" "$B/reference.a" \
    -o "$B/new" -pthread -ldl -lm
python3 "$E/trace.py" "$B/trace"
cc -O3 -mfma -mavx2 -I"$B/previous/include" -I"$B/previous" benchmarks/bench_solver_workflow.c \
    "$B/trace"/hyperlu_*.c "$B/previous/build/libhyperlu.a" -o "$B/probe" -ldl -pthread -lm
python3 benchmarks/download_suitesparse.py --split circuits --data-dir "$D"
python3 "$E/holdout.py" "$B"
(cd "$D/circuits" && sha256sum -c -) <docs/experiments/C10-016/matrices.sha256
(cd "$B/validation" && sha256sum -c -) <"$E/validation.sha256"
(cd "$B/large" && sha256sum -c -) <"$E/large.sha256"
ulimit -v 6291456
while read -r name rest; do
    echo "$name $rest" >"$B/one.list"
    taskset -c "$CPU" "$B/probe" hyperlu "$B/one.list" 1 0 1e-6 1e-8 refactor >"$B/trace/$name.log" 2>&1
done <"$D/circuits.list"
worker=(taskset -c "$CPU" python3 benchmarks/solver_workflow.py --driver "$B/new" --threads 1 --updates 10)
"${worker[@]}" --reference-driver "$B/base" --lists "$D/circuits.list" --trials 3 --timeout 300 --out "$B/paired"
"${worker[@]}" --reference-driver "$B/base" --lists "$B/validation.list" --trials 3 --timeout 150 --out "$B/holdout"
"${worker[@]}" --klu-driver build/bench_klu_workflow --cktso-lib "$K" --lists "$B/validation.list" \
    --trials 1 --timeout 120 --out "$B/live"
"${worker[@]}" --reference-driver "$B/base" --lists "$B/large.list" --trials 1 --timeout 180 --out "$B/large-results"
"${worker[@]}" --klu-driver build/bench_klu_workflow --cktso-lib "$K" --lists "$D/circuits.list" \
    --trials 1 --timeout 300 --out "$B/main"
CPU=$CPU bash "$E/fill.sh" "$B" "$D/circuits.list" "$B/validation.list" >"$B/fill.csv"
python3 "$E/report.py" "$B" | tee "$B/results.md"
