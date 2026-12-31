#!/usr/bin/env bash
# From the C10-020 checkout, pass a fresh build directory and licensed CKTSO library.
set -euo pipefail
B=$(realpath -m "${1:?fresh directory}")
K=$(realpath "${2:?CKTSO library}")
D=$(realpath -m "${3:-benchmarks/data}")
E=docs/experiments/C10-020
CPU=${CPU:-0}
mkdir -p "$B"
mkdir "$B/old"
git archive d0dc06b -- Makefile '*.h' '*.c' include | tar -x -C "$B/old"
make -C "$B/old" build/libhyperlu.a
make BUILD="$B/current" "$B/current/libhyperlu.a"
make -C benchmarks ../build/bench_klu_workflow
cc -O3 -Iinclude benchmarks/bench_solver_workflow.c "$B/current/libhyperlu.a" -o "$B/plan" -lm -pthread -ldl
cc -O3 -I"$B/old/include" benchmarks/bench_solver_workflow.c "$B/old/build/libhyperlu.a" -o "$B/base" -lm -pthread -ldl
python3 benchmarks/download_suitesparse.py --split circuits --data-dir "$D"
python3 docs/experiments/C10-017/holdout.py "$D"
(cd "$D/circuits" && sha256sum -c -) <docs/experiments/C10-016/matrices.sha256
(cd "$D/validation" && sha256sum -c -) <docs/experiments/C10-017/validation.sha256
grep -hE '^(hcircuit|transient|rajat26|rajat29) ' "$D"/{circuits,validation}.list >"$B/row.list"
bench=(taskset -c "$CPU" python3 benchmarks/solver_workflow.py --driver "$B/plan" --reference-driver "$B/base" --threads 1)
"${bench[@]}" --lists "$B/row.list" --trials 3 --updates 10 --out "$B/paired"
"${bench[@]}" --lists "$B/row.list" --trials 1 --updates 10 --timeout 180 --klu-driver build/bench_klu_workflow \
    --cktso-lib "$K" --out "$B/live"
"${bench[@]}" --lists "$B/row.list" --trials 3 --updates 10 --timeout 180 --out "$B/retest"
"${bench[@]}" --lists "$B/row.list" --trials 1 --updates 100 --timeout 180 --out "$B/long"
python3 benchmarks/download_suitesparse.py --split all --data-dir "$D"
"${bench[@]}" --lists "$D"/{dev,heldout,blind}.list --trials 1 --updates 1 --timeout 240 --out "$B/reg"
taskset -c "$CPU" python3 benchmarks/solver_workflow.py --driver "$B/plan" --threads 1 --lists "$B/row.list" \
    --cktso-lib "$K" --klu-driver build/bench_klu_workflow --trials 2 --updates 10 --timeout 180 --out "$B/external"
bash "$E/ablate.sh" "$B"
python3 "$E/report.py" "$B" | tee "$B/results.md"
