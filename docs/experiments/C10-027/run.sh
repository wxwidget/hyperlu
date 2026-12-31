#!/usr/bin/env bash
# Linux x86-64, AVX2/FMA. Supply an authorized CKTSO library and KLU build flags.
set -euo pipefail
B=$(realpath -m "${1:?fresh directory}")
K=$(realpath "${2:?CKTSO library}")
D=$(realpath -m "${3:-benchmarks/data}")
E=docs/experiments/C10-027
mkdir -p "$B/old"
git archive 07a9e39 -- Makefile '*.h' '*.c' include | tar -x -C "$B/old"
make -C "$B/old" build/libhyperlu.a
make BUILD="$B/current" "$B/current/libhyperlu.a"
make -C benchmarks ../build/bench_klu_workflow
cc -O3 -Iinclude benchmarks/bench_solver_workflow.c "$B/current/libhyperlu.a" -o "$B/new" -lm -pthread -ldl
cc -O3 -I"$B/old/include" benchmarks/bench_solver_workflow.c "$B/old/build/libhyperlu.a" -o "$B/base" -lm -pthread -ldl
python3 benchmarks/download_suitesparse.py --split circuits --data-dir "$D"
python3 docs/experiments/C10-017/holdout.py "$D"
(cd "$D/circuits" && sha256sum -c -) <docs/experiments/C10-016/matrices.sha256
(cd "$D/validation" && sha256sum -c -) <docs/experiments/C10-017/validation.sha256
grep -hE '^(hcircuit|transient|rajat26|rajat29) ' "$D"/{circuits,validation}.list >"$B/row.list"
bench=(python3 benchmarks/solver_workflow.py --driver "$B/new" --reference-driver "$B/base" --timeout 240 --updates 30)
grep "^rajat26 " "$B/row.list" >"$B/one.list"
"${bench[@]}" --lists "$B/one.list" --threads 4 --trials 11 --out "$B/release"
"${bench[@]}" --lists "$B/one.list" --threads 1 2 4 --trials 7 --cktso-lib "$K" --klu-driver build/bench_klu_workflow --out "$B/live"
python3 benchmarks/download_suitesparse.py --split all --data-dir "$D"
python3 benchmarks/solver_workflow.py --driver "$B/new" --threads 4 --lists "$D"/{dev,heldout,blind}.list --trials 1 --updates 1 --timeout 240 --out "$B/reg"
python3 "$E/audit.py" "$B" >"$B/results.md"
