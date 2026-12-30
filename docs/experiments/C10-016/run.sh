#!/usr/bin/env bash
# Rebuild both HyperLU versions while keeping a single benchmark protocol.
set -euo pipefail
K=$(realpath "${1:?licensed CKTSO library}")
B=$(realpath -m "${2:?new build directory}")
D=$(realpath -m "${3:-benchmarks/data}")
E=docs/experiments/C10-016
export OMP_NUM_THREADS=1
export CPU=${CPU:-0}
export TRIALS=${TRIALS:-3}
mkdir -p "$B"
mkdir "$B/previous"
git archive 05b418d -- Makefile '*.c' '*.h' include | tar -x -C "$B/previous"
make -C "$B/previous" build/libhyperlu.a
cc -O3 -I"$B/previous/include" benchmarks/bench_solver_workflow.c \
    "$B/previous/build/libhyperlu.a" -o "$B/old" -pthread -ldl -lm
make -C benchmarks ../build/bench_klu_workflow
python3 benchmarks/download_suitesparse.py --split circuits --data-dir "$D"
(cd "$D/circuits" && sha256sum -c -) <"$E/matrices.sha256"
ulimit -v 6291456
taskset -c "$CPU" python3 benchmarks/solver_workflow.py --driver "$B/old" \
    --klu-driver build/bench_klu_workflow --cktso-lib "$K" --lists "$D/circuits.list" \
    --threads 1 --trials "$TRIALS" --updates 10 --timeout 300 --out "$B/main"
bash "$E/profile.sh" "$B/current" "$D"
python3 "$E/report.py" "$B" | tee "$B/results.md"
