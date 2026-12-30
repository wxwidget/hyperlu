#!/usr/bin/env bash
set -euo pipefail
K=${1:?path to licensed libcktso.so}
B=${2:-build/particle}
make BUILD="$B" "$B/libhyperlu.a"
cc -O3 -Wall -mfma -mavx2 -Iinclude benchmarks/bench_particle.c "$B/libhyperlu.a" \
   -ldl -lm -o "$B/bench_particle"
taskset -c "${CPU:-0}" "$B/bench_particle" "$K" "${TRIALS:-7}" "${UPDATES:-50}" >"$B/steps.csv"
python3 docs/experiments/C10-014/report.py "$B/steps.csv" | tee "$B/results.md"
