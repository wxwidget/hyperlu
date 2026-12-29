#!/usr/bin/env bash
# Build only the archived two-candidate experiment in a new directory.
set -euo pipefail
B=$(realpath -m "${1:?output directory}")
mkdir -p "$(dirname "$B")"
mkdir "$B"
lib="$B/lib/libhyperlu.a"
make -j4 BUILD="$B/lib" INC='-Iinclude -I. -DHYPERLU_TRY_AMO2' "$lib"
patch --fuzz=0 -o "$B/hyperlu_analyze.c" hyperlu_analyze.c < docs/experiments/C10-002/shortlist.patch
cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks \
    benchmarks/bench_solver_workflow.c "$B/hyperlu_analyze.c" "$lib" -o "$B/short" -ldl -lm -pthread
