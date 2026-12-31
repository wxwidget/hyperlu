#!/usr/bin/env bash
# Hold the pool, ordering and kernels constant. Skip only the new search,
# leaving C10-022's original two branches in every plan slot.
set -euo pipefail
B=$(realpath "${1:?build directory}")
test "$(grep -c 'if (ctx->pool_size < 3)' hyperlu_symbolic.c)" = 1
sed 's/if (ctx->pool_size < 3)/if (1)/' hyperlu_symbolic.c >"$B/fixed.c"
cc -O3 -fPIC -mavx2 -mfma -I. -Iinclude -c "$B/fixed.c" -o "$B/fixed.o"
cc -O3 -Iinclude benchmarks/bench_solver_workflow.c "$B/fixed.o" "$B/current/libhyperlu.a" \
    -o "$B/fixed" -lm -pthread -ldl
python3 benchmarks/solver_workflow.py --driver "$B/new" --reference-driver "$B/fixed" \
    --threads 4 --lists "$B/large.list" --updates 10 --timeout 240 --trials 3 --out "$B/fixed-pairs"
