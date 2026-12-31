#!/usr/bin/env bash
# Run from the project root with the directory populated by run.sh.
set -euo pipefail
B=$(realpath "${1:?benchmark directory}")
grep '^rajat26 ' "$B/row.list" >"$B/block.list"
# Same AMO2 core solver with no contraction, then contraction without interleaving.
sed '/HyperluOrderCand reduced = {0};/,+4c\        HyperluOrderCand full = {.perm = perm, .method = ORDERING_AMO2};\n        if (!hyperlu_compute_ordering_with_cost(ORDERING_AMO2, n, ap, ai, dense, \&full))\n            return full;' hyperlu_analyze.c >"$B/full.c"
sed '/\/\* Reinsert each independent pivot/,/^    res->pred_flops/{ /^    res->pred_flops/!d
i\    for (_uint_t i = 0; i < core; ++i) perm[cut + i] = vertices[order[i]];
}' hyperlu_analyze.c >"$B/prefix.c"
for name in full prefix; do
    cc -O3 -mfma -mavx2 -I. -Iinclude -fPIC -c "$B/$name.c" -o "$B/$name.o"
    cc -O3 -Iinclude benchmarks/bench_solver_workflow.c "$B/$name.o" "$B/current/libhyperlu.a" \
        -o "$B/$name" -pthread -ldl -lm
    taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/plan" \
        --reference-driver "$B/$name" --threads 1 --lists "$B/block.list" --trials 7 \
        --updates 10 --timeout 180 --out "$B/$name-pairs"
done
