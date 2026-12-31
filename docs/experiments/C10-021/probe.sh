#!/usr/bin/env bash
# Record ordering decisions in a separate executable, outside timed runs.
set -euo pipefail
B=$(realpath "${1:?build directory}")
sed '/if (priced) score = parallel_order_score/a\        if (c->measure_span) fprintf(stderr, "COST,%lu,%d,%.0f,%.0f,%.0f,%.2f,%d\\n", (unsigned long)n, c->method, c->pred_flops, c->pred_nnz, c->span, score, priced);' hyperlu_analyze.c >"$B/probe.c"
cc -O3 -mavx2 -mfma -fPIC -Iinclude -I. -c "$B/probe.c" -o "$B/probe.o"
cc -O3 -Iinclude benchmarks/bench_solver_workflow.c "$B/probe.o" "$B/current/libhyperlu.a" \
    -o "$B/probe" -pthread -ldl -lm
echo 'matrix,threads,n,method,work,entries,span,score,accepted' >"$B/cost.csv"
while read -r name rest; do
    echo "$name $rest" >"$B/one.list"
    for threads in 2 4; do
        "$B/probe" hyperlu "$B/one.list" "$threads" 0 1e-6 1e-8 refactor >"$B/solve.log" 2>"$B/cost.log"
        grep -q '^STEP,0,.*,ok,0' "$B/solve.log"
        sed -n "s/^COST,/$name,$threads,/p" "$B/cost.log" >>"$B/cost.csv"
    done
done <"$B/row.list"
