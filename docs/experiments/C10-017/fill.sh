#!/usr/bin/env bash
# Record actual factor counts outside timed trials using the public statistics API.
set -euo pipefail
B=$1
shift
sed -e '/bool attempt = correct/i\    const double *stats = NULL;' \
    -e 's/HyperLU_Initialize(\&solver, \&cfg, NULL, NULL)/HyperLU_Initialize(\&solver, \&cfg, \&stats, NULL)/' \
    -e '/double residual = NAN/i\        if (stats) printf("FILL,%.0f,%.0f\\n", stats[16], stats[8]);' \
    benchmarks/bench_solver_workflow.c >"$B/fill.c"
echo matrix,version,method,factor_entries
for version in previous current; do
    cc -O3 -Ibenchmarks -Iinclude "$B/fill.c" "$B/$version/libhyperlu.a" -o "$B/count" -pthread -ldl -lm
    while read -r name rest; do
        echo "$name $rest" >"$B/count.list"
        taskset -c "${CPU:-0}" "$B/count" hyperlu "$B/count.list" 1 0 1e-6 1e-8 refactor |
            sed -n "s/^FILL,/$name,$version,/p"
    done < <(cat "$@")
done
