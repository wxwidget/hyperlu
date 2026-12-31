#!/usr/bin/env bash
# Run separately from the timed driver. Log actual partitions on first reuse.
set -euo pipefail
B=$(realpath "${1:?build directory}")
sed '/#include "correction.h"/a #include "hyperlu_internal.h"
 /double residual = NAN/i\        if (!rc \&\& step == 1) { HyperLUContext *c = (HyperLUContext *)solver; printf("FORK,%lu,%d,%lu,%lu,%lu,%lu\\n", (unsigned long)c->n, c->active_threads, (unsigned long)c->num_levels, (unsigned long)c->fork_cut, (unsigned long)c->fork_end, (unsigned long)c->sn_count); }' benchmarks/bench_solver_workflow.c >"$B/profile.c"
cc -O3 -Iinclude -I. -Ibenchmarks "$B/profile.c" "$B/current/libhyperlu.a" -o "$B/profile" -lm -pthread -ldl
echo 'matrix,n,active,levels,cut,end,panels' >"$B/cuts.csv"
while read -r name rest; do
    echo "$name $rest" >"$B/one.list"
    "$B/profile" hyperlu "$B/one.list" 2 1 1e-6 1e-8 refactor | sed -n "s/^FORK,/$name,/p" >>"$B/cuts.csv"
done <"$B/row.list"
