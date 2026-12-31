#!/usr/bin/env bash
set -euo pipefail
B=$(realpath "${1:?build directory}")
E=docs/experiments/C10-023
sed '/#include "correction.h"/a #include "probe.h"
 /double residual = NAN/i\        if (!rc \&\& step == 1) profile((HyperLUContext *)solver);' benchmarks/bench_solver_workflow.c >"$B/profile.c"
cc -O3 -Iinclude -I. -Ibenchmarks -I"$E" "$B/profile.c" "$B/current/libhyperlu.a" -o "$B/profile" -lm -pthread -ldl
echo 'matrix,phase,budget,branches,serial_rows,rows_1,rows_2,rows_3,rows_4' >"$B/plans.csv"
while read -r name rest; do
    echo "$name $rest" >"$B/one.list"
    "$B/profile" hyperlu "$B/one.list" 4 1 1e-6 1e-8 refactor | sed -n "s/^PLAN,/$name,/p" >>"$B/plans.csv"
done <"$B/large.list"
