#!/usr/bin/env bash
# Build instrumented copies outside the source tree. No diagnostic scans in timed trials.
set -euo pipefail
B=$(realpath "${1:?build directory}")
sed '/#include "correction.h"/a #include "docs/experiments/C10-024/profile.h"
 /double residual = NAN/i\        if (!rc \&\& !step) profile_factors((const HyperLUContext *)solver);' benchmarks/bench_solver_workflow.c >"$B/h.c"
sed '/double residual = NAN/i\        if (ok \&\& !step) { klu_flops(sym,num,\&common); printf("PROFILE,%d,,%d,%.0f\\n",sym->ordering,num->lnz+num->unz+num->nzoff-m->n,common.flops); }' benchmarks/bench_klu_workflow.c >"$B/k.c"
cc -O3 -Iinclude -I. -Ibenchmarks "$B/h.c" "$B/current/libhyperlu.a" -o "$B/h" -lm -ldl -pthread
cc -O3 -Ibenchmarks ${KLU_CPPFLAGS:-} "$B/k.c" -o "$B/k" ${KLU_LIBS:--lklu} -lm
echo 'matrix,solver,threads,order,static_pivot_failed,factor_entries,structural_flops' >"$B/structure.csv"
while read -r name rest; do
    echo "$name $rest" >"$B/one.list"
    for t in 1 4; do
        "$B/h" hyperlu "$B/one.list" "$t" 0 1e-6 1e-8 refactor | sed -n "s/^PROFILE,/$name,hyperlu,$t,/p" >>"$B/structure.csv"
    done
    "$B/k" klu "$B/one.list" 1 0 1e-6 1e-8 refactor | sed -n "s/^PROFILE,/$name,klu,1,/p" >>"$B/structure.csv"
done <"$B/row.list"
test "$(wc -l <"$B/structure.csv")" -eq 13
