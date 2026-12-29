#!/usr/bin/env bash
set -euo pipefail
B=$1
R=$2
K=$3
python3 docs/experiments/C10-009/worker.py "$B/base.c"
git show d710674:hyperlu_mf_real.c >"$B/previous.c"
sed -e 's/j < 32/j < 1/;s/(step-1)\*32/(step-1)*1/' \
    -e 's/cfg\[25\] = CACHE_MIB;/cfg[25] = CACHE_MIB; cfg[26] = RANK_MODE;/' \
    -e 's/numeric(solver, cktso, ax, threads,/numeric(solver, cktso, ax, 1,/' \
    "$B/base.c" >"$B/worker.c"
for mode in 0 1; do
    src=hyperlu_mf_real.c
    if [[ $mode == 0 ]]; then src="$B/previous.c"; fi
    cc -O3 -mfma -mavx2 -DCACHE_MIB=64 -DRANK_MODE=$mode -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST \
       -I. -Iinclude -Ibenchmarks "$B/worker.c" "$R/hyperlu_analyze.c" "$src" \
       "$R/lib/libhyperlu.a" -o "$B/worker-$mode" -ldl -lm -pthread
done
args=(--driver "$B/worker-1" --lists "$B/mf.list" --update-mode refactor --trials 1 --residual 1e-12)
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py "${args[@]}" --threads 1 --updates 16 \
    --reference-driver "$B/worker-0" --cktso-lib "$K" --out "$B/compare"
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py "${args[@]}" --threads 1 --updates 100 \
    --out "$B/long"
python3 benchmarks/solver_workflow.py "${args[@]}" --threads 1 2 4 --updates 8 --out "$B/pool"
