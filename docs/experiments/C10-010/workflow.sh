#!/usr/bin/env bash
set -euo pipefail
B=$1
R=$2
K=$3
python3 docs/experiments/C10-009/worker.py "$B/base.c"
for count in 1 32; do
    sed "s/j < 32/j < $count/;s/(step-1)\*32/(step-1)*$count/" "$B/base.c" > "$B/worker-$count.c"
    for engine in old new; do
        src=hyperlu_mf_real.c
        if [[ $engine == old ]]; then src="$B/prev.c"; fi
        cc -O3 -mfma -mavx2 -DCACHE_MIB=64 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST \
           -I. -Iinclude -Ibenchmarks "$B/worker-$count.c" "$R/hyperlu_analyze.c" "$src" \
           "$R/lib/libhyperlu.a" -o "$B/$engine-$count" -ldl -lm -pthread
    done
    args=(--trials 1 --updates 16 --cktso-lib "$K")
    if [[ $count == 32 ]]; then args=(--trials 2 --updates 8); fi
    taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/new-$count" \
      --reference-driver "$B/old-$count" --lists "$B/mf.list" --threads 1 --update-mode refactor \
      "${args[@]}" --out "$B/update-$count"
done
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/new-1" \
    --reference-driver "$B/old-1" --lists "$B/mf.list" --threads 1 --update-mode refactor \
    --trials 3 --updates 16 --out "$B/repeat"
