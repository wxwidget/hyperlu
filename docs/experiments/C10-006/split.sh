#!/usr/bin/env bash
# Untouched decision logic. Report only API intervals, never the worker total
# (it includes trace output). Each trial alternates the two executables.
set -euo pipefail
B=$1
R=$2
E=docs/experiments/C10-006
python3 "$E/split.py" "$B/split.c"
for v in old fused; do
    cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks \
       "$B/split.c" "$R/hyperlu_analyze.c" "$B/$v.c" "$R/lib/libhyperlu.a" -ldl -lm -pthread -o "$B/split-$v"
done
echo trial,variant,matrix,step,refactor_ms,solve_ms >"$B/split.csv"
i=0
while read -r line; do
    echo "$line" >"$B/one.list"
    for t in 1 2 3; do
        variants=(old fused)
        if (( (i+t)%2 )); then variants=(fused old); fi
        for v in "${variants[@]}"; do
            "$B/split-$v" hyperlu "$B/one.list" 1 4 1e-6 1e-8 refactor 2>"$B/timing"
            sed "s/^/$t,$v,/" "$B/timing" >>"$B/split.csv"
        done
    done
    i=$((i+1))
done <"$B/mf.list"
