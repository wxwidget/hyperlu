#!/usr/bin/env bash
set -euo pipefail
K=${1:?path to licensed libcktso.so}
B=${2:-build/dfn-bench}
mkdir -p "$B"
g++ -std=c++20 -Wall -Wextra -O3 -mfma -mavx2 -Iinclude benchmarks/bench_dfn.cpp -ldl -o "$B/bench"
taskset -c "${CPU:-0}" "$B/bench" "$K" "${TRIALS:-11}" >"$B/raw"
{
    echo cells,shells,step,newton,projected_rel,ck_rel,state_inf,full_inf,raw_defect_inf,rhs_drift_inf,raw_rel,hyper_kernel_us,ck_kernel_us
    sed -n 's/^audit,//p' "$B/raw"
} >"$B/audit.csv"
{
    echo cells,shells,unknowns,trial,step,hyper_newton,ck_newton,hyper_us,ck_us,state_inf,full_inf,voltage,balance
    grep -v '^audit,' "$B/raw"
} >"$B/steps.csv"
python3 docs/experiments/C10-015/report.py "$B" | tee "$B/results.md"
