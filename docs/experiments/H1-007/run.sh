#!/usr/bin/env bash
# Run from the repository root. A separate output directory keeps ledgers intact.
set -euo pipefail
data=${1:-benchmarks/data}
out=${2:-build/h1-007}
mode=${3:-refactor}
split=${4:-dev}
trials=${5:-3}
case "$mode" in refactor|correct) ;; *) echo 'use refactor or correct' >&2; exit 2;; esac
mkdir -p "$out"
test ! -e "$out/$mode/runs.csv" || { echo "Choose a fresh output directory" >&2; exit 1; }
git show f01f23c:hyperlu_analyze.c > "$out/base.c"
git show f01f23c:benchmarks/bench_solver_workflow.c > "$out/base-worker.c"
make -j4 BUILD="$out/lib" "$out/lib/libhyperlu.a"
flags=(-O3 -fPIC -std=gnu11 -mfma -mavx2 -I. -Iinclude -Ibenchmarks)
libs=("$out/lib/libhyperlu.a" -pthread -ldl -lm)
cc "${flags[@]}" "$out/base-worker.c" "$out/base.c" "${libs[@]}" -o "$out/base"
worker="$out/base-worker.c"
if [[ "$mode" == correct ]]; then worker=benchmarks/bench_solver_workflow.c; fi
cc "${flags[@]}" -DHYPERLU_TRY_AMO2 "$worker" hyperlu_analyze.c "${libs[@]}" -o "$out/new"
python3 benchmarks/solver_workflow.py --driver "$out/new" --reference-driver "$out/base" \
    --lists "$data/$split.list" --out "$out/$mode" --threads 1 --trials "$trials" --updates 10 --update-mode "$mode"
python3 docs/experiments/H1-007/replay.py "$out/$mode"
