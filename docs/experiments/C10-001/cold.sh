#!/usr/bin/env bash
# Budget for one numeric build instead of eleven when old factors may suffice.
# Keep the normal probe guards (serial real whole graphs only). Never reuse
# the relaxed ordering result as a direct-LU production policy.
set -euo pipefail
B=$1
D=$2
lib=$3
sed 's/accept = inexpensive_pattern(\&candidates\[i\], ap\[n\]);/accept = 1;/' hyperlu_analyze.c > "$B/cold.c"
grep -q 'accept = 1;' "$B/cold.c"
cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -I. -Iinclude -Ibenchmarks "$B/worker.c" "$B/cold.c" "$lib" -o "$B/cold" -ldl -lm -pthread
python3 benchmarks/solver_workflow.py --compare-corrections --driver "$B/cold" --reference-driver "$B/driver" --lists "$D/dev.list" --threads 1 --trials 1 --update-mode correct --out "$B/cold-test"
