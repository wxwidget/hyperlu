#!/usr/bin/env bash
# Compare two solution-only workers using an identical driver protocol.
set -euo pipefail
B=$1
D=$2
lib=$3
E=docs/experiments/C10-001
sed -e '/#include "correction.h"/a #include "x02.h"' -e 's/try_correction(/try_x02(/' -e 's/calloc(count, 3 /calloc(count, 5 /' "$B/worker.c" > "$B/x02.c"
cc -O3 -mfma -mavx2 -Iinclude -Ibenchmarks -I"$E" "$B/x02.c" "$lib" -o "$B/x02" -ldl -lm -pthread
python3 benchmarks/solver_workflow.py --compare-corrections --driver "$B/x02" --reference-driver "$B/driver" --lists "$D/dev.list" --threads 1 --trials 1 --update-mode correct --out "$B/ablation"
