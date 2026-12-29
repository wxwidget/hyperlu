#!/usr/bin/env bash
set -euo pipefail
B=$1
D=$2
K=$3
python3 - "$B/driver.c" <<'PY'
import sys
from pathlib import Path
s=Path('benchmarks/bench_solver_workflow.c').read_text()
start=s.index('            for (size_t p = 0; p < m->nnz; ++p)')
end=s.index('            if (!correct)',start)
s=s[:start]+'''            if (!m->nnz) abort();
            size_t p = (size_t)step*104729 % m->nnz;
            for (size_t k=0; k<width; ++k)
                ax[p*width+k] *= 1 + perturb*(1+p%7);
'''+s[end:]
anchor='            cfg[3] = threads'
assert s.count(anchor)==1
s=s.replace(anchor,'''            cfg[24] = 1;
            cfg[26] = 1;
            cfg[27] = FAST;
'''+anchor)
Path(sys.argv[1]).write_text(s)
PY
git show 3aef969:hyperlu_analyze.c >"$B/base_order.c"
git show 3aef969:hyperlu_mf_real.c >"$B/base_mf.c"
# Reproduce the rejected fixed shortlist in a separate translation unit.
patch --fuzz=0 -o "$B/short.c" hyperlu_analyze.c < docs/experiments/C10-013/pilot.patch
for fast in 0 1; do
    sources=("$B/short.c")
    if [[ $fast == 0 ]]; then sources=("$B/base_order.c" "$B/base_mf.c"); fi
    cc -O3 -mfma -mavx2 -DFAST=$fast -I. -Iinclude -Ibenchmarks "$B/driver.c" "${sources[@]}" \
        "$B/lib/libhyperlu.a" -lm -pthread -ldl -o "$B/worker-$fast"
done
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/worker-1" \
    --reference-driver "$B/worker-0" --cktso-lib "$K" --lists "$D/dev.list" "$D/heldout.list" "$D/blind.list" \
    --threads 1 --trials 1 --updates "${UPDATES:-10}" --update-mode refactor --residual 1e-12 \
    --timeout 180 --out "$B/full"
