#!/usr/bin/env bash
# Timed residual gate on every matrix, including those which never refine.
set -euo pipefail
B=$1
D=$2
python3 - "$B" <<'PY'
import sys
from pathlib import Path
b=Path(sys.argv[1])
s=(b/'driver.c').read_text().replace('cfg[24] = 1;', 'cfg[15] = 1e-15; cfg[24] = 1;')
anchor='        double ms = 1000 * (ss_now_sec() - start);'
assert s.count(anchor)==1
s=s.replace(anchor,'''        int refined = 0;
        if (!rc && !cktso && !(ss_calc_rel_res(&current, rhs, x) < tolerance))
        {
            stage = "refine";
            rc = HyperLU_Refine(solver, ax, rhs, x);
            refined = 1;
        }
        double ms = 1000 * (ss_now_sec() - start);
        if (refined) fprintf(stderr, "REFINE,%s,%d\\n", m->name,step);''')
(b/'guarded.c').write_text(s)
PY
cc -O3 -mfma -mavx2 -DFAST=1 -I. -Iinclude -Ibenchmarks "$B/guarded.c" \
    "$B/lib/libhyperlu.a" -lm -pthread -ldl -o "$B/guarded"
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/guarded" \
    --lists "$D/dev.list" "$D/heldout.list" "$D/blind.list" --threads 1 --trials 1 \
    --updates "${UPDATES:-10}" --update-mode refactor --residual 1e-12 --timeout 180 --out "$B/guard"
{ echo event,matrix,step; grep '^REFINE,' "$B/guard/stderr.log" || true; } >"$B/guard/refinements.csv"
