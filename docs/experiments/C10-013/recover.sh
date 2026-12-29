#!/usr/bin/env bash
# Independent diagnostic rerun. Do not substitute these times in full/runs.csv.
set -euo pipefail
B=$1
D=$2
python3 - "$B" "$D" <<'PY'
import csv, sys
from pathlib import Path
b,d=map(Path,sys.argv[1:])
failed={r['matrix'] for r in csv.DictReader((b/'direct/runs.csv').open())
        if r['solver']=='hyperlu' and r['status']!='ok'}
with (b/'retry.list').open('w') as out:
    for split in ['dev','heldout','blind']:
        for row in (d/(split+'.list')).read_text().splitlines():
            if row.split() and row.split()[0] in failed:
                print(row,file=out)
s=(b/'driver.c').read_text().replace('cfg[24] = 1;', 'cfg[15] = 1e-15; cfg[24] = 1;')
assert s.count('HyperLU_Solve(solver, rhs, x)')==1
(b/'refined.c').write_text(s.replace('HyperLU_Solve(solver, rhs, x)',
                                      'HyperLU_SolveAndRefine(solver, ax, rhs, x)'))
PY
if [[ -s $B/retry.list ]]; then
    cc -O3 -mfma -mavx2 -DFAST=1 -I. -Iinclude -Ibenchmarks "$B/refined.c" \
        "$B/lib/libhyperlu.a" -lm -pthread -ldl -o "$B/refined"
    taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/refined" \
        --lists "$B/retry.list" --threads 1 --trials 1 --updates "${UPDATES:-10}" \
        --update-mode refactor --residual 1e-12 --timeout 180 --out "$B/retry"
fi
