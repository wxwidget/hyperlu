#!/usr/bin/env bash
set -euo pipefail
B=$1
E=docs/experiments/C10-013
python3 - "$B" <<'PY'
from pathlib import Path
import subprocess,sys
b=Path(sys.argv[1])
s=Path('hyperlu_mf_real.c').read_text()
anchor='    for (size_t i=0; i<n; ++i)\n    {\n        if (used &'
assert s.count(anchor)==1
s=s.replace(anchor,'''    if (unpacked)
    {
        if (n>4) return 0;
        for (size_t i=0; i<n; ++i)
        {
            const HyperluMFScat *sc=p->scat_pool+p->task[p->rank_pos[i]];
            out[i].count=1;
            out[i].owner=terms[i].owner;
            out[i].terms[0]=(MFTerm){terms[i].owner,sc->r,sc->c,terms[i].delta};
        }
        return n;
    }
'''+anchor)
(b/'paired_engine.c').write_text(s)
s=subprocess.check_output(['git','show','3aef969:hyperlu_mf_real.c'],text=True)
(b/'old_solve.c').write_text(s[s.index('int hyperlu_mf_solve_real('):s.index('void hyperlu_mf_sync_to_flat_lu(')].replace('int hyperlu_mf_solve_real(', 'static int old_solve('))
PY
cc -O3 -mfma -mavx2 -I"$B" -I. -Iinclude -Ibenchmarks -Itests "$E/devices.c" \
    "$B/lib/libhyperlu.a" -lm -pthread -o "$B/stamps"
taskset -c "${CPU:-0}" "$B/stamps" "$B/mf.list" "$B/solves.csv" >"$B/devices.csv"
for i in 2 3; do
    taskset -c "${CPU:-0}" "$B/stamps" "$B/mf.list" "$B/solves$i.csv" >"$B/devices$i.csv"
done
