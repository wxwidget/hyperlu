#!/usr/bin/env bash
# Collect exact private map capacities and peak process RSS after each run.
set -euo pipefail
B=${1:?output directory}
D=${2:?directory containing circuits.list}
mkdir -p "$B"
make BUILD="$B/lib" "$B/lib/libhyperlu.a"
python3 - "$B/driver.c" <<'PY'
from pathlib import Path
import sys

source = Path("benchmarks/bench_solver_workflow.c").read_text()
source = source.replace('#include "hyperlu.h"', '''#include "hyperlu_internal.h"
#include <sys/resource.h>''')
anchor = '        else HyperLU_Free(solver);'
assert source.count(anchor) == 1
source = source.replace(anchor, '''        else
        {
            HyperLUContext *ctx = solver;
            struct rusage usage = {0};
            getrusage(RUSAGE_SELF, &usage);
            size_t entries = ctx->b_map ? ctx->nnz : 0;
            size_t off = ctx->btf_f_map ? ctx->btf_f_nnz : 0;
            fprintf(stderr, "MAP,%s,%d,%zu,%zu,%zu,%zu,%zu,%ld\\n", m->name, m->n, m->nnz,
                    entries, off, (entries + off) * sizeof(size_t),
                    entries * sizeof(*ctx->b_map) + off * sizeof(*ctx->btf_f_map), usage.ru_maxrss);
            HyperLU_Free(solver);
        }''')
Path(sys.argv[1]).write_text(source)
PY
cc -O3 -Iinclude -I. -Ibenchmarks "$B/driver.c" "$B/lib/libhyperlu.a" -o "$B/profile" -pthread -ldl -lm
taskset -c "${CPU:-0}" python3 benchmarks/solver_workflow.py --driver "$B/profile" \
    --lists "$D/circuits.list" --threads 1 --updates 10 --trials "${TRIALS:-3}" --timeout 300 --out "$B"
{
    echo matrix,n,nnz,main_slots,off_slots,previous_bytes,current_bytes,peak_kib
    sed -n 's/^MAP,//p' "$B/stderr.log"
} >"$B/maps.csv"
