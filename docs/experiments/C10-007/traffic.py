"""Count intermediate trailing-square sweeps elided on the serial plan."""
from pathlib import Path
import subprocess
import sys

out,base = map(Path,sys.argv[1:])
src = Path('benchmarks/bench_solver_workflow.c').read_text()
src = src.replace('#include "hyperlu.h"', '#include "fused.c"')
anchor = '        double residual = NAN;'
assert src.count(anchor)==1
src = src.replace(anchor,r'''
        if (!step) {
            HyperLUContext *ctx = solver;
            if (!ctx->mf_dirty || ctx->is_complex || ctx->mf_is_ext) abort();
            HyperluMFPlan *p = ctx->mf_plan;
            size_t count=0, skipped=0;
            for (_uint_t i=0; i<p->nsn; ++i) {
                const HyperluMFSN *sn=p->sns+i;
                _uint_t start=mf_cb_begin(sn->bs,sn->m);
                size_t saved=(sn->bs-1-start)/32;
                if (saved) ++count;
                skipped += saved*sn->m*sn->m;
            }
            fprintf(stderr,"%s,%zu,%zu\n",m->name,count,skipped);
        }
'''+anchor)
(out/'traffic.c').write_text(src)
subprocess.run(['cc','-O3','-mfma','-mavx2','-DHYPERLU_TRY_AMO2','-DHYPERLU_SHORTLIST',
                '-I.','-Iinclude','-Ibenchmarks',out/'traffic.c',base/'hyperlu_analyze.c',
                base/'lib/libhyperlu.a','-ldl','-lm','-pthread','-o',out/'traffic'],check=True)
with (out/'traffic.csv').open('w') as f:
    print('matrix,fronts,skipped_intermediate_elements',file=f,flush=True)
    for line in (out/'mf.list').read_text().splitlines():
        (out/'one.list').write_text(line+'\n')
        subprocess.run([out/'traffic','hyperlu',out/'one.list','1','0','1e-6','1e-8','refactor'],
                       stderr=f,check=True)
