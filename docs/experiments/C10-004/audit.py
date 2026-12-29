"""Force native MF factors through the original flat CSR and verify every solve."""
from pathlib import Path
import subprocess
import sys

out=Path(sys.argv[1])
source=Path("benchmarks/bench_solver_workflow.c").read_text()
source=source.replace('#include "hyperlu.h"', '#include "hyperlu_mf_real.c"')
anchor='            if (!rc)\n            {\n                stage = "solve";'
assert source.count(anchor)==1
source=source.replace(anchor,'''            if (!rc) {
                HyperLUContext *ctx=solver;
                if (!ctx->mf_dirty || ctx->mf_is_ext || ctx->is_complex) abort();
                HyperluMFPlan *p=ctx->mf_plan;
                if (!step) {
                    size_t bytes=0, padded=0;
                    for (_uint_t s=0;s<p->nsn;s++) {
                        HyperluMFSN *sn=p->sns+s;
                        bytes+=(size_t)sn->m*sn->m_ld*sizeof(double);
                        for (_uint_t r=0;r<sn->bs;r++) {
                            _uint_t row=sn->s0+r;
                            padded+=sn->bs-r+sn->m-(ctx->lu_u_ap[row+1]-ctx->lu_u_ap[row]);
                        }
                    }
                    fprintf(stderr,"%u,%zu,%zu\\n",(unsigned)p->nsn,bytes,padded);
                }
                hyperlu_mf_sync_to_flat_lu(ctx);
                if (ctx->mf_dirty) abort();
            }
'''+anchor)
(out/'audit.c').write_text(source)
