"""Generate an isolated, serial cold-start probe. Never edit the library."""
import csv
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, "benchmarks")
from solver_workflow import read_cases
api = Path("hyperlu_api.c").read_text()
api = 'double phase[3];\n'+api
for i, (start,end) in enumerate([
    ('ret = hyperlu_discover_matching(', 'if (ret == HYPERLU_OK &&\n            !hyperlu_reduce_blocks'),
    ('if (ret == HYPERLU_OK &&\n            !hyperlu_reduce_blocks', 'if (ret != HYPERLU_OK)\n        {\n            free(row_match);'),
    ('hyperlu_prepare_numeric_plan(ctx, sym_mismatch);','\n\n    if (ctx->cfg[0] != 0.0) ctx->stat[0]')]):
    a = api.index(start)
    b = api.index(end,a)
    api = (api[:a]+f'double stamp{i}=hyperlu_now_sec();\n'+api[a:b]+
           f'phase[{i}]+=hyperlu_now_sec()-stamp{i};\n'+api[b:])
(out/'api.c').write_text(api)
worker = Path('benchmarks/bench_solver_workflow.c').read_text().replace(
    '#include "hyperlu.h"', '#include "hyperlu_mf_real.c"\nextern double phase[3];')
worker = worker.replace('    stage = "analyze";','    double t1=ss_now_sec(); stage = "analyze";')
worker = worker.replace('    SSMat current','    double t2=ss_now_sec(), t3=t2; SSMat current')
worker = worker.replace('            if (!rc)\n            {\n                stage = "solve";','            t3=ss_now_sec(); if (!rc)\n            {\n                stage = "solve";')
worker = worker.replace('        double residual = NAN;', r"""
        HyperLUContext *ctx=solver;
        double flat=0,dense=0,cb=0,eligible=0;
        if(ctx->mf_dirty && ctx->mf_valid && !ctx->mf_is_ext && !ctx->is_complex && !ctx->schur) {
            HyperluMFPlan *plan=ctx->mf_plan;
            for (_uint_t k=0;k<ctx->n;k++)
                for (_uint_t q=ctx->lu_l_ap[k];q<ctx->lu_l_ap[k+1];q++) {
                    _uint_t j=ctx->lu_l_ai[q];
                    flat+=1+2.0*(ctx->lu_u_ap[j+1]-ctx->lu_u_ap[j]-1);
                }
            for (_uint_t s=0;s<plan->nsn;s++) {
                HyperluMFSN *sn=plan->sns+s;
                for (_uint_t t=0;t<sn->bs;t++) {
                    double d=sn->bs+sn->m-1-t;
                    dense+=d+2*d*d;
                }
                double bytes=16.0*sn->m*sn->m;
                cb+=bytes;
                int leaf=!sn->is_spine && !sn->nchild && sn->bs<=32;
                for (_uint_t q=0;leaf && q<sn->nscat;q++)
                    if(sn->scats[q].r>=sn->bs && sn->scats[q].c>=sn->bs) leaf=0;
                if(leaf) eligible+=bytes;
            }
        }
        fprintf(stderr,"PROFILE,%g,%g,%g,%g,%g,%g,%g,%g,%g,%g,%g\n",
            ms,phase[0]*1000,phase[1]*1000,phase[2]*1000,
            (t2-t1-phase[0]-phase[1]-phase[2])*1000,(t3-t2)*1000,
            ms-(t3-start)*1000,flat,dense,cb,eligible);
        double residual = NAN;""")
(out/'probe.c').write_text(worker)
subprocess.run(['cc','-O3','-mfma','-mavx2','-I.','-Iinclude','-Ibenchmarks',out/'probe.c',out/'api.c',
                sys.argv[3],'-lm','-ldl','-pthread','-o',out/'probe'],check=True)
with (out/'profile.csv').open('w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('matrix,trial,total,matching,order_btf,plan,analyze_other,factor,solve,flat_ops,dense_ops,cb_bytes,leaf_bytes'.split(','))
    for (_,name),line in read_cases([Path(sys.argv[2])]).items():
        (out/'case').write_text(line)
        for trial in range(3):
            r=subprocess.run([out/'probe','hyperlu',out/'case','1','0','1e-6','1e-8','refactor'],capture_output=True,text=True,check=True,timeout=90)
            writer.writerow([name,trial+1,*r.stderr.strip().split(',')[1:]])
        f.flush()
