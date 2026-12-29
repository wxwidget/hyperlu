"""Alternate old/new ReFactorize on one plan, checking both solves at every step.

Only valid for versions with identical HyperluMFPlan layouts. Linux/GNU ld.
"""
import os
from pathlib import Path
import subprocess
import sys

out,base=map(Path,sys.argv[1:])
src=Path('benchmarks/bench_solver_workflow.c').read_text()
src=src.replace('#include "hyperlu.h"',r'''#include "hyperlu_internal.h"
static int old, calls;
extern int __real_hyperlu_mf_factor_serial(HyperLUContext *,const double *);
extern int old_hyperlu_mf_factor_serial(HyperLUContext *,const double *);
int __wrap_hyperlu_mf_factor_serial(HyperLUContext *ctx,const double *ax)
{
    ++calls;
    return old ? old_hyperlu_mf_factor_serial(ctx,ax)
               : __real_hyperlu_mf_factor_serial(ctx,ax);
}
static double cpu_seconds(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) abort();
    return t.tv_sec + t.tv_nsec * 1e-9;
}''')
anchor='        int corrections = -1;'
assert src.count(anchor)==1
src=src.replace(anchor,r'''        if (step) {
            for (int pass=0; pass<2; pass++) {
                old=(step+pass)%2;
                calls=0;
                double cpu=cpu_seconds();
                double t=ss_now_sec();
                rc=HyperLU_ReFactorize(solver,ax,1);
                double wall=ss_now_sec()-t;
                cpu=cpu_seconds()-cpu;
                if (rc || calls!=1) abort();
                for (size_t i=0;i<count;i++) x[i]=NAN;
                if (HyperLU_Solve(solver,rhs,x)) abort();
                double err=ss_calc_rel_res(&current,rhs,x);
                if (!(err>=0 && err<tolerance)) abort();
                fprintf(stderr,"%s,%d,%d,%s,%.9f,%.9f,%.17g\n",m->name,step,pass,
                        old?"old":"fused",1000*wall,1000*cpu,err);
            }
            continue;
        }
'''+anchor)
(out/'paired.c').write_text(src)
cc=['cc','-O3','-mfma','-mavx2','-DHYPERLU_TRY_AMO2','-DHYPERLU_SHORTLIST',
    '-I.','-Iinclude','-Ibenchmarks']
subprocess.run([*cc,'-c',out/'old.c','-o',out/'old.o'],check=True)
symbols=subprocess.check_output(['nm','-g','--defined-only',out/'old.o'],text=True)
names=[r.split()[-1] for r in symbols.splitlines() if r.split()[-1].startswith("hyperlu_mf_")]
subprocess.run(['objcopy',*[f'--redefine-sym={n}=old_{n}' for n in names],
                out/'old.o',out/'renamed.o'],check=True)
subprocess.run([*cc,out/'paired.c',base/'hyperlu_analyze.c',out/'fused.c',
                out/'renamed.o',base/'lib/libhyperlu.a','-ldl','-lm','-pthread',
                '-Wl,--wrap=hyperlu_mf_factor_serial','-o',out/'paired'],check=True)
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
with (out/'paired.csv').open('w') as f:
    print('matrix,step,pass,variant,wall_ms,cpu_ms,residual',file=f,flush=True)
    for line in (out/'mf.list').read_text().splitlines():
        (out/'one.list').write_text(line+'\n')
        subprocess.run([out/'paired','hyperlu',out/'one.list','1','10','1e-6','1e-8','refactor'],
                       stderr=f,check=True)
