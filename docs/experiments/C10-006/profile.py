"""Instrument only a generated serial worker. All timestamps are monotonic seconds."""
from pathlib import Path
import subprocess
import sys

out,base,source=map(Path,sys.argv[1:])
mf=source.read_text()
start=mf.index("static int mf_panel_and_copy(")
end=mf.index("/* Vectorized extend-add over rows",start)
part=mf[start:end]
assert part.count("mf_dgemm_sub(")==3
for i,anchor in enumerate(["0, F - b1, 0, F - b1, b1 - b0);","0, m, 0, m, klen);","0, sn->m, 0, sn->m, sn->bs - last_b0);"]):
    pos=part.index(anchor)+len(anchor)
    a=part.rindex("mf_dgemm_sub(",0,pos)
    part=part[:a]+"double tg=hyperlu_now_sec();\n"+part[a:pos]+f"\nphase[{int(i>0)}]+=hyperlu_now_sec()-tg;"+part[pos:]
part=part.replace("    memset(M, 0,", "    double ta=hyperlu_now_sec();\n    memset(M, 0,")
part=part.replace("    rc = mf_panel_and_copy(", "    double tp=hyperlu_now_sec(); phase[2]+=tp-ta;\n    rc = mf_panel_and_copy(")
for line in part.splitlines():
    if 'rc = mf_panel_and_copy(' in line:
        part=part.replace(line,line+'\n    phase[3]+=hyperlu_now_sec()-tp;')
mf=mf[:start]+'static double phase[4];\n'+part+mf[end:]
(out/'timed.c').write_text(mf)
src=Path('benchmarks/bench_solver_workflow.c').read_text()
src=src.replace('#include "hyperlu.h"','#include "timed.c"')
src=src.replace('        if (corrections < 0)\n','        memset(phase,0,sizeof phase); double ts=0;\n        if (corrections < 0)\n')
src=src.replace('stage = "solve";','ts=ss_now_sec(); stage = "solve";')
src=src.replace('        double residual = NAN;',r'''        if (step) {
            double ref=1000*(ts-start);
            fprintf(stderr,"%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",m->name,step,ref,
                 ms-ref,1000*phase[2],1000*(phase[3]-phase[0]),1000*phase[0],1000*phase[1]);
        }
        double residual = NAN;''')
(out/'worker.c').write_text(src)
subprocess.run(['cc','-O3','-mfma','-mavx2','-DHYPERLU_TRY_AMO2','-DHYPERLU_SHORTLIST',
                '-I.','-Iinclude','-Ibenchmarks',out/'worker.c',base/'hyperlu_analyze.c',
                base/'lib/libhyperlu.a','-ldl','-lm','-pthread','-o',out/'probe'],check=True)
with (out/'profile.csv').open('w') as f:
    print('matrix,step,refactor,solve,assembly,panel_copy,inner_gemm,final_gemm',file=f,flush=True)
    for line in (out/'mf.list').read_text().splitlines():
        (out/'one.list').write_text(line+'\n')
        subprocess.run([out/'probe','hyperlu',out/'one.list','1','3','1e-6','1e-8','refactor'],stderr=f,check=True)
