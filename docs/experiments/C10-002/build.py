"""Inject the solution-only experiment before initialization in a worker copy."""
from pathlib import Path
import subprocess
import sys

out=Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=True)
source=Path("benchmarks/bench_solver_workflow.c").read_text()
source=source.replace('#include "correction.h"', '#include "correction.h"\n#include "ilu.h"')
source=source.replace('    double *history = NULL;', '''    Incomplete pre = {0};
    int anchor=0, iterative=correct && !m->is_cplx && threads==1;
    double *history = NULL;''')
start=source.index('    stage = "initialize";')
end=source.index('    SSMat current')
init=source[start:end]
source=source[:start]+source[end:]
source=source.replace('        int corrections = -1;', '''
        int corrections = -1;
        int gm = -3;
        if (iterative)
        {
            if (!step && build_ilu(&current, &pre)) gm=-2;
            else
            {
                for (size_t i=0; i<count; i++)
                {
                    if (step==0) { x[i]=0; continue; }
                    double last=x[i];
                    if (step>1)
                    {
                        double delta=last-history[i];
                        x[i]+=delta;
                        if (step>2) x[i]+=delta-(history[i]-history[count+i]);
                        history[count+i]=history[i];
                    }
                    history[i]=last;
                }
                gm=solve_ilu(&current,&pre,rhs,x,tolerance);
            }
            if (gm>=0) { rc=0; goto measured; }
            discard_ilu(&pre);
            iterative=0;
        }
        if (!solver)
        {
            anchor=step;
''' + init + '''
        }''')
source=source.replace('if (attempt && step)', 'if (attempt && step>anchor)').replace('step, tolerance);','step-anchor, tolerance);')
source=source.replace('else if (correct && step)', 'else if (correct && step>anchor)')
source=source.replace('        double ms =','        measured: ;\n        double ms =')
source=source.replace('        if (correct && step) fprintf', '''        if (gm!=-3) fprintf(stderr,"ILU,%d,%d\\n",step,gm);
        if (gm<0 && correct && step>anchor) fprintf''')
source=source.replace('    free(history);','    discard_ilu(&pre);\n    free(history);')
source=source.replace('    if (stage) printf("STEP,0,0,nan,%s,%d\\n", stage, rc);',
                      '    if (stage) printf("STEP,%d,0,nan,%s,%d\\n", anchor, stage, rc);')
(out/'candidate.c').write_text(source)
for name,src in [('candidate',out/'candidate.c'),('base','benchmarks/bench_solver_workflow.c')]:
    subprocess.run(['cc','-O3','-mfma','-mavx2','-Iinclude','-Ibenchmarks','-I'+str(Path(__file__).parent),
                    src,sys.argv[2],'-o',out/name,'-pthread','-lm','-ldl'], check=True)
