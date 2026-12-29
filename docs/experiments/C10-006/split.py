"""Serial cross-check. Record numeric API and solve time independently."""
from pathlib import Path
import sys

src=Path("benchmarks/bench_solver_workflow.c").read_text()
before='            rc = numeric(solver, cktso, ax, threads, step && reuse);'
assert src.count(before)==1
src=src.replace(before,'''            double begin_numeric = ss_now_sec();
'''+before+'''
            double end_numeric = ss_now_sec();''')
anchor='                           : HyperLU_Solve(solver, rhs, x);'
assert src.count(anchor)==1
src=src.replace(anchor,anchor+r'''
                double end_solve = ss_now_sec();
                if (step)
                    fprintf(stderr,"%s,%d,%.9f,%.9f\n",m->name,step,
                            1000*(end_numeric-begin_numeric),1000*(end_solve-end_numeric));''')
Path(sys.argv[1]).write_text(src)
