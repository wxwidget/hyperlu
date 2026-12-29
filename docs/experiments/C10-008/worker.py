"""Change only the coefficient generator and cfg[24] in isolated workers."""
from pathlib import Path
import sys

out = Path(sys.argv[1])
src = Path('benchmarks/bench_solver_workflow.c').read_text()
a = src.index('            for (size_t p = 0; p < m->nnz; ++p)')
b = src.index('            if (!correct)',a)
src = src[:a]+'''            size_t p = (size_t)step * 104729 % m->nnz;
            if (width != 1 || !ax[p]) abort();
            ax[p] *= 1 + perturb * (1 + p % 7);
'''+src[b:]
anchor = '            cfg[3] = threads'
assert src.count(anchor) == 1
for variant in ['full','local']:
    worker = src.replace(anchor, f'            cfg[24] = {int(variant=="local")};\n'+anchor)
    (out/(variant+'-worker.c')).write_text(worker)
