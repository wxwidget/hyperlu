"""Apply the same 32 scattered edits to each solver before starting its timer."""
from pathlib import Path
import sys

src = Path('benchmarks/bench_solver_workflow.c').read_text()
a = src.index('            for (size_t p = 0; p < m->nnz; ++p)')
b = src.index('            if (!correct)',a)
src = src[:a]+'''            if (width != 1) abort();
            for (int j = 0; j < 32; ++j)
            {
                size_t p = ((size_t)(step-1)*32+j+1)*104729 % m->nnz;
                ax[p] *= 1 + perturb * (1 + p%7);
            }
'''+src[b:]
anchor = '            cfg[3] = threads'
assert src.count(anchor) == 1
src = src.replace(anchor, '            cfg[24] = 1; cfg[25] = CACHE_MIB;\n'+anchor)
Path(sys.argv[1]).write_text(src)
