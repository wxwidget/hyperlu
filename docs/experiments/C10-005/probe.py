"""Add an untimed storage audit to a private copy of the benchmark worker."""
import sys
from pathlib import Path

s = Path("benchmarks/bench_solver_workflow.c").read_text()
s = s.replace('#include "hyperlu.h"', '#include "hyperlu_mf_real.c"')
anchor = "        double residual = NAN;"
assert s.count(anchor) == 1
s = s.replace(anchor, r'''
        if (!step) {
            HyperLUContext *ctx = solver;
            if (!ctx->mf_dirty || ctx->mf_is_ext || ctx->is_complex) abort();
            HyperluMFPlan *p = ctx->mf_plan;
            size_t old = 0, copied = 0;
            for (_uint_t i = 0; i < p->nsn; ++i) {
                const HyperluMFSN *sn = p->sns+i;
                if (sn->is_spine) continue;
                size_t area = (size_t)sn->m * sn->m_ld;
                size_t end = sn->cb_offset;
                for (_uint_t k = 0; k < sn->nchild; ++k) {
                    const HyperluMFSN *ch = p->sns+p->children[sn->ch_off+k];
                    if (ch->cb_offset != end || ch->spine_cb) abort();
                    end += (size_t)ch->m * ch->m_ld;
                }
                if (end > p->max_sub_cb - 16) abort();
                /* The previous planner reserved both parent and children. */
                if (end+area > old) old = end+area;
                if (sn->spine_cb) copied += area;
            }
            fprintf(stderr,"%s,%zu,%zu,%zu\n",m->name,
                    (old+16)*sizeof(double),p->max_sub_cb*sizeof(double),copied*sizeof(double));
        }
'''+anchor)
Path(sys.argv[1]).write_text(s)
