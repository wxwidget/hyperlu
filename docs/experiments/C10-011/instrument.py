"""Inject a benchmark-only patch consumer at the snapshot boundary."""
from pathlib import Path
import sys

src = Path('hyperlu_mf_real.c').read_text()
anchor = '    int local = eligible && mf_mark_updates(p, ax, ctx->nnz);'
assert src.count(anchor) == 1
Path(sys.argv[1]).write_text(src.replace(anchor, '''
    int local = 0;
    if (eligible)
    {
        double start = ss_now_sec();
        if (!use_patch) local = mf_mark_updates(p, ax, ctx->nnz);
        else
        {
            /* Synthetic assembler supplies unique, absolute CSR writes.
             * Fail closed on unsupported input. No hidden fallback. */
            memset(p->changed, 0, p->nsn);
            for (int j = 0; j < edit_count; ++j)
            {
                size_t pos = edits[j].pos;
                CHECK(pos < ctx->nnz && p->task[pos] != HYPERLU_EMPTY);
                if (!memcmp(p->previous + pos, &edits[j].value, sizeof(double))) continue;
                p->previous[pos] = edits[j].value;
                _uint_t s = p->task[pos];
                while (s != HYPERLU_EMPTY && !p->changed[s])
                {
                    p->changed[s] = 1;
                    s = p->sns[s].parent;
                }
            }
            ax = p->previous;
            local = 1;
        }
        mark_ms = 1000 * (ss_now_sec() - start);
        CHECK(local);
    }
'''))

# Measure the current CSC gather separately. In the prototype the private
# canonical snapshot is both the assembly input and the BTF update source.
api = Path('hyperlu_api.c').read_text()
i = api.index('    apply_input_ax(ctx, ax, &csr_ax);', api.index('int HyperLU_ReFactorize('))
j = api.index('\n',i)
api = api[:i]+'''    if (use_patch) csr_ax = ((HyperluMFPlan *)ctx->mf_plan)->previous;
    else
    {
        double start = ss_now_sec();
        apply_input_ax(ctx, ax, &csr_ax);
        gather_ms = 1000 * (ss_now_sec() - start);
    }''' + api[j:]
Path(sys.argv[1]).with_name('api.c').write_text(api)
