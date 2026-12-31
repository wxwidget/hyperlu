#include "hyperlu_internal.h"

/* Offline only. Prices and cuts are read after a successful refactorization. */
static void profile(const HyperLUContext *ctx)
{
    if (!ctx->fork_end)
        return;
    for (int phase = 0; phase < 2; ++phase)
        for (int t = 2; t <= 4; ++t)
        {
            const HyperluBranches *plan = phase ? ctx->solve_plan + t : ctx->numeric_plan + t;
            printf("PLAN,%s,%d,%d,%lu", phase ? "solve" : "numeric", t, plan->width,
                   (unsigned long)(ctx->n - plan->cut[plan->width]));
            for (int k = 0; k < 4; ++k)
                printf(",%lu", k < plan->width ? (unsigned long)(plan->cut[k + 1] - plan->cut[k]) : 0UL);
            puts("");
        }
}
