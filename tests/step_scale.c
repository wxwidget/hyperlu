/* C10-019. Exercise the public lifecycle, inspecting only the cached map. */
#include "hyperlu_internal.h"
#include "test_common.h"

enum
{
    N = 65536,
    WIDTH = 7
};
static _uint_t ap[N + 1], ai[WIDTH * N];
static double ax[WIDTH * N], rhs[N], exact[N];

static void run(IHyperLU solver, double *cfg, int csc, int scaled)
{
    HyperLUContext *ctx = (HyperLUContext *)solver;
    cfg[3] = ORDERING_NATURAL;
    cfg[23] = 0;
    cfg[5] = scaled;
    cfg[1] = 0.5;
    for (_uint_t i = 0; i < N; ++i)
        exact[i] = (int)(i % 9) - 4;

    /* A narrow network with distinct column scales. Swap two leading
     * coefficients on a full factorization to force a new pivot map. */
    _uint_t first = N;
    for (int step = 0; step < 4; ++step)
    {
        _uint_t nz = 0;
        memset(rhs, 0, sizeof(rhs));
        for (_uint_t i = 0; i < N; ++i)
        {
            ap[i] = nz;
            for (_uint_t j = i > 3 ? i - 3 : 0; j < N && j <= i + 3; ++j)
            {
                _uint_t row = csc ? j : i, col = csc ? i : j;
                _uint_t dominant = step >= 2 && row < 2 ? 1 - row : row;
                double value = (col == dominant ? 32.0 + step : -0.125) * (1 + col % 5);
                ai[nz] = j;
                ax[nz++] = value;
                rhs[row] += value * exact[col];
            }
        }
        ap[N] = nz;
        if (step == 0)
            CHECK(HyperLU_Analyze(solver, N, ax, ai, ap, csc ? MATRIX_COLUMN_REAL : MATRIX_ROW_REAL,
                                  NULL, NULL, NULL, NULL) == HYPERLU_OK);
        if (step % 2 == 0)
            CHECK(HyperLU_Factorize(solver, ax, 1) == HYPERLU_OK);
        else
            CHECK(HyperLU_ReFactorize(solver, ax, 1) == HYPERLU_OK);
        CHECK(!!ctx->step_scale == scaled);
        if (!step)
            first = ctx->col_perm[0];
        if (step >= 2)
            CHECK(first != ctx->col_perm[0]);
        if (scaled)
        {
            CHECK(ctx->col_scale[0] != ctx->col_scale[1]);
            for (_uint_t i = 0; i < N; ++i)
                CHECK(ctx->step_scale[i] == ctx->col_scale[ctx->col_perm[i]]);
        }
        CHECK(HyperLU_Solve(solver, rhs, NULL) == HYPERLU_OK);
        check_vector(rhs, exact, N);
    }
}

int main(void)
{
    IHyperLU solver = NULL;
    double *cfg;
    CHECK(HyperLU_Initialize(&solver, &cfg, NULL, NULL) == HYPERLU_OK);
    run(solver, cfg, 0, 1);
    run(solver, cfg, 1, 1);
    run(solver, cfg, 0, 0);
    CHECK(HyperLU_Free(solver) == HYPERLU_OK);
    puts("step scale tests passed");
    return EXIT_SUCCESS;
}
