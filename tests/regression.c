#include "test_common.h"

static void changed_values_and_pattern(int threads)
{
    /* Two identical directed SCC patterns, with asymmetric numeric values
     * and an off-block dependency. The second analysis removes that edge. */
    const _uint_t ai[] = {0, 1, 0, 1, 0, 2, 3, 2, 3};
    const _uint_t first_ap[] = {0, 2, 4, 7, 9};
    const _uint_t second_ap[] = {0, 2, 4, 6, 8};
    const double expected[] = {1, -2, 3, -4};
    IHyperLU solver = NULL;
    double *cfg;
    CHECK(HyperLU_Initialize(&solver, &cfg, NULL, NULL) == 0);
    if (threads > 1) CHECK(HyperLU_CreateThreads(solver, threads) == 0);
    cfg[13] = 0;
    for (int pattern = 0; pattern < 2; ++pattern)
    {
        const _uint_t *ap = pattern ? second_ap : first_ap;
        _uint_t ai_without_edge[] = {0, 1, 0, 1, 2, 3, 2, 3};
        const _uint_t *col = pattern ? ai_without_edge : ai;
        double ax[9], rhs[4];
        for (int step = 0; step <= 10; ++step)
        {
            for (_uint_t row = 0; row < 4; ++row)
            {
                rhs[row] = 0;
                for (_uint_t p = ap[row]; p < ap[row + 1]; ++p)
                {
                    ax[p] = (row == col[p] ? 8.0 : -0.125 * (p + 1)) *
                            (1.0 + 0.01 * step * (p + 1));
                    rhs[row] += ax[p] * expected[col[p]];
                }
            }
            if (!step)
            {
                CHECK(HyperLU_Analyze(solver, 4, ax, col, ap, MATRIX_ROW_REAL,
                                     NULL, NULL, NULL, NULL) == 0);
                CHECK(HyperLU_Factorize(solver, ax, threads) == 0);
            }
            else
                CHECK(HyperLU_ReFactorize(solver, ax, threads) == 0);
            CHECK(HyperLU_Solve(solver, rhs, NULL) == 0);
            check_vector(rhs, expected, 4);
        }
    }
    CHECK(HyperLU_Free(solver) == 0);
}

static void rebuild_after_singular_update(void)
{
    const _uint_t ap[] = {0, 2, 4}, ai[] = {0, 1, 0, 1};
    const double initial[] = {4, 1, 2, 5}, singular[] = {0, 0, 0, 0};
    const double updated[] = {0, 1, 2, 5}, expected[] = {1, 2};
    double rhs[] = {2, 12};
    IHyperLU solver = NULL;
    CHECK(HyperLU_Initialize(&solver, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Analyze(solver, 2, initial, ai, ap, MATRIX_ROW_REAL,
                         NULL, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Factorize(solver, initial, 1) == 0);
    CHECK(HyperLU_ReFactorize(solver, singular, 1) < 0);
    CHECK(HyperLU_Factorize(solver, updated, 1) == 0);
    CHECK(HyperLU_Solve(solver, rhs, NULL) == 0);
    check_vector(rhs, expected, 2);
    CHECK(HyperLU_Free(solver) == 0);
}

int main(void)
{
    changed_values_and_pattern(1);
    changed_values_and_pattern(2);
    changed_values_and_pattern(4);
    rebuild_after_singular_update();
    puts("regression tests passed");
    return EXIT_SUCCESS;
}
