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

/* A real tridiagonal graph fits the H1-007 work and fill budgets.
 * Exercise plan ownership across repeated Analyze and changed values. */
static void serial_order_probe(_uint_t n)
{
    enum { capacity = 65536 };
    static _uint_t ap[capacity + 1], ai[3 * capacity];
    static double ax[3 * capacity], rhs[capacity], expected[capacity];
    _uint_t nz = 0;
    CHECK(n > 0 && n <= capacity);
    IHyperLU solver = NULL;
    double *cfg;
    const double *stats;
    CHECK(HyperLU_Initialize(&solver, &cfg, &stats, NULL) == 0);
    cfg[3] = ORDERING_BEST_SEQUENTIAL;
    for (_uint_t i = 0; i < n; ++i)
    {
        ap[i] = nz;
        if (i) ai[nz++] = i-1;
        ai[nz++] = i;
        if (i+1 < n) ai[nz++] = i+1;
        expected[i] = 1;
    }
    ap[n] = nz;
    CHECK(cfg[27] == 0);
    for (int round = 0; round < 4; ++round)
    {
        cfg[27] = round == 3 ? -1 : round != 0;
        cfg[22] = round == 2 ? -1 : 0;
        for (int step = 0; step < 3; ++step)
        {
            for (_uint_t i = 0; i < n; ++i)
            {
                rhs[i] = 0;
                for (_uint_t j = ap[i]; j < ap[i+1]; ++j)
                {
                    ax[j] = ai[j] == i ? 5 + step : -1;
                    rhs[i] += ax[j];
                }
            }
            if (!step)
            {
                CHECK(HyperLU_Analyze(solver, n, ax, ai, ap, MATRIX_ROW_REAL,
                                      NULL, NULL, NULL, NULL) == 0);
                if (round == 1 || (!round && n == capacity))
                    CHECK(stats[16] == ORDERING_AMO2);
#ifdef HYPERLU_TRY_AMO2
                if (!round) CHECK(stats[16] == ORDERING_AMO2);
#endif
                CHECK(HyperLU_Factorize(solver, ax, 1) == 0);
            }
            else CHECK(HyperLU_ReFactorize(solver, ax, 1) == 0);
            CHECK(HyperLU_Solve(solver, rhs, NULL) == 0);
            check_vector(rhs, expected, n);
        }
    }
    CHECK(HyperLU_Free(solver) == 0);
}

/* A lower triangular chain has one SCC per row. Updating the complex
 * off-block entries exercises the CSR slot map as well as the diagonal. */
static void complex_block_updates(void)
{
    const _uint_t ap[] = {0, 1, 3, 5}, ai[] = {0, 0, 1, 1, 2};
    const double expected[] = {1, -1, 2, 1, -1, 2};
    IHyperLU solver = NULL;
    CHECK(HyperLU_Initialize(&solver, NULL, NULL, NULL) == 0);
    for (int step = 0; step < 4; ++step)
    {
        double ax[] = {4, 1, 1, -step, 5, 0, step, 1, 6, -1};
        double rhs[6] = {0};
        for (int i = 0; i < 3; ++i)
        {
            for (_uint_t p = ap[i]; p < ap[i + 1]; ++p)
            {
                const double *v = expected + 2 * ai[p];
                rhs[2 * i] += ax[2 * p] * v[0] - ax[2 * p + 1] * v[1];
                rhs[2 * i + 1] += ax[2 * p] * v[1] + ax[2 * p + 1] * v[0];
            }
        }
        if (!step)
        {
            CHECK(HyperLU_Analyze(solver, 3, ax, ai, ap, MATRIX_ROW_COMPLEX,
                                  NULL, NULL, NULL, NULL) == 0);
            CHECK(HyperLU_Factorize(solver, ax, 1) == 0);
        }
        else
        {
            CHECK(HyperLU_ReFactorize(solver, ax, 1) == 0);
        }
        CHECK(HyperLU_Solve(solver, rhs, NULL) == 0);
        check_vector(rhs, expected, 6);
    }
    CHECK(HyperLU_Free(solver) == 0);
}

int main(void)
{
    complex_block_updates();
    serial_order_probe(600);
    serial_order_probe(65536);
    changed_values_and_pattern(1);
    changed_values_and_pattern(2);
    changed_values_and_pattern(4);
    rebuild_after_singular_update();
    puts("regression tests passed");
    return EXIT_SUCCESS;
}
