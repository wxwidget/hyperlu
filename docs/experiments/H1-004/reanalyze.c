/* Exercise the public API across changing structures on a persistent pool.
 * The same compressed input represents A in CSR and its transpose in CSC.
 * Rebuild b for the expected solution after every change of numeric values. */
#include "hyperlu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_system(IHyperLU solver, double *cfg, int mode, int column, int repeated)
{
    enum { size = 540, n = 2 * size };
    _uint_t ap[n + 1], ai[4 * n], row[n], col[n];
    double ax[4 * n], rhs[n], x[n];
    _uint_t count = 0;
    ap[0] = 0;
    for (_uint_t i = 0; i < n; ++i)
    {
        row[i] = col[i] = n - i - 1;
        if (i)
        {
            ai[count] = i - 1;
            ax[count++] = -1;
        }
        ai[count] = i;
        ax[count++] = 6 + i % 3;
        if (i + 1 < n && (!repeated || i + 1 != size))
        {
            ai[count] = i + 1;
            ax[count++] = -0.5;
        }
        ap[i + 1] = count;
    }
    cfg[3] = mode;
    int rc = HyperLU_Analyze(solver, n, ax, ai, ap, column ? MATRIX_COLUMN_REAL : MATRIX_ROW_REAL,
                             row, col, NULL, NULL);
    if (rc) return rc;
    for (int change = 0; change < 2; ++change)
    {
        if (change) ax[0] += 0.25;
        for (int i = 0; i < n; ++i) rhs[i] = 0;
        for (int i = 0; i < n; ++i)
            for (_uint_t p = ap[i]; p < ap[i + 1]; ++p)
            {
                _uint_t r = column ? ai[p] : (_uint_t)i;
                _uint_t c = column ? (_uint_t)i : ai[p];
                rhs[r] += ax[p] * (1 + c % 7);
            }
        rc = change ? HyperLU_ReFactorize(solver, ax, 4) : HyperLU_Factorize(solver, ax, 4);
        if (rc) return rc;
        rc = HyperLU_Solve(solver, rhs, change ? NULL : x);
        if (rc) return rc;
        for (int i = 0; i < n; ++i)
            if (!(fabs((change ? rhs[i] : x[i]) - (1 + i % 7)) < 1e-10)) return -1000;
    }
    return 0;
}

int main(void)
{
    IHyperLU solver;
    double *cfg;
    if (HyperLU_Initialize(&solver, &cfg, NULL, NULL)) return EXIT_FAILURE;
    int rc = HyperLU_CreateThreads(solver, 4);
    for (int mode = ORDERING_NATURAL; !rc && mode <= ORDERING_AMDF; ++mode)
        for (int column = 0; !rc && column <= 1; ++column)
            for (int repeated = 0; !rc && repeated <= 1; ++repeated)
            {
                rc = check_system(solver, cfg, mode, column, repeated);
                if (rc) fprintf(stderr, "mode %d column %d repeated %d error %d\n",
                                mode, column, repeated, rc);
            }
    HyperLU_Free(solver);
    return rc ? EXIT_FAILURE : EXIT_SUCCESS;
}
