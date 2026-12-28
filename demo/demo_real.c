#include <stdio.h>
#include <stdlib.h>
#include "hyperlu.h"

#ifdef _WIN32
#pragma comment(lib, "hyperlu.lib")
#endif

int main()
{
    /* A = [4 1 0; 2 5 1; 0 1 3], b = [6 15 11]. The solution is [1 2 3]. */
    const _uint_t row_ptr[] = {0, 2, 5, 7};
    const _uint_t col_index[] = {0, 1, 0, 1, 2, 1, 2};
    const double values[] = {4, 1, 2, 5, 1, 1, 3};
    double rhs[] = {6, 15, 11};
    double x[3];
    IHyperLU solver = NULL;
    const char *error = NULL;
    const char *stage = "initialize";
    int status = HyperLU_Initialize(&solver, NULL, NULL, &error);
    if (!status)
    {
        stage = "analyze";
        status = HyperLU_Analyze(solver, 3, values, col_index, row_ptr, MATRIX_ROW_REAL,
                                 NULL, NULL, NULL, NULL);
    }
    if (!status)
    {
        stage = "factorize";
        status = HyperLU_FactorizeMatrix(solver, values, 1);
    }
    if (!status)
    {
        stage = "solve";
        status = HyperLU_Solve(solver, rhs, x);
    }

    if (status)
        fprintf(stderr, "%s failed (%d)%s%s\n", stage, status,
                error && *error ? ": " : "", error && *error ? error : "");
    else
        printf("x = [%g, %g, %g]\n", x[0], x[1], x[2]);
    if (solver) HyperLU_Free(solver);
    return status ? EXIT_FAILURE : EXIT_SUCCESS;
}
