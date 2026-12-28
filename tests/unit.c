#include "test_common.h"

static void real_system(_matrix_type_t format)
{
    const _uint_t ap[] = {0, 2, 5, 7}, ai[] = {0, 1, 0, 1, 2, 1, 2};
    const double csr[] = {4, 1, 2, 5, 1, 1, 3};
    const double csc[] = {4, 2, 1, 5, 1, 1, 3};
    const double expected[] = {1, 2, 3}, original_rhs[] = {6, 15, 11};
    const double *ax = format == MATRIX_ROW_REAL ? csr : csc;
    double rhs[] = {6, 15, 11}, solution[3];
    IHyperLU solver = NULL;
    CHECK(HyperLU_Initialize(&solver, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Solve(solver, rhs, solution) < 0);
    CHECK(HyperLU_Analyze(solver, 3, ax, ai, ap, format, NULL, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Solve(solver, rhs, solution) < 0);
    CHECK(HyperLU_Factorize(solver, ax, 1) == 0);
    CHECK(HyperLU_Solve(solver, rhs, solution) == 0);
    check_vector(solution, expected, 3);
    check_vector(rhs, original_rhs, 3);
    CHECK(HyperLU_Solve(solver, rhs, NULL) == 0);
    check_vector(rhs, expected, 3);
    CHECK(HyperLU_Free(solver) == 0);
}

static void complex_system(void)
{
    const _uint_t ap[] = {0, 2, 3}, ai[] = {0, 1, 1};
    const double ax[] = {2, 1, 1, -1, 3, -2};
    const double expected[] = {1, 2, 2, -1};
    double rhs[] = {1, 2, 4, -7};
    IHyperLU solver = NULL;
    CHECK(HyperLU_Initialize(&solver, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Analyze(solver, 2, ax, ai, ap, MATRIX_ROW_COMPLEX,
                         NULL, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Factorize(solver, ax, 1) == 0);
    CHECK(HyperLU_Solve(solver, rhs, NULL) == 0);
    check_vector(rhs, expected, 4);
    CHECK(HyperLU_Free(solver) == 0);
}

static void invalid_patterns(void)
{
    const _uint_t ap[] = {0, 1, 2}, invalid[] = {0, 2}, singular[] = {0, 0};
    const double ax[] = {2, 3};
    IHyperLU solver = NULL;
    CHECK(HyperLU_Initialize(&solver, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Analyze(solver, 2, ax, invalid, ap, MATRIX_ROW_REAL,
                         NULL, NULL, NULL, NULL) < 0);
    CHECK(HyperLU_Analyze(solver, 2, ax, singular, ap, MATRIX_ROW_REAL,
                         NULL, NULL, NULL, NULL) < 0);
    CHECK(HyperLU_Free(solver) == 0);
}

int main(void)
{
    real_system(MATRIX_ROW_REAL);
    real_system(MATRIX_COLUMN_REAL);
    complex_system();
    invalid_patterns();
    puts("unit tests passed");
    return EXIT_SUCCESS;
}
