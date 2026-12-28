/* Solution-only workload. Verify a changed RHS as well as coefficient drift,
 * and force a failed preconditioner on a matrix far from the anchor. */
#include <time.h>
#include "test_common.h"
#include "../benchmarks/mm_loader.h"
#include "../benchmarks/correction.h"

static void test_sequence(int complex_input)
{
    _uint_t ap[] = {0, 1, 2}, ai[] = {0, 1};
    int row[] = {0, 1, 2}, col[] = {0, 1};
    double initial[] = {2, 0, 4, 0};
    if (!complex_input) initial[1] = 4;
    double ax[4], x[4], b[4], scratch[12] = {0};
    int count = complex_input ? 4 : 2;
    SSMat a = {.n=2, .nnz=2, .is_cplx=complex_input, .ap=row, .ai=col, .ax=ax};
    IHyperLU solver = NULL;
    CHECK(HyperLU_Initialize(&solver, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Analyze(solver, 2, initial, ai, ap,
                          complex_input ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL,
                          NULL, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Factorize(solver, initial, 1) == 0);
    for (int step = 0; step <= 5; ++step)
    {
        for (int k = 0; k < count; ++k)
        {
            ax[k] = initial[k] * (step == 5 ? 10 : 1 + step * 1e-6);
            b[k] = k + 1 + step;
        }
        if (complex_input) ax[1] = step * 1e-6;
        if (!step) CHECK(HyperLU_Solve(solver, b, x) == 0);
        else
        {
            int n = try_correction(solver, &a, b, x, scratch, scratch + 2*count, step, 1e-8);
            if (step == 5)
            {
                CHECK(n == -1);
                CHECK(HyperLU_Factorize(solver, ax, 1) == 0);
                CHECK(HyperLU_Solve(solver, b, x) == 0);
            }
            else CHECK(n >= 0 && n <= 5);
        }
        CHECK(ss_calc_rel_res(&a, b, x) < 1e-8);
    }
    ax[0] = NAN;
    CHECK(!isfinite(correction_error(&a, b, x, scratch, 1e-8)));
    CHECK(HyperLU_Free(solver) == 0);
}

int main(void)
{
    test_sequence(0);
    test_sequence(1);
    puts("correction tests passed");
    return 0;
}
