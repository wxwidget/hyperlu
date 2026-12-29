/* The unit step diverges for A=4I and anchor I. The least-squares
 * step length is 1/4 and solves the problem in one correction. */
#include <time.h>
#include "test_common.h"
#include "mm_loader.h"
#include "correction.h"
#include "x02.h"

static void check_step(int complex_input)
{
    _uint_t ap[] = {0, 1}, ai[] = {0};
    int row[] = {0, 1}, col[] = {0};
    double anchor[] = {1, 0}, ax[] = {4, 0}, b[] = {8, -4};
    double x[2] = {0}, work[10] = {0};
    SSMat a = {.n=1, .nnz=1, .is_cplx=complex_input, .ap=row, .ai=col, .ax=ax};
    IHyperLU solver = NULL;
    CHECK(HyperLU_Initialize(&solver, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Analyze(solver, 1, anchor, ai, ap,
                          complex_input ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL,
                          NULL, NULL, NULL, NULL) == 0);
    CHECK(HyperLU_Factorize(solver, anchor, 1) == 0);
    CHECK(try_correction(solver, &a, b, x, work, work+4, 1, 1e-8) == -1);
    x[0] = x[1] = 0;
    CHECK(try_x02(solver, &a, b, x, work, work+4, 1, 1e-8) == 1);
    CHECK(x[0] == 2 && (!complex_input || x[1] == -1));
    ax[0] = 0;
    CHECK(try_x02(solver, &a, b, x, work, work+4, 1, 1e-8) == -1);
    ax[0] = NAN;
    CHECK(try_x02(solver, &a, b, x, work, work+4, 1, 1e-8) == -1);
    CHECK(HyperLU_Free(solver) == 0);
}

int main(void)
{
    check_step(0);
    check_step(1);
    return 0;
}
