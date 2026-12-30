/* White-box tests for C10-017. Substitute scores, retain the real candidate
 * ownership, fallback loop and original-slot tie breaking. */
#define hyperlu_run_ordering_candidate mock_order
#include "hyperlu_analyze.c"
#include "test_common.h"
#undef hyperlu_run_ordering_candidate

enum
{
    N = 65536
};
static _uint_t ap[N + 1], perm[N];
static int calls[10], failed;
static double fill[10], work[10];

int mock_order(HyperLUContext *ctx, HyperluOrderCand *c)
{
    int id = c->method;
    CHECK(++calls[id] == 1);
    if (failed == id)
        return c->status = HYPERLU_ERR_OOM;
    c->perm = calloc(ctx->par_order_n, sizeof(*c->perm));
    CHECK(c->perm);
    c->perm[0] = id;
    c->pred_nnz = fill[id];
    c->pred_flops = work[id] * fill[id];
    return c->status = HYPERLU_OK;
}

static void evaluate(HyperLUContext *ctx, int expected, int probes)
{
    static const int methods[] = {ORDERING_AMDF, ORDERING_AMO3, ORDERING_AMO2, ORDERING_AMM};
    memset(calls, 0, sizeof(calls));
    HyperluOrderCand c = select_order(ctx, N, ap, NULL, 16, methods, 4, perm, 0);
    CHECK(c.method == expected && perm[0] == (_uint_t)expected);
    CHECK(!ctx->par_order_cands && !ctx->par_order_count);
    int count = 0;
    for (int i = 0; i < 10; ++i)
        count += calls[i];
    CHECK(count == probes);
}

int main(void)
{
    HyperLUContext ctx = {0};
    ctx.n = N;
    ctx.cfg[3] = ORDERING_BEST_SEQUENTIAL;
    ap[N] = 4 * N;
    for (int i = 0; i < 10; ++i)
    {
        fill[i] = 8 * N;
        work[i] = 64;
    }
    work[ORDERING_AMO2] = 32;
    evaluate(&ctx, ORDERING_AMO2, 1);
    work[ORDERING_AMO2] = 64;
    evaluate(&ctx, ORDERING_AMO3, 2);
    work[ORDERING_AMO2] = 225;
    work[ORDERING_AMO3] = 200;
    evaluate(&ctx, ORDERING_AMO3, 2);
    work[ORDERING_AMO2] = 226;
    evaluate(&ctx, ORDERING_AMDF, 4);
    work[ORDERING_AMO2] = work[ORDERING_AMO3] = 257;
    evaluate(&ctx, ORDERING_AMDF, 4);
    fill[ORDERING_AMO2] = 40 * N;
    work[ORDERING_AMO2] = 10;
    evaluate(&ctx, ORDERING_AMO2, 4);
    fill[ORDERING_AMO2] = 8 * N;
    failed = ORDERING_AMO2;
    evaluate(&ctx, ORDERING_AMDF, 4);
    failed = 0;
    ctx.cfg[27] = -1;
    evaluate(&ctx, ORDERING_AMO2, 4);
    ctx.cfg[27] = 0;
    ctx.is_complex = 1;
    evaluate(&ctx, ORDERING_AMO2, 4);
    ctx.is_complex = 0;
    ctx.cfg[22] = -1;
    evaluate(&ctx, ORDERING_AMDF, 4);
    ctx.cfg[22] = 0;
    ap[N] = 6 * N + 2;
    evaluate(&ctx, ORDERING_AMO2, 4);
    puts("ordering screen tests passed");
    return EXIT_SUCCESS;
}
