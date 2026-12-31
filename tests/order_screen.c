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

/* Compare the sum of wave costs with an independent full-graph count.
 * A long cycle forces recursion. A ladder adds cubic pivots and shared
 * neighbours. The complete graph has no eligible independent set. */
static void check_contraction(void)
{
    enum
    {
        M = 4096
    };
    static _uint_t ptr[M + 1], col[4 * M], order[M];
    static int seen[M];
    for (int kind = 0; kind < 3; ++kind)
    {
        _uint_t n = kind == 0 ? M : kind == 1 ? 32 : 5;
        _uint_t len = 0;
        memset(seen, 0, sizeof(seen));
        for (_uint_t i = 0; i < n; ++i)
        {
            ptr[i] = len;
            if (kind == 2)
            {
                for (_uint_t j = 0; j < n; ++j)
                    if (j != i)
                        col[len++] = j;
                continue;
            }
            col[len++] = (i + 1) % n;
            col[len++] = (i + n - 1) % n;
            if (kind == 1)
                col[len++] = (i + n / 2) % n;
        }
        ptr[n] = len;
        HyperluOrderCand c = {0};
        int ok = contract_order(0, n, ptr, col, 16, order, &c);
        CHECK(ok == (kind != 2));
        if (!ok)
            continue;
        CHECK(c.method == HYPERLU_ORD_CONTRACT);
        for (_uint_t i = 0; i < n; ++i)
        {
            CHECK(order[i] < n);
            CHECK(!seen[order[i]]);
            seen[order[i]] = 1;
        }
        double flops, nnz;
        _uint_t height;
        CHECK(hyperlu_estimate_ordering_cost(n, ptr, col, order, &height, &flops, &nnz) == HYPERLU_OK);
        CHECK(c.pred_nnz == nnz && c.pred_flops == flops);
    }
}

/* Repeated four-node cliques have exactly the minimum allowed average
 * degree. Each contributes degrees 3,2,1,0 regardless of tie breaking. */
static void check_dispatch(void)
{
    enum
    {
        M = 16384
    };
    static _uint_t ptr[M + 1], col[3 * M], order[M];
    static const int methods[] = {ORDERING_AMO2, ORDERING_AMO3};
    HyperLUContext ctx = {0};
    ctx.cfg[3] = ORDERING_BEST_SEQUENTIAL;
    ctx.has_static_scale = 1;
    for (_uint_t i = 0; i < M; ++i)
    {
        ptr[i] = 3 * i;
        for (_uint_t j = 1; j <= 3; ++j)
            col[3 * i + j - 1] = i ^ j;
    }
    ptr[M] = 3 * M;
    HyperluOrderCand result = select_order(&ctx, M, ptr, col, 16, methods, 2, order, 0);
    CHECK(result.method == HYPERLU_ORD_CONTRACT);
    CHECK(result.pred_flops == 7 * M && result.pred_nnz == 3 * M);
    CHECK(!calls[ORDERING_AMO2] && !calls[ORDERING_AMO3]);
    ctx.cfg[27] = -1;
    result = select_order(&ctx, M, ptr, col, 16, methods, 2, order, 0);
    CHECK(result.method != HYPERLU_ORD_CONTRACT);
    CHECK(calls[ORDERING_AMO2] && calls[ORDERING_AMO3]);
}

int main(void)
{
    check_contraction();
    check_dispatch();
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
