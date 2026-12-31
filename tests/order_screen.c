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

    /* C10-021. Pool workers are compiled separately and use real ordering.
     * Every clique has a path of cost 43 + 25 + 11 + 1, independent of
     * the number of disconnected copies. Test both slot directions. */
    IHyperLU solver = NULL;
    double *cfg;
    CHECK(HyperLU_Initialize(&solver, &cfg, NULL, NULL) == HYPERLU_OK);
    CHECK(HyperLU_CreateThreads(solver, 2) == HYPERLU_OK);
    HyperLUContext *pool = (HyperLUContext *)solver;
    pool->has_static_scale = 1;
    cfg[3] = ORDERING_BEST_PARALLEL;
    const int reverse[] = {ORDERING_AMO3, ORDERING_AMO2, ORDERING_AMDF};
    for (int pass = 0; pass < 3; ++pass)
    {
        cfg[27] = pass == 2 ? -1 : 0;
        result = select_order(pool, M, ptr, col, 16, pass ? reverse : methods, pass ? 3 : 2, order, 1);
        CHECK(result.span == (pass == 2 ? 0 : 80));
        CHECK(result.pred_flops == 7 * M && result.pred_nnz == 3 * M);
        CHECK(!pool->par_order_cands && !pool->par_order_count);
        free(result.parent);
    }
    /* C10-024. Exactly 64 leaves in a 16384-vertex graph pass the
     * threshold. Isolated vertices do not count as leaves. */
    static _uint_t offsets[M + 1];
    for (int i = 0; i < M; ++i)
        offsets[i + 1] = offsets[i] + (i < 63);
    CHECK(!has_leaf_fringe(M, offsets));
    offsets[M]++;
    CHECK(has_leaf_fringe(M, offsets));

    /* A K5 with one leaf falls below the one-fifth wave threshold.
     * Two leaves pass. A rejected trial must restore the parallel pair. */
    enum
    {
        G = 7 * 3000
    };
    static _uint_t row_ptr[G + 1], column[4 * G], permutation[G];
    for (_uint_t width = 6; width <= 7; ++width)
    {
        _uint_t len = 0, n = width * 3000;
        for (_uint_t i = 0; i < n; ++i)
        {
            row_ptr[i] = len;
            _uint_t root = i - i % width;
            if (i >= root + 5)
                column[len++] = root;
            else
            {
                _uint_t limit = root + (i == root ? width : 5);
                for (_uint_t j = root; j < limit; ++j)
                    if (j != i)
                        column[len++] = j;
            }
        }
        row_ptr[n] = len;
        cfg[27] = 0;
        result = select_order(pool, n, row_ptr, column, 16, methods, 2, permutation, 0);
        if (width == 6)
            CHECK(result.method != HYPERLU_ORD_CONTRACT && result.span > 0);
        else
        {
            CHECK(result.method == HYPERLU_ORD_CONTRACT);
            CHECK(result.pred_nnz == len && result.pred_flops == 64 * 3000);
            /* C10-026. Only the BTF path lowers the size threshold.
             * The prefix contains whole copies, so no edge crosses it. */
            for (int copies = 146; copies <= 147; ++copies)
            {
                for (int block = 0; block <= 1; ++block)
                {
                    for (int full = 0; full <= 1; ++full)
                    {
                        cfg[27] = -full;
                        HyperluOrderCand small = select_order(pool, 7 * copies, row_ptr, column, 16,
                                                              methods, 2, permutation, block);
                        int reduced = copies == 147 && block && !full;
                        CHECK((small.method == HYPERLU_ORD_CONTRACT) == reduced);
                        CHECK(small.pred_nnz == row_ptr[7 * copies]);
                        CHECK(small.pred_flops == 64 * copies);
                        free(small.parent);
                    }
                }
            }
        }
        free(result.parent);
        cfg[27] = -1;
        result = select_order(pool, n, row_ptr, column, 16, methods, 2, permutation, 0);
        CHECK(result.method != HYPERLU_ORD_CONTRACT && result.span == 0);
        free(result.parent);
    }

    /* One dense component hidden among isolated nodes passes the initial
     * density filter but exceeds the 192 work/entry limit. All three
     * methods tie, so only a full fallback can return the first slot. */
    enum
    {
        V = 32768,
        K = 384
    };
    static _uint_t row[V + 1], col_dense[K * (K - 1)], output[V];
    _uint_t used = 0;
    for (_uint_t i = 0; i < V; ++i)
    {
        row[i] = used;
        if (i < K)
            for (_uint_t j = 0; j < K; ++j)
                if (i != j)
                    col_dense[used++] = j;
    }
    row[V] = used;
    cfg[27] = 0;
    const int fallback[] = {ORDERING_AMDF, ORDERING_AMO2, ORDERING_AMO3};
    result = select_order(pool, V, row, col_dense, V, fallback, 3, output, 1);
    CHECK(result.method == ORDERING_AMDF && result.pred_flops > 192 * result.pred_nnz);
    CHECK(!pool->par_order_cands && !pool->par_order_count);
    free(result.parent);
    CHECK(HyperLU_Free(solver) == HYPERLU_OK);

    /* More work but a shorter critical path wins with four workers. */
    HyperluOrderCand a = {.pred_flops = 100, .span = 90};
    HyperluOrderCand b = {.pred_flops = 120, .span = 40};
    CHECK(parallel_order_score(&a, 10, 1) < parallel_order_score(&b, 10, 1));
    CHECK(parallel_order_score(&a, 10, 4) > parallel_order_score(&b, 10, 4));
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
