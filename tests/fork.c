/* Two chains meeting at a single border. The natural ordering fixes the
 * expected cut. A third chain link across the cut removes all parallelism. */
#include "hyperlu_internal.h"
#include "test_common.h"

enum
{
    M = 65536,
    N = 2 * M + 1
};
static _uint_t ap[N + 1], ai[4 * N], diag[N];
static double ax[4 * N], rhs[N], exact[N], out[N];

static void assemble(int bridge, double shift)
{
    _uint_t p = 0;
    for (_uint_t i = 0; i < N; ++i)
        exact[i] = (int)(i % 11) - 5;
    for (_uint_t i = 0; i < N; ++i)
    {
        ap[i] = p;
        if (i == N - 1)
            ai[p++] = M - 1;
        if (i && (bridge || i != M))
            ai[p++] = i - 1;
        diag[i] = p;
        ai[p++] = i;
        if (i < N - 1 && (bridge || i != M - 1))
            ai[p++] = i + 1;
        if (i == M - 1)
            ai[p++] = N - 1;
        rhs[i] = 0;
        for (_uint_t q = ap[i]; q < p; ++q)
        {
            ax[q] = ai[q] == i ? 4 + shift : -0.25;
            rhs[i] += ax[q] * exact[ai[q]];
        }
    }
    ap[N] = p;
}

/* C10-023. Four equal chains have a known optimal contiguous split.
 * Each connects to the final row, which must stay outside the workers. */
static void check_four_chains(void)
{
    enum
    {
        W = M / 2
    };
    if (sysconf(_SC_NPROCESSORS_ONLN) < 2)
        return;
    IHyperLU solver = NULL;
    double *cfg;
    CHECK(HyperLU_Initialize(&solver, &cfg, NULL, NULL) == HYPERLU_OK);
    CHECK(HyperLU_CreateThreads(solver, 4) == HYPERLU_OK);
    HyperLUContext *ctx = (HyperLUContext *)solver;
    cfg[3] = ORDERING_NATURAL;
    cfg[13] = cfg[23] = 0;
    _uint_t p = 0;
    for (_uint_t i = 0; i < N; ++i)
    {
        ap[i] = p;
        if (i == N - 1)
        {
            for (_uint_t j = 1; j <= 4; ++j)
                ai[p++] = j * W - 1;
        }
        else if (i % W)
            ai[p++] = i - 1;
        diag[i] = p;
        ai[p++] = i;
        if (i < N - 1)
            ai[p++] = (i + 1) % W ? i + 1 : N - 1;
        exact[i] = (int)(i % 7) - 3;
    }
    ap[N] = p;
    for (int step = 0; step < 5; ++step)
    {
        for (_uint_t i = 0; i < N; ++i)
        {
            rhs[i] = 0;
            for (_uint_t q = ap[i]; q < ap[i + 1]; ++q)
            {
                ax[q] = q == diag[i] ? 6 + step : -0.5;
                rhs[i] += ax[q] * exact[ai[q]];
            }
        }
        if (!step)
        {
            CHECK(HyperLU_Analyze(solver, N, ax, ai, ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) ==
                  HYPERLU_OK);
            CHECK(HyperLU_Factorize(solver, ax, 1) == HYPERLU_OK);
            CHECK(ctx->fork_end == N - 1);
            CHECK(ctx->numeric_plan[4].width == 4 && ctx->solve_plan[4].width == 4);
            for (_uint_t j = 0; j <= 4; ++j)
                CHECK(ctx->numeric_plan[4].cut[j] == j * W && ctx->solve_plan[4].cut[j] == j * W);
            ax[diag[3 * W]] = 0;
            CHECK(HyperLU_ReFactorize(solver, ax, 4) == HYPERLU_ERR_NUM_SINGULAR);
            CHECK(ctx->stat[18] == 3 * W && !ctx->branch_job);
            continue;
        }
        const int requests[] = {0, 4, 2, 3, 4};
        CHECK(HyperLU_ReFactorize(solver, ax, requests[step]) == HYPERLU_OK);
        if (step == 4)
        {
            CHECK(HyperLU_DestroyThreads(solver) == HYPERLU_OK);
            CHECK(HyperLU_CreateThreads(solver, 2) == HYPERLU_OK);
        }
        CHECK(HyperLU_Solve(solver, rhs, NULL) == HYPERLU_OK);
        check_vector(rhs, exact, N);
        CHECK(!ctx->branch_job);
    }
    CHECK(HyperLU_Free(solver) == HYPERLU_OK);
}

/* C10-025. Start from a known flat pattern. The first case swaps two local
 * columns. The second can only pivot into the shared border. */
static void check_dynamic(int border)
{
    IHyperLU solver = NULL;
    double *cfg;
    CHECK(HyperLU_Initialize(&solver, &cfg, NULL, NULL) == HYPERLU_OK);
    CHECK(HyperLU_CreateThreads(solver, 2) == HYPERLU_OK);
    HyperLUContext *ctx = (HyperLUContext *)solver;
    cfg[3] = ORDERING_NATURAL;
    cfg[13] = cfg[18] = cfg[23] = 0;
    assemble(0, 0);
    /* Exact cancellation after eliminating the first entry. Factorize
     * receives different values, so the probe cannot supply any factors. */
    ax[diag[1]] = 0.015625;
    CHECK(HyperLU_Analyze(solver, N, ax, ai, ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == HYPERLU_OK);
    CHECK(!ctx->has_sym_lu);
    CHECK(ctx->early_plan.width == 2 && ctx->early_plan.cut[1] == M);
    ax[diag[1]] = 4;
    _uint_t i = border ? M - 1 : M;
    ax[diag[i]] = 0;
    if (border)
        ax[diag[i] - 1] = 0;
    rhs[i] = 0;
    for (_uint_t q = ap[i]; q < ap[i + 1]; ++q)
        rhs[i] += ax[q] * exact[ai[q]];
    CHECK(HyperLU_Factorize(solver, ax, 2) == HYPERLU_OK);
    CHECK(ctx->static_piv_failed && !ctx->branch_job);
    CHECK(ctx->active_threads == (border ? 1 : 2));
    CHECK(ctx->piv_col[i] == (border ? N - 1 : M + 1));
    CHECK(HyperLU_Solve(solver, rhs, out) == HYPERLU_OK);
    check_vector(out, exact, N);
    CHECK(HyperLU_ReFactorize(solver, ax, 2) == HYPERLU_OK);
    CHECK(HyperLU_Solve(solver, rhs, out) == HYPERLU_OK);
    check_vector(out, exact, N);
    CHECK(HyperLU_Free(solver) == HYPERLU_OK);
}

/* C10-027. Two irreducible tridiagonal blocks with a one-way coupling.
 * F belongs to solve. It must not serialize numeric replay. */
static void check_btf_replay(void)
{
    enum
    {
        V = 32768
    };
    IHyperLU solver = NULL;
    double *cfg;
    CHECK(HyperLU_Initialize(&solver, &cfg, NULL, NULL) == HYPERLU_OK);
    CHECK(HyperLU_CreateThreads(solver, 4) == HYPERLU_OK);
    HyperLUContext *ctx = (HyperLUContext *)solver;
    cfg[3] = ORDERING_AMD;
    cfg[23] = 0;
    _uint_t p = 0;
    for (_uint_t i = 0; i < V; ++i)
    {
        ap[i] = p;
        if (i)
            ai[p++] = i - 1;
        diag[i] = p;
        ai[p++] = i;
        if (i + 1 != V / 2 && i + 1 < V)
            ai[p++] = i + 1;
        exact[i] = (int)(i % 9) - 4;
    }
    ap[V] = p;
    for (int step = 0; step < 9; ++step)
    {
        for (_uint_t i = 0; i < V; ++i)
        {
            rhs[i] = 0;
            for (_uint_t q = ap[i]; q < ap[i + 1]; ++q)
            {
                ax[q] = q == diag[i] ? 5 + step : -0.25 - step * 0.01;
                rhs[i] += ax[q] * exact[ai[q]];
            }
        }
        if (!step)
        {
            CHECK(HyperLU_Analyze(solver, V, ax, ai, ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) ==
                  HYPERLU_OK);
            CHECK(HyperLU_Factorize(solver, ax, 1) == HYPERLU_OK);
            CHECK(ctx->btf_f_nnz == 1 && ctx->btf_rows && !ctx->fork_end);
            for (_uint_t i = 0; i < V; ++i)
            {
                CHECK(ctx->btf_rows[i] < V);
                diag[ctx->btf_rows[i]] = i;
            }
            for (_uint_t k = 0; k < V; ++k)
            {
                CHECK(ctx->btf_rows[diag[k]] == k);
                for (_uint_t q = ctx->lu_l_ap[k]; q < ctx->lu_l_ap[k + 1]; ++q)
                {
                    _uint_t j = ctx->lu_l_ai[q];
                    CHECK(diag[j] < diag[k]);
                    if (diag[k] < ctx->btf_plan.cut[2])
                        CHECK((diag[j] < ctx->btf_plan.cut[1]) == (diag[k] < ctx->btf_plan.cut[1]));
                }
            }
            for (_uint_t i = 0; i < V; ++i)
                diag[i] = ap[i] + (i != 0);
        }
        else
        {
            cfg[12] = step == 3;
            if (step >= 7)
            {
                CHECK(ctx->btf_samples == (unsigned)(step - 3));
                /* Exercise both choices without relying on clock noise. */
                ctx->btf_best[0] = step == 7 ? 1 : 3;
                ctx->btf_best[1] = 2;
            }
            CHECK(HyperLU_ReFactorize(solver, ax, step == 2 ? 1 : 4) == HYPERLU_OK);
            const int expected[] = {0, 2, 1, 2, 1, 2, 1, 1, 2};
            CHECK(ctx->active_threads == expected[step]);
            CHECK(!ctx->branch_job);
        }
        CHECK(HyperLU_Solve(solver, rhs, out) == HYPERLU_OK);
        check_vector(out, exact, V);
        if (step == 1)
        {
            _uint_t r = ctx->row_perm[ctx->btf_rows[0]];
            for (_uint_t q = ap[r]; q < ap[r + 1]; ++q)
                ax[q] = 0;
            cfg[13] = 0;
            CHECK(HyperLU_ReFactorize(solver, ax, 2) == HYPERLU_ERR_NUM_SINGULAR);
            cfg[13] = 1;
            CHECK(ctx->btf_samples == 1);
            CHECK(ctx->stat[18] == r && !ctx->branch_job);
        }
    }
    CHECK(HyperLU_Free(solver) == HYPERLU_OK);
}

int main(void)
{
    IHyperLU solver = NULL;
    double *cfg;
    CHECK(HyperLU_Initialize(&solver, &cfg, NULL, NULL) == HYPERLU_OK);
    CHECK(HyperLU_CreateThreads(solver, 2) == HYPERLU_OK);
    HyperLUContext *ctx = (HyperLUContext *)solver;
    cfg[3] = ORDERING_NATURAL;
    cfg[5] = 1;
    cfg[23] = 0;
    for (int bridge = 0; bridge <= 1; ++bridge)
    {
        assemble(bridge, 0);
        cfg[13] = bridge ? 1 : 0;
        CHECK(HyperLU_Analyze(solver, N, ax, ai, ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) ==
              HYPERLU_OK);
        CHECK(!ctx->early_plan.width);
        CHECK(HyperLU_Factorize(solver, ax, 1) == HYPERLU_OK);
        if (!bridge)
        {
            CHECK(ctx->fork_cut == M && ctx->fork_end == 2 * M);
            /* First pivot of either branch has no incoming contribution. */
            for (int i = 0; i <= M; i += M)
            {
                ax[diag[i]] = 0;
                CHECK(HyperLU_ReFactorize(solver, ax, 2) == HYPERLU_ERR_NUM_SINGULAR);
                CHECK(ctx->stat[18] == i);
                ax[diag[i]] = 4;
            }
            /* After both workers finish, the shared border can still fail. */
            for (_uint_t q = ap[N - 1]; q < ap[N]; ++q)
                ax[q] = 0;
            CHECK(HyperLU_ReFactorize(solver, ax, 2) == HYPERLU_ERR_NUM_SINGULAR);
            CHECK(ctx->stat[18] == N - 1);
        }
        else
            CHECK(!ctx->fork_end);
        for (int t = 1; t <= 4; ++t)
        {
            assemble(bridge, 0.125 * t);
            CHECK(HyperLU_ReFactorize(solver, ax, t % 2 + 1) == HYPERLU_OK);
            if (!bridge)
                CHECK(ctx->active_threads == t % 2 + 1);
            CHECK(HyperLU_Solve(solver, rhs, out) == HYPERLU_OK);
            check_vector(out, exact, N);
            CHECK(HyperLU_Solve(solver, rhs, NULL) == HYPERLU_OK);
            check_vector(rhs, exact, N);
            CHECK(!ctx->fork_rhs && !ctx->fork_x);
        }
    }
    CHECK(HyperLU_Free(solver) == HYPERLU_OK);
    check_four_chains();
    check_dynamic(0);
    check_dynamic(1);
    check_btf_replay();
    puts("parallel branch tests passed");
    return EXIT_SUCCESS;
}
