/* A compiled sparse elimination prefix followed by an independently ordered Schur complement. */
#include "hyperlu_internal.h"

void hyperlu_schur_free(HyperluSchurPlan *plan)
{
    if (!plan) return;
    if (plan->tail) HyperLU_Free(plan->tail);
    free(plan->l_ap); free(plan->u_ap); free(plan->diag);
    free(plan->l); free(plan->u); free(plan->updates); free(plan->seed);
    free(plan->tail_ap); free(plan->tail_ai); free(plan->tail_slot);
    free(plan->values); free(plan->seed_scale); free(plan->tail_values);
    free(plan->rhs); free(plan->solution);
    free(plan->analysis_values);
    free(plan);
}

static int schur_replay(HyperLUContext *ctx, const double *ax)
{
    HyperluSchurPlan *plan = ctx->schur;
    double *values = plan->values;
    memset(values, 0, (size_t)plan->slots * sizeof(*values));
    for (_uint_t p = 0; p < ctx->a_ap[ctx->n]; ++p)
        values[plan->seed[p]] = ax[p] * plan->seed_scale[p];

    const _uint_t *target = plan->updates;
    for (_uint_t k = 0; k < plan->prefix; ++k)
    {
        const double *u = values + plan->diag[k];
        _uint_t width = plan->u_ap[k + 1] - plan->u_ap[k];
        double magnitude = fabs(u[0]);
        double maxabs = 0.0;
        for (_uint_t j = 1; j <= width; ++j)
        {
            double a = fabs(u[j]);
            if (a > maxabs) maxabs = a;
        }
        if (!isfinite(magnitude) || !isfinite(maxabs) ||
            magnitude <= DBL_MIN || magnitude < 1e-12 * maxabs)
        {
            ctx->stat[18] = (double)ctx->row_perm[k];
            return HYPERLU_ERR_NUM_SINGULAR;
        }
        double inv = 1.0 / u[0];
        for (_uint_t i = plan->l_ap[k]; i < plan->l_ap[k + 1]; ++i)
        {
            double l = values[plan->l[i].slot] *= inv;
            for (_uint_t j = 1; j <= width; ++j)
            {
                _uint_t dst = *target++;
                values[dst] -= l * u[j];
            }
        }
    }

    for (_uint_t p = 0; p < plan->tail_nnz; ++p)
        plan->tail_values[p] = values[plan->tail_slot[p]];
    return HYPERLU_OK;
}

int hyperlu_schur_prepare(HyperLUContext *ctx, const double *ax)
{
    HyperluSchurPlan *plan = ctx->schur;
    plan->values = malloc((size_t)plan->slots * sizeof(*plan->values));
    plan->seed_scale = malloc(ctx->nnz * sizeof(*plan->seed_scale));
    plan->tail_values = malloc((size_t)plan->tail_nnz * sizeof(*plan->tail_values));
    plan->rhs = malloc((size_t)ctx->n * sizeof(*plan->rhs));
    plan->solution = malloc((size_t)ctx->n * sizeof(*plan->solution));
    if (!plan->values || !plan->seed_scale || !plan->tail_values || !plan->rhs || !plan->solution)
        return HYPERLU_ERR_OOM;

    for (_uint_t row = 0; row < ctx->n; ++row)
        for (_uint_t p = ctx->a_ap[row]; p < ctx->a_ap[row + 1]; ++p)
            plan->seed_scale[p] = ctx->row_scale[row] * ctx->col_scale[ctx->a_ai[p]];
    int rc = schur_replay(ctx, ax);
    if (rc != HYPERLU_OK) return rc;

    double *cfg = NULL;
    const double *stats = NULL;
    rc = HyperLU_Initialize(&plan->tail, &cfg, &stats, NULL);
    if (rc != HYPERLU_OK) return rc;
    HyperLUContext *tail = (HyperLUContext *)plan->tail;
    tail->disable_schur = 1;
    tail->disable_btf = 1;
    memcpy(cfg, ctx->cfg, sizeof(ctx->cfg));
    rc = HyperLU_Analyze(plan->tail, ctx->n - plan->prefix, plan->tail_values,
                        plan->tail_ai, plan->tail_ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL);
    if (rc == HYPERLU_OK)
    {
        ctx->stat[3] += stats[3];
        ctx->stat[4] += stats[4];
        ctx->stat[5] = stats[5];
        /* The matching is tied to Analyze, but Factorize may receive changed
         * values through the same pointer. Keep an owned snapshot to check. */
        size_t bytes = ctx->nnz * sizeof(*ax);
        plan->analysis_values = malloc(bytes);
        if (plan->analysis_values) memcpy(plan->analysis_values, ax, bytes);
        return HYPERLU_OK;
    }
    return rc;
}

void hyperlu_schur_destroy_threads(HyperLUContext *ctx)
{
    if (ctx->schur && ctx->schur->tail &&
        ((HyperLUContext *)ctx->schur->tail)->threads_created)
        HyperLU_DestroyThreads(ctx->schur->tail);
}

void hyperlu_schur_copy_affinity(HyperLUContext *ctx)
{
    if (!ctx->schur || !ctx->schur->tail || !ctx->workers) return;
    HyperLUContext *tail = (HyperLUContext *)ctx->schur->tail;
    if (!tail->workers) return;
    for (int i = 0; i < tail->pool_size && i < ctx->pool_size; ++i)
    {
        cpu_set_t affinity;
        if (pthread_getaffinity_np(ctx->workers[i].handle, sizeof(affinity), &affinity) == 0)
            pthread_setaffinity_np(tail->workers[i].handle, sizeof(affinity), &affinity);
    }
}

int hyperlu_schur_factor(HyperLUContext *ctx, const double *ax, int threads, int refactor)
{
    HyperluSchurPlan *plan = ctx->schur;
    HyperLUContext *tail = (HyperLUContext *)plan->tail;
    int rc;
    ctx->factorized = 0;
    ctx->use_flat_lu = 0;
    plan->exported = 0;
    ctx->det_valid = 0;
    int reuse_prefix = !refactor && plan->analysis_values &&
                       memcmp(plan->analysis_values, ax, ctx->nnz * sizeof(*ax)) == 0;
    free(plan->analysis_values);
    plan->analysis_values = NULL;
    if (!reuse_prefix)
    {
        rc = schur_replay(ctx, ax);
        if (rc != HYPERLU_OK) return rc;
    }

    if (threads > 1 && !tail->threads_created)
    {
        rc = HyperLU_CreateThreads(plan->tail, ctx->pool_size);
        if (rc != HYPERLU_OK) return rc;
    }
    if (threads > 1) hyperlu_schur_copy_affinity(ctx);
    tail->cfg[1] = ctx->cfg[1];
    tail->cfg[2] = ctx->cfg[2];
    tail->cfg[13] = ctx->cfg[13];
    rc = refactor ? HyperLU_ReFactorize(plan->tail, plan->tail_values, threads)
                  : HyperLU_Factorize(plan->tail, plan->tail_values, threads);
    if (rc != HYPERLU_OK)
    {
        if (tail->stat[18] >= 0.0 && tail->stat[18] < tail->n)
            ctx->stat[18] = (double)ctx->row_perm[plan->prefix + (_uint_t)tail->stat[18]];
        return rc;
    }

    plan->factored_once = 1;
    ctx->factorized = 1;
    ctx->active_threads = tail->active_threads;
    ctx->num_levels = tail->num_levels;
    ctx->need_full_factor_flag = 0;
    ctx->nnz_l = tail->nnz_l + plan->prefix + plan->l_ap[plan->prefix];
    ctx->nnz_u = tail->nnz_u + plan->prefix + plan->u_ap[plan->prefix];
    ctx->stat[8] = (double)(ctx->nnz_l + ctx->nnz_u - ctx->n);
    ctx->stat[9] = (double)ctx->nnz_l;
    ctx->stat[10] = (double)ctx->nnz_u;
    ctx->stat[12] = tail->stat[12];
    ctx->stat[13] = tail->stat[13];
    ctx->stat[refactor ? 15 : 14] += 1.0;
    ctx->stat[17] = 4.0;
    ctx->total_factor_flops = tail->total_factor_flops + 2.0 * (double)plan->update_count
                            + (double)plan->l_ap[plan->prefix];
    ctx->solve_flops = tail->solve_flops + plan->prefix
                      + 2.0 * ((double)plan->l_ap[plan->prefix] + plan->u_ap[plan->prefix]);
    ctx->last_factor_nnz = ctx->nnz_l + ctx->nnz_u - ctx->n;
    if (ctx->first_factor_nnz == 0) ctx->first_factor_nnz = ctx->last_factor_nnz;
    return HYPERLU_OK;
}

static void schur_sync_tail(HyperLUContext *tail)
{
    if (tail->mf_dirty)
    {
        if (tail->mf_is_ext) hyperlu_mf_sync_real_ext_to_flat(tail);
        else hyperlu_mf_sync_to_flat_lu(tail);
    }
    if (tail->sn_dirty) hyperlu_sync_sn_to_flat_u(tail);
}

int hyperlu_schur_solve(HyperLUContext *ctx, const double *b, double *x, int transpose)
{
    HyperluSchurPlan *p = ctx->schur;
    _uint_t n = ctx->n, prefix = p->prefix;
    double *rhs = p->rhs, *solution = p->solution;
    const double *val = p->values;
    IHyperLU tail = p->tail;
    int rc;
    if (!transpose)
    {
        for (_uint_t k = 0; k < n; ++k)
        {
            _uint_t row = ctx->row_perm[k];
            rhs[k] = b[row] * ctx->row_scale[row];
        }
        for (_uint_t k = 0; k < prefix; ++k)
            for (_uint_t i = p->l_ap[k]; i < p->l_ap[k + 1]; ++i)
                rhs[p->l[i].vertex] -= val[p->l[i].slot] * rhs[k];

        rc = HyperLU_Solve(tail, rhs + prefix, solution + prefix);
        if (rc != HYPERLU_OK) return rc;
        for (_uint_t k = prefix; k > 0; )
        {
            --k;
            double v = rhs[k];
            for (_uint_t i = p->u_ap[k]; i < p->u_ap[k + 1]; ++i)
                v -= val[p->u[i].slot] * solution[p->u[i].vertex];
            solution[k] = v / val[p->diag[k]];
        }
        for (_uint_t k = 0; k < n; ++k)
        {
            _uint_t col = ctx->col_perm[k];
            x[col] = solution[k] * ctx->col_scale[col];
        }
    }
    else
    {
        for (_uint_t k = 0; k < n; ++k)
        {
            _uint_t col = ctx->col_perm[k];
            rhs[k] = b[col] * ctx->col_scale[col];
        }
        for (_uint_t k = 0; k < prefix; ++k)
        {
            solution[k] = rhs[k] / val[p->diag[k]];
            for (_uint_t i = p->u_ap[k]; i < p->u_ap[k + 1]; ++i)
                rhs[p->u[i].vertex] -= val[p->u[i].slot] * solution[k];
        }
        HyperLUContext *tc = (HyperLUContext *)tail;
        /* Ensure the standard solve buffers also exist for a transpose-first use. */
        if (!tc->solve_y)
        {
            tc->solve_y = hyperlu_malloc(tc, (size_t)tc->n * sizeof(*tc->solve_y));
            if (!tc->solve_y) return HYPERLU_ERR_OOM;
        }
        schur_sync_tail(tc);
        rc = hyperlu_solve_trans_real(tc, rhs + prefix, solution + prefix);
        if (rc != HYPERLU_OK) return rc;
        for (_uint_t k = prefix; k > 0; )
        {
            --k;
            for (_uint_t i = p->l_ap[k]; i < p->l_ap[k + 1]; ++i)
                solution[k] -= val[p->l[i].slot] * solution[p->l[i].vertex];
        }
        for (_uint_t k = 0; k < n; ++k)
        {
            _uint_t row = ctx->row_perm[k];
            x[row] = solution[k] * ctx->row_scale[row];
        }
    }
    return HYPERLU_OK;
}

void hyperlu_schur_permutations(HyperLUContext *ctx, _uint_t *row, _uint_t *col)
{
    HyperluSchurPlan *plan = ctx->schur;
    HyperLUContext *tail = (HyperLUContext *)plan->tail;
    _uint_t p = plan->prefix;
    if (row)
    {
        memcpy(row, ctx->row_perm, (size_t)p * sizeof(*row));
        for (_uint_t k = 0; k < tail->n; ++k) row[p + k] = ctx->row_perm[p + tail->row_perm[k]];
    }
    if (col)
    {
        memcpy(col, ctx->col_perm, (size_t)p * sizeof(*col));
        for (_uint_t k = 0; k < tail->n; ++k) col[p + k] = ctx->col_perm[p + tail->col_perm[k]];
    }
}

static double schur_tail_row_scale(const HyperLUContext *tail, _uint_t k)
{
    const double rs = tail->row_scale[tail->row_perm[k]];
    return rs * (tail->dyn_rscale ? tail->dyn_rscale[k] : 1.0);
}

int hyperlu_schur_export(HyperLUContext *ctx)
{
    HyperluSchurPlan *plan = ctx->schur;
    if (plan->exported) return HYPERLU_OK;
    HyperLUContext *tail = (HyperLUContext *)plan->tail;
    schur_sync_tail(tail);

    _uint_t n = ctx->n, prefix = plan->prefix;
    size_t lnz = ctx->nnz_l - n, unz = ctx->nnz_u;
    if (lnz >= HYPERLU_EMPTY || unz >= HYPERLU_EMPTY) return HYPERLU_ERR_INT32_OVERFLOW;
    _uint_t *la = calloc((size_t)n + 1, sizeof(*la));
    _uint_t *ua = malloc(((size_t)n + 1) * sizeof(*ua));
    _uint_t *li = malloc((lnz ? lnz : 1) * sizeof(*li));
    _uint_t *ui = malloc(unz * sizeof(*ui));
    double *lv = malloc((lnz ? lnz : 1) * sizeof(*lv));
    double *uv = malloc(unz * sizeof(*uv));
    _uint_t *cursor = malloc((size_t)n * sizeof(*cursor));
    if (!la || !ua || !li || !ui || !lv || !uv || !cursor)
    {
        free(la); free(ua); free(li); free(ui); free(lv); free(uv); free(cursor);
        return HYPERLU_ERR_OOM;
    }

    for (_uint_t i = 0; i < plan->l_ap[prefix]; ++i)
    {
        _uint_t row = plan->l[i].vertex;
        if (row >= prefix) row = prefix + tail->row_inv[row - prefix];
        la[row + 1]++;
    }
    for (_uint_t k = 0; k < tail->n; ++k)
        la[prefix + k + 1] += tail->lu_l_ap[k + 1] - tail->lu_l_ap[k];
    for (_uint_t k = 0; k < n; ++k) la[k + 1] += la[k];
    memcpy(cursor, la, (size_t)n * sizeof(*cursor));

    ua[0] = 0;
    for (_uint_t k = 0; k < prefix; ++k)
    {
        for (_uint_t i = plan->l_ap[k]; i < plan->l_ap[k + 1]; ++i)
        {
            _uint_t row = plan->l[i].vertex;
            if (row >= prefix) row = prefix + tail->row_inv[row - prefix];
            _uint_t pos = cursor[row]++;
            li[pos] = k;
            lv[pos] = plan->values[plan->l[i].slot];
        }
        _uint_t pos = ua[k];
        ui[pos] = k;
        uv[pos++] = plan->values[plan->diag[k]];
        for (_uint_t i = plan->u_ap[k]; i < plan->u_ap[k + 1]; ++i)
        {
            _uint_t col = plan->u[i].vertex;
            if (col >= prefix) col = prefix + tail->col_to_step[col - prefix];
            ui[pos] = col;
            uv[pos++] = plan->values[plan->u[i].slot];
        }
        ua[k + 1] = pos;
    }
    for (_uint_t k = 0; k < tail->n; ++k)
    {
        /* Remove the tail's private equilibration so the exported factors use
         * the parent solver's row and column scales uniformly. */
        double rs = schur_tail_row_scale(tail, k);
        _uint_t pos = cursor[prefix + k];
        for (_uint_t i = tail->lu_l_ap[k]; i < tail->lu_l_ap[k + 1]; ++i)
        {
            _uint_t col = tail->lu_l_ai[i];
            li[pos] = col + prefix;
            lv[pos++] = tail->lu_l_ax[i] * (schur_tail_row_scale(tail, col) / rs);
        }
        pos = ua[prefix + k];
        for (_uint_t i = tail->lu_u_ap[k]; i < tail->lu_u_ap[k + 1]; ++i)
        {
            _uint_t col = tail->lu_u_ai[i];
            ui[pos] = col + prefix;
            uv[pos++] = (tail->lu_u_ax[i] / rs) / tail->col_scale[tail->piv_col[col]];
        }
        ua[prefix + k + 1] = pos;
    }

    free(cursor);
    free(ctx->lu_l_ap); free(ctx->lu_l_ai); free(ctx->lu_l_ax);
    free(ctx->lu_u_ap); free(ctx->lu_u_ai); free(ctx->lu_u_ax);
    ctx->lu_l_ap = la; ctx->lu_l_ai = li; ctx->lu_l_ax = lv;
    ctx->lu_u_ap = ua; ctx->lu_u_ai = ui; ctx->lu_u_ax = uv;
    ctx->flat_l_cap = lnz; ctx->flat_u_cap = unz;
    ctx->flat_alloc_bytes = 2 * ((size_t)n + 1) * sizeof(_uint_t) +
                            ((lnz ? lnz : 1) + unz) * (sizeof(_uint_t) + sizeof(double));
    ctx->use_flat_lu = 1;
    plan->exported = 1;
    return HYPERLU_OK;
}

int hyperlu_schur_determinant(HyperLUContext *ctx, double *coef, double *exponent)
{
    HyperluSchurPlan *plan = ctx->schur;
    double tail_coef, tail_exp;
    int rc = HyperLU_Determinant(plan->tail, &tail_coef, &tail_exp);
    if (rc != HYPERLU_OK) return rc;
    if (tail_coef == 0.0)
    {
        *coef = *exponent = 0.0;
        return HYPERLU_OK;
    }
    double sign = (tail_coef < 0.0 ? -1.0 : 1.0) * ctx->perm_parity;
    double power = log10(fabs(tail_coef)) + tail_exp;
    for (_uint_t k = 0; k < plan->prefix; ++k)
    {
        double pivot = plan->values[plan->diag[k]];
        if (pivot < 0.0) sign = -sign;
        power += log10(fabs(pivot));
    }
    for (_uint_t k = 0; k < ctx->n; ++k)
        power -= log10(ctx->row_scale[k]) + log10(ctx->col_scale[k]);
    *exponent = floor(power);
    *coef = sign * pow(10.0, power - *exponent);
    return HYPERLU_OK;
}

size_t hyperlu_schur_memory(HyperLUContext *ctx)
{
    HyperluSchurPlan *p = ctx->schur;
    if (!p) return 0;
    _size_t tail = 0;
    if (p->tail) HyperLU_MemoryUsage(p->tail, &tail);
    size_t reuse = p->analysis_values ? ctx->nnz * sizeof(*p->analysis_values) : 0;
    return sizeof(*p) + tail + reuse + (p->l_capacity + p->u_capacity) * sizeof(*p->l)
           + (3 * (size_t)p->n + 2 + (p->n - p->prefix) + 1 + 2 * (size_t)p->tail_nnz
              + ctx->nnz + p->update_capacity) * sizeof(_uint_t)
           + ((size_t)p->slots + ctx->nnz + p->tail_nnz + 2 * (size_t)p->n) * sizeof(double);
}
