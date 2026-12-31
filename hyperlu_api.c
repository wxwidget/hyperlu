/*
 * hyperlu_api.c
 *
 * Top-level HYPERLU 202110 compatible public C API:
 *   HyperLU_Initialize, HyperLU_Free, HyperLU_Analyze,
 *   HyperLU_Factorize, HyperLU_ReFactorize, HyperLU_FactorizeMatrix.
 */

#include "hyperlu_internal.h"

static void set_default_cfg(_double_t cfg[HYPERLU_CFG_LEN])
{
    memset(cfg, 0, HYPERLU_CFG_LEN * sizeof(_double_t));
    cfg[0]  = 0.0;     /* timer disabled */
    cfg[1]  = 0.001;   /* partial pivoting threshold */
    cfg[2]  = 0.0;     /* blocked wait */
    cfg[3]  = 2.0;     /* ORDERING_BEST_PARALLEL */
    cfg[4]  = 10.0;    /* dense row threshold factor */
    cfg[5]  = 0.0;     /* static scaling disabled */
    cfg[6]  = 4.0;     /* memory pre-alloc factor */
    cfg[7]  = 1.5;     /* memory growth factor */
    cfg[8]  = 80.0;    /* supernode cols */
    cfg[9]  = 4.0;     /* supernode init rows */
    cfg[10] = 8.0;     /* pipeline param */
    cfg[11] = 0.95;    /* load balance param */
    cfg[12] = 0.0;     /* dynamic scaling disabled */
    cfg[13] = 1.0;     /* auto serial/parallel control */
    cfg[14] = 3.0;     /* max refinement iterations */
    cfg[15] = 1e-10;   /* refinement residual threshold */
    cfg[16] = 1e12;    /* condition threshold */
    cfg[17] = 5.0;     /* refactor vs factor threshold */
    cfg[18] = 0.0;     /* pivot perturbation threshold */
    cfg[19] = 2.0;     /* GC threshold */
    cfg[20] = 0.0;     /* GC interval */
    cfg[21] = 0.0;     /* sparse b solving */
    cfg[22] = 0.0;     /* >=0: select ordering by flops, <0: by nnz */
    cfg[23] = 1.0;     /* new static pivoting */
}

int HyperLU_Initialize(
    IHyperLU *inst,
    _double_t **cfg,
    const _double_t **stat,
    const char **last_err)
{
    HyperLUContext *ctx;
    if (!inst) return HYPERLU_ERR_ARGUMENT;
    *inst = NULL;

    {
        void *mem = NULL;
        if (posix_memalign(&mem, 64, sizeof(HyperLUContext)) != 0 || !mem) return HYPERLU_ERR_OOM;
        ctx = (HyperLUContext *)mem;
        memset(ctx, 0, sizeof(HyperLUContext));
    }

    ctx->vptr = hyperlu_get_cpp_vtable();
    set_default_cfg(ctx->cfg);
    ctx->stat[29] = 20991231.0; /* no expiration */
    ctx->stat[30] = HYPERLU_CLEAN_BUILD_TIME;
    ctx->stat[31] = HYPERLU_CLEAN_VERSION;
    ctx->perm_parity = 1;
    hyperlu_arena_init(&ctx->serial_ws.arena, 256 * 1024);

    *inst = (IHyperLU)ctx;
    if (cfg) *cfg = ctx->cfg;
    if (stat) *stat = ctx->stat;
    if (last_err) *last_err = ctx->last_err;
    return HYPERLU_OK;
}

static void free_analysis_data(HyperLUContext *ctx)
{
    hyperlu_schur_free(ctx->schur);
    ctx->schur = NULL;
    free(ctx->a_ai);        ctx->a_ai = NULL;
    free(ctx->a_ap);        ctx->a_ap = NULL;
    free(ctx->a_ax);        ctx->a_ax = NULL;
    free(ctx->csc_to_csr);  ctx->csc_to_csr = NULL;
    free(ctx->ax_work);     ctx->ax_work = NULL;

    free(ctx->row_perm);      ctx->row_perm = NULL;
    free(ctx->col_perm);      ctx->col_perm = NULL;
    free(ctx->row_inv);       ctx->row_inv = NULL;
    free(ctx->col_inv);       ctx->col_inv = NULL;
    free(ctx->row_perm_init); ctx->row_perm_init = NULL;
    free(ctx->col_perm_init); ctx->col_perm_init = NULL;
    free(ctx->row_scale);     ctx->row_scale = NULL;
    free(ctx->col_scale);     ctx->col_scale = NULL;
    free(ctx->dyn_rscale);    ctx->dyn_rscale = NULL;

    free(ctx->piv_col);     ctx->piv_col = NULL;
    free(ctx->col_to_step); ctx->col_to_step = NULL;
    free(ctx->b_ai);        ctx->b_ai = NULL;
    free(ctx->b_ap);        ctx->b_ap = NULL;
    free(ctx->b_map);       ctx->b_map = NULL;
    free(ctx->b_step);      ctx->b_step = NULL;

    free(ctx->etree);       ctx->etree = NULL;
    free(ctx->row_level);   ctx->row_level = NULL;
    free(ctx->level_ptr);   ctx->level_ptr = NULL;
    free(ctx->level_rows);  ctx->level_rows = NULL;
    free(ctx->dep_head);    ctx->dep_head = NULL;
    free(ctx->dep_list);    ctx->dep_list = NULL;
    free(ctx->in_deg_init); ctx->in_deg_init = NULL;

    free(ctx->rows);        ctx->rows = NULL;
    free(ctx->diag_inv);    ctx->diag_inv = NULL;
    free(ctx->sym_prune);   ctx->sym_prune = NULL;
    free(ctx->par_row_done); ctx->par_row_done = NULL;

    hyperlu_free_supernodes(ctx);
    free(ctx->lu_l_ap);     ctx->lu_l_ap = NULL;
    free(ctx->lu_l_ai);     ctx->lu_l_ai = NULL;
    free(ctx->lu_l_ax);     ctx->lu_l_ax = NULL;
    free(ctx->lu_u_ap);     ctx->lu_u_ap = NULL;
    free(ctx->lu_u_ai);     ctx->lu_u_ai = NULL;
    free(ctx->lu_u_ax);     ctx->lu_u_ax = NULL;
    ctx->flat_l_cap = 0;
    ctx->flat_u_cap = 0;
    ctx->flat_alloc_bytes = 0;

    free(ctx->solve_y);     ctx->solve_y = NULL;
    free(ctx->solve_z);     ctx->solve_z = NULL;
    free(ctx->refine_r);    ctx->refine_r = NULL;
    free(ctx->refine_dx);   ctx->refine_dx = NULL;

    free(ctx->btf_ptr);     ctx->btf_ptr = NULL;
    free(ctx->btf_blk_of);  ctx->btf_blk_of = NULL;
    free(ctx->btf_f_ap);    ctx->btf_f_ap = NULL;
    free(ctx->btf_f_ai);    ctx->btf_f_ai = NULL;
    free(ctx->btf_f_step);  ctx->btf_f_step = NULL;
    free(ctx->btf_f_map);   ctx->btf_f_map = NULL;
    free(ctx->btf_f_ax);    ctx->btf_f_ax = NULL;
    ctx->btf_active = 0;
    ctx->btf_has_f = 0;
    ctx->btf_nblocks = 0;
    ctx->btf_f_nnz = 0;

    ctx->misc_mem_bytes = 0;
    ctx->analyzed = 0;
    ctx->factorized = 0;
    ctx->use_flat_lu = 0;
    ctx->fork_end = 0;
    ctx->early_plan.width = 0;
    ctx->has_sym_deps = 0;
}

int HyperLU_Free(IHyperLU inst)
{
    HyperLUContext *ctx = (HyperLUContext *)inst;
    if (!ctx) return HYPERLU_ERR_INVALID_HANDLE;

    HyperLU_DestroyThreads(inst);
    hyperlu_reset_factors(ctx);
    free_analysis_data(ctx);
    hyperlu_ws_destroy(&ctx->serial_ws);
    free(ctx);
    return HYPERLU_OK;
}

static int apply_input_ax(HyperLUContext *ctx, const _double_t *ax_in, const _double_t **out_csr_ax)
{
    if (!ctx->is_column_major)
    {
        *out_csr_ax = ax_in;
        return HYPERLU_OK;
    }
    if (!ctx->ax_work) return HYPERLU_ERR_OOM;
    {
        size_t i, nnz = ctx->nnz;
        if (ctx->is_complex)
        {
            for (i = 0; i < nnz; ++i)
            {
                _uint_t src = ctx->csc_to_csr[i];
                ctx->ax_work[2 * i]     = ax_in[2 * src];
                ctx->ax_work[2 * i + 1] = ax_in[2 * src + 1];
            }
        }
        else
        {
            for (i = 0; i < nnz; ++i)
                ctx->ax_work[i] = ax_in[ctx->csc_to_csr[i]];
        }
        *out_csr_ax = ctx->ax_work;
    }
    return HYPERLU_OK;
}

int HyperLU_Analyze(
    IHyperLU inst,
    _uint_t n,
    const _double_t ax[],
    const _uint_t ai[],
    const _uint_t ap[],
    _matrix_type_t mtype,
    _uint_t row_perm[],
    _uint_t col_perm[],
    _double_t row_scale[],
    _double_t col_scale[])
{
    HyperLUContext *ctx = (HyperLUContext *)inst;
    int ret, is_cplx, is_col, ord_mode, chosen_ord = ORDERING_NATURAL;
    size_t nnz = 0, i;
    double t0 = 0.0;
    _uint_t *sym_ap = NULL, *sym_ai = NULL;
    _uint_t *row_match = NULL, *col_match = NULL;
    _uint_t *ord_perm = NULL;
    _uint_t best_etree_h = 0;
    double best_flops = 0.0, best_nnz = 0.0;
    const _double_t *csr_ax = NULL;

    if (!ctx) return HYPERLU_ERR_INVALID_HANDLE;
    if (!ai || !ap) return HYPERLU_ERR_ARGUMENT;
    if (mtype < MATRIX_ROW_REAL || mtype > MATRIX_COLUMN_COMPLEX) return HYPERLU_ERR_ARGUMENT;

    is_cplx = (mtype == MATRIX_ROW_COMPLEX || mtype == MATRIX_COLUMN_COMPLEX);
    is_col  = (mtype == MATRIX_COLUMN_REAL || mtype == MATRIX_COLUMN_COMPLEX);

    ret = hyperlu_check_matrix(n, ax, ai, ap, is_cplx, &nnz, ctx->last_err, sizeof(ctx->last_err));
    if (ret != HYPERLU_OK) return ret;

    if (ctx->cfg[0] != 0.0) t0 = hyperlu_now_sec();

    /* Reset previous analysis */
    hyperlu_reset_factors(ctx);
    free_analysis_data(ctx);

    ctx->n = n;
    ctx->nnz = nnz;
    ctx->is_complex = is_cplx;
    ctx->is_column_major = is_col;
    ctx->stat[14] = 0.0;
    ctx->stat[15] = 0.0;

    if (n == 0)
    {
        ctx->analyzed = 1;
        return HYPERLU_OK;
    }

    /* Copy matrix pattern as CSR (convert CSC -> CSR with index map if column-major) */
    if (is_col)
    {
        ret = hyperlu_build_csc_to_csr_map(n, ap, ai, &ctx->a_ap, &ctx->a_ai, &ctx->csc_to_csr);
        if (ret != HYPERLU_OK) return ret;
        ctx->ax_work = (_double_t *)malloc((nnz ? nnz : 1) * (is_cplx ? 2 : 1) * sizeof(_double_t));
        if (!ctx->ax_work) return HYPERLU_ERR_OOM;
        if (ax) apply_input_ax(ctx, ax, &csr_ax);
        ctx->misc_mem_bytes += ((size_t)n + 1 + 2 * (nnz ? nnz : 1)) * sizeof(_uint_t) +
                               (nnz ? nnz : 1) * (is_cplx ? 2 : 1) * sizeof(_double_t);
    }
    else
    {
        ctx->a_ap = (_uint_t *)hyperlu_malloc(ctx, ((size_t)n + 1) * sizeof(_uint_t));
        ctx->a_ai = (_uint_t *)hyperlu_malloc(ctx, (nnz ? nnz : 1) * sizeof(_uint_t));
        if (!ctx->a_ap || !ctx->a_ai) return HYPERLU_ERR_OOM;
        memcpy(ctx->a_ap, ap, ((size_t)n + 1) * sizeof(_uint_t));
        if (nnz > 0) memcpy(ctx->a_ai, ai, nnz * sizeof(_uint_t));
        csr_ax = ax;
    }

    /* Allocate permutation, scaling, and row factor metadata */
    ctx->row_perm      = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->col_perm      = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->row_inv       = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->col_inv       = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->row_perm_init = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->col_perm_init = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->row_scale     = (_double_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_double_t));
    ctx->col_scale     = (_double_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_double_t));
    ctx->dyn_rscale    = (_double_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_double_t));
    ctx->piv_col       = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->col_to_step   = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->rows          = (HyperluRowFactor *)hyperlu_calloc(ctx, (size_t)n, sizeof(HyperluRowFactor));
    ctx->diag_inv      = (_double_t *)hyperlu_calloc(ctx, (size_t)n * (is_cplx ? 2 : 1), sizeof(_double_t));
    ctx->sym_prune     = (_uint_t *)hyperlu_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->par_row_done  = (_uint_t *)hyperlu_calloc(ctx, (size_t)n, sizeof(_uint_t));
    row_match          = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    col_match          = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    ord_perm           = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));

    if (!ctx->row_perm || !ctx->col_perm || !ctx->row_inv || !ctx->col_inv ||
        !ctx->row_perm_init || !ctx->col_perm_init || !ctx->row_scale || !ctx->col_scale ||
        !ctx->dyn_rscale || !ctx->piv_col || !ctx->col_to_step || !ctx->rows ||
        !ctx->diag_inv || !ctx->sym_prune || !ctx->par_row_done || !row_match || !col_match || !ord_perm)
    {
        free(row_match); free(col_match); free(ord_perm);
        return HYPERLU_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        ctx->row_scale[i] = 1.0;
        ctx->col_scale[i] = 1.0;
        ctx->dyn_rscale[i] = 1.0;
    }

    ord_mode = (int)ctx->cfg[3];

    if (ord_mode == ORDERING_USER && row_perm && col_perm)
    {
        /* Validate user permutation */
        _uint_t *seen_r = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        _uint_t *seen_c = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        if (!seen_r || !seen_c)
        { free(seen_r); free(seen_c); free(row_match); free(col_match); free(ord_perm); return HYPERLU_ERR_OOM; }
        for (i = 0; i < n; ++i)
        {
            if (row_perm[i] >= n || col_perm[i] >= n || seen_r[row_perm[i]] || seen_c[col_perm[i]])
            { free(seen_r); free(seen_c); free(row_match); free(col_match); free(ord_perm); return HYPERLU_ERR_ARGUMENT; }
            seen_r[row_perm[i]] = 1;
            seen_c[col_perm[i]] = 1;
            ctx->row_perm[i] = row_perm[i];
            ctx->col_perm[i] = col_perm[i];
        }
        free(seen_r); free(seen_c);
        chosen_ord = ORDERING_USER;
    }
    else
    {
        ret = hyperlu_discover_matching(ctx, csr_ax, row_match, col_match);
        if (ret == HYPERLU_OK &&
            !hyperlu_reduce_blocks(ctx, col_match, ord_perm, &chosen_ord, &best_flops, &best_nnz))
            ret = hyperlu_order_graph(ctx, csr_ax, col_match, ord_perm, &sym_ap, &sym_ai,
                                      &chosen_ord, &best_etree_h, &best_flops, &best_nnz);
        if (ret != HYPERLU_OK)
        {
            free(row_match); free(col_match); free(ord_perm);
            return ret;
        }

        /* Combine matching + symmetric ordering:
         * step k gets original column c = ord_perm[k] and matched original row r = col_match[c]. */
        for (i = 0; i < n; ++i)
        {
            _uint_t c = ord_perm[i];
            ctx->col_perm[i] = c;
            ctx->row_perm[i] = col_match[c];
        }
    }

    /* Finalize inverse maps and backup initial permutations */
    for (i = 0; i < n; ++i)
    {
        ctx->row_inv[ctx->row_perm[i]] = (_uint_t)i;
        ctx->col_inv[ctx->col_perm[i]] = (_uint_t)i;
        ctx->row_perm_init[i] = ctx->row_perm[i];
        ctx->col_perm_init[i] = ctx->col_perm[i];
        ctx->piv_col[i] = ctx->col_perm[i];
        ctx->col_to_step[ctx->col_perm[i]] = (_uint_t)i;
    }

    if (!ctx->schur)
    {
        ret = hyperlu_build_reordered_b(ctx);
        if (ret == HYPERLU_OK) ret = hyperlu_build_etree_and_levels(ctx, sym_ap, sym_ai);
    }
    hyperlu_compute_parity(ctx);

    /* Copy out optional permutation & scaling outputs */
    if (ord_mode != ORDERING_USER)
    {
        if (row_perm) memcpy(row_perm, ctx->row_perm, (size_t)n * sizeof(_uint_t));
        if (col_perm) memcpy(col_perm, ctx->col_perm, (size_t)n * sizeof(_uint_t));
    }
    if (row_scale) memcpy(row_scale, ctx->row_scale, (size_t)n * sizeof(_double_t));
    if (col_scale) memcpy(col_scale, ctx->col_scale, (size_t)n * sizeof(_double_t));

    ctx->stat[3] = best_flops;
    ctx->stat[4] = best_nnz;
    if (best_etree_h > 0) ctx->stat[5] = (double)best_etree_h;
    ctx->stat[16] = (double)chosen_ord;
    ctx->stat[17] = 0.0;

    /* A matched diagonal is complete. Each missing reciprocal off-diagonal
     * entry adds one edge to the undirected union. BTF has its own pattern. */
    size_t sym_mismatch = SIZE_MAX;
    if (sym_ap && !ctx->btf_active)
        sym_mismatch = (size_t)sym_ap[n] - (nnz - n);

    free(sym_ap);
    free(sym_ai);
    free(row_match);
    free(col_match);
    free(ord_perm);

    if (ret != HYPERLU_OK) return ret;

    ctx->analyzed = 1;
    ctx->factorized = 0;
    ctx->first_factor_nnz = 0;
    ctx->need_full_factor_flag = 1;
    ctx->has_sym_lu = 0;
    ctx->static_piv_failed = 0;

    if (ctx->schur)
    {
        ret = hyperlu_schur_prepare(ctx, csr_ax);
        if (ret == HYPERLU_OK)
        {
            if (ctx->cfg[0] != 0.0) ctx->stat[0] = hyperlu_now_sec() - t0;
            return HYPERLU_OK;
        }

        ctx->disable_schur = 1;
        ret = HyperLU_Analyze(inst, n, ax, ai, ap, mtype, row_perm, col_perm, row_scale, col_scale);
        ctx->disable_schur = 0;
        if (ctx->cfg[0] != 0.0) ctx->stat[0] = hyperlu_now_sec() - t0;
        return ret;
    }

    if (!hyperlu_probe_branches(ctx, csr_ax))
        hyperlu_prepare_numeric_plan(ctx, sym_mismatch);

    if (ctx->cfg[0] != 0.0) ctx->stat[0] = hyperlu_now_sec() - t0;
    return HYPERLU_OK;
}

static int run_parallel_factor(HyperLUContext *ctx, const _double_t *csr_ax, int threads)
{
    _uint_t n = ctx->n, k;
    int t, ret;
    double tot_fl = 0.0;
    size_t tot_l = 0, tot_u = 0, tot_pert = 0;

    hyperlu_reset_factors(ctx);
    ctx->par_done_gen++;
    if (ctx->par_done_gen == 0 || ctx->par_done_gen >= (_uint_t)0x70000000U)
    {
        memset(ctx->par_row_done, 0, (size_t)n * sizeof(_uint_t));
        ctx->par_done_gen = 1;
    }

    /* Pre-assign fixed static pivot order from initial matching + ordering */
    for (k = 0; k < n; ++k)
    {
        _uint_t c = ctx->col_perm_init[k];
        ctx->piv_col[k] = c;
        ctx->col_to_step[c] = k;
    }

    ctx->par_ax = csr_ax;
    ctx->par_pivot_tol = ctx->cfg[1];
    ctx->par_perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    ctx->par_do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);
    ctx->par_mode = 1;
    ctx->active_threads = threads;

    ret = hyperlu_parallel_dispatch(ctx, ctx->is_complex ? HYPERLU_JOB_FACTOR_COMPLEX : HYPERLU_JOB_FACTOR_REAL);
    ctx->par_mode = 0;
    if (ret != HYPERLU_OK)
    {
        ctx->stat[18] = (double)ctx->par_singular_row;
        return ret;
    }

    ret = hyperlu_flatten_factors(ctx);
    if (ret != HYPERLU_OK) return ret;
    ret = hyperlu_build_refactor_deps(ctx);
    if (ret != HYPERLU_OK) return ret;

    ctx->factor_mem_bytes = 0;
    for (t = 0; t < threads; ++t)
    {
        tot_fl   += ctx->workers[t].flops;
        tot_l    += ctx->workers[t].nnz_l;
        tot_u    += ctx->workers[t].nnz_u;
        tot_pert += ctx->workers[t].perturbed_pivots;
        ctx->factor_mem_bytes += ctx->workers[t].arena.total_bytes;
    }

    ctx->total_factor_flops = tot_fl;
    ctx->solve_flops = (ctx->is_complex ? 8.0 : 2.0) * (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz) +
                       (ctx->is_complex ? 6.0 : 1.0) * (double)n;
    ctx->stat[8]  = (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz);
    ctx->stat[9]  = (double)ctx->nnz_l;
    ctx->stat[10] = (double)ctx->nnz_u;
    ctx->stat[11] = 0.0;
    ctx->stat[13] = (double)tot_pert;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 1.0; /* parallel static-pivoted DAG factorization */
    return HYPERLU_OK;
}

static int run_parallel_refactor(HyperLUContext *ctx, const _double_t *csr_ax, int threads)
{
    _uint_t n = ctx->n;
    int t, ret;
    double tot_fl = 0.0;
    size_t tot_pert = 0;

    ctx->par_done_gen++;
    if (ctx->par_done_gen == 0 || ctx->par_done_gen >= (_uint_t)0x70000000U)
    {
        memset(ctx->par_row_done, 0, (size_t)n * sizeof(_uint_t));
        ctx->par_done_gen = 1;
    }
    ctx->par_ax = csr_ax;
    ctx->par_perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    ctx->par_do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);
    ctx->par_mode = 1;
    ctx->active_threads = threads;

    const HyperluBranches *plan = ctx->fork_end && threads <= HYPERLU_BRANCH_MAX
                                   ? &ctx->numeric_plan[threads] : NULL;
    if (ctx->btf_rows) plan = &ctx->btf_plan;
    ctx->branch_job = plan;
    if (plan) ctx->active_threads = plan->width;
    ret = hyperlu_parallel_dispatch(ctx, ctx->is_complex ? HYPERLU_JOB_REFACTOR_COMPLEX : HYPERLU_JOB_REFACTOR_REAL);
    ctx->branch_job = NULL;
    /* Preserve the requested budget for the independently priced solve.
     * Exclude idle workers' counters from this refactorization. */
    ctx->active_threads = threads;
    if (plan)
    {
        for (t = plan->width; t < threads; ++t) ctx->workers[t].flops = 0;
        threads = plan->width;
    }
    if (ret == HYPERLU_OK && plan)
    {
        int btf = plan == &ctx->btf_plan;
        HyperluThreadWork *ws = &ctx->workers[btf ? 1 : 0];
        if (btf)
            ret = hyperlu_replay_btf(ctx, ws, plan->cut[threads], n);
        else
        {
            for (_uint_t k = plan->cut[threads]; k < n; ++k)
            {
                ret = hyperlu_refactorize_real_row(ctx, ws, csr_ax, k);
                if (ret != HYPERLU_OK) break;
            }
        }
        if (ret != HYPERLU_OK)
        {
            ws->w_dirty = 1;
            ctx->par_singular_row = ws->singular_row;
        }
    }
    ctx->par_mode = 0;
    if (ret != HYPERLU_OK)
    {
        ctx->stat[18] = (double)ctx->par_singular_row;
        return ret;
    }

    for (t = 0; t < threads; ++t)
    {
        tot_fl   += ctx->workers[t].flops;
        tot_pert += ctx->workers[t].perturbed_pivots;
    }
    ctx->total_factor_flops = tot_fl;
    ctx->det_valid = 0;
    ctx->mf_dirty = 0;
    ctx->sn_dirty = (ctx->sn_count > 0) ? 1 : 0;
    ctx->stat[13] = (double)tot_pert;
    ctx->stat[15] += 1.0;
    return HYPERLU_OK;
}

static int factor_without_schur(HyperLUContext *ctx, const double *ax, int threads)
{
    /* Analyze replaces the context's matrix pattern. Keep the CSR input alive
     * until conventional matching and symbolic factorization have completed. */
    _uint_t *ap = malloc(((size_t)ctx->n + 1) * sizeof(*ap));
    _uint_t *ai = malloc(ctx->nnz * sizeof(*ai));
    if (!ap || !ai)
    {
        free(ap); free(ai);
        return HYPERLU_ERR_OOM;
    }
    memcpy(ap, ctx->a_ap, ((size_t)ctx->n + 1) * sizeof(*ap));
    memcpy(ai, ctx->a_ai, ctx->nnz * sizeof(*ai));
    ctx->disable_schur = 1;
    int ret = HyperLU_Analyze((IHyperLU)ctx, ctx->n, ax, ai, ap, MATRIX_ROW_REAL,
                            NULL, NULL, NULL, NULL);
    ctx->disable_schur = 0;
    free(ap); free(ai);
    if (ret != HYPERLU_OK) return ret;
    return HyperLU_Factorize((IHyperLU)ctx, ax, threads);
}

int HyperLU_Factorize(IHyperLU inst, const _double_t ax[], int threads)
{
    HyperLUContext *ctx = (HyperLUContext *)inst;
    const _double_t *csr_ax = NULL;
    double t0 = 0.0;
    int ret, use_t;

    if (!ctx) return HYPERLU_ERR_INVALID_HANDLE;
    if (!ax) return HYPERLU_ERR_ARGUMENT;
    if (!ctx->analyzed) return HYPERLU_ERR_NOT_ANALYZED;
    if (ctx->n == 0) { ctx->factorized = 1; return HYPERLU_OK; }

    if (ctx->cfg[0] != 0.0) t0 = hyperlu_now_sec();
    ctx->mf_snapshot_valid = 0;
    apply_input_ax(ctx, ax, &csr_ax);

    use_t = hyperlu_decide_threads(ctx, threads, 0);

    if (ctx->schur)
    {
        if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
            return factor_without_schur(ctx, ax, threads);
        ret = hyperlu_schur_factor(ctx, csr_ax, use_t, 0);
        if (ret != HYPERLU_OK) return factor_without_schur(ctx, ax, threads);
        if (ctx->cfg[0] != 0.0)
        {
            ctx->stat[1] = hyperlu_now_sec() - t0;
            if (ctx->first_factor_time == 0.0) ctx->first_factor_time = ctx->stat[1];
        }
        return HYPERLU_OK;
    }

    if (ctx->early_plan.width)
    {
        HyperluBranches plan = ctx->early_plan;
        ctx->early_plan.width = 0;
        ctx->static_piv_failed = 1;
        if (use_t >= plan.width && ctx->cfg[18] <= 0.0)
        {
            ret = hyperlu_factorize_real_dynamic(ctx, csr_ax, &plan);
            if (ret == HYPERLU_OK)
            {
                ctx->active_threads = use_t;
                goto FACTOR_DONE;
            }
        }
    }

    /* Ultra-fast Path 0: Multifrontal supernodal DGEMM / ZGEMM (real, real_ext, and complex)! */
    if (!ctx->static_piv_failed && ctx->has_sym_lu && ctx->mf_valid &&
        (ctx->is_complex || ctx->mf_is_ext || !ctx->has_static_scale) &&
        ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        double saved_stat15 = ctx->stat[15];
        ctx->par_check_piv_stab = 1;
        if (use_t > 1)
            ret = ctx->is_complex
                  ? hyperlu_mf_factor_complex_parallel(ctx, csr_ax, use_t)
                  : (ctx->mf_is_ext ? hyperlu_mf_factor_real_ext_parallel(ctx, csr_ax, use_t)
                                    : hyperlu_mf_factor_parallel(ctx, csr_ax, use_t));
        else
        {
            ctx->active_threads = 1;
            ret = ctx->is_complex
                  ? hyperlu_mf_factor_complex_serial(ctx, csr_ax)
                  : (ctx->mf_is_ext ? hyperlu_mf_factor_real_ext_serial(ctx, csr_ax)
                                    : hyperlu_mf_factor_serial(ctx, csr_ax));
        }
        ctx->par_check_piv_stab = 0;
        if (ret == HYPERLU_OK)
        {
            ctx->mf_dirty = 1;
            ctx->sn_dirty = 0;
            ctx->stat[15] = saved_stat15;
            ctx->stat[14] += 1.0;
            ctx->stat[17] = 3.0; /* multifrontal supernodal DGEMM / ZGEMM */
            goto FACTOR_DONE;
        }
        /* Stability guard tripped -> disable MF and fall back to supernodal CSR / partial pivoting */
        ctx->mf_valid = 0;
        ctx->mf_dirty = 0;
    }

    /* Fast Path: real or complex matrix with pre-built static symbolic LU + AVX2+FMA supernodes!
     * Verifies pivot stability (|piv| >= 1e-12 * max) at every step; falls back
     * seamlessly to full Gilbert-Peierls partial pivoting if any pivot is small. */
    if (!ctx->static_piv_failed && ctx->has_sym_lu && ctx->use_flat_lu)
    {
        double saved_stat15 = ctx->stat[15];
        if (!ctx->sns && ctx->sn_count == 0) hyperlu_build_supernodes(ctx);
        ctx->par_check_piv_stab = 1;
        if (use_t > 1)
        {
            if (!ctx->has_sym_deps) hyperlu_build_refactor_deps(ctx);
            ret = run_parallel_refactor(ctx, csr_ax, use_t);
        }
        else
        {
            ctx->active_threads = 1;
            ctx->mf_dirty = 0;
            ret = ctx->is_complex
                  ? hyperlu_refactorize_complex_serial(ctx, csr_ax)
                  : hyperlu_refactorize_real_serial(ctx, csr_ax);
        }
        ctx->par_check_piv_stab = 0;
        if (ret == HYPERLU_OK)
        {
            ctx->stat[15] = saved_stat15;
            ctx->stat[14] += 1.0;
            ctx->stat[17] = (ctx->sn_count > 0) ? 2.0 : 1.0; /* supernodal / static-pivoted */
            goto FACTOR_DONE;
        }
        /* Stability guard tripped -> fall back to dynamic partial pivoting! */
        ctx->has_sym_lu = 0;
        ctx->static_piv_failed = 1;
    }

    if (use_t > 1 && (!ctx->static_piv_failed || ctx->is_complex))
    {
        if (ctx->is_complex && ctx->static_piv_failed)
        {
            ret = hyperlu_factorize_complex_parallel_dyn(ctx, csr_ax, use_t);
        }
        else
        {
            ctx->par_check_piv_stab = 1;
            ret = run_parallel_factor(ctx, csr_ax, use_t);
            ctx->par_check_piv_stab = 0;
            if (ret == HYPERLU_ERR_NUM_SINGULAR)
            {
                /* Seamless fallback to parallel dynamic (complex) or serial partial pivoting (real) */
                ctx->static_piv_failed = 1;
                ret = ctx->is_complex
                      ? hyperlu_factorize_complex_parallel_dyn(ctx, csr_ax, use_t)
                      : hyperlu_factorize_real_serial(ctx, csr_ax);
            }
        }
    }
    else
    {
        ctx->active_threads = 1;
        ret = ctx->is_complex
              ? hyperlu_factorize_complex_serial(ctx, csr_ax)
              : hyperlu_factorize_real_serial(ctx, csr_ax);
    }

FACTOR_DONE:
    if (ret == HYPERLU_OK)
    {
        if (ctx->btf_active && ctx->btf_has_f)
        {
            hyperlu_btf_update_f_values(ctx, csr_ax);
            ctx->stat[8] = (double)(ctx->nnz_l + ctx->nnz_u - ctx->n + ctx->btf_f_nnz);
            ctx->solve_flops = (ctx->is_complex ? 8.0 : 2.0) * (double)(ctx->nnz_l + ctx->nnz_u - ctx->n + ctx->btf_f_nnz) +
                               (ctx->is_complex ? 6.0 : 1.0) * (double)ctx->n;
        }
        ctx->factorized = 1;
        ctx->need_full_factor_flag = 0;
        ctx->last_factor_nnz = ctx->nnz_l + ctx->nnz_u - ctx->n + ctx->btf_f_nnz;
        if (ctx->first_factor_nnz == 0) ctx->first_factor_nnz = ctx->last_factor_nnz;
        if (ctx->cfg[0] != 0.0)
        {
            double dt = hyperlu_now_sec() - t0;
            ctx->stat[1] = dt;
            if (ctx->first_factor_time == 0.0) ctx->first_factor_time = dt;
        }
    }
    return ret;
}

int HyperLU_ReFactorize(IHyperLU inst, const _double_t ax[], int threads)
{
    HyperLUContext *ctx = (HyperLUContext *)inst;
    const _double_t *csr_ax = NULL;
    double t0 = 0.0;
    int ret, use_t;

    if (!ctx) return HYPERLU_ERR_INVALID_HANDLE;
    if (!ax) return HYPERLU_ERR_ARGUMENT;
    if (!ctx->analyzed) return HYPERLU_ERR_NOT_ANALYZED;
    if (ctx->schur ? !ctx->schur->factored_once : (!ctx->factorized || !ctx->use_flat_lu))
        return HYPERLU_ERR_NOT_FACTORIZED;
    if (ctx->n == 0) return HYPERLU_OK;

    if (ctx->cfg[0] != 0.0) t0 = hyperlu_now_sec();
    apply_input_ax(ctx, ax, &csr_ax);

    use_t = hyperlu_decide_threads(ctx, threads, 1);

    /* Other numeric paths can replace diagonal or contribution data,
     * even if the call ultimately fails. Never reuse across transitions. */
    if (use_t > 1 || ctx->schur || !ctx->mf_valid || ctx->is_complex ||
        ctx->mf_is_ext || ctx->has_static_scale || ctx->cfg[12] != 0.0 ||
        ctx->cfg[18] > 0.0)
        ctx->mf_snapshot_valid = 0;

    if (ctx->schur)
    {
        if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
            return factor_without_schur(ctx, ax, threads);
        ret = hyperlu_schur_factor(ctx, csr_ax, use_t, 1);
        if (ret == HYPERLU_OK && ctx->cfg[0] != 0.0) ctx->stat[1] = hyperlu_now_sec() - t0;
        return ret;
    }

    if (ctx->mf_valid &&
        (ctx->is_complex || ctx->mf_is_ext || !ctx->has_static_scale) &&
        ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        if (use_t > 1)
            ret = ctx->is_complex
                  ? hyperlu_mf_factor_complex_parallel(ctx, csr_ax, use_t)
                  : (ctx->mf_is_ext ? hyperlu_mf_factor_real_ext_parallel(ctx, csr_ax, use_t)
                                    : hyperlu_mf_factor_parallel(ctx, csr_ax, use_t));
        else
        {
            ctx->active_threads = 1;
            ret = ctx->is_complex
                  ? hyperlu_mf_factor_complex_serial(ctx, csr_ax)
                  : (ctx->mf_is_ext ? hyperlu_mf_factor_real_ext_serial(ctx, csr_ax)
                                    : hyperlu_mf_factor_serial(ctx, csr_ax));
        }
        if (ret == HYPERLU_OK)
        {
            if (ctx->btf_active && ctx->btf_has_f) hyperlu_btf_update_f_values(ctx, csr_ax);
            ctx->mf_dirty = 1;
            ctx->sn_dirty = 0;
            if (ctx->cfg[0] != 0.0) ctx->stat[1] = hyperlu_now_sec() - t0;
            return HYPERLU_OK;
        }
        ctx->mf_dirty = 0;
        return ret;
    }

    if (!ctx->sns && ctx->sn_count == 0) hyperlu_build_supernodes(ctx);
    /* C10-027. Compare two real updates per route without repeating any
     * factorization. The faster sample discounts cold scratch and scheduling
     * stalls. Explicit serial requests and nonstandard scaling do not train. */
    int tune = use_t > 1 && ctx->btf_rows && ctx->cfg[13] != 0.0 &&
               ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0;
    unsigned sample = ctx->btf_samples;
    if (tune && (sample < 4 ? (sample & 1) : ctx->btf_best[0] <= ctx->btf_best[1]))
        use_t = 1;
    double start = tune && sample < 4 ? hyperlu_now_sec() : 0.0;
    if (use_t > 1)
    {
        if (!ctx->has_sym_deps) hyperlu_build_refactor_deps(ctx);
        ret = run_parallel_refactor(ctx, csr_ax, use_t);
    }
    else
    {
        ctx->active_threads = 1;
        ctx->mf_dirty = 0;
        ret = ctx->is_complex
              ? hyperlu_refactorize_complex_serial(ctx, csr_ax)
              : hyperlu_refactorize_real_serial(ctx, csr_ax);
    }

    if (ret == HYPERLU_OK)
    {
        if (tune)
        {
            if (sample < 4)
            {
                int route = use_t > 1;
                double elapsed = hyperlu_now_sec() - start;
                if (sample < 2 || elapsed < ctx->btf_best[route])
                    ctx->btf_best[route] = elapsed;
            }
            ctx->btf_samples = (sample + 1) % 64;
        }
        if (ctx->btf_active && ctx->btf_has_f)
            hyperlu_btf_update_f_values(ctx, csr_ax);
        if (ctx->cfg[0] != 0.0)
            ctx->stat[1] = hyperlu_now_sec() - t0;
    }
    return ret;
}

int HyperLU_FactorizeMatrix(IHyperLU inst, const _double_t ax[], int threads)
{
    HyperLUContext *ctx = (HyperLUContext *)inst;
    int ret;
    if (!ctx) return HYPERLU_ERR_INVALID_HANDLE;
    if (!ax) return HYPERLU_ERR_ARGUMENT;
    if (!ctx->analyzed) return HYPERLU_ERR_NOT_ANALYZED;

    /* If not yet factorized, or cfg[17] == 0 (always full factor), call Factorize */
    if (!ctx->factorized || (!ctx->use_flat_lu && !ctx->schur) || ctx->need_full_factor_flag ||
        ctx->cfg[17] <= 0.0 || (ctx->schur && (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)))
    {
        return HyperLU_Factorize(inst, ax, threads);
    }

    /* Try fast ReFactorize first; fall back to full Factorize if pivot fails/singular! */
    ret = HyperLU_ReFactorize(inst, ax, threads);
    if (ret == HYPERLU_ERR_NUM_SINGULAR || ret == HYPERLU_ERR_ABNORMAL_VAL)
    {
        return HyperLU_Factorize(inst, ax, threads);
    }
    return ret;
}
