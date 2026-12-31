/*
 * hyperlu_symbolic.c
 *
 * CSC->CSR index map, reordered matrix B pattern, elimination tree & level sets,
 * refactorization dependency DAG, permutation parity, and flat LU factor packing.
 */

#include "hyperlu_internal.h"

int hyperlu_build_csc_to_csr_map(
    _uint_t n,
    const _uint_t *csc_ap,
    const _uint_t *csc_ai,
    _uint_t **out_csr_ap,
    _uint_t **out_csr_ai,
    _uint_t **out_csc_to_csr)
{
    _uint_t c, r;
    size_t p, nnz;
    _uint_t *cnt, *csr_ap, *csr_ai, *map;

    if (n == 0)
    {
        csr_ap = (_uint_t *)calloc(1, sizeof(_uint_t));
        csr_ai = (_uint_t *)calloc(1, sizeof(_uint_t));
        map    = (_uint_t *)calloc(1, sizeof(_uint_t));
        if (!csr_ap || !csr_ai || !map)
        {
            free(csr_ap); free(csr_ai); free(map);
            return HYPERLU_ERR_OOM;
        }
        *out_csr_ap = csr_ap;
        *out_csr_ai = csr_ai;
        *out_csc_to_csr = map;
        return HYPERLU_OK;
    }

    nnz = csc_ap[n];
    cnt    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    csr_ap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    csr_ai = (_uint_t *)malloc((nnz ? nnz : 1) * sizeof(_uint_t));
    map    = (_uint_t *)malloc((nnz ? nnz : 1) * sizeof(_uint_t));
    if (!cnt || !csr_ap || !csr_ai || !map)
    {
        free(cnt); free(csr_ap); free(csr_ai); free(map);
        return HYPERLU_ERR_OOM;
    }

    for (p = 0; p < nnz; ++p) cnt[csc_ai[p]]++;
    csr_ap[0] = 0;
    for (r = 0; r < n; ++r)
    {
        csr_ap[r + 1] = csr_ap[r] + cnt[r];
        cnt[r] = csr_ap[r];
    }

    for (c = 0; c < n; ++c)
    {
        for (p = csc_ap[c]; p < csc_ap[c + 1]; ++p)
        {
            _uint_t row = csc_ai[p];
            _uint_t dst = cnt[row]++;
            csr_ai[dst] = c;
            map[dst] = (_uint_t)p; /* CSR position dst pulls value from CSC position p */
        }
    }

    free(cnt);
    *out_csr_ap = csr_ap;
    *out_csr_ai = csr_ai;
    *out_csc_to_csr = map;
    return HYPERLU_OK;
}

int hyperlu_build_reordered_b(HyperLUContext *ctx)
{
    _uint_t n = ctx->n, k;
    _uint_t p;
    size_t pos = 0, fpos = 0;

    hyperlu_free(ctx, ctx->b_ap, ((size_t)n + 1) * sizeof(_uint_t));
    hyperlu_free(ctx, ctx->b_ai, (ctx->nnz ? ctx->nnz : 1) * sizeof(_uint_t));
    hyperlu_free(ctx, ctx->b_map, (ctx->nnz ? ctx->nnz : 1) * sizeof(*ctx->b_map));

    free(ctx->btf_f_ap);   ctx->btf_f_ap = NULL;
    free(ctx->btf_f_ai);   ctx->btf_f_ai = NULL;
    free(ctx->btf_f_step); ctx->btf_f_step = NULL;
    free(ctx->btf_f_map);  ctx->btf_f_map = NULL;
    free(ctx->btf_f_ax);   ctx->btf_f_ax = NULL;
    ctx->btf_f_nnz = 0;
    ctx->btf_has_f = 0;

    ctx->b_ap  = (_uint_t *)hyperlu_malloc(ctx, ((size_t)n + 1) * sizeof(_uint_t));
    ctx->b_ai  = (_uint_t *)hyperlu_malloc(ctx, (ctx->nnz ? ctx->nnz : 1) * sizeof(_uint_t));
    ctx->b_map = (_uint_t *)hyperlu_malloc(ctx, (ctx->nnz ? ctx->nnz : 1) * sizeof(*ctx->b_map));
    if (!ctx->b_ap || !ctx->b_ai || !ctx->b_map) return HYPERLU_ERR_OOM;

    if (ctx->btf_active && ctx->btf_blk_of)
    {
        size_t f_cnt = 0;
        const _uint_t *blk_of = ctx->btf_blk_of;
        for (k = 0; k < n; ++k)
        {
            _uint_t r = ctx->row_perm[k];
            _uint_t myb = blk_of[ctx->col_perm[k]];
            for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
            {
                if (blk_of[ctx->a_ai[p]] != myb) f_cnt++;
            }
        }
        ctx->btf_f_nnz = f_cnt;
        ctx->btf_has_f = (f_cnt > 0);
        if (f_cnt > 0)
        {
            size_t esz = ctx->is_complex ? 2 : 1;
            ctx->btf_f_ap   = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
            ctx->btf_f_ai   = (_uint_t *)malloc(f_cnt * sizeof(_uint_t));
            ctx->btf_f_step = (_uint_t *)malloc(f_cnt * sizeof(_uint_t));
            ctx->btf_f_map  = (_uint_t *)malloc(f_cnt * sizeof(*ctx->btf_f_map));
            ctx->btf_f_ax   = (_double_t *)calloc(f_cnt * esz, sizeof(_double_t));
            if (!ctx->btf_f_ap || !ctx->btf_f_ai || !ctx->btf_f_step || !ctx->btf_f_map || !ctx->btf_f_ax)
                return HYPERLU_ERR_OOM;
            ctx->btf_f_ap[0] = 0;
        }
        ctx->b_ap[0] = 0;
        for (k = 0; k < n; ++k)
        {
            _uint_t r = ctx->row_perm[k];
            _uint_t myb = blk_of[ctx->col_perm[k]];
            for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
            {
                _uint_t c = ctx->a_ai[p];
                if (blk_of[c] == myb)
                {
                    ctx->b_ai[pos] = c;
                    ctx->b_map[pos] = p;
                    pos++;
                }
                else
                {
                    ctx->btf_f_ai[fpos] = c;
                    ctx->btf_f_step[fpos] = ctx->col_inv[c];
                    ctx->btf_f_map[fpos] = p;
                    fpos++;
                }
            }
            ctx->b_ap[k + 1] = (_uint_t)pos;
            if (ctx->btf_f_ap) ctx->btf_f_ap[k + 1] = (_uint_t)fpos;
        }
    }
    else
    {
        ctx->b_ap[0] = 0;
        for (k = 0; k < n; ++k)
        {
            _uint_t r = ctx->row_perm[k];
            for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
            {
                /* Store original column index c; dynamic pivoting maps c -> step! */
                ctx->b_ai[pos] = ctx->a_ai[p];
                ctx->b_map[pos] = p;
                pos++;
            }
            ctx->b_ap[k + 1] = (_uint_t)pos;
        }
    }
    return HYPERLU_OK;
}

static _uint_t sym_uf_find(_uint_t *anc, _uint_t x)
{
    _uint_t r = x;
    while (anc[r] != r) r = anc[r];
    while (anc[x] != r)
    {
        _uint_t nxt = anc[x];
        anc[x] = r;
        x = nxt;
    }
    return r;
}

/* Build elimination tree and BFS/topological level sets from symmetrized graph */
int hyperlu_build_etree_and_levels(HyperLUContext *ctx, _uint_t *sym_ap, _uint_t *sym_ai)
{
    _uint_t n = ctx->n, k;
    size_t p;
    _uint_t *pos;
    _uint_t max_lvl = 0;

    if (n == 0)
    {
        ctx->num_levels = 0;
        ctx->stat[5] = 0.0;
        return HYPERLU_OK;
    }

    /* Analyze owns a fresh context here. Only a whole-graph winner
     * may provide the exact tree. Other policies rebuild it below. */
    if (!ctx->etree)
    {
        ctx->etree = hyperlu_malloc(ctx, (size_t)n * sizeof(*ctx->etree));
        _uint_t *anc = malloc((size_t)n * sizeof(*anc));
        if (!ctx->etree || !anc)
        {
            free(anc);
            return HYPERLU_ERR_OOM;
        }
        for (k = 0; k < n; ++k)
        {
            ctx->etree[k] = HYPERLU_EMPTY;
            anc[k] = k;
        }
        /* Build exact etree of symmetric graph in step order */
        for (k = 0; k < n; ++k)
        {
            _uint_t orig = ctx->col_perm[k];
            if (sym_ap && sym_ai)
            {
                for (p = sym_ap[orig]; p < sym_ap[orig + 1]; ++p)
                {
                    _uint_t j = ctx->col_inv[sym_ai[p]];
                    if (j < k)
                    {
                        _uint_t root = sym_uf_find(anc, j);
                        if (root != k)
                        {
                            ctx->etree[root] = k;
                            anc[root] = k;
                        }
                    }
                }
            }
            else if (ctx->btf_active && ctx->b_ap && ctx->b_ai)
            {
                for (p = ctx->b_ap[k]; p < ctx->b_ap[k + 1]; ++p)
                {
                    _uint_t j = ctx->col_inv[ctx->b_ai[p]];
                    if (j < k)
                    {
                        _uint_t root = sym_uf_find(anc, j);
                        if (root != k)
                        {
                            ctx->etree[root] = k;
                            anc[root] = k;
                        }
                    }
                }
            }
            else
            {
                _uint_t r = ctx->row_perm[k];
                for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
                {
                    _uint_t j = ctx->col_inv[ctx->a_ai[p]];
                    if (j < k)
                    {
                        _uint_t root = sym_uf_find(anc, j);
                        if (root != k)
                        {
                            ctx->etree[root] = k;
                            anc[root] = k;
                        }
                    }
                }
            }
        }

        free(anc);
    }

    ctx->row_level = hyperlu_calloc(ctx, n, sizeof(*ctx->row_level));
    ctx->level_ptr = hyperlu_calloc(ctx, (size_t)n + 1, sizeof(*ctx->level_ptr));
    ctx->level_rows = hyperlu_malloc(ctx, (size_t)n * sizeof(*ctx->level_rows));
    if (!ctx->row_level || !ctx->level_ptr || !ctx->level_rows)
        return HYPERLU_ERR_OOM;

    /* Topological levels from etree (level[k] = 1 + max level[child], 0 for leaves) */
    for (k = 0; k < n; ++k)
    {
        _uint_t par = ctx->etree[k];
        if (ctx->row_level[k] > max_lvl) max_lvl = ctx->row_level[k];
        if (par != HYPERLU_EMPTY && par > k)
        {
            if (ctx->row_level[k] + 1 > ctx->row_level[par])
                ctx->row_level[par] = ctx->row_level[k] + 1;
        }
    }
    ctx->num_levels = max_lvl + 1;
    ctx->stat[5] = (double)(max_lvl + 1);

    /* Count directly into the next boundary, then prefix-sum in place. */
    pos = malloc((size_t)ctx->num_levels * sizeof(*pos));
    if (!pos) return HYPERLU_ERR_OOM;
    for (k = 0; k < n; ++k) ++ctx->level_ptr[ctx->row_level[k] + 1];
    for (k = 0; k < ctx->num_levels; ++k)
    {
        pos[k] = ctx->level_ptr[k];
        ctx->level_ptr[k + 1] += ctx->level_ptr[k];
    }
    for (k = 0; k < n; ++k)
        ctx->level_rows[pos[ctx->row_level[k]]++] = k;
    free(pos);
    return HYPERLU_OK;
}

/* C10-023. Approximate contiguous weighted partitioning on legal cuts
 * (compare Pinar & Aykanat, 2004). For a fixed factorization, minimizing
 * serial border + largest branch means maximizing prefix - largest branch.
 * Link traversal visits only boundaries still independent at this end. */
static double branch_cost(const HyperLUContext *ctx, const double *numeric, _uint_t i)
{
    if (numeric)
        return numeric[i];
    return 8.0 * i + ctx->lu_l_ap[i] + ctx->lu_u_ap[i];
}

static void consider_border(const HyperLUContext *ctx, const _uint_t *left, const double *numeric,
                            _uint_t end, int width, HyperluBranches *best)
{
    double prefix = branch_cost(ctx, numeric, end);
    if (prefix * (width - 1) / width <= best->saved)
        return;
    HyperluBranches trial = {.width = width};
    trial.cut[width] = end;
    _uint_t hi = end;
    double top = prefix, peak = 0;
    for (int t = width - 1; t > 0; --t)
    {
        /* Match the last branch to the remaining average. Do not cut
         * through a component. Earlier branches share the remainder. */
        double target = top * t / (t + 1);
        _uint_t lo = left[hi - 1];
        if (!lo)
            return;
        double at = branch_cost(ctx, numeric, lo);
        while (at > target)
        {
            _uint_t prev = left[lo - 1];
            if (!prev)
                break;
            double before = branch_cost(ctx, numeric, prev);
            if (target - before >= at - target)
                break;
            lo = prev;
            at = before;
        }
        peak = fmax(peak, top - at);
        if (prefix - peak <= best->saved)
            return;
        trial.cut[t] = lo;
        hi = lo;
        top = at;
    }
    trial.saved = prefix - fmax(peak, top);
    if (trial.saved > best->saved)
        *best = trial;
}

static void plan_branches(HyperLUContext *ctx, const _uint_t *left)
{
    _uint_t end = ctx->fork_end, cut = ctx->fork_cut;
    if (!end)
        return;
    HyperluBranches base = {.width = 2, .cut = {0, cut, end}};
    for (int t = 2; t <= HYPERLU_BRANCH_MAX; ++t)
        ctx->numeric_plan[t] = ctx->solve_plan[t] = base;
    if (ctx->pool_size < 3)
        return;

    /* One temporary prefix array at plan build time. The numeric model
     * charges each L edge for traversing its predecessor's U row. Solve
     * visits each factor entry once, so its prefixes need no extra array. */
    size_t count = end;
    if (count >= SIZE_MAX / sizeof(double))
        return;
    double *work = malloc((count + 1) * sizeof(*work));
    if (!work)
        return;
    work[0] = 0;
    for (_uint_t i = 0; i < end; ++i)
    {
        double w = 8.0 + (ctx->lu_u_ap[i + 1] - ctx->lu_u_ap[i]);
        for (_uint_t p = ctx->lu_l_ap[i]; p < ctx->lu_l_ap[i + 1]; ++p)
        {
            _uint_t j = ctx->lu_l_ai[p];
            w += 2.0 + (ctx->lu_u_ap[j + 1] - ctx->lu_u_ap[j]);
        }
        work[i + 1] = work[i] + w;
    }
    _uint_t stride = 0;
    for (_uint_t s = 0; s < ctx->sn_count; ++s)
        if (ctx->sns[s].stride > stride)
            stride = ctx->sns[s].stride;

    for (int phase = 0; phase < 2; ++phase)
    {
        const double *weights = phase ? NULL : work;
        HyperluBranches *plans = phase ? ctx->solve_plan : ctx->numeric_plan;
        double first = branch_cost(ctx, weights, cut);
        base.saved = fmin(first, branch_cost(ctx, weights, end) - first);
        HyperluBranches best = base;
        for (int t = 2; t <= HYPERLU_BRANCH_MAX && t <= ctx->pool_size; ++t)
        {
            if (!phase || stride <= ctx->n / t)
            {
                /* Try progressively larger borders, starting at the original
                 * C10-022 endpoint. Never divide a dense triangular panel. */
                for (_uint_t delta = 0; delta <= end / 8; delta = delta ? 4 * delta : 1)
                {
                    _uint_t i = end - delta;
                    if (i < ctx->n && ctx->row_to_sn && ctx->row_to_sn[i] >= 0)
                        i = ctx->sns[ctx->row_to_sn[i]].start;
                    if (i)
                        consider_border(ctx, left, weights, i, t, &best);
                }
            }
            if (t >= 3)
                plans[t] = best;
        }
    }
    free(work);
}

static HyperluBranches find_border(const HyperLUContext *ctx, _uint_t *left)
{
    _uint_t n = ctx->n;
    HyperluBranches plan = {0};
    _uint_t best = n / 4;
    for (_uint_t i = 0;; ++i)
    {
        _uint_t k = i, stop = i == n ? 0 : left[i];
        while (k > stop)
        {
            _uint_t gain = k < i - k ? k : i - k;
            if (gain > best && (i == n || !ctx->row_to_sn || ctx->row_to_sn[i] < 0 ||
                                ctx->sns[ctx->row_to_sn[i]].start == i))
            {
                best = gain;
                plan.width = 2;
                plan.cut[1] = k;
                plan.cut[2] = i;
            }
            k = left[k - 1];
        }
        if (i == n)
            break;
        left[i] = k;
    }
    return plan;
}

/* C10-025. In fixed order, the leading principal block evolves independently
 * of all trailing columns. Probe only that block for early cancellation.
 * This is a routing hint, never a singularity verdict (values may change
 * between Analyze and Factorize). See Gilbert & Peierls, SIAM JSSC 1988. */
static int early_cancellation(const HyperLUContext *ctx, const double *ax)
{
    enum { W = 128 };
    double *a = calloc(W * W, sizeof(*a));
    if (!a) return 0;
    int weak = 0;
    for (_uint_t i = 0; i < W; ++i)
    {
        double *row = a + i * W;
        double scale = ctx->row_scale[ctx->row_perm[i]];
        for (_uint_t p = ctx->b_ap[i]; p < ctx->b_ap[i + 1]; ++p)
        {
            _uint_t c = ctx->b_ai[p], j = ctx->col_inv[c];
            if (j < W)
                row[j] = scale * ax[ctx->b_map[p]] * ctx->col_scale[c];
        }
        double original = fabs(row[i]);
        for (_uint_t j = 0; j < i; ++j)
        {
            if (row[j] == 0.0) continue;
            const double *u = a + j * W;
            double l = row[j] * (1.0 / u[j]);
            for (_uint_t q = j + 1; q < W; ++q)
                row[q] -= l * u[q];
        }
        if (fabs(row[i]) <= 1e-12 * original)
        {
            weak = 1;
            break;
        }
    }
    free(a);
    return weak;
}

/* Apply the same cut certificate to B before any symbolic fill is built.
 * No edge may join different branches. Shared columns are read-only until
 * both workers join. The dynamic pivot guard enforces this invariant. */
int hyperlu_probe_branches(HyperLUContext *ctx, const double *ax)
{
    _uint_t n = ctx->n;
    if (!ax || ctx->is_complex || !ctx->threads_created || ctx->pool_size < 2 ||
        n < 131072 || ctx->btf_active || ctx->cfg[18] > 0 || ctx->cfg[12] != 0 ||
        !early_cancellation(ctx, ax))
        return 0;

    _uint_t *left = malloc((size_t)n * sizeof(*left));
    if (!left) return 0;
    for (_uint_t i = 0; i < n; ++i)
        left[i] = i;
    for (_uint_t i = 0; i < n; ++i)
        for (_uint_t p = ctx->b_ap[i]; p < ctx->b_ap[i + 1]; ++p)
        {
            _uint_t j = ctx->col_inv[ctx->b_ai[p]];
            if (j < left[i]) left[i] = j;
            if (i < left[j]) left[j] = i;
        }
    ctx->early_plan = find_border(ctx, left);
    free(left);
    return ctx->early_plan.width != 0;
}

/* C10-022. Find a bordered block triangular partition of the actual factors.
 * For each later endpoint i record its earliest neighbour in L union U^T.
 * A cut k is legal until an edge (j,i) with j < k <= i crosses it. The
 * stack below stores surviving boundaries as backwards links. Each is
 * popped once, at its longest legal prefix. See docs/experiments/C10-022.
 * Compare the block independence principle in Davis & Natarajan (2010). */
static void build_fork(HyperLUContext *ctx, _uint_t *left)
{
    _uint_t n = ctx->n;
    if (ctx->is_complex || !ctx->use_flat_lu || ctx->btf_has_f || !ctx->threads_created ||
        ctx->pool_size < 2 || n < 131072)
        return;
    for (_uint_t i = 0; i < n; ++i)
        left[i] = i;
    for (_uint_t i = 0; i < n; ++i)
    {
        for (_uint_t q = ctx->lu_l_ap[i]; q < ctx->lu_l_ap[i + 1]; ++q)
            if (ctx->lu_l_ai[q] < left[i])
                left[i] = ctx->lu_l_ai[q];
        for (_uint_t q = ctx->lu_u_ap[i] + 1; q < ctx->lu_u_ap[i + 1]; ++q)
        {
            _uint_t j = ctx->lu_u_ai[q];
            if (i < left[j])
                left[j] = i;
        }
    }
    /* Dense panels read even padded structural zeros. Keep panels whole
     * and reserve a disjoint half of solve_z for each worker. */
    for (_uint_t s = 0; s < ctx->sn_count; ++s)
    {
        const HyperluSupernode *sn = &ctx->sns[s];
        if (sn->stride > n / 2)
            return;
        for (_uint_t j = sn->start + 1; j < sn->start + sn->size; ++j)
            if (sn->start < left[j])
                left[j] = sn->start;
        for (_uint_t q = 0; q < sn->col_cnt; ++q)
            if (sn->start < left[sn->cols[q]])
                left[sn->cols[q]] = sn->start;
    }
    HyperluBranches plan = find_border(ctx, left);
    ctx->fork_cut = plan.cut[1];
    ctx->fork_end = plan.cut[2];
    plan_branches(ctx, left);
}

/* C10-027. Colour the exact L DAG in pivot order. Unlike solve, numeric
 * replay never consumes the off-block F entries. Seed independent roots by
 * address, inherit a unique predecessor colour, and defer mixed ancestry
 * (including every descendant of a deferred row) until the join.
 * See Davis & Natarajan (2010) for BTF and docs/experiments/C10-027. */
static void plan_btf_replay(HyperLUContext *ctx, _uint_t *owner)
{
    _uint_t n = ctx->n;
    if (!ctx->btf_has_f || !ctx->use_flat_lu || ctx->is_complex || ctx->mf_valid ||
        !ctx->threads_created || ctx->pool_size < 2 || n < 32768)
        return;

    _uint_t count[3] = {0};
    double cost[3] = {0};
    for (_uint_t k = 0; k < n; ++k)
    {
        _uint_t begin = ctx->lu_l_ap[k], end = ctx->lu_l_ap[k + 1];
        _uint_t group = (k >= n / 2);
        double work = 8.0 + (ctx->lu_u_ap[k + 1] - ctx->lu_u_ap[k]);
        for (_uint_t p = begin; p < end; ++p)
        {
            _uint_t j = ctx->lu_l_ai[p];
            if (j >= k) return;
            if (p == begin) group = owner[j];
            else if (group != owner[j]) group = 2;
            work += 2.0 + (ctx->lu_u_ap[j + 1] - ctx->lu_u_ap[j]);
        }
        owner[k] = group;
        count[group]++;
        cost[group] += work;
    }

    /* Require a predicted saving of at least one third before dispatch. */
    if (3 * fmin(cost[0], cost[1]) < cost[0] + cost[1] + cost[2])
        return;
    _uint_t *rows = malloc((size_t)n * sizeof(*rows));
    if (!rows) return;
    _uint_t pos[3] = {0, count[0], count[0] + count[1]};
    ctx->btf_plan = (HyperluBranches){.width = 2, .cut = {0, pos[1], pos[2]}};
    for (_uint_t k = 0; k < n; ++k)
        rows[pos[owner[k]]++] = k;
    ctx->btf_samples = 0;
    ctx->btf_rows = rows;
}

/* Build exact minimal DAG level sets from completed L pattern for Cluster+Pipeline ReFactorize */
int hyperlu_build_refactor_deps(HyperLUContext *ctx)
{
    _uint_t n = ctx->n, k;
    _uint_t *level, *pos;
    _uint_t max_lvl = 0;

    free(ctx->btf_rows);
    ctx->btf_rows = NULL;
    ctx->fork_end = 0;
    if (n == 0) { ctx->has_sym_deps = 1; return HYPERLU_OK; }

    level = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!level) return HYPERLU_ERR_OOM;

    /* Use actual L[k, *] dependencies (exact minimal DAG levels for ReFactorize!) */
    if (ctx->use_flat_lu)
    {
        const _uint_t * __restrict l_ap = ctx->lu_l_ap;
        const _uint_t * __restrict l_ai = ctx->lu_l_ai;
        for (k = 0; k < n; ++k)
        {
            _uint_t p = l_ap[k], pe = l_ap[k + 1];
            _uint_t max_pred = 0;
            int has_pred = 0;
            for (; p < pe; ++p)
            {
                _uint_t j = l_ai[p];
                if (j < k)
                {
                    _uint_t lj = level[j] + 1;
                    if (lj > max_pred) { max_pred = lj; has_pred = 1; }
                }
            }
            level[k] = has_pred ? max_pred : 0;
            if (level[k] > max_lvl) max_lvl = level[k];
        }
    }
    else
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t q, ll = ctx->rows[k].l_len;
            const _uint_t *li = ctx->rows[k].l_idx;
            _uint_t max_pred = 0;
            int has_pred = 0;
            for (q = 0; q < ll; ++q)
            {
                _uint_t j = li[q];
                if (j < k)
                {
                    _uint_t lj = level[j] + 1;
                    if (lj > max_pred) { max_pred = lj; has_pred = 1; }
                }
            }
            level[k] = has_pred ? max_pred : 0;
            if (level[k] > max_lvl) max_lvl = level[k];
        }
    }

    ctx->num_levels = max_lvl + 1;
    memcpy(ctx->row_level, level, (size_t)n * sizeof(_uint_t));
    memset(ctx->level_ptr, 0, ((size_t)ctx->num_levels + 1) * sizeof(_uint_t));
    for (k = 0; k < n; ++k) ctx->level_ptr[level[k] + 1]++;
    for (k = 0; k < ctx->num_levels; ++k) ctx->level_ptr[k + 1] += ctx->level_ptr[k];
    pos = (_uint_t *)malloc((size_t)ctx->num_levels * sizeof(_uint_t));
    if (pos)
    {
        memcpy(pos, ctx->level_ptr, (size_t)ctx->num_levels * sizeof(_uint_t));
        for (k = 0; k < n; ++k) ctx->level_rows[pos[level[k]]++] = k;
        free(pos);
    }

    build_fork(ctx, level);
    plan_btf_replay(ctx, level);
    free(level);
    ctx->has_sym_deps = 1;
    return HYPERLU_OK;
}

static int perm_parity(_uint_t n, const _uint_t *p)
{
    _uint_t i, *vis;
    int parity = 1;
    if (n == 0 || !p) return 1;
    vis = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!vis) return 1;
    for (i = 0; i < n; ++i)
    {
        if (!vis[i])
        {
            _uint_t cur = i, len = 0;
            while (!vis[cur])
            {
                vis[cur] = 1;
                cur = p[cur];
                len++;
            }
            if ((len & 1) == 0) parity = -parity;
        }
    }
    free(vis);
    return parity;
}

void hyperlu_compute_parity(HyperLUContext *ctx)
{
    int pr = perm_parity(ctx->n, ctx->row_perm);
    int pc = perm_parity(ctx->n, ctx->col_perm);
    ctx->perm_parity = pr * pc;
}

void hyperlu_reset_factors(HyperLUContext *ctx)
{
    int t;
    hyperlu_arena_reset(&ctx->serial_ws.arena);
    if (ctx->workers)
    {
        for (t = 0; t < ctx->pool_size; ++t)
            hyperlu_arena_reset(&ctx->workers[t].arena);
    }
    if (ctx->rows && ctx->n > 0)
    {
        memset(ctx->rows, 0, (size_t)ctx->n * sizeof(HyperluRowFactor));
    }
    hyperlu_free_supernodes(ctx);
    ctx->use_flat_lu = 0;
    ctx->has_sym_deps = 0;
    ctx->factor_mem_bytes = 0;
    ctx->det_valid = 0;
    ctx->cond_buf_valid = 0;
}

/*
 * Pack per-row L and U (with U column indices converted from original col -> final pivot step!)
 * into contiguous flat CSR arrays for blazingly fast cache-friendly ReFactorize & Solve.
 */
static void sort_csr_pair_real_range(_uint_t *idx, _double_t *val, _int_t lo, _int_t hi)
{
    while (hi - lo > 16)
    {
        _uint_t piv = idx[lo + ((hi - lo) >> 1)];
        _int_t i = lo, j = hi;
        while (i <= j)
        {
            while (idx[i] < piv) i++;
            while (idx[j] > piv) j--;
            if (i <= j)
            {
                _uint_t ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
                double  tv = val[i]; val[i] = val[j]; val[j] = tv;
                i++; j--;
            }
        }
        if (j - lo < hi - i) { if (lo < j) sort_csr_pair_real_range(idx, val, lo, j); lo = i; }
        else                 { if (i < hi) sort_csr_pair_real_range(idx, val, i, hi); hi = j; }
    }
    for (_int_t i = lo + 1; i <= hi; ++i)
    {
        _uint_t ti = idx[i]; double tv = val[i]; _int_t j = i;
        while (j > lo && idx[j - 1] > ti) { idx[j] = idx[j - 1]; val[j] = val[j - 1]; j--; }
        idx[j] = ti; val[j] = tv;
    }
}

static void sort_csr_pair_real(_uint_t *idx, _double_t *val, _int_t len)
{
    if (len > 1) sort_csr_pair_real_range(idx, val, 0, len - 1);
}

static void sort_csr_pair_cplx_range(_uint_t *idx, _double_t *val, _int_t lo, _int_t hi)
{
    while (hi - lo > 16)
    {
        _uint_t piv = idx[lo + ((hi - lo) >> 1)];
        _int_t i = lo, j = hi;
        while (i <= j)
        {
            while (idx[i] < piv) i++;
            while (idx[j] > piv) j--;
            if (i <= j)
            {
                _uint_t ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
                double vr = val[2 * i], vi = val[2 * i + 1];
                val[2 * i] = val[2 * j]; val[2 * i + 1] = val[2 * j + 1];
                val[2 * j] = vr; val[2 * j + 1] = vi;
                i++; j--;
            }
        }
        if (j - lo < hi - i) { if (lo < j) sort_csr_pair_cplx_range(idx, val, lo, j); lo = i; }
        else                 { if (i < hi) sort_csr_pair_cplx_range(idx, val, i, hi); hi = j; }
    }
    for (_int_t i = lo + 1; i <= hi; ++i)
    {
        _uint_t ti = idx[i]; double vr = val[2 * i], vi = val[2 * i + 1]; _int_t j = i;
        while (j > lo && idx[j - 1] > ti)
        {
            idx[j] = idx[j - 1];
            val[2 * j] = val[2 * (j - 1)]; val[2 * j + 1] = val[2 * (j - 1) + 1];
            j--;
        }
        idx[j] = ti; val[2 * j] = vr; val[2 * j + 1] = vi;
    }
}

static void sort_csr_pair_cplx(_uint_t *idx, _double_t *val, _int_t len)
{
    if (len > 1) sort_csr_pair_cplx_range(idx, val, 0, len - 1);
}

/* C10-025. Prefix sums assign disjoint destinations. Pack and sort each
 * row while its data is hot. Dynamic chunks absorb the denser border. */
void hyperlu_pack_real_worker(HyperLUContext *ctx)
{
    for (;;)
    {
        _uint_t chunk = __atomic_fetch_add(&ctx->par_next_row, 1, __ATOMIC_RELAXED);
        if (chunk > (ctx->n - 1) / 512) return;
        _uint_t first = chunk * 512;
        _uint_t count = ctx->n - first;
        if (count > 512) count = 512;
        for (_uint_t k = first; k < first + count; ++k)
        {
            const HyperluRowFactor *row = &ctx->rows[k];
            _uint_t l = ctx->lu_l_ap[k], u = ctx->lu_u_ap[k];
            if (row->l_len)
            {
                memcpy(ctx->lu_l_ai + l, row->l_idx, row->l_len * sizeof(_uint_t));
                memcpy(ctx->lu_l_ax + l, row->l_val, row->l_len * sizeof(double));
                if (row->l_len > 1)
                    sort_csr_pair_real(ctx->lu_l_ai + l, ctx->lu_l_ax + l, row->l_len);
            }
            ctx->lu_u_ai[u] = k;
            memcpy(ctx->lu_u_ax + u, row->u_val, row->u_len * sizeof(double));
            for (_uint_t q = 1; q < row->u_len; ++q)
                ctx->lu_u_ai[u + q] = ctx->col_to_step[row->u_idx[q]];
            if (row->u_len > 2)
                sort_csr_pair_real(ctx->lu_u_ai + u + 1, ctx->lu_u_ax + u + 1, row->u_len - 1);
        }
    }
}

int hyperlu_flatten_factors(HyperLUContext *ctx)
{
    return hyperlu_flatten_dynamic(ctx, 0);
}

int hyperlu_flatten_dynamic(HyperLUContext *ctx, int parallel)
{
    _uint_t n = ctx->n, k;
    size_t l_nnz = 0, u_nnz = 0, l_pos = 0, u_pos = 0;
    size_t elem_sz = ctx->is_complex ? 2 : 1;
    size_t need_l_bytes, need_u_bytes;

    if (!ctx->lu_l_ap) ctx->lu_l_ap = (_uint_t *)hyperlu_malloc(ctx, ((size_t)n + 1) * sizeof(_uint_t));
    if (!ctx->lu_u_ap) ctx->lu_u_ap = (_uint_t *)hyperlu_malloc(ctx, ((size_t)n + 1) * sizeof(_uint_t));
    if (!ctx->lu_l_ap || !ctx->lu_u_ap) return HYPERLU_ERR_OOM;

    for (k = 0; k < n; ++k)
    {
        l_nnz += ctx->rows[k].l_len;
        u_nnz += ctx->rows[k].u_len;
        if (parallel)
        {
            ctx->lu_l_ap[k + 1] = (_uint_t)l_nnz;
            ctx->lu_u_ap[k + 1] = (_uint_t)u_nnz;
        }
    }

    if (l_nnz > ctx->flat_l_cap || !ctx->lu_l_ai || !ctx->lu_l_ax)
    {
        size_t ncap = (size_t)((double)(l_nnz ? l_nnz : 1) * 1.15) + 16;
        free(ctx->lu_l_ai);
        free(ctx->lu_l_ax);
        ctx->lu_l_ai = (_uint_t *)malloc(ncap * sizeof(_uint_t));
        ctx->lu_l_ax = (_double_t *)malloc(ncap * elem_sz * sizeof(_double_t));
        if (!ctx->lu_l_ai || !ctx->lu_l_ax) return HYPERLU_ERR_OOM;
        ctx->flat_l_cap = ncap;
    }
    if (u_nnz > ctx->flat_u_cap || !ctx->lu_u_ai || !ctx->lu_u_ax)
    {
        size_t ncap = (size_t)((double)(u_nnz ? u_nnz : 1) * 1.15) + 16;
        free(ctx->lu_u_ai);
        free(ctx->lu_u_ax);
        ctx->lu_u_ai = (_uint_t *)malloc(ncap * sizeof(_uint_t));
        ctx->lu_u_ax = (_double_t *)malloc(ncap * elem_sz * sizeof(_double_t));
        if (!ctx->lu_u_ai || !ctx->lu_u_ax) return HYPERLU_ERR_OOM;
        ctx->flat_u_cap = ncap;
    }

    ctx->lu_l_ap[0] = 0;
    ctx->lu_u_ap[0] = 0;

    if (parallel)
    {
        int rc = hyperlu_parallel_dispatch(ctx, HYPERLU_JOB_PACK_REAL);
        if (rc != HYPERLU_OK) return rc;
    }
    for (k = 0; !parallel && k < n; ++k)
    {
        HyperluRowFactor *rf = &ctx->rows[k];
        _uint_t q;

        if (rf->l_len > 0)
        {
            memcpy(ctx->lu_l_ai + l_pos, rf->l_idx, (size_t)rf->l_len * sizeof(_uint_t));
            memcpy(ctx->lu_l_ax + l_pos * elem_sz, rf->l_val, (size_t)rf->l_len * elem_sz * sizeof(_double_t));
            l_pos += rf->l_len;
        }
        ctx->lu_l_ap[k + 1] = (_uint_t)l_pos;

        /* U slot 0 is diagonal (step k) */
        ctx->lu_u_ai[u_pos] = k;
        if (ctx->is_complex)
        {
            ctx->lu_u_ax[2 * u_pos]     = rf->u_val[0];
            ctx->lu_u_ax[2 * u_pos + 1] = rf->u_val[1];
        }
        else
        {
            ctx->lu_u_ax[u_pos] = rf->u_val[0];
        }
        u_pos++;

        /* U off-diagonal entries: translate original col -> final pivot step */
        for (q = 1; q < rf->u_len; ++q)
        {
            _uint_t orig_c = rf->u_idx[q];
            _uint_t step_c = ctx->col_to_step[orig_c];
            ctx->lu_u_ai[u_pos] = step_c;
            if (ctx->is_complex)
            {
                ctx->lu_u_ax[2 * u_pos]     = rf->u_val[2 * q];
                ctx->lu_u_ax[2 * u_pos + 1] = rf->u_val[2 * q + 1];
            }
            else
            {
                ctx->lu_u_ax[u_pos] = rf->u_val[q];
            }
            u_pos++;
        }
        ctx->lu_u_ap[k + 1] = (_uint_t)u_pos;
    }

    need_l_bytes = ctx->flat_l_cap * (sizeof(_uint_t) + elem_sz * sizeof(_double_t));
    need_u_bytes = ctx->flat_u_cap * (sizeof(_uint_t) + elem_sz * sizeof(_double_t));
    ctx->flat_alloc_bytes = need_l_bytes + need_u_bytes;
    ctx->nnz_l = l_nnz + n; /* includes unit diagonal */
    ctx->nnz_u = u_nnz;     /* includes diagonal */
    ctx->use_flat_lu = 1;

    /* Update col_perm to match final dynamic pivot order */
    memcpy(ctx->col_perm, ctx->piv_col, (size_t)n * sizeof(_uint_t));
    memcpy(ctx->col_inv, ctx->col_to_step, (size_t)n * sizeof(_uint_t));
    hyperlu_compute_parity(ctx);
    hyperlu_btf_update_f_steps(ctx);

    /* Sort each row of L and off-diagonal U in ascending step order */
    if (!parallel && n > 0)
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t ls = ctx->lu_l_ap[k], le = ctx->lu_l_ap[k + 1];
            _uint_t us = ctx->lu_u_ap[k] + 1, ue = ctx->lu_u_ap[k + 1];
            if (ctx->is_complex)
            {
                if (le > ls + 1) sort_csr_pair_cplx(ctx->lu_l_ai + ls, ctx->lu_l_ax + 2 * ls, (_int_t)(le - ls));
                if (ue > us + 1) sort_csr_pair_cplx(ctx->lu_u_ai + us, ctx->lu_u_ax + 2 * us, (_int_t)(ue - us));
            }
            else
            {
                if (le > ls + 1) sort_csr_pair_real(ctx->lu_l_ai + ls, ctx->lu_l_ax + ls, (_int_t)(le - ls));
                if (ue > us + 1) sort_csr_pair_real(ctx->lu_u_ai + us, ctx->lu_u_ax + us, (_int_t)(ue - us));
            }
        }
    }

    /* Build supernodes automatically for both real and complex matrices */
    hyperlu_build_supernodes(ctx);

    return HYPERLU_OK;
}

void hyperlu_free_supernodes(HyperLUContext *ctx)
{
    free(ctx->btf_rows);
    ctx->btf_rows = NULL;
    ctx->fork_end = 0;
    _uint_t i;
    if (ctx->sns)
    {
        for (i = 0; i < ctx->sn_count; ++i)
        {
            free(ctx->sns[i].cols);
            free(ctx->sns[i].tri);
            free(ctx->sns[i].u_panel);
        }
        free(ctx->sns);
        ctx->sns = NULL;
    }
    free(ctx->step_scale);
    ctx->step_scale = NULL;
    free(ctx->row_to_sn);
    ctx->row_to_sn = NULL;
    ctx->sn_count = 0;
    ctx->sn_dirty = 0;
    ctx->sn_alloc_bytes = 0;
    if (ctx->mf_is_complex)
        hyperlu_mf_free_complex(ctx);
    else if (ctx->mf_is_ext)
        hyperlu_mf_free_real_ext(ctx);
    else
        hyperlu_mf_free(ctx);
    ctx->mf_is_complex = 0;
    ctx->mf_is_ext = 0;
}

int hyperlu_build_supernodes(HyperLUContext *ctx)
{
    _uint_t n = ctx->n, k, s0, s1;
    _uint_t cap = 64, cnt = 0;
    const _uint_t min_bs = 4; /* adaptive threshold: >=4 rows enables AVX2+FMA panel kernel */
    size_t tot_bytes = 0;
    size_t esz = ctx->is_complex ? 2 : 1;

    hyperlu_free_supernodes(ctx);
    if (n == 0 || !ctx->use_flat_lu) return HYPERLU_OK;

    /* Precompute step-indexed column array for zero-indirection ReFactorize scatter */
    if (ctx->b_ap && ctx->b_ai && ctx->col_to_step)
    {
        size_t bnz = (size_t)ctx->b_ap[n];
        free(ctx->b_step);
        ctx->b_step = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
        if (ctx->b_step)
        {
            size_t p;
            for (p = 0; p < bnz; ++p)
                ctx->b_step[p] = ctx->col_to_step[ctx->b_ai[p]];
        }
    }

    ctx->row_to_sn = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    ctx->sns = (HyperluSupernode *)malloc((size_t)cap * sizeof(HyperluSupernode));
    if (!ctx->row_to_sn || !ctx->sns)
    {
        hyperlu_free_supernodes(ctx);
        return HYPERLU_ERR_OOM;
    }
    for (k = 0; k < n; ++k) ctx->row_to_sn[k] = -1;

    s0 = 0;
    while (s0 < n)
    {
        s1 = s0 + 1;
        while (s1 < n)
        {
            _uint_t a_s = ctx->lu_u_ap[s1 - 1], a_e = ctx->lu_u_ap[s1], a_l = a_e - a_s;
            _uint_t b_s = ctx->lu_u_ap[s1],     b_e = ctx->lu_u_ap[s1 + 1], b_l = b_e - b_s;
            _uint_t q;
            int match = (a_l == b_l + 1) && (b_l >= 1) && (ctx->lu_u_ai[a_s + 1] == s1);
            if (match)
            {
                for (q = 0; q < b_l; ++q)
                {
                    if (ctx->lu_u_ai[a_s + 1 + q] != ctx->lu_u_ai[b_s + q])
                    { match = 0; break; }
                }
            }
            if (match) s1++;
            else break;
        }

        {
            _uint_t bs = s1 - s0;
            if (bs >= min_bs)
            {
                _uint_t last_s = ctx->lu_u_ap[s1 - 1];
                _uint_t last_e = ctx->lu_u_ap[s1];
                _uint_t m = (last_e > last_s + 1) ? (last_e - last_s - 1) : 0;
                _uint_t stride = (m + 3U) & ~3U;
                _uint_t tri_stride = (bs + 3U) & ~3U;
                size_t tri_plane = (size_t)bs * (size_t)tri_stride;
                size_t u_plane = (size_t)bs * (size_t)stride;
                HyperluSupernode *sn;
                void *pt = NULL, *pu = NULL;
                _uint_t r, c, q;

                if (cnt >= cap)
                {
                    _uint_t ncap = cap * 2;
                    HyperluSupernode *ns = (HyperluSupernode *)realloc(ctx->sns, (size_t)ncap * sizeof(HyperluSupernode));
                    if (!ns) break;
                    ctx->sns = ns;
                    cap = ncap;
                }
                sn = &ctx->sns[cnt];
                memset(sn, 0, sizeof(*sn));
                sn->start = s0;
                sn->size = bs;
                sn->col_cnt = m;
                sn->stride = stride;
                sn->tri_stride = tri_stride;

                if (m > 0)
                {
                    sn->cols = (_uint_t *)malloc((size_t)m * sizeof(_uint_t));
                    if (sn->cols)
                        memcpy(sn->cols, ctx->lu_u_ai + last_s + 1, (size_t)m * sizeof(_uint_t));
                    if (posix_memalign(&pu, 32, u_plane * esz * sizeof(double)) != 0) pu = NULL;
                    sn->u_panel = (double *)pu;
                    if (sn->u_panel)
                        memset(sn->u_panel, 0, u_plane * esz * sizeof(double));
                }
                if (posix_memalign(&pt, 32, tri_plane * esz * sizeof(double)) != 0) pt = NULL;
                sn->tri = (double *)pt;
                if (sn->tri)
                    memset(sn->tri, 0, tri_plane * esz * sizeof(double));

                if (!sn->tri || (m > 0 && (!sn->cols || !sn->u_panel)))
                {
                    free(sn->cols); free(sn->tri); free(sn->u_panel);
                    break;
                }

                /* Pack upper triangle and trailing panel from flat U (split re/im planes for complex) */
                if (ctx->is_complex)
                {
                    double *tri_r = sn->tri, *tri_i = sn->tri + tri_plane;
                    double *up_r = sn->u_panel, *up_i = sn->u_panel ? (sn->u_panel + u_plane) : NULL;
                    for (r = 0; r < bs; ++r)
                    {
                        _uint_t row = s0 + r;
                        _uint_t us = ctx->lu_u_ap[row];
                        _uint_t tri_len = bs - r;
                        for (c = 0; c < tri_len; ++c)
                        {
                            tri_r[(size_t)r * tri_stride + r + c] = ctx->lu_u_ax[2 * (us + c)];
                            tri_i[(size_t)r * tri_stride + r + c] = ctx->lu_u_ax[2 * (us + c) + 1];
                        }
                        for (q = 0; q < m; ++q)
                        {
                            up_r[(size_t)r * stride + q] = ctx->lu_u_ax[2 * (us + tri_len + q)];
                            up_i[(size_t)r * stride + q] = ctx->lu_u_ax[2 * (us + tri_len + q) + 1];
                        }
                        ctx->row_to_sn[row] = (_int_t)cnt;
                    }
                }
                else
                {
                    for (r = 0; r < bs; ++r)
                    {
                        _uint_t row = s0 + r;
                        _uint_t us = ctx->lu_u_ap[row];
                        _uint_t tri_len = bs - r;
                        for (c = 0; c < tri_len; ++c)
                            sn->tri[(size_t)r * tri_stride + r + c] = ctx->lu_u_ax[us + c];
                        for (q = 0; q < m; ++q)
                            sn->u_panel[(size_t)r * stride + q] = ctx->lu_u_ax[us + tri_len + q];
                        ctx->row_to_sn[row] = (_int_t)cnt;
                    }
                }

                tot_bytes += (size_t)m * sizeof(_uint_t)
                           + (tri_plane + u_plane) * esz * sizeof(double);
                cnt++;
            }
        }
        s0 = s1;
    }

    /* C10-019. Neighbouring circuit nodes often share elimination steps
     * but not input column order. A single scale per step removes a second
     * indirect stream per nonzero. Limit storage to 15% of the flat factors.
     * Use the same inverse mapping as b_step, including dynamic re-pivots. */
    if (!ctx->is_complex && ctx->has_static_scale && ctx->col_scale && ctx->b_step &&
        n >= 65536 && n <= ctx->flat_alloc_bytes / sizeof(double) * 0.15)
    {
        size_t bytes = (size_t)n * sizeof(double);
        ctx->step_scale = malloc(bytes);
        if (ctx->step_scale)
        {
            for (k = 0; k < n; ++k)
                ctx->step_scale[ctx->col_to_step[k]] = ctx->col_scale[k];
            tot_bytes += bytes;
        }
    }

    ctx->sn_count = cnt;
    ctx->sn_alloc_bytes = tot_bytes + (size_t)n * sizeof(_int_t) + (size_t)cap * sizeof(HyperluSupernode);
    ctx->num_supernodes = cnt;
    ctx->stat[12] = (double)cnt;
    ctx->sn_dirty = 0;
    return HYPERLU_OK;
}

static void try_build_mf(HyperLUContext *ctx, int symmetric_pattern)
{
    if (!ctx || ctx->n == 0 || !ctx->use_flat_lu) return;
    _uint_t n = ctx->n;

    if (ctx->mf_is_complex)
        hyperlu_mf_free_complex(ctx);
    else if (ctx->mf_is_ext)
        hyperlu_mf_free_real_ext(ctx);
    else
        hyperlu_mf_free(ctx);
    ctx->mf_is_complex = 0;
    ctx->mf_is_ext = 0;

    if (ctx->b_ap && ctx->b_ai && ctx->col_to_step)
    {
        size_t bnz = (size_t)ctx->b_ap[n];
        free(ctx->b_step);
        ctx->b_step = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
        if (ctx->b_step)
        {
            for (size_t p = 0; p < bnz; ++p)
                ctx->b_step[p] = ctx->col_to_step[ctx->b_ai[p]];
        }
    }

    if (ctx->is_complex)
    {
        hyperlu_mf_build_complex(ctx);
        ctx->mf_is_complex = ctx->mf_valid ? 1 : 0;
    }
    else
    {
        ctx->mf_is_ext = 0;
        if (symmetric_pattern) hyperlu_mf_build_symmetric(ctx);
        else hyperlu_mf_build(ctx);
        if (!ctx->mf_valid)
            hyperlu_mf_build_real_ext(ctx);
        ctx->mf_is_complex = 0;
    }
}

void hyperlu_try_build_mf(HyperLUContext *ctx)
{
    try_build_mf(ctx, 0);
}

void hyperlu_sync_sn_to_flat_u(HyperLUContext *ctx)
{
    _uint_t sid, r, c, q;
    if (!ctx->sn_dirty || !ctx->sns) { ctx->sn_dirty = 0; return; }

    for (sid = 0; sid < ctx->sn_count; ++sid)
    {
        const HyperluSupernode *sn = &ctx->sns[sid];
        _uint_t s0 = sn->start, bs = sn->size, m = sn->col_cnt;
        _uint_t stride = sn->stride, tri_stride = sn->tri_stride;
        if (ctx->is_complex)
        {
            size_t tri_plane = (size_t)bs * (size_t)tri_stride;
            size_t u_plane = (size_t)bs * (size_t)stride;
            const double *tri_r = sn->tri, *tri_i = sn->tri + tri_plane;
            const double *up_r = sn->u_panel, *up_i = sn->u_panel ? (sn->u_panel + u_plane) : NULL;
            for (r = 0; r < bs; ++r)
            {
                _uint_t row = s0 + r;
                _uint_t us = ctx->lu_u_ap[row];
                _uint_t tri_len = bs - r;
                for (c = 0; c < tri_len; ++c)
                {
                    ctx->lu_u_ax[2 * (us + c)]     = tri_r[(size_t)r * tri_stride + r + c];
                    ctx->lu_u_ax[2 * (us + c) + 1] = tri_i[(size_t)r * tri_stride + r + c];
                }
                for (q = 0; q < m; ++q)
                {
                    ctx->lu_u_ax[2 * (us + tri_len + q)]     = up_r[(size_t)r * stride + q];
                    ctx->lu_u_ax[2 * (us + tri_len + q) + 1] = up_i[(size_t)r * stride + q];
                }
            }
        }
        else
        {
            for (r = 0; r < bs; ++r)
            {
                _uint_t row = s0 + r;
                _uint_t us = ctx->lu_u_ap[row];
                _uint_t tri_len = bs - r;
                for (c = 0; c < tri_len; ++c)
                    ctx->lu_u_ax[us + c] = sn->tri[(size_t)r * tri_stride + r + c];
                for (q = 0; q < m; ++q)
                    ctx->lu_u_ax[us + tri_len + q] = sn->u_panel[(size_t)r * stride + q];
            }
        }
    }
    ctx->sn_dirty = 0;
}

/*
 * Fast exact static-pivot symbolic LU factorization (integer-only, zero flops).
 * Assumes step k pivots on (row_perm[k], col_perm[k]).
 * Produces flat sorted CSR L/U patterns, dense supernode descriptors, and minimal
 * L dependency DAG so even the VERY FIRST HyperLU_Factorize call runs on the
 * 8-YMM AVX2+FMA supernodal kernel (falling back to full partial pivoting if
 * any numerical pivot becomes small/zero)!
 */
static void sort_uint_qsort(_uint_t *a, _int_t lo, _int_t hi)
{
    while (hi - lo > 24)
    {
        _int_t mid = lo + ((hi - lo) >> 1);
        _uint_t pivot, t;
        _int_t i = lo, j = hi;
        if (a[mid] < a[lo]) { t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
        if (a[hi]  < a[lo]) { t = a[lo]; a[lo] = a[hi];  a[hi]  = t; }
        if (a[hi]  < a[mid]){ t = a[mid];a[mid] = a[hi]; a[hi]  = t; }
        pivot = a[mid];
        while (i <= j)
        {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j)
            {
                t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
        }
        if (j - lo < hi - i)
        {
            if (lo < j) sort_uint_qsort(a, lo, j);
            lo = i;
        }
        else
        {
            if (i < hi) sort_uint_qsort(a, i, hi);
            hi = j;
        }
    }
    for (_int_t i = lo + 1; i <= hi; ++i)
    {
        _uint_t v = a[i];
        _int_t j = i;
        while (j > lo && a[j - 1] > v) { a[j] = a[j - 1]; j--; }
        a[j] = v;
    }
}

static void sort_uint_asc(_uint_t *a, _uint_t len)
{
    if (len <= 1) return;
    sort_uint_qsort(a, 0, (_int_t)len - 1);
}

static void sort_symbolic_lower(_uint_t n, const _uint_t *ap, _uint_t *ai,
                                _uint_t *col_end, _uint_t *row_next)
{
    _uint_t *row_index = NULL;
    if (ap[n] / n >= 8)
        row_index = (_uint_t *)malloc((size_t)ap[n] * sizeof(*row_index));
    if (!row_index)
    {
        for (_uint_t row = 0; row < n; ++row)
            sort_uint_asc(ai + ap[row], ap[row + 1] - ap[row]);
        return;
    }

    /* Transpose the unsorted rows, then scatter back in ascending column order. */
    memset(col_end, 0, (size_t)n * sizeof(*col_end));
    for (_uint_t q = 0; q < ap[n]; ++q) ++col_end[ai[q]];
    for (_uint_t col = 0, offset = 0; col < n; ++col)
    {
        _uint_t count = col_end[col];
        col_end[col] = offset;
        offset += count;
    }
    for (_uint_t row = 0; row < n; ++row)
        for (_uint_t q = ap[row]; q < ap[row + 1]; ++q)
            row_index[col_end[ai[q]]++] = row;

    memcpy(row_next, ap, (size_t)n * sizeof(*row_next));
    for (_uint_t col = 0, start = 0; col < n; ++col)
    {
        for (_uint_t q = start; q < col_end[col]; ++q)
            ai[row_next[row_index[q]]++] = col;
        start = col_end[col];
    }
    free(row_index);
}

typedef struct
{
    _uint_t *ap, *ai;
    size_t capacity, used;
} SymbolicUpper;

typedef struct
{
    _uint_t *mark, *child, *sibling, *extra, *lower_count;
} SymmetricFillWork;

static int build_symmetric_upper(const HyperLUContext *ctx, SymbolicUpper *upper,
                                 const SymmetricFillWork *work, const _uint_t *transpose_ap,
                                 const _uint_t *transpose_ai, size_t limit)
{
    /* Reuse the largest child's sorted tail, then merge the new entries. */
    _uint_t n = ctx->n, *child = work->child, *sibling = work->sibling;
    _uint_t *mark = work->mark, *extra = work->extra, *lower_count = work->lower_count;
    _uint_t *ap = upper->ap, *ai = upper->ai;
    size_t used = 0;
    memset(mark, 0, (size_t)n * sizeof(*mark));
    for (_uint_t k = 0; k < n; ++k)
    {
        child[k] = HYPERLU_EMPTY;
        lower_count[k] = 0;
    }

    ap[0] = 0;
    for (_uint_t k = 0; k < n; ++k)
    {
        _uint_t base = HYPERLU_EMPTY, first = 0, end = 0, added = 0;
        _uint_t sym_mark = k + 1U;
        size_t child_entries = 0;
        for (_uint_t c = child[k]; c != HYPERLU_EMPTY; c = sibling[c])
        {
            _uint_t low = ap[c] + 2, high = ap[c + 1];
            child_entries += high - low;
            if (high - low > end - first)
            {
                base = c;
                first = low;
                end = high;
            }
        }
        size_t base_length = end - first;
        size_t incoming = child_entries - base_length + ctx->b_ap[k + 1] - ctx->b_ap[k];
        if (transpose_ap) incoming += transpose_ap[k + 1] - transpose_ap[k];
        int probe_base = base_length >= 32 && incoming <= base_length / 8;
        if (!probe_base)
            for (_uint_t p = first; p < end; ++p) mark[ai[p]] = sym_mark;
        for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1]; ++p)
        {
            _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
            if (j > k && mark[j] != sym_mark)
            {
                mark[j] = sym_mark;
                extra[added++] = j;
            }
        }
        if (transpose_ap)
        {
            for (_uint_t p = transpose_ap[k]; p < transpose_ap[k + 1]; ++p)
            {
                _uint_t j = transpose_ai[p];
                if (mark[j] != sym_mark)
                {
                    mark[j] = sym_mark;
                    extra[added++] = j;
                }
            }
        }
        for (_uint_t c = child[k]; c != HYPERLU_EMPTY; c = sibling[c])
        {
            if (c == base) continue;
            for (_uint_t p = ap[c] + 2; p < ap[c + 1]; ++p)
            {
                _uint_t j = ai[p];
                if (mark[j] != sym_mark)
                {
                    mark[j] = sym_mark;
                    extra[added++] = j;
                }
            }
        }

        if (probe_base)
        {
            /* A long inherited tail can have only a handful of new candidates.
             * Probe it without touching a marker for every inherited column. */
            _uint_t keep = 0;
            for (_uint_t i = 0; i < added; ++i)
            {
                _uint_t j = extra[i], lo = first, hi = end;
                while (lo < hi)
                {
                    _uint_t mid = lo + (hi - lo) / 2;
                    if (ai[mid] < j) lo = mid + 1;
                    else hi = mid;
                }
                if (lo == end || ai[lo] != j) extra[keep++] = j;
            }
            added = keep;
        }

        size_t count = (size_t)(end - first) + added + 1;
        if (used + count > upper->capacity)
        {
            size_t capacity = upper->capacity * 2 + count + 64;
            if (capacity > limit) return HYPERLU_ERR_ARGUMENT;
            _uint_t *indices = (_uint_t *)realloc(ai, capacity * sizeof(*ai));
            if (!indices) return HYPERLU_ERR_OOM;
            upper->ai = ai = indices;
            upper->capacity = capacity;
        }
        sort_uint_asc(extra, added);
        size_t out = used;
        ai[out++] = k;
        _uint_t add = 0;
        while (first < end && add < added)
        {
            _uint_t lhs = ai[first], rhs = extra[add];
            if (lhs < rhs) { ai[out++] = lhs; first++; }
            else { ai[out++] = rhs; add++; }
        }
        if (first < end)
            memcpy(ai + out, ai + first, (size_t)(end - first) * sizeof(*ai));
        else if (add < added)
            memcpy(ai + out, extra + add, (size_t)(added - add) * sizeof(*extra));
        for (size_t p = used + 1; p < used + count; ++p) lower_count[ai[p]]++;
        if (count > 1)
        {
            /* The smallest off-diagonal column is the elimination parent. */
            _uint_t parent = ai[used + 1];
            sibling[k] = child[parent];
            child[parent] = k;
        }
        used += count;
        ap[k + 1] = (_uint_t)used;
    }
    upper->used = used;
    return HYPERLU_OK;
}

/* Transpose the strict lower triangle and test the symmetry of the input.
 * For near-symmetric input, the ordered upper triangle and these transpose
 * rows together describe the same symmetric envelope used for factorization. */
static int build_envelope_transpose(const HyperLUContext *ctx, size_t mismatch,
                                    _uint_t *counts, _uint_t *mark,
                                    _uint_t **out_ap, _uint_t **out_ai, int *expanded)
{
    _uint_t n = ctx->n;
    int infer_symmetry = mismatch == SIZE_MAX;
    size_t lower = 0;
    double tolerance = 0.0;
    /* HyperLU heuristic for complex envelopes, archived in
     * docs/experiments/H1-001/baseline.patch. The density estimate only
     * admits a trial. hyperlu_symbolic_lu_static checks actual fill and
     * falls back to asymmetric symbolic LU if the expanded budget fails. */
    int wide = ctx->is_complex && n >= 3000 && ctx->stat[4] > 0.0 &&
               ctx->stat[3] >= 70.0 * ctx->stat[4];
    double fraction = wide ? 1.1 : 0.05;
    if (!infer_symmetry)
    {
        /* Analyze already built the undirected union on the matched graph. */
        if (mismatch == 0) return HYPERLU_OK;
        tolerance = fraction * (double)(ctx->nnz - n + 1);
        if ((double)mismatch > tolerance) return HYPERLU_ERR_ARGUMENT;
        *expanded = (double)mismatch > 0.05 * (double)(ctx->nnz - n + 1);
    }

    memset(counts, 0, (size_t)n * sizeof(*counts));
    for (_uint_t k = 0; k < n; ++k)
    {
        int diagonal = 0;
        for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1]; ++p)
        {
            _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
            if (j < k) { ++counts[j]; ++lower; }
            else if (j == k) diagonal = 1;
        }
        if (!diagonal) return HYPERLU_ERR_ARGUMENT;
    }
    size_t off_diag = (size_t)ctx->b_ap[n] - n;
    if (infer_symmetry)
    {
        size_t upper = off_diag - lower;
        size_t unbalanced = lower > upper ? lower - upper : upper - lower;
        tolerance = fraction * (double)(off_diag + 1);
        if ((double)unbalanced > tolerance) return HYPERLU_ERR_ARGUMENT;
        *expanded = (double)unbalanced > 0.05 * (double)(off_diag + 1);
    }

    _uint_t *ap = malloc(((size_t)n + 1) * sizeof(*ap));
    _uint_t *ai = malloc((lower ? lower : 1) * sizeof(*ai));
    if (!ap || !ai)
    {
        free(ap);
        free(ai);
        return HYPERLU_ERR_OOM;
    }
    ap[0] = 0;
    for (_uint_t k = 0; k < n; ++k)
    {
        ap[k + 1] = ap[k] + counts[k];
        counts[k] = ap[k];
    }
    for (_uint_t k = 0; k < n; ++k)
        for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1]; ++p)
        {
            _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
            if (j < k) ai[counts[j]++] = k;
        }

    if (infer_symmetry)
    {
        size_t common = 0;
        memset(mark, 0, (size_t)n * sizeof(*mark));
        for (_uint_t k = 0; k < n; ++k)
        {
            for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1]; ++p)
            {
                _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
                if (j > k) mark[j] = k + 1;
            }
            for (_uint_t p = ap[k]; p < ap[k + 1]; ++p)
                common += mark[ai[p]] == k + 1;
        }
        mismatch = off_diag - 2 * common;
        *expanded |= (double)mismatch > 0.05 * (double)(off_diag + 1);
        if (mismatch == 0 || (double)mismatch > tolerance)
        {
            free(ap);
            free(ai);
            return mismatch == 0 ? HYPERLU_OK : HYPERLU_ERR_ARGUMENT;
        }
    }
    *out_ap = ap;
    *out_ai = ai;
    return HYPERLU_OK;
}

int hyperlu_symbolic_lu_static(HyperLUContext *ctx, size_t sym_mismatch)
{
    _uint_t n = ctx->n, k;
    _uint_t *flag, *stack, *dfs_pos, *xi, *u_list;
    _uint_t mark = 1;
    _uint_t *l_ap, *u_ap, *l_ai, *u_ai;
    size_t l_cap, u_cap, l_pos = 0, u_pos = 0;
    int symmetric_pattern = 0;
    size_t nnz_b = ctx->nnz;
    size_t max_entries = (size_t)n * 2 + nnz_b * 64 + 1024;
    if (max_entries > 40000000ULL) max_entries = 40000000ULL;

    ctx->has_sym_lu = 0;
    if (n == 0) return HYPERLU_OK;

    /* Initial estimate from predicted NNZ (stat[4]) or 4*nnz */
    {
        size_t est = (ctx->stat[4] > 0.0) ? (size_t)(ctx->stat[4] * 0.65) : (nnz_b * 4);
        if (est < nnz_b + n) est = nnz_b + n;
        if (est > max_entries) est = max_entries;
        l_cap = est + n + 64;
        u_cap = est + n + 64;
    }

    flag    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    stack   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    dfs_pos = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    xi      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    u_list  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    l_ap    = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    u_ap    = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    l_ai    = (_uint_t *)malloc(l_cap * sizeof(_uint_t));
    u_ai    = (_uint_t *)malloc(u_cap * sizeof(_uint_t));

    if (!flag || !stack || !dfs_pos || !xi || !u_list || !l_ap || !u_ap || !l_ai || !u_ai)
    {
        free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
        free(l_ap); free(u_ap); free(l_ai); free(u_ai);
        return HYPERLU_ERR_OOM;
    }

    if (ctx->etree)
    {
        _uint_t *transpose_ap = NULL, *transpose_ai = NULL;
        int expanded = 0;
        int rc = build_envelope_transpose(ctx, sym_mismatch, u_list, flag,
                                          &transpose_ap, &transpose_ai, &expanded);
        if (rc == HYPERLU_OK)
        {
            SymbolicUpper upper = {u_ap, u_ai, u_cap, 0};
            SymmetricFillWork work = {flag, stack, dfs_pos, xi, u_list};
            size_t envelope_limit = max_entries + n;
            if (expanded)
            {
                /* The score counts both strict triangles, excluding the diagonal. */
                double budget = 0.60 * ctx->stat[4] + n;
                if (budget < envelope_limit) envelope_limit = (size_t)budget;
            }
            rc = build_symmetric_upper(ctx, &upper, &work, transpose_ap, transpose_ai,
                                       max_entries + n);
            if (rc == HYPERLU_OK && upper.used > envelope_limit)
                rc = HYPERLU_ERR_ARGUMENT;
            u_ai = upper.ai;
            u_cap = upper.capacity;
            if (rc == HYPERLU_OK && upper.used - n > l_cap)
            {
                size_t capacity = upper.used - n;
                _uint_t *indices = realloc(l_ai, capacity * sizeof(*indices));
                if (indices)
                {
                    l_ai = indices;
                    l_cap = capacity;
                }
                else rc = HYPERLU_ERR_OOM;
            }
            if (rc == HYPERLU_OK)
            {
                u_pos = upper.used;
                l_pos = u_pos - n;
                l_ap[0] = 0;
                for (k = 0; k < n; ++k)
                {
                    l_ap[k + 1] = l_ap[k] + u_list[k];
                    u_list[k] = l_ap[k];
                }
                for (k = 0; k < n; ++k)
                    for (_uint_t p = u_ap[k] + 1; p < u_ap[k + 1]; ++p)
                        l_ai[u_list[u_ai[p]]++] = k;
                symmetric_pattern = 1;
            }
        }
        free(transpose_ap);
        free(transpose_ai);
        if (symmetric_pattern) goto SYM_LU_COMMIT;
        memset(flag, 0, (size_t)n * sizeof(*flag));
    }

    /* General asymmetric exact static-pivot symbolic LU via Gilbert-Peierls DFS + Eisenstat-Liu pruning */
    l_ap[0] = 0;
    u_ap[0] = 0;
    {
        _uint_t *u_prune_end = (_uint_t *)malloc((size_t)(n ? n : 1) * sizeof(_uint_t));
        _uint_t *u_cur       = (_uint_t *)malloc((size_t)(n ? n : 1) * sizeof(_uint_t));
        if (!u_prune_end || !u_cur)
        {
            free(u_prune_end); free(u_cur);
            free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
            free(l_ap); free(u_ap); free(l_ai); free(u_ai);
            return HYPERLU_ERR_OOM;
        }

    for (k = 0; k < n; ++k)
    {
        _uint_t bs = ctx->b_ap[k], be = ctx->b_ap[k + 1], p;
        _uint_t top = n, u_cnt = 0, l_cnt;
        int has_diag = 0;

        mark++;
        if (mark >= (_uint_t)0x70000000U) { memset(flag, 0, (size_t)n * sizeof(_uint_t)); mark = 1; }

        /* Mark & DFS using step indices directly (col_to_step[b_ai[p]]) */
        for (p = bs; p < be; ++p)
        {
            _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
            if (sc == k) { has_diag = 1; flag[sc] = mark; continue; }
            if (flag[sc] == mark) continue;
            flag[sc] = mark;

            if (sc < k)
            {
                _int_t head = 0;
                stack[0] = sc;
                dfs_pos[0] = u_ap[sc] + 1; /* skip diagonal slot */
                while (head >= 0)
                {
                    _uint_t j = stack[head];
                    _uint_t pp = dfs_pos[head];
                    _uint_t pe = u_prune_end[j];
                    int pushed = 0;
                    while (pp < pe)
                    {
                        _uint_t nb = u_ai[pp++];
                        if (nb == k) { has_diag = 1; flag[nb] = mark; continue; }
                        if (flag[nb] != mark)
                        {
                            flag[nb] = mark;
                            if (nb < k)
                            {
                                dfs_pos[head] = pp;
                                head++;
                                stack[head] = nb;
                                dfs_pos[head] = u_ap[nb] + 1;
                                pushed = 1;
                                break;
                            }
                            else
                            {
                                u_list[u_cnt++] = nb;
                            }
                        }
                    }
                    if (!pushed)
                    {
                        xi[--top] = j;
                        head--;
                    }
                }
            }
            else
            {
                u_list[u_cnt++] = sc;
            }
        }

        if (!has_diag)
        {
            /* Should never happen after matching, safe bailout */
            free(u_prune_end);
            free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
            free(l_ap); free(u_ap); free(l_ai); free(u_ai);
            return HYPERLU_OK;
        }

        l_cnt = n - top;
        if (l_pos + l_cnt > l_cap)
        {
            size_t ncap = l_cap * 2 + l_cnt + 64;
            _uint_t *ni;
            if (ncap > max_entries + n)
            {
                free(u_prune_end);
                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                return HYPERLU_OK;
            }
            ni = (_uint_t *)realloc(l_ai, ncap * sizeof(_uint_t));
            if (!ni)
            {
                free(u_prune_end);
                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                return HYPERLU_ERR_OOM;
            }
            l_ai = ni; l_cap = ncap;
        }
        if (u_pos + 1 + u_cnt > u_cap)
        {
            size_t ncap = u_cap * 2 + u_cnt + 64;
            _uint_t *ni;
            if (ncap > max_entries + n)
            {
                free(u_prune_end);
                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                return HYPERLU_OK;
            }
            ni = (_uint_t *)realloc(u_ai, ncap * sizeof(_uint_t));
            if (!ni)
            {
                free(u_prune_end);
                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                return HYPERLU_ERR_OOM;
            }
            u_ai = ni; u_cap = ncap;
        }

        /* Keep U[k] sorted for pruning and sort L after the traversal. */
        if (l_cnt > 0)
        {
            memcpy(l_ai + l_pos, xi + top, (size_t)l_cnt * sizeof(_uint_t));
            l_pos += l_cnt;
        }
        l_ap[k + 1] = (_uint_t)l_pos;

        u_ai[u_pos++] = k;
        if (u_cnt > 0)
        {
            memcpy(u_ai + u_pos, u_list, (size_t)u_cnt * sizeof(_uint_t));
            sort_uint_asc(u_ai + u_pos, u_cnt);
            u_pos += u_cnt;
        }
        u_ap[k + 1] = (_uint_t)u_pos;
        u_prune_end[k] = (_uint_t)u_pos;
        u_cur[k] = u_ap[k] + 1U;

        /* Eisenstat-Liu symmetric pruning via O(1) amortized monotonic pointer u_cur[pr_row] */
        for (_uint_t q = top; q < n; ++q)
        {
            _uint_t pr_row = xi[q];
            _uint_t pe = u_prune_end[pr_row];
            _uint_t ptr = u_cur[pr_row];
            while (ptr < pe && u_ai[ptr] < k) ptr++;
            u_cur[pr_row] = ptr;
            if (ptr < pe && u_ai[ptr] == k)
                u_prune_end[pr_row] = ptr + 1U;
        }
    }
    free(u_prune_end);
    free(u_cur);
    }
    sort_symbolic_lower(n, l_ap, l_ai, flag, stack);

SYM_LU_COMMIT:
    free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);

    /* Commit flat symbolic LU into context */
    {
        size_t esz = ctx->is_complex ? 2 : 1;
        free(ctx->lu_l_ap); free(ctx->lu_l_ai); free(ctx->lu_l_ax);
        free(ctx->lu_u_ap); free(ctx->lu_u_ai); free(ctx->lu_u_ax);
        ctx->lu_l_ap = l_ap;
        ctx->lu_l_ai = l_ai;
        ctx->lu_l_ax = (_double_t *)malloc(((l_pos ? l_pos : 1) * esz) * sizeof(_double_t));
        ctx->lu_u_ap = u_ap;
        ctx->lu_u_ai = u_ai;
        ctx->lu_u_ax = (_double_t *)malloc(((u_pos ? u_pos : 1) * esz) * sizeof(_double_t));
        if (!ctx->lu_l_ax || !ctx->lu_u_ax)
        {
            return HYPERLU_ERR_OOM;
        }

        ctx->flat_l_cap = (l_pos ? l_pos : 1);
        ctx->flat_u_cap = (u_pos ? u_pos : 1);
        ctx->flat_alloc_bytes = l_cap * sizeof(_uint_t) + ctx->flat_l_cap * esz * sizeof(_double_t)
                              + u_cap * sizeof(_uint_t) + ctx->flat_u_cap * esz * sizeof(_double_t);
    }
    ctx->nnz_l = l_pos + n;
    ctx->nnz_u = u_pos;
    ctx->use_flat_lu = 1;
    ctx->has_sym_lu = 1;

    try_build_mf(ctx, symmetric_pattern);
    if (!ctx->mf_valid)
    {
        hyperlu_build_supernodes(ctx);
        hyperlu_build_refactor_deps(ctx);
    }
    hyperlu_btf_update_f_steps(ctx);

    ctx->solve_flops = (ctx->is_complex ? 8.0 : 2.0) * (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz) +
                       (ctx->is_complex ? 6.0 : 1.0) * (double)n;
    ctx->stat[8]  = (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz);
    ctx->stat[9]  = (double)ctx->nnz_l;
    ctx->stat[10] = (double)ctx->nnz_u;
    if (ctx->stat[16] == HYPERLU_ORD_DIRECTED)
    {
        double updates = 0.0;
        for (size_t p = 0; p < l_pos; ++p)
        {
            _uint_t col = l_ai[p];
            updates += u_ap[col + 1] - u_ap[col] - 1;
        }
        ctx->stat[3] = 2.0 * updates;
        ctx->stat[4] = (double)(l_pos + u_pos - n);
    }
    return HYPERLU_OK;
}

void hyperlu_btf_update_f_steps(HyperLUContext *ctx)
{
    size_t p;
    if (!ctx || !ctx->btf_active || !ctx->btf_has_f || !ctx->btf_f_step || !ctx->btf_f_ai)
        return;
    for (p = 0; p < ctx->btf_f_nnz; ++p)
        ctx->btf_f_step[p] = ctx->col_to_step[ctx->btf_f_ai[p]];
}

void hyperlu_btf_update_f_values(HyperLUContext *ctx, const _double_t *ax)
{
    _uint_t k, n;
    if (!ctx || !ctx->btf_active || !ctx->btf_has_f || !ctx->btf_f_ax || !ax)
        return;
    n = ctx->n;
    if (ctx->is_complex)
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t fp = ctx->btf_f_ap[k], fe = ctx->btf_f_ap[k + 1];
            double rs;
            if (fp >= fe) continue;
            rs = (ctx->row_scale ? ctx->row_scale[ctx->row_perm[k]] : 1.0) *
                 (ctx->dyn_rscale ? ctx->dyn_rscale[k] : 1.0);
            for (; fp < fe; ++fp)
            {
                _uint_t orig_c = ctx->btf_f_ai[fp];
                size_t mp = ctx->btf_f_map[fp];
                double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
                double s = rs * cs;
                ctx->btf_f_ax[2 * fp]     = s * ax[2 * mp];
                ctx->btf_f_ax[2 * fp + 1] = s * ax[2 * mp + 1];
            }
        }
    }
    else
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t fp = ctx->btf_f_ap[k], fe = ctx->btf_f_ap[k + 1];
            double rs;
            if (fp >= fe) continue;
            rs = (ctx->row_scale ? ctx->row_scale[ctx->row_perm[k]] : 1.0) *
                 (ctx->dyn_rscale ? ctx->dyn_rscale[k] : 1.0);
            for (; fp < fe; ++fp)
            {
                _uint_t orig_c = ctx->btf_f_ai[fp];
                double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
                ctx->btf_f_ax[fp] = rs * ax[ctx->btf_f_map[fp]] * cs;
            }
        }
    }
}

/* Layer 4. A failed optional static plan leaves dynamic pivoting available. */
void hyperlu_prepare_numeric_plan(HyperLUContext *ctx, size_t sym_mismatch)
{
    if (ctx->n && (int)ctx->cfg[3] != ORDERING_NATURAL && ctx->stat[4] <= 120000000.0)
        if (hyperlu_symbolic_lu_static(ctx, sym_mismatch) != HYPERLU_OK)
            ctx->has_sym_lu = 0;
}
