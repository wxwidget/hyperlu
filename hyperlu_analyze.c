#include "hyperlu_internal.h"

/* Layer 3. Candidate search and ordering policy. */
static void *temp_order_worker(void *arg)
{
    HyperLUContext *ctx = (HyperLUContext *)arg;
    for (;;)
    {
        int idx = __atomic_fetch_add(&ctx->par_order_next, 1, __ATOMIC_RELAXED);
        if (idx >= ctx->par_order_count) break;
        hyperlu_run_ordering_candidate(ctx, &ctx->par_order_cands[idx]);
    }
    return NULL;
}

static void run_order_cands_parallel_temp(HyperLUContext *ctx, int count)
{
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nt, i;
    pthread_t th[6];
    int created = 0;

    if (ncpu < 1) ncpu = 1;
    nt = (int)ncpu;
    if (nt > count) nt = count;
    if (nt > 6) nt = 6;
    if (nt <= 1)
    {
        for (i = 0; i < count; ++i)
            hyperlu_run_ordering_candidate(ctx, &ctx->par_order_cands[i]);
        return;
    }

    for (i = 0; i < nt - 1; ++i)
    {
        if (pthread_create(&th[created], NULL, temp_order_worker, ctx) == 0)
            created++;
    }
    temp_order_worker(ctx);
    for (i = 0; i < created; ++i)
        pthread_join(th[i], NULL);
}

/* H1-004. Each original undirected edge contributes to one later
 * degree d. The score is 2 sum d^2 and the last degree is zero.
 * For integer d, d^2 >= (2q+1)d - q(q+1). With q=floor(m/(n-1))
 * this gives a fill-independent bound, including disconnected graphs.
 * Apply only to small serial batches where these integers are exact. */
static double ordering_lower_bound(_uint_t n, _uint_t arcs, int use_nnz)
{
    if (use_nnz || n < 2) return (double)arcs;
    double edges = arcs / 2;
    double q = floor(edges / (n - 1));
    return 2 * ((2 * q + 1) * edges - q * (q + 1) * (n - 1));
}

/* H1-007. Use one quotient-graph traversal to screen inexpensive patterns.
 * Like CHOLMOD nmethods, compare predicted fill and work per entry. Here
 * both scores refer to the undirected union, not the numerical LU.
 * These are empirical budgets, not bounds on the winning ordering. */
static int inexpensive_pattern(const HyperluOrderCand *c, _uint_t arcs)
{
    return arcs && c->pred_nnz > 0 && c->pred_flops >= 0 &&
           c->pred_nnz <= 8.0 * arcs && c->pred_flops <= 192.0 * c->pred_nnz;
}

/* C10-017. For low-degree circuit graphs compare the predicted work
 * per factor entry (sum d^2 / sum d) before paying for a second traversal.
 * These are cost heuristics for the undirected envelope, not LU bounds.
 * Keep each probe in its original slot for tie breaking and full fallback. */
static int screen_sparse_order(HyperLUContext *ctx, HyperluOrderCand *candidates,
                               int count, _uint_t arcs, int *first, int *second)
{
    for (int i = 0; i < count; ++i)
    {
        if (candidates[i].method == ORDERING_AMO2)
            *first = i;
        if (candidates[i].method == ORDERING_AMO3)
            *second = i;
    }

    int alternate = *second;
    *second = -1;
    if (*first < 0 || hyperlu_run_ordering_candidate(ctx, &candidates[*first]) != HYPERLU_OK)
        return 0;
    const HyperluOrderCand *a = &candidates[*first];
    if (a->pred_nnz > 0 && a->pred_nnz <= 3.0 * arcs && a->pred_flops >= 0 &&
        a->pred_flops <= 32.0 * a->pred_nnz)
        return 1;

    *second = alternate;
    if (*second < 0 || hyperlu_run_ordering_candidate(ctx, &candidates[*second]) != HYPERLU_OK)
        return 0;
    const HyperluOrderCand *b = &candidates[*second];
    if (inexpensive_pattern(a, arcs) && inexpensive_pattern(b, arcs))
        return 1;

    /* Above the normal work budget require both estimates to agree
     * within 1/8, and cap the work and fill of both candidates. */
    double fill = fmax(a->pred_nnz, b->pred_nnz);
    double work = fmax(a->pred_flops, b->pred_flops);
    return fill > 0 && work > 0 && fill <= 6.0 * arcs &&
           work <= 256.0 * fmin(a->pred_nnz, b->pred_nnz) &&
           fill <= 1.125 * fmin(a->pred_nnz, b->pred_nnz) &&
           work <= 1.125 * fmin(a->pred_flops, b->pred_flops);
}

/* C10-020. The input is the simple symmetric union. Eliminating an
 * independent set preserves each selected degree d and induces a clique
 * on its neighbours. For d <= 3 the d*(d-1) new arcs fit in the 2*d
 * deleted slots. Charge the prefix once, order only the residual graph.
 * See docs/experiments/C10-020 for the cost model and limits. */
static int contract_order(int depth, _uint_t n, const _uint_t *ap, const _uint_t *ai, _uint_t dense,
                          _uint_t *perm, HyperluOrderCand *res)
{
    _uint_t *map = calloc(n, sizeof(*map)), *vertices = malloc((size_t)n * sizeof(*map));
    _uint_t *ptr = malloc(((size_t)n + 1) * sizeof(*map)), *cols = NULL;
    _uint_t *mark = calloc(n, sizeof(*mark)), *order = malloc((size_t)n * sizeof(*map));
    int ok = 0;
    if (!map || !vertices || !ptr || !mark || !order)
        goto done;
    _uint_t cut = 0, core = 0;
    double fill = 0, work = 0;
    for (_uint_t pass = 0; pass <= 1; ++pass)
        for (_uint_t i = 0; i < n; ++i)
        {
            _uint_t d = ap[i + 1] - ap[i];
            if (map[i] || d > 3 || (pass == 0 ? d > 2 : d <= 2))
                continue;
            map[i] = HYPERLU_EMPTY;
            perm[cut++] = i;
            fill += 2 * d;
            work += 2 * d * d;
            for (_uint_t q = ap[i]; q < ap[i + 1]; ++q)
                map[ai[q]] = 1;
        }
    if (cut < n / 5 || cut == n)
        goto done;
    for (_uint_t i = 0; i < n; ++i)
        if (map[i] != HYPERLU_EMPTY)
        {
            map[i] = core;
            vertices[core++] = i;
        }
    cols = malloc((size_t)ap[n] * sizeof(*cols));
    if (!cols)
        goto done;
    _uint_t len = 0;
    for (_uint_t i = 0; i < core; ++i)
    {
        _uint_t v = vertices[i];
        ptr[i] = len;
        mark[i] = i + 1;
        for (_uint_t q = ap[v]; q < ap[v + 1]; ++q)
        {
            _uint_t w = ai[q];
            if (map[w] == HYPERLU_EMPTY)
            {
                for (_uint_t t = ap[w]; t < ap[w + 1]; ++t)
                {
                    _uint_t j = map[ai[t]];
                    if (mark[j] == i + 1)
                        continue;
                    mark[j] = i + 1;
                    cols[len++] = j;
                }
            }
            else if (mark[map[w]] != i + 1)
            {
                mark[map[w]] = i + 1;
                cols[len++] = map[w];
            }
        }
    }
    ptr[core] = len;
    HyperluOrderCand cost = {.method = ORDERING_AMO2, .perm = order};
    if (!(depth < 3 && core >= 1024 &&
          contract_order(depth + 1, core, ptr, cols, dense, order, &cost)) &&
        hyperlu_compute_ordering_with_cost(ORDERING_AMO2, core, ptr, cols, dense, &cost))
        goto done;
    /* Reinsert each independent pivot immediately before its first
     * surviving neighbour. It commutes with every earlier core pivot.
     * Recycle mark for inverse ranks, ptr for heads and map for links. */
    for (_uint_t i = 0; i < core; ++i)
    {
        mark[order[i]] = i;
        ptr[i] = HYPERLU_EMPTY;
    }
    for (_uint_t i = cut; i > 0; --i)
    {
        _uint_t v = perm[i - 1], first = core - 1;
        for (_uint_t q = ap[v]; q < ap[v + 1]; ++q)
            if (mark[map[ai[q]]] < first)
                first = mark[map[ai[q]]];
        map[v] = ptr[first];
        ptr[first] = v;
    }
    _uint_t out = 0;
    for (_uint_t i = 0; i < core; ++i)
    {
        for (_uint_t v = ptr[i]; v != HYPERLU_EMPTY; v = map[v])
            perm[out++] = v;
        perm[out++] = vertices[order[i]];
    }
    res->pred_flops = cost.pred_flops + work;
    res->pred_nnz = cost.pred_nnz + fill;
    res->method = HYPERLU_ORD_CONTRACT;
    ok = 1;
done:
    free(map);
    free(vertices);
    free(ptr);
    free(cols);
    free(mark);
    free(order);
    return ok;
}

/* C10-021. Brent (1974) motivates the work/span decomposition. This
 * heuristic prices streamed factor entries at four arithmetic units each.
 * It models a symmetric elimination tree, not the eventual pivoted LU DAG. */
static double parallel_order_score(const HyperluOrderCand *c, _uint_t n, int workers)
{
    double work = c->pred_flops + 4 * c->pred_nnz + n;
    return work / workers + (1.0 - 1.0 / workers) * c->span;
}

/* C10-024. Each degree-one vertex can be removed without introducing
 * any fill. Use their frequency only as a cheap admission heuristic for
 * the independent-set probe. It does not bound the cost of the core.
 * Inspect CSR offsets only and stop once the quota has been met. */
static int has_leaf_fringe(_uint_t n, const _uint_t *ap)
{
    _uint_t needed = (n + 255) / 256;
    for (_uint_t i = 0; i < n; ++i)
        if (ap[i + 1] - ap[i] == 1 && --needed == 0) return 1;
    return 0;
}

/* Every worker reads the same graph until dispatch joins. Preserve the
 * method list order when breaking equal-cost ties, including on SCCs. */
static HyperluOrderCand select_order(HyperLUContext *ctx, _uint_t n, _uint_t *ap,
                                     _uint_t *ai, _uint_t dense, const int *methods,
                                     int count, _uint_t *perm, int block)
{
    /* For a leaf-rich parallel graph try one contracted core before
     * launching the full-graph AMO pair. Keep the C10-020 work guard
     * and the original fallback, including explicit full search. */
    int parallel = (int)ctx->cfg[3] == ORDERING_BEST_PARALLEL && n >= 256;
    /* C10-026. BTF components are ordered separately (Davis & Natarajan,
     * 2010). A pool dispatch per component can dominate a short ordering.
     * Try the existing independent-set contraction down to its recursion
     * threshold, preserving the leaf, fill and work guards below. */
    _uint_t min_contract = block && parallel ? 1024 : 16384;
    if (ai && ctx->has_static_scale && !ctx->is_complex && !ctx->disable_schur &&
        ctx->cfg[27] == 0 && ctx->cfg[22] >= 0 && n >= min_contract && n <= 1048576 &&
        ap[n] >= 3 * n && ap[n] <= 6 * n &&
        ((int)ctx->cfg[3] == ORDERING_BEST_SEQUENTIAL ||
         (parallel && ctx->threads_created && ctx->pool_size > 1 && has_leaf_fringe(n, ap))))
    {
        HyperluOrderCand reduced = {0};
        if (contract_order(0, n, ap, ai, dense, perm, &reduced) &&
            reduced.pred_nnz > 0 && reduced.pred_nnz <= 3.0 * ap[n] &&
            reduced.pred_flops <= 32.0 * reduced.pred_nnz)
            return reduced;
    }
    HyperluOrderCand candidates[7] = {0};
    /* C10-002 shortlist. Explicit orderings and minimum-fill mode keep
     * their original semantics. Positive cfg[27] keeps the previous shortlist. */
    int fast = ctx->cfg[27] > 0 && (int)ctx->cfg[3] == ORDERING_BEST_SEQUENTIAL &&
               ctx->cfg[22] >= 0 && !ctx->disable_schur && n > 512;
    for (int i = 0; i < count; ++i) candidates[i].method = methods[i];
    ctx->par_order_n = n;
    ctx->par_sym_ap = ap;
    ctx->par_sym_ai = ai;
    ctx->par_dense_thresh = dense;
    ctx->par_order_cands = candidates;
    ctx->par_order_count = count;
    ctx->par_order_next = 0;
    int priced = 0;
    if (parallel && ctx->threads_created && ctx->pool_size > 1)
    {
        /* Probe the adjacent AMO slots in place. If a method list changes,
         * the ordinary full race still works and retains its tie order. */
        if (ai && ctx->has_static_scale && !ctx->is_complex && !ctx->disable_schur &&
            ctx->cfg[27] == 0 && ctx->cfg[22] >= 0 && n >= 16384 && n <= 1048576 &&
            ap[n] >= 3 * n && ap[n] <= 6 * n)
        {
            for (int i = 1; i < count; ++i)
            {
                if (!((methods[i - 1] == ORDERING_AMO2 && methods[i] == ORDERING_AMO3) ||
                      (methods[i - 1] == ORDERING_AMO3 && methods[i] == ORDERING_AMO2)))
                    continue;
                HyperluOrderCand *pair = candidates + i - 1;
                pair[0].measure_span = pair[1].measure_span = 1;
                ctx->par_order_cands = pair;
                ctx->par_order_count = 2;
                ctx->active_threads = 2;
                hyperlu_parallel_dispatch(ctx, HYPERLU_JOB_ORDERING);
                ctx->par_order_cands = candidates;
                ctx->par_order_count = count;
                ctx->par_order_next = 0;
                priced = pair[0].status == HYPERLU_OK && pair[1].status == HYPERLU_OK &&
                         pair[0].span > 0 && pair[1].span > 0 &&
                         inexpensive_pattern(&pair[0], ap[n]) && inexpensive_pattern(&pair[1], ap[n]);
                break;
            }
        }
        if (!priced)
        {
            ctx->active_threads = ctx->pool_size < count ? ctx->pool_size : count;
            hyperlu_parallel_dispatch(ctx, HYPERLU_JOB_ORDERING);
        }
    }
    else if (parallel && (!block || n >= 512))
        run_order_cands_parallel_temp(ctx, count);
    else
    {
        int use_nnz = ctx->cfg[22] < 0;
        double bound = n <= 512 ? ordering_lower_bound(n, ap[n], use_nnz) : -1;
        int probe = -1, second = -1;
        int accept = 0;
        int screen = fast;
#ifdef HYPERLU_TRY_AMO2
        screen = 1;
#endif
        if (ctx->cfg[27] == 0 && !ctx->is_complex && !ctx->disable_schur &&
            !use_nnz && (int)ctx->cfg[3] == ORDERING_BEST_SEQUENTIAL &&
            n >= 65536 && ap[n] && ap[n] <= 6.0 * n)
        {
            accept = screen_sparse_order(ctx, candidates, count, ap[n], &probe, &second);
        }
        else if (screen && !block && !ctx->disable_schur && !ctx->is_complex && !use_nnz &&
            (int)ctx->cfg[3] == ORDERING_BEST_SEQUENTIAL)
        {
            for (int i = 0; i < count; ++i)
                if (methods[i] == ORDERING_AMO2)
                {
                    probe = i;
                    if (hyperlu_run_ordering_candidate(ctx, &candidates[i]) == HYPERLU_OK)
                        accept = inexpensive_pattern(&candidates[i], ap[n]);
                    break;
                }
        }
        /* A shortlist is only safe as a cost screen. If neither estimate
         * fits the H1-007 budget, restore the full race. Keep both computed
         * candidates in their original slots so ties remain deterministic. */
        if (fast && !accept)
        {
            for (int i=0; i<count; ++i)
            {
                if (i == probe || (methods[i] != ORDERING_AMO2 && methods[i] != ORDERING_AMDF))
                    continue;
                if (probe < 0) probe = i;
                else second = i;
                if (hyperlu_run_ordering_candidate(ctx, &candidates[i]) == HYPERLU_OK &&
                    inexpensive_pattern(&candidates[i], ap[n])) accept = 1;
            }
        }
        /* On rejection reuse the probe in its original tie-break slot.
         * A later probe cannot beat an earlier exact lower-bound winner. */
        for (int i = 0; !accept && i < count; ++i)
        {
            HyperluOrderCand *candidate = &candidates[i];
            if (i != probe && i != second) hyperlu_run_ordering_candidate(ctx, candidate);
            if (candidate->status != HYPERLU_OK || !candidate->perm) continue;
            double score = use_nnz ? candidate->pred_nnz : candidate->pred_flops;
            if (score == bound) break;
        }
    }

    ctx->par_order_cands = NULL;
    ctx->par_order_count = 0;
    ctx->par_sym_ap = NULL;
    ctx->par_sym_ai = NULL;
    int best = -1;
    double minimum = 0;
    for (int i = 0; i < count; ++i)
    {
        HyperluOrderCand *c = &candidates[i];
        if (c->status != HYPERLU_OK || !c->perm) continue;
        double score = ctx->cfg[22] < 0 ? c->pred_nnz : c->pred_flops;
        if (priced) score = parallel_order_score(c, n, ctx->pool_size);
        if (best < 0 || score < minimum)
        {
            minimum = score;
            best = i;
        }
    }
    HyperluOrderCand result = {.method = ORDERING_NATURAL};
    if (best >= 0)
    {
        result = candidates[best];
        memcpy(perm, result.perm, (size_t)n * sizeof(*perm));
    }
    else
        for (_uint_t k = 0; k < n; ++k) perm[k] = k;
    result.perm = perm;
    for (int i = 0; i < count; ++i)
    {
        free(candidates[i].perm);
        if (i != best) free(candidates[i].parent);
    }
    return result;
}

int hyperlu_order_block(HyperLUContext *ctx, _uint_t n, _uint_t *ap, _uint_t *ai,
                        _uint_t dense, _uint_t *perm, int *method, double *flops, double *nnz)
{
    int mode = (int)ctx->cfg[3];
    if (mode >= ORDERING_AMD && mode <= ORDERING_AMDF)
    {
        int status = hyperlu_compute_ordering(mode, n, ap, ai, dense, perm);
        if (status != HYPERLU_OK) return status;
        *method = mode;
        return hyperlu_estimate_ordering_cost(n, ap, ai, perm, NULL, flops, nnz);
    }
    static const int methods[] = {ORDERING_AMO3, ORDERING_AMO2, ORDERING_AMDF,
                                  ORDERING_AMO1, ORDERING_AMM, ORDERING_AMD};
    HyperluOrderCand best = select_order(ctx, n, ap, ai, dense, methods, 6, perm, 1);
    if (n > 8) *method = best.method;
    *flops = best.pred_flops;
    *nnz = best.pred_nnz;
    return HYPERLU_OK;
}

static HyperluOrderCand order_full_graph(HyperLUContext *ctx, _uint_t *sym_ap,
                                          _uint_t *sym_ai, _uint_t dense_thresh, _uint_t *perm)
{
    _uint_t n = ctx->n;
    int ord_mode = (int)ctx->cfg[3];
    /* ORDERING_BEST_PARALLEL (2) or ORDERING_BEST_SEQUENTIAL (3):
     * Evaluate built-in AMD variants (+ FM ND+CCAMD for large bounded-degree meshes) */
    static const int cand_methods[7] = {
        HYPERLU_ORD_ND, ORDERING_AMDF, ORDERING_AMD, ORDERING_AMM,
        ORDERING_AMO2, ORDERING_AMO3, ORDERING_AMO1
    };
    static const int cand_large_nd[4] = {
        HYPERLU_ORD_ND, ORDERING_AMO2, ORDERING_AMO3, ORDERING_AMDF
    };
    static const int cand_large_amd[4] = {
        ORDERING_AMO2, ORDERING_AMO3, ORDERING_AMDF, ORDERING_AMD
    };
    int use_nd = 0;
    if (ord_mode == ORDERING_BEST_PARALLEL && n >= 8000)
    {
        _uint_t max_d = 0, vi;
        double avg_d = (double)sym_ap[n] / (double)n;
        for (vi = 0; vi < n; ++vi)
        {
            _uint_t dv = sym_ap[vi + 1] - sym_ap[vi];
            if (dv > max_d) max_d = dv;
        }
        if (max_d <= 256U && avg_d <= 96.0)
            use_nd = 1;
    }
    if (ord_mode == ORDERING_BEST_PARALLEL && n >= 20000)
        return select_order(ctx, n, sym_ap, sym_ai, dense_thresh,
                            use_nd ? cand_large_nd : cand_large_amd, 4, perm, 0);
    int offset = use_nd ? 0 : 1;
    return select_order(ctx, n, sym_ap, sym_ai, dense_thresh,
                        cand_methods + offset, 7 - offset, perm, 0);
}

int hyperlu_order_graph(HyperLUContext *ctx, const double *csr_ax, const _uint_t *col_match,
                        _uint_t *ord_perm, _uint_t **out_ap, _uint_t **out_ai,
                        int *method, _uint_t *height, double *flops, double *nnz)
{
    int ret, chosen_ord, ord_mode = (int)ctx->cfg[3];
    int is_cplx = ctx->is_complex, is_col = ctx->is_column_major;
    _uint_t n = ctx->n, i, dense_thresh, best_etree_h = 0;
    _uint_t *sym_ap = NULL, *sym_ai = NULL;
    double best_flops = 0.0, best_nnz = 0.0;
    /* Matched row col_match[c] places column c on the diagonal. */
    ret = hyperlu_build_sym_pattern(n, ctx->a_ap, ctx->a_ai, col_match, NULL, &sym_ap, &sym_ai);
    if (ret != HYPERLU_OK)
    {
        return ret;
    }

    /* Dense row threshold: cfg[4] * sqrt(n) */
    if (ctx->cfg[4] > 0.0)
        dense_thresh = (_uint_t)(ctx->cfg[4] * sqrt((double)n));
    else
        dense_thresh = n;
    if (dense_thresh < 16) dense_thresh = 16;

    /* Step 4: Ordering selection */
    if (ord_mode == ORDERING_NATURAL)
    {
        for (i = 0; i < n; ++i) ord_perm[i] = (_uint_t)i;
        chosen_ord = ORDERING_NATURAL;
        hyperlu_estimate_ordering_cost(n, sym_ap, sym_ai, ord_perm,
                                    &best_etree_h, &best_flops, &best_nnz);
    }
    else if (ord_mode >= ORDERING_AMD && ord_mode <= ORDERING_AMDF)
    {
        ret = hyperlu_compute_ordering(ord_mode, n, sym_ap, sym_ai, dense_thresh, ord_perm);
        if (ret != HYPERLU_OK)
        {
            free(sym_ap); free(sym_ai);
            return ret;
        }
        chosen_ord = ord_mode;
        hyperlu_estimate_ordering_cost(n, sym_ap, sym_ai, ord_perm,
                                    &best_etree_h, &best_flops, &best_nnz);
    }
    /* Try directed elimination on large, sparse, strongly asymmetric graphs. */
    else if ((ord_mode == ORDERING_BEST_PARALLEL || ord_mode == ORDERING_BEST_SEQUENTIAL) &&
             !is_cplx && ctx->cfg[22] >= 0.0 && n >= 16000 && n <= INT_MAX &&
             (double)sym_ap[n] <= 32.0 * (double)n &&
             (double)(ctx->nnz - n) < 0.75 * (double)sym_ap[n] &&
             ((!ctx->disable_schur && !is_col && csr_ax &&
               ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0 &&
               hyperlu_order_schur(ctx, col_match, ord_perm, &best_flops, &best_nnz) == HYPERLU_OK) ||
              hyperlu_order_directed(n, ctx->a_ap, ctx->a_ai, col_match, dense_thresh,
                                  ord_perm, &best_flops, &best_nnz) == HYPERLU_OK))
    {
        chosen_ord = HYPERLU_ORD_DIRECTED;
    }
    else
    {
        HyperluOrderCand best = order_full_graph(ctx, sym_ap, sym_ai, dense_thresh, ord_perm);
        if (best.parent)
        {
            ctx->etree = best.parent;
            ctx->misc_mem_bytes += (size_t)n * sizeof(*best.parent);
        }
        chosen_ord = best.method;
        best_flops = best.pred_flops;
        best_nnz = best.pred_nnz;
        best_etree_h = best.etree_height;
    }

    *out_ap = sym_ap;
    *out_ai = sym_ai;
    *method = chosen_ord;
    *height = best_etree_h;
    *flops = best_flops;
    *nnz = best_nnz;
    return HYPERLU_OK;
}
