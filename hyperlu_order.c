/*
 * hyperlu_order.c
 *
 * Matrix validation, Duff maximum-cardinality/weight transversal matching,
 * static equilibration scaling, symmetrized graph construction,
 * quotient-graph AMD / AMM / AMO1 / AMO2 / AMO3 / AMDF ordering engine,
 * and Gilbert-Ng-Peyton symbolic flop/nnz estimator.
 */

#include "hyperlu_internal.h"

/* ============================================================================
 * 1. Input Validation
 * ============================================================================ */

int hyperlu_check_matrix(
    _uint_t n,
    const _double_t *ax,
    const _uint_t *ai,
    const _uint_t *ap,
    int is_complex,
    size_t *out_nnz,
    char *errbuf,
    size_t errlen)
{
    _uint_t i;
    size_t p, nnz;
    _uint_t *seen;

    if (!ai || !ap)
    {
        if (errbuf) snprintf(errbuf, errlen, "NULL ai or ap array");
        return HYPERLU_ERR_ARGUMENT;
    }
    if (n == 0)
    {
        if (out_nnz) *out_nnz = 0;
        return HYPERLU_OK;
    }
    if (ap[0] != 0)
    {
        if (errbuf) snprintf(errbuf, errlen, "ap[0] must be 0");
        return HYPERLU_ERR_INPUT_DATA;
    }

    for (i = 0; i < n; ++i)
    {
        if (ap[i + 1] < ap[i])
        {
            if (errbuf) snprintf(errbuf, errlen, "ap is not non-decreasing at row %llu", (unsigned long long)i);
            return HYPERLU_ERR_INPUT_DATA;
        }
    }
    nnz = (size_t)ap[n];
    if (nnz > HYPERLU_INT_MAX_SAFE)
    {
        if (errbuf) snprintf(errbuf, errlen, "index overflow for current integer width");
        return HYPERLU_ERR_INT32_OVERFLOW;
    }

    /* Check indices, duplicates, and optional abnormal numerical values */
    seen = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!seen) return HYPERLU_ERR_OOM;

    for (i = 0; i < n; ++i)
    {
        _uint_t mark = i + 1;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            _uint_t c = ai[p];
            if (c >= n)
            {
                free(seen);
                if (errbuf) snprintf(errbuf, errlen, "column index out of range at row %llu", (unsigned long long)i);
                return HYPERLU_ERR_INPUT_DATA;
            }
            if (seen[c] == mark)
            {
                free(seen);
                if (errbuf) snprintf(errbuf, errlen, "duplicated entry at (%llu, %llu)", (unsigned long long)i, (unsigned long long)c);
                return HYPERLU_ERR_DUPLICATE;
            }
            seen[c] = mark;
            if (ax)
            {
                if (is_complex)
                {
                    if (hyperlu_is_bad_double(ax[2 * p]) || hyperlu_is_bad_double(ax[2 * p + 1]))
                    {
                        free(seen);
                        if (errbuf) snprintf(errbuf, errlen, "NaN/Inf value at (%llu, %llu)", (unsigned long long)i, (unsigned long long)c);
                        return HYPERLU_ERR_ABNORMAL_VAL;
                    }
                }
                else
                {
                    if (hyperlu_is_bad_double(ax[p]))
                    {
                        free(seen);
                        if (errbuf) snprintf(errbuf, errlen, "NaN/Inf value at (%llu, %llu)", (unsigned long long)i, (unsigned long long)c);
                        return HYPERLU_ERR_ABNORMAL_VAL;
                    }
                }
            }
        }
    }
    free(seen);

    if (out_nnz) *out_nnz = nnz;
    return HYPERLU_OK;
}

/* ============================================================================
 * 2. Maximum Transversal Matching (Duff's DFS augmenting path algorithm)
 *    Guarantees a zero-free diagonal if structurally nonsingular.
 * ============================================================================ */

int hyperlu_max_matching(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    _uint_t *row_match, /* out: row_match[r] = c */
    _uint_t *col_match, /* out: col_match[c] = r */
    _uint_t *sing_row)
{
    _uint_t i, matched = 0;
    _uint_t *visited, *stack_r, *stack_p, *lookahead;
    size_t p;

    if (n == 0) return HYPERLU_OK;

    visited   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    stack_r   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    stack_p   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    lookahead = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!visited || !stack_r || !stack_p || !lookahead)
    {
        free(visited); free(stack_r); free(stack_p); free(lookahead);
        return HYPERLU_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        row_match[i] = HYPERLU_EMPTY;
        col_match[i] = HYPERLU_EMPTY;
        lookahead[i] = ap[i];
    }

    /* Cheap pass 1: greedily match diagonal entries first (preserves symmetry & sparsity) */
    for (i = 0; i < n; ++i)
    {
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (ai[p] == i)
            {
                row_match[i] = i;
                col_match[i] = i;
                matched++;
                break;
            }
        }
    }

    /* Cheap pass 2: greedily match remaining unmatched rows to free columns */
    for (i = 0; i < n; ++i)
    {
        if (row_match[i] != HYPERLU_EMPTY) continue;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            _uint_t c = ai[p];
            if (col_match[c] == HYPERLU_EMPTY)
            {
                row_match[i] = c;
                col_match[c] = i;
                matched++;
                break;
            }
        }
    }

    /* Exact pass 3: O(E sqrt(V)) Hopcroft-Karp (multi-source BFS layering + disjoint DFS) */
    if (matched < n)
    {
        _uint_t *dist = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *queue = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *dfs_p = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!dist || !queue || !dfs_p)
        {
            free(dist); free(queue); free(dfs_p);
            free(visited); free(stack_r); free(stack_p); free(lookahead);
            return HYPERLU_ERR_OOM;
        }
        while (matched < n)
        {
            /* BFS from all currently unmatched rows */
            _uint_t qh = 0, qt = 0, found_layer = HYPERLU_EMPTY;
            for (i = 0; i < n; ++i)
            {
                if (row_match[i] == HYPERLU_EMPTY)
                {
                    dist[i] = 0;
                    queue[qt++] = i;
                }
                else
                {
                    dist[i] = HYPERLU_EMPTY;
                }
            }
            while (qh < qt)
            {
                _uint_t r = queue[qh++];
                _uint_t dr = dist[r];
                _uint_t pp, pend = ap[r + 1];
                if (dr >= found_layer) continue;
                for (pp = ap[r]; pp < pend; ++pp)
                {
                    _uint_t c = ai[pp];
                    _uint_t mr = col_match[c];
                    if (mr == HYPERLU_EMPTY)
                    {
                        found_layer = dr + 1;
                    }
                    else if (dist[mr] == HYPERLU_EMPTY)
                    {
                        dist[mr] = dr + 1;
                        queue[qt++] = mr;
                    }
                }
            }
            if (found_layer == HYPERLU_EMPTY)
            {
                /* Structurally singular: report first unmatched row */
                for (i = 0; i < n; ++i)
                {
                    if (row_match[i] == HYPERLU_EMPTY) { if (sing_row) *sing_row = i; break; }
                }
                free(dist); free(queue); free(dfs_p);
                free(visited); free(stack_r); free(stack_p); free(lookahead);
                return HYPERLU_ERR_STRUCT_SINGULAR;
            }
            /* Vertex-disjoint iterative DFS along shortest augmenting paths */
            for (i = 0; i < n; ++i) dfs_p[i] = ap[i];
            for (i = 0; i < n; ++i)
            {
                _int_t top = 0;
                int found = 0;
                _uint_t aug_c = HYPERLU_EMPTY;
                if (row_match[i] != HYPERLU_EMPTY) continue;
                stack_r[0] = i;
                while (top >= 0)
                {
                    _uint_t r = stack_r[top];
                    _uint_t dr = dist[r];
                    _uint_t pend = ap[r + 1];
                    _uint_t pp = dfs_p[r];
                    int pushed = 0;
                    while (pp < pend)
                    {
                        _uint_t c = ai[pp++];
                        _uint_t mr = col_match[c];
                        if (mr == HYPERLU_EMPTY)
                        {
                            dfs_p[r] = pp;
                            aug_c = c;
                            found = 1;
                            break;
                        }
                        if (dist[mr] == dr + 1)
                        {
                            dfs_p[r] = pp;
                            stack_r[++top] = mr;
                            pushed = 1;
                            break;
                        }
                    }
                    if (found) break;
                    if (!pushed)
                    {
                        dfs_p[r] = pend;
                        dist[r] = HYPERLU_EMPTY; /* dead node in this phase */
                        top--;
                    }
                }
                if (found)
                {
                    _uint_t cur_c = aug_c;
                    while (top >= 0)
                    {
                        _uint_t r = stack_r[top--];
                        _uint_t prev_c = row_match[r];
                        row_match[r] = cur_c;
                        col_match[cur_c] = r;
                        dist[r] = HYPERLU_EMPTY;
                        cur_c = prev_c;
                    }
                    matched++;
                }
            }
        }
        free(dist);
        free(queue);
        free(dfs_p);
    }

    free(visited);
    free(stack_r);
    free(stack_p);
    free(lookahead);
    return HYPERLU_OK;
}

/* ============================================================================
 * 3. Static Scaling (Ruiz Equilibration + Weighted Diagonal Preference)
 *    Produces positive row_scale[r], col_scale[c] such that B = D_r * A * D_c
 *    is well equilibrated (max |entry| in each row and col ≈ 1).
 * ============================================================================ */

int hyperlu_static_scaling(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _double_t *ax,
    int is_complex,
    _uint_t *row_perm,
    _uint_t *col_perm,
    _double_t *row_scale,
    _double_t *col_scale,
    int use_matching)
{
    _uint_t i;
    int iter;
    size_t p;
    double *rmax, *cmax;
    (void)row_perm;
    (void)col_perm;
    (void)use_matching;

    if (!row_scale || !col_scale) return HYPERLU_OK;
    for (i = 0; i < n; ++i)
    {
        row_scale[i] = 1.0;
        col_scale[i] = 1.0;
    }
    if (n == 0 || !ax) return HYPERLU_OK;

    rmax = (double *)malloc((size_t)n * sizeof(double));
    cmax = (double *)malloc((size_t)n * sizeof(double));
    if (!rmax || !cmax)
    {
        free(rmax); free(cmax);
        return HYPERLU_ERR_OOM;
    }

    /* Ruiz symmetric/unsymmetric infinity-norm equilibration (8 iterations) */
    for (iter = 0; iter < 8; ++iter)
    {
        double max_dev = 0.0;
        for (i = 0; i < n; ++i) { rmax[i] = 0.0; cmax[i] = 0.0; }

        for (i = 0; i < n; ++i)
        {
            double rs = row_scale[i];
            for (p = ap[i]; p < ap[i + 1]; ++p)
            {
                _uint_t c = ai[p];
                double val = is_complex ? hyperlu_cabs(ax[2 * p], ax[2 * p + 1]) : fabs(ax[p]);
                double sv = val * rs * col_scale[c];
                if (sv > rmax[i]) rmax[i] = sv;
                if (sv > cmax[c]) cmax[c] = sv;
            }
        }

        for (i = 0; i < n; ++i)
        {
            if (rmax[i] > 1e-300)
            {
                double d = fabs(1.0 - rmax[i]);
                if (d > max_dev) max_dev = d;
                row_scale[i] /= sqrt(rmax[i]);
            }
            if (cmax[i] > 1e-300)
            {
                double d = fabs(1.0 - cmax[i]);
                if (d > max_dev) max_dev = d;
                col_scale[i] /= sqrt(cmax[i]);
            }
        }
        if (max_dev < 1e-3) break;
    }

    /* Guard against extreme scaling */
    for (i = 0; i < n; ++i)
    {
        if (hyperlu_is_bad_double(row_scale[i]) || row_scale[i] <= 0.0) row_scale[i] = 1.0;
        if (hyperlu_is_bad_double(col_scale[i]) || col_scale[i] <= 0.0) col_scale[i] = 1.0;
    }

    free(rmax);
    free(cmax);
    return HYPERLU_OK;
}

/* ============================================================================
 * 4. Build Loopless Symmetrized Pattern G(P A Q + (P A Q)^T)
 *    If row_perm/col_perm are given: vertex k represents matched pair (row_perm[k], col_perm[k]).
 * ============================================================================ */

int hyperlu_build_sym_pattern(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _uint_t *row_perm,
    const _uint_t *col_perm,
    _uint_t **out_ap,
    _uint_t **out_ai)
{
    _uint_t i, *col_inv = NULL, *cnt, *sap, *sai, *tag;
    size_t p, total_nz = 0;

    if (n == 0)
    {
        sap = (_uint_t *)calloc(1, sizeof(_uint_t));
        sai = (_uint_t *)calloc(1, sizeof(_uint_t));
        if (!sap || !sai) { free(sap); free(sai); return HYPERLU_ERR_OOM; }
        *out_ap = sap;
        *out_ai = sai;
        return HYPERLU_OK;
    }

    if (col_perm)
    {
        col_inv = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!col_inv) return HYPERLU_ERR_OOM;
        for (i = 0; i < n; ++i) col_inv[col_perm[i]] = i;
    }

    cnt = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!cnt) { free(col_inv); return HYPERLU_ERR_OOM; }

    /* See docs/experiments/H1-003 for the proof and paired timings.
     * For reciprocal, strictly sorted rows the existing union
     * emits earlier neighbors in ascending order, then the row's remaining
     * neighbors. Verify each reverse edge once with a cursor per row.
     * On mismatch the ordinary union below still handles unsorted inputs. */
    if (!col_perm && ap[n] >= n)
    {
        int reciprocal = 1;
        for (i = 0; i < n; ++i)
            cnt[i] = ap[row_perm ? row_perm[i] : i];
        for (i = 0; i < n && reciprocal; ++i)
        {
            _uint_t r = row_perm ? row_perm[i] : i;
            for (p = ap[r]; p < ap[r + 1]; ++p)
            {
                _uint_t c = ai[p], cr = row_perm ? row_perm[c] : c;
                if ((p > ap[r] && ai[p - 1] >= c) ||
                    cnt[c] >= ap[cr + 1] || ai[cnt[c]] != i)
                {
                    reciprocal = 0;
                    break;
                }
                ++cnt[c];
            }
        }
        if (reciprocal)
        {
            sai = malloc((size_t)ap[n] * sizeof(*sai));
            sap = malloc(((size_t)n + 1) * sizeof(*sap));
            if (!sai || !sap)
            {
                free(cnt); free(sai); free(sap);
                return HYPERLU_ERR_OOM;
            }
            sap[0] = 0;
            for (i = 0; i < n; ++i)
            {
                _uint_t r = row_perm ? row_perm[i] : i;
                for (p = ap[r]; p < ap[r + 1]; ++p)
                    if (ai[p] != i) sai[total_nz++] = ai[p];
                sap[i + 1] = (_uint_t)total_nz;
            }
            free(cnt);
            *out_ap = sap;
            *out_ai = sai;
            return HYPERLU_OK;
        }
        memset(cnt, 0, (size_t)n * sizeof(*cnt));
    }

    tag = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!tag) { free(col_inv); free(cnt); return HYPERLU_ERR_OOM; }

    /* Upper bound on degree per vertex */
    for (i = 0; i < n; ++i)
    {
        _uint_t r = row_perm ? row_perm[i] : i;
        for (p = ap[r]; p < ap[r + 1]; ++p)
        {
            _uint_t c = col_inv ? col_inv[ai[p]] : ai[p];
            if (c != i)
            {
                cnt[i]++;
                cnt[c]++;
            }
        }
    }

    sap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    if (!sap) { free(col_inv); free(cnt); free(tag); return HYPERLU_ERR_OOM; }
    sap[0] = 0;
    for (i = 0; i < n; ++i)
    {
        total_nz += cnt[i];
        sap[i + 1] = (_uint_t)total_nz;
        cnt[i] = sap[i];
    }

    sai = (_uint_t *)malloc((total_nz ? total_nz : 1) * sizeof(_uint_t));
    if (!sai) { free(col_inv); free(cnt); free(tag); free(sap); return HYPERLU_ERR_OOM; }

    /* Fill both directions */
    for (i = 0; i < n; ++i)
    {
        _uint_t r = row_perm ? row_perm[i] : i;
        for (p = ap[r]; p < ap[r + 1]; ++p)
        {
            _uint_t c = col_inv ? col_inv[ai[p]] : ai[p];
            if (c != i)
            {
                sai[cnt[i]++] = c;
                sai[cnt[c]++] = i;
            }
        }
    }

    /* Deduplicate in place */
    {
        size_t wpos = 0, old_start = 0;
        for (i = 0; i < n; ++i)
        {
            _uint_t mark = i + 1;
            size_t old_end = sap[i + 1];
            sap[i] = (_uint_t)wpos;
            for (p = old_start; p < old_end; ++p)
            {
                _uint_t nb = sai[p];
                if (tag[nb] != mark)
                {
                    tag[nb] = mark;
                    sai[wpos++] = nb;
                }
            }
            old_start = old_end;
        }
        sap[n] = (_uint_t)wpos;
    }

    free(col_inv);
    free(cnt);
    free(tag);
    *out_ap = sap;
    *out_ai = sai;
    return HYPERLU_OK;
}

/* ============================================================================
 * 5. Quotient-Graph AMD / AMM / AMO1 / AMO2 / AMO3 / AMDF Ordering Engine
 *
 *    This implements the classic Amestoy-Davis-Duff quotient graph algorithm
 *    with:
 *      - Element absorption & aggressive absorption
 *      - Mass elimination (degree <= 1 / degree == min_deg supervariables)
 *      - Supervariable detection with hash buckets
 *      - Dense row/column deferral (placed at the end)
 *      - Fill-in / deficiency scoring modes for circuit simulation graphs:
 *          ORDERING_AMD  (4): external degree (AMD)
 *          ORDERING_AMM  (5): mean/harmonic element degree (cliques collapsed fast)
 *          ORDERING_AMO1 (6): approximate minimum fill (d^2 - largest clique)
 *          ORDERING_AMO2 (7): exact local fill for low-degree + AMD fallback
 *          ORDERING_AMO3 (8): AMF-style fill-first + relaxed dense threshold
 *          ORDERING_AMDF (9): AMD external degree + exact fill tie-breaker
 * ============================================================================ */

static size_t qg_compact(
    _uint_t n,
    _uint_t *pe,
    _uint_t *len,
    _uint_t *elen,
    _uint_t *nv,
    _uint_t *iw,
    _uint_t iw_used,
    _uint_t *pfree_out)
{
    _uint_t i, p, pend, d, psrc, pdst;
    _uint_t *saved_first = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    (void)iw_used;

    if (!saved_first)
    {
        *pfree_out = iw_used;
        return 0;
    }

    /* Mark heads of live lists by negating first word and saving original */
    for (i = 0; i < n; ++i)
    {
        /* live variable (nv[i] > 0) or live element (elen[i] == HYPERLU_EMPTY && pe[i] != HYPERLU_EMPTY) */
        int is_live = (len[i] > 0) && (pe[i] != HYPERLU_EMPTY) &&
                      (nv[i] > 0 || elen[i] == HYPERLU_EMPTY);
        if (is_live)
        {
            p = pe[i];
            saved_first[i] = iw[p];
            /* encode ~(i) */
            iw[p] = ~i;
        }
        else
        {
            saved_first[i] = HYPERLU_EMPTY;
        }
    }

    /* Sweep iw compacting live lists */
    psrc = 0;
    pdst = 0;
    while (psrc < iw_used)
    {
        _uint_t val = iw[psrc];
        if ((val & ((_uint_t)1 << (sizeof(_uint_t) * 8 - 1))) != 0)
        {
            /* Wait: ~i has high bit set since i < n <= INT_MAX */
            _uint_t j = ~val;
            if (j < n && saved_first[j] != HYPERLU_EMPTY)
            {
                d = len[j];
                pe[j] = pdst;
                iw[pdst++] = saved_first[j];
                psrc++;
                pend = psrc + d - 1;
                while (psrc < pend)
                {
                    iw[pdst++] = iw[psrc++];
                }
                continue;
            }
        }
        psrc++;
    }

    free(saved_first);
    *pfree_out = pdst;
    return 1;
}

/* Compute heuristic score of eliminating variable v in quotient graph.
 * Lower score = eliminate earlier! All 6 modes run in O(elen[v]) time. */
typedef struct QGState
{
    _uint_t n;
    _uint_t max_b;
    int method;
    _uint_t *pe;
    _uint_t *len;
    _uint_t *elen;
    _uint_t *nv;
    _uint_t *iw;
    _uint_t *degree;
    _uint_t *wmark;
    _uint_t mark_gen;
    _uint_t *local_buf;
    _uint_t max_local_deg;
} QGState;

static inline _uint_t qg_fill_score(const QGState *st, _uint_t ext_deg, _uint_t weight,
                                     uint64_t clique_sum, uint64_t largest_clique)
{
    uint64_t d = ext_deg;
    uint64_t possible = d * (d - 1);
    uint64_t fill = (possible > clique_sum) ? (possible - clique_sum) / 2 : 0;
    uint64_t score;
    if (st->method == ORDERING_AMM)
    {
        if (largest_clique > d) largest_clique = d;
        uint64_t known = largest_clique * (largest_clique > 1 ? largest_clique - 1 : 0);
        uint64_t missing = (possible > known) ? (possible - known) / 2 : 0;
        score = (weight > 1 ? missing / weight : missing) + 2;
    }
    else if (st->method == ORDERING_AMDF)
    {
        score = d + fill / (d + 1);
        if (score < 2) score = 2;
    }
    else if (st->method == ORDERING_AMO2)
    {
        if (weight == 1) score = (uint64_t)(double)fill + 2;
        else score = (uint64_t)((double)fill / sqrt((double)weight)) + 2;
    }
    else if (weight == 1 || st->method == ORDERING_AMO1)
        score = fill + 2;
    else
        score = fill / weight + 2;
    return (score > st->max_b) ? st->max_b : (_uint_t)score;
}

static inline _uint_t qg_score_node(const QGState *st, _uint_t v, _uint_t ext_deg,
                                    _uint_t new_element_weight)
{
    if (ext_deg <= 1 || st->method == ORDERING_AMD) return ext_deg;

    _uint_t nvv = st->nv[v], elements = st->elen[v];
    uint64_t largest = 0, sum = 0;
    if (elements == 1 && new_element_weight)
    {
        /* With a single retained element, it is the clique just formed. */
        largest = new_element_weight > nvv ? new_element_weight - nvv : 0;
        if (largest > 1) sum = largest * (largest - 1);
    }
    else
    {
        _uint_t begin = st->pe[v];
        for (_uint_t p = begin; p < begin + elements; ++p)
        {
            _uint_t e = st->iw[p];
            if (st->pe[e] != HYPERLU_EMPTY)
            {
                uint64_t size = st->degree[e] > nvv ? st->degree[e] - nvv : 0;
                if (size > largest) largest = size;
                if (size > 1) sum += size * (size - 1);
            }
        }
    }
    return qg_fill_score(st, ext_deg, nvv, sum, largest);
}

/* Bucket queue helpers for fast O(1) min-score selection */
static inline void bq_remove(
    _uint_t v, _uint_t *head, _uint_t *next, _uint_t *last, _uint_t *deg)
{
    _uint_t d = deg[v];
    _uint_t pr = last[v];
    _uint_t nx = next[v];
    if (pr == HYPERLU_EMPTY)
        head[d] = nx;
    else
        next[pr] = nx;
    if (nx != HYPERLU_EMPTY)
        last[nx] = pr;
    last[v] = HYPERLU_EMPTY;
    next[v] = HYPERLU_EMPTY;
}

static inline void bq_insert(
    _uint_t v, _uint_t d, _uint_t max_b, _uint_t *head, _uint_t *next, _uint_t *last,
    _uint_t *deg, _uint_t *mindeg)
{
    if (d > max_b) d = max_b;
    deg[v] = d;
    last[v] = HYPERLU_EMPTY;
    next[v] = head[d];
    if (head[d] != HYPERLU_EMPTY) last[head[d]] = v;
    head[d] = v;
    if (d < *mindeg) *mindeg = d;
}

/*
 * Fast quotient-graph AMD / supervariable-normalized AMF ordering.
 * Produces perm[0..n-1] such that perm[k] = original vertex eliminated at step k.
 */
typedef struct
{
    _uint_t *ancestor, *first, *maxfirst, *prevleaf;
    _int_t *delta;
} OrderingCountWork;

static void count_ordering_tree(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                const _uint_t *perm, const _uint_t *pinv, const _uint_t *parent,
                                const _uint_t *post, int sum_in_postorder,
                                const OrderingCountWork *work, HyperluOrderCand *cost);

static void build_ordering_tree(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                const _uint_t *perm, _uint_t *pinv, _uint_t *parent,
                                _uint_t *ancestor, _uint_t *child, _uint_t *sibling)
{
    for (_uint_t k = 0; k < n; ++k)
    {
        pinv[perm[k]] = k;
        ancestor[k] = HYPERLU_EMPTY;
        parent[k] = HYPERLU_EMPTY;
        child[k] = HYPERLU_EMPTY;
    }

    for (_uint_t k = 0; k < n; ++k)
    {
        _uint_t row = perm[k];
        for (_uint_t p = sym_ap[row]; p < sym_ap[row + 1]; ++p)
        {
            _uint_t r = pinv[sym_ai[p]];
            if (r >= k) continue;
            while (ancestor[r] != HYPERLU_EMPTY && ancestor[r] != k)
            {
                _uint_t next = ancestor[r];
                ancestor[r] = k;
                r = next;
            }
            if (ancestor[r] == HYPERLU_EMPTY)
            {
                parent[r] = k;
                ancestor[r] = k;
            }
        }
    }

    for (_uint_t k = n; k > 0; --k)
    {
        _uint_t u = k - 1, p = parent[u];
        if (p != HYPERLU_EMPTY)
        {
            sibling[u] = child[p];
            child[p] = u;
        }
    }
}

static _uint_t order_tree_postorder(_uint_t n, const _uint_t *parent, _uint_t *child,
                                   const _uint_t *sibling, _uint_t *post)
{
    _uint_t count = 0;
    for (_uint_t k = 0; k < n; ++k)
    {
        if (parent[k] != HYPERLU_EMPTY) continue;
        for (_uint_t u = k; u != HYPERLU_EMPTY; )
        {
            _uint_t c = child[u];
            if (c == HYPERLU_EMPTY)
            {
                post[count++] = u;
                u = parent[u];
            }
            else
            {
                child[u] = sibling[c];
                u = c;
            }
        }
    }
    return count;
}

static _uint_t ordering_tree_height(_uint_t n, const _uint_t *parent, _uint_t *depth)
{
    _uint_t height = 0;
    memset(depth, 0, (size_t)n * sizeof(*depth));
    for (_uint_t u = 0; u < n; ++u)
    {
        _uint_t h = depth[u] + 1;
        _uint_t p = parent[u];
        if (h > height) height = h;
        if (p != HYPERLU_EMPTY && h > depth[p]) depth[p] = h;
    }

    return height;
}

/* C10-021. Parent indices increase in elimination order (Liu, 1990).
 * Traverse backwards so each parent-to-root cost is available before its
 * children. A pivot with d later neighbours costs 2*d*d arithmetic units,
 * plus a proxy for streaming 2*d factor entries and visiting the row.
 * See docs/experiments/C10-021 for the model's limitations. */
static double ordering_span(_uint_t n, const _uint_t *parent, const _uint_t *degree,
                            const _int_t *counts)
{
    double *path = malloc((size_t)n * sizeof(*path));
    if (!path) return 0;
    double longest = 0;
    for (_uint_t i = n; i > 0; --i)
    {
        _uint_t u = i - 1, p = parent[u];
        double d = degree ? (double)degree[u] : (counts[u] > 1 ? counts[u] - 1.0 : 0.0);
        path[u] = 2 * d * d + 8 * d + 1 + (p == HYPERLU_EMPTY ? 0 : path[p]);
        if (path[u] > longest) longest = path[u];
    }
    free(path);
    return longest;
}

static int compute_ordering(
    int method,
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    _uint_t dense_thresh,
    _uint_t *perm, HyperluOrderCand *cost, _uint_t **parent_out, int measure_span)
{
    int counted = 0;
    _uint_t i, k, nel = 0, ndense = 0;
    _uint_t max_b, iw_cap, pfree, mindeg = 0;
    _uint_t *pe, *len, *elen, *nv, *iw, *deg, *head, *next, *last;
    _uint_t *w, *filled_degree, *in_queue, *dense_list;
    _uint_t *cand_list;
    _uint_t *hhead, *hnext;
    _uint_t *sv_tail, *sv_next, *prev_ext;
    _uint_t *ht_touched;
    _uint_t wflg = 2;

    if (method == HYPERLU_ORD_ND)
    {
        double fac = (n > 0 && dense_thresh > 0) ? ((double)dense_thresh / sqrt((double)n)) : 10.0;
        if (fac < 1.0) fac = 10.0;
        return hyperlu_nd_camd_order_with_cost(n, sym_ap, sym_ai, fac, perm, cost);
    }
    QGState qgs;
    _uint_t *local_buf = NULL, *wmark = NULL;
    size_t nnz_sym;

    if (method == ORDERING_NATURAL || n <= 2)
    {
        for (i = 0; i < n; ++i) perm[i] = i;
        if (cost)
            return hyperlu_estimate_ordering_cost(n, sym_ap, sym_ai, perm,
                                                &cost->etree_height, &cost->pred_flops, &cost->pred_nnz);
        return HYPERLU_OK;
    }
    nnz_sym = sym_ap[n];
    /* Bucket range: exact linear range for supervariable-normalized AMF scoring */
    max_b = (method == ORDERING_AMD) ? n : (n * 4);
    if (max_b > 500000U) max_b = 500000U;
    if (max_b < n) max_b = n;

    iw_cap = (_uint_t)(nnz_sym + nnz_sym / 2 + (_size_t)n * 4 + 64);
    if ((size_t)iw_cap < nnz_sym + (size_t)n * 2 + 64)
        iw_cap = (_uint_t)(nnz_sym + (size_t)n * 2 + 64);
    if ((size_t)iw_cap < nnz_sym) return HYPERLU_ERR_OOM;

    pe         = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    len        = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    elen       = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    nv         = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    iw         = (_uint_t *)malloc((size_t)iw_cap * sizeof(_uint_t));
    deg        = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    head       = (_uint_t *)malloc(((size_t)max_b + 1) * sizeof(_uint_t));
    next       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    last       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    w          = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    filled_degree = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    in_queue   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    dense_list = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    cand_list  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    hhead      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    hnext      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sv_tail    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sv_next    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    prev_ext   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    ht_touched = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    local_buf  = (_uint_t *)malloc(64 * sizeof(_uint_t));
    wmark      = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));

    if (!pe || !len || !elen || !nv || !iw || !deg || !head || !next || !last ||
        !w || !filled_degree || !in_queue || !dense_list || !cand_list ||
        !hhead || !hnext || !sv_tail || !sv_next || !prev_ext || !ht_touched ||
        !local_buf || !wmark)
    {
        free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
        free(next); free(last); free(w); free(filled_degree); free(in_queue); free(dense_list);
        free(cand_list); free(hhead); free(hnext);
        free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
        free(local_buf); free(wmark);
        return HYPERLU_ERR_OOM;
    }

    for (i = 0; i <= max_b; ++i) head[i] = HYPERLU_EMPTY;
    for (i = 0; i < n; ++i) { hhead[i] = HYPERLU_EMPTY; sv_tail[i] = i; sv_next[i] = HYPERLU_EMPTY; }

    /* Adjust dense threshold slightly for AMO3 */
    if (dense_thresh == 0)
    {
        dense_thresh = (_uint_t)(10.0 * sqrt((double)n));
        if (dense_thresh < 16) dense_thresh = n;
    }
    if (method == ORDERING_AMO3) dense_thresh = (dense_thresh < n / 2) ? (dense_thresh * 3 / 2) : n;

    /* Initialize quotient graph */
    pfree = sym_ap[n];
    if (pfree != 0) memcpy(iw, sym_ai, (size_t)pfree * sizeof(*iw));
    for (i = 0; i < n; ++i)
    {
        _uint_t s = sym_ap[i], e = sym_ap[i + 1];
        _uint_t d = e - s;
        pe[i] = s;
        len[i] = d;
        elen[i] = 0;
        nv[i] = 1;

        next[i] = HYPERLU_EMPTY;
        last[i] = HYPERLU_EMPTY;
    }

    qgs.n = n;
    qgs.max_b = max_b;
    qgs.method = method;
    qgs.pe = pe;
    qgs.len = len;
    qgs.elen = elen;
    qgs.nv = nv;
    qgs.iw = iw;
    qgs.degree = deg;
    qgs.wmark = wmark;
    qgs.mark_gen = 1;
    qgs.local_buf = local_buf;
    qgs.max_local_deg = 16;

    /* Insert non-dense nodes into bucket queue; defer isolated and dense nodes */
    mindeg = max_b;
    for (i = 0; i < n; ++i)
    {
        _uint_t d = len[i];
        prev_ext[i] = d;
        if (d == 0)
        {
            if (cost) filled_degree[nel] = 0;
            perm[nel++] = i;
            nv[i] = 0;
            pe[i] = HYPERLU_EMPTY;
        }
        else if (d > dense_thresh && n > 64)
        {
            dense_list[ndense++] = i;
            nv[i] = 0;
            pe[i] = HYPERLU_EMPTY;
            len[i] = 0;
        }
        else
        {
            _uint_t sc = qg_score_node(&qgs, i, d, 0);
            bq_insert(i, sc, max_b, head, next, last, deg, &mindeg);
            in_queue[i] = 1;
        }
    }

    /* Strip dense nodes from neighbor lists if any were deferred */
    if (ndense > 0)
    {
        for (i = 0; i < n; ++i)
        {
            if (nv[i] == 0) continue;
            _uint_t p, pend = pe[i] + len[i], dst = pe[i];
            for (p = pe[i]; p < pend; ++p)
            {
                _uint_t u = iw[p];
                if (nv[u] > 0) iw[dst++] = u;
            }
            len[i] = dst - pe[i];
            prev_ext[i] = len[i];
        }
    }

    /* Deferred dense vertices are absent from the quotient graph, so only
     * runs without deferral provide all filled column degrees directly. */
    int track_degrees = cost && ndense == 0;

    /* Main elimination loop */
    while (nel < n - ndense)
    {
        _uint_t me, me_nv, ncand = 0, p, pend, q, qend;
        _uint_t new_el_start, new_el_len;
        _uint_t ext_sum;

        /* Find minimum-score variable */
        while (mindeg <= max_b && head[mindeg] == HYPERLU_EMPTY) mindeg++;
        if (mindeg > max_b) break;
        me = head[mindeg];
        bq_remove(me, head, next, last, deg);
        in_queue[me] = 0;

        me_nv = nv[me];
        if (me_nv == 0) continue;

        /* Emit supervariable me and all coalesced members in its chain */
        {
            _uint_t sv;
            _uint_t emit_pos = nel;
            for (sv = me; sv != HYPERLU_EMPTY; sv = sv_next[sv])
                perm[emit_pos++] = sv;
        }

        nv[me] = 0; /* mark absorbed / eliminated (becomes new element) */

        /* Collect all live neighbor variables of me (forming clique L_me) */
        wflg += 3;
        if (wflg >= (_uint_t)0x70000000U)
        {
            memset(w, 0, (size_t)n * sizeof(_uint_t));
            wflg = 4;
        }
        w[me] = wflg; /* exclude me */

        ext_sum = 0;
        /* Elements adjacent to me */
        for (p = pe[me], pend = pe[me] + elen[me]; p < pend; ++p)
        {
            _uint_t e = iw[p];
            if (pe[e] == HYPERLU_EMPTY) continue;
            for (q = pe[e], qend = pe[e] + len[e]; q < qend; ++q)
            {
                _uint_t u = iw[q];
                if (nv[u] > 0 && w[u] < wflg)
                {
                    w[u] = wflg;
                    cand_list[ncand++] = u;
                    ext_sum += nv[u];
                }
            }
            /* Absorb old element e into new element me */
            pe[e] = HYPERLU_EMPTY;
            len[e] = 0;
        }
        /* Direct variable neighbors of me */
        for (p = pe[me] + elen[me], pend = pe[me] + len[me]; p < pend; ++p)
        {
            _uint_t u = iw[p];
            if (nv[u] > 0 && w[u] < wflg)
            {
                w[u] = wflg;
                cand_list[ncand++] = u;
                ext_sum += nv[u];
            }
        }

        /* Mark me as a live element */
        /* A coalesced group is a clique with a shared external neighborhood.
         * Each successive column has one fewer remaining internal neighbor. */
        if (track_degrees)
            for (_uint_t j = 0; j < me_nv; ++j)
                filled_degree[nel + j] = ext_sum + me_nv - 1 - j;
        nel += me_nv;
        if (ncand == 0)
        {
            pe[me] = HYPERLU_EMPTY;
            len[me] = 0;
            elen[me] = HYPERLU_EMPTY;
            continue;
        }

        /* Ensure space in iw for the new element me */
        if (pfree + ncand + 1 > iw_cap)
        {
            _uint_t new_pfree = 0;
            qg_compact(n, pe, len, elen, nv, iw, pfree, &new_pfree);
            pfree = new_pfree;
            if (pfree + ncand + 1 > iw_cap)
            {
                size_t new_cap = (size_t)iw_cap * 2 + (size_t)ncand + 64;
                _uint_t *niw = (_uint_t *)realloc(iw, new_cap * sizeof(_uint_t));
                if (!niw)
                {
                    free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
                    free(next); free(last); free(w); free(filled_degree); free(in_queue); free(dense_list);
                    free(cand_list); free(hhead); free(hnext);
                    free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
                    free(local_buf); free(wmark);
                    return HYPERLU_ERR_OOM;
                }
                iw = niw;
                qgs.iw = iw;
                iw_cap = (_uint_t)new_cap;
            }
        }

        new_el_start = pfree;
        memcpy(iw + new_el_start, cand_list, (size_t)ncand * sizeof(_uint_t));
        pfree += ncand;
        pe[me] = new_el_start;
        len[me] = ncand;
        deg[me] = ext_sum;     /* exact total variable weight of element me */
        elen[me] = HYPERLU_EMPTY; /* marks me as an element */
        new_el_len = ncand;
        (void)new_el_len;

        /* Update each variable u in cand_list using O(sum |e|) element-diff precomputation (AMD):
         *   1. For every live element e adjacent to any u in cand_list, compute |e \ L_me| ONCE
         *      (stored in prev_ext[e]; disjoint from live variables where nv[u] > 0).
         *   2. Absorb any element e with |e \ L_me| == 0 immediately.
         *   3. Compute Amestoy-Davis-Duff approximate external degree in O(elen[u]).
         *   4. Coalesce indistinguishable supervariables via order-independent hash buckets. */
        {
            _uint_t ci, n_ht = 0, clique_weight = ext_sum;
            _uint_t w_el = wflg + 1;
            if (w_el >= (_uint_t)0x70000000U)
            {
                memset(w, 0, (size_t)n * sizeof(_uint_t));
                wflg = 4; w_el = 5;
                for (ci = 0; ci < ncand; ++ci) w[cand_list[ci]] = wflg;
            }
            /* Pass A: count |e \ L_me| for every live element adjacent to cand_list */
            for (ci = 0; ci < ncand; ++ci)
            {
                _uint_t u = cand_list[ci];
                _uint_t pu = pe[u], elu = elen[u];
                for (p = pu, pend = pu + elu; p < pend; ++p)
                {
                    _uint_t e = iw[p];
                    if (pe[e] == HYPERLU_EMPTY) continue;
                    if (w[e] != w_el)
                    {
                        w[e] = w_el;
                        prev_ext[e] = deg[e];
                    }
                    if (prev_ext[e] > nv[u]) prev_ext[e] -= nv[u];
                    else prev_ext[e] = 0;
                }
            }

            /* Pass B: compact each variable u's element & variable lists and update score */
            for (ci = 0; ci < ncand; ++ci)
            {
                _uint_t u = cand_list[ci];
                _uint_t pu = pe[u], lu = len[u], elu = elen[u];
                _uint_t el_base = pu;
                /* Hash retained neighbors during compaction. */
                _uint_t hsum = (me + 1U) * 2654435761U;
                _uint_t hxor = (me + 1U) * 2246822519U;
                _uint_t new_elu = 0, new_vlen = 0;
                _uint_t ext_u = 0, ext_rec;
                _uint_t d_el_sum = 0;
                _uint_t nvu = nv[u];
                _uint_t d_me_u = (ext_sum > nvu) ? (ext_sum - nvu) : 0;

                for (p = pu, pend = pu + elu; p < pend; ++p)
                {
                    _uint_t e = iw[p];
                    if (pe[e] == HYPERLU_EMPTY) continue;
                    if (prev_ext[e] == 0)
                    {
                        /* Fully absorbed by me in O(1)! */
                        pe[e] = HYPERLU_EMPTY;
                        len[e] = 0;
                    }
                    else
                    {
                        iw[pu + new_elu++] = e;
                        hsum += (e + 1U) * 2654435761U;
                        hxor ^= (e + 1U) * 2246822519U;
                        d_el_sum += prev_ext[e];
                    }
                }

                for (p = pu + elu, pend = pu + lu; p < pend; ++p)
                {
                    _uint_t x = iw[p];
                    if (nv[x] > 0 && w[x] != wflg)
                    {
                        iw[pu + new_elu + new_vlen++] = x;
                        hsum += (x + 1U) * 2654435761U;
                        hxor ^= (x + 1U) * 2246822519U;
                    }
                }

                if (new_elu + 1 + new_vlen > lu)
                {
                    _uint_t need = new_elu + 1 + new_vlen;
                    if (pfree + need > iw_cap)
                    {
                        _uint_t new_pfree = 0;
                        qg_compact(n, pe, len, elen, nv, iw, pfree, &new_pfree);
                        pfree = new_pfree;
                        if (pfree + need > iw_cap)
                        {
                            size_t new_cap = (size_t)iw_cap * 2 + (size_t)need + 64;
                            _uint_t *niw = (_uint_t *)realloc(iw, new_cap * sizeof(_uint_t));
                            if (!niw)
                            {
                                free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
                                free(next); free(last); free(w); free(filled_degree); free(in_queue); free(dense_list);
                                free(cand_list); free(hhead); free(hnext);
                                free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
                                free(local_buf); free(wmark);
                                return HYPERLU_ERR_OOM;
                            }
                            iw = niw;
                            qgs.iw = iw;
                            iw_cap = (_uint_t)new_cap;
                        }
                    }
                    /* The old list is still full. Compaction may have moved it. */
                    pu = pe[u];
                    el_base = pfree;
                    pe[u] = pfree;
                    pfree += need;
                    if (new_elu != 0)
                        memcpy(iw + el_base, iw + pu, (size_t)new_elu * sizeof(*iw));
                    if (new_vlen != 0)
                        memcpy(iw + el_base + new_elu + 1, iw + pu + new_elu,
                               (size_t)new_vlen * sizeof(*iw));
                }
                else if (new_vlen != 0)
                {
                    memmove(iw + pu + new_elu + 1, iw + pu + new_elu,
                            (size_t)new_vlen * sizeof(*iw));
                }
                iw[el_base + new_elu] = me;
                elen[u] = new_elu + 1;
                len[u] = new_elu + 1 + new_vlen;

                /* Amestoy-Davis-Duff O(1) external degree recurrence */
                ext_u = d_me_u + new_vlen + d_el_sum;
                ext_rec = prev_ext[u] + d_me_u;
                if (ext_rec < ext_u) ext_u = ext_rec;
                if (n >= nel + ndense + nvu)
                {
                    _uint_t rem = n - nel - ndense - nvu;
                    if (ext_u > rem) ext_u = rem;
                }

                prev_ext[u] = ext_u;

                if (in_queue[u])
                    bq_remove(u, head, next, last, deg);
                if (ext_u == 0)
                {
                    _uint_t sv;
                    _uint_t d = nv[u];
                    /* The queue score is an estimate. Record degrees only
                     * when this group is the last member of its new clique
                     * and has no retained neighbors outside it. */
                    if (track_degrees && (clique_weight != d || new_elu || new_vlen))
                        track_degrees = 0;
                    clique_weight -= d;
                    for (sv = u; sv != HYPERLU_EMPTY; sv = sv_next[sv])
                    {
                        if (track_degrees) filled_degree[nel] = --d;
                        perm[nel++] = sv;
                    }

                    nv[u] = 0;
                    pe[u] = HYPERLU_EMPTY;
                    len[u] = 0;
                    in_queue[u] = 0;
                }
                else
                {
                    /* Insert into supervariable hash table for Pass C coalescing */
                    _uint_t hb = (hsum ^ (hxor >> 5)) % n;
                    if (hhead[hb] == HYPERLU_EMPTY) ht_touched[n_ht++] = hb;
                    hnext[u] = hhead[hb];
                    hhead[hb] = u;
                    in_queue[u] = 0; /* will insert survivors after Pass C */
                }
            }

            /* Pass C: Supervariable detection & coalescing + bucket-queue reinsertion */
            for (ci = 0; ci < n_ht; ++ci)
            {
                _uint_t hb = ht_touched[ci];
                _uint_t vi = hhead[hb];
                hhead[hb] = HYPERLU_EMPTY;
                while (vi != HYPERLU_EMPTY)
                {
                    _uint_t next_vi = hnext[vi];
                    if (nv[vi] > 0)
                    {
                        _uint_t lvi = len[vi], elvi = elen[vi], pvi = pe[vi];
                        _uint_t vj = next_vi;
                        _uint_t m_sv = 0;
                        int marked = 0, nchk = 0;

                        while (vj != HYPERLU_EMPTY && nchk < 24)
                        {
                            _uint_t next_vj = hnext[vj];
                            if (nv[vj] > 0 && len[vj] == lvi && elen[vj] == elvi)
                            {
                                _uint_t pvj = pe[vj], pp;
                                int same = 1;
                                nchk++;
                                if (!marked)
                                {
                                    m_sv = ++qgs.mark_gen;
                                    if (m_sv > (_uint_t)0x70000000U)
                                    {
                                        memset(wmark, 0, (size_t)n * sizeof(_uint_t));
                                        m_sv = qgs.mark_gen = 2;
                                    }
                                    for (pp = pvi; pp < pvi + lvi; ++pp) wmark[iw[pp]] = m_sv;
                                    marked = 1;
                                }
                                for (pp = pvj; pp < pvj + lvi; ++pp)
                                {
                                    if (wmark[iw[pp]] != m_sv) { same = 0; break; }
                                }
                                if (same)
                                {
                                    /* Merge supervariable vj into vi! */
                                    _uint_t nvj = nv[vj];
                                    nv[vi] += nvj;
                                    nv[vj] = 0;
                                    pe[vj] = HYPERLU_EMPTY;
                                    len[vj] = 0;

                                    sv_next[sv_tail[vi]] = vj;
                                    sv_tail[vi] = sv_tail[vj];
                                    if (prev_ext[vi] > nvj) prev_ext[vi] -= nvj;
                                    else prev_ext[vi] = 0;
                                }
                            }
                            vj = next_vj;
                        }

                        if (prev_ext[vi] == 0)
                        {
                            _uint_t sv;
                            _uint_t d = nv[vi];
                            if (track_degrees && (clique_weight != d || len[vi] != 1))
                                track_degrees = 0;
                            clique_weight -= d;
                            for (sv = vi; sv != HYPERLU_EMPTY; sv = sv_next[sv])
                            {
                                if (track_degrees) filled_degree[nel] = --d;
                                perm[nel++] = sv;
                            }

                            nv[vi] = 0;
                            pe[vi] = HYPERLU_EMPTY;
                            len[vi] = 0;
                        }
                        else
                        {
                            _uint_t sc = qg_score_node(&qgs, vi, prev_ext[vi], ext_sum);
                            bq_insert(vi, sc, max_b, head, next, last, deg, &mindeg);
                            in_queue[vi] = 1;
                        }
                    }
                    vi = next_vi;
                }
            }
        }
    }

    int have_degrees = track_degrees && nel == n;

    /* Append any remaining uneliminated nodes (safety) + deferred dense nodes at the end */
    if (nel < n - ndense)
    {
        for (i = 0; i < n; ++i)
        {
            if (nv[i] > 0)
            {
                _uint_t sv;
                for (sv = i; sv != HYPERLU_EMPTY; sv = sv_next[sv])
                    perm[nel++] = sv;
                nv[i] = 0;
            }
        }
    }
    for (k = 0; k < ndense; ++k)
    {
        perm[nel++] = dense_list[k];
    }

    /* Exact elimination-tree postordering over (sym_ap, sym_ai, perm):
     * preserves theoretical fill and dependencies while co-locating etree branches
     * into large contiguous supernodes for ZGEMM/DGEMM and L1/L2 cache locality. */
    if (nel == n && (n >= 2000 || cost))
    {
        build_ordering_tree(n, sym_ap, sym_ai, perm, pe, len, w, head, next);
        _uint_t p_idx = order_tree_postorder(n, len, head, next, last);
        if (p_idx == n)
        {
            if (cost)
            {
                /* Postordering preserves the counts. Sum in the same order
                 * as the tree estimator to retain its rounding and ties. */
                if (have_degrees)
                {
                    double flops = 0.0, nnz = 0.0;
                    for (_uint_t k = 0; k < n; ++k)
                    {
                        double d = filled_degree[n >= 2000 ? last[k] : k];
                        nnz += 2.0 * d;
                        flops += 2.0 * d * d;
                    }
                    cost->pred_flops = flops;
                    cost->pred_nnz = nnz;
                    cost->etree_height = ordering_tree_height(n, len, nv);
                }
                else
                {
                    OrderingCountWork work = {w, head, next, nv, (_int_t *)prev_ext};
                    count_ordering_tree(n, sym_ap, sym_ai, perm, pe, len, last,
                                        n >= 2000, &work, cost);
                }
                if (measure_span)
                    cost->span = ordering_span(n, len, have_degrees ? filled_degree : NULL,
                                               (const _int_t *)prev_ext);
                counted = 1;
            }
            if (n >= 2000)
            {
                for (k = 0; k < n; ++k)
                {
                    deg[k] = perm[last[k]];
                    if (parent_out) pe[last[k]] = k;
                }
                memcpy(perm, deg, (size_t)n * sizeof(_uint_t));
                /* Postorder renumbers both endpoints of each tree edge.
                 * last[new] = old. Reuse dead workspaces for the inverse
                 * and the result (Liu, 1990, elimination trees). */
                if (parent_out)
                {
                    for (k = 0; k < n; ++k)
                    {
                        _uint_t old_parent = len[last[k]];
                        deg[k] = old_parent == HYPERLU_EMPTY ? HYPERLU_EMPTY : pe[old_parent];
                    }
                    *parent_out = deg;
                    deg = NULL;
                }
            }
            else if (parent_out)
            {
                *parent_out = len;
                len = NULL;
            }
        }
    }

    free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
    free(next); free(last); free(w); free(filled_degree); free(in_queue); free(dense_list);
    free(cand_list); free(hhead); free(hnext);
    free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
    free(local_buf); free(wmark);
    if (cost && !counted)
        return hyperlu_estimate_ordering_cost(n, sym_ap, sym_ai, perm,
                                            &cost->etree_height, &cost->pred_flops, &cost->pred_nnz);
    return HYPERLU_OK;
}

int hyperlu_compute_ordering(int method, _uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                          _uint_t dense_thresh, _uint_t *perm)
{
    return compute_ordering(method, n, sym_ap, sym_ai, dense_thresh, perm, NULL, NULL, 0);
}

int hyperlu_compute_ordering_with_cost(int method, _uint_t n, const _uint_t *sym_ap,
                                    const _uint_t *sym_ai, _uint_t dense_thresh,
                                    HyperluOrderCand *cost)
{
    return compute_ordering(method, n, sym_ap, sym_ai, dense_thresh, cost->perm, cost, NULL, 0);
}

/* ============================================================================
 * 6. Fast Symbolic Ordering Cost Estimator (Gilbert-Ng-Peyton etree + col counts)
 *    Estimates etree height, NNZ(L+U-I), and factorization FLOPs in near-linear time.
 * ============================================================================ */

static _uint_t uf_find(_uint_t *ancestor, _uint_t x)
{
    _uint_t r = x;
    while (ancestor[r] != r) r = ancestor[r];
    while (ancestor[x] != r)
    {
        _uint_t nxt = ancestor[x];
        ancestor[x] = r;
        x = nxt;
    }
    return r;
}

static void count_ordering_tree(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                const _uint_t *perm, const _uint_t *pinv, const _uint_t *parent,
                                const _uint_t *post, int sum_in_postorder,
                                const OrderingCountWork *work, HyperluOrderCand *cost)
{
    _uint_t *ancestor = work->ancestor, *first = work->first;
    _uint_t *maxfirst = work->maxfirst, *prevleaf = work->prevleaf;
    _int_t *delta = work->delta;
    _uint_t height = ordering_tree_height(n, parent, prevleaf);

    for (_uint_t i = 0; i < n; ++i)
    {
        first[i] = HYPERLU_EMPTY;
        maxfirst[i] = 0;
        prevleaf[i] = HYPERLU_EMPTY;
        ancestor[i] = i;
        delta[i] = 0;
    }
    for (_uint_t i = 0; i < n; ++i)
    {
        _uint_t u = post[i];
        delta[u] = (first[u] == HYPERLU_EMPTY) ? 1 : 0;
        for (; u != HYPERLU_EMPTY && first[u] == HYPERLU_EMPTY; u = parent[u])
            first[u] = i;
    }

    /* Gilbert-Ng-Peyton column counts over the lower triangle of P(A+A^T)P^T. */
    for (_uint_t i = 0; i < n; ++i)
    {
        _uint_t u = post[i];
        _uint_t row = perm[u];
        _uint_t par = parent[u];
        if (par != HYPERLU_EMPTY) delta[par]--;
        for (_uint_t p = sym_ap[row]; p < sym_ap[row + 1]; ++p)
        {
            _uint_t j = pinv[sym_ai[p]];
            if (j > u && (prevleaf[j] == HYPERLU_EMPTY || first[u] > maxfirst[j]))
            {
                delta[u]++;
                if (prevleaf[j] != HYPERLU_EMPTY)
                    delta[uf_find(ancestor, prevleaf[j])]--;
                maxfirst[j] = first[u];
                prevleaf[j] = u;
            }
        }
        if (par != HYPERLU_EMPTY) ancestor[u] = par;
    }

    /* Parent indices are higher than their children in elimination order. */
    for (_uint_t u = 0; u < n; ++u)
    {
        _uint_t par = parent[u];
        if (par != HYPERLU_EMPTY) delta[par] += delta[u];
    }
    double flops = 0.0, nnz = 0.0;
    for (_uint_t k = 0; k < n; ++k)
    {
        _uint_t u = sum_in_postorder ? post[k] : k;
        if (delta[u] > 1)
        {
            double off = (double)(delta[u] - 1);
            nnz += 2.0 * off;
            flops += 2.0 * off * off;
        }
    }
    cost->etree_height = height;
    cost->pred_flops = flops;
    cost->pred_nnz = nnz;
}

static int analyze_ordering_tree(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                 const _uint_t *perm, _uint_t *reorder, HyperluOrderCand *cost)
{
    if (n == 0)
    {
        if (cost)
        {
            cost->etree_height = 0;
            cost->pred_flops = 0.0;
            cost->pred_nnz = 0.0;
        }
        return HYPERLU_OK;
    }

    size_t count = n;
    size_t lanes = cost ? 8 : 7;
    if (count > SIZE_MAX / (lanes * sizeof(_uint_t))) return HYPERLU_ERR_OOM;
    _uint_t *work = malloc(count * lanes * sizeof(*work));
    if (!work) return HYPERLU_ERR_OOM;
    _uint_t *pinv = work, *parent = pinv + n, *ancestor = parent + n;
    _uint_t *child = ancestor + n, *sibling = child + n, *post = sibling + n;
    _uint_t *scratch = post + n;

    build_ordering_tree(n, sym_ap, sym_ai, perm, pinv, parent, ancestor, child, sibling);
    order_tree_postorder(n, parent, child, sibling, post);
    if (cost)
    {
        OrderingCountWork count_work = {ancestor, child, sibling, scratch, (_int_t *)(scratch + n)};
        count_ordering_tree(n, sym_ap, sym_ai, perm, pinv, parent, post,
                            reorder != NULL, &count_work, cost);
    }
    if (reorder)
    {
        for (_uint_t k = 0; k < n; ++k) scratch[k] = perm[post[k]];
        memcpy(reorder, scratch, count * sizeof(*reorder));
    }
    free(work);
    return HYPERLU_OK;
}

int hyperlu_postorder_with_cost(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                             _uint_t *perm, HyperluOrderCand *cost)
{
    return analyze_ordering_tree(n, sym_ap, sym_ai, perm, perm, cost);
}

int hyperlu_estimate_ordering_cost(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                const _uint_t *perm, _uint_t *out_etree_h,
                                double *out_flops, double *out_nnz)
{
    HyperluOrderCand cost;
    int ret = analyze_ordering_tree(n, sym_ap, sym_ai, perm, NULL, &cost);
    if (ret != HYPERLU_OK) return ret;
    if (out_etree_h) *out_etree_h = cost.etree_height;
    if (out_flops) *out_flops = cost.pred_flops;
    if (out_nnz) *out_nnz = cost.pred_nnz;
    return HYPERLU_OK;
}

int hyperlu_run_ordering_candidate(HyperLUContext *ctx, HyperluOrderCand *cand)
{
    cand->perm = (_uint_t *)malloc((size_t)ctx->par_order_n * sizeof(_uint_t));
    if (!cand->perm) { cand->status = HYPERLU_ERR_OOM; return HYPERLU_ERR_OOM; }

    /* A block-local tree cannot describe dependencies between SCCs. */
    _uint_t **parent = ctx->par_order_n == ctx->n ? &cand->parent : NULL;
    cand->status = compute_ordering(cand->method, ctx->par_order_n, ctx->par_sym_ap,
                                    ctx->par_sym_ai, ctx->par_dense_thresh, cand->perm, cand, parent,
                                    cand->measure_span);
    return cand->status;
}

/* ============================================================================
 * 7. Iterative Tarjan SCC (Block Triangular Form / BTF)
 *    Operates on the matched directed graph B[u, v] = A[col_match[u], v].
 *    Output perm[0..n-1] places SCCs in block-lower-triangular order (if u->v
 *    exists across blocks, v appears before u), delimited by block_ptr[0..nblocks].
 *    Zero fill-in ever occurs between distinct SCC blocks!
 * ============================================================================ */

int hyperlu_btf_scc(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _uint_t *col_match,
    _uint_t *perm,
    _uint_t *block_ptr,
    _uint_t *out_nblocks)
{
    _uint_t i, idx_cnt = 1, nblk = 0, out_pos = 0, ttop = 0;
    _uint_t *dfn, *low, *tstack, *on_stk, *dfs_v, *dfs_p;

    if (n == 0)
    {
        if (block_ptr) block_ptr[0] = 0;
        if (out_nblocks) *out_nblocks = 0;
        return HYPERLU_OK;
    }

    dfn    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    low    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    tstack = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    on_stk = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    dfs_v  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    dfs_p  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!dfn || !low || !tstack || !on_stk || !dfs_v || !dfs_p)
    {
        free(dfn); free(low); free(tstack); free(on_stk); free(dfs_v); free(dfs_p);
        return HYPERLU_ERR_OOM;
    }

    block_ptr[0] = 0;
    for (i = 0; i < n; ++i)
    {
        _int_t dtop;
        if (dfn[i] != 0) continue;

        dtop = 0;
        dfn[i] = low[i] = idx_cnt++;
        tstack[ttop++] = i;
        on_stk[i] = 1;
        dfs_v[0] = i;
        dfs_p[0] = ap[col_match[i]];

        while (dtop >= 0)
        {
            _uint_t u = dfs_v[dtop];
            _uint_t r = col_match[u];
            _uint_t p = dfs_p[dtop];
            _uint_t pe = ap[r + 1];
            int pushed = 0;

            while (p < pe)
            {
                _uint_t v = ai[p++];
                if (dfn[v] == 0)
                {
                    dfs_p[dtop] = p;
                    dfn[v] = low[v] = idx_cnt++;
                    tstack[ttop++] = v;
                    on_stk[v] = 1;
                    dtop++;
                    dfs_v[dtop] = v;
                    dfs_p[dtop] = ap[col_match[v]];
                    pushed = 1;
                    break;
                }
                else if (on_stk[v] && dfn[v] < low[u])
                {
                    low[u] = dfn[v];
                }
            }

            if (!pushed)
            {
                if (low[u] == dfn[u])
                {
                    for (;;)
                    {
                        _uint_t w = tstack[--ttop];
                        on_stk[w] = 0;
                        perm[out_pos++] = w;
                        if (w == u) break;
                    }
                    nblk++;
                    block_ptr[nblk] = out_pos;
                }
                dtop--;
                if (dtop >= 0)
                {
                    _uint_t par = dfs_v[dtop];
                    if (low[u] < low[par]) low[par] = low[u];
                }
            }
        }
    }

    free(dfn); free(low); free(tstack); free(on_stk); free(dfs_v); free(dfs_p);
    if (out_nblocks) *out_nblocks = nblk;
    return HYPERLU_OK;
}

/* ============================================================================
 * 8. Duff-Koster MC64 Maximum-Product Weighted Bipartite Matching & Scaling
 *    Minimizes sum(-log(|a_ij| / rmax_i)) via shortest augmenting paths
 *    (sparse Dijkstra with indexed binary min-heap + LP dual scaling).
 *    Preserves natural diagonal when all diagonals are already well-scaled.
 * ============================================================================ */

static inline void order_heap_sift_up(
    _uint_t pos, _uint_t *heap, _int_t *hpos, const double *d)
{
    _uint_t node = heap[pos];
    double dv = d[node];
    while (pos > 0)
    {
        _uint_t par = (pos - 1) >> 1;
        _uint_t pnode = heap[par];
        if (d[pnode] <= dv) break;
        heap[pos] = pnode;
        hpos[pnode] = (_int_t)pos;
        pos = par;
    }
    heap[pos] = node;
    hpos[node] = (_int_t)pos;
}

static inline void order_heap_sift_down(
    _uint_t pos, _uint_t hsz, _uint_t *heap, _int_t *hpos, const double *d)
{
    _uint_t node = heap[pos];
    double dv = d[node];
    for (;;)
    {
        _uint_t left = (pos << 1) + 1;
        _uint_t right, best;
        if (left >= hsz) break;
        best = left;
        right = left + 1;
        if (right < hsz && d[heap[right]] < d[heap[left]]) best = right;
        if (d[heap[best]] >= dv) break;
        heap[pos] = heap[best];
        hpos[heap[pos]] = (_int_t)pos;
        pos = best;
    }
    heap[pos] = node;
    hpos[node] = (_int_t)pos;
}

int hyperlu_mc64_matching(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _double_t *ax,
    int is_complex,
    _uint_t *row_match,
    _uint_t *col_match,
    _double_t *row_scale,
    _double_t *col_scale,
    _uint_t *out_sing_row,
    int *out_used_mc64)
{
    _uint_t i, zero_diag = 0, weak_diag = 0;
    size_t nnz, p;
    double *log_rmax, *c_val, *u, *v, *d;
    _uint_t *pr, *heap, *touched, *settled;
    _int_t *hpos;
    unsigned char *in_touched;
    const double INF_W = 1e100;

    if (out_used_mc64) *out_used_mc64 = 0;
    if (n == 0) return HYPERLU_OK;
    if (!ax)
        return hyperlu_max_matching(n, ap, ai, row_match, col_match, out_sing_row);

    log_rmax = (double *)malloc((size_t)n * sizeof(double));
    if (!log_rmax) return HYPERLU_ERR_OOM;

    for (i = 0; i < n; ++i)
    {
        double rmax = 0.0, dabs = 0.0;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            double av = is_complex
                        ? hyperlu_cabs(ax[2 * p], ax[2 * p + 1])
                        : fabs(ax[p]);
            if (av > rmax) rmax = av;
            if (ai[p] == i) dabs = av;
        }
        if (rmax <= 0.0)
        {
            free(log_rmax);
            return hyperlu_max_matching(n, ap, ai, row_match, col_match, out_sing_row);
        }
        log_rmax[i] = log(rmax);
        if (dabs <= 0.0) zero_diag++;
        else if (dabs < 1e-3 * rmax) weak_diag++;
    }

    /* Fast path: natural diagonal already covers all rows with strong pivots */
    if (zero_diag == 0 && weak_diag == 0)
    {
        for (i = 0; i < n; ++i)
        {
            row_match[i] = i;
            col_match[i] = i;
        }
        free(log_rmax);
        return HYPERLU_OK;
    }

    nnz = (size_t)ap[n];
    c_val      = (double *)malloc((nnz ? nnz : 1) * sizeof(double));
    u          = (double *)malloc((size_t)n * sizeof(double));
    v          = (double *)malloc((size_t)n * sizeof(double));
    d          = (double *)malloc((size_t)n * sizeof(double));
    pr         = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    heap       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    hpos       = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    touched    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    settled    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    in_touched = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));

    if (!c_val || !u || !v || !d || !pr || !heap || !hpos || !touched || !settled || !in_touched)
    {
        free(log_rmax); free(c_val); free(u); free(v); free(d);
        free(pr); free(heap); free(hpos); free(touched); free(settled); free(in_touched);
        return HYPERLU_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        v[i] = INF_W;
        d[i] = INF_W;
        pr[i] = HYPERLU_EMPTY;
        hpos[i] = -1;
        row_match[i] = HYPERLU_EMPTY;
        col_match[i] = HYPERLU_EMPTY;
    }

    /* Precompute log weights and initial column duals */
    for (i = 0; i < n; ++i)
    {
        double lrm = log_rmax[i];
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            double av = is_complex
                        ? hyperlu_cabs(ax[2 * p], ax[2 * p + 1])
                        : fabs(ax[p]);
            if (av > 0.0)
            {
                double w = lrm - log(av);
                _uint_t j = ai[p];
                if (w < 0.0) w = 0.0;
                c_val[p] = w;
                if (w < v[j]) v[j] = w;
            }
            else
            {
                c_val[p] = -1.0;
            }
        }
    }

    for (i = 0; i < n; ++i)
    {
        if (v[i] >= INF_W * 0.5) goto fallback_unweighted;
    }

    /* Initial row duals u[i] = min_j (c_ij - v[j]) >= 0 */
    for (i = 0; i < n; ++i)
    {
        double umin = INF_W;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (c_val[p] >= 0.0)
            {
                double rc = c_val[p] - v[ai[p]];
                if (rc < umin) umin = rc;
            }
        }
        if (umin >= INF_W * 0.5) goto fallback_unweighted;
        u[i] = (umin > 0.0) ? umin : 0.0;
    }

    /* Greedy pass 0: preserve tight diagonal matches where optimal */
    for (i = 0; i < n; ++i)
    {
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (ai[p] == i && c_val[p] >= 0.0)
            {
                if (c_val[p] - u[i] - v[i] <= 1e-12)
                {
                    row_match[i] = i;
                    col_match[i] = i;
                }
                break;
            }
        }
    }

    /* Greedy pass 1 & 2: tight edges + 2-hop augmenting */
    for (i = 0; i < n; ++i)
    {
        if (row_match[i] != HYPERLU_EMPTY) continue;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (c_val[p] < 0.0) continue;
            _uint_t j = ai[p];
            if (c_val[p] - u[i] - v[j] <= 1e-12)
            {
                if (col_match[j] == HYPERLU_EMPTY)
                {
                    row_match[i] = j;
                    col_match[j] = i;
                    break;
                }
            }
        }
    }
    for (i = 0; i < n; ++i)
    {
        if (row_match[i] != HYPERLU_EMPTY) continue;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (c_val[p] < 0.0) continue;
            _uint_t j = ai[p];
            if (c_val[p] - u[i] - v[j] <= 1e-12)
            {
                _uint_t r2 = col_match[j];
                if (r2 != HYPERLU_EMPTY)
                {
                    size_t p2;
                    for (p2 = ap[r2]; p2 < ap[r2 + 1]; ++p2)
                    {
                        if (c_val[p2] < 0.0) continue;
                        _uint_t j2 = ai[p2];
                        if (col_match[j2] == HYPERLU_EMPTY && c_val[p2] - u[r2] - v[j2] <= 1e-12)
                        {
                            row_match[r2] = j2; col_match[j2] = r2;
                            row_match[i]  = j;  col_match[j]  = i;
                            break;
                        }
                    }
                    if (row_match[i] != HYPERLU_EMPTY) break;
                }
            }
        }
    }

    /* Sparse Dijkstra shortest augmenting path for each remaining unmatched row */
    for (i = 0; i < n; ++i)
    {
        double lsp = INF_W;
        _uint_t best_j = HYPERLU_EMPTY;
        _uint_t hsz = 0, n_touched = 0, n_settled = 0, t;

        if (row_match[i] != HYPERLU_EMPTY) continue;

        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            double rc;
            _uint_t j;
            if (c_val[p] < 0.0) continue;
            j = ai[p];
            rc = c_val[p] - u[i] - v[j];
            if (rc < 0.0) rc = 0.0;
            if (rc < lsp && rc < d[j])
            {
                d[j] = rc;
                pr[j] = i;
                if (!in_touched[j]) { in_touched[j] = 1; touched[n_touched++] = j; }
                if (col_match[j] == HYPERLU_EMPTY)
                {
                    lsp = rc;
                    best_j = j;
                }
                else
                {
                    if (hpos[j] < 0)
                    {
                        heap[hsz] = j;
                        hpos[j] = (_int_t)hsz;
                        order_heap_sift_up(hsz, heap, hpos, d);
                        hsz++;
                    }
                    else
                    {
                        order_heap_sift_up((_uint_t)hpos[j], heap, hpos, d);
                    }
                }
            }
        }

        while (hsz > 0)
        {
            _uint_t j = heap[0];
            double dj = d[j];
            _uint_t r;

            if (dj >= lsp) break;

            hsz--;
            if (hsz > 0)
            {
                heap[0] = heap[hsz];
                hpos[heap[0]] = 0;
                order_heap_sift_down(0, hsz, heap, hpos, d);
            }
            hpos[j] = -1;
            settled[n_settled++] = j;

            r = col_match[j];
            for (p = ap[r]; p < ap[r + 1]; ++p)
            {
                _uint_t j2;
                double rc, nd;
                if (c_val[p] < 0.0) continue;
                j2 = ai[p];
                rc = c_val[p] - u[r] - v[j2];
                if (rc < 0.0) rc = 0.0;
                nd = dj + rc;
                if (nd < lsp && nd < d[j2])
                {
                    d[j2] = nd;
                    pr[j2] = r;
                    if (!in_touched[j2]) { in_touched[j2] = 1; touched[n_touched++] = j2; }
                    if (col_match[j2] == HYPERLU_EMPTY)
                    {
                        lsp = nd;
                        best_j = j2;
                    }
                    else
                    {
                        if (hpos[j2] < 0)
                        {
                            heap[hsz] = j2;
                            hpos[j2] = (_int_t)hsz;
                            order_heap_sift_up(hsz, heap, hpos, d);
                            hsz++;
                        }
                        else
                        {
                            order_heap_sift_up((_uint_t)hpos[j2], heap, hpos, d);
                        }
                    }
                }
            }
        }

        if (best_j == HYPERLU_EMPTY) goto fallback_unweighted;

        /* Dual updates maintaining c_ij - u_i - v_j >= 0 */
        u[i] += lsp;
        for (t = 0; t < n_settled; ++t)
        {
            _uint_t k = settled[t];
            _uint_t r = col_match[k];
            double delta = lsp - d[k];
            u[r] += delta;
            v[k] -= delta;
        }

        /* Augment along alternating path */
        {
            _uint_t c = best_j;
            while (c != HYPERLU_EMPTY)
            {
                _uint_t r = pr[c];
                _uint_t nc = row_match[r];
                row_match[r] = c;
                col_match[c] = r;
                c = nc;
            }
        }

        for (t = 0; t < n_touched; ++t)
        {
            _uint_t jt = touched[t];
            d[jt] = INF_W;
            hpos[jt] = -1;
            pr[jt] = HYPERLU_EMPTY;
            in_touched[jt] = 0;
        }
    }

    /* Emit balanced LP dual scaling: |Dr * A * Dc| <= 1, matched diag == 1 */
    if (row_scale && col_scale)
    {
        double min_dr = 1e100, max_dr = -1e100;
        double min_dc = 1e100, max_dc = -1e100;
        double shift;
        for (i = 0; i < n; ++i)
        {
            double drl = u[i] - log_rmax[i];
            double dcl = v[i];
            u[i] = drl;
            if (drl < min_dr) min_dr = drl;
            if (drl > max_dr) max_dr = drl;
            if (dcl < min_dc) min_dc = dcl;
            if (dcl > max_dc) max_dc = dcl;
        }
        shift = 0.25 * ((min_dr + max_dr) - (min_dc + max_dc));
        for (i = 0; i < n; ++i)
        {
            double drl = u[i] - shift;
            double dcl = v[i] + shift;
            if (drl >  300.0) drl =  300.0;
            if (drl < -300.0) drl = -300.0;
            if (dcl >  300.0) dcl =  300.0;
            if (dcl < -300.0) dcl = -300.0;
            row_scale[i] = exp(drl);
            col_scale[i] = exp(dcl);
        }
    }

    if (out_used_mc64) *out_used_mc64 = 1;
    free(log_rmax); free(c_val); free(u); free(v); free(d);
    free(pr); free(heap); free(hpos); free(touched); free(settled); free(in_touched);
    return HYPERLU_OK;

fallback_unweighted:
    free(log_rmax); free(c_val); free(u); free(v); free(d);
    free(pr); free(heap); free(hpos); free(touched); free(settled); free(in_touched);
    return hyperlu_max_matching(n, ap, ai, row_match, col_match, out_sing_row);
}

/* ============================================================================
 * 9. Davis-Gilbert-Ng-Peyton COLAMD Ordering (A^T A or A A^T via Bipartite Quotient Graph)
 *    Operates directly on row-aligned CSR B (or B^T when transpose=1) without forming B^T B.
 *    Uses dense-row/col pruning, w[] aggressive element absorption, and Knuth-hashed
 *    indistinguishable supercolumn merging.
 * ============================================================================ */

static int colamd_compact_elems(
    _uint_t n, const unsigned char *row_alive,
    _uint_t *elem_start, const _uint_t *elem_len, _uint_t *elem_cap,
    _uint_t **buf_ptr, size_t *cap_ptr, size_t *tail_ptr, size_t extra_need)
{
    size_t used = 0, new_cap;
    _uint_t r, *nb;
    for (r = 0; r < n; ++r)
    {
        if (row_alive[r]) used += elem_len[r];
    }
    new_cap = used * 2 + extra_need + (size_t)n * 2 + 64;
    nb = (_uint_t *)malloc(new_cap * sizeof(_uint_t));
    if (!nb) return HYPERLU_ERR_OOM;
    used = 0;
    for (r = 0; r < n; ++r)
    {
        if (row_alive[r])
        {
            _uint_t l = elem_len[r];
            if (l > 0) memcpy(nb + used, (*buf_ptr) + elem_start[r], (size_t)l * sizeof(_uint_t));
            elem_start[r] = (_uint_t)used;
            elem_cap[r]   = l;
            used += l;
        }
    }
    free(*buf_ptr);
    *buf_ptr = nb;
    *cap_ptr = new_cap;
    *tail_ptr = used;
    return HYPERLU_OK;
}

static int colamd_compact_vars(
    _uint_t n, const unsigned char *col_alive,
    _uint_t *col_start, const _uint_t *col_len, _uint_t *col_cap,
    _uint_t **buf_ptr, size_t *cap_ptr, size_t *tail_ptr, size_t extra_need)
{
    size_t used = 0, new_cap;
    _uint_t c, *nb;
    for (c = 0; c < n; ++c)
    {
        if (col_alive[c]) used += col_len[c] + 4;
    }
    new_cap = used * 2 + extra_need + (size_t)n * 2 + 64;
    nb = (_uint_t *)malloc(new_cap * sizeof(_uint_t));
    if (!nb) return HYPERLU_ERR_OOM;
    used = 0;
    for (c = 0; c < n; ++c)
    {
        if (col_alive[c])
        {
            _uint_t l = col_len[c];
            if (l > 0) memcpy(nb + used, (*buf_ptr) + col_start[c], (size_t)l * sizeof(_uint_t));
            col_start[c] = (_uint_t)used;
            col_cap[c]   = l + 4;
            used += l + 4;
        }
    }
    free(*buf_ptr);
    *buf_ptr = nb;
    *cap_ptr = new_cap;
    *tail_ptr = used;
    return HYPERLU_OK;
}

int hyperlu_colamd_order(
    _uint_t n,
    const _uint_t *bp,
    const _uint_t *bi,
    int transpose,
    double dense_thresh,
    _uint_t *perm_out)
{
    _uint_t i, r, c, mindeg = 0, out_k = 0;
    _uint_t dense_row_th, dense_col_th;
    size_t nnz, e_cap, e_tail = 0, v_cap, v_tail = 0;
    const _uint_t *m_ap = bp, *m_ai = bi;
    _uint_t *tr_ap = NULL, *tr_ai = NULL;

    _uint_t *elem_start = NULL, *elem_len = NULL, *elem_cap = NULL, *row_score = NULL, *elem_buf = NULL;
    _uint_t *col_start = NULL, *col_len = NULL, *col_cap = NULL, *col_deg = NULL, *var_buf = NULL;
    _uint_t *head = NULL, *bnext = NULL, *bprev = NULL;
    _uint_t *child_head = NULL, *child_tail = NULL, *child_next = NULL;
    _uint_t *u_list = NULL, *w_tag = NULL, *col_hash = NULL, *hash_head = NULL, *hash_next = NULL;
    _uint_t *roots = NULL, n_roots = 0, *dense_cols = NULL, n_dense = 0, *cmp_tag = NULL;
    _int_t *nv = NULL, *w = NULL;
    unsigned char *row_alive = NULL, *col_alive = NULL;
    _uint_t tag_u = 1, tag_w = 1, tag_cmp = 1, hash_mod;

    if (n == 0) return HYPERLU_OK;
    for (i = 0; i < n; ++i) perm_out[i] = i;
    if (n <= 2) return HYPERLU_OK;

    nnz = (size_t)bp[n];
    if (transpose)
    {
        tr_ap = (_uint_t *)calloc((size_t)n + 1, sizeof(_uint_t));
        tr_ai = (_uint_t *)malloc((nnz ? nnz : 1) * sizeof(_uint_t));
        if (!tr_ap || !tr_ai) { free(tr_ap); free(tr_ai); return HYPERLU_ERR_OOM; }
        for (size_t p = 0; p < nnz; ++p) tr_ap[bi[p] + 1]++;
        for (i = 0; i < n; ++i) tr_ap[i + 1] += tr_ap[i];
        {
            _uint_t *pos = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
            if (!pos) { free(tr_ap); free(tr_ai); return HYPERLU_ERR_OOM; }
            memcpy(pos, tr_ap, (size_t)n * sizeof(_uint_t));
            for (r = 0; r < n; ++r)
            {
                for (_uint_t p = bp[r]; p < bp[r + 1]; ++p)
                    tr_ai[pos[bi[p]]++] = r;
            }
            free(pos);
        }
        m_ap = tr_ap; m_ai = tr_ai;
    }

    if (dense_thresh <= 0.0) dense_thresh = 10.0;
    {
        double sq = sqrt((double)n);
        _uint_t th_r = (_uint_t)(dense_thresh * sq);
        _uint_t th_c = (_uint_t)(dense_thresh * sq);
        dense_row_th = (th_r < 32U) ? 32U : th_r;
        dense_col_th = (th_c < 32U) ? 32U : th_c;
        if (dense_row_th > n) dense_row_th = n;
        if (dense_col_th > n) dense_col_th = n;
    }

    hash_mod = n;
    elem_start = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    elem_len   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    elem_cap   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    row_score  = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_start  = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_len    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_cap    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_deg    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    head       = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    bnext      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    bprev      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_head = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_tail = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_next = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    u_list     = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    w_tag      = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_hash   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    hash_head  = (_uint_t *)malloc((size_t)hash_mod * sizeof(_uint_t));
    hash_next  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    roots      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    dense_cols = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    cmp_tag    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    nv         = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    w          = (_int_t *)calloc((size_t)n, sizeof(_int_t));
    row_alive  = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));
    col_alive  = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));

    e_cap = nnz * 2 + (size_t)n * 4 + 64;
    v_cap = nnz * 2 + (size_t)n * 8 + 64;
    elem_buf = (_uint_t *)malloc(e_cap * sizeof(_uint_t));
    var_buf  = (_uint_t *)malloc(v_cap * sizeof(_uint_t));

    if (!elem_start || !elem_len || !elem_cap || !row_score ||
        !col_start || !col_len || !col_cap || !col_deg ||
        !head || !bnext || !bprev || !child_head || !child_tail || !child_next ||
        !u_list || !w_tag || !col_hash || !hash_head || !hash_next ||
        !roots || !dense_cols || !cmp_tag || !nv || !w ||
        !row_alive || !col_alive || !elem_buf || !var_buf)
    {
        goto oom_fail;
    }

    for (i = 0; i <= n; ++i) head[i] = HYPERLU_EMPTY;
    for (i = 0; i < n; ++i)
    {
        bnext[i] = bprev[i] = HYPERLU_EMPTY;
        child_head[i] = child_tail[i] = i;
        child_next[i] = HYPERLU_EMPTY;
        hash_head[i] = HYPERLU_EMPTY;
        hash_next[i] = HYPERLU_EMPTY;
        nv[i] = 1;
    }

    /* Count column lengths across non-dense rows & initialize row elements */
    for (r = 0; r < n; ++r)
    {
        _uint_t rs = m_ap[r], re = m_ap[r + 1], rlen = re - rs;
        if (rlen == 0 || rlen > dense_row_th) continue;
        row_alive[r] = 1;
        elem_start[r] = (_uint_t)e_tail;
        elem_len[r] = rlen;
        elem_cap[r] = rlen;
        row_score[r] = rlen;
        memcpy(elem_buf + e_tail, m_ai + rs, (size_t)rlen * sizeof(_uint_t));
        e_tail += rlen;
        for (_uint_t p = rs; p < re; ++p) col_len[m_ai[p]]++;
    }

    /* Identify dense columns (placed at the very end) */
    for (c = 0; c < n; ++c)
    {
        if (col_len[c] > dense_col_th && col_len[c] > (n / 8U))
        {
            dense_cols[n_dense++] = c;
            col_alive[c] = 0;
        }
        else if (col_len[c] == 0)
        {
            roots[n_roots++] = c;
            col_alive[c] = 0;
            out_k++;
        }
        else
        {
            col_alive[c] = 1;
            col_start[c] = (_uint_t)v_tail;
            col_cap[c]   = col_len[c] + 4;
            v_tail += col_cap[c];
            col_len[c] = 0;
        }
    }

    /* Populate var_buf and filter dense cols out of elem_buf if any */
    if (v_tail > v_cap)
    {
        _uint_t *nb = (_uint_t *)realloc(var_buf, (v_tail + 64) * sizeof(_uint_t));
        if (!nb) goto oom_fail;
        var_buf = nb; v_cap = v_tail + 64;
    }
    for (r = 0; r < n; ++r)
    {
        _uint_t wr = 0, es, el;
        if (!row_alive[r]) continue;
        es = elem_start[r]; el = elem_len[r];
        for (_uint_t q = 0; q < el; ++q)
        {
            _uint_t col = elem_buf[es + q];
            if (col_alive[col])
            {
                elem_buf[es + wr++] = col;
                var_buf[col_start[col] + col_len[col]++] = r;
            }
        }
        elem_len[r] = wr;
        row_score[r] = wr;
        if (wr == 0) row_alive[r] = 0;
    }

    /* Initial approximate external column degrees and bucket insertion */
    for (c = 0; c < n; ++c)
    {
        _uint_t deg = 0, cs, cl;
        if (!col_alive[c]) continue;
        cs = col_start[c]; cl = col_len[c];
        for (_uint_t q = 0; q < cl; ++q)
        {
            _uint_t row = var_buf[cs + q];
            if (row_alive[row] && row_score[row] > 1)
                deg += row_score[row] - 1;
        }
        if (deg > n - out_k - 1) deg = n - out_k - 1;
        col_deg[c] = deg;
        {
            _uint_t h = head[deg];
            bnext[c] = h; bprev[c] = HYPERLU_EMPTY;
            if (h != HYPERLU_EMPTY) bprev[h] = c;
            head[deg] = c;
        }
    }

    /* Main quotient-graph minimum-degree elimination loop */
    mindeg = 0;
    while (out_k + n_dense < n)
    {
        _uint_t p, np, u_len = 0, u_weight = 0, first_r = HYPERLU_EMPTY, enew;
        _uint_t cp, cpl;

        while (mindeg <= n && head[mindeg] == HYPERLU_EMPTY) mindeg++;
        if (mindeg > n) break;

        p = head[mindeg];
        {
            _uint_t nx = bnext[p];
            head[mindeg] = nx;
            if (nx != HYPERLU_EMPTY) bprev[nx] = HYPERLU_EMPTY;
            bnext[p] = bprev[p] = HYPERLU_EMPTY;
        }
        col_alive[p] = 0;
        np = (_uint_t)nv[p];
        roots[n_roots++] = p;
        out_k += np;
        if (out_k + n_dense >= n) break;

        /* Gather union of alive columns across all alive rows in col[p] */
        if (++tag_u == 0) { memset(w_tag, 0, (size_t)n * sizeof(_uint_t)); tag_u = 1; }
        cp = col_start[p]; cpl = col_len[p];
        for (_uint_t q = 0; q < cpl; ++q)
        {
            _uint_t row = var_buf[cp + q];
            _uint_t es, el;
            if (!row_alive[row]) continue;
            row_alive[row] = 0;
            if (first_r == HYPERLU_EMPTY) first_r = row;
            es = elem_start[row]; el = elem_len[row];
            for (_uint_t s = 0; s < el; ++s)
            {
                _uint_t nb = elem_buf[es + s];
                if (!col_alive[nb]) continue;
                if (w_tag[nb] != tag_u)
                {
                    w_tag[nb] = tag_u;
                    u_list[u_len++] = nb;
                    u_weight += (_uint_t)nv[nb];
                }
            }
        }
        if (u_len == 0) continue;

        /* Create merged element enew = first_r */
        enew = first_r;
        if (u_len <= elem_cap[enew])
        {
            memcpy(elem_buf + elem_start[enew], u_list, (size_t)u_len * sizeof(_uint_t));
        }
        else
        {
            if (e_tail + u_len > e_cap)
            {
                if (colamd_compact_elems(n, row_alive, elem_start, elem_len, elem_cap,
                                         &elem_buf, &e_cap, &e_tail, (size_t)u_len) != HYPERLU_OK)
                    goto oom_fail;
            }
            elem_start[enew] = (_uint_t)e_tail;
            elem_cap[enew]   = u_len;
            memcpy(elem_buf + e_tail, u_list, (size_t)u_len * sizeof(_uint_t));
            e_tail += u_len;
        }
        elem_len[enew]  = u_len;
        row_score[enew] = u_weight;
        row_alive[enew] = 1;

        /* Set-difference pass w[row] = row_score[row] - sum_{c in U \cap row} nv[c] */
        if (++tag_w == 0) { memset(cmp_tag, 0, (size_t)n * sizeof(_uint_t)); tag_w = 1; }
        for (_uint_t idx = 0; idx < u_len; ++idx)
        {
            _uint_t col = u_list[idx];
            _uint_t cs = col_start[col], cl = col_len[col], wr = 0;
            for (_uint_t q = 0; q < cl; ++q)
            {
                _uint_t row = var_buf[cs + q];
                if (!row_alive[row]) continue;
                var_buf[cs + wr++] = row;
                if (cmp_tag[row] != tag_w)
                {
                    cmp_tag[row] = tag_w;
                    w[row] = (_int_t)row_score[row];
                }
                w[row] -= nv[col];
            }
            col_len[col] = wr;
        }

        /* Remove cols from buckets, absorb subset rows (w[r]<=0), recompute external deg & hash */
        for (_uint_t idx = 0; idx < u_len; ++idx)
        {
            _uint_t col = u_list[idx];
            _uint_t od = col_deg[col], cs, cl, wr = 0, d_ext, h = 0;
            /* Unlink from degree bucket */
            {
                _uint_t pv = bprev[col], nx = bnext[col];
                if (pv != HYPERLU_EMPTY) bnext[pv] = nx;
                else if (head[od] == col) head[od] = nx;
                if (nx != HYPERLU_EMPTY) bprev[nx] = pv;
                bprev[col] = bnext[col] = HYPERLU_EMPTY;
            }
            cs = col_start[col]; cl = col_len[col];
            d_ext = (u_weight > (_uint_t)nv[col]) ? (u_weight - (_uint_t)nv[col]) : 0;
            for (_uint_t q = 0; q < cl; ++q)
            {
                _uint_t row = var_buf[cs + q];
                if (!row_alive[row]) continue;
                if (w[row] <= 0)
                {
                    row_alive[row] = 0;
                    continue;
                }
                var_buf[cs + wr++] = row;
                d_ext += (_uint_t)w[row];
                h = h * 2654435761U + (row + 1U);
            }
            /* Append enew to var_buf[col] */
            if (wr >= col_cap[col])
            {
                _uint_t ncap = wr * 2 + 6;
                if (v_tail + ncap > v_cap)
                {
                    col_len[col] = wr;
                    if (colamd_compact_vars(n, col_alive, col_start, col_len, col_cap,
                                            &var_buf, &v_cap, &v_tail, (size_t)ncap) != HYPERLU_OK)
                        goto oom_fail;
                    cs = col_start[col];
                }
                if (wr > 0) memcpy(var_buf + v_tail, var_buf + cs, (size_t)wr * sizeof(_uint_t));
                col_start[col] = (_uint_t)v_tail;
                col_cap[col]   = ncap;
                v_tail += ncap;
                cs = col_start[col];
            }
            var_buf[cs + wr++] = enew;
            col_len[col] = wr;
            h = h * 2654435761U + (enew + 1U);
            col_hash[col] = h % hash_mod;

            {
                _uint_t rem = (n > out_k + (_uint_t)nv[col]) ? (n - out_k - (_uint_t)nv[col]) : 0;
                if (d_ext > rem) d_ext = rem;
            }
            col_deg[col] = d_ext;

            /* Push into hash bucket for supercolumn merging */
            {
                _uint_t hb = col_hash[col];
                hash_next[col] = hash_head[hb];
                hash_head[hb] = col;
            }
        }

        /* Merge indistinguishable supercolumns colliding in hash_head */
        for (_uint_t idx = 0; idx < u_len; ++idx)
        {
            _uint_t c1 = u_list[idx], hb, prev_h, c2;
            if (!col_alive[c1]) continue;
            hb = col_hash[c1];
            /* Compare c1 with other entries in hash_head[hb] */
            if (++tag_cmp == 0) { memset(w_tag, 0, (size_t)n * sizeof(_uint_t)); tag_cmp = 1; }
            for (_uint_t q = 0; q < col_len[c1]; ++q)
                w_tag[var_buf[col_start[c1] + q]] = tag_cmp;

            prev_h = HYPERLU_EMPTY;
            c2 = hash_head[hb];
            while (c2 != HYPERLU_EMPTY)
            {
                _uint_t nx = hash_next[c2];
                if (c2 != c1 && col_alive[c2] && col_len[c2] == col_len[c1])
                {
                    int same = 1;
                    _uint_t cs2 = col_start[c2], cl2 = col_len[c2];
                    for (_uint_t q = 0; q < cl2; ++q)
                    {
                        if (w_tag[var_buf[cs2 + q]] != tag_cmp) { same = 0; break; }
                    }
                    if (same)
                    {
                        /* Absorb c2 into c1 */
                        col_alive[c2] = 0;
                        nv[c1] += nv[c2];
                        if (col_deg[c1] > (_uint_t)nv[c2]) col_deg[c1] -= (_uint_t)nv[c2];
                        else col_deg[c1] = 0;
                        nv[c2] = -1;
                        child_next[child_tail[c1]] = child_head[c2];
                        child_tail[c1] = child_tail[c2];
                        if (prev_h != HYPERLU_EMPTY) hash_next[prev_h] = nx;
                        else hash_head[hb] = nx;
                        c2 = nx;
                        continue;
                    }
                }
                prev_h = c2;
                c2 = nx;
            }
        }
        /* Clear hash buckets & re-insert surviving supercolumns into degree buckets */
        for (_uint_t idx = 0; idx < u_len; ++idx)
        {
            _uint_t col = u_list[idx];
            hash_head[col_hash[col]] = HYPERLU_EMPTY;
            hash_next[col] = HYPERLU_EMPTY;
            if (col_alive[col])
            {
                _uint_t d = col_deg[col];
                _uint_t h = head[d];
                bnext[col] = h; bprev[col] = HYPERLU_EMPTY;
                if (h != HYPERLU_EMPTY) bprev[h] = col;
                head[d] = col;
                if (d < mindeg) mindeg = d;
            }
        }
    }

    /* Emit full permutation: expanded roots followed by dense columns */
    {
        _uint_t pos = 0;
        for (i = 0; i < n_roots; ++i)
        {
            _uint_t cur = child_head[roots[i]];
            while (cur != HYPERLU_EMPTY && pos < n)
            {
                perm_out[pos++] = cur;
                cur = child_next[cur];
            }
        }
        for (i = 0; i < n_dense && pos < n; ++i)
        {
            _uint_t cur = child_head[dense_cols[i]];
            while (cur != HYPERLU_EMPTY && pos < n)
            {
                perm_out[pos++] = cur;
                cur = child_next[cur];
            }
        }
        /* Safety: append any remaining unvisited columns */
        if (pos < n)
        {
            memset(col_alive, 0, (size_t)n);
            for (i = 0; i < pos; ++i) col_alive[perm_out[i]] = 1;
            for (i = 0; i < n; ++i) if (!col_alive[i] && pos < n) perm_out[pos++] = i;
        }
    }

    free(tr_ap); free(tr_ai);
    free(elem_start); free(elem_len); free(elem_cap); free(row_score); free(elem_buf);
    free(col_start); free(col_len); free(col_cap); free(col_deg); free(var_buf);
    free(head); free(bnext); free(bprev);
    free(child_head); free(child_tail); free(child_next);
    free(u_list); free(w_tag); free(col_hash); free(hash_head); free(hash_next);
    free(roots); free(dense_cols); free(cmp_tag); nv = (free(nv), NULL); free(w);
    free(row_alive); free(col_alive);
    return HYPERLU_OK;

oom_fail:
    free(tr_ap); free(tr_ai);
    free(elem_start); free(elem_len); free(elem_cap); free(row_score); free(elem_buf);
    free(col_start); free(col_len); free(col_cap); free(col_deg); free(var_buf);
    free(head); free(bnext); free(bprev);
    free(child_head); free(child_tail); free(child_next);
    free(u_list); free(w_tag); free(col_hash); free(hash_head); free(hash_next);
    free(roots); free(dense_cols); free(cmp_tag); free(nv); free(w);
    free(row_alive); free(col_alive);
    return HYPERLU_ERR_OOM;
}

/* A bounded Markowitz pass eliminates cheap matched pivots on the directed
 * graph. Only the remaining Schur-complement graph is symmetrized for AMD. */
typedef struct
{
    HyperluSchurEntry *entries;
    size_t count, capacity;
    int owns_entries;
} DirectedAdjacency;

static int directed_compare_column(const void *a, const void *b)
{
    _uint_t x = ((const HyperluSchurEntry *)a)->vertex, y = ((const HyperluSchurEntry *)b)->vertex;
    return (x > y) - (x < y);
}

static size_t directed_find_column(const DirectedAdjacency *row, _uint_t column)
{
    size_t lo = 0, hi = row->count;
    while (lo < hi)
    {
        size_t mid = lo + (hi - lo) / 2;
        if (row->entries[mid].vertex < column) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static int directed_insert(DirectedAdjacency *row, _uint_t column, _uint_t *slot)
{
    size_t at = directed_find_column(row, column);
    if (at < row->count && row->entries[at].vertex == column)
    {
        *slot = row->entries[at].slot;
        return 0;
    }
    if (row->count == row->capacity)
    {
        if (row->capacity > SIZE_MAX / sizeof(*row->entries) / 2) return -1;
        size_t capacity = row->capacity ? row->capacity * 2 : 4;
        HyperluSchurEntry *entries;
        if (row->owns_entries)
            entries = realloc(row->entries, capacity * sizeof(*entries));
        else
        {
            entries = malloc(capacity * sizeof(*entries));
            if (entries && row->count)
                memcpy(entries, row->entries, row->count * sizeof(*entries));
        }
        if (!entries) return -1;
        row->entries = entries;
        row->capacity = capacity;
        row->owns_entries = 1;
    }
    memmove(row->entries + at + 1, row->entries + at,
            (row->count - at) * sizeof(*row->entries));
    row->entries[at] = (HyperluSchurEntry){column, *slot};
    row->count++;
    return 1;
}

static void directed_remove(DirectedAdjacency *row, _uint_t column)
{
    size_t at = directed_find_column(row, column);
    row->count--;
    memmove(row->entries + at, row->entries + at + 1,
            (row->count - at) * sizeof(*row->entries));
}

/* Preserve all acquired storage if a later allocation fails. */
static void *directed_reserve(void *data, size_t *capacity, size_t count, size_t width)
{
    size_t grown = *capacity ? *capacity + *capacity / 2 + 32 : 256;
    if (grown < count) grown = count;
    if (grown > SIZE_MAX / width) return NULL;
    void *next = realloc(data, grown * width);
    if (next) *capacity = grown;
    return next;
}

enum { DIRECTED_PRODUCT_LIMIT = 256 };

static double directed_key(_uint_t n, _uint_t v, size_t in, size_t out)
{
    uint64_t product = (uint64_t)in * out;
    double width = 2.0 * n + 1.0;
    if (product > DIRECTED_PRODUCT_LIMIT) return (DIRECTED_PRODUCT_LIMIT + 1) * width;
    return (double)product * width + (double)(in + out) + (double)v / ((double)n + 1.0);
}

static void directed_update(_uint_t n, _uint_t v, DirectedAdjacency *incoming,
                            DirectedAdjacency *outgoing, _uint_t *heap,
                            _int_t *position, _uint_t heap_size, double *key)
{
    double prior = key[v];
    key[v] = directed_key(n, v, incoming[v].count, outgoing[v].count);
    if (key[v] < prior)
        order_heap_sift_up((_uint_t)position[v], heap, position, key);
    else if (key[v] > prior)
        order_heap_sift_down((_uint_t)position[v], heap_size, heap, position, key);
}

static int order_directed(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                        const _uint_t *match, _uint_t dense, _uint_t *perm,
                        double *out_flops, double *out_nnz, HyperluSchurPlan *plan)
{
    if (ap[n] != 0 && SIZE_MAX / ap[n] < sizeof(HyperluSchurEntry))
        return HYPERLU_ERR_OOM;
    int ret = HYPERLU_ERR_OOM;
    DirectedAdjacency *incoming = calloc((size_t)n, sizeof(*incoming));
    DirectedAdjacency *outgoing = calloc((size_t)n, sizeof(*outgoing));
    _uint_t *heap = malloc((size_t)n * sizeof(*heap));
    _int_t *position = malloc((size_t)n * sizeof(*position));
    double *key = malloc((size_t)n * sizeof(*key));
    _uint_t *tail_ap = NULL, *tail_ai = NULL, *tail_order = NULL;
    _uint_t *sym_ap = NULL, *sym_ai = NULL;
    _uint_t count = 0, slots = ap[n];
    _uint_t *diagonal = NULL;
    double flops = 0.0, nnz = 0.0;
    size_t source_entries = ap[n] ? ap[n] : 1;
    HyperluSchurEntry *out_pool = malloc(source_entries * sizeof(*out_pool));
    HyperluSchurEntry *in_pool = malloc(source_entries * sizeof(*in_pool));
    if (!incoming || !outgoing || !heap || !position || !key || !out_pool || !in_pool) goto done;

    if (plan)
    {
        diagonal = malloc((size_t)n * sizeof(*diagonal));
        plan->l_ap = calloc((size_t)n + 1, sizeof(*plan->l_ap));
        plan->u_ap = calloc((size_t)n + 1, sizeof(*plan->u_ap));
        plan->diag = malloc((size_t)n * sizeof(*plan->diag));
        if (!diagonal || !plan->l_ap || !plan->u_ap || !plan->diag) goto done;
        for (_uint_t v = 0; v < n; ++v) diagonal[v] = HYPERLU_EMPTY;
    }

    for (_uint_t v = 0; v < n; ++v)
    {
        _uint_t row = match[v];
        DirectedAdjacency *edges = &outgoing[v];
        size_t capacity = ap[row + 1] - ap[row];
        if (!capacity) continue;
        edges->entries = out_pool + ap[row];
        edges->capacity = capacity;
        int sorted = 1;
        size_t count = 0;
        for (_uint_t p = ap[row]; p < ap[row + 1]; ++p)
        {
            if (ai[p] != v)
            {
                if (count && ai[p] <= edges->entries[count - 1].vertex) sorted = 0;
                edges->entries[count++] = (HyperluSchurEntry){ai[p], p};
            }
            else if (plan)
                diagonal[v] = p;
        }
        if (plan && diagonal[v] == HYPERLU_EMPTY) { ret = HYPERLU_ERR_ARGUMENT; goto done; }
        if (!sorted)
        {
            qsort(edges->entries, count, sizeof(*edges->entries), directed_compare_column);
            size_t unique = 1;
            for (size_t p = 1; p < count; ++p)
                if (edges->entries[p].vertex != edges->entries[unique - 1].vertex)
                    edges->entries[unique++] = edges->entries[p];
            count = unique;
        }
        edges->count = count;
        for (size_t p = 0; p < count; ++p)
            ++incoming[edges->entries[p].vertex].capacity;
    }
    size_t start = 0;
    for (_uint_t v = 0; v < n; ++v)
    {
        incoming[v].entries = in_pool + start;
        start += incoming[v].capacity;
    }
    for (_uint_t v = 0; v < n; ++v)
        for (size_t p = 0; p < outgoing[v].count; ++p)
        {
            HyperluSchurEntry entry = outgoing[v].entries[p];
            DirectedAdjacency *in = &incoming[entry.vertex];
            in->entries[in->count++] = (HyperluSchurEntry){v, entry.slot};
        }
    for (_uint_t v = 0; v < n; ++v)
    {
        heap[v] = v;
        position[v] = (_int_t)v;
        key[v] = directed_key(n, v, incoming[v].count, outgoing[v].count);
    }
    for (_uint_t v = n / 2; v > 0; --v)
        order_heap_sift_down(v - 1, n, heap, position, key);

    const double stop_key = (DIRECTED_PRODUCT_LIMIT + 1) * (2.0 * n + 1.0);
    _uint_t remaining = n;
    while (remaining && key[heap[0]] < stop_key)
    {
        _uint_t v = heap[0];
        DirectedAdjacency *pred = &incoming[v], *succ = &outgoing[v];
        perm[count++] = v;
        position[v] = -1;
        remaining--;
        if (remaining)
        {
            heap[0] = heap[remaining];
            order_heap_sift_down(0, remaining, heap, position, key);
        }

        flops += 2.0 * (double)pred->count * (double)succ->count;
        nnz += (double)(pred->count + succ->count);
        if (flops > 32.0 * ap[n])
        {
            ret = HYPERLU_ERR_ARGUMENT;
            goto done;
        }
        if (plan)
        {
            size_t l0 = plan->l_ap[count - 1], u0 = plan->u_ap[count - 1];
            size_t targets = plan->update_count + pred->count * succ->count;
            if (l0 + pred->count >= HYPERLU_EMPTY || u0 + succ->count >= HYPERLU_EMPTY) goto done;
            if (l0 + pred->count > plan->l_capacity)
            {
                HyperluSchurEntry *l = directed_reserve(plan->l, &plan->l_capacity,
                                                    l0 + pred->count, sizeof(*l));
                if (!l) goto done;
                plan->l = l;
            }
            if (u0 + succ->count > plan->u_capacity)
            {
                HyperluSchurEntry *u = directed_reserve(plan->u, &plan->u_capacity,
                                                    u0 + succ->count, sizeof(*u));
                if (!u) goto done;
                plan->u = u;
            }
            if (targets > plan->update_capacity)
            {
                _uint_t *updates = directed_reserve(plan->updates, &plan->update_capacity,
                                                    targets, sizeof(*updates));
                if (!updates) goto done;
                plan->updates = updates;
            }
            if (pred->count) memcpy(plan->l + l0, pred->entries, pred->count * sizeof(*plan->l));
            if (succ->count) memcpy(plan->u + u0, succ->entries, succ->count * sizeof(*plan->u));
            plan->l_ap[count] = (_uint_t)(l0 + pred->count);
            plan->u_ap[count] = (_uint_t)(u0 + succ->count);
            plan->diag[count - 1] = diagonal[v];
        }
        for (size_t j = 0; j < pred->count; ++j)
            directed_remove(&outgoing[pred->entries[j].vertex], v);
        for (size_t k = 0; k < succ->count; ++k)
            directed_remove(&incoming[succ->entries[k].vertex], v);
        for (size_t j = 0; j < pred->count; ++j)
            for (size_t k = 0; k < succ->count; ++k)
            {
                _uint_t row = pred->entries[j].vertex, column = succ->entries[k].vertex;
                _uint_t slot = slots;
                if (row == column)
                {
                    if (!plan) continue;
                    slot = diagonal[row];
                }
                else
                {
                    int inserted = directed_insert(&outgoing[row], column, &slot);
                    if (inserted < 0) goto done;
                    if (inserted)
                    {
                        if (slots == HYPERLU_EMPTY - 1 || directed_insert(&incoming[column], row, &slot) < 0)
                            goto done;
                        slots++;
                    }
                }
                if (plan) plan->updates[plan->update_count++] = slot;
            }
        for (size_t j = 0; j < pred->count; ++j)
            directed_update(n, pred->entries[j].vertex, incoming, outgoing, heap, position, remaining, key);
        for (size_t k = 0; k < succ->count; ++k)
            directed_update(n, succ->entries[k].vertex, incoming, outgoing, heap, position, remaining, key);
    }

    /* Only use the directed order when it substantially reduces the graph. */
    if (remaining > n / 4)
    {
        ret = HYPERLU_ERR_ARGUMENT;
        goto done;
    }
    if (plan)
    {
        if (!remaining) { ret = HYPERLU_ERR_ARGUMENT; goto done; }
        _uint_t local = 0;
        size_t tail_nnz = remaining;
        for (_uint_t v = 0; v < n; ++v)
            if (position[v] >= 0)
            {
                position[v] = (_int_t)local;
                heap[local++] = v;
                tail_nnz += outgoing[v].count;
            }
        if (tail_nnz >= HYPERLU_EMPTY) goto done;
        plan->tail_ap = malloc(((size_t)remaining + 1) * sizeof(*plan->tail_ap));
        plan->tail_ai = malloc(tail_nnz * sizeof(*plan->tail_ai));
        plan->tail_slot = malloc(tail_nnz * sizeof(*plan->tail_slot));
        plan->seed = malloc((size_t)ap[n] * sizeof(*plan->seed));
        _uint_t *remap = malloc((size_t)slots * sizeof(*remap));
        if (!remap || !plan->tail_ap || !plan->tail_ai || !plan->tail_slot || !plan->seed)
        {
            free(remap);
            goto done;
        }

        _uint_t next = 0, index = 0;
        for (_uint_t k = 0; k < count; ++k) position[perm[k]] = (_int_t)k;
        for (_uint_t k = 0; k < remaining; ++k)
        {
            perm[count + k] = heap[k];
            position[heap[k]] = (_int_t)(count + k);
        }
        for (_uint_t k = 0; k < count; ++k)
        {
            _uint_t d = plan->diag[k];
            remap[d] = index;
            plan->diag[k] = index++;
            for (_uint_t p = plan->u_ap[k]; p < plan->u_ap[k + 1]; ++p)
            {
                HyperluSchurEntry *entry = &plan->u[p];
                entry->vertex = (_uint_t)position[entry->vertex];
                remap[entry->slot] = index;
                entry->slot = index++;
            }
            for (_uint_t p = plan->l_ap[k]; p < plan->l_ap[k + 1]; ++p)
            {
                HyperluSchurEntry *entry = &plan->l[p];
                entry->vertex = (_uint_t)position[entry->vertex];
                remap[entry->slot] = index;
                entry->slot = index++;
            }
        }
        plan->tail_ap[0] = 0;
        for (_uint_t k = 0; k < remaining; ++k)
        {
            _uint_t v = heap[k];
            const DirectedAdjacency *row = &outgoing[v];
            size_t diagonal_pos = directed_find_column(row, v), p = 0;
            for (; p < diagonal_pos; ++p)
            {
                HyperluSchurEntry entry = row->entries[p];
                plan->tail_ai[next] = (_uint_t)position[entry.vertex] - count;
                remap[entry.slot] = index;
                plan->tail_slot[next++] = index++;
            }
            plan->tail_ai[next] = k;
            remap[diagonal[v]] = index;
            plan->tail_slot[next++] = index++;
            for (; p < row->count; ++p)
            {
                HyperluSchurEntry entry = row->entries[p];
                plan->tail_ai[next] = (_uint_t)position[entry.vertex] - count;
                remap[entry.slot] = index;
                plan->tail_slot[next++] = index++;
            }
            plan->tail_ap[k + 1] = next;
        }
        for (_uint_t i = 0; i < ap[n]; ++i) plan->seed[i] = remap[i];
        for (size_t i = 0; i < plan->update_count; ++i) plan->updates[i] = remap[plan->updates[i]];
        free(remap);
        plan->n = n;
        plan->prefix = count;
        plan->slots = slots;
        plan->tail_nnz = (_uint_t)tail_nnz;
    }
    else if (remaining)
    {
        _uint_t local = 0;
        size_t tail_nnz = 0;
        for (_uint_t v = 0; v < n; ++v)
            if (position[v] >= 0)
            {
                position[v] = (_int_t)local;
                heap[local++] = v;
                tail_nnz += outgoing[v].count;
            }
        if (tail_nnz > (size_t)HYPERLU_EMPTY / 2) goto done;
        tail_ap = malloc(((size_t)remaining + 1) * sizeof(*tail_ap));
        tail_ai = malloc((tail_nnz ? tail_nnz : 1) * sizeof(*tail_ai));
        tail_order = malloc((size_t)remaining * sizeof(*tail_order));
        if (!tail_ap || !tail_ai || !tail_order) goto done;

        size_t next = 0;
        tail_ap[0] = 0;
        for (_uint_t i = 0; i < remaining; ++i)
        {
            const DirectedAdjacency *row = &outgoing[heap[i]];
            for (size_t p = 0; p < row->count; ++p)
                tail_ai[next++] = (_uint_t)position[row->entries[p].vertex];
            tail_ap[i + 1] = (_uint_t)next;
        }
        ret = hyperlu_build_sym_pattern(remaining, tail_ap, tail_ai, NULL, NULL, &sym_ap, &sym_ai);
        if (ret != HYPERLU_OK) goto done;
        HyperluOrderCand tail = {.perm = tail_order};
        ret = hyperlu_compute_ordering_with_cost(ORDERING_AMO3, remaining, sym_ap, sym_ai, dense, &tail);
        if (ret != HYPERLU_OK) goto done;
        flops += tail.pred_flops;
        nnz += tail.pred_nnz;
        if (nnz > 40000000.0)
        {
            ret = HYPERLU_ERR_ARGUMENT;
            goto done;
        }
        for (_uint_t i = 0; i < remaining; ++i)
            perm[count + i] = heap[tail_order[i]];
    }
    *out_flops = flops;
    *out_nnz = nnz;
    ret = HYPERLU_OK;

done:
    if (incoming)
        for (_uint_t v = 0; v < n; ++v)
            if (incoming[v].owns_entries) free(incoming[v].entries);
    if (outgoing)
        for (_uint_t v = 0; v < n; ++v)
            if (outgoing[v].owns_entries) free(outgoing[v].entries);
    free(diagonal);
    free(out_pool); free(in_pool);
    free(incoming); free(outgoing); free(heap); free(position); free(key);
    free(tail_ap); free(tail_ai); free(tail_order); free(sym_ap); free(sym_ai);
    return ret;
}


int hyperlu_order_directed(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                        const _uint_t *match, _uint_t dense, _uint_t *perm,
                        double *out_flops, double *out_nnz)
{
    return order_directed(n, ap, ai, match, dense, perm, out_flops, out_nnz, NULL);
}

int hyperlu_order_schur(HyperLUContext *ctx, const _uint_t *match, _uint_t *perm,
                     double *flops, double *nnz)
{
    HyperluSchurPlan *plan = calloc(1, sizeof(*plan));
    if (!plan) return HYPERLU_ERR_OOM;
    int rc = order_directed(ctx->n, ctx->a_ap, ctx->a_ai, match, 0, perm, flops, nnz, plan);
    if (rc == HYPERLU_OK) ctx->schur = plan;
    else hyperlu_schur_free(plan);
    return rc;
}
