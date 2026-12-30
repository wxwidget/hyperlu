/*
 * hyperlu_factor_complex.c
 *
 * Complex-valued Gilbert-Peierls left-looking sparse LU factorization
 * with Smith's complex division (via cached 1/U[j,j]) and fast flat-CSR ReFactorize.
 */

#include "hyperlu_internal.h"
#if defined(__linux__) && !defined(__HYPERLU_INT64)
#include <linux/futex.h>
#include <sys/syscall.h>
#define HYPERLU_DYN_FUTEX 1
#endif
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

/* If both components are at most half the current maximum, the
 * Euclidean magnitude cannot replace it. Keep hypot for contenders. */
static inline double complex_abs_candidate(double re, double im, double current)
{
    double half = 0.5 * current;
    if (fabs(re) <= half && fabs(im) <= half && isfinite(half))
        return 0.0;
    return hyperlu_cabs(re, im);
}

static inline int ensure_row_cap_complex(
    HyperluArena *arena, HyperluRowFactor *rf, _uint_t need_l, _uint_t need_u)
{
    if (need_l > rf->l_cap)
    {
        _uint_t ncap = need_l;
        _uint_t *ni = (_uint_t *)hyperlu_arena_alloc(arena, (size_t)ncap * sizeof(_uint_t), 8);
        _double_t *nv = (_double_t *)hyperlu_arena_alloc(arena, (size_t)ncap * 2 * sizeof(_double_t), 16);
        if (!ni || !nv) return HYPERLU_ERR_OOM;
        rf->l_idx = ni;
        rf->l_val = nv;
        rf->l_cap = ncap;
    }
    if (need_u > rf->u_cap)
    {
        _uint_t ncap = need_u;
        _uint_t *ni = (_uint_t *)hyperlu_arena_alloc(arena, (size_t)ncap * sizeof(_uint_t), 8);
        _double_t *nv = (_double_t *)hyperlu_arena_alloc(arena, (size_t)ncap * 2 * sizeof(_double_t), 16);
        if (!ni || !nv) return HYPERLU_ERR_OOM;
        rf->u_idx = ni;
        rf->u_val = nv;
        rf->u_cap = ncap;
    }
    return HYPERLU_OK;
}

static int factor_complex_row_impl(
    HyperLUContext *ctx,
    HyperluThreadWork *ws,
    const _double_t *ax,
    _uint_t k,
    int allow_pivoting,
    double pivot_tol,
    double perturb_eps,
    int do_dyn_scale)
{
    _uint_t n = ctx->n;
    _uint_t *flag = ws->flag;
    _uint_t *stack = ws->stack;
    _uint_t *xi = ws->xi;
    _uint_t *dfs_pos = ws->dfs_pos;
    _double_t *wr = ws->w_real;
    _double_t *wi = ws->w_imag;
    _uint_t *col_to_step = ctx->col_to_step;
    _uint_t *piv_col = ctx->piv_col;
    HyperluRowFactor *rows = ctx->rows;
    _double_t *diag_inv = ctx->diag_inv; /* 2*n doubles */
    _uint_t top = n;
    _uint_t b_start = ctx->b_ap[k], b_end = ctx->b_ap[k + 1], p;
    _uint_t r_orig = ctx->row_perm[k];
    double rs = ctx->row_scale ? ctx->row_scale[r_orig] : 1.0;
    double row_max_a = 0.0;
    _uint_t u_cnt = 0, l_cnt = 0, q;
    _uint_t *u_list = ws->seen_tag;
    int is_parallel = !allow_pivoting;
    _uint_t mark = ws->tag_gen;
    _uint_t mark_dfs;

    ws->tag_gen += 2;
    if (ws->tag_gen >= (_uint_t)0x70000000U)
    {
        memset(flag, 0, (size_t)n * sizeof(_uint_t));
        mark = 1;
        ws->tag_gen = 3;
    }
    mark_dfs = mark + 1;

    if (do_dyn_scale != 0)
    {
        double acc = 0.0;
        for (p = b_start; p < b_end; ++p)
        {
            size_t mp = ctx->b_map[p];
            double v = hyperlu_cabs(ax[2 * mp], ax[2 * mp + 1]);
            if (do_dyn_scale > 0) { if (v > acc) acc = v; }
            else acc += v;
        }
        if (ctx->btf_active && ctx->btf_has_f && ctx->btf_f_ap)
        {
            for (p = ctx->btf_f_ap[k]; p < ctx->btf_f_ap[k + 1]; ++p)
            {
                size_t mp = ctx->btf_f_map[p];
                double v = hyperlu_cabs(ax[2 * mp], ax[2 * mp + 1]);
                if (do_dyn_scale > 0) { if (v > acc) acc = v; }
                else acc += v;
            }
        }
        if (acc > 1e-300)
        {
            double dr = 1.0 / acc;
            ctx->dyn_rscale[k] = dr;
            rs *= dr;
        }
        else ctx->dyn_rscale[k] = 1.0;
    }
    else if (ctx->dyn_rscale)
    {
        ctx->dyn_rscale[k] = 1.0;
    }

    /* Pass 1: scatter ALL entries of row k of B */
    for (p = b_start; p < b_end; ++p)
    {
        _uint_t orig_c = ctx->b_ai[p];
        size_t mp = ctx->b_map[p];
        double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
        double s = rs * cs;
        double vr = s * ax[2 * mp];
        double vi = s * ax[2 * mp + 1];
        if (!allow_pivoting)
        {
            double av = complex_abs_candidate(vr, vi, row_max_a);
            if (av > row_max_a) row_max_a = av;
        }
        wr[orig_c] = vr;
        wi[orig_c] = vi;
        flag[orig_c] = mark;
    }

    /* Pass 2: DFS reach over U using mark_dfs */
    for (p = b_start; p < b_end; ++p)
    {
        _uint_t orig_c = ctx->b_ai[p];
        _uint_t step;
        if (flag[orig_c] == mark_dfs) continue;
        flag[orig_c] = mark_dfs;

        step = col_to_step[orig_c];
        if (step < k)
        {
            _int_t head = 0;
            if (is_parallel && ctx->par_need_wait)
            {
                _uint_t dgen = ctx->par_done_gen;
                while (__atomic_load_n(&ctx->par_row_done[step], __ATOMIC_ACQUIRE) != dgen)
                {
                    {
                        int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                        if (err_rc) return err_rc;
                    }
#if defined(__x86_64__) || defined(_M_X64)
                    __asm__ __volatile__("pause");
#endif
                }
            }
            stack[0] = step;
            dfs_pos[0] = 1;

            while (head >= 0)
            {
                _uint_t j = stack[head];
                _uint_t ulen = (allow_pivoting && ctx->sym_prune && ctx->sym_prune[j] != HYPERLU_EMPTY)
                               ? ctx->sym_prune[j] : rows[j].u_len;
                _uint_t *ui = rows[j].u_idx;
                _uint_t pp = dfs_pos[head];
                int pushed = 0;

                while (pp < ulen)
                {
                    _uint_t nb_c = ui[pp++];
                    if (flag[nb_c] != mark_dfs)
                    {
                        _uint_t nb_step;
                        if (flag[nb_c] != mark) { wr[nb_c] = 0.0; wi[nb_c] = 0.0; }
                        flag[nb_c] = mark_dfs;
                        nb_step = col_to_step[nb_c];
                        if (nb_step < k)
                        {
                            if (is_parallel && ctx->par_need_wait)
                            {
                                _uint_t dgen = ctx->par_done_gen;
                                while (__atomic_load_n(&ctx->par_row_done[nb_step], __ATOMIC_ACQUIRE) != dgen)
                                {
                                    {
                                        int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                                        if (err_rc) return err_rc;
                                    }
#if defined(__x86_64__) || defined(_M_X64)
                                    __asm__ __volatile__("pause");
#endif
                                }
                            }
                            dfs_pos[head] = pp;
                            head++;
                            stack[head] = nb_step;
                            dfs_pos[head] = 1;
                            pushed = 1;
                            break;
                        }
                        else
                        {
                            u_list[u_cnt++] = nb_c;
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
            u_list[u_cnt++] = orig_c;
        }
    }

    l_cnt = n - top;
    {
        int rc = ensure_row_cap_complex(&ws->arena, &rows[k], l_cnt, (u_cnt > 0) ? u_cnt : 1);
        if (rc != HYPERLU_OK) { ws->status = rc; return rc; }
    }

    {
        _uint_t *li = rows[k].l_idx;
        _double_t *lv = rows[k].l_val;
        _uint_t lw = 0;
        double fl = 0.0;

        for (q = top; q < n; ++q)
        {
            _uint_t j = xi[q];
            _uint_t pc = piv_col[j];
            double dr, di;
            hyperlu_cmul(wr[pc], wi[pc], diag_inv[2 * j], diag_inv[2 * j + 1], &dr, &di);
            if (!allow_pivoting && ctx->par_check_piv_stab && perturb_eps <= 0.0 &&
                hyperlu_cabs2(dr, di) > 1e8)
            {
                ws->singular_row = r_orig;
                ws->status = HYPERLU_ERR_NUM_SINGULAR;
                return HYPERLU_ERR_NUM_SINGULAR;
            }
            li[lw] = j;
            lv[2 * lw] = dr;
            lv[2 * lw + 1] = di;
            lw++;

            if (dr != 0.0 || di != 0.0)
            {
                _uint_t ulen = rows[j].u_len;
                const _uint_t * __restrict ui = rows[j].u_idx;
                const _double_t * __restrict uv = rows[j].u_val;
                _uint_t s = 1;
                for (; s + 3 < ulen; s += 4)
                {
                    _uint_t c0 = ui[s], c1 = ui[s + 1], c2 = ui[s + 2], c3 = ui[s + 3];
                    double ur0 = uv[2 * s],     ui0 = uv[2 * s + 1];
                    double ur1 = uv[2 * s + 2], ui1 = uv[2 * s + 3];
                    double ur2 = uv[2 * s + 4], ui2 = uv[2 * s + 5];
                    double ur3 = uv[2 * s + 6], ui3 = uv[2 * s + 7];
                    wr[c0] -= (dr * ur0 - di * ui0); wi[c0] -= (dr * ui0 + di * ur0);
                    wr[c1] -= (dr * ur1 - di * ui1); wi[c1] -= (dr * ui1 + di * ur1);
                    wr[c2] -= (dr * ur2 - di * ui2); wi[c2] -= (dr * ui2 + di * ur2);
                    wr[c3] -= (dr * ur3 - di * ui3); wi[c3] -= (dr * ui3 + di * ur3);
                }
                for (; s < ulen; ++s)
                {
                    _uint_t col = ui[s];
                    double ur = uv[2 * s], ui_v = uv[2 * s + 1];
                    wr[col] -= (dr * ur - di * ui_v);
                    wi[col] -= (dr * ui_v + di * ur);
                }
                fl += 8.0 * (double)(ulen - 1) + 6.0;
            }
        }
        rows[k].l_len = lw;
        ws->flops += fl;
        ws->nnz_l += lw;
    }

    /* Pivot selection */
    {
        _uint_t piv_idx_in_u = HYPERLU_EMPTY;
        _uint_t chosen_c = HYPERLU_EMPTY;
        double max_abs = 0.0;
        _uint_t max_pos = HYPERLU_EMPTY;
        _uint_t pref_c = allow_pivoting ? ctx->col_perm_init[k] : ctx->piv_col[k];
        _uint_t pref_pos = HYPERLU_EMPTY;
        double pref_abs = 0.0;
        double pr, pi, pabs;

        for (q = 0; q < u_cnt; ++q)
        {
            _uint_t c = u_list[q];
            double av = complex_abs_candidate(wr[c], wi[c], c == pref_c ? 0.0 : max_abs);
            if (c == pref_c) { pref_pos = q; pref_abs = av; }
            if (av > max_abs) { max_abs = av; max_pos = q; }
        }

        if (allow_pivoting)
        {
            if (pref_pos != HYPERLU_EMPTY && pref_abs >= pivot_tol * max_abs && pref_abs > 0.0)
                piv_idx_in_u = pref_pos;
            else if (max_pos != HYPERLU_EMPTY && max_abs > 0.0)
            {
                piv_idx_in_u = max_pos;
                if (u_list[max_pos] != pref_c) ws->offdiag_pivots++;
            }
            else if (pref_pos != HYPERLU_EMPTY) piv_idx_in_u = pref_pos;
            else if (u_cnt > 0) piv_idx_in_u = 0;
            else
            {
                if (perturb_eps > 0.0)
                {
                    chosen_c = (col_to_step[pref_c] == HYPERLU_EMPTY) ? pref_c : HYPERLU_EMPTY;
                    if (chosen_c == HYPERLU_EMPTY)
                    {
                        for (q = 0; q < n; ++q)
                            if (col_to_step[ctx->col_perm_init[q]] == HYPERLU_EMPTY)
                            { chosen_c = ctx->col_perm_init[q]; break; }
                    }
                    pr = perturb_eps; pi = 0.0;
                    ws->perturbed_pivots++;
                    piv_col[k] = chosen_c;
                    col_to_step[chosen_c] = k;
                    rows[k].u_idx[0] = k;
                    rows[k].u_val[0] = pr;
                    rows[k].u_val[1] = pi;
                    rows[k].u_len = 1;
                    if (ctx->sym_prune) ctx->sym_prune[k] = 1;
                    hyperlu_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
                    ws->nnz_u += 1;
                    return HYPERLU_OK;
                }
                ws->singular_row = r_orig;
                ws->status = HYPERLU_ERR_NUM_SINGULAR;
                return HYPERLU_ERR_NUM_SINGULAR;
            }
            chosen_c = u_list[piv_idx_in_u];
            pr = wr[chosen_c]; pi = wi[chosen_c];
        }
        else
        {
            chosen_c = pref_c;
            if (pref_pos == HYPERLU_EMPTY)
            {
                ws->singular_row = r_orig;
                ws->status = HYPERLU_ERR_NUM_SINGULAR;
                return HYPERLU_ERR_NUM_SINGULAR;
            }
            piv_idx_in_u = pref_pos;
            pr = wr[chosen_c]; pi = wi[chosen_c];
            pabs = hyperlu_cabs(pr, pi);
            if (pabs < 1e-13 * (max_abs > row_max_a ? max_abs : row_max_a) && perturb_eps <= 0.0)
            {
                ws->singular_row = r_orig;
                ws->status = HYPERLU_ERR_NUM_SINGULAR;
                return HYPERLU_ERR_NUM_SINGULAR;
            }
        }

        pabs = hyperlu_cabs(pr, pi);
        if (pabs == 0.0 || (perturb_eps > 0.0 && pabs < perturb_eps))
        {
            if (perturb_eps > 0.0)
            {
                if (pabs > 0.0) { double sc = perturb_eps / pabs; pr *= sc; pi *= sc; }
                else { pr = perturb_eps; pi = 0.0; }
                ws->perturbed_pivots++;
            }
            else
            {
                ws->singular_row = r_orig;
                ws->status = HYPERLU_ERR_NUM_SINGULAR;
                return HYPERLU_ERR_NUM_SINGULAR;
            }
        }

        if (allow_pivoting)
        {
            piv_col[k] = chosen_c;
            col_to_step[chosen_c] = k;
        }
        rows[k].u_idx[0] = k;
        rows[k].u_val[0] = pr;
        rows[k].u_val[1] = pi;
        hyperlu_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);

        {
            _uint_t *ui = rows[k].u_idx;
            _double_t *uv = rows[k].u_val;
            _uint_t uw = 1;
            for (q = 0; q < u_cnt; ++q)
            {
                if (q == piv_idx_in_u) continue;
                _uint_t c = u_list[q];
                ui[uw] = c;
                uv[2 * uw] = wr[c];
                uv[2 * uw + 1] = wi[c];
                uw++;
            }
            rows[k].u_len = uw;
            ws->nnz_u += uw;
            if (allow_pivoting && ctx->sym_prune)
            {
                ctx->sym_prune[k] = uw;
                for (q = 0; q < rows[k].l_len; ++q)
                {
                    _uint_t j = rows[k].l_idx[q];
                    _uint_t plen = ctx->sym_prune[j];
                    if (plen > 2U && plen <= rows[j].u_len)
                    {
                        _uint_t *jui = rows[j].u_idx;
                        _double_t *juv = rows[j].u_val;
                        _uint_t p_piv = HYPERLU_EMPTY;
                        for (_uint_t p2 = 1; p2 < plen; ++p2)
                        {
                            if (jui[p2] == chosen_c) { p_piv = p2; break; }
                        }
                        if (p_piv != HYPERLU_EMPTY)
                        {
                            if (p_piv != 1U)
                            {
                                _uint_t tc = jui[1]; double tr = juv[2], ti = juv[3];
                                jui[1] = jui[p_piv]; juv[2] = juv[2 * p_piv]; juv[3] = juv[2 * p_piv + 1];
                                jui[p_piv] = tc; juv[2 * p_piv] = tr; juv[2 * p_piv + 1] = ti;
                            }
                            _uint_t np = 2U;
                            for (_uint_t p2 = 2U; p2 < plen; ++p2)
                            {
                                _uint_t c2 = jui[p2];
                                if (col_to_step[c2] < k)
                                {
                                    if (p2 != np)
                                    {
                                        _uint_t tc = jui[np]; double tr = juv[2 * np], ti = juv[2 * np + 1];
                                        jui[np] = c2; juv[2 * np] = juv[2 * p2]; juv[2 * np + 1] = juv[2 * p2 + 1];
                                        jui[p2] = tc; juv[2 * p2] = tr; juv[2 * p2 + 1] = ti;
                                    }
                                    np++;
                                }
                            }
                            ctx->sym_prune[j] = np;
                        }
                    }
                }
            }
        }
    }
    return HYPERLU_OK;
}

int hyperlu_factorize_complex_row(
    HyperLUContext *ctx,
    HyperluThreadWork *ws,
    const _double_t *ax,
    _uint_t k)
{
    return factor_complex_row_impl(ctx, ws, ax, k, 0,
                                   ctx->par_pivot_tol, ctx->par_perturb_eps,
                                   ctx->par_do_dyn_scale);
}

int hyperlu_factorize_complex_serial(HyperLUContext *ctx, const _double_t *ax)
{
    _uint_t n = ctx->n, k;
    int ret;
    double pivot_tol = ctx->cfg[1];
    double perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    int do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);

    if (pivot_tol < 0.0) pivot_tol = 0.0;
    if (pivot_tol > 1.0) pivot_tol = 1.0;

    ret = hyperlu_ws_ensure(&ctx->serial_ws, n, 1);
    if (ret != HYPERLU_OK) return ret;
    hyperlu_reset_factors(ctx);

    for (k = 0; k < n; ++k)
    {
        ctx->col_to_step[k] = HYPERLU_EMPTY;
        ctx->piv_col[k] = HYPERLU_EMPTY;
        if (ctx->sym_prune) ctx->sym_prune[k] = HYPERLU_EMPTY;
    }

    ctx->serial_ws.flops = 0.0;
    ctx->serial_ws.nnz_l = 0;
    ctx->serial_ws.nnz_u = 0;
    ctx->serial_ws.offdiag_pivots = 0;
    ctx->serial_ws.perturbed_pivots = 0;
    ctx->serial_ws.status = HYPERLU_OK;

    for (k = 0; k < n; ++k)
    {
        ret = factor_complex_row_impl(ctx, &ctx->serial_ws, ax, k, 1,
                                      pivot_tol, perturb_eps, do_dyn_scale);
        if (ret != HYPERLU_OK)
        {
            ctx->stat[18] = (double)ctx->serial_ws.singular_row;
            return ret;
        }
    }

    ret = hyperlu_flatten_factors(ctx);
    if (ret != HYPERLU_OK) return ret;

    ret = hyperlu_build_refactor_deps(ctx);
    if (ret != HYPERLU_OK) return ret;

    ctx->total_factor_flops = ctx->serial_ws.flops;
    ctx->solve_flops = 8.0 * (double)(ctx->nnz_l + ctx->nnz_u - n) + 6.0 * (double)n;
    ctx->factor_mem_bytes = ctx->serial_ws.arena.total_bytes;
    ctx->stat[8]  = (double)(ctx->nnz_l + ctx->nnz_u - n);
    ctx->stat[9]  = (double)ctx->nnz_l;
    ctx->stat[10] = (double)ctx->nnz_u;
    ctx->stat[11] = (double)ctx->serial_ws.offdiag_pivots;
    ctx->stat[13] = (double)ctx->serial_ws.perturbed_pivots;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 0.0;
    return HYPERLU_OK;
}

static inline void complex_dyn_fail(HyperLUContext *ctx, int error, _uint_t row)
{
    int expected = HYPERLU_OK;
    if (__atomic_compare_exchange_n(&ctx->par_error, &expected, error, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
    {
        if (row != HYPERLU_EMPTY) ctx->par_singular_row = row;
        __atomic_store_n(&ctx->par_safe_done, HYPERLU_EMPTY, __ATOMIC_SEQ_CST);
#ifdef HYPERLU_DYN_FUTEX
        syscall(SYS_futex, &ctx->par_safe_done, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#endif
    }
}

static inline void complex_dyn_publish(HyperLUContext *ctx, _uint_t row)
{
    _uint_t next = row + 1;
    /* Cancellation may arrive from a worker preparing a later row. */
    if (!__atomic_compare_exchange_n(&ctx->par_safe_done, &row, next, 0,
                                     __ATOMIC_SEQ_CST, __ATOMIC_RELAXED))
        return;
#ifdef HYPERLU_DYN_FUTEX
    if (__atomic_load_n(&ctx->par_dyn_waiters, __ATOMIC_SEQ_CST))
        syscall(SYS_futex, &ctx->par_safe_done, FUTEX_WAKE_BITSET_PRIVATE,
                INT_MAX, NULL, NULL, 1U << (next % 32U));
#endif
}

static inline int complex_dyn_wait(HyperLUContext *ctx, _uint_t row)
{
    _uint_t done;
    for (int spins = 0; spins < 128; ++spins)
    {
        done = __atomic_load_n(&ctx->par_safe_done, __ATOMIC_ACQUIRE);
        if (done >= row) return done != HYPERLU_EMPTY;
#if defined(__x86_64__) || defined(__i386__)
        __asm__ __volatile__("pause");
#endif
    }
#ifdef HYPERLU_DYN_FUTEX
    if (ctx->cfg[2] <= 0.0)
    {
        /* Register before rechecking progress. Either the publisher sees
         * the waiter or the recheck sees the published row. */
        __atomic_add_fetch(&ctx->par_dyn_waiters, 1, __ATOMIC_SEQ_CST);
        while ((done = __atomic_load_n(&ctx->par_safe_done, __ATOMIC_SEQ_CST)) < row)
        {
            if (syscall(SYS_futex, &ctx->par_safe_done, FUTEX_WAIT_BITSET_PRIVATE,
                        done, NULL, NULL, 1U << (row % 32U)) < 0 &&
                errno != EAGAIN && errno != EINTR)
                sched_yield();
        }
        __atomic_sub_fetch(&ctx->par_dyn_waiters, 1, __ATOMIC_SEQ_CST);
        return done != HYPERLU_EMPTY;
    }
#endif
    for (unsigned int spins = 0;
         (done = __atomic_load_n(&ctx->par_safe_done, __ATOMIC_ACQUIRE)) < row; ++spins)
    {
        if ((spins & 511U) == 511U) sched_yield();
#if defined(__x86_64__) || defined(__i386__)
        else __asm__ __volatile__("pause");
#endif
    }
    return done != HYPERLU_EMPTY;
}

void hyperlu_factorize_complex_dyn_worker(HyperLUContext *ctx, HyperluThreadWork *ws)
{
    _uint_t n = ctx->n;
    const _double_t *ax = ctx->par_ax;
    double pivot_tol = ctx->par_pivot_tol;
    double perturb_eps = ctx->par_perturb_eps;
    int do_dyn_scale = ctx->par_do_dyn_scale;
    _uint_t *flag, *stack, *xi, *dfs_pos, *u_list;
    _double_t *wr, *wi;
    _uint_t *col_to_step = ctx->col_to_step;
    _uint_t *piv_col = ctx->piv_col;
    HyperluRowFactor *rows = ctx->rows;
    _double_t *diag_inv = ctx->diag_inv;

    if (hyperlu_ws_ensure(ws, n, 1) != HYPERLU_OK)
    {
        complex_dyn_fail(ctx, HYPERLU_ERR_OOM, HYPERLU_EMPTY);
        return;
    }

    ws->flops = 0.0;
    ws->nnz_l = 0;
    ws->nnz_u = 0;
    ws->offdiag_pivots = 0;
    ws->perturbed_pivots = 0;
    ws->status = HYPERLU_OK;

    flag    = ws->flag;
    stack   = ws->stack;
    xi      = ws->xi;
    dfs_pos = ws->dfs_pos;
    wr      = ws->w_real;
    wi      = ws->w_imag;
    u_list  = ws->seen_tag;

    for (;;)
    {
        _uint_t k = __atomic_fetch_add(&ctx->par_next_row, 1, __ATOMIC_RELAXED);
        _uint_t safe_lim, b_start, b_end, r_orig, top, u_cnt = 0, lw = 0, p, q;
        _uint_t mark, mark_dfs, mark_b;
        double rs, fl = 0.0;

        if (k >= n) break;
        if (__atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED) != HYPERLU_OK) break;

        ws->tag_gen += 3;
        if (ws->tag_gen >= (_uint_t)0x70000000U)
        {
            memset(flag, 0, (size_t)n * sizeof(_uint_t));
            ws->tag_gen = 4;
        }
        mark     = ws->tag_gen - 2;
        mark_dfs = mark + 1;
        mark_b   = mark + 2;

        safe_lim = __atomic_load_n(&ctx->par_safe_done, __ATOMIC_ACQUIRE);
        if (safe_lim == HYPERLU_EMPTY) return;
        b_start  = ctx->b_ap[k];
        b_end    = ctx->b_ap[k + 1];
        r_orig   = ctx->row_perm[k];
        rs       = ctx->row_scale ? ctx->row_scale[r_orig] : 1.0;

        if (do_dyn_scale != 0)
        {
            double acc = 0.0;
            for (p = b_start; p < b_end; ++p)
            {
                size_t mp = ctx->b_map[p];
                double v = hyperlu_cabs(ax[2 * mp], ax[2 * mp + 1]);
                if (do_dyn_scale > 0) { if (v > acc) acc = v; }
                else acc += v;
            }
            if (ctx->btf_active && ctx->btf_has_f && ctx->btf_f_ap)
            {
                for (p = ctx->btf_f_ap[k]; p < ctx->btf_f_ap[k + 1]; ++p)
                {
                    size_t mp = ctx->btf_f_map[p];
                    double v = hyperlu_cabs(ax[2 * mp], ax[2 * mp + 1]);
                    if (do_dyn_scale > 0) { if (v > acc) acc = v; }
                    else acc += v;
                }
            }
            if (acc > 1e-300) { double dr = 1.0 / acc; ctx->dyn_rscale[k] = dr; rs *= dr; }
            else ctx->dyn_rscale[k] = 1.0;
        }
        else if (ctx->dyn_rscale) ctx->dyn_rscale[k] = 1.0;

        /* Phase A: scatter B[k], DFS & solve strictly within immutable finalized prefix [0..safe_lim) */
        for (p = b_start; p < b_end; ++p)
        {
            _uint_t orig_c = ctx->b_ai[p];
            size_t mp = ctx->b_map[p];
            double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
            double s = rs * cs;
            double vr = s * ax[2 * mp], vi = s * ax[2 * mp + 1];
            wr[orig_c] = vr;
            wi[orig_c] = vi;
            flag[orig_c] = mark;
        }

        top = n;
        for (p = b_start; p < b_end; ++p)
        {
            _uint_t orig_c = ctx->b_ai[p];
            _uint_t step;
            if (flag[orig_c] == mark_dfs) continue;
            flag[orig_c] = mark_dfs;
            step = __atomic_load_n(&col_to_step[orig_c], __ATOMIC_ACQUIRE);
            if (step < safe_lim)
            {
                _int_t head = 0;
                stack[0] = step;
                dfs_pos[0] = 1;
                while (head >= 0)
                {
                    _uint_t j = stack[head];
                    _uint_t ulen = rows[j].u_len;
                    _uint_t *ui = rows[j].u_idx;
                    _uint_t pp = dfs_pos[head];
                    int pushed = 0;
                    while (pp < ulen)
                    {
                        _uint_t nb_c = ui[pp++];
                        if (flag[nb_c] != mark_dfs)
                        {
                            _uint_t nb_step;
                            if (flag[nb_c] != mark) { wr[nb_c] = 0.0; wi[nb_c] = 0.0; }
                            flag[nb_c] = mark_dfs;
                            nb_step = __atomic_load_n(&col_to_step[nb_c], __ATOMIC_ACQUIRE);
                            if (nb_step < safe_lim)
                            {
                                dfs_pos[head] = pp;
                                head++;
                                stack[head] = nb_step;
                                dfs_pos[head] = 1;
                                pushed = 1;
                                break;
                            }
                            else u_list[u_cnt++] = nb_c;
                        }
                    }
                    if (!pushed) { xi[--top] = j; head--; }
                }
            }
            else u_list[u_cnt++] = orig_c;
        }

        {
            _uint_t l_cnt_a = n - top;
            _uint_t cap_hint = l_cnt_a + 64U;
            int rc = ensure_row_cap_complex(&ws->arena, &rows[k], cap_hint, 0);
            if (rc != HYPERLU_OK)
            {
                complex_dyn_fail(ctx, rc, r_orig);
                return;
            }
        }

        {
            _uint_t *li = rows[k].l_idx;
            _double_t *lv = rows[k].l_val;
            for (q = top; q < n; ++q)
            {
                _uint_t j = xi[q];
                _uint_t pc = piv_col[j];
                double dr, di;
                hyperlu_cmul(wr[pc], wi[pc], diag_inv[2 * j], diag_inv[2 * j + 1], &dr, &di);
                li[lw] = j;
                lv[2 * lw] = dr;
                lv[2 * lw + 1] = di;
                lw++;
                if (dr != 0.0 || di != 0.0)
                {
                    _uint_t ulen = rows[j].u_len;
                    const _uint_t * __restrict ui = rows[j].u_idx;
                    const _double_t * __restrict uv = rows[j].u_val;
                    _uint_t s = 1;
                    for (; s + 3 < ulen; s += 4)
                    {
                        _uint_t c0 = ui[s], c1 = ui[s + 1], c2 = ui[s + 2], c3 = ui[s + 3];
                        double ur0 = uv[2 * s],     ui0 = uv[2 * s + 1];
                        double ur1 = uv[2 * s + 2], ui1 = uv[2 * s + 3];
                        double ur2 = uv[2 * s + 4], ui2 = uv[2 * s + 5];
                        double ur3 = uv[2 * s + 6], ui3 = uv[2 * s + 7];
                        wr[c0] -= (dr * ur0 - di * ui0); wi[c0] -= (dr * ui0 + di * ur0);
                        wr[c1] -= (dr * ur1 - di * ui1); wi[c1] -= (dr * ui1 + di * ur1);
                        wr[c2] -= (dr * ur2 - di * ui2); wi[c2] -= (dr * ui2 + di * ur2);
                        wr[c3] -= (dr * ur3 - di * ui3); wi[c3] -= (dr * ui3 + di * ur3);
                    }
                    for (; s < ulen; ++s)
                    {
                        _uint_t col = ui[s];
                        double ur = uv[2 * s], ui_v = uv[2 * s + 1];
                        wr[col] -= (dr * ur - di * ui_v);
                        wi[col] -= (dr * ui_v + di * ur);
                    }
                    fl += 8.0 * (double)(ulen - 1) + 6.0;
                }
            }
        }

        /* Phase B reads and publishes pivots in strict row order. */
        if (!complex_dyn_wait(ctx, k)) return;

        {
            _uint_t top_b = n;
            _uint_t nw = 0;
            for (q = 0; q < u_cnt; ++q)
            {
                _uint_t orig_c = u_list[q];
                _uint_t step = col_to_step[orig_c];
                if (step < k && flag[orig_c] != mark_b)
                {
                    _int_t head = 0;
                    flag[orig_c] = mark_b;
                    stack[0] = step;
                    dfs_pos[0] = 1;
                    while (head >= 0)
                    {
                        _uint_t j = stack[head];
                        _uint_t ulen = rows[j].u_len;
                        _uint_t *ui = rows[j].u_idx;
                        _uint_t pp = dfs_pos[head];
                        int pushed = 0;
                        while (pp < ulen)
                        {
                            _uint_t nb_c = ui[pp++];
                            if (flag[nb_c] != mark_b)
                            {
                                _uint_t old_f = flag[nb_c];
                                _uint_t nb_step;
                                flag[nb_c] = mark_b;
                                /* A newly reached pivot may still hold data from this worker's previous row. */
                                if (old_f != mark_dfs && old_f != mark)
                                {
                                    wr[nb_c] = 0.0;
                                    wi[nb_c] = 0.0;
                                }
                                nb_step = col_to_step[nb_c];
                                if (nb_step < k)
                                {
                                    if (nb_step >= safe_lim)
                                    {
                                        dfs_pos[head] = pp;
                                        head++;
                                        stack[head] = nb_step;
                                        dfs_pos[head] = 1;
                                        pushed = 1;
                                        break;
                                    }
                                }
                                else if (old_f != mark_dfs)
                                {
                                    u_list[u_cnt++] = nb_c;
                                }
                            }
                        }
                        if (!pushed) { xi[--top_b] = j; head--; }
                    }
                }
            }
            for (q = 0; q < u_cnt; ++q)
            {
                _uint_t c = u_list[q];
                if (col_to_step[c] == HYPERLU_EMPTY) u_list[nw++] = c;
            }
            u_cnt = nw;

            if (top_b < n)
            {
                _uint_t l_cnt_b = n - top_b;
                if (lw + l_cnt_b > rows[k].l_cap)
                {
                    _uint_t *old_li = rows[k].l_idx;
                    _double_t *old_lv = rows[k].l_val;
                    int rc = ensure_row_cap_complex(&ws->arena, &rows[k], lw + l_cnt_b, 0);
                    if (rc != HYPERLU_OK)
                    {
                        complex_dyn_fail(ctx, rc, r_orig);
                        return;
                    }
                    if (lw > 0)
                    {
                        memcpy(rows[k].l_idx, old_li, (size_t)lw * sizeof(_uint_t));
                        memcpy(rows[k].l_val, old_lv, (size_t)lw * 2 * sizeof(_double_t));
                    }
                }
                {
                    _uint_t *li = rows[k].l_idx;
                    _double_t *lv = rows[k].l_val;
                    for (q = top_b; q < n; ++q)
                    {
                        _uint_t j = xi[q];
                        _uint_t pc = piv_col[j];
                        double dr, di;
                        hyperlu_cmul(wr[pc], wi[pc], diag_inv[2 * j], diag_inv[2 * j + 1], &dr, &di);
                        li[lw] = j;
                        lv[2 * lw] = dr;
                        lv[2 * lw + 1] = di;
                        lw++;
                        if (dr != 0.0 || di != 0.0)
                        {
                            _uint_t ulen = rows[j].u_len;
                            const _uint_t * __restrict ui = rows[j].u_idx;
                            const _double_t * __restrict uv = rows[j].u_val;
                            for (_uint_t s = 1; s < ulen; ++s)
                            {
                                _uint_t col = ui[s];
                                double ur = uv[2 * s], ui_v = uv[2 * s + 1];
                                wr[col] -= (dr * ur - di * ui_v);
                                wi[col] -= (dr * ui_v + di * ur);
                            }
                            fl += 8.0 * (double)(ulen - 1) + 6.0;
                        }
                    }
                }
            }
            rows[k].l_len = lw;
            ws->flops += fl;
            ws->nnz_l += lw;
        }

        {
            int rc = ensure_row_cap_complex(&ws->arena, &rows[k], 0, (u_cnt > 0) ? u_cnt : 1);
            if (rc != HYPERLU_OK)
            {
                complex_dyn_fail(ctx, rc, r_orig);
                return;
            }
        }

        {
            _uint_t piv_idx_in_u = HYPERLU_EMPTY, chosen_c = HYPERLU_EMPTY;
            double max_abs = 0.0, pref_abs = 0.0, pr, pi, pabs;
            _uint_t max_pos = HYPERLU_EMPTY, pref_pos = HYPERLU_EMPTY;
            _uint_t pref_c = ctx->col_perm_init[k];

            for (q = 0; q < u_cnt; ++q)
            {
                _uint_t c = u_list[q];
                double av = complex_abs_candidate(wr[c], wi[c], c == pref_c ? 0.0 : max_abs);
                if (c == pref_c) { pref_pos = q; pref_abs = av; }
                if (av > max_abs) { max_abs = av; max_pos = q; }
            }

            if (pref_pos != HYPERLU_EMPTY && pref_abs >= pivot_tol * max_abs && pref_abs > 0.0)
                piv_idx_in_u = pref_pos;
            else if (max_pos != HYPERLU_EMPTY && max_abs > 0.0)
            {
                piv_idx_in_u = max_pos;
                if (u_list[max_pos] != pref_c) ws->offdiag_pivots++;
            }
            else if (pref_pos != HYPERLU_EMPTY) piv_idx_in_u = pref_pos;
            else if (u_cnt > 0) piv_idx_in_u = 0;
            else if (perturb_eps > 0.0)
            {
                chosen_c = (col_to_step[pref_c] == HYPERLU_EMPTY) ? pref_c : HYPERLU_EMPTY;
                if (chosen_c == HYPERLU_EMPTY)
                {
                    for (q = 0; q < n; ++q)
                        if (col_to_step[ctx->col_perm_init[q]] == HYPERLU_EMPTY) { chosen_c = ctx->col_perm_init[q]; break; }
                }
                pr = perturb_eps; pi = 0.0;
                ws->perturbed_pivots++;
                piv_col[k] = chosen_c;
                rows[k].u_idx[0] = k;
                rows[k].u_val[0] = pr;
                rows[k].u_val[1] = pi;
                rows[k].u_len = 1;
                hyperlu_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
                ws->nnz_u += 1;
                __atomic_store_n(&col_to_step[chosen_c], k, __ATOMIC_RELEASE);
                complex_dyn_publish(ctx, k);
                continue;
            }
            else
            {
                complex_dyn_fail(ctx, HYPERLU_ERR_NUM_SINGULAR, r_orig);
                return;
            }

            chosen_c = u_list[piv_idx_in_u];
            pr = wr[chosen_c]; pi = wi[chosen_c];
            pabs = hyperlu_cabs(pr, pi);
            if (pabs == 0.0 || (perturb_eps > 0.0 && pabs < perturb_eps))
            {
                if (perturb_eps > 0.0)
                {
                    if (pabs > 0.0) { double sc = perturb_eps / pabs; pr *= sc; pi *= sc; }
                    else { pr = perturb_eps; pi = 0.0; }
                    ws->perturbed_pivots++;
                }
                else
                {
                    complex_dyn_fail(ctx, HYPERLU_ERR_NUM_SINGULAR, r_orig);
                    return;
                }
            }

            rows[k].u_idx[0] = k;
            rows[k].u_val[0] = pr;
            rows[k].u_val[1] = pi;
            hyperlu_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);

            {
                _uint_t *ui = rows[k].u_idx;
                _double_t *uv = rows[k].u_val;
                _uint_t uw = 1;
                for (q = 0; q < u_cnt; ++q)
                {
                    if (q == piv_idx_in_u) continue;
                    _uint_t c = u_list[q];
                    ui[uw] = c;
                    uv[2 * uw]     = wr[c];
                    uv[2 * uw + 1] = wi[c];
                    uw++;
                }
                rows[k].u_len = uw;
                ws->nnz_u += uw;
            }
            piv_col[k] = chosen_c;
            __atomic_store_n(&col_to_step[chosen_c], k, __ATOMIC_RELEASE);
            complex_dyn_publish(ctx, k);
        }
    }
}

int hyperlu_factorize_complex_parallel_dyn(HyperLUContext *ctx, const _double_t *ax, int threads)
{
    _uint_t n = ctx->n, k;
    int t, ret;
    double tot_fl = 0.0;
    size_t tot_off = 0, tot_pert = 0, tot_mem = 0;

    if (ctx->cfg[1] < 0.0) ctx->par_pivot_tol = 0.0;
    else if (ctx->cfg[1] > 1.0) ctx->par_pivot_tol = 1.0;
    else ctx->par_pivot_tol = ctx->cfg[1];
    ctx->par_perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    ctx->par_do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);

    hyperlu_reset_factors(ctx);
    for (k = 0; k < n; ++k)
    {
        ctx->col_to_step[k] = HYPERLU_EMPTY;
        ctx->piv_col[k] = HYPERLU_EMPTY;
    }

    ctx->par_ax = ax;
    ctx->par_safe_done = 0;
    ctx->par_dyn_waiters = 0;
    ctx->par_mode = 1;
    ctx->active_threads = threads;

    ret = hyperlu_parallel_dispatch(ctx, HYPERLU_JOB_FACTOR_COMPLEX_DYN);
    ctx->par_mode = 0;
    if (ret != HYPERLU_OK)
    {
        ctx->stat[18] = (double)ctx->par_singular_row;
        return ret;
    }

    for (t = 0; t < threads; ++t)
    {
        tot_fl   += ctx->workers[t].flops;
        tot_off  += ctx->workers[t].offdiag_pivots;
        tot_pert += ctx->workers[t].perturbed_pivots;
        tot_mem  += ctx->workers[t].arena.total_bytes;
    }

    ret = hyperlu_flatten_factors(ctx);
    if (ret != HYPERLU_OK) return ret;
    ret = hyperlu_build_refactor_deps(ctx);
    if (ret != HYPERLU_OK) return ret;

    ctx->total_factor_flops = tot_fl;
    ctx->solve_flops = 8.0 * (double)(ctx->nnz_l + ctx->nnz_u - n) + 6.0 * (double)n;
    ctx->factor_mem_bytes = tot_mem;
    ctx->stat[8]  = (double)(ctx->nnz_l + ctx->nnz_u - n);
    ctx->stat[9]  = (double)ctx->nnz_l;
    ctx->stat[10] = (double)ctx->nnz_u;
    ctx->stat[11] = (double)tot_off;
    ctx->stat[13] = (double)tot_pert;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 0.0;
    return HYPERLU_OK;
}

/* Register-tiled split-complex AVX-512F / AVX2+FMA supernode panel update (ZERO shuffles!):
 *   tr[0..m-1] -= sum_b (lr[b]*ur[b] - li[b]*ui[b])
 *   ti[0..m-1] -= sum_b (lr[b]*ui[b] + li[b]*ur[b]) */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
static int cplx_use_avx512f(void)
{
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    v = __builtin_cpu_supports("avx512f") ? 1 : 0;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
}

__attribute__((target("avx512f,fma")))
static void sn_apply_panel_complex_avx512(
    double * __restrict tmp_r,
    double * __restrict tmp_i,
    const double * __restrict up_r,
    const double * __restrict up_i,
    _uint_t stride,
    _uint_t m,
    const _uint_t * __restrict rows_b,
    const double * __restrict lr_b,
    const double * __restrict li_b,
    _uint_t nb)
{
    _uint_t q = 0, b;
    /* 32 complex doubles (8 ZMM accumulators: 4 re + 4 im) per inner step */
    for (; q + 31 < m; q += 32)
    {
        __m512d r0 = _mm512_loadu_pd(tmp_r + q),      i0 = _mm512_loadu_pd(tmp_i + q);
        __m512d r1 = _mm512_loadu_pd(tmp_r + q + 8),  i1 = _mm512_loadu_pd(tmp_i + q + 8);
        __m512d r2 = _mm512_loadu_pd(tmp_r + q + 16), i2 = _mm512_loadu_pd(tmp_i + q + 16);
        __m512d r3 = _mm512_loadu_pd(tmp_r + q + 24), i3 = _mm512_loadu_pd(tmp_i + q + 24);
        for (b = 0; b < nb; ++b)
        {
            __m512d lr = _mm512_set1_pd(lr_b[b]);
            __m512d li = _mm512_set1_pd(li_b[b]);
            const double *ur = up_r + (size_t)rows_b[b] * stride + q;
            const double *ui = up_i + (size_t)rows_b[b] * stride + q;
            __m512d ur0 = _mm512_loadu_pd(ur),      ui0 = _mm512_loadu_pd(ui);
            __m512d ur1 = _mm512_loadu_pd(ur + 8),  ui1 = _mm512_loadu_pd(ui + 8);
            __m512d ur2 = _mm512_loadu_pd(ur + 16), ui2 = _mm512_loadu_pd(ui + 16);
            __m512d ur3 = _mm512_loadu_pd(ur + 24), ui3 = _mm512_loadu_pd(ui + 24);
            r0 = _mm512_fnmadd_pd(lr, ur0, r0); r0 = _mm512_fmadd_pd (li, ui0, r0);
            i0 = _mm512_fnmadd_pd(lr, ui0, i0); i0 = _mm512_fnmadd_pd(li, ur0, i0);
            r1 = _mm512_fnmadd_pd(lr, ur1, r1); r1 = _mm512_fmadd_pd (li, ui1, r1);
            i1 = _mm512_fnmadd_pd(lr, ui1, i1); i1 = _mm512_fnmadd_pd(li, ur1, i1);
            r2 = _mm512_fnmadd_pd(lr, ur2, r2); r2 = _mm512_fmadd_pd (li, ui2, r2);
            i2 = _mm512_fnmadd_pd(lr, ui2, i2); i2 = _mm512_fnmadd_pd(li, ur2, i2);
            r3 = _mm512_fnmadd_pd(lr, ur3, r3); r3 = _mm512_fmadd_pd (li, ui3, r3);
            i3 = _mm512_fnmadd_pd(lr, ui3, i3); i3 = _mm512_fnmadd_pd(li, ur3, i3);
        }
        _mm512_storeu_pd(tmp_r + q,      r0); _mm512_storeu_pd(tmp_i + q,      i0);
        _mm512_storeu_pd(tmp_r + q + 8,  r1); _mm512_storeu_pd(tmp_i + q + 8,  i1);
        _mm512_storeu_pd(tmp_r + q + 16, r2); _mm512_storeu_pd(tmp_i + q + 16, i2);
        _mm512_storeu_pd(tmp_r + q + 24, r3); _mm512_storeu_pd(tmp_i + q + 24, i3);
    }
    for (; q + 15 < m; q += 16)
    {
        __m512d r0 = _mm512_loadu_pd(tmp_r + q),     i0 = _mm512_loadu_pd(tmp_i + q);
        __m512d r1 = _mm512_loadu_pd(tmp_r + q + 8), i1 = _mm512_loadu_pd(tmp_i + q + 8);
        for (b = 0; b < nb; ++b)
        {
            __m512d lr = _mm512_set1_pd(lr_b[b]);
            __m512d li = _mm512_set1_pd(li_b[b]);
            const double *ur = up_r + (size_t)rows_b[b] * stride + q;
            const double *ui = up_i + (size_t)rows_b[b] * stride + q;
            __m512d ur0 = _mm512_loadu_pd(ur),     ui0 = _mm512_loadu_pd(ui);
            __m512d ur1 = _mm512_loadu_pd(ur + 8), ui1 = _mm512_loadu_pd(ui + 8);
            r0 = _mm512_fnmadd_pd(lr, ur0, r0); r0 = _mm512_fmadd_pd (li, ui0, r0);
            i0 = _mm512_fnmadd_pd(lr, ui0, i0); i0 = _mm512_fnmadd_pd(li, ur0, i0);
            r1 = _mm512_fnmadd_pd(lr, ur1, r1); r1 = _mm512_fmadd_pd (li, ui1, r1);
            i1 = _mm512_fnmadd_pd(lr, ui1, i1); i1 = _mm512_fnmadd_pd(li, ur1, i1);
        }
        _mm512_storeu_pd(tmp_r + q,     r0); _mm512_storeu_pd(tmp_i + q,     i0);
        _mm512_storeu_pd(tmp_r + q + 8, r1); _mm512_storeu_pd(tmp_i + q + 8, i1);
    }
    for (; q + 7 < m; q += 8)
    {
        __m512d r0 = _mm512_loadu_pd(tmp_r + q), i0 = _mm512_loadu_pd(tmp_i + q);
        for (b = 0; b < nb; ++b)
        {
            __m512d lr = _mm512_set1_pd(lr_b[b]);
            __m512d li = _mm512_set1_pd(li_b[b]);
            const double *ur = up_r + (size_t)rows_b[b] * stride + q;
            const double *ui = up_i + (size_t)rows_b[b] * stride + q;
            __m512d ur0 = _mm512_loadu_pd(ur), ui0 = _mm512_loadu_pd(ui);
            r0 = _mm512_fnmadd_pd(lr, ur0, r0); r0 = _mm512_fmadd_pd (li, ui0, r0);
            i0 = _mm512_fnmadd_pd(lr, ui0, i0); i0 = _mm512_fnmadd_pd(li, ur0, i0);
        }
        _mm512_storeu_pd(tmp_r + q, r0); _mm512_storeu_pd(tmp_i + q, i0);
    }
    if (q < m)
    {
        _uint_t rem = m - q;
        __mmask8 mk = (__mmask8)((1U << rem) - 1U);
        __m512d r0 = _mm512_maskz_loadu_pd(mk, tmp_r + q);
        __m512d i0 = _mm512_maskz_loadu_pd(mk, tmp_i + q);
        for (b = 0; b < nb; ++b)
        {
            __m512d lr = _mm512_set1_pd(lr_b[b]);
            __m512d li = _mm512_set1_pd(li_b[b]);
            const double *ur = up_r + (size_t)rows_b[b] * stride + q;
            const double *ui = up_i + (size_t)rows_b[b] * stride + q;
            __m512d ur0 = _mm512_maskz_loadu_pd(mk, ur), ui0 = _mm512_maskz_loadu_pd(mk, ui);
            r0 = _mm512_fnmadd_pd(lr, ur0, r0); r0 = _mm512_fmadd_pd (li, ui0, r0);
            i0 = _mm512_fnmadd_pd(lr, ui0, i0); i0 = _mm512_fnmadd_pd(li, ur0, i0);
        }
        _mm512_mask_storeu_pd(tmp_r + q, mk, r0);
        _mm512_mask_storeu_pd(tmp_i + q, mk, i0);
    }
}
#endif

static inline void sn_apply_panel_complex(
    double * __restrict tmp_r,
    double * __restrict tmp_i,
    const double * __restrict up_r,
    const double * __restrict up_i,
    _uint_t stride,
    _uint_t m,
    const _uint_t * __restrict rows_b,
    const double * __restrict lr_b,
    const double * __restrict li_b,
    _uint_t nb)
{
    _uint_t q = 0, b;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
    if (cplx_use_avx512f() && m >= 16U)
    {
        sn_apply_panel_complex_avx512(tmp_r, tmp_i, up_r, up_i, stride, m, rows_b, lr_b, li_b, nb);
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    /* 16 complex doubles (8 YMM accumulators: 4 re + 4 im) across 2 rows per inner step */
    for (; q + 15 < m; q += 16)
    {
        __m256d r0 = _mm256_load_pd(tmp_r + q),      i0 = _mm256_load_pd(tmp_i + q);
        __m256d r1 = _mm256_load_pd(tmp_r + q + 4),  i1 = _mm256_load_pd(tmp_i + q + 4);
        __m256d r2 = _mm256_load_pd(tmp_r + q + 8),  i2 = _mm256_load_pd(tmp_i + q + 8);
        __m256d r3 = _mm256_load_pd(tmp_r + q + 12), i3 = _mm256_load_pd(tmp_i + q + 12);
        for (b = 0; b < nb; ++b)
        {
            __m256d lr = _mm256_set1_pd(lr_b[b]);
            __m256d li = _mm256_set1_pd(li_b[b]);
            const double *ur = up_r + (size_t)rows_b[b] * stride + q;
            const double *ui = up_i + (size_t)rows_b[b] * stride + q;
            __m256d ur0 = _mm256_load_pd(ur),      ui0 = _mm256_load_pd(ui);
            __m256d ur1 = _mm256_load_pd(ur + 4),  ui1 = _mm256_load_pd(ui + 4);
            __m256d ur2 = _mm256_load_pd(ur + 8),  ui2 = _mm256_load_pd(ui + 8);
            __m256d ur3 = _mm256_load_pd(ur + 12), ui3 = _mm256_load_pd(ui + 12);
            r0 = _mm256_fnmadd_pd(lr, ur0, r0); r0 = _mm256_fmadd_pd (li, ui0, r0);
            i0 = _mm256_fnmadd_pd(lr, ui0, i0); i0 = _mm256_fnmadd_pd(li, ur0, i0);
            r1 = _mm256_fnmadd_pd(lr, ur1, r1); r1 = _mm256_fmadd_pd (li, ui1, r1);
            i1 = _mm256_fnmadd_pd(lr, ui1, i1); i1 = _mm256_fnmadd_pd(li, ur1, i1);
            r2 = _mm256_fnmadd_pd(lr, ur2, r2); r2 = _mm256_fmadd_pd (li, ui2, r2);
            i2 = _mm256_fnmadd_pd(lr, ui2, i2); i2 = _mm256_fnmadd_pd(li, ur2, i2);
            r3 = _mm256_fnmadd_pd(lr, ur3, r3); r3 = _mm256_fmadd_pd (li, ui3, r3);
            i3 = _mm256_fnmadd_pd(lr, ui3, i3); i3 = _mm256_fnmadd_pd(li, ur3, i3);
        }
        _mm256_store_pd(tmp_r + q,      r0); _mm256_store_pd(tmp_i + q,      i0);
        _mm256_store_pd(tmp_r + q + 4,  r1); _mm256_store_pd(tmp_i + q + 4,  i1);
        _mm256_store_pd(tmp_r + q + 8,  r2); _mm256_store_pd(tmp_i + q + 8,  i2);
        _mm256_store_pd(tmp_r + q + 12, r3); _mm256_store_pd(tmp_i + q + 12, i3);
    }
    for (; q + 3 < stride; q += 4)
    {
        __m256d r0 = _mm256_load_pd(tmp_r + q), i0 = _mm256_load_pd(tmp_i + q);
        for (b = 0; b < nb; ++b)
        {
            __m256d lr = _mm256_set1_pd(lr_b[b]);
            __m256d li = _mm256_set1_pd(li_b[b]);
            const double *ur = up_r + (size_t)rows_b[b] * stride + q;
            const double *ui = up_i + (size_t)rows_b[b] * stride + q;
            __m256d ur0 = _mm256_load_pd(ur), ui0 = _mm256_load_pd(ui);
            r0 = _mm256_fnmadd_pd(lr, ur0, r0); r0 = _mm256_fmadd_pd (li, ui0, r0);
            i0 = _mm256_fnmadd_pd(lr, ui0, i0); i0 = _mm256_fnmadd_pd(li, ur0, i0);
        }
        _mm256_store_pd(tmp_r + q, r0); _mm256_store_pd(tmp_i + q, i0);
    }
#elif defined(__SSE2__)
    /* 8 complex doubles (8 XMM accumulators: 4 re + 4 im), zero shuffles, no FMA/AVX2 required! */
    for (; q + 7 < m; q += 8)
    {
        __m128d r0 = _mm_load_pd(tmp_r + q),     i0 = _mm_load_pd(tmp_i + q);
        __m128d r1 = _mm_load_pd(tmp_r + q + 2), i1 = _mm_load_pd(tmp_i + q + 2);
        __m128d r2 = _mm_load_pd(tmp_r + q + 4), i2 = _mm_load_pd(tmp_i + q + 4);
        __m128d r3 = _mm_load_pd(tmp_r + q + 6), i3 = _mm_load_pd(tmp_i + q + 6);
        for (b = 0; b < nb; ++b)
        {
            __m128d lr = _mm_set1_pd(lr_b[b]);
            __m128d li = _mm_set1_pd(li_b[b]);
            const double *ur = up_r + (size_t)rows_b[b] * stride + q;
            const double *ui = up_i + (size_t)rows_b[b] * stride + q;
            __m128d ur0 = _mm_load_pd(ur),     ui0 = _mm_load_pd(ui);
            __m128d ur1 = _mm_load_pd(ur + 2), ui1 = _mm_load_pd(ui + 2);
            __m128d ur2 = _mm_load_pd(ur + 4), ui2 = _mm_load_pd(ui + 4);
            __m128d ur3 = _mm_load_pd(ur + 6), ui3 = _mm_load_pd(ui + 6);
            r0 = _mm_add_pd(_mm_sub_pd(r0, _mm_mul_pd(lr, ur0)), _mm_mul_pd(li, ui0));
            i0 = _mm_sub_pd(_mm_sub_pd(i0, _mm_mul_pd(lr, ui0)), _mm_mul_pd(li, ur0));
            r1 = _mm_add_pd(_mm_sub_pd(r1, _mm_mul_pd(lr, ur1)), _mm_mul_pd(li, ui1));
            i1 = _mm_sub_pd(_mm_sub_pd(i1, _mm_mul_pd(lr, ui1)), _mm_mul_pd(li, ur1));
            r2 = _mm_add_pd(_mm_sub_pd(r2, _mm_mul_pd(lr, ur2)), _mm_mul_pd(li, ui2));
            i2 = _mm_sub_pd(_mm_sub_pd(i2, _mm_mul_pd(lr, ui2)), _mm_mul_pd(li, ur2));
            r3 = _mm_add_pd(_mm_sub_pd(r3, _mm_mul_pd(lr, ur3)), _mm_mul_pd(li, ui3));
            i3 = _mm_sub_pd(_mm_sub_pd(i3, _mm_mul_pd(lr, ui3)), _mm_mul_pd(li, ur3));
        }
        _mm_store_pd(tmp_r + q,     r0); _mm_store_pd(tmp_i + q,     i0);
        _mm_store_pd(tmp_r + q + 2, r1); _mm_store_pd(tmp_i + q + 2, i1);
        _mm_store_pd(tmp_r + q + 4, r2); _mm_store_pd(tmp_i + q + 4, i2);
        _mm_store_pd(tmp_r + q + 6, r3); _mm_store_pd(tmp_i + q + 6, i3);
    }
    for (; q + 1 < stride; q += 2)
    {
        __m128d r0 = _mm_load_pd(tmp_r + q), i0 = _mm_load_pd(tmp_i + q);
        for (b = 0; b < nb; ++b)
        {
            __m128d lr = _mm_set1_pd(lr_b[b]);
            __m128d li = _mm_set1_pd(li_b[b]);
            const double *ur = up_r + (size_t)rows_b[b] * stride + q;
            const double *ui = up_i + (size_t)rows_b[b] * stride + q;
            __m128d ur0 = _mm_load_pd(ur), ui0 = _mm_load_pd(ui);
            r0 = _mm_add_pd(_mm_sub_pd(r0, _mm_mul_pd(lr, ur0)), _mm_mul_pd(li, ui0));
            i0 = _mm_sub_pd(_mm_sub_pd(i0, _mm_mul_pd(lr, ui0)), _mm_mul_pd(li, ur0));
        }
        _mm_store_pd(tmp_r + q, r0); _mm_store_pd(tmp_i + q, i0);
    }
#else
    for (; q < m; ++q)
    {
        double tr = tmp_r[q], ti = tmp_i[q];
        for (b = 0; b < nb; ++b)
        {
            size_t off = (size_t)rows_b[b] * stride + q;
            double lr = lr_b[b], li = li_b[b];
            double ur = up_r[off], ui = up_i[off];
            tr -= (lr * ur - li * ui);
            ti -= (lr * ui + li * ur);
        }
        tmp_r[q] = tr;
        tmp_i[q] = ti;
    }
#endif
}

int hyperlu_refactorize_complex_row(
    HyperLUContext *ctx,
    HyperluThreadWork *ws,
    const _double_t *ax,
    _uint_t k)
{
    _double_t * __restrict wr = ws->w_real;
    _double_t * __restrict wi = ws->w_imag;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    _double_t * __restrict u_ax = ctx->lu_u_ax;
    _double_t * __restrict diag_inv = ctx->diag_inv;
    const _uint_t * __restrict col_to_step = ctx->col_to_step;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict b_ai = ctx->b_ai;
    const _uint_t * __restrict b_map = ctx->b_map;
    const _int_t  * __restrict row_to_sn = ctx->row_to_sn;
    const HyperluSupernode *sns = ctx->sns;
    _uint_t ls = l_ap[k], le = l_ap[k + 1];
    _uint_t us = u_ap[k], ue = u_ap[k + 1];
    _uint_t p, q;
    _uint_t r_orig = ctx->row_perm[k];
    double rs = ctx->row_scale ? ctx->row_scale[r_orig] : 1.0;
    double perturb_eps = ctx->par_perturb_eps;
    int do_dyn_scale = ctx->par_do_dyn_scale;
    int is_parallel = ctx->par_need_wait;
    double fl = 0.0, pr, pi, pabs;
    _int_t my_sid = row_to_sn ? row_to_sn[k] : -1;

    /* Singleton fast path */
    if (ls == le && ue == us + 1 && do_dyn_scale == 0 && b_ap[k + 1] == b_ap[k] + 1)
    {
        _uint_t bp = b_ap[k];
        _uint_t orig_c = b_ai[bp];
        size_t mp = b_map[bp];
        double s = rs * (ctx->col_scale ? ctx->col_scale[orig_c] : 1.0);
        pr = s * ax[2 * mp];
        pi = s * ax[2 * mp + 1];
        if (ctx->dyn_rscale) ctx->dyn_rscale[k] = 1.0;
        pabs = hyperlu_cabs(pr, pi);
        if (pabs == 0.0 || (perturb_eps > 0.0 && pabs < perturb_eps))
        {
            if (perturb_eps > 0.0)
            {
                if (pabs > 0.0) { double sc = perturb_eps / pabs; pr *= sc; pi *= sc; }
                else { pr = perturb_eps; pi = 0.0; }
                ws->perturbed_pivots++;
            }
            else { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_NUM_SINGULAR; return HYPERLU_ERR_NUM_SINGULAR; }
        }
        if (hyperlu_is_bad_double(pr) || hyperlu_is_bad_double(pi))
        { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_ABNORMAL_VAL; return HYPERLU_ERR_ABNORMAL_VAL; }
        u_ax[2 * us] = pr; u_ax[2 * us + 1] = pi;
        hyperlu_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
        return HYPERLU_OK;
    }

    if (do_dyn_scale != 0)
    {
        double acc = 0.0;
        for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
        {
            size_t mp = b_map[p];
            double v = hyperlu_cabs(ax[2 * mp], ax[2 * mp + 1]);
            if (do_dyn_scale > 0) { if (v > acc) acc = v; }
            else acc += v;
        }
        if (ctx->btf_active && ctx->btf_has_f && ctx->btf_f_ap)
        {
            for (p = ctx->btf_f_ap[k]; p < ctx->btf_f_ap[k + 1]; ++p)
            {
                size_t mp = ctx->btf_f_map[p];
                double v = hyperlu_cabs(ax[2 * mp], ax[2 * mp + 1]);
                if (do_dyn_scale > 0) { if (v > acc) acc = v; }
                else acc += v;
            }
        }
        if (acc > 1e-300) { double dr = 1.0 / acc; ctx->dyn_rscale[k] = dr; rs *= dr; }
        else ctx->dyn_rscale[k] = 1.0;
    }
    else if (ctx->dyn_rscale) ctx->dyn_rscale[k] = 1.0;

    for (p = ls; p < le; ++p) { _uint_t idx = l_ai[p]; wr[idx] = 0.0; wi[idx] = 0.0; }
    for (p = us; p < ue; ++p) { _uint_t idx = u_ai[p]; wr[idx] = 0.0; wi[idx] = 0.0; }

    for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
    {
        _uint_t orig_c = b_ai[p];
        _uint_t sc = col_to_step[orig_c];
        size_t mp = b_map[p];
        double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
        double s = rs * cs;
        wr[sc] = s * ax[2 * mp];
        wi[sc] = s * ax[2 * mp + 1];
    }

    {
        int check_stab = (ctx->par_check_piv_stab && perturb_eps <= 0.0);
        p = ls;
        while (p < le)
        {
            _uint_t j = l_ai[p];
            _int_t sid = row_to_sn ? row_to_sn[j] : -1;

            if (sid >= 0 && sns != NULL)
            {
                const HyperluSupernode *sn = &sns[sid];
                _uint_t s0 = sn->start, bs = sn->size, m = sn->col_cnt;
                _uint_t tri_stride = sn->tri_stride, stride = sn->stride;
                size_t tri_plane = (size_t)bs * (size_t)tri_stride;
                size_t u_plane = (size_t)bs * (size_t)stride;
                const double * __restrict tri_r = sn->tri;
                const double * __restrict tri_i = sn->tri + tri_plane;
                _uint_t * __restrict rows_b = ws->sn_rows_buf;
                double * __restrict lr_b = ws->sn_lval_buf;
                double * __restrict li_b = ws->sn_lval_buf + ws->sn_buf_cap;
                _uint_t nb = 0;

                while (p < le && row_to_sn[l_ai[p]] == sid)
                {
                    _uint_t jj = l_ai[p];
                    _uint_t rj = jj - s0;
                    double dr, di;
                    if (is_parallel)
                    {
                        _uint_t dgen = ctx->par_done_gen;
                        int spins = 0;
                        while (__atomic_load_n(&ctx->par_row_done[jj], __ATOMIC_ACQUIRE) != dgen)
                        {
                            {
                                int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                                if (err_rc) return err_rc;
                            }
                            if (++spins < 512)
                            {
#if defined(__x86_64__) || defined(_M_X64)
                                __asm__ __volatile__("pause");
#endif
                            }
                            else { sched_yield(); spins = 0; }
                        }
                    }
                    hyperlu_cmul(wr[jj], wi[jj], diag_inv[2 * jj], diag_inv[2 * jj + 1], &dr, &di);
                    if (check_stab && hyperlu_cabs2(dr, di) > 1e8)
                    { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_NUM_SINGULAR; return HYPERLU_ERR_NUM_SINGULAR; }
                    l_ax[2 * p] = dr;
                    l_ax[2 * p + 1] = di;
                    if (dr != 0.0 || di != 0.0)
                    {
                        const double * __restrict tr_r = tri_r + (size_t)rj * tri_stride;
                        const double * __restrict tr_i = tri_i + (size_t)rj * tri_stride;
                        _uint_t c = rj + 1;
#if defined(__AVX2__) && defined(__FMA__)
                        {
                            _uint_t c_al = (c + 3U) & ~3U;
                            __m256d lrv = _mm256_set1_pd(dr), liv = _mm256_set1_pd(di);
                            if (c_al > bs) c_al = bs;
                            for (; c < c_al; ++c)
                            {
                                double ur = tr_r[c], ui = tr_i[c];
                                wr[s0 + c] -= (dr * ur - di * ui);
                                wi[s0 + c] -= (dr * ui + di * ur);
                            }
                            for (; c + 3 < bs; c += 4)
                            {
                                __m256d wvr = _mm256_loadu_pd(wr + s0 + c);
                                __m256d wvi = _mm256_loadu_pd(wi + s0 + c);
                                __m256d urv = _mm256_load_pd(tr_r + c);
                                __m256d uiv = _mm256_load_pd(tr_i + c);
                                wvr = _mm256_fnmadd_pd(lrv, urv, wvr); wvr = _mm256_fmadd_pd (liv, uiv, wvr);
                                wvi = _mm256_fnmadd_pd(lrv, uiv, wvi); wvi = _mm256_fnmadd_pd(liv, urv, wvi);
                                _mm256_storeu_pd(wr + s0 + c, wvr);
                                _mm256_storeu_pd(wi + s0 + c, wvi);
                            }
                        }
#endif
                        for (; c < bs; ++c)
                        {
                            double ur = tr_r[c], ui = tr_i[c];
                            wr[s0 + c] -= (dr * ur - di * ui);
                            wi[s0 + c] -= (dr * ui + di * ur);
                        }
                        fl += 8.0 * (double)(bs - rj - 1) + 6.0;
                        rows_b[nb] = rj;
                        lr_b[nb] = dr;
                        li_b[nb] = di;
                        nb++;
                    }
                    p++;
                }

                if (nb > 0 && m > 0)
                {
                    const _uint_t * __restrict cols = sn->cols;
                    const double * __restrict up_r = sn->u_panel;
                    const double * __restrict up_i = sn->u_panel + u_plane;
                    if (nb == 1)
                    {
                        const double * __restrict u0r = up_r + (size_t)rows_b[0] * stride;
                        const double * __restrict u0i = up_i + (size_t)rows_b[0] * stride;
                        double l0r = lr_b[0], l0i = li_b[0];
                        for (q = 0; q < m; ++q)
                        {
                            _uint_t cq = cols[q];
                            double ur = u0r[q], ui = u0i[q];
                            wr[cq] -= (l0r * ur - l0i * ui);
                            wi[cq] -= (l0r * ui + l0i * ur);
                        }
                    }
                    else
                    {
                        double * __restrict tmp_r = ws->sn_tmp;
                        double * __restrict tmp_i = ws->sn_tmp + stride;
                        for (q = 0; q < m; ++q) { _uint_t cq = cols[q]; tmp_r[q] = wr[cq]; tmp_i[q] = wi[cq]; }
                        for (; q < stride; ++q) { tmp_r[q] = 0.0; tmp_i[q] = 0.0; }
                        sn_apply_panel_complex(tmp_r, tmp_i, up_r, up_i, stride, m, rows_b, lr_b, li_b, nb);
                        for (q = 0; q < m; ++q) { _uint_t cq = cols[q]; wr[cq] = tmp_r[q]; wi[cq] = tmp_i[q]; }
                    }
                    fl += 8.0 * (double)nb * (double)m;
                }
            }
            else
            {
                double dr, di;
                if (is_parallel)
                {
                    _uint_t dgen = ctx->par_done_gen;
                    int spins = 0;
                    while (__atomic_load_n(&ctx->par_row_done[j], __ATOMIC_ACQUIRE) != dgen)
                    {
                        {
                            int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                            if (err_rc) return err_rc;
                        }
                        if (++spins < 512)
                        {
#if defined(__x86_64__) || defined(_M_X64)
                            __asm__ __volatile__("pause");
#endif
                        }
                        else { sched_yield(); spins = 0; }
                    }
                }
                hyperlu_cmul(wr[j], wi[j], diag_inv[2 * j], diag_inv[2 * j + 1], &dr, &di);
                if (check_stab && hyperlu_cabs2(dr, di) > 1e8)
                { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_NUM_SINGULAR; return HYPERLU_ERR_NUM_SINGULAR; }
                l_ax[2 * p] = dr;
                l_ax[2 * p + 1] = di;
                if (dr != 0.0 || di != 0.0)
                {
                    _uint_t ujs = u_ap[j] + 1;
                    _uint_t uje = u_ap[j + 1];
                    for (q = ujs; q < uje; ++q)
                    {
                        _uint_t col = u_ai[q];
                        double ur = u_ax[2 * q], ui_v = u_ax[2 * q + 1];
                        wr[col] -= (dr * ur - di * ui_v);
                        wi[col] -= (dr * ui_v + di * ur);
                    }
                    fl += 8.0 * (double)(uje - ujs) + 6.0;
                }
                p++;
            }
        }

        pr = wr[k]; pi = wi[k];
        pabs = hyperlu_cabs(pr, pi);
        {
            double limit = check_stab ? hyperlu_complex_pivot_component_limit(pabs) : 0.0;
            int unstable = 0;

        if (my_sid >= 0 && sns != NULL)
        {
            const HyperluSupernode *sn = &sns[my_sid];
            _uint_t s0 = sn->start, bs = sn->size, m = sn->col_cnt;
            size_t tri_plane = (size_t)bs * (size_t)sn->tri_stride;
            size_t u_plane = (size_t)bs * (size_t)sn->stride;
            _uint_t rk = k - s0, c;
            double * __restrict tr_r = sn->tri + (size_t)rk * sn->tri_stride;
            double * __restrict tr_i = sn->tri + tri_plane + (size_t)rk * sn->tri_stride;
            double * __restrict up_r = sn->u_panel + (size_t)rk * sn->stride;
            double * __restrict up_i = sn->u_panel + u_plane + (size_t)rk * sn->stride;
            _uint_t tri_len = bs - rk;
            if (check_stab)
            {
                for (c = 1; c < tri_len; ++c)
                {
                    double vr = wr[s0 + rk + c], vi = wi[s0 + rk + c];
                    tr_r[rk + c] = vr; tr_i[rk + c] = vi;
                    unstable |= hyperlu_complex_pivot_too_small(pabs, limit, vr, vi);
                }
                for (q = 0; q < m; ++q)
                {
                    _uint_t cq = sn->cols[q];
                    double vr = wr[cq], vi = wi[cq];
                    up_r[q] = vr; up_i[q] = vi;
                    unstable |= hyperlu_complex_pivot_too_small(pabs, limit, vr, vi);
                }
                if (unstable)
                { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_NUM_SINGULAR; return HYPERLU_ERR_NUM_SINGULAR; }
            }
            else
            {
                for (c = 1; c < tri_len; ++c) { tr_r[rk + c] = wr[s0 + rk + c]; tr_i[rk + c] = wi[s0 + rk + c]; }
                for (q = 0; q < m; ++q) { _uint_t cq = sn->cols[q]; up_r[q] = wr[cq]; up_i[q] = wi[cq]; }
            }
            if (pabs == 0.0 || (perturb_eps > 0.0 && pabs < perturb_eps))
            {
                if (perturb_eps > 0.0)
                {
                    if (pabs > 0.0) { double sc = perturb_eps / pabs; pr *= sc; pi *= sc; }
                    else { pr = perturb_eps; pi = 0.0; }
                    ws->perturbed_pivots++;
                }
                else { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_NUM_SINGULAR; return HYPERLU_ERR_NUM_SINGULAR; }
            }
            if (hyperlu_is_bad_double(pr) || hyperlu_is_bad_double(pi))
            { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_ABNORMAL_VAL; return HYPERLU_ERR_ABNORMAL_VAL; }
            tr_r[rk] = pr; tr_i[rk] = pi;
            u_ax[2 * us] = pr; u_ax[2 * us + 1] = pi;
            hyperlu_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
        }
        else
        {
            if (check_stab)
            {
                for (p = us + 1; p < ue; ++p)
                {
                    _uint_t col = u_ai[p];
                    double vr = wr[col], vi = wi[col];
                    u_ax[2 * p] = vr; u_ax[2 * p + 1] = vi;
                    unstable |= hyperlu_complex_pivot_too_small(pabs, limit, vr, vi);
                }
                if (unstable)
                { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_NUM_SINGULAR; return HYPERLU_ERR_NUM_SINGULAR; }
            }
            else
            {
                for (p = us + 1; p < ue; ++p)
                {
                    _uint_t col = u_ai[p];
                    u_ax[2 * p] = wr[col]; u_ax[2 * p + 1] = wi[col];
                }
            }
            if (pabs == 0.0 || (perturb_eps > 0.0 && pabs < perturb_eps))
            {
                if (perturb_eps > 0.0)
                {
                    if (pabs > 0.0) { double sc = perturb_eps / pabs; pr *= sc; pi *= sc; }
                    else { pr = perturb_eps; pi = 0.0; }
                    ws->perturbed_pivots++;
                }
                else { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_NUM_SINGULAR; return HYPERLU_ERR_NUM_SINGULAR; }
            }
            if (hyperlu_is_bad_double(pr) || hyperlu_is_bad_double(pi))
            { ws->singular_row = r_orig; ws->status = HYPERLU_ERR_ABNORMAL_VAL; return HYPERLU_ERR_ABNORMAL_VAL; }
            u_ax[2 * us] = pr; u_ax[2 * us + 1] = pi;
            hyperlu_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
        }
        }
    }

    ws->flops += fl;
    return HYPERLU_OK;
}

int hyperlu_refactorize_complex_serial(HyperLUContext *ctx, const _double_t *ax)
{
    _uint_t n = ctx->n, k;
    int ret;

    if (!ctx->use_flat_lu) return HYPERLU_ERR_NOT_FACTORIZED;
    ret = hyperlu_ws_ensure(&ctx->serial_ws, n, 1);
    if (ret != HYPERLU_OK) return ret;

    ctx->par_mode = 0;
    ctx->par_need_wait = 0;
    ctx->par_perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    ctx->par_do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);

    ctx->serial_ws.flops = 0.0;
    ctx->serial_ws.perturbed_pivots = 0;
    ctx->serial_ws.status = HYPERLU_OK;

    for (k = 0; k < n; ++k)
    {
        ret = hyperlu_refactorize_complex_row(ctx, &ctx->serial_ws, ax, k);
        if (ret != HYPERLU_OK)
        {
            ctx->stat[18] = (double)ctx->serial_ws.singular_row;
            return ret;
        }
    }

    ctx->total_factor_flops = ctx->serial_ws.flops;
    ctx->det_valid = 0;
    ctx->sn_dirty = (ctx->sn_count > 0) ? 1 : 0;
    ctx->stat[13] = (double)ctx->serial_ws.perturbed_pivots;
    ctx->stat[15] += 1.0;
    return HYPERLU_OK;
}
