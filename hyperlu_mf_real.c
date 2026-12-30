/*
 * hyperlu_mf_real.c
 *
 * Cache-friendly right-looking / multifrontal supernodal LU engine for real
 * structurally-symmetric sparse matrices (common in RC/RLC/MNA circuit meshes,
 * 2D/3D grids, and subcircuit networks).
 *
 * Key design choices:
 *   - Compact permanent L/U storage: only [D (bs x bs), U (bs x m), L (m x bs)]
 *     are kept in memory (no permanent contribution-block arrays).
 *   - Per-worker LIFO CB stack keeps temporary Schur complements hot in L2/L3.
 *   - Zero-mutex parallel execution reusing the solver's persistent pthread pool:
 *       1. Independent subtrees (bottom-up up to spine threshold) run lock-free
 *          via LPT atomic work-stealing over a coarse subtree list.
 *       2. Large spine supernodes near the root execute dense panel LU and then
 *          collaboratively split the CB -= L * U DGEMM across ALL active threads.
 *   - Register-blocked 4x12 AVX2+FMA DGEMM micro-kernel (+ SSE2 & scalar fallbacks).
 *   - Seamless static-pivot stability guard falling back to Gilbert-Peierls if
 *     any pivot is zero, NaN/Inf, or smaller than 1e-12 * max(|row|).
 */

#include "hyperlu_internal.h"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

/* Opt-in bounds on work and accumulated roundoff. A count above the
 * per-call limit requests ordinary replay, never a truncated update. */
enum { MF_EDIT_LIMIT = 16, MF_RANK_LIMIT = 4, MF_RANK_REFRESH = 64 };

typedef struct HyperluMFScat
{
    _uint_t ax_pos;
    _uint_t dst; /* Padded, row-major front offset. See C10-018. */
} HyperluMFScat;

typedef struct HyperluMFSN
{
    _uint_t s0;
    _uint_t bs;
    _uint_t m;
    _uint_t bs_ld;      /* exact D and L row width */
    _uint_t m_ld;       /* padded contribution block row width */
    _uint_t parent;     /* HYPERLU_EMPTY if root */
    _uint_t ch_off;
    _uint_t nchild;
    _uint_t *cols;      /* m trailing global step indices (also row indices of L) */
    _uint_t *rel;       /* m relative indices in parent front [0 .. bs_p + m_p - 1] */
    HyperluMFScat *scats;  /* precomputed scatter entries from A (b_step/b_map) */
    _uint_t nscat;
    double *D;          /* bs * bs_ld row-major (L unit-lower + U upper) */
    double *U;          /* bs * m row-major */
    double *L;          /* m  * bs_ld row-major */
    double *spine_cb;   /* persistent outputs, including optional internal cuts */
    int     is_spine;
    int     subtree_id; /* >= 0 if inside a coarse leaf subtree */
    double  self_flops;
    /* Scheduling finishes before the stack layout is compiled. */
    union {
        double sub_flops;
        size_t cb_offset;  /* doubles from the worker stack base */
    };
} HyperluMFSN;

typedef struct HyperluMFPlan
{
    _uint_t n;
    _uint_t nsn;
    _uint_t *r2s;
    HyperluMFSN *sns;
    _uint_t *children;
    _uint_t *cols_pool;
    _uint_t *rel_pool;
    HyperluMFScat *scat_pool;
    /* CSR slot -> coarse task, front with checkpoints, or exact scatter
     * offset for rank updates. The latter uses the existing index budget. */
    double *previous;
    _uint_t *task;
    unsigned char *changed;
    double *checkpoint_pool;
    size_t checkpoint_bytes;
    int partial_replay;
    int rank_enabled, rank_used;
    size_t rank_steps;
    size_t rank_count, rank_pos[MF_EDIT_LIMIT];
    double rank_delta[MF_EDIT_LIMIT];
    double  *lu_pool;     /* single 32-byte aligned buffer holding all D, U, L */
    size_t   lu_pool_sz;
    double  *spine_pool;  /* single 32-byte aligned buffer holding spine CBs */
    size_t   spine_pool_sz;

    /* Coarse lock-free subtree schedule + ordered spine list */
    _uint_t *subtrees;
    _uint_t  n_subtrees;
    _uint_t *spine_order;
    _uint_t  n_spine;

    /* Max CB stack depth needed per worker subtree */
    size_t   max_sub_cb;
    size_t   max_front_d;

    /* Dynamic execution state (reused across calls) */
    double  *cb_stacks[256];
    size_t   cb_caps[256];
    double  *front_bufs[256];
    size_t   front_caps[256];

    /* Atomic counters for parallel execution (cache-line isolated) */
    _Alignas(64) volatile int par_next_sub;
    _Alignas(64) int par_barrier_cnt;
    _Alignas(64) unsigned int par_barrier_gen;
    _Alignas(64) volatile int par_error;
    _uint_t      par_sing_row;
    const double *par_ax;
    _uint_t      shared_last_b0;
    double      *solve_y;
    /* Lazy hybrid parallel triangular-solve buffers (CKTSO TCAD'25 style) */
    _int_t      *solve_spine_pos;   /* n: >=0 index in solve_spine_rows, -1 if subtree row */
    _uint_t     *solve_spine_rows;  /* solve_n_sp_rows global step indices */
    _uint_t      solve_n_sp_rows;
    _uint_t     *solve_sub_off;     /* n_subtrees + 1 offsets into solve_sub_sns */
    _uint_t     *solve_sub_sns;     /* nsn supernode IDs grouped per subtree in postorder */
    double      *solve_acc[256];    /* per-worker spine accumulator (solve_n_sp_rows) */
    const double *solve_b;
    double      *solve_x;
    int          solve_ready;       /* 1 if built, -1 if disabled */
    int          solve_acc_count;
} HyperluMFPlan;

/* ============================================================================
 * Dense DGEMM & TRSM Micro-Kernels (C -= A * B)
 * Runtime-dispatched AVX-512F (ZMM 6x24 / 4x24 / 6x16 / 6x8) + AVX2 (4x12)
 * + SSE2 + scalar fallbacks.
 * ============================================================================ */

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
#define HYPERLU_MF_CAN_AVX512 1
static int mf_use_avx512f(void)
{
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    v = __builtin_cpu_supports("avx512f") ? 1 : 0;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
}

/* D = C - A B. C and D either coincide (interior panel) or are
 * disjoint (final panel). Never restrict these two pointers against
 * one another. Each tile reads C before storing its own output. */
__attribute__((target("avx512f,fma")))
static inline void mf_dgemm_6x24_zmm(
    const double *C, size_t ldc, double *D, size_t ldd,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t klen)
{
    const double *c0 = C, *c1 = c0 + ldc, *c2 = c1 + ldc;
    const double *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
    __m512d t00 = _mm512_loadu_pd(c0), t01 = _mm512_loadu_pd(c0 + 8), t02 = _mm512_loadu_pd(c0 + 16);
    __m512d t10 = _mm512_loadu_pd(c1), t11 = _mm512_loadu_pd(c1 + 8), t12 = _mm512_loadu_pd(c1 + 16);
    __m512d t20 = _mm512_loadu_pd(c2), t21 = _mm512_loadu_pd(c2 + 8), t22 = _mm512_loadu_pd(c2 + 16);
    __m512d t30 = _mm512_loadu_pd(c3), t31 = _mm512_loadu_pd(c3 + 8), t32 = _mm512_loadu_pd(c3 + 16);
    __m512d t40 = _mm512_loadu_pd(c4), t41 = _mm512_loadu_pd(c4 + 8), t42 = _mm512_loadu_pd(c4 + 16);
    __m512d t50 = _mm512_loadu_pd(c5), t51 = _mm512_loadu_pd(c5 + 8), t52 = _mm512_loadu_pd(c5 + 16);
    const double *a0 = A, *a1 = a0 + lda, *a2 = a1 + lda;
    const double *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const double *bk = B + (size_t)k * ldb;
        __m512d b0 = _mm512_loadu_pd(bk);
        __m512d b1 = _mm512_loadu_pd(bk + 8);
        __m512d b2 = _mm512_loadu_pd(bk + 16);
        __m512d av;
        av = _mm512_set1_pd(a0[k]); t00 = _mm512_fnmadd_pd(av, b0, t00); t01 = _mm512_fnmadd_pd(av, b1, t01); t02 = _mm512_fnmadd_pd(av, b2, t02);
        av = _mm512_set1_pd(a1[k]); t10 = _mm512_fnmadd_pd(av, b0, t10); t11 = _mm512_fnmadd_pd(av, b1, t11); t12 = _mm512_fnmadd_pd(av, b2, t12);
        av = _mm512_set1_pd(a2[k]); t20 = _mm512_fnmadd_pd(av, b0, t20); t21 = _mm512_fnmadd_pd(av, b1, t21); t22 = _mm512_fnmadd_pd(av, b2, t22);
        av = _mm512_set1_pd(a3[k]); t30 = _mm512_fnmadd_pd(av, b0, t30); t31 = _mm512_fnmadd_pd(av, b1, t31); t32 = _mm512_fnmadd_pd(av, b2, t32);
        av = _mm512_set1_pd(a4[k]); t40 = _mm512_fnmadd_pd(av, b0, t40); t41 = _mm512_fnmadd_pd(av, b1, t41); t42 = _mm512_fnmadd_pd(av, b2, t42);
        av = _mm512_set1_pd(a5[k]); t50 = _mm512_fnmadd_pd(av, b0, t50); t51 = _mm512_fnmadd_pd(av, b1, t51); t52 = _mm512_fnmadd_pd(av, b2, t52);
    }
    double *d0 = D, *d1 = d0 + ldd, *d2 = d1 + ldd;
    double *d3 = d2 + ldd, *d4 = d3 + ldd, *d5 = d4 + ldd;
    _mm512_storeu_pd(d0, t00); _mm512_storeu_pd(d0 + 8, t01); _mm512_storeu_pd(d0 + 16, t02);
    _mm512_storeu_pd(d1, t10); _mm512_storeu_pd(d1 + 8, t11); _mm512_storeu_pd(d1 + 16, t12);
    _mm512_storeu_pd(d2, t20); _mm512_storeu_pd(d2 + 8, t21); _mm512_storeu_pd(d2 + 16, t22);
    _mm512_storeu_pd(d3, t30); _mm512_storeu_pd(d3 + 8, t31); _mm512_storeu_pd(d3 + 16, t32);
    _mm512_storeu_pd(d4, t40); _mm512_storeu_pd(d4 + 8, t41); _mm512_storeu_pd(d4 + 16, t42);
    _mm512_storeu_pd(d5, t50); _mm512_storeu_pd(d5 + 8, t51); _mm512_storeu_pd(d5 + 16, t52);
}

__attribute__((target("avx512f,fma")))
static inline void mf_dgemm_4x24_zmm(
    const double *C, size_t ldc, double *D, size_t ldd,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t klen)
{
    const double *c0 = C, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
    __m512d t00 = _mm512_loadu_pd(c0), t01 = _mm512_loadu_pd(c0 + 8), t02 = _mm512_loadu_pd(c0 + 16);
    __m512d t10 = _mm512_loadu_pd(c1), t11 = _mm512_loadu_pd(c1 + 8), t12 = _mm512_loadu_pd(c1 + 16);
    __m512d t20 = _mm512_loadu_pd(c2), t21 = _mm512_loadu_pd(c2 + 8), t22 = _mm512_loadu_pd(c2 + 16);
    __m512d t30 = _mm512_loadu_pd(c3), t31 = _mm512_loadu_pd(c3 + 8), t32 = _mm512_loadu_pd(c3 + 16);
    const double *a0 = A, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const double *bk = B + (size_t)k * ldb;
        __m512d b0 = _mm512_loadu_pd(bk), b1 = _mm512_loadu_pd(bk + 8), b2 = _mm512_loadu_pd(bk + 16);
        __m512d av;
        av = _mm512_set1_pd(a0[k]); t00 = _mm512_fnmadd_pd(av, b0, t00); t01 = _mm512_fnmadd_pd(av, b1, t01); t02 = _mm512_fnmadd_pd(av, b2, t02);
        av = _mm512_set1_pd(a1[k]); t10 = _mm512_fnmadd_pd(av, b0, t10); t11 = _mm512_fnmadd_pd(av, b1, t11); t12 = _mm512_fnmadd_pd(av, b2, t12);
        av = _mm512_set1_pd(a2[k]); t20 = _mm512_fnmadd_pd(av, b0, t20); t21 = _mm512_fnmadd_pd(av, b1, t21); t22 = _mm512_fnmadd_pd(av, b2, t22);
        av = _mm512_set1_pd(a3[k]); t30 = _mm512_fnmadd_pd(av, b0, t30); t31 = _mm512_fnmadd_pd(av, b1, t31); t32 = _mm512_fnmadd_pd(av, b2, t32);
    }
    double *d0 = D, *d1 = d0 + ldd, *d2 = d1 + ldd;
    double *d3 = d2 + ldd;
    _mm512_storeu_pd(d0, t00); _mm512_storeu_pd(d0 + 8, t01); _mm512_storeu_pd(d0 + 16, t02);
    _mm512_storeu_pd(d1, t10); _mm512_storeu_pd(d1 + 8, t11); _mm512_storeu_pd(d1 + 16, t12);
    _mm512_storeu_pd(d2, t20); _mm512_storeu_pd(d2 + 8, t21); _mm512_storeu_pd(d2 + 16, t22);
    _mm512_storeu_pd(d3, t30); _mm512_storeu_pd(d3 + 8, t31); _mm512_storeu_pd(d3 + 16, t32);
}

__attribute__((target("avx512f,fma")))
static void mf_dgemm_sub_avx512(
    const double *C, size_t ldc, double *D, size_t ldd,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    _uint_t i, j;
    if (klen == 1)
    {
        for (i = i0; i < i1; ++i)
        {
            double av = A[(size_t)i * lda];
            const double *ci = C + (size_t)i * ldc;
            double *di = D + (size_t)i * ldd;
            __m512d avv = _mm512_set1_pd(av);
            if (av == 0.0)
            {
                if (di != ci) memcpy(di + j0, ci + j0, (size_t)(j1 - j0) * sizeof(double));
                continue;
            }
            j = j0;
            for (; j + 15 < j1; j += 16)
            {
                __m512d t0 = _mm512_loadu_pd(ci + j);
                __m512d t1 = _mm512_loadu_pd(ci + j + 8);
                t0 = _mm512_fnmadd_pd(avv, _mm512_loadu_pd(B + j), t0);
                t1 = _mm512_fnmadd_pd(avv, _mm512_loadu_pd(B + j + 8), t1);
                _mm512_storeu_pd(di + j, t0);
                _mm512_storeu_pd(di + j + 8, t1);
            }
            for (; j + 7 < j1; j += 8)
            {
                __m512d t0 = _mm512_loadu_pd(ci + j);
                t0 = _mm512_fnmadd_pd(avv, _mm512_loadu_pd(B + j), t0);
                _mm512_storeu_pd(di + j, t0);
            }
            for (; j < j1; ++j) di[j] = ci[j] - av * B[j];
        }
        return;
    }

    /* Cache-blocked NC/KC tiling for large fronts */
    {
        const _uint_t NC = 192U;
        _uint_t jj;
        for (jj = j0; jj < j1; jj += NC)
        {
            _uint_t je = jj + NC;
            if (je > j1) je = j1;
            i = i0;
            for (; i + 5 < i1; i += 6)
            {
                j = jj;
                for (; j + 23 < je; j += 24)
                    mf_dgemm_6x24_zmm(C + (size_t)i * ldc + j, ldc, D + (size_t)i * ldd + j, ldd,
                                      A + (size_t)i * lda, lda, B + j, ldb, klen);
                for (; j + 7 < je; j += 8)
                {
                    const double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc;
                    const double *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
                    __m512d t0 = _mm512_loadu_pd(c0), t1 = _mm512_loadu_pd(c1), t2 = _mm512_loadu_pd(c2);
                    __m512d t3 = _mm512_loadu_pd(c3), t4 = _mm512_loadu_pd(c4), t5 = _mm512_loadu_pd(c5);
                    const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda;
                    const double *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d b0 = _mm512_loadu_pd(B + (size_t)k * ldb + j);
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), b0, t0);
                        t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), b0, t1);
                        t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), b0, t2);
                        t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), b0, t3);
                        t4 = _mm512_fnmadd_pd(_mm512_set1_pd(a4[k]), b0, t4);
                        t5 = _mm512_fnmadd_pd(_mm512_set1_pd(a5[k]), b0, t5);
                    }
                    double *d0 = D + (size_t)i * ldd + j, *d1 = d0 + ldd, *d2 = d1 + ldd;
                    double *d3 = d2 + ldd, *d4 = d3 + ldd, *d5 = d4 + ldd;
                    _mm512_storeu_pd(d0, t0); _mm512_storeu_pd(d1, t1); _mm512_storeu_pd(d2, t2);
                    _mm512_storeu_pd(d3, t3); _mm512_storeu_pd(d4, t4); _mm512_storeu_pd(d5, t5);
                }
                if (j < je)
                {
                    _uint_t rem = je - j;
                    __mmask8 mk = (__mmask8)((1U << rem) - 1U);
                    const double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc;
                    const double *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
                    __m512d t0 = _mm512_maskz_loadu_pd(mk, c0), t1 = _mm512_maskz_loadu_pd(mk, c1);
                    __m512d t2 = _mm512_maskz_loadu_pd(mk, c2), t3 = _mm512_maskz_loadu_pd(mk, c3);
                    __m512d t4 = _mm512_maskz_loadu_pd(mk, c4), t5 = _mm512_maskz_loadu_pd(mk, c5);
                    const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda;
                    const double *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d b0 = _mm512_maskz_loadu_pd(mk, B + (size_t)k * ldb + j);
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), b0, t0);
                        t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), b0, t1);
                        t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), b0, t2);
                        t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), b0, t3);
                        t4 = _mm512_fnmadd_pd(_mm512_set1_pd(a4[k]), b0, t4);
                        t5 = _mm512_fnmadd_pd(_mm512_set1_pd(a5[k]), b0, t5);
                    }
                    double *d0 = D + (size_t)i * ldd + j, *d1 = d0 + ldd, *d2 = d1 + ldd;
                    double *d3 = d2 + ldd, *d4 = d3 + ldd, *d5 = d4 + ldd;
                    _mm512_mask_storeu_pd(d0, mk, t0); _mm512_mask_storeu_pd(d1, mk, t1);
                    _mm512_mask_storeu_pd(d2, mk, t2); _mm512_mask_storeu_pd(d3, mk, t3);
                    _mm512_mask_storeu_pd(d4, mk, t4); _mm512_mask_storeu_pd(d5, mk, t5);
                }
            }
            for (; i + 3 < i1; i += 4)
            {
                j = jj;
                for (; j + 23 < je; j += 24)
                    mf_dgemm_4x24_zmm(C + (size_t)i * ldc + j, ldc, D + (size_t)i * ldd + j, ldd,
                                      A + (size_t)i * lda, lda, B + j, ldb, klen);
                for (; j + 7 < je; j += 8)
                {
                    const double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
                    __m512d t0 = _mm512_loadu_pd(c0), t1 = _mm512_loadu_pd(c1);
                    __m512d t2 = _mm512_loadu_pd(c2), t3 = _mm512_loadu_pd(c3);
                    const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d b0 = _mm512_loadu_pd(B + (size_t)k * ldb + j);
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), b0, t0);
                        t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), b0, t1);
                        t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), b0, t2);
                        t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), b0, t3);
                    }
                    double *d0 = D + (size_t)i * ldd + j, *d1 = d0 + ldd, *d2 = d1 + ldd;
                    double *d3 = d2 + ldd;
                    _mm512_storeu_pd(d0, t0); _mm512_storeu_pd(d1, t1);
                    _mm512_storeu_pd(d2, t2); _mm512_storeu_pd(d3, t3);
                }
                if (j < je)
                {
                    _uint_t rem = je - j;
                    __mmask8 mk = (__mmask8)((1U << rem) - 1U);
                    const double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
                    __m512d t0 = _mm512_maskz_loadu_pd(mk, c0), t1 = _mm512_maskz_loadu_pd(mk, c1);
                    __m512d t2 = _mm512_maskz_loadu_pd(mk, c2), t3 = _mm512_maskz_loadu_pd(mk, c3);
                    const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d b0 = _mm512_maskz_loadu_pd(mk, B + (size_t)k * ldb + j);
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), b0, t0);
                        t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), b0, t1);
                        t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), b0, t2);
                        t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), b0, t3);
                    }
                    double *d0 = D + (size_t)i * ldd + j, *d1 = d0 + ldd, *d2 = d1 + ldd;
                    double *d3 = d2 + ldd;
                    _mm512_mask_storeu_pd(d0, mk, t0); _mm512_mask_storeu_pd(d1, mk, t1);
                    _mm512_mask_storeu_pd(d2, mk, t2); _mm512_mask_storeu_pd(d3, mk, t3);
                }
            }
            for (; i < i1; ++i)
            {
                const double *ci = C + (size_t)i * ldc;
                double *di = D + (size_t)i * ldd;
                const double *ai = A + (size_t)i * lda;
                j = jj;
                for (; j + 15 < je; j += 16)
                {
                    __m512d t0 = _mm512_loadu_pd(ci + j), t1 = _mm512_loadu_pd(ci + j + 8);
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d av = _mm512_set1_pd(ai[k]);
                        const double *bk = B + (size_t)k * ldb + j;
                        t0 = _mm512_fnmadd_pd(av, _mm512_loadu_pd(bk), t0);
                        t1 = _mm512_fnmadd_pd(av, _mm512_loadu_pd(bk + 8), t1);
                    }
                    _mm512_storeu_pd(di + j, t0); _mm512_storeu_pd(di + j + 8, t1);
                }
                for (; j + 7 < je; j += 8)
                {
                    __m512d t0 = _mm512_loadu_pd(ci + j);
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(ai[k]), _mm512_loadu_pd(B + (size_t)k * ldb + j), t0);
                    _mm512_storeu_pd(di + j, t0);
                }
                if (j < je)
                {
                    _uint_t rem = je - j;
                    __mmask8 mk = (__mmask8)((1U << rem) - 1U);
                    __m512d t0 = _mm512_maskz_loadu_pd(mk, ci + j);
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(ai[k]), _mm512_maskz_loadu_pd(mk, B + (size_t)k * ldb + j), t0);
                    _mm512_mask_storeu_pd(di + j, mk, t0);
                }
            }
        }
    }
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
static inline void mf_dgemm_4x12(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t klen)
{
    double *c0 = C, *c1 = C + ldc, *c2 = C + 2 * ldc, *c3 = C + 3 * ldc;
    __m256d t00 = _mm256_loadu_pd(c0), t01 = _mm256_loadu_pd(c0 + 4), t02 = _mm256_loadu_pd(c0 + 8);
    __m256d t10 = _mm256_loadu_pd(c1), t11 = _mm256_loadu_pd(c1 + 4), t12 = _mm256_loadu_pd(c1 + 8);
    __m256d t20 = _mm256_loadu_pd(c2), t21 = _mm256_loadu_pd(c2 + 4), t22 = _mm256_loadu_pd(c2 + 8);
    __m256d t30 = _mm256_loadu_pd(c3), t31 = _mm256_loadu_pd(c3 + 4), t32 = _mm256_loadu_pd(c3 + 8);
    const double *a0 = A, *a1 = A + lda, *a2 = A + 2 * lda, *a3 = A + 3 * lda;
    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const double *bk = B + (size_t)k * ldb;
        __m256d b0 = _mm256_loadu_pd(bk);
        __m256d b1 = _mm256_loadu_pd(bk + 4);
        __m256d b2 = _mm256_loadu_pd(bk + 8);
        __m256d av;
        av = _mm256_set1_pd(a0[k]); t00 = _mm256_fnmadd_pd(av, b0, t00); t01 = _mm256_fnmadd_pd(av, b1, t01); t02 = _mm256_fnmadd_pd(av, b2, t02);
        av = _mm256_set1_pd(a1[k]); t10 = _mm256_fnmadd_pd(av, b0, t10); t11 = _mm256_fnmadd_pd(av, b1, t11); t12 = _mm256_fnmadd_pd(av, b2, t12);
        av = _mm256_set1_pd(a2[k]); t20 = _mm256_fnmadd_pd(av, b0, t20); t21 = _mm256_fnmadd_pd(av, b1, t21); t22 = _mm256_fnmadd_pd(av, b2, t22);
        av = _mm256_set1_pd(a3[k]); t30 = _mm256_fnmadd_pd(av, b0, t30); t31 = _mm256_fnmadd_pd(av, b1, t31); t32 = _mm256_fnmadd_pd(av, b2, t32);
    }
    _mm256_storeu_pd(c0, t00); _mm256_storeu_pd(c0 + 4, t01); _mm256_storeu_pd(c0 + 8, t02);
    _mm256_storeu_pd(c1, t10); _mm256_storeu_pd(c1 + 4, t11); _mm256_storeu_pd(c1 + 8, t12);
    _mm256_storeu_pd(c2, t20); _mm256_storeu_pd(c2 + 4, t21); _mm256_storeu_pd(c2 + 8, t22);
    _mm256_storeu_pd(c3, t30); _mm256_storeu_pd(c3 + 4, t31); _mm256_storeu_pd(c3 + 8, t32);
}
#endif

static void mf_dgemm_sub(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    _uint_t i = i0;
    if (klen == 0 || i0 >= i1 || j0 >= j1) return;

#if defined(HYPERLU_MF_CAN_AVX512)
    if (mf_use_avx512f() && (j1 - j0) >= 8U)
    {
        mf_dgemm_sub_avx512(C, ldc, C, ldc, A, lda, B, ldb, i0, i1, j0, j1, klen);
        return;
    }
#endif

    /* Fast path for rank-1 outer product (bs == 1 supernodes!) */
    if (klen == 1)
    {
        for (; i < i1; ++i)
        {
            double av = A[(size_t)i * lda];
            if (av == 0.0) continue;
            double *ci = C + (size_t)i * ldc;
            _uint_t j = j0;
#if defined(__AVX2__) && defined(__FMA__)
            __m256d avv = _mm256_set1_pd(av);
            for (; j + 7 < j1; j += 8)
            {
                __m256d t0 = _mm256_loadu_pd(ci + j);
                __m256d t1 = _mm256_loadu_pd(ci + j + 4);
                t0 = _mm256_fnmadd_pd(avv, _mm256_loadu_pd(B + j), t0);
                t1 = _mm256_fnmadd_pd(avv, _mm256_loadu_pd(B + j + 4), t1);
                _mm256_storeu_pd(ci + j, t0);
                _mm256_storeu_pd(ci + j + 4, t1);
            }
            for (; j + 3 < j1; j += 4)
            {
                __m256d t0 = _mm256_loadu_pd(ci + j);
                t0 = _mm256_fnmadd_pd(avv, _mm256_loadu_pd(B + j), t0);
                _mm256_storeu_pd(ci + j, t0);
            }
#elif defined(__SSE2__)
            __m128d avv = _mm_set1_pd(av);
            for (; j + 3 < j1; j += 4)
            {
                __m128d t0 = _mm_loadu_pd(ci + j);
                __m128d t1 = _mm_loadu_pd(ci + j + 2);
                t0 = _mm_sub_pd(t0, _mm_mul_pd(avv, _mm_loadu_pd(B + j)));
                t1 = _mm_sub_pd(t1, _mm_mul_pd(avv, _mm_loadu_pd(B + j + 2)));
                _mm_storeu_pd(ci + j, t0);
                _mm_storeu_pd(ci + j + 2, t1);
            }
#endif
            for (; j < j1; ++j) ci[j] -= av * B[j];
        }
        return;
    }

#if defined(__AVX2__) && defined(__FMA__)
    for (; i + 3 < i1; i += 4)
    {
        _uint_t j = j0;
        for (; j + 11 < j1; j += 12)
        {
            mf_dgemm_4x12(C + (size_t)i * ldc + j, ldc, A + (size_t)i * lda, lda, B + j, ldb, klen);
        }
        for (; j + 3 < j1; j += 4)
        {
            double *c0 = C + (size_t)i * ldc + j;
            double *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
            __m256d t0 = _mm256_loadu_pd(c0), t1 = _mm256_loadu_pd(c1);
            __m256d t2 = _mm256_loadu_pd(c2), t3 = _mm256_loadu_pd(c3);
            const double *a0 = A + (size_t)i * lda;
            const double *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                __m256d b0 = _mm256_loadu_pd(B + (size_t)k * ldb + j);
                t0 = _mm256_fnmadd_pd(_mm256_set1_pd(a0[k]), b0, t0);
                t1 = _mm256_fnmadd_pd(_mm256_set1_pd(a1[k]), b0, t1);
                t2 = _mm256_fnmadd_pd(_mm256_set1_pd(a2[k]), b0, t2);
                t3 = _mm256_fnmadd_pd(_mm256_set1_pd(a3[k]), b0, t3);
            }
            _mm256_storeu_pd(c0, t0); _mm256_storeu_pd(c1, t1);
            _mm256_storeu_pd(c2, t2); _mm256_storeu_pd(c3, t3);
        }
        for (; j < j1; ++j)
        {
            double t0 = C[(size_t)i * ldc + j], t1 = C[(size_t)(i + 1) * ldc + j];
            double t2 = C[(size_t)(i + 2) * ldc + j], t3 = C[(size_t)(i + 3) * ldc + j];
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                double bk = B[(size_t)k * ldb + j];
                t0 -= A[(size_t)i * lda + k] * bk;
                t1 -= A[(size_t)(i + 1) * lda + k] * bk;
                t2 -= A[(size_t)(i + 2) * lda + k] * bk;
                t3 -= A[(size_t)(i + 3) * lda + k] * bk;
            }
            C[(size_t)i * ldc + j] = t0; C[(size_t)(i + 1) * ldc + j] = t1;
            C[(size_t)(i + 2) * ldc + j] = t2; C[(size_t)(i + 3) * ldc + j] = t3;
        }
    }
    for (; i < i1; ++i)
    {
        double *ci = C + (size_t)i * ldc;
        const double *ai = A + (size_t)i * lda;
        _uint_t j = j0;
        for (; j + 7 < j1; j += 8)
        {
            __m256d t0 = _mm256_loadu_pd(ci + j), t1 = _mm256_loadu_pd(ci + j + 4);
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                __m256d av = _mm256_set1_pd(ai[k]);
                const double *bk = B + (size_t)k * ldb + j;
                t0 = _mm256_fnmadd_pd(av, _mm256_loadu_pd(bk), t0);
                t1 = _mm256_fnmadd_pd(av, _mm256_loadu_pd(bk + 4), t1);
            }
            _mm256_storeu_pd(ci + j, t0); _mm256_storeu_pd(ci + j + 4, t1);
        }
        for (; j + 3 < j1; j += 4)
        {
            __m256d t0 = _mm256_loadu_pd(ci + j);
            _uint_t k;
            for (k = 0; k < klen; ++k)
                t0 = _mm256_fnmadd_pd(_mm256_set1_pd(ai[k]), _mm256_loadu_pd(B + (size_t)k * ldb + j), t0);
            _mm256_storeu_pd(ci + j, t0);
        }
        for (; j < j1; ++j)
        {
            double t = ci[j];
            _uint_t k;
            for (k = 0; k < klen; ++k) t -= ai[k] * B[(size_t)k * ldb + j];
            ci[j] = t;
        }
    }
#elif defined(__SSE2__)
    for (; i + 1 < i1; i += 2)
    {
        _uint_t j = j0;
        for (; j + 7 < j1; j += 8)
        {
            double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc;
            __m128d t00 = _mm_loadu_pd(c0),     t01 = _mm_loadu_pd(c0 + 2);
            __m128d t02 = _mm_loadu_pd(c0 + 4), t03 = _mm_loadu_pd(c0 + 6);
            __m128d t10 = _mm_loadu_pd(c1),     t11 = _mm_loadu_pd(c1 + 2);
            __m128d t12 = _mm_loadu_pd(c1 + 4), t13 = _mm_loadu_pd(c1 + 6);
            const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda;
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                const double *bk = B + (size_t)k * ldb + j;
                __m128d b0 = _mm_loadu_pd(bk), b1 = _mm_loadu_pd(bk + 2);
                __m128d b2 = _mm_loadu_pd(bk + 4), b3 = _mm_loadu_pd(bk + 6);
                __m128d av0 = _mm_set1_pd(a0[k]), av1 = _mm_set1_pd(a1[k]);
                t00 = _mm_sub_pd(t00, _mm_mul_pd(av0, b0)); t01 = _mm_sub_pd(t01, _mm_mul_pd(av0, b1));
                t02 = _mm_sub_pd(t02, _mm_mul_pd(av0, b2)); t03 = _mm_sub_pd(t03, _mm_mul_pd(av0, b3));
                t10 = _mm_sub_pd(t10, _mm_mul_pd(av1, b0)); t11 = _mm_sub_pd(t11, _mm_mul_pd(av1, b1));
                t12 = _mm_sub_pd(t12, _mm_mul_pd(av1, b2)); t13 = _mm_sub_pd(t13, _mm_mul_pd(av1, b3));
            }
            _mm_storeu_pd(c0, t00); _mm_storeu_pd(c0 + 2, t01); _mm_storeu_pd(c0 + 4, t02); _mm_storeu_pd(c0 + 6, t03);
            _mm_storeu_pd(c1, t10); _mm_storeu_pd(c1 + 2, t11); _mm_storeu_pd(c1 + 4, t12); _mm_storeu_pd(c1 + 6, t13);
        }
        for (; j < j1; ++j)
        {
            double t0 = C[(size_t)i * ldc + j], t1 = C[(size_t)(i + 1) * ldc + j];
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                double bk = B[(size_t)k * ldb + j];
                t0 -= A[(size_t)i * lda + k] * bk;
                t1 -= A[(size_t)(i + 1) * lda + k] * bk;
            }
            C[(size_t)i * ldc + j] = t0; C[(size_t)(i + 1) * ldc + j] = t1;
        }
    }
    for (; i < i1; ++i)
    {
        double *ci = C + (size_t)i * ldc;
        const double *ai = A + (size_t)i * lda;
        _uint_t j;
        for (j = j0; j < j1; ++j)
        {
            double t = ci[j];
            _uint_t k;
            for (k = 0; k < klen; ++k) t -= ai[k] * B[(size_t)k * ldb + j];
            ci[j] = t;
        }
    }
#else
    for (; i < i1; ++i)
    {
        double *ci = C + (size_t)i * ldc;
        const double *ai = A + (size_t)i * lda;
        _uint_t j;
        for (j = j0; j < j1; ++j)
        {
            double t = ci[j];
            _uint_t k;
            for (k = 0; k < klen; ++k) t -= ai[k] * B[(size_t)k * ldb + j];
            ci[j] = t;
        }
    }
#endif
}

/* After the last panel, the trailing square is dead in the front.
 * Send Schur updates directly to their parent-facing storage. Workers
 * own disjoint half-open row ranges, including the final partial tile. */
static inline void mf_finish_cb(double *M, _uint_t ld, const HyperluMFSN *sn,
                                _uint_t b0, double *out, _uint_t first, _uint_t end)
{
    _uint_t bs = sn->bs, m = sn->m, k = bs - b0;
    double *C = M + (size_t)bs * ld + bs;
    const double *A = M + (size_t)bs * ld + b0;
    const double *B = M + (size_t)b0 * ld + bs;
#if defined(HYPERLU_MF_CAN_AVX512)
    if (m >= 8 && mf_use_avx512f())
    {
        mf_dgemm_sub_avx512(C, ld, out, sn->m_ld, A, ld, B, ld, first, end, 0, m, k);
        return;
    }
#endif
    mf_dgemm_sub(C, ld, A, ld, B, ld, first, end, 0, m, k);
    for (_uint_t r = first; r < end; ++r)
        memcpy(out + (size_t)r * sn->m_ld, C + (size_t)r * ld, (size_t)m * sizeof(double));
}

/* ============================================================================
 * Free & Build Plan
 * ============================================================================ */

void hyperlu_mf_free(HyperLUContext *ctx)
{
    HyperluMFPlan *p = (HyperluMFPlan *)ctx->mf_plan;
    int i;
    if (!p) { ctx->mf_valid = 0; return; }
    for (i = 0; i < 256; ++i)
    {
        free(p->cb_stacks[i]);
        free(p->front_bufs[i]);
        free(p->solve_acc[i]);
    }
    free(p->r2s);
    free(p->sns);
    free(p->children);
    free(p->cols_pool);
    free(p->rel_pool);
    free(p->checkpoint_pool);
    free(p->previous);
    free(p->task);
    free(p->changed);
    free(p->scat_pool);
    free(p->lu_pool);
    free(p->spine_pool);
    free(p->subtrees);
    free(p->spine_order);
    free(p->solve_y);
    free(p->solve_spine_pos);
    free(p->solve_spine_rows);
    free(p->solve_sub_off);
    free(p->solve_sub_sns);
    free(p);
    ctx->mf_plan = NULL;
    ctx->mf_valid = 0;
}

static void mf_mark_spine(HyperluMFPlan *p, _uint_t s)
{
    while (s != HYPERLU_EMPTY && !p->sns[s].is_spine)
    {
        p->sns[s].is_spine = 1;
        s = p->sns[s].parent;
    }
}

/* Compile the fixed postorder stack layout once. Sibling results coexist
 * until assembly. The parent then overwrites their slots, so the peak is
 * a maximum, never the sum of parent and children. Subtree roots publish
 * directly into the shared spine pool, outside this worker's stack. */
static void mf_plan_cb_stack(HyperluMFPlan *p, _uint_t s, size_t base, size_t *peak)
{
    HyperluMFSN *sn = &p->sns[s];
    sn->cb_offset = base;
    size_t next = base;
    for (_uint_t i = 0; i < sn->nchild; ++i)
    {
        _uint_t ch = p->children[sn->ch_off + i];
        mf_plan_cb_stack(p, ch, next, peak);
        next += (size_t)p->sns[ch].m * p->sns[ch].m_ld;
    }
    if (next > *peak) *peak = next;
}

static void mf_tag_sub(HyperluMFPlan *p, _uint_t s, int sid)
{
    _uint_t ci;
    p->sns[s].subtree_id = sid;
    for (ci = 0; ci < p->sns[s].nchild; ++ci)
        mf_tag_sub(p, p->children[p->sns[s].ch_off + ci], sid);
}

static void mf_sort_subtrees(const HyperluMFSN *sns, _uint_t *ids, _uint_t *scratch, _uint_t count)
{
    if (count <= 16U)
    {
        for (_uint_t i = 1; i < count; ++i)
        {
            _uint_t id = ids[i], j = i;
            double work = sns[id].sub_flops;
            while (j > 0 && sns[ids[j - 1]].sub_flops < work)
            {
                ids[j] = ids[j - 1];
                --j;
            }
            ids[j] = id;
        }
        return;
    }

    _uint_t mid = count / 2;
    mf_sort_subtrees(sns, ids, scratch, mid);
    mf_sort_subtrees(sns, ids + mid, scratch + mid, count - mid);
    if (sns[ids[mid - 1]].sub_flops >= sns[ids[mid]].sub_flops) return;
    memcpy(scratch, ids, (size_t)count * sizeof(*scratch));
    _uint_t left = 0, right = mid, out = 0;
    while (left < mid && right < count)
    {
        if (sns[scratch[left]].sub_flops >= sns[scratch[right]].sub_flops)
            ids[out++] = scratch[left++];
        else
            ids[out++] = scratch[right++];
    }
    while (left < mid) ids[out++] = scratch[left++];
    while (right < count) ids[out++] = scratch[right++];
}

typedef struct MFCheckpoint
{
    _uint_t id;
    double score;
} MFCheckpoint;

static int mf_compare_checkpoint(const void *lhs, const void *rhs)
{
    const MFCheckpoint *a = lhs, *b = rhs;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return (a->id > b->id) - (a->id < b->id);
}

/* With 32 independent uniform slot edits, estimate the probability that
 * no input in this subtree changes. This is only a placement heuristic.
 * Replay always checks actual input bits, never this probability. */
static double mf_clean_probability(size_t mass, size_t nnz)
{
    double x = 1.0 - (double)mass / (double)nnz;
    for (int i = 0; i < 5; ++i) x *= x;
    return x;
}

static void mf_plan_checkpoints(HyperluMFPlan *p, size_t nnz, double mib)
{
    if (!p->task || !(mib > 0.0) || mib > (double)(SIZE_MAX >> 20)) return;
    const size_t limit = (size_t)(mib * 1048576.0) / sizeof(double);
    /* The exact postorder permits a single bottom-up pass. */
    size_t *mass = calloc(p->nsn, sizeof(*mass));
    double *work = calloc(p->nsn, sizeof(*work));
    MFCheckpoint *cuts = calloc(p->nsn, sizeof(*cuts));
    if (!mass || !work || !cuts)
    {
        free(mass);
        free(work);
        free(cuts);
        return;
    }
    for (_uint_t s = 0; s < p->nsn; ++s)
    {
        const HyperluMFSN *sn = p->sns + s;
        mass[s] += sn->nscat;
        work[s] += sn->self_flops;
        if (sn->parent != HYPERLU_EMPTY)
        {
            mass[sn->parent] += mass[s];
            work[sn->parent] += work[s];
        }
    }
    /* An edge pays when the parent changes but this child stays clean.
     * Rank saved subtree work per stored double. Ignore tiny branches. */
    size_t ncuts = 0;
    for (_uint_t s = 0; s < p->nsn; ++s)
    {
        const HyperluMFSN *sn = p->sns + s;
        if (sn->is_spine || sn->parent == HYPERLU_EMPTY || p->sns[sn->parent].is_spine ||
            mass[s] < 32 || mass[s] < nnz / 2048 || !sn->m) continue;
        double benefit = mf_clean_probability(mass[s], nnz) -
                         mf_clean_probability(mass[sn->parent], nnz);
        double score = benefit * work[s] / ((double)sn->m * sn->m_ld);
        if (score > 0) cuts[ncuts++] = (MFCheckpoint){s, score};
    }
    free(mass);
    free(work);
    qsort(cuts, ncuts, sizeof(*cuts), mf_compare_checkpoint);
    size_t used = 0;
    memset(p->changed, 0, p->nsn);
    for (size_t i = 0; i < ncuts; ++i)
    {
        _uint_t s = cuts[i].id;
        size_t area = (size_t)p->sns[s].m * p->sns[s].m_ld;
        if (area <= limit - used)
        {
            p->changed[s] = 1;
            used += area;
        }
    }
    free(cuts);
    if (!used) return;
    p->checkpoint_pool = malloc(used * sizeof(double));
    if (!p->checkpoint_pool) return;
    p->checkpoint_bytes = used * sizeof(double);
    size_t offset = 0;
    for (_uint_t s = 0; s < p->nsn; ++s)
    {
        HyperluMFSN *sn = p->sns + s;
        if (p->changed[s])
        {
            sn->spine_cb = p->checkpoint_pool + offset;
            offset += (size_t)sn->m * sn->m_ld;
        }
        /* Mark from the actual input owner, including internal task cuts. */
        if (!p->rank_enabled)
            for (_uint_t j = 0; j < sn->nscat; ++j)
                p->task[sn->scats[j].ax_pos] = s;
    }
}

/* Build before the LPT sort: subtree_id indexes the original root list.
 * If memory is tight or a slot has multiple owners, keep full replay. */
static void mf_plan_local_updates(HyperluMFPlan *p, size_t nnz)
{
    if (!nnz || nnz > SIZE_MAX / sizeof(double)) return;
    double *previous = malloc(nnz * sizeof(*previous));
    _uint_t *task = malloc(nnz * sizeof(*task));
    unsigned char *changed = malloc(p->nsn);
    if (!previous || !task || !changed) goto fallback;
    for (size_t i = 0; i < nnz; ++i) task[i] = HYPERLU_EMPTY;
    for (_uint_t s = 0; s < p->nsn; ++s)
    {
        const HyperluMFSN *sn = p->sns + s;
        _uint_t root = sn->is_spine ? s : p->subtrees[sn->subtree_id];
        for (_uint_t j = 0; j < sn->nscat; ++j)
        {
            size_t q = sn->scats[j].ax_pos;
            if (q >= nnz || task[q] != HYPERLU_EMPTY) goto fallback;
            task[q] = p->rank_enabled ? (_uint_t)(sn->scats+j-p->scat_pool) : root;
        }
    }
    p->previous = previous;
    p->task = task;
    p->changed = changed;
    return;
fallback:
    free(previous);
    free(task);
    free(changed);
}

/* Scatter buckets are contiguous and ordered by front id. Find the
 * last bucket starting at or before this entry, skipping empty buckets. */
static _uint_t mf_rank_owner(const HyperluMFPlan *p, _uint_t index)
{
    _uint_t lo = 0, hi = p->nsn;
    while (hi - lo > 1)
    {
        _uint_t mid = lo + (hi-lo)/2;
        if (p->sns[mid].scats <= p->scat_pool + index) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* Exact bitwise comparison also detects signed-zero changes. An early
 * exit can only request a complete replay, never accept partial work.
 * Mark the ancestor closure because a front reads all child outputs. */
static int mf_mark_updates(HyperluMFPlan *p, const double *ax, size_t nnz)
{
    memset(p->changed, 0, p->nsn);
    size_t changes = 0;
    p->rank_count = 0;
    /* Skip equal blocks using the platform memcmp implementation.
     * Patch the private snapshot in place. On a rejected scan the caller
     * performs a full replay. A failed replay leaves the snapshot invalid. */
    for (size_t base = 0; base < nnz; base += 64)
    {
        size_t count = nnz - base < 64 ? nnz - base : 64;
        if (!memcmp(ax + base, p->previous + base, count * sizeof(double))) continue;
        for (size_t i = base; i < base + count; ++i)
        {
            if (!memcmp(ax+i, p->previous+i, sizeof(double))) continue;
            _uint_t s = p->task[i];
            if (s == HYPERLU_EMPTY || ++changes > 1024) return 0;
            if (p->rank_enabled)
            {
                s = mf_rank_owner(p, s);
                if (changes <= MF_EDIT_LIMIT && p->rank_count < MF_EDIT_LIMIT)
                {
                    double delta = ax[i] - p->previous[i];
                    if (!isfinite(delta) || delta == 0 || fabs(delta) > 0.01*fabs(p->previous[i]))
                        p->rank_count = MF_EDIT_LIMIT + 1;
                    else
                    {
                        p->rank_pos[changes-1] = i;
                        p->rank_delta[changes-1] = delta;
                        p->rank_count = changes;
                    }
                }
                else p->rank_count = MF_EDIT_LIMIT + 1;
            }
            memcpy(p->previous+i, ax+i, sizeof(double));
            while (s != HYPERLU_EMPTY && !p->changed[s])
            {
                p->changed[s] = 1;
                s = p->sns[s].parent;
            }
        }
    }
    return 1;
}

static int mf_build(HyperLUContext *ctx, int symmetric_pattern)
{
    _uint_t n = ctx->n, k, s, s0;
    _uint_t *r2s = NULL, *ch_cnt = NULL, *pos_map = NULL, *sc_cnt = NULL;
    HyperluMFSN *sns = NULL;
    HyperluMFPlan *p = NULL;
    size_t bnz;

    hyperlu_mf_free(ctx);

    /* Eligibility guards: real, flat CSR LU, no BTF border, no custom scaling/perturbation */
    if (ctx->is_complex || !ctx->use_flat_lu || ctx->btf_active || n < 512)
        return HYPERLU_OK;
    if (ctx->stat[3] > 0.0 && ctx->stat[3] < 1.5e7)
        return HYPERLU_OK;
    if (ctx->stat[3] > 0.0 && ctx->stat[4] > 0.0 && (ctx->stat[3] / ctx->stat[4]) < 30.0)
        return HYPERLU_OK;
    if (ctx->has_static_scale || ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return HYPERLU_OK;
    if (!ctx->b_step || !ctx->b_map || !ctx->b_ap)
        return HYPERLU_OK;

    /* Symbolic symmetric-envelope construction already guarantees L = U^T.
     * For other factors, verify the transpose by walking each U row in order. */
    if (!symmetric_pattern)
    {
        if (ctx->nnz_l != ctx->nnz_u) return HYPERLU_OK;
        _uint_t *cursor = (_uint_t *)malloc((size_t)n * sizeof(*cursor));
        if (!cursor) return HYPERLU_OK;
        for (k = 0; k < n; ++k) cursor[k] = ctx->lu_u_ap[k] + 1;
        for (k = 0; k < n; ++k)
            for (_uint_t j = ctx->lu_l_ap[k]; j < ctx->lu_l_ap[k + 1]; ++j)
            {
                _uint_t col = ctx->lu_l_ai[j];
                _uint_t pos = cursor[col]++;
                if (pos >= ctx->lu_u_ap[col + 1] || ctx->lu_u_ai[pos] != k)
                {
                    free(cursor);
                    return HYPERLU_OK;
                }
            }
        free(cursor);
    }

    /* 2. Partition [0..n) into exact symmetric supernodes (min_bs = 1) */
    p = (HyperluMFPlan *)calloc(1, sizeof(HyperluMFPlan));
    r2s = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sns = (HyperluMFSN *)calloc((size_t)n, sizeof(HyperluMFSN));
    if (!p || !r2s || !sns) goto FAIL;
    p->n = n;

    {
        _uint_t nsn = 0;
        size_t tot_cols = 0;
        s0 = 0;
        while (s0 < n)
        {
            _uint_t s1 = s0 + 1;
            while (s1 < n)
            {
                _uint_t us0 = ctx->lu_u_ap[s1 - 1], ue0 = ctx->lu_u_ap[s1], ul0 = ue0 - us0;
                _uint_t us1 = ctx->lu_u_ap[s1],     ue1 = ctx->lu_u_ap[s1 + 1], ul1 = ue1 - us1;
                int ok = (ul0 == ul1 + 1) && (ul1 >= 1) && (ctx->lu_u_ai[us0 + 1] == s1) &&
                         memcmp(ctx->lu_u_ai + us0 + 1, ctx->lu_u_ai + us1,
                                (size_t)ul1 * sizeof(_uint_t)) == 0;
                if (ok) s1++; else break;
            }
            {
                HyperluMFSN *sn = &sns[nsn];
                _uint_t last = s1 - 1;
                sn->s0 = s0;
                sn->bs = s1 - s0;
                sn->m  = ctx->lu_u_ap[last + 1] - ctx->lu_u_ap[last] - 1;
                sn->bs_ld = sn->bs;
                sn->m_ld  = (sn->m  >= 4U) ? ((sn->m  + 3U) & ~3U) : sn->m;
                sn->subtree_id = -1;
                tot_cols += sn->m;
                for (k = s0; k < s1; ++k) r2s[k] = nsn;
                nsn++;
                s0 = s1;
            }
        }
        p->nsn = nsn;
        p->r2s = r2s;
        p->sns = sns;
        r2s = NULL; sns = NULL;

        /* Copy trailing column lists into one flat pool */
        p->cols_pool = (_uint_t *)malloc((tot_cols ? tot_cols : 1) * sizeof(_uint_t));
        p->rel_pool  = (_uint_t *)malloc((tot_cols ? tot_cols : 1) * sizeof(_uint_t));
        if (!p->cols_pool || !p->rel_pool) goto FAIL;
        {
            size_t coff = 0;
            for (s = 0; s < p->nsn; ++s)
            {
                HyperluMFSN *sn = &p->sns[s];
                _uint_t last = sn->s0 + sn->bs - 1;
                if (sn->m > 0)
                {
                    sn->cols = p->cols_pool + coff;
                    sn->rel  = p->rel_pool + coff;
                    memcpy(sn->cols, ctx->lu_u_ai + ctx->lu_u_ap[last] + 1, (size_t)sn->m * sizeof(_uint_t));
                    coff += sn->m;
                }
            }
        }
    }

    /* 3. Build supernodal elimination tree & child lists */
    ch_cnt = (_uint_t *)calloc((size_t)p->nsn, sizeof(_uint_t));
    if (!ch_cnt) goto FAIL;
    for (s = 0; s < p->nsn; ++s)
    {
        if (p->sns[s].m > 0)
        {
            _uint_t par = p->r2s[p->sns[s].cols[0]];
            p->sns[s].parent = par;
            ch_cnt[par]++;
        }
        else p->sns[s].parent = HYPERLU_EMPTY;
    }
    {
        _uint_t tot_ch = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            p->sns[s].ch_off = tot_ch;
            tot_ch += ch_cnt[s];
            p->sns[s].nchild = 0;
        }
        p->children = (_uint_t *)malloc((tot_ch ? tot_ch : 1) * sizeof(_uint_t));
        if (!p->children) goto FAIL;
        for (s = 0; s < p->nsn; ++s)
        {
            _uint_t par = p->sns[s].parent;
            if (par != HYPERLU_EMPTY)
                p->children[p->sns[par].ch_off + p->sns[par].nchild++] = s;
        }
    }

    /* 4. Precompute rel[q] maps */
    pos_map = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!pos_map) goto FAIL;
    for (k = 0; k < n; ++k) pos_map[k] = HYPERLU_EMPTY;
    for (s = 0; s < p->nsn; ++s)
    {
        HyperluMFSN *parent = &p->sns[s];
        if (parent->nchild == 0) continue;
        for (_uint_t r = 0; r < parent->bs; ++r) pos_map[parent->s0 + r] = r;
        for (_uint_t q = 0; q < parent->m; ++q) pos_map[parent->cols[q]] = parent->bs + q;
        for (_uint_t c = 0; c < parent->nchild; ++c)
        {
            HyperluMFSN *child = &p->sns[p->children[parent->ch_off + c]];
            for (_uint_t q = 0; q < child->m; ++q)
            {
                _uint_t pos = pos_map[child->cols[q]];
                if (pos == HYPERLU_EMPTY) goto FAIL;
                child->rel[q] = pos;
            }
        }
        for (_uint_t r = 0; r < parent->bs; ++r) pos_map[parent->s0 + r] = HYPERLU_EMPTY;
        for (_uint_t q = 0; q < parent->m; ++q) pos_map[parent->cols[q]] = HYPERLU_EMPTY;
    }

    /* Bucket the input entries by their owning front. Keep the reverse row
     * order used by the parallel front assembly's binary search. */
    bnz = (size_t)ctx->b_ap[n];
    sc_cnt = (_uint_t *)calloc((size_t)p->nsn, sizeof(*sc_cnt));
    p->scat_pool = (HyperluMFScat *)malloc((bnz ? bnz : 1) * sizeof(*p->scat_pool));
    if (!sc_cnt || !p->scat_pool) goto FAIL;

    for (k = 0; k < n; ++k)
    {
        _uint_t sr = p->r2s[k];
        for (_uint_t q = ctx->b_ap[k]; q < ctx->b_ap[k + 1]; ++q)
        {
            _uint_t sc = p->r2s[ctx->b_step[q]];
            sc_cnt[sc < sr ? sc : sr]++;
        }
    }
    {
        size_t start = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            p->sns[s].scats = p->scat_pool + start;
            p->sns[s].nscat = sc_cnt[s];
            start += sc_cnt[s];
            sc_cnt[s] = 0;
        }
    }
    for (_uint_t row = n; row > 0; --row)
    {
        k = row - 1;
        _uint_t sr = p->r2s[k];
        for (_uint_t q = ctx->b_ap[k + 1]; q > ctx->b_ap[k]; )
        {
            --q;
            _uint_t col = ctx->b_step[q], sc = p->r2s[col];
            _uint_t owner = sc < sr ? sc : sr;
            HyperluMFScat *entry = p->sns[owner].scats + sc_cnt[owner]++;
            /* Temporarily hold the reordered slot and row. No second
             * allocation is needed to compile the two-address copy. */
            entry->ax_pos = q;
            entry->dst = k;
        }
    }

    for (s = 0; s < p->nsn; ++s)
    {
        HyperluMFSN *sn = &p->sns[s];
        if (sn->nscat == 0) continue;
        for (_uint_t r = 0; r < sn->bs; ++r) pos_map[sn->s0 + r] = r;
        for (_uint_t q = 0; q < sn->m; ++q) pos_map[sn->cols[q]] = sn->bs + q;
        for (_uint_t j = 0; j < sn->nscat; ++j)
        {
            HyperluMFScat *entry = &sn->scats[j];
            _uint_t slot = entry->ax_pos;
            _uint_t lr = pos_map[entry->dst], lc = pos_map[ctx->b_step[slot]];
            if (lr == HYPERLU_EMPTY || lc == HYPERLU_EMPTY) goto FAIL;
            /* The general front engine remains available if a padded
             * offset would overflow a narrow index. */
            size_t ld = ((size_t)sn->bs + sn->m + 3) & ~(size_t)3;
            if (lr > (HYPERLU_EMPTY - lc) / ld) goto FAIL;
            entry->dst = (_uint_t)(lr * ld + lc);
            entry->ax_pos = ctx->b_map[slot];
        }
        for (_uint_t r = 0; r < sn->bs; ++r) pos_map[sn->s0 + r] = HYPERLU_EMPTY;
        for (_uint_t q = 0; q < sn->m; ++q) pos_map[sn->cols[q]] = HYPERLU_EMPTY;
    }

    /* 6. Compute flops & partition into coarse lock-free subtrees + root spine */
    {
        double tot_fl = 0.0, sub_thresh;
        size_t d_total = 0, u_total = 0, l_total = 0, sp_tot = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            HyperluMFSN *sn = &p->sns[s];
            double bs = (double)sn->bs, m = (double)sn->m;
            double sf = (2.0 / 3.0) * bs * bs * bs + 2.0 * bs * bs * m + 2.0 * bs * m * m;
            _uint_t ci;
            double cf = 0.0;
            sn->self_flops = sf;
            for (ci = 0; ci < sn->nchild; ++ci)
                cf += p->sns[p->children[sn->ch_off + ci]].sub_flops;
            sn->sub_flops = sf + cf;
            if (sn->parent == HYPERLU_EMPTY) tot_fl += sn->sub_flops;

            d_total += (size_t)sn->bs * sn->bs_ld;
            u_total += (size_t)sn->bs * sn->m;
            l_total += (size_t)sn->m * sn->bs_ld;
        }

        /* Mark spine: ONLY the top few root/separator supernodes whose subtrees dominate the matrix!
         * Keeping n_spine small lets all independent 2D quadrants & 3D octants execute lock-free
         * in parallel during Phase 1, then all 4 cores collaborate on the final root DGEMMs. */
        sub_thresh = tot_fl * 0.45;
        if (sub_thresh < 4.0e6) sub_thresh = 4.0e6;
        for (s = 0; s < p->nsn; ++s)
        {
            if (p->sns[s].sub_flops >= sub_thresh || p->sns[s].self_flops >= 40.0e6)
                mf_mark_spine(p, s);
        }
        /* Always ensure top spine is in topological order (since s = 0..nsn-1 IS postorder!) */
        p->subtrees    = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
        p->spine_order = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
        if (!p->subtrees || !p->spine_order) goto FAIL;
        p->n_subtrees = 0;
        p->n_spine = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            HyperluMFSN *sn = &p->sns[s];
            if (sn->is_spine)
            {
                p->spine_order[p->n_spine++] = s;
            }
            else if (sn->parent == HYPERLU_EMPTY || p->sns[sn->parent].is_spine)
            {
                int sid = (int)p->n_subtrees;
                p->subtrees[p->n_subtrees++] = s;
                mf_tag_sub(p, s, sid);
            }
            /* Reserve all cross-task outputs once, before worker dispatch. */
            if (sn->is_spine || (sn->parent != HYPERLU_EMPTY && p->sns[sn->parent].is_spine))
                sp_tot += (((size_t)sn->m * sn->m_ld + 3U) & ~3ULL);
        }
        p->rank_enabled = ctx->cfg[24] > 0 && ctx->cfg[26] > 0;
        if (ctx->cfg[24] > 0) mf_plan_local_updates(p, ctx->nnz);
        mf_sort_subtrees(p->sns, p->subtrees, ch_cnt, p->n_subtrees);

        /* Stream D, U, and L from separate regions. Only the temporary
         * contribution blocks retain padded row strides. */
        {
            void *plu = NULL, *psp = NULL;
            size_t doff = 0, uoff = d_total, loff = d_total + u_total, soff = 0;
            size_t lu_tot = d_total + u_total + l_total;
            if (posix_memalign(&plu, 32, (lu_tot ? lu_tot : 4) * sizeof(double)) != 0) goto FAIL;
            p->lu_pool = (double *)plu;
            p->lu_pool_sz = lu_tot;
            if (sp_tot > 0)
            {
                if (posix_memalign(&psp, 32, sp_tot * sizeof(double)) != 0) goto FAIL;
                p->spine_pool = (double *)psp;
                p->spine_pool_sz = sp_tot;
            }
            for (s = 0; s < p->nsn; ++s)
            {
                HyperluMFSN *sn = &p->sns[s];
                size_t ds = (size_t)sn->bs * sn->bs_ld;
                size_t us = (size_t)sn->bs * sn->m;
                size_t ls = (size_t)sn->m * sn->bs_ld;
                sn->D = p->lu_pool + doff; doff += ds;
                sn->U = (sn->m > 0) ? (p->lu_pool + uoff) : NULL; uoff += us;
                sn->L = (sn->m > 0) ? (p->lu_pool + loff) : NULL; loff += ls;
                if (sn->m > 0 && (sn->is_spine || (sn->parent != HYPERLU_EMPTY && p->sns[sn->parent].is_spine)))
                {
                    size_t cs = (((size_t)sn->m * sn->m_ld + 3U) & ~3ULL);
                    sn->spine_cb = p->spine_pool + soff;
                    soff += cs;
                }
            }
        }

        /* Precompute max CB stack & max front buffer size */
        {
            size_t max_cb = 0, max_fd = 0;
            for (s = 0; s < p->n_subtrees; ++s)
                mf_plan_cb_stack(p, p->subtrees[s], 0, &max_cb);
            for (s = 0; s < p->nsn; ++s)
            {
                size_t F = (size_t)p->sns[s].bs + p->sns[s].m;
                size_t ld = (F + 3U) & ~3ULL;
                if (F * ld > max_fd) max_fd = F * ld;
            }
            p->max_sub_cb = max_cb + 16;
            p->max_front_d = max_fd + 16;
        }
    }

    p->solve_y = (double *)malloc((size_t)n * sizeof(double));
    if (!p->solve_y) goto FAIL;

    mf_plan_checkpoints(p, ctx->nnz, ctx->cfg[25]);
    ctx->mf_plan = p;
    ctx->mf_snapshot_valid = 0;
    ctx->mf_valid = 1;

    free(ch_cnt); free(pos_map); free(sc_cnt);
    return HYPERLU_OK;

FAIL:
    free(r2s); free(sns); free(ch_cnt); free(pos_map);
    free(sc_cnt);
    if (p)
    {
        ctx->mf_plan = p;
        hyperlu_mf_free(ctx);
    }
    return HYPERLU_OK; /* Non-fatal: simply stay on left-looking path */
}

int hyperlu_mf_build(HyperLUContext *ctx)
{
    return mf_build(ctx, 0);
}

int hyperlu_mf_build_symmetric(HyperLUContext *ctx)
{
    return mf_build(ctx, 1);
}

/* ============================================================================
 * Factorize Single Supernode (Panel LU + Extract D,U,L + CB DGEMM)
 * ============================================================================ */

static int mf_ensure_worker_bufs(HyperluMFPlan *p, int tid, size_t need_cb, size_t need_front)
{
    if (need_cb > p->cb_caps[tid])
    {
        void *np = NULL;
        free(p->cb_stacks[tid]);
        if (posix_memalign(&np, 32, need_cb * sizeof(double)) != 0)
        { p->cb_stacks[tid] = NULL; p->cb_caps[tid] = 0; return HYPERLU_ERR_OOM; }
        p->cb_stacks[tid] = (double *)np;
        p->cb_caps[tid] = need_cb;
    }
    if (need_front > p->front_caps[tid])
    {
        void *np = NULL;
        free(p->front_bufs[tid]);
        if (posix_memalign(&np, 32, need_front * sizeof(double)) != 0)
        { p->front_bufs[tid] = NULL; p->front_caps[tid] = 0; return HYPERLU_ERR_OOM; }
        p->front_bufs[tid] = (double *)np;
        p->front_caps[tid] = need_front;
    }
    return HYPERLU_OK;
}

enum { MF_SERIAL_PANEL = 32 };

/* The trailing m-by-m block is never read by a later pivot in this
 * front. Defer the last three panels there, but keep D, L and U current.
 * Bound the reduction depth to keep the microkernel working set small. */
static inline _uint_t mf_cb_begin(_uint_t bs, _uint_t m)
{
    const _uint_t span = 2U * MF_SERIAL_PANEL;
    _uint_t last = bs ? (bs - 1U) / MF_SERIAL_PANEL * MF_SERIAL_PANEL : 0;
    if (m < 128) return last;
    return last > span ? last - span : 0;
}

#if defined(HYPERLU_MF_CAN_AVX512)
__attribute__((target("avx512f,fma")))
static void mf_trsm_u12_avx512(
    double * __restrict M,
    _uint_t ld,
    _uint_t b0,
    _uint_t b1,
    _uint_t c0,
    _uint_t c1)
{
    _uint_t b, r;
    for (b = b0; b < b1; ++b)
    {
        const double * __restrict u_b = M + (size_t)b * ld;
        for (r = b + 1; r < b1; ++r)
        {
            double lval = M[(size_t)r * ld + b];
            double * __restrict u_r = M + (size_t)r * ld;
            _uint_t c = c0;
            __m512d lv;
            if (lval == 0.0) continue;
            lv = _mm512_set1_pd(lval);
            for (; c + 15 < c1; c += 16)
            {
                __m512d v0 = _mm512_loadu_pd(u_r + c);
                __m512d v1 = _mm512_loadu_pd(u_r + c + 8);
                v0 = _mm512_fnmadd_pd(lv, _mm512_loadu_pd(u_b + c), v0);
                v1 = _mm512_fnmadd_pd(lv, _mm512_loadu_pd(u_b + c + 8), v1);
                _mm512_storeu_pd(u_r + c, v0);
                _mm512_storeu_pd(u_r + c + 8, v1);
            }
            for (; c + 7 < c1; c += 8)
            {
                __m512d v0 = _mm512_loadu_pd(u_r + c);
                v0 = _mm512_fnmadd_pd(lv, _mm512_loadu_pd(u_b + c), v0);
                _mm512_storeu_pd(u_r + c, v0);
            }
            if (c < c1)
            {
                _uint_t rem = c1 - c;
                __mmask8 mk = (__mmask8)((1U << rem) - 1U);
                __m512d v0 = _mm512_maskz_loadu_pd(mk, u_r + c);
                v0 = _mm512_fnmadd_pd(lv, _mm512_maskz_loadu_pd(mk, u_b + c), v0);
                _mm512_mask_storeu_pd(u_r + c, mk, v0);
            }
        }
    }
}

/* L11 U12 = A12. Each column stripe is independent. Keep one row
 * of a stripe in registers through its entire forward substitution,
 * retaining pivot order and skipping structural zeros. */
__attribute__((target("avx512f,fma")))
static void mf_solve_upper_stripes(double *M, _uint_t ld, _uint_t b0, _uint_t b1, _uint_t end)
{
    _uint_t j = b1;
    for (; end - j >= 32; j += 32)
    {
        for (_uint_t r = b0 + 1; r < b1; ++r)
        {
            double *row = M + (size_t)r * ld;
            __m512d a = _mm512_loadu_pd(row+j), b = _mm512_loadu_pd(row+j+8);
            __m512d c = _mm512_loadu_pd(row+j+16), d = _mm512_loadu_pd(row+j+24);
            for (_uint_t k = b0; k < r; ++k)
            {
                if (row[k] == 0.0) continue;
                const double *u = M + (size_t)k * ld + j;
                __m512d l = _mm512_set1_pd(row[k]);
                a = _mm512_fnmadd_pd(l, _mm512_loadu_pd(u), a);
                b = _mm512_fnmadd_pd(l, _mm512_loadu_pd(u+8), b);
                c = _mm512_fnmadd_pd(l, _mm512_loadu_pd(u+16), c);
                d = _mm512_fnmadd_pd(l, _mm512_loadu_pd(u+24), d);
            }
            _mm512_storeu_pd(row+j, a);
            _mm512_storeu_pd(row+j+8, b);
            _mm512_storeu_pd(row+j+16, c);
            _mm512_storeu_pd(row+j+24, d);
        }
    }
    if (j < end) mf_trsm_u12_avx512(M, ld, b0, b1, j, end);
}
#endif

static int mf_panel_and_copy(
    HyperLUContext *ctx,
    HyperluMFPlan *p,
    HyperluMFSN *sn,
    double *M,
    _uint_t ld,
    const double *ax,
    int check_stab,
    _uint_t *sing_row)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, i, b0, b;
    double *diag_inv = ctx->diag_inv;
    const _uint_t PB = MF_SERIAL_PANEL;

    /* Blocked panel LU on [D | U; L] (CB is updated separately after panel) */
    for (b0 = 0; b0 < bs; b0 += PB)
    {
        _uint_t b1 = b0 + PB;
        if (b1 > bs) b1 = bs;
        for (b = b0; b < b1; ++b)
        {
            double piv = M[(size_t)b * ld + b];
            double inv, apiv = fabs(piv);
            if (check_stab)
            {
                double rmax = apiv;
                _uint_t c;
                for (c = b + 1; c < F; ++c)
                {
                    double av = fabs(M[(size_t)b * ld + c]);
                    if (av > rmax) rmax = av;
                }
                if (apiv == 0.0 || apiv < 1e-12 * rmax)
                {
                    *sing_row = ctx->row_perm[sn->s0 + b];
                    return HYPERLU_ERR_NUM_SINGULAR;
                }
            }
            else if (apiv == 0.0)
            {
                *sing_row = ctx->row_perm[sn->s0 + b];
                return HYPERLU_ERR_NUM_SINGULAR;
            }
            if (hyperlu_is_bad_double(piv))
            {
                *sing_row = ctx->row_perm[sn->s0 + b];
                return HYPERLU_ERR_ABNORMAL_VAL;
            }
            inv = 1.0 / piv;
            diag_inv[sn->s0 + b] = inv;
            {
                const double *u_row = M + (size_t)b * ld;
                _uint_t r;
                for (r = b + 1; r < F; ++r)
                {
                    double *mr = M + (size_t)r * ld;
                    double lval = mr[b] * inv;
                    mr[b] = lval;
                    if (lval != 0.0)
                    {
                        _uint_t c;
                        for (c = b + 1; c < b1; ++c)
                            mr[c] -= lval * u_row[c];
                    }
                }
            }
        }
        if (b1 < F)
        {
#if defined(HYPERLU_MF_CAN_AVX512)
            if (F - b1 >= 128 && b1 - b0 >= 8 && mf_use_avx512f())
                mf_solve_upper_stripes(M, ld, b0, b1, F);
            else
#endif
            for (b = b0; b < b1; ++b)
            {
                const double *u_b = M + (size_t)b * ld;
                _uint_t r;
                for (r = b + 1; r < b1; ++r)
                {
                    double lval = M[(size_t)r * ld + b];
                    double *u_r = M + (size_t)r * ld;
                    _uint_t c = b1;
                    if (lval == 0.0) continue;
#if defined(__AVX2__) && defined(__FMA__)
                    {
                        __m256d lv = _mm256_set1_pd(lval);
                        for (; c + 7 < F; c += 8)
                        {
                            __m256d v0 = _mm256_loadu_pd(u_r + c);
                            __m256d v1 = _mm256_loadu_pd(u_r + c + 4);
                            v0 = _mm256_fnmadd_pd(lv, _mm256_loadu_pd(u_b + c), v0);
                            v1 = _mm256_fnmadd_pd(lv, _mm256_loadu_pd(u_b + c + 4), v1);
                            _mm256_storeu_pd(u_r + c, v0);
                            _mm256_storeu_pd(u_r + c + 4, v1);
                        }
                    }
#elif defined(__SSE2__)
                    {
                        __m128d lv = _mm_set1_pd(lval);
                        for (; c + 3 < F; c += 4)
                        {
                            __m128d v0 = _mm_loadu_pd(u_r + c);
                            __m128d v1 = _mm_loadu_pd(u_r + c + 2);
                            v0 = _mm_sub_pd(v0, _mm_mul_pd(lv, _mm_loadu_pd(u_b + c)));
                            v1 = _mm_sub_pd(v1, _mm_mul_pd(lv, _mm_loadu_pd(u_b + c + 2)));
                            _mm_storeu_pd(u_r + c, v0);
                            _mm_storeu_pd(u_r + c + 2, v1);
                        }
                    }
#endif
                    for (; c < F; ++c) u_r[c] -= lval * u_b[c];
                }
            }
            if (b1 < bs)
            {
                double *C = M + (size_t)b1 * ld + b1;
                const double *A = M + (size_t)b1 * ld + b0;
                const double *B = M + (size_t)b0 * ld + b1;
                _uint_t width = F - b1;
                /* Upper rectangle and lower-left rectangle are disjoint.
                 * The omitted lower-right square is consumed by mf_finish_cb. */
                _uint_t rows = b0 < mf_cb_begin(bs, m) ? width : bs - b1;
                mf_dgemm_sub(C, ld, A, ld, B, ld, 0, rows, 0, width, b1 - b0);
                if (rows < width)
                    mf_dgemm_sub(C, ld, A, ld, B, ld, rows, width, 0, rows, b1 - b0);
            }
        }
    }

    /* Copy permanent compact D, U, L out of front M */
    for (i = 0; i < bs; ++i)
        memcpy(sn->D + (size_t)i * sn->bs_ld, M + (size_t)i * ld, (size_t)bs * sizeof(double));
    if (m > 0)
    {
        for (i = 0; i < bs; ++i)
            memcpy(sn->U + (size_t)i * sn->m, M + (size_t)i * ld + bs, (size_t)m * sizeof(double));
        for (i = 0; i < m; ++i)
            memcpy(sn->L + (size_t)i * sn->bs_ld, M + (size_t)(bs + i) * ld, (size_t)bs * sizeof(double));
    }
    (void)p; (void)ax;
    return HYPERLU_OK;
}

static inline void mf_extend_add_rows(
    double * __restrict M, _uint_t ld, const double * __restrict cb, _uint_t cld,
    const _uint_t * __restrict rel, _uint_t cm, _uint_t r0, _uint_t r1);

/* C10-018. One eliminated circuit node leaves a rank-one update.
 * The child contributions have all been consumed, so their stack slots
 * can now receive the parent block directly. Preserve panel error order. */
static inline int mf_single_pivot(HyperLUContext *ctx, HyperluMFSN *sn, const double *M, _uint_t ld,
                                  double *out, int check_stab, _uint_t *sing_row)
{
    double pivot = M[0], apiv = fabs(pivot), largest = apiv;
    _uint_t m = sn->m;
    if (check_stab)
    {
        for (_uint_t j = 0; j < m; ++j)
        {
            double v = fabs(M[j + 1]);
            if (v > largest)
                largest = v;
        }
    }
    if (apiv == 0.0 || (check_stab && apiv < 1e-12 * largest))
    {
        *sing_row = ctx->row_perm[sn->s0];
        return HYPERLU_ERR_NUM_SINGULAR;
    }
    if (hyperlu_is_bad_double(pivot))
    {
        *sing_row = ctx->row_perm[sn->s0];
        return HYPERLU_ERR_ABNORMAL_VAL;
    }
    double inv = 1.0 / pivot;
    ctx->diag_inv[sn->s0] = inv;
    sn->D[0] = pivot;
    for (_uint_t j = 0; j < m; ++j)
        sn->U[j] = M[j + 1];
    for (_uint_t i = 0; i < m; ++i)
    {
        const double *row = M + (size_t)(i + 1) * ld;
        double l = row[0] * inv;
        sn->L[i] = l;
        for (_uint_t j = 0; j < m; ++j)
            out[(size_t)i * sn->m_ld + j] = row[j + 1] - l * M[j + 1];
    }
    return HYPERLU_OK;
}

/* Retained children survive stack reuse. All others must be replayed. */
static int mf_run_subtree(
    HyperLUContext *ctx,
    HyperluMFPlan *p,
    _uint_t s,
    int tid,
    const double *ax,
    int check_stab,
    _uint_t *sing_row)
{
    HyperluMFSN *sn = &p->sns[s];
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = (F + 3U) & ~3U;
    _uint_t ci, i;
    double *cb_stack = p->cb_stacks[tid];
    double *M = p->front_bufs[tid];
    int rc;

    /* 1. Recurse on children (all CBs pushed on worker's private L2-hot stack) */
    for (ci = 0; ci < sn->nchild; ++ci)
    {
        _uint_t ch = p->children[sn->ch_off + ci];
        if (p->partial_replay && p->sns[ch].spine_cb && !p->changed[ch]) continue;
        rc = mf_run_subtree(ctx, p, ch, tid, ax, check_stab, sing_row);
        if (rc != HYPERLU_OK) return rc;
    }

    /* 2. Zero front & scatter A */
    memset(M, 0, (size_t)F * ld * sizeof(double));
    for (i = 0; i < sn->nscat; ++i)
    {
        const HyperluMFScat *sc = &sn->scats[i];
        M[sc->dst] = ax[sc->ax_pos];
    }

    /* 3. Extend-Add children CBs into front M (AVX2 contiguous runs) */
    for (ci = 0; ci < sn->nchild; ++ci)
    {
        const HyperluMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
        const double *cb = ch->spine_cb ? ch->spine_cb : cb_stack + ch->cb_offset;
        mf_extend_add_rows(M, ld, cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
    }

    if (bs == 1 && m > 0 && m < 8)
    {
        double *out = sn->spine_cb ? sn->spine_cb : cb_stack + sn->cb_offset;
        return mf_single_pivot(ctx, sn, M, ld, out, check_stab, sing_row);
    }

    /* 4. Factorize panel [D U; L] and copy to permanent storage */
    rc = mf_panel_and_copy(ctx, p, sn, M, ld, ax, check_stab, sing_row);
    if (rc != HYPERLU_OK) return rc;

    /* 5. Update last-panel CB [bs..F) x [bs..F) & push CB to stack */
    if (m > 0)
    {
        _uint_t last_b0 = mf_cb_begin(bs, m);
        double *out = sn->spine_cb ? sn->spine_cb : cb_stack + sn->cb_offset;
        mf_finish_cb(M, ld, sn, last_b0, out, 0, m);
    }
    return HYPERLU_OK;
}

/* Assemble & panel-factor a spine node (called on thread 0; children CBs already ready) */
static int mf_spine_assemble_and_panel(
    HyperLUContext *ctx,
    HyperluMFPlan *p,
    _uint_t s,
    const double *ax,
    int check_stab,
    double **out_M,
    _uint_t *out_ld,
    _uint_t *out_last_b0)
{
    HyperluMFSN *sn = &p->sns[s];
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = (F + 3U) & ~3U;
    double *M = p->front_bufs[0];
    _uint_t ci, i;
    int rc;

    memset(M, 0, (size_t)F * ld * sizeof(double));
    for (i = 0; i < sn->nscat; ++i)
    {
        const HyperluMFScat *sc = &sn->scats[i];
        M[sc->dst] = ax[sc->ax_pos];
    }
    for (ci = 0; ci < sn->nchild; ++ci)
    {
        const HyperluMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
        mf_extend_add_rows(M, ld, ch->spine_cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
    }

    rc = mf_panel_and_copy(ctx, p, sn, M, ld, ax, check_stab, &p->par_sing_row);
    if (rc != HYPERLU_OK) return rc;
    *out_M = M;
    *out_ld = ld;
    *out_last_b0 = mf_cb_begin(bs, m);
    return HYPERLU_OK;
}

static inline int mf_barrier_wait(HyperluMFPlan *p, int threads)
{
    return hyperlu_front_barrier(&p->par_barrier_cnt, &p->par_barrier_gen, threads, &p->par_error);
}

/* ============================================================================
 * Public Entry Points: Serial & Parallel Multifrontal Factorize + Solve
 * ============================================================================ */

/* Rank-one modification of a fixed-pivot LU. At pivot k the remaining
 * perturbation is x*y'. For the old column l and updated pivot row u',
 * beta = y[k]/d', x_tail -= l*x[k], l += beta*x_tail, y_tail -= beta*u'.
 * The Schur perturbation is again an outer product (see C10-012).
 * Process L by rows, consuming each old multiplier before overwriting it. */
static inline int mf_rank_lower(double *l, _uint_t count, double *x,
                                const double *beta, _uint_t row)
{
    double v = x[row];
    for (_uint_t k = 0; k < count; ++k)
    {
        v -= l[k] * x[k];
        l[k] += beta[k] * v;
        if (!isfinite(l[k])) return 0;
    }
    x[row] = v;
    return isfinite(v);
}

static inline int mf_rank_upper(double *__restrict u, double *__restrict y,
                                _uint_t n, double alpha, double beta)
{
    int valid = 1;
    for (_uint_t j = 0; j < n; ++j)
    {
        u[j] += alpha * y[j];
        y[j] -= beta * u[j];
        valid &= isfinite(u[j]) & isfinite(y[j]);
    }
    return valid;
}

/* Each trailing row is independent, unlike the pivot sequence. Keep
 * unit-stride streams and accumulate the finite check as a reduction. */
static inline int mf_rank_add(double *__restrict out, const double *__restrict y,
                              _uint_t n, double alpha)
{
    int valid = 1;
    for (_uint_t j=0; j<n; ++j)
    {
        out[j] += alpha * y[j];
        valid &= isfinite(out[j]);
    }
    return valid;
}

/* An absolute slot change is one sparse outer product. Exact signed
 * rectangles (including a two-terminal conductance stamp) need only one
 * product. Never round nearly matching differences into a rectangle. */
typedef struct MFTerm
{
    _uint_t owner, row, col;
    double delta;
} MFTerm;

typedef struct MFProduct
{
    _uint_t owner;
    size_t count;
    MFTerm terms[MF_EDIT_LIMIT];
} MFProduct;

static _uint_t mf_global_step(const HyperluMFSN *sn, _uint_t i)
{
    return i < sn->bs ? sn->s0 + i : sn->cols[i-sn->bs];
}

static _uint_t mf_local_step(const HyperluMFSN *sn, _uint_t step)
{
    if (step >= sn->s0 && step-sn->s0 < sn->bs) return step-sn->s0;
    for (_uint_t i=0; i<sn->m; ++i)
        if (sn->cols[i] == step) return sn->bs+i;
    return HYPERLU_EMPTY;
}

/* Pack disjoint signed rectangles first. Leftovers sharing a row can
 * share one product as well. The actual stored deltas are authoritative.
 * When a support cannot be embedded in the earliest front, replay. */
static size_t mf_compile_products(const HyperluMFPlan *p, MFProduct *out)
{
    MFTerm terms[MF_EDIT_LIMIT];
    unsigned used = 0;
    size_t n = p->rank_count, count = 0;
    for (size_t i=0; i<n; ++i)
    {
        _uint_t offset = p->task[p->rank_pos[i]];
        _uint_t owner = mf_rank_owner(p, offset);
        const HyperluMFSN *sn = p->sns + owner;
        const HyperluMFScat *sc = p->scat_pool + offset;
        _uint_t ld = (sn->bs + sn->m + 3U) & ~3U;
        terms[i] = (MFTerm){owner, mf_global_step(sn, sc->dst / ld),
                           mf_global_step(sn, sc->dst % ld), p->rank_delta[i]};
    }
    for (size_t i=0; i<n; ++i)
    {
        if (used & (1u<<i)) continue;
        if (count == MF_RANK_LIMIT) return 0;
        MFProduct *g = out + count++;
        g->terms[0] = terms[i];
        g->count = 1;
        used |= 1u<<i;
        for (size_t j=i+1; j<n && g->count==1; ++j)
        {
            if ((used & (1u<<j)) || terms[j].row != terms[i].row ||
                terms[j].delta != -terms[i].delta) continue;
            for (size_t k=i+1; k<n && g->count==1; ++k)
            {
                if ((used & (1u<<k)) || terms[k].col != terms[i].col ||
                    terms[k].delta != -terms[i].delta) continue;
                for (size_t l=i+1; l<n; ++l)
                {
                    if ((used & (1u<<l)) || terms[l].row != terms[k].row ||
                        terms[l].col != terms[j].col || terms[l].delta != terms[i].delta)
                        continue;
                    g->terms[1]=terms[j]; g->terms[2]=terms[k]; g->terms[3]=terms[l];
                    g->count=4;
                    used |= (1u<<j) | (1u<<k) | (1u<<l);
                    break;
                }
            }
        }
        if (g->count==1)
            for (size_t j=i+1; j<n; ++j)
                if (!(used & (1u<<j)) && terms[j].row == terms[i].row)
                {
                    g->terms[g->count++] = terms[j];
                    used |= 1u<<j;
                }
        g->owner = terms[i].owner;
        for (size_t j=1; j<g->count; ++j)
            if (g->terms[j].owner < g->owner) g->owner = g->terms[j].owner;
        for (size_t j=0; j<g->count; ++j)
        {
            MFTerm *t = g->terms + j;
            t->row = mf_local_step(p->sns + g->owner,t->row);
            t->col = mf_local_step(p->sns + g->owner,t->col);
            if (t->row == HYPERLU_EMPTY || t->col == HYPERLU_EMPTY) return 0;
        }
    }
    return count;
}

/* The front workspace is idle during a rank update. Its F^2 + 16
 * doubles cover two alternating pairs of F-vectors plus beta. */
static int mf_rank_one(HyperLUContext *ctx, HyperluMFPlan *p, MFProduct *g)
{
    _uint_t s = g->owner;
    const HyperluMFSN *owner = p->sns + s;
    /* F is the largest front width in the plan. The stack bound follows
     * from F^2 + 16 >= 5F for every positive integer F. */
    size_t width = p->max_front_d / 5;
    double *x = p->front_bufs[0], *y = x + width;
    double *nx = y + width, *ny = nx + width, *beta = ny + width;
    memset(x, 0, (owner->bs + owner->m) * sizeof(double));
    memset(y, 0, (owner->bs + owner->m) * sizeof(double));
    MFTerm *t = g->terms;
    if (g->count == 1)
    {
        x[t[0].row] = t[0].delta;
        y[t[0].col] = 1;
    }
    else if (g->count == 4 && t[0].row != t[2].row)
    {
        x[t[0].row] = t[0].delta;
        x[t[2].row] = -t[0].delta;
        y[t[0].col] = 1;
        y[t[1].col] = -1;
    }
    else
    {
        x[t[0].row] = 1;
        for (size_t j=0; j<g->count; ++j) y[t[j].col] = t[j].delta;
    }
    for (;;)
    {
        HyperluMFSN *sn = p->sns + s;
        _uint_t b = sn->bs, m = sn->m;
        for (_uint_t k=0; k<b; ++k)
        {
            double *row = sn->D + (size_t)k * sn->bs_ld;
            if (!mf_rank_lower(row, k, x, beta, k)) return 0;
            double d = row[k] + x[k]*y[k];
            /* Reject cancellation, large growth and non-finite arithmetic.
             * The caller reassembles the entire marked closure on rejection. */
            if (!isfinite(d) || d == 0 || fabs(d-row[k]) > 0.25*fabs(row[k])) return 0;
            double inv = 1.0/d;
            beta[k] = y[k]*inv;
            if (!isfinite(inv) || !isfinite(beta[k])) return 0;
            row[k] = d;
            ctx->diag_inv[sn->s0+k] = inv;
            if (!mf_rank_upper(row+k+1, y+k+1, b-k-1, x[k], beta[k])) return 0;
            if (m && !mf_rank_upper(sn->U+(size_t)k*m, y+b, m, x[k], beta[k])) return 0;
        }
        for (_uint_t i=0; i<m; ++i)
            if (!mf_rank_lower(sn->L+(size_t)i*sn->bs_ld, b, x, beta, b+i)) return 0;

        /* Persistent contributions must match the new factors even when
         * the next call takes the ordinary cached replay path. */
        if (sn->spine_cb)
        {
            for (_uint_t i=0; i<m; ++i)
                if (!mf_rank_add(sn->spine_cb + (size_t)i*sn->m_ld, y+b, m, x[b+i])) return 0;
        }
        /* A merged product includes direct input terms owned by later
         * fronts. They travel in x*y but must NOT enter a child's saved
         * contribution: the parent will scatter them again on replay. */
        for (size_t j=0; j<g->count; ++j)
        {
            if (t[j].owner <= s) continue;
            if (t[j].row < b || t[j].col < b || sn->parent == HYPERLU_EMPTY) return 0;
            _uint_t r = t[j].row-b, c = t[j].col-b;
            if (sn->spine_cb)
            {
                double *slot = sn->spine_cb + (size_t)r * sn->m_ld + c;
                *slot -= t[j].delta;
                if (!isfinite(*slot)) return 0;
            }
            t[j].row = sn->rel[r];
            t[j].col = sn->rel[c];
        }
        if (!m || sn->parent == HYPERLU_EMPTY) return 1;
        s = sn->parent;
        size_t len = p->sns[s].bs + p->sns[s].m;
        memset(nx, 0, len*sizeof(double));
        memset(ny, 0, len*sizeof(double));
        for (_uint_t j=0; j<m; ++j)
        {
            nx[sn->rel[j]] = x[b+j];
            ny[sn->rel[j]] = y[b+j];
        }
        double *tmp = x; x = nx; nx = tmp;
        tmp = y; y = ny; ny = tmp;
    }
}

int hyperlu_mf_factor_serial(HyperLUContext *ctx, const _double_t *ax)
{
    HyperluMFPlan *p = (HyperluMFPlan *)ctx->mf_plan;
    _uint_t i;
    int rc;
    int check_stab = ctx->par_check_piv_stab;
    if (!p) return HYPERLU_ERR_NOT_ANALYZED;

    int track = p->previous && ctx->cfg[24] > 0;
    int eligible = track && ctx->mf_snapshot_valid && ctx->mf_dirty && !check_stab;
    /* Both the snapshot and factors are provisional until every pivot passes. */
    ctx->mf_snapshot_valid = 0;
    int local = eligible && mf_mark_updates(p, ax, ctx->nnz);
    p->partial_replay = local && p->checkpoint_pool;
    rc = mf_ensure_worker_bufs(p, 0, p->max_sub_cb, p->max_front_d);
    if (rc != HYPERLU_OK) return rc;

    p->par_ax = ax;
    p->par_error = HYPERLU_OK;
    p->par_sing_row = 0;

    p->rank_used = 0;
    MFProduct products[MF_RANK_LIMIT];
    size_t ranks = local && p->rank_enabled && ctx->cfg[26] > 0 &&
                   p->rank_count && p->rank_count <= MF_EDIT_LIMIT ?
                   mf_compile_products(p, products) : 0;
    if (!local || p->rank_steps + ranks > MF_RANK_REFRESH)
    {
        local = p->partial_replay = 0;
        p->rank_steps = 0;
    }
    else if (ranks)
    {
        size_t j = 0;
        for (; j < ranks; ++j)
            if (!mf_rank_one(ctx, p, products+j)) break;
        if (j == ranks)
        {
            p->rank_used = (int)j;
            p->rank_steps += j;
            goto commit_snapshot;
        }
        /* Every touched node is marked. Ordinary replay discards partial
         * writes and can still reuse unchanged siblings. */
    }

    /* Run all coarse subtrees */
    for (i = 0; i < p->n_subtrees; ++i)
    {
        _uint_t s = p->subtrees[i];
        if (local && !p->changed[s]) continue;
        rc = mf_run_subtree(ctx, p, s, 0, ax, check_stab, &p->par_sing_row);
        if (rc != HYPERLU_OK) { ctx->stat[18] = (double)p->par_sing_row; return rc; }
    }

    /* Run spine nodes in exact postorder */
    for (i = 0; i < p->n_spine; ++i)
    {
        _uint_t s = p->spine_order[i];
        HyperluMFSN *sn = &p->sns[s];
        double *M = NULL;
        _uint_t ld = 0, last_b0 = 0;
        if (local && !p->changed[s]) continue;
        rc = mf_spine_assemble_and_panel(ctx, p, s, ax, check_stab, &M, &ld, &last_b0);
        if (rc != HYPERLU_OK) { ctx->stat[18] = (double)p->par_sing_row; return rc; }
        if (sn->m > 0)
            mf_finish_cb(M, ld, sn, last_b0, sn->spine_cb, 0, sn->m);
    }

commit_snapshot:
    if (track)
    {
        if (!local) memcpy(p->previous, ax, ctx->nnz * sizeof(double));
        ctx->mf_snapshot_valid = 1;
    }
    ctx->det_valid = 0;
    ctx->stat[15] += 1.0;
    return HYPERLU_OK;
}

/* Vectorized extend-add over rows [r0..r1) of child contribution block cb (cm x cld) into front M (ld).
 * Detects contiguous runs in rel[j] so dense supernodal overlaps run at full AVX2 speed.
 * Safe to parallelize over r because rel[r] is strictly injective (distinct destination rows!). */
#if defined(HYPERLU_MF_CAN_AVX512)
__attribute__((target("avx512f")))
static void mf_extend_add_rows_avx512(
    double * __restrict M,
    _uint_t ld,
    const double * __restrict cb,
    _uint_t cld,
    const _uint_t * __restrict rel,
    _uint_t cm,
    _uint_t r0,
    _uint_t r1)
{
    _uint_t r, j;
    for (r = r0; r < r1; ++r)
    {
        double * __restrict dst = M + (size_t)rel[r] * ld;
        const double * __restrict src = cb + (size_t)r * cld;
        j = 0;
        while (j + 7 < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 7] == q + 7)
            {
                __m512d dv = _mm512_loadu_pd(dst + q);
                __m512d sv = _mm512_loadu_pd(src + j);
                _mm512_storeu_pd(dst + q, _mm512_add_pd(dv, sv));
                j += 8;
            }
            else if (rel[j + 3] == q + 3)
            {
                __m256d dv = _mm256_loadu_pd(dst + q);
                __m256d sv = _mm256_loadu_pd(src + j);
                _mm256_storeu_pd(dst + q, _mm256_add_pd(dv, sv));
                j += 4;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
        while (j + 3 < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 3] == q + 3)
            {
                __m256d dv = _mm256_loadu_pd(dst + q);
                __m256d sv = _mm256_loadu_pd(src + j);
                _mm256_storeu_pd(dst + q, _mm256_add_pd(dv, sv));
                j += 4;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
        for (; j < cm; ++j)
            dst[rel[j]] += src[j];
    }
}
#endif

static inline void mf_extend_add_rows(
    double * __restrict M,
    _uint_t ld,
    const double * __restrict cb,
    _uint_t cld,
    const _uint_t * __restrict rel,
    _uint_t cm,
    _uint_t r0,
    _uint_t r1)
{
    _uint_t r, j;
#if defined(HYPERLU_MF_CAN_AVX512)
    if (mf_use_avx512f() && cm >= 8U)
    {
        mf_extend_add_rows_avx512(M, ld, cb, cld, rel, cm, r0, r1);
        return;
    }
#endif
    for (r = r0; r < r1; ++r)
    {
        double * __restrict dst = M + (size_t)rel[r] * ld;
        const double * __restrict src = cb + (size_t)r * cld;
        j = 0;
#if defined(__AVX2__)
        while (j + 3 < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 3] == q + 3)
            {
                __m256d dv = _mm256_loadu_pd(dst + q);
                __m256d sv = _mm256_loadu_pd(src + j);
                _mm256_storeu_pd(dst + q, _mm256_add_pd(dv, sv));
                j += 4;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
#elif defined(__SSE2__)
        while (j + 1 < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 1] == q + 1)
            {
                __m128d dv = _mm_loadu_pd(dst + q);
                __m128d sv = _mm_loadu_pd(src + j);
                _mm_storeu_pd(dst + q, _mm_add_pd(dv, sv));
                j += 2;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
#endif
        for (; j < cm; ++j)
            dst[rel[j]] += src[j];
    }
}

/* Child columns are sorted in global step order, so rel is increasing. */
static inline _uint_t mf_front_row_start(const _uint_t *rel, _uint_t end, _uint_t row)
{
    _uint_t lo = 0;
    while (lo < end)
    {
        _uint_t mid = lo + (end - lo) / 2;
        if (rel[mid] < row) lo = mid + 1;
        else end = mid;
    }
    return lo;
}

static void mf_assemble_spine_rows(const HyperluMFPlan *p, const HyperluMFSN *sn,
                                   double *M, _uint_t ld, const double *ax,
                                   _uint_t begin, _uint_t end)
{
    if (begin == end) return;
    memset(M + (size_t)begin * ld, 0, (size_t)(end - begin) * ld * sizeof(double));

    /* Scatter entries were collected in reverse input row order. */
    _uint_t lo = 0, hi = sn->nscat;
    while (lo < hi)
    {
        _uint_t mid = lo + (hi - lo) / 2;
        if (sn->scats[mid].dst >= (size_t)end * ld) lo = mid + 1;
        else hi = mid;
    }
    for (; lo < sn->nscat && sn->scats[lo].dst >= (size_t)begin * ld; ++lo)
    {
        const HyperluMFScat *sc = &sn->scats[lo];
        M[sc->dst] = ax[sc->ax_pos];
    }

    /* Keep the previous accumulation order for each destination row. */
    for (int large = 1; large >= 0; --large)
    {
        for (_uint_t ci = 0; ci < sn->nchild; ++ci)
        {
            const HyperluMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
            if (!ch->m || (ch->m >= 32U) != large) continue;
            _uint_t r0 = mf_front_row_start(ch->rel, ch->m, begin);
            _uint_t r1 = mf_front_row_start(ch->rel, ch->m, end);
            if (r0 < r1)
                mf_extend_add_rows(M, ld, ch->spine_cb, ch->m_ld, ch->rel, ch->m, r0, r1);
        }
    }
}

static inline int mf_spine_is_small(const HyperluMFSN *sn)
{
    return sn->self_flops < 5.0e5 || sn->bs + sn->m < 96U;
}

static void mf_factor_small_spine(HyperLUContext *ctx, HyperluMFPlan *p, HyperluMFSN *sn,
                                  const double *ax, int check_stab)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = (F + 3U) & ~3U;
    double *M = p->front_bufs[0];
    _uint_t ci, r;
    int rc;
    memset(M, 0, (size_t)F * ld * sizeof(double));
    for (r = 0; r < sn->nscat; ++r)
    {
        const HyperluMFScat *sc = &sn->scats[r];
        M[sc->dst] = ax[sc->ax_pos];
    }
    for (ci = 0; ci < sn->nchild; ++ci)
    {
        const HyperluMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
        mf_extend_add_rows(M, ld, ch->spine_cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
    }
    rc = mf_panel_and_copy(ctx, p, sn, M, ld, ax, check_stab, &p->par_sing_row);
    if (rc != HYPERLU_OK)
    {
        int exp = HYPERLU_OK;
        __atomic_compare_exchange_n(&p->par_error, &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    else if (m > 0)
    {
        _uint_t last_b0 = mf_cb_begin(bs, m);
        mf_finish_cb(M, ld, sn, last_b0, sn->spine_cb, 0, m);
    }
}

void hyperlu_mf_worker_entry(HyperLUContext *ctx, int tid)
{
    HyperluMFPlan *p = (HyperluMFPlan *)ctx->mf_plan;
    int n_act = ctx->workers_active;
    int check_stab = ctx->par_check_piv_stab;
    const double *ax = p->par_ax;
    _uint_t i;

    if (mf_ensure_worker_bufs(p, tid, p->max_sub_cb, p->max_front_d) != HYPERLU_OK)
    {
        int exp = HYPERLU_OK;
        __atomic_compare_exchange_n(&p->par_error, &exp, HYPERLU_ERR_OOM, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    mf_barrier_wait(p, n_act);

    /* Phase 1: Lock-free coarse LPT subtrees (ZERO mutexes, L2-hot CB stacks!) */
    for (;;)
    {
        int idx;
        _uint_t s;
        _uint_t sing_row = 0;
        int rc;
        if (__atomic_load_n(&p->par_error, __ATOMIC_RELAXED) != HYPERLU_OK) break;
        idx = __atomic_fetch_add(&p->par_next_sub, 1, __ATOMIC_RELAXED);
        if (idx >= (int)p->n_subtrees) break;
        s = p->subtrees[idx];
        rc = mf_run_subtree(ctx, p, s, tid, ax, check_stab, &sing_row);
        if (rc != HYPERLU_OK)
        {
            int exp = HYPERLU_OK;
            if (__atomic_compare_exchange_n(&p->par_error, &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                p->par_sing_row = sing_row;
            break;
        }
    }

    /* Phase 2: Collaborative spine supernodes — parallel memset, extend-add, TRSM, DGEMM, and extract! */
    for (i = 0; i < p->n_spine; ++i)
    {
        _uint_t s = p->spine_order[i];
        HyperluMFSN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m, F = bs + m;
        _uint_t ld = (F + 3U) & ~3U;
        double *M = p->front_bufs[0];
        const _uint_t PB = 32U;
        _uint_t b0;

        /* Wait for Phase 1 / previous spine node's CB copy */
        if (mf_barrier_wait(p, n_act)) break;

        /* Consecutive small fronts share the same worker and scratch buffer. */
        if (mf_spine_is_small(sn))
        {
            do
            {
                if (tid == 0 && __atomic_load_n(&p->par_error, __ATOMIC_RELAXED) == HYPERLU_OK)
                    mf_factor_small_spine(ctx, p, sn, ax, check_stab);
                if (i + 1 == p->n_spine) break;
                sn = &p->sns[p->spine_order[i + 1]];
                if (!mf_spine_is_small(sn)) break;
                ++i;
            } while (1);
            continue;
        }

        /* Each worker owns one row range for zeroing, scatter and extend-add. */
        _uint_t row_begin = (_uint_t)(((size_t)tid * F) / n_act);
        _uint_t row_end = (_uint_t)(((size_t)(tid + 1) * F) / n_act);
        mf_assemble_spine_rows(p, sn, M, ld, ax, row_begin, row_end);

        /* Parallel DGETRF-style blocked panel LU across ALL active threads:
         *   1. tid==0 factors ONLY the tiny diagonal block D11 [b0..b1) x [b0..b1).
         *   2. ALL threads solve L21 [b1..F, b0..b1) AND U12 [b0..b1, b1..F) in ONE
         *      barrier-free step (disjoint writes!).
         *   3. ALL threads execute AVX-512F/AVX2 DGEMM on [b1..F) x [b1..F). */
        for (b0 = 0; b0 < bs; b0 += PB)
        {
            _uint_t b1 = b0 + PB;
            if (b1 > bs) b1 = bs;

            /* Ensure assembly / previous panel DGEMM is complete before thread 0 factors D11 */
            if (mf_barrier_wait(p, n_act)) break;

            if (tid == 0)
            {
                double *diag_inv = ctx->diag_inv;
                _uint_t b;
                for (b = b0; b < b1; ++b)
                {
                    double piv = M[(size_t)b * ld + b];
                    double apiv = fabs(piv), inv;
                    if (check_stab)
                    {
                        double rmax = apiv;
                        _uint_t c;
                        for (c = b + 1; c < b1; ++c)
                        {
                            double av = fabs(M[(size_t)b * ld + c]);
                            if (av > rmax) rmax = av;
                        }
                        if (apiv == 0.0 || apiv < 1e-12 * rmax)
                        {
                            int exp = HYPERLU_OK;
                            if (__atomic_compare_exchange_n(&p->par_error, &exp, HYPERLU_ERR_NUM_SINGULAR, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                                p->par_sing_row = ctx->row_perm[sn->s0 + b];
                            break;
                        }
                    }
                    else if (apiv == 0.0)
                    {
                        int exp = HYPERLU_OK;
                        if (__atomic_compare_exchange_n(&p->par_error, &exp, HYPERLU_ERR_NUM_SINGULAR, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                            p->par_sing_row = ctx->row_perm[sn->s0 + b];
                        break;
                    }
                    if (hyperlu_is_bad_double(piv))
                    {
                        int exp = HYPERLU_OK;
                        if (__atomic_compare_exchange_n(&p->par_error, &exp, HYPERLU_ERR_ABNORMAL_VAL, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                            p->par_sing_row = ctx->row_perm[sn->s0 + b];
                        break;
                    }
                    inv = 1.0 / piv;
                    diag_inv[sn->s0 + b] = inv;
                    {
                        const double *u_row = M + (size_t)b * ld;
                        _uint_t r;
                        for (r = b + 1; r < b1; ++r)
                        {
                            double *mr = M + (size_t)r * ld;
                            double lval = mr[b] * inv;
                            mr[b] = lval;
                            if (lval != 0.0)
                            {
                                _uint_t c;
                                for (c = b + 1; c < b1; ++c)
                                    mr[c] -= lval * u_row[c];
                            }
                        }
                    }
                }
            }

            if (mf_barrier_wait(p, n_act)) break;

            if (b1 < F)
            {
                _uint_t ncol = F - b1;
                const double *diag_inv = ctx->diag_inv;
                /* 2a. Parallel L21 solve: M[r, b0..b1) *= U11^{-1} (disjoint rows per thread!) */
                {
                    _uint_t r0 = b1 + ((_uint_t)tid * ncol) / (_uint_t)n_act;
                    _uint_t r1 = b1 + ((_uint_t)(tid + 1) * ncol) / (_uint_t)n_act;
                    _uint_t r, b;
                    for (r = r0; r < r1; ++r)
                    {
                        double *mr = M + (size_t)r * ld;
                        for (b = b0; b < b1; ++b)
                        {
                            double lval = mr[b] * diag_inv[sn->s0 + b];
                            mr[b] = lval;
                            if (lval != 0.0)
                            {
                                const double *u_row = M + (size_t)b * ld;
                                _uint_t c;
                                for (c = b + 1; c < b1; ++c)
                                    mr[c] -= lval * u_row[c];
                            }
                        }
                    }
                }
                /* 2b. Parallel U12 solve: M[b0..b1, c0..c1) = L11^{-1} * M[b0..b1, c0..c1) (disjoint cols!) */
                {
                    _uint_t nblk16 = (ncol + 15U) / 16U;
                    _uint_t c0 = b1 + (((_uint_t)tid * nblk16) / (_uint_t)n_act) * 16U;
                    _uint_t c1 = b1 + (((_uint_t)(tid + 1) * nblk16) / (_uint_t)n_act) * 16U;
                    if (c0 > F) c0 = F;
                    if (c1 > F) c1 = F;
                    if (c0 < c1)
                    {
#if defined(HYPERLU_MF_CAN_AVX512)
                        if (mf_use_avx512f())
                            mf_trsm_u12_avx512(M, ld, b0, b1, c0, c1);
                        else
#endif
                        {
                            _uint_t b, r;
                            for (b = b0; b < b1; ++b)
                            {
                                const double *u_b = M + (size_t)b * ld;
                                for (r = b + 1; r < b1; ++r)
                                {
                                    double lval = M[(size_t)r * ld + b];
                                    double *u_r = M + (size_t)r * ld;
                                    _uint_t c = c0;
                                    if (lval == 0.0) continue;
#if defined(__AVX2__) && defined(__FMA__)
                                    {
                                        __m256d lv = _mm256_set1_pd(lval);
                                        for (; c + 7 < c1; c += 8)
                                        {
                                            __m256d v0 = _mm256_loadu_pd(u_r + c);
                                            __m256d v1 = _mm256_loadu_pd(u_r + c + 4);
                                            v0 = _mm256_fnmadd_pd(lv, _mm256_loadu_pd(u_b + c), v0);
                                            v1 = _mm256_fnmadd_pd(lv, _mm256_loadu_pd(u_b + c + 4), v1);
                                            _mm256_storeu_pd(u_r + c, v0);
                                            _mm256_storeu_pd(u_r + c + 4, v1);
                                        }
                                    }
#elif defined(__SSE2__)
                                    {
                                        __m128d lv = _mm_set1_pd(lval);
                                        for (; c + 3 < c1; c += 4)
                                        {
                                            __m128d v0 = _mm_loadu_pd(u_r + c);
                                            __m128d v1 = _mm_loadu_pd(u_r + c + 2);
                                            v0 = _mm_sub_pd(v0, _mm_mul_pd(lv, _mm_loadu_pd(u_b + c)));
                                            v1 = _mm_sub_pd(v1, _mm_mul_pd(lv, _mm_loadu_pd(u_b + c + 2)));
                                            _mm_storeu_pd(u_r + c, v0);
                                            _mm_storeu_pd(u_r + c + 2, v1);
                                        }
                                    }
#endif
                                    for (; c < c1; ++c) u_r[c] -= lval * u_b[c];
                                }
                            }
                        }
                        if (check_stab)
                        {
                            _uint_t b, c;
                            for (b = b0; b < b1; ++b)
                            {
                                double apiv = fabs(M[(size_t)b * ld + b]);
                                double thr = apiv * 1e12;
                                const double *u_b = M + (size_t)b * ld;
                                for (c = c0; c < c1; ++c)
                                {
                                    if (fabs(u_b[c]) > thr)
                                    {
                                        int exp = HYPERLU_OK;
                                        if (__atomic_compare_exchange_n(&p->par_error, &exp, HYPERLU_ERR_NUM_SINGULAR, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                                            p->par_sing_row = ctx->row_perm[sn->s0 + b];
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                if (mf_barrier_wait(p, n_act)) break;

                /* Parallel DGEMM: split rows [b1..F) in chunks of 6 (matches AVX-512F 6x24 micro-kernel!) */
                {
                    _uint_t nrow = F - b1;
                    _uint_t blk = 4U;
#if defined(HYPERLU_MF_CAN_AVX512)
                    if (mf_use_avx512f()) blk = 6U;
#endif
                    _uint_t nblk = (nrow + blk - 1U) / blk;
                    _uint_t r0 = (((_uint_t)tid * nblk) / (_uint_t)n_act) * blk;
                    _uint_t r1 = (((_uint_t)(tid + 1) * nblk) / (_uint_t)n_act) * blk;
                    if (r0 > nrow) r0 = nrow;
                    if (r1 > nrow) r1 = nrow;
                    if (r0 < r1)
                    {
                        if (b1 == bs)
                            mf_finish_cb(M, ld, sn, b0, sn->spine_cb, r0, r1);
                        else
                            mf_dgemm_sub(M + (size_t)b1 * ld + b1, ld,
                                         M + (size_t)b1 * ld + b0, ld,
                                         M + (size_t)b0 * ld + b1, ld,
                                         r0, r1, 0, ncol, b1 - b0);
                    }
                }
            }
        }

        /* Parallel extraction of permanent D, U, L after final panel completes */
        if (mf_barrier_wait(p, n_act)) break;
        {
            _uint_t r;
            if (tid == 0)
            {
                for (r = 0; r < bs; ++r)
                    memcpy(sn->D + (size_t)r * sn->bs_ld, M + (size_t)r * ld, (size_t)bs * sizeof(double));
            }
            if (m > 0)
            {
                _uint_t u0 = ((_uint_t)tid * bs) / (_uint_t)n_act;
                _uint_t u1 = ((_uint_t)(tid + 1) * bs) / (_uint_t)n_act;
                _uint_t l0 = ((_uint_t)tid * m) / (_uint_t)n_act;
                _uint_t l1 = ((_uint_t)(tid + 1) * m) / (_uint_t)n_act;
                for (r = u0; r < u1; ++r)
                    memcpy(sn->U + (size_t)r * sn->m, M + (size_t)r * ld + bs, (size_t)m * sizeof(double));
                for (r = l0; r < l1; ++r)
                    memcpy(sn->L + (size_t)r * sn->bs_ld, M + (size_t)(bs + r) * ld, (size_t)bs * sizeof(double));
            }
        }
    }
}

int hyperlu_mf_factor_parallel(HyperLUContext *ctx, const _double_t *ax, int threads)
{
    HyperluMFPlan *p = (HyperluMFPlan *)ctx->mf_plan;
    if (!p) return HYPERLU_ERR_NOT_ANALYZED;

    p->partial_replay = 0;
    p->par_ax = ax;
    p->par_next_sub = 0;
    p->par_barrier_cnt = 0;
    p->par_barrier_gen = 0;
    p->par_error = HYPERLU_OK;
    p->par_sing_row = 0;
    ctx->active_threads = threads;

    hyperlu_parallel_dispatch(ctx, HYPERLU_JOB_MF_REAL);
    if (p->par_error != HYPERLU_OK)
    {
        ctx->stat[18] = (double)p->par_sing_row;
        return p->par_error;
    }

    ctx->det_valid = 0;
    ctx->stat[15] += 1.0;
    return HYPERLU_OK;
}

/* ============================================================================
 * Hybrid Parallel Triangular Solve (CKTSO TCAD'25 + SubtreeLU style)
 *   - Independent subtrees execute lock-free in parallel, accumulating only
 *     their boundary updates into compact per-worker spine accumulators.
 *   - Large spine supernodes split L rows (forward) / U rows (backward) across
 *     all active threads using AVX-512F/AVX2 dot products.
 * ============================================================================ */

static int mf_ensure_solve_acc(HyperluMFPlan *p, int n_threads)
{
    size_t count = p->solve_n_sp_rows ? p->solve_n_sp_rows : 1;
    for (int t = p->solve_acc_count; t < n_threads; ++t)
    {
        p->solve_acc[t] = (double *)calloc(count, sizeof(double));
        if (!p->solve_acc[t]) return HYPERLU_ERR_OOM;
        p->solve_acc_count = t + 1;
    }
    return HYPERLU_OK;
}

static int mf_build_solve_plan(HyperluMFPlan *p, int n_threads)
{
    _uint_t n = p->n, s, k, nsp = 0, i;
    _uint_t *sub_cnt, *sub_cur;
    if (p->solve_ready > 0) return mf_ensure_solve_acc(p, n_threads);
    if (p->solve_ready < 0) return HYPERLU_ERR_OOM;
    if (p->n_subtrees < 2) { p->solve_ready = -1; return HYPERLU_ERR_ARGUMENT; }

    p->solve_spine_pos  = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    p->solve_spine_rows = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    p->solve_sub_off    = (_uint_t *)calloc((size_t)p->n_subtrees + 1, sizeof(_uint_t));
    p->solve_sub_sns    = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
    sub_cnt = (_uint_t *)calloc((size_t)p->n_subtrees, sizeof(_uint_t));
    sub_cur = (_uint_t *)malloc((size_t)p->n_subtrees * sizeof(_uint_t));
    if (!p->solve_spine_pos || !p->solve_spine_rows || !p->solve_sub_off ||
        !p->solve_sub_sns || !sub_cnt || !sub_cur)
    {
        free(sub_cnt); free(sub_cur);
        p->solve_ready = -1;
        return HYPERLU_ERR_OOM;
    }

    for (k = 0; k < n; ++k) p->solve_spine_pos[k] = -1;
    for (s = 0; s < p->nsn; ++s)
    {
        const HyperluMFSN *sn = &p->sns[s];
        if (sn->is_spine)
        {
            for (i = 0; i < sn->bs; ++i)
            {
                p->solve_spine_pos[sn->s0 + i] = (_int_t)nsp;
                p->solve_spine_rows[nsp++] = sn->s0 + i;
            }
        }
        else if (sn->subtree_id >= 0 && (_uint_t)sn->subtree_id < p->n_subtrees)
        {
            sub_cnt[sn->subtree_id]++;
        }
    }
    p->solve_n_sp_rows = nsp;
    p->solve_sub_off[0] = 0;
    for (s = 0; s < p->n_subtrees; ++s)
    {
        p->solve_sub_off[s + 1] = p->solve_sub_off[s] + sub_cnt[s];
        sub_cur[s] = p->solve_sub_off[s];
    }
    for (s = 0; s < p->nsn; ++s)
    {
        int sid = p->sns[s].subtree_id;
        if (!p->sns[s].is_spine && sid >= 0 && (_uint_t)sid < p->n_subtrees)
            p->solve_sub_sns[sub_cur[sid]++] = s;
    }
    free(sub_cnt);
    free(sub_cur);

    p->solve_ready = 1;
    return mf_ensure_solve_acc(p, n_threads);
}

static inline double mf_dot_pd(const double * __restrict a, const double * __restrict b, _uint_t len)
{
    _uint_t c = 0;
    double sum = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
    if (len >= 8)
    {
        __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
        for (; c + 7 < len; c += 8)
        {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + c), _mm256_loadu_pd(b + c), acc0);
            acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + c + 4), _mm256_loadu_pd(b + c + 4), acc1);
        }
        acc0 = _mm256_add_pd(acc0, acc1);
        {
            double t[4];
            _mm256_storeu_pd(t, acc0);
            sum = (t[0] + t[1]) + (t[2] + t[3]);
        }
    }
#endif
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}

/* Gather the trailing solution once for a front shared by several rows. */
static inline void mf_solve_front_bwd(const HyperluMFSN *sn, const double *diag_inv,
                                      double *y, double *tmp, size_t capacity)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0;
    int packed = bs > 1 && m >= 8 && m <= capacity;
    if (packed)
    {
        for (_uint_t j = 0; j < m; ++j) tmp[j] = y[sn->cols[j]];
    }
    for (_uint_t r = bs; r > 0;)
    {
        --r;
        const double *ur = m ? sn->U + (size_t)r * sn->m : NULL;
        const double *dr = sn->D + (size_t)r * sn->bs_ld;
        double v = y[s0 + r];
        if (packed)
            v -= mf_dot_pd(ur, tmp, m);
        else
            for (_uint_t j = 0; j < m; ++j) v -= ur[j] * y[sn->cols[j]];
        if (bs - r > 8)
            v -= mf_dot_pd(dr + r + 1, y + s0 + r + 1, bs - r - 1);
        else
            for (_uint_t j = r + 1; j < bs; ++j) v -= dr[j] * y[s0 + j];
        y[s0 + r] = v * diag_inv[s0 + r];
    }
}

static inline int mf_solve_spine_parallel(const HyperluMFSN *sn, int threads)
{
    /* Split only when each worker gets enough panel work to pay for a barrier. */
    return sn->m >= 64 && sn->bs >= 16 &&
           (size_t)sn->m * sn->bs >= (size_t)threads * 4096;
}

void hyperlu_mf_solve_worker_entry(HyperLUContext *ctx, int tid)
{
    HyperluMFPlan *p = (HyperluMFPlan *)ctx->mf_plan;
    int n_act = ctx->active_threads;
    _uint_t n = p->n, nsp = p->solve_n_sp_rows;
    double *y = p->solve_y;
    const double *b = p->solve_b;
    double *x = p->solve_x;
    const double *diag_inv = ctx->diag_inv;
    const _int_t *sp_pos = p->solve_spine_pos;
    double *my_acc = p->solve_acc[tid];
    _uint_t k, i;

    if (tid >= n_act) return;
    double local_tmp[2048];
    double *tmp = local_tmp;
    size_t capacity = sizeof(local_tmp) / sizeof(local_tmp[0]);
    if (p->front_caps[tid] > capacity)
    {
        tmp = p->front_bufs[tid];
        capacity = p->front_caps[tid];
    }

    /* 1. Parallel gather y[k] = b[row_perm[k]] + zero private spine accumulator */
    {
        _uint_t k0 = ((_uint_t)tid * n) / (_uint_t)n_act;
        _uint_t k1 = ((_uint_t)(tid + 1) * n) / (_uint_t)n_act;
        const _uint_t *rp = ctx->row_perm;
        for (k = k0; k < k1; ++k) y[k] = b[rp[k]];
        if (nsp > 0) memset(my_acc, 0, (size_t)nsp * sizeof(double));
    }
    mf_barrier_wait(p, n_act);

    /* 2. Forward L Phase 1: independent subtrees run lock-free in parallel */
    for (;;)
    {
        int idx = __atomic_fetch_add(&p->par_next_sub, 1, __ATOMIC_RELAXED);
        _uint_t p0, p1, q;
        if (idx >= (int)p->n_subtrees) break;
        p0 = p->solve_sub_off[idx];
        p1 = p->solve_sub_off[idx + 1];
        for (q = p0; q < p1; ++q)
        {
            const HyperluMFSN *sn = &p->sns[p->solve_sub_sns[q]];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const double *D = sn->D, *L = sn->L;
            const _uint_t *cols = sn->cols;
            _uint_t r, c;
            if (bs == 1)
            {
                double ys = y[s0];
                for (i = 0; i < m; ++i)
                {
                    _uint_t col = cols[i];
                    _int_t sp = sp_pos[col];
                    if (sp >= 0) my_acc[sp] += L[(size_t)i * bld] * ys;
                    else y[col] -= L[(size_t)i * bld] * ys;
                }
                continue;
            }
            for (r = 0; r < bs; ++r)
            {
                double v = y[s0 + r];
                const double *dr = D + (size_t)r * bld;
                for (c = 0; c < r; ++c) v -= dr[c] * y[s0 + c];
                y[s0 + r] = v;
            }
            for (i = 0; i < m; ++i)
            {
                _uint_t col = cols[i];
                _int_t sp = sp_pos[col];
                double sum = mf_dot_pd(L + (size_t)i * bld, y + s0, bs);
                if (sp >= 0) my_acc[sp] += sum;
                else y[col] -= sum;
            }
        }
    }
    mf_barrier_wait(p, n_act);

    /* 3. Reduce per-worker spine accumulators in parallel across nsp */
    if (nsp > 0)
    {
        _uint_t j0 = ((_uint_t)tid * nsp) / (_uint_t)n_act;
        _uint_t j1 = ((_uint_t)(tid + 1) * nsp) / (_uint_t)n_act;
        const _uint_t *sp_rows = p->solve_spine_rows;
        _uint_t j;
        int t;
        for (j = j0; j < j1; ++j)
        {
            double s = 0.0;
            for (t = 0; t < n_act; ++t) s += p->solve_acc[t][j];
            y[sp_rows[j]] -= s;
        }
    }
    mf_barrier_wait(p, n_act);

    /* 4. Forward L Phase 2: spine nodes in postorder (parallel row split for large fronts) */
    for (i = 0; i < p->n_spine;)
    {
        const HyperluMFSN *sn = &p->sns[p->spine_order[i]];
        _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
        const double *D = sn->D, *L = sn->L;
        const _uint_t *cols = sn->cols;
        if (mf_solve_spine_parallel(sn, n_act))
        {
            if (tid == 0)
            {
                _uint_t r, c;
                for (r = 0; r < bs; ++r)
                {
                    double v = y[s0 + r];
                    const double *dr = D + (size_t)r * bld;
                    for (c = 0; c < r; ++c) v -= dr[c] * y[s0 + c];
                    y[s0 + r] = v;
                }
            }
            mf_barrier_wait(p, n_act);
            {
                _uint_t r0 = ((_uint_t)tid * m) / (_uint_t)n_act;
                _uint_t r1 = ((_uint_t)(tid + 1) * m) / (_uint_t)n_act;
                _uint_t ri;
                for (ri = r0; ri < r1; ++ri)
                    y[cols[ri]] -= mf_dot_pd(L + (size_t)ri * bld, y + s0, bs);
            }
            mf_barrier_wait(p, n_act);
        }
        else
        {
            /* Keep consecutive small fronts on worker zero. */
            do
            {
                if (tid == 0)
                {
                    _uint_t front_bs = sn->bs, start = sn->s0;
                    for (_uint_t r = 0; r < front_bs; ++r)
                    {
                        double v = y[start + r];
                        const double *dr = sn->D + (size_t)r * sn->bs_ld;
                        for (_uint_t c = 0; c < r; ++c) v -= dr[c] * y[start + c];
                        y[start + r] = v;
                    }
                    for (_uint_t ri = 0; ri < sn->m; ++ri)
                        y[sn->cols[ri]] -= mf_dot_pd(sn->L + (size_t)ri * sn->bs_ld, y + start, front_bs);
                }
                if (++i == p->n_spine) break;
                sn = &p->sns[p->spine_order[i]];
            }
            while (!mf_solve_spine_parallel(sn, n_act));
            /* Backward substitution starts with the same small front run. */
            if (i < p->n_spine) mf_barrier_wait(p, n_act);
            continue;
        }
        ++i;
    }

    /* 5. Backward U Phase 1: spine nodes in reverse postorder */
    for (i = p->n_spine; i > 0;)
    {
        const HyperluMFSN *sn = &p->sns[p->spine_order[i - 1]];
        _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m, s0 = sn->s0;
        const double *D = sn->D, *U = sn->U;
        const _uint_t *cols = sn->cols;
        if (mf_solve_spine_parallel(sn, n_act))
        {
            _uint_t r0 = ((_uint_t)tid * bs) / (_uint_t)n_act;
            _uint_t r1 = ((_uint_t)(tid + 1) * bs) / (_uint_t)n_act;
            int packed = r1 - r0 >= 2 && m <= capacity;
            if (packed)
                for (_uint_t j = 0; j < m; ++j) tmp[j] = y[cols[j]];
            for (_uint_t ru = r0; ru < r1; ++ru)
            {
                const double *ur = U + (size_t)ru * uld;
                double sum = 0.0;
                if (packed)
                    sum = mf_dot_pd(ur, tmp, m);
                else
                    for (_uint_t j = 0; j < m; ++j) sum += ur[j] * y[cols[j]];
                y[s0 + ru] -= sum;
            }
            mf_barrier_wait(p, n_act);
            if (tid == 0)
            {
                _int_t r;
                for (r = (_int_t)bs - 1; r >= 0; --r)
                {
                    double v = y[s0 + (_uint_t)r];
                    const double *dr = D + (size_t)r * bld;
                    _uint_t c;
                    for (c = (_uint_t)r + 1; c < bs; ++c) v -= dr[c] * y[s0 + c];
                    y[s0 + (_uint_t)r] = v * diag_inv[s0 + (_uint_t)r];
                }
            }
            mf_barrier_wait(p, n_act);
        }
        else
        {
            do
            {
                if (tid == 0) mf_solve_front_bwd(sn, diag_inv, y, tmp, capacity);
                if (--i == 0) break;
                sn = &p->sns[p->spine_order[i - 1]];
            }
            while (!mf_solve_spine_parallel(sn, n_act));
            mf_barrier_wait(p, n_act);
            continue;
        }
        --i;
    }

    /* Reset atomic counter cleanly using thread 0 before Phase 2? Already reset via separate field?
     * Reuse par_barrier_cnt safely: wait, use par_error as backward subtree counter (initialized to 0)! */
    /* 6. Backward U Phase 2: independent subtrees run lock-free in parallel (spine y[] is read-only!) */
    for (;;)
    {
        int idx = __atomic_fetch_add(&p->par_error, 1, __ATOMIC_RELAXED);
        _uint_t p0, p1, q;
        if (idx >= (int)p->n_subtrees) break;
        p0 = p->solve_sub_off[idx];
        p1 = p->solve_sub_off[idx + 1];
        for (q = p1; q > p0; --q)
        {
            const HyperluMFSN *sn = &p->sns[p->solve_sub_sns[q - 1]];
            mf_solve_front_bwd(sn, diag_inv, y, tmp, capacity);
        }
    }
    mf_barrier_wait(p, n_act);

    /* 7. Parallel scatter x[col_perm[k]] = y[k] */
    {
        _uint_t k0 = ((_uint_t)tid * n) / (_uint_t)n_act;
        _uint_t k1 = ((_uint_t)(tid + 1) * n) / (_uint_t)n_act;
        const _uint_t *cp = ctx->col_perm;
        for (k = k0; k < k1; ++k) x[cp[k]] = y[k];
    }
}

/* Fast dense-supernode forward/backward solve (handles both normal and transpose!) */
int hyperlu_mf_solve_real(HyperLUContext *ctx, const double *b, double *x, int trans)
{
    HyperluMFPlan *p = (HyperluMFPlan *)ctx->mf_plan;
    _uint_t n = ctx->n, k;
    double *y = p->solve_y;
    const double *diag_inv = ctx->diag_inv;
    _uint_t s;

    /* Parallel hybrid solve for large MF matrices (memory-bandwidth bound -> 2x-2.8x on 4 cores!) */
    if (!trans && p->lu_pool_sz >= 600000ULL &&
        ctx->threads_created && ctx->pool_size > 1 && p->n_subtrees >= 2)
    {
        int nt = ctx->pool_size;
        if (nt > 256) nt = 256;
        if (mf_build_solve_plan(p, nt) == HYPERLU_OK && p->solve_ready == 1)
        {
            p->solve_b = b;
            p->solve_x = x;
            p->par_next_sub = 0;
            p->par_error = 0; /* reused as backward subtree work index */
            p->par_barrier_cnt = 0;
            p->par_barrier_gen = 0;
            ctx->active_threads = nt;
            hyperlu_parallel_dispatch(ctx, HYPERLU_JOB_MF_SOLVE_REAL);
            return HYPERLU_OK;
        }
    }

    if (!trans)
    {
        for (k = 0; k < n; ++k) y[k] = b[ctx->row_perm[k]];
        for (s = 0; s < p->nsn; ++s)
        {
            const HyperluMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const double *D = sn->D, *L = sn->L;
            const _uint_t *cols = sn->cols;
            _uint_t r, c, i;
            if (bs == 1)
            {
                double ys = y[s0];
                for (i = 0; i < m; ++i)
                    y[cols[i]] -= L[(size_t)i * bld] * ys;
                continue;
            }
            for (r = 0; r < bs; ++r)
            {
                double v = y[s0 + r];
                const double *dr = D + (size_t)r * bld;
                if (r >= 16) v -= mf_dot_pd(dr, y+s0, r);
                else for (c = 0; c < r; ++c) v -= dr[c] * y[s0 + c];
                y[s0 + r] = v;
            }
            if (m > 0)
            {
                for (i = 0; i < m; ++i)
                {
                    const double *lr = L + (size_t)i * bld;
                    double sum = 0.0;
                    c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    if (bs >= 8)
                    {
                        __m256d acc = _mm256_setzero_pd();
                        for (; c + 3 < bs; c += 4)
                            acc = _mm256_fmadd_pd(_mm256_loadu_pd(lr + c), _mm256_loadu_pd(y + s0 + c), acc);
                        {
                            double tmp[4];
                            _mm256_storeu_pd(tmp, acc);
                            sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
                        }
                    }
#endif
                    for (; c < bs; ++c) sum += lr[c] * y[s0 + c];
                    y[cols[i]] -= sum;
                }
            }
        }
        for (s = p->nsn; s > 0; --s)
        {
            const HyperluMFSN *sn = &p->sns[s - 1];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m, s0 = sn->s0;
            const double *D = sn->D, *U = sn->U;
            const _uint_t *cols = sn->cols;
            _int_t r;
            if (bs == 1)
            {
                double v = y[s0];
                _uint_t i;
                for (i = 0; i < m; ++i) v -= U[i] * y[cols[i]];
                y[s0] = v * diag_inv[s0];
                continue;
            }
            if (m > 0 && bs >= 4 && m <= 2048)
            {
                double ytmp[2048];
                _uint_t i;
                for (i = 0; i < m; ++i) ytmp[i] = y[cols[i]];
                r = (_int_t)bs - 1;
                for (; r >= 3; r -= 4)
                {
                    _uint_t ru0 = (_uint_t)r, ru1 = ru0 - 1, ru2 = ru0 - 2, ru3 = ru0 - 3;
                    const double *u0 = U + (size_t)ru0 * uld;
                    const double *u1 = U + (size_t)ru1 * uld;
                    const double *u2 = U + (size_t)ru2 * uld;
                    const double *u3 = U + (size_t)ru3 * uld;
                    double s0v = 0.0, s1v = 0.0, s2v = 0.0, s3v = 0.0;
                    _uint_t c;
                    i = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    if (m >= 4)
                    {
                        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                        for (; i + 3 < m; i += 4)
                        {
                            __m256d yv = _mm256_loadu_pd(ytmp + i);
                            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(u0 + i), yv, a0);
                            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(u1 + i), yv, a1);
                            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(u2 + i), yv, a2);
                            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(u3 + i), yv, a3);
                        }
                        {
                            double t[4];
                            _mm256_storeu_pd(t, a0); s0v = (t[0] + t[1]) + (t[2] + t[3]);
                            _mm256_storeu_pd(t, a1); s1v = (t[0] + t[1]) + (t[2] + t[3]);
                            _mm256_storeu_pd(t, a2); s2v = (t[0] + t[1]) + (t[2] + t[3]);
                            _mm256_storeu_pd(t, a3); s3v = (t[0] + t[1]) + (t[2] + t[3]);
                        }
                    }
#endif
                    for (; i < m; ++i)
                    {
                        double yv = ytmp[i];
                        s0v += u0[i] * yv; s1v += u1[i] * yv;
                        s2v += u2[i] * yv; s3v += u3[i] * yv;
                    }
                    {
                        double v0 = y[s0 + ru0] - s0v;
                        const double *d0 = D + (size_t)ru0 * bld;
                        if (bs-ru0 > 16) v0 -= mf_dot_pd(d0+ru0+1, y+s0+ru0+1, bs-ru0-1);
                        else for (c = ru0 + 1; c < bs; ++c) v0 -= d0[c] * y[s0 + c];
                        y[s0 + ru0] = v0 * diag_inv[s0 + ru0];
                    }
                    {
                        double v1 = y[s0 + ru1] - s1v;
                        const double *d1 = D + (size_t)ru1 * bld;
                        if (bs-ru1 > 16) v1 -= mf_dot_pd(d1+ru1+1, y+s0+ru1+1, bs-ru1-1);
                        else for (c = ru1 + 1; c < bs; ++c) v1 -= d1[c] * y[s0 + c];
                        y[s0 + ru1] = v1 * diag_inv[s0 + ru1];
                    }
                    {
                        double v2 = y[s0 + ru2] - s2v;
                        const double *d2 = D + (size_t)ru2 * bld;
                        if (bs-ru2 > 16) v2 -= mf_dot_pd(d2+ru2+1, y+s0+ru2+1, bs-ru2-1);
                        else for (c = ru2 + 1; c < bs; ++c) v2 -= d2[c] * y[s0 + c];
                        y[s0 + ru2] = v2 * diag_inv[s0 + ru2];
                    }
                    {
                        double v3 = y[s0 + ru3] - s3v;
                        const double *d3 = D + (size_t)ru3 * bld;
                        if (bs-ru3 > 16) v3 -= mf_dot_pd(d3+ru3+1, y+s0+ru3+1, bs-ru3-1);
                        else for (c = ru3 + 1; c < bs; ++c) v3 -= d3[c] * y[s0 + c];
                        y[s0 + ru3] = v3 * diag_inv[s0 + ru3];
                    }
                }
                for (; r >= 0; --r)
                {
                    _uint_t ru = (_uint_t)r, c;
                    double v = y[s0 + ru];
                    const double *dr = D + (size_t)ru * bld;
                    const double *ur = U + (size_t)ru * uld;
                    for (i = 0; i < m; ++i) v -= ur[i] * ytmp[i];
                    for (c = ru + 1; c < bs; ++c) v -= dr[c] * y[s0 + c];
                    y[s0 + ru] = v * diag_inv[s0 + ru];
                }
                continue;
            }
            for (r = (_int_t)bs - 1; r >= 0; --r)
            {
                double v = y[s0 + (_uint_t)r];
                const double *dr = D + (size_t)r * bld;
                _uint_t c, i;
                if (m > 0)
                {
                    const double *ur = U + (size_t)r * uld;
                    for (i = 0; i < m; ++i) v -= ur[i] * y[cols[i]];
                }
                if (bs-(_uint_t)r > 16)
                    v -= mf_dot_pd(dr+r+1, y+s0+r+1, bs-(_uint_t)r-1);
                else for (c = (_uint_t)r + 1; c < bs; ++c) v -= dr[c] * y[s0 + c];
                y[s0 + (_uint_t)r] = v * diag_inv[s0 + (_uint_t)r];
            }
        }
        for (k = 0; k < n; ++k) x[ctx->col_perm[k]] = y[k];
    }
    else
    {
        /* U^T y = b, L^T z = y */
        for (k = 0; k < n; ++k) y[k] = b[ctx->col_perm[k]];
        for (s = 0; s < p->nsn; ++s)
        {
            const HyperluMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m, s0 = sn->s0;
            const double *D = sn->D, *U = sn->U;
            const _uint_t *cols = sn->cols;
            _uint_t r, c, i;
            for (r = 0; r < bs; ++r)
            {
                double yr = y[s0 + r] * diag_inv[s0 + r];
                y[s0 + r] = yr;
                for (c = r + 1; c < bs; ++c)
                    y[s0 + c] -= D[(size_t)r * bld + c] * yr;
                if (m > 0)
                {
                    const double *ur = U + (size_t)r * uld;
                    for (i = 0; i < m; ++i) y[cols[i]] -= ur[i] * yr;
                }
            }
        }
        for (s = p->nsn; s > 0; --s)
        {
            const HyperluMFSN *sn = &p->sns[s - 1];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const double *D = sn->D, *L = sn->L;
            const _uint_t *cols = sn->cols;
            _int_t r;
            if (m > 0)
            {
                _uint_t i, c;
                for (i = 0; i < m; ++i)
                {
                    double yc = y[cols[i]];
                    const double *lr = L + (size_t)i * bld;
                    for (c = 0; c < bs; ++c) y[s0 + c] -= lr[c] * yc;
                }
            }
            for (r = (_int_t)bs - 1; r >= 0; --r)
            {
                double yr = y[s0 + (_uint_t)r];
                _int_t c;
                for (c = r - 1; c >= 0; --c)
                    y[s0 + (_uint_t)c] -= D[(size_t)r * bld + (_uint_t)c] * yr;
            }
        }
        for (k = 0; k < n; ++k) x[ctx->row_perm[k]] = y[k];
    }
    return HYPERLU_OK;
}

/* Sync compact MF factors back into flat CSR lu_l_ax / lu_u_ax (rarely called: DumpLU/ConditionNumber) */
void hyperlu_mf_sync_to_flat_lu(HyperLUContext *ctx)
{
    HyperluMFPlan *p = (HyperluMFPlan *)ctx->mf_plan;
    _uint_t s;
    if (!p || !ctx->mf_dirty || !ctx->use_flat_lu) return;

    /* For each supernode s, D[r, c] holds U (c>=r) and L (c<r); U[r, q] holds U[s0+r, cols[q]];
     * L[i, c] holds L[cols[i], s0+c].
     * Scatter directly using ascending order (exact match with sorted flat CSR!). */
    {
        _uint_t n = ctx->n;
        _uint_t *l_cur = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!l_cur) return;
        memcpy(l_cur, ctx->lu_l_ap, (size_t)n * sizeof(_uint_t));

        for (s = 0; s < p->nsn; ++s)
        {
            const HyperluMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m, s0 = sn->s0;
            _uint_t r, c, q;
            for (r = 0; r < bs; ++r)
            {
                _uint_t row = s0 + r;
                _uint_t us = ctx->lu_u_ap[row];
                const double *dr = sn->D + (size_t)r * bld;
                for (c = 0; c < r; ++c)
                    ctx->lu_l_ax[l_cur[row]++] = dr[c];
                for (c = r; c < bs; ++c)
                    ctx->lu_u_ax[us + (c - r)] = dr[c];
                for (q = 0; q < m; ++q)
                    ctx->lu_u_ax[us + (bs - r) + q] = sn->U[(size_t)r * uld + q];
            }
            for (q = 0; q < m; ++q)
            {
                _uint_t row = sn->cols[q];
                const double *lr = sn->L + (size_t)q * bld;
                for (c = 0; c < bs; ++c)
                    ctx->lu_l_ax[l_cur[row]++] = lr[c];
            }
        }
        free(l_cur);
    }
    ctx->mf_dirty = 0;
}
