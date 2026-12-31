/*
 * hyperlu_internal.h
 *
 * Clean-room open-source C implementation of a parallel sparse direct LU solver
 * compatible with the public HYPERLU 202110 API (hyperlu.h).
 *
 * Implemented from standard published sparse direct solver algorithms:
 *   - Gilbert-Peierls left-looking sparse LU with Eisenstat-Liu symmetric pruning
 *   - Duff maximum-transversal matching & MC64-style row/col equilibration
 *   - AMD / AMF / fill-aware hybrid ordering variants with parallel selection
 *   - Dynamic dependency-driven multithreaded factorization (POSIX threads)
 *   - Higham 1-norm condition number estimator & extended-precision refinement
 *
 * No proprietary binaries are linked, decompiled, or required.
 */

#ifndef __HYPERLU_INTERNAL_H__
#define __HYPERLU_INTERNAL_H__

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <errno.h>
#include <time.h>

#if defined(__linux__) || defined(__unix__)
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#endif

#include "hyperlu.h"

#define HYPERLU_CLEAN_VERSION    202110.0
#define HYPERLU_CLEAN_BUILD_TIME 20261222.000000

/* Configuration and statistics array lengths */
#define HYPERLU_CFG_LEN  32
#define HYPERLU_STAT_LEN 32

/* Internal index sentinel */
#define HYPERLU_EMPTY  ((_uint_t)(~(_uint_t)0))
#define HYPERLU_INT_MAX_SAFE \
    (sizeof(_uint_t) == 4 ? (size_t)INT32_MAX : (size_t)(1ULL << 62))

/* Error codes matching hyperlu.h */
#define HYPERLU_OK                    0
#define HYPERLU_ERR_NO_LICENSE     -100
#define HYPERLU_ERR_BAD_LICENSE    -101
#define HYPERLU_ERR_EXPIRED        -102
#define HYPERLU_ERR_RESTRICTED     -103
#define HYPERLU_ERR_OTHER_LICENSE  -104
#define HYPERLU_ERR_INVALID_HANDLE   -1
#define HYPERLU_ERR_ARGUMENT         -2
#define HYPERLU_ERR_OOM              -3
#define HYPERLU_ERR_STRUCT_SINGULAR  -4
#define HYPERLU_ERR_NUM_SINGULAR     -5
#define HYPERLU_ERR_INPUT_DATA       -6
#define HYPERLU_ERR_DUPLICATE        -7
#define HYPERLU_ERR_NO_THREADS       -8
#define HYPERLU_ERR_THREAD_FAIL      -9
#define HYPERLU_ERR_NOT_ANALYZED    -10
#define HYPERLU_ERR_NOT_FACTORIZED  -11
#define HYPERLU_ERR_ABNORMAL_VAL    -12
#define HYPERLU_ERR_INT32_OVERFLOW  -13
#define HYPERLU_ERR_FILE_OPEN       -14
#define HYPERLU_ERR_NOT_SUPPORTED   -15
#define HYPERLU_ERR_UNKNOWN        -255

#define HYPERLU_WARN_THREAD_SCHED     1
#define HYPERLU_WARN_STATIC_SCALE     2
#define HYPERLU_WARN_THREADS_EXIST    3
#define HYPERLU_WARN_BAD_FILENAME     4

/* Memory slab chunk for L/U rows (cache-friendly arena) */
typedef struct HyperluMemChunk
{
    struct HyperluMemChunk *next;
    size_t cap_bytes;
    size_t used_bytes;
    unsigned char data[];
} HyperluMemChunk;

typedef struct HyperluArena
{
    HyperluMemChunk *head;
    HyperluMemChunk *curr;
    size_t default_chunk_bytes;
    size_t total_bytes;
} HyperluArena;

/* Per-row LU storage in compressed sparse row format */
typedef struct HyperluRowFactor
{
    /* L[k, 0..k-1] entries (strictly lower triangular, column indices are pivot steps < k) */
    _uint_t  l_len;
    _uint_t  l_cap;
    _uint_t *l_idx;
    _double_t *l_val; /* l_len doubles (real) or 2*l_len doubles (complex) */

    /* U[k, k..n-1] entries: slot 0 is ALWAYS diagonal U[k, k] (real: 1 double, complex: 2 doubles) */
    _uint_t  u_len; /* includes diagonal slot 0, so u_len >= 1 when factorized */
    _uint_t  u_cap;
    _uint_t *u_idx; /* slot 0 stores k (pivot step), slots 1..u_len-1 store original col indices (or pivot step after finalize) */
    _double_t *u_val;
} HyperluRowFactor;

/* Thread pool task modes */
typedef enum
{
    HYPERLU_JOB_NONE = 0,
    HYPERLU_JOB_STOP,
    HYPERLU_JOB_ORDERING,
    HYPERLU_JOB_FACTOR_REAL,
    HYPERLU_JOB_REFACTOR_REAL,
    HYPERLU_JOB_FACTOR_COMPLEX,
    HYPERLU_JOB_REFACTOR_COMPLEX,
    HYPERLU_JOB_MF_REAL,
    HYPERLU_JOB_MF_SOLVE_REAL,
    HYPERLU_JOB_MF_CPLX,
    HYPERLU_JOB_MF_SOLVE_CPLX,
    HYPERLU_JOB_MF_REAL_EXT,
    HYPERLU_JOB_MF_SOLVE_REAL_EXT,
    HYPERLU_JOB_PACK_REAL,
    HYPERLU_JOB_FORWARD,
    HYPERLU_JOB_BACKWARD,
    HYPERLU_JOB_FACTOR_COMPLEX_DYN
} HyperluJobType;

/* Dense supernode block: consecutive steps [start, start + size)
 * sharing the exact same trailing column list cols[0 .. col_cnt-1] (all >= start+size). */
typedef struct HyperluSupernode
{
    _uint_t start;      /* first step index s0 */
    _uint_t size;       /* bs = s1 - s0 (>= 4) */
    _uint_t col_cnt;    /* m = number of shared trailing columns */
    _uint_t stride;     /* padded m (multiple of 4 doubles for AVX2) */
    _uint_t tri_stride; /* padded bs (multiple of 4 doubles for AVX2) */
    _uint_t *cols;      /* length col_cnt: trailing step indices */
    double  *tri;       /* size * tri_stride row-major dense upper triangle U[s0+r, s0+c] */
    double  *u_panel;   /* size * stride row-major dense trailing U[s0+r, cols[q]] */
} HyperluSupernode;

typedef struct HyperluThreadWork
{
    int tid;
    pthread_t handle;
    struct HyperLUContext *ctx;
    int bound_cpu_count;
    int bound_cpus[64];
    /* Per-thread scratch buffers (allocated lazily) */
    size_t scratch_n;
    _double_t *w_real;
    _double_t *w_imag;
    _double_t *sn_tmp;     /* 32-byte aligned buffer for supernodal AVX2+FMA updates */
    size_t     sn_tmp_cap;
    _uint_t   *sn_rows_buf;
    _double_t *sn_lval_buf;
    size_t     sn_buf_cap;
    _uint_t   *flag;
    _uint_t   *stack;
    _uint_t   *xi;
    _uint_t   *dfs_pos;
    _uint_t   *seen_tag;
    _uint_t    tag_gen;
    int        w_dirty;
    HyperluArena  arena;
    /* Per-thread stats */
    double     flops;
    size_t     nnz_l;
    size_t     nnz_u;
    size_t     offdiag_pivots;
    size_t     perturbed_pivots;
    int        status;
    _uint_t    singular_row;
} HyperluThreadWork;

/* Ordering candidate result (for parallel best-ordering selection) */
typedef struct HyperluOrderCand
{
    int method;         /* _ordering_t */
    int status;
    _uint_t *perm;      /* length n: new_idx -> old_idx (symmetric order of A+A^T) */
    int measure_span; /* Set only for concurrent probes. */
    double span; /* Weighted longest path, zero when unavailable. */
    double pred_flops;
    double pred_nnz;
    _uint_t etree_height;
    _uint_t *parent; /* Optional owned forest in final elimination order. */
} HyperluOrderCand;

/* Main solver handle */
typedef struct
{
    _uint_t vertex, slot;
} HyperluSchurEntry;

typedef struct
{
    IHyperLU tail;
    _uint_t n, prefix, slots, tail_nnz;
    _uint_t *l_ap, *u_ap, *diag, *updates, *seed;
    _uint_t *tail_ap, *tail_ai, *tail_slot;
    HyperluSchurEntry *l, *u;
    size_t l_capacity, u_capacity, update_capacity, update_count;
    double *values, *seed_scale, *tail_values, *rhs, *solution;
    double *analysis_values;
    int factored_once, exported;
} HyperluSchurPlan;

#define HYPERLU_BRANCH_MAX 4
typedef struct
{
    int width;
    _uint_t cut[HYPERLU_BRANCH_MAX + 1];
    double saved;
} HyperluBranches;

typedef struct HyperLUContext
{
    /* MUST BE FIRST for Itanium C++ ABI IHyperLU vtable compatibility! */
    const void *vptr;

    /* Public arrays returned by HyperLU_Initialize */
    _double_t cfg[HYPERLU_CFG_LEN];
    _double_t stat[HYPERLU_STAT_LEN];
    char last_err[512];

    /* State flags */
    int analyzed;
    int factorized;
    int is_complex;
    int is_column_major;
    int threads_created;
    int num_threads;
    int active_threads;

    /* Matrix dimensions and pattern (always stored internally as CSR of A) */
    _uint_t n;
    size_t nnz;
    _uint_t *a_ai;        /* length nnz, original col indices */
    _uint_t *a_ap;        /* length n+1, CSR row pointers */
    _double_t *a_ax;      /* copy of numeric values used in last analyze/factor */
    _uint_t *csc_to_csr;  /* length nnz, maps CSR index k -> input CSC index (NULL if CSR input) */
    _uint_t *csr_to_csc;  /* optional */
    _double_t *ax_work;   /* temporary CSR values when input is CSC */
    _double_t a_inf_norm; /* infinity norm estimate for perturbation */

    /* Permutations & scaling vectors (length n)
     * Convention:
     *   row_perm[k] = original row r placed at step k
     *   col_perm[k] = original col c placed at step k (from analysis; dynamic pivot may refine)
     *   row_inv[r]  = step k where original row r lives
     *   col_inv[c]  = step k where original col c lives
     *   Scaled permuted matrix B = D_r * P * A * Q * D_c
     *   where B[k, j] = row_scale[r] * A[r, c] * col_scale[c], r=row_perm[k], c=col_perm[j]
     */
    _uint_t *row_perm;
    _uint_t *col_perm;
    _uint_t *row_inv;
    _uint_t *col_inv;
    _uint_t *row_perm_init; /* backup from Analyze (matching + ordering) */
    _uint_t *col_perm_init;
    _double_t *row_scale;   /* static scaling from Analyze */
    _double_t *col_scale;
    _double_t *dyn_rscale;  /* dynamic row scaling from Factorize (length n) */
    _double_t *dyn_rscale_buf;

    /* Dynamic pivoting mappings for current factorization (length n) */
    _uint_t *piv_col;       /* step k -> original col index c */
    _uint_t *col_to_step;   /* original col c -> step k */
    _uint_t *row_order_piv; /* step k -> original row r (matches row_perm) */
    int     *piv_sign;      /* sign tracking for determinant */
    int      perm_parity;   /* +1 or -1 from initial row_perm/col_perm */

    /* Reordered pattern of B (for fast scatter & symmetric analysis) */
    _uint_t *b_ai;          /* length nnz, stores INITIAL col step or original col */
    _uint_t *b_ap;          /* length n+1, row k corresponds to original row row_perm[k] */
    /* Both scatter maps store entry indices bounded by a_ap[n], never byte
     * offsets. Complex paths widen the index before doubling it. */
    _uint_t *b_map;         /* reordered entry -> original CSR slot */
    _uint_t *b_step;        /* length nnz, precomputed col_to_step[b_ai[p]] for zero-indirection ReFactorize */

    /* Dependency graph / Etree / Level sets for parallel scheduling */
    _uint_t *etree;         /* length n, parent[k] (HYPERLU_EMPTY if root) */
    _uint_t *row_level;     /* length n, topological level (0 = no deps) */
    _uint_t  num_levels;
    _uint_t *level_ptr;     /* length num_levels+1 */
    _uint_t *level_rows;    /* length n, rows grouped by level */
    _uint_t *dep_head;      /* CSR of reverse dependencies: children depending on row j */
    _uint_t *dep_list;      /* length dep_nnz */
    size_t   dep_nnz;
    _uint_t *in_deg_init;   /* length n, number of predecessor rows for row k */
    int      has_sym_deps;  /* 1 if static dep graph valid for refactorization */

    /* Factor storage: row-wise L and U */
    HyperluRowFactor *rows;
    _double_t *diag_inv;    /* 1 / U[k,k] (real: n doubles, complex: 2*n doubles) */
    _uint_t *sym_prune;     /* length n, Eisenstat-Liu pruning marker */

    /* Serial workspace (used when running on 1 thread) */
    HyperluThreadWork serial_ws;

    /* Snapshot of previous factor timing/nnz for FactorizeMatrix heuristic */
    size_t first_factor_nnz;
    double first_factor_time;
    size_t last_factor_nnz;
    size_t refactor_count_since_gc;

    /* Statistics helpers */
    double total_factor_flops;
    double solve_flops;
    size_t nnz_l;
    size_t nnz_u;
    size_t num_supernodes;
    size_t mem_tracked;
    size_t factor_mem_bytes;

    /* Multi-threading state */
    int pool_size;
    HyperluThreadWork *workers;
    pthread_mutex_t job_mutex;
    pthread_cond_t  job_cond;
    pthread_cond_t  done_cond;
    HyperluJobType     job_type;
    int             job_gen;
    int             workers_active;
    int             workers_finished;
    int             stop_pool;

    /* Shared parallel factorization state */
    const _double_t *par_ax;
    _Alignas(64) _uint_t par_next_row;
    _Alignas(64) _uint_t par_safe_done;
    unsigned int par_dyn_waiters;
    _Alignas(64) _uint_t par_lvl_next;
    _Alignas(64) int     par_barrier_cnt;
    _Alignas(64) int     par_barrier_gen;
    _Alignas(64) int     par_error;
    _uint_t          par_curr_level;
    _uint_t          par_level_end;
    _uint_t          par_rows_done_in_level;
    _uint_t         *par_row_done;      /* atomic generation flags (length n) */
    _uint_t          par_done_gen;      /* current parallel dispatch generation (>= 1) */
    int              par_mode;          /* 1 while executing parallel factor/refactor */
    int              par_need_wait;     /* 0 during wide cluster levels, 1 during pipeline tail */
    _uint_t          par_cluster_end;   /* rows [0..par_cluster_end) use cluster levels */
    _uint_t          par_lvl_start;
    _uint_t          par_lvl_end;
    pthread_mutex_t  par_barrier_mtx;
    pthread_cond_t   par_barrier_cond;
    _uint_t         *par_in_deg;        /* remaining deps (length n) */
    _uint_t         *par_ready_q;       /* circular/flat ready queue (length n) */
    _uint_t          par_q_head;
    _uint_t          par_q_tail;
    int              par_use_pipeline;
    _uint_t          par_singular_row;
    int              par_spin_wait;
    double           par_pivot_tol;
    double           par_perturb_eps;
    int              par_do_dyn_scale;
    HyperluOrderCand   *par_order_cands;
    int              par_order_count;
    int              par_order_next;
    int              par_use_metric_nnz;
    _uint_t          par_dense_thresh;
    _uint_t         *par_sym_ap;
    _uint_t         *par_sym_ai;
    _uint_t          par_order_n; /* Order of current SCC or entire graph. */
    int              par_is_complex;

    /* Multifrontal supernodal real LU plan (optional fast path) */
    void            *mf_plan;
    int              mf_valid;
    int              mf_dirty;
    int              mf_snapshot_valid;
    int              mf_is_complex;
    int              mf_is_ext;
    int              static_piv_failed;

    /* Solve scratch buffers (length n) */
    HyperluBranches btf_plan;
    unsigned btf_samples;
    double btf_best[2]; /* Seconds for serial and two-way numeric replay. */
    _uint_t *btf_rows; /* Stable L-DAG partition for numeric replay only. */
    HyperluBranches early_plan; /* Input partition, consumed once before dynamic LU. */
    _uint_t fork_cut, fork_end; /* Independent [0,cut), [cut,end), then shared tail. */
    HyperluBranches numeric_plan[HYPERLU_BRANCH_MAX + 1], solve_plan[HYPERLU_BRANCH_MAX + 1];
    const HyperluBranches *branch_job; /* Immutable until dispatch joins. */
    const double *fork_rhs;
    double *fork_x;
    _double_t *solve_y;
    _double_t *solve_z;
    _double_t *refine_r;
    _double_t *refine_dx;
    _double_t *refine_w;
    _uint_t   *solve_flag;
    _uint_t   *solve_xi;
    _uint_t   *solve_stk;
    /* Sparse CSC of L^T/U^T built lazily for ConditionNumber */
    int        cond_buf_valid;
    size_t     cond_l_nnz;
    size_t     cond_u_nnz;

    /* Cached determinant info */
    double det_coef[2];
    double det_expn;
    int    det_valid;

    /* For Solve/Refine check on non-null factorized pattern */
    int    has_pivoted_since_analyze;
    _double_t *a_norm_col;
    _double_t  first_diag_min_ratio;
    int        need_full_factor_flag;
    int        has_static_scale;

    /* Factor memory pool for ReFactorize (flat arrays when finalized) */
    int        use_flat_lu;
    _uint_t   *lu_l_ap;
    _uint_t   *lu_l_ai;
    _double_t *lu_l_ax;
    _uint_t   *lu_u_ap;
    _uint_t   *lu_u_ai;
    _double_t *lu_u_ax;
    size_t     flat_l_cap;
    size_t     flat_u_cap;
    size_t     flat_alloc_bytes;

    /* Supernode table for adaptive AVX2+FMA panel factorization & refactorization */
    _uint_t        sn_count;
    HyperluSupernode *sns;
    _int_t        *row_to_sn;    /* length n: -1 if scalar row, else supernode id */
    int            sn_dirty;     /* 1 if latest U values live in sns[] and need sync for GetFactors */
    size_t         sn_alloc_bytes;
    int            has_sym_lu;   /* 1 if static symbolic LU + supernodes prebuilt in Analyze */
    int            par_check_piv_stab; /* 1 during Factorize fast path to trigger pivot fallback */

    /* True Block Triangular Form (BTF) decomposition for coupled/decoupled SCC blocks */
    int        btf_active;       /* 1 if BTF block-lower-triangular decomposition is active */
    int        btf_has_f;        /* 1 if off-diagonal cross-block matrix F is non-empty */
    _uint_t    btf_nblocks;
    _uint_t   *btf_ptr;          /* length btf_nblocks + 1: step range [btf_ptr[b], btf_ptr[b+1]) */
    _uint_t   *btf_blk_of;       /* length n: original col index c -> block id */
    _uint_t   *btf_f_ap;         /* length n + 1: CSR of off-diagonal cross-block entries F */
    _uint_t   *btf_f_ai;         /* length btf_f_nnz: original col index c */
    _uint_t   *btf_f_step;       /* length btf_f_nnz: step index col_to_step[c] */
    _uint_t   *btf_f_map;        /* length btf_f_nnz: index into CSR ax */
    _double_t *btf_f_ax;         /* length btf_f_nnz * (is_complex ? 2 : 1): scaled values */
    size_t     btf_f_nnz;

    /* Memory accounting helper */
    HyperluSchurPlan *schur;
    int disable_schur, disable_btf;

    size_t misc_mem_bytes;
    /* Numeric plan, rebuilt whenever the pivot permutation changes. */
    double *step_scale;
} HyperLUContext;

/* Inline helpers */
static inline double hyperlu_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void hyperlu_set_err(HyperLUContext *ctx, const char *msg)
{
    if (ctx && msg)
    {
        snprintf(ctx->last_err, sizeof(ctx->last_err), "%s", msg);
    }
}

static inline int hyperlu_is_bad_double(double v)
{
    return isnan(v) || isinf(v);
}

static inline double hyperlu_cabs2(double re, double im)
{
    return re * re + im * im;
}

static inline double hyperlu_cabs(double re, double im)
{
    return hypot(re, im);
}

/* Two components within this bound cannot fail the pivot test. The
 * finite cap also keeps the bound safe when the pivot is very large. */
static inline double hyperlu_complex_pivot_component_limit(double pivot_abs)
{
    const double largest_component = DBL_MAX * 0.25;
    const double scale = 0.25 / 1e-12;
    return pivot_abs >= largest_component / scale ? largest_component : pivot_abs * scale;
}

static inline int hyperlu_complex_pivot_too_small(double pivot_abs, double limit,
                                          double re, double im)
{
    if (fabs(re) <= limit && fabs(im) <= limit) return 0;
    return pivot_abs < 1e-12 * hyperlu_cabs(re, im);
}

static inline void hyperlu_cmul(double ar, double ai, double br, double bi, double *rr, double *ri)
{
    *rr = ar * br - ai * bi;
    *ri = ar * bi + ai * br;
}

static inline void hyperlu_cdiv(double ar, double ai, double br, double bi, double *rr, double *ri)
{
    /* Smith's formula to avoid overflow/underflow */
    if (fabs(br) >= fabs(bi))
    {
        double r = bi / br;
        double den = br + bi * r;
        *rr = (ar + ai * r) / den;
        *ri = (ai - ar * r) / den;
    }
    else
    {
        double r = br / bi;
        double den = bi + br * r;
        *rr = (ar * r + ai) / den;
        *ri = (ai * r - ar) / den;
    }
}

/* Tracked allocation helpers */
void *hyperlu_malloc(HyperLUContext *ctx, size_t bytes);
void *hyperlu_calloc(HyperLUContext *ctx, size_t count, size_t elem_size);
void *hyperlu_realloc(HyperLUContext *ctx, void *ptr, size_t old_bytes, size_t new_bytes);
void  hyperlu_free(HyperLUContext *ctx, void *ptr, size_t bytes);

/* Arena helpers */
void  hyperlu_arena_init(HyperluArena *a, size_t default_chunk_bytes);
void *hyperlu_arena_alloc(HyperluArena *a, size_t bytes, size_t align);
void  hyperlu_arena_reset(HyperluArena *a);
void  hyperlu_arena_destroy(HyperluArena *a);

/* Thread workspace helpers */
int  hyperlu_ws_ensure(HyperluThreadWork *ws, _uint_t n, int is_complex);
void hyperlu_ws_destroy(HyperluThreadWork *ws);

/* Analyze pipeline. Caller owns the permutation and returned graph arrays. */
int hyperlu_discover_matching(HyperLUContext *, const double *, _uint_t *, _uint_t *);
_uint_t hyperlu_discover_blocks(HyperLUContext *, const _uint_t *, _uint_t *, _uint_t *);
int hyperlu_reduce_blocks(HyperLUContext *, const _uint_t *, _uint_t *, int *, double *, double *);
int hyperlu_order_block(HyperLUContext *, _uint_t, _uint_t *, _uint_t *, _uint_t,
                        _uint_t *, int *, double *, double *);
int hyperlu_order_graph(HyperLUContext *, const double *, const _uint_t *, _uint_t *,
                        _uint_t **, _uint_t **, int *, _uint_t *, double *, double *);
int hyperlu_probe_branches(HyperLUContext *, const double *);
void hyperlu_prepare_numeric_plan(HyperLUContext *, size_t);
int hyperlu_decide_threads(HyperLUContext *, int, int);

/* Ordering, matching, scaling (hyperlu_order.c) */
int  hyperlu_check_matrix(_uint_t n, const _double_t *ax, const _uint_t *ai, const _uint_t *ap,
                       int is_complex, size_t *out_nnz, char *errbuf, size_t errlen);
int  hyperlu_max_matching(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                       _uint_t *row_match, _uint_t *col_match, _uint_t *sing_row);
/* Iterative Tarjan SCC on matched matrix (row = col_match[c]):
 * returns block_cnt, perm[0..n-1] in reverse topological (block upper-triangular) order,
 * and block_ptr[0..block_cnt] delimiting each diagonal SCC block. */
int  hyperlu_btf_scc(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                  const _uint_t *col_match, _uint_t *perm, _uint_t *block_ptr,
                  _uint_t *out_nblocks);
int  hyperlu_static_scaling(_uint_t n, const _uint_t *ap, const _uint_t *ai, const _double_t *ax,
                         int is_complex, _uint_t *row_perm, _uint_t *col_perm,
                         _double_t *row_scale, _double_t *col_scale, int use_matching);
int  hyperlu_build_sym_pattern(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                            const _uint_t *row_perm, const _uint_t *col_perm,
                            _uint_t **out_ap, _uint_t **out_ai);
int  hyperlu_compute_ordering(int method, _uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                           _uint_t dense_thresh, _uint_t *perm);
int  hyperlu_compute_ordering_with_cost(int method, _uint_t n, const _uint_t *sym_ap,
                                    const _uint_t *sym_ai, _uint_t dense_thresh,
                                    HyperluOrderCand *cost);
int  hyperlu_postorder_with_cost(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                             _uint_t *perm, HyperluOrderCand *cost);
int  hyperlu_estimate_ordering_cost(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                 const _uint_t *perm,
                                 _uint_t *out_etree_h, double *out_flops, double *out_nnz);
int  hyperlu_order_directed(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                         const _uint_t *match, _uint_t dense, _uint_t *perm,
                         double *out_flops, double *out_nnz);
int  hyperlu_run_ordering_candidate(HyperLUContext *ctx, HyperluOrderCand *cand);

int hyperlu_order_schur(HyperLUContext *ctx, const _uint_t *match, _uint_t *perm,
                     double *flops, double *nnz);
void hyperlu_schur_free(HyperluSchurPlan *plan);
int hyperlu_schur_prepare(HyperLUContext *ctx, const double *ax);
int hyperlu_schur_factor(HyperLUContext *ctx, const double *ax, int threads, int refactor);
int hyperlu_schur_solve(HyperLUContext *ctx, const double *b, double *x, int transpose);
int hyperlu_schur_export(HyperLUContext *ctx);
void hyperlu_schur_permutations(HyperLUContext *ctx, _uint_t *row, _uint_t *col);
int hyperlu_schur_determinant(HyperLUContext *ctx, double *coef, double *exponent);
size_t hyperlu_schur_memory(HyperLUContext *ctx);
void hyperlu_schur_destroy_threads(HyperLUContext *ctx);
void hyperlu_schur_copy_affinity(HyperLUContext *ctx);

/* Symbolic / dependency graph (hyperlu_symbolic.c) */
int  hyperlu_build_csc_to_csr_map(_uint_t n, const _uint_t *csc_ap, const _uint_t *csc_ai,
                               _uint_t **out_csr_ap, _uint_t **out_csr_ai, _uint_t **out_csc_to_csr);
int  hyperlu_build_reordered_b(HyperLUContext *ctx);
int  hyperlu_build_etree_and_levels(HyperLUContext *ctx, _uint_t *sym_ap, _uint_t *sym_ai);
int  hyperlu_build_refactor_deps(HyperLUContext *ctx);
void hyperlu_compute_parity(HyperLUContext *ctx);
void hyperlu_reset_factors(HyperLUContext *ctx);
void hyperlu_pack_real_worker(HyperLUContext *ctx);
int  hyperlu_flatten_dynamic(HyperLUContext *ctx, int parallel);
int  hyperlu_flatten_factors(HyperLUContext *ctx);
int  hyperlu_build_supernodes(HyperLUContext *ctx);
void hyperlu_try_build_mf(HyperLUContext *ctx);
void hyperlu_free_supernodes(HyperLUContext *ctx);
void hyperlu_sync_sn_to_flat_u(HyperLUContext *ctx);
int  hyperlu_symbolic_lu_static(HyperLUContext *ctx, size_t sym_mismatch);
void hyperlu_btf_update_f_steps(HyperLUContext *ctx);
void hyperlu_btf_update_f_values(HyperLUContext *ctx, const _double_t *ax);

/* Factor & refactor kernels (hyperlu_factor_real.c, hyperlu_factor_complex.c) */
int  hyperlu_factorize_real_dynamic(HyperLUContext *ctx, const _double_t *ax,
                                    const HyperluBranches *plan);
int  hyperlu_factorize_real_serial(HyperLUContext *ctx, const _double_t *ax);
int  hyperlu_replay_btf(HyperLUContext *ctx, HyperluThreadWork *ws, _uint_t lo, _uint_t hi);
int  hyperlu_refactorize_real_serial(HyperLUContext *ctx, const _double_t *ax);
int  hyperlu_factorize_real_row(HyperLUContext *ctx, HyperluThreadWork *ws,
                             const _double_t *ax, _uint_t k);
int  hyperlu_refactorize_real_row(HyperLUContext *ctx, HyperluThreadWork *ws,
                               const _double_t *ax, _uint_t k);

int  hyperlu_factorize_complex_serial(HyperLUContext *ctx, const _double_t *ax);
int  hyperlu_factorize_complex_parallel_dyn(HyperLUContext *ctx, const _double_t *ax, int threads);
void hyperlu_factorize_complex_dyn_worker(HyperLUContext *ctx, HyperluThreadWork *ws);
int  hyperlu_refactorize_complex_serial(HyperLUContext *ctx, const _double_t *ax);
int  hyperlu_factorize_complex_row(HyperLUContext *ctx, HyperluThreadWork *ws,
                                const _double_t *ax, _uint_t k);
int  hyperlu_refactorize_complex_row(HyperLUContext *ctx, HyperluThreadWork *ws,
                                  const _double_t *ax, _uint_t k);

/* Multifrontal supernodal real LU engine (hyperlu_mf_real.c) */
int  hyperlu_mf_build(HyperLUContext *ctx);
int  hyperlu_mf_build_symmetric(HyperLUContext *ctx);
void hyperlu_mf_free(HyperLUContext *ctx);
int  hyperlu_mf_factor_serial(HyperLUContext *ctx, const _double_t *ax);
int  hyperlu_mf_factor_parallel(HyperLUContext *ctx, const _double_t *ax, int threads);
void hyperlu_mf_worker_entry(HyperLUContext *ctx, int tid);
void hyperlu_mf_solve_worker_entry(HyperLUContext *ctx, int tid);
int  hyperlu_mf_solve_real(HyperLUContext *ctx, const double *b, double *x, int trans);
void hyperlu_mf_sync_to_flat_lu(HyperLUContext *ctx);

/* Multifrontal supernodal complex LU engine (hyperlu_mf_complex.c) */
int  hyperlu_mf_build_complex(HyperLUContext *ctx);
void hyperlu_mf_free_complex(HyperLUContext *ctx);
int  hyperlu_mf_factor_complex_serial(HyperLUContext *ctx, const _double_t *ax);
int  hyperlu_mf_factor_complex_parallel(HyperLUContext *ctx, const _double_t *ax, int threads);
void hyperlu_mf_worker_complex_entry(HyperLUContext *ctx, int tid);
void hyperlu_mf_solve_complex_worker_entry(HyperLUContext *ctx, int tid);
int  hyperlu_mf_solve_complex(HyperLUContext *ctx, const _double_t *b, _double_t *x, int trans);
void hyperlu_mf_sync_complex_to_flat(HyperLUContext *ctx);

/* Extended Real Multifrontal AVX-512F engine for BTF, scaled, and asymmetric real matrices (hyperlu_mf_real_ext.c) */
int  hyperlu_mf_build_real_ext(HyperLUContext *ctx);
void hyperlu_mf_free_real_ext(HyperLUContext *ctx);
int  hyperlu_mf_factor_real_ext_serial(HyperLUContext *ctx, const _double_t *ax);
int  hyperlu_mf_factor_real_ext_parallel(HyperLUContext *ctx, const _double_t *ax, int threads);
void hyperlu_mf_worker_real_ext_entry(HyperLUContext *ctx, int tid);
void hyperlu_mf_solve_real_ext_worker_entry(HyperLUContext *ctx, int tid);
int  hyperlu_mf_solve_real_ext(HyperLUContext *ctx, const _double_t *b, _double_t *x, int trans);
void hyperlu_mf_sync_real_ext_to_flat(HyperLUContext *ctx);

/* Parallel dispatcher (hyperlu_parallel.c) */
int hyperlu_front_barrier(int *count, unsigned int *state, int threads, const volatile int *error);
int  hyperlu_parallel_dispatch(HyperLUContext *ctx, HyperluJobType job);
void hyperlu_worker_main_entry(HyperluThreadWork *ws);
#if defined(__linux__) && !defined(__HYPERLU_INT64)
void hyperlu_wait_real_refactor_row(HyperLUContext *ctx, _uint_t row);
#endif

/* Solve / diagnostics (hyperlu_solve.c) */
void hyperlu_solve_branch(HyperLUContext *ctx, int tid, int backward);
int  hyperlu_solve_real(HyperLUContext *ctx, const _double_t *b, _double_t *x);
int  hyperlu_solve_complex(HyperLUContext *ctx, const _double_t *b, _double_t *x);
int  hyperlu_solve_trans_real(HyperLUContext *ctx, const _double_t *b, _double_t *x);
int  hyperlu_solve_trans_complex(HyperLUContext *ctx, const _double_t *b, _double_t *x);

/* C++ ABI vtable (hyperlu_vtable.c) */
const void *hyperlu_get_cpp_vtable(void);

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
    int *out_used_mc64);

int hyperlu_colamd_order(
    _uint_t n,
    const _uint_t *bp,
    const _uint_t *bi,
    int transpose,
    double dense_thresh,
    _uint_t *perm_out);

int hyperlu_camd_order(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *cset,
    _uint_t num_csets,
    double dense_thresh,
    _uint_t *perm_out);

#define HYPERLU_ORD_ND 10
#define HYPERLU_ORD_DIRECTED 11
#define HYPERLU_ORD_CONTRACT 12

int hyperlu_nd_camd_order(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                       double dense_thresh, _uint_t *perm_out);
int hyperlu_nd_camd_order_with_cost(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                 double dense_thresh, _uint_t *perm_out, HyperluOrderCand *cost);

#endif /* __HYPERLU_INTERNAL_H__ */
