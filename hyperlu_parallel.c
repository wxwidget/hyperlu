/*
 * hyperlu_parallel.c
 *
 * Persistent pthread worker pool with:
 *   - Parallel best-ordering selection
 *   - Adaptive dynamic DAG scheduling (cluster + pipeline modes)
 *     inspired by Chen et al. TCAD 2013
 *   - Zero-contention per-row execution with acquire/release row-done flags
 */

#include "hyperlu_internal.h"

#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

int hyperlu_front_barrier(int *count, unsigned int *state, int threads,
                       const volatile int *error)
{
    enum { SLEEPING = 1U, FAILED = 2U, FLAGS = SLEEPING | FAILED };
    unsigned int generation = __atomic_load_n(state, __ATOMIC_RELAXED) & ~(unsigned int)FLAGS;
    if (__atomic_add_fetch(count, 1, __ATOMIC_ACQ_REL) == threads)
    {
        /* Publish one outcome for this phase before anyone can start the next. */
        unsigned int next = generation + 4U;
        if (error && __atomic_load_n(error, __ATOMIC_RELAXED) != HYPERLU_OK) next |= FAILED;
        __atomic_store_n(count, 0, __ATOMIC_RELAXED);
#ifdef __linux__
        unsigned int old = __atomic_exchange_n(state, next, __ATOMIC_RELEASE);
        if (old & SLEEPING) syscall(SYS_futex, state, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#else
        __atomic_store_n(state, next, __ATOMIC_RELEASE);
#endif
        return (next & FAILED) != 0;
    }

    unsigned int current;
    for (int spins = 0; spins < 128; ++spins)
    {
        current = __atomic_load_n(state, __ATOMIC_ACQUIRE);
        if ((current & ~(unsigned int)FLAGS) != generation) return (current & FAILED) != 0;
#if defined(__x86_64__) || defined(__i386__)
        __asm__ __volatile__("pause");
#endif
    }

    while (((current = __atomic_load_n(state, __ATOMIC_ACQUIRE)) & ~(unsigned int)FLAGS) == generation)
    {
#ifdef __linux__
        unsigned int sleeping = current | SLEEPING;
        /* Preserve the phase status and publish a waiter before entering futex. */
        if ((current & SLEEPING) ||
            __atomic_compare_exchange_n(state, &current, sleeping, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        {
            if (syscall(SYS_futex, state, FUTEX_WAIT_PRIVATE, sleeping, NULL, NULL, 0) < 0 &&
                errno != EAGAIN && errno != EINTR)
                sched_yield();
        }
#else
        sched_yield();
#endif
    }
    return (current & FAILED) != 0;
}

#if defined(__linux__) && !defined(__HYPERLU_INT64)
/* Row completion generations stay below this bit. */
#define HYPERLU_ROW_WAITING ((_uint_t)1U << 31)

void hyperlu_wait_real_refactor_row(HyperLUContext *ctx, _uint_t row)
{
    /* A failed row may never publish completion. Recheck the job error periodically. */
    const struct timespec timeout = {0, 100000};
    _uint_t *state = &ctx->par_row_done[row];
    _uint_t done = ctx->par_done_gen;
    for (;;)
    {
        _uint_t value = __atomic_load_n(state, __ATOMIC_ACQUIRE);
        if (value == done || __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED) != HYPERLU_OK)
            return;
        _uint_t waiting = value | HYPERLU_ROW_WAITING;
        if ((value & HYPERLU_ROW_WAITING) ||
            __atomic_compare_exchange_n(state, &value, waiting, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        {
            if (syscall(SYS_futex, state, FUTEX_WAIT_PRIVATE, waiting, &timeout, NULL, 0) < 0 &&
                errno != EAGAIN && errno != EINTR && errno != ETIMEDOUT)
                sched_yield();
        }
    }
}
#endif

static void run_worker_job(HyperluThreadWork *ws, HyperluJobType job)
{
    HyperLUContext *ctx = ws->ctx;
    _uint_t n = ctx->n;

    if (job == HYPERLU_JOB_PACK_REAL)
    {
        hyperlu_pack_real_worker(ctx);
        return;
    }

    if (job == HYPERLU_JOB_FORWARD || job == HYPERLU_JOB_BACKWARD)
    {
        hyperlu_solve_branch(ctx, ws->tid, job == HYPERLU_JOB_BACKWARD);
        return;
    }

    if (job == HYPERLU_JOB_ORDERING)
    {
        for (;;)
        {
            int idx = __atomic_fetch_add(&ctx->par_order_next, 1, __ATOMIC_RELAXED);
            if (idx >= ctx->par_order_count) break;
            /* A rejected shortlist retains both owned permutations. */
            if (!ctx->par_order_cands[idx].perm)
                hyperlu_run_ordering_candidate(ctx, &ctx->par_order_cands[idx]);
        }
        return;
    }

    if (job == HYPERLU_JOB_MF_REAL)
    {
        hyperlu_mf_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == HYPERLU_JOB_MF_SOLVE_REAL)
    {
        hyperlu_mf_solve_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == HYPERLU_JOB_MF_CPLX)
    {
        hyperlu_mf_worker_complex_entry(ctx, ws->tid);
        return;
    }

    if (job == HYPERLU_JOB_MF_SOLVE_CPLX)
    {
        hyperlu_mf_solve_complex_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == HYPERLU_JOB_MF_REAL_EXT)
    {
        hyperlu_mf_worker_real_ext_entry(ctx, ws->tid);
        return;
    }

    if (job == HYPERLU_JOB_MF_SOLVE_REAL_EXT)
    {
        hyperlu_mf_solve_real_ext_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == HYPERLU_JOB_FACTOR_COMPLEX_DYN)
    {
        hyperlu_factorize_complex_dyn_worker(ctx, ws);
        return;
    }

    /* Factorization / Refactorization */
    {
        int is_cplx = (job == HYPERLU_JOB_FACTOR_COMPLEX || job == HYPERLU_JOB_REFACTOR_COMPLEX);
        int is_refac = (job == HYPERLU_JOB_REFACTOR_REAL || job == HYPERLU_JOB_REFACTOR_COMPLEX);
        int rc = hyperlu_ws_ensure(ws, n, is_cplx);
        if (rc != HYPERLU_OK)
        {
            int expected = HYPERLU_OK;
            __atomic_compare_exchange_n(&ctx->par_error, &expected, rc, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            return;
        }
        if (is_refac && !is_cplx && n > 0 && ws->w_dirty)
            memset(ws->w_real, 0, (size_t)n * sizeof(_double_t));
        ws->w_dirty = 1;

        ws->flops = 0.0;
        ws->nnz_l = 0;
        ws->nnz_u = 0;
        ws->offdiag_pivots = 0;
        ws->perturbed_pivots = 0;
        ws->status = HYPERLU_OK;

        /* Independent branches share no pivot rows. Join before the tail. */
        if (!is_cplx && ctx->branch_job)
        {
            _uint_t lo = ctx->branch_job->cut[ws->tid];
            _uint_t hi = ctx->branch_job->cut[ws->tid + 1];
            if (ctx->branch_job == &ctx->btf_plan)
                rc = hyperlu_replay_btf(ctx, ws, lo, hi);
            else
            {
                for (_uint_t k = lo; k < hi; ++k)
                {
                    rc = is_refac ? hyperlu_refactorize_real_row(ctx, ws, ctx->par_ax, k)
                                  : hyperlu_factorize_real_row(ctx, ws, ctx->par_ax, k);
                    if (rc != HYPERLU_OK) break;
                }
            }
            if (rc != HYPERLU_OK)
            {
                int expected = HYPERLU_OK;
                if (__atomic_compare_exchange_n(&ctx->par_error, &expected, rc, 0,
                                                __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                    ctx->par_singular_row = ws->singular_row;
                return;
            }
            ws->w_dirty = !is_refac;
            return;
        }

        /*
         * Two-Mode Adaptive Dynamic Scheduling (Chen et al., TCAD 2013):
         *   Phase A (Cluster Mode): Wide levels (size >= 12 * threads) have ZERO
         *     inter-row dependencies within a level. Workers grab cache-friendly
         *     chunks of rows with zero atomic dependency waits, then sync via a
         *     fast atomic sense-reversing spin barrier.
         *   Phase B (Pipeline Mode): Once the frontier narrows near the top of the
         *     elimination tree, switch permanently to lock-free dynamic pipelining
         *     with per-row acquire/release `par_row_done[j]` flags.
         */
        {
            _uint_t lv;
            _uint_t n_lv = ctx->num_levels;
            int n_act = ctx->workers_active;
            _uint_t cluster_thresh = (_uint_t)(n_act * 24);
            _uint_t pipe_start = n;
            _uint_t done_gen = ctx->par_done_gen;
            int my_gen = 0;

            /* Phase A: Cluster mode over wide levels */
            for (lv = 0; lv < n_lv; ++lv)
            {
                _uint_t ls = ctx->level_ptr[lv];
                _uint_t le = ctx->level_ptr[lv + 1];
                _uint_t lsz = le - ls;
                _uint_t chunk;
                if (lsz < cluster_thresh)
                {
                    pipe_start = ls;
                    break;
                }
                chunk = lsz / (_uint_t)(n_act * 3);
                if (chunk < 1) chunk = 1;
                if (chunk > 64) chunk = 64;

                /* Race-free spin barrier: last arriving thread sets level state before release */
                {
                    int target_gen = my_gen + 1;
                    if (__atomic_add_fetch(&ctx->par_barrier_cnt, 1, __ATOMIC_ACQ_REL) == n_act)
                    {
                        ctx->par_need_wait = 0;
                        __atomic_store_n(&ctx->par_lvl_next, ls, __ATOMIC_RELAXED);
                        __atomic_store_n(&ctx->par_barrier_cnt, 0, __ATOMIC_RELAXED);
                        __atomic_store_n(&ctx->par_barrier_gen, target_gen, __ATOMIC_RELEASE);
                    }
                    else
                    {
                        int spins = 0;
                        while (__atomic_load_n(&ctx->par_barrier_gen, __ATOMIC_ACQUIRE) < target_gen)
                        {
                            if (++spins < 256)
                            {
#if defined(__x86_64__) || defined(_M_X64)
                                __asm__ __volatile__("pause");
#endif
                            }
                            else
                            {
                                sched_yield();
                                spins = 0;
                            }
                        }
                    }
                    my_gen = target_gen;
                }

                for (;;)
                {
                    _uint_t p0, p1, p;
                    if (__atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED) != HYPERLU_OK)
                        break;
                    p0 = __atomic_fetch_add(&ctx->par_lvl_next, chunk, __ATOMIC_RELAXED);
                    if (p0 >= le) break;
                    p1 = p0 + chunk;
                    if (p1 > le) p1 = le;
                    for (p = p0; p < p1; ++p)
                    {
                        _uint_t k = ctx->level_rows[p];
                        if (is_refac)
                            rc = is_cplx ? hyperlu_refactorize_complex_row(ctx, ws, ctx->par_ax, k)
                                         : hyperlu_refactorize_real_row(ctx, ws, ctx->par_ax, k);
                        else
                            rc = is_cplx ? hyperlu_factorize_complex_row(ctx, ws, ctx->par_ax, k)
                                         : hyperlu_factorize_real_row(ctx, ws, ctx->par_ax, k);
                        if (rc != HYPERLU_OK)
                        {
                            int expected = HYPERLU_OK;
                            if (__atomic_compare_exchange_n(&ctx->par_error, &expected, rc, 0,
                                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                                ctx->par_singular_row = ws->singular_row;
                            break;
                        }
                        /* Mark done with generation stamp (read by pipeline tail) */
                        __atomic_store_n(&ctx->par_row_done[k], done_gen, __ATOMIC_RELAXED);
                    }
                }
            }

            /* Phase B: Barrier, then lock-free dynamic pipeline over remaining rows [pipe_start..n) */
            if (pipe_start < n)
            {
                {
                    int target_gen = my_gen + 1;
                    if (__atomic_add_fetch(&ctx->par_barrier_cnt, 1, __ATOMIC_ACQ_REL) == n_act)
                    {
                        ctx->par_need_wait = 1;
                        __atomic_store_n(&ctx->par_next_row, pipe_start, __ATOMIC_RELAXED);
                        __atomic_store_n(&ctx->par_barrier_cnt, 0, __ATOMIC_RELAXED);
                        __atomic_store_n(&ctx->par_barrier_gen, target_gen, __ATOMIC_RELEASE);
                    }
                    else
                    {
                        int spins = 0;
                        while (__atomic_load_n(&ctx->par_barrier_gen, __ATOMIC_ACQUIRE) < target_gen)
                        {
                            if (++spins < 256)
                            {
#if defined(__x86_64__) || defined(_M_X64)
                                __asm__ __volatile__("pause");
#endif
                            }
                            else
                            {
                                sched_yield();
                                spins = 0;
                            }
                        }
                    }
                    my_gen = target_gen;
                }

                for (;;)
                {
                    _uint_t pos, k;
                    if (__atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED) != HYPERLU_OK)
                        break;
                    pos = __atomic_fetch_add(&ctx->par_next_row, 1, __ATOMIC_RELAXED);
                    if (pos >= n) break;
                    k = ctx->level_rows[pos];
                    if (is_refac)
                        rc = is_cplx ? hyperlu_refactorize_complex_row(ctx, ws, ctx->par_ax, k)
                                     : hyperlu_refactorize_real_row(ctx, ws, ctx->par_ax, k);
                    else
                        rc = is_cplx ? hyperlu_factorize_complex_row(ctx, ws, ctx->par_ax, k)
                                     : hyperlu_factorize_real_row(ctx, ws, ctx->par_ax, k);
                    if (rc != HYPERLU_OK)
                    {
                        int expected = HYPERLU_OK;
                        if (__atomic_compare_exchange_n(&ctx->par_error, &expected, rc, 0,
                                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                            ctx->par_singular_row = ws->singular_row;
                        break;
                    }
#if defined(__linux__) && !defined(__HYPERLU_INT64)
                    if (is_refac && !is_cplx && ctx->cfg[2] <= 0.0)
                    {
                        _uint_t old = __atomic_exchange_n(&ctx->par_row_done[k], done_gen, __ATOMIC_RELEASE);
                        if (old & HYPERLU_ROW_WAITING)
                            syscall(SYS_futex, &ctx->par_row_done[k], FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
                    }
                    else
#endif
                        __atomic_store_n(&ctx->par_row_done[k], done_gen, __ATOMIC_RELEASE);
                }
            }
            if (is_refac && !is_cplx && __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED) == HYPERLU_OK)
                ws->w_dirty = 0;
        }
    }
}

void hyperlu_worker_main_entry(HyperluThreadWork *ws)
{
    HyperLUContext *ctx = ws->ctx;
    int last_gen = 0;

    for (;;)
    {
        HyperluJobType job;
        pthread_mutex_lock(&ctx->job_mutex);
        while (ctx->job_gen == last_gen && !ctx->stop_pool)
        {
            pthread_cond_wait(&ctx->job_cond, &ctx->job_mutex);
        }
        if (ctx->stop_pool)
        {
            pthread_mutex_unlock(&ctx->job_mutex);
            break;
        }
        last_gen = ctx->job_gen;
        job = ctx->job_type;
        pthread_mutex_unlock(&ctx->job_mutex);

        if (job == HYPERLU_JOB_STOP) break;

        if (ws->tid < ctx->workers_active)
        {
            run_worker_job(ws, job);
        }

        pthread_mutex_lock(&ctx->job_mutex);
        ctx->workers_finished++;
        if (ctx->workers_finished >= ctx->pool_size)
            pthread_cond_signal(&ctx->done_cond);
        pthread_mutex_unlock(&ctx->job_mutex);
    }
}

static void *worker_thread_trampoline(void *arg)
{
    HyperluThreadWork *ws = (HyperluThreadWork *)arg;
    hyperlu_worker_main_entry(ws);
    return NULL;
}

int HyperLU_CreateThreads(IHyperLU inst, int threads)
{
    HyperLUContext *ctx = (HyperLUContext *)inst;
    long ncpu;
    int i;

    if (!ctx) return HYPERLU_ERR_INVALID_HANDLE;
    if (ctx->threads_created) return HYPERLU_WARN_THREADS_EXIST;

    ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    if (threads < 0 || threads > (int)ncpu * 2)
    {
        hyperlu_set_err(ctx, "invalid thread count");
        return HYPERLU_ERR_ARGUMENT;
    }
    if (threads == 0) threads = (int)ncpu;
    if (threads > 256) threads = 256;

    ctx->pool_size = threads;
    ctx->workers = (HyperluThreadWork *)hyperlu_calloc(ctx, (size_t)threads, sizeof(HyperluThreadWork));
    if (!ctx->workers) return HYPERLU_ERR_OOM;

    pthread_mutex_init(&ctx->job_mutex, NULL);
    pthread_cond_init(&ctx->job_cond, NULL);
    pthread_cond_init(&ctx->done_cond, NULL);
    ctx->job_type = HYPERLU_JOB_NONE;
    ctx->job_gen = 0;
    ctx->stop_pool = 0;

    for (i = 0; i < threads; ++i)
    {
        ctx->workers[i].tid = i;
        ctx->workers[i].ctx = ctx;
        hyperlu_arena_init(&ctx->workers[i].arena, 256 * 1024);
        if (pthread_create(&ctx->workers[i].handle, NULL, worker_thread_trampoline, &ctx->workers[i]) != 0)
        {
            /* Cleanup already-created threads */
            int j;
            pthread_mutex_lock(&ctx->job_mutex);
            ctx->stop_pool = 1;
            pthread_cond_broadcast(&ctx->job_cond);
            pthread_mutex_unlock(&ctx->job_mutex);
            for (j = 0; j < i; ++j)
            {
                pthread_join(ctx->workers[j].handle, NULL);
                hyperlu_ws_destroy(&ctx->workers[j]);
            }
            hyperlu_arena_destroy(&ctx->workers[i].arena);
            pthread_mutex_destroy(&ctx->job_mutex);
            pthread_cond_destroy(&ctx->job_cond);
            pthread_cond_destroy(&ctx->done_cond);
            hyperlu_free(ctx, ctx->workers, (size_t)threads * sizeof(HyperluThreadWork));
            ctx->workers = NULL;
            ctx->pool_size = 0;
            hyperlu_set_err(ctx, "pthread_create failed");
            return HYPERLU_ERR_THREAD_FAIL;
        }
    }

    ctx->threads_created = 1;
    ctx->num_threads = threads;
    return HYPERLU_OK;
}

int HyperLU_SetThreadSchedule(IHyperLU inst, _thread_sched_t op, const int param[])
{
    HyperLUContext *ctx = (HyperLUContext *)inst;
    long ncpu;
    int i, j;

    if (!ctx) return HYPERLU_ERR_INVALID_HANDLE;
    if (!ctx->threads_created) return HYPERLU_ERR_NO_THREADS;

    ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;

    if (op == THREAD_BINDING_ALL)
    {
        int start, span;
        if (!param) return HYPERLU_WARN_THREAD_SCHED;
        start = param[0];
        span = param[1];
        if (start < 0 || span < 1) return HYPERLU_WARN_THREAD_SCHED;
        for (i = 0; i < ctx->pool_size; ++i)
        {
            cpu_set_t set;
            CPU_ZERO(&set);
            for (j = 0; j < span; ++j)
            {
                int cpu = (start + i * span + j) % (int)ncpu;
                CPU_SET(cpu, &set);
            }
            if (pthread_setaffinity_np(ctx->workers[i].handle, sizeof(set), &set) != 0)
                return HYPERLU_WARN_THREAD_SCHED;
        }
        hyperlu_schur_copy_affinity(ctx);
        return HYPERLU_OK;
    }
    else if (op == THREAD_BINDING_ONE)
    {
        int tid, cnt;
        cpu_set_t set;
        if (!param) return HYPERLU_WARN_THREAD_SCHED;
        tid = param[0];
        cnt = param[1];
        if (tid < 0 || tid >= ctx->pool_size || cnt < 1) return HYPERLU_WARN_THREAD_SCHED;
        CPU_ZERO(&set);
        for (j = 0; j < cnt; ++j)
        {
            int cpu = param[2 + j];
            if (cpu >= 0 && cpu < (int)ncpu) CPU_SET(cpu, &set);
        }
        if (pthread_setaffinity_np(ctx->workers[tid].handle, sizeof(set), &set) != 0)
            return HYPERLU_WARN_THREAD_SCHED;
        hyperlu_schur_copy_affinity(ctx);
        return HYPERLU_OK;
    }
    else if (op == THREAD_UNBINDING_ALL || op == THREAD_UNBINDING_ONE)
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (j = 0; j < (int)ncpu && j < CPU_SETSIZE; ++j) CPU_SET(j, &set);
        if (op == THREAD_UNBINDING_ALL)
        {
            for (i = 0; i < ctx->pool_size; ++i)
                pthread_setaffinity_np(ctx->workers[i].handle, sizeof(set), &set);
        }
        else
        {
            if (!param || param[0] < 0 || param[0] >= ctx->pool_size)
                return HYPERLU_WARN_THREAD_SCHED;
            pthread_setaffinity_np(ctx->workers[param[0]].handle, sizeof(set), &set);
        }
        hyperlu_schur_copy_affinity(ctx);
        return HYPERLU_OK;
    }

    return HYPERLU_ERR_ARGUMENT;
}

int HyperLU_DestroyThreads(IHyperLU inst)
{
    HyperLUContext *ctx = (HyperLUContext *)inst;
    int i;
    if (!ctx) return HYPERLU_ERR_INVALID_HANDLE;
    hyperlu_schur_destroy_threads(ctx);
    if (!ctx->threads_created) return HYPERLU_OK;

    pthread_mutex_lock(&ctx->job_mutex);
    ctx->stop_pool = 1;
    ctx->job_type = HYPERLU_JOB_STOP;
    ctx->job_gen++;
    pthread_cond_broadcast(&ctx->job_cond);
    pthread_mutex_unlock(&ctx->job_mutex);

    for (i = 0; i < ctx->pool_size; ++i)
    {
        pthread_join(ctx->workers[i].handle, NULL);
        hyperlu_ws_destroy(&ctx->workers[i]);
    }

    pthread_mutex_destroy(&ctx->job_mutex);
    pthread_cond_destroy(&ctx->job_cond);
    pthread_cond_destroy(&ctx->done_cond);

    hyperlu_free(ctx, ctx->workers, (size_t)ctx->pool_size * sizeof(HyperluThreadWork));
    ctx->workers = NULL;
    ctx->pool_size = 0;
    ctx->num_threads = 0;
    ctx->threads_created = 0;
    return HYPERLU_OK;
}

int hyperlu_parallel_dispatch(HyperLUContext *ctx, HyperluJobType job)
{
    if (!ctx->threads_created || ctx->active_threads <= 1)
    {
        return HYPERLU_ERR_NO_THREADS;
    }

    ctx->par_error = HYPERLU_OK;
    ctx->par_next_row = 0;
    ctx->par_lvl_next = 0;
    ctx->par_need_wait = 0;
    ctx->par_barrier_cnt = 0;
    ctx->par_barrier_gen = 0;

    pthread_mutex_lock(&ctx->job_mutex);
    int participate = job == HYPERLU_JOB_REFACTOR_REAL && ctx->branch_job == &ctx->btf_plan;
    ctx->workers_active = ctx->active_threads - participate;
    ctx->workers_finished = 0;
    ctx->job_type = job;
    ctx->job_gen++;
    pthread_cond_broadcast(&ctx->job_cond);

    /* Only worker zero is active for this job. The caller owns scratch
     * slot one until the join and continues with the shared tail. */
    if (participate)
    {
        pthread_mutex_unlock(&ctx->job_mutex);
        run_worker_job(&ctx->workers[1], job);
        pthread_mutex_lock(&ctx->job_mutex);
    }
    while (ctx->workers_finished < ctx->pool_size)
    {
        pthread_cond_wait(&ctx->done_cond, &ctx->job_mutex);
    }
    pthread_mutex_unlock(&ctx->job_mutex);

    return ctx->par_error;
}

int hyperlu_decide_threads(HyperLUContext *ctx, int req_threads, int is_refac)
{
    int use_t;
    if (!ctx->threads_created || ctx->pool_size <= 1) return 1;
    if (req_threads == 1) return 1;
    if (req_threads <= 0 || req_threads > ctx->pool_size) use_t = ctx->pool_size;
    else use_t = req_threads;

    /* Automatic serial/parallel control (cfg[13] != 0):
     * avoid thread wakeup/barrier overhead on very small matrices.
     * Note: stat[3] stores structural (real) flop count; complex costs ~4x more! */
    if (is_refac && ctx->btf_rows) return 2;
    if (ctx->cfg[13] != 0.0)
    {
        size_t nnz_est = is_refac ? (ctx->nnz_l + ctx->nnz_u) : ctx->nnz;
        double fl_est = ctx->stat[3] * (ctx->is_complex ? 4.0 : 1.0);
        double min_fl = is_refac ? 4.0e6 : 5.0e6;
        if (ctx->mf_valid && ctx->mf_is_ext && (ctx->nnz_l + ctx->nnz_u) < 400000ULL)
            min_fl = 2.5e7;
        if (ctx->n > 0 && ctx->stat[3] > 0.0 && (ctx->stat[3] / (double)ctx->n) < 300.0 && ctx->n < 20000)
            min_fl = 6.0e6;
        if (is_refac && ctx->n < 1500) return 1;
        if (fl_est > 0.0 && fl_est < min_fl) return 1;
        if (fl_est <= 0.0 && nnz_est < 60000) return 1;
        if (ctx->num_levels > ctx->n / 2 && ctx->n < 2000) return 1;
    }
    return use_t;
}
