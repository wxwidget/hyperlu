/*
 * hyperlu_vtable.c
 *
 * Pure-C Itanium C++ ABI vtable matching `struct _IHyperLU` in hyperlu.h
 * so native C++ callers like demo2.cpp work directly against libhyperlu.so
 * without needing any C++ code inside the solver library.
 */

#include "hyperlu_internal.h"

/* Slot order MUST match `struct _IHyperLU` in hyperlu.h verbatim! */
static int vt_Free(IHyperLU self)
{ return HyperLU_Free(self); }

static int vt_Analyze(IHyperLU self, _uint_t n, const _double_t ax[], const _uint_t ai[],
                      const _uint_t ap[], _matrix_type_t mtype, _uint_t rp[], _uint_t cp[],
                      _double_t rs[], _double_t cs[])
{ return HyperLU_Analyze(self, n, ax, ai, ap, mtype, rp, cp, rs, cs); }

static int vt_CreateThreads(IHyperLU self, int threads)
{ return HyperLU_CreateThreads(self, threads); }

static int vt_SetThreadSchedule(IHyperLU self, _thread_sched_t op, const int param[])
{ return HyperLU_SetThreadSchedule(self, op, param); }

static int vt_DestroyThreads(IHyperLU self)
{ return HyperLU_DestroyThreads(self); }

static int vt_Factorize(IHyperLU self, const _double_t ax[], int threads)
{ return HyperLU_Factorize(self, ax, threads); }

static int vt_ReFactorize(IHyperLU self, const _double_t ax[], int threads)
{ return HyperLU_ReFactorize(self, ax, threads); }

static int vt_Solve(IHyperLU self, _double_t b[], _double_t x[])
{ return HyperLU_Solve(self, b, x); }

static int vt_Refine(IHyperLU self, const _double_t ax[], const _double_t b[], _double_t x[])
{ return HyperLU_Refine(self, ax, b, x); }

static int vt_Flops(IHyperLU self, int threads, _double_t fflops[], _double_t *sflops)
{ return HyperLU_Flops(self, threads, fflops, sflops); }

static int vt_MemoryTraffic(IHyperLU self, _double_t *fcomm, _double_t *scomm)
{ return HyperLU_MemoryTraffic(self, fcomm, scomm); }

static int vt_GetFactors(IHyperLU self, _double_t lx[], _uint_t li[], _size_t lp[],
                         _double_t ux[], _uint_t ui[], _size_t up[], _bool_t sort,
                         _uint_t rp[], _uint_t cp[], _double_t rs[], _double_t cs[])
{ return HyperLU_GetFactors(self, lx, li, lp, ux, ui, up, sort, rp, cp, rs, cs); }

static int vt_ConditionNumber(IHyperLU self, const _double_t ax[], _double_t *cond)
{ return HyperLU_ConditionNumber(self, ax, cond); }

static int vt_MemoryUsage(IHyperLU self, _size_t *memuse)
{ return HyperLU_MemoryUsage(self, memuse); }

static int vt_Performance(IHyperLU self, int tsync, int threads, _double_t perf[4])
{ return HyperLU_Performance(self, tsync, threads, perf); }

static int vt_Determinant(IHyperLU self, _double_t *det_coef, _double_t *det_expn)
{ return HyperLU_Determinant(self, det_coef, det_expn); }

static int vt_DrawFactors(IHyperLU self, const char file[], int size)
{ return HyperLU_DrawFactors(self, file, size); }

static int vt_FactorizeMatrix(IHyperLU self, const _double_t ax[], int threads)
{ return HyperLU_FactorizeMatrix(self, ax, threads); }

static int vt_SolveAndRefine(IHyperLU self, const _double_t ax[], const _double_t b[], _double_t x[])
{ return HyperLU_SolveAndRefine(self, ax, b, x); }

/* Complete Itanium C++ ABI vtable (offset-to-top, typeinfo, then virtual slots) */
typedef struct HyperluCppVtableBlock
{
    void *offset_to_top;
    void *typeinfo;
    void *slots[19];
} HyperluCppVtableBlock;

static const HyperluCppVtableBlock g_vtable_block = {
    NULL,
    NULL,
    {
        (void *)vt_Free,
        (void *)vt_Analyze,
        (void *)vt_CreateThreads,
        (void *)vt_SetThreadSchedule,
        (void *)vt_DestroyThreads,
        (void *)vt_Factorize,
        (void *)vt_ReFactorize,
        (void *)vt_Solve,
        (void *)vt_Refine,
        (void *)vt_Flops,
        (void *)vt_MemoryTraffic,
        (void *)vt_GetFactors,
        (void *)vt_ConditionNumber,
        (void *)vt_MemoryUsage,
        (void *)vt_Performance,
        (void *)vt_Determinant,
        (void *)vt_DrawFactors,
        (void *)vt_FactorizeMatrix,
        (void *)vt_SolveAndRefine
    }
};

const void *hyperlu_get_cpp_vtable(void)
{
    /* vptr points to slots[0], directly after offset_to_top and typeinfo */
    return (const void *)&g_vtable_block.slots[0];
}
