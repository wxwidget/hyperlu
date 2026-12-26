//a simple C++ wrapper of HYPERLU
//version 202110
#ifndef __HYPERLU_CPP__
#define __HYPERLU_CPP__

#ifndef __cplusplus
#error MUST USE C++!
#endif

#include "hyperlu.h"

class CHyperLU
{
public:
	inline CHyperLU()
	{
		ctx = NULL;
		ctrl = NULL;
		info = NULL;
		last_err = NULL;
	}
	inline ~CHyperLU()
	{
		if (ctx != NULL)
		{
			HyperLU_Free(ctx);
		}
	}
	inline void SetConfiguration(const int id, const _double_t value)
	{
		ctrl[id] = value;
	}
	inline _double_t GetInformation(const int id)
	{
		return info[id];
	}
	inline const char *GetLastErrorMsg()
	{
		return last_err;
	}
	//@1
	inline int Initialize()
	{
		return HyperLU_Initialize(&ctx, &ctrl, &info, &last_err);
	}
	//@2
	inline int Free()
	{
		ctrl = NULL;
		info = NULL;
		last_err = NULL;
		if (ctx != NULL)
		{
			HyperLU_Free(ctx);
			ctx = NULL;
			return __OK;
		}
		else return -1;
	}
	//@3
	inline int Analyze(_uint_t n, const _double_t *ax, const _uint_t *ai, const _uint_t *ap,
		_matrix_type_t mtype, _uint_t *rp_user = NULL, _uint_t *cp_user = NULL, _double_t
		*row_scale = NULL, _double_t *col_scale = NULL)
	{
		return HyperLU_Analyze(ctx, n, ax, ai, ap, mtype, rp_user, cp_user, row_scale, col_scale);
	}
	//@4
	inline int CreateThreads(int threads = 0)
	{
		return HyperLU_CreateThreads(ctx, threads);
	}
	//@5
	inline int DestroyThreads()
	{
		return HyperLU_DestroyThreads(ctx);
	}
	//@6
	inline int SetThreadSchedule(_thread_sched_t op, const int *param)
	{
		return HyperLU_SetThreadSchedule(ctx, op, param);
	}
	//@7
	inline int Factorize(const _double_t *ax, int threads = 0)
	{
		return HyperLU_Factorize(ctx, ax, threads);
	}
	//@8
	inline int ReFactorize(const _double_t *ax, int threads = 0)
	{
		return HyperLU_ReFactorize(ctx, ax, threads);
	}
	//@9
	inline int Solve(_double_t *b, _double_t *x)
	{
		return HyperLU_Solve(ctx, b, x);
	}
	//@10
	inline int Refine(const _double_t *ax, const _double_t *b, _double_t *x)
	{
		return HyperLU_Refine(ctx, ax, b, x);
	}
	//@11
	inline int Flops(int threads, _double_t *fflops, _double_t *sflops)
	{
		return HyperLU_Flops(ctx, threads, fflops, sflops);
	}
	//@12
	inline int MemoryTraffic(_double_t *fcomm, _double_t *scomm)
	{
		return HyperLU_MemoryTraffic(ctx, fcomm, scomm);
	}
	//@13
	inline int GetFactors(_double_t *lx, _uint_t *li, _size_t *lp, _double_t *ux, _uint_t *ui, _size_t *up,
		bool sort, _uint_t *row_perm, _uint_t *col_perm, _double_t *row_scale, _double_t *col_scale)
	{
		return HyperLU_GetFactors(ctx, lx, li, lp, ux, ui, up, sort, row_perm, col_perm, row_scale, col_scale);
	}
	//@14
	inline int ConditionNumber(const _double_t *ax, _double_t *cond)
	{
		return HyperLU_ConditionNumber(ctx, ax, cond);
	}
	//@15
	inline int MemoryUsage(_size_t *memuse)
	{
		return HyperLU_MemoryUsage(ctx, memuse);
	}
	//@16
	inline int Determinant(_double_t *det_coef, _double_t *det_exp)
	{
		return HyperLU_Determinant(ctx, det_coef, det_exp);
	}
	//@17
	inline int DrawFactors(const char *file, int size)
	{
		return HyperLU_DrawFactors(ctx, file, size);
	}
	//@18
	inline int FactorizeMatrix(const _double_t *ax, int threads = 0)
	{
		return HyperLU_FactorizeMatrix(ctx, ax, threads);
	}
	//@19
	inline int SolveAndRefine(const _double_t *ax, const _double_t *b, _double_t *x)
	{
		return HyperLU_SolveAndRefine(ctx, ax, b, x);
	}
	//@20
	inline int Performance(int tsync, int threads, _double_t *perf)
	{
		return HyperLU_Performance(ctx, tsync, threads, perf);
	}
	//@21
	static inline int SparseResidual(_uint_t n, const _double_t *ax, const _uint_t *ai, const _uint_t *ap,
		const _double_t *b, const _double_t *x, _double_t *res, _matrix_type_t mtype)
	{
		return ::SparseResidual(n, ax, ai, ap, b, x, res, mtype);
	}
	//@22
	static inline int SparseTranspose(_uint_t n, _double_t *ax, _uint_t *ai, _uint_t *ap, _transpose_t op)
	{
		return ::SparseTranspose(n, ax, ai, ap, op);
	}
	//@23
	static inline int ReadMatrixMarketFile(const char *file, _uint_t *row, _uint_t *col, _uint_t *nnz,
		_double_t *ax, _uint_t *ai, _uint_t *ap, _bool_t *is_dense, _bool_t *is_complex, int *is_symmetric)
	{
		return ::ReadMatrixMarketFile(file, row, col, nnz, ax, ai, ap, is_dense, is_complex, is_symmetric);
	}
	//@24
	static inline int WriteMatrixMarketFile(const char *file, _uint_t row, _uint_t col, _uint_t nnz,
		const _double_t *ax, const _uint_t *ai, const _uint_t *ap, _bool_t is_dense, _bool_t is_complex, int is_symmetric)
	{
		return ::WriteMatrixMarketFile(file, row, col, nnz, ax, ai, ap, is_dense, is_complex, is_symmetric);
	}
	//@25
	static inline int SparseHalfToSymmetricFull(_uint_t n, const _double_t *ax, const _uint_t *ai,
		const _uint_t *ap, _double_t *aax, _uint_t *aai, _uint_t *aap, _transpose_t op)
	{
		return ::SparseHalfToSymmetricFull(n, ax, ai, ap, aax, aai, aap, op);
	}
	//@26
	static inline int SparseDraw(_uint_t n, const _uint_t *ai, const _uint_t *ap, const char *file, int size)
	{
		return ::SparseDraw(n, ai, ap, file, size);
	}
	//@27
	static inline int PrintHyperLULicense(void (*fptr)(const char *))
	{
		return ::PrintHyperLULicense(fptr);
	}

private:
	IHyperLU ctx;

public:
	_double_t *ctrl;
	const _double_t *info;
	const char *last_err;
};

#endif
