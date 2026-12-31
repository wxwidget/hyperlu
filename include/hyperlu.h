/*
Interface of HYPERLU
Version: 202110
Copyrighted by NICS Laboratory, Tsinghua University and Xiaoming Chen

HYPERLU is a parallel sparse solver designed for MNA-based SPICE simulation problems.
*/

/** @file hyperlu.h
 * @brief Public sparse direct solver interface.
 */

#ifndef __HYPERLU__
#define __HYPERLU__

#include "hyperlu_common.h"

/*-------------------------------------------------------------------------------------------------*/
/*Specification of statistical information (_double_t stat[32])                                    */
/*-------------------------------------------------------------------------------------------------*/
/*
stat[0]: runtime of HyperLU_Analyze
stat[1]: runtime of HyperLU_Factorize, HyperLU_ReFactorize, or HyperLU_FactorizeMatrix
stat[2]: runtime of HyperLU_Solve or HyperLU_SolveAndRefine
stat[3]: predicted # of flops
stat[4]: predicted NNZ(L+U-I)
stat[5]: height of etree
stat[6]: runtime of HyperLU_Refine
stat[7]: # of iterations performed by HyperLU_Refine
stat[8]: NNZ(L+U-I)
stat[9]: NNZ(L)
stat[10]: NNZ(U)
stat[11]: # of off-diagonal pivots
stat[12]: # of supernodes
stat[13]: # of perturbed pivots
stat[14]: # of factorizations performed
stat[15]: # of refactorizations performed
stat[16]: selected ordering method (12: independent-set reduction with AMO2 core)
stat[17]: factor algorithm
stat[18]: singular row index (in original order)
stat[29]: license expiration date (YYYYMMDD)
stat[30]: build time (YYYYMMDD.HHMMSS)
stat[31]: version of HYPERLU (YYYYMM)
*/

/*-------------------------------------------------------------------------------------------------*/
/*Specification of configuration (_double_t cfg[32])                                               */
/*-------------------------------------------------------------------------------------------------*/
/*
cfg[0]: enable built-in timer. [default] 0: no timer | >0: high-precision | <0: low-precision
cfg[1]: threshold for partial pivoting. [default] 0.001
cfg[2]: synchronization method. [default] <=0: blocked wait | >0: spin wait
cfg[3]: ordering method. 0: no ordering | 1: user-provided ordering | 2: selects the best one among
        built-in methods in parallel | 3: selects the best one among built-in methods in sequential. |
        4: AMD | 5: AMM | 6: AMO1 | 7: AMO2 | 8: AMO3 | 9: AMDF. [default] 2
cfg[4]: threshold for detecting dense rows in ordering. [default] 10.0
cfg[5]: whether to do static scaling. [default] 0
cfg[6]: parameter for pre-allocating memory. [default] 4.0
cfg[7]: memory growth factor. [default] 1.5
cfg[8]: # of columns for supernodes. [default] 80
cfg[9]: # of initial rows for supernodes. [default] 4
cfg[10]: parameter for pipeline scheduling. [default] 8
cfg[11]: parameter for load balance. [default] 0.95
cfg[12]: dynamic scaling. [default] 0: no scaling | >0: max-scaling | <0: sum-scaling
cfg[13]: whether to automatically control serial/parallel factorization. [default] 1
cfg[14]: max # of iterations for refinement. [default] 3
cfg[15]: residual threshold for refinement. [default] 1e-10
cfg[16]: pseudo condition number threshold for doing refinement. [default] 1e+12
cfg[17]: threshold for calling factorization or refactorization. [default] 5.0
cfg[18]: threshold for pivot perturbation. [default] 0
cfg[19]: threshold for garbage collection. [default] 2.0
cfg[20]: garbage collection every cfg[20] iterations. [default] 0 (no garbage collection)
cfg[21]: whether to enable faster solving for very sparse b. [default] 0
cfg[22]: metric for selecting best ordering method. [default] >=0: use flops | <0: use nnz
cfg[23]: whether to use new static pivoting method. [default] 1
cfg[24]: >0 before Analyze enables exact local updates for serial real multifrontal LU.
         Supply the full value array as usual. Unsupported plans use full replay. [default] 0
cfg[25]: optional extra contribution cache budget in MiB, set before Analyze with cfg[24]>0.
         Excludes snapshot and temporary planning storage. [default] 0
cfg[26]: experimental fixed-pivot rank updates for serial real multifrontal LU.
         Set >0 before Analyze together with cfg[24]>0. Up to 16 small slot
         changes may form up to four outer products. Check residuals as
         roundoff differs from replay. [default] 0
cfg[27]: For ORDERING_BEST_SEQUENTIAL with flop scoring, 0 screens AMO2/AMO3
         on sparse real graphs of at least 65536 vertices (including SCCs).
         First tries independent-set reduction on scaled real graphs with
         16384 to 1048576 vertices and average degree from 3 through 6.
         Positive enables the legacy shortlist above 512 vertices. Negative
         requests full search. Screening may increase fill. [default] 0
         With BEST_PARALLEL and a thread pool, zero enables paired AMO2/AMO3
         screening on the same scaled real graphs. At least one degree-one
         vertex per 256 vertices triggers a reduced-core trial first.
         Nonzero keeps full search in parallel mode.
*/

/*-------------------------------------------------------------------------------------------------*/
/*Specification of return code                                                                     */
/*-------------------------------------------------------------------------------------------------*/
/*
0: successful
-100: no license found
-101: license invalid
-102: license expired
-103: license restricted
-104: other license error
-1: invalid handle
-2: argument error
-3: out of memory
-4: structurally singular
-5: numerically singular
-6: input data error
-7: duplicated entries
-8: threads not created
-9: create threads failed
-10: matrix not analyzed
-11: matrix not factorized
-12: abnormal numerical values
-13: int32 overflow
-14: file cannot open
-15: functionality not supported
-255: unknown error
+1: set thread schedule failed
+2: static scaling invalid
+3: threads already created
+4: incorrect file name
*/

/*cfg[3]*/
typedef enum
{
	ORDERING_NATURAL = 0,
	ORDERING_USER,/*1*/
	ORDERING_BEST_PARALLEL,/*2*/
	ORDERING_BEST_SEQUENTIAL,/*3*/
	ORDERING_AMD,/*4*/
	ORDERING_AMM,/*5*/
	ORDERING_AMO1,/*6*/
	ORDERING_AMO2,/*7*/
	ORDERING_AMO3,/*8*/
	ORDERING_AMDF,/*9*/
} _ordering_t;

typedef enum
{
	MATRIX_ROW_REAL = 0,
	MATRIX_COLUMN_REAL,
	MATRIX_ROW_COMPLEX,
	MATRIX_COLUMN_COMPLEX,
} _matrix_type_t;

#define MATRIX_REAL_ROW			MATRIX_ROW_REAL
#define MATRIX_REAL_COLUMN		MATRIX_COLUMN_REAL
#define MATRIX_COMPLEX_ROW		MATRIX_ROW_COMPLEX
#define MATRIX_COMPLEX_COLUMN	MATRIX_COLUMN_COMPLEX

typedef enum
{
	THREAD_BINDING_ALL = 0,
	THREAD_BINDING_ONE,
	THREAD_UNBINDING_ALL,
	THREAD_UNBINDING_ONE,
} _thread_sched_t;

typedef enum
{
	TRANSPOSE_REAL = 0,
	TRANSPOSE_COMPLEX,
	TRANSPOSE_COMPLEX_CONJ,
} _transpose_t;

#ifdef __cplusplus
#ifdef _MSC_VER
#define __NOVTABLE __declspec(novtable)
#else
#define __NOVTABLE
#endif

typedef struct _IHyperLU *IHyperLU;
struct __NOVTABLE _IHyperLU
{
/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::Free: frees all internal data and destroys solver handle                                */
/*-------------------------------------------------------------------------------------------------*/
	virtual int Free
	(
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::Analyze: orders, pivots and scales the matrix                                           */
/*-------------------------------------------------------------------------------------------------*/
	virtual int Analyze
	(
		__IN _uint_t n,					/*matrix dimension*/
		__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
		__IN const _uint_t ai[],		/*length ap[n], column indexes*/
		__IN const _uint_t ap[],		/*length n+1, row pointers*/
		__IN _matrix_type_t mtype,		/*matrix type*/
		__INOROUT _uint_t row_perm[],	/*length n, user permutation or output (can be NULL)*/
		__INOROUT _uint_t col_perm[],	/*length n, user permutation or output (can be NULL)*/
		__OUT _double_t row_scale[],	/*length n, outputs row scaling vector (can be NULL)*/
		__OUT _double_t col_scale[]		/*length n, outputs column scaling vector (can be NULL)*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::CreateThreads: creates threads                                                          */
/*-------------------------------------------------------------------------------------------------*/
	virtual int CreateThreads
	(
		__IN int threads				/*# of threads. Set 0 to use all physical cores.
										Cannot exceed # of logical cores.*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::SetThreadSchedule: sets threads' scheduling-related parameters                          */
/*-------------------------------------------------------------------------------------------------*/
	virtual int SetThreadSchedule
	(
		__IN _thread_sched_t op,		/*operation code*/
		__IN const int param[]			/*op=THREAD_BINDING_ALL: binds threads to cores from param[0], each thread is bound to param[1] consecutive cores |
										op=THREAD_BINDING_ONE: param[0] specifies the thread id, param[1] specifies # of cores, param[2...] specify the cores |
										op=THREAD_UNBINDING_ALL: no param is needed | op=THREAD_UNBINDING_ONE: param[0] specifies the thread id*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::DestroyThreads: destroys threads                                                        */
/*-------------------------------------------------------------------------------------------------*/
	virtual int DestroyThreads
	(
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::Factorize: factorizes the matrix with partial pivoting                                  */
/*-------------------------------------------------------------------------------------------------*/
	virtual int Factorize
	(
		__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
		__IN int threads				/*# of threads. Set 0 to use all created threads*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::ReFactorize: refactorizes the matrix without partial pivoting                           */
/*-------------------------------------------------------------------------------------------------*/
	virtual int ReFactorize
	(
		__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
		__IN int threads				/*# of threads. Set 0 to use all created threads*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::Solve: forward/backward substitutions                                                   */
/*-------------------------------------------------------------------------------------------------*/
	virtual int Solve
	(
		__INANDOUT _double_t b[],		/*length n (_double_t or _complex_t), RHS (and solution if x is NULL)*/
		__OUT _double_t x[]				/*length n (_double_t or _complex_t), solution (can be NULL, overwrite b)*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::Refine: refines solution                                                                */
/*-------------------------------------------------------------------------------------------------*/
	virtual int Refine
	(
		__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
		__IN const _double_t b[],		/*length n (_double_t or _complex_t), RHS*/
		__INANDOUT _double_t x[]		/*length n (_double_t or _complex_t), solution*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::Flops: calculates # of flops for factorization and solving                              */
/*-------------------------------------------------------------------------------------------------*/
	virtual int Flops
	(
		__IN int threads,				/*# of threads*/
		__OUT _double_t fflops[],		/*returns # of flops of each thread in factorization*/
		__OUT _double_t *sflops			/*returns # of flops in solving*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::MemoryTraffic: calculates memory traffic for factorization and solving                  */
/*-------------------------------------------------------------------------------------------------*/
	virtual int MemoryTraffic
	(
		__OUT _double_t *fcomm,			/*returns memory traffic (in bytes) in factorization*/
		__OUT _double_t *scomm			/*returns memory traffic (in bytes) in solving*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::GetFactors: gets LU factors in CSR format                                               */
/*-------------------------------------------------------------------------------------------------*/
	virtual int GetFactors
	(
		__OUT _double_t lx[],			/*length lnz (_double_t or _complex_t), numerical values of L. lnz=stat[9]*/
		__OUT _uint_t li[],				/*length lnz, column indexes of L*/
		__OUT _size_t lp[],				/*length n+1, row pointers of L*/
		__OUT _double_t ux[],			/*length unz (_double_t or _complex_t), numerical values of U. unz=stat[10]*/
		__OUT _uint_t ui[],				/*length unz, column indexes of U*/
		__OUT _size_t up[],				/*length n+1, row pointers of U*/
		__IN _bool_t sort,				/*whether to sort each row of factors*/
		__OUT _uint_t row_perm[],		/*length n, row permutation (can be NULL)*/
		__OUT _uint_t col_perm[],		/*length n, column permutation (can be NULL)*/
		__OUT _double_t row_scale[],	/*length n, row scaling factors (can be NULL)*/
		__OUT _double_t col_scale[]		/*length n, column scaling factors (can be NULL)*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::ConditionNumber: estimates condition number                                             */
/*-------------------------------------------------------------------------------------------------*/
	virtual int ConditionNumber
	(
		__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
		__OUT _double_t *cond			/*returns condition number*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::MemoryUsage: calculates allocatd virtual memory (in bytes)                              */
/*-------------------------------------------------------------------------------------------------*/
	virtual int MemoryUsage
	(
		__OUT _size_t *memuse			/*returns used memory (in bytes)*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::Performance: estimates the performance                                                  */
/*-------------------------------------------------------------------------------------------------*/
	virtual int Performance
	(
		__IN int tsync,					/*cycles of inter-thread sync.*/
		__IN int threads,				/*# of threads*/
		__OUT _double_t perf[4]			/*length 4. perf[0]: theoretical max speedup; perf[1]: max speedup;
										perf[2]: ratio of waiting; perf[3]: ratio of sync*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::Determinant: estimates the determinant                                                  */
/*-------------------------------------------------------------------------------------------------*/
	virtual int Determinant
	(
		__OUT _double_t *det_coef,		/*_complex_t for complex matrix, returns coefficient part of det*/
		__OUT _double_t *det_expn		/*returns exponent part of det*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::DrawFactors: draws the profile of LU factors                                            */
/*-------------------------------------------------------------------------------------------------*/
	virtual int DrawFactors
	(
		__IN const char file[],			/*output file with .bmp suffix*/
		__IN int size					/*output image width/height*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::FactorizeMatrix (high level routine): factor or refactor                                */
/*-------------------------------------------------------------------------------------------------*/
	virtual int FactorizeMatrix
	(
		__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
		__IN int threads				/*# of threads. Set 0 to use all created threads*/
	) = 0;

/*-------------------------------------------------------------------------------------------------*/
/*IHyperLU::SolveAndRefine (high level routine): solves and refines the solution                    */
/*-------------------------------------------------------------------------------------------------*/
	virtual int SolveAndRefine
	(
		__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
		__IN const _double_t b[],		/*length n (_double_t or _complex_t), RHS*/
		__OUT _double_t x[]				/*length n (_double_t or _complex_t), solution*/
	) = 0;
};
#else
typedef _handle_t IHyperLU;
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Create an independent solver instance with default settings.
 * @param[out] inst Receives the handle on success.
 * @param[out] cfg Optional pointer to the writable configuration array.
 * @param[out] stat Optional pointer to the read-only statistics array.
 * @param[out] last_err Optional pointer to solver-owned diagnostic storage.
 * @return Zero on success or a negative error code.
 * @note The returned arrays and diagnostic storage are valid until HyperLU_Free().
 */
int HyperLU_Initialize
(
	__OUT IHyperLU *inst,			/*returns pointer of solver handle*/
	__OUT _double_t **cfg,			/*returns configuration array pointer (can be NULL)*/
	__OUT const _double_t **stat,	/*returns statistics array pointer (can be NULL)*/
	__OUT const char **last_err		/*returns last error pointer (can be NULL)*/
);

/**
 * @brief Release the solver, its factors, and any worker threads.
 * @param[in] inst Solver handle from HyperLU_Initialize().
 * @return Zero on success or a negative error code.
 */
int HyperLU_Free
(
	__IN IHyperLU inst
);

/**
 * @brief Order a square sparse matrix and prepare its symbolic representation.
 * @param[in] inst Initialized solver handle.
 * @param[in] n Number of rows and columns.
 * @param[in] ax Matrix values in the order of @p ai. Complex entries are interleaved.
 * @param[in] ai Zero-based column indices for CSR or row indices for CSC.
 * @param[in] ap CSR row or CSC column offsets, length n+1, starting at zero.
 * @param[in] mtype Selects CSR or CSC and real or complex values.
 * @param[in,out] row_perm Optional row permutation, read in user-ordering mode.
 * @param[in,out] col_perm Optional column permutation, read in user-ordering mode.
 * @param[out] row_scale Optional length-n row scaling output.
 * @param[out] col_scale Optional length-n column scaling output.
 * @return Zero on success or a negative error code.
 * @note Analyze replaces the previous analysis. Factorize before solving.
 */
int HyperLU_Analyze
(
	__IN IHyperLU inst,
	__IN _uint_t n,					/*matrix dimension*/
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__IN const _uint_t ai[],		/*length ap[n], column indexes*/
	__IN const _uint_t ap[],		/*length n+1, row pointers*/
	__IN _matrix_type_t mtype,		/*matrix type*/
	__INOROUT _uint_t row_perm[],	/*length n, user permutation or output (can be NULL)*/
	__INOROUT _uint_t col_perm[],	/*length n, user permutation or output (can be NULL)*/
	__OUT _double_t row_scale[],	/*length n, outputs row scaling vector (can be NULL)*/
	__OUT _double_t col_scale[]		/*length n, outputs column scaling vector (can be NULL)*/
);

/**
 * @brief Create a reusable worker pool for this handle.
 * @param[in] inst Initialized solver handle.
 * @param[in] threads Requested pool size. Zero selects the online CPU count.
 * @return Zero on success, a positive warning for an existing pool, or a negative error code.
 */
int HyperLU_CreateThreads
(
	__IN IHyperLU inst,
	__IN int threads				/*# of threads. Set 0 to use all physical cores.
									Cannot exceed # of logical cores.*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_SetThreadSchedule: sets threads' scheduling-related parameters                            */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_SetThreadSchedule
(
	__IN IHyperLU inst,
	__IN _thread_sched_t op,		/*operation code*/
	__IN const int param[]			/*op=THREAD_BINDING_ALL: binds threads to cores from param[0], each thread is bound to param[1] consecutive cores |
									op=THREAD_BINDING_ONE: param[0] specifies the thread id, param[1] specifies # of cores, param[2...] specify the cores |
									op=THREAD_UNBINDING_ALL: no param is needed | op=THREAD_UNBINDING_ONE: param[0] specifies the thread id*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_DestroyThreads: destroys threads                                                          */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_DestroyThreads
(
	__IN IHyperLU inst
);

/**
 * @brief Compute numerical LU factors for the analyzed sparsity pattern.
 * @param[in] inst Handle with successful analysis.
 * @param[in] ax Values in the original Analyze storage format and entry order.
 * @param[in] threads Requested worker count. Zero selects the current pool size.
 * @return Zero on success or a negative error code.
 * @note Automatic thread control may select fewer workers. A failed factorization
 * does not provide a solution for the input values.
 */
int HyperLU_Factorize
(
	__IN IHyperLU inst,
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__IN int threads				/*# of threads. Set 0 to use all created threads*/
);

/**
 * @brief Update numerical factors while reusing the analyzed pattern.
 * @param[in] inst Handle with valid factors for the same pattern.
 * @param[in] ax Updated values in the original Analyze order and format.
 * @param[in] threads Requested worker count. Zero selects the current pool size.
 * @return Zero on success or a negative error code.
 * @note This path reuses the existing structural plan and can fail on changed pivots.
 * If it fails, rebuild the factors before solving. Check the updated system residual.
 */
int HyperLU_ReFactorize
(
	__IN IHyperLU inst,
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__IN int threads				/*# of threads. Set 0 to use all created threads*/
);

/**
 * @brief Solve a single right-hand side using the current numerical factors.
 * @param[in] inst Handle with valid numerical factors.
 * @param[in,out] b RHS of length n, or 2n doubles for a complex system.
 * @param[out] x Output of the same length. Pass NULL to overwrite @p b in place.
 * @return Zero on success or a negative error code.
 * @note For separate output use disjoint buffers. Validate numerical error
 * against the original matrix when your application has a residual tolerance.
 */
int HyperLU_Solve
(
	__IN IHyperLU inst,
	__INANDOUT _double_t b[],		/*length n (_double_t or _complex_t), RHS (and solution if x is NULL)*/
	__OUT _double_t x[]				/*length n (_double_t or _complex_t), solution (can be NULL, overwrite b)*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_Refine: refines solution                                                                  */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_Refine
(
	__IN IHyperLU inst,
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__IN const _double_t b[],		/*length n (_double_t or _complex_t), RHS*/
	__INANDOUT _double_t x[]		/*length n (_double_t or _complex_t), solution*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_Flops: calculates # of flops for factorization and solving                                */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_Flops
(
	__IN IHyperLU inst,
	__IN int threads,				/*# of threads*/
	__OUT _double_t fflops[],		/*returns # of flops of each thread in factorization*/
	__OUT _double_t *sflops			/*returns # of flops in solving*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_MemoryTraffic: calculates memory traffic for factorization and solving                    */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_MemoryTraffic
(
	__IN IHyperLU inst,
	__OUT _double_t *fcomm,			/*returns memory traffic (in bytes) in factorization*/
	__OUT _double_t *scomm			/*returns memory traffic (in bytes) in solving*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_GetFactors: gets LU factors in CSR format                                                 */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_GetFactors
(
	__IN IHyperLU inst,
	__OUT _double_t lx[],			/*length lnz (_double_t or _complex_t), numerical values of L. lnz=stat[9]*/
	__OUT _uint_t li[],				/*length lnz, column indexes of L*/
	__OUT _size_t lp[],				/*length n+1, row pointers of L*/
	__OUT _double_t ux[],			/*length unz (_double_t or _complex_t), numerical values of U. unz=stat[10]*/
	__OUT _uint_t ui[],				/*length unz, column indexes of U*/
	__OUT _size_t up[],				/*length n+1, row pointers of U*/
	__IN _bool_t sort,				/*whether to sort each row of factors*/
	__OUT _uint_t row_perm[],		/*length n, row permutation (can be NULL)*/
	__OUT _uint_t col_perm[],		/*length n, column permutation (can be NULL)*/
	__OUT _double_t row_scale[],	/*length n, row scaling factors (can be NULL)*/
	__OUT _double_t col_scale[]		/*length n, column scaling factors (can be NULL)*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_ConditionNumber: estimates condition number                                               */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_ConditionNumber
(
	__IN IHyperLU inst,
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__OUT _double_t *cond			/*returns condition number*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_MemoryUsage: calculates allocatd virtual memory (in bytes)                                */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_MemoryUsage
(
	__IN IHyperLU inst,
	__OUT _size_t *memuse			/*returns used memory (in bytes)*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_Performance: estimates the performance                                                    */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_Performance
(
	__IN IHyperLU inst,
	__IN int tsync,					/*cycles of inter-thread sync.*/
	__IN int threads,				/*# of threads*/
	__OUT _double_t perf[4]			/*length 4. perf[0]: theoretical max speedup; perf[1]: max speedup;
									perf[2]: ratio of waiting; perf[3]: ratio of sync*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_Determinant: estimates the determinant                                                    */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_Determinant
(
	__IN IHyperLU inst,
	__OUT _double_t *det_coef,		/*_complex_t for complex matrix, returns coefficient part of det*/
	__OUT _double_t *det_expn		/*returns exponent part of det*/
);

/*-------------------------------------------------------------------------------------------------*/
/*HyperLU_DrawFactors: draws the profile of LU factors                                              */
/*-------------------------------------------------------------------------------------------------*/
int HyperLU_DrawFactors
(
	__IN IHyperLU inst,
	__IN const char file[],			/*output file with .bmp suffix*/
	__IN int size					/*output image width/height*/
);

/**
 * @brief Factor or refactor the analyzed matrix using the configured policy.
 * @param[in] inst Handle with successful analysis.
 * @param[in] ax Values in the original Analyze order and format.
 * @param[in] threads Requested worker count. Zero selects the current pool size.
 * @return Zero on success or a negative error code.
 * @note The routine can retry with full factorization after a numerical singularity
 * or abnormal value during refactorization. This retry uses return codes.
 */
int HyperLU_FactorizeMatrix
(
	__IN IHyperLU inst,
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__IN int threads				/*# of threads. Set 0 to use all created threads*/
);

/**
 * @brief Solve and perform iterative refinement against the supplied values.
 * @param[in] inst Handle with valid numerical factors.
 * @param[in] ax Matrix values corresponding to those factors.
 * @param[in] b Original RHS. For complex input use interleaved components.
 * @param[out] x Separate solution buffer of the same length as @p b.
 * @return Zero on success or a negative error code.
 * @note A successful return indicates completion. Validate the residual
 * against your application's error tolerance.
 */
int HyperLU_SolveAndRefine
(
	__IN IHyperLU inst,
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__IN const _double_t b[],		/*length n (_double_t or _complex_t), RHS*/
	__OUT _double_t x[]				/*length n (_double_t or _complex_t), solution*/
);

/*-------------------------------------------------------------------------------------------------*/
/*SparseResidual (utility routine): calculates the residual error ||Ax-b||                         */
/*-------------------------------------------------------------------------------------------------*/
int SparseResidual
(
	__IN _uint_t n,					/*matrix dimension*/
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__IN const _uint_t ai[],		/*length ap[n], column indexes*/
	__IN const _uint_t ap[],		/*length n+1, row pointers*/
	__IN const _double_t b[],		/*length n (_double_t or _complex_t), RHS*/
	__IN const _double_t x[],		/*length n (_double_t or _complex_t), solution*/
	__OUT _double_t res[4],			/*length 4. res[0]: RMSE; res[1]: L1-norm; res[2]: L2-norm; res[3]: Linf-norm*/
	__IN _matrix_type_t mtype		/*matrix type*/
);

/*-------------------------------------------------------------------------------------------------*/
/*SparseTranspose (utility routine): transposes the matrix                                         */
/*-------------------------------------------------------------------------------------------------*/
int SparseTranspose
(
	__IN _uint_t n,					/*matrix dimension*/
	__INANDOUT _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__INANDOUT _uint_t ai[],		/*length ap[n], column indexes*/
	__INANDOUT _uint_t ap[],		/*length n+1, row pointers*/
	__IN _transpose_t op			/*transposition type*/
);

/*-------------------------------------------------------------------------------------------------*/
/*ReadMatrixMarketFile (utility routine): reads a file in matrix market format                     */
/*-------------------------------------------------------------------------------------------------*/
/*
Two steps to use this routine.
1. Set ax, ai, and ap to NULL, then row, col, and nnz return their values.
2. Alloc ax, ai, and ap, then read the matrix. If the matrix is a dense vector, only alloc ax.
*/
int ReadMatrixMarketFile
(
	__IN const char file[],			/*file name*/
	__OUT _uint_t *row,				/*# of rows*/
	__OUT _uint_t *col,				/*# of columns*/
	__OUT _uint_t *nnz,				/*# of nonzeros*/
	__OUT _double_t ax[],			/*length nnz (_double_t or _complex_t), numerical values, in column order*/
	__OUT _uint_t ai[],				/*length nnz, row indexes, in column order. NULL for dense matrix*/
	__OUT _uint_t ap[],				/*length col+1, column pointers. NULL for dense matrix*/
	__OUT _bool_t *is_dense,		/*whether matrix is dense (can be NULL)*/
	__OUT _bool_t *is_complex,		/*whether matrix is complex (can be NULL)*/
	__OUT int *is_symmetric			/*whether matrix is symmetric (+ for symmetric and - for hermitian) (can be NULL)*/
);

/*-------------------------------------------------------------------------------------------------*/
/*WriteMatrixMarketFile (utility routine): writes a file in matrix market format                   */
/*-------------------------------------------------------------------------------------------------*/
int WriteMatrixMarketFile
(
	__IN const char file[],			/*file name*/
	__IN _uint_t row,				/*# of rows*/
	__IN _uint_t col,				/*# of columns*/
	__IN _uint_t nnz,				/*# of nonzeros*/
	__IN const _double_t ax[],		/*length nnz (_double_t or _complex_t), numerical values, in column order*/
	__IN const _uint_t ai[],		/*length nnz, row indexes, in column order. NULL for dense matrix*/
	__IN const _uint_t ap[],		/*length col+1, column pointers. NULL for dense matrix*/
	__IN _bool_t is_dense,			/*whether matrix is dense*/
	__IN _bool_t is_complex,		/*whether matrix is complex*/
	__IN int is_symmetric			/*whether matrix is symmetric (+ for symmetric and - for hermitian)*/
);

/*-------------------------------------------------------------------------------------------------*/
/*SparseHalfToSymmetricFull (utility routine): transforms half matrix to symmetric matrix          */
/*-------------------------------------------------------------------------------------------------*/
/*Please pre-allocate memories for aax, aai, and aap.*/
int SparseHalfToSymmetricFull
(
	__IN _uint_t n,					/*matrix dimension*/
	__IN const _double_t ax[],		/*length ap[n] (_double_t or _complex_t), numerical values*/
	__IN const _uint_t ai[],		/*length ap[n], column indexes*/
	__IN const _uint_t ap[],		/*length n+1, row pointers*/
	__OUT _double_t aax[],			/*max length nnz*2 (_double_t or _complex_t), numerical values of resulting matrix*/
	__OUT _uint_t aai[],			/*max length nnz*2, column indexes of resulting matrix*/
	__OUT _uint_t aap[],			/*length n+1, row pointers of resulting matrix*/
	__IN _transpose_t op			/*transposition type for the generated other half matrix*/
);

/*-------------------------------------------------------------------------------------------------*/
/*SparseDraw (utility routine): draws the profile of sparse matrix                                 */
/*-------------------------------------------------------------------------------------------------*/
int SparseDraw
(
	__IN _uint_t n,					/*matrix dimension*/
	__IN const _uint_t ai[],		/*length ap[n], column indexes*/
	__IN const _uint_t ap[],		/*length n+1, row pointers*/
	__IN const char file[],			/*output file with .bmp suffix*/
	__IN int size					/*output image width/height*/
);

/*-------------------------------------------------------------------------------------------------*/
/*PrintHyperLULicense (utility routine): prints license information                                 */
/*-------------------------------------------------------------------------------------------------*/
int PrintHyperLULicense
(
	__IN void (*fptr)(const char [])	/*function pointer for output. If it is NULL, default stdout is used*/
);

#ifdef __cplusplus
}
#endif

#endif
