# HyperLU C API

HyperLU solves sparse real and complex systems using direct LU factorization.
Start with HyperLU_Initialize(), then call HyperLU_Analyze(),
HyperLU_FactorizeMatrix(), HyperLU_Solve(), and HyperLU_Free().
Check each return value before continuing.

Compressed sparse row (CSR) stores each row in a consecutive range of the
index and value arrays. For row i, the range starts at ap[i] and ends just
before ap[i+1]. In compressed sparse column (CSC), the same ranges describe
columns. All indices are zero-based. Complex arrays store the real and
imaginary components consecutively.

If only the right-hand side changes, reuse the numeric factors and call
HyperLU_Solve() again. If values change with the same pattern, use
HyperLU_FactorizeMatrix() or explicitly choose HyperLU_ReFactorize().
Keep the input format and entry order identical to those used in Analyze.
Validate the new solution against the updated matrix. A changed pattern
requires another Analyze call.

Use a separate handle per independently running solve. Do not operate on the
same handle concurrently. The returned configuration, statistics, and last
error storage belong to the solver. They expire when the handle is freed.
