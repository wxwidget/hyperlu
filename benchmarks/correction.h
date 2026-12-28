/* X01: solution-only research mode for a sequence of nearby systems.
 * Keep the last factorization as a preconditioner. Its factors may not
 * describe the current A. Never expose this as HyperLU_ReFactorize.
 * Richardson iteration, unit step (PETSc KSPRICHARDSON).
 * Include after mm_loader.h and hyperlu.h. */
#ifndef HYPERLU_BENCH_CORRECTION_H
#define HYPERLU_BENCH_CORRECTION_H

/* Use component maxima to lower-bound the backward-error denominator.
 * The complex residual modulus is at most sqrt(2) times its largest
 * component. Also enforce the workflow's relative 2-norm criterion. */
static double correction_error(const SSMat *a, const double *b,
                               const double *x, double *r, double tolerance)
{
    double bmax = 0, rmax = 0, xmax = 0, amax = 0, b2 = 0, r2 = 0;
    int width = a->is_cplx ? 2 : 1;
    for (int i = 0; i < a->n; ++i)
    {
        size_t k = (size_t)i * width;
        double re = b[k], im = width == 2 ? b[k + 1] : 0;
        for (int p = a->ap[i]; p < a->ap[i+1]; ++p)
        {
            size_t j = (size_t)a->ai[p] * width;
            size_t q = (size_t)p * width;
            if (fabs(a->ax[q]) > amax) amax = fabs(a->ax[q]);
            if (width == 1) re -= a->ax[q] * x[j];
            else
            {
                re -= a->ax[q] * x[j] - a->ax[q+1] * x[j+1];
                im -= a->ax[q] * x[j+1] + a->ax[q+1] * x[j];
            }
        }
        if (!isfinite(re) || !isfinite(im)) return INFINITY;
        r[k] = re;
        if (width == 2) r[k+1] = im;
        for (int h = 0; h < width; ++h)
        {
            b2 += b[k+h] * b[k+h];
            r2 += r[k+h] * r[k+h];
            if (fabs(x[k+h]) > xmax) xmax = fabs(x[k+h]);
            if (fabs(b[k+h]) > bmax) bmax = fabs(b[k+h]);
            if (fabs(r[k+h]) > rmax) rmax = fabs(r[k+h]);
        }
    }
    double denom = amax * xmax + bmax;
    if (!isfinite(denom) || !isfinite(r2) || !isfinite(b2)) return INFINITY;
    double rel = b2 > 0 ? sqrt(r2/b2) : sqrt(r2);
    double eta = denom > 0 ? rmax / denom : rmax == 0 ? 0 : INFINITY;
    return fmax(rel / tolerance, eta / 5e-13);
}

/* Extrapolate up to second differences of verified solutions. This requires
 * no knowledge of the coefficient generator. Always verify the prediction.
 * Return -1 to request a fresh direct factorization. */
static int try_correction(IHyperLU solver, const SSMat *a, const double *b,
                          double *x, double *previous, double *r, int step, double tolerance)
{
    size_t count = (size_t)a->n * (a->is_cplx ? 2 : 1);
    double *older = previous + count;
    for (size_t i = 0; i < count; ++i)
    {
        double last = x[i];
        if (step > 1)
        {
            double delta = last - previous[i];
            x[i] = last + delta;
            if (step > 2) x[i] += delta - (previous[i] - older[i]);
            older[i] = previous[i];
        }
        previous[i] = last;
    }
    double old = INFINITY;
    for (int iter = 0; iter <= 5; ++iter)
    {
        double err = correction_error(a, b, x, r, tolerance);
        if (err < 1.0) return iter;
        if (!(err < old) || iter == 5) break;
        old = err;
        if (HyperLU_Solve(solver, r, NULL)) break;
        for (size_t i = 0; i < count; ++i) x[i] += r[i];
    }
    return -1;
}
#endif
