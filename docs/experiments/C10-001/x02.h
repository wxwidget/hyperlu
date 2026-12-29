/* X02. Try a residual-minimizing step if plain unit Richardson stalls.
 * For a real step length t, minimize ||r0 - t (r0 - r1)||_2. Treat the
 * complex vector as a stacked real vector. Always recompute the true
 * residual after interpolation, never certify the recurrence alone.
 * Use only in the solution-only worker with five vectors of storage. */
static int try_x02(IHyperLU solver, const SSMat *a, const double *b,
                   double *x, double *previous, double *r, int step, double tolerance)
{
    size_t n = (size_t)a->n * (a->is_cplx ? 2 : 1);
    double *older = previous + n, *before = r + n, *delta = before + n;
    for (size_t i = 0; i < n; ++i)
    {
        double last = x[i];
        if (step > 1)
        {
            double d = last - previous[i];
            x[i] = last + d;
            if (step > 2) x[i] += d - (previous[i] - older[i]);
            older[i] = previous[i];
        }
        previous[i] = last;
    }
    double err = correction_error(a, b, x, r, tolerance);
    for (int iter = 0; iter <= 5; ++iter)
    {
        if (err < 1) return iter;
        if (!isfinite(err) || iter == 5) break;
        double old = err;
        if (HyperLU_Solve(solver, r, delta)) break;
        for (size_t i = 0; i < n; ++i)
        {
            before[i] = r[i];
            x[i] += delta[i];
        }
        err = correction_error(a, b, x, r, tolerance);
        if (err < 1 || err < 0.1 * old) continue;
        if (!isfinite(err)) break;
        double dot = 0, norm = 0;
        for (size_t i = 0; i < n; ++i)
        {
            double v = before[i] - r[i];
            dot += before[i] * v;
            norm += v * v;
        }
        if (!(norm > 0) || !isfinite(norm) || !isfinite(dot)) break;
        double t = dot / norm;
        if (!isfinite(t)) break;
        for (size_t i = 0; i < n; ++i) x[i] += (t - 1) * delta[i];
        err = correction_error(a, b, x, r, tolerance);
        if (!(err < old)) break;
    }
    return -1;
}
