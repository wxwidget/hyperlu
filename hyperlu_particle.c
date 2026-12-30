#include "hyperlu_particle.h"
#include <math.h>
#include <stdint.h>

/* Eliminate the leaf of a diffusion chain. The Schur contribution at the
 * next node is k*h/(k+h). Use the smaller numerator in the final product
 * to avoid overflow and loss of the storage term when k >> h. */
static int reduce_edge(double h, double k, double *inv, double *transfer, double *load)
{
    if (!(h > 0 && k >= 0 && isfinite(h + k)))
        return -2;
    *inv = 1.0 / (h + k);
    *transfer = k / (h + k);
    *load = h < k ? h * *transfer : k * (h / (h + k));
    return isfinite(*inv) ? 0 : -2;
}

int HyperLU_ParticleSolve(const HyperLUParticleSystem *s, const double *rhs, double *x, double *work,
                          size_t count)
{
    if (!s || !rhs || !x || !work)
        return -1;
    const size_t n = s->cells, r = s->shells, limit = SIZE_MAX / sizeof(double);
    if (!n || !r || r >= limit || n > limit / (r + 1) || n + r > limit / 2 || count < 2 * (n + r) ||
        !s->solid_mass || !s->liquid_mass || !s->exchange || (r > 1 && !s->radial) ||
        (n > 1 && !s->axial))
        return -1;

    double *inv = work, *transfer = inv + r, *surface = transfer + r, *upper = surface + n;
    double load = 0;
    /* One scalar pivot per interior shell for the entire electrode.
     * Consecutive cells are independent lanes in both radial sweeps. */
    for (size_t j = 0; j + 1 < r; ++j)
    {
        if (!(s->solid_mass[j] > 0) ||
            reduce_edge(s->solid_mass[j] + load, s->radial[j], inv + j, transfer + j, &load))
            return -2;
        const size_t p = j * n;
        if (!j)
        {
            for (size_t i = 0; i < n; ++i)
                x[i] = rhs[i];
        }
        else
        {
            for (size_t i = 0; i < n; ++i)
                x[p + i] = rhs[p + i] + transfer[j - 1] * x[p - n + i];
        }
    }
    if (!(s->solid_mass[r - 1] > 0))
        return -2;
    const double h = s->solid_mass[r - 1] + load;
    double *a = x + r * n, *z = a - n;
    double carry = 0, incoming = 0;
    for (size_t i = 0; i < n; ++i)
    {
        double t, d, local;
        if (reduce_edge(h, s->exchange[i], &d, surface + i, &local))
            return -2;
        const double b = rhs[(r - 1) * n + i] + (r > 1 ? transfer[r - 2] * x[(r - 2) * n + i] : 0);
        z[i] = b * d;
        /* Fuse the variable surface elimination and the axial sweep.
         * incoming carries the preceding RHS, carry the Schur load. */
        const double k = i + 1 < n ? s->axial[i] : 0;
        if (!(s->liquid_mass[i] > 0) ||
            reduce_edge(s->liquid_mass[i] + local + carry, k, &d, &t, &carry))
            return -2;
        const double f = rhs[r * n + i] + surface[i] * b + incoming;
        incoming = t * f;
        a[i] = d * f;
        upper[i] = t;
    }
    for (size_t i = n - 1; i > 0; --i)
        a[i - 1] += upper[i - 1] * a[i];
    for (size_t i = 0; i < n; ++i)
        z[i] += surface[i] * a[i];
    for (size_t j = r - 1; j > 0; --j)
    {
        double *row = x + (j - 1) * n;
        for (size_t i = 0; i < n; ++i)
            row[i] = inv[j - 1] * row[i] + transfer[j - 1] * row[n + i];
    }
    for (size_t i = 0; i < (r + 1) * n; ++i)
        if (!isfinite(x[i]))
            return -2;
    return 0;
}
