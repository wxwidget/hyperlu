#define _POSIX_C_SOURCE 200809L
#include "cktso_loader.h"
#include "hyperlu_particle.h"
#include <math.h>
#include <stdlib.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void *array(size_t n, size_t size)
{
    void *p = calloc(n, size);
    if (!p)
        abort();
    return p;
}

/* Assemble the original conservative finite-volume equations independently
 * of the solver. Shell-major layout, no explicit zeros or duplicate entries. */
static void assemble(const HyperLUParticleSystem *s, int *ap, int *ai, double *ax)
{
    int n = s->cells, r = s->shells, p = 0;
    for (int u = 0; u < (r + 1) * n; ++u)
    {
        int j = u / n, i = u % n;
        double d = j < r ? s->solid_mass[j] : s->liquid_mass[i];
        ap[u] = p;
        if (j)
        {
            double k = j == r ? s->exchange[i] : s->radial[j - 1];
            ai[p] = u - n;
            ax[p++] = -k;
            d += k;
        }
        if (j == r && i)
        {
            ai[p] = u - 1;
            ax[p++] = -s->axial[i - 1];
            d += s->axial[i - 1];
        }
        int diag = p;
        ai[p++] = u;
        if (j == r && i + 1 < n)
        {
            ai[p] = u + 1;
            ax[p++] = -s->axial[i];
            d += s->axial[i];
        }
        if (j < r)
        {
            double k = j == r - 1 ? s->exchange[i] : s->radial[j];
            ai[p] = u + n;
            ax[p++] = -k;
            d += k;
        }
        ax[diag] = d;
    }
    ap[(r + 1) * n] = p;
}

static void trial(int n, int r, int rep, int updates)
{
    int m = n * (r + 1);
    double *sm = array(r, sizeof(double)), *k = array(r, sizeof(double));
    double *lm = array(n, sizeof(double)), *a = array(n, sizeof(double)), *g = array(n, sizeof(double));
    double *b = array(m, sizeof(double)), *x = array(m, sizeof(double)), *work = NULL;
    int *ap = array(m + 1, sizeof(int)), *ai = array(3 * m, sizeof(int));
    double *ax = array(3 * m, sizeof(double));
    HyperLUParticleSystem s = {n, r, sm, k, lm, a, g};
    void *h = NULL;
    for (int t = 0; t <= updates; ++t)
    {
        /* Dimensionless backward Euler. Shell volumes and interface
         * areas on a uniform radius grid. Exchange is a positive
         * symmetric Butler-Volmer tangent at a prescribed overpotential. */
        double dt = 0.02 * (1 + 0.3 * sin(0.1 * t));
        for (int j = 0; j < r; ++j)
        {
            double z = (j + 1.0) / r;
            sm[j] = (3.0 * j * j + 3 * j + 1) / (r * r * r * dt);
            k[j] = 0.15 * z * z * r;
        }
        for (int i = 0; i < n; ++i)
        {
            double z = (i + 0.5) / n;
            lm[i] = 0.35 / dt;
            a[i] = 0.002 * n * n;
            g[i] = 2 * cosh(1.5 * sin(4 * z + 0.2 * t));
        }
        for (int i = 0; i < m; ++i)
            b[i] = 1 + 0.5 * sin(0.13 * i + 0.2 * t);
        assemble(&s, ap, ai, ax);
        for (int pass = 0; pass < 2; ++pass)
        {
            int ck = (pass + rep + t) % 2, rc = 0;
            for (int i = 0; i < m; ++i)
                x[i] = NAN;
            double start = now();
            if (ck)
            {
                if (!t)
                {
                    rc = c_create(&h, NULL, NULL);
                    if (!rc)
                        rc = c_analyze(h, false, m, ap, ai, ax, 1);
                    if (!rc)
                        rc = c_factor(h, ax, true);
                }
                else
                    rc = c_refactor(h, ax);
                if (!rc)
                    rc = c_solve(h, b, x, true, false);
            }
            else
            {
                if (!t)
                    work = array(2 * (n + r), sizeof(double));
                rc = HyperLU_ParticleSolve(&s, b, x, work, 2 * (n + r));
            }
            double us = 1e6 * (now() - start), err = 0, norm = 0;
            for (int i = 0; i < m; ++i)
            {
                double e = -b[i];
                for (int j = ap[i]; j < ap[i + 1]; ++j)
                    e += ax[j] * x[ai[j]];
                err += e * e;
                norm += b[i] * b[i];
            }
            double res = sqrt(err / norm);
            printf("%d,%d,%d,%d,%s,%.6f,%.17g,%d\n", n, r, rep, t, ck ? "cktso" : "particle", us, res,
                   rc);
            if (rc || !(res < 1e-12))
            {
                fprintf(stderr, "Failed n=%d r=%d t=%d ck=%d rc=%d residual=%g\n", n, r, t, ck, rc, res);
                exit(1);
            }
        }
    }
    c_destroy(h);
    free(sm);
    free(k);
    free(lm);
    free(a);
    free(g);
    free(b);
    free(x);
    free(work);
    free(ap);
    free(ai);
    free(ax);
}

int main(int argc, char **argv)
{
    if (argc != 4 || load_cktso(argv[1]))
        return 1;
    int repeats = atoi(argv[2]), updates = atoi(argv[3]);
    if (repeats < 1 || updates < 1)
        return 2;
    puts("cells,shells,trial,step,solver,us,residual,rc");
    for (int rep = 0; rep < repeats; ++rep)
        for (int n = 32; n <= 512; n *= 4)
            for (int r = 8; r <= 32; r *= 2)
                trial(n, r, rep, updates);
    return 0;
}
