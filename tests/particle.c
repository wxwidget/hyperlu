#include "test_common.h"
#include "hyperlu_particle.h"

static void edge(double *rhs, const double *x, size_t u, size_t v, double k)
{
    double flux = k * (x[u] - x[v]);
    rhs[u] += flux;
    rhs[v] -= flux;
}

int main(void)
{
    double sm[] = {0.03, 0.1, 0.8}, k[] = {0.2, 3}, lm[] = {1, 2, 1, 2};
    double a[] = {1.2, 0, 2.3}, g[] = {0, 0.15, 0.5, 10};
    double w[14], rhs[16], x[16], expected[16];
    for (size_t n = 1; n <= 4; ++n)
        for (size_t r = 1; r <= 3; ++r)
        {
            HyperLUParticleSystem s = {n, r, sm, r > 1 ? k : NULL, lm, n > 1 ? a : NULL, g};
            size_t len = (r + 1) * n;
            for (size_t i = 0; i < len; ++i)
            {
                expected[i] = sin(i + 1);
                rhs[i] = expected[i] * (i < n * r ? sm[i / n] : lm[i - n * r]);
            }
            for (size_t i = 0; i < n; ++i)
            {
                for (size_t j = 0; j < r; ++j)
                    edge(rhs, expected, j * n + i, (j + 1) * n + i, j + 1 < r ? k[j] : g[i]);
                if (i)
                    edge(rhs, expected, r * n + i - 1, r * n + i, a[i - 1]);
            }
            CHECK(HyperLU_ParticleSolve(&s, rhs, x, w, 2 * (r + n) - 1) == -1);
            CHECK(!HyperLU_ParticleSolve(&s, rhs, x, w, 2 * (r + n)));
            check_vector(x, expected, len);
            CHECK(!HyperLU_ParticleSolve(&s, rhs, rhs, w, 14));
            check_vector(rhs, expected, len);
        }
    HyperLUParticleSystem s = {4, 3, sm, k, lm, a, g};
    g[2] = -1;
    CHECK(HyperLU_ParticleSolve(&s, rhs, x, w, 14) == -2);
    g[2] = NAN;
    CHECK(HyperLU_ParticleSolve(&s, rhs, x, w, 14) == -2);
    g[2] = 0;
    rhs[0] = INFINITY;
    CHECK(HyperLU_ParticleSolve(&s, rhs, x, w, 14) == -2);
    s.cells = (size_t)-1;
    CHECK(HyperLU_ParticleSolve(&s, rhs, x, w, 14) == -1);
    puts("particle tests passed");
}
