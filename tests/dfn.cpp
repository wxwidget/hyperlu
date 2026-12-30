#include "../benchmarks/dfn_full.hpp"
#include <iostream>
using namespace hyperlu::dfn;

static void require(bool ok)
{
    if (!ok)
        throw std::runtime_error("DFN test failure");
}

static double inventory(const Model &m, const Vec &x, bool positive)
{
    double v = 0;
    auto &q = m.radial[positive];
    for (int a = positive * m.n; a < (positive + 1) * m.n; ++a)
    {
        for (int j = 0; j < m.r - 1; ++j)
            v += q.mass[j] * x[m.inside + a * (m.r - 1) + j];
        v += q.mass.back() * x[m.surface + a];
    }
    return v * m.p.dt / m.n;
}

static void difference(const Model &m, Full &f, const Vec &x, const Vec &old, double I)
{
    Vec lo = x, hi = x, d = x;
    constexpr double h = 1e-5;
    for (int j = 0; j < m.size; ++j)
    {
        d[j] = std::sin(j * 1.23);
        lo[j] -= h * d[j];
        hi[j] += h * d[j];
    }
    f.assemble(lo, old, I);
    Vec b = f.b;
    f.assemble(hi, old, I);
    for (int j = 0; j < m.size; ++j)
        b[j] = (b[j] - f.b[j]) / (2 * h);
    f.assemble(x, old, I);
    for (int i = 0; i < m.size; ++i)
    {
        double v = 0;
        for (int j = f.ptr[i]; j < f.ptr[i + 1]; ++j)
            v += f.val[j] * d[f.col[j]];
        require(std::abs(v - b[i]) < 1e-8 * (1 + std::abs(v)));
    }
}
int main()
{
    for (int n : {1, 3, 4, 7, 16})
    {
        Parameters p{n, 3, n + 1};
        p.gamma = 0.9;
        Model m(p);
        Stepper s(m);
        Full f(m);
        Vec x = m.initial();
        for (double I : {0., 0.17, 0.17, -0.12, 0.})
        {
            Vec old = x;
            int it = s.advance(x, I);
            require(it >= 1 && it <= 12);
            require(f.assemble(x, old, I) < 1e-10);
            difference(m, f, x, old, I);
            for (bool pos : {false, true})
                require(std::abs(inventory(m, x, pos) - inventory(m, old, pos) -
                                 (pos ? 1 : -1) * I * p.dt) < 1e-11);
            double salt = 0;
            for (auto &c : m.grid)
                salt += c.mass * (x[c.offset] - old[c.offset]);
            require(std::abs(salt) / n < 1e-10);
        }
        Vec before = x;
        bool failed = false;
        try
        {
            s.advance(x, 1e9);
        }
        catch (const std::exception &)
        {
            failed = true;
        }
        require(failed && x == before);
    }
    bool invalid = false;
    try
    {
        Model bad({2, 1, 1});
    }
    catch (const std::invalid_argument &)
    {
        invalid = true;
    }
    require(invalid);
    std::cout << "DFN Jacobian, Newton and conservation tests passed\n";
}
