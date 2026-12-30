#include "dfn_full.hpp"
#include "cktso_loader.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>

using namespace hyperlu::dfn;
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start)
{
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
static void check(int rc)
{
    if (rc)
        throw std::runtime_error("CKTSO error " + std::to_string(rc));
}
template <class T> struct Trace
{
    T callback;
    double &us;
    Clock::time_point start{};
    void begin()
    {
        start = Clock::now();
    }
    void end()
    {
        us += elapsed(start);
    }
    void operator()(int it, const Vec &x, const Vec &d, const Vec &b)
    {
        callback(it, x, d, b);
    }
};
struct Reference
{
    const Model &m;
    Full f;
    Vec x, d;
    void *h = nullptr;
    bool fresh = true;
    explicit Reference(const Model &model) : m(model), f(m), x(m.size), d(m.size)
    {
        check(c_create(&h, nullptr, nullptr));
    }
    ~Reference()
    {
        c_destroy(h);
    }
    int advance(Vec &state, double current, double *peak = nullptr, double *linear = nullptr)
    {
        x = state;
        for (int iter = 0; iter <= 12; ++iter)
        {
            double norm = f.assemble(x, state, current);
            if (norm < 1e-10 && iter)
            {
                state = x;
                return iter;
            }
            if (iter == 12)
                break;
            Clock::time_point start{};
            if (fresh)
            {
                check(c_analyze(h, false, m.size, f.ptr.data(), f.col.data(), f.val.data(), 1));
                if (linear)
                    start = Clock::now();
                check(c_factor(h, f.val.data(), true));
                fresh = false;
            }
            else
            {
                if (linear)
                    start = Clock::now();
                check(c_refactor(h, f.val.data()));
            }
            check(c_solve(h, f.b.data(), d.data(), true, false));
            if (linear)
                *linear += elapsed(start);
            if (peak)
                observe(*peak, f.relative(d));
            for (int i = 0; i < m.size; ++i)
                x[i] += d[i];
        }
        throw std::runtime_error("CKTSO Newton failed");
    }
};
static double current(int t)
{
    constexpr double pulse[] = {0.2, 0, -0.15, 0.1};
    return pulse[t / 6 % 4];
}
static double distance(const Vec &x, const Vec &y)
{
    double e = 0;
    for (size_t i = 0; i < x.size(); ++i)
        observe(e, x[i] - y[i]);
    return e;
}
static void run(Parameters p, int trial, int steps)
{
    bool audit = trial < 0;
    std::unique_ptr<Model> models[2];
    Vec x, y;
    double setup[2]{};
    std::unique_ptr<Reference> ref;
    std::unique_ptr<Stepper> fast;
    for (int pass = 0; pass < 2; pass++)
    {
        int ck = (pass + trial + 1) % 2;
        auto start = Clock::now();
        models[ck] = std::make_unique<Model>(p);
        auto &m = *models[ck];
        (ck ? y : x) = m.initial();
        if (ck)
            ref = std::make_unique<Reference>(m);
        else
            fast = std::make_unique<Stepper>(m);
        setup[ck] = elapsed(start);
    }
    auto &m = *models[0];
    Full verifier(m);
    for (int t = 0; t < steps; t++)
    {
        double I = current(t), us[2]{}, peak = 0, linear = 0, defect = 0, drift = 0, kernel[2]{},
               raw = 0;
        int iterations[2]{};
        Vec old = x;
        for (int pass = 0; pass < 2; ++pass)
        {
            int ck = (pass + trial + t + 1) % 2;
            auto start = Clock::now();
            if (ck)
                iterations[ck] =
                    ref->advance(y, I, audit ? &peak : nullptr, audit ? kernel + 1 : nullptr);
            else if (audit)
            {
                Vec at = old;
                iterations[ck] = fast->advance(
                    x, I,
                    Trace{[&](int iter, const Vec &macro, const Vec &d, const Vec &rhs)
                          {
                              std::copy_n(macro.begin(), m.inside, at.begin());
                              verifier.assemble(at, old, I);
                              observe(raw, verifier.relative(d));
                              // Check raw residuals on the independently reassembled state
                              // before using the algebraic RHS from the projected coordinates.
                              for (int k = 0; k < m.size; k++)
                              {
                                  double e = -verifier.b[k];
                                  for (int j = verifier.ptr[k]; j < verifier.ptr[k + 1]; ++j)
                                      e += verifier.val[j] * d[verifier.col[j]];
                                  observe(defect, e);
                                  if (k < m.inside || iter)
                                  {
                                      double b = k < m.inside ? rhs[k] : 0;
                                      observe(drift, b - verifier.b[k]);
                                      verifier.b[k] = b;
                                  }
                              }
                              observe(linear, verifier.relative(d));
                              for (int j = m.inside; j < m.size; ++j)
                                  at[j] += d[j];
                          },
                          kernel[0]});
            }
            else
                iterations[ck] = fast->advance(x, I);
            us[ck] = elapsed(start) + (t ? 0 : setup[ck]);
        }
        double err = distance(x, y), res = verifier.assemble(x, old, I);
        double mass[2]{}, salt = 0;
        for (auto &c : m.grid)
        {
            int a = c.particle;
            salt += c.mass * (x[c.offset] - old[c.offset]) / m.n;
            if (a < 0)
                continue;
            auto &q = m.radial[a >= m.n];
            double total = q.mass.back() * (x[m.surface + a] - old[m.surface + a]);
            for (int j = 0; j < m.r - 1; j++)
            {
                int k = m.inside + a * (m.r - 1) + j;
                total += q.mass[j] * (x[k] - old[k]);
            }
            mass[a >= m.n] += total / m.n;
        }
        double balance = 0;
        observe(balance, salt);
        observe(balance, mass[0] + I);
        observe(balance, mass[1] - I);
        if (audit)
            printf("audit,%d,%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.6f,%.6f\n", m.n, m.r,
                   t, iterations[0], linear, peak, err, res, defect, drift, raw, kernel[0], kernel[1]);
        else
            printf("%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.12g,%.12g,%.12g,%.12g\n", m.n, m.r, m.size, trial,
                   t, iterations[0], iterations[1], us[0], us[1], err, res, m.voltage(x), balance);
        if (!(balance < 1e-10 && defect < 1e-12 && drift < 1e-12 && linear < 1e-12 && peak < 1e-12 &&
              err < 1e-9 && res < 1e-10 && iterations[0] == iterations[1]))
            throw std::runtime_error("state mismatch");
    }
}
int main(int argc, char **argv)
{
    if (argc != 3 || load_cktso(argv[1]))
        return 1;
    int trials = std::atoi(argv[2]);
    if (trials < 1)
        return 2;
    for (int trial = -1; trial < trials; ++trial)
        for (int n : {8, 16, 32})
            for (int r : {12, 24, 48})
                run({n, n / 2, r}, trial, 24);
}
