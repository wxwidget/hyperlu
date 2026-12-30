#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <type_traits>

namespace hyperlu::dfn
{
using Vec = std::vector<double>;
using V3 = std::array<double, 3>;

/// Dimensionless isothermal DFN with a uniform through-plane mesh.
/// Potentials are in RT/F units. w = phi_e - gamma*log(c_e).
struct Material
{
    double capacity, diffusion, conductivity, kinetic, reference, initial;
};
struct Parameters
{
    int cells = 16, separator = 8, shells = 24;
    double dt = 0.02, gamma = 1.2, transference = 0.4;
    Material negative{1, 0.04, 0.9, 2.0, 4, 0.78};
    Material positive{1.2, 0.025, 0.65, 1.7, 150, 0.32};
};
struct Cell
{
    int offset, particle; // particle = -1 in separator
    V3 left{}, right{};
    double mass, source;
};
struct Reaction
{
    double rate, ds;
    V3 derivative;
};
struct Radial
{
    Vec mass, edge, inv, t;
    double load = 0;
    Radial(int r, double dt, Material m) : mass(r), edge(r - 1), inv(r - 1), t(r - 1)
    {
        // Vertex-centred finite volumes include a node at the physical surface.
        double lo = 0;
        for (int j = 0; j < r; ++j)
        {
            double hi = j + 1 == r ? 1.0 : (j + 0.5) / (r - 1);
            mass[j] = m.capacity * (hi * hi * hi - lo * lo * lo) / dt;
            lo = hi;
            if (j + 1 == r)
                break;
            edge[j] = 3 * m.capacity * m.diffusion * hi * hi * (r - 1);
            double h = mass[j] + load;
            inv[j] = 1 / (h + edge[j]);
            t[j] = edge[j] * inv[j];
            load = h * t[j];
        }
    }
};
/// State order: (c,w,phi_s-reference) per cell (omit phi_s in separator), then all
/// surface fractions, then each particle's interior from centre outwards.
class Model
{
    static Parameters checked(Parameters p)
    {
        if (p.cells < 1 || p.cells > 100000 || p.separator < 1 || p.separator > 100000 || p.shells < 2 ||
            p.shells > 10000 || !(p.dt > 0 && std::isfinite(p.dt)) ||
            !(p.transference >= 0 && p.transference <= 1 && std::isfinite(p.gamma)))
            throw std::invalid_argument("invalid DFN grid or transport");
        for (auto m : {p.negative, p.positive})
            if (!(m.initial > 0 && m.initial < 1 && m.capacity > 0 && m.diffusion > 0 &&
                  m.conductivity > 0 && m.kinetic > 0 &&
                  std::isfinite(m.capacity + m.diffusion + m.conductivity + m.kinetic) &&
                  std::isfinite(m.reference)))
                throw std::invalid_argument("invalid electrode");
        return p;
    }

  public:
    const Parameters p;
    const int n, r, L, surface, inside, size;
    std::array<Radial, 2> radial;
    std::vector<Cell> grid;
    explicit Model(Parameters q)
        : p(checked(q)), n(p.cells), r(p.shells), L(2 * n + p.separator), surface(2 * L + 2 * n),
          inside(surface + 2 * n), size(inside + 2 * n * (r - 1)),
          radial{Radial(r, p.dt, p.negative), Radial(r, p.dt, p.positive)}, grid(L)
    {
        int offset = 0;
        V3 prev{};
        for (int i = 0; i < L; ++i)
        {
            auto &c = grid[i];
            c.offset = offset;
            c.particle = i < n ? i : (i >= L - n ? i - p.separator : -1);
            bool e = c.particle >= 0;
            offset += e ? 3 : 2;
            c.mass = (e ? 0.32 : 0.5) / p.dt;
            c.source = i == 0 ? n : (i == L - 1 ? -n : 0);
            V3 k{e ? 0.025 : 0.045, e ? 0.18 : 0.3, e ? material(c.particle).conductivity : 0};
            if (i)
                for (int a = 0; a < 3; ++a)
                {
                    double f = k[a] * prev[a];
                    grid[i - 1].right[a] = c.left[a] = f ? 2 * f / (k[a] + prev[a]) * n * n : 0;
                }
            prev = k;
        }
    }
    const Material &material(int a) const
    {
        return a < n ? p.negative : p.positive;
    }
    Vec initial() const
    {
        Vec x(size);
        for (auto &c : grid)
        {
            x[c.offset] = 1;
            int a = c.particle;
            if (a < 0)
                continue;
            auto &m = material(a);
            double z = m.initial;
            x[c.offset + 2] = std::log((1 - z) / z);
            x[surface + a] = z;
            std::fill_n(x.data() + inside + a * (r - 1), r - 1, z);
        }
        return x;
    }
    // Symmetric Butler-Volmer with ideal-solution equilibrium potential.
    // Algebraically cancelling the square roots avoids log(s/(1-s)).
    Reaction reaction(const Cell &c, const Vec &x) const
    {
        auto &m = material(c.particle);
        int o = c.offset;
        double l = x[o], s = x[surface + c.particle];
        if (!(l > 0 && s > 0 && s < 1))
            throw std::domain_error("DFN concentration outside domain");
        double u = std::exp(0.5 * (x[o + 2] - x[o + 1] - p.gamma * std::log(l)));
        double k = m.kinetic * std::sqrt(l);
        double f = k * u, b = k / u, j = f * s - b * (1 - s), d = 0.5 * (f * s + b * (1 - s));
        return {j, f + b, {(0.5 * j - p.gamma * d) / l, -d, d}};
    }
    V3 coupling() const
    {
        return {p.transference - 1, -1, 1};
    }
    // Negative residual for salt, electrolyte charge and solid charge.
    V3 rhs(int i, const Vec &x, const Vec &old, double current, double j) const
    {
        const Cell &c = grid[i];
        int o = c.offset;
        V3 b = coupling();
        for (int k = 0; k < 3; ++k)
        {
            b[k] *= -j;
            if (c.left[k])
                b[k] += c.left[k] * (x[grid[i - 1].offset + k] - x[o + k]);
            if (c.right[k])
                b[k] += c.right[k] * (x[grid[i + 1].offset + k] - x[o + k]);
        }
        b[0] -= c.mass * (x[o] - old[o]);
        // Sum of both charge balances is redundant. This adds w(0)=0.
        if (!i)
            b[1] -= x[1];
        b[2] += current * c.source;
        return b;
    }
    V3 diagonal(int i) const
    {
        auto &c = grid[i];
        V3 d{c.mass, double(i == 0), double(c.particle < 0)};
        for (int k = 0; k < 3; ++k)
            d[k] += c.left[k] + c.right[k];
        return d;
    }
    double voltage(const Vec &x) const
    {
        return p.positive.reference - p.negative.reference + x[grid.back().offset + 2] - x[2];
    }
};
inline void observe(double &norm, double x)
{
    if (!std::isfinite(x))
        throw std::domain_error("nonfinite DFN residual");
    norm = std::max(norm, std::abs(x));
}
struct NoTrace
{
};
// Transport coefficients for the conserved total-current formulation.
struct Line
{
    double left, right, diag, source, fraction, resistance;
    double salt;
};
struct Sweep
{
    double c, v, s;
    double bc, bv, bs, dc, dv, ds, h;
    double t00, t01, t10, t11;
};

/// Reuse the same instance across time steps. No allocation during advance.
/// The Model must outlive the Stepper and remain unchanged.
/// The caller's state is committed only on convergence. Throws on failure.
class Stepper
{
    const Model &m;
    Vec delta, forward, shift;
    std::vector<Sweep> z;
    std::vector<Line> line;

    // Eliminate interior INCREMENTS once per time step. At later Newton
    // iterations their equations are linear and already satisfied.
    // Interleave independent chains so a long radial recurrence does not
    // serialize the whole electrode. The final partial group is scalar.
    template <int B> void reduce_group(const Vec &old, int a, const Radial &q)
    {
        double incoming[B]{}, prev[B]{};
        const int stride = m.r - 1, base = m.inside + a * stride;
        for (int j = 0; j < stride; ++j)
        {
            for (int b = 0; b < B; ++b)
            {
                int k = base + b * stride + j;
                double right = j + 1 == stride ? old[m.surface + a + b] : old[k + 1];
                double flux = q.edge[j] * (right - old[k]);
                double f = flux - prev[b] + incoming[b];
                forward[k] = f * q.inv[j];
                incoming[b] = q.t[j] * f;
                prev[b] = flux;
            }
        }
        for (int b = 0; b < B; ++b)
            shift[a + b] = incoming[b] - prev[b];
    }
    void condense(const Vec &old)
    {
        for (int side = 0; side < 2; ++side)
        {
            int a = side * m.n, end = a + m.n;
            for (; a + 4 <= end; a += 4)
                reduce_group<4>(old, a, m.radial[side]);
            for (; a < end; ++a)
                reduce_group<1>(old, a, m.radial[side]);
        }
    }
    template <int B> void lift_group(Vec &d, bool first, int a, const Radial &q) const
    {
        double v[B];
        const int stride = m.r - 1, base = m.inside + a * stride;
        for (int b = 0; b < B; ++b)
            v[b] = d[m.surface + a + b];
        for (int j = stride - 1; j >= 0; --j)
        {
            for (int b = 0; b < B; ++b)
            {
                int k = base + b * stride + j;
                v[b] = q.t[j] * v[b] + (first ? forward[k] : 0);
                d[k] = v[b];
            }
        }
    }
    void lift(Vec &d, bool first) const
    {
        for (int side = 0; side < 2; ++side)
        {
            int a = side * m.n, end = a + m.n;
            for (; a + 4 <= end; a += 4)
                lift_group<4>(d, first, a, m.radial[side]);
            for (; a < end; ++a)
                lift_group<1>(d, first, a, m.radial[side]);
        }
    }
    // Reconstruct potentials by integrating the total current. The gauge
    // is w[0]=0. There is no electronic path through the separator.
    void recover(Vec &state, double current) const
    {
        double w = 0;
        for (int i = 0; i < m.L; ++i)
        {
            auto &c = m.grid[i];
            auto &q = z[i];
            auto &f = line[i];
            int o = c.offset;
            state[o] = q.c;
            state[o + 1] = w;
            if (c.particle >= 0)
            {
                state[o + 2] = w + q.v;
                state[m.surface + c.particle] = q.s;
            }
            if (i + 1 < m.L)
                w -= current * f.resistance + f.fraction * (z[i + 1].v - q.v);
        }
    }

  public:
    explicit Stepper(const Model &model)
        : m(model), delta(m.size), forward(m.size), shift(2 * m.n), z(m.L), line(m.L)
    {
        for (int i = 0; i < m.L; ++i)
        {
            auto &c = m.grid[i];
            auto &f = line[i];
            double total = c.right[1] + c.right[2];
            f.fraction = total ? c.right[2] / total : 0;
            f.resistance = total ? m.n / total : 0;
            f.right = f.fraction * c.right[1];
            f.left = i ? line[i - 1].right : 0;
            f.diag = f.left + f.right + (c.particle < 0);
            f.source = c.source - m.n * (f.fraction - (i ? line[i - 1].fraction : 0));
            f.salt = c.mass + c.left[0] + c.right[0];
        }
    }
    Stepper(Model &&) = delete;
    template <class Trace = NoTrace> int advance(Vec &state, double current, Trace trace = {})
    {
        if (state.size() != size_t(m.size) || !std::isfinite(current))
            throw std::invalid_argument("DFN state or current");
        if constexpr (!std::is_same_v<Trace, NoTrace>)
            trace.begin();
        condense(state);
        if constexpr (!std::is_same_v<Trace, NoTrace>)
            trace.end();
        for (int i = 0; i < m.L; ++i)
        {
            auto &q = z[i];
            auto &c = m.grid[i];
            int a = c.particle;
            q.c = state[c.offset];
            q.v = a < 0 ? 0 : state[c.offset + 2] - state[c.offset + 1];
            q.s = a < 0 ? 0 : state[m.surface + a];
        }
        const double beta = 1 - m.p.transference;
        for (int iter = 0; iter <= 12; ++iter)
        {
            double norm = 0;
            Vec audit;
            if constexpr (!std::is_same_v<Trace, NoTrace>)
                audit.resize(m.inside);
            for (int i = 0; i < m.L; ++i)
            {
                auto &c = m.grid[i];
                auto &f = line[i];
                auto &q = z[i];
                int a = c.particle;
                q.bc = c.mass * (state[c.offset] - q.c);
                q.bv = current * f.source;
                if (i)
                {
                    q.bc += c.left[0] * (z[i - 1].c - q.c);
                    q.bv += f.left * (z[i - 1].v - q.v);
                }
                if (i + 1 < m.L)
                {
                    q.bc += c.right[0] * (z[i + 1].c - q.c);
                    q.bv += f.right * (z[i + 1].v - q.v);
                }
                if (!(q.c > 0 && std::isfinite(q.c)))
                    throw std::domain_error("invalid salt concentration");
                if (a >= 0)
                {
                    auto &rad = m.radial[a >= m.n];
                    auto &mat = m.material(a);
                    if (!(q.s > 0 && q.s < 1))
                        throw std::domain_error("invalid surface");
                    double u = std::exp(0.5 * (q.v - m.p.gamma * std::log(q.c)));
                    double k = mat.kinetic * std::sqrt(q.c);
                    double fw = k * u, bw = k / u, rate = fw * q.s - bw * (1 - q.s);
                    q.ds = fw + bw;
                    q.dv = 0.5 * (fw * q.s + bw * (1 - q.s));
                    q.dc = (0.5 * rate - m.p.gamma * q.dv) / q.c;
                    q.h = rad.mass.back() + rad.load;
                    q.bs = shift[a] - q.h * (q.s - state[m.surface + a]) - rate;
                    q.bc += beta * rate;
                    q.bv -= rate;
                    observe(norm, q.bs);
                    if constexpr (!std::is_same_v<Trace, NoTrace>)
                    {
                        int last = m.inside + (a + 1) * (m.r - 1) - 1;
                        audit[m.surface + a] =
                            iter ? q.bs : rad.edge.back() * (state[last] - q.s) - rate;
                        audit[c.offset + 2] = q.bv;
                    }
                }
                if constexpr (!std::is_same_v<Trace, NoTrace>)
                {
                    audit[c.offset] = q.bc;
                    // The projected iterate satisfies total current exactly.
                    audit[c.offset + 1] = -q.bv;
                }
                observe(norm, q.bc);
                observe(norm, q.bv);
            }
            if (norm < 1e-10 && iter)
            {
                for (int i = 0; i < m.L; ++i)
                {
                    int a = m.grid[i].particle;
                    if (a >= 0)
                        delta[m.surface + a] = z[i].s - state[m.surface + a];
                }
                if constexpr (!std::is_same_v<Trace, NoTrace>)
                    trace.begin();
                lift(delta, true);
                for (int k = m.inside; k < m.size; ++k)
                {
                    double v = state[k] + delta[k];
                    if (!(v > 0 && v < 1))
                        throw std::domain_error("invalid solid fraction");
                }
                recover(state, current);
                for (int k = m.inside; k < m.size; ++k)
                    state[k] += delta[k];
                if constexpr (!std::is_same_v<Trace, NoTrace>)
                    trace.end();
                return iter;
            }
            if (iter == 12)
                break;
            if constexpr (!std::is_same_v<Trace, NoTrace>)
                trace.begin();
            // Local surface Schur complement, then a two-field block Thomas
            // sweep. The separator has an uncoupled unit second row.
            for (int i = 0; i < m.L; ++i)
            {
                auto &c = m.grid[i];
                auto &f = line[i];
                auto &q = z[i];
                double A = f.salt, B = 0, C = 0, D = f.diag;
                if (c.particle >= 0)
                {
                    double inv = 1 / (q.h + q.ds);
                    q.bs *= inv;
                    q.dc *= inv;
                    q.dv *= inv;
                    C = q.h * q.dc;
                    B = -beta * q.h * q.dv;
                    A -= beta * C;
                    D += q.h * q.dv;
                    q.bc += beta * q.ds * q.bs;
                    q.bv -= q.ds * q.bs;
                }
                if (i)
                {
                    auto &p = z[i - 1];
                    double l = c.left[0];
                    A -= l * p.t00;
                    B -= l * p.t01;
                    C -= f.left * p.t10;
                    D -= f.left * p.t11;
                    q.bc += l * p.bc;
                    q.bv += f.left * p.bv;
                }
                double det = A * D - B * C;
                if (!(det > 1e-14 * (std::abs(A * D) + std::abs(B * C))))
                    throw std::runtime_error("unsafe DFN pivot");
                double d = 1 / det;
                double b = q.bc;
                q.bc = (D * b - B * q.bv) * d;
                q.bv = (A * q.bv - C * b) * d;
                q.t00 = D * d * c.right[0];
                q.t01 = -B * d * f.right;
                q.t10 = -C * d * c.right[0];
                q.t11 = A * d * f.right;
            }
            for (int i = m.L - 1; i >= 0; --i)
            {
                auto &q = z[i];
                if (i + 1 < m.L)
                {
                    auto &p = z[i + 1];
                    q.bc += q.t00 * p.bc + q.t01 * p.bv;
                    q.bv += q.t10 * p.bc + q.t11 * p.bv;
                }
                int a = m.grid[i].particle;
                if (a >= 0)
                {
                    q.bs -= q.dc * q.bc + q.dv * q.bv;
                    delta[m.surface + a] = q.bs;
                }
            }
            if constexpr (!std::is_same_v<Trace, NoTrace>)
            {
                trace.end();
                lift(delta, iter == 0);
                double dw = 0;
                for (int i = 0; i < m.L; ++i)
                {
                    auto &c = m.grid[i];
                    delta[c.offset] = z[i].bc;
                    delta[c.offset + 1] = dw;
                    if (c.particle >= 0)
                        delta[c.offset + 2] = dw + z[i].bv;
                    if (i + 1 < m.L)
                        dw -= line[i].fraction * (z[i + 1].bv - z[i].bv);
                }
                Vec at = state;
                recover(at, current);
                trace(iter, at, delta, audit);
            }
            for (auto &q : z)
            {
                q.c += q.bc;
                q.v += q.bv;
                q.s += q.bs;
            }
        }
        throw std::runtime_error("DFN Newton failed");
    }
};
} // namespace hyperlu::dfn
