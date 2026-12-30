#pragma once
#include "hyperlu_dfn.hpp"

namespace hyperlu::dfn
{
// Independent full CSR storage for CKTSO and verification. Only 4x4
// reaction blocks change during Newton iterations. Cache all other entries.
class Full
{
    struct Stamp
    {
        int slot;
        double base, scale;
    };
    const Model &m;
    std::vector<std::array<Stamp, 16>> stamps;
    void put(int j, double v)
    {
        col.push_back(j);
        val.push_back(v);
    }

  public:
    std::vector<int> ptr, col;
    Vec val, b;
    explicit Full(const Model &model) : m(model), stamps(m.n * 2), b(m.size)
    {
        ptr.reserve(m.size + 1);
        col.reserve(3 * m.size + 32 * m.n);
        val.reserve(col.capacity());
        for (int i = 0; i < m.L; i++)
        {
            auto &c = m.grid[i];
            int a = c.particle;
            for (int k = 0; k < (a < 0 ? 2 : 3); ++k)
            {
                ptr.push_back(col.size());
                if (c.left[k])
                    put(m.grid[i - 1].offset + k, -c.left[k]);
                auto d = m.diagonal(i);
                if (a < 0)
                    put(c.offset + k, d[k]);
                else
                    for (int j = 0; j < 3; ++j)
                    {
                        double v = k == j ? d[k] : 0;
                        stamps[a][4 * k + j] = {int(col.size()), v, m.coupling()[k]};
                        put(c.offset + j, v);
                    }
                if (c.right[k])
                    put(m.grid[i + 1].offset + k, -c.right[k]);
                if (a >= 0)
                {
                    stamps[a][4 * k + 3] = {int(col.size()), 0, m.coupling()[k]};
                    put(m.surface + a, 0);
                }
            }
        }
        for (auto &c : m.grid)
        {
            int a = c.particle;
            if (a < 0)
                continue;
            auto &q = m.radial[a >= m.n];
            ptr.push_back(col.size());
            for (int j = 0; j < 3; j++)
            {
                stamps[a][12 + j] = {int(col.size()), 0, 1};
                put(c.offset + j, 0);
            }
            double d = q.mass.back() + q.edge.back();
            stamps[a][15] = {int(col.size()), d, 1};
            put(m.surface + a, d);
            put(m.inside + (a + 1) * (m.r - 1) - 1, -q.edge.back());
        }
        for (int a = 0; a < 2 * m.n; a++)
        {
            auto &q = m.radial[a >= m.n];
            for (int j = 0; j < m.r - 1; j++)
            {
                int u = m.inside + a * (m.r - 1) + j;
                ptr.push_back(col.size());
                if (j == m.r - 2)
                    put(m.surface + a, -q.edge[j]);
                if (j)
                    put(u - 1, -q.edge[j - 1]);
                put(u, q.mass[j] + q.edge[j] + (j ? q.edge[j - 1] : 0));
                if (j < m.r - 2)
                    put(u + 1, -q.edge[j]);
            }
        }
        ptr.push_back(col.size());
    }
    double assemble(const Vec &x, const Vec &old, double current)
    {
        double norm = 0;
        for (int i = 0; i < m.L; ++i)
        {
            const auto &c = m.grid[i];
            int a = c.particle;
            auto j = a < 0 ? Reaction{} : m.reaction(c, x);
            V3 f = m.rhs(i, x, old, current, j.rate);
            for (int k = 0; k < (a < 0 ? 2 : 3); ++k)
                b[c.offset + k] = f[k];
            if (a < 0)
                continue;
            for (int k = 0; k < 16; ++k)
            {
                auto &s = stamps[a][k];
                val[s.slot] = s.base + s.scale * (k % 4 == 3 ? j.ds : j.derivative[k % 4]);
            }
            auto &q = m.radial[a >= m.n];
            double prev = 0;
            for (int k = 0; k < m.r - 1; ++k)
            {
                int u = m.inside + a * (m.r - 1) + k;
                double flux = q.edge[k] * (x[k == m.r - 2 ? m.surface + a : u + 1] - x[u]);
                b[u] = q.mass[k] * (old[u] - x[u]) + flux - prev;
                prev = flux;
            }
            int v = m.surface + a;
            b[v] = q.mass.back() * (old[v] - x[v]) - prev - j.rate;
        }
        for (double v : b)
            observe(norm, v);
        return norm;
    }
    double relative(const Vec &dx) const
    {
        double sum = 0, norm = 0;
        for (int i = 0; i < m.size; i++)
        {
            double e = -b[i];
            for (int j = ptr[i]; j < ptr[i + 1]; j++)
                e += val[j] * dx[col[j]];
            sum += e * e;
            norm += b[i] * b[i];
        }
        return norm ? std::sqrt(sum / norm) : std::sqrt(sum);
    }
};
} // namespace hyperlu::dfn
