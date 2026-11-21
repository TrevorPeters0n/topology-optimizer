// Deflection limits (THEORY 17.9): how far a set of nodes moves on average, optionally relative
// to the best-fit rigid motion of a reference node set (free bodies), in one direction or in any
// direction. The mean displacement u_bar is linear in u: u_bar_a = sum_k L[a][k].w * u[L[a][k].dof],
// so the measure q = |u_bar| (any direction) or |dir . u_bar| has the adjoint load dq/du = sum_a
// c_a L_a with c = u_bar / q (any direction) or sign(dir . u_bar) dir.
#pragma once
#include "grid.h"
#include "rigid.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace topopt {

struct DispLimit {
    std::string name;
    std::vector<std::pair<uint32_t, double>> L[3]; // sparse functionals over grid DOFs (3 per node)
    bool anyDirection = true;
    double dir[3] = {0, 0, 1};                     // unit (anyDirection = false)
    double limit = 0;                              // [mm]
};

// Mean displacement of `nodes`, minus the rigid motion that best fits `refNodes` evaluated at
// the nodes' centroid (refNodes == nullptr or empty: absolute displacement).
inline DispLimit makeDispLimit(const Grid& g, const std::vector<uint32_t>& nodes, const std::vector<uint32_t>* refNodes, bool anyDirection,
                               const double dir[3], double limit, const std::string& name) {
    DispLimit d;
    d.name = name;
    d.anyDirection = anyDirection;
    d.limit = limit;
    const double dl = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    for (int a = 0; a < 3; ++a) d.dir[a] = dl > 0 ? dir[a] / dl : (a == 2 ? 1.0 : 0.0);
    auto pos = [&](uint32_t n) {
        const size_t sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
        return rigid::V3{g.origin[0] + double(n % sx) * g.h, g.origin[1] + double((n / sx) % sy) * g.h, g.origin[2] + double(n / (sx * sy)) * g.h};
    };
    // Accumulate into dense-per-node maps first (a node may be in both sets).
    std::vector<std::pair<uint32_t, std::array<double, 9>>> coef; // node -> 3x3 C (row a: u_bar_a, column j: u_j)
    auto add = [&](uint32_t n, const double C[3][3]) {
        for (auto& e : coef)
            if (e.first == n) { for (int i = 0; i < 9; ++i) e.second[i] += C[i / 3][i % 3]; return; }
        std::array<double, 9> v{};
        for (int i = 0; i < 9; ++i) v[i] = C[i / 3][i % 3];
        coef.emplace_back(n, v);
    };
    const double inv = nodes.empty() ? 0.0 : 1.0 / double(nodes.size());
    rigid::V3 xc{0, 0, 0};
    for (uint32_t n : nodes) {
        const double C[3][3] = {{inv, 0, 0}, {0, inv, 0}, {0, 0, inv}};
        add(n, C);
        const rigid::V3 p = pos(n);
        for (int a = 0; a < 3; ++a) xc[a] += inv * p[a];
    }
    if (refNodes && !refNodes->empty()) {
        // u_rel = u_bar - t + [d]x omega,  t = mean u over ref,  omega = J^-1 sum r_n x u_n,  d = xc - c_ref.
        const size_t nr = refNodes->size();
        std::vector<rigid::V3> rp;
        rigid::V3 cr{0, 0, 0};
        for (uint32_t n : *refNodes) { rp.push_back(pos(n)); for (int a = 0; a < 3; ++a) cr[a] += rp.back()[a] / double(nr); }
        const rigid::M3 J = rigid::inertia(rp, {}, cr);
        double Jinv[3][3];
        for (int col = 0; col < 3; ++col) {
            rigid::V3 e{0, 0, 0}, x;
            e[col] = 1;
            rigid::solveSym3(J, e, x);
            for (int r = 0; r < 3; ++r) Jinv[r][col] = x[r];
        }
        const rigid::V3 dv{xc[0] - cr[0], xc[1] - cr[1], xc[2] - cr[2]};
        const double D[3][3] = {{0, -dv[2], dv[1]}, {dv[2], 0, -dv[0]}, {-dv[1], dv[0], 0}};
        double DJ[3][3];
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { DJ[i][j] = 0; for (int k = 0; k < 3; ++k) DJ[i][j] += D[i][k] * Jinv[k][j]; }
        for (size_t q = 0; q < nr; ++q) {
            const rigid::V3 r{rp[q][0] - cr[0], rp[q][1] - cr[1], rp[q][2] - cr[2]};
            const double Rx[3][3] = {{0, -r[2], r[1]}, {r[2], 0, -r[0]}, {-r[1], r[0], 0}};
            double C[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    double s = 0;
                    for (int k = 0; k < 3; ++k) s += DJ[i][k] * Rx[k][j];
                    C[i][j] = s - (i == j ? 1.0 / double(nr) : 0.0);
                }
            add((*refNodes)[q], C);
        }
    }
    for (const auto& [n, C] : coef)
        for (int a = 0; a < 3; ++a)
            for (int j = 0; j < 3; ++j)
                if (C[3 * a + j] != 0) d.L[a].emplace_back(uint32_t(3 * size_t(n) + j), C[3 * a + j]);
    return d;
}

// u_bar and the measure q for grid-ordered displacements u.
inline double dispMeasure(const DispLimit& d, const std::vector<double>& u, double ub[3]) {
    for (int a = 0; a < 3; ++a) {
        ub[a] = 0;
        for (const auto& [dof, w] : d.L[a]) ub[a] += w * u[dof];
    }
    if (d.anyDirection) return std::sqrt(ub[0] * ub[0] + ub[1] * ub[1] + ub[2] * ub[2]);
    return std::abs(d.dir[0] * ub[0] + d.dir[1] * ub[1] + d.dir[2] * ub[2]);
}

// dq/du (grid-ordered, 3 per node) into w (assigned).
inline void dispAdjointLoad(const DispLimit& d, const double ub[3], double q, size_t ndof, std::vector<double>& w) {
    w.assign(ndof, 0.0);
    double c[3] = {0, 0, 0};
    if (d.anyDirection) {
        if (q > 0) for (int a = 0; a < 3; ++a) c[a] = ub[a] / q;
    } else {
        const double s = d.dir[0] * ub[0] + d.dir[1] * ub[1] + d.dir[2] * ub[2];
        const double sg = s >= 0 ? 1.0 : -1.0;
        for (int a = 0; a < 3; ++a) c[a] = sg * d.dir[a];
    }
    for (int a = 0; a < 3; ++a)
        if (c[a] != 0)
            for (const auto& [dof, wt] : d.L[a]) w[dof] += c[a] * wt;
}

} // namespace topopt
