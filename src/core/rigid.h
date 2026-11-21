// Small rigid-body helpers: 3x3 symmetric eigen-decomposition and solves, the
// "inertia" matrix of a point set, and the least-squares rigid motion of a set of
// displacements. Used by load distribution, inertia relief (THEORY 17.6-17.7)
// and displacements relative to a reference feature.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace topopt::rigid {

using V3 = std::array<double, 3>;
using M3 = std::array<std::array<double, 3>, 3>;

inline V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }

// Jacobi eigen-decomposition of a symmetric 3x3 matrix: A = sum_k w[k] v[k] v[k]^T.
inline void eigSym3(M3 A, V3& w, M3& v) {
    M3 Q{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; // columns are eigenvectors
    for (int sweep = 0; sweep < 50; ++sweep) {
        const double off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
        const double tot = off + A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2];
        if (off <= 1e-30 * tot || off == 0) break;
        for (int p = 0; p < 2; ++p)
            for (int q = p + 1; q < 3; ++q) {
                if (A[p][q] == 0) continue;
                const double th = 0.5 * (A[q][q] - A[p][p]) / A[p][q];
                const double t = (th >= 0 ? 1.0 : -1.0) / (std::abs(th) + std::sqrt(th * th + 1));
                const double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 3; ++k) { // A = J^T A J
                    const double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 3; ++k) {
                    const double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 3; ++k) {
                    const double qkp = Q[k][p], qkq = Q[k][q];
                    Q[k][p] = c * qkp - s * qkq; Q[k][q] = s * qkp + c * qkq;
                }
            }
    }
    for (int k = 0; k < 3; ++k) {
        w[k] = A[k][k];
        v[k] = {Q[0][k], Q[1][k], Q[2][k]};
    }
}

// Solves A x = b for symmetric positive semi-definite A by the pseudo-inverse: eigen-directions
// with eigenvalue <= relTol * max eigenvalue are dropped. Returns the part of b along the dropped
// directions (the unsolvable remainder; zero when A is regular).
inline V3 solveSym3(const M3& A, const V3& b, V3& x, double relTol = 1e-9) {
    V3 w; M3 v;
    eigSym3(A, w, v);
    const double wmax = std::max({std::abs(w[0]), std::abs(w[1]), std::abs(w[2])});
    x = {0, 0, 0};
    V3 rest{0, 0, 0};
    for (int k = 0; k < 3; ++k) {
        const double c = dot(v[k], b);
        if (wmax > 0 && std::abs(w[k]) > relTol * wmax)
            for (int a = 0; a < 3; ++a) x[a] += c / w[k] * v[k][a];
        else
            for (int a = 0; a < 3; ++a) rest[a] += c * v[k][a];
    }
    return rest;
}

// sum_n weight_n (|r_n|^2 I - r_n r_n^T), r_n = p_n - c.
inline M3 inertia(const std::vector<V3>& p, const std::vector<double>& weight, const V3& c) {
    M3 J{};
    for (size_t n = 0; n < p.size(); ++n) {
        const V3 r{p[n][0] - c[0], p[n][1] - c[1], p[n][2] - c[2]};
        const double m = weight.empty() ? 1.0 : weight[n], r2 = dot(r, r);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) J[i][j] += m * ((i == j ? r2 : 0.0) - r[i] * r[j]);
    }
    return J;
}

// Least-squares rigid motion u ~ t + w x (p - c) of displacements u_n at points p_n
// (c = centroid of the points): t = mean u, J w = sum r_n x u_n. Directions in which the points
// cannot sense a rotation (collinear points) get no rotation.
inline void rigidFit(const std::vector<V3>& p, const std::vector<V3>& u, V3& c, V3& t, V3& w) {
    c = {0, 0, 0}; t = {0, 0, 0}; w = {0, 0, 0};
    const size_t n = p.size();
    if (n == 0) return;
    for (size_t k = 0; k < n; ++k)
        for (int a = 0; a < 3; ++a) { c[a] += p[k][a] / double(n); t[a] += u[k][a] / double(n); }
    V3 m{0, 0, 0};
    for (size_t k = 0; k < n; ++k) {
        const V3 r{p[k][0] - c[0], p[k][1] - c[1], p[k][2] - c[2]};
        const V3 x = cross(r, u[k]);
        for (int a = 0; a < 3; ++a) m[a] += x[a];
    }
    solveSym3(inertia(p, {}, c), m, w);
}

} // namespace topopt::rigid
