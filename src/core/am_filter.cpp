#include "am_filter.h"
#include "problem.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace topopt {

AMFilter::AMFilter(const Grid& g, const std::vector<uint8_t>& cls, int buildDir, double P, double eps, double xi0)
    : g_(g), cls_(cls), dir_(buildDir), P_(P), eps_(eps) {
    if (buildDir < 0 || buildDir > 5) throw std::runtime_error("AMFilter: build direction must be 0..5");
    if (cls.size() != g.numElems()) throw std::runtime_error("AMFilter: class array size");
    Q_ = P + std::log(5.0) / std::log(xi0);
    const int ax = dir_ / 2;
    const int n[3] = {g.nx, g.ny, g.nz};
    nl_ = n[ax]; na_ = n[(ax + 1) % 3]; nb_ = n[(ax + 2) % 3];
    base_ = nl_;
    for (int l = 0; l < nl_ && base_ == nl_; ++l)
        for (int a = 0; a < na_ && base_ == nl_; ++a)
            for (int b = 0; b < nb_; ++b)
                if (cls_[index(l, a, b)] != Outside) { base_ = l; break; }
}

// Voxel at layer l (counted from the build plate) and in-layer coordinates (a, b).
size_t AMFilter::index(int l, int a, int b) const {
    const int ax = dir_ / 2;
    const int layer = (dir_ % 2 == 0) ? l : nl_ - 1 - l;
    int q[3];
    q[ax] = layer; q[(ax + 1) % 3] = a; q[(ax + 2) % 3] = b;
    return g_.elem(q[0], q[1], q[2]);
}

void AMFilter::forward(const std::vector<double>& x, std::vector<double>& xi) {
    const size_t ne = g_.numElems();
    x_ = x;
    xi.assign(ne, 0.0);
    Xi_.assign(ne, 0.0);
    const double se = std::sqrt(eps_);
    for (int l = 0; l < nl_; ++l)
        for (int a = 0; a < na_; ++a)
            for (int b = 0; b < nb_; ++b) {
                const size_t e = index(l, a, b);
                const uint8_t c = cls_[e];
                if (c == Solid) { xi[e] = 1.0; continue; }
                if (c != Design) { xi[e] = 0.0; continue; }
                if (l <= base_) { xi[e] = x[e]; continue; }
                double sum = 0;
                const int nb[5][2] = {{a, b}, {a - 1, b}, {a + 1, b}, {a, b - 1}, {a, b + 1}};
                for (const auto& q : nb)
                    if (q[0] >= 0 && q[1] >= 0 && q[0] < na_ && q[1] < nb_) sum += std::pow(xi[index(l - 1, q[0], q[1])], P_);
                const double X = sum > 0 ? std::pow(sum, 1.0 / Q_) : 0.0;
                Xi_[e] = X;
                const double d = x[e] - X;
                xi[e] = 0.5 * (x[e] + X - std::sqrt(d * d + eps_) + se);
            }
    xi_ = xi;
}

void AMFilter::adjoint(const std::vector<double>& dxi, std::vector<double>& dx) const {
    const size_t ne = g_.numElems();
    std::vector<double> lam = dxi; // total derivative with respect to xi, accumulated top-down
    dx.assign(ne, 0.0);
    for (int l = nl_ - 1; l >= 0; --l)
        for (int a = 0; a < na_; ++a)
            for (int b = 0; b < nb_; ++b) {
                const size_t e = index(l, a, b);
                if (cls_[e] != Design) continue; // fixed voxels: no design dependence, nothing passes through
                if (l <= base_) { dx[e] = lam[e]; continue; }
                const double X = Xi_[e], d = x_[e] - X, r = std::sqrt(d * d + eps_);
                const double dXi_dx = 0.5 * (1 - d / r), dXi_dX = 0.5 * (1 + d / r);
                dx[e] = lam[e] * dXi_dx;
                const double lX = lam[e] * dXi_dX;
                if (lX == 0) continue;
                double sum = 0;
                const int nb[5][2] = {{a, b}, {a - 1, b}, {a + 1, b}, {a, b - 1}, {a, b + 1}};
                for (const auto& q : nb)
                    if (q[0] >= 0 && q[1] >= 0 && q[0] < na_ && q[1] < nb_) sum += std::pow(xi_[index(l - 1, q[0], q[1])], P_);
                if (!(sum > 0)) continue;
                // dX/dxi_s = (P/Q) sum^(1/Q - 1) xi_s^(P-1)
                const double f = (P_ / Q_) * std::pow(sum, 1.0 / Q_ - 1.0);
                for (const auto& q : nb)
                    if (q[0] >= 0 && q[1] >= 0 && q[0] < na_ && q[1] < nb_) {
                        const size_t s = index(l - 1, q[0], q[1]);
                        lam[s] += lX * f * std::pow(xi_[s], P_ - 1);
                    }
            }
}

} // namespace topopt
