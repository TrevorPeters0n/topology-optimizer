// MMA unit tests (CPU only).
//  1. Svanberg's 3-variable, 2-constraint toy problem
//       min x1^2 + x2^2 + x3^2
//       s.t. (x1-5)^2 + (x2-2)^2 + (x3-1)^2 <= 9,  (x1-3)^2 + (x2-4)^2 + (x3-3)^2 <= 9,  0 <= x <= 5
//     No solution vector is quoted from memory; instead the result is checked
//     against the KKT conditions: feasibility (1e-5) and stationarity with
//     non-negative multipliers (residual <= 1e-4 * |grad f|).
//  2. A compliance-like separable problem with a known closed-form optimum:
//       min sum a_j / x_j   s.t.  mean(x) <= v,  0.01 <= x <= 1
//     Optimum: x_j = clamp(sqrt(a_j / lambda)) with lambda from the volume
//     constraint (found by bisection). Tolerance on x: 1e-3 (max abs).
#include "check.h"
#include "core/mma.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <random>

using namespace topopt;

static void toy() {
    std::printf("Toy problem (3 variables, 2 constraints)\n");
    MMA mma(3, 2);
    std::vector<double> x = {4, 3, 2}, xmin(3, 0.0), xmax(3, 5.0);
    auto eval = [](const std::vector<double>& x, std::vector<double>& df0, std::vector<double>& g, std::vector<std::vector<double>>& dg) {
        const double c1[3] = {5, 2, 1}, c2[3] = {3, 4, 3};
        g = {-9.0, -9.0};
        for (int j = 0; j < 3; ++j) {
            df0[j] = 2 * x[j];
            g[0] += (x[j] - c1[j]) * (x[j] - c1[j]); dg[0][j] = 2 * (x[j] - c1[j]);
            g[1] += (x[j] - c2[j]) * (x[j] - c2[j]); dg[1][j] = 2 * (x[j] - c2[j]);
        }
    };
    std::vector<double> df0(3), g(2);
    std::vector<std::vector<double>> dg(2, std::vector<double>(3));
    for (int it = 0; it < 60; ++it) {
        eval(x, df0, g, dg);
        mma.update(x, df0, g, dg, xmin, xmax, 0.5);
    }
    eval(x, df0, g, dg);
    std::printf("  x = (%.6f, %.6f, %.6f), f = %.6f, g = (%.2e, %.2e)\n", x[0], x[1], x[2], x[0] * x[0] + x[1] * x[1] + x[2] * x[2], g[0], g[1]);
    tt::checkBelow(std::max(g[0], g[1]), 1e-5, "feasibility: max constraint value");
    // Stationarity: grad f + sum_i lam_i grad g_i = 0 for the active constraints (bounds are inactive here).
    Eigen::MatrixXd A(3, 2);
    Eigen::Vector3d b;
    for (int j = 0; j < 3; ++j) { A(j, 0) = dg[0][j]; A(j, 1) = dg[1][j]; b[j] = -df0[j]; }
    const Eigen::Vector2d lam = A.colPivHouseholderQr().solve(b);
    const double res = (A * lam - b).norm() / b.norm();
    std::printf("  multipliers: %.6f, %.6f\n", lam[0], lam[1]);
    tt::checkBelow(res, 1e-4, "KKT stationarity residual / |grad f|");
    tt::checkTrue(lam[0] >= -1e-8 && lam[1] >= -1e-8, "multipliers non-negative");
    tt::checkBelow(std::max(std::abs(g[0]), std::abs(g[1])), 1e-4, "both constraints active (|g| small)");
}

static void separable() {
    std::printf("Separable compliance-like problem (2000 variables, 1 constraint)\n");
    const int n = 2000;
    const double v = 0.4;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uni(0.05, 5.0);
    std::vector<double> a(n);
    for (auto& t : a) t = uni(rng);
    // Closed-form optimum by bisection on lambda (objective scaled by 1/n below; same optimum).
    auto xOf = [&](double lam, int j) { return std::clamp(std::sqrt(a[j] / lam), 0.01, 1.0); };
    double l1 = 1e-6, l2 = 1e6;
    for (int it = 0; it < 200; ++it) {
        const double lm = std::sqrt(l1 * l2);
        double s = 0;
        for (int j = 0; j < n; ++j) s += xOf(lm, j);
        if (s / n > v) l1 = lm; else l2 = lm;
    }
    MMA mma(n, 1);
    std::vector<double> x(n, v), xmin(n, 0.01), xmax(n, 1.0), df0(n), g(1);
    std::vector<std::vector<double>> dg(1, std::vector<double>(n, 1.0 / (n * v)));
    for (int it = 0; it < 150; ++it) {
        double s = 0;
        for (int j = 0; j < n; ++j) { df0[j] = -a[j] / (x[j] * x[j]) / n; s += x[j]; }
        g[0] = s / (n * v) - 1.0;
        mma.update(x, df0, g, dg, xmin, xmax, 0.2);
    }
    double err = 0, s = 0, f = 0, fopt = 0;
    for (int j = 0; j < n; ++j) {
        err = std::max(err, std::abs(x[j] - xOf(l2, j)));
        s += x[j]; f += a[j] / x[j]; fopt += a[j] / xOf(l2, j);
    }
    tt::checkBelow(err, 1e-3, "max |x - x_exact|");
    tt::checkBelow(s / n - v, 1e-6, "volume constraint violation");
    tt::checkRel(f, fopt, 1e-5, "objective vs closed-form optimum");
}

int main() {
    toy();
    separable();
    return tt::finish("test_mma");
}
