// GPU MMA (src/gpu/mma_gpu.cu) against the CPU reference (src/core/mma.cpp).
//
// The two run the same algorithm; only the order of the floating-point sums
// differs (per-thread partial sums vs. per-block partial sums). Tolerances,
// fixed before the first run (HANDOFF item 2):
//  1. Svanberg's toy problem, 60 iterations, each class on its own trajectory:
//       max |x_gpu - x_cpu| over all iterations and variables <= 1e-10
//  2. separable problem (2000 variables, 1 constraint), 150 iterations: same
//  3. one real MMA update of the cantilever (60x20x4, volume constraint), from
//     the same gradients:                              <= 1e-10
//     and with an extra stress-like constraint (m = 3, random gradients) <= 1e-10
//  4. reported, no threshold: time per update at 512 k and 2 M variables
//     (m = 1 and m = 3) for both.
//  5. the dual subproblem solver (GpuMMA::dualSubsolver, THEORY 6.4) against the CPU interior
//     point: tests 1-3 again with max |x_dual - x_cpu| <= 1e-6, the CPU class solving each barrier
//     to 1e-6 of it instead of 0.9 (so that both solve the same barrier-1e-7 problem to near
//     round-off; at 0.9 the interior point's own stopping error is of the size of the barrier
//     terms), and its time in 4.
#include "check.h"
#include "core/benchmarks.h"
#include "core/mma.h"
#include "gpu/mma_gpu.h"
#include "gpu/pipeline.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

using namespace topopt;

static double maxDiff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (size_t j = 0; j < a.size(); ++j) d = std::max(d, std::abs(a[j] - b[j]));
    return d;
}

static bool gDual = false;
static double gTol = 1e-10, gCpuFactor = 0.9;

static void toy() {
    std::printf("1. Toy problem (3 variables, 2 constraints), 60 iterations\n");
    MMA cpu(3, 2);
    cpu.residualFactor = gCpuFactor;
    gpu::GpuMMA gpuM(3, 2);
    gpuM.dualSubsolver = gDual;
    std::vector<double> xc = {4, 3, 2}, xg = xc, xmin(3, 0.0), xmax(3, 5.0);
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
    double worst = 0;
    for (int it = 0; it < 60; ++it) {
        eval(xc, df0, g, dg);
        cpu.update(xc, df0, g, dg, xmin, xmax, 0.5);
        eval(xg, df0, g, dg);
        gpuM.update(xg, df0, g, dg, 0.0, 5.0, 0.5);
        worst = std::max(worst, maxDiff(xc, xg));
    }
    std::printf("  final x cpu (%.9f, %.9f, %.9f), gpu (%.9f, %.9f, %.9f)\n", xc[0], xc[1], xc[2], xg[0], xg[1], xg[2]);
    std::printf("  subproblem residual cpu %.2e, gpu %.2e\n", cpu.lastSubproblemResidual(), gpuM.lastSubproblemResidual());
    tt::checkBelow(worst, gTol, "max |x_gpu - x_cpu| over 60 iterations");
}

static void separable() {
    std::printf("2. Separable problem (2000 variables, 1 constraint), 150 iterations\n");
    const int n = 2000;
    const double v = 0.4;
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uni(0.05, 5.0);
    std::vector<double> a(n);
    for (auto& t : a) t = uni(rng);
    MMA cpu(n, 1);
    cpu.residualFactor = gCpuFactor;
    gpu::GpuMMA gpuM(n, 1);
    gpuM.dualSubsolver = gDual;
    std::vector<double> xc(n, v), xg(n, v), xmin(n, 0.01), xmax(n, 1.0), df0(n), g(1);
    std::vector<std::vector<double>> dg(1, std::vector<double>(n, 1.0 / (n * v)));
    auto eval = [&](const std::vector<double>& x) {
        double s = 0;
        for (int j = 0; j < n; ++j) { df0[j] = -a[j] / (x[j] * x[j]) / n; s += x[j]; }
        g[0] = s / (n * v) - 1.0;
    };
    double worst = 0;
    for (int it = 0; it < 150; ++it) {
        eval(xc); cpu.update(xc, df0, g, dg, xmin, xmax, 0.2);
        eval(xg); gpuM.update(xg, df0, g, dg, 0.01, 1.0, 0.2);
        worst = std::max(worst, maxDiff(xc, xg));
        if (getenv("MMA_TRACE")) std::printf("    it %d diff %.2e cpu res %.1e gpu res %.1e g %.3e\n", it, maxDiff(xc, xg), cpu.lastSubproblemResidual(), gpuM.lastSubproblemResidual(), g[0]);
    }
    if (gDual) std::printf("  dual solves that fell back to the interior point: %d of 150\n", gpuM.dualFallbacks());
    tt::checkBelow(worst, gTol, "max |x_gpu - x_cpu| over 150 iterations");
}

static void cantileverStep() {
    std::printf("3. One MMA update of the cantilever 60x20x4 from the same gradients\n");
    const Problem p = bench::cantilever(60, 20, 4);
    OptSettings s = bench::top3dSettings(0.3, 1.5);
    gpu::Pipeline pipe(p, s);
    const size_t ne = pipe.numElems();
    pipe.setDesign(std::vector<gpu::real>(ne, gpu::real(0.3)));
    const gpu::EvalResult r = pipe.evaluate(3.0, 0.0, true);
    const std::vector<gpu::real> dc = pipe.dense(pipe.dc()), dv = pipe.dense(pipe.dv());
    const int n = int(ne);
    for (int m : {1, 3}) {
        std::vector<double> x(n, 0.3), df0(n), g(m);
        std::vector<std::vector<double>> dg(m, std::vector<double>(n));
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> uni(-1.0, 2.0);
        for (int j = 0; j < n; ++j) {
            df0[j] = double(dc[j]) / r.objective;
            dg[0][j] = double(dv[j]) / 0.3;
            for (int i = 1; i < m; ++i) dg[i][j] = uni(rng) / n;
        }
        g[0] = r.volume / 0.3 - 1.0;
        for (int i = 1; i < m; ++i) g[i] = 0.05 * i;
        MMA cpu(n, m);
        cpu.residualFactor = gCpuFactor;
        gpu::GpuMMA gpuM(n, m);
        gpuM.dualSubsolver = gDual;
        std::vector<double> xc = x, xg = x, xmin(n, 0.0), xmax(n, 1.0);
        cpu.update(xc, df0, g, dg, xmin, xmax, 0.2);
        gpuM.update(xg, df0, g, dg, 0.0, 1.0, 0.2);
        double moved = 0;
        for (int j = 0; j < n; ++j) moved = std::max(moved, std::abs(xc[j] - x[j]));
        std::printf("  m = %d: largest design change %.4f, Newton steps (gpu) %d\n", m, moved, gpuM.lastNewtonSteps());
        tt::checkBelow(maxDiff(xc, xg), gTol, m == 1 ? "max |x_gpu - x_cpu|, volume constraint" : "max |x_gpu - x_cpu|, 3 constraints");
    }
}

static void timing() {
    std::printf("4. Time per update (separable random problem, 3rd update, after asymptote adaptation starts)\n");
    for (size_t n : {size_t(512) * 1024, size_t(2) * 1024 * 1024}) {
        for (int m : {1, 3}) {
            std::mt19937 rng(3);
            std::uniform_real_distribution<double> uni(0.05, 5.0), sg(-1.0, 1.0);
            std::vector<double> a(n), x(n, 0.4), df0(n), xmin(n, 0.0), xmax(n, 1.0), g(m);
            for (auto& t : a) t = uni(rng);
            std::vector<std::vector<double>> dg(m, std::vector<double>(n));
            for (int i = 0; i < m; ++i)
                for (size_t j = 0; j < n; ++j) dg[i][j] = (i == 0 ? 1.0 : sg(rng)) / (0.4 * n);
            double tc = 0, tg = 0;
            MMA cpu(int(n), m);
            cpu.residualFactor = gCpuFactor;
            gpu::GpuMMA gpuM(n, m);
            gpuM.dualSubsolver = gDual;
            std::vector<double> xc = x, xg = x;
            for (int it = 0; it < 3; ++it) {
                for (size_t j = 0; j < n; ++j) df0[j] = -a[j] / (xc[j] * xc[j]) / n;
                for (int i = 0; i < m; ++i) g[i] = i == 0 ? 0.0 : -0.1;
                auto t0 = std::chrono::steady_clock::now();
                cpu.update(xc, df0, g, dg, xmin, xmax, 0.2);
                auto t1 = std::chrono::steady_clock::now();
                for (size_t j = 0; j < n; ++j) df0[j] = -a[j] / (xg[j] * xg[j]) / n;
                auto t2 = std::chrono::steady_clock::now();
                gpuM.update(xg, df0, g, dg, 0.0, 1.0, 0.2);
                auto t3 = std::chrono::steady_clock::now();
                tc = std::chrono::duration<double>(t1 - t0).count();
                tg = std::chrono::duration<double>(t3 - t2).count();
            }
            std::printf("  n = %7zu, m = %d: cpu %.3f s, gpu %.3f s (incl. host<->device copies), %d Newton steps, |x diff| %.1e\n",
                        n, m, tc, tg, gpuM.lastNewtonSteps(), maxDiff(xc, xg));
        }
    }
}

int main() {
    toy();
    separable();
    cantileverStep();
    timing();
    std::printf("\n5. Dual subproblem solver: tests 1-4 again\n");
    gDual = true;
    gTol = 1e-6;
    gCpuFactor = 1e-6;
    toy();
    separable();
    cantileverStep();
    timing();
    return tt::finish("test_mma_gpu");
}
