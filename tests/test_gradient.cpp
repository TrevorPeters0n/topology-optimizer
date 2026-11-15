// Validation 5: sensitivities through the full chain
//   x -> density filter -> Heaviside projection -> SIMP -> FE -> weighted compliance
// (a) CPU double reference: analytic gradient vs central finite differences on
//     randomly chosen design voxels.                     tolerance 1e-5 relative
//     (relative to max(|analytic|, 1e-3 * max|gradient|) so near-zero entries
//      are judged on an absolute scale)
// (b) GPU pipeline (float32 fields, mixed-precision solve) vs the CPU reference: objective 1e-4, gradient
//     (relative L2 over design voxels) 1e-3, volume gradient 1e-5.
// The problem has every feature that touches the chain: outside voxels,
// keep-solid and keep-void regions, two load cases with different supports.
// Tolerances were fixed before the first run.
//
// History, for honesty: the first version used a single FD step h = 1e-6 and
// missed the 1e-5 tolerance (errors 3e-5 .. 2e-4) while GPU and CPU gradients
// agreed to 1e-7. A central difference has truncation error ~h^2 and round-off
// error ~(solver noise)/h, so one fixed step proves little. The test now runs
// a step-size study (h = 1e-2 .. 1e-6) and prints the error for every step: a
// correct gradient shows the error falling ~100x per decade of h until
// round-off takes over, then rising again. The 1e-5 tolerance is unchanged and
// applies to the best step; additionally the error must fall by at least 30x
// from h = 1e-2 to h = 1e-3 (second-order behaviour), which a wrong gradient
// cannot do.
#include "check.h"
#include "core/chain_ref.h"
#include "gpu/pipeline.h"
#include <algorithm>
#include <cmath>
#include <random>

using namespace topopt;

static Problem makeProblem() {
    Problem p;
    p.grid.nx = 12; p.grid.ny = 8; p.grid.nz = 8; p.grid.h = 0.5;
    p.material = Material{"test", 2000.0, 0.3, 0.0};
    const Grid& g = p.grid;
    p.cls.assign(g.numElems(), Design);
    for (int ek = 0; ek < g.nz; ++ek)
        for (int ej = 0; ej < g.ny; ++ej)
            for (int ei = 0; ei < g.nx; ++ei) {
                uint8_t c = Design;
                if (ei >= 8 && ek >= 5) c = Outside;                    // notch -> L-shaped part
                else if (ei >= 10 && ek < 2) c = Solid;                 // load pad
                else if (ei >= 3 && ei < 5 && ej >= 3 && ej < 5) c = Void; // clearance hole through z
                p.cls[g.elem(ei, ej, ek)] = c;
            }
    LoadCase a; a.name = "A"; a.weight = 1.0; a.fixed.assign(g.numNodes(), 0);
    LoadCase b; b.name = "B"; b.weight = 0.5; b.fixed.assign(g.numNodes(), 0);
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j) {
            a.fixed[g.node(0, j, k)] = FixAll;
            if (k == 0) b.fixed[g.node(0, j, k)] = FixAll;      // B: only the bottom edge is clamped ...
            else b.fixed[g.node(0, j, k)] = FixX;               // ... the rest of the face slides
        }
    for (int j = 0; j <= g.ny; ++j) {
        a.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 0) + 2), -1.5);
        b.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 1) + 1), 2.0);
        b.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 1) + 0), -1.0);
    }
    p.cases = {a, b};
    return p;
}

static void runCase(double penal, double beta) {
    std::printf("penal = %.1f, beta = %.1f\n", penal, beta);
    const Problem p = makeProblem();
    OptSettings s;
    s.rmin = 1.2; // mm -> 2.4 voxels
    s.solverRtol = 1e-6;
    const size_t ne = p.grid.numElems();
    std::mt19937 rng(777);
    std::uniform_real_distribution<double> uni(0.2, 0.9);
    std::vector<double> x(ne);
    for (auto& v : x) v = uni(rng);

    const RefEval ref = evaluateRef(p, s, x, penal, beta, true);
    std::vector<size_t> design;
    double gmax = 0, vmax = 0;
    for (size_t e = 0; e < ne; ++e)
        if (p.cls[e] == Design) { design.push_back(e); gmax = std::max(gmax, std::abs(ref.dc[e])); vmax = std::max(vmax, std::abs(ref.dv[e])); }
    std::shuffle(design.begin(), design.end(), rng);

    // (a) finite differences
    const double steps[5] = {1e-2, 1e-3, 1e-4, 1e-5, 1e-6};
    double errC[5], errV[5], bestC = 1e300, bestV = 1e300;
    for (int k = 0; k < 5; ++k) {
        const double h = steps[k];
        double worstC = 0, worstV = 0;
        for (int t = 0; t < 25; ++t) {
            const size_t e = design[t];
            std::vector<double> xp = x, xm = x;
            xp[e] += h; xm[e] -= h;
            const RefEval rp = evaluateRef(p, s, xp, penal, beta, false), rm = evaluateRef(p, s, xm, penal, beta, false);
            const double fdC = (rp.objective - rm.objective) / (2 * h), fdV = (rp.volume - rm.volume) / (2 * h);
            worstC = std::max(worstC, std::abs(fdC - ref.dc[e]) / std::max(std::abs(ref.dc[e]), 1e-3 * gmax));
            worstV = std::max(worstV, std::abs(fdV - ref.dv[e]) / std::max(std::abs(ref.dv[e]), 1e-3 * vmax));
        }
        errC[k] = worstC; errV[k] = worstV;
        bestC = std::min(bestC, worstC); bestV = std::min(bestV, worstV);
        std::printf("  FD step %.0e: worst rel. error  compliance %.3e   volume %.3e\n", h, worstC, worstV);
    }
    tt::checkBelow(bestC, 1e-5, "CPU: compliance gradient vs central FD (25 voxels), worst rel. error at best step");
    tt::checkBelow(bestV, 1e-5, "CPU: volume gradient vs central FD (25 voxels), worst rel. error at best step");
    tt::checkTrue(errC[0] / errC[1] >= 30.0, "CPU: compliance FD error falls >= 30x from h=1e-2 to h=1e-3 (second order)");

    // (b) GPU vs reference
    gpu::Pipeline pipe(p, s);
    pipe.setDesign(std::vector<gpu::real>(x.begin(), x.end()));
    const gpu::EvalResult r = pipe.evaluate(penal, beta, true);
    std::vector<gpu::real> dc(ne), dv(ne);
    gpu::deviceDownload(dc.data(), pipe.dc(), ne * sizeof(gpu::real));
    gpu::deviceDownload(dv.data(), pipe.dv(), ne * sizeof(gpu::real));
    double num = 0, den = 0, numV = 0, denV = 0;
    for (size_t e : design) {
        num += (dc[e] - ref.dc[e]) * (dc[e] - ref.dc[e]); den += ref.dc[e] * ref.dc[e];
        numV += (dv[e] - ref.dv[e]) * (dv[e] - ref.dv[e]); denV += ref.dv[e] * ref.dv[e];
    }
    std::printf("  GPU PCG iterations: %d + %d, true residuals %.1e, %.1e\n", r.stats[0].iters, r.stats[1].iters, r.stats[0].trueRelRes, r.stats[1].trueRelRes);
    tt::checkRel(r.objective, ref.objective, 1e-4, "GPU objective vs CPU reference");
    tt::checkRel(r.volume, ref.volume, 1e-6, "GPU volume fraction vs CPU reference");
    tt::checkBelow(std::sqrt(num / den), 1e-3, "GPU compliance gradient vs CPU reference, rel. L2");
    tt::checkBelow(std::sqrt(numV / denV), 1e-5, "GPU volume gradient vs CPU reference, rel. L2");
}

int main() {
    runCase(3.0, 0.0);  // SIMP only (projection off)
    runCase(3.0, 4.0);  // with Heaviside projection
    runCase(1.0, 16.0); // p = 1 start of continuation, sharp projection
    return tt::finish("test_gradient");
}
