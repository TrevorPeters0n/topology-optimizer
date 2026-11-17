// Milestone 6 validation: stress-constrained optimization.
// Tolerances fixed before the first run.
//  1. CPU double reference: analytic (adjoint) gradient of the stress p-norm
//     through filter + projection vs central finite differences, as a step-size
//     study (h = 1e-2 .. 1e-6) on 25 random design voxels, for each load case:
//       best step within 1e-5 relative; error falls >= 30x from h=1e-2 to 1e-3,
//       or is already below 1e-6 at h=1e-3.
//     (Revised: the first version required the 30x drop unconditionally. One of
//     the four cases went 6.4e-6 -> 5.6e-7, an 11x drop, because its truncation
//     error at h=1e-2 was already small and the error at 1e-3 sat on the
//     round-off floor; the criterion could not distinguish that from a wrong
//     gradient, so the floor was added as an alternative.)
//     Problem: L-shaped part with outside, keep-solid and keep-void voxels and
//     two load cases with different supports (as in test_gradient).
//  2. GPU vs CPU reference: p-norm and maximum 1e-5, gradient rel. L2 1e-3.
//  3. L-bracket benchmark (thin 3D L, clamped at the top of the vertical leg,
//     loaded at the tip of the horizontal leg; keep-solid pads at support and
//     load, excluded from the stress measure):
//       a. compliance-only design at volume fraction 0.4  -> peak stress s0
//          (largest von Mises over non-pad voxels with density >= 0.5)
//       b. same with the stress limit set to 0.7 * s0:
//            peak stress <= 1.15 * limit     (p-norm with adaptive
//              normalization tracks the maximum only approximately)
//            volume fraction <= 0.4 + 1e-3
//            compliance at most 25 % above (a)
//            both runs stop by a convergence criterion
//       The mean density along the inner edge of the horizontal leg, 6 to 9
//       voxels from the re-entrant corner (4 x 2 voxels through the thickness),
//       is reported for both: a member running along that edge into the sharp
//       corner is what the stress constraint is expected to move away.
//       (The first version of this read-out sampled voxels inside the vertical
//       bar and read 1.00 for both designs; it was looking in the wrong place.)
#include "check.h"
#include "core/benchmarks.h"
#include "core/chain_ref.h"
#include "core/project_io.h"
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
#include <algorithm>
#include <cmath>
#include <random>

using namespace topopt;

static Problem gradientProblem() {
    Problem p;
    p.grid.nx = 12; p.grid.ny = 8; p.grid.nz = 8; p.grid.h = 0.5;
    p.material = Material{"test", 2000.0, 0.3, 0.0};
    const Grid& g = p.grid;
    p.cls.assign(g.numElems(), Design);
    for (int ek = 0; ek < g.nz; ++ek)
        for (int ej = 0; ej < g.ny; ++ej)
            for (int ei = 0; ei < g.nx; ++ei) {
                uint8_t c = Design;
                if (ei >= 8 && ek >= 5) c = Outside;
                else if (ei >= 10 && ek < 2) c = Solid;
                else if (ei >= 3 && ei < 5 && ej >= 3 && ej < 5) c = Void;
                p.cls[g.elem(ei, ej, ek)] = c;
            }
    LoadCase a; a.name = "A"; a.weight = 1.0; a.fixed.assign(g.numNodes(), 0);
    LoadCase b; b.name = "B"; b.weight = 0.5; b.fixed.assign(g.numNodes(), 0);
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j) {
            a.fixed[g.node(0, j, k)] = FixAll;
            b.fixed[g.node(0, j, k)] = k == 0 ? uint8_t(FixAll) : uint8_t(FixX);
        }
    for (int j = 0; j <= g.ny; ++j) {
        a.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 0) + 2), -1.5);
        b.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 1) + 1), 2.0);
        b.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 1) + 0), -1.0);
    }
    p.cases = {a, b};
    return p;
}

static void gradientCase(double penal, double beta) {
    std::printf("Gradient of the stress p-norm: penal = %.1f, beta = %.1f\n", penal, beta);
    const Problem p = gradientProblem();
    OptSettings s;
    s.rmin = 1.2;
    s.solverRtol = 1e-8;
    s.stressConstraint = true;
    s.stressLimit = 1.0;
    const size_t ne = p.grid.numElems();
    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> uni(0.2, 0.9);
    std::vector<double> x(ne);
    for (auto& v : x) v = uni(rng);
    const RefEval ref = evaluateRef(p, s, x, penal, beta, true);
    std::vector<size_t> design;
    for (size_t e = 0; e < ne; ++e) if (p.cls[e] == Design) design.push_back(e);
    std::shuffle(design.begin(), design.end(), rng);

    for (int c = 0; c < 2; ++c) {
        double gmax = 0;
        for (size_t e : design) gmax = std::max(gmax, std::abs(ref.dStress[c][e]));
        const double steps[5] = {1e-2, 1e-3, 1e-4, 1e-5, 1e-6};
        double err[5], best = 1e300;
        for (int k = 0; k < 5; ++k) {
            double worst = 0;
            for (int t = 0; t < 25; ++t) {
                const size_t e = design[t];
                std::vector<double> xp = x, xm = x;
                xp[e] += steps[k]; xm[e] -= steps[k];
                const double fd = (evaluateRef(p, s, xp, penal, beta, false).stressPN[c] - evaluateRef(p, s, xm, penal, beta, false).stressPN[c]) / (2 * steps[k]);
                worst = std::max(worst, std::abs(fd - ref.dStress[c][e]) / std::max(std::abs(ref.dStress[c][e]), 1e-3 * gmax));
            }
            err[k] = worst;
            best = std::min(best, worst);
            std::printf("  case %d, FD step %.0e: worst rel. error %.3e\n", c, steps[k], worst);
        }
        std::printf("  case %d: p-norm %.6f MPa, max %.6f MPa (ratio %.3f)\n", c, ref.stressPN[c], ref.stressMax[c], ref.stressPN[c] / ref.stressMax[c]);
        tt::checkBelow(best, 1e-5, "CPU: stress p-norm gradient vs central FD, worst rel. error at best step");
        tt::checkTrue(err[0] / err[1] >= 30.0 || err[1] <= 1e-6, "CPU: FD error falls >= 30x from h=1e-2 to h=1e-3 (or is below 1e-6 there)");
    }

    gpu::Pipeline pipe(p, s);
    pipe.setDesign(std::vector<gpu::real>(x.begin(), x.end()));
    const gpu::EvalResult r = pipe.evaluate(penal, beta, true);
    for (int c = 0; c < 2; ++c) {
        double num = 0, den = 0;
        for (size_t e : design) { const double d = double(r.dStress[c][e]) - ref.dStress[c][e]; num += d * d; den += ref.dStress[c][e] * ref.dStress[c][e]; }
        tt::checkRel(r.stressPN[c], ref.stressPN[c], 1e-5, "GPU p-norm vs CPU reference");
        tt::checkRel(r.stressMax[c], ref.stressMax[c], 1e-5, "GPU max relaxed stress vs CPU reference");
        tt::checkBelow(std::sqrt(num / den), 1e-3, "GPU stress gradient vs CPU reference, rel. L2");
    }
}

struct BracketRun { double peak, compliance, volume, cornerDensity; size_t iters; std::string stop; double seconds; };

static BracketRun runBracket(const Problem& p, const OptSettings& o, int w, const char* tag) {
    gpu::Optimizer opt(p, o);
    gpu::IterInfo info;
    double secs = 0;
    while (opt.step(info)) secs += info.seconds;
    opt.evaluateCurrent();
    const std::vector<gpu::real> rho = opt.pipeline().physicalDensity();
    // Artifacts for inspection: density field and iteration history (written next to the test executable).
    saveDensity(std::string("lbracket_") + tag + ".bin", p.grid, std::vector<float>(rho.begin(), rho.end()));
    if (FILE* f = std::fopen((std::string("lbracket_") + tag + ".csv").c_str(), "w")) {
        std::fprintf(f, "iter,objective,volume,change,penal,beta,pcg,stress_max,stress_pn\n");
        for (const auto& h : opt.history())
            std::fprintf(f, "%d,%.8g,%.6f,%.5f,%.2f,%.1f,%d,%.6g,%.6g\n", h.iter, h.objective, h.volume, h.change, h.penal, h.beta, h.pcgIters, h.stressMax, h.stressPN);
        std::fclose(f);
    }
    OptSettings oa = o;
    oa.stressConstraint = false;
    const gpu::Analysis a = gpu::analyzeDensity(p, oa, std::vector<float>(rho.begin(), rho.end()), opt.penal());
    BracketRun r{};
    const Grid& g = p.grid;
    for (size_t e = 0; e < rho.size(); ++e)
        if (p.cls[e] == Design && rho[e] >= 0.5) r.peak = std::max(r.peak, double(a.vonMises[0][e]));
    r.compliance = a.cases[0].compliance;
    r.volume = a.volumeFraction;
    // Mean density of the voxels along the inner (top) edge of the horizontal leg, right next to the corner.
    double cs = 0; int cn = 0;
    for (int ej = 0; ej < g.ny; ++ej)
        for (int di = 6; di < 10; ++di) for (int dk = 1; dk <= 2; ++dk) { cs += rho[g.elem(w + di, ej, w - dk)]; ++cn; }
    r.cornerDensity = cs / cn;
    r.iters = opt.history().size();
    r.stop = info.stopReason;
    r.seconds = secs;
    return r;
}

int main() {
    gradientCase(3.0, 0.0);
    gradientCase(3.0, 4.0);

    std::printf("L-bracket benchmark\n");
    const int n = 96, t = 8, w = 38;
    const Problem p = bench::lBracket(n, t, w, 60.0);
    OptSettings o;
    o.volfrac = 0.4;
    o.rmin = 2.5;
    o.maxIter = 500;
    const BracketRun a = runBracket(p, o, w, "compliance");
    std::printf("  compliance only:    %zu iterations (%s), %.0f s, compliance %.3f N mm, volume %.4f, peak von Mises %.3f MPa, density on the inner edge near the corner %.2f\n", a.iters, a.stop.c_str(), a.seconds, a.compliance, a.volume, a.peak, a.cornerDensity);
    OptSettings os = o;
    os.stressConstraint = true;
    os.stressLimit = 0.7 * a.peak;
    const BracketRun b = runBracket(p, os, w, "stress");
    std::printf("  stress constrained: %zu iterations (%s), %.0f s, compliance %.3f N mm, volume %.4f, peak von Mises %.3f MPa (limit %.3f), density on the inner edge near the corner %.2f\n", b.iters, b.stop.c_str(), b.seconds, b.compliance, b.volume, b.peak, os.stressLimit, b.cornerDensity);
    tt::checkTrue(a.stop != "maximum iteration count", "compliance-only run stopped by a convergence criterion");
    tt::checkTrue(b.stop != "maximum iteration count", "stress-constrained run stopped by a convergence criterion");
    tt::checkBelow(b.peak / os.stressLimit, 1.15, "peak von Mises / limit");
    tt::checkBelow(b.volume, 0.4 + 1e-3, "volume fraction");
    tt::checkBelow(b.compliance / a.compliance, 1.25, "compliance relative to the compliance-only design");
    std::printf("  peak stress reduced by %.1f %% for a compliance increase of %.1f %%\n", 100 * (1 - b.peak / a.peak), 100 * (b.compliance / a.compliance - 1));
    return tt::finish("test_stress_opt");
}
