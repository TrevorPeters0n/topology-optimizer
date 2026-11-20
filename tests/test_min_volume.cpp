// "Lightest part that is strong enough": minimum volume subject to stress and/or
// compliance limits (Formulation::MinVolume, docs/THEORY.md section 13).
// Tolerances fixed before the first run.
//  1. Gradients. The new ingredient is the compliance gradient of each load case
//     on its own (the objective's gradient is the volume gradient and the stress
//     gradients are the existing ones, both checked in test_gradient /
//     test_stress_opt). Problem with outside, keep-solid and keep-void voxels and
//     two load cases with different supports (as in test_gradient):
//       a. CPU double reference, analytic gradient of compliance_i (single-case
//          evaluation) vs central finite differences of compliance_i in the
//          two-case evaluation, step-size study on 25 design voxels: best step
//          within 1e-5 relative; error falls >= 30x from h=1e-2 to 1e-3 or is
//          below 1e-6 there.
//       b. GPU per-case gradient (Pipeline::dcCase) vs that reference: rel. L2
//          1e-3; per-case compliance 1e-4.
//  2. L-bracket benchmark (as in test_stress_opt: 96 x 8 x 96 voxels, clamped at
//     the top, tip load 60 N, keep-solid pads excluded from the stress measure).
//       a. compliance design at volume fraction 0.4 -> compliance C0, peak s0
//          (largest von Mises over non-pad voxels with density >= 0.5)
//       b. minimum volume with compliance <= C0. This is the dual of (a): its
//          optimum should be the same structure, so
//            |volume - 0.4| <= 0.03,  compliance <= 1.02 C0
//       c. minimum volume with peak stress <= s0 (no compliance limit). The design
//          of (a) is feasible for this problem, so the optimum should be no heavier:
//            volume <= 0.42,  peak <= 1.15 s0 (as test_stress_opt: the p-norm with
//            adaptive normalization tracks the maximum only approximately)
//       All runs must stop by a convergence criterion.
#include "check.h"
#include "core/benchmarks.h"
#include "core/chain_ref.h"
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
    std::printf("Per-load-case compliance gradient: penal = %.1f, beta = %.1f\n", penal, beta);
    const Problem p = gradientProblem();
    OptSettings s;
    s.rmin = 1.2;
    s.solverRtol = 1e-8;
    s.formulation = Formulation::MinVolume;
    s.complianceLimit = 1.0;
    const size_t ne = p.grid.numElems();
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> uni(0.2, 0.9);
    std::vector<double> x(ne);
    for (auto& v : x) v = uni(rng);
    std::vector<size_t> design;
    for (size_t e = 0; e < ne; ++e) if (p.cls[e] == Design) design.push_back(e);
    std::shuffle(design.begin(), design.end(), rng);

    gpu::Pipeline pipe(p, s);
    pipe.setDesign(std::vector<gpu::real>(x.begin(), x.end()));
    const gpu::EvalResult r = pipe.evaluate(penal, beta, true);
    const RefEval both = evaluateRef(p, s, x, penal, beta, false);

    for (int c = 0; c < 2; ++c) {
        Problem pc = p;
        pc.cases = {p.cases[c]};
        pc.cases[0].weight = 1.0;
        const RefEval ref = evaluateRef(pc, s, x, penal, beta, true); // ref.dc = d compliance_c / dx
        double gmax = 0;
        for (size_t e : design) gmax = std::max(gmax, std::abs(ref.dc[e]));
        const double steps[5] = {1e-2, 1e-3, 1e-4, 1e-5, 1e-6};
        double err[5], best = 1e300;
        for (int k = 0; k < 5; ++k) {
            double worst = 0;
            for (int t = 0; t < 25; ++t) {
                const size_t e = design[t];
                std::vector<double> xp = x, xm = x;
                xp[e] += steps[k]; xm[e] -= steps[k];
                const double fd = (evaluateRef(p, s, xp, penal, beta, false).compliance[c] - evaluateRef(p, s, xm, penal, beta, false).compliance[c]) / (2 * steps[k]);
                worst = std::max(worst, std::abs(fd - ref.dc[e]) / std::max(std::abs(ref.dc[e]), 1e-3 * gmax));
            }
            err[k] = worst;
            best = std::min(best, worst);
            std::printf("  case %d, FD step %.0e: worst rel. error %.3e\n", c, steps[k], worst);
        }
        tt::checkBelow(best, 1e-5, "CPU: compliance_i gradient vs central FD of compliance_i, worst rel. error at best step");
        tt::checkTrue(err[0] / err[1] >= 30.0 || err[1] <= 1e-6, "CPU: FD error falls >= 30x from h=1e-2 to h=1e-3 (or is below 1e-6 there)");

        std::vector<gpu::real> dcc(ne);
        gpu::deviceDownload(dcc.data(), pipe.dcCase(c), ne * sizeof(gpu::real));
        double num = 0, den = 0;
        for (size_t e : design) { const double d = double(dcc[e]) - ref.dc[e]; num += d * d; den += ref.dc[e] * ref.dc[e]; }
        tt::checkRel(r.compliance[c], both.compliance[c], 1e-4, "GPU compliance_i vs CPU reference");
        tt::checkBelow(std::sqrt(num / den), 1e-3, "GPU per-case compliance gradient vs CPU reference, rel. L2");
    }
}

struct Run { double peak, compliance, volume; size_t iters; std::string stop; double seconds, perIter; };

static Run runBracket(const Problem& p, const OptSettings& o) {
    gpu::Optimizer opt(p, o);
    gpu::IterInfo info;
    double secs = 0;
    std::vector<double> times;
    while (opt.step(info)) { secs += info.seconds; times.push_back(info.seconds); }
    opt.evaluateCurrent();
    const std::vector<gpu::real> rho = opt.pipeline().physicalDensity();
    OptSettings oa = o;
    oa.stressConstraint = false;
    oa.formulation = Formulation::MinCompliance;
    const gpu::Analysis a = gpu::analyzeDensity(p, oa, std::vector<float>(rho.begin(), rho.end()), opt.penal());
    Run r{};
    for (size_t e = 0; e < rho.size(); ++e)
        if (p.cls[e] == Design && rho[e] >= 0.5) r.peak = std::max(r.peak, double(a.vonMises[0][e]));
    r.compliance = a.cases[0].compliance;
    r.volume = a.volumeFraction;
    r.iters = opt.history().size();
    r.stop = info.stopReason;
    r.seconds = secs;
    std::sort(times.begin(), times.end());
    r.perIter = times.empty() ? 0 : times[times.size() / 2];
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
    const Run a = runBracket(p, o);
    std::printf("  a. min compliance, volume <= 0.4:  %zu iterations (%s), %.3f s/iter, compliance %.4f N mm, volume %.4f, peak %.3f MPa\n", a.iters, a.stop.c_str(), a.perIter, a.compliance, a.volume, a.peak);

    OptSettings ob = o;
    ob.formulation = Formulation::MinVolume;
    ob.complianceLimit = a.compliance;
    const Run b = runBracket(p, ob);
    std::printf("  b. min volume, compliance <= C0:   %zu iterations (%s), %.3f s/iter, compliance %.4f N mm, volume %.4f, peak %.3f MPa\n", b.iters, b.stop.c_str(), b.perIter, b.compliance, b.volume, b.peak);

    OptSettings oc = o;
    oc.formulation = Formulation::MinVolume;
    oc.stressConstraint = true;
    oc.stressLimit = a.peak;
    const Run c = runBracket(p, oc);
    std::printf("  c. min volume, peak <= s0:         %zu iterations (%s), %.3f s/iter, compliance %.4f N mm, volume %.4f, peak %.3f MPa\n", c.iters, c.stop.c_str(), c.perIter, c.compliance, c.volume, c.peak);

    tt::checkTrue(a.stop != "maximum iteration count", "a: stopped by a convergence criterion");
    tt::checkTrue(b.stop != "maximum iteration count", "b: stopped by a convergence criterion");
    tt::checkTrue(c.stop != "maximum iteration count", "c: stopped by a convergence criterion");
    tt::checkBelow(std::abs(b.volume - 0.4), 0.03, "b: |volume - 0.4| (dual of a)");
    tt::checkBelow(b.compliance / a.compliance, 1.02, "b: compliance / C0");
    tt::checkBelow(c.volume, 0.42, "c: volume fraction (a is feasible at 0.4)");
    tt::checkBelow(c.peak / a.peak, 1.15, "c: peak von Mises / limit");
    return tt::finish("test_min_volume");
}
