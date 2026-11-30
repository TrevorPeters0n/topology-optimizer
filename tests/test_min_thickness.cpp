// Minimum member thickness by the geometric length-scale constraint (docs/THICKNESS_PLAN.md B4,
// THEORY 17.17). Tolerances fixed before the first run.
//  1. The constraint function alone (double): dg/d(rho~) vs central FD on 20 voxels (best of
//     h = 1e-4 .. 1e-7) within 1e-6 relative, without and with a flat-plate axis.
//  2. Full chain (CPU double reference): dg/dx vs FD (step-size study) best within 1e-5, error
//     falls >= 30x from 1e-2 to 1e-3 or is < 1e-6 there; GPU vs CPU: g within 1e-3 (float
//     fields), gradient rel. L2 1e-3.
//     ADDED (improvements.md #11, same tolerances, fixed before running): the same with the overhang
//     filter (build +Z), where the rule applies to the printed density filtered again (THEORY 17.22).
//  3. End to end, example bracket, 2 mm minimum, voxels 2/3 mm (a third of the minimum),
//     export at 1/3 mm: the constraint is met at the end (g <= 1.05 eps); the export is one
//     piece; at most 0.1 % of the generated surface is thinner than 2 mm minus one export step
//     (1.67 mm) by the wall-thickness measure (feature walls set apart). Without the rule and with
//     the robust option (same voxels and filter radius) the same numbers and the compliance of
//     the final part are reported.
//     ADDED after the first run, which passed every criterion above while the final part's
//     compliance read 2.4e6 N mm (vs ~30): a bug in the padded filter normalisation (B3), which
//     was also applied when the finished design is analysed without a filter, shrinking every
//     density to ~0. Fixed (the normalisation is tied to its radius); added criteria, set
//     before rerunning: the analysis of the optimized field gives the optimizer's compliance
//     within 1 %, and the final part's compliance with the rule is at most 1.5 x that without.
#include "check.h"
#include "core/chain_ref.h"
#include "core/connectivity.h"
#include "core/generate.h"
#include "core/length_scale.h"
#include "core/wall_thickness.h"
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
#include "gpu/pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

using namespace topopt;

int main() {
    std::printf("1. The constraint function alone\n");
    for (int flat : {-1, 2}) {
        Grid g; g.nx = 9; g.ny = 7; g.nz = 6; g.h = 1;
        std::vector<uint8_t> cls(g.numElems(), Design);
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i)
            if ((i == 4 && j == 3) || (i >= 7 && k >= 4)) cls[g.elem(i, j, k)] = Outside;
        cls[g.elem(0, 0, 0)] = Solid;
        std::mt19937 rng(17 + flat);
        std::uniform_real_distribution<double> U(0.3, 0.9);
        std::vector<double> rt(g.numElems(), 0.0);
        for (size_t e = 0; e < rt.size(); ++e) if (cls[e] != Outside) rt[e] = U(rng);
        LengthScaleParams p; p.R = 1.5; p.beta = 6; p.flatAxis = flat;
        std::vector<double> d;
        const double g0 = lengthScaleConstraint(g, cls, rt, p, &d);
        std::vector<size_t> cand;
        double dmax = 0;
        for (size_t e = 0; e < rt.size(); ++e) if (cls[e] != Outside) { cand.push_back(e); dmax = std::max(dmax, std::abs(d[e])); }
        std::shuffle(cand.begin(), cand.end(), rng);
        double worst = 0;
        for (int t = 0; t < 20; ++t) {
            const size_t e = cand[t];
            double best = 1e300;
            for (double h : {1e-4, 1e-5, 1e-6, 1e-7}) {
                std::vector<double> a = rt, b = rt;
                a[e] += h; b[e] -= h;
                const double fd = (lengthScaleConstraint(g, cls, a, p, nullptr) - lengthScaleConstraint(g, cls, b, p, nullptr)) / (2 * h);
                best = std::min(best, std::abs(fd - d[e]) / std::max(std::abs(d[e]), 1e-3 * dmax));
            }
            worst = std::max(worst, best);
        }
        std::printf("  flat axis %d: g = %.4e, worst relative error %.2e\n", flat, g0, worst);
        tt::checkBelow(worst, 1e-6, flat < 0 ? "dg/drho~ vs FD" : "dg/drho~ vs FD (flat plate)");
    }

    std::printf("2. Full chain\n");
    for (int oh : {-1, 4}) {
        const std::string tag = oh < 0 ? "" : " (overhang filter)";
        Problem p;
        p.grid.nx = 10; p.grid.ny = 6; p.grid.nz = 6; p.grid.h = 0.5;
        p.material = Material{"test", 2000.0, 0.3, 0.0};
        const Grid& g = p.grid;
        p.cls.assign(g.numElems(), Design);
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            if (i >= 7 && k >= 4) p.cls[g.elem(i, j, k)] = Outside;
            if (i >= 8 && k < 2) p.cls[g.elem(i, j, k)] = Solid;
        }
        LoadCase a; a.name = "A"; a.fixed.assign(g.numNodes(), 0);
        for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= g.ny; ++j) a.fixed[g.node(0, j, k)] = FixAll;
        for (int j = 0; j <= g.ny; ++j) a.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 0) + 2), -1.0);
        p.cases = {a};
        OptSettings s; s.rmin = 1.0; s.minThickness = 1.0; s.solverRtol = 1e-7; s.overhangDir = oh;
        p.filterNormR = s.rmin / g.h;
        p.filterNorm = paddedFilterNorm(g, p.cls, p.filterNormR, -1, 0, 0);
        std::mt19937 rng(5);
        std::uniform_real_distribution<double> U(0.3, 0.9);
        std::vector<double> x(g.numElems());
        for (auto& v : x) v = U(rng);
        const double penal = 3, beta = 4;
        const RefEval ref = evaluateRef(p, s, x, penal, beta, true);
        std::vector<size_t> design;
        double gmax = 0;
        for (size_t e = 0; e < x.size(); ++e) if (p.cls[e] == Design) { design.push_back(e); gmax = std::max(gmax, std::abs(ref.dLength[e])); }
        std::shuffle(design.begin(), design.end(), rng);
        const double steps[5] = {1e-2, 1e-3, 1e-4, 1e-5, 1e-6};
        double err[5], best = 1e300;
        for (int k = 0; k < 5; ++k) {
            double worst = 0;
            for (int t = 0; t < 20; ++t) {
                const size_t e = design[t];
                std::vector<double> xp = x, xm = x;
                xp[e] += steps[k]; xm[e] -= steps[k];
                const double fd = (evaluateRef(p, s, xp, penal, beta, false).lengthG - evaluateRef(p, s, xm, penal, beta, false).lengthG) / (2 * steps[k]);
                worst = std::max(worst, std::abs(fd - ref.dLength[e]) / std::max(std::abs(ref.dLength[e]), 1e-3 * gmax));
            }
            err[k] = worst; best = std::min(best, worst);
        }
        std::printf("  %s g = %.6e; FD errors by step: %.1e %.1e %.1e %.1e %.1e\n", oh < 0 ? "no overhang filter:" : "overhang filter:", ref.lengthG, err[0], err[1], err[2], err[3], err[4]);
        tt::checkBelow(best, 1e-5, (std::string("CPU: dg/dx vs FD") + tag).c_str());
        tt::checkTrue(err[0] / err[1] >= 30.0 || err[1] < 1e-6, (std::string("CPU: FD error falls >= 30x from 1e-2 to 1e-3, or is < 1e-6 there") + tag).c_str());
        gpu::Pipeline pipe(p, s);
        pipe.setDesign(std::vector<gpu::real>(x.begin(), x.end()));
        const gpu::EvalResult r = pipe.evaluate(penal, beta, true);
        double num = 0, den = 0;
        for (size_t e : design) { num += (r.dLength[e] - ref.dLength[e]) * (r.dLength[e] - ref.dLength[e]); den += ref.dLength[e] * ref.dLength[e]; }
        tt::checkRel(r.lengthG, ref.lengthG, 1e-3, (std::string("GPU g vs CPU") + tag).c_str());
        tt::checkBelow(std::sqrt(num / den), 1e-3, (std::string("GPU dg/dx vs CPU, rel. L2") + tag).c_str());
    }

    std::printf("3. End to end: example bracket, 2 mm minimum\n");
    double partComplianceNoRule = 0;
    for (int mode = 0; mode < 3; ++mode) { // 0: no rule, 1: robust (experimental), 2: minimum thickness
        GenerateSetup s = exampleBracket();
        s.voxelSize = 2.0 / 3.0;
        s.settings.maxIter = 300;
        s.settings.rmin = 2.0;
        if (mode == 1) s.settings.robust = true;
        if (mode == 2) s.settings.minThickness = 2.0;
        const GenerateModel m = buildGenerated(s);
        const OptSettings o = effectiveSettings(s, m);
        gpu::Optimizer opt(m.problem, o);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        const std::vector<gpu::real> phys = opt.pipeline().physicalDensity();
        const std::vector<gpu::real> filt = opt.pipeline().exportField();
        SurfaceReport sr;
        const TriMesh surf = generatedSurface(s, m.problem.grid, std::vector<float>(filt.begin(), filt.end()), 0.5f, s.exportUpsample, s.smoothIters, &sr);
        TriMesh copy = surf;
        size_t extra = 0;
        dropSmallPieces(copy, 0.0, nullptr, &extra);
        const auto th = wallThickness(surf);
        auto exempt = [&](size_t, const double* a, const double* b) {
            const double mid[3] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
            for (const Feature& f : s.features) if (featureSolidSdf(f, mid) < 0) return true;
            return false;
        };
        const double step = s.voxelSize / s.exportUpsample;
        const ThicknessReport r2 = summarizeThickness(surf, th, 2.0, exempt), r1 = summarizeThickness(surf, th, 2.0 - step, exempt);
        const gpu::Analysis an = gpu::analyzeDensity(m.problem, o, std::vector<float>(phys.begin(), phys.end()), opt.penal());
        const gpu::VerifyReport vr = gpu::verifyExport(m.problem, o, surf, an);
        const char* name[3] = {"no rule      ", "robust (exp.)", "min 2 mm     "};
        std::printf("  %s: %zu iterations (%s), volume %.4f, final-part compliance %.4g N mm, mass %.3g g; g = %.3e (eps %.1e); export pieces %zu; "
                    "thinner than 2 mm %.3f %%, than %.2f mm %.3f %% of %.0f mm^2; thinnest %.3f mm\n",
                    name[mode], opt.history().size(), info.stopReason.c_str(), info.volume, vr.complianceMesh[0], vr.meshVolume * s.material.density / 1000,
                    info.lengthG, o.lengthEps, 1 + extra, 100 * r2.areaBelow / r2.areaTotal, 2.0 - step, 100 * r1.areaBelow / r1.areaTotal, r2.areaTotal,
                    r2.minimum);
        const double optC = opt.evaluateCurrent().objective;
        std::printf("    optimizer compliance %.5g N mm, analysis of the field %.5g N mm\n", optC, an.cases[0].compliance);
        if (mode == 0) partComplianceNoRule = vr.complianceMesh[0];
        if (mode != 1) tt::checkRel(an.cases[0].compliance, optC, 0.01, mode == 0 ? "no rule: analysis of the field = optimizer compliance" : "min 2 mm: analysis of the field = optimizer compliance");
        if (mode == 2) {
            tt::checkTrue(vr.complianceMesh[0] <= 1.5 * partComplianceNoRule, "minimum thickness: final-part compliance <= 1.5 x without the rule");
            tt::checkTrue(info.lengthG <= 1.05 * o.lengthEps, "minimum thickness: constraint met at the end");
            tt::checkTrue(extra == 0, "minimum thickness: export is one piece");
            tt::checkBelow(r1.areaBelow / r1.areaTotal, 0.001, "minimum thickness: share of surface thinner than 2 mm - one export step");
        }
    }
    return tt::finish("test_min_thickness");
}
