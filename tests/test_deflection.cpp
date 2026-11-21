// Deflection limits and gram budgets: phase 4 of docs/GENERATE_PLAN.md, THEORY 17.9.
// Tolerances fixed before the first run.
//  1. CPU double reference: the adjoint gradient of the deflection measure q through filter +
//     projection vs central finite differences, as a step-size study (h = 1e-2 .. 1e-6) on 20
//     random design voxels per limit (as test_gradient / test_stress_opt): best step within 1e-5
//     relative; the error falls >= 30x from h = 1e-2 to 1e-3, or is already below 1e-6 at 1e-3.
//     Limits: (A) mean tip displacement in any direction, clamped part; (B) along (0.3, -0.2, 1)
//     with partly sliding supports; (C) a free body (only a 3-2-1 hold, self-balanced loads),
//     tip relative to the best-fit rigid motion of the clamped-end nodes. Run at (p, beta) =
//     (3, 0) and (3, 4).
//  2. GPU vs the CPU reference: q within 1e-4 (relative), gradient rel. L2 1e-3.
//  3. The relative measure ignores rigid motion: adding a rigid translation + rotation to u
//     changes q of (C) by <= 1e-12 (relative).
//  4. Minimum volume with a deflection limit equals minimum volume with the matching compliance
//     limit (example bracket: one load F = 200 N at the load hole, deflection of that hole along
//     the load = compliance / F exactly): final volume fractions within 2 %; the deflection run
//     ends with q within 2 % of the limit, the compliance run with compliance within 2 % of its.
//  5. Duality: minimum compliance at the volume the deflection run found gives a compliance
//     within 7 % of F x limit (the two problems share their optimum; non-convex, separate paths).
//  6. Free body with a deflection limit: the free symmetric part of test_generate_free; its
//     minimum-compliance design at volume 0.2 gives q0 (motor relative to the stack); minimum
//     volume with the limit 1.5 q0 ends with q in [0.95, 1.02] x limit and a volume below 0.2.
//     REVISED after the first run: the limit was on the left motor only; the optimizer cut off
//     the right arm (its thrust had no limit, so removing its load path cost nothing), the
//     right motor floated, compliance rose from 0.6 to ~2000 N mm and the volume went NaN.
//     Not a gradient error (parts 1-5 pass): a minimum-volume problem whose only limits are
//     deflection limits must limit every loaded feature. The checker now reports this (checked
//     here) and the test limits both motors, as a quad setup would; the criterion is unchanged.
//  7. Gram budget: effectiveSettings turns grams into the volume fraction exactly (1e-12); a
//     budget below the features' own mass is reported; project file keeps limits and budget;
//     checks: min volume with only a deflection limit is accepted; a limit on a fixed feature
//     is reported.
#include "check.h"
#include "core/chain_ref.h"
#include "core/disp_limit.h"
#include "core/generate.h"
#include "core/project_io.h"
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
#include "gpu/pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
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
                if (ei >= 8 && ek >= 5) c = Outside;
                else if (ei >= 10 && ek < 2) c = Solid;
                else if (ei >= 3 && ei < 5 && ej >= 3 && ej < 5) c = Void;
                p.cls[g.elem(ei, ej, ek)] = c;
            }
    LoadCase a; a.name = "A"; a.weight = 1.0; a.fixed.assign(g.numNodes(), 0);
    LoadCase b; b.name = "B"; b.weight = 0.5; b.fixed.assign(g.numNodes(), 0);
    LoadCase c; c.name = "C"; c.weight = 0.7; c.fixed.assign(g.numNodes(), 0);
    std::vector<uint32_t> clampNodes, tipNodes;
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j) {
            a.fixed[g.node(0, j, k)] = FixAll;
            if (k == 0) b.fixed[g.node(0, j, k)] = FixAll;
            else b.fixed[g.node(0, j, k)] = FixX;
            clampNodes.push_back(uint32_t(g.node(0, j, k)));
        }
    for (int j = 0; j <= g.ny; ++j) {
        a.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 0) + 2), -1.5);
        b.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 1) + 1), 2.0);
        b.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 1) + 0), -1.0);
        // C: self-balanced, the tip pulled down and the clamped end pushed down twice as hard at
        // mid-span... simply: +z at the clamped end, -z at the tip, and a couple in x to balance the moment.
        tipNodes.push_back(uint32_t(g.node(g.nx, j, 0)));
        tipNodes.push_back(uint32_t(g.node(g.nx, j, 1)));
    }
    // C loads: -1 N z on each tip node (2 rows), +1 N z on clamped-end bottom/top rows, balanced in force;
    // the moment about y of that pair is cancelled by x forces on the top and bottom of the clamped end.
    {
        double F[3] = {0, 0, 0}, M[3] = {0, 0, 0};
        auto addLoad = [&](size_t n, int a2, double v) {
            c.load.emplace_back(uint32_t(3 * n + a2), v);
            const double x[3] = {n % size_t(g.nx + 1) * g.h, (n / size_t(g.nx + 1)) % size_t(g.ny + 1) * g.h, n / (size_t(g.nx + 1) * (g.ny + 1)) * g.h};
            double f[3] = {0, 0, 0}; f[a2] = v;
            F[a2] += v;
            M[0] += x[1] * f[2] - x[2] * f[1]; M[1] += x[2] * f[0] - x[0] * f[2]; M[2] += x[0] * f[1] - x[1] * f[0];
        };
        for (int j = 0; j <= g.ny; ++j) { addLoad(g.node(g.nx, j, 0), 2, -1.0); addLoad(g.node(0, j, 0), 2, 1.0); }
        // Balance M_y with +-x forces at the clamped end, top (k = nz) and bottom (k = 0) rows.
        const double My = M[1], arm = g.nz * g.h;
        for (int j = 0; j <= g.ny; ++j) {
            addLoad(g.node(0, j, g.nz), 0, -My / arm / (g.ny + 1));
            addLoad(g.node(0, j, 0), 0, My / arm / (g.ny + 1));
        }
        std::printf("  case C resultant: F (%.1e, %.1e, %.1e), M (%.1e, %.1e, %.1e)\n", F[0], F[1], F[2], M[0], M[1], M[2]);
    }
    // C hold: 3-2-1 on clamped-end corners.
    c.fixed[g.node(0, 0, 0)] = FixAll;
    c.fixed[g.node(0, g.ny, 0)] = FixX | FixZ;
    c.fixed[g.node(0, 0, g.nz)] = FixX;
    const double dirAny[3] = {0, 0, 1}, dirB[3] = {0.3, -0.2, 1};
    a.dispLimits.push_back(makeDispLimit(g, tipNodes, nullptr, true, dirAny, 0.1, "A tip"));
    b.dispLimits.push_back(makeDispLimit(g, tipNodes, nullptr, false, dirB, 0.1, "B tip"));
    c.dispLimits.push_back(makeDispLimit(g, tipNodes, &clampNodes, true, dirAny, 0.1, "C tip rel"));
    p.cases = {a, b, c};
    return p;
}

static void gradientCase(double penal, double beta) {
    std::printf("1./2. Gradients at penal = %.1f, beta = %.1f\n", penal, beta);
    const Problem p = makeProblem();
    OptSettings s;
    s.rmin = 1.2;
    s.solverRtol = 1e-7;
    const size_t ne = p.grid.numElems();
    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> uni(0.2, 0.9);
    std::vector<double> x(ne);
    for (auto& v : x) v = uni(rng);
    const RefEval ref = evaluateRef(p, s, x, penal, beta, true);
    std::vector<size_t> design;
    for (size_t e = 0; e < ne; ++e) if (p.cls[e] == Design) design.push_back(e);
    std::shuffle(design.begin(), design.end(), rng);
    const double steps[5] = {1e-2, 1e-3, 1e-4, 1e-5, 1e-6};
    gpu::Pipeline pipe(p, s);
    pipe.setDesign(std::vector<gpu::real>(x.begin(), x.end()));
    const gpu::EvalResult r = pipe.evaluate(penal, beta, true);
    for (size_t c = 0; c < p.cases.size(); ++c) {
        const std::vector<double>& gr = ref.dDisp[c][0];
        double gmax = 0;
        for (size_t e : design) gmax = std::max(gmax, std::abs(gr[e]));
        double err[5], best = 1e300;
        for (int k = 0; k < 5; ++k) {
            const double h = steps[k];
            double worst = 0;
            for (int t = 0; t < 20; ++t) {
                const size_t e = design[t];
                std::vector<double> xp = x, xm = x;
                xp[e] += h; xm[e] -= h;
                const double fd = (evaluateRef(p, s, xp, penal, beta, false).dispQ[c][0] - evaluateRef(p, s, xm, penal, beta, false).dispQ[c][0]) / (2 * h);
                worst = std::max(worst, std::abs(fd - gr[e]) / std::max(std::abs(gr[e]), 1e-3 * gmax));
            }
            err[k] = worst;
            best = std::min(best, worst);
        }
        std::printf("  %-10s q = %.6e mm; FD errors by step: %.1e %.1e %.1e %.1e %.1e\n", p.cases[c].dispLimits[0].name.c_str(), ref.dispQ[c][0], err[0], err[1], err[2],
                    err[3], err[4]);
        char msg[128];
        std::snprintf(msg, sizeof msg, "CPU %s: dq/dx vs central FD, worst rel. error at best step", p.cases[c].dispLimits[0].name.c_str());
        tt::checkBelow(best, 1e-5, msg);
        std::snprintf(msg, sizeof msg, "CPU %s: FD error falls >= 30x from h=1e-2 to 1e-3, or is < 1e-6 at 1e-3", p.cases[c].dispLimits[0].name.c_str());
        tt::checkTrue(err[0] / err[1] >= 30.0 || err[1] < 1e-6, msg);
        // GPU
        const std::vector<gpu::real>& gg = r.dDisp[c][0];
        double num = 0, den = 0;
        for (size_t e : design) { num += (gg[e] - gr[e]) * (gg[e] - gr[e]); den += gr[e] * gr[e]; }
        std::snprintf(msg, sizeof msg, "GPU %s: q vs CPU reference", p.cases[c].dispLimits[0].name.c_str());
        tt::checkRel(r.dispQ[c][0], ref.dispQ[c][0], 1e-4, msg);
        std::snprintf(msg, sizeof msg, "GPU %s: gradient vs CPU reference, rel. L2", p.cases[c].dispLimits[0].name.c_str());
        tt::checkBelow(std::sqrt(num / den), 1e-3, msg);
    }
}

int main() {
    gradientCase(3.0, 0.0);
    gradientCase(3.0, 4.0);

    std::printf("3. The relative measure ignores rigid motion\n");
    {
        const Problem p = makeProblem();
        const Grid& g = p.grid;
        std::mt19937 rng(9);
        std::uniform_real_distribution<double> U(-1, 1);
        std::vector<double> u(g.numDofs());
        for (double& v : u) v = 0.01 * U(rng);
        double ub[3];
        const DispLimit& d = p.cases[2].dispLimits[0];
        const double q0 = dispMeasure(d, u, ub);
        const double t[3] = {0.3, -0.2, 0.5}, w[3] = {0.02, -0.05, 0.03};
        for (size_t n = 0; n < g.numNodes(); ++n) {
            const double x[3] = {g.origin[0] + double(n % size_t(g.nx + 1)) * g.h, g.origin[1] + double((n / size_t(g.nx + 1)) % size_t(g.ny + 1)) * g.h,
                                 g.origin[2] + double(n / (size_t(g.nx + 1) * (g.ny + 1))) * g.h};
            const double wx[3] = {w[1] * x[2] - w[2] * x[1], w[2] * x[0] - w[0] * x[2], w[0] * x[1] - w[1] * x[0]};
            for (int a = 0; a < 3; ++a) u[3 * n + a] += t[a] + wx[a];
        }
        const double q1 = dispMeasure(d, u, ub);
        std::printf("  q before %.12e, after adding a rigid motion %.12e\n", q0, q1);
        tt::checkRel(q1, q0, 1e-12, "relative deflection unchanged by a rigid motion");
    }

    const double F = 200.0, dmax = 0.2;
    double vDefl = 0;
    std::printf("4. Minimum volume: deflection limit vs the matching compliance limit (bracket)\n");
    {
        auto runMinVol = [&](bool useDefl, double& vol, double& q, double& comp, size_t& iters) {
            GenerateSetup s = exampleBracket();
            s.settings.formulation = Formulation::MinVolume;
            s.settings.maxIter = 300;
            if (useDefl) {
                DeflectionLimit d; d.feature = 2; d.loadCase = 0; d.limit = dmax; d.anyDirection = false; d.dir[0] = 0; d.dir[1] = 0; d.dir[2] = -1;
                s.deflectionLimits = {d};
            } else {
                s.settings.complianceLimit = F * dmax;
            }
            const GenerateModel m = buildGenerated(s);
            gpu::Optimizer opt(m.problem, effectiveSettings(s, m));
            gpu::IterInfo info;
            while (opt.step(info)) {}
            const std::vector<gpu::real> phys = opt.pipeline().physicalDensity();
            const gpu::Analysis a = gpu::analyzeDensity(m.problem, effectiveSettings(s, m), std::vector<float>(phys.begin(), phys.end()), opt.penal());
            vol = a.volumeFraction;
            comp = a.cases[0].compliance;
            q = a.cases[0].deflection.empty() ? comp / F : a.cases[0].deflection[0];
            iters = opt.history().size();
            std::printf("  %-18s %zu iterations (%s): volume %.4f, compliance %.4f N mm (limit %.4g), deflection %.5f mm (limit %.4g)\n",
                        useDefl ? "deflection limit:" : "compliance limit:", iters, info.stopReason.c_str(), vol, comp, F * dmax, q, dmax);
        };
        double vD, qD, cD, vC, qC, cC;
        size_t iD, iC;
        runMinVol(true, vD, qD, cD, iD);
        runMinVol(false, vC, qC, cC, iC);
        vDefl = vD;
        tt::checkRel(vD, vC, 0.02, "volume: deflection-limited vs compliance-limited");
        tt::checkRel(qD, dmax, 0.02, "deflection run: deflection at the limit");
        tt::checkRel(cC, F * dmax, 0.02, "compliance run: compliance at the limit");
    }

    std::printf("5. Duality: minimum compliance at that volume\n");
    {
        GenerateSetup s = exampleBracket();
        s.settings.volfrac = vDefl;
        s.settings.maxIter = 300;
        const GenerateModel m = buildGenerated(s);
        gpu::Optimizer opt(m.problem, s.settings);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        const gpu::EvalResult r = opt.evaluateCurrent();
        std::printf("  volume %.4f: compliance %.4f N mm, F x limit %.4f N mm (%+.2f %%)\n", r.volume, r.compliance[0], F * dmax, 100 * (r.compliance[0] / (F * dmax) - 1));
        tt::checkRel(r.compliance[0], F * dmax, 0.07, "min-compliance design at that volume vs F x limit");
    }

    std::printf("6. Free body with a deflection limit\n");
    {
        GenerateSetup s;
        s.material = materialLibrary()[0];
        s.voxelSize = 1.0;
        Feature mot; mot.kind = FeatureKind::HoleMount; mot.holeDia = 3.2; mot.bossDia = 8; mot.height = 4;
        Feature mL = mot; mL.name = "motor left"; mL.pos[0] = -40;
        Feature mR = mot; mR.name = "motor right"; mR.pos[0] = 40;
        Feature st; st.kind = FeatureKind::BoltPattern; st.name = "stack"; st.spacingA = 20; st.spacingB = 20; st.bossDia = 6.5; st.holeDia = 3.2; st.height = 4;
        s.features = {mL, mR, st};
        s.margin[0] = s.margin[1] = 4; s.margin[2] = s.margin[3] = 8; s.margin[4] = s.margin[5] = 3;
        FeatureLoad tL; tL.kind = FeatureLoad::Force; tL.feature = 0; tL.force[2] = 6;
        FeatureLoad tR = tL; tR.feature = 1;
        s.loads = {tL, tR};
        FeatureMass a1; a1.name = "motor"; a1.feature = 0; a1.grams = 30; a1.offset[2] = 10;
        FeatureMass a2 = a1; a2.feature = 1;
        FeatureMass bat; bat.name = "battery"; bat.feature = 2; bat.grams = 150; bat.offset[2] = -15;
        s.masses = {a1, a2, bat};
        s.caseNames = {"Punch-out"};
        s.settings.volfrac = 0.2; s.settings.rmin = 1.5; s.settings.maxIter = 150;
        DeflectionLimit d; d.feature = 0; d.loadCase = 0; d.anyDirection = true; d.limit = 1.0; // placeholder for q0
        s.deflectionLimits = {d};
        double q0 = 0;
        {
            const GenerateModel m = buildGenerated(s);
            // min compliance (the deflection limit at 1 mm is far above what this design reaches; it only reports q)
            gpu::Optimizer opt(m.problem, s.settings);
            gpu::IterInfo info;
            while (opt.step(info)) {}
            q0 = opt.evaluateCurrent().dispQ[0][0];
            std::printf("  min compliance at 0.2: motor deflection relative to the stack q0 = %.5f mm (%zu iterations)\n", q0, opt.history().size());
        }
        s.deflectionLimits[0].limit = 1.5 * q0;
        s.settings.formulation = Formulation::MinVolume;
        {
            auto has = [](const std::vector<Issue>& v, const char* t) { for (const auto& i : v) if (i.level == Issue::Error && i.title.find(t) != std::string::npos) return true; return false; };
            tt::checkTrue(has(checkGenerate(s), "nothing limits it"), "min volume limiting one motor only: the unlimited motor is reported");
        }
        DeflectionLimit d2 = s.deflectionLimits[0];
        d2.feature = 1;
        s.deflectionLimits.push_back(d2);
        s.settings.maxIter = 300;
        const GenerateModel m = buildGenerated(s);
        gpu::Optimizer opt(m.problem, s.settings);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        const gpu::EvalResult r = opt.evaluateCurrent();
        const double q = std::max(r.dispQ[0][0], r.dispQ[0][1]), lim = 1.5 * q0;
        std::printf("  min volume with limit %.5f mm: %zu iterations (%s), volume %.4f, q = %.5f mm (%.3f x limit)\n", lim, opt.history().size(), info.stopReason.c_str(),
                    r.volume, q, q / lim);
        tt::checkTrue(q <= 1.02 * lim && q >= 0.95 * lim, "free body: deflection ends at the limit (0.95 .. 1.02)");
        tt::checkTrue(r.volume < 0.2, "free body: less material than the stiffest design at 0.2");
    }

    std::printf("7. Gram budget, checks, project file\n");
    {
        GenerateSetup s = exampleBracket();
        s.massBudget = 18.5;
        const GenerateModel m = buildGenerated(s);
        const OptSettings o = effectiveSettings(s, m);
        size_t inPart = 0;
        for (uint8_t c : m.problem.cls) inPart += c != Outside;
        const double grams = o.volfrac * double(inPart) * std::pow(m.problem.grid.h, 3) * s.material.density / 1000.0;
        std::printf("  18.5 g of %s -> volume fraction %.6f -> %.12g g\n", s.material.name.c_str(), o.volfrac, grams);
        tt::checkRel(grams, 18.5, 1e-12, "gram budget -> volume fraction -> grams");
        auto has = [](const std::vector<Issue>& v, const char* t, Issue::Level lv) {
            for (const auto& i : v) if (i.level == lv && i.title.find(t) != std::string::npos) return true;
            return false;
        };
        GenerateSetup mv = exampleBracket();
        mv.settings.formulation = Formulation::MinVolume;
        DeflectionLimit d; d.feature = 2; d.limit = 0.3;
        mv.deflectionLimits = {d};
        tt::checkTrue(!has(checkGenerate(mv), "needs a limit", Issue::Error), "min volume with only a deflection limit is accepted");
        GenerateSetup fx = mv;
        fx.deflectionLimits[0].feature = 0; // a wall bolt: fixed
        tt::checkTrue(has(checkGenerate(fx), "has no effect", Issue::Warning), "a limit on a fixed feature is reported");
        GenerateSetup small = exampleBracket();
        small.massBudget = 1.0;
        tt::checkTrue(has(checkGenerateFull(small), "weigh more than", Issue::Error), "a budget below the features' own mass is reported");
        saveGenerate("test_deflection.json", mv);
        GenerateSetup r = loadGenerate("test_deflection.json");
        std::remove("test_deflection.json");
        GenerateSetup b2 = s;
        saveGenerate("test_deflection2.json", b2);
        GenerateSetup r2 = loadGenerate("test_deflection2.json");
        std::remove("test_deflection2.json");
        tt::checkTrue(r.deflectionLimits.size() == 1 && r.deflectionLimits[0].feature == 2 && r.deflectionLimits[0].limit == 0.3 && r2.massBudget == 18.5,
                      "project file keeps deflection limits and the mass budget");
    }
    return tt::finish("test_deflection");
}
