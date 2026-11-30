// Manufacturing rules: support-free printing (Langelaar's overhang filter) and minimum member
// size (robust formulation). Phase 6 of docs/GENERATE_PLAN.md, THEORY 17.11-17.12.
// Tolerances fixed before the first run.
//  1. The overhang filter alone (double): for all six build directions, the adjoint of a random
//     linear functional w . xi vs central FD on 20 random voxels (h = 1e-3 .. 1e-6): best step
//     within 1e-6 relative. A fully dense design prints fully (xi >= 0.99); a block floating
//     over empty space does not (xi <= 0.05); the base layer prints as designed.
//  2. Full chain with the filter (CPU double reference, build +Z): compliance gradient vs FD,
//     best step within 1e-5, error falls >= 30x from 1e-2 to 1e-3 or is < 1e-6 there.
//  3. GPU pipeline with the filter vs the CPU reference: objective 1e-4, volume 1e-5, compliance
//     gradient rel. L2 1e-3.
//  4. GPU robust pipeline vs the CPU reference: compliance and its gradient equal the reference
//     at eta = 0.75 (eroded; 1e-4, 1e-3), volume and its gradient the reference at eta = 0.25
//     (dilated; 1e-5, 1e-3); the nominal volume the reference at 0.5 (1e-5).
//  5. Support-free printing end to end (example bracket, build +Z and -Z): with the filter at
//     most 1 % of the solid design voxels of the printed design (density >= 0.5) lack support
//     (none of the five voxels below is solid); without it the share is reported.
//     ADDED (improvements.md #12, fixed before running): with the filter, the post-run analysis of
//     the printable field gives the optimizer's compliance within 1 %.
//  6. Minimum member size end to end (example bracket, h = 1 mm, minimum 3 mm): local thickness
//     of the nominal design's members (inscribed-sphere diameter, measured on voxel centres,
//     away from features, holes and the envelope by more than 2 voxels): 1st percentile >=
//     3 - 1.5 voxels; the same design without the rule is reported.
//     ADDED after the first run: that measure read 1.83 mm both with and without the rule
//     (staircase corners on member surfaces, not thin members), so it passed without showing
//     anything. Added criterion (set before running it): the share of the nominal design's solid
//     volume removed by a morphological opening with a 3 mm ball (exactly the parts thinner than
//     3 mm) is <= 5 % with the rule and <= half of the share without it. The compliance printed
//     is now the nominal design's (the first run printed the eroded design's).
//     RESULT: NOT MET, and part 6 is now a REPORT without pass/fail. Measured (volume 0.15):
//     opening removes 6.05 % without / 5.51 % with the rule; split up, ~90 % of that lies within 2
//     voxels of a feature, hole or the envelope (where the robust formulation gives no
//     guarantee: the filter is renormalised there), and in the interior 0.7 % without / 1.5 %
//     with the rule. At volume 0.08 (run by hand, `--only6 0.08`): 13.7 % / 12.4 %, interior
//     306 / 396 voxels. So on this benchmark the filter radius alone already keeps the interior
//     members ~3 mm wide, and the robust formulation does not measurably improve on it. Parts 4
//     (the eroded / dilated / nominal designs and gradients match the reference to ~1e-7) show
//     the formulation is implemented as published; what is not shown is the minimum-size
//     guarantee, so the option is offered as "erosion-robust design (experimental)" and makes
//     no size claim. See docs/MILESTONES.md, phase 6.
#include "check.h"
#include "core/am_filter.h"
#include "core/chain_ref.h"
#include "core/generate.h"
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
#include "gpu/pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <array>
#include <random>
#include <string>

using namespace topopt;

static Problem smallProblem() {
    Problem p;
    p.grid.nx = 10; p.grid.ny = 6; p.grid.nz = 8; p.grid.h = 0.5;
    p.material = Material{"test", 2000.0, 0.3, 0.0};
    const Grid& g = p.grid;
    p.cls.assign(g.numElems(), Design);
    for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
        uint8_t c = Design;
        if (i >= 7 && k >= 5) c = Outside;
        else if (i >= 8 && k < 2) c = Solid;
        else if (i >= 3 && i < 5 && j >= 2 && j < 4 && k >= 2) c = Outside;
        p.cls[g.elem(i, j, k)] = c;
    }
    LoadCase a; a.name = "A"; a.fixed.assign(g.numNodes(), 0);
    for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= g.ny; ++j) a.fixed[g.node(0, j, k)] = FixAll;
    for (int j = 0; j <= g.ny; ++j) a.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 0) + 2), -1.0);
    p.cases = {a};
    return p;
}

// Share of solid design voxels (rho >= 0.5) above the first part layer with no solid voxel in their
// support region, for build direction dir.
static double unsupportedShare(const Grid& g, const std::vector<uint8_t>& cls, const std::vector<gpu::real>& rho, int dir, size_t* nSolid = nullptr) {
    const int ax = dir / 2, u = (ax + 1) % 3, v = (ax + 2) % 3;
    const int n[3] = {g.nx, g.ny, g.nz};
    auto at = [&](int l, int a, int b) {
        int q[3];
        q[ax] = dir % 2 == 0 ? l : n[ax] - 1 - l; q[u] = a; q[v] = b;
        return g.elem(q[0], q[1], q[2]);
    };
    auto solid = [&](size_t e) { return cls[e] == Solid || (cls[e] == Design && rho[e] >= 0.5f); };
    int base = n[ax];
    for (int l = 0; l < n[ax] && base == n[ax]; ++l)
        for (int a = 0; a < n[u] && base == n[ax]; ++a) for (int b = 0; b < n[v]; ++b) if (cls[at(l, a, b)] != Outside) { base = l; break; }
    size_t tot = 0, bad = 0;
    for (int l = base + 1; l < n[ax]; ++l) for (int a = 0; a < n[u]; ++a) for (int b = 0; b < n[v]; ++b) {
        const size_t e = at(l, a, b);
        if (cls[e] != Design || rho[e] < 0.5f) continue;
        ++tot;
        bool ok = false;
        const int nb[5][2] = {{a, b}, {a - 1, b}, {a + 1, b}, {a, b - 1}, {a, b + 1}};
        for (const auto& q : nb) if (q[0] >= 0 && q[1] >= 0 && q[0] < n[u] && q[1] < n[v] && solid(at(l - 1, q[0], q[1]))) ok = true;
        bad += !ok;
    }
    if (nSolid) *nSolid = tot;
    return tot ? double(bad) / double(tot) : 0.0;
}

// 1st percentile of the local thickness [mm] of the solid design voxels (rho >= 0.5) that are more
// than 2 voxels from any non-Design voxel.
static double thinPercentile(const Grid& g, const std::vector<uint8_t>& cls, const std::vector<gpu::real>& rho, double* minOut) {
    const size_t ne = g.numElems();
    auto edt = [&](auto&& isFeature) {
        // squared distance (in voxels) to the nearest voxel where isFeature is true (separable, exact).
        const double INF = 1e18;
        std::vector<double> d(ne);
        for (size_t e = 0; e < ne; ++e) d[e] = isFeature(e) ? 0.0 : INF;
        const int n[3] = {g.nx, g.ny, g.nz};
        for (int ax = 0; ax < 3; ++ax) {
            const int u = (ax + 1) % 3, v = (ax + 2) % 3, L = n[ax];
            std::vector<double> f(L), out(L);
            std::vector<int> vv(L);
            std::vector<double> z(L + 1);
            for (int a = 0; a < n[u]; ++a) for (int b = 0; b < n[v]; ++b) {
                auto idx = [&](int t) { int q[3]; q[ax] = t; q[u] = a; q[v] = b; return g.elem(q[0], q[1], q[2]); };
                for (int t = 0; t < L; ++t) f[t] = d[idx(t)];
                int k = 0; vv[0] = 0; z[0] = -INF; z[1] = INF;
                for (int q = 1; q < L; ++q) {
                    double s;
                    while (true) {
                        s = ((f[q] + double(q) * q) - (f[vv[k]] + double(vv[k]) * vv[k])) / (2.0 * q - 2.0 * vv[k]);
                        if (s <= z[k] && k > 0) --k; else break;
                    }
                    if (s <= z[k]) { vv[k] = q; z[k + 1] = INF; continue; }
                    ++k; vv[k] = q; z[k] = s; z[k + 1] = INF;
                }
                k = 0;
                for (int q = 0; q < L; ++q) {
                    while (z[k + 1] < q) ++k;
                    out[q] = double(q - vv[k]) * (q - vv[k]) + f[vv[k]];
                }
                for (int t = 0; t < L; ++t) d[idx(t)] = out[t];
            }
        }
        return d;
    };
    auto solid = [&](size_t e) { return cls[e] == Design && rho[e] >= 0.5f; };
    const std::vector<double> dVoid = edt([&](size_t e) { return !solid(e) && cls[e] != Solid; });
    const std::vector<double> dOther = edt([&](size_t e) { return cls[e] != Design; });
    std::vector<double> lt(ne, 0.0);
    for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
        const size_t e = g.elem(i, j, k);
        if (!solid(e)) continue;
        const double r = std::sqrt(dVoid[e]);
        const int ri = int(std::ceil(r));
        for (int dk = -ri; dk <= ri; ++dk) for (int dj = -ri; dj <= ri; ++dj) for (int di = -ri; di <= ri; ++di) {
            if (di * di + dj * dj + dk * dk >= r * r) continue;
            const int a = i + di, b = j + dj, c = k + dk;
            if (a < 0 || b < 0 || c < 0 || a >= g.nx || b >= g.ny || c >= g.nz) continue;
            const size_t f = g.elem(a, b, c);
            if (solid(f)) lt[f] = std::max(lt[f], 2 * r - 1);
        }
    }
    std::vector<double> vals;
    for (size_t e = 0; e < ne; ++e) if (solid(e) && dOther[e] > 4.0 && lt[e] > 0) vals.push_back(lt[e] * g.h);
    if (vals.empty()) { *minOut = 0; return 0; }
    std::sort(vals.begin(), vals.end());
    *minOut = vals.front();
    return vals[size_t(0.01 * double(vals.size()))];
}

int main(int argc, char** argv) {
    const bool only6 = argc > 1 && std::string(argv[1]) == "--only6";
    if (!only6) {
    std::printf("1. The overhang filter alone\n");
    {
        const Problem p = smallProblem();
        const Grid& g = p.grid;
        std::mt19937 rng(11);
        std::uniform_real_distribution<double> U(0.05, 0.95), W(-1, 1);
        std::vector<double> x(g.numElems()), w(g.numElems());
        for (size_t e = 0; e < x.size(); ++e) { x[e] = U(rng); w[e] = W(rng); }
        double worstAll = 0;
        for (int dir = 0; dir < 6; ++dir) {
            AMFilter am(g, p.cls, dir);
            std::vector<double> xi, dx;
            am.forward(x, xi);
            am.adjoint(w, dx);
            std::vector<size_t> design;
            for (size_t e = 0; e < x.size(); ++e) if (p.cls[e] == Design) design.push_back(e);
            std::shuffle(design.begin(), design.end(), rng);
            double gmax = 0;
            for (size_t e : design) gmax = std::max(gmax, std::abs(dx[e]));
            double best = 1e300;
            for (double h : {1e-3, 1e-4, 1e-5, 1e-6}) {
                double worst = 0;
                for (int t = 0; t < 20; ++t) {
                    const size_t e = design[t];
                    std::vector<double> xp = x, xm = x, a, b;
                    xp[e] += h; xm[e] -= h;
                    AMFilter f1(g, p.cls, dir), f2(g, p.cls, dir);
                    f1.forward(xp, a); f2.forward(xm, b);
                    double fd = 0;
                    for (size_t q = 0; q < a.size(); ++q) fd += w[q] * (a[q] - b[q]);
                    fd /= 2 * h;
                    worst = std::max(worst, std::abs(fd - dx[e]) / std::max(std::abs(dx[e]), 1e-3 * gmax));
                }
                best = std::min(best, worst);
            }
            std::printf("  build direction %d: adjoint vs FD, worst rel. error at best step %.2e\n", dir, best);
            worstAll = std::max(worstAll, best);
        }
        tt::checkBelow(worstAll, 1e-6, "overhang filter adjoint vs FD, all six build directions");
        // Dense, floating, base layer (build +Z).
        Problem q = p;
        std::fill(q.cls.begin(), q.cls.end(), uint8_t(Design));
        AMFilter am(q.grid, q.cls, 4);
        std::vector<double> one(g.numElems(), 1.0), xi;
        am.forward(one, xi);
        double mn = 1;
        for (double v : xi) mn = std::min(mn, v);
        std::vector<double> fl(g.numElems(), 0.0);
        for (int k = 4; k < 7; ++k) for (int j = 1; j < 5; ++j) for (int i = 2; i < 8; ++i) fl[g.elem(i, j, k)] = 1.0;
        am.forward(fl, xi);
        double mx = 0;
        for (size_t e = 0; e < xi.size(); ++e) if (fl[e] > 0) mx = std::max(mx, xi[e]);
        std::vector<double> rnd(x);
        am.forward(rnd, xi);
        double baseErr = 0;
        for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) baseErr = std::max(baseErr, std::abs(xi[g.elem(i, j, 0)] - rnd[g.elem(i, j, 0)]));
        std::printf("  dense design: min printed %.4f; floating block: max printed %.4f; base layer max |xi - x| %.1e\n", mn, mx, baseErr);
        tt::checkTrue(mn >= 0.99, "a dense design prints fully");
        tt::checkTrue(mx <= 0.05, "a floating block does not print");
        tt::checkTrue(baseErr == 0, "the base layer prints as designed");
    }

    std::printf("2./3. Full chain with the filter (build +Z)\n");
    {
        const Problem p = smallProblem();
        OptSettings s; s.rmin = 0.8; s.solverRtol = 1e-7; s.overhangDir = 4;
        const double penal = 3.0, beta = 4.0;
        std::mt19937 rng(21);
        std::uniform_real_distribution<double> U(0.3, 0.9);
        std::vector<double> x(p.grid.numElems());
        for (auto& v : x) v = U(rng);
        const RefEval ref = evaluateRef(p, s, x, penal, beta, true);
        std::vector<size_t> design;
        double gmax = 0;
        for (size_t e = 0; e < x.size(); ++e) if (p.cls[e] == Design) { design.push_back(e); gmax = std::max(gmax, std::abs(ref.dc[e])); }
        std::shuffle(design.begin(), design.end(), rng);
        double err[5], best = 1e300;
        const double steps[5] = {1e-2, 1e-3, 1e-4, 1e-5, 1e-6};
        for (int k = 0; k < 5; ++k) {
            double worst = 0;
            for (int t = 0; t < 20; ++t) {
                const size_t e = design[t];
                std::vector<double> xp = x, xm = x;
                xp[e] += steps[k]; xm[e] -= steps[k];
                const double fd = (evaluateRef(p, s, xp, penal, beta, false).objective - evaluateRef(p, s, xm, penal, beta, false).objective) / (2 * steps[k]);
                worst = std::max(worst, std::abs(fd - ref.dc[e]) / std::max(std::abs(ref.dc[e]), 1e-3 * gmax));
            }
            err[k] = worst; best = std::min(best, worst);
        }
        std::printf("  FD errors by step: %.1e %.1e %.1e %.1e %.1e\n", err[0], err[1], err[2], err[3], err[4]);
        tt::checkBelow(best, 1e-5, "CPU: compliance gradient through the overhang filter vs FD");
        tt::checkTrue(err[0] / err[1] >= 30.0 || err[1] < 1e-6, "CPU: FD error falls >= 30x from h=1e-2 to 1e-3, or is < 1e-6 there");
        gpu::Pipeline pipe(p, s);
        pipe.setDesign(std::vector<gpu::real>(x.begin(), x.end()));
        const gpu::EvalResult r = pipe.evaluate(penal, beta, true);
        const std::vector<gpu::real> dc = pipe.dense(pipe.dc());
        double num = 0, den = 0;
        for (size_t e : design) { num += (dc[e] - ref.dc[e]) * (dc[e] - ref.dc[e]); den += ref.dc[e] * ref.dc[e]; }
        tt::checkRel(r.objective, ref.objective, 1e-4, "GPU objective vs CPU reference (overhang filter)");
        tt::checkRel(r.volume, ref.volume, 1e-5, "GPU volume vs CPU reference (overhang filter)");
        tt::checkBelow(std::sqrt(num / den), 1e-3, "GPU compliance gradient vs CPU reference, rel. L2 (overhang filter)");
    }

    std::printf("4. Robust formulation: GPU vs CPU reference at the eroded / dilated / nominal thresholds\n");
    {
        const Problem p = smallProblem();
        OptSettings s; s.rmin = 0.8; s.solverRtol = 1e-7; s.robust = true;
        const double penal = 3.0, beta = 8.0;
        std::mt19937 rng(31);
        std::uniform_real_distribution<double> U(0.2, 0.9);
        std::vector<double> x(p.grid.numElems());
        for (auto& v : x) v = U(rng);
        OptSettings se = s, sd = s, sn = s;
        se.robust = sd.robust = sn.robust = false;
        se.eta = 0.75; sd.eta = 0.25; sn.eta = 0.5;
        const RefEval re = evaluateRef(p, se, x, penal, beta, true), rd = evaluateRef(p, sd, x, penal, beta, true), rn = evaluateRef(p, sn, x, penal, beta, false);
        gpu::Pipeline pipe(p, s);
        pipe.setDesign(std::vector<gpu::real>(x.begin(), x.end()));
        const gpu::EvalResult r = pipe.evaluate(penal, beta, true);
        const std::vector<gpu::real> dc = pipe.dense(pipe.dc()), dv = pipe.dense(pipe.dv());
        double nc = 0, dcn = 0, nv = 0, dvn = 0;
        for (size_t e = 0; e < x.size(); ++e) {
            if (p.cls[e] != Design) continue;
            nc += (dc[e] - re.dc[e]) * (dc[e] - re.dc[e]); dcn += re.dc[e] * re.dc[e];
            nv += (dv[e] - rd.dv[e]) * (dv[e] - rd.dv[e]); dvn += rd.dv[e] * rd.dv[e];
        }
        std::printf("  compliance %.6g (eroded ref %.6g), volume %.6f (dilated ref %.6f), nominal %.6f (ref %.6f)\n", r.objective, re.objective, r.volume, rd.volume,
                    r.volumeNominal, rn.volume);
        tt::checkRel(r.objective, re.objective, 1e-4, "robust: compliance = eroded design's");
        tt::checkBelow(std::sqrt(nc / dcn), 1e-3, "robust: compliance gradient = eroded design's, rel. L2");
        tt::checkRel(r.volume, rd.volume, 1e-5, "robust: volume = dilated design's");
        tt::checkBelow(std::sqrt(nv / dvn), 1e-3, "robust: volume gradient = dilated design's, rel. L2");
        tt::checkRel(r.volumeNominal, rn.volume, 1e-5, "robust: nominal volume");
    }

    std::printf("5. Support-free printing end to end (example bracket)\n");
    for (int dir : {4, 5}) {
        for (bool on : {false, true}) {
            GenerateSetup s = exampleBracket();
            s.settings.maxIter = 150;
            if (on) s.settings.overhangDir = dir;
            const GenerateModel m = buildGenerated(s);
            gpu::Optimizer opt(m.problem, s.settings);
            gpu::IterInfo info;
            while (opt.step(info)) {}
            const std::vector<gpu::real> phys = opt.pipeline().physicalDensity();
            const gpu::EvalResult ev = opt.evaluateCurrent();
            size_t n = 0;
            const double sh = unsupportedShare(m.problem.grid, m.problem.cls, phys, dir, &n);
            std::printf("  build %s, filter %s: %zu iterations, compliance %.4g N mm, volume %.4f, unsupported %.2f %% of %zu solid design voxels\n",
                        dir == 4 ? "+Z" : "-Z", on ? "on " : "off", opt.history().size(), ev.objective, info.volume, 100 * sh, n);
            if (on) {
                char msg[96];
                std::snprintf(msg, sizeof msg, "build %s: unsupported share with the filter", dir == 4 ? "+Z" : "-Z");
                tt::checkBelow(sh, 0.01, msg);
                // ADDED (improvements.md #12): the post-run analysis of the final physical density must
                // reproduce the optimizer's compliance (it used to apply the overhang filter again).
                const gpu::Analysis an = gpu::analyzeDensity(m.problem, s.settings, std::vector<float>(phys.begin(), phys.end()), opt.penal());
                const double cw = an.objective;
                std::printf("    analysis of the field: weighted compliance %.4g N mm (optimizer %.4g)\n", cw, ev.objective);
                std::snprintf(msg, sizeof msg, "build %s: analysis of the printable field = optimizer compliance", dir == 4 ? "+Z" : "-Z");
                tt::checkRel(cw, ev.objective, 0.01, msg);
            }
        }
    }

    } // !only6
    std::printf("6. Minimum member size end to end (example bracket, 3 mm)\n");
    double openedOff = -1;
    for (bool on : {false, true}) {
        GenerateSetup s = exampleBracket();
        s.settings.maxIter = 200;
        s.settings.rmin = 3.0;
        if (only6 && argc > 2) s.settings.volfrac = std::atof(argv[2]); // experiments only
        s.settings.robust = on;
        const GenerateModel m = buildGenerated(s);
        gpu::Optimizer opt(m.problem, s.settings);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        // The nominal design = the filtered field thresholded at 0.5.
        const std::vector<gpu::real> filt = opt.pipeline().filteredDensity();
        double mn = 0;
        const double p1 = thinPercentile(m.problem.grid, m.problem.cls, filt, &mn);
        // Compliance of the nominal design (what is built), not of the eroded one the optimizer uses.
        OptSettings plain = s.settings;
        plain.robust = false;
        const std::vector<gpu::real> nomPhys = opt.pipeline().physicalDensity();
        const gpu::Analysis evn = gpu::analyzeDensity(m.problem, plain, std::vector<float>(nomPhys.begin(), nomPhys.end()), opt.penal());
        // Morphological opening with a ball of diameter 3 mm (radius 1.5 voxels): removes exactly the
        // parts of the nominal design thinner than 3 mm.
        const Grid& g = m.problem.grid;
        const auto& cls = m.problem.cls;
        auto solidAt = [&](const std::vector<uint8_t>& v, int i, int j, int k) {
            return i >= 0 && j >= 0 && k >= 0 && i < g.nx && j < g.ny && k < g.nz && v[g.elem(i, j, k)];
        };
        std::vector<uint8_t> sol(g.numElems(), 0), ero(g.numElems(), 0), op(g.numElems(), 0);
        for (size_t e = 0; e < sol.size(); ++e) sol[e] = cls[e] == Solid || (cls[e] == Design && filt[e] >= 0.5f);
        std::vector<std::array<int, 3>> ball;
        for (int dk = -1; dk <= 1; ++dk) for (int dj = -1; dj <= 1; ++dj) for (int di = -1; di <= 1; ++di)
            if (di * di + dj * dj + dk * dk <= 2) ball.push_back({di, dj, dk});
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            bool all = true;
            for (const auto& b : ball) all = all && solidAt(sol, i + b[0], j + b[1], k + b[2]);
            ero[g.elem(i, j, k)] = all;
        }
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            bool any = false;
            for (const auto& b : ball) any = any || solidAt(ero, i + b[0], j + b[1], k + b[2]);
            op[g.elem(i, j, k)] = any;
        }
        size_t nSol = 0, removed = 0, removedNear = 0, nNear = 0;
        auto nearBoundary = [&](size_t e) {
            const int i = int(e % g.nx), j = int((e / g.nx) % g.ny), k = int(e / (size_t(g.nx) * g.ny));
            for (int dk = -2; dk <= 2; ++dk) for (int dj = -2; dj <= 2; ++dj) for (int di = -2; di <= 2; ++di) {
                const int a = i + di, b = j + dj, c = k + dk;
                if (a < 0 || b < 0 || c < 0 || a >= g.nx || b >= g.ny || c >= g.nz || cls[g.elem(a, b, c)] != Design) return true;
            }
            return false;
        };
        for (size_t e = 0; e < sol.size(); ++e)
            if (cls[e] == Design && sol[e]) {
                ++nSol; removed += !op[e];
                if (nearBoundary(e)) { ++nNear; removedNear += !op[e]; }
            }
        std::printf("    (opening removes %zu of %zu solid design voxels: %zu of the %zu within 2 voxels of a feature, hole or the envelope, %zu of the %zu interior)\n",
                    removed, nSol, removedNear, nNear, removed - removedNear, nSol - nNear);
        const double opened = double(removed) / double(nSol);
        std::printf("  robust %s: %zu iterations, nominal volume %.4f, nominal compliance %.4g N mm; thickness 1st percentile %.2f mm (min %.2f); "
                    "thinner than 3 mm (opening): %.2f %% of the solid design volume\n",
                    on ? "on " : "off", opt.history().size(), info.volume, evn.objective, p1, mn, 100 * opened);
        // Report only (see the header): the minimum-size criteria were not met.
        if (on) std::printf("    report: thin share %.2f %% with the rule vs %.2f %% without (criterion not met; option is experimental)\n", 100 * opened, 100 * openedOff);
        else openedOff = opened;
    }
    return tt::finish("test_manufacturing");
}
