// Shape rules (symmetry, flat plate): phase 5 of docs/GENERATE_PLAN.md, THEORY 17.10.
// Tolerances fixed before the first run.
//  1. Groups. On symmetric setups: mirror X pairs every Design voxel with its mirror image
//     (i <-> nx-1-i) when that is Design, groups have at most 2 voxels; mirror X + Y: at most 4,
//     closed under both mirrors; 4-fold about Z on a square quad envelope: at most 4, closed under
//     the 90-degree rotation; flat plate along Z: every group is exactly the Design voxels of
//     one (i, j) column.
//     (First run: part 4 found columns split by a feature's boss into two groups, above and
//     below it, which could then differ: not an extrusion. The rule now joins the whole column
//     across features; part 1's column check was tightened to match. Criteria unchanged.)
//  2. Gradient through the mapping (CPU double reference): perturbing all voxels of a group by
//     +-h changes the objective by sum over the group of the element gradients: central FD vs
//     that sum within 1e-5 (best of h = 1e-3, 1e-4), 15 groups of a y-mirror grouping.
//  3. Mirror rule end to end (the free symmetric part of test_generate_free, mirror X): design
//     variables exactly symmetric (max |x_e - x_mirror| <= 1e-6), physical density <= 1e-5;
//     compliance within 3 % of the same problem without the rule.
//  4. Flat plate end to end (same part, flat along Z): design variables column-constant
//     (<= 1e-6); the exported part is an extrusion: over Design columns away from the features,
//     the fraction of each voxel inside the export differs between the second and the
//     second-to-last layer by <= 0.02 on average. Compliance is reported (one outline through the
//     thickness is less freedom, so it cannot be much lower: >= 0.99 x without the rule).
//  5. Checks and file: asymmetric features under a mirror rule -> warning; 4-fold on a
//     non-square envelope -> warning; rules survive the project file.
#include "check.h"
#include "core/chain_ref.h"
#include "core/generate.h"
#include "core/mesh_query.h"
#include "core/project_io.h"
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>

using namespace topopt;

static GenerateSetup twoMotorPart() {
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
    return s;
}

static GenerateSetup quad() {
    GenerateSetup s = twoMotorPart();
    Feature m = s.features[0];
    s.features.clear();
    const double P[4][2] = {{-40, 40}, {40, 40}, {40, -40}, {-40, -40}};
    for (int q = 0; q < 4; ++q) { m.pos[0] = P[q][0]; m.pos[1] = P[q][1]; m.name = "motor " + std::to_string(q); s.features.push_back(m); }
    Feature st = twoMotorPart().features[2];
    s.features.push_back(st);
    for (int a = 0; a < 4; ++a) s.margin[a] = 4;
    s.loads.clear();
    s.masses.clear();
    for (int q = 0; q < 4; ++q) {
        FeatureLoad t; t.kind = FeatureLoad::Force; t.feature = q; t.force[2] = 5;
        s.loads.push_back(t);
        FeatureMass mm; mm.name = "motor"; mm.feature = q; mm.grams = 30;
        s.masses.push_back(mm);
    }
    FeatureMass bat; bat.name = "battery"; bat.feature = 4; bat.grams = 150;
    s.masses.push_back(bat);
    return s;
}

struct Run { std::vector<gpu::real> x, phys; double compliance; size_t iters; std::string stop; GenerateModel m; };
static Run optimize(const GenerateSetup& s) {
    Run r;
    r.m = buildGenerated(s);
    gpu::Optimizer opt(r.m.problem, s.settings);
    gpu::IterInfo info;
    while (opt.step(info)) {}
    const gpu::EvalResult ev = opt.evaluateCurrent();
    r.x = opt.pipeline().design();
    r.phys = opt.pipeline().physicalDensity();
    r.compliance = ev.compliance[0];
    r.iters = opt.history().size();
    r.stop = info.stopReason;
    return r;
}

int main() {
    std::printf("1. Groups\n");
    {
        auto check = [&](const GenerateSetup& s, const char* what, int maxSize, auto&& images) {
            const GenerateModel m = buildGenerated(s);
            const Grid& g = m.problem.grid;
            const auto& grp = m.problem.designGroup;
            std::map<int32_t, int> size;
            for (int32_t v : grp) if (v >= 0) ++size[v];
            int biggest = 0;
            for (const auto& [k, n] : size) biggest = std::max(biggest, n);
            size_t bad = 0, checked = 0;
            for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                if (grp[e] < 0) continue;
                for (const auto& [ii, jj, kk] : images(g, i, j, k)) {
                    if (ii < 0 || jj < 0 || kk < 0 || ii >= g.nx || jj >= g.ny || kk >= g.nz) continue;
                    const size_t f = g.elem(ii, jj, kk);
                    if (m.problem.cls[f] != Design) continue;
                    ++checked;
                    bad += grp[f] != grp[e];
                }
            }
            std::printf("  %-22s %zu groups, largest %d voxels, %zu image pairs checked, %zu not grouped\n", what, size.size(), biggest, checked, bad);
            char msg[128];
            std::snprintf(msg, sizeof msg, "%s: images share the group, groups <= %d voxels", what, maxSize);
            tt::checkTrue(bad == 0 && checked > 0 && (maxSize <= 0 || biggest <= maxSize), msg);
            return m;
        };
        using T = std::vector<std::array<int, 3>>;
        GenerateSetup a = twoMotorPart(); a.rules.mirror[0] = true;
        check(a, "mirror X", 2, [](const Grid& g, int i, int j, int k) { return T{{g.nx - 1 - i, j, k}}; });
        GenerateSetup b = twoMotorPart(); b.rules.mirror[0] = b.rules.mirror[1] = true;
        check(b, "mirror X + Y", 4, [](const Grid& g, int i, int j, int k) { return T{{g.nx - 1 - i, j, k}, {i, g.ny - 1 - j, k}}; });
        GenerateSetup c = quad(); c.rules.fold = 4; c.rules.foldAxis = 2;
        {
            const GenerateModel mq = buildGenerated(c);
            std::printf("  quad grid %d x %d x %d\n", mq.problem.grid.nx, mq.problem.grid.ny, mq.problem.grid.nz);
        }
        // 90 degrees about the envelope centre (on voxel faces): (i, j) -> (ny-1-j + off, i - off) with a square envelope in a square grid.
        check(c, "4-fold about Z", 4, [](const Grid& g, int i, int j, int k) {
            const int cx = g.nx, cy = g.ny; // 2 x centre index (grid centred on the envelope)
            return T{{(cx - cy) / 2 + (g.ny - 1 - j), (cy - cx) / 2 + i, k}};
        });
        GenerateSetup d = twoMotorPart(); d.rules.flat = true; d.rules.flatAxis = 2;
        const GenerateModel md = check(d, "flat plate along Z", 0, [](const Grid& g, int i, int j, int k) { return T{{i, j, k + 1}, {i, j, k - 1}}; });
        // every group is exactly one column's Design voxels (also across a feature that interrupts the column)
        size_t multi = 0;
        {
            const Grid& g = md.problem.grid;
            for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
                int32_t gid = -2;
                for (int k = 0; k < g.nz; ++k) {
                    const size_t e = g.elem(i, j, k);
                    if (md.problem.cls[e] != Design) continue;
                    if (gid != -2 && md.problem.designGroup[e] != gid) ++multi;
                    gid = md.problem.designGroup[e];
                }
            }
            std::map<int32_t, std::pair<int, int>> col; // group -> (i, j)
            for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
                const int32_t v = md.problem.designGroup[g.elem(i, j, k)];
                if (v < 0) continue;
                auto it = col.find(v);
                if (it == col.end()) col[v] = {i, j};
                else if (it->second != std::make_pair(i, j)) ++multi;
            }
        }
        tt::checkTrue(multi == 0, "flat plate: a group never spans two columns, and a column's adjacent Design voxels share one");
    }

    std::printf("2. Gradient through the mapping (CPU reference)\n");
    {
        Problem p;
        p.grid.nx = 10; p.grid.ny = 8; p.grid.nz = 6; p.grid.h = 0.5;
        p.material = Material{"test", 2000.0, 0.3, 0.0};
        const Grid& g = p.grid;
        p.cls.assign(g.numElems(), Design);
        LoadCase lc; lc.name = "A"; lc.fixed.assign(g.numNodes(), 0);
        for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= g.ny; ++j) lc.fixed[g.node(0, j, k)] = FixAll;
        for (int j = 0; j <= g.ny; ++j) lc.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 0) + 2), -1.0);
        p.cases = {lc};
        p.designGroup.assign(g.numElems(), -1);
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i)
            p.designGroup[g.elem(i, j, k)] = int32_t(g.elem(i, std::min(j, g.ny - 1 - j), k));
        OptSettings s; s.rmin = 1.0; s.solverRtol = 1e-7;
        std::mt19937 rng(5);
        std::uniform_real_distribution<double> U(0.2, 0.9);
        std::vector<double> x(g.numElems());
        for (size_t e = 0; e < x.size(); ++e) x[e] = U(rng);
        for (size_t e = 0; e < x.size(); ++e) x[e] = x[size_t(p.designGroup[e])]; // a design that obeys the grouping
        const RefEval ref = evaluateRef(p, s, x, 3.0, 4.0, true);
        double gmax = 0;
        for (double v : ref.dc) gmax = std::max(gmax, std::abs(v));
        double worst = 0;
        for (int t = 0; t < 15; ++t) {
            const int32_t gid = int32_t(g.elem(int(rng() % g.nx), int(rng() % (g.ny / 2)), int(rng() % g.nz)));
            double sum = 0;
            for (size_t e = 0; e < x.size(); ++e) if (p.designGroup[e] == gid) sum += ref.dc[e];
            double best = 1e300;
            for (double h : {1e-3, 1e-4}) {
                std::vector<double> xp = x, xm = x;
                for (size_t e = 0; e < x.size(); ++e) if (p.designGroup[e] == gid) { xp[e] += h; xm[e] -= h; }
                const double fd = (evaluateRef(p, s, xp, 3.0, 4.0, false).objective - evaluateRef(p, s, xm, 3.0, 4.0, false).objective) / (2 * h);
                best = std::min(best, std::abs(fd - sum) / std::max(std::abs(sum), 1e-3 * gmax));
            }
            worst = std::max(worst, best);
        }
        tt::checkBelow(worst, 1e-5, "d objective / d group variable: FD vs sum of element gradients");
    }

    std::printf("3. Mirror rule end to end\n");
    GenerateSetup base = twoMotorPart();
    const Run plain = optimize(base);
    std::printf("  without rule: %zu iterations (%s), compliance %.6g N mm\n", plain.iters, plain.stop.c_str(), plain.compliance);
    {
        GenerateSetup s = base;
        s.rules.mirror[0] = true;
        const Run r = optimize(s);
        const Grid& g = r.m.problem.grid;
        double dx = 0, dp = 0;
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            const size_t e = g.elem(i, j, k), f = g.elem(g.nx - 1 - i, j, k);
            if (r.m.problem.cls[e] != Design || r.m.problem.cls[f] != Design) continue;
            dx = std::max(dx, double(std::abs(r.x[e] - r.x[f])));
            dp = std::max(dp, double(std::abs(r.phys[e] - r.phys[f])));
        }
        std::printf("  mirror X: %zu iterations (%s), compliance %.6g N mm (%+.2f %% vs without), max asymmetry x %.2e, physical %.2e\n", r.iters, r.stop.c_str(),
                    r.compliance, 100 * (r.compliance / plain.compliance - 1), dx, dp);
        tt::checkBelow(dx, 1e-6, "design variables exactly mirror-symmetric");
        tt::checkBelow(dp, 1e-5, "physical density mirror-symmetric");
        tt::checkRel(r.compliance, plain.compliance, 0.03, "compliance with the rule vs without (symmetric problem)");
    }

    std::printf("4. Flat plate end to end\n");
    {
        GenerateSetup s = base;
        s.rules.flat = true;
        const Run r = optimize(s);
        const Grid& g = r.m.problem.grid;
        const auto& cls = r.m.problem.cls;
        double dx = 0;
        for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            double lo = 1e9, hi = -1e9;
            for (int k = 0; k < g.nz; ++k) {
                const size_t e = g.elem(i, j, k);
                if (cls[e] != Design) continue;
                lo = std::min(lo, double(r.x[e])); hi = std::max(hi, double(r.x[e]));
            }
            if (hi >= lo) dx = std::max(dx, hi - lo);
        }
        // Export and compare layers.
        GenerateModel m = buildGenerated(s);
        gpu::Optimizer opt(m.problem, s.settings);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        const std::vector<gpu::real> filt = opt.pipeline().filteredDensity();
        const TriMesh surf = generatedSurface(s, g, std::vector<float>(filt.begin(), filt.end()), 0.5f, s.exportUpsample, s.smoothIters);
        const std::vector<float> fill = voxelFill(surf, g);
        // Envelope layers along Z.
        double lo[3], hi[3];
        envelopeBox(s, lo, hi);
        const int k0 = int(std::lround((lo[2] - g.origin[2]) / g.h)), k1 = int(std::lround((hi[2] - g.origin[2]) / g.h)) - 1;
        double diff = 0;
        size_t n = 0;
        for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            bool clean = true;
            for (int k = k0; k <= k1 && clean; ++k) clean = cls[g.elem(i, j, k)] == Design;
            if (!clean) continue; // columns through a feature or a hole
            diff += std::abs(fill[g.elem(i, j, k0 + 1)] - fill[g.elem(i, j, k1 - 1)]);
            ++n;
        }
        diff /= double(n);
        std::printf("  flat Z: %zu iterations (%s), compliance %.6g N mm (%+.2f %% vs without), column spread of x %.2e; export layer difference %.4f over %zu columns\n",
                    r.iters, r.stop.c_str(), r.compliance, 100 * (r.compliance / plain.compliance - 1), dx, diff, n);
        tt::checkBelow(dx, 1e-6, "design variables constant along each column");
        tt::checkBelow(diff, 0.02, "export is an extrusion (mean |fill difference| between layers)");
        tt::checkTrue(r.compliance >= 0.99 * plain.compliance, "flat plate is not much stiffer than the free 3D design");
    }

    std::printf("5. Checks and project file\n");
    {
        auto has = [](const std::vector<Issue>& v, const char* t, Issue::Level lv) {
            for (const auto& i : v) if (i.level == lv && i.title.find(t) != std::string::npos) return true;
            return false;
        };
        GenerateSetup a = twoMotorPart();
        a.rules.mirror[0] = true;
        tt::checkTrue(!has(checkGenerateFull(a), "not mirror-symmetric", Issue::Warning), "symmetric features: no warning");
        a.features[1].pos[0] = 30;
        a.features[1].pos[1] = 3;
        const auto f = checkGenerateFull(a);
        for (const auto& i : f) std::printf("    %s\n", i.title.c_str());
        tt::checkTrue(has(f, "not mirror-symmetric", Issue::Warning), "a moved feature breaks the mirror rule -> warning");
        GenerateSetup b = twoMotorPart();
        b.rules.fold = 4;
        tt::checkTrue(has(checkGenerateFull(b), "not square", Issue::Warning), "4-fold on a non-square envelope -> warning");
        GenerateSetup c = quad();
        c.rules.mirror[1] = true; c.rules.fold = 4; c.rules.flat = true; c.rules.flatAxis = 2; c.rules.autoCentre = false; c.rules.centre[0] = 1.5;
        saveGenerate("test_shape_rules.json", c);
        const GenerateSetup r = loadGenerate("test_shape_rules.json");
        std::remove("test_shape_rules.json");
        tt::checkTrue(r.rules.mirror[1] && !r.rules.mirror[0] && r.rules.fold == 4 && r.rules.flat && r.rules.flatAxis == 2 && !r.rules.autoCentre && r.rules.centre[0] == 1.5,
                      "shape rules survive the project file");
    }
    return tt::finish("test_shape_rules");
}
