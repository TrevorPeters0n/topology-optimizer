// Free bodies (inertia relief, 3-2-1 hold, deflections relative to a reference feature):
// phase 3 of docs/GENERATE_PLAN.md, THEORY 17.7. Tolerances fixed before the first run.
//  1. Inertia relief on an asymmetric free beam (blocks 0..100 mm along x; 50 g at each end
//     block, 10 N up at x = 70; 1 g down): linear and angular acceleration equal the rigid-body
//     values a = F / M, alpha = I^-1 M_C (relative 1e-9), the total loads are balanced (force
//     <= 1e-9 sum|f|, moment <= 1e-9 sum|f| L), and the hold is exactly 6 fixed DOFs on 3 nodes
//     that block all 6 rigid motions (6x6 constraint matrix regular): with balanced loads a
//     statically determinate hold carries no force.
//  2. Free-free beam (10 x 10 mm, 20 voxels across, equal end masses, 10 N at mid-span, no
//     g-load): mid-span deflection relative to the ends vs Timoshenko for the equivalent simply
//     supported beam (span = distance between the end masses' centres):
//     F L^3 / (48 E I) + F L / (4 kappa G A), within 3 %.
//  3. The same free beam equals its half model: half the beam with a symmetry plane (u_x = 0)
//     and a determinate hold of the remaining rigid motions, loaded by the same nodal loads
//     (halved on the plane): compliance(full) = 2 x compliance(half) within 1e-4.
//  4. Deflections relative to the reference feature do not depend on where the part is held:
//     moving the 3-2-1 hold to other nodes changes the analysis' compliance and maximum
//     relative displacement by <= 1e-3 (relative).
//  5. Checks: a free case with masses is a tip (no error); without masses and unbalanced it is
//     an error; a self-balanced squeeze without masses builds; a single mass that must resist a
//     twist about itself gives the "cannot be balanced" error; the reference feature survives
//     the project file.
//     (First run: "free case with masses: no errors" failed because the test beam had zero
//     margins, so the full check correctly reported "no room to generate material" and "features
//     use 100 % of the envelope", unrelated to free bodies. The test setup now has 4 mm margins;
//     the criterion is unchanged.)
//  6. End to end on the GPU: a free symmetric part (two motor mounts with thrust and 30 g each,
//     a centre bolt pattern with a 150 g battery, 1 g down) optimizes to one connected piece
//     holding all features, volume fraction 0.2 +- 0.005, and the design is mirror-symmetric
//     about x = 0: mean |rho(x) - rho(-x)| over the envelope <= 0.05 (the hold is asymmetric
//     but carries no force).
#include "check.h"
#include "core/generate.h"
#include "core/project_io.h"
#include "core/rigid.h"
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
#include "gpu/solver.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace topopt;

static rigid::V3 nodePos(const Grid& g, size_t n) {
    const size_t sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
    return {g.origin[0] + double(n % sx) * g.h, g.origin[1] + double((n / sx) % sy) * g.h, g.origin[2] + double(n / (sx * sy)) * g.h};
}

// Beam of blocks along x (0..100 mm, 10 x 10): end blocks 0..4 and 96..100 with a mass each,
// a 4 mm block at `forceX` loaded by 10 N in +z.
static GenerateSetup freeBeam(double forceX, double h, double gz) {
    GenerateSetup s;
    s.material.E = 2000; s.material.nu = 0.3; s.material.name = "test";
    s.voxelSize = h;
    for (double& m : s.margin) m = 0;
    Feature b; b.kind = FeatureKind::Block; b.axis[0] = 1; b.axis[1] = 0; b.axis[2] = 0; b.sizeA = 10; b.sizeB = 10; b.keepClear = false;
    Feature left = b; left.name = "left"; left.height = 4; left.pos[0] = 2;
    Feature right = b; right.name = "right"; right.height = 4; right.pos[0] = 98;
    Feature load = b; load.name = "load"; load.height = 4; load.pos[0] = forceX;
    Feature beamL = b; beamL.name = "beam a"; beamL.height = forceX - 2 - 4; beamL.pos[0] = 4 + 0.5 * beamL.height;
    Feature beamR = b; beamR.name = "beam b"; beamR.height = 96 - forceX - 2; beamR.pos[0] = forceX + 2 + 0.5 * beamR.height;
    s.features = {left, right, load, beamL, beamR};
    FeatureLoad f; f.kind = FeatureLoad::Force; f.feature = 2; f.force[2] = 10;
    s.loads = {f};
    FeatureMass m1; m1.name = "m left"; m1.feature = 0; m1.grams = 50;
    FeatureMass m2 = m1; m2.name = "m right"; m2.feature = 1;
    s.masses = {m1, m2};
    s.caseGLoad = {{0.0, 0.0, gz}};
    s.referenceFeature = 2;
    return s;
}

struct Solved { std::vector<double> u, f; double compliance; };
static Solved solveSolid(const Problem& p, const std::vector<uint8_t>& active, const std::vector<uint8_t>& mask, const std::vector<double>& f) {
    const Grid& g = p.grid;
    gpu::SolverParams sp; sp.rtol = 1e-9; sp.maxIter = 5000;
    gpu::GpuSolver solver(g, p.material.nu, sp, &active);
    solver.setModulusH(std::vector<gpu::real>(g.numElems(), gpu::real(p.material.E * g.h)));
    solver.setDirichlet(mask);
    solver.setup();
    std::vector<double> u(g.numDofs(), 0.0);
    const auto st = solver.solve(f, u);
    double c = 0;
    for (size_t d = 0; d < f.size(); ++d) c += f[d] * u[d];
    std::printf("    PCG %d iterations, true relative residual %.1e, compliance %.9g N mm\n", st.iters, st.trueRelRes, c);
    return {u, f, c};
}

static std::vector<double> nodal(const Problem& p, int c) {
    std::vector<double> f(p.grid.numDofs(), 0.0);
    for (const auto& l : p.cases[c].load) f[l.first] += l.second;
    return f;
}

int main() {
    const double E = 2000, nu = 0.3, a = 10;
    std::printf("1. Inertia relief on an asymmetric free beam\n");
    {
        const GenerateSetup s = freeBeam(70, 1.0, -1.0);
        const GenerateModel m = buildGenerated(s);
        const FreeBodyCase& fb = m.freeBody[0];
        // Rigid-body values by hand: masses 50 g at x = 2 and 98 (C at x = 50), 10 N up at x = 70.
        const double M = 100, g0 = kStandardGravity;
        const double Fz = 10 - M * 1e-3 * g0;                  // N
        const double az = Fz / M * 1000 / g0;                  // g
        const double Iyy = 2 * 50 * 48.0 * 48.0;               // g mm^2
        const double My = -(70 - 50) * 10;                     // N mm (r x F, y component)
        const double alphaY = My / Iyy * 1e6;                  // rad/s^2
        std::printf("  free %d, mass %.6g g, centre (%.6g, %.3g, %.3g)\n", fb.free, fb.totalMass, fb.centre[0], fb.centre[1], fb.centre[2]);
        std::printf("  acceleration (%.3g, %.3g, %.9g) g, expected z %.9g; angular (%.3g, %.9g, %.3g) rad/s^2, expected y %.9g\n", fb.accel[0], fb.accel[1],
                    fb.accel[2], az, fb.angAccel[0], fb.angAccel[1], fb.angAccel[2], alphaY);
        tt::checkTrue(fb.free, "the case without supports is a free body");
        tt::checkRel(fb.accel[2], az, 1e-9, "linear acceleration vs F / M");
        tt::checkRel(fb.angAccel[1], alphaY, 1e-9, "angular acceleration vs I^-1 M_C");
        tt::checkBelow(std::abs(fb.accel[0]) + std::abs(fb.accel[1]) + std::abs(fb.angAccel[0]) + std::abs(fb.angAccel[2]), 1e-6, "other components");
        // Balance of the final nodal loads.
        rigid::V3 F{0, 0, 0}, Mo{0, 0, 0};
        double abs = 0;
        const Grid& g = m.problem.grid;
        const std::vector<double> f = nodal(m.problem, 0);
        for (size_t n = 0; n < g.numNodes(); ++n) {
            const rigid::V3 fn{f[3 * n], f[3 * n + 1], f[3 * n + 2]};
            const rigid::V3 r = nodePos(g, n), mo = rigid::cross(r, fn);
            for (int q = 0; q < 3; ++q) { F[q] += fn[q]; Mo[q] += mo[q]; }
            abs += rigid::norm(fn);
        }
        std::printf("  loads after inertia relief: net force %.2e N, net moment %.2e N mm (sum |f| = %.4g N)\n", rigid::norm(F), rigid::norm(Mo), abs);
        tt::checkBelow(rigid::norm(F) / abs, 1e-9, "net force / sum |f|");
        tt::checkBelow(rigid::norm(Mo) / (abs * 100), 1e-9, "net moment / (sum |f| x 100 mm)");
        // The hold: count the fixed DOFs, build the 6 x 6 rigid-motion constraint matrix.
        int nfix = 0, nnodes = 0;
        double C6[6][6];
        int row = 0;
        for (size_t n = 0; n < g.numNodes(); ++n) {
            const uint8_t b = m.problem.cases[0].fixed[n];
            if (!b) continue;
            ++nnodes;
            const rigid::V3 x = nodePos(g, n);
            for (int ax = 0; ax < 3; ++ax) {
                if (!((b >> ax) & 1)) continue;
                ++nfix;
                if (row < 6) {
                    rigid::V3 e{0, 0, 0}; e[ax] = 1;
                    const rigid::V3 xe = rigid::cross(x, e); // e . (t + w x x) = e.t + w.(x x e)
                    for (int q = 0; q < 3; ++q) { C6[row][q] = e[q]; C6[row][3 + q] = xe[q] / 100; }
                    ++row;
                }
            }
        }
        // Determinant by Gaussian elimination with partial pivoting.
        double det = nfix == 6 ? 1 : 0;
        if (nfix == 6)
            for (int k = 0; k < 6; ++k) {
                int piv = k;
                for (int r = k + 1; r < 6; ++r) if (std::abs(C6[r][k]) > std::abs(C6[piv][k])) piv = r;
                if (C6[piv][k] == 0) { det = 0; break; }
                if (piv != k) { for (int q = 0; q < 6; ++q) std::swap(C6[k][q], C6[piv][q]); det = -det; }
                det *= C6[k][k];
                for (int r = k + 1; r < 6; ++r) {
                    const double t = C6[r][k] / C6[k][k];
                    for (int q = k; q < 6; ++q) C6[r][q] -= t * C6[k][q];
                }
            }
        std::printf("  hold: %d fixed DOFs on %d nodes, |det| of the constraint matrix (lengths / 100 mm) %.3g\n", nfix, nnodes, std::abs(det));
        tt::checkTrue(nfix == 6 && nnodes == 3, "3-2-1 hold: 6 fixed DOFs on 3 nodes");
        tt::checkTrue(std::abs(det) > 1e-3, "the hold blocks all 6 rigid motions (regular constraint matrix)");
    }

    std::printf("2. Free-free beam vs Timoshenko\n");
    double fullCompliance = 0;
    GenerateModel beam;
    Solved full;
    {
        beam = buildGenerated(freeBeam(50, 0.5, 0.0));
        const Problem& p = beam.problem;
        const Grid& g = p.grid;
        std::vector<uint8_t> active(g.numElems());
        for (size_t e = 0; e < active.size(); ++e) active[e] = p.cls[e] == Solid;
        std::printf("  grid %d x %d x %d, h = %.3g mm\n", g.nx, g.ny, g.nz, g.h);
        full = solveSolid(p, active, p.cases[0].fixed, nodal(p, 0));
        fullCompliance = full.compliance;
        // Mean u_z over the nodes of each block (end blocks and the loaded middle block).
        auto meanW = [&](double x0, double x1) {
            double s = 0; int n = 0;
            for (size_t q = 0; q < g.numNodes(); ++q) {
                const rigid::V3 x = nodePos(g, q);
                if (x[0] < x0 - 1e-9 || x[0] > x1 + 1e-9 || std::abs(x[1]) > 5 + 1e-9 || std::abs(x[2]) > 5 + 1e-9) continue;
                s += full.u[3 * q + 2]; ++n;
            }
            return s / n;
        };
        const double d = meanW(48, 52) - 0.5 * (meanW(0, 4) + meanW(96, 100));
        const double L = 96, I = a * a * a * a / 12, G = E / (2 * (1 + nu)), kappa = 10 * (1 + nu) / (12 + 11 * nu), F = 10;
        const double ref = F * L * L * L / (48 * E * I) + F * L / (4 * kappa * G * a * a);
        std::printf("  mid-span deflection relative to the ends %.6e mm, Timoshenko %.6e mm (%+.2f %%)\n", d, ref, 100 * (d / ref - 1));
        tt::checkRel(d, ref, 0.03, "free-free deflection vs simply supported Timoshenko beam");
    }

    std::printf("3. Free beam vs half model with a symmetry plane\n");
    {
        const Problem& p = beam.problem;
        const Grid& g = p.grid;
        const int ip = int(std::lround((50 - g.origin[0]) / g.h));
        std::vector<uint8_t> active(g.numElems(), 0);
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < ip; ++i)
            active[g.elem(i, j, k)] = p.cls[g.elem(i, j, k)] == Solid;
        std::vector<uint8_t> mask(g.numNodes(), 0);
        std::vector<double> f = nodal(p, 0);
        for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= g.ny; ++j) for (int i = 0; i <= g.nx; ++i) {
            const size_t n = g.node(i, j, k);
            if (i > ip) for (int q = 0; q < 3; ++q) f[3 * n + q] = 0;
            else if (i == ip) { for (int q = 0; q < 3; ++q) f[3 * n + q] *= 0.5; mask[n] |= FixX; }
        }
        const int j0 = int(std::lround((-5 - g.origin[1]) / g.h)), j1 = int(std::lround((5 - g.origin[1]) / g.h));
        const int k0 = int(std::lround((-5 - g.origin[2]) / g.h));
        mask[g.node(ip, j0, k0)] |= FixY | FixZ;
        mask[g.node(ip, j1, k0)] |= FixZ;
        const Solved half = solveSolid(p, active, mask, f);
        std::printf("  full %.9g N mm, 2 x half %.9g N mm\n", fullCompliance, 2 * half.compliance);
        tt::checkRel(fullCompliance, 2 * half.compliance, 1e-4, "compliance of the free body vs twice the half model");
    }

    std::printf("4. Relative deflections do not depend on the hold\n");
    {
        GenerateSetup s = freeBeam(70, 1.0, -1.0);
        const GenerateModel m = buildGenerated(s);
        Problem p = m.problem;
        OptSettings o;
        const std::vector<float> rho(p.grid.numElems(), 1.0f);
        const gpu::Analysis a1 = gpu::analyzeDensity(p, o, rho, 3.0);
        // Another determinate hold: on the right end block, the loaded block and the left end.
        const Grid& g = p.grid;
        auto nodeAt = [&](double x, double y, double z) {
            return g.node(int(std::lround((x - g.origin[0]) / g.h)), int(std::lround((y - g.origin[1]) / g.h)), int(std::lround((z - g.origin[2]) / g.h)));
        };
        Problem p2 = p;
        std::fill(p2.cases[0].fixed.begin(), p2.cases[0].fixed.end(), 0);
        p2.cases[0].fixed[nodeAt(100, -5, -5)] = FixAll;
        p2.cases[0].fixed[nodeAt(0, -5, 5)] = FixY | FixZ;
        p2.cases[0].fixed[nodeAt(70, 5, -5)] = FixX;
        const gpu::Analysis a2 = gpu::analyzeDensity(p2, o, rho, 3.0);
        Problem p3 = p2;
        p3.cases[0].relativeTo.clear();
        const gpu::Analysis a3 = gpu::analyzeDensity(p3, o, rho, 3.0);
        std::printf("  hold 1: compliance %.9g N mm, max relative displacement %.6g mm\n", a1.cases[0].compliance, a1.cases[0].maxDisp);
        std::printf("  hold 2: compliance %.9g N mm, max relative displacement %.6g mm (absolute in that hold: %.6g mm)\n", a2.cases[0].compliance,
                    a2.cases[0].maxDisp, a3.cases[0].maxDisp);
        tt::checkRel(a2.cases[0].compliance, a1.cases[0].compliance, 1e-3, "compliance, hold 2 vs hold 1");
        tt::checkRel(a2.cases[0].maxDisp, a1.cases[0].maxDisp, 1e-3, "max displacement relative to the reference, hold 2 vs hold 1");
    }

    std::printf("5. Checks and project file\n");
    {
        auto has = [](const std::vector<Issue>& v, const char* t, Issue::Level lv) {
            for (const auto& i : v) if (i.level == lv && i.title.find(t) != std::string::npos) return true;
            return false;
        };
        auto errors = [](const std::vector<Issue>& v) { int n = 0; for (const auto& i : v) n += i.level == Issue::Error; return n; };
        GenerateSetup s = freeBeam(70, 1.0, -1.0);
        for (double& mg : s.margin) mg = 4; // room to generate material (see the header, part 5)
        const auto q = checkGenerate(s), fl = checkGenerateFull(s);
        for (const auto& i : q) std::printf("    quick: %s\n", i.title.c_str());
        for (const auto& i : fl) std::printf("    full: %s\n", i.title.c_str());
        tt::checkTrue(errors(q) == 0 && errors(fl) == 0 && has(q, "free body", Issue::Tip), "free case with masses: a tip, no errors");
        GenerateSetup nm = s;
        nm.masses.clear();
        tt::checkTrue(has(checkGenerate(nm), "Nothing holds", Issue::Error), "free case without masses, unbalanced: 'Nothing holds'");
        GenerateSetup sq = nm;
        FeatureLoad push; push.kind = FeatureLoad::Force; push.feature = 0; push.force[0] = 50;
        FeatureLoad pull = push; pull.feature = 1; pull.force[0] = -50;
        sq.loads = {push, pull};
        bool built = true;
        try { buildGenerated(sq); } catch (const std::exception& e) { built = false; std::printf("    %s\n", e.what()); }
        tt::checkTrue(built && !has(checkGenerate(sq), "Nothing holds", Issue::Error), "self-balanced squeeze without masses builds");
        GenerateSetup one = s;
        one.masses.resize(1); // one mass on the left end: a lateral force elsewhere twists the beam about it
        one.loads[0].force[1] = 5;
        const auto f1 = checkGenerateFull(one);
        for (const auto& i : f1) std::printf("    one mass: %s\n", i.title.c_str());
        tt::checkTrue(has(f1, "cannot be balanced", Issue::Error), "a single mass cannot balance a twist about itself");
        saveGenerate("test_generate_free.json", s);
        const GenerateSetup r = loadGenerate("test_generate_free.json");
        std::remove("test_generate_free.json");
        tt::checkTrue(r.referenceFeature == 2, "reference feature survives the project file");
    }

    std::printf("6. End to end: a free symmetric part\n");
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
        const auto issues = checkGenerateFull(s);
        for (const auto& i : issues) std::printf("    check: %s\n", i.title.c_str());
        const GenerateModel m = buildGenerated(s);
        const FreeBodyCase& fb = m.freeBody[0];
        std::printf("  free body: %.4g g, acceleration (%.3g, %.3g, %.4g) g, angular (%.2g, %.2g, %.2g) rad/s^2, reference '%s'\n", fb.totalMass,
                    fb.accel[0], fb.accel[1], fb.accel[2], fb.angAccel[0], fb.angAccel[1], fb.angAccel[2], s.features[fb.reference].name.c_str());
        const Problem& p = m.problem;
        gpu::Optimizer opt(p, s.settings);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        opt.evaluateCurrent();
        const std::vector<gpu::real> phys = opt.pipeline().physicalDensity();
        const Grid& g = p.grid;
        size_t nIn = 0;
        double vol = 0;
        for (size_t e = 0; e < phys.size(); ++e) if (p.cls[e] != Outside) { ++nIn; vol += phys[e]; }
        vol /= double(nIn);
        // Connectivity of material (rho >= 0.5) and whether it holds all features.
        std::vector<int> comp(phys.size(), -1);
        int ncomp = 0;
        std::vector<int> featComp(s.features.size(), -1);
        for (size_t e0 = 0; e0 < phys.size(); ++e0) {
            if (comp[e0] >= 0 || p.cls[e0] == Outside || phys[e0] < 0.5) continue;
            std::vector<size_t> stack{e0};
            comp[e0] = ncomp;
            while (!stack.empty()) {
                const size_t e = stack.back(); stack.pop_back();
                const int i = int(e % g.nx), j = int((e / g.nx) % g.ny), k = int(e / (size_t(g.nx) * g.ny));
                const int nb[6][3] = {{i - 1, j, k}, {i + 1, j, k}, {i, j - 1, k}, {i, j + 1, k}, {i, j, k - 1}, {i, j, k + 1}};
                for (const auto& q : nb) {
                    if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= g.nx || q[1] >= g.ny || q[2] >= g.nz) continue;
                    const size_t f = g.elem(q[0], q[1], q[2]);
                    if (comp[f] >= 0 || p.cls[f] == Outside || phys[f] < 0.5) continue;
                    comp[f] = ncomp; stack.push_back(f);
                }
            }
            ++ncomp;
        }
        bool allIn = true;
        int c0 = -1;
        for (size_t e = 0; e < phys.size(); ++e)
            if (m.featureOf[e] >= 0) { if (c0 < 0) c0 = comp[e]; allIn = allIn && comp[e] == c0; }
        double asym = 0;
        size_t na = 0;
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            const size_t e = g.elem(i, j, k), em = g.elem(g.nx - 1 - i, j, k);
            if (p.cls[e] == Outside && p.cls[em] == Outside) continue;
            asym += std::abs(double(phys[e]) - double(phys[em])); ++na;
        }
        asym /= double(na);
        std::printf("  %zu iterations (%s), compliance %.5g N mm, volume fraction %.4f, pieces %d, mirror asymmetry %.4f\n", opt.history().size(),
                    info.stopReason.c_str(), info.objective, vol, ncomp, asym);
        tt::checkTrue(ncomp == 1 && allIn, "one connected piece holding all features");
        tt::checkBelow(std::abs(vol - 0.2), 0.005, "|volume fraction - 0.2|");
        tt::checkBelow(asym, 0.05, "mean |rho(x) - rho(-x)| (design symmetric despite the asymmetric hold)");
    }
    return tt::finish("test_generate_free");
}
