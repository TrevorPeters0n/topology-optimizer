// Torques and masses under g-loads on generated parts (src/core/generate.cpp), phase 2 of
// docs/GENERATE_PLAN.md, THEORY 17.6. Tolerances fixed before the first run.
//  1. distributeLoad on scattered points: the nodal forces have exactly the requested resultant
//     force and moment (about the requested point): |error| <= 1e-9 of |F| (N) and of
//     |M| + |F| * size (N mm). Collinear points with a moment are refused.
//  2. Torque on a feature (the example bracket's load hole): net force 0 (<= 1e-9 * |T| / size)
//     and moment = T (relative 1e-9), about the origin and about any other point.
//  3. Mass with a g-load on a feature, offset from it: net force = m * 9.80665 * g-load
//     (relative 1e-9) and the moment about the mass centre is 0 (<= 1e-9 * |F| * size);
//     two load cases with different g-loads scale independently.
//  4. Pure bending of a cantilever by an end torque about y: square 10 x 10 mm beam, 80 mm long,
//     12 voxels across, clamped through a root block, torque on a tip block; E = 2000 MPa,
//     nu = 0.3. The rotation of cross-sections between x = 20 and x = 60 mm (fitted to the
//     axial displacement) vs beam theory M * 40 / (E I): within 2 % (hex8 elements at 12 per
//     thickness; constant moment, so no shear correction applies).
//  5. Torsion of the same beam by an end torque about x: twist between the same sections vs
//     Saint-Venant T * 40 / (G * beta * a^4), beta from the series for a square: within 3 %
//     (the voxel model of warping; root clamp restrains warping, sections are 2 widths away).
//  6. Project file keeps torques, masses and g-loads; checks: a load case loaded only by a mass
//     passes the "no load" check, a zero g-load or a mass of 0 g is reported. Added after the
//     motor-arm sample showed a false warning: a keep-out in the empty centre of a bolt pattern
//     is not reported (the check used to test the feature's centre point), one over its bosses is.
#include "check.h"
#include "core/generate.h"
#include "gpu/solver.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

using namespace topopt;
static const double kPi = 3.14159265358979323846;

static void cross3(const double a[3], const double b[3], double o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
static double norm3(const double a[3]) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

// Resultant force and moment about `about` of a load case's nodal loads.
static void resultant(const Grid& g, const LoadCase& lc, const double about[3], double F[3], double M[3]) {
    for (int a = 0; a < 3; ++a) F[a] = M[a] = 0;
    for (const auto& l : lc.load) {
        const size_t n = l.first / 3;
        const int a = int(l.first % 3);
        const size_t sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
        const double x[3] = {g.origin[0] + double(n % sx) * g.h - about[0], g.origin[1] + double((n / sx) % sy) * g.h - about[1],
                             g.origin[2] + double(n / (sx * sy)) * g.h - about[2]};
        double f[3] = {0, 0, 0};
        f[a] = l.second;
        double m[3];
        cross3(x, f, m);
        F[a] += l.second;
        for (int b = 0; b < 3; ++b) M[b] += m[b];
    }
}

static GenerateSetup supportsOnly() {
    GenerateSetup s = exampleBracket();
    std::vector<FeatureLoad> keep;
    for (const FeatureLoad& l : s.loads) if (l.kind == FeatureLoad::Support) keep.push_back(l);
    s.loads = keep;
    return s;
}

// The beam of parts 4 and 5: root block (clamped), beam, tip block (torque), all keep-solid.
static GenerateSetup beam(const double T[3]) {
    GenerateSetup s;
    s.material.E = 2000; s.material.nu = 0.3; s.material.name = "test";
    s.voxelSize = 10.0 / 12;
    for (double& m : s.margin) m = 0;
    Feature b; b.kind = FeatureKind::Block; b.axis[0] = 1; b.axis[1] = 0; b.axis[2] = 0; b.sizeA = 10; b.sizeB = 10; b.keepClear = false;
    Feature root = b; root.name = "root"; root.height = 5; root.pos[0] = -2.5;
    Feature mid = b; mid.name = "beam"; mid.height = 80; mid.pos[0] = 40;
    Feature tip = b; tip.name = "tip"; tip.height = 5; tip.pos[0] = 82.5;
    s.features = {root, mid, tip};
    FeatureLoad sup; sup.kind = FeatureLoad::Support; sup.feature = 0;
    FeatureLoad tq; tq.kind = FeatureLoad::Torque; tq.feature = 2;
    for (int a = 0; a < 3; ++a) tq.torque[a] = T[a];
    s.loads = {sup, tq};
    return s;
}

// Solves the beam; returns the displacement (grid nodes x 3).
static std::vector<double> solveBeam(const GenerateModel& m) {
    const Problem& p = m.problem;
    const Grid& g = p.grid;
    std::vector<uint8_t> active(g.numElems());
    size_t design = 0;
    for (size_t e = 0; e < active.size(); ++e) { active[e] = p.cls[e] == Solid; design += p.cls[e] == Design; }
    std::printf("  grid %d x %d x %d, h = %.4f mm, solid voxels %zu, design voxels %zu\n", g.nx, g.ny, g.nz, g.h,
                size_t(std::count(active.begin(), active.end(), 1)), design);
    gpu::SolverParams sp; sp.rtol = 1e-9; sp.maxIter = 3000;
    gpu::GpuSolver solver(g, p.material.nu, sp, &active);
    solver.setModulusH(std::vector<gpu::real>(g.numElems(), gpu::real(p.material.E * g.h)));
    solver.setDirichlet(p.cases[0].fixed);
    solver.setup();
    std::vector<double> f(g.numDofs(), 0.0), u(g.numDofs(), 0.0);
    for (const auto& l : p.cases[0].load) f[l.first] += l.second;
    const auto st = solver.solve(f, u);
    std::printf("  PCG %d iterations, true relative residual %.1e\n", st.iters, st.trueRelRes);
    return u;
}

// Rotation of the cross-section at x = xs: about y from the axial displacement (u_x = theta z),
// or about x from the in-plane displacement (least squares, section centre on the beam axis).
static double sectionRotation(const Grid& g, const std::vector<double>& u, double xs, int axis) {
    const int i = int(std::lround((xs - g.origin[0]) / g.h));
    double num = 0, den = 0;
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j) {
            const double y = g.origin[1] + j * g.h, z = g.origin[2] + k * g.h;
            if (std::abs(y) > 5 + 1e-9 || std::abs(z) > 5 + 1e-9) continue;
            const size_t n = g.node(i, j, k);
            if (axis == 1) { num += z * u[3 * n + 0]; den += z * z; }
            else { num += y * u[3 * n + 2] - z * u[3 * n + 1]; den += y * y + z * z; }
        }
    return num / den;
}

int main() {
    std::printf("1. distributeLoad: exact resultants\n");
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> U(-10, 10);
        std::vector<std::array<double, 3>> pts(57);
        for (auto& p : pts) p = {U(rng), U(rng), 0.3 * U(rng)};
        const double F[3] = {12, -7, 30}, M[3] = {-150, 400, 75}, about[3] = {3, -20, 8};
        std::vector<std::array<double, 3>> nf;
        distributeLoad(pts, F, M, about, nf);
        double Fs[3] = {0, 0, 0}, Ms[3] = {0, 0, 0};
        for (size_t k = 0; k < pts.size(); ++k) {
            const double r[3] = {pts[k][0] - about[0], pts[k][1] - about[1], pts[k][2] - about[2]};
            double m[3];
            cross3(r, nf[k].data(), m);
            for (int a = 0; a < 3; ++a) { Fs[a] += nf[k][a]; Ms[a] += m[a]; }
        }
        const double dF[3] = {Fs[0] - F[0], Fs[1] - F[1], Fs[2] - F[2]}, dM[3] = {Ms[0] - M[0], Ms[1] - M[1], Ms[2] - M[2]};
        std::printf("  force error %.2e N, moment error %.2e N mm\n", norm3(dF), norm3(dM));
        tt::checkBelow(norm3(dF) / norm3(F), 1e-9, "force error / |F|");
        tt::checkBelow(norm3(dM) / (norm3(M) + norm3(F) * 20), 1e-9, "moment error / (|M| + |F| size)");
        std::vector<std::array<double, 3>> line(10);
        for (int k = 0; k < 10; ++k) line[k] = {double(k), 2.0 * k, 0.0};
        bool threw = false;
        try { distributeLoad(line, F, M, about, nf); } catch (const std::exception&) { threw = true; }
        tt::checkTrue(threw, "a moment on collinear points is refused");
    }

    std::printf("2. Torque on a feature\n");
    {
        GenerateSetup s = supportsOnly();
        FeatureLoad t; t.kind = FeatureLoad::Torque; t.feature = 2; t.torque[0] = 300; t.torque[1] = -1500; t.torque[2] = 800;
        s.loads.push_back(t);
        const GenerateModel m = buildGenerated(s);
        const double o[3] = {0, 0, 0}, q[3] = {55, 7, -12};
        double F[3], M[3], F2[3], M2[3];
        resultant(m.problem.grid, m.problem.cases[0], o, F, M);
        resultant(m.problem.grid, m.problem.cases[0], q, F2, M2);
        const double T = norm3(t.torque);
        const double dM[3] = {M[0] - t.torque[0], M[1] - t.torque[1], M[2] - t.torque[2]};
        const double dM2[3] = {M2[0] - t.torque[0], M2[1] - t.torque[1], M2[2] - t.torque[2]};
        std::printf("  %zu interface nodes; net force (%.2e, %.2e, %.2e) N; moment (%.9g, %.9g, %.9g) N mm\n", m.interfaceNodes[2], F[0], F[1], F[2], M[0], M[1], M[2]);
        tt::checkBelow(norm3(F) / (T / 10), 1e-9, "net force / (|T| / 10 mm)");
        tt::checkBelow(norm3(dM) / T, 1e-9, "moment about the origin vs T (relative)");
        tt::checkBelow(norm3(dM2) / T, 1e-9, "moment about another point vs T (relative)");
    }

    std::printf("3. Mass under g-loads\n");
    {
        GenerateSetup s = supportsOnly();
        s.caseNames = {"hover", "landing"}; s.caseWeights = {1, 1}; s.caseEnabled = {1, 1};
        s.caseGLoad = {{0.0, 0.0, -1.0}, {0.8, -0.3, -5.0}};
        FeatureLoad sup2 = s.loads[0]; sup2.loadCase = 1; FeatureLoad sup3 = s.loads[1]; sup3.loadCase = 1;
        s.loads.push_back(sup2); s.loads.push_back(sup3);
        FeatureMass ms; ms.name = "battery"; ms.feature = 2; ms.grams = 180; ms.offset[0] = 4; ms.offset[1] = 15; ms.offset[2] = -6;
        s.masses.push_back(ms);
        const GenerateModel m = buildGenerated(s);
        const auto P = massCentre(s, ms);
        for (int c = 0; c < 2; ++c) {
            double F[3], M[3];
            resultant(m.problem.grid, m.problem.cases[c], P.data(), F, M);
            const double k = 0.180 * 9.80665;
            const double want[3] = {k * s.caseGLoad[c][0], k * s.caseGLoad[c][1], k * s.caseGLoad[c][2]};
            const double dF[3] = {F[0] - want[0], F[1] - want[1], F[2] - want[2]};
            std::printf("  %-8s force (%.9g, %.9g, %.9g) N, want (%.9g, %.9g, %.9g); moment about the mass (%.2e, %.2e, %.2e) N mm\n",
                        s.caseNames[c].c_str(), F[0], F[1], F[2], want[0], want[1], want[2], M[0], M[1], M[2]);
            char msg[96];
            std::snprintf(msg, sizeof msg, "%s: force error / |m a|", s.caseNames[c].c_str());
            tt::checkBelow(norm3(dF) / norm3(want), 1e-9, msg);
            std::snprintf(msg, sizeof msg, "%s: moment about the mass centre / (|F| x 20 mm)", s.caseNames[c].c_str());
            tt::checkBelow(norm3(M) / (norm3(want) * 20), 1e-9, msg);
        }
    }

    const double a = 10, L = 40, E = 2000, nu = 0.3;
    std::printf("4. Pure bending by an end torque\n");
    {
        const double My = 1000, T[3] = {0, My, 0};
        const GenerateModel m = buildGenerated(beam(T));
        const auto u = solveBeam(m);
        const double d = sectionRotation(m.problem.grid, u, 60, 1) - sectionRotation(m.problem.grid, u, 20, 1);
        const double ref = My * L / (E * a * a * a * a / 12);
        std::printf("  rotation x=20..60: %.6e rad, beam theory %.6e rad (%+.2f %%)\n", d, ref, 100 * (d / ref - 1));
        tt::checkRel(d, ref, 0.02, "bending rotation vs M L / (E I)");
    }

    std::printf("5. Torsion by an end torque\n");
    {
        const double Tx = 1000, T[3] = {Tx, 0, 0};
        double sum = 0;
        for (int n = 1; n < 200; n += 2) sum += std::tanh(n * kPi / 2) / std::pow(double(n), 5);
        const double beta = (1 - 192 / std::pow(kPi, 5) * sum) / 3;
        const GenerateModel m = buildGenerated(beam(T));
        const auto u = solveBeam(m);
        const double d = sectionRotation(m.problem.grid, u, 60, 0) - sectionRotation(m.problem.grid, u, 20, 0);
        const double G = E / (2 * (1 + nu)), ref = Tx * L / (G * beta * a * a * a * a);
        std::printf("  beta = %.6f; twist x=20..60: %.6e rad, Saint-Venant %.6e rad (%+.2f %%)\n", beta, d, ref, 100 * (d / ref - 1));
        tt::checkRel(d, ref, 0.03, "twist vs T L / (G beta a^4)");
    }

    std::printf("6. Project file and checks\n");
    {
        GenerateSetup s = exampleBracket();
        s.caseNames = {"a", "b"}; s.caseWeights = {1, 2}; s.caseEnabled = {1, 1};
        s.caseGLoad = {{0.0, 0.0, -1.0}, {1.5, 0.0, -4.0}};
        FeatureLoad t; t.kind = FeatureLoad::Torque; t.feature = 2; t.loadCase = 1; t.torque[1] = 250;
        s.loads.push_back(t);
        FeatureMass ms; ms.name = "motor"; ms.feature = 2; ms.grams = 32.5; ms.offset[1] = 8;
        s.masses.push_back(ms);
        saveGenerate("test_generate_loads.json", s);
        const GenerateSetup r = loadGenerate("test_generate_loads.json");
        std::remove("test_generate_loads.json");
        const bool same = r.loads.size() == s.loads.size() && r.loads.back().kind == FeatureLoad::Torque && r.loads.back().torque[1] == 250 &&
                          r.masses.size() == 1 && r.masses[0].name == "motor" && r.masses[0].grams == 32.5 && r.masses[0].offset[1] == 8 &&
                          r.caseGLoad.size() == 2 && r.caseGLoad[1][0] == 1.5 && r.caseGLoad[1][2] == -4.0;
        tt::checkTrue(same, "torques, masses and g-loads survive saving and loading");

        auto has = [](const std::vector<Issue>& v, const char* t) { for (const auto& i : v) if (i.title.find(t) != std::string::npos) return true; return false; };
        GenerateSetup mo = supportsOnly();
        FeatureMass mm; mm.name = "camera"; mm.feature = 2; mm.grams = 50;
        mo.masses.push_back(mm);
        const auto q1 = checkGenerate(mo);
        for (const auto& i : q1) std::printf("    mass only: %s\n", i.title.c_str());
        tt::checkTrue(!has(q1, "No load acts"), "a load case loaded only by a mass has a load");
        mo.caseGLoad = {{0.0, 0.0, 0.0}};
        tt::checkTrue(has(checkGenerate(mo), "No load acts"), "with a zero g-load it has none");
        mo.caseGLoad = {{0.0, 0.0, -1.0}};
        mo.masses[0].grams = 0;
        tt::checkTrue(has(checkGenerate(mo), "has no weight"), "a mass of 0 g is reported");
        GenerateSetup to = supportsOnly();
        FeatureLoad t2; t2.kind = FeatureLoad::Torque; t2.feature = 2; t2.torque[2] = 100;
        to.loads.push_back(t2);
        tt::checkTrue(!has(checkGenerate(to), "No load acts"), "a load case loaded only by a torque has a load");
        // A shaft keep-out in the empty middle of a bolt pattern is fine; one over the bosses is not.
        GenerateSetup ko;
        Feature bp; bp.kind = FeatureKind::BoltPattern; bp.name = "motor"; bp.spacingA = 16; bp.spacingB = 19; bp.bossDia = 6.5;
        ko.features = {bp};
        KeepOut shaft; shaft.kind = KeepOutKind::Cylinder; shaft.sizeA = 8; shaft.sizeC = 30; shaft.name = "shaft";
        ko.keepOuts = {shaft};
        tt::checkTrue(!has(checkGenerate(ko), "cuts into"), "a keep-out in a bolt pattern's empty centre is not reported");
        ko.keepOuts[0].sizeA = 22;
        tt::checkTrue(has(checkGenerate(ko), "cuts into"), "a keep-out over its bosses is reported");
    }
    return tt::finish("test_generate_loads");
}
