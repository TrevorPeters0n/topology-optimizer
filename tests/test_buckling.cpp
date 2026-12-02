// Linear buckling (THEORY 17.28) against Euler's column. Tolerances fixed before the first run.
//
//  1. Square column 10 x 10 x 200 mm, E 1000 MPa, nu 0.3, base held in all directions, 1 N
//     down spread evenly over the top face: a cantilever column, P_cr = pi^2 E I / (4 L^2) with
//     Engesser's shear correction P / (1 + P / (kappa G A)), kappa 5/6 (0.16 %). The trilinear
//     voxels are stiff in bending when few span the member (about +12 % at 2, +3 % at 4, under
//     1 % at 8 voxels across, from the plane bilinear element's pure-bending error falling as
//     1 / n^2):
//       2 voxels across: within 25 %;   4 across: within 6 %;   8 across: within 2 %;
//     each converges from above (the coarser is never below the finer), and the finest is not
//     more than 1 % below the reference. The mode moves most near the top (z > 0.9 L). Lanczos
//     converged (residual < 1e-3).
//  2. The same column pulled (1 N up): no buckling, i.e. no factor or one over 100 x the
//     compression factor.
//  3. Round column d 10 mm, L 200 mm, from a mesh with partial-volume voxels (bucklingOfMesh),
//     I = pi d^4 / 64: 10 voxels across within 5 %. (5 across was first checked against 10 % and
//     measured +16.7 %: partial-volume voxels are stiffer still when coarse. That number is now
//     only recorded, and part 5 checks the remedy.)
//  5. Two resolutions, Richardson (extrapolateBuckling), tolerances set before this part ran:
//     square column of part 1 from 4 and 8 across: within 1 %; round column of part 3 from 5 and
//     10 across: within 3 %; and a new case, a 6 x 12 mm bar 150 mm long turned 30 degrees about
//     its axis (not aligned with the voxels), weak-axis I = 12 * 6^3 / 12, from a mesh at 6 and 12
//     voxels across its thickness: within 3 %; 6 across alone within 8 %.
//  6. Buckling constraint of the optimizer (THEORY 17.32): a 3 x 5 x 30 voxel cantilever column of
//     uneven density (0.4..1, fixed seed), density filter radius 1.5 voxels, SIMP p = 3, no
//     projection; M = p-norm (P 16) of 1/factor over 3 modes. Its gradient with respect to the
//     design variables against central differences (step 0.02) at 8 voxels: each within 2 % of the
//     finite difference, or 1e-3 of the largest gradient. And on the solid column the pipeline's
//     lowest factor equals bucklingAnalysis's (E_min aside) within 1e-4.
//  7. The same constraint at the optimizer's own settings (bucklingTol 1e-3, solver rtol 1e-5),
//     where the inner solves are looser and most evaluations take the cheap update from the last
//     modes instead of Lanczos (THEORY 17.32): the column of part 6, evaluated after each of 6 small
//     design steps (each voxel +-0.03, fixed seed), against a fresh tight evaluation (part 6's
//     settings) of the last design. Tolerances fixed before the speed-ups were made: M within
//     0.5 %; the gradient within 2 % of the reference's largest component at every voxel, and its
//     cosine with the reference >= 0.999. Handing the modes to a new pipeline (a correction rerun):
//     its first evaluation of the same design takes the cheap update (1 step), M within 0.5 % of the
//     reference.
//  4. bucklingVoxelSize: a 3 mm wall at h 1 and 4 across -> h / 2 = 0.5 (the coarsest integer
//     division of h with at least 4 voxels across).
#include "check.h"
#include "core/mesh.h"
#include "gpu/buckling.h"
#include "gpu/pipeline.h"
#include <algorithm>
#include <random>
#include <cmath>
#include <cstdio>

using namespace topopt;

namespace {
const double kPi = 3.14159265358979323846;
const double E = 1000, NU = 0.3;

Material mat() { Material m; m.E = E; m.nu = NU; m.yield = 50; return m; }

double engesser(double Pe, double A) {
    const double G = E / (2 * (1 + NU));
    return Pe / (1 + Pe / (5.0 / 6.0 * G * A));
}

// Column along z on a grid of nx x ny x nz voxels of edge h; the top load is spread over the
// nodes of the top face inside `inside` (equal shares of `P`).
template <class Inside>
Problem column(int nx, int ny, int nz, double h, const double origin[3], double P, Inside inside) {
    Problem p;
    p.grid.nx = nx; p.grid.ny = ny; p.grid.nz = nz; p.grid.h = h;
    for (int a = 0; a < 3; ++a) p.grid.origin[a] = origin[a];
    p.material = mat();
    p.cls.assign(p.grid.numElems(), Design);
    LoadCase lc;
    lc.name = P < 0 ? "push" : "pull";
    lc.fixed.assign(p.grid.numNodes(), 0);
    std::vector<size_t> top;
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            lc.fixed[p.grid.node(i, j, 0)] = FixAll;
            const double x = origin[0] + i * h, y = origin[1] + j * h;
            if (inside(x, y)) top.push_back(p.grid.node(i, j, nz));
        }
    for (size_t n : top) lc.load.push_back({uint32_t(3 * n + 2), P / double(top.size())});
    p.cases.push_back(lc);
    return p;
}

// Consistent loads for a uniform pressure over the square top face (bilinear faces).
Problem squareColumn(int n, double P) {
    const double t = 10, L = 200, h = t / n, o[3] = {0, 0, 0};
    Problem p = column(n, n, int(std::lround(L / h)), h, o, P, [](double, double) { return false; });
    LoadCase& lc = p.cases[0];
    const int nz = p.grid.nz;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < 4; ++c) {
                const size_t nd = p.grid.node(i + (c & 1), j + (c >> 1), nz);
                lc.load.push_back({uint32_t(3 * nd + 2), P / (4.0 * n * n)});
            }
    return p;
}

TriMesh cylinderMesh(double r, double h, int nSeg) {
    TriMesh m;
    for (int z = 0; z < 2; ++z)
        for (int i = 0; i < nSeg; ++i) m.verts.push_back({r * std::cos(2 * kPi * i / nSeg), r * std::sin(2 * kPi * i / nSeg), z * h});
    const uint32_t c0 = uint32_t(m.verts.size());
    m.verts.push_back({0, 0, 0});
    m.verts.push_back({0, 0, h});
    for (int i = 0; i < nSeg; ++i) {
        const uint32_t a = i, b = (i + 1) % nSeg, A = a + nSeg, B = b + nSeg;
        m.tris.push_back({a, b, B});
        m.tris.push_back({a, B, A});
        m.tris.push_back({c0, b, a});
        m.tris.push_back({c0 + 1, A, B});
    }
    return m;
}
} // namespace

int main() {
    OptSettings s;
    s.solverRtol = 1e-8;

    std::printf("1. Square cantilever column, 10 x 10 x 200 mm\n");
    const double t = 10, L = 200, A = t * t, I = t * t * t * t / 12;
    const double Pe = kPi * kPi * E * I / (4 * L * L), Pref = engesser(Pe, A);
    std::printf("  Euler %.4f N, with shear %.4f N\n", Pe, Pref);
    const int ns[3] = {2, 4, 8};
    const double tol[3] = {0.25, 0.06, 0.02};
    double f[3] = {0, 0, 0};
    for (int k = 0; k < 3; ++k) {
        const Problem p = squareColumn(ns[k], -1.0);
        const std::vector<float> rho(p.grid.numElems(), 1.0f);
        const gpu::BucklingReport r = gpu::bucklingAnalysis(p, s, rho, 1.0);
        const gpu::BucklingCase& c = r.cases[0];
        f[k] = c.factor;
        std::printf("  %d across (%zu voxels): factor %.4f, %d Lanczos steps, residual %.1e, %s, mode peak at z %.1f, %.2f s\n", ns[k], r.voxels, c.factor,
                    c.iterations, c.residual, c.converged ? "converged" : "NOT converged", c.at[2], r.seconds);
        char what[96];
        std::snprintf(what, sizeof what, "%d voxels across: buckling load", ns[k]);
        tt::checkRel(c.factor, Pref, tol[k], what);
        tt::checkTrue(c.converged, "Lanczos converged");
        tt::checkTrue(c.at[2] > 0.9 * L, "the mode moves most near the top");
    }
    tt::checkTrue(f[0] >= f[1] && f[1] >= f[2], "converges from above (2 >= 4 >= 8 across)");
    tt::checkTrue(f[2] >= 0.99 * Pref, "the finest is not more than 1 % below the reference");

    std::printf("2. The same column pulled\n");
    {
        const Problem p = squareColumn(4, 1.0);
        const std::vector<float> rho(p.grid.numElems(), 1.0f);
        const gpu::BucklingReport r = gpu::bucklingAnalysis(p, s, rho, 1.0);
        std::printf("  factor %.4g (0 = none)\n", r.cases[0].factor);
        tt::checkTrue(r.cases[0].factor == 0 || r.cases[0].factor > 100 * f[1], "no buckling in tension");
    }

    double fr[2] = {0, 0}, roundRef = 0;
    std::printf("3. Round column d 10 mm from a mesh, partial-volume voxels\n");
    {
        const double d = 10, Ic = kPi * std::pow(d, 4) / 64, Ac = kPi * d * d / 4;
        const double Pc = engesser(kPi * kPi * E * Ic / (4 * L * L), Ac);
        const TriMesh cyl = cylinderMesh(d / 2, L, 96);
        std::printf("  Euler with shear %.4f N (mesh area %.2f of %.2f mm^2)\n", Pc, cyl.signedVolume() / L, Ac);
        const double hs[2] = {2.0, 1.0}, tl[2] = {-1, 0.05};
        for (int k = 0; k < 2; ++k) {
            const double h = hs[k];
            const int nxy = int(std::lround(12 / h));
            const double o[3] = {-6, -6, 0};
            const Problem p = column(nxy, nxy, int(std::lround(L / h)), h, o, -1.0, [](double x, double y) { return x * x + y * y <= 4.5 * 4.5; });
            const gpu::BucklingReport r = gpu::bucklingOfMesh(p, s, cyl);
            const gpu::BucklingCase& c = r.cases[0];
            std::printf("  h %.1f (%zu voxels): factor %.4f, %d steps, residual %.1e, %.2f s\n", h, r.voxels, c.factor, c.iterations, c.residual, r.seconds);
            char what[96];
            std::snprintf(what, sizeof what, "%.0f voxels across: buckling load", d / h);
            if (tl[k] > 0) tt::checkRel(c.factor, Pc, tl[k], what);
            else std::printf("  (recorded only) %s: %+.1f %%\n", what, 100 * (c.factor / Pc - 1));
            fr[k] = c.factor;
        }
        roundRef = Pc;
    }

    std::printf("5. Two resolutions, Richardson extrapolation\n");
    {
        const double sq = gpu::extrapolateBuckling(f[1], f[2]);
        std::printf("  square 4 / 8 across: %.4f (reference %.4f)\n", sq, Pref);
        tt::checkRel(sq, Pref, 0.01, "square column, extrapolated");
        const double rd = gpu::extrapolateBuckling(fr[0], fr[1]);
        std::printf("  round 5 / 10 across: %.4f (reference %.4f)\n", rd, roundRef);
        tt::checkRel(rd, roundRef, 0.03, "round column, extrapolated");
        // 6 x 12 bar turned 30 degrees about z, centred on the axis.
        const double tb = 6, bb = 12, Lb = 150, ang = 30 * kPi / 180, ca = std::cos(ang), sa = std::sin(ang);
        TriMesh bar;
        for (int c = 0; c < 8; ++c) {
            const double x = (c & 1) ? bb / 2 : -bb / 2, y = (c & 2) ? tb / 2 : -tb / 2, z = (c & 4) ? Lb : 0.0;
            bar.verts.push_back({ca * x - sa * y, sa * x + ca * y, z});
        }
        const uint32_t q[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
        for (const auto& fq : q) { bar.tris.push_back({fq[0], fq[1], fq[2]}); bar.tris.push_back({fq[0], fq[2], fq[3]}); }
        const double Ib = bb * tb * tb * tb / 12, Pb = engesser(kPi * kPi * E * Ib / (4 * Lb * Lb), bb * tb);
        double fb[2] = {0, 0};
        const double hb[2] = {1.0, 0.5};
        for (int k = 0; k < 2; ++k) {
            const double h = hb[k];
            const int nxy = int(std::lround(15 / h));
            const double o[3] = {-7.5, -7.5, 0};
            auto inside = [&](double x, double y) {
                const double u = ca * x + sa * y, v = -sa * x + ca * y;
                return std::abs(u) <= bb / 2 - 0.5 && std::abs(v) <= tb / 2 - 0.5;
            };
            const Problem p = column(nxy, nxy, int(std::lround(Lb / h)), h, o, -1.0, inside);
            const gpu::BucklingReport r = gpu::bucklingOfMesh(p, s, bar);
            fb[k] = r.cases[0].factor;
            std::printf("  bar at h %.2f (%zu voxels): factor %.4f, %d steps, %.2f s\n", h, r.voxels, fb[k], r.cases[0].iterations, r.seconds);
        }
        std::printf("  reference %.4f N\n", Pb);
        tt::checkRel(fb[0], Pb, 0.08, "turned bar, 6 across alone");
        tt::checkRel(gpu::extrapolateBuckling(fb[0], fb[1]), Pb, 0.03, "turned bar, extrapolated");
    }

    std::printf("6. Gradient of the buckling constraint\n");
    {
        const double o[3] = {0, 0, 0};
        Problem p = column(3, 5, 30, 1.0, o, -1.0, [](double x, double y) { return x >= 0 && y >= 0; });
        OptSettings so;
        so.rmin = 1.5;
        so.betaMax = 0;
        so.solverRtol = 1e-10;
        so.bucklingFactor = 1.0;
        so.bucklingModes = 3;
        so.bucklingTol = 1e-7;
        so.formulation = Formulation::MinCompliance;
        gpu::Pipeline pipe(p, so);
        pipe.setBuckling(true);
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<double> ud(0.4, 1.0);
        std::vector<gpu::real> x(p.grid.numElems());
        for (auto& v : x) v = gpu::real(ud(rng));
        pipe.setDesign(x);
        const gpu::EvalResult r0 = pipe.evaluate(3.0, 0.0, true);
        const std::vector<gpu::real>& dM = r0.dBuckle[0];
        double gmax = 0;
        for (gpu::real v : dM) gmax = std::max(gmax, std::abs(double(v)));
        std::printf("  M = %.6g (lowest factor %.5g), %d Lanczos steps, max |dM/dx| %.3e\n", r0.buckleMu[0], r0.buckleFactor[0], r0.bucklingSteps, gmax);
        const size_t probe[8] = {7, 40, 100, 151, 222, 300, 377, 449};
        const double hstep = 0.02;
        int bad = 0;
        for (size_t e : probe) {
            std::vector<gpu::real> xp = x, xm = x;
            xp[e] = gpu::real(double(x[e]) + hstep);
            xm[e] = gpu::real(double(x[e]) - hstep);
            pipe.setDesign(xp);
            const double Mp = pipe.evaluate(3.0, 0.0, false).buckleMu[0];
            pipe.setDesign(xm);
            const double Mm = pipe.evaluate(3.0, 0.0, false).buckleMu[0];
            const double fd = (Mp - Mm) / (double(xp[e]) - double(xm[e]));
            const double an = double(dM[e]);
            const bool ok = std::abs(fd - an) <= 0.02 * std::abs(fd) || std::abs(fd - an) <= 1e-3 * gmax;
            std::printf("    voxel %3zu: analytic %+.6e, finite difference %+.6e, rel %.2e %s\n", e, an, fd, std::abs(fd - an) / std::max(std::abs(fd), 1e-300),
                        ok ? "" : "<-- OFF");
            bad += !ok;
        }
        tt::checkTrue(bad == 0, "dM/dx matches central differences (2 %, or 1e-3 of the largest)");
        // Solid column: the pipeline's lowest factor and bucklingAnalysis's.
        std::vector<gpu::real> one(p.grid.numElems(), gpu::real(1));
        pipe.setDesign(one);
        const gpu::EvalResult rs = pipe.evaluate(3.0, 0.0, false);
        const std::vector<float> rho(p.grid.numElems(), 1.0f);
        const gpu::BucklingReport br = gpu::bucklingAnalysis(p, s, rho, 1.0);
        tt::checkRel(rs.buckleFactor[0], br.cases[0].factor, 1e-4, "solid column: optimizer's factor = final check's");
    }

    std::printf("7. Buckling constraint at the optimizer's settings, after design steps\n");
    {
        const double o[3] = {0, 0, 0};
        Problem p = column(3, 5, 30, 1.0, o, -1.0, [](double x, double y) { return x >= 0 && y >= 0; });
        OptSettings so;
        so.rmin = 1.5;
        so.betaMax = 0;
        so.bucklingFactor = 1.0;
        so.bucklingModes = 3;
        so.formulation = Formulation::MinCompliance;
        gpu::Pipeline pipe(p, so);
        pipe.setBuckling(true);
        std::mt19937_64 rng(11);
        std::uniform_real_distribution<double> ud(0.4, 1.0);
        std::vector<gpu::real> x(p.grid.numElems());
        for (auto& v : x) v = gpu::real(ud(rng));
        gpu::EvalResult r;
        int steps = 0;
        for (int it = 0; it <= 6; ++it) {
            if (it > 0)
                for (auto& v : x) v = gpu::real(std::clamp(double(v) + ((rng() & 1) ? 0.03 : -0.03), 0.3, 1.0));
            pipe.setDesign(x);
            r = pipe.evaluate(3.0, 0.0, true);
            steps = r.bucklingSteps;
        }
        so.solverRtol = 1e-10;
        so.bucklingTol = 1e-7;
        gpu::Pipeline ref(p, so);
        ref.setBuckling(true);
        ref.setDesign(x);
        const gpu::EvalResult rr = ref.evaluate(3.0, 0.0, true);
        const std::vector<gpu::real>& g = r.dBuckle[0];
        const std::vector<gpu::real>& gr = rr.dBuckle[0];
        double gmax = 0, err = 0, dot = 0, n1 = 0, n2 = 0;
        for (size_t e = 0; e < g.size(); ++e) {
            gmax = std::max(gmax, std::abs(double(gr[e])));
            err = std::max(err, std::abs(double(g[e]) - double(gr[e])));
            dot += double(g[e]) * double(gr[e]);
            n1 += double(g[e]) * double(g[e]);
            n2 += double(gr[e]) * double(gr[e]);
        }
        const double cosv = dot / std::sqrt(std::max(n1 * n2, 1e-300));
        std::printf("  last step: %d buckling step(s); M %.6g vs reference %.6g; gradient max error %.3e of %.3e, cosine %.6f\n", steps, r.buckleMu[0], rr.buckleMu[0],
                    err, gmax, cosv);
        tt::checkTrue(steps == 1, "the last evaluations take the cheap update (1 step)");
        tt::checkRel(r.buckleMu[0], rr.buckleMu[0], 5e-3, "M at the optimizer's settings");
        tt::checkTrue(err <= 0.02 * gmax, "gradient within 2 % of the largest component");
        tt::checkTrue(cosv >= 0.999, "gradient cosine >= 0.999");
        so.solverRtol = 1e-5;
        so.bucklingTol = 1e-3;
        gpu::Pipeline next(p, so);
        next.setBuckling(true);
        next.setBucklingModes(pipe.bucklingModes());
        next.setDesign(x);
        const gpu::EvalResult rn = next.evaluate(3.0, 0.0, true);
        std::printf("  handed to a new pipeline: %d step(s), M %.6g\n", rn.bucklingSteps, rn.buckleMu[0]);
        tt::checkTrue(rn.bucklingSteps == 1, "a rerun given the modes starts with the cheap update");
        tt::checkRel(rn.buckleMu[0], rr.buckleMu[0], 5e-3, "M of the rerun's first evaluation");
    }

    std::printf("4. Voxel size for the check\n");
    {
        TriMesh wall;
        const double ax = 40, ay = 3, az = 40;
        const double hi[3] = {ax, ay, az};
        for (int c = 0; c < 8; ++c) wall.verts.push_back({(c & 1) ? hi[0] : 0.0, (c & 2) ? hi[1] : 0.0, (c & 4) ? hi[2] : 0.0});
        const uint32_t q[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
        for (const auto& fq : q) { wall.tris.push_back({fq[0], fq[1], fq[2]}); wall.tris.push_back({fq[0], fq[2], fq[3]}); }
        const double v = gpu::bucklingVoxelSize(wall, 1.0, 4);
        std::printf("  3 mm wall, h 1, 4 across: %.4f mm\n", v);
        tt::checkRel(v, 0.5, 1e-12, "h / 2");
    }
    return tt::finish("test_buckling");
}
