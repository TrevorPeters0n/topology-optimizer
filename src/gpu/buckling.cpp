// Linear buckling analysis (THEORY 17.28). See buckling.h.
#include "buckling.h"
#include "../core/mesh_query.h"
#include "../core/parallel.h"
#include "../core/wall_thickness.h"
#include "buckling_model.h"
#include "pipeline.h"
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>

namespace topopt::gpu {

BucklingReport bucklingAnalysis(const Problem& problem, const OptSettings& settings, const std::vector<float>& rho, double penal,
                                const BucklingOptions& opt) {
    const auto t0 = std::chrono::steady_clock::now();
    const Grid& g = problem.grid;
    if (rho.size() != g.numElems()) throw std::runtime_error("bucklingAnalysis: density field does not match the grid");
    // The identity chain of analyzeDensity: the physical density is exactly rho.
    OptSettings s = settings;
    s.rmin = 0.0;
    s.overhangDir = -1;
    s.robust = false;
    s.stressConstraint = false;
    s.formulation = Formulation::MinCompliance;
    Problem p = problem;
    for (auto& c : p.cls) if (c != Outside) c = Design;
    Pipeline pipe(p, s);
    pipe.setDesign(std::vector<real>(rho.begin(), rho.end()));
    pipe.evaluate(penal, 0.0, false);
    GpuSolver& solver = pipe.solver();

    BucklingReport rep;
    rep.voxel = g.h;
    const size_t nc = problem.cases.size();
    rep.cases.resize(nc);
    BucklingModel bm(solver, problem.material);
    const size_t nn = bm.storedNodes(), ne = bm.storedElems();
    rep.voxels = ne;
    // Per stored voxel: the share of the solid modulus it carries (the force it takes).
    std::vector<double> rel(ne);
    for (size_t q = 0; q < ne; ++q) {
        const size_t e = bm.gridElem(q);
        const double r = std::clamp(double(rho[e]), 0.0, 1.0);
        rel[q] = problem.fillAt(e) * (s.eminRatio + std::pow(r, penal) * (1 - s.eminRatio));
    }
    for (size_t ci = 0; ci < nc; ++ci) {
        BucklingCase& bc = rep.cases[ci];
        const LoadCase& lc = problem.cases[ci];
        bc.name = lc.name;
        bc.enabled = lc.enabled && lc.weight != 0.0;
        if (!bc.enabled) continue;
        const auto tc = std::chrono::steady_clock::now();
        // Displacements in stored order.
        const std::vector<double> ug = pipe.displacement(int(ci));
        std::vector<double> u(3 * nn);
        for (size_t n = 0; n < nn; ++n)
            for (int a = 0; a < 3; ++a) u[3 * n + a] = ug[3 * bm.gridNode(n) + a];
        bm.setState(u, rel, opt.voidBelow);
        // Supports of this case (the pipeline left the last case's in the solver).
        solver.setDirichlet(lc.fixed);
        solver.setup();
        bm.loadMask();
        LanczosOptions lo;
        lo.maxIter = opt.maxIter;
        lo.tol = opt.tol;
        lo.solveRtol = opt.solveRtol;
        int steps = 0;
        const std::vector<BucklingMode> modes = bm.lanczos(lo, nullptr, &steps);
        bc.iterations = steps;
        if (!modes.empty()) {
            const BucklingMode& md = modes[0];
            bc.residual = md.residual;
            bc.converged = md.residual < opt.tol;
            bc.factor = 1.0 / md.mu;
            // Where the mode moves most (nodes of voxels at least half solid, so the flapping of
            // near-empty surface voxels does not count), and its amplitude per voxel.
            std::vector<double> amp(nn);
            for (size_t n = 0; n < nn; ++n)
                amp[n] = std::sqrt(md.phi[3 * n] * md.phi[3 * n] + md.phi[3 * n + 1] * md.phi[3 * n + 1] + md.phi[3 * n + 2] * md.phi[3 * n + 2]);
            double best = -1;
            size_t bestNode = 0;
            for (size_t q = 0; q < ne; ++q) {
                if (rel[q] < 0.5) continue;
                for (int c = 0; c < 8; ++c) {
                    const size_t nd = size_t(bm.elemNodes(q)[c]);
                    if (amp[nd] > best) { best = amp[nd]; bestNode = nd; }
                }
            }
            if (best > 0) {
                const size_t gn = bm.gridNode(bestNode), sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
                bc.at = {g.origin[0] + double(gn % sx) * g.h, g.origin[1] + double((gn / sx) % sy) * g.h, g.origin[2] + double(gn / (sx * sy)) * g.h};
                if (opt.keepMode) {
                    bc.mode.assign(g.numElems(), 0.0f);
                    for (size_t q = 0; q < ne; ++q) {
                        double a = 0;
                        for (int c = 0; c < 8; ++c) a += amp[size_t(bm.elemNodes(q)[c])];
                        bc.mode[bm.gridElem(q)] = float(std::min(1.0, a / (8 * best)));
                    }
                }
            }
            if (rep.governingCase < 0 || bc.factor < rep.minFactor) { rep.minFactor = bc.factor; rep.governingCase = int(ci); }
        }
        bc.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count();
    }
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

BucklingReport bucklingOfMesh(const Problem& problem, const OptSettings& settings, const TriMesh& mesh, const BucklingOptions& opt) {
    const std::vector<float> fill = voxelFill(mesh, problem.grid);
    Problem p = problem;
    size_t inside = 0;
    for (size_t e = 0; e < fill.size(); ++e) {
        p.cls[e] = (fill[e] > 0 || problem.cls[e] == Solid) ? Design : Outside;
        inside += fill[e] >= 0.5f;
    }
    if (inside == 0) throw std::runtime_error("bucklingOfMesh: the mesh encloses no voxel of the part");
    // Keep-solid voxels the mesh misses still hold the supports and loads; give them the mesh's
    // fill (0 there means E_min: they only pin the nodes).
    return bucklingAnalysis(p, settings, fill, 1.0, opt);
}

PartBuckling bucklingOfGeneratedPart(const GenerateSetup& setup, const TriMesh& mesh, double across) {
    const auto t0 = std::chrono::steady_clock::now();
    PartBuckling pb;
    pb.partVoxel = effectiveVoxelSize(setup);
    pb.voxel = bucklingVoxelSize(mesh, pb.partVoxel, across);
    GenerateSetup sf = setup, sc = setup;
    sf.voxelOverride = pb.voxel;
    sc.voxelOverride = 2 * pb.voxel;
    const GenerateModel mf = buildGenerated(sf);
    const OptSettings es = effectiveSettings(sf, mf);
    pb.fine = bucklingOfMesh(mf.problem, es, mesh);
    pb.fineGrid = mf.problem.grid;
    BucklingOptions co;
    co.keepMode = false;
    const GenerateModel mc = buildGenerated(sc);
    const BucklingReport coarse = bucklingOfMesh(mc.problem, effectiveSettings(sc, mc), mesh, co);
    const size_t nc = pb.fine.cases.size();
    pb.factor.assign(nc, 0.0);
    pb.fineFactor.assign(nc, 0.0);
    for (size_t i = 0; i < nc; ++i) {
        pb.fineFactor[i] = pb.fine.cases[i].factor;
        pb.factor[i] = i < coarse.cases.size() ? extrapolateBuckling(coarse.cases[i].factor, pb.fine.cases[i].factor) : pb.fine.cases[i].factor;
        if (pb.factor[i] > 0 && (pb.governingCase < 0 || pb.factor[i] < pb.minFactor)) { pb.minFactor = pb.factor[i]; pb.governingCase = int(i); }
    }
    pb.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return pb;
}

FailurePrediction predictFailure(const Problem& problem, const BuildOrientation& o, const PartBuckling* pb, const GenerateSetup* setup) {
    FailurePrediction f;
    auto caseLoad = [&](int c) {
        if (c < 0 || size_t(c) >= problem.cases.size()) return 0.0;
        double F[3] = {0, 0, 0};
        for (const auto& [dof, v] : problem.cases[size_t(c)].load) F[dof % 3] += v;
        return std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]);
    };
    auto caseName = [&](int c) { return c >= 0 && size_t(c) < problem.cases.size() ? problem.cases[size_t(c)].name : std::string(); };
    auto near = [&](const std::array<double, 3>& p) {
        if (!setup) return std::string();
        // Named only when it is close to the feature's body (within 8 mm); otherwise the
        // coordinates say it better.
        const int k = nearestFeature(*setup, p.data());
        if (k < 0 || size_t(k) >= setup->features.size() || featureSolidSdf(setup->features[size_t(k)], p.data()) > 8.0) return std::string();
        return setup->features[size_t(k)].name;
    };
    f.breakSF = o.strengthSF;
    f.breakMode = problem.material.layerAware() ? o.strengthMode : -1;
    f.breakAt = {o.strengthAt[0], o.strengthAt[1], o.strengthAt[2]};
    f.breakCase = caseName(o.strengthCase);
    f.breakLoadN = caseLoad(o.strengthCase);
    if (f.breakSF > 0) f.breakNear = near(f.breakAt);
    if (pb && pb->voxel > 0) {
        f.buckleChecked = true;
        f.buckleSF = pb->minFactor;
        if (pb->governingCase >= 0) {
            f.buckleAt = pb->fine.cases[size_t(pb->governingCase)].at;
            f.buckleCase = caseName(pb->governingCase);
            f.buckleLoadN = caseLoad(pb->governingCase);
            f.buckleNear = near(f.buckleAt);
        }
    }
    return f;
}

double extrapolateBuckling(double coarse, double fine) {
    if (!(fine > 0) || !(coarse > fine)) return fine;
    const double ex = (4 * fine - coarse) / 3;
    return fine - ex <= 0.25 * fine ? ex : fine;
}

double bucklingVoxelSize(const TriMesh& mesh, double h, double across, double maxVoxels) {
    const std::vector<double> t = wallThickness(mesh);
    std::vector<std::pair<double, double>> ta; // (thickness, area)
    double total = 0;
    for (size_t i = 0; i < t.size(); ++i) {
        if (!std::isfinite(t[i])) continue;
        const auto& tr = mesh.tris[i];
        const auto& a = mesh.verts[tr[0]];
        const auto& b = mesh.verts[tr[1]];
        const auto& c = mesh.verts[tr[2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double cx = u[1] * v[2] - u[2] * v[1], cy = u[2] * v[0] - u[0] * v[2], cz = u[0] * v[1] - u[1] * v[0];
        const double ar = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
        ta.push_back({t[i], ar});
        total += ar;
    }
    if (ta.empty() || !(total > 0)) return h;
    std::sort(ta.begin(), ta.end());
    double acc = 0, thin = ta.back().first;
    for (const auto& [th, ar] : ta) {
        acc += ar;
        if (acc >= 0.05 * total) { thin = th; break; }
    }
    int div = std::max(1, int(std::ceil(across * h / thin - 1e-9)));
    // Voxels of the part (plus a surface layer) at h / div.
    const double vol = std::abs(mesh.signedVolume());
    while (div > 1 && vol / std::pow(h / div, 3) * 1.3 > maxVoxels) --div;
    return h / div;
}

} // namespace topopt::gpu
