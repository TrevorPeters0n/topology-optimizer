// Linear buckling analysis (THEORY 17.28). See buckling.h.
#include "buckling.h"
#include "../core/mesh_query.h"
#include "../core/parallel.h"
#include "../core/wall_thickness.h"
#include "pipeline.h"
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>

namespace topopt::gpu {
namespace {

using M8 = std::array<double, 64>;

// Unit-cube integrals of products of the trilinear shape-function gradients,
//   G_k(a, b) = int d_i N_a d_j N_b  over [0,1]^3,
// combined per stress component in Voigt order (xx, yy, zz, xy, yz, zx; a shear component
// takes both i-j and j-i). For a cube of edge h and constant stress s the geometric stiffness
// between nodes a and b is h * sum_k s_k G_k(a, b) times the 3x3 identity. 2x2x2 Gauss is exact.
std::array<M8, 6> geometricUnit() {
    std::array<M8, 6> G{};
    const double g0 = 0.5 - 0.5 / std::sqrt(3.0), g1 = 0.5 + 0.5 / std::sqrt(3.0);
    for (int q = 0; q < 8; ++q) {
        const double xi[3] = {(q & 1) ? g1 : g0, (q & 2) ? g1 : g0, (q & 4) ? g1 : g0};
        double dN[8][3];
        for (int a = 0; a < 8; ++a)
            for (int d = 0; d < 3; ++d) {
                double v = 1;
                for (int e = 0; e < 3; ++e) {
                    const int c = (a >> e) & 1;
                    v *= e == d ? (c ? 1.0 : -1.0) : (c ? xi[e] : 1 - xi[e]);
                }
                dN[a][d] = v;
            }
        for (int a = 0; a < 8; ++a)
            for (int b = 0; b < 8; ++b) {
                const double* A = dN[a];
                const double* B = dN[b];
                const double w = 0.125;
                G[0][8 * a + b] += w * A[0] * B[0];
                G[1][8 * a + b] += w * A[1] * B[1];
                G[2][8 * a + b] += w * A[2] * B[2];
                G[3][8 * a + b] += w * (A[0] * B[1] + A[1] * B[0]);
                G[4][8 * a + b] += w * (A[1] * B[2] + A[2] * B[1]);
                G[5][8 * a + b] += w * (A[2] * B[0] + A[0] * B[2]);
            }
    }
    return G;
}

double dotv(const std::vector<double>& a, const std::vector<double>& b) {
    const int th = parallelThreads(a.size());
    std::vector<double> part(size_t(std::max(th, 1)), 0.0);
    parallelFor(a.size(), th, [&](size_t lo, size_t hi, int t) {
        double s = 0;
        for (size_t i = lo; i < hi; ++i) s += a[i] * b[i];
        part[size_t(t)] = s;
    });
    double s = 0;
    for (double v : part) s += v;
    return s;
}

} // namespace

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

    // Stored nodes and elements (everything when the lists are empty).
    const size_t nn = solver.storedNodes(), ne = solver.storedElems();
    rep.voxels = ne;
    const std::vector<int32_t>& nodeAt = solver.nodeList();
    const std::vector<int32_t>& elemAt = solver.elemList();
    std::vector<int32_t> nodeOf;
    if (!nodeAt.empty()) {
        nodeOf.assign(g.numNodes(), -1);
        for (size_t q = 0; q < nodeAt.size(); ++q) nodeOf[size_t(nodeAt[q])] = int32_t(q);
    }
    auto storedNode = [&](size_t gn) { return nodeOf.empty() ? int64_t(gn) : int64_t(nodeOf[gn]); };
    auto gridElem = [&](size_t q) { return elemAt.empty() ? q : size_t(elemAt[q]); };
    auto gridNode = [&](size_t q) { return nodeAt.empty() ? q : size_t(nodeAt[q]); };

    // Per stored element: its 8 stored nodes, its modulus relative to the solid, its colour
    // (elements of one colour share no node, so their scatter needs no locks).
    std::vector<std::array<int32_t, 8>> en(ne);
    std::vector<double> rel(ne);
    std::array<std::vector<uint32_t>, 8> colour;
    const double emin = s.eminRatio;
    for (size_t q = 0; q < ne; ++q) {
        const size_t e = gridElem(q);
        const int ei = int(e % size_t(g.nx)), ej = int((e / size_t(g.nx)) % size_t(g.ny)), ek = int(e / (size_t(g.nx) * size_t(g.ny)));
        for (int c = 0; c < 8; ++c) {
            const int64_t sn = storedNode(g.elemNode(ei, ej, ek, c));
            if (sn < 0) throw std::runtime_error("bucklingAnalysis: element node is not stored");
            en[q][c] = int32_t(sn);
        }
        const double r = std::clamp(double(rho[e]), 0.0, 1.0);
        rel[q] = problem.fillAt(e) * (emin + std::pow(r, penal) * (1 - emin));
        if (rel[q] >= opt.voidBelow) colour[size_t((ei & 1) | ((ej & 1) << 1) | ((ek & 1) << 2))].push_back(uint32_t(q));
    }
    const std::array<M8, 6> G = geometricUnit();
    const Material& mt = problem.material;
    const double lambdaL = mt.E * mt.nu / ((1 + mt.nu) * (1 - 2 * mt.nu)), muL = mt.E / (2 * (1 + mt.nu));

    const size_t n3 = 3 * nn;
    DeviceBuffer<double> dA(n3), dB(n3);
    std::vector<uint8_t> mask(nn);
    std::vector<double> zero(n3, 0.0);
    const int threads = parallelThreads(ne);

    for (size_t ci = 0; ci < nc; ++ci) {
        BucklingCase& bc = rep.cases[ci];
        const LoadCase& lc = problem.cases[ci];
        bc.name = lc.name;
        bc.enabled = lc.enabled && lc.weight != 0.0;
        if (!bc.enabled) continue;
        const auto tc = std::chrono::steady_clock::now();

        // Stress of every element at its centroid under this case's loads, scaled by the
        // element's modulus (the force it actually carries), times h (see geometricUnit).
        const std::vector<double> u = pipe.displacement(int(ci));
        std::vector<std::array<double, 6>> sig(ne);
        const double f = 0.25 / g.h;
        parallelFor(ne, threads, [&](size_t lo, size_t hi, int) {
            for (size_t q = lo; q < hi; ++q) {
                if (rel[q] < opt.voidBelow) { sig[q] = {0, 0, 0, 0, 0, 0}; continue; }
                double exx = 0, eyy = 0, ezz = 0, gxy = 0, gyz = 0, gzx = 0;
                for (int c = 0; c < 8; ++c) {
                    const size_t nb = gridNode(size_t(en[q][c]));
                    const double ux = u[3 * nb], uy = u[3 * nb + 1], uz = u[3 * nb + 2];
                    const double sx = (c & 1) ? 1.0 : -1.0, sy = ((c >> 1) & 1) ? 1.0 : -1.0, sz = (c >> 2) ? 1.0 : -1.0;
                    exx += sx * ux; eyy += sy * uy; ezz += sz * uz;
                    gxy += sy * ux + sx * uy; gyz += sz * uy + sy * uz; gzx += sx * uz + sz * ux;
                }
                exx *= f; eyy *= f; ezz *= f; gxy *= f; gyz *= f; gzx *= f;
                const double tr = exx + eyy + ezz, k = rel[q] * g.h;
                sig[q] = {k * (lambdaL * tr + 2 * muL * exx), k * (lambdaL * tr + 2 * muL * eyy), k * (lambdaL * tr + 2 * muL * ezz),
                          k * muL * gxy, k * muL * gyz, k * muL * gzx};
            }
        });

        // Supports of this case (the pipeline left the last case's in the solver).
        solver.setDirichlet(lc.fixed);
        solver.setup();
        deviceDownload(mask.data(), solver.effectiveMask(), nn);
        auto applyMask = [&](std::vector<double>& v) {
            for (size_t n = 0; n < nn; ++n)
                if (mask[n])
                    for (int a = 0; a < 3; ++a)
                        if (mask[n] & (1u << a)) v[3 * n + a] = 0;
        };
        auto applyKG = [&](const std::vector<double>& x, std::vector<double>& y) {
            std::fill(y.begin(), y.end(), 0.0);
            for (const auto& list : colour)
                parallelFor(list.size(), parallelThreads(list.size()), [&](size_t lo, size_t hi, int) {
                    for (size_t t = lo; t < hi; ++t) {
                        const uint32_t q = list[t];
                        const auto& sg = sig[q];
                        double H[64];
                        for (int k = 0; k < 64; ++k)
                            H[k] = sg[0] * G[0][k] + sg[1] * G[1][k] + sg[2] * G[2][k] + sg[3] * G[3][k] + sg[4] * G[4][k] + sg[5] * G[5][k];
                        double xe[8][3];
                        for (int b = 0; b < 8; ++b)
                            for (int d = 0; d < 3; ++d) xe[b][d] = x[3 * size_t(en[q][b]) + d];
                        for (int a = 0; a < 8; ++a) {
                            double acc[3] = {0, 0, 0};
                            for (int b = 0; b < 8; ++b)
                                for (int d = 0; d < 3; ++d) acc[d] += H[8 * a + b] * xe[b][d];
                            for (int d = 0; d < 3; ++d) y[3 * size_t(en[q][a]) + d] += acc[d];
                        }
                    }
                });
            applyMask(y);
        };
        auto applyK = [&](const std::vector<double>& x, std::vector<double>& y) {
            dA.upload(x);
            solver.apply(dA.data(), dB.data());
            dB.download(y.data());
        };
        const double rtol0 = solver.params().rtol;
        const int iter0 = solver.params().maxIter;
        solver.params().rtol = opt.solveRtol;
        solver.params().maxIter = std::max(iter0, 2000);
        auto solveK = [&](const std::vector<double>& rhs, std::vector<double>& x) {
            dA.upload(rhs);
            dB.upload(zero);
            solver.solve(dA.data(), dB.data());
            dB.download(x.data());
            applyMask(x);
        };

        // Lanczos on A = -K^-1 K_G, K-orthonormal basis Q.
        std::vector<std::vector<double>> Q;
        std::vector<double> v(n3), Kv(n3), gv(n3), w(n3), Kw(n3);
        std::mt19937_64 rng(20261130);
        std::normal_distribution<double> nd;
        for (size_t n = 0; n < nn; ++n)
            for (int a = 0; a < 3; ++a) v[3 * n + a] = rel.empty() ? 0.0 : nd(rng);
        applyMask(v);
        applyK(v, Kv);
        {
            const double b0 = std::sqrt(std::max(dotv(v, Kv), 1e-300));
            for (double& x : v) x /= b0;
        }
        Q.push_back(v);
        Eigen::MatrixXd H(opt.maxIter, opt.maxIter);
        H.setZero();
        double mu = 0;
        Eigen::VectorXd sBest;
        int m = 0;
        for (int j = 0; j < opt.maxIter; ++j) {
            applyKG(Q[size_t(j)], gv);
            for (int a = 0; a <= j; ++a) {
                const double hv = -dotv(Q[size_t(a)], gv);
                H(a, j) = hv;
                H(j, a) = hv;
            }
            m = j + 1;
            // Ritz values of the projected pencil.
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H.topLeftCorner(m, m));
            const int top = m - 1; // eigenvalues ascending
            mu = es.eigenvalues()(top);
            sBest = es.eigenvectors().col(top);
            for (double& x : gv) x = -x;
            solveK(gv, w);
            for (int pass = 0; pass < 2; ++pass) {
                applyK(w, Kw);
                for (int a = 0; a <= j; ++a) {
                    const double c = dotv(Kw, Q[size_t(a)]);
                    const std::vector<double>& qa = Q[size_t(a)];
                    for (size_t i = 0; i < n3; ++i) w[i] -= c * qa[i];
                }
            }
            applyK(w, Kw);
            const double beta = std::sqrt(std::max(dotv(w, Kw), 0.0));
            bc.iterations = m;
            bc.residual = mu > 0 ? std::abs(beta * sBest(top)) / mu : 1.0;
            if (mu > 0 && m >= 4 && bc.residual < opt.tol) { bc.converged = true; break; }
            if (!(beta > 1e-12 * std::sqrt(std::max(std::abs(mu), 1e-300)))) { bc.converged = mu > 0; break; } // invariant subspace
            if (j + 1 == opt.maxIter) break;
            for (double& x : w) x /= beta;
            Q.push_back(w);
        }
        solver.params().rtol = rtol0;
        solver.params().maxIter = iter0;
        if (mu > 0) {
            bc.factor = 1.0 / mu;
            // Mode shape: amplitude per node, then per voxel; where it moves most (nodes of voxels
            // at least half solid, so the flapping of near-empty surface voxels does not count).
            std::vector<double> y(n3, 0.0);
            for (int a = 0; a < m; ++a) {
                const double c = sBest(a);
                const std::vector<double>& qa = Q[size_t(a)];
                for (size_t i = 0; i < n3; ++i) y[i] += c * qa[i];
            }
            std::vector<double> amp(nn);
            for (size_t n = 0; n < nn; ++n) amp[n] = std::sqrt(y[3 * n] * y[3 * n] + y[3 * n + 1] * y[3 * n + 1] + y[3 * n + 2] * y[3 * n + 2]);
            double best = -1;
            size_t bestNode = 0;
            for (size_t q = 0; q < ne; ++q) {
                if (rel[q] < 0.5) continue;
                for (int c = 0; c < 8; ++c)
                    if (amp[size_t(en[q][c])] > best) { best = amp[size_t(en[q][c])]; bestNode = size_t(en[q][c]); }
            }
            if (best > 0) {
                const size_t gn = gridNode(bestNode), sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
                bc.at = {g.origin[0] + double(gn % sx) * g.h, g.origin[1] + double((gn / sx) % sy) * g.h, g.origin[2] + double(gn / (sx * sy)) * g.h};
                if (opt.keepMode) {
                    bc.mode.assign(g.numElems(), 0.0f);
                    for (size_t q = 0; q < ne; ++q) {
                        double a = 0;
                        for (int c = 0; c < 8; ++c) a += amp[size_t(en[q][c])];
                        bc.mode[gridElem(q)] = float(std::min(1.0, a / (8 * best)));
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
