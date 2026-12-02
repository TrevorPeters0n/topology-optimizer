// Buckling model on the solver's stored voxels (THEORY 17.28, 17.32). See buckling_model.h.
#include "buckling_model.h"
#include "../core/parallel.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace topopt::gpu {
namespace {

struct ScopedSeconds {
    double& acc;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit ScopedSeconds(double& a) : acc(a) {}
    ~ScopedSeconds() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

using M8 = std::array<double, 64>;

// Unit-cube integrals of products of the trilinear shape-function gradients,
//   G_k(a, b) = int d_i N_a d_j N_b  over [0,1]^3,
// per stress component in Voigt order (xx, yy, zz, xy, yz, zx; a shear component takes both i-j
// and j-i). For a cube of edge h and constant stress s the geometric stiffness between nodes a and
// b is h * sum_k s_k G_k(a, b) times the 3x3 identity. 2x2x2 Gauss is exact.
const std::array<M8, 6>& geometricUnit() {
    static const std::array<M8, 6> G = [] {
        std::array<M8, 6> R{};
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
                    R[0][8 * a + b] += w * A[0] * B[0];
                    R[1][8 * a + b] += w * A[1] * B[1];
                    R[2][8 * a + b] += w * A[2] * B[2];
                    R[3][8 * a + b] += w * (A[0] * B[1] + A[1] * B[0]);
                    R[4][8 * a + b] += w * (A[1] * B[2] + A[2] * B[1]);
                    R[5][8 * a + b] += w * (A[2] * B[0] + A[0] * B[2]);
                }
        }
        return R;
    }();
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

void axpy(double c, const std::vector<double>& x, std::vector<double>& y) {
    parallelFor(y.size(), parallelThreads(y.size()), [&](size_t lo, size_t hi, int) {
        for (size_t i = lo; i < hi; ++i) y[i] += c * x[i];
    });
}

// The per-voxel 6-vector c_k = phi_e^T (G_k x I3) phi_e.
inline void modeProducts(const std::vector<double>& phi, const std::array<int32_t, 8>& en, double c[6]) {
    const std::array<M8, 6>& G = geometricUnit();
    double pe[8][3];
    for (int b = 0; b < 8; ++b)
        for (int d = 0; d < 3; ++d) pe[b][d] = phi[3 * size_t(en[b]) + d];
    double P[64];
    for (int a = 0; a < 8; ++a)
        for (int b = 0; b < 8; ++b) P[8 * a + b] = pe[a][0] * pe[b][0] + pe[a][1] * pe[b][1] + pe[a][2] * pe[b][2];
    for (int k = 0; k < 6; ++k) {
        double s = 0;
        for (int i = 0; i < 64; ++i) s += G[k][i] * P[i];
        c[k] = s;
    }
}

} // namespace

BucklingModel::BucklingModel(GpuSolver& solver, const Material& m) : solver_(solver), g_(solver.grid()) {
    lambdaL_ = m.E * m.nu / ((1 + m.nu) * (1 - 2 * m.nu));
    muL_ = m.E / (2 * (1 + m.nu));
    nn_ = solver.storedNodes();
    ne_ = solver.storedElems();
    nodeAt_ = solver.nodeList();
    elemAt_ = solver.elemList();
    std::vector<int32_t> nodeOf;
    if (!nodeAt_.empty()) {
        nodeOf.assign(g_.numNodes(), -1);
        for (size_t q = 0; q < nodeAt_.size(); ++q) nodeOf[size_t(nodeAt_[q])] = int32_t(q);
    }
    en_.resize(ne_);
    for (size_t q = 0; q < ne_; ++q) {
        const size_t e = gridElem(q);
        const int ei = int(e % size_t(g_.nx)), ej = int((e / size_t(g_.nx)) % size_t(g_.ny)), ek = int(e / (size_t(g_.nx) * size_t(g_.ny)));
        for (int c = 0; c < 8; ++c) {
            const size_t gn = g_.elemNode(ei, ej, ek, c);
            const int64_t sn = nodeOf.empty() ? int64_t(gn) : int64_t(nodeOf[gn]);
            if (sn < 0) throw std::runtime_error("BucklingModel: element node is not stored");
            en_[q][c] = int32_t(sn);
        }
        colour_[size_t((ei & 1) | ((ej & 1) << 1) | ((ek & 1) << 2))].push_back(uint32_t(q));
    }
    relG_.assign(ne_, 0.0);
    sig0_.assign(ne_, {0, 0, 0, 0, 0, 0});
    mask_.assign(nn_, 0);
    dA_.resize(3 * nn_);
    dB_.resize(3 * nn_);
}

void BucklingModel::setState(const std::vector<double>& u, const std::vector<double>& relG, double voidBelow) {
    ScopedSeconds ts(timing_.state);
    if (u.size() != 3 * nn_ || relG.size() != ne_) throw std::runtime_error("BucklingModel::setState: wrong sizes");
    const double f = 0.25 / g_.h, h = g_.h;
    parallelFor(ne_, parallelThreads(ne_), [&](size_t lo, size_t hi, int) {
        for (size_t q = lo; q < hi; ++q) {
            relG_[q] = relG[q] >= voidBelow ? relG[q] : 0.0;
            if (relG_[q] == 0.0) { sig0_[q] = {0, 0, 0, 0, 0, 0}; continue; }
            double exx = 0, eyy = 0, ezz = 0, gxy = 0, gyz = 0, gzx = 0;
            for (int c = 0; c < 8; ++c) {
                const size_t nb = size_t(en_[q][c]);
                const double ux = u[3 * nb], uy = u[3 * nb + 1], uz = u[3 * nb + 2];
                const double sx = (c & 1) ? 1.0 : -1.0, sy = ((c >> 1) & 1) ? 1.0 : -1.0, sz = (c >> 2) ? 1.0 : -1.0;
                exx += sx * ux; eyy += sy * uy; ezz += sz * uz;
                gxy += sy * ux + sx * uy; gyz += sz * uy + sy * uz; gzx += sx * uz + sz * ux;
            }
            exx *= f; eyy *= f; ezz *= f; gxy *= f; gyz *= f; gzx *= f;
            const double tr = exx + eyy + ezz;
            sig0_[q] = {h * (lambdaL_ * tr + 2 * muL_ * exx), h * (lambdaL_ * tr + 2 * muL_ * eyy), h * (lambdaL_ * tr + 2 * muL_ * ezz),
                        h * muL_ * gxy, h * muL_ * gyz, h * muL_ * gzx};
        }
    });
}

void BucklingModel::loadMask() { deviceDownload(mask_.data(), solver_.effectiveMask(), nn_); }

void BucklingModel::applyMask(std::vector<double>& v) const {
    for (size_t n = 0; n < nn_; ++n)
        if (mask_[n])
            for (int a = 0; a < 3; ++a)
                if (mask_[n] & (1u << a)) v[3 * n + a] = 0;
}

void BucklingModel::applyKG(const std::vector<double>& x, std::vector<double>& y) const {
    ScopedSeconds ts(timing_.applyKG);
    const std::array<M8, 6>& G = geometricUnit();
    std::fill(y.begin(), y.end(), 0.0);
    for (const auto& list : colour_)
        parallelFor(list.size(), parallelThreads(list.size()), [&](size_t lo, size_t hi, int) {
            for (size_t t = lo; t < hi; ++t) {
                const uint32_t q = list[t];
                const double r = relG_[q];
                if (r == 0.0) continue;
                const auto& s = sig0_[q];
                double H[64];
                for (int k = 0; k < 64; ++k) H[k] = r * (s[0] * G[0][k] + s[1] * G[1][k] + s[2] * G[2][k] + s[3] * G[3][k] + s[4] * G[4][k] + s[5] * G[5][k]);
                double xe[8][3];
                for (int b = 0; b < 8; ++b)
                    for (int d = 0; d < 3; ++d) xe[b][d] = x[3 * size_t(en_[q][b]) + d];
                for (int a = 0; a < 8; ++a) {
                    double acc[3] = {0, 0, 0};
                    for (int b = 0; b < 8; ++b)
                        for (int d = 0; d < 3; ++d) acc[d] += H[8 * a + b] * xe[b][d];
                    for (int d = 0; d < 3; ++d) y[3 * size_t(en_[q][a]) + d] += acc[d];
                }
            }
        });
    applyMask(y);
}

void BucklingModel::applyK(const std::vector<double>& x, std::vector<double>& y) {
    ScopedSeconds ts(timing_.applyK);
    dA_.upload(x);
    solver_.apply(dA_.data(), dB_.data());
    dB_.download(y.data());
}

void BucklingModel::solveK(const std::vector<double>& rhs, std::vector<double>& x, double rtol, int* iters, bool guess) {
    ScopedSeconds ts(timing_.solve);
    ++timing_.solves;
    const double rtol0 = solver_.params().rtol;
    const int iter0 = solver_.params().maxIter;
    solver_.params().rtol = rtol;
    solver_.params().maxIter = std::max(iter0, 2000);
    std::vector<double> r = rhs;
    applyMask(r);
    dA_.upload(r);
    if (!guess || x.size() != r.size()) x.assign(r.size(), 0.0);
    applyMask(x);
    dB_.upload(x);
    const SolveStats st = solver_.solve(dA_.data(), dB_.data());
    dB_.download(x.data());
    applyMask(x);
    solver_.params().rtol = rtol0;
    solver_.params().maxIter = iter0;
    if (iters) *iters += st.iters;
}

std::vector<BucklingMode> BucklingModel::lanczos(const LanczosOptions& opt, const std::vector<double>* start, int* steps, int* solveIters) {
    const size_t n3 = 3 * nn_;
    std::vector<std::vector<double>> Q;
    std::vector<double> v(n3), Kv(n3), gv(n3), w(n3), Kw(n3);
    if (start && start->size() == n3) {
        v = *start;
    } else {
        std::mt19937_64 rng(20261130);
        std::normal_distribution<double> nd;
        for (double& x : v) x = nd(rng);
    }
    applyMask(v);
    applyK(v, Kv);
    const double b0 = std::sqrt(std::max(dotv(v, Kv), 0.0));
    std::vector<BucklingMode> out;
    if (!(b0 > 0)) return out;
    for (double& x : v) x /= b0;
    Q.push_back(v);
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(opt.maxIter, opt.maxIter);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
    std::vector<double> res;
    int m = 0;
    double betaLast = 0;
    for (int j = 0; j < opt.maxIter; ++j) {
        applyKG(Q[size_t(j)], gv);
        for (int a = 0; a <= j; ++a) {
            const double hv = -dotv(Q[size_t(a)], gv);
            H(a, j) = hv;
            H(j, a) = hv;
        }
        m = j + 1;
        es.compute(H.topLeftCorner(m, m));
        for (double& x : gv) x = -x;
        solveK(gv, w, opt.solveRtol, solveIters);
        for (int pass = 0; pass < 2; ++pass) {
            applyK(w, Kw);
            for (int a = 0; a <= j; ++a) axpy(-dotv(Kw, Q[size_t(a)]), Q[size_t(a)], w);
        }
        applyK(w, Kw);
        betaLast = std::sqrt(std::max(dotv(w, Kw), 0.0));
        // Residual estimates of the wanted (largest positive) Ritz values.
        bool done = m >= std::max(4, opt.modes + 2);
        int found = 0;
        for (int r = m - 1; r >= 0 && found < opt.modes; --r) {
            const double mu = es.eigenvalues()(r);
            if (!(mu > 0)) { break; }
            ++found;
            if (std::abs(betaLast * es.eigenvectors()(m - 1, r)) / mu >= opt.tol) done = false;
        }
        if (found == 0) done = false;
        if (done) break;
        if (!(betaLast > 1e-12 * std::max(1e-300, std::abs(es.eigenvalues()(m - 1))))) break; // invariant subspace
        if (j + 1 == opt.maxIter) break;
        for (double& x : w) x /= betaLast;
        Q.push_back(w);
    }
    if (steps) *steps = m;
    for (int r = m - 1; r >= 0 && int(out.size()) < opt.modes; --r) {
        const double mu = es.eigenvalues()(r);
        if (!(mu > 0)) break;
        BucklingMode bm;
        bm.mu = mu;
        bm.residual = std::abs(betaLast * es.eigenvectors()(m - 1, r)) / mu;
        bm.phi.assign(n3, 0.0);
        for (int a = 0; a < m; ++a) axpy(es.eigenvectors()(a, r), Q[size_t(a)], bm.phi);
        out.push_back(std::move(bm));
    }
    return out;
}

std::vector<BucklingMode> BucklingModel::refine(const std::vector<BucklingMode>& X, std::vector<std::vector<double>>& prevY, double solveRtol,
                                                int* solveIters) {
    const size_t n3 = 3 * nn_, k = X.size();
    std::vector<std::vector<double>> V;
    std::vector<double> t(n3);
    prevY.resize(k);
    for (size_t j = 0; j < k; ++j) {
        V.push_back(X[j].phi);
        applyKG(X[j].phi, t);
        for (double& x : t) x = -x;
        // Initial guess mu_j X_j: exact for an eigenvector, and unlike the last solve it keeps the
        // order and sign of this step's modes (Ritz vectors may swap or flip between steps).
        prevY[j].assign(n3, 0.0);
        axpy(X[j].mu, X[j].phi, prevY[j]);
        solveK(t, prevY[j], solveRtol, solveIters, true);
        V.push_back(prevY[j]);
    }
    // K-orthonormalise (twice), dropping dependent vectors.
    std::vector<std::vector<double>> Q, KQ;
    std::vector<double> kv(n3);
    for (auto& v : V) {
        applyMask(v);
        for (int pass = 0; pass < 2; ++pass) {
            applyK(v, kv);
            for (size_t a = 0; a < Q.size(); ++a) axpy(-dotv(kv, Q[a]), Q[a], v);
        }
        applyK(v, kv);
        const double nrm = std::sqrt(std::max(dotv(v, kv), 0.0));
        if (!(nrm > 1e-10)) continue;
        for (double& x : v) x /= nrm;
        for (double& x : kv) x /= nrm;
        Q.push_back(v);
        KQ.push_back(kv);
    }
    const size_t m = Q.size();
    Eigen::MatrixXd Hm(m, m);
    for (size_t b = 0; b < m; ++b) {
        applyKG(Q[b], t);
        for (size_t a = 0; a < m; ++a) Hm(a, b) = -dotv(Q[a], t);
    }
    Hm = 0.5 * (Hm + Hm.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hm);
    std::vector<BucklingMode> out;
    for (int r = int(m) - 1; r >= 0 && out.size() < k; --r) {
        const double mu = es.eigenvalues()(r);
        if (!(mu > 0)) break;
        BucklingMode bm;
        bm.mu = mu;
        bm.residual = 0; // not estimated
        bm.phi.assign(n3, 0.0);
        for (size_t a = 0; a < m; ++a) axpy(es.eigenvectors()(int(a), r), Q[a], bm.phi);
        out.push_back(std::move(bm));
    }
    return out;
}

void BucklingModel::geometricEnergy(const std::vector<double>& phi, std::vector<double>& out) const {
    out.assign(ne_, 0.0);
    parallelFor(ne_, parallelThreads(ne_), [&](size_t lo, size_t hi, int) {
        for (size_t q = lo; q < hi; ++q) {
            const auto& s = sig0_[q];
            if (relG_[q] == 0.0) continue;
            double c[6];
            modeProducts(phi, en_[q], c);
            out[q] = s[0] * c[0] + s[1] * c[1] + s[2] * c[2] + s[3] * c[3] + s[4] * c[4] + s[5] * c[5];
        }
    });
}

void BucklingModel::adjointLoad(const std::vector<double>& phi, std::vector<double>& out) const {
    // phi^T(-K_G)phi = -sum_e relG_e sum_k sigma0_k(u_e) c_k, sigma0 = h D B0 u_e (centroid). Its
    // gradient in u: -sum_e relG_e h B0^T D c (D symmetric; shear components with engineering
    // strains, so the shear c's pair with mu * gamma).
    out.assign(3 * nn_, 0.0);
    const double f = 0.25 / g_.h, h = g_.h;
    for (const auto& list : colour_)
        parallelFor(list.size(), parallelThreads(list.size()), [&](size_t lo, size_t hi, int) {
            for (size_t t = lo; t < hi; ++t) {
                const uint32_t q = list[t];
                const double r = relG_[q];
                if (r == 0.0) continue;
                double c[6];
                modeProducts(phi, en_[q], c);
                const double tr = c[0] + c[1] + c[2];
                const double tt[6] = {lambdaL_ * tr + 2 * muL_ * c[0], lambdaL_ * tr + 2 * muL_ * c[1], lambdaL_ * tr + 2 * muL_ * c[2],
                                      muL_ * c[3], muL_ * c[4], muL_ * c[5]};
                const double k = -r * h * f;
                for (int cn = 0; cn < 8; ++cn) {
                    const double sx = (cn & 1) ? 1.0 : -1.0, sy = ((cn >> 1) & 1) ? 1.0 : -1.0, sz = (cn >> 2) ? 1.0 : -1.0;
                    const size_t nb = size_t(en_[q][cn]);
                    out[3 * nb] += k * (sx * tt[0] + sy * tt[3] + sz * tt[5]);
                    out[3 * nb + 1] += k * (sy * tt[1] + sx * tt[3] + sz * tt[4]);
                    out[3 * nb + 2] += k * (sz * tt[2] + sy * tt[4] + sx * tt[5]);
                }
            }
        });
    applyMask(out);
}

} // namespace topopt::gpu
