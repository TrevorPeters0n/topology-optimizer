#include "solver.h"
#include "../core/ref_fe.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace topopt::gpu {

namespace {
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

namespace {
// Stored voxels and nodes of one level from its active-voxel flags. Fills the host lists and
// uploads the maps; leaves everything empty (identity) if every voxel is active.
void buildStorage(const Grid& g, const std::vector<uint8_t>& active, std::vector<int32_t>& elemAt, std::vector<int32_t>& elemOf,
                  std::vector<int32_t>& nodeAt) {
    elemAt.clear(); elemOf.clear(); nodeAt.clear();
    size_t na = 0;
    for (uint8_t a : active) na += a != 0;
    if (na == active.size()) return;
    elemOf.assign(active.size(), -1);
    for (size_t e = 0; e < active.size(); ++e)
        if (active[e]) { elemOf[e] = int32_t(elemAt.size()); elemAt.push_back(int32_t(e)); }
    std::vector<uint8_t> nodeOn(g.numNodes(), 0);
    for (int32_t e : elemAt) {
        const int i = int(e % g.nx), j = int((e / g.nx) % g.ny), k = int(e / (size_t(g.nx) * g.ny));
        for (int m = 0; m < 8; ++m) nodeOn[g.elemNode(i, j, k, m)] = 1;
    }
    for (size_t n = 0; n < nodeOn.size(); ++n) if (nodeOn[n]) nodeAt.push_back(int32_t(n));
}
} // namespace

void GpuSolver::setModulusH(const std::vector<real>& EhGrid) {
    Level& L = levels_[0];
    if (L.hElemAt.empty()) { L.Eh.upload(EhGrid); return; }
    std::vector<real> v(L.hElemAt.size());
    for (size_t s = 0; s < v.size(); ++s) v[s] = EhGrid[L.hElemAt[s]];
    L.Eh.upload(v);
}

GpuSolver::GpuSolver(const Grid& grid, double nu, SolverParams params, const std::vector<uint8_t>* activeElems) : params_(params) {
    ke_ = elementStiffness(nu);
    lmax_ = jacobiEigenBound(ke_);
    kdiag_ = ke_[0];
    for (int q = 0; q < 24; ++q)
        if (std::abs(ke_[q * 24 + q] - kdiag_) > 1e-12 * kdiag_) throw std::runtime_error("KE0 diagonal not uniform");
    setElementStiffness(ke_.data());

    // Level hierarchy: coarsen all three axes while possible (as before); if that stops with a
    // large coarsest level (a thin plate: one axis odd early), keep halving the axes that can.
    Grid g = grid;
    int halved = 7;
    double edge[3] = {1, 1, 1};
    for (int l = 0; l < params_.maxLevels; ++l) {
        Level L;
        L.grid = g;
        L.dims.nx = g.nx; L.dims.ny = g.ny; L.dims.nz = g.nz;
        L.dims.ke = l;
        L.dims.halved = halved;
        for (int a = 0; a < 3; ++a) L.edge[a] = edge[a];
        levels_.push_back(std::move(L));
        int next = 0;
        if (g.canCoarsen()) next = 7;
        else if (g.numDofs() > params_.semiCoarsenAbove) {
            const int n[3] = {g.nx, g.ny, g.nz};
            for (int a = 0; a < 3; ++a) if (n[a] % 2 == 0 && n[a] >= 2) next |= 1 << a;
        }
        if (!next) break;
        if (next & 1) { g.nx /= 2; edge[0] *= 2; }
        if (next & 2) { g.ny /= 2; edge[1] *= 2; }
        if (next & 4) { g.nz /= 2; edge[2] *= 2; }
        g.h *= 2;
        halved = next;
    }
    // Element matrices: a level whose elements are cubes uses KE0 with Eh = mean E * h * edge (the
    // original rediscretization, bit for bit); a box level uses keBox(edge) / scale with scale = its
    // longest edge, so Eh keeps the same meaning (mean E * h * scale).
    for (size_t l = 0; l < levels_.size(); ++l) {
        Level& L = levels_[l];
        const bool cube = L.edge[0] == L.edge[1] && L.edge[1] == L.edge[2];
        L.scale = std::max({L.edge[0], L.edge[1], L.edge[2]});
        if (cube) {
            L.ke = ke_;
        } else {
            L.ke = elementStiffnessBox(nu, L.edge[0], L.edge[1], L.edge[2]);
            for (double& v : L.ke) v /= L.scale;
        }
        L.lmax = cube ? lmax_ : jacobiEigenBound(L.ke);
        for (int a = 0; a < 3; ++a) {
            L.kdiag[a] = L.ke[a * 24 + a];
            for (int m = 0; m < 8; ++m)
                if (std::abs(L.ke[(3 * m + a) * 25] - L.kdiag[a]) > 1e-12 * L.kdiag[a]) throw std::runtime_error("element diagonal not uniform per axis");
        }
        if (l > 0) setElementStiffness(L.ke.data(), int(l));
    }
    const Grid& gc = levels_.back().grid;
    if (gc.numDofs() > params_.maxCoarseDofs)
        throw std::runtime_error("GpuSolver: coarsest level has " + std::to_string(gc.numDofs()) +
                                 " dofs; grid dimensions must be divisible by a higher power of two");

    // Storage per level: the fine level from activeElems, each coarse voxel if any child is stored.
    std::vector<uint8_t> active = activeElems ? *activeElems : std::vector<uint8_t>(grid.numElems(), 1);
    if (active.size() != grid.numElems()) throw std::runtime_error("GpuSolver: activeElems has the wrong size");
    for (size_t l = 0; l < levels_.size(); ++l) {
        Level& L = levels_[l];
        const Grid& g = L.grid;
        if (l > 0) {
            const Grid& f = levels_[l - 1].grid;
            std::vector<uint8_t> ca(g.numElems(), 0);
            const int hb = L.dims.halved;
            for (int k = 0; k < f.nz; ++k)
                for (int j = 0; j < f.ny; ++j)
                    for (int i = 0; i < f.nx; ++i)
                        if (active[f.elem(i, j, k)]) ca[g.elem((hb & 1) ? i / 2 : i, (hb & 2) ? j / 2 : j, (hb & 4) ? k / 2 : k)] = 1;
            active.swap(ca);
        }
        std::vector<int32_t> elemOf;
        buildStorage(g, active, L.hElemAt, elemOf, L.hNodeAt);
        if (!L.hElemAt.empty()) {
            std::vector<int32_t> nodeOf(g.numNodes(), -1);
            for (size_t q = 0; q < L.hNodeAt.size(); ++q) nodeOf[L.hNodeAt[q]] = int32_t(q);
            L.elemAt.resize(L.hElemAt.size()); L.elemAt.upload(L.hElemAt);
            L.elemOf.resize(elemOf.size()); L.elemOf.upload(elemOf);
            L.nodeAt.resize(L.hNodeAt.size()); L.nodeAt.upload(L.hNodeAt);
            L.nodeOf.resize(nodeOf.size()); L.nodeOf.upload(nodeOf);
            L.dims.nodeOf = L.nodeOf.data(); L.dims.nodeAt = L.nodeAt.data();
            L.dims.elemOf = L.elemOf.data(); L.dims.elemAt = L.elemAt.data();
            L.dims.storedNodes = (long long)L.hNodeAt.size();
            L.dims.storedElems = (long long)L.hElemAt.size();
            if (l == 0) L.hElemOf = std::move(elemOf);
        }
    }
    for (size_t l = 0; l < levels_.size(); ++l) {
        Level& L = levels_[l];
        const size_t nn = size_t(L.dims.nodes()), ne = size_t(L.dims.elems());
        L.Eh.resize(ne);
        L.invDiag.resize(nn);
        L.userMask.resize(L.grid.numNodes());
        L.effMask.resize(nn);
        const bool coarsest = (l + 1 == levels_.size());
        if (l > 0) { L.x.resize(3 * nn); L.b.resize(3 * nn); }
        if (!coarsest) {
            L.r.resize(3 * nn); L.d.resize(3 * nn);
            setZero(3 * nn, L.d.data());
        }
    }
    const size_t nd = 3 * size_t(levels_[0].dims.nodes());
    r_.resize(nd); p_.resize(nd); q_.resize(nd); rf_.resize(nd); z_.resize(nd);
    pf_.resize(nd); qf_.resize(nd); df_.resize(nd);
    hostB_.resize(gc.numDofs());
    hostX_.resize(gc.numDofs());
}

GpuSolver::~GpuSolver() = default;

void GpuSolver::setup() {
    const double t0 = now();
    for (size_t l = 0; l < levels_.size(); ++l) {
        Level& L = levels_[l];
        if (l > 0) {
            Level& F = levels_[l - 1];
            // factor = (scale_c / scale_f) / (number of children): 2 / 8 = 1/4 for full coarsening.
            const int nch = ((L.dims.halved & 1) ? 2 : 1) * ((L.dims.halved & 2) ? 2 : 1) * ((L.dims.halved & 4) ? 2 : 1);
            coarsenEh(F.dims, L.dims, real((L.scale / F.scale) / nch), F.Eh.data(), L.Eh.data());
            if (masksDirty_) coarsenMask(F.dims, L.dims, F.userMask.data(), L.userMask.data());
        }
        buildDiag(L.dims, L.Eh.data(), L.userMask.data(), real(L.kdiag[0]), L.effMask.data(), L.invDiag.data());
    }
    masksDirty_ = false;
    // Coarsest level: assemble + factorize on the CPU in double.
    // (The coarsest level is assembled on its whole grid: stored values are scattered back, the
    // nodes that are not stored are fixed, which is what they are in the operator anyway.)
    Level& C = levels_.back();
    const std::vector<real> EhR = C.Eh.download();
    const std::vector<uint8_t> maskS = C.effMask.download();
    std::vector<double> Eh(C.grid.numElems(), 0.0);
    std::vector<uint8_t> mask(C.grid.numNodes(), uint8_t(7));
    if (C.hElemAt.empty()) {
        Eh.assign(EhR.begin(), EhR.end());
        mask = maskS;
    } else {
        for (size_t q = 0; q < C.hElemAt.size(); ++q) Eh[C.hElemAt[q]] = EhR[q];
        for (size_t q = 0; q < C.hNodeAt.size(); ++q) mask[C.hNodeAt[q]] = maskS[q];
    }
    coarse_.reset(new RefFE(C.grid, C.ke, Eh, mask));
    setupSeconds_ = now() - t0;
}

void GpuSolver::smooth(Level& L, const real* b, real* x, bool zeroInit) {
    const double lmin = L.lmax / params_.chebRatio;
    const double theta = 0.5 * (L.lmax + lmin), delta = 0.5 * (L.lmax - lmin);
    const double sigma = theta / delta;
    double rho = 1.0 / sigma;
    const size_t nn = size_t(L.dims.nodes());
    // invDiag holds 1 / (kdiag_x * sum Eh); the y and z diagonals differ on box levels.
    const real sx = 1, sy = real(L.kdiag[0] / L.kdiag[1]), sz = real(L.kdiag[0] / L.kdiag[2]);
    // Steps are fused with their residual product (applyKCheb), alternating the
    // iterate between x and L.r (free during smoothing); the first step is done unfused when that
    // leaves an even number of fused steps, so the result always ends in x. Same arithmetic as
    // applyK + chebUpdate.
    const int fused = params_.chebDegree - 1;
    real* cur = x;
    real* other = L.r.data();
    auto fusedStep = [&](real c1, real c2, int mode) {
        applyKCheb(L.dims, L.Eh.data(), L.effMask.data(), cur, b, L.invDiag.data(), L.d.data(), other, c1, c2, mode, sx, sy, sz);
        std::swap(cur, other);
    };
    int it = 1;
    if (zeroInit) {
        chebUpdate(nn, L.invDiag.data(), b, L.d.data(), x, 0, real(1.0 / theta), 1, sx, sy, sz);
    } else if (params_.chebDegree % 2 == 0) { // all deg steps fused
        fusedStep(0, real(1.0 / theta), 2);
    } else {
        applyK<real>(L.dims, L.Eh.data(), L.effMask.data(), x, b, L.r.data());
        chebUpdate(nn, L.invDiag.data(), L.r.data(), L.d.data(), x, 0, real(1.0 / theta), 2, sx, sy, sz);
    }
    if (zeroInit && fused % 2 == 1) { // keep an even number of fused steps
        applyK<real>(L.dims, L.Eh.data(), L.effMask.data(), x, b, L.r.data());
        const double rhoNew = 1.0 / (2.0 * sigma - rho);
        chebUpdate(nn, L.invDiag.data(), L.r.data(), L.d.data(), x, real(rhoNew * rho), real(2.0 * rhoNew / delta), 0, sx, sy, sz);
        rho = rhoNew;
        ++it;
    }
    for (; it < params_.chebDegree; ++it) {
        const double rhoNew = 1.0 / (2.0 * sigma - rho);
        fusedStep(real(rhoNew * rho), real(2.0 * rhoNew / delta), 0);
        rho = rhoNew;
    }
    if (cur != x) throw std::logic_error("GpuSolver::smooth: odd number of fused steps");
}

void GpuSolver::vcycle(int l, const real* b, real* x) {
    Level& L = levels_[l];
    if (l + 1 == int(levels_.size())) {
        const size_t nd = L.grid.numDofs();
        const size_t ns = 3 * size_t(L.dims.nodes());
        std::vector<real> sb(ns), sx(ns);
        deviceDownload(sb.data(), b, ns * sizeof(real));
        // grid-ordered right-hand side (zero at nodes that are not stored)
        auto toGrid = [&](const std::vector<real>& in, auto& out) {
            std::fill(out.begin(), out.end(), 0);
            if (L.hNodeAt.empty()) { for (size_t q = 0; q < ns; ++q) out[q] = in[q]; return; }
            for (size_t q = 0; q < L.hNodeAt.size(); ++q)
                for (int a = 0; a < 3; ++a) out[3 * size_t(L.hNodeAt[q]) + a] = in[3 * q + a];
        };
        auto fromGrid = [&](const auto& in, std::vector<real>& out) {
            if (L.hNodeAt.empty()) { for (size_t q = 0; q < ns; ++q) out[q] = real(in[q]); return; }
            for (size_t q = 0; q < L.hNodeAt.size(); ++q)
                for (int a = 0; a < 3; ++a) out[3 * q + a] = real(in[3 * size_t(L.hNodeAt[q]) + a]);
        };
#ifdef TOPOPT_DOUBLE
        std::vector<double> tb(nd);
        toGrid(sb, tb);
        const std::vector<double> tx = coarse_->solve(tb);
        fromGrid(tx, sx);
#else
        toGrid(sb, hostB_);
        coarse_->solve(hostB_.data(), hostX_.data());
        fromGrid(hostX_, sx);
#endif
        deviceUpload(x, sx.data(), ns * sizeof(real));
        return;
    }
    Level& N = levels_[l + 1];
    smooth(L, b, x, true);
    applyK<real>(L.dims, L.Eh.data(), L.effMask.data(), x, b, L.r.data());
    restrictResidual(L.dims, N.dims, L.r.data(), N.effMask.data(), N.b.data());
    vcycle(l + 1, N.b.data(), N.x.data());
    prolongAdd(L.dims, N.dims, N.x.data(), L.effMask.data(), x);
    smooth(L, b, x, false);
}

void GpuSolver::apply(const double* x, double* y) {
    Level& L = levels_[0];
    applyK<double>(L.dims, L.Eh.data(), L.effMask.data(), x, nullptr, y);
}

// Mixed-precision iterative refinement (THEORY 3.7). The residual r = f - K u is computed in
// double; the correction K d = r is solved by CG in float32 (operator, vectors and the V-cycle),
// and u += d in double. Repeated until the double residual meets rtol, so the answer is as
// accurate as a double CG; the float32 operator is about 15 x cheaper on GPUs with slow double
// arithmetic (a laptop RTX 3050: 0.6 ms against 9.2 ms per product on 3.4 M dofs).
SolveStats GpuSolver::solve(const double* f, double* u) {
    if (!coarse_) throw std::runtime_error("GpuSolver::solve called before setup()");
    SolveStats st;
    const double t0 = now();
    Level& L = levels_[0];
    const size_t nn = size_t(L.dims.nodes()), nd = 3 * nn;

    convert(nd, f, q_.data()); // q_ = masked load for the whole solve
    maskVector(nn, L.effMask.data(), q_.data());
    const double normF = std::sqrt(dot(nd, q_.data(), q_.data()));
    if (normF == 0.0) {
        setZero(nd, u);
        st.converged = true;
        st.seconds = now() - t0;
        return st;
    }
    maskVector(nn, L.effMask.data(), u);
    double rel = 1;
    for (int pass = 0;; ++pass) {
        applyK<double>(L.dims, L.Eh.data(), L.effMask.data(), u, q_.data(), r_.data()); // r = f - K u
        rel = std::sqrt(dot(nd, r_.data(), r_.data())) / normF;
        if (!std::isfinite(rel)) { // unusable warm start: restart from zero
            setZero(nd, u);
            convert(nd, q_.data(), r_.data());
            rel = 1.0;
        }
        if (params_.verbose) std::printf("    refinement %d: true rel.res %.3e\n", pass, rel);
        if (rel <= params_.rtol || st.iters >= params_.maxIter || pass >= 8) break;
        // Inner CG in float32 on K d = r, d = 0, to the residual reduction that reaches rtol (at
        // least 1e-4: measured best on the bar-hook bracket (1e-6: 8 % more inner iterations); the next pass corrects the rest).
        const double target = std::max(0.3 * params_.rtol / rel, 1e-4);
        convert(nd, r_.data(), rf_.data());
        setZero(nd, df_.data());
        const double r0 = std::sqrt(dot(nd, rf_.data(), rf_.data()));
        double rin = r0, rzOld = 0;
        for (int k = 0; rin > target * r0 && st.iters < params_.maxIter; ++k) {
            vcycle(0, rf_.data(), z_.data());
            const double rz = dot(nd, rf_.data(), z_.data());
            if (k == 0) convert(nd, z_.data(), pf_.data());
            else xpay(nd, z_.data(), rz / rzOld, pf_.data());
            rzOld = rz;
            applyK<real>(L.dims, L.Eh.data(), L.effMask.data(), pf_.data(), nullptr, qf_.data());
            const double pq = dot(nd, pf_.data(), qf_.data());
            if (!(pq > 0.0) || !std::isfinite(rz)) break; // breakdown
            const double alpha = rz / pq;
            axpy(nd, alpha, pf_.data(), df_.data());
            axpy(nd, -alpha, qf_.data(), rf_.data());
            rin = std::sqrt(dot(nd, rf_.data(), rf_.data()));
            ++st.iters;
            if (params_.verbose) std::printf("    pcg %3d  inner rel.res %.3e\n", st.iters, rin / r0);
        }
        axpy(nd, 1.0, df_.data(), u);
    }
    st.relRes = rel;
    st.trueRelRes = rel; // computed from scratch in double above
    st.converged = rel <= params_.rtol;
    st.seconds = now() - t0;
    return st;
}

SolveStats GpuSolver::solve(const std::vector<double>& f, std::vector<double>& u) {
    const size_t nd = grid().numDofs();
    const std::vector<int32_t>& at = levels_[0].hNodeAt;
    if (u.size() != nd) u.assign(nd, 0.0);
    const size_t ns = 3 * storedNodes();
    std::vector<double> fs(ns), us(ns);
    for (size_t q = 0; q < ns / 3; ++q)
        for (int a = 0; a < 3; ++a) {
            const size_t gq = 3 * (at.empty() ? q : size_t(at[q])) + a;
            fs[3 * q + a] = f[gq]; us[3 * q + a] = u[gq];
        }
    DeviceBuffer<double> fd(ns), ud(ns);
    fd.upload(fs);
    ud.upload(us);
    SolveStats st = solve(fd.data(), ud.data());
    ud.download(us.data());
    std::fill(u.begin(), u.end(), 0.0);
    for (size_t q = 0; q < ns / 3; ++q)
        for (int a = 0; a < 3; ++a) u[3 * (at.empty() ? q : size_t(at[q])) + a] = us[3 * q + a];
    return st;
}

} // namespace topopt::gpu
