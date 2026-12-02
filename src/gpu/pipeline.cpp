#include "pipeline.h"
#include "../core/length_scale.h"
#include "../core/rigid.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace topopt::gpu {

template <class T> std::vector<T> Pipeline::toStored(const std::vector<T>& v) const {
    const std::vector<int32_t>& at = solver_->elemList();
    if (at.empty()) return v;
    std::vector<T> out(at.size());
    for (size_t q = 0; q < at.size(); ++q) out[q] = v[at[q]];
    return out;
}
template <class T> std::vector<T> Pipeline::toGrid(const std::vector<T>& v) const {
    const std::vector<int32_t>& at = solver_->elemList();
    if (at.empty()) return v;
    std::vector<T> out(gne_, T(0));
    for (size_t q = 0; q < at.size(); ++q) out[at[q]] = v[q];
    return out;
}
std::vector<double> Pipeline::dofsToStored(const std::vector<double>& v) const {
    const std::vector<int32_t>& at = solver_->nodeList();
    if (at.empty()) return v;
    std::vector<double> out(3 * at.size());
    for (size_t q = 0; q < at.size(); ++q)
        for (int a = 0; a < 3; ++a) out[3 * q + a] = v[3 * size_t(at[q]) + a];
    return out;
}
std::vector<double> Pipeline::dofsToGrid(const std::vector<double>& v) const {
    const std::vector<int32_t>& at = solver_->nodeList();
    if (at.empty()) return v;
    std::vector<double> out(3 * gnn_, 0.0);
    for (size_t q = 0; q < at.size(); ++q)
        for (int a = 0; a < 3; ++a) out[3 * size_t(at[q]) + a] = v[3 * q + a];
    return out;
}
std::vector<real> Pipeline::dense(const real* dev) const {
    std::vector<real> v(ne_);
    deviceDownload(v.data(), dev, ne_ * sizeof(real));
    return toGrid(v);
}
long long Pipeline::storedIndex(size_t e) const {
    const std::vector<int32_t>& of = solver_->elemIndex();
    return of.empty() ? (long long)e : (long long)of[e];
}
std::vector<double> Pipeline::displacement(int loadCase) const { return dofsToGrid(u_[loadCase].download()); }

Pipeline::Pipeline(const Problem& problem, const OptSettings& settings) : prob_(problem), set_(settings) {
    const Grid& g = prob_.grid;
    gne_ = g.numElems();
    gnn_ = g.numNodes();
    if (prob_.cls.size() != gne_) throw std::runtime_error("Pipeline: element class array has wrong size");
    for (uint8_t c : prob_.cls) nInPart_ += (c != Outside);
    if (nInPart_ == 0) throw std::runtime_error("Pipeline: design space is empty");
    R_ = real(set_.rmin / g.h);
    if (R_ <= real(0)) R_ = real(1e-3); // radius <= 1 voxel: the weight is non-zero only on the voxel itself (no filtering)

    SolverParams sp;
    sp.rtol = set_.solverRtol;
    sp.maxIter = set_.solverMaxIter;
    // Only the part is stored on the GPU: outside voxels have no stiffness and no unknowns.
    // (Void design voxels keep E_min and stay in the system.)
    std::vector<uint8_t> active(gne_);
    for (size_t e = 0; e < gne_; ++e) active[e] = prob_.cls[e] != Outside;
    solver_.reset(new GpuSolver(g, prob_.material.nu, sp, &active));
    dims_ = solver_->fineDims();
    ne_ = solver_->storedElems();
    nn_ = solver_->storedNodes();

    cls_.resize(ne_); cls_.upload(toStored(prob_.cls));
    x_.resize(ne_); xNew_.resize(ne_); xTilde_.resize(ne_); xPhys_.resize(ne_);
    dc_.resize(ne_); dv_.resize(ne_); invW_.resize(ne_); tmp_.resize(ne_);
    filterWeights(dims_, R_, cls_.data(), invW_.data());
    // The padded normalisation belongs to one filter radius; at another (e.g. the analysis of a
    // finished design, which runs without a filter) the plain normalisation applies.
    if (!prob_.filterNorm.empty() && std::abs(double(R_) - prob_.filterNormR) < 1e-6) {
        if (prob_.filterNorm.size() != gne_) throw std::runtime_error("Pipeline: filterNorm has the wrong size");
        std::vector<real> inv(gne_, real(0));
        for (size_t e = 0; e < gne_; ++e) inv[e] = prob_.filterNorm[e] > 0 ? real(1.0 / double(prob_.filterNorm[e])) : real(0);
        invW_.upload(toStored(inv));
    }
    partVol_ = double(nInPart_);
    if (!prob_.fill.empty()) {
        if (prob_.fill.size() != gne_) throw std::runtime_error("Pipeline: fill array has wrong size");
        std::vector<real> fg(gne_, real(0));
        partVol_ = 0;
        for (size_t e = 0; e < gne_; ++e)
            if (prob_.cls[e] != Outside) { fg[e] = real(prob_.fill[e]); partVol_ += double(fg[e]); }
        if (!(partVol_ > 0)) throw std::runtime_error("Pipeline: fill fractions are all zero");
        std::vector<real> f = toStored(fg);
        fill_.resize(ne_); fill_.upload(f);
        for (auto& v : f) v = real(double(v) / partVol_);
        fillOverVol_.resize(ne_); fillOverVol_.upload(f);
    }

    const size_t nc = prob_.cases.size();
    f_.resize(nc); u_.resize(nc); bcGroup_.assign(nc, -1);
    std::vector<double> fh(3 * gnn_);
    int groups = 0;
    for (size_t i = 0; i < nc; ++i) {
        const LoadCase& lc = prob_.cases[i];
        if (lc.fixed.size() != gnn_) throw std::runtime_error("Pipeline: load case '" + lc.name + "' has no support mask");
        std::fill(fh.begin(), fh.end(), 0.0);
        for (const auto& [dof, val] : lc.load) {
            if (dof >= 3 * gnn_) throw std::runtime_error("Pipeline: load dof out of range");
            fh[dof] += val;
        }
        // (A load on a node that touches no part voxel has nothing to act on and is dropped.)
        f_[i].resize(3 * nn_); f_[i].upload(dofsToStored(fh));
        u_[i].resize(3 * nn_); setZero(3 * nn_, u_[i].data());
        for (size_t k = 0; k < i && bcGroup_[i] < 0; ++k)
            if (prob_.cases[k].fixed == lc.fixed) bcGroup_[i] = bcGroup_[k];
        if (bcGroup_[i] < 0) bcGroup_[i] = groups++;
    }
    perCase_ = set_.formulation == Formulation::MinVolume && set_.complianceLimit > 0;
    if (perCase_) {
        dcCase_.resize(nc);
        for (size_t i = 0; i < nc; ++i) dcCase_[i].resize(ne_);
    }
    if (set_.overhangDir >= 0) am_.reset(new AMFilter(prob_.grid, prob_.cls, set_.overhangDir, set_.amP, set_.amEps));
    if (set_.robust) xAlt_.resize(ne_);
    bool anyDisp = false;
    lamD_.resize(nc);
    for (size_t i = 0; i < nc; ++i) {
        lamD_[i].resize(prob_.cases[i].dispLimits.size());
        for (auto& b : lamD_[i]) { b.resize(3 * nn_); setZero(3 * nn_, b.data()); anyDisp = true; }
    }
    if (anyDisp) { gD_.resize(ne_); rhs_.resize(3 * nn_); }
    if (set_.stressConstraint) {
        sig_.resize(ne_); gS_.resize(ne_);
        rhs_.resize(3 * nn_);
        lam_.resize(nc);
        for (size_t i = 0; i < nc; ++i) { lam_[i].resize(3 * nn_); setZero(3 * nn_, lam_[i].data()); }
    }
}

void Pipeline::resetWarmStart() {
    for (auto& u : u_) setZero(u.size(), u.data());
}

void Pipeline::setDesign(const std::vector<real>& x) {
    if (x.size() != gne_) throw std::runtime_error("Pipeline::setDesign: wrong size");
    std::vector<real> v = x;
    for (size_t e = 0; e < gne_; ++e) {
        const uint8_t c = prob_.cls[e];
        if (c == Solid) v[e] = 1;
        else if (c != Design) v[e] = 0;
    }
    x_.upload(toStored(v));
}

void Pipeline::stress(int loadCase, double threshold, std::vector<real>& vonMises, std::vector<real>& dispMag) {
    if (loadCase < 0 || loadCase >= int(u_.size())) throw std::runtime_error("Pipeline::stress: load case out of range");
    const Material& m = prob_.material;
    const double lambda = m.E * m.nu / ((1 + m.nu) * (1 - 2 * m.nu)), mu = m.E / (2 * (1 + m.nu));
    const auto& rel = prob_.cases[loadCase].relativeTo;
    if (rel.empty()) {
        elementStress(dims_, prob_.grid.h, lambda, mu, real(threshold), u_[loadCase].data(), xPhys_.data(), tmp_.data(), dv_.data());
    } else {
        // Free body: displacements relative to the reference feature's best-fit rigid motion
        // (stresses do not change: a small rigid motion has no strain).
        std::vector<double> u = displacement(loadCase);
        const Grid& g = prob_.grid;
        auto pos = [&](size_t n) {
            const size_t sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
            return rigid::V3{g.origin[0] + double(n % sx) * g.h, g.origin[1] + double((n / sx) % sy) * g.h, g.origin[2] + double(n / (sx * sy)) * g.h};
        };
        std::vector<rigid::V3> p, d;
        for (uint32_t n : rel) { p.push_back(pos(n)); d.push_back({u[3 * size_t(n)], u[3 * size_t(n) + 1], u[3 * size_t(n) + 2]}); }
        rigid::V3 c, t, w;
        rigid::rigidFit(p, d, c, t, w);
        for (size_t n = 0; n < gnn_; ++n) {
            const rigid::V3 x = pos(n), r{x[0] - c[0], x[1] - c[1], x[2] - c[2]};
            const rigid::V3 wr = rigid::cross(w, r);
            for (int a = 0; a < 3; ++a) u[3 * n + a] -= t[a] + wr[a];
        }
        const std::vector<double> us = dofsToStored(u);
        DeviceBuffer<double> ub(us.size());
        ub.upload(us);
        elementStress(dims_, prob_.grid.h, lambda, mu, real(threshold), ub.data(), xPhys_.data(), tmp_.data(), dv_.data());
    }
    vonMises = toGrid(tmp_.download());
    dispMag = toGrid(dv_.download());
}

double Pipeline::volumeOf(const real* dens) const {
    if (fill_.size()) return dot(ne_, fill_.data(), dens) / partVol_;
    return sum(ne_, dens) / double(nInPart_);
}

double Pipeline::updatePhysical(double beta, const real* xDevice) {
    lastBeta_ = beta;
    filterForward(dims_, R_, cls_.data(), invW_.data(), xDevice ? xDevice : x_.data(), xTilde_.data());
    projectDensity(ne_, real(beta), real(etaFE()), cls_.data(), xTilde_.data(), xPhys_.data());
    if (am_) {
        // Overhang filter (host): blueprint -> printed density.
        const std::vector<real> b = dense(xPhys_.data());
        amBlue_.assign(b.begin(), b.end());
        am_->forward(amBlue_, amXi_);
        xPhys_.upload(toStored(std::vector<real>(amXi_.begin(), amXi_.end())));
    }
    if (set_.robust) {
        projectDensity(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), xAlt_.data());
        volNominal_ = volumeOf(xAlt_.data());
        projectDensity(ne_, real(beta), real(etaV()), cls_.data(), xTilde_.data(), xAlt_.data());
        return volumeOf(xAlt_.data()); // dilated
    }
    volNominal_ = volumeOf(xPhys_.data());
    return volNominal_;
}

void Pipeline::chainToTilde(real* buf, double beta, bool throughAM, double eta) {
    if (am_ && throughAM) {
        std::vector<real> g(ne_);
        deviceDownload(g.data(), buf, ne_ * sizeof(real));
        const std::vector<real> gg = toGrid(g);
        std::vector<double> dxi(gg.begin(), gg.end()), dx;
        am_->adjoint(dxi, dx);
        const std::vector<real> back = toStored(std::vector<real>(dx.begin(), dx.end()));
        deviceUpload(buf, back.data(), ne_ * sizeof(real));
    }
    projectChain(ne_, real(beta), real(eta), cls_.data(), xTilde_.data(), buf);
}

std::vector<real> Pipeline::physicalDensity() {
    if (set_.robust) {
        projectDensity(ne_, real(lastBeta_), real(set_.eta), cls_.data(), xTilde_.data(), xAlt_.data());
        return dense(xAlt_.data());
    }
    return dense(xPhys_.data());
}

std::vector<real> Pipeline::exportField() {
    std::vector<real> f = dense(xTilde_.data());
    if (am_ && amXi_.size() == f.size()) {
        // Where the filter removed material that the blueprint has, the printed part has none.
        for (size_t e = 0; e < f.size(); ++e)
            if (amXi_[e] < amBlue_[e] - 0.05) f[e] = std::min(f[e], real(amXi_[e]));
    }
    return f;
}

EvalResult Pipeline::evaluate(double penal, double beta, bool wantGrad) {
    EvalResult res;
    const Grid& g = prob_.grid;
    const real E0H = real(prob_.material.E * g.h);
    const real EminH = real(set_.eminRatio * prob_.material.E * g.h);
    res.volume = updatePhysical(beta);
    res.volumeNominal = volNominal_;
    simpModulus(ne_, cls_.data(), xPhys_.data(), E0H, EminH, real(penal), fillPtr(), solver_->modulusH());
    fill(ne_, 0, dc_.data());

    const size_t nc = prob_.cases.size();
    res.compliance.assign(nc, 0.0);
    res.stats.assign(nc, SolveStats{});
    res.dispQ.assign(nc, {});
    res.dDisp.assign(nc, {});
    if (set_.bucklingFactor > 0 && bucklingOn_) {
        res.buckleMu.assign(nc, 0.0);
        res.buckleFactor.assign(nc, 0.0);
        res.dBuckle.assign(nc, {});
    }
    if (set_.stressConstraint) {
        res.stressPN.assign(nc, 0.0);
        res.stressMax.assign(nc, 0.0);
        res.dStress.assign(nc, {});
    }
    const double lameL = prob_.material.E * prob_.material.nu / ((1 + prob_.material.nu) * (1 - 2 * prob_.material.nu));
    const double lameM = prob_.material.E / (2 * (1 + prob_.material.nu));
    bool modulusFresh = true; // moduli changed, so the first solve needs a setup regardless of the group
    for (size_t i = 0; i < nc; ++i) {
        const LoadCase& lc = prob_.cases[i];
        if (!lc.enabled || lc.weight == 0.0) continue;
        if (bcGroup_[i] != currentGroup_) {
            solver_->setDirichlet(lc.fixed);
            currentGroup_ = bcGroup_[i];
            modulusFresh = true;
        }
        if (modulusFresh) { solver_->setup(); modulusFresh = false; }
        res.stats[i] = solver_->solve(f_[i].data(), u_[i].data());
        res.pcgIters += res.stats[i].iters;
        res.compliance[i] = dot(3 * nn_, f_[i].data(), u_[i].data());
        res.objective += lc.weight * res.compliance[i];
        if (!lc.dispLimits.empty()) {
            // Deflection limits: q from the displacements; dq/dx by an adjoint solve K lambda = dq/du.
            const std::vector<double> ug = displacement(int(i));
            for (size_t k = 0; k < lc.dispLimits.size(); ++k) {
                const DispLimit& dl = lc.dispLimits[k];
                double ub[3];
                const double q = dispMeasure(dl, ug, ub);
                res.dispQ[i].push_back(q);
                if (!wantGrad) continue;
                std::vector<double> w;
                dispAdjointLoad(dl, ub, q, ug.size(), w);
                rhs_.upload(dofsToStored(w));
                const SolveStats sa = solver_->solve(rhs_.data(), lamD_[i][k].data());
                res.pcgIters += sa.iters;
                elementBilinear(dims_, lamD_[i][k].data(), u_[i].data(), tmp_.data());
                fill(ne_, 0, gD_.data());
                accumulateComplianceSens(ne_, cls_.data(), xPhys_.data(), tmp_.data(), E0H, EminH, real(penal), real(1), fillPtr(), gD_.data());
                chainToTilde(gD_.data(), beta, true, etaFE());
                filterTranspose(dims_, R_, cls_.data(), invW_.data(), gD_.data(), tmp_.data());
                res.dDisp[i].push_back(toGrid(tmp_.download()));
            }
        }
        if (wantGrad) {
            elementEnergy(dims_, u_[i].data(), tmp_.data());
            accumulateComplianceSens(ne_, cls_.data(), xPhys_.data(), tmp_.data(), E0H, EminH, real(penal), real(lc.weight), fillPtr(), dc_.data());
            if (perCase_) {
                fill(ne_, 0, dcCase_[i].data());
                accumulateComplianceSens(ne_, cls_.data(), xPhys_.data(), tmp_.data(), E0H, EminH, real(penal), real(1), fillPtr(), dcCase_[i].data());
                chainToTilde(dcCase_[i].data(), beta, true, etaFE());
                filterTranspose(dims_, R_, cls_.data(), invW_.data(), dcCase_[i].data(), tmp_.data());
                deviceCopy(dcCase_[i].data(), tmp_.data(), ne_ * sizeof(real));
            }
        }
        if (set_.bucklingFactor > 0 && bucklingOn_) evaluateBuckling(i, penal, beta, wantGrad, res);
        if (set_.stressConstraint) {
            // Relaxed von Mises, its p-norm (host, double, scaled by the maximum so large exponents cannot overflow) ...
            stressRelaxed(dims_, g.h, lameL, lameM, set_.stressQ, cls_.data(), set_.stressExcludeSolid, u_[i].data(), xPhys_.data(), fillPtr(), sig_.data());
            const std::vector<real> sg = sig_.download();
            double smax = 0;
            for (real v : sg) smax = std::max(smax, double(v));
            double sum = 0;
            if (smax > 0) for (real v : sg) if (v > real(0)) sum += std::pow(double(v) / smax, set_.stressP);
            const double PN = smax > 0 ? smax * std::pow(sum, 1.0 / set_.stressP) : 0.0;
            res.stressPN[i] = PN;
            res.stressMax[i] = smax;
            if (wantGrad && PN > 0) {
                // ... and its sensitivity: adjoint solve K lambda = d(PN)/du, then
                // d(PN)/d(xPhys) = explicit - dE/drho * lambda_e^T KE0 u_e, chained back to x.
                stressAdjointLoad(dims_, g.h, lameL, lameM, set_.stressQ, set_.stressP, PN, u_[i].data(), xPhys_.data(), sig_.data(), rhs_.data());
                const SolveStats sa = solver_->solve(rhs_.data(), lam_[i].data());
                res.pcgIters += sa.iters;
                elementBilinear(dims_, lam_[i].data(), u_[i].data(), tmp_.data());
                stressSensitivity(ne_, cls_.data(), xPhys_.data(), sig_.data(), tmp_.data(), PN, set_.stressP, set_.stressQ, E0H, EminH, real(penal), fillPtr(), gS_.data());
                chainToTilde(gS_.data(), beta, true, etaFE());
                filterTranspose(dims_, R_, cls_.data(), invW_.data(), gS_.data(), tmp_.data());
                res.dStress[i] = toGrid(tmp_.download());
            }
        }
    }
    if (set_.minThickness > 0) {
        // Length-scale constraint on the filtered density (host), then back through the filter.
        // With the overhang filter: on the printed density filtered again (THEORY 17.22; on the
        // blueprint, material the overhang filter caps thickened for free, improvements.md #11).
        if (am_) {
            gD_.resize(ne_);
            filterForward(dims_, R_, cls_.data(), invW_.data(), xPhys_.data(), gD_.data());
        }
        const std::vector<real> t = dense(am_ ? gD_.data() : xTilde_.data());
        const std::vector<double> rt(t.begin(), t.end());
        LengthScaleParams lp;
        lp.R = double(R_); lp.etaE = set_.lengthEtaE; lp.beta = beta; lp.eta = set_.eta; lp.flatAxis = prob_.flatAxis;
        std::vector<double> dl;
        res.lengthG = lengthScaleConstraint(prob_.grid, prob_.cls, rt, lp, wantGrad ? &dl : nullptr);
        if (wantGrad) {
            const std::vector<real> st = toStored(std::vector<real>(dl.begin(), dl.end()));
            gD_.resize(ne_);
            deviceUpload(gD_.data(), st.data(), ne_ * sizeof(real));
            filterTranspose(dims_, R_, cls_.data(), invW_.data(), gD_.data(), tmp_.data());
            if (am_) { // d/d(printed) -> d/d(filtered blueprint) -> d/dx
                chainToTilde(tmp_.data(), beta, true, etaFE());
                filterTranspose(dims_, R_, cls_.data(), invW_.data(), tmp_.data(), gD_.data());
                deviceCopy(tmp_.data(), gD_.data(), ne_ * sizeof(real));
            }
            res.dLength = toGrid(tmp_.download());
        }
    }
    if (wantGrad) {
        // d/dxPhys -> d/dxTilde (projection) -> d/dx (filter transpose)
        chainToTilde(dc_.data(), beta, true, etaFE());
        filterTranspose(dims_, R_, cls_.data(), invW_.data(), dc_.data(), tmp_.data());
        deviceCopy(dc_.data(), tmp_.data(), ne_ * sizeof(real));
        if (fillOverVol_.size()) deviceCopy(tmp_.data(), fillOverVol_.data(), ne_ * sizeof(real));
        else fill(ne_, real(1.0 / double(nInPart_)), tmp_.data());
        chainToTilde(tmp_.data(), beta, !set_.robust, etaV());
        filterTranspose(dims_, R_, cls_.data(), invW_.data(), tmp_.data(), dv_.data());
    }
    return res;
}

// Buckling constraint of load case i (THEORY 17.32), right after its static solve (the solver holds
// this case's supports). mu_j = 1 / buckling factor of the lowest modes; the constraint uses their
// p-norm M = (sum mu_j^P)^(1/P) >= max mu_j. For a K-normalised mode phi of (K + lambda K_G) phi = 0,
//   d mu = phi^T (-dK_G/dx - mu dK/dx) phi - w^T (dK/dx) u,   K w = d/du [phi^T (-K_G(u)) phi],
// with K_G built from the stress of the modulus relG = fill * xPhys^p (no E_min, so empty voxels
// carry no geometric stiffness: no spurious modes in the void, Ferrari & Sigmund 2019).
void Pipeline::evaluateBuckling(size_t i, double penal, double beta, bool wantGrad, EvalResult& res) {
    if (!buckle_) {
        buckle_ = std::make_unique<BucklingModel>(*solver_, prob_.material);
        buckleModes_.assign(prob_.cases.size(), {});
        buckleY_.assign(prob_.cases.size(), {});
        buckleW_.assign(prob_.cases.size(), {});
        buckleSince_.assign(prob_.cases.size(), 0);
    }
    BucklingModel& bm = *buckle_;
    const Grid& g = prob_.grid;
    const std::vector<real> xp = [&] { std::vector<real> v(ne_); deviceDownload(v.data(), xPhys_.data(), ne_ * sizeof(real)); return v; }();
    std::vector<uint8_t> cl(ne_);
    deviceDownload(cl.data(), cls_.data(), ne_);
    std::vector<double> relG(ne_, 0.0);
    for (size_t q = 0; q < ne_; ++q) {
        if (cl[q] == Outside || cl[q] == Void) continue;
        relG[q] = prob_.fillAt(bm.gridElem(q)) * std::pow(std::clamp(double(xp[q]), 0.0, 1.0), penal);
    }
    bm.setState(u_[i].download(), relG, 1e-3);
    bm.loadMask();
    LanczosOptions lo;
    lo.modes = std::max(1, set_.bucklingModes);
    lo.maxIter = 40;
    lo.tol = set_.bucklingTol;
    lo.solveRtol = std::min(1e-5, 1e-2 * set_.bucklingTol); // Ritz values stay Rayleigh quotients with inexact solves
    int steps = 0, its = 0;
    // Every 10th evaluation (and the first): Lanczos from the sum of the last modes. In between:
    // one block inverse-iteration step from the last modes (THEORY 17.32), with the last solves as
    // initial guesses: the design changes little from one iteration to the next.
    std::vector<BucklingMode> modes;
    const bool haveModes = buckleModes_[i].size() == size_t(lo.modes);
    if (haveModes && ++buckleSince_[i] < 10) {
        modes = bm.refine(buckleModes_[i], buckleY_[i], lo.solveRtol, &its);
        steps = 1;
    } else {
        std::vector<double> start;
        if (!buckleModes_[i].empty()) {
            start.assign(3 * nn_, 0.0);
            for (const BucklingMode& m : buckleModes_[i])
                for (size_t k = 0; k < 3 * nn_; ++k) start[k] += m.phi[k];
        }
        modes = bm.lanczos(lo, start.empty() ? nullptr : &start, &steps, &its);
        buckleSince_[i] = 0;
        buckleY_[i].clear();
    }
    res.bucklingSteps += steps;
    res.pcgIters += its;
    buckleModes_[i] = modes;
    if (modes.empty()) { res.buckleMu[i] = 0; res.buckleFactor[i] = 0; return; }
    const double P = set_.bucklingP;
    double sum = 0;
    const double mmax = modes[0].mu;
    for (const BucklingMode& m : modes) sum += std::pow(m.mu / mmax, P);
    const double M = mmax * std::pow(sum, 1.0 / P);
    res.buckleMu[i] = M;
    res.buckleFactor[i] = 1.0 / mmax;
    if (!wantGrad) return;
    const real E0H = real(prob_.material.E * g.h);
    const real EminH = real(set_.eminRatio * prob_.material.E * g.h);
    std::vector<double> expl(ne_, 0.0), adj(3 * nn_, 0.0), ge, al;
    gB_.resize(ne_);
    fill(ne_, 0, gB_.data());
    bufPhi_.resize(3 * nn_);
    bufW_.resize(3 * nn_);
    for (const BucklingMode& m : modes) {
        const double a = std::pow(m.mu / M, P - 1); // dM / dmu_j
        // explicit geometric part: -a * d relG / dxPhys * (phi^T K_G,e(solid stress) phi)
        bm.geometricEnergy(m.phi, ge);
        for (size_t q = 0; q < ne_; ++q) {
            if (cl[q] != Design || ge[q] == 0.0) continue;
            const double x = std::clamp(double(xp[q]), 1e-9, 1.0);
            expl[q] -= a * prob_.fillAt(bm.gridElem(q)) * penal * std::pow(x, penal - 1) * ge[q];
        }
        // stiffness part: -a mu phi^T dK phi
        bufPhi_.upload(m.phi);
        elementEnergy(dims_, bufPhi_.data(), tmp_.data());
        accumulateComplianceSens(ne_, cls_.data(), xPhys_.data(), tmp_.data(), E0H, EminH, real(penal), real(a * m.mu), fillPtr(), gB_.data());
        // adjoint load, summed over the modes
        bm.adjointLoad(m.phi, al);
        for (size_t k = 0; k < adj.size(); ++k) adj[k] += a * al[k];
    }
    // implicit part through u: -w^T dK u, K w = adjoint load
    std::vector<double>& w = buckleW_[i]; // the last adjoint is the initial guess
    int ai = 0;
    bm.solveK(adj, w, std::min(1e-5, 1e-2 * set_.bucklingTol), &ai, true);
    res.pcgIters += ai;
    bufW_.upload(w);
    elementBilinear(dims_, bufW_.data(), u_[i].data(), tmp_.data());
    accumulateComplianceSens(ne_, cls_.data(), xPhys_.data(), tmp_.data(), E0H, EminH, real(penal), real(1), fillPtr(), gB_.data());
    // add the explicit part
    std::vector<real> gb(ne_);
    deviceDownload(gb.data(), gB_.data(), ne_ * sizeof(real));
    for (size_t q = 0; q < ne_; ++q) gb[q] += real(expl[q]);
    deviceUpload(gB_.data(), gb.data(), ne_ * sizeof(real));
    chainToTilde(gB_.data(), beta, true, etaFE());
    filterTranspose(dims_, R_, cls_.data(), invW_.data(), gB_.data(), tmp_.data());
    res.dBuckle[i] = toGrid(tmp_.download());
}

} // namespace topopt::gpu
