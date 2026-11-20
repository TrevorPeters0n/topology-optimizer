#include "pipeline.h"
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
    elementStress(dims_, prob_.grid.h, lambda, mu, real(threshold), u_[loadCase].data(), xPhys_.data(), tmp_.data(), dv_.data());
    vonMises = toGrid(tmp_.download());
    dispMag = toGrid(dv_.download());
}

double Pipeline::updatePhysical(double beta, const real* xDevice) {
    filterForward(dims_, R_, cls_.data(), invW_.data(), xDevice ? xDevice : x_.data(), xTilde_.data());
    projectDensity(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), xPhys_.data());
    if (fill_.size()) return dot(ne_, fill_.data(), xPhys_.data()) / partVol_;
    return sum(ne_, xPhys_.data()) / double(nInPart_);
}

EvalResult Pipeline::evaluate(double penal, double beta, bool wantGrad) {
    EvalResult res;
    const Grid& g = prob_.grid;
    const real E0H = real(prob_.material.E * g.h);
    const real EminH = real(set_.eminRatio * prob_.material.E * g.h);
    res.volume = updatePhysical(beta);
    simpModulus(ne_, cls_.data(), xPhys_.data(), E0H, EminH, real(penal), fillPtr(), solver_->modulusH());
    fill(ne_, 0, dc_.data());

    const size_t nc = prob_.cases.size();
    res.compliance.assign(nc, 0.0);
    res.stats.assign(nc, SolveStats{});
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
        if (wantGrad) {
            elementEnergy(dims_, u_[i].data(), tmp_.data());
            accumulateComplianceSens(ne_, cls_.data(), xPhys_.data(), tmp_.data(), E0H, EminH, real(penal), real(lc.weight), fillPtr(), dc_.data());
            if (perCase_) {
                fill(ne_, 0, dcCase_[i].data());
                accumulateComplianceSens(ne_, cls_.data(), xPhys_.data(), tmp_.data(), E0H, EminH, real(penal), real(1), fillPtr(), dcCase_[i].data());
                projectChain(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), dcCase_[i].data());
                filterTranspose(dims_, R_, cls_.data(), invW_.data(), dcCase_[i].data(), tmp_.data());
                deviceCopy(dcCase_[i].data(), tmp_.data(), ne_ * sizeof(real));
            }
        }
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
                projectChain(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), gS_.data());
                filterTranspose(dims_, R_, cls_.data(), invW_.data(), gS_.data(), tmp_.data());
                res.dStress[i] = toGrid(tmp_.download());
            }
        }
    }
    if (wantGrad) {
        // d/dxPhys -> d/dxTilde (projection) -> d/dx (filter transpose)
        projectChain(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), dc_.data());
        filterTranspose(dims_, R_, cls_.data(), invW_.data(), dc_.data(), tmp_.data());
        deviceCopy(dc_.data(), tmp_.data(), ne_ * sizeof(real));
        if (fillOverVol_.size()) deviceCopy(tmp_.data(), fillOverVol_.data(), ne_ * sizeof(real));
        else fill(ne_, real(1.0 / double(nInPart_)), tmp_.data());
        projectChain(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), tmp_.data());
        filterTranspose(dims_, R_, cls_.data(), invW_.data(), tmp_.data(), dv_.data());
    }
    return res;
}

} // namespace topopt::gpu
