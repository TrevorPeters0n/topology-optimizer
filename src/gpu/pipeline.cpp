#include "pipeline.h"
#include <algorithm>
#include <stdexcept>

namespace topopt::gpu {

Pipeline::Pipeline(const Problem& problem, const OptSettings& settings) : prob_(problem), set_(settings) {
    const Grid& g = prob_.grid;
    ne_ = g.numElems();
    nn_ = g.numNodes();
    dims_ = Dims{g.nx, g.ny, g.nz};
    if (prob_.cls.size() != ne_) throw std::runtime_error("Pipeline: element class array has wrong size");
    for (uint8_t c : prob_.cls) nInPart_ += (c != Outside);
    if (nInPart_ == 0) throw std::runtime_error("Pipeline: design space is empty");
    R_ = real(set_.rmin / g.h);
    if (R_ <= real(0)) R_ = real(1e-3); // radius <= 1 voxel: the weight is non-zero only on the voxel itself (no filtering)

    SolverParams sp;
    sp.rtol = set_.solverRtol;
    sp.maxIter = set_.solverMaxIter;
    solver_.reset(new GpuSolver(g, prob_.material.nu, sp));

    cls_.resize(ne_); cls_.upload(prob_.cls);
    x_.resize(ne_); xNew_.resize(ne_); xTilde_.resize(ne_); xPhys_.resize(ne_);
    dc_.resize(ne_); dv_.resize(ne_); invW_.resize(ne_); tmp_.resize(ne_);
    filterWeights(dims_, R_, cls_.data(), invW_.data());

    const size_t nc = prob_.cases.size();
    f_.resize(nc); u_.resize(nc); bcGroup_.assign(nc, -1);
    std::vector<double> fh(3 * nn_);
    int groups = 0;
    for (size_t i = 0; i < nc; ++i) {
        const LoadCase& lc = prob_.cases[i];
        if (lc.fixed.size() != nn_) throw std::runtime_error("Pipeline: load case '" + lc.name + "' has no support mask");
        std::fill(fh.begin(), fh.end(), 0.0);
        for (const auto& [dof, val] : lc.load) {
            if (dof >= 3 * nn_) throw std::runtime_error("Pipeline: load dof out of range");
            fh[dof] += val;
        }
        f_[i].resize(3 * nn_); f_[i].upload(fh);
        u_[i].resize(3 * nn_); setZero(3 * nn_, u_[i].data());
        for (size_t k = 0; k < i && bcGroup_[i] < 0; ++k)
            if (prob_.cases[k].fixed == lc.fixed) bcGroup_[i] = bcGroup_[k];
        if (bcGroup_[i] < 0) bcGroup_[i] = groups++;
    }
}

void Pipeline::resetWarmStart() {
    for (auto& u : u_) setZero(u.size(), u.data());
}

void Pipeline::setDesign(const std::vector<real>& x) {
    if (x.size() != ne_) throw std::runtime_error("Pipeline::setDesign: wrong size");
    std::vector<real> v = x;
    for (size_t e = 0; e < ne_; ++e) {
        const uint8_t c = prob_.cls[e];
        if (c == Solid) v[e] = 1;
        else if (c != Design) v[e] = 0;
    }
    x_.upload(v);
}

void Pipeline::stress(int loadCase, double threshold, std::vector<real>& vonMises, std::vector<real>& dispMag) {
    if (loadCase < 0 || loadCase >= int(u_.size())) throw std::runtime_error("Pipeline::stress: load case out of range");
    const Material& m = prob_.material;
    const double lambda = m.E * m.nu / ((1 + m.nu) * (1 - 2 * m.nu)), mu = m.E / (2 * (1 + m.nu));
    elementStress(dims_, prob_.grid.h, lambda, mu, real(threshold), u_[loadCase].data(), xPhys_.data(), tmp_.data(), dv_.data());
    vonMises = tmp_.download();
    dispMag = dv_.download();
}

double Pipeline::updatePhysical(double beta, const real* xDevice) {
    filterForward(dims_, R_, cls_.data(), invW_.data(), xDevice ? xDevice : x_.data(), xTilde_.data());
    projectDensity(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), xPhys_.data());
    return sum(ne_, xPhys_.data()) / double(nInPart_);
}

EvalResult Pipeline::evaluate(double penal, double beta, bool wantGrad) {
    EvalResult res;
    const Grid& g = prob_.grid;
    const real E0H = real(prob_.material.E * g.h);
    const real EminH = real(set_.eminRatio * prob_.material.E * g.h);
    res.volume = updatePhysical(beta);
    simpModulus(ne_, cls_.data(), xPhys_.data(), E0H, EminH, real(penal), solver_->modulusH());
    fill(ne_, 0, dc_.data());

    const size_t nc = prob_.cases.size();
    res.compliance.assign(nc, 0.0);
    res.stats.assign(nc, SolveStats{});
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
            accumulateComplianceSens(ne_, cls_.data(), xPhys_.data(), tmp_.data(), E0H, EminH, real(penal), real(lc.weight), dc_.data());
        }
    }
    if (wantGrad) {
        // d/dxPhys -> d/dxTilde (projection) -> d/dx (filter transpose)
        projectChain(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), dc_.data());
        filterTranspose(dims_, R_, cls_.data(), invW_.data(), dc_.data(), tmp_.data());
        deviceCopy(dc_.data(), tmp_.data(), ne_ * sizeof(real));
        fill(ne_, real(1.0 / double(nInPart_)), tmp_.data());
        projectChain(ne_, real(beta), real(set_.eta), cls_.data(), xTilde_.data(), tmp_.data());
        filterTranspose(dims_, R_, cls_.data(), invW_.data(), tmp_.data(), dv_.data());
    }
    return res;
}

} // namespace topopt::gpu
