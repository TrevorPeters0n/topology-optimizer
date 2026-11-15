#include "optimizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace topopt::gpu {

namespace {
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

Optimizer::Optimizer(const Problem& problem, const OptSettings& settings, InitialDensitySource* init) : set_(settings) {
    pipe_.reset(new Pipeline(problem, settings));
    const size_t ne = pipe_->numElems();
    size_t nSolid = 0;
    for (size_t e = 0; e < ne; ++e) {
        if (problem.cls[e] == Design) designIdx_.push_back(uint32_t(e));
        if (problem.cls[e] == Solid) ++nSolid;
    }
    if (designIdx_.empty()) throw std::runtime_error("Optimizer: no design voxels");
    const double minFrac = double(nSolid) / double(pipe_->numInPart());
    if (set_.volfrac <= minFrac)
        throw std::runtime_error("Optimizer: the keep-solid regions alone exceed the volume fraction limit");

    std::vector<float> x0(ne, 0.f);
    if (init) {
        init->fill(problem, settings, x0);
    } else {
        // Uniform start that meets the volume limit exactly, accounting for keep-solid voxels.
        const double v = (set_.volfrac * double(pipe_->numInPart()) - double(nSolid)) / double(designIdx_.size());
        std::fill(x0.begin(), x0.end(), float(std::clamp(v, 0.0, 1.0)));
    }
    xHost_.assign(x0.begin(), x0.end());
    pipe_->setDesign(xHost_);
    xHost_ = pipe_->design();

    penal_ = set_.penalStart;
    // Projection is off (identity) until the SIMP continuation has finished.
    beta_ = (set_.betaMax > 0 && penal_ >= set_.penalEnd) ? set_.betaStart : 0.0;
    if (set_.optimizer == OptimizerKind::MMA) mma_.reset(new MMA(int(designIdx_.size()), 1));
}

bool Optimizer::continuationDone() const {
    return penal_ >= set_.penalEnd - 1e-12 && (set_.betaMax <= 0 || beta_ >= set_.betaMax - 1e-12);
}

void Optimizer::updateOC() {
    Pipeline& p = *pipe_;
    const size_t ne = p.numElems();
    // Bracket for the Lagrange multiplier, scaled so the bisection is unit-independent.
    const double scale = std::max(-sum(ne, p.dc()) / std::max(sum(ne, p.dv()), 1e-300), 1e-300);
    double l1 = 0, l2 = 1e9 * scale;
    // Our dV/dx is 1/N per voxel, top3d's is 1, so its multiplier is ours divided by N.
    if (set_.ocLambdaMax > 0) l2 = set_.ocLambdaMax * double(p.numInPart());
    while ((l2 - l1) / (l1 + l2) > set_.ocBisectTol) {
        const double lmid = 0.5 * (l1 + l2);
        ocUpdate(ne, p.cls(), p.x(), p.dc(), p.dv(), real(lmid), real(set_.move), p.xNew());
        const double vol = p.updatePhysical(beta_, p.xNew());
        if (vol > set_.volfrac) l1 = lmid; else l2 = lmid;
    }
    deviceCopy(p.x(), p.xNew(), ne * sizeof(real));
}

void Optimizer::updateMMA(const EvalResult& r) {
    Pipeline& p = *pipe_;
    const size_t ne = p.numElems();
    const int n = int(designIdx_.size());
    std::vector<real> dc(ne), dv(ne);
    deviceDownload(dc.data(), p.dc(), ne * sizeof(real));
    deviceDownload(dv.data(), p.dv(), ne * sizeof(real));
    if (objScale_ == 0) objScale_ = r.objective > 0 ? r.objective : 1.0;
    std::vector<double> x(n), df0(n), xmin(n, 0.0), xmax(n, 1.0);
    std::vector<std::vector<double>> dg(1, std::vector<double>(n));
    for (int j = 0; j < n; ++j) {
        const uint32_t e = designIdx_[j];
        x[j] = xHost_[e];
        df0[j] = double(dc[e]) / objScale_;
        dg[0][j] = double(dv[e]) / set_.volfrac;
    }
    const std::vector<double> g = {r.volume / set_.volfrac - 1.0};
    mma_->update(x, df0, g, dg, xmin, xmax, set_.move);
    std::vector<real> xn = xHost_;
    for (int j = 0; j < n; ++j) xn[designIdx_[j]] = real(x[j]);
    deviceUpload(p.x(), xn.data(), ne * sizeof(real));
}

bool Optimizer::step(IterInfo& info) {
    if (finished_) return false;
    const double t0 = now();
    ++iter_;
    const EvalResult r = pipe_->evaluate(penal_, beta_, true);
    info = IterInfo{};
    info.iter = iter_;
    info.objective = r.objective;
    info.volume = r.volume;
    info.penal = penal_;
    info.beta = beta_;
    info.pcgIters = r.pcgIters;
    info.compliance = r.compliance;

    std::vector<real> physOld;
    if (set_.changeOnPhysical) physOld = pipe_->physicalDensity(); // of the design just analysed

    if (set_.optimizer == OptimizerKind::OC) updateOC(); else updateMMA(r);

    const std::vector<real> xn = pipe_->design();
    double change = 0;
    if (set_.changeOnPhysical) {
        pipe_->updatePhysical(beta_);
        const std::vector<real> physNew = pipe_->physicalDensity();
        for (uint32_t e : designIdx_) change = std::max(change, double(std::abs(physNew[e] - physOld[e])));
    } else {
        for (uint32_t e : designIdx_) change = std::max(change, double(std::abs(xn[e] - xHost_[e])));
    }
    xHost_ = xn;
    info.change = change;

    // --- stopping criteria (only once all continuation has finished)
    const bool contDone = continuationDone();
    if (contDone && change < set_.tolChange) info.stopReason = "design change below tolerance";
    if (contDone && set_.tolObjective > 0 && info.stopReason.empty() && history_.size() >= 5) {
        // Plateau: objective varied by less than tolObjective (relative) over the last 5
        // iterations, all of which ran at the final continuation parameters.
        double lo = r.objective, hi = r.objective;
        bool sameParams = true;
        for (size_t k = history_.size() - 5; k < history_.size(); ++k) {
            lo = std::min(lo, history_[k].objective);
            hi = std::max(hi, history_[k].objective);
            sameParams = sameParams && history_[k].penal == penal_ && history_[k].beta == beta_;
        }
        if (sameParams && (hi - lo) <= set_.tolObjective * std::abs(hi)) info.stopReason = "objective plateau";
    }
    if (info.stopReason.empty() && iter_ >= set_.maxIter) info.stopReason = "maximum iteration count";

    // --- continuation
    if (info.stopReason.empty()) {
        if (penal_ < set_.penalEnd - 1e-12) {
            if (++sincePenal_ >= set_.penalEvery) {
                penal_ = std::min(set_.penalEnd, penal_ + set_.penalStep);
                sincePenal_ = 0;
                if (penal_ >= set_.penalEnd - 1e-12 && set_.betaMax > 0) { beta_ = set_.betaStart; sinceBeta_ = 0; }
            }
        } else if (set_.betaMax > 0 && beta_ < set_.betaMax - 1e-12) {
            if (++sinceBeta_ >= set_.betaEvery) {
                beta_ = std::min(set_.betaMax, 2 * beta_);
                sinceBeta_ = 0;
            }
        }
    }
    sync();
    info.seconds = now() - t0;
    history_.push_back(info);
    if (!info.stopReason.empty()) finished_ = true;
    return !finished_;
}

} // namespace topopt::gpu
