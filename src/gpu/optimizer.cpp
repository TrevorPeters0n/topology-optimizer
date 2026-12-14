#include "optimizer.h"
#include "../core/connectivity.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    // Volumes in voxels (fill-weighted with the partial-volume model; plain counts otherwise).
    double nSolid = 0, nDesign = 0;
    for (size_t e = 0; e < ne; ++e) {
        if (problem.cls[e] == Design) { designIdx_.push_back(uint32_t(e)); nDesign += problem.fillAt(e); }
        if (problem.cls[e] == Solid) nSolid += problem.fillAt(e);
    }
    if (designIdx_.empty()) throw std::runtime_error("Optimizer: no design voxels");
    for (uint32_t e : designIdx_) designStored_.push_back(uint32_t(pipe_->storedIndex(e)));
    cls_ = problem.cls;
    groupGrid_ = problem.designGroup;
    // Shape rules: compact group ids over the design variables.
    if (!problem.designGroup.empty()) {
        std::vector<int32_t> compact;
        groupOf_.resize(designIdx_.size());
        std::vector<int32_t> map;
        for (size_t j = 0; j < designIdx_.size(); ++j) {
            const int32_t gid = problem.designGroup[designIdx_[j]];
            if (gid < 0) { groupOf_[j] = int32_t(groupSize_.size()); groupSize_.push_back(1); continue; }
            if (size_t(gid) >= map.size()) map.resize(size_t(gid) + 1, -1);
            if (map[gid] < 0) { map[gid] = int32_t(groupSize_.size()); groupSize_.push_back(0); }
            groupOf_[j] = map[gid];
            ++groupSize_[map[gid]];
        }
    }
    const bool minVol = set_.formulation == Formulation::MinVolume;
    const double minFrac = nSolid / pipe_->partVolumeVoxels();
    if (!minVol && set_.volfrac <= minFrac)
        throw std::runtime_error("Optimizer: the keep-solid regions alone exceed the volume fraction limit");

    std::vector<float> x0(ne, 0.f);
    if (init) {
        init->fill(problem, settings, x0);
    } else if (minVol) {
        // Minimum volume starts from the full design space: feasible whenever the
        // limits can be met at all (docs/THEORY.md section 13).
        std::fill(x0.begin(), x0.end(), 1.0f);
    } else {
        // Uniform start that meets the volume limit exactly, accounting for keep-solid voxels.
        const double v = (volumeTarget() * pipe_->partVolumeVoxels() - nSolid) / nDesign;
        std::fill(x0.begin(), x0.end(), float(std::clamp(v, 0.0, 1.0)));
    }
    xHost_.assign(x0.begin(), x0.end());
    pipe_->setDesign(xHost_);
    averageStored(pipe_->x()); // a custom start is made to obey the shape rules
    xHost_ = pipe_->design();

    penal_ = set_.penalStart;
    // Projection is off (identity) until the SIMP continuation has finished.
    beta_ = (set_.betaMax > 0 && penal_ >= set_.penalEnd) ? set_.betaStart : 0.0;
    std::vector<int> activeCases;
    for (size_t i = 0; i < problem.cases.size(); ++i)
        if (problem.cases[i].enabled && problem.cases[i].weight != 0.0) activeCases.push_back(int(i));
    if (set_.stressConstraint) {
        if (set_.optimizer != OptimizerKind::MMA) throw std::runtime_error("The stress constraint needs the MMA optimizer.");
        if (!(set_.stressLimit > 0)) throw std::runtime_error("The stress constraint needs a positive stress limit [MPa].");
        stressCases_ = activeCases;
        stressNorm_.assign(stressCases_.size(), 0.0);
    }
    // Constraint list. MinCompliance: volume first, then one stress constraint per load case
    // (this order is what the earlier versions used). MinVolume: stress, then compliance.
    if (!minVol) cons_.push_back(Con{Con::Volume, -1, -1});
    for (size_t k = 0; k < stressCases_.size(); ++k) cons_.push_back(Con{Con::Stress, stressCases_[k], int(k)});
    if (minVol) {
        if (set_.optimizer != OptimizerKind::MMA) throw std::runtime_error("Minimum volume needs the MMA optimizer.");
        if (set_.complianceLimit > 0)
            for (int i : activeCases) cons_.push_back(Con{Con::Compliance, i, -1});
    }
    // Deflection limits (both formulations).
    for (int i : activeCases)
        for (size_t k = 0; k < problem.cases[i].dispLimits.size(); ++k) {
            if (!(problem.cases[i].dispLimits[k].limit > 0)) throw std::runtime_error("A deflection limit must be positive.");
            if (set_.optimizer != OptimizerKind::MMA) throw std::runtime_error("Deflection limits need the MMA optimizer.");
            cons_.push_back(Con{Con::Displacement, i, int(k)});
        }
    if (set_.minThickness > 0) {
        if (set_.optimizer != OptimizerKind::MMA) throw std::runtime_error("The minimum thickness needs the MMA optimizer.");
        cons_.push_back(Con{Con::Length, -1, -1});
    }
    if (set_.bucklingFactor > 0) {
        if (set_.optimizer != OptimizerKind::MMA) throw std::runtime_error("The buckling constraint needs the MMA optimizer.");
        for (int i : activeCases) cons_.push_back(Con{Con::Buckling, i, -1});
    }
    if (minVol && cons_.empty())
        throw std::runtime_error("Minimum volume needs a stress limit, a compliance limit or a deflection limit; without one the optimum is an empty design.");
    if (cons_.size() > 16) throw std::runtime_error("MMA supports at most 16 constraints (fewer load cases, or no compliance limit).");
    if (set_.optimizer == OptimizerKind::MMA) {
        const int m = int(cons_.size());
        if (set_.mmaOnGpu) {
            gmma_.reset(new GpuMMA(designIdx_.size(), m));
            // THEORY 6.5: the dual subsolver for minimum compliance (the same barrier subproblem,
            // ~100x fewer passes); minimum volume with stress keeps the interior point (one
            // bar-hook run with the dual left the acceptance band).
            gmma_->dualSubsolver = set_.formulation == Formulation::MinCompliance;
            designIdxDev_.resize(designStored_.size());
            designIdxDev_.upload(designStored_);
        } else {
            mma_.reset(new MMA(int(designIdx_.size()), m));
        }
    }
}

// Minimum volume with a stress limit diverges at the usual move limit of 0.2: the stress grows
// roughly like rho^(q-p) as material is removed, MMA's convex approximation of it is poor over
// such a step, and once the limit is overshot by a factor of 5-10 the design never recovers
// (measured on the L-bracket: volume 1 -> 0.1 in 8 iterations, peak 40x the limit, then NaN).
// At 0.05 the peak tracks the limit from the first iterations (docs/MILESTONES.md).
double Optimizer::moveLimit() const {
    return set_.formulation == Formulation::MinVolume ? std::min(set_.move, 0.05) : set_.move;
}

double Optimizer::volumeTarget() const {
    if (set_.volStart <= set_.volfrac || set_.robust || set_.formulation == Formulation::MinVolume) return set_.volfrac;
    const double n = set_.penalStep > 0 ? set_.penalEvery * std::max(0.0, set_.penalEnd - set_.penalStart) / set_.penalStep : 0.0;
    const double t = n > 0 ? std::clamp(double(std::max(iter_, 1) - 1) / n, 0.0, 1.0) : 1.0;
    return set_.volStart * std::pow(set_.volfrac / set_.volStart, t);
}

double Optimizer::lengthEpsilon() const {
    if (!(set_.lengthEpsRefVolume > 0)) return set_.lengthEps;
    const double v = set_.formulation == Formulation::MinVolume ? lastVolume_ : volumeTarget();
    return set_.lengthEps * std::clamp(v / set_.lengthEpsRefVolume, 0.01, 1.0);
}

bool Optimizer::continuationDone() const {
    return penal_ >= set_.penalEnd - 1e-12 && (set_.betaMax <= 0 || beta_ >= set_.betaMax - 1e-12);
}

void Optimizer::averageHost(std::vector<double>& v) const {
    if (groupOf_.empty()) return;
    std::vector<double> sum(groupSize_.size(), 0.0);
    for (size_t j = 0; j < v.size(); ++j) sum[groupOf_[j]] += v[j];
    for (size_t j = 0; j < v.size(); ++j) v[j] = sum[groupOf_[j]] / double(groupSize_[groupOf_[j]]);
}

void Optimizer::averageDeviceRow(double* dev) const {
    if (groupOf_.empty()) return;
    std::vector<double> h(designIdx_.size());
    deviceDownload(h.data(), dev, h.size() * sizeof(double));
    averageHost(h);
    deviceUpload(dev, h.data(), h.size() * sizeof(double));
}

void Optimizer::averageStored(real* devStored) const {
    if (groupOf_.empty()) return;
    const size_t ns = pipe_->numStored();
    std::vector<real> a(ns);
    deviceDownload(a.data(), devStored, ns * sizeof(real));
    std::vector<double> v(designIdx_.size());
    for (size_t j = 0; j < v.size(); ++j) v[j] = double(a[designStored_[j]]);
    averageHost(v);
    for (size_t j = 0; j < v.size(); ++j) a[designStored_[j]] = real(v[j]);
    deviceUpload(devStored, a.data(), ns * sizeof(real));
}

size_t Optimizer::removeFloating(size_t* detached) {
    pipe_->updatePhysical(beta_);
    const std::vector<real> phys = pipe_->physicalDensity();
    std::vector<uint8_t> mask;
    const FloatingReport r = findFloating(pipe_->problem().grid, cls_, std::vector<float>(phys.begin(), phys.end()), 0.5, &mask);
    if (detached) *detached = r.detachedFeaturePieces;
    if (r.floatingVoxels == 0) return 0;
    std::vector<real> x = pipe_->design();
    size_t n = 0;
    if (!groupGrid_.empty()) {
        // Shape rules: a group loses its density if any member floats (keeps the design in the rule's subspace).
        std::vector<uint8_t> dropGroup;
        for (size_t e = 0; e < mask.size(); ++e)
            if (mask[e] && groupGrid_[e] >= 0) {
                if (size_t(groupGrid_[e]) >= dropGroup.size()) dropGroup.resize(size_t(groupGrid_[e]) + 1, 0);
                dropGroup[groupGrid_[e]] = 1;
            }
        for (size_t e = 0; e < x.size(); ++e)
            if (cls_[e] == Design && ((groupGrid_[e] >= 0 && size_t(groupGrid_[e]) < dropGroup.size() && dropGroup[groupGrid_[e]]) || mask[e]))
                if (x[e] != 0) { x[e] = 0; ++n; }
    } else {
        for (size_t e = 0; e < x.size(); ++e) if (mask[e] && x[e] != 0) { x[e] = 0; ++n; }
    }
    pipe_->setDesign(x);
    return n;
}

void Optimizer::updateOC() {
    Pipeline& p = *pipe_;
    const size_t ne = p.numStored();
    averageStored(p.dc());
    averageStored(p.dv());
    // Bracket for the Lagrange multiplier, scaled so the bisection is unit-independent.
    const double scale = std::max(-sum(ne, p.dc()) / std::max(sum(ne, p.dv()), 1e-300), 1e-300);
    double l1 = 0, l2 = 1e9 * scale;
    // Our dV/dx is 1/N per voxel, top3d's is 1, so its multiplier is ours divided by N.
    if (set_.ocLambdaMax > 0) l2 = set_.ocLambdaMax * double(p.numInPart());
    while ((l2 - l1) / (l1 + l2) > set_.ocBisectTol) {
        const double lmid = 0.5 * (l1 + l2);
        ocUpdate(ne, p.cls(), p.x(), p.dc(), p.dv(), real(lmid), real(set_.move), p.xNew());
        const double vol = p.updatePhysical(beta_, p.xNew());
        if (vol > volumeTarget()) l1 = lmid; else l2 = lmid;
    }
    deviceCopy(p.x(), p.xNew(), ne * sizeof(real));
}

// Constraint values g_i (<= 0 is feasible), objective / constraint gradient divisors, and the
// adaptive stress normalization. Shared by the CPU and GPU paths so both run the same iteration.
std::vector<double> Optimizer::constraintValues(const EvalResult& r, std::vector<double>& div) {
    const size_t m = cons_.size();
    std::vector<double> g(m);
    div.assign(m, 1.0);
    for (size_t c = 0; c < m; ++c) {
        const Con& k = cons_[c];
        if (k.kind == Con::Volume) {
            // Robust formulation: the dilated volume is limited, with the limit adapted every 20
            // iterations so that the nominal design uses volfrac (Wang, Lazarov & Sigmund 2011).
            if (!set_.robust) volLimit_ = volumeTarget();
            else if (volLimit_ == 0 || (iter_ % 20 == 1 && r.volumeNominal > 0))
                volLimit_ = r.volumeNominal > 0 ? set_.volfrac * r.volume / r.volumeNominal : set_.volfrac;
            g[c] = r.volume / volLimit_ - 1.0;
            div[c] = volLimit_;
        } else if (k.kind == Con::Compliance) {
            g[c] = r.compliance[k.lc] / set_.complianceLimit - 1.0;
            div[c] = set_.complianceLimit;
        } else if (k.kind == Con::Displacement) {
            const double lim = pipe_->problem().cases[k.lc].dispLimits[k.k].limit;
            g[c] = r.dispQ[k.lc][k.k] / lim - 1.0;
            div[c] = 0; // scaled on the host (host gradient)
        } else if (k.kind == Con::Length) {
            // Active once the projection has started (before, the design is grey and the
            // skeleton indicator means little).
            g[c] = lengthActive() ? r.lengthG / lengthEpsilon() - 1.0 : -1.0;
            div[c] = 0;
        } else if (k.kind == Con::Buckling) {
            // factor >= required  <=>  required * mu <= 1 (mu = 1 / factor, p-norm over the lowest modes)
            g[c] = bucklingActive() && size_t(k.lc) < r.buckleMu.size() ? set_.bucklingFactor * r.buckleMu[k.lc] - 1.0 : -1.0;
            div[c] = 0;
        } else {
            const double PN = r.stressPN[k.lc], smax = r.stressMax[k.lc];
            // Adaptive normalization: the p-norm over-estimates the maximum by a factor that depends
            // on the design; c tracks max/PN from the previous iterations (damped), and is treated
            // as a constant when differentiating.
            const double ratio = PN > 0 ? smax / PN : 1.0;
            // Once continuation has finished the update is damped harmonically, alpha_k = alpha * 10 / (10 + k):
            // with a constant alpha the constraint itself keeps moving and MMA settles into a small limit
            // cycle (measured on the L-bracket: period 5, 0.05 % in compliance) instead of converging.
            const double alpha = set_.stressAlpha * (continuationDone() ? 10.0 / (10.0 + itersAtFinal_) : 1.0);
            double& cn = stressNorm_[k.k];
            cn = cn == 0 ? ratio : alpha * ratio + (1 - alpha) * cn;
            g[c] = cn * PN / set_.stressLimit - 1.0;
            div[c] = 0; // stress rows are scaled on the host (multiplied by cn / limit)
        }
    }
    return g;
}

double Optimizer::objectiveDivisor(const EvalResult& r) {
    if (set_.formulation == Formulation::MinVolume) return 1.0; // volume fraction is already O(1)
    if (objScale_ == 0) objScale_ = r.objective > 0 ? r.objective : 1.0;
    return objScale_;
}

void Optimizer::updateMMA(const EvalResult& r) {
    if (gmma_) { updateMMAGpu(r); return; }
    Pipeline& p = *pipe_;
    const size_t ne = p.numElems();
    const int n = int(designIdx_.size());
    const bool minVol = set_.formulation == Formulation::MinVolume;
    const size_t ns = p.numStored();
    std::vector<real> dc(ns), dv(ns), tmp(ns);
    deviceDownload(dc.data(), p.dc(), ns * sizeof(real));
    deviceDownload(dv.data(), p.dv(), ns * sizeof(real));
    const double odiv = objectiveDivisor(r);
    std::vector<double> div;
    const std::vector<double> g = constraintValues(r, div);
    const int m = int(cons_.size());
    std::vector<double> x(n), df0(n), xmin(n, 0.0), xmax(n, 1.0);
    std::vector<std::vector<double>> dg(m, std::vector<double>(n, 0.0));
    const std::vector<real>& obj = minVol ? dv : dc;
    for (int j = 0; j < n; ++j) {
        x[j] = xHost_[designIdx_[j]];
        df0[j] = double(obj[designStored_[j]]) / odiv;
    }
    for (int c = 0; c < m; ++c) {
        const Con& k = cons_[c];
        if (k.kind == Con::Volume) {
            for (int j = 0; j < n; ++j) dg[c][j] = double(dv[designStored_[j]]) / div[c];
        } else if (k.kind == Con::Compliance) {
            deviceDownload(tmp.data(), p.dcCase(k.lc), ns * sizeof(real));
            for (int j = 0; j < n; ++j) dg[c][j] = double(tmp[designStored_[j]]) / div[c];
        } else if (k.kind == Con::Displacement) {
            const std::vector<real>& dd = r.dDisp[k.lc][k.k];
            const double sc = 1.0 / p.problem().cases[k.lc].dispLimits[k.k].limit;
            for (int j = 0; j < n; ++j) dg[c][j] = sc * double(dd[designIdx_[j]]);
        } else if (k.kind == Con::Length) {
            const double sc = lengthActive() ? 1.0 / lengthEpsilon() : 0.0;
            if (r.dLength.size() == ne)
                for (int j = 0; j < n; ++j) dg[c][j] = sc * double(r.dLength[designIdx_[j]]);
        } else if (k.kind == Con::Buckling) {
            if (bucklingActive() && size_t(k.lc) < r.dBuckle.size() && r.dBuckle[k.lc].size() == ne)
                for (int j = 0; j < n; ++j) dg[c][j] = set_.bucklingFactor * double(r.dBuckle[k.lc][designIdx_[j]]);
        } else {
            const std::vector<real>& ds = r.dStress[k.lc];
            const double sc = stressNorm_[k.k] / set_.stressLimit;
            if (ds.size() == ne)
                for (int j = 0; j < n; ++j) dg[c][j] = sc * double(ds[designIdx_[j]]);
        }
    }
    averageHost(df0);
    for (auto& row : dg) averageHost(row);
    mma_->update(x, df0, g, dg, xmin, xmax, moveLimit());
    std::vector<real> xn = xHost_;
    for (int j = 0; j < n; ++j) xn[designIdx_[j]] = real(x[j]);
    p.setDesign(xn);
    averageStored(p.x());
}

void Optimizer::updateMMAGpu(const EvalResult& r) {
    Pipeline& p = *pipe_;
    const size_t ne = p.numElems();
    const size_t n = designIdx_.size();
    const bool minVol = set_.formulation == Formulation::MinVolume;
    const double odiv = objectiveDivisor(r);
    std::vector<double> div;
    const std::vector<double> g = constraintValues(r, div);
    GpuMMA& M = *gmma_;
    // x is re-read from the pipeline's design buffer (rounded to `real`), exactly as the CPU
    // path does, so both paths run the same iteration.
    const uint32_t* idx = designIdxDev_.data();
    mmaGather(n, idx, p.x(), 1.0, M.x());
    mmaGather(n, idx, minVol ? p.dv() : p.dc(), odiv, M.df0dx());
    for (size_t c = 0; c < cons_.size(); ++c) {
        const Con& k = cons_[c];
        double* row = M.dfdx() + c * n;
        if (k.kind == Con::Volume) {
            mmaGather(n, idx, p.dv(), div[c], row);
        } else if (k.kind == Con::Compliance) {
            mmaGather(n, idx, p.dcCase(k.lc), div[c], row);
        } else if (k.kind == Con::Displacement) {
            const std::vector<real>& dd = r.dDisp[k.lc][k.k];
            const double sc = 1.0 / p.problem().cases[k.lc].dispLimits[k.k].limit;
            std::vector<double> h(n, 0.0);
            for (size_t j = 0; j < n; ++j) h[j] = sc * double(dd[designIdx_[j]]);
            deviceUpload(row, h.data(), n * sizeof(double));
        } else if (k.kind == Con::Length) {
            const double sc = lengthActive() ? 1.0 / lengthEpsilon() : 0.0;
            std::vector<double> h(n, 0.0);
            if (r.dLength.size() == ne)
                for (size_t j = 0; j < n; ++j) h[j] = sc * double(r.dLength[designIdx_[j]]);
            deviceUpload(row, h.data(), n * sizeof(double));
        } else if (k.kind == Con::Buckling) {
            std::vector<double> h(n, 0.0);
            if (bucklingActive() && size_t(k.lc) < r.dBuckle.size() && r.dBuckle[k.lc].size() == ne)
                for (size_t j = 0; j < n; ++j) h[j] = set_.bucklingFactor * double(r.dBuckle[k.lc][designIdx_[j]]);
            deviceUpload(row, h.data(), n * sizeof(double));
        } else {
            const std::vector<real>& ds = r.dStress[k.lc];
            const double sc = stressNorm_[k.k] / set_.stressLimit;
            std::vector<double> h(n, 0.0);
            if (ds.size() == ne)
                for (size_t j = 0; j < n; ++j) h[j] = sc * double(ds[designIdx_[j]]);
            deviceUpload(row, h.data(), n * sizeof(double));
        }
    }
    averageDeviceRow(M.df0dx());
    for (size_t c = 0; c < cons_.size(); ++c) averageDeviceRow(M.dfdx() + c * n);
    M.update(g, 0.0, 1.0, moveLimit());
    mmaScatter(n, idx, M.x(), p.x());
    averageStored(p.x()); // remove round-off drift between the members of a group
}

bool Optimizer::step(IterInfo& info) {
    if (finished_) return false;
    const double t0 = now();
    ++iter_;
    const bool early = set_.solverRtolEarly > set_.solverRtol && (penal_ < set_.penalEnd - 1e-12 || beta_ < 8);
    pipe_->solver().params().rtol = early ? set_.solverRtolEarly : set_.solverRtol;
    pipe_->setBuckling(bucklingActive());
    const EvalResult r = pipe_->evaluate(penal_, beta_, true);
    const double tEval = now();
    lastVolume_ = r.volume;
    info = IterInfo{};
    info.iter = iter_;
    info.objective = r.objective;
    info.volume = set_.robust ? r.volumeNominal : r.volume;
    info.penal = penal_;
    info.beta = beta_;
    info.pcgIters = r.pcgIters;
    info.compliance = r.compliance;
    info.lengthG = r.lengthG;
    info.bucklingSteps = r.bucklingSteps;
    for (double f : r.buckleFactor)
        if (f > 0) info.bucklingFactor = info.bucklingFactor == 0 ? f : std::min(info.bucklingFactor, f);
    for (size_t k = 0; k < stressCases_.size(); ++k) info.stressMax = std::max(info.stressMax, r.stressMax[stressCases_[k]]);

    std::vector<real> physOld;
    if (set_.changeOnPhysical) physOld = pipe_->physicalDensity(); // of the design just analysed

    if (set_.optimizer == OptimizerKind::OC) updateOC(); else updateMMA(r);
    sync();
    const double tUpdate = now();
    // Floating material: only in the final continuation stage, when the design is nearly black and
    // white (earlier, "connected at 0.5" means little and removal would fight the optimizer).
    if (set_.removeIslands && continuationDone() && itersAtFinal_ >= set_.removeIslandsAfter) {
        info.floatingRemoved = removeFloating(&info.detachedFeatures);
        if (info.floatingRemoved) lastRemovalIter_ = iter_;
    }
    for (size_t k = 0; k < stressCases_.size(); ++k) info.stressPN = std::max(info.stressPN, stressNorm_[k] * r.stressPN[stressCases_[k]]);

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
    // With floating-material removal, no stop before its first pass has run.
    const bool contDone = continuationDone() && (!set_.removeIslands || itersAtFinal_ >= set_.removeIslandsAfter);
    if (continuationDone()) ++itersAtFinal_;
    if (contDone && change < set_.tolChange) info.stopReason = "design change below tolerance";
    if (contDone && set_.tolObjective > 0 && info.stopReason.empty() && history_.size() >= 5) {
        // Plateau: objective varied by less than tolObjective (relative) over the last 5
        // iterations, all of which ran at the final continuation parameters.
        // The plateau is judged on what is being minimized: compliance, or the volume fraction.
        const bool mv = set_.formulation == Formulation::MinVolume;
        auto f = [mv](const IterInfo& h) { return mv ? h.volume : h.objective; };
        double lo = mv ? r.volume : r.objective, hi = lo;
        bool sameParams = true;
        for (size_t k = history_.size() - 5; k < history_.size(); ++k) {
            lo = std::min(lo, f(history_[k]));
            hi = std::max(hi, f(history_[k]));
            sameParams = sameParams && history_[k].penal == penal_ && history_[k].beta == beta_;
        }
        if (sameParams && (hi - lo) <= set_.tolObjective * std::abs(hi) && iter_ - lastRemovalIter_ >= 5) info.stopReason = "objective plateau";
    }
    if (contDone && info.stopReason.empty() && set_.formulation == Formulation::MinVolume && set_.minVolWindow > 0 &&
        history_.size() >= size_t(set_.minVolWindow) && iter_ - lastRemovalIter_ >= 5) {
        const IterInfo& h0 = history_[history_.size() - size_t(set_.minVolWindow)];
        if (h0.penal == penal_ && h0.beta == beta_ && h0.volume - r.volume <= set_.minVolTol * h0.volume)
            info.stopReason = "volume no longer falling";
    }
    // Buckling (THEORY 17.32): no convergence stop while the constraint is still violated by more
    // than 1 % or within 10 iterations of switching it on.
    if (bucklingActive() && !info.stopReason.empty()) {
        double gmax = -1;
        for (double m : r.buckleMu) gmax = std::max(gmax, set_.bucklingFactor * m - 1.0);
        if (bucklingOnIter_ < 0) bucklingOnIter_ = iter_;
        if (gmax > 0.01 || iter_ - bucklingOnIter_ < 10) info.stopReason.clear();
    }
    if (bucklingActive() && bucklingOnIter_ < 0) bucklingOnIter_ = iter_;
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
            ++sinceBeta_;
            bool settled = false;
            if (set_.betaMinEvery > 0 && sinceBeta_ >= set_.betaMinEvery && history_.size() >= 2) {
                const bool mv = set_.formulation == Formulation::MinVolume;
                auto f = [mv](const IterInfo& h) { return mv ? h.volume : h.objective; };
                const double a = f(info), b = f(history_[history_.size() - 1]), c = f(history_[history_.size() - 2]);
                const double lo = std::min({a, b, c}), hi = std::max({a, b, c});
                const bool same = history_[history_.size() - 2].beta == beta_ && history_[history_.size() - 2].penal == penal_;
                settled = same && hi - lo <= set_.stageTol * std::abs(hi);
            }
            if (settled || sinceBeta_ >= set_.betaEvery) {
                beta_ = std::min(set_.betaMax, 2 * beta_);
                sinceBeta_ = 0;
            }
        }
    }
    sync();
    info.seconds = now() - t0;
    // TOPOPT_PROFILE=1: where each iteration's time went (stderr).
    static const bool profile = std::getenv("TOPOPT_PROFILE") != nullptr;
    if (profile)
        std::fprintf(stderr, "[iter] %d: total %.3f s = evaluate %.3f (solves %.3f, %d PCG; buckling %.3f) + update %.3f + rest %.3f\n", iter_, info.seconds,
                     tEval - t0, r.solveSeconds, r.pcgIters, r.bucklingSeconds, tUpdate - tEval, now() - tUpdate);
    history_.push_back(info);
    if (!info.stopReason.empty()) finished_ = true;
    return !finished_;
}

} // namespace topopt::gpu
