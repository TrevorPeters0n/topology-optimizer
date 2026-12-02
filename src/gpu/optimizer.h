// Optimization loop: continuation, OC / MMA updates, stopping criteria.
// Stateful and steppable so the GUI can run it with live preview, pause and resume.
#pragma once
#include "../core/mma.h"
#include "mma_gpu.h"
#include "pipeline.h"
#include <memory>
#include <string>
#include <vector>

namespace topopt::gpu {

struct IterInfo {
    int iter = 0;
    double objective = 0;   // weighted compliance of the design BEFORE this iteration's update [N mm]
                            // (also with Formulation::MinVolume, where `volume` is what is minimized)
    double volume = 0;      // volume fraction of that design
    double change = 0;      // max density change over design voxels (physical density by default, see OptSettings)
    double penal = 0, beta = 0;
    int pcgIters = 0;
    double seconds = 0;     // wall time of this iteration
    std::vector<double> compliance;
    double stressMax = 0;   // largest relaxed von Mises over the constrained voxels and load cases [MPa] (stress constraint only)
    double stressPN = 0;    // largest normalized p-norm c * PN [MPa]; this is what is held below the limit
    double lengthG = 0;           // minimum-thickness constraint value g (<= lengthEps when met)
    double bucklingFactor = 0;    // lowest buckling factor of the voxel model (0 = not evaluated / none)
    int bucklingSteps = 0;        // Lanczos steps this iteration
    size_t floatingRemoved = 0;   // Design voxels of floating pieces set to 0 after this update (removeIslands)
    size_t detachedFeatures = 0;  // feature pieces not connected to the main one (reported, never removed)
    std::string stopReason; // non-empty on the last iteration
};

class Optimizer {
public:
    Optimizer(const Problem& problem, const OptSettings& settings, InitialDensitySource* init = nullptr);

    // Performs one design iteration. Returns false once a stopping criterion is met.
    bool step(IterInfo& info);
    bool finished() const { return finished_; }
    const std::vector<IterInfo>& history() const { return history_; }
    Pipeline& pipeline() { return *pipe_; }
    double penal() const { return penal_; }
    double beta() const { return beta_; }
    // Analysis of the current design without updating it (final report).
    // The minimum-thickness limit in use now (lengthEps scaled by the volume, see problem.h).
    double lengthEpsilon() const;
    EvalResult evaluateCurrent() { pipe_->solver().params().rtol = set_.solverRtol; return pipe_->evaluate(penal_, beta_, false); }

private:
    void updateOC();
    void updateMMA(const EvalResult& r);
    void updateMMAGpu(const EvalResult& r);
    std::vector<double> constraintValues(const EvalResult& r, std::vector<double>& div);
    double objectiveDivisor(const EvalResult& r);

    // MMA constraints, in order. lc = load case; k = index into stressCases_ / stressNorm_.
    // Displacement: k = index into the load case's dispLimits.
    // Length: the minimum-thickness constraint (active once the projection has started).
    // Buckling: per load case, the required buckling factor (THEORY 17.32), active once beta >=
    // bucklingBetaStart.
    struct Con { enum Kind { Volume, Stress, Compliance, Displacement, Length, Buckling } kind; int lc; int k; };
    std::vector<Con> cons_;
    bool continuationDone() const;
    double moveLimit() const;

    OptSettings set_;
    std::unique_ptr<Pipeline> pipe_;
    std::unique_ptr<MMA> mma_;
    std::unique_ptr<GpuMMA> gmma_;
    DeviceBuffer<uint32_t> designIdxDev_;
    std::vector<uint32_t> designIdx_;     // design voxels, grid index (host fields)
    std::vector<uint32_t> designStored_;  // the same voxels, stored index (device arrays)
    std::vector<real> xHost_;
    double penal_ = 1, beta_ = 0;
    int iter_ = 0, sincePenal_ = 0, sinceBeta_ = 0;
    double objScale_ = 0;
    double volLimit_ = 0;               // robust: limit on the dilated volume (adapted)
    double volumeTarget() const;        // volfrac, or the volume-continuation limit of this iteration
    bool lengthActive() const { return beta_ > 0 && beta_ >= set_.lengthBetaStart; }
    bool bucklingActive() const { return set_.bucklingFactor > 0 && beta_ > 0 && beta_ >= set_.bucklingBetaStart; }
    double lastVolume_ = 1;             // volume of the design last analysed (minimum volume)
    std::vector<int> stressCases_;      // load cases that carry a stress constraint
    std::vector<double> stressNorm_;    // adaptive normalization c per constraint (0 = not initialised)
    int itersAtFinal_ = 0;              // iterations done since continuation finished
    int lastRemovalIter_ = -1000;       // iteration of the last floating-material removal
    int bucklingOnIter_ = -1;           // iteration the buckling constraint switched on
    bool finished_ = false;
    std::vector<IterInfo> history_;
    // Shape rules: compact group of each design variable j (empty = no grouping), group sizes.
    std::vector<int32_t> groupOf_;
    std::vector<int32_t> groupSize_;
    void averageHost(std::vector<double>& v) const;    // over design variables (length n)
    void averageDeviceRow(double* dev) const;          // device row of n doubles
    void averageStored(real* devStored) const;         // device stored-voxel array (dc, dv, x)
    // Floating material: zero the design of pieces without a feature; returns the voxels removed.
    size_t removeFloating(size_t* detached);
    std::vector<uint8_t> cls_;                          // voxel classes (grid)
    std::vector<int32_t> groupGrid_;                    // shape-rule group per grid voxel (or empty)
};

} // namespace topopt::gpu
