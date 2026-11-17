// Optimization loop: continuation, OC / MMA updates, stopping criteria.
// Stateful and steppable so the GUI can run it with live preview, pause and resume.
#pragma once
#include "../core/mma.h"
#include "pipeline.h"
#include <memory>
#include <string>
#include <vector>

namespace topopt::gpu {

struct IterInfo {
    int iter = 0;
    double objective = 0;   // weighted compliance of the design BEFORE this iteration's update [N mm]
    double volume = 0;      // volume fraction of that design
    double change = 0;      // max density change over design voxels (physical density by default, see OptSettings)
    double penal = 0, beta = 0;
    int pcgIters = 0;
    double seconds = 0;     // wall time of this iteration
    std::vector<double> compliance;
    double stressMax = 0;   // largest relaxed von Mises over the constrained voxels and load cases [MPa] (stress constraint only)
    double stressPN = 0;    // largest normalized p-norm c * PN [MPa]; this is what is held below the limit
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
    EvalResult evaluateCurrent() { return pipe_->evaluate(penal_, beta_, false); }

private:
    void updateOC();
    void updateMMA(const EvalResult& r);
    bool continuationDone() const;

    OptSettings set_;
    std::unique_ptr<Pipeline> pipe_;
    std::unique_ptr<MMA> mma_;
    std::vector<uint32_t> designIdx_;
    std::vector<real> xHost_;
    double penal_ = 1, beta_ = 0;
    int iter_ = 0, sincePenal_ = 0, sinceBeta_ = 0;
    double objScale_ = 0;
    std::vector<int> stressCases_;      // load cases that carry a stress constraint
    std::vector<double> stressNorm_;    // adaptive normalization c per constraint (0 = not initialised)
    int itersAtFinal_ = 0;              // iterations done since continuation finished
    bool finished_ = false;
    std::vector<IterInfo> history_;
};

} // namespace topopt::gpu
