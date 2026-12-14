// GPU evaluation of the design chain:
//   x --filter--> xTilde --projection--> xPhys --SIMP--> E --FE solves--> compliance
// and the adjoint/chain-rule sensitivities back to x. See docs/THEORY.md sections 4-5.
#pragma once
#include "../core/problem.h"
#include "../core/am_filter.h"
#include "buckling_model.h"
#include "solver.h"
#include <memory>
#include <vector>

namespace topopt::gpu {

struct EvalResult {
    double objective = 0;            // sum_i w_i f_i^T u_i  [N mm]
    double volume = 0;               // mean xPhys over in-part voxels [-] (robust: of the dilated design)
    double volumeNominal = 0;        // of the nominal design (= volume unless robust)
    std::vector<double> compliance;  // per load case (0 for disabled cases)
    std::vector<SolveStats> stats;   // per load case
    int pcgIters = 0;                // total over load cases (including adjoint solves)
    double solveSeconds = 0;         // wall time in static and adjoint solves (profiling)
    double bucklingSeconds = 0;      // wall time in the buckling constraint (profiling)
    // Stress constraint (settings.stressConstraint), per load case: p-norm and maximum of the
    // relaxed von Mises stress [MPa]; with wantGrad also d(p-norm)/dx on the host.
    std::vector<double> stressPN, stressMax;
    std::vector<std::vector<real>> dStress;
    // Deflection limits (LoadCase::dispLimits), per load case and limit: the measure q [mm] and,
    // with wantGrad, dq/dx on the host (grid-ordered).
    std::vector<std::vector<double>> dispQ;
    std::vector<std::vector<std::vector<real>>> dDisp;
    // Length-scale constraint (settings.minThickness > 0): g and, with wantGrad, dg/dx (host, grid).
    double lengthG = 0;
    std::vector<real> dLength;
    // Buckling constraint (settings.bucklingFactor > 0, when switched on), per load case: the p-norm
    // of mu = 1 / buckling factor over the lowest modes, the lowest factor itself (0 = none found)
    // and, with wantGrad, d(mu p-norm)/dx (host, grid). Empty when off.
    std::vector<double> buckleMu, buckleFactor;
    std::vector<std::vector<real>> dBuckle;
    int bucklingSteps = 0;           // Lanczos steps over the load cases
};

class Pipeline {
public:
    Pipeline(const Problem& problem, const OptSettings& settings);

    const Problem& problem() const { return prob_; }
    size_t numElems() const { return gne_; }        // voxels of the grid (host fields are grid-ordered)
    // Device arrays (x(), dc(), dv(), ...) hold only the stored voxels: the part (class != Outside),
    // in grid order (docs/THEORY.md section 16). numStored() is their length.
    size_t numStored() const { return ne_; }
    // Grid-ordered host copy of a stored per-voxel device array (zero outside the part).
    std::vector<real> dense(const real* storedDevice) const;
    // Stored index of grid voxel e, or -1 if it is not stored.
    long long storedIndex(size_t e) const;
    size_t numInPart() const { return nInPart_; }
    // Part volume in voxels: the sum of fill fractions (= numInPart() without a fill field).
    double partVolumeVoxels() const { return partVol_; }

    void setDesign(const std::vector<real>& x);   // passive voxels are overwritten (1 / 0)
    std::vector<real> design() const { return dense(x_.data()); }
    // The density that is built: the nominal design (robust), the printed one (overhang filter),
    // or plain xPhys.
    std::vector<real> physicalDensity();
    // The field the part is exported from (filtered density; with the overhang filter, clipped
    // where the filter removed unsupported material).
    std::vector<real> exportField();
    std::vector<real> filteredDensity() const { return dense(xTilde_.data()); }
    // Von Mises stress [MPa] and displacement magnitude [mm] per voxel for a load case, from the
    // displacements of the last evaluate(). Voxels with physical density below `threshold` get 0.
    // Uses the sensitivity buffers as scratch: call it between optimizer steps, not inside one.
    void stress(int loadCase, double threshold, std::vector<real>& vonMises, std::vector<real>& dispMag);
    std::vector<double> displacement(int loadCase) const; // grid-ordered, 3 per grid node

    // xTilde, xPhys from the design buffer `x` (default: current design). Returns volume fraction.
    double updatePhysical(double beta, const real* xDevice = nullptr);

    // Full analysis at SIMP exponent `penal` and projection sharpness `beta`.
    // With wantGrad the device buffers dc() and dv() hold d objective / dx and d volume / dx.
    EvalResult evaluate(double penal, double beta, bool wantGrad);

    real* x() { return x_.data(); }
    real* xNew() { return xNew_.data(); }
    real* dc() { return dc_.data(); }
    // d compliance_i / dx for load case i (unweighted), when the settings ask for per-case
    // compliance gradients (MinVolume with a compliance limit); nullptr otherwise.
    real* dcCase(int i) { return perCase_ ? dcCase_[i].data() : nullptr; }
    real* dv() { return dv_.data(); }
    const uint8_t* cls() const { return cls_.data(); }
    Dims dims() const { return dims_; }
    GpuSolver& solver() { return *solver_; }
    void resetWarmStart();
    // Buckling constraint on or off for the next evaluations (THEORY 17.32).
    void setBuckling(bool on) { bucklingOn_ = on; }
    // The last buckling modes per load case, and handing them to a new run on the same grid and
    // voxels (a correction rerun starts from the design just found: its modes are already known,
    // so it starts with the cheap update instead of Lanczos). Modes of another size are ignored.
    const std::vector<std::vector<BucklingMode>>& bucklingModes() const { return buckleModes_; }
    void setBucklingModes(std::vector<std::vector<BucklingMode>> m) { buckleModes_ = std::move(m); }

private:
    Problem prob_;
    OptSettings set_;
    size_t ne_ = 0, nn_ = 0, nInPart_ = 0;   // ne_, nn_: STORED voxels / nodes
    size_t gne_ = 0, gnn_ = 0;                // grid voxels / nodes
    template <class T> std::vector<T> toStored(const std::vector<T>& gridElems) const;
    template <class T> std::vector<T> toGrid(const std::vector<T>& storedElems) const;
    std::vector<double> dofsToStored(const std::vector<double>& gridDofs) const;
    std::vector<double> dofsToGrid(const std::vector<double>& storedDofs) const;
    Dims dims_{};
    real R_ = 0; // filter radius in voxels
    DeviceBuffer<uint8_t> cls_;
    double partVol_ = 0;
    DeviceBuffer<real> fill_, fillOverVol_;   // partial-volume model only (Problem::fill)
    const real* fillPtr() const { return fill_.size() ? fill_.data() : nullptr; }
    DeviceBuffer<real> x_, xNew_, xTilde_, xPhys_, dc_, dv_, invW_, tmp_;
    std::vector<DeviceBuffer<double>> f_, u_; // per load case, double
    bool perCase_ = false;
    std::vector<DeviceBuffer<real>> dcCase_;  // per load case (MinVolume with a compliance limit)
    // stress constraint only
    DeviceBuffer<real> sig_, gS_;
    std::vector<DeviceBuffer<double>> lam_;   // adjoint per load case (warm start)
    std::vector<std::vector<DeviceBuffer<double>>> lamD_; // deflection-limit adjoints per case and limit (warm start)
    DeviceBuffer<real> gD_;                   // scratch for deflection-limit gradients
    // Manufacturing rules.
    std::unique_ptr<AMFilter> am_;
    std::vector<double> amBlue_, amXi_;       // grid-ordered blueprint / printed density of the last update
    DeviceBuffer<real> xAlt_;                 // robust: dilated / nominal projection scratch
    double volNominal_ = 0;
    double etaFE() const { return set_.robust ? set_.eta + set_.robustDelta : set_.eta; }
    double etaV() const { return set_.robust ? set_.eta - set_.robustDelta : set_.eta; }
    double lastBeta_ = 0;
    // d/dxPhys -> d/dxTilde (through the overhang filter when on, then the projection at eta).
    void chainToTilde(real* buf, double beta, bool throughAM, double eta);
    double volumeOf(const real* dens) const;
    DeviceBuffer<double> rhs_;
    std::vector<int> bcGroup_; // load cases with identical supports share a group
    int currentGroup_ = -1;
    std::unique_ptr<GpuSolver> solver_;
    // Buckling constraint (THEORY 17.32).
    bool bucklingOn_ = false;
    std::unique_ptr<BucklingModel> buckle_;
    std::vector<std::vector<BucklingMode>> buckleModes_;      // per load case: the last modes
    std::vector<std::vector<std::vector<double>>> buckleY_;   // their K^-1 K_G images (initial guesses)
    std::vector<std::vector<double>> buckleW_;                // the last adjoint (initial guess)
    std::vector<int> buckleSince_;                            // evaluations since the last Lanczos
    std::vector<int> buckleEvery_;                            // Lanczos interval (10..40, adaptive)
    DeviceBuffer<double> bufPhi_, bufW_;
    DeviceBuffer<real> gB_;
    void evaluateBuckling(size_t loadCase, double penal, double beta, bool wantGrad, EvalResult& res);
};

} // namespace topopt::gpu
