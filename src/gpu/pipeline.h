// GPU evaluation of the design chain:
//   x --filter--> xTilde --projection--> xPhys --SIMP--> E --FE solves--> compliance
// and the adjoint/chain-rule sensitivities back to x. See docs/THEORY.md sections 4-5.
#pragma once
#include "../core/problem.h"
#include "solver.h"
#include <memory>
#include <vector>

namespace topopt::gpu {

struct EvalResult {
    double objective = 0;            // sum_i w_i f_i^T u_i  [N mm]
    double volume = 0;               // mean xPhys over in-part voxels [-]
    std::vector<double> compliance;  // per load case (0 for disabled cases)
    std::vector<SolveStats> stats;   // per load case
    int pcgIters = 0;                // total over load cases (including adjoint solves)
    // Stress constraint (settings.stressConstraint), per load case: p-norm and maximum of the
    // relaxed von Mises stress [MPa]; with wantGrad also d(p-norm)/dx on the host.
    std::vector<double> stressPN, stressMax;
    std::vector<std::vector<real>> dStress;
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
    std::vector<real> physicalDensity() const { return dense(xPhys_.data()); }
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
    DeviceBuffer<double> rhs_;
    std::vector<int> bcGroup_; // load cases with identical supports share a group
    int currentGroup_ = -1;
    std::unique_ptr<GpuSolver> solver_;
};

} // namespace topopt::gpu
