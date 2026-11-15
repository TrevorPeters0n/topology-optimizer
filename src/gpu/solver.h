// Matrix-free multigrid-preconditioned CG on the GPU. See docs/THEORY.md section 3.
// Mixed precision: the CG iteration (u, f, residual, search direction and its
// operator application) runs in double; the multigrid V-cycle preconditioner
// runs in `real` (float32).
#pragma once
#include "../core/element.h"
#include "../core/grid.h"
#include "device.h"
#include "kernels.h"
#include <memory>
#include <vector>

namespace topopt { class RefFE; }

namespace topopt::gpu {

struct SolverParams {
    double rtol = 1e-5;       // stop when ||r|| / ||f|| <= rtol
    int maxIter = 400;
    int chebDegree = 3;       // Chebyshev steps per pre/post smoothing
    double chebRatio = 4.0;   // smoother targets eigenvalues in [lmax/ratio, lmax]
    size_t maxCoarseDofs = 60000; // refuse a direct coarsest solve bigger than this
    int maxLevels = 8;
    bool verbose = false;
};

struct SolveStats {
    int iters = 0;
    double relRes = 0;      // recursive residual at exit
    double trueRelRes = 0;  // ||f - K u|| / ||f|| recomputed at exit
    double seconds = 0;
    bool converged = false;
};

class GpuSolver {
public:
    GpuSolver(const Grid& grid, double nu, SolverParams params = {});
    ~GpuSolver();

    const Grid& grid() const { return levels_[0].grid; }
    int numLevels() const { return int(levels_.size()); }
    SolverParams& params() { return params_; }

    // Fine-level inputs (device). Fill, then call setup().
    real* modulusH() { return levels_[0].Eh.data(); }          // Eh[e] = E_e * h  [N/mm]
    void setModulusH(const std::vector<real>& EhHost) { levels_[0].Eh.upload(EhHost); }
    void setDirichlet(const std::vector<uint8_t>& maskHost) { levels_[0].userMask.upload(maskHost); masksDirty_ = true; }

    // Rebuild coarse moduli, masks, diagonals and the coarsest factorization.
    void setup();

    // Solve K u = f. u (device, double, 3*numNodes) is used as the initial guess.
    SolveStats solve(const double* fDevice, double* uDevice);
    // Host convenience: u is in/out.
    SolveStats solve(const std::vector<double>& f, std::vector<double>& u);

    // y = K x on the fine level (device pointers, double).
    void apply(const double* x, double* y);
    const uint8_t* effectiveMask() const { return levels_[0].effMask.data(); }
    double setupSeconds() const { return setupSeconds_; }

private:
    struct Level {
        Grid grid;
        Dims dims{};
        DeviceBuffer<real> Eh, invDiag;
        DeviceBuffer<uint8_t> userMask, effMask;
        DeviceBuffer<real> x, b, r, d; // level 0 only allocates r, d (x/b are PCG's z/r)
    };
    void vcycle(int l, const real* b, real* x);
    void smooth(Level& L, const real* b, real* x, bool zeroInit);

    SolverParams params_;
    KE24 ke_;
    double lmax_ = 0, kdiag_ = 0;
    std::vector<Level> levels_;
    DeviceBuffer<double> r_, p_, q_; // outer CG vectors (double)
    DeviceBuffer<real> rf_, z_;      // preconditioner input/output (float32)
    std::unique_ptr<RefFE> coarse_;
    std::vector<float> hostB_, hostX_;
    bool masksDirty_ = true;
    double setupSeconds_ = 0;
};

} // namespace topopt::gpu
