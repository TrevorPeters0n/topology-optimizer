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
    int maxIter = 400;        // inner (float32) CG iterations over all refinement steps
    int chebDegree = 3;       // Chebyshev steps per pre/post smoothing
    // Smoother targets eigenvalues in [lmax/ratio, lmax]. 30 (was 4): measured 17-20 % fewer PCG
    // iterations on the bracket mid-run and late in the run (tests/diag_smoother.cpp, MILESTONES).
    double chebRatio = 30.0;
    size_t maxCoarseDofs = 60000; // refuse a direct coarsest solve bigger than this
    // When full coarsening stops (an axis became odd) with more coarsest dofs than this, keep
    // halving the axes that still can (semi-coarsening, docs/THEORY.md section 3.6).
    size_t semiCoarsenAbove = 20000;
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
    // activeElems (grid-sized, non-zero = part of the model): only these voxels and the nodes
    // touching them are stored on the GPU (docs/THEORY.md section 16). nullptr: every voxel.
    // All device vectors below are in STORED order; the host convenience functions take and
    // return grid-ordered (dense) vectors.
    GpuSolver(const Grid& grid, double nu, SolverParams params = {}, const std::vector<uint8_t>* activeElems = nullptr);
    ~GpuSolver();

    const Grid& grid() const { return levels_[0].grid; }
    int numLevels() const { return int(levels_.size()); }
    SolverParams& params() { return params_; }

    // Fine-level inputs (device). Fill, then call setup().
    real* modulusH() { return levels_[0].Eh.data(); }          // Eh[e] = E_e * h  [N/mm], stored voxels
    void setModulusH(const std::vector<real>& EhGrid);         // grid-ordered host values
    void setDirichlet(const std::vector<uint8_t>& maskHost) { levels_[0].userMask.upload(maskHost); masksDirty_ = true; } // grid nodes

    // Level summary for reports: grid size and how each level was coarsened.
    int levelNx(int l) const { return levels_[l].grid.nx; }
    int levelNy(int l) const { return levels_[l].grid.ny; }
    int levelNz(int l) const { return levels_[l].grid.nz; }
    int levelHalved(int l) const { return levels_[l].dims.halved; }

    // Storage of the fine level: dims (with the device maps), stored counts, host maps
    // (empty when everything is stored).
    const Dims& fineDims() const { return levels_[0].dims; }
    size_t storedNodes() const { return size_t(levels_[0].dims.nodes()); }
    size_t storedElems() const { return size_t(levels_[0].dims.elems()); }
    const std::vector<int32_t>& nodeList() const { return levels_[0].hNodeAt; } // stored -> grid
    const std::vector<int32_t>& elemList() const { return levels_[0].hElemAt; }
    const std::vector<int32_t>& elemIndex() const { return levels_[0].hElemOf; } // grid -> stored / -1

    // Rebuild coarse moduli, masks, diagonals and the coarsest factorization.
    void setup();

    // Solve K u = f. u (device, double, 3 * stored nodes) is used as the initial guess.
    SolveStats solve(const double* fDevice, double* uDevice);
    // Host convenience, grid-ordered vectors (3 * grid nodes): u is in/out.
    SolveStats solve(const std::vector<double>& f, std::vector<double>& u);

    // y = K x on the fine level (device pointers, double).
    void apply(const double* x, double* y);
    const uint8_t* effectiveMask() const { return levels_[0].effMask.data(); }
    double setupSeconds() const { return setupSeconds_; }

private:
    struct Level {
        Grid grid;
        Dims dims{};
        DeviceBuffer<int32_t> nodeOf, nodeAt, elemOf, elemAt; // empty: everything stored
        std::vector<int32_t> hNodeAt, hElemAt, hElemOf;       // host copies (level 0 and coarsest)
        DeviceBuffer<real> Eh, invDiag;
        DeviceBuffer<uint8_t> userMask, effMask;              // userMask: grid nodes; effMask: stored
        DeviceBuffer<real> x, b, r, d; // level 0 only allocates r, d (x/b are PCG's z/r)
        double edge[3] = {1, 1, 1};    // element edges in fine voxel sizes
        double scale = 1;              // Eh of this level = mean modulus * h * scale
        KE24 ke{};                     // unit element matrix with Eh (= keBox(edge) / scale)
        double lmax = 0, kdiag[3] = {0, 0, 0};
    };
    void vcycle(int l, const real* b, real* x);
    void smooth(Level& L, const real* b, real* x, bool zeroInit);

    SolverParams params_;
    KE24 ke_;
    double lmax_ = 0, kdiag_ = 0;
    std::vector<Level> levels_;
    DeviceBuffer<double> r_, p_, q_; // outer residual (double), masked load, scratch
    DeviceBuffer<real> rf_, z_;      // inner CG residual and preconditioned residual (float32)
    DeviceBuffer<real> pf_, qf_, df_; // inner CG direction, K p, correction (float32)
    std::unique_ptr<RefFE> coarse_;
    std::vector<float> hostB_, hostX_;
    bool masksDirty_ = true;
    double setupSeconds_ = 0;
};

} // namespace topopt::gpu
