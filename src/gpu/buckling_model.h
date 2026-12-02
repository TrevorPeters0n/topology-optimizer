// The pieces of a linear buckling analysis on the solver's stored voxels (THEORY 17.28, 17.32):
// geometric stiffness from a displacement field, Lanczos for the lowest buckling modes, and what
// the sensitivity of a buckling mode needs (geometric energy per voxel, the adjoint load).
// Used by the final-part check (buckling.cpp) and by the optimizer's buckling constraint
// (pipeline.cpp). All vectors are in the solver's STORED order: 3 per stored node, 1 per stored voxel.
#pragma once
#include "../core/grid.h"
#include "../core/problem.h"
#include "solver.h"
#include <array>
#include <chrono>
#include <vector>

namespace topopt::gpu {

struct LanczosOptions {
    int maxIter = 60;          // steps (one K solve each)
    int modes = 1;             // positive modes wanted (largest mu = lowest buckling factors)
    double tol = 1e-3;         // stop when the residual estimates of all wanted modes are below tol
    double solveRtol = 1e-9;
};

// Wall-clock seconds spent in the model's pieces since the last reset (for profiling).
struct BucklingTiming {
    double solve = 0, applyK = 0, applyKG = 0, state = 0;
    int solves = 0;
};

struct BucklingMode {
    double mu = 0;             // 1 / buckling factor (largest first); <= 0: none
    double residual = 1;
    std::vector<double> phi;   // K-normalized (phi^T K phi = 1), stored order
};

class BucklingModel {
public:
    BucklingModel(GpuSolver& solver, const Material& m);

    size_t storedNodes() const { return nn_; }
    BucklingTiming& timing() { return timing_; }
    size_t storedElems() const { return ne_; }
    size_t gridElem(size_t q) const { return elemAt_.empty() ? q : size_t(elemAt_[q]); }
    size_t gridNode(size_t q) const { return nodeAt_.empty() ? q : size_t(nodeAt_[q]); }
    const std::array<int32_t, 8>& elemNodes(size_t q) const { return en_[q]; }

    // Stress state: u (stored order), and per stored voxel the share of the solid modulus it
    // carries for the geometric stiffness (0 or below voidBelow: no geometric stiffness).
    void setState(const std::vector<double>& u, const std::vector<double>& relG, double voidBelow = 1e-3);
    // The solver's current Dirichlet mask (call after the solver's setup for the load case).
    void loadMask();
    void applyMask(std::vector<double>& v) const;

    void applyKG(const std::vector<double>& x, std::vector<double>& y) const; // y = K_G x (masked)
    void applyK(const std::vector<double>& x, std::vector<double>& y);        // y = K x
    // guess: x holds the initial guess (else zero).
    void solveK(const std::vector<double>& rhs, std::vector<double>& x, double rtol, int* iters = nullptr, bool guess = false);

    // Lanczos on -K^-1 K_G (THEORY 17.28). start: optional start vector (e.g. the previous
    // modes); otherwise a fixed random one. Returns up to opt.modes modes with mu > 0.
    std::vector<BucklingMode> lanczos(const LanczosOptions& opt, const std::vector<double>* start, int* steps = nullptr, int* solveIters = nullptr);

    // One step of block inverse iteration from earlier modes (THEORY 17.32): Y = K^-1 (-K_G) X
    // (initial guesses: `prevY`, updated), then Rayleigh-Ritz on span[X, Y]. Much cheaper than
    // Lanczos while the design changes little between optimizer iterations.
    std::vector<BucklingMode> refine(const std::vector<BucklingMode>& X, std::vector<std::vector<double>>& prevY, double solveRtol, int* solveIters = nullptr);

    // Per stored voxel: phi_e^T K_G,e phi_e with the voxel's SOLID stress (relG = 1), i.e. the
    // geometric energy per unit of relG.
    void geometricEnergy(const std::vector<double>& phi, std::vector<double>& out) const;
    // The adjoint load d/du [ phi^T (-K_G(u)) phi ] (stored order, masked).
    void adjointLoad(const std::vector<double>& phi, std::vector<double>& out) const;

private:
    GpuSolver& solver_;
    Grid g_;
    double lambdaL_ = 0, muL_ = 0;
    size_t nn_ = 0, ne_ = 0;
    std::vector<int32_t> nodeAt_, elemAt_;
    std::vector<std::array<int32_t, 8>> en_;
    std::array<std::vector<uint32_t>, 8> colour_;   // voxels of one colour share no node
    std::vector<double> relG_;
    std::vector<std::array<double, 6>> sig0_;       // solid stress x h per stored voxel
    std::vector<uint8_t> mask_;
    DeviceBuffer<double> dA_, dB_;
    mutable BucklingTiming timing_;
};

} // namespace topopt::gpu
