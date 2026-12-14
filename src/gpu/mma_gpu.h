// MMA on the GPU: the same algorithm as topopt::MMA (src/core/mma.cpp), with the
// per-variable loops as kernels and the (m+1)x(m+1) Newton system solved on the
// host. The CPU class stays the reference (tests/test_mma_gpu.cpp compares the
// two iterate by iterate). See docs/THEORY.md section 6.
//
// Memory: 15 n + 2 m n doubles (P overwrites the constraint gradients in place).
// Bounds are the same for every variable (xmin, xmax scalars), which is all the
// optimizer needs.
#pragma once
#include "device.h"
#include "kernels.h"
#include <vector>

namespace topopt::gpu {

class GpuMMA {
public:
    GpuMMA(size_t n, int m);

    // Device buffers the caller fills before update(): x (in/out), df0dx[n],
    // dfdx[m*n] (row i = gradient of constraint i). dfdx and df0dx are
    // overwritten during update().
    double* x() { return x_.data(); }
    double* df0dx() { return p0_.data(); }
    double* dfdx() { return P_.data(); }

    void update(const std::vector<double>& fval, double xmin, double xmax, double move);

    // Convenience for tests: host vectors in and out (same signature as topopt::MMA).
    void update(std::vector<double>& x, const std::vector<double>& df0dx, const std::vector<double>& fval,
                const std::vector<std::vector<double>>& dfdx, double xmin, double xmax, double move);

    double lastSubproblemResidual() const { return lastResidual_; }
    int iteration() const { return iter_; }
    int lastNewtonSteps() const { return newtonSteps_; }
    int dualFallbacks() const { return dualFallbacks_; } // dual solves that did not converge
    size_t n() const { return n_; }

    double asyInit = 0.5, asyIncr = 1.2, asyDecr = 0.7, albefa = 0.1;
    double cPenalty = 1000.0, dPenalty = 1.0, a0 = 1.0;
    // Solve the subproblem through its dual (THEORY 6.5): the same barrier problem the interior
    // point ends on (barrier 1e-7), with x(lambda) per variable and Newton in the m multipliers,
    // ~10 passes over the variables instead of ~1000. Falls back to the interior point if it does
    // not converge. Off by default so that the GPU class stays an iterate-by-iterate copy of the
    // CPU one; the optimizer switches it on.
    bool dualSubsolver = false;

private:
    void subsolve(const std::vector<double>& b);
    bool subsolveDual(const std::vector<double>& b);
    std::vector<double> lamDual_; // last multipliers (warm start)

    size_t n_;
    int m_, iter_ = 0, newtonSteps_ = 0, dualFallbacks_ = 0;
    DeviceBuffer<double> x_, xold1_, xold2_, low_, upp_, alfa_, beta_, p0_, q0_, xsi_, eta_, dx_, xo_, xsio_, etao_;
    DeviceBuffer<double> P_, Q_;
    DeviceBuffer<double> lam_, dlam_, partial_, result_;
    double lastResidual_ = 0;
};

// dst[j] = src[idx[j]] / div and dst[idx[j]] = src[j]: move between the per-voxel fields of
// the pipeline and the compact design-variable vectors of MMA.
void mmaGather(size_t n, const uint32_t* idx, const real* src, double div, double* dst);
void mmaScatter(size_t n, const uint32_t* idx, const double* src, real* dst);

} // namespace topopt::gpu
