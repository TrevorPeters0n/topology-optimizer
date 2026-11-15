// CPU double-precision reference FE: assembled sparse matrix + direct solve.
// Used (a) by the validation tests as the "truth" for small meshes and
// (b) as the coarsest-level solver of the GPU multigrid.
// This is the ONLY place a global matrix is assembled, and only for small grids.
#pragma once
#include "element.h"
#include "grid.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace topopt {

class RefFE {
public:
    // Eh[e] = modulus * h of element e [N/mm]; mask[n] = Dirichlet bits.
    // DOFs that end up with a zero diagonal (touching only zero-stiffness
    // elements) are fixed automatically.
    RefFE(const Grid& g, const KE24& ke0, const std::vector<double>& Eh, const std::vector<uint8_t>& mask);
    ~RefFE();
    RefFE(const RefFE&) = delete;
    RefFE& operator=(const RefFE&) = delete;

    // Solves K u = f (f is masked internally). Size 3*numNodes.
    std::vector<double> solve(const std::vector<double>& f) const;
    void solve(const float* f, float* u) const;
    // y = K x with the same Dirichlet treatment (for residual checks).
    std::vector<double> apply(const std::vector<double>& x) const;
    size_t nnzFactor() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace topopt
