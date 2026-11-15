// Shared helpers for building small test problems.
#pragma once
#include "core/grid.h"
#include "gpu/kernels.h"
#include <cstdint>
#include <vector>

namespace tt {
using topopt::Grid;

// Apply `bits` to every node on the plane axis=index.
inline void fixPlane(const Grid& g, std::vector<uint8_t>& mask, int axis, int index, uint8_t bits) {
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j)
            for (int i = 0; i <= g.nx; ++i) {
                const int c[3] = {i, j, k};
                if (c[axis] == index) mask[g.node(i, j, k)] |= bits;
            }
}

// Distribute a total force [N] uniformly (as a constant traction) over the
// plane axis=index: consistent nodal loads = traction * tributary area.
inline void loadPlane(const Grid& g, std::vector<double>& f, int axis, int index, const double total[3]) {
    const int n[3] = {g.nx, g.ny, g.nz};
    const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
    const double cells = double(n[a1]) * n[a2];
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j)
            for (int i = 0; i <= g.nx; ++i) {
                const int c[3] = {i, j, k};
                if (c[axis] != index) continue;
                double w = 1.0;
                if (c[a1] == 0 || c[a1] == n[a1]) w *= 0.5;
                if (c[a2] == 0 || c[a2] == n[a2]) w *= 0.5;
                for (int a = 0; a < 3; ++a) f[3 * g.node(i, j, k) + a] += total[a] * w / cells;
            }
}

inline std::vector<topopt::gpu::real> toReal(const std::vector<double>& v) {
    return std::vector<topopt::gpu::real>(v.begin(), v.end());
}
inline std::vector<double> toDouble(const std::vector<topopt::gpu::real>& v) {
    return std::vector<double>(v.begin(), v.end());
}
} // namespace tt
