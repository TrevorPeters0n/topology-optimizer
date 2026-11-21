// Additive-manufacturing (overhang) filter, Langelaar (2016, 2017), THEORY 17.11.
// Printed density xi from the blueprint density x, layer by layer along the build direction:
//   base layer:  xi = x
//   above:       xi_i = smin(x_i, Xi_i),  Xi_i = smax(xi_s : s in the support region of i)
// The support region is the voxel directly below and its four face neighbours in the layer below,
// so material is printable when it rests on material at most 45 degrees out of line.
//   smax(v) = (sum v^P)^(1/Q),  Q = P + log(N)/log(xi0)  (exact for N equal values xi0)
//   smin(x, X) = (x + X - sqrt((x - X)^2 + eps) + sqrt(eps)) / 2
// Keep-solid voxels are printed (xi = 1) and support what is above them; voxels outside the part
// are empty (xi = 0). The adjoint maps d f / d xi to d f / d x exactly (backwards, top layer first).
#pragma once
#include "grid.h"
#include <cstdint>
#include <vector>

namespace topopt {

class AMFilter {
public:
    // buildDir: 0 = +X, 1 = -X, 2 = +Y, 3 = -Y, 4 = +Z, 5 = -Z (the direction the part grows in).
    AMFilter(const Grid& g, const std::vector<uint8_t>& cls, int buildDir, double P = 40.0, double eps = 1e-4, double xi0 = 0.5);
    // Grid-ordered arrays (one value per voxel).
    void forward(const std::vector<double>& x, std::vector<double>& xi);
    // dx = (d xi / d x)^T dxi for the x of the last forward().
    void adjoint(const std::vector<double>& dxi, std::vector<double>& dx) const;
    int buildDir() const { return dir_; }

private:
    Grid g_;
    std::vector<uint8_t> cls_;
    int dir_;
    double P_, Q_, eps_;
    int nl_ = 0, na_ = 0, nb_ = 0;     // layers, in-layer extents
    int base_ = 0;                     // first layer that holds part voxels
    std::vector<double> x_, xi_, Xi_;  // from the last forward (grid-ordered)
    size_t index(int l, int a, int b) const;
};

} // namespace topopt
