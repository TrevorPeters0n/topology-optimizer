// Minimum solid length scale by a geometric constraint (Zhou, Lazarov, Wang & Sigmund 2015),
// THEORY 17.17. On the skeleton of the design (where the filtered density has no gradient) the
// filtered density must reach the eroded threshold eta_e; a member thinner than the minimum cannot
// do that. With rho~ the filtered density and rho- its projection (eta = 0.5):
//   I_e = rho-_e exp(-c |grad rho~_e|^2),   g = (1/n) sum_e I_e min(rho~_e - eta_e, 0)^2  <= eps
// over the n Design voxels; c = R^4 (R = filter radius in voxels), eta_e = 0.75 so that with the
// cone filter the thinnest member is about R wide (1D estimate; round struts come out wider).
// grad rho~ by central differences in voxel units: a neighbour outside the part counts as empty
// (rho~ = 0), except across the faces of a flat plate (flatAxis), where the voxel's own value is
// used (no gradient through the plate's thickness).
#pragma once
#include "grid.h"
#include <cstdint>
#include <vector>

namespace topopt {

struct LengthScaleParams {
    double R = 2;        // filter radius [voxels]
    double etaE = 0.75;  // eroded threshold
    double beta = 0;     // projection sharpness of rho- (0: rho- = rho~)
    double eta = 0.5;
    int flatAxis = -1;
};

// g and dg/d(rho~) (grid-ordered; zero where nothing depends on the voxel).
double lengthScaleConstraint(const Grid& g, const std::vector<uint8_t>& cls, const std::vector<double>& rhoTilde, const LengthScaleParams& p,
                             std::vector<double>* dRhoTilde);

} // namespace topopt
