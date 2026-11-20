// 8-node trilinear hexahedron on a cube. See docs/THEORY.md section 1.
#pragma once
#include <array>

namespace topopt {

// Row-major 24x24. K_e = E * h * KE0(nu) for a cube of edge h and modulus E.
using KE24 = std::array<double, 576>;

// Isotropic constitutive matrix (Voigt order xx,yy,zz,xy,yz,zx; engineering
// shear strains) for Young's modulus E and Poisson ratio nu. Row-major 6x6.
std::array<double, 36> isotropicD(double E, double nu);

// Strain-displacement matrix B (6x24, row-major) at natural coords
// (xi,eta,zeta) in [0,1]^3 for a cube of edge h:  strain = B * u_e.
std::array<double, 144> strainDisp(double xi, double eta, double zeta, double h);

// Element stiffness for unit modulus and unit edge, by 2x2x2 Gauss quadrature
// (exact for this element).
KE24 elementStiffness(double nu);

// Unit-modulus stiffness of a box element with edges (ax, ay, az) (any length unit;
// K = E * keBox for modulus E). keBox(1,1,1) equals elementStiffness up to round-off and
// keBox(s,s,s) = s * keBox(1,1,1). Used for the semi-coarsened multigrid levels.
KE24 elementStiffnessBox(double nu, double ax, double ay, double az);

// Rigorous upper bound on the eigenvalues of D^-1 K for ANY non-negative
// modulus distribution on the grid: lambda_max( diag(KE0)^-1 KE0 ).
// (THEORY.md section 3.3.) Used by the Chebyshev smoother.
double jacobiEigenBound(const KE24& ke);

} // namespace topopt
