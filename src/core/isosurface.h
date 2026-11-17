// Isosurface of a per-voxel density field and Taubin smoothing.
// See docs/THEORY.md section 9.
#pragma once
#include "grid.h"
#include "mesh.h"
#include "problem.h"
#include <vector>

namespace topopt {

// Closed, consistently oriented (outward) triangle surface where the field
// crosses `iso`. Samples are the voxel-centre values; one layer of zeros is
// added around the grid so the surface closes at the grid boundary.
// Method: every cell between 8 neighbouring samples is split into 6
// tetrahedra (marching tetrahedra), which has no ambiguous cases and gives a
// watertight manifold surface by construction.
TriMesh extractIsosurface(const Grid& grid, const std::vector<float>& field, float iso);

// Taubin lambda|mu smoothing: alternating shrink (lambda > 0) and inflate
// (mu < -lambda) umbrella steps, which removes staircase noise without the
// steady shrinkage of plain Laplacian smoothing. Vertices listed in `pinned`
// (optional, per-vertex flags) do not move.
void taubinSmooth(TriMesh& mesh, int iterations, double lambda = 0.5, double mu = -0.53, const std::vector<uint8_t>* pinned = nullptr);

// The surface that is exported: isosurface of the FILTERED density on design
// voxels (it is smooth, unlike the projected density), with keep-solid voxels
// forced to 1 and keep-void / outside voxels to 0, followed by Taubin smoothing.
// If `partRamp` (insideRamp() of the original part mesh on this grid) is given,
// the field is clipped by it, so original CAD surfaces such as holes are
// reproduced by the true surface instead of a smoothed voxel staircase.
TriMesh exportSurface(const Problem& problem, const std::vector<float>& filteredDensity, float iso = 0.5f, int taubinIterations = 10,
                      const std::vector<float>* partRamp = nullptr);

// Area-weighted vertex normals (for smooth shading).
std::vector<std::array<float, 3>> vertexNormals(const TriMesh& mesh);

} // namespace topopt
