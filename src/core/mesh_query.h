// Distance queries against a triangle mesh, and the two voxel fields derived
// from them: partial-volume fill fractions and a smooth "inside the part" ramp.
// See docs/THEORY.md section 12.
#pragma once
#include "grid.h"
#include "mesh.h"
#include <vector>

namespace topopt {

// Closest point on a triangle mesh within a search radius (uniform bins).
class MeshDistance {
public:
    // `cell` is the bin size; choose about the largest radius that will be queried.
    MeshDistance(const TriMesh& mesh, double cell);
    // Closest surface point to p within maxDist. Returns false if there is none.
    bool closest(const double p[3], double maxDist, double q[3], double* dist = nullptr) const;
private:
    const TriMesh& mesh_;
    double cell_ = 1, lo_[3] = {0, 0, 0};
    int dims_[3] = {1, 1, 1};
    std::vector<uint32_t> binStart_, binTris_;
};

// Fraction of every voxel that lies inside the mesh (0..1). Voxels farther than
// half a voxel diagonal from the surface are exactly 0 or 1 (classified at their
// centre); the others are classified at sub^3 sample points with the voxelizer,
// block by block, so memory does not grow with sub. Boundary voxels get values
// strictly between 0 and 1; this is what turns a staircase into a smooth
// boundary for the FE model. Coarse sampling (sub = 4) makes the fractions noisy
// enough to move a surface peak stress by several percent either way; 8 is the
// default for that reason (docs/THEORY.md 12.2).
struct FillStats { int sub = 0; size_t boundaryVoxels = 0, blocks = 0; };
std::vector<float> voxelFill(const TriMesh& mesh, const Grid& grid, int sub = 8, FillStats* stats = nullptr);

// The earlier method, kept as the reference for tests: every voxel is
// supersampled at once, with sub reduced so that at most 3e8 sample points are
// classified (about 0.6 GB of host memory while it runs).
std::vector<float> voxelFillDense(const TriMesh& mesh, const Grid& grid, int sub = 8);

// Smooth indicator of "inside the mesh" at voxel centres:
//   clamp(0.5 + signedDistance / (2 h), 0, 1)
// i.e. a ramp two voxels wide across the true surface (0.5 exactly on it).
// Taking the minimum of this and a density field before extracting the
// isosurface makes the exported surface follow the original CAD surface.
std::vector<float> insideRamp(const TriMesh& mesh, const Grid& grid);

} // namespace topopt
