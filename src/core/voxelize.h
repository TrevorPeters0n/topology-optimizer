// Surface mesh -> voxel design space. See docs/THEORY.md section 7.
#pragma once
#include "mesh.h"
#include "problem.h"

namespace topopt {

struct VoxelizeOptions {
    double h = 1.0;          // voxel edge [mm]
    int maxPadPower = 5;     // grid dimensions are padded to a multiple of 2^k, k <= this (multigrid needs it)
};

struct VoxelizeResult {
    Grid grid;
    std::vector<uint8_t> cls;   // Design (inside the part) or Outside, per voxel
    size_t inside = 0;          // number of inside voxels
    int padPower = 0;           // k actually used
    double meshVolume = 0;      // enclosed volume of the surface mesh [mm^3]
    double voxelVolume = 0;     // inside * h^3 [mm^3]
    // Voxels on which the three ray directions did not agree (decided by majority).
    // Non-zero means the surface has gaps, overlaps or inconsistent orientation.
    size_t disagreements = 0;
};

// Grid dimensions (before classification) that voxelize() would use.
Grid voxelGridFor(const TriMesh& mesh, const VoxelizeOptions& opt, int* padPower = nullptr);

// Inside/outside classification at voxel centres by signed ray crossings along
// x, y and z with a 2-of-3 majority vote.
VoxelizeResult voxelize(const TriMesh& mesh, const VoxelizeOptions& opt);
// Same classification on an existing grid (used to re-voxelize an exported
// mesh onto the grid it came from). Does not throw if nothing is inside.
VoxelizeResult voxelizeOnGrid(const TriMesh& mesh, const Grid& grid);

// The ray-crossing votes behind voxelizeOnGrid (0..3 per voxel; >= 2 is inside).
// Rays are cast along the full axis, so `g` may be any window of a larger grid.
// If triSubset is given, rays along axis a only test the triangles listed in
// triSubset[a] (the caller guarantees these include every triangle whose
// projection overlaps the window in the plane perpendicular to a).
void voxelVotes(const TriMesh& mesh, const Grid& g, const std::vector<uint32_t>* const triSubset[3], std::vector<uint8_t>& votes);

// GPU buffer estimate [bytes] for an optimization on this grid (measured layout
// of solver + pipeline buffers; excludes the CUDA context, ~300-450 MB).
size_t estimateGpuBytes(const Grid& grid, int loadCases);

// A problem with the voxelized part as design space, no load cases yet.
Problem makeProblem(const VoxelizeResult& vox, const Material& material);

} // namespace topopt
