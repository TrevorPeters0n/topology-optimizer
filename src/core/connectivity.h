// Floating material (docs/THICKNESS_PLAN.md, part A; THEORY 17.15). Material = keep-solid voxels
// plus Design voxels with density >= threshold; pieces are FACE-connected (voxels touching only
// along an edge or a corner are separate: that is not a printable connection, although the
// finite-element model joins them through shared nodes).
#pragma once
#include "grid.h"
#include "mesh.h"
#include <cstdint>
#include <vector>

namespace topopt {

struct FloatingReport {
    size_t pieces = 0;              // face-connected pieces of material
    size_t floatingVoxels = 0;      // Design voxels in pieces without any keep-solid voxel
    size_t floatingPieces = 0;
    size_t detachedFeaturePieces = 0; // pieces with keep-solid voxels other than the largest such piece
};

// Marks (mask[e] = 1) the Design voxels of every piece that holds no keep-solid voxel.
FloatingReport findFloating(const Grid& g, const std::vector<uint8_t>& cls, const std::vector<float>& rho, double threshold,
                            std::vector<uint8_t>* mask);

// Splits a mesh into connected pieces (shared vertices), keeps the largest and every piece of at
// least minVolume [mm^3], and drops the rest (sub-voxel slivers of the export). Returns the number
// dropped; removedVolume and keptExtra (pieces kept besides the largest) are optional outputs.
size_t dropSmallPieces(TriMesh& mesh, double minVolume, double* removedVolume = nullptr, size_t* keptExtra = nullptr);

} // namespace topopt
