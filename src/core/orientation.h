// Build orientation for FDM printing (docs/progress/bracket-3d-test.md, next problem #3).
// For a set of candidate build directions the exported surface is scored the way a slicer
// decides on supports: a triangle needs support when it faces down by more than the overhang
// angle from the build direction (45 degrees: its normal n has n.d < -cos 45) and it does not
// lie on the build plate. THEORY 17.19.
#pragma once
#include "mesh.h"
#include <string>
#include <vector>

namespace topopt {

struct BuildOrientation {
    double dir[3] = {0, 0, 1};   // build direction (up), unit
    std::string name;            // "+X", "-Y", "+X+Y-Z", ...
    double overhangArea = 0;     // surface needing support [mm^2]
    double overhangShare = 0;    // of the whole surface, 0..1
    double plateArea = 0;        // flat surface on the plate (facing straight down, within plateTol) [mm^2]
    double supportVolume = 0;    // upper bound: overhang area projected on the plate x its height [mm^3]
    double height = 0;           // print height along dir [mm]
};

// Scores the 26 directions of a cube's faces, edges and corners (6 axes, 12 edge diagonals,
// 8 corner diagonals) and returns them sorted best first: least overhang area, ties (within 1 %
// of the surface) broken by the larger plate contact. Directions whose plate contact is below
// minPlateArea are sorted after the others (the part would stand on a point or an edge).
std::vector<BuildOrientation> rankBuildOrientations(const TriMesh& mesh, double overhangDeg = 45.0, double plateTol = 0.5,
                                                    double minPlateArea = 20.0);

// Score of one direction (unit vector).
BuildOrientation scoreBuildOrientation(const TriMesh& mesh, const double dir[3], double overhangDeg = 45.0, double plateTol = 0.5);

} // namespace topopt
