// Detection of under-constrained supports (docs/THEORY.md section 15).
// A load case whose supports leave a rigid-body motion free makes the stiffness
// matrix singular: the solver then fails to converge, or converges to a
// meaningless displacement. This finds such motions before any solve and says
// which motion is free.
#pragma once
#include "problem.h"
#include <string>
#include <vector>

namespace topopt {

struct FreeMotion {
    int loadCase = -1;
    int component = -1;          // index of the connected piece of the part (face-connected voxels)
    size_t componentVoxels = 0;
    double centre[3] = {0, 0, 0}; // centroid of that piece [mm]
    bool rotation = false;
    double axis[3] = {0, 0, 0};  // unit direction: of the translation, or of the rotation axis
    double point[3] = {0, 0, 0}; // a point on the rotation axis [mm] (rotation only)
    std::string describe(const std::vector<LoadCase>& cases) const;
};

// Every free rigid-body motion of every enabled load case, per face-connected
// piece of the part (voxels with class != Outside). A piece with no supported
// node at all reports its three translations and three rotations.
std::vector<FreeMotion> findFreeMotions(const Problem& problem);

// The same as readable warnings (empty if every piece is held).
std::vector<std::string> supportWarnings(const Problem& problem);

} // namespace topopt
