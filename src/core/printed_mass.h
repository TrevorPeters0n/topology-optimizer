// Printed-mass estimate of a part made on an FDM printer (improvements.md #8 / #10, THEORY 17.25).
// A slicer prints solid walls (perimeters, top and bottom layers) and fills the inside with a
// sparse infill. Here everything within `wall` of the surface counts as solid and the rest at
// the infill fraction. Members thinner than two walls are solid all through, which is most of a
// topology-optimized part.
#pragma once
#include "mesh.h"
#include <cstddef>

namespace topopt {

struct PrintSettings {
    double wall = 0.8;    // solid shell thickness [mm]: perimeters x line width, about top/bottom layers x height
    double infill = 0.2;  // infill fraction of the inside, 0..1
};

struct PrintedVolume {
    double solid = 0;    // enclosed volume of the mesh [mm^3] (100 % infill)
    double shell = 0;    // of it, within `wall` of the surface [mm^3]
    double core = 0;     // deeper inside [mm^3]
    double printed = 0;  // shell + infill * core [mm^3]
    double sample = 0;   // sample spacing used [mm]
    size_t exactQueries = 0; // samples near the shell/core boundary measured against the mesh
    double maxDepth = 0; // deepest point below the surface, to within a sample [mm]: walls this thick print it solid
    double seconds = 0;  // time taken
};

// Samples the mesh's inside on a grid (spacing wall / 3, coarser if that would exceed maxCells),
// bounds every inside sample's depth with the distance to the nearest outside sample (exact
// Euclidean distance transform), measures the depth against the mesh where the bounds do not
// decide, and splits the mesh volume in the ratio of shell and core samples.
// The mesh must be closed and oriented outward.
PrintedVolume printedVolume(const TriMesh& mesh, const PrintSettings& ps, size_t maxCells = 30'000'000);

} // namespace topopt
