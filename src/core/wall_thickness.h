// Wall thickness of a closed triangle mesh, as a slicer measures it: from every triangle a ray
// is cast inward along the normal and the distance to the first wall it hits is the thickness
// there. Unlike voxel measures this is not fooled by sharp edges (a ray from a face next to an
// edge still crosses the whole member) and it sees sub-voxel slivers. THEORY 17.14.
#pragma once
#include "mesh.h"
#include <functional>
#include <vector>

namespace topopt {

// Per-triangle thickness [mm] (infinity where the ray leaves the mesh without a hit: open mesh).
// The mesh must be oriented outward (positive signed volume).
std::vector<double> wallThickness(const TriMesh& mesh);

struct ThicknessReport {
    double minimum = 0;          // over the counted triangles [mm]
    double areaTotal = 0;        // counted surface [mm^2]
    double areaBelow = 0;        // of it, thinner than the limit [mm^2]
    size_t trianglesBelow = 0;
    double exemptAreaBelow = 0;  // thin surface on exempt triangles (e.g. feature walls) [mm^2]
    double worstAt[3] = {0, 0, 0}; // centroid of the thinnest counted triangle
};

// Summary against a limit. `exempt(t, start, end)` may exclude triangle t (its ray runs from start
// to end); excluded thin area is reported separately.
ThicknessReport summarizeThickness(const TriMesh& mesh, const std::vector<double>& thickness, double limit,
                                   const std::function<bool(size_t, const double*, const double*)>& exempt = nullptr);

} // namespace topopt
