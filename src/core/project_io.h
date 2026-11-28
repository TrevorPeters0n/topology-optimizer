// Project file (JSON) for the headless CLI. Milestone-2 scope: box-shaped
// design spaces with regions/supports/loads given as axis-aligned boxes in mm.
// (Imported geometry and face selections are added in milestones 3-5.)
//
// {
//   "grid":     { "nx": 60, "ny": 4, "nz": 20, "h": 1.0 },              // h = voxel size [mm]
//   "material": { "name": "PLA", "E": 3500, "nu": 0.36, "yield": 50 },  // MPa
//   "regions":  [ { "type": "solid" | "void" | "outside", "box": [x0,y0,z0, x1,y1,z1] } ],   // mm, by voxel centre
//   "load_cases": [ {
//       "name": "bending", "weight": 1.0, "enabled": true,
//       "supports": [ { "box": [x0,y0,z0, x1,y1,z1], "axes": "xyz" } ],                       // nodes inside box
//       "loads":    [ { "box": [...], "total": [Fx,Fy,Fz] }      // N, spread over the selected nodes by tributary size
//                   | { "box": [...], "per_node": [Fx,Fy,Fz] } ] // N on every selected node
//   } ],
//   "settings": { "volfrac": 0.3, "rmin": 1.5, "optimizer": "oc" | "mma", "max_iter": 300, ...,
//                 "formulation": "min_compliance" | "min_volume", "compliance_limit": 0 (N mm, min_volume),
//                 "stress_limit": 0 (MPa; > 0 switches the stress constraint on), "mma_on_gpu": true }
// }
#pragma once
#include "problem.h"
#include <string>

namespace topopt {

Problem loadProject(const std::string& jsonPath, OptSettings& settings);

// Density field file: magic "TOPD", int32 version, int32 nx,ny,nz, float64 h, [version 2: float64 origin
// x,y,z], then nx*ny*nz float32. Written as version 2; version 1 files (no origin) are still read.
void saveDensity(const std::string& path, const Grid& g, const std::vector<float>& rho);
std::vector<float> loadDensity(const std::string& path, Grid& g);

// Result file saved next to a project: magic "TOPR", int32 version(1), int32 nx,ny,nz,
// float64 h, float64 origin[3], float64 penal, float64 beta, then the physical density and
// the filtered density (each nx*ny*nz float32). Enough to re-analyse and re-export a design
// without re-running the optimization.
struct ResultFields {
    Grid grid;
    double penal = 3.0, beta = 0.0;
    std::vector<float> physical, filtered;
};
void saveResult(const std::string& path, const ResultFields& r);
ResultFields loadResult(const std::string& path);

const std::vector<Material>& materialLibrary();

} // namespace topopt
