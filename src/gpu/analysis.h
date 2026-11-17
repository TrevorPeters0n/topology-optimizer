// Post-optimization analysis of a density field (stress check) and the export
// verification step. See docs/THEORY.md sections 8 and 9.
#pragma once
#include "../core/mesh.h"
#include "../core/problem.h"
#include "solver.h"
#include <string>
#include <vector>

namespace topopt::gpu {

struct CaseAnalysis {
    std::string name;
    bool enabled = true;
    double weight = 1;
    double compliance = 0;      // f^T u [N mm]
    double maxVonMises = 0;     // [MPa], over voxels with density >= threshold
    double p999VonMises = 0;    // 99.9th percentile [MPa] (less sensitive to single-voxel peaks)
    double maxDisp = 0;         // [mm], largest voxel-averaged displacement magnitude
    double safetyFactor = 0;    // yield / maxVonMises; 0 if no yield strength is set
    int pcgIters = 0;
    double trueRelRes = 0;
    bool converged = false;
};

struct Analysis {
    std::vector<CaseAnalysis> cases;
    std::vector<std::vector<float>> vonMises, dispMag; // per load case, per voxel (empty for disabled cases)
    double objective = 0;        // weighted compliance [N mm]
    double volumeFraction = 0;   // mean density over the part
    double materialVolume = 0;   // sum of density * h^3 [mm^3]
    double massGrams = 0;        // 0 if the material has no density
    double minSafetyFactor = 0;  // over enabled cases; 0 if no yield strength
};

// Solves every enabled load case for the given physical density (per voxel,
// 0..1) with E = E_min + rho^penal (E0 - E_min) and evaluates stresses.
// Stress is the solid-material stress sigma = D(E0) * strain at the voxel
// centroid, reported for voxels with density >= threshold.
Analysis analyzeDensity(const Problem& problem, const OptSettings& settings, const std::vector<float>& rhoPhys, double penal, double threshold = 0.5);

// Peak von Mises stress [MPa] per load case of the FULLY SOLID part, over the voxels a stress
// constraint would cover (keep-solid voxels left out if settings.stressExcludeSolid). No design
// can do much better, so a stress limit below this is unattainable. 0 for disabled cases.
std::vector<double> solidPartPeakStress(const Problem& problem, const OptSettings& settings);

struct VerifyReport {
    size_t openEdges = 0;        // of the exported mesh (0 = watertight)
    size_t triangles = 0;
    double meshVolume = 0;       // enclosed volume of the mesh [mm^3]
    double fieldVolume = 0;      // material volume of the optimized field [mm^3]
    double massChangePct = 0;    // mesh vs field
    size_t voxelsMesh = 0;       // voxels inside the re-voxelized mesh
    std::vector<double> complianceField, complianceMesh, complianceChangePct;
    std::vector<double> stressField, stressMesh, stressChangePct;      // max von Mises
    std::vector<double> stressP999Field, stressP999Mesh, stressP999ChangePct;
    Analysis meshAnalysis;
};

// Re-voxelizes the exported mesh on the problem's grid (solid inside, void
// elsewhere), re-runs the FE analysis for every load case with the original
// supports and loads, and compares with the analysis of the optimized field.
VerifyReport verifyExport(const Problem& problem, const OptSettings& settings, const TriMesh& exported, const Analysis& fieldAnalysis);

} // namespace topopt::gpu
