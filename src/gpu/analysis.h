// Post-optimization analysis of a density field (stress check) and the export
// verification step. See docs/THEORY.md sections 8 and 9.
#pragma once
#include "../core/mesh.h"
#include "../core/orientation.h"
#include "../core/printed_mass.h"
#include "../core/problem.h"
#include "solver.h"
#include <array>
#include <functional>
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
    std::vector<double> deflection; // per deflection limit of the load case: the measure q [mm]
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
    // With keepStress: the full solid-material stress tensor at the centroid of every voxel with
    // density >= threshold (grid index in stressElems), per load case 6 values per entry in Voigt
    // order xx, yy, zz, xy, yz, zx [MPa]. Empty for disabled cases.
    std::vector<uint32_t> stressElems;
    std::vector<std::vector<float>> stress6;
};

// Solves every enabled load case for the given physical density (per voxel,
// 0..1) with E = E_min + rho^penal (E0 - E_min) and evaluates stresses.
// Stress is the solid-material stress sigma = D(E0) * strain at the voxel
// centroid, reported for voxels with density >= threshold.
Analysis analyzeDensity(const Problem& problem, const OptSettings& settings, const std::vector<float>& rhoPhys, double penal, double threshold = 0.5,
                        bool keepStress = false);

// Layer-aware strength of a printed part (improvements.md #10, THEORY 12.7). Layers lie normal to
// the build direction n. For a stress state s (Voigt, MPa) the failure index is the larger of
//   in the layers:     von Mises / yield
//   between layers:    sqrt((max(sn, 0) / yieldZ)^2 + (tau / shearZ)^2),  sn = n.s.n, tau = |s.n - sn n|
// (pressure across layers does not open them). It scales linearly with the load, so the safety
// factor is 1 / index. mode: 0 in the layers, 1 pulling layers apart, 2 shearing the bond (the larger
// of the two terms between layers). Needs material.layerAware().
double layerFailureIndex(const Material& m, const float s[6], const double n[3], int* mode = nullptr);

struct LayerStrength {
    double axis[3] = {0, 0, 1};      // layer normal (unit); a build direction and its opposite give the same layers
    std::vector<double> peak;        // per load case: equivalent stress yield x index, extrapolated to the
                                     // surface, away from supports and loads [MPa] (0 for disabled cases)
    std::vector<std::array<double, 3>> at;
    std::vector<int> mode;           // what governs at that peak (see layerFailureIndex)
    double minSafetyFactor = 0;      // yield / largest peak
    int governingCase = -1;
};
// The 13 layer orientations of the cube's 26 build directions (6 axes, 12 edge and 8 corner
// diagonals, opposite directions merged), for the final part `fin` (analysed with keepStress).
std::vector<LayerStrength> layerStrength(const Problem& problem, const TriMesh& mesh, const Analysis& fin, const std::vector<uint8_t>& skip);
// The same for any layer normals (unit vectors).
std::vector<LayerStrength> layerStrengthAxes(const Problem& problem, const TriMesh& mesh, const Analysis& fin, const std::vector<uint8_t>& skip,
                                             const std::vector<std::array<double, 3>>& axes);
// Quick estimate for many layer normals: the safety factor from the largest failure index at
// voxel centres (no extrapolation to the surface), over the voxels not skipped. Used to pick the
// directions worth the exact check (THEORY 17.27).
std::vector<double> layerSafetyEstimate(const Problem& problem, const Analysis& fin, const std::vector<uint8_t>& skip,
                                        const std::vector<std::array<double, 3>>& axes);

// The two print orientations offered to the user (THEORY 17.27), chosen among any angle
// (printCandidateDirections):
//  easiest: the best one by support (sortBuildOrientations) whose safety factor reaches requiredSF;
//           if none does, the strongest;
//  strongest: the highest safety factor found, whatever support it needs.
// With an isotropic material the strength is the same every way: both are the easiest by
// support, and strengthSF is the part's safety factor.
struct PrintChoice {
    BuildOrientation easiest, strongest;
    bool layerAware = false;
    size_t candidates = 0;       // directions scored for support and estimated for strength
    size_t exact = 0;            // directions checked exactly
    double seconds = 0;
};
// bucklingFactor > 0 (THEORY 17.28-17.30): the part buckles at that factor whatever the orientation,
// so an orientation holds min(strength, buckling). easiest is then the least support reaching the
// required safety factor with that cap; if none can, the least support reaching the best that any
// orientation achieves (with buckling below every strength: the least support whose strength is not
// below the buckling factor). strongest stays the strongest by material strength.
PrintChoice choosePrintOrientations(const Problem& problem, const TriMesh& mesh, const Analysis& fin, const std::vector<uint8_t>& skip, double requiredSF,
                                    double isotropicSF, double bucklingFactor = 0);
// The entry whose axis is parallel to dir (either sign); nullptr if none.
const LayerStrength* layerStrengthFor(const std::vector<LayerStrength>& ls, const double dir[3]);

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
    // Peak von Mises stress of the final part extrapolated to its surface, per load case [MPa],
    // and the safety factor based on it (0 without a yield strength). These are the numbers to
    // act on: THEORY.md section 12.
    std::vector<double> surfaceStress;
    std::vector<std::array<double, 3>> surfaceStressAt;   // where that peak is [mm]
    double surfaceMinSafetyFactor = 0;
    // The same peak with keep-solid voxels left out. Supports and loads act on keep-solid
    // regions, and a rigidly held or point-loaded surface is a stress singularity that the
    // extrapolation exaggerates; if the two numbers differ a lot, the peak is at a support or load.
    std::vector<double> surfaceStressFree;
    std::vector<std::array<double, 3>> surfaceStressFreeAt;
    // The peak away from supports and loads (THEORY 12.6): voxels touching a held or loaded node,
    // and one voxel around them, are left out. A rigidly held or point-loaded surface is a
    // singularity of the model (its stress grows without bound as voxels shrink), so the safety
    // factor to act on is based on this; surfaceStress keeps the peak including those spots.
    std::vector<double> surfaceStressAway;
    std::vector<std::array<double, 3>> surfaceStressAwayAt;
    double surfaceMinSafetyFactorAway = 0;
    // With a layer-aware material: the same check per build direction (layers), away from
    // supports and loads. Empty otherwise.
    std::vector<LayerStrength> layer;
    // Printed-mass estimate with the material's wall and infill settings (THEORY 17.25).
    PrintedVolume printed;
    // Print orientations offered (any angle, THEORY 17.27), for the required safety factor.
    PrintChoice print;
    Analysis meshAnalysis;
};

// Analysis of the final part as described by the exported mesh, on the problem's grid, with
// partial-volume voxels: every voxel gets stiffness E0 * (fraction of it inside the mesh), which
// removes the staircase that makes surface stresses of an all-or-nothing voxel model unreliable.
// All load cases are re-solved with the original supports and loads and compared with the
// analysis of the optimized field; the peak stress is extrapolated to the surface.
// requiredSF: the safety factor the easiest print orientation must reach (0: settings.safetyFactor, else 2).
VerifyReport verifyExport(const Problem& problem, const OptSettings& settings, const TriMesh& exported, const Analysis& fieldAnalysis, double requiredSF = 0);
// The print choice of a verify report made again with the part's buckling factor (see above).
void applyBucklingToPrint(VerifyReport& v, const Problem& problem, const TriMesh& mesh, double requiredSF, double bucklingFactor);

// Largest von Mises stress extrapolated to the surface: for every solid voxel whose centre is
// within 1.5 voxels of `surface`, the value there and the values one and two voxels further
// inside along the surface normal are extrapolated (quadratically) to the surface.
// `vonMises` is per voxel, 0 where not solid.
// Only meaningful on a partial-volume model (on an all-or-nothing voxel model the near-surface
// stresses are too noisy to extrapolate).
struct SurfaceExtrapolation {
    int order = 2;        // 1: linear from two points; 2: quadratic from three points one voxel apart
                          // (measured in tests/diag_surface_variants.cpp: quadratic roughly halves the error)
    double dMin = 0.0;    // use voxels whose centre is between dMin and dMax voxels from the surface
    double dMax = 1.5;
};
double surfacePeakStress(const Grid& grid, const TriMesh& surface, const std::vector<float>& vonMises, const SurfaceExtrapolation& opt = {},
                         double where[3] = nullptr, const std::vector<uint8_t>* skip = nullptr);
// The same for nf fields at once (the closest-point queries are shared): value(e, f) is field f at
// voxel e (> 0 where solid). peak, where and srcElem (the voxel the peak came from) have nf entries.
void surfacePeakStressMulti(const Grid& grid, const TriMesh& surface, int nf, const std::function<double(size_t, int)>& value,
                            const SurfaceExtrapolation& opt, const std::vector<uint8_t>* skip, double* peak, std::array<double, 3>* where,
                            size_t* srcElem);
// The same with a skip test per field: skip(e, f) leaves voxel e out of field f's peak (it still
// counts as a neighbour when values are interpolated).
void surfacePeakStressMulti(const Grid& grid, const TriMesh& surface, int nf, const std::function<double(size_t, int)>& value,
                            const SurfaceExtrapolation& opt, const std::function<bool(size_t, int)>& skip, double* peak,
                            std::array<double, 3>* where, size_t* srcElem);

// Voxels next to the supports and loads of the enabled load cases: every voxel with a held node
// (any fixed direction) or a loaded node, grown by `halo` voxels. 1 = left out of the peak.
std::vector<uint8_t> supportLoadMask(const Problem& problem, int halo = 1);

} // namespace topopt::gpu
