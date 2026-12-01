// Linear buckling of the final part (THEORY 17.28). The loads are applied once (linear static
// solve), the stress of every voxel gives the geometric stiffness K_G, and the lowest positive
// load factor lambda of
//     (K + lambda K_G) phi = 0
// is the multiple of the loads at which the part buckles: a slender member under compression
// bows out sideways and folds. The static strength check (von Mises, layers) cannot see this;
// a thin strut can buckle long before its material yields.
//
// Solved by Lanczos iteration on -K^-1 K_G in the K inner product (each step one multigrid
// solve on the GPU, the geometric stiffness on the CPU), with full reorthogonalisation and the
// Rayleigh-Ritz values of the projected matrix Q^T (-K_G) Q, so the factor is a true Rayleigh
// quotient even with inexact solves (it converges from above).
#pragma once
#include "../core/generate.h"
#include "../core/mesh.h"
#include "../core/print_export.h"
#include "../core/problem.h"
#include <array>
#include <string>
#include <vector>

namespace topopt::gpu {

struct BucklingOptions {
    int maxIter = 60;          // Lanczos steps (one K solve each)
    double tol = 1e-3;         // stop when the residual estimate of the lowest mode is below tol
    double solveRtol = 1e-9;   // K solves (the static solve uses the settings' tolerance)
    // Voxels stiffer than this share of the solid modulus carry geometric stiffness; softer ones
    // (void of the design space) do not, or they could form spurious modes (THEORY 17.28).
    double voidBelow = 1e-3;
    bool keepMode = true;      // the mode shape per voxel (for display)
};

struct BucklingCase {
    std::string name;
    bool enabled = false;
    // Lowest positive load factor: the part buckles at about factor x this load case's loads.
    // 0 when nothing in the part is compressed enough to buckle (no positive factor found).
    double factor = 0;
    bool converged = false;
    int iterations = 0;
    double residual = 0;            // estimate for the lowest mode, relative
    std::array<double, 3> at{0, 0, 0}; // where the buckling mode moves most [mm]
    std::vector<float> mode;        // per grid voxel: mode amplitude, largest = 1 (keepMode)
    double seconds = 0;
};

struct BucklingReport {
    std::vector<BucklingCase> cases;
    double minFactor = 0;      // lowest factor over the enabled cases that buckle (0: none buckles)
    int governingCase = -1;
    double voxel = 0;          // voxel size of the model [mm]
    size_t voxels = 0;         // voxels in the model
    double seconds = 0;
};

// Buckling of a density field on the problem's grid (modulus E_min + rho^penal (E0 - E_min),
// times the problem's fill fractions). Every load case is solved with its own supports and loads.
BucklingReport bucklingAnalysis(const Problem& problem, const OptSettings& settings, const std::vector<float>& rho, double penal,
                                const BucklingOptions& opt = {});

// Buckling of a part given as a closed mesh, with partial-volume voxels on the problem's grid
// (the same model as verifyExport). Only voxels inside the mesh and the keep-solid voxels (which
// carry the supports and loads) are in the model.
BucklingReport bucklingOfMesh(const Problem& problem, const OptSettings& settings, const TriMesh& mesh, const BucklingOptions& opt = {});

// The voxel model is too stiff in bending when few voxels span a member, by an error that falls
// as the voxel size squared (test_buckling: +14 / +3.7 / +1.1 % at 2 / 4 / 8 voxels across a
// square column). With the factors of two models at voxel 2v (coarse) and v (fine), Richardson's
// (4 fine - coarse) / 3 removes most of it. Used only when it behaves like that error: coarse above
// fine and a correction under 25 % of fine; otherwise the fine factor. 0 stays 0.
double extrapolateBuckling(double coarse, double fine);

// Voxel size for a buckling check of `mesh`: fine enough that the thin members (the 5th
// percentile of the wall thickness, by area) span `across` voxels, never coarser than h, and an
// integer division of h; coarser again if the part would need more than maxVoxels voxels.
double bucklingVoxelSize(const TriMesh& mesh, double h, double across = 4, double maxVoxels = 800000);

// Buckling check of a generated part (what the CLI and the app report): the setup is voxelized
// again at bucklingVoxelSize (v) and at 2v, the exported mesh analysed on both
// (bucklingOfMesh), and every load case's factor extrapolated (extrapolateBuckling).
struct PartBuckling {
    std::vector<double> factor;      // per load case, extrapolated (0: disabled or no buckling)
    std::vector<double> fineFactor;  // per load case, at v
    double minFactor = 0;            // lowest over the load cases that buckle (0: none buckles)
    int governingCase = -1;
    double voxel = 0;                // v [mm]
    double partVoxel = 0;            // the voxel size the part was designed with [mm]
    BucklingReport fine;             // the model at v (mode shapes on its grid)
    Grid fineGrid;
    double seconds = 0;
};
PartBuckling bucklingOfGeneratedPart(const GenerateSetup& setup, const TriMesh& mesh, double across = 4);

// The predicted failure of the part printed as `printed` (strength from its strengthSF / strengthAt /
// strengthCase / strengthMode; isotropic materials: mode -1), with buckling from pb (nullptr: not
// checked). setup (optional) names the nearest feature.
FailurePrediction predictFailure(const Problem& problem, const BuildOrientation& printed, const PartBuckling* pb, const GenerateSetup* setup);

} // namespace topopt::gpu
