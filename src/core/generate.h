// Generating a whole part from the features it must have (docs/GENERATE_PLAN.md,
// docs/THEORY.md section 17). The user places parametric features (mounting
// holes with bosses, bolt patterns, pads, tubes, blocks), keep-out shapes and
// loads on the features; the design space is an envelope around the features.
// Everything is described by signed distance functions (SDFs), so the voxel
// problem and the exported surface are built without any mesh, and feature
// surfaces (holes, pad faces) come out exact. Units: mm, N.
#pragma once
#include "diagnose.h"
#include "mesh.h"
#include "problem.h"
#include <array>
#include <string>
#include <vector>

namespace topopt {

enum class FeatureKind { HoleMount, BoltPattern, Pad, Tube, Block };
const char* featureKindName(FeatureKind k);

struct Feature {
    std::string name = "Feature";
    FeatureKind kind = FeatureKind::HoleMount;
    double pos[3] = {0, 0, 0};    // centre [mm] (Tube: start point)
    double axis[3] = {0, 0, 1};   // hole axis / pad and block normal (Tube: unused)
    double angleDeg = 0;          // rotation about the axis (bolt patterns, pads, blocks)
    // HoleMount, BoltPattern: hole and boss diameters, boss height along the axis.
    // Tube: outer diameter = bossDia, inner diameter = holeDia (0: solid rod).
    double holeDia = 3.2, bossDia = 7.0, height = 4.0;
    // BoltPattern: holes on a rectangle spacingA x spacingB (count 4), or on a circle of
    // diameter circleDia (count holes).
    bool circular = false;
    int count = 4;
    double spacingA = 16.0, spacingB = 19.0, circleDia = 20.0;
    // Pad, Block: size along the feature's u and v directions; thickness = height.
    double sizeA = 20.0, sizeB = 20.0;
    double end[3] = {0, 0, 30};   // Tube: end point [mm]
    // Holes: keep the bolt path clear through the whole envelope (no material may cover the hole).
    // Pads: keep the space in front of the face (+axis side) clear, so a mating part fits.
    bool keepClear = true;
};

enum class KeepOutKind { Box, Cylinder, Sphere };
struct KeepOut {
    std::string name = "Keep-out";
    KeepOutKind kind = KeepOutKind::Box;
    double pos[3] = {0, 0, 0};    // centre [mm] (Cylinder: centre of the axis segment)
    double axis[3] = {0, 0, 1};   // Box: normal of the size-C side; Cylinder: axis
    double angleDeg = 0;
    double sizeA = 20, sizeB = 20, sizeC = 10; // Box: edges; Cylinder: diameter = sizeA, length = sizeC; Sphere: diameter = sizeA
};

// A support or a load on a feature, in one load case. Supports fix the feature's interface
// (hole wall, pad face, tube or block body); forces are spread uniformly over it.
struct FeatureLoad {
    enum Kind { Support, Force } kind = Force;
    int feature = 0;
    int loadCase = 0;
    bool fix[3] = {true, true, true};
    double force[3] = {0, 0, 0};  // [N], total
};

struct GenerateSetup {
    std::vector<Feature> features;
    std::vector<KeepOut> keepOuts;
    // Envelope: bounding box of the features enlarged by this margin [mm] on each side
    // (-x, +x, -y, +y, -z, +z). Material may only be generated inside it.
    double margin[6] = {10, 10, 10, 10, 10, 10};
    double voxelSize = 1.0;
    Material material;
    std::vector<std::string> caseNames{"Load case 1"};
    std::vector<double> caseWeights{1.0};
    std::vector<uint8_t> caseEnabled{1};
    std::vector<FeatureLoad> loads;
    OptSettings settings;
    int exportUpsample = 2;       // export at voxel size / this (smoother surface); 1 = voxel size
    int smoothIters = 10;         // Taubin passes on the generated (non-feature) surface
};

// Envelope box [mm] (feature bodies' bounding box plus the margins).
void envelopeBox(const GenerateSetup& s, double lo[3], double hi[3]);

// Signed distances [mm] at point p (negative inside).
double featureSolidSdf(const Feature& f, const double p[3]);   // the feature's body (bosses, pad, tube wall, block)
double featureVoidSdf(const Feature& f, const double p[3]);    // its hole(s) and clearance (large positive if none)
double keepOutSdf(const KeepOut& k, const double p[3]);

struct GenerateModel {
    Problem problem;                 // voxel classes, load cases with supports and loads
    std::vector<int16_t> featureOf;  // per voxel: feature index of a Solid voxel, -1 otherwise
    std::vector<size_t> interfaceNodes; // per feature: number of interface nodes found
    std::vector<std::string> warnings;
};

// Builds the voxel problem. Throws std::runtime_error with a readable message if a feature
// is too small for the voxel size, a load refers to a missing feature or load case, etc.
GenerateModel buildGenerated(const GenerateSetup& s);

// The exported surface: isosurface of
//     min( max(filtered density, feature bodies), allowed space )
// sampled at voxelSize / upsample (density interpolated trilinearly, feature and void shapes
// exact), then Taubin-smoothed with the vertices on feature and keep-out surfaces held in
// place, so holes and pad faces stay exact while the generated members are smoothed.
// smoothIters is counted at voxel scale (applied upsample^2 times on the finer mesh).
// `filtered` is per voxel of model.problem.grid.
TriMesh generatedSurface(const GenerateSetup& s, const Grid& grid, const std::vector<float>& filtered, float iso = 0.5f, int upsample = 2,
                         int smoothIters = 10);

// Line segments (pairs of points) outlining a keep-out, for drawing.
std::vector<std::array<double, 3>> keepOutWireframe(const KeepOut& k);

// Which feature a surface point belongs to (the nearest body or hole surface), -1 if none.
int nearestFeature(const GenerateSetup& s, const double p[3]);

// Instant checks of a generate setup (features, loads per load case, envelope, goal).
std::vector<Issue> checkGenerate(const GenerateSetup& s);
// Checks that need the voxel model (feature too small, free motions, keep-solid share).
std::vector<Issue> checkGenerateFull(const GenerateSetup& s);

// Project file (format "topopt-generate-1").
void saveGenerate(const std::string& path, const GenerateSetup& s);
GenerateSetup loadGenerate(const std::string& path);

// A ready-made example: a bracket joining two 2-hole patterns, one bolted, one loaded.
GenerateSetup exampleBracket();

} // namespace topopt
