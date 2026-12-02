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

enum class FeatureKind { HoleMount, BoltPattern, Pad, Tube, Block, Hook };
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
    // Holes: keep the bolt path clear (no material may cover the hole).
    // Pads: keep the space in front of the face (+axis side) clear, so a mating part fits.
    bool keepClear = true;
    // HoleMount, BoltPattern with keepClear: where the bolt path is cleared (improvements.md #5).
    //  headSide 0: along the whole axis, both directions, through the whole envelope.
    //  headSide +1 / -1: the bolt's head rests on the boss face on the +axis / -axis side. Cleared: the
    //   bore through the boss; on the head side a cylinder of headDia (0: twice the hole) reaching
    //   headClear beyond the boss face (head height plus room for the tool); on the other side the
    //   shank, at hole diameter, reaching shankClear beyond the boss face (the thread into the mating
    //   part, or a nut). Each hole of a pattern gets the same.
    int headSide = 0;
    double headDia = 0, headClear = 15.0, shankClear = 10.0;
    // Hook: an open arc around a bar (or rod) that the part hangs on or leans against (THEORY 17.26).
    //  pos -> end: the bar's axis over the hook's width; holeDia: inside diameter (bar plus
    //  clearance); bossDia: outside diameter. axis: direction from the bar's centre to the middle of
    //  the arc (its component along the bar is ignored); arcDeg: how far the arc wraps (< 360).
    //  The opposite side stays open: a channel as wide as the inside diameter leads from the bar out
    //  past the outside diameter, so the part can be lifted off and never closes into a ring.
    //  keepClear keeps the bar free of material along its whole length.
    //  Supports and loads act on the inside surface where the bar bears: within contactDeg (full
    //  width; 0 = the whole arc) around contactDir (its component across the bar).
    double arcDeg = 200.0;
    double contactDir[3] = {0, 0, 1};
    double contactDeg = 0.0;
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
// (hole wall, pad face, tube or block body). Forces and torques are spread over the interface as
// the smallest nodal forces with exactly the given resultant force and moment (THEORY 17.6):
// a force acts at the interface's centroid; a torque is a pure couple (zero net force).
struct FeatureLoad {
    enum Kind { Support, Force, Torque } kind = Force;
    int feature = 0;
    int loadCase = 0;
    bool fix[3] = {true, true, true};
    double force[3] = {0, 0, 0};  // [N], total (Force)
    double torque[3] = {0, 0, 0}; // [N mm], moment vector (Torque); right-hand rule
};

// A mass the part carries (motor, battery, camera), attached to a feature. It exists in every
// load case and is loaded there by that case's g-load: force = mass x 9.80665 m/s^2 x g-load,
// acting at the mass's centre (feature centre + offset), so an offset mass also loads the
// feature with a moment. The part's own weight is not included (docs/GENERATE_PLAN.md, Risks).
struct FeatureMass {
    std::string name = "Mass";
    int feature = 0;
    double grams = 0;
    double offset[3] = {0, 0, 0}; // centre of mass relative to the feature's centre [mm]
};

constexpr double kStandardGravity = 9.80665; // [m/s^2]

// A limit on how far a feature may move in a load case (THEORY 17.9): the mean displacement of
// its interface (hole wall, pad face, ...), in any direction or along `dir`, relative to the
// supports, or for a free body relative to the reference feature.
struct DeflectionLimit {
    int feature = 0;
    int loadCase = 0;
    double limit = 0.5;            // [mm]
    bool anyDirection = true;
    double dir[3] = {0, 0, -1};    // along this direction (sign does not matter)
};

// Shape rules (THEORY 17.10), all optional. They act on the generated material (Design voxels);
// the features stay exactly as placed.
struct ShapeRules {
    bool mirror[3] = {false, false, false}; // mirror planes normal to X, Y, Z through the centre
    int fold = 1;                           // N-fold rotational symmetry about an axis through the centre (1 = off)
    int foldAxis = 2;                       // 0 = X, 1 = Y, 2 = Z
    bool flat = false;                      // flat plate (2.5D): one density per column along flatAxis
    int flatAxis = 2;
    bool autoCentre = true;                 // centre of symmetry = centre of the envelope
    double centre[3] = {0, 0, 0};           // [mm], when !autoCentre
    bool any() const { return mirror[0] || mirror[1] || mirror[2] || fold > 1 || flat; }
};

struct GenerateSetup {
    // Transient, not saved: forces the voxel size (the coarse stage of coarse-to-fine, docs/SPEEDUP_OPTIONS.md).
    double voxelOverride = 0;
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
    std::vector<FeatureMass> masses;
    // Load cases without any support are free bodies (a frame in flight, THEORY 17.7): the loads
    // are balanced by the inertia of the masses and deflections are measured relative to this
    // feature (-1: automatic, the feature carrying the most mass).
    int referenceFeature = -1;
    std::vector<DeflectionLimit> deflectionLimits;
    // What settings.volfrac (stiffness goal) is a share of (THEORY 17.29). true: the free space, the
    // envelope minus the features (0.10 = the generated material fills 10 % of the room around the
    // features; the features are always full and do not count). false: the whole envelope, features
    // included (project files written before this option, which keep their meaning).
    bool volfracOfFreeSpace = false;
    // Material budget in grams for "stiffest part" (MinCompliance); 0 = use settings.volfrac.
    // Converted to a volume fraction of the envelope with the material's density.
    double massBudget = 0;
    ShapeRules rules;
    // Per load case: the g-load, i.e. the acceleration the masses feel, in units of g, pointing
    // where they are pushed. Resting under gravity (z up): (0, 0, -1); a 5 g hard landing:
    // (0, 0, -5). Missing entries count as (0, 0, -1).
    std::vector<std::array<double, 3>> caseGLoad{{0.0, 0.0, -1.0}};
    OptSettings settings;
    int exportUpsample = 2;       // export at voxel size / this (smoother surface); 1 = voxel size
    int smoothIters = 10;         // Taubin passes on the generated (non-feature) surface
};

// The g-load of load case c (default (0, 0, -1) if not given).
std::array<double, 3> caseGLoadOf(const GenerateSetup& s, size_t c);
// The force [N] a mass feels in load case c, and the point it acts at [mm].
std::array<double, 3> massForce(const GenerateSetup& s, const FeatureMass& m, size_t c);
std::array<double, 3> massCentre(const GenerateSetup& s, const FeatureMass& m);

// Nodal forces on a set of points with exactly the resultant force F and the moment M about
// `about`: the least-squares (smallest sum of |f_n|^2) solution f_n = F/N + b x (x_n - c),
// J b = M + (about - c) x F (c = centroid, J = sum |r|^2 I - r r^T). Adds to `out` (3 per point).
// Throws std::runtime_error if the points are collinear and a moment is asked for.
void distributeLoad(const std::vector<std::array<double, 3>>& pts, const double F[3], const double M[3], const double about[3],
                    std::vector<std::array<double, 3>>& out);

// Centre of symmetry [mm] (the envelope centre unless rules.autoCentre is off).
void symmetryCentre(const GenerateSetup& s, double c[3]);
// Groups of Design voxels that share one density under the shape rules (per voxel of the grid;
// -1 for voxels that are not Design). cls is the voxel model's class array.
std::vector<int32_t> shapeRuleGroups(const GenerateSetup& s, const Grid& g, const std::vector<uint8_t>& cls);

// Envelope box [mm] (feature bodies' bounding box plus the margins).
void envelopeBox(const GenerateSetup& s, double lo[3], double hi[3]);

// Signed distances [mm] at point p (negative inside).
double featureSolidSdf(const Feature& f, const double p[3]);   // the feature's body (bosses, pad, tube wall, block)
double featureVoidSdf(const Feature& f, const double p[3]);    // its hole(s) and clearance (large positive if none)
double keepOutSdf(const KeepOut& k, const double p[3]);

// What inertia relief found for a load case without supports.
struct FreeBodyCase {
    bool free = false;
    double totalMass = 0;         // [g], lumped masses
    double centre[3] = {0, 0, 0}; // their centre of mass [mm]
    double accel[3] = {0, 0, 0};  // rigid-body acceleration [g] on top of the case's g-load
    double angAccel[3] = {0, 0, 0}; // [rad/s^2] about the centre of mass
    int reference = -1;           // feature that deflections are measured against
    uint32_t holdNodes[3] = {0, 0, 0}; // the 3-2-1 support nodes (grid nodes)
    uint8_t holdBits[3] = {0, 0, 0};
};

// Whether load case c has no support (is treated as a free body).
bool caseIsFree(const GenerateSetup& s, size_t c);

// The reference feature of free load cases (resolves -1 to the feature with the most mass).
int referenceFeatureOf(const GenerateSetup& s);

struct GenerateModel {
    Problem problem;                 // voxel classes, load cases with supports and loads
    std::vector<int16_t> featureOf;  // per voxel: feature index of a Solid voxel, -1 otherwise
    std::vector<size_t> interfaceNodes; // per feature: number of interface nodes found
    std::vector<std::string> warnings;
    std::vector<FreeBodyCase> freeBody; // per load case
};

// One line describing what inertia relief found for load case c ("" if it is not free).
std::string describeFreeBody(const GenerateSetup& s, const GenerateModel& m, size_t c);

// The optimizer settings to run with: settings, with a gram budget turned into the volume
// fraction (needs the model for the envelope volume). Throws if the budget needs a density.
OptSettings effectiveSettings(const GenerateSetup& s, const GenerateModel& m);

// Coarse-to-fine (THEORY 17.20): the penalty ramp and the projection steps up to betaSwitch run on
// coarser voxels (1.5x the fine size, at least half the minimum thickness), then the run continues on
// the fine voxels from the resampled design.
struct CoarseStage {
    GenerateModel model;   // the setup voxelized at `voxel`
    OptSettings settings;  // stops once beta reaches betaSwitch and the design has settled
    double voxel = 0, betaSwitch = 8;
};
// Builds the coarse stage of setup s and adjusts `fine` (the fine stage's settings) to continue from
// it: p = penalEnd, beta from betaSwitch, no volume continuation. Returns false and changes nothing
// when the fine grid has fewer than minDesignVoxels design voxels (not worth it), or when the
// features take more than 90 % of the volume fraction on the coarse grid (stiffness goal).
// Volume search for the lightest part with a required safety factor S (stiffness goal; CLI and
// app): trials are (volume fraction, final-part safety factor). Returns the next volume fraction to
// try, or a negative value when the search is done (a passing trial within 8 % above S, or the
// bracket between the heaviest failing and the lightest passing trial narrower than 5 %). Before the
// target is bracketed the safety factor is extrapolated as volume^0.6 (3D bracket volume study),
// aiming 3 % above S; afterwards log-log interpolation between the bracket ends.
// "Passing" means sf >= 0.98 S. lo/hi: allowed volume fractions.
struct SearchTrial { double volfrac = 0, sf = 0; };
double nextSearchVolume(const std::vector<SearchTrial>& trials, double S, double lo, double hi);

// Share of the part's volume that features (keep-solid voxels) take, weighted by the voxels' fill
// fractions exactly as the optimizer counts it (its "keep-solid regions alone exceed the volume
// fraction" test). A count of whole voxels reads lower where design voxels are partly filled
// (improvements.md #13). 0 for an empty part.
double featuresShare(const Problem& p);
// Conversions between a share of the free space and a share of the whole envelope (what the
// optimizer limits), for features taking `share` of the envelope.
inline double envelopeFraction(double freeFrac, double share) { return share + freeFrac * (1 - share); }
inline double freeSpaceFraction(double envFrac, double share) { return share < 1 ? (envFrac - share) / (1 - share) : 0.0; }

// Lightest part within limits (minimum volume with a required safety factor S; THEORY 17.33): after
// a run, the final part's strength safety factor s and buckling factor b (0 = none) decide whether
// to run again from that design, with the stress limit and the buckling target scaled:
//  - done when min(s, b) is in [0.98 S, 1.10 S];
//  - s below 0.98 S: stress limit x s / S; b below 0.98 S: buckling target x S / b (with the
//    buckling constraint on; without it, stress limit x sqrt(b / S), as a member's buckling load
//    grows as its area squared);
//  - min(s, b) above 1.10 S (stronger than needed): both loosened, stress limit x min(s / S, 1.5),
//    buckling target x max(S / b, 0.7), so material comes off until one of them holds the part.
struct LimitCorrection {
    bool done = true;
    double stressScale = 1, bucklingScale = 1;
};
LimitCorrection correctLimits(double S, double strengthSF, double bucklingSF, bool bucklingConstraint);

inline constexpr size_t kCoarseToFineMinVoxels = 300000; // below this the fine run is short anyway
bool prepareCoarseStage(const GenerateSetup& s, const GenerateModel& fineModel, OptSettings& fine, CoarseStage& out, double betaSwitch = 8,
                        size_t minDesignVoxels = 0);

// The voxel size a setup runs with: settings' minimum thickness / 3 when that is finer than the
// chosen voxel size (a member must span at least three voxels to be represented reliably).
double effectiveVoxelSize(const GenerateSetup& s);

// Filter normalisation that pads the envelope with empty space (THEORY 17.16): the full kernel
// weight, except across the faces normal to `flatAxis` (a flat plate's thickness; -1 = none),
// where the filter stays renormalised so the plate keeps its full thickness. rVox: filter radius
// in voxels; layers lo..hi along flatAxis are the envelope's.
std::vector<float> paddedFilterNorm(const Grid& g, const std::vector<uint8_t>& cls, double rVox, int flatAxis, int lo, int hi);
// The filter radius [mm] a setup runs with (the minimum thickness, when that rule is on).
double filterRadiusOf(const GenerateSetup& s);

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
// Sub-voxel pieces of the surface that are not attached to the part (smaller than one voxel) are
// dropped; `report` (optional) says how many, and how many larger separate pieces were kept.
struct SurfaceReport { size_t piecesDropped = 0, extraPieces = 0; double volumeDropped = 0; };
TriMesh generatedSurface(const GenerateSetup& s, const Grid& grid, const std::vector<float>& filtered, float iso = 0.5f, int upsample = 2,
                         int smoothIters = 10, SurfaceReport* report = nullptr);

// Line segments (pairs of points) outlining a keep-out, for drawing.
std::vector<std::array<double, 3>> keepOutWireframe(const KeepOut& k);

// Which feature a surface point belongs to (the nearest body or hole surface), -1 if none.
int nearestFeature(const GenerateSetup& s, const double p[3]);

// Instant checks of a generate setup (features, loads per load case, envelope, goal).
std::vector<Issue> checkGenerate(const GenerateSetup& s);
// Checks that need the voxel model (feature too small, free motions, keep-solid share).
std::vector<Issue> checkGenerateFull(const GenerateSetup& s);
// The features' share against the volume budget alone (part of checkGenerateFull), for a model
// already built: called right before a run.
std::vector<Issue> checkFeaturesShare(const GenerateSetup& s, const GenerateModel& m);

// Project file (format "topopt-generate-1").
void saveGenerate(const std::string& path, const GenerateSetup& s);
GenerateSetup loadGenerate(const std::string& path);

// A ready-made example: a bracket joining two 2-hole patterns, one bolted, one loaded.
GenerateSetup exampleBracket();

// Templates (phase 7): a whole setup from a few numbers.
// Multirotor frame: motors on a circle (X layout), a flight stack in the centre, prop discs and
// motor-shaft clearances as keep-outs, a flat plate with N-fold and mirror symmetry, and three
// load cases: "Punch-out" (full thrust and motor torques, in flight), "Hard landing" (the g-load
// on the masses, standing on the motor pods) and "Arm strike" (a side hit on one motor, in flight).
struct QuadTemplate {
    int motors = 4;                     // 3 .. 8
    double wheelbase = 250;             // motor-to-motor across the frame [mm]
    double motorPatternA = 16, motorPatternB = 19; // motor bolt rectangle [mm] (e.g. 16 x 19 for 22xx-23xx)
    double motorHole = 3.2;             // [mm]
    double shaftClearance = 8;          // motor shaft / circlip clearance [mm]
    double stackPattern = 30.5;         // flight stack, square [mm] (20, 25.5, 30.5)
    double stackHole = 3.2;
    double propDia = 127;               // [mm] (5 inch)
    double plate = 5;                   // plate thickness [mm]
    double motorMass = 32, stackMass = 20, batteryMass = 180; // [g]
    double thrust = 8;                  // per motor at full throttle [N]
    double motorTorque = 100;           // reaction torque per motor at full throttle [N mm]
    double landingG = 5;                // hard landing [g]
    double strikeForce = 20;            // side hit on one motor [N]
};
GenerateSetup quadFrameTemplate(const QuadTemplate& t);

// Bracket between two bolt patterns: pattern A bolted (fixed), a force on pattern B.
struct BracketTemplate {
    double posA[3] = {0, 0, 0}, axisA[3] = {0, 0, 1};
    double posB[3] = {80, 0, 30}, axisB[3] = {0, 0, 1};
    double spacingA = 20, spacingB = 20; // square patterns [mm] (0: a single hole)
    double hole = 4.3;                  // [mm] (M4 clearance)
    double plate = 5;                   // boss height [mm]
    double force[3] = {0, 0, -100};     // on B [N]
};
GenerateSetup bracketTemplate(const BracketTemplate& t);

} // namespace topopt
