// Problem definition shared by CLI, tests and (later) the GUI.
// Units: mm, N, MPa.
#pragma once
#include "disp_limit.h"
#include "grid.h"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace topopt {

enum ElemClass : uint8_t {
    Outside = 0, // not part of the design space: zero stiffness, not counted in volume
    Design = 1,  // free density
    Solid = 2,   // keep-solid (rho = 1)
    Void = 3     // keep-void (rho = 0, stiffness E_min)
};

struct Material {
    std::string name = "generic";
    double E = 1.0;      // Young's modulus [MPa]
    double nu = 0.3;     // Poisson ratio [-]
    double yield = 0.0;  // yield strength [MPa]
    double density = 0.0; // [g/cm^3]; 0 = unknown (mass is then not reported)
    // Layer-aware strength of a printed part (FDM; improvements.md #10, THEORY 12.7). 0 = isotropic:
    // `yield` holds in every direction. With yieldZ > 0, `yield` is the strength along the layers
    // (von Mises), yieldZ the tensile strength across them and shearZ the shear strength of the
    // bond between layers (0: yieldZ / sqrt(3)). The final part is then checked per build direction.
    double yieldZ = 0.0;  // [MPa]
    double shearZ = 0.0;  // [MPa]
    bool layerAware() const { return yieldZ > 0 && yield > 0; }
    double interlayerShear() const { return shearZ > 0 ? shearZ : yieldZ / 1.7320508075688772; }
    // How the part is printed, used only for the printed-mass estimate (THEORY 17.25): solid walls
    // of printWall plus printInfill inside. The analysis itself assumes solid material. Defaults
    // are typical slicer settings (two 0.4 mm perimeters, 15 % infill).
    double printWall = 0.8;     // [mm]
    double printInfill = 0.15;  // 0..1
};

struct LoadCase {
    std::string name = "load case";
    double weight = 1.0;
    bool enabled = true;
    std::vector<uint8_t> fixed;                    // Dirichlet bits per node (size numNodes)
    std::vector<std::pair<uint32_t, double>> load; // (dof index, force [N]); repeated dofs add up
    // Free bodies (generated parts without supports, THEORY 17.7): displacements are reported
    // relative to the best-fit rigid motion of these grid nodes (the reference feature). Empty:
    // displacements are absolute (relative to the supports).
    std::vector<uint32_t> relativeTo;
    // Deflection limits in this load case (THEORY 17.9): each adds an optimization constraint
    // q <= limit and is reported by the analysis.
    std::vector<DispLimit> dispLimits;
};

struct Problem {
    Grid grid;
    Material material;
    std::vector<uint8_t> cls; // ElemClass per element
    std::vector<LoadCase> cases;
    // Partial-volume model (docs/THEORY.md section 14): fraction of each voxel that lies inside
    // the part, 0..1. Stiffness and volume of a voxel are scaled by it; the stress constraint
    // only covers voxels at least half inside. Empty = 1 everywhere (the all-or-nothing model).
    std::vector<float> fill;
    // Shape rules (symmetry, flat plate; THEORY 17.10): Design voxels with the same group id share
    // one density (the optimizer averages the design and every gradient over each group). -1 or
    // empty: no grouping.
    std::vector<int32_t> designGroup;
    // Density-filter normalisation per voxel (THEORY 17.16): the sum of filter weights the
    // filtered density is divided by. Empty: the sum over in-part neighbours (the filter is
    // renormalised at the part's boundary, the classic choice). The minimum-thickness rule sets
    // the full kernel weight instead, so space outside the envelope counts as empty and a thin
    // skin along the envelope is not cheaper than a thin member anywhere else.
    std::vector<float> filterNorm;
    double filterNormR = 0; // the filter radius [voxels] filterNorm was computed for; used only at that radius
    // Axis of a flat plate (shape rule), -1 if none: the length-scale constraint takes no
    // gradient through the plate's thickness.
    int flatAxis = -1;
    double fillAt(size_t e) const { return fill.empty() ? 1.0 : double(fill[e]); }
};

enum class OptimizerKind { OC, MMA };

// What is optimized (docs/THEORY.md section 13).
//   MinCompliance: minimize weighted compliance subject to volume <= volfrac (and, optionally,
//                  the stress constraint).
//   MinVolume:     minimize the volume subject to the stress constraint and/or a compliance
//                  limit per load case; "the lightest part that is strong (and stiff) enough".
//                  Starts from the full design space (density 1); volfrac is not used.
enum class Formulation { MinCompliance, MinVolume };

struct OptSettings {
    Formulation formulation = Formulation::MinCompliance;
    double volfrac = 0.3;        // V / V0 limit [-] (MinCompliance)
    double complianceLimit = 0;  // [N mm] per enabled load case, MinVolume only (0 = no compliance limit)
    double rmin = 1.5;           // filter radius [mm]
    double eminRatio = 1e-9;     // E_min / E0
    // SIMP continuation: p goes penalStart -> penalEnd in steps of penalStep every penalEvery iterations.
    double penalStart = 1.0, penalEnd = 3.0, penalStep = 0.25;
    int penalEvery = 5;
    // Heaviside continuation: beta starts at betaStart once p has reached penalEnd and
    // doubles every betaEvery iterations up to betaMax. betaMax <= 0 disables projection.
    double betaStart = 1.0, betaMax = 32.0, eta = 0.5;
    int betaEvery = 25;
    // Adaptive projection steps (docs/SPEEDUP_OPTIONS.md): with betaMinEvery > 0, beta doubles as soon
    // as the current step has settled - at least betaMinEvery iterations at this beta and the
    // minimized quantity (compliance, or volume for MinVolume) varied by at most stageTol
    // (relative) over the last 3 of them - and at the latest after betaEvery iterations.
    int betaMinEvery = 0;           // 0: fixed schedule (generated parts default to 8; -1 = off there)
    double stageTol = 0.005;
    // Generated parts only: run the first stages on coarser voxels (THEORY 17.20) when the part is
    // large enough to profit (kCoarseToFineMinVoxels design voxels). Saved as "coarse_to_fine".
    bool coarseToFine = true;
    // MMA is the default: with Heaviside projection the OC heuristic keeps bouncing design
    // variables at the move limit (measured on the cantilever benchmark, docs/MILESTONES.md).
    OptimizerKind optimizer = OptimizerKind::MMA;
    double move = 0.2;           // per-iteration move limit on x (MinVolume uses at most 0.05, see Optimizer)
    // Volume continuation (THEORY 17.18): with volfrac below volStart the volume limit starts at
    // volStart and falls geometrically to volfrac over the SIMP continuation (the iterations p
    // takes to reach penalEnd). 0 = off. A uniform start at a few percent density is so thin
    // that one MMA step can cut every load path (measured at 2 %: compliance x600 in 3 iterations).
    double volStart = 0;
    // Run the MMA update on the GPU (src/gpu/mma_gpu.cu; same iterates as the CPU class to
    // ~1e-11, tests/test_mma_gpu.cpp). false: the multithreaded CPU reference.
    bool mmaOnGpu = true;
    // Model the part's own boundary with partial-volume voxels (docs/THEORY.md section 14):
    // problems built from geometry get Problem::fill. Off: all-or-nothing voxels.
    bool partialVolume = false;
    // OC Lagrange-multiplier bisection: stop when (l2 - l1)/(l1 + l2) < ocBisectTol.
    // ocLambdaMax = 0 picks a unit-independent bracket automatically; a positive value
    // is the upper bracket in top3d's convention (dV/dx = 1 per voxel), used only to
    // reproduce the reference algorithm's bisection sequence exactly.
    double ocBisectTol = 1e-5;
    double ocLambdaMax = 0.0;
    int maxIter = 300;
    double tolChange = 0.01;     // stop when the max density change < tolChange (after continuation)
    // Which density the change is measured on: the physical one (what gets built; default) or the
    // raw design variable (top3d's criterion). Design variables in void regions have almost no
    // effect on the structure and can keep moving after the structure has converged.
    bool changeOnPhysical = true;
    // Minimum volume: also stop when the volume fell by less than minVolTol (relative) over the last
    // minVolWindow iterations at the final parameters - the end of a slow creep (3D bracket: 2.93 ->
    // 2.04 % over 290 iterations, mostly in the first 100). 0 = off.
    int minVolWindow = 0;
    double minVolTol = 0.005;
    double tolObjective = 1e-4;  // ... or when the objective changed by less than this (relative) over 5 iterations
    double solverRtol = 1e-5;
    // Looser solver tolerance while the design is still forming (penalty ramp and beta < 8); 0 = off.
    // The final iterations and every analysis after the run use solverRtol (docs/SPEEDUP_OPTIONS.md).
    double solverRtolEarly = 0;     // generated parts default to 1e-3 (-1 = off there)
    int solverMaxIter = 400;

    // ---- stress constraint (milestone 6, docs/THEORY.md section 11); needs MMA ----
    // One constraint per enabled load case:  c * ( sum_e (rho_e^q * vonMises_e)^P )^(1/P) <= stressLimit,
    // where vonMises_e is the solid-material stress at the voxel centre and c is the adaptive
    // normalization that makes the p-norm track the true maximum.
    bool stressConstraint = false;
    double stressLimit = 0.0;        // [MPa], e.g. yield / safety factor
    // Generated parts: required safety factor (0 = none). With it the stress constraint is on and its
    // limit is yield / safetyFactor; the CLI and app check the final part and, if it misses, rerun
    // with the limit corrected by the measured ratio (docs/progress/improvements.md #1).
    double safetyFactor = 0.0;      // with MinCompliance: the volume fraction is searched instead
    double stressP = 8.0;            // p-norm exponent
    double stressQ = 0.5;            // relaxation exponent q (stress of gray material = rho^q * solid stress)
    double stressAlpha = 0.5;        // damping of the normalization update
    // Keep-solid voxels are left out of the constraint: they are where loads and supports
    // act, and the stress there is singular (it would make the constraint unsatisfiable).
    bool stressExcludeSolid = true;

    // ---- buckling constraint (THEORY 17.32); needs MMA ----
    // Required buckling load factor (0 = off): per enabled load case, the lowest buckling factors of
    // the voxel model (aggregated over bucklingModes modes by a p-norm of 1 / factor) must stay at
    // or above it. Switched on once beta >= bucklingBetaStart (a grey design buckles in ways the
    // final part cannot).
    double bucklingFactor = 0.0;
    double bucklingBetaStart = 8.0;
    int bucklingModes = 3;
    double bucklingP = 16.0;
    double bucklingTol = 1e-3;      // Lanczos residual per evaluation (tests use tighter)

    // ---- manufacturing rules (THEORY 17.11-17.12) ----
    // Printable without supports: Langelaar's overhang filter along this build direction
    // (0 = +X, 1 = -X, 2 = +Y, 3 = -Y, 4 = +Z, 5 = -Z; -1 = off). Overhangs up to 45 degrees.
    int overhangDir = -1;
    double amP = 40.0, amEps = 1e-4;
    // Minimum member size (robust formulation): stiffness, stress and deflections are evaluated on
    // the eroded design (threshold eta + robustDelta), the volume on the dilated one (eta -
    // robustDelta, limit adapted so the nominal design meets volfrac); the exported part is the
    // nominal design. With delta = 0.25 the smallest member (and hole) is about rmin wide.
    bool robust = false;
    double robustDelta = 0.25;
    // Floating material (THEORY 17.15): once continuation has finished, after every update the
    // Design voxels of face-connected pieces that hold no keep-solid voxel get density 0.
    bool removeIslands = false;
    // ... starting only after this many iterations at the final continuation stage. Right after the
    // last projection step the design is not crisp yet, and a member still joined through grey
    // (< 0.5) voxels counts as floating: removing it cut a load path on the quad sample with the
    // fast schedule (compliance x3e5 for a few iterations, final part +11 %). Plateau stops wait
    // 5 iterations after any removal.
    int removeIslandsAfter = 10;
    // Minimum member thickness [mm] (THEORY 17.16-17.17); 0 = off. Adds the geometric length-scale
    // constraint (Zhou et al. 2015) g <= lengthEps once the projection has started; the filter
    // radius must equal the minimum (effectiveSettings does that for generated parts).
    double minThickness = 0;
    double lengthEps = 1e-6;
    // g is averaged over all design voxels, so at a low volume fraction the same eps allows more thin
    // material per gram (3D bracket: 0.08 % of the surface under 1.67 mm at 12 %, 1.97 % at 2 %).
    // With lengthEpsRefVolume > 0 the limit is eps * min(1, volume / lengthEpsRefVolume): the target
    // volume (stiffness goal) or the current one (minimum volume). Off: with 0.12 the thin surface at
    // 2 % fell only from 2.1 to 0.9 % and the safety factor 8 % (docs/progress/improvements.md #9).
    double lengthEpsRefVolume = 0;
    // The constraint is switched on once beta >= lengthBetaStart (and beta > 0). Minimum volume
    // needs a sharp design first: on a grey design the indicator calls every member thin, and
    // removing the grey material satisfies it as well as minimum volume does, so the two overrule
    // a stress limit (3D bracket: peak 780 MPa vs a 25 MPa limit). docs/progress/improvements.md.
    double lengthBetaStart = 0;
    double lengthEtaE = 0.75;
};

// Hook for external warm starts (e.g. a future ML surrogate): anything that can
// fill a design-variable field for a given problem. The default is uniform = volfrac.
class InitialDensitySource {
public:
    virtual ~InitialDensitySource() = default;
    // x has numElems entries; fill values in [0,1] for Design voxels (others are overwritten).
    virtual void fill(const Problem& problem, const OptSettings& settings, std::vector<float>& x) = 0;
};

class UniformInitialDensity final : public InitialDensitySource {
public:
    void fill(const Problem&, const OptSettings& s, std::vector<float>& x) override {
        for (auto& v : x) v = float(s.volfrac);
    }
};

} // namespace topopt
