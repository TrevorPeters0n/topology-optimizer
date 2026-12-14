// Headless CLI. All benchmarks and tests use this code path.
//   topopt_cli info
//   topopt_cli run <project.json> [--out <dir>]
//   topopt_cli bench <cantilever|mbb> [nx ny nz] [--top3d] [--optimizer oc|mma]
//                    [--volfrac v] [--rmin r_mm] [--max-iter n] [--out <dir>]
//   topopt_cli run-setup <file.topopt.json> [--out <dir>] [--h <mm>]   project made in the app (geometry + face selections)
//   topopt_cli solve <nx> <ny> <nz> [--rtol r]     single FE solve (timing / VRAM)
// Options for run / bench / run-setup:
//   --export <file.stl>   write the smoothed isosurface and run the verification step
//   --min-sf <x>          warn when a safety factor is below x (default 2)
//   --smooth <n>          Taubin iterations for the export (default 10)
//   --stress-limit <MPa>  add the stress constraint (one per load case; uses MMA)
//   --mma-cpu             run the MMA update on the CPU (reference implementation)
//   --min-volume          minimize volume instead of compliance; needs --stress-limit and/or
//                         --compliance-limit (or the project's settings)
//   --compliance-limit <N mm>  with --min-volume: compliance limit per load case
//   --partial-volume      run-setup: model the part's boundary with partial-volume voxels
//   --penal-start <p>, --move <m>   SIMP continuation start, MMA move limit
// bench also accepts "lbracket" (n t n voxels; leg width 0.4 n).
//   topopt_cli voxelize <part.stl|.step> --h <mm> [--out <dir>]   import + voxelize report
//   topopt_cli generate <file.generate.json> [--h mm] [--upsample n] [--smooth n] [--out dir] [--export part.stl]
//   topopt_cli generate --example <file.generate.json>          write the example generate project
#include "core/benchmarks.h"
#include "core/project_io.h"
#include "core/setup.h"
#include "core/generate.h"
#include "core/print_export.h"
#include <functional>
#include "core/supports.h"
#include "core/voxelize.h"
#include "core/isosurface.h"
#include "core/mesh_query.h"
#include "core/wall_thickness.h"
#include "core/warm_start.h"
#include "core/orientation.h"
#include "gpu/analysis.h"
#include "gpu/buckling.h"
#include "gpu/optimizer.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace topopt;

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void printMemory() {
    size_t freeB = 0, totalB = 0;
    gpu::deviceMemInfo(freeB, totalB);
    std::printf("GPU memory: %.1f MB in solver buffers (peak %.1f MB); device total %.0f MB, in use by all processes %.0f MB\n",
                gpu::deviceBytesAllocated() / 1048576.0, gpu::deviceBytesPeak() / 1048576.0, totalB / 1048576.0,
                (totalB - freeB) / 1048576.0);
}

bool gNoBuckling = false; // --no-buckling

// Buckling check of a generated part (THEORY 17.28): the load factor at which it buckles, next
// to the strength safety factor `strengthSF`; `requiredSF` is what the part should reach.
gpu::PartBuckling printBuckling(const GenerateSetup& gs, const TriMesh& mesh, const Problem& prob) {
    const gpu::PartBuckling pb = gpu::bucklingOfGeneratedPart(gs, mesh);
    std::printf("  Buckling (linear, voxels of %.3g and %.3g mm, extrapolated; %.1f s):\n", pb.voxel, 2 * pb.voxel, pb.seconds);
    for (size_t i = 0; i < pb.factor.size(); ++i) {
        if (i >= prob.cases.size() || !pb.fine.cases[i].enabled) continue;
        const gpu::BucklingCase& c = pb.fine.cases[i];
        if (pb.factor[i] <= 0) { std::printf("    %-24s does not buckle (nothing is compressed enough)\n", prob.cases[i].name.c_str()); continue; }
        std::printf("    %-24s buckles at about %.3g x the loads (%.3g at %.3g mm), folding most at (%.1f, %.1f, %.1f)%s\n", prob.cases[i].name.c_str(),
                    pb.factor[i], pb.fineFactor[i], pb.voxel, c.at[0], c.at[1], c.at[2], c.converged ? "" : "  [eigen solver did not converge]");
    }
    return pb;
}

// Printed-mass estimate of the final part (THEORY 17.25).
void printPrinted(const Material& m, const PrintedVolume& p) {
    if (p.solid <= 0) return;
    const double core = 100 * p.core / p.solid;
    if (m.density > 0)
        std::printf("  printed with %.2g mm walls and %.0f %% infill: about %.3g g (solid %.3g g; %.0f %% of the volume is deeper than the walls)\n",
                    m.printWall, 100 * m.printInfill, p.printed * m.density / 1000.0, p.solid * m.density / 1000.0, core);
    else
        std::printf("  printed with %.2g mm walls and %.0f %% infill: about %.4g mm^3 of material (%.0f %% of the volume is deeper than the walls)\n",
                    m.printWall, 100 * m.printInfill, p.printed, core);
    // The analysis assumes solid material; with much of the part on infill it overstates the strength.
    if (core > 10 && m.printInfill < 0.999)
        std::printf("  note: stiffness and safety factors assume solid material; for those, print with 100 %% infill (or walls of %.2g mm or more)\n",
                    p.maxDepth);
    std::printf("  (printed-mass estimate: sample %.3g mm, %.1f s)\n", p.sample, p.seconds);
}

void printAnalysis(const Problem& prob, const gpu::Analysis& a, double minSF) {
    std::printf("Optimized field, all-or-nothing voxel model (von Mises at voxel centres, density >= 0.5; peaks at curved or stepped surfaces are unreliable here):\n");
    std::printf("  %-20s %14s %12s %12s %10s %12s\n", "load case", "compl. [N mm]", "max vM [MPa]", "p99.9 [MPa]", "safety f.", "max |u| [mm]");
    for (const auto& c : a.cases) {
        if (!c.enabled) continue;
        char sf[32];
        if (c.safetyFactor > 0) std::snprintf(sf, sizeof(sf), "%.2f", c.safetyFactor); else std::snprintf(sf, sizeof(sf), "n/a");
        std::printf("  %-20s %14.5e %12.4g %12.4g %10s %12.4g%s\n", c.name.c_str(), c.compliance, c.maxVonMises, c.p999VonMises, sf, c.maxDisp,
                    c.converged ? "" : "   (solver did NOT converge)");
    }
    if (prob.material.yield > 0) {
        if (a.minSafetyFactor < minSF)
            std::printf("  WARNING: lowest safety factor %.2f is below %.2f (yield %.4g MPa). The part is predicted to yield or has too little margin.\n", a.minSafetyFactor, minSF, prob.material.yield);
        else
            std::printf("  Lowest safety factor %.2f (limit %.2f, yield %.4g MPa).\n", a.minSafetyFactor, minSF, prob.material.yield);
    } else {
        std::printf("  No yield strength set: safety factors not available.\n");
    }
    std::printf("  Material volume %.5g mm^3", a.materialVolume);
    if (a.massGrams > 0) std::printf(", mass %.4g g", a.massGrams);
    std::printf("\n");
}

const char* layerModeName(int m) { return m == 0 ? "in the layers" : m == 1 ? "layers pulled apart" : "layer bond sheared"; }

// Print orientation for FDM (THEORY 17.19) and, with a layer-aware material, the final part's
// safety factor per build direction (THEORY 12.7). Returns the safety factor to act on: with a
// layer-aware material the one in the suggested orientation (or the build direction the design was
// made printable for), else the isotropic one. `js` (optional) gets the table.
// One any-angle print orientation (THEORY 17.27) as JSON.
nlohmann::json orientationJson(const Problem& prob, const BuildOrientation& o, bool layer) {
    nlohmann::json r = {{"name", o.name}, {"up", {o.dir[0], o.dir[1], o.dir[2]}}, {"plate_side", {-o.dir[0], -o.dir[1], -o.dir[2]}},
                        {"support_share", o.overhangShare}, {"plate_area_mm2", o.plateArea}, {"height_mm", o.height}};
    if (o.strengthSF > 0) r["safety_factor"] = o.strengthSF;
    if (layer && o.strengthMode >= 0) r["governed_by"] = layerModeName(o.strengthMode);
    if (o.strengthCase >= 0 && o.strengthCase < int(prob.cases.size())) r["governing_case"] = prob.cases[o.strengthCase].name;
    return r;
}

void printAnyAngle(const Problem& prob, const char* what, const BuildOrientation& o, bool layer) {
    std::printf("    %-17s up = %s (the side facing (%.2f, %.2f, %.2f) goes on the plate): %.1f %% needs support, %.0f mm^2 flat on the plate, %.1f mm tall",
                what, o.name.c_str(), -o.dir[0] + 0.0, -o.dir[1] + 0.0, -o.dir[2] + 0.0, 100 * o.overhangShare, o.plateArea, o.height);
    if (o.strengthSF > 0) {
        std::printf(", SF %.2f", o.strengthSF);
        if (layer && o.strengthMode >= 0 && o.strengthCase >= 0)
            std::printf(" (%s, '%s'): predicted to break at about %.2f x the loads", layerModeName(o.strengthMode), prob.cases[o.strengthCase].name.c_str(), o.strengthSF);
    }
    std::printf("\n");
}

double reportOrientation(const Problem& prob, const OptSettings& set, const TriMesh& mesh, const gpu::VerifyReport& v, double minSF,
                         nlohmann::json* js = nullptr, BuildOrientation* chosen = nullptr, bool* madePrintable = nullptr) {
    std::vector<BuildOrientation> bo = rankBuildOrientations(mesh);
    if (bo.empty()) return v.surfaceMinSafetyFactorAway;
    const bool layer = !v.layer.empty();
    for (auto& o : bo)
        if (const gpu::LayerStrength* l = gpu::layerStrengthFor(v.layer, o.dir)) {
            o.strengthSF = l->minSafetyFactor;
            o.strengthCase = l->governingCase;
            o.strengthMode = l->governingCase >= 0 ? l->mode[l->governingCase] : -1;
            if (l->governingCase >= 0) for (int a = 0; a < 3; ++a) o.strengthAt[a] = l->at[size_t(l->governingCase)][a];
        }
    // A design made printable without supports for one direction is printed that way.
    const size_t fixedIdx = buildOrientationIndex(bo, set.overhangDir);
    const bool fixedDir = fixedIdx < bo.size();
    std::printf("  Print orientation (surface facing down > 45 deg needs support; up = build direction)%s:\n",
                layer ? ", with the safety factor of the part printed that way" : "");
    std::vector<size_t> rows;
    for (size_t k = 0; k < std::min<size_t>(3, bo.size()); ++k) rows.push_back(k);
    size_t weakest = 0;
    for (size_t k = 1; k < bo.size(); ++k) if (bo[k].strengthSF < bo[weakest].strengthSF) weakest = k;
    if (fixedDir && std::find(rows.begin(), rows.end(), fixedIdx) == rows.end()) rows.push_back(fixedIdx);
    for (size_t k : rows) {
        const BuildOrientation& o = bo[k];
        std::printf("    %-8s %5.1f %% of the surface needs support (%6.0f mm^2), %5.0f mm^2 flat on the plate, %5.1f mm tall", o.name.c_str(),
                    100 * o.overhangShare, o.overhangArea, o.plateArea, o.height);
        if (layer && o.strengthCase >= 0)
            std::printf(", SF %5.2f (%s, '%s')", o.strengthSF, layerModeName(o.strengthMode), prob.cases[o.strengthCase].name.c_str());
        std::printf("%s\n", fixedDir && k == fixedIdx ? "   <- made printable for this one" : "");
    }
    const BuildOrientation& w = *std::max_element(bo.begin(), bo.end(), [](const BuildOrientation& a, const BuildOrientation& b) { return a.overhangArea < b.overhangArea; });
    std::printf("    most support: %s, %.1f %%", w.name.c_str(), 100 * w.overhangShare);
    if (layer) std::printf("; weakest of these: %s, SF %.2f", bo[weakest].name.c_str(), bo[weakest].strengthSF);
    std::printf("\n");
    // Any angle (THEORY 17.27): the two orientations offered.
    const gpu::PrintChoice& pc = v.print;
    BuildOrientation easiest = pc.easiest;
    if (fixedDir) {
        easiest = bo[fixedIdx];
        if (!layer) { // isotropic: the strength and where it breaks do not depend on the orientation
            easiest.strengthSF = pc.easiest.strengthSF;
            easiest.strengthCase = pc.easiest.strengthCase;
            for (int a = 0; a < 3; ++a) easiest.strengthAt[a] = pc.easiest.strengthAt[a];
        }
    }
    if (chosen) *chosen = easiest;
    if (madePrintable) *madePrintable = fixedDir;
    std::printf("  Any angle (%zu directions, %zu checked exactly, %.1f s):\n", pc.candidates, pc.exact, pc.seconds);
    printAnyAngle(prob, fixedDir ? "made printable:" : "easiest to print:", easiest, layer);
    if (layer) printAnyAngle(prob, "strongest:", pc.strongest, layer);
    if (layer && !fixedDir && easiest.strengthSF < minSF)
        std::printf("    No orientation reaches the safety factor %.2f; the strongest is the one to print.\n", minSF);
    if (js) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& o : bo) {
            nlohmann::json r = {{"name", o.name}, {"support_share", o.overhangShare}, {"plate_area_mm2", o.plateArea}, {"height_mm", o.height}};
            if (layer) r["safety_factor"] = o.strengthSF;
            arr.push_back(r);
        }
        (*js)["orientations"] = arr;
        (*js)["suggested_orientation"] = easiest.name;
        (*js)["print_easiest"] = orientationJson(prob, easiest, layer);
        if (layer) (*js)["print_strongest"] = orientationJson(prob, pc.strongest, layer);
    }
    return layer ? easiest.strengthSF : v.surfaceMinSafetyFactorAway;
}

using SurfaceFn = std::function<TriMesh(const std::vector<float>& filtered)>;

// What a run hands back to a caller that may run again (the safety-factor correction loop).
struct RunReport {
    double finalSF = 0;          // lowest final-part safety factor away from supports and loads (0 = none)
    std::vector<float> design;   // design variables, outside voxels -1
    double materialVolume = 0;   // [mm^3] of the optimized field
    double strengthSF = 0;       // strength alone (0 = unknown)
    double bucklingSF = 0;       // buckling factor of the final part (0 = none / not checked)
    std::vector<std::vector<gpu::BucklingMode>> bucklingModes; // the optimizer's last modes (for a rerun)
};

int runOptimization(const Problem& prob, const OptSettings& set, const std::string& outDir, const std::string& exportPath = "", double minSF = 2.0, int smoothIters = 10,
                    const TriMesh* partMesh = nullptr, const SurfaceFn& surfaceFn = nullptr, InitialDensitySource* init = nullptr,
                    std::vector<float>* stageDesign = nullptr, RunReport* report = nullptr, const GenerateSetup* buckleSetup = nullptr,
                    std::vector<std::vector<gpu::BucklingMode>>* startModes = nullptr) {
    const Grid& g = prob.grid;
    std::printf("Grid %d x %d x %d voxels of %.4g mm (%zu elements, %zu dofs)\n", g.nx, g.ny, g.nz, g.h, g.numElems(), g.numDofs());
    std::printf("Material %s: E = %.6g MPa, nu = %.3g\n", prob.material.name.c_str(), prob.material.E, prob.material.nu);
    if (set.formulation == Formulation::MinVolume) {
        std::printf("Minimum volume (start: full design space)");
        if (set.stressConstraint) std::printf(", stress limit %.4g MPa", set.stressLimit);
        if (set.complianceLimit > 0) std::printf(", compliance limit %.6g N mm per load case", set.complianceLimit);
        std::printf("\nFilter radius %.4g mm, optimizer MMA (%s), device %s\n", set.rmin, set.mmaOnGpu ? "GPU" : "CPU", gpu::deviceName());
    } else {
        std::printf("Volume fraction limit %.3f, filter radius %.4g mm, optimizer %s, device %s\n", set.volfrac, set.rmin,
                    set.optimizer == OptimizerKind::OC ? "OC" : (set.mmaOnGpu ? "MMA (GPU)" : "MMA (CPU)"), gpu::deviceName());
    }
    if (set.stressConstraint) {
        // Is the limit attainable at all? The fully solid part is (nearly) the best case.
        const std::vector<double> solidPeak = gpu::solidPartPeakStress(prob, set);
        for (size_t i = 0; i < prob.cases.size(); ++i) {
            if (!prob.cases[i].enabled || prob.cases[i].weight == 0) continue;
            std::printf("  fully solid part, '%s': peak von Mises %.4g MPa%s\n", prob.cases[i].name.c_str(), solidPeak[i],
                        solidPeak[i] > set.stressLimit ? "   <-- above the limit: UNATTAINABLE, expect the constraint to be violated" : "");
        }
    }
    for (const std::string& w : supportWarnings(prob)) std::printf("WARNING: %s\n", w.c_str());
    const double t0 = now();
    gpu::Optimizer opt(prob, set, init);
    if (startModes && !startModes->empty()) opt.pipeline().setBucklingModes(std::move(*startModes));
    std::printf("Multigrid levels: %d\n", opt.pipeline().solver().numLevels());
    printMemory();
    if (set.stressConstraint)
        std::printf("Stress constraint: relaxed von Mises p-norm (P = %.3g, q = %.3g) <= %.4g MPa per load case%s\n", set.stressP, set.stressQ,
                    set.stressLimit, set.stressExcludeSolid ? ", keep-solid voxels excluded" : "");
    std::printf("%5s %14s %8s %8s %6s %6s %8s %8s%s\n", "iter", "obj [N mm]", "volume", "change", "p", "beta", "PCG its", "time [s]",
                set.stressConstraint ? "  peak vM [MPa]" : "");
    gpu::IterInfo info;
    bool more = true;
    size_t floatingTotal = 0, floatingIters = 0;
    while (more) {
        more = opt.step(info);
        if (info.floatingRemoved) { floatingTotal += info.floatingRemoved; ++floatingIters; }
        std::printf("%5d %14.6e %8.4f %8.4f %6.2f %6.1f %8d %8.3f", info.iter, info.objective, info.volume, info.change,
                    info.penal, info.beta, info.pcgIters, info.seconds);
        if (set.stressConstraint) std::printf("  %13.5g", info.stressMax);
        if (info.bucklingFactor > 0) std::printf("  buckling %.3g (%d steps)", info.bucklingFactor, info.bucklingSteps);
        std::printf("\n");
        std::fflush(stdout);
    }
    std::printf("Stopped: %s\n", info.stopReason.c_str());
    if (set.removeIslands)
        std::printf("Floating material: %zu voxels removed in %zu iterations%s\n", floatingTotal, floatingIters,
                    info.detachedFeatures ? "; WARNING: a feature is not connected to the rest of the part" : "");
    // Design variables for a later start (warm start, coarse-to-fine); outside voxels are marked -1.
    std::vector<float> design;
    {
        const std::vector<gpu::real> xd = opt.pipeline().design();
        design.resize(xd.size());
        for (size_t e = 0; e < xd.size(); ++e) design[e] = float(xd[e]);
        for (size_t e = 0; e < design.size(); ++e) if (prob.cls[e] == Outside) design[e] = -1.f;
    }
    if (stageDesign) { // a stage of a longer run: no final analysis
        *stageDesign = std::move(design);
        std::printf("Stage done: %d iterations in %.1f s\n", info.iter, now() - t0);
        return 0;
    }
    const gpu::EvalResult fin = opt.evaluateCurrent();
    const double total = now() - t0;
    const std::vector<gpu::real> rho = opt.pipeline().physicalDensity();
    double mnd = 0; size_t nIn = 0;
    for (size_t e = 0; e < rho.size(); ++e)
        if (prob.cls[e] != Outside) { mnd += 4.0 * rho[e] * (1.0 - rho[e]); ++nIn; }
    mnd /= double(nIn);
    std::printf("Final design: weighted compliance %.6e N mm, volume fraction %.4f, grayness (mean 4 rho (1-rho)) %.2f %%\n",
                fin.objective, fin.volume, 100 * mnd);
    if (set.minThickness > 0)
        std::printf("Minimum member thickness constraint: g = %.3e, limit %.2e (%s)\n", fin.lengthG, opt.lengthEpsilon(),
                    fin.lengthG <= 1.05 * opt.lengthEpsilon() ? "met" : "NOT met: parts of the design are thinner than the minimum");
    for (size_t i = 0; i < prob.cases.size(); ++i)
        std::printf("  load case '%s': compliance %.6e N mm, PCG %d its, true rel. residual %.1e\n", prob.cases[i].name.c_str(),
                    fin.compliance[i], fin.stats[i].iters, fin.stats[i].trueRelRes);
    std::printf("Total time %.1f s for %d iterations (%.3f s / iteration)\n", total, info.iter, total / info.iter);
    printMemory();
    if (set.formulation == Formulation::MinVolume && set.complianceLimit > 0) {
        double worst = 0;
        for (size_t i = 0; i < prob.cases.size(); ++i)
            if (prob.cases[i].enabled && prob.cases[i].weight != 0) worst = std::max(worst, fin.compliance[i]);
        std::printf("Compliance limit %s: largest load-case compliance %.6g N mm, limit %.6g N mm (%+.1f %%).\n",
                    worst > 1.02 * set.complianceLimit ? "NOT MET" : "met", worst, set.complianceLimit, 100 * (worst / set.complianceLimit - 1));
    }
    if (set.stressConstraint) {
        double peak = 0;
        for (double v : fin.stressMax) peak = std::max(peak, v);
        if (peak > 1.02 * set.stressLimit)
            std::printf("STRESS LIMIT NOT MET: peak relaxed von Mises in the constrained voxels is %.4g MPa, limit %.4g MPa (%+.1f %%).\n"
                        "  The limit may be unattainable for this load and volume fraction; raise one of them or reduce the load.\n",
                        peak, set.stressLimit, 100 * (peak / set.stressLimit - 1));
        else
            std::printf("Stress limit met: peak relaxed von Mises in the constrained voxels %.4g MPa, limit %.4g MPa.\n", peak, set.stressLimit);
    }

    // Post-optimization stress check, on the same physical density and SIMP exponent the optimizer ended with.
    const std::vector<gpu::real> filt = opt.pipeline().exportField();
    const std::vector<float> rhoF(rho.begin(), rho.end()), filtF(filt.begin(), filt.end());
    const gpu::Analysis analysis = gpu::analyzeDensity(prob, set, rhoF, opt.penal());
    printAnalysis(prob, analysis, minSF);
    if (report) { report->design = design; report->materialVolume = analysis.materialVolume; report->bucklingModes = opt.pipeline().bucklingModes(); }

    double finalSF = 0;
    nlohmann::json finalCases;
    nlohmann::json orientJs, printJs, bucklingJs;
    // Final part: the smooth surface that would be exported (clipped by the true CAD surface when
    // the geometry is known), analysed with partial-volume voxels, peak stress extrapolated to the
    // surface. These are the numbers to act on (docs/THEORY.md section 12).
    {
        const double te = now();
        std::vector<float> ramp;
        if (partMesh && !surfaceFn) ramp = insideRamp(*partMesh, g);
        const TriMesh mesh = surfaceFn ? surfaceFn(filtF) : exportSurface(prob, filtF, 0.5f, smoothIters, ramp.empty() ? nullptr : &ramp);
        if (!exportPath.empty()) {
            const std::filesystem::path parent = std::filesystem::path(exportPath).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            saveSTLBinary(exportPath, mesh);
        }
        const double tv = now();
        gpu::VerifyReport v = gpu::verifyExport(prob, set, mesh, analysis, minSF);
        if (std::getenv("TOPOPT_PROFILE")) std::fprintf(stderr, "[final] export written after %.1f s; verification %.1f s\n", tv - te, now() - tv);
        // Buckling (THEORY 17.28) before the print orientation: it caps what every orientation holds.
        gpu::PartBuckling pb;
        const bool haveBuckling = buckleSetup && !gNoBuckling;
        if (haveBuckling) {
            pb = printBuckling(*buckleSetup, mesh, prob);
            gpu::applyBucklingToPrint(v, prob, mesh, minSF, pb.minFactor);
        }
        std::printf("Final part (%s; partial-volume voxels at %.4g mm; %.1f s):\n",
                    surfaceFn ? "generated part, exact feature surfaces" : partMesh ? "smooth surface clipped by the CAD geometry" : "smooth surface", g.h, now() - te);
        std::printf("  surface: %zu triangles, %s, enclosed volume %.5g mm^3 (%+.2f %% vs the optimized field)", v.triangles, v.openEdges == 0 ? "watertight" : "NOT watertight",
                    v.meshVolume, v.massChangePct);
        if (prob.material.density > 0) std::printf(", mass %.4g g", v.meshVolume * prob.material.density / 1000.0);
        std::printf("\n");
        printPrinted(prob.material, v.printed);
        printJs = {{"solid_volume_mm3", v.printed.solid}, {"printed_volume_mm3", v.printed.printed}, {"print_wall_mm", prob.material.printWall},
                   {"print_infill", prob.material.printInfill}, {"core_volume_mm3", v.printed.core}};
        if (prob.material.density > 0) {
            printJs["solid_mass_g"] = v.printed.solid * prob.material.density / 1000.0;
            printJs["printed_mass_g"] = v.printed.printed * prob.material.density / 1000.0;
        }
        if (!exportPath.empty()) std::printf("  written to %s\n", exportPath.c_str());
        // Build orientation for FDM printing (THEORY 17.19) and, with a layer-aware material, the
        // safety factor per build direction (THEORY 12.7).
        BuildOrientation printDir;
        bool madePrintable = false;
        const double layerSF = reportOrientation(prob, set, mesh, v, minSF, &orientJs, &printDir, &madePrintable);
        if (!exportPath.empty()) {
            // Print-ready copies, rotated onto the build plate (THEORY 17.27).
            std::vector<std::string> names;
            for (const LoadCase& lc : prob.cases) names.push_back(lc.name);
            const FailurePrediction fe = gpu::predictFailure(prob, printDir, haveBuckling ? &pb : nullptr, buckleSetup);
            const FailurePrediction fs = gpu::predictFailure(prob, v.print.strongest, haveBuckling ? &pb : nullptr, buckleSetup);
            const PrintExport pe = writePrintFiles(exportPath, mesh, printDir, v.layer.empty() ? nullptr : &v.print.strongest, names, minSF, madePrintable, &fe, &fs);
            std::printf("  print-ready copies (plate side at z = 0, build direction +Z) and slicer notes:");
            for (const std::string& f : pe.files) std::printf(" %s", f.c_str());
            std::printf("\n");
        }
        // Peak surface stress away from supports and loads (THEORY 12.6) is what the safety factor uses;
        // the peak including them (a singularity of the rigid support / concentrated load) is shown too.
        std::printf("  %-20s %14s %10s %13s %9s   %-26s %13s   %-26s\n", "load case", "compl. [N mm]", "(vs field)", "peak vM [MPa]", "safety f.", "at x, y, z [mm]",
                    "incl. supp. *", "at x, y, z [mm]");
        for (size_t i = 0; i < prob.cases.size(); ++i) {
            if (!analysis.cases[i].enabled) continue;
            char sf[32];
            if (prob.material.yield > 0 && v.surfaceStressAway[i] > 0) std::snprintf(sf, sizeof(sf), "%.2f", prob.material.yield / v.surfaceStressAway[i]);
            else std::snprintf(sf, sizeof(sf), "n/a");
            std::printf("  %-20s %14.5e %+9.2f%% %13.4g %9s   (%6.2f, %6.2f, %6.2f)   %13.4g   (%6.2f, %6.2f, %6.2f)\n", prob.cases[i].name.c_str(), v.complianceMesh[i],
                        v.complianceChangePct[i], v.surfaceStressAway[i], sf, v.surfaceStressAwayAt[i][0], v.surfaceStressAwayAt[i][1], v.surfaceStressAwayAt[i][2],
                        v.surfaceStress[i], v.surfaceStressAt[i][0], v.surfaceStressAt[i][1], v.surfaceStressAt[i][2]);
        }
        bool anyLimit = false;
        for (const LoadCase& lc : prob.cases) anyLimit = anyLimit || (lc.enabled && !lc.dispLimits.empty());
        if (anyLimit) {
            std::printf("  Deflection limits (mean movement of the feature; free bodies relative to the reference feature):\n");
            std::printf("    %-44s %10s %12s %12s\n", "feature in load case", "limit [mm]", "field [mm]", "part [mm]");
            for (size_t i = 0; i < prob.cases.size(); ++i) {
                if (!analysis.cases[i].enabled) continue;
                for (size_t k = 0; k < prob.cases[i].dispLimits.size(); ++k) {
                    const double qf = k < analysis.cases[i].deflection.size() ? analysis.cases[i].deflection[k] : 0;
                    const double qm = k < v.meshAnalysis.cases[i].deflection.size() ? v.meshAnalysis.cases[i].deflection[k] : 0;
                    const double lim = prob.cases[i].dispLimits[k].limit;
                    std::printf("    %-44s %10.4g %12.4g %12.4g%s\n", prob.cases[i].dispLimits[k].name.c_str(), lim, qf, qm, qm > 1.02 * lim ? "   ABOVE THE LIMIT" : "");
                }
            }
        }
        std::printf("  Surface stress is read slightly low on curved features: about -11 %% / -7 %% / -3 %% for a hole 12 / 16 / 24 voxels across.\n");
        std::printf("  * The peak including the voxels next to supports and loads: a rigidly held or concentrated-load surface is a\n"
                    "    singularity of the model (it grows as voxels shrink), not a material stress; the safety factor leaves it out.\n"
                    "    A real bolt or pin there needs its own check (bearing, clamping).\n");
        finalSF = v.layer.empty() ? v.surfaceMinSafetyFactorAway : layerSF;
        if (prob.material.yield > 0) {
            char how[160] = "";
            if (!v.layer.empty())
                std::snprintf(how, sizeof how, " printed %s, layer-aware (along the layers only, as in the table: %.2f)",
                              orientJs.value("suggested_orientation", std::string()).c_str(), v.surfaceMinSafetyFactorAway);
            if (finalSF < minSF)
                std::printf("  WARNING: lowest safety factor of the final part%s is %.2f, below %.2f (yield %.4g MPa).\n", how, finalSF, minSF, prob.material.yield);
            else
                std::printf("  Lowest safety factor of the final part%s %.2f (limit %.2f).\n", how, finalSF, minSF);
        }
        // The part's limit: the lower of breaking (printed as suggested) and buckling (THEORY 17.30).
        if (haveBuckling) {
            bucklingJs = {{"factor", pb.minFactor}, {"voxel_mm", pb.voxel}, {"governing_case", pb.governingCase >= 0 ? prob.cases[size_t(pb.governingCase)].name : ""},
                          {"strength_safety_factor", finalSF}};
            if (report) { report->strengthSF = finalSF; report->bucklingSF = pb.minFactor; }
            if (pb.minFactor > 0 && (finalSF <= 0 || pb.minFactor < finalSF)) finalSF = pb.minFactor;
        }
        {
            const FailurePrediction fp = gpu::predictFailure(prob, printDir, haveBuckling ? &pb : nullptr, buckleSetup);
            std::printf("%s", describeFailure(fp, "  ").c_str());
            if (prob.material.yield > 0 && fp.limit() > 0 && fp.limit() < minSF)
                std::printf("  THIS IS BELOW THE REQUIRED SAFETY FACTOR %.2f.%s\n", minSF,
                            fp.buckles() ? " Thicken the squeezed members: a larger minimum thickness or more material." : "");
        }
        if (report) {
            report->finalSF = finalSF;
            if (!haveBuckling) report->strengthSF = finalSF;
        }
        for (size_t i = 0; i < prob.cases.size(); ++i)
            if (analysis.cases[i].enabled)
                finalCases.push_back({{"name", prob.cases[i].name}, {"compliance_Nmm", v.complianceMesh[i]}, {"peak_von_mises_MPa", v.surfaceStressAway[i]},
                                      {"peak_at_supports_and_loads_MPa", v.surfaceStress[i]}});
    }

    if (!outDir.empty()) {
        std::filesystem::create_directories(outDir);
        saveDensity(outDir + "/density.bin", g, rhoF);
        saveDensity(outDir + "/design.bin", g, design);
        ResultFields rf;
        rf.grid = g; rf.penal = opt.penal(); rf.beta = opt.beta(); rf.physical = rhoF; rf.filtered = filtF;
        saveResult(outDir + "/result.bin", rf);
        std::ofstream csv(outDir + "/history.csv");
        csv << "iter,objective_Nmm,volume,change,penal,beta,pcg_iters,seconds\n";
        for (const auto& h : opt.history())
            csv << h.iter << ',' << h.objective << ',' << h.volume << ',' << h.change << ',' << h.penal << ',' << h.beta << ','
                << h.pcgIters << ',' << h.seconds << '\n';
        nlohmann::json js;
        js["iterations"] = info.iter;
        js["stop_reason"] = info.stopReason;
        js["objective_Nmm"] = fin.objective;
        js["volume_fraction"] = fin.volume;
        js["grayness"] = mnd;
        if (set.minThickness > 0) js["length_scale_g"] = fin.lengthG;
        if (!finalCases.is_null()) {
            js["final_part"] = {{"min_safety_factor", finalSF}, {"load_cases", finalCases}};
            if (!orientJs.is_null()) for (auto it = orientJs.begin(); it != orientJs.end(); ++it) js["final_part"][it.key()] = it.value();
            if (!printJs.is_null()) for (auto it = printJs.begin(); it != printJs.end(); ++it) js["final_part"][it.key()] = it.value();
            if (!bucklingJs.is_null()) js["final_part"]["buckling"] = bucklingJs;
        }
        js["compliance_Nmm"] = fin.compliance;
        js["seconds"] = total;
        js["gpu_buffer_bytes_peak"] = gpu::deviceBytesPeak();
        js["material_volume_mm3"] = analysis.materialVolume;
        js["mass_g"] = analysis.massGrams;
        js["min_safety_factor"] = analysis.minSafetyFactor;
        for (const auto& c : analysis.cases)
            js["load_cases"].push_back({{"name", c.name}, {"enabled", c.enabled}, {"compliance_Nmm", c.compliance}, {"max_von_mises_MPa", c.maxVonMises},
                                        {"p999_von_mises_MPa", c.p999VonMises}, {"safety_factor", c.safetyFactor}, {"max_displacement_mm", c.maxDisp}});
        std::ofstream(outDir + "/summary.json") << js.dump(2) << '\n';
        std::printf("Wrote %s/{density.bin, design.bin, result.bin, history.csv, summary.json}\n", outDir.c_str());
    }
    return 0;
}

int runSolve(int nx, int ny, int nz, double rtol) {
    // Uniform solid cantilever, PLA-like, 1 mm voxels: one cold-start solve.
    Problem p = bench::cantilever(nx, ny, nz, 1.0, Material{"PLA", 3500.0, 0.36, 50.0}, -1.0);
    const Grid& g = p.grid;
    std::printf("Single solve: %d x %d x %d = %zu elements, %zu dofs, device %s\n", nx, ny, nz, g.numElems(), g.numDofs(), gpu::deviceName());
    gpu::SolverParams sp; sp.rtol = rtol; sp.maxIter = 1000;
    double t0 = now();
    gpu::GpuSolver solver(g, p.material.nu, sp);
    gpu::fill(g.numElems(), gpu::real(p.material.E * g.h), solver.modulusH());
    solver.setDirichlet(p.cases[0].fixed);
    solver.setup();
    gpu::sync();
    std::printf("Levels %d, setup (incl. coarse factorization) %.3f s\n", solver.numLevels(), now() - t0);
    std::vector<double> f(g.numDofs(), 0.0), u;
    for (const auto& [dof, val] : p.cases[0].load) f[dof] += val;
    const gpu::SolveStats st = solver.solve(f, u);
    std::printf("PCG: %d iterations, rel. residual %.2e (true %.2e), %.3f s (%.1f ms / iteration)\n", st.iters, st.relRes,
                st.trueRelRes, st.seconds, 1000 * st.seconds / std::max(1, st.iters));
    printMemory();
    return st.converged ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> args(argv + 1, argv + argc);
        auto option = [&](const char* name, const char* def) -> std::string {
            for (size_t i = 0; i + 1 < args.size(); ++i)
                if (args[i] == name) return args[i + 1];
            return def;
        };
        auto hasFlag = [&](const char* name) {
            for (const auto& a : args) if (a == name) return true;
            return false;
        };
        gNoBuckling = hasFlag("--no-buckling");
        // --stress-limit switches the stress constraint on (and MMA, which it needs).
        auto applyStress = [&](OptSettings& o) {
            const double lim = std::stod(option("--stress-limit", "0"));
            if (lim > 0) { o.stressConstraint = true; o.stressLimit = lim; o.optimizer = OptimizerKind::MMA; }
            for (const auto& a : args) if (a == "--mma-cpu") o.mmaOnGpu = false;
            for (const auto& a : args) if (a == "--min-volume") { o.formulation = Formulation::MinVolume; o.optimizer = OptimizerKind::MMA; }
            for (const auto& a : args) if (a == "--partial-volume") o.partialVolume = true;
            const std::string ps = option("--penal-start", ""), mv = option("--move", ""), mi = option("--max-iter", "");
            if (!mi.empty()) o.maxIter = std::stoi(mi);
            if (!ps.empty()) o.penalStart = std::stod(ps);
            if (!mv.empty()) o.move = std::stod(mv);
            // Speed experiments (docs/SPEEDUP_OPTIONS.md)
            const std::string bme = option("--beta-min-every", ""), stl = option("--stage-tol", ""), srt = option("--solver-rtol", "");
            if (!bme.empty()) o.betaMinEvery = std::stoi(bme);
            if (!stl.empty()) o.stageTol = std::stod(stl);
            if (!srt.empty()) o.solverRtol = std::stod(srt);
            const std::string tob = option("--tol-objective", "");
            if (!tob.empty()) o.tolObjective = std::stod(tob);
            const std::string sre = option("--solver-rtol-early", "");
            if (!sre.empty()) o.solverRtolEarly = std::stod(sre);
            const std::string lbs = option("--length-beta-start", "");
            if (!lbs.empty()) o.lengthBetaStart = std::stod(lbs);
            const double cl = std::stod(option("--compliance-limit", "0"));
            if (cl > 0) o.complianceLimit = cl;
        };
        auto flag = [&](const char* name) {
            for (const auto& a : args) if (a == name) return true;
            return false;
        };
        if (args.empty() || args[0] == "--help" || args[0] == "help") {
            std::printf(
                "Topology Optimizer command line (units: mm, N, MPa, g). Manual: docs/LLM_MANUAL.md\n"
                "\n"
                "Generate a part from features (the main workflow):\n"
                "  topopt_cli generate <setup.generate.json> [options]   optimize, report, optionally export\n"
                "      --export <part.stl>      write the final part (smoothed, exact feature surfaces) and check it\n"
                "      --out <dir>              write density.bin, design.bin, result.bin, history.csv, summary.json\n"
                "      --h <mm>                 voxel size override (a minimum thickness refines it to <= min/3)\n"
                "      --upsample <n>           export detail 1-3 (surface built at voxel/n)\n"
                "      --smooth <n>             smoothing passes of the export (default from the setup, 10)\n"
                "      --min-sf <x>             warn when the final part's safety factor is below x (default 2)\n"
                "      --max-iter <n>           iteration limit\n"
                "      --no-coarse-to-fine | --coarse-to-fine   turn the coarse first stage off / force it on\n"
                "      --warm-start <design.bin> [--warm-beta b]  start from an earlier run's design\n"
                "      --stress-limit <MPa> --min-volume --compliance-limit <N mm>  goal overrides (see the manual)\n"
                "  topopt_cli generate --example <file>    write the example bracket setup\n"
                "  topopt_cli generate --quad <file> [--motors n] [--wheelbase mm]   write the multirotor frame template\n"
                "\n"
                "Check an exported part:\n"
                "  topopt_cli check <setup.generate.json> <part.stl> <result.bin>   re-analyse it (stresses, safety factor)\n"
                "  topopt_cli thickness <part.stl> [--min 2] [--setup setup.generate.json]   wall thickness like a slicer\n"
                "\n"
                "Optimize an existing part (CAD geometry + face selections, made in the app):\n"
                "  topopt_cli run-setup <file.topopt.json> [--out dir] [--export part.stl] [--h mm] [--partial-volume]\n"
                "  topopt_cli voxelize <part.stl|.step> --h <mm> [--out dir]\n"
                "  topopt_cli run <project.json> [--out dir]          box-based project (older format)\n"
                "\n"
                "Other:\n"
                "  topopt_cli info                         GPU and material library\n"
                "  topopt_cli isosurface <density.bin> [--iso 0.5] [--smooth n] [--out part.stl]\n"
                "  topopt_cli bench <cantilever|mbb|lbracket> [nx ny nz] [--volfrac v] [--rmin mm] [--max-iter n] [--out dir]\n"
                "  topopt_cli solve <nx> <ny> <nz> [--rtol r]   one finite-element solve (timing)\n");
            return args.empty() ? 1 : 0;
        }
        // Commands that use the GPU first check that it can run this build's kernels.
        const bool cpuOnly = args[0] == "thickness" || args[0] == "voxelize" || args[0] == "isosurface" ||
                             (args[0] == "generate" && (flag("--example") || flag("--quad")));
        if (!cpuOnly) {
            const std::string gp = gpu::gpuProblem();
            if (!gp.empty()) { std::fprintf(stderr, "error: %s\n", gp.c_str()); return 2; }
        }
        if (args[0] == "info" || args[0] == "materials") {
            std::printf("Device: %s\n", gpu::deviceName());
            printMemory();
            std::printf("Material library (E [MPa], nu, yield [MPa]; layer-aware prints also: across the layers, interlayer shear [MPa]):\n");
            for (const auto& m : materialLibrary()) {
                std::printf("  %-26s %9.0f  %.2f  %6.0f", m.name.c_str(), m.E, m.nu, m.yield);
                if (m.layerAware()) std::printf("  %6.0f  %6.1f", m.yieldZ, m.interlayerShear());
                std::printf("\n");
            }
            return 0;
        }
        if (args[0] == "run" && args.size() >= 2) {
            OptSettings set;
            const Problem p = loadProject(args[1], set);
            applyStress(set);
            return runOptimization(p, set, option("--out", ""), option("--export", ""), std::stod(option("--min-sf", "2")), std::stoi(option("--smooth", "10")));
        }
        if (args[0] == "bench" && args.size() >= 2) {
            int nx = 60, ny = 4, nz = 20;
            if (args.size() >= 5 && args[2][0] != '-') { nx = std::stoi(args[2]); ny = std::stoi(args[3]); nz = std::stoi(args[4]); }
            Problem p = args[1] == "mbb" ? bench::mbb(nx, ny, nz) : args[1] == "lbracket" ? bench::lBracket(nx, ny, int(0.4 * nx), 60.0) : bench::cantilever(nx, ny, nz);
            const double volfrac = std::stod(option("--volfrac", "0.3")), rmin = std::stod(option("--rmin", "1.5"));
            OptSettings set;
            if (flag("--top3d")) set = bench::top3dSettings(volfrac, rmin);
            set.volfrac = volfrac;
            set.rmin = rmin;
            const std::string optName = option("--optimizer", "");
            if (optName == "mma") set.optimizer = OptimizerKind::MMA;
            else if (optName == "oc") set.optimizer = OptimizerKind::OC;
            set.maxIter = std::stoi(option("--max-iter", std::to_string(set.maxIter).c_str()));
            applyStress(set);
            return runOptimization(p, set, option("--out", ""), option("--export", ""), std::stod(option("--min-sf", "2")), std::stoi(option("--smooth", "10")));
        }
        if (args[0] == "run-setup" && args.size() >= 2) {
            Setup s = loadSetup(args[1]);
            const std::string hArg = option("--h", "");
            if (!hArg.empty()) s.voxelSize = std::stod(hArg);
            const TriMesh mesh = loadSetupGeometry(s);
            for (const std::string& m : rematchFaces(s, mesh)) std::printf("NOTE: %s\n", m.c_str());
            VoxelizeOptions vo;
            vo.h = s.voxelSize;
            const VoxelizeResult vox = voxelize(mesh, vo);
            const FaceVoxelMap map(mesh, vox);
            BuildReport rep;
            applyStress(s.settings);
            const Problem p = buildProblem(mesh, vox, map, s, &rep);
            std::printf("%s: %zu triangles, %u faces; %zu part voxels of %.4g mm\n", s.geometryPath.c_str(), mesh.tris.size(), mesh.numFaces, vox.inside, vo.h);
            for (const auto& w : rep.warnings) std::printf("warning: %s\n", w.c_str());
            return runOptimization(p, s.settings, option("--out", ""), option("--export", ""), std::stod(option("--min-sf", "2")), std::stoi(option("--smooth", "10")), &mesh);
        }
        if (args[0] == "check" && args.size() >= 4) {
            // topopt_cli check <setup.generate.json> <part.stl> <result.bin>: re-analyse an exported part
            // against its setup (final-part check, THEORY 12 and 12.6) without optimizing again.
            GenerateSetup gs = loadGenerate(args[1]);
            // --material <library name>: check the part as made of another material (e.g. the
            // layer-aware PLA entry), without editing the setup.
            const std::string matName = option("--material", "");
            if (!matName.empty()) {
                bool found = false;
                for (const Material& m : materialLibrary()) if (m.name == matName) { gs.material = m; found = true; }
                if (!found) throw std::runtime_error("check: no material '" + matName + "' in the library (topopt_cli materials)");
            }
            const GenerateModel gm = buildGenerated(gs);
            const OptSettings es = effectiveSettings(gs, gm);
            const ResultFields rf = loadResult(args[3]);
            const Grid& g = gm.problem.grid;
            if (rf.grid.nx != g.nx || rf.grid.ny != g.ny || rf.grid.nz != g.nz || std::abs(rf.grid.h - g.h) > 1e-9 * g.h)
                throw std::runtime_error("check: the result file's grid does not match the setup's voxel grid");
            const TriMesh mesh = loadMesh(args[2]);
            const double t0 = now();
            const gpu::Analysis an = gpu::analyzeDensity(gm.problem, es, rf.physical, rf.penal);
            const std::string minArg = option("--min-sf", "");
            const double minSF = !minArg.empty() ? std::stod(minArg) : es.safetyFactor > 0 ? es.safetyFactor : 2.0;
            gpu::VerifyReport v = gpu::verifyExport(gm.problem, es, mesh, an, minSF);
            std::printf("%s: %zu triangles, %s, %.5g mm^3", args[2].c_str(), v.triangles, v.openEdges == 0 ? "watertight" : "NOT watertight", v.meshVolume);
            if (gs.material.density > 0) std::printf(", %.4g g of %s", v.meshVolume * gs.material.density / 1000.0, gs.material.name.c_str());
            std::printf(" (%.1f s)\n", now() - t0);
            printPrinted(gs.material, v.printed);
            std::printf("  %-24s %14s %13s %9s   %-26s %13s   %s\n", "load case", "compl. [N mm]", "peak vM [MPa]", "safety f.", "at x, y, z [mm]", "incl. supp.",
                        "at x, y, z [mm]");
            for (size_t i = 0; i < gm.problem.cases.size(); ++i) {
                if (!an.cases[i].enabled) continue;
                std::printf("  %-24s %14.5e %13.4g %9.3g   (%6.2f, %6.2f, %6.2f)   %13.4g   (%6.2f, %6.2f, %6.2f)\n", gm.problem.cases[i].name.c_str(), v.complianceMesh[i],
                            v.surfaceStressAway[i], gs.material.yield > 0 ? gs.material.yield / v.surfaceStressAway[i] : 0.0, v.surfaceStressAwayAt[i][0],
                            v.surfaceStressAwayAt[i][1], v.surfaceStressAwayAt[i][2], v.surfaceStress[i], v.surfaceStressAt[i][0], v.surfaceStressAt[i][1],
                            v.surfaceStressAt[i][2]);
            }
            for (size_t i = 0; i < gm.problem.cases.size(); ++i)
                if (an.cases[i].enabled)
                    std::printf("  %-24s outside keep-solid voxels (older measure): %.4g MPa at (%.2f, %.2f, %.2f)\n", gm.problem.cases[i].name.c_str(),
                                v.surfaceStressFree[i], v.surfaceStressFreeAt[i][0], v.surfaceStressFreeAt[i][1], v.surfaceStressFreeAt[i][2]);
            if (gs.material.yield > 0)
                std::printf("  Lowest safety factor %.3g (away from supports and loads; %.3g including them), yield %.4g MPa%s\n", v.surfaceMinSafetyFactorAway,
                            v.surfaceMinSafetyFactor, gs.material.yield, v.layer.empty() ? "" : " along the layers");
            gpu::PartBuckling pb;
            const bool haveBuckling = !hasFlag("--no-buckling");
            if (haveBuckling) {
                pb = printBuckling(gs, mesh, gm.problem);
                gpu::applyBucklingToPrint(v, gm.problem, mesh, minSF, pb.minFactor);
            }
            BuildOrientation printed;
            const double sf = reportOrientation(gm.problem, es, mesh, v, minSF, nullptr, &printed);
            if (!v.layer.empty())
                std::printf("  Layer-aware safety factor in the suggested orientation %.3g (yield %.4g MPa along, %.4g across the layers, %.4g interlayer shear)\n", sf,
                            gs.material.yield, gs.material.yieldZ, gs.material.interlayerShear());
            std::printf("%s", describeFailure(gpu::predictFailure(gm.problem, printed, haveBuckling ? &pb : nullptr, &gs), "  ").c_str());
            return 0;
        }
        if (args[0] == "buckling" && args.size() >= 3) {
            // topopt_cli buckling <setup.generate.json> <part.stl> [--min-sf S]: buckling check of an
            // exported part alone (THEORY 17.28); needs no result file.
            const GenerateSetup gs = loadGenerate(args[1]);
            const TriMesh mesh = loadMesh(args[2]);
            const GenerateModel gm = buildGenerated(gs);
            const std::string minArg = option("--min-sf", "");
            const double minSF = !minArg.empty() ? std::stod(minArg) : gs.settings.safetyFactor > 0 ? gs.settings.safetyFactor : 2.0;
            const gpu::PartBuckling pb = printBuckling(gs, mesh, gm.problem);
            BuildOrientation none;
            none.strengthSF = 0;
            std::printf("%s", describeFailure(gpu::predictFailure(gm.problem, none, &pb, &gs), "  ").c_str());
            if (pb.minFactor > 0 && pb.minFactor < minSF) std::printf("  The buckling factor is below the required safety factor %.2f.\n", minSF);
            return 0;
        }
        if (args[0] == "thickness" && args.size() >= 2) {
            // topopt_cli thickness <part.stl> [--min 2] [--setup part.generate.json]: wall thickness
            // (THEORY 17.14). With --setup, walls through a feature's own body are listed apart.
            const TriMesh mesh = loadMesh(args[1]);
            const double lim = std::stod(option("--min", "2"));
            const std::string setupPath = option("--setup", "");
            GenerateSetup gs;
            if (!setupPath.empty()) gs = loadGenerate(setupPath);
            const double t0 = now();
            const std::vector<double> th = wallThickness(mesh);
            auto exempt = [&](size_t, const double* a, const double* b) {
                if (setupPath.empty()) return false;
                const double mid[3] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
                for (const Feature& f : gs.features) if (featureSolidSdf(f, mid) < 0) return true;
                return false;
            };
            const ThicknessReport r = summarizeThickness(mesh, th, lim, exempt);
            std::printf("%s: %zu triangles, wall thickness measured in %.1f s\n", args[1].c_str(), mesh.tris.size(), now() - t0);
            std::printf("  thinnest wall %.3f mm at (%.2f, %.2f, %.2f)\n", r.minimum, r.worstAt[0], r.worstAt[1], r.worstAt[2]);
            std::printf("  surface thinner than %.3g mm: %.4g of %.6g mm^2 (%.3f %%), %zu triangles\n", lim, r.areaBelow, r.areaTotal,
                        r.areaTotal > 0 ? 100 * r.areaBelow / r.areaTotal : 0.0, r.trianglesBelow);
            if (!setupPath.empty()) std::printf("  feature walls thinner than %.3g mm (not counted above): %.4g mm^2\n", lim, r.exemptAreaBelow);
            {
                // Area-weighted distribution of the counted triangles' thickness.
                const double edges[9] = {0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 1e300};
                double bin[9] = {0}, tot = 0;
                for (size_t t = 0; t < mesh.tris.size(); ++t) {
                    const auto& p0 = mesh.verts[mesh.tris[t][0]], &p1 = mesh.verts[mesh.tris[t][1]], &p2 = mesh.verts[mesh.tris[t][2]];
                    const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}, e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
                    const double cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
                    const double area = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
                    int b = 0;
                    while (b < 8 && !(th[t] < edges[b])) ++b;
                    bin[b] += area; tot += area;
                }
                std::printf("  share of the surface by thickness: <0.01 %.1f%%  <0.05 %.1f%%  <0.1 %.1f%%  <0.25 %.1f%%  <0.5 %.1f%%  <1 %.1f%%  <1.5 %.1f%%  <2 %.1f%%  >=2 %.1f%%\n",
                            100 * bin[0] / tot, 100 * bin[1] / tot, 100 * bin[2] / tot, 100 * bin[3] / tot, 100 * bin[4] / tot, 100 * bin[5] / tot,
                            100 * bin[6] / tot, 100 * bin[7] / tot, 100 * bin[8] / tot);
            }
            return r.areaBelow > 0 ? 1 : 0;
        }
        if (args[0] == "generate" && args.size() >= 2) {
            // Generate a part from features (docs/GENERATE_PLAN.md). "generate --example <file>" writes the example project.
            if (args[1] == "--example") {
                const std::string f = args.size() >= 3 ? args[2] : "example.generate.json";
                saveGenerate(f, exampleBracket());
                std::printf("Wrote %s\n", f.c_str());
                return 0;
            }
            // "generate --quad <file> [--motors n] [--wheelbase mm]" writes the multirotor frame template.
            if (args[1] == "--quad") {
                const std::string f = args.size() >= 3 ? args[2] : "quad.generate.json";
                QuadTemplate t;
                t.motors = std::stoi(option("--motors", "4"));
                t.wheelbase = std::stod(option("--wheelbase", "250"));
                saveGenerate(f, quadFrameTemplate(t));
                std::printf("Wrote %s (%d motors, %.4g mm wheelbase)\n", f.c_str(), t.motors, t.wheelbase);
                return 0;
            }
            GenerateSetup gs = loadGenerate(args[1]);
            if (gs.settings.minThickness > 0 && effectiveVoxelSize(gs) < gs.voxelSize - 1e-12)
                std::printf("Minimum member thickness %.3g mm: voxels refined from %.4g to %.4g mm\n", gs.settings.minThickness, gs.voxelSize, effectiveVoxelSize(gs));
            const std::string hArg = option("--h", "");
            if (!hArg.empty()) gs.voxelSize = std::stod(hArg);
            applyStress(gs.settings);
            for (const Issue& i : checkGenerate(gs))
                std::printf("%s: %s%s%s\n", i.level == Issue::Error ? "ERROR" : i.level == Issue::Warning ? "WARNING" : "NOTE", i.title.c_str(),
                            i.detail.empty() ? "" : ". ", i.detail.c_str());
            if (hasErrors(checkGenerate(gs))) return 2;
            const GenerateModel gm = buildGenerated(gs);
            for (const std::string& w : gm.warnings) std::printf("WARNING: %s\n", w.c_str());
            {
                const std::vector<Issue> share = checkFeaturesShare(gs, gm);
                for (const Issue& i : share)
                    std::printf("%s: %s. %s\n", i.level == Issue::Error ? "ERROR" : "WARNING", i.title.c_str(), i.fixes.empty() ? "" : i.fixes[0].c_str());
                if (hasErrors(share)) return 2;
            }
            for (size_t c = 0; c < gm.freeBody.size(); ++c)
                if (gm.freeBody[c].free) std::printf("NOTE: %s\n", describeFreeBody(gs, gm, c).c_str());
            size_t nd = 0, ns = 0;
            for (uint8_t c : gm.problem.cls) { nd += c == Design; ns += c == Solid; }
            std::printf("Generate: %zu features, %zu keep-outs; envelope voxels: %zu design + %zu feature voxels of %.4g mm\n", gs.features.size(), gs.keepOuts.size(), nd, ns,
                        effectiveVoxelSize(gs));
            const int up = std::stoi(option("--upsample", std::to_string(gs.exportUpsample).c_str()));
            const int sm = std::stoi(option("--smooth", std::to_string(gs.smoothIters).c_str()));
            const SurfaceFn fn = [&gs, &gm, up, sm](const std::vector<float>& filt) {
                SurfaceReport sr;
                const double ts0 = now();
                TriMesh t = generatedSurface(gs, gm.problem.grid, filt, 0.5f, up, sm, &sr);
                const double ts1 = now();
                if (sr.piecesDropped || sr.extraPieces)
                    std::printf("Export: dropped %zu sub-voxel piece(s) not attached to the part (%.3g mm^3)%s\n", sr.piecesDropped, sr.volumeDropped,
                                sr.extraPieces ? "; WARNING: the part has more than one sizeable piece" : "");
                // Wall thickness of the export (THEORY 17.14), feature walls set apart.
                const double lim = gs.settings.minThickness > 0 ? gs.settings.minThickness : 2.0;
                const std::vector<double> th = wallThickness(t);
                const ThicknessReport tr = summarizeThickness(t, th, lim, [&gs](size_t, const double* a, const double* b) {
                    const double mid[3] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
                    for (const Feature& f : gs.features) if (featureSolidSdf(f, mid) < 0) return true;
                    return false;
                });
                const double step = effectiveVoxelSize(gs) / std::max(1, up);
                const ThicknessReport tr2 = summarizeThickness(t, th, lim - step, [&gs](size_t, const double* a, const double* b) {
                    const double mid[3] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
                    for (const Feature& f : gs.features) if (featureSolidSdf(f, mid) < 0) return true;
                    return false;
                });
                std::printf("Wall thickness of the export: %.3f %% of the generated surface under %.3g mm, %.3f %% under %.3g mm (one export step less);"
                            " feature walls under %.3g mm: %.4g mm^2\n",
                            tr.areaTotal > 0 ? 100 * tr.areaBelow / tr.areaTotal : 0.0, lim, tr2.areaTotal > 0 ? 100 * tr2.areaBelow / tr2.areaTotal : 0.0,
                            lim - step, lim, tr.exemptAreaBelow);
                if (std::getenv("TOPOPT_PROFILE")) std::fprintf(stderr, "[final] surface %.1f s, wall thickness %.1f s\n", ts1 - ts0, now() - ts1);
                return t;
            };
            OptSettings es = effectiveSettings(gs, gm);
            if (hasFlag("--no-buckling")) es.bucklingFactor = 0;
            if (!option("--vol-start", "").empty()) es.volStart = std::stod(option("--vol-start", "0")); // 0 = no volume continuation
            if (!option("--length-eps-ref", "").empty()) es.lengthEpsRefVolume = std::stod(option("--length-eps-ref", "0")); // 0 = unscaled
            if (gs.massBudget > 0 && es.formulation == Formulation::MinCompliance)
                std::printf("Mass budget %.4g g of %s = volume fraction %.4f of the envelope\n", gs.massBudget, gs.material.name.c_str(), es.volfrac);
            // Lightest part with a required safety factor, stiffness goal: search the volume fraction.
            // Each run is a normal generated run (fast defaults); its final part's safety factor away
            // from supports and loads (THEORY 12.6) decides. The safety factor rises smoothly with the
            // volume (3D bracket: roughly as volume^0.6), so the next guess comes from that power law,
            // or from log-log interpolation once the target is bracketed. The lightest passing run wins.
            if (es.safetyFactor > 0 && es.formulation == Formulation::MinCompliance && gs.material.yield > 0) {
                const double S = es.safetyFactor;
                const OptSettings base = es;
                const double minFrac = featuresShare(gm.problem); // fill-weighted, as the optimizer counts it
                std::vector<SearchTrial> trials;
                double v = std::clamp(base.volfrac, minFrac * 1.5 + 0.005, 0.6);
                double bestV = -1;
                std::printf("Lightest part with safety factor >= %.3g (stiffness goal): searching the volume fraction, start %.4f\n", S, v);
                for (int k = 0; k < 7; ++k) {
                    OptSettings ek = base;
                    ek.volfrac = v;
                    std::unique_ptr<FieldInitialDensity> ini;
                    if (ek.coarseToFine && !flag("--no-coarse-to-fine")) {
                        CoarseStage cs;
                        if (prepareCoarseStage(gs, gm, ek, cs, 8, kCoarseToFineMinVoxels)) {
                            std::printf("\n== Search run %d: volume fraction %.4f (coarse stage on %.4g mm voxels)\n", k + 1, v, cs.voxel);
                            std::vector<float> xc;
                            runOptimization(cs.model.problem, cs.settings, "", "", 2.0, sm, nullptr, nullptr, nullptr, &xc);
                            ini = std::make_unique<FieldInitialDensity>(cs.model.problem.grid, std::move(xc));
                        }
                    }
                    if (!ini) std::printf("\n== Search run %d: volume fraction %.4f\n", k + 1, v);
                    RunReport rep;
                    runOptimization(gm.problem, ek, option("--out", ""), option("--export", ""), S, sm, nullptr, fn, ini.get(), nullptr, &rep, &gs);
                    trials.push_back({v, rep.finalSF});
                    std::printf("== Search run %d: volume fraction %.4f (%.2f %% of the free space) -> final-part safety factor %.3g (required %.3g)\n", k + 1, v,
                                100 * freeSpaceFraction(v, minFrac), rep.finalSF, S);
                    if (rep.finalSF >= 0.98 * S && (bestV < 0 || v < bestV)) bestV = v;
                    const double next = nextSearchVolume(trials, S, minFrac * 1.2 + 0.002, 0.6);
                    if (next < 0) break;
                    v = next;
                }
                std::printf("\nVolume search (required safety factor %.3g):\n", S);
                for (size_t k = 0; k < trials.size(); ++k)
                    std::printf("  run %zu: volume fraction %.4f (%.2f %% of the free space) -> safety factor %.3g%s\n", k + 1, trials[k].volfrac,
                                100 * freeSpaceFraction(trials[k].volfrac, minFrac), trials[k].sf, trials[k].sf >= 0.98 * S ? "  (passes)" : "");
                if (bestV < 0) {
                    std::printf("No run reached the required safety factor.\n");
                    return 1;
                }
                if (std::abs(trials.back().volfrac - bestV) > 1e-12) {
                    // The files on disk belong to the last run; redo the lightest passing one (deterministic).
                    std::printf("Rerunning the lightest passing volume fraction %.4f for the output files\n", bestV);
                    OptSettings ek = base;
                    ek.volfrac = bestV;
                    std::unique_ptr<FieldInitialDensity> ini;
                    CoarseStage cs;
                    if (ek.coarseToFine && !flag("--no-coarse-to-fine") && prepareCoarseStage(gs, gm, ek, cs, 8, kCoarseToFineMinVoxels)) {
                        std::vector<float> xc;
                        runOptimization(cs.model.problem, cs.settings, "", "", 2.0, sm, nullptr, nullptr, nullptr, &xc);
                        ini = std::make_unique<FieldInitialDensity>(cs.model.problem.grid, std::move(xc));
                    }
                    RunReport rep;
                    runOptimization(gm.problem, ek, option("--out", ""), option("--export", ""), S, sm, nullptr, fn, ini.get(), nullptr, &rep, &gs);
                }
                std::printf("Lightest part with safety factor >= %.3g: volume fraction %.4f (%.2f %% of the free space; features take %.2f %% of the envelope)\n", S, bestV,
                            100 * freeSpaceFraction(bestV, minFrac), 100 * minFrac);
                return 0;
            }
            // Starting design (docs/SPEEDUP_OPTIONS.md): --warm-start <design.bin> from an earlier run, or
            // --coarse-to-fine: the penalty ramp and the first projection steps on coarser voxels.
            std::unique_ptr<FieldInitialDensity> init;
            const std::string ws = option("--warm-start", "");
            if (!ws.empty()) {
                Grid wg;
                std::vector<float> wx = loadDensity(ws, wg);
                init = std::make_unique<FieldInitialDensity>(wg, std::move(wx));
                es.penalStart = es.penalEnd;
                es.betaStart = std::stod(option("--warm-beta", "4"));
                es.volStart = 0;
                std::printf("Warm start from %s (%d x %d x %d voxels of %.4g mm): p = %.3g, beta from %.3g\n", ws.c_str(), wg.nx, wg.ny, wg.nz, wg.h,
                            es.penalEnd, es.betaStart);
            } else if (flag("--coarse-to-fine") || (es.coarseToFine && !flag("--no-coarse-to-fine"))) {
                // On by default for large parts; --coarse-to-fine forces it, --no-coarse-to-fine turns it off.
                CoarseStage cs;
                if (prepareCoarseStage(gs, gm, es, cs, std::stod(option("--c2f-beta", "8")), flag("--coarse-to-fine") ? 0 : kCoarseToFineMinVoxels)) {
                    std::printf("Coarse-to-fine: stage 1 on %.4g mm voxels up to beta = %.3g\n", cs.voxel, cs.betaSwitch);
                    std::vector<float> xc;
                    runOptimization(cs.model.problem, cs.settings, "", "", 2.0, sm, nullptr, nullptr, nullptr, &xc);
                    init = std::make_unique<FieldInitialDensity>(cs.model.problem.grid, std::move(xc));
                    std::printf("Coarse-to-fine: stage 2 on %.4g mm voxels from beta = %.3g\n", effectiveVoxelSize(gs), cs.betaSwitch);
                }
            }
            // Required safety factor (lightest part that is strong enough): the optimizer's stress is
            // measured at voxel centres, the final part's at its smooth surface. If the final part
            // misses the target, run again with the limit scaled by the measured ratio, from the
            // design just found (at most two corrections).
            const double sfTarget = es.safetyFactor > 0 && es.stressConstraint ? es.safetyFactor : 0.0;
            const double minSF = sfTarget > 0 ? sfTarget : std::stod(option("--min-sf", "2"));
            RunReport rep;
            int rc = runOptimization(gm.problem, es, option("--out", ""), option("--export", ""), minSF, sm, nullptr, fn, init.get(), nullptr, &rep, &gs);
            // Strength and buckling corrected each on its own (THEORY 17.33), up to three more runs.
            for (int pass = 1; sfTarget > 0 && rc == 0 && pass <= 3; ++pass) {
                const LimitCorrection lc = correctLimits(sfTarget, rep.strengthSF, rep.bucklingSF, es.bucklingFactor > 0);
                if (lc.done) break;
                std::printf("\nFinal part: strength %.3g, buckling %.3g, required %.3g: run %d with the stress limit %.4g -> %.4g MPa",
                            rep.strengthSF, rep.bucklingSF, sfTarget, pass + 1, es.stressLimit, es.stressLimit * lc.stressScale);
                if (es.bucklingFactor > 0) std::printf(", buckling target %.3g -> %.3g", es.bucklingFactor, es.bucklingFactor * lc.bucklingScale);
                std::printf(", from this design\n");
                es.stressLimit *= lc.stressScale;
                es.bucklingFactor *= lc.bucklingScale;
                es.penalStart = es.penalEnd;
                es.betaStart = 8;
                es.volStart = 0;
                FieldInitialDensity prev(gm.problem.grid, rep.design);
                RunReport next;
                rc = runOptimization(gm.problem, es, option("--out", ""), option("--export", ""), minSF, sm, nullptr, fn, &prev, nullptr, &next, &gs,
                                     &rep.bucklingModes);
                rep = std::move(next);
            }
            if (sfTarget > 0 && rep.finalSF > 0)
                std::printf("Required safety factor %.3g: final part %.3g (%s)\n", sfTarget, rep.finalSF, rep.finalSF >= 0.98 * sfTarget ? "met" : "NOT met");
            return rc;
        }
        if (args[0] == "isosurface" && args.size() >= 2) {
            // topopt_cli isosurface <density.bin> [--iso 0.5] [--smooth n] [--out file.stl]
            Grid g;
            const std::vector<float> rho = loadDensity(args[1], g);
            const double t0 = now();
            TriMesh m = extractIsosurface(g, rho, float(std::stod(option("--iso", "0.5"))));
            const double t1 = now();
            taubinSmooth(m, std::stoi(option("--smooth", "10")));
            const double t2 = now();
            std::printf("%d x %d x %d voxels: %zu triangles, %zu vertices, open edges %zu, volume %.6g mm^3\n", g.nx, g.ny, g.nz, m.tris.size(), m.verts.size(), m.countOpenEdges(), m.signedVolume());
            std::printf("extraction %.3f s, smoothing %.3f s\n", t1 - t0, t2 - t1);
            const std::string out = option("--out", "");
            if (!out.empty()) { saveSTLBinary(out, m); std::printf("Wrote %s\n", out.c_str()); }
            return 0;
        }
        if (args[0] == "voxelize" && args.size() >= 2) {
            const double t0 = now();
            const TriMesh mesh = loadMesh(args[1]);
            const double tLoad = now() - t0;
            double lo[3], hi[3];
            mesh.bounds(lo, hi);
            std::printf("%s: %zu triangles, %zu vertices", args[1].c_str(), mesh.tris.size(), mesh.verts.size());
            if (mesh.numFaces) std::printf(", %u B-rep faces", mesh.numFaces);
            std::printf(" (loaded in %.3f s)\n", tLoad);
            std::printf("Size %.4f x %.4f x %.4f mm, volume %.6g mm^3, area %.6g mm^2, open edges %zu\n", hi[0] - lo[0], hi[1] - lo[1],
                        hi[2] - lo[2], mesh.signedVolume(), mesh.area(), mesh.countOpenEdges());
            VoxelizeOptions vo;
            vo.h = std::stod(option("--h", "1.0"));
            const double t1 = now();
            const VoxelizeResult r = voxelize(mesh, vo);
            std::printf("Voxel size %.4g mm: grid %d x %d x %d (multiples of %d) = %zu voxels, %zu inside (%.3f s)\n", vo.h, r.grid.nx,
                        r.grid.ny, r.grid.nz, 1 << r.padPower, r.grid.numElems(), r.inside, now() - t1);
            std::printf("Voxel volume %.6g mm^3 (%+.3f %% vs mesh), %zu voxels decided by majority vote\n", r.voxelVolume,
                        100 * (r.voxelVolume - r.meshVolume) / r.meshVolume, r.disagreements);
            std::printf("Estimated GPU buffers for 1 load case: %.0f MB\n", estimateGpuBytes(r.grid, 1, &r.cls) / 1048576.0);
            const std::string out = option("--out", "");
            if (!out.empty()) {
                std::filesystem::create_directories(out);
                std::vector<float> rho(r.cls.size());
                for (size_t e = 0; e < rho.size(); ++e) rho[e] = r.cls[e] != Outside ? 1.0f : 0.0f;
                saveDensity(out + "/voxels.bin", r.grid, rho);
                std::printf("Wrote %s/voxels.bin\n", out.c_str());
            }
            return 0;
        }
        if (args[0] == "solve" && args.size() >= 4)
            return runSolve(std::stoi(args[1]), std::stoi(args[2]), std::stoi(args[3]), std::stod(option("--rtol", "1e-5")));
        std::fprintf(stderr, "unknown command; try --help\n");
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
