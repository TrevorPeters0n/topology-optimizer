// Desktop app (milestones 3-5): import STL/STEP, click faces, assign supports,
// forces and keep-solid / keep-void regions per load case, choose the voxel
// size with voxel-count and VRAM estimates, run the optimizer with live preview,
// inspect stresses / displacements / safety factors, export a verified STL.
//
//   topopt_app [--open <geometry>] [--project <file.topopt.json>] [--voxel <h mm>]
//              [--view iso|x|y|z] [--cam <yaw deg> <pitch deg>] [--select-near x y z] [--click px py] [--ctrl-click px py] [--run]
//              [--result-view density|stress|disp|sf] [--export <out.stl>]
//              [--save-project <file.topopt.json>] [--size <w> <h>]
//              [--screenshot <out.ppm>] [--shot-iter <n>]
//              [--select-feature n] [--select-keepout n] [--active-case n] [--focus-step n] [--hide-ui]
// --screenshot renders, writes the image and exits; with --run it waits until
// <n> iterations are done (or the run has finished). --click / --ctrl-click
// feed framebuffer pixel positions through the same picking code as the mouse.
// Used to check the app without a person in front of it.
#include "core/diagnose.h"
#include "core/generate.h"
#include "core/warm_start.h"
#include "core/orientation.h"
#include "core/print_export.h"
#include "core/wall_thickness.h"
#include <functional>
#include "core/isosurface.h"
#include "core/mesh.h"
#include "core/mesh_query.h"
#include "core/project_io.h"
#include "core/setup.h"
#include "core/voxelize.h"
#include "gfx.h"
#ifdef TOPOPT_APP_GPU
#include "gpu/analysis.h"
#include "gpu/buckling.h"
#include "gpu/optimizer.h"
#include "gpu/device.h"
#endif

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <future>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commdlg.h>
#endif

using namespace topopt;

namespace {

// ---------------------------------------------------------------- look
ImFont* gBold = nullptr;   // semibold UI font (titles); nullptr = default font
// Scripting (--focus-step N, documentation screenshots): only the step panel whose title starts
// with "N." is open (0 = the "Ready to run?" checklist); -1 = normal behaviour.
int gFocusStep = -1;
bool gScrollToExport = false; // scripting: scroll the Optimize panel to the export section
float gScale = 1.0f;       // monitor content scale (DPI)

namespace col {
const ImVec4 text(0.90f, 0.92f, 0.95f, 1), muted(0.62f, 0.67f, 0.74f, 1), accent(0.36f, 0.62f, 0.98f, 1);
const ImVec4 ok(0.38f, 0.82f, 0.52f, 1), warn(0.98f, 0.72f, 0.24f, 1), err(0.96f, 0.38f, 0.36f, 1), tip(0.45f, 0.70f, 1.00f, 1);
}
ImU32 u32(const ImVec4& c, float a = 1.0f) { return ImGui::GetColorU32(ImVec4(c.x, c.y, c.z, c.w * a)); }
float S(float px) { return px * gScale; }

double nowSeconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------- optimizer thread

struct IterRow { int iter; double objective, volume, change, penal, beta, seconds; int pcg; double stress; double maxCaseCompliance = 0; };

// Per-load-case numbers shown in the results table (copied out of gpu::Analysis so the UI
// code does not depend on the GPU headers).
struct CaseRow { std::string name; bool enabled = false; double compliance = 0, maxVM = 0, p999 = 0, maxDisp = 0, sf = 0; bool converged = true;
                 std::vector<double> defl; std::vector<std::string> deflName; std::vector<double> deflLimit; };
// surface: peak away from supports and loads (THEORY 12.6), sf based on it; atSupports: the peak
// including the voxels next to supports and loads (a singularity of the model).
struct VerifyRow { std::string name; double compliancePct = 0, stressPct = 0, p999Pct = 0, surface = 0, sf = 0, atSupports = 0; std::vector<double> defl; };

// Runs GPU work (optimization, stress analysis, export + verification) on its own thread;
// the UI thread only reads the fields guarded by `mu` and sets the atomic flags.
struct Runner {
    std::thread th;
    std::mutex mu;
    std::atomic<bool> active{false}, pause{false}, stop{false};
    // guarded by mu
    std::vector<IterRow> hist;
    std::vector<float> rho;                 // density for the live preview
    bool rhoDirty = false, finished = false;
    std::string error, stopReason, phase, note;
    double gpuMB = 0;
    int previewEvery = 5;
    Problem prob;
    OptSettings set;
    std::shared_ptr<CoarseStage> coarse;    // coarse-to-fine: run this stage first (THEORY 17.20)
    std::shared_ptr<GenerateSetup> searchSetup; // set: search the volume fraction for set.safetyFactor
    double penal = 3.0, beta = 0.0;
    std::vector<float> rhoPhys, rhoFilt;    // final fields
    TriMesh partMesh;                       // original geometry (empty if unknown)
    std::vector<float> partRamp;            // insideRamp(partMesh) on the problem grid
    int analysisVersion = 0, verifyVersion = 0;
    // analysis results
    std::vector<CaseRow> cases;
    std::vector<std::vector<float>> vonMises, dispMag;
    double materialVolume = 0, massGrams = 0, minSF = 0;
    // export / verification results
    std::string exportedPath;
    size_t exportTriangles = 0, exportOpenEdges = 0;
    double exportVolume = 0, exportMassPct = 0, exportMinSF = 0;
    PrintedVolume exportPrinted;
    double exportMinSFAlong = 0;  // layer-aware material: the safety factor along the layers only (exportMinSF is per orientation)
    std::vector<BuildOrientation> orientations; // print orientations, best first (THEORY 17.19)
    size_t orientSuggested = 0;   // index into orientations
    bool orientFixed = false;     // the design was made printable for that direction
    // Any-angle print orientations (THEORY 17.27) and where the build plate is for each:
    // 0 easiest, 1 strongest. plate: four corners of the plate under the part [mm].
    BuildOrientation printDir[2];
    bool printLayer = false;      // layer-aware material: the two differ in strength
    std::array<std::array<double, 3>, 4> plate[2]{};
    std::vector<std::string> printFiles;  // print-ready STLs and notes written with the last export
    // Buckling of a generated part (THEORY 17.28): factor 0 = none / not checked. exportMinSF is the
    // lower of strength (strengthSF) and buckling.
    double buckleFactor = 0, strengthSF = 0;
    bool buckleChecked = false;
    std::array<double, 3> buckleAt{0, 0, 0};
    std::shared_ptr<GenerateSetup> buckleSetup;
    FailurePrediction failure[2];         // printed easiest / strongest (THEORY 17.30)
    std::vector<VerifyRow> verifyRows;
    std::vector<std::vector<float>> finalVonMises, finalDispMag; // fields of the final-part model, for the views
#ifdef TOPOPT_APP_GPU
    gpu::Analysis analysis;
#endif

    ~Runner() { stop = true; if (th.joinable()) th.join(); }

    // The original geometry, so the final surface can follow the true CAD surface. Call before start*.
    // Generated parts: the exported surface comes from the features' exact shapes (generate.h).
    // Empty: the usual isosurface, clipped by the part mesh when known.
    using SurfaceFn = std::function<TriMesh(const std::vector<float>& filtered, int smooth)>;
    SurfaceFn surfaceFn;
    void setSurface(SurfaceFn fn, std::shared_ptr<GenerateSetup> setup = nullptr) {
        if (th.joinable()) { stop = true; th.join(); }
        std::lock_guard<std::mutex> lk(mu);
        surfaceFn = std::move(fn);
        buckleSetup = std::move(setup);
    }

    void setPartMesh(const TriMesh& m) {
        if (th.joinable()) { stop = true; th.join(); }
        std::lock_guard<std::mutex> lk(mu);
        partMesh = m;
        partRamp.clear();
    }

    template <class Fn> void launch(Fn&& body) {
        if (th.joinable()) { stop = true; th.join(); }
        stop = false; pause = false; active = true;
        th = std::thread([this, body = std::forward<Fn>(body)]() mutable {
            try {
                body();
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(mu);
                error = e.what();
                finished = true;
            }
            { std::lock_guard<std::mutex> lk(mu); phase.clear(); }
            active = false;
        });
    }

    void startOptimize(Problem p, OptSettings o, int every, std::shared_ptr<CoarseStage> c = nullptr, std::shared_ptr<GenerateSetup> search = nullptr) {
        {
            std::lock_guard<std::mutex> lk(mu);
            hist.clear(); rho.clear(); rhoDirty = false; finished = false; error.clear(); stopReason.clear(); note.clear();
            previewEvery = std::max(1, every);
            prob = std::move(p); set = o; coarse = std::move(c); searchSetup = std::move(search);
            phase = coarse ? "Optimizing (coarse voxels)" : "Optimizing";
        }
        launch([this] { optimize(); });
    }

    // Stress analysis of fields loaded from a result file.
    void startAnalyze(Problem p, OptSettings o, std::vector<float> phys, std::vector<float> filt, double pen, double bet) {
        {
            std::lock_guard<std::mutex> lk(mu);
            hist.clear(); finished = false; error.clear();
            prob = std::move(p); set = o; penal = pen; beta = bet;
            rhoPhys = phys; rhoFilt = std::move(filt); rho = std::move(phys); rhoDirty = true;
            stopReason = "loaded from the result file";
            phase = "Analysing stresses";
        }
        launch([this] {
            analyze();
            { std::lock_guard<std::mutex> lk(mu); phase = "Analysing the final part"; }
            exportAndVerify("", 10);
            std::lock_guard<std::mutex> lk(mu);
            finished = true;
        });
    }

    void startExport(std::string path, int smooth) {
        { std::lock_guard<std::mutex> lk(mu); error.clear(); phase = "Exporting and verifying"; }
        launch([this, path, smooth] { exportAndVerify(path, smooth); });
    }

#ifdef TOPOPT_APP_GPU
    void optimize() {
        Problem p; OptSettings o; std::shared_ptr<CoarseStage> cs; std::shared_ptr<GenerateSetup> gsu;
        { std::lock_guard<std::mutex> lk(mu); p = prob; o = set; cs = coarse; gsu = searchSetup; }
        if (gsu && o.safetyFactor > 0 && o.formulation == Formulation::MinCompliance) search(p, o, *gsu);
        else optimizeOnce(p, o, cs);
        std::lock_guard<std::mutex> lk(mu);
        finished = true;
    }

    // Lightest part with a required safety factor, stiffness goal: the volume fraction is searched,
    // each run judged by its final part's safety factor (same method as topopt_cli generate).
    void search(const Problem& p, const OptSettings& base, const GenerateSetup& gs) {
        const double S = base.safetyFactor;
        const double minFrac = featuresShare(p); // fill-weighted, as the optimizer counts it
        GenerateModel fineModel;
        fineModel.problem = p;
        std::vector<SearchTrial> trials;
        double v = std::clamp(base.volfrac, minFrac * 1.5 + 0.005, 0.6), bestV = -1;
        auto runAt = [&](double vol) {
            OptSettings o = base;
            o.volfrac = vol;
            std::shared_ptr<CoarseStage> cs;
            if (o.coarseToFine) {
                cs = std::make_shared<CoarseStage>();
                if (!prepareCoarseStage(gs, fineModel, o, *cs, 8, kCoarseToFineMinVoxels)) cs.reset();
            }
            { std::lock_guard<std::mutex> lk(mu); hist.clear(); set = o; }
            optimizeOnce(p, o, cs);
            std::lock_guard<std::mutex> lk(mu);
            return exportMinSF;
        };
        for (int k = 0; k < 7 && !stop; ++k) {
            {
                std::lock_guard<std::mutex> lk(mu);
                char b[200];
                if (gs.volfracOfFreeSpace) std::snprintf(b, sizeof(b), "Search run %d: %.1f %% of the free space\n", k + 1, 100 * freeSpaceFraction(v, minFrac));
                else std::snprintf(b, sizeof(b), "Search run %d: volume fraction %.4f\n", k + 1, v);
                note += b;
            }
            const double sf = runAt(v);
            trials.push_back({v, sf});
            { std::lock_guard<std::mutex> lk(mu); char b[160]; std::snprintf(b, sizeof(b), "  -> final-part safety factor %.3g (required %.3g)\n", sf, S); note += b; }
            if (sf >= 0.98 * S && (bestV < 0 || v < bestV)) bestV = v;
            const double next = nextSearchVolume(trials, S, minFrac * 1.2 + 0.002, 0.6);
            if (next < 0) break;
            v = next;
        }
        if (stop) return;
        if (bestV < 0) { std::lock_guard<std::mutex> lk(mu); note += "No run reached the required safety factor.\n"; return; }
        if (std::abs(trials.back().volfrac - bestV) > 1e-12) runAt(bestV); // show the lightest passing part
        std::lock_guard<std::mutex> lk(mu);
        char b[160];
        if (gs.volfracOfFreeSpace) std::snprintf(b, sizeof(b), "Lightest part with safety factor >= %.3g: %.1f %% of the free space.\n", S, 100 * freeSpaceFraction(bestV, minFrac));
        else std::snprintf(b, sizeof(b), "Lightest part with safety factor >= %.3g: volume fraction %.4f.\n", S, bestV);
        note += b;
    }

    void optimizeOnce(Problem p, OptSettings o, std::shared_ptr<CoarseStage> cs) {
        std::vector<float> phys, filt;
        double pen = 3, bet = 0;
        std::string reason;
        if (o.stressConstraint) {
            // Is the limit attainable at all? The fully solid part is (nearly) the best case.
            { std::lock_guard<std::mutex> lk(mu); phase = "Checking the stress limit"; }
            const std::vector<double> peak = gpu::solidPartPeakStress(p, o);
            std::string msg;
            for (size_t i = 0; i < peak.size(); ++i)
                if (peak[i] > o.stressLimit) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "'%s': the fully solid part already peaks at %.3g MPa, above the %.3g MPa limit. The limit cannot be met; the run will get as close as it can.\n", p.cases[i].name.c_str(), peak[i], o.stressLimit);
                    msg += buf;
                }
            std::lock_guard<std::mutex> lk(mu);
            note = msg;
            phase = "Optimizing";
        }
        // Coarse-to-fine: the first stage on coarser voxels; its design starts the fine stage.
        std::unique_ptr<FieldInitialDensity> init;
        int iterOffset = 0;
        if (cs && !stop) {
            const Problem& pc = cs->model.problem;
            gpu::Optimizer opt(pc, cs->settings);
            gpu::IterInfo info;
            bool more = true;
            while (more && !stop) {
                while (pause && !stop) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                if (stop) break;
                more = opt.step(info);
                const bool preview = !more || info.iter % previewEvery == 0;
                std::vector<float> d;
                if (preview) { // shown on the fine grid
                    const std::vector<gpu::real> dc = opt.pipeline().physicalDensity();
                    d = resampleField(pc.grid, std::vector<float>(dc.begin(), dc.end()), p.grid);
                }
                std::lock_guard<std::mutex> lk(mu);
                { double mc = 0; for (double c : info.compliance) mc = std::max(mc, c); hist.push_back(IterRow{info.iter, info.objective, info.volume, info.change, info.penal, info.beta, info.seconds, info.pcgIters, info.stressMax, mc}); }
                if (preview) { rho = std::move(d); rhoDirty = true; }
            }
            iterOffset = info.iter;
            const std::vector<gpu::real> xd = opt.pipeline().design();
            std::vector<float> x(xd.size());
            for (size_t e = 0; e < xd.size(); ++e) x[e] = pc.cls[e] == Outside ? -1.f : float(xd[e]);
            init = std::make_unique<FieldInitialDensity>(pc.grid, std::move(x));
            std::lock_guard<std::mutex> lk(mu);
            phase = "Optimizing";
        }
        // Required safety factor: if the final part misses it, run again with the stress limit
        // scaled by the measured ratio, from the design just found (at most two corrections).
        std::vector<std::vector<gpu::BucklingMode>> modes; // handed from one pass to the next
        for (int pass = 0;; ++pass) {
            std::vector<float> design;
            int iterEnd = iterOffset;
            {
                gpu::Optimizer opt(p, o, init.get()); // scoped: its GPU buffers are released before the analysis allocates
                if (!modes.empty()) opt.pipeline().setBucklingModes(std::move(modes));
                { std::lock_guard<std::mutex> lk(mu); gpuMB = gpu::deviceBytesAllocated() / 1048576.0; }
                gpu::IterInfo info;
                bool more = true;
                while (more && !stop) {
                    while (pause && !stop) std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    if (stop) break;
                    more = opt.step(info);
                    const bool preview = !more || info.iter % previewEvery == 0;
                    std::vector<gpu::real> d;
                    if (preview) d = opt.pipeline().physicalDensity();
                    std::lock_guard<std::mutex> lk(mu);
                    { double mc = 0; for (double c : info.compliance) mc = std::max(mc, c); hist.push_back(IterRow{iterOffset + info.iter, info.objective, info.volume, info.change, info.penal, info.beta, info.seconds, info.pcgIters, info.stressMax, mc}); }
                    if (preview) { rho.assign(d.begin(), d.end()); rhoDirty = true; }
                }
                opt.evaluateCurrent(); // refresh filtered / physical density of the final design
                const std::vector<gpu::real> d = opt.pipeline().physicalDensity(), f = opt.pipeline().exportField(), xd = opt.pipeline().design();
                phys.assign(d.begin(), d.end());
                filt.assign(f.begin(), f.end());
                design.resize(xd.size());
                for (size_t e = 0; e < xd.size(); ++e) design[e] = p.cls[e] == Outside ? -1.f : float(xd[e]);
                pen = opt.penal(); bet = opt.beta();
                modes = opt.pipeline().bucklingModes();
                reason = more ? "stopped by user" : info.stopReason;
                iterEnd = iterOffset + info.iter;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                rho = phys; rhoDirty = true;
                rhoPhys = phys; rhoFilt = filt; penal = pen; beta = bet;
                set = o;
                stopReason = reason;
                phase = "Analysing stresses";
            }
            analyze();
            { std::lock_guard<std::mutex> lk(mu); phase = "Analysing the final part"; }
            exportAndVerify("", 10);
            double s = 0, b = 0;
            { std::lock_guard<std::mutex> lk(mu); s = strengthSF; b = buckleChecked ? buckleFactor : 0.0; }
            // Strength and buckling corrected each on its own (THEORY 17.33), up to three more runs.
            if (stop || pass >= 3 || !(o.safetyFactor > 0 && o.stressConstraint)) break;
            const LimitCorrection lc = correctLimits(o.safetyFactor, s, b, o.bucklingFactor > 0);
            if (lc.done) break;
            const double oldLimit = o.stressLimit, oldBuckle = o.bucklingFactor;
            o.stressLimit *= lc.stressScale;
            o.bucklingFactor *= lc.bucklingScale;
            o.penalStart = o.penalEnd;
            o.betaStart = 8;
            o.volStart = 0;
            init = std::make_unique<FieldInitialDensity>(p.grid, std::move(design));
            iterOffset = iterEnd;
            std::lock_guard<std::mutex> lk(mu);
            char buf[256];
            std::snprintf(buf, sizeof(buf), "Final part: strength %.2f, buckling %.2f, required %.2f. Running again: stress limit %.3g -> %.3g MPa, buckling target %.3g -> %.3g.\n",
                          s, b, o.safetyFactor, oldLimit, o.stressLimit, oldBuckle, o.bucklingFactor);
            note += buf;
            phase = "Optimizing (safety-factor correction)";
        }
    }

    void analyze() {
        Problem p; OptSettings o; std::vector<float> phys; double pen;
        { std::lock_guard<std::mutex> lk(mu); p = prob; o = set; phys = rhoPhys; pen = penal; }
        gpu::Analysis a = gpu::analyzeDensity(p, o, phys, pen);
        std::lock_guard<std::mutex> lk(mu);
        cases.clear();
        for (size_t i = 0; i < a.cases.size(); ++i) {
            const auto& c = a.cases[i];
            CaseRow row{c.name, c.enabled, c.compliance, c.maxVonMises, c.p999VonMises, c.maxDisp, c.safetyFactor, c.converged};
            row.defl = c.deflection;
            for (const DispLimit& d : p.cases[i].dispLimits) { row.deflName.push_back(d.name); row.deflLimit.push_back(d.limit); }
            cases.push_back(row);
        }
        vonMises = a.vonMises; dispMag = a.dispMag;
        materialVolume = a.materialVolume; massGrams = a.massGrams; minSF = a.minSafetyFactor;
        analysis = std::move(a);
        ++analysisVersion;
    }

    // Builds the final surface (clipped by the CAD geometry when known), writes it if a path is
    // given, and analyses the final part with partial-volume voxels.
    void exportAndVerify(const std::string& path, int smooth) {
        Problem p; OptSettings o; std::vector<float> filt, ramp; gpu::Analysis a; TriMesh pm; SurfaceFn sf; std::shared_ptr<GenerateSetup> bs;
        { std::lock_guard<std::mutex> lk(mu); p = prob; o = set; filt = rhoFilt; a = analysis; ramp = partRamp; pm = partMesh; sf = surfaceFn; bs = buckleSetup; }
        if (ramp.size() != p.grid.numElems()) ramp.clear();
        if (!sf && ramp.empty() && !pm.tris.empty()) ramp = insideRamp(pm, p.grid);
        const TriMesh mesh = sf ? sf(filt, smooth) : exportSurface(p, filt, 0.5f, smooth, ramp.empty() ? nullptr : &ramp);
        if (!path.empty()) {
            // Exports go to their folder (e.g. Exports/), created on demand.
            const std::filesystem::path parent = std::filesystem::path(path).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            saveSTLBinary(path, mesh);
        }
        gpu::VerifyReport v = gpu::verifyExport(p, o, mesh, a);
        // Buckling (THEORY 17.28), generated parts only (the setup is needed for the finer voxels),
        // before the print orientation: it caps what every orientation holds (THEORY 17.30).
        gpu::PartBuckling pb;
        if (bs && !stop) {
            { std::lock_guard<std::mutex> lk(mu); phase = "Checking buckling"; }
            try {
                pb = gpu::bucklingOfGeneratedPart(*bs, mesh);
                gpu::applyBucklingToPrint(v, p, mesh, o.safetyFactor > 0 ? o.safetyFactor : 2.0, pb.minFactor);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(mu);
                note += std::string("Buckling check failed: ") + e.what() + "\n";
            }
        }
        std::vector<BuildOrientation> orient = rankBuildOrientations(mesh);
        // Any angle (THEORY 17.27): easiest that is strong enough, and strongest.
        BuildOrientation pd[2] = {v.print.easiest, v.print.strongest};
        {
            const size_t fx = buildOrientationIndex(orient, o.overhangDir);
            if (fx < orient.size()) {
                const BuildOrientation iso = pd[0];
                pd[0] = orient[fx];
                if (const gpu::LayerStrength* l = gpu::layerStrengthFor(v.layer, pd[0].dir)) {
                    pd[0].strengthSF = l->minSafetyFactor;
                    pd[0].strengthCase = l->governingCase;
                    if (l->governingCase >= 0) {
                        pd[0].strengthMode = l->mode[size_t(l->governingCase)];
                        for (int k = 0; k < 3; ++k) pd[0].strengthAt[k] = l->at[size_t(l->governingCase)][k];
                    }
                } else { // isotropic: the same strength every way
                    pd[0].strengthSF = iso.strengthSF; pd[0].strengthCase = iso.strengthCase;
                    for (int k = 0; k < 3; ++k) pd[0].strengthAt[k] = iso.strengthAt[k];
                }
            }
        }
        const FailurePrediction fail[2] = {gpu::predictFailure(p, pd[0], bs && pb.voxel > 0 ? &pb : nullptr, bs.get()),
                                           gpu::predictFailure(p, pd[1], bs && pb.voxel > 0 ? &pb : nullptr, bs.get())};
        // The build plate under the part for each: the part's outline across the build direction,
        // at its lowest point, 10 % larger.
        std::array<std::array<double, 3>, 4> pl[2];
        for (int q = 0; q < 2; ++q) {
            const double* d = pd[q].dir;
            double t1[3] = {d[1], -d[0], 0};
            if (std::abs(d[2]) > 0.9) { t1[0] = 0; t1[1] = d[2]; t1[2] = -d[1]; }
            const double l1 = std::sqrt(t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]);
            for (double& x : t1) x /= (l1 > 0 ? l1 : 1);
            const double t2[3] = {d[1] * t1[2] - d[2] * t1[1], d[2] * t1[0] - d[0] * t1[2], d[0] * t1[1] - d[1] * t1[0]};
            double h0 = 1e300, a0 = 1e300, a1 = -1e300, b0 = 1e300, b1 = -1e300;
            for (const auto& vv : mesh.verts) {
                h0 = std::min(h0, vv[0] * d[0] + vv[1] * d[1] + vv[2] * d[2]);
                const double a = vv[0] * t1[0] + vv[1] * t1[1] + vv[2] * t1[2], b = vv[0] * t2[0] + vv[1] * t2[1] + vv[2] * t2[2];
                a0 = std::min(a0, a); a1 = std::max(a1, a); b0 = std::min(b0, b); b1 = std::max(b1, b);
            }
            const double ea = 0.1 * (a1 - a0) + 2, eb = 0.1 * (b1 - b0) + 2;
            const double ca[4] = {a0 - ea, a1 + ea, a1 + ea, a0 - ea}, cb[4] = {b0 - eb, b0 - eb, b1 + eb, b1 + eb};
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < 3; ++i) pl[q][c][i] = h0 * d[i] + ca[c] * t1[i] + cb[c] * t2[i];
        }
        std::vector<std::string> pfiles;
        if (!path.empty() && !mesh.tris.empty()) {
            std::vector<std::string> names;
            for (const LoadCase& lc : p.cases) names.push_back(lc.name);
            const double req = o.safetyFactor > 0 ? o.safetyFactor : 2.0;
            try {
                pfiles = writePrintFiles(path, mesh, pd[0], v.layer.empty() ? nullptr : &pd[1], names, req, buildOrientationIndex(orient, o.overhangDir) < orient.size(),
                                         &fail[0], &fail[1]).files;
            } catch (const std::exception&) {}
        }
        // Layer-aware material (THEORY 12.7): safety factor per build direction, and the suggestion
        // weighs it (the first with the least support reaching the required safety factor, else the
        // strongest); a design made printable for one direction is printed that way.
        for (auto& b : orient)
            if (const gpu::LayerStrength* l = gpu::layerStrengthFor(v.layer, b.dir)) {
                b.strengthSF = l->minSafetyFactor;
                if (l->governingCase >= 0) b.strengthMode = l->mode[l->governingCase];
            }
        size_t sug = suggestBuildOrientation(orient, o.safetyFactor > 0 ? o.safetyFactor : 2.0);
        const size_t fixedIdx = buildOrientationIndex(orient, o.overhangDir);
        if (fixedIdx < orient.size()) sug = fixedIdx;
        const double strength = v.layer.empty() ? v.surfaceMinSafetyFactorAway : pd[0].strengthSF;
        std::lock_guard<std::mutex> lk(mu);
        failure[0] = fail[0]; failure[1] = fail[1];
        buckleChecked = bs != nullptr && pb.voxel > 0;
        buckleFactor = pb.minFactor;
        buckleAt = pb.governingCase >= 0 ? pb.fine.cases[size_t(pb.governingCase)].at : std::array<double, 3>{0, 0, 0};
        strengthSF = strength;
        partRamp = ramp;
        if (!path.empty()) exportedPath = path;
        exportTriangles = v.triangles; exportOpenEdges = v.openEdges; exportVolume = v.meshVolume; exportMassPct = v.massChangePct;
        exportPrinted = v.printed;
        exportMinSFAlong = v.surfaceMinSafetyFactorAway;
        exportMinSF = buckleFactor > 0 && (strength <= 0 || buckleFactor < strength) ? buckleFactor : strength;
        printDir[0] = pd[0]; printDir[1] = pd[1];
        printLayer = !v.layer.empty();
        plate[0] = pl[0]; plate[1] = pl[1];
        if (!path.empty()) printFiles = pfiles;
        orientations = orient;
        orientSuggested = orient.empty() ? 0 : sug;
        orientFixed = fixedIdx < orient.size();
        verifyRows.clear();
        for (size_t i = 0; i < p.cases.size(); ++i)
            if (a.cases[i].enabled)
                verifyRows.push_back(VerifyRow{p.cases[i].name, v.complianceChangePct[i], v.stressChangePct[i], v.stressP999ChangePct[i], v.surfaceStressAway[i],
                                               p.material.yield > 0 && v.surfaceStressAway[i] > 0 ? p.material.yield / v.surfaceStressAway[i] : 0.0, v.surfaceStress[i],
                                               v.meshAnalysis.cases[i].deflection});
        finalVonMises = v.meshAnalysis.vonMises;
        finalDispMag = v.meshAnalysis.dispMag;
        ++verifyVersion;
    }
#else
    void optimize() { throw std::runtime_error("This build has no GPU solver (CUDA was not found when it was built)."); }
    void analyze() { throw std::runtime_error("This build has no GPU solver (CUDA was not found when it was built)."); }
    void exportAndVerify(const std::string&, int) { throw std::runtime_error("This build has no GPU solver (CUDA was not found when it was built)."); }
#endif
};

// ---------------------------------------------------------------- application state

struct App {
    // geometry
    TriMesh mesh;
    bool haveMesh = false;
    std::string path, status;
    double lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1}, diag = 1;
    double meshVolume = 0, meshArea = 0;
    size_t openEdges = 0;
    bool isStep = false;
    double faceAngle = 30.0;
    std::vector<FaceInfo> faces;
    // setup
    std::vector<uint32_t> selection;
    std::vector<LoadCaseDef> cases{LoadCaseDef{}};
    int activeCase = 0;
    std::vector<SetupItem> items;
    Material material = materialLibrary()[0];
    int materialIndex = 0;
    // assignment inputs
    bool fix[3] = {true, true, true};
    int forceMode = 0;                  // 0 vector, 1 push along -normal, 2 pull along +normal
    double forceVec[3] = {0, 0, -100};
    double forceMag = 100;
    double pressure = 0.1;              // [MPa] for "Add pressure"
    bool alsoKeepSolid = true;
    double keepDepth = 2.0;
    // voxels
    double voxelSize = 1.0;
    bool haveVoxels = false;
    VoxelizeResult vox;
    double voxelizeSeconds = 0;
    // optimization
    OptSettings opt;
    int previewEvery = 5;
    float isoLevel = 0.5f;
    std::unique_ptr<Runner> runner{new Runner};
    std::vector<IterRow> hist;          // UI copy
    std::vector<float> rho;             // latest preview density
    Grid resultGrid;
    std::vector<uint8_t> resultCls;
    bool haveResult = false, runFinished = false;
    std::string runMessage, runError;
    std::string gpuIssue; // start-up GPU check (gpu::gpuProblem); non-empty blocks runs
    Issue gpuCard;        // the same, as the first card of "Ready to run?"
    std::vector<std::string> warnings;
    double runGpuMB = 0;
    char projectPath[1024] = "";
    std::string phase, runNote;
    // results
    std::vector<float> rhoPhys, rhoFilt, partRamp;
    double resultPenal = 3.0, resultBeta = 0.0;
    bool haveAnalysis = false, haveVerify = false;
    int analysisVersion = 0, verifyVersion = 0;
    std::vector<CaseRow> caseRows;
    std::vector<std::vector<float>> vonMises, dispMag;
    double materialVolume = 0, massGrams = 0, minSF = 0;
    double minSFLimit = 2.0;
    int viewMode = 0;                   // 0 density, 1 von Mises, 2 displacement, 3 safety factor
    int viewCase = 0;
    float stressScale = 0;              // colour-scale maximum for von Mises [MPa]; 0 = automatic
    TriMesh resultMesh;
    std::vector<std::array<float, 3>> resultNormals;
    // The result surface is extracted on a worker thread (0.6 s at 2 M voxels, longer with
    // smoothing): buildResultBuffer() only asks for it, pumpResultMesh() starts and collects jobs.
    struct MeshResult { TriMesh mesh; std::vector<std::array<float, 3>> normals; std::vector<double> thickness; ThicknessReport thick; };
    std::vector<double> resultThickness;    // per triangle of resultMesh (generate mode)
    ThicknessReport resultThick;
    double resultThickLimit = 0;
    std::future<MeshResult> meshJob;
    bool meshWanted = false;
    int smoothIters = 10;
    char exportPath[1024] = "";
    std::string exportedPath;
    size_t exportTriangles = 0, exportOpenEdges = 0;
    double exportVolume = 0, exportMassPct = 0, exportMinSF = 0;
    PrintedVolume exportPrinted;
    double exportMinSFAlong = 0;  // layer-aware material: the safety factor along the layers only (exportMinSF is per orientation)
    std::vector<BuildOrientation> orientations; // print orientations, best first (THEORY 17.19)
    size_t orientSuggested = 0;   // index into orientations
    bool orientFixed = false;     // the design was made printable for that direction
    // Any-angle print orientations (THEORY 17.27) and where the build plate is for each:
    // 0 easiest, 1 strongest. plate: four corners of the plate under the part [mm].
    BuildOrientation printDir[2];
    bool printLayer = false;      // layer-aware material: the two differ in strength
    std::array<std::array<double, 3>, 4> plate[2]{};
    std::vector<std::string> printFiles;  // print-ready STLs and notes written with the last export
    double buckleFactor = 0, strengthSF = 0;
    bool buckleChecked = false;
    std::array<double, 3> buckleAt{0, 0, 0};
    FailurePrediction failure[2];         // printed easiest / strongest (THEORY 17.30)
    bool showFailure = true;              // markers in the 3D view where it folds / breaks
    std::vector<VerifyRow> verifyRows;
    // view
    gfx::Camera cam;
    gfx::Buffer meshBuf, edgeBuf, voxBuf, boxBuf, axisBuf, glyphBuf, resultBuf, plateBuf;
    int plateView = 1;            // build plate shown in the 3D view: 0 none, 1 easiest, 2 strongest orientation
    bool showMesh = true, showVoxels = false, showEdges = false, showBox = true, showResult = true, showGlyphs = true;
    char pathInput[1024] = "";
    bool pressOutsideUi = false;
    // setup checks ("Ready to run?"): instant ones every frame, voxel-based ones in the background
    std::vector<Issue> quickIssues, fullIssues;
    std::future<std::vector<Issue>> fullJob;
    std::string sig, fullSig, jobSig;   // setup signature now / of fullIssues / of the running job
    double sigChangedAt = 0;
    Issue loadIssue;                    // last load/save error, shown as a card
    bool haveLoadIssue = false;
    std::string sampleProject;          // the bundled 3D bracket sample, if found
    std::string nemaProject;            // the bundled NEMA 17 motor mount (the tutorial's part), if found
    // Generate mode (docs/GENERATE_PLAN.md): the part is generated from features instead of imported.
    // app.mesh then holds a preview of the features whose face ids are feature indices.
    bool genMode = false;
    GenerateSetup gen;                  // features, keep-outs, margins, loads (cases/material/settings live in the fields above)
    QuadTemplate quadT;                 // template parameters (phase 7)
    BracketTemplate bracketT;
    GenerateSetup genRun;               // the setup of the last run (for the final surface)
    int selFeature = -1, selKeepOut = -1;
    std::string genGeomSig, genColourSig;
    bool genFitted = false;
    char genPath[1024] = "generated_part.generate.json";
};

void pushLine(std::vector<gfx::Vertex>& v, const double a[3], const double b[3], float r, float g, float bl) {
    v.push_back(gfx::Vertex{{float(a[0]), float(a[1]), float(a[2])}, {0, 0, 1}, {r, g, bl}});
    v.push_back(gfx::Vertex{{float(b[0]), float(b[1]), float(b[2])}, {0, 0, 1}, {r, g, bl}});
}

const float kColDefault[3] = {0.62f, 0.70f, 0.80f}, kColSelected[3] = {1.00f, 0.85f, 0.20f}, kColSupport[3] = {0.25f, 0.45f, 0.95f},
            kColForce[3] = {0.95f, 0.30f, 0.25f}, kColSolid[3] = {0.30f, 0.75f, 0.40f}, kColVoid[3] = {0.70f, 0.40f, 0.85f};

// Whether feature q is loaded in load case lc (a force, a torque, or a mass with a non-zero g-load).
bool featureLoaded(const App& app, int q, int lc) {
    for (const FeatureLoad& l : app.gen.loads) {
        if (l.feature != q || l.loadCase != lc) continue;
        if (l.kind == FeatureLoad::Force && (l.force[0] != 0 || l.force[1] != 0 || l.force[2] != 0)) return true;
        if (l.kind == FeatureLoad::Torque && (l.torque[0] != 0 || l.torque[1] != 0 || l.torque[2] != 0)) return true;
    }
    for (const FeatureMass& m : app.gen.masses) {
        if (m.feature != q || !(m.grams > 0)) continue;
        const auto gl = caseGLoadOf(app.gen, size_t(lc));
        if (gl[0] != 0 || gl[1] != 0 || gl[2] != 0) return true;
    }
    return false;
}

// Colours: selection > force > support (of the active load case) > keep-solid > keep-void.
void faceColours(const App& app, std::vector<const float*>& col) {
    col.assign(app.mesh.numFaces, kColDefault);
    if (app.genMode) {
        // Faces are features: supports of the active load case blue, loaded ones red, selected yellow.
        for (const FeatureLoad& l : app.gen.loads)
            if (l.loadCase == app.activeCase && l.kind == FeatureLoad::Support && l.feature < int(col.size())) col[l.feature] = kColSupport;
        for (int q = 0; q < int(col.size()) && q < int(app.gen.features.size()); ++q)
            if (featureLoaded(app, q, app.activeCase)) col[q] = kColForce;
        if (app.selFeature >= 0 && app.selFeature < int(col.size())) col[app.selFeature] = kColSelected;
        return;
    }
    auto paint = [&](ItemKind kind, const float* c) {
        for (const SetupItem& it : app.items) {
            if (it.kind != kind) continue;
            if (isLoadCaseItem(kind) && it.loadCase != app.activeCase) continue;
            for (uint32_t f : it.faces) if (f < col.size()) col[f] = c;
        }
    };
    paint(ItemKind::KeepVoid, kColVoid);
    paint(ItemKind::KeepSolid, kColSolid);
    paint(ItemKind::Support, kColSupport);
    paint(ItemKind::Force, kColForce);
    paint(ItemKind::Pressure, kColForce);
    for (uint32_t f : app.selection) if (f < col.size()) col[f] = kColSelected;
}

// The build plate of the chosen print orientation (THEORY 17.27): an orange grid under the part,
// across the build direction, and an arrow pointing up from it (the direction the layers build).
void buildPlateBuffer(App& app) {
    std::vector<gfx::Vertex> v;
    if (app.plateView == 1 || app.plateView == 2) {
        const auto& c = app.plate[app.plateView - 1];
        const double* d = app.printDir[app.plateView - 1].dir;
        const float r = 1.0f, g = 0.62f, b = 0.12f;
        const int n = 12;
        for (int i = 0; i <= n; ++i) {
            const double t = double(i) / n;
            double p0[3], p1[3], q0[3], q1[3];
            for (int a = 0; a < 3; ++a) {
                p0[a] = c[0][a] + t * (c[1][a] - c[0][a]); p1[a] = c[3][a] + t * (c[2][a] - c[3][a]);
                q0[a] = c[0][a] + t * (c[3][a] - c[0][a]); q1[a] = c[1][a] + t * (c[2][a] - c[1][a]);
            }
            pushLine(v, p0, p1, r, g, b);
            pushLine(v, q0, q1, r, g, b);
        }
        double ctr[3], size = 0;
        for (int a = 0; a < 3; ++a) { ctr[a] = 0.25 * (c[0][a] + c[1][a] + c[2][a] + c[3][a]); size += (c[2][a] - c[0][a]) * (c[2][a] - c[0][a]); }
        size = std::sqrt(size);
        const double L = 0.45 * size;
        const double tip[3] = {ctr[0] + L * d[0], ctr[1] + L * d[1], ctr[2] + L * d[2]};
        pushLine(v, ctr, tip, r, g, b);
        // Arrow head: four short lines back from the tip.
        double s1[3] = {c[1][0] - c[0][0], c[1][1] - c[0][1], c[1][2] - c[0][2]}, s2[3] = {c[3][0] - c[0][0], c[3][1] - c[0][1], c[3][2] - c[0][2]};
        const double l1 = std::sqrt(s1[0] * s1[0] + s1[1] * s1[1] + s1[2] * s1[2]), l2 = std::sqrt(s2[0] * s2[0] + s2[1] * s2[1] + s2[2] * s2[2]);
        for (int a = 0; a < 3; ++a) { s1[a] /= (l1 > 0 ? l1 : 1); s2[a] /= (l2 > 0 ? l2 : 1); }
        for (int k = 0; k < 4; ++k) {
            const double sx = k == 0 ? 1 : k == 1 ? -1 : 0, sy = k == 2 ? 1 : k == 3 ? -1 : 0;
            double h[3];
            for (int a = 0; a < 3; ++a) h[a] = tip[a] - 0.15 * L * d[a] + 0.06 * L * (sx * s1[a] + sy * s2[a]);
            pushLine(v, h, tip, r, g, b);
        }
    }
    app.plateBuf.upload(v, GL_LINES);
}

void buildMeshBuffers(App& app) {
    const TriMesh& m = app.mesh;
    std::vector<const float*> col;
    faceColours(app, col);
    std::vector<gfx::Vertex> tri, edge, glyph;
    tri.reserve(m.tris.size() * 3);
    std::vector<std::array<double, 3>> tn(m.tris.size());
    // The generate-mode preview is an isosurface of smooth shapes: shade it smoothly.
    std::vector<std::array<float, 3>> vn;
    if (app.genMode) vn = vertexNormals(m);
    for (size_t t = 0; t < m.tris.size(); ++t) {
        const auto& tr = m.tris[t];
        const auto& a = m.verts[tr[0]]; const auto& b = m.verts[tr[1]]; const auto& c = m.verts[tr[2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        const double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (l > 0) for (double& x : n) x /= l;
        tn[t] = {n[0], n[1], n[2]};
        const float* cc = m.face.size() == m.tris.size() ? col[m.face[t]] : kColDefault;
        for (int k = 0; k < 3; ++k) {
            const auto& p = m.verts[tr[k]];
            if (!vn.empty()) tri.push_back(gfx::Vertex{{float(p[0]), float(p[1]), float(p[2])}, {vn[tr[k]][0], vn[tr[k]][1], vn[tr[k]][2]}, {cc[0], cc[1], cc[2]}});
            else tri.push_back(gfx::Vertex{{float(p[0]), float(p[1]), float(p[2])}, {float(n[0]), float(n[1]), float(n[2])}, {cc[0], cc[1], cc[2]}});
            const auto& q = m.verts[tr[(k + 1) % 3]];
            pushLine(edge, p.data(), q.data(), 0.10f, 0.12f, 0.16f);
        }
    }
    app.meshBuf.upload(tri, GL_TRIANGLES);
    app.edgeBuf.upload(edge, GL_LINES);

    // Glyphs for the active load case: an arrow per force (pointing along the force, tip at the
    // face centroid) and short pins along the normal on supported faces.
    const double L = 0.18 * app.diag;
    auto arrow = [&](const double c[3], const double dir[3], const float* rgb = nullptr) {
        const float cr = rgb ? rgb[0] : 1.0f, cg = rgb ? rgb[1] : 0.25f, cb = rgb ? rgb[2] : 0.2f;
        double d[3] = {dir[0], dir[1], dir[2]};
        const double l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (l == 0) return;
        for (double& x : d) x /= l;
        double sv[3] = {d[1], -d[0], 0};
        if (std::abs(d[2]) > 0.9) { sv[0] = 1; sv[1] = 0; sv[2] = 0; }
        const double sl = std::sqrt(sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2]);
        for (double& x : sv) x /= sl;
        const double t2[3] = {d[1] * sv[2] - d[2] * sv[1], d[2] * sv[0] - d[0] * sv[2], d[0] * sv[1] - d[1] * sv[0]};
        const double tail[3] = {c[0] - L * d[0], c[1] - L * d[1], c[2] - L * d[2]};
        pushLine(glyph, tail, c, cr, cg, cb);
        for (int k = 0; k < 4; ++k) {
            const double sx = (k < 2 ? (k == 0 ? 1 : -1) : 0), tx = (k >= 2 ? (k == 2 ? 1 : -1) : 0);
            double hh[3];
            for (int a = 0; a < 3; ++a) hh[a] = c[a] - 0.25 * L * d[a] + 0.08 * L * (sx * sv[a] + tx * t2[a]);
            pushLine(glyph, hh, c, cr, cg, cb);
        }
    };
    // A torque: a 3/4 circle about the torque vector (right-hand rule) with an arrow head.
    auto torqueArc = [&](const double c[3], const double T[3]) {
        const double l = std::sqrt(T[0] * T[0] + T[1] * T[1] + T[2] * T[2]);
        if (l == 0) return;
        const double w[3] = {T[0] / l, T[1] / l, T[2] / l};
        double u[3] = {w[1], -w[0], 0};
        if (std::abs(w[2]) > 0.9) { u[0] = 1; u[1] = 0; u[2] = 0; u[0] -= w[0] * w[0]; u[1] -= w[0] * w[1]; u[2] -= w[0] * w[2]; }
        const double ul = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        for (double& x : u) x /= ul;
        const double v[3] = {w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]};
        const double R = 0.35 * L;
        const int N = 24;
        auto at = [&](double t, double* p) { for (int a = 0; a < 3; ++a) p[a] = c[a] + R * (std::cos(t) * u[a] + std::sin(t) * v[a]); };
        const double end = 1.5 * 3.14159265358979;
        for (int k = 0; k < N; ++k) {
            double p0[3], p1[3];
            at(end * k / N, p0); at(end * (k + 1) / N, p1);
            pushLine(glyph, p0, p1, 1.0f, 0.55f, 0.15f);
        }
        double tip[3];
        at(end, tip);
        // tangent at the end: -sin u + cos v; head lines go back along it, spread along w and radially
        for (int k = 0; k < 2; ++k) {
            double h[3];
            for (int a = 0; a < 3; ++a) {
                const double tan = -std::sin(end) * u[a] + std::cos(end) * v[a];
                const double rad = std::cos(end) * u[a] + std::sin(end) * v[a];
                h[a] = tip[a] - 0.12 * L * tan + (k ? 0.06 : -0.06) * L * rad;
            }
            pushLine(glyph, h, tip, 1.0f, 0.55f, 0.15f);
        }
        const double axTip[3] = {c[0] + 0.5 * L * w[0], c[1] + 0.5 * L * w[1], c[2] + 0.5 * L * w[2]};
        pushLine(glyph, c, axTip, 1.0f, 0.55f, 0.15f);
    };
    if (app.genMode) {
        for (const FeatureLoad& l : app.gen.loads) {
            if (l.loadCase != app.activeCase || l.feature < 0 || l.feature >= int(app.gen.features.size())) continue;
            if (l.kind == FeatureLoad::Force) arrow(app.gen.features[l.feature].pos, l.force);
            else if (l.kind == FeatureLoad::Torque) torqueArc(app.gen.features[l.feature].pos, l.torque);
        }
        // Masses: a small cross at the centre of mass and an arrow along the g-load.
        static const float kMassCol[3] = {1.0f, 0.75f, 0.2f};
        for (const FeatureMass& m : app.gen.masses) {
            if (m.feature < 0 || m.feature >= int(app.gen.features.size())) continue;
            const auto P = massCentre(app.gen, m);
            for (int a = 0; a < 3; ++a) {
                double p0[3] = {P[0], P[1], P[2]}, p1[3] = {P[0], P[1], P[2]};
                p0[a] -= 0.06 * L; p1[a] += 0.06 * L;
                pushLine(glyph, p0, p1, kMassCol[0], kMassCol[1], kMassCol[2]);
            }
            const auto F = massForce(app.gen, m, size_t(app.activeCase));
            if (F[0] != 0 || F[1] != 0 || F[2] != 0) {
                const double l = std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]);
                const double tipP[3] = {P[0] + L * F[0] / l, P[1] + L * F[1] / l, P[2] + L * F[2] / l};
                arrow(tipP, F.data(), kMassCol);
            }
        }
    }
    for (const SetupItem& it : app.items) {
        if (it.loadCase != app.activeCase) continue;
        if (it.kind == ItemKind::Force) {
            double d[3] = {it.force[0], it.force[1], it.force[2]};
            const double l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (l == 0) continue;
            for (double& x : d) x /= l;
            // Any two directions perpendicular to d, for the arrow head.
            double s[3] = {d[1], -d[0], 0};
            if (std::abs(d[2]) > 0.9) { s[0] = 1; s[1] = 0; s[2] = 0; }
            const double sl = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
            for (double& x : s) x /= sl;
            const double t2[3] = {d[1] * s[2] - d[2] * s[1], d[2] * s[0] - d[0] * s[2], d[0] * s[1] - d[1] * s[0]};
            for (uint32_t f : it.faces) {
                if (f >= app.faces.size()) continue;
                const double* c = app.faces[f].centroid;
                const double tail[3] = {c[0] - L * d[0], c[1] - L * d[1], c[2] - L * d[2]};
                pushLine(glyph, tail, c, 1.0f, 0.25f, 0.2f);
                for (int k = 0; k < 4; ++k) {
                    const double sx = (k < 2 ? (k == 0 ? 1 : -1) : 0), tx = (k >= 2 ? (k == 2 ? 1 : -1) : 0);
                    double h[3];
                    for (int a = 0; a < 3; ++a) h[a] = c[a] - 0.25 * L * d[a] + 0.08 * L * (sx * s[a] + tx * t2[a]);
                    pushLine(glyph, h, c, 1.0f, 0.25f, 0.2f);
                }
            }
        } else if (it.kind == ItemKind::Support && m.face.size() == m.tris.size()) {
            std::vector<uint8_t> sel(m.numFaces, 0);
            for (uint32_t f : it.faces) if (f < sel.size()) sel[f] = 1;
            size_t count = 0;
            for (size_t t = 0; t < m.tris.size(); ++t) count += sel[m.face[t]];
            const size_t stride = std::max<size_t>(1, count / 80);
            size_t q = 0;
            for (size_t t = 0; t < m.tris.size(); ++t) {
                if (!sel[m.face[t]] || (q++ % stride)) continue;
                double c[3], e[3];
                for (int a = 0; a < 3; ++a) {
                    c[a] = (m.verts[m.tris[t][0]][a] + m.verts[m.tris[t][1]][a] + m.verts[m.tris[t][2]][a]) / 3;
                    e[a] = c[a] + 0.04 * app.diag * tn[t][a];
                }
                pushLine(glyph, c, e, 0.3f, 0.55f, 1.0f);
            }
        }
    }
    app.glyphBuf.upload(glyph, GL_LINES);

    std::vector<gfx::Vertex> box, axis;
    for (int e = 0; e < 12; ++e) {
        static const int ed[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        double a[3], b[3];
        for (int k = 0; k < 3; ++k) {
            a[k] = (ed[e][0] >> k & 1) ? app.hi[k] : app.lo[k];
            b[k] = (ed[e][1] >> k & 1) ? app.hi[k] : app.lo[k];
        }
        pushLine(box, a, b, 0.45f, 0.45f, 0.45f);
    }
    if (app.genMode)
        for (size_t q = 0; q < app.gen.keepOuts.size(); ++q) {
            const auto seg = keepOutWireframe(app.gen.keepOuts[q]);
            const bool sel = int(q) == app.selKeepOut;
            for (size_t k = 0; k + 1 < seg.size(); k += 2)
                pushLine(box, seg[k].data(), seg[k + 1].data(), sel ? 1.0f : 0.85f, sel ? 0.85f : 0.45f, sel ? 0.2f : 0.85f);
        }
    const double len = 0.25 * std::max({app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]});
    for (int k = 0; k < 3; ++k) {
        double b[3] = {app.lo[0], app.lo[1], app.lo[2]};
        b[k] += len;
        pushLine(axis, app.lo, b, k == 0 ? 0.9f : 0.1f, k == 1 ? 0.7f : 0.1f, k == 2 ? 0.9f : 0.15f);
    }
    app.boxBuf.upload(box, GL_LINES);
    app.axisBuf.upload(axis, GL_LINES);
}

// ---------------------------------------------------------------- generate mode: state

// The full generate setup as the app holds it (load cases, material, settings, voxel size live in
// the same fields as for imported parts).
GenerateSetup currentGen(const App& app) {
    GenerateSetup g = app.gen;
    g.voxelSize = app.voxelSize;
    g.material = app.material;
    g.settings = app.opt;
    g.smoothIters = app.smoothIters;
    g.caseNames.clear(); g.caseWeights.clear(); g.caseEnabled.clear();
    for (const auto& c : app.cases) { g.caseNames.push_back(c.name); g.caseWeights.push_back(c.weight); g.caseEnabled.push_back(c.enabled ? 1 : 0); }
    g.caseGLoad.resize(app.cases.size(), {0.0, 0.0, -1.0});
    return g;
}

std::string genSignature(const App& app, bool geometryOnly) {
    std::string sg;
    char b[320];
    auto add3 = [&](const double* p) { std::snprintf(b, sizeof b, "%g,%g,%g;", p[0], p[1], p[2]); sg += b; };
    for (const Feature& f : app.gen.features) {
        std::snprintf(b, sizeof b, "F%d,%g,%g,%g,%g,%d,%d,%g,%g,%g,%g,%g,%d;", int(f.kind), f.angleDeg, f.holeDia, f.bossDia, f.height, int(f.circular), f.count,
                      f.spacingA, f.spacingB, f.circleDia, f.sizeA, f.sizeB, int(f.keepClear));
        sg += b;
        std::snprintf(b, sizeof b, "C%d,%g,%g,%g;", f.headSide, f.headDia, f.headClear, f.shankClear);
        sg += b; add3(f.pos); add3(f.axis); add3(f.end);
    }
    for (const KeepOut& k : app.gen.keepOuts) {
        std::snprintf(b, sizeof b, "K%d,%g,%g,%g,%g;", int(k.kind), k.angleDeg, k.sizeA, k.sizeB, k.sizeC);
        sg += b; add3(k.pos); add3(k.axis);
    }
    for (double m : app.gen.margin) { std::snprintf(b, sizeof b, "%g,", m); sg += b; }
    std::snprintf(b, sizeof b, "|%g", app.voxelSize);
    sg += b;
    if (geometryOnly) return sg;
    for (const FeatureLoad& l : app.gen.loads) {
        std::snprintf(b, sizeof b, "L%d,%d,%d,%d%d%d,%g,%g,%g,%g,%g,%g;", int(l.kind), l.feature, l.loadCase, l.fix[0], l.fix[1], l.fix[2], l.force[0], l.force[1],
                      l.force[2], l.torque[0], l.torque[1], l.torque[2]);
        sg += b;
    }
    for (const FeatureMass& m : app.gen.masses) {
        std::snprintf(b, sizeof b, "M%d,%g;", m.feature, m.grams);
        sg += b; add3(m.offset);
    }
    for (const auto& gl : app.gen.caseGLoad) add3(gl.data());
    std::snprintf(b, sizeof b, "R%d;B%g;S%d%d%d,%d,%d,%d,%d,%d;", app.gen.referenceFeature, app.gen.massBudget, app.gen.rules.mirror[0], app.gen.rules.mirror[1],
                  app.gen.rules.mirror[2], app.gen.rules.fold, app.gen.rules.foldAxis, int(app.gen.rules.flat), app.gen.rules.flatAxis, int(app.gen.rules.autoCentre));
    sg += b;
    add3(app.gen.rules.centre);
    for (const DeflectionLimit& d : app.gen.deflectionLimits) {
        std::snprintf(b, sizeof b, "D%d,%d,%g,%d;", d.feature, d.loadCase, d.limit, int(d.anyDirection));
        sg += b; add3(d.dir);
    }
    std::snprintf(b, sizeof b, "|%d|%d|%d", app.activeCase, app.selFeature, app.selKeepOut);
    sg += b;
    return sg;
}

// Rebuilds the feature preview (an isosurface of the exact feature shapes, faces = features) when
// the geometry changed, and the colours when loads or the selection changed.
void syncGenPreview(App& app) {
    if (!app.genMode) return;
    const std::string gs = genSignature(app, true);
    if (gs != app.genGeomSig) {
        app.genGeomSig = gs;
        const GenerateSetup g = currentGen(app);
        TriMesh m;
        if (!g.features.empty()) {
            double lo[3], hi[3];
            envelopeBox(g, lo, hi);
            const double ext = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
            VoxelizeOptions o;
            o.h = std::max(app.voxelSize, ext / 110.0);
            try {
                const Grid grid = voxelGridForBox(lo, hi, o);
                m = generatedSurface(g, grid, std::vector<float>(grid.numElems(), 0.0f), 0.5f, 1, 0);
            } catch (const std::exception&) {
                m = TriMesh{};
            }
            m.face.resize(m.tris.size());
            for (size_t t = 0; t < m.tris.size(); ++t) {
                double c[3];
                for (int a = 0; a < 3; ++a) c[a] = (m.verts[m.tris[t][0]][a] + m.verts[m.tris[t][1]][a] + m.verts[m.tris[t][2]][a]) / 3;
                m.face[t] = uint32_t(std::max(0, nearestFeature(g, c)));
            }
            m.numFaces = uint32_t(g.features.size());
            for (int a = 0; a < 3; ++a) { app.lo[a] = lo[a]; app.hi[a] = hi[a]; }
        } else {
            for (int a = 0; a < 3; ++a) { app.lo[a] = -20; app.hi[a] = 20; }
        }
        app.diag = std::sqrt((app.hi[0] - app.lo[0]) * (app.hi[0] - app.lo[0]) + (app.hi[1] - app.lo[1]) * (app.hi[1] - app.lo[1]) +
                             (app.hi[2] - app.lo[2]) * (app.hi[2] - app.lo[2]));
        app.mesh = std::move(m);
        app.haveMesh = !app.mesh.tris.empty();
        app.faces = faceInfos(app.mesh);
        app.openEdges = 0;
        app.meshVolume = 0;
        app.genColourSig.clear();
        if (!app.genFitted && app.haveMesh) { app.cam.fit(app.lo, app.hi); app.genFitted = true; }
    }
    const std::string cs = genSignature(app, false);
    if (cs != app.genColourSig) { app.genColourSig = cs; buildMeshBuffers(app); }
}

// New setups made in the app (empty, templates, examples) start with the 2 mm minimum member
// thickness (docs/THICKNESS_PLAN.md decisions); loaded files keep what they say.
GenerateSetup withAppDefaults(GenerateSetup g) {
    g.settings.minThickness = 2.0;
    g.volfracOfFreeSpace = true; // the volume fraction counts the room around the features only
    return g;
}

// Switch to generate mode with a setup (empty or an example).
void enterGenerate(App& app, const GenerateSetup& g, const std::string& status) {
    if (app.runner->active) { app.runner->stop = true; }
    app.genMode = true;
    app.gen = g;
    app.voxelSize = g.voxelSize;
    app.material = g.material;
    app.opt = g.settings;
    app.smoothIters = g.smoothIters;
    app.cases.clear();
    for (size_t c = 0; c < g.caseNames.size(); ++c)
        app.cases.push_back(LoadCaseDef{g.caseNames[c], c < g.caseWeights.size() ? g.caseWeights[c] : 1.0, c < g.caseEnabled.size() ? g.caseEnabled[c] != 0 : true});
    if (app.cases.empty()) app.cases.push_back(LoadCaseDef{});
    app.activeCase = 0;
    app.items.clear();
    app.selection.clear();
    app.selFeature = g.features.empty() ? -1 : 0;
    app.selKeepOut = -1;
    app.path.clear();
    app.hist.clear();
    app.haveResult = false; app.haveAnalysis = false; app.haveVerify = false; app.haveVoxels = false;
    app.runError.clear(); app.runMessage.clear();
    app.showMesh = true; app.showResult = false; app.showVoxels = false;
    app.genGeomSig.clear(); app.genColourSig.clear(); app.genFitted = false;
    app.haveLoadIssue = false;
    app.status = status;
    std::snprintf(app.exportPath, sizeof(app.exportPath), "%s", "Exports/generated_part.stl");
    syncGenPreview(app);
}

// Leave generate mode (opening a part to optimize).
void leaveGenerate(App& app) {
    if (!app.genMode) return;
    app.genMode = false;
    app.mesh = TriMesh{};
    app.haveMesh = false;
    app.cases.assign(1, LoadCaseDef{});
    app.activeCase = 0;
}

// The load of a feature in a load case (nullptr if none).
FeatureLoad* findLoad(App& app, int feature, int lc, FeatureLoad::Kind kind) {
    for (FeatureLoad& l : app.gen.loads)
        if (l.feature == feature && l.loadCase == lc && l.kind == kind) return &l;
    return nullptr;
}

// Surface of a voxel set: one quad for every face between a voxel that satisfies
// `solid` and one that does not.
template <class Solid, class Colour>
void buildVoxelSurface(const Grid& g, Solid&& solid, Colour&& colour, gfx::Buffer& buf) {
    std::vector<gfx::Vertex> v;
    auto in = [&](int i, int j, int k) { return i >= 0 && j >= 0 && k >= 0 && i < g.nx && j < g.ny && k < g.nz && solid(g.elem(i, j, k)); };
    static const int dir[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                if (!in(i, j, k)) continue;
                const float* cc = colour(g.elem(i, j, k));
                for (int d = 0; d < 6; ++d) {
                    if (in(i + dir[d][0], j + dir[d][1], k + dir[d][2])) continue;
                    const int axis = d / 2, ua = (axis + 1) % 3, va = (axis + 2) % 3;
                    const int idx[3] = {i, j, k};
                    float base[3];
                    for (int a = 0; a < 3; ++a) base[a] = float(g.origin[a] + idx[a] * g.h);
                    if (d % 2) base[axis] += float(g.h);
                    float q[4][3];
                    for (int c = 0; c < 4; ++c) {
                        for (int a = 0; a < 3; ++a) q[c][a] = base[a];
                        if (c == 1 || c == 2) q[c][ua] += float(g.h);
                        if (c >= 2) q[c][va] += float(g.h);
                    }
                    static const int order[6] = {0, 1, 2, 0, 2, 3};
                    for (int o : order)
                        v.push_back(gfx::Vertex{{q[o][0], q[o][1], q[o][2]}, {float(dir[d][0]), float(dir[d][1]), float(dir[d][2])}, {cc[0], cc[1], cc[2]}});
                }
            }
    buf.upload(v, GL_TRIANGLES);
}

const float kColVoxel[3] = {0.93f, 0.62f, 0.25f}, kColResult[3] = {0.80f, 0.82f, 0.86f}, kColResultSolid[3] = {0.35f, 0.72f, 0.45f};

void buildVoxelBuffer(App& app) {
    const auto& cls = app.vox.cls;
    buildVoxelSurface(app.vox.grid, [&](size_t e) { return cls[e] != Outside; }, [&](size_t) { return kColVoxel; }, app.voxBuf);
}

// Blue - cyan - green - yellow - red for t in [0, 1].
void heat(float t, float c[3]) {
    t = std::clamp(t, 0.0f, 1.0f);
    const float stops[5][3] = {{0.10f, 0.25f, 0.85f}, {0.10f, 0.75f, 0.85f}, {0.20f, 0.80f, 0.25f}, {0.95f, 0.85f, 0.15f}, {0.90f, 0.15f, 0.12f}};
    const float x = t * 4.0f;
    const int i = std::min(3, int(x));
    const float f = x - float(i);
    for (int a = 0; a < 3; ++a) c[a] = stops[i][a] + f * (stops[i + 1][a] - stops[i][a]);
}

// Upper end of the colour scale for the current view mode (and its unit).
float viewScale(const App& app, const char** unit) {
    const CaseRow* row = app.viewCase < int(app.caseRows.size()) ? &app.caseRows[app.viewCase] : nullptr;
    if (app.viewMode == 1) { *unit = "MPa"; return app.stressScale > 0 ? app.stressScale : float(row ? row->p999 : 1.0); }
    if (app.viewMode == 2) { *unit = "mm"; return float(row ? row->maxDisp : 1.0); }
    if (app.viewMode == 3) { *unit = "MPa"; return float(app.material.yield > 0 ? app.material.yield : 1.0); }
    *unit = "";
    return 1.0f;
}

// Colours the result surface for the current view mode and uploads it.
void colourResult(App& app) {
    const TriMesh& m = app.resultMesh;
    const Grid& g = app.resultGrid;
    const std::vector<float>* field = nullptr;
    if (app.haveAnalysis && app.viewMode != 0 && app.viewCase < int(app.vonMises.size())) {
        const auto& f = app.viewMode == 2 ? app.dispMag[app.viewCase] : app.vonMises[app.viewCase];
        if (f.size() == g.numElems()) field = &f;
    }
    const char* unit;
    const float scale = std::max(viewScale(app, &unit), 1e-30f);
    // Value at a surface vertex: the voxel it lies in and its six neighbours, whichever is
    // largest (voxels below the density threshold carry 0, so this picks the solid side).
    auto sample = [&](const std::array<double, 3>& p) {
        int idx[3];
        const int n[3] = {g.nx, g.ny, g.nz};
        for (int a = 0; a < 3; ++a) idx[a] = std::clamp(int(std::floor((p[a] - g.origin[a]) / g.h)), 0, n[a] - 1);
        float best = (*field)[g.elem(idx[0], idx[1], idx[2])];
        for (int a = 0; a < 3; ++a)
            for (int d = -1; d <= 1; d += 2) {
                int q[3] = {idx[0], idx[1], idx[2]};
                q[a] += d;
                if (q[a] < 0 || q[a] >= n[a]) continue;
                best = std::max(best, (*field)[g.elem(q[0], q[1], q[2])]);
            }
        return best;
    };
    std::vector<float> vcol(m.verts.size() * 3);
    for (size_t v = 0; v < m.verts.size(); ++v) {
        float c[3] = {kColResult[0], kColResult[1], kColResult[2]};
        if (field) heat(sample(m.verts[v]) / scale, c);
        vcol[3 * v] = c[0]; vcol[3 * v + 1] = c[1]; vcol[3 * v + 2] = c[2];
    }
    std::vector<gfx::Vertex> out;
    out.reserve(m.tris.size() * 3);
    if (app.viewMode == 4 && app.resultThickness.size() == m.tris.size()) {
        // Wall thickness per triangle: red below the minimum, through yellow, to blue at 3x the minimum.
        const double lim = app.resultThickLimit > 0 ? app.resultThickLimit : 2.0;
        for (size_t t = 0; t < m.tris.size(); ++t) {
            const double th = app.resultThickness[t];
            float c[3];
            if (th < lim) { c[0] = 0.95f; c[1] = 0.15f; c[2] = 0.15f; }
            else heat(float(std::clamp(1.0 - (th - lim) / (2 * lim), 0.0, 1.0) * 0.75), c);
            for (int k = 0; k < 3; ++k) {
                const uint32_t v = m.tris[t][k];
                const auto& p = m.verts[v];
                const auto& nn = app.resultNormals[v];
                out.push_back(gfx::Vertex{{float(p[0]), float(p[1]), float(p[2])}, {nn[0], nn[1], nn[2]}, {c[0], c[1], c[2]}});
            }
        }
        app.resultBuf.upload(out, GL_TRIANGLES);
        return;
    }
    for (const auto& t : m.tris)
        for (int k = 0; k < 3; ++k) {
            const uint32_t v = t[k];
            const auto& p = m.verts[v];
            const auto& nn = app.resultNormals[v];
            out.push_back(gfx::Vertex{{float(p[0]), float(p[1]), float(p[2])}, {nn[0], nn[1], nn[2]}, {vcol[3 * v], vcol[3 * v + 1], vcol[3 * v + 2]}});
        }
    app.resultBuf.upload(out, GL_TRIANGLES);
}

// Extracts the result surface. While a run is in progress it is the isosurface of the
// physical density; once the final fields exist it is exactly the surface that Export writes
// (filtered density, keep-solid forced solid, Taubin smoothing). The work runs on a worker
// thread; this only records that a new surface is wanted (see pumpResultMesh).
void buildResultBuffer(App& app) { app.meshWanted = true; }

// Collects a finished surface job (uploading it, which needs the GL thread) and starts the next
// one with the inputs as they are now. wait = block until the surface is current (scripted runs).
void pumpResultMesh(App& app, bool wait = false) {
    for (;;) {
        if (app.meshJob.valid() && (wait || app.meshJob.wait_for(std::chrono::seconds(0)) == std::future_status::ready)) {
            App::MeshResult r = app.meshJob.get();
            app.resultMesh = std::move(r.mesh);
            app.resultNormals = std::move(r.normals);
            app.resultThickness = std::move(r.thickness);
            app.resultThick = r.thick;
            app.resultThickLimit = app.genRun.settings.minThickness > 0 ? app.genRun.settings.minThickness : 2.0;
            colourResult(app);
        }
        if (!app.meshWanted || app.meshJob.valid()) return;
        app.meshWanted = false;
        const Grid g = app.resultGrid;
        const float iso = app.isoLevel;
        const int smooth = app.smoothIters;
        if (app.genMode && app.haveAnalysis && app.rhoFilt.size() == g.numElems()) {
            std::vector<float> field = app.rhoFilt;
            const GenerateSetup gs = app.genRun;
            app.meshJob = std::async(std::launch::async, [gs, g, field = std::move(field), iso, smooth] {
                App::MeshResult r;
                r.mesh = generatedSurface(gs, g, field, iso, gs.exportUpsample, smooth);
                r.normals = vertexNormals(r.mesh);
                r.thickness = wallThickness(r.mesh);
                const double lim = gs.settings.minThickness > 0 ? gs.settings.minThickness : 2.0;
                r.thick = summarizeThickness(r.mesh, r.thickness, lim, [&gs](size_t, const double* a, const double* b) {
                    const double mid[3] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
                    for (const Feature& f : gs.features) if (featureSolidSdf(f, mid) < 0) return true;
                    return false;
                });
                return r;
            });
        } else if (app.haveAnalysis && app.rhoFilt.size() == g.numElems()) {
            Problem tmp;
            tmp.grid = g;
            tmp.cls = app.resultCls;
            std::vector<float> field = app.rhoFilt;
            std::vector<float> ramp = app.partRamp.size() == g.numElems() ? app.partRamp : std::vector<float>();
            app.meshJob = std::async(std::launch::async, [tmp = std::move(tmp), field = std::move(field), ramp = std::move(ramp), iso, smooth] {
                App::MeshResult r;
                r.mesh = exportSurface(tmp, field, iso, smooth, ramp.empty() ? nullptr : &ramp);
                r.normals = vertexNormals(r.mesh);
                return r;
            });
        } else if (app.rho.size() == g.numElems()) {
            std::vector<float> field = app.rho;
            app.meshJob = std::async(std::launch::async, [g, field = std::move(field), iso] {
                App::MeshResult r;
                r.mesh = extractIsosurface(g, field, iso);
                r.normals = vertexNormals(r.mesh);
                return r;
            });
        }
        if (!wait) return;
    }
}

void refreshFaces(App& app) {
    if (!app.isStep) groupFacesByAngle(app.mesh, app.faceAngle);
    app.faces = faceInfos(app.mesh);
    app.selection.clear();
}

void loadProject(App& app, const std::string& file);
void loadFile(App& app, const std::string& path, bool keepItems = false) {
    // A project file (optimize or generate) picked where a part was expected: open it as a project.
    {
        std::string ext = std::filesystem::path(path).extension().string();
        for (char& ch : ext) ch = char(std::tolower((unsigned char)ch));
        if (ext == ".json") { loadProject(app, path); return; }
    }
    try {
        TriMesh m = loadMesh(path);
        leaveGenerate(app);
        app.isStep = m.numFaces > 0;
        app.mesh = std::move(m);
        app.haveMesh = true;
        app.haveVoxels = false;
        app.haveResult = false;
        app.path = path;
        if (!keepItems) { app.items.clear(); app.cases.assign(1, LoadCaseDef{}); app.activeCase = 0; }
        refreshFaces(app);
        app.mesh.bounds(app.lo, app.hi);
        app.diag = std::sqrt((app.hi[0] - app.lo[0]) * (app.hi[0] - app.lo[0]) + (app.hi[1] - app.lo[1]) * (app.hi[1] - app.lo[1]) + (app.hi[2] - app.lo[2]) * (app.hi[2] - app.lo[2]));
        app.meshVolume = app.mesh.signedVolume();
        app.meshArea = app.mesh.area();
        app.openEdges = app.mesh.countOpenEdges();
        if (!keepItems) {
            // Default voxel size: about 96 voxels along the longest side, rounded to 2 digits.
            const double ext = std::max({app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]});
            const double raw = ext / 96.0, mag = std::pow(10.0, std::floor(std::log10(raw)) - 1);
            app.voxelSize = std::round(raw / mag) * mag;
            app.opt.rmin = 2.5 * app.voxelSize;
            app.keepDepth = 3.0 * app.voxelSize;
        }
        std::snprintf(app.projectPath, sizeof(app.projectPath), "%s.topopt.json", path.c_str());
        std::snprintf(app.exportPath, sizeof(app.exportPath), "Exports/%s.optimized.stl", std::filesystem::path(path).stem().string().c_str());
        app.haveAnalysis = false; app.haveVerify = false;
        buildMeshBuffers(app);
        app.cam.fit(app.lo, app.hi);
        app.status = "Loaded " + path;
        app.haveLoadIssue = false;
    } catch (const std::exception& e) {
        app.status.clear();
        app.loadIssue = explainError(e.what());
        app.haveLoadIssue = true;
    }
}

void loadSavedResult(App& app, const std::string& projectFile);
void saveProjectFiles(App& app, const std::string& file);

void loadProject(App& app, const std::string& file) {
    try {
        {
            std::ifstream pf(file);
            std::string head((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
            if (head.find("topopt-generate-1") != std::string::npos) {
                enterGenerate(app, loadGenerate(file), "Loaded " + file);
                std::snprintf(app.genPath, sizeof(app.genPath), "%s", file.c_str());
                // Exports/<setup name>.stl (".generate.json" removed)
                std::string stem = std::filesystem::path(file).filename().string();
                const std::string suffix = ".generate.json";
                if (stem.size() > suffix.size() && stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0) stem.resize(stem.size() - suffix.size());
                std::snprintf(app.exportPath, sizeof(app.exportPath), "Exports/%s.stl", stem.c_str());
                return;
            }
        }
        leaveGenerate(app);
        Setup s = loadSetup(file);
        app.faceAngle = s.faceAngleDeg;
        loadFile(app, s.geometryPath, true);
        if (!app.haveMesh) return;
        const std::vector<std::string> faceNotes = rematchFaces(s, app.mesh);
        app.voxelSize = s.voxelSize;
        app.material = s.material;
        app.cases = s.cases.empty() ? std::vector<LoadCaseDef>{LoadCaseDef{}} : s.cases;
        app.items = s.items;
        app.opt = s.settings;
        app.activeCase = 0;
        std::snprintf(app.projectPath, sizeof(app.projectPath), "%s", file.c_str());
        buildMeshBuffers(app);
        app.status = "Loaded project " + file;
        for (const std::string& m : faceNotes) app.status += "\n" + m;
        loadSavedResult(app, file);
    } catch (const std::exception& e) {
        app.status.clear();
        app.loadIssue = explainError(e.what());
        app.haveLoadIssue = true;
    }
}

Setup currentSetup(const App& app) {
    Setup s;
    s.geometryPath = app.path;
    s.faceAngleDeg = app.faceAngle;
    s.voxelSize = app.voxelSize;
    s.material = app.material;
    s.cases = app.cases;
    s.items = app.items;
    s.settings = app.opt;
    return s;
}

bool doVoxelize(App& app) {
    try {
        VoxelizeOptions o;
        o.h = app.voxelSize;
        const double t0 = nowSeconds();
        app.vox = voxelize(app.mesh, o);
        app.voxelizeSeconds = nowSeconds() - t0;
        app.haveVoxels = true;
        buildVoxelBuffer(app);
        return true;
    } catch (const std::exception& e) {
        app.haveVoxels = false;
        app.status = e.what();
        return false;
    }
}

// Voxelizes if needed and turns the current setup into a voxel problem.
// Writes the project file and, if there is a result, the density fields next to it.
void saveProjectFiles(App& app, const std::string& file) {
    try {
        saveSetup(file, currentSetup(app), &app.mesh);
        app.status = "Saved " + file;
        if (app.haveAnalysis && app.rhoPhys.size() == app.resultGrid.numElems()) {
            ResultFields rf;
            rf.grid = app.resultGrid; rf.penal = app.resultPenal; rf.beta = app.resultBeta;
            rf.physical = app.rhoPhys; rf.filtered = app.rhoFilt;
            saveResult(file + ".result.bin", rf);
            app.status += " and the result (density fields)";
        }
        app.haveLoadIssue = false;
    } catch (const std::exception& e) {
        app.status.clear();
        app.loadIssue = explainError(e.what());
        app.haveLoadIssue = true;
    }
}

bool prepareProblem(App& app, Problem& p) {
    app.runError.clear();
    app.warnings.clear();
    if (!app.haveVoxels || app.vox.grid.h != app.voxelSize)
        if (!doVoxelize(app)) { app.runError = app.status; return false; }
    try {
        const FaceVoxelMap map(app.mesh, app.vox);
        BuildReport rep;
        p = buildProblem(app.mesh, app.vox, map, currentSetup(app), &rep);
        app.warnings = rep.warnings;
        return true;
    } catch (const std::exception& e) {
        app.runError = e.what();
        return false;
    }
}

void startRun(App& app) {
    if (!app.gpuIssue.empty()) { app.runError = app.gpuIssue; return; }
    if (app.genMode) {
        app.runError.clear();
        app.warnings.clear();
        const GenerateSetup g = currentGen(app);
        GenerateModel gm;
        try {
            gm = buildGenerated(g);
        } catch (const std::exception& e) {
            app.runError = e.what();
            return;
        }
        // The background check may not have finished (or seen this setup) yet.
        for (const Issue& i : checkFeaturesShare(g, gm))
            if (i.level == Issue::Error) { app.runError = i.title + ". " + (i.fixes.empty() ? std::string() : i.fixes[0]); return; }
        app.genRun = g;
        app.resultGrid = gm.problem.grid;
        app.resultCls = gm.problem.cls;
        app.hist.clear();
        app.haveResult = false; app.haveAnalysis = false; app.haveVerify = false;
        app.runFinished = false;
        app.runMessage.clear();
        app.partRamp.clear();
        app.runner->setPartMesh(TriMesh{});
        const Grid grid = gm.problem.grid;
        app.runner->setSurface([g, grid](const std::vector<float>& f, int smooth) { return generatedSurface(g, grid, f, 0.5f, g.exportUpsample, smooth); },
                               std::make_shared<GenerateSetup>(g));
        OptSettings es;
        std::shared_ptr<CoarseStage> cs;
        std::shared_ptr<GenerateSetup> search;
        try {
            es = effectiveSettings(g, gm);
            if (es.safetyFactor > 0 && es.formulation == Formulation::MinCompliance && g.material.yield > 0) search = std::make_shared<GenerateSetup>(g);
            else if (es.coarseToFine) {
                cs = std::make_shared<CoarseStage>();
                if (!prepareCoarseStage(g, gm, es, *cs, 8, kCoarseToFineMinVoxels)) cs.reset();
            }
        } catch (const std::exception& e) { app.runError = e.what(); return; }
        app.runner->startOptimize(std::move(gm.problem), es, app.previewEvery, std::move(cs), std::move(search));
        return;
    }
    app.runner->setSurface(nullptr);
    Problem p;
    if (!prepareProblem(app, p)) return;
    app.resultGrid = p.grid;
    app.resultCls = p.cls;
    app.hist.clear();
    app.haveResult = false;
    app.haveAnalysis = false;
    app.haveVerify = false;
    app.runFinished = false;
    app.runMessage.clear();
    app.partRamp.clear();
    app.runner->setPartMesh(app.mesh);
    app.runner->startOptimize(std::move(p), app.opt, app.previewEvery);
}

std::string resultPathFor(const std::string& projectFile) { return projectFile + ".result.bin"; }

// A saved result next to the project: show it and analyse its stresses.
void loadSavedResult(App& app, const std::string& projectFile) {
    const std::string file = resultPathFor(projectFile);
    if (!std::filesystem::exists(file)) return;
    try {
        ResultFields r = loadResult(file);
        Problem p;
        if (!prepareProblem(app, p)) return;
        if (r.grid.nx != p.grid.nx || r.grid.ny != p.grid.ny || r.grid.nz != p.grid.nz || std::abs(r.grid.h - p.grid.h) > 1e-9 * p.grid.h) {
            app.status = "The saved result does not match the current voxel grid and was ignored.";
            return;
        }
        app.resultGrid = p.grid;
        app.resultCls = p.cls;
        app.hist.clear();
        app.haveAnalysis = false;
        app.haveVerify = false;
        app.runFinished = false;
        app.partRamp.clear();
        app.runner->setPartMesh(app.mesh);
        app.runner->startAnalyze(std::move(p), app.opt, std::move(r.physical), std::move(r.filtered), r.penal, r.beta);
        app.status = "Loaded project and saved result " + file;
    } catch (const std::exception& e) {
        app.status = std::string("Could not load the saved result: ") + e.what();
    }
}

// Pull new iterations, preview density and results from the worker thread.
void pollRunner(App& app) {
    Runner& r = *app.runner;
    bool dirty = false, newAnalysis = false;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (r.hist.size() != app.hist.size()) app.hist = r.hist;
        if (r.rhoDirty) { app.rho = r.rho; r.rhoDirty = false; dirty = true; }
        app.runError = r.error.empty() ? app.runError : r.error;
        app.runFinished = r.finished;
        app.phase = r.phase;
        app.runNote = r.note;
        if (!r.stopReason.empty()) app.runMessage = "Finished: " + r.stopReason;
        app.runGpuMB = r.gpuMB;
        if (r.analysisVersion != app.analysisVersion) {
            app.analysisVersion = r.analysisVersion;
            app.caseRows = r.cases;
            app.vonMises = r.vonMises; app.dispMag = r.dispMag;
            app.materialVolume = r.materialVolume; app.massGrams = r.massGrams; app.minSF = r.minSF;
            app.rhoPhys = r.rhoPhys; app.rhoFilt = r.rhoFilt;
            app.resultPenal = r.penal; app.resultBeta = r.beta;
            newAnalysis = true;
        }
        if (r.verifyVersion != app.verifyVersion) {
            app.verifyVersion = r.verifyVersion;
            app.exportedPath = r.exportedPath;
            app.exportTriangles = r.exportTriangles; app.exportOpenEdges = r.exportOpenEdges;
            app.exportVolume = r.exportVolume; app.exportMassPct = r.exportMassPct; app.exportMinSF = r.exportMinSF;
            app.exportPrinted = r.exportPrinted;
            app.orientations = r.orientations;
            app.orientSuggested = r.orientSuggested; app.orientFixed = r.orientFixed; app.exportMinSFAlong = r.exportMinSFAlong;
            app.printDir[0] = r.printDir[0]; app.printDir[1] = r.printDir[1]; app.printLayer = r.printLayer;
            app.plate[0] = r.plate[0]; app.plate[1] = r.plate[1];
            app.buckleFactor = r.buckleFactor; app.strengthSF = r.strengthSF; app.buckleChecked = r.buckleChecked; app.buckleAt = r.buckleAt;
            app.failure[0] = r.failure[0]; app.failure[1] = r.failure[1];
            if (!r.printFiles.empty()) app.printFiles = r.printFiles;
            buildPlateBuffer(app);
            app.verifyRows = r.verifyRows;
            app.haveVerify = true;
            if (app.partRamp.size() != r.partRamp.size()) app.partRamp = r.partRamp; // surface now follows the CAD geometry
            // The views show the final-part model from here on.
            app.vonMises = r.finalVonMises; app.dispMag = r.finalDispMag;
            dirty = dirty || app.haveAnalysis;
        }
    }
    if (newAnalysis) {
        app.haveAnalysis = true;
        app.haveVerify = false;
        app.stressScale = 0;
        app.viewCase = 0;
        for (int c = 0; c < int(app.caseRows.size()); ++c) if (app.caseRows[c].enabled) { app.viewCase = c; break; }
        dirty = true;
    }
    if (dirty) {
        const bool first = !app.haveResult;
        app.haveResult = true;
        buildResultBuffer(app);
        if (first) { app.showResult = true; app.showMesh = false; app.showVoxels = false; }
    }
}

#ifdef _WIN32
bool browseFile(char* out, size_t size, const char* filter) {
    OPENFILENAMEA ofn{};
    char file[1024] = "";
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = filter;
    ofn.lpstrFile = file;
    ofn.nMaxFile = sizeof(file);
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameA(&ofn)) return false;
    std::snprintf(out, size, "%s", file);
    return true;
}
#else
bool browseFile(char*, size_t, const char*) { return false; }
#endif

const char* kindName(ItemKind k) {
    return k == ItemKind::Support ? "Support" : k == ItemKind::Force ? "Force" : k == ItemKind::Pressure ? "Pressure" : k == ItemKind::KeepSolid ? "Keep solid" : "Keep void";
}

// ---------------------------------------------------------------- setup checks

// Everything that changes what the checks would say.
std::string setupSignature(const App& app) {
    std::string sg;
    char b[256];
    std::snprintf(b, sizeof b, "%s|%zu|%u|%g|%g|%d|%g|%d|%g|%g|%d|%g|%g|%g|%g;", app.path.c_str(), app.mesh.tris.size(), app.mesh.numFaces, app.voxelSize,
                  app.opt.volfrac, int(app.opt.formulation), app.opt.complianceLimit, int(app.opt.stressConstraint), app.opt.stressLimit,
                  app.material.yield, int(app.opt.partialVolume), app.faceAngle, app.opt.rmin, app.material.yieldZ, app.material.shearZ);
    sg += b;
    for (const auto& c : app.cases) { sg += c.name; sg += c.enabled ? "+" : "-"; }
    for (const SetupItem& it : app.items) {
        std::snprintf(b, sizeof b, "|%d,%d,%d%d%d,%g,%g,%g,%g,%g:", int(it.kind), it.loadCase, it.fix[0], it.fix[1], it.fix[2], it.force[0], it.force[1],
                      it.force[2], it.pressure, it.depth);
        sg += b;
        for (uint32_t f : it.faces) sg += std::to_string(f) + ",";
    }
    return sg;
}

// Instant checks every frame; the voxel-based ones in the background, 0.4 s after the last edit.
void updateChecks(App& app) {
    if (!app.haveMesh && !app.genMode) { app.quickIssues.clear(); app.fullIssues.clear(); return; }
    const std::string sg = app.genMode ? "G" + genSignature(app, false) + setupSignature(app) : setupSignature(app);
    if (sg != app.sig) {
        app.sig = sg;
        app.sigChangedAt = nowSeconds();
        app.quickIssues = app.genMode ? checkGenerate(currentGen(app)) : quickCheck(currentSetup(app), app.mesh, app.openEdges);
    }
    if (app.fullJob.valid() && app.fullJob.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        app.fullIssues = app.fullJob.get();
        app.fullSig = app.jobSig;
    }
    // The voxel checks only make sense once the instant ones pass, and not during a run.
    if (app.fullJob.valid() || app.runner->active || app.fullSig == app.sig || hasErrors(app.quickIssues)) return;
    if (nowSeconds() - app.sigChangedAt < 0.4) return;
    app.jobSig = app.sig;
    if (app.genMode) {
        const GenerateSetup g = currentGen(app);
        app.fullJob = std::async(std::launch::async, [g]() {
            try { return checkGenerateFull(g); } catch (const std::exception& e) { return std::vector<Issue>{explainError(e.what())}; }
        });
        return;
    }
    const Setup setup = currentSetup(app);
    const TriMesh mesh = app.mesh;
    const bool reuse = app.haveVoxels && app.vox.grid.h == app.voxelSize;
    const VoxelizeResult vox = reuse ? app.vox : VoxelizeResult{};
    app.fullJob = std::async(std::launch::async, [setup, mesh, vox, reuse]() {
        try {
            if (reuse) return fullCheck(setup, mesh, vox);
            VoxelizeOptions o; o.h = setup.voxelSize;
            return fullCheck(setup, mesh, voxelize(mesh, o));
        } catch (const std::exception& e) {
            return std::vector<Issue>{explainError(e.what())};
        }
    });
}

bool checksCurrent(const App& app) { return app.fullSig == app.sig; }

// All issues that apply to the setup as it is now.
std::vector<const Issue*> currentIssues(const App& app) {
    std::vector<const Issue*> v;
    if (!app.gpuIssue.empty()) v.push_back(&app.gpuCard);
    const bool full = checksCurrent(app) && !hasErrors(app.quickIssues);
    for (const Issue& i : app.quickIssues) {
        // The full check's "flies free" card (with the accelerations) replaces the quick one.
        bool superseded = false;
        if (full && i.level == Issue::Tip && i.title.find("treated as a free body") != std::string::npos)
            for (const Issue& f : app.fullIssues) superseded = superseded || (f.loadCase == i.loadCase && f.title.find("flies free") != std::string::npos);
        if (!superseded) v.push_back(&i);
    }
    if (full)
        for (const Issue& i : app.fullIssues) v.push_back(&i);
    std::stable_sort(v.begin(), v.end(), [](const Issue* a, const Issue* b) { return a->level < b->level; });
    return v;
}

// 0 nothing to show, 1 done, 2 warning, 3 error
int stepStatus(const App& app, int step) {
    if (!app.haveMesh && !app.genMode) return 0;
    int worst = 1;
    for (const Issue* i : currentIssues(app)) {
        if (i->step != step) continue;
        if (i->level == Issue::Error) worst = 3;
        else if (i->level == Issue::Warning) worst = std::max(worst, 2);
    }
    if (!app.genMode && step == 4 && worst == 1 && app.items.empty()) return 0;
    if (app.genMode && step == 1 && worst == 1 && app.gen.features.empty()) return 0;
    return worst;
}

// Status mark: a filled circle with a tick, an exclamation mark or a cross (drawn, so it does
// not depend on the font having those glyphs).
void drawMark(ImDrawList* dl, ImVec2 c, float r, int status) {
    if (status <= 0) { dl->AddCircle(c, r, u32(col::muted, 0.7f), 0, S(1.5f)); return; }
    const ImVec4 k = status == 1 ? col::ok : status == 2 ? col::warn : col::err;
    dl->AddCircleFilled(c, r, u32(k));
    const ImU32 w = IM_COL32(20, 22, 28, 255);
    const float t = std::max(1.5f, r * 0.22f);
    if (status == 1) {
        dl->AddLine(ImVec2(c.x - r * 0.45f, c.y + r * 0.02f), ImVec2(c.x - r * 0.1f, c.y + r * 0.38f), w, t);
        dl->AddLine(ImVec2(c.x - r * 0.1f, c.y + r * 0.38f), ImVec2(c.x + r * 0.48f, c.y - r * 0.36f), w, t);
    } else if (status == 2) {
        dl->AddLine(ImVec2(c.x, c.y - r * 0.5f), ImVec2(c.x, c.y + r * 0.12f), w, t);
        dl->AddCircleFilled(ImVec2(c.x, c.y + r * 0.45f), t * 0.6f, w);
    } else {
        dl->AddLine(ImVec2(c.x - r * 0.38f, c.y - r * 0.38f), ImVec2(c.x + r * 0.38f, c.y + r * 0.38f), w, t);
        dl->AddLine(ImVec2(c.x + r * 0.38f, c.y - r * 0.38f), ImVec2(c.x - r * 0.38f, c.y + r * 0.38f), w, t);
    }
}

// A step header with its status mark on the right.
bool stepHeader(const char* label, int status, bool defaultOpen = true) {
    if (gFocusStep >= 0) {
        const int num = (label[0] >= '0' && label[0] <= '9') ? label[0] - '0' : 0;
        ImGui::SetNextItemOpen(num == gFocusStep, ImGuiCond_Always);
    }
    const bool open = ImGui::CollapsingHeader(label, defaultOpen ? ImGuiTreeNodeFlags_DefaultOpen : 0);
    const ImVec2 mn = ImGui::GetItemRectMin(), mx = ImGui::GetItemRectMax();
    const float r = (mx.y - mn.y) * 0.32f;
    drawMark(ImGui::GetWindowDrawList(), ImVec2(mx.x - r - S(8), 0.5f * (mn.y + mx.y)), r, status);
    return open;
}

void boldText(const char* txt, float scale = 1.0f) {
    ImGui::PushFont(gBold, scale == 1.0f ? 0.0f : ImGui::GetStyle().FontSizeBase * scale);
    ImGui::TextWrapped("%s", txt);
    ImGui::PopFont();
}

// One problem as a card: what is wrong, why, how to fix it, and buttons that show where.
// Returns true if the view needs recolouring (faces were selected).
bool drawIssueCard(App& app, const Issue& is, int id) {
    bool recolour = false;
    const ImVec4 k = is.level == Issue::Error ? col::err : is.level == Issue::Warning ? col::warn : col::tip;
    ImGui::PushID(id);
    ImGui::PushID(is.title.c_str()); // a card keeps its layout only while it shows the same issue
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(k.x * 0.16f + 0.10f, k.y * 0.16f + 0.11f, k.z * 0.16f + 0.13f, 1));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(k.x, k.y, k.z, 0.45f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, S(6));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(S(10), S(8)));
    ImGui::BeginChild("card", ImVec2(-FLT_MIN, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float r = S(8);
    drawMark(ImGui::GetWindowDrawList(), ImVec2(p.x + r, p.y + ImGui::GetTextLineHeight() * 0.5f + S(1)), r,
             is.level == Issue::Error ? 3 : is.level == Issue::Warning ? 2 : 1);
    if (is.level == Issue::Tip) {
        // a tip uses an "i" look: redraw the mark in blue
        ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(p.x + r, p.y + ImGui::GetTextLineHeight() * 0.5f + S(1)), r, u32(col::tip));
    }
    ImGui::Indent(2 * r + S(8));
    boldText(is.title.c_str());
    if (!is.detail.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, col::muted);
        ImGui::TextWrapped("%s", is.detail.c_str());
        ImGui::PopStyleColor();
    }
    if (!is.fixes.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, k);
        ImGui::TextUnformatted(is.fixes.size() > 1 ? "How to fix it:" : "How to fix it");
        ImGui::PopStyleColor();
        for (size_t q = 0; q < is.fixes.size(); ++q) {
            if (is.fixes.size() > 1) { ImGui::Text("%zu.", q + 1); ImGui::SameLine(); }
            ImGui::TextWrapped("%s", is.fixes[q].c_str());
        }
    }
    const bool canFaces = !is.faces.empty() && app.haveMesh;
    const bool canCase = is.loadCase >= 0 && is.loadCase < int(app.cases.size());
    if (canFaces || canCase) {
        ImGui::Spacing();
        if (canCase && ImGui::SmallButton(("Go to " + app.cases[is.loadCase].name).c_str())) {
            app.activeCase = is.loadCase;
            app.showMesh = true; app.showResult = false; app.showVoxels = false;
            recolour = true;
        }
        if (canFaces) {
            if (canCase) ImGui::SameLine();
            if (ImGui::SmallButton("Show the faces")) {
                app.selection.clear();
                for (uint32_t f : is.faces) if (f < app.mesh.numFaces && std::find(app.selection.begin(), app.selection.end(), f) == app.selection.end()) app.selection.push_back(f);
                if (canCase) app.activeCase = is.loadCase;
                app.showMesh = true; app.showResult = false; app.showVoxels = false;
                recolour = true;
            }
        }
    }
    ImGui::Unindent(2 * r + S(8));
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
    ImGui::PopID();
    ImGui::PopID();
    ImGui::Spacing();
    return recolour;
}

// What the user should do next, in one line, at the top of the setup panel.
void drawNextStep(App& app) {
    std::string title, line;
    ImVec4 k = col::accent;
    if (app.genMode) {
        bool sup = false, load = false;
        for (const FeatureLoad& l : app.gen.loads) {
            if (l.loadCase != app.activeCase) continue;
            sup = sup || l.kind == FeatureLoad::Support;
        }
        for (int q = 0; q < int(app.gen.features.size()); ++q) load = load || featureLoaded(app, q, app.activeCase);
        const std::string lc = app.cases.empty() ? std::string() : "'" + app.cases[app.activeCase].name + "'";
        const Issue* firstErr = nullptr;
        for (const Issue* i : currentIssues(app)) if (i->level == Issue::Error) { firstErr = i; break; }
        if (app.runner->active || !app.hist.empty()) {
            title = app.runner->active ? "Generating" : "Done";
            line = app.runner->active ? "The part grows into shape in the 3D view. You can pause or stop at any time."
                                      : "See the results on the right; export the part as STL when you are happy with it.";
            k = col::ok;
        } else if (app.gen.features.empty()) { title = "Start here: add the first feature"; line = "Press 'Hole mount', 'Bolt pattern', 'Pad', 'Tube' or 'Block' below and enter where it is (mm)."; }
        else if (!sup && app.gen.masses.empty()) {
            title = "Next: say what holds the part";
            line = "Select a feature (click it, or in the list) and tick 'Fixed support' under 'In load case " + lc +
                   "'. A part that flies free (no supports) needs its masses instead: 'Add a mass' on a feature.";
        }
        else if (!load) { title = "Next: add the load"; line = "Select the feature the load acts on and enter the force (N), a torque (N mm) or a mass under 'In load case " + lc + "'."; }
        else if (firstErr) { title = "Almost there"; line = "Fix the problem marked in red under 'Ready to run?': " + firstErr->title + "."; k = col::err; }
        else if (!checksCurrent(app)) { title = "Checking the setup..."; line = "The voxel model is being checked."; }
        else { title = "Ready to generate"; line = "Check the space around the features (step 2), then press 'Generate part' on the right."; k = col::ok; }
    } else if (!app.haveMesh) { title = "Start here"; line = "Open your part (STEP or STL, in millimetres) with Browse... below."; }
    else {
        bool sup = false, load = false;
        for (const SetupItem& it : app.items) {
            if (it.loadCase != app.activeCase) continue;
            sup = sup || it.kind == ItemKind::Support;
            load = load || it.kind == ItemKind::Force || it.kind == ItemKind::Pressure;
        }
        const std::string lc = app.cases.empty() ? std::string() : "'" + app.cases[app.activeCase].name + "'";
        const auto issues = currentIssues(app);
        const Issue* firstErr = nullptr;
        for (const Issue* i : issues) if (i->level == Issue::Error) { firstErr = i; break; }
        if (app.runner->active || !app.hist.empty()) {
            title = app.runner->active ? "Optimizing" : "Done";
            line = app.runner->active ? "Watch the design form in the 3D view. You can pause or stop at any time."
                                      : "See the results on the right; export the part as STL when you are happy with it.";
            k = col::ok;
        }
        else if (!sup) { title = "Next: hold the part"; line = "Click the faces where the part is bolted or clamped (Ctrl+click for more), then press 'Add support' in step 4 (" + lc + ")."; }
        else if (!load) { title = "Next: add the load"; line = "Click the face(s) where the load acts, enter the force in newtons and press 'Add force' in step 4 (" + lc + ")."; }
        else if (firstErr) { title = "Almost there"; line = "Fix the problem marked in red under 'Ready to run?' on the right: " + firstErr->title + "."; k = col::err; }
        else if (!checksCurrent(app)) { title = "Checking the setup..."; line = "The voxel model is being checked for supports that leave the part free to move."; }
        else { title = "Ready to run"; line = "Choose the voxel size and the goal on the right, then press Run."; k = col::ok; }
    }
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(k.x * 0.18f + 0.09f, k.y * 0.18f + 0.10f, k.z * 0.18f + 0.12f, 1));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(k.x, k.y, k.z, 0.55f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, S(6));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(S(10), S(8)));
    ImGui::BeginChild("next", ImVec2(-FLT_MIN, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
    ImGui::PushStyleColor(ImGuiCol_Text, k);
    boldText(title.c_str(), 1.08f);
    ImGui::PopStyleColor();
    ImGui::TextWrapped("%s", line.c_str());
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
    ImGui::Spacing();
}

// "Ready to run?": the checklist at the top of the Optimize panel.
bool drawChecklist(App& app) {
    bool recolour = false;
    const auto issues = currentIssues(app);
    int nErr = 0, nWarn = 0;
    for (const Issue* i : issues) { nErr += i->level == Issue::Error; nWarn += i->level == Issue::Warning; }
    const int status = nErr ? 3 : (!checksCurrent(app) && !hasErrors(app.quickIssues)) ? 0 : nWarn ? 2 : 1;
    if (stepHeader("Ready to run?", status)) {
        if (nErr == 0 && nWarn == 0 && checksCurrent(app)) {
            ImGui::PushStyleColor(ImGuiCol_Text, col::ok);
            ImGui::TextWrapped("All checks passed: every load case is held and loaded.");
            ImGui::PopStyleColor();
        } else if (nErr) {
            ImGui::PushStyleColor(ImGuiCol_Text, col::err);
            ImGui::TextWrapped("%d problem%s must be fixed before the run can start:", nErr, nErr == 1 ? "" : "s");
            ImGui::PopStyleColor();
        }
        if (!checksCurrent(app) && !hasErrors(app.quickIssues)) {
            ImGui::PushStyleColor(ImGuiCol_Text, col::muted);
            ImGui::TextWrapped(app.runner->active ? "The voxel checks run again when the optimization ends."
                                                  : "Checking the voxel model (supports, separate pieces, keep-solid share)...");
            ImGui::PopStyleColor();
        }
        int id = 0;
        for (const Issue* i : issues) recolour |= drawIssueCard(app, *i, id++);
    }
    return recolour;
}

// ---------------------------------------------------------------- UI: generate mode

// Three numbers in mm with one label.
bool input3(const char* label, double* v, const char* fmt = "%.4g") {
    ImGui::SetNextItemWidth(S(230));
    return ImGui::InputScalarN(label, ImGuiDataType_Double, v, 3, nullptr, nullptr, fmt);
}
bool inputMm(const char* label, double* v, double minV = 0.0) {
    ImGui::SetNextItemWidth(S(110));
    const bool ch = ImGui::InputDouble(label, v, 0, 0, "%.4g");
    if (*v < minV) *v = minV;
    return ch;
}
// Axis presets next to an axis input.
void axisButtons(double* axis, const char* id) {
    ImGui::PushID(id);
    const char* names[6] = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
    for (int q = 0; q < 6; ++q) {
        if (q) ImGui::SameLine(0, S(3));
        if (ImGui::SmallButton(names[q])) { axis[0] = axis[1] = axis[2] = 0; axis[q / 2] = (q % 2) ? -1 : 1; }
    }
    ImGui::PopID();
}

void addFeature(App& app, FeatureKind k) {
    Feature f;
    f.kind = k;
    // Place it next to the existing features so it is visible and does not overlap.
    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    if (!app.gen.features.empty()) { envelopeBox(currentGen(app), lo, hi); f.pos[0] = hi[0] + 10; f.pos[1] = 0.5 * (lo[1] + hi[1]); f.pos[2] = 0.5 * (lo[2] + hi[2]); }
    if (k == FeatureKind::BoltPattern) { f.holeDia = 3.2; f.bossDia = 6.5; f.height = 4; }
    if (k == FeatureKind::Pad) { f.sizeA = 20; f.sizeB = 20; f.height = 3; }
    if (k == FeatureKind::Block) { f.sizeA = 10; f.sizeB = 10; f.height = 10; f.keepClear = false; }
    if (k == FeatureKind::Tube) { f.bossDia = 10; f.holeDia = 0; for (int a = 0; a < 3; ++a) f.end[a] = f.pos[a]; f.end[0] += 40; }
    if (k == FeatureKind::Hook) {
        // A hook over a 15 mm bar along X, 20 mm wide, opening downwards; bears on the top of the bar.
        f.holeDia = 16; f.bossDia = 26; f.arcDeg = 200; f.contactDeg = 120;
        f.axis[0] = 0; f.axis[1] = 0; f.axis[2] = 1;
        f.contactDir[0] = 0; f.contactDir[1] = 0; f.contactDir[2] = 1;
        for (int a = 0; a < 3; ++a) f.end[a] = f.pos[a];
        f.end[0] += 20;
    }
    char nm[64];
    std::snprintf(nm, sizeof nm, "%s %zu", featureKindName(k), app.gen.features.size() + 1);
    f.name = nm;
    app.gen.features.push_back(f);
    app.selFeature = int(app.gen.features.size()) - 1;
    app.selKeepOut = -1;
}

void removeFeature(App& app, int q) {
    app.gen.features.erase(app.gen.features.begin() + q);
    std::vector<FeatureLoad> keep;
    for (FeatureLoad l : app.gen.loads) {
        if (l.feature == q) continue;
        if (l.feature > q) --l.feature;
        keep.push_back(l);
    }
    app.gen.loads = keep;
    std::vector<FeatureMass> keepM;
    for (FeatureMass m : app.gen.masses) {
        if (m.feature == q) continue;
        if (m.feature > q) --m.feature;
        keepM.push_back(m);
    }
    app.gen.masses = keepM;
    if (app.gen.referenceFeature == q) app.gen.referenceFeature = -1;
    else if (app.gen.referenceFeature > q) --app.gen.referenceFeature;
    {
        std::vector<DeflectionLimit> keepD;
        for (DeflectionLimit d : app.gen.deflectionLimits) {
            if (d.feature == q) continue;
            if (d.feature > q) --d.feature;
            keepD.push_back(d);
        }
        app.gen.deflectionLimits = keepD;
    }
    app.selFeature = app.gen.features.empty() ? -1 : std::min(q, int(app.gen.features.size()) - 1);
}

// Editor of the selected feature: shape, and its support / load in the active load case.
void drawFeatureEditor(App& app, Feature& f, int q) {
    ImGui::PushID(q);
    char nm[96];
    std::snprintf(nm, sizeof nm, "%s", f.name.c_str());
    ImGui::SetNextItemWidth(S(230));
    if (ImGui::InputText("name", nm, sizeof nm)) f.name = nm;
    ImGui::TextColored(col::muted, "%s", featureKindName(f.kind));
    if (f.kind == FeatureKind::Tube) {
        input3("start [mm]", f.pos);
        input3("end [mm]", f.end);
        inputMm("outer diameter [mm]", &f.bossDia, 0.1);
        inputMm("inner diameter [mm]", &f.holeDia, 0.0);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("0 = solid rod");
        if (f.holeDia > 0) ImGui::Checkbox("keep the bore open", &f.keepClear);
    } else if (f.kind == FeatureKind::Hook) {
        input3("bar from [mm]", f.pos);
        input3("bar to [mm]", f.end);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Two points on the bar's centre line, the hook's width apart.");
        inputMm("inside diameter [mm]", &f.holeDia, 0.1);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("The bar plus clearance (printed holes come out a little small: + 0.5-1 mm).");
        inputMm("outside diameter [mm]", &f.bossDia, 0.1);
        input3("arc towards", f.axis, "%.3g");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Direction from the bar's centre to the middle of the arc. The opposite side stays open.");
        axisButtons(f.axis, "ax");
        ImGui::SetNextItemWidth(S(110));
        ImGui::InputDouble("wrap [deg]", &f.arcDeg, 10, 30, "%.0f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("How far the arc goes around the bar: about 200 for a hook over a bar, 90 for a saddle leaning on one.");
        f.arcDeg = std::clamp(f.arcDeg, 10.0, 350.0);
        input3("bar bears towards", f.contactDir, "%.3g");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Where on the inside the bar pushes against the part: supports and loads act there.");
        axisButtons(f.contactDir, "cd");
        ImGui::SetNextItemWidth(S(110));
        ImGui::InputDouble("bearing width [deg]", &f.contactDeg, 10, 30, "%.0f");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Width of the bearing zone around 'bar bears towards'; 0 = the whole inside of the arc.");
        f.contactDeg = std::clamp(f.contactDeg, 0.0, 360.0);
        ImGui::Checkbox("keep the bar free", &f.keepClear);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("No material in the bar along its whole length (it continues past the hook).");
    } else {
        input3("centre [mm]", f.pos);
        input3("axis", f.axis, "%.3g");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip(f.kind == FeatureKind::Pad ? "Normal of the pad's face (the side that must stay clear)" :
                                                       f.kind == FeatureKind::Block ? "Direction of the block's height" : "Direction of the hole / bolt");
        axisButtons(f.axis, "ax");
        if (f.kind != FeatureKind::HoleMount) {
            ImGui::SetNextItemWidth(S(110));
            ImGui::InputDouble("rotation about the axis [deg]", &f.angleDeg, 5, 15, "%.3g");
        }
    }
    if (f.kind == FeatureKind::HoleMount || f.kind == FeatureKind::BoltPattern) {
        inputMm("hole diameter [mm]", &f.holeDia, 0.0);
        inputMm("boss diameter [mm]", &f.bossDia, 0.1);
        inputMm("boss height [mm]", &f.height, 0.1);
        if (f.kind == FeatureKind::BoltPattern) {
            int lay = f.circular ? 1 : 0;
            ImGui::SetNextItemWidth(S(150));
            if (ImGui::Combo("layout", &lay, "Rectangle (4 holes)\0Circle\0")) f.circular = lay == 1;
            if (f.circular) {
                inputMm("circle diameter [mm]", &f.circleDia, 0.1);
                ImGui::SetNextItemWidth(S(110));
                ImGui::InputInt("holes", &f.count);
                f.count = std::clamp(f.count, 2, 32);
            } else {
                inputMm("spacing A [mm]", &f.spacingA, 0.1);
                inputMm("spacing B [mm]", &f.spacingB, 0.1);
                ImGui::TextDisabled("e.g. motor 16 x 19, flight stack 30.5 x 30.5");
            }
        }
        ImGui::Checkbox("keep the bolt path clear", &f.keepClear);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("No material where the bolt or screw and its head go.");
        if (f.keepClear) {
            const char* sides[] = {"whole axis (both ways)", "head on the +axis side", "head on the -axis side"};
            int side = f.headSide == 0 ? 0 : f.headSide > 0 ? 1 : 2;
            ImGui::SetNextItemWidth(S(200));
            if (ImGui::Combo("clear zone", &side, sides, 3)) f.headSide = side == 0 ? 0 : side == 1 ? 1 : -1;
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Whole axis: nothing along the hole's axis anywhere in the envelope.\n"
                                  "Head side: only the bolt's own room: the head and the tool on one side,\n"
                                  "the shank (thread into the mating part, or a nut) on the other.");
            if (f.headSide != 0) {
                inputMm("head diameter [mm] (0: 2 x hole)", &f.headDia, 0.0);
                inputMm("head + tool room [mm]", &f.headClear, 0.0);
                inputMm("shank beyond the boss [mm]", &f.shankClear, 0.0);
            }
        }
    } else if (f.kind == FeatureKind::Pad || f.kind == FeatureKind::Block) {
        inputMm("size A [mm]", &f.sizeA, 0.1);
        inputMm("size B [mm]", &f.sizeB, 0.1);
        inputMm(f.kind == FeatureKind::Pad ? "thickness [mm]" : "height [mm]", &f.height, 0.1);
        if (f.kind == FeatureKind::Pad) {
            ImGui::Checkbox("keep the space in front clear", &f.keepClear);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("No material over the face (+axis side): the mating part sits there.");
        }
    }

    // Support and load of this feature in the active load case.
    if (!app.cases.empty()) {
        const int lc = app.activeCase;
        ImGui::SeparatorText(("In load case '" + app.cases[lc].name + "'").c_str());
        FeatureLoad* sup = findLoad(app, q, lc, FeatureLoad::Support);
        bool isSup = sup != nullptr;
        if (ImGui::Checkbox("Fixed support", &isSup)) {
            if (isSup) { FeatureLoad l; l.kind = FeatureLoad::Support; l.feature = q; l.loadCase = lc; app.gen.loads.push_back(l); }
            else app.gen.loads.erase(std::remove_if(app.gen.loads.begin(), app.gen.loads.end(), [&](const FeatureLoad& l) {
                                         return l.feature == q && l.loadCase == lc && l.kind == FeatureLoad::Support; }), app.gen.loads.end());
            sup = findLoad(app, q, lc, FeatureLoad::Support);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("The part is bolted or clamped here: the hole wall (or pad face, tube, block) cannot move.");
        if (sup) {
            ImGui::SameLine(); ImGui::Checkbox("X", &sup->fix[0]);
            ImGui::SameLine(); ImGui::Checkbox("Y", &sup->fix[1]);
            ImGui::SameLine(); ImGui::Checkbox("Z", &sup->fix[2]);
        }
        FeatureLoad* fl = findLoad(app, q, lc, FeatureLoad::Force);
        double F[3] = {0, 0, 0};
        if (fl) for (int a = 0; a < 3; ++a) F[a] = fl->force[a];
        ImGui::SetNextItemWidth(S(230));
        if (ImGui::InputScalarN("force [N]", ImGuiDataType_Double, F, 3, nullptr, nullptr, "%.4g")) {
            if (!fl) { FeatureLoad l; l.kind = FeatureLoad::Force; l.feature = q; l.loadCase = lc; app.gen.loads.push_back(l); fl = &app.gen.loads.back(); }
            for (int a = 0; a < 3; ++a) fl->force[a] = F[a];
            if (F[0] == 0 && F[1] == 0 && F[2] == 0)
                app.gen.loads.erase(std::remove_if(app.gen.loads.begin(), app.gen.loads.end(), [&](const FeatureLoad& l) {
                                        return l.feature == q && l.loadCase == lc && l.kind == FeatureLoad::Force; }), app.gen.loads.end());
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Total force on this feature (Fx, Fy, Fz in newtons; 10 N is about 1 kg).\nIt is spread over the hole wall / face.");
        FeatureLoad* tl = findLoad(app, q, lc, FeatureLoad::Torque);
        double T[3] = {0, 0, 0};
        if (tl) for (int a = 0; a < 3; ++a) T[a] = tl->torque[a];
        ImGui::SetNextItemWidth(S(230));
        if (ImGui::InputScalarN("torque [N mm]", ImGuiDataType_Double, T, 3, nullptr, nullptr, "%.4g")) {
            if (!tl) { FeatureLoad l; l.kind = FeatureLoad::Torque; l.feature = q; l.loadCase = lc; app.gen.loads.push_back(l); tl = &app.gen.loads.back(); }
            for (int a = 0; a < 3; ++a) tl->torque[a] = T[a];
            if (T[0] == 0 && T[1] == 0 && T[2] == 0)
                app.gen.loads.erase(std::remove_if(app.gen.loads.begin(), app.gen.loads.end(), [&](const FeatureLoad& l) {
                                        return l.feature == q && l.loadCase == lc && l.kind == FeatureLoad::Torque; }), app.gen.loads.end());
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Twisting moment on this feature about the X, Y and Z axes (newton-millimetres;\n1 N m = 1000 N mm), right-hand rule: "
                              "thumb along the axis, fingers show the turn.\nE.g. a motor's reaction torque about its shaft. A pure twist: no net force.");
        if (f.kind != FeatureKind::Tube && f.kind != FeatureKind::Hook && ImGui::SmallButton("about the feature axis")) {
            const double l = std::sqrt(f.axis[0] * f.axis[0] + f.axis[1] * f.axis[1] + f.axis[2] * f.axis[2]);
            const double mag = std::sqrt(T[0] * T[0] + T[1] * T[1] + T[2] * T[2]);
            if (l > 0) {
                if (!tl) { FeatureLoad nl; nl.kind = FeatureLoad::Torque; nl.feature = q; nl.loadCase = lc; app.gen.loads.push_back(nl); tl = &app.gen.loads.back(); }
                for (int a = 0; a < 3; ++a) tl->torque[a] = (mag > 0 ? mag : 100.0) * f.axis[a] / l;
            }
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Point the torque along this feature's axis (keeps its size; 100 N mm if none yet).");
        // Deflection limit of this feature in this load case.
        DeflectionLimit* dl = nullptr;
        for (DeflectionLimit& d : app.gen.deflectionLimits) if (d.feature == q && d.loadCase == lc) dl = &d;
        bool hasDl = dl != nullptr;
        if (ImGui::Checkbox("deflection limit", &hasDl)) {
            if (hasDl) {
                DeflectionLimit d; d.feature = q; d.loadCase = lc;
                // Default direction: along the force on this feature, if any.
                if (FeatureLoad* f2 = findLoad(app, q, lc, FeatureLoad::Force)) {
                    const double l = std::sqrt(f2->force[0] * f2->force[0] + f2->force[1] * f2->force[1] + f2->force[2] * f2->force[2]);
                    if (l > 0) { d.anyDirection = false; for (int a = 0; a < 3; ++a) d.dir[a] = f2->force[a] / l; }
                }
                app.gen.deflectionLimits.push_back(d);
            } else {
                app.gen.deflectionLimits.erase(std::remove_if(app.gen.deflectionLimits.begin(), app.gen.deflectionLimits.end(),
                                                              [&](const DeflectionLimit& d) { return d.feature == q && d.loadCase == lc; }), app.gen.deflectionLimits.end());
            }
            dl = nullptr;
            for (DeflectionLimit& d : app.gen.deflectionLimits) if (d.feature == q && d.loadCase == lc) dl = &d;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("How far this feature may move in this load case: the mean movement of its hole wall / face,\n"
                              "relative to the supports (or, for a part without supports, to the reference feature).\n"
                              "Becomes a constraint of the optimization.");
        if (dl) {
            ImGui::SameLine(); ImGui::SetNextItemWidth(S(70));
            ImGui::InputDouble("mm##dl", &dl->limit, 0, 0, "%.3g");
            dl->limit = std::max(dl->limit, 1e-6);
            int mode = dl->anyDirection ? 0 : 1;
            ImGui::SetNextItemWidth(S(150));
            if (ImGui::Combo("measured##dlm", &mode, "in any direction\0along a direction\0")) dl->anyDirection = mode == 0;
            if (!dl->anyDirection) { input3("direction##dld", dl->dir, "%.3g"); axisButtons(dl->dir, "dla"); }
        }
    }

    // Masses carried by this feature (in every load case; the case's g-load pushes them).
    ImGui::SeparatorText("Masses carried here (all load cases)");
    int removeMass = -1;
    for (int mi = 0; mi < int(app.gen.masses.size()); ++mi) {
        FeatureMass& m = app.gen.masses[mi];
        if (m.feature != q) continue;
        ImGui::PushID(5000 + mi);
        char mn[64];
        std::snprintf(mn, sizeof mn, "%s", m.name.c_str());
        ImGui::SetNextItemWidth(S(110));
        if (ImGui::InputText("##mname", mn, sizeof mn)) m.name = mn;
        ImGui::SameLine();
        ImGui::SetNextItemWidth(S(80));
        ImGui::InputDouble("g##grams", &m.grams, 0, 0, "%.4g");
        m.grams = std::max(0.0, m.grams);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Mass in grams (a 2306 motor ~ 32 g, a 4S 1500 mAh pack ~ 180 g).");
        ImGui::SameLine();
        if (ImGui::SmallButton("x")) removeMass = mi;
        input3("offset of its centre [mm]", m.offset);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Where the mass's centre is, relative to the feature's centre.\nAn offset mass also twists the feature.");
        if (!app.cases.empty()) {
            const auto F = massForce(currentGen(app), m, size_t(app.activeCase));
            ImGui::TextColored(col::muted, "  in '%s': %.3g N (%.3g, %.3g, %.3g)", app.cases[app.activeCase].name.c_str(),
                               std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]), F[0], F[1], F[2]);
        }
        ImGui::PopID();
    }
    if (removeMass >= 0) app.gen.masses.erase(app.gen.masses.begin() + removeMass);
    if (ImGui::SmallButton("Add a mass")) {
        FeatureMass m;
        int n = 0;
        for (const FeatureMass& o : app.gen.masses) n += o.feature == q;
        m.name = n ? "Mass " + std::to_string(n + 1) : "Mass";
        m.feature = q;
        m.grams = 50;
        app.gen.masses.push_back(m);
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("A motor, battery, camera... bolted to this feature. Each load case's g-load (step 3)\n"
                                                  "decides how hard it pushes: 1 g down when resting, 5 g for a hard landing.");
    ImGui::Spacing();
    if (ImGui::SmallButton("Duplicate")) {
        Feature c = f;
        c.name += " copy";
        // Tubes and hooks move both ends by the same amount (they used to stretch: sizeA counted for the start only).
        const bool twoEnds = c.kind == FeatureKind::Tube || c.kind == FeatureKind::Hook;
        const double shift = 2 * (twoEnds ? std::max(c.bossDia, 10.0) : std::max({c.bossDia, c.sizeA, 10.0}));
        c.pos[0] += shift;
        if (twoEnds) c.end[0] += shift;
        app.gen.features.push_back(c);
        app.selFeature = int(app.gen.features.size()) - 1;
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Delete")) removeFeature(app, q);
    ImGui::PopID();
}

void drawKeepOutEditor(App& app, KeepOut& k, int q) {
    ImGui::PushID(1000 + q);
    char nm[96];
    std::snprintf(nm, sizeof nm, "%s", k.name.c_str());
    ImGui::SetNextItemWidth(S(230));
    if (ImGui::InputText("name", nm, sizeof nm)) k.name = nm;
    int kind = int(k.kind);
    ImGui::SetNextItemWidth(S(150));
    if (ImGui::Combo("shape", &kind, "Box\0Cylinder\0Sphere\0")) k.kind = KeepOutKind(kind);
    input3("centre [mm]", k.pos);
    if (k.kind != KeepOutKind::Sphere) { input3("axis", k.axis, "%.3g"); axisButtons(k.axis, "kax"); }
    if (k.kind == KeepOutKind::Box) {
        ImGui::SetNextItemWidth(S(110)); ImGui::InputDouble("rotation about the axis [deg]", &k.angleDeg, 5, 15, "%.3g");
        inputMm("size A [mm]", &k.sizeA, 0.1); inputMm("size B [mm]", &k.sizeB, 0.1); inputMm("size along the axis [mm]", &k.sizeC, 0.1);
    } else if (k.kind == KeepOutKind::Cylinder) {
        inputMm("diameter [mm]", &k.sizeA, 0.1); inputMm("length [mm]", &k.sizeC, 0.1);
    } else {
        inputMm("diameter [mm]", &k.sizeA, 0.1);
    }
    if (ImGui::SmallButton("Delete")) { app.gen.keepOuts.erase(app.gen.keepOuts.begin() + q); app.selKeepOut = -1; }
    ImGui::PopID();
}

void drawGenerateWindow(App& app, float height) {
    ImGui::SetNextWindowPos(ImVec2(S(10), S(10)), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(S(440), height - S(10) - S(40)), ImGuiCond_Always);
    ImGui::Begin("Generate a part", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
    drawNextStep(app);

    if (ImGui::CollapsingHeader("Start from a template")) {
        ImGui::TextWrapped("Fills in features, keep-outs, rules and load cases from a few numbers. Replaces the current setup.");
        if (ImGui::TreeNode("Multirotor frame")) {
            QuadTemplate& t = app.quadT;
            ImGui::SetNextItemWidth(S(110)); ImGui::InputInt("motors", &t.motors); t.motors = std::clamp(t.motors, 3, 8);
            inputMm("wheelbase, motor to motor [mm]", &t.wheelbase, 20);
            ImGui::SetNextItemWidth(S(150));
            double mp[2] = {t.motorPatternA, t.motorPatternB};
            if (ImGui::InputScalarN("motor bolt pattern [mm]", ImGuiDataType_Double, mp, 2, nullptr, nullptr, "%.3g")) { t.motorPatternA = mp[0]; t.motorPatternB = mp[1]; }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("16 x 19 for 22xx-23xx motors, 12 x 12 for 14xx, 9 x 9 for 11xx.");
            inputMm("motor screw hole [mm]", &t.motorHole, 0.5);
            inputMm("flight stack pattern [mm]", &t.stackPattern, 5);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Square: 20, 25.5 or 30.5 mm.");
            inputMm("prop diameter [mm]", &t.propDia, 10);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("5 inch = 127 mm, 3 inch = 76 mm.");
            inputMm("plate thickness [mm]", &t.plate, 1);
            ImGui::SetNextItemWidth(S(220));
            double ms[3] = {t.motorMass, t.stackMass, t.batteryMass};
            if (ImGui::InputScalarN("motor / stack / battery [g]", ImGuiDataType_Double, ms, 3, nullptr, nullptr, "%.4g")) { t.motorMass = ms[0]; t.stackMass = ms[1]; t.batteryMass = ms[2]; }
            inputMm("full thrust per motor [N]", &t.thrust, 0);
            inputMm("motor torque [N mm]", &t.motorTorque, 0);
            inputMm("hard landing [g]", &t.landingG, 0);
            inputMm("arm strike [N]", &t.strikeForce, 0);
            if (ImGui::Button("Create the frame setup")) {
                char msg[160];
                std::snprintf(msg, sizeof msg, "Template: %d-motor frame, %.0f mm wheelbase.", t.motors, t.wheelbase);
                enterGenerate(app, withAppDefaults(quadFrameTemplate(t)), msg);
            }
            ImGui::TreePop();
        }
        if (ImGui::TreeNode("Bracket between two bolt patterns")) {
            BracketTemplate& t = app.bracketT;
            input3("bolted pattern centre [mm]", t.posA); input3("its axis", t.axisA, "%.3g");
            input3("loaded pattern centre [mm]", t.posB); input3("its axis##b", t.axisB, "%.3g");
            inputMm("bolted pattern size [mm]", &t.spacingA, 0);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Square pattern; 0 = a single hole.");
            inputMm("loaded pattern size [mm]", &t.spacingB, 0);
            inputMm("screw hole [mm]", &t.hole, 0.5);
            input3("force on the loaded pattern [N]", t.force);
            if (ImGui::Button("Create the bracket setup")) enterGenerate(app, withAppDefaults(bracketTemplate(t)), "Template: bracket between two bolt patterns.");
            ImGui::TreePop();
        }
    }

    if (stepHeader("1. Features the part must have", stepStatus(app, 1))) {
        ImGui::TextColored(col::muted, "Add:");
        const FeatureKind kinds[6] = {FeatureKind::HoleMount, FeatureKind::BoltPattern, FeatureKind::Pad, FeatureKind::Tube, FeatureKind::Block, FeatureKind::Hook};
        const char* labels[6] = {"Hole mount", "Bolt pattern", "Pad", "Tube", "Block", "Hook"};
        for (int q = 0; q < 6; ++q) {
            ImGui::SameLine();
            if (ImGui::SmallButton(labels[q])) addFeature(app, kinds[q]);
        }
        for (int q = 0; q < int(app.gen.features.size()); ++q) {
            const Feature& f = app.gen.features[q];
            bool hasSup = false, hasLoad = false;
            for (const FeatureLoad& l : app.gen.loads)
                if (l.feature == q && l.loadCase == app.activeCase) hasSup = hasSup || l.kind == FeatureLoad::Support;
            hasLoad = featureLoaded(app, q, app.activeCase);
            char line[160];
            std::snprintf(line, sizeof line, "%s   (%s)%s%s##f%d", f.name.c_str(), featureKindName(f.kind), hasSup ? "   support" : "", hasLoad ? "   load" : "", q);
            if (ImGui::Selectable(line, app.selFeature == q)) { app.selFeature = q; app.selKeepOut = -1; }
        }
        if (app.gen.features.empty()) ImGui::TextDisabled("No features yet.");
        if (app.selFeature >= 0 && app.selFeature < int(app.gen.features.size())) {
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.14f, 0.155f, 0.19f, 1));
            ImGui::BeginChild("feat", ImVec2(-FLT_MIN, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
            drawFeatureEditor(app, app.gen.features[app.selFeature], app.selFeature);
            ImGui::EndChild();
            ImGui::PopStyleColor();
        }
    }

    if (stepHeader("2. Space around the features", stepStatus(app, 2))) {
        ImGui::TextWrapped("Material may only be generated inside the box around the features, enlarged by these margins:");
        double uni = app.gen.margin[0];
        bool same = true;
        for (double m : app.gen.margin) same = same && m == uni;
        ImGui::SetNextItemWidth(S(110));
        if (ImGui::InputDouble(same ? "margin, all sides [mm]" : "set all sides [mm]", &uni, 1, 5, "%.3g")) for (double& m : app.gen.margin) m = std::max(0.0, uni);
        if (ImGui::TreeNode("per side")) {
            const char* sides[6] = {"-X [mm]", "+X [mm]", "-Y [mm]", "+Y [mm]", "-Z [mm]", "+Z [mm]"};
            for (int k = 0; k < 6; ++k) {
                if (k % 2) ImGui::SameLine();
                ImGui::SetNextItemWidth(S(80));
                ImGui::InputDouble(sides[k], &app.gen.margin[k], 0, 0, "%.3g");
                app.gen.margin[k] = std::max(0.0, app.gen.margin[k]);
            }
            ImGui::TreePop();
        }
        ImGui::TextColored(col::muted, "Keep-outs (space that must stay empty):");
        ImGui::SameLine();
        if (ImGui::SmallButton("Add keep-out")) {
            KeepOut k;
            double lo[3], hi[3];
            envelopeBox(currentGen(app), lo, hi);
            for (int a = 0; a < 3; ++a) k.pos[a] = 0.5 * (lo[a] + hi[a]);
            char nm[48]; std::snprintf(nm, sizeof nm, "Keep-out %zu", app.gen.keepOuts.size() + 1);
            k.name = nm;
            app.gen.keepOuts.push_back(k);
            app.selKeepOut = int(app.gen.keepOuts.size()) - 1;
        }
        for (int q = 0; q < int(app.gen.keepOuts.size()); ++q) {
            char line[128];
            std::snprintf(line, sizeof line, "%s##k%d", app.gen.keepOuts[q].name.c_str(), q);
            if (ImGui::Selectable(line, app.selKeepOut == q)) app.selKeepOut = app.selKeepOut == q ? -1 : q;
        }
        if (app.selKeepOut >= 0 && app.selKeepOut < int(app.gen.keepOuts.size())) {
            ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.14f, 0.155f, 0.19f, 1));
            ImGui::BeginChild("ko", ImVec2(-FLT_MIN, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY);
            drawKeepOutEditor(app, app.gen.keepOuts[app.selKeepOut], app.selKeepOut);
            ImGui::EndChild();
            ImGui::PopStyleColor();
        }
        ImGui::TextDisabled("Drawn as purple outlines; the envelope is the grey box.");

        // Shape rules (symmetry, flat plate).
        ImGui::SeparatorText("Shape rules (optional)");
        ShapeRules& r = app.gen.rules;
        ImGui::TextColored(col::muted, "Mirror-symmetric across the plane:");
        ImGui::SameLine(); ImGui::Checkbox("X##mx", &r.mirror[0]);
        ImGui::SameLine(); ImGui::Checkbox("Y##my", &r.mirror[1]);
        ImGui::SameLine(); ImGui::Checkbox("Z##mz", &r.mirror[2]);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("'X' = mirror plane normal to X (left = right). Planes pass through the centre below.");
        int foldIdx = std::clamp(r.fold, 1, 8) - 1;
        ImGui::SetNextItemWidth(S(120));
        if (ImGui::Combo("rotational symmetry", &foldIdx, "off\0" "2-fold\0" "3-fold\0" "4-fold\0" "5-fold\0" "6-fold\0" "7-fold\0" "8-fold\0")) r.fold = foldIdx + 1;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("The design repeats N times around an axis through the centre (a quad frame: 4-fold about Z).\n"
                                                      "2- and 4-fold are exact on the voxel grid; other N use the nearest voxel.");
        if (r.fold > 1) {
            ImGui::SameLine(); ImGui::SetNextItemWidth(S(60));
            ImGui::Combo("about##fa", &r.foldAxis, "X\0Y\0Z\0");
        }
        ImGui::Checkbox("flat plate (2.5D), thickness along", &r.flat);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("One outline extruded through the thickness of the envelope: a part that can be\n"
                                                      "laser / water-jet / CNC cut from sheet, or printed flat. Set the thickness with the margins.");
        ImGui::SameLine(); ImGui::SetNextItemWidth(S(60));
        ImGui::Combo("##flax", &r.flatAxis, "X\0Y\0Z\0");
        if (r.mirror[0] || r.mirror[1] || r.mirror[2] || r.fold > 1) {
            ImGui::Checkbox("centre of symmetry = centre of the envelope", &r.autoCentre);
            if (!r.autoCentre) input3("centre [mm]", r.centre);
            else {
                double c[3];
                symmetryCentre(currentGen(app), c);
                for (double& v : c) if (std::abs(v) < 1e-9) v = 0; // round-off
                ImGui::TextDisabled("  (%.4g, %.4g, %.4g) mm", c[0], c[1], c[2]);
            }
        }
    }

    if (stepHeader("3. Load cases and material", stepStatus(app, 3))) {
        int removeCase = -1;
        for (int c = 0; c < int(app.cases.size()); ++c) {
            ImGui::PushID(c);
            if (ImGui::RadioButton("##active", app.activeCase == c)) app.activeCase = c;
            ImGui::SameLine();
            char name[128];
            std::snprintf(name, sizeof(name), "%s", app.cases[c].name.c_str());
            ImGui::SetNextItemWidth(S(140));
            if (ImGui::InputText("##name", name, sizeof(name))) app.cases[c].name = name;
            ImGui::SameLine(); ImGui::SetNextItemWidth(S(60));
            ImGui::InputDouble("weight", &app.cases[c].weight, 0, 0, "%.2f");
            ImGui::SameLine(); ImGui::Checkbox("on", &app.cases[c].enabled);
            if (app.cases.size() > 1) { ImGui::SameLine(); if (ImGui::SmallButton("x")) removeCase = c; }
            if (!app.gen.masses.empty()) {
                app.gen.caseGLoad.resize(app.cases.size(), {0.0, 0.0, -1.0});
                ImGui::Indent(S(28));
                ImGui::SetNextItemWidth(S(170));
                ImGui::InputScalarN("g-load [g]", ImGuiDataType_Double, app.gen.caseGLoad[c].data(), 3, nullptr, nullptr, "%.3g");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Which way, and how hard in g, the masses are pushed in this load case (X, Y, Z).\n"
                                      "Resting on a table (Z up): 0 0 -1.  Hard landing: 0 0 -5.  Sideways crash: 3 0 0.");
                ImGui::SameLine();
                if (ImGui::SmallButton("1 g down")) app.gen.caseGLoad[c] = {0.0, 0.0, -1.0};
                ImGui::Unindent(S(28));
            }
            ImGui::PopID();
        }
        if (removeCase >= 0) {
            app.cases.erase(app.cases.begin() + removeCase);
            if (removeCase < int(app.gen.caseGLoad.size())) app.gen.caseGLoad.erase(app.gen.caseGLoad.begin() + removeCase);
            {
                std::vector<DeflectionLimit> keepD;
                for (DeflectionLimit d : app.gen.deflectionLimits) {
                    if (d.loadCase == removeCase) continue;
                    if (d.loadCase > removeCase) --d.loadCase;
                    keepD.push_back(d);
                }
                app.gen.deflectionLimits = keepD;
            }
            std::vector<FeatureLoad> keep;
            for (FeatureLoad l : app.gen.loads) {
                if (l.loadCase == removeCase) continue;
                if (l.loadCase > removeCase) --l.loadCase;
                keep.push_back(l);
            }
            app.gen.loads = keep;
            app.activeCase = std::min(app.activeCase, int(app.cases.size()) - 1);
        }
        if (ImGui::Button("Add load case")) {
            app.cases.push_back(LoadCaseDef{"Load case " + std::to_string(app.cases.size() + 1), 1.0, true});
            app.activeCase = int(app.cases.size()) - 1;
        }
        // Free bodies: which feature deflections are measured against.
        {
            const GenerateSetup cg = currentGen(app);
            bool anyFree = false;
            for (size_t c = 0; c < app.cases.size(); ++c) anyFree = anyFree || (app.cases[c].enabled && caseIsFree(cg, c));
            if (anyFree && !app.gen.features.empty()) {
                ImGui::SeparatorText("Free bodies (load cases without supports)");
                const int autoRef = [&] { GenerateSetup t = cg; t.referenceFeature = -1; return referenceFeatureOf(t); }();
                const std::string autoLabel = "Automatic: " + app.gen.features[autoRef].name;
                const std::string cur = app.gen.referenceFeature >= 0 && app.gen.referenceFeature < int(app.gen.features.size())
                                            ? app.gen.features[app.gen.referenceFeature].name : autoLabel;
                ImGui::SetNextItemWidth(S(220));
                if (ImGui::BeginCombo("deflections relative to", cur.c_str())) {
                    if (ImGui::Selectable(autoLabel.c_str(), app.gen.referenceFeature < 0)) app.gen.referenceFeature = -1;
                    for (int q = 0; q < int(app.gen.features.size()); ++q) {
                        ImGui::PushID(q);
                        if (ImGui::Selectable(app.gen.features[q].name.c_str(), app.gen.referenceFeature == q)) app.gen.referenceFeature = q;
                        ImGui::PopID();
                    }
                    ImGui::EndCombo();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("A part held by nothing (a frame in flight) is balanced by the inertia of its masses.\n"
                                      "Its deflections are measured against this feature (automatic: the one carrying the most mass).");
            }
        }
        ImGui::TextDisabled(app.gen.masses.empty() ? "The dot marks the active case: the support, force and torque\nfields of a feature edit that case."
                                                    : "The dot marks the active case: the support, force and torque\nfields of a feature edit that case. The g-load pushes the masses.");
        const auto& lib = materialLibrary();
        ImGui::SetNextItemWidth(S(200));
        if (ImGui::BeginCombo("material", app.material.name.c_str())) {
            for (int i = 0; i < int(lib.size()); ++i)
                if (ImGui::Selectable(lib[i].name.c_str(), i == app.materialIndex)) { app.materialIndex = i; app.material = lib[i]; }
            ImGui::EndCombo();
        }
        ImGui::SetNextItemWidth(S(110)); ImGui::InputDouble("E [MPa]", &app.material.E, 0, 0, "%.0f"); ImGui::SameLine();
        ImGui::SetNextItemWidth(S(110)); ImGui::InputDouble("yield [MPa]", &app.material.yield, 0, 0, "%.0f");
    }

    if (ImGui::CollapsingHeader("Project file (save / open)")) {
        ImGui::SetNextItemWidth(-1);
        ImGui::InputText("##gproj", app.genPath, sizeof(app.genPath));
        if (ImGui::Button("Save project") && app.genPath[0]) {
            try { saveGenerate(app.genPath, currentGen(app)); app.status = std::string("Saved ") + app.genPath; app.haveLoadIssue = false; }
            catch (const std::exception& e) { app.loadIssue = explainError(e.what()); app.haveLoadIssue = true; }
        }
        ImGui::SameLine();
        if (ImGui::Button("Open project...") && browseFile(app.genPath, sizeof(app.genPath), "Project (*.json)\0*.json\0All files\0*.*\0"))
            loadProject(app, app.genPath);
        if (app.haveLoadIssue) drawIssueCard(app, app.loadIssue, 9400);
        if (!app.status.empty()) ImGui::TextColored(col::muted, "%s", app.status.c_str());
    }
    ImGui::Spacing();
    if (ImGui::SmallButton("Back to optimizing an existing part")) { leaveGenerate(app); app.status.clear(); }
    ImGui::End();
}

// ---------------------------------------------------------------- UI

void drawSetupWindow(App& app, float height) {
    if (app.genMode) { drawGenerateWindow(app, height); return; }
    ImGui::SetNextWindowPos(ImVec2(S(10), S(10)), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(S(440), height - S(10) - S(40)), ImGuiCond_Always);
    ImGui::Begin("Setup", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
    bool recolour = false;
    drawNextStep(app);

    if (stepHeader("1. Geometry", stepStatus(app, 1))) {
        ImGui::SetNextItemWidth(-90);
        ImGui::InputText("##path", app.pathInput, sizeof(app.pathInput));
        ImGui::SameLine();
        if (ImGui::Button("Browse...") && browseFile(app.pathInput, sizeof(app.pathInput), "Geometry (*.stl;*.step;*.stp)\0*.stl;*.step;*.stp\0All files\0*.*\0"))
            loadFile(app, app.pathInput);
        if (ImGui::Button("Load") && app.pathInput[0]) loadFile(app, app.pathInput);
        ImGui::SameLine();
        ImGui::TextDisabled(haveSTEPSupport() ? "STL, STEP" : "STL only (built without OpenCASCADE)");
        if (app.haveLoadIssue) recolour |= drawIssueCard(app, app.loadIssue, 9000);
        if (!app.status.empty()) { ImGui::PushStyleColor(ImGuiCol_Text, col::muted); ImGui::TextWrapped("%s", app.status.c_str()); ImGui::PopStyleColor(); }
        if (app.haveMesh) {
            ImGui::Text("%zu triangles, %u faces", app.mesh.tris.size(), app.mesh.numFaces);
            ImGui::Text("Size: %.3f x %.3f x %.3f mm", app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]);
            ImGui::Text("Volume: %.4g mm^3   area: %.4g mm^2", app.meshVolume, app.meshArea);
            if (app.openEdges) ImGui::TextColored(col::warn, "Not watertight: %zu open edges (see 'Ready to run?').", app.openEdges);
            else ImGui::TextColored(col::ok, "Watertight surface");
            if (!app.isStep) {
                ImGui::SetNextItemWidth(S(120));
                ImGui::InputDouble("face angle [deg]", &app.faceAngle, 5, 10, "%.0f");
                app.faceAngle = std::clamp(app.faceAngle, 1.0, 89.0);
                ImGui::SameLine();
                if (ImGui::Button("Regroup faces")) {
                    refreshFaces(app);
                    if (!app.items.empty()) app.status = "Faces regrouped: existing supports/forces were removed (face numbers changed).";
                    app.items.clear();
                    recolour = true;
                }
                ImGui::TextDisabled("STL has no faces: neighbouring triangles whose normals\ndiffer by less than this angle form one face.");
            }
        }
    }
    if (!app.haveMesh) { ImGui::End(); return; }

    if (stepHeader("2. Material", stepStatus(app, 2))) {
        const auto& lib = materialLibrary();
        ImGui::SetNextItemWidth(S(200));
        if (ImGui::BeginCombo("##mat", app.material.name.c_str())) {
            for (int i = 0; i < int(lib.size()); ++i)
                if (ImGui::Selectable(lib[i].name.c_str(), i == app.materialIndex)) { app.materialIndex = i; app.material = lib[i]; }
            ImGui::EndCombo();
        }
        ImGui::SetNextItemWidth(S(110)); ImGui::InputDouble("E [MPa]", &app.material.E, 0, 0, "%.0f"); ImGui::SameLine();
        ImGui::SetNextItemWidth(S(70)); ImGui::InputDouble("nu [-]", &app.material.nu, 0, 0, "%.2f");
        ImGui::SetNextItemWidth(S(110)); ImGui::InputDouble("yield [MPa]", &app.material.yield, 0, 0, "%.0f"); ImGui::SameLine();
        ImGui::SetNextItemWidth(S(70)); ImGui::InputDouble("g/cm^3", &app.material.density, 0, 0, "%.2f");
        app.material.E = std::max(app.material.E, 1e-6);
        app.material.nu = std::clamp(app.material.nu, 0.0, 0.49);
        ImGui::SetNextItemWidth(S(110)); ImGui::InputDouble("walls [mm]", &app.material.printWall, 0, 0, "%.2f"); ImGui::SameLine();
        {
            double pct = 100 * app.material.printInfill;
            ImGui::SetNextItemWidth(S(70));
            if (ImGui::InputDouble("infill [%]", &pct, 0, 0, "%.0f")) app.material.printInfill = std::clamp(pct, 0.0, 100.0) / 100;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Slicer settings, used only for the printed-mass estimate of the final part.\n"
                              "'walls': solid shell thickness, perimeters x line width (2 x 0.4 mm = 0.8).\n"
                              "The strength results assume solid material.");
        app.material.printWall = std::max(app.material.printWall, 0.0);
        ImGui::SetNextItemWidth(S(110)); ImGui::InputDouble("across layers [MPa]", &app.material.yieldZ, 0, 0, "%.0f"); ImGui::SameLine();
        ImGui::SetNextItemWidth(S(70)); ImGui::InputDouble("shear [MPa]", &app.material.shearZ, 0, 0, "%.1f");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Printed parts (FDM) are weaker across their layers. 'across layers': tensile strength\n"
                              "pulling the layers apart; 'shear': strength of the bond between layers (0: across / sqrt 3).\n"
                              "With 'across layers' 0 the yield strength holds in every direction. Otherwise 'yield' is\n"
                              "the strength along the layers and the final part is checked for every print orientation.");
        app.material.yieldZ = std::max(app.material.yieldZ, 0.0);
        app.material.shearZ = std::max(app.material.shearZ, 0.0);
        ImGui::TextDisabled(app.material.layerAware() ? "Stiffness isotropic, strength layer-aware, 100 %% infill. Values are editable."
                                                      : "Isotropic, 100 %% infill assumed. Values are editable.");
    }

    if (stepHeader("3. Load cases", stepStatus(app, 3))) {
        int removeCase = -1;
        for (int c = 0; c < int(app.cases.size()); ++c) {
            ImGui::PushID(c);
            if (ImGui::RadioButton("##active", app.activeCase == c)) { app.activeCase = c; recolour = true; }
            ImGui::SameLine();
            char name[128];
            std::snprintf(name, sizeof(name), "%s", app.cases[c].name.c_str());
            ImGui::SetNextItemWidth(S(130));
            if (ImGui::InputText("##name", name, sizeof(name))) app.cases[c].name = name;
            ImGui::SameLine(); ImGui::SetNextItemWidth(S(60));
            ImGui::InputDouble("weight", &app.cases[c].weight, 0, 0, "%.2f");
            ImGui::SameLine(); ImGui::Checkbox("on", &app.cases[c].enabled);
            if (app.cases.size() > 1) { ImGui::SameLine(); if (ImGui::SmallButton("x")) removeCase = c; }
            ImGui::PopID();
        }
        if (removeCase >= 0) {
            app.cases.erase(app.cases.begin() + removeCase);
            for (size_t q = app.items.size(); q-- > 0;) {
                SetupItem& it = app.items[q];
                if (!isLoadCaseItem(it.kind)) continue;
                if (it.loadCase == removeCase) app.items.erase(app.items.begin() + q);
                else if (it.loadCase > removeCase) --it.loadCase;
            }
            app.activeCase = std::min(app.activeCase, int(app.cases.size()) - 1);
            recolour = true;
        }
        if (ImGui::Button("Add load case")) {
            app.cases.push_back(LoadCaseDef{"Load case " + std::to_string(app.cases.size() + 1), 1.0, true});
            app.activeCase = int(app.cases.size()) - 1;
            recolour = true;
        }
        ImGui::TextDisabled("A load case is one situation the part must survive (e.g. 'pulled',\n'pushed sideways'). The dot marks the active case: new supports and\nloads go to it, and only its supports and loads are drawn.");
    }

    if (stepHeader("4. Supports, forces, regions", stepStatus(app, 4))) {
        if (!app.cases.empty()) {
            ImGui::TextColored(col::muted, "Adding to load case:");
            ImGui::SameLine();
            ImGui::TextColored(col::accent, "%s", app.cases[app.activeCase].name.c_str());
        }
        double selArea = 0, n[3] = {0, 0, 0};
        for (uint32_t f : app.selection) {
            selArea += app.faces[f].area;
            for (int a = 0; a < 3; ++a) n[a] += app.faces[f].normal[a] * app.faces[f].area;
        }
        const double nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        const bool flat = selArea > 0 && nl > 0.3 * selArea;
        if (app.selection.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1), "Click a face of the part in the 3D view to select it.");
            ImGui::TextDisabled("Ctrl+click adds or removes a face.\nClick empty space to clear the selection.");
        } else {
            ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1), "%zu face(s) selected, %.4g mm^2", app.selection.size(), selArea);
            ImGui::SameLine();
            if (ImGui::SmallButton("clear")) { app.selection.clear(); recolour = true; }
        }
        ImGui::BeginDisabled(app.selection.empty());
        ImGui::Checkbox("also keep these faces solid, depth [mm]", &app.alsoKeepSolid);
        ImGui::SameLine(); ImGui::SetNextItemWidth(S(70));
        ImGui::InputDouble("##depth", &app.keepDepth, 0, 0, "%.2f");
        app.keepDepth = std::max(app.keepDepth, 0.0);
        auto addKeep = [&](ItemKind k) {
            SetupItem it; it.kind = k; it.faces = app.selection; it.depth = app.keepDepth;
            app.items.push_back(it);
        };

        ImGui::SeparatorText("Fixed support (where the part is held)");
        ImGui::Checkbox("X", &app.fix[0]); ImGui::SameLine(); ImGui::Checkbox("Y", &app.fix[1]); ImGui::SameLine(); ImGui::Checkbox("Z", &app.fix[2]);
        ImGui::SameLine();
        if (ImGui::Button("Add support") && (app.fix[0] || app.fix[1] || app.fix[2])) {
            SetupItem it; it.kind = ItemKind::Support; it.faces = app.selection; it.loadCase = app.activeCase;
            for (int a = 0; a < 3; ++a) it.fix[a] = app.fix[a];
            app.items.push_back(it);
            if (app.alsoKeepSolid) addKeep(ItemKind::KeepSolid);
            app.selection.clear(); recolour = true;
        }

        ImGui::SeparatorText("Force (total over the selected faces, in newtons)");
        ImGui::RadioButton("vector", &app.forceMode, 0); ImGui::SameLine();
        ImGui::RadioButton("push on face", &app.forceMode, 1); ImGui::SameLine();
        ImGui::RadioButton("pull on face", &app.forceMode, 2);
        double F[3] = {app.forceVec[0], app.forceVec[1], app.forceVec[2]};
        bool forceOk = true;
        if (app.forceMode == 0) {
            ImGui::SetNextItemWidth(S(260));
            ImGui::InputScalarN("Fx, Fy, Fz [N]", ImGuiDataType_Double, app.forceVec, 3, nullptr, nullptr, "%.3g");
        } else {
            ImGui::SetNextItemWidth(S(110));
            ImGui::InputDouble("magnitude [N]", &app.forceMag, 0, 0, "%.4g");
            if (flat) {
                const double sgn = app.forceMode == 1 ? -1.0 : 1.0;
                for (int a = 0; a < 3; ++a) F[a] = sgn * app.forceMag * n[a] / nl;
                ImGui::TextDisabled("= (%.3g, %.3g, %.3g) N", F[0], F[1], F[2]);
            } else if (!app.selection.empty()) {
                forceOk = false;
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.2f, 1), "Selection has no single normal (e.g. a hole):\nuse a vector instead.");
            }
        }
        ImGui::BeginDisabled(!forceOk);
        if (ImGui::Button("Add force") && (F[0] != 0 || F[1] != 0 || F[2] != 0)) {
            SetupItem it; it.kind = ItemKind::Force; it.faces = app.selection; it.loadCase = app.activeCase;
            for (int a = 0; a < 3; ++a) it.force[a] = F[a];
            app.items.push_back(it);
            if (app.alsoKeepSolid) addKeep(ItemKind::KeepSolid);
            app.selection.clear(); recolour = true;
        }
        ImGui::EndDisabled();
        ImGui::SetNextItemWidth(S(110));
        ImGui::InputDouble("pressure [MPa]", &app.pressure, 0, 0, "%.4g");
        ImGui::SameLine();
        if (ImGui::Button("Add pressure") && app.pressure != 0) {
            SetupItem it; it.kind = ItemKind::Pressure; it.faces = app.selection; it.loadCase = app.activeCase; it.pressure = app.pressure;
            app.items.push_back(it);
            if (app.alsoKeepSolid) addKeep(ItemKind::KeepSolid);
            app.selection.clear(); recolour = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Normal to every selected face, positive pushes on it\n(1 MPa = 1 N/mm^2; works on holes and curved faces).");

        ImGui::SeparatorText("Regions (use the depth above)");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Keep solid: material that must stay (around bolt holes, mating faces).\nKeep void: space that must stay empty (clearance for other parts).");
        if (ImGui::Button("Keep solid")) { addKeep(ItemKind::KeepSolid); app.selection.clear(); recolour = true; }
        ImGui::SameLine();
        if (ImGui::Button("Keep void")) { addKeep(ItemKind::KeepVoid); app.selection.clear(); recolour = true; }
        ImGui::EndDisabled();

        ImGui::SeparatorText("Defined");
        int removeItem = -1;
        for (int q = 0; q < int(app.items.size()); ++q) {
            const SetupItem& it = app.items[q];
            ImGui::PushID(1000 + q);
            const float* c = it.kind == ItemKind::Support ? kColSupport : (it.kind == ItemKind::Force || it.kind == ItemKind::Pressure) ? kColForce : it.kind == ItemKind::KeepSolid ? kColSolid : kColVoid;
            ImGui::ColorButton("##c", ImVec4(c[0], c[1], c[2], 1), ImGuiColorEditFlags_NoTooltip, ImVec2(12, 12));
            ImGui::SameLine();
            char line[256];
            if (it.kind == ItemKind::Support)
                std::snprintf(line, sizeof(line), "Support %s%s%s, %zu face(s) [%s]", it.fix[0] ? "X" : "", it.fix[1] ? "Y" : "", it.fix[2] ? "Z" : "", it.faces.size(), app.cases[it.loadCase].name.c_str());
            else if (it.kind == ItemKind::Force)
                std::snprintf(line, sizeof(line), "Force (%.3g, %.3g, %.3g) N, %zu face(s) [%s]", it.force[0], it.force[1], it.force[2], it.faces.size(), app.cases[it.loadCase].name.c_str());
            else if (it.kind == ItemKind::Pressure)
                std::snprintf(line, sizeof(line), "Pressure %.4g MPa, %zu face(s) [%s]", it.pressure, it.faces.size(), app.cases[it.loadCase].name.c_str());
            else
                std::snprintf(line, sizeof(line), "%s %.3g mm deep, %zu face(s)", kindName(it.kind), it.depth, it.faces.size());
            ImGui::TextUnformatted(line);
            ImGui::SameLine();
            if (ImGui::SmallButton("show")) { app.selection = it.faces; recolour = true; }
            ImGui::SameLine();
            if (ImGui::SmallButton("x")) removeItem = q;
            ImGui::PopID();
        }
        if (app.items.empty()) ImGui::TextDisabled("Nothing yet: start with a support, then a force.");
        if (removeItem >= 0) { app.items.erase(app.items.begin() + removeItem); recolour = true; }
    }

    if (ImGui::CollapsingHeader("Project file (save / open)")) {
        ImGui::SetNextItemWidth(-1);
        ImGui::InputText("##proj", app.projectPath, sizeof(app.projectPath));
        if (ImGui::Button("Save project") && app.projectPath[0]) {
            saveProjectFiles(app, app.projectPath);
        }
        ImGui::SameLine();
        if (ImGui::Button("Open project...") && browseFile(app.projectPath, sizeof(app.projectPath), "Project (*.json)\0*.json\0All files\0*.*\0"))
            loadProject(app, app.projectPath);
    }
    if (recolour) buildMeshBuffers(app);
    ImGui::End();
}

void drawRunWindow(App& app, float width, float height) {
    ImGui::SetNextWindowPos(ImVec2(width - S(420) - S(10), S(10)), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(S(420), height - S(10) - S(40)), ImGuiCond_Always);
    ImGui::Begin("Optimize", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
    const bool running = app.runner->active;
    if (drawChecklist(app)) buildMeshBuffers(app);

    const int vStep = app.genMode ? 4 : 5, oStep = app.genMode ? 5 : 6;
    if (stepHeader(app.genMode ? "4. Voxel grid" : "5. Voxel grid", stepStatus(app, vStep))) {
        ImGui::SetNextItemWidth(S(120));
        ImGui::InputDouble("voxel size [mm]", &app.voxelSize, 0.05, 0.5, "%.4g");
        app.voxelSize = std::max(app.voxelSize, 1e-6);
        try {
            VoxelizeOptions o; o.h = app.genMode ? effectiveVoxelSize(currentGen(app)) : app.voxelSize;
            int pad = 0;
            Grid g;
            if (app.genMode) { double lo[3], hi[3]; envelopeBox(currentGen(app), lo, hi); g = voxelGridForBox(lo, hi, o, &pad); }
            else g = voxelGridFor(app.mesh, o, &pad);
            int nCases = 0;
            for (const auto& c : app.cases) nCases += c.enabled;
            const size_t partVox = size_t(app.meshVolume / (o.h * o.h * o.h));
            const int mmaM = 1 + (app.opt.stressConstraint ? std::max(1, nCases) : 0);
            // Exact once the voxels at this size exist, estimated from the part volume before.
            const bool exact = app.haveVoxels && app.vox.grid.nx == g.nx && app.vox.grid.ny == g.ny && app.vox.grid.nz == g.nz && app.vox.grid.h == g.h;
            const double mb = estimateGpuBytes(g, std::max(1, nCases), exact ? &app.vox.cls : nullptr, partVox, mmaM) / 1048576.0;
            ImGui::Text("Grid %d x %d x %d = %.2f M voxels", g.nx, g.ny, g.nz, g.numElems() / 1e6);
            if (app.genMode) ImGui::Text("Envelope: up to %.2f M voxels to design", g.numElems() / 1e6);
            else ImGui::Text("Part: about %.2f M voxels", app.meshVolume / (o.h * o.h * o.h) / 1e6);
            const ImVec4 col = mb > 3500 ? ImVec4(1, 0.3f, 0.3f, 1) : (mb > 2500 ? ImVec4(1, 0.75f, 0.2f, 1) : ImVec4(0.8f, 0.8f, 0.8f, 1));
            ImGui::TextColored(col, "GPU memory: ~%.0f MB (+ ~400 MB CUDA)%s", mb, exact ? "" : ", estimate");
            if (mb > 3500) ImGui::TextColored(col, "Over the 4 GB budget: increase the voxel size.");
            const double thin = std::min({app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]}) / o.h;
            if (thin < 4 && !app.genMode) ImGui::TextColored(col::warn, "Thinnest dimension is %.1f voxels; bending needs\nabout 4 or more. Use a smaller voxel size.", thin);
            ImGui::TextDisabled("Smaller voxels: finer detail, more memory and time\n(half the size = 8x the voxels).");
        } catch (const std::exception& e) {
            drawIssueCard(app, explainError(e.what()), 9100);
        }
        if (!app.genMode && ImGui::Button("Preview voxels")) { if (doVoxelize(app)) { app.showVoxels = true; app.showMesh = false; app.showResult = false; } }
        if (app.genMode) {
            ImGui::SetNextItemWidth(S(110));
            ImGui::SliderInt("export detail", &app.gen.exportUpsample, 1, 3, "%dx");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("The exported surface is built at voxel size / this:\nsmoother, at the cost of a larger STL.");
        }
        if (app.haveVoxels)
            ImGui::Text("%zu part voxels, volume %+.2f %% vs mesh", app.vox.inside, 100 * (app.vox.voxelVolume - app.vox.meshVolume) / app.vox.meshVolume);
    }

    if (stepHeader(app.genMode ? "5. Goal and limits" : "6. Optimization", stepStatus(app, oStep))) {
        ImGui::BeginDisabled(running);
        int formIdx = app.opt.formulation == Formulation::MinVolume ? 1 : 0;
        ImGui::SetNextItemWidth(S(220));
        if (ImGui::Combo("goal", &formIdx, "Stiffest part at a given volume\0Lightest part within limits\0")) {
            app.opt.formulation = formIdx == 1 ? Formulation::MinVolume : Formulation::MinCompliance;
            if (formIdx == 1) { app.opt.optimizer = OptimizerKind::MMA; app.opt.betaMax = 32.0; }
            if (formIdx == 1 && !app.opt.stressConstraint && !(app.opt.complianceLimit > 0) && !(app.genMode && !app.gen.deflectionLimits.empty()))
                app.opt.stressConstraint = true;
        }
        const bool minVol = app.opt.formulation == Formulation::MinVolume;
        if (app.genMode) {
            // Lightest part that is strong enough. Stiffness goal: the volume fraction is searched
            // (the volume field becomes the first guess). Lightest-part goal: a stress limit.
            bool useSF = app.opt.safetyFactor > 0;
            if (ImGui::Checkbox("required safety factor", &useSF)) {
                app.opt.safetyFactor = useSF ? 2.0 : 0.0;
                if (useSF && minVol) app.opt.stressConstraint = true;
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("The lightest part whose final-part safety factor (yield / peak stress away from\n"
                                  "supports and loads) reaches this. If the first run misses it, the program runs\n"
                                  "again with a corrected stress limit (at most twice).");
            if (useSF) {
                ImGui::SameLine(); ImGui::SetNextItemWidth(S(70));
                ImGui::InputDouble("##sf", &app.opt.safetyFactor, 0, 0, "%.2f");
                app.opt.safetyFactor = std::clamp(app.opt.safetyFactor, 1.0, 20.0);
                if (app.material.yield > 0 && minVol) {
                    app.opt.stressConstraint = true;
                    app.opt.stressLimit = app.material.yield / app.opt.safetyFactor;
                    ImGui::TextDisabled("= stress limit %.3g MPa (yield %.3g MPa)", app.opt.stressLimit, app.material.yield);
                } else if (app.material.yield > 0) {
                    ImGui::TextDisabled("The volume fraction below is the first guess; runs are repeated\n"
                                        "until the lightest part meeting the safety factor is found\n"
                                        "(strength and buckling both count).");
                } else {
                    ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "The material has no yield strength (step 2).");
                }
            }
        }
        if (!minVol) {
            ImGui::SetNextItemWidth(S(120));
            ImGui::InputDouble("volume fraction [-]", &app.opt.volfrac, 0.05, 0.1, "%.2f");
            app.opt.volfrac = std::clamp(app.opt.volfrac, app.genMode && app.gen.volfracOfFreeSpace ? 0.005 : 0.02, 1.0);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip(app.genMode && app.gen.volfracOfFreeSpace
                                      ? "Share of the free space around the features that the generated material may fill,\n"
                                        "e.g. 0.10 = 10 %%. The features are always full and are not counted."
                                      : "Share of the part's volume the result may use, e.g. 0.40 = 40 %% of the material.");
            if (app.genMode) {
                ImGui::SameLine();
                ImGui::Checkbox("of the free space", &app.gen.volfracOfFreeSpace);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("On: the volume fraction counts only the room around the features (they are always full).\n"
                                      "Off: it counts the whole envelope, features included (older project files).");
            }
            if (app.genMode) {
                bool useG = app.gen.massBudget > 0;
                if (ImGui::Checkbox("budget in grams instead", &useG)) app.gen.massBudget = useG ? 20.0 : 0.0;
                if (useG) {
                    ImGui::SameLine(); ImGui::SetNextItemWidth(S(80));
                    ImGui::InputDouble("[g]", &app.gen.massBudget, 0, 0, "%.4g");
                    app.gen.massBudget = std::max(app.gen.massBudget, 0.01);
                    if (app.material.density > 0) {
                        double lo[3], hi[3];
                        envelopeBox(currentGen(app), lo, hi);
                        const double env = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
                        ImGui::TextDisabled("%.4g g of %s = %.4g mm^3, about %.1f %% of the envelope\n(the volume fraction above is not used).", app.gen.massBudget,
                                            app.material.name.c_str(), app.gen.massBudget * 1000 / app.material.density,
                                            100 * app.gen.massBudget * 1000 / app.material.density / env);
                    } else ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "The material needs a density for a budget in grams.");
                }
            }
        } else {
            ImGui::TextDisabled(app.genMode ? "Minimizes material, starting from the full space,\nsubject to the stress limit, a compliance limit and/or\nthe features' deflection limits (step 1)."
                                            : "Minimizes material, starting from the full part,\nsubject to the stress limit and/or a compliance\nlimit (one or both must be set below).");
            bool useC = app.opt.complianceLimit > 0;
            if (ImGui::Checkbox("compliance limit", &useC)) app.opt.complianceLimit = useC ? 1.0 : 0.0;
            if (useC) {
                ImGui::SameLine(); ImGui::SetNextItemWidth(S(90));
                ImGui::InputDouble("[N mm]", &app.opt.complianceLimit, 0, 0, "%.4g");
                app.opt.complianceLimit = std::max(app.opt.complianceLimit, 1e-12);
                ImGui::TextDisabled("Per load case. Compliance = work done by the load;\nfor one point force F it is F x deflection.");
            }
        }
        ImGui::SetNextItemWidth(S(120));
        ImGui::InputDouble("filter radius [mm]", &app.opt.rmin, 0.1, 1.0, "%.3g");
        app.opt.rmin = std::max(app.opt.rmin, 0.0);
        ImGui::SameLine(); ImGui::TextDisabled("= %.1f voxels", app.opt.rmin / (app.genMode ? effectiveVoxelSize(currentGen(app)) : app.voxelSize));
        if (app.opt.rmin < 1.5 * app.voxelSize && !(app.opt.minThickness > 0)) ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "Below 1.5 voxels the filter does little;\n2 or more keeps members resolvable.");
        if (app.opt.minThickness > 0 && app.genMode && app.opt.minThickness / 3.0 < app.voxelSize)
            ImGui::TextColored(col::muted, "Voxels refined to %.3g mm for the %.3g mm minimum\n(a member spans at least three voxels).", app.opt.minThickness / 3.0, app.opt.minThickness);
        else if (app.opt.minThickness > 0 && !app.genMode && app.opt.minThickness / 3.0 < app.voxelSize)
            ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "For a %.3g mm minimum use voxels of %.3g mm or less (step 3).", app.opt.minThickness, app.opt.minThickness / 3.0);
        // Manufacturing rules (THEORY 17.11-17.12).
        {
            bool useMin = app.opt.minThickness > 0;
            if (ImGui::Checkbox("minimum member thickness", &useMin)) {
                app.opt.minThickness = useMin ? 2.0 : 0.0;
                if (useMin) { app.opt.optimizer = OptimizerKind::MMA; if (!(app.opt.betaMax > 0)) app.opt.betaMax = 32.0; app.opt.robust = false; }
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("No member of the generated material thinner than this (THEORY 17.17): a constraint of the\n"
                                  "optimization, checked on the exported part. The filter radius is set to it, and the voxel\n"
                                  "size to at most a third of it. Features are kept as placed (thin ones get a warning).");
            if (useMin) {
                ImGui::SameLine(); ImGui::SetNextItemWidth(S(70));
                ImGui::InputDouble("[mm]##minth", &app.opt.minThickness, 0, 0, "%.3g");
                app.opt.minThickness = std::max(app.opt.minThickness, 0.1);
                app.opt.rmin = app.opt.minThickness;
            }
        }
        if (app.genMode) {
            ImGui::Checkbox("coarse-to-fine (faster)", &app.opt.coarseToFine);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Large parts: the first part of the run uses coarser voxels, then the design is carried over\n"
                                  "to the fine voxels for the rest (THEORY 17.20). About 1.8x faster on the 3D bracket, same part.");
        }
        bool printable = app.opt.overhangDir >= 0;
        if (ImGui::Checkbox("printable without supports", &printable)) {
            app.opt.overhangDir = printable ? 4 : -1;
            if (printable) app.opt.optimizer = OptimizerKind::MMA;
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("No overhang steeper than 45 degrees from the build direction: every bit of material\n"
                              "rests on material below it (Langelaar's overhang filter). Pick the direction the part grows in.");
        if (printable) {
            ImGui::SameLine(); ImGui::SetNextItemWidth(S(70));
            ImGui::Combo("build##bd", &app.opt.overhangDir, "+X\0-X\0+Y\0-Y\0+Z\0-Z\0");
        }
        if (!app.genMode) ImGui::Checkbox("partial-volume boundary", &app.opt.partialVolume);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Voxels cut by the part's surface get stiffness and volume\nin proportion to how much of them is inside. Removes the\nvoxel staircase at holes and curved faces from the\noptimizer's own stresses (THEORY.md section 14).");
        int optIdx = app.opt.optimizer == OptimizerKind::MMA ? 0 : 1;
        ImGui::SetNextItemWidth(S(120));
        if (!minVol && ImGui::Combo("optimizer", &optIdx, "MMA\0OC (no projection)\0")) {
            app.opt.optimizer = optIdx == 0 ? OptimizerKind::MMA : OptimizerKind::OC;
            app.opt.betaMax = optIdx == 0 ? 32.0 : 0.0; // OC does not settle with sharp projection
        }
        ImGui::Checkbox("stress constraint", &app.opt.stressConstraint);
        if (app.opt.stressConstraint) {
            if (!(app.opt.stressLimit > 0)) app.opt.stressLimit = app.material.yield > 0 ? app.material.yield / std::max(app.minSFLimit, 1.0) : 10.0;
            ImGui::SameLine(); ImGui::SetNextItemWidth(S(90));
            ImGui::InputDouble("limit [MPa]", &app.opt.stressLimit, 0, 0, "%.3g");
            app.opt.stressLimit = std::max(app.opt.stressLimit, 1e-9);
            if (app.opt.optimizer != OptimizerKind::MMA) { app.opt.optimizer = OptimizerKind::MMA; app.opt.betaMax = 32.0; }
            ImGui::TextDisabled("Holds the von Mises stress below the limit during\noptimization (MMA; keep-solid voxels are not\nincluded). Costs one extra solve per load case.");
        }
        ImGui::SetNextItemWidth(S(120));
        ImGui::InputInt("max iterations", &app.opt.maxIter);
        app.opt.maxIter = std::clamp(app.opt.maxIter, 1, 5000);
        ImGui::SetNextItemWidth(S(120));
        ImGui::InputInt("preview every N", &app.previewEvery);
        app.previewEvery = std::clamp(app.previewEvery, 1, 1000);
        ImGui::EndDisabled();

        if (!running) {
            const bool blocked = !currentIssues(app).empty() && currentIssues(app).front()->level == Issue::Error;
            ImGui::Spacing();
            ImGui::BeginDisabled(blocked);
            ImGui::PushStyleColor(ImGuiCol_Button, blocked ? ImVec4(0.24f, 0.26f, 0.31f, 1) : ImVec4(0.20f, 0.48f, 0.90f, 1));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.56f, 0.98f, 1));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.16f, 0.40f, 0.80f, 1));
            ImGui::PushFont(gBold, 0.0f);
            if (ImGui::Button(app.genMode ? (app.hist.empty() ? "Generate part" : "Generate again") : (app.hist.empty() ? "Run optimization" : "Run again"), ImVec2(-FLT_MIN, S(34)))) startRun(app);
            ImGui::PopFont();
            ImGui::PopStyleColor(3);
            ImGui::EndDisabled();
            if (blocked) ImGui::TextColored(col::err, "Fix the problems under 'Ready to run?' first.");
        } else {
            const bool paused = app.runner->pause;
            if (ImGui::Button(paused ? "Resume" : "Pause", ImVec2(90, 0))) app.runner->pause = !paused;
            ImGui::SameLine();
            if (ImGui::Button("Stop", ImVec2(90, 0))) app.runner->stop = true;
            ImGui::SameLine();
            ImGui::TextUnformatted(paused ? "paused" : (app.phase.empty() ? "working" : app.phase.c_str()));
        }
        if (!app.runError.empty()) { ImGui::Spacing(); if (drawIssueCard(app, explainError(app.runError), 9200)) buildMeshBuffers(app); }
        if (!app.runNote.empty()) {
            Issue n;
            const bool unattainable = app.runNote.find("cannot be met") != std::string::npos;
            n.level = unattainable ? Issue::Warning : Issue::Tip;
            n.title = unattainable ? "The stress limit cannot be met" : "Run notes";
            n.detail = app.runNote;
            if (unattainable) n.fixes = {"Raise the stress limit, reduce the load, or accept that the run gets as close as it can."};
            drawIssueCard(app, n, 9201);
        }

        if (!app.hist.empty()) {
            const IterRow& r = app.hist.back();
            ImGui::Separator();
            ImGui::Text("Iteration %d   (%.2f s)", r.iter, r.seconds);
            ImGui::Text("Compliance: %.5g N mm", r.objective);
            if (app.opt.formulation == Formulation::MinVolume && app.opt.complianceLimit > 0)
                ImGui::Text("  (largest load case %.5g N mm, limit %.5g)", r.maxCaseCompliance, app.opt.complianceLimit);
            ImGui::Text("Volume fraction: %.4f", r.volume);
            ImGui::Text("Change: %.4f   p = %.2f   beta = %.0f", r.change, r.penal, r.beta);
            ImGui::Text("PCG iterations: %d   GPU buffers: %.0f MB", r.pcg, app.runGpuMB);
            if (app.opt.stressConstraint) {
                const bool over = r.stress > 1.02 * app.opt.stressLimit;
                ImGui::TextColored(over ? ImVec4(1, 0.35f, 0.35f, 1) : ImVec4(0.85f, 0.85f, 0.85f, 1), "Peak stress: %.4g MPa (limit %.4g)%s", r.stress, app.opt.stressLimit,
                                   over && app.runFinished ? "\nSTRESS LIMIT NOT MET" : "");
            }
            if (app.runFinished) ImGui::TextColored(ImVec4(0.5f, 0.9f, 0.5f, 1), "%s", app.runMessage.c_str());
            else if (!app.phase.empty()) ImGui::TextDisabled("%s...", app.phase.c_str());
            std::vector<float> obj(app.hist.size()), vol(app.hist.size());
            for (size_t q = 0; q < app.hist.size(); ++q) { obj[q] = float(app.hist[q].objective); vol[q] = float(app.hist[q].volume); }
            ImGui::TextDisabled("Compliance [N mm] vs iteration");
            ImGui::PlotLines("##obj", obj.data(), int(obj.size()), 0, nullptr, FLT_MAX, FLT_MAX, ImVec2(-1, 90));
            ImGui::TextDisabled("Volume fraction vs iteration");
            ImGui::PlotLines("##vol", vol.data(), int(vol.size()), 0, nullptr, 0.0f, 1.0f, ImVec2(-1, 60));
            ImGui::TextDisabled("Compliance rises while p and beta are being\nincreased (continuation). Compare designs only\nat equal p and beta.");
        }
    }

    if (app.haveAnalysis && stepHeader("7. Results", app.haveVerify ? (app.material.yield > 0 && app.exportMinSF > 0 && app.exportMinSF < app.minSFLimit ? 2 : 1) : 0)) {
        ImGui::SetNextItemWidth(S(90));
        ImGui::InputDouble("minimum safety factor", &app.minSFLimit, 0, 0, "%.2f");
        if (ImGui::BeginTable("cases", 5, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("load case");
            ImGui::TableSetupColumn("max vM\n[MPa]");
            ImGui::TableSetupColumn("p99.9\n[MPa]");
            ImGui::TableSetupColumn("safety\nfactor");
            ImGui::TableSetupColumn("max |u|\n[mm]");
            ImGui::TableHeadersRow();
            for (const CaseRow& c : app.caseRows) {
                if (!c.enabled) continue;
                ImGui::TableNextRow();
                ImGui::TableNextColumn(); ImGui::TextUnformatted(c.name.c_str());
                ImGui::TableNextColumn(); ImGui::Text("%.3g", c.maxVM);
                ImGui::TableNextColumn(); ImGui::Text("%.3g", c.p999);
                ImGui::TableNextColumn();
                if (c.sf > 0) ImGui::TextColored(c.sf < app.minSFLimit ? ImVec4(1, 0.35f, 0.35f, 1) : ImVec4(0.5f, 0.9f, 0.5f, 1), "%.2f", c.sf);
                else ImGui::TextDisabled("n/a");
                ImGui::TableNextColumn(); ImGui::Text("%.3g", c.maxDisp);
            }
            ImGui::EndTable();
        }
        if (app.genMode) {
            const GenerateSetup cg = currentGen(app);
            bool anyFree = false;
            for (size_t c = 0; c < app.cases.size(); ++c) anyFree = anyFree || (app.cases[c].enabled && caseIsFree(cg, c));
            if (anyFree && !cg.features.empty())
                ImGui::TextColored(col::muted, "Free-body cases: max |u| is relative to '%s'.", cg.features[referenceFeatureOf(cg)].name.c_str());
        }
        bool unconverged = false;
        for (const CaseRow& c : app.caseRows) unconverged = unconverged || (c.enabled && !c.converged);
        if (unconverged) ImGui::TextColored(ImVec4(1, 0.35f, 0.35f, 1), "A solve did not converge: numbers above are unreliable.");
        if (app.material.yield > 0) {
            // Headline from the final-part analysis when it is in; the table above is the raw voxel model.
            const bool fin = app.haveVerify && app.exportMinSF > 0;
            const double sfShown = fin ? app.exportMinSF : app.minSF;
            if (sfShown < app.minSFLimit)
                ImGui::TextColored(ImVec4(1, 0.35f, 0.35f, 1), "WARNING: safety factor %.2f is below %.2f\n(%s). The part is predicted to yield\nor has too little margin (yield %.3g MPa).", sfShown, app.minSFLimit, fin ? "final part" : "voxel model", app.material.yield);
            else
                ImGui::TextColored(ImVec4(0.5f, 0.9f, 0.5f, 1), "Lowest safety factor %.2f (limit %.2f)%s.", sfShown, app.minSFLimit, fin ? ", final part" : ", voxel model");
        } else {
            ImGui::TextDisabled("Set a yield strength to get safety factors.");
        }
        if (app.haveVerify) {
            // Where and how it is expected to fail (THEORY 17.30): the lower of breaking (printed as
            // shown) and buckling, both marked in the 3D view.
            const FailurePrediction& f = app.failure[app.plateView == 2 ? 1 : 0];
            ImGui::SeparatorText(app.plateView == 2 ? "Expected failure (printed the strongest way)" : "Expected failure (printed as recommended)");
            const double L = f.limit();
            if (L > 0) {
                const bool bk = f.buckles();
                const double N = bk ? f.buckleLoadN : f.breakLoadN;
                const ImVec4 c = L < app.minSFLimit ? ImVec4(1, 0.35f, 0.35f, 1) : ImVec4(0.5f, 0.9f, 0.5f, 1);
                if (N > 0) ImGui::TextColored(c, "Holds about %.2f x the loads: %.0f N = %.1f kg\n(design load %.0f N = %.1f kg).", L, L * N, L * N / 9.80665, N, N / 9.80665);
                else ImGui::TextColored(c, "Holds about %.2f x the loads.", L);
                auto where = [](const std::string& nearName, const std::array<double, 3>& at) {
                    char w[160];
                    if (!nearName.empty()) std::snprintf(w, sizeof w, "near '%s'\n(%.1f, %.1f, %.1f) mm", nearName.c_str(), at[0], at[1], at[2]);
                    else std::snprintf(w, sizeof w, "at (%.1f, %.1f, %.1f) mm", at[0], at[1], at[2]);
                    return std::string(w);
                };
                if (bk) {
                    ImGui::TextColored(ImVec4(1, 0.35f, 0.35f, 1), "Limit: BUCKLING");
                    ImGui::TextWrapped("A squeezed member bows out sideways and folds, %s (red marker).", where(f.buckleNear, f.buckleAt).c_str());
                    if (f.breakSF > 0)
                        ImGui::TextColored(col::muted, "The material itself would break only at %.2f x (%s),\n%s (orange marker).", f.breakSF,
                                           f.breakMode >= 0 ? failureModeName(f.breakMode) : "von Mises", where(f.breakNear, f.breakAt).c_str());
                    ImGui::TextColored(col::muted, "Real prints fold somewhat earlier (crooked members, flaws),\noften 10-30 %%: expect first folding at about %.2f-%.2f x%s.", 0.7 * L, 0.9 * L,
                                       N > 0 ? (" (" + std::to_string(int(std::lround(0.7 * L * N / 9.80665))) + "-" + std::to_string(int(std::lround(0.9 * L * N / 9.80665))) + " kg)").c_str() : "");
                } else {
                    ImGui::TextColored(ImVec4(1, 0.6f, 0.15f, 1), "Limit: BREAKING (%s)", f.breakMode >= 0 ? failureModeName(f.breakMode) : "material yields");
                    ImGui::TextWrapped("%s (orange marker).", where(f.breakNear, f.breakAt).c_str());
                    if (f.buckleSF > 0) ImGui::TextColored(col::muted, "Buckling would come only at %.2f x, %s (red marker).", f.buckleSF, where(f.buckleNear, f.buckleAt).c_str());
                    else if (f.buckleChecked) ImGui::TextColored(col::muted, "It does not buckle under these loads.");
                    else ImGui::TextColored(col::muted, "Buckling not checked (generated parts only).");
                }
                ImGui::Checkbox("show where in the 3D view", &app.showFailure);
            } else {
                ImGui::TextDisabled("Not known: the material has no yield strength.");
            }
        }
        if (app.massGrams > 0) ImGui::Text("Material: %.4g mm^3, %.3g g", app.materialVolume, app.massGrams);
        else ImGui::Text("Material: %.4g mm^3", app.materialVolume);
        if (app.haveVerify && !app.orientations.empty()) {
            const size_t si = std::min(app.orientSuggested, app.orientations.size() - 1);
            const BuildOrientation& b = app.orientations[si];
            const bool layered = b.strengthSF > 0;
            double worst = 0;
            for (const BuildOrientation& o : app.orientations) worst = std::max(worst, o.overhangShare);
            static const char* modes[] = {"in the layers", "layers pulled apart", "layer bond sheared"};
            (void)b;
            // The two print orientations (any angle, THEORY 17.27), and which one the 3D view shows.
            ImGui::SeparatorText("Print orientation");
            for (int q = 0; q < (app.printLayer ? 2 : 1); ++q) {
                const BuildOrientation& o = app.printDir[q];
                const bool shown = app.plateView == q + 1;
                ImGui::PushID(q);
                if (ImGui::RadioButton(q == 0 ? (app.orientFixed ? "made printable" : "easiest") : "strongest", shown)) { app.plateView = shown ? 0 : q + 1; buildPlateBuffer(app); }
                ImGui::PopID();
                ImGui::SameLine();
                if (app.printLayer)
                {
                    const FailurePrediction& f = app.failure[q];
                    if (f.buckles())
                        ImGui::TextWrapped("%.1f %% needs support; holds %.2f x the loads (buckling; the material alone %.2f x, %s)", 100 * o.overhangShare, f.limit(),
                                           o.strengthSF, o.strengthMode >= 0 && o.strengthMode <= 2 ? modes[o.strengthMode] : "");
                    else
                        ImGui::TextWrapped("%.1f %% needs support; holds %.2f x the loads (breaks: %s)", 100 * o.overhangShare, o.strengthSF,
                                           o.strengthMode >= 0 && o.strengthMode <= 2 ? modes[o.strengthMode] : "");
                }
                else
                    ImGui::TextWrapped("%.1f %% of the surface needs support", 100 * o.overhangShare);
            }
            ImGui::TextColored(col::muted, "The orange grid in the 3D view is the build plate: put that\nside of the part down. Export writes copies already turned\nthat way (..._print_easiest.stl, ..._print_strongest.stl).");
            ImGui::TextDisabled("26 standard directions (hover)");
            if (ImGui::IsItemHovered()) {
                std::string tip = "Surface facing down more than 45 degrees from the build direction (not on the plate),\nfor 26 directions. Least support first:\n";
                if (layered)
                    tip = "Surface facing down more than 45 degrees from the build direction (not on the plate), and the\n"
                          "final part's safety factor printed that way (layer-aware material: weaker across the layers).\n"
                          "Suggested: the first with the least support that reaches the required safety factor,\n"
                          "else the strongest. Least support first:\n";
                if (app.orientFixed) tip += "(The design was made printable without supports for the suggested direction.)\n";
                size_t strongest = 0;
                for (size_t k = 0; k < app.orientations.size(); ++k)
                    if (app.orientations[k].strengthSF > app.orientations[strongest].strengthSF) strongest = k;
                for (size_t k = 0; k < app.orientations.size(); ++k) {
                    if (k >= 5 && k != si && !(layered && k == strongest)) continue;
                    const BuildOrientation& o = app.orientations[k];
                    char line[200];
                    if (layered)
                        std::snprintf(line, sizeof(line), "  %-8s %5.1f %%, %5.0f mm^2 on the plate, %5.1f mm tall, SF %.2f%s\n", o.name.c_str(), 100 * o.overhangShare,
                                      o.plateArea, o.height, o.strengthSF, k == si ? "  <- suggested" : k == strongest ? "  (strongest)" : "");
                    else
                        std::snprintf(line, sizeof(line), "  %-8s %5.1f %%, %5.0f mm^2 on the plate, %5.1f mm tall\n", o.name.c_str(), 100 * o.overhangShare,
                                      o.plateArea, o.height);
                    tip += line;
                }
                char last[120];
                std::snprintf(last, sizeof(last), "Worst direction: %.1f %%.", 100 * worst);
                tip += last;
                if (layered) {
                    std::snprintf(last, sizeof(last), "\nAlong the layers only (the table): safety factor %.2f.", app.exportMinSFAlong);
                    tip += last;
                }
                ImGui::SetTooltip("%s", tip.c_str());
            }
        }
        ImGui::TextDisabled("Table above: all-or-nothing voxel model, stress at\nvoxel centres. Peaks at curved or stepped surfaces\nare unreliable there (p99.9 = 99.9th percentile).");
        if (app.haveVerify) {
            ImGui::SeparatorText("Final part (smooth surface)");
            if (ImGui::BeginTable("final", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchProp)) {
                ImGui::TableSetupColumn("load case");
                ImGui::TableSetupColumn("peak vM\n[MPa]");
                ImGui::TableSetupColumn("safety\nfactor");
                ImGui::TableSetupColumn("incl. supports\nand loads *");
                ImGui::TableHeadersRow();
                for (const VerifyRow& v : app.verifyRows) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn(); ImGui::TextUnformatted(v.name.c_str());
                    ImGui::TableNextColumn(); ImGui::Text("%.3g", v.surface);
                    ImGui::TableNextColumn();
                    if (v.sf > 0) ImGui::TextColored(v.sf < app.minSFLimit ? ImVec4(1, 0.35f, 0.35f, 1) : ImVec4(0.5f, 0.9f, 0.5f, 1), "%.2f", v.sf);
                    else ImGui::TextDisabled("n/a");
                    ImGui::TableNextColumn(); ImGui::Text("%.3g", v.atSupports);
                }
                ImGui::EndTable();
            }
            ImGui::TextDisabled("* Next to supports and loads a rigid hold or a concentrated load is\n"
                                "a singularity of the model, not a material stress; the safety factor\n"
                                "leaves it out. A real bolt or pin there needs its own check.");
            {
                bool anyDefl = false;
                for (const CaseRow& c : app.caseRows) anyDefl = anyDefl || (c.enabled && !c.defl.empty());
                if (anyDefl && ImGui::BeginTable("defl", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchProp)) {
                    ImGui::TableSetupColumn("deflection of");
                    ImGui::TableSetupColumn("limit\n[mm]");
                    ImGui::TableSetupColumn("optimized\n[mm]");
                    ImGui::TableSetupColumn("final part\n[mm]");
                    ImGui::TableHeadersRow();
                    for (const CaseRow& c : app.caseRows) {
                        if (!c.enabled) continue;
                        const VerifyRow* vr = nullptr;
                        for (const VerifyRow& v : app.verifyRows) if (v.name == c.name) vr = &v;
                        for (size_t k = 0; k < c.defl.size() && k < c.deflName.size(); ++k) {
                            ImGui::TableNextRow();
                            ImGui::TableNextColumn(); ImGui::TextUnformatted(c.deflName[k].c_str());
                            ImGui::TableNextColumn(); ImGui::Text("%.3g", c.deflLimit[k]);
                            ImGui::TableNextColumn(); ImGui::Text("%.3g", c.defl[k]);
                            ImGui::TableNextColumn();
                            if (vr && k < vr->defl.size())
                                ImGui::TextColored(vr->defl[k] > 1.02 * c.deflLimit[k] ? ImVec4(1, 0.35f, 0.35f, 1) : ImVec4(0.5f, 0.9f, 0.5f, 1), "%.3g", vr->defl[k]);
                            else ImGui::TextDisabled("-");
                        }
                    }
                    ImGui::EndTable();
                }
            }
            if (app.genMode && app.resultThick.areaTotal > 0) {
                const double share = 100 * app.resultThick.areaBelow / app.resultThick.areaTotal;
                ImGui::TextColored(share > 0.5 ? ImVec4(1, 0.75f, 0.2f, 1) : ImVec4(0.5f, 0.9f, 0.5f, 1),
                                   "Wall thickness: %.2f %% of the surface under %.3g mm", share, app.resultThickLimit);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Measured on the shown surface like a slicer (ray from each triangle to the opposite wall).\n"
                                      "Feature walls are not counted. 'show: wall thickness' colours it.");
            }
            ImGui::TextColored(app.exportOpenEdges == 0 ? ImVec4(0.75f, 0.75f, 0.75f, 1) : ImVec4(1, 0.35f, 0.35f, 1), "%zu triangles, %s, %.4g mm^3", app.exportTriangles,
                               app.exportOpenEdges == 0 ? "watertight" : "NOT watertight", app.exportVolume);
            if (app.exportPrinted.solid > 0) {
                const PrintedVolume& pv = app.exportPrinted;
                const Material& m = app.material;
                if (m.density > 0)
                    ImGui::Text("Printed (%.2g mm walls, %.0f %% infill): about %.3g g", m.printWall, 100 * m.printInfill, pv.printed * m.density / 1000.0);
                else
                    ImGui::Text("Printed (%.2g mm walls, %.0f %% infill): about %.4g mm^3", m.printWall, 100 * m.printInfill, pv.printed);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Estimate of what a slicer prints: solid within the wall thickness of the surface,\n"
                                      "infill deeper inside. %.0f %% of this part's volume is deeper than the walls;\n"
                                      "solid it would weigh %.3g g. Set walls and infill in the material step (as\n"
                                      "'walls' = perimeters x line width). The strength results assume solid material:\n"
                                      "where the part is thick, print it with more walls or infill.",
                                      100 * pv.core / pv.solid, m.density > 0 ? pv.solid * m.density / 1000.0 : 0.0);
            }
            ImGui::TextDisabled("Boundary voxels weighted by how much of them is\ninside the part; peak extrapolated to the surface.\nReads about 11 / 7 / 3 %% low on a hole 12 / 16 / 24\nvoxels across. The safety factor uses the peak away\nfrom supports and loads (see * above).\nThe colour views show this model.");
        } else {
            ImGui::TextDisabled("Analysing the final part...");
        }

        bool recolour = false;
        ImGui::SetNextItemWidth(S(150));
        recolour |= ImGui::Combo("show", &app.viewMode, app.genMode ? "density\0von Mises stress\0displacement\0safety factor\0wall thickness\0"
                                                                      : "density\0von Mises stress\0displacement\0safety factor\0");
        if (app.viewMode != 0) {
            ImGui::SetNextItemWidth(S(150));
            if (ImGui::BeginCombo("load case", app.viewCase < int(app.caseRows.size()) ? app.caseRows[app.viewCase].name.c_str() : "")) {
                for (int c = 0; c < int(app.caseRows.size()); ++c)
                    if (app.caseRows[c].enabled && ImGui::Selectable(app.caseRows[c].name.c_str(), c == app.viewCase)) { app.viewCase = c; app.stressScale = 0; recolour = true; }
                ImGui::EndCombo();
            }
            const char* unit;
            const float scale = viewScale(app, &unit);
            if (app.viewMode == 1) {
                float sc = scale;
                ImGui::SetNextItemWidth(S(150));
                if (ImGui::InputFloat("scale max [MPa]", &sc, 0, 0, "%.3g") && sc > 0) { app.stressScale = sc; recolour = true; }
            }
            // Colour legend.
            const ImVec2 p0 = ImGui::GetCursorScreenPos();
            const float w = 300, h = 14;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            for (int q = 0; q < 32; ++q) {
                float c[3];
                heat((q + 0.5f) / 32.0f, c);
                dl->AddRectFilled(ImVec2(p0.x + w * q / 32.0f, p0.y), ImVec2(p0.x + w * (q + 1) / 32.0f, p0.y + h), IM_COL32(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), 255));
            }
            ImGui::Dummy(ImVec2(w, h));
            if (app.viewMode == 3) ImGui::Text("SF > 4 (blue)   SF = 2 (green)   SF <= 1 (red)");
            else ImGui::Text("0 %s (blue)  ...  %.3g %s (red, and above)", unit, scale, unit);
        }
        if (recolour) colourResult(app);

        ImGui::SeparatorText("Export");
        ImGui::SetNextItemWidth(-1);
        ImGui::InputText("##export", app.exportPath, sizeof(app.exportPath));
        ImGui::SetNextItemWidth(S(90));
        if (ImGui::InputInt("smoothing passes", &app.smoothIters)) { app.smoothIters = std::clamp(app.smoothIters, 0, 200); buildResultBuffer(app); }
        ImGui::BeginDisabled(running);
        if (ImGui::Button("Export STL") && app.exportPath[0]) { app.haveVerify = false; app.runner->startExport(app.exportPath, app.smoothIters); }
        ImGui::EndDisabled();
        if (!app.exportedPath.empty()) ImGui::TextWrapped("Wrote %s", app.exportedPath.c_str());
        if (!app.printFiles.empty()) {
            // Print-ready copies (THEORY 17.27): rotated so the plate side is at z = 0.
            ImGui::TextColored(ImVec4(1.0f, 0.62f, 0.12f, 1), "For printing (already turned onto the build plate):");
            for (const std::string& f : app.printFiles) ImGui::BulletText("%s", std::filesystem::path(f).filename().string().c_str());
            if (ImGui::IsItemHovered() || ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem))
                ImGui::SetTooltip("Import the _print_ STL into the slicer as it is: do not use 'auto orient' or 'lay on face'.\nThe .txt file has the orientations, the predicted strength and the OrcaSlicer steps.");
        }
        if (gScrollToExport) ImGui::SetScrollHereY(1.0f);
    }

    if (ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("part", &app.showMesh); ImGui::SameLine();
        ImGui::Checkbox("voxels", &app.showVoxels); ImGui::SameLine();
        ImGui::Checkbox("result", &app.showResult);
        ImGui::Checkbox("edges", &app.showEdges); ImGui::SameLine();
        ImGui::Checkbox("box", &app.showBox); ImGui::SameLine();
        ImGui::Checkbox("arrows", &app.showGlyphs);
        if (app.haveResult) {
            ImGui::SetNextItemWidth(S(160));
            if (ImGui::SliderFloat("density threshold", &app.isoLevel, 0.05f, 0.95f, "%.2f")) buildResultBuffer(app);
            ImGui::TextDisabled("Result = isosurface of the density at this level.\nExport always uses 0.50.");
        }
        if (ImGui::Button("Fit")) app.cam.fit(app.lo, app.hi);
        ImGui::SameLine(); if (ImGui::Button("Iso")) { app.cam.yaw = -0.9f; app.cam.pitch = 0.45f; }
        ImGui::SameLine(); if (ImGui::Button("+X")) { app.cam.yaw = 0; app.cam.pitch = 0; }
        ImGui::SameLine(); if (ImGui::Button("-Y")) { app.cam.yaw = -1.5708f; app.cam.pitch = 0; }
        ImGui::SameLine(); if (ImGui::Button("+Z")) { app.cam.yaw = -1.5708f; app.cam.pitch = 1.55f; }
    }
    ImGui::End();
}

// Select the face under framebuffer pixel (fx, fy); ctrl toggles it in the selection.
void pickAt(App& app, float fx, float fy, float w, float h, bool ctrl) {
    double o[3], d[3];
    app.cam.ray(fx, fy, w, h, o, d);
    const long long tri = pickTriangle(app.mesh, o, d);
    if (app.genMode) {
        if (tri >= 0 && size_t(tri) < app.mesh.face.size()) { app.selFeature = int(app.mesh.face[size_t(tri)]); app.selKeepOut = -1; }
        return; // colours follow via syncGenPreview
    }
    if (tri < 0) {
        if (!ctrl) app.selection.clear();
    } else {
        const uint32_t f = app.mesh.face[size_t(tri)];
        auto it = std::find(app.selection.begin(), app.selection.end(), f);
        if (ctrl) { if (it == app.selection.end()) app.selection.push_back(f); else app.selection.erase(it); }
        else app.selection.assign(1, f);
    }
    buildMeshBuffers(app);
}

// ---------------------------------------------------------------- look: theme, fonts, overlays

void applyTheme() {
    ImGuiStyle& st = ImGui::GetStyle();
    st.WindowRounding = 8; st.ChildRounding = 6; st.FrameRounding = 5; st.PopupRounding = 6;
    st.GrabRounding = 4; st.TabRounding = 5; st.ScrollbarRounding = 8;
    st.WindowPadding = ImVec2(12, 10); st.FramePadding = ImVec2(8, 4); st.ItemSpacing = ImVec2(8, 6);
    st.ItemInnerSpacing = ImVec2(6, 4); st.IndentSpacing = 16; st.ScrollbarSize = 12;
    st.WindowBorderSize = 1; st.FrameBorderSize = 0; st.SeparatorTextBorderSize = 1;
    st.SeparatorTextPadding = ImVec2(4, 4);
    st.WindowTitleAlign = ImVec2(0.0f, 0.5f);
    ImVec4* c = st.Colors;
    const ImVec4 bg(0.105f, 0.115f, 0.140f, 0.97f), panel(0.150f, 0.165f, 0.200f, 1), frame(0.180f, 0.195f, 0.235f, 1);
    const ImVec4 accent(0.30f, 0.56f, 0.96f, 1), accentHi(0.40f, 0.64f, 1.00f, 1);
    c[ImGuiCol_Text] = col::text;
    c[ImGuiCol_TextDisabled] = col::muted;
    c[ImGuiCol_WindowBg] = bg;
    c[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_PopupBg] = ImVec4(0.12f, 0.13f, 0.16f, 0.98f);
    c[ImGuiCol_Border] = ImVec4(0.26f, 0.29f, 0.35f, 0.70f);
    c[ImGuiCol_FrameBg] = frame;
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.23f, 0.25f, 0.31f, 1);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.26f, 0.29f, 0.36f, 1);
    c[ImGuiCol_TitleBg] = ImVec4(0.09f, 0.10f, 0.12f, 1);
    c[ImGuiCol_TitleBgActive] = ImVec4(0.11f, 0.13f, 0.17f, 1);
    c[ImGuiCol_TitleBgCollapsed] = c[ImGuiCol_TitleBg];
    c[ImGuiCol_Header] = panel;
    c[ImGuiCol_HeaderHovered] = ImVec4(0.21f, 0.25f, 0.33f, 1);
    c[ImGuiCol_HeaderActive] = ImVec4(0.24f, 0.30f, 0.42f, 1);
    c[ImGuiCol_Button] = ImVec4(0.22f, 0.25f, 0.31f, 1);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.28f, 0.33f, 0.42f, 1);
    c[ImGuiCol_ButtonActive] = ImVec4(0.32f, 0.38f, 0.50f, 1);
    c[ImGuiCol_CheckMark] = accentHi;
    c[ImGuiCol_SliderGrab] = accent;
    c[ImGuiCol_SliderGrabActive] = accentHi;
    c[ImGuiCol_Separator] = ImVec4(0.28f, 0.31f, 0.38f, 1);
    c[ImGuiCol_PlotLines] = accentHi;
    c[ImGuiCol_PlotHistogram] = accent;
    c[ImGuiCol_TableHeaderBg] = panel;
    c[ImGuiCol_TableBorderStrong] = ImVec4(0.28f, 0.31f, 0.38f, 1);
    c[ImGuiCol_TableBorderLight] = ImVec4(0.22f, 0.24f, 0.30f, 1);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab] = ImVec4(0.26f, 0.29f, 0.36f, 1);
    c[ImGuiCol_TextSelectedBg] = ImVec4(accent.x, accent.y, accent.z, 0.35f);
}

// Segoe UI (regular + semibold) when available; the built-in font otherwise.
void loadFonts(float scale) {
    ImGuiIO& io = ImGui::GetIO();
#ifdef _WIN32
    const char* reg = "C:\\Windows\\Fonts\\segoeui.ttf";
    const char* bold = "C:\\Windows\\Fonts\\seguisb.ttf";
    if (std::filesystem::exists(reg)) {
        io.Fonts->AddFontFromFileTTF(reg, 16.0f);
        if (std::filesystem::exists(bold)) gBold = io.Fonts->AddFontFromFileTTF(bold, 16.0f);
    }
#endif
    if (io.Fonts->Fonts.empty()) io.Fonts->AddFontDefault();
    if (!gBold) gBold = io.Fonts->Fonts[0];
    ImGuiStyle& st = ImGui::GetStyle();
    st.ScaleAllSizes(scale);
    st.FontScaleDpi = scale;
}

// The folder of the running program (samples are found relative to it).
std::filesystem::path exeDir() {
#ifdef _WIN32
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::filesystem::path(buf).parent_path();
#endif
    return std::filesystem::current_path();
}

// A file of the bundled samples folder (next to the program, or one level up in a build folder).
std::string findSample(const char* name) {
    const std::filesystem::path d = exeDir();
    for (const auto& p : {d / "samples" / name, d.parent_path() / "samples" / name})
        if (std::filesystem::exists(p)) return p.string();
    return {};
}

// Shown in the middle of the window until a part is loaded.
void drawWelcome(App& app, float w, float h) {
    const float ww = S(520);
    ImGui::SetNextWindowPos(ImVec2(0.5f * w, 0.45f * h), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(ww, 0), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(S(24), S(20)));
    ImGui::Begin("##welcome", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings);
    ImGui::PushFont(gBold, ImGui::GetStyle().FontSizeBase * 1.6f);
    ImGui::TextUnformatted("Topology Optimizer");
    ImGui::PopFont();
    ImGui::TextColored(col::muted, "Find the lightest, stiffest shape for a 3D-printed part.");
    ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();
    const char* steps[] = {"Open your part (STEP or STL, in millimetres).",
                           "Click faces to say where it is held (supports) and where it is loaded (forces).",
                           "Pick a material and a goal, press Run, and watch the design form.",
                           "Check the safety factor and export the result as STL for printing."};
    for (int i = 0; i < 4; ++i) {
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float r = S(11), cy = p.y + 0.5f * ImGui::GetTextLineHeight();
        ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(p.x + r, cy), r, u32(col::accent));
        char num[4]; std::snprintf(num, sizeof num, "%d", i + 1);
        const ImVec2 ts = ImGui::CalcTextSize(num);
        ImGui::GetWindowDrawList()->AddText(ImVec2(p.x + r - 0.5f * ts.x, cy - 0.5f * ts.y), IM_COL32(255, 255, 255, 255), num);
        ImGui::Indent(2 * r + S(10));
        ImGui::TextWrapped("%s", steps[i]);
        ImGui::Unindent(2 * r + S(10));
        ImGui::Dummy(ImVec2(0, S(2)));
    }
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.48f, 0.90f, 1));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.56f, 0.98f, 1));
    ImGui::PushFont(gBold, 0.0f);
    const float bw = app.sampleProject.empty() ? -FLT_MIN : 0.5f * (ImGui::GetContentRegionAvail().x - S(8));
    if (ImGui::Button("Open a part...", ImVec2(bw, S(36))) &&
        browseFile(app.pathInput, sizeof(app.pathInput), "Geometry (*.stl;*.step;*.stp)\0*.stl;*.step;*.stp\0All files\0*.*\0"))
        loadFile(app, app.pathInput);
    ImGui::PopFont();
    ImGui::PopStyleColor(2);
    if (!app.sampleProject.empty()) {
        ImGui::SameLine();
        if (ImGui::Button("Try the sample: 3D bracket", ImVec2(-FLT_MIN, S(36)))) {
            loadProject(app, app.sampleProject);
            std::snprintf(app.pathInput, sizeof(app.pathInput), "%s", app.path.c_str());
        }
    }
    ImGui::Spacing(); ImGui::Separator(); ImGui::Spacing();
    ImGui::PushFont(gBold, 0.0f);
    ImGui::TextUnformatted("Or generate a whole part");
    ImGui::PopFont();
    ImGui::TextColored(col::muted, "Place the mounting holes and pads it needs, add the loads, and the\nprogram grows the lightest stiff part that connects them.");
    const float hw = 0.5f * (ImGui::GetContentRegionAvail().x - S(8));
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.48f, 0.90f, 1));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.28f, 0.56f, 0.98f, 1));
    ImGui::PushFont(gBold, 0.0f);
    if (ImGui::Button("Generate a part", ImVec2(hw, S(36)))) {
        GenerateSetup g;
        g.material = materialLibrary()[0];
        enterGenerate(app, withAppDefaults(g), "");
    }
    ImGui::PopFont();
    ImGui::PopStyleColor(2);
    ImGui::SameLine();
    if (ImGui::Button("Example: NEMA 17 motor mount", ImVec2(-FLT_MIN, S(36)))) {
        // The tutorial's part; the built-in wall bracket if the samples folder is missing.
        if (!app.nemaProject.empty()) {
            loadProject(app, app.nemaProject);
            std::snprintf(app.pathInput, sizeof(app.pathInput), "%s", app.nemaProject.c_str());
        } else
            enterGenerate(app, withAppDefaults(exampleBracket()), "Example: two wall bolts and a hanging 200 N load.");
    }
    if (ImGui::Button("Template: quadcopter frame", ImVec2(-FLT_MIN, S(36))))
        enterGenerate(app, withAppDefaults(quadFrameTemplate(app.quadT)), "Template: 4-motor frame, 250 mm wheelbase. Change the numbers under 'Start from a template'.");
    if (app.haveLoadIssue) { ImGui::Spacing(); drawIssueCard(app, app.loadIssue, 9300); }
    ImGui::End();
    ImGui::PopStyleVar();
}

// One line at the bottom: what is happening, or how to use the mouse.
void drawStatusBar(App& app, float w, float h) {
    const float bh = S(30);
    ImGui::SetNextWindowPos(ImVec2(S(10), h - bh - S(4)), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(w - S(20), bh), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(S(10), S(5)));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, S(6));
    ImGui::Begin("##status", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing);
    if (app.runner->active) {
        // spinner
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float r = S(7), t = float(ImGui::GetTime());
        const ImVec2 c(p.x + r, p.y + 0.5f * ImGui::GetTextLineHeight());
        ImGui::GetWindowDrawList()->PathArcTo(c, r, t * 6.0f, t * 6.0f + 4.2f, 24);
        ImGui::GetWindowDrawList()->PathStroke(u32(col::accent), 0, S(2.5f));
        ImGui::Dummy(ImVec2(2 * r + S(4), 0)); ImGui::SameLine();
        if (!app.hist.empty() && app.phase == "Optimizing") {
            const IterRow& r0 = app.hist.back();
            ImGui::Text("Optimizing: iteration %d of at most %d   volume %.3f   change %.3f   %.2f s per iteration%s", r0.iter, app.opt.maxIter, r0.volume,
                        r0.change, r0.seconds, app.runner->pause ? "   (paused)" : "");
        } else {
            ImGui::Text("%s...", app.phase.empty() ? "Working" : app.phase.c_str());
        }
    } else if (app.haveMesh) {
        if (app.genMode) ImGui::TextColored(col::muted, "Left drag: orbit     Right / middle drag: pan     Wheel: zoom     Click: select a feature");
        else ImGui::TextColored(col::muted, "Left drag: orbit     Right / middle drag: pan     Wheel: zoom     Click: select a face     Ctrl+click: add a face");
        if (!app.cases.empty()) {
            const std::string t = "Active load case: " + app.cases[app.activeCase].name;
            ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::CalcTextSize(t.c_str()).x - S(14));
            ImGui::TextColored(col::accent, "%s", t.c_str());
        }
    } else {
        ImGui::TextColored(col::muted, "No part loaded.");
    }
    ImGui::End();
    ImGui::PopStyleVar(2);
}

bool writePPM(const std::string& path, int w, int h) {
    std::vector<unsigned char> px(size_t(w) * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << w << ' ' << h << "\n255\n";
    for (int y = h - 1; y >= 0; --y) f.write(reinterpret_cast<const char*>(px.data() + size_t(y) * w * 3), w * 3);
    return bool(f);
}

} // namespace

int main(int argc, char** argv) {
    std::string openPath, projectArg, shotPath, view = "iso", resultView, exportArg, saveArg;
    int winW = 1600, winH = 950;
    double voxelArg = 0, selectNear[3] = {0, 0, 0};
    float camYaw = 0, camPitch = 0;
    bool haveCam = false;
    bool haveSelect = false, autoRun = false;
    struct Click { float x, y; bool ctrl; };
    std::vector<Click> clicks;
    int shotIter = 0;
    int selectFeature = -2; // -1: none selected
    int selectKeepOut = -2, activeCase = -1;
    // --extra-shots <prefix>: after the main screenshot, more of the same session (results panel with
    // each result view, the run panel, the checklist), so documentation needs only one run.
    std::string extraPrefix;
    struct Extra { std::string suffix; int focus, view; };
    std::vector<Extra> extras;
    bool hideUi = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--run") autoRun = true;
        else if (a == "--open" && i + 1 < argc) openPath = argv[++i];
        else if (a == "--project" && i + 1 < argc) projectArg = argv[++i];
        else if (a == "--generate-example") projectArg = "::example::";
        else if (a == "--quad-template") projectArg = "::quad::";
        else if (a == "--new-generate") projectArg = "::new::"; // as the "Generate a part" button
        else if (a == "--extra-shots" && i + 1 < argc) extraPrefix = argv[++i];
        else if (a == "--screenshot" && i + 1 < argc) shotPath = argv[++i];
        else if (a == "--voxel" && i + 1 < argc) voxelArg = std::atof(argv[++i]);
        else if (a == "--result-view" && i + 1 < argc) resultView = argv[++i];
        else if (a == "--export" && i + 1 < argc) exportArg = argv[++i];
        else if (a == "--save-project" && i + 1 < argc) saveArg = argv[++i];
        else if (a == "--size" && i + 2 < argc) { winW = std::atoi(argv[++i]); winH = std::atoi(argv[++i]); }
        else if (a == "--view" && i + 1 < argc) view = argv[++i];
        else if (a == "--cam" && i + 2 < argc) { camYaw = float(std::atof(argv[++i]) * 3.14159265 / 180); camPitch = float(std::atof(argv[++i]) * 3.14159265 / 180); haveCam = true; }
        else if (a == "--select-feature" && i + 1 < argc) selectFeature = std::atoi(argv[++i]);
        else if (a == "--hide-ui") hideUi = true;
        else if (a == "--focus-step" && i + 1 < argc) gFocusStep = std::atoi(argv[++i]);
        else if (a == "--select-keepout" && i + 1 < argc) selectKeepOut = std::atoi(argv[++i]);
        else if (a == "--active-case" && i + 1 < argc) activeCase = std::atoi(argv[++i]);
        else if (a == "--shot-iter" && i + 1 < argc) shotIter = std::atoi(argv[++i]);
        else if ((a == "--click" || a == "--ctrl-click") && i + 2 < argc) { const float x = float(std::atof(argv[++i])), y = float(std::atof(argv[++i])); clicks.push_back(Click{x, y, a == "--ctrl-click"}); }
        else if (a == "--select-near" && i + 3 < argc) { for (int k = 0; k < 3; ++k) selectNear[k] = std::atof(argv[++i]); haveSelect = true; }
    }

    if (!glfwInit()) { std::fprintf(stderr, "GLFW initialisation failed\n"); return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);
    GLFWwindow* win = glfwCreateWindow(winW, winH, "Topology Optimizer", nullptr, nullptr);
    if (!win) { std::fprintf(stderr, "could not create an OpenGL 3.3 window\n"); glfwTerminate(); return 1; }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) { std::fprintf(stderr, "OpenGL loader failed\n"); return 1; }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    ImGui::StyleColorsDark();
    {
        float sx = 1, sy = 1;
        glfwGetWindowContentScale(win, &sx, &sy);
        gScale = std::clamp(std::max(sx, sy), 1.0f, 3.0f);
    }
    applyTheme();
    loadFonts(gScale);
    ImGui_ImplGlfw_InitForOpenGL(win, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    int rc = 0;
    {
        App app;
        app.gpuIssue = gpu::gpuProblem();
        app.gpuCard = Issue{Issue::Error, "The graphics card cannot be used", app.gpuIssue,
                            {"Install or update the NVIDIA driver (NVIDIA app, or nvidia.com/drivers), then start the program again.",
                             "Meanwhile, setting up a part and opening or saving files still work."}};
        if (!app.gpuIssue.empty()) std::fprintf(stderr, "GPU check: %s\n", app.gpuIssue.c_str());
        gfx::Shader shader;
        try {
            shader.build();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
        app.sampleProject = findSample("bracket_3d.generate.json");
        app.nemaProject = findSample("nema17_motor_mount.generate.json");
        // Viewport background: a vertical gradient, drawn as a full-screen quad in clip space.
        gfx::Buffer bgBuf;
        {
            const float top[3] = {0.20f, 0.23f, 0.29f}, bot[3] = {0.07f, 0.08f, 0.10f};
            auto v = [&](float x, float y, const float* c) { return gfx::Vertex{{x, y, 0.0f}, {0, 0, 1}, {c[0], c[1], c[2]}}; };
            bgBuf.upload({v(-1, -1, bot), v(1, -1, bot), v(1, 1, top), v(-1, -1, bot), v(1, 1, top), v(-1, 1, top)}, GL_TRIANGLES);
        }
        if (projectArg == "::example::") {
            enterGenerate(app, withAppDefaults(exampleBracket()), "Example: two wall bolts and a hanging 200 N load.");
            syncGenPreview(app);
        } else if (projectArg == "::new::") {
            GenerateSetup g;
            g.material = materialLibrary()[0];
            enterGenerate(app, withAppDefaults(g), "");
            syncGenPreview(app);
        } else if (projectArg == "::quad::") {
            enterGenerate(app, withAppDefaults(quadFrameTemplate(app.quadT)), "Template: 4-motor frame, 250 mm wheelbase.");
            syncGenPreview(app);
        } else if (!projectArg.empty()) {
            loadProject(app, projectArg);
            syncGenPreview(app);
            std::snprintf(app.pathInput, sizeof(app.pathInput), "%s", app.path.c_str());
        } else if (!openPath.empty()) {
            std::snprintf(app.pathInput, sizeof(app.pathInput), "%s", openPath.c_str());
            loadFile(app, openPath);
        }
        if (app.genMode && selectFeature >= -1 && selectFeature < int(app.gen.features.size())) app.selFeature = selectFeature;
        if (app.genMode && selectKeepOut >= -1 && selectKeepOut < int(app.gen.keepOuts.size())) { app.selKeepOut = selectKeepOut; if (selectKeepOut >= 0) app.selFeature = -1; }
        if (activeCase >= 0 && activeCase < int(app.cases.size())) app.activeCase = activeCase;
        if (app.haveMesh) {
            if (voxelArg > 0) { app.voxelSize = voxelArg; if (projectArg.empty()) { doVoxelize(app); app.showMesh = false; app.showVoxels = true; } }
            if (haveSelect) { app.selection = {faceNearPoint(app.mesh, selectNear)}; buildMeshBuffers(app); }
            if (view == "x") { app.cam.yaw = 0; app.cam.pitch = 0; }
            else if (view == "y") { app.cam.yaw = -1.5708f; app.cam.pitch = 0; }
            else if (view == "z") { app.cam.yaw = -1.5708f; app.cam.pitch = 1.55f; }
            if (haveCam) { app.cam.yaw = camYaw; app.cam.pitch = std::clamp(camPitch, -1.55f, 1.55f); }
            if (autoRun) startRun(app);
        } else if (!shotPath.empty()) {
            std::fprintf(stderr, "%s\n", app.status.c_str());
        }

        int frame = 0;
        while (!glfwWindowShouldClose(win)) {
            glfwPollEvents();
            pollRunner(app);
            syncGenPreview(app);
            updateChecks(app);
            pumpResultMesh(app, !shotPath.empty()); // scripted screenshots wait for the current surface
            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            int w, h;
            glfwGetFramebufferSize(win, &w, &h);
            if (frame == 2 && app.haveMesh) { // scripted clicks, once the viewport size is settled
                for (const Click& c : clicks) pickAt(app, c.x, c.y, float(w), float(h), c.ctrl);
                clicks.clear();
            }
            drawSetupWindow(app, float(h));
            if (app.haveMesh || app.genMode) drawRunWindow(app, float(w), float(h));
            else drawWelcome(app, float(w), float(h));
            drawStatusBar(app, float(w), float(h));

            // Mouse: drag = camera, click without drag = pick a face.
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) app.pressOutsideUi = !io.WantCaptureMouse;
            if (!io.WantCaptureMouse) {
                if (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 4.0f)) app.cam.orbit(io.MouseDelta.x, io.MouseDelta.y);
                if (ImGui::IsMouseDragging(ImGuiMouseButton_Right) || ImGui::IsMouseDragging(ImGuiMouseButton_Middle))
                    app.cam.pan(io.MouseDelta.x, io.MouseDelta.y, float(h));
                if (io.MouseWheel != 0) app.cam.zoom(io.MouseWheel);
            }
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && app.pressOutsideUi && app.haveMesh && app.showMesh) {
                const ImVec2 drag = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left, 0.0f);
                if (drag.x * drag.x + drag.y * drag.y < 16.0f) {
                    // Mouse position is in window coordinates; scale to framebuffer pixels.
                    int ww, wh;
                    glfwGetWindowSize(win, &ww, &wh);
                    pickAt(app, io.MousePos.x * float(w) / float(std::max(ww, 1)), io.MousePos.y * float(h) / float(std::max(wh, 1)), float(w), float(h), io.KeyCtrl);
                }
                app.pressOutsideUi = false;
            }

            glViewport(0, 0, w, h);
            glClearColor(0.10f, 0.11f, 0.14f, 1);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            {
                glDisable(GL_DEPTH_TEST);
                const gfx::Mat4 identity;
                const float eye0[3] = {0, 0, 1};
                shader.use(identity, eye0, false);
                bgBuf.draw();
            }
            if (app.haveMesh && w > 0 && h > 0) {
                glEnable(GL_DEPTH_TEST);
                glEnable(GL_MULTISAMPLE);
                const gfx::Mat4 vp = gfx::mul(app.cam.proj(float(w) / float(h)), app.cam.view());
                float eye[3]; app.cam.eye(eye);
                glEnable(GL_POLYGON_OFFSET_FILL);
                glPolygonOffset(1.0f, 1.0f);
                shader.use(vp, eye, true);
                if (app.showResult && app.haveResult) app.resultBuf.draw();
                if (app.showVoxels && app.haveVoxels) app.voxBuf.draw();
                if (app.showMesh) app.meshBuf.draw();
                glDisable(GL_POLYGON_OFFSET_FILL);
                shader.use(vp, eye, false);
                if (app.showEdges && app.showMesh) app.edgeBuf.draw();
                if (app.showBox) app.boxBuf.draw();
                app.axisBuf.draw();
                if (app.haveVerify && app.plateView > 0 && !app.plateBuf.empty()) {
                    glLineWidth(2.0f);
                    app.plateBuf.draw();
                    glLineWidth(1.0f);
                    // Label at the plate's near edge, projected to the screen.
                    const auto& c = app.plate[app.plateView - 1];
                    const float px[4] = {float(0.5 * (c[0][0] + c[1][0])), float(0.5 * (c[0][1] + c[1][1])), float(0.5 * (c[0][2] + c[1][2])), 1.0f};
                    float clip[4] = {0, 0, 0, 0};
                    for (int r = 0; r < 4; ++r) for (int k = 0; k < 4; ++k) clip[r] += vp.m[k * 4 + r] * px[k];
                    if (clip[3] > 1e-6f && !hideUi) {
                        const ImVec2 ds = ImGui::GetIO().DisplaySize;
                        const float sx = (0.5f + 0.5f * clip[0] / clip[3]) * ds.x, sy = (0.5f - 0.5f * clip[1] / clip[3]) * ds.y;
                        const char* lbl = app.plateView == 1 ? (app.orientFixed ? "BUILD PLATE (made printable): this side down" : "BUILD PLATE (easiest): this side down")
                                                             : "BUILD PLATE (strongest): this side down";
                        ImGui::GetForegroundDrawList()->AddText(ImVec2(sx + 1, sy + 1), IM_COL32(0, 0, 0, 220), lbl);
                        ImGui::GetForegroundDrawList()->AddText(ImVec2(sx, sy), IM_COL32(255, 160, 30, 255), lbl);
                    }
                }
                if (app.haveVerify && app.showFailure && !hideUi) {
                    // Where it is expected to fail (THEORY 17.30): red = folds (buckling), orange = breaks.
                    const FailurePrediction& f = app.failure[app.plateView == 2 ? 1 : 0];
                    auto mark = [&](const std::array<double, 3>& at, ImU32 colr, const char* lbl) {
                        const float px[4] = {float(at[0]), float(at[1]), float(at[2]), 1.0f};
                        float clip[4] = {0, 0, 0, 0};
                        for (int r = 0; r < 4; ++r) for (int k = 0; k < 4; ++k) clip[r] += vp.m[k * 4 + r] * px[k];
                        if (!(clip[3] > 1e-6f)) return;
                        const ImVec2 ds = ImGui::GetIO().DisplaySize;
                        const ImVec2 c((0.5f + 0.5f * clip[0] / clip[3]) * ds.x, (0.5f - 0.5f * clip[1] / clip[3]) * ds.y);
                        ImDrawList* dl = ImGui::GetForegroundDrawList();
                        dl->AddCircle(c, 14, IM_COL32(0, 0, 0, 200), 0, 5);
                        dl->AddCircle(c, 14, colr, 0, 3);
                        dl->AddCircleFilled(c, 4, colr);
                        dl->AddText(ImVec2(c.x + 19, c.y - 8), IM_COL32(0, 0, 0, 220), lbl);
                        dl->AddText(ImVec2(c.x + 18, c.y - 9), colr, lbl);
                    };
                    char lb[96], lk[96];
                    if (f.breakSF > 0) {
                        std::snprintf(lk, sizeof lk, "%s %.2f x", f.buckles() ? "would break at" : "BREAKS HERE at", f.breakSF);
                        mark(f.breakAt, IM_COL32(255, 150, 30, 255), lk);
                    }
                    if (f.buckleSF > 0) {
                        std::snprintf(lb, sizeof lb, "%s %.2f x", f.buckles() ? "FOLDS HERE at" : "would fold at", f.buckleSF);
                        mark(f.buckleAt, IM_COL32(255, 60, 60, 255), lb);
                    }
                }
                if (app.showGlyphs) {
                    glDisable(GL_DEPTH_TEST); // arrows stay visible through the part
                    glLineWidth(2.0f);
                    app.glyphBuf.draw();
                    glLineWidth(1.0f);
                }
                glDisable(GL_DEPTH_TEST);
            }
            ImGui::Render();
            if (!hideUi) ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData()); // --hide-ui: the 3D view only (screenshots)

            ++frame;
            // --export <path>: export once the run (and the search, if any) has finished, with or
            // without a screenshot; the window stays open without one.
            if (shotPath.empty() && app.haveAnalysis && !exportArg.empty() && !app.runner->active && app.runFinished) {
                std::snprintf(app.exportPath, sizeof(app.exportPath), "%s", exportArg.c_str());
                app.runner->startExport(app.exportPath, app.smoothIters);
                exportArg.clear();
            }
            if (!shotPath.empty()) {
                bool ready = frame >= 5;
                // Scripted result view / export once the analysis is in.
                if (app.haveAnalysis && !resultView.empty()) {
                    app.viewMode = resultView == "stress" ? 1 : resultView == "disp" ? 2 : resultView == "sf" ? 3 : resultView == "thick" ? 4 : 0;
                    resultView.clear();
                    colourResult(app);
                }
                if (app.haveAnalysis && !exportArg.empty() && !app.runner->active) {
                    std::snprintf(app.exportPath, sizeof(app.exportPath), "%s", exportArg.c_str());
                    app.runner->startExport(app.exportPath, app.smoothIters);
                    exportArg.clear();
                    autoRun = true;
                }
                if (app.haveAnalysis && !saveArg.empty()) { saveProjectFiles(app, saveArg); saveArg.clear(); }
                const bool working = app.runner->active;
                const bool haveSaved = !app.hist.empty() || app.haveAnalysis;
                if (autoRun || haveSaved || working)
                    ready = !app.runError.empty() || (shotIter > 0 && int(app.hist.size()) >= shotIter && app.haveResult) ||
                            (!working && app.haveAnalysis && exportArg.empty() && resultView.empty());
                if (app.haveMesh && !app.runner->active && !checksCurrent(app) && !hasErrors(app.quickIssues) && frame < 600) ready = false;
                if (ready && frame >= 5) {
                    // Draw a few more frames so the UI reflects the final state (auto-sized cards
                    // measure their content one frame after they appear), then capture.
                    static int armed = 0;
                    if (++armed > 3) {
                        rc = writePPM(shotPath, w, h) && app.haveMesh && app.runError.empty() ? 0 : 2;
                        if (!app.runError.empty()) std::fprintf(stderr, "%s\n", app.runError.c_str());
                        if (!extraPrefix.empty() && app.haveAnalysis) {
                            extras = {{"_results", 7, 0}, {"_stress", 7, 1}, {"_disp", 7, 2}, {"_sf", 7, 3}, {"_thick", 7, 4}, {"_export", 7, 0}, {"_run", 5, 0}, {"_ready", 0, 0}};
                            extraPrefix.swap(shotPath); // shotPath now holds the prefix
                            extraPrefix.clear();
                        }
                        if (extras.empty()) break;
                        const Extra x = extras.front();
                        extras.erase(extras.begin());
                        static std::string base;
                        if (base.empty()) base = shotPath;
                        shotPath = base + x.suffix + ".ppm";
                        gFocusStep = x.focus;
                        gScrollToExport = x.suffix == "_export";
                        app.viewMode = x.view;
                        colourResult(app);
                        armed = 0;
                    }
                }
            }
            glfwSwapBuffers(win);
        }
        app.runner.reset(); // stop and join the worker before the GL context goes away
    }
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(win);
    glfwTerminate();
    return rc;
}
