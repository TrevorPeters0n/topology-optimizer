// Desktop app (milestones 3-5): import STL/STEP, click faces, assign supports,
// forces and keep-solid / keep-void regions per load case, choose the voxel
// size with voxel-count and VRAM estimates, run the optimizer with live preview,
// inspect stresses / displacements / safety factors, export a verified STL.
//
//   topopt_app [--open <geometry>] [--project <file.topopt.json>] [--voxel <h mm>]
//              [--view iso|x|y|z] [--select-near x y z] [--click px py] [--ctrl-click px py] [--run]
//              [--result-view density|stress|disp|sf] [--export <out.stl>]
//              [--save-project <file.topopt.json>] [--size <w> <h>]
//              [--screenshot <out.ppm>] [--shot-iter <n>]
// --screenshot renders, writes the image and exits; with --run it waits until
// <n> iterations are done (or the run has finished). --click / --ctrl-click
// feed framebuffer pixel positions through the same picking code as the mouse.
// Used to check the app without a person in front of it.
#include "core/isosurface.h"
#include "core/mesh.h"
#include "core/mesh_query.h"
#include "core/project_io.h"
#include "core/setup.h"
#include "core/voxelize.h"
#include "gfx.h"
#ifdef TOPOPT_APP_GPU
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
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

double nowSeconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------- optimizer thread

struct IterRow { int iter; double objective, volume, change, penal, beta, seconds; int pcg; double stress; double maxCaseCompliance = 0; };

// Per-load-case numbers shown in the results table (copied out of gpu::Analysis so the UI
// code does not depend on the GPU headers).
struct CaseRow { std::string name; bool enabled = false; double compliance = 0, maxVM = 0, p999 = 0, maxDisp = 0, sf = 0; bool converged = true; };
struct VerifyRow { std::string name; double compliancePct = 0, stressPct = 0, p999Pct = 0, surface = 0, sf = 0, surfaceFree = 0; };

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
    std::vector<VerifyRow> verifyRows;
    std::vector<std::vector<float>> finalVonMises, finalDispMag; // fields of the final-part model, for the views
#ifdef TOPOPT_APP_GPU
    gpu::Analysis analysis;
#endif

    ~Runner() { stop = true; if (th.joinable()) th.join(); }

    // The original geometry, so the final surface can follow the true CAD surface. Call before start*.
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

    void startOptimize(Problem p, OptSettings o, int every) {
        {
            std::lock_guard<std::mutex> lk(mu);
            hist.clear(); rho.clear(); rhoDirty = false; finished = false; error.clear(); stopReason.clear(); note.clear();
            previewEvery = std::max(1, every);
            prob = std::move(p); set = o;
            phase = "Optimizing";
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
        Problem p; OptSettings o;
        { std::lock_guard<std::mutex> lk(mu); p = prob; o = set; }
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
        {
            gpu::Optimizer opt(p, o); // scoped: its GPU buffers are released before the analysis allocates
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
                { double mc = 0; for (double c : info.compliance) mc = std::max(mc, c); hist.push_back(IterRow{info.iter, info.objective, info.volume, info.change, info.penal, info.beta, info.seconds, info.pcgIters, info.stressMax, mc}); }
                if (preview) { rho.assign(d.begin(), d.end()); rhoDirty = true; }
            }
            opt.evaluateCurrent(); // refresh filtered / physical density of the final design
            const std::vector<gpu::real> d = opt.pipeline().physicalDensity(), f = opt.pipeline().filteredDensity();
            phys.assign(d.begin(), d.end());
            filt.assign(f.begin(), f.end());
            pen = opt.penal(); bet = opt.beta();
            reason = more ? "stopped by user" : info.stopReason;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            rho = phys; rhoDirty = true;
            rhoPhys = phys; rhoFilt = filt; penal = pen; beta = bet;
            stopReason = reason;
            phase = "Analysing stresses";
        }
        analyze();
        { std::lock_guard<std::mutex> lk(mu); phase = "Analysing the final part"; }
        exportAndVerify("", 10);
        std::lock_guard<std::mutex> lk(mu);
        finished = true;
    }

    void analyze() {
        Problem p; OptSettings o; std::vector<float> phys; double pen;
        { std::lock_guard<std::mutex> lk(mu); p = prob; o = set; phys = rhoPhys; pen = penal; }
        gpu::Analysis a = gpu::analyzeDensity(p, o, phys, pen);
        std::lock_guard<std::mutex> lk(mu);
        cases.clear();
        for (const auto& c : a.cases) cases.push_back(CaseRow{c.name, c.enabled, c.compliance, c.maxVonMises, c.p999VonMises, c.maxDisp, c.safetyFactor, c.converged});
        vonMises = a.vonMises; dispMag = a.dispMag;
        materialVolume = a.materialVolume; massGrams = a.massGrams; minSF = a.minSafetyFactor;
        analysis = std::move(a);
        ++analysisVersion;
    }

    // Builds the final surface (clipped by the CAD geometry when known), writes it if a path is
    // given, and analyses the final part with partial-volume voxels.
    void exportAndVerify(const std::string& path, int smooth) {
        Problem p; OptSettings o; std::vector<float> filt, ramp; gpu::Analysis a; TriMesh pm;
        { std::lock_guard<std::mutex> lk(mu); p = prob; o = set; filt = rhoFilt; a = analysis; ramp = partRamp; pm = partMesh; }
        if (ramp.size() != p.grid.numElems()) ramp.clear();
        if (ramp.empty() && !pm.tris.empty()) ramp = insideRamp(pm, p.grid);
        const TriMesh mesh = exportSurface(p, filt, 0.5f, smooth, ramp.empty() ? nullptr : &ramp);
        if (!path.empty()) saveSTLBinary(path, mesh);
        const gpu::VerifyReport v = gpu::verifyExport(p, o, mesh, a);
        std::lock_guard<std::mutex> lk(mu);
        partRamp = ramp;
        if (!path.empty()) exportedPath = path;
        exportTriangles = v.triangles; exportOpenEdges = v.openEdges; exportVolume = v.meshVolume; exportMassPct = v.massChangePct;
        exportMinSF = v.surfaceMinSafetyFactor;
        verifyRows.clear();
        for (size_t i = 0; i < p.cases.size(); ++i)
            if (a.cases[i].enabled)
                verifyRows.push_back(VerifyRow{p.cases[i].name, v.complianceChangePct[i], v.stressChangePct[i], v.stressP999ChangePct[i], v.surfaceStress[i],
                                               p.material.yield > 0 && v.surfaceStress[i] > 0 ? p.material.yield / v.surfaceStress[i] : 0.0, v.surfaceStressFree[i]});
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
    struct MeshResult { TriMesh mesh; std::vector<std::array<float, 3>> normals; };
    std::future<MeshResult> meshJob;
    bool meshWanted = false;
    int smoothIters = 10;
    char exportPath[1024] = "";
    std::string exportedPath;
    size_t exportTriangles = 0, exportOpenEdges = 0;
    double exportVolume = 0, exportMassPct = 0, exportMinSF = 0;
    std::vector<VerifyRow> verifyRows;
    // view
    gfx::Camera cam;
    gfx::Buffer meshBuf, edgeBuf, voxBuf, boxBuf, axisBuf, glyphBuf, resultBuf;
    bool showMesh = true, showVoxels = false, showEdges = false, showBox = true, showResult = true, showGlyphs = true;
    char pathInput[1024] = "";
    bool pressOutsideUi = false;
};

void pushLine(std::vector<gfx::Vertex>& v, const double a[3], const double b[3], float r, float g, float bl) {
    v.push_back(gfx::Vertex{{float(a[0]), float(a[1]), float(a[2])}, {0, 0, 1}, {r, g, bl}});
    v.push_back(gfx::Vertex{{float(b[0]), float(b[1]), float(b[2])}, {0, 0, 1}, {r, g, bl}});
}

const float kColDefault[3] = {0.62f, 0.70f, 0.80f}, kColSelected[3] = {1.00f, 0.85f, 0.20f}, kColSupport[3] = {0.25f, 0.45f, 0.95f},
            kColForce[3] = {0.95f, 0.30f, 0.25f}, kColSolid[3] = {0.30f, 0.75f, 0.40f}, kColVoid[3] = {0.70f, 0.40f, 0.85f};

// Colours: selection > force > support (of the active load case) > keep-solid > keep-void.
void faceColours(const App& app, std::vector<const float*>& col) {
    col.assign(app.mesh.numFaces, kColDefault);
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

void buildMeshBuffers(App& app) {
    const TriMesh& m = app.mesh;
    std::vector<const float*> col;
    faceColours(app, col);
    std::vector<gfx::Vertex> tri, edge, glyph;
    tri.reserve(m.tris.size() * 3);
    std::vector<std::array<double, 3>> tn(m.tris.size());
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
            tri.push_back(gfx::Vertex{{float(p[0]), float(p[1]), float(p[2])}, {float(n[0]), float(n[1]), float(n[2])}, {cc[0], cc[1], cc[2]}});
            const auto& q = m.verts[tr[(k + 1) % 3]];
            pushLine(edge, p.data(), q.data(), 0.10f, 0.12f, 0.16f);
        }
    }
    app.meshBuf.upload(tri, GL_TRIANGLES);
    app.edgeBuf.upload(edge, GL_LINES);

    // Glyphs for the active load case: an arrow per force (pointing along the force, tip at the
    // face centroid) and short pins along the normal on supported faces.
    const double L = 0.18 * app.diag;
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
    const double len = 0.25 * std::max({app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]});
    for (int k = 0; k < 3; ++k) {
        double b[3] = {app.lo[0], app.lo[1], app.lo[2]};
        b[k] += len;
        pushLine(axis, app.lo, b, k == 0 ? 0.9f : 0.1f, k == 1 ? 0.7f : 0.1f, k == 2 ? 0.9f : 0.15f);
    }
    app.boxBuf.upload(box, GL_LINES);
    app.axisBuf.upload(axis, GL_LINES);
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
            colourResult(app);
        }
        if (!app.meshWanted || app.meshJob.valid()) return;
        app.meshWanted = false;
        const Grid g = app.resultGrid;
        const float iso = app.isoLevel;
        const int smooth = app.smoothIters;
        if (app.haveAnalysis && app.rhoFilt.size() == g.numElems()) {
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

void loadFile(App& app, const std::string& path, bool keepItems = false) {
    try {
        TriMesh m = loadMesh(path);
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
        std::snprintf(app.exportPath, sizeof(app.exportPath), "%s.optimized.stl", path.c_str());
        app.haveAnalysis = false; app.haveVerify = false;
        buildMeshBuffers(app);
        app.cam.fit(app.lo, app.hi);
        app.status = "Loaded " + path;
    } catch (const std::exception& e) {
        app.status = std::string("Error: ") + e.what();
    }
}

void loadSavedResult(App& app, const std::string& projectFile);
void saveProjectFiles(App& app, const std::string& file);

void loadProject(App& app, const std::string& file) {
    try {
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
        app.status = std::string("Error: ") + e.what();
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
        app.status = std::string("Error: ") + e.what();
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
    } catch (const std::exception& e) {
        app.status = std::string("Error: ") + e.what();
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

// ---------------------------------------------------------------- UI

void drawSetupWindow(App& app, float height) {
    ImGui::SetNextWindowPos(ImVec2(8, 8), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(420, height - 16), ImGuiCond_Always);
    ImGui::Begin("Setup", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
    bool recolour = false;

    if (ImGui::CollapsingHeader("1. Geometry", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SetNextItemWidth(-90);
        ImGui::InputText("##path", app.pathInput, sizeof(app.pathInput));
        ImGui::SameLine();
        if (ImGui::Button("Browse...") && browseFile(app.pathInput, sizeof(app.pathInput), "Geometry (*.stl;*.step;*.stp)\0*.stl;*.step;*.stp\0All files\0*.*\0"))
            loadFile(app, app.pathInput);
        if (ImGui::Button("Load") && app.pathInput[0]) loadFile(app, app.pathInput);
        ImGui::SameLine();
        ImGui::TextDisabled(haveSTEPSupport() ? "STL, STEP" : "STL only (built without OpenCASCADE)");
        if (!app.status.empty()) ImGui::TextWrapped("%s", app.status.c_str());
        if (app.haveMesh) {
            ImGui::Text("%zu triangles, %u faces", app.mesh.tris.size(), app.mesh.numFaces);
            ImGui::Text("Size: %.3f x %.3f x %.3f mm", app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]);
            ImGui::Text("Volume: %.4g mm^3   area: %.4g mm^2", app.meshVolume, app.meshArea);
            if (app.openEdges) ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.2f, 1), "Not watertight: %zu open edges (voxelizer votes).", app.openEdges);
            else ImGui::TextColored(ImVec4(0.5f, 0.9f, 0.5f, 1), "Watertight surface");
            if (!app.isStep) {
                ImGui::SetNextItemWidth(120);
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

    if (ImGui::CollapsingHeader("2. Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        const auto& lib = materialLibrary();
        ImGui::SetNextItemWidth(200);
        if (ImGui::BeginCombo("##mat", app.material.name.c_str())) {
            for (int i = 0; i < int(lib.size()); ++i)
                if (ImGui::Selectable(lib[i].name.c_str(), i == app.materialIndex)) { app.materialIndex = i; app.material = lib[i]; }
            ImGui::EndCombo();
        }
        ImGui::SetNextItemWidth(110); ImGui::InputDouble("E [MPa]", &app.material.E, 0, 0, "%.0f"); ImGui::SameLine();
        ImGui::SetNextItemWidth(70); ImGui::InputDouble("nu [-]", &app.material.nu, 0, 0, "%.2f");
        ImGui::SetNextItemWidth(110); ImGui::InputDouble("yield [MPa]", &app.material.yield, 0, 0, "%.0f"); ImGui::SameLine();
        ImGui::SetNextItemWidth(70); ImGui::InputDouble("g/cm^3", &app.material.density, 0, 0, "%.2f");
        app.material.E = std::max(app.material.E, 1e-6);
        app.material.nu = std::clamp(app.material.nu, 0.0, 0.49);
        ImGui::TextDisabled("Isotropic, 100 %% infill assumed. Values are editable.");
    }

    if (ImGui::CollapsingHeader("3. Load cases", ImGuiTreeNodeFlags_DefaultOpen)) {
        int removeCase = -1;
        for (int c = 0; c < int(app.cases.size()); ++c) {
            ImGui::PushID(c);
            if (ImGui::RadioButton("##active", app.activeCase == c)) { app.activeCase = c; recolour = true; }
            ImGui::SameLine();
            char name[128];
            std::snprintf(name, sizeof(name), "%s", app.cases[c].name.c_str());
            ImGui::SetNextItemWidth(130);
            if (ImGui::InputText("##name", name, sizeof(name))) app.cases[c].name = name;
            ImGui::SameLine(); ImGui::SetNextItemWidth(60);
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
        ImGui::TextDisabled("The dot marks the case that new supports/forces go to\nand whose supports/forces are drawn.");
    }

    if (ImGui::CollapsingHeader("4. Supports, forces, regions", ImGuiTreeNodeFlags_DefaultOpen)) {
        double selArea = 0, n[3] = {0, 0, 0};
        for (uint32_t f : app.selection) {
            selArea += app.faces[f].area;
            for (int a = 0; a < 3; ++a) n[a] += app.faces[f].normal[a] * app.faces[f].area;
        }
        const double nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        const bool flat = selArea > 0 && nl > 0.3 * selArea;
        if (app.selection.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1), "Click a face in the 3D view to select it.");
            ImGui::TextDisabled("Ctrl+click adds or removes a face.\nClick empty space to clear the selection.");
        } else {
            ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1), "%zu face(s) selected, %.4g mm^2", app.selection.size(), selArea);
            ImGui::SameLine();
            if (ImGui::SmallButton("clear")) { app.selection.clear(); recolour = true; }
        }
        ImGui::BeginDisabled(app.selection.empty());
        ImGui::Checkbox("also keep these faces solid, depth [mm]", &app.alsoKeepSolid);
        ImGui::SameLine(); ImGui::SetNextItemWidth(70);
        ImGui::InputDouble("##depth", &app.keepDepth, 0, 0, "%.2f");
        app.keepDepth = std::max(app.keepDepth, 0.0);
        auto addKeep = [&](ItemKind k) {
            SetupItem it; it.kind = k; it.faces = app.selection; it.depth = app.keepDepth;
            app.items.push_back(it);
        };

        ImGui::SeparatorText("Fixed support");
        ImGui::Checkbox("X", &app.fix[0]); ImGui::SameLine(); ImGui::Checkbox("Y", &app.fix[1]); ImGui::SameLine(); ImGui::Checkbox("Z", &app.fix[2]);
        ImGui::SameLine();
        if (ImGui::Button("Add support") && (app.fix[0] || app.fix[1] || app.fix[2])) {
            SetupItem it; it.kind = ItemKind::Support; it.faces = app.selection; it.loadCase = app.activeCase;
            for (int a = 0; a < 3; ++a) it.fix[a] = app.fix[a];
            app.items.push_back(it);
            if (app.alsoKeepSolid) addKeep(ItemKind::KeepSolid);
            app.selection.clear(); recolour = true;
        }

        ImGui::SeparatorText("Force (total over the selected faces)");
        ImGui::RadioButton("vector", &app.forceMode, 0); ImGui::SameLine();
        ImGui::RadioButton("push on face", &app.forceMode, 1); ImGui::SameLine();
        ImGui::RadioButton("pull on face", &app.forceMode, 2);
        double F[3] = {app.forceVec[0], app.forceVec[1], app.forceVec[2]};
        bool forceOk = true;
        if (app.forceMode == 0) {
            ImGui::SetNextItemWidth(260);
            ImGui::InputScalarN("Fx, Fy, Fz [N]", ImGuiDataType_Double, app.forceVec, 3, nullptr, nullptr, "%.3g");
        } else {
            ImGui::SetNextItemWidth(110);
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
        ImGui::SetNextItemWidth(110);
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
        if (app.items.empty()) ImGui::TextDisabled("Nothing yet.");
        if (removeItem >= 0) { app.items.erase(app.items.begin() + removeItem); recolour = true; }
    }

    if (ImGui::CollapsingHeader("Project file")) {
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
    ImGui::SetNextWindowPos(ImVec2(width - 388, 8), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(380, height - 16), ImGuiCond_Always);
    ImGui::Begin("Optimize", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
    const bool running = app.runner->active;

    if (ImGui::CollapsingHeader("5. Voxel grid", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SetNextItemWidth(120);
        ImGui::InputDouble("voxel size [mm]", &app.voxelSize, 0.05, 0.5, "%.4g");
        app.voxelSize = std::max(app.voxelSize, 1e-6);
        try {
            VoxelizeOptions o; o.h = app.voxelSize;
            int pad = 0;
            const Grid g = voxelGridFor(app.mesh, o, &pad);
            int nCases = 0;
            for (const auto& c : app.cases) nCases += c.enabled;
            const size_t partVox = size_t(app.meshVolume / (o.h * o.h * o.h));
            const int mmaM = 1 + (app.opt.stressConstraint ? std::max(1, nCases) : 0);
            // Exact once the voxels at this size exist, estimated from the part volume before.
            const bool exact = app.haveVoxels && app.vox.grid.nx == g.nx && app.vox.grid.ny == g.ny && app.vox.grid.nz == g.nz && app.vox.grid.h == g.h;
            const double mb = estimateGpuBytes(g, std::max(1, nCases), exact ? &app.vox.cls : nullptr, partVox, mmaM) / 1048576.0;
            ImGui::Text("Grid %d x %d x %d = %.2f M voxels", g.nx, g.ny, g.nz, g.numElems() / 1e6);
            ImGui::Text("Part: about %.2f M voxels", app.meshVolume / (o.h * o.h * o.h) / 1e6);
            const ImVec4 col = mb > 3500 ? ImVec4(1, 0.3f, 0.3f, 1) : (mb > 2500 ? ImVec4(1, 0.75f, 0.2f, 1) : ImVec4(0.8f, 0.8f, 0.8f, 1));
            ImGui::TextColored(col, "GPU memory: ~%.0f MB (+ ~400 MB CUDA)%s", mb, exact ? "" : ", estimate");
            if (mb > 3500) ImGui::TextColored(col, "Over the 4 GB budget: increase the voxel size.");
            const double thin = std::min({app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]}) / o.h;
            if (thin < 4) ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "Thinnest dimension is %.1f voxels;\nbending needs about 4 or more.", thin);
        } catch (const std::exception& e) {
            ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "%s", e.what());
        }
        if (ImGui::Button("Preview voxels")) { if (doVoxelize(app)) { app.showVoxels = true; app.showMesh = false; app.showResult = false; } }
        if (app.haveVoxels)
            ImGui::Text("%zu part voxels, volume %+.2f %% vs mesh", app.vox.inside, 100 * (app.vox.voxelVolume - app.vox.meshVolume) / app.vox.meshVolume);
    }

    if (ImGui::CollapsingHeader("6. Optimization", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::BeginDisabled(running);
        int formIdx = app.opt.formulation == Formulation::MinVolume ? 1 : 0;
        ImGui::SetNextItemWidth(220);
        if (ImGui::Combo("goal", &formIdx, "Stiffest part at a given volume\0Lightest part within limits\0")) {
            app.opt.formulation = formIdx == 1 ? Formulation::MinVolume : Formulation::MinCompliance;
            if (formIdx == 1) { app.opt.optimizer = OptimizerKind::MMA; app.opt.betaMax = 32.0; }
            if (formIdx == 1 && !app.opt.stressConstraint && !(app.opt.complianceLimit > 0)) app.opt.stressConstraint = true;
        }
        const bool minVol = app.opt.formulation == Formulation::MinVolume;
        if (!minVol) {
            ImGui::SetNextItemWidth(120);
            ImGui::InputDouble("volume fraction [-]", &app.opt.volfrac, 0.05, 0.1, "%.2f");
            app.opt.volfrac = std::clamp(app.opt.volfrac, 0.02, 1.0);
        } else {
            ImGui::TextDisabled("Minimizes material, starting from the full part,\nsubject to the stress limit and/or a compliance\nlimit (one or both must be set below).");
            bool useC = app.opt.complianceLimit > 0;
            if (ImGui::Checkbox("compliance limit", &useC)) app.opt.complianceLimit = useC ? 1.0 : 0.0;
            if (useC) {
                ImGui::SameLine(); ImGui::SetNextItemWidth(90);
                ImGui::InputDouble("[N mm]", &app.opt.complianceLimit, 0, 0, "%.4g");
                app.opt.complianceLimit = std::max(app.opt.complianceLimit, 1e-12);
                ImGui::TextDisabled("Per load case. Compliance = work done by the load;\nfor one point force F it is F x deflection.");
            }
        }
        ImGui::SetNextItemWidth(120);
        ImGui::InputDouble("filter radius [mm]", &app.opt.rmin, 0.1, 1.0, "%.3g");
        app.opt.rmin = std::max(app.opt.rmin, 0.0);
        ImGui::SameLine(); ImGui::TextDisabled("= %.1f voxels", app.opt.rmin / app.voxelSize);
        if (app.opt.rmin < 1.5 * app.voxelSize) ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "Below 1.5 voxels the filter does little;\n2 or more keeps members resolvable.");
        ImGui::Checkbox("partial-volume boundary", &app.opt.partialVolume);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Voxels cut by the part's surface get stiffness and volume\nin proportion to how much of them is inside. Removes the\nvoxel staircase at holes and curved faces from the\noptimizer's own stresses (THEORY.md section 14).");
        int optIdx = app.opt.optimizer == OptimizerKind::MMA ? 0 : 1;
        ImGui::SetNextItemWidth(120);
        if (!minVol && ImGui::Combo("optimizer", &optIdx, "MMA\0OC (no projection)\0")) {
            app.opt.optimizer = optIdx == 0 ? OptimizerKind::MMA : OptimizerKind::OC;
            app.opt.betaMax = optIdx == 0 ? 32.0 : 0.0; // OC does not settle with sharp projection
        }
        ImGui::Checkbox("stress constraint", &app.opt.stressConstraint);
        if (app.opt.stressConstraint) {
            if (!(app.opt.stressLimit > 0)) app.opt.stressLimit = app.material.yield > 0 ? app.material.yield / std::max(app.minSFLimit, 1.0) : 10.0;
            ImGui::SameLine(); ImGui::SetNextItemWidth(90);
            ImGui::InputDouble("limit [MPa]", &app.opt.stressLimit, 0, 0, "%.3g");
            app.opt.stressLimit = std::max(app.opt.stressLimit, 1e-9);
            if (app.opt.optimizer != OptimizerKind::MMA) { app.opt.optimizer = OptimizerKind::MMA; app.opt.betaMax = 32.0; }
            ImGui::TextDisabled("Holds the von Mises stress below the limit during\noptimization (MMA; keep-solid voxels are not\nincluded). Costs one extra solve per load case.");
        }
        ImGui::SetNextItemWidth(120);
        ImGui::InputInt("max iterations", &app.opt.maxIter);
        app.opt.maxIter = std::clamp(app.opt.maxIter, 1, 5000);
        ImGui::SetNextItemWidth(120);
        ImGui::InputInt("preview every N", &app.previewEvery);
        app.previewEvery = std::clamp(app.previewEvery, 1, 1000);
        ImGui::EndDisabled();

        if (!running) {
            if (ImGui::Button(app.hist.empty() ? "Run" : "Run again", ImVec2(120, 0))) startRun(app);
        } else {
            const bool paused = app.runner->pause;
            if (ImGui::Button(paused ? "Resume" : "Pause", ImVec2(90, 0))) app.runner->pause = !paused;
            ImGui::SameLine();
            if (ImGui::Button("Stop", ImVec2(90, 0))) app.runner->stop = true;
            ImGui::SameLine();
            ImGui::TextUnformatted(paused ? "paused" : (app.phase.empty() ? "working" : app.phase.c_str()));
        }
        if (!app.runError.empty()) ImGui::TextColored(ImVec4(1, 0.35f, 0.35f, 1), "%s", app.runError.c_str()), ImGui::Spacing();
        for (const auto& w : app.warnings) ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "%s", w.c_str());
        if (!app.runNote.empty()) { ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, 0.75f, 0.2f, 1)); ImGui::TextWrapped("%s", app.runNote.c_str()); ImGui::PopStyleColor(); }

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

    if (app.haveAnalysis && ImGui::CollapsingHeader("7. Results", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SetNextItemWidth(90);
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
        if (app.massGrams > 0) ImGui::Text("Material: %.4g mm^3, %.3g g", app.materialVolume, app.massGrams);
        else ImGui::Text("Material: %.4g mm^3", app.materialVolume);
        ImGui::TextDisabled("Table above: all-or-nothing voxel model, stress at\nvoxel centres. Peaks at curved or stepped surfaces\nare unreliable there (p99.9 = 99.9th percentile).");
        if (app.haveVerify) {
            ImGui::SeparatorText("Final part (smooth surface)");
            if (ImGui::BeginTable("final", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchProp)) {
                ImGui::TableSetupColumn("load case");
                ImGui::TableSetupColumn("surface vM\n[MPa]");
                ImGui::TableSetupColumn("safety\nfactor");
                ImGui::TableSetupColumn("outside\nkeep-solid");
                ImGui::TableHeadersRow();
                for (const VerifyRow& v : app.verifyRows) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn(); ImGui::TextUnformatted(v.name.c_str());
                    ImGui::TableNextColumn(); ImGui::Text("%.3g", v.surface);
                    ImGui::TableNextColumn();
                    if (v.sf > 0) ImGui::TextColored(v.sf < app.minSFLimit ? ImVec4(1, 0.35f, 0.35f, 1) : ImVec4(0.5f, 0.9f, 0.5f, 1), "%.2f", v.sf);
                    else ImGui::TextDisabled("n/a");
                    ImGui::TableNextColumn(); ImGui::Text("%.3g", v.surfaceFree);
                }
                ImGui::EndTable();
            }
            ImGui::TextColored(app.exportOpenEdges == 0 ? ImVec4(0.75f, 0.75f, 0.75f, 1) : ImVec4(1, 0.35f, 0.35f, 1), "%zu triangles, %s, %.4g mm^3", app.exportTriangles,
                               app.exportOpenEdges == 0 ? "watertight" : "NOT watertight", app.exportVolume);
            ImGui::TextDisabled("Boundary voxels weighted by how much of them is\ninside the part; peak extrapolated to the surface.\nReads about 11 / 7 / 3 %% low on a hole 12 / 16 / 24\nvoxels across. Last column: peak with keep-solid\nregions left out; if it is much lower, the peak is\nat a support or load (a modelling singularity).\nThe colour views show this model.");
        } else {
            ImGui::TextDisabled("Analysing the final part...");
        }

        bool recolour = false;
        ImGui::SetNextItemWidth(150);
        recolour |= ImGui::Combo("show", &app.viewMode, "density\0von Mises stress\0displacement\0safety factor\0");
        if (app.viewMode != 0) {
            ImGui::SetNextItemWidth(150);
            if (ImGui::BeginCombo("load case", app.viewCase < int(app.caseRows.size()) ? app.caseRows[app.viewCase].name.c_str() : "")) {
                for (int c = 0; c < int(app.caseRows.size()); ++c)
                    if (app.caseRows[c].enabled && ImGui::Selectable(app.caseRows[c].name.c_str(), c == app.viewCase)) { app.viewCase = c; app.stressScale = 0; recolour = true; }
                ImGui::EndCombo();
            }
            const char* unit;
            const float scale = viewScale(app, &unit);
            if (app.viewMode == 1) {
                float sc = scale;
                ImGui::SetNextItemWidth(150);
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
        ImGui::SetNextItemWidth(90);
        if (ImGui::InputInt("smoothing passes", &app.smoothIters)) { app.smoothIters = std::clamp(app.smoothIters, 0, 200); buildResultBuffer(app); }
        ImGui::BeginDisabled(running);
        if (ImGui::Button("Export STL") && app.exportPath[0]) { app.haveVerify = false; app.runner->startExport(app.exportPath, app.smoothIters); }
        ImGui::EndDisabled();
        if (!app.exportedPath.empty()) ImGui::TextWrapped("Wrote %s", app.exportedPath.c_str());
    }

    if (ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("part", &app.showMesh); ImGui::SameLine();
        ImGui::Checkbox("voxels", &app.showVoxels); ImGui::SameLine();
        ImGui::Checkbox("result", &app.showResult);
        ImGui::Checkbox("edges", &app.showEdges); ImGui::SameLine();
        ImGui::Checkbox("box", &app.showBox); ImGui::SameLine();
        ImGui::Checkbox("arrows", &app.showGlyphs);
        if (app.haveResult) {
            ImGui::SetNextItemWidth(160);
            if (ImGui::SliderFloat("density threshold", &app.isoLevel, 0.05f, 0.95f, "%.2f")) buildResultBuffer(app);
            ImGui::TextDisabled("Result = isosurface of the density at this level.\nExport always uses 0.50.");
        }
        if (ImGui::Button("Fit")) app.cam.fit(app.lo, app.hi);
        ImGui::SameLine(); if (ImGui::Button("Iso")) { app.cam.yaw = -0.9f; app.cam.pitch = 0.45f; }
        ImGui::SameLine(); if (ImGui::Button("+X")) { app.cam.yaw = 0; app.cam.pitch = 0; }
        ImGui::SameLine(); if (ImGui::Button("-Y")) { app.cam.yaw = -1.5708f; app.cam.pitch = 0; }
        ImGui::SameLine(); if (ImGui::Button("+Z")) { app.cam.yaw = -1.5708f; app.cam.pitch = 1.55f; }
        ImGui::TextDisabled("Left drag: orbit   right/middle: pan   wheel: zoom");
    }
    ImGui::End();
}

// Select the face under framebuffer pixel (fx, fy); ctrl toggles it in the selection.
void pickAt(App& app, float fx, float fy, float w, float h, bool ctrl) {
    double o[3], d[3];
    app.cam.ray(fx, fy, w, h, o, d);
    const long long tri = pickTriangle(app.mesh, o, d);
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
    bool haveSelect = false, autoRun = false;
    struct Click { float x, y; bool ctrl; };
    std::vector<Click> clicks;
    int shotIter = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--run") autoRun = true;
        else if (a == "--open" && i + 1 < argc) openPath = argv[++i];
        else if (a == "--project" && i + 1 < argc) projectArg = argv[++i];
        else if (a == "--screenshot" && i + 1 < argc) shotPath = argv[++i];
        else if (a == "--voxel" && i + 1 < argc) voxelArg = std::atof(argv[++i]);
        else if (a == "--result-view" && i + 1 < argc) resultView = argv[++i];
        else if (a == "--export" && i + 1 < argc) exportArg = argv[++i];
        else if (a == "--save-project" && i + 1 < argc) saveArg = argv[++i];
        else if (a == "--size" && i + 2 < argc) { winW = std::atoi(argv[++i]); winH = std::atoi(argv[++i]); }
        else if (a == "--view" && i + 1 < argc) view = argv[++i];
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
    ImGui_ImplGlfw_InitForOpenGL(win, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    int rc = 0;
    {
        App app;
        gfx::Shader shader;
        try {
            shader.build();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
        if (!projectArg.empty()) {
            loadProject(app, projectArg);
            std::snprintf(app.pathInput, sizeof(app.pathInput), "%s", app.path.c_str());
        } else if (!openPath.empty()) {
            std::snprintf(app.pathInput, sizeof(app.pathInput), "%s", openPath.c_str());
            loadFile(app, openPath);
        }
        if (app.haveMesh) {
            if (voxelArg > 0) { app.voxelSize = voxelArg; if (projectArg.empty()) { doVoxelize(app); app.showMesh = false; app.showVoxels = true; } }
            if (haveSelect) { app.selection = {faceNearPoint(app.mesh, selectNear)}; buildMeshBuffers(app); }
            if (view == "x") { app.cam.yaw = 0; app.cam.pitch = 0; }
            else if (view == "y") { app.cam.yaw = -1.5708f; app.cam.pitch = 0; }
            else if (view == "z") { app.cam.yaw = -1.5708f; app.cam.pitch = 1.55f; }
            if (autoRun) startRun(app);
        } else if (!shotPath.empty()) {
            std::fprintf(stderr, "%s\n", app.status.c_str());
        }

        int frame = 0;
        while (!glfwWindowShouldClose(win)) {
            glfwPollEvents();
            pollRunner(app);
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
            if (app.haveMesh) drawRunWindow(app, float(w), float(h));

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
            glClearColor(0.13f, 0.14f, 0.16f, 1);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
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
                if (app.showGlyphs) {
                    glDisable(GL_DEPTH_TEST); // arrows stay visible through the part
                    glLineWidth(2.0f);
                    app.glyphBuf.draw();
                    glLineWidth(1.0f);
                }
                glDisable(GL_DEPTH_TEST);
            }
            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

            ++frame;
            if (!shotPath.empty()) {
                bool ready = frame >= 5;
                // Scripted result view / export once the analysis is in.
                if (app.haveAnalysis && !resultView.empty()) {
                    app.viewMode = resultView == "stress" ? 1 : resultView == "disp" ? 2 : resultView == "sf" ? 3 : 0;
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
                if (ready && frame >= 5) {
                    // Draw one more frame so the UI reflects the final state, then capture.
                    static bool armed = false;
                    if (armed) {
                        rc = writePPM(shotPath, w, h) && app.haveMesh && app.runError.empty() ? 0 : 2;
                        if (!app.runError.empty()) std::fprintf(stderr, "%s\n", app.runError.c_str());
                        break;
                    }
                    armed = true;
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
