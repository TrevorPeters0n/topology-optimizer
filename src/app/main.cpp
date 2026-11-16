// Desktop app (milestones 3-4): import STL/STEP, click faces, assign supports,
// forces and keep-solid / keep-void regions per load case, choose the voxel
// size with voxel-count and VRAM estimates, run the optimizer with live preview.
//
//   topopt_app [--open <geometry>] [--project <file.topopt.json>] [--voxel <h mm>]
//              [--view iso|x|y|z] [--select-near x y z] [--click px py] [--ctrl-click px py] [--run]
//              [--screenshot <out.ppm>] [--shot-iter <n>]
// --screenshot renders, writes the image and exits; with --run it waits until
// <n> iterations are done (or the run has finished). --click / --ctrl-click
// feed framebuffer pixel positions through the same picking code as the mouse.
// Used to check the app without a person in front of it.
#include "core/mesh.h"
#include "core/project_io.h"
#include "core/setup.h"
#include "core/voxelize.h"
#include "gfx.h"
#ifdef TOPOPT_APP_GPU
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
#include <fstream>
#include <memory>
#include <mutex>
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

struct IterRow { int iter; double objective, volume, change, penal, beta, seconds; int pcg; };

// Runs the optimizer on its own thread; the UI thread only reads the fields
// guarded by `mu` and sets the atomic flags.
struct Runner {
    std::thread th;
    std::mutex mu;
    std::atomic<bool> active{false}, pause{false}, stop{false};
    // guarded by mu
    std::vector<IterRow> hist;
    std::vector<float> rho;
    bool rhoDirty = false, finished = false;
    std::string error, stopReason;
    double gpuMB = 0;
    int levels = 0;
    int previewEvery = 5;

    ~Runner() { stop = true; if (th.joinable()) th.join(); }

    void start(Problem p, OptSettings o, int every) {
        if (th.joinable()) { stop = true; th.join(); }
        {
            std::lock_guard<std::mutex> lk(mu);
            hist.clear(); rho.clear(); rhoDirty = false; finished = false; error.clear(); stopReason.clear();
            previewEvery = std::max(1, every);
        }
        stop = false; pause = false; active = true;
        th = std::thread([this, p = std::move(p), o]() mutable { work(p, o); });
    }

    void work(const Problem& p, const OptSettings& o) {
#ifdef TOPOPT_APP_GPU
        try {
            gpu::Optimizer opt(p, o);
            {
                std::lock_guard<std::mutex> lk(mu);
                gpuMB = gpu::deviceBytesAllocated() / 1048576.0;
                levels = opt.pipeline().solver().numLevels();
            }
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
                hist.push_back(IterRow{info.iter, info.objective, info.volume, info.change, info.penal, info.beta, info.seconds, info.pcgIters});
                if (preview) { rho.assign(d.begin(), d.end()); rhoDirty = true; }
            }
            const std::vector<gpu::real> d = opt.pipeline().physicalDensity();
            std::lock_guard<std::mutex> lk(mu);
            rho.assign(d.begin(), d.end());
            rhoDirty = true;
            finished = true;
            stopReason = more ? "stopped by user" : info.stopReason;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(mu);
            error = e.what();
            finished = true;
        }
#else
        (void)p; (void)o;
        std::lock_guard<std::mutex> lk(mu);
        error = "This build has no GPU solver (CUDA was not found when it was built).";
        finished = true;
#endif
        active = false;
    }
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
            if ((kind == ItemKind::Support || kind == ItemKind::Force) && it.loadCase != app.activeCase) continue;
            for (uint32_t f : it.faces) if (f < col.size()) col[f] = c;
        }
    };
    paint(ItemKind::KeepVoid, kColVoid);
    paint(ItemKind::KeepSolid, kColSolid);
    paint(ItemKind::Support, kColSupport);
    paint(ItemKind::Force, kColForce);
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

void buildResultBuffer(App& app) {
    if (app.rho.size() != app.resultGrid.numElems()) return;
    const float iso = app.isoLevel;
    buildVoxelSurface(app.resultGrid, [&](size_t e) { return app.rho[e] >= iso; },
                      [&](size_t e) { return app.resultCls[e] == Solid ? kColResultSolid : kColResult; }, app.resultBuf);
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
        buildMeshBuffers(app);
        app.cam.fit(app.lo, app.hi);
        app.status = "Loaded " + path;
    } catch (const std::exception& e) {
        app.status = std::string("Error: ") + e.what();
    }
}

void loadProject(App& app, const std::string& file) {
    try {
        const Setup s = loadSetup(file);
        app.faceAngle = s.faceAngleDeg;
        loadFile(app, s.geometryPath, true);
        if (!app.haveMesh) return;
        app.voxelSize = s.voxelSize;
        app.material = s.material;
        app.cases = s.cases.empty() ? std::vector<LoadCaseDef>{LoadCaseDef{}} : s.cases;
        app.items = s.items;
        app.opt = s.settings;
        app.activeCase = 0;
        std::snprintf(app.projectPath, sizeof(app.projectPath), "%s", file.c_str());
        buildMeshBuffers(app);
        app.status = "Loaded project " + file;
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

void startRun(App& app) {
    app.runError.clear();
    app.warnings.clear();
    if (!app.haveVoxels || app.vox.grid.h != app.voxelSize)
        if (!doVoxelize(app)) { app.runError = app.status; return; }
    try {
        const FaceVoxelMap map(app.mesh, app.vox);
        BuildReport rep;
        Problem p = buildProblem(app.mesh, app.vox, map, currentSetup(app), &rep);
        app.warnings = rep.warnings;
        app.resultGrid = p.grid;
        app.resultCls = p.cls;
        app.hist.clear();
        app.haveResult = false;
        app.runFinished = false;
        app.runMessage = "Starting...";
        app.runner->start(std::move(p), app.opt, app.previewEvery);
    } catch (const std::exception& e) {
        app.runError = e.what();
    }
}

// Pull new iterations / preview density from the worker thread.
void pollRunner(App& app) {
    Runner& r = *app.runner;
    bool dirty = false;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (r.hist.size() != app.hist.size()) app.hist = r.hist;
        if (r.rhoDirty) { app.rho = r.rho; r.rhoDirty = false; dirty = true; }
        if (!r.error.empty()) app.runError = r.error;
        app.runFinished = r.finished;
        if (r.finished && !r.stopReason.empty()) app.runMessage = "Finished: " + r.stopReason;
        app.runGpuMB = r.gpuMB;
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
    return k == ItemKind::Support ? "Support" : k == ItemKind::Force ? "Force" : k == ItemKind::KeepSolid ? "Keep solid" : "Keep void";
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
        ImGui::SetNextItemWidth(110); ImGui::InputDouble("yield [MPa]", &app.material.yield, 0, 0, "%.0f");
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
                if (it.kind != ItemKind::Support && it.kind != ItemKind::Force) continue;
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
            const float* c = it.kind == ItemKind::Support ? kColSupport : it.kind == ItemKind::Force ? kColForce : it.kind == ItemKind::KeepSolid ? kColSolid : kColVoid;
            ImGui::ColorButton("##c", ImVec4(c[0], c[1], c[2], 1), ImGuiColorEditFlags_NoTooltip, ImVec2(12, 12));
            ImGui::SameLine();
            char line[256];
            if (it.kind == ItemKind::Support)
                std::snprintf(line, sizeof(line), "Support %s%s%s, %zu face(s) [%s]", it.fix[0] ? "X" : "", it.fix[1] ? "Y" : "", it.fix[2] ? "Z" : "", it.faces.size(), app.cases[it.loadCase].name.c_str());
            else if (it.kind == ItemKind::Force)
                std::snprintf(line, sizeof(line), "Force (%.3g, %.3g, %.3g) N, %zu face(s) [%s]", it.force[0], it.force[1], it.force[2], it.faces.size(), app.cases[it.loadCase].name.c_str());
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
            try { saveSetup(app.projectPath, currentSetup(app)); app.status = std::string("Saved ") + app.projectPath; }
            catch (const std::exception& e) { app.status = std::string("Error: ") + e.what(); }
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
            const double mb = estimateGpuBytes(g, std::max(1, nCases)) / 1048576.0;
            ImGui::Text("Grid %d x %d x %d = %.2f M voxels", g.nx, g.ny, g.nz, g.numElems() / 1e6);
            ImGui::Text("Part: about %.2f M voxels", app.meshVolume / (o.h * o.h * o.h) / 1e6);
            const ImVec4 col = mb > 3500 ? ImVec4(1, 0.3f, 0.3f, 1) : (mb > 2500 ? ImVec4(1, 0.75f, 0.2f, 1) : ImVec4(0.8f, 0.8f, 0.8f, 1));
            ImGui::TextColored(col, "GPU memory: ~%.0f MB (+ ~400 MB CUDA)", mb);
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
        ImGui::SetNextItemWidth(120);
        ImGui::InputDouble("volume fraction [-]", &app.opt.volfrac, 0.05, 0.1, "%.2f");
        app.opt.volfrac = std::clamp(app.opt.volfrac, 0.02, 1.0);
        ImGui::SetNextItemWidth(120);
        ImGui::InputDouble("filter radius [mm]", &app.opt.rmin, 0.1, 1.0, "%.3g");
        app.opt.rmin = std::max(app.opt.rmin, 0.0);
        ImGui::SameLine(); ImGui::TextDisabled("= %.1f voxels", app.opt.rmin / app.voxelSize);
        if (app.opt.rmin < 1.5 * app.voxelSize) ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "Below 1.5 voxels the filter does little;\n2 or more keeps members resolvable.");
        int optIdx = app.opt.optimizer == OptimizerKind::MMA ? 0 : 1;
        ImGui::SetNextItemWidth(120);
        if (ImGui::Combo("optimizer", &optIdx, "MMA\0OC (no projection)\0")) {
            app.opt.optimizer = optIdx == 0 ? OptimizerKind::MMA : OptimizerKind::OC;
            app.opt.betaMax = optIdx == 0 ? 32.0 : 0.0; // OC does not settle with sharp projection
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
            ImGui::TextUnformatted(paused ? "paused" : "running");
        }
        if (!app.runError.empty()) ImGui::TextColored(ImVec4(1, 0.35f, 0.35f, 1), "%s", app.runError.c_str()), ImGui::Spacing();
        for (const auto& w : app.warnings) ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "%s", w.c_str());

        if (!app.hist.empty()) {
            const IterRow& r = app.hist.back();
            ImGui::Separator();
            ImGui::Text("Iteration %d   (%.2f s)", r.iter, r.seconds);
            ImGui::Text("Compliance: %.5g N mm", r.objective);
            ImGui::Text("Volume fraction: %.4f", r.volume);
            ImGui::Text("Change: %.4f   p = %.2f   beta = %.0f", r.change, r.penal, r.beta);
            ImGui::Text("PCG iterations: %d   GPU buffers: %.0f MB", r.pcg, app.runGpuMB);
            if (app.runFinished) ImGui::TextColored(ImVec4(0.5f, 0.9f, 0.5f, 1), "%s", app.runMessage.c_str());
            std::vector<float> obj(app.hist.size()), vol(app.hist.size());
            for (size_t q = 0; q < app.hist.size(); ++q) { obj[q] = float(app.hist[q].objective); vol[q] = float(app.hist[q].volume); }
            ImGui::TextDisabled("Compliance [N mm] vs iteration");
            ImGui::PlotLines("##obj", obj.data(), int(obj.size()), 0, nullptr, FLT_MAX, FLT_MAX, ImVec2(-1, 90));
            ImGui::TextDisabled("Volume fraction vs iteration");
            ImGui::PlotLines("##vol", vol.data(), int(vol.size()), 0, nullptr, 0.0f, 1.0f, ImVec2(-1, 60));
            ImGui::TextDisabled("Compliance rises while p and beta are being\nincreased (continuation). Compare designs only\nat equal p and beta.");
        }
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
            ImGui::TextDisabled("Result = voxels above the threshold (blocky\npreview; the smooth surface comes with STL export).");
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
    std::string openPath, projectArg, shotPath, view = "iso";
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
    GLFWwindow* win = glfwCreateWindow(1600, 950, "Topology Optimizer", nullptr, nullptr);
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
                if (autoRun) ready = app.runFinished || !app.runError.empty() || (shotIter > 0 && int(app.hist.size()) >= shotIter && app.haveResult);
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
