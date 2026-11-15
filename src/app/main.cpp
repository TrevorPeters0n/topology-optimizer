// Desktop viewer (milestone 3): import STL/STEP, inspect the part, choose a voxel
// size with voxel-count and VRAM estimates, voxelize and preview the voxel model.
// Supports and loads (milestone 4) and running the optimizer come next.
//
//   topopt_app [--open <file>] [--voxel <h mm>] [--screenshot <out.ppm>] [--view iso|x|y|z]
// With --screenshot the app renders a few frames, writes the image and exits
// (used to check the viewer without a person in front of it).
#include "core/mesh.h"
#include "core/project_io.h"
#include "core/voxelize.h"
#include "gfx.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commdlg.h>
#endif

using namespace topopt;

namespace {

struct App {
    // model
    TriMesh mesh;
    bool haveMesh = false;
    std::string path, status;
    double lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
    double meshVolume = 0, meshArea = 0;
    size_t openEdges = 0;
    double loadSeconds = 0;
    // voxels
    double voxelSize = 1.0;
    int loadCases = 1;
    bool haveVoxels = false;
    VoxelizeResult vox;
    double voxelizeSeconds = 0;
    int materialIndex = 0;
    // view
    gfx::Camera cam;
    gfx::Buffer meshBuf, edgeBuf, voxBuf, boxBuf, axisBuf;
    bool showMesh = true, showVoxels = true, showEdges = false, showBox = true;
    char pathInput[1024] = "";
};

double nowSeconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void pushLine(std::vector<gfx::Vertex>& v, const double a[3], const double b[3], float r, float g, float bl) {
    gfx::Vertex va{{float(a[0]), float(a[1]), float(a[2])}, {0, 0, 1}, {r, g, bl}};
    gfx::Vertex vb{{float(b[0]), float(b[1]), float(b[2])}, {0, 0, 1}, {r, g, bl}};
    v.push_back(va); v.push_back(vb);
}

void buildMeshBuffers(App& app) {
    const TriMesh& m = app.mesh;
    std::vector<gfx::Vertex> tri, edge;
    tri.reserve(m.tris.size() * 3);
    for (const auto& t : m.tris) {
        const auto& a = m.verts[t[0]]; const auto& b = m.verts[t[1]]; const auto& c = m.verts[t[2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        const double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (l > 0) for (double& x : n) x /= l;
        for (int k = 0; k < 3; ++k) {
            const auto& p = m.verts[t[k]];
            tri.push_back(gfx::Vertex{{float(p[0]), float(p[1]), float(p[2])}, {float(n[0]), float(n[1]), float(n[2])}, {0.62f, 0.70f, 0.80f}});
            const auto& q = m.verts[t[(k + 1) % 3]];
            pushLine(edge, p.data(), q.data(), 0.10f, 0.12f, 0.16f);
        }
    }
    app.meshBuf.upload(tri, GL_TRIANGLES);
    app.edgeBuf.upload(edge, GL_LINES);

    // Bounding box and axes (x red, y green, z blue) at the box's minimum corner.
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

// Surface of the voxel model: one quad for every face between an inside voxel and
// an outside voxel (or the grid boundary).
void buildVoxelBuffer(App& app) {
    const Grid& g = app.vox.grid;
    const auto& cls = app.vox.cls;
    std::vector<gfx::Vertex> v;
    auto inside = [&](int i, int j, int k) {
        return i >= 0 && j >= 0 && k >= 0 && i < g.nx && j < g.ny && k < g.nz && cls[g.elem(i, j, k)] != Outside;
    };
    static const int dir[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                if (!inside(i, j, k)) continue;
                for (int d = 0; d < 6; ++d) {
                    if (inside(i + dir[d][0], j + dir[d][1], k + dir[d][2])) continue;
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
                    const float n[3] = {float(dir[d][0]), float(dir[d][1]), float(dir[d][2])};
                    const int order[6] = {0, 1, 2, 0, 2, 3};
                    for (int o : order)
                        v.push_back(gfx::Vertex{{q[o][0], q[o][1], q[o][2]}, {n[0], n[1], n[2]}, {0.93f, 0.62f, 0.25f}});
                }
            }
    app.voxBuf.upload(v, GL_TRIANGLES);
}

void loadFile(App& app, const std::string& path) {
    try {
        const double t0 = nowSeconds();
        TriMesh m = loadMesh(path);
        app.loadSeconds = nowSeconds() - t0;
        app.mesh = std::move(m);
        app.haveMesh = true;
        app.haveVoxels = false;
        app.path = path;
        app.mesh.bounds(app.lo, app.hi);
        app.meshVolume = app.mesh.signedVolume();
        app.meshArea = app.mesh.area();
        app.openEdges = app.mesh.countOpenEdges();
        // Default voxel size: about 128 voxels along the longest side, rounded to 2 digits.
        const double ext = std::max({app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]});
        const double raw = ext / 128.0, mag = std::pow(10.0, std::floor(std::log10(raw)) - 1);
        app.voxelSize = std::round(raw / mag) * mag;
        buildMeshBuffers(app);
        app.cam.fit(app.lo, app.hi);
        app.status = "Loaded " + path;
    } catch (const std::exception& e) {
        app.status = std::string("Error: ") + e.what();
    }
}

void doVoxelize(App& app) {
    try {
        VoxelizeOptions o;
        o.h = app.voxelSize;
        const double t0 = nowSeconds();
        app.vox = voxelize(app.mesh, o);
        app.voxelizeSeconds = nowSeconds() - t0;
        app.haveVoxels = true;
        buildVoxelBuffer(app);
        app.status = "Voxelized";
    } catch (const std::exception& e) {
        app.haveVoxels = false;
        app.status = std::string("Error: ") + e.what();
    }
}

#ifdef _WIN32
bool browseFile(char* out, size_t size) {
    OPENFILENAMEA ofn{};
    char file[1024] = "";
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = "Geometry (*.stl;*.step;*.stp)\0*.stl;*.step;*.stp\0All files\0*.*\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = sizeof(file);
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameA(&ofn)) return false;
    std::snprintf(out, size, "%s", file);
    return true;
}
#else
bool browseFile(char*, size_t) { return false; }
#endif

void drawUi(App& app) {
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(400, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("Model");

    ImGui::SeparatorText("1. Import");
    ImGui::SetNextItemWidth(-90);
    ImGui::InputText("##path", app.pathInput, sizeof(app.pathInput));
    ImGui::SameLine();
    if (ImGui::Button("Browse...") && browseFile(app.pathInput, sizeof(app.pathInput))) loadFile(app, app.pathInput);
    if (ImGui::Button("Load") && app.pathInput[0]) loadFile(app, app.pathInput);
    ImGui::SameLine();
    ImGui::TextDisabled(haveSTEPSupport() ? "STL, STEP" : "STL only (built without OpenCASCADE)");
    if (!app.status.empty()) ImGui::TextWrapped("%s", app.status.c_str());

    if (app.haveMesh) {
        ImGui::Text("Triangles: %zu   vertices: %zu", app.mesh.tris.size(), app.mesh.verts.size());
        if (app.mesh.numFaces) ImGui::Text("B-rep faces: %u", app.mesh.numFaces);
        ImGui::Text("Size: %.3f x %.3f x %.3f mm", app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]);
        ImGui::Text("Volume: %.4g mm^3   area: %.4g mm^2", app.meshVolume, app.meshArea);
        if (app.openEdges)
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.2f, 1), "Not watertight: %zu open/non-manifold edges.\nVoxelization uses a 3-direction vote to cope.", app.openEdges);
        else
            ImGui::TextColored(ImVec4(0.5f, 0.9f, 0.5f, 1), "Watertight surface");

        ImGui::SeparatorText("2. Material");
        const auto& lib = materialLibrary();
        if (ImGui::BeginCombo("##mat", lib[app.materialIndex].name.c_str())) {
            for (int i = 0; i < int(lib.size()); ++i)
                if (ImGui::Selectable(lib[i].name.c_str(), i == app.materialIndex)) app.materialIndex = i;
            ImGui::EndCombo();
        }
        const Material& mat = lib[app.materialIndex];
        ImGui::Text("E = %.0f MPa   nu = %.2f   yield = %.0f MPa", mat.E, mat.nu, mat.yield);

        ImGui::SeparatorText("3. Voxel grid");
        ImGui::SetNextItemWidth(140);
        ImGui::InputDouble("voxel size [mm]", &app.voxelSize, 0.05, 0.5, "%.4g");
        app.voxelSize = std::max(app.voxelSize, 1e-6);
        ImGui::SetNextItemWidth(140);
        ImGui::InputInt("load cases (for the estimate)", &app.loadCases);
        app.loadCases = std::clamp(app.loadCases, 1, 16);
        try {
            VoxelizeOptions o; o.h = app.voxelSize;
            int pad = 0;
            const Grid g = voxelGridFor(app.mesh, o, &pad);
            const double mb = estimateGpuBytes(g, app.loadCases) / 1048576.0;
            ImGui::Text("Grid: %d x %d x %d = %.2f M voxels", g.nx, g.ny, g.nz, g.numElems() / 1e6);
            ImGui::Text("(padded to multiples of %d for multigrid)", 1 << pad);
            ImGui::Text("Part itself: about %.2f M voxels", app.meshVolume / (o.h * o.h * o.h) / 1e6);
            const ImVec4 col = mb > 3500 ? ImVec4(1, 0.3f, 0.3f, 1) : (mb > 2500 ? ImVec4(1, 0.75f, 0.2f, 1) : ImVec4(0.8f, 0.8f, 0.8f, 1));
            ImGui::TextColored(col, "Estimated GPU memory: %.0f MB + ~400 MB CUDA context", mb);
            if (mb > 3500) ImGui::TextColored(col, "Exceeds the 4 GB budget: increase the voxel size.");
            const double thin = std::min({app.hi[0] - app.lo[0], app.hi[1] - app.lo[1], app.hi[2] - app.lo[2]}) / o.h;
            if (thin < 4) ImGui::TextColored(ImVec4(1, 0.75f, 0.2f, 1), "Thinnest dimension is %.1f voxels; bending needs\nabout 4 or more to be accurate.", thin);
        } catch (const std::exception& e) {
            ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "%s", e.what());
        }
        if (ImGui::Button("Voxelize")) doVoxelize(app);
        if (app.haveVoxels) {
            const VoxelizeResult& r = app.vox;
            ImGui::Text("Inside voxels: %zu of %zu (%.3f s)", r.inside, r.grid.numElems(), app.voxelizeSeconds);
            ImGui::Text("Voxel volume: %.4g mm^3 (%+.2f %% vs mesh)", r.voxelVolume, 100 * (r.voxelVolume - r.meshVolume) / r.meshVolume);
            if (r.disagreements)
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.2f, 1), "%zu voxels decided by majority vote\n(surface gaps or overlaps).", r.disagreements);
        }

        ImGui::SeparatorText("View");
        ImGui::Checkbox("mesh", &app.showMesh); ImGui::SameLine();
        ImGui::Checkbox("voxels", &app.showVoxels); ImGui::SameLine();
        ImGui::Checkbox("edges", &app.showEdges); ImGui::SameLine();
        ImGui::Checkbox("box", &app.showBox);
        if (ImGui::Button("Fit")) app.cam.fit(app.lo, app.hi);
        ImGui::SameLine(); if (ImGui::Button("Iso")) { app.cam.yaw = -0.9f; app.cam.pitch = 0.45f; }
        ImGui::SameLine(); if (ImGui::Button("+X")) { app.cam.yaw = 0; app.cam.pitch = 0; }
        ImGui::SameLine(); if (ImGui::Button("-Y")) { app.cam.yaw = -1.5708f; app.cam.pitch = 0; }
        ImGui::SameLine(); if (ImGui::Button("+Z")) { app.cam.yaw = -1.5708f; app.cam.pitch = 1.55f; }
        ImGui::TextDisabled("Left drag: orbit   right/middle drag: pan   wheel: zoom");
        ImGui::TextDisabled("Axes at the box corner: x red, y green, z blue");
    }
    ImGui::End();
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
    std::string openPath, shotPath, view = "iso";
    double voxelArg = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--open") openPath = argv[++i];
        else if (a == "--screenshot") shotPath = argv[++i];
        else if (a == "--voxel") voxelArg = std::atof(argv[++i]);
        else if (a == "--view") view = argv[++i];
    }

    if (!glfwInit()) { std::fprintf(stderr, "GLFW initialisation failed\n"); return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);
    GLFWwindow* win = glfwCreateWindow(1400, 900, "Topology Optimizer", nullptr, nullptr);
    if (!win) { std::fprintf(stderr, "could not create an OpenGL 3.3 window\n"); glfwTerminate(); return 1; }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) { std::fprintf(stderr, "OpenGL loader failed\n"); return 1; }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr; // no layout file next to the executable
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
        if (!openPath.empty()) {
            std::snprintf(app.pathInput, sizeof(app.pathInput), "%s", openPath.c_str());
            loadFile(app, openPath);
            if (app.haveMesh && voxelArg > 0) { app.voxelSize = voxelArg; doVoxelize(app); app.showMesh = false; }
            if (view == "x") { app.cam.yaw = 0; app.cam.pitch = 0; }
            else if (view == "y") { app.cam.yaw = -1.5708f; app.cam.pitch = 0; }
            else if (view == "z") { app.cam.yaw = -1.5708f; app.cam.pitch = 1.55f; }
            if (!shotPath.empty() && !app.haveMesh) std::fprintf(stderr, "%s\n", app.status.c_str());
        }

        int frame = 0;
        while (!glfwWindowShouldClose(win)) {
            glfwPollEvents();
            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            drawUi(app);

            int w, h;
            glfwGetFramebufferSize(win, &w, &h);
            if (!io.WantCaptureMouse) {
                if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) app.cam.orbit(io.MouseDelta.x, io.MouseDelta.y);
                if (ImGui::IsMouseDragging(ImGuiMouseButton_Right) || ImGui::IsMouseDragging(ImGuiMouseButton_Middle))
                    app.cam.pan(io.MouseDelta.x, io.MouseDelta.y, float(h));
                if (io.MouseWheel != 0) app.cam.zoom(io.MouseWheel);
            }

            glViewport(0, 0, w, h);
            glClearColor(0.13f, 0.14f, 0.16f, 1);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            if (app.haveMesh && w > 0 && h > 0) {
                glEnable(GL_DEPTH_TEST);
                glEnable(GL_MULTISAMPLE);
                const gfx::Mat4 vp = gfx::mul(app.cam.proj(float(w) / float(h)), app.cam.view());
                float eye[3]; app.cam.eye(eye);
                // Push filled surfaces back a little so lines drawn on them are not z-fighting.
                glEnable(GL_POLYGON_OFFSET_FILL);
                glPolygonOffset(1.0f, 1.0f);
                shader.use(vp, eye, true);
                if (app.showVoxels && app.haveVoxels) app.voxBuf.draw();
                if (app.showMesh) app.meshBuf.draw();
                glDisable(GL_POLYGON_OFFSET_FILL);
                shader.use(vp, eye, false);
                if (app.showEdges && app.showMesh) app.edgeBuf.draw();
                if (app.showBox) app.boxBuf.draw();
                app.axisBuf.draw();
                glDisable(GL_DEPTH_TEST);
            }
            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

            if (!shotPath.empty() && ++frame == 5) {
                rc = writePPM(shotPath, w, h) && app.haveMesh ? 0 : 2;
                break;
            }
            glfwSwapBuffers(win);
        }
    }
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(win);
    glfwTerminate();
    return rc;
}
