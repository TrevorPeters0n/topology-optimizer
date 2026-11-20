// Setup checks and error explanations (src/core/diagnose.cpp). Expectations
// written before the first run; each scenario is a setup with a known verdict.
//  Box 10 x 20 x 30 mm, faces from groupFacesByAngle, 1 mm voxels, PLA-like.
//  1. nothing defined: two errors (no support, no load); with one load case the
//     "click the dot" step is not among the fixes
//  2. support fixes only Z: error naming X and Y as free
//  3. load only on the fully fixed face: error
//  4. clamped -x face, force on +x face: no errors, quick or full
//  5. two separate boxes, only one supported and loaded: full check reports a
//     separate piece that is not held (error)
//  6. keep-solid region taking ~80 % of the part at volume fraction 0.3: error
//     that names the share; at volume fraction 0.95 no such error
//  7. explainError: the program's own messages get a specific title (never the
//     generic "Something went wrong"); an unknown message keeps its text
//  8. the sample project (samples/l_bracket.topopt.json) passes both checks
#include "check.h"
#include "core/diagnose.h"
#include "core/project_io.h"
#include "core/voxelize.h"
#include <algorithm>
#include <string>

using namespace topopt;

static void addBox(TriMesh& m, double x0, double y0, double z0, double sx, double sy, double sz) {
    const uint32_t b = uint32_t(m.verts.size());
    for (int k = 0; k < 2; ++k) for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) m.verts.push_back({x0 + i * sx, y0 + j * sy, z0 + k * sz});
    auto q = [&](uint32_t a, uint32_t c, uint32_t d, uint32_t e) { m.tris.push_back({b + a, b + c, b + d}); m.tris.push_back({b + a, b + d, b + e}); };
    q(0, 2, 3, 1); q(4, 5, 7, 6); q(0, 1, 5, 4); q(2, 6, 7, 3); q(0, 4, 6, 2); q(1, 3, 7, 5);
}

static uint32_t faceAt(const TriMesh& m, double x, double y, double z) { const double p[3] = {x, y, z}; return faceNearPoint(m, p); }

static Setup baseSetup() {
    Setup s;
    s.voxelSize = 1.0;
    s.material = Material{"test", 2000, 0.35, 40, 1.2};
    s.cases = {LoadCaseDef{"lc", 1.0, true}};
    s.settings.volfrac = 0.3;
    return s;
}
static SetupItem support(uint32_t f, bool x, bool y, bool z) { SetupItem it; it.kind = ItemKind::Support; it.faces = {f}; it.fix[0] = x; it.fix[1] = y; it.fix[2] = z; return it; }
static SetupItem force(uint32_t f) { SetupItem it; it.kind = ItemKind::Force; it.faces = {f}; it.force[2] = -50; return it; }

static int count(const std::vector<Issue>& v, Issue::Level l) { return int(std::count_if(v.begin(), v.end(), [&](const Issue& i) { return i.level == l; })); }
static bool anyTitle(const std::vector<Issue>& v, const char* s) {
    for (const Issue& i : v) if (i.title.find(s) != std::string::npos) return true;
    return false;
}
static void print(const std::vector<Issue>& v) {
    for (const Issue& i : v) std::printf("    [%s] %s\n", i.level == Issue::Error ? "error" : i.level == Issue::Warning ? "warning" : "tip", i.title.c_str());
}

int main() {
    TriMesh box;
    addBox(box, 0, 0, 0, 10, 20, 30);
    groupFacesByAngle(box, 30.0);
    const uint32_t xm = faceAt(box, 0, 10, 15), xp = faceAt(box, 10, 10, 15);
    VoxelizeOptions vo; vo.h = 1.0;
    const VoxelizeResult vbox = voxelize(box, vo);

    {
        std::printf("1. nothing defined\n");
        const auto v = quickCheck(baseSetup(), box);
        print(v);
        bool dot = false;
        for (const Issue& i : v) for (const auto& f : i.fixes) dot = dot || f.find("click the dot") != std::string::npos;
        tt::checkTrue(count(v, Issue::Error) == 2 && anyTitle(v, "Nothing holds") && anyTitle(v, "No load"), "two errors: no support, no load");
        tt::checkTrue(!dot, "no 'click the dot' step with a single load case");
    }
    {
        std::printf("2. support fixes only Z\n");
        Setup s = baseSetup();
        s.items = {support(xm, false, false, true), force(xp)};
        const auto v = quickCheck(s, box);
        print(v);
        tt::checkTrue(anyTitle(v, "slide along X and Y") && count(v, Issue::Error) == 1, "error: can still slide along X and Y");
    }
    {
        std::printf("3. load on the fixed face\n");
        Setup s = baseSetup();
        s.items = {support(xm, true, true, true), force(xm)};
        const auto v = quickCheck(s, box);
        print(v);
        tt::checkTrue(anyTitle(v, "acts only on faces that are fixed"), "error: load only on fixed faces");
    }
    {
        std::printf("4. clamped face and a force: a good setup\n");
        Setup s = baseSetup();
        s.items = {support(xm, true, true, true), force(xp)};
        const auto q = quickCheck(s, box), f = fullCheck(s, box, vbox);
        print(q); print(f);
        tt::checkTrue(!hasErrors(q) && !hasErrors(f), "no errors (quick and full)");
    }
    {
        std::printf("5. two separate boxes, one held\n");
        TriMesh two;
        addBox(two, 0, 0, 0, 10, 20, 30);
        addBox(two, 15, 0, 0, 10, 20, 30);
        groupFacesByAngle(two, 30.0);
        Setup s = baseSetup();
        s.items = {support(faceAt(two, 0, 10, 15), true, true, true), force(faceAt(two, 10, 10, 15))};
        const VoxelizeResult v2 = voxelize(two, vo);
        const auto f = fullCheck(s, two, v2);
        print(f);
        tt::checkTrue(anyTitle(f, "separate piece") && hasErrors(f), "error: a separate piece is not held");
    }
    {
        std::printf("6. keep-solid share\n");
        Setup s = baseSetup();
        SetupItem keep; keep.kind = ItemKind::KeepSolid; keep.faces = {xm}; keep.depth = 8.0;
        s.items = {support(xm, true, true, true), force(xp), keep};
        const auto f = fullCheck(s, box, vbox);
        print(f);
        tt::checkTrue(anyTitle(f, "Keep-solid regions already use") && hasErrors(f), "volume fraction 0.3: error naming the keep-solid share");
        s.settings.volfrac = 0.95;
        const auto g = fullCheck(s, box, vbox);
        print(g);
        tt::checkTrue(!anyTitle(g, "Keep-solid regions already use"), "volume fraction 0.95: no such error");
    }
    {
        std::printf("7. error explanations\n");
        const char* msgs[] = {"voxelize: no voxel centre lies inside the part; decrease the voxel size",
                              "voxelize: more than 4096 voxels along one axis; increase the voxel size",
                              "Load case 'a' is not held in all three directions: add supports (each of x, y, z must be fixed somewhere).",
                              "Load case 'a' has no force acting on a free degree of freedom.",
                              "A support in 'a' maps to no voxel face. Re-select its faces.",
                              "Optimizer: the keep-solid regions alone exceed the volume fraction limit",
                              "Minimum volume needs a stress limit and/or a compliance limit; without one the optimum is an empty design.",
                              "GpuSolver: coarsest level has 155526 dofs; grid dimensions must be divisible by a higher power of two",
                              "CUDA error in cudaMalloc: out of memory",
                              "cannot open C:/x.stl",
                              "unsupported geometry file type '.obj' (expected .stl, .step or .stp)"};
        bool allSpecific = true;
        for (const char* m : msgs) {
            const Issue i = explainError(m);
            std::printf("    %-60.60s -> %s (step %d)\n", m, i.title.c_str(), i.step);
            allSpecific = allSpecific && i.title != "Something went wrong" && !i.fixes.empty();
        }
        tt::checkTrue(allSpecific, "every known message gets a specific title and a fix");
        const Issue u = explainError("some new failure 42");
        tt::checkTrue(u.title == "Something went wrong" && u.detail == "some new failure 42", "unknown message: generic title, text kept");
    }
    {
        std::printf("8. the sample project\n");
        Setup s = loadSetup(std::string(TOPOPT_SOURCE_DIR) + "/samples/l_bracket.topopt.json");
        const TriMesh m = loadSetupGeometry(s);
        VoxelizeOptions o; o.h = s.voxelSize;
        const auto q = quickCheck(s, m), f = fullCheck(s, m, voxelize(m, o));
        print(q); print(f);
        tt::checkTrue(!hasErrors(q) && !hasErrors(f), "no errors");
    }
    return tt::finish("test_diagnose");
}
