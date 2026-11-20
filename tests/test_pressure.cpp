// Pressure loads (ItemKind::Pressure, setup.cpp). The load is applied on the
// voxel model's boundary quads, -p h^2 n per quad. Expectations:
//  1. box 10 x 20 x 30 mm (faces on voxel boundaries), 0.5 MPa on the +z face:
//     resultant (0, 0, -100) N to 1e-9
//  2. same pressure on all six faces: resultant 0 to 1e-9 (closed surface)
//  3. half of a cylinder's side (radius 7.3 mm, height 10 mm, 1 mm voxels),
//     0.5 MPa: resultant along x equals -p * projected area (2 R H = 146 mm^2,
//     -73 N) within one voxel row of the staircase (p h H = 5 N); y and z
//     components 0 to 1e-9 (symmetry about y = 0 holds for the voxelization of a
//     mesh that is symmetric about it, and the z faces are not loaded)
#include "check.h"
#include "core/setup.h"
#include "core/voxelize.h"
#include <cmath>

using namespace topopt;

static TriMesh box(double sx, double sy, double sz) {
    TriMesh m;
    for (int k = 0; k < 2; ++k) for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) m.verts.push_back({i * sx, j * sy, k * sz});
    auto q = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) { m.tris.push_back({a, b, c}); m.tris.push_back({a, c, d}); };
    q(0, 2, 3, 1); q(4, 5, 7, 6); q(0, 1, 5, 4); q(2, 6, 7, 3); q(0, 4, 6, 2); q(1, 3, 7, 5);
    if (m.signedVolume() < 0) m.flipOrientation();
    groupFacesByAngle(m, 30.0);
    return m;
}

static uint32_t faceWithNormal(const TriMesh& m, int axis, double sign) {
    const auto inf = faceInfos(m);
    for (uint32_t f = 0; f < inf.size(); ++f) if (inf[f].normal[axis] * sign > 0.9) return f;
    return ~0u;
}

// Cylinder along z, faces: 0 bottom, 1 top, 2 side with x > 0, 3 side with x < 0.
static TriMesh cylinder(double R, double H, int seg) {
    const double pi = 3.14159265358979323846;
    TriMesh m;
    for (int z = 0; z < 2; ++z)
        for (int k = 0; k < seg; ++k) m.verts.push_back({R * std::cos(2 * pi * k / seg), R * std::sin(2 * pi * k / seg), z * H});
    m.verts.push_back({0, 0, 0});
    m.verts.push_back({0, 0, H});
    const uint32_t cb = 2 * seg, ct = 2 * seg + 1;
    for (int k = 0; k < seg; ++k) {
        const uint32_t a = k, b = (k + 1) % seg;
        m.tris.push_back({cb, b, a}); m.face.push_back(0);
        m.tris.push_back({ct, uint32_t(seg) + a, uint32_t(seg) + b}); m.face.push_back(1);
        const uint32_t side = std::cos(2 * pi * (k + 0.5) / seg) > 0 ? 2 : 3;
        m.tris.push_back({a, b, uint32_t(seg) + b}); m.face.push_back(side);
        m.tris.push_back({a, uint32_t(seg) + b, uint32_t(seg) + a}); m.face.push_back(side);
    }
    m.numFaces = 4;
    return m;
}

static void resultant(const Problem& p, int lc, double F[3]) {
    F[0] = F[1] = F[2] = 0;
    for (const auto& l : p.cases[lc].load) F[l.first % 3] += l.second;
}

int main() {
    {
        const TriMesh m = box(10, 20, 30);
        VoxelizeOptions o; o.h = 1.0;
        const VoxelizeResult vox = voxelize(m, o);
        std::printf("box: %zu voxels (exact volume 6000)\n", vox.inside);
        const FaceVoxelMap map(m, vox);
        Setup s;
        s.cases = {LoadCaseDef{"top", 1.0, true}, LoadCaseDef{"all", 1.0, true}};
        for (int c = 0; c < 2; ++c) {
            SetupItem sup; sup.kind = ItemKind::Support; sup.loadCase = c; sup.faces = {faceWithNormal(m, 2, -1)};
            s.items.push_back(sup);
        }
        SetupItem top; top.kind = ItemKind::Pressure; top.loadCase = 0; top.pressure = 0.5; top.faces = {faceWithNormal(m, 2, 1)};
        SetupItem all; all.kind = ItemKind::Pressure; all.loadCase = 1; all.pressure = 0.5; all.faces = {0, 1, 2, 3, 4, 5};
        s.items.push_back(top);
        s.items.push_back(all);
        const Problem p = buildProblem(m, vox, map, s);
        double F[3];
        resultant(p, 0, F);
        std::printf("1. +z face: resultant (%.9g, %.9g, %.9g) N\n", F[0], F[1], F[2]);
        tt::checkTrue(std::abs(F[0]) < 1e-9 && std::abs(F[1]) < 1e-9 && std::abs(F[2] + 100.0) < 1e-9, "resultant (0, 0, -100) N");
        // Case 2: loads on fixed dofs are in the list too (they are simply not used by the solver).
        resultant(p, 1, F);
        std::printf("2. all faces: resultant (%.3g, %.3g, %.3g) N\n", F[0], F[1], F[2]);
        tt::checkTrue(std::abs(F[0]) < 1e-9 && std::abs(F[1]) < 1e-9 && std::abs(F[2]) < 1e-9, "closed surface: resultant 0");
    }
    {
        const double R = 7.3, H = 10, pr = 0.5;
        const TriMesh m = cylinder(R, H, 128);
        VoxelizeOptions o; o.h = 1.0;
        const VoxelizeResult vox = voxelize(m, o);
        const FaceVoxelMap map(m, vox);
        Setup s;
        s.cases = {LoadCaseDef{"side", 1.0, true}};
        SetupItem sup; sup.kind = ItemKind::Support; sup.loadCase = 0; sup.faces = {0};
        SetupItem prs; prs.kind = ItemKind::Pressure; prs.loadCase = 0; prs.pressure = pr; prs.faces = {2};
        s.items = {sup, prs};
        const Problem p = buildProblem(m, vox, map, s);
        double F[3];
        resultant(p, 0, F);
        const double expect = -pr * 2 * R * H;
        std::printf("3. half cylinder side: resultant (%.6g, %.3g, %.3g) N, -p * projected area = %.6g N\n", F[0], F[1], F[2], expect);
        tt::checkBelow(std::abs(F[0] - expect), pr * 1.0 * H, "x resultant within one voxel row of -p * 2 R H [N]");
        tt::checkTrue(std::abs(F[1]) < 1e-9 && std::abs(F[2]) < 1e-9, "y and z resultants 0");
    }
    return tt::finish("test_pressure");
}
