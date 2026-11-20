// Saved projects and face numbering (setup.cpp: saveSetup with the mesh,
// rematchFaces). Exact expectations:
//  1. same mesh: nothing to report, selections unchanged
//  2. same geometry, face ids permuted (as a re-export can do): every selection
//     follows its face, one message per moved face
//  3. the box made taller: all three selected faces changed (area or position),
//     all are dropped with a message each; made longer in x instead, a selected
//     -x face is unchanged and kept silently
#include "check.h"
#include "core/setup.h"
#include <algorithm>
#include <cstdio>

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

int main() {
    const TriMesh m = box(10, 20, 30);
    std::printf("box: %u faces\n", m.numFaces);
    tt::checkTrue(m.numFaces == 6, "six faces");
    Setup s;
    s.geometryPath = "box.stl";
    s.cases.push_back(LoadCaseDef{});
    SetupItem sup; sup.kind = ItemKind::Support; sup.faces = {faceWithNormal(m, 0, -1)};
    SetupItem frc; frc.kind = ItemKind::Force; frc.faces = {faceWithNormal(m, 0, 1), faceWithNormal(m, 2, 1)}; frc.force[2] = -10;
    s.items = {sup, frc};
    saveSetup("test_fingerprint.topopt.json", s, &m);

    {
        std::printf("1. same mesh\n");
        Setup r = loadSetup("test_fingerprint.topopt.json");
        tt::checkTrue(r.items[0].fingerprints.size() == 1 && r.items[1].fingerprints.size() == 2, "fingerprints saved and loaded");
        const auto msgs = rematchFaces(r, m);
        tt::checkTrue(msgs.empty() && r.items[0].faces == s.items[0].faces && r.items[1].faces == s.items[1].faces, "nothing changed");
    }
    {
        std::printf("2. face ids permuted\n");
        TriMesh p = m;
        const uint32_t perm[6] = {3, 5, 0, 4, 1, 2};
        for (auto& f : p.face) f = perm[f];
        Setup r = loadSetup("test_fingerprint.topopt.json");
        const auto msgs = rematchFaces(r, p);
        for (const auto& x : msgs) std::printf("    %s\n", x.c_str());
        bool ok = r.items[0].faces.size() == 1 && r.items[1].faces.size() == 2;
        ok = ok && r.items[0].faces[0] == perm[s.items[0].faces[0]];
        for (int k = 0; k < 2 && ok; ++k) ok = r.items[1].faces[k] == perm[s.items[1].faces[k]];
        tt::checkTrue(ok, "every selection follows its face");
        size_t moved = 0;
        for (uint32_t f : {s.items[0].faces[0], s.items[1].faces[0], s.items[1].faces[1]}) moved += perm[f] != f;
        tt::checkTrue(msgs.size() == moved, "one message per moved face");
    }
    {
        std::printf("3. the +z face changed (box made taller)\n");
        const TriMesh t = box(10, 20, 40);
        Setup r = loadSetup("test_fingerprint.topopt.json");
        const auto msgs = rematchFaces(r, t);
        for (const auto& x : msgs) std::printf("    %s\n", x.c_str());
        // The -x and +x faces span z, so they changed area too; the +z face kept its area but moved.
        const bool supGone = r.items[0].faces.empty(), frcGone = r.items[1].faces.empty();
        tt::checkTrue(supGone && frcGone && msgs.size() == 3, "all three selected faces changed shape: dropped, three messages");
    }
    {
        std::printf("3b. box made longer in x: the selected -x face is unchanged\n");
        // Select only the -x face, then lengthen the box along x: the -x face keeps its area and position.
        Setup s2 = s;
        s2.items = {sup};
        saveSetup("test_fingerprint2.topopt.json", s2, &m);
        const TriMesh t = box(15, 20, 30);
        Setup r = loadSetup("test_fingerprint2.topopt.json");
        const auto msgs = rematchFaces(r, t);
        tt::checkTrue(msgs.empty() && r.items[0].faces.size() == 1 && r.items[0].faces[0] == faceWithNormal(t, 0, -1), "unchanged face kept without a message");
    }
    std::remove("test_fingerprint.topopt.json");
    std::remove("test_fingerprint2.topopt.json");
    return tt::finish("test_fingerprint");
}
