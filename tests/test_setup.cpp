// Milestone 4 validation (headless): faces, picking, mapping face selections onto
// the voxel model, building the problem, and an optimization run driven only by
// face selections. Tolerances fixed before the first run.
//  A. Face grouping at 30 deg: box -> 6 faces; sample L-bracket STL -> 11 faces
//     (8 planes of the L-prism + 3 hole cylinders).
//  B. Picking: a ray straight down onto the bracket's base hits the base's top
//     face at the expected distance (1e-9); faceNearPoint agrees.
//  C. Box 20 x 10 x 5 mm at h = 0.5: support on the x-min face fixes exactly the
//     (ny+1)(nz+1) nodes of that plane; a 100 N force on the x-max face sums to
//     100 N (1e-12) and matches the tributary-area distribution (1e-12).
//  D. Bracket at h = 1 mm: nodes selected through a hole's cylindrical face lie
//     within 1 voxel of the cylinder; a 2 mm keep-solid ring around a 6 mm hole
//     through the 6 mm base has the annulus volume within 15 %; force total
//     exact (1e-12); a load case without supports is rejected; project file
//     round trip preserves the setup.
//  E. Optimization of the bracket (supports in the two base holes, 200 N on the
//     upright hole, keep-solid rings, volume fraction 0.4): stops by a
//     convergence criterion; volume within 1e-3; keep-solid voxels end at
//     density 1 and outside voxels at 0 exactly; grayness <= 5 %; final
//     compliance below that of the first iteration at p = 3.
#include "check.h"
#include "core/setup.h"
#include "gpu/optimizer.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

using namespace topopt;

static void addBox(TriMesh& m, double x0, double y0, double z0, double x1, double y1, double z1) {
    const uint32_t b = uint32_t(m.verts.size());
    for (int k = 0; k < 8; ++k) m.verts.push_back({(k & 1) ? x1 : x0, (k & 2) ? y1 : y0, (k & 4) ? z1 : z0});
    const int f[12][3] = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
                          {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
    for (auto& t : f) m.tris.push_back({b + uint32_t(t[0]), b + uint32_t(t[1]), b + uint32_t(t[2])});
}

static uint32_t faceAt(const TriMesh& m, double x, double y, double z) {
    const double p[3] = {x, y, z};
    return faceNearPoint(m, p);
}

int main() {
    const std::string bracketPath = std::string(TOPOPT_SOURCE_DIR) + "/samples/l_bracket.stl";

    std::printf("A. Face grouping\n");
    TriMesh box;
    addBox(box, 3, -2, 1, 23, 8, 6);
    groupFacesByAngle(box, 30.0);
    tt::checkTrue(box.numFaces == 6, "box: 6 faces");
    TriMesh br = loadSTL(bracketPath);
    groupFacesByAngle(br, 30.0);
    std::printf("  bracket: %zu triangles -> %u faces\n", br.tris.size(), br.numFaces);
    tt::checkTrue(br.numFaces == 11, "bracket STL: 11 faces");
    const auto infos = faceInfos(br);
    double areaSum = 0;
    for (const auto& f : infos) areaSum += f.area;
    tt::checkRel(areaSum, br.area(), 1e-12, "face areas add up to the mesh area");

    std::printf("B. Picking\n");
    {
        const double o[3] = {30, 20, 100}, d[3] = {0, 0, -1};
        double t = 0;
        const long long tri = pickTriangle(br, o, d, &t);
        tt::checkTrue(tri >= 0, "ray hits the part");
        if (tri >= 0) {
            tt::checkRel(t, 94.0, 1e-9, "hit distance (top of the 6 mm base) [mm]");
            const uint32_t f = br.face[size_t(tri)];
            tt::checkTrue(f == faceAt(br, 30, 20, 6) && infos[f].normal[2] > 0.99, "picked face is the base's top face (normal +z)");
        }
        const double o2[3] = {30, 20, 100}, d2[3] = {0, 0, 1};
        tt::checkTrue(pickTriangle(br, o2, d2) < 0, "ray pointing away hits nothing");
    }

    std::printf("C. Box: supports and forces through faces\n");
    {
        VoxelizeOptions vo; vo.h = 0.5;
        const VoxelizeResult v = voxelize(box, vo);
        const FaceVoxelMap map(box, v);
        tt::checkTrue(map.unmatched() == 0, "every voxel face matched to a mesh face");
        Setup s;
        s.material = Material{"test", 2000.0, 0.3, 0.0};
        s.cases.push_back(LoadCaseDef{});
        SetupItem sup; sup.kind = ItemKind::Support; sup.faces = {faceAt(box, 3, 3, 3.5)};
        SetupItem frc; frc.kind = ItemKind::Force; frc.faces = {faceAt(box, 23, 3, 3.5)}; frc.force[2] = -100.0;
        s.items = {sup, frc};
        BuildReport rep;
        const Problem p = buildProblem(box, v, map, s, &rep);
        const Grid& g = p.grid;
        // The box occupies 40 x 20 x 10 voxels inside the padded grid.
        int i0 = g.nx, i1 = -1, j0 = g.ny, j1 = -1, k0 = g.nz, k1 = -1;
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i)
            if (p.cls[g.elem(i, j, k)] != Outside) { i0 = std::min(i0, i); i1 = std::max(i1, i); j0 = std::min(j0, j); j1 = std::max(j1, j); k0 = std::min(k0, k); k1 = std::max(k1, k); }
        size_t fixedCount = 0; bool planeOnly = true;
        for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= g.ny; ++j) for (int i = 0; i <= g.nx; ++i)
            if (p.cases[0].fixed[g.node(i, j, k)]) { ++fixedCount; planeOnly = planeOnly && i == i0 && p.cases[0].fixed[g.node(i, j, k)] == FixAll; }
        std::printf("  fixed nodes: %zu (report %zu)\n", fixedCount, rep.items[0].nodes);
        tt::checkTrue(fixedCount == size_t(21 * 11) && planeOnly && rep.items[0].nodes == fixedCount, "support fixes exactly the 21 x 11 nodes of the x-min plane, all axes");
        std::vector<double> f(g.numDofs(), 0.0);
        for (const auto& l : p.cases[0].load) f[l.first] += l.second;
        double sum = 0, worst = 0;
        for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= g.ny; ++j) for (int i = 0; i <= g.nx; ++i) {
            const size_t n = g.node(i, j, k);
            sum += f[3 * n + 2];
            double expect = 0;
            if (i == i1 + 1 && j >= j0 && j <= j1 + 1 && k >= k0 && k <= k1 + 1) {
                double wgt = 1;
                if (j == j0 || j == j1 + 1) wgt *= 0.5;
                if (k == k0 || k == k1 + 1) wgt *= 0.5;
                expect = -100.0 * wgt / (20.0 * 10.0);
            }
            worst = std::max(worst, std::abs(f[3 * n + 2] - expect) + std::abs(f[3 * n]) + std::abs(f[3 * n + 1]));
        }
        tt::checkRel(sum, -100.0, 1e-12, "sum of nodal forces [N]");
        tt::checkBelow(worst, 1e-12, "nodal forces vs tributary-area distribution (max abs difference, N)");
    }

    std::printf("D. Bracket at h = 1 mm\n");
    VoxelizeOptions vo; vo.h = 1.0;
    const VoxelizeResult v = voxelize(br, vo);
    const FaceVoxelMap map(br, v);
    const uint32_t hole1 = faceAt(br, 48, 10, 3), hole2 = faceAt(br, 48, 30, 3), holeUp = faceAt(br, 3, 20, 39);
    tt::checkTrue(hole1 != hole2 && hole1 != holeUp && hole2 != holeUp, "the three holes are three different faces");
    tt::checkTrue(std::abs(infos[hole1].normal[0]) + std::abs(infos[hole1].normal[1]) + std::abs(infos[hole1].normal[2]) < 0.05, "hole face is a closed cylinder (mean normal ~ 0)");
    Setup s;
    s.geometryPath = bracketPath;
    s.voxelSize = vo.h;
    s.material = Material{"PLA", 3500.0, 0.36, 50.0};
    s.cases.push_back(LoadCaseDef{"pull", 1.0, true});
    {
        SetupItem sup; sup.kind = ItemKind::Support; sup.faces = {hole1, hole2};
        SetupItem frc; frc.kind = ItemKind::Force; frc.faces = {holeUp}; frc.force[0] = 200.0;
        SetupItem keep; keep.kind = ItemKind::KeepSolid; keep.faces = {hole1}; keep.depth = 2.0;
        SetupItem keep2 = keep; keep2.faces = {hole2, holeUp};
        s.items = {sup, frc, keep, keep2};
    }
    BuildReport rep;
    const Problem prob = buildProblem(br, v, map, s, &rep);
    {
        const Grid& g = prob.grid;
        double worst = 0; size_t cnt = 0;
        for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= g.ny; ++j) for (int i = 0; i <= g.nx; ++i) {
            if (!prob.cases[0].fixed[g.node(i, j, k)]) continue;
            ++cnt;
            const double x = g.origin[0] + i * g.h, y = g.origin[1] + j * g.h;
            const double r1 = std::hypot(x - 45, y - 10), r2 = std::hypot(x - 45, y - 30);
            worst = std::max(worst, std::min(std::abs(r1 - 3), std::abs(r2 - 3)));
        }
        std::printf("  support nodes: %zu, farthest from a hole cylinder: %.3f mm\n", cnt, worst);
        tt::checkTrue(cnt > 50, "support selection found nodes on both holes");
        tt::checkBelow(worst, 1.0 * g.h, "support nodes lie within one voxel of the hole surface [mm]");
        const double ring = 3.14159265358979 * (25.0 - 9.0) * 6.0;
        std::printf("  keep-solid ring: %zu voxels = %.1f mm^3 (annulus %.1f mm^3)\n", rep.items[2].voxels, rep.items[2].voxels * g.h * g.h * g.h, ring);
        tt::checkRel(rep.items[2].voxels * g.h * g.h * g.h, ring, 0.15, "keep-solid ring volume vs annulus");
        tt::checkRel(rep.items[1].appliedForce[0], 200.0, 1e-12, "applied force total [N]");
        Setup bad = s;
        bad.items.erase(bad.items.begin()); // remove the support
        bool threw = false;
        try { buildProblem(br, v, map, bad); } catch (const std::exception& e) { threw = true; std::printf("  rejected as expected: %s\n", e.what()); }
        tt::checkTrue(threw, "a load case without supports is rejected with a message");
        saveSetup("test_setup_roundtrip.json", s);
        const Setup r = loadSetup("test_setup_roundtrip.json");
        bool same = r.items.size() == s.items.size() && r.cases.size() == 1 && r.cases[0].name == "pull" && r.voxelSize == s.voxelSize && r.material.E == s.material.E && std::filesystem::equivalent(r.geometryPath, s.geometryPath);
        for (size_t q = 0; same && q < s.items.size(); ++q)
            same = r.items[q].kind == s.items[q].kind && r.items[q].faces == s.items[q].faces && r.items[q].force[0] == s.items[q].force[0] && r.items[q].depth == s.items[q].depth && r.items[q].fix[1] == s.items[q].fix[1];
        tt::checkTrue(same, "project file round trip preserves the setup");
        std::remove("test_setup_roundtrip.json");
    }

    std::printf("E. Optimization driven by the face selections\n");
    {
        OptSettings o;
        o.volfrac = 0.4;
        o.rmin = 2.0;
        gpu::Optimizer opt(prob, o);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        const gpu::EvalResult fin = opt.evaluateCurrent();
        const std::vector<gpu::real> rho = opt.pipeline().physicalDensity();
        double firstP3 = 0, secs = 0;
        for (const auto& h : opt.history()) { if (firstP3 == 0 && h.penal >= 3.0) firstP3 = h.objective; secs += h.seconds; }
        bool passiveOk = true; double gray = 0; size_t nIn = 0, nSolid = 0;
        for (size_t e = 0; e < rho.size(); ++e) {
            if (prob.cls[e] == Outside) passiveOk = passiveOk && rho[e] == 0;
            else { gray += 4.0 * rho[e] * (1.0 - rho[e]); ++nIn; }
            if (prob.cls[e] == Solid) { passiveOk = passiveOk && rho[e] == 1; ++nSolid; }
        }
        std::printf("  %zu iterations (%s), %.1f s, compliance %.4f N mm (first at p=3: %.4f), volume %.4f, %zu keep-solid voxels\n", opt.history().size(), info.stopReason.c_str(), secs, fin.objective, firstP3, fin.volume, nSolid);
        tt::checkTrue(info.stopReason != "maximum iteration count", "stopped by a convergence criterion");
        tt::checkBelow(std::abs(fin.volume - 0.4), 1e-3, "|volume fraction - 0.4|");
        tt::checkTrue(passiveOk && nSolid > 0, "keep-solid voxels are exactly 1, outside voxels exactly 0");
        tt::checkBelow(gray / double(nIn), 0.05, "grayness mean(4 rho (1 - rho))");
        tt::checkTrue(fin.objective < firstP3, "final compliance below the first p = 3 iteration");
    }
    return tt::finish("test_setup");
}
