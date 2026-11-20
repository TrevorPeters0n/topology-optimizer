// Partial-volume fill fractions computed only at boundary voxels (voxelFill)
// against the earlier method that supersamples every voxel (voxelFillDense).
//
// Both classify the same sample points with the same voxelizer, so in exact
// arithmetic they agree exactly: a voxel whose centre is farther than half its
// diagonal from the surface lies entirely on one side of it. The block-wise
// method computes sample positions from a shifted origin, which can move a
// sample by a rounding error; a sample that lies within ~1e-15 mm of the
// surface could then change sides. Tolerances (fixed before the first run):
//   1. sphere (radius 10.3 voxels) and the sample L-bracket (1 mm voxels),
//      sub = 8, grids small enough that the dense method is not capped:
//        voxels that differ at all            <= 0.1 % of boundary voxels
//        largest difference                   <= 2 samples (2/512)
//        total volume difference              <= 1e-5 relative
//   2. sphere: sum(fill) h^3 against the mesh's enclosed volume within 0.3 %
//      (sampling error only; the voxel-centre count is reported for contrast).
//   3. reported, no threshold: time and peak sample-buffer size at about 2 M
//      voxels (the bracket at 0.4 mm), where the dense method had to drop to
//      sub = 5.
#include "check.h"
#include "core/mesh.h"
#include "core/mesh_query.h"
#include "core/voxelize.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

using namespace topopt;

static TriMesh uvSphere(double r, int nLat, int nLon) {
    const double pi = 3.14159265358979323846;
    TriMesh m;
    m.verts.push_back({0, 0, r});
    for (int i = 1; i < nLat; ++i) {
        const double th = pi * i / nLat;
        for (int j = 0; j < nLon; ++j) {
            const double ph = 2 * pi * j / nLon;
            m.verts.push_back({r * std::sin(th) * std::cos(ph), r * std::sin(th) * std::sin(ph), r * std::cos(th)});
        }
    }
    m.verts.push_back({0, 0, -r});
    const uint32_t south = uint32_t(m.verts.size() - 1);
    auto ring = [&](int i, int j) { return uint32_t(1 + (i - 1) * nLon + (j % nLon)); };
    for (int j = 0; j < nLon; ++j) m.tris.push_back({0, ring(1, j), ring(1, j + 1)});
    for (int i = 1; i < nLat - 1; ++i)
        for (int j = 0; j < nLon; ++j) {
            m.tris.push_back({ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)});
            m.tris.push_back({ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)});
        }
    for (int j = 0; j < nLon; ++j) m.tris.push_back({south, ring(nLat - 1, j + 1), ring(nLat - 1, j)});
    if (m.signedVolume() < 0) m.flipOrientation();
    return m;
}

static void compare(const char* name, const TriMesh& mesh, const Grid& g) {
    std::printf("%s: grid %d x %d x %d (%zu voxels), h = %.3g mm\n", name, g.nx, g.ny, g.nz, g.numElems(), g.h);
    FillStats st;
    auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> a = voxelFill(mesh, g, 8, &st);
    auto t1 = std::chrono::steady_clock::now();
    const std::vector<float> b = voxelFillDense(mesh, g, 8);
    auto t2 = std::chrono::steady_clock::now();
    size_t differ = 0;
    double maxd = 0, va = 0, vb = 0;
    for (size_t e = 0; e < a.size(); ++e) {
        const double d = std::fabs(double(a[e]) - b[e]);
        if (d > 0) ++differ;
        maxd = std::fmax(maxd, d);
        va += a[e]; vb += b[e];
    }
    std::printf("  boundary voxels %zu in %zu blocks; boundary-only %.2f s, dense %.2f s\n", st.boundaryVoxels, st.blocks,
                std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
    std::printf("  voxels that differ: %zu, largest difference %.3g samples\n", differ, maxd * 512);
    tt::checkBelow(double(differ) / double(std::max<size_t>(1, st.boundaryVoxels)), 1e-3, "fraction of boundary voxels that differ");
    tt::checkBelow(maxd * 512, 2.0, "largest difference [samples of 512]");
    tt::checkRel(va, vb, 1e-5, "total fill volume [voxels]");
}

int main() {
    // 1 + 2. Sphere.
    {
        const TriMesh s = uvSphere(10.3, 64, 128);
        Grid g;
        g.nx = g.ny = g.nz = 24; g.h = 1.0;
        for (int a = 0; a < 3; ++a) g.origin[a] = -12.0 + 0.137 * (a + 1);
        compare("sphere r = 10.3", s, g);
        const std::vector<float> f = voxelFill(s, g, 8);
        double v = 0;
        for (float x : f) v += x;
        const VoxelizeResult vr = voxelizeOnGrid(s, g);
        std::printf("  voxel-centre count %zu (%.3f %% off)\n", vr.inside, 100.0 * (double(vr.inside) / s.signedVolume() - 1.0));
        tt::checkRel(v, s.signedVolume(), 3e-3, "sum of fill fractions vs enclosed mesh volume [mm^3]");
    }
    // 1. Sample bracket at 1 mm.
    const std::string stl = std::string(TOPOPT_SOURCE_DIR) + "/samples/l_bracket.stl";
    const TriMesh br = loadSTL(stl);
    {
        VoxelizeOptions o; o.h = 1.0;
        compare("L-bracket", br, voxelGridFor(br, o));
    }
    // 3. About 2 M voxels.
    {
        VoxelizeOptions o; o.h = 0.4;
        const Grid g = voxelGridFor(br, o);
        FillStats st;
        auto t0 = std::chrono::steady_clock::now();
        const std::vector<float> f = voxelFill(br, g, 8, &st);
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int C = 16;
        std::printf("L-bracket at 0.4 mm: %zu voxels, %zu boundary voxels sampled at %d^3 in %.2f s; per-block sample buffer %.1f MB per thread\n",
                    g.numElems(), st.boundaryVoxels, st.sub, t, std::pow(double(C * st.sub), 3) / 1e6);
        int denseSub = 8;
        while (denseSub > 1 && double(g.numElems()) * denseSub * denseSub * denseSub > 3.0e8) --denseSub;
        std::printf("  (the dense method would have used %d^3 samples per voxel, %.0f MB of sample buffers)\n", denseSub,
                    2.0 * double(g.numElems()) * denseSub * denseSub * denseSub / 1e6);
        tt::checkTrue(st.sub == 8, "8^3 sampling kept at ~2 M voxels");
    }
    return tt::finish("test_fill");
}
