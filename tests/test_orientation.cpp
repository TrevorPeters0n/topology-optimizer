// Build orientation scoring (src/core/orientation.cpp, THEORY 17.19). CPU only.
// Tolerances fixed before the first run.
//  1. Box 10 x 4 x 20 mm: no direction of the 26 has any overhang (exact); the best is +Y or -Y
//     (largest face, 10 x 20 = 200 mm^2 on the plate, 1e-9); +Z has 40 mm^2 on the plate and a
//     height of 20 mm (1e-9).
//  2. Mushroom from voxels (stem 4 x 4 x 10 mm, cap 16 x 16 x 4 mm on top, 0.5 mm voxels, isosurface
//     at 0.5): built stem down (+Z) the cap's underside needs support, 16^2 - 4^2 = 240 mm^2
//     within 15 % (the isosurface bevels the edges); built cap down (-Z) the overhang is below
//     2 % of that; the ranking puts -Z first.
#include "check.h"
#include "core/isosurface.h"
#include "core/orientation.h"
#include <cmath>
#include <cstdio>

using namespace topopt;

static TriMesh box(double a, double b, double c) {
    TriMesh m;
    for (int k = 0; k < 8; ++k) m.verts.push_back({(k & 1) ? a : 0.0, (k & 2) ? b : 0.0, (k & 4) ? c : 0.0});
    auto quad = [&](uint32_t p, uint32_t q, uint32_t r, uint32_t s) { m.tris.push_back({p, q, r}); m.tris.push_back({p, r, s}); };
    quad(0, 2, 3, 1); quad(4, 5, 7, 6);
    quad(0, 1, 5, 4); quad(2, 6, 7, 3);
    quad(0, 4, 6, 2); quad(1, 3, 7, 5);
    return m;
}

int main() {
    std::printf("1. Box 10 x 4 x 20 mm\n");
    {
        const TriMesh m = box(10, 4, 20);
        tt::checkTrue(m.signedVolume() > 0, "box is oriented outward");
        const auto r = rankBuildOrientations(m);
        double worst = 0;
        for (const auto& o : r) worst = std::max(worst, o.overhangArea);
        std::printf("  best %s: plate %.1f mm^2, height %.1f mm; largest overhang over all 26: %.3g mm^2\n", r[0].name.c_str(), r[0].plateArea, r[0].height, worst);
        tt::checkBelow(worst, 1e-9, "box: no overhang in any direction");
        tt::checkTrue(r[0].name == "+Y" || r[0].name == "-Y", "box: best is +Y or -Y");
        tt::checkRel(r[0].plateArea, 200.0, 1e-9, "box: best plate contact 200 mm^2");
        const double z[3] = {0, 0, 1};
        const BuildOrientation oz = scoreBuildOrientation(m, z);
        tt::checkRel(oz.plateArea, 40.0, 1e-9, "box +Z: plate 40 mm^2");
        tt::checkRel(oz.height, 20.0, 1e-9, "box +Z: height 20 mm");
    }
    std::printf("2. Mushroom from voxels\n");
    {
        Grid g; g.h = 0.5; g.nx = 40; g.ny = 40; g.nz = 36; g.origin[0] = g.origin[1] = -10; g.origin[2] = -2;
        std::vector<float> f(g.numElems(), 0.f);
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            const double x = g.origin[0] + (i + 0.5) * g.h, y = g.origin[1] + (j + 0.5) * g.h, z = g.origin[2] + (k + 0.5) * g.h;
            const bool stem = std::abs(x) < 2 && std::abs(y) < 2 && z > 0 && z < 10;
            const bool cap = std::abs(x) < 8 && std::abs(y) < 8 && z >= 10 && z < 14;
            if (stem || cap) f[g.elem(i, j, k)] = 1.f;
        }
        const TriMesh m = extractIsosurface(g, f, 0.5f);
        const double up[3] = {0, 0, 1}, down[3] = {0, 0, -1};
        const BuildOrientation a = scoreBuildOrientation(m, up), b = scoreBuildOrientation(m, down);
        const auto r = rankBuildOrientations(m);
        std::printf("  %zu triangles; stem down: overhang %.1f mm^2, plate %.1f; cap down: overhang %.2f mm^2, plate %.1f; best %s\n", m.numTris(),
                    a.overhangArea, a.plateArea, b.overhangArea, b.plateArea, r[0].name.c_str());
        tt::checkRel(a.overhangArea, 240.0, 0.15, "mushroom stem down: cap underside needs support");
        tt::checkBelow(b.overhangArea, 0.02 * 240.0, "mushroom cap down: (almost) no overhang");
        tt::checkTrue(r[0].name == "-Z", "mushroom: best direction is -Z");
    }
    return tt::finish("test_orientation");
}
