// Wall thickness by inward rays (src/core/wall_thickness.cpp, THEORY 17.14). CPU only.
// Tolerances fixed before the first run.
//  1. Box 10 x 4 x 20 mm (12 triangles): every triangle measures exactly the box size across its
//     face (4, 10 or 20 mm; 1e-9); the area thinner than 5 mm is the two 10 x 20 faces (400 mm^2).
//  2. Tube, outer radius 5, inner 3.5 mm, 20 mm long, 256 segments: side triangles measure
//     1.5 mm within 1 %, end-cap triangles 20 mm within 1e-9.
//  3. A 0.3 mm slab is found: minimum 0.3 mm (1e-9).
//  4. A generated hole mount (hole 4, boss 10 mm, exported smoothed at 0.25 mm): the boss wall
//     (3 mm) is measured within one export step (0.25 mm) on the hole wall, and with the feature
//     exemption all of the hole mount's thin surface is set apart (none counted).
#include "check.h"
#include "core/generate.h"
#include "core/wall_thickness.h"
#include <cmath>
#include <cstdio>

using namespace topopt;
static const double kPi = 3.14159265358979323846;

static TriMesh box(double a, double b, double c) {
    TriMesh m;
    for (int k = 0; k < 8; ++k) m.verts.push_back({(k & 1) ? a : 0.0, (k & 2) ? b : 0.0, (k & 4) ? c : 0.0});
    auto quad = [&](uint32_t p, uint32_t q, uint32_t r, uint32_t s) { m.tris.push_back({p, q, r}); m.tris.push_back({p, r, s}); };
    quad(0, 2, 3, 1); quad(4, 5, 7, 6); // z = 0 (down), z = c (up)
    quad(0, 1, 5, 4); quad(2, 6, 7, 3); // y = 0, y = b
    quad(0, 4, 6, 2); quad(1, 3, 7, 5); // x = 0, x = a
    return m;
}

static TriMesh tube(double ro, double ri, double L, int n) {
    TriMesh m;
    for (int k = 0; k < n; ++k) {
        const double t = 2 * kPi * k / n;
        m.verts.push_back({ro * std::cos(t), ro * std::sin(t), 0.0});
        m.verts.push_back({ro * std::cos(t), ro * std::sin(t), L});
        m.verts.push_back({ri * std::cos(t), ri * std::sin(t), 0.0});
        m.verts.push_back({ri * std::cos(t), ri * std::sin(t), L});
    }
    for (int k = 0; k < n; ++k) {
        const uint32_t a = 4 * k, b = 4 * ((k + 1) % n);
        m.tris.push_back({a, b, b + 1}); m.tris.push_back({a, b + 1, a + 1});              // outer, facing out
        m.tris.push_back({a + 2, a + 3, b + 3}); m.tris.push_back({a + 2, b + 3, b + 2});  // inner, facing the axis
        m.tris.push_back({a + 1, b + 1, b + 3}); m.tris.push_back({a + 1, b + 3, a + 3});  // top cap
        m.tris.push_back({a, a + 2, b + 2}); m.tris.push_back({a, b + 2, b});              // bottom cap
    }
    return m;
}

int main() {
    std::printf("1. Box\n");
    {
        const TriMesh m = box(10, 4, 20);
        std::printf("  signed volume %.3f (800 expected)\n", m.signedVolume());
        const auto th = wallThickness(m);
        double worst = 0;
        for (size_t t = 0; t < m.tris.size(); ++t) {
            double n[3];
            const auto& p0 = m.verts[m.tris[t][0]], &p1 = m.verts[m.tris[t][1]], &p2 = m.verts[m.tris[t][2]];
            const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]}, e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            n[0] = e1[1] * e2[2] - e1[2] * e2[1]; n[1] = e1[2] * e2[0] - e1[0] * e2[2]; n[2] = e1[0] * e2[1] - e1[1] * e2[0];
            const double want = std::abs(n[0]) > 0 ? 10.0 : std::abs(n[1]) > 0 ? 4.0 : 20.0;
            worst = std::max(worst, std::abs(th[t] - want));
        }
        tt::checkBelow(worst, 1e-9, "box: every triangle measures the box size across its face [mm]");
        const ThicknessReport r = summarizeThickness(m, th, 5.0);
        tt::checkRel(r.areaBelow, 400.0, 1e-9, "box: area thinner than 5 mm");
    }
    std::printf("2. Tube\n");
    {
        const TriMesh m = tube(5, 3.5, 20, 256);
        const auto th = wallThickness(m);
        double worstSide = 0, worstCap = 0;
        for (size_t t = 0; t < m.tris.size(); ++t) {
            const int kind = int((t / 2) % 4); // 0 outer, 1 inner, 2 top, 3 bottom
            if (kind < 2) worstSide = std::max(worstSide, std::abs(th[t] - 1.5) / 1.5);
            else worstCap = std::max(worstCap, std::abs(th[t] - 20.0));
        }
        std::printf("  side worst relative error %.2e, caps worst error %.2e mm\n", worstSide, worstCap);
        tt::checkBelow(worstSide, 0.01, "tube: side walls measure 1.5 mm (relative)");
        tt::checkBelow(worstCap, 1e-9, "tube: end caps measure the length [mm]");
    }
    std::printf("3. Thin slab\n");
    {
        const TriMesh m = box(10, 0.3, 5);
        const ThicknessReport r = summarizeThickness(m, wallThickness(m), 2.0);
        tt::checkRel(r.minimum, 0.3, 1e-9, "0.3 mm slab: thinnest wall");
    }
    std::printf("4. Generated hole mount\n");
    {
        GenerateSetup s;
        s.voxelSize = 0.5;
        Feature hm; hm.kind = FeatureKind::HoleMount; hm.holeDia = 4; hm.bossDia = 10; hm.height = 6; hm.keepClear = false;
        s.features = {hm};
        for (double& mg : s.margin) mg = 2;
        const GenerateModel gm = buildGenerated(s);
        const TriMesh m = generatedSurface(s, gm.problem.grid, std::vector<float>(gm.problem.grid.numElems(), 0.0f), 0.5f, 2, 10);
        const auto th = wallThickness(m);
        double sum = 0, worst = 0;
        int n = 0;
        for (size_t t = 0; t < m.tris.size(); ++t) {
            double c[3] = {0, 0, 0};
            for (int k = 0; k < 3; ++k) for (int a = 0; a < 3; ++a) c[a] += m.verts[m.tris[t][k]][a] / 3;
            const double r = std::hypot(c[0], c[1]);
            if (r > 2.3 || std::abs(c[2]) > 2.5) continue; // hole wall, away from the ends
            sum += th[t]; ++n;
            worst = std::max(worst, std::abs(th[t] - 3.0));
        }
        std::printf("  %d hole-wall triangles: mean %.3f mm, worst deviation from 3 mm %.3f mm\n", n, sum / n, worst);
        tt::checkBelow(worst, 0.25, "hole mount: boss wall measured within one export step [mm]");
        auto exempt = [&](size_t, const double* a, const double* b) {
            const double mid[3] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
            return featureSolidSdf(hm, mid) < 0;
        };
        const ThicknessReport r = summarizeThickness(m, th, 3.5, exempt);
        std::printf("  thinner than 3.5 mm: counted %.4g mm^2, set apart as feature walls %.4g mm^2\n", r.areaBelow, r.exemptAreaBelow);
        tt::checkTrue(r.areaBelow == 0 && r.exemptAreaBelow > 0, "hole mount: thin feature walls are set apart, none counted");
    }
    return tt::finish("test_wall_thickness");
}
