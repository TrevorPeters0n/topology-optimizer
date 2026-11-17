// Diagnostic (not pass/fail): which surface-extrapolation variant reads the peak stress
// at a hole best? Same plane-strain plate with hole as tests/test_surface_stress.cpp,
// partial-volume voxels with finely sampled fill fractions.
#include "core/mesh_query.h"
#include "gpu/analysis.h"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace topopt;

// Closed surface of the quarter plate {0 <= x,y <= L, r >= a} x [0, t].
static TriMesh quarterPlate(double a, double L, double t, int arcSegments) {
    const double pi = 3.14159265358979323846;
    std::vector<std::array<double, 2>> poly; // counter-clockwise seen from +z
    poly.push_back({a, 0}); poly.push_back({L, 0}); poly.push_back({L, L}); poly.push_back({0, L}); poly.push_back({0, a});
    for (int k = 1; k < arcSegments; ++k) {
        const double th = 0.5 * pi * (1.0 - double(k) / arcSegments);
        poly.push_back({a * std::cos(th), a * std::sin(th)});
    }
    TriMesh m;
    const uint32_t n = uint32_t(poly.size());
    for (uint32_t i = 0; i < n; ++i) m.verts.push_back({poly[i][0], poly[i][1], 0.0});
    for (uint32_t i = 0; i < n; ++i) m.verts.push_back({poly[i][0], poly[i][1], t});
    // Caps: the region is star-shaped about the far corner (vertex 2), so a fan from there works.
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t j = (i + 1) % n;
        if (i == 2 || j == 2) continue;
        m.tris.push_back({2 + n, i + n, j + n}); // top, normal +z
        m.tris.push_back({2, j, i});             // bottom, normal -z
    }
    for (uint32_t i = 0; i < n; ++i) { // side walls, outward
        const uint32_t j = (i + 1) % n;
        m.tris.push_back({i, j, j + n});
        m.tris.push_back({i, j + n, i + n});
    }
    return m;
}

static int run();
int main() { try { return run(); } catch (const std::exception& e) { std::printf("error: %s\n", e.what()); return 1; } }
static int run() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const double S = 10.0, E = 2000.0, nu = 0.3;
    const double exact = 3.03 * S * std::sqrt(1 - nu + nu * nu);
    struct Variant { const char* name; gpu::SurfaceExtrapolation o; };
    const Variant variants[] = {
        {"linear    d 0.0-1.5", {1, 0.0, 1.5}}, {"linear    d 0.0-1.0", {1, 0.0, 1.0}}, {"linear    d 0.5-1.5", {1, 0.5, 1.5}},
        {"quadratic d 0.0-1.5", {2, 0.0, 1.5}}, {"quadratic d 0.0-1.0", {2, 0.0, 1.0}}, {"quadratic d 0.5-1.5", {2, 0.5, 1.5}},
        {"quadratic d 1.0-2.0", {2, 1.0, 2.0}},
    };
    std::printf("Exact peak von Mises %.3f MPa. Error of the extrapolated surface peak:\n%-22s", exact, "variant");
    for (int a : {4, 6, 8, 12, 16}) std::printf("  hole %2d", 2 * a);
    std::printf("   (voxels across)\n");
    std::vector<std::vector<double>> err(std::size(variants));
    std::vector<double> raw;
    for (int a : {4, 6, 8, 12, 16}) {
        const int n = 20 * a, nz = a <= 4 ? 2 : (a <= 8 ? 4 : 8); // powers of two so the multigrid hierarchy is deep
        Problem p;
        p.grid.nx = n; p.grid.ny = n; p.grid.nz = std::max(2, nz); p.grid.h = 1.0;
        p.material = Material{"t", E, nu, 0.0};
        const Grid& g = p.grid;
        const TriMesh mesh = quarterPlate(a, n, g.nz, 256);
        LoadCase lc; lc.name = "tension"; lc.fixed.assign(g.numNodes(), 0);
        for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= n; ++j) for (int i = 0; i <= n; ++i) {
            uint8_t msk = FixZ;
            if (i == 0) msk |= FixX;
            if (j == 0) msk |= FixY;
            lc.fixed[g.node(i, j, k)] = msk;
            if (i == n) lc.load.emplace_back(uint32_t(3 * g.node(i, j, k)), S * ((j == 0 || j == n) ? 0.5 : 1.0) * ((k == 0 || k == g.nz) ? 0.5 : 1.0));
        }
        p.cases.push_back(lc);
        OptSettings s; s.solverRtol = 1e-9; s.solverMaxIter = 3000;
        const std::vector<float> fill = voxelFill(mesh, g, 8);
        p.cls.assign(g.numElems(), Outside);
        for (size_t e = 0; e < fill.size(); ++e) if (fill[e] > 0) p.cls[e] = Design;
        const gpu::Analysis an = gpu::analyzeDensity(p, s, fill, 1.0);
        double r = 0;
        for (float v : an.vonMises[0]) r = std::max(r, double(v));
        raw.push_back(r / exact - 1);
        for (size_t q = 0; q < std::size(variants); ++q) err[q].push_back(gpu::surfacePeakStress(g, mesh, an.vonMises[0], variants[q].o) / exact - 1);
    }
    std::printf("%-22s", "no extrapolation");
    for (double e : raw) std::printf("  %+6.1f%%", 100 * e);
    std::printf("\n");
    for (size_t q = 0; q < std::size(variants); ++q) {
        std::printf("%-22s", variants[q].name);
        for (double e : err[q]) std::printf("  %+6.1f%%", 100 * e);
        std::printf("\n");
    }
    return 0;
}
