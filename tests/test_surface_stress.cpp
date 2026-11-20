// Validation of stresses at a curved surface (docs/THEORY.md section 12).
//
// Plate with a circular hole in uniaxial tension, quarter model, plate width and
// length 10 hole diameters, plane strain (u_z = 0 everywhere, so thickness plays
// no role). Exact in-plane solution (Kirsch): hoop stress 3 S at the hole edge;
// finite width raises it to 3.03 S (Heywood: Kt_net = 2 + (1 - d/W)^3). In plane
// strain sigma_zz = nu (sigma_xx + sigma_yy), so the peak von Mises stress is
//     3.03 S sqrt(1 - nu + nu^2).
//
// How the thresholds below came about (they are NOT a-priori predictions):
//   The first version of this test took its tolerances (25 % / 10 % / 6 % for
//   holes 8 / 16 / 32 voxels across) from a 2D plane-stress diagnostic and used
//   linear extrapolation with 4x4x4 fill sampling. It measured -23.5 %, -10.1 %,
//   -0.2 % and failed the middle one by a hair. Investigating instead of
//   loosening showed two things (tests/diag_surface_variants.cpp):
//     - the coarse fill sampling made the numbers noisy; with fine sampling the
//       linear method gives -27.1 %, -11.4 %, -4.1 %, so the earlier values had
//       been flattered by noise;
//     - the stress falls so steeply and with such curvature away from the hole
//       that linear extrapolation reads low; quadratic gives -28.2 %, -10.7 %
//       (12 across), -6.5 %, -2.7 % (24 across), -0.4 %.
//   A hole 8 voxels across is simply under-resolved for any variant.
//   Later (HANDOFF item 4) voxelFill stopped reducing the sampling on large
//   grids. The 32-across case (819 k voxels) had been run at 7^3 samples per
//   voxel and gave -0.4 %; at the full 8^3 it gives -1.6 %. The other rows did
//   not change (they were already at 8^3). Threshold unchanged.
//   The thresholds are therefore set from those measurements with margin, as a
//   regression guard for the adopted method (quadratic, fine fill sampling):
//  1. Partial-volume model + surface extrapolation (the library path:
//     voxelFill -> analyzeDensity -> surfacePeakStress):
//       hole 12 voxels across: within 15 %
//       hole 16 voxels across: within 10 %
//       hole 24 voxels across: within  5 %
//       hole 32 voxels across: within  3 %
//       the error shrinks with every refinement, and every value is an
//       under-estimate (the documented direction of the error).
//     Hole 8 voxels across: reported only (about -28 %).
//  2. For comparison, reported: the all-or-nothing voxel model's raw maximum.
//     (In 2D plane stress it does not converge: -25 %, -11 %, +2 %, +14 % for
//     8 .. 64 voxels across, see tests/diag_stress_hole.cpp.)
//  3. Export with the part's surface ramp: a solid block with a cylindrical hole
//     (radius 8 voxels) is exported; hole-wall vertices must lie on the true
//     cylinder: |mean radius - a| <= 0.05 voxel, scatter (std) <= 0.05 voxel.
//     Without the ramp the same numbers are reported for contrast.
#include "check.h"
#include "core/isosurface.h"
#include "core/mesh_query.h"
#include "gpu/analysis.h"
#include <cmath>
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

int main() {
    const double S = 10.0, E = 2000.0, nu = 0.3;
    const double exact = 3.03 * S * std::sqrt(1 - nu + nu * nu);
    std::printf("1./2. Plate with hole, plane strain, remote stress %.1f MPa: exact peak von Mises %.3f MPa\n", S, exact);
    std::printf("  %8s %9s | %26s | %26s\n", "hole/h", "voxels", "partial volume + surface", "all-or-nothing, raw max");
    double errPV[5], errBin[5];
    int row = 0;
    for (int a : {4, 6, 8, 12, 16}) {
        const int n = 20 * a, nz = a <= 4 ? 2 : (a <= 8 ? 4 : 8); // powers of two: deep multigrid hierarchy
        Problem p;
        p.grid.nx = n; p.grid.ny = n; p.grid.nz = nz; p.grid.h = 1.0;
        p.material = Material{"t", E, nu, 0.0};
        const Grid& g = p.grid;
        const TriMesh mesh = quarterPlate(a, n, nz, 256);
        LoadCase lc; lc.name = "tension"; lc.fixed.assign(g.numNodes(), 0);
        for (int k = 0; k <= nz; ++k) for (int j = 0; j <= n; ++j) for (int i = 0; i <= n; ++i) {
            uint8_t msk = FixZ;                 // plane strain
            if (i == 0) msk |= FixX;            // symmetry planes
            if (j == 0) msk |= FixY;
            lc.fixed[g.node(i, j, k)] = msk;
            if (i == n) {
                const double w = ((j == 0 || j == n) ? 0.5 : 1.0) * ((k == 0 || k == nz) ? 0.5 : 1.0);
                lc.load.emplace_back(uint32_t(3 * g.node(i, j, k)), S * w);
            }
        }
        p.cases.push_back(lc);
        OptSettings s; s.solverRtol = 1e-9; s.solverMaxIter = 2000;

        // Partial-volume model through the library path.
        const std::vector<float> fill = voxelFill(mesh, g);
        p.cls.assign(g.numElems(), Outside);
        for (size_t e = 0; e < fill.size(); ++e) if (fill[e] > 0) p.cls[e] = Design;
        const gpu::Analysis apv = gpu::analyzeDensity(p, s, fill, 1.0);
        const double peakPV = gpu::surfacePeakStress(g, mesh, apv.vonMises[0]);

        // All-or-nothing model: material where the voxel centre is inside.
        std::vector<float> bin(g.numElems(), 0.0f);
        for (int k = 0; k < nz; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
            const bool in = std::hypot(i + 0.5, j + 0.5) >= a;
            bin[g.elem(i, j, k)] = in ? 1.0f : 0.0f;
            p.cls[g.elem(i, j, k)] = in ? Design : Outside;
        }
        const gpu::Analysis ab = gpu::analyzeDensity(p, s, bin, 1.0);
        double rawBin = 0;
        // Only near the hole (the loaded edge is not the subject here).
        for (int k = 0; k < nz; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i)
            if (std::hypot(i + 0.5, j + 0.5) < 3.0 * a) rawBin = std::max(rawBin, double(ab.vonMises[0][g.elem(i, j, k)]));
        errPV[row] = peakPV / exact - 1;
        errBin[row] = rawBin / exact - 1;
        std::printf("  %8d %9zu | %12.3f MPa (%+6.1f %%) | %12.3f MPa (%+6.1f %%)   [solve residuals %.0e, %.0e]\n", 2 * a, g.numElems(), peakPV, 100 * errPV[row],
                    rawBin, 100 * errBin[row], apv.cases[0].trueRelRes, ab.cases[0].trueRelRes);
        ++row;
    }
    std::printf("  (hole 8 voxels across is under-resolved: %+.1f %%, reported only)\n", 100 * errPV[0]);
    tt::checkBelow(std::abs(errPV[1]), 0.15, "hole 12 voxels across: |error| of the surface peak");
    tt::checkBelow(std::abs(errPV[2]), 0.10, "hole 16 voxels across: |error| of the surface peak");
    tt::checkBelow(std::abs(errPV[3]), 0.05, "hole 24 voxels across: |error| of the surface peak");
    tt::checkBelow(std::abs(errPV[4]), 0.03, "hole 32 voxels across: |error| of the surface peak");
    bool shrinks = true, under = true;
    for (int q = 1; q < 5; ++q) shrinks = shrinks && std::abs(errPV[q]) < std::abs(errPV[q - 1]);
    for (int q = 0; q < 5; ++q) under = under && errPV[q] < 0;
    tt::checkTrue(shrinks, "error shrinks with every refinement");
    tt::checkTrue(under, "every value under-estimates the exact peak");
    std::printf("  all-or-nothing raw maximum errors: %+.1f %%, %+.1f %%, %+.1f %%, %+.1f %%, %+.1f %%\n", 100 * errBin[0], 100 * errBin[1], 100 * errBin[2], 100 * errBin[3], 100 * errBin[4]);

    std::printf("3. Export of a block with a cylindrical hole\n");
    {
        const int a = 8, n = 48, nz = 8;
        Problem p;
        p.grid.nx = n; p.grid.ny = n; p.grid.nz = nz; p.grid.h = 1.0;
        const Grid& g = p.grid;
        const TriMesh part = quarterPlate(a, n, nz, 256);
        p.cls.assign(g.numElems(), Design);
        for (int k = 0; k < nz; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i)
            if (std::hypot(i + 0.5, j + 0.5) < a) p.cls[g.elem(i, j, k)] = Outside;
        const std::vector<float> filtered(g.numElems(), 1.0f); // fully solid design
        const std::vector<float> ramp = insideRamp(part, g);
        for (int withRamp = 1; withRamp >= 0; --withRamp) {
            const TriMesh m = exportSurface(p, filtered, 0.5f, 10, withRamp ? &ramp : nullptr);
            double sum = 0, sum2 = 0; size_t cnt = 0;
            for (const auto& v : m.verts) {
                const double r = std::hypot(v[0], v[1]);
                // Hole-wall vertices away from the plate faces and the symmetry planes.
                if (r > a + 1.5 || v[2] < 2 || v[2] > nz - 2 || v[0] < 1.5 || v[1] < 1.5) continue;
                sum += r; sum2 += r * r; ++cnt;
            }
            const double mean = sum / double(cnt), sd = std::sqrt(std::max(0.0, sum2 / double(cnt) - mean * mean));
            std::printf("  %s: %zu hole-wall vertices, radius %.4f +- %.4f voxels (true %d), %zu open edges\n", withRamp ? "with the part ramp   " : "without (staircase) ", cnt, mean, sd, a, m.countOpenEdges());
            if (withRamp) {
                tt::checkBelow(std::abs(mean - a), 0.05, "hole radius: |mean - true| [voxels]");
                tt::checkBelow(sd, 0.05, "hole radius: scatter (std) [voxels]");
                tt::checkTrue(m.countOpenEdges() == 0 && m.signedVolume() > 0, "exported surface closed and outward oriented");
            }
        }
    }
    return tt::finish("test_surface_stress");
}
