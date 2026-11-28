// Peak stress away from supports and loads (THEORY 12.5, gpu::supportLoadMask). Cantilever 60 x 6 x 6
// mm (0.5 mm voxels), clamped face at x = 0, line load of 13 N along -z at the bottom edge of the
// tip. Beam theory: sigma(x) = 6 M(x) / (b h^2).
// Criteria fixed before the first run:
//  A. tip load only: the peak away from supports and loads lies at least 1 mm from the clamped and
//     the loaded face, and is within 15 % of beam theory at its position.
// REVISED after the first run: the first version also required the peak INCLUDING supports to sit
// within one voxel of the clamp at >= 1.15 x the beam-theory root stress, expecting the clamp's
// corner to show as a strong singularity. Measured: 22.0 MPa (+1.6 %) 1.5 voxels from the clamp -
// a clamped edge is only a weak singularity at this resolution, so that criterion tested a wrong
// expectation, not the mask. Replaced (criteria fixed before rerunning) by a case with a strong
// singularity:
//  B. plus 13 N along -z on ONE node of the top face at mid-span: the peak including loads sits
//     within one voxel of that node at >= 1.5 x beam theory there; the peak away from supports and
//     loads is within 15 % of beam theory (with the extra moment) at its position, and at least
//     1 mm from the point load.
// REVISED a second time: under 13 N the point load's local stress stays below the bending stress at
// the clamp (33.0 MPa there), so "the peak including loads sits at the point load" was again a wrong
// expectation about magnitudes. What matters is that the point load is singular-high and excluded:
// the largest voxel stress among the voxels touching the loaded node must be >= 1.5 x beam theory
// there, and the away peak >= 1 mm from it and within 15 % of beam theory (fixed before rerunning).
#include "check.h"
#include "core/benchmarks.h"
#include "gpu/analysis.h"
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
    const int nx = 120, ny = 12, nz = 12;
    const double h = 0.5, L = nx * h, b = ny * h, H = nz * h;
    const double F = ny + 1, Fp = 13.0, xp = 30.0; // tip line load, point load and its position
    const TriMesh mesh = box(L, b, H);
    for (int variant = 0; variant < 2; ++variant) {
        Problem p = bench::cantilever(nx, ny, nz, h, Material{"PLA", 3500.0, 0.36, 50.0}, -1.0);
        if (variant == 1) p.cases[0].load.emplace_back(uint32_t(3 * p.grid.node(int(xp / h), ny / 2, nz) + 2), -Fp);
        OptSettings s;
        s.solverRtol = 1e-8;
        const gpu::Analysis a = gpu::analyzeDensity(p, s, std::vector<float>(p.grid.numElems(), 1.f), 1.0, 0.5);
        double atAll[3], atAway[3];
        const double all = gpu::surfacePeakStress(p.grid, mesh, a.vonMises[0], {}, atAll);
        const std::vector<uint8_t> mask = gpu::supportLoadMask(p, 1);
        const double away = gpu::surfacePeakStress(p.grid, mesh, a.vonMises[0], {}, atAway, &mask);
        auto beam = [&](double x) { return 6 * (F * (L - x) + (variant == 1 ? Fp * std::max(0.0, xp - x) : 0.0)) / (b * H * H); };
        std::printf("%s\n", variant == 0 ? "A. Tip load" : "B. Tip load + point load on one node at mid-span");
        std::printf("  peak including supports and loads: %.3f MPa at (%.2f, %.2f, %.2f); beam theory there %.3f MPa\n", all, atAll[0], atAll[1], atAll[2],
                    beam(atAll[0]));
        std::printf("  peak away from them:               %.3f MPa at (%.2f, %.2f, %.2f); beam theory there %.3f MPa (%+.1f %%)\n", away, atAway[0],
                    atAway[1], atAway[2], beam(atAway[0]), 100 * (away / beam(atAway[0]) - 1));
        tt::checkTrue(atAway[0] >= 1.0 && atAway[0] <= L - 1.0, "peak away: at least 1 mm from the clamped and loaded faces");
        tt::checkRel(away, beam(atAway[0]), 0.15, "peak away: beam theory at its position");
        if (variant == 1) {
            double local = 0;
            const int pi = int(xp / h), pj = ny / 2;
            for (int q = 0; q < 4; ++q) {
                const int ei = pi - (q & 1), ej = pj - ((q >> 1) & 1);
                local = std::max(local, double(a.vonMises[0][p.grid.elem(ei, ej, nz - 1)]));
            }
            std::printf("  largest voxel stress touching the point-loaded node: %.3f MPa (beam theory %.3f MPa)\n", local, beam(xp));
            tt::checkTrue(local >= 1.5 * beam(xp), "stress at the point load >= 1.5 x beam theory there (singular)");
            const double da = std::sqrt((atAway[0] - xp) * (atAway[0] - xp) + (atAway[1] - b / 2) * (atAway[1] - b / 2) + (atAway[2] - H) * (atAway[2] - H));
            tt::checkTrue(da >= 1.0, "peak away: at least 1 mm from the point load");
        }
    }
    return tt::finish("test_stress_away");
}
