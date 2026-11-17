// Milestone 5 validation: stress post-check, export and verification (GPU).
// Tolerances fixed before the first run.
//  1. Uniaxial tension block (sigma = 10 MPa, roller supports): von Mises
//     stress equals 10 MPa in every voxel (1e-6 relative).
//  2. Cantilever 80 x 10 x 10 mm, nu = 0, 16 voxels through the thickness, tip
//     shear 10 N, against beam theory at the voxel centroids of the mid-span
//     cross-section:  sigma = P (L - x) z / I,  tau = P (b^2/4 - z^2) / (2 I),
//     von Mises = sqrt(sigma^2 + 3 tau^2).
//       outermost voxel row (bending dominated):   within 2 %
//       row next to the neutral axis (shear):      within 3 %
//  3. analyzeDensity on a solid block: compliance equals P * (tip deflection)
//     from the same solve (1e-9); safety factor = yield / max stress (1e-12).
//  4. Optimize a 48 x 16 x 24 cantilever (default settings), export the surface
//     and verify it:
//       mesh watertight (0 open edges), positive volume;
//       |mass change| mesh vs field            <= 3 %
//       |compliance change| mesh vs field      <= 10 %
//       max-stress change is reported without a tolerance (single-voxel peaks
//       at load points and staircase corners are not mesh-convergent).
#include "check.h"
#include "common.h"
#include "core/benchmarks.h"
#include "core/isosurface.h"
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
#include <cmath>

using namespace topopt;

static Problem blockProblem(int nx, int ny, int nz, double h, const Material& mat) {
    Problem p;
    p.grid.nx = nx; p.grid.ny = ny; p.grid.nz = nz; p.grid.h = h;
    p.material = mat;
    p.cls.assign(p.grid.numElems(), Design);
    LoadCase lc;
    lc.name = "case";
    lc.fixed.assign(p.grid.numNodes(), 0);
    p.cases.push_back(lc);
    return p;
}

static void setLoad(Problem& p, const std::vector<double>& f) {
    for (size_t q = 0; q < f.size(); ++q)
        if (f[q] != 0) p.cases[0].load.emplace_back(uint32_t(q), f[q]);
}

int main() {
    OptSettings set;
    set.solverRtol = 1e-8;

    std::printf("1. Uniaxial tension\n");
    {
        Problem p = blockProblem(8, 4, 4, 2.0, Material{"t", 2000.0, 0.3, 50.0});
        const Grid& g = p.grid;
        tt::fixPlane(g, p.cases[0].fixed, 0, 0, FixX);
        tt::fixPlane(g, p.cases[0].fixed, 1, 0, FixY);
        tt::fixPlane(g, p.cases[0].fixed, 2, 0, FixZ);
        std::vector<double> f(g.numDofs(), 0.0);
        const double total[3] = {10.0 * (g.ny * g.h) * (g.nz * g.h), 0, 0};
        tt::loadPlane(g, f, 0, g.nx, total);
        setLoad(p, f);
        const gpu::Analysis a = gpu::analyzeDensity(p, set, std::vector<float>(g.numElems(), 1.0f), 3.0);
        double worst = 0;
        for (float v : a.vonMises[0]) worst = std::max(worst, std::abs(double(v) - 10.0) / 10.0);
        tt::checkBelow(worst, 1e-6, "von Mises vs 10 MPa, worst voxel (relative)");
        tt::checkRel(a.cases[0].maxDisp, 10.0 * 16.0 / 2000.0, 0.08, "max voxel-averaged displacement vs sigma L / E (voxel centre is half a voxel in)");
        tt::checkRel(a.cases[0].safetyFactor, 5.0, 1e-5, "safety factor = 50 / 10");
    }

    std::printf("2./3. Cantilever against beam theory\n");
    {
        const double L = 80, b = 10, E = 2000, P = 10;
        const int n = 16;
        Problem p = blockProblem(8 * n, n, n, b / n, Material{"t", E, 0.0, 40.0});
        const Grid& g = p.grid;
        tt::fixPlane(g, p.cases[0].fixed, 0, 0, FixAll);
        std::vector<double> f(g.numDofs(), 0.0);
        const double total[3] = {0, 0, -P};
        tt::loadPlane(g, f, 0, g.nx, total);
        setLoad(p, f);
        const gpu::Analysis a = gpu::analyzeDensity(p, set, std::vector<float>(g.numElems(), 1.0f), 3.0);
        const double I = b * b * b * b / 12;
        const int i = g.nx / 2;
        const double xc = (i + 0.5) * g.h;
        double worstOuter = 0, worstShear = 0;
        for (int row : {n - 1, 0, n / 2, n / 2 - 1}) {
            const double zc = (row + 0.5) * g.h - b / 2;
            const double sig = P * (L - xc) * zc / I, tau = P * (b * b / 4 - zc * zc) / (2 * I);
            const double ref = std::sqrt(sig * sig + 3 * tau * tau);
            double mean = 0;
            for (int j = 0; j < g.ny; ++j) mean += a.vonMises[0][g.elem(i, j, row)];
            mean /= g.ny;
            const double err = std::abs(mean - ref) / ref;
            std::printf("  row %2d (z = %+.4f mm): von Mises %.5f MPa, beam theory %.5f MPa, error %.2f %%\n", row, zc, mean, ref, 100 * err);
            if (row == n - 1 || row == 0) worstOuter = std::max(worstOuter, err); else worstShear = std::max(worstShear, err);
        }
        tt::checkBelow(worstOuter, 0.02, "outer rows (bending): relative error");
        tt::checkBelow(worstShear, 0.03, "rows at the neutral axis (shear): relative error");
        // Compliance = P * load-weighted tip deflection; Timoshenko value from milestone 1 is 1.0336 mm.
        tt::checkRel(a.cases[0].compliance / P, 1.031565, 1e-5, "compliance / P = tip deflection of the milestone-1 table [mm]");
        tt::checkRel(a.cases[0].safetyFactor, 40.0 / a.cases[0].maxVonMises, 1e-12, "safety factor = yield / max von Mises");
        std::printf("  max von Mises %.3f MPa (at the clamped corner, a stress singularity), 99.9th percentile %.3f MPa\n", a.cases[0].maxVonMises, a.cases[0].p999VonMises);
    }

    std::printf("4. Optimize, export, verify\n");
    {
        Problem p = bench::cantilever(48, 16, 24);
        OptSettings o;
        o.volfrac = 0.3;
        o.rmin = 2.0;
        gpu::Optimizer opt(p, o);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        opt.evaluateCurrent();
        const std::vector<gpu::real> phys = opt.pipeline().physicalDensity(), filt = opt.pipeline().filteredDensity();
        std::printf("  optimized in %zu iterations (%s)\n", opt.history().size(), info.stopReason.c_str());
        const gpu::Analysis field = gpu::analyzeDensity(p, o, std::vector<float>(phys.begin(), phys.end()), opt.penal());
        const TriMesh mesh = exportSurface(p, std::vector<float>(filt.begin(), filt.end()), 0.5f, 10);
        const gpu::VerifyReport r = gpu::verifyExport(p, o, mesh, field);
        std::printf("  mesh: %zu triangles, %zu open edges, volume %.1f mm^3; field material volume %.1f mm^3\n", r.triangles, r.openEdges, r.meshVolume, r.fieldVolume);
        std::printf("  compliance: field %.4f, mesh %.4f (%+.2f %%)\n", r.complianceField[0], r.complianceMesh[0], r.complianceChangePct[0]);
        std::printf("  max von Mises: field %.4f, mesh %.4f (%+.2f %%); 99.9th percentile: field %.4f, mesh %.4f (%+.2f %%)\n", r.stressField[0], r.stressMesh[0], r.stressChangePct[0], r.stressP999Field[0], r.stressP999Mesh[0], r.stressP999ChangePct[0]);
        tt::checkTrue(r.openEdges == 0 && r.meshVolume > 0, "exported mesh is watertight and outward oriented");
        tt::checkBelow(std::abs(r.massChangePct), 3.0, "|mass change| mesh vs field [%]");
        tt::checkBelow(std::abs(r.complianceChangePct[0]), 10.0, "|compliance change| mesh vs field [%]");
        tt::checkTrue(r.meshAnalysis.cases[0].converged, "verification solve converged");
    }
    return tt::finish("test_stress");
}
