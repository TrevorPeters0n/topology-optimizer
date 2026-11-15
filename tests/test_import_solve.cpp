// Milestone 3 end-to-end check: surface mesh -> voxelizer (padded grid with
// outside voxels, shifted origin) -> GPU solve, compared with the CPU direct
// solve on the same voxel model.
// Part: L-shape built from two overlapping box shells (base 60 x 40 x 10 mm,
// upright 10 x 40 x 50 mm), PLA. Bottom face clamped, 100 N in +x spread over
// the top face of the upright.
// Tolerances fixed before the first run (PCG rtol 1e-8):
//  - h = 2.5 mm: relative L2 displacement error vs direct solve <= 1e-6
//  - tip deflection changes by < 10 % from h = 2.5 mm to h = 1.25 mm
//    (same continuum problem; coarse meshes are stiffer, see milestone 1)
#include "check.h"
#include "core/ref_fe.h"
#include "core/voxelize.h"
#include "gpu/solver.h"
#include <cmath>

using namespace topopt;

static void addBox(TriMesh& m, double x0, double y0, double z0, double x1, double y1, double z1) {
    const uint32_t b = uint32_t(m.verts.size());
    for (int k = 0; k < 8; ++k) m.verts.push_back({(k & 1) ? x1 : x0, (k & 2) ? y1 : y0, (k & 4) ? z1 : z0});
    const int f[12][3] = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
                          {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
    for (auto& t : f) m.tris.push_back({b + uint32_t(t[0]), b + uint32_t(t[1]), b + uint32_t(t[2])});
}

struct Out { double tip, l2; int iters, levels; size_t inside, total; double seconds; };

static Out run(double h, bool compare) {
    TriMesh m;
    addBox(m, 0, 0, 0, 60, 40, 10);
    addBox(m, 0, 0, 0, 10, 40, 50);
    VoxelizeOptions o; o.h = h;
    const VoxelizeResult v = voxelize(m, o);
    const Grid& g = v.grid;
    const double E = 3500.0, nu = 0.36, F = 100.0;

    // Lowest and highest voxel layers that contain material.
    int kLo = g.nz, kHi = -1;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i)
                if (v.cls[g.elem(i, j, k)] != Outside) { kLo = std::min(kLo, k); kHi = std::max(kHi, k); }
    std::vector<uint8_t> mask(g.numNodes(), 0);
    std::vector<double> f(g.numDofs(), 0.0);
    double wsum = 0;
    std::vector<double> w(g.numNodes(), 0.0);
    for (int j = 0; j < g.ny; ++j)
        for (int i = 0; i < g.nx; ++i) {
            if (v.cls[g.elem(i, j, kLo)] != Outside)
                for (int c = 0; c < 4; ++c) mask[g.node(i + (c & 1), j + (c >> 1), kLo)] = FixAll;
            if (v.cls[g.elem(i, j, kHi)] != Outside)
                for (int c = 0; c < 4; ++c) { w[g.node(i + (c & 1), j + (c >> 1), kHi + 1)] += 0.25; wsum += 0.25; } // tributary area
        }
    for (size_t n = 0; n < g.numNodes(); ++n) f[3 * n] = F * w[n] / wsum;

    std::vector<double> Eh(g.numElems());
    for (size_t e = 0; e < Eh.size(); ++e) Eh[e] = v.cls[e] != Outside ? E * g.h : 0.0;
    gpu::SolverParams sp; sp.rtol = 1e-8; sp.maxIter = 500;
    gpu::GpuSolver solver(g, nu, sp);
    solver.setModulusH(std::vector<gpu::real>(Eh.begin(), Eh.end()));
    solver.setDirichlet(mask);
    solver.setup();
    std::vector<double> u;
    const auto st = solver.solve(f, u);
    tt::checkTrue(st.converged, "PCG converged to rtol 1e-8");
    Out out{};
    for (size_t q = 0; q < f.size(); ++q) out.tip += f[q] * u[q];
    out.tip /= F; // load-weighted mean x-displacement of the loaded face [mm]
    out.iters = st.iters; out.levels = solver.numLevels(); out.inside = v.inside; out.total = g.numElems(); out.seconds = st.seconds;
    if (compare) {
        RefFE ref(g, elementStiffness(nu), Eh, mask);
        const std::vector<double> ur = ref.solve(f);
        double num = 0, den = 0;
        for (size_t q = 0; q < ur.size(); ++q) { num += (u[q] - ur[q]) * (u[q] - ur[q]); den += ur[q] * ur[q]; }
        out.l2 = std::sqrt(num / den);
    }
    std::printf("  h = %.3f mm: grid %d x %d x %d, %zu of %zu voxels inside, %d levels, %d PCG its, %.3f s, deflection %.5f mm\n", h, g.nx, g.ny, g.nz, out.inside, out.total, out.levels, out.iters, out.seconds, out.tip);
    return out;
}

int main() {
    std::printf("L-shaped part from two overlapping shells, clamped base, 100 N on top of the upright\n");
    const Out a = run(2.5, true);
    tt::checkBelow(a.l2, 1e-6, "h = 2.5 mm: relative L2 error vs CPU direct solve");
    const Out b = run(1.25, false);
    tt::checkBelow(std::abs(b.tip - a.tip) / b.tip, 0.10, "deflection change from h = 2.5 to 1.25 mm (relative)");
    const Out c = run(0.5, false);
    std::printf("  (information) h = 0.5 mm deflection %.5f mm, change vs 1.25 mm: %.2f %%\n", c.tip, 100 * (c.tip - b.tip) / c.tip);
    return tt::finish("test_import_solve");
}
