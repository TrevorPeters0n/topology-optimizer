// Validation 4: GPU multigrid-PCG (double CG, float32 multigrid) against a CPU sparse direct solve
// (Eigen Cholesky, double) on small meshes.
//   A. moderate contrast (random density, SIMP p=3, contrast ~125):
//        relative L2 displacement error <= 1e-4
//   B. part with "outside" voxels (zero stiffness, removed dofs):
//        relative L2 displacement error <= 1e-4
//   C. high contrast (solid frame in 1e-9 void): compliance within 1e-3;
//        displacement error on the solid nodes <= 1e-3.
// All with PCG rtol = 1e-6. Tolerances were fixed before the first run.
#include "check.h"
#include "common.h"
#include "core/ref_fe.h"
#include "gpu/solver.h"
#include <cmath>
#include <random>

using namespace topopt;

struct Result { double l2, l2solid, compRel; };

static Result compare(const Grid& g, double nu, const std::vector<double>& Eh, const std::vector<uint8_t>& mask,
                      const std::vector<double>& f, const std::vector<uint8_t>& solidNode) {
    const KE24 ke = elementStiffness(nu);
    RefFE ref(g, ke, Eh, mask);
    const std::vector<double> ur = ref.solve(f);
    gpu::SolverParams sp; sp.rtol = 1e-6; sp.maxIter = 500;
    gpu::GpuSolver solver(g, nu, sp);
    solver.setModulusH(tt::toReal(Eh));
    solver.setDirichlet(mask);
    solver.setup();
    std::vector<double> u;
    const auto st = solver.solve(f, u);
    double num = 0, den = 0, numS = 0, denS = 0, c = 0, cr = 0;
    for (size_t q = 0; q < ur.size(); ++q) {
        const double d = double(u[q]) - ur[q];
        num += d * d; den += ur[q] * ur[q];
        if (solidNode.empty() || solidNode[q / 3]) { numS += d * d; denS += ur[q] * ur[q]; }
        c += f[q] * double(u[q]); cr += f[q] * ur[q];
    }
    std::printf("  %dx%dx%d, %d levels, %d PCG iterations, true rel. residual %.2e, solve %.3f s\n", g.nx, g.ny, g.nz, solver.numLevels(), st.iters, st.trueRelRes, st.seconds);
    tt::checkTrue(st.converged, "PCG converged to rtol 1e-6");
    return Result{std::sqrt(num / den), std::sqrt(numS / denS), std::abs(c - cr) / std::abs(cr)};
}

int main() {
    const double nu = 0.3, E0 = 1000.0;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (int scale : {1, 2}) {
        Grid g; g.nx = 16 * scale; g.ny = 8 * scale; g.nz = 8 * scale; g.h = 1.0 / scale;
        std::vector<uint8_t> mask(g.numNodes(), 0);
        tt::fixPlane(g, mask, 0, 0, FixAll);
        std::vector<double> f(g.numDofs(), 0.0);
        const double total[3] = {3.0, -5.0, -10.0};
        tt::loadPlane(g, f, 0, g.nx, total);

        std::printf("A. moderate contrast, random density\n");
        {
            std::vector<double> Eh(g.numElems());
            for (auto& e : Eh) { const double rho = 0.2 + 0.8 * uni(rng); e = E0 * rho * rho * rho * g.h; }
            const Result r = compare(g, nu, Eh, mask, f, {});
            tt::checkBelow(r.l2, 1e-4, "relative L2 error vs direct solve");
        }
        std::printf("B. L-shaped part: outside voxels have zero stiffness\n");
        {
            std::vector<double> Eh(g.numElems(), E0 * g.h);
            for (int ek = g.nz / 2; ek < g.nz; ++ek)
                for (int ej = 0; ej < g.ny; ++ej)
                    for (int ei = 0; ei < 3 * g.nx / 4; ++ei) Eh[g.elem(ei, ej, ek)] = 0.0;
            const Result r = compare(g, nu, Eh, mask, f, {});
            tt::checkBelow(r.l2, 1e-4, "relative L2 error vs direct solve");
        }
        std::printf("C. high contrast: solid frame, void at 1e-9 E0\n");
        {
            std::vector<double> Eh(g.numElems(), 1e-9 * E0 * g.h);
            std::vector<uint8_t> solidNode(g.numNodes(), 0);
            const int t = 2 * scale; // frame member thickness in elements
            for (int ek = 0; ek < g.nz; ++ek)
                for (int ej = 0; ej < g.ny; ++ej)
                    for (int ei = 0; ei < g.nx; ++ei) {
                        const bool top = ek >= g.nz - t, bot = ek < t, end = ei >= g.nx - t;
                        const bool diag = std::abs(ek * g.nx - ei * g.nz) < t * g.nx / 2; // diagonal brace
                        if (top || bot || end || diag) {
                            Eh[g.elem(ei, ej, ek)] = E0 * g.h;
                            for (int m = 0; m < 8; ++m) solidNode[g.elemNode(ei, ej, ek, m)] = 1;
                        }
                    }
            const Result r = compare(g, nu, Eh, mask, f, solidNode);
            tt::checkBelow(r.compRel, 1e-3, "relative compliance error vs direct solve");
            tt::checkBelow(r.l2solid, 1e-3, "relative L2 error on solid nodes vs direct solve");
            std::printf("  (information) relative L2 error over all nodes incl. void: %.3e\n", r.l2);
        }
    }
    return tt::finish("test_mgpcg");
}
