// Semi-coarsening for thin plates (docs/THEORY.md section 3.6). Tolerances fixed
// before the first run.
//  1. Box element matrix: keBox(1,1,1) = KE0 and keBox(2,2,2) = 2 KE0 to 1e-13
//     (relative to max |KE0|); keBox(4,4,1) has exactly six zero-energy modes
//     (the rigid-body motions): eigenvalues 7..24 above 1e-6 * the largest,
//     1..6 below 1e-10 * the largest.
//  2. Plate 64 x 64 x 2 voxels, clamped on one edge, shear load on the opposite
//     edge, solved with the semi-coarsened hierarchy forced on (threshold 100
//     dofs) and with the old one (full coarsening only), rtol 1e-10, against the
//     CPU direct solve: max |u - u_direct| / max |u_direct| <= 1e-7 for both.
//     Iteration counts reported.
//  3. Plate 320 x 320 x 2 (the HANDOFF example): the old hierarchy leaves a
//     155 k-dof coarsest level and is refused (reported); the new one must
//     converge to rtol 1e-6 with the true residual <= 1e-5 in at most 400
//     iterations. Iterations, levels and time reported.
#include "check.h"
#include "core/element.h"
#include "core/ref_fe.h"
#include "gpu/solver.h"
#include <Eigen/Dense>
#include <chrono>
#include <cmath>

using namespace topopt;

static void plateProblem(const Grid& g, std::vector<uint8_t>& mask, std::vector<double>& f) {
    mask.assign(g.numNodes(), 0);
    f.assign(g.numDofs(), 0.0);
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j) {
            mask[g.node(0, j, k)] = FixAll;
            f[3 * g.node(g.nx, j, k) + 2] = -1.0 / ((g.ny + 1) * (g.nz + 1));
        }
}

static void describe(const gpu::GpuSolver& s) {
    std::printf("    levels:");
    for (int l = 0; l < s.numLevels(); ++l) std::printf(" %dx%dx%d%s", s.levelNx(l), s.levelNy(l), s.levelNz(l), l > 0 && s.levelHalved(l) != 7 ? "(semi)" : "");
    std::printf("\n");
}

int main() {
    const double nu = 0.3;
    {
        std::printf("1. Box element matrices\n");
        const KE24 k0 = elementStiffness(nu), k1 = elementStiffnessBox(nu, 1, 1, 1), k2 = elementStiffnessBox(nu, 2, 2, 2);
        double mx = 0, d1 = 0, d2 = 0;
        for (int q = 0; q < 576; ++q) { mx = std::max(mx, std::abs(k0[q])); d1 = std::max(d1, std::abs(k1[q] - k0[q])); d2 = std::max(d2, std::abs(k2[q] - 2 * k0[q])); }
        tt::checkBelow(d1 / mx, 1e-13, "keBox(1,1,1) vs KE0");
        tt::checkBelow(d2 / mx, 1e-13, "keBox(2,2,2) vs 2 KE0");
        const KE24 kb = elementStiffnessBox(nu, 4, 4, 1);
        const Eigen::Matrix<double, 24, 24> K = Eigen::Map<const Eigen::Matrix<double, 24, 24, Eigen::RowMajor>>(kb.data());
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 24, 24>> es(K);
        const auto ev = es.eigenvalues();
        std::printf("  keBox(4,4,1) eigenvalues: %.2e .. %.2e (six smallest), %.3e (7th), %.3e (largest)\n", ev[0], ev[5], ev[6], ev[23]);
        tt::checkTrue(std::abs(ev[5]) < 1e-10 * ev[23] && ev[6] > 1e-6 * ev[23], "exactly six zero-energy modes");
    }
    {
        std::printf("2. Plate 64 x 64 x 2 against the direct solve\n");
        Grid g; g.nx = 64; g.ny = 64; g.nz = 2; g.h = 1.0;
        std::vector<uint8_t> mask; std::vector<double> f;
        plateProblem(g, mask, f);
        const std::vector<double> Eh(g.numElems(), 1000.0);
        const RefFE ref(g, elementStiffness(nu), Eh, mask);
        const std::vector<double> ud = ref.solve(f);
        double umax = 0;
        for (double v : ud) umax = std::max(umax, std::abs(v));
        for (int semi = 0; semi < 2; ++semi) {
            gpu::SolverParams sp; sp.rtol = 1e-10; sp.maxIter = 2000;
            sp.semiCoarsenAbove = semi ? 100 : size_t(-1);
            gpu::GpuSolver s(g, nu, sp);
            describe(s);
            s.setModulusH(std::vector<gpu::real>(g.numElems(), gpu::real(1000.0)));
            s.setDirichlet(mask);
            s.setup();
            std::vector<double> u;
            const gpu::SolveStats st = s.solve(f, u);
            double err = 0;
            for (size_t q = 0; q < u.size(); ++q) err = std::max(err, std::abs(u[q] - ud[q]));
            std::printf("  %s: %d PCG iterations, true rel. residual %.1e\n", semi ? "semi-coarsened" : "full coarsening only", st.iters, st.trueRelRes);
            tt::checkBelow(err / umax, 1e-7, semi ? "semi-coarsened: max |u - u_direct| / max |u_direct|" : "old hierarchy: max |u - u_direct| / max |u_direct|");
        }
    }
    {
        std::printf("3. Plate 320 x 320 x 2\n");
        Grid g; g.nx = 320; g.ny = 320; g.nz = 2; g.h = 1.0;
        std::vector<uint8_t> mask; std::vector<double> f;
        plateProblem(g, mask, f);
        try {
            gpu::SolverParams sp; sp.semiCoarsenAbove = size_t(-1);
            gpu::GpuSolver s(g, nu, sp);
            std::printf("  old hierarchy: accepted (unexpected)\n");
        } catch (const std::exception& e) {
            std::printf("  old hierarchy: refused (%s)\n", e.what());
        }
        gpu::SolverParams sp; sp.rtol = 1e-6; sp.maxIter = 400;
        gpu::GpuSolver s(g, nu, sp);
        describe(s);
        s.setModulusH(std::vector<gpu::real>(g.numElems(), gpu::real(1000.0)));
        s.setDirichlet(mask);
        const auto t0 = std::chrono::steady_clock::now();
        s.setup();
        std::vector<double> u;
        const gpu::SolveStats st = s.solve(f, u);
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  semi-coarsened: %d PCG iterations, true rel. residual %.1e, %.2f s including setup\n", st.iters, st.trueRelRes, t);
        tt::checkTrue(st.converged, "converged");
        tt::checkBelow(st.trueRelRes, 1e-5, "true relative residual");
    }
    return tt::finish("test_semicoarsen");
}
