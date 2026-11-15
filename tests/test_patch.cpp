// Validation 1+2: patch tests for the 8-node hex.
//  (a) element level: symmetry, rigid-body modes give zero force, constant
//      strain states give the exact strain energy          (tolerance 1e-12)
//  (b) mesh level: uniaxial tension block with roller supports reproduces the
//      exact linear displacement field
//        CPU double reference solve                         (tolerance 1e-9)
//        GPU multigrid-PCG (mixed precision)                (tolerance 1e-4)
// Limitation: a voxel grid has no distorted elements, so this is the
// regular-mesh patch test only.
#include "check.h"
#include "common.h"
#include "core/element.h"
#include "core/ref_fe.h"
#include "gpu/solver.h"
#include <algorithm>
#include <cmath>

using namespace topopt;

static void elementLevel(double nu) {
    std::printf("Element-level checks, nu = %.2f\n", nu);
    const KE24 K = elementStiffness(nu);
    double kmax = 0, asym = 0;
    for (int r = 0; r < 24; ++r)
        for (int c = 0; c < 24; ++c) {
            kmax = std::max(kmax, std::abs(K[r * 24 + c]));
            asym = std::max(asym, std::abs(K[r * 24 + c] - K[c * 24 + r]));
        }
    tt::checkBelow(asym / kmax, 1e-14, "KE0 symmetry");

    auto corner = [](int m, double p[3]) { p[0] = m & 1; p[1] = (m >> 1) & 1; p[2] = m >> 2; };
    // Rigid body modes: 3 translations + 3 infinitesimal rotations.
    double worst = 0;
    for (int mode = 0; mode < 6; ++mode) {
        double u[24];
        for (int m = 0; m < 8; ++m) {
            double p[3]; corner(m, p);
            double v[3] = {0, 0, 0};
            if (mode < 3) v[mode] = 1;
            else { const int a = mode - 3, b = (a + 1) % 3, c = (a + 2) % 3; v[b] = -p[c]; v[c] = p[b]; }
            for (int a = 0; a < 3; ++a) u[3 * m + a] = v[a];
        }
        for (int r = 0; r < 24; ++r) {
            double s = 0;
            for (int c = 0; c < 24; ++c) s += K[r * 24 + c] * u[c];
            worst = std::max(worst, std::abs(s));
        }
    }
    tt::checkBelow(worst / kmax, 1e-12, "rigid-body modes produce zero nodal force");

    // Constant strain states: u = eps . x  =>  u^T K u = eps^T D eps * volume(=1).
    const auto D = isotropicD(1.0, nu);
    double worstE = 0;
    for (int s = 0; s < 6; ++s) {
        double u[24];
        for (int m = 0; m < 8; ++m) {
            double p[3]; corner(m, p);
            double v[3] = {0, 0, 0};
            if (s < 3) v[s] = p[s];
            else { const int a = s - 3, b = (a + 1) % 3; v[a] = 0.5 * p[b]; v[b] = 0.5 * p[a]; } // gamma_ab = 1
            for (int a = 0; a < 3; ++a) u[3 * m + a] = v[a];
        }
        double e = 0;
        for (int r = 0; r < 24; ++r)
            for (int c = 0; c < 24; ++c) e += u[r] * K[r * 24 + c] * u[c];
        worstE = std::max(worstE, std::abs(e - D[s * 6 + s]) / D[s * 6 + s]);
    }
    tt::checkBelow(worstE, 1e-12, "constant-strain states give exact strain energy");
    std::printf("  Jacobi eigenvalue bound lambda_max(D^-1 K) = %.6f\n", jacobiEigenBound(K));
}

static void meshLevel() {
    std::printf("Mesh-level patch test: uniaxial tension, rollers on x=0, y=0, z=0\n");
    Grid g; g.nx = 8; g.ny = 4; g.nz = 4; g.h = 2.0;      // 16 x 8 x 8 mm block
    const double E = 2000.0, nu = 0.3, sigma = 10.0;       // MPa
    const double area = (g.ny * g.h) * (g.nz * g.h);
    std::vector<uint8_t> mask(g.numNodes(), 0);
    tt::fixPlane(g, mask, 0, 0, FixX);
    tt::fixPlane(g, mask, 1, 0, FixY);
    tt::fixPlane(g, mask, 2, 0, FixZ);
    std::vector<double> f(g.numDofs(), 0.0);
    const double total[3] = {sigma * area, 0, 0};
    tt::loadPlane(g, f, 0, g.nx, total);

    std::vector<double> exact(g.numDofs());
    double umax = 0;
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j)
            for (int i = 0; i <= g.nx; ++i) {
                const size_t n = g.node(i, j, k);
                exact[3 * n] = sigma * i * g.h / E;
                exact[3 * n + 1] = -nu * sigma * j * g.h / E;
                exact[3 * n + 2] = -nu * sigma * k * g.h / E;
                umax = std::max(umax, std::abs(exact[3 * n]));
            }
    auto maxErr = [&](const std::vector<double>& u) {
        double e = 0;
        for (size_t q = 0; q < u.size(); ++q) e = std::max(e, std::abs(u[q] - exact[q]));
        return e / umax;
    };

    const KE24 ke = elementStiffness(nu);
    std::vector<double> Eh(g.numElems(), E * g.h);
    RefFE ref(g, ke, Eh, mask);
    tt::checkBelow(maxErr(ref.solve(f)), 1e-9, "CPU double direct solve: max |u - exact| / max|u|");

    gpu::SolverParams sp; sp.rtol = 1e-7;
    gpu::GpuSolver solver(g, nu, sp);
    solver.setModulusH(tt::toReal(Eh));
    solver.setDirichlet(mask);
    solver.setup();
    std::vector<double> u;
    const auto st = solver.solve(f, u);
    std::printf("  GPU: %d levels, %d PCG iterations, true rel. residual %.2e\n", solver.numLevels(), st.iters, st.trueRelRes);
    tt::checkBelow(maxErr(u), 1e-4, "GPU MG-PCG (double CG, float32 multigrid): max |u - exact| / max|u|");
}

int main() {
    elementLevel(0.3);
    elementLevel(0.0);
    elementLevel(0.45);
    meshLevel();
    return tt::finish("test_patch");
}
