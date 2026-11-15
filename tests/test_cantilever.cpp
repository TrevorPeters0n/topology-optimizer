// Validation 3: cantilever tip deflection vs Timoshenko beam theory, with a
// mesh convergence table.
//   Beam 80 x 10 x 10 mm, clamped at x = 0, total tip shear P = 10 N in -z
//   spread uniformly over the end face. E = 2000 MPa.
//   delta = P L^3 / (3 E I) + P L / (kappa G A),  kappa = 10(1+nu)/(12+11nu)
// Pass criteria (set before the first run):
//   - nu = 0: |error| at 16 elements through the thickness <= 2 %
//   - nu = 0: |error| decreases monotonically with refinement
// nu = 0.3 is reported for information: the full clamp restrains Poisson
// contraction, which beam theory does not model, so no tolerance is attached.
#include "check.h"
#include "common.h"
#include "gpu/solver.h"
#include <cmath>
#include <vector>

using namespace topopt;

struct Row { int n; double h; size_t elems, dofs; double delta, errPct; int iters, levels; double seconds, trueRes; };

static const double L = 80, b = 10, E = 2000, P = 10;

static double timoshenko(double nu) {
    const double I = b * b * b * b / 12, G = E / (2 * (1 + nu)), kappa = 10 * (1 + nu) / (12 + 11 * nu);
    return P * L * L * L / (3 * E * I) + P * L / (kappa * G * b * b);
}

static Row run(int n, double nu) {
    Grid g; g.nx = 8 * n; g.ny = n; g.nz = n; g.h = b / n;
    std::vector<uint8_t> mask(g.numNodes(), 0);
    tt::fixPlane(g, mask, 0, 0, FixAll);
    std::vector<double> f(g.numDofs(), 0.0);
    const double total[3] = {0, 0, -P};
    tt::loadPlane(g, f, 0, g.nx, total);
    gpu::SolverParams sp; sp.rtol = 1e-6; sp.maxIter = 1000;
    gpu::GpuSolver solver(g, nu, sp);
    solver.setModulusH(std::vector<gpu::real>(g.numElems(), gpu::real(E * g.h)));
    solver.setDirichlet(mask);
    solver.setup();
    std::vector<double> u;
    const auto st = solver.solve(f, u);
    // The tributary load weights also give the area-averaged tip deflection:
    // sum(f * u) / P = area-weighted mean of (-u_z) over the tip face.
    double delta = 0;
    for (size_t q = 0; q < f.size(); ++q) delta += f[q] * u[q];
    delta /= P;
    const double ref = timoshenko(nu);
    return Row{n, g.h, g.numElems(), g.numDofs(), delta, 100 * (delta - ref) / ref, st.iters, solver.numLevels(), st.seconds, st.trueRelRes};
}

int main() {
    for (double nu : {0.0, 0.3}) {
        std::printf("nu = %.1f   Timoshenko tip deflection = %.6f mm\n", nu, timoshenko(nu));
        std::printf("  n/thk   h [mm]   elements       dofs   delta [mm]   error %%   levels  PCG its  true res   time [s]\n");
        std::vector<Row> rows;
        for (int n : {2, 4, 8, 16, 32}) {
            rows.push_back(run(n, nu));
            const Row& r = rows.back();
            std::printf("  %5d  %7.4f  %9zu  %9zu   %10.6f  %8.3f  %7d  %7d  %8.1e  %8.3f\n", r.n, r.h, r.elems, r.dofs, r.delta, r.errPct, r.levels, r.iters, r.trueRes, r.seconds);
        }
        if (nu == 0.0) {
            tt::checkBelow(std::abs(rows[3].errPct), 2.0, "nu=0: |error| [%] at 16 elements through thickness");
            bool mono = true;
            for (size_t q = 1; q < rows.size(); ++q) mono = mono && std::abs(rows[q].errPct) < std::abs(rows[q - 1].errPct);
            tt::checkTrue(mono, "nu=0: |error| decreases monotonically under refinement");
        }
    }
    return tt::finish("test_cantilever");
}
