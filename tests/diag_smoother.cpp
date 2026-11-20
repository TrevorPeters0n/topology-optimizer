// Diagnostic (not a test): PCG iterations and solve time of the sample bracket
// against the Chebyshev smoother's degree and target ratio, on a design taken
// part-way through an optimization (gray, with void regions: the hard case).
// Usage: diag_smoother [voxel size mm, default 0.5] [optimizer iterations, default 40]
#include "core/setup.h"
#include "core/voxelize.h"
#include "gpu/optimizer.h"
#include <chrono>
#include <cstdio>
#include <string>

using namespace topopt;

int main(int argc, char** argv) {
    const double h = argc > 1 ? std::stod(argv[1]) : 0.5;
    const int iters = argc > 2 ? std::stoi(argv[2]) : 40;
    Setup s = loadSetup(std::string(TOPOPT_SOURCE_DIR) + "/samples/l_bracket.topopt.json");
    s.voxelSize = h;
    const TriMesh mesh = loadSetupGeometry(s);
    VoxelizeOptions vo; vo.h = h;
    const VoxelizeResult vox = voxelize(mesh, vo);
    const FaceVoxelMap map(mesh, vox);
    const Problem p = buildProblem(mesh, vox, map, s);
    OptSettings o = s.settings;
    o.maxIter = iters;
    gpu::Optimizer opt(p, o);
    gpu::IterInfo info;
    while (opt.step(info)) {}
    std::printf("bracket at %.3g mm after %d iterations (p = %.2f, beta = %.0f), %zu part voxels\n", h, iters, opt.penal(), opt.beta(), vox.inside);
    gpu::Pipeline& pipe = opt.pipeline();
    std::printf("%6s %6s | %10s %10s | %s\n", "degree", "ratio", "PCG its", "time [s]", "(both load cases, cold start)");
    for (int deg : {2, 3, 4, 6})
        for (double ratio : {4.0, 8.0, 16.0, 30.0}) {
            gpu::GpuSolver& sv = pipe.solver();
            sv.params().chebDegree = deg;
            sv.params().chebRatio = ratio;
            pipe.resetWarmStart();
            const auto t0 = std::chrono::steady_clock::now();
            const gpu::EvalResult r = pipe.evaluate(opt.penal(), opt.beta(), false);
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            bool conv = true;
            for (const auto& st : r.stats) conv = conv && (st.iters == 0 || st.converged);
            std::printf("%6d %6.0f | %10d %10.3f | %s\n", deg, ratio, r.pcgIters, t, conv ? "" : "NOT CONVERGED");
        }
    return 0;
}
