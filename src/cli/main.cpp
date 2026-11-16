// Headless CLI. All benchmarks and tests use this code path.
//   topopt_cli info
//   topopt_cli run <project.json> [--out <dir>]
//   topopt_cli bench <cantilever|mbb> [nx ny nz] [--top3d] [--optimizer oc|mma]
//                    [--volfrac v] [--rmin r_mm] [--max-iter n] [--out <dir>]
//   topopt_cli run-setup <file.topopt.json> [--out <dir>] [--h <mm>]   project made in the app (geometry + face selections)
//   topopt_cli solve <nx> <ny> <nz> [--rtol r]     single FE solve (timing / VRAM)
//   topopt_cli voxelize <part.stl|.step> --h <mm> [--out <dir>]   import + voxelize report
#include "core/benchmarks.h"
#include "core/project_io.h"
#include "core/setup.h"
#include "core/voxelize.h"
#include "gpu/optimizer.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace topopt;

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void printMemory() {
    size_t freeB = 0, totalB = 0;
    gpu::deviceMemInfo(freeB, totalB);
    std::printf("GPU memory: %.1f MB in solver buffers (peak %.1f MB); device total %.0f MB, in use by all processes %.0f MB\n",
                gpu::deviceBytesAllocated() / 1048576.0, gpu::deviceBytesPeak() / 1048576.0, totalB / 1048576.0,
                (totalB - freeB) / 1048576.0);
}

int runOptimization(const Problem& prob, const OptSettings& set, const std::string& outDir) {
    const Grid& g = prob.grid;
    std::printf("Grid %d x %d x %d voxels of %.4g mm (%zu elements, %zu dofs)\n", g.nx, g.ny, g.nz, g.h, g.numElems(), g.numDofs());
    std::printf("Material %s: E = %.6g MPa, nu = %.3g\n", prob.material.name.c_str(), prob.material.E, prob.material.nu);
    std::printf("Volume fraction limit %.3f, filter radius %.4g mm, optimizer %s, device %s\n", set.volfrac, set.rmin,
                set.optimizer == OptimizerKind::OC ? "OC" : "MMA", gpu::deviceName());
    const double t0 = now();
    gpu::Optimizer opt(prob, set);
    std::printf("Multigrid levels: %d\n", opt.pipeline().solver().numLevels());
    printMemory();
    std::printf("%5s %14s %8s %8s %6s %6s %8s %8s\n", "iter", "obj [N mm]", "volume", "change", "p", "beta", "PCG its", "time [s]");
    gpu::IterInfo info;
    bool more = true;
    while (more) {
        more = opt.step(info);
        std::printf("%5d %14.6e %8.4f %8.4f %6.2f %6.1f %8d %8.3f\n", info.iter, info.objective, info.volume, info.change,
                    info.penal, info.beta, info.pcgIters, info.seconds);
        std::fflush(stdout);
    }
    std::printf("Stopped: %s\n", info.stopReason.c_str());
    const gpu::EvalResult fin = opt.evaluateCurrent();
    const double total = now() - t0;
    const std::vector<gpu::real> rho = opt.pipeline().physicalDensity();
    double mnd = 0; size_t nIn = 0;
    for (size_t e = 0; e < rho.size(); ++e)
        if (prob.cls[e] != Outside) { mnd += 4.0 * rho[e] * (1.0 - rho[e]); ++nIn; }
    mnd /= double(nIn);
    std::printf("Final design: weighted compliance %.6e N mm, volume fraction %.4f, grayness (mean 4 rho (1-rho)) %.2f %%\n",
                fin.objective, fin.volume, 100 * mnd);
    for (size_t i = 0; i < prob.cases.size(); ++i)
        std::printf("  load case '%s': compliance %.6e N mm, PCG %d its, true rel. residual %.1e\n", prob.cases[i].name.c_str(),
                    fin.compliance[i], fin.stats[i].iters, fin.stats[i].trueRelRes);
    std::printf("Total time %.1f s for %d iterations (%.3f s / iteration)\n", total, info.iter, total / info.iter);
    printMemory();

    if (!outDir.empty()) {
        std::filesystem::create_directories(outDir);
        saveDensity(outDir + "/density.bin", g, std::vector<float>(rho.begin(), rho.end()));
        std::ofstream csv(outDir + "/history.csv");
        csv << "iter,objective_Nmm,volume,change,penal,beta,pcg_iters,seconds\n";
        for (const auto& h : opt.history())
            csv << h.iter << ',' << h.objective << ',' << h.volume << ',' << h.change << ',' << h.penal << ',' << h.beta << ','
                << h.pcgIters << ',' << h.seconds << '\n';
        nlohmann::json js;
        js["iterations"] = info.iter;
        js["stop_reason"] = info.stopReason;
        js["objective_Nmm"] = fin.objective;
        js["volume_fraction"] = fin.volume;
        js["grayness"] = mnd;
        js["compliance_Nmm"] = fin.compliance;
        js["seconds"] = total;
        js["gpu_buffer_bytes_peak"] = gpu::deviceBytesPeak();
        std::ofstream(outDir + "/summary.json") << js.dump(2) << '\n';
        std::printf("Wrote %s/{density.bin, history.csv, summary.json}\n", outDir.c_str());
    }
    return 0;
}

int runSolve(int nx, int ny, int nz, double rtol) {
    // Uniform solid cantilever, PLA-like, 1 mm voxels: one cold-start solve.
    Problem p = bench::cantilever(nx, ny, nz, 1.0, Material{"PLA", 3500.0, 0.36, 50.0}, -1.0);
    const Grid& g = p.grid;
    std::printf("Single solve: %d x %d x %d = %zu elements, %zu dofs, device %s\n", nx, ny, nz, g.numElems(), g.numDofs(), gpu::deviceName());
    gpu::SolverParams sp; sp.rtol = rtol; sp.maxIter = 1000;
    double t0 = now();
    gpu::GpuSolver solver(g, p.material.nu, sp);
    gpu::fill(g.numElems(), gpu::real(p.material.E * g.h), solver.modulusH());
    solver.setDirichlet(p.cases[0].fixed);
    solver.setup();
    gpu::sync();
    std::printf("Levels %d, setup (incl. coarse factorization) %.3f s\n", solver.numLevels(), now() - t0);
    std::vector<double> f(g.numDofs(), 0.0), u;
    for (const auto& [dof, val] : p.cases[0].load) f[dof] += val;
    const gpu::SolveStats st = solver.solve(f, u);
    std::printf("PCG: %d iterations, rel. residual %.2e (true %.2e), %.3f s (%.1f ms / iteration)\n", st.iters, st.relRes,
                st.trueRelRes, st.seconds, 1000 * st.seconds / std::max(1, st.iters));
    printMemory();
    return st.converged ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> args(argv + 1, argv + argc);
        auto option = [&](const char* name, const char* def) -> std::string {
            for (size_t i = 0; i + 1 < args.size(); ++i)
                if (args[i] == name) return args[i + 1];
            return def;
        };
        auto flag = [&](const char* name) {
            for (const auto& a : args) if (a == name) return true;
            return false;
        };
        if (args.empty() || args[0] == "--help" || args[0] == "help") {
            std::printf("usage:\n  topopt_cli info\n  topopt_cli run <project.json> [--out dir]\n"
                        "  topopt_cli bench <cantilever|mbb> [nx ny nz] [--top3d] [--optimizer oc|mma] [--volfrac v] [--rmin mm] [--max-iter n] [--out dir]\n"
                        "  topopt_cli solve <nx> <ny> <nz> [--rtol r]\n");
            return args.empty() ? 1 : 0;
        }
        if (args[0] == "info") {
            std::printf("Device: %s\n", gpu::deviceName());
            printMemory();
            std::printf("Material library (E [MPa], nu, yield [MPa]):\n");
            for (const auto& m : materialLibrary()) std::printf("  %-18s %9.0f  %.2f  %6.0f\n", m.name.c_str(), m.E, m.nu, m.yield);
            return 0;
        }
        if (args[0] == "run" && args.size() >= 2) {
            OptSettings set;
            const Problem p = loadProject(args[1], set);
            return runOptimization(p, set, option("--out", ""));
        }
        if (args[0] == "bench" && args.size() >= 2) {
            int nx = 60, ny = 4, nz = 20;
            if (args.size() >= 5 && args[2][0] != '-') { nx = std::stoi(args[2]); ny = std::stoi(args[3]); nz = std::stoi(args[4]); }
            Problem p = args[1] == "mbb" ? bench::mbb(nx, ny, nz) : bench::cantilever(nx, ny, nz);
            const double volfrac = std::stod(option("--volfrac", "0.3")), rmin = std::stod(option("--rmin", "1.5"));
            OptSettings set;
            if (flag("--top3d")) set = bench::top3dSettings(volfrac, rmin);
            set.volfrac = volfrac;
            set.rmin = rmin;
            const std::string optName = option("--optimizer", "");
            if (optName == "mma") set.optimizer = OptimizerKind::MMA;
            else if (optName == "oc") set.optimizer = OptimizerKind::OC;
            set.maxIter = std::stoi(option("--max-iter", std::to_string(set.maxIter).c_str()));
            return runOptimization(p, set, option("--out", ""));
        }
        if (args[0] == "run-setup" && args.size() >= 2) {
            Setup s = loadSetup(args[1]);
            const std::string hArg = option("--h", "");
            if (!hArg.empty()) s.voxelSize = std::stod(hArg);
            const TriMesh mesh = loadSetupGeometry(s);
            VoxelizeOptions vo;
            vo.h = s.voxelSize;
            const VoxelizeResult vox = voxelize(mesh, vo);
            const FaceVoxelMap map(mesh, vox);
            BuildReport rep;
            const Problem p = buildProblem(mesh, vox, map, s, &rep);
            std::printf("%s: %zu triangles, %u faces; %zu part voxels of %.4g mm\n", s.geometryPath.c_str(), mesh.tris.size(), mesh.numFaces, vox.inside, vo.h);
            for (const auto& w : rep.warnings) std::printf("warning: %s\n", w.c_str());
            return runOptimization(p, s.settings, option("--out", ""));
        }
        if (args[0] == "voxelize" && args.size() >= 2) {
            const double t0 = now();
            const TriMesh mesh = loadMesh(args[1]);
            const double tLoad = now() - t0;
            double lo[3], hi[3];
            mesh.bounds(lo, hi);
            std::printf("%s: %zu triangles, %zu vertices", args[1].c_str(), mesh.tris.size(), mesh.verts.size());
            if (mesh.numFaces) std::printf(", %u B-rep faces", mesh.numFaces);
            std::printf(" (loaded in %.3f s)\n", tLoad);
            std::printf("Size %.4f x %.4f x %.4f mm, volume %.6g mm^3, area %.6g mm^2, open edges %zu\n", hi[0] - lo[0], hi[1] - lo[1],
                        hi[2] - lo[2], mesh.signedVolume(), mesh.area(), mesh.countOpenEdges());
            VoxelizeOptions vo;
            vo.h = std::stod(option("--h", "1.0"));
            const double t1 = now();
            const VoxelizeResult r = voxelize(mesh, vo);
            std::printf("Voxel size %.4g mm: grid %d x %d x %d (multiples of %d) = %zu voxels, %zu inside (%.3f s)\n", vo.h, r.grid.nx,
                        r.grid.ny, r.grid.nz, 1 << r.padPower, r.grid.numElems(), r.inside, now() - t1);
            std::printf("Voxel volume %.6g mm^3 (%+.3f %% vs mesh), %zu voxels decided by majority vote\n", r.voxelVolume,
                        100 * (r.voxelVolume - r.meshVolume) / r.meshVolume, r.disagreements);
            std::printf("Estimated GPU buffers for 1 load case: %.0f MB\n", estimateGpuBytes(r.grid, 1) / 1048576.0);
            const std::string out = option("--out", "");
            if (!out.empty()) {
                std::filesystem::create_directories(out);
                std::vector<float> rho(r.cls.size());
                for (size_t e = 0; e < rho.size(); ++e) rho[e] = r.cls[e] != Outside ? 1.0f : 0.0f;
                saveDensity(out + "/voxels.bin", r.grid, rho);
                std::printf("Wrote %s/voxels.bin\n", out.c_str());
            }
            return 0;
        }
        if (args[0] == "solve" && args.size() >= 4)
            return runSolve(std::stoi(args[1]), std::stoi(args[2]), std::stoi(args[3]), std::stod(option("--rtol", "1e-5")));
        std::fprintf(stderr, "unknown command; try --help\n");
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
