// Validation 6: 3D cantilever and MBB benchmarks.
//
// Reference: validation/top3d_port.py, an independent NumPy/SciPy
// implementation (assembled matrix, double precision, sparse direct solve) of
// the algorithm published as top3d (Liu & Tovar 2014). It is NOT the original
// top3d.m and these are not numbers copied from the paper; see the header of
// that script. The test reads validation/<problem>_reference.json and
// <problem>_reference_density.f32, so the reference can be regenerated.
//
// Problem: 60 x 4 x 20 voxels (top3d(60,20,4,...)), volfrac 0.3, p = 3,
// rmin = 1.5, OC, E0 = 1, nu = 0.3.
//
// Tolerances (fixed before the first GPU run):
//   A. iteration-1 compliance (uniform density)            1e-4 relative
//   B. compliance history, iterations 1..10                1e-3 relative
//   C. final compliance                                    2 %
//   D. final volume fraction                               1e-3 absolute
//   E. density field: mean |rho - rho_ref|                 <= 0.05
//   F. MMA instead of OC, same problem: final compliance within 5 % of the
//      reference (a different optimizer may land in a different local optimum)
//   G. default settings (MMA, continuation p 1->3, beta 1->32): grayness
//      mean(4 rho (1-rho)) <= 5 %, volume within 1e-3, and compliance of the
//      near-0/1 design not more than 10 % above the reference.
//      (When this was written I expected the 0/1 design to be the less stiff of
//      the two. It is the other way round: the reference design is 27 % gray and
//      SIMP with p = 3 penalises gray material, so the 0/1 design comes out
//      ~30 % stiffer. The check is kept as a one-sided sanity bound.)
//      The run must also stop by a convergence criterion, not the iteration cap.
// Iteration counts are reported without a tolerance.
#include "check.h"
#include "core/benchmarks.h"
#include "gpu/optimizer.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <fstream>
#include <string>

using namespace topopt;

struct Reference {
    bool ok = false;
    int iterations = 0;
    double finalObjective = 0, volume = 0;
    std::vector<double> history;
    std::vector<float> density;
};

static Reference loadReference(const std::string& name, size_t ne) {
    Reference r;
    const std::string dir = std::string(TOPOPT_SOURCE_DIR) + "/validation/";
    std::ifstream in(dir + name + "_reference.json");
    if (!in) return r;
    const nlohmann::json j = nlohmann::json::parse(in);
    r.iterations = j.at("iterations");
    r.finalObjective = j.at("final_objective");
    r.volume = j.at("volume");
    r.history = j.at("history").get<std::vector<double>>();
    std::ifstream bin(dir + name + "_reference_density.f32", std::ios::binary);
    r.density.resize(ne);
    bin.read(reinterpret_cast<char*>(r.density.data()), std::streamsize(ne * sizeof(float)));
    r.ok = bool(bin);
    return r;
}

struct Run { std::vector<gpu::IterInfo> history; gpu::EvalResult fin; std::vector<gpu::real> rho; double seconds = 0; };

static Run optimize(const Problem& p, const OptSettings& s) {
    Run r;
    gpu::Optimizer opt(p, s);
    gpu::IterInfo info;
    while (opt.step(info)) {}
    r.history = opt.history();
    r.fin = opt.evaluateCurrent();
    r.rho = opt.pipeline().physicalDensity();
    for (const auto& h : r.history) r.seconds += h.seconds;
    std::printf("  %zu iterations (%s), %.1f s, final compliance %.4f, volume %.4f\n", r.history.size(),
                r.history.back().stopReason.c_str(), r.seconds, r.fin.objective, r.fin.volume);
    return r;
}

static double grayness(const std::vector<gpu::real>& rho) {
    double s = 0;
    for (gpu::real v : rho) s += 4.0 * v * (1.0 - v);
    return s / double(rho.size());
}

static void benchmark(const char* name, const Problem& p, bool extras) {
    std::printf("== %s 60x4x20, top3d settings (OC, p=3, rmin=1.5, volfrac=0.3)\n", name);
    const Reference ref = loadReference(name, p.grid.numElems());
    tt::checkTrue(ref.ok, "reference files present (run validation/top3d_port.py)");
    if (!ref.ok) return;
    std::printf("  reference: %d iterations, final compliance %.4f, volume %.4f\n", ref.iterations, ref.finalObjective, ref.volume);

    const OptSettings s = bench::top3dSettings(0.3, 1.5);
    const Run r = optimize(p, s);
    tt::checkRel(r.history[0].objective, ref.history[0], 1e-4, "A. iteration-1 compliance");
    double worst = 0;
    for (size_t k = 0; k < 10 && k < r.history.size() && k < ref.history.size(); ++k)
        worst = std::max(worst, std::abs(r.history[k].objective - ref.history[k]) / ref.history[k]);
    tt::checkBelow(worst, 1e-3, "B. compliance history iterations 1..10, worst rel. difference");
    tt::checkRel(r.fin.objective, ref.finalObjective, 0.02, "C. final compliance");
    tt::checkBelow(std::abs(r.fin.volume - 0.3), 1e-3, "D. |final volume fraction - 0.3|");
    double diff = 0;
    for (size_t e = 0; e < r.rho.size(); ++e) diff += std::abs(double(r.rho[e]) - double(ref.density[e]));
    tt::checkBelow(diff / double(r.rho.size()), 0.05, "E. mean |rho - rho_ref|");
    std::printf("  (information) iterations: %zu here vs %d reference; grayness %.1f %%\n", r.history.size(), ref.iterations, 100 * grayness(r.rho));

    if (!extras) return;
    std::printf("== %s, MMA instead of OC\n", name);
    OptSettings sm = s;
    sm.optimizer = OptimizerKind::MMA;
    sm.changeOnPhysical = true;
    const Run rm = optimize(p, sm);
    tt::checkRel(rm.fin.objective, ref.finalObjective, 0.05, "F. MMA final compliance vs reference");
    tt::checkBelow(rm.fin.volume - 0.3, 1e-3, "F. MMA volume constraint violation");

    std::printf("== %s, default settings (MMA, continuation p 1->3, beta 1->32)\n", name);
    OptSettings sc;
    sc.volfrac = 0.3;
    sc.rmin = 1.5;
    const Run rc = optimize(p, sc);
    tt::checkBelow(grayness(rc.rho), 0.05, "G. grayness mean(4 rho (1-rho))");
    tt::checkBelow(std::abs(rc.fin.volume - 0.3), 1e-3, "G. |volume fraction - 0.3|");
    tt::checkBelow(rc.fin.objective / ref.finalObjective - 1.0, 0.10, "G. compliance excess over the (gray) reference");
    tt::checkTrue(rc.history.back().stopReason != "maximum iteration count", "G. stopped by a convergence criterion");
}

int main() {
    benchmark("cantilever", bench::cantilever(60, 4, 20), true);
    benchmark("mbb", bench::mbb(60, 4, 20), false);
    return tt::finish("test_topopt");
}
