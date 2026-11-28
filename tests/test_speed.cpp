// Speed-ups for generated parts (docs/SPEEDUP_OPTIONS.md, THEORY 17.20-17.21): adaptive projection
// steps, looser early solves and coarse-to-fine, against the plain fixed schedule.
// Tolerances fixed before the first run. Example bracket, 2 mm minimum thickness (2/3 mm voxels):
//  - final-part compliance with the speed-ups <= 1.02 x the plain run's;
//  - at most 0.1 % of the generated surface thinner than 1.67 mm (2 mm minus one export step);
//  - the export is one piece;
//  - iterations on the fine grid <= 60 % of the plain run's.
// Times are printed, not checked (they depend on the machine's state).
#include "check.h"
#include "core/connectivity.h"
#include "core/generate.h"
#include "core/warm_start.h"
#include "core/wall_thickness.h"
#include "gpu/analysis.h"
#include "gpu/optimizer.h"
#include <chrono>
#include <cstdio>
#include <memory>

using namespace topopt;

struct RunOut { double compliance = 0, thin = 0, seconds = 0; int fineIters = 0, coarseIters = 0; size_t extra = 0; };

static RunOut run(bool fast) {
    const auto t0 = std::chrono::steady_clock::now();
    GenerateSetup s = exampleBracket();
    s.voxelSize = 2.0 / 3.0;
    s.settings.maxIter = 300;
    s.settings.rmin = 2.0;
    s.settings.minThickness = 2.0;
    if (!fast) { s.settings.betaMinEvery = -1; s.settings.solverRtolEarly = -1; }
    const GenerateModel m = buildGenerated(s);
    OptSettings o = effectiveSettings(s, m);
    RunOut r;
    std::unique_ptr<FieldInitialDensity> init;
    if (fast) {
        CoarseStage cs;
        tt::checkTrue(prepareCoarseStage(s, m, o, cs, 8, 0), "coarse stage prepared");
        gpu::Optimizer oc(cs.model.problem, cs.settings);
        gpu::IterInfo info;
        while (oc.step(info)) {}
        r.coarseIters = info.iter;
        const std::vector<gpu::real> xd = oc.pipeline().design();
        std::vector<float> x(xd.size());
        for (size_t e = 0; e < xd.size(); ++e) x[e] = cs.model.problem.cls[e] == Outside ? -1.f : float(xd[e]);
        init = std::make_unique<FieldInitialDensity>(cs.model.problem.grid, std::move(x));
    }
    gpu::Optimizer opt(m.problem, o, init.get());
    gpu::IterInfo info;
    while (opt.step(info)) {}
    r.fineIters = info.iter;
    opt.evaluateCurrent();
    const std::vector<gpu::real> phys = opt.pipeline().physicalDensity(), filt = opt.pipeline().exportField();
    const TriMesh surf = generatedSurface(s, m.problem.grid, std::vector<float>(filt.begin(), filt.end()), 0.5f, s.exportUpsample, s.smoothIters);
    TriMesh copy = surf;
    dropSmallPieces(copy, 0.0, nullptr, &r.extra);
    auto exempt = [&](size_t, const double* a, const double* b) {
        const double mid[3] = {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
        for (const Feature& f : s.features) if (featureSolidSdf(f, mid) < 0) return true;
        return false;
    };
    const ThicknessReport tr = summarizeThickness(surf, wallThickness(surf), 2.0 - s.voxelSize / s.exportUpsample, exempt);
    r.thin = tr.areaTotal > 0 ? tr.areaBelow / tr.areaTotal : 0;
    const gpu::Analysis an = gpu::analyzeDensity(m.problem, o, std::vector<float>(phys.begin(), phys.end()), opt.penal());
    r.compliance = gpu::verifyExport(m.problem, o, surf, an).complianceMesh[0];
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  %s: %d fine + %d coarse iterations, %.1f s; final-part compliance %.5g N mm; thinner than 1.67 mm %.3f %%; extra pieces %zu\n",
                fast ? "speed-ups" : "plain    ", r.fineIters, r.coarseIters, r.seconds, r.compliance, 100 * r.thin, r.extra);
    return r;
}

int main() {
    std::printf("Example bracket, 2 mm minimum\n");
    const RunOut plain = run(false), fast = run(true);
    std::printf("  time ratio x%.2f\n", plain.seconds / fast.seconds);
    tt::checkTrue(fast.compliance <= 1.02 * plain.compliance, "speed-ups: final-part compliance <= 1.02 x plain");
    tt::checkBelow(fast.thin, 0.001, "speed-ups: surface thinner than 2 mm - one export step");
    tt::checkTrue(fast.extra == 0, "speed-ups: export is one piece");
    tt::checkTrue(fast.fineIters <= 0.6 * plain.fineIters, "speed-ups: fine-grid iterations <= 60 % of plain");
    return tt::finish("test_speed");
}
