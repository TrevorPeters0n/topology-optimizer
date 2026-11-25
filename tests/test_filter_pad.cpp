// Filter padding at the envelope boundary (docs/THICKNESS_PLAN.md B3, THEORY 17.16).
// Tolerances fixed before the first run.
//  1. Values, a fully dense design (x = 1), filter radius 2 mm (since the minimum-thickness
//     setting refines the voxels to 2/3 mm, the expectation is computed on that grid; it first
//     assumed 1 mm voxels):
//     - a voxel deep inside the envelope filters to 1 (1e-6);
//     - a voxel on an envelope face filters to (weights of in-part neighbours) / (full kernel
//       weight), computed independently here (1e-5) - i.e. the outside counts as empty;
//     - with the flat-plate rule along Z, a voxel on the plate's top face (laterally inside)
//       filters to 1 (1e-6): the plate keeps its thickness.
//  2. Gradient with the padded filter (CPU double reference, step-size study as test_gradient):
//     best step within 1e-5, error falls >= 30x from 1e-2 to 1e-3 or is < 1e-6 there; GPU vs CPU
//     objective 1e-4, gradient rel. L2 1e-3.
#include "check.h"
#include "core/chain_ref.h"
#include "core/generate.h"
#include "gpu/pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

using namespace topopt;

static GenerateSetup slab(bool flat) {
    GenerateSetup s;
    s.voxelSize = 1.0;
    Feature b; b.kind = FeatureKind::Block; b.sizeA = 4; b.sizeB = 4; b.height = 4; b.keepClear = false;
    Feature b1 = b; b1.pos[0] = -20; Feature b2 = b; b2.pos[0] = 20;
    s.features = {b1, b2};
    s.margin[0] = s.margin[1] = 2; s.margin[2] = s.margin[3] = 10; s.margin[4] = s.margin[5] = 3;
    s.settings.minThickness = 2.0;
    s.settings.rmin = 2.0;
    s.rules.flat = flat; s.rules.flatAxis = 2;
    return s;
}

int main() {
    std::printf("1. Values of a dense design\n");
    for (bool flat : {false, true}) {
        const GenerateSetup s = slab(flat);
        const GenerateModel m = buildGenerated(s);
        const Problem& p = m.problem;
        const Grid& g = p.grid;
        OptSettings o = s.settings;
        o.betaMax = 0;
        gpu::Pipeline pipe(p, o);
        pipe.setDesign(std::vector<gpu::real>(g.numElems(), 1.0f));
        pipe.updatePhysical(0.0);
        const std::vector<gpu::real> f = pipe.filteredDensity();
        double lo[3], hi[3];
        envelopeBox(s, lo, hi);
        auto idx = [&](double x, double y, double z) {
            return g.elem(int((x - g.origin[0]) / g.h), int((y - g.origin[1]) / g.h), int((z - g.origin[2]) / g.h));
        };
        // deep inside: middle of the envelope, away from the blocks
        const size_t eIn = idx(0.5, 0.5, 0.5);
        // on the +Y face, laterally in the middle; on the +Z face
        const size_t eY = idx(0.5, hi[1] - 0.5, 0.5), eZ = idx(0.5, 0.5, hi[2] - 0.5);
        auto expected = [&](size_t e) {
            const int i = int(e % g.nx), j = int((e / g.nx) % g.ny), k = int(e / (size_t(g.nx) * g.ny));
            const double R = 2.0 / g.h; // filter radius 2 mm in voxels of the (refined) grid
            double in = 0, all = 0;
            const int rr = int(std::ceil(R));
            for (int dz = -rr; dz <= rr; ++dz) for (int dy = -rr; dy <= rr; ++dy) for (int dx = -rr; dx <= rr; ++dx) {
                const double w = R - std::sqrt(double(dx * dx + dy * dy + dz * dz));
                if (w <= 0) continue;
                const int a = i + dx, b = j + dy, c = k + dz;
                const bool inGrid = a >= 0 && b >= 0 && c >= 0 && a < g.nx && b < g.ny && c < g.nz;
                const bool part = inGrid && p.cls[g.elem(a, b, c)] != Outside;
                const double zc = g.origin[2] + (c + 0.5) * g.h;
                const bool acrossPlateFace = flat && (zc < lo[2] || zc > hi[2]);
                if (acrossPlateFace) continue;
                all += w;
                if (part) in += w;
            }
            return in / all;
        };
        std::printf("  flat %d: inside %.6f; +Y face %.6f (expected %.6f); +Z face %.6f (expected %.6f)\n", flat, f[eIn], f[eY], expected(eY), f[eZ], expected(eZ));
        char msg[96];
        std::snprintf(msg, sizeof msg, "flat %d: deep inside filters to 1", flat);
        tt::checkBelow(std::abs(f[eIn] - 1.0), 1e-6, msg);
        std::snprintf(msg, sizeof msg, "flat %d: +Y face = in-part weight / full weight", flat);
        tt::checkBelow(std::abs(f[eY] - expected(eY)), 1e-5, msg);
        if (flat) tt::checkBelow(std::abs(f[eZ] - 1.0), 1e-6, "flat plate: its top face filters to 1");
        else tt::checkBelow(std::abs(f[eZ] - expected(eZ)), 1e-5, "+Z face = in-part weight / full weight");
    }

    std::printf("2. Gradient with the padded filter\n");
    {
        Problem p;
        p.grid.nx = 10; p.grid.ny = 6; p.grid.nz = 6; p.grid.h = 0.5;
        p.material = Material{"test", 2000.0, 0.3, 0.0};
        const Grid& g = p.grid;
        p.cls.assign(g.numElems(), Design);
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i)
            if (i >= 7 && k >= 4) p.cls[g.elem(i, j, k)] = Outside;
        LoadCase a; a.name = "A"; a.fixed.assign(g.numNodes(), 0);
        for (int k = 0; k <= g.nz; ++k) for (int j = 0; j <= g.ny; ++j) a.fixed[g.node(0, j, k)] = FixAll;
        for (int j = 0; j <= g.ny; ++j) a.load.emplace_back(uint32_t(3 * g.node(g.nx, j, 0) + 2), -1.0);
        p.cases = {a};
        OptSettings s; s.rmin = 1.0; s.solverRtol = 1e-7;
        p.filterNormR = s.rmin / g.h;
        p.filterNorm = paddedFilterNorm(g, p.cls, p.filterNormR, -1, 0, 0);
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> U(0.2, 0.9);
        std::vector<double> x(g.numElems());
        for (auto& v : x) v = U(rng);
        const double penal = 3, beta = 4;
        const RefEval ref = evaluateRef(p, s, x, penal, beta, true);
        std::vector<size_t> design;
        double gmax = 0;
        for (size_t e = 0; e < x.size(); ++e) if (p.cls[e] == Design) { design.push_back(e); gmax = std::max(gmax, std::abs(ref.dc[e])); }
        std::shuffle(design.begin(), design.end(), rng);
        const double steps[5] = {1e-2, 1e-3, 1e-4, 1e-5, 1e-6};
        double err[5], best = 1e300;
        for (int k = 0; k < 5; ++k) {
            double worst = 0;
            for (int t = 0; t < 20; ++t) {
                const size_t e = design[t];
                std::vector<double> xp = x, xm = x;
                xp[e] += steps[k]; xm[e] -= steps[k];
                const double fd = (evaluateRef(p, s, xp, penal, beta, false).objective - evaluateRef(p, s, xm, penal, beta, false).objective) / (2 * steps[k]);
                worst = std::max(worst, std::abs(fd - ref.dc[e]) / std::max(std::abs(ref.dc[e]), 1e-3 * gmax));
            }
            err[k] = worst; best = std::min(best, worst);
        }
        std::printf("  FD errors by step: %.1e %.1e %.1e %.1e %.1e\n", err[0], err[1], err[2], err[3], err[4]);
        tt::checkBelow(best, 1e-5, "CPU: compliance gradient with the padded filter vs FD");
        tt::checkTrue(err[0] / err[1] >= 30.0 || err[1] < 1e-6, "CPU: FD error falls >= 30x from 1e-2 to 1e-3, or is < 1e-6 there");
        gpu::Pipeline pipe(p, s);
        pipe.setDesign(std::vector<gpu::real>(x.begin(), x.end()));
        const gpu::EvalResult r = pipe.evaluate(penal, beta, true);
        const std::vector<gpu::real> dc = pipe.dense(pipe.dc());
        double num = 0, den = 0;
        for (size_t e : design) { num += (dc[e] - ref.dc[e]) * (dc[e] - ref.dc[e]); den += ref.dc[e] * ref.dc[e]; }
        tt::checkRel(r.objective, ref.objective, 1e-4, "GPU objective vs CPU (padded filter)");
        tt::checkBelow(std::sqrt(num / den), 1e-3, "GPU gradient vs CPU, rel. L2 (padded filter)");
    }
    return tt::finish("test_filter_pad");
}
