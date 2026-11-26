// Volume continuation for low volume fractions (THEORY 17.18). Tolerances fixed before the first run.
// The 3D bracket sample (samples/bracket_3d.generate.json) at 2 % volume, 2 mm voxels, no minimum
// thickness, 45 iterations (the continuation takes 40):
//  1. With continuation (the default for generated parts, start 12 %): the volume of iteration 1 is
//     within 3 % of 0.12; from iteration 3 on the volume is within 5 % of that iteration's limit;
//     the compliance never grows more than 3x from one iteration to the next; after iteration 45
//     the volume is within 5 % of 0.02.
//  2. Without continuation: reported only (on the full 0.67 mm model it diverged: volume 0.015 ->
//     0.18 and compliance x600 within 4 iterations).
#include "check.h"
#include "core/generate.h"
#include "gpu/optimizer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

using namespace topopt;

int main() {
    std::string path = "../samples/bracket_3d.generate.json";
    if (!std::filesystem::exists(path)) path = "samples/bracket_3d.generate.json";
    for (int mode = 1; mode >= 0; --mode) {
        GenerateSetup s = loadGenerate(path);
        s.voxelSize = 2.0;
        s.settings.minThickness = 0;
        s.settings.volfrac = 0.02;
        s.settings.maxIter = 45;
        const GenerateModel m = buildGenerated(s);
        OptSettings o = effectiveSettings(s, m);
        if (mode == 0) o.volStart = 0;
        std::printf("%s (volStart %.2f):\n", mode ? "1. With continuation" : "2. Without continuation", o.volStart);
        gpu::Optimizer opt(m.problem, o);
        gpu::IterInfo info;
        while (opt.step(info)) {}
        const auto& h = opt.history();
        const double n = o.penalEvery * (o.penalEnd - o.penalStart) / o.penalStep;
        double worstVol = 0, worstJump = 0;
        for (size_t k = 0; k < h.size(); ++k) {
            const double t = std::clamp((h[k].iter - 1) / n, 0.0, 1.0);
            const double lim = o.volStart > o.volfrac ? o.volStart * std::pow(o.volfrac / o.volStart, t) : o.volfrac;
            if (h[k].iter >= 3) worstVol = std::max(worstVol, std::abs(h[k].volume / lim - 1));
            if (k > 0) worstJump = std::max(worstJump, h[k].objective / h[k - 1].objective);
            if (k % 5 == 0 || k + 1 == h.size())
                std::printf("  iter %3d: compliance %.4g N mm, volume %.4f (limit %.4f)\n", h[k].iter, h[k].objective, h[k].volume, lim);
        }
        const double vEnd = opt.evaluateCurrent().volume;
        std::printf("  largest volume deviation from the limit %.1f %%, largest compliance jump x%.2f, final volume %.4f\n", 100 * worstVol, worstJump, vEnd);
        if (mode == 1) {
            tt::checkRel(h[0].volume, 0.12, 0.03, "continuation: iteration 1 starts at 12 %");
            tt::checkBelow(worstVol, 0.05, "continuation: volume follows the limit within 5 %");
            tt::checkBelow(worstJump, 3.0, "continuation: compliance never jumps more than 3x");
            tt::checkRel(vEnd, 0.02, 0.05, "continuation: volume reaches 2 %");
        }
    }
    return tt::finish("test_volume_continuation");
}
