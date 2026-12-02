// Volume search for the lightest part with a required safety factor (nextSearchVolume, generate.h).
// CPU only, synthetic safety-factor curves. Tolerances fixed before the first run. Target S = 2,
// start at 12 %, volume fraction between 0.01 and 0.6, at most 7 runs as in the CLI and app:
//  A. SF = 2.36 (v / 0.02)^0.6 (the 3D bracket's trend): done within 6 runs; the lightest passing
//     volume is at most 1.15 x the exact one.
//  B. SF = 1 + 40 v (not a power law): done within 7 runs; lightest passing volume <= 1.15 x exact.
//  C. SF = 1.5 for every volume (unreachable): the search stops within 7 runs with nothing passing.
//  D. Features' share against the volume fraction (improvements.md #13; NEMA 17 sample, mass budget
//     off): featuresShare equals the fill-weighted share the optimizer tests (recomputed here,
//     rel. 1e-12); the setup check reports an error at volume fraction 0.98 x share, none at
//     1.05 x share (a warning instead); with 1.05 x share the coarse stage is accepted only if its
//     own features' share is at most 0.9 x the volume fraction, and at 0.3 it is accepted.
//  E. Lightest part within limits, the correction after a run (correctLimits, THEORY 17.33), S = 2:
//     strength 2.05 / buckling 3 -> done; 7.26 / 3.35 (both above) -> stress x 1.5, buckling
//     target x 0.7; 2.5 / 1.3 -> buckling target x 1.5 (capped), stress unchanged; 1.6 / 2.5 ->
//     stress x 0.8; 2.5 / 1.5 without the buckling constraint -> stress x sqrt(0.75). Exact (1e-12).
#include "check.h"
#include "core/generate.h"
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>

using namespace topopt;

struct Out { int runs = 0; double best = -1; bool done = false; };

static Out searchOn(const std::function<double(double)>& sf, double S) {
    std::vector<SearchTrial> trials;
    double v = 0.12;
    Out o;
    for (int k = 0; k < 7; ++k) {
        const double s = sf(v);
        trials.push_back({v, s});
        ++o.runs;
        std::printf("    run %d: v = %.5f, SF = %.4f\n", k + 1, v, s);
        if (s >= 0.98 * S && (o.best < 0 || v < o.best)) o.best = v;
        const double next = nextSearchVolume(trials, S, 0.01, 0.6);
        if (next < 0) { o.done = true; break; }
        v = next;
    }
    return o;
}

int main() {
    const double S = 2.0;
    std::printf("A. power law\n");
    {
        auto f = [](double v) { return 2.36 * std::pow(v / 0.02, 0.6); };
        const double exact = 0.02 * std::pow(0.98 * S / 2.36, 1 / 0.6);
        const Out o = searchOn(f, S);
        std::printf("  %d runs, lightest passing %.5f, exact %.5f (x%.3f)\n", o.runs, o.best, exact, o.best / exact);
        tt::checkTrue(o.done && o.runs <= 6, "A: done within 6 runs");
        tt::checkTrue(o.best > 0 && o.best <= 1.15 * exact, "A: lightest passing volume <= 1.15 x exact");
    }
    std::printf("B. linear\n");
    {
        auto f = [](double v) { return 1 + 40 * v; };
        const double exact = (0.98 * S - 1) / 40;
        const Out o = searchOn(f, S);
        std::printf("  %d runs, lightest passing %.5f, exact %.5f (x%.3f)\n", o.runs, o.best, exact, o.best / exact);
        tt::checkTrue(o.done && o.runs <= 7, "B: done within 7 runs");
        tt::checkTrue(o.best > 0 && o.best <= 1.15 * exact, "B: lightest passing volume <= 1.15 x exact");
    }
    std::printf("C. unreachable\n");
    {
        auto f = [](double) { return 1.5; };
        const Out o = searchOn(f, S);
        std::printf("  %d runs, lightest passing %.5f\n", o.runs, o.best);
        tt::checkTrue(o.runs <= 7 && o.best < 0, "C: stops, nothing passes");
    }
    std::printf("D. features' share vs the volume fraction\n");
    {
        GenerateSetup gs = loadGenerate(std::string(TOPOPT_SOURCE_DIR) + "/samples/nema17_motor_mount.generate.json");
        gs.massBudget = 0;
        gs.settings.safetyFactor = 0;
        gs.settings.formulation = Formulation::MinCompliance;
        const GenerateModel m = buildGenerated(gs);
        double sol = 0, part = 0;
        size_t nd = 0, ns = 0;
        for (size_t e = 0; e < m.problem.cls.size(); ++e) {
            if (m.problem.cls[e] == Outside) continue;
            part += m.problem.fillAt(e);
            if (m.problem.cls[e] == Solid) { sol += m.problem.fillAt(e); ++ns; }
            else ++nd;
        }
        const double share = featuresShare(m.problem);
        std::printf("  fine grid: features %.3f %% fill-weighted, %.3f %% by whole voxels\n", 100 * share, 100.0 * ns / (nd + ns));
        tt::checkRel(share, sol / part, 1e-12, "D: featuresShare = fill-weighted share");
        auto shareIssue = [&](double vf, Issue::Level lv) {
            GenerateSetup t = gs;
            t.settings.volfrac = vf;
            for (const Issue& i : checkGenerateFull(t))
                if (i.level == lv && i.title.find("features already use") != std::string::npos) return true;
            return false;
        };
        tt::checkTrue(shareIssue(0.98 * share, Issue::Error), "D: error at 0.98 x share");
        tt::checkTrue(!shareIssue(1.05 * share, Issue::Error), "D: no error at 1.05 x share");
        tt::checkTrue(shareIssue(1.05 * share, Issue::Warning), "D: warning at 1.05 x share");
        for (double vf : {1.05 * share, 0.3}) {
            GenerateSetup t = gs;
            t.settings.volfrac = vf;
            OptSettings fine = effectiveSettings(t, m);
            CoarseStage cs;
            const bool ok = prepareCoarseStage(t, m, fine, cs, 8, 0);
            const double cshare = ok ? featuresShare(cs.model.problem) : -1;
            std::printf("  volume fraction %.4f: coarse stage %s (coarse features share %.3f %%)\n", vf, ok ? "used" : "skipped", 100 * cshare);
            if (ok) tt::checkBelow(cshare, 0.9 * vf + 1e-12, "D: coarse features share <= 0.9 x volume fraction");
            if (vf == 0.3) tt::checkTrue(ok, "D: coarse stage used at 0.3");
        }
    }
    std::printf("E. Correction of a minimum-volume run\n");
    {
        const LimitCorrection a = correctLimits(2, 2.05, 3.0, true);
        tt::checkTrue(a.done, "E. 2.05 / 3: done");
        const LimitCorrection b = correctLimits(2, 7.26, 3.35, true);
        tt::checkTrue(!b.done, "E. 7.26 / 3.35: run again");
        tt::checkRel(b.stressScale, 1.5, 1e-12, "E. 7.26 / 3.35: stress limit x 1.5");
        tt::checkRel(b.bucklingScale, 0.7, 1e-12, "E. 7.26 / 3.35: buckling target x 0.7");
        const LimitCorrection c = correctLimits(2, 2.5, 1.3, true);
        tt::checkRel(c.bucklingScale, 1.5, 1e-12, "E. 2.5 / 1.3: buckling target x 1.5");
        tt::checkRel(c.stressScale, 1.0, 1e-12, "E. 2.5 / 1.3: stress unchanged");
        const LimitCorrection d = correctLimits(2, 1.6, 2.5, true);
        tt::checkRel(d.stressScale, 0.8, 1e-12, "E. 1.6 / 2.5: stress x 0.8");
        tt::checkRel(d.bucklingScale, 1.0, 1e-12, "E. 1.6 / 2.5: buckling unchanged");
        const LimitCorrection e = correctLimits(2, 2.5, 1.5, false);
        tt::checkRel(e.stressScale, std::sqrt(0.75), 1e-12, "E. 2.5 / 1.5 without buckling constraint: stress x sqrt(0.75)");
    }
    return tt::finish("test_volume_search");
}
