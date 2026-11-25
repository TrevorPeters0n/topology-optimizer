// Templates (phase 7 of docs/GENERATE_PLAN.md). CPU only. Tolerances fixed before the first run.
//  1. Multirotor frame for 3, 4, 6 and 8 motors: the quick and the full checks report no error;
//     for 4 motors (exact 4-fold and mirror symmetry) no warning either; motors lie on the
//     wheelbase circle, evenly spaced (1e-9 mm).
//  2. Punch-out is a free body whose acceleration is (n T - M g0) / M (1e-9 relative); with an
//     even number of motors the alternating motor torques cancel (angular acceleration below
//     1e-6 rad/s^2); hard landing is supported; arm strike is a free body that spins (> 1 rad/s^2).
//  3. Bracket template: checks report no error; the nodal loads sum to the force (1e-9 N).
//  4. Project file round trip of the frame template (features, keep-outs, masses, cases, rules).
#include "check.h"
#include "core/generate.h"
#include <cmath>
#include <cstdio>

using namespace topopt;

int main() {
    auto errors = [](const std::vector<Issue>& v, bool warnToo) {
        int n = 0;
        for (const auto& i : v)
            if (i.level == Issue::Error || (warnToo && i.level == Issue::Warning)) { ++n; std::printf("      %s: %s\n", i.level == Issue::Error ? "error" : "warning", i.title.c_str()); }
        return n;
    };
    std::printf("1./2. Multirotor frame template\n");
    for (int n : {3, 4, 6, 8}) {
        QuadTemplate t;
        t.motors = n;
        const GenerateSetup s = quadFrameTemplate(t);
        const auto q = checkGenerate(s), f = checkGenerateFull(s);
        const int bad = errors(q, n == 4) + errors(f, n == 4);
        char msg[128];
        std::snprintf(msg, sizeof msg, "%d motors: no errors%s", n, n == 4 ? " or warnings" : "");
        tt::checkTrue(bad == 0, msg);
        double worst = 0;
        for (int k = 0; k < n; ++k) {
            const double r = std::hypot(s.features[k].pos[0], s.features[k].pos[1]);
            worst = std::max(worst, std::abs(r - 0.5 * t.wheelbase));
            const int k2 = (k + 1) % n;
            const double d = std::hypot(s.features[k2].pos[0] - s.features[k].pos[0], s.features[k2].pos[1] - s.features[k].pos[1]);
            worst = std::max(worst, std::abs(d - t.wheelbase * std::sin(3.14159265358979323846 / n)));
        }
        std::snprintf(msg, sizeof msg, "%d motors: on the wheelbase circle, evenly spaced [mm]", n);
        tt::checkBelow(worst, 1e-9, msg);
        const GenerateModel m = buildGenerated(s);
        const double M = n * t.motorMass + t.stackMass + t.batteryMass;
        const double az = (n * t.thrust - M * 1e-3 * kStandardGravity) / (M * 1e-3 * kStandardGravity);
        const FreeBodyCase& po = m.freeBody[0];
        const FreeBodyCase& ld = m.freeBody[1];
        const FreeBodyCase& as = m.freeBody[2];
        const double w = std::sqrt(po.angAccel[0] * po.angAccel[0] + po.angAccel[1] * po.angAccel[1] + po.angAccel[2] * po.angAccel[2]);
        const double ws = std::sqrt(as.angAccel[0] * as.angAccel[0] + as.angAccel[1] * as.angAccel[1] + as.angAccel[2] * as.angAccel[2]);
        std::printf("  %d motors: punch-out %.4f g (expected %.4f), spin %.2e rad/s^2; landing free: %d; arm strike spin %.4g rad/s^2\n", n, po.accel[2], az, w,
                    ld.free, ws);
        std::snprintf(msg, sizeof msg, "%d motors: punch-out acceleration", n);
        tt::checkRel(po.accel[2], az, 1e-9, msg);
        if (n % 2 == 0) {
            std::snprintf(msg, sizeof msg, "%d motors: motor torques cancel in punch-out", n);
            tt::checkBelow(w, 1e-6, msg);
        }
        std::snprintf(msg, sizeof msg, "%d motors: landing supported, punch-out and arm strike free, the strike spins the frame", n);
        tt::checkTrue(po.free && !ld.free && as.free && ws > 1.0, msg);
    }

    std::printf("3. Bracket template\n");
    {
        BracketTemplate t;
        t.force[0] = 30; t.force[1] = -20; t.force[2] = -100;
        const GenerateSetup s = bracketTemplate(t);
        tt::checkTrue(errors(checkGenerate(s), false) + errors(checkGenerateFull(s), false) == 0, "bracket template: no errors");
        const GenerateModel m = buildGenerated(s);
        double F[3] = {0, 0, 0};
        for (const auto& l : m.problem.cases[0].load) F[l.first % 3] += l.second;
        const double err = std::abs(F[0] - 30) + std::abs(F[1] + 20) + std::abs(F[2] + 100);
        std::printf("  resultant (%.9g, %.9g, %.9g) N\n", F[0], F[1], F[2]);
        tt::checkBelow(err, 1e-9, "bracket template: load resultant [N]");
    }

    std::printf("4. Project file\n");
    {
        const GenerateSetup s = quadFrameTemplate(QuadTemplate{});
        saveGenerate("test_templates.json", s);
        const GenerateSetup r = loadGenerate("test_templates.json");
        std::remove("test_templates.json");
        const bool same = r.features.size() == s.features.size() && r.keepOuts.size() == s.keepOuts.size() && r.masses.size() == s.masses.size() &&
                          r.loads.size() == s.loads.size() && r.caseNames == s.caseNames && r.rules.fold == s.rules.fold && r.rules.flat == s.rules.flat &&
                          r.rules.mirror[0] == s.rules.mirror[0] && r.referenceFeature == s.referenceFeature && r.caseGLoad[1][2] == s.caseGLoad[1][2];
        tt::checkTrue(same, "frame template survives the project file");
    }
    std::printf("5. Minimum member thickness setting (added with docs/THICKNESS_PLAN.md step 5)\n");
    {
        GenerateSetup s = quadFrameTemplate(QuadTemplate{});
        s.settings.minThickness = 2.0;
        tt::checkRel(effectiveVoxelSize(s), 2.0 / 3.0, 1e-12, "voxels refined to a third of the 2 mm minimum");
        const GenerateModel m = buildGenerated(s);
        tt::checkRel(m.problem.grid.h, 2.0 / 3.0, 1e-12, "the voxel model uses the refined size");
        auto hasWarn = [](const std::vector<Issue>& v, const char* t) { for (const auto& i : v) if (i.level == Issue::Warning && i.title.find(t) != std::string::npos) return true; return false; };
        tt::checkTrue(!hasWarn(checkGenerate(s), "thinner than the minimum"), "template bosses (2 mm walls) are not reported");
        GenerateSetup thin = s;
        thin.features[0].bossDia = thin.features[0].holeDia + 2.8; // 1.4 mm wall
        tt::checkTrue(hasWarn(checkGenerate(thin), "thinner than the minimum"), "a 1.4 mm boss wall is reported");
        saveGenerate("test_templates_min.json", s);
        const GenerateSetup r = loadGenerate("test_templates_min.json");
        std::remove("test_templates_min.json");
        tt::checkTrue(r.settings.minThickness == 2.0, "minimum thickness survives the project file");
    }
    return tt::finish("test_templates");
}
