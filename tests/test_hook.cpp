// Hook feature (generate.h, THEORY 17.26): an open arc around a bar. Criteria fixed before the
// first run. Bar along X from x = -10 to 10, inside diameter 16, outside 26, arc 200 degrees
// centred on +Z (so the opening faces -Z), bearing zone 90 degrees wide centred on (0, -1, 1);
// voxel 0.5 mm.
//  1. Every voxel of the hook has its centre inside the arc: radius 8..13, at most 100 degrees
//     from +Z. The voxel volume is within 3 % of 200/360 x pi (13^2 - 8^2) x 20 = 3665 mm^3, and
//     the two sides (y > 0, y < 0) within 2 % of each other.
//  2. Nothing can be material in the bar (radius < 8, whole grid length) or in the opening
//     channel (below the centre, |y| < 8, down to 21 mm): the hook stays open.
//  3. The support acts only on the bearing zone: every fixed node is at radius <= 8 + 0.75 h and
//     within 45 degrees of (0, -1, 1); some lie within 10 degrees of its centre and some beyond
//     35 degrees (the zone is filled, not one line).
//  4. The fields survive saving and loading the setup.
//  5. A 360 degree arc is an error of the setup check; 200 is not.
//  6. Volume fraction of the free space: 0.10 becomes share + 0.10 (1 - share) for the optimizer
//     (1e-12), and back; off, the value is used as is; the option survives save / load.
//  7. Failure summary (THEORY 17.30): buckling 2.09 below breaking 7.48 on a 98.07 N case reads
//     "about 2.09 x", "BUCKLES first", "20.9 kg", the feature name and the break at 7.48; with
//     breaking 1.5 it reads "BREAKS first" and buckling "2.09 x" second.
#include "check.h"
#include "core/generate.h"
#include "core/project_io.h"
#include "core/print_export.h"
#include <cmath>
#include <cstdio>
#include <filesystem>

using namespace topopt;

namespace {
const double kPi = 3.14159265358979323846;

GenerateSetup hookSetup() {
    GenerateSetup s;
    s.voxelSize = 0.5;
    s.settings.minThickness = 0;
    s.margin[0] = 0; s.margin[1] = 0;
    for (int a = 2; a < 6; ++a) s.margin[a] = 5;
    s.material = materialLibrary()[0];
    Feature h;
    h.name = "hook";
    h.kind = FeatureKind::Hook;
    h.pos[0] = -10; h.pos[1] = 0; h.pos[2] = 0;
    h.end[0] = 10; h.end[1] = 0; h.end[2] = 0;
    h.holeDia = 16; h.bossDia = 26; h.arcDeg = 200;
    h.axis[0] = 0; h.axis[1] = 0; h.axis[2] = 1;
    h.contactDir[0] = 0; h.contactDir[1] = -1; h.contactDir[2] = 1;
    h.contactDeg = 90;
    s.features.push_back(h);
    Feature b;
    b.name = "load block";
    b.kind = FeatureKind::Block;
    b.pos[0] = 0; b.pos[1] = 25; b.pos[2] = 0;
    b.sizeA = 10; b.sizeB = 10; b.height = 6; b.keepClear = false;
    s.features.push_back(b);
    FeatureLoad sup;
    sup.kind = FeatureLoad::Support; sup.feature = 0; sup.loadCase = 0;
    s.loads.push_back(sup);
    FeatureLoad f;
    f.kind = FeatureLoad::Force; f.feature = 1; f.loadCase = 0; f.force[2] = -100;
    s.loads.push_back(f);
    return s;
}
} // namespace

int main() {
    const GenerateSetup s = hookSetup();
    const GenerateModel m = buildGenerated(s);
    const Grid& g = m.problem.grid;
    const double ri = 8, ro = 13, h = g.h;

    // 1. the arc
    size_t nHook = 0, nPos = 0, nNeg = 0, bad = 0;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                if (m.featureOf[e] != 0) continue;
                const double y = g.origin[1] + (j + 0.5) * h, z = g.origin[2] + (k + 0.5) * h;
                const double r = std::sqrt(y * y + z * z), ang = std::acos(std::clamp(z / r, -1.0, 1.0)) * 180 / kPi;
                ++nHook;
                (y > 0 ? nPos : nNeg) += 1;
                if (r < ri - 1e-6 || r > ro + 1e-6 || ang > 100 + 1e-6) ++bad;
            }
    std::printf("1. hook voxels %zu (y > 0: %zu, y < 0: %zu), outside the arc: %zu\n", nHook, nPos, nNeg, bad);
    tt::checkTrue(nHook > 0 && bad == 0, "1. every hook voxel lies in the arc");
    tt::checkRel(nHook * h * h * h, 200.0 / 360.0 * kPi * (ro * ro - ri * ri) * 20, 0.03, "1. hook volume");
    tt::checkRel(double(nPos), double(nNeg), 0.02, "1. both sides alike");

    // 2. bar and opening stay empty
    size_t inBar = 0, inChannel = 0, channelCells = 0;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                const double y = g.origin[1] + (j + 0.5) * h, z = g.origin[2] + (k + 0.5) * h;
                const bool material = m.problem.cls[e] != Outside;
                if (std::sqrt(y * y + z * z) < ri - 1e-6) inBar += material;
                if (z < 0 && z > -(ro + ri) + 1e-6 && std::abs(y) < ri - 1e-6) { ++channelCells; inChannel += material; }
            }
    std::printf("2. material-capable voxels in the bar %zu, in the opening %zu (of %zu)\n", inBar, inChannel, channelCells);
    tt::checkTrue(inBar == 0, "2. the bar stays free");
    tt::checkTrue(channelCells > 0 && inChannel == 0, "2. the opening stays free: the hook cannot close into a ring");

    // 3. bearing zone
    const LoadCase& lc = m.problem.cases[0];
    size_t nFixed = 0, outside = 0, nearCentre = 0, nearEdge = 0;
    const double cy = -1 / std::sqrt(2.0), cz = 1 / std::sqrt(2.0);
    for (size_t n = 0; n < lc.fixed.size(); ++n) {
        if (!lc.fixed[n]) continue;
        const size_t sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
        const size_t nj = (n / sx) % sy, nk = n / (sx * sy);
        const double y = g.origin[1] + double(nj) * h, z = g.origin[2] + double(nk) * h;
        const double r = std::sqrt(y * y + z * z);
        const double ang = std::acos(std::clamp((y * cy + z * cz) / r, -1.0, 1.0)) * 180 / kPi;
        ++nFixed;
        if (r > ri + 0.75 * h + 1e-9 || ang > 45 + 1e-6) ++outside;
        nearCentre += ang < 10;
        nearEdge += ang > 35;
    }
    std::printf("3. fixed nodes %zu, outside the bearing zone %zu, within 10 deg of its centre %zu, beyond 35 deg %zu\n", nFixed, outside, nearCentre, nearEdge);
    tt::checkTrue(nFixed > 0 && outside == 0, "3. support only on the bearing zone");
    tt::checkTrue(nearCentre > 0 && nearEdge > 0, "3. the zone is covered across its width");

    // 4. save / load
    const std::string path = (std::filesystem::temp_directory_path() / "test_hook.generate.json").string();
    saveGenerate(path, s);
    const GenerateSetup r = loadGenerate(path);
    std::filesystem::remove(path);
    const Feature& a = s.features[0];
    const Feature& b = r.features[0];
    tt::checkTrue(b.kind == FeatureKind::Hook && b.arcDeg == a.arcDeg && b.contactDeg == a.contactDeg && b.contactDir[1] == a.contactDir[1] &&
                      b.contactDir[2] == a.contactDir[2] && b.holeDia == a.holeDia && b.end[0] == a.end[0],
                  "4. hook fields saved and loaded");

    // 5. setup check
    auto hasArcError = [](const std::vector<Issue>& v) {
        for (const Issue& i : v) if (i.level == Issue::Error && i.title.find("arc must wrap") != std::string::npos) return true;
        return false;
    };
    GenerateSetup closed = s;
    closed.features[0].arcDeg = 360;
    tt::checkTrue(hasArcError(checkGenerate(closed)), "5. a 360 degree arc is an error");
    tt::checkTrue(!hasArcError(checkGenerate(s)), "5. 200 degrees is fine");
    // 6. volume fraction of the free space (THEORY 17.29)
    {
        GenerateSetup fs = s;
        fs.settings.volfrac = 0.10;
        fs.volfracOfFreeSpace = true;
        const double share = featuresShare(m.problem);
        const double env = effectiveSettings(fs, m).volfrac;
        std::printf("6. features %.4f of the envelope; 10 %% of the free space = %.6f of the envelope\n", share, env);
        tt::checkRel(env, share + 0.10 * (1 - share), 1e-12, "6. free-space fraction converted for the optimizer");
        tt::checkRel(freeSpaceFraction(env, share), 0.10, 1e-12, "6. and back");
        GenerateSetup old = fs;
        old.volfracOfFreeSpace = false;
        tt::checkRel(effectiveSettings(old, m).volfrac, 0.10, 1e-15, "6. whole-envelope fraction unchanged");
        const std::string vp = (std::filesystem::temp_directory_path() / "test_hook_vf.generate.json").string();
        saveGenerate(vp, fs);
        const bool back = loadGenerate(vp).volfracOfFreeSpace;
        saveGenerate(vp, old);
        const bool backOld = loadGenerate(vp).volfracOfFreeSpace;
        std::filesystem::remove(vp);
        tt::checkTrue(back && !backOld, "6. saved and loaded (free_space / envelope)");
    }
    // 7. failure summary
    {
        FailurePrediction f;
        f.breakSF = 7.48; f.breakMode = 2; f.breakAt = {0, -5, 95}; f.breakNear = "Top bar hook"; f.breakCase = "10 kg"; f.breakLoadN = 98.07;
        f.buckleChecked = true; f.buckleSF = 2.09; f.buckleAt = {15, 8.2, 0}; f.buckleNear = "Bottom bar saddle"; f.buckleCase = "10 kg"; f.buckleLoadN = 98.07;
        const std::string t = describeFailure(f);
        std::printf("%s", t.c_str());
        auto has = [&](const std::string& txt, const char* w) { return txt.find(w) != std::string::npos; };
        tt::checkTrue(has(t, "EXPECTED LIMIT: about 2.09 x") && has(t, "BUCKLES first") && has(t, "20.9 kg") && has(t, "'Bottom bar saddle'") && has(t, "7.48 x"),
                      "7. buckling first: limit, mode, kg, where, the other limit");
        f.breakSF = 1.5;
        const std::string t2 = describeFailure(f);
        std::printf("%s", t2.c_str());
        tt::checkTrue(has(t2, "EXPECTED LIMIT: about 1.50 x") && has(t2, "BREAKS first (layer bond sheared)") && has(t2, "'Top bar hook'") && has(t2, "2.09 x"),
                      "7. breaking first: limit, mode, where, buckling second");
    }
    return tt::finish("test_hook");
}
