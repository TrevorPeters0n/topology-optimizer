// Layer-aware strength of the final part (improvements.md #10, THEORY 12.7).
// Tolerances fixed before the first run.
//  1. Stress tensor: on a bar in tension, compression and bending (60 x 10 x 10 voxels of 1 mm,
//     PLA-like), the von Mises stress recomputed from the stored tensor equals the GPU's per voxel
//     (largest relative difference <= 1e-4, float storage).
//  2. Uniaxial bar, analytic: rollers on one end, a uniform traction of 10 MPa on the other with
//     consistent nodal loads, so the stress is exactly uniform. Material: 50 MPa along the layers,
//     25 MPa across, shear 25 / sqrt(3). Equivalent stress (yield x failure index) at the surface
//     away from supports and loads, per layer orientation, within 0.5 %:
//       pull: layers normal to X 20 (pulled apart), to Z 10 (in the layers), to X+Z 20 (shear),
//             to X+Y+Z 17.638, to Y+Z 10;
//       push: X 10 (pressure does not open layers), Z 10, X+Z 17.321 (shear), X+Y+Z 16.330.
//     Governing mode as given; safety factor for layers normal to X 50 / 20 = 2.5, from 'pull'.
//     The isotropic peak (surfaceStressAway) is 10.
//  3. Consistency: with the across-layer strengths set very high (1e9 MPa), every orientation's
//     peak equals the isotropic von Mises peak away from supports and loads (rel. 1e-5), also
//     for the bending case (non-uniform stress). An isotropic material gives no layer table.
//  4. Orientation suggestion (no GPU): strength factors 1.5 / 2.5 / 3.0 in support order and
//     required 2 -> the second; required 4 -> the third (strongest); no strength values -> the
//     first. buildOrientationIndex finds +Z for overhangDir 4 and nothing for -1.
//  5. Any angle (THEORY 17.27), the bar of part 2. Strongest: layers containing the bar's axis
//     (|up . X| < 0.1), safety factor 50 / 10 = 5 within 1 %. Easiest (required 2): lying on a
//     60 x 10 face, no overhang, plate contact >= 599 mm^2, up perpendicular to X (1e-6), safety
//     factor 5 within 1 %. Required 6 (reached by none): easiest = strongest. Isotropic material:
//     easiest has the part's safety factor (5, 1 %). More than 1650 candidates.
//  6. Print-ready copies: orientForPrint takes up = (1, 2, 3)/|..| to +Z (1e-12), lowest z = 0,
//     volume and height (= scoreBuildOrientation's) unchanged (1e-9); up = -Z turns the part over.
//     writePrintFiles writes the easiest STL (its header starts "topopt print-ready", lowest z 0
//     when read back, 1e-5) and the notes.
//  7. Buckling caps the choice (THEORY 17.30): with a buckling factor 1 (below every strength) and
//     required 2, no orientation reaches 2, so easiest is the least support holding 1: no overhang
//     (1e-9). With buckling 3 and required 6: easiest has strength >= 3 and no overhang; strongest is
//     unchanged (strength 5, 1 %).
#include "check.h"
#include "core/orientation.h"
#include "gpu/analysis.h"
#include "core/print_export.h"
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace topopt;

namespace {

const int L = 60, W = 10;  // bar voxels; grid has one empty voxel around it

TriMesh boxMesh(const double lo[3], const double hi[3]) {
    TriMesh m;
    for (int c = 0; c < 8; ++c) m.verts.push_back({(c & 1) ? hi[0] : lo[0], (c & 2) ? hi[1] : lo[1], (c & 4) ? hi[2] : lo[2]});
    // Outward, counter-clockwise faces of the cube with corners indexed by bits (x, y, z).
    const uint32_t q[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    for (const auto& f : q) { m.tris.push_back({f[0], f[1], f[2]}); m.tris.push_back({f[0], f[2], f[3]}); }
    return m;
}

Problem bar(const Material& mat) {
    Problem p;
    p.grid.nx = L + 2; p.grid.ny = W + 2; p.grid.nz = W + 2; p.grid.h = 1.0;
    p.material = mat;
    const Grid& g = p.grid;
    p.cls.assign(g.numElems(), Outside);
    for (int k = 1; k <= W; ++k) for (int j = 1; j <= W; ++j) for (int i = 1; i <= L; ++i) p.cls[g.elem(i, j, k)] = Solid;
    std::vector<uint8_t> fixed(g.numNodes(), 0);
    for (int k = 1; k <= W + 1; ++k) for (int j = 1; j <= W + 1; ++j) fixed[g.node(1, j, k)] = FixX;
    fixed[g.node(1, 1, 1)] = FixAll;
    fixed[g.node(1, W + 1, 1)] = FixX | FixZ;
    fixed[g.node(1, 1, W + 1)] = FixX | FixY;
    // Consistent nodal loads of a uniform traction: each face square gives a quarter to each corner.
    auto endLoad = [&](int dof, double t) {
        std::vector<std::pair<uint32_t, double>> ld;
        for (int k = 1; k <= W + 1; ++k)
            for (int j = 1; j <= W + 1; ++j) {
                const double wj = (j == 1 || j == W + 1) ? 0.5 : 1.0, wk = (k == 1 || k == W + 1) ? 0.5 : 1.0;
                ld.emplace_back(uint32_t(3 * g.node(L + 1, j, k) + dof), t * wj * wk);
            }
        return ld;
    };
    LoadCase pull; pull.name = "pull"; pull.fixed = fixed; pull.load = endLoad(0, 10.0);
    LoadCase push; push.name = "push"; push.fixed = fixed; push.load = endLoad(0, -10.0);
    LoadCase bend; bend.name = "bend"; bend.fixed = fixed; bend.load = endLoad(2, -0.2);
    p.cases = {pull, push, bend};
    return p;
}

gpu::VerifyReport verifyBar(const Problem& p, const TriMesh& mesh) {
    OptSettings s;
    s.rmin = 0;
    s.solverRtol = 1e-8;
    std::vector<float> rho(p.grid.numElems(), 0.0f);
    for (size_t e = 0; e < rho.size(); ++e) rho[e] = p.cls[e] == Outside ? 0.0f : 1.0f;
    const gpu::Analysis a = gpu::analyzeDensity(p, s, rho, 1.0);
    return gpu::verifyExport(p, s, mesh, a);
}

const gpu::LayerStrength& axis(const std::vector<gpu::LayerStrength>& ls, double x, double y, double z) {
    const double d[3] = {x, y, z};
    const gpu::LayerStrength* l = gpu::layerStrengthFor(ls, d);
    if (!l) { std::printf("no entry for (%g, %g, %g)\n", x, y, z); std::exit(2); }
    return *l;
}

} // namespace

int main() {
    const Material layered{"PLA (FDM, layer-aware)", 3500.0, 0.36, 50.0, 1.24, 25.0, 0.0};
    const double lo[3] = {1, 1, 1}, hi[3] = {L + 1.0, W + 1.0, W + 1.0};
    const TriMesh mesh = boxMesh(lo, hi);
    std::printf("bar mesh: %zu triangles, volume %.1f mm^3, %zu open edges\n", mesh.tris.size(), mesh.signedVolume(), mesh.countOpenEdges());

    const Problem p = bar(layered);
    const gpu::VerifyReport v = verifyBar(p, mesh);
    const gpu::Analysis& fa = v.meshAnalysis;

    std::printf("1. Stored stress tensor vs the GPU von Mises\n");
    {
        double worst = 0;
        for (size_t c = 0; c < p.cases.size(); ++c)
            for (size_t q = 0; q < fa.stressElems.size(); ++q) {
                const float* s = &fa.stress6[c][6 * q];
                const double vm = std::sqrt(0.5 * ((s[0] - s[1]) * (s[0] - s[1]) + (s[1] - s[2]) * (s[1] - s[2]) + (s[2] - s[0]) * (s[2] - s[0])) +
                                            3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
                const double ref = fa.vonMises[c][fa.stressElems[q]];
                if (ref > 1e-3) worst = std::max(worst, std::abs(vm - ref) / ref);
            }
        std::printf("  %zu voxels, 3 load cases\n", fa.stressElems.size());
        tt::checkBelow(worst, 1e-4, "largest relative difference");
    }

    std::printf("2. Uniaxial bar, 10 MPa, per layer orientation\n");
    {
        tt::checkTrue(v.layer.size() == 13, "13 layer orientations");
        tt::checkRel(v.surfaceStressAway[0], 10.0, 5e-3, "isotropic peak, pull");
        struct Row { double d[3]; int c; double eq; int mode; const char* what; };
        const Row rows[] = {
            {{1, 0, 0}, 0, 20.0, 1, "pull, layers normal to X (pulled apart)"},
            {{0, 0, 1}, 0, 10.0, 0, "pull, layers normal to Z (in the layers)"},
            {{1, 0, 1}, 0, 20.0, 2, "pull, layers normal to X+Z (bond sheared)"},
            {{1, 1, 1}, 0, 17.638, 2, "pull, layers normal to X+Y+Z (bond sheared)"},
            {{0, 1, 1}, 0, 10.0, 0, "pull, layers normal to Y+Z (in the layers)"},
            {{1, 0, 0}, 1, 10.0, 0, "push, layers normal to X (pressure, in the layers)"},
            {{0, 0, 1}, 1, 10.0, 0, "push, layers normal to Z"},
            {{1, 0, 1}, 1, 17.321, 2, "push, layers normal to X+Z (bond sheared)"},
            {{1, 1, 1}, 1, 16.330, 2, "push, layers normal to X+Y+Z (bond sheared)"},
        };
        for (const Row& r : rows) {
            const gpu::LayerStrength& l = axis(v.layer, r.d[0], r.d[1], r.d[2]);
            tt::checkRel(l.peak[r.c], r.eq, 5e-3, r.what);
            char m[160]; std::snprintf(m, sizeof m, "  governed by mode %d (expected %d)", l.mode[r.c], r.mode);
            tt::checkTrue(l.mode[r.c] == r.mode, m);
        }
        // Safety factor over all cases for layers normal to X: from 'pull' (bending is far lower).
        const gpu::LayerStrength& lx = axis(v.layer, 1, 0, 0);
        std::printf("  layers normal to X: bend case peak %.4g MPa\n", lx.peak[2]);
        tt::checkRel(lx.minSafetyFactor, 2.5, 5e-3, "safety factor, layers normal to X");
        tt::checkTrue(lx.governingCase == 0, "governed by 'pull'");
    }

    std::printf("3. Consistency with the isotropic check\n");
    {
        Problem pi = p;
        pi.material.yieldZ = 1e9; pi.material.shearZ = 1e9;
        const std::vector<uint8_t> mask = gpu::supportLoadMask(p, 1);
        const std::vector<gpu::LayerStrength> ls = gpu::layerStrength(pi, mesh, fa, mask);
        double worst = 0;
        for (const auto& l : ls)
            for (size_t c = 0; c < p.cases.size(); ++c) worst = std::max(worst, std::abs(l.peak[c] - v.surfaceStressAway[c]) / v.surfaceStressAway[c]);
        std::printf("  isotropic peaks: pull %.5g, push %.5g, bend %.5g MPa\n", v.surfaceStressAway[0], v.surfaceStressAway[1], v.surfaceStressAway[2]);
        tt::checkBelow(worst, 1e-5, "largest relative difference over 13 orientations and 3 cases");
        Material iso = layered; iso.yieldZ = 0;
        const gpu::VerifyReport vi = verifyBar(bar(iso), mesh);
        tt::checkTrue(vi.layer.empty(), "isotropic material: no layer table");
        tt::checkRel(vi.surfaceStressAway[2], v.surfaceStressAway[2], 1e-6, "isotropic bending peak unchanged");
    }

    std::printf("4. Orientation suggestion\n");
    {
        std::vector<BuildOrientation> r(3);
        r[0].strengthSF = 1.5; r[1].strengthSF = 2.5; r[2].strengthSF = 3.0;
        tt::checkTrue(suggestBuildOrientation(r, 2.0) == 1, "required 2: the first with least support reaching it");
        tt::checkTrue(suggestBuildOrientation(r, 4.0) == 2, "required 4: none reaches it, the strongest");
        for (auto& o : r) o.strengthSF = 0;
        tt::checkTrue(suggestBuildOrientation(r, 2.0) == 0, "no strength values: least support");
        const std::vector<BuildOrientation> all = rankBuildOrientations(mesh);
        const size_t iz = buildOrientationIndex(all, 4);
        tt::checkTrue(iz < all.size() && all[iz].name == "+Z", "overhangDir 4 is +Z");
        tt::checkTrue(buildOrientationIndex(all, -1) == all.size(), "overhangDir -1: none");
    }
    std::printf("5. Any-angle print orientation\n");
    {
        const gpu::PrintChoice& pc = v.print;
        const BuildOrientation& st = pc.strongest;
        const BuildOrientation& ea = pc.easiest;
        std::printf("  %zu candidates, %zu exact, %.2f s\n", pc.candidates, pc.exact, pc.seconds);
        std::printf("  strongest: up %s, SF %.4f, support %.1f %%\n", st.name.c_str(), st.strengthSF, 100 * st.overhangShare);
        std::printf("  easiest:   up %s, SF %.4f, support %.1f %%, plate %.1f mm^2\n", ea.name.c_str(), ea.strengthSF, 100 * ea.overhangShare, ea.plateArea);
        tt::checkTrue(pc.candidates > 1650, "more than 1650 candidate directions");
        tt::checkRel(st.strengthSF, 5.0, 0.01, "strongest: safety factor 50 / 10");
        tt::checkBelow(std::abs(st.dir[0]), 0.1, "strongest: layers contain the bar's axis (|up . X|)");
        tt::checkBelow(ea.overhangShare, 1e-9, "easiest: no overhang");
        tt::checkTrue(ea.plateArea >= 599, "easiest: lies on a 60 x 10 face");
        tt::checkBelow(std::abs(ea.dir[0]), 1e-6, "easiest: up perpendicular to the bar");
        tt::checkRel(ea.strengthSF, 5.0, 0.01, "easiest: safety factor");
        const std::vector<uint8_t> mask = gpu::supportLoadMask(p, 1);
        const gpu::PrintChoice hard = gpu::choosePrintOrientations(p, mesh, fa, mask, 6.0, v.surfaceMinSafetyFactorAway);
        tt::checkRel(hard.easiest.strengthSF, hard.strongest.strengthSF, 1e-12, "required 6 (none reaches it): easiest = strongest");
        Material iso = layered; iso.yieldZ = 0;
        const gpu::VerifyReport vi = verifyBar(bar(iso), mesh);
        tt::checkRel(vi.print.easiest.strengthSF, 5.0, 0.01, "isotropic: the part's safety factor");
        tt::checkBelow(vi.print.easiest.overhangShare, 1e-9, "isotropic: easiest has no overhang");
    }

    std::printf("6. Print-ready copies\n");
    {
        const double n = std::sqrt(14.0), d[3] = {1 / n, 2 / n, 3 / n};
        double R[9];
        const TriMesh pm = orientForPrint(mesh, d, R);
        double rd[3];
        for (int i = 0; i < 3; ++i) rd[i] = R[3 * i] * d[0] + R[3 * i + 1] * d[1] + R[3 * i + 2] * d[2];
        tt::checkBelow(std::abs(rd[0]) + std::abs(rd[1]) + std::abs(rd[2] - 1), 1e-12, "R takes up to +Z");
        double zlo = 1e300, zhi = -1e300;
        for (const auto& q : pm.verts) { zlo = std::min(zlo, q[2]); zhi = std::max(zhi, q[2]); }
        tt::checkBelow(std::abs(zlo), 1e-9, "lowest point on the plate (z = 0)");
        tt::checkRel(pm.signedVolume(), mesh.signedVolume(), 1e-9, "volume unchanged");
        tt::checkRel(zhi, scoreBuildOrientation(mesh, d).height, 1e-9, "height as scored");
        const double down[3] = {0, 0, -1};
        const TriMesh flip = orientForPrint(mesh, down, R);
        tt::checkTrue(R[8] < -0.999999 && flip.signedVolume() > 0, "up = -Z: turned over, still outward");
        const std::string dir = (std::filesystem::temp_directory_path() / "topopt_print_test").string();
        std::filesystem::create_directories(dir);
        const PrintExport pe = writePrintFiles(dir + "/bar.stl", mesh, v.print.easiest, &v.print.strongest, {"pull", "push", "bend"}, 2.0);
        bool exist = !pe.files.empty();
        for (const auto& f : pe.files) exist = exist && std::filesystem::exists(f);
        tt::checkTrue(exist && pe.files[0].find("_print_easiest.stl") != std::string::npos, "print files written");
        char hdr[19] = {0};
        std::ifstream(pe.files[0], std::ios::binary).read(hdr, 18);
        tt::checkTrue(std::string(hdr) == "topopt print-ready", "STL header names the orientation");
        const TriMesh back = loadSTL(pe.files[0]);
        double blo = 1e300;
        for (const auto& q : back.verts) blo = std::min(blo, q[2]);
        tt::checkBelow(std::abs(blo), 1e-5, "read back: lowest z = 0");
        std::filesystem::remove_all(dir);
    }
    std::printf("7. Buckling caps the orientation choice\n");
    {
        const std::vector<uint8_t> mask = gpu::supportLoadMask(p, 1);
        const gpu::PrintChoice c1 = gpu::choosePrintOrientations(p, mesh, fa, mask, 2.0, v.surfaceMinSafetyFactorAway, 1.0);
        std::printf("  buckling 1: easiest up %s, support %.2f %%, strength %.3f\n", c1.easiest.name.c_str(), 100 * c1.easiest.overhangShare, c1.easiest.strengthSF);
        tt::checkBelow(c1.easiest.overhangShare, 1e-9, "buckling 1: easiest has no overhang");
        tt::checkTrue(c1.easiest.strengthSF >= 1.0, "buckling 1: its strength is not below the buckling factor");
        const gpu::PrintChoice c3 = gpu::choosePrintOrientations(p, mesh, fa, mask, 6.0, v.surfaceMinSafetyFactorAway, 3.0);
        std::printf("  buckling 3, required 6: easiest up %s, support %.2f %%, strength %.3f; strongest %.3f\n", c3.easiest.name.c_str(),
                    100 * c3.easiest.overhangShare, c3.easiest.strengthSF, c3.strongest.strengthSF);
        tt::checkTrue(c3.easiest.strengthSF >= 3.0, "buckling 3: easiest holds 3");
        tt::checkBelow(c3.easiest.overhangShare, 1e-9, "buckling 3: easiest has no overhang");
        tt::checkRel(c3.strongest.strengthSF, 5.0, 0.01, "buckling 3: strongest by strength unchanged");
    }
    return tt::finish("test_layer_strength");
}
