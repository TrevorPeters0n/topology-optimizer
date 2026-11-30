// Export surface quality (docs/progress/improvements.md #4). CPU only.
// A boss (hole mount on Z, boss 12 mm) and a shallow generated plate through it (4 mm thick,
// normal (0.05, 0.08, 1): ~5 degrees, oblique to the grid), given as a synthetic filtered density
// (the binary plate under the conic filter, R = 2 mm, 1 mm voxels), exported with the default
// detail (2) and 10 smoothing passes. Measured:
//   T1  RMS height of the plate faces about their mean [mm]   (away from the boss and envelope)
//   T2  RMS angle of the plate's triangle normals to the plate normal [deg]
//   S   95th percentile of the umbrella Laplacian / mean edge length at the seam (vertices within
//       1.5 mm outside the boss surface and within 1.5 mm of a plate face)
// B. An oblique rod (3 mm diameter, direction (1, 0.3, 0.1)) beside the boss: enclosed volume.
// Baseline (before the change, 2026-11-29): A: T1 0.2167 mm, T2 10.08 deg, S 0.602, volume
// 14924.2 mm^3; B: volume 1122.6 mm^3. Most of T2 is the design's own staircase (a 5 degree plate
// steps one voxel every ~10.6 voxels; the filter leaves a ripple of ~0.2 voxel), which Taubin
// smoothing keeps by design (its pass band). Criteria, fixed from the baseline before the change:
//   A: T2 <= 0.35 x baseline; S <= 0.6 x baseline; T1 not above the baseline; enclosed volume
//      within 1 % of the baseline; watertight.
//   B: enclosed volume within 3 % of the baseline (members do not shrink); watertight.
#include "check.h"
#include "core/generate.h"
#include "core/mesh.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <vector>

using namespace topopt;

struct Metrics { double t1 = 0, t2 = 0, s = 0, volume = 0; size_t open = 0, tris = 0; };

static Metrics measure(const TriMesh& m, const double n[3]) {
    Metrics r;
    r.open = m.countOpenEdges();
    r.tris = m.numTris();
    r.volume = m.signedVolume();
    const size_t nv = m.verts.size();
    std::vector<std::set<uint32_t>> nb(nv);
    for (const auto& t : m.tris)
        for (int a = 0; a < 3; ++a) { nb[t[a]].insert(t[(a + 1) % 3]); nb[t[a]].insert(t[(a + 2) % 3]); }
    auto dotn = [&](const std::array<double, 3>& v) { return n[0] * v[0] + n[1] * v[1] + n[2] * v[2]; };
    auto rad = [&](const std::array<double, 3>& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1]); };
    std::vector<uint8_t> plate(nv, 0);
    double sum[2] = {0, 0};
    size_t cnt[2] = {0, 0};
    for (size_t v = 0; v < nv; ++v) {
        const auto& p = m.verts[v];
        const double h = dotn(p);
        if (std::abs(std::abs(h) - 2.0) < 0.75 && rad(p) > 10 && std::abs(p[0]) < 26 && std::abs(p[1]) < 26) {
            plate[v] = 1;
            sum[h > 0] += h; ++cnt[h > 0];
        }
    }
    double ss = 0;
    size_t nn = 0;
    for (size_t v = 0; v < nv; ++v)
        if (plate[v]) { const double h = dotn(m.verts[v]); const double d = h - sum[h > 0] / double(cnt[h > 0]); ss += d * d; ++nn; }
    r.t1 = std::sqrt(ss / double(std::max<size_t>(nn, 1)));
    double sa = 0;
    size_t na = 0;
    for (const auto& t : m.tris) {
        if (!plate[t[0]] || !plate[t[1]] || !plate[t[2]]) continue;
        const auto &a = m.verts[t[0]], &b = m.verts[t[1]], &c = m.verts[t[2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        double f[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        const double l = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
        if (!(l > 0)) continue;
        const double cosang = std::min(1.0, std::abs(f[0] * n[0] + f[1] * n[1] + f[2] * n[2]) / l);
        const double ang = std::acos(cosang) * 180.0 / 3.141592653589793;
        sa += ang * ang; ++na;
    }
    r.t2 = std::sqrt(sa / double(std::max<size_t>(na, 1)));
    std::vector<double> lap;
    for (size_t v = 0; v < nv; ++v) {
        const auto& p = m.verts[v];
        const double rr = rad(p), h = std::abs(dotn(p));
        if (rr < 6.0 || rr > 7.5 || std::abs(h - 2.0) > 1.5 || nb[v].empty()) continue;
        double c[3] = {0, 0, 0}, el = 0;
        for (uint32_t q : nb[v]) {
            const auto& o = m.verts[q];
            for (int a = 0; a < 3; ++a) c[a] += o[a];
            el += std::sqrt((o[0] - p[0]) * (o[0] - p[0]) + (o[1] - p[1]) * (o[1] - p[1]) + (o[2] - p[2]) * (o[2] - p[2]));
        }
        const double k = double(nb[v].size());
        const double L[3] = {c[0] / k - p[0], c[1] / k - p[1], c[2] / k - p[2]};
        lap.push_back(std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]) / (el / k));
    }
    if (!lap.empty()) {
        std::sort(lap.begin(), lap.end());
        r.s = lap[size_t(0.95 * double(lap.size() - 1))];
    }
    return r;
}

int main() {
    GenerateSetup s;
    Feature f;
    f.name = "Boss";
    f.kind = FeatureKind::HoleMount;
    f.holeDia = 5; f.bossDia = 12; f.height = 10;
    f.keepClear = false;
    s.features = {f};
    const double mg[6] = {24, 24, 24, 24, 3, 3};
    for (int a = 0; a < 6; ++a) s.margin[a] = mg[a];
    s.voxelSize = 1.0;
    FeatureLoad sup;
    sup.kind = FeatureLoad::Support;
    sup.feature = 0;
    s.loads = {sup};
    const GenerateModel model = buildGenerated(s);
    const Grid& g = model.problem.grid;

    auto filteredOf = [&](auto&& inside) {
        std::vector<double> bin(g.numElems());
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            const double p[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
            bin[g.elem(i, j, k)] = inside(p) ? 1.0 : 0.0;
        }
        const double Rv = 2.0 / g.h;
        const int rv = int(std::ceil(Rv));
        std::vector<float> out(g.numElems());
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            double sw = 0, sv = 0;
            for (int dz = -rv; dz <= rv; ++dz) for (int dy = -rv; dy <= rv; ++dy) for (int dx = -rv; dx <= rv; ++dx) {
                const int a = i + dx, bb = j + dy, c = k + dz;
                if (a < 0 || bb < 0 || c < 0 || a >= g.nx || bb >= g.ny || c >= g.nz) continue;
                const double w = Rv - std::sqrt(double(dx * dx + dy * dy + dz * dz));
                if (w <= 0) continue;
                sw += w; sv += w * bin[g.elem(a, bb, c)];
            }
            out[g.elem(i, j, k)] = float(sv / sw);
        }
        return out;
    };
    double n[3] = {0.05, 0.08, 1.0};
    const double nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (double& c : n) c /= nl;
    std::printf("A. shallow plate through the boss\n");
    const std::vector<float> field = filteredOf([&](const double* p) { return std::abs(n[0] * p[0] + n[1] * p[1] + n[2] * p[2]) <= 2.0; });
    std::printf("grid %d x %d x %d, h = %.3g mm\n", g.nx, g.ny, g.nz, g.h);
    const TriMesh m = generatedSurface(s, g, field, 0.5f, 2, 10);
    const Metrics r = measure(m, n);
    std::printf("  %zu triangles, %zu open edges, volume %.1f mm^3\n", r.tris, r.open, r.volume);
    std::printf("  T1 plate height RMS %.4f mm, T2 plate normal RMS %.3f deg, S seam roughness (p95) %.4f\n", r.t1, r.t2, r.s);
    // Baseline of the trilinear field with the hard union, measured before the change.
    const double baseT1 = 0.2167, baseT2 = 10.077, baseS = 0.6015, baseVol = 14924.2;
    if (baseT2 > 0) {
        tt::checkBelow(r.t2, 0.35 * baseT2, "A: T2 plate normal RMS <= 0.35 x baseline");
        tt::checkBelow(r.s, 0.6 * baseS, "A: S seam roughness <= 0.6 x baseline");
        tt::checkBelow(r.t1, baseT1 * 1.0 + 1e-12, "A: T1 plate height RMS not above the baseline");
        tt::checkRel(r.volume, baseVol, 0.01, "A: enclosed volume within 1 % of the baseline");
    }
    tt::checkTrue(r.open == 0, "A: watertight");

    std::printf("B. oblique rod, 3 mm diameter, beside the boss\n");
    {
        const double c0[3] = {0, 14, 0.5};
        double dir[3] = {1.0, 0.3, 0.1};
        const double dl = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
        for (double& c : dir) c /= dl;
        const std::vector<float> rod = filteredOf([&](const double* p) {
            const double d[3] = {p[0] - c0[0], p[1] - c0[1], p[2] - c0[2]};
            const double t = d[0] * dir[0] + d[1] * dir[1] + d[2] * dir[2];
            const double q[3] = {d[0] - t * dir[0], d[1] - t * dir[1], d[2] - t * dir[2]};
            return std::abs(t) < 22 && q[0] * q[0] + q[1] * q[1] + q[2] * q[2] <= 1.5 * 1.5;
        });
        const TriMesh mr = generatedSurface(s, g, rod, 0.5f, 2, 10);
        const double vol = mr.signedVolume();
        std::printf("  %zu triangles, %zu open edges, volume %.1f mm^3\n", mr.numTris(), mr.countOpenEdges(), vol);
        const double baseRodVol = 1122.6;
        if (baseRodVol > 0) tt::checkRel(vol, baseRodVol, 0.03, "B: enclosed volume within 3 % of the baseline (members do not shrink)");
        tt::checkTrue(mr.countOpenEdges() == 0, "B: watertight");
    }
    return tt::finish("test_export_quality");
}
