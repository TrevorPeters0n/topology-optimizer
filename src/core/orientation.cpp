#include "orientation.h"
#include "parallel.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>

namespace topopt {

BuildOrientation scoreBuildOrientation(const TriMesh& m, const double dir[3], double overhangDeg, double plateTol) {
    BuildOrientation o;
    const double len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    for (int a = 0; a < 3; ++a) o.dir[a] = dir[a] / len;
    const double* d = o.dir;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (const auto& v : m.verts) {
        const double h = v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
        lo = std::min(lo, h); hi = std::max(hi, h);
    }
    o.height = hi - lo;
    const double c = std::cos(overhangDeg * 3.14159265358979323846 / 180.0);
    double total = 0;
    for (const auto& t : m.tris) {
        const auto& p = m.verts[t[0]];
        const auto& q = m.verts[t[1]];
        const auto& r = m.verts[t[2]];
        const double e1[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]}, e2[3] = {r[0] - p[0], r[1] - p[1], r[2] - p[2]};
        const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(nl > 0)) continue;
        const double area = 0.5 * nl;
        total += area;
        const double nd = (n[0] * d[0] + n[1] * d[1] + n[2] * d[2]) / nl;
        const double h = ((p[0] + q[0] + r[0]) * d[0] + (p[1] + q[1] + r[1]) * d[1] + (p[2] + q[2] + r[2]) * d[2]) / 3.0 - lo;
        const bool onPlate = h < plateTol;
        if (onPlate && nd < -0.9) o.plateArea += area;
        if (nd < -c && !onPlate) {
            o.overhangArea += area;
            o.supportVolume += area * (-nd) * h;
        }
    }
    o.overhangShare = total > 0 ? o.overhangArea / total : 0.0;
    o.name = directionName(o.dir);
    return o;
}

std::string directionName(const double dir[3]) {
    // A cube direction: every component 0 or +-1/sqrt(k) for the same k.
    int nz = 0;
    for (int a = 0; a < 3; ++a) nz += std::abs(dir[a]) > 1e-9;
    bool cube = nz > 0;
    for (int a = 0; a < 3 && cube; ++a)
        if (std::abs(dir[a]) > 1e-9) cube = std::abs(std::abs(dir[a]) - 1.0 / std::sqrt(double(nz))) < 1e-6;
    if (cube) {
        static const char* ax = "XYZ";
        std::string n;
        for (int a = 0; a < 3; ++a)
            if (std::abs(dir[a]) > 1e-9) { n += dir[a] > 0 ? '+' : '-'; n += ax[a]; }
        return n;
    }
    char buf[64];
    std::snprintf(buf, sizeof buf, "(%.2f, %.2f, %.2f)", dir[0] + 0.0, dir[1] + 0.0, dir[2] + 0.0);
    return buf;
}

std::vector<std::array<double, 3>> printCandidateDirections(const TriMesh& m, double stepDeg, double minFaceArea) {
    std::vector<std::array<double, 3>> dirs;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                if (i == 0 && j == 0 && k == 0) continue;
                const double l = std::sqrt(double(i * i + j * j + k * k));
                dirs.push_back({i / l, j / l, k / l});
            }
    const double step = std::max(0.5, stepDeg) * 3.14159265358979323846 / 180.0;
    const int n = std::max(26, int(std::lround(4 * 3.14159265358979323846 / (step * step))));
    const double golden = 3.14159265358979323846 * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < n; ++i) {
        const double z = 1 - 2 * (i + 0.5) / n, r = std::sqrt(std::max(0.0, 1 - z * z)), t = golden * i;
        dirs.push_back({r * std::cos(t), r * std::sin(t), z});
    }
    // Flat faces: triangles grouped by their normal (to 0.1 degree); a group with enough area is a
    // face that can stand on the plate, so its outward normal points down: build direction -normal.
    std::map<std::array<long long, 3>, std::array<double, 4>> groups; // key -> area-weighted normal sum, area
    for (const auto& t : m.tris) {
        const auto& p = m.verts[t[0]];
        const auto& q = m.verts[t[1]];
        const auto& r = m.verts[t[2]];
        const double e1[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]}, e2[3] = {r[0] - p[0], r[1] - p[1], r[2] - p[2]};
        const double nn[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const double nl = std::sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
        if (!(nl > 0)) continue;
        const std::array<long long, 3> key = {std::llround(nn[0] / nl * 600), std::llround(nn[1] / nl * 600), std::llround(nn[2] / nl * 600)};
        auto& g = groups[key];
        for (int a = 0; a < 3; ++a) g[a] += 0.5 * nn[a];
        g[3] += 0.5 * nl;
    }
    for (const auto& [key, g] : groups) {
        if (g[3] < minFaceArea) continue;
        const double l = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        if (l > 0) dirs.push_back({-g[0] / l, -g[1] / l, -g[2] / l});
    }
    return dirs;
}

std::vector<BuildOrientation> scoreBuildOrientations(const TriMesh& m, const std::vector<std::array<double, 3>>& dirs, double overhangDeg, double plateTol) {
    std::vector<BuildOrientation> out(dirs.size());
    const int threads = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
    parallelFor(dirs.size(), dirs.size() * m.tris.size() > 200000 ? threads : 1, [&](size_t b, size_t e, int) {
        for (size_t k = b; k < e; ++k) out[k] = scoreBuildOrientation(m, dirs[k].data(), overhangDeg, plateTol);
    });
    return out;
}

void sortBuildOrientations(std::vector<BuildOrientation>& out, double minPlateArea) {
    double total = 0;
    for (const auto& o : out) total = std::max(total, o.overhangShare > 0 ? o.overhangArea / o.overhangShare : 0.0);
    std::stable_sort(out.begin(), out.end(), [&](const BuildOrientation& a, const BuildOrientation& b) {
        const bool sa = a.plateArea >= minPlateArea, sb = b.plateArea >= minPlateArea;
        if (sa != sb) return sa;
        // Overhang in steps of 1 % of the surface (a strict weak order, unlike a tolerance test).
        const double step = total > 0 ? 0.01 * total : 1.0;
        const double ba = std::floor(a.overhangArea / step), bb = std::floor(b.overhangArea / step);
        if (ba != bb) return ba < bb;
        return a.plateArea > b.plateArea;
    });
}

TriMesh orientForPrint(const TriMesh& mesh, const double dir[3], double Rout[9]) {
    double d[3] = {dir[0], dir[1], dir[2]};
    const double l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for (double& x : d) x /= (l > 0 ? l : 1);
    // Rodrigues: rotation about k = d x z by the angle between d and z; d = -z: half turn about x.
    double R[9];
    const double c = d[2];
    if (c < -1 + 1e-12) {
        const double h[9] = {1, 0, 0, 0, -1, 0, 0, 0, -1};
        std::copy(h, h + 9, R);
    } else {
        const double k[3] = {d[1], -d[0], 0}; // d x (0, 0, 1)
        const double f = 1.0 / (1.0 + c);
        // R = I + [k]x + [k]x^2 / (1 + c)
        const double K[9] = {0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double kk = 0;
                for (int q = 0; q < 3; ++q) kk += K[3 * i + q] * K[3 * q + j];
                R[3 * i + j] = (i == j ? 1.0 : 0.0) + K[3 * i + j] + f * kk;
            }
    }
    if (Rout) std::copy(R, R + 9, Rout);
    TriMesh out = mesh;
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (auto& v : out.verts) {
        const double p[3] = {v[0], v[1], v[2]};
        for (int i = 0; i < 3; ++i) {
            v[i] = R[3 * i] * p[0] + R[3 * i + 1] * p[1] + R[3 * i + 2] * p[2];
            lo[i] = std::min(lo[i], v[i]); hi[i] = std::max(hi[i], v[i]);
        }
    }
    const double off[3] = {-0.5 * (lo[0] + hi[0]), -0.5 * (lo[1] + hi[1]), -lo[2]};
    for (auto& v : out.verts) for (int i = 0; i < 3; ++i) v[i] += off[i];
    return out;
}

std::vector<BuildOrientation> rankBuildOrientations(const TriMesh& m, double overhangDeg, double plateTol, double minPlateArea) {
    std::vector<BuildOrientation> out;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                if (i == 0 && j == 0 && k == 0) continue;
                const double d[3] = {double(i), double(j), double(k)};
                out.push_back(scoreBuildOrientation(m, d, overhangDeg, plateTol));
            }
    sortBuildOrientations(out, minPlateArea);
    return out;
}

size_t buildOrientationIndex(const std::vector<BuildOrientation>& list, int overhangDir) {
    if (overhangDir < 0 || overhangDir > 5) return list.size();
    double d[3] = {0, 0, 0};
    d[overhangDir / 2] = overhangDir % 2 == 0 ? 1.0 : -1.0;
    for (size_t k = 0; k < list.size(); ++k)
        if (list[k].dir[0] * d[0] + list[k].dir[1] * d[1] + list[k].dir[2] * d[2] > 1 - 1e-9) return k;
    return list.size();
}

size_t suggestBuildOrientation(const std::vector<BuildOrientation>& ranked, double requiredSF) {
    bool known = false;
    for (const auto& o : ranked) known = known || o.strengthSF > 0;
    if (!known || ranked.empty()) return 0;
    for (size_t k = 0; k < ranked.size(); ++k)
        if (ranked[k].strengthSF >= requiredSF) return k;
    size_t best = 0;
    for (size_t k = 1; k < ranked.size(); ++k)
        if (ranked[k].strengthSF > ranked[best].strengthSF) best = k;
    return best;
}

} // namespace topopt
