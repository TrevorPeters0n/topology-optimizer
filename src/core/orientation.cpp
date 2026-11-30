#include "orientation.h"
#include <algorithm>
#include <cmath>
#include <limits>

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
    static const char* ax = "XYZ";
    for (int a = 0; a < 3; ++a)
        if (std::abs(o.dir[a]) > 1e-9) { o.name += o.dir[a] > 0 ? '+' : '-'; o.name += ax[a]; }
    return o;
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
