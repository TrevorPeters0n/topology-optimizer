#include "wall_thickness.h"
#include "parallel.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace topopt {

namespace {

using V = std::array<double, 3>;
inline V sub(const V& a, const V& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V crossV(const V& a, const V& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double dotV(const V& a, const V& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// Bounding-volume hierarchy over triangles (median split on the longest axis).
struct BVH {
    struct Node { V lo, hi; int left = -1, right = -1; uint32_t start = 0, count = 0; };
    std::vector<Node> nodes;
    std::vector<uint32_t> order;
    const TriMesh& m;

    explicit BVH(const TriMesh& mesh) : m(mesh) {
        const size_t nt = m.tris.size();
        order.resize(nt);
        for (size_t t = 0; t < nt; ++t) order[t] = uint32_t(t);
        std::vector<V> cen(nt);
        for (size_t t = 0; t < nt; ++t)
            for (int a = 0; a < 3; ++a) cen[t][a] = (m.verts[m.tris[t][0]][a] + m.verts[m.tris[t][1]][a] + m.verts[m.tris[t][2]][a]) / 3.0;
        nodes.reserve(2 * nt / 4 + 1);
        build(0, uint32_t(nt), cen);
    }
    int build(uint32_t start, uint32_t end, std::vector<V>& cen) {
        Node n;
        n.lo = {1e300, 1e300, 1e300}; n.hi = {-1e300, -1e300, -1e300};
        for (uint32_t i = start; i < end; ++i)
            for (int k = 0; k < 3; ++k)
                for (int a = 0; a < 3; ++a) {
                    const double v = m.verts[m.tris[order[i]][k]][a];
                    n.lo[a] = std::min(n.lo[a], v); n.hi[a] = std::max(n.hi[a], v);
                }
        const int id = int(nodes.size());
        nodes.push_back(n);
        if (end - start <= 4) { nodes[id].start = start; nodes[id].count = end - start; return id; }
        int ax = 0;
        for (int a = 1; a < 3; ++a) if (n.hi[a] - n.lo[a] > n.hi[ax] - n.lo[ax]) ax = a;
        const uint32_t mid = (start + end) / 2;
        std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + end,
                         [&](uint32_t x, uint32_t y) { return cen[x][ax] < cen[y][ax]; });
        const int l = build(start, mid, cen), r = build(mid, end, cen);
        nodes[id].left = l; nodes[id].right = r;
        return id;
    }
    // Nearest hit with t > tmin, skipping triangle `skip`; returns infinity if none.
    double cast(const V& o, const V& d, double tmin, uint32_t skip) const {
        double best = std::numeric_limits<double>::infinity();
        const V inv = {1.0 / d[0], 1.0 / d[1], 1.0 / d[2]};
        int stack[128];
        int sp = 0;
        stack[sp++] = 0;
        while (sp) {
            const Node& n = nodes[stack[--sp]];
            // slab test
            double t0 = tmin, t1 = best;
            bool hit = true;
            for (int a = 0; a < 3 && hit; ++a) {
                double ta = (n.lo[a] - o[a]) * inv[a], tb = (n.hi[a] - o[a]) * inv[a];
                if (ta > tb) std::swap(ta, tb);
                t0 = std::max(t0, ta); t1 = std::min(t1, tb);
                if (t0 > t1) hit = false;
            }
            if (!hit) continue;
            if (n.left < 0) {
                for (uint32_t i = n.start; i < n.start + n.count; ++i) {
                    const uint32_t t = order[i];
                    if (t == skip) continue;
                    const V a = {m.verts[m.tris[t][0]][0], m.verts[m.tris[t][0]][1], m.verts[m.tris[t][0]][2]};
                    const V b = {m.verts[m.tris[t][1]][0], m.verts[m.tris[t][1]][1], m.verts[m.tris[t][1]][2]};
                    const V c = {m.verts[m.tris[t][2]][0], m.verts[m.tris[t][2]][1], m.verts[m.tris[t][2]][2]};
                    // Moller-Trumbore
                    const V e1 = sub(b, a), e2 = sub(c, a), p = crossV(d, e2);
                    const double det = dotV(e1, p);
                    if (std::abs(det) < 1e-18) continue;
                    const double id = 1.0 / det;
                    const V s = sub(o, a);
                    const double u = dotV(s, p) * id;
                    if (u < 0 || u > 1) continue;
                    const V q = crossV(s, e1);
                    const double v = dotV(d, q) * id;
                    if (v < 0 || u + v > 1) continue;
                    const double tt = dotV(e2, q) * id;
                    if (tt > tmin && tt < best) best = tt;
                }
            } else if (sp < 126) {
                stack[sp++] = n.left;
                stack[sp++] = n.right;
            }
        }
        return best;
    }
};

} // namespace

std::vector<double> wallThickness(const TriMesh& mesh) {
    const size_t nt = mesh.tris.size();
    std::vector<double> out(nt, std::numeric_limits<double>::infinity());
    if (nt == 0) return out;
    const BVH bvh(mesh);
    parallelFor(nt, parallelThreads(nt), [&](size_t b, size_t e1, int) {
        for (size_t t = b; t < e1; ++t) {
            const auto& tr = mesh.tris[t];
            V p[3];
            for (int k = 0; k < 3; ++k) p[k] = {mesh.verts[tr[k]][0], mesh.verts[tr[k]][1], mesh.verts[tr[k]][2]};
            V n = crossV(sub(p[1], p[0]), sub(p[2], p[0]));
            const double l = std::sqrt(dotV(n, n));
            if (!(l > 0)) continue;
            for (double& x : n) x /= l;
            const V c = {(p[0][0] + p[1][0] + p[2][0]) / 3, (p[0][1] + p[1][1] + p[2][1]) / 3, (p[0][2] + p[1][2] + p[2][2]) / 3};
            const V d = {-n[0], -n[1], -n[2]};
            out[t] = bvh.cast(c, d, 1e-6, uint32_t(t));
        }
    });
    return out;
}

ThicknessReport summarizeThickness(const TriMesh& mesh, const std::vector<double>& th, double limit,
                                   const std::function<bool(size_t, const double*, const double*)>& exempt) {
    ThicknessReport r;
    r.minimum = std::numeric_limits<double>::infinity();
    for (size_t t = 0; t < mesh.tris.size(); ++t) {
        const auto& tr = mesh.tris[t];
        V p[3];
        for (int k = 0; k < 3; ++k) p[k] = {mesh.verts[tr[k]][0], mesh.verts[tr[k]][1], mesh.verts[tr[k]][2]};
        V n = crossV(sub(p[1], p[0]), sub(p[2], p[0]));
        const double l = std::sqrt(dotV(n, n));
        if (!(l > 0)) continue;
        const double area = 0.5 * l;
        const double c[3] = {(p[0][0] + p[1][0] + p[2][0]) / 3, (p[0][1] + p[1][1] + p[2][1]) / 3, (p[0][2] + p[1][2] + p[2][2]) / 3};
        const double tt = std::isfinite(th[t]) ? th[t] : 0.0;
        const double e[3] = {c[0] - n[0] / l * tt, c[1] - n[1] / l * tt, c[2] - n[2] / l * tt};
        if (exempt && exempt(t, c, e)) {
            if (th[t] < limit) r.exemptAreaBelow += area;
            continue;
        }
        r.areaTotal += area;
        if (th[t] < limit) { r.areaBelow += area; ++r.trianglesBelow; }
        if (th[t] < r.minimum) { r.minimum = th[t]; for (int a = 0; a < 3; ++a) r.worstAt[a] = c[a]; }
    }
    return r;
}

} // namespace topopt
