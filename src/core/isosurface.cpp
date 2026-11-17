#include "isosurface.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace topopt {

TriMesh extractIsosurface(const Grid& g, const std::vector<float>& field, float iso) {
    if (field.size() != g.numElems()) throw std::runtime_error("extractIsosurface: field size does not match the grid");
    // Sample lattice: voxel centres plus one padding layer of zeros on every side.
    const int px = g.nx + 2, py = g.ny + 2, pz = g.nz + 2;
    auto value = [&](int i, int j, int k) -> float {
        if (i < 1 || j < 1 || k < 1 || i > g.nx || j > g.ny || k > g.nz) return 0.0f;
        return field[g.elem(i - 1, j - 1, k - 1)];
    };
    auto pid = [&](int i, int j, int k) -> uint64_t { return uint64_t(i) + uint64_t(px) * (uint64_t(j) + uint64_t(py) * uint64_t(k)); };

    TriMesh m;
    std::unordered_map<uint64_t, uint32_t> edgeVertex; // (lattice point a, lattice point b) -> mesh vertex
    const uint64_t npts = uint64_t(px) * py * pz;

    // Kuhn subdivision: the 6 tetrahedra that share the cube diagonal 0-7, one per
    // ordering of the axes. Every cube uses the same one, so the face diagonals of
    // neighbouring cubes coincide and the surface has no cracks.
    static const int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

    struct Pt { int i, j, k; float v; };
    auto vertexOn = [&](const Pt& a, const Pt& b) -> uint32_t {
        const uint64_t ia = pid(a.i, a.j, a.k), ib = pid(b.i, b.j, b.k);
        const uint64_t key = std::min(ia, ib) * npts + std::max(ia, ib);
        auto it = edgeVertex.find(key);
        if (it != edgeVertex.end()) return it->second;
        // Linear interpolation; kept strictly inside the edge so no triangle collapses.
        double t = (double(iso) - a.v) / (double(b.v) - a.v);
        t = std::clamp(t, 1e-4, 1.0 - 1e-4);
        const double pa[3] = {g.origin[0] + (a.i - 0.5) * g.h, g.origin[1] + (a.j - 0.5) * g.h, g.origin[2] + (a.k - 0.5) * g.h};
        const double pb[3] = {g.origin[0] + (b.i - 0.5) * g.h, g.origin[1] + (b.j - 0.5) * g.h, g.origin[2] + (b.k - 0.5) * g.h};
        const uint32_t id = uint32_t(m.verts.size());
        m.verts.push_back({pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), pa[2] + t * (pb[2] - pa[2])});
        edgeVertex.emplace(key, id);
        return id;
    };
    // Adds a triangle oriented so its normal points from the inside (field >= iso) to the outside.
    auto addTri = [&](uint32_t a, uint32_t b, uint32_t c, const double outward[3]) {
        const auto& A = m.verts[a]; const auto& B = m.verts[b]; const auto& C = m.verts[c];
        const double u[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]}, w[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
        const double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        if (n[0] * outward[0] + n[1] * outward[1] + n[2] * outward[2] >= 0) m.tris.push_back({a, b, c});
        else m.tris.push_back({a, c, b});
    };

    for (int k = 0; k < pz - 1; ++k)
        for (int j = 0; j < py - 1; ++j)
            for (int i = 0; i < px - 1; ++i) {
                Pt c[8];
                int nin = 0;
                for (int q = 0; q < 8; ++q) {
                    c[q] = Pt{i + (q & 1), j + ((q >> 1) & 1), k + (q >> 2), 0.0f};
                    c[q].v = value(c[q].i, c[q].j, c[q].k);
                    nin += c[q].v >= iso;
                }
                if (nin == 0 || nin == 8) continue;
                for (const auto& p : perm) {
                    const Pt t[4] = {c[0], c[1 << p[0]], c[(1 << p[0]) | (1 << p[1])], c[7]};
                    int in[4], out[4], ni = 0, no = 0;
                    for (int q = 0; q < 4; ++q) { if (t[q].v >= iso) in[ni++] = q; else out[no++] = q; }
                    if (ni == 0 || ni == 4) continue;
                    // Direction from the inside corners to the outside corners.
                    double d[3] = {0, 0, 0};
                    for (int q = 0; q < no; ++q) { d[0] += double(t[out[q]].i) / no; d[1] += double(t[out[q]].j) / no; d[2] += double(t[out[q]].k) / no; }
                    for (int q = 0; q < ni; ++q) { d[0] -= double(t[in[q]].i) / ni; d[1] -= double(t[in[q]].j) / ni; d[2] -= double(t[in[q]].k) / ni; }
                    if (ni == 1) {
                        addTri(vertexOn(t[in[0]], t[out[0]]), vertexOn(t[in[0]], t[out[1]]), vertexOn(t[in[0]], t[out[2]]), d);
                    } else if (ni == 3) {
                        addTri(vertexOn(t[out[0]], t[in[0]]), vertexOn(t[out[0]], t[in[1]]), vertexOn(t[out[0]], t[in[2]]), d);
                    } else {
                        // Two in, two out: the cut is a quadrilateral a0b0 - a0b1 - a1b1 - a1b0.
                        const uint32_t q00 = vertexOn(t[in[0]], t[out[0]]), q01 = vertexOn(t[in[0]], t[out[1]]);
                        const uint32_t q11 = vertexOn(t[in[1]], t[out[1]]), q10 = vertexOn(t[in[1]], t[out[0]]);
                        addTri(q00, q01, q11, d);
                        addTri(q00, q11, q10, d);
                    }
                }
            }
    return m;
}

void taubinSmooth(TriMesh& m, int iterations, double lambda, double mu, const std::vector<uint8_t>* pinned) {
    const size_t nv = m.verts.size();
    if (nv == 0 || iterations <= 0) return;
    // Vertex adjacency in compressed form (each undirected edge once per direction).
    std::vector<uint64_t> pairs;
    pairs.reserve(m.tris.size() * 6);
    for (const auto& t : m.tris)
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = t[k], b = t[(k + 1) % 3];
            pairs.push_back((uint64_t(a) << 32) | b);
            pairs.push_back((uint64_t(b) << 32) | a);
        }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    std::vector<uint32_t> start(nv + 1, 0), nb(pairs.size());
    for (uint64_t p : pairs) ++start[(p >> 32) + 1];
    for (size_t v = 0; v < nv; ++v) start[v + 1] += start[v];
    for (size_t q = 0; q < pairs.size(); ++q) nb[q] = uint32_t(pairs[q] & 0xffffffffu); // sorted by first vertex already

    std::vector<std::array<double, 3>> next(nv);
    auto step = [&](double f) {
        for (size_t v = 0; v < nv; ++v) {
            const uint32_t b = start[v], e = start[v + 1];
            if (e == b || (pinned && (*pinned)[v])) { next[v] = m.verts[v]; continue; }
            double s[3] = {0, 0, 0};
            for (uint32_t q = b; q < e; ++q) for (int a = 0; a < 3; ++a) s[a] += m.verts[nb[q]][a];
            for (int a = 0; a < 3; ++a) next[v][a] = m.verts[v][a] + f * (s[a] / double(e - b) - m.verts[v][a]);
        }
        m.verts.swap(next);
    };
    for (int it = 0; it < iterations; ++it) { step(lambda); step(mu); }
}

TriMesh exportSurface(const Problem& p, const std::vector<float>& filtered, float iso, int taubinIterations, const std::vector<float>* partRamp) {
    if (filtered.size() != p.grid.numElems()) throw std::runtime_error("exportSurface: field size does not match the grid");
    const bool clip = partRamp && partRamp->size() == filtered.size();
    std::vector<float> f(filtered.size());
    for (size_t e = 0; e < f.size(); ++e) {
        const uint8_t c = p.cls[e];
        if (clip) {
            // Material indicator ignoring the voxelized part boundary (1 where the part model has
            // no say), then the true part surface from the ramp. A voxel just outside the voxel
            // model but partly inside the true part belongs to whatever its inside neighbours are;
            // the ramp alone decides there, which is right next to solid material.
            const float m = c == Design ? filtered[e] : (c == Void ? 0.0f : 1.0f);
            f[e] = std::min(m, (*partRamp)[e]);
        } else {
            f[e] = c == Design ? filtered[e] : (c == Solid ? 1.0f : 0.0f);
        }
    }
    TriMesh m = extractIsosurface(p.grid, f, iso);
    taubinSmooth(m, taubinIterations);
    return m;
}

std::vector<std::array<float, 3>> vertexNormals(const TriMesh& m) {
    std::vector<std::array<double, 3>> acc(m.verts.size(), {0.0, 0.0, 0.0});
    for (const auto& t : m.tris) {
        const auto& a = m.verts[t[0]]; const auto& b = m.verts[t[1]]; const auto& c = m.verts[t[2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        for (int k = 0; k < 3; ++k) for (int a2 = 0; a2 < 3; ++a2) acc[t[k]][a2] += n[a2];
    }
    std::vector<std::array<float, 3>> out(m.verts.size());
    for (size_t v = 0; v < out.size(); ++v) {
        const double l = std::sqrt(acc[v][0] * acc[v][0] + acc[v][1] * acc[v][1] + acc[v][2] * acc[v][2]);
        for (int a = 0; a < 3; ++a) out[v][a] = float(l > 0 ? acc[v][a] / l : 0.0);
    }
    return out;
}

} // namespace topopt
