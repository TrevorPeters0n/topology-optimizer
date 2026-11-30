#include "setup.h"
#include "mesh_query.h"
#include "supports.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

using nlohmann::json;

namespace topopt {

namespace {

struct V3 { double x, y, z; };
inline V3 sub(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 vert(const TriMesh& m, uint32_t i) { return {m.verts[i][0], m.verts[i][1], m.verts[i][2]}; }

// Unnormalised normal of triangle t (length = 2 * area).
V3 triNormal(const TriMesh& m, size_t t) {
    const V3 a = vert(m, m.tris[t][0]), b = vert(m, m.tris[t][1]), c = vert(m, m.tris[t][2]);
    return cross(sub(b, a), sub(c, a));
}

// Squared distance from p to triangle (a,b,c): closest-point regions after Ericson,
// "Real-Time Collision Detection", section 5.1.5.
double pointTriDist2(const V3& p, const V3& a, const V3& b, const V3& c) {
    const V3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return dot(ap, ap);
    const V3 bp = sub(p, b);
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return dot(bp, bp);
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        const double v = d1 / (d1 - d3);
        const V3 q = {a.x + v * ab.x - p.x, a.y + v * ab.y - p.y, a.z + v * ab.z - p.z};
        return dot(q, q);
    }
    const V3 cp = sub(p, c);
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return dot(cp, cp);
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        const double w = d2 / (d2 - d6);
        const V3 q = {a.x + w * ac.x - p.x, a.y + w * ac.y - p.y, a.z + w * ac.z - p.z};
        return dot(q, q);
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const V3 q = {b.x + w * (c.x - b.x) - p.x, b.y + w * (c.y - b.y) - p.y, b.z + w * (c.z - b.z) - p.z};
        return dot(q, q);
    }
    const double denom = 1.0 / (va + vb + vc);
    const double v = vb * denom, w = vc * denom;
    const V3 q = {a.x + ab.x * v + ac.x * w - p.x, a.y + ab.y * v + ac.y * w - p.y, a.z + ab.z * v + ac.z * w - p.z};
    return dot(q, q);
}

} // namespace

// ---------------------------------------------------------------- faces

void groupFacesByAngle(TriMesh& m, double angleDeg) {
    const size_t nt = m.tris.size();
    const double cosTol = std::cos(angleDeg * 3.14159265358979323846 / 180.0);
    std::vector<V3> n(nt);
    for (size_t t = 0; t < nt; ++t) {
        n[t] = triNormal(m, t);
        const double l = std::sqrt(dot(n[t], n[t]));
        if (l > 0) n[t] = {n[t].x / l, n[t].y / l, n[t].z / l};
    }
    // Edge -> triangles (welded vertices make shared edges identical).
    std::unordered_map<uint64_t, std::vector<uint32_t>> edges;
    edges.reserve(nt * 2);
    auto key = [](uint32_t a, uint32_t b) { return (uint64_t(std::min(a, b)) << 32) | std::max(a, b); };
    for (size_t t = 0; t < nt; ++t)
        for (int k = 0; k < 3; ++k) edges[key(m.tris[t][k], m.tris[t][(k + 1) % 3])].push_back(uint32_t(t));

    const uint32_t none = 0xffffffffu;
    m.face.assign(nt, none);
    uint32_t nf = 0;
    std::vector<uint32_t> stack;
    for (size_t seed = 0; seed < nt; ++seed) {
        if (m.face[seed] != none) continue;
        m.face[seed] = nf;
        stack.assign(1, uint32_t(seed));
        while (!stack.empty()) {
            const uint32_t t = stack.back();
            stack.pop_back();
            for (int k = 0; k < 3; ++k)
                for (uint32_t o : edges[key(m.tris[t][k], m.tris[t][(k + 1) % 3])]) {
                    if (m.face[o] != none || dot(n[t], n[o]) < cosTol) continue;
                    m.face[o] = nf;
                    stack.push_back(o);
                }
        }
        ++nf;
    }
    m.numFaces = nf;
}

std::vector<FaceInfo> faceInfos(const TriMesh& m) {
    std::vector<FaceInfo> out(m.numFaces);
    if (m.face.size() != m.tris.size()) return out;
    for (size_t t = 0; t < m.tris.size(); ++t) {
        FaceInfo& f = out[m.face[t]];
        const V3 nn = triNormal(m, t);
        const double a = 0.5 * std::sqrt(dot(nn, nn));
        const V3 p0 = vert(m, m.tris[t][0]), p1 = vert(m, m.tris[t][1]), p2 = vert(m, m.tris[t][2]);
        f.area += a;
        f.centroid[0] += a * (p0.x + p1.x + p2.x) / 3; f.centroid[1] += a * (p0.y + p1.y + p2.y) / 3; f.centroid[2] += a * (p0.z + p1.z + p2.z) / 3;
        f.normal[0] += 0.5 * nn.x; f.normal[1] += 0.5 * nn.y; f.normal[2] += 0.5 * nn.z;
        ++f.triangles;
    }
    for (FaceInfo& f : out) {
        if (f.area <= 0) continue;
        for (double& c : f.centroid) c /= f.area;
        // Length relative to the area: 1 for a flat face, ~0 for a closed cylinder.
        for (double& c : f.normal) c /= f.area;
    }
    return out;
}

long long pickTriangle(const TriMesh& m, const double o[3], const double d[3], double* tHit) {
    // Moller-Trumbore, both orientations (so the inside of a hole can be picked through the opening).
    const V3 orig = {o[0], o[1], o[2]}, dir = {d[0], d[1], d[2]};
    long long best = -1;
    double bestT = 1e300;
    for (size_t t = 0; t < m.tris.size(); ++t) {
        const V3 a = vert(m, m.tris[t][0]), e1 = sub(vert(m, m.tris[t][1]), a), e2 = sub(vert(m, m.tris[t][2]), a);
        const V3 pv = cross(dir, e2);
        const double det = dot(e1, pv);
        if (std::abs(det) < 1e-300) continue;
        const double inv = 1.0 / det;
        const V3 tv = sub(orig, a);
        const double u = dot(tv, pv) * inv;
        if (u < 0 || u > 1) continue;
        const V3 qv = cross(tv, e1);
        const double v = dot(dir, qv) * inv;
        if (v < 0 || u + v > 1) continue;
        const double tt = dot(e2, qv) * inv;
        if (tt > 1e-9 && tt < bestT) { bestT = tt; best = (long long)t; }
    }
    if (tHit && best >= 0) *tHit = bestT;
    return best;
}

uint32_t faceNearPoint(const TriMesh& m, const double p[3]) {
    if (m.face.size() != m.tris.size()) throw std::runtime_error("faceNearPoint: mesh has no face ids");
    const V3 pp = {p[0], p[1], p[2]};
    double best = 1e300;
    size_t bt = 0;
    for (size_t t = 0; t < m.tris.size(); ++t) {
        const double d2 = pointTriDist2(pp, vert(m, m.tris[t][0]), vert(m, m.tris[t][1]), vert(m, m.tris[t][2]));
        if (d2 < best) { best = d2; bt = t; }
    }
    return m.face[bt];
}

// ---------------------------------------------------------------- face <-> voxel map

void FaceVoxelMap::buildBins(double cell) {
    double lo[3], hi[3];
    mesh_.bounds(lo, hi);
    cell_ = cell;
    for (int a = 0; a < 3; ++a) {
        lo_[a] = lo[a] - cell;
        dims_[a] = int(std::ceil((hi[a] - lo[a]) / cell)) + 3;
    }
    const size_t nb = size_t(dims_[0]) * dims_[1] * dims_[2];
    auto range = [&](size_t t, int blo[3], int bhi[3]) {
        for (int a = 0; a < 3; ++a) {
            double mn = 1e300, mx = -1e300;
            for (int k = 0; k < 3; ++k) { mn = std::min(mn, mesh_.verts[mesh_.tris[t][k]][a]); mx = std::max(mx, mesh_.verts[mesh_.tris[t][k]][a]); }
            blo[a] = std::clamp(int((mn - lo_[a]) / cell_), 0, dims_[a] - 1);
            bhi[a] = std::clamp(int((mx - lo_[a]) / cell_), 0, dims_[a] - 1);
        }
    };
    binStart_.assign(nb + 1, 0);
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<uint32_t> fill;
        if (pass == 1) {
            for (size_t b = 0; b < nb; ++b) binStart_[b + 1] += binStart_[b];
            binTris_.resize(binStart_[nb]);
            fill.assign(binStart_.begin(), binStart_.end() - 1);
        }
        for (size_t t = 0; t < mesh_.tris.size(); ++t) {
            int blo[3], bhi[3];
            range(t, blo, bhi);
            for (int z = blo[2]; z <= bhi[2]; ++z)
                for (int y = blo[1]; y <= bhi[1]; ++y)
                    for (int x = blo[0]; x <= bhi[0]; ++x) {
                        const size_t b = size_t(x) + size_t(dims_[0]) * (size_t(y) + size_t(dims_[1]) * z);
                        if (pass == 0) ++binStart_[b + 1];
                        else binTris_[fill[b]++] = uint32_t(t);
                    }
        }
    }
}

template <class Fn>
void FaceVoxelMap::forTrisNear(const double p[3], double radius, Fn&& fn) const {
    int blo[3], bhi[3];
    for (int a = 0; a < 3; ++a) {
        blo[a] = std::clamp(int(std::floor((p[a] - radius - lo_[a]) / cell_)), 0, dims_[a] - 1);
        bhi[a] = std::clamp(int(std::floor((p[a] + radius - lo_[a]) / cell_)), 0, dims_[a] - 1);
    }
    for (int z = blo[2]; z <= bhi[2]; ++z)
        for (int y = blo[1]; y <= bhi[1]; ++y)
            for (int x = blo[0]; x <= bhi[0]; ++x) {
                const size_t b = size_t(x) + size_t(dims_[0]) * (size_t(y) + size_t(dims_[1]) * z);
                for (uint32_t q = binStart_[b]; q < binStart_[b + 1]; ++q) fn(binTris_[q]);
            }
}

FaceVoxelMap::FaceVoxelMap(const TriMesh& mesh, const VoxelizeResult& vox) : mesh_(mesh), vox_(vox) {
    if (mesh.face.size() != mesh.tris.size()) throw std::runtime_error("FaceVoxelMap: mesh has no face ids (group faces first)");
    const Grid& g = vox.grid;
    double lo[3], hi[3];
    mesh.bounds(lo, hi);
    const double ext = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    buildBins(std::max(2.0 * g.h, ext / 96.0));

    std::vector<V3> nrm(mesh.tris.size());
    for (size_t t = 0; t < nrm.size(); ++t) {
        nrm[t] = triNormal(mesh, t);
        const double l = std::sqrt(dot(nrm[t], nrm[t]));
        if (l > 0) nrm[t] = {nrm[t].x / l, nrm[t].y / l, nrm[t].z / l};
    }
    auto inside = [&](int i, int j, int k) {
        return i >= 0 && j >= 0 && k >= 0 && i < g.nx && j < g.ny && k < g.nz && vox.cls[g.elem(i, j, k)] != Outside;
    };
    static const int dir[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                if (!inside(i, j, k)) continue;
                for (int d = 0; d < 6; ++d) {
                    if (inside(i + dir[d][0], j + dir[d][1], k + dir[d][2])) continue;
                    const int axis = d / 2, ua = (axis + 1) % 3, va = (axis + 2) % 3;
                    int base[3] = {i, j, k};
                    if (d % 2) base[axis] += 1;
                    Quad q;
                    q.dir = uint8_t(d);
                    double centre[3];
                    for (int c = 0; c < 4; ++c) {
                        int n[3] = {base[0], base[1], base[2]};
                        if (c == 1 || c == 2) n[ua] += 1;
                        if (c >= 2) n[va] += 1;
                        q.node[c] = uint32_t(g.node(n[0], n[1], n[2]));
                    }
                    for (int a = 0; a < 3; ++a) centre[a] = g.origin[a] + base[a] * g.h;
                    centre[ua] += 0.5 * g.h; centre[va] += 0.5 * g.h;
                    const V3 p = {centre[0], centre[1], centre[2]};
                    const V3 qn = {double(dir[d][0]), double(dir[d][1]), double(dir[d][2])};

                    // The true surface passes within h/2 of the quad centre. Among the triangles
                    // about as close as the closest one, take the one facing the same way as the
                    // quad, so quads at a convex edge go to the face they are parallel to.
                    q.face = 0xffffffffu;
                    for (double radius : {1.0 * g.h, 3.0 * g.h}) {
                        double dmin = 1e300;
                        forTrisNear(centre, radius, [&](uint32_t t) {
                            dmin = std::min(dmin, pointTriDist2(p, vert(mesh, mesh.tris[t][0]), vert(mesh, mesh.tris[t][1]), vert(mesh, mesh.tris[t][2])));
                        });
                        if (dmin > radius * radius) continue;
                        const double lim = std::sqrt(dmin) + 0.3 * g.h;
                        double bestAlign = -2;
                        forTrisNear(centre, radius, [&](uint32_t t) {
                            const double d2 = pointTriDist2(p, vert(mesh, mesh.tris[t][0]), vert(mesh, mesh.tris[t][1]), vert(mesh, mesh.tris[t][2]));
                            if (d2 > lim * lim) return;
                            const double al = dot(nrm[t], qn);
                            if (al > bestAlign) { bestAlign = al; q.face = mesh.face[t]; }
                        });
                        break;
                    }
                    if (q.face == 0xffffffffu) ++unmatched_;
                    quads_.push_back(q);
                }
            }
}

std::vector<uint32_t> FaceVoxelMap::voxelsNear(const std::vector<uint32_t>& faces, double depth) const {
    std::vector<uint32_t> out;
    if (faces.empty() || !(depth > 0)) return out;
    const Grid& g = vox_.grid;
    std::vector<uint8_t> sel(mesh_.numFaces, 0);
    for (uint32_t f : faces) if (f < sel.size()) sel[f] = 1;
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (size_t t = 0; t < mesh_.tris.size(); ++t) {
        if (!sel[mesh_.face[t]]) continue;
        for (int k = 0; k < 3; ++k)
            for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], mesh_.verts[mesh_.tris[t][k]][a]); hi[a] = std::max(hi[a], mesh_.verts[mesh_.tris[t][k]][a]); }
    }
    if (lo[0] > hi[0]) return out;
    const int n[3] = {g.nx, g.ny, g.nz};
    int ilo[3], ihi[3];
    for (int a = 0; a < 3; ++a) {
        ilo[a] = std::clamp(int(std::floor((lo[a] - depth - g.origin[a]) / g.h)), 0, n[a] - 1);
        ihi[a] = std::clamp(int(std::floor((hi[a] + depth - g.origin[a]) / g.h)), 0, n[a] - 1);
    }
    const double d2max = depth * depth;
    for (int k = ilo[2]; k <= ihi[2]; ++k)
        for (int j = ilo[1]; j <= ihi[1]; ++j)
            for (int i = ilo[0]; i <= ihi[0]; ++i) {
                const size_t e = g.elem(i, j, k);
                if (vox_.cls[e] == Outside) continue;
                const double c[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
                const V3 p = {c[0], c[1], c[2]};
                bool hit = false;
                forTrisNear(c, depth, [&](uint32_t t) {
                    if (hit || !sel[mesh_.face[t]]) return;
                    if (pointTriDist2(p, vert(mesh_, mesh_.tris[t][0]), vert(mesh_, mesh_.tris[t][1]), vert(mesh_, mesh_.tris[t][2])) <= d2max) hit = true;
                });
                if (hit) out.push_back(uint32_t(e));
            }
    return out;
}

// ---------------------------------------------------------------- problem

Problem buildProblem(const TriMesh& mesh, const VoxelizeResult& vox, const FaceVoxelMap& map, const Setup& setup, BuildReport* report) {
    Problem p = makeProblem(vox, setup.material);
    // Partial-volume voxels are added before the regions: keep-solid / keep-void and the support
    // and load nodes are still taken from the voxel-centre classification (FaceVoxelMap).
    if (setup.settings.partialVolume) applyPartialVolume(p, mesh);
    const Grid& g = p.grid;
    BuildReport rep;
    rep.items.resize(setup.items.size());
    if (setup.cases.empty()) throw std::runtime_error("No load case defined.");
    for (const LoadCaseDef& d : setup.cases) {
        LoadCase lc;
        lc.name = d.name; lc.weight = d.weight; lc.enabled = d.enabled;
        lc.fixed.assign(g.numNodes(), 0);
        p.cases.push_back(std::move(lc));
    }
    std::vector<uint8_t> sel(mesh.numFaces);
    std::vector<double> w(g.numNodes());
    // Void regions first, then solid, so keep-solid wins where they overlap.
    for (ItemKind pass : {ItemKind::KeepVoid, ItemKind::KeepSolid})
        for (size_t q = 0; q < setup.items.size(); ++q) {
            const SetupItem& it = setup.items[q];
            if (it.kind != pass) continue;
            const std::vector<uint32_t> vs = map.voxelsNear(it.faces, it.depth);
            for (uint32_t e : vs) p.cls[e] = pass == ItemKind::KeepSolid ? Solid : Void;
            rep.items[q].voxels = vs.size();
            if (vs.empty()) rep.warnings.push_back("A keep-" + std::string(pass == ItemKind::KeepSolid ? "solid" : "void") + " region covers no voxel (depth smaller than half a voxel?).");
        }
    for (size_t q = 0; q < setup.items.size(); ++q) {
        const SetupItem& it = setup.items[q];
        if (!isLoadCaseItem(it.kind)) continue;
        if (it.loadCase < 0 || it.loadCase >= int(p.cases.size())) throw std::runtime_error("A support or load refers to a load case that does not exist.");
        LoadCase& lc = p.cases[it.loadCase];
        std::fill(sel.begin(), sel.end(), uint8_t(0));
        for (uint32_t f : it.faces) if (f < sel.size()) sel[f] = 1;
        if (it.kind == ItemKind::Support) {
            const uint8_t bits = uint8_t((it.fix[0] ? FixX : 0) | (it.fix[1] ? FixY : 0) | (it.fix[2] ? FixZ : 0));
            std::vector<uint8_t> seen(g.numNodes(), 0);
            for (const auto& qd : map.quads())
                if (qd.face < sel.size() && sel[qd.face])
                    for (uint32_t n : qd.node) { lc.fixed[n] |= bits; if (!seen[n]) { seen[n] = 1; ++rep.items[q].nodes; } }
        } else if (it.kind == ItemKind::Pressure) {
            // Pressure on the voxel model's boundary quads: each quad (area h^2, outward normal
            // n along an axis) carries -p h^2 n, a quarter to each corner node. The resultant is p
            // times the projected area of the voxel model's surface (within a voxel row of the true
            // one; zero for a closed surface); locally the load follows the staircase.
            std::vector<double> fn(3 * g.numNodes(), 0.0);
            std::vector<uint8_t> touched(g.numNodes(), 0);
            for (const auto& qd : map.quads()) {
                if (qd.face >= sel.size() || !sel[qd.face]) continue;
                const int axis = qd.dir / 2;
                const double sgn = (qd.dir % 2) ? 1.0 : -1.0;
                const double f = -it.pressure * g.h * g.h * sgn * 0.25;
                for (uint32_t n : qd.node) { fn[3 * n + axis] += f; touched[n] = 1; }
            }
            for (size_t n = 0; n < touched.size(); ++n) {
                if (!touched[n]) continue;
                ++rep.items[q].nodes;
                for (int a = 0; a < 3; ++a)
                    if (fn[3 * n + a] != 0) { lc.load.emplace_back(uint32_t(3 * n + a), fn[3 * n + a]); rep.items[q].appliedForce[a] += fn[3 * n + a]; }
            }
        } else {
            // Uniform traction over the selected voxel faces: every boundary quad has area h^2
            // and gives a quarter of its share to each corner node.
            std::fill(w.begin(), w.end(), 0.0);
            double total = 0;
            for (const auto& qd : map.quads())
                if (qd.face < sel.size() && sel[qd.face])
                    for (uint32_t n : qd.node) { w[n] += 0.25; total += 0.25; }
            if (total > 0)
                for (size_t n = 0; n < w.size(); ++n) {
                    if (w[n] == 0) continue;
                    ++rep.items[q].nodes;
                    for (int a = 0; a < 3; ++a) {
                        const double f = it.force[a] * w[n] / total;
                        if (f != 0) { lc.load.emplace_back(uint32_t(3 * n + a), f); rep.items[q].appliedForce[a] += f; }
                    }
                }
        }
        if (rep.items[q].nodes == 0)
            throw std::runtime_error(std::string(it.kind == ItemKind::Support ? "A support" : it.kind == ItemKind::Force ? "A force" : "A pressure") + " in '" + lc.name +
                                     "' maps to no voxel face. Re-select its faces (they change when the geometry or face grouping changes).");
    }
    for (const LoadCase& lc : p.cases) {
        if (!lc.enabled) continue;
        uint8_t any = 0;
        for (uint8_t m : lc.fixed) any |= m;
        if (any != FixAll) throw std::runtime_error("Load case '" + lc.name + "' is not held in all three directions: add supports (each of x, y, z must be fixed somewhere).");
        bool loaded = false;
        for (const auto& l : lc.load) loaded = loaded || (l.second != 0 && !((lc.fixed[l.first / 3] >> (l.first % 3)) & 1));
        if (!loaded) throw std::runtime_error("Load case '" + lc.name + "' has no force acting on a free degree of freedom.");
    }
    bool anyEnabled = false;
    for (const LoadCase& lc : p.cases) anyEnabled = anyEnabled || lc.enabled;
    if (!anyEnabled) throw std::runtime_error("All load cases are disabled.");
    if (map.unmatched()) rep.warnings.push_back(std::to_string(map.unmatched()) + " voxel faces could not be matched to a mesh face (surface gaps?).");
    for (std::string& w : supportWarnings(p)) rep.warnings.push_back(std::move(w));
    if (report) *report = std::move(rep);
    return p;
}

// ---------------------------------------------------------------- project file

void saveSetup(const std::string& path, const Setup& s, const TriMesh* mesh) {
    std::vector<FaceInfo> infos;
    if (mesh) infos = faceInfos(*mesh);
    json j;
    j["format"] = "topopt-setup-1";
    // Stored relative to the project file's folder (so the pair can be moved together);
    // absolute if that is not possible (e.g. another drive). loadSetup resolves it the same way.
    {
        std::error_code ec;
        const std::filesystem::path geo = std::filesystem::absolute(s.geometryPath, ec);
        const std::filesystem::path dir = std::filesystem::absolute(path, ec).parent_path();
        const std::filesystem::path rel = geo.lexically_relative(dir);
        j["geometry"] = (rel.empty() ? geo : rel).generic_string();
    }
    j["face_angle_deg"] = s.faceAngleDeg;
    j["voxel_size_mm"] = s.voxelSize;
    j["material"] = {{"name", s.material.name}, {"E_MPa", s.material.E}, {"nu", s.material.nu}, {"yield_MPa", s.material.yield}, {"density_g_cm3", s.material.density},
                     {"yield_across_layers_MPa", s.material.yieldZ}, {"interlayer_shear_MPa", s.material.shearZ},
                     {"print_wall_mm", s.material.printWall}, {"print_infill", s.material.printInfill}};
    for (const auto& c : s.cases) j["load_cases"].push_back({{"name", c.name}, {"weight", c.weight}, {"enabled", c.enabled}});
    j["items"] = json::array();
    for (const auto& it : s.items) {
        json ji;
        ji["kind"] = it.kind == ItemKind::Support ? "support" : it.kind == ItemKind::Force ? "force" : it.kind == ItemKind::Pressure ? "pressure"
                   : it.kind == ItemKind::KeepSolid ? "keep_solid" : "keep_void";
        ji["faces"] = it.faces;
        if (it.kind == ItemKind::Support) { ji["load_case"] = it.loadCase; ji["fix"] = {it.fix[0], it.fix[1], it.fix[2]}; }
        else if (it.kind == ItemKind::Force) { ji["load_case"] = it.loadCase; ji["force_N"] = {it.force[0], it.force[1], it.force[2]}; }
        else if (it.kind == ItemKind::Pressure) { ji["load_case"] = it.loadCase; ji["pressure_MPa"] = it.pressure; }
        else ji["depth_mm"] = it.depth;
        // Fingerprints: from the mesh if given, else whatever the item carried in.
        std::vector<FaceInfo> fp;
        if (!infos.empty()) { for (uint32_t f : it.faces) fp.push_back(f < infos.size() ? infos[f] : FaceInfo{}); }
        else if (it.fingerprints.size() == it.faces.size()) fp = it.fingerprints;
        if (!fp.empty()) {
            json jf = json::array();
            for (const FaceInfo& f : fp)
                jf.push_back({{"area_mm2", f.area}, {"centroid", {f.centroid[0], f.centroid[1], f.centroid[2]}}, {"normal", {f.normal[0], f.normal[1], f.normal[2]}}});
            ji["face_fingerprints"] = jf;
        }
        j["items"].push_back(ji);
    }
    const OptSettings& o = s.settings;
    j["settings"] = {{"volfrac", o.volfrac}, {"rmin_mm", o.rmin}, {"optimizer", o.optimizer == OptimizerKind::MMA ? "mma" : "oc"},
                     {"max_iter", o.maxIter}, {"penal_end", o.penalEnd}, {"beta_max", o.betaMax}, {"move", o.move},
                     {"tol_change", o.tolChange}, {"tol_objective", o.tolObjective}, {"solver_rtol", o.solverRtol},
                     {"stress_constraint", o.stressConstraint}, {"stress_limit_MPa", o.stressLimit}, {"stress_p", o.stressP},
                     {"stress_q", o.stressQ}, {"stress_exclude_keep_solid", o.stressExcludeSolid},
                     {"formulation", o.formulation == Formulation::MinVolume ? "min_volume" : "min_compliance"},
                     {"compliance_limit_Nmm", o.complianceLimit}, {"partial_volume", o.partialVolume}, {"overhang_dir", o.overhangDir},
                     {"robust", o.robust}};
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << j.dump(2) << '\n';
}

Setup loadSetup(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    const json j = json::parse(f);
    if (j.value("format", "") != "topopt-setup-1") throw std::runtime_error("not a topopt setup file: " + path);
    Setup s;
    s.geometryPath = j.at("geometry");
    {
        const std::filesystem::path geo(s.geometryPath);
        if (geo.is_relative()) s.geometryPath = (std::filesystem::path(path).parent_path() / geo).lexically_normal().string();
    }
    s.faceAngleDeg = j.value("face_angle_deg", 30.0);
    s.voxelSize = j.at("voxel_size_mm");
    const json& jm = j.at("material");
    s.material.name = jm.value("name", "custom");
    s.material.E = jm.at("E_MPa"); s.material.nu = jm.at("nu"); s.material.yield = jm.value("yield_MPa", 0.0);
    s.material.density = jm.value("density_g_cm3", 0.0);
    s.material.yieldZ = jm.value("yield_across_layers_MPa", 0.0); s.material.shearZ = jm.value("interlayer_shear_MPa", 0.0);
    s.material.printWall = jm.value("print_wall_mm", Material{}.printWall); s.material.printInfill = jm.value("print_infill", Material{}.printInfill);
    for (const json& jc : j.at("load_cases")) s.cases.push_back(LoadCaseDef{jc.value("name", "Load case"), jc.value("weight", 1.0), jc.value("enabled", true)});
    for (const json& ji : j.at("items")) {
        SetupItem it;
        const std::string k = ji.at("kind");
        it.kind = k == "support" ? ItemKind::Support : k == "force" ? ItemKind::Force : k == "pressure" ? ItemKind::Pressure : k == "keep_solid" ? ItemKind::KeepSolid : ItemKind::KeepVoid;
        it.pressure = ji.value("pressure_MPa", 0.0);
        it.faces = ji.at("faces").get<std::vector<uint32_t>>();
        it.loadCase = ji.value("load_case", 0);
        if (ji.contains("fix")) for (int a = 0; a < 3; ++a) it.fix[a] = ji["fix"][a];
        if (ji.contains("force_N")) for (int a = 0; a < 3; ++a) it.force[a] = ji["force_N"][a];
        it.depth = ji.value("depth_mm", 2.0);
        if (ji.contains("face_fingerprints") && ji["face_fingerprints"].size() == it.faces.size())
            for (const json& jf : ji["face_fingerprints"]) {
                FaceInfo f;
                f.area = jf.value("area_mm2", 0.0);
                for (int a = 0; a < 3; ++a) { f.centroid[a] = jf["centroid"][a]; f.normal[a] = jf["normal"][a]; }
                it.fingerprints.push_back(f);
            }
        s.items.push_back(it);
    }
    const json jo = j.value("settings", json::object());
    OptSettings& o = s.settings;
    o.volfrac = jo.value("volfrac", o.volfrac);
    o.rmin = jo.value("rmin_mm", o.rmin);
    o.optimizer = jo.value("optimizer", std::string("mma")) == "oc" ? OptimizerKind::OC : OptimizerKind::MMA;
    o.maxIter = jo.value("max_iter", o.maxIter);
    o.penalEnd = jo.value("penal_end", o.penalEnd);
    o.betaMax = jo.value("beta_max", o.betaMax);
    o.move = jo.value("move", o.move);
    o.tolChange = jo.value("tol_change", o.tolChange);
    o.tolObjective = jo.value("tol_objective", o.tolObjective);
    o.solverRtol = jo.value("solver_rtol", o.solverRtol);
    o.stressConstraint = jo.value("stress_constraint", o.stressConstraint);
    o.stressLimit = jo.value("stress_limit_MPa", o.stressLimit);
    o.stressP = jo.value("stress_p", o.stressP);
    o.stressQ = jo.value("stress_q", o.stressQ);
    o.stressExcludeSolid = jo.value("stress_exclude_keep_solid", o.stressExcludeSolid);
    o.formulation = jo.value("formulation", std::string("min_compliance")) == "min_volume" ? Formulation::MinVolume : Formulation::MinCompliance;
    o.complianceLimit = jo.value("compliance_limit_Nmm", o.complianceLimit);
    o.overhangDir = jo.value("overhang_dir", o.overhangDir);
    o.robust = jo.value("robust", o.robust);
    o.partialVolume = jo.value("partial_volume", o.partialVolume);
    return s;
}

std::vector<std::string> rematchFaces(Setup& s, const TriMesh& mesh) {
    std::vector<std::string> msgs;
    const std::vector<FaceInfo> infos = faceInfos(mesh);
    double lo[3], hi[3];
    mesh.bounds(lo, hi);
    const double size = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
    auto matches = [&](const FaceInfo& a, const FaceInfo& b) {
        if (!(a.area > 0) || !(b.area > 0) || std::abs(a.area / b.area - 1) > 0.01) return false;
        double dc = 0, dn = 0;
        for (int k = 0; k < 3; ++k) { dc += (a.centroid[k] - b.centroid[k]) * (a.centroid[k] - b.centroid[k]); dn += (a.normal[k] - b.normal[k]) * (a.normal[k] - b.normal[k]); }
        return std::sqrt(dc) <= 1e-3 * size && std::sqrt(dn) <= 0.01;
    };
    const char* kindName[5] = {"support", "force", "keep-solid region", "keep-void region", "pressure"};
    for (size_t q = 0; q < s.items.size(); ++q) {
        SetupItem& it = s.items[q];
        if (it.fingerprints.size() != it.faces.size()) continue;
        std::vector<uint32_t> faces;
        std::vector<FaceInfo> fps;
        for (size_t k = 0; k < it.faces.size(); ++k) {
            const uint32_t f = it.faces[k];
            const FaceInfo& want = it.fingerprints[k];
            if (f < infos.size() && matches(infos[f], want)) { faces.push_back(f); fps.push_back(want); continue; }
            long long found = -1;
            for (size_t g = 0; g < infos.size() && found < 0; ++g)
                if (matches(infos[g], want)) found = (long long)g;
            char buf[300];
            if (found >= 0) {
                std::snprintf(buf, sizeof buf, "The geometry's face order has changed: %s %zu now uses face %lld instead of face %u (same area and position).",
                              kindName[int(it.kind)], q + 1, found, f);
                faces.push_back(uint32_t(found));
                fps.push_back(want);
            } else {
                std::snprintf(buf, sizeof buf, "Face %u of %s %zu (area %.4g mm^2 at (%.4g, %.4g, %.4g) mm) is not in the geometry any more; it was removed from the selection. Re-select it.",
                              f, kindName[int(it.kind)], q + 1, want.area, want.centroid[0], want.centroid[1], want.centroid[2]);
            }
            msgs.push_back(buf);
        }
        it.faces = std::move(faces);
        it.fingerprints = std::move(fps);
    }
    return msgs;
}

TriMesh loadSetupGeometry(const Setup& setup) {
    TriMesh m = loadMesh(setup.geometryPath);
    if (m.face.size() != m.tris.size() || m.numFaces == 0) groupFacesByAngle(m, setup.faceAngleDeg);
    return m;
}

} // namespace topopt
