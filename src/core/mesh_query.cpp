#include "mesh_query.h"
#include "voxelize.h"
#include "problem.h"
#include "parallel.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace topopt {

namespace {

struct V3 { double x, y, z; };
inline V3 operator-(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator+(const V3& a, const V3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator*(double s, const V3& a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Closest point on triangle (a,b,c) to p: Voronoi-region case analysis
// (Ericson, "Real-Time Collision Detection", section 5.1.5).
V3 closestOnTriangle(const V3& p, const V3& a, const V3& b, const V3& c) {
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    const V3 bp = p - b;
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + (d1 / (d1 - d3)) * ab;
    const V3 cp = p - c;
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + (d2 / (d2 - d6)) * ac;
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
    const double denom = 1.0 / (va + vb + vc);
    return a + (vb * denom) * ab + (vc * denom) * ac;
}

inline V3 vert(const TriMesh& m, uint32_t i) { return {m.verts[i][0], m.verts[i][1], m.verts[i][2]}; }

} // namespace

MeshDistance::MeshDistance(const TriMesh& mesh, double cell) : mesh_(mesh) {
    if (mesh.tris.empty()) throw std::runtime_error("MeshDistance: empty mesh");
    double lo[3], hi[3];
    mesh.bounds(lo, hi);
    // Keep the bin count bounded for very fine queries on large parts.
    const double ext = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    cell_ = std::max(cell, ext / 256.0);
    for (int a = 0; a < 3; ++a) {
        lo_[a] = lo[a] - cell_;
        dims_[a] = int(std::ceil((hi[a] - lo[a]) / cell_)) + 3;
    }
    const size_t nb = size_t(dims_[0]) * dims_[1] * dims_[2];
    binStart_.assign(nb + 1, 0);
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<uint32_t> fill;
        if (pass == 1) {
            for (size_t b = 0; b < nb; ++b) binStart_[b + 1] += binStart_[b];
            binTris_.resize(binStart_[nb]);
            fill.assign(binStart_.begin(), binStart_.end() - 1);
        }
        for (size_t t = 0; t < mesh.tris.size(); ++t) {
            int blo[3], bhi[3];
            for (int a = 0; a < 3; ++a) {
                double mn = 1e300, mx = -1e300;
                for (int k = 0; k < 3; ++k) { mn = std::min(mn, mesh.verts[mesh.tris[t][k]][a]); mx = std::max(mx, mesh.verts[mesh.tris[t][k]][a]); }
                blo[a] = std::clamp(int((mn - lo_[a]) / cell_), 0, dims_[a] - 1);
                bhi[a] = std::clamp(int((mx - lo_[a]) / cell_), 0, dims_[a] - 1);
            }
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

bool MeshDistance::closest(const double p[3], double maxDist, double q[3], double* dist) const {
    int blo[3], bhi[3];
    for (int a = 0; a < 3; ++a) {
        if (p[a] + maxDist < lo_[a] || p[a] - maxDist > lo_[a] + dims_[a] * cell_) return false;
        blo[a] = std::clamp(int(std::floor((p[a] - maxDist - lo_[a]) / cell_)), 0, dims_[a] - 1);
        bhi[a] = std::clamp(int(std::floor((p[a] + maxDist - lo_[a]) / cell_)), 0, dims_[a] - 1);
    }
    const V3 pp = {p[0], p[1], p[2]};
    double best = maxDist * maxDist;
    bool found = false;
    V3 bq{0, 0, 0};
    for (int z = blo[2]; z <= bhi[2]; ++z)
        for (int y = blo[1]; y <= bhi[1]; ++y)
            for (int x = blo[0]; x <= bhi[0]; ++x) {
                const size_t b = size_t(x) + size_t(dims_[0]) * (size_t(y) + size_t(dims_[1]) * z);
                for (uint32_t k = binStart_[b]; k < binStart_[b + 1]; ++k) {
                    const auto& t = mesh_.tris[binTris_[k]];
                    const V3 c = closestOnTriangle(pp, vert(mesh_, t[0]), vert(mesh_, t[1]), vert(mesh_, t[2]));
                    const V3 d = c - pp;
                    const double d2 = dot(d, d);
                    if (d2 <= best) { best = d2; bq = c; found = true; }
                }
            }
    if (!found) return false;
    q[0] = bq.x; q[1] = bq.y; q[2] = bq.z;
    if (dist) *dist = std::sqrt(best);
    return true;
}

std::vector<float> voxelFill(const TriMesh& mesh, const Grid& g, int sub, FillStats* stats) {
    sub = std::max(1, sub);
    const size_t ne = g.numElems();
    // 1. Voxel centres. A voxel whose centre is farther than half its diagonal from the
    //    surface lies entirely on one side of it: its fraction is exactly 0 or 1.
    std::vector<uint8_t> votes;
    voxelVotes(mesh, g, nullptr, votes);
    std::vector<float> fill(ne);
    for (size_t e = 0; e < ne; ++e) fill[e] = votes[e] >= 2 ? 1.0f : 0.0f;
    const MeshDistance md(mesh, 2.0 * g.h);
    const double reach = 0.8661 * g.h; // half the voxel diagonal, sqrt(3)/2 h, rounded up
    std::vector<uint8_t> boundary(ne, 0);
    parallelFor(ne, parallelThreads(ne), [&](size_t b, size_t e1, int) {
        for (size_t e = b; e < e1; ++e) {
            const int i = int(e % g.nx), j = int((e / g.nx) % g.ny), k = int(e / (size_t(g.nx) * g.ny));
            const double c[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
            double q[3];
            if (md.closest(c, reach, q)) boundary[e] = 1;
        }
    });
    size_t nb = 0;
    for (uint8_t b : boundary) nb += b;

    // 2. Supersample the boundary voxels, block by block (C^3 voxels per block). Rays along
    //    axis a in a block only need the triangles whose projection overlaps the block's
    //    footprint in the plane perpendicular to a: bin triangles by that footprint.
    const int C = 16;
    const int nbk[3] = {(g.nx + C - 1) / C, (g.ny + C - 1) / C, (g.nz + C - 1) / C};
    std::vector<std::vector<uint32_t>> bins[3];
    for (int a = 0; a < 3; ++a) {
        const int ua = (a + 1) % 3, va = (a + 2) % 3;
        bins[a].assign(size_t(nbk[ua]) * nbk[va], {});
        const double pad = g.h; // generous: the voxelizer does its own exact overlap test
        for (size_t t = 0; t < mesh.tris.size(); ++t) {
            double mn[2] = {1e300, 1e300}, mx[2] = {-1e300, -1e300};
            for (int m = 0; m < 3; ++m) {
                const auto& v = mesh.verts[mesh.tris[t][m]];
                mn[0] = std::min(mn[0], v[ua]); mx[0] = std::max(mx[0], v[ua]);
                mn[1] = std::min(mn[1], v[va]); mx[1] = std::max(mx[1], v[va]);
            }
            const int b0u = std::clamp(int(std::floor((mn[0] - pad - g.origin[ua]) / (C * g.h))), 0, nbk[ua] - 1);
            const int b1u = std::clamp(int(std::floor((mx[0] + pad - g.origin[ua]) / (C * g.h))), 0, nbk[ua] - 1);
            const int b0v = std::clamp(int(std::floor((mn[1] - pad - g.origin[va]) / (C * g.h))), 0, nbk[va] - 1);
            const int b1v = std::clamp(int(std::floor((mx[1] + pad - g.origin[va]) / (C * g.h))), 0, nbk[va] - 1);
            for (int bv = b0v; bv <= b1v; ++bv)
                for (int bu = b0u; bu <= b1u; ++bu) bins[a][size_t(bu) + size_t(nbk[ua]) * bv].push_back(uint32_t(t));
        }
    }
    std::vector<int> blocks;
    for (int bz = 0; bz < nbk[2]; ++bz)
        for (int by = 0; by < nbk[1]; ++by)
            for (int bx = 0; bx < nbk[0]; ++bx) {
                bool any = false;
                for (int k = bz * C; k < std::min(g.nz, (bz + 1) * C) && !any; ++k)
                    for (int j = by * C; j < std::min(g.ny, (by + 1) * C) && !any; ++j)
                        for (int i = bx * C; i < std::min(g.nx, (bx + 1) * C); ++i)
                            if (boundary[g.elem(i, j, k)]) { any = true; break; }
                if (any) blocks.push_back(bx + nbk[0] * (by + nbk[1] * bz));
            }
    const float w = 1.0f / float(sub * sub * sub);
    const int hw = int(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 16u));
    const int threads = int(std::min<size_t>(blocks.size(), size_t(hw)));
    parallelFor(blocks.size(), threads, [&](size_t b0, size_t b1, int) {
        std::vector<uint8_t> fv;
        const int gn[3] = {g.nx, g.ny, g.nz};
        for (size_t bi = b0; bi < b1; ++bi) {
            const int bl = blocks[bi];
            const int bc[3] = {bl % nbk[0], (bl / nbk[0]) % nbk[1], bl / (nbk[0] * nbk[1])};
            int lo[3], cnt[3];
            Grid fine;
            for (int a = 0; a < 3; ++a) {
                lo[a] = bc[a] * C;
                cnt[a] = std::min(gn[a], lo[a] + C) - lo[a];
                fine.origin[a] = g.origin[a] + lo[a] * g.h;
            }
            fine.nx = cnt[0] * sub; fine.ny = cnt[1] * sub; fine.nz = cnt[2] * sub;
            fine.h = g.h / sub;
            const std::vector<uint32_t>* subset[3];
            for (int a = 0; a < 3; ++a) {
                const int ua = (a + 1) % 3, va = (a + 2) % 3;
                subset[a] = &bins[a][size_t(bc[ua]) + size_t(nbk[ua]) * bc[va]];
            }
            voxelVotes(mesh, fine, subset, fv);
            for (int k = 0; k < cnt[2]; ++k)
                for (int j = 0; j < cnt[1]; ++j)
                    for (int i = 0; i < cnt[0]; ++i) {
                        const size_t e = g.elem(lo[0] + i, lo[1] + j, lo[2] + k);
                        if (!boundary[e]) continue;
                        int in = 0;
                        for (int kk = 0; kk < sub; ++kk)
                            for (int jj = 0; jj < sub; ++jj) {
                                const size_t row = fine.elem(i * sub, j * sub + jj, k * sub + kk);
                                for (int ii = 0; ii < sub; ++ii) in += fv[row + ii] >= 2;
                            }
                        fill[e] = std::min(1.0f, float(in) * w);
                    }
        }
    });
    if (stats) { stats->sub = sub; stats->boundaryVoxels = nb; stats->blocks = blocks.size(); }
    return fill;
}

std::vector<float> voxelFillDense(const TriMesh& mesh, const Grid& g, int sub) {
    // Limit the number of sample points (one byte each, twice, in the voxelizer).
    while (sub > 1 && double(g.numElems()) * sub * sub * sub > 3.0e8) --sub;
    Grid fine = g;
    fine.nx = g.nx * sub; fine.ny = g.ny * sub; fine.nz = g.nz * sub;
    fine.h = g.h / sub;
    const VoxelizeResult v = voxelizeOnGrid(mesh, fine);
    std::vector<float> fill(g.numElems(), 0.0f);
    const float w = 1.0f / float(sub * sub * sub);
    for (int k = 0; k < fine.nz; ++k)
        for (int j = 0; j < fine.ny; ++j) {
            const size_t rowCoarse = size_t(g.nx) * (size_t(j / sub) + size_t(g.ny) * size_t(k / sub));
            const size_t rowFine = size_t(fine.nx) * (size_t(j) + size_t(fine.ny) * size_t(k));
            for (int i = 0; i < fine.nx; ++i)
                if (v.cls[rowFine + i] != Outside) fill[rowCoarse + i / sub] += w;
        }
    for (float& f : fill) f = std::min(f, 1.0f);
    return fill;
}

void applyPartialVolume(Problem& p, const TriMesh& mesh, int sub) {
    const std::vector<float> f = voxelFill(mesh, p.grid, sub);
    p.fill.assign(f.size(), 0.0f);
    for (size_t e = 0; e < f.size(); ++e) {
        if (p.cls[e] == Outside && f[e] > 0) p.cls[e] = Design;
        if (p.cls[e] != Outside) p.fill[e] = std::max(f[e], 1.0f / 512.0f);
    }
}

std::vector<float> insideRamp(const TriMesh& mesh, const Grid& g) {
    const VoxelizeResult v = voxelizeOnGrid(mesh, g); // sign: is the voxel centre inside?
    const MeshDistance md(mesh, 2.0 * g.h);
    std::vector<float> ramp(g.numElems());
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                const bool in = v.cls[e] != Outside;
                const double c[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
                double q[3], d;
                if (md.closest(c, 1.01 * g.h, q, &d)) ramp[e] = float(std::clamp(0.5 + (in ? d : -d) / (2.0 * g.h), 0.0, 1.0));
                else ramp[e] = in ? 1.0f : 0.0f;
            }
    return ramp;
}

} // namespace topopt
