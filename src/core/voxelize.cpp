#include "voxelize.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace topopt {

Grid voxelGridFor(const TriMesh& mesh, const VoxelizeOptions& opt, int* padPower) {
    if (mesh.tris.empty()) throw std::runtime_error("voxelize: empty mesh");
    double lo[3], hi[3];
    mesh.bounds(lo, hi);
    return voxelGridForBox(lo, hi, opt, padPower);
}

Grid voxelGridForBox(const double lo[3], const double hi[3], const VoxelizeOptions& opt, int* padPower) {
    if (!(opt.h > 0)) throw std::runtime_error("voxelize: voxel size must be positive");
    long long raw[3];
    int minDim = 1 << 30;
    for (int a = 0; a < 3; ++a) {
        raw[a] = std::max<long long>(1, (long long)std::ceil((hi[a] - lo[a]) / opt.h - 1e-9));
        if (raw[a] > 4096) throw std::runtime_error("voxelize: more than 4096 voxels along one axis; increase the voxel size");
        minDim = std::min(minDim, int(raw[a]));
    }
    // Pad to a multiple of 2^k so the multigrid hierarchy can coarsen k times.
    // k is limited by the thinnest direction (a coarse level needs >= 1 voxel there).
    int kMax = 0;
    while (kMax < opt.maxPadPower && (2 << kMax) <= std::max(minDim, 2)) ++kMax;
    // Padding costs memory (the bracket-shaped sample grows 64 % at a multiple of 32), so take
    // the smallest k whose coarsest level is cheap to factorize on the CPU (<= ~3000 DOFs).
    int k = kMax;
    for (int t = 0; t <= kMax; ++t) {
        const long long mt = 1LL << t;
        long long dofs = 3;
        for (int a = 0; a < 3; ++a) dofs *= (raw[a] + mt - 1) / mt + 1;
        if (dofs <= 3000) { k = t; break; }
    }
    const int mult = 1 << k;
    Grid g;
    g.h = opt.h;
    int n[3];
    for (int a = 0; a < 3; ++a) {
        n[a] = int((raw[a] + mult - 1) / mult) * mult;
        // Centre the part in the padded box.
        g.origin[a] = 0.5 * (lo[a] + hi[a]) - 0.5 * n[a] * opt.h;
    }
    g.nx = n[0]; g.ny = n[1]; g.nz = n[2];
    if (padPower) *padPower = k;
    return g;
}

namespace {

struct Crossing {
    uint32_t col;  // column index in the plane perpendicular to the ray
    float sign;    // +1 entering the solid, -1 leaving (ray travels in +axis direction)
    double t;      // coordinate along the ray axis [mm]
};

} // namespace

VoxelizeResult voxelize(const TriMesh& mesh, const VoxelizeOptions& opt) {
    int pad = 0;
    const Grid grid = voxelGridFor(mesh, opt, &pad);
    VoxelizeResult res = voxelizeOnGrid(mesh, grid);
    res.padPower = pad;
    if (res.inside == 0) throw std::runtime_error("voxelize: no voxel centre lies inside the part; decrease the voxel size");
    return res;
}

VoxelizeResult voxelizeOnGrid(const TriMesh& mesh, const Grid& grid) {
    VoxelizeResult res;
    res.grid = grid;
    const Grid& g = res.grid;
    const size_t ne = g.numElems();
    std::vector<uint8_t> votes;
    voxelVotes(mesh, g, nullptr, votes);
    res.cls.assign(ne, Outside);
    for (size_t e = 0; e < ne; ++e) {
        if (votes[e] >= 2) { res.cls[e] = Design; ++res.inside; }
        if (votes[e] == 1 || votes[e] == 2) ++res.disagreements;
    }
    res.meshVolume = mesh.signedVolume();
    res.voxelVolume = double(res.inside) * g.h * g.h * g.h;
    return res;
}

void voxelVotes(const TriMesh& mesh, const Grid& g, const std::vector<uint32_t>* const triSubset[3], std::vector<uint8_t>& votes) {
    const int n[3] = {g.nx, g.ny, g.nz};
    votes.assign(g.numElems(), 0);

    // Sample points are voxel centres moved by a tiny irrational-ish fraction of h, so a ray
    // never passes exactly through a mesh vertex or along an edge of axis-aligned geometry.
    const double jitter[3] = {1.3e-5 * g.h, 2.9e-5 * g.h, 4.7e-5 * g.h};

    std::vector<Crossing> cross;
    for (int axis = 0; axis < 3; ++axis) {
        const int ua = (axis + 1) % 3, va = (axis + 2) % 3;
        const int nu = n[ua], nv = n[va];
        cross.clear();
        const size_t nt = triSubset ? triSubset[axis]->size() : mesh.tris.size();
        for (size_t ti = 0; ti < nt; ++ti) {
            const auto& tri = mesh.tris[triSubset ? (*triSubset[axis])[ti] : ti];
            const double* p0 = mesh.verts[tri[0]].data();
            const double* p1 = mesh.verts[tri[1]].data();
            const double* p2 = mesh.verts[tri[2]].data();
            // Projected (u,v) coordinates in voxel units relative to the first sample point.
            auto toU = [&](const double* p) { return (p[ua] - g.origin[ua] - jitter[ua]) / g.h - 0.5; };
            auto toV = [&](const double* p) { return (p[va] - g.origin[va] - jitter[va]) / g.h - 0.5; };
            const double u0 = toU(p0), v0 = toV(p0), u1 = toU(p1), v1 = toV(p1), u2 = toU(p2), v2 = toV(p2);
            const double area2 = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0); // > 0: normal has a +axis component
            if (area2 == 0.0) continue; // triangle parallel to the ray
            const int iu0 = std::max(0, int(std::ceil(std::min({u0, u1, u2})))), iu1 = std::min(nu - 1, int(std::floor(std::max({u0, u1, u2}))));
            const int iv0 = std::max(0, int(std::ceil(std::min({v0, v1, v2})))), iv1 = std::min(nv - 1, int(std::floor(std::max({v0, v1, v2}))));
            const float sign = area2 > 0 ? -1.0f : 1.0f; // outward normal along +axis: the ray is leaving
            for (int iv = iv0; iv <= iv1; ++iv)
                for (int iu = iu0; iu <= iu1; ++iu) {
                    // Barycentric coordinates of the sample point (edge functions).
                    const double w0 = ((u1 - iu) * (v2 - iv) - (u2 - iu) * (v1 - iv)) / area2;
                    const double w1 = ((u2 - iu) * (v0 - iv) - (u0 - iu) * (v2 - iv)) / area2;
                    const double w2 = 1.0 - w0 - w1;
                    if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                    cross.push_back(Crossing{uint32_t(iu + nu * iv), sign, w0 * p0[axis] + w1 * p1[axis] + w2 * p2[axis]});
                }
        }
        std::sort(cross.begin(), cross.end(), [](const Crossing& a, const Crossing& b) { return a.col != b.col ? a.col < b.col : a.t < b.t; });

        size_t q = 0;
        while (q < cross.size()) {
            const uint32_t col = cross[q].col;
            size_t qe = q;
            while (qe < cross.size() && cross[qe].col == col) ++qe;
            const int iu = int(col % nu), iv = int(col / nu);
            int idx[3];
            idx[ua] = iu; idx[va] = iv;
            int winding = 0;
            size_t c = q;
            for (int i = 0; i < n[axis]; ++i) {
                const double centre = g.origin[axis] + (i + 0.5) * g.h + jitter[axis];
                while (c < qe && cross[c].t < centre) { winding += cross[c].sign > 0 ? 1 : -1; ++c; }
                if (winding != 0) {
                    idx[axis] = i;
                    ++votes[g.elem(idx[0], idx[1], idx[2])];
                } else if (c == qe) {
                    break; // past the last crossing with zero winding: outside from here on
                }
            }
            q = qe;
        }
    }
}

size_t estimateGpuBytes(const Grid& g, int loadCases, const std::vector<uint8_t>* cls, size_t partVoxels, int mmaConstraints) {
    const double gridNodes = double(g.numNodes()), gridElems = double(g.numElems());
    double elems = gridElems, nodes = gridNodes;
    if (cls && cls->size() == g.numElems()) {
        std::vector<uint8_t> on(g.numNodes(), 0);
        elems = 0;
        for (int k = 0; k < g.nz; ++k)
            for (int j = 0; j < g.ny; ++j)
                for (int i = 0; i < g.nx; ++i) {
                    if ((*cls)[g.elem(i, j, k)] == Outside) continue;
                    elems += 1;
                    for (int m = 0; m < 8; ++m) on[g.elemNode(i, j, k, m)] = 1;
                }
        nodes = 0;
        for (uint8_t v : on) nodes += v;
    } else if (partVoxels > 0) {
        // Nodes of a voxel set: about one per voxel plus a surface layer; for a compact part of
        // N voxels the surface is ~ 6 N^(2/3) voxel faces. Upper-bounded by the grid.
        elems = std::min(gridElems, double(partVoxels));
        nodes = std::min(gridNodes, elems + 3.0 * std::pow(elems, 2.0 / 3.0) * 4.0);
    }
    const bool sparse = elems < gridElems;
    // Fine level, per stored node: double r, p, q (72 B) + float rf, z, mg residual, mg direction
    // (48 B) + inverse diagonal (4 B) + effective mask (1 B); per load case double u and f (48 B).
    // Per grid node: user mask (1 B). Per stored voxel: 8 float design fields + modulus (36 B) +
    // class (1 B). Maps (only when not everything is stored): 4 B per grid node and grid voxel,
    // 4 B per stored node and voxel.
    double fine = nodes * (72.0 + 48.0 + 4.0 + 1.0 + 48.0 * std::max(1, loadCases)) + gridNodes + elems * 37.0;
    if (sparse) fine += 4.0 * (gridNodes + gridElems + nodes + elems);
    // Coarse levels (float x, b, r, d + masks + moduli + maps) add roughly 1/7 of that.
    const double coarse = (nodes * (48.0 + 6.0) + elems * 4.0 + (sparse ? 4.0 * (gridNodes + gridElems + nodes + elems) : 0.0) + gridNodes) / 7.0;
    const double mma = elems * 8.0 * (15.0 + 2.0 * std::max(1, mmaConstraints));
    return size_t(fine + coarse + mma);
}

Problem makeProblem(const VoxelizeResult& vox, const Material& material) {
    Problem p;
    p.grid = vox.grid;
    p.material = material;
    p.cls = vox.cls;
    return p;
}

} // namespace topopt
