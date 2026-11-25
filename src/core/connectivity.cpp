#include "connectivity.h"
#include "problem.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace topopt {

FloatingReport findFloating(const Grid& g, const std::vector<uint8_t>& cls, const std::vector<float>& rho, double threshold,
                            std::vector<uint8_t>* mask) {
    const size_t ne = g.numElems();
    auto material = [&](size_t e) { return cls[e] == Solid || (cls[e] == Design && double(rho[e]) >= threshold); };
    std::vector<int32_t> lab(ne, -1);
    std::vector<size_t> stack;
    std::vector<size_t> solidCount;
    FloatingReport r;
    for (size_t e0 = 0; e0 < ne; ++e0) {
        if (lab[e0] >= 0 || !material(e0)) continue;
        const int32_t id = int32_t(solidCount.size());
        solidCount.push_back(0);
        lab[e0] = id;
        stack.push_back(e0);
        while (!stack.empty()) {
            const size_t e = stack.back();
            stack.pop_back();
            if (cls[e] == Solid) ++solidCount[id];
            const int i = int(e % g.nx), j = int((e / g.nx) % g.ny), k = int(e / (size_t(g.nx) * g.ny));
            const int nb[6][3] = {{i - 1, j, k}, {i + 1, j, k}, {i, j - 1, k}, {i, j + 1, k}, {i, j, k - 1}, {i, j, k + 1}};
            for (const auto& q : nb) {
                if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= g.nx || q[1] >= g.ny || q[2] >= g.nz) continue;
                const size_t f = g.elem(q[0], q[1], q[2]);
                if (lab[f] >= 0 || !material(f)) continue;
                lab[f] = id;
                stack.push_back(f);
            }
        }
    }
    r.pieces = solidCount.size();
    size_t withSolid = 0;
    for (size_t c : solidCount) if (c > 0) ++withSolid;
    r.detachedFeaturePieces = withSolid > 0 ? withSolid - 1 : 0;
    for (size_t c : solidCount) if (c == 0) ++r.floatingPieces;
    if (mask) mask->assign(ne, 0);
    for (size_t e = 0; e < ne; ++e)
        if (lab[e] >= 0 && solidCount[lab[e]] == 0 && cls[e] == Design) {
            ++r.floatingVoxels;
            if (mask) (*mask)[e] = 1;
        }
    return r;
}

size_t dropSmallPieces(TriMesh& mesh, double minVolume, double* removedVolume, size_t* keptExtra) {
    if (removedVolume) *removedVolume = 0;
    if (keptExtra) *keptExtra = 0;
    const size_t nv = mesh.verts.size(), nt = mesh.tris.size();
    if (nt == 0) return 0;
    std::vector<uint32_t> parent(nv);
    std::iota(parent.begin(), parent.end(), 0u);
    auto find = [&](uint32_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    for (const auto& t : mesh.tris)
        for (int k = 1; k < 3; ++k) {
            const uint32_t a = find(t[0]), b = find(t[k]);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    // Volume per piece (divergence theorem).
    std::vector<double> vol(nv, 0.0);
    for (const auto& t : mesh.tris) {
        const auto& a = mesh.verts[t[0]], &b = mesh.verts[t[1]], &c = mesh.verts[t[2]];
        const double v = (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0;
        vol[find(t[0])] += v;
    }
    uint32_t largest = find(mesh.tris[0][0]);
    for (uint32_t v = 0; v < nv; ++v) if (find(v) == v && std::abs(vol[v]) > std::abs(vol[largest])) largest = v;
    largest = find(largest);
    std::vector<uint8_t> drop(nv, 0);
    // Pieces are roots that own triangles (vertices left unused by an earlier pass are not pieces).
    std::vector<uint8_t> owns(nv, 0);
    for (const auto& t : mesh.tris) owns[find(t[0])] = 1;
    for (uint32_t v = 0; v < nv; ++v) {
        if (find(v) != v || v == largest || !owns[v]) continue;
        if (std::abs(vol[v]) < minVolume) {
            drop[v] = 1;
            if (removedVolume) *removedVolume += std::abs(vol[v]);
        } else if (keptExtra) {
            ++*keptExtra;
        }
    }
    // Only roots that own triangles count as pieces; isolated vertices have zero volume and no
    // triangles, so they never reach the output anyway. Recount dropped pieces over triangles.
    std::vector<uint8_t> seen(nv, 0);
    size_t droppedPieces = 0;
    std::vector<std::array<uint32_t, 3>> keep;
    keep.reserve(nt);
    std::vector<uint32_t> keepFace;
    for (size_t t = 0; t < nt; ++t) {
        const uint32_t root = find(mesh.tris[t][0]);
        if (drop[root]) {
            if (!seen[root]) { seen[root] = 1; ++droppedPieces; }
            continue;
        }
        keep.push_back(mesh.tris[t]);
        if (mesh.face.size() == nt) keepFace.push_back(mesh.face[t]);
    }
    mesh.tris.swap(keep);
    if (mesh.face.size() == nt) mesh.face.swap(keepFace);
    return droppedPieces;
}

} // namespace topopt
