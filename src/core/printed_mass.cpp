#include "printed_mass.h"
#include "mesh_query.h"
#include "voxelize.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace topopt {

namespace {

// Squared Euclidean distance transform of one line (Felzenszwalb and Huttenlocher, 2012):
// d[p] = min over q of (p - q)^2 + f[q].
void edt1d(const float* f, float* d, int n, std::vector<int>& v, std::vector<float>& z) {
    const float inf = 1e20f;
    v.resize(n);
    z.resize(n + 1);
    int k = 0;
    v[0] = 0;
    z[0] = -inf;
    z[1] = inf;
    for (int q = 1; q < n; ++q) {
        float s;
        while (true) {
            const int p = v[k];
            s = ((f[q] + float(q) * q) - (f[p] + float(p) * p)) / (2.0f * (q - p));
            if (s <= z[k] && k > 0) { --k; continue; }
            break;
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = inf;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        const float dq = float(q - v[k]);
        d[q] = dq * dq + f[v[k]];
    }
}

} // namespace

PrintedVolume printedVolume(const TriMesh& mesh, const PrintSettings& ps, size_t maxCells) {
    const auto t0 = std::chrono::steady_clock::now();
    PrintedVolume r;
    r.solid = mesh.signedVolume();
    if (mesh.tris.empty() || r.solid <= 0) return r;
    const double wall = std::max(ps.wall, 0.0), infill = std::clamp(ps.infill, 0.0, 1.0);
    double lo[3], hi[3];
    mesh.bounds(lo, hi);
    double ext[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    // Three samples per wall thickness (four changed the test results by under 0.3 % and took 2.5x as
    // long on a 317k-triangle bracket); coarser for a large part.
    double s = wall > 0 ? wall / 3 : std::max({ext[0], ext[1], ext[2]}) / 200;
    const double cubeRoot = std::cbrt((ext[0] + 2 * s) * (ext[1] + 2 * s) * (ext[2] + 2 * s) / double(maxCells));
    s = std::max(s, cubeRoot);
    r.sample = s;

    // Grid with at least one outside sample around the part.
    Grid g;
    g.h = s;
    int n[3];
    for (int a = 0; a < 3; ++a) {
        n[a] = int(std::ceil(ext[a] / s)) + 2;
        g.origin[a] = 0.5 * (lo[a] + hi[a]) - 0.5 * n[a] * s;
    }
    g.nx = n[0]; g.ny = n[1]; g.nz = n[2];
    const VoxelizeResult vox = voxelizeOnGrid(mesh, g);
    if (vox.inside == 0) return r;

    // Squared distance (in samples) from every sample to the nearest outside sample.
    const float inf = 1e20f;
    std::vector<float> dist(g.numElems());
    for (size_t e = 0; e < dist.size(); ++e) dist[e] = vox.cls[e] == uint8_t(Outside) ? 0.0f : inf;
    std::vector<float> fin, fout;
    std::vector<int> v;
    std::vector<float> z;
    const size_t stride[3] = {1, size_t(g.nx), size_t(g.nx) * g.ny};
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        fin.resize(n[a]);
        fout.resize(n[a]);
        for (int j = 0; j < n[c]; ++j)
            for (int i = 0; i < n[b]; ++i) {
                const size_t base = size_t(i) * stride[b] + size_t(j) * stride[c];
                for (int q = 0; q < n[a]; ++q) fin[q] = dist[base + q * stride[a]];
                edt1d(fin.data(), fout.data(), n[a], v, z);
                for (int q = 0; q < n[a]; ++q) dist[base + q * stride[a]] = fout[q];
            }
    }

    // Classify by the depth below the surface. An outside sample D samples away means the surface
    // is at most D s away: below the wall, that is shell for certain. Near a surface point there is
    // an outside sample within about a sample diagonal (sqrt(3) s, a margin, not a proof for
    // slivers thinner than a sample), so a sample farther than wall + sqrt(3) s from every outside
    // sample counts as core. In between, the exact distance to the mesh decides. (Taking the depth
    // as D - 1/2 samples instead biases curved and oblique walls: a cylinder's shell came out 5 %
    // too thick that way.)
    const float shellFor = float((wall / s) * (wall / s));
    const double coreFrom = wall / s + std::sqrt(3.0);
    const float coreFor = float(coreFrom * coreFrom);
    const MeshDistance md(mesh, wall + 2 * s);
    size_t inside = 0, shell = 0, exact = 0;
    float maxD2 = 0;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                if (vox.cls[e] == uint8_t(Outside)) continue;
                ++inside;
                const float d2 = dist[e];
                maxD2 = std::max(maxD2, d2);
                if (d2 < shellFor) { ++shell; continue; }
                if (d2 >= coreFor) continue;
                const double p[3] = {g.origin[0] + (i + 0.5) * s, g.origin[1] + (j + 0.5) * s, g.origin[2] + (k + 0.5) * s};
                double q[3], d = 0;
                ++exact;
                if (md.closest(p, wall, q, &d)) shell += d < wall;
            }
    r.exactQueries = exact;
    r.maxDepth = std::sqrt(double(maxD2)) * s; // upper bound: the surface is at most this far
    // Split the exact mesh volume in the sampled ratio (the sampled total differs by the staircase).
    const double fShell = double(shell) / double(inside);
    r.shell = r.solid * fShell;
    r.core = r.solid - r.shell;
    r.printed = r.shell + infill * r.core;
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

} // namespace topopt
