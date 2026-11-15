// Milestone 3 validation: STL import and voxelization (CPU only).
// Tolerances fixed before the first run:
//  1. Axis-aligned box, voxel size dividing the box: voxel volume exact (1e-12);
//     grid dimensions padded to a power-of-two multiple; padding is Outside.
//     (First version required a multiple of >= 8. The padding rule was changed
//     after the L-bracket sample grew 64 % at a multiple of 32: it now picks the
//     smallest multiple that leaves a coarsest level of <= 3000 DOFs, and the
//     check asserts that property instead.)
//  2. Sphere (icosphere, R = 10 mm): voxel volume vs enclosed mesh volume
//     within 1 % at h = 0.5 mm and 0.5 % at h = 0.25 mm; no axis disagreements.
//  3. Leaky sphere (3 triangles removed, a non-watertight STL): inside-voxel
//     count within 0.5 % of the intact sphere at h = 0.5 mm, and the vote must
//     have been needed (disagreements > 0).
//  4. Two overlapping boxes as separate shells in one mesh: voxel volume equals
//     the volume of the union exactly (1e-12).
//  5. STL I/O: binary write/read and ASCII read reproduce triangle count, vertex
//     count after welding (closed surface: 0 open edges) and volume (1e-6);
//     a mesh written inside-out is re-oriented on load.
//  6. Thin plate (80 x 60 x 3 mm at h = 0.5): the multigrid hierarchy built from
//     the padded grid ends in a coarsest level of at most 20 000 DOFs.
#include "check.h"
#include "core/mesh.h"
#include "core/voxelize.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>

using namespace topopt;

static void addBox(TriMesh& m, double x0, double y0, double z0, double x1, double y1, double z1) {
    const uint32_t b = uint32_t(m.verts.size());
    for (int k = 0; k < 8; ++k) m.verts.push_back({(k & 1) ? x1 : x0, (k & 2) ? y1 : y0, (k & 4) ? z1 : z0});
    // Outward-facing (counter-clockwise from outside) triangles of the 6 faces.
    const int f[12][3] = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
                          {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
    for (auto& t : f) m.tris.push_back({b + uint32_t(t[0]), b + uint32_t(t[1]), b + uint32_t(t[2])});
}

static TriMesh icosphere(double R, int subdiv) {
    TriMesh m;
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    const double v[12][3] = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                             {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    for (auto& p : v) { const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]); m.verts.push_back({R * p[0] / l, R * p[1] / l, R * p[2] / l}); }
    const int f[20][3] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                          {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    for (auto& tr : f) m.tris.push_back({uint32_t(tr[0]), uint32_t(tr[1]), uint32_t(tr[2])});
    for (int s = 0; s < subdiv; ++s) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> mid;
        auto midpoint = [&](uint32_t a, uint32_t b) {
            const auto key = std::make_pair(std::min(a, b), std::max(a, b));
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            std::array<double, 3> p = {m.verts[a][0] + m.verts[b][0], m.verts[a][1] + m.verts[b][1], m.verts[a][2] + m.verts[b][2]};
            const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
            for (auto& c : p) c *= R / l;
            m.verts.push_back(p);
            return mid[key] = uint32_t(m.verts.size() - 1);
        };
        std::vector<std::array<uint32_t, 3>> next;
        for (const auto& tr : m.tris) {
            const uint32_t a = midpoint(tr[0], tr[1]), b = midpoint(tr[1], tr[2]), c = midpoint(tr[2], tr[0]);
            next.push_back({tr[0], a, c}); next.push_back({tr[1], b, a}); next.push_back({tr[2], c, b}); next.push_back({a, b, c});
        }
        m.tris.swap(next);
    }
    return m;
}

static void writeAsciiSTL(const std::string& path, const TriMesh& m) {
    std::ofstream f(path);
    f.precision(9);
    f << "solid test\n";
    for (const auto& t : m.tris) {
        f << " facet normal 0 0 0\n  outer loop\n";
        for (int k = 0; k < 3; ++k) f << "   vertex " << m.verts[t[k]][0] << ' ' << m.verts[t[k]][1] << ' ' << m.verts[t[k]][2] << '\n';
        f << "  endloop\n endfacet\n";
    }
    f << "endsolid test\n";
}

int main() {
    std::printf("1. Axis-aligned box 20 x 10 x 5 mm, h = 0.5 mm\n");
    {
        TriMesh m; addBox(m, 3, -2, 1, 23, 8, 6);
        tt::checkRel(m.signedVolume(), 1000.0, 1e-12, "mesh volume [mm^3]");
        VoxelizeOptions o; o.h = 0.5;
        const VoxelizeResult r = voxelize(m, o);
        std::printf("  grid %d x %d x %d (pad multiple %d), %zu inside\n", r.grid.nx, r.grid.ny, r.grid.nz, 1 << r.padPower, r.inside);
        tt::checkRel(r.voxelVolume, 1000.0, 1e-12, "voxel volume [mm^3]");
        tt::checkTrue(r.disagreements == 0, "all three ray directions agree");
        const int mult = 1 << r.padPower;
        const size_t coarseDofs = 3 * size_t(r.grid.nx / mult + 1) * (r.grid.ny / mult + 1) * (r.grid.nz / mult + 1);
        tt::checkTrue(r.grid.nx % mult == 0 && r.grid.ny % mult == 0 && r.grid.nz % mult == 0 && coarseDofs <= 3000,
                      "dimensions padded to a common power-of-two multiple that leaves <= 3000 coarse DOFs");
        // Every inside voxel centre must lie inside the box.
        bool ok = true;
        for (int k = 0; k < r.grid.nz; ++k) for (int j = 0; j < r.grid.ny; ++j) for (int i = 0; i < r.grid.nx; ++i) {
            const double c[3] = {r.grid.origin[0] + (i + 0.5) * o.h, r.grid.origin[1] + (j + 0.5) * o.h, r.grid.origin[2] + (k + 0.5) * o.h};
            const bool in = c[0] > 3 && c[0] < 23 && c[1] > -2 && c[1] < 8 && c[2] > 1 && c[2] < 6;
            ok = ok && (in == (r.cls[r.grid.elem(i, j, k)] == Design));
        }
        tt::checkTrue(ok, "classification matches the analytic box voxel by voxel; padding is Outside");
    }

    std::printf("2. Sphere R = 10 mm (icosphere, 5120 triangles)\n");
    const TriMesh sphere = icosphere(10.0, 4);
    size_t insideIntact = 0;
    {
        std::printf("  mesh volume %.3f mm^3 (exact sphere %.3f), open edges %zu\n", sphere.signedVolume(), 4.0 / 3.0 * 3.14159265358979 * 1000, sphere.countOpenEdges());
        for (double h : {1.0, 0.5, 0.25}) {
            VoxelizeOptions o; o.h = h;
            const VoxelizeResult r = voxelize(sphere, o);
            const double err = std::abs(r.voxelVolume - r.meshVolume) / r.meshVolume;
            std::printf("  h = %.2f: grid %d^3-ish (%d x %d x %d), inside %zu, volume error %.4f %%, disagreements %zu\n", h, r.grid.nx, r.grid.nx, r.grid.ny, r.grid.nz, r.inside, 100 * err, r.disagreements);
            if (h == 0.5) { tt::checkBelow(err, 0.01, "h = 0.5: relative volume error"); insideIntact = r.inside; tt::checkTrue(r.disagreements == 0, "h = 0.5: no disagreements on a closed surface"); }
            if (h == 0.25) tt::checkBelow(err, 0.005, "h = 0.25: relative volume error");
        }
    }

    std::printf("3. Leaky sphere: 3 triangles removed\n");
    {
        TriMesh leaky = sphere;
        for (size_t idx : {size_t(4000), size_t(2000), size_t(100)}) leaky.tris.erase(leaky.tris.begin() + idx);
        std::printf("  open edges: %zu\n", leaky.countOpenEdges());
        VoxelizeOptions o; o.h = 0.5;
        const VoxelizeResult r = voxelize(leaky, o);
        const double diff = std::abs(double(r.inside) - double(insideIntact)) / double(insideIntact);
        std::printf("  inside %zu vs intact %zu, disagreements %zu\n", r.inside, insideIntact, r.disagreements);
        tt::checkBelow(diff, 0.005, "inside-voxel count vs intact sphere (relative)");
        tt::checkTrue(r.disagreements > 0, "the majority vote was exercised (disagreements > 0)");
    }

    std::printf("4. Two overlapping boxes as separate shells\n");
    {
        TriMesh m;
        addBox(m, 0, 0, 0, 10, 10, 10);
        addBox(m, 5, 5, 5, 15, 15, 15);   // overlap is a 5 mm cube
        VoxelizeOptions o; o.h = 0.5;
        const VoxelizeResult r = voxelize(m, o);
        tt::checkRel(r.voxelVolume, 1000.0 + 1000.0 - 125.0, 1e-12, "voxel volume = volume of the union [mm^3]");
    }

    std::printf("5. STL input/output\n");
    {
        saveSTLBinary("test_sphere_bin.stl", sphere);
        writeAsciiSTL("test_sphere_ascii.stl", sphere);
        TriMesh inverted = sphere; inverted.flipOrientation();
        saveSTLBinary("test_sphere_inverted.stl", inverted);
        for (const char* name : {"test_sphere_bin.stl", "test_sphere_ascii.stl", "test_sphere_inverted.stl"}) {
            const TriMesh m = loadSTL(name);
            std::printf("  %s: %zu triangles, %zu vertices, %zu open edges\n", name, m.tris.size(), m.verts.size(), m.countOpenEdges());
            tt::checkTrue(m.tris.size() == sphere.tris.size() && m.verts.size() == sphere.verts.size() && m.countOpenEdges() == 0, "counts match and surface is closed after welding");
            tt::checkRel(m.signedVolume(), sphere.signedVolume(), 1e-6, "volume after round trip (float32 file format)");
            std::remove(name);
        }
    }

    std::printf("6. Thin plate 80 x 60 x 3 mm, h = 0.5 mm\n");
    {
        TriMesh m; addBox(m, 0, 0, 0, 80, 60, 3);
        VoxelizeOptions o; o.h = 0.5;
        const VoxelizeResult r = voxelize(m, o);
        Grid g = r.grid;
        int levels = 1;
        while (g.canCoarsen() && levels < 8) { g = g.coarsened(); ++levels; }
        std::printf("  grid %d x %d x %d, %d levels, coarsest %d x %d x %d = %zu dofs, GPU estimate %.0f MB\n", r.grid.nx, r.grid.ny, r.grid.nz, levels, g.nx, g.ny, g.nz, g.numDofs(), estimateGpuBytes(r.grid, 1) / 1048576.0);
        tt::checkBelow(double(g.numDofs()), 20000.0, "coarsest-level DOFs");
        tt::checkRel(r.voxelVolume, 80.0 * 60.0 * 3.0, 1e-12, "voxel volume [mm^3]");
    }
    return tt::finish("test_voxelize");
}
