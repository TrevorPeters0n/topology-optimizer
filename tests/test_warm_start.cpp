// Resampling a design field onto another voxel grid (src/core/warm_start.cpp, THEORY 17.20). CPU only.
// Tolerances fixed before the first run.
//  1. Same grid: the copy is exact.
//  2. A linear field f = 0.5 + 0.01 x - 0.02 y + 0.015 z on a grid 1.5x finer and shifted is reproduced
//     within 1e-5 wherever all 8 source neighbours exist and are inside the part (trilinear is exact
//     for linear fields).
//  3. A constant field 0.7 with outside voxels marked -1 stays 0.7 (1e-6) at every target voxel that
//     has at least one in-part neighbour, including next to the envelope's faces (not thinned).
//  4. Density file version 2 keeps the origin (1e-12); a version-1 file is still read.
#include "check.h"
#include "core/project_io.h"
#include "core/warm_start.h"
#include <cmath>
#include <cstdio>
#include <fstream>

using namespace topopt;

int main() {
    Grid a; a.nx = 12; a.ny = 9; a.nz = 10; a.h = 1.0; a.origin[0] = -3; a.origin[1] = 2; a.origin[2] = 0.5;
    // Positive everywhere: negative values mark voxels outside the part. (The first run used 0.2 + ...,
    // which is negative in one corner, so that voxel was correctly treated as outside.)
    auto lin = [](double x, double y, double z) { return 0.5 + 0.01 * x - 0.02 * y + 0.015 * z; };
    std::vector<float> f(a.numElems());
    for (int k = 0; k < a.nz; ++k) for (int j = 0; j < a.ny; ++j) for (int i = 0; i < a.nx; ++i)
        f[a.elem(i, j, k)] = float(lin(a.origin[0] + (i + 0.5) * a.h, a.origin[1] + (j + 0.5) * a.h, a.origin[2] + (k + 0.5) * a.h));

    std::printf("1. Same grid\n");
    {
        const std::vector<float> g = resampleField(a, f, a);
        double worst = 0;
        size_t we = 0;
        for (size_t e = 0; e < f.size(); ++e) if (std::abs(g[e] - f[e]) > worst) { worst = std::abs(g[e] - f[e]); we = e; }
        std::printf("  largest difference %.2e at voxel (%zu, %zu, %zu)\n", worst, we % a.nx, (we / a.nx) % a.ny, we / (size_t(a.nx) * a.ny));
        tt::checkBelow(worst, 1e-7, "same grid: exact copy");
    }
    std::printf("2. Linear field on a finer, shifted grid\n");
    Grid b; b.h = 2.0 / 3.0; b.nx = 16; b.ny = 12; b.nz = 13; b.origin[0] = -2.4; b.origin[1] = 2.9; b.origin[2] = 1.1;
    {
        const std::vector<float> g = resampleField(a, f, b);
        double worst = 0;
        size_t n = 0;
        for (int k = 0; k < b.nz; ++k) for (int j = 0; j < b.ny; ++j) for (int i = 0; i < b.nx; ++i) {
            const double p[3] = {b.origin[0] + (i + 0.5) * b.h, b.origin[1] + (j + 0.5) * b.h, b.origin[2] + (k + 0.5) * b.h};
            bool interior = true;
            for (int d = 0; d < 3; ++d) {
                const double u = (p[d] - a.origin[d]) / a.h - 0.5;
                const int na = d == 0 ? a.nx : d == 1 ? a.ny : a.nz;
                interior = interior && u >= 0 && u <= na - 1;
            }
            if (!interior) continue;
            ++n;
            worst = std::max(worst, std::abs(double(g[b.elem(i, j, k)]) - lin(p[0], p[1], p[2])));
        }
        std::printf("  %zu interior target voxels, largest error %.2e\n", n, worst);
        tt::checkTrue(n > 500, "enough interior voxels tested");
        tt::checkBelow(worst, 1e-5, "linear field reproduced");
    }
    std::printf("3. Constant field next to the envelope\n");
    {
        std::vector<float> c(a.numElems(), 0.7f);
        for (int k = 0; k < a.nz; ++k) for (int j = 0; j < a.ny; ++j) for (int i = 0; i < a.nx; ++i)
            if (i >= 9 || k < 2) c[a.elem(i, j, k)] = -1.f; // outside the part
        const std::vector<float> g = resampleField(a, c, b);
        double worst = 0;
        size_t n = 0;
        for (size_t e = 0; e < g.size(); ++e) {
            if (g[e] == 0.f) continue; // no in-part neighbour
            ++n;
            worst = std::max(worst, std::abs(double(g[e]) - 0.7));
        }
        std::printf("  %zu target voxels with in-part neighbours, largest deviation %.2e\n", n, worst);
        tt::checkBelow(worst, 1e-6, "constant field stays constant at the envelope");
    }
    std::printf("4. Density file with origin\n");
    {
        saveDensity("warm_start_test.bin", b, std::vector<float>(b.numElems(), 0.5f));
        Grid r;
        const std::vector<float> v = loadDensity("warm_start_test.bin", r);
        tt::checkTrue(r.nx == b.nx && r.ny == b.ny && r.nz == b.nz && v.size() == b.numElems(), "version 2: dimensions");
        double od = 0;
        for (int d = 0; d < 3; ++d) od = std::max(od, std::abs(r.origin[d] - b.origin[d]));
        tt::checkBelow(od + std::abs(r.h - b.h), 1e-12, "version 2: origin and voxel size");
        {
            std::ofstream o("warm_start_v1.bin", std::ios::binary);
            const int32_t hdr[4] = {1, 2, 2, 2};
            const double h = 1.5;
            const float x[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            o.write("TOPD", 4); o.write(reinterpret_cast<const char*>(hdr), 16); o.write(reinterpret_cast<const char*>(&h), 8);
            o.write(reinterpret_cast<const char*>(x), 32);
        }
        Grid r1;
        const std::vector<float> v1 = loadDensity("warm_start_v1.bin", r1);
        tt::checkTrue(r1.nx == 2 && v1.size() == 8 && v1[7] == 7.f && r1.h == 1.5, "version 1 still read");
    }
    return tt::finish("test_warm_start");
}
