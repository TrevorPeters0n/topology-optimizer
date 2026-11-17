// Diagnostic (not a pass/fail test): how isosurface roughness depends on the
// width of the density ramp across the surface and on Taubin iterations.
#include "core/isosurface.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace topopt;

static void stats(const TriMesh& m, double R, const char* label) {
    const double pi = 3.14159265358979323846;
    double s = 0, s2 = 0;
    for (const auto& v : m.verts) { const double r = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); s += r; s2 += r * r; }
    const double mu = s / double(m.verts.size()), sd = std::sqrt(std::max(0.0, s2 / double(m.verts.size()) - mu * mu));
    std::printf("  %-34s volume %+7.3f %%  area %+7.3f %%  radius %.4f +- %.4f mm\n", label, 100 * (m.signedVolume() / (4.0 / 3.0 * pi * R * R * R) - 1),
                100 * (m.area() / (4 * pi * R * R) - 1), mu, sd);
}

int main() {
    const double h = 0.5, R = 10.0;
    Grid g; g.nx = g.ny = g.nz = 48; g.h = h;
    for (double& o : g.origin) o = -0.5 * 48 * h;
    auto field = [&](double rampVoxels) {
        std::vector<float> f(g.numElems());
        for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
            const double x = g.origin[0] + (i + 0.5) * h, y = g.origin[1] + (j + 0.5) * h, z = g.origin[2] + (k + 0.5) * h;
            const double d = R - std::sqrt(x * x + y * y + z * z);
            f[g.elem(i, j, k)] = rampVoxels > 0 ? float(std::clamp(0.5 + d / (rampVoxels * h), 0.0, 1.0)) : (d > 0 ? 1.0f : 0.0f);
        }
        return f;
    };
    std::printf("Sphere R = 10 mm, h = 0.5 mm, iso = 0.5; errors relative to the exact sphere\n");
    for (double ramp : {0.0, 1.0, 2.0, 3.0, 4.0, 6.0}) {
        char label[64];
        std::snprintf(label, sizeof(label), ramp > 0 ? "ramp %.0f voxels, no smoothing" : "binary field, no smoothing", ramp);
        stats(extractIsosurface(g, field(ramp), 0.5f), R, label);
    }
    for (double ramp : {0.0, 1.0, 3.0})
        for (int it : {10, 20, 50, 100}) {
            TriMesh m = extractIsosurface(g, field(ramp), 0.5f);
            taubinSmooth(m, it);
            char label[64];
            std::snprintf(label, sizeof(label), "%s + Taubin x%d", ramp > 0 ? (ramp == 1 ? "ramp 1" : "ramp 3") : "binary", it);
            stats(m, R, label);
        }
    return 0;
}
