#include "warm_start.h"
#include <algorithm>
#include <cmath>

namespace topopt {

float sampleField(const Grid& g, const std::vector<float>& f, const double p[3]) {
    const int n[3] = {g.nx, g.ny, g.nz};
    int i0[3];
    double w[3];
    for (int a = 0; a < 3; ++a) {
        const double u = (p[a] - g.origin[a]) / g.h - 0.5; // continuous index of voxel centres
        i0[a] = int(std::floor(u));
        w[a] = u - i0[a];
    }
    double v = 0, wsum = 0;
    for (int c = 0; c < 8; ++c) {
        int q[3];
        double wt = 1;
        for (int a = 0; a < 3; ++a) {
            const int s = (c >> a) & 1;
            q[a] = i0[a] + s;
            wt *= s ? w[a] : 1 - w[a];
        }
        if (wt == 0) continue;
        bool in = true;
        for (int a = 0; a < 3; ++a) in = in && q[a] >= 0 && q[a] < n[a];
        if (!in) continue;
        const float fv = f[g.elem(q[0], q[1], q[2])];
        if (fv < 0) continue; // outside the part: not a sample (see header)
        v += wt * fv;
        wsum += wt;
    }
    return wsum > 0 ? float(v / wsum) : 0.f;
}

std::vector<float> resampleField(const Grid& from, const std::vector<float>& f, const Grid& to) {
    std::vector<float> out(to.numElems());
    for (int k = 0; k < to.nz; ++k)
        for (int j = 0; j < to.ny; ++j)
            for (int i = 0; i < to.nx; ++i) {
                const double p[3] = {to.origin[0] + (i + 0.5) * to.h, to.origin[1] + (j + 0.5) * to.h, to.origin[2] + (k + 0.5) * to.h};
                out[to.elem(i, j, k)] = sampleField(from, f, p);
            }
    return out;
}

void FieldInitialDensity::fill(const Problem& problem, const OptSettings&, std::vector<float>& x) {
    x = resampleField(grid_, field_, problem.grid);
    for (auto& v : x) v = std::clamp(v, 0.f, 1.f);
}

} // namespace topopt
