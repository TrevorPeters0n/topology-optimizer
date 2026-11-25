#include "length_scale.h"
#include "problem.h"
#include <cmath>

namespace topopt {

double lengthScaleConstraint(const Grid& g, const std::vector<uint8_t>& cls, const std::vector<double>& rt, const LengthScaleParams& p,
                             std::vector<double>* d) {
    const size_t ne = g.numElems();
    if (d) d->assign(ne, 0.0);
    size_t n = 0;
    for (uint8_t c : cls) n += c == Design;
    if (n == 0) return 0;
    const double c = p.R * p.R * p.R * p.R;
    const double den = p.beta > 0 ? std::tanh(p.beta * p.eta) + std::tanh(p.beta * (1 - p.eta)) : 1.0;
    const int nn[3] = {g.nx, g.ny, g.nz};
    double sum = 0;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                if (cls[e] != Design) continue;
                const double r = rt[e];
                // neighbour values along each axis: value and the voxel it depends on (-1: constant)
                double G[3];
                long long ip[3], im[3];
                for (int a = 0; a < 3; ++a) {
                    double v[2];
                    long long id[2];
                    for (int s = 0; s < 2; ++s) {
                        int q[3] = {i, j, k};
                        q[a] += s == 0 ? 1 : -1;
                        if (q[a] < 0 || q[a] >= nn[a]) {
                            if (a == p.flatAxis) { v[s] = r; id[s] = (long long)e; } else { v[s] = 0; id[s] = -1; }
                            continue;
                        }
                        const size_t f = g.elem(q[0], q[1], q[2]);
                        if (cls[f] == Outside) {
                            if (a == p.flatAxis) { v[s] = r; id[s] = (long long)e; } else { v[s] = 0; id[s] = -1; }
                        } else {
                            v[s] = rt[f]; id[s] = (long long)f;
                        }
                    }
                    G[a] = 0.5 * (v[0] - v[1]);
                    ip[a] = id[0]; im[a] = id[1];
                }
                const double grad2 = G[0] * G[0] + G[1] * G[1] + G[2] * G[2];
                const double E = std::exp(-c * grad2);
                double bar = r, dbar = 1.0;
                if (p.beta > 0) {
                    const double t = std::tanh(p.beta * (r - p.eta));
                    bar = (std::tanh(p.beta * p.eta) + t) / den;
                    dbar = p.beta * (1 - t * t) / den;
                }
                const double m = std::min(r - p.etaE, 0.0);
                const double q = m * m;
                sum += bar * E * q;
                if (!d || q == 0) continue;
                // direct terms
                (*d)[e] += (dbar * E * q + bar * E * 2 * m) / double(n);
                // through the gradient: d(grad2)/d(v+) = G_a, d(grad2)/d(v-) = -G_a
                const double A = bar * q * E * (-c) / double(n);
                for (int a = 0; a < 3; ++a) {
                    if (ip[a] >= 0) (*d)[size_t(ip[a])] += A * G[a];
                    if (im[a] >= 0) (*d)[size_t(im[a])] -= A * G[a];
                }
            }
    return sum / double(n);
}

} // namespace topopt
