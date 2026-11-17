// Diagnostic (not pass/fail): how accurate are voxel stresses at a curved
// (staircase) boundary?
//
// Plate with a circular hole in uniaxial tension, quarter model with symmetry
// planes, plate width 10 hole diameters. Exact solution (Kirsch, infinite plate):
//   hoop stress at the hole edge  sigma_tt = S (1 - 2 cos 2 theta), peak 3 S
//   on the ligament (theta = 90 deg): sxx = S (1 + a^2/2r^2 + 3a^4/2r^4),
//                                     syy = 1.5 S (a^2/r^2 - a^4/r^4)
// Finite width (d/W = 0.1) raises the peak by about 1 % (Howland: Kt = 3.03).
// Stresses are averaged through the thickness, which satisfies the plane-stress
// equations exactly (generalized plane stress), so plate thickness does not
// enter the comparison.
//
// Compared for several stress-recovery variants, at d/h = 8, 16, 32, 64:
//   raw      von Mises at voxel centres (what milestone 5 reports)
//   avg R    stress tensor averaged over solid voxels within R voxels, then von Mises
// and for two voxel models:
//   binary          a voxel is material if its centre is inside the part
//   partial volume  boundary voxels get stiffness E0 * (fraction of the voxel inside the
//                   part), computed by 8 x 8 supersampling; stress is reported for voxels
//                   whose fraction is at least `minFill`
#include "core/problem.h"
#include "gpu/pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace topopt;

int main() {
    const double S = 10.0, E = 2000.0, nu = 0.3;
    std::printf("Plate with hole, remote stress %.1f MPa, exact peak 3.03 x S = %.2f MPa (Kirsch 3.00 + ~1 %% finite width)\n", S, 3.03 * S);
    std::printf("%6s %9s | %21s | %21s | %21s | %21s | %s\n", "d/h", "voxels", "raw max (err)", "avg R=1.5 max (err)", "avg R=2.5 max (err)", "avg R=3.5 max (err)",
                "raw: worst error vs Kirsch at voxel centres within 1 / 2 / 3+ voxels of the hole");
  for (int model = 0; model < 4; ++model) {
    // model 0: binary; 1..3: partial volume, stress reported for fill >= 0.5 / 0.75 / 0.999
    const double minFill = model == 0 ? 0.5 : model == 1 ? 0.5 : model == 2 ? 0.75 : 0.999;
    std::printf("--- %s", model == 0 ? "binary voxels\n" : "partial-volume voxels, stress where fill >= ");
    if (model) std::printf("%.3g\n", minFill);
    for (int a : {4, 8, 16, 32}) { // hole radius in voxels
        const int n = 20 * a, nz = std::max(1, a / 4);
        Problem p;
        p.grid.nx = n; p.grid.ny = n; p.grid.nz = nz; p.grid.h = 1.0;
        p.material = Material{"t", E, nu, 0.0};
        const Grid& g = p.grid;
        p.cls.assign(g.numElems(), Design);
        std::vector<gpu::real> x(g.numElems(), 1.0f);
        std::vector<double> fill(size_t(n) * n, 1.0);
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
            double f;
            if (model == 0) {
                f = std::hypot(i + 0.5, j + 0.5) < a ? 0.0 : 1.0;
            } else {
                int in = 0;
                for (int sj = 0; sj < 8; ++sj) for (int si = 0; si < 8; ++si) in += std::hypot(i + (si + 0.5) / 8, j + (sj + 0.5) / 8) >= a;
                f = in / 64.0;
            }
            fill[i + size_t(n) * j] = f;
            for (int k = 0; k < nz; ++k) {
                if (f == 0.0) p.cls[g.elem(i, j, k)] = Outside;
                x[g.elem(i, j, k)] = gpu::real(f);
            }
        }
        LoadCase lc; lc.name = "tension"; lc.fixed.assign(g.numNodes(), 0);
        for (int k = 0; k <= nz; ++k) for (int j = 0; j <= n; ++j) for (int i = 0; i <= n; ++i) {
            uint8_t m = 0;
            if (i == 0) m |= FixX;      // symmetry plane x = 0
            if (j == 0) m |= FixY;      // symmetry plane y = 0
            if (k == 0) m |= FixZ;      // mid-plane
            lc.fixed[g.node(i, j, k)] = m;
            if (i == n) { // uniform traction S on the far face
                const double w = ((j == 0 || j == n) ? 0.5 : 1.0) * ((k == 0 || k == nz) ? 0.5 : 1.0);
                lc.load.emplace_back(uint32_t(3 * g.node(i, j, k)), S * w);
            }
        }
        p.cases.push_back(lc);
        OptSettings s; s.rmin = 0; s.solverRtol = 1e-9; s.solverMaxIter = 2000;
        gpu::Pipeline pipe(p, s);
        pipe.setDesign(x);
        const gpu::EvalResult ev = pipe.evaluate(1.0, 0.0, false);
        const std::vector<double> u = pipe.displacement(0);

        // Thickness-averaged centroid stress per solid column (sxx, syy, sxy).
        const double lam = E * nu / ((1 + nu) * (1 - 2 * nu)), mu = E / (2 * (1 + nu));
        std::vector<double> sx(size_t(n) * n, 0), sy(size_t(n) * n, 0), sxy(size_t(n) * n, 0), szz(size_t(n) * n, 0);
        std::vector<uint8_t> solid(size_t(n) * n, 0);
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
            if (fill[i + size_t(n) * j] < minFill) continue;
            solid[i + size_t(n) * j] = 1;
            for (int k = 0; k < nz; ++k) {
                double e6[6] = {0, 0, 0, 0, 0, 0};
                for (int m = 0; m < 8; ++m) {
                    const size_t nd = g.elemNode(i, j, k, m);
                    const double sgx = (m & 1) ? 1.0 : -1.0, sgy = ((m >> 1) & 1) ? 1.0 : -1.0, sgz = (m >> 2) ? 1.0 : -1.0;
                    e6[0] += sgx * u[3 * nd]; e6[1] += sgy * u[3 * nd + 1]; e6[2] += sgz * u[3 * nd + 2];
                    e6[3] += sgy * u[3 * nd] + sgx * u[3 * nd + 1];
                }
                for (double& v : e6) v *= 0.25;
                const double tr = e6[0] + e6[1] + e6[2];
                sx[i + size_t(n) * j] += (lam * tr + 2 * mu * e6[0]) / nz;
                sy[i + size_t(n) * j] += (lam * tr + 2 * mu * e6[1]) / nz;
                szz[i + size_t(n) * j] += (lam * tr + 2 * mu * e6[2]) / nz;
                sxy[i + size_t(n) * j] += mu * e6[3] / nz;
            }
        }
        auto vm2d = [](double a1, double b1, double c1) { return std::sqrt(a1 * a1 - a1 * b1 + b1 * b1 + 3 * c1 * c1); };
        // Kirsch at a point (plane stress, load along x).
        auto kirsch = [&](double X, double Y) {
            const double r = std::hypot(X, Y), th = std::atan2(Y, X), q = double(a) * a / (r * r);
            const double srr = 0.5 * S * (1 - q) + 0.5 * S * (1 - 4 * q + 3 * q * q) * std::cos(2 * th);
            const double stt = 0.5 * S * (1 + q) - 0.5 * S * (1 + 3 * q * q) * std::cos(2 * th);
            const double srt = -0.5 * S * (1 + 2 * q - 3 * q * q) * std::sin(2 * th);
            return std::sqrt(srr * srr - srr * stt + stt * stt + 3 * srt * srt);
        };
        // Region of interest: within 3 hole radii (away from the loaded edge and its end effects).
        double rawMax = 0, errBand[3] = {0, 0, 0};
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
            const size_t c = i + size_t(n) * j;
            const double r = std::hypot(i + 0.5, j + 0.5);
            if (!solid[c] || r > 3.0 * a) continue;
            const double v = vm2d(sx[c], sy[c], sxy[c]);
            rawMax = std::max(rawMax, v);
            const double ref = kirsch(i + 0.5, j + 0.5);
            const int band = std::min(2, int(r - a)); // 0: centre within 1 voxel of the edge, 1: 1..2, 2: beyond
            errBand[band] = std::max(errBand[band], std::abs(v - ref) / (3.0 * S)); // relative to the peak stress
        }
        double avgMax[3] = {0, 0, 0};
        const double radii[3] = {1.5, 2.5, 3.5};
        for (int q = 0; q < 3; ++q) {
            const int rr = int(std::ceil(radii[q]));
            for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
                const size_t c = i + size_t(n) * j;
                if (!solid[c] || std::hypot(i + 0.5, j + 0.5) > 3.0 * a) continue;
                double a1 = 0, b1 = 0, c1 = 0; int cnt = 0;
                for (int dj = -rr; dj <= rr; ++dj) for (int di = -rr; di <= rr; ++di) {
                    // Mirror across the symmetry planes so the average is not truncated there.
                    int ii = i + di, jj = j + dj; double sgn = 1;
                    if (ii < 0) { ii = -1 - ii; sgn = -sgn; }
                    if (jj < 0) { jj = -1 - jj; sgn = -sgn; }
                    if (ii >= n || jj >= n || di * di + dj * dj > radii[q] * radii[q]) continue;
                    const size_t d = ii + size_t(n) * jj;
                    if (!solid[d]) continue;
                    a1 += sx[d]; b1 += sy[d]; c1 += sgn * sxy[d]; ++cnt;
                }
                avgMax[q] = std::max(avgMax[q], vm2d(a1 / cnt, b1 / cnt, c1 / cnt));
            }
        }
        // Surface extrapolation: for every voxel whose centre is within 1.5 voxels of the true
        // surface, take the von Mises value there (v0, at distance d from the surface) and one
        // voxel further in along the inward normal (v1, bilinear interpolation), and extrapolate
        // linearly to the surface: v0 + (v0 - v1) * d.  Here the exact distance and normal of the
        // circle are used; the tool will take them from the surface mesh.
        std::vector<double> vmc(size_t(n) * n, 0.0);
        for (size_t c = 0; c < vmc.size(); ++c) if (solid[c]) vmc[c] = vm2d(sx[c], sy[c], sxy[c]);
        auto sample = [&](double X, double Y, bool& ok) { // bilinear in the solid voxel-centre lattice
            const double fx = X - 0.5, fy = Y - 0.5;
            const int i0 = int(std::floor(fx)), j0 = int(std::floor(fy));
            double v = 0, wsum = 0;
            for (int dj = 0; dj <= 1; ++dj) for (int di = 0; di <= 1; ++di) {
                int ii = i0 + di, jj = j0 + dj;
                if (ii < 0) ii = -1 - ii;
                if (jj < 0) jj = -1 - jj;
                if (ii >= n || jj >= n || !solid[ii + size_t(n) * jj]) continue;
                const double w = (di ? fx - i0 : 1 - (fx - i0)) * (dj ? fy - j0 : 1 - (fy - j0));
                v += w * vmc[ii + size_t(n) * jj]; wsum += w;
            }
            ok = wsum > 0.5;
            return ok ? v / wsum : 0.0;
        };
        double exMax = 0, exWorst = 0;
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
            const size_t c = i + size_t(n) * j;
            const double X = i + 0.5, Y = j + 0.5, r = std::hypot(X, Y), d = r - a;
            if (!solid[c] || d > 1.5 || d < 0) continue;
            bool ok;
            const double v1 = sample(X + X / r, Y + Y / r, ok); // one voxel further from the hole
            if (!ok) continue;
            const double vs = vmc[c] + (vmc[c] - v1) * d;
            exMax = std::max(exMax, vs);
            const double th = std::atan2(Y, X);
            const double exact = S * std::abs(1 - 2 * std::cos(2 * th)); // |hoop stress| on the hole edge (other components vanish)
            exWorst = std::max(exWorst, std::abs(vs - exact) / (3.0 * S));
        }
        std::printf("       extrapolated to the surface: peak %.3f (%+.1f %%), worst error along the whole hole edge %.1f %% of the peak\n", exMax, 100 * (exMax / (3.03 * S) - 1), 100 * exWorst);
        const double ref = 3.03 * S;
        std::printf("%6d %9zu | %9.3f (%+6.1f %%) | %9.3f (%+6.1f %%) | %9.3f (%+6.1f %%) | %9.3f (%+6.1f %%) | %5.1f %% / %5.1f %% / %5.1f %% of the peak   [PCG %d its, res %.0e]\n",
                    2 * a, g.numElems(), rawMax, 100 * (rawMax / ref - 1), avgMax[0], 100 * (avgMax[0] / ref - 1), avgMax[1], 100 * (avgMax[1] / ref - 1),
                    avgMax[2], 100 * (avgMax[2] / ref - 1), 100 * errBand[0], 100 * errBand[1], 100 * errBand[2], ev.stats[0].iters, ev.stats[0].trueRelRes);
    }
  }
    return 0;
}
