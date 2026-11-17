// Built-in benchmark problems (header-only). Used by the CLI and the tests.
#pragma once
#include "problem.h"

namespace topopt::bench {

inline Problem emptyBox(int nx, int ny, int nz, double h, const Material& mat) {
    Problem p;
    p.grid.nx = nx; p.grid.ny = ny; p.grid.nz = nz; p.grid.h = h;
    p.material = mat;
    p.cls.assign(p.grid.numElems(), Design);
    return p;
}

inline LoadCase newCase(const Problem& p, const char* name) {
    LoadCase lc;
    lc.name = name;
    lc.fixed.assign(p.grid.numNodes(), 0);
    return lc;
}

// top3d default cantilever (Liu & Tovar 2014), with top3d's vertical axis y
// mapped to our z:  clamped at x = 0; unit downward force on every node of the
// bottom edge of the free end (x = L, z = 0).  top3d(60,20,4,...) == (60,4,20).
inline Problem cantilever(int nx, int ny, int nz, double h = 1.0, Material mat = {"unit", 1.0, 0.3, 0.0}, double forcePerNode = -1.0) {
    Problem p = emptyBox(nx, ny, nz, h, mat);
    LoadCase lc = newCase(p, "tip edge load");
    const Grid& g = p.grid;
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= ny; ++j) lc.fixed[g.node(0, j, k)] = FixAll;
    for (int j = 0; j <= ny; ++j) lc.load.emplace_back(uint32_t(3 * g.node(nx, j, 0) + 2), forcePerNode);
    p.cases.push_back(std::move(lc));
    return p;
}

// Half MBB beam: symmetry plane at x = 0 (u_x = 0), roller line at the bottom
// of the far end (u_z = 0, plus u_y = 0 there to remove the rigid y translation),
// unit downward force on every node of the top edge on the symmetry plane.
inline Problem mbb(int nx, int ny, int nz, double h = 1.0, Material mat = {"unit", 1.0, 0.3, 0.0}, double forcePerNode = -1.0) {
    Problem p = emptyBox(nx, ny, nz, h, mat);
    LoadCase lc = newCase(p, "centre load");
    const Grid& g = p.grid;
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= ny; ++j) lc.fixed[g.node(0, j, k)] |= FixX;
    for (int j = 0; j <= ny; ++j) {
        lc.fixed[g.node(nx, j, 0)] |= FixZ | FixY;
        lc.load.emplace_back(uint32_t(3 * g.node(0, j, nz) + 2), forcePerNode);
    }
    p.cases.push_back(std::move(lc));
    return p;
}

// Thin 3D L-bracket (the standard stress benchmark with a re-entrant corner): outer size
// n x t x n voxels, leg width w, clamped at the top of the vertical leg, total force F [N]
// downwards on the upper part of the tip face of the horizontal leg. The clamped end and the
// load pad are keep-solid (and therefore left out of the stress constraint).
inline Problem lBracket(int n, int t, int w, double F, double h = 1.0, Material mat = {"generic", 2000.0, 0.3, 40.0}) {
    Problem p;
    p.grid.nx = n; p.grid.ny = t; p.grid.nz = n; p.grid.h = h;
    p.material = mat;
    const Grid& g = p.grid;
    p.cls.assign(g.numElems(), Design);
    const int padLo = w - 8, padHi = w - 2;
    for (int ek = 0; ek < n; ++ek)
        for (int ej = 0; ej < t; ++ej)
            for (int ei = 0; ei < n; ++ei) {
                uint8_t c = Design;
                if (ei >= w && ek >= w) c = Outside;                           // the cut-out
                else if (ek >= n - 3 && ei < w) c = Solid;                     // clamped end
                else if (ei >= n - 4 && ek >= padLo && ek < padHi) c = Solid;  // load pad
                p.cls[g.elem(ei, ej, ek)] = c;
            }
    LoadCase lc = newCase(p, "tip load");
    for (int j = 0; j <= t; ++j)
        for (int i = 0; i <= w; ++i) lc.fixed[g.node(i, j, n)] = FixAll;
    double wsum = 0;
    for (int pass = 0; pass < 2; ++pass)
        for (int k = padLo; k <= padHi; ++k)
            for (int j = 0; j <= t; ++j) {
                const double wt = ((k == padLo || k == padHi) ? 0.5 : 1.0) * ((j == 0 || j == t) ? 0.5 : 1.0);
                if (pass == 0) wsum += wt;
                else lc.load.emplace_back(uint32_t(3 * g.node(n, j, k) + 2), -F * wt / wsum);
            }
    p.cases.push_back(std::move(lc));
    return p;
}

// Settings that reproduce the top3d algorithm exactly: fixed p = 3, density
// filter, no projection, OC with move 0.2, stop on max change < 0.01 or 200 iterations.
inline OptSettings top3dSettings(double volfrac, double rminVoxels, double h = 1.0) {
    OptSettings s;
    s.volfrac = volfrac;
    s.rmin = rminVoxels * h;
    s.penalStart = s.penalEnd = 3.0;
    s.betaMax = 0.0;
    s.optimizer = OptimizerKind::OC;
    s.move = 0.2;
    s.ocBisectTol = 1e-3;  // top3d: while (l2-l1)/(l1+l2) > 1e-3
    s.ocLambdaMax = 1e9;   // top3d: l1 = 0; l2 = 1e9
    s.maxIter = 200;
    s.tolChange = 0.01;
    s.changeOnPhysical = false; // top3d: change = max |xnew - x|
    s.tolObjective = 0.0; // top3d has no objective-plateau criterion
    return s;
}

} // namespace topopt::bench
