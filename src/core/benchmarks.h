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
