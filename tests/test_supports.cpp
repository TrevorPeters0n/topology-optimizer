// Detection of under-constrained supports (src/core/supports.cpp). Exact
// answers known by inspection; tolerances on directions and axis positions
// 1e-6 (they come out of a 6x6 eigenproblem in double).
//  1. clamped end face: nothing free
//  2. one fully fixed corner node: three rotations, every axis through that node
//  3. bottom face held only vertically: translations in x and y, rotation about z
//  4. one fully fixed line of nodes along x: rotation about that line
//  5. two pieces (a gap of outside voxels), only one supported: six free motions,
//     all of the unsupported piece
//  6. symmetry-type supports (x on x=0, y on y=0, z on z=0): nothing free
#include "check.h"
#include "core/supports.h"
#include <cmath>

using namespace topopt;

static Problem block(int nx, int ny, int nz) {
    Problem p;
    p.grid.nx = nx; p.grid.ny = ny; p.grid.nz = nz; p.grid.h = 1.0;
    p.cls.assign(p.grid.numElems(), Design);
    LoadCase lc; lc.name = "lc"; lc.fixed.assign(p.grid.numNodes(), 0);
    p.cases.push_back(lc);
    return p;
}

static double distToLine(const double p[3], const double a[3], const double q[3]) {
    const double d[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
    const double c[3] = {d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0]};
    return std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
}

static void print(const Problem& p, const std::vector<FreeMotion>& fm) {
    for (const auto& m : fm) std::printf("    %s\n", m.describe(p.cases).c_str());
}

int main() {
    const Grid* g;
    {
        std::printf("1. clamped end face\n");
        Problem p = block(8, 4, 4); g = &p.grid;
        for (int k = 0; k <= 4; ++k) for (int j = 0; j <= 4; ++j) p.cases[0].fixed[g->node(0, j, k)] = FixAll;
        const auto fm = findFreeMotions(p);
        print(p, fm);
        tt::checkTrue(fm.empty(), "no free motion");
        tt::checkTrue(supportWarnings(p).empty(), "no warning");
    }
    {
        std::printf("2. one fixed corner node\n");
        Problem p = block(8, 4, 4); g = &p.grid;
        p.cases[0].fixed[g->node(0, 0, 0)] = FixAll;
        const auto fm = findFreeMotions(p);
        print(p, fm);
        bool ok = fm.size() == 3;
        const double o[3] = {0, 0, 0};
        for (const auto& m : fm) ok = ok && m.rotation && distToLine(m.point, m.axis, o) < 1e-6;
        tt::checkTrue(ok, "three rotations about axes through the fixed node");
    }
    {
        std::printf("3. bottom face held vertically only\n");
        Problem p = block(8, 4, 4); g = &p.grid;
        for (int j = 0; j <= 4; ++j) for (int i = 0; i <= 8; ++i) p.cases[0].fixed[g->node(i, j, 0)] = FixZ;
        const auto fm = findFreeMotions(p);
        print(p, fm);
        int tr = 0, rz = 0;
        for (const auto& m : fm) {
            if (!m.rotation && std::abs(m.axis[2]) < 1e-6) ++tr;
            if (m.rotation && std::abs(std::abs(m.axis[2]) - 1) < 1e-6) ++rz;
        }
        tt::checkTrue(fm.size() == 3 && tr == 2 && rz == 1, "two horizontal translations and a rotation about z");
    }
    {
        std::printf("4. fixed line of nodes along x\n");
        Problem p = block(8, 4, 4); g = &p.grid;
        for (int i = 0; i <= 8; ++i) p.cases[0].fixed[g->node(i, 2, 2)] = FixAll; // line y = 2, z = 2
        const auto fm = findFreeMotions(p);
        print(p, fm);
        const double q[3] = {0, 2, 2};
        tt::checkTrue(fm.size() == 1 && fm[0].rotation && std::abs(fm[0].axis[0] - 1) < 1e-6 && distToLine(fm[0].point, fm[0].axis, q) < 1e-6,
                      "one rotation about the line y = 2, z = 2");
    }
    {
        std::printf("5. two pieces, one supported\n");
        Problem p = block(9, 4, 4); g = &p.grid;
        for (int k = 0; k < 4; ++k) for (int j = 0; j < 4; ++j) p.cls[g->elem(4, j, k)] = Outside;
        for (int k = 0; k <= 4; ++k) for (int j = 0; j <= 4; ++j) p.cases[0].fixed[g->node(0, j, k)] = FixAll;
        const auto fm = findFreeMotions(p);
        print(p, fm);
        bool ok = fm.size() == 6;
        for (const auto& m : fm) ok = ok && m.component == 1 && m.componentVoxels == 64;
        tt::checkTrue(ok, "six free motions, all of the unsupported piece (64 voxels)");
        const auto w = supportWarnings(p);
        if (!w.empty()) std::printf("    warning text: %s\n", w[0].c_str());
    }
    {
        std::printf("6. symmetry-type supports\n");
        Problem p = block(8, 4, 4); g = &p.grid;
        for (int k = 0; k <= 4; ++k) for (int j = 0; j <= 4; ++j) for (int i = 0; i <= 8; ++i) {
            uint8_t b = 0;
            if (i == 0) b |= FixX;
            if (j == 0) b |= FixY;
            if (k == 0) b |= FixZ;
            p.cases[0].fixed[g->node(i, j, k)] = b;
        }
        const auto fm = findFreeMotions(p);
        print(p, fm);
        tt::checkTrue(fm.empty(), "no free motion");
    }
    return tt::finish("test_supports");
}
