// Printed-mass estimate (core/printed_mass.h, THEORY 17.24). Solid shell of thickness w = 0.8 mm,
// infill 20 % inside. Criteria fixed before the first run:
//  1. Cube 20 mm: shell 20^3 - 18.4^3 = 1770.50 mm^3, printed 3016.40 mm^3, each within 2 %.
//  2. Cylinder r 10 mm (256-gon), h 20 mm: the core is the polygon inset by w (apothem a - w),
//     h - 2w high; printed within 2 %.
//  3. Plate 30 x 30 x 4 mm: core 28.4 x 28.4 x 2.4; printed within 2 %.
//  4. Plate 30 x 30 x 1.2 mm, thinner than two walls: no core, printed = solid within 1 %.
//  5. Infill 1 gives the solid volume and infill 0 the shell (rel. 1e-9).
#include "check.h"
#include "core/printed_mass.h"
#include <cmath>
#include <cstdio>

using namespace topopt;

namespace {

TriMesh boxMesh(double ax, double ay, double az) {
    TriMesh m;
    const double hi[3] = {ax, ay, az};
    for (int c = 0; c < 8; ++c) m.verts.push_back({(c & 1) ? hi[0] : 0.0, (c & 2) ? hi[1] : 0.0, (c & 4) ? hi[2] : 0.0});
    const uint32_t q[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    for (const auto& f : q) { m.tris.push_back({f[0], f[1], f[2]}); m.tris.push_back({f[0], f[2], f[3]}); }
    return m;
}

TriMesh cylinderMesh(double r, double h, int nSeg) {
    TriMesh m;
    const double pi = 3.14159265358979323846;
    for (int z = 0; z < 2; ++z)
        for (int i = 0; i < nSeg; ++i) m.verts.push_back({r * std::cos(2 * pi * i / nSeg), r * std::sin(2 * pi * i / nSeg), z * h});
    const uint32_t c0 = uint32_t(m.verts.size());
    m.verts.push_back({0, 0, 0});
    m.verts.push_back({0, 0, h});
    for (int i = 0; i < nSeg; ++i) {
        const uint32_t a = i, b = (i + 1) % nSeg, A = a + nSeg, B = b + nSeg;
        m.tris.push_back({a, b, B});
        m.tris.push_back({a, B, A});
        m.tris.push_back({c0, b, a});          // bottom, facing -z
        m.tris.push_back({c0 + 1, A, B});      // top, facing +z
    }
    return m;
}

} // namespace

int main() {
    const PrintSettings ps{0.8, 0.2};
    const double w = ps.wall, f = ps.infill;

    {
        const PrintedVolume r = printedVolume(boxMesh(20, 20, 20), ps);
        const double core = std::pow(20 - 2 * w, 3), solid = 8000;
        std::printf("1. cube 20: sample %.3f mm, solid %.2f, shell %.2f, printed %.2f mm^3\n", r.sample, r.solid, r.shell, r.printed);
        tt::checkRel(r.shell, solid - core, 0.02, "1. cube shell");
        tt::checkRel(r.printed, solid - core + f * core, 0.02, "1. cube printed");
    }
    {
        const int N = 256;
        const double pi = 3.14159265358979323846, R = 10, H = 20;
        const double area = 0.5 * N * R * R * std::sin(2 * pi / N), apo = R * std::cos(pi / N);
        const double solid = area * H, core = area * std::pow((apo - w) / apo, 2) * (H - 2 * w);
        const PrintedVolume r = printedVolume(cylinderMesh(R, H, N), ps);
        std::printf("2. cylinder: sample %.3f mm, solid %.2f (exact %.2f), shell %.2f (exact %.2f), printed %.2f mm^3, %zu exact queries\n", r.sample, r.solid, solid, r.shell, solid - core, r.printed, r.exactQueries);
        tt::checkRel(r.printed, solid - core + f * core, 0.02, "2. cylinder printed");
    }
    {
        const double solid = 30 * 30 * 4, core = (30 - 2 * w) * (30 - 2 * w) * (4 - 2 * w);
        const PrintedVolume r = printedVolume(boxMesh(30, 30, 4), ps);
        std::printf("3. plate 4 mm: shell %.2f, printed %.2f mm^3\n", r.shell, r.printed);
        tt::checkRel(r.printed, solid - core + f * core, 0.02, "3. 4 mm plate printed");
    }
    {
        const PrintedVolume r = printedVolume(boxMesh(30, 30, 1.2), ps);
        std::printf("4. plate 1.2 mm: solid %.2f, printed %.2f mm^3\n", r.solid, r.printed);
        tt::checkRel(r.printed, 30 * 30 * 1.2, 0.01, "4. thin plate is solid");
    }
    {
        const TriMesh cube = boxMesh(20, 20, 20);
        const PrintedVolume full = printedVolume(cube, {0.8, 1.0}), none = printedVolume(cube, {0.8, 0.0});
        tt::checkRel(full.printed, full.solid, 1e-9, "5. infill 1 = solid");
        tt::checkRel(none.printed, none.shell, 1e-9, "5. infill 0 = shell");
    }
    return tt::finish("test_printed_mass");
}
