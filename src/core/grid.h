// Structured voxel grid: indexing conventions used everywhere (CPU and GPU).
//
//   element (ei,ej,ek)  ->  e = ei + nx*(ej + ny*ek)
//   node    (i ,j ,k )  ->  n = i  + (nx+1)*(j + (ny+1)*k)
//   dof                 ->  3*n + axis   (axis 0=x, 1=y, 2=z)
//
// Local node m (0..7) of an element sits at corner offset
//   (m & 1, (m >> 1) & 1, m >> 2)   i.e. x is the fastest bit.
// Units: h and origin in mm.
#pragma once
#include <cstddef>
#include <cstdint>

namespace topopt {

struct Grid {
    int nx = 0, ny = 0, nz = 0; // number of elements per axis
    double h = 1.0;             // voxel edge length [mm]
    double origin[3] = {0, 0, 0}; // position of node (0,0,0) [mm]

    size_t numElems() const { return size_t(nx) * ny * nz; }
    size_t numNodes() const { return size_t(nx + 1) * (ny + 1) * (nz + 1); }
    size_t numDofs() const { return 3 * numNodes(); }
    size_t elem(int ei, int ej, int ek) const { return size_t(ei) + size_t(nx) * (size_t(ej) + size_t(ny) * ek); }
    size_t node(int i, int j, int k) const { return size_t(i) + size_t(nx + 1) * (size_t(j) + size_t(ny + 1) * k); }
    // Global node index of local node m of element (ei,ej,ek).
    size_t elemNode(int ei, int ej, int ek, int m) const {
        return node(ei + (m & 1), ej + ((m >> 1) & 1), ek + (m >> 2));
    }
    Grid coarsened() const {
        Grid c = *this;
        c.nx = nx / 2; c.ny = ny / 2; c.nz = nz / 2; c.h = 2 * h;
        return c;
    }
    // A coarse level may be a single voxel thick: thin plates and brackets would
    // otherwise be left with a huge coarsest problem.
    bool canCoarsen() const {
        return nx % 2 == 0 && ny % 2 == 0 && nz % 2 == 0 && nx >= 2 && ny >= 2 && nz >= 2;
    }
};

// Dirichlet mask bits per node.
enum : uint8_t { FixX = 1, FixY = 2, FixZ = 4, FixAll = 7 };

} // namespace topopt
