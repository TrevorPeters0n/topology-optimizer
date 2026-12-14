// Thin C++ API over the CUDA kernels. All pointers are DEVICE pointers.
// Nodal vectors are interleaved xyz (size 3*numNodes). See core/grid.h for indexing.
#pragma once
#include <cstddef>
#include <cstdint>

namespace topopt::gpu {

#ifdef TOPOPT_DOUBLE
using real = double;
#else
using real = float;
#endif

#ifdef __CUDACC__
#define TOPOPT_HD __host__ __device__
#else
#define TOPOPT_HD
#endif

// Logical grid of one multigrid level plus its compact storage (docs/THEORY.md section 16).
// Node and voxel arrays hold only the STORED entries, in grid order: voxels of the part (the
// fine level: class != Outside; coarse levels: any child stored) and the nodes touching them.
// Null maps mean every grid node / voxel is stored (index = grid index).
struct Dims {
    int nx = 0, ny = 0, nz = 0;
    int ke = 0;          // element-matrix slot of this level (setElementStiffness)
    int halved = 7;      // axes (bit 0 x, 1 y, 2 z) halved from the next finer level (7 = all)
    const int32_t* nodeOf = nullptr; // grid node -> stored node, -1 if not stored
    const int32_t* nodeAt = nullptr; // stored node -> grid node
    const int32_t* elemOf = nullptr; // grid voxel -> stored voxel, -1 if not stored
    const int32_t* elemAt = nullptr; // stored voxel -> grid voxel
    long long storedNodes = 0, storedElems = 0;
    TOPOPT_HD long long gridNodes() const { return (long long)(nx + 1) * (ny + 1) * (nz + 1); }
    TOPOPT_HD long long gridElems() const { return (long long)nx * ny * nz; }
    TOPOPT_HD long long nodes() const { return nodeAt ? storedNodes : gridNodes(); }   // stored counts
    TOPOPT_HD long long elems() const { return elemAt ? storedElems : gridElems(); }
};

// Precision model (docs/THEORY.md sections 3.5 and 3.7): `real` (float32) is used for the
// multigrid preconditioner, all per-voxel fields and the inner CG of the iterative
// refinement; the displacement, the load and the true residual are double. The vector
// kernels below are therefore templates, instantiated in kernels.cu for
// float and double (and the mixed combinations where noted).
template <class T> struct Ident { using type = T; };

// Upload a 24x24 unit element stiffness (row-major) to constant memory slot 0..7 (one per
// multigrid level; slot 0 is the fine level and is also used by the energy kernels).
void setElementStiffness(const double* ke576, int slot = 0);

// y = K x          (b == nullptr)
// y = b - K x      (b != nullptr)
// K is the masked operator M K M + (I - M); x must be zero on masked dofs.
// T = float or double (vector precision); Eh is always `real`.
template <class T>
void applyK(Dims d, const real* Eh, const uint8_t* mask, const T* x, const typename Ident<T>::type* b, T* y);

// effMask = userMask | (FixAll if no adjacent element has stiffness);
// invDiag[n] = 1 / (kdiag * sum of adjacent Eh), 0 where there is none.
// userMask is indexed by GRID node (it is kept for every grid node, 1 byte each); effMask and
// invDiag by stored node.
void buildDiag(Dims d, const real* Eh, const uint8_t* userMask, real kdiag, uint8_t* effMask, real* invDiag);

// Coarse Eh = factor * sum of the children Eh (factor 1/4 for full coarsening: 2h * mean modulus).
void coarsenEh(Dims fine, Dims coarse, real factor, const real* EhFine, real* EhCoarse);
// Coarse node fixed (per axis) if any of the 27 surrounding fine nodes is. Grid-indexed masks.
void coarsenMask(Dims fine, Dims coarse, const uint8_t* maskFine, uint8_t* maskCoarse);

// bc = P^T rf  (then masked with the coarse mask)
void restrictResidual(Dims fine, Dims coarse, const real* rf, const uint8_t* maskCoarse, real* bc);
// xf += P xc   (masked with the fine mask)
void prolongAdd(Dims fine, Dims coarse, const real* xc, const uint8_t* maskFine, real* xf);

// Chebyshev/Jacobi update:  d = c1*d + c2*invDiag*r ;  x += d
// mode 0: as written; mode 1: old d ignored and x = d (zero initial guess); mode 2: old d ignored, x += d.
// axisScale: per-component factor on invDiag (element diagonals differ per axis on
// semi-coarsened levels; 1 otherwise).
// Fused smoothing step: xOut = x + d_new, d_new = c1 d + c2 D^-1 (b - K x) (mode 0) or
// c2 D^-1 (b - K x) (mode 2), as applyK(x, b, r) followed by chebUpdate(r). xOut must not be x.
void applyKCheb(Dims d, const real* Eh, const uint8_t* mask, const real* x, const real* b, const real* invDiag, real* dd, real* xOut,
                real c1, real c2, int mode, real sx, real sy, real sz);
void chebUpdate(size_t nNodes, const real* invDiag, const real* r, real* d, real* x, real c1, real c2, int mode,
                real sx = 1, real sy = 1, real sz = 1);

// Level-1 BLAS on arrays of n scalars; float, double and mixed operands.
// Dot products always accumulate in double.
template <class A, class B> double dot(size_t n, const A* a, const B* b);
template <class X, class Y> void axpy(size_t n, double alpha, const X* x, Y* y);  // y += alpha x
template <class X, class Y> void xpay(size_t n, const X* x, double beta, Y* y);   // y = x + beta y
template <class In, class Out> void convert(size_t n, const In* in, Out* out);    // out = in
template <class T> void setZero(size_t n, T* x);
template <class T> void maskVector(size_t nNodes, const uint8_t* mask, T* x);     // zero masked dofs

// w[e] = u_e^T KE0 u_e, evaluated in double (multiply by Eh for twice the strain energy).
void elementEnergy(Dims d, const double* u, real* w);

// Stress post-processing (docs/THEORY.md section 8). For every voxel with
// rho >= threshold: vm[e] = von Mises stress [MPa] at the element centroid for
// SOLID material (Lame constants lambda, mu of E0), dmag[e] = mean nodal
// displacement magnitude [mm]. Both are 0 for voxels below the threshold.
void elementStress(Dims d, double h, double lambda, double mu, real threshold, const double* u, const real* rho, real* vm, real* dmag);

// ---- stress constraint (docs/THEORY.md section 11) ----
// sigma[e] = rho^q * solid von Mises at the centroid; 0 for voxels left out of the
// constraint (outside, rho == 0, keep-solid voxels if excludeSolid, fill < 0.5 if fill is given).
// `fill` (nullable everywhere below): partial-volume fractions, docs/THEORY.md section 14.
void stressRelaxed(Dims d, double h, double lambda, double mu, double q, const uint8_t* cls, bool excludeSolid,
                   const double* u, const real* rho, const real* fill, real* sigma);
// Adjoint load r = d(p-norm)/du, gathered per node (double), for p-norm value PN and exponent P.
void stressAdjointLoad(Dims d, double h, double lambda, double mu, double q, double P, double PN, const double* u,
                       const real* rho, const real* sigma, double* r);
// w[e] = a_e^T KE0 b_e  (bilinear form of two nodal fields on each element).
void elementBilinear(Dims d, const double* a, const double* b, real* w);
// out[e] = (sigma/PN)^(P-1) * q * sigma / rho  -  dEh/drho * w[e]      (d p-norm / d physical density)
void stressSensitivity(size_t n, const uint8_t* cls, const real* rho, const real* sigma, const real* w, double PN, double P,
                       double q, real E0H, real EminH, real penal, const real* fill, real* out);

// ---------------------------------------------------------------- design-field kernels (milestone 2)
// Element classes (uint8 per voxel), see core/problem.h: 0 Outside, 1 Design, 2 Solid, 3 Void.

// Density filter with cone weights w = max(0, R - dist), R in voxel units,
// restricted to in-part voxels (class != Outside).
//   filterWeights: invW[e] = 1 / sum_f w_ef
//   filterForward:   out_e = invW_e * sum_f w_ef in_f
//   filterTranspose: out_f = sum_e w_ef invW_e in_e          (exact transpose)
void filterWeights(Dims d, real R, const uint8_t* cls, real* invW);
void filterForward(Dims d, real R, const uint8_t* cls, const real* invW, const real* in, real* out);
void filterTranspose(Dims d, real R, const uint8_t* cls, const real* invW, const real* in, real* out);

// Smoothed Heaviside projection (beta <= 0: identity). Passive voxels are
// overridden: Solid -> 1, Void -> 0, Outside -> 0.
void projectDensity(size_t n, real beta, real eta, const uint8_t* cls, const real* xTilde, real* xPhys);
// g[e] *= d xPhys / d xTilde   (0 on passive voxels)
void projectChain(size_t n, real beta, real eta, const uint8_t* cls, const real* xTilde, real* g);

// SIMP: Eh = fill * (EminH + xPhys^p (E0H - EminH)); Outside -> 0. fill == nullptr: 1.
void simpModulus(size_t n, const uint8_t* cls, const real* xPhys, real E0H, real EminH, real p, const real* fill, real* Eh);
// dc[e] += -weight * fill * p xPhys^(p-1) (E0H - EminH) * w[e]     (w = u_e^T KE0 u_e)
void accumulateComplianceSens(size_t n, const uint8_t* cls, const real* xPhys, const real* w, real E0H, real EminH, real p, real weight,
                              const real* fill, real* dc);

// OC update on design voxels: xNew = clamp(x * sqrt(-dc / (lambda dv)), move limits, [0,1]).
void ocUpdate(size_t n, const uint8_t* cls, const real* x, const real* dc, const real* dv, real lambda, real move, real* xNew);

double sum(size_t n, const real* a);                 // double accumulation
void fill(size_t n, real value, real* x);

void sync();

// Launches an empty kernel and waits for it; returns the cudaError_t (e.g. no kernel image for
// this GPU's architecture). Used by gpuProblem() in device.h.
int probeKernelLaunch();

} // namespace topopt::gpu
