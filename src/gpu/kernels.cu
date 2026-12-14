// CUDA kernels for the matrix-free solver. Orchestration lives in solver.cpp.
#include "kernels.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace topopt::gpu {

namespace {

__constant__ float cKEf[8 * 576];
__constant__ double cKEd[8 * 576];
__device__ __forceinline__ const float* keOf(float, int slot) { return cKEf + 576 * slot; }
__device__ __forceinline__ const double* keOf(double, int slot) { return cKEd + 576 * slot; }

const int kThreads = 256;
const int kDotBlocks = 512;

inline int blocksFor(long long n) { return int((n + kThreads - 1) / kThreads); }
inline int blocksFor(size_t n) { return int((n + kThreads - 1) / kThreads); }

// Stored <-> grid index (identity when the level stores everything).
__device__ __forceinline__ long long gridNodeOf(const Dims& d, long long s) { return d.nodeAt ? (long long)d.nodeAt[s] : s; }
__device__ __forceinline__ long long storedNodeOf(const Dims& d, long long g) { return d.nodeOf ? (long long)d.nodeOf[g] : g; }
__device__ __forceinline__ long long gridElemOf(const Dims& d, long long s) { return d.elemAt ? (long long)d.elemAt[s] : s; }
__device__ __forceinline__ long long storedElemOf(const Dims& d, long long g) { return d.elemOf ? (long long)d.elemOf[g] : g; }

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}
void checkLaunch(const char* what) { check(cudaGetLastError(), what); }

// ---------------------------------------------------------------- operator
// (K x) at stored node n, before the boundary conditions: acc[0..2].
template <class T>
__device__ __forceinline__ void nodeKx(const Dims& d, const real* __restrict__ Eh, uint8_t m, long long n,
                                       const T* __restrict__ x, T acc[3]) {
    const int npx = d.nx + 1, npy = d.ny + 1;
    const long long gn = gridNodeOf(d, n);
    const int i = int(gn % npx), j = int((gn / npx) % npy), k = int(gn / ((long long)npx * npy));
    const T* ke = keOf(T(0), d.ke);
    acc[0] = acc[1] = acc[2] = 0;
    // Each element matrix has rigid translations in its null space, so K_e u_e = K_e (u_e - u_n)
    // with u_n this node's own displacement: the same product, but the large common part of a
    // smooth field is removed before multiplying. Without it float32 loses every digit of K p
    // when K p << |K| |p| (a thin plate bending: p^T K p came out negative), and double loses
    // some (THEORY 3.7).
    const T un0 = x[3 * n], un1 = x[3 * n + 1], un2 = x[3 * n + 2];
    if (m != 7) {
        for (int o = 0; o < 8; ++o) {
            const int ei = i - (o & 1), ej = j - ((o >> 1) & 1), ek = k - (o >> 2);
            if (ei < 0 || ej < 0 || ek < 0 || ei >= d.nx || ej >= d.ny || ek >= d.nz) continue;
            const long long es = storedElemOf(d, ei + (long long)d.nx * (ej + (long long)d.ny * ek));
            if (es < 0) continue;
            const T E = T(Eh[es]);
            if (E == T(0)) continue;
            T s0 = 0, s1 = 0, s2 = 0;
            const T* row = ke + (3 * o) * 24;
            for (int c = 0; c < 8; ++c) {
                const long long nb = storedNodeOf(d, (ei + (c & 1)) + (long long)npx * ((ej + ((c >> 1) & 1)) + (long long)npy * (ek + (c >> 2))));
                const T ux = x[3 * nb] - un0, uy = x[3 * nb + 1] - un1, uz = x[3 * nb + 2] - un2;
                const int col = 3 * c;
                s0 += row[col] * ux + row[col + 1] * uy + row[col + 2] * uz;
                s1 += row[24 + col] * ux + row[24 + col + 1] * uy + row[24 + col + 2] * uz;
                s2 += row[48 + col] * ux + row[48 + col + 1] * uy + row[48 + col + 2] * uz;
            }
            acc[0] += E * s0; acc[1] += E * s1; acc[2] += E * s2;
        }
    }
}

template <class T>
__global__ void kApplyK(Dims d, const real* __restrict__ Eh, const uint8_t* __restrict__ mask,
                        const T* __restrict__ x, const T* __restrict__ b, T* __restrict__ y) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= d.nodes()) return;
    const uint8_t m = mask[n];
    T acc[3];
    nodeKx(d, Eh, m, n, x, acc);
    for (int a = 0; a < 3; ++a) {
        const bool fixed = (m >> a) & 1;
        T v;
        if (b) v = fixed ? T(0) : b[3 * n + a] - acc[a];
        else   v = fixed ? x[3 * n + a] : acc[a];
        y[3 * n + a] = v;
    }
}

// One Chebyshev smoothing step fused with its residual: r = b - K x at this node (as kApplyK),
// then the update of kChebUpdate (mode 0 or 2) with the same arithmetic, writing the new iterate
// to xOut (not x: neighbouring threads still read x). Saves writing and re-reading r.
__global__ void kApplyKCheb(Dims d, const real* __restrict__ Eh, const uint8_t* __restrict__ mask, const real* __restrict__ x,
                            const real* __restrict__ b, const real* __restrict__ invDiag, real* __restrict__ dd,
                            real* __restrict__ xOut, real c1, real c2, int mode, real sx, real sy, real sz) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= d.nodes()) return;
    const uint8_t m = mask[n];
    real acc[3];
    nodeKx(d, Eh, m, n, x, acc);
    const real s = c2 * invDiag[n];
    const real sa[3] = {sx, sy, sz};
    for (int a = 0; a < 3; ++a) {
        const long long q = 3 * n + a;
        const real r = ((m >> a) & 1) ? real(0) : b[q] - acc[a];
        const real v = (mode ? real(0) : c1 * dd[q]) + (s * sa[a]) * r;
        dd[q] = v;
        xOut[q] = x[q] + v;
    }
}

__global__ void kBuildDiag(Dims d, const real* __restrict__ Eh, const uint8_t* __restrict__ userMask, real kdiag,
                           uint8_t* __restrict__ effMask, real* __restrict__ invDiag) {
    const int npx = d.nx + 1, npy = d.ny + 1;
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= d.nodes()) return;
    const long long gn = gridNodeOf(d, n);
    const int i = int(gn % npx), j = int((gn / npx) % npy), k = int(gn / ((long long)npx * npy));
    real sum = 0;
    for (int o = 0; o < 8; ++o) {
        const int ei = i - (o & 1), ej = j - ((o >> 1) & 1), ek = k - (o >> 2);
        if (ei < 0 || ej < 0 || ek < 0 || ei >= d.nx || ej >= d.ny || ek >= d.nz) continue;
        const long long es = storedElemOf(d, ei + (long long)d.nx * (ej + (long long)d.ny * ek));
        if (es >= 0) sum += Eh[es];
    }
    if (sum > real(0)) { effMask[n] = userMask[gn]; invDiag[n] = real(1) / (kdiag * sum); }
    else               { effMask[n] = 7;           invDiag[n] = 0; }
}

__global__ void kCoarsenEh(Dims f, Dims c, real factor, const real* __restrict__ Ef, real* __restrict__ Ec) {
    const int cx = c.nx, cy = c.ny;
    const int hb = c.halved;
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= c.elems()) return;
    const long long ge = gridElemOf(c, e);
    const int I = int(ge % cx), J = int((ge / cx) % cy), K = int(ge / ((long long)cx * cy));
    real s = 0;
    for (int o = 0; o < 8; ++o) {
        const int ox = o & 1, oy = (o >> 1) & 1, oz = o >> 2;
        if ((ox && !(hb & 1)) || (oy && !(hb & 2)) || (oz && !(hb & 4))) continue; // axis not halved: one child
        const int fi = (hb & 1) ? 2 * I + ox : I, fj = (hb & 2) ? 2 * J + oy : J, fk = (hb & 4) ? 2 * K + oz : K;
        const long long fs = storedElemOf(f, fi + (long long)f.nx * (fj + (long long)f.ny * fk));
        if (fs >= 0) s += Ef[fs];
    }
    Ec[e] = factor * s;
}

__global__ void kCoarsenMask(Dims f, Dims c, const uint8_t* __restrict__ mf, uint8_t* __restrict__ mc) {
    const int cpx = c.nx + 1, cpy = c.ny + 1, cpz = c.nz + 1;
    const int hb = c.halved;
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long long)cpx * cpy * cpz) return;
    const int I = int(n % cpx), J = int((n / cpx) % cpy), K = int(n / ((long long)cpx * cpy));
    uint8_t m = 0;
    const int rx = (hb & 1) ? 1 : 0, ry = (hb & 2) ? 1 : 0, rz = (hb & 4) ? 1 : 0;
    for (int dz = -rz; dz <= rz; ++dz)
        for (int dy = -ry; dy <= ry; ++dy)
            for (int dx = -rx; dx <= rx; ++dx) {
                const int i = rx ? 2 * I + dx : I, j = ry ? 2 * J + dy : J, k = rz ? 2 * K + dz : K;
                if (i < 0 || j < 0 || k < 0 || i > f.nx || j > f.ny || k > f.nz) continue;
                m |= mf[i + (long long)(f.nx + 1) * (j + (long long)(f.ny + 1) * k)];
            }
    mc[n] = m;
}

// ---------------------------------------------------------------- transfers
__global__ void kRestrict(Dims f, Dims c, const real* __restrict__ rf, const uint8_t* __restrict__ mc, real* __restrict__ bc) {
    const int cpx = c.nx + 1, cpy = c.ny + 1;
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= c.nodes()) return;
    const long long gn = gridNodeOf(c, n);
    const int I = int(gn % cpx), J = int((gn / cpx) % cpy), K = int(gn / ((long long)cpx * cpy));
    real s[3] = {0, 0, 0};
    const int hb = c.halved;
    const int rx = (hb & 1) ? 1 : 0, ry = (hb & 2) ? 1 : 0, rz = (hb & 4) ? 1 : 0;
    for (int dz = -rz; dz <= rz; ++dz)
        for (int dy = -ry; dy <= ry; ++dy)
            for (int dx = -rx; dx <= rx; ++dx) {
                const int i = rx ? 2 * I + dx : I, j = ry ? 2 * J + dy : J, k = rz ? 2 * K + dz : K;
                if (i < 0 || j < 0 || k < 0 || i > f.nx || j > f.ny || k > f.nz) continue;
                const real w = (dx ? real(0.5) : real(1)) * (dy ? real(0.5) : real(1)) * (dz ? real(0.5) : real(1));
                const long long nf = storedNodeOf(f, i + (long long)(f.nx + 1) * (j + (long long)(f.ny + 1) * k));
                if (nf < 0) continue; // not stored: its residual is zero
                s[0] += w * rf[3 * nf]; s[1] += w * rf[3 * nf + 1]; s[2] += w * rf[3 * nf + 2];
            }
    const uint8_t m = mc[n];
    for (int a = 0; a < 3; ++a) bc[3 * n + a] = ((m >> a) & 1) ? real(0) : s[a];
}

__global__ void kProlongAdd(Dims f, Dims cd, const real* __restrict__ xc, const uint8_t* __restrict__ mf, real* __restrict__ xf) {
    const int npx = f.nx + 1, npy = f.ny + 1;
    const int cpx = cd.nx + 1, cpy = cd.ny + 1;
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= f.nodes()) return;
    const long long gn = gridNodeOf(f, n);
    const int i = int(gn % npx), j = int((gn / npx) % npy), k = int(gn / ((long long)npx * npy));
    // Per halved axis: even index -> one coarse node, weight 1; odd -> two neighbours, weight 1/2
    // each. An axis that was not halved maps node i to coarse node i.
    const int hb = cd.halved;
    const int i0 = (hb & 1) ? i / 2 : i, j0 = (hb & 2) ? j / 2 : j, k0 = (hb & 4) ? k / 2 : k;
    const int ni = (hb & 1) ? (i & 1) + 1 : 1, nj = (hb & 2) ? (j & 1) + 1 : 1, nk = (hb & 4) ? (k & 1) + 1 : 1;
    const real w = real(1) / real(ni * nj * nk);
    real s[3] = {0, 0, 0};
    for (int c = 0; c < nk; ++c)
        for (int b = 0; b < nj; ++b)
            for (int a = 0; a < ni; ++a) {
                const long long nc = storedNodeOf(cd, (i0 + a) + (long long)cpx * ((j0 + b) + (long long)cpy * (k0 + c)));
                if (nc < 0) continue; // not stored: zero there
                s[0] += xc[3 * nc]; s[1] += xc[3 * nc + 1]; s[2] += xc[3 * nc + 2];
            }
    const uint8_t m = mf[n];
    for (int a = 0; a < 3; ++a)
        if (!((m >> a) & 1)) xf[3 * n + a] += w * s[a];
}

// ---------------------------------------------------------------- smoother / BLAS
__global__ void kChebUpdate(long long nNodes, const real* __restrict__ invDiag, const real* __restrict__ r,
                            real* __restrict__ dd, real* __restrict__ x, real c1, real c2, int mode, real sx, real sy, real sz) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nNodes) return;
    const real s = c2 * invDiag[n];
    const real sa[3] = {sx, sy, sz};
    for (int a = 0; a < 3; ++a) {
        const long long q = 3 * n + a;
        const real v = (mode ? real(0) : c1 * dd[q]) + (s * sa[a]) * r[q];
        dd[q] = v;
        x[q] = (mode == 1) ? v : x[q] + v;
    }
}

template <class A, class B>
__global__ void kDot(long long n, const A* __restrict__ a, const B* __restrict__ b, double* __restrict__ partial) {
    __shared__ double sh[kThreads];
    double s = 0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < n; q += stride) s += double(a[q]) * double(b[q]);
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) sh[threadIdx.x] += sh[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = sh[0];
}

template <class X, class Y>
__global__ void kAxpy(long long n, Y alpha, const X* __restrict__ x, Y* __restrict__ y) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q < n) y[q] += alpha * Y(x[q]);
}
template <class X, class Y>
__global__ void kXpay(long long n, const X* __restrict__ x, Y beta, Y* __restrict__ y) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q < n) y[q] = Y(x[q]) + beta * y[q];
}
template <class In, class Out>
__global__ void kConvert(long long n, const In* __restrict__ in, Out* __restrict__ out) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q < n) out[q] = Out(in[q]);
}
template <class T>
__global__ void kMask(long long nNodes, const uint8_t* __restrict__ mask, T* __restrict__ x) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nNodes) return;
    const uint8_t m = mask[n];
    for (int a = 0; a < 3; ++a)
        if ((m >> a) & 1) x[3 * n + a] = 0;
}

__global__ void kElementEnergy(Dims d, const double* __restrict__ u, real* __restrict__ w) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= d.elems()) return;
    const long long ge = gridElemOf(d, e);
    const int ei = int(ge % d.nx), ej = int((ge / d.nx) % d.ny), ek = int(ge / ((long long)d.nx * d.ny));
    const int npx = d.nx + 1, npy = d.ny + 1;
    double ue[24];
    for (int c = 0; c < 8; ++c) {
        const long long nb = storedNodeOf(d, (ei + (c & 1)) + (long long)npx * ((ej + ((c >> 1) & 1)) + (long long)npy * (ek + (c >> 2))));
        ue[3 * c] = u[3 * nb]; ue[3 * c + 1] = u[3 * nb + 1]; ue[3 * c + 2] = u[3 * nb + 2];
    }
    // u_e^T KE0 u_e is a small difference of large terms when the element moves almost rigidly.
    double s = 0;
    for (int r = 0; r < 24; ++r) {
        double t = 0;
        for (int c = 0; c < 24; ++c) t += cKEd[r * 24 + c] * ue[c];
        s += t * ue[r];
    }
    w[e] = real(s);
}

__global__ void kElementStress(Dims d, double h, double lambda, double mu, real threshold, const double* __restrict__ u,
                               const real* __restrict__ rho, real* __restrict__ vm, real* __restrict__ dmag) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= d.elems()) return;
    if (!(rho[e] >= threshold)) { vm[e] = 0; dmag[e] = 0; return; }
    const long long ge = gridElemOf(d, e);
    const int ei = int(ge % d.nx), ej = int((ge / d.nx) % d.ny), ek = int(ge / ((long long)d.nx * d.ny));
    const int npx = d.nx + 1, npy = d.ny + 1;
    // Strain at the centroid: dN/dx there is +-1/(4h) for every node, sign by which side the node is on.
    double exx = 0, eyy = 0, ezz = 0, gxy = 0, gyz = 0, gzx = 0, dm = 0;
    for (int c = 0; c < 8; ++c) {
        const long long nb = storedNodeOf(d, (ei + (c & 1)) + (long long)npx * ((ej + ((c >> 1) & 1)) + (long long)npy * (ek + (c >> 2))));
        const double ux = u[3 * nb], uy = u[3 * nb + 1], uz = u[3 * nb + 2];
        const double sx = (c & 1) ? 1.0 : -1.0, sy = ((c >> 1) & 1) ? 1.0 : -1.0, sz = (c >> 2) ? 1.0 : -1.0;
        exx += sx * ux; eyy += sy * uy; ezz += sz * uz;
        gxy += sy * ux + sx * uy; gyz += sz * uy + sy * uz; gzx += sx * uz + sz * ux;
        dm += sqrt(ux * ux + uy * uy + uz * uz);
    }
    const double f = 0.25 / h;
    exx *= f; eyy *= f; ezz *= f; gxy *= f; gyz *= f; gzx *= f;
    const double tr = exx + eyy + ezz;
    const double sxx = lambda * tr + 2 * mu * exx, syy = lambda * tr + 2 * mu * eyy, szz = lambda * tr + 2 * mu * ezz;
    const double txy = mu * gxy, tyz = mu * gyz, tzx = mu * gzx;
    const double v2 = 0.5 * ((sxx - syy) * (sxx - syy) + (syy - szz) * (syy - szz) + (szz - sxx) * (szz - sxx)) + 3.0 * (txy * txy + tyz * tyz + tzx * tzx);
    vm[e] = real(sqrt(v2));
    dmag[e] = real(dm / 8.0);
}

// ---------------------------------------------------------------- stress constraint
// Solid-material stress (Voigt: xx, yy, zz, xy, yz, zx) at the centroid of element (ei,ej,ek).
__device__ inline void centroidStress(Dims d, int ei, int ej, int ek, double fq, double lambda, double mu, const double* u, double sg[6]) {
    const int npx = d.nx + 1, npy = d.ny + 1;
    double exx = 0, eyy = 0, ezz = 0, gxy = 0, gyz = 0, gzx = 0;
    for (int c = 0; c < 8; ++c) {
        const long long nb = storedNodeOf(d, (ei + (c & 1)) + (long long)npx * ((ej + ((c >> 1) & 1)) + (long long)npy * (ek + (c >> 2))));
        const double ux = u[3 * nb], uy = u[3 * nb + 1], uz = u[3 * nb + 2];
        const double sx = (c & 1) ? 1.0 : -1.0, sy = ((c >> 1) & 1) ? 1.0 : -1.0, sz = (c >> 2) ? 1.0 : -1.0;
        exx += sx * ux; eyy += sy * uy; ezz += sz * uz;
        gxy += sy * ux + sx * uy; gyz += sz * uy + sy * uz; gzx += sx * uz + sz * ux;
    }
    exx *= fq; eyy *= fq; ezz *= fq; gxy *= fq; gyz *= fq; gzx *= fq;
    const double tr = exx + eyy + ezz;
    sg[0] = lambda * tr + 2 * mu * exx; sg[1] = lambda * tr + 2 * mu * eyy; sg[2] = lambda * tr + 2 * mu * ezz;
    sg[3] = mu * gxy; sg[4] = mu * gyz; sg[5] = mu * gzx;
}
__device__ inline double vonMisesOf(const double sg[6]) {
    return sqrt(0.5 * ((sg[0] - sg[1]) * (sg[0] - sg[1]) + (sg[1] - sg[2]) * (sg[1] - sg[2]) + (sg[2] - sg[0]) * (sg[2] - sg[0])) +
                3.0 * (sg[3] * sg[3] + sg[4] * sg[4] + sg[5] * sg[5]));
}

__global__ void kStressRelaxed(Dims d, double h, double lambda, double mu, double q, const uint8_t* __restrict__ cls, int excludeSolid,
                               const double* __restrict__ u, const real* __restrict__ rho, const real* __restrict__ fill, real* __restrict__ sigma) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= d.elems()) return;
    const uint8_t c = cls[e];
    if (c == 0 || (excludeSolid && c == 2) || !(rho[e] > real(0)) || (fill && fill[e] < real(0.5))) { sigma[e] = 0; return; }
    const long long ge = gridElemOf(d, e);
    const int ei = int(ge % d.nx), ej = int((ge / d.nx) % d.ny), ek = int(ge / ((long long)d.nx * d.ny));
    double sg[6];
    centroidStress(d, ei, ej, ek, 0.25 / h, lambda, mu, u, sg);
    sigma[e] = real(pow(double(rho[e]), q) * vonMisesOf(sg));
}

__global__ void kStressAdjointLoad(Dims d, double h, double lambda, double mu, double q, double P, double PN,
                                   const double* __restrict__ u, const real* __restrict__ rho, const real* __restrict__ sigma,
                                   double* __restrict__ r) {
    const int npx = d.nx + 1, npy = d.ny + 1;
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= d.nodes()) return;
    const long long gn = gridNodeOf(d, n);
    const int i = int(gn % npx), j = int((gn / npx) % npy), k = int(gn / ((long long)npx * npy));
    const double fq = 0.25 / h;
    double acc[3] = {0, 0, 0};
    for (int o = 0; o < 8; ++o) {
        const int ei = i - (o & 1), ej = j - ((o >> 1) & 1), ek = k - (o >> 2);
        if (ei < 0 || ej < 0 || ek < 0 || ei >= d.nx || ej >= d.ny || ek >= d.nz) continue;
        const long long e = storedElemOf(d, ei + (long long)d.nx * (ej + (long long)d.ny * ek));
        if (e < 0) continue;
        const double se = double(sigma[e]);
        if (!(se > 0.0)) continue;
        double sg[6];
        centroidStress(d, ei, ej, ek, fq, lambda, mu, u, sg);
        const double s1 = vonMisesOf(sg);
        if (!(s1 > 0.0)) continue;
        // d(p-norm)/d(sigma_e) * rho^q, then d(von Mises)/d(stress) mapped back through Hooke's law.
        const double cPN = pow(se / PN, P - 1.0) * pow(double(rho[e]), q);
        const double zxx = cPN * mu * (2 * sg[0] - sg[1] - sg[2]) / s1, zyy = cPN * mu * (2 * sg[1] - sg[0] - sg[2]) / s1,
                     zzz = cPN * mu * (2 * sg[2] - sg[0] - sg[1]) / s1;
        const double zxy = cPN * mu * 3 * sg[3] / s1, zyz = cPN * mu * 3 * sg[4] / s1, zzx = cPN * mu * 3 * sg[5] / s1;
        // This node is local corner o of the element.
        const double sx = (o & 1) ? 1.0 : -1.0, sy = ((o >> 1) & 1) ? 1.0 : -1.0, sz = (o >> 2) ? 1.0 : -1.0;
        acc[0] += fq * (sx * zxx + sy * zxy + sz * zzx);
        acc[1] += fq * (sy * zyy + sx * zxy + sz * zyz);
        acc[2] += fq * (sz * zzz + sy * zyz + sx * zzx);
    }
    r[3 * n] = acc[0]; r[3 * n + 1] = acc[1]; r[3 * n + 2] = acc[2];
}

__global__ void kElementBilinear(Dims d, const double* __restrict__ a, const double* __restrict__ b, real* __restrict__ w) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= d.elems()) return;
    const long long ge = gridElemOf(d, e);
    const int ei = int(ge % d.nx), ej = int((ge / d.nx) % d.ny), ek = int(ge / ((long long)d.nx * d.ny));
    const int npx = d.nx + 1, npy = d.ny + 1;
    double ae[24], be[24];
    for (int c = 0; c < 8; ++c) {
        const long long nb = storedNodeOf(d, (ei + (c & 1)) + (long long)npx * ((ej + ((c >> 1) & 1)) + (long long)npy * (ek + (c >> 2))));
        for (int q = 0; q < 3; ++q) { ae[3 * c + q] = a[3 * nb + q]; be[3 * c + q] = b[3 * nb + q]; }
    }
    double s = 0;
    for (int r = 0; r < 24; ++r) {
        double t = 0;
        for (int c = 0; c < 24; ++c) t += cKEd[r * 24 + c] * be[c];
        s += t * ae[r];
    }
    w[e] = real(s);
}

__global__ void kStressSens(long long n, const uint8_t* __restrict__ cls, const real* __restrict__ rho, const real* __restrict__ sigma,
                            const real* __restrict__ w, double PN, double P, double q, real E0H, real EminH, real penal,
                            const real* __restrict__ fill, real* __restrict__ out) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    if (cls[e] == 0) { out[e] = 0; return; }
    const double se = double(sigma[e]);
    double expl = 0;
    if (se > 0.0) expl = pow(se / PN, P - 1.0) * q * se / double(rho[e]);
    double dE = double((penal == real(1) ? real(1) : penal * pow(rho[e], penal - real(1))) * (E0H - EminH));
    if (fill) dE *= double(fill[e]);
    out[e] = real(expl - dE * double(w[e]));
}

// ---------------------------------------------------------------- design-field kernels
// mode 0: forward (out_e = invW_e * sum w in_f); mode 1: transpose; mode 2: weights (out = 1/sum w)
__global__ void kFilter(Dims d, real R, const uint8_t* __restrict__ cls, const real* __restrict__ invW,
                        const real* __restrict__ in, real* __restrict__ out, int mode) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= d.elems()) return;
    if (cls[e] == 0) { out[e] = 0; return; }
    const long long ge = gridElemOf(d, e);
    const int ei = int(ge % d.nx), ej = int((ge / d.nx) % d.ny), ek = int(ge / ((long long)d.nx * d.ny));
    const int rr = int(ceilf(float(R)));
    double s = 0;
    for (int dz = -rr; dz <= rr; ++dz) {
        const int fk = ek + dz;
        if (fk < 0 || fk >= d.nz) continue;
        for (int dy = -rr; dy <= rr; ++dy) {
            const int fj = ej + dy;
            if (fj < 0 || fj >= d.ny) continue;
            for (int dx = -rr; dx <= rr; ++dx) {
                const int fi = ei + dx;
                if (fi < 0 || fi >= d.nx) continue;
                const real w = R - sqrt(real(dx * dx + dy * dy + dz * dz));
                if (w <= real(0)) continue;
                const long long f = storedElemOf(d, fi + (long long)d.nx * (fj + (long long)d.ny * fk));
                if (f < 0 || cls[f] == 0) continue;
                if (mode == 0) s += double(w) * double(in[f]);
                else if (mode == 1) s += double(w) * double(in[f]) * double(invW[f]);
                else s += double(w);
            }
        }
    }
    if (mode == 0) out[e] = real(s * double(invW[e]));
    else if (mode == 1) out[e] = real(s);
    else out[e] = real(1.0 / s);
}

__device__ inline real heavisideDenom(real beta, real eta) { return tanh(beta * eta) + tanh(beta * (real(1) - eta)); }

__global__ void kProject(long long n, real beta, real eta, const uint8_t* __restrict__ cls,
                         const real* __restrict__ xt, real* __restrict__ xp) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const uint8_t c = cls[e];
    real v;
    if (c == 1) v = beta > real(0) ? (tanh(beta * eta) + tanh(beta * (xt[e] - eta))) / heavisideDenom(beta, eta) : xt[e];
    else v = (c == 2) ? real(1) : real(0);
    xp[e] = v;
}

__global__ void kProjectChain(long long n, real beta, real eta, const uint8_t* __restrict__ cls,
                              const real* __restrict__ xt, real* __restrict__ g) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    if (cls[e] != 1) { g[e] = 0; return; }
    if (beta > real(0)) {
        const real t = tanh(beta * (xt[e] - eta));
        g[e] *= beta * (real(1) - t * t) / heavisideDenom(beta, eta);
    }
}

__global__ void kSimp(long long n, const uint8_t* __restrict__ cls, const real* __restrict__ xp, real E0H, real EminH,
                      real p, const real* __restrict__ fill, real* __restrict__ Eh) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    real v = cls[e] == 0 ? real(0) : EminH + pow(xp[e], p) * (E0H - EminH);
    if (fill) v *= fill[e];
    Eh[e] = v;
}

__global__ void kAccumSens(long long n, const uint8_t* __restrict__ cls, const real* __restrict__ xp,
                           const real* __restrict__ w, real E0H, real EminH, real p, real weight, const real* __restrict__ fill,
                           real* __restrict__ dc) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    if (cls[e] == 0) return;
    // p x^(p-1); for p == 1 this is exactly 1 (pow(0,0) would be ambiguous).
    real dEdx = (p == real(1) ? real(1) : p * pow(xp[e], p - real(1))) * (E0H - EminH);
    if (fill) dEdx *= fill[e];
    dc[e] -= weight * dEdx * w[e];
}

__global__ void kOcUpdate(long long n, const uint8_t* __restrict__ cls, const real* __restrict__ x,
                          const real* __restrict__ dc, const real* __restrict__ dv, real lambda, real move,
                          real* __restrict__ xNew) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    if (cls[e] != 1) { xNew[e] = x[e]; return; }
    const real ratio = fmax(real(0), -dc[e]) / fmax(lambda * dv[e], real(1e-30));
    real v = x[e] * sqrt(ratio);
    v = fmin(v, x[e] + move); v = fmin(v, real(1));
    v = fmax(v, x[e] - move); v = fmax(v, real(0));
    xNew[e] = v;
}

__global__ void kSum(long long n, const real* __restrict__ a, double* __restrict__ partial) {
    __shared__ double sh[kThreads];
    double s = 0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < n; q += stride) s += double(a[q]);
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) sh[threadIdx.x] += sh[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = sh[0];
}

__global__ void kFill(long long n, real v, real* __restrict__ x) {
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q < n) x[q] = v;
}

double* dotScratch() {
    static double* p = nullptr;
    if (!p) check(cudaMalloc(&p, kDotBlocks * sizeof(double)), "cudaMalloc(dot scratch)");
    return p;
}

__global__ void kProbe(int* out) { if (out) *out = 1; }
} // namespace

// ---------------------------------------------------------------- wrappers
void setElementStiffness(const double* ke576, int slot) {
    if (slot < 0 || slot >= 8) throw std::runtime_error("setElementStiffness: slot out of range");
    float tmp[576];
    for (int q = 0; q < 576; ++q) tmp[q] = float(ke576[q]);
    check(cudaMemcpyToSymbol(cKEf, tmp, sizeof(tmp), size_t(slot) * sizeof(tmp)), "cudaMemcpyToSymbol(KE float)");
    check(cudaMemcpyToSymbol(cKEd, ke576, 576 * sizeof(double), size_t(slot) * 576 * sizeof(double)), "cudaMemcpyToSymbol(KE double)");
}

template <class T>
void applyK(Dims d, const real* Eh, const uint8_t* mask, const T* x, const typename Ident<T>::type* b, T* y) {
    kApplyK<T><<<blocksFor(d.nodes()), kThreads>>>(d, Eh, mask, x, b, y);
    checkLaunch("applyK");
}
template void applyK<float>(Dims, const real*, const uint8_t*, const float*, const float*, float*);
template void applyK<double>(Dims, const real*, const uint8_t*, const double*, const double*, double*);

void applyKCheb(Dims d, const real* Eh, const uint8_t* mask, const real* x, const real* b, const real* invDiag, real* dd, real* xOut,
                real c1, real c2, int mode, real sx, real sy, real sz) {
    kApplyKCheb<<<blocksFor(d.nodes()), kThreads>>>(d, Eh, mask, x, b, invDiag, dd, xOut, c1, c2, mode, sx, sy, sz);
    checkLaunch("applyKCheb");
}

void buildDiag(Dims d, const real* Eh, const uint8_t* userMask, real kdiag, uint8_t* effMask, real* invDiag) {
    kBuildDiag<<<blocksFor(d.nodes()), kThreads>>>(d, Eh, userMask, kdiag, effMask, invDiag);
    checkLaunch("buildDiag");
}
void coarsenEh(Dims f, Dims c, real factor, const real* Ef, real* Ec) {
    kCoarsenEh<<<blocksFor(c.elems()), kThreads>>>(f, c, factor, Ef, Ec);
    checkLaunch("coarsenEh");
}
void coarsenMask(Dims f, Dims c, const uint8_t* mf, uint8_t* mc) {
    kCoarsenMask<<<blocksFor(c.gridNodes()), kThreads>>>(f, c, mf, mc);
    checkLaunch("coarsenMask");
}
void restrictResidual(Dims f, Dims c, const real* rf, const uint8_t* mc, real* bc) {
    kRestrict<<<blocksFor(c.nodes()), kThreads>>>(f, c, rf, mc, bc);
    checkLaunch("restrict");
}
void prolongAdd(Dims f, Dims c, const real* xc, const uint8_t* mf, real* xf) {
    kProlongAdd<<<blocksFor(f.nodes()), kThreads>>>(f, c, xc, mf, xf);
    checkLaunch("prolongAdd");
}
void chebUpdate(size_t nNodes, const real* invDiag, const real* r, real* d, real* x, real c1, real c2, int mode, real sx, real sy, real sz) {
    kChebUpdate<<<blocksFor(nNodes), kThreads>>>((long long)nNodes, invDiag, r, d, x, c1, c2, mode, sx, sy, sz);
    checkLaunch("chebUpdate");
}
template <class A, class B> double dot(size_t n, const A* a, const B* b) {
    double* part = dotScratch();
    kDot<A, B><<<kDotBlocks, kThreads>>>((long long)n, a, b, part);
    checkLaunch("dot");
    double host[kDotBlocks];
    check(cudaMemcpy(host, part, sizeof(host), cudaMemcpyDeviceToHost), "cudaMemcpy(dot)");
    double s = 0;
    for (int q = 0; q < kDotBlocks; ++q) s += host[q];
    return s;
}
template double dot<float, float>(size_t, const float*, const float*);
template double dot<double, double>(size_t, const double*, const double*);
template double dot<double, float>(size_t, const double*, const float*);
template double dot<float, double>(size_t, const float*, const double*);

template <class X, class Y> void axpy(size_t n, double alpha, const X* x, Y* y) {
    kAxpy<X, Y><<<blocksFor(n), kThreads>>>((long long)n, Y(alpha), x, y);
    checkLaunch("axpy");
}
template void axpy<float, float>(size_t, double, const float*, float*);
template void axpy<float, double>(size_t, double, const float*, double*);
template void axpy<double, double>(size_t, double, const double*, double*);

template <class X, class Y> void xpay(size_t n, const X* x, double beta, Y* y) {
    kXpay<X, Y><<<blocksFor(n), kThreads>>>((long long)n, x, Y(beta), y);
    checkLaunch("xpay");
}
template void xpay<float, float>(size_t, const float*, double, float*);
template void xpay<float, double>(size_t, const float*, double, double*);
template void xpay<double, double>(size_t, const double*, double, double*);

template <class In, class Out> void convert(size_t n, const In* in, Out* out) {
    kConvert<In, Out><<<blocksFor(n), kThreads>>>((long long)n, in, out);
    checkLaunch("convert");
}
template void convert<double, float>(size_t, const double*, float*);
template void convert<float, double>(size_t, const float*, double*);
template void convert<double, double>(size_t, const double*, double*);
template void convert<float, float>(size_t, const float*, float*);

template <class T> void setZero(size_t n, T* x) { check(cudaMemset(x, 0, n * sizeof(T)), "cudaMemset"); }
template void setZero<float>(size_t, float*);
template void setZero<double>(size_t, double*);

template <class T> void maskVector(size_t nNodes, const uint8_t* mask, T* x) {
    kMask<T><<<blocksFor(nNodes), kThreads>>>((long long)nNodes, mask, x);
    checkLaunch("maskVector");
}
template void maskVector<float>(size_t, const uint8_t*, float*);
template void maskVector<double>(size_t, const uint8_t*, double*);

void elementEnergy(Dims d, const double* u, real* w) {
    kElementEnergy<<<blocksFor(d.elems()), kThreads>>>(d, u, w);
    checkLaunch("elementEnergy");
}
void elementStress(Dims d, double h, double lambda, double mu, real threshold, const double* u, const real* rho, real* vm, real* dmag) {
    kElementStress<<<blocksFor(d.elems()), kThreads>>>(d, h, lambda, mu, threshold, u, rho, vm, dmag);
    checkLaunch("elementStress");
}
void stressRelaxed(Dims d, double h, double lambda, double mu, double q, const uint8_t* cls, bool excludeSolid, const double* u, const real* rho,
                   const real* fill, real* sigma) {
    kStressRelaxed<<<blocksFor(d.elems()), kThreads>>>(d, h, lambda, mu, q, cls, excludeSolid ? 1 : 0, u, rho, fill, sigma);
    checkLaunch("stressRelaxed");
}
void stressAdjointLoad(Dims d, double h, double lambda, double mu, double q, double P, double PN, const double* u, const real* rho, const real* sigma, double* r) {
    kStressAdjointLoad<<<blocksFor(d.nodes()), kThreads>>>(d, h, lambda, mu, q, P, PN, u, rho, sigma, r);
    checkLaunch("stressAdjointLoad");
}
void elementBilinear(Dims d, const double* a, const double* b, real* w) {
    kElementBilinear<<<blocksFor(d.elems()), kThreads>>>(d, a, b, w);
    checkLaunch("elementBilinear");
}
void stressSensitivity(size_t n, const uint8_t* cls, const real* rho, const real* sigma, const real* w, double PN, double P, double q, real E0H, real EminH, real penal,
                       const real* fill, real* out) {
    kStressSens<<<blocksFor(n), kThreads>>>((long long)n, cls, rho, sigma, w, PN, P, q, E0H, EminH, penal, fill, out);
    checkLaunch("stressSensitivity");
}
void filterWeights(Dims d, real R, const uint8_t* cls, real* invW) {
    kFilter<<<blocksFor(d.elems()), kThreads>>>(d, R, cls, nullptr, nullptr, invW, 2);
    checkLaunch("filterWeights");
}
void filterForward(Dims d, real R, const uint8_t* cls, const real* invW, const real* in, real* out) {
    kFilter<<<blocksFor(d.elems()), kThreads>>>(d, R, cls, invW, in, out, 0);
    checkLaunch("filterForward");
}
void filterTranspose(Dims d, real R, const uint8_t* cls, const real* invW, const real* in, real* out) {
    kFilter<<<blocksFor(d.elems()), kThreads>>>(d, R, cls, invW, in, out, 1);
    checkLaunch("filterTranspose");
}
void projectDensity(size_t n, real beta, real eta, const uint8_t* cls, const real* xt, real* xp) {
    kProject<<<blocksFor(n), kThreads>>>((long long)n, beta, eta, cls, xt, xp);
    checkLaunch("projectDensity");
}
void projectChain(size_t n, real beta, real eta, const uint8_t* cls, const real* xt, real* g) {
    kProjectChain<<<blocksFor(n), kThreads>>>((long long)n, beta, eta, cls, xt, g);
    checkLaunch("projectChain");
}
void simpModulus(size_t n, const uint8_t* cls, const real* xp, real E0H, real EminH, real p, const real* fill, real* Eh) {
    kSimp<<<blocksFor(n), kThreads>>>((long long)n, cls, xp, E0H, EminH, p, fill, Eh);
    checkLaunch("simpModulus");
}
void accumulateComplianceSens(size_t n, const uint8_t* cls, const real* xp, const real* w, real E0H, real EminH, real p, real weight, const real* fill, real* dc) {
    kAccumSens<<<blocksFor(n), kThreads>>>((long long)n, cls, xp, w, E0H, EminH, p, weight, fill, dc);
    checkLaunch("accumulateComplianceSens");
}
void ocUpdate(size_t n, const uint8_t* cls, const real* x, const real* dc, const real* dv, real lambda, real move, real* xNew) {
    kOcUpdate<<<blocksFor(n), kThreads>>>((long long)n, cls, x, dc, dv, lambda, move, xNew);
    checkLaunch("ocUpdate");
}
double sum(size_t n, const real* a) {
    double* part = dotScratch();
    kSum<<<kDotBlocks, kThreads>>>((long long)n, a, part);
    checkLaunch("sum");
    double host[kDotBlocks];
    check(cudaMemcpy(host, part, sizeof(host), cudaMemcpyDeviceToHost), "cudaMemcpy(sum)");
    double s = 0;
    for (int q = 0; q < kDotBlocks; ++q) s += host[q];
    return s;
}
void fill(size_t n, real v, real* x) {
    kFill<<<blocksFor(n), kThreads>>>((long long)n, v, x);
    checkLaunch("fill");
}
void sync() { check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

int probeKernelLaunch() {
    kProbe<<<1, 1>>>(nullptr);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return static_cast<int>(e);
}

} // namespace topopt::gpu
