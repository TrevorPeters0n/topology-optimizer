// GPU MMA. Every kernel is a line-by-line port of a loop in src/core/mma.cpp;
// the host code below follows MMA::update / MMA::subsolve statement by statement
// so that the two can be compared iterate by iterate.
#include "mma_gpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace topopt::gpu {

// (m+1)x(m+1) dense solve with Eigen's full-pivot LU, as in the CPU class (mma_gpu_host.cpp:
// Eigen is kept out of nvcc). A is row-major.
void mmaDenseSolve(int n, const std::vector<double>& A, const std::vector<double>& b, std::vector<double>& x);

namespace {

constexpr int kMaxM = 16;
constexpr int kMaxK = 2 * kMaxM + kMaxM * (kMaxM + 1) / 2 + 2; // sums + maxima of the largest reduction
constexpr int kThreads = 256;
constexpr int kBlocks = 256;     // fixed: partial sums are combined in a fixed order (reproducible)
constexpr double kRaa0 = 1e-5;
// Barrier of the dual subsolver: the interior point's last (epsi from 1 by factors of 10 while > 1e-7).
constexpr double kDualBarrier = 1e-7;

struct Vec16 { double v[kMaxM]; };

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}

int gridFor(size_t n) { return int(std::min<size_t>(kBlocks, std::max<size_t>(1, (n + kThreads - 1) / kThreads))); }

// Block-level reduction of nsum sums followed by nmax maxima; one row of `partial` per block.
__device__ void blockReduce(const double* vals, int nsum, int nmax, double* partial) {
    __shared__ double sh[kThreads / 32][kMaxK];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int K = nsum + nmax;
    for (int q = 0; q < K; ++q) {
        double v = vals[q];
        for (int o = 16; o > 0; o >>= 1) {
            const double u = __shfl_down_sync(0xffffffffu, v, o);
            v = q < nsum ? v + u : fmax(v, u);
        }
        if (lane == 0) sh[w][q] = v;
    }
    __syncthreads();
    for (int q = threadIdx.x; q < K; q += blockDim.x) {
        double v = sh[0][q];
        for (int k = 1; k < kThreads / 32; ++k) v = q < nsum ? v + sh[k][q] : fmax(v, sh[k][q]);
        partial[size_t(blockIdx.x) * K + q] = v;
    }
}

__global__ void kFinal(const double* partial, int blocks, int nsum, int nmax, double* out) {
    const int K = nsum + nmax;
    for (int q = threadIdx.x; q < K; q += blockDim.x) {
        double v = partial[q];
        for (int b = 1; b < blocks; ++b) v = q < nsum ? v + partial[size_t(b) * K + q] : fmax(v, partial[size_t(b) * K + q]);
        out[q] = v;
    }
}

struct Asym { double init, incr, decr, albefa; };

// MMA::update, per-variable part. In: x, xold1, xold2, low, upp, df0 (in p0), dfdx (in P).
// Out: low, upp, alfa, beta, p0, q0, P, Q; xold2 <- xold1 <- x. Sums: sum_j P/ux1 + Q/xl1 per row.
__global__ void kPrep(size_t n, int m, int iter, Asym a, double xmin, double xmax, double move,
                      const double* __restrict__ x, double* xold1, double* xold2, double* low, double* upp,
                      double* alfa, double* beta, double* p0, double* q0, double* P, double* Q, double* partial) {
    double acc[kMaxM];
    for (int i = 0; i < m; ++i) acc[i] = 0;
    const double range = xmax - xmin;
    const double xmamiinv = 1.0 / fmax(range, 1e-5);
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x) {
        const double xj = x[j], o1 = xold1[j], o2 = xold2[j];
        double lo, up;
        if (iter < 3) {
            lo = xj - a.init * range;
            up = xj + a.init * range;
        } else {
            const double zzz = (xj - o1) * (o1 - o2);
            const double factor = zzz > 0 ? a.incr : (zzz < 0 ? a.decr : 1.0);
            lo = xj - factor * (o1 - low[j]);
            up = xj + factor * (upp[j] - o1);
            lo = fmin(fmax(lo, xj - 10 * range), xj - 0.01 * range);
            up = fmin(fmax(up, xj + 0.01 * range), xj + 10 * range);
        }
        low[j] = lo; upp[j] = up;
        alfa[j] = fmax(fmax(lo + a.albefa * (xj - lo), xj - move * range), xmin);
        beta[j] = fmin(fmin(up - a.albefa * (up - xj), xj + move * range), xmax);
        const double ux1 = up - xj, xl1 = xj - lo;
        const double ux2 = ux1 * ux1, xl2 = xl1 * xl1;
        {
            const double g = p0[j];
            const double pp = fmax(g, 0.0), qq = fmax(-g, 0.0);
            const double pq = 0.001 * (pp + qq) + kRaa0 * xmamiinv;
            p0[j] = (pp + pq) * ux2;
            q0[j] = (qq + pq) * xl2;
        }
        for (int i = 0; i < m; ++i) {
            const size_t ij = size_t(i) * n + j;
            const double g = P[ij];
            const double pp = fmax(g, 0.0), qq = fmax(-g, 0.0);
            const double pq = 0.001 * (pp + qq) + kRaa0 * xmamiinv;
            const double Pij = (pp + pq) * ux2, Qij = (qq + pq) * xl2;
            P[ij] = Pij; Q[ij] = Qij;
            acc[i] += Pij / ux1 + Qij / xl1;
        }
        xold2[j] = o1;
        xold1[j] = xj;
    }
    blockReduce(acc, m, 0, partial);
}

__global__ void kInit(size_t n, const double* alfa, const double* beta, double* x, double* xsi, double* eta) {
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x) {
        const double xj = 0.5 * (alfa[j] + beta[j]);
        x[j] = xj;
        xsi[j] = fmax(1.0 / (xj - alfa[j]), 1.0);
        eta[j] = fmax(1.0 / (beta[j] - xj), 1.0);
    }
}

struct SubArrays {
    const double *p0, *q0, *P, *Q, *low, *upp, *alfa, *beta;
};

// Residual of the perturbed KKT system, per-variable part: sums g_i (m), |r|^2; max |r|.
__global__ void kResidual(size_t n, int m, double epsi, Vec16 lam, SubArrays s, const double* __restrict__ x,
                          const double* __restrict__ xsi, const double* __restrict__ eta, double* partial) {
    double acc[kMaxM + 2];
    for (int i = 0; i < m + 2; ++i) acc[i] = 0;
    double& norm2 = acc[m];
    double& maxAbs = acc[m + 1];
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x) {
        double pl = s.p0[j], ql = s.q0[j];
        for (int i = 0; i < m; ++i) { pl += s.P[size_t(i) * n + j] * lam.v[i]; ql += s.Q[size_t(i) * n + j] * lam.v[i]; }
        const double ux1 = s.upp[j] - x[j], xl1 = x[j] - s.low[j];
        for (int i = 0; i < m; ++i) acc[i] += s.P[size_t(i) * n + j] / ux1 + s.Q[size_t(i) * n + j] / xl1;
        const double r1 = pl / (ux1 * ux1) - ql / (xl1 * xl1) - xsi[j] + eta[j];
        const double r2 = xsi[j] * (x[j] - s.alfa[j]) - epsi;
        const double r3 = eta[j] * (s.beta[j] - x[j]) - epsi;
        norm2 += r1 * r1; maxAbs = fmax(maxAbs, fabs(r1));
        norm2 += r2 * r2; maxAbs = fmax(maxAbs, fabs(r2));
        norm2 += r3 * r3; maxAbs = fmax(maxAbs, fabs(r3));
    }
    blockReduce(acc, m + 1, 1, partial);
}

// Newton system, per-variable part: sums g_i (m), t_i (m), A_ik lower triangle (m(m+1)/2).
__global__ void kNewton(size_t n, int m, double epsi, Vec16 lam, SubArrays s, const double* __restrict__ x,
                        const double* __restrict__ xsi, const double* __restrict__ eta, double* partial) {
    double acc[kMaxK];
    const int K = 2 * m + m * (m + 1) / 2;
    for (int i = 0; i < K; ++i) acc[i] = 0;
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x) {
        double pl = s.p0[j], ql = s.q0[j];
        for (int i = 0; i < m; ++i) { pl += s.P[size_t(i) * n + j] * lam.v[i]; ql += s.Q[size_t(i) * n + j] * lam.v[i]; }
        const double ux1 = s.upp[j] - x[j], xl1 = x[j] - s.low[j];
        const double ux2 = ux1 * ux1, xl2 = xl1 * xl1;
        const double xa = x[j] - s.alfa[j], bx = s.beta[j] - x[j];
        const double delx = pl / ux2 - ql / xl2 - epsi / xa + epsi / bx;
        const double diagx = 2 * (pl / (ux2 * ux1) + ql / (xl2 * xl1)) + xsi[j] / xa + eta[j] / bx;
        const double inv = 1.0 / diagx;
        double gg[kMaxM];
        for (int i = 0; i < m; ++i) {
            const double Pij = s.P[size_t(i) * n + j], Qij = s.Q[size_t(i) * n + j];
            acc[i] += Pij / ux1 + Qij / xl1;
            gg[i] = Pij / ux2 - Qij / xl2;
            acc[m + i] += gg[i] * delx * inv;
            for (int k = 0; k <= i; ++k) acc[2 * m + i * (i + 1) / 2 + k] += gg[i] * gg[k] * inv;
        }
    }
    blockReduce(acc, K, 0, partial);
}

// Dual of the barrier subproblem at multipliers lam (THEORY 6.5). Per variable, x(lam) minimizes
//   (p0 + lam.P)/(U - x) + (q0 + lam.Q)/(x - L) - eps log(x - alfa) - eps log(beta - x)
// on (alfa, beta): the root of an increasing function, by safeguarded Newton from the previous x.
// Writes x; sums g_i (m), the Lagrangian part sum_j [...] (1), and with wantHess the lower
// triangle of sum_j -dg_i/dx dg_k/dx / (d2/dx2 of the above) (m(m+1)/2).
__global__ void kDual(size_t n, int m, double eps, Vec16 lam, SubArrays s, int wantHess, double* __restrict__ x, double* partial) {
    double acc[kMaxK];
    const int K = m + 1 + (wantHess ? m * (m + 1) / 2 : 0);
    for (int i = 0; i < K; ++i) acc[i] = 0;
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x) {
        double pl = s.p0[j], ql = s.q0[j];
        for (int i = 0; i < m; ++i) { pl += s.P[size_t(i) * n + j] * lam.v[i]; ql += s.Q[size_t(i) * n + j] * lam.v[i]; }
        const double L = s.low[j], U = s.upp[j], a = s.alfa[j], b = s.beta[j];
        double lo = a, hi = b, xj = x[j];
        if (!(xj > a && xj < b)) xj = 0.5 * (a + b);
        for (int it = 0; it < 100; ++it) {
            const double iu = 1.0 / (U - xj), il = 1.0 / (xj - L), ia = 1.0 / (xj - a), ib = 1.0 / (b - xj);
            const double phi = pl * iu * iu - ql * il * il - eps * ia + eps * ib;
            const double dphi = 2 * (pl * iu * iu * iu + ql * il * il * il) + eps * (ia * ia + ib * ib);
            if (phi > 0) hi = xj; else lo = xj;
            double xn = xj - phi / dphi;
            if (!(xn > lo && xn < hi)) xn = 0.5 * (lo + hi);
            const bool done = !(fabs(xn - xj) > 1e-15 * (b - a));
            xj = xn;
            if (done) break;
        }
        x[j] = xj;
        const double iu = 1.0 / (U - xj), il = 1.0 / (xj - L), ia = 1.0 / (xj - a), ib = 1.0 / (b - xj);
        acc[m] += pl * iu + ql * il - eps * (log(xj - a) + log(b - xj));
        double gg[kMaxM];
        for (int i = 0; i < m; ++i) {
            const double Pij = s.P[size_t(i) * n + j], Qij = s.Q[size_t(i) * n + j];
            acc[i] += Pij * iu + Qij * il;
            gg[i] = Pij * iu * iu - Qij * il * il;
        }
        if (wantHess) {
            const double inv = 1.0 / (2 * (pl * iu * iu * iu + ql * il * il * il) + eps * (ia * ia + ib * ib));
            for (int i = 0; i < m; ++i)
                for (int k = 0; k <= i; ++k) acc[m + 1 + i * (i + 1) / 2 + k] -= gg[i] * gg[k] * inv;
        }
    }
    blockReduce(acc, K, 0, partial);
}

// Newton step in x (recomputing delx, diagx and G from the unchanged iterate) and the
// largest step keeping x, xsi, eta strictly feasible: max over 1.01 * (-d/v).
__global__ void kStep(size_t n, int m, double epsi, Vec16 lam, Vec16 dlam, SubArrays s, const double* __restrict__ x,
                      const double* __restrict__ xsi, const double* __restrict__ eta, double* dx, double* partial) {
    double stm = 1.0;
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x) {
        double pl = s.p0[j], ql = s.q0[j];
        for (int i = 0; i < m; ++i) { pl += s.P[size_t(i) * n + j] * lam.v[i]; ql += s.Q[size_t(i) * n + j] * lam.v[i]; }
        const double ux1 = s.upp[j] - x[j], xl1 = x[j] - s.low[j];
        const double ux2 = ux1 * ux1, xl2 = xl1 * xl1;
        const double xa = x[j] - s.alfa[j], bx = s.beta[j] - x[j];
        const double delx = pl / ux2 - ql / xl2 - epsi / xa + epsi / bx;
        const double diagx = 2 * (pl / (ux2 * ux1) + ql / (xl2 * xl1)) + xsi[j] / xa + eta[j] / bx;
        double t = 0;
        for (int i = 0; i < m; ++i) t += (s.P[size_t(i) * n + j] / ux2 - s.Q[size_t(i) * n + j] / xl2) * dlam.v[i];
        const double d = -(delx + t) / diagx;
        dx[j] = d;
        const double dxsi = -xsi[j] + epsi / xa - xsi[j] * d / xa;
        const double deta = -eta[j] + epsi / bx + eta[j] * d / bx;
        stm = fmax(stm, -1.01 * d / xa);
        stm = fmax(stm, 1.01 * d / bx);
        stm = fmax(stm, -1.01 * dxsi / xsi[j]);
        stm = fmax(stm, -1.01 * deta / eta[j]);
    }
    blockReduce(&stm, 0, 1, partial);
}

// Line-search trial point from the old iterate (xo, xsio, etao) and the step.
__global__ void kTrial(size_t n, double steg, double epsi, const double* alfa, const double* beta, const double* xo,
                       const double* xsio, const double* etao, const double* dx, double* x, double* xsi, double* eta) {
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x) {
        const double xa = xo[j] - alfa[j], bx = beta[j] - xo[j], d = dx[j];
        const double dxsi = -xsio[j] + epsi / xa - xsio[j] * d / xa;
        const double deta = -etao[j] + epsi / bx + etao[j] * d / bx;
        x[j] = xo[j] + steg * d;
        xsi[j] = xsio[j] + steg * dxsi;
        eta[j] = etao[j] + steg * deta;
    }
}

__global__ void kGather(size_t n, const uint32_t* idx, const real* src, double div, double* dst) {
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x)
        dst[j] = double(src[idx[j]]) / div;
}
__global__ void kScatter(size_t n, const uint32_t* idx, const double* src, real* dst) {
    for (size_t j = blockIdx.x * size_t(blockDim.x) + threadIdx.x; j < n; j += size_t(gridDim.x) * blockDim.x)
        dst[idx[j]] = real(src[j]);
}

Vec16 toVec(const std::vector<double>& v) {
    Vec16 r{};
    for (size_t i = 0; i < v.size() && i < size_t(kMaxM); ++i) r.v[i] = v[i];
    return r;
}

} // namespace

GpuMMA::GpuMMA(size_t n, int m) : n_(n), m_(m) {
    if (m < 1 || m > kMaxM) throw std::invalid_argument("GpuMMA: number of constraints must be 1..16");
    for (auto* b : {&x_, &xold1_, &xold2_, &low_, &upp_, &alfa_, &beta_, &p0_, &q0_, &xsi_, &eta_, &dx_, &xo_, &xsio_, &etao_})
        b->resize(n);
    P_.resize(size_t(m) * n);
    Q_.resize(size_t(m) * n);
    partial_.resize(size_t(kBlocks) * kMaxK);
    result_.resize(kMaxK);
}

namespace {
// Combine partials of `blocks` rows of nsum + nmax values and download them.
void finish(DeviceBuffer<double>& partial, DeviceBuffer<double>& result, int blocks, int nsum, int nmax, std::vector<double>& out) {
    kFinal<<<1, kThreads>>>(partial.data(), blocks, nsum, nmax, result.data());
    check(cudaGetLastError(), "MMA reduction");
    out.resize(size_t(nsum + nmax));
    deviceDownload(out.data(), result.data(), out.size() * sizeof(double));
}
} // namespace

void mmaGather(size_t n, const uint32_t* idx, const real* src, double div, double* dst) {
    kGather<<<gridFor(n), kThreads>>>(n, idx, src, div, dst);
    check(cudaGetLastError(), "MMA gather");
}
void mmaScatter(size_t n, const uint32_t* idx, const double* src, real* dst) {
    kScatter<<<gridFor(n), kThreads>>>(n, idx, src, dst);
    check(cudaGetLastError(), "MMA scatter");
}

void GpuMMA::update(std::vector<double>& x, const std::vector<double>& df0dx, const std::vector<double>& fval,
                    const std::vector<std::vector<double>>& dfdx, double xmin, double xmax, double move) {
    x_.upload(x);
    p0_.upload(df0dx);
    for (int i = 0; i < m_; ++i) deviceUpload(P_.data() + size_t(i) * n_, dfdx[i].data(), n_ * sizeof(double));
    update(fval, xmin, xmax, move);
    x_.download(x.data());
}

void GpuMMA::update(const std::vector<double>& fval, double xmin, double xmax, double move) {
    const size_t n = n_;
    const int m = m_;
    ++iter_;
    const int G = gridFor(n);
    kPrep<<<G, kThreads>>>(n, m, iter_, Asym{asyInit, asyIncr, asyDecr, albefa}, xmin, xmax, move, x_.data(), xold1_.data(),
                           xold2_.data(), low_.data(), upp_.data(), alfa_.data(), beta_.data(), p0_.data(), q0_.data(),
                           P_.data(), Q_.data(), partial_.data());
    check(cudaGetLastError(), "MMA prepare");
    std::vector<double> g;
    finish(partial_, result_, G, m, 0, g);
    std::vector<double> b(m);
    for (int i = 0; i < m; ++i) b[i] = g[i] - fval[i];
    subsolve(b);
}

// Newton on the dual W(lambda) of the barrier subproblem (THEORY 6.5). The barrier is the
// interior point's last one, so both solve the same problem: in topology optimization the
// gradients are ~1e-6 per variable, the size of the barrier terms, and the barrier there damps
// the step (the bar-hook bracket: design change 0.033 per iteration instead of the move limit
// 0.05); without it the trajectory changes and the stress constraint overshoots.
// With a_i = 0 (z decouples): y_i(lambda) minimizes c y + d y^2/2 - eps log y - lambda y, the
// slack s_i = eps / lambda_i, and
//   W = sum_j [...] + sum_i (c y + d y^2/2 - eps log y - lambda y + eps log lambda - lambda b),
//   dW/dlambda_i = g_i - y_i - b_i + eps / lambda_i   (the perturbed constraint residual).
// Converged when that residual is below 1e-11 (1 + |b_i|); false if not within 100 steps.
bool GpuMMA::subsolveDual(const std::vector<double>& b) {
    const size_t n = n_;
    const int m = m_;
    const int G = gridFor(n);
    const double c = cPenalty, d = dPenalty, eps = kDualBarrier;
    const SubArrays sa{p0_.data(), q0_.data(), P_.data(), Q_.data(), low_.data(), upp_.data(), alfa_.data(), beta_.data()};
    if (lamDual_.size() != size_t(m)) lamDual_.assign(size_t(m), 1.0);
    std::vector<double> lam = lamDual_, red;
    struct Eval { double W = 0, worst = 0; std::vector<double> grad, H; };
    auto yOf = [&](double l) { const double t = l - c; return (t + std::sqrt(t * t + 4 * d * eps)) / (2 * d); };
    auto evaluate = [&](const std::vector<double>& l, bool hess, Eval& e) {
        kDual<<<G, kThreads>>>(n, m, eps, toVec(l), sa, hess ? 1 : 0, x_.data(), partial_.data());
        check(cudaGetLastError(), "MMA dual");
        finish(partial_, result_, G, m + 1 + (hess ? m * (m + 1) / 2 : 0), 0, red);
        e.W = red[m];
        e.worst = 0;
        e.grad.assign(size_t(m), 0.0);
        for (int i = 0; i < m; ++i) {
            const double y = yOf(l[i]);
            e.W += c * y + 0.5 * d * y * y - eps * std::log(y) - l[i] * y + eps * std::log(l[i]) - l[i] * b[i];
            e.grad[i] = red[i] - y - b[i] + eps / l[i];
            e.worst = std::max(e.worst, std::abs(e.grad[i]) / (1.0 + std::abs(b[i])));
        }
        if (!std::isfinite(e.W)) e.worst = std::numeric_limits<double>::infinity();
        if (hess) {
            e.H.assign(size_t(m) * m, 0.0);
            for (int i = 0; i < m; ++i)
                for (int k = 0; k <= i; ++k) e.H[size_t(i) * m + k] = e.H[size_t(k) * m + i] = red[m + 1 + i * (i + 1) / 2 + k];
            for (int i = 0; i < m; ++i) {
                const double t = l[i] - c;
                e.H[size_t(i) * m + i] -= (1 + t / std::sqrt(t * t + 4 * d * eps)) / (2 * d) + eps / (l[i] * l[i]);
            }
        }
    };
    Eval e, t;
    newtonSteps_ = 0;
    for (int it = 0; it < 100; ++it) {
        evaluate(lam, true, e);
        lastResidual_ = e.worst;
        if (e.worst <= 1e-11) { lamDual_ = lam; return true; }
        if (!std::isfinite(e.worst)) break;
        ++newtonSteps_;
        std::vector<double> A(static_cast<size_t>(m) * m), sol;
        for (size_t k = 0; k < A.size(); ++k) A[k] = -e.H[k]; // positive definite
        mmaDenseSolve(m, A, e.grad, sol);
        // Keep lambda > 0 (fraction to the boundary), then backtrack: accept a rise of W
        // (Armijo) or, where W's round-off hides the rise, a halved residual.
        double step = 1.0, slope = 0;
        for (int i = 0; i < m; ++i) {
            if (sol[i] < 0) step = std::min(step, 0.99 * lam[i] / -sol[i]);
            slope += e.grad[i] * sol[i];
        }
        bool moved = false;
        for (int ls = 0; ls < 60; ++ls, step *= 0.5) {
            std::vector<double> ln(static_cast<size_t>(m));
            for (int i = 0; i < m; ++i) ln[i] = lam[i] + step * sol[i];
            evaluate(ln, false, t);
            if (std::isfinite(t.W) && (t.W >= e.W + 1e-4 * step * slope || t.worst <= 0.5 * e.worst)) { lam = ln; moved = true; break; }
        }
        if (!moved) break;
    }
    lamDual_.assign(size_t(m), 1.0); // start the next one afresh
    return false;
}

void GpuMMA::subsolve(const std::vector<double>& b) {
    if (dualSubsolver) {
        const bool ok = subsolveDual(b);
        static const bool compare = std::getenv("TOPOPT_MMA_COMPARE") != nullptr;
        if (compare) {
            std::vector<double> xd(n_), xi(n_);
            x_.download(xd.data());
            const std::vector<double> lamD = lamDual_;
            dualSubsolver = false;
            subsolve(b);
            dualSubsolver = true;
            x_.download(xi.data());
            double dm = 0;
            for (size_t j = 0; j < n_; ++j) dm = std::max(dm, std::abs(xd[j] - xi[j]));
            std::printf("[mma] dual %s, max |x_dual - x_ip| %.3e, lambda", ok ? "ok" : "FAILED", dm);
            for (double l : lamD) std::printf(" %.4e", l);
            std::printf(", b");
            for (double v : b) std::printf(" %.4e", v);
            std::printf("\n");
            x_.upload(xd);
        }
        if (ok) return;
        ++dualFallbacks_;
    }
    const size_t n = n_;
    const int m = m_;
    const int G = gridFor(n);
    const double epsimin = 1e-7;
    const double c = cPenalty, d = dPenalty;
    const SubArrays sa{p0_.data(), q0_.data(), P_.data(), Q_.data(), low_.data(), upp_.data(), alfa_.data(), beta_.data()};

    std::vector<double> y(m, 1.0), lam(m, 1.0), mu(m, std::max(1.0, 0.5 * c)), s(m, 1.0);
    double z = 1.0, zet = 1.0;
    kInit<<<G, kThreads>>>(n, alfa_.data(), beta_.data(), x_.data(), xsi_.data(), eta_.data());
    check(cudaGetLastError(), "MMA init");

    std::vector<double> gvec(m), red;
    auto residual = [&](double epsi, double& maxAbs) {
        kResidual<<<G, kThreads>>>(n, m, epsi, toVec(lam), sa, x_.data(), xsi_.data(), eta_.data(), partial_.data());
        check(cudaGetLastError(), "MMA residual");
        finish(partial_, result_, G, m + 1, 1, red);
        double norm2 = red[m];
        maxAbs = red[m + 1];
        auto add = [&](double r) { norm2 += r * r; maxAbs = std::max(maxAbs, std::abs(r)); };
        for (int i = 0; i < m; ++i) {
            gvec[i] = red[i];
            add(c + d * y[i] - mu[i] - lam[i]);
            add(gvec[i] - y[i] + s[i] - b[i]);
            add(mu[i] * y[i] - epsi);
            add(lam[i] * s[i] - epsi);
        }
        add(a0 - zet);
        add(zet * z - epsi);
        return std::sqrt(norm2);
    };

    std::vector<double> dy(m), dlam(m), dmu(m), ds(m), dely(m), dellam(m), diagy(m);
    std::vector<double> yo(m), lamo(m), muo(m), so(m);
    double epsi = 1.0, resMax = 0;
    newtonSteps_ = 0;
    while (epsi > epsimin) {
        double resNorm = residual(epsi, resMax);
        int ittt = 0;
        while (resMax > 0.9 * epsi && ittt < 200) {
            ++ittt;
            ++newtonSteps_;
            kNewton<<<G, kThreads>>>(n, m, epsi, toVec(lam), sa, x_.data(), xsi_.data(), eta_.data(), partial_.data());
            check(cudaGetLastError(), "MMA Newton system");
            const int K = 2 * m + m * (m + 1) / 2;
            finish(partial_, result_, G, K, 0, red);
            const int M1 = m + 1;
            std::vector<double> AAv(size_t(M1) * M1, 0.0), bb(M1), sol;
            auto AA = [&](int r, int q) -> double& { return AAv[size_t(r) * M1 + q]; };
            for (int i = 0; i < m; ++i) {
                gvec[i] = red[i];
                const double t = red[m + i];
                dely[i] = c + d * y[i] - lam[i] - epsi / y[i];
                dellam[i] = gvec[i] - y[i] - b[i] + epsi / lam[i];
                diagy[i] = d + mu[i] / y[i];
                bb[i] = dellam[i] + dely[i] / diagy[i] - t;
                AA(i, i) = s[i] / lam[i] + 1.0 / diagy[i];
                for (int k = 0; k <= i; ++k) {
                    const double a = red[2 * m + i * (i + 1) / 2 + k];
                    AA(i, k) += a;
                    if (k != i) AA(k, i) += a;
                }
            }
            const double delz = a0 - epsi / z;
            bb[m] = delz;
            AA(m, m) = -zet / z;
            mmaDenseSolve(M1, AAv, bb, sol);
            for (int i = 0; i < m; ++i) dlam[i] = sol[i];
            const double dz = sol[m];

            kStep<<<G, kThreads>>>(n, m, epsi, toVec(lam), toVec(dlam), sa, x_.data(), xsi_.data(), eta_.data(), dx_.data(),
                                   partial_.data());
            check(cudaGetLastError(), "MMA step");
            finish(partial_, result_, G, 0, 1, red);
            double stm = std::max(1.0, red[0]);
            for (int i = 0; i < m; ++i) {
                dy[i] = -dely[i] / diagy[i] + dlam[i] / diagy[i];
                dmu[i] = -mu[i] + epsi / y[i] - mu[i] * dy[i] / y[i];
                ds[i] = -s[i] + epsi / lam[i] - s[i] * dlam[i] / lam[i];
                stm = std::max(stm, -1.01 * dy[i] / y[i]);
                stm = std::max(stm, -1.01 * dlam[i] / lam[i]);
                stm = std::max(stm, -1.01 * dmu[i] / mu[i]);
                stm = std::max(stm, -1.01 * ds[i] / s[i]);
            }
            const double dzet = -zet + epsi / z - zet * dz / z;
            stm = std::max(stm, -1.01 * dz / z);
            stm = std::max(stm, -1.01 * dzet / zet);
            double steg = 1.0 / stm;

            std::swap(x_, xo_); std::swap(xsi_, xsio_); std::swap(eta_, etao_);
            yo = y; lamo = lam; muo = mu; so = s;
            const double zo = z, zeto = zet;
            int itto = 0;
            double resNew = 2 * resNorm;
            while (resNew > resNorm && itto < 50) {
                ++itto;
                kTrial<<<G, kThreads>>>(n, steg, epsi, alfa_.data(), beta_.data(), xo_.data(), xsio_.data(), etao_.data(),
                                        dx_.data(), x_.data(), xsi_.data(), eta_.data());
                check(cudaGetLastError(), "MMA line search");
                for (int i = 0; i < m; ++i) {
                    y[i] = yo[i] + steg * dy[i];
                    lam[i] = lamo[i] + steg * dlam[i];
                    mu[i] = muo[i] + steg * dmu[i];
                    s[i] = so[i] + steg * ds[i];
                }
                z = zo + steg * dz;
                zet = zeto + steg * dzet;
                resNew = residual(epsi, resMax);
                steg *= 0.5;
            }
            resNorm = resNew;
        }
        epsi *= 0.1;
    }
    lastResidual_ = resMax;
}

} // namespace topopt::gpu
