#include "mma.h"
#include "parallel.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace topopt {

namespace {
// Per-thread accumulators for the reductions over the n variables.
struct alignas(64) Acc {
    double norm2 = 0, maxAbs = 0, stm = 1.0;
    std::vector<double> g, t, a; // sizes m, m, m*m
    void reset(int m) {
        norm2 = 0; maxAbs = 0; stm = 1.0;
        g.assign(m, 0.0); t.assign(m, 0.0); a.assign(size_t(m) * m, 0.0);
    }
    void add(double r) { norm2 += r * r; maxAbs = std::max(maxAbs, std::abs(r)); }
};
} // namespace

MMA::MMA(int n, int m) : n_(n), m_(m), xold1_(n), xold2_(n), low_(n), upp_(n) {
    if (m < 1 || m > 16) throw std::invalid_argument("MMA: number of constraints must be 1..16");
}

void MMA::update(std::vector<double>& x, const std::vector<double>& df0dx, const std::vector<double>& fval,
                 const std::vector<std::vector<double>>& dfdx, const std::vector<double>& xmin,
                 const std::vector<double>& xmax, double move) {
    const int n = n_, m = m_;
    const double raa0 = 1e-5;
    ++iter_;
    const int T = parallelThreads(size_t(n));
    std::vector<Acc> acc(T);
    for (auto& a : acc) a.reset(m);

    std::vector<double> alfa(n), beta(n), p0(n), q0(n);
    std::vector<std::vector<double>> P(m, std::vector<double>(n)), Q(m, std::vector<double>(n));
    const int iter = iter_;
    parallelFor(size_t(n), T, [&](size_t jb, size_t je, int tid) {
        Acc& A = acc[tid];
        for (size_t j = jb; j < je; ++j) {
            const double range = xmax[j] - xmin[j];
            // --- asymptotes
            if (iter < 3) {
                low_[j] = x[j] - asyInit * range;
                upp_[j] = x[j] + asyInit * range;
            } else {
                const double zzz = (x[j] - xold1_[j]) * (xold1_[j] - xold2_[j]);
                const double factor = zzz > 0 ? asyIncr : (zzz < 0 ? asyDecr : 1.0);
                low_[j] = x[j] - factor * (xold1_[j] - low_[j]);
                upp_[j] = x[j] + factor * (upp_[j] - xold1_[j]);
                low_[j] = std::clamp(low_[j], x[j] - 10 * range, x[j] - 0.01 * range);
                upp_[j] = std::clamp(upp_[j], x[j] + 0.01 * range, x[j] + 10 * range);
            }
            // --- move limits and the convex separable approximation
            alfa[j] = std::max({low_[j] + albefa * (x[j] - low_[j]), x[j] - move * range, xmin[j]});
            beta[j] = std::min({upp_[j] - albefa * (upp_[j] - x[j]), x[j] + move * range, xmax[j]});
            const double xmamiinv = 1.0 / std::max(range, 1e-5);
            const double ux1 = upp_[j] - x[j], xl1 = x[j] - low_[j];
            const double ux2 = ux1 * ux1, xl2 = xl1 * xl1;
            {
                const double pp = std::max(df0dx[j], 0.0), qq = std::max(-df0dx[j], 0.0);
                const double pq = 0.001 * (pp + qq) + raa0 * xmamiinv;
                p0[j] = (pp + pq) * ux2;
                q0[j] = (qq + pq) * xl2;
            }
            for (int i = 0; i < m; ++i) {
                const double g = dfdx[i][j];
                const double pp = std::max(g, 0.0), qq = std::max(-g, 0.0);
                const double pq = 0.001 * (pp + qq) + raa0 * xmamiinv;
                P[i][j] = (pp + pq) * ux2;
                Q[i][j] = (qq + pq) * xl2;
                A.g[i] += P[i][j] / ux1 + Q[i][j] / xl1;
            }
        }
    });
    std::vector<double> b(m, 0.0);
    for (int i = 0; i < m; ++i) {
        for (const auto& a : acc) b[i] += a.g[i];
        b[i] -= fval[i];
    }

    xold2_ = xold1_;
    xold1_ = x;
    subsolve(alfa, beta, p0, q0, P, Q, b, x);
}

void MMA::subsolve(const std::vector<double>& alfa, const std::vector<double>& beta, const std::vector<double>& p0,
                   const std::vector<double>& q0, const std::vector<std::vector<double>>& P,
                   const std::vector<std::vector<double>>& Q, const std::vector<double>& b, std::vector<double>& x) {
    const int n = n_, m = m_;
    const double epsimin = 1e-7;
    const std::vector<double>& low = low_;
    const std::vector<double>& upp = upp_;
    const double c = cPenalty, d = dPenalty;
    const int T = parallelThreads(size_t(n));
    std::vector<Acc> acc(T);

    std::vector<double> y(m, 1.0), lam(m, 1.0), mu(m, std::max(1.0, 0.5 * c)), s(m, 1.0);
    std::vector<double> xsi(n), eta(n);
    double z = 1.0, zet = 1.0;
    parallelFor(size_t(n), T, [&](size_t jb, size_t je, int) {
        for (size_t j = jb; j < je; ++j) {
            x[j] = 0.5 * (alfa[j] + beta[j]);
            xsi[j] = std::max(1.0 / (x[j] - alfa[j]), 1.0);
            eta[j] = std::max(1.0 / (beta[j] - x[j]), 1.0);
        }
    });

    std::vector<double> gvec(m);
    // Residual of the perturbed KKT system; returns the 2-norm, sets the max-norm.
    auto residual = [&](double epsi, double& maxAbs) {
        for (auto& a : acc) a.reset(m);
        parallelFor(size_t(n), T, [&](size_t jb, size_t je, int tid) {
            Acc& A = acc[tid];
            for (size_t j = jb; j < je; ++j) {
                double pl = p0[j], ql = q0[j];
                for (int i = 0; i < m; ++i) { pl += P[i][j] * lam[i]; ql += Q[i][j] * lam[i]; }
                const double ux1 = upp[j] - x[j], xl1 = x[j] - low[j];
                for (int i = 0; i < m; ++i) A.g[i] += P[i][j] / ux1 + Q[i][j] / xl1;
                A.add(pl / (ux1 * ux1) - ql / (xl1 * xl1) - xsi[j] + eta[j]);
                A.add(xsi[j] * (x[j] - alfa[j]) - epsi);
                A.add(eta[j] * (beta[j] - x[j]) - epsi);
            }
        });
        Acc tot; tot.reset(m);
        for (const auto& a : acc) {
            tot.norm2 += a.norm2; tot.maxAbs = std::max(tot.maxAbs, a.maxAbs);
            for (int i = 0; i < m; ++i) tot.g[i] += a.g[i];
        }
        for (int i = 0; i < m; ++i) {
            gvec[i] = tot.g[i];
            tot.add(c + d * y[i] - mu[i] - lam[i]);
            tot.add(gvec[i] - y[i] + s[i] - b[i]);
            tot.add(mu[i] * y[i] - epsi);
            tot.add(lam[i] * s[i] - epsi);
        }
        tot.add(a0 - zet);      // a_i = 0
        tot.add(zet * z - epsi);
        maxAbs = tot.maxAbs;
        return std::sqrt(tot.norm2);
    };

    std::vector<double> dx(n), dxsi(n), deta(n), delx(n), diagx(n);
    std::vector<double> dy(m), dlam(m), dmu(m), ds(m), dely(m), dellam(m), diagy(m);
    std::vector<std::vector<double>> GG(m, std::vector<double>(n));
    std::vector<double> xo(n), xsio(n), etao(n), yo(m), lamo(m), muo(m), so(m);

    double epsi = 1.0;
    double resMax = 0;
    while (epsi > epsimin) {
        double resNorm = residual(epsi, resMax);
        int ittt = 0;
        while (resMax > 0.9 * epsi && ittt < 200) {
            ++ittt;
            // Newton direction (x, xsi, eta, y, mu, s eliminated -> (m+1) x (m+1) system in lam, z).
            for (auto& a : acc) a.reset(m);
            parallelFor(size_t(n), T, [&](size_t jb, size_t je, int tid) {
                Acc& A = acc[tid];
                double gg[16]; // m is small; guarded below
                for (size_t j = jb; j < je; ++j) {
                    double pl = p0[j], ql = q0[j];
                    for (int i = 0; i < m; ++i) { pl += P[i][j] * lam[i]; ql += Q[i][j] * lam[i]; }
                    const double ux1 = upp[j] - x[j], xl1 = x[j] - low[j];
                    const double ux2 = ux1 * ux1, xl2 = xl1 * xl1;
                    const double xa = x[j] - alfa[j], bx = beta[j] - x[j];
                    delx[j] = pl / ux2 - ql / xl2 - epsi / xa + epsi / bx;
                    diagx[j] = 2 * (pl / (ux2 * ux1) + ql / (xl2 * xl1)) + xsi[j] / xa + eta[j] / bx;
                    const double inv = 1.0 / diagx[j];
                    for (int i = 0; i < m; ++i) {
                        A.g[i] += P[i][j] / ux1 + Q[i][j] / xl1;
                        gg[i] = P[i][j] / ux2 - Q[i][j] / xl2;
                        GG[i][j] = gg[i];
                        A.t[i] += gg[i] * delx[j] * inv;
                        for (int k = 0; k <= i; ++k) A.a[size_t(i) * m + k] += gg[i] * gg[k] * inv;
                    }
                }
            });
            Eigen::MatrixXd AA = Eigen::MatrixXd::Zero(m + 1, m + 1);
            Eigen::VectorXd bb(m + 1);
            for (int i = 0; i < m; ++i) {
                double g = 0, t = 0;
                for (const auto& a : acc) { g += a.g[i]; t += a.t[i]; }
                gvec[i] = g;
                dely[i] = c + d * y[i] - lam[i] - epsi / y[i];
                dellam[i] = gvec[i] - y[i] - b[i] + epsi / lam[i];
                diagy[i] = d + mu[i] / y[i];
                bb[i] = dellam[i] + dely[i] / diagy[i] - t;
                AA(i, i) = s[i] / lam[i] + 1.0 / diagy[i];
                for (int k = 0; k <= i; ++k) {
                    double a = 0;
                    for (const auto& ac : acc) a += ac.a[size_t(i) * m + k];
                    AA(i, k) += a;
                    if (k != i) AA(k, i) += a;
                }
            }
            const double delz = a0 - epsi / z; // a_i = 0
            bb[m] = delz;
            AA(m, m) = -zet / z;
            const Eigen::VectorXd sol = AA.fullPivLu().solve(bb);
            for (int i = 0; i < m; ++i) dlam[i] = sol[i];
            const double dz = sol[m];

            // Step in x, xsi, eta and the largest step keeping everything strictly feasible (factor 1.01).
            for (auto& a : acc) a.reset(m);
            parallelFor(size_t(n), T, [&](size_t jb, size_t je, int tid) {
                double stm = 1.0;
                for (size_t j = jb; j < je; ++j) {
                    double t = 0;
                    for (int i = 0; i < m; ++i) t += GG[i][j] * dlam[i];
                    dx[j] = -(delx[j] + t) / diagx[j];
                    const double xa = x[j] - alfa[j], bx = beta[j] - x[j];
                    dxsi[j] = -xsi[j] + epsi / xa - xsi[j] * dx[j] / xa;
                    deta[j] = -eta[j] + epsi / bx + eta[j] * dx[j] / bx;
                    stm = std::max(stm, -1.01 * dx[j] / xa);
                    stm = std::max(stm, 1.01 * dx[j] / bx);
                    stm = std::max(stm, -1.01 * dxsi[j] / xsi[j]);
                    stm = std::max(stm, -1.01 * deta[j] / eta[j]);
                }
                acc[tid].stm = stm;
            });
            double stm = 1.0;
            for (const auto& a : acc) stm = std::max(stm, a.stm);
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

            xo.swap(x); xsio.swap(xsi); etao.swap(eta); // old values now in xo, xsio, etao
            yo = y; lamo = lam; muo = mu; so = s;
            const double zo = z, zeto = zet;
            int itto = 0;
            double resNew = 2 * resNorm;
            while (resNew > resNorm && itto < 50) {
                ++itto;
                parallelFor(size_t(n), T, [&](size_t jb, size_t je, int) {
                    for (size_t j = jb; j < je; ++j) {
                        x[j] = xo[j] + steg * dx[j];
                        xsi[j] = xsio[j] + steg * dxsi[j];
                        eta[j] = etao[j] + steg * deta[j];
                    }
                });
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

} // namespace topopt
