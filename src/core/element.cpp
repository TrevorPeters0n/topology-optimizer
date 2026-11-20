#include "element.h"
#include <Eigen/Dense>
#include <cmath>

namespace topopt {

std::array<double, 36> isotropicD(double E, double nu) {
    const double lam = E * nu / ((1 + nu) * (1 - 2 * nu));
    const double mu = E / (2 * (1 + nu));
    std::array<double, 36> D{};
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) D[a * 6 + b] = lam;
        D[a * 6 + a] = lam + 2 * mu;
        D[(a + 3) * 6 + (a + 3)] = mu;
    }
    return D;
}

std::array<double, 144> strainDisp(double xi, double eta, double zeta, double h) {
    std::array<double, 144> B{};
    const double p[3] = {xi, eta, zeta};
    for (int m = 0; m < 8; ++m) {
        const int c[3] = {m & 1, (m >> 1) & 1, m >> 2};
        // N_m = prod_a (c_a ? p_a : 1 - p_a);  dN/dp_a = (c_a ? 1 : -1) * prod_{b != a}(...)
        double f[3], df[3];
        for (int a = 0; a < 3; ++a) {
            f[a] = c[a] ? p[a] : 1 - p[a];
            df[a] = c[a] ? 1.0 : -1.0;
        }
        const double dN[3] = {df[0] * f[1] * f[2] / h, f[0] * df[1] * f[2] / h, f[0] * f[1] * df[2] / h};
        const int col = 3 * m;
        B[0 * 24 + col + 0] = dN[0];                               // e_xx
        B[1 * 24 + col + 1] = dN[1];                               // e_yy
        B[2 * 24 + col + 2] = dN[2];                               // e_zz
        B[3 * 24 + col + 0] = dN[1]; B[3 * 24 + col + 1] = dN[0];  // g_xy
        B[4 * 24 + col + 1] = dN[2]; B[4 * 24 + col + 2] = dN[1];  // g_yz
        B[5 * 24 + col + 2] = dN[0]; B[5 * 24 + col + 0] = dN[2];  // g_zx
    }
    return B;
}

KE24 elementStiffness(double nu) {
    using Mat6 = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;
    using MatB = Eigen::Matrix<double, 6, 24, Eigen::RowMajor>;
    const auto Darr = isotropicD(1.0, nu);
    const Mat6 D = Eigen::Map<const Mat6>(Darr.data());
    Eigen::Matrix<double, 24, 24, Eigen::RowMajor> K = Eigen::Matrix<double, 24, 24, Eigen::RowMajor>::Zero();
    const double g[2] = {0.5 - 0.5 / std::sqrt(3.0), 0.5 + 0.5 / std::sqrt(3.0)};
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c) {
                const auto Barr = strainDisp(g[a], g[b], g[c], 1.0);
                const MatB B = Eigen::Map<const MatB>(Barr.data());
                K += B.transpose() * D * B * 0.125; // weight 1/2 per direction, |J| = 1
            }
    K = 0.5 * (K + K.transpose().eval()); // remove round-off asymmetry
    KE24 out;
    Eigen::Map<Eigen::Matrix<double, 24, 24, Eigen::RowMajor>>(out.data()) = K;
    return out;
}

KE24 elementStiffnessBox(double nu, double ax, double ay, double az) {
    using Mat6 = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;
    using MatB = Eigen::Matrix<double, 6, 24, Eigen::RowMajor>;
    const auto Darr = isotropicD(1.0, nu);
    const Mat6 D = Eigen::Map<const Mat6>(Darr.data());
    Eigen::Matrix<double, 24, 24, Eigen::RowMajor> K = Eigen::Matrix<double, 24, 24, Eigen::RowMajor>::Zero();
    const double g[2] = {0.5 - 0.5 / std::sqrt(3.0), 0.5 + 0.5 / std::sqrt(3.0)};
    const double hh[3] = {ax, ay, az};
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c) {
                // strainDisp for a unit cube, then scale each derivative column by 1/h_axis.
                auto Barr = strainDisp(g[a], g[b], g[c], 1.0);
                // Rows: xx(dx), yy(dy), zz(dz), xy(dy | dx), yz(dz | dy), zx(dx | dz). Column 3m+k is
                // displacement component k; the derivative it carries depends on the row.
                for (int m = 0; m < 8; ++m) {
                    const int col = 3 * m;
                    Barr[0 * 24 + col + 0] /= hh[0];
                    Barr[1 * 24 + col + 1] /= hh[1];
                    Barr[2 * 24 + col + 2] /= hh[2];
                    Barr[3 * 24 + col + 0] /= hh[1]; Barr[3 * 24 + col + 1] /= hh[0];
                    Barr[4 * 24 + col + 1] /= hh[2]; Barr[4 * 24 + col + 2] /= hh[1];
                    Barr[5 * 24 + col + 2] /= hh[0]; Barr[5 * 24 + col + 0] /= hh[2];
                }
                const MatB B = Eigen::Map<const MatB>(Barr.data());
                K += B.transpose() * D * B * (0.125 * ax * ay * az);
            }
    K = 0.5 * (K + K.transpose().eval());
    KE24 out;
    Eigen::Map<Eigen::Matrix<double, 24, 24, Eigen::RowMajor>>(out.data()) = K;
    return out;
}

double jacobiEigenBound(const KE24& ke) {
    Eigen::Matrix<double, 24, 24> K = Eigen::Map<const Eigen::Matrix<double, 24, 24, Eigen::RowMajor>>(ke.data());
    // Symmetric similarity transform D^-1/2 K D^-1/2 has the same eigenvalues as D^-1 K.
    Eigen::Matrix<double, 24, 1> s = K.diagonal().cwiseSqrt().cwiseInverse();
    Eigen::Matrix<double, 24, 24> S = s.asDiagonal() * K * s.asDiagonal();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 24, 24>> es(S, Eigen::EigenvaluesOnly);
    return es.eigenvalues().maxCoeff();
}

} // namespace topopt
