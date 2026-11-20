// Host part of GpuMMA that needs Eigen (kept out of nvcc).
#include <Eigen/Dense>
#include <vector>

namespace topopt::gpu {

void mmaDenseSolve(int n, const std::vector<double>& A, const std::vector<double>& b, std::vector<double>& x) {
    Eigen::MatrixXd M(n, n);
    Eigen::VectorXd r(n);
    for (int i = 0; i < n; ++i) {
        r[i] = b[i];
        for (int k = 0; k < n; ++k) M(i, k) = A[size_t(i) * n + k];
    }
    const Eigen::VectorXd s = M.fullPivLu().solve(r);
    x.assign(s.data(), s.data() + n);
}

} // namespace topopt::gpu
