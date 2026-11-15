#include "ref_fe.h"
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <stdexcept>

namespace topopt {

struct RefFE::Impl {
    Eigen::SparseMatrix<double> K;
    Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt;
    std::vector<uint8_t> fixed; // per dof, after auto-fixing zero-diagonal dofs
    size_t ndof = 0;
};

RefFE::RefFE(const Grid& g, const KE24& ke0, const std::vector<double>& Eh, const std::vector<uint8_t>& mask)
    : p_(new Impl) {
    const size_t ndof = g.numDofs();
    p_->ndof = ndof;
    if (Eh.size() != g.numElems() || mask.size() != g.numNodes()) throw std::runtime_error("RefFE: size mismatch");

    // Diagonal first, to find dofs with no stiffness at all.
    std::vector<double> diag(ndof, 0.0);
    for (int ek = 0; ek < g.nz; ++ek)
        for (int ej = 0; ej < g.ny; ++ej)
            for (int ei = 0; ei < g.nx; ++ei) {
                const double E = Eh[g.elem(ei, ej, ek)];
                if (E == 0) continue;
                for (int m = 0; m < 8; ++m) {
                    const size_t n = g.elemNode(ei, ej, ek, m);
                    for (int a = 0; a < 3; ++a) diag[3 * n + a] += E * ke0[(3 * m + a) * 24 + 3 * m + a];
                }
            }
    p_->fixed.assign(ndof, 0);
    for (size_t n = 0; n < g.numNodes(); ++n)
        for (int a = 0; a < 3; ++a)
            if ((mask[n] >> a) & 1 || diag[3 * n + a] == 0.0) p_->fixed[3 * n + a] = 1;

    std::vector<Eigen::Triplet<double>> trip;
    trip.reserve(g.numElems() * 300 + ndof);
    for (int ek = 0; ek < g.nz; ++ek)
        for (int ej = 0; ej < g.ny; ++ej)
            for (int ei = 0; ei < g.nx; ++ei) {
                const double E = Eh[g.elem(ei, ej, ek)];
                if (E == 0) continue;
                size_t dofs[24];
                for (int m = 0; m < 8; ++m) {
                    const size_t n = g.elemNode(ei, ej, ek, m);
                    for (int a = 0; a < 3; ++a) dofs[3 * m + a] = 3 * n + a;
                }
                for (int r = 0; r < 24; ++r) {
                    if (p_->fixed[dofs[r]]) continue;
                    for (int c = 0; c < 24; ++c) {
                        if (p_->fixed[dofs[c]] || dofs[c] > dofs[r]) continue; // lower triangle only
                        trip.emplace_back(int(dofs[r]), int(dofs[c]), E * ke0[r * 24 + c]);
                    }
                }
            }
    for (size_t d = 0; d < ndof; ++d)
        if (p_->fixed[d]) trip.emplace_back(int(d), int(d), 1.0);
    p_->K.resize(Eigen::Index(ndof), Eigen::Index(ndof));
    p_->K.setFromTriplets(trip.begin(), trip.end());
    p_->llt.compute(p_->K);
    if (p_->llt.info() != Eigen::Success)
        throw std::runtime_error("RefFE: Cholesky failed (structure not sufficiently supported?)");
}

RefFE::~RefFE() = default;

std::vector<double> RefFE::solve(const std::vector<double>& f) const {
    Eigen::VectorXd b(Eigen::Index(p_->ndof));
    for (size_t d = 0; d < p_->ndof; ++d) b[Eigen::Index(d)] = p_->fixed[d] ? 0.0 : f[d];
    Eigen::VectorXd x = p_->llt.solve(b);
    return std::vector<double>(x.data(), x.data() + x.size());
}

void RefFE::solve(const float* f, float* u) const {
    Eigen::VectorXd b(Eigen::Index(p_->ndof));
    for (size_t d = 0; d < p_->ndof; ++d) b[Eigen::Index(d)] = p_->fixed[d] ? 0.0 : double(f[d]);
    Eigen::VectorXd x = p_->llt.solve(b);
    for (size_t d = 0; d < p_->ndof; ++d) u[d] = float(x[Eigen::Index(d)]);
}

std::vector<double> RefFE::apply(const std::vector<double>& x) const {
    Eigen::Map<const Eigen::VectorXd> xv(x.data(), Eigen::Index(x.size()));
    Eigen::VectorXd y = p_->K.selfadjointView<Eigen::Lower>() * xv;
    return std::vector<double>(y.data(), y.data() + y.size());
}

size_t RefFE::nnzFactor() const {
    return size_t(Eigen::SparseMatrix<double>(p_->llt.matrixL()).nonZeros());
}

} // namespace topopt
