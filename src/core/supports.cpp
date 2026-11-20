#include "supports.h"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace topopt {

namespace {

// Face-connected pieces of the part. Returns the number of pieces; label[e] = piece or -1.
int labelPieces(const Problem& p, std::vector<int>& label) {
    const Grid& g = p.grid;
    label.assign(g.numElems(), -1);
    int pieces = 0;
    std::vector<size_t> stack;
    for (size_t s = 0; s < label.size(); ++s) {
        if (p.cls[s] == Outside || label[s] >= 0) continue;
        label[s] = pieces;
        stack.push_back(s);
        while (!stack.empty()) {
            const size_t e = stack.back();
            stack.pop_back();
            const int i = int(e % g.nx), j = int((e / g.nx) % g.ny), k = int(e / (size_t(g.nx) * g.ny));
            const int nb[6][3] = {{i - 1, j, k}, {i + 1, j, k}, {i, j - 1, k}, {i, j + 1, k}, {i, j, k - 1}, {i, j, k + 1}};
            for (const auto& q : nb) {
                if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] >= g.nx || q[1] >= g.ny || q[2] >= g.nz) continue;
                const size_t f = g.elem(q[0], q[1], q[2]);
                if (p.cls[f] == Outside || label[f] >= 0) continue;
                label[f] = pieces;
                stack.push_back(f);
            }
        }
        ++pieces;
    }
    return pieces;
}

void normalize(double v[3]) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n > 0) for (int a = 0; a < 3; ++a) v[a] /= n;
    // Sign convention: first clearly non-zero component positive (stable, readable output).
    for (int a = 0; a < 3; ++a) {
        if (std::abs(v[a]) < 1e-9) { v[a] = 0; continue; }
        if (v[a] < 0) for (int b = 0; b < 3; ++b) v[b] = -v[b];
        break;
    }
    for (int a = 0; a < 3; ++a) if (std::abs(v[a]) < 1e-9) v[a] = 0;
}

} // namespace

std::vector<FreeMotion> findFreeMotions(const Problem& p) {
    const Grid& g = p.grid;
    std::vector<int> label;
    const int pieces = labelPieces(p, label);
    // Centroid and size of every piece.
    std::vector<size_t> count(pieces, 0);
    std::vector<std::array<double, 3>> centre(pieces, {0, 0, 0}), lo(pieces, {1e300, 1e300, 1e300}), hi(pieces, {-1e300, -1e300, -1e300});
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const int q = label[g.elem(i, j, k)];
                if (q < 0) continue;
                ++count[q];
                const double c[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
                for (int a = 0; a < 3; ++a) {
                    centre[q][a] += c[a];
                    lo[q][a] = std::min(lo[q][a], c[a] - 0.5 * g.h);
                    hi[q][a] = std::max(hi[q][a], c[a] + 0.5 * g.h);
                }
            }
    std::vector<double> L(pieces);
    for (int q = 0; q < pieces; ++q) {
        for (int a = 0; a < 3; ++a) centre[q][a] /= double(count[q]);
        L[q] = 0.5 * std::sqrt((hi[q][0] - lo[q][0]) * (hi[q][0] - lo[q][0]) + (hi[q][1] - lo[q][1]) * (hi[q][1] - lo[q][1]) +
                               (hi[q][2] - lo[q][2]) * (hi[q][2] - lo[q][2]));
    }
    using Mat6 = Eigen::Matrix<double, 6, 6>;
    std::vector<FreeMotion> out;
    for (size_t c = 0; c < p.cases.size(); ++c) {
        const LoadCase& lc = p.cases[c];
        if (!lc.enabled || lc.weight == 0.0 || lc.fixed.size() != g.numNodes()) continue;
        // Per piece: M = sum over its fixed dofs of r r^T, r = the rigid-body modes evaluated at that
        // dof: translations t_a and rotations e_a x (x - centre) / L (scaled so all six are O(1)).
        std::vector<Mat6> M(pieces, Mat6::Zero());
        for (int k = 0; k <= g.nz; ++k)
            for (int j = 0; j <= g.ny; ++j)
                for (int i = 0; i <= g.nx; ++i) {
                    const uint8_t bits = lc.fixed[g.node(i, j, k)];
                    if (!bits) continue;
                    // The pieces this node belongs to (it can touch two pieces at an edge or corner).
                    int seen[8], ns = 0;
                    for (int o = 0; o < 8; ++o) {
                        const int ei = i - (o & 1), ej = j - ((o >> 1) & 1), ek = k - (o >> 2);
                        if (ei < 0 || ej < 0 || ek < 0 || ei >= g.nx || ej >= g.ny || ek >= g.nz) continue;
                        const int q = label[g.elem(ei, ej, ek)];
                        if (q < 0 || std::find(seen, seen + ns, q) != seen + ns) continue;
                        seen[ns++] = q;
                    }
                    for (int s = 0; s < ns; ++s) {
                        const int q = seen[s];
                        const double d[3] = {(g.origin[0] + i * g.h - centre[q][0]) / L[q], (g.origin[1] + j * g.h - centre[q][1]) / L[q],
                                             (g.origin[2] + k * g.h - centre[q][2]) / L[q]};
                        // rot[axis][k] = (e_k x d)_axis: e0 x d = (0, -dz, dy), e1 x d = (dz, 0, -dx), e2 x d = (-dy, dx, 0).
                        const double rot[3][3] = {{0, d[2], -d[1]}, {-d[2], 0, d[0]}, {d[1], -d[0], 0}};
                        for (int ax = 0; ax < 3; ++ax) {
                            if (!((bits >> ax) & 1)) continue;
                            Eigen::Matrix<double, 6, 1> r;
                            r << double(ax == 0), double(ax == 1), double(ax == 2), rot[ax][0], rot[ax][1], rot[ax][2];
                            M[q] += r * r.transpose();
                        }
                    }
                }
        for (int q = 0; q < pieces; ++q) {
            const Eigen::SelfAdjointEigenSolver<Mat6> es(M[q]);
            const double tol = std::max(1e-9, 1e-12 * M[q].trace());
            std::vector<int> freeIdx;
            for (int m = 0; m < 6; ++m) if (es.eigenvalues()[m] <= tol) freeIdx.push_back(m);
            if (freeIdx.empty()) continue;
            const int kf = int(freeIdx.size());
            Eigen::MatrixXd V(6, kf);
            for (int m = 0; m < kf; ++m) V.col(m) = es.eigenvectors().col(freeIdx[m]);
            // Split the free subspace into pure translations (no rotation part) and the rest:
            // right singular vectors of the rotation block with zero singular value are translations.
            const Eigen::MatrixXd R = V.bottomRows(3);
            const Eigen::JacobiSVD<Eigen::MatrixXd> svd(R, Eigen::ComputeFullV);
            const Eigen::VectorXd sv = svd.singularValues();
            const Eigen::MatrixXd W = svd.matrixV();
            for (int m = 0; m < kf; ++m) {
                const bool isRot = m < sv.size() && sv[m] > 1e-6;
                const Eigen::VectorXd v = V * W.col(m);
                FreeMotion fm;
                fm.loadCase = int(c);
                fm.component = q;
                fm.componentVoxels = count[q];
                for (int a = 0; a < 3; ++a) fm.centre[a] = centre[q][a];
                fm.rotation = isRot;
                if (!isRot) {
                    for (int a = 0; a < 3; ++a) fm.axis[a] = v[a];
                    normalize(fm.axis);
                } else {
                    // Displacement u(x) = t + w x (x - centre), w = rotation part / L. Points on the axis
                    // move only along w: p = centre + (w x t) / |w|^2.
                    const double t[3] = {v[0], v[1], v[2]};
                    const double w[3] = {v[3] / L[q], v[4] / L[q], v[5] / L[q]};
                    const double w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
                    const double wxt[3] = {w[1] * t[2] - w[2] * t[1], w[2] * t[0] - w[0] * t[2], w[0] * t[1] - w[1] * t[0]};
                    for (int a = 0; a < 3; ++a) { fm.point[a] = centre[q][a] + wxt[a] / w2; fm.axis[a] = w[a]; }
                    normalize(fm.axis);
                }
                out.push_back(fm);
            }
        }
    }
    return out;
}

std::string FreeMotion::describe(const std::vector<LoadCase>& cases) const {
    char buf[512];
    const std::string name = loadCase >= 0 && loadCase < int(cases.size()) ? cases[loadCase].name : "?";
    char where[160] = "";
    std::snprintf(where, sizeof where, " (the piece of %zu voxels around (%.4g, %.4g, %.4g) mm)", componentVoxels, centre[0], centre[1], centre[2]);
    if (!rotation)
        std::snprintf(buf, sizeof buf, "Load case '%s': the supports leave a free motion: translation along (%.3g, %.3g, %.3g)%s.", name.c_str(),
                      axis[0], axis[1], axis[2], component > 0 || componentVoxels == 0 ? where : "");
    else
        std::snprintf(buf, sizeof buf, "Load case '%s': the supports leave a free motion: rotation about the axis along (%.3g, %.3g, %.3g) through (%.4g, %.4g, %.4g) mm%s.",
                      name.c_str(), axis[0], axis[1], axis[2], point[0], point[1], point[2], component > 0 ? where : "");
    return buf;
}

std::vector<std::string> supportWarnings(const Problem& p) {
    std::vector<std::string> w;
    const std::vector<FreeMotion> fm = findFreeMotions(p);
    bool multiPiece = false;
    for (const auto& m : fm) multiPiece = multiPiece || m.component > 0;
    for (const auto& m : fm) {
        std::string s = m.describe(p.cases);
        if (multiPiece && m.component == 0) {
            char where[160];
            std::snprintf(where, sizeof where, " [piece of %zu voxels around (%.4g, %.4g, %.4g) mm]", m.componentVoxels, m.centre[0], m.centre[1], m.centre[2]);
            s += where;
        }
        w.push_back(s + " The solver cannot converge until it is held (add or extend a support).");
    }
    return w;
}

} // namespace topopt
