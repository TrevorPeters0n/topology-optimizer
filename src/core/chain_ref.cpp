#include "chain_ref.h"
#include "element.h"
#include "ref_fe.h"
#include <cmath>

namespace topopt {

namespace {

// Cone filter restricted to in-part voxels. transpose=false: out_e = sum_f w in_f / W_e;
// transpose=true: out_f = sum_e w in_e / W_e.
struct Filter {
    const Grid& g;
    const std::vector<uint8_t>& cls;
    double R;
    std::vector<double> W;

    Filter(const Grid& g_, const std::vector<uint8_t>& cls_, double R_) : g(g_), cls(cls_), R(R_), W(g_.numElems(), 0.0) {
        forEachPair([&](size_t e, size_t, double w) { W[e] += w; });
    }
    template <class F> void forEachPair(F&& fn) const {
        const int rr = int(std::ceil(R));
        for (int ek = 0; ek < g.nz; ++ek)
            for (int ej = 0; ej < g.ny; ++ej)
                for (int ei = 0; ei < g.nx; ++ei) {
                    const size_t e = g.elem(ei, ej, ek);
                    if (cls[e] == Outside) continue;
                    for (int dz = -rr; dz <= rr; ++dz)
                        for (int dy = -rr; dy <= rr; ++dy)
                            for (int dx = -rr; dx <= rr; ++dx) {
                                const int fi = ei + dx, fj = ej + dy, fk = ek + dz;
                                if (fi < 0 || fj < 0 || fk < 0 || fi >= g.nx || fj >= g.ny || fk >= g.nz) continue;
                                const double w = R - std::sqrt(double(dx * dx + dy * dy + dz * dz));
                                if (w <= 0) continue;
                                const size_t f = g.elem(fi, fj, fk);
                                if (cls[f] == Outside) continue;
                                fn(e, f, w);
                            }
                }
    }
    std::vector<double> forward(const std::vector<double>& in) const {
        std::vector<double> out(in.size(), 0.0);
        forEachPair([&](size_t e, size_t f, double w) { out[e] += w * in[f] / W[e]; });
        return out;
    }
    std::vector<double> transpose(const std::vector<double>& in) const {
        std::vector<double> out(in.size(), 0.0);
        forEachPair([&](size_t e, size_t f, double w) { out[f] += w * in[e] / W[e]; });
        return out;
    }
};

} // namespace

RefEval evaluateRef(const Problem& prob, const OptSettings& set, const std::vector<double>& xIn, double penal,
                    double beta, bool wantGrad) {
    const Grid& g = prob.grid;
    const size_t ne = g.numElems(), nn = g.numNodes();
    RefEval res;
    std::vector<double> x = xIn;
    size_t nInPart = 0;
    for (size_t e = 0; e < ne; ++e) {
        if (prob.cls[e] == Solid) x[e] = 1;
        else if (prob.cls[e] != Design) x[e] = 0;
        nInPart += prob.cls[e] != Outside;
    }
    double R = set.rmin / g.h;
    if (R <= 0) R = 1e-3;
    const Filter filt(g, prob.cls, R);
    const std::vector<double> xt = filt.forward(x);

    const double eta = set.eta;
    const double den = beta > 0 ? std::tanh(beta * eta) + std::tanh(beta * (1 - eta)) : 1.0;
    std::vector<double> xp(ne), dproj(ne, 0.0);
    for (size_t e = 0; e < ne; ++e) {
        const uint8_t c = prob.cls[e];
        if (c == Design) {
            if (beta > 0) {
                const double t = std::tanh(beta * (xt[e] - eta));
                xp[e] = (std::tanh(beta * eta) + t) / den;
                dproj[e] = beta * (1 - t * t) / den;
            } else { xp[e] = xt[e]; dproj[e] = 1; }
        } else xp[e] = (c == Solid) ? 1.0 : 0.0;
        if (c != Outside) res.volume += xp[e];
    }
    res.volume /= double(nInPart);

    const double E0H = prob.material.E * g.h, EminH = set.eminRatio * E0H;
    std::vector<double> Eh(ne);
    for (size_t e = 0; e < ne; ++e) Eh[e] = prob.cls[e] == Outside ? 0.0 : EminH + std::pow(xp[e], penal) * (E0H - EminH);

    const KE24 ke = elementStiffness(prob.material.nu);
    std::vector<double> dcPhys(ne, 0.0);
    res.compliance.assign(prob.cases.size(), 0.0);
    for (size_t i = 0; i < prob.cases.size(); ++i) {
        const LoadCase& lc = prob.cases[i];
        if (!lc.enabled || lc.weight == 0) continue;
        RefFE fe(g, ke, Eh, lc.fixed);
        std::vector<double> f(3 * nn, 0.0);
        for (const auto& [dof, val] : lc.load) f[dof] += val;
        const std::vector<double> u = fe.solve(f);
        double c = 0;
        for (size_t q = 0; q < f.size(); ++q) c += f[q] * u[q];
        res.compliance[i] = c;
        res.objective += lc.weight * c;
        if (!wantGrad) continue;
        for (int ek = 0; ek < g.nz; ++ek)
            for (int ej = 0; ej < g.ny; ++ej)
                for (int ei = 0; ei < g.nx; ++ei) {
                    const size_t e = g.elem(ei, ej, ek);
                    if (prob.cls[e] == Outside) continue;
                    double ue[24];
                    for (int m = 0; m < 8; ++m) {
                        const size_t n = g.elemNode(ei, ej, ek, m);
                        for (int a = 0; a < 3; ++a) ue[3 * m + a] = u[3 * n + a];
                    }
                    double w = 0;
                    for (int r = 0; r < 24; ++r)
                        for (int cidx = 0; cidx < 24; ++cidx) w += ue[r] * ke[r * 24 + cidx] * ue[cidx];
                    const double dE = (penal == 1.0 ? 1.0 : penal * std::pow(xp[e], penal - 1)) * (E0H - EminH);
                    dcPhys[e] -= lc.weight * dE * w;
                }
    }
    res.xPhys = xp;
    if (wantGrad) {
        std::vector<double> a(ne), b(ne);
        for (size_t e = 0; e < ne; ++e) {
            a[e] = dcPhys[e] * dproj[e];
            b[e] = dproj[e] / double(nInPart);
        }
        res.dc = filt.transpose(a);
        res.dv = filt.transpose(b);
    }
    return res;
}

} // namespace topopt
