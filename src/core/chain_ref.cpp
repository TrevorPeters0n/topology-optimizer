#include "chain_ref.h"
#include "element.h"
#include "am_filter.h"
#include "length_scale.h"
#include "ref_fe.h"
#include <cmath>
#include <memory>

namespace topopt {

namespace {

// Cone filter restricted to in-part voxels. transpose=false: out_e = sum_f w in_f / W_e;
// transpose=true: out_f = sum_e w in_e / W_e.
struct Filter {
    const Grid& g;
    const std::vector<uint8_t>& cls;
    double R;
    std::vector<double> W;

    Filter(const Grid& g_, const std::vector<uint8_t>& cls_, double R_, const std::vector<float>& norm) : g(g_), cls(cls_), R(R_), W(g_.numElems(), 0.0) {
        if (!norm.empty()) { for (size_t e = 0; e < W.size(); ++e) W[e] = norm[e]; return; }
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
    double nInPart = 0; // part volume in voxels: sum of fill fractions (= count without fill)
    for (size_t e = 0; e < ne; ++e) {
        if (prob.cls[e] == Solid) x[e] = 1;
        else if (prob.cls[e] != Design) x[e] = 0;
        if (prob.cls[e] != Outside) nInPart += prob.fillAt(e);
    }
    double R = set.rmin / g.h;
    if (R <= 0) R = 1e-3;
    const Filter filt(g, prob.cls, R, std::abs(R - prob.filterNormR) < 1e-6 ? prob.filterNorm : std::vector<float>{});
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
    }
    // Overhang filter: the FE (and volume) use the printed density.
    std::unique_ptr<AMFilter> am;
    if (set.overhangDir >= 0) {
        am.reset(new AMFilter(g, prob.cls, set.overhangDir, set.amP, set.amEps));
        std::vector<double> xi;
        am->forward(xp, xi);
        xp = xi;
    }
    for (size_t e = 0; e < ne; ++e)
        if (prob.cls[e] != Outside) res.volume += prob.fillAt(e) * xp[e];
    res.volume /= nInPart;

    const double E0H = prob.material.E * g.h, EminH = set.eminRatio * E0H;
    std::vector<double> Eh(ne);
    for (size_t e = 0; e < ne; ++e) Eh[e] = prob.cls[e] == Outside ? 0.0 : prob.fillAt(e) * (EminH + std::pow(xp[e], penal) * (E0H - EminH));

    const KE24 ke = elementStiffness(prob.material.nu);
    std::vector<double> dcPhys(ne, 0.0);
    res.compliance.assign(prob.cases.size(), 0.0);
    res.dispQ.assign(prob.cases.size(), {});
    res.dDisp.assign(prob.cases.size(), {});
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
        // Deflection limits: q and, by an adjoint solve K lambda = dq/du, dq/dx.
        for (const DispLimit& dl : lc.dispLimits) {
            double ub[3];
            const double q = dispMeasure(dl, u, ub);
            res.dispQ[i].push_back(q);
            if (!wantGrad) continue;
            std::vector<double> w;
            dispAdjointLoad(dl, ub, q, 3 * nn, w);
            const std::vector<double> lamv = fe.solve(w);
            std::vector<double> dq(ne, 0.0);
            for (int ek = 0; ek < g.nz; ++ek)
                for (int ej = 0; ej < g.ny; ++ej)
                    for (int ei = 0; ei < g.nx; ++ei) {
                        const size_t e = g.elem(ei, ej, ek);
                        if (prob.cls[e] == Outside) continue;
                        double ue[24], le[24];
                        for (int m = 0; m < 8; ++m) {
                            const size_t n = g.elemNode(ei, ej, ek, m);
                            for (int a = 0; a < 3; ++a) { ue[3 * m + a] = u[3 * n + a]; le[3 * m + a] = lamv[3 * n + a]; }
                        }
                        double bl = 0;
                        for (int r = 0; r < 24; ++r) for (int cc = 0; cc < 24; ++cc) bl += le[r] * ke[r * 24 + cc] * ue[cc];
                        const double dE = prob.fillAt(e) * ((penal == 1.0 ? 1.0 : penal * std::pow(xp[e], penal - 1)) * (E0H - EminH));
                        dq[e] = -dE * bl;
                    }
            if (am) { std::vector<double> t; am->adjoint(dq, t); dq = t; }
            for (size_t e = 0; e < ne; ++e) dq[e] *= dproj[e];
            res.dDisp[i].push_back(filt.transpose(dq));
        }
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
                    const double dE = prob.fillAt(e) * ((penal == 1.0 ? 1.0 : penal * std::pow(xp[e], penal - 1)) * (E0H - EminH));
                    dcPhys[e] -= lc.weight * dE * w;
                }
    }
    // ---- stress constraint: relaxed von Mises p-norm and its adjoint sensitivity ----
    std::vector<std::vector<double>> dsPhys;
    if (set.stressConstraint) {
        const size_t nc = prob.cases.size();
        res.stressPN.assign(nc, 0.0);
        res.stressMax.assign(nc, 0.0);
        dsPhys.assign(nc, {});
        const double E0 = prob.material.E, nu = prob.material.nu;
        const double lam = E0 * nu / ((1 + nu) * (1 - 2 * nu)), mu = E0 / (2 * (1 + nu));
        const double fq = 0.25 / g.h, P = set.stressP, q = set.stressQ;
        auto included = [&](size_t e) { return prob.cls[e] != Outside && !(set.stressExcludeSolid && prob.cls[e] == Solid) && xp[e] > 0 && prob.fillAt(e) >= 0.5; };
        // Solid-material stress at the centroid of element (ei,ej,ek) for displacement u.
        auto stressAt = [&](const std::vector<double>& u, int ei, int ej, int ek, double sg[6]) {
            double e6[6] = {0, 0, 0, 0, 0, 0};
            for (int m = 0; m < 8; ++m) {
                const size_t n = g.elemNode(ei, ej, ek, m);
                const double sx = (m & 1) ? 1.0 : -1.0, sy = ((m >> 1) & 1) ? 1.0 : -1.0, sz = (m >> 2) ? 1.0 : -1.0;
                const double ux = u[3 * n], uy = u[3 * n + 1], uz = u[3 * n + 2];
                e6[0] += sx * ux; e6[1] += sy * uy; e6[2] += sz * uz;
                e6[3] += sy * ux + sx * uy; e6[4] += sz * uy + sy * uz; e6[5] += sx * uz + sz * ux;
            }
            for (double& v : e6) v *= fq;
            const double tr = e6[0] + e6[1] + e6[2];
            sg[0] = lam * tr + 2 * mu * e6[0]; sg[1] = lam * tr + 2 * mu * e6[1]; sg[2] = lam * tr + 2 * mu * e6[2];
            sg[3] = mu * e6[3]; sg[4] = mu * e6[4]; sg[5] = mu * e6[5];
        };
        auto vonMises = [](const double sg[6]) {
            return std::sqrt(0.5 * ((sg[0] - sg[1]) * (sg[0] - sg[1]) + (sg[1] - sg[2]) * (sg[1] - sg[2]) + (sg[2] - sg[0]) * (sg[2] - sg[0])) +
                             3.0 * (sg[3] * sg[3] + sg[4] * sg[4] + sg[5] * sg[5]));
        };
        for (size_t i = 0; i < nc; ++i) {
            const LoadCase& lc = prob.cases[i];
            if (!lc.enabled || lc.weight == 0) continue;
            RefFE fe(g, ke, Eh, lc.fixed);
            std::vector<double> f(3 * nn, 0.0);
            for (const auto& [dof, val] : lc.load) f[dof] += val;
            const std::vector<double> u = fe.solve(f);
            std::vector<double> sig(ne, 0.0), svm(ne, 0.0);
            double smax = 0;
            for (int ek = 0; ek < g.nz; ++ek) for (int ej = 0; ej < g.ny; ++ej) for (int ei = 0; ei < g.nx; ++ei) {
                const size_t e = g.elem(ei, ej, ek);
                if (!included(e)) continue;
                double sg[6];
                stressAt(u, ei, ej, ek, sg);
                svm[e] = vonMises(sg);
                sig[e] = std::pow(xp[e], q) * svm[e];
                smax = std::max(smax, sig[e]);
            }
            double sum = 0;
            for (size_t e = 0; e < ne; ++e) if (sig[e] > 0) sum += std::pow(sig[e] / smax, P);
            const double PN = smax > 0 ? smax * std::pow(sum, 1.0 / P) : 0.0;
            res.stressPN[i] = PN;
            res.stressMax[i] = smax;
            if (!wantGrad || PN == 0) { dsPhys[i].assign(ne, 0.0); continue; }
            // Adjoint load r = d PN / d u.
            std::vector<double> r(3 * nn, 0.0);
            for (int ek = 0; ek < g.nz; ++ek) for (int ej = 0; ej < g.ny; ++ej) for (int ei = 0; ei < g.nx; ++ei) {
                const size_t e = g.elem(ei, ej, ek);
                if (sig[e] <= 0 || svm[e] <= 0) continue;
                double sg[6];
                stressAt(u, ei, ej, ek, sg);
                const double s1 = svm[e];
                // d vonMises / d stress, then mapped back through Hooke's law (its normal part has zero trace).
                const double a[6] = {(2 * sg[0] - sg[1] - sg[2]) / (2 * s1), (2 * sg[1] - sg[0] - sg[2]) / (2 * s1), (2 * sg[2] - sg[0] - sg[1]) / (2 * s1),
                                     3 * sg[3] / s1, 3 * sg[4] / s1, 3 * sg[5] / s1};
                const double cPN = std::pow(sig[e] / PN, P - 1) * std::pow(xp[e], q);
                const double z[6] = {cPN * 2 * mu * a[0], cPN * 2 * mu * a[1], cPN * 2 * mu * a[2], cPN * mu * a[3], cPN * mu * a[4], cPN * mu * a[5]};
                for (int m = 0; m < 8; ++m) {
                    const size_t n = g.elemNode(ei, ej, ek, m);
                    const double sx = (m & 1) ? 1.0 : -1.0, sy = ((m >> 1) & 1) ? 1.0 : -1.0, sz = (m >> 2) ? 1.0 : -1.0;
                    r[3 * n] += fq * (sx * z[0] + sy * z[3] + sz * z[5]);
                    r[3 * n + 1] += fq * (sy * z[1] + sx * z[3] + sz * z[4]);
                    r[3 * n + 2] += fq * (sz * z[2] + sy * z[4] + sx * z[5]);
                }
            }
            const std::vector<double> lamv = fe.solve(r); // K lambda = r
            dsPhys[i].assign(ne, 0.0);
            for (int ek = 0; ek < g.nz; ++ek) for (int ej = 0; ej < g.ny; ++ej) for (int ei = 0; ei < g.nx; ++ei) {
                const size_t e = g.elem(ei, ej, ek);
                if (prob.cls[e] == Outside) continue;
                double ue[24], le[24];
                for (int m = 0; m < 8; ++m) {
                    const size_t n = g.elemNode(ei, ej, ek, m);
                    for (int a2 = 0; a2 < 3; ++a2) { ue[3 * m + a2] = u[3 * n + a2]; le[3 * m + a2] = lamv[3 * n + a2]; }
                }
                double w = 0;
                for (int rr = 0; rr < 24; ++rr) for (int cc = 0; cc < 24; ++cc) w += le[rr] * ke[rr * 24 + cc] * ue[cc];
                const double dE = prob.fillAt(e) * ((penal == 1.0 ? 1.0 : penal * std::pow(xp[e], penal - 1)) * (E0H - EminH));
                double expl = 0;
                if (sig[e] > 0) expl = std::pow(sig[e] / PN, P - 1) * q * sig[e] / xp[e];
                dsPhys[i][e] = expl - dE * w;
            }
        }
    }

    res.xPhys = xp;
    if (set.minThickness > 0) {
        LengthScaleParams lp;
        lp.R = R; lp.etaE = set.lengthEtaE; lp.beta = beta; lp.eta = set.eta; lp.flatAxis = prob.flatAxis;
        std::vector<double> dl;
        if (am) {
            // With the overhang filter the rule applies to what is printed: the printed density,
            // filtered again with the same filter (THEORY 17.22). On the blueprint, material the
            // filter caps was free to thicken (improvements.md #11).
            const std::vector<double> xh = filt.forward(xp);
            res.lengthG = lengthScaleConstraint(g, prob.cls, xh, lp, wantGrad ? &dl : nullptr);
            if (wantGrad) {
                std::vector<double> dxi = filt.transpose(dl), dblue;
                am->adjoint(dxi, dblue);
                for (size_t e = 0; e < ne; ++e) dblue[e] *= dproj[e];
                res.dLength = filt.transpose(dblue);
            }
        } else {
            res.lengthG = lengthScaleConstraint(g, prob.cls, xt, lp, wantGrad ? &dl : nullptr);
            if (wantGrad) res.dLength = filt.transpose(dl);
        }
    }
    // d/d(printed) -> d/d(blueprint) through the overhang filter.
    auto toBlue = [&](std::vector<double>& v) {
        if (!am) return;
        std::vector<double> out;
        am->adjoint(v, out);
        v = out;
    };
    if (wantGrad) {
        for (auto& dd : dsPhys) if (!dd.empty()) toBlue(dd);
        toBlue(dcPhys);
    }
    if (wantGrad && set.stressConstraint) {
        res.dStress.assign(dsPhys.size(), {});
        for (size_t i = 0; i < dsPhys.size(); ++i) {
            if (dsPhys[i].empty()) continue;
            std::vector<double> a(ne);
            for (size_t e = 0; e < ne; ++e) a[e] = dsPhys[i][e] * dproj[e];
            res.dStress[i] = filt.transpose(a);
        }
    }
    if (wantGrad) {
        std::vector<double> a(ne), b(ne), bv(ne);
        for (size_t e = 0; e < ne; ++e) bv[e] = prob.cls[e] == Outside ? 0.0 : prob.fillAt(e) / nInPart;
        toBlue(bv);
        for (size_t e = 0; e < ne; ++e) {
            a[e] = dcPhys[e] * dproj[e];
            b[e] = dproj[e] * bv[e];
        }
        res.dc = filt.transpose(a);
        res.dv = filt.transpose(b);
    }
    return res;
}

} // namespace topopt
