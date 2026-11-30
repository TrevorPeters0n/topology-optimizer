#include "analysis.h"
#include "../core/mesh_query.h"
#include "../core/voxelize.h"
#include "pipeline.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace topopt::gpu {

Analysis analyzeDensity(const Problem& problem, const OptSettings& settings, const std::vector<float>& rho, double penal, double threshold, bool keepStress) {
    const Grid& g = problem.grid;
    if (rho.size() != g.numElems()) throw std::runtime_error("analyzeDensity: density field does not match the grid");
    // Identity chain: no filter (radius 0), no projection, so the pipeline's physical density is
    // exactly the given field. Passive classes are dropped for the same reason.
    OptSettings s = settings;
    s.rmin = 0.0;
    // Nothing else may transform the field either: the overhang (AM) filter applied a second time
    // to an already printable design, with every voxel made Design, removed material (the report
    // read compliance 949 N mm against the optimizer's 1.9; docs/progress/improvements.md #12).
    s.overhangDir = -1;
    s.robust = false;
    Problem p = problem;
    for (auto& c : p.cls) if (c != Outside) c = Design;
    Pipeline pipe(p, s);
    pipe.setDesign(std::vector<real>(rho.begin(), rho.end()));
    const EvalResult ev = pipe.evaluate(penal, 0.0, false);

    Analysis a;
    a.objective = ev.objective;
    a.volumeFraction = ev.volume;
    a.materialVolume = ev.volume * pipe.partVolumeVoxels() * g.h * g.h * g.h;
    a.massGrams = problem.material.density > 0 ? a.materialVolume * problem.material.density / 1000.0 : 0.0;
    const size_t nc = problem.cases.size();
    a.cases.resize(nc);
    a.vonMises.resize(nc);
    a.dispMag.resize(nc);
    a.minSafetyFactor = 0;
    if (keepStress) {
        for (size_t e = 0; e < rho.size(); ++e)
            if (rho[e] >= threshold && p.cls[e] != Outside) a.stressElems.push_back(uint32_t(e));
        a.stress6.resize(nc);
    }
    for (size_t i = 0; i < nc; ++i) {
        CaseAnalysis& c = a.cases[i];
        c.name = problem.cases[i].name;
        c.enabled = problem.cases[i].enabled && problem.cases[i].weight != 0.0;
        c.weight = problem.cases[i].weight;
        if (!c.enabled) continue;
        c.compliance = ev.compliance[i];
        if (i < ev.dispQ.size()) c.deflection = ev.dispQ[i];
        c.pcgIters = ev.stats[i].iters;
        c.trueRelRes = ev.stats[i].trueRelRes;
        c.converged = ev.stats[i].converged;
        std::vector<real> vm, dm;
        pipe.stress(int(i), threshold, vm, dm);
        a.vonMises[i].assign(vm.begin(), vm.end());
        a.dispMag[i].assign(dm.begin(), dm.end());
        if (keepStress) {
            // The same centroid stress as the GPU kernel (kElementStress), all six components. A
            // free body's rigid motion (LoadCase::relativeTo) has no strain, so the raw
            // displacements give the same stress.
            const std::vector<double> u = pipe.displacement(int(i));
            const Material& mt = problem.material;
            const double lambda = mt.E * mt.nu / ((1 + mt.nu) * (1 - 2 * mt.nu)), mu = mt.E / (2 * (1 + mt.nu));
            std::vector<float>& s6 = a.stress6[i];
            s6.resize(6 * a.stressElems.size());
            const double f = 0.25 / g.h;
            for (size_t q = 0; q < a.stressElems.size(); ++q) {
                const size_t e = a.stressElems[q];
                const int ei = int(e % size_t(g.nx)), ej = int((e / size_t(g.nx)) % size_t(g.ny)), ek = int(e / (size_t(g.nx) * size_t(g.ny)));
                double exx = 0, eyy = 0, ezz = 0, gxy = 0, gyz = 0, gzx = 0;
                for (int c = 0; c < 8; ++c) {
                    const size_t nb = g.elemNode(ei, ej, ek, c);
                    const double ux = u[3 * nb], uy = u[3 * nb + 1], uz = u[3 * nb + 2];
                    const double sx = (c & 1) ? 1.0 : -1.0, sy = ((c >> 1) & 1) ? 1.0 : -1.0, sz = (c >> 2) ? 1.0 : -1.0;
                    exx += sx * ux; eyy += sy * uy; ezz += sz * uz;
                    gxy += sy * ux + sx * uy; gyz += sz * uy + sy * uz; gzx += sx * uz + sz * ux;
                }
                exx *= f; eyy *= f; ezz *= f; gxy *= f; gyz *= f; gzx *= f;
                const double tr = exx + eyy + ezz;
                float* o = &s6[6 * q];
                o[0] = float(lambda * tr + 2 * mu * exx); o[1] = float(lambda * tr + 2 * mu * eyy); o[2] = float(lambda * tr + 2 * mu * ezz);
                o[3] = float(mu * gxy); o[4] = float(mu * gyz); o[5] = float(mu * gzx);
            }
        }
        std::vector<float> solid;
        for (size_t e = 0; e < rho.size(); ++e)
            if (rho[e] >= threshold && p.cls[e] != Outside) {
                solid.push_back(a.vonMises[i][e]);
                c.maxDisp = std::max(c.maxDisp, double(a.dispMag[i][e]));
            }
        if (!solid.empty()) {
            c.maxVonMises = *std::max_element(solid.begin(), solid.end());
            const size_t k = std::min(solid.size() - 1, size_t(0.999 * double(solid.size())));
            std::nth_element(solid.begin(), solid.begin() + k, solid.end());
            c.p999VonMises = solid[k];
        }
        if (problem.material.yield > 0 && c.maxVonMises > 0) {
            c.safetyFactor = problem.material.yield / c.maxVonMises;
            a.minSafetyFactor = a.minSafetyFactor == 0 ? c.safetyFactor : std::min(a.minSafetyFactor, c.safetyFactor);
        }
    }
    return a;
}

std::vector<double> solidPartPeakStress(const Problem& problem, const OptSettings& settings) {
    std::vector<float> rho(problem.grid.numElems(), 0.0f);
    for (size_t e = 0; e < rho.size(); ++e) if (problem.cls[e] != Outside) rho[e] = 1.0f;
    OptSettings s = settings;
    s.stressConstraint = false;
    const Analysis a = analyzeDensity(problem, s, rho, 1.0);
    std::vector<double> peak(problem.cases.size(), 0.0);
    for (size_t i = 0; i < peak.size(); ++i) {
        if (!a.cases[i].enabled) continue;
        for (size_t e = 0; e < rho.size(); ++e) {
            if (problem.cls[e] == Outside || (settings.stressExcludeSolid && problem.cls[e] == Solid)) continue;
            peak[i] = std::max(peak[i], double(a.vonMises[i][e]));
        }
    }
    return peak;
}

double surfacePeakStress(const Grid& g, const TriMesh& surface, const std::vector<float>& vm, const SurfaceExtrapolation& opt, double where[3],
                         const std::vector<uint8_t>* skip) {
    if (vm.size() != g.numElems()) throw std::runtime_error("surfacePeakStress: field does not match the grid");
    double peak = 0;
    std::array<double, 3> at{0, 0, 0};
    size_t src = 0;
    surfacePeakStressMulti(g, surface, 1, [&](size_t e, int) { return double(vm[e]); }, opt, skip, &peak, &at, &src);
    if (where && peak > 0) { where[0] = at[0]; where[1] = at[1]; where[2] = at[2]; }
    return peak;
}

void surfacePeakStressMulti(const Grid& g, const TriMesh& surface, int nf, const std::function<double(size_t, int)>& value,
                            const SurfaceExtrapolation& opt, const std::vector<uint8_t>* skip, double* peak, std::array<double, 3>* where,
                            size_t* srcElem) {
    const MeshDistance md(surface, std::max(2.0, opt.dMax + 0.5) * g.h);
    const int n[3] = {g.nx, g.ny, g.nz};
    for (int f = 0; f < nf; ++f) { peak[f] = 0; where[f] = {0, 0, 0}; srcElem[f] = 0; }
    // The eight voxel centres around a point and their trilinear weights.
    struct Stencil { size_t e[8]; double w[8]; int cnt; };
    auto stencil = [&](const double p[3], Stencil& s) {
        double fr[3]; int i0[3];
        for (int a = 0; a < 3; ++a) { fr[a] = (p[a] - g.origin[a]) / g.h - 0.5; i0[a] = int(std::floor(fr[a])); fr[a] -= i0[a]; }
        s.cnt = 0;
        for (int c = 0; c < 8; ++c) {
            const int idx[3] = {i0[0] + (c & 1), i0[1] + ((c >> 1) & 1), i0[2] + (c >> 2)};
            if (idx[0] < 0 || idx[1] < 0 || idx[2] < 0 || idx[0] >= n[0] || idx[1] >= n[1] || idx[2] >= n[2]) continue;
            s.e[s.cnt] = g.elem(idx[0], idx[1], idx[2]);
            s.w[s.cnt] = ((c & 1) ? fr[0] : 1 - fr[0]) * (((c >> 1) & 1) ? fr[1] : 1 - fr[1]) * ((c >> 2) ? fr[2] : 1 - fr[2]);
            ++s.cnt;
        }
    };
    // Trilinear interpolation of field f at a point, over solid voxel centres only; wsum is the
    // total weight of the solid voxels used (1 = all eight neighbours solid).
    auto sample = [&](const Stencil& s, int f, double& wsum) {
        double v = 0;
        wsum = 0;
        for (int c = 0; c < s.cnt; ++c) {
            const double val = value(s.e[c], f);
            if (!(val > 0)) continue;
            v += s.w[c] * val; wsum += s.w[c];
        }
        return wsum > 0 ? v / wsum : 0.0;
    };
    std::vector<double> v0(nf);
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                bool any = false;
                for (int f = 0; f < nf; ++f) { v0[f] = value(e, f); any = any || v0[f] > 0; }
                if (!any) continue;
                if (skip && (*skip)[e]) continue;
                const double c[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
                for (int f = 0; f < nf; ++f)
                    if (v0[f] > peak[f]) { peak[f] = v0[f]; where[f] = {c[0], c[1], c[2]}; srcElem[f] = e; }
                double q[3], d;
                if (!md.closest(c, opt.dMax * g.h, q, &d) || d < 1e-9 * g.h || d < opt.dMin * g.h) continue;
                // Unit vector from the surface point to the voxel centre. It points into the material
                // when the centre is inside; decide by which side has more solid voxels one step away.
                const double nv[3] = {(c[0] - q[0]) / d, (c[1] - q[1]) / d, (c[2] - q[2]) / d};
                const double pin[3] = {c[0] + nv[0] * g.h, c[1] + nv[1] * g.h, c[2] + nv[2] * g.h};
                const double pout[3] = {c[0] - nv[0] * g.h, c[1] - nv[1] * g.h, c[2] - nv[2] * g.h};
                Stencil sIn, sOut, s2;
                stencil(pin, sIn); stencil(pout, sOut);
                bool have2 = false;
                for (int f = 0; f < nf; ++f) {
                    if (!(v0[f] > 0)) continue;
                    double wIn, wOut;
                    const double vIn = sample(sIn, f, wIn), vOut = sample(sOut, f, wOut);
                    double v1, dist, sgn;
                    if (wIn >= wOut) { v1 = vIn; dist = d; sgn = 1; if (wIn < 0.5) continue; }
                    else { v1 = vOut; dist = -d; sgn = -1; if (wOut < 0.5) continue; } // centre lies just outside the surface
                    const double x0 = dist / g.h; // signed distance of the voxel centre from the surface, in voxels
                    double vs = v0[f] + (v0[f] - v1) * x0; // linear, from x0 and x0 + 1
                    if (opt.order >= 2) {
                        // (The side, and so this point, is the same for every field with the same solid voxels.)
                        const double p2[3] = {c[0] + 2 * sgn * nv[0] * g.h, c[1] + 2 * sgn * nv[1] * g.h, c[2] + 2 * sgn * nv[2] * g.h};
                        if (!have2 || nf > 1) { stencil(p2, s2); have2 = true; }
                        double w2;
                        const double v2 = sample(s2, f, w2);
                        // Lagrange weights at 0 for nodes x0, x0 + 1, x0 + 2.
                        if (w2 >= 0.5) vs = 0.5 * (x0 + 1) * (x0 + 2) * v0[f] - x0 * (x0 + 2) * v1 + 0.5 * x0 * (x0 + 1) * v2;
                    }
                    // Limited to twice the voxel value so that a singular point (load, sharp corner)
                    // cannot be blown up arbitrarily.
                    vs = std::clamp(vs, 0.0, 2.0 * v0[f]);
                    if (vs > peak[f]) { peak[f] = vs; where[f] = {q[0], q[1], q[2]}; srcElem[f] = e; }
                }
            }
}

double layerFailureIndex(const Material& m, const float s[6], const double n[3], int* mode) {
    const double sxx = s[0], syy = s[1], szz = s[2], txy = s[3], tyz = s[4], tzx = s[5];
    const double vm = std::sqrt(0.5 * ((sxx - syy) * (sxx - syy) + (syy - szz) * (syy - szz) + (szz - sxx) * (szz - sxx)) +
                                3.0 * (txy * txy + tyz * tyz + tzx * tzx));
    // Traction on the layer plane t = s.n, its normal part sn and the shear |t - sn n|.
    const double t[3] = {sxx * n[0] + txy * n[1] + tzx * n[2], txy * n[0] + syy * n[1] + tyz * n[2], tzx * n[0] + tyz * n[1] + szz * n[2]};
    const double sn = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
    const double sh[3] = {t[0] - sn * n[0], t[1] - sn * n[1], t[2] - sn * n[2]};
    const double tau = std::sqrt(sh[0] * sh[0] + sh[1] * sh[1] + sh[2] * sh[2]);
    const double a = std::max(sn, 0.0) / m.yieldZ, b = tau / m.interlayerShear();
    const double inLayer = vm / m.yield, between = std::sqrt(a * a + b * b);
    if (mode) *mode = inLayer >= between ? 0 : (a >= b ? 1 : 2);
    return std::max(inLayer, between);
}

std::vector<LayerStrength> layerStrength(const Problem& problem, const TriMesh& mesh, const Analysis& fin, const std::vector<uint8_t>& skip) {
    const Material& m = problem.material;
    if (!m.layerAware()) throw std::runtime_error("layerStrength: the material has no strength across layers");
    const Grid& g = problem.grid;
    std::vector<LayerStrength> out;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                // One of each opposite pair: the first non-zero component positive.
                const int d[3] = {i, j, k};
                int first = 0;
                for (int a = 2; a >= 0; --a) if (d[a] != 0) first = d[a];
                if (first <= 0 && !(i == 0 && j == 0 && k == 0)) continue;
                if (i == 0 && j == 0 && k == 0) continue;
                LayerStrength ls;
                const double len = std::sqrt(double(i * i + j * j + k * k));
                ls.axis[0] = i / len; ls.axis[1] = j / len; ls.axis[2] = k / len;
                out.push_back(ls);
            }
    // (The loop keeps directions whose first non-zero component is positive: 13 of them.)
    const int nf = int(out.size());
    std::vector<int32_t> slot(g.numElems(), -1);
    for (size_t q = 0; q < fin.stressElems.size(); ++q) slot[fin.stressElems[q]] = int32_t(q);
    const size_t nc = problem.cases.size();
    for (LayerStrength& ls : out) { ls.peak.assign(nc, 0.0); ls.at.assign(nc, {0, 0, 0}); ls.mode.assign(nc, 0); }
    std::vector<double> peak(nf);
    std::vector<std::array<double, 3>> at(nf);
    std::vector<size_t> src(nf);
    for (size_t c = 0; c < nc; ++c) {
        if (c >= fin.cases.size() || !fin.cases[c].enabled || c >= fin.stress6.size() || fin.stress6[c].empty()) continue;
        const std::vector<float>& s6 = fin.stress6[c];
        auto value = [&](size_t e, int f) {
            const int32_t q = slot[e];
            if (q < 0) return 0.0;
            return m.yield * layerFailureIndex(m, &s6[6 * size_t(q)], out[f].axis);
        };
        surfacePeakStressMulti(g, mesh, nf, value, {}, &skip, peak.data(), at.data(), src.data());
        for (int f = 0; f < nf; ++f) {
            LayerStrength& ls = out[f];
            ls.peak[c] = peak[f];
            ls.at[c] = at[f];
            const int32_t q = slot[src[f]];
            if (q >= 0) layerFailureIndex(m, &s6[6 * size_t(q)], ls.axis, &ls.mode[c]);
            if (peak[f] > 0) {
                const double sf = m.yield / peak[f];
                if (ls.minSafetyFactor == 0 || sf < ls.minSafetyFactor) { ls.minSafetyFactor = sf; ls.governingCase = int(c); }
            }
        }
    }
    return out;
}

const LayerStrength* layerStrengthFor(const std::vector<LayerStrength>& ls, const double dir[3]) {
    const double len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (!(len > 0)) return nullptr;
    for (const LayerStrength& l : ls)
        if (std::abs(std::abs((l.axis[0] * dir[0] + l.axis[1] * dir[1] + l.axis[2] * dir[2]) / len) - 1.0) < 1e-6) return &l;
    return nullptr;
}

VerifyReport verifyExport(const Problem& problem, const OptSettings& settings, const TriMesh& mesh, const Analysis& field) {
    VerifyReport r;
    const Grid& g = problem.grid;
    r.openEdges = mesh.countOpenEdges();
    r.triangles = mesh.tris.size();
    r.meshVolume = mesh.signedVolume();
    r.fieldVolume = field.materialVolume;
    r.massChangePct = 100.0 * (r.meshVolume - r.fieldVolume) / r.fieldVolume;

    // Partial-volume model of the final part: stiffness proportional to the fraction of each
    // voxel inside the mesh. Voxels of the original model stay in the system (as void where the
    // mesh has no material) so that every support and load node keeps its meaning.
    const std::vector<float> fill = voxelFill(mesh, g);
    Problem p = problem;
    for (size_t e = 0; e < fill.size(); ++e) {
        if (fill[e] > 0 || problem.cls[e] != Outside) p.cls[e] = Design;
        if (fill[e] >= 0.5f) ++r.voxelsMesh;
    }
    if (r.voxelsMesh == 0) throw std::runtime_error("verifyExport: the exported mesh encloses no voxel of the part");
    OptSettings s = settings;
    s.stressConstraint = false;
    // SIMP exponent 1: the modulus is linear in the fill fraction.
    r.meshAnalysis = analyzeDensity(p, s, fill, 1.0, 0.5, problem.material.layerAware());

    const size_t nc = problem.cases.size();
    auto pct = [](double a, double b) { return b != 0 ? 100.0 * (a - b) / b : 0.0; };
    r.surfaceStress.assign(nc, 0.0);
    r.surfaceStressFree.assign(nc, 0.0);
    r.surfaceStressAt.assign(nc, {0.0, 0.0, 0.0});
    r.surfaceStressAway.assign(nc, 0.0);
    r.surfaceStressFreeAt.assign(nc, {0.0, 0.0, 0.0});
    r.surfaceStressAwayAt.assign(nc, {0.0, 0.0, 0.0});
    const std::vector<uint8_t> bcMask = supportLoadMask(problem, 1);
    std::vector<uint8_t> keepSolid(problem.cls.size());
    for (size_t e = 0; e < keepSolid.size(); ++e) keepSolid[e] = problem.cls[e] == Solid;
    for (size_t i = 0; i < nc; ++i) {
        const CaseAnalysis& f = field.cases[i];
        const CaseAnalysis& m = r.meshAnalysis.cases[i];
        r.complianceField.push_back(f.compliance); r.complianceMesh.push_back(m.compliance);
        r.complianceChangePct.push_back(pct(m.compliance, f.compliance));
        r.stressField.push_back(f.maxVonMises); r.stressMesh.push_back(m.maxVonMises);
        r.stressChangePct.push_back(pct(m.maxVonMises, f.maxVonMises));
        r.stressP999Field.push_back(f.p999VonMises); r.stressP999Mesh.push_back(m.p999VonMises);
        r.stressP999ChangePct.push_back(pct(m.p999VonMises, f.p999VonMises));
        if (!m.enabled) continue;
        r.surfaceStress[i] = surfacePeakStress(g, mesh, r.meshAnalysis.vonMises[i], {}, r.surfaceStressAt[i].data());
        r.surfaceStressFree[i] = surfacePeakStress(g, mesh, r.meshAnalysis.vonMises[i], {}, r.surfaceStressFreeAt[i].data(), &keepSolid);
        r.surfaceStressAway[i] = surfacePeakStress(g, mesh, r.meshAnalysis.vonMises[i], {}, r.surfaceStressAwayAt[i].data(), &bcMask);
        if (problem.material.yield > 0 && r.surfaceStress[i] > 0) {
            const double sf = problem.material.yield / r.surfaceStress[i];
            r.surfaceMinSafetyFactor = r.surfaceMinSafetyFactor == 0 ? sf : std::min(r.surfaceMinSafetyFactor, sf);
        }
        if (problem.material.yield > 0 && r.surfaceStressAway[i] > 0) {
            const double sf = problem.material.yield / r.surfaceStressAway[i];
            r.surfaceMinSafetyFactorAway = r.surfaceMinSafetyFactorAway == 0 ? sf : std::min(r.surfaceMinSafetyFactorAway, sf);
        }
    }
    if (problem.material.layerAware()) r.layer = layerStrength(problem, mesh, r.meshAnalysis, bcMask);
    r.printed = printedVolume(mesh, {problem.material.printWall, problem.material.printInfill});
    return r;
}

std::vector<uint8_t> supportLoadMask(const Problem& problem, int halo) {
    const Grid& g = problem.grid;
    std::vector<uint8_t> nodeBC(g.numNodes(), 0);
    for (const LoadCase& c : problem.cases) {
        if (!c.enabled) continue;
        for (size_t n = 0; n < c.fixed.size() && n < nodeBC.size(); ++n) if (c.fixed[n]) nodeBC[n] = 1;
        for (const auto& l : c.load) if (l.second != 0 && l.first / 3 < nodeBC.size()) nodeBC[l.first / 3] = 1;
    }
    std::vector<uint8_t> m(g.numElems(), 0);
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i)
                for (int q = 0; q < 8; ++q)
                    if (nodeBC[g.elemNode(i, j, k, q)]) { m[g.elem(i, j, k)] = 1; break; }
    for (int h = 0; h < halo; ++h) {
        std::vector<uint8_t> grown = m;
        for (int k = 0; k < g.nz; ++k)
            for (int j = 0; j < g.ny; ++j)
                for (int i = 0; i < g.nx; ++i) {
                    if (!m[g.elem(i, j, k)]) continue;
                    for (int dk = -1; dk <= 1; ++dk)
                        for (int dj = -1; dj <= 1; ++dj)
                            for (int di = -1; di <= 1; ++di) {
                                const int a = i + di, b = j + dj, c = k + dk;
                                if (a >= 0 && b >= 0 && c >= 0 && a < g.nx && b < g.ny && c < g.nz) grown[g.elem(a, b, c)] = 1;
                            }
                }
        m.swap(grown);
    }
    return m;
}

} // namespace topopt::gpu
