#include "analysis.h"
#include "../core/mesh_query.h"
#include "../core/voxelize.h"
#include "pipeline.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace topopt::gpu {

Analysis analyzeDensity(const Problem& problem, const OptSettings& settings, const std::vector<float>& rho, double penal, double threshold) {
    const Grid& g = problem.grid;
    if (rho.size() != g.numElems()) throw std::runtime_error("analyzeDensity: density field does not match the grid");
    // Identity chain: no filter (radius 0), no projection, so the pipeline's physical density is
    // exactly the given field. Passive classes are dropped for the same reason.
    OptSettings s = settings;
    s.rmin = 0.0;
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
    const MeshDistance md(surface, std::max(2.0, opt.dMax + 0.5) * g.h);
    const int n[3] = {g.nx, g.ny, g.nz};
    // Trilinear interpolation of vm at a point, over solid voxel centres only; wsum is the total
    // weight of the solid voxels used (1 = all eight neighbours solid).
    auto sample = [&](const double p[3], double& wsum) {
        double f[3]; int i0[3];
        for (int a = 0; a < 3; ++a) { f[a] = (p[a] - g.origin[a]) / g.h - 0.5; i0[a] = int(std::floor(f[a])); f[a] -= i0[a]; }
        double v = 0;
        wsum = 0;
        for (int c = 0; c < 8; ++c) {
            const int idx[3] = {i0[0] + (c & 1), i0[1] + ((c >> 1) & 1), i0[2] + (c >> 2)};
            if (idx[0] < 0 || idx[1] < 0 || idx[2] < 0 || idx[0] >= n[0] || idx[1] >= n[1] || idx[2] >= n[2]) continue;
            const float val = vm[g.elem(idx[0], idx[1], idx[2])];
            if (!(val > 0)) continue;
            const double w = ((c & 1) ? f[0] : 1 - f[0]) * (((c >> 1) & 1) ? f[1] : 1 - f[1]) * ((c >> 2) ? f[2] : 1 - f[2]);
            v += w * val; wsum += w;
        }
        return wsum > 0 ? v / wsum : 0.0;
    };
    double peak = 0;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const double v0 = vm[g.elem(i, j, k)];
                if (!(v0 > 0)) continue;
                if (skip && (*skip)[g.elem(i, j, k)]) continue;
                const double c[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
                if (v0 > peak) { peak = v0; if (where) { where[0] = c[0]; where[1] = c[1]; where[2] = c[2]; } }
                double q[3], d;
                if (!md.closest(c, opt.dMax * g.h, q, &d) || d < 1e-9 * g.h || d < opt.dMin * g.h) continue;
                // Unit vector from the surface point to the voxel centre. It points into the material
                // when the centre is inside; decide by which side has more solid voxels one step away.
                const double nv[3] = {(c[0] - q[0]) / d, (c[1] - q[1]) / d, (c[2] - q[2]) / d};
                const double pin[3] = {c[0] + nv[0] * g.h, c[1] + nv[1] * g.h, c[2] + nv[2] * g.h};
                const double pout[3] = {c[0] - nv[0] * g.h, c[1] - nv[1] * g.h, c[2] - nv[2] * g.h};
                double wIn, wOut;
                const double vIn = sample(pin, wIn), vOut = sample(pout, wOut);
                double v1, dist, sgn;
                if (wIn >= wOut) { v1 = vIn; dist = d; sgn = 1; if (wIn < 0.5) continue; }
                else { v1 = vOut; dist = -d; sgn = -1; if (wOut < 0.5) continue; } // centre lies just outside the surface
                const double x0 = dist / g.h; // signed distance of the voxel centre from the surface, in voxels
                double vs = v0 + (v0 - v1) * x0; // linear, from x0 and x0 + 1
                if (opt.order >= 2) {
                    const double p2[3] = {c[0] + 2 * sgn * nv[0] * g.h, c[1] + 2 * sgn * nv[1] * g.h, c[2] + 2 * sgn * nv[2] * g.h};
                    double w2;
                    const double v2 = sample(p2, w2);
                    // Lagrange weights at 0 for nodes x0, x0 + 1, x0 + 2.
                    if (w2 >= 0.5) vs = 0.5 * (x0 + 1) * (x0 + 2) * v0 - x0 * (x0 + 2) * v1 + 0.5 * x0 * (x0 + 1) * v2;
                }
                // Limited to twice the voxel value so that a singular point (load, sharp corner)
                // cannot be blown up arbitrarily.
                vs = std::clamp(vs, 0.0, 2.0 * v0);
                if (vs > peak) { peak = vs; if (where) { where[0] = q[0]; where[1] = q[1]; where[2] = q[2]; } }
            }
    return peak;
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
    r.meshAnalysis = analyzeDensity(p, s, fill, 1.0, 0.5);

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
