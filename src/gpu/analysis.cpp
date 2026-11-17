#include "analysis.h"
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
    a.materialVolume = ev.volume * double(pipe.numInPart()) * g.h * g.h * g.h;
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

VerifyReport verifyExport(const Problem& problem, const OptSettings& settings, const TriMesh& mesh, const Analysis& field) {
    VerifyReport r;
    const Grid& g = problem.grid;
    r.openEdges = mesh.countOpenEdges();
    r.triangles = mesh.tris.size();
    r.meshVolume = mesh.signedVolume();
    r.fieldVolume = field.materialVolume;
    r.massChangePct = 100.0 * (r.meshVolume - r.fieldVolume) / r.fieldVolume;

    const VoxelizeResult v = voxelizeOnGrid(mesh, g);
    std::vector<float> rho(g.numElems(), 0.0f);
    for (size_t e = 0; e < rho.size(); ++e)
        if (v.cls[e] != Outside && problem.cls[e] != Outside) { rho[e] = 1.0f; ++r.voxelsMesh; }
    if (r.voxelsMesh == 0) throw std::runtime_error("verifyExport: the exported mesh encloses no voxel of the part");
    // 0/1 field: the SIMP exponent is irrelevant (1^p = 1, 0^p = 0); use the final one.
    r.meshAnalysis = analyzeDensity(problem, settings, rho, settings.penalEnd, 0.5);

    const size_t nc = problem.cases.size();
    auto pct = [](double a, double b) { return b != 0 ? 100.0 * (a - b) / b : 0.0; };
    for (size_t i = 0; i < nc; ++i) {
        const CaseAnalysis& f = field.cases[i];
        const CaseAnalysis& m = r.meshAnalysis.cases[i];
        r.complianceField.push_back(f.compliance); r.complianceMesh.push_back(m.compliance);
        r.complianceChangePct.push_back(pct(m.compliance, f.compliance));
        r.stressField.push_back(f.maxVonMises); r.stressMesh.push_back(m.maxVonMises);
        r.stressChangePct.push_back(pct(m.maxVonMises, f.maxVonMises));
        r.stressP999Field.push_back(f.p999VonMises); r.stressP999Mesh.push_back(m.p999VonMises);
        r.stressP999ChangePct.push_back(pct(m.p999VonMises, f.p999VonMises));
    }
    return r;
}

} // namespace topopt::gpu
