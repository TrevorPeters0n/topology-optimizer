#include "project_io.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

using nlohmann::json;

namespace topopt {

// Typical handbook values; printed parts vary a lot with process settings.
// Edit to match your own material tests.  E [MPa], nu [-], yield [MPa], density [g/cm^3].
const std::vector<Material>& materialLibrary() {
    static const std::vector<Material> lib = {
        {"PLA", 3500.0, 0.36, 50.0, 1.24},
        // FDM prints are weaker across their layers than along the extruded lines (commonly about half,
        // strongly dependent on temperature, layer height and cooling). This entry uses that weaker
        // value for every direction (von Mises). That is close to, but not always on the safe side
        // of, the layer-aware check below (wall bracket: 3.89 vs 3.63 in the suggested orientation;
        // THEORY 12.7). Stiffness and density as solid (printed with enough walls to be solid;
        // docs/progress/bracket-3d-volume-study.md section 5).
        {"PLA (FDM, across layers)", 3500.0, 0.36, 25.0, 1.24},
        // The same print with the direction taken into account (THEORY 12.7): 50 MPa along the
        // layers, 25 MPa pulling them apart, 25 / sqrt(3) = 14.4 MPa shearing the bond. The final
        // part is checked per build direction and the suggested orientation includes its strength.
        {"PLA (FDM, layer-aware)", 3500.0, 0.36, 50.0, 1.24, 25.0, 0.0},
        {"PETG", 2100.0, 0.38, 45.0, 1.27},
        {"ABS", 2200.0, 0.35, 40.0, 1.04},
        {"Standard resin", 2800.0, 0.35, 55.0, 1.18},
        {"Tough resin", 1600.0, 0.40, 35.0, 1.15},
        {"Aluminum 6061-T6", 68900.0, 0.33, 276.0, 2.70},
    };
    return lib;
}

namespace {

struct Box { double lo[3], hi[3]; };

Box readBox(const json& j) {
    if (!j.is_array() || j.size() != 6) throw std::runtime_error("project: \"box\" must be [x0,y0,z0,x1,y1,z1]");
    Box b;
    for (int a = 0; a < 3; ++a) { b.lo[a] = j[a].get<double>(); b.hi[a] = j[a + 3].get<double>(); }
    return b;
}

// Node index range [i0,i1] per axis covered by the box (with a small tolerance).
bool nodeRange(const Grid& g, const Box& b, int lo[3], int hi[3]) {
    const int n[3] = {g.nx, g.ny, g.nz};
    const double tol = 1e-6 * g.h;
    for (int a = 0; a < 3; ++a) {
        lo[a] = std::max(0, int(std::ceil((b.lo[a] - g.origin[a] - tol) / g.h)));
        hi[a] = std::min(n[a], int(std::floor((b.hi[a] - g.origin[a] + tol) / g.h)));
        if (lo[a] > hi[a]) return false;
    }
    return true;
}

} // namespace

Problem loadProject(const std::string& path, OptSettings& s) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open project file: " + path);
    const json j = json::parse(in, nullptr, true, true);

    Problem p;
    Grid& g = p.grid;
    const json& jg = j.at("grid");
    g.nx = jg.at("nx"); g.ny = jg.at("ny"); g.nz = jg.at("nz"); g.h = jg.at("h");
    if (g.nx < 1 || g.ny < 1 || g.nz < 1 || g.h <= 0) throw std::runtime_error("project: invalid grid");

    const json& jm = j.at("material");
    p.material.name = jm.value("name", "custom");
    bool fromLib = false;
    for (const Material& m : materialLibrary())
        if (m.name == p.material.name) { p.material = m; fromLib = true; }
    if (jm.contains("E")) p.material.E = jm["E"];
    else if (!fromLib) throw std::runtime_error("project: material needs \"E\" (or a library name)");
    if (jm.contains("nu")) p.material.nu = jm["nu"];
    if (jm.contains("yield")) p.material.yield = jm["yield"];
    if (jm.contains("density")) p.material.density = jm["density"];
    if (jm.contains("yield_across_layers")) p.material.yieldZ = jm["yield_across_layers"];
    if (jm.contains("interlayer_shear")) p.material.shearZ = jm["interlayer_shear"];

    p.cls.assign(g.numElems(), Design);
    for (const json& r : j.value("regions", json::array())) {
        const std::string type = r.at("type");
        const uint8_t c = type == "solid" ? Solid : type == "void" ? Void : type == "outside" ? Outside : 255;
        if (c == 255) throw std::runtime_error("project: unknown region type '" + type + "'");
        const Box b = readBox(r.at("box"));
        for (int ek = 0; ek < g.nz; ++ek)
            for (int ej = 0; ej < g.ny; ++ej)
                for (int ei = 0; ei < g.nx; ++ei) {
                    const double c3[3] = {g.origin[0] + (ei + 0.5) * g.h, g.origin[1] + (ej + 0.5) * g.h, g.origin[2] + (ek + 0.5) * g.h};
                    bool inside = true;
                    for (int a = 0; a < 3; ++a) inside = inside && c3[a] >= b.lo[a] && c3[a] <= b.hi[a];
                    if (inside) p.cls[g.elem(ei, ej, ek)] = c;
                }
    }

    for (const json& jl : j.at("load_cases")) {
        LoadCase lc;
        lc.name = jl.value("name", "load case");
        lc.weight = jl.value("weight", 1.0);
        lc.enabled = jl.value("enabled", true);
        lc.fixed.assign(g.numNodes(), 0);
        for (const json& js : jl.at("supports")) {
            const std::string axes = js.value("axes", "xyz");
            uint8_t bits = 0;
            for (char ch : axes) bits |= ch == 'x' ? FixX : ch == 'y' ? FixY : ch == 'z' ? FixZ : 0;
            int lo[3], hi[3];
            if (!nodeRange(g, readBox(js.at("box")), lo, hi)) throw std::runtime_error("project: a support box selects no nodes (" + lc.name + ")");
            for (int k = lo[2]; k <= hi[2]; ++k)
                for (int jn = lo[1]; jn <= hi[1]; ++jn)
                    for (int i = lo[0]; i <= hi[0]; ++i) lc.fixed[g.node(i, jn, k)] |= bits;
        }
        for (const json& jf : jl.at("loads")) {
            int lo[3], hi[3];
            if (!nodeRange(g, readBox(jf.at("box")), lo, hi)) throw std::runtime_error("project: a load box selects no nodes (" + lc.name + ")");
            const bool total = jf.contains("total");
            const json& jv = total ? jf["total"] : jf.at("per_node");
            const double F[3] = {jv[0], jv[1], jv[2]};
            // Tributary weights: end nodes of each selected span carry half as much.
            double wsum = 0;
            auto weight = [&](int i, int jn, int k) {
                const int c[3] = {i, jn, k};
                double w = 1;
                for (int a = 0; a < 3; ++a)
                    if (hi[a] > lo[a] && (c[a] == lo[a] || c[a] == hi[a])) w *= 0.5;
                return w;
            };
            for (int k = lo[2]; k <= hi[2]; ++k)
                for (int jn = lo[1]; jn <= hi[1]; ++jn)
                    for (int i = lo[0]; i <= hi[0]; ++i) wsum += weight(i, jn, k);
            for (int k = lo[2]; k <= hi[2]; ++k)
                for (int jn = lo[1]; jn <= hi[1]; ++jn)
                    for (int i = lo[0]; i <= hi[0]; ++i) {
                        const double w = total ? weight(i, jn, k) / wsum : 1.0;
                        for (int a = 0; a < 3; ++a)
                            if (F[a] != 0) lc.load.emplace_back(uint32_t(3 * g.node(i, jn, k) + a), F[a] * w);
                    }
        }
        p.cases.push_back(std::move(lc));
    }
    if (p.cases.empty()) throw std::runtime_error("project: no load cases");

    const json js = j.value("settings", json::object());
    s.volfrac = js.value("volfrac", s.volfrac);
    s.rmin = js.value("rmin", s.rmin);
    s.eminRatio = js.value("emin_ratio", s.eminRatio);
    s.penalStart = js.value("penal_start", s.penalStart);
    s.penalEnd = js.value("penal_end", s.penalEnd);
    s.penalStep = js.value("penal_step", s.penalStep);
    s.penalEvery = js.value("penal_every", s.penalEvery);
    s.betaStart = js.value("beta_start", s.betaStart);
    s.betaMax = js.value("beta_max", s.betaMax);
    s.betaEvery = js.value("beta_every", s.betaEvery);
    s.eta = js.value("eta", s.eta);
    s.move = js.value("move", s.move);
    s.mmaOnGpu = js.value("mma_on_gpu", s.mmaOnGpu);
    {
        const std::string f = js.value("formulation", std::string("min_compliance"));
        if (f == "min_compliance") s.formulation = Formulation::MinCompliance;
        else if (f == "min_volume") s.formulation = Formulation::MinVolume;
        else throw std::runtime_error("project: formulation must be \"min_compliance\" or \"min_volume\"");
    }
    s.complianceLimit = js.value("compliance_limit", s.complianceLimit);
    s.overhangDir = js.value("overhang_dir", s.overhangDir);
    s.robust = js.value("robust", s.robust);
    s.maxIter = js.value("max_iter", s.maxIter);
    s.tolChange = js.value("tol_change", s.tolChange);
    s.tolObjective = js.value("tol_objective", s.tolObjective);
    s.changeOnPhysical = js.value("change_on_physical", s.changeOnPhysical);
    s.ocBisectTol = js.value("oc_bisect_tol", s.ocBisectTol);
    s.solverRtol = js.value("solver_rtol", s.solverRtol);
    s.solverMaxIter = js.value("solver_max_iter", s.solverMaxIter);
    s.stressLimit = js.value("stress_limit", s.stressLimit);
    s.stressConstraint = js.value("stress_constraint", s.stressLimit > 0);
    s.stressP = js.value("stress_p", s.stressP);
    s.stressQ = js.value("stress_q", s.stressQ);
    const std::string opt = js.value("optimizer", std::string(s.optimizer == OptimizerKind::MMA ? "mma" : "oc"));
    if (opt == "oc") s.optimizer = OptimizerKind::OC;
    else if (opt == "mma") s.optimizer = OptimizerKind::MMA;
    else throw std::runtime_error("project: optimizer must be \"oc\" or \"mma\"");
    return p;
}

void saveDensity(const std::string& path, const Grid& g, const std::vector<float>& rho) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    const int32_t hdr[4] = {2, g.nx, g.ny, g.nz};
    out.write("TOPD", 4);
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(&g.h), sizeof(double));
    out.write(reinterpret_cast<const char*>(g.origin), 3 * sizeof(double));
    out.write(reinterpret_cast<const char*>(rho.data()), std::streamsize(rho.size() * sizeof(float)));
}

void saveResult(const std::string& path, const ResultFields& r) {
    if (r.physical.size() != r.grid.numElems() || r.filtered.size() != r.grid.numElems()) throw std::runtime_error("saveResult: field size mismatch");
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    const int32_t hdr[4] = {1, r.grid.nx, r.grid.ny, r.grid.nz};
    const double dbl[6] = {r.grid.h, r.grid.origin[0], r.grid.origin[1], r.grid.origin[2], r.penal, r.beta};
    out.write("TOPR", 4);
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(dbl), sizeof(dbl));
    out.write(reinterpret_cast<const char*>(r.physical.data()), std::streamsize(r.physical.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(r.filtered.data()), std::streamsize(r.filtered.size() * sizeof(float)));
    if (!out) throw std::runtime_error("error while writing " + path);
}

ResultFields loadResult(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char magic[4];
    int32_t hdr[4];
    double dbl[6];
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    in.read(reinterpret_cast<char*>(dbl), sizeof(dbl));
    if (!in || std::memcmp(magic, "TOPR", 4) != 0 || hdr[0] != 1) throw std::runtime_error("not a result file: " + path);
    ResultFields r;
    r.grid.nx = hdr[1]; r.grid.ny = hdr[2]; r.grid.nz = hdr[3];
    r.grid.h = dbl[0];
    for (int a = 0; a < 3; ++a) r.grid.origin[a] = dbl[1 + a];
    r.penal = dbl[4]; r.beta = dbl[5];
    r.physical.resize(r.grid.numElems());
    r.filtered.resize(r.grid.numElems());
    in.read(reinterpret_cast<char*>(r.physical.data()), std::streamsize(r.physical.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(r.filtered.data()), std::streamsize(r.filtered.size() * sizeof(float)));
    if (!in) throw std::runtime_error("truncated result file: " + path);
    return r;
}

std::vector<float> loadDensity(const std::string& path, Grid& g) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    char magic[4];
    int32_t hdr[4];
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (std::memcmp(magic, "TOPD", 4) != 0 || (hdr[0] != 1 && hdr[0] != 2)) throw std::runtime_error("not a density file: " + path);
    g.nx = hdr[1]; g.ny = hdr[2]; g.nz = hdr[3];
    in.read(reinterpret_cast<char*>(&g.h), sizeof(double));
    if (hdr[0] == 2) in.read(reinterpret_cast<char*>(g.origin), 3 * sizeof(double));
    std::vector<float> rho(g.numElems());
    in.read(reinterpret_cast<char*>(rho.data()), std::streamsize(rho.size() * sizeof(float)));
    if (!in) throw std::runtime_error("truncated density file: " + path);
    return rho;
}

} // namespace topopt
