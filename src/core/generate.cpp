#include "generate.h"
#include "isosurface.h"
#include "parallel.h"
#include "project_io.h"
#include "supports.h"
#include "voxelize.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>

namespace topopt {

using json = nlohmann::json;

const char* featureKindName(FeatureKind k) {
    switch (k) {
    case FeatureKind::HoleMount: return "Hole mount";
    case FeatureKind::BoltPattern: return "Bolt pattern";
    case FeatureKind::Pad: return "Pad";
    case FeatureKind::Tube: return "Tube / rod";
    case FeatureKind::Block: return "Block";
    }
    return "Feature";
}

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFar = 1e6;

struct V { double x, y, z; };
inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator*(double s, V a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double len(V a) { return std::sqrt(dot(a, a)); }
inline V norm(V a) { const double l = len(a); return l > 0 ? (1.0 / l) * a : V{0, 0, 1}; }
inline V vec(const double p[3]) { return {p[0], p[1], p[2]}; }

// Orthonormal frame (u, v, w) with w along `axis`, rotated by angleDeg about w.
struct Frame { V u, v, w; };
Frame frameOf(const double axis[3], double angleDeg) {
    const V w = norm(vec(axis));
    const V ref = std::abs(w.z) < 0.9 ? V{0, 0, 1} : V{1, 0, 0};
    const V u0 = norm(cross(ref, w)), v0 = cross(w, u0);
    const double a = angleDeg * kPi / 180.0, c = std::cos(a), s = std::sin(a);
    const V u = c * u0 + s * v0;
    return {u, cross(w, u), w};
}

// Capped cylinder along the local w axis, radius r, half length hl (local coordinates).
inline double cylSdf(double a, double b, double c, double r, double hl) {
    const double dr = std::sqrt(a * a + b * b) - r, dz = std::abs(c) - hl;
    return std::min(std::max(dr, dz), 0.0) + std::sqrt(std::max(dr, 0.0) * std::max(dr, 0.0) + std::max(dz, 0.0) * std::max(dz, 0.0));
}
inline double boxSdf(double a, double b, double c, double ha, double hb, double hc) {
    const double qa = std::abs(a) - ha, qb = std::abs(b) - hb, qc = std::abs(c) - hc;
    const double out = std::sqrt(std::max(qa, 0.0) * std::max(qa, 0.0) + std::max(qb, 0.0) * std::max(qb, 0.0) + std::max(qc, 0.0) * std::max(qc, 0.0));
    return out + std::min(std::max({qa, qb, qc}), 0.0);
}

// Hole centres of a hole mount / bolt pattern in the feature's (u, v) plane.
std::vector<std::pair<double, double>> holeCentres(const Feature& f) {
    if (f.kind == FeatureKind::HoleMount) return {{0.0, 0.0}};
    std::vector<std::pair<double, double>> c;
    if (f.circular) {
        const int n = std::max(1, f.count);
        for (int k = 0; k < n; ++k) {
            const double t = 2 * kPi * k / n;
            c.push_back({0.5 * f.circleDia * std::cos(t), 0.5 * f.circleDia * std::sin(t)});
        }
    } else {
        for (int sb = -1; sb <= 1; sb += 2)
            for (int sa = -1; sa <= 1; sa += 2) c.push_back({0.5 * sa * f.spacingA, 0.5 * sb * f.spacingB});
    }
    return c;
}

// Local coordinates of p in the feature frame.
inline void local(const Feature& f, const Frame& fr, const double p[3], double& a, double& b, double& c) {
    const V d = vec(p) - vec(f.pos);
    a = dot(d, fr.u); b = dot(d, fr.v); c = dot(d, fr.w);
}

// Tube: (radial distance, position along the axis, length) of p.
inline void tubeCoords(const Feature& f, const double p[3], double& r, double& t, double& L) {
    const V s = vec(f.pos), e = vec(f.end), d = e - s;
    L = len(d);
    const V dir = L > 0 ? (1.0 / L) * d : V{0, 0, 1};
    const V q = vec(p) - s;
    t = dot(q, dir);
    r = len(q - t * dir);
}

// Bounding box of a capped cylinder (centre c, axis w, radius r, half length hl).
void cylBounds(V c, V w, double r, double hl, double lo[3], double hi[3]) {
    const double cc[3] = {c.x, c.y, c.z}, ww[3] = {w.x, w.y, w.z};
    for (int a = 0; a < 3; ++a) {
        const double e = hl * std::abs(ww[a]) + r * std::sqrt(std::max(0.0, 1 - ww[a] * ww[a]));
        lo[a] = std::min(lo[a], cc[a] - e); hi[a] = std::max(hi[a], cc[a] + e);
    }
}
void boxBounds(V c, const Frame& fr, double ha, double hb, double hc, double lo[3], double hi[3]) {
    for (int k = 0; k < 8; ++k) {
        const V p = c + ((k & 1) ? ha : -ha) * fr.u + (((k >> 1) & 1) ? hb : -hb) * fr.v + ((k >> 2) ? hc : -hc) * fr.w;
        const double pp[3] = {p.x, p.y, p.z};
        for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], pp[a]); hi[a] = std::max(hi[a], pp[a]); }
    }
}
void featureBounds(const Feature& f, double lo[3], double hi[3]) {
    const Frame fr = frameOf(f.axis, f.angleDeg);
    switch (f.kind) {
    case FeatureKind::HoleMount:
    case FeatureKind::BoltPattern:
        for (const auto& [a, b] : holeCentres(f)) cylBounds(vec(f.pos) + a * fr.u + b * fr.v, fr.w, 0.5 * f.bossDia, 0.5 * f.height, lo, hi);
        break;
    case FeatureKind::Pad:
    case FeatureKind::Block:
        boxBounds(vec(f.pos), fr, 0.5 * f.sizeA, 0.5 * f.sizeB, 0.5 * f.height, lo, hi);
        break;
    case FeatureKind::Tube: {
        const V s = vec(f.pos), e = vec(f.end);
        cylBounds(0.5 * (s + e), norm(e - s), 0.5 * f.bossDia, 0.5 * len(e - s), lo, hi);
        break;
    }
    }
}

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

Issue issue(Issue::Level lv, std::string title, std::string detail, std::vector<std::string> fixes, int step, int lc = -1) {
    Issue i;
    i.level = lv; i.title = std::move(title); i.detail = std::move(detail); i.fixes = std::move(fixes); i.step = step; i.loadCase = lc;
    return i;
}

} // namespace

double featureSolidSdf(const Feature& f, const double p[3]) {
    const Frame fr = frameOf(f.axis, f.angleDeg);
    double a, b, c;
    switch (f.kind) {
    case FeatureKind::HoleMount:
    case FeatureKind::BoltPattern: {
        local(f, fr, p, a, b, c);
        double d = kFar;
        for (const auto& [ca, cb] : holeCentres(f)) d = std::min(d, cylSdf(a - ca, b - cb, c, 0.5 * f.bossDia, 0.5 * f.height));
        return d;
    }
    case FeatureKind::Pad:
    case FeatureKind::Block:
        local(f, fr, p, a, b, c);
        return boxSdf(a, b, c, 0.5 * f.sizeA, 0.5 * f.sizeB, 0.5 * f.height);
    case FeatureKind::Tube: {
        double r, t, L;
        tubeCoords(f, p, r, t, L);
        return cylSdf(r, 0.0, t - 0.5 * L, 0.5 * f.bossDia, 0.5 * L);
    }
    }
    return kFar;
}

double featureVoidSdf(const Feature& f, const double p[3]) {
    const Frame fr = frameOf(f.axis, f.angleDeg);
    double a, b, c;
    switch (f.kind) {
    case FeatureKind::HoleMount:
    case FeatureKind::BoltPattern: {
        if (!(f.holeDia > 0)) return kFar;
        local(f, fr, p, a, b, c);
        // The bolt path: through the boss, and through everything along the axis if keepClear.
        const double hl = f.keepClear ? kFar : 0.5 * f.height + 1e-6;
        double d = kFar;
        for (const auto& [ca, cb] : holeCentres(f)) d = std::min(d, cylSdf(a - ca, b - cb, c, 0.5 * f.holeDia, hl));
        return d;
    }
    case FeatureKind::Pad: {
        if (!f.keepClear) return kFar;
        local(f, fr, p, a, b, c);
        // The space in front of the face (+w side) over the pad's footprint.
        return boxSdf(a, b, c - 0.5 * f.height - 0.5 * kFar, 0.5 * f.sizeA, 0.5 * f.sizeB, 0.5 * kFar);
    }
    case FeatureKind::Tube: {
        if (!(f.holeDia > 0)) return kFar;
        double r, t, L;
        tubeCoords(f, p, r, t, L);
        const double hl = f.keepClear ? kFar : 0.5 * L + 1e-6;
        return cylSdf(r, 0.0, t - 0.5 * L, 0.5 * f.holeDia, hl);
    }
    case FeatureKind::Block: return kFar;
    }
    return kFar;
}

double keepOutSdf(const KeepOut& k, const double p[3]) {
    const Frame fr = frameOf(k.axis, k.angleDeg);
    const V d = vec(p) - vec(k.pos);
    const double a = dot(d, fr.u), b = dot(d, fr.v), c = dot(d, fr.w);
    switch (k.kind) {
    case KeepOutKind::Box: return boxSdf(a, b, c, 0.5 * k.sizeA, 0.5 * k.sizeB, 0.5 * k.sizeC);
    case KeepOutKind::Cylinder: return cylSdf(a, b, c, 0.5 * k.sizeA, 0.5 * k.sizeC);
    case KeepOutKind::Sphere: return len(d) - 0.5 * k.sizeA;
    }
    return kFar;
}

void envelopeBox(const GenerateSetup& s, double lo[3], double hi[3]) {
    for (int a = 0; a < 3; ++a) { lo[a] = 1e300; hi[a] = -1e300; }
    for (const Feature& f : s.features) featureBounds(f, lo, hi);
    if (s.features.empty()) for (int a = 0; a < 3; ++a) { lo[a] = -10; hi[a] = 10; }
    for (int a = 0; a < 3; ++a) { lo[a] -= std::max(0.0, s.margin[2 * a]); hi[a] += std::max(0.0, s.margin[2 * a + 1]); }
}

namespace {

// Smallest void distance (holes, clear zones, keep-outs) and feature body distance at p.
inline void fields(const GenerateSetup& s, const double p[3], double& voidMin, double& solidMin, int& solidId) {
    voidMin = kFar; solidMin = kFar; solidId = -1;
    for (size_t q = 0; q < s.features.size(); ++q) {
        voidMin = std::min(voidMin, featureVoidSdf(s.features[q], p));
        const double d = featureSolidSdf(s.features[q], p);
        if (d < solidMin) { solidMin = d; solidId = int(q); }
    }
    for (const KeepOut& k : s.keepOuts) voidMin = std::min(voidMin, keepOutSdf(k, p));
}

void validate(const GenerateSetup& s) {
    if (s.features.empty()) throw std::runtime_error("generate: no features: add the mounting holes, pads or other features the part must have.");
    if (!(s.voxelSize > 0)) throw std::runtime_error("voxelize: voxel size must be positive");
    const size_t nc = s.caseNames.size();
    if (nc == 0 || s.caseWeights.size() != nc || s.caseEnabled.size() != nc) throw std::runtime_error("generate: load case lists are inconsistent");
    for (const FeatureLoad& l : s.loads) {
        if (l.feature < 0 || l.feature >= int(s.features.size())) throw std::runtime_error("generate: a support or load refers to a feature that does not exist.");
        if (l.loadCase < 0 || l.loadCase >= int(nc)) throw std::runtime_error("A support or load refers to a load case that does not exist.");
    }
    for (const FeatureMass& m : s.masses)
        if (m.feature < 0 || m.feature >= int(s.features.size())) throw std::runtime_error("generate: mass '" + m.name + "' is attached to a feature that does not exist.");
}

} // namespace

std::array<double, 3> caseGLoadOf(const GenerateSetup& s, size_t c) {
    return c < s.caseGLoad.size() ? s.caseGLoad[c] : std::array<double, 3>{0.0, 0.0, -1.0};
}

std::array<double, 3> massForce(const GenerateSetup& s, const FeatureMass& m, size_t c) {
    const auto gl = caseGLoadOf(s, c);
    const double k = m.grams * 1e-3 * kStandardGravity; // N per g of load
    return {k * gl[0], k * gl[1], k * gl[2]};
}

std::array<double, 3> massCentre(const GenerateSetup& s, const FeatureMass& m) {
    const Feature& f = s.features.at(m.feature);
    return {f.pos[0] + m.offset[0], f.pos[1] + m.offset[1], f.pos[2] + m.offset[2]};
}

void distributeLoad(const std::vector<std::array<double, 3>>& pts, const double F[3], const double M[3], const double about[3],
                    std::vector<std::array<double, 3>>& out) {
    const size_t n = pts.size();
    out.assign(n, {0.0, 0.0, 0.0});
    if (n == 0) throw std::runtime_error("distributeLoad: no points");
    V c{0, 0, 0};
    for (const auto& p : pts) c = c + (1.0 / double(n)) * V{p[0], p[1], p[2]};
    // Moment the nodal forces must have about the centroid.
    const V rhs = vec(M) + cross(vec(about) - c, vec(F));
    V b{0, 0, 0};
    if (dot(rhs, rhs) > 0) {
        double J[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (const auto& p : pts) {
            const double r[3] = {p[0] - c.x, p[1] - c.y, p[2] - c.z};
            const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) J[i][j] += (i == j ? r2 : 0.0) - r[i] * r[j];
        }
        auto det3 = [](const double A[3][3]) {
            return A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                   A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        };
        const double det = det3(J);
        const double tr = J[0][0] + J[1][1] + J[2][2];
        if (!(tr > 0) || std::abs(det) <= 1e-9 * tr * tr * tr) throw std::runtime_error("distributeLoad: points are collinear; a moment cannot be applied");
        const double R[3] = {rhs.x, rhs.y, rhs.z};
        double x[3];
        for (int col = 0; col < 3; ++col) { // Cramer's rule
            double A[3][3];
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) A[i][j] = j == col ? R[i] : J[i][j];
            x[col] = det3(A) / det;
        }
        b = {x[0], x[1], x[2]};
    }
    for (size_t k = 0; k < n; ++k) {
        const V r = V{pts[k][0], pts[k][1], pts[k][2]} - c;
        const V fk = (1.0 / double(n)) * vec(F) + cross(b, r);
        out[k] = {fk.x, fk.y, fk.z};
    }
}

GenerateModel buildGenerated(const GenerateSetup& s) {
    validate(s);
    GenerateModel out;
    double lo[3], hi[3];
    envelopeBox(s, lo, hi);
    VoxelizeOptions vo;
    vo.h = s.voxelSize;
    const Grid g = voxelGridForBox(lo, hi, vo);
    Problem& p = out.problem;
    p.grid = g;
    p.material = s.material;
    const size_t ne = g.numElems();
    p.cls.assign(ne, Outside);
    out.featureOf.assign(ne, -1);
    // Which feature's void (hole / clear zone) a void voxel belongs to, for the hole-wall interface.
    std::vector<int16_t> voidOf(ne, -1);
    parallelFor(ne, parallelThreads(ne), [&](size_t b, size_t e1, int) {
        for (size_t e = b; e < e1; ++e) {
            const int i = int(e % g.nx), j = int((e / g.nx) % g.ny), k = int(e / (size_t(g.nx) * g.ny));
            const double c[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
            double vmin = kFar;
            int vid = -1;
            for (size_t q = 0; q < s.features.size(); ++q) {
                const double d = featureVoidSdf(s.features[q], c);
                if (d < vmin) { vmin = d; vid = int(q); }
            }
            for (const KeepOut& kq : s.keepOuts) {
                const double d = keepOutSdf(kq, c);
                if (d < vmin) { vmin = d; vid = -1; }
            }
            if (vmin < 0) { voidOf[e] = int16_t(vid); continue; } // hole, clear zone or keep-out: no material
            double smin = kFar;
            int sid = -1;
            for (size_t q = 0; q < s.features.size(); ++q) {
                const double d = featureSolidSdf(s.features[q], c);
                if (d < smin) { smin = d; sid = int(q); }
            }
            if (smin <= 0) { p.cls[e] = Solid; out.featureOf[e] = int16_t(sid); continue; }
            const bool inEnv = c[0] >= lo[0] && c[0] <= hi[0] && c[1] >= lo[1] && c[1] <= hi[1] && c[2] >= lo[2] && c[2] <= hi[2];
            if (inEnv) p.cls[e] = Design;
        }
    });
    // Every feature must show up in the voxel model.
    std::vector<size_t> nvox(s.features.size(), 0);
    for (size_t e = 0; e < ne; ++e) if (out.featureOf[e] >= 0) ++nvox[out.featureOf[e]];
    for (size_t q = 0; q < s.features.size(); ++q)
        if (nvox[q] == 0)
            throw std::runtime_error(fmt("generate: feature '%s' is too small for the voxel size (%.3g mm): no voxel centre lies inside it.",
                                         s.features[q].name.c_str(), s.voxelSize));

    // Interface nodes of each feature: where supports and loads act.
    const size_t nn = g.numNodes();
    std::vector<std::vector<uint32_t>> iface(s.features.size());
    {
        std::vector<int> mark(nn, -1);
        for (size_t q = 0; q < s.features.size(); ++q) {
            const Feature& f = s.features[q];
            const Frame fr = frameOf(f.axis, f.angleDeg);
            for (int k = 0; k < g.nz; ++k)
                for (int j = 0; j < g.ny; ++j)
                    for (int i = 0; i < g.nx; ++i) {
                        const size_t e = g.elem(i, j, k);
                        if (out.featureOf[e] != int(q)) continue;
                        for (int m = 0; m < 8; ++m) {
                            const int ni = i + (m & 1), nj = j + ((m >> 1) & 1), nk = k + (m >> 2);
                            const size_t n = g.node(ni, nj, nk);
                            if (mark[n] == int(q)) continue;
                            bool on = false;
                            if (f.kind == FeatureKind::HoleMount || f.kind == FeatureKind::BoltPattern) {
                                // Hole wall: the node also touches a voxel of this feature's hole.
                                for (int o = 0; o < 8 && !on; ++o) {
                                    const int ei = ni - (o & 1), ej = nj - ((o >> 1) & 1), ek = nk - (o >> 2);
                                    if (ei < 0 || ej < 0 || ek < 0 || ei >= g.nx || ej >= g.ny || ek >= g.nz) continue;
                                    on = voidOf[g.elem(ei, ej, ek)] == int(q);
                                }
                            } else if (f.kind == FeatureKind::Pad) {
                                // Front face (+axis side).
                                const double pnt[3] = {g.origin[0] + ni * g.h, g.origin[1] + nj * g.h, g.origin[2] + nk * g.h};
                                double a, b, c;
                                local(f, fr, pnt, a, b, c);
                                on = c >= 0.5 * f.height - 0.75 * g.h;
                            } else {
                                on = true; // tubes and blocks: the whole body
                            }
                            if (on) { mark[n] = int(q); iface[q].push_back(uint32_t(n)); }
                        }
                    }
            if (iface[q].empty()) {
                // E.g. a hole thinner than a voxel: fall back to the whole boss.
                out.warnings.push_back(fmt("Feature '%s': its hole wall or face is below the voxel resolution; supports and loads act on the whole feature.",
                                           f.name.c_str()));
                for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
                    if (out.featureOf[g.elem(i, j, k)] != int(q)) continue;
                    for (int m = 0; m < 8; ++m) {
                        const size_t n = g.elemNode(i, j, k, m);
                        if (mark[n] != int(q)) { mark[n] = int(q); iface[q].push_back(uint32_t(n)); }
                    }
                }
            }
        }
    }
    out.interfaceNodes.resize(iface.size());
    for (size_t q = 0; q < iface.size(); ++q) out.interfaceNodes[q] = iface[q].size();

    // Interface node coordinates, for distributing forces, torques and mass loads.
    std::vector<std::vector<std::array<double, 3>>> ipts(iface.size());
    for (size_t q = 0; q < iface.size(); ++q)
        for (uint32_t n : iface[q]) {
            const size_t sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
            const size_t ni = n % sx, nj = (n / sx) % sy, nk = n / (sx * sy);
            ipts[q].push_back({g.origin[0] + double(ni) * g.h, g.origin[1] + double(nj) * g.h, g.origin[2] + double(nk) * g.h});
        }
    auto centroid = [&](int q) {
        std::array<double, 3> c{0, 0, 0};
        for (const auto& p : ipts[q]) for (int a = 0; a < 3; ++a) c[a] += p[a] / double(ipts[q].size());
        return c;
    };
    for (size_t c = 0; c < s.caseNames.size(); ++c) {
        LoadCase lc;
        lc.name = s.caseNames[c];
        lc.weight = s.caseWeights[c];
        lc.enabled = s.caseEnabled[c] != 0;
        lc.fixed.assign(nn, 0);
        std::vector<double> f(3 * nn, 0.0);
        auto apply = [&](int q, const double F[3], const double M[3], const double about[3], const std::string& what) {
            std::vector<std::array<double, 3>> nf;
            try {
                distributeLoad(ipts[q], F, M, about, nf);
            } catch (const std::exception&) {
                throw std::runtime_error(fmt("generate: %s on '%s' cannot be applied: the feature's hole wall or face is a single row of nodes "
                                             "at this voxel size, which cannot take a moment. Use a smaller voxel size.", what.c_str(), s.features[q].name.c_str()));
            }
            for (size_t k = 0; k < iface[q].size(); ++k)
                for (int a = 0; a < 3; ++a) f[3 * size_t(iface[q][k]) + a] += nf[k][a];
        };
        const double zero[3] = {0, 0, 0};
        for (const FeatureLoad& l : s.loads) {
            if (l.loadCase != int(c)) continue;
            const auto& nodes = iface[l.feature];
            if (l.kind == FeatureLoad::Support) {
                const uint8_t bits = uint8_t((l.fix[0] ? FixX : 0) | (l.fix[1] ? FixY : 0) | (l.fix[2] ? FixZ : 0));
                for (uint32_t n : nodes) lc.fixed[n] |= bits;
            } else if (l.kind == FeatureLoad::Force) {
                if (l.force[0] == 0 && l.force[1] == 0 && l.force[2] == 0) continue;
                const auto ctr = centroid(l.feature);
                apply(l.feature, l.force, zero, ctr.data(), "a force");
            } else {
                if (l.torque[0] == 0 && l.torque[1] == 0 && l.torque[2] == 0) continue;
                apply(l.feature, zero, l.torque, zero, "a torque");
            }
        }
        for (const FeatureMass& m : s.masses) {
            const auto F = massForce(s, m, c);
            if (F[0] == 0 && F[1] == 0 && F[2] == 0) continue;
            const auto P = massCentre(s, m);
            apply(m.feature, F.data(), zero, P.data(), "mass '" + m.name + "'");
        }
        for (size_t d = 0; d < f.size(); ++d) if (f[d] != 0) lc.load.emplace_back(uint32_t(d), f[d]);
        p.cases.push_back(std::move(lc));
    }
    return out;
}

TriMesh generatedSurface(const GenerateSetup& s, const Grid& g, const std::vector<float>& filtered, float iso, int upsample, int smoothIters) {
    if (filtered.size() != g.numElems()) throw std::runtime_error("generatedSurface: field size does not match the grid");
    const int up = std::clamp(upsample, 1, 4);
    Grid fg = g;
    fg.nx = g.nx * up; fg.ny = g.ny * up; fg.nz = g.nz * up; fg.h = g.h / up;
    double lo[3], hi[3];
    envelopeBox(s, lo, hi);
    const double hf = fg.h;
    std::vector<float> field(fg.numElems());
    std::vector<float> solidD(fg.numElems()), voidD(fg.numElems()); // distances, for pinning later
    auto rho = [&](int i, int j, int k) -> double {
        if (i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz) return 0.0;
        return filtered[g.elem(i, j, k)];
    };
    // Trilinear interpolation of the voxel-centre density at a point.
    auto density = [&](const double p[3]) {
        const double x = (p[0] - g.origin[0]) / g.h - 0.5, y = (p[1] - g.origin[1]) / g.h - 0.5, z = (p[2] - g.origin[2]) / g.h - 0.5;
        const int x0 = int(std::floor(x)), y0 = int(std::floor(y)), z0 = int(std::floor(z));
        const double tx = x - x0, ty = y - y0, tz = z - z0;
        double d = 0;
        for (int q = 0; q < 8; ++q) {
            const double w = ((q & 1) ? tx : 1 - tx) * (((q >> 1) & 1) ? ty : 1 - ty) * ((q >> 2) ? tz : 1 - tz);
            if (w > 0) d += w * rho(x0 + (q & 1), y0 + ((q >> 1) & 1), z0 + (q >> 2));
        }
        return d;
    };
    const size_t nf = fg.numElems();
    parallelFor(nf, parallelThreads(nf), [&](size_t b, size_t e1, int) {
        for (size_t e = b; e < e1; ++e) {
            const int i = int(e % fg.nx), j = int((e / fg.nx) % fg.ny), k = int(e / (size_t(fg.nx) * fg.ny));
            const double p[3] = {fg.origin[0] + (i + 0.5) * hf, fg.origin[1] + (j + 0.5) * hf, fg.origin[2] + (k + 0.5) * hf};
            const double d = density(p);
            double vmin, smin;
            int sid;
            fields(s, p, vmin, smin, sid);
            // Envelope: outside the box counts as void.
            const double envOut = std::max({lo[0] - p[0], p[0] - hi[0], lo[1] - p[1], p[1] - hi[1], lo[2] - p[2], p[2] - hi[2]});
            const double solidRamp = std::clamp(0.5 - smin / (2 * hf), 0.0, 1.0);
            const double allow = std::clamp(0.5 + std::min(vmin, -envOut) / (2 * hf), 0.0, 1.0);
            field[e] = float(std::min(std::max(d, solidRamp), allow));
            solidD[e] = float(smin);
            voidD[e] = float(std::min(vmin, -envOut));
        }
    });
    TriMesh m = extractIsosurface(fg, field, iso);
    if (smoothIters > 0 && !m.verts.empty()) {
        // Hold the vertices whose position the exact shapes decide: on a feature body's surface
        // where the generated density alone would not put material, or on a hole / keep-out /
        // envelope surface where it would. Everything else (the generated members) is smoothed.
        std::vector<uint8_t> pinned(m.verts.size(), 0);
        for (size_t v = 0; v < m.verts.size(); ++v) {
            double vmin, smin;
            int sid;
            const double p[3] = {m.verts[v][0], m.verts[v][1], m.verts[v][2]};
            fields(s, p, vmin, smin, sid);
            const double envOut = std::max({lo[0] - p[0], p[0] - hi[0], lo[1] - p[1], p[1] - hi[1], lo[2] - p[2], p[2] - hi[2]});
            const double d = density(p);
            const bool onFeature = std::abs(smin) < 0.5 * hf && d < iso;
            const bool onVoid = std::abs(std::min(vmin, -envOut)) < 0.5 * hf && (d >= iso || smin < 0.5 * hf);
            if (onFeature || onVoid) pinned[v] = 1;
        }
        // Passes are counted at voxel scale: on a mesh `up` times finer each pass smooths 1/up of
        // the length, and a diffusion length grows like sqrt(passes), so apply up^2 times as many.
        taubinSmooth(m, smoothIters * up * up, 0.5, -0.53, &pinned);
        // Smoothing moves vertices where a generated member joins a feature into the feature's body
        // (or into a hole). Put every vertex back on the surface it crossed: along the SDF gradient
        // by the signed distance (a few passes, since the union / intersection is not one SDF).
        auto grad = [&](auto&& sdf, const double q[3], double gr[3]) {
            const double e = 0.05 * hf;
            for (int a = 0; a < 3; ++a) {
                double qp[3] = {q[0], q[1], q[2]}, qm[3] = {q[0], q[1], q[2]};
                qp[a] += e; qm[a] -= e;
                gr[a] = (sdf(qp) - sdf(qm)) / (2 * e);
            }
            const double l = std::sqrt(gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]);
            if (l > 0) for (int a = 0; a < 3; ++a) gr[a] /= l;
        };
        parallelFor(m.verts.size(), parallelThreads(m.verts.size()), [&](size_t b, size_t e1, int) {
            for (size_t v = b; v < e1; ++v) {
                if (pinned[v]) continue;
                for (int pass = 0; pass < 4; ++pass) {
                    double q[3] = {m.verts[v][0], m.verts[v][1], m.verts[v][2]};
                    double vmin, smin;
                    int sid;
                    fields(s, q, vmin, smin, sid);
                    double gr[3];
                    // Feature material = bodies minus holes / clear zones / keep-outs: sdf max(body, -void).
                    const double mat = std::max(smin, -vmin);
                    if (vmin < 0) {          // inside a hole, clear zone or keep-out: out of it
                        grad([&](const double* x) { double a, c; int i; fields(s, x, a, c, i); return a; }, q, gr);
                        for (int a = 0; a < 3; ++a) m.verts[v][a] += -vmin * gr[a];
                    } else if (mat < 0) {    // inside feature material: onto its nearest boundary
                        grad([&](const double* x) { double a, c; int i; fields(s, x, a, c, i); return std::max(c, -a); }, q, gr);
                        for (int a = 0; a < 3; ++a) m.verts[v][a] += -mat * gr[a];
                    } else {
                        break;
                    }
                }
            }
        });
    }
    return m;
}

std::vector<std::array<double, 3>> keepOutWireframe(const KeepOut& k) {
    std::vector<std::array<double, 3>> seg;
    const Frame fr = frameOf(k.axis, k.angleDeg);
    const V c = vec(k.pos);
    auto put = [&](V a, V b) { seg.push_back({a.x, a.y, a.z}); seg.push_back({b.x, b.y, b.z}); };
    auto circle = [&](V centre, V e1, V e2, double r) {
        const int n = 32;
        for (int q = 0; q < n; ++q) {
            const double t0 = 2 * kPi * q / n, t1 = 2 * kPi * (q + 1) / n;
            put(centre + r * std::cos(t0) * e1 + r * std::sin(t0) * e2, centre + r * std::cos(t1) * e1 + r * std::sin(t1) * e2);
        }
    };
    if (k.kind == KeepOutKind::Box) {
        const double h[3] = {0.5 * k.sizeA, 0.5 * k.sizeB, 0.5 * k.sizeC};
        auto corner = [&](int m) { return c + ((m & 1) ? h[0] : -h[0]) * fr.u + (((m >> 1) & 1) ? h[1] : -h[1]) * fr.v + ((m >> 2) ? h[2] : -h[2]) * fr.w; };
        static const int ed[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        for (const auto& e : ed) put(corner(e[0]), corner(e[1]));
    } else if (k.kind == KeepOutKind::Cylinder) {
        const double r = 0.5 * k.sizeA, hl = 0.5 * k.sizeC;
        circle(c + hl * fr.w, fr.u, fr.v, r);
        circle(c + (-hl) * fr.w, fr.u, fr.v, r);
        for (int q = 0; q < 4; ++q) {
            const double t = 0.5 * kPi * q;
            const V o = r * std::cos(t) * fr.u + r * std::sin(t) * fr.v;
            put(c + o + hl * fr.w, c + o + (-hl) * fr.w);
        }
    } else {
        const double r = 0.5 * k.sizeA;
        circle(c, V{1, 0, 0}, V{0, 1, 0}, r);
        circle(c, V{0, 1, 0}, V{0, 0, 1}, r);
        circle(c, V{0, 0, 1}, V{1, 0, 0}, r);
    }
    return seg;
}

int nearestFeature(const GenerateSetup& s, const double p[3]) {
    int best = -1;
    double bd = 1e300;
    for (size_t q = 0; q < s.features.size(); ++q) {
        const double d = std::min(std::abs(featureSolidSdf(s.features[q], p)), std::abs(featureVoidSdf(s.features[q], p)));
        if (d < bd) { bd = d; best = int(q); }
    }
    return best;
}

// ---------------------------------------------------------------- checks

std::vector<Issue> checkGenerate(const GenerateSetup& s) {
    std::vector<Issue> out;
    if (s.features.empty()) {
        out.push_back(issue(Issue::Error, "Add the features the part must have",
                            "The generator connects features: mounting holes, bolt patterns, pads, tubes or blocks.",
                            {"In step 1, press one of the 'Add' buttons and enter the feature's position and size in mm."}, 1));
        return out;
    }
    for (size_t q = 0; q < s.features.size(); ++q) {
        const Feature& f = s.features[q];
        const bool holes = f.kind == FeatureKind::HoleMount || f.kind == FeatureKind::BoltPattern;
        if (holes && !(f.bossDia > f.holeDia))
            out.push_back(issue(Issue::Error, fmt("'%s': the boss must be wider than the hole", f.name.c_str()),
                                fmt("Hole %.3g mm, boss %.3g mm: there is no material around the hole.", f.holeDia, f.bossDia),
                                {"Make the boss diameter larger than the hole, e.g. hole + 2 x (2-3 mm of wall)."}, 1));
        if (!(f.height > 0) || ((f.kind == FeatureKind::Pad || f.kind == FeatureKind::Block) && !(f.sizeA > 0 && f.sizeB > 0)))
            out.push_back(issue(Issue::Error, fmt("'%s' has a zero size", f.name.c_str()), "", {"Enter positive sizes in mm."}, 1));
        if (f.kind == FeatureKind::Tube) {
            const double d[3] = {f.end[0] - f.pos[0], f.end[1] - f.pos[1], f.end[2] - f.pos[2]};
            if (std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= 0)
                out.push_back(issue(Issue::Error, fmt("'%s': start and end are the same point", f.name.c_str()), "", {"Enter different start and end points."}, 1));
        }
        const double minDim = holes ? std::min(f.bossDia - f.holeDia, f.height) : std::min({f.height, f.kind == FeatureKind::Tube ? f.bossDia : f.sizeA, f.kind == FeatureKind::Tube ? f.bossDia : f.sizeB});
        if (minDim > 0 && minDim < 2 * s.voxelSize)
            out.push_back(issue(Issue::Warning, fmt("'%s' is only %.1f voxels thick", f.name.c_str(), minDim / s.voxelSize),
                                fmt("Its thinnest part (%.3g mm) is less than two voxels (%.3g mm each), so it will look blocky in the voxel model and may "
                                    "be missed entirely.", minDim, s.voxelSize),
                                {fmt("Use a voxel size of %.3g mm or less in step 4.", minDim / 3)}, 4));
        // A feature cut by another feature's bolt path / clear zone loses material: sample its body.
        {
            double blo[3] = {1e300, 1e300, 1e300}, bhi[3] = {-1e300, -1e300, -1e300};
            featureBounds(f, blo, bhi);
            std::vector<uint8_t> cut(s.features.size(), 0), inKo(s.keepOuts.size(), 0);
            const int N = 12;
            for (int k = 0; k <= N; ++k) for (int j = 0; j <= N; ++j) for (int i = 0; i <= N; ++i) {
                const double pt[3] = {blo[0] + (bhi[0] - blo[0]) * i / N, blo[1] + (bhi[1] - blo[1]) * j / N, blo[2] + (bhi[2] - blo[2]) * k / N};
                if (featureSolidSdf(f, pt) >= 0 || featureVoidSdf(f, pt) < 0) continue; // not this feature's material
                for (size_t r = 0; r < s.features.size(); ++r)
                    if (r != q && featureVoidSdf(s.features[r], pt) < 0) cut[r] = 1;
                for (size_t r = 0; r < s.keepOuts.size(); ++r)
                    if (keepOutSdf(s.keepOuts[r], pt) < 0) inKo[r] = 1;
            }
            // (Tested on the feature's material, not its centre: a bolt pattern's centre is empty.)
            for (size_t r = 0; r < s.keepOuts.size(); ++r)
                if (inKo[r])
                    out.push_back(issue(Issue::Warning, fmt("Keep-out '%s' cuts into '%s'", s.keepOuts[r].name.c_str(), f.name.c_str()),
                                        "Keep-outs win over features: the part of the feature inside the keep-out is left out.",
                                        {"Move or shrink the keep-out, or move the feature."}, 2));
            for (size_t r = 0; r < s.features.size(); ++r)
                if (cut[r])
                    out.push_back(issue(Issue::Warning, fmt("The clear zone of '%s' cuts through '%s'", s.features[r].name.c_str(), f.name.c_str()),
                                        "A hole's bolt path (or the space in front of a pad) is kept empty through the whole envelope, so it drills "
                                        "through this feature.",
                                        {"Move one of the features so the bolt path misses the other, or untick 'keep clear' on '" + s.features[r].name + "'."}, 1));
        }
    }

    for (const FeatureMass& m : s.masses) {
        if (m.feature < 0 || m.feature >= int(s.features.size()))
            out.push_back(issue(Issue::Error, fmt("Mass '%s' is not attached to a feature", m.name.c_str()), "", {"Delete the mass and add it again on a feature."}, 1));
        else if (!(m.grams > 0))
            out.push_back(issue(Issue::Error, fmt("Mass '%s' has no weight", m.name.c_str()), "",
                                {fmt("Enter its mass in grams on feature '%s' in step 1, or delete it.", s.features[m.feature].name.c_str())}, 1));
    }

    int enabled = 0;
    for (uint8_t e : s.caseEnabled) enabled += e != 0;
    if (enabled == 0)
        out.push_back(issue(Issue::Error, "All load cases are switched off", "", {"Tick 'on' for at least one load case in step 3."}, 3));
    for (size_t c = 0; c < s.caseNames.size(); ++c) {
        if (!s.caseEnabled[c]) continue;
        const std::string name = "'" + s.caseNames[c] + "'";
        int axes = 0, nSup = 0, nLoad = 0;
        std::map<int, int> featFix;
        std::vector<int> loadFeat;
        for (const FeatureLoad& l : s.loads) {
            if (l.loadCase != int(c) || l.feature < 0 || l.feature >= int(s.features.size())) continue;
            if (l.kind == FeatureLoad::Support) {
                ++nSup;
                const int bits = (l.fix[0] ? 1 : 0) | (l.fix[1] ? 2 : 0) | (l.fix[2] ? 4 : 0);
                axes |= bits;
                featFix[l.feature] |= bits;
            } else if ((l.kind == FeatureLoad::Force && (l.force[0] != 0 || l.force[1] != 0 || l.force[2] != 0)) ||
                       (l.kind == FeatureLoad::Torque && (l.torque[0] != 0 || l.torque[1] != 0 || l.torque[2] != 0))) {
                ++nLoad;
                loadFeat.push_back(l.feature);
            }
        }
        for (const FeatureMass& m : s.masses) {
            if (m.feature < 0 || m.feature >= int(s.features.size())) continue;
            const auto F = massForce(s, m, c);
            if (F[0] != 0 || F[1] != 0 || F[2] != 0) { ++nLoad; loadFeat.push_back(m.feature); }
        }
        const std::string multi = s.caseNames.size() > 1 ? " Make sure " + name + " is the active load case (the dot in step 3)." : "";
        if (nSup == 0)
            out.push_back(issue(Issue::Error, "Nothing holds the part in " + name,
                                "Pick the feature(s) the part is bolted or clamped by and mark them as supports. (Parts held only by their loads, "
                                "like a frame in flight, come in a later version.)",
                                {"Select a feature in step 1 and, under 'In the active load case', press 'Fixed support'." + multi}, 3, int(c)));
        else if (axes != 7) {
            std::string miss;
            for (int a = 0; a < 3; ++a) if (!((axes >> a) & 1)) miss += std::string(miss.empty() ? "" : " and ") + "XYZ"[a];
            out.push_back(issue(Issue::Error, "In " + name + " the part can still slide along " + miss, "",
                                {"Tick " + miss + " on a support feature." + multi}, 3, int(c)));
        }
        if (nLoad == 0)
            out.push_back(issue(Issue::Error, "No load acts in " + name,
                                "The part is made stiff against its loads; without one there is nothing to design for.",
                                {"Select the feature the load acts on and enter the force (N) or torque (N mm) under 'In load case ...'." + multi,
                                 "Or attach a mass (motor, battery) to a feature in step 1; the load case's g-load (step 3) then pushes on it."}, 3, int(c)));
        else {
            bool all = true;
            for (int f : loadFeat) all = all && featFix.count(f) && featFix[f] == 7;
            if (all)
                out.push_back(issue(Issue::Error, "The load in " + name + " acts only on fixed features",
                                    "A force, torque or mass on a fixed feature goes straight into the support.",
                                    {"Put the load on a feature that is not a support."}, 3, int(c)));
        }
    }
    const OptSettings& o = s.settings;
    if (o.formulation == Formulation::MinVolume && !o.stressConstraint && !(o.complianceLimit > 0))
        out.push_back(issue(Issue::Error, "'Lightest part within limits' needs a limit", "",
                            {"Tick 'stress constraint' and enter a limit, and/or tick 'compliance limit' in step 5."}, 5));
    if (o.stressConstraint && s.material.yield > 0 && o.stressLimit > s.material.yield)
        out.push_back(issue(Issue::Warning, "The stress limit is above the yield strength", "",
                            {fmt("Use a limit below %.3g MPa, e.g. %.3g MPa for a safety factor of 2.", s.material.yield, s.material.yield / 2)}, 5));
    return out;
}

std::vector<Issue> checkGenerateFull(const GenerateSetup& s) {
    std::vector<Issue> out;
    GenerateModel m;
    try {
        m = buildGenerated(s);
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        if (msg.find("too small for the voxel size") != std::string::npos)
            out.push_back(issue(Issue::Error, "A feature is too small for the voxel size", msg,
                                {"Lower the voxel size in step 4, or make the feature larger."}, 4));
        else {
            Issue i = explainError(msg);
            out.push_back(i);
        }
        return out;
    }
    for (const std::string& w : m.warnings) out.push_back(issue(Issue::Warning, "A feature's surface is below the voxel resolution", w, {"Lower the voxel size in step 4."}, 4));
    size_t design = 0, solid = 0;
    for (uint8_t c : m.problem.cls) { design += c == Design; solid += c == Solid; }
    if (design == 0)
        out.push_back(issue(Issue::Error, "There is no room to generate material", "The envelope is filled by features, holes and keep-outs.",
                            {"Increase the margins in step 2, or remove keep-outs."}, 2));
    if (s.settings.formulation == Formulation::MinCompliance && design + solid > 0) {
        const double frac = double(solid) / double(design + solid);
        if (frac >= s.settings.volfrac)
            out.push_back(issue(Issue::Error, fmt("The features already use %.0f %% of the envelope, more than the %.0f %% volume fraction", 100 * frac, 100 * s.settings.volfrac),
                                "The volume fraction is the material budget for the whole envelope, and features are always full.",
                                {fmt("Raise the volume fraction in step 5 to at least %.2f.", std::ceil(100 * frac + 2) / 100), "Or enlarge the envelope margins in step 2."}, 5));
    }
    const std::vector<FreeMotion> fm = findFreeMotions(m.problem);
    std::map<int, int> perCase;
    for (const FreeMotion& f : fm) perCase[f.loadCase]++;
    for (const auto& [c, n] : perCase) {
        std::string what;
        for (const FreeMotion& f : fm)
            if (f.loadCase == c) { what = f.describe(m.problem.cases); break; }
        out.push_back(issue(Issue::Error, "In '" + s.caseNames[c] + "' the part is not fully held",
                            what + " A single hole mount or a row of holes on one line acts like a hinge.",
                            {"Add a support on a second feature away from that axis (e.g. a second mounting hole), or use a bolt pattern as the support."},
                            3, c));
    }
    return out;
}

// ---------------------------------------------------------------- files

namespace {
json v3(const double* p) { return json::array({p[0], p[1], p[2]}); }
void r3(const json& j, const char* key, double* p) {
    if (j.contains(key)) for (int a = 0; a < 3; ++a) p[a] = j[key][a];
}
const char* kindKey(FeatureKind k) {
    switch (k) {
    case FeatureKind::HoleMount: return "hole_mount";
    case FeatureKind::BoltPattern: return "bolt_pattern";
    case FeatureKind::Pad: return "pad";
    case FeatureKind::Tube: return "tube";
    case FeatureKind::Block: return "block";
    }
    return "hole_mount";
}
} // namespace

void saveGenerate(const std::string& path, const GenerateSetup& s) {
    json j;
    j["format"] = "topopt-generate-1";
    j["voxel_size_mm"] = s.voxelSize;
    j["margin_mm"] = {s.margin[0], s.margin[1], s.margin[2], s.margin[3], s.margin[4], s.margin[5]};
    j["material"] = {{"name", s.material.name}, {"E_MPa", s.material.E}, {"nu", s.material.nu}, {"yield_MPa", s.material.yield}, {"density_g_cm3", s.material.density}};
    j["export_upsample"] = s.exportUpsample;
    j["smooth_iters"] = s.smoothIters;
    for (const Feature& f : s.features)
        j["features"].push_back({{"name", f.name}, {"kind", kindKey(f.kind)}, {"pos_mm", v3(f.pos)}, {"axis", v3(f.axis)}, {"angle_deg", f.angleDeg},
                                 {"hole_mm", f.holeDia}, {"boss_mm", f.bossDia}, {"height_mm", f.height}, {"circular", f.circular}, {"count", f.count},
                                 {"spacing_a_mm", f.spacingA}, {"spacing_b_mm", f.spacingB}, {"circle_mm", f.circleDia}, {"size_a_mm", f.sizeA},
                                 {"size_b_mm", f.sizeB}, {"end_mm", v3(f.end)}, {"keep_clear", f.keepClear}});
    for (const KeepOut& k : s.keepOuts)
        j["keep_outs"].push_back({{"name", k.name}, {"kind", k.kind == KeepOutKind::Box ? "box" : k.kind == KeepOutKind::Cylinder ? "cylinder" : "sphere"},
                                  {"pos_mm", v3(k.pos)}, {"axis", v3(k.axis)}, {"angle_deg", k.angleDeg}, {"size_a_mm", k.sizeA}, {"size_b_mm", k.sizeB}, {"size_c_mm", k.sizeC}});
    for (size_t c = 0; c < s.caseNames.size(); ++c) {
        const auto gl = caseGLoadOf(s, c);
        j["load_cases"].push_back({{"name", s.caseNames[c]}, {"weight", s.caseWeights[c]}, {"enabled", s.caseEnabled[c] != 0}, {"g_load", v3(gl.data())}});
    }
    for (const FeatureLoad& l : s.loads)
        j["loads"].push_back({{"kind", l.kind == FeatureLoad::Support ? "support" : l.kind == FeatureLoad::Torque ? "torque" : "force"}, {"feature", l.feature},
                              {"load_case", l.loadCase}, {"fix", {l.fix[0], l.fix[1], l.fix[2]}}, {"force_N", v3(l.force)}, {"torque_Nmm", v3(l.torque)}});
    for (const FeatureMass& m : s.masses)
        j["masses"].push_back({{"name", m.name}, {"feature", m.feature}, {"mass_g", m.grams}, {"offset_mm", v3(m.offset)}});
    const OptSettings& o = s.settings;
    j["settings"] = {{"volfrac", o.volfrac}, {"rmin_mm", o.rmin}, {"max_iter", o.maxIter}, {"stress_constraint", o.stressConstraint},
                     {"stress_limit_MPa", o.stressLimit}, {"formulation", o.formulation == Formulation::MinVolume ? "min_volume" : "min_compliance"},
                     {"compliance_limit_Nmm", o.complianceLimit}};
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << j.dump(2) << '\n';
}

GenerateSetup loadGenerate(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    const json j = json::parse(f);
    if (j.value("format", "") != "topopt-generate-1") throw std::runtime_error("not a topopt setup file (expected a generate project): " + path);
    GenerateSetup s;
    s.voxelSize = j.value("voxel_size_mm", s.voxelSize);
    if (j.contains("margin_mm")) for (int a = 0; a < 6; ++a) s.margin[a] = j["margin_mm"][a];
    if (j.contains("material")) {
        const json& m = j["material"];
        s.material.name = m.value("name", "custom");
        s.material.E = m.value("E_MPa", 2000.0); s.material.nu = m.value("nu", 0.3);
        s.material.yield = m.value("yield_MPa", 0.0); s.material.density = m.value("density_g_cm3", 0.0);
    }
    s.exportUpsample = j.value("export_upsample", s.exportUpsample);
    s.smoothIters = j.value("smooth_iters", s.smoothIters);
    if (j.contains("features"))
        for (const json& jf : j["features"]) {
            Feature f;
            f.name = jf.value("name", "Feature");
            const std::string k = jf.value("kind", "hole_mount");
            f.kind = k == "bolt_pattern" ? FeatureKind::BoltPattern : k == "pad" ? FeatureKind::Pad : k == "tube" ? FeatureKind::Tube : k == "block" ? FeatureKind::Block : FeatureKind::HoleMount;
            r3(jf, "pos_mm", f.pos); r3(jf, "axis", f.axis); r3(jf, "end_mm", f.end);
            f.angleDeg = jf.value("angle_deg", 0.0);
            f.holeDia = jf.value("hole_mm", f.holeDia); f.bossDia = jf.value("boss_mm", f.bossDia); f.height = jf.value("height_mm", f.height);
            f.circular = jf.value("circular", false); f.count = jf.value("count", 4);
            f.spacingA = jf.value("spacing_a_mm", f.spacingA); f.spacingB = jf.value("spacing_b_mm", f.spacingB); f.circleDia = jf.value("circle_mm", f.circleDia);
            f.sizeA = jf.value("size_a_mm", f.sizeA); f.sizeB = jf.value("size_b_mm", f.sizeB);
            f.keepClear = jf.value("keep_clear", true);
            s.features.push_back(f);
        }
    if (j.contains("keep_outs"))
        for (const json& jk : j["keep_outs"]) {
            KeepOut k;
            k.name = jk.value("name", "Keep-out");
            const std::string t = jk.value("kind", "box");
            k.kind = t == "cylinder" ? KeepOutKind::Cylinder : t == "sphere" ? KeepOutKind::Sphere : KeepOutKind::Box;
            r3(jk, "pos_mm", k.pos); r3(jk, "axis", k.axis);
            k.angleDeg = jk.value("angle_deg", 0.0);
            k.sizeA = jk.value("size_a_mm", k.sizeA); k.sizeB = jk.value("size_b_mm", k.sizeB); k.sizeC = jk.value("size_c_mm", k.sizeC);
            s.keepOuts.push_back(k);
        }
    if (j.contains("load_cases")) {
        s.caseNames.clear(); s.caseWeights.clear(); s.caseEnabled.clear(); s.caseGLoad.clear();
        for (const json& jc : j["load_cases"]) {
            s.caseNames.push_back(jc.value("name", "Load case"));
            s.caseWeights.push_back(jc.value("weight", 1.0));
            s.caseEnabled.push_back(jc.value("enabled", true) ? 1 : 0);
            double gl[3] = {0, 0, -1};
            r3(jc, "g_load", gl);
            s.caseGLoad.push_back({gl[0], gl[1], gl[2]});
        }
    }
    if (j.contains("loads"))
        for (const json& jl : j["loads"]) {
            FeatureLoad l;
            const std::string kind = jl.value("kind", "force");
            l.kind = kind == "support" ? FeatureLoad::Support : kind == "torque" ? FeatureLoad::Torque : FeatureLoad::Force;
            l.feature = jl.value("feature", 0);
            l.loadCase = jl.value("load_case", 0);
            if (jl.contains("fix")) for (int a = 0; a < 3; ++a) l.fix[a] = jl["fix"][a];
            r3(jl, "force_N", l.force);
            r3(jl, "torque_Nmm", l.torque);
            s.loads.push_back(l);
        }
    if (j.contains("masses"))
        for (const json& jm : j["masses"]) {
            FeatureMass m;
            m.name = jm.value("name", "Mass");
            m.feature = jm.value("feature", 0);
            m.grams = jm.value("mass_g", 0.0);
            r3(jm, "offset_mm", m.offset);
            s.masses.push_back(m);
        }
    if (j.contains("settings")) {
        const json& o = j["settings"];
        s.settings.volfrac = o.value("volfrac", s.settings.volfrac);
        s.settings.rmin = o.value("rmin_mm", s.settings.rmin);
        s.settings.maxIter = o.value("max_iter", s.settings.maxIter);
        s.settings.stressConstraint = o.value("stress_constraint", false);
        s.settings.stressLimit = o.value("stress_limit_MPa", 0.0);
        s.settings.formulation = o.value("formulation", std::string("min_compliance")) == "min_volume" ? Formulation::MinVolume : Formulation::MinCompliance;
        s.settings.complianceLimit = o.value("compliance_limit_Nmm", 0.0);
    }
    return s;
}

GenerateSetup exampleBracket() {
    GenerateSetup s;
    s.material = materialLibrary()[0];
    s.voxelSize = 1.0;
    // Two bolts into a wall (axis x), and a hole 60 mm out and 20 mm down that carries a load.
    Feature a;
    a.name = "Wall bolt top"; a.kind = FeatureKind::HoleMount;
    a.pos[0] = 0; a.pos[1] = 0; a.pos[2] = 15;
    a.axis[0] = 1; a.axis[1] = 0; a.axis[2] = 0;
    a.holeDia = 4.3; a.bossDia = 10; a.height = 6;
    Feature b = a;
    b.name = "Wall bolt bottom"; b.pos[2] = -15;
    Feature c;
    c.name = "Load hole"; c.kind = FeatureKind::HoleMount;
    c.pos[0] = 60; c.pos[1] = 0; c.pos[2] = -30; // clear of the wall bolts' bolt paths (z = +-15)
    c.axis[0] = 0; c.axis[1] = 1; c.axis[2] = 0;
    c.holeDia = 5.3; c.bossDia = 12; c.height = 8;
    s.features = {a, b, c};
    for (int k = 0; k < 6; ++k) s.margin[k] = 6;
    s.margin[0] = 0; // nothing behind the wall
    FeatureLoad s1; s1.kind = FeatureLoad::Support; s1.feature = 0;
    FeatureLoad s2 = s1; s2.feature = 1;
    FeatureLoad f; f.kind = FeatureLoad::Force; f.feature = 2; f.force[2] = -200;
    s.loads = {s1, s2, f};
    s.caseNames = {"Hanging load"};
    s.settings.volfrac = 0.15;
    s.settings.rmin = 2.0;
    return s;
}

} // namespace topopt
