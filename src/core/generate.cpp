#include "generate.h"
#include "isosurface.h"
#include "connectivity.h"
#include "parallel.h"
#include "rigid.h"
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
    case FeatureKind::Hook: return "Hook / saddle";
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

// Hook frame: the bar axis d (pos -> end, length L), the arc centre m (axis made perpendicular
// to d) and n = d x m. For a point: position t along the bar, (x, y) across it in (m, n).
struct HookFrame { V d, m, n; double L; };
inline HookFrame hookFrame(const Feature& f) {
    HookFrame h;
    const V s = vec(f.pos), e = vec(f.end);
    h.L = len(e - s);
    h.d = h.L > 0 ? (1.0 / h.L) * (e - s) : V{1, 0, 0};
    V m = vec(f.axis);
    m = m - dot(m, h.d) * h.d;
    if (!(len(m) > 1e-9)) { m = std::abs(h.d.z) < 0.9 ? V{0, 0, 1} : V{1, 0, 0}; m = m - dot(m, h.d) * h.d; }
    h.m = norm(m);
    h.n = cross(h.d, h.m);
    return h;
}
inline void hookCoords(const Feature& f, const HookFrame& h, const double p[3], double& t, double& x, double& y) {
    const V q = vec(p) - vec(f.pos);
    t = dot(q, h.d); x = dot(q, h.m); y = dot(q, h.n);
}
// Signed distance to the wedge |angle from +x| <= halfAngle in the (x, y) plane (exact in 2D).
inline double wedgeSdf(double x, double y, double halfAngle) {
    if (halfAngle >= kPi) return -kFar;
    const double ay = std::abs(y), bx = std::cos(halfAngle), by = std::sin(halfAngle);
    const double s = std::max(0.0, x * bx + ay * by);
    const double dist = std::sqrt((x - s * bx) * (x - s * bx) + (ay - s * by) * (ay - s * by));
    const bool inside = std::atan2(ay, x) <= halfAngle;
    return inside ? -dist : dist;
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
    case FeatureKind::Tube:
    case FeatureKind::Hook: {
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
    case FeatureKind::Hook: {
        // The outside cylinder cut to the arc (the bore and the opening are its void).
        const HookFrame h = hookFrame(f);
        double t, x, y;
        hookCoords(f, h, p, t, x, y);
        const double r = std::sqrt(x * x + y * y);
        return std::max(cylSdf(r, 0.0, t - 0.5 * h.L, 0.5 * f.bossDia, 0.5 * h.L), wedgeSdf(x, y, 0.5 * f.arcDeg * kPi / 180.0));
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
        // The bolt path: through the boss, and with keepClear along the whole axis (headSide 0) or
        // only where the bolt needs room: head and tool on one side, shank on the other.
        const double hb = 0.5 * f.height;
        double d = kFar;
        if (!f.keepClear || f.headSide == 0) {
            const double hl = f.keepClear ? kFar : hb + 1e-6;
            for (const auto& [ca, cb] : holeCentres(f)) d = std::min(d, cylSdf(a - ca, b - cb, c, 0.5 * f.holeDia, hl));
            return d;
        }
        const double sgn = f.headSide > 0 ? 1.0 : -1.0;
        const double headR = 0.5 * (f.headDia > 0 ? f.headDia : 2.0 * f.holeDia);
        const double hc = std::max(0.0, f.headClear), sc = std::max(0.0, f.shankClear);
        // The bore runs from the shank end to the head end (it includes the boss); the head zone
        // starts at the boss face. c is measured along the axis from the boss centre.
        const double cs = sgn * c;                          // + towards the head side
        const double bLo = -hb - sc - 1e-6, bHi = hb + 1e-6;
        for (const auto& [ca, cb] : holeCentres(f)) {
            d = std::min(d, cylSdf(a - ca, b - cb, cs - 0.5 * (bLo + bHi), 0.5 * f.holeDia, 0.5 * (bHi - bLo)));
            if (hc > 0) d = std::min(d, cylSdf(a - ca, b - cb, cs - (hb + 0.5 * hc), headR, 0.5 * hc + 1e-6));
        }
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
    case FeatureKind::Hook: {
        if (!(f.holeDia > 0)) return kFar;
        const HookFrame h = hookFrame(f);
        double t, x, y;
        hookCoords(f, h, p, t, x, y);
        const double r = std::sqrt(x * x + y * y), ri = 0.5 * f.holeDia, ro = 0.5 * f.bossDia;
        const double hl = f.keepClear ? kFar : 0.5 * h.L + 1e-6;
        // The bar, and the opening: a channel as wide as the bore from the bar's centre, away from
        // the arc, out past the outside diameter by the bore radius.
        const double bore = cylSdf(r, 0.0, t - 0.5 * h.L, ri, hl);
        const double reach = ro + ri;
        const double channel = boxSdf(x + 0.5 * reach, y, t - 0.5 * h.L, 0.5 * reach, ri, hl);
        return std::min(bore, channel);
    }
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
    // Round each side out to an even number of voxels, so that the grid (centred on the envelope,
    // with an even number of voxels) has the envelope's faces exactly on voxel faces. Otherwise
    // a layer of voxels straddles the envelope boundary: the voxel model counts it whole while the
    // export clips it at the boundary (found on a quad frame whose skins lie in that layer: the
    // export had 31 % less material than the optimized design).
    const double hv = effectiveVoxelSize(s);
    if (hv > 0)
        for (int a = 0; a < 3; ++a) {
            const double size = hi[a] - lo[a];
            long long n = std::max<long long>(2, (long long)std::ceil(size / hv - 1e-9));
            if (n % 2) ++n;
            const double pad = 0.5 * (double(n) * hv - size);
            lo[a] -= pad; hi[a] += pad;
        }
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
    for (const DeflectionLimit& d : s.deflectionLimits)
        if (d.feature < 0 || d.feature >= int(s.features.size()) || d.loadCase < 0 || d.loadCase >= int(nc))
            throw std::runtime_error("generate: a deflection limit refers to a feature or load case that does not exist.");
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

namespace {
// Voxel classes of a generate setup on grid g: void (holes, clear zones, keep-outs) -> Outside,
// feature body -> Solid, envelope -> Design, else Outside. Optionally which feature a Solid voxel
// belongs to, and which feature's void a void voxel is in.
void classifyVoxels(const GenerateSetup& s, const Grid& g, std::vector<uint8_t>& cls, std::vector<int16_t>* featureOfOut, std::vector<int16_t>* voidOfOut) {
    double lo[3], hi[3];
    envelopeBox(s, lo, hi);
    const size_t ne = g.numElems();
    cls.assign(ne, Outside);
    std::vector<int16_t> featureOfL, voidOfL;
    std::vector<int16_t>& featureOf = featureOfOut ? *featureOfOut : featureOfL;
    std::vector<int16_t>& voidOf = voidOfOut ? *voidOfOut : voidOfL;
    featureOf.assign(ne, -1);
    voidOf.assign(ne, -1);
    struct { std::vector<uint8_t>& cls; } p{cls};
    struct { std::vector<int16_t>& featureOf; } out{featureOf};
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
}
} // namespace

void symmetryCentre(const GenerateSetup& s, double c[3]) {
    if (!s.rules.autoCentre) { for (int a = 0; a < 3; ++a) c[a] = s.rules.centre[a]; return; }
    double lo[3], hi[3];
    envelopeBox(s, lo, hi);
    for (int a = 0; a < 3; ++a) c[a] = 0.5 * (lo[a] + hi[a]);
}

std::vector<int32_t> shapeRuleGroups(const GenerateSetup& s, const Grid& g, const std::vector<uint8_t>& cls) {
    const size_t ne = g.numElems();
    std::vector<int32_t> parent(ne);
    for (size_t e = 0; e < ne; ++e) parent[e] = int32_t(e);
    auto find = [&](int32_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](size_t a, size_t b) {
        const int32_t ra = find(int32_t(a)), rb = find(int32_t(b));
        if (ra != rb) parent[std::max(ra, rb)] = std::min(ra, rb);
    };
    double C[3];
    symmetryCentre(s, C);
    const ShapeRules& r = s.rules;
    // Voxel whose centre is nearest to point x (or -1 outside the grid).
    auto voxelAt = [&](const double x[3]) -> long long {
        long long id[3];
        const int n[3] = {g.nx, g.ny, g.nz};
        for (int a = 0; a < 3; ++a) {
            id[a] = std::llround((x[a] - g.origin[a]) / g.h - 0.5);
            if (id[a] < 0 || id[a] >= n[a]) return -1;
        }
        return (long long)g.elem(int(id[0]), int(id[1]), int(id[2]));
    };
    const double kTwoPi = 2 * kPi;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                if (cls[e] != Design) continue;
                const double x[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h};
                for (int a = 0; a < 3; ++a) {
                    if (!r.mirror[a]) continue;
                    double y[3] = {x[0], x[1], x[2]};
                    y[a] = 2 * C[a] - x[a];
                    const long long f = voxelAt(y);
                    if (f >= 0 && cls[size_t(f)] == Design) unite(e, size_t(f));
                }
                if (r.fold > 1) {
                    const int ax = std::clamp(r.foldAxis, 0, 2), u = (ax + 1) % 3, v = (ax + 2) % 3;
                    const double th = kTwoPi / r.fold, cs = std::cos(th), sn = std::sin(th);
                    double y[3] = {x[0], x[1], x[2]};
                    const double du = x[u] - C[u], dv = x[v] - C[v];
                    y[u] = C[u] + cs * du - sn * dv;
                    y[v] = C[v] + sn * du + cs * dv;
                    const long long f = voxelAt(y);
                    if (f >= 0 && cls[size_t(f)] == Design) unite(e, size_t(f));
                }
                if (r.flat) {
                    // The whole column, also across a feature's boss that interrupts it: the plate
                    // is the same outline above and below (an exact extrusion).
                    const int ax = std::clamp(r.flatAxis, 0, 2);
                    const int n[3] = {g.nx, g.ny, g.nz};
                    int q[3] = {i, j, k};
                    for (q[ax] = (ax == 0 ? i : ax == 1 ? j : k) + 1; q[ax] < n[ax]; ++q[ax]) {
                        const size_t f = g.elem(q[0], q[1], q[2]);
                        if (cls[f] == Design) { unite(e, f); break; }
                    }
                }
            }
    std::vector<int32_t> group(ne, -1);
    for (size_t e = 0; e < ne; ++e) if (cls[e] == Design) group[e] = find(int32_t(e));
    return group;
}

GenerateModel buildGenerated(const GenerateSetup& s) {
    validate(s);
    GenerateModel out;
    double lo[3], hi[3];
    envelopeBox(s, lo, hi);
    VoxelizeOptions vo;
    vo.h = effectiveVoxelSize(s);
    const Grid g = voxelGridForBox(lo, hi, vo);
    Problem& p = out.problem;
    p.grid = g;
    p.material = s.material;
    const size_t ne = g.numElems();
    // Which feature's void (hole / clear zone) a void voxel belongs to, for the hole-wall interface.
    std::vector<int16_t> voidOf;
    classifyVoxels(s, g, p.cls, &out.featureOf, &voidOf);
    if (s.rules.any()) p.designGroup = shapeRuleGroups(s, g, p.cls);
    if (s.rules.flat) p.flatAxis = std::clamp(s.rules.flatAxis, 0, 2);
    if (s.settings.minThickness > 0) {
        int klo = 0, khi = 0, ax = -1;
        if (s.rules.flat) {
            ax = std::clamp(s.rules.flatAxis, 0, 2);
            klo = int(std::lround((lo[ax] - g.origin[ax]) / g.h));
            khi = int(std::lround((hi[ax] - g.origin[ax]) / g.h)) - 1;
        }
        p.filterNormR = filterRadiusOf(s) / g.h;
        p.filterNorm = paddedFilterNorm(g, p.cls, p.filterNormR, ax, klo, khi);
    }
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
                            } else if (f.kind == FeatureKind::Hook) {
                                // Inside surface (touches the bore) where the bar bears: within contactDeg of contactDir.
                                for (int o = 0; o < 8 && !on; ++o) {
                                    const int ei = ni - (o & 1), ej = nj - ((o >> 1) & 1), ek = nk - (o >> 2);
                                    if (ei < 0 || ej < 0 || ek < 0 || ei >= g.nx || ej >= g.ny || ek >= g.nz) continue;
                                    on = voidOf[g.elem(ei, ej, ek)] == int(q);
                                }
                                if (on) {
                                    const HookFrame hf = hookFrame(f);
                                    const double pnt[3] = {g.origin[0] + ni * g.h, g.origin[1] + nj * g.h, g.origin[2] + nk * g.h};
                                    double t, x, y;
                                    hookCoords(f, hf, pnt, t, x, y);
                                    const double r = std::sqrt(x * x + y * y);
                                    on = r <= 0.5 * f.holeDia + 0.75 * g.h; // the bore, not the opening's sides
                                    if (on && f.contactDeg > 0 && f.contactDeg < 360 && r > 0) {
                                        const V c = vec(f.contactDir);
                                        const double cx = dot(c, hf.m), cy = dot(c, hf.n), cl = std::sqrt(cx * cx + cy * cy);
                                        if (cl > 0) on = (x * cx + y * cy) / (r * cl) >= std::cos(0.5 * f.contactDeg * kPi / 180.0) - 1e-9;
                                    }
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

        // Free body (no support in this load case): inertia relief and a 3-2-1 hold (THEORY 17.7).
        FreeBodyCase fb;
        bool anySupport = false;
        for (const FeatureLoad& l : s.loads) anySupport = anySupport || (l.loadCase == int(c) && l.kind == FeatureLoad::Support);
        if (!anySupport) {
            fb.free = true;
            const double diagLen = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
            auto resultantOf = [&](const rigid::V3& about, rigid::V3& F, rigid::V3& M, double& absSum) {
                F = {0, 0, 0}; M = {0, 0, 0}; absSum = 0;
                const size_t sx = size_t(g.nx) + 1, sy = size_t(g.ny) + 1;
                for (size_t n = 0; n < nn; ++n) {
                    const rigid::V3 fn{f[3 * n], f[3 * n + 1], f[3 * n + 2]};
                    if (fn[0] == 0 && fn[1] == 0 && fn[2] == 0) continue;
                    const rigid::V3 r{g.origin[0] + double(n % sx) * g.h - about[0], g.origin[1] + double((n / sx) % sy) * g.h - about[1],
                                      g.origin[2] + double(n / (sx * sy)) * g.h - about[2]};
                    const rigid::V3 m = rigid::cross(r, fn);
                    for (int a = 0; a < 3; ++a) { F[a] += fn[a]; M[a] += m[a]; }
                    absSum += rigid::norm(fn);
                }
            };
            std::vector<rigid::V3> mp;
            std::vector<double> mm;
            std::vector<const FeatureMass*> mref;
            for (const FeatureMass& m : s.masses)
                if (m.grams > 0) { mp.push_back(massCentre(s, m)); mm.push_back(m.grams); mref.push_back(&m); }
            double M = 0;
            rigid::V3 C{0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])};
            if (!mm.empty()) {
                C = {0, 0, 0};
                for (size_t k = 0; k < mm.size(); ++k) { M += mm[k]; for (int a = 0; a < 3; ++a) C[a] += mm[k] * mp[k][a]; }
                for (double& x : C) x /= M;
            }
            rigid::V3 F, Mc;
            double absSum;
            resultantOf(C, F, Mc, absSum);
            if (M <= 0) {
                if (rigid::norm(F) > 1e-9 * absSum || rigid::norm(Mc) > 1e-9 * absSum * diagLen)
                    throw std::runtime_error(fmt("generate: free body: '%s' has no supports and no masses, so nothing balances its loads. Mark a support, "
                                                 "or attach the masses the part carries (motors, battery) so the loads are balanced by their inertia.",
                                                 lc.name.c_str()));
            } else {
                // Linear and angular acceleration of the rigid body (point masses, quasi-static).
                const rigid::V3 a{F[0] / M, F[1] / M, F[2] / M}; // [N/g]
                rigid::V3 alpha;
                const rigid::V3 rest = rigid::solveSym3(rigid::inertia(mp, mm, C), Mc, alpha);
                if (rigid::norm(rest) > 1e-6 * (rigid::norm(Mc) + rigid::norm(F) * diagLen) + 1e-12)
                    throw std::runtime_error(fmt("generate: free body: in '%s' the loads twist the part about the line through its masses "
                                                 "(%.3g N mm), but masses on one line cannot resist that. Add a mass away from that line, "
                                                 "or mark a support.", lc.name.c_str(), rigid::norm(rest)));
                for (size_t k = 0; k < mm.size(); ++k) {
                    const rigid::V3 r{mp[k][0] - C[0], mp[k][1] - C[1], mp[k][2] - C[2]};
                    const rigid::V3 ar = rigid::cross(alpha, r);
                    const double Fk[3] = {-mm[k] * (a[0] + ar[0]), -mm[k] * (a[1] + ar[1]), -mm[k] * (a[2] + ar[2])};
                    apply(mref[k]->feature, Fk, zero, mp[k].data(), "the inertia of mass '" + mref[k]->name + "'");
                }
                fb.totalMass = M;
                for (int q = 0; q < 3; ++q) {
                    fb.centre[q] = C[q];
                    fb.accel[q] = a[q] * 1000.0 / kStandardGravity; // N/g = 1000 m/s^2
                    fb.angAccel[q] = alpha[q] * 1e6;                // N/(g mm) = 1e6 1/s^2
                }
                double absAfter;
                resultantOf(C, F, Mc, absAfter);
                if (rigid::norm(F) > 1e-9 * absAfter || rigid::norm(Mc) > 1e-6 * absAfter * diagLen)
                    throw std::runtime_error("generate: free body: internal error, the loads did not balance after inertia relief");
            }
            // 3-2-1 hold on three far-apart keep-solid interface nodes: statically determinate, so
            // with balanced loads it carries no force and only removes the rigid-body motion.
            std::vector<uint32_t> cand;
            std::vector<rigid::V3> cp;
            for (size_t q = 0; q < iface.size(); ++q)
                for (size_t k = 0; k < iface[q].size(); ++k) { cand.push_back(iface[q][k]); cp.push_back(ipts[q][k]); }
            rigid::V3 mid{0, 0, 0};
            for (const auto& x : cp) for (int a = 0; a < 3; ++a) mid[a] += x[a] / double(cp.size());
            auto far = [&](const rigid::V3& from) {
                size_t best = 0; double bd = -1;
                for (size_t k = 0; k < cp.size(); ++k) {
                    const rigid::V3 d{cp[k][0] - from[0], cp[k][1] - from[1], cp[k][2] - from[2]};
                    if (rigid::dot(d, d) > bd) { bd = rigid::dot(d, d); best = k; }
                }
                return best;
            };
            const size_t ia = far(mid), ib = far(cp[ia]);
            const rigid::V3 A = cp[ia], ab{cp[ib][0] - A[0], cp[ib][1] - A[1], cp[ib][2] - A[2]};
            size_t ic = ia; double bc = -1;
            for (size_t k = 0; k < cp.size(); ++k) {
                const rigid::V3 d{cp[k][0] - A[0], cp[k][1] - A[1], cp[k][2] - A[2]};
                const double x = rigid::norm(rigid::cross(ab, d));
                if (x > bc) { bc = x; ic = k; }
            }
            const rigid::V3 ac{cp[ic][0] - A[0], cp[ic][1] - A[1], cp[ic][2] - A[2]};
            if (!(rigid::norm(ab) > 0) || !(bc > 1e-9 * rigid::dot(ab, ab)))
                throw std::runtime_error(fmt("generate: free body: '%s': the features lie on one line, so the part cannot be held for the analysis.", lc.name.c_str()));
            // Which directions to fix at B (two) and C (one): the best-conditioned determinate set.
            const rigid::V3 E[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            double bestDet = -1; int bestDrop = 0, bestC = 0;
            for (int drop = 0; drop < 3; ++drop)
                for (int cAx = 0; cAx < 3; ++cAx) {
                    rigid::V3 rows[3];
                    int k = 0;
                    for (int ax = 0; ax < 3; ++ax) if (ax != drop) rows[k++] = rigid::cross(ab, E[ax]);
                    rows[2] = rigid::cross(ac, E[cAx]);
                    const double det = std::abs(rigid::dot(rows[0], rigid::cross(rows[1], rows[2]))) / (rigid::dot(ab, ab) * rigid::norm(ac) + 1e-300);
                    if (det > bestDet) { bestDet = det; bestDrop = drop; bestC = cAx; }
                }
            fb.holdNodes[0] = cand[ia]; fb.holdBits[0] = FixX | FixY | FixZ;
            fb.holdNodes[1] = cand[ib]; fb.holdBits[1] = uint8_t(7 & ~(1 << bestDrop));
            fb.holdNodes[2] = cand[ic]; fb.holdBits[2] = uint8_t(1 << bestC);
            for (int q = 0; q < 3; ++q) lc.fixed[fb.holdNodes[q]] |= fb.holdBits[q];
            fb.reference = referenceFeatureOf(s);
            lc.relativeTo = iface[fb.reference];
        }
        // Deflection limits of this load case: relative to the supports, or for a free body to the
        // reference feature.
        for (const DeflectionLimit& dl : s.deflectionLimits) {
            if (dl.loadCase != int(c) || dl.feature < 0 || dl.feature >= int(s.features.size())) continue;
            const std::string nm = fmt("'%s' in '%s'", s.features[dl.feature].name.c_str(), lc.name.c_str());
            lc.dispLimits.push_back(makeDispLimit(g, iface[dl.feature], fb.free ? &iface[fb.reference] : nullptr, dl.anyDirection, dl.dir, dl.limit, nm));
        }
        out.freeBody.push_back(fb);
        for (size_t d = 0; d < f.size(); ++d) if (f[d] != 0) lc.load.emplace_back(uint32_t(d), f[d]);
        p.cases.push_back(std::move(lc));
    }
    return out;
}

bool caseIsFree(const GenerateSetup& s, size_t c) {
    for (const FeatureLoad& l : s.loads)
        if (l.loadCase == int(c) && l.kind == FeatureLoad::Support) return false;
    return true;
}

std::string describeFreeBody(const GenerateSetup& s, const GenerateModel& m, size_t c) {
    if (c >= m.freeBody.size() || !m.freeBody[c].free) return "";
    FreeBodyCase fb = m.freeBody[c];
    double a = std::sqrt(fb.accel[0] * fb.accel[0] + fb.accel[1] * fb.accel[1] + fb.accel[2] * fb.accel[2]);
    double w = std::sqrt(fb.angAccel[0] * fb.angAccel[0] + fb.angAccel[1] * fb.angAccel[1] + fb.angAccel[2] * fb.angAccel[2]);
    // Round-off (components 1e-16 of the total) is shown as 0; a turn below 1e-3 rad/s^2 as none.
    for (double& x : fb.accel) if (std::abs(x) < 1e-9 * a) x = 0;
    for (double& x : fb.angAccel) if (std::abs(x) < 1e-9 * w) x = 0;
    if (w < 1e-3) w = 0;
    if (a < 1e-9) a = 0;
    std::string out = fmt("'%s' is a free body: ", s.caseNames[c].c_str());
    if (fb.totalMass > 0)
        out += fmt("its loads make the %.4g g of masses accelerate at %.3g g (%.3g, %.3g, %.3g) on top of the g-load", fb.totalMass, a, fb.accel[0],
                   fb.accel[1], fb.accel[2]);
    else
        out += "its loads balance each other";
    if (w > 0) out += fmt(" and turn at %.3g rad/s^2 about (%.2f, %.2f, %.2f)", w, fb.angAccel[0] / w, fb.angAccel[1] / w, fb.angAccel[2] / w);
    out += fmt("; the masses' inertia balances the loads. Deflections are measured relative to '%s'.", s.features[fb.reference].name.c_str());
    return out;
}

OptSettings effectiveSettings(const GenerateSetup& s, const GenerateModel& m) {
    OptSettings o = s.settings;
    o.removeIslands = true; // generated parts: floating material is removed in the final stage
    // Speed (docs/SPEEDUP_OPTIONS.md, benchmark in MILESTONES): adaptive projection steps and looser
    // solves while the design forms. 0 = default, negative = off.
    // Adaptive steps only with a minimum thickness: without a length scale, fast sharpening froze a
    // one-voxel diagonal link and left a motor mount attached by edges only (quad_plate sample,
    // test_connectivity); the length-scale constraint rules such members out.
    if (o.betaMinEvery == 0) o.betaMinEvery = o.minThickness > 0 ? 8 : -1;
    if (o.solverRtolEarly == 0) o.solverRtolEarly = 1e-3;
    // Required safety factor with minimum volume: a stress limit. (With the stiffness goal the CLI and
    // app search the volume fraction instead, judged by the final part: docs/progress/improvements.md.)
    if (o.safetyFactor > 0 && s.material.yield > 0 && o.formulation == Formulation::MinVolume) {
        o.stressConstraint = true;
        o.stressLimit = s.material.yield / o.safetyFactor;
        o.optimizer = OptimizerKind::MMA;
        // ... and a buckling constraint at the same factor (THEORY 17.32); 0 in the settings = on.
        if (o.bucklingFactor == 0) o.bucklingFactor = o.safetyFactor;
    }
    if (o.bucklingFactor < 0) o.bucklingFactor = 0; // negative: switched off
    // Minimum volume: stop when the volume fell by < 1 % over 20 iterations (3D bracket: 78 of 387
    // fine iterations saved for 2.6 % more volume).
    if (o.formulation == Formulation::MinVolume && o.minVolWindow == 0) { o.minVolWindow = 20; o.minVolTol = 0.01; }
    // Stop on a 0.1 % plateau: the last ~25 iterations at 0.01 % improved compliance by < 0.2 %.
    o.tolObjective = std::max(o.tolObjective, 1e-3);
    o.volStart = 0.12;      // low volume fractions start at 12 % and thin down (THEORY 17.18)
    if (o.minThickness > 0) {
        o.rmin = o.minThickness; // the filter radius sets the length scale (THEORY 17.17)
        o.robust = false;        // the geometric constraint replaces the experimental robust option
        o.optimizer = OptimizerKind::MMA;
        if (!(o.betaMax > 0)) o.betaMax = 32;
        // Not on by default: scaling eps with the volume (lengthEpsRefVolume = 0.12) cut the thin surface
        // at 2 % only from 2.1 to 0.9 % (criterion 0.3 %) and lowered the safety factor 8 %
        // (docs/progress/improvements.md #9).
        // Minimum volume: the thickness constraint only once the design is sharp (problem.h).
        if (o.formulation == Formulation::MinVolume) o.lengthBetaStart = 8;
        // Support-free printing too: switch the rule on at beta = 8 as well. From beta = 1 MMA traded
        // the volume limit for the rule on the grey design (wall bracket, 15 %, 3 mm: volume 0.160;
        // from beta = 8: 0.1503). docs/progress/improvements.md #11.
        if (o.overhangDir >= 0) o.lengthBetaStart = std::max(o.lengthBetaStart, 8.0);
    }
    // Volume fraction of the free space (THEORY 17.29): the optimizer limits the whole envelope.
    if (s.volfracOfFreeSpace && !(s.massBudget > 0) && o.formulation == Formulation::MinCompliance)
        o.volfrac = envelopeFraction(o.volfrac, featuresShare(m.problem));
    if (s.massBudget > 0 && o.formulation == Formulation::MinCompliance) {
        if (!(s.material.density > 0)) throw std::runtime_error("generate: a mass budget in grams needs the material's density.");
        size_t inPart = 0;
        for (uint8_t c : m.problem.cls) inPart += c != Outside;
        const double vol = double(inPart) * std::pow(m.problem.grid.h, 3); // mm^3
        o.volfrac = s.massBudget * 1000.0 / s.material.density / vol;      // g -> mm^3 (g/cm^3 = 1e-3 g/mm^3)
    }
    return o;
}

std::vector<float> paddedFilterNorm(const Grid& g, const std::vector<uint8_t>& cls, double rVox, int flatAxis, int lo, int hi) {
    const size_t ne = g.numElems();
    std::vector<float> norm(ne, 0.0f);
    const int rr = int(std::ceil(rVox));
    // Same weights (and float arithmetic) as the GPU filter kernel.
    const float R = float(rVox > 0 ? rVox : 1e-3);
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                if (cls[e] == Outside) continue;
                const int c[3] = {i, j, k};
                double s = 0;
                for (int dz = -rr; dz <= rr; ++dz)
                    for (int dy = -rr; dy <= rr; ++dy)
                        for (int dx = -rr; dx <= rr; ++dx) {
                            const float w = R - std::sqrt(float(dx * dx + dy * dy + dz * dz));
                            if (w <= 0.0f) continue;
                            if (flatAxis >= 0) {
                                const int d[3] = {dx, dy, dz};
                                const int q = c[flatAxis] + d[flatAxis];
                                if (q < lo || q > hi) continue; // across the plate's faces: renormalised
                            }
                            s += double(w);
                        }
                norm[e] = float(s);
            }
    return norm;
}

double nextSearchVolume(const std::vector<SearchTrial>& trials, double S, double lo, double hi) {
    if (trials.empty()) return -1;
    const SearchTrial& last = trials.back();
    if (last.sf >= 0.98 * S && last.sf <= 1.08 * S) return -1;
    double vPass = 1e9, sfPass = 0, vFail = 0, sfFail = 0;
    for (const SearchTrial& t : trials) {
        if (t.sf >= 0.98 * S && t.volfrac < vPass) { vPass = t.volfrac; sfPass = t.sf; }
        if (t.sf < 0.98 * S && t.volfrac > vFail) { vFail = t.volfrac; sfFail = t.sf; }
    }
    double next;
    if (vFail > 0 && vPass < 1e9 && vFail < vPass) {
        if (vPass / vFail < 1.05) return -1;
        const double a = std::log(sfPass / std::max(sfFail, 1e-9)) / std::log(vPass / vFail); // local exponent
        next = a > 0.05 ? vFail * std::pow(S / std::max(sfFail, 1e-9), 1.0 / a) : std::sqrt(vPass * vFail);
        next = std::clamp(next, vFail * 1.02, vPass / 1.02);
    } else {
        next = std::clamp(last.volfrac * std::pow(1.03 * S / std::max(last.sf, 1e-6), 1.0 / 0.6), last.volfrac / 3, last.volfrac * 3);
    }
    next = std::clamp(next, lo, hi);
    for (const SearchTrial& t : trials)
        if (std::abs(t.volfrac - next) < 1e-6 * next) return -1; // nothing new to try (at a bound)
    return next;
}

LimitCorrection correctLimits(double S, double s, double b, bool bc) {
    LimitCorrection c;
    const double eff = b > 0 ? std::min(s > 0 ? s : b, b) : s;
    if (!(S > 0) || !(eff > 0) || (eff >= 0.98 * S && eff <= 1.10 * S)) return c;
    c.done = false;
    if (eff > 1.10 * S) {
        if (s > 0) c.stressScale = std::min(s / S, 1.5);
        if (b > 0 && bc) c.bucklingScale = std::max(S / b, 0.7);
        return c;
    }
    if (s > 0 && s < 0.98 * S) c.stressScale = std::max(s / S, 0.5);
    if (b > 0 && b < 0.98 * S) {
        if (bc) c.bucklingScale = std::min(S / b, 1.5);
        else c.stressScale *= std::sqrt(b / S);
    }
    return c;
}

double featuresShare(const Problem& p) {
    double solid = 0, part = 0;
    for (size_t e = 0; e < p.cls.size(); ++e) {
        if (p.cls[e] == Outside) continue;
        const double f = p.fillAt(e);
        part += f;
        if (p.cls[e] == Solid) solid += f;
    }
    return part > 0 ? solid / part : 0.0;
}

bool prepareCoarseStage(const GenerateSetup& s, const GenerateModel& fineModel, OptSettings& fine, CoarseStage& out, double betaSwitch,
                        size_t minDesignVoxels) {
    size_t nd = 0;
    for (uint8_t c : fineModel.problem.cls) nd += c == Design;
    // Minimum volume with a stress limit: hand over at beta = 4. On the coarse grid (filter radius
    // 2 voxels for a 2 mm minimum) the step to beta = 8 doubled the peak stress (3D bracket).
    if (fine.formulation == Formulation::MinVolume) betaSwitch = std::min(betaSwitch, 4.0);
    if (nd < minDesignVoxels || !(fine.betaMax > betaSwitch)) return false;
    GenerateSetup gc = s;
    const double hf = effectiveVoxelSize(s);
    gc.voxelOverride = s.settings.minThickness > 0 ? std::max(1.5 * hf, s.settings.minThickness / 2) : 1.5 * hf;
    out.voxel = gc.voxelOverride;
    out.betaSwitch = betaSwitch;
    out.model = buildGenerated(gc);
    out.settings = effectiveSettings(gc, out.model);
    out.settings.volStart = fine.volStart;
    out.settings.volfrac = fine.volfrac; // the fine stage's (a volume search changes it per run)
    // Features take a larger share on coarser voxels. When that leaves the coarse stage (almost) no
    // material to place, run the fine grid alone (improvements.md #13: features 5.4 % on the coarse
    // grid against volume fraction 0.05 stopped the coarse stage).
    if (out.settings.formulation == Formulation::MinCompliance && featuresShare(out.model.problem) > 0.9 * out.settings.volfrac) {
        out = CoarseStage{};
        return false;
    }
    out.settings.betaMax = betaSwitch;
    out.settings.tolObjective = 1e-3; // a stage, not the final design
    // Minimum volume: no thickness constraint on the coarse grid, the fine stage enforces it. With a
    // 2 mm minimum on 1 mm voxels (filter radius 2 voxels) switching it on at beta = 8 drove the stress
    // from the 25 MPa limit to 220 MPa (3D bracket); the stiffness goal is not affected.
    if (out.settings.formulation == Formulation::MinVolume) out.settings.lengthBetaStart = 2 * betaSwitch + 1;
    // The coarse stage is never the final design: no floating-material removal there (on the 3D
    // bracket, minimum volume, it cut pieces still joined through grey voxels: stress x4000).
    out.settings.removeIslands = false;
    fine.penalStart = fine.penalEnd;
    fine.betaStart = betaSwitch;
    fine.volStart = 0;
    return true;
}

double effectiveVoxelSize(const GenerateSetup& s) {
    if (s.voxelOverride > 0) return s.voxelOverride;
    if (s.settings.minThickness > 0) return std::min(s.voxelSize, s.settings.minThickness / 3.0);
    return s.voxelSize;
}

double filterRadiusOf(const GenerateSetup& s) { return s.settings.minThickness > 0 ? s.settings.minThickness : s.settings.rmin; }

int referenceFeatureOf(const GenerateSetup& s) {
    if (s.referenceFeature >= 0 && s.referenceFeature < int(s.features.size())) return s.referenceFeature;
    std::vector<double> g(s.features.size(), 0.0);
    for (const FeatureMass& m : s.masses)
        if (m.feature >= 0 && m.feature < int(g.size())) g[m.feature] += m.grams;
    int best = 0;
    for (int q = 1; q < int(g.size()); ++q) if (g[q] > g[best]) best = q;
    return best;
}

TriMesh generatedSurface(const GenerateSetup& s, const Grid& g, const std::vector<float>& filteredIn, float iso, int upsample, int smoothIters,
                         SurfaceReport* report) {
    if (filteredIn.size() != g.numElems()) throw std::runtime_error("generatedSurface: field size does not match the grid");
    // Shape rules: the filtered density of a group's voxels is averaged, so the exported part is
    // exactly symmetric / an exact extrusion (the filter itself blurs slightly differently next
    // to the envelope faces).
    std::vector<float> averaged;
    if (s.rules.any()) {
        std::vector<uint8_t> cls;
        classifyVoxels(s, g, cls, nullptr, nullptr);
        const std::vector<int32_t> grp = shapeRuleGroups(s, g, cls);
        averaged = filteredIn;
        std::vector<double> sum(grp.size(), 0.0);
        std::vector<int32_t> cnt(grp.size(), 0);
        for (size_t e = 0; e < grp.size(); ++e) if (grp[e] >= 0) { sum[grp[e]] += filteredIn[e]; ++cnt[grp[e]]; }
        for (size_t e = 0; e < grp.size(); ++e) if (grp[e] >= 0) averaged[e] = float(sum[grp[e]] / cnt[grp[e]]);
    }
    const std::vector<float>& filtered = averaged.empty() ? filteredIn : averaged;
    const int up = std::clamp(upsample, 1, 4);
    // The sampling grid extends one voxel beyond the model grid on every side: when the envelope
    // fills the model grid exactly, its faces would otherwise lie on the sampling grid's edge, where
    // the isosurface closes off ~1/12 voxel inside (measured: one-voxel skins 8.7 % thin).
    Grid fg = g;
    fg.nx = (g.nx + 2) * up; fg.ny = (g.ny + 2) * up; fg.nz = (g.nz + 2) * up; fg.h = g.h / up;
    for (int a = 0; a < 3; ++a) fg.origin[a] = g.origin[a] - g.h;
    double lo[3], hi[3];
    envelopeBox(s, lo, hi);
    const double hf = fg.h;
    std::vector<float> field(fg.numElems());
    std::vector<float> solidD(fg.numElems()), voidD(fg.numElems()); // distances, for pinning later
    // Voxel index range of the envelope (its faces lie on voxel faces, see envelopeBox). Beyond it
    // the density is continued from the nearest voxel inside, so that the exact envelope boundary
    // (the ramp of v below), not an interpolation towards zero, decides where material that fills
    // the outermost voxels ends: the voxel model has that material right up to the face. (A one
    // voxel skin on an envelope face otherwise ended ~0.2 voxels short on each side.)
    int ilo[3], ihi[3];
    for (int a = 0; a < 3; ++a) {
        const int n = a == 0 ? g.nx : a == 1 ? g.ny : g.nz;
        ilo[a] = std::clamp(int(std::lround((lo[a] - g.origin[a]) / g.h)), 0, n - 1);
        ihi[a] = std::clamp(int(std::lround((hi[a] - g.origin[a]) / g.h)) - 1, ilo[a], n - 1);
    }
    auto rho = [&](int i, int j, int k) -> double {
        i = std::clamp(i, ilo[0], ihi[0]); j = std::clamp(j, ilo[1], ihi[1]); k = std::clamp(k, ilo[2], ihi[2]);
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
    // Smooth union with the feature bodies (improvements.md #4), see the field below. 0.25 left a
    // fillet smaller than the sampling step (0.5 mm at detail 2), still jagged; 0.5 is resolved
    // (test_export_quality: seam roughness 0.60 -> 0.17).
    constexpr double kBlend = 0.5;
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
            // Smooth union with the feature bodies: a hard max creases where a generated member meets a
            // boss, at an angle to the sampling grid, and the isosurface renders that crease as a
            // zigzag seam. The polynomial smooth max blends where the two fields differ by less than
            // kBlend (a small fillet); elsewhere it is the plain max, and at density 0.5 away from
            // features it changes nothing. Holes, clear zones and keep-outs (allow) stay sharp.
            const double hb = std::clamp(0.5 + 0.5 * (d - solidRamp) / kBlend, 0.0, 1.0);
            const double un = solidRamp + (d - solidRamp) * hb + kBlend * hb * (1 - hb);
            field[e] = float(std::min(std::min(un, 1.0), allow));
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
            const bool onFeature = std::abs(smin) < 0.5 * hf && d < iso - kBlend; // the fillet band is smoothed
            const bool onVoid = std::abs(std::min(vmin, -envOut)) < 0.5 * hf && (d >= iso || smin < 0.5 * hf);
            if (onFeature || onVoid) pinned[v] = 1;
        }
        // Passes are counted at voxel scale: on a mesh `up` times finer each pass smooths 1/up of
        // the length, and a diffusion length grows like sqrt(passes), so apply up^2 times as many.
        taubinSmooth(m, smoothIters * up * up, 0.5, -0.53, &pinned);
        // Terraces (improvements.md #4): a shallow surface of a voxel design is a staircase (a 5 degree
        // slope steps one voxel every ~11 voxels; the filter leaves a ripple of ~0.2 voxel). Taubin
        // smoothing keeps such long waves by design (its pass band), so they show as contour lines.
        // Constrained smoothing removes them (as in constrained surface nets): plain Laplacian passes
        // where the surface is flat, and no vertex moves more than half a voxel from where these passes
        // started: the resolution of the voxel design itself (the ripple's peaks reach ~0.4 voxel; 0.3
        // left the plate's normals at 3.8 degrees). "Flat" needs both:
        //  - the vertex normal within 5 degrees of its neighbours' (none beyond 10), and
        //  - the density field's isosurface curvature kappa = div(grad rho / |grad rho|), computed on
        //    the voxel grid and averaged (signed) over +-2 voxels, below 0.2 per voxel (none above
        //    0.3). A terrace step's convex edge and concave foot cancel in the average; a member of
        //    radius r keeps kappa = 1 / r, so members thinner than ~3.3 voxels in radius are left alone.
        // The normal test alone let a 6 mm rod shrink 8 % (test_generate part 4); the curvature test
        // alone, or with a tighter limit (0.1 / 0.2), drifted the plate +2.0-2.7 % in volume where
        // partly weighted vertices border fully smoothed ones. test_export_quality: plate normals
        // 10.1 -> 1.5 degrees RMS, volume +0.3 % (with the seam fillet).
        {
            const size_t nv = m.verts.size();
            std::vector<std::vector<uint32_t>> nb(nv);
            for (const auto& t : m.tris)
                for (int a2 = 0; a2 < 3; ++a2) { nb[t[a2]].push_back(t[(a2 + 1) % 3]); nb[t[a2]].push_back(t[(a2 + 2) % 3]); }
            for (auto& l : nb) { std::sort(l.begin(), l.end()); l.erase(std::unique(l.begin(), l.end()), l.end()); }
            // kappa per voxel from central differences on the voxel grid (the trilinear interpolant
            // has slope kinks at every voxel plane, so differences of it are noise), then interpolated.
            const size_t ng = g.numElems();
            std::vector<std::array<float, 3>> un(ng);
            std::vector<float> gw(ng); // |grad rho|: how much a voxel belongs to a surface
            parallelFor(ng, parallelThreads(ng), [&](size_t b0, size_t e1, int) {
                for (size_t q = b0; q < e1; ++q) {
                    const int i = int(q % g.nx), j = int((q / g.nx) % g.ny), k = int(q / (size_t(g.nx) * g.ny));
                    const double gr[3] = {rho(i + 1, j, k) - rho(i - 1, j, k), rho(i, j + 1, k) - rho(i, j - 1, k), rho(i, j, k + 1) - rho(i, j, k - 1)};
                    const double l = std::sqrt(gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]);
                    for (int a2 = 0; a2 < 3; ++a2) un[q][a2] = l > 1e-9 ? float(gr[a2] / l) : 0.0f;
                    gw[q] = float(0.5 * l);
                }
            });
            std::vector<float> kap(ng);
            auto unAt = [&](int i, int j, int k, int a2) {
                i = std::clamp(i, ilo[0], ihi[0]); j = std::clamp(j, ilo[1], ihi[1]); k = std::clamp(k, ilo[2], ihi[2]);
                return double(un[g.elem(i, j, k)][a2]);
            };
            parallelFor(ng, parallelThreads(ng), [&](size_t b0, size_t e1, int) {
                for (size_t q = b0; q < e1; ++q) {
                    const int i = int(q % g.nx), j = int((q / g.nx) % g.ny), k = int(q / (size_t(g.nx) * g.ny));
                    const double div = 0.5 * (unAt(i + 1, j, k, 0) - unAt(i - 1, j, k, 0) + unAt(i, j + 1, k, 1) - unAt(i, j - 1, k, 1) +
                                              unAt(i, j, k + 1, 2) - unAt(i, j, k - 1, 2));
                    kap[q] = float(div * gw[q]); // signed, per voxel, weighted
                }
            });
            // Average the signed curvature over +-2 voxels (weighted by |grad rho|): a terrace step's
            // convex edge and concave foot lie about a voxel apart and cancel, a member's curvature
            // (one sign all round) stays.
            {
                std::vector<float> num = kap, den = gw, tmpv(ng);
                auto box = [&](std::vector<float>& f) {
                    for (int ax = 0; ax < 3; ++ax) {
                        const int n = ax == 0 ? g.nx : ax == 1 ? g.ny : g.nz;
                        parallelFor(ng, parallelThreads(ng), [&](size_t b0, size_t e1, int) {
                            for (size_t q = b0; q < e1; ++q) {
                                int c[3] = {int(q % g.nx), int((q / g.nx) % g.ny), int(q / (size_t(g.nx) * g.ny))};
                                const int c0 = c[ax];
                                double sum = 0;
                                for (int d = -2; d <= 2; ++d) {
                                    c[ax] = c0 + d;
                                    if (c[ax] < 0 || c[ax] >= n) continue;
                                    sum += f[g.elem(c[0], c[1], c[2])];
                                }
                                tmpv[q] = float(sum);
                            }
                        });
                        f.swap(tmpv);
                    }
                };
                box(num);
                box(den);
                for (size_t q = 0; q < ng; ++q) kap[q] = den[q] > 1e-6f ? std::abs(num[q] / den[q]) : 0.0f;
            }
            auto kappaAt = [&](const double pp[3]) {
                const double x = (pp[0] - g.origin[0]) / g.h - 0.5, y = (pp[1] - g.origin[1]) / g.h - 0.5, z = (pp[2] - g.origin[2]) / g.h - 0.5;
                const int x0 = int(std::floor(x)), y0 = int(std::floor(y)), z0 = int(std::floor(z));
                const double tx = x - x0, ty = y - y0, tz = z - z0;
                double d = 0;
                for (int q = 0; q < 8; ++q) {
                    const double w = ((q & 1) ? tx : 1 - tx) * (((q >> 1) & 1) ? ty : 1 - ty) * ((q >> 2) ? tz : 1 - tz);
                    if (w <= 0) continue;
                    const int i = std::clamp(x0 + (q & 1), ilo[0], ihi[0]), j = std::clamp(y0 + ((q >> 1) & 1), ilo[1], ihi[1]),
                              k = std::clamp(z0 + (q >> 2), ilo[2], ihi[2]);
                    d += w * kap[g.elem(i, j, k)];
                }
                return d;
            };
            std::vector<std::array<double, 3>> vn(nv, {0.0, 0.0, 0.0});
            for (const auto& t : m.tris) {
                const auto &A = m.verts[t[0]], &B = m.verts[t[1]], &C = m.verts[t[2]];
                const double u[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]}, w[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
                const double f[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
                for (int k = 0; k < 3; ++k) for (int a2 = 0; a2 < 3; ++a2) vn[t[k]][a2] += f[a2];
            }
            for (auto& v : vn) {
                const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (l > 0) for (double& c : v) c /= l;
            }
            const double cosFull = std::cos(5.0 * kPi / 180), cosNone = std::cos(10.0 * kPi / 180);
            const double kFull = 0.2, kNone = 0.3; // per voxel
            std::vector<float> wgt(nv, 0.0f);
            parallelFor(nv, parallelThreads(nv), [&](size_t b0, size_t e1, int) {
                for (size_t v = b0; v < e1; ++v) {
                    if (pinned[v] || nb[v].empty()) continue;
                    double cmin = 1;
                    for (uint32_t q : nb[v]) cmin = std::min(cmin, vn[v][0] * vn[q][0] + vn[v][1] * vn[q][1] + vn[v][2] * vn[q][2]);
                    const double wn = std::clamp((cmin - cosNone) / (cosFull - cosNone), 0.0, 1.0);
                    const double pp[3] = {m.verts[v][0], m.verts[v][1], m.verts[v][2]};
                    const double wk = std::clamp((kNone - kappaAt(pp)) / (kNone - kFull), 0.0, 1.0);
                    wgt[v] = float(std::min(wn, wk));
                }
            });
            std::vector<uint32_t> act;
            for (size_t v = 0; v < nv; ++v) if (wgt[v] > 0) act.push_back(uint32_t(v));
            std::vector<std::array<double, 3>> v0(act.size()), nxt(act.size());
            for (size_t q = 0; q < act.size(); ++q) v0[q] = m.verts[act[q]];
            const double maxMove = 0.5 * g.h;
            // A wave `up` times more edges long on the finer mesh needs up^2 times the passes.
            const int passes = 100 * up * up;
            for (int it = 0; it < passes; ++it) {
                parallelFor(act.size(), parallelThreads(act.size()), [&](size_t b0, size_t e1, int) {
                    for (size_t q = b0; q < e1; ++q) {
                        const uint32_t v = act[q];
                        double c[3] = {0, 0, 0};
                        for (uint32_t o : nb[v]) for (int a2 = 0; a2 < 3; ++a2) c[a2] += m.verts[o][a2];
                        const double k = 0.5 * wgt[v], inv = 1.0 / double(nb[v].size());
                        double d[3];
                        for (int a2 = 0; a2 < 3; ++a2) d[a2] = m.verts[v][a2] + k * (c[a2] * inv - m.verts[v][a2]) - v0[q][a2];
                        const double l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                        const double sc = l > maxMove ? maxMove / l : 1.0;
                        for (int a2 = 0; a2 < 3; ++a2) nxt[q][a2] = v0[q][a2] + sc * d[a2];
                    }
                });
                for (size_t q = 0; q < act.size(); ++q) m.verts[act[q]] = nxt[q];
            }
        }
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
    // Sub-voxel slivers not attached to the part (thin near-threshold density meeting an exact
    // feature surface): drop them (THEORY 17.15).
    {
        SurfaceReport r;
        r.piecesDropped = dropSmallPieces(m, g.h * g.h * g.h, &r.volumeDropped, &r.extraPieces);
        if (report) *report = r;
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
        if (f.kind == FeatureKind::Hook) {
            if (!(f.bossDia > f.holeDia))
                out.push_back(issue(Issue::Error, fmt("'%s': the outside diameter must be larger than the inside", f.name.c_str()),
                                    fmt("Inside %.3g mm, outside %.3g mm: there is no material around the bar.", f.holeDia, f.bossDia),
                                    {"Make the outside diameter the bar plus 2 x (3-5 mm of wall)."}, 1));
            if (!(f.arcDeg > 0 && f.arcDeg < 360))
                out.push_back(issue(Issue::Error, fmt("'%s': the arc must wrap between 0 and 360 degrees", f.name.c_str()),
                                    "A hook needs an opening to go on and off the bar; 360 degrees would be a closed ring (use a tube for that).",
                                    {"E.g. 200 degrees for a hook over a bar, 90 for a saddle that leans against one."}, 1));
        }
        if (f.kind == FeatureKind::Tube || f.kind == FeatureKind::Hook) {
            const double d[3] = {f.end[0] - f.pos[0], f.end[1] - f.pos[1], f.end[2] - f.pos[2]};
            if (std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= 0)
                out.push_back(issue(Issue::Error, fmt("'%s': start and end are the same point", f.name.c_str()), "", {"Enter different start and end points."}, 1));
        }
        const double minDim = holes ? std::min(f.bossDia - f.holeDia, f.height)
                            : f.kind == FeatureKind::Hook ? 0.5 * (f.bossDia - f.holeDia)
                            : std::min({f.height, f.kind == FeatureKind::Tube ? f.bossDia : f.sizeA, f.kind == FeatureKind::Tube ? f.bossDia : f.sizeB});
        if (minDim > 0 && minDim < 2 * effectiveVoxelSize(s))
            out.push_back(issue(Issue::Warning, fmt("'%s' is only %.1f voxels thick", f.name.c_str(), minDim / effectiveVoxelSize(s)),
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
            // A plate (pad, block) with a screw or a shaft through it is normal design: a tip, not a
            // warning. Cutting a boss or a tube is usually a mistake.
            const bool plate = f.kind == FeatureKind::Pad || f.kind == FeatureKind::Block;
            for (size_t r = 0; r < s.keepOuts.size(); ++r)
                if (inKo[r]) {
                    if (plate)
                        out.push_back(issue(Issue::Tip, fmt("Keep-out '%s' makes an opening in '%s'", s.keepOuts[r].name.c_str(), f.name.c_str()),
                                            "Keep-outs win over features, so the plate gets an opening there (e.g. for a motor's shaft).",
                                            {"Nothing to do if that is intended; otherwise move or shrink the keep-out."}, 2));
                    else
                        out.push_back(issue(Issue::Warning, fmt("Keep-out '%s' cuts into '%s'", s.keepOuts[r].name.c_str(), f.name.c_str()),
                                            "Keep-outs win over features: the part of the feature inside the keep-out is left out.",
                                            {"Move or shrink the keep-out, or move the feature."}, 2));
                }
            for (size_t r = 0; r < s.features.size(); ++r)
                if (cut[r]) {
                    if (plate)
                        out.push_back(issue(Issue::Tip, fmt("'%s' drills through '%s'", s.features[r].name.c_str(), f.name.c_str()),
                                            "The hole's bolt path (or the space in front of a pad) is kept empty, so the "
                                            "plate gets a hole there, as for a screw through its mounting plate.",
                                            {"Nothing to do if that is intended; otherwise move one feature, clear only the bolt's own length "
                                             "(head side) on '" + s.features[r].name + "', or untick 'keep clear'."}, 1));
                    else
                        out.push_back(issue(Issue::Warning, fmt("The clear zone of '%s' cuts through '%s'", s.features[r].name.c_str(), f.name.c_str()),
                                            "A hole's bolt path (or the space in front of a pad) is kept empty, so it cuts "
                                            "through this feature.",
                                            {"Move one of the features so the bolt path misses the other, clear only the bolt's own length (head "
                                             "side) on '" + s.features[r].name + "', or untick 'keep clear'."}, 1));
                }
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
        if (nSup == 0) {
            double grams = 0;
            for (const FeatureMass& m : s.masses)
                if (m.feature >= 0 && m.feature < int(s.features.size()) && m.grams > 0) grams += m.grams;
            // Without masses, only loads that already balance each other can be carried (a squeeze).
            double F[3] = {0, 0, 0}, M[3] = {0, 0, 0}, absF = 0, size = 0;
            for (const FeatureLoad& l : s.loads) {
                if (l.loadCase != int(c) || l.feature < 0 || l.feature >= int(s.features.size())) continue;
                const double* p = s.features[l.feature].pos;
                size = std::max(size, std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]));
                if (l.kind == FeatureLoad::Force) {
                    const double m[3] = {p[1] * l.force[2] - p[2] * l.force[1], p[2] * l.force[0] - p[0] * l.force[2], p[0] * l.force[1] - p[1] * l.force[0]};
                    for (int a = 0; a < 3; ++a) { F[a] += l.force[a]; M[a] += m[a]; }
                    absF += std::sqrt(l.force[0] * l.force[0] + l.force[1] * l.force[1] + l.force[2] * l.force[2]);
                } else if (l.kind == FeatureLoad::Torque) {
                    for (int a = 0; a < 3; ++a) M[a] += l.torque[a];
                    absF += std::sqrt(l.torque[0] * l.torque[0] + l.torque[1] * l.torque[1] + l.torque[2] * l.torque[2]) / std::max(size, 1.0);
                }
            }
            const double fN = std::sqrt(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]), mN = std::sqrt(M[0] * M[0] + M[1] * M[1] + M[2] * M[2]);
            const bool balanced = fN <= 1e-6 * absF && mN <= 1e-6 * absF * std::max(size, 1.0);
            const std::string ref = s.features[referenceFeatureOf(s)].name;
            if (grams > 0)
                out.push_back(issue(Issue::Tip, name + " has no supports: it is treated as a free body",
                                    fmt("Like a frame in flight, the part is held by nothing: its loads are balanced by the inertia of its masses "
                                        "(%.4g g), and deflections are measured relative to '%s'. The part's own weight is not included.", grams, ref.c_str()),
                                    {"If the part is bolted or clamped in this load case, mark that feature as a fixed support instead." + multi}, 3, int(c)));
            else if (!balanced || absF == 0)
                out.push_back(issue(Issue::Error, "Nothing holds the part in " + name,
                                    "Without supports, the loads must be balanced by something: either the part is bolted or clamped somewhere, "
                                    "or it carries masses (motors, battery) whose inertia balances the loads, like a frame in flight.",
                                    {"Select a feature in step 1 and, under 'In load case ...', tick 'Fixed support'." + multi,
                                     "Or, for a part that flies or floats free, attach its masses under 'Masses carried here'."}, 3, int(c)));
            else
                out.push_back(issue(Issue::Tip, name + " has no supports: its loads balance each other",
                                    fmt("The loads cancel out, so the part is analysed as a free body; deflections are measured relative to '%s'.", ref.c_str()),
                                    {}, 3, int(c)));
        } else if (axes != 7) {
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
    int nDefl = 0;
    for (const DeflectionLimit& dl : s.deflectionLimits) {
        if (dl.feature < 0 || dl.feature >= int(s.features.size()) || dl.loadCase < 0 || dl.loadCase >= int(s.caseNames.size())) continue;
        if (!s.caseEnabled[dl.loadCase]) continue;
        ++nDefl;
        const std::string fn = s.features[dl.feature].name, cn = s.caseNames[dl.loadCase];
        if (!(dl.limit > 0))
            out.push_back(issue(Issue::Error, fmt("The deflection limit of '%s' must be positive", fn.c_str()), "", {"Enter a limit in mm, or untick it."}, 1, dl.loadCase));
        bool fixedFeature = false, free = caseIsFree(s, size_t(dl.loadCase));
        for (const FeatureLoad& l : s.loads)
            if (l.loadCase == dl.loadCase && l.feature == dl.feature && l.kind == FeatureLoad::Support && l.fix[0] && l.fix[1] && l.fix[2]) fixedFeature = true;
        if (fixedFeature || (free && referenceFeatureOf(s) == dl.feature))
            out.push_back(issue(Issue::Warning, fmt("The deflection limit on '%s' in '%s' has no effect", fn.c_str(), cn.c_str()),
                                free ? "Deflections in a free load case are measured relative to this feature, so it never moves."
                                     : "The feature is fixed, so it does not move.",
                                {free ? "Put the limit on another feature, or choose another reference under 'Free bodies' in step 3."
                                      : "Put the limit on the feature whose movement matters (e.g. where the load acts)."}, 1, dl.loadCase));
    }
    if (o.safetyFactor > 0 && !(s.material.yield > 0))
        out.push_back(issue(Issue::Error, "A required safety factor needs the material's yield strength", "",
                            {"Pick a material with a yield strength, or enter one in step 5."}, 5));
    const bool stressLimited = o.stressConstraint || (o.safetyFactor > 0 && s.material.yield > 0);
    if (o.formulation == Formulation::MinVolume && !stressLimited && !(o.complianceLimit > 0) && nDefl == 0)
        out.push_back(issue(Issue::Error, "'Lightest part within limits' needs a limit", "",
                            {"Tick 'stress constraint' and enter a limit in step 5, and/or give a feature a deflection limit in step 1."}, 5));
    else if (o.formulation == Formulation::MinVolume && !stressLimited && !(o.complianceLimit > 0)) {
        // With deflection limits only, nothing stops the optimizer from cutting off a loaded feature
        // whose movement is not limited: the load then pushes on empty space (found in phase 4: a
        // free part with a limit on one motor lost the other arm and diverged).
        for (size_t c = 0; c < s.caseNames.size(); ++c) {
            if (!s.caseEnabled[c]) continue;
            const bool free = caseIsFree(s, c);
            const int ref = free ? referenceFeatureOf(s) : -1;
            for (size_t q = 0; q < s.features.size(); ++q) {
                if (int(q) == ref) continue;
                bool loaded = false, limited = false, fixed = false;
                for (const FeatureLoad& l : s.loads) {
                    if (l.loadCase != int(c) || l.feature != int(q)) continue;
                    if (l.kind == FeatureLoad::Support) fixed = fixed || (l.fix[0] && l.fix[1] && l.fix[2]);
                    else if ((l.kind == FeatureLoad::Force && (l.force[0] != 0 || l.force[1] != 0 || l.force[2] != 0)) ||
                             (l.kind == FeatureLoad::Torque && (l.torque[0] != 0 || l.torque[1] != 0 || l.torque[2] != 0)))
                        loaded = true;
                }
                for (const FeatureMass& m : s.masses) {
                    if (m.feature != int(q) || !(m.grams > 0)) continue;
                    const auto F = massForce(s, m, c);
                    loaded = loaded || F[0] != 0 || F[1] != 0 || F[2] != 0 || free; // free: the inertia loads every mass
                }
                for (const DeflectionLimit& dl : s.deflectionLimits) limited = limited || (dl.loadCase == int(c) && dl.feature == int(q));
                if (loaded && !fixed && !limited)
                    out.push_back(issue(Issue::Error, fmt("'%s' is loaded in '%s' but nothing limits it", s.features[q].name.c_str(), s.caseNames[c].c_str()),
                                        "'Lightest part within limits' with deflection limits only removes every bit of material that no limit "
                                        "needs, including whatever carries an unlimited load: the optimizer would cut the feature off.",
                                        {"Give this feature a deflection limit in this load case (step 1),",
                                         "or tick 'stress constraint' (step 5), which keeps every load carried."}, 1, int(c)));
            }
        }
    }
    // Features thinner than the minimum member thickness: reported, left as placed.
    if (o.minThickness > 0)
        for (const Feature& f : s.features) {
            double wall = 1e300;
            const char* what = "";
            if (f.kind == FeatureKind::HoleMount || f.kind == FeatureKind::BoltPattern) { wall = 0.5 * (f.bossDia - f.holeDia); what = "boss wall"; }
            else if (f.kind == FeatureKind::Tube) { wall = f.holeDia > 0 ? 0.5 * (f.bossDia - f.holeDia) : f.bossDia; what = f.holeDia > 0 ? "tube wall" : "rod"; }
            else if (f.kind == FeatureKind::Hook) { wall = 0.5 * (f.bossDia - f.holeDia); what = "hook wall"; }
            else { wall = std::min({f.height, f.sizeA, f.sizeB}); what = f.kind == FeatureKind::Pad ? "pad" : "block"; }
            if (wall < o.minThickness - 1e-9)
                out.push_back(issue(Issue::Warning, fmt("'%s' is thinner than the minimum member thickness", f.name.c_str()),
                                    fmt("Its %s is %.3g mm, the minimum %.3g mm. Features are kept exactly as placed.", what, wall, o.minThickness),
                                    {f.kind == FeatureKind::HoleMount || f.kind == FeatureKind::BoltPattern
                                         ? fmt("Make the boss diameter at least %.3g mm (hole + 2 x %.3g mm).", f.holeDia + 2 * o.minThickness, o.minThickness)
                                         : std::string("Make the feature thicker, or lower the minimum member thickness.")}, 1));
        }
    if (o.minThickness > 0 && o.robust)
        out.push_back(issue(Issue::Tip, "The minimum member thickness replaces the erosion-robust option", "Only the thickness rule is used.", {}, 5));

    // Manufacturing rules.
    {
        double lo[3], hi[3];
        envelopeBox(s, lo, hi);
        const char* axn[3] = {"X", "Y", "Z"};
        if (o.robust && o.rmin < 2 * s.voxelSize)
            out.push_back(issue(Issue::Warning, fmt("The filter radius (%.3g mm) is under two voxels", o.rmin),
                                "With the erosion-robust design, eroded and dilated designs differ by less than a voxel there; the option then does little.",
                                {fmt("Use a voxel size of %.3g mm or less (step 4), or a larger filter radius.", o.rmin / 2)}, 5));
        if (o.overhangDir >= 0) {
            const int ax = o.overhangDir / 2;
            if (s.rules.flat && s.rules.flatAxis == ax)
                out.push_back(issue(Issue::Tip, "A flat plate printed flat has no overhangs",
                                    "The plate's outline is the same in every layer, so the overhang rule changes nothing.", {}, 5));
            if (s.rules.mirror[ax])
                out.push_back(issue(Issue::Warning, fmt("Mirror symmetry across the %s plane conflicts with printing along %s", axn[ax], axn[ax]),
                                    "A part that is symmetric top-to-bottom has the same overhangs facing down as up; support-free in "
                                    "one direction forces it in both.",
                                    {"Untick one of the two, or print along another axis."}, 2));
            if (s.rules.fold > 1 && s.rules.foldAxis != ax)
                out.push_back(issue(Issue::Warning, "Rotational symmetry about an axis other than the build direction conflicts with the overhang rule",
                                    "Rotating the part turns a supported side into an overhang.", {"Rotate about the build direction, or untick one rule."}, 2));
            if (o.minThickness > 0)
                out.push_back(issue(Issue::Tip, "Support-free printing and the minimum thickness are met only approximately together",
                                    "Both rules hold the volume budget, but some members end slightly thinner than the minimum, mostly just above "
                                    "the build plate (wall bracket test, 3 mm: 3.5 % of the surface under 2.5 mm, against 0.1 % without "
                                    "the overhang rule). Each iteration also takes about 1.6 times as long as with the overhang rule alone.",
                                    {"Read the wall-thickness report of the final part; raise the minimum a little if it matters."}, 5));
        }
    }
    if (s.massBudget > 0 && o.formulation == Formulation::MinCompliance && !(s.material.density > 0))
        out.push_back(issue(Issue::Error, "A mass budget needs the material's density", "", {"Pick a material from the list, or give the budget as a volume fraction."}, 5));
    if (nDefl + (stressLimited ? int(s.caseNames.size()) : 0) + (o.formulation == Formulation::MinCompliance ? 1 : 0) > 16)
        out.push_back(issue(Issue::Error, "Too many limits", "The optimizer handles at most 16 constraints (volume, stress per load case, deflection limits).",
                            {"Remove some deflection limits or load cases."}, 5));
    if (o.stressConstraint && s.material.yield > 0 && o.stressLimit > s.material.yield)
        out.push_back(issue(Issue::Warning, "The stress limit is above the yield strength", "",
                            {fmt("Use a limit below %.3g MPa, e.g. %.3g MPa for a safety factor of 2.", s.material.yield, s.material.yield / 2)}, 5));
    return out;
}

// The features' share against the volume budget (stiffness goal). Needs only the voxel model, so the
// CLI and the app also call it right before a run, whether or not the background check has finished
// (improvements.md #13: a run started first and the optimizer stopped with "the keep-solid regions
// alone exceed the volume fraction limit").
std::vector<Issue> checkFeaturesShare(const GenerateSetup& s, const GenerateModel& m) {
    std::vector<Issue> out;
    double partVoxels = 0;
    for (size_t e = 0; e < m.problem.cls.size(); ++e) if (m.problem.cls[e] != Outside) partVoxels += m.problem.fillAt(e);
    if (s.settings.formulation == Formulation::MinCompliance && !m.problem.cls.empty()) {
        const double frac = featuresShare(m.problem); // fill-weighted, as the optimizer counts it (#13)
        double vf = s.settings.volfrac;
        try { vf = effectiveSettings(s, m).volfrac; } catch (const std::exception&) {}
        if (frac >= vf) {
            if (s.massBudget > 0 && s.material.density > 0)
                out.push_back(issue(Issue::Error, fmt("The features alone weigh more than the %.4g g budget", s.massBudget),
                                    fmt("The features (always full) weigh %.4g g of %s.", frac * partVoxels * std::pow(m.problem.grid.h, 3) * s.material.density / 1000.0,
                                        s.material.name.c_str()),
                                    {"Raise the mass budget in step 5, or make the features smaller."}, 5));
            else
                out.push_back(issue(Issue::Error, fmt("The features already use %.1f %% of the envelope, more than the %.1f %% volume fraction", 100 * frac, 100 * vf),
                                    "The volume fraction is the material budget for the whole envelope, and features are always full.",
                                    {fmt("Raise the volume fraction in step 5 to at least %.2f.", std::ceil(100 * frac + 2) / 100), "Or enlarge the envelope margins in step 2."}, 5));
        } else if (frac > 0.8 * vf) {
            out.push_back(issue(Issue::Warning, fmt("The features already use %.1f %% of the %.1f %% volume fraction", 100 * frac, 100 * vf),
                                "Little material is left to connect the features, and on the coarse first stage the features take a larger share, "
                                "so that stage is skipped (the run takes longer).",
                                {fmt("Raise the volume fraction in step 5 to %.2f or more.", std::ceil(100 * frac / 0.8) / 100)}, 5));
        }
    }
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
        else if (msg.find("free body:") != std::string::npos) {
            std::string detail = msg.substr(msg.find("free body:") + 11);
            out.push_back(issue(Issue::Error, "A load case without supports cannot be balanced", detail,
                                {"Attach masses away from that line in step 1, or mark a fixed support in the load case."}, 3));
        }
        else {
            Issue i = explainError(msg);
            out.push_back(i);
        }
        return out;
    }
    for (const std::string& w : m.warnings) out.push_back(issue(Issue::Warning, "A feature's surface is below the voxel resolution", w, {"Lower the voxel size in step 4."}, 4));
    // Shape rules: do the features follow them?
    if (s.rules.any()) {
        const ShapeRules& r = s.rules;
        const Grid& g = m.problem.grid;
        const auto& cls = m.problem.cls;
        double C[3];
        symmetryCentre(s, C);
        auto voxelAt = [&](const double x[3]) -> long long {
            long long id[3];
            const int n[3] = {g.nx, g.ny, g.nz};
            for (int a = 0; a < 3; ++a) {
                id[a] = std::llround((x[a] - g.origin[a]) / g.h - 0.5);
                if (id[a] < 0 || id[a] >= n[a]) return -1;
            }
            return (long long)g.elem(int(id[0]), int(id[1]), int(id[2]));
        };
        // Share of the features' voxels whose image under a rule is not a feature voxel.
        auto mismatch = [&](auto&& image) {
            size_t n = 0, bad = 0;
            for (int k = 0; k < g.nz; ++k) for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
                const size_t e = g.elem(i, j, k);
                if (cls[e] != Solid) continue;
                ++n;
                double x[3] = {g.origin[0] + (i + 0.5) * g.h, g.origin[1] + (j + 0.5) * g.h, g.origin[2] + (k + 0.5) * g.h}, y[3];
                image(x, y);
                const long long f = voxelAt(y);
                if (f < 0 || cls[size_t(f)] != Solid) ++bad;
            }
            return n ? double(bad) / double(n) : 0.0;
        };
        const char* axn[3] = {"X", "Y", "Z"};
        for (int a = 0; a < 3; ++a) {
            if (!r.mirror[a]) continue;
            const double mm = mismatch([&](const double x[3], double y[3]) { for (int b = 0; b < 3; ++b) y[b] = x[b]; y[a] = 2 * C[a] - x[a]; });
            if (mm > 0.02)
                out.push_back(issue(Issue::Warning, fmt("The features are not mirror-symmetric across the %s plane", axn[a]),
                                    fmt("%.0f %% of the features' volume has no mirror image (plane at %s = %.4g mm). The generated material will be "
                                        "symmetric; the features stay where they are.", 100 * mm, axn[a], C[a]),
                                    {"Place the features symmetrically (or set the centre of symmetry), or untick the rule in step 2."}, 2));
        }
        if (r.fold > 1) {
            const int ax = std::clamp(r.foldAxis, 0, 2), u = (ax + 1) % 3, v = (ax + 2) % 3;
            const double th = 2 * kPi / r.fold, cs = std::cos(th), sn = std::sin(th);
            const double mm = mismatch([&](const double x[3], double y[3]) {
                for (int b = 0; b < 3; ++b) y[b] = x[b];
                const double du = x[u] - C[u], dv = x[v] - C[v];
                y[u] = C[u] + cs * du - sn * dv; y[v] = C[v] + sn * du + cs * dv;
            });
            if (mm > 0.02)
                out.push_back(issue(Issue::Warning, fmt("The features do not repeat %d times around the %s axis", r.fold, axn[ax]),
                                    fmt("%.0f %% of the features' volume has no rotated copy. The generated material will follow the rule; "
                                        "the features stay where they are.", 100 * mm),
                                    {"Place the features symmetrically about the centre, or change the rule in step 2."}, 2));
            double lo[3], hi[3];
            envelopeBox(s, lo, hi);
            if (r.fold % 2 == 0 && r.fold != 2 && std::abs((hi[u] - lo[u]) - (hi[v] - lo[v])) > 0.5 * g.h)
                out.push_back(issue(Issue::Warning, fmt("The envelope is not square across the %s axis", axn[ax]),
                                    fmt("%d-fold symmetry turns the envelope onto itself only if it is square (%.4g x %.4g mm); voxels without a "
                                        "rotated partner are left out of the rule.", r.fold, hi[u] - lo[u], hi[v] - lo[v]),
                                    {"Make the margins match so the envelope is square."}, 2));
            if (r.fold != 2 && r.fold != 4)
                out.push_back(issue(Issue::Tip, fmt("%d-fold symmetry is approximate on a voxel grid", r.fold),
                                    "Only 2- and 4-fold rotations map voxels exactly onto voxels; other angles use the nearest voxel.", {}, 2));
        }
    }
    for (size_t c = 0; c < m.freeBody.size(); ++c) {
        const FreeBodyCase& fb = m.freeBody[c];
        if (!fb.free || !s.caseEnabled[c]) continue;
        const double a = std::sqrt(fb.accel[0] * fb.accel[0] + fb.accel[1] * fb.accel[1] + fb.accel[2] * fb.accel[2]);
        out.push_back(issue(Issue::Tip, fmt("In '%s' the part flies free (accelerates at %.3g g)", s.caseNames[c].c_str(), a), describeFreeBody(s, m, c),
                            {"Choose the feature deflections are measured against under 'Free bodies' in step 3."}, 3, int(c)));
    }
    size_t design = 0, solid = 0;
    for (uint8_t c : m.problem.cls) { design += c == Design; solid += c == Solid; }
    if (design == 0)
        out.push_back(issue(Issue::Error, "There is no room to generate material", "The envelope is filled by features, holes and keep-outs.",
                            {"Increase the margins in step 2, or remove keep-outs."}, 2));
    for (const Issue& i : checkFeaturesShare(s, m)) out.push_back(i);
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
    case FeatureKind::Hook: return "hook";
    }
    return "hole_mount";
}
} // namespace

void saveGenerate(const std::string& path, const GenerateSetup& s) {
    json j;
    j["format"] = "topopt-generate-1";
    j["voxel_size_mm"] = s.voxelSize;
    j["margin_mm"] = {s.margin[0], s.margin[1], s.margin[2], s.margin[3], s.margin[4], s.margin[5]};
    j["material"] = {{"name", s.material.name}, {"E_MPa", s.material.E}, {"nu", s.material.nu}, {"yield_MPa", s.material.yield}, {"density_g_cm3", s.material.density},
                     {"yield_across_layers_MPa", s.material.yieldZ}, {"interlayer_shear_MPa", s.material.shearZ},
                     {"print_wall_mm", s.material.printWall}, {"print_infill", s.material.printInfill}};
    j["export_upsample"] = s.exportUpsample;
    j["smooth_iters"] = s.smoothIters;
    for (const Feature& f : s.features)
        j["features"].push_back({{"name", f.name}, {"kind", kindKey(f.kind)}, {"pos_mm", v3(f.pos)}, {"axis", v3(f.axis)}, {"angle_deg", f.angleDeg},
                                 {"hole_mm", f.holeDia}, {"boss_mm", f.bossDia}, {"height_mm", f.height}, {"circular", f.circular}, {"count", f.count},
                                 {"spacing_a_mm", f.spacingA}, {"spacing_b_mm", f.spacingB}, {"circle_mm", f.circleDia}, {"size_a_mm", f.sizeA},
                                 {"size_b_mm", f.sizeB}, {"end_mm", v3(f.end)}, {"keep_clear", f.keepClear},
                                 {"head_side", f.headSide}, {"head_dia_mm", f.headDia}, {"head_clear_mm", f.headClear}, {"shank_clear_mm", f.shankClear},
                                 {"arc_deg", f.arcDeg}, {"contact_dir", v3(f.contactDir)}, {"contact_deg", f.contactDeg}});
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
    j["reference_feature"] = s.referenceFeature;
    j["mass_budget_g"] = s.massBudget;
    j["volume_fraction_of"] = s.volfracOfFreeSpace ? "free_space" : "envelope";
    {
        const ShapeRules& r = s.rules;
        j["shape_rules"] = {{"mirror", {r.mirror[0], r.mirror[1], r.mirror[2]}}, {"fold", r.fold}, {"fold_axis", r.foldAxis}, {"flat", r.flat},
                            {"flat_axis", r.flatAxis}, {"auto_centre", r.autoCentre}, {"centre_mm", v3(r.centre)}};
    }
    for (const DeflectionLimit& d : s.deflectionLimits)
        j["deflection_limits"].push_back({{"feature", d.feature}, {"load_case", d.loadCase}, {"limit_mm", d.limit}, {"any_direction", d.anyDirection},
                                          {"direction", v3(d.dir)}});
    for (const FeatureMass& m : s.masses)
        j["masses"].push_back({{"name", m.name}, {"feature", m.feature}, {"mass_g", m.grams}, {"offset_mm", v3(m.offset)}});
    const OptSettings& o = s.settings;
    j["settings"] = {{"volfrac", o.volfrac}, {"rmin_mm", o.rmin}, {"max_iter", o.maxIter}, {"stress_constraint", o.stressConstraint},
                     {"stress_limit_MPa", o.stressLimit}, {"safety_factor", o.safetyFactor}, {"formulation", o.formulation == Formulation::MinVolume ? "min_volume" : "min_compliance"},
                     {"compliance_limit_Nmm", o.complianceLimit}, {"overhang_dir", o.overhangDir}, {"robust", o.robust}, {"min_thickness_mm", o.minThickness}, {"coarse_to_fine", o.coarseToFine}};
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
        s.material.yieldZ = m.value("yield_across_layers_MPa", 0.0); s.material.shearZ = m.value("interlayer_shear_MPa", 0.0);
        s.material.printWall = m.value("print_wall_mm", Material{}.printWall); s.material.printInfill = m.value("print_infill", Material{}.printInfill);
    }
    s.exportUpsample = j.value("export_upsample", s.exportUpsample);
    s.smoothIters = j.value("smooth_iters", s.smoothIters);
    if (j.contains("features"))
        for (const json& jf : j["features"]) {
            Feature f;
            f.name = jf.value("name", "Feature");
            const std::string k = jf.value("kind", "hole_mount");
            f.kind = k == "bolt_pattern" ? FeatureKind::BoltPattern : k == "pad" ? FeatureKind::Pad : k == "tube" ? FeatureKind::Tube : k == "block" ? FeatureKind::Block
                   : k == "hook" ? FeatureKind::Hook : FeatureKind::HoleMount;
            r3(jf, "pos_mm", f.pos); r3(jf, "axis", f.axis); r3(jf, "end_mm", f.end);
            f.angleDeg = jf.value("angle_deg", 0.0);
            f.holeDia = jf.value("hole_mm", f.holeDia); f.bossDia = jf.value("boss_mm", f.bossDia); f.height = jf.value("height_mm", f.height);
            f.circular = jf.value("circular", false); f.count = jf.value("count", 4);
            f.spacingA = jf.value("spacing_a_mm", f.spacingA); f.spacingB = jf.value("spacing_b_mm", f.spacingB); f.circleDia = jf.value("circle_mm", f.circleDia);
            f.sizeA = jf.value("size_a_mm", f.sizeA); f.sizeB = jf.value("size_b_mm", f.sizeB);
            f.keepClear = jf.value("keep_clear", true);
            f.headSide = std::clamp(jf.value("head_side", 0), -1, 1);
            f.headDia = jf.value("head_dia_mm", 0.0);
            f.headClear = jf.value("head_clear_mm", 15.0);
            f.shankClear = jf.value("shank_clear_mm", 10.0);
            f.arcDeg = jf.value("arc_deg", 200.0);
            if (jf.contains("contact_dir")) r3(jf, "contact_dir", f.contactDir);
            else for (int a = 0; a < 3; ++a) f.contactDir[a] = f.axis[a];
            f.contactDeg = jf.value("contact_deg", 0.0);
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
    s.referenceFeature = j.value("reference_feature", -1);
    s.massBudget = j.value("mass_budget_g", 0.0);
    {
        const std::string vo = j.value("volume_fraction_of", std::string("envelope")); // older files: the whole envelope
        if (vo != "envelope" && vo != "free_space") throw std::runtime_error("volume_fraction_of must be \"free_space\" or \"envelope\", not \"" + vo + "\"");
        s.volfracOfFreeSpace = vo == "free_space";
    }
    if (j.contains("shape_rules")) {
        const json& jr = j["shape_rules"];
        ShapeRules& r = s.rules;
        if (jr.contains("mirror")) for (int a = 0; a < 3; ++a) r.mirror[a] = jr["mirror"][a];
        r.fold = std::max(1, jr.value("fold", 1));
        r.foldAxis = std::clamp(jr.value("fold_axis", 2), 0, 2);
        r.flat = jr.value("flat", false);
        r.flatAxis = std::clamp(jr.value("flat_axis", 2), 0, 2);
        r.autoCentre = jr.value("auto_centre", true);
        r3(jr, "centre_mm", r.centre);
    }
    if (j.contains("deflection_limits"))
        for (const json& jd : j["deflection_limits"]) {
            DeflectionLimit d;
            d.feature = jd.value("feature", 0);
            d.loadCase = jd.value("load_case", 0);
            d.limit = jd.value("limit_mm", 0.5);
            d.anyDirection = jd.value("any_direction", true);
            r3(jd, "direction", d.dir);
            s.deflectionLimits.push_back(d);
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
        s.settings.safetyFactor = o.value("safety_factor", 0.0);
        s.settings.formulation = o.value("formulation", std::string("min_compliance")) == "min_volume" ? Formulation::MinVolume : Formulation::MinCompliance;
        s.settings.complianceLimit = o.value("compliance_limit_Nmm", 0.0);
        s.settings.overhangDir = o.value("overhang_dir", -1);
        s.settings.robust = o.value("robust", false);
        s.settings.minThickness = o.value("min_thickness_mm", 0.0);
        s.settings.coarseToFine = o.value("coarse_to_fine", true);
    }
    return s;
}

GenerateSetup quadFrameTemplate(const QuadTemplate& t) {
    GenerateSetup s;
    s.material = materialLibrary()[0];
    s.voxelSize = 1.0;
    const int n = std::clamp(t.motors, 3, 8);
    const double R = 0.5 * t.wheelbase;
    s.features.clear();
    for (int q = 0; q < n; ++q) {
        // X layout: the first motor at 45 degrees (front right for 4 motors), then evenly spaced.
        const double a = (n == 4 ? 45.0 : 90.0) + 360.0 * q / n;
        Feature m;
        m.name = fmt("Motor %d", q + 1);
        m.kind = FeatureKind::BoltPattern;
        m.pos[0] = R * std::cos(a * kPi / 180); m.pos[1] = R * std::sin(a * kPi / 180); m.pos[2] = 0;
        m.angleDeg = a;
        m.holeDia = t.motorHole; m.bossDia = t.motorHole + 4; m.height = t.plate;
        m.spacingA = t.motorPatternA; m.spacingB = t.motorPatternB;
        s.features.push_back(m);
    }
    Feature st;
    st.name = "Flight stack"; st.kind = FeatureKind::BoltPattern;
    st.holeDia = t.stackHole; st.bossDia = t.stackHole + 4; st.height = t.plate;
    st.spacingA = st.spacingB = t.stackPattern;
    s.features.push_back(st);
    const int stack = n;
    for (int q = 0; q < n; ++q) {
        KeepOut shaft;
        shaft.name = fmt("Motor %d shaft", q + 1); shaft.kind = KeepOutKind::Cylinder;
        for (int a = 0; a < 3; ++a) shaft.pos[a] = s.features[q].pos[a];
        shaft.sizeA = t.shaftClearance; shaft.sizeC = 4 * t.plate;
        s.keepOuts.push_back(shaft);
        KeepOut prop;
        prop.name = fmt("Prop %d", q + 1); prop.kind = KeepOutKind::Cylinder;
        for (int a = 0; a < 2; ++a) prop.pos[a] = s.features[q].pos[a];
        prop.pos[2] = 0.5 * t.plate + 15; // the prop spins above the motor
        prop.sizeA = t.propDia; prop.sizeC = 10;
        s.keepOuts.push_back(prop);
    }
    // The plate: the envelope is as thick as the bosses; 6 mm around the features.
    for (int a = 0; a < 4; ++a) s.margin[a] = 6;
    s.margin[4] = s.margin[5] = 0;
    s.rules.flat = true; s.rules.flatAxis = 2;
    s.rules.fold = n; s.rules.foldAxis = 2;
    if (n == 4) s.rules.mirror[0] = s.rules.mirror[1] = true;
    // Masses: motors above their mounts, the stack and the battery above the centre.
    for (int q = 0; q < n; ++q) {
        FeatureMass m; m.name = "Motor"; m.feature = q; m.grams = t.motorMass; m.offset[2] = 0.5 * t.plate + 12;
        s.masses.push_back(m);
    }
    FeatureMass fc; fc.name = "Flight stack"; fc.feature = stack; fc.grams = t.stackMass; fc.offset[2] = 0.5 * t.plate + 10;
    FeatureMass bat; bat.name = "Battery"; bat.feature = stack; bat.grams = t.batteryMass; bat.offset[2] = 0.5 * t.plate + 25;
    s.masses.push_back(fc); s.masses.push_back(bat);
    s.caseNames = {"Punch-out", "Hard landing", "Arm strike"};
    s.caseWeights = {1, 1, 1};
    s.caseEnabled = {1, 1, 1};
    s.caseGLoad = {{0.0, 0.0, -1.0}, {0.0, 0.0, -t.landingG}, {0.0, 0.0, -1.0}};
    s.loads.clear();
    for (int q = 0; q < n; ++q) {
        FeatureLoad f; f.kind = FeatureLoad::Force; f.feature = q; f.loadCase = 0; f.force[2] = t.thrust;
        s.loads.push_back(f);
        FeatureLoad tq; tq.kind = FeatureLoad::Torque; tq.feature = q; tq.loadCase = 0; tq.torque[2] = (q % 2 ? -1.0 : 1.0) * t.motorTorque;
        s.loads.push_back(tq);
        // Landing on the motor pods: the first one holds all directions, the others take the vertical load.
        FeatureLoad sup; sup.kind = FeatureLoad::Support; sup.feature = q; sup.loadCase = 1;
        sup.fix[0] = sup.fix[1] = q == 0; sup.fix[2] = true;
        s.loads.push_back(sup);
    }
    // Arm strike: a side hit on motor 1, across its arm.
    {
        const double a = std::atan2(s.features[0].pos[1], s.features[0].pos[0]);
        FeatureLoad hit; hit.kind = FeatureLoad::Force; hit.feature = 0; hit.loadCase = 2;
        hit.force[0] = -std::sin(a) * t.strikeForce; hit.force[1] = std::cos(a) * t.strikeForce;
        s.loads.push_back(hit);
    }
    s.referenceFeature = stack;
    s.settings.volfrac = 0.15;
    s.settings.rmin = 2.0;
    s.settings.maxIter = 250;
    return s;
}

GenerateSetup bracketTemplate(const BracketTemplate& t) {
    GenerateSetup s;
    s.material = materialLibrary()[0];
    s.voxelSize = 1.0;
    auto pattern = [&](const char* name, const double pos[3], const double axis[3], double spacing) {
        Feature f;
        f.name = name;
        f.kind = spacing > 0 ? FeatureKind::BoltPattern : FeatureKind::HoleMount;
        for (int a = 0; a < 3; ++a) { f.pos[a] = pos[a]; f.axis[a] = axis[a]; }
        f.holeDia = t.hole; f.bossDia = t.hole + 5; f.height = t.plate;
        f.spacingA = f.spacingB = spacing;
        return f;
    };
    s.features = {pattern("Bolted pattern", t.posA, t.axisA, t.spacingA), pattern("Loaded pattern", t.posB, t.axisB, t.spacingB)};
    for (double& m : s.margin) m = 8;
    FeatureLoad sup; sup.kind = FeatureLoad::Support; sup.feature = 0;
    FeatureLoad f; f.kind = FeatureLoad::Force; f.feature = 1;
    for (int a = 0; a < 3; ++a) f.force[a] = t.force[a];
    s.loads = {sup, f};
    s.caseNames = {"Load"};
    s.settings.volfrac = 0.15;
    s.settings.rmin = 2.0;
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
