#include "mesh.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace topopt {

void TriMesh::bounds(double lo[3], double hi[3]) const {
    for (int a = 0; a < 3; ++a) { lo[a] = 1e300; hi[a] = -1e300; }
    for (const auto& v : verts)
        for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], v[a]); hi[a] = std::max(hi[a], v[a]); }
}

double TriMesh::signedVolume() const {
    // Sum of signed tetrahedron volumes (origin, a, b, c) = (1/6) a . (b x c).
    // Shift to the bounding-box centre first to limit cancellation.
    double lo[3], hi[3];
    bounds(lo, hi);
    const double c0[3] = {0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])};
    double vol = 0;
    for (const auto& t : tris) {
        double p[3][3];
        for (int k = 0; k < 3; ++k)
            for (int a = 0; a < 3; ++a) p[k][a] = verts[t[k]][a] - c0[a];
        vol += p[0][0] * (p[1][1] * p[2][2] - p[1][2] * p[2][1]) - p[0][1] * (p[1][0] * p[2][2] - p[1][2] * p[2][0]) +
               p[0][2] * (p[1][0] * p[2][1] - p[1][1] * p[2][0]);
    }
    return vol / 6.0;
}

double TriMesh::area() const {
    double A = 0;
    for (const auto& t : tris) {
        const auto& a = verts[t[0]]; const auto& b = verts[t[1]]; const auto& c = verts[t[2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        A += 0.5 * std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    }
    return A;
}

void TriMesh::flipOrientation() {
    for (auto& t : tris) std::swap(t[1], t[2]);
}

size_t TriMesh::countOpenEdges() const {
    std::unordered_map<uint64_t, int> count;
    count.reserve(tris.size() * 2);
    for (const auto& t : tris)
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = t[k], b = t[(k + 1) % 3];
            count[(uint64_t(std::min(a, b)) << 32) | std::max(a, b)]++;
        }
    size_t open = 0;
    for (const auto& kv : count) open += kv.second != 2;
    return open;
}

namespace {

struct RawTri { float p[3][3]; };

bool looksBinary(const std::string& data) {
    // A binary STL is exactly 84 + 50 * n bytes. ASCII files start with "solid" but so do
    // some binary ones, hence the size test first.
    if (data.size() >= 84) {
        uint32_t n;
        std::memcpy(&n, data.data() + 80, 4);
        if (data.size() == 84 + size_t(n) * 50) return true;
    }
    return false;
}

std::vector<RawTri> parseBinary(const std::string& data) {
    uint32_t n;
    std::memcpy(&n, data.data() + 80, 4);
    std::vector<RawTri> out(n);
    const char* p = data.data() + 84;
    for (uint32_t i = 0; i < n; ++i, p += 50) std::memcpy(out[i].p, p + 12, 36); // skip the normal
    return out;
}

std::vector<RawTri> parseAscii(const std::string& data) {
    std::vector<RawTri> out;
    std::istringstream in(data);
    std::string tok;
    RawTri cur{};
    int nv = 0;
    while (in >> tok) {
        for (auto& ch : tok) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (tok == "vertex") {
            double x, y, z;
            if (!(in >> x >> y >> z)) throw std::runtime_error("STL: malformed vertex");
            if (nv < 3) { cur.p[nv][0] = float(x); cur.p[nv][1] = float(y); cur.p[nv][2] = float(z); }
            ++nv;
        } else if (tok == "endfacet") {
            if (nv != 3) throw std::runtime_error("STL: facet does not have 3 vertices");
            out.push_back(cur);
            nv = 0;
        } else if (tok == "facet") {
            nv = 0;
        }
    }
    return out;
}

std::string lowerExt(const std::string& path) {
    const size_t dot = path.find_last_of('.');
    std::string e = dot == std::string::npos ? "" : path.substr(dot + 1);
    for (auto& ch : e) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    return e;
}

} // namespace

TriMesh loadSTL(const std::string& path, double weldTol) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const std::vector<RawTri> raw = looksBinary(data) ? parseBinary(data) : parseAscii(data);
    if (raw.empty()) throw std::runtime_error("STL contains no triangles: " + path);

    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (const auto& t : raw)
        for (int k = 0; k < 3; ++k)
            for (int a = 0; a < 3; ++a) {
                if (!std::isfinite(t.p[k][a])) throw std::runtime_error("STL contains non-finite coordinates: " + path);
                lo[a] = std::min(lo[a], double(t.p[k][a])); hi[a] = std::max(hi[a], double(t.p[k][a]));
            }
    const double diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
    const double cell = std::max(weldTol * diag, 1e-12);

    // Weld by snapping to a lattice of pitch `cell` (vertices written by the same exporter are
    // bit-identical in practice; the lattice only absorbs round-off).
    struct Key { long long x, y, z; bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; } };
    struct Hash { size_t operator()(const Key& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); } };
    std::unordered_map<Key, uint32_t, Hash> index;
    index.reserve(raw.size() * 2);
    TriMesh m;
    for (const auto& t : raw) {
        std::array<uint32_t, 3> tri;
        for (int k = 0; k < 3; ++k) {
            const Key key{llround((t.p[k][0] - lo[0]) / cell), llround((t.p[k][1] - lo[1]) / cell), llround((t.p[k][2] - lo[2]) / cell)};
            auto it = index.find(key);
            if (it == index.end()) {
                it = index.emplace(key, uint32_t(m.verts.size())).first;
                m.verts.push_back({double(t.p[k][0]), double(t.p[k][1]), double(t.p[k][2])});
            }
            tri[k] = it->second;
        }
        if (tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2]) m.tris.push_back(tri); // drop degenerate
    }
    if (m.tris.empty()) throw std::runtime_error("STL has only degenerate triangles: " + path);
    if (m.signedVolume() < 0) m.flipOrientation();
    return m;
}

void saveSTLBinary(const std::string& path, const TriMesh& mesh, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    char header[80] = "binary STL written by topopt";
    if (!text.empty()) {
        // Never "solid" first: readers would take the file for ASCII STL.
        std::fill(header, header + 80, ' ');
        const std::string t = text.rfind("solid", 0) == 0 ? "topopt " + text : text;
        std::copy(t.begin(), t.begin() + std::min<size_t>(t.size(), 79), header);
    }
    f.write(header, 80);
    const uint32_t n = uint32_t(mesh.tris.size());
    f.write(reinterpret_cast<const char*>(&n), 4);
    for (const auto& t : mesh.tris) {
        float rec[12];
        const auto& a = mesh.verts[t[0]]; const auto& b = mesh.verts[t[1]]; const auto& c = mesh.verts[t[2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        double nrm[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        const double len = std::sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
        for (int k = 0; k < 3; ++k) rec[k] = float(len > 0 ? nrm[k] / len : 0.0);
        for (int k = 0; k < 3; ++k) { rec[3 + k] = float(a[k]); rec[6 + k] = float(b[k]); rec[9 + k] = float(c[k]); }
        f.write(reinterpret_cast<const char*>(rec), 48);
        const uint16_t attr = 0;
        f.write(reinterpret_cast<const char*>(&attr), 2);
    }
}

void weldVertices(TriMesh& m, double relTol) {
    if (m.verts.empty()) return;
    double lo[3], hi[3];
    m.bounds(lo, hi);
    const double diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) + (hi[2] - lo[2]) * (hi[2] - lo[2]));
    const double cell = std::max(relTol * diag, 1e-12);
    struct Key { long long x, y, z; bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; } };
    struct Hash { size_t operator()(const Key& k) const { return size_t(k.x * 73856093LL ^ k.y * 19349663LL ^ k.z * 83492791LL); } };
    std::unordered_map<Key, uint32_t, Hash> index;
    index.reserve(m.verts.size());
    std::vector<uint32_t> remap(m.verts.size());
    std::vector<std::array<double, 3>> verts;
    for (size_t i = 0; i < m.verts.size(); ++i) {
        const auto& v = m.verts[i];
        const Key key{llround((v[0] - lo[0]) / cell), llround((v[1] - lo[1]) / cell), llround((v[2] - lo[2]) / cell)};
        auto it = index.find(key);
        if (it == index.end()) {
            it = index.emplace(key, uint32_t(verts.size())).first;
            verts.push_back(v);
        }
        remap[i] = it->second;
    }
    const bool haveFace = m.face.size() == m.tris.size();
    std::vector<std::array<uint32_t, 3>> tris;
    std::vector<uint32_t> face;
    for (size_t t = 0; t < m.tris.size(); ++t) {
        const std::array<uint32_t, 3> tri = {remap[m.tris[t][0]], remap[m.tris[t][1]], remap[m.tris[t][2]]};
        if (tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2]) continue;
        tris.push_back(tri);
        if (haveFace) face.push_back(m.face[t]);
    }
    m.verts.swap(verts);
    m.tris.swap(tris);
    m.face.swap(face);
}

TriMesh loadMesh(const std::string& path) {
    const std::string e = lowerExt(path);
    if (e == "stl") return loadSTL(path);
    if (e == "step" || e == "stp") return loadSTEP(path);
    throw std::runtime_error("unsupported geometry file type '." + e + "' (expected .stl, .step or .stp)");
}

} // namespace topopt
