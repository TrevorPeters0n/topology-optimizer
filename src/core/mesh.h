// Triangle surface mesh as imported from STL or tessellated from STEP. Units: mm.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace topopt {

struct TriMesh {
    std::vector<std::array<double, 3>> verts;
    std::vector<std::array<uint32_t, 3>> tris;   // counter-clockwise seen from outside
    // Face id per triangle. STEP: index of the B-rep face it was tessellated from.
    // STL: filled by groupFacesByAngle() (milestone 4); empty until then.
    std::vector<uint32_t> face;
    uint32_t numFaces = 0;

    size_t numTris() const { return tris.size(); }
    void bounds(double lo[3], double hi[3]) const;
    // Signed enclosed volume (divergence theorem); positive for outward-facing triangles.
    double signedVolume() const;
    double area() const;
    void flipOrientation();
    // Number of edges not shared by exactly two triangles (0 for a closed manifold surface).
    size_t countOpenEdges() const;
};

// STL import (ASCII or binary, detected from the content). Vertices closer than
// weldTol * (bounding-box diagonal) are merged. The normal vectors stored in the
// file are ignored: orientation comes from the vertex order. If the enclosed
// volume comes out negative the whole mesh is flipped.
TriMesh loadSTL(const std::string& path, double weldTol = 1e-7);
// header: up to 79 characters for the file's 80-byte header (empty: a default text).
void saveSTLBinary(const std::string& path, const TriMesh& mesh, const std::string& header = "");

// STEP import through OpenCASCADE: each B-rep face is tessellated with the given
// linear deflection [mm]; TriMesh::face holds the B-rep face index. Throws if
// the program was built without OpenCASCADE.
TriMesh loadSTEP(const std::string& path, double linearDeflection = 0.05, double angularDeflectionRad = 0.3);
bool haveSTEPSupport();

// Merge vertices closer than relTol * (bounding-box diagonal); drops degenerate
// triangles (and their face ids).
void weldVertices(TriMesh& mesh, double relTol = 1e-7);

// Dispatch on the file extension (.stl, .step, .stp).
TriMesh loadMesh(const std::string& path);

} // namespace topopt
