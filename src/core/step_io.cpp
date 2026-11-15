// STEP import through OpenCASCADE. Compiled to a stub when OCCT is not available.
#include "mesh.h"
#include <stdexcept>

#ifdef TOPOPT_HAVE_OCCT
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRep_Tool.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <Interface_Static.hxx>
#include <Poly_Triangulation.hxx>
#include <STEPControl_Reader.hxx>
#include <TopAbs_Orientation.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>
#include <gp_Pnt.hxx>
#include <gp_Trsf.hxx>

namespace topopt {

bool haveSTEPSupport() { return true; }

TriMesh loadSTEP(const std::string& path, double linearDeflection, double angularDeflectionRad) {
    STEPControl_Reader reader;
    // Convert whatever length unit the file declares to millimetres.
    Interface_Static::SetCVal("xstep.cascade.unit", "MM");
    if (reader.ReadFile(path.c_str()) != IFSelect_RetDone) throw std::runtime_error("cannot read STEP file: " + path);
    if (reader.TransferRoots() == 0) throw std::runtime_error("STEP file contains no transferable shape: " + path);
    const TopoDS_Shape shape = reader.OneShape();
    if (shape.IsNull()) throw std::runtime_error("STEP file produced an empty shape: " + path);

    BRepMesh_IncrementalMesh mesher(shape, linearDeflection, false, angularDeflectionRad, true);
    (void)mesher;

    TriMesh m;
    uint32_t faceId = 0;
    for (TopExp_Explorer ex(shape, TopAbs_FACE); ex.More(); ex.Next(), ++faceId) {
        const TopoDS_Face face = TopoDS::Face(ex.Current());
        TopLoc_Location loc;
        const Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(face, loc);
        if (tri.IsNull()) continue; // face could not be meshed; shows up as open edges
        const gp_Trsf trsf = loc.Transformation();
        const bool reversed = face.Orientation() == TopAbs_REVERSED;
        const uint32_t base = uint32_t(m.verts.size());
        for (int i = 1; i <= tri->NbNodes(); ++i) {
            const gp_Pnt p = tri->Node(i).Transformed(trsf);
            m.verts.push_back({p.X(), p.Y(), p.Z()});
        }
        for (int i = 1; i <= tri->NbTriangles(); ++i) {
            int a, b, c;
            tri->Triangle(i).Get(a, b, c);
            if (reversed) std::swap(b, c);
            m.tris.push_back({base + uint32_t(a - 1), base + uint32_t(b - 1), base + uint32_t(c - 1)});
            m.face.push_back(faceId);
        }
    }
    m.numFaces = faceId;
    if (m.tris.empty()) throw std::runtime_error("STEP file has no meshable faces: " + path);
    weldVertices(m);
    if (m.signedVolume() < 0) m.flipOrientation();
    return m;
}

} // namespace topopt

#else

namespace topopt {
bool haveSTEPSupport() { return false; }
TriMesh loadSTEP(const std::string& path, double, double) {
    throw std::runtime_error("this build has no STEP support (OpenCASCADE was not found at configure time): " + path);
}
} // namespace topopt

#endif
