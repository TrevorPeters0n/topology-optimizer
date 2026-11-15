// Writes sample geometry for trying the app: an L-bracket with bolt holes as
// STEP (B-rep faces) and as binary STL (triangles only).
//   make_samples <output directory>
// Bracket: base plate 60 x 40 x 6 mm, upright 6 x 40 x 50 mm at x = 0, two
// 6 mm holes in the base, one 8 mm hole in the upright. Units: mm.
#include "core/mesh.h"

#include <BRepAlgoAPI_Cut.hxx>
#include <BRepAlgoAPI_Fuse.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <Interface_Static.hxx>
#include <STEPControl_Writer.hxx>
#include <TopoDS_Shape.hxx>
#include <gp_Ax2.hxx>

#include <cstdio>
#include <filesystem>
#include <string>

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "samples";
    std::filesystem::create_directories(dir);
    try {
        TopoDS_Shape part = BRepAlgoAPI_Fuse(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 60.0, 40.0, 6.0).Shape(),
                                             BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 6.0, 40.0, 50.0).Shape()).Shape();
        for (double y : {10.0, 30.0})
            part = BRepAlgoAPI_Cut(part, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(45, y, -1), gp_Dir(0, 0, 1)), 3.0, 10.0).Shape()).Shape();
        part = BRepAlgoAPI_Cut(part, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-1, 20, 35), gp_Dir(1, 0, 0)), 4.0, 10.0).Shape()).Shape();

        Interface_Static::SetCVal("write.step.unit", "MM");
        STEPControl_Writer writer;
        const std::string step = dir + "/l_bracket.step";
        if (writer.Transfer(part, STEPControl_AsIs) != IFSelect_RetDone || writer.Write(step.c_str()) != IFSelect_RetDone) {
            std::fprintf(stderr, "could not write %s\n", step.c_str());
            return 1;
        }
        const topopt::TriMesh mesh = topopt::loadSTEP(step, 0.02);
        topopt::saveSTLBinary(dir + "/l_bracket.stl", mesh);
        std::printf("wrote %s and %s/l_bracket.stl (%zu triangles, %u faces, volume %.2f mm^3)\n", step.c_str(), dir.c_str(), mesh.tris.size(), mesh.numFaces, mesh.signedVolume());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
