// Writes sample geometry for trying the app: an L-bracket with bolt holes as
// STEP (B-rep faces) and as binary STL (triangles only).
//   make_samples <output directory>
// Bracket: base plate 60 x 40 x 6 mm, upright 6 x 40 x 50 mm at x = 0, two
// 6 mm holes in the base, one 8 mm hole in the upright. Units: mm.
#include "core/mesh.h"
#include "core/project_io.h"
#include "core/setup.h"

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

        // A ready-made project on the STL: bolted through the two base holes, pulled at the upright hole.
        topopt::Setup s;
        s.geometryPath = dir + "/l_bracket.stl";
        s.voxelSize = 1.0;
        s.material = topopt::materialLibrary()[0];
        s.cases.push_back(topopt::LoadCaseDef{"pull +x", 1.0, true});
        s.cases.push_back(topopt::LoadCaseDef{"side +y", 0.5, true});
        topopt::TriMesh stl = topopt::loadSTL(dir + "/l_bracket.stl");
        topopt::groupFacesByAngle(stl, s.faceAngleDeg);
        auto faceAt = [&](double x, double y, double z) { const double p[3] = {x, y, z}; return topopt::faceNearPoint(stl, p); };
        const uint32_t h1 = faceAt(48, 10, 3), h2 = faceAt(48, 30, 3), hu = faceAt(3, 20, 39);
        for (int c = 0; c < 2; ++c) {
            topopt::SetupItem sup; sup.kind = topopt::ItemKind::Support; sup.faces = {h1, h2}; sup.loadCase = c;
            topopt::SetupItem frc; frc.kind = topopt::ItemKind::Force; frc.faces = {hu}; frc.loadCase = c;
            frc.force[c == 0 ? 0 : 1] = c == 0 ? 200.0 : 100.0;
            s.items.push_back(sup); s.items.push_back(frc);
        }
        topopt::SetupItem keep; keep.kind = topopt::ItemKind::KeepSolid; keep.faces = {h1, h2, hu}; keep.depth = 2.0;
        s.items.push_back(keep);
        s.settings.volfrac = 0.4;
        s.settings.rmin = 2.0;
        topopt::saveSetup(dir + "/l_bracket.topopt.json", s, &stl);
        std::printf("wrote %s/l_bracket.topopt.json\n", dir.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
