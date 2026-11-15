// Milestone 3 validation: STEP import through OpenCASCADE (CPU only).
// The test writes its own STEP files (a 30 x 20 x 10 mm block with a through
// hole of radius 4 mm), once in millimetres and once declared in inches, and
// reads them back through loadSTEP().
// Tolerances fixed before the first run:
//  - 7 B-rep faces (6 planar + 1 cylindrical), every triangle tagged with one
//  - watertight after welding (0 open edges)
//  - bounding box 30 x 20 x 10 mm to 1e-6 mm in both files (unit conversion)
//  - enclosed volume vs exact 6000 - 160*pi mm^3: 0.3 % at 0.05 mm deflection
//    and 0.05 % at 0.005 mm (tessellation of the cylinder)
//  - voxel volume at h = 0.5 mm within 1 % of the exact volume
#include "check.h"
#include "core/mesh.h"
#include "core/voxelize.h"

#include <BRepAlgoAPI_Cut.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <Interface_Static.hxx>
#include <STEPControl_Writer.hxx>
#include <TopoDS_Shape.hxx>
#include <gp_Ax2.hxx>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace topopt;

static bool writeStep(const char* path, const char* unit) {
    const TopoDS_Shape box = BRepPrimAPI_MakeBox(gp_Pnt(5, 5, 5), 30.0, 20.0, 10.0).Shape();
    const gp_Ax2 axis(gp_Pnt(20, 15, 0), gp_Dir(0, 0, 1));
    const TopoDS_Shape cyl = BRepPrimAPI_MakeCylinder(axis, 4.0, 30.0).Shape();
    const TopoDS_Shape part = BRepAlgoAPI_Cut(box, cyl).Shape();
    Interface_Static::SetCVal("write.step.unit", unit);
    STEPControl_Writer writer;
    if (writer.Transfer(part, STEPControl_AsIs) != IFSelect_RetDone) return false;
    return writer.Write(path) == IFSelect_RetDone;
}

int main() {
    const double exact = 30.0 * 20.0 * 10.0 - 3.14159265358979323846 * 16.0 * 10.0;
    tt::checkTrue(haveSTEPSupport(), "built with OpenCASCADE");
    for (const char* unit : {"MM", "INCH"}) {
        std::printf("STEP file written in %s\n", unit);
        const char* path = "test_block.step";
        tt::checkTrue(writeStep(path, unit), "wrote the STEP file");
        const TriMesh m = loadSTEP(path, 0.05);
        double lo[3], hi[3];
        m.bounds(lo, hi);
        std::printf("  %zu triangles, %zu vertices, %u faces, size %.6f x %.6f x %.6f mm, volume %.4f mm^3 (exact %.4f)\n", m.tris.size(), m.verts.size(), m.numFaces, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], m.signedVolume(), exact);
        tt::checkTrue(m.numFaces == 7, "7 B-rep faces");
        std::vector<int> perFace(m.numFaces, 0);
        bool tagged = m.face.size() == m.tris.size();
        if (tagged) for (uint32_t f : m.face) { if (f < m.numFaces) ++perFace[f]; else tagged = false; }
        bool allUsed = true;
        for (int c : perFace) allUsed = allUsed && c >= 2;
        tt::checkTrue(tagged && allUsed, "every triangle carries a valid face id and every face has triangles");
        tt::checkTrue(m.countOpenEdges() == 0, "watertight after welding");
        tt::checkBelow(std::abs(hi[0] - lo[0] - 30.0) + std::abs(hi[1] - lo[1] - 20.0) + std::abs(hi[2] - lo[2] - 10.0), 1e-6, "bounding box is 30 x 20 x 10 mm (sum of abs. errors, mm)");
        tt::checkBelow(std::abs(lo[0] - 5.0) + std::abs(lo[1] - 5.0) + std::abs(lo[2] - 5.0), 1e-6, "position preserved (min corner at 5,5,5 mm)");
        tt::checkRel(m.signedVolume(), exact, 3e-3, "volume at 0.05 mm deflection");
        const TriMesh fine = loadSTEP(path, 0.005);
        std::printf("  0.005 mm deflection: %zu triangles\n", fine.tris.size());
        tt::checkRel(fine.signedVolume(), exact, 5e-4, "volume at 0.005 mm deflection");
        VoxelizeOptions o; o.h = 0.5;
        const VoxelizeResult r = voxelize(m, o);
        std::printf("  voxels: grid %d x %d x %d, %zu inside, %zu disagreements\n", r.grid.nx, r.grid.ny, r.grid.nz, r.inside, r.disagreements);
        tt::checkRel(r.voxelVolume, exact, 1e-2, "voxel volume at h = 0.5 mm");
        std::remove(path);
    }
    return tt::finish("test_step");
}
