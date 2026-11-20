// Problem setup on imported geometry (milestone 4): faces, picking, and turning
// "support / force / keep-solid / keep-void on these faces" into a voxel Problem.
// Everything here is CPU-only and independent of the GUI. Units: mm, N, MPa.
#pragma once
#include "mesh.h"
#include "problem.h"
#include "voxelize.h"
#include <string>
#include <vector>

namespace topopt {

// ---- faces -----------------------------------------------------------------

// STL has no faces: grow regions over edge-adjacent triangles whose normals
// differ by at most angleDeg. Fills TriMesh::face / numFaces. (STEP meshes
// already carry B-rep face ids; calling this on one replaces them.)
void groupFacesByAngle(TriMesh& mesh, double angleDeg);

struct FaceInfo {
    double area = 0;            // mm^2
    double centroid[3] = {0, 0, 0};
    double normal[3] = {0, 0, 0}; // area-weighted mean outward normal (near zero for a closed cylinder)
    size_t triangles = 0;
};
std::vector<FaceInfo> faceInfos(const TriMesh& mesh);

// Ray pick. Returns the index of the first triangle hit along origin + t*dir (t > 0), or -1.
long long pickTriangle(const TriMesh& mesh, const double origin[3], const double dir[3], double* tHit = nullptr);
// Face id of the triangle closest to a point (used by tests and scripts instead of clicking).
uint32_t faceNearPoint(const TriMesh& mesh, const double p[3]);

// ---- setup -----------------------------------------------------------------

enum class ItemKind { Support, Force, KeepSolid, KeepVoid, Pressure };
inline bool isLoadCaseItem(ItemKind k) { return k == ItemKind::Support || k == ItemKind::Force || k == ItemKind::Pressure; }

struct SetupItem {
    ItemKind kind = ItemKind::Support;
    std::vector<uint32_t> faces;        // mesh face ids
    // Geometric fingerprint of each selected face (area, centroid, mean normal) as saved, so a
    // re-exported model with a different face order can be re-matched (rematchFaces). Empty for
    // items that were never saved with their mesh.
    std::vector<FaceInfo> fingerprints;
    int loadCase = 0;                   // Support / Force only
    bool fix[3] = {true, true, true};   // Support: which displacement components are fixed
    double force[3] = {0, 0, 0};        // Force: total force [N] spread over the selected faces
    double pressure = 0;                // Pressure [MPa = N/mm^2] normal to the faces; > 0 pushes on them
    double depth = 2.0;                 // KeepSolid / KeepVoid: thickness of the region behind the faces [mm]
};

struct LoadCaseDef {
    std::string name = "Load case 1";
    double weight = 1.0;
    bool enabled = true;
};

struct Setup {
    std::string geometryPath;
    double faceAngleDeg = 30.0;   // STL face grouping threshold
    double voxelSize = 1.0;       // mm
    Material material;
    std::vector<LoadCaseDef> cases;
    std::vector<SetupItem> items;
    OptSettings settings;
};

struct ItemReport {
    size_t nodes = 0;          // Support / Force: nodes that received the condition
    size_t voxels = 0;         // KeepSolid / KeepVoid: voxels changed
    double appliedForce[3] = {0, 0, 0}; // Force: sum of nodal forces actually applied [N]
};
struct BuildReport {
    std::vector<ItemReport> items;
    std::vector<std::string> warnings;
};

// Tags every boundary face of the voxel model (a quad between an inside and an
// outside voxel) with the mesh face it lies on. Built once per voxelization.
class FaceVoxelMap {
public:
    FaceVoxelMap(const TriMesh& mesh, const VoxelizeResult& vox);
    // dir: outward normal of the voxel-model boundary quad, 0..5 = -x, +x, -y, +y, -z, +z.
    struct Quad { uint32_t node[4]; uint32_t face; uint8_t dir; };
    const std::vector<Quad>& quads() const { return quads_; }
    // Voxels of the part whose centre lies within `depth` of the given faces.
    std::vector<uint32_t> voxelsNear(const std::vector<uint32_t>& faces, double depth) const;
    size_t unmatched() const { return unmatched_; } // quads with no mesh triangle nearby
private:
    const TriMesh& mesh_;
    const VoxelizeResult& vox_;
    std::vector<Quad> quads_;
    size_t unmatched_ = 0;
    // triangle bins
    double cell_ = 1, lo_[3] = {0, 0, 0};
    int dims_[3] = {1, 1, 1};
    std::vector<uint32_t> binStart_, binTris_;
    void buildBins(double cell);
    template <class Fn> void forTrisNear(const double p[3], double radius, Fn&& fn) const;
};

// Builds the voxel problem. Throws std::runtime_error with a readable message
// if an enabled load case has no support or no force, or a selection maps to
// nothing.
Problem buildProblem(const TriMesh& mesh, const VoxelizeResult& vox, const FaceVoxelMap& map, const Setup& setup, BuildReport* report = nullptr);

// The geometry path is written relative to the project file's folder. With `mesh`
// (the setup's geometry) a fingerprint of every selected face is stored as well.
void saveSetup(const std::string& path, const Setup& setup, const TriMesh* mesh = nullptr);
// A relative geometry path in the file is resolved against the file's folder.
Setup loadSetup(const std::string& path);
// Loads the setup's geometry; STL meshes get their faces from faceAngleDeg.
TriMesh loadSetupGeometry(const Setup& setup);

// Checks every selected face against its saved fingerprint. A face id whose face no longer
// matches is re-pointed at the face that does (same area within 1 %, centroid within 0.1 % of
// the model size, same mean normal); if none does, the id is dropped. Returns one message per
// change (empty: everything matched, or there were no fingerprints).
std::vector<std::string> rematchFaces(Setup& setup, const TriMesh& mesh);

} // namespace topopt
