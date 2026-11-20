// Setup checking in plain language: what is wrong with a setup, why it matters
// and how to fix it, before anything is run; plus translation of any error
// message the program can raise into the same form. Used by the app's
// "Ready to run?" checklist and its error cards. CPU only.
#pragma once
#include "setup.h"
#include <string>
#include <vector>

namespace topopt {

struct Issue {
    enum Level { Error, Warning, Tip } level = Error; // Error: the run cannot start / would fail
    std::string title;                 // one line, what is wrong
    std::string detail;                // why it matters (may be empty)
    std::vector<std::string> fixes;    // concrete steps, in the app's own words
    int loadCase = -1;                 // the load case it is about (-1: none)
    std::vector<uint32_t> faces;       // faces to highlight (may be empty)
    // The app's step it belongs to: 1 geometry, 2 material, 3 load cases, 4 supports and
    // loads, 5 voxel grid, 6 optimization settings (0: none in particular).
    int step = 0;
};

// Instant checks that need no voxels: supports and loads per load case, stale face
// references, goal settings, material. Cheap enough to run on every edit.
std::vector<Issue> quickCheck(const Setup& setup, const TriMesh& mesh, size_t openEdges = 0);

// The checks that need the voxel model: everything buildProblem rejects, supports that
// leave a motion free (per load case and connected piece), keep-solid regions that use up
// the volume budget, regions that cover no voxel. `vox` must be the voxelization of `mesh`
// at setup.voxelSize. Takes ~0.1-1 s; the app runs it in the background.
std::vector<Issue> fullCheck(const Setup& setup, const TriMesh& mesh, const VoxelizeResult& vox);

// Any error message raised by the program (exceptions from loading, voxelizing, building,
// optimizing) as an Issue with an explanation and fixes. Unknown messages are passed through.
Issue explainError(const std::string& message);

// True if any issue is an Error.
bool hasErrors(const std::vector<Issue>& issues);

} // namespace topopt
